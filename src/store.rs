//! Drawer storage on PostgreSQL and pgvector.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use chrono::{DateTime, Utc};
use deadpool_postgres::{GenericClient, Object, Pool};
use pgvector::Vector;
use serde_json::{Map, Value, json};
use tokio_postgres::{Row, Transaction};

use crate::config::{IndexKind, Layout, Lexical, Precision, Settings};
use crate::counts;
use crate::filter::{Params, to_sql};
use crate::held::{self, Held};
use crate::ledger::{self, Ledger};
use crate::local::lock::FileLock;
use crate::local::{self, Local, blocking};
use crate::memory::{self, Entry, Memory};
use crate::pg::{self, quote_ident, quote_literal};
use crate::seal::{self, Seal};
use crate::text::{self, sha256_hex};

/// The advisory-lock class Python MemPalace uses for index builds ("MEMP").
pub(crate) const LOCK_CLASS: i32 = 0x4D45_4D50;
/// Rows Python MemPalace's conversation miner writes to mark a processed file. Not memories.
pub(crate) const NOT_BOOKKEEPING: &str =
    "NOT (metadata @> '{\"ingest_mode\": \"registry\"}' OR metadata @> '{\"is_sentinel\": true}')";
const FTS_VECTOR: &str =
    "to_tsvector('simple', regexp_replace(document, '[[:punct:]]+', ' ', 'g'))";

/// Most drawers to rank by their words in one search.
const RANKED: i64 = 2_000;

/// Most drawers of a wing or room that a search by meaning compares on one core.
const FEW: i64 = 10_000;
/// Most that it compares one by one, on several cores. That takes up to about 0.6 seconds. The
/// vector index can miss most of the closest drawers in a wing that is a small part of the palace.
const SEVERAL: i64 = 250_000;

const STOP_WORDS: &[&str] = &[
    "about", "an", "and", "are", "as", "at", "be", "but", "by", "did", "do", "does", "for", "from",
    "had", "has", "have", "how", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or",
    "our", "that", "the", "their", "this", "to", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "you", "your",
];

#[derive(Clone, Debug)]
pub struct Drawer {
    pub id: String,
    pub document: String,
    pub metadata: Map<String, Value>,
    pub distance: Option<f64>,
}

impl Drawer {
    pub fn meta(&self, key: &str) -> &str {
        self.metadata.get(key).and_then(Value::as_str).unwrap_or("")
    }

    /// Id of the whole entry when this row is one chunk of it.
    pub fn logical_id(&self) -> &str {
        ["parent_drawer_id", "parent_entry_id"]
            .iter()
            .map(|k| self.meta(k))
            .find(|v| !v.is_empty())
            .unwrap_or(&self.id)
    }

    pub fn chunk_index(&self) -> i64 {
        self.metadata.get("chunk_index").and_then(Value::as_i64).unwrap_or(0)
    }
}

pub struct NewDrawer {
    pub id: String,
    pub document: String,
    pub metadata: Map<String, Value>,
}

/// What to do besides storing new drawers. Everything happens in one transaction.
#[derive(Default)]
pub struct Change {
    /// Drawers to delete first.
    pub delete: Vec<String>,
    /// Drawers that keep their text and vector and get new metadata.
    pub restamp: Vec<(String, Map<String, Value>)>,
    /// Earlier text to keep as revisions.
    pub journal: Vec<(String, String, Map<String, Value>)>,
}

/// Which rows of a filter to change.
#[derive(Clone, Copy)]
pub enum Rows<'a> {
    All,
    Ids(&'a [String]),
    /// Those filed for these sources.
    Sources(&'a [String]),
}

/// Keeps other mines out until it is dropped.
pub enum MiningLock {
    Postgres(deadpool_postgres::ClientWrapper),
    Files(local::Mining),
    Miner(local::Miner),
    Links(FileLock),
}

/// A drawer and the vector it is closest to: its position in the list and the cosine similarity.
pub struct Closest {
    pub id: String,
    pub room: String,
    pub source: String,
    pub best: Option<(usize, f64)>,
}

/// The collection of short summaries, which belong to the drawers with the same ids.
pub const SUMMARIES: &str = "mempalace_aaak";

/// Which rows a read covers.
#[derive(Clone, Default)]
pub struct Query {
    pub filter: Option<Value>,
    pub since: Option<DateTime<Utc>>,
    pub before: Option<DateTime<Utc>>,
    /// Only drawers whose ids come after this one.
    pub after: Option<String>,
    /// The wings the filter names. Lists read each in the order of its index, and a search by
    /// meaning looks up how large they are.
    pub wings: Vec<String>,
}

/// How many drawers a search by meaning is about.
#[derive(Clone, Copy, PartialEq)]
enum Size {
    Few,
    Several,
    Many,
    Unknown,
}

/// A wing that a read is about, under every name it is stored with.
#[derive(Clone, Debug)]
pub struct Wing {
    pub given: String,
    /// The name as given comes first, and the ones that are stored follow.
    pub names: Vec<String>,
    /// Whether one of the names is that of a wing with drawers.
    pub exists: bool,
}

impl Wing {
    /// What a filter compares the wing with.
    pub fn filter(&self) -> Value {
        match self.names.as_slice() {
            [one] => json!(one),
            many => json!({"$in": many}),
        }
    }
}

impl Query {
    pub fn is_filtered(&self) -> bool {
        self.filter.is_some()
            || self.since.is_some()
            || self.before.is_some()
            || self.after.is_some()
    }

    pub fn filter(filter: Value) -> Self {
        Self { filter: Some(filter), ..Self::default() }
    }
}

/// How words are looked for.
#[derive(Clone, Copy, PartialEq)]
enum Match {
    Any,
    All,
    /// As parts of longer words, with pg_trgm.
    Parts,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VectorIndex {
    pub name: String,
    pub kind: IndexKind,
    pub precision: Precision,
    pub lists: Option<u32>,
    pub valid: bool,
}

pub struct IndexOptions {
    pub kind: IndexKind,
    pub precision: Precision,
    pub m: u32,
    pub ef_construction: u32,
    pub lists: Option<u32>,
}

/// The ends of the encrypted parts of a row, which tell it from every other version of it.
#[derive(Clone)]
struct Tags {
    text: String,
    meta: String,
    vector: String,
}

impl Tags {
    fn join(&self) -> String {
        [&*self.text, &self.meta, &self.vector].concat()
    }
}

struct Cached<T> {
    at: Instant,
    value: T,
}

pub struct Store {
    /// The connections to PostgreSQL. A palace in Chroma has none.
    pub pool: Option<Pool>,
    /// This collection, when the palace is in Chroma.
    pub chroma: Option<local::Collection>,
    pub settings: Settings,
    /// Identifies the palace in the `rustypalace` side tables.
    pub palace_key: String,
    /// Encrypts what is stored, when the palace was created that way.
    pub seal: Option<Arc<Seal>>,
    /// The drawers of an encrypted collection, decrypted for search.
    memory: tokio::sync::RwLock<Memory>,
    /// Quoted table name, with its schema where the layout has one.
    pub(crate) table: String,
    schema: Option<String>,
    /// Whether this is the main collection, and not one that is made from it.
    pub(crate) holds_drawers: bool,
    index_base: String,
    /// Constant predicate that keeps a shared table to this palace and collection. It is literal
    /// text because the planner only matches partial indexes against constants.
    pub(crate) scope: String,
    dimension: Mutex<Option<usize>>,
    indexes: Mutex<Option<Cached<Vec<VectorIndex>>>>,
    version: Mutex<Option<(u32, u32)>>,
    /// The names of the wings, where they are not counted.
    wings: Mutex<Option<Cached<Vec<String>>>>,
    /// Words that very many drawers have.
    common: Mutex<Option<Cached<Arc<HashSet<String>>>>>,
    /// When counting last failed to start.
    pub(crate) uncounted: Mutex<Option<Instant>>,
    /// The vectors, when a server holds them in memory.
    pub(crate) held: Held,
}

/// The place that a row of a collection is bound to.
pub(crate) fn place(collection: &str, id: &str) -> String {
    format!("drawers/{collection}/{id}")
}

type Opened = Result<Result<Vec<(String, Entry)>>, tokio::task::JoinError>;

/// Decrypts what search needs of one row of a collection.
fn open_entry(seal: &Seal, collection: &str, row: &Row) -> Result<(String, Entry)> {
    let place = place(collection, row.get(0));
    let metadata: Value = row.get(3);
    let memory = metadata["ingest_mode"] != "registry" && metadata["is_sentinel"] != true;
    let (document, metadata) = seal.reveal_drawer(&place, row.get(2), metadata)?;
    let (document, _) = text::decode_record(document, metadata);
    let vector = row.get::<_, Option<&[u8]>>(4);
    let vector = vector.map(|v| seal.reveal_vector(&place, v)).transpose()?;
    Ok((row.get(0), Entry::new(row.get(1), vector, &document, memory)))
}

// ---------------------------------------------------------------- names

fn slug(value: &str, fallback: &str) -> String {
    let mut safe = String::new();
    for c in value.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            safe.push(c);
        } else if !safe.ends_with('\u{1}') {
            safe.push('\u{1}');
        }
    }
    let safe = safe.replace('\u{1}', "_");
    let safe = safe.trim_matches('_');
    let safe = if safe.is_empty() { fallback } else { safe };
    if safe.len() <= 48 {
        return safe.to_owned();
    }
    format!("{}_{}", &safe[..35], &sha256_hex(value.as_bytes())[..12])
}

fn shared_slug(value: &str) -> Result<String> {
    let mut out = String::new();
    for c in value.trim().to_lowercase().chars() {
        if c.is_whitespace() || "-./:_".contains(c) {
            if !out.ends_with('_') {
                out.push('_');
            }
        } else if c.is_ascii_alphanumeric() {
            out.push(c);
        } else {
            bail!("the shared namespace may only use letters, digits, spaces and _ - . / :");
        }
    }
    let out = out.trim_matches('_');
    if out.is_empty() {
        bail!("the shared namespace needs at least one letter or digit");
    }
    if out.len() <= 48 {
        return Ok(out.to_owned());
    }
    let digest = &sha256_hex(out.as_bytes())[..12];
    Ok(format!("{}_{digest}", out[..35].trim_end_matches('_')))
}

/// Keeps a name within PostgreSQL's 63-byte limit.
fn clamp(name: &str) -> String {
    if name.len() <= 63 {
        return name.to_owned();
    }
    format!("{}_{}", &name[..50], &sha256_hex(name.as_bytes())[..12])
}

/// The table prefix Python MemPalace gives the same palace and namespaces.
pub fn palace_key(s: &Settings) -> Result<String> {
    let namespace = s.namespace.as_deref().map(str::trim).filter(|v| !v.is_empty());
    let namespace = namespace.map(|n| slug(n, "namespace")).unwrap_or_default();
    let shared = s.shared_namespace.as_deref().map(str::trim).filter(|v| !v.is_empty());
    let key = match shared {
        Some(shared) => {
            let shared = shared_slug(shared)?;
            let digest = sha256_hex(format!("{namespace}\0{shared}").as_bytes());
            format!("{shared}_{}", &digest[..12])
        }
        None => sha256_hex(s.palace_path().as_bytes())[..16].to_owned(),
    };
    Ok(match namespace.is_empty() {
        true => format!("mempalace_{key}"),
        false => format!("mempalace_{namespace}_{key}"),
    })
}

pub(crate) fn lock_id(name: &str) -> i32 {
    u32::from_str_radix(&sha256_hex(name.as_bytes())[..8], 16).unwrap_or(0) as i32
}

// ---------------------------------------------------------------- setup

const SIDE_TABLES: &[&str] = &[
    "embedders",
    "revisions",
    "settings",
    "versions",
    "entities",
    "triples",
    "tunnels",
    "hallways",
    "documents",
    "events",
    "artifacts",
    "counted_palaces",
    "drawer_counts",
];

const SCHEMA_SQL: &str = r#"
CREATE SCHEMA IF NOT EXISTS rustypalace;
CREATE TABLE IF NOT EXISTS rustypalace.embedders (
    palace text NOT NULL, collection text NOT NULL, model text NOT NULL, dimension int NOT NULL,
    PRIMARY KEY (palace, collection));
CREATE TABLE IF NOT EXISTS rustypalace.revisions (
    seq bigserial PRIMARY KEY, palace text NOT NULL, collection text NOT NULL,
    drawer_id text NOT NULL, document text NOT NULL, metadata jsonb NOT NULL,
    replaced_at timestamptz NOT NULL DEFAULT now());
CREATE INDEX IF NOT EXISTS revisions_drawer ON rustypalace.revisions (palace, collection, drawer_id);
CREATE TABLE IF NOT EXISTS rustypalace.settings (
    palace text NOT NULL, key text NOT NULL, value jsonb NOT NULL, PRIMARY KEY (palace, key));
-- Counts the writes to an encrypted collection, so that programs that hold it in memory notice.
CREATE TABLE IF NOT EXISTS rustypalace.versions (
    palace text NOT NULL, collection text NOT NULL, version bigint NOT NULL,
    PRIMARY KEY (palace, collection));
CREATE TABLE IF NOT EXISTS rustypalace.entities (
    palace text NOT NULL, id text NOT NULL, name text NOT NULL, type text NOT NULL DEFAULT 'unknown',
    properties jsonb NOT NULL DEFAULT '{}', created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (palace, id));
CREATE TABLE IF NOT EXISTS rustypalace.triples (
    palace text NOT NULL, id text NOT NULL, subject text NOT NULL, predicate text NOT NULL,
    object text NOT NULL, valid_from text COLLATE "C", valid_to text COLLATE "C",
    confidence float8 NOT NULL DEFAULT 1, source_closet text, source_file text,
    source_drawer_id text, extracted_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (palace, id),
    FOREIGN KEY (palace, subject) REFERENCES rustypalace.entities (palace, id),
    FOREIGN KEY (palace, object) REFERENCES rustypalace.entities (palace, id));
CREATE INDEX IF NOT EXISTS triples_subject ON rustypalace.triples (palace, subject, predicate);
CREATE INDEX IF NOT EXISTS triples_object ON rustypalace.triples (palace, object);
CREATE UNIQUE INDEX IF NOT EXISTS triples_open
    ON rustypalace.triples (palace, subject, predicate, object) WHERE valid_to IS NULL;
CREATE TABLE IF NOT EXISTS rustypalace.tunnels (
    palace text NOT NULL, id text NOT NULL, source_wing text NOT NULL, source_room text NOT NULL,
    target_wing text NOT NULL, target_room text NOT NULL, label text NOT NULL DEFAULT '',
    source_drawer_id text, target_drawer_id text, traversals bigint NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (palace, id));
ALTER TABLE rustypalace.tunnels ADD COLUMN IF NOT EXISTS kind text NOT NULL DEFAULT 'explicit';
CREATE TABLE IF NOT EXISTS rustypalace.hallways (
    palace text NOT NULL, id text NOT NULL, wing text NOT NULL, entity_a text NOT NULL,
    entity_b text NOT NULL, count bigint NOT NULL, rooms jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (palace, id));
-- What miners sent with `mine-from`, one row for each document. `names` is no longer used, and stays so that
-- older backups fit.
CREATE TABLE IF NOT EXISTS rustypalace.documents (
    palace text NOT NULL, source text NOT NULL, miner text NOT NULL, wing text NOT NULL,
    room text NOT NULL, version text, digest text NOT NULL, drawers bigint NOT NULL,
    fields jsonb, names jsonb, PRIMARY KEY (palace, source));
CREATE INDEX IF NOT EXISTS documents_wing ON rustypalace.documents (palace, wing);
CREATE TABLE IF NOT EXISTS rustypalace.events (
    seq bigserial PRIMARY KEY, palace text NOT NULL, id text NOT NULL, type text NOT NULL,
    stream text NOT NULL, room text NOT NULL, topic text, from_agent text NOT NULL, to_agent text,
    correlation_id text, branch text, base_commit text, status text, body text NOT NULL DEFAULT '',
    metadata jsonb NOT NULL DEFAULT '{}', artifact_ids text[] NOT NULL DEFAULT '{}',
    created_at text COLLATE "C" NOT NULL, UNIQUE (palace, id));
CREATE INDEX IF NOT EXISTS events_stream ON rustypalace.events (palace, stream, seq);
CREATE INDEX IF NOT EXISTS events_correlation ON rustypalace.events (palace, correlation_id, seq);
CREATE INDEX IF NOT EXISTS events_to ON rustypalace.events (palace, to_agent, seq);
CREATE TABLE IF NOT EXISTS rustypalace.artifacts (
    palace text NOT NULL, id text NOT NULL, kind text NOT NULL, sha256 text NOT NULL,
    size_bytes bigint NOT NULL, content text NOT NULL, created_by text NOT NULL,
    created_at text NOT NULL, metadata jsonb NOT NULL DEFAULT '{}', PRIMARY KEY (palace, id));
-- Where an event was written, its number there, and a clock that orders events of all machines.
ALTER TABLE rustypalace.events ADD COLUMN IF NOT EXISTS origin_replica text,
    ADD COLUMN IF NOT EXISTS origin_seq bigint, ADD COLUMN IF NOT EXISTS hlc text COLLATE "C";
ALTER TABLE rustypalace.artifacts ADD COLUMN IF NOT EXISTS origin_replica text;
-- Shows that a fact of an encrypted palace was written with its key.
ALTER TABLE rustypalace.triples ADD COLUMN IF NOT EXISTS proof text;
CREATE UNIQUE INDEX IF NOT EXISTS events_origin
    ON rustypalace.events (palace, origin_replica, origin_seq);
CREATE INDEX IF NOT EXISTS events_clock ON rustypalace.events (palace, hlc);
CREATE OR REPLACE FUNCTION rustypalace.instant(value text) RETURNS timestamptz
    LANGUAGE plpgsql STABLE PARALLEL SAFE AS $$
BEGIN RETURN value::timestamptz; EXCEPTION WHEN others THEN RETURN NULL; END $$;
"#;

/// What the setup statements looked like when they last ran, so that they run only once.
const STATE_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS rustypalace.setup (part text PRIMARY KEY, digest text NOT NULL);
"#;

const SHARED_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS rustypalace.records (
    palace text NOT NULL, collection text NOT NULL, id text NOT NULL,
    document text NOT NULL DEFAULT '', metadata jsonb NOT NULL DEFAULT '{}',
    embedding vector, updated_at timestamptz, PRIMARY KEY (palace, collection, id));
ALTER TABLE rustypalace.records ADD COLUMN IF NOT EXISTS sealed_embedding bytea;
CREATE INDEX IF NOT EXISTS records_metadata ON rustypalace.records USING gin (metadata jsonb_path_ops);
"#;

impl Store {
    pub fn new(settings: &Settings) -> Result<Self> {
        if settings.rls && settings.layout != Layout::Shared {
            bail!("row-level security applies to the shared layout only; add --layout shared");
        }
        let key = palace_key(settings)?;
        if settings.uses_chroma() {
            if settings.rls || settings.layout != Layout::PerPalace {
                bail!("a palace in Chroma has no table layouts and no row-level security");
            }
            let mut local = Local::new(Path::new(&settings.palace_path()));
            local.min_free = settings.min_free_bytes();
            let local = Arc::new(local);
            let chroma = local::Collection::new(local, &settings.collection);
            return Ok(Self::with(settings.clone(), key, None, Some(chroma)));
        }
        let pool = crate::pg::pool(settings, &key)?;
        Ok(Self::with(settings.clone(), key, Some(pool), None))
    }

    fn with(
        settings: Settings,
        key: String,
        pool: Option<Pool>,
        chroma: Option<local::Collection>,
    ) -> Self {
        let collection = slug(&settings.collection, "collection");
        let (schema, name) = match settings.layout {
            Layout::PerPalace => (None, clamp(&format!("{key}_{collection}"))),
            Layout::Schema => (Some(clamp(&key)), clamp(&collection)),
            Layout::Shared => (Some("rustypalace".to_owned()), "records".to_owned()),
        };
        let table = match &schema {
            Some(s) => format!("{}.{}", quote_ident(s), quote_ident(&name)),
            None => quote_ident(&name),
        };
        let scope = match settings.layout {
            Layout::Shared => format!(
                "palace = {} AND collection = {}",
                quote_literal(&key),
                quote_literal(&settings.collection)
            ),
            _ => "TRUE".to_owned(),
        };
        let index_base = match settings.layout {
            Layout::Shared => format!("records_{key}_{collection}"),
            _ => name,
        };
        Self {
            pool,
            chroma,
            settings,
            palace_key: key,
            seal: None,
            memory: Default::default(),
            table,
            schema,
            holds_drawers: true,
            index_base,
            scope,
            dimension: Mutex::new(None),
            indexes: Mutex::new(None),
            version: Mutex::new(None),
            wings: Mutex::new(None),
            common: Mutex::new(None),
            uncounted: Mutex::new(None),
            held: Held::default(),
        }
    }

    /// Another collection of the same palace. It shares the connections.
    pub fn sibling(&self, collection: &str) -> Self {
        let settings = Settings { collection: collection.to_owned(), ..self.settings.clone() };
        let chroma = self.chroma.as_ref().map(|c| c.sibling(collection));
        let store = Self::with(settings, self.palace_key.clone(), self.pool.clone(), chroma);
        Self { holds_drawers: false, seal: self.seal.clone(), ..store }
    }

    pub async fn conn(&self) -> Result<Object> {
        let pool = self.pool.as_ref().context("this needs a palace in PostgreSQL")?;
        pool.get().await.map_err(pg::explain).map_err(|e| match &self.settings.dsn {
            Some(_) => e,
            None => e.context(
                "no address of a PostgreSQL server was given, and there is none on this machine. \
                 Name one with --dsn, or keep the palace in files with --storage chroma",
            ),
        })
    }

    /// One of the values that are kept with a palace.
    pub async fn setting(&self, key: &str) -> Result<Option<Value>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.local.setting(key));
        }
        let sql = "SELECT value FROM rustypalace.settings WHERE palace = $1 AND key = $2";
        let found = self.conn().await?.query_opt(sql, &[&self.palace_key, &key]).await?;
        Ok(found.map(|r| r.get(0)))
    }

    pub async fn set_setting(&self, key: &str, value: &Value) -> Result<()> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.local.set_setting(key, value.clone()));
        }
        let sql = "INSERT INTO rustypalace.settings VALUES ($1, $2, $3)
                   ON CONFLICT (palace, key) DO UPDATE SET value = EXCLUDED.value";
        self.conn().await?.execute(sql, &[&self.palace_key, &key, value]).await?;
        Ok(())
    }

    /// Fails when the storage does not answer.
    pub async fn ping(&self) -> Result<()> {
        match &self.chroma {
            Some(chroma) => blocking(|| chroma.exists()).map(drop),
            None => Ok(self.conn().await?.simple_query("SELECT 1").await.map(drop)?),
        }
    }

    /// Lets go of what is open or remembered.
    pub fn reconnect(&self) {
        if let Some(pool) = &self.pool {
            pool.retain(|_, _| false);
        }
        if let Some(chroma) = &self.chroma {
            chroma.local.forget();
        }
        self.forget();
    }

    /// The setup this configuration needs: a name, a digest and the statements.
    fn setup_parts(&self) -> Vec<(&'static str, String, String)> {
        let mut parts = vec![(
            "side tables",
            format!("{SCHEMA_SQL}{STATE_SQL}{}{}", counts::setup(), held::SETUP),
        )];
        if self.settings.layout == Layout::Shared {
            parts.push(("shared table", SHARED_SQL.to_owned()));
        }
        if self.settings.rls {
            let policies = SIDE_TABLES.iter().chain(&["records"]).map(|table| {
                format!(
                    "ALTER TABLE rustypalace.{table} ENABLE ROW LEVEL SECURITY;
                     ALTER TABLE rustypalace.{table} FORCE ROW LEVEL SECURITY;
                     DROP POLICY IF EXISTS palace_scope ON rustypalace.{table};
                     CREATE POLICY palace_scope ON rustypalace.{table}
                         USING (palace = current_setting('rustypalace.palace', true))
                         WITH CHECK (palace = current_setting('rustypalace.palace', true));"
                )
            });
            parts.push(("row security", policies.collect()));
        }
        parts.into_iter().map(|(name, sql)| (name, sha256_hex(sql.as_bytes()), sql)).collect()
    }

    async fn setup_state(client: &impl GenericClient) -> Result<HashMap<String, String>> {
        let sql = "SELECT to_regclass('rustypalace.setup') IS NOT NULL";
        if !client.query_one(sql, &[]).await?.get::<_, bool>(0) {
            return Ok(HashMap::new());
        }
        let rows = client.query("SELECT part, digest FROM rustypalace.setup", &[]).await?;
        Ok(rows.iter().map(|r| (r.get(0), r.get(1))).collect())
    }

    /// Creates the extension, side tables and policies. Safe to run from many processes at once.
    ///
    /// A finished setup is left alone: even `CREATE INDEX IF NOT EXISTS` locks the table before
    /// it looks, which would stall writers and can deadlock with a concurrent index build.
    pub async fn init(&self) -> Result<()> {
        if self.chroma.is_some() {
            return Ok(());
        }
        let parts = self.setup_parts();
        let mut conn = self.conn().await?;
        let ready = Self::setup_state(&conn).await?;
        if parts.iter().all(|(part, digest, _)| ready.get(*part) == Some(digest)) {
            return Ok(());
        }
        let tx = conn.transaction().await?;
        tx.execute("SELECT pg_advisory_xact_lock($1, 0)", &[&LOCK_CLASS]).await?;
        let found =
            tx.query_opt("SELECT 1 FROM pg_extension WHERE extname = 'vector'", &[]).await?;
        if found.is_none() {
            tx.batch_execute("CREATE EXTENSION vector").await.context(
                "the pgvector extension is missing. Install it on the server, then have a \
                 database owner run CREATE EXTENSION vector",
            )?;
        }
        // Another process may have finished while this one waited for the lock.
        let ready = Self::setup_state(&tx).await?;
        for (part, digest, sql) in &parts {
            if ready.get(*part) == Some(digest) {
                continue;
            }
            tx.batch_execute(sql).await.with_context(|| format!("cannot set up {part}"))?;
            tx.execute(
                "INSERT INTO rustypalace.setup VALUES ($1, $2)
                 ON CONFLICT (part) DO UPDATE SET digest = EXCLUDED.digest",
                &[part, digest],
            )
            .await?;
        }
        tx.commit().await?;
        Ok(())
    }

    pub async fn vector_version(&self) -> Result<(u32, u32)> {
        if let Some(v) = *self.version.lock().unwrap() {
            return Ok(v);
        }
        let sql = "SELECT extversion FROM pg_extension WHERE extname = 'vector'";
        let row = self.conn().await?.query_opt(sql, &[]).await?;
        let text: String = row.context("the pgvector extension is not installed")?.get(0);
        let mut parts = text.split('.').map(|p| p.parse().unwrap_or(0));
        let version = (parts.next().unwrap_or(0), parts.next().unwrap_or(0));
        *self.version.lock().unwrap() = Some(version);
        Ok(version)
    }

    pub async fn exists(&self) -> Result<bool> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.exists());
        }
        let row = self.conn().await?;
        Ok(row.query_one("SELECT to_regclass($1) IS NOT NULL", &[&self.table]).await?.get(0))
    }

    /// Vector size of this collection, or `None` before the first write.
    pub async fn dimension(&self) -> Result<Option<usize>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.dimension());
        }
        if let Some(d) = *self.dimension.lock().unwrap() {
            return Ok(Some(d));
        }
        if !self.exists().await? {
            return Ok(None);
        }
        let conn = self.conn().await?;
        let found: Option<i32> = if self.settings.layout == Layout::Shared && self.seal.is_some() {
            // The vectors are encrypted, but the first one's size was written down.
            let sql = "SELECT dimension FROM rustypalace.embedders
                       WHERE palace = $1 AND collection = $2";
            let row = conn.query_opt(sql, &[&self.palace_key, &self.settings.collection]).await?;
            row.map(|r| r.get(0))
        } else if self.settings.layout == Layout::Shared {
            let sql = format!(
                "SELECT vector_dims(embedding) FROM {} WHERE {} AND embedding IS NOT NULL LIMIT 1",
                self.table, self.scope
            );
            conn.query_opt(&sql, &[]).await?.map(|r| r.get(0))
        } else {
            let sql = "SELECT atttypmod FROM pg_attribute \
                       WHERE attrelid = to_regclass($1) AND attname = 'embedding'";
            let row = conn.query_opt(sql, &[&self.table]).await?;
            row.map(|r| r.get::<_, i32>(0)).filter(|d| *d > 0)
        };
        let found = found.map(|d| d as usize);
        *self.dimension.lock().unwrap() = found;
        Ok(found)
    }

    /// Drops cached facts about the table, for use after something else changed the database.
    pub fn forget(&self) {
        *self.dimension.lock().unwrap() = None;
        *self.indexes.lock().unwrap() = None;
        *self.version.lock().unwrap() = None;
        *self.wings.lock().unwrap() = None;
        *self.common.lock().unwrap() = None;
        *self.uncounted.lock().unwrap() = None;
    }

    /// Refuses vectors from another model: distances between two models mean nothing.
    pub async fn check_model(&self, model: &str, dimension: usize, record: bool) -> Result<()> {
        if let Some(have) = self.dimension().await?
            && have != dimension
        {
            bail!("this palace holds {have}-dimension vectors, but {model} makes {dimension}");
        }
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.check_model(model, dimension, record));
        }
        let conn = self.conn().await?;
        let args: [&(dyn tokio_postgres::types::ToSql + Sync); 2] =
            [&self.palace_key, &self.settings.collection];
        if record {
            conn.execute(
                "INSERT INTO rustypalace.embedders VALUES ($1, $2, $3, $4) ON CONFLICT DO NOTHING",
                &[args[0], args[1], &model, &(dimension as i32)],
            )
            .await?;
        }
        let sql = "SELECT model FROM rustypalace.embedders WHERE palace = $1 AND collection = $2";
        if let Some(row) = conn.query_opt(sql, &args).await? {
            let have: String = row.get(0);
            if have != model {
                bail!("this palace was filed with {have}, not {model}; use the same embedder");
            }
        }
        Ok(())
    }

    async fn ensure_table(&self, dimension: usize) -> Result<()> {
        if self.settings.layout == Layout::Shared || self.exists().await? {
            return Ok(());
        }
        let mut conn = self.conn().await?;
        let mut tx = conn.transaction().await?;
        let lock = lock_id(&self.table);
        tx.execute("SELECT pg_advisory_xact_lock($1, $2)", &[&LOCK_CLASS, &lock]).await?;
        self.make_table(&mut tx, dimension, self.seal.is_some()).await?;
        tx.commit().await?;
        Ok(())
    }

    /// Makes the table of a palace that does not share one.
    pub(crate) async fn make_table(
        &self,
        tx: &mut Transaction<'_>,
        dimension: usize,
        sealed: bool,
    ) -> Result<()> {
        if let Some(schema) = &self.schema {
            tx.batch_execute(&format!("CREATE SCHEMA IF NOT EXISTS {}", quote_ident(schema)))
                .await?;
        }
        let index = quote_ident(&clamp(&format!("{}_metadata_idx", self.index_base)));
        tx.batch_execute(&format!(
            "CREATE TABLE IF NOT EXISTS {table} (id text PRIMARY KEY,
                 document text NOT NULL DEFAULT '', metadata jsonb NOT NULL DEFAULT '{{}}',
                 embedding vector({dimension}), updated_at timestamptz{sealed});
             CREATE INDEX IF NOT EXISTS {index} ON {table} USING gin (metadata jsonb_path_ops);
             CREATE INDEX IF NOT EXISTS {wings} ON {table} ((metadata->>'wing'), id);",
            wings = quote_ident(&self.index_name("wing")),
            table = self.table,
            sealed = if sealed { ", sealed_embedding bytea" } else { "" },
        ))
        .await?;
        // Asked in this way because another program may have made it a moment ago, and
        // `to_regclass` can take a while to notice.
        let sql =
            "SELECT xmin = pg_current_xact_id()::xid FROM pg_class WHERE oid = to_regclass($1)";
        let is_new: bool = tx.query_one(sql, &[&self.table]).await?.get(0);
        if is_new && self.holds_drawers {
            self.count_from_the_start(tx).await?;
        }
        Ok(())
    }

    // ------------------------------------------------------------ writes

    /// Inserts or replaces drawers in one statement, after making the other changes.
    /// Everything commits together, so a reader never sees half of a re-mined file.
    pub async fn upsert(
        &self,
        model: &str,
        rows: &[NewDrawer],
        vectors: Vec<Vec<f32>>,
        change: Change,
    ) -> Result<()> {
        if rows.len() != vectors.len() {
            bail!("got {} vectors for {} drawers", vectors.len(), rows.len());
        }
        if let Some(first) = vectors.first() {
            if vectors.iter().any(|v| v.len() != first.len()) {
                bail!("the embedder returned vectors of different sizes");
            }
            self.check_model(model, first.len(), true).await?;
            if self.chroma.is_none() {
                self.ensure_table(first.len()).await?;
            }
        } else if !self.exists().await? {
            return Ok(());
        }
        let mut last: HashMap<&str, usize> = HashMap::new();
        for (i, row) in rows.iter().enumerate() {
            if row.id.contains('\0') {
                bail!("a drawer id cannot contain a null byte");
            }
            last.insert(&row.id, i);
        }
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.upsert(model, rows, &vectors, &change));
        }
        let (mut ids, mut docs, mut metas) = (vec![], vec![], vec![]);
        let (mut vecs, mut sealed): (Vec<Vector>, Vec<Vec<u8>>) = (vec![], vec![]);
        for (i, (row, vector)) in rows.iter().zip(vectors).enumerate() {
            if last[row.id.as_str()] != i {
                continue;
            }
            let (doc, meta) = self.encode(&row.id, &row.document, &row.metadata)?;
            ids.push(row.id.clone());
            docs.push(doc);
            metas.push(meta);
            match &self.seal {
                Some(seal) => sealed.push(seal.close_vector(&self.place(&row.id), &vector)?),
                None => vecs.push(Vector::from(vector)),
            }
        }
        let mut conn = self.conn().await?;
        let tx = conn.transaction().await?;
        let mut ledger = self.ledger(&tx).await?;
        self.drop_summaries(&tx, &mut ledger, &[ids.as_slice(), &change.delete].concat()).await?;
        for (id, document, meta) in &change.journal {
            let meta = Value::Object(meta.clone());
            self.write_revision(&tx, &mut ledger, id, document, &meta).await?;
        }
        // What each row that changes is known by, before and after.
        let restamped: Vec<String> = change.restamp.iter().map(|(id, _)| id.clone()).collect();
        let touched = [ids.as_slice(), &change.delete, &restamped].concat();
        let old = self.tags(&tx, &ledger, &touched).await?;
        let mut new = old.clone();
        for id in &change.delete {
            new.remove(id);
        }
        if !change.delete.is_empty() {
            let sql = format!("DELETE FROM {} WHERE {} AND id = ANY($1)", self.table, self.scope);
            tx.execute(&sql, &[&change.delete]).await?;
        }
        if !change.restamp.is_empty() {
            let (mut ids, mut metas) = (vec![], vec![]);
            for (id, meta) in &change.restamp {
                ids.push(id);
                let (_, meta) = self.encode(id, "", meta)?;
                if let Some(tags) = new.get_mut(id) {
                    tags.meta = seal::tail(Seal::sealed_part(&meta)).to_owned();
                }
                metas.push(meta);
            }
            // The mark for escaped text belongs to the stored text, which does not change.
            let sql = format!(
                "UPDATE {} SET updated_at = now(), metadata = r.m || CASE WHEN metadata ? $3
                     THEN jsonb_build_object($3::text, 1) ELSE '{{}}' END
                 FROM unnest($1::text[], $2::jsonb[]) AS r(i, m) WHERE {} AND id = r.i",
                self.table, self.scope
            );
            tx.execute(&sql, &[&ids, &metas, &text::ESCAPE_FLAG]).await?;
        }
        let (columns, values, conflict) = match self.settings.layout {
            Layout::Shared => (
                "palace, collection, ",
                format!(
                    "{}, {}, ",
                    quote_literal(&self.palace_key),
                    quote_literal(&self.settings.collection)
                ),
                "palace, collection, id",
            ),
            _ => ("", String::new(), "id"),
        };
        let (column, kind) = match self.seal {
            Some(_) => ("sealed_embedding", "bytea"),
            None => ("embedding", "vector"),
        };
        let sql = format!(
            "INSERT INTO {} ({columns}id, document, metadata, {column}, updated_at)
             SELECT {values}i, d, m, e, now()
             FROM unnest($1::text[], $2::text[], $3::jsonb[], $4::{kind}[]) AS r(i, d, m, e)
             ON CONFLICT ({conflict}) DO UPDATE SET document = EXCLUDED.document,
                 metadata = EXCLUDED.metadata, {column} = EXCLUDED.{column},
                 updated_at = EXCLUDED.updated_at",
            self.table
        );
        for (i, sealed) in sealed.iter().enumerate() {
            let tags = Tags {
                text: seal::tail(&docs[i]).to_owned(),
                meta: seal::tail(Seal::sealed_part(&metas[i])).to_owned(),
                vector: ledger::vector_tag(sealed),
            };
            new.insert(ids[i].clone(), tags);
        }
        self.enter(&mut ledger, &old, &new);
        if !ids.is_empty() && self.seal.is_some() {
            tx.execute(&sql, &[&ids, &docs, &metas, &sealed]).await?;
        } else if !ids.is_empty() {
            tx.execute(&sql, &[&ids, &docs, &metas, &vecs]).await?;
        }
        self.count_write(&tx).await?;
        let settled = ledger.settle(self, &tx).await?;
        tx.commit().await?;
        self.remember_tallies(settled);
        self.note_wings(
            rows.iter().map(|r| &r.metadata).chain(change.restamp.iter().map(|(_, m)| m)),
        );
        Ok(())
    }

    /// Changes metadata only, keeping text and vectors.
    pub async fn set_metadata(&self, drawers: &[Drawer]) -> Result<()> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.set_metadata(drawers));
        }
        let mut conn = self.conn().await?;
        let tx = conn.transaction().await?;
        let sql = format!(
            "UPDATE {} SET metadata = $2, updated_at = now() WHERE {} AND id = $1",
            self.table, self.scope
        );
        let ids: Vec<String> = drawers.iter().map(|d| d.id.clone()).collect();
        let mut ledger = self.ledger(&tx).await?;
        self.drop_summaries(&tx, &mut ledger, &ids).await?;
        let old = self.tags(&tx, &ledger, &ids).await?;
        let mut new = old.clone();
        for d in drawers {
            let (_, meta) = self.encode(&d.id, &d.document, &d.metadata)?;
            if let Some(tags) = new.get_mut(&d.id) {
                tags.meta = seal::tail(Seal::sealed_part(&meta)).to_owned();
            }
            tx.execute(&sql, &[&d.id, &meta]).await?;
        }
        self.enter(&mut ledger, &old, &new);
        let settled = ledger.settle(self, &tx).await?;
        tx.commit().await?;
        self.remember_tallies(settled);
        self.note_wings(drawers.iter().map(|d| &d.metadata));
        Ok(())
    }

    pub async fn delete(&self, ids: &[String]) -> Result<u64> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.delete(ids));
        }
        if ids.is_empty() || !self.exists().await? {
            return Ok(0);
        }
        let sql = format!("DELETE FROM {} WHERE {} AND id = ANY($1)", self.table, self.scope);
        let mut conn = self.conn().await?;
        let tx = conn.transaction().await?;
        let mut ledger = self.ledger(&tx).await?;
        self.drop_summaries(&tx, &mut ledger, ids).await?;
        let old = self.tags(&tx, &ledger, ids).await?;
        self.enter(&mut ledger, &old, &HashMap::new());
        let deleted = tx.execute(&sql, &[&ids]).await?;
        self.count_write(&tx).await?;
        let settled = ledger.settle(self, &tx).await?;
        tx.commit().await?;
        self.remember_tallies(settled);
        Ok(deleted)
    }

    /// What the rows with these ids are known by. Empty when there is no tally to keep.
    async fn tags(
        &self,
        tx: &Transaction<'_>,
        ledger: &Ledger,
        ids: &[String],
    ) -> Result<HashMap<String, Tags>> {
        if ids.is_empty() || !ledger.is_kept() {
            return Ok(HashMap::new());
        }
        let sql = format!(
            "SELECT id, right(document, 24), right(coalesce(metadata->>'_sealed', ''), 24),
                 coalesce(encode(substr(sealed_embedding,
                     greatest(octet_length(sealed_embedding) - 15, 1)), 'hex'), '')
             FROM {} WHERE {} AND id = ANY($1)",
            self.table, self.scope
        );
        let rows = tx.query(&sql, &[&ids]).await?;
        let tags = |r: &Row| Tags { text: r.get(1), meta: r.get(2), vector: r.get(3) };
        Ok(rows.iter().map(|r| (r.get(0), tags(r))).collect())
    }

    /// The same as one text for each row of the collection, after its id.
    pub(crate) fn tags_sql(&self) -> String {
        format!("SELECT id, {} FROM {} WHERE {}", ledger::DRAWER_TAG, self.table, self.scope)
    }

    fn enter(&self, ledger: &mut Ledger, old: &HashMap<String, Tags>, new: &HashMap<String, Tags>) {
        if !ledger.is_kept() {
            return;
        }
        let part = ledger::drawers(&self.settings.collection);
        for (id, tags) in old {
            ledger.take(self, &part, id, &tags.join());
        }
        for (id, tags) in new {
            ledger.add(self, &part, id, &tags.join());
        }
    }

    pub(crate) async fn exists_in(&self, tx: &Transaction<'_>) -> Result<bool> {
        let sql = "SELECT to_regclass($1) IS NOT NULL";
        Ok(tx.query_one(sql, &[&self.table]).await?.get(0))
    }

    /// Rows of an encrypted collection as they are stored, in the order of their ids.
    pub(crate) async fn sealed_rows(
        &self,
        tx: &Transaction<'_>,
        after: &str,
        limit: i64,
    ) -> Result<Vec<Row>> {
        let sql = format!(
            "SELECT id, document, metadata, sealed_embedding FROM {} WHERE {} AND id > $1
             ORDER BY id LIMIT $2",
            self.table, self.scope
        );
        Ok(tx.query(&sql, &[&after, &limit]).await?)
    }

    pub(crate) async fn delete_row(&self, tx: &Transaction<'_>, id: &str) -> Result<()> {
        let sql = format!("DELETE FROM {} WHERE {} AND id = $1", self.table, self.scope);
        tx.execute(&sql, &[&id]).await?;
        self.count_write(tx).await
    }

    /// Encrypts rows again that were encrypted by `old`.
    pub(crate) async fn reseal(
        &self,
        tx: &Transaction<'_>,
        old: &Seal,
        rows: &[Row],
    ) -> Result<()> {
        let new = self.seal.as_ref().context("this palace is not encrypted")?;
        let (mut ids, mut docs, mut metas, mut vectors) = (vec![], vec![], vec![], vec![]);
        for row in rows {
            let id: String = row.get(0);
            let place = self.place(&id);
            let (text, meta) = old.reveal_drawer(&place, row.get(1), row.get(2))?;
            let (text, meta) = new.close_drawer(&place, &text, meta)?;
            let vector = row
                .get::<_, Option<&[u8]>>(3)
                .map(|v| new.close_vector(&place, &old.reveal_vector(&place, v)?));
            ids.push(id);
            docs.push(text);
            metas.push(meta);
            vectors.push(vector.transpose()?);
        }
        let sql = format!(
            "UPDATE {} SET document = r.d, metadata = r.m, sealed_embedding = r.e
             FROM unnest($1::text[], $2::text[], $3::jsonb[], $4::bytea[]) AS r(i, d, m, e)
             WHERE {} AND id = r.i",
            self.table, self.scope
        );
        tx.execute(&sql, &[&ids, &docs, &metas, &vectors]).await?;
        self.count_write(tx).await
    }

    /// Tells programs that hold this encrypted collection in memory to look for changes.
    async fn count_write(&self, tx: &Transaction<'_>) -> Result<()> {
        if self.seal.is_some() {
            let sql = "INSERT INTO rustypalace.versions AS v VALUES ($1, $2, 1)
                       ON CONFLICT (palace, collection) DO UPDATE SET version = v.version + 1";
            tx.execute(sql, &[&self.palace_key, &self.settings.collection]).await?;
        }
        Ok(())
    }

    /// Brings the drawers of an encrypted collection into memory, or only what changed since.
    async fn remember(&self, seal: &Arc<Seal>) -> Result<tokio::sync::RwLockReadGuard<'_, Memory>> {
        const PART: usize = 2_000;
        let sql = "SELECT version FROM rustypalace.versions WHERE palace = $1 AND collection = $2";
        let conn = self.conn().await?;
        let row = conn.query_opt(sql, &[&self.palace_key, &self.settings.collection]).await?;
        let version: i64 = row.map_or(0, |r| r.get(0));
        let current = self.memory.read().await;
        if current.seen.is_some_and(|seen| seen >= version) {
            return Ok(current);
        }
        drop(current);
        let mut memory = self.memory.write().await;
        let first = memory.seen.is_none();
        if memory.seen.is_none_or(|seen| seen < version) {
            // Counted before the rows are read, so a write in between is looked for again.
            let sql =
                format!("SELECT id, xmin::text::bigint FROM {} WHERE {}", self.table, self.scope);
            let rows = conn.query(&sql, &[]).await?;
            let now: HashMap<String, i64> = rows.iter().map(|r| (r.get(0), r.get(1))).collect();
            memory.rows.retain(|id, _| now.contains_key(id));
            let known = |id: &String, v: i64| memory.rows.get(id).is_some_and(|e| e.version == v);
            let changed: Vec<String> =
                now.into_iter().filter(|(id, v)| !known(id, *v)).map(|(id, _)| id).collect();
            let sql = format!(
                "SELECT id, xmin::text::bigint, document, metadata, sealed_embedding
                 FROM {} WHERE {} AND id = ANY($1)",
                self.table, self.scope
            );
            let mut jobs = tokio::task::JoinSet::new();
            let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
            for part in changed.chunks(PART) {
                if jobs.len() >= workers {
                    self.keep(&mut memory, jobs.join_next().await)?;
                }
                let rows = conn.query(&sql, &[&part]).await?;
                let (seal, collection) = (seal.clone(), self.settings.collection.clone());
                jobs.spawn_blocking(move || {
                    let open = |row| open_entry(&seal, &collection, row);
                    rows.iter().map(open).collect::<Result<Vec<_>>>()
                });
            }
            while let Some(done) = jobs.join_next().await {
                self.keep(&mut memory, Some(done))?;
            }
            memory.seen = Some(version);
        }
        drop(conn);
        if first {
            // Rows that are gone or out of date do not show by themselves.
            self.check_tallies(Some(&ledger::drawers(&self.settings.collection))).await?;
        }
        Ok(memory.downgrade())
    }

    fn keep(&self, memory: &mut Memory, done: Option<Opened>) -> Result<()> {
        if let Some(done) = done {
            memory.rows.extend(done??);
        }
        Ok(())
    }

    /// The ids that a query covers, or `None` when it covers every memory.
    async fn covered(&self, query: &Query) -> Result<Option<HashSet<String>>> {
        if query.filter.is_none() && query.since.is_none() && query.before.is_none() {
            return Ok(None);
        }
        let mut p = Params::default();
        let filter = self.where_sql(query, &mut p)?;
        let sql = format!("SELECT id FROM {} WHERE {filter}", self.table);
        let rows = self.conn().await?.query(&sql, &p.refs()).await?;
        Ok(Some(rows.iter().map(|r| r.get(0)).collect()))
    }

    /// Reads the drawers that a search in memory found, in its order.
    async fn fetch(&self, found: Vec<(String, Option<f64>)>) -> Result<Vec<Drawer>> {
        let ids: Vec<String> = found.iter().map(|(id, _)| id.clone()).collect();
        let rows = self.get(&ids).await?.into_iter();
        let mut rows: HashMap<String, Drawer> = rows.map(|d| (d.id.clone(), d)).collect();
        let place = |(id, distance)| Some(Drawer { distance, ..rows.remove::<String>(&id)? });
        Ok(found.into_iter().filter_map(place).collect())
    }

    /// Deletes the summaries of drawers that change, because they tell the old text and place.
    async fn drop_summaries(
        &self,
        tx: &Transaction<'_>,
        ledger: &mut Ledger,
        ids: &[String],
    ) -> Result<()> {
        if ids.is_empty() || !self.holds_drawers {
            return Ok(());
        }
        let summaries = self.sibling(SUMMARIES);
        if summaries.exists_in(tx).await? {
            let old = summaries.tags(tx, ledger, ids).await?;
            summaries.enter(ledger, &old, &HashMap::new());
            let sql = format!(
                "DELETE FROM {} WHERE {} AND id = ANY($1)",
                summaries.table, summaries.scope
            );
            tx.execute(&sql, &[&ids]).await?;
        }
        Ok(())
    }

    /// Adds `patch` to the metadata of the rows that `filter` and `rows` name. Rows that mark a
    /// finished file change too, but only drawers are counted.
    pub async fn retag(
        &self,
        tx: &Transaction<'_>,
        ledger: &mut Ledger,
        filter: &Value,
        rows: Rows<'_>,
        patch: &Value,
    ) -> Result<u64> {
        if !self.exists_in(tx).await? {
            return Ok(0);
        }
        let mut p = Params::default();
        // The labels of an encrypted drawer are bound to its text, so the server cannot change them.
        let given = if self.bound().is_some() { &json!({}) } else { patch };
        let shown = p.push(given.clone());
        let mut filter = to_sql(filter, &mut p)?;
        match rows {
            Rows::All => {}
            Rows::Ids(ids) => filter += &format!(" AND id = ANY({})", p.push(ids.to_vec())),
            Rows::Sources(sources) => {
                let sources = p.push(sources.to_vec());
                filter += &format!(" AND metadata->>'source_file' = ANY({sources})");
            }
        }
        let sql = format!(
            "UPDATE {} SET metadata = metadata || {shown}, updated_at = now()
             WHERE {} AND {filter} RETURNING id, {NOT_BOOKKEEPING}, metadata",
            self.table, self.scope
        );
        let changed = tx.query(&sql, &p.refs()).await?;
        let ids: Vec<String> = changed.iter().map(|r| r.get(0)).collect();
        self.drop_summaries(tx, ledger, &ids).await?;
        if let Some(seal) = self.bound() {
            let old = self.tags(tx, ledger, &ids).await?;
            let mut new = old.clone();
            let mut metas = Vec::new();
            for row in &changed {
                let (id, meta): (&str, Value) = (row.get(0), row.get(2));
                let mut meta = seal
                    .reveal_metadata(&self.place(id), meta)
                    .with_context(|| format!("cannot open the drawer {id}"))?;
                for (key, value) in patch.as_object().into_iter().flatten() {
                    meta[key] = value.clone();
                }
                let meta = seal.close_metadata(&self.place(id), meta)?;
                if let Some(tags) = new.get_mut(id) {
                    tags.meta = seal::tail(Seal::sealed_part(&meta)).to_owned();
                }
                metas.push(meta);
            }
            let sql = format!(
                "UPDATE {} SET metadata = r.m FROM unnest($1::text[], $2::jsonb[]) AS r(i, m)
                 WHERE {} AND id = r.i",
                self.table, self.scope
            );
            tx.execute(&sql, &[&ids, &metas]).await?;
            self.enter(ledger, &old, &new);
        }
        *self.wings.lock().unwrap() = None;
        Ok(changed.iter().filter(|r| r.get(1)).count() as u64)
    }

    /// A drawer's text and metadata as they are stored.
    fn encode(
        &self,
        id: &str,
        document: &str,
        meta: &Map<String, Value>,
    ) -> Result<(String, Value)> {
        let (document, meta) = text::encode_record(document, meta)?;
        match &self.seal {
            Some(seal) => seal.close_drawer(&self.place(id), &document, meta),
            None => Ok((document, meta)),
        }
    }

    /// Text that is stored outside drawers. An encrypted palace encrypts it, so that it only opens
    /// at the same `place`.
    pub fn hide(&self, place: &str, text: &str) -> Result<String> {
        self.seal.as_ref().map_or_else(|| Ok(text.to_owned()), |s| s.close(place, text))
    }

    pub fn reveal(&self, place: &str, text: String) -> Result<String> {
        let Some(seal) = &self.seal else { return Ok(text) };
        seal.reveal(place, &text).with_context(|| format!("cannot open {place}"))
    }

    pub fn hide_value(&self, place: &str, value: &Value) -> Result<Value> {
        self.seal.as_ref().map_or_else(|| Ok(value.clone()), |s| s.close_value(place, value))
    }

    pub fn reveal_value(&self, place: &str, value: Value) -> Result<Value> {
        match &self.seal {
            Some(seal) => {
                seal.reveal_value(place, &value).with_context(|| format!("cannot open {place}"))
            }
            None => Ok(value),
        }
    }

    /// Text to make an id from. The id of an encrypted text must not let anyone check a guess.
    pub fn private(&self, text: &str) -> String {
        self.seal.as_ref().map_or_else(|| text.to_owned(), |s| s.digest(text))
    }

    pub(crate) fn revision_place(collection: &str, id: &str) -> String {
        format!("revisions/{collection}/{id}")
    }

    /// The id, the text and the metadata of an earlier version.
    pub(crate) fn open_revision(&self, row: &Row) -> Result<(String, String, Value)> {
        let id: String = row.get("drawer_id");
        let (text, meta): (String, Value) = (row.get("document"), row.get("metadata"));
        let (text, meta) = match &self.seal {
            Some(seal) => {
                let place = Self::revision_place(row.get("collection"), &id);
                seal.reveal_drawer(&place, &text, meta)?
            }
            None => (text, meta),
        };
        Ok((id, text, meta))
    }

    async fn write_revision(
        &self,
        conn: &Transaction<'_>,
        ledger: &mut Ledger,
        id: &str,
        document: &str,
        meta: &Value,
    ) -> Result<()> {
        let document = document.replace('\0', "\u{FFFD}");
        let sql =
            "INSERT INTO rustypalace.revisions (palace, collection, drawer_id, document, metadata)
                   VALUES ($1, $2, $3, $4, $5)";
        let c = &self.settings.collection;
        let (document, meta) = match &self.seal {
            Some(seal) => {
                seal.close_drawer(&Self::revision_place(c, id), &document, meta.clone())?
            }
            None => (document, meta.clone()),
        };
        let tag = ledger::tag(&document, &meta);
        ledger.add(self, ledger::REVISIONS, &format!("{c}/{id}"), &tag);
        conn.execute(sql, &[&self.palace_key, c, &id, &document, &meta]).await?;
        Ok(())
    }

    pub async fn save_revision(&self, drawer_id: &str, document: &str, meta: &Value) -> Result<()> {
        if let Some(chroma) = &self.chroma {
            let meta = meta.as_object().cloned().unwrap_or_default();
            let text = (drawer_id.to_owned(), document.to_owned(), meta);
            return blocking(|| chroma.local.keep_revisions(&[text]));
        }
        let mut conn = self.conn().await?;
        let tx = conn.transaction().await?;
        let mut ledger = self.ledger(&tx).await?;
        self.write_revision(&tx, &mut ledger, drawer_id, document, meta).await?;
        let settled = ledger.settle(self, &tx).await?;
        tx.commit().await?;
        self.remember_tallies(settled);
        Ok(())
    }

    /// Adds an earlier text from another palace, unless it is here already.
    pub async fn restore_revision(
        &self,
        id: &str,
        document: &str,
        meta: &Value,
        at: DateTime<Utc>,
    ) -> Result<bool> {
        let mut conn = self.conn().await?;
        let c = &self.settings.collection;
        let sql = "SELECT 1 FROM rustypalace.revisions
                   WHERE palace = $1 AND collection = $2 AND drawer_id = $3 AND replaced_at = $4";
        if conn.query_opt(sql, &[&self.palace_key, c, &id, &at]).await?.is_some() {
            return Ok(false);
        }
        let tx = conn.transaction().await?;
        let mut ledger = self.ledger(&tx).await?;
        self.write_revision(&tx, &mut ledger, id, document, meta).await?;
        let sql = "UPDATE rustypalace.revisions SET replaced_at = $4
                   WHERE palace = $1 AND collection = $2 AND drawer_id = $3 AND replaced_at = now()";
        tx.execute(sql, &[&self.palace_key, c, &id, &at]).await?;
        let settled = ledger.settle(self, &tx).await?;
        tx.commit().await?;
        self.remember_tallies(settled);
        Ok(true)
    }

    pub async fn drop_revisions(&self, ids: &[String]) -> Result<u64> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.local.drop_revisions(ids));
        }
        let sql = format!(
            "DELETE FROM rustypalace.revisions
             WHERE palace = $1 AND collection = $2 AND drawer_id = ANY($3)
             RETURNING collection || '/' || drawer_id, {}",
            ledger::REVISION_TAG
        );
        let mut conn = self.conn().await?;
        let tx = conn.transaction().await?;
        let mut ledger = self.ledger(&tx).await?;
        let gone = tx.query(&sql, &[&self.palace_key, &self.settings.collection, &ids]).await?;
        ledger.take_rows(self, ledger::REVISIONS, &gone);
        let settled = ledger.settle(self, &tx).await?;
        tx.commit().await?;
        self.remember_tallies(settled);
        Ok(gone.len() as u64)
    }

    // ------------------------------------------------------------ reads

    pub(crate) fn row(&self, row: &Row) -> Result<Drawer> {
        let (mut document, mut metadata): (String, Value) = (row.get(1), row.get(2));
        if let Some(seal) = &self.seal {
            (document, metadata) =
                seal.reveal_drawer(&self.place(row.get(0)), &document, metadata)?;
        }
        let (document, metadata) = text::decode_record(document, metadata);
        Ok(Drawer { id: row.get(0), document, metadata, distance: row.get(3) })
    }

    pub(crate) fn where_sql(&self, query: &Query, params: &mut Params) -> Result<String> {
        let mut sql = format!("{} AND {NOT_BOOKKEEPING}", self.scope);
        if let Some(filter) = &query.filter {
            sql += &format!(" AND {}", to_sql(filter, params)?);
        }
        for (bound, op) in [(query.since, ">="), (query.before, "<")] {
            if let Some(at) = bound {
                let p = params.push(at);
                sql += &format!(" AND rustypalace.instant(metadata->>'filed_at') {op} {p}");
            }
        }
        if let Some(after) = &query.after {
            sql += &format!(" AND id > {}", params.push(after.clone()));
        }
        Ok(sql)
    }

    /// Which of these drawers are stored.
    pub async fn known(&self, ids: &[String]) -> Result<HashSet<String>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.known(ids));
        }
        if ids.is_empty() || !self.exists().await? {
            return Ok(HashSet::new());
        }
        let sql = format!("SELECT id FROM {} WHERE {} AND id = ANY($1)", self.table, self.scope);
        let rows = self.conn().await?.query(&sql, &[&ids]).await?;
        Ok(rows.iter().map(|r| r.get(0)).collect())
    }

    pub async fn get(&self, ids: &[String]) -> Result<Vec<Drawer>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.get(ids));
        }
        if !self.exists().await? {
            return Ok(vec![]);
        }
        let sql = format!(
            "SELECT id, document, metadata, NULL::float8 FROM {} WHERE {} AND id = ANY($1)",
            self.table, self.scope
        );
        let rows = self.conn().await?.query(&sql, &[&ids]).await?;
        rows.iter().map(|r| self.row(r)).collect()
    }

    /// Every row filed for a source, with the bookkeeping rows other reads leave out.
    pub async fn source_rows(&self, source: &str) -> Result<Vec<Drawer>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.source_rows(source));
        }
        if !self.exists().await? {
            return Ok(vec![]);
        }
        let mut p = Params::default();
        let filter = to_sql(&json!({"source_file": source}), &mut p)?;
        let sql = format!(
            "SELECT id, document, metadata, NULL::float8 FROM {} WHERE {} AND {filter} ORDER BY id",
            self.table, self.scope
        );
        let rows = self.conn().await?.query(&sql, &p.refs()).await?;
        rows.iter().map(|r| self.row(r)).collect()
    }

    /// Counts all rows of `sources` for each combination of `fields`, bookkeeping included.
    pub async fn source_states(
        &self,
        fields: &[&str],
        sources: &[String],
    ) -> Result<Vec<(Vec<Option<String>>, i64)>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.source_states(fields, sources));
        }
        if sources.is_empty() || !self.exists().await? {
            return Ok(vec![]);
        }
        let columns: Vec<String> =
            fields.iter().map(|f| format!("metadata->>{}", quote_literal(f))).collect();
        let positions: Vec<String> = (1..=fields.len()).map(|i| i.to_string()).collect();
        let sql = format!(
            "SELECT {}, count(*) FROM {} WHERE {} AND metadata->>'source_file' = ANY($1)
             GROUP BY {}",
            columns.join(", "),
            self.table,
            self.scope,
            positions.join(", ")
        );
        let rows = self.conn().await?.query(&sql, &[&sources]).await?;
        let n = fields.len();
        Ok(rows.iter().map(|r| ((0..n).map(|i| r.get(i)).collect(), r.get(n))).collect())
    }

    /// Rows for an id: the row itself, or all chunks of the entry the id names, in order.
    pub async fn resolve(&self, id: &str) -> Result<Vec<Drawer>> {
        let rows = self.get(&[id.to_owned()]).await?;
        if !rows.is_empty() {
            return Ok(rows);
        }
        let filter = json!({"$or": [{"parent_drawer_id": id}, {"parent_entry_id": id}]});
        let mut rows = self.list(&Query::filter(filter), None, 0, false).await?;
        rows.sort_by_key(Drawer::chunk_index);
        Ok(rows)
    }

    pub async fn list(
        &self,
        query: &Query,
        limit: Option<i64>,
        offset: i64,
        recent: bool,
    ) -> Result<Vec<Drawer>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.list(query, limit, offset, recent));
        }
        if !self.exists().await? {
            return Ok(vec![]);
        }
        if let Some(limit) = limit.filter(|_| !recent && !query.wings.is_empty()) {
            return self.page(query, limit, offset).await;
        }
        let mut p = Params::default();
        let filter = self.where_sql(query, &mut p)?;
        let order = match recent {
            true => "rustypalace.instant(metadata->>'filed_at') DESC NULLS LAST, id",
            false => "id",
        };
        let mut sql = format!(
            "SELECT id, document, metadata, NULL::float8 FROM {} WHERE {filter} ORDER BY {order}",
            self.table
        );
        if let Some(limit) = limit {
            sql += &format!(" LIMIT {}", p.push(limit));
        }
        sql += &format!(" OFFSET {}", p.push(offset));
        let rows = self.conn().await?.query(&sql, &p.refs()).await?;
        rows.iter().map(|r| self.row(r)).collect()
    }

    /// A page of some wings in the order of ids. A wing's index has them in that order, so a page
    /// costs the same however large the wing is, but only one wing at a time.
    async fn page(&self, query: &Query, limit: i64, offset: i64) -> Result<Vec<Drawer>> {
        let mut p = Params::default();
        let mut query = query.clone();
        // Each part below names its wing. Saying it twice makes PostgreSQL expect few drawers, and
        // then it reads and sorts the whole wing for every page.
        if let Some(Value::Object(filter)) = &mut query.filter {
            filter.remove("wing");
        }
        let filter = self.where_sql(&query, &mut p)?;
        let (most, limit, offset) = (p.push(limit + offset), p.push(limit), p.push(offset));
        let one = |wing: &String| {
            format!(
                "(SELECT id, document, metadata FROM {} WHERE {filter}
                  AND metadata->>'wing' = {} ORDER BY id LIMIT {most})",
                self.table,
                p.push(wing.clone())
            )
        };
        let wings: Vec<String> = query.wings.iter().map(one).collect();
        let sql = format!(
            "SELECT id, document, metadata, NULL::float8 FROM ({}) AS wings
             ORDER BY id LIMIT {limit} OFFSET {offset}",
            wings.join(" UNION ALL ")
        );
        let rows = self.conn().await?.query(&sql, &p.refs()).await?;
        rows.iter().map(|r| self.row(r)).collect()
    }

    /// Some drawers picked by chance. The same seed picks the same ones.
    pub async fn sample(&self, query: &Query, count: i64, seed: i64) -> Result<Vec<Drawer>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.sample(query, count, seed));
        }
        if !self.exists().await? {
            return Ok(vec![]);
        }
        let mut p = Params::default();
        let filter = self.where_sql(query, &mut p)?;
        let (seed, count) = (p.push(seed.to_string()), p.push(count));
        let sql = format!(
            "SELECT id, document, metadata, NULL::float8 FROM {} WHERE {filter}
             ORDER BY md5({seed}::text || id), id LIMIT {count}",
            self.table
        );
        let rows = self.conn().await?.query(&sql, &p.refs()).await?;
        rows.iter().map(|r| self.row(r)).collect()
    }

    /// The average vector of the drawers in `ids` that still exist.
    pub async fn average(&self, ids: &[String]) -> Result<Option<Vec<f32>>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.average(ids));
        }
        if let Some(seal) = &self.seal {
            let memory = self.remember(seal).await?;
            let vectors: Vec<&[f32]> =
                ids.iter().filter_map(|id| memory.rows.get(id)?.vector()).collect();
            let Some(first) = vectors.first() else { return Ok(None) };
            let mean = |i: usize| vectors.iter().map(|v| v[i]).sum::<f32>() / vectors.len() as f32;
            return Ok(Some((0..first.len()).map(mean).collect()));
        }
        let sql = format!(
            "SELECT avg(embedding) FROM {} WHERE {} AND id = ANY($1)",
            self.table, self.scope
        );
        let row = self.conn().await?.query_one(&sql, &[&ids]).await?;
        Ok(row.get::<_, Option<Vector>>(0).map(Vector::into))
    }

    /// Finds which of `vectors` each drawer is closest to. The server compares them.
    pub async fn closest(&self, query: &Query, vectors: Vec<Vec<f32>>) -> Result<Vec<Closest>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.closest(query, &vectors));
        }
        let Some(dim) = self.dimension().await? else {
            return Ok(vec![]);
        };
        if let Some(seal) = &self.seal {
            let targets: Vec<_> = vectors.iter().map(|v| memory::unit(v)).collect();
            let mut drawers = self.list(query, None, 0, false).await?;
            drawers.sort_by(|a, b| a.id.cmp(&b.id));
            let memory = self.remember(seal).await?;
            let closest = |d: Drawer| {
                let entry = memory.rows.get(&d.id);
                let scores = targets.iter().enumerate().filter_map(|(i, target)| {
                    let (own, target) = (entry?.vector()?, target.as_ref()?);
                    Some((i, f64::from(memory::dot(own, target))))
                });
                let best = scores.reduce(|a, b| if b.1 > a.1 { b } else { a });
                let (room, source) = (d.meta("room").into(), d.meta("source_file").into());
                Closest { room, source, best, id: d.id }
            };
            return Ok(drawers.into_iter().map(closest).collect());
        }
        let mut p = Params::default();
        let vectors = p.push(vectors.into_iter().map(Vector::from).collect::<Vec<_>>());
        let filter = self.where_sql(query, &mut p)?;
        let column = self.vector_expr(dim);
        // The distance from a vector of zeros is NaN, which says nothing.
        let sql = format!(
            "SELECT id, COALESCE(metadata->>'room', ''), COALESCE(metadata->>'source_file', ''),
                 near.position, 1 - near.distance
             FROM {} LEFT JOIN LATERAL (
                 SELECT position, {column} <=> v AS distance
                 FROM unnest({vectors}::vector[]) WITH ORDINALITY AS list(v, position)
                 WHERE {column} <=> v <> 'NaN' ORDER BY distance, position LIMIT 1
             ) AS near ON TRUE WHERE {filter} ORDER BY id",
            self.table
        );
        let rows = self.conn().await?.query(&sql, &p.refs()).await?;
        let closest = |r: &Row| Closest {
            id: r.get(0),
            room: r.get(1),
            source: r.get(2),
            best: r.get::<_, Option<i64>>(3).map(|i| (i as usize - 1, r.get(4))),
        };
        Ok(rows.iter().map(closest).collect())
    }

    pub async fn count(&self, query: &Query) -> Result<i64> {
        if let Some(chroma) = &self.chroma {
            if !query.is_filtered()
                && let Some((drawers, _)) = self.sums(None, None).await?
            {
                return Ok(drawers);
            }
            return blocking(|| chroma.count(query));
        }
        if !self.exists().await? {
            return Ok(0);
        }
        let mut p = Params::default();
        let filter = self.where_sql(query, &mut p)?;
        let sql = format!("SELECT count(*) FROM {} WHERE {filter}", self.table);
        Ok(self.conn().await?.query_one(&sql, &p.refs()).await?.get(0))
    }

    /// The stored spellings of a wing's name, which can differ in case and separators.
    pub async fn wing(&self, given: Option<&str>) -> Result<Option<Wing>> {
        let Some(given) = given.map(str::trim).filter(|w| !w.is_empty()) else { return Ok(None) };
        if given.contains('\0') || given.chars().count() > text::MAX_NAME {
            bail!("wing is not a name that a wing can have");
        }
        let key = text::wing_key(given);
        let like = |w: &String| w == given || text::wing_key(w) == key;
        let mut stored: Vec<String> = self.wing_names().await?.into_iter().filter(like).collect();
        if stored.is_empty() && self.counted_wings().await?.is_some_and(|all| all.iter().any(like))
        {
            // It was made a moment ago.
            *self.wings.lock().unwrap() = None;
            stored = self.wing_names().await?.into_iter().filter(like).collect();
        }
        let exists = !stored.is_empty();
        let mut names = vec![given.to_owned()];
        names.extend(stored.into_iter().filter(|w| w != given));
        // Tunnels and hallways can be left over from the time before a wing got its name.
        let slug = text::wing_slug(given);
        if !slug.is_empty() && text::wing_key(&slug) == key && !names.contains(&slug) {
            names.push(slug);
        }
        Ok(Some(Wing { given: given.to_owned(), names, exists }))
    }

    /// The one wing that a command changes. Unlike reads, it does not take several together.
    pub async fn one_wing(&self, given: &str) -> Result<String> {
        let wings = self.wing_names().await?;
        let given = given.trim();
        if wings.iter().any(|w| w == given) {
            return Ok(given.to_owned());
        }
        let key = text::wing_key(given);
        let like: Vec<String> = wings.into_iter().filter(|w| text::wing_key(w) == key).collect();
        match like.as_slice() {
            [] => bail!("there are no drawers in wing {given}"),
            [one] => Ok(one.clone()),
            many => bail!("several wings are like {given}, so name one: {}", many.join(", ")),
        }
    }

    /// Forgets the names of the wings if one of `metas` has a new one.
    fn note_wings<'a>(&self, metas: impl IntoIterator<Item = &'a Map<String, Value>>) {
        let mut wings = self.wings.lock().unwrap();
        let known: HashSet<&str> =
            wings.iter().flat_map(|c| &c.value).map(String::as_str).collect();
        let is_known = |m: &Map<String, Value>| {
            m.get("wing").and_then(Value::as_str).is_none_or(|w| known.contains(w))
        };
        if !metas.into_iter().all(is_known) {
            *wings = None;
        }
    }

    /// The names of all wings, as they were at most a few seconds ago.
    async fn wing_names(&self) -> Result<Vec<String>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.wings());
        }
        if let Some(c) = &*self.wings.lock().unwrap()
            && c.at.elapsed() < Duration::from_secs(10)
        {
            return Ok(c.value.clone());
        }
        let mut names = match self.counted_wings().await? {
            Some(names) => names,
            None => {
                let wings = self.group(&["wing"], None).await?;
                wings.into_iter().map(|(mut w, _)| w.remove(0)).collect()
            }
        };
        // PostgreSQL's order depends on the language of the database.
        names.sort_unstable();
        *self.wings.lock().unwrap() = Some(Cached { at: Instant::now(), value: names.clone() });
        Ok(names)
    }

    /// Drawer counts by wing and room.
    pub async fn taxonomy(&self) -> Result<BTreeMap<String, BTreeMap<String, i64>>> {
        if let Some(counted) = self.counted().await? {
            return Ok(counted);
        }
        let mut out: BTreeMap<String, BTreeMap<String, i64>> = BTreeMap::new();
        for row in self.group(&["wing", "room"], None).await? {
            *out.entry(row.0[0].clone()).or_default().entry(row.0[1].clone()).or_default() += row.1;
        }
        Ok(out)
    }

    /// Counts drawers for each combination of the metadata `fields`. Missing values are "unknown".
    pub async fn group(
        &self,
        fields: &[&str],
        filter: Option<Value>,
    ) -> Result<Vec<(Vec<String>, i64)>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.group(fields, filter));
        }
        if !self.exists().await? {
            return Ok(vec![]);
        }
        if self.seal.is_some() && !fields.iter().all(|f| Seal::is_readable(f)) {
            // The server cannot count by what it cannot read.
            let mut counts: BTreeMap<Vec<String>, i64> = BTreeMap::new();
            let known = |v: &str| if v.is_empty() { "unknown" } else { v }.to_owned();
            for d in self.list(&Query { filter, ..Query::default() }, None, 0, false).await? {
                *counts.entry(fields.iter().map(|f| known(d.meta(f))).collect()).or_default() += 1;
            }
            return Ok(counts.into_iter().collect());
        }
        let mut p = Params::default();
        let filter = self.where_sql(&Query { filter, ..Query::default() }, &mut p)?;
        let columns: Vec<String> = fields
            .iter()
            .map(|f| format!("COALESCE(NULLIF(metadata->>{}, ''), 'unknown')", quote_literal(f)))
            .collect();
        let positions: Vec<String> = (1..=fields.len()).map(|i| i.to_string()).collect();
        let sql = format!(
            "SELECT {}, count(*) FROM {} WHERE {filter} GROUP BY {pos} ORDER BY {pos}",
            columns.join(", "),
            self.table,
            pos = positions.join(", ")
        );
        let rows = self.conn().await?.query(&sql, &p.refs()).await?;
        let n = fields.len();
        Ok(rows.iter().map(|r| ((0..n).map(|i| r.get(i)).collect(), r.get(n))).collect())
    }

    // ------------------------------------------------------------ vector search

    /// Embedding expression for this layout. The shared table's column has no fixed size.
    fn vector_expr(&self, dim: usize) -> String {
        match self.settings.layout {
            Layout::Shared => format!("(embedding::vector({dim}))"),
            _ => "embedding".to_owned(),
        }
    }

    fn index_expr(&self, precision: Precision, dim: usize) -> String {
        let column = self.vector_expr(dim);
        match precision {
            Precision::Full => column,
            Precision::Half => format!("(embedding::halfvec({dim}))"),
            Precision::Binary => format!("(binary_quantize({column})::bit({dim}))"),
        }
    }

    /// Nearest drawers by cosine distance. Uses a vector index when there is one, and falls back
    /// to comparing every matching row when the index scan comes back short of `limit`.
    pub async fn nearest(&self, vector: &[f32], limit: i64, query: &Query) -> Result<Vec<Drawer>> {
        let Some(dim) = self.dimension().await? else {
            return Ok(vec![]);
        };
        if dim != vector.len() {
            bail!("this palace holds {dim}-dimension vectors, but the query has {}", vector.len());
        }
        if let Some(found) = self.nearest_held(vector, limit.max(0) as usize, query).await? {
            return Ok(found);
        }
        if let Some(chroma) = &self.chroma {
            let width = match self.settings.exact {
                true => usize::MAX,
                // In a palace of 500,000 drawers, a search with 100 candidates misses one in six
                // of the closest drawers. With 400 it finds nearly all, and takes 4 ms longer.
                false => self.settings.ef_search as usize * 4,
            };
            return blocking(|| chroma.nearest(vector, limit.max(0) as usize, query, width));
        }
        if let Some(seal) = &self.seal {
            let only = self.covered(query).await?;
            let memory = self.remember(seal).await?;
            let found = memory.nearest(vector, only.as_ref(), limit.max(0) as usize);
            drop(memory);
            return self.fetch(found.into_iter().map(|(id, d)| (id, Some(d))).collect()).await;
        }
        let size = if self.settings.exact { Size::Unknown } else { self.size(query).await? };
        if !self.settings.exact
            && matches!(size, Size::Many | Size::Unknown)
            && let Some(index) = self.vector_indexes().await?.into_iter().find(|i| i.valid)
        {
            let rows = self.scan(vector, limit, query, Some(&index), size, dim).await?;
            if rows.len() as i64 >= limit {
                return Ok(rows);
            }
        }
        self.scan(vector, limit, query, None, size, dim).await
    }

    /// PostgreSQL cannot tell how many drawers a filter on `metadata` lets through. It takes the
    /// largest wing for a small one, and reads all of it. The kept counts know better.
    async fn size(&self, query: &Query) -> Result<Size> {
        let Some(Value::Object(filter)) = query.filter.as_ref().filter(|_| !query.wings.is_empty())
        else {
            return Ok(Size::Unknown);
        };
        let room = filter.get("room").and_then(Value::as_str);
        let Some((drawers, _)) = self.sums(Some(&query.wings), room).await? else {
            return Ok(Size::Unknown);
        };
        let narrower = filter.len() > 1 + usize::from(room.is_some())
            || query.since.is_some()
            || query.before.is_some();
        Ok(match drawers {
            n if n <= FEW => Size::Few,
            n if n <= SEVERAL => Size::Several,
            _ if narrower => Size::Unknown,
            _ => Size::Many,
        })
    }

    async fn scan(
        &self,
        vector: &[f32],
        limit: i64,
        query: &Query,
        index: Option<&VectorIndex>,
        size: Size,
        dim: usize,
    ) -> Result<Vec<Drawer>> {
        let mut p = Params::default();
        let q = p.push(Vector::from(vector.to_vec()));
        let filter = self.where_sql(query, &mut p)?;
        let column = self.vector_expr(dim);
        // Lossy indexes choose extra candidates, which the outer query orders by true distance.
        let (order, fetch) = match index.map(|i| i.precision) {
            None | Some(Precision::Full) => (format!("{column} <=> {q}::vector"), limit),
            Some(Precision::Half) => {
                let expr = self.index_expr(Precision::Half, dim);
                (format!("{expr} <=> {q}::vector::halfvec({dim})"), limit * 2)
            }
            Some(Precision::Binary) => {
                let expr = self.index_expr(Precision::Binary, dim);
                let order = format!("{expr} <~> binary_quantize({q}::vector)::bit({dim})");
                let each = if size == Size::Many { 40 } else { 20 };
                (order, (limit * each).clamp(200, 1000).max(limit))
            }
        };
        let (fetch_p, limit_p) = (p.push(fetch), p.push(limit));
        let sql = format!(
            "SELECT id, document, metadata, distance FROM (
                 SELECT id, document, metadata, {column} <=> {q}::vector AS distance FROM {}
                 WHERE {filter} AND embedding IS NOT NULL ORDER BY {order} LIMIT {fetch_p}
             ) AS candidates ORDER BY distance, id LIMIT {limit_p}",
            self.table
        );
        let iterative = self.vector_version().await? >= (0, 8);
        let mut conn = self.conn().await?;
        let tx = conn.build_transaction().read_only(true).start().await?;
        let mut options = String::new();
        match index {
            None => {
                options += "SET LOCAL enable_indexscan = off;";
                if matches!(size, Size::Several | Size::Many) {
                    // PostgreSQL uses several cores only for what it takes for a lot of work.
                    options += "SET LOCAL min_parallel_table_scan_size = 0;
                                SET LOCAL parallel_setup_cost = 0;
                                SET LOCAL parallel_tuple_cost = 0;
                                SET LOCAL cpu_tuple_cost = 1;";
                }
            }
            Some(i) if i.kind == IndexKind::Hnsw => {
                let ef = match size {
                    // Most of what the index finds is in other wings, so it has to look further.
                    Size::Many => 1000,
                    _ => (self.settings.ef_search as i64).max(fetch).clamp(1, 1000),
                };
                options += &format!("SET LOCAL hnsw.ef_search = {ef};");
                if iterative {
                    options += "SET LOCAL hnsw.iterative_scan = strict_order;";
                }
            }
            Some(i) => {
                let root = f64::from(i.lists.unwrap_or(100)).sqrt().ceil() as u32;
                let probes = self.settings.probes.unwrap_or(root).clamp(1, 32_768);
                options += &format!("SET LOCAL ivfflat.probes = {probes};");
                if iterative {
                    options += "SET LOCAL ivfflat.iterative_scan = relaxed_order;";
                }
            }
        }
        if index.is_some() && size == Size::Many {
            // Only the index has the drawers in order already. Without a sort PostgreSQL has to use
            // it, at a cost that it overstates so much that it would compile the query first.
            options += "SET LOCAL enable_sort = off; SET LOCAL jit = off;";
        }
        // pgvector registers its settings when its library loads, which this first call forces.
        tx.execute("SELECT '[1]'::vector", &[]).await?;
        tx.batch_execute(&options).await?;
        let rows = tx.query(&sql, &p.refs()).await?;
        tx.commit().await?;
        // A zero vector has no direction, so its distance is NaN. Treat it as unrelated.
        let mut found: Vec<Drawer> = rows.iter().map(|r| self.row(r)).collect::<Result<_>>()?;
        for d in &mut found {
            d.distance = d.distance.map(|v| if v.is_nan() { 1.0 } else { v });
        }
        Ok(found)
    }

    // ------------------------------------------------------------ lexical search

    /// Drawers sharing words with `words`. Rows carry a distance when `vector` is given.
    /// The order is rough; callers re-rank with BM25.
    pub async fn lexical(
        &self,
        words: &str,
        vector: Option<&[f32]>,
        limit: i64,
        query: &Query,
    ) -> Result<Vec<Drawer>> {
        let mut tokens = text::tokenize(words);
        tokens.sort();
        tokens.dedup();
        let useful: Vec<String> =
            tokens.iter().filter(|t| !STOP_WORDS.contains(&t.as_str())).cloned().collect();
        let tokens = if useful.is_empty() { tokens } else { useful };
        if tokens.is_empty() || !self.exists().await? {
            return Ok(vec![]);
        }
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.lexical(&tokens, vector, limit.max(0) as usize, query));
        }
        let dim = match vector {
            Some(v) => self.dimension().await?.filter(|d| *d == v.len()),
            None => None,
        };
        if let Some(seal) = &self.seal {
            let only = self.covered(query).await?;
            let words = memory::hashes(tokens);
            let memory = self.remember(seal).await?;
            let vector = vector.filter(|_| dim.is_some());
            let found = memory.sharing(&words, vector, only.as_ref(), limit.max(0) as usize);
            drop(memory);
            return self.fetch(found).await;
        }
        let vector = vector.filter(|_| dim.is_some());
        let trigram = match self.settings.lexical {
            Lexical::Trgm => true,
            Lexical::Fts => false,
            // PostgreSQL's parser does not split Chinese or Japanese text into words.
            Lexical::Auto => words.chars().any(text::is_cjk),
        };
        if trigram {
            return self.with_words(&tokens, Match::Parts, vector, limit, query).await;
        }
        let common = self.common_words().await?;
        let (common, rare): (Vec<String>, Vec<String>) =
            tokens.iter().cloned().partition(|t| common.contains(t));
        // Common words alone match too many drawers to rank them all. Those with a rarer word come
        // first, then those with every word, and then as many of the others as are needed.
        let mut plans = vec![(&tokens, Match::Any)];
        if !common.is_empty() {
            plans.insert(0, (&tokens, Match::All));
            if !rare.is_empty() {
                plans.insert(0, (&rare, Match::Any));
            }
        }
        let mut found: Vec<Drawer> = Vec::new();
        for (words, how) in plans {
            for d in self.with_words(words, how, vector, limit, query).await? {
                if found.iter().all(|have| have.id != d.id) {
                    found.push(d);
                }
            }
            if found.len() as i64 >= limit {
                break;
            }
        }
        found.truncate(limit.max(0) as usize);
        Ok(found)
    }

    /// Drawers with some or all of `words`, the best of the first `RANKED` that are found.
    async fn with_words(
        &self,
        words: &[String],
        how: Match,
        vector: Option<&[f32]>,
        limit: i64,
        query: &Query,
    ) -> Result<Vec<Drawer>> {
        let mut p = Params::default();
        let distance = match vector {
            Some(v) => {
                let q = p.push(Vector::from(v.to_vec()));
                format!("{} <=> {q}::vector", self.vector_expr(v.len()))
            }
            _ => "NULL::float8".to_owned(),
        };
        let filter = self.where_sql(query, &mut p)?;
        let (matches, rank) = if how == Match::Parts {
            let escape = |t: &String| {
                format!("%{}%", t.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_"))
            };
            let a = p.push(words.iter().map(escape).collect::<Vec<_>>());
            (
                format!("document ILIKE ANY({a}::text[])"),
                format!("(SELECT count(*) FROM unnest({a}::text[]) t WHERE document ILIKE t)"),
            )
        } else {
            let list: Vec<String> = words.iter().map(|t| format!("'{t}'")).collect();
            let q = p.push(list.join(if how == Match::All { " & " } else { " | " }));
            (
                format!("{FTS_VECTOR} @@ to_tsquery('simple', {q}::text)"),
                format!("ts_rank_cd({FTS_VECTOR}, to_tsquery('simple', {q}::text), 1)"),
            )
        };
        let (most, n) = (p.push(RANKED), p.push(limit));
        let sql = format!(
            "SELECT id, document, metadata, {distance} FROM (
                 SELECT id, document, metadata, embedding FROM {} WHERE {filter} AND {matches} LIMIT {most}
             ) AS found ORDER BY {rank} DESC, id LIMIT {n}",
            self.table
        );
        let rows = self.conn().await?.query(&sql, &p.refs()).await?;
        let mut found: Vec<Drawer> = rows.iter().map(|r| self.row(r)).collect::<Result<_>>()?;
        for d in &mut found {
            d.distance = d.distance.filter(|v| !v.is_nan());
        }
        Ok(found)
    }

    /// Words that more than `RANKED` drawers have, as far as the statistics of the word index tell.
    async fn common_words(&self) -> Result<Arc<HashSet<String>>> {
        if let Some(c) = &*self.common.lock().unwrap()
            && c.at.elapsed() < Duration::from_secs(300)
        {
            return Ok(c.value.clone());
        }
        let sql = "SELECT s.most_common_elems::text::text[], s.most_common_elem_freqs,
                       t.reltuples::float8
                   FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
                       JOIN pg_class t ON t.oid = i.indrelid
                       JOIN pg_stats s ON s.schemaname = c.relnamespace::regnamespace::text
                           AND s.tablename = c.relname
                   WHERE i.indrelid = to_regclass($1) AND i.indisvalid
                       AND pg_get_indexdef(i.indexrelid) LIKE '%to_tsvector%'
                       AND s.most_common_elems IS NOT NULL LIMIT 1";
        let row = self.conn().await?.query_opt(sql, &[&self.table]).await?;
        let mut words = HashSet::new();
        if let Some(row) = row {
            let (found, shares): (Vec<String>, Vec<f32>) = (row.get(0), row.get(1));
            let rows: f64 = row.get(2);
            // The shares have some numbers more at their end, which are not of one word.
            for (word, share) in found.into_iter().zip(shares) {
                if f64::from(share) * rows > RANKED as f64 {
                    words.insert(word);
                }
            }
        }
        let words = Arc::new(words);
        *self.common.lock().unwrap() = Some(Cached { at: Instant::now(), value: words.clone() });
        Ok(words)
    }

    // ------------------------------------------------------------ indexes

    pub async fn vector_indexes(&self) -> Result<Vec<VectorIndex>> {
        if let Some(c) = &*self.indexes.lock().unwrap()
            && c.at.elapsed() < Duration::from_secs(30)
        {
            return Ok(c.value.clone());
        }
        let mut found = Vec::new();
        for (name, definition, valid) in self.index_rows().await? {
            let kind = match &definition {
                d if d.contains("USING hnsw") => IndexKind::Hnsw,
                d if d.contains("USING ivfflat") => IndexKind::Ivfflat,
                _ => continue,
            };
            let precision = match &definition {
                d if d.contains("binary_quantize") => Precision::Binary,
                d if d.contains("halfvec") => Precision::Half,
                d if d.contains("vector_cosine_ops") => Precision::Full,
                _ => continue, // Built for another distance.
            };
            let lists = definition.split("lists='").nth(1).or(definition.split("lists=").nth(1));
            let lists = lists.and_then(|s| {
                s.chars().take_while(char::is_ascii_digit).collect::<String>().parse().ok()
            });
            found.push(VectorIndex { name, kind, precision, lists, valid });
        }
        let cached = Cached { at: Instant::now(), value: found.clone() };
        *self.indexes.lock().unwrap() = Some(cached);
        Ok(found)
    }

    /// Name, definition and validity of each index that serves this palace.
    pub async fn index_rows(&self) -> Result<Vec<(String, String, bool)>> {
        let sql = "SELECT c.relname::text, pg_get_indexdef(i.indexrelid), i.indisvalid,
                       pg_get_expr(i.indpred, i.indrelid)
                   FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
                   WHERE i.indrelid = to_regclass($1) ORDER BY 1";
        let rows = self.conn().await?.query(sql, &[&self.table]).await?;
        let shared = self.settings.layout == Layout::Shared;
        let (palace, collection) =
            (quote_literal(&self.palace_key), quote_literal(&self.settings.collection));
        Ok(rows
            .iter()
            .filter(|r| {
                let predicate: Option<String> = r.get(3);
                !shared
                    || predicate.is_none_or(|p| {
                        p.contains(&format!("{palace}::")) && p.contains(&format!("{collection}::"))
                    })
            })
            .map(|r| (r.get(0), r.get(1), r.get(2)))
            .collect())
    }

    /// Takes the palace's mining lock. It is held until the returned connection is dropped.
    pub async fn mining_lock(&self) -> Result<Option<MiningLock>> {
        if let Some(chroma) = &self.chroma {
            return Ok(blocking(|| chroma.local.mining())?.map(MiningLock::Files));
        }
        self.advisory_lock(&format!("mine:{}", self.palace_key)).await
    }

    /// Keeps a second run of the same miner out, while others can go on.
    pub async fn miner_lock(&self, name: &str) -> Result<Option<MiningLock>> {
        if let Some(chroma) = &self.chroma {
            return Ok(blocking(|| chroma.local.miner(name))?.map(MiningLock::Miner));
        }
        self.advisory_lock(&format!("mine:{}:{name}", self.palace_key)).await
    }

    /// Keeps a second refresh of the tunnels out. Nobody else has to wait for it.
    pub async fn links_lock(&self) -> Result<Option<MiningLock>> {
        if let Some(chroma) = &self.chroma {
            return Ok(blocking(|| chroma.local.links_lock())?.map(MiningLock::Links));
        }
        self.advisory_lock(&format!("links:{}", self.palace_key)).await
    }

    /// For each wing, a text that changes when its drawers do.
    pub async fn wing_marks(&self) -> Result<BTreeMap<String, String>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.wing_marks());
        }
        if !self.exists().await? {
            return Ok(BTreeMap::new());
        }
        let mut p = Params::default();
        let filter = self.where_sql(&Query::default(), &mut p)?;
        let sql = format!(
            "SELECT metadata->>'wing', concat(count(*), ' ', extract(epoch FROM max(updated_at)))
             FROM {} WHERE {filter} AND metadata->>'wing' <> '' GROUP BY 1",
            self.table
        );
        let rows = self.conn().await?.query(&sql, &p.refs()).await?;
        Ok(rows.iter().map(|r| (r.get(0), r.get(1))).collect())
    }

    async fn advisory_lock(&self, name: &str) -> Result<Option<MiningLock>> {
        let conn = Object::take(self.conn().await?);
        let lock = lock_id(name);
        let sql = "SELECT pg_try_advisory_lock($1, $2)";
        // A mine that just ended frees the lock when the server notices that its connection closed.
        for _ in 0..10 {
            if conn.query_one(sql, &[&LOCK_CLASS, &lock]).await?.get(0) {
                return Ok(Some(MiningLock::Postgres(conn)));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Ok(None)
    }

    fn index_name(&self, suffix: &str) -> String {
        clamp(&format!("{}_{suffix}_idx", self.index_base))
    }

    /// Takes the lock Python MemPalace also takes for index builds. The connection leaves the
    /// pool: if the caller is cancelled it closes, which frees the lock.
    async fn index_lock(&self) -> Result<(deadpool_postgres::ClientWrapper, i32)> {
        let conn = Object::take(self.conn().await?);
        let lock = lock_id(self.table.trim_matches('"'));
        let sql = "SELECT pg_try_advisory_lock($1, $2)";
        while !conn.query_one(sql, &[&LOCK_CLASS, &lock]).await?.get::<_, bool>(0) {
            if self.settings.layout != Layout::Shared {
                bail!("another process is building an index on this palace");
            }
            // The other build may belong to another palace, so wait for it. Waiting inside
            // PostgreSQL would hold a snapshot, and the other build waits for old snapshots.
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        Ok((conn, lock))
    }

    /// Runs index DDL while holding the index lock.
    async fn build(&self, name: &str, create: &str) -> Result<()> {
        let (conn, lock) = self.index_lock().await?;
        let result = async {
            // A cancelled concurrent build leaves an invalid index behind under the same name.
            let qualified = match &self.schema {
                Some(s) => format!("{}.{}", quote_ident(s), quote_ident(name)),
                None => quote_ident(name),
            };
            let sql = "SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass($1)";
            match conn.query_opt(sql, &[&qualified]).await?.map(|r| r.get::<_, bool>(0)) {
                Some(true) => return Ok(()),
                Some(false) => conn.batch_execute(&format!("DROP INDEX {qualified}")).await?,
                None => {}
            }
            conn.batch_execute(create).await?;
            conn.batch_execute(&format!("ANALYZE {}", self.table)).await?;
            anyhow::Ok(())
        }
        .await;
        conn.execute("SELECT pg_advisory_unlock($1, $2)", &[&LOCK_CLASS, &lock]).await?;
        *self.indexes.lock().unwrap() = None;
        result
    }

    /// The indexes that PostgreSQL does not use because they are not finished, and whether it is
    /// building one for this table at this moment. If so, they are no sign of a build that was
    /// stopped: each new index looks like that until it is done.
    pub async fn unfinished(&self) -> Result<(Vec<String>, bool)> {
        let names = |rows: Vec<(String, String, bool)>| -> Vec<String> {
            rows.into_iter().filter(|(_, _, valid)| !valid).map(|(name, _, _)| name).collect()
        };
        let mut found = names(self.index_rows().await?);
        if found.is_empty() {
            return Ok((found, false));
        }
        // Who builds an index keeps a lock on its table. Unlike the table's name in the list of
        // builds, this can be seen for the builds of other users too.
        let sql = "SELECT EXISTS (
                       SELECT 1 FROM pg_stat_progress_create_index p JOIN pg_locks l USING (pid)
                       WHERE l.locktype = 'relation' AND l.granted
                           AND l.relation = to_regclass($1) AND l.database =
                               (SELECT oid FROM pg_database WHERE datname = current_database()))";
        if self.conn().await?.query_one(sql, &[&self.table]).await?.get(0) {
            return Ok((found, true));
        }
        // The build may have ended after the first look.
        let now = names(self.index_rows().await?);
        found.retain(|name| now.contains(name));
        Ok((found, false))
    }

    /// Finishes an index whose build was stopped. Returns whether that was still needed.
    pub async fn build_again(&self, name: &str) -> Result<bool> {
        let (conn, _) = self.index_lock().await?;
        let (unfinished, building) = self.unfinished().await?;
        if building || !unfinished.iter().any(|index| index == name) {
            return Ok(false);
        }
        let index = match &self.schema {
            Some(s) => format!("{}.{}", quote_ident(s), quote_ident(name)),
            None => quote_ident(name),
        };
        // What such a build leaves behind beside the index that it was to replace.
        let leftover = name.contains("_ccnew") || name.contains("_ccold");
        let sql = match leftover {
            true => format!("DROP INDEX CONCURRENTLY IF EXISTS {index}"),
            false => format!("REINDEX INDEX CONCURRENTLY {index}"),
        };
        conn.batch_execute(&sql).await?;
        *self.indexes.lock().unwrap() = None;
        Ok(true)
    }

    /// What is wrong with the vector index of a palace in Chroma, if search misses drawers.
    pub fn index_problem(&self) -> Result<Option<String>> {
        if self.held.is_ready() {
            return Ok(None); // Only a whole palace is held in memory.
        }
        self.chroma.as_ref().map_or(Ok(None), |chroma| blocking(|| chroma.index_problem()))
    }

    /// Builds a vector index without blocking writes. Returns its name.
    pub async fn create_vector_index(&self, o: &IndexOptions) -> Result<String> {
        if self.seal.is_some() {
            bail!("an encrypted palace is searched in memory, so it has no vector index");
        }
        let Some(dim) = self.dimension().await? else {
            bail!("this palace is empty; file or mine something before building an index");
        };
        let max = match o.precision {
            Precision::Full => 2_000,
            Precision::Half => 4_000,
            Precision::Binary => 64_000,
        };
        if dim > max {
            bail!(
                "a {:?} index holds up to {max} dimensions, but this palace has {dim}",
                o.precision
            );
        }
        if o.precision != Precision::Full && self.vector_version().await? < (0, 7) {
            bail!("half and binary indexes need pgvector 0.7 or later");
        }
        let ops = match o.precision {
            Precision::Full => "vector_cosine_ops",
            Precision::Half => "halfvec_cosine_ops",
            Precision::Binary => "bit_hamming_ops",
        };
        let (method, with) = match o.kind {
            IndexKind::Hnsw => {
                ("hnsw", format!("m = {}, ef_construction = {}", o.m, o.ef_construction))
            }
            IndexKind::Ivfflat => {
                let rows = self.count(&Query::default()).await? as f64;
                let auto = if rows > 1e6 { rows.sqrt() } else { rows / 1000.0 };
                let lists = o.lists.unwrap_or((auto as u32).max(10)).clamp(1, 32_768);
                ("ivfflat", format!("lists = {lists}"))
            }
        };
        let precision = format!("{:?}", o.precision).to_lowercase();
        let name = self.index_name(&format!("{method}_{precision}"));
        let partial = match self.settings.layout {
            Layout::Shared => format!(" WHERE {}", self.scope),
            _ => String::new(),
        };
        let sql = format!(
            "CREATE INDEX CONCURRENTLY {} ON {} USING {method} ({} {ops}) WITH ({with}){partial}",
            quote_ident(&name),
            self.table,
            self.index_expr(o.precision, dim)
        );
        self.build(&name, &sql).await?;
        Ok(name)
    }

    pub async fn create_lexical_index(&self, trigram: bool) -> Result<String> {
        if !self.exists().await? {
            bail!("this palace is empty; file or mine something before building an index");
        }
        if self.seal.is_some() {
            bail!("PostgreSQL cannot index the words of an encrypted palace");
        }
        let (suffix, expr) = if trigram {
            let sql = "CREATE EXTENSION IF NOT EXISTS pg_trgm";
            self.conn().await?.batch_execute(sql).await.context("pg_trgm is not available")?;
            ("trgm", "document gin_trgm_ops".to_owned())
        } else {
            ("fts", format!("({FTS_VECTOR})"))
        };
        // Lexical and metadata indexes on the shared table serve every palace in it.
        let name = match self.settings.layout {
            Layout::Shared => format!("records_{suffix}_idx"),
            _ => self.index_name(suffix),
        };
        let sql = format!(
            "CREATE INDEX CONCURRENTLY {} ON {} USING gin ({expr})",
            quote_ident(&name),
            self.table
        );
        self.build(&name, &sql).await?;
        Ok(name)
    }

    /// Builds the index that pages through a wing. New palaces have it from the start.
    pub async fn create_wing_index(&self) -> Result<String> {
        if !self.exists().await? {
            bail!("this palace is empty, and will get the index with its first drawer");
        }
        let (name, columns) = match self.settings.layout {
            Layout::Shared => ("records_wing_idx".to_owned(), "palace, collection, "),
            _ => (self.index_name("wing"), ""),
        };
        let sql = format!(
            "CREATE INDEX CONCURRENTLY {} ON {} ({columns}(metadata->>'wing'), id)",
            quote_ident(&name),
            self.table
        );
        self.build(&name, &sql).await?;
        Ok(name)
    }

    /// Rows that were deleted or replaced and that PostgreSQL has yet to clean up, as far as it
    /// has noted them. In a shared table, those of all palaces.
    pub async fn dead_rows(&self) -> Result<Option<i64>> {
        if self.pool.is_none() {
            return Ok(None);
        }
        let sql = "SELECT pg_stat_get_dead_tuples(to_regclass($1))";
        Ok(self.conn().await?.query_one(sql, &[&self.table]).await?.get(0))
    }

    /// Builds the vector indexes anew without blocking writes, and has PostgreSQL clean up the
    /// table. That is quick with new indexes, because they do not have the deleted rows.
    pub async fn reindex(&self) -> Result<Value> {
        let dead = self.dead_rows().await?;
        let qualified = |name: &str| match &self.schema {
            Some(s) => format!("{}.{}", quote_ident(s), quote_ident(name)),
            None => quote_ident(name),
        };
        // Dropping the connection at the end frees the lock.
        let (conn, _) = self.index_lock().await?;
        *self.indexes.lock().unwrap() = None;
        let (whole, broken): (Vec<_>, Vec<_>) =
            self.vector_indexes().await?.into_iter().partition(|i| i.valid);
        ensure!(!whole.is_empty(), "this palace has no vector index; `pg index` builds one");
        // What an attempt that did not end has left behind. If one is being built at this moment,
        // it cannot be told from those.
        let building = self.unfinished().await?.1;
        for index in broken.iter().filter(|_| !building) {
            let sql = format!("DROP INDEX CONCURRENTLY IF EXISTS {}", qualified(&index.name));
            conn.batch_execute(&sql).await?;
        }
        for index in &whole {
            let sql = format!("REINDEX INDEX CONCURRENTLY {}", qualified(&index.name));
            conn.batch_execute(&sql).await?;
        }
        *self.indexes.lock().unwrap() = None;
        let sql = "SELECT count(*) FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
                   JOIN pg_am a ON a.oid = c.relam
                   WHERE i.indrelid = to_regclass($1) AND a.amname IN ('hnsw', 'ivfflat')";
        let all: i64 = conn.query_one(sql, &[&self.table]).await?.get(0);
        let mut out = json!({
            "rebuilt": whole.iter().map(|i| &i.name).collect::<Vec<_>>(), "dead_rows_before": dead,
        });
        let shared = all > whole.len() as i64;
        if !shared {
            conn.batch_execute(&format!("VACUUM {}", self.table)).await?;
        }
        let left = self.dead_rows().await?;
        out["dead_rows"] = left.into();
        if shared {
            out["note"] = "other palaces have vector indexes on the same table. When theirs are \
                           built anew too, run VACUUM on it"
                .into();
        } else if left.unwrap_or(0) > dead.unwrap_or(0) / 2 {
            out["note"] = "many dead rows are left. An open transaction may still see them, so \
                           end it and run this again"
                .into();
        }
        Ok(out)
    }

    pub async fn drop_vector_indexes(&self) -> Result<Vec<String>> {
        *self.indexes.lock().unwrap() = None;
        let names: Vec<String> = self.vector_indexes().await?.into_iter().map(|i| i.name).collect();
        if names.is_empty() {
            return Ok(names);
        }
        // Dropping the connection at the end frees the lock.
        let (conn, _) = self.index_lock().await?;
        for name in &names {
            let name = match &self.schema {
                Some(s) => format!("{}.{}", quote_ident(s), quote_ident(name)),
                None => quote_ident(name),
            };
            let sql = format!("DROP INDEX CONCURRENTLY IF EXISTS {name}");
            conn.batch_execute(&sql).await?;
        }
        *self.indexes.lock().unwrap() = None;
        Ok(names)
    }

    pub async fn describe(&self) -> Result<Value> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.describe());
        }
        let conn = self.conn().await?;
        let server: String = conn.query_one("SHOW server_version", &[]).await?.get(0);
        let folder = PathBuf::from(self.settings.palace_path());
        let dimension = self.dimension().await?;
        let hint = (dimension.is_none() && local::holds_chroma(&folder)).then_some(
            "nothing is stored here yet, but the palace folder holds a palace in Chroma. Use that \
             one with --storage chroma, or bring it here with `rustypalace import`",
        );
        let sql = "SELECT name::text, installed_version::text FROM pg_available_extensions
                   WHERE name IN ('vector', 'pg_trgm') ORDER BY 1";
        let extensions: Map<String, Value> = conn
            .query(sql, &[])
            .await?
            .iter()
            .map(|r| (r.get(0), r.get::<_, Option<String>>(1).into()))
            .collect();
        let size: Option<i64> = conn
            .query_one("SELECT pg_total_relation_size(to_regclass($1))", &[&self.table])
            .await?
            .get(0);
        drop(conn);
        self.forget();
        let indexes: Vec<Value> = self
            .index_rows()
            .await?
            .into_iter()
            .map(|(name, definition, valid)| {
                json!({"name": name, "definition": definition, "valid": valid})
            })
            .collect();
        let mut out = json!({
            "storage": "postgresql",
            "server_version": server,
            "extensions": extensions,
            "layout": format!("{:?}", self.settings.layout),
            "table": self.table,
            "palace_key": self.palace_key,
            "dimension": dimension,
            "drawers": self.count(&Query::default()).await?,
            "table_bytes": size,
            "dead_rows": self.dead_rows().await?,
            "indexes": indexes,
            "row_level_security": self.settings.rls,
            "embedder": self.settings.embedder_name(),
            "encrypted": self.seal.is_some(),
        });
        if let Some(hint) = hint {
            out["hint"] = hint.into();
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_names_fit_postgres() {
        let long = "a".repeat(200);
        assert_eq!(clamp(&long).len(), 63);
        assert_eq!(slug(&long, "x").len(), 48);
        assert_eq!(slug("--", "x"), "x");
    }

    #[test]
    fn shared_names_fold_separators() {
        for v in ["atk-fleet", "ATK fleet", "atk__fleet", " atk.fleet/"] {
            assert_eq!(shared_slug(v).unwrap(), "atk_fleet");
        }
        assert!(shared_slug("日本").is_err());
        assert!(shared_slug("a\";--").is_err());
    }
}
