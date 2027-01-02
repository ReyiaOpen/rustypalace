//! The drawers of a palace in Chroma's database. Every write goes through Chroma's own queue, from
//! which Chroma brings its vector index up to date.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use rusqlite::functions::FunctionFlags;
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags, OptionalExtension, Row, Transaction, TransactionBehavior};
use serde_json::{Map, Value, json};

use super::filter::{Lead, Params, Plan, leads, to_sql};
use super::index::{Index, floats};
use super::{Local, counts, lock::Turn, sync};
use crate::cache::Cache;
use crate::embed::{GEMMA_NAME, MINILM_NAME};
use crate::encoding::is_suspect;
use crate::held::{Changes, Fresh};
use crate::store::{Change, Closest, Drawer, NewDrawer, Query, Rows, SUMMARIES};
use crate::text::{self, sha256_hex};

pub const FILE: &str = "chroma.sqlite3";
/// The highest number of a write that Chroma can read in the files of an index.
pub const HIGHEST: i64 = u32::MAX as i64;
pub const DOCUMENT: &str = "chroma:document";
/// Chroma cannot store a drawer without metadata, so MemPalace writes this instead.
const EMPTY: &str = "_repaired_empty_meta";
/// Rows that mark a mined file. Not memories.
pub const BOOKKEEPING: &str = "EXISTS (SELECT 1 FROM embedding_metadata b WHERE b.id = e.id
    AND b.key IN ('ingest_mode', 'is_sentinel') AND CASE b.key
        WHEN 'ingest_mode' THEN b.string_value = 'registry'
        ELSE COALESCE(b.bool_value, 0) <> 0 OR COALESCE(b.int_value, 0) <> 0
            OR COALESCE(b.float_value, 0) <> 0
            OR COALESCE(lower(b.string_value), '') NOT IN ('', 'false', '0') END)";
/// Finds the same rows without looking at each drawer. Those with `is_sentinel` cannot be found by
/// it, because Chroma has no index for truth values, but they stand for no chunk of their file.
fn bookkeeping(segment: &str) -> String {
    format!(
        "e.id IN (SELECT b.id FROM embedding_metadata b
             WHERE b.key = 'ingest_mode' AND b.string_value = 'registry'
         UNION ALL SELECT e.id FROM embeddings e WHERE e.segment_id = {segment}
             AND e.embedding_id >= 'sentinel_' AND e.embedding_id < 'sentinel`' AND {BOOKKEEPING}
         UNION ALL SELECT e.id FROM embedding_metadata e WHERE e.key = 'chunk_index'
             AND e.int_value < 0 AND {BOOKKEEPING})"
    )
}
/// A filter that leaves this many drawers or fewer is searched by comparing each of them.
const FEW: usize = 50_000;

/// What a queued write does.
#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Add = 0,
    Update = 1,
    Upsert = 2,
    Delete = 3,
}

impl Kind {
    pub fn of(number: i64) -> Result<Self> {
        Ok(match number {
            0 => Self::Add,
            1 => Self::Update,
            2 => Self::Upsert,
            3 => Self::Delete,
            _ => bail!("Chroma queued a write of an unknown kind: {number}"),
        })
    }
}

/// Where Chroma keeps the parts of one collection.
pub struct Parts {
    pub collection: String,
    /// The segment with texts and metadata, and the one with the vectors.
    pub table: String,
    pub vectors: String,
    pub dimension: Option<usize>,
    /// Whether this version of the database has a table for lists.
    lists: bool,
    /// Whether counts of its rows are kept.
    counted: bool,
}

impl Parts {
    pub fn topic(&self) -> String {
        format!("persistent://default/default/{}", self.collection)
    }
}

/// Changes to the metadata of some drawers of one collection.
pub struct Retag<'a> {
    pub collection: &'a str,
    pub filter: &'a Value,
    pub rows: Rows<'a>,
    pub patch: &'a Value,
}

/// One collection of a palace in Chroma.
pub struct Collection {
    pub local: Arc<Local>,
    name: String,
}

// ---------------------------------------------------------------- the database

impl Local {
    pub fn database(&self) -> PathBuf {
        self.folder.join(FILE)
    }

    /// Opens Chroma's database. `None` when there is none.
    pub fn chroma(&self) -> Result<Option<(Connection, bool)>> {
        let path = self.database();
        if path.metadata().map_or(0, |m| m.len()) == 0 {
            return Ok(None);
        }
        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let db = Connection::open_with_flags(&path, flags)
            .with_context(|| format!("cannot open {}", path.display()))?;
        prepare(&db)?;
        let lists = check_version(&db).with_context(|| format!("{}", path.display()))?;
        Ok(Some((db, lists)))
    }

    fn tend(self: &Arc<Self>, name: &str, turn: &Arc<Turn>) {
        match sync::is_due(self, name, turn) {
            Ok(false) => {}
            Ok(true) if self.stays.load(Ordering::Relaxed) => {
                let (local, name, turn) = (self.clone(), name.to_owned(), turn.clone());
                std::thread::spawn(move || local.warn_of(sync::tend(&local, &name, &turn)));
            }
            Ok(true) => self.warn_of(sync::tend(self, name, turn)),
            Err(e) => self.warn_of(Err(e)),
        }
    }

    fn warn_of(&self, done: Result<()>) {
        if let Err(e) = done {
            self.warn(format!("Chroma's vector index was not brought up to date: {e:#}"));
        }
    }

    /// Brings all vector indexes up to date for which enough writes wait.
    pub(super) fn tend_all(self: &Arc<Self>, turn: &Arc<Turn>) {
        let names = || -> Result<Vec<String>> {
            let Some((db, _)) = self.chroma()? else { return Ok(Vec::new()) };
            let mut find = db.prepare("SELECT name FROM collections ORDER BY name")?;
            Ok(find.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?)
        };
        match names() {
            Ok(names) => names.iter().for_each(|name| self.tend(name, turn)),
            Err(e) => tracing::warn!("Chroma's collections cannot be listed: {e:#}"),
        }
    }

    /// Makes an empty palace if there is none.
    pub fn found(&self) -> Result<()> {
        if self.chroma()?.is_none() {
            self.write(|_, _| Ok(()))?;
        }
        Ok(())
    }

    /// Makes an empty database if there is none. The caller holds the palace's lock.
    fn create(&self) -> Result<(Connection, bool)> {
        if let Some(found) = self.chroma()? {
            return Ok(found);
        }
        let mut db = Connection::open(self.database())?;
        prepare(&db)?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(include_str!("chroma.sql"))?;
        tx.commit()?;
        Ok((db, true))
    }

    /// Changes the database while this process holds the palace's lock.
    pub fn write<T>(
        &self,
        work: impl FnOnce(&Transaction<'_>, bool) -> Result<T>,
    ) -> Result<(T, Arc<Turn>)> {
        let turn = self.turn()?;
        let writing = turn.write()?;
        let (mut db, lists) = self.create()?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let done = work(&tx, lists)?;
        self.commit(tx)?;
        drop(writing);
        Ok((done, turn))
    }
}

fn prepare(db: &Connection) -> Result<()> {
    db.busy_timeout(Duration::from_secs(30))?;
    // Chroma's tables name a table that does not exist, so SQLite must not check these links.
    db.execute_batch(
        "PRAGMA foreign_keys = OFF; PRAGMA temp_store = MEMORY; PRAGMA cache_size = -65536;",
    )?;
    db.execute_batch(counts::PENDING)?;
    let flags = FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC;
    db.create_scalar_function("instant", 1, flags, |f| {
        let text = f.get_raw(0).as_str_or_null().unwrap_or_default().unwrap_or_default();
        Ok(text::parse_instant(text, "date").ok().map(|t| t.timestamp_micros()))
    })?;
    db.create_scalar_function("is_plain", 1, flags, |f| {
        Ok(is_plain(f.get_raw(0).as_bytes_or_null().unwrap_or_default().unwrap_or_default()))
    })?;
    db.create_scalar_function("is_suspect", 1, flags, |f| {
        Ok(is_suspect(f.get_raw(0).as_str_or_null().unwrap_or_default().unwrap_or_default()))
    })?;
    db.create_scalar_function("shuffled", 1, flags, |f| {
        Ok(sha256_hex(f.get_raw(0).as_str_or_null().unwrap_or_default().unwrap_or("").as_bytes()))
    })?;
    db.set_prepared_statement_cache_capacity(32);
    Ok(())
}

/// Whether a date is written as in 2026-05-04T12:30:00.5+00:00, or without the last part.
fn is_plain(date: &[u8]) -> bool {
    let Some((start, end)) = date.split_at_checked(19) else { return false };
    let digits = end.iter().take_while(|b| **b == b'.' || b.is_ascii_digit()).count();
    start[10] == b'T' && ["", "Z", "+00:00"].iter().any(|zone| &end[digits..] == zone.as_bytes())
}

/// Refuses a database that this program does not know. Returns whether it has a table for lists.
pub fn check_version(db: &Connection) -> Result<bool> {
    let versions = || -> rusqlite::Result<HashMap<String, i64>> {
        let mut find = db.prepare("SELECT dir, max(version) FROM migrations GROUP BY dir")?;
        find.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect()
    };
    let versions = versions().context("this is not a database of Chroma")?;
    let version = |dir: &str| versions.get(dir).copied().unwrap_or(0);
    let (all, metadata, queue) = (version("sysdb"), version("metadb"), version("embeddings_queue"));
    ensure!(
        all <= 10 && metadata <= 6 && queue <= 2,
        "a newer version of Chroma changed this palace, and RustyPalace does not know it yet"
    );
    ensure!(
        all == 10 && metadata >= 5 && queue == 2,
        "an older version of Chroma made this palace. Copy it to a new one with `rustypalace \
         import FOLDER --storage chroma --palace NEW_FOLDER`, or bring it to PostgreSQL with \
         `rustypalace import FOLDER`"
    );
    Ok(metadata >= 6)
}

/// Numbers of writes are integers now, and were bytes in older versions.
pub fn sequence(value: ValueRef<'_>) -> i64 {
    match value {
        ValueRef::Integer(n) => n,
        // One version wrote two marks and then the digits.
        ValueRef::Blob([0x11, 0x11, digits @ ..]) => {
            String::from_utf8_lossy(digits).trim().parse().unwrap_or(0)
        }
        ValueRef::Blob(b) => b.iter().fold(0, |n, byte| n << 8 | i64::from(*byte)),
        _ => 0,
    }
}

/// The last write that a segment holds.
pub fn applied(db: &Connection, segment: &str) -> Result<i64> {
    let sql = "SELECT seq_id FROM max_seq_id WHERE segment_id = ?1";
    let mut find = db.prepare_cached(sql)?;
    Ok(find.query_row([segment], |r| Ok(sequence(r.get_ref(0)?))).optional()?.unwrap_or(0))
}

/// A number that a segment noted for its last write, and that no write can have. Chroma counts
/// from one. An old fault of it, which read bytes as a number, left such ones behind.
pub fn impossible(db: &Connection, parts: &Parts) -> Result<Option<i64>> {
    let noted = applied(db, &parts.table)?.max(applied(db, &parts.vectors)?);
    if noted <= HIGHEST {
        return Ok(None);
    }
    let sql = "SELECT COALESCE(max(seq_id), 0) FROM embeddings_queue";
    let queued: i64 = db.query_row(sql, [], |r| r.get(0))?;
    Ok((noted > queued).then_some(noted))
}

/// Puts such a number right. Every write that is still in the queue then counts as waiting. To
/// carry them out once more ends in the same state, and none that was passed over stays out.
pub fn put_right(db: &Connection, parts: &Parts) -> Result<bool> {
    if impossible(db, parts)?.is_none() {
        return Ok(false);
    }
    let sql = "SELECT COALESCE((SELECT min(seq_id) - 1 FROM embeddings_queue WHERE topic = ?1),
                   (SELECT max(seq_id) FROM embeddings_queue), 0)";
    let right: i64 = db.query_row(sql, [parts.topic()], |r| r.get(0))?;
    for segment in [&parts.table, &parts.vectors] {
        if applied(db, segment)? > HIGHEST {
            set_applied(db, segment, right)?;
        }
    }
    Ok(true)
}

pub fn set_applied(db: &Connection, segment: &str, number: i64) -> Result<()> {
    db.prepare_cached("INSERT OR IGNORE INTO begun VALUES (?1, ?2)")?
        .execute((segment, applied(db, segment)?))?;
    let sql = "INSERT INTO max_seq_id (segment_id, seq_id) VALUES (?1, ?2)
               ON CONFLICT (segment_id) DO UPDATE SET seq_id = excluded.seq_id";
    db.execute(sql, (segment, number))?;
    Ok(())
}

pub fn find(db: &Connection, name: &str, lists: bool) -> Result<Option<Parts>> {
    let sql = "SELECT c.id, c.dimension, t.id, v.id FROM collections c
               JOIN databases d ON d.id = c.database_id AND d.name = 'default_database'
               JOIN segments t ON t.collection = c.id AND t.scope = 'METADATA'
               JOIN segments v ON v.collection = c.id AND v.scope = 'VECTOR'
               WHERE c.name = ?1";
    let parts = |r: &Row<'_>| {
        Ok(Parts {
            collection: r.get(0)?,
            dimension: r.get::<_, Option<i64>>(1)?.map(|d| d as usize),
            table: r.get(2)?,
            vectors: r.get(3)?,
            lists,
            counted: holds_drawers(name),
        })
    };
    Ok(db.query_row(sql, [name], parts).optional()?)
}

// ---------------------------------------------------------------- writes

/// Makes a collection the way MemPalace does.
fn create(tx: &Connection, name: &str, function: Option<&Value>, lists: bool) -> Result<Parts> {
    // The drawers' collection says which model fills the palace.
    let schema: Option<String> = tx
        .query_row(
            "SELECT schema_str FROM collections WHERE schema_str IS NOT NULL ORDER BY rowid LIMIT 1",
            [],
            |r| r.get(0),
        )
        .optional()?;
    let schema: Value = serde_json::from_str(schema.as_deref().unwrap_or("null"))?;
    let known =
        &schema["keys"]["#embedding"]["float_list"]["vector_index"]["config"]["embedding_function"];
    let legacy = json!({"type": "legacy"});
    let function = match known {
        Value::Null => function.unwrap_or(&legacy),
        known => known,
    };
    let hnsw = json!({
        "ef_construction": 100, "max_neighbors": 16, "ef_search": 100, "num_threads": 1,
        "batch_size": 100, "sync_threshold": 1000, "resize_factor": 1.2,
    });
    let on = |enabled: bool| json!({"enabled": enabled, "config": {}});
    let schema = json!({
        "defaults": {
            "string": {"fts_index": on(false), "string_inverted_index": on(true)},
            "float_list": {"vector_index": {"enabled": false, "config": {
                "space": "cosine", "embedding_function": function, "hnsw": hnsw,
            }}},
            "sparse_vector": {"sparse_vector_index": {"enabled": false, "config": {
                "embedding_function": {"type": "unknown"}, "bm25": false,
            }}},
            "int": {"int_inverted_index": on(true)},
            "float": {"float_inverted_index": on(true)},
            "bool": {"bool_inverted_index": on(true)},
        },
        "keys": {
            "#document": {"string": {"fts_index": on(true), "string_inverted_index": on(false)}},
            "#embedding": {"float_list": {"vector_index": {"enabled": true, "config": {
                "space": "cosine", "embedding_function": function, "source_key": "#document",
                "hnsw": hnsw,
            }}}},
        },
    });
    let (id, counted) = (uuid, holds_drawers(name));
    let parts =
        Parts { collection: id(), table: id(), vectors: id(), dimension: None, lists, counted };
    tx.execute(
        "INSERT INTO collections (id, name, dimension, database_id, config_json_str, schema_str)
         SELECT ?1, ?2, NULL, id, '{}', ?3 FROM databases WHERE name = 'default_database' LIMIT 1",
        (&parts.collection, name, schema.to_string()),
    )?;
    tx.execute(
        "INSERT INTO collection_metadata (collection_id, key, str_value) VALUES (?1, 'hnsw:space', 'cosine')",
        [&parts.collection],
    )?;
    for (key, value) in [("num_threads", 1), ("batch_size", 100), ("sync_threshold", 1000)] {
        tx.execute(
            "INSERT INTO collection_metadata (collection_id, key, int_value) VALUES (?1, ?2, ?3)",
            (&parts.collection, format!("hnsw:{key}"), value),
        )?;
    }
    for (segment, kind, scope) in [
        (&parts.vectors, "urn:chroma:segment/vector/hnsw-local-persisted", "VECTOR"),
        (&parts.table, "urn:chroma:segment/metadata/sqlite", "METADATA"),
    ] {
        tx.execute(
            "INSERT INTO segments (id, type, scope, collection) VALUES (?1, ?2, ?3, ?4)",
            (segment, kind, scope, &parts.collection),
        )?;
    }
    Ok(parts)
}

pub fn uuid() -> String {
    let mut b = rand::random::<[u8; 16]>();
    (b[6], b[8]) = (b[6] & 0x0f | 0x40, b[8] & 0x3f | 0x80);
    let h = hex::encode(b);
    format!("{}-{}-{}-{}-{}", &h[..8], &h[8..12], &h[12..16], &h[16..20], &h[20..])
}

/// The kind of a value or of the items of a list, in Chroma's words.
fn kind(value: &Value) -> Option<&'static str> {
    Some(match value {
        Value::String(_) => "string",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_i64() => "int",
        Value::Number(_) => "float",
        _ => return None,
    })
}

/// Turns a value into one that Chroma can store. It has no objects and no mixed lists.
fn storable(value: &Value, lists: bool) -> Value {
    match value {
        Value::Number(n) if n.is_u64() && !n.is_i64() => n.to_string().into(),
        Value::Array(items) => {
            let first = items.first().and_then(kind).filter(|_| lists);
            match first.is_some() && items.iter().all(|i| kind(i) == first) {
                true => value.clone(),
                false => value.to_string().into(),
            }
        }
        Value::Object(_) => value.to_string().into(),
        value => value.clone(),
    }
}

/// The number of a stored drawer.
fn row_of(db: &Connection, parts: &Parts, id: &str) -> Result<Option<i64>> {
    let sql = "SELECT id FROM embeddings WHERE segment_id = ?1 AND embedding_id = ?2";
    Ok(db.prepare_cached(sql)?.query_row((&parts.table, id), |r| r.get(0)).optional()?)
}

/// Carries out one queued write in Chroma's tables, as Chroma does.
fn apply(
    db: &Connection,
    parts: &Parts,
    number: i64,
    kind_: Kind,
    id: &str,
    changes: &Map<String, Value>,
) -> Result<bool> {
    let sql = match kind_ {
        Kind::Add => {
            "INSERT INTO embeddings (segment_id, embedding_id, seq_id) VALUES (?1, ?2, ?3)
             ON CONFLICT (segment_id, embedding_id) DO NOTHING RETURNING id"
        }
        Kind::Update => {
            "UPDATE embeddings SET seq_id = ?3 WHERE segment_id = ?1 AND embedding_id = ?2
             RETURNING id"
        }
        Kind::Upsert => {
            "INSERT INTO embeddings (segment_id, embedding_id, seq_id) VALUES (?1, ?2, ?3)
             ON CONFLICT (segment_id, embedding_id) DO UPDATE SET seq_id = excluded.seq_id
             RETURNING id"
        }
        Kind::Delete => {
            "DELETE FROM embeddings WHERE segment_id = ?1 AND embedding_id = ?2 AND ?3 > 0
             RETURNING id"
        }
    };
    // Chroma ignores an addition of a drawer that is there.
    let old = if kind_ == Kind::Add { None } else { row_of(db, parts, id)? };
    // Whether the counts can change.
    let moves = parts.counted
        && (old.is_none()
            || kind_ == Kind::Delete
            || counts::KEYS.iter().any(|key| changes.contains_key(*key)));
    if let Some(old) = old.filter(|_| moves) {
        counts::note(db, &parts.table, old, -1)?;
    }
    let row: Option<i64> =
        db.prepare_cached(sql)?.query_row((&parts.table, id, number), |r| r.get(0)).optional()?;
    let Some(row) = row else { return Ok(false) };
    let forget_text = "DELETE FROM embedding_fulltext_search WHERE rowid = ?1";
    if kind_ == Kind::Delete {
        db.prepare_cached("DELETE FROM embedding_metadata WHERE id = ?1")?.execute([row])?;
        if parts.lists {
            db.prepare_cached("DELETE FROM embedding_metadata_array WHERE id = ?1")?
                .execute([row])?;
        }
        db.prepare_cached(forget_text)?.execute([row])?;
        return Ok(true);
    }
    for (key, value) in changes {
        let list = value.as_array().filter(|_| parts.lists);
        if parts.lists {
            db.prepare_cached("DELETE FROM embedding_metadata_array WHERE id = ?1 AND key = ?2")?
                .execute((row, key))?;
        }
        if value.is_null() || list.is_some() {
            db.prepare_cached("DELETE FROM embedding_metadata WHERE id = ?1 AND key = ?2")?
                .execute((row, key))?;
        }
        if let Some(items) = list {
            for item in items {
                let (text, whole, float, flag) = columns(item);
                db.prepare_cached(
                    "INSERT INTO embedding_metadata_array
                         (id, key, string_value, int_value, float_value, bool_value)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                )?
                .execute((row, key, text, whole, float, flag))?;
            }
        } else if !value.is_null() {
            let (text, whole, float, flag) = columns(value);
            db.prepare_cached(
                "INSERT INTO embedding_metadata
                     (id, key, string_value, int_value, float_value, bool_value)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6) ON CONFLICT (id, key) DO UPDATE SET
                     string_value = excluded.string_value, int_value = excluded.int_value,
                     float_value = excluded.float_value, bool_value = excluded.bool_value",
            )?
            .execute((row, key, text, whole, float, flag))?;
            if let (DOCUMENT, Some(text)) = (key.as_str(), text) {
                db.prepare_cached(forget_text)?.execute([row])?;
                db.prepare_cached(
                    "INSERT INTO embedding_fulltext_search (rowid, string_value) VALUES (?1, ?2)",
                )?
                .execute((row, text))?;
            }
        }
    }
    if moves {
        counts::note(db, &parts.table, row, 1)?;
    }
    Ok(true)
}

type Columns<'a> = (Option<&'a str>, Option<i64>, Option<f64>, Option<bool>);

fn columns(value: &Value) -> Columns<'_> {
    match value {
        Value::String(s) => (Some(s), None, None, None),
        Value::Bool(b) => (None, None, None, Some(*b)),
        Value::Number(n) if n.is_i64() => (None, n.as_i64(), None, None),
        Value::Number(n) => (None, None, n.as_f64(), None),
        _ => (None, None, None, None),
    }
}

/// Carries out the writes that a program queued and Chroma has not carried out in its tables yet.
/// They have to come before new ones, and before reads.
pub fn catch_up(db: &Connection, parts: &Parts) -> Result<()> {
    let done = applied(db, &parts.table)?;
    let mut find = db.prepare_cached(
        "SELECT seq_id, operation, id, metadata FROM embeddings_queue
         WHERE topic = ?1 AND seq_id > ?2 ORDER BY seq_id",
    )?;
    let mut rows = find.query((parts.topic(), done))?;
    let mut last = done;
    while let Some(row) = rows.next()? {
        last = row.get(0)?;
        let text: Option<String> = row.get(3)?;
        let changes = serde_json::from_str(text.as_deref().unwrap_or("{}"))
            .context("Chroma queued a write that cannot be read")?;
        apply(db, parts, last, Kind::of(row.get(1)?)?, &row.get::<_, String>(2)?, &changes)?;
    }
    if last > done {
        set_applied(db, &parts.table, last)?;
    }
    Ok(())
}

/// One collection while it is changed.
struct Writer<'a> {
    db: &'a Connection,
    parts: Parts,
    /// The kinds of value that were written under each key. Chroma keeps a list of them.
    kinds: BTreeSet<(String, &'static str)>,
    last: Option<i64>,
    /// Set when the numbers that SQLite would give are too low.
    next: Option<i64>,
}

impl<'a> Writer<'a> {
    fn new(db: &'a Connection, parts: Parts) -> Result<Self> {
        put_right(db, &parts)?;
        catch_up(db, &parts)?;
        // A segment never looks at a write with a lower number than its last one. That can happen
        // after a repair that emptied the queue.
        let queued: Option<i64> =
            db.query_row("SELECT max(seq_id) FROM embeddings_queue", [], |r| r.get(0))?;
        let mut find = db.prepare("SELECT seq_id FROM max_seq_id")?;
        let known = find.query_map([], |r| Ok(sequence(r.get_ref(0)?)))?;
        let highest = known.collect::<rusqlite::Result<Vec<_>>>()?.into_iter().max().unwrap_or(0);
        let next = (queued.unwrap_or(0) < highest).then_some(highest + 1);
        Ok(Self { db, parts, kinds: BTreeSet::new(), last: None, next })
    }

    fn open(db: &'a Connection, name: &str, lists: bool) -> Result<Option<Self>> {
        find(db, name, lists)?.map(|parts| Self::new(db, parts)).transpose()
    }

    /// Queues a write and carries it out. Returns whether it changed something.
    fn put(
        &mut self,
        kind_: Kind,
        id: &str,
        vector: Option<&[f32]>,
        changes: Option<Map<String, Value>>,
    ) -> Result<bool> {
        let changes = changes.map(|map| {
            let pairs = map.into_iter().map(|(k, v)| (k, storable(&v, self.parts.lists)));
            pairs.collect::<Map<_, _>>()
        });
        for (key, value) in changes.iter().flatten() {
            let value = value.as_array().and_then(|a| a.first()).unwrap_or(value);
            if let Some(kind) = kind(value)
                && !key.starts_with(DOCUMENT)
                && !self.kinds.iter().any(|(k, v)| k == key && *v == kind)
            {
                self.kinds.insert((key.clone(), kind));
            }
        }
        let blob: Option<Vec<u8>> =
            vector.map(|v| v.iter().flat_map(|x| x.to_le_bytes()).collect());
        let number: i64 = self
            .db
            .prepare_cached(
                "INSERT INTO embeddings_queue
                     (seq_id, operation, topic, id, vector, encoding, metadata)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7) RETURNING seq_id",
            )?
            .query_row(
                (
                    self.next.take(),
                    kind_ as i64,
                    self.parts.topic(),
                    id,
                    &blob,
                    blob.as_ref().map(|_| "FLOAT32"),
                    changes.as_ref().map(serde_json::to_string).transpose()?,
                ),
                |r| r.get(0),
            )?;
        self.last = Some(number);
        apply(self.db, &self.parts, number, kind_, id, changes.as_ref().unwrap_or(&Map::new()))
    }

    /// The keys that a stored drawer has, or `None` when it is not stored.
    fn keys(&self, id: &str) -> Result<Option<Vec<String>>> {
        let Some(row) = row_of(self.db, &self.parts, id)? else { return Ok(None) };
        let sql = match self.parts.lists {
            true => {
                "SELECT key FROM embedding_metadata WHERE id = ?1
                 UNION SELECT key FROM embedding_metadata_array WHERE id = ?1"
            }
            false => "SELECT key FROM embedding_metadata WHERE id = ?1",
        };
        let mut find = self.db.prepare_cached(sql)?;
        Ok(Some(find.query_map([row], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?))
    }

    /// The changes that replace a drawer's metadata. Chroma only merges, and null removes a key.
    fn replacing(&self, id: &str, meta: &Map<String, Value>) -> Result<Option<Map<String, Value>>> {
        let Some(keys) = self.keys(id)? else { return Ok(None) };
        let mut changes = clean(meta);
        for key in keys {
            if key != DOCUMENT {
                changes.entry(key).or_insert(Value::Null);
            }
        }
        Ok(Some(changes))
    }

    fn delete(&mut self, ids: &[String]) -> Result<u64> {
        let mut deleted = 0;
        for id in ids {
            if self.keys(id)?.is_some() {
                deleted += u64::from(self.put(Kind::Delete, id, None, None)?);
            }
        }
        Ok(deleted)
    }

    fn finish(self) -> Result<()> {
        if let Some(last) = self.last {
            set_applied(self.db, &self.parts.table, last)?;
        }
        self.note_kinds()
    }

    /// Adds new keys to the collection's schema. Chroma refuses a write that does not fit it.
    fn note_kinds(&self) -> Result<()> {
        if self.kinds.is_empty() {
            return Ok(());
        }
        let sql = "SELECT schema_str FROM collections WHERE id = ?1";
        let text: Option<String> =
            self.db.query_row(sql, [&self.parts.collection], |r| r.get(0))?;
        let Some(text) = text else { return Ok(()) };
        let mut schema: Value = serde_json::from_str(&text)?;
        let defaults = schema["defaults"].clone();
        let Some(keys) = schema["keys"].as_object_mut() else { return Ok(()) };
        let mut changed = false;
        for (key, kind) in self.kinds.iter().filter(|(k, _)| !k.starts_with('#')) {
            let known = keys.entry(key.clone()).or_insert_with(|| json!({}));
            if known.get(kind).is_none_or(Value::is_null) && !defaults[kind].is_null() {
                known[*kind] = defaults[*kind].clone();
                changed = true;
            }
        }
        if changed {
            let sql = "UPDATE collections SET schema_str = ?2 WHERE id = ?1";
            self.db.execute(sql, (&self.parts.collection, schema.to_string()))?;
        }
        Ok(())
    }
}

/// Metadata without what Chroma cannot store.
fn clean(meta: &Map<String, Value>) -> Map<String, Value> {
    let kept = |(k, v): &(&String, &Value)| !v.is_null() && !k.starts_with("chroma:");
    let mut out: Map<String, Value> =
        meta.iter().filter(kept).map(|(k, v)| (k.clone(), v.clone())).collect();
    if out.is_empty() {
        out.insert(EMPTY.into(), true.into());
    }
    out
}

impl Collection {
    pub fn new(local: Arc<Local>, name: &str) -> Self {
        Self { local, name: name.to_owned() }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn sibling(&self, name: &str) -> Self {
        Self::new(self.local.clone(), name)
    }

    /// Deletes the summaries of drawers that change, because they tell the old text and place.
    fn drop_summaries(&self, tx: &Connection, ids: &[String], lists: bool) -> Result<()> {
        if ids.is_empty() || !self.holds_drawers() {
            return Ok(());
        }
        if let Some(mut summaries) = Writer::open(tx, SUMMARIES, lists)? {
            summaries.delete(ids)?;
            summaries.finish()?;
        }
        Ok(())
    }

    pub fn holds_drawers(&self) -> bool {
        holds_drawers(&self.name)
    }

    /// Brings the vector index up to date when enough writes wait for it.
    fn tend(&self, turn: &Arc<Turn>) {
        self.local.tend(&self.name, turn);
    }

    pub fn upsert(
        &self,
        model: &str,
        rows: &[NewDrawer],
        vectors: &[Vec<f32>],
        change: &Change,
    ) -> Result<()> {
        if rows.is_empty() && !self.exists()? {
            return Ok(());
        }
        if !rows.is_empty() {
            self.local.check_disk()?;
        }
        self.local.keep_revisions(&change.journal)?;
        let last: HashMap<&str, usize> =
            rows.iter().enumerate().map(|(i, r)| (r.id.as_str(), i)).collect();
        let ((), turn) = self.local.write(|tx, lists| {
            let function = embedding_function(model);
            let parts = match find(tx, &self.name, lists)? {
                Some(parts) => parts,
                None => create(tx, &self.name, function.as_ref(), lists)?,
            };
            if let Some(vector) = vectors.first()
                && parts.dimension != Some(vector.len())
            {
                if let Some(have) = parts.dimension {
                    bail!(
                        "this palace holds {have}-dimension vectors, but {model} makes {}",
                        vector.len()
                    );
                }
                let sql = "UPDATE collections SET dimension = ?2 WHERE id = ?1";
                tx.execute(sql, (&parts.collection, vector.len() as i64))?;
            }
            let mut writer = Writer::new(tx, parts)?;
            let ids: Vec<String> = rows.iter().map(|r| r.id.clone()).collect();
            self.drop_summaries(tx, &[ids.as_slice(), &change.delete].concat(), lists)?;
            writer.delete(&change.delete)?;
            for (id, meta) in &change.restamp {
                if let Some(changes) = writer.replacing(id, meta)? {
                    writer.put(Kind::Update, id, None, Some(changes))?;
                }
            }
            for (i, (row, vector)) in rows.iter().zip(vectors).enumerate() {
                if last[row.id.as_str()] != i {
                    continue;
                }
                let mut changes = match writer.replacing(&row.id, &row.metadata)? {
                    Some(changes) => changes,
                    None => clean(&row.metadata),
                };
                changes.insert(DOCUMENT.into(), row.document.clone().into());
                writer.put(Kind::Upsert, &row.id, Some(vector), Some(changes))?;
            }
            writer.finish()
        })?;
        self.tend(&turn);
        Ok(())
    }

    /// Gives vectors to drawers that have none. Their texts and metadata stay as they are.
    pub fn add_vectors(&self, vectors: &[(String, Vec<f32>)]) -> Result<()> {
        self.local.check_disk()?;
        let ((), turn) = self.local.write(|tx, lists| {
            let Some(mut writer) = Writer::open(tx, &self.name, lists)? else { return Ok(()) };
            for (id, vector) in vectors {
                let fits = writer.parts.dimension == Some(vector.len());
                ensure!(fits, "the model makes vectors of another size than this palace holds");
                // The drawer may have been deleted in the meantime.
                if writer.keys(id)?.is_some() {
                    writer.put(Kind::Upsert, id, Some(vector), None)?;
                }
            }
            writer.finish()
        })?;
        self.tend(&turn);
        Ok(())
    }

    /// Changes metadata only, keeping text and vectors.
    pub fn set_metadata(&self, drawers: &[Drawer]) -> Result<()> {
        self.local.check_disk()?;
        let ((), turn) = self.local.write(|tx, lists| {
            let Some(mut writer) = Writer::open(tx, &self.name, lists)? else { return Ok(()) };
            let ids: Vec<String> = drawers.iter().map(|d| d.id.clone()).collect();
            self.drop_summaries(tx, &ids, lists)?;
            for d in drawers {
                if let Some(changes) = writer.replacing(&d.id, &d.metadata)? {
                    writer.put(Kind::Update, &d.id, None, Some(changes))?;
                }
            }
            writer.finish()
        })?;
        self.tend(&turn);
        Ok(())
    }

    pub fn delete(&self, ids: &[String]) -> Result<u64> {
        if ids.is_empty() || self.known(ids)?.is_empty() {
            return Ok(0);
        }
        let (deleted, turn) = self.local.write(|tx, lists| {
            let Some(mut writer) = Writer::open(tx, &self.name, lists)? else { return Ok(0) };
            self.drop_summaries(tx, ids, lists)?;
            let deleted = writer.delete(ids)?;
            writer.finish()?;
            Ok(deleted)
        })?;
        self.tend(&turn);
        Ok(deleted)
    }

    /// Makes all of `changes` in one transaction, and `also` right before it ends. Returns how
    /// many drawers each of them changed.
    pub fn retag(
        &self,
        changes: &[Retag<'_>],
        also: impl FnOnce(&[u64]) -> Result<()>,
    ) -> Result<Vec<u64>> {
        self.local.check_disk()?;
        let (counts, turn) = self.local.write(|tx, lists| {
            let mut counts = Vec::new();
            for change in changes {
                let Some(mut writer) = Writer::open(tx, change.collection, lists)? else {
                    counts.push(0);
                    continue;
                };
                let mut p = Params::default();
                let segment = p.push(writer.parts.table.clone());
                let inside = match change.rows {
                    Rows::Sources(_) => found_in(&segment),
                    Rows::All if !leads(change.filter).is_empty() => found_in(&segment),
                    _ => format!("e.segment_id = {segment}"),
                };
                let mut filter = to_sql(change.filter, Plan::Find, &mut p)?;
                match change.rows {
                    Rows::All => {}
                    Rows::Ids(ids) => {
                        let ids = p.strings(ids);
                        filter +=
                            &format!(" AND e.embedding_id IN (SELECT value FROM json_each({ids}))");
                    }
                    Rows::Sources(sources) => {
                        filter += &format!(" AND {}", from_sources(sources, &mut p));
                    }
                }
                let sql = format!(
                    "SELECT e.embedding_id, NOT {BOOKKEEPING} FROM embeddings e
                     WHERE {inside} AND {filter}"
                );
                let mut find = tx.prepare(&sql)?;
                let found: Vec<(String, bool)> = find
                    .query_map(p.refs(), |r| Ok((r.get(0)?, r.get(1)?)))?
                    .collect::<rusqlite::Result<_>>()?;
                let patch = change.patch.as_object().context("a change must be an object")?;
                for (id, _) in &found {
                    writer.put(Kind::Update, id, None, Some(patch.clone()))?;
                }
                writer.finish()?;
                counts.push(found.iter().filter(|(_, memory)| *memory).count() as u64);
                let ids: Vec<String> = found.into_iter().map(|(id, _)| id).collect();
                self.sibling(change.collection).drop_summaries(tx, &ids, lists)?;
            }
            also(&counts)?;
            Ok(counts)
        })?;
        let mut names: Vec<&str> = changes.iter().map(|c| c.collection).collect();
        names.dedup();
        for name in names {
            self.sibling(name).tend(&turn);
        }
        Ok(counts)
    }
}

/// How Chroma names the model of a collection. It only knows its own.
fn embedding_function(model: &str) -> Option<Value> {
    let known = model == MINILM_NAME;
    known.then(|| {
        let config = json!({"preferred_providers": ["CPUExecutionProvider"]});
        json!({"type": "known", "name": "default", "config": config})
    })
}

fn holds_drawers(collection: &str) -> bool {
    ![SUMMARIES, "mempalace_closets", "mempalace_assets"].contains(&collection)
}

/// Compares the names that the two programs have for the same models.
fn same_model(a: &str, b: &str) -> bool {
    let common = |name: &str| match name {
        MINILM_NAME | "default" => "minilm".to_owned(),
        GEMMA_NAME => "embeddinggemma".to_owned(),
        other => other.to_owned(),
    };
    common(a) == common(b)
}

/// Whether drawer `e`, which another condition finds by its number, is in a segment. Without the
/// `+`, SQLite goes through the ids of the whole segment instead, to have them in order or because
/// it takes that for quicker.
fn found_in(segment: &str) -> String {
    format!("+e.segment_id = {segment}")
}

fn from_sources(sources: &[String], p: &mut Params) -> String {
    let list = p.strings(sources);
    format!(
        "e.id IN (SELECT m.id FROM embedding_metadata m WHERE m.key = 'source_file'
             AND m.string_value IN (SELECT value FROM json_each({list})))"
    )
}

// ---------------------------------------------------------------- reads

fn value_of(row: &Row<'_>, at: usize) -> rusqlite::Result<Value> {
    if let Some(text) = row.get::<_, Option<String>>(at)? {
        return Ok(text.into());
    }
    if let Some(flag) = row.get::<_, Option<i64>>(at + 3)? {
        return Ok((flag != 0).into());
    }
    if let Some(whole) = row.get::<_, Option<i64>>(at + 1)? {
        return Ok(whole.into());
    }
    Ok(row.get::<_, Option<f64>>(at + 2)?.into())
}

/// A collection as it is at one moment.
pub struct Reader {
    pub db: Connection,
    pub parts: Parts,
}

impl Reader {
    /// The conditions for the memories that a query covers.
    fn covers(&self, query: &Query, plan: Plan, p: &mut Params) -> Result<String> {
        let segment = p.push(self.parts.table.clone());
        let several = query.filter.as_ref().map_or(0, |f| leads(f).len());
        let plan = if plan == Plan::Find && several > 0 { Plan::Lead } else { plan };
        let mut sql = match plan {
            Plan::Lead => format!("{} AND NOT {}", found_in(&segment), bookkeeping(&segment)),
            Plan::Find => {
                format!("e.segment_id = {segment} AND NOT {}", bookkeeping(&segment))
            }
            Plan::Check => format!("e.segment_id = {segment} AND NOT {BOOKKEEPING}"),
        };
        let mut rest = plan;
        if several > 1
            && plan == Plan::Lead
            && let Some((lead, _)) = self.lead(query)?
        {
            // The others can hold for millions, as a room can that many wings have.
            let lead = p.push(serde_json::to_string(&lead)?);
            sql += &format!(
                " AND e.id IN (SELECT m.id FROM json_each({lead}) v CROSS JOIN embedding_metadata m
                     WHERE m.key = v.value ->> 0 AND m.string_value = v.value ->> 1)"
            );
            rest = Plan::Check;
        }
        if let Some(filter) = &query.filter {
            sql += &format!(" AND {}", to_sql(filter, rest, p)?);
        }
        for (bound, op) in [(query.since, ">="), (query.before, "<")] {
            if let Some(at) = bound {
                let at = p.push(at.timestamp_micros());
                sql += &format!(" AND instant({}) {op} {at}", field("filed_at", p));
            }
        }
        if let Some(after) = &query.after {
            sql += &format!(" AND e.embedding_id > {}", p.push(after.clone()));
        }
        Ok(sql)
    }

    /// The names of which every drawer under the filter of a query has one, and whether they have
    /// so few that to sort them takes no time. The narrowest if there are several, such as a wing
    /// and a room.
    fn lead<'a>(&self, query: &'a Query) -> Result<Option<(Lead<'a>, bool)>> {
        let mut find = self.db.prepare(
            "SELECT count(*) < ?2 FROM (SELECT 1 FROM json_each(?1) v CROSS JOIN embedding_metadata m
                 WHERE m.key = v.value ->> 0 AND m.string_value = v.value ->> 1 LIMIT ?2)",
        )?;
        let mut all = query.filter.iter().flat_map(leads);
        let first = all.next();
        for any in first.iter().cloned().chain(all) {
            if find.query_row((serde_json::to_string(&any)?, FEW as i64 / 10), |r| r.get(0))? {
                return Ok(Some((any, true)));
            }
        }
        Ok(first.map(|first| (first, false)))
    }

    /// Looks for a page of a list among the next drawers by id. The ids of most drawers begin with
    /// their wing and room, so a page that follows another one is there. May find too few.
    fn walk(&self, query: &Query, limit: i64, offset: i64) -> Result<Vec<Drawer>> {
        let mut p = Params::default();
        let filter = self.covers(query, Plan::Check, &mut p)?;
        let after = p.push(query.after.clone().unwrap_or_default());
        let (limit, offset) = (p.push(limit), p.push(offset));
        let sql = format!(
            "SELECT e.id, e.embedding_id FROM (
                 SELECT id, segment_id, embedding_id FROM embeddings
                 WHERE segment_id = '{}' AND embedding_id > {after}
                 ORDER BY embedding_id LIMIT 20000) e
             WHERE {filter} ORDER BY e.embedding_id LIMIT {limit} OFFSET {offset}",
            self.parts.table
        );
        self.drawers(&sql, &p)
    }

    /// The wings and rooms of the memories under `filter`, by id.
    fn places(
        &self,
        table: &str,
        filter: &str,
        p: &Params,
    ) -> Result<HashMap<String, (String, String)>> {
        let sql = format!(
            "SELECT e.embedding_id, COALESCE(w.string_value, ''), COALESCE(o.string_value, '')
             FROM {table}
             LEFT JOIN embedding_metadata w ON w.id = e.id AND w.key = 'wing'
             LEFT JOIN embedding_metadata o ON o.id = e.id AND o.key = 'room'
             WHERE {filter} AND e.segment_id = '{}' AND NOT {BOOKKEEPING}",
            self.parts.table
        );
        let mut find = self.db.prepare(&sql)?;
        let rows = find.query_map(p.refs(), |r| Ok((r.get(0)?, (r.get(1)?, r.get(2)?))))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    fn places_of(&self, ids: &[String]) -> Result<HashMap<String, (String, String)>> {
        let mut p = Params::default();
        let ids = p.strings(ids);
        self.places(
            "embeddings e",
            &format!("e.embedding_id IN (SELECT value FROM json_each({ids}))"),
            &p,
        )
    }

    /// The numbers of the newest drawers, found by the index on their dates. `None` if it is no
    /// quicker than to sort all.
    fn newest(&self, query: &Query, wanted: usize) -> Result<Option<Vec<i64>>> {
        if wanted == 0 || wanted > 10_000 {
            return Ok(None);
        }
        if query.is_filtered() {
            let mut p = Params::default();
            let filter = self.covers(query, Plan::Find, &mut p)?;
            let few = p.push(FEW as i64);
            let sql = format!(
                "SELECT count(*) < {few} FROM (SELECT 1 FROM embeddings e WHERE {filter} LIMIT {few})"
            );
            if self.db.query_row(&sql, p.refs(), |r| r.get(0))? {
                return Ok(None);
            }
        }
        const DATES: &str = "FROM embedding_metadata m WHERE m.key = 'filed_at'
                             AND m.string_value IS NOT NULL";
        // Dates that are all written in one way sort like the text. Others do so nearly.
        let sql = format!("SELECT EXISTS (SELECT 1 {DATES} AND NOT is_plain(m.string_value))");
        let mixed: bool = self.db.query_row(&sql, [], |r| r.get(0))?;
        let slack = if mixed { 2 * 86_400_000_000 } else { 1_000_000 };

        let mut p = Params::default();
        let filter = self.covers(query, Plan::Check, &mut p)?;
        let mut check = self.db.prepare(&format!(
            "SELECT e.embedding_id FROM embeddings e WHERE {filter} AND e.id = ?{}",
            p.0.len() + 1
        ))?;
        let mut find = self.db.prepare(&format!(
            "SELECT m.id, instant(m.string_value) {DATES} ORDER BY m.string_value DESC"
        ))?;
        let mut rows = find.query([])?;
        // The best so far, the last of them on top.
        let mut best: BinaryHeap<(Reverse<i64>, String, i64)> = BinaryHeap::new();
        while let Some(row) = rows.next()? {
            let (number, Some(at)) = (row.get::<_, i64>(0)?, row.get::<_, Option<i64>>(1)?) else {
                continue;
            };
            if best.len() == wanted && best.peek().is_some_and(|last| at + slack < last.0.0) {
                let sorted = best.into_sorted_vec();
                return Ok(Some(sorted.into_iter().map(|(_, _, number)| number).collect()));
            }
            let mut values = p.0.clone();
            values.push(number.into());
            let id =
                check.query_row(rusqlite::params_from_iter(values), |r| r.get(0)).optional()?;
            if let Some(id) = id {
                best.push((Reverse(at), id, number));
                if best.len() > wanted {
                    best.pop();
                }
            }
        }
        Ok(None)
    }

    /// Reads the drawers that a statement names by their numbers and ids.
    fn drawers(&self, sql: &str, p: &Params) -> Result<Vec<Drawer>> {
        let mut find = self.db.prepare(sql)?;
        let mut values = self.db.prepare(
            "SELECT key, string_value, int_value, float_value, bool_value
             FROM embedding_metadata WHERE id = ?1",
        )?;
        let mut items = match self.parts.lists {
            true => Some(self.db.prepare(
                "SELECT key, string_value, int_value, float_value, bool_value
                 FROM embedding_metadata_array WHERE id = ?1 ORDER BY rowid",
            )?),
            false => None,
        };
        let (mut rows, mut out) = (find.query(p.refs())?, Vec::new());
        while let Some(row) = rows.next()? {
            let number: i64 = row.get(0)?;
            let (mut document, mut metadata) = (String::new(), Map::new());
            let mut found = values.query([number])?;
            while let Some(row) = found.next()? {
                let key: String = row.get(0)?;
                match value_of(row, 1)? {
                    Value::String(text) if key == DOCUMENT => document = text,
                    Value::Null => {}
                    _ if key == EMPTY => {}
                    value => drop(metadata.insert(key, value)),
                }
            }
            if let Some(items) = &mut items {
                let mut found = items.query([number])?;
                while let Some(row) = found.next()? {
                    let list = metadata.entry(row.get::<_, String>(0)?).or_insert(json!([]));
                    if let Some(list) = list.as_array_mut() {
                        list.push(value_of(row, 1)?);
                    }
                }
            }
            out.push(Drawer { id: row.get(1)?, document, metadata, distance: None });
        }
        Ok(out)
    }

    fn by_id(&self, ids: &[String]) -> Result<Vec<Drawer>> {
        let mut p = Params::default();
        let (segment, ids) = (p.push(self.parts.table.clone()), p.strings(ids));
        let sql = format!(
            "SELECT e.id, e.embedding_id FROM embeddings e WHERE e.segment_id = {segment}
             AND e.embedding_id IN (SELECT value FROM json_each({ids}))"
        );
        self.drawers(&sql, &p)
    }

    /// The found drawers with their distances, in the order in which they were found.
    fn place(&self, found: Vec<(String, Option<f64>)>) -> Result<Vec<Drawer>> {
        let ids: Vec<String> = found.iter().map(|(id, _)| id.clone()).collect();
        let mut rows: HashMap<String, Drawer> =
            self.by_id(&ids)?.into_iter().map(|d| (d.id.clone(), d)).collect();
        let place = |(id, distance)| Some(Drawer { distance, ..rows.remove::<String>(&id)? });
        Ok(found.into_iter().filter_map(place).collect())
    }

    /// Searches Chroma's index of the parts of words. Returns how many of `tokens` each drawer
    /// holds as whole words.
    fn with_words(
        &self,
        parts: &str,
        tokens: &[String],
        limit: usize,
        query: &Query,
    ) -> Result<Vec<(usize, Drawer)>> {
        let mut p = Params::default();
        let filter = self.covers(query, Plan::Check, &mut p)?;
        let (parts, limit) = (p.push(parts.to_owned()), p.push(limit as i64 * 4));
        let sql = format!(
            "SELECT e.id, e.embedding_id FROM embedding_fulltext_search s
             JOIN embeddings e ON e.id = s.rowid
             WHERE s.string_value MATCH {parts} AND {filter} ORDER BY s.rank LIMIT {limit}"
        );
        Ok(counted(self.drawers(&sql, &p)?, tokens))
    }

    /// The same for words of one or two letters, which that index does not have.
    fn with_short_words(
        &self,
        tokens: &[String],
        limit: usize,
        query: &Query,
    ) -> Result<Vec<(usize, Drawer)>> {
        let mut p = Params::default();
        let filter = self.covers(query, Plan::Find, &mut p)?;
        let (list, limit) = (p.strings(tokens), p.push(limit as i64 * 4));
        let sql = format!(
            "SELECT e.id, e.embedding_id FROM embeddings e
             JOIN embedding_metadata d ON d.id = e.id AND d.key = '{DOCUMENT}'
             JOIN json_each({list}) t ON instr(lower(d.string_value), t.value) > 0
             WHERE {filter} GROUP BY e.id ORDER BY count(*) DESC, e.id LIMIT {limit}"
        );
        Ok(counted(self.drawers(&sql, &p)?, tokens))
    }

    /// Which of these drawers the query covers.
    fn covered(&self, ids: &[String], query: &Query) -> Result<HashSet<String>> {
        let mut p = Params::default();
        let filter = self.covers(query, Plan::Check, &mut p)?;
        let ids = p.strings(ids);
        let sql = format!(
            "SELECT e.embedding_id FROM embeddings e
             WHERE {filter} AND e.embedding_id IN (SELECT value FROM json_each({ids}))"
        );
        let mut find = self.db.prepare(&sql)?;
        Ok(find.query_map(p.refs(), |r| r.get(0))?.collect::<rusqlite::Result<_>>()?)
    }
}

/// Counts the words that each drawer holds, and leaves out those without any.
fn counted(drawers: Vec<Drawer>, tokens: &[String]) -> Vec<(usize, Drawer)> {
    let count = |d: &Drawer| {
        let words: HashSet<String> = text::tokenize(&d.document).into_iter().collect();
        tokens.iter().filter(|t| words.contains(*t)).count()
    };
    drawers.into_iter().map(|d| (count(&d), d)).filter(|(n, _)| *n > 0).collect()
}

/// The text of a drawer's metadata value.
pub fn field(key: &str, p: &mut Params) -> String {
    let key = p.push(key.to_owned());
    format!(
        "(SELECT CAST(COALESCE(f.string_value, CASE f.bool_value WHEN 1 THEN 'true'
              WHEN 0 THEN 'false' END, f.int_value, f.float_value) AS TEXT)
          FROM embedding_metadata f WHERE f.id = e.id AND f.key = {key})"
    )
}

impl Collection {
    /// Opens the collection for reading. `None` when nothing was ever filed there.
    pub fn read(&self) -> Result<Option<Reader>> {
        self.begin(false)
    }

    /// The same, for work that needs the vector index.
    fn read_index(&self) -> Result<Option<Reader>> {
        self.begin(true)
    }

    fn begin(&self, with_index: bool) -> Result<Option<Reader>> {
        let Some((mut db, lists)) = self.local.chroma()? else { return Ok(None) };
        let Some(parts) = find(&db, &self.name, lists)? else { return Ok(None) };
        let waiting = "SELECT EXISTS (SELECT 1 FROM embeddings_queue
                       WHERE topic = ?1 AND seq_id > ?2)";
        let done = applied(&db, &parts.table)?;
        if db.query_row(waiting, (parts.topic(), done), |r| r.get(0))? {
            let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
            catch_up(&tx, &parts)?;
            self.local.commit(tx)?;
        }
        if with_index {
            self.open_index(&db, &parts)?;
        }
        // Everything that is read sees the database as it is now. SQLite waits for writers at the
        // first read, so that is done here. A reader that waited later, when it has the vector
        // index, would keep others from it for which the writer waits.
        db.execute_batch("BEGIN; SELECT 1 FROM max_seq_id LIMIT 1;")?;
        Ok(Some(Reader { db, parts }))
    }

    pub fn exists(&self) -> Result<bool> {
        let Some((db, lists)) = self.local.chroma()? else { return Ok(false) };
        Ok(find(&db, &self.name, lists)?.is_some())
    }

    pub fn dimension(&self) -> Result<Option<usize>> {
        let Some((db, lists)) = self.local.chroma()? else { return Ok(None) };
        Ok(find(&db, &self.name, lists)?.and_then(|p| p.dimension))
    }

    /// The model that Chroma notes with this collection, if it is one that Chroma knows.
    pub fn model(&self) -> Result<Option<String>> {
        let Some((db, _)) = self.local.chroma()? else { return Ok(None) };
        let sql = "SELECT schema_str, config_json_str FROM collections WHERE name = ?1";
        let texts: Option<(Option<String>, Option<String>)> =
            db.query_row(sql, [&self.name], |r| Ok((r.get(0)?, r.get(1)?))).optional()?;
        let Some((schema, config)) = texts else { return Ok(None) };
        let read = |text: Option<String>| -> Value {
            text.and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
        };
        let (schema, config) = (read(schema), read(config));
        let own = &schema["keys"]["#embedding"]["float_list"]["vector_index"]["config"];
        let functions = [&own["embedding_function"], &config["embedding_function"]];
        Ok(functions.iter().find_map(|f| f["name"].as_str()).map(str::to_owned))
    }

    /// Refuses vectors from another model than the one that was noted.
    pub fn check_model(&self, model: &str, dimension: usize, record: bool) -> Result<()> {
        match self.local.noted_model(&self.name)? {
            Some(noted) if !same_model(&noted, model) => {
                bail!("this palace was filed with {noted}, not {model}; use the same embedder")
            }
            None if record => {
                let name = match model {
                    MINILM_NAME => "minilm",
                    GEMMA_NAME => "embeddinggemma",
                    other => other,
                };
                self.local.note_model(&self.name, name, dimension)
            }
            _ => Ok(()),
        }
    }

    /// Some texts with their vectors.
    pub fn examples(&self, count: i64) -> Result<Vec<(String, Vec<f32>)>> {
        let drawers = self.sample(&Query::default(), count, 0)?;
        let Some(r) = self.read_index()?.filter(|_| !drawers.is_empty()) else { return Ok(vec![]) };
        self.with_index(&r, |index| {
            let mut out = Vec::new();
            for d in drawers {
                if let Some(vector) = index.vector(&d.id)? {
                    out.push((d.document, vector));
                }
            }
            Ok(out)
        })
    }

    pub fn known(&self, ids: &[String]) -> Result<HashSet<String>> {
        let Some(r) = self.read()?.filter(|_| !ids.is_empty()) else { return Ok(HashSet::new()) };
        let sql = "SELECT embedding_id FROM embeddings WHERE segment_id = ?1
                   AND embedding_id IN (SELECT value FROM json_each(?2))";
        let mut find = r.db.prepare(sql)?;
        let ids = serde_json::to_string(ids)?;
        let known = find.query_map((&r.parts.table, ids), |r| r.get(0))?;
        Ok(known.collect::<rusqlite::Result<_>>()?)
    }

    pub fn get(&self, ids: &[String]) -> Result<Vec<Drawer>> {
        self.read()?.map_or(Ok(vec![]), |r| r.by_id(ids))
    }

    pub fn source_rows(&self, source: &str) -> Result<Vec<Drawer>> {
        let Some(r) = self.read()? else { return Ok(vec![]) };
        let mut p = Params::default();
        let (segment, source) = (p.push(r.parts.table.clone()), p.push(source.to_owned()));
        let sql = format!(
            "SELECT e.id, e.embedding_id FROM embeddings e WHERE {}
             AND e.id IN (SELECT m.id FROM embedding_metadata m
                          WHERE m.key = 'source_file' AND m.string_value = {source})
             ORDER BY e.embedding_id",
            found_in(&segment)
        );
        r.drawers(&sql, &p)
    }

    pub fn source_states(
        &self,
        fields: &[&str],
        sources: &[String],
    ) -> Result<Vec<(Vec<Option<String>>, i64)>> {
        let Some(r) = self.read()?.filter(|_| !sources.is_empty()) else { return Ok(vec![]) };
        let mut p = Params::default();
        let segment = p.push(r.parts.table.clone());
        let filter = format!("{} AND {}", found_in(&segment), from_sources(sources, &mut p));
        let sql = r.group(fields, &filter, &mut p, |f| f);
        r.count(fields.len(), &sql, &p)
    }

    pub fn list(
        &self,
        query: &Query,
        limit: Option<i64>,
        offset: i64,
        recent: bool,
    ) -> Result<Vec<Drawer>> {
        let Some(r) = self.read()? else { return Ok(vec![]) };
        if recent
            && let Some(limit) = limit
            && let Some(found) = r.newest(query, (limit + offset).max(0) as usize)?
        {
            let mut p = Params::default();
            let numbers =
                p.push(serde_json::to_string(&found[(offset as usize).min(found.len())..])?);
            let sql = format!(
                "SELECT e.id, e.embedding_id FROM json_each({numbers}) n
                 CROSS JOIN embeddings e ON e.id = n.value ORDER BY n.key"
            );
            return r.drawers(&sql, &p);
        }
        if !recent
            && let Some(limit) = limit
            && !r.lead(query)?.is_some_and(|(_, narrow)| narrow)
        {
            let found = r.walk(query, limit, offset)?;
            if found.len() as i64 == limit {
                return Ok(found);
            }
        }
        let mut p = Params::default();
        let filter = r.covers(query, Plan::Find, &mut p)?;
        let order = match recent {
            true => format!("instant({}) DESC NULLS LAST, ", field("filed_at", &mut p)),
            false => String::new(),
        };
        let (limit, offset) = (p.push(limit.unwrap_or(-1)), p.push(offset));
        let sql = format!(
            "SELECT e.id, e.embedding_id FROM embeddings e WHERE {filter}
             ORDER BY {order}e.embedding_id LIMIT {limit} OFFSET {offset}"
        );
        r.drawers(&sql, &p)
    }

    pub fn sample(&self, query: &Query, count: i64, seed: i64) -> Result<Vec<Drawer>> {
        let Some(r) = self.read()? else { return Ok(vec![]) };
        let mut p = Params::default();
        let filter = r.covers(query, Plan::Find, &mut p)?;
        let (seed, count) = (p.push(seed.to_string()), p.push(count));
        let sql = format!(
            "SELECT e.id, e.embedding_id FROM embeddings e WHERE {filter}
             ORDER BY shuffled({seed} || e.embedding_id), e.embedding_id LIMIT {count}"
        );
        r.drawers(&sql, &p)
    }

    /// The names of all wings, each found with one step through the index on texts.
    pub fn wings(&self) -> Result<Vec<String>> {
        let Some(r) = self.read()? else { return Ok(vec![]) };
        let next = "SELECT min(string_value) FROM embedding_metadata
                    WHERE key = 'wing' AND string_value IS NOT NULL";
        let sql = format!(
            "WITH RECURSIVE names(n) AS (
                 {next} UNION ALL SELECT ({next} AND string_value > n) FROM names WHERE n IS NOT NULL)
             SELECT n FROM names WHERE n IS NOT NULL"
        );
        let mut find = r.db.prepare(&sql)?;
        Ok(find.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?)
    }

    pub fn count(&self, query: &Query) -> Result<i64> {
        let Some(r) = self.read()? else { return Ok(0) };
        let mut p = Params::default();
        let filter = r.covers(query, Plan::Find, &mut p)?;
        let sql = format!("SELECT count(*) FROM embeddings e WHERE {filter}");
        Ok(self.local.counted(&r, 0, &sql, &p)?.first().map_or(0, |(_, n)| *n))
    }

    pub fn group(&self, fields: &[&str], filter: Option<Value>) -> Result<Vec<(Vec<String>, i64)>> {
        let Some(r) = self.read()? else { return Ok(vec![]) };
        let mut p = Params::default();
        let filter = r.covers(&Query { filter, ..Query::default() }, Plan::Find, &mut p)?;
        let named = |f: String| format!("COALESCE(NULLIF({f}, ''), 'unknown')");
        let sql = r.group(fields, &filter, &mut p, named);
        let rows = self.local.counted(&r, fields.len(), &sql, &p)?;
        let text = |v: &[Option<String>]| v.iter().flatten().cloned().collect();
        Ok(rows.iter().map(|(values, n)| (text(values), *n)).collect())
    }

    /// For each wing, a text that changes when its drawers do.
    pub fn wing_marks(&self) -> Result<BTreeMap<String, String>> {
        let Some(r) = self.read()? else { return Ok(BTreeMap::new()) };
        let mut p = Params::default();
        let filter = r.covers(&Query::default(), Plan::Find, &mut p)?;
        let wing = field("wing", &mut p);
        let sql = format!(
            "SELECT {wing}, count(*) || ' ' || max(e.seq_id) FROM embeddings e WHERE {filter}
             GROUP BY 1 HAVING {wing} <> ''"
        );
        let mut find = r.db.prepare(&sql)?;
        let marks = find.query_map(p.refs(), |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(marks.collect::<rusqlite::Result<_>>()?)
    }

    // ------------------------------------------------------------ search

    /// Opens the files of the vector index if they are not. This is done before a search begins to
    /// read the database, because nobody can write while it does.
    fn open_index(&self, db: &Connection, parts: &Parts) -> Result<()> {
        let slot = self.local.index(&self.name);
        // Nothing is read from the database while the slot is held, as that can wait for a writer
        // who waits for a search that wants the slot.
        let is_open = || -> Result<bool> {
            let written = applied(db, &parts.vectors)?;
            let held = slot.read().unwrap_or_else(|e| e.into_inner());
            Ok(held.as_ref().is_some_and(|i| i.is_open(written, parts, &self.local.folder)))
        };
        if is_open()? {
            return Ok(());
        }
        let _one = self.local.opening.lock().unwrap_or_else(|e| e.into_inner());
        if !is_open()? {
            let index = Index::open(db, parts, &self.local.folder)?;
            *slot.write().unwrap_or_else(|e| e.into_inner()) = Some(index);
        }
        Ok(())
    }

    /// Runs `work` with the vector index of this collection, after reading what is new.
    fn with_index<T>(&self, r: &Reader, work: impl FnOnce(&Index) -> Result<T>) -> Result<T> {
        let slot = self.local.index(&self.name);
        {
            let held = slot.read().unwrap_or_else(|e| e.into_inner());
            if let Some(index) = &*held
                && index.is_current(&r.db, &r.parts, &self.local.folder)?
            {
                return work(index);
            }
        }
        let mut held = slot.write().unwrap_or_else(|e| e.into_inner());
        Index::refresh(&mut held, &r.db, &r.parts, &self.local.folder)?;
        let index = held.as_ref().context("the vector index is not open")?;
        if let Some(problem) = index.problem() {
            self.local.warn(format!("{}: {problem}", self.name));
        }
        work(index)
    }

    /// What is wrong with the vector index, when search misses drawers because of it.
    pub fn index_problem(&self) -> Result<Option<String>> {
        let Some(r) = self.read_index()? else { return Ok(None) };
        self.with_index(&r, |index| Ok(index.problem()))
    }

    pub fn nearest(
        &self,
        vector: &[f32],
        limit: usize,
        query: &Query,
        width: usize,
    ) -> Result<Vec<Drawer>> {
        let Some(r) = self.read_index()?.filter(|_| limit > 0) else { return Ok(vec![]) };
        let few = match query.is_filtered() {
            true => {
                let mut p = Params::default();
                let filter = r.covers(query, Plan::Find, &mut p)?;
                let sql = format!(
                    "SELECT e.embedding_id FROM embeddings e WHERE {filter} LIMIT {}",
                    FEW + 1
                );
                let mut find = r.db.prepare(&sql)?;
                let ids: Vec<String> =
                    find.query_map(p.refs(), |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
                (ids.len() <= FEW).then_some(ids)
            }
            false => None,
        };
        let found = self.with_index(&r, |index| {
            if let Some(ids) = few {
                return index.among(vector, &ids, limit);
            }
            // Take some more than asked for, because not all of them are covered.
            let mut wanted = limit + 32;
            loop {
                let mut found = index.nearest(vector, wanted, width)?;
                let all = found.len() < wanted;
                let ids: Vec<String> = found.iter().map(|(id, _)| id.clone()).collect();
                let covered = r.covered(&ids, query)?;
                found.retain(|(id, _)| covered.contains(id));
                if all || found.len() >= limit {
                    found.truncate(limit);
                    return Ok(found);
                }
                wanted *= 8;
            }
        })?;
        r.place(found.into_iter().map(|(id, d)| (id, Some(d))).collect())
    }

    /// The nearest of these drawers.
    pub fn among(
        &self,
        vector: &[f32],
        ids: &[String],
        limit: usize,
    ) -> Result<Vec<(String, f64)>> {
        let Some(r) = self.read_index()? else { return Ok(vec![]) };
        self.with_index(&r, |index| index.among(vector, ids, limit))
    }

    /// Those of these drawers that a query covers.
    pub fn covered(&self, ids: &[String], query: &Query) -> Result<Vec<Drawer>> {
        let Some(r) = self.read()? else { return Ok(vec![]) };
        let covered: Vec<String> = r.covered(ids, query)?.into_iter().collect();
        r.by_id(&covered)
    }

    /// Reads every vector into memory. Returns the collection's segment, and the last write that
    /// is sure to be in it.
    pub fn load(
        &self,
        cache: &Mutex<Cache>,
        fit: &(impl Fn(&mut Cache) + Sync),
    ) -> Result<(String, i64)> {
        const PART: i64 = 20_000;
        let mut index;
        let (segment, seen) = {
            let (db, lists) = self.local.chroma()?.context("the palace is gone")?;
            let parts = find(&db, &self.name, lists)?.context("the palace is gone")?;
            index = Some(Index::open(&db, &parts, &self.local.folder)?);
            drop(db);
            let r = self.read()?.context("the palace is gone")?;
            Index::refresh(&mut index, &r.db, &r.parts, &self.local.folder)?;
            (r.parts.table.clone(), applied(&r.db, &r.parts.table)?)
        };
        let index = index.context("the vector index is not open")?;
        ensure!(index.problem().is_none(), "{}", index.problem().unwrap_or_default());
        // In parts, because a long read can keep other programs from writing.
        let mut after = 0;
        loop {
            let r = self.read()?.context("the palace is gone")?;
            ensure!(r.parts.table == segment, "the palace was made again");
            let sql = "SELECT max(id) FROM (SELECT id FROM embeddings WHERE id > ?1 ORDER BY id LIMIT ?2)";
            let last: Option<i64> = r.db.query_row(sql, (after, PART), |r| r.get(0))?;
            let Some(last) = last else { break };
            // By number, and not by the index on the ids, which would be read whole each time.
            let filter = format!("e.id > {after} AND e.id <= {last}");
            let rows = r.places("embeddings e NOT INDEXED", &filter, &Params::default())?;
            let mut cache = cache.lock().unwrap();
            for (id, (wing, room)) in rows {
                cache.put(&id, &wing, &room);
            }
            fit(&mut cache);
            after = last;
        }
        index.each(|part| {
            let mut cache = cache.lock().unwrap();
            for (id, vector) in part {
                if let Some(place) = cache.find(id) {
                    cache.fill(place, vector);
                }
            }
            fit(&mut cache);
        })?;
        Ok((segment, seen))
    }

    /// The drawers that were written after `seen`. `None` when finding out takes longer than a search should wait. `known` tells whether the
    /// caller has a drawer already.
    pub fn changes(
        &self,
        segment: &str,
        seen: i64,
        limit: usize,
        patient: bool,
        known: &dyn Fn(&str) -> bool,
    ) -> Result<Option<Changes>> {
        let r = self.read()?.context("the palace is gone")?;
        let last = applied(&r.db, &r.parts.table)?;
        ensure!(r.parts.table == segment && last >= seen, "the palace was made again");
        if last == seen {
            return Ok(Some(Changes { to: seen, rows: vec![], all: true }));
        }
        // Chroma clears the queue up to its last write but one that went into the index. So if one
        // that was seen is still there, so are all that were not.
        let sql =
            "SELECT EXISTS (SELECT 1 FROM embeddings_queue WHERE topic = ?1 AND seq_id <= ?2)";
        if !r.db.query_row(sql, (r.parts.topic(), seen), |r| r.get::<_, bool>(0))? {
            if !patient {
                return Ok(None);
            }
            let sql = "SELECT embedding_id FROM embeddings WHERE segment_id = ?1 AND seq_id > ?2";
            let mut find = r.db.prepare(sql)?;
            let ids: Vec<String> =
                find.query_map((segment, seen), |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
            drop(find);
            let mut rows = Vec::with_capacity(ids.len());
            for part in ids.chunks(limit) {
                rows.extend(self.fresh_in(&r, part)?);
            }
            return Ok(Some(Changes { to: last, rows, all: true }));
        }
        let mut find = r.db.prepare(
            "SELECT seq_id, operation, id, vector, encoding FROM embeddings_queue
             WHERE topic = ?1 AND seq_id > ?2 AND seq_id <= ?3 ORDER BY seq_id LIMIT ?4",
        )?;
        let mut rows = find.query((r.parts.topic(), seen, last, limit as i64 + 1))?;
        // Whether each drawer was there after the last write so far, and its vector if it is new.
        let mut vectors: HashMap<String, (bool, Option<Vec<f32>>)> = HashMap::new();
        let (mut to, mut count) = (last, 0);
        while let Some(row) = rows.next()? {
            count += 1;
            if count > limit {
                break;
            }
            let (kind, id) = (Kind::of(row.get(1)?)?, row.get::<_, String>(2)?);
            to = row.get(0)?;
            let (there, vector) = vectors.entry(id).or_insert_with_key(|id| (known(id), None));
            match kind {
                Kind::Delete => (*there, *vector) = (false, None),
                Kind::Add if *there => {}
                Kind::Update if !*there => {}
                _ => {
                    let plain = row.get::<_, Option<String>>(4)?.is_none_or(|e| e == "FLOAT32");
                    if let Some(bytes) = row.get_ref(3)?.as_blob_or_null()?.filter(|_| plain) {
                        *vector = Some(floats(bytes));
                    }
                    *there = true;
                }
            }
        }
        let done = count <= limit;
        if !done && !patient {
            return Ok(None);
        }
        let ids: Vec<String> = vectors.keys().cloned().collect();
        let mut places = r.places_of(&ids)?;
        let fresh = vectors.into_iter().map(|(id, (_, vector))| {
            let place = places.remove(&id);
            Fresh { id, place, vector }
        });
        let to = if done { last } else { to };
        Ok(Some(Changes { to, rows: fresh.collect(), all: done }))
    }

    pub fn fresh(&self, ids: &[String]) -> Result<Vec<Fresh>> {
        self.fresh_in(&self.read_index()?.context("the palace is gone")?, ids)
    }

    fn fresh_in(&self, r: &Reader, ids: &[String]) -> Result<Vec<Fresh>> {
        let mut places = r.places_of(ids)?;
        self.with_index(r, |index| {
            let fresh = |id: &String| {
                let vector = index.vector(id)?;
                Ok(Fresh { id: id.clone(), place: places.remove(id), vector })
            };
            ids.iter().map(fresh).collect()
        })
    }

    /// Drawers that contain some of `tokens`, those with the most first.
    pub fn lexical(
        &self,
        tokens: &[String],
        vector: Option<&[f32]>,
        limit: usize,
        query: &Query,
    ) -> Result<Vec<Drawer>> {
        let reader = if vector.is_some() { self.read_index() } else { self.read() };
        let Some(r) = reader? else { return Ok(vec![]) };
        // Chroma's index finds parts of words, and only those of three letters or more.
        let long: Vec<String> = tokens
            .iter()
            .filter(|t| t.chars().count() > 2)
            .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
            .collect();
        // How many of the words a drawer holds counts most, so those with all words come first.
        // Often there are enough, and then the drawers with any of the words, which can be most
        // of a large palace, are not ranked.
        if long.len() > 1 && long.len() == tokens.len() {
            let found = r.with_words(&long.join(" AND "), tokens, limit, query)?;
            if found.iter().filter(|(n, _)| *n == tokens.len()).count() >= limit {
                return self.measured(&r, found, vector, limit);
            }
        }
        let found = match long.is_empty() {
            true => r.with_short_words(tokens, limit, query)?,
            false => r.with_words(&long.join(" OR "), tokens, limit, query)?,
        };
        self.measured(&r, found, vector, limit)
    }

    /// The drawers that hold the most words, with their distances to a vector.
    fn measured(
        &self,
        r: &Reader,
        mut found: Vec<(usize, Drawer)>,
        vector: Option<&[f32]>,
        limit: usize,
    ) -> Result<Vec<Drawer>> {
        found.sort_by_key(|(n, _)| Reverse(*n));
        found.truncate(limit);
        let mut found: Vec<Drawer> = found.into_iter().map(|(_, d)| d).collect();
        if let Some(vector) = vector.filter(|v| r.parts.dimension == Some(v.len())) {
            self.with_index(r, |index| {
                for d in &mut found {
                    d.distance = index.distance(vector, &d.id)?;
                }
                Ok(())
            })?;
        }
        Ok(found)
    }

    pub fn average(&self, ids: &[String]) -> Result<Option<Vec<f32>>> {
        let known = self.known(ids)?;
        let Some(r) = self.read_index()? else { return Ok(None) };
        self.with_index(&r, |index| {
            let (mut sum, mut n): (Vec<f32>, usize) = (vec![], 0);
            for id in ids.iter().filter(|id| known.contains(*id)) {
                let Some(vector) = index.vector(id)? else { continue };
                sum.resize(vector.len(), 0.0);
                sum.iter_mut().zip(&vector).for_each(|(s, v)| *s += v);
                n += 1;
            }
            Ok((n > 0).then(|| sum.into_iter().map(|s| s / n as f32).collect()))
        })
    }

    /// Finds which of `vectors` each drawer is closest to.
    pub fn closest(&self, query: &Query, vectors: &[Vec<f32>]) -> Result<Vec<Closest>> {
        let Some(r) = self.read_index()? else { return Ok(vec![]) };
        let mut p = Params::default();
        let (room, source) = (field("room", &mut p), field("source_file", &mut p));
        let filter = r.covers(query, Plan::Find, &mut p)?;
        let sql = format!(
            "SELECT e.embedding_id, COALESCE({room}, ''), COALESCE({source}, '')
             FROM embeddings e WHERE {filter} ORDER BY e.embedding_id"
        );
        let targets: Vec<_> = vectors.iter().map(|v| crate::memory::unit(v)).collect();
        self.with_index(&r, |index| {
            let mut find = r.db.prepare(&sql)?;
            let (mut rows, mut out) = (find.query(p.refs())?, Vec::new());
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let own = index.vector(&id)?;
                let scores = targets.iter().enumerate().filter_map(|(i, target)| {
                    let dot = crate::memory::dot(own.as_ref()?, target.as_ref()?);
                    Some((i, f64::from(dot)))
                });
                let best = scores.reduce(|a, b| if b.1 > a.1 { b } else { a });
                out.push(Closest { id, room: row.get(1)?, source: row.get(2)?, best });
            }
            Ok(out)
        })
    }

    pub fn describe(&self) -> Result<Value> {
        let size = self.local.database().metadata().map_or(0, |m| m.len());
        let mut about = json!({
            "storage": "chroma",
            "folder": self.local.folder,
            "collection": self.name,
            "dimension": self.dimension()?,
            "drawers": self.count(&Query::default())?,
            "database_bytes": size,
        });
        if let Some(r) = self.read_index()? {
            let sql = "SELECT count(*) FROM embeddings_queue WHERE topic = ?1 AND seq_id > ?2
                       AND (vector IS NOT NULL OR operation = 3)";
            let done = applied(&r.db, &r.parts.vectors)?;
            let waiting: i64 = r.db.query_row(sql, (r.parts.topic(), done), |r| r.get(0))?;
            let indexed = self.with_index(&r, |index| Ok(index.saved()))?;
            about["vector_index"] = json!({
                "vectors": indexed, "writes_waiting": waiting, "folder": r.parts.vectors,
            });
        }
        Ok(about)
    }
}

/// How many drawers there are of each kind.
pub type Groups = Vec<(Vec<Option<String>>, i64)>;

/// Counts by statement, with the last write that they include.
pub type Counts = Mutex<HashMap<String, (i64, Arc<Groups>)>>;

impl Local {
    /// Counts, unless nothing was written since the same was counted.
    fn counted(&self, r: &Reader, fields: usize, sql: &str, p: &Params) -> Result<Arc<Groups>> {
        let last = applied(&r.db, &r.parts.table)?;
        let key = format!("{sql} {:?}", p.0);
        if let Some((at, counts)) = self.counts.lock().unwrap().get(&key)
            && *at == last
        {
            return Ok(counts.clone());
        }
        let counts = Arc::new(r.count(fields, sql, p)?);
        let mut held = self.counts.lock().unwrap();
        if held.len() >= 64 {
            held.clear();
        }
        if counts.len() <= 10_000 {
            held.insert(key, (last, counts.clone()));
        }
        Ok(counts)
    }
}

impl Reader {
    /// The statement that counts the drawers under `filter` for each combination of the metadata
    /// `fields`.
    fn group(
        &self,
        fields: &[&str],
        filter: &str,
        p: &mut Params,
        named: impl Fn(String) -> String,
    ) -> String {
        let columns: Vec<String> = fields.iter().map(|f| named(field(f, p))).collect();
        let positions: Vec<String> = (1..=fields.len()).map(|i| i.to_string()).collect();
        let (columns, positions) = (columns.join(", "), positions.join(", "));
        format!(
            "SELECT {columns}, count(*) FROM embeddings e WHERE {filter}
             GROUP BY {positions} ORDER BY {positions}"
        )
    }

    /// Runs a statement that returns `n` texts and a count.
    fn count(&self, n: usize, sql: &str, p: &Params) -> Result<Groups> {
        let mut find = self.db.prepare(sql)?;
        let rows = find.query_map(p.refs(), |r| {
            let values = (0..n).map(|i| r.get(i)).collect::<rusqlite::Result<Vec<_>>>()?;
            Ok((values, r.get(n)?))
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }
}
