//! Backups of a palace in PostgreSQL. Only the rows of this palace are copied, in the binary form
//! of `COPY`, so a backup can be brought back in another database, layout or palace.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use bytes::Bytes;
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use futures_util::{SinkExt, TryStreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_postgres::{IsolationLevel, Transaction};

use super::{Contents, Manifest};
use crate::config::{IndexKind, Layout, Precision};
use crate::local::{blocking, disk};
use crate::pg::{quote_ident, quote_literal};
use crate::store::{IndexOptions, SUMMARIES, Store};

/// The tables that all palaces share, in the order in which rows can be added. Counts of drawers
/// are left out, because triggers make them again.
const SHARED: [&str; 11] = [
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
];
/// Starts the name of a collection among the tables of a backup.
const DRAWERS: &str = "drawers:";
/// The name of this machine for syncing. Two palaces with one name would lose messages, so a
/// palace that is brought back gets a new one.
const OWN_NAME: &str = "replica";
/// How much is written between two looks at the free disk space.
const LOOK: u64 = 64 << 20;

/// The rows of one table.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Table {
    pub name: String,
    pub file: String,
    pub columns: Vec<String>,
    pub rows: i64,
    /// The size of the vectors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimension: Option<usize>,
}

/// Reads a file that `COPY` wrote, and counts its rows.
fn count_rows(path: &Path) -> Result<i64> {
    let mut input = BufReader::with_capacity(1 << 20, GzDecoder::new(File::open(path)?));
    let mut start = [0; 19];
    input.read_exact(&mut start)?;
    ensure!(start.starts_with(b"PGCOPY\n\xff\r\n\0"), "this is not what COPY writes");
    let skip = |input: &mut BufReader<_>, n: u64| -> Result<()> {
        let done = std::io::copy(&mut Read::by_ref(input).take(n), &mut std::io::sink())?;
        ensure!(done == n, "the file ends too early");
        Ok(())
    };
    let more = u32::from_be_bytes(start[15..].try_into()?);
    skip(&mut input, more.into())?;
    let mut rows = 0;
    loop {
        let mut fields = [0; 2];
        input.read_exact(&mut fields).context("the file ends too early")?;
        let fields = i16::from_be_bytes(fields);
        if fields < 0 {
            return Ok(rows);
        }
        for _ in 0..fields {
            let mut size = [0; 4];
            input.read_exact(&mut size).context("the file ends too early")?;
            if let Ok(size) = u64::try_from(i32::from_be_bytes(size)) {
                skip(&mut input, size)?;
            }
        }
        rows += 1;
    }
}

fn quoted(columns: &[String]) -> String {
    let names: Vec<String> = columns.iter().map(|c| quote_ident(c)).collect();
    names.join(", ")
}

/// The columns of a table, without those that only say whose row it is.
async fn columns(tx: &Transaction<'_>, table: &str, own: &[&str]) -> Result<Vec<String>> {
    let sql = "SELECT attname::text FROM pg_attribute WHERE attrelid = to_regclass($1)
               AND attnum > 0 AND NOT attisdropped ORDER BY attnum";
    let rows = tx.query(sql, &[&table]).await?;
    let names = rows.iter().map(|r| r.get::<_, String>(0));
    Ok(names.filter(|name| !own.contains(&name.as_str())).collect())
}

/// Copies what a query returns to a file. Returns how many bytes that made.
async fn copy_out(tx: &Transaction<'_>, query: &str, path: &Path, least: u64) -> Result<()> {
    let stream = tx.copy_out(&format!("COPY ({query}) TO STDOUT (FORMAT binary)")).await?;
    futures_util::pin_mut!(stream);
    let file = BufWriter::with_capacity(1 << 20, File::create_new(path)?);
    let (mut out, mut written) = (GzEncoder::new(file, Compression::fast()), 0);
    while let Some(bytes) = stream.try_next().await? {
        blocking(|| out.write_all(&bytes))?;
        written += bytes.len() as u64;
        if written > LOOK {
            written = 0;
            disk::check(path, 0, least, "this backup")?;
        }
    }
    out.finish()?.flush()?;
    Ok(())
}

async fn copy_in(tx: &Transaction<'_>, table: &str, columns: &str, path: &Path) -> Result<u64> {
    let sql = format!("COPY {table} ({columns}) FROM STDIN (FORMAT binary)");
    let sink = tx.copy_in::<_, Bytes>(&sql).await?;
    futures_util::pin_mut!(sink);
    let mut input = GzDecoder::new(BufReader::with_capacity(1 << 20, File::open(path)?));
    loop {
        let mut bytes = Vec::with_capacity(1 << 18);
        blocking(|| input.by_ref().take(1 << 18).read_to_end(&mut bytes))?;
        if bytes.is_empty() {
            return Ok(sink.finish().await?);
        }
        sink.send(bytes.into()).await?;
    }
}

impl Store {
    pub async fn is_encrypted(&self) -> Result<bool> {
        Ok(self.chroma.is_none() && self.setting("encryption").await?.is_some())
    }

    fn collection(&self, name: &str) -> Self {
        let mut store = self.sibling(name);
        store.holds_drawers = name == self.settings.collection;
        store
    }

    /// The collections of this palace that have a table.
    async fn collections(&self, tx: &Transaction<'_>) -> Result<Vec<String>> {
        let own = [&self.settings.collection, "mempalace_closets", "mempalace_assets", SUMMARIES];
        let mut names: BTreeSet<String> = own.iter().map(|c| (*c).to_owned()).collect();
        let sql = "SELECT collection FROM rustypalace.embedders WHERE palace = $1";
        let noted = tx.query(sql, &[&self.palace_key]).await?;
        names.extend(noted.iter().map(|r| r.get::<_, String>(0)));
        if self.settings.layout == Layout::Shared {
            let sql = "SELECT DISTINCT collection FROM rustypalace.records WHERE palace = $1";
            let noted = tx.query(sql, &[&self.palace_key]).await?;
            names.extend(noted.iter().map(|r| r.get::<_, String>(0)));
        }
        let mut out = Vec::new();
        for name in names {
            if self.collection(&name).exists_in(tx).await? {
                out.push(name);
            }
        }
        Ok(out)
    }

    /// Writes all rows of this palace to files in a new folder, as they are at one moment.
    pub async fn dump(&self, to: &Path, least: u64) -> Result<Contents> {
        let mut out = Contents::default();
        let mut conn = self.conn().await?;
        let tx = conn.transaction().await?;
        let names = self.collections(&tx).await?;
        tx.commit().await?;
        drop(conn);
        let (mut parts, mut dimensions) = (Vec::new(), HashMap::new());
        for name in names {
            let store = self.collection(&name);
            dimensions.insert(name.clone(), store.dimension().await?);
            parts.push((format!("{DRAWERS}{name}"), store.table.clone(), store.scope.clone()));
        }
        for name in SHARED {
            let mut scope = format!("palace = {}", quote_literal(&self.palace_key));
            if name == "settings" {
                scope += &format!(" AND key <> {}", quote_literal(OWN_NAME));
            }
            parts.push((name.to_owned(), format!("rustypalace.{name}"), scope));
        }
        let mut conn = self.conn().await?;
        let level = IsolationLevel::RepeatableRead;
        let tx = conn.build_transaction().isolation_level(level).read_only(true).start().await?;
        for (number, (name, table, scope)) in parts.into_iter().enumerate() {
            let collection = name.strip_prefix(DRAWERS);
            let own: &[&str] =
                if collection.is_some() { &["palace", "collection"] } else { &["palace"] };
            let columns = columns(&tx, &table, own).await?;
            let sql = format!("SELECT count(*) FROM {table} WHERE {scope}");
            let rows: i64 = tx.query_one(&sql, &[]).await?.get(0);
            let dimension = collection.and_then(|name| dimensions.get(name).copied().flatten());
            let file = format!("{number:02}-{}.copy.gz", name.replace([':', '/', '\\'], "-"));
            let order = if columns.iter().any(|c| c == "seq") { " ORDER BY seq" } else { "" };
            let query = format!("SELECT {} FROM {table} WHERE {scope}{order}", quoted(&columns));
            copy_out(&tx, &query, &to.join(&file), least)
                .await
                .with_context(|| format!("cannot copy {table}"))?;
            let copied = blocking(|| count_rows(&to.join(&file)))
                .with_context(|| format!("the copy of {table} cannot be read"))?;
            ensure!(copied == rows, "the copy of {table} has {copied} rows, and not {rows}");
            if rows > 0 {
                out.rows.insert(collection.unwrap_or(&name).to_owned(), rows);
            }
            out.tables.push(Table { name, file, columns, rows, dimension });
        }
        tx.commit().await?;
        drop(conn);
        out.indexes = self.search_indexes().await?;
        if self.bound().is_some() {
            out.problems = self.check_tallies(None).await?;
        }
        Ok(out)
    }

    /// The indexes that were built for search, in words that can build them again.
    async fn search_indexes(&self) -> Result<Vec<Value>> {
        let mut out = Vec::new();
        let vectors = self.vector_indexes().await?;
        for (name, definition, valid) in self.index_rows().await? {
            if !valid {
                continue;
            }
            let number = |key: &str| {
                let value = definition.split(&format!("{key}='")).nth(1)?;
                value.split('\'').next()?.parse::<u32>().ok()
            };
            if let Some(index) = vectors.iter().find(|i| i.name == name) {
                out.push(json!({
                    "for": "vectors", "kind": format!("{:?}", index.kind).to_lowercase(),
                    "precision": format!("{:?}", index.precision).to_lowercase(),
                    "m": number("m"), "ef_construction": number("ef_construction"),
                    "lists": index.lists,
                }));
            } else if definition.contains("gin_trgm_ops") {
                out.push(json!({"for": "words", "trigram": true}));
            } else if definition.contains("to_tsvector") {
                out.push(json!({"for": "words", "trigram": false}));
            }
        }
        Ok(out)
    }

    async fn build_index(&self, index: &Value) -> Result<()> {
        if index["for"] == "words" {
            self.create_lexical_index(index["trigram"] == true).await?;
            return Ok(());
        }
        let number = |key: &str| index[key].as_u64().and_then(|n| u32::try_from(n).ok());
        let options = IndexOptions {
            kind: match index["kind"].as_str() {
                Some("ivfflat") => IndexKind::Ivfflat,
                _ => IndexKind::Hnsw,
            },
            precision: match index["precision"].as_str() {
                Some("half") => Precision::Half,
                Some("binary") => Precision::Binary,
                _ => Precision::Full,
            },
            // pgvector does not write down its own defaults.
            m: number("m").unwrap_or(16),
            ef_construction: number("ef_construction").unwrap_or(64),
            lists: number("lists"),
        };
        self.create_vector_index(&options).await?;
        Ok(())
    }

    /// What there is in this palace, for a person to read.
    pub async fn holds(&self) -> Result<Vec<String>> {
        let mut conn = self.conn().await?;
        let tx = conn.build_transaction().read_only(true).start().await?;
        let mut out = Vec::new();
        for name in self.collections(&tx).await? {
            let store = self.collection(&name);
            let sql = format!("SELECT count(*) FROM {} WHERE {}", store.table, store.scope);
            let rows: i64 = tx.query_one(&sql, &[]).await?.get(0);
            if rows > 0 {
                out.push(format!("{name}: {rows}"));
            }
        }
        for name in ["revisions", "entities", "tunnels", "hallways", "events", "artifacts"] {
            let sql = format!("SELECT count(*) FROM rustypalace.{name} WHERE palace = $1");
            let rows: i64 = tx.query_one(&sql, &[&self.palace_key]).await?.get(0);
            if rows > 0 {
                out.push(format!("{name}: {rows}"));
            }
        }
        let sql = "SELECT EXISTS (SELECT 1 FROM rustypalace.settings
                       WHERE palace = $1 AND key = 'encryption')";
        if tx.query_one(sql, &[&self.palace_key]).await?.get(0) {
            out.push("the record of its encryption".into());
        }
        Ok(out)
    }

    /// Replaces this palace with the one in a backup, in one transaction. The caller has checked
    /// the backup.
    pub async fn load(&self, manifest: &Manifest, backup: &Path) -> Result<()> {
        ensure!(
            !manifest.encrypted || manifest.palace_key == self.palace_key,
            "an encrypted palace can only be brought back under its own name. Use the --palace, \
             --namespace and --shared-namespace that it had. Its path was {}",
            manifest.palace
        );
        let mut conn = self.conn().await?;
        let mut tx = conn.transaction().await?;
        self.clear(&tx).await?;
        for table in &manifest.tables {
            let path = backup.join(&table.file);
            let done = match table.name.strip_prefix(DRAWERS) {
                Some(name) => {
                    let store = self.collection(name);
                    store.load_drawers(&mut tx, table, &path, manifest.encrypted).await
                }
                None if SHARED.contains(&table.name.as_str()) => {
                    self.load_shared(&tx, table, &path).await
                }
                None => {
                    bail!("this backup has a table that this version does not know: {}", table.name)
                }
            };
            let rows = done.with_context(|| format!("cannot bring back {}", table.name))?;
            let name = &table.name;
            ensure!(rows == table.rows, "{name} got {rows} rows, and not {}", table.rows);
        }
        tx.commit().await?;
        drop(conn);
        self.forget();
        if manifest.encrypted {
            return Ok(()); // It is searched in memory.
        }
        for index in &manifest.indexes {
            if let Err(e) = self.build_index(index).await {
                tracing::warn!("an index was not built again. Use `rustypalace pg index`: {e:#}");
            }
        }
        self.analyze().await?;
        Ok(())
    }

    /// Removes everything of this palace.
    async fn clear(&self, tx: &Transaction<'_>) -> Result<()> {
        for name in self.collections(tx).await? {
            let store = self.collection(&name);
            let sql = match self.settings.layout {
                Layout::Shared => format!("DELETE FROM {} WHERE {}", store.table, store.scope),
                _ => format!("DROP TABLE {}", store.table),
            };
            tx.batch_execute(&sql).await?;
        }
        for name in SHARED.iter().rev() {
            let sql = format!("DELETE FROM rustypalace.{name} WHERE palace = $1");
            tx.execute(&sql, &[&self.palace_key]).await?;
        }
        for name in ["counted_palaces", "drawer_counts"] {
            let sql = format!("DELETE FROM rustypalace.{name} WHERE palace = $1");
            tx.execute(&sql, &[&self.palace_key]).await?;
        }
        Ok(())
    }

    /// Fails when the backup has a column that this database lacks.
    async fn fits(&self, tx: &Transaction<'_>, table: &str, columns_: &[String]) -> Result<()> {
        let have = columns(tx, table, &[]).await?;
        if let Some(column) = columns_.iter().find(|c| !have.contains(c)) {
            bail!("there is no place for the column {column:?}");
        }
        Ok(())
    }

    async fn load_drawers(
        &self,
        tx: &mut Transaction<'_>,
        table: &Table,
        path: &Path,
        sealed: bool,
    ) -> Result<i64> {
        let columns = quoted(&table.columns);
        if self.settings.layout == Layout::Shared {
            self.fits(tx, &self.table, &table.columns).await?;
            let collection = quote_literal(&self.settings.collection);
            let own = format!("{}, {collection}", quote_literal(&self.palace_key));
            return copy_through(tx, &self.table, "palace, collection", &own, table, path).await;
        }
        let dimension = table.dimension.context("the size of its vectors is not known")?;
        self.make_table(tx, dimension, sealed).await?;
        self.fits(tx, &self.table, &table.columns).await?;
        Ok(copy_in(tx, &self.table, &columns, path).await? as i64)
    }

    async fn load_shared(&self, tx: &Transaction<'_>, table: &Table, path: &Path) -> Result<i64> {
        let target = format!("rustypalace.{}", table.name);
        self.fits(tx, &target, &table.columns).await?;
        copy_through(tx, &target, "palace", &quote_literal(&self.palace_key), table, path).await
    }

    /// Lets PostgreSQL count what is in the tables of this palace, so that it plans searches well.
    /// Returns their names.
    pub async fn analyze(&self) -> Result<Vec<String>> {
        let mut conn = self.conn().await?;
        let tx = conn.transaction().await?;
        let mut tables = BTreeSet::new();
        for name in self.collections(&tx).await? {
            tables.insert(self.collection(&name).table);
        }
        tx.commit().await?;
        tables.extend(SHARED.iter().map(|name| format!("rustypalace.{name}")));
        tables.insert("rustypalace.drawer_counts".into());
        for table in &tables {
            conn.batch_execute(&format!("ANALYZE {table}")).await?;
        }
        Ok(tables.into_iter().collect())
    }
}

/// Copies rows to a table that other palaces use too, and adds whose they are.
async fn copy_through(
    tx: &Transaction<'_>,
    target: &str,
    own: &str,
    values: &str,
    table: &Table,
    path: &Path,
) -> Result<i64> {
    const PART: &str = "pg_temp.rustypalace_part";
    let columns = quoted(&table.columns);
    tx.batch_execute(&format!(
        "DROP TABLE IF EXISTS {PART};
         CREATE TEMP TABLE rustypalace_part ON COMMIT DROP AS
             SELECT {columns} FROM {target} WITH NO DATA"
    ))
    .await?;
    copy_in(tx, PART, &columns, path).await?;
    let mut chosen = table.columns.clone();
    let numbered = chosen.iter().any(|c| c == "seq");
    if numbered {
        // Programs remember up to which number they read, so the numbers stay where they can.
        let sql = format!("SELECT EXISTS (SELECT 1 FROM {target} JOIN {PART} USING (seq))");
        if tx.query_one(&sql, &[]).await?.get(0) {
            chosen.retain(|c| c != "seq");
        }
    }
    let columns = quoted(&chosen);
    let order = if numbered { " ORDER BY seq" } else { "" };
    let sql = format!(
        "INSERT INTO {target} ({own}, {columns}) SELECT {values}, {columns} FROM {PART}{order}"
    );
    let rows = tx.execute(&sql, &[]).await?;
    if numbered && chosen.len() == table.columns.len() {
        let sql = format!(
            "SELECT setval(s, greatest(n, (SELECT max(seq) FROM {PART})))
             FROM pg_get_serial_sequence($1, 'seq') s, LATERAL (SELECT nextval(s)) AS t(n)
             WHERE EXISTS (SELECT 1 FROM {PART})"
        );
        tx.execute(&sql, &[&target]).await?;
    }
    Ok(rows as i64)
}
