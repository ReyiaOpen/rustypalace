//! The messages between agents in a palace in files, in MemPalace's own database.

use anyhow::{Result, bail, ensure};
use rusqlite::types::{ToSql, Value as Sql};
use rusqlite::{Connection, OptionalExtension, Row, Transaction, TransactionBehavior, params};
use serde_json::{Map, Value, json};

use super::facts::shared;
use super::lock::FileLock;
use super::{Local, read_object, replace};
use crate::import::sqlite;
use crate::logstream::{next_clock, same_event, warn_replaced};
use crate::text::parse_instant;

pub const FILE: &str = "logstream.sqlite3";
const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY, type TEXT NOT NULL, stream TEXT NOT NULL, room TEXT NOT NULL, topic TEXT,
    from_agent TEXT NOT NULL, to_agent TEXT, correlation_id TEXT, branch TEXT, base_commit TEXT,
    status TEXT, body TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}', origin_replica TEXT, origin_seq INTEGER, hlc TEXT);
CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, sha256 TEXT NOT NULL, size_bytes INTEGER NOT NULL,
    content TEXT NOT NULL, created_by TEXT NOT NULL, created_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}', origin_replica TEXT);
CREATE TABLE IF NOT EXISTS event_artifacts (
    event_id TEXT NOT NULL, artifact_id TEXT NOT NULL, PRIMARY KEY (event_id, artifact_id));";
const INDEXES: &str = "
CREATE INDEX IF NOT EXISTS events_stream_created_idx ON events(stream, created_at);
CREATE INDEX IF NOT EXISTS events_correlation_rowid_idx ON events(correlation_id);
CREATE INDEX IF NOT EXISTS events_to_agent_rowid_idx ON events(to_agent);
CREATE INDEX IF NOT EXISTS events_topic_rowid_idx ON events(topic);
CREATE INDEX IF NOT EXISTS events_type_rowid_idx ON events(type);
CREATE INDEX IF NOT EXISTS artifacts_sha256_idx ON artifacts(sha256);
CREATE UNIQUE INDEX IF NOT EXISTS events_origin_seq_idx ON events(origin_replica, origin_seq);
CREATE INDEX IF NOT EXISTS events_hlc_idx ON events(hlc);";
/// Columns that later versions of MemPalace added.
const ADDED: [(&str, &str, &str); 5] = [
    ("events", "topic", "TEXT"),
    ("events", "origin_replica", "TEXT"),
    ("events", "origin_seq", "INTEGER"),
    ("events", "hlc", "TEXT"),
    ("artifacts", "origin_replica", "TEXT"),
];
/// The fields of an event that are text.
pub const FIELDS: [&str; 15] = [
    "id",
    "type",
    "stream",
    "room",
    "topic",
    "from_agent",
    "to_agent",
    "correlation_id",
    "branch",
    "base_commit",
    "status",
    "body",
    "created_at",
    "origin_replica",
    "hlc",
];

pub struct Log {
    db: Connection,
    replica: String,
}

/// Which events to list. The values are checked already.
#[derive(Default)]
pub struct Selection {
    pub equal: Vec<(&'static str, String)>,
    pub to_agent: Option<String>,
    pub after: Option<String>,
    pub before: Option<String>,
    pub since: Option<String>,
    pub limit: i64,
    pub newest_first: bool,
}

impl Local {
    /// The name of this palace among the machines it is synced with. Both programs use it.
    pub fn replica(&self) -> Result<String> {
        let path = self.folder.join("replica.json");
        let read = || -> Result<Option<String>> {
            if !path.exists() {
                return Ok(None);
            }
            let id = read_object(&path)?.remove("replica_id");
            let id = id.as_ref().and_then(Value::as_str).unwrap_or_default().to_owned();
            // A second name would make this palace's events look like those of two machines.
            let good = id.strip_prefix("rep_").is_some_and(|hex| !hex.is_empty());
            ensure!(good, "{} holds no name for this palace; restore the file", path.display());
            Ok(Some(id))
        };
        if let Some(id) = read()? {
            return Ok(id);
        }
        std::fs::create_dir_all(&self.folder)?;
        let _lock = FileLock::wait(&path, &self.state)?;
        if let Some(id) = read()? {
            return Ok(id);
        }
        let id = format!("rep_{}", hex::encode(rand::random::<[u8; 16]>()));
        let note = json!({"replica_id": id, "minted_at_note": "RFC 004 step 0"});
        replace(&path, format!("{}\n", serde_json::to_string_pretty(&note)?).as_bytes())?;
        Ok(id)
    }

    /// Opens the messages. `None` when there are none yet and `create` is off.
    pub fn log(&self, create: bool) -> Result<Option<Log>> {
        let path = self.folder.join(FILE);
        if !create && !sqlite::is_database(&path) {
            return Ok(None);
        }
        let replica = self.replica()?;
        let mut db = shared(&path, SCHEMA)?;
        for (table, column, kind) in ADDED {
            let sql = "SELECT EXISTS (SELECT 1 FROM pragma_table_info(?1) WHERE name = ?2)";
            if !db.query_row(sql, [table, column], |r| r.get::<_, bool>(0))? {
                db.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {column} {kind}"))?;
            }
        }
        // Events from before MemPalace could sync were all written here.
        let old = "SELECT rowid, created_at FROM events WHERE origin_replica IS NULL";
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut find = tx.prepare(old)?;
            let mut rows = find.query([])?;
            while let Some(row) = rows.next()? {
                let (number, at): (i64, String) = (row.get(0)?, row.get(1)?);
                let ms = parse_instant(&at, "created_at").map_or(0, |t| t.timestamp_millis());
                let clock = format!("{ms:013}-{:06x}-{replica}", number.min(0xff_ffff));
                let sql = "UPDATE events SET origin_replica = ?2, origin_seq = rowid, hlc = ?3
                           WHERE rowid = ?1";
                tx.execute(sql, (number, &replica, clock))?;
            }
        }
        let sql = "UPDATE artifacts SET origin_replica = ?1 WHERE origin_replica IS NULL";
        tx.execute(sql, [&replica])?;
        tx.execute_batch(INDEXES)?;
        tx.commit()?;
        Ok(Some(Log { db, replica }))
    }
}

fn event(row: &Row<'_>) -> rusqlite::Result<Value> {
    let mut out = Map::new();
    out.insert("seq".into(), row.get::<_, i64>("seq")?.into());
    for field in FIELDS {
        out.insert(field.into(), row.get::<_, Option<String>>(field)?.into());
    }
    let meta: Option<String> = row.get("metadata_json")?;
    let meta = meta.and_then(|m| serde_json::from_str(&m).ok()).unwrap_or(json!({}));
    out.insert("metadata".into(), meta);
    out.insert("origin_seq".into(), row.get::<_, Option<i64>>("origin_seq")?.into());
    let linked: String = row.get("linked")?;
    out.insert("artifact_ids".into(), serde_json::from_str(&linked).unwrap_or(json!([])));
    Ok(Value::Object(out))
}

const EVENTS: &str = "SELECT rowid AS seq, *, (SELECT json_group_array(artifact_id)
    FROM (SELECT artifact_id FROM event_artifacts WHERE event_id = events.id ORDER BY rowid))
    AS linked FROM events";

/// Writes one event, whose fields are checked already. Returns whether it is new.
fn insert(tx: &Transaction<'_>, event: &Value, seq: Option<i64>) -> Result<Option<i64>> {
    let ids: Vec<&str> =
        event["artifact_ids"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    for id in &ids {
        let sql = "SELECT EXISTS (SELECT 1 FROM artifacts WHERE id = ?1)";
        if !tx.query_row(sql, [id], |r| r.get::<_, bool>(0))? {
            bail!("artifact_ids names an unknown artifact {id:?}");
        }
    }
    let mut values: Vec<Sql> = FIELDS
        .iter()
        .map(|f| event[*f].as_str().map_or(Sql::Null, |text| Sql::Text(text.to_owned())))
        .collect();
    values.push(event["metadata"].to_string().into());
    values.push(seq.map_or(Sql::Null, Sql::Integer));
    let places: Vec<String> = (1..=values.len()).map(|i| format!("?{i}")).collect();
    let sql = format!(
        "INSERT OR IGNORE INTO events ({}, metadata_json, origin_seq) VALUES ({})",
        FIELDS.join(", "),
        places.join(", ")
    );
    if tx.execute(&sql, rusqlite::params_from_iter(values))? == 0 {
        return Ok(None);
    }
    let number = tx.last_insert_rowid();
    if seq.is_none() {
        tx.execute("UPDATE events SET origin_seq = rowid WHERE rowid = ?1", [number])?;
    }
    for id in ids {
        let sql = "INSERT OR IGNORE INTO event_artifacts (event_id, artifact_id) VALUES (?1, ?2)";
        tx.execute(sql, (event["id"].as_str(), id))?;
    }
    Ok(Some(number))
}

impl Log {
    /// Adds an event that is written here, and returns it with its number and time.
    pub fn append(&mut self, mut new: Value) -> Result<Value> {
        let tx = self.db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        new["origin_replica"] = self.replica.as_str().into();
        new["hlc"] = next_clock(&self.replica, |bound| {
            let sql = "SELECT max(hlc) FROM events WHERE hlc < ?1";
            Ok(tx.query_row(sql, [bound], |r| r.get(0))?)
        })?
        .into();
        ensure!(insert(&tx, &new, None)?.is_some(), "an event with this id exists already");
        let sql = format!("{EVENTS} WHERE id = ?1");
        let done = tx.query_row(&sql, [new["id"].as_str()], event)?;
        tx.commit()?;
        Ok(done)
    }

    /// Adds an event of another machine. Returns whether it was new.
    /// `direct` says that it comes from the machine that wrote it.
    pub fn apply(&mut self, new: &Value, direct: bool) -> Result<bool> {
        if new["origin_replica"] == self.replica.as_str() {
            return Ok(false);
        }
        let tx = self.db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let seq = new["origin_seq"].as_i64();
        if direct {
            let sql =
                format!("{EVENTS} WHERE origin_replica = ?1 AND (origin_seq = ?2 OR id = ?3)");
            let args = (new["origin_replica"].as_str(), seq, new["id"].as_str());
            let mut find = tx.prepare(&sql)?;
            let stored: Vec<Value> =
                find.query_map(args, event)?.collect::<rusqlite::Result<_>>()?;
            if stored.len() == 1 && same_event(&stored[0], new) {
                return Ok(false);
            }
            for old in stored {
                let id = old["id"].as_str().map(str::to_owned);
                warn_replaced(Some(old), new);
                tx.execute("DELETE FROM event_artifacts WHERE event_id = ?1", [&id])?;
                tx.execute("DELETE FROM events WHERE id = ?1", [&id])?;
            }
        }
        let added = insert(&tx, new, seq)?.is_some();
        tx.commit()?;
        Ok(added)
    }

    fn read(&self, end: &str, args: &[&dyn ToSql]) -> Result<Vec<Value>> {
        let mut find = self.db.prepare(&format!("{EVENTS} {end}"))?;
        Ok(find.query_map(args, event)?.collect::<rusqlite::Result<_>>()?)
    }

    pub fn list(&self, wanted: &Selection) -> Result<Vec<Value>> {
        let (mut sql, mut values) = ("WHERE TRUE".to_owned(), Vec::<Sql>::new());
        let mut add = |condition: &str, value: Sql| {
            values.push(value);
            sql += &format!(" AND {}", condition.replace("$", &format!("?{}", values.len())));
        };
        for (column, value) in &wanted.equal {
            add(&format!("{column} = $"), value.clone().into());
        }
        if let Some(agent) = &wanted.to_agent {
            add("to_agent IN ($, '*')", agent.clone().into());
        }
        for (id, op) in [(&wanted.after, ">"), (&wanted.before, "<")] {
            if let Some(id) = id {
                let find = "SELECT rowid FROM events WHERE id = ?1";
                let number: Option<i64> = self.db.query_row(find, [id], |r| r.get(0)).optional()?;
                let Some(number) = number else { bail!("event {id:?} not found") };
                add(&format!("events.rowid {op} $"), number.into());
            }
        }
        if let Some(at) = &wanted.since {
            add("created_at >= $", at.clone().into());
        }
        let order = if wanted.newest_first { "DESC" } else { "ASC" };
        sql += &format!(" ORDER BY events.rowid {order} LIMIT {}", wanted.limit);
        let args: Vec<&dyn ToSql> = values.iter().map(|v| v as &dyn ToSql).collect();
        self.read(&sql, &args)
    }

    pub fn event(&self, id: &str) -> Result<Option<Value>> {
        Ok(self.read("WHERE id = ?1", &[&id])?.into_iter().next())
    }

    /// The last event known from every replica.
    pub fn version_vector(&self) -> Result<Map<String, Value>> {
        let sql = "SELECT origin_replica, max(origin_seq) FROM events
                   WHERE origin_replica IS NOT NULL GROUP BY 1 ORDER BY 1";
        let mut find = self.db.prepare(sql)?;
        let rows = find.query_map([], |r| Ok((r.get(0)?, r.get::<_, Option<i64>>(1)?.into())))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn operations(&self, origin: &str, after: i64, limit: i64) -> Result<Vec<Value>> {
        let end = "WHERE origin_replica = ?1 AND origin_seq > ?2 ORDER BY origin_seq LIMIT ?3";
        self.read(end, &[&origin, &after, &limit])
    }

    /// Adds an artifact, whose fields are checked already. Returns whether it is new.
    pub fn put_artifact(&self, a: &Value) -> Result<bool> {
        let origin = a["origin_replica"].as_str();
        let new = self.db.execute(
            "INSERT OR IGNORE INTO artifacts (id, kind, sha256, size_bytes, content, created_by,
                 created_at, metadata_json, origin_replica)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                a["id"].as_str(),
                a["kind"].as_str(),
                a["sha256"].as_str(),
                a["size_bytes"].as_i64(),
                a["content"].as_str(),
                a["created_by"].as_str(),
                a["created_at"].as_str(),
                a["metadata"].to_string(),
                origin,
            ],
        )?;
        Ok(new == 1)
    }

    pub fn drop_artifact(&self, id: &str) -> Result<()> {
        self.db.execute("DELETE FROM artifacts WHERE id = ?1", [id])?;
        Ok(())
    }

    pub fn artifact(&self, id: &str) -> Result<Option<Value>> {
        let sql = "SELECT * FROM artifacts WHERE id = ?1";
        let found = self.db.query_row(sql, [id], |r| {
            let meta: Option<String> = r.get("metadata_json")?;
            let meta = meta.and_then(|m| serde_json::from_str::<Value>(&m).ok());
            Ok(json!({
                "id": r.get::<_, String>("id")?, "kind": r.get::<_, String>("kind")?,
                "sha256": r.get::<_, String>("sha256")?,
                "size_bytes": r.get::<_, i64>("size_bytes")?,
                "content": r.get::<_, String>("content")?,
                "created_by": r.get::<_, String>("created_by")?,
                "created_at": r.get::<_, String>("created_at")?,
                "metadata": meta.unwrap_or(json!({})),
                "origin_replica": r.get::<_, Option<String>>("origin_replica")?,
            }))
        });
        Ok(found.optional()?)
    }

    pub fn artifact_hash(&self, id: &str) -> Result<Option<String>> {
        let sql = "SELECT sha256 FROM artifacts WHERE id = ?1";
        Ok(self.db.query_row(sql, [id], |r| r.get(0)).optional()?)
    }

    pub fn has_artifact(&self, id: &str) -> Result<bool> {
        let sql = "SELECT EXISTS (SELECT 1 FROM artifacts WHERE id = ?1)";
        Ok(self.db.query_row(sql, [id], |r| r.get(0))?)
    }
}
