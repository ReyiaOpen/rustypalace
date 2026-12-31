//! The knowledge graph of a palace in files, in MemPalace's own database.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use rusqlite::types::ToSql;
use rusqlite::{Connection, OptionalExtension, Row, Transaction, TransactionBehavior, params};
use serde_json::{Value, json};

use super::Local;
use crate::import::sqlite;
use crate::kg::{Fact, Provenance, check_order};
use crate::text::{entity_id, now_iso, temporal_start, triple_id};

pub const FILE: &str = "knowledge_graph.sqlite3";

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, type TEXT DEFAULT 'unknown',
    properties TEXT DEFAULT '{}', created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS triples (
    id TEXT PRIMARY KEY, subject TEXT NOT NULL, predicate TEXT NOT NULL, object TEXT NOT NULL,
    valid_from TEXT, valid_to TEXT, confidence REAL DEFAULT 1.0, source_closet TEXT,
    source_file TEXT, source_drawer_id TEXT, adapter_name TEXT,
    extracted_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (subject) REFERENCES entities(id), FOREIGN KEY (object) REFERENCES entities(id));
CREATE INDEX IF NOT EXISTS idx_triples_subject ON triples(subject);
CREATE INDEX IF NOT EXISTS idx_triples_object ON triples(object);
CREATE INDEX IF NOT EXISTS idx_triples_predicate ON triples(predicate);
CREATE INDEX IF NOT EXISTS idx_triples_valid ON triples(valid_from, valid_to);";

/// SQL that turns date-only values into the instant they start or end at.
const START: &str = "(CASE WHEN length(t.valid_from) = 10 THEN t.valid_from || 'T00:00:00Z'
                      ELSE t.valid_from END)";
const END: &str = "(CASE WHEN length(t.valid_to) = 10 THEN t.valid_to || 'T23:59:59Z'
                    ELSE t.valid_to END)";
const FACTS: &str = "SELECT t.*, s.name AS subject_name, o.name AS object_name
    FROM triples t JOIN entities s ON s.id = t.subject JOIN entities o ON o.id = t.object";

/// A database of MemPalace that several programs use at once.
pub fn shared(path: &std::path::Path, schema: &str) -> Result<Connection> {
    let open = || -> Result<Connection> {
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        let db = Connection::open(path)?;
        db.busy_timeout(Duration::from_secs(60))?;
        db.execute_batch("PRAGMA foreign_keys = OFF; PRAGMA journal_mode = WAL;")?;
        db.execute_batch(schema)?;
        Ok(db)
    };
    open().with_context(|| format!("cannot open {}", path.display()))
}

/// The facts of a palace.
pub struct Facts {
    db: Connection,
}

/// Whether a file holds facts or names. One that cannot be read counts, so that it is not ignored.
fn holds(path: &Path) -> bool {
    let sql = "SELECT EXISTS (SELECT 1 FROM triples) OR EXISTS (SELECT 1 FROM entities)";
    sqlite::is_database(path)
        && sqlite::open(path)
            .and_then(|db| Ok(db.query_row(sql, [], |r| r.get(0))?))
            .unwrap_or(true)
}

impl Local {
    /// The file with the facts of this palace.
    pub fn facts_file(&self) -> PathBuf {
        let own = self.folder.join(FILE);
        // Older versions of MemPalace kept the facts of the usual palace beside its folder.
        let older = self.state.join(FILE);
        let usual = self.folder == self.state.join("palace");
        if usual && holds(&older) && !holds(&own) { older } else { own }
    }

    /// Opens the facts. `None` when there are none yet and `create` is off.
    pub fn facts(&self, create: bool) -> Result<Option<Facts>> {
        let path = self.facts_file();
        if !create && !sqlite::is_database(&path) {
            return Ok(None);
        }
        let db = shared(&path, SCHEMA)?;
        for column in ["source_drawer_id", "adapter_name"] {
            let sql = "SELECT EXISTS (SELECT 1 FROM pragma_table_info('triples') WHERE name = ?1)";
            if !db.query_row(sql, [column], |r| r.get::<_, bool>(0))? {
                db.execute_batch(&format!("ALTER TABLE triples ADD COLUMN {column} TEXT"))?;
            }
        }
        Ok(Some(Facts { db }))
    }

    pub fn writable_facts(&self) -> Result<Facts> {
        self.facts(true)?.context("the facts were not opened")
    }
}

/// The id of a name: its own, or the one that an older version of MemPalace gave to it.
fn resolve(db: &Connection, name: &str) -> Result<String> {
    let own = entity_id(name);
    let find = |id: &str| -> Result<Option<String>> {
        let sql = "SELECT name FROM entities WHERE id = ?1";
        Ok(db.query_row(sql, [id], |r| r.get(0)).optional()?)
    };
    let older = name.to_lowercase().replace(' ', "_").replace('\'', "");
    if older != own
        && find(&own)?.is_none()
        && find(&older)?.is_some_and(|stored| entity_id(&stored) != older)
    {
        return Ok(older);
    }
    Ok(own)
}

fn entity(db: &Connection, name: &str) -> Result<String> {
    let id = resolve(db, name)?;
    db.execute("INSERT OR IGNORE INTO entities (id, name) VALUES (?1, ?2)", (&id, name))?;
    Ok(id)
}

struct New<'a> {
    subject: &'a str,
    predicate: &'a str,
    object: &'a str,
    from: Option<&'a str>,
    to: Option<&'a str>,
    confidence: f64,
    adapter: Option<String>,
}

fn insert(db: &Connection, new: &New<'_>, source: &Provenance) -> Result<String> {
    let id = triple_id(new.subject, new.predicate, new.object, new.from, &now_iso());
    db.execute(
        "INSERT INTO triples (id, subject, predicate, object, valid_from, valid_to, confidence,
             source_closet, source_file, source_drawer_id, adapter_name)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        params![
            id,
            new.subject,
            new.predicate,
            new.object,
            new.from,
            new.to,
            new.confidence,
            source.closet,
            source.file,
            source.drawer,
            new.adapter,
        ],
    )?;
    Ok(id)
}

/// Ends the open facts that say this. Returns how many there were.
fn close(db: &Connection, ends: (&str, &str, &str), ended: &str) -> Result<u64> {
    let sql = "UPDATE triples SET valid_to = ?4 WHERE subject = ?1 AND predicate = ?2
               AND object = ?3 AND valid_to IS NULL RETURNING valid_from";
    let mut find = db.prepare(sql)?;
    let rows = find.query_map((ends.0, ends.1, ends.2, ended), |r| r.get(0))?;
    let starts: Vec<Option<String>> = rows.collect::<rusqlite::Result<_>>()?;
    for start in &starts {
        check_order(start.as_deref(), Some(ended))?; // An error rolls the update back.
    }
    Ok(starts.len() as u64)
}

fn fact(row: &Row<'_>) -> rusqlite::Result<Value> {
    let to: Option<String> = row.get("valid_to")?;
    Ok(json!({
        "subject": row.get::<_, String>("subject_name")?,
        "predicate": row.get::<_, String>("predicate")?,
        "object": row.get::<_, String>("object_name")?,
        "valid_from": row.get::<_, Option<String>>("valid_from")?,
        "current": to.is_none(),
        "valid_to": to,
        "confidence": row.get::<_, Option<f64>>("confidence")?.unwrap_or(1.0),
        "source_closet": row.get::<_, Option<String>>("source_closet")?,
        "source_file": row.get::<_, Option<String>>("source_file")?,
    }))
}

impl Facts {
    fn change<T>(&mut self, work: impl FnOnce(&Transaction<'_>) -> Result<T>) -> Result<T> {
        let tx = self.db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let done = work(&tx)?;
        tx.commit()?;
        Ok(done)
    }

    /// Adds a fact. Adding one that is already open fills in its missing details instead.
    pub fn add(
        &mut self,
        subject: &str,
        predicate: &str,
        object: &str,
        from: Option<&str>,
        to: Option<&str>,
        source: &Provenance,
    ) -> Result<String> {
        self.change(|tx| {
            let (sub, obj) = (entity(tx, subject)?, entity(tx, object)?);
            let same = "subject = ?1 AND predicate = ?2 AND object = ?3";
            let args: [&dyn ToSql; 8] =
                [&sub, &predicate, &obj, &from, &source.closet, &source.file, &source.drawer, &to];
            let sql = match to {
                None => format!(
                    "UPDATE triples SET valid_from = COALESCE(valid_from, ?4),
                         source_closet = COALESCE(source_closet, ?5),
                         source_file = COALESCE(source_file, ?6),
                         source_drawer_id = COALESCE(source_drawer_id, ?7),
                         confidence = max(COALESCE(confidence, 0), 1.0)
                     WHERE {same} AND valid_to IS ?8 RETURNING id"
                ),
                Some(_) => format!(
                    "SELECT id FROM triples WHERE {same} AND valid_from IS ?4
                     AND source_closet IS ?5 AND source_file IS ?6 AND source_drawer_id IS ?7
                     AND valid_to IS ?8 AND adapter_name IS NULL AND confidence IS 1.0"
                ),
            };
            let mut find = tx.prepare(&sql)?;
            let ids = find.query_map(&args[..], |r| r.get(0))?;
            if let Some(id) = ids.collect::<rusqlite::Result<Vec<String>>>()?.into_iter().next() {
                return Ok(id);
            }
            let (subject, object) = (sub.as_str(), obj.as_str());
            let new = New { subject, predicate, object, from, to, confidence: 1.0, adapter: None };
            insert(tx, &new, source)
        })
    }

    /// Ends an open fact. Returns how many facts matched.
    pub fn invalidate(&mut self, s: &str, p: &str, o: &str, ended: &str) -> Result<u64> {
        self.change(|tx| close(tx, (&resolve(tx, s)?, p, &resolve(tx, o)?), ended))
    }

    /// Ends one fact and starts its replacement at the same instant.
    pub fn supersede(
        &mut self,
        subject: &str,
        predicate: &str,
        old: &str,
        new: &str,
        at: &str,
    ) -> Result<String> {
        self.change(|tx| {
            let (sub, new, old) = (entity(tx, subject)?, entity(tx, new)?, resolve(tx, old)?);
            if old == new {
                bail!("the old and new values are the same");
            }
            close(tx, (&sub, predicate, &old), at)?;
            let sql = "SELECT id FROM triples WHERE subject = ?1 AND predicate = ?2
                       AND object = ?3 AND valid_to IS NULL";
            if let Some(id) = tx.query_row(sql, (&sub, predicate, &new), |r| r.get(0)).optional()? {
                return Ok(id);
            }
            let new = New {
                subject: &sub,
                predicate,
                object: &new,
                from: Some(at),
                to: None,
                confidence: 1.0,
                adapter: None,
            };
            insert(tx, &new, &Provenance::default())
        })
    }

    /// Ends the current fact `id`, and starts the same fact in other words.
    pub fn rewrite(
        &mut self,
        id: &str,
        predicate: &str,
        object: &str,
        at: &str,
    ) -> Result<Option<String>> {
        self.change(|tx| {
            let sql = "UPDATE triples SET valid_to = ?2 WHERE id = ?1 AND valid_to IS NULL
                       RETURNING subject, valid_from, COALESCE(confidence, 1.0), source_closet,
                           source_file, source_drawer_id, adapter_name";
            type Old = (
                String,
                Option<String>,
                f64,
                Option<String>,
                Option<String>,
                Option<String>,
                Option<String>,
            );
            let mut find = tx.prepare(sql)?;
            let rows = find.query_map((id, at), |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?))
            })?;
            let old = rows.collect::<rusqlite::Result<Vec<Old>>>()?.into_iter().next();
            let Some((subject, from, confidence, closet, file, drawer, adapter)) = old else {
                return Ok(None);
            };
            check_order(from.as_deref(), Some(at))?; // An error rolls the update back.
            let object = entity(tx, object)?;
            // Another current fact may already say this, from the same source.
            let sql = format!(
                "SELECT id FROM triples t WHERE subject = ?1 AND predicate = ?2 AND object = ?3
                 AND valid_to IS NULL AND (valid_from IS NULL OR {START} <= ?4)
                 AND confidence IS ?5 AND source_closet IS ?6 AND source_file IS ?7
                 AND source_drawer_id IS ?8 AND adapter_name IS ?9"
            );
            let args =
                params![subject, predicate, object, at, confidence, closet, file, drawer, adapter];
            if let Some(id) = tx.query_row(&sql, args, |r| r.get(0)).optional()? {
                return Ok(Some(id));
            }
            let new = New {
                subject: &subject,
                predicate,
                object: &object,
                from: Some(at),
                to: None,
                confidence,
                adapter,
            };
            Ok(Some(insert(tx, &new, &Provenance { closet, file, drawer })?))
        })
    }

    pub fn id(&self, name: &str) -> Result<String> {
        resolve(&self.db, name)
    }

    pub fn is_known(&self, id: &str) -> Result<bool> {
        let sql = "SELECT EXISTS (SELECT 1 FROM entities WHERE id = ?1)";
        Ok(self.db.query_row(sql, [id], |r| r.get(0))?)
    }

    fn read(&self, sql: &str, args: &[&dyn ToSql]) -> Result<Vec<Value>> {
        let mut find = self.db.prepare(sql)?;
        Ok(find.query_map(args, fact)?.collect::<rusqlite::Result<_>>()?)
    }

    pub fn facts_of(&self, id: &str, as_of: Option<&str>, direction: &str) -> Result<Vec<Value>> {
        let as_of = as_of.map(temporal_start);
        let mut out = Vec::new();
        for (name, column) in [("outgoing", "subject"), ("incoming", "object")] {
            if direction != "both" && direction != name {
                continue;
            }
            let sql = format!(
                "{FACTS} WHERE t.{column} = ?1 AND (?2 IS NULL OR
                     ((t.valid_from IS NULL OR {START} <= ?2) AND (t.valid_to IS NULL OR {END} > ?2)))
                 ORDER BY t.valid_from NULLS FIRST, t.id"
            );
            for mut fact in self.read(&sql, &[&id, &as_of])? {
                fact["direction"] = name.into();
                out.push(fact);
            }
        }
        Ok(out)
    }

    /// Entities whose name contains `name` as whole words.
    pub fn candidates(&self, name: &str) -> Result<Vec<(String, String)>> {
        let sql = "SELECT id, name FROM entities WHERE id <> ?1
                   AND instr('_' || id || '_', '_' || ?1 || '_') > 0 ORDER BY length(id), id LIMIT 5";
        let mut find = self.db.prepare(sql)?;
        let found = find.query_map([entity_id(name)], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(found.collect::<rusqlite::Result<_>>()?)
    }

    pub fn timeline(
        &self,
        name: Option<&str>,
        limit: i64,
        offset: i64,
    ) -> Result<(Vec<Value>, i64)> {
        let id = name.map(|n| self.id(n)).transpose()?;
        let filter = "(?1 IS NULL OR t.subject = ?1 OR t.object = ?1)";
        let sql = format!(
            "{FACTS} WHERE {filter} ORDER BY {START} NULLS LAST, t.extracted_at, t.id
             LIMIT ?2 OFFSET ?3"
        );
        let facts = self.read(&sql, &[&id, &limit, &offset])?;
        let sql = format!("SELECT count(*) FROM triples t WHERE {filter}");
        Ok((facts, self.db.query_row(&sql, [&id], |r| r.get(0))?))
    }

    /// Current facts whose predicate is not one of `vocabulary`.
    pub fn outside(&self, vocabulary: &[String]) -> Result<Vec<Fact>> {
        let sql = format!(
            "{FACTS} WHERE t.valid_to IS NULL
             AND t.predicate NOT IN (SELECT value FROM json_each(?1))
             ORDER BY t.valid_from NULLS FIRST, t.predicate, t.id"
        );
        let mut find = self.db.prepare(&sql)?;
        let found = find.query_map([serde_json::to_string(vocabulary)?], |r| {
            Ok(Fact {
                id: r.get("id")?,
                subject: r.get("subject_name")?,
                predicate: r.get("predicate")?,
                object: r.get("object_name")?,
            })
        })?;
        Ok(found.collect::<rusqlite::Result<_>>()?)
    }

    /// How many current facts use each predicate.
    pub fn predicates(&self) -> Result<Vec<(String, i64)>> {
        let sql = "SELECT predicate, count(*) FROM triples WHERE valid_to IS NULL
                   GROUP BY 1 ORDER BY 1";
        let mut find = self.db.prepare(sql)?;
        let rows = find.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// The numbers of names, facts and current facts, and the predicates in use.
    pub fn stats(&self) -> Result<(i64, i64, i64, Vec<String>)> {
        let sql = "SELECT (SELECT count(*) FROM entities), count(*),
                       count(*) FILTER (WHERE valid_to IS NULL) FROM triples";
        let (names, all, current) =
            self.db.query_row(sql, [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
        let mut find = self.db.prepare("SELECT DISTINCT predicate FROM triples ORDER BY 1")?;
        let kinds = find.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
        Ok((names, all, current, kinds))
    }
}
