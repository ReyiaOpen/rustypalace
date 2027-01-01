//! What a palace in files knows about the documents of miners, in a database of its own.

use anyhow::Result;
use rusqlite::types::Type;
use rusqlite::{Connection, Row, TransactionBehavior, params};
use serde::de::DeserializeOwned;
use serde_json::json;

use super::Local;
use super::facts::shared;
use crate::documents::Document;

pub const FILE: &str = "documents.sqlite3";

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS documents (
    source TEXT PRIMARY KEY, miner TEXT NOT NULL, wing TEXT NOT NULL, room TEXT NOT NULL,
    version TEXT, digest TEXT NOT NULL, drawers INTEGER NOT NULL, fields TEXT, names TEXT);
CREATE INDEX IF NOT EXISTS documents_wing ON documents (wing);";

/// Reads a column that holds JSON, or nothing.
fn parse<T: DeserializeOwned + Default>(row: &Row, column: usize) -> rusqlite::Result<T> {
    let text: Option<String> = row.get(column)?;
    let Some(text) = text else { return Ok(T::default()) };
    let wrong = |e| rusqlite::Error::FromSqlConversionFailure(column, Type::Text, Box::new(e));
    serde_json::from_str(&text).map_err(wrong)
}

impl Local {
    /// `None` before the first miner ran, so that reading makes no file.
    fn known_documents(&self) -> Result<Option<Connection>> {
        let path = self.folder.join(FILE);
        path.is_file().then(|| shared(&path, SCHEMA)).transpose()
    }

    pub fn documents(&self, sources: &[String]) -> Result<Vec<Document>> {
        let Some(db) = self.known_documents()? else { return Ok(vec![]) };
        let sql = "SELECT d.* FROM json_each(?1) s CROSS JOIN documents d ON d.source = s.value";
        let mut find = db.prepare(sql)?;
        let read = |r: &Row| {
            Ok(Document {
                source: r.get(0)?,
                miner: r.get(1)?,
                wing: r.get(2)?,
                room: r.get(3)?,
                version: r.get(4)?,
                digest: r.get(5)?,
                drawers: r.get(6)?,
                fields: parse(r, 7)?,
                names: parse(r, 8)?,
            })
        };
        let found = find.query_map([json!(sources).to_string()], read)?;
        Ok(found.collect::<rusqlite::Result<_>>()?)
    }

    pub fn save_documents(&self, documents: &[Document]) -> Result<()> {
        let mut db = shared(&self.folder.join(FILE), SCHEMA)?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let sql =
                "INSERT OR REPLACE INTO documents VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)";
            let mut put = tx.prepare(sql)?;
            for d in documents {
                put.execute(params![
                    d.source,
                    d.miner,
                    d.wing,
                    d.room,
                    d.version,
                    d.digest,
                    d.drawers,
                    (!d.fields.is_empty()).then(|| json!(d.fields).to_string()),
                    (!d.names.is_empty()).then(|| json!(d.names).to_string()),
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn forget_documents(&self, sources: &[String]) -> Result<()> {
        let Some(db) = self.known_documents()? else { return Ok(()) };
        let sql = "DELETE FROM documents WHERE source IN (SELECT value FROM json_each(?1))";
        db.execute(sql, [json!(sources).to_string()])?;
        Ok(())
    }

    pub fn document_sources(&self, miner: &str, wing: &str) -> Result<Vec<String>> {
        let Some(db) = self.known_documents()? else { return Ok(vec![]) };
        let sql = "SELECT source FROM documents WHERE wing = ?1 AND miner = ?2 ORDER BY source";
        let mut find = db.prepare(sql)?;
        let found = find.query_map([wing, miner], |r| r.get(0))?;
        Ok(found.collect::<rusqlite::Result<_>>()?)
    }

    /// The names kept for each document of a wing, and its room.
    pub fn document_names(&self, wing: &str) -> Result<Vec<(Vec<String>, String)>> {
        let Some(db) = self.known_documents()? else { return Ok(vec![]) };
        let sql = "SELECT names, room FROM documents WHERE wing = ?1 AND names IS NOT NULL";
        let mut find = db.prepare(sql)?;
        let found = find.query_map([wing], |r| Ok((parse(r, 0)?, r.get(1)?)))?;
        Ok(found.collect::<rusqlite::Result<_>>()?)
    }
}
