//! What the palace knows about each document that a miner sent with `mine-from`.
//!
//! It is kept beside the drawers and not in them. Otherwise a new version of a document would
//! rewrite drawers whose text stayed the same, and the first run over a palace all of them.
//! Nothing is lost without it: the next run compares the documents with the drawers again.

use std::collections::HashMap;

use anyhow::Result;
use serde_json::{Map, Value, json};
use tokio_postgres::{Row, Transaction};

use crate::local::blocking;
use crate::store::Store;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Document {
    pub source: String,
    /// The miner that sent it last.
    pub miner: String,
    pub wing: String,
    pub room: String,
    pub version: Option<String>,
    /// A hash of its text.
    pub digest: String,
    pub drawers: i64,
    /// What the miner wants on each drawer.
    pub fields: Map<String, Value>,
}

const COLUMNS: &str = "source, miner, wing, room, version, digest, drawers, fields";

fn place(source: &str) -> String {
    format!("documents/{source}/fields")
}

impl Document {
    /// The fields in the form that is stored. Nothing is stored when there are none.
    fn hidden(&self, store: &Store) -> Result<Option<Value>> {
        let hide = || store.hide_value(&place(&self.source), &json!(self.fields));
        (!self.fields.is_empty()).then(hide).transpose()
    }

    fn read(store: &Store, row: &Row) -> Result<Self> {
        let source: String = row.get("source");
        let fields: Option<Value> = row.get("fields");
        let fields = fields.map(|v| store.reveal_value(&place(&source), v)).transpose()?;
        Ok(Self {
            miner: row.get("miner"),
            wing: row.get("wing"),
            room: row.get("room"),
            version: row.get("version"),
            digest: row.get("digest"),
            drawers: row.get("drawers"),
            fields: fields.map(serde_json::from_value).transpose()?.unwrap_or_default(),
            source,
        })
    }
}

/// What is known of `sources`, by source.
pub async fn load(store: &Store, sources: &[String]) -> Result<HashMap<String, Document>> {
    let found: Vec<Document> = if let Some(chroma) = &store.chroma {
        blocking(|| chroma.local.documents(sources))?
    } else {
        let sql = format!(
            "SELECT {COLUMNS} FROM rustypalace.documents WHERE palace = $1 AND source = ANY($2)"
        );
        let rows = store.conn().await?.query(&sql, &[&store.palace_key, &sources]).await?;
        rows.iter().map(|r| Document::read(store, r)).collect::<Result<_>>()?
    };
    Ok(found.into_iter().map(|d| (d.source.clone(), d)).collect())
}

pub async fn save(store: &Store, documents: &[Document]) -> Result<()> {
    if documents.is_empty() {
        return Ok(());
    }
    if let Some(chroma) = &store.chroma {
        return blocking(|| chroma.local.save_documents(documents));
    }
    let sql = format!(
        "INSERT INTO rustypalace.documents (palace, {COLUMNS})
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
         ON CONFLICT (palace, source) DO UPDATE SET miner = EXCLUDED.miner,
             wing = EXCLUDED.wing, room = EXCLUDED.room, version = EXCLUDED.version,
             digest = EXCLUDED.digest, drawers = EXCLUDED.drawers, fields = EXCLUDED.fields"
    );
    let mut conn = store.conn().await?;
    let tx = conn.transaction().await?;
    let statement = tx.prepare(&sql).await?;
    for d in documents {
        let fields = d.hidden(store)?;
        let row: [&(dyn tokio_postgres::types::ToSql + Sync); 9] = [
            &store.palace_key,
            &d.source,
            &d.miner,
            &d.wing,
            &d.room,
            &d.version,
            &d.digest,
            &d.drawers,
            &fields,
        ];
        tx.execute(&statement, &row).await?;
    }
    tx.commit().await?;
    Ok(())
}

pub async fn forget(store: &Store, sources: &[String]) -> Result<()> {
    if let Some(chroma) = &store.chroma {
        return blocking(|| chroma.local.forget_documents(sources));
    }
    let sql = "DELETE FROM rustypalace.documents WHERE palace = $1 AND source = ANY($2)";
    store.conn().await?.execute(sql, &[&store.palace_key, &sources]).await?;
    Ok(())
}

/// The sources of all documents that a miner has in a wing.
pub async fn sources(store: &Store, miner: &str, wing: &str) -> Result<Vec<String>> {
    if let Some(chroma) = &store.chroma {
        return blocking(|| chroma.local.document_sources(miner, wing));
    }
    let sql = "SELECT source FROM rustypalace.documents
               WHERE palace = $1 AND wing = $2 AND miner = $3 ORDER BY source";
    let rows = store.conn().await?.query(sql, &[&store.palace_key, &wing, &miner]).await?;
    Ok(rows.iter().map(|r| r.get(0)).collect())
}

/// Encrypts what is kept of the documents of `old` again for `new`.
pub(crate) async fn reseal(old: &Store, new: &Store, tx: &Transaction<'_>) -> Result<()> {
    let sql = format!(
        "SELECT {COLUMNS} FROM rustypalace.documents
         WHERE palace = $1 AND fields IS NOT NULL"
    );
    for row in tx.query(&sql, &[&old.palace_key]).await? {
        let document = Document::read(old, &row)?;
        let fields = document.hidden(new)?;
        let sql = "UPDATE rustypalace.documents SET fields = $3
                   WHERE palace = $1 AND source = $2";
        tx.execute(sql, &[&old.palace_key, &document.source, &fields]).await?;
    }
    Ok(())
}
