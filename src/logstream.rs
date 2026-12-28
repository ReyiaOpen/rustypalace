//! Append-only event log and artifact store that agents use to hand work to each other.

use std::sync::Arc;
use std::sync::LazyLock;
use std::time::Duration;

use anyhow::{Result, bail};
use regex::Regex;
use serde_json::{Map, Value, json};
use tokio::sync::Notify;
use tokio::time::Instant;
use tokio_postgres::Row;

use crate::filter::Params;
use crate::pg::CHANNEL;
use crate::store::Store;
use crate::text::{now_z, preview, sanitize_temporal, sha256_hex, stamped_id, temporal_start};

const MAX_BODY: usize = 256 * 1024;
const MAX_ARTIFACT: usize = 4 * 1024 * 1024;
const MAX_METADATA: usize = 64 * 1024;
const STATUSES: &[&str] =
    &["open", "claimed", "ready", "applied", "blocked", "failed", "superseded"];
const KINDS: &[&str] = &["patch", "file", "log", "json", "note"];

#[derive(Default, Clone)]
pub struct NewEvent {
    pub kind: String,
    pub stream: String,
    pub room: String,
    pub topic: Option<String>,
    pub from_agent: String,
    pub to_agent: Option<String>,
    pub correlation_id: Option<String>,
    pub branch: Option<String>,
    pub base_commit: Option<String>,
    pub status: Option<String>,
    pub body: String,
    pub metadata: Map<String, Value>,
    pub artifact_ids: Vec<String>,
}

#[derive(Default, Clone)]
pub struct EventFilter {
    pub stream: Option<String>,
    pub room: Option<String>,
    pub topic: Option<String>,
    pub kind: Option<String>,
    pub to_agent: Option<String>,
    pub writer: Option<String>,
    pub correlation_id: Option<String>,
    pub status: Option<String>,
    pub since_event_id: Option<String>,
    pub before_event_id: Option<String>,
    pub since_created_at: Option<String>,
    pub limit: i64,
    pub newest_first: bool,
}

fn routing(value: &str, field: &str) -> Result<String> {
    let value = value.trim();
    if value.is_empty() {
        bail!("{field} must be a non-empty string");
    }
    if value.chars().count() > 256 {
        bail!("{field} exceeds maximum length of 256 characters");
    }
    if value.chars().any(char::is_control) {
        bail!("{field} contains control characters");
    }
    Ok(value.to_owned())
}

fn optional(value: &Option<String>, field: &str) -> Result<Option<String>> {
    match value.as_deref() {
        None | Some("") => Ok(None),
        Some(v) => routing(v, field).map(Some),
    }
}

fn payload(value: &str, max: usize, field: &str) -> Result<()> {
    if value.contains('\0') {
        bail!("{field} contains null bytes");
    }
    if value.len() > max {
        bail!("{field} is {} bytes; maximum is {max} bytes", value.len());
    }
    Ok(())
}

fn metadata(value: &Map<String, Value>) -> Result<Value> {
    let value = Value::Object(value.clone());
    let encoded = value.to_string();
    if encoded.len() > MAX_METADATA {
        bail!("metadata exceeds maximum size of {MAX_METADATA} bytes");
    }
    if encoded.contains("\\u0000") {
        bail!("metadata contains null bytes");
    }
    Ok(value)
}

fn event(row: &Row) -> Value {
    let text = |name: &str| row.get::<_, Option<String>>(name);
    json!({
        "seq": row.get::<_, i64>("seq"), "id": text("id"), "type": text("type"),
        "stream": text("stream"), "room": text("room"), "topic": text("topic"),
        "from_agent": text("from_agent"), "to_agent": text("to_agent"),
        "correlation_id": text("correlation_id"), "branch": text("branch"),
        "base_commit": text("base_commit"), "status": text("status"), "body": text("body"),
        "created_at": text("created_at"), "metadata": row.get::<_, Value>("metadata"),
        "artifact_ids": row.get::<_, Vec<String>>("artifact_ids"),
    })
}

pub struct Logstream<'a> {
    store: &'a Store,
    notify: Arc<Notify>,
}

impl<'a> Logstream<'a> {
    pub fn new(store: &'a Store, notify: Arc<Notify>) -> Self {
        Self { store, notify }
    }

    pub async fn append(&self, e: NewEvent) -> Result<Value> {
        static KIND: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"^[a-z0-9][a-z0-9_.\-]{0,63}$").unwrap());
        let kind = e.kind.trim();
        if !KIND.is_match(kind) {
            bail!("type {kind:?} must be lower-case letters, digits, '.', '_' or '-' (64 at most)");
        }
        let status = optional(&e.status, "status")?;
        if let Some(s) = status.as_deref().filter(|s| !STATUSES.contains(s)) {
            bail!("status {s:?} is not one of: {}", STATUSES.join(", "));
        }
        payload(&e.body, MAX_BODY, "body")?;
        let meta = metadata(&e.metadata)?;
        let mut artifacts: Vec<String> = Vec::new();
        for id in &e.artifact_ids {
            if !artifacts.contains(id) {
                artifacts.push(id.clone());
            }
        }
        let palace = &self.store.palace_key;
        let mut conn = self.store.conn().await?;
        let tx = conn.transaction().await?;
        // Appends commit in `seq` order. Without this lock a reader could see event 8, move its
        // cursor past it, and then miss event 7 when that commits.
        let sql =
            "SELECT pg_advisory_xact_lock(hashtextextended('rustypalace-log:' || $1::text, 0))";
        tx.execute(sql, &[palace]).await?;
        let sql = "SELECT a FROM unnest($2::text[]) a WHERE NOT EXISTS
                   (SELECT 1 FROM rustypalace.artifacts WHERE palace = $1 AND id = a) LIMIT 1";
        if let Some(row) = tx.query_opt(sql, &[palace, &artifacts]).await? {
            bail!("artifact_ids names an unknown artifact {:?}", row.get::<_, String>(0));
        }
        let row = tx
            .query_one(
                "INSERT INTO rustypalace.events (palace, id, type, stream, room, topic, from_agent,
                     to_agent, correlation_id, branch, base_commit, status, body, metadata,
                     artifact_ids, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)
                 RETURNING *",
                &[
                    palace,
                    &stamped_id("evt"),
                    &kind,
                    &routing(&e.stream, "stream")?,
                    &routing(&e.room, "room")?,
                    &optional(&e.topic, "topic")?,
                    &routing(&e.from_agent, "from_agent")?,
                    &optional(&e.to_agent, "to_agent")?,
                    &optional(&e.correlation_id, "correlation_id")?,
                    &optional(&e.branch, "branch")?,
                    &optional(&e.base_commit, "base_commit")?,
                    &status,
                    &e.body,
                    &meta,
                    &artifacts,
                    &now_z(),
                ],
            )
            .await?;
        // PostgreSQL delivers this when the transaction commits.
        tx.execute("SELECT pg_notify($1, '')", &[&CHANNEL]).await?;
        tx.commit().await?;
        Ok(event(&row))
    }

    pub async fn list(&self, f: &EventFilter) -> Result<Vec<Value>> {
        let mut p = Params::default();
        let palace = p.push(self.store.palace_key.clone());
        let mut sql = format!("SELECT * FROM rustypalace.events WHERE palace = {palace}");
        for (column, value) in [
            ("stream", &f.stream),
            ("room", &f.room),
            ("topic", &f.topic),
            ("type", &f.kind),
            ("from_agent", &f.writer),
            ("correlation_id", &f.correlation_id),
            ("status", &f.status),
        ] {
            if let Some(v) = optional(value, column)? {
                sql += &format!(" AND {column} = {}", p.push(v));
            }
        }
        if let Some(agent) = optional(&f.to_agent, "to_agent")? {
            sql += &format!(" AND to_agent IN ({}, '*')", p.push(agent));
        }
        let conn = self.store.conn().await?;
        for (id, op) in [(&f.since_event_id, ">"), (&f.before_event_id, "<")] {
            if let Some(id) = optional(id, "event id")? {
                let find = "SELECT seq FROM rustypalace.events WHERE palace = $1 AND id = $2";
                let Some(row) = conn.query_opt(find, &[&self.store.palace_key, &id]).await? else {
                    bail!("event {id:?} not found");
                };
                sql += &format!(" AND seq {op} {}", p.push(row.get::<_, i64>(0)));
            }
        }
        if let Some(at) = sanitize_temporal(f.since_created_at.as_deref(), "since_created_at")? {
            sql += &format!(" AND created_at >= {}", p.push(temporal_start(&at)));
        }
        let order = if f.newest_first { "DESC" } else { "ASC" };
        sql += &format!(" ORDER BY seq {order} LIMIT {}", p.push(f.limit.clamp(1, 500)));
        Ok(conn.query(&sql, &p.refs()).await?.iter().map(event).collect())
    }

    /// Waits for a matching event. Wakes on PostgreSQL notifications, and also checks every two
    /// seconds in case the listener's connection is down.
    pub async fn wait(&self, f: &EventFilter, timeout: Duration) -> Result<Value> {
        let deadline = Instant::now() + timeout.min(Duration::from_secs(300));
        loop {
            // Registered before the query, so an event committed in between still wakes it.
            let woken = self.notify.notified();
            tokio::pin!(woken);
            woken.as_mut().enable();
            let events = self.list(f).await?;
            if !events.is_empty() {
                return Ok(json!({"timed_out": false, "count": events.len(), "events": events}));
            }
            if Instant::now() >= deadline {
                return Ok(json!({"timed_out": true, "count": 0, "events": []}));
            }
            let next = deadline.min(Instant::now() + Duration::from_secs(2));
            let _ = tokio::time::timeout_at(next, woken).await;
        }
    }

    pub async fn ack(
        &self,
        id: &str,
        from: &str,
        status: Option<String>,
        body: String,
        topic: Option<String>,
    ) -> Result<Value> {
        let sql = "SELECT * FROM rustypalace.events WHERE palace = $1 AND id = $2";
        let row = self.store.conn().await?.query_opt(sql, &[&self.store.palace_key, &id]).await?;
        let Some(target) = row else { bail!("event {id:?} not found") };
        let correlation: Option<String> = target.get("correlation_id");
        self.append(NewEvent {
            kind: "event.ack".into(),
            stream: target.get("stream"),
            room: target.get("room"),
            topic: topic.or(target.get("topic")),
            from_agent: from.into(),
            to_agent: target.get("from_agent"),
            correlation_id: Some(correlation.unwrap_or_else(|| id.to_owned())),
            status,
            body,
            metadata: Map::from_iter([("ack_of".to_owned(), id.into())]),
            ..NewEvent::default()
        })
        .await
    }

    pub async fn put_artifact(
        &self,
        kind: &str,
        content: &str,
        by: &str,
        meta: &Map<String, Value>,
    ) -> Result<Value> {
        if !KINDS.contains(&kind) {
            bail!("kind {kind:?} is not one of: {}", KINDS.join(", "));
        }
        if content.is_empty() {
            bail!("content must be a non-empty string");
        }
        payload(content, MAX_ARTIFACT, "content")?;
        let (id, digest) = (stamped_id("art"), sha256_hex(content.as_bytes()));
        let (by, at, size) = (routing(by, "created_by")?, now_z(), content.len() as i64);
        self.store
            .conn()
            .await?
            .execute(
                "INSERT INTO rustypalace.artifacts VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)",
                &[
                    &self.store.palace_key,
                    &id,
                    &kind,
                    &digest,
                    &size,
                    &content,
                    &by,
                    &at,
                    &metadata(meta)?,
                ],
            )
            .await?;
        let mut out = json!({
            "id": id, "kind": kind, "sha256": digest, "size_bytes": size, "created_by": by,
            "created_at": at,
        });
        let mut warnings = Vec::new();
        if kind == "patch" && !content.ends_with('\n') {
            warnings.push("the patch has no final newline, so git apply will call it corrupt");
        }
        if kind == "patch" && content.contains('\r') {
            warnings.push("the patch has CRLF line endings, which git apply often rejects");
        }
        if !warnings.is_empty() {
            out["warnings"] = json!(warnings);
        }
        Ok(out)
    }

    pub async fn get_artifact(&self, id: &str) -> Result<Option<Value>> {
        let sql = "SELECT * FROM rustypalace.artifacts WHERE palace = $1 AND id = $2";
        let row = self.store.conn().await?.query_opt(sql, &[&self.store.palace_key, &id]).await?;
        Ok(row.map(|r| {
            json!({
                "id": id, "kind": r.get::<_, String>("kind"),
                "sha256": r.get::<_, String>("sha256"),
                "size_bytes": r.get::<_, i64>("size_bytes"),
                "content": r.get::<_, String>("content"),
                "created_by": r.get::<_, String>("created_by"),
                "created_at": r.get::<_, String>("created_at"),
                "metadata": r.get::<_, Value>("metadata"),
            })
        }))
    }
}

/// Shortens an event's body for scanning long lists.
pub fn shorten(event: &mut Value) {
    let body = event["body"].as_str().unwrap_or("").to_owned();
    let length = body.chars().count();
    if length > 200 {
        event["body"] = preview(&body, 200).into();
        event["body_truncated"] = true.into();
        event["body_length"] = length.into();
    }
}
