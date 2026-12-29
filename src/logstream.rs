//! Append-only event log and artifact store that agents use to hand work to each other.

use std::sync::Arc;
use std::sync::LazyLock;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use serde_json::{Map, Value, json};
use tokio::sync::Notify;
use tokio::time::Instant;
use tokio_postgres::{Row, Transaction};

use crate::filter::Params;
use crate::pg::CHANNEL;
use crate::store::Store;
use crate::text::{now_z, preview, sanitize_temporal, sha256_hex, stamped_id, temporal_start};

const MAX_BODY: usize = 256 * 1024;
const MAX_ARTIFACT: usize = 4 * 1024 * 1024;
const MAX_METADATA: usize = 64 * 1024;
const STATUSES: &[&str] =
    &["open", "claimed", "ready", "applied", "blocked", "failed", "superseded"];
/// The largest whole number that every JSON reader keeps exact.
pub const MAX_SEQ: i64 = (1 << 53) - 1;
/// How far another machine's clock may run ahead before its time is ignored.
const MAX_DRIFT_MS: i64 = 60_000;
const LOCK_LOG: &str =
    "SELECT pg_advisory_xact_lock(hashtextextended('rustypalace-log:' || $1::text, 0))";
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

fn event_type(value: &str) -> Result<String> {
    static KIND: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^[a-z0-9][a-z0-9_.\-]{0,63}$").unwrap());
    let kind = value.trim();
    if !KIND.is_match(kind) {
        bail!("type {kind:?} must be lower-case letters, digits, '.', '_' or '-' (64 at most)");
    }
    Ok(kind.to_owned())
}

fn status(value: &Option<String>) -> Result<Option<String>> {
    let status = optional(value, "status")?;
    if let Some(s) = status.as_deref().filter(|s| !STATUSES.contains(s)) {
        bail!("status {s:?} is not one of: {}", STATUSES.join(", "));
    }
    Ok(status)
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

fn event(store: &Store, row: &Row) -> Result<Value> {
    let text = |name: &str| row.get::<_, Option<String>>(name);
    Ok(json!({
        "seq": row.get::<_, i64>("seq"), "id": text("id"), "type": text("type"),
        "stream": text("stream"), "room": text("room"), "topic": text("topic"),
        "from_agent": text("from_agent"), "to_agent": text("to_agent"),
        "correlation_id": text("correlation_id"), "branch": text("branch"),
        "base_commit": text("base_commit"), "status": text("status"), "body": store.reveal(row.get("body"))?,
        "created_at": text("created_at"), "metadata": store.reveal_value(row.get("metadata"))?,
        "artifact_ids": row.get::<_, Vec<String>>("artifact_ids"),
        "origin_replica": text("origin_replica"), "origin_seq": row.get::<_, Option<i64>>("origin_seq"),
        "hlc": text("hlc"),
    }))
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
        let kind = event_type(&e.kind)?;
        let status = status(&e.status)?;
        payload(&e.body, MAX_BODY, "body")?;
        let meta = self.store.hide_value(&metadata(&e.metadata)?)?;
        let hidden = self.store.hide(&e.body)?;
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
        tx.execute(LOCK_LOG, &[palace]).await?;
        let replica = self.replica_in(&tx).await?;
        let clock = self.tick(&tx, &replica).await?;
        let sql = "SELECT a FROM unnest($2::text[]) a WHERE NOT EXISTS
                   (SELECT 1 FROM rustypalace.artifacts WHERE palace = $1 AND id = a) LIMIT 1";
        if let Some(row) = tx.query_opt(sql, &[palace, &artifacts]).await? {
            bail!("artifact_ids names an unknown artifact {:?}", row.get::<_, String>(0));
        }
        let row = tx
            .query_one(
                "INSERT INTO rustypalace.events (palace, id, type, stream, room, topic, from_agent,
                     to_agent, correlation_id, branch, base_commit, status, body, metadata,
                     artifact_ids, created_at, origin_replica, hlc, seq, origin_seq)
                 SELECT $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16,
                     $17, $18, n, n
                 FROM nextval(pg_get_serial_sequence('rustypalace.events', 'seq')) AS n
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
                    &hidden,
                    &meta,
                    &artifacts,
                    &now_z(),
                    &replica,
                    &clock,
                ],
            )
            .await?;
        // PostgreSQL delivers this when the transaction commits.
        tx.execute("SELECT pg_notify($1, '')", &[&CHANNEL]).await?;
        tx.commit().await?;
        event(self.store, &row)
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
        conn.query(&sql, &p.refs()).await?.iter().map(|r| event(self.store, r)).collect()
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
        let replica = self.replica().await?;
        self.store
            .conn()
            .await?
            .execute(
                "INSERT INTO rustypalace.artifacts (palace, id, kind, sha256, size_bytes, content,
                     created_by, created_at, metadata, origin_replica)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
                &[
                    &self.store.palace_key,
                    &id,
                    &kind,
                    &self.store.hide(&digest)?,
                    &size,
                    &self.store.hide(content)?,
                    &by,
                    &at,
                    &self.store.hide_value(&metadata(meta)?)?,
                    &replica,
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
        row.map(|r| {
            Ok(json!({
                "id": id, "kind": r.get::<_, String>("kind"),
                "sha256": self.store.reveal(r.get("sha256"))?,
                "size_bytes": r.get::<_, i64>("size_bytes"),
                "content": self.store.reveal(r.get("content"))?,
                "created_by": r.get::<_, String>("created_by"),
                "created_at": r.get::<_, String>("created_at"),
                "metadata": self.store.reveal_value(r.get("metadata"))?,
                "origin_replica": r.get::<_, Option<String>>("origin_replica"),
            }))
        })
        .transpose()
    }

    // ------------------------------------------------------------ several machines

    /// The name of this palace among the machines it is synced with. It is kept in the database,
    /// because every process that uses one database is the same replica.
    pub async fn replica(&self) -> Result<String> {
        let mut conn = self.store.conn().await?;
        let tx = conn.transaction().await?;
        let name = self.replica_in(&tx).await?;
        tx.commit().await?;
        Ok(name)
    }

    async fn replica_in(&self, tx: &Transaction<'_>) -> Result<String> {
        let palace = &self.store.palace_key;
        let find = "SELECT value->>'replica_id' FROM rustypalace.settings
                    WHERE palace = $1 AND key = 'replica'";
        if let Some(row) = tx.query_opt(find, &[palace]).await? {
            return Ok(row.get(0));
        }
        tx.execute(LOCK_LOG, &[palace]).await?;
        let new = json!({"replica_id": format!("rep_{}", hex::encode(rand::random::<[u8; 16]>()))});
        let add =
            "INSERT INTO rustypalace.settings VALUES ($1, 'replica', $2) ON CONFLICT DO NOTHING";
        tx.execute(add, &[palace, &new]).await?;
        let name: String = tx.query_one(find, &[palace]).await?.get(0);
        // Events from before this version were all written here.
        tx.execute(
            "UPDATE rustypalace.events SET origin_replica = $2, origin_seq = seq,
                 hlc = lpad((extract(epoch FROM coalesce(rustypalace.instant(created_at), now()))
                     * 1000)::bigint::text, 13, '0') || '-000000-' || $2
             WHERE palace = $1 AND origin_replica IS NULL",
            &[palace, &name],
        )
        .await?;
        Ok(name)
    }

    /// The next time of a hybrid logical clock: the wall clock, unless an event already in the
    /// log is later. Called with the log locked, so that times only go up.
    async fn tick(&self, tx: &Transaction<'_>, replica: &str) -> Result<String> {
        let now = chrono::Utc::now().timestamp_millis();
        let sql = "SELECT max(hlc) FROM rustypalace.events WHERE palace = $1 AND hlc < $2";
        let bound = format!("{:013}", now + MAX_DRIFT_MS + 1);
        let last: Option<String> =
            tx.query_one(sql, &[&self.store.palace_key, &bound]).await?.get(0);
        let (ms, count) = match last.as_deref().and_then(clock) {
            Some((ms, count)) if ms >= now => match count < 0xff_ffff {
                true => (ms, count + 1),
                false => (ms + 1, 0),
            },
            _ => (now, 0),
        };
        Ok(format!("{ms:013}-{count:06x}-{replica}"))
    }

    /// The last event known from every replica. Two machines compare these to see what to fetch.
    pub async fn version_vector(&self) -> Result<Map<String, Value>> {
        self.replica().await?;
        let sql = "SELECT origin_replica, max(origin_seq) FROM rustypalace.events
                   WHERE palace = $1 AND origin_replica IS NOT NULL GROUP BY 1 ORDER BY 1";
        let rows = self.store.conn().await?.query(sql, &[&self.store.palace_key]).await?;
        Ok(rows.iter().map(|r| (r.get(0), json!(r.get::<_, i64>(1)))).collect())
    }

    /// Events written on one replica, in the order they were written.
    pub async fn operations(&self, origin: &str, after: i64, limit: i64) -> Result<Vec<Value>> {
        ensure!(after >= 0, "after must not be negative");
        ensure!(limit >= 1, "limit must be at least 1");
        let sql = "SELECT * FROM rustypalace.events
                   WHERE palace = $1 AND origin_replica = $2 AND origin_seq > $3
                   ORDER BY origin_seq LIMIT $4";
        let (origin, limit) = (routing(origin, "origin")?, limit.min(500));
        let conn = self.store.conn().await?;
        let rows = conn.query(sql, &[&self.store.palace_key, &origin, &after, &limit]).await?;
        rows.iter().map(|r| event(self.store, r)).collect()
    }

    pub async fn has_artifact(&self, id: &str) -> Result<bool> {
        let sql = "SELECT 1 FROM rustypalace.artifacts WHERE palace = $1 AND id = $2";
        let conn = self.store.conn().await?;
        Ok(conn.query_opt(sql, &[&self.store.palace_key, &id]).await?.is_some())
    }

    /// Adds an event from another machine exactly as it was written there. Returns whether it was
    /// new. It passes the checks local events pass, because a peer can send anything.
    pub async fn apply_event(&self, e: &Value, origin: &str) -> Result<bool> {
        let given = |field: &str| match &e[field] {
            Value::Null => Ok(None),
            Value::String(s) => Ok(Some(s.clone())),
            _ => bail!("{field} is not a string"),
        };
        let needed = |field: &str| routing(&given(field)?.unwrap_or_default(), field);
        let maybe = |field: &str| optional(&given(field)?, field);
        let id = needed("id")?;
        ensure!(needed("origin_replica")? == origin, "event {id:?} is not from {origin:?}");
        let seq = e["origin_seq"].as_i64().filter(|n| (1..=MAX_SEQ).contains(n));
        let seq = seq.with_context(|| format!("event {id:?} has no valid origin_seq"))?;
        let hlc = needed("hlc")?;
        ensure!(clock(&hlc).is_some(), "event {id:?} has no valid hlc");
        let kind = event_type(&needed("type")?)?;
        let status = status(&given("status")?)?;
        let body = given("body")?.unwrap_or_default();
        payload(&body, MAX_BODY, "body")?;
        let meta = match &e["metadata"] {
            Value::Null => Map::new(),
            Value::Object(o) => o.clone(),
            _ => bail!("metadata is not an object"),
        };
        let mut artifacts: Vec<String> = Vec::new();
        for id in e["artifact_ids"].as_array().into_iter().flatten() {
            let id = routing(id.as_str().unwrap_or_default(), "artifact_id")?;
            if !artifacts.contains(&id) {
                artifacts.push(id);
            }
        }
        let palace = &self.store.palace_key;
        let mut conn = self.store.conn().await?;
        let tx = conn.transaction().await?;
        tx.execute(LOCK_LOG, &[palace]).await?;
        if self.replica_in(&tx).await? == origin {
            return Ok(false);
        }
        let sql = "SELECT a FROM unnest($2::text[]) a WHERE NOT EXISTS
                   (SELECT 1 FROM rustypalace.artifacts WHERE palace = $1 AND id = a) LIMIT 1";
        if let Some(row) = tx.query_opt(sql, &[palace, &artifacts]).await? {
            bail!("event {id:?} needs artifact {:?}, which is not here", row.get::<_, String>(0));
        }
        let new = tx
            .execute(
                "INSERT INTO rustypalace.events (palace, id, type, stream, room, topic, from_agent,
                     to_agent, correlation_id, branch, base_commit, status, body, metadata,
                     artifact_ids, created_at, origin_replica, origin_seq, hlc)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16,
                     $17, $18, $19) ON CONFLICT DO NOTHING",
                &[
                    palace,
                    &id,
                    &kind,
                    &needed("stream")?,
                    &needed("room")?,
                    &maybe("topic")?,
                    &needed("from_agent")?,
                    &maybe("to_agent")?,
                    &maybe("correlation_id")?,
                    &maybe("branch")?,
                    &maybe("base_commit")?,
                    &status,
                    &self.store.hide(&body)?,
                    &self.store.hide_value(&metadata(&meta)?)?,
                    &artifacts,
                    &needed("created_at")?,
                    &origin,
                    &seq,
                    &hlc,
                ],
            )
            .await?;
        tx.execute("SELECT pg_notify($1, '')", &[&CHANNEL]).await?;
        tx.commit().await?;
        Ok(new == 1)
    }

    /// Adds an artifact from another machine, after checking its hash. Returns whether it was new.
    pub async fn apply_artifact(&self, a: &Value) -> Result<bool> {
        let text = |field: &str| a[field].as_str().unwrap_or_default();
        let id = routing(text("id"), "id")?;
        let (kind, content) = (text("kind"), text("content"));
        ensure!(KINDS.contains(&kind), "artifact {id:?} has an unknown kind {kind:?}");
        ensure!(!content.is_empty(), "artifact {id:?} is empty");
        payload(content, MAX_ARTIFACT, "content")?;
        let digest = sha256_hex(content.as_bytes());
        ensure!(text("sha256") == digest, "artifact {id:?} does not match its hash");
        let origin = a["origin_replica"].as_str().map(str::to_owned);
        let meta = a["metadata"].as_object().cloned().unwrap_or_default();
        let new = self
            .store
            .conn()
            .await?
            .execute(
                "INSERT INTO rustypalace.artifacts (palace, id, kind, sha256, size_bytes, content,
                     created_by, created_at, metadata, origin_replica)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10) ON CONFLICT DO NOTHING",
                &[
                    &self.store.palace_key,
                    &id,
                    &kind,
                    &self.store.hide(&digest)?,
                    &(content.len() as i64),
                    &self.store.hide(content)?,
                    &routing(text("created_by"), "created_by")?,
                    &routing(text("created_at"), "created_at")?,
                    &self.store.hide_value(&metadata(&meta)?)?,
                    &optional(&origin, "origin_replica")?,
                ],
            )
            .await?;
        Ok(new == 1)
    }
}

/// The time and the counter in a clock value such as `1783038849123-000000-rep_ab12`.
fn clock(value: &str) -> Option<(i64, u32)> {
    let mut parts = value.splitn(3, '-');
    let (ms, count, replica) = (parts.next()?, parts.next()?, parts.next()?);
    let digits = ms.len() == 13 && ms.bytes().all(|b| b.is_ascii_digit());
    let hex = count.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if !digits || !hex || count.len() != 6 || replica.is_empty() {
        return None;
    }
    Some((ms.parse().ok()?, u32::from_str_radix(count, 16).ok()?))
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
