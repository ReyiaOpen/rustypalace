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
use crate::ledger;
use crate::local::{Local, Log, Selection, blocking};
use crate::pg::CHANNEL;
use crate::store::Store;
use crate::text::{now_z, preview, sanitize_temporal, sha256_hex, stamped_id, temporal_start};

const MAX_BODY: usize = 256 * 1024;
const MAX_ARTIFACT: usize = 4 * 1024 * 1024;
const MAX_METADATA: usize = 64 * 1024;
/// How deep metadata may be nested. Programs that read an event put it inside other JSON, and
/// commonly refuse all of it from 128 levels on, so what is kept here must stay well below.
const MAX_NESTING: usize = 64;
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
    plain(&value, 0)?;
    Ok(value)
}

/// Refuses null bytes and deep nesting, in a value that serde_json has read.
fn plain(value: &Value, depth: usize) -> Result<()> {
    ensure!(depth <= MAX_NESTING, "metadata is nested more than {MAX_NESTING} levels deep");
    let clean = |text: &str| !text.contains('\0');
    match value {
        Value::String(s) => ensure!(clean(s), "metadata contains null bytes"),
        Value::Array(items) => items.iter().try_for_each(|v| plain(v, depth + 1))?,
        Value::Object(fields) => {
            for (key, v) in fields {
                ensure!(clean(key), "metadata contains null bytes");
                plain(v, depth + 1)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// The places of the body and of the metadata of an event, with everything else that it says. Only
/// its number in this database is left out, which no other machine knows.
pub(crate) fn event_places(e: &Value) -> [String; 2] {
    const REST: &[&str] = &[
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
        "artifact_ids",
        "created_at",
        "origin_replica",
        "origin_seq",
        "hlc",
    ];
    let rest: Value = REST.iter().map(|k| e[*k].clone()).collect();
    [format!("events/body/{rest}"), format!("events/metadata/{rest}")]
}

fn artifact_places(a: &Value) -> [String; 3] {
    let rest: Value = ["id", "kind", "size_bytes", "created_by", "created_at", "origin_replica"]
        .iter()
        .map(|k| a[*k].clone())
        .collect();
    ["content", "sha256", "metadata"].map(|column| format!("artifacts/{column}/{rest}"))
}

/// Encrypts the messages and artifacts of `old` again for `new`. Returns how many messages.
pub(crate) async fn reseal(old: &Store, new: &Store, tx: &Transaction<'_>) -> Result<usize> {
    const PART: i64 = 500;
    let (mut after, mut count) = (0_i64, 0);
    loop {
        let sql = "SELECT * FROM rustypalace.events WHERE palace = $1 AND seq > $2
                   ORDER BY seq LIMIT $3";
        let rows = tx.query(sql, &[&old.palace_key, &after, &PART]).await?;
        let Some(last) = rows.last() else { break };
        after = last.get("seq");
        count += rows.len();
        for row in &rows {
            let e = event(old, row)?;
            let [body, meta] = event_places(&e);
            let body = new.hide(&body, e["body"].as_str().unwrap_or_default())?;
            let meta = new.hide_value(&meta, &e["metadata"])?;
            let sql = "UPDATE rustypalace.events SET body = $2, metadata = $3 WHERE seq = $1";
            tx.execute(sql, &[&row.get::<_, i64>("seq"), &body, &meta]).await?;
        }
    }
    let sql = "SELECT id FROM rustypalace.artifacts WHERE palace = $1";
    for row in tx.query(sql, &[&old.palace_key]).await? {
        // One at a time, because they can be large.
        let id: String = row.get(0);
        let sql = "SELECT * FROM rustypalace.artifacts WHERE palace = $1 AND id = $2";
        let a = artifact(old, &tx.query_one(sql, &[&old.palace_key, &id]).await?)?;
        let [content, hash, meta] = artifact_places(&a);
        let text = |field: &str| a[field].as_str().unwrap_or_default();
        let content = new.hide(&content, text("content"))?;
        let hash = new.hide(&hash, text("sha256"))?;
        let meta = new.hide_value(&meta, &a["metadata"])?;
        let sql = "UPDATE rustypalace.artifacts SET content = $3, sha256 = $4, metadata = $5
                   WHERE palace = $1 AND id = $2";
        tx.execute(sql, &[&old.palace_key, &id, &content, &hash, &meta]).await?;
    }
    Ok(count)
}

/// What an artifact says besides its content.
fn artifact_fields(r: &Row) -> Value {
    json!({
        "id": r.get::<_, String>("id"), "kind": r.get::<_, String>("kind"), "sha256": null,
        "size_bytes": r.get::<_, i64>("size_bytes"), "content": null,
        "created_by": r.get::<_, String>("created_by"),
        "created_at": r.get::<_, String>("created_at"), "metadata": null,
        "origin_replica": r.get::<_, Option<String>>("origin_replica"),
    })
}

pub(crate) fn artifact(store: &Store, r: &Row) -> Result<Value> {
    let mut a = artifact_fields(r);
    let [content, hash, meta] = artifact_places(&a);
    a["content"] = store.reveal(&content, r.get("content"))?.into();
    a["sha256"] = store.reveal(&hash, r.get("sha256"))?.into();
    a["metadata"] = store.reveal_value(&meta, r.get("metadata"))?;
    Ok(a)
}

pub(crate) fn event(store: &Store, row: &Row) -> Result<Value> {
    let text = |name: &str| row.get::<_, Option<String>>(name);
    let mut e = json!({
        "seq": row.get::<_, i64>("seq"), "id": text("id"), "type": text("type"),
        "stream": text("stream"), "room": text("room"), "topic": text("topic"),
        "from_agent": text("from_agent"), "to_agent": text("to_agent"),
        "correlation_id": text("correlation_id"), "branch": text("branch"),
        "base_commit": text("base_commit"), "status": text("status"), "body": null,
        "created_at": text("created_at"), "metadata": null,
        "artifact_ids": row.get::<_, Vec<String>>("artifact_ids"),
        "origin_replica": text("origin_replica"), "origin_seq": row.get::<_, Option<i64>>("origin_seq"),
        "hlc": text("hlc"),
    });
    let [body, meta] = event_places(&e);
    e["body"] = store.reveal(&body, row.get("body"))?.into();
    e["metadata"] = store.reveal_value(&meta, row.get("metadata"))?;
    Ok(e)
}

pub struct Logstream<'a> {
    store: &'a Store,
    notify: Arc<Notify>,
}

impl<'a> Logstream<'a> {
    pub fn new(store: &'a Store, notify: Arc<Notify>) -> Self {
        Self { store, notify }
    }

    fn local(&self) -> Option<&Local> {
        self.store.chroma.as_ref().map(|c| &*c.local)
    }

    /// Reads the messages of a palace in files. `None` for a palace in PostgreSQL. One that has
    /// no messages yet gives `T`'s empty value.
    fn read_local<T: Default>(&self, work: impl FnOnce(&Log) -> Result<T>) -> Option<Result<T>> {
        let local = self.local()?;
        Some(blocking(|| local.log(false)?.map_or(Ok(T::default()), |log| work(&log))))
    }

    /// Changes the messages of a palace in files, and wakes who waits for them here.
    fn change_local<T>(&self, work: impl FnOnce(&mut Log) -> Result<T>) -> Option<Result<T>> {
        let local = self.local()?;
        let done = blocking(|| {
            let mut log = local.log(true)?.context("the messages were not opened")?;
            work(&mut log)
        });
        self.notify.notify_waiters();
        Some(done)
    }

    pub async fn append(&self, e: NewEvent) -> Result<Value> {
        let kind = event_type(&e.kind)?;
        let status = status(&e.status)?;
        payload(&e.body, MAX_BODY, "body")?;
        let meta = metadata(&e.metadata)?;
        let mut artifacts: Vec<String> = Vec::new();
        for id in &e.artifact_ids {
            if !artifacts.contains(id) {
                artifacts.push(id.clone());
            }
        }
        let (stream, room) = (routing(&e.stream, "stream")?, routing(&e.room, "room")?);
        let (topic, to) = (optional(&e.topic, "topic")?, optional(&e.to_agent, "to_agent")?);
        let from = routing(&e.from_agent, "from_agent")?;
        let correlation = optional(&e.correlation_id, "correlation_id")?;
        let branch = optional(&e.branch, "branch")?;
        let commit = optional(&e.base_commit, "base_commit")?;
        if self.local().is_some() {
            let new = json!({
                "id": stamped_id("evt"), "type": kind, "stream": stream, "room": room,
                "topic": topic, "from_agent": from, "to_agent": to, "correlation_id": correlation,
                "branch": branch, "base_commit": commit, "status": status, "body": e.body,
                "created_at": now_z(), "metadata": meta, "artifact_ids": artifacts,
            });
            return self.change_local(|log| log.append(new)).context("not a palace in files")?;
        }
        let palace = &self.store.palace_key;
        let mut conn = self.store.conn().await?;
        let tx = conn.transaction().await?;
        let mut ledger = self.store.ledger(&tx).await?;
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
        let next = "SELECT nextval(pg_get_serial_sequence('rustypalace.events', 'seq'))";
        let seq: i64 = tx.query_one(next, &[]).await?.get(0);
        let (id, at) = (stamped_id("evt"), now_z());
        let [body_place, meta_place] = event_places(&json!({
            "id": id, "type": kind, "stream": stream, "room": room, "topic": topic,
            "from_agent": from, "to_agent": to, "correlation_id": correlation, "branch": branch,
            "base_commit": commit, "status": status, "artifact_ids": artifacts, "created_at": at,
            "origin_replica": replica, "origin_seq": seq, "hlc": clock,
        }));
        let hidden = self.store.hide(&body_place, &e.body)?;
        let meta = self.store.hide_value(&meta_place, &meta)?;
        ledger.add(self.store, ledger::EVENTS, &id, &ledger::tag(&hidden, &meta));
        let row = tx
            .query_one(
                "INSERT INTO rustypalace.events (palace, id, type, stream, room, topic, from_agent,
                     to_agent, correlation_id, branch, base_commit, status, body, metadata,
                     artifact_ids, created_at, origin_replica, hlc, seq, origin_seq)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16,
                     $17, $18, $19, $19) RETURNING *",
                &[
                    palace,
                    &id,
                    &kind,
                    &stream,
                    &room,
                    &topic,
                    &from,
                    &to,
                    &correlation,
                    &branch,
                    &commit,
                    &status,
                    &hidden,
                    &meta,
                    &artifacts,
                    &at,
                    &replica,
                    &clock,
                    &seq,
                ],
            )
            .await?;
        // PostgreSQL delivers this when the transaction commits.
        tx.execute("SELECT pg_notify($1, '')", &[&CHANNEL]).await?;
        let settled = ledger.settle(self.store, &tx).await?;
        tx.commit().await?;
        self.store.remember_tallies(settled);
        event(self.store, &row)
    }

    pub async fn list(&self, f: &EventFilter) -> Result<Vec<Value>> {
        let mut equal = Vec::new();
        for (column, value) in [
            ("stream", &f.stream),
            ("room", &f.room),
            ("topic", &f.topic),
            ("type", &f.kind),
            ("from_agent", &f.writer),
            ("correlation_id", &f.correlation_id),
            ("status", &f.status),
        ] {
            equal.extend(optional(value, column)?.map(|v| (column, v)));
        }
        let since = sanitize_temporal(f.since_created_at.as_deref(), "since_created_at")?;
        let wanted = Selection {
            equal,
            to_agent: optional(&f.to_agent, "to_agent")?,
            after: optional(&f.since_event_id, "event id")?,
            before: optional(&f.before_event_id, "event id")?,
            since: since.map(|at| temporal_start(&at)),
            limit: f.limit.clamp(1, 500),
            newest_first: f.newest_first,
        };
        if let Some(found) = self.read_local(|log| log.list(&wanted)) {
            return found;
        }
        let mut p = Params::default();
        let palace = p.push(self.store.palace_key.clone());
        let mut sql = format!("SELECT * FROM rustypalace.events WHERE palace = {palace}");
        for (column, value) in wanted.equal {
            sql += &format!(" AND {column} = {}", p.push(value));
        }
        if let Some(agent) = wanted.to_agent {
            sql += &format!(" AND to_agent IN ({}, '*')", p.push(agent));
        }
        let conn = self.store.conn().await?;
        for (id, op) in [(wanted.after, ">"), (wanted.before, "<")] {
            if let Some(id) = id {
                let find = "SELECT seq FROM rustypalace.events WHERE palace = $1 AND id = $2";
                let Some(row) = conn.query_opt(find, &[&self.store.palace_key, &id]).await? else {
                    bail!("event {id:?} not found");
                };
                sql += &format!(" AND seq {op} {}", p.push(row.get::<_, i64>(0)));
            }
        }
        if let Some(at) = wanted.since {
            sql += &format!(" AND created_at >= {}", p.push(at));
        }
        let order = if f.newest_first { "DESC" } else { "ASC" };
        sql += &format!(" ORDER BY seq {order} LIMIT {}", p.push(wanted.limit));
        conn.query(&sql, &p.refs()).await?.iter().map(|r| event(self.store, r)).collect()
    }

    async fn find(&self, id: &str) -> Result<Option<Value>> {
        if let Some(found) = self.read_local(|log| log.event(id)) {
            return found;
        }
        let sql = "SELECT * FROM rustypalace.events WHERE palace = $1 AND id = $2";
        let row = self.store.conn().await?.query_opt(sql, &[&self.store.palace_key, &id]).await?;
        row.map(|r| event(self.store, &r)).transpose()
    }

    /// Waits for a matching event. Wakes on PostgreSQL notifications, and also checks every two
    /// seconds, because the listener's connection may be down, and a palace in files has none.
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
        let Some(target) = self.find(id).await? else { bail!("event {id:?} not found") };
        let field = |name: &str| target[name].as_str().map(str::to_owned);
        self.append(NewEvent {
            kind: "event.ack".into(),
            stream: field("stream").unwrap_or_default(),
            room: field("room").unwrap_or_default(),
            topic: topic.or(field("topic")),
            from_agent: from.into(),
            to_agent: field("from_agent"),
            correlation_id: Some(field("correlation_id").unwrap_or_else(|| id.to_owned())),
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
        self.store_artifact(&json!({
            "id": id, "kind": kind, "sha256": digest, "size_bytes": size, "content": content,
            "created_by": by, "created_at": at, "metadata": metadata(meta)?,
            "origin_replica": replica,
        }))
        .await?;
        let mut out = json!({
            "id": id, "kind": kind, "sha256": digest, "size_bytes": size, "created_by": by,
            "created_at": at, "origin_replica": replica,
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

    /// Removes an artifact that another one is about to replace.
    pub async fn drop_artifact(&self, id: &str) -> Result<()> {
        if let Some(done) = self.change_local(|log| log.drop_artifact(id)) {
            return done;
        }
        let sql = format!(
            "DELETE FROM rustypalace.artifacts WHERE palace = $1 AND id = $2 RETURNING id, {}",
            ledger::ARTIFACT_TAG
        );
        let mut conn = self.store.conn().await?;
        let tx = conn.transaction().await?;
        let mut ledger = self.store.ledger(&tx).await?;
        let gone = tx.query(&sql, &[&self.store.palace_key, &id]).await?;
        ledger.take_rows(self.store, ledger::ARTIFACTS, &gone);
        let settled = ledger.settle(self.store, &tx).await?;
        tx.commit().await?;
        self.store.remember_tallies(settled);
        Ok(())
    }

    /// Stores an artifact whose fields are checked already. Returns whether it is new.
    pub async fn store_artifact(&self, a: &Value) -> Result<bool> {
        if let Some(new) = self.change_local(|log| log.put_artifact(a)) {
            return new;
        }
        let text = |field: &str| a[field].as_str().unwrap_or_default();
        let sql =
            "INSERT INTO rustypalace.artifacts (palace, id, kind, sha256, size_bytes, content,
                       created_by, created_at, metadata, origin_replica)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10) ON CONFLICT DO NOTHING";
        let [content_place, hash_place, meta_place] = artifact_places(a);
        let content = self.store.hide(&content_place, text("content"))?;
        let meta = self.store.hide_value(&meta_place, &a["metadata"])?;
        let args: [&(dyn tokio_postgres::types::ToSql + Sync); 10] = [
            &self.store.palace_key,
            &text("id"),
            &text("kind"),
            &self.store.hide(&hash_place, text("sha256"))?,
            &a["size_bytes"].as_i64(),
            &content,
            &text("created_by"),
            &text("created_at"),
            &meta,
            &a["origin_replica"].as_str(),
        ];
        let mut conn = self.store.conn().await?;
        let tx = conn.transaction().await?;
        let mut ledger = self.store.ledger(&tx).await?;
        let new = tx.execute(sql, &args).await? == 1;
        if new {
            ledger.add(self.store, ledger::ARTIFACTS, text("id"), &ledger::tag(&content, &meta));
        }
        let settled = ledger.settle(self.store, &tx).await?;
        tx.commit().await?;
        self.store.remember_tallies(settled);
        Ok(new)
    }

    pub async fn get_artifact(&self, id: &str) -> Result<Option<Value>> {
        if let Some(found) = self.read_local(|log| log.artifact(id)) {
            return found;
        }
        let sql = "SELECT * FROM rustypalace.artifacts WHERE palace = $1 AND id = $2";
        let row = self.store.conn().await?.query_opt(sql, &[&self.store.palace_key, &id]).await?;
        row.map(|r| artifact(self.store, &r)).transpose()
    }

    /// The hash of an artifact, without reading the artifact.
    pub async fn artifact_hash(&self, id: &str) -> Result<Option<String>> {
        if let Some(found) = self.read_local(|log| log.artifact_hash(id)) {
            return found;
        }
        let sql = "SELECT id, kind, size_bytes, created_by, created_at, origin_replica, sha256
                   FROM rustypalace.artifacts WHERE palace = $1 AND id = $2";
        let row = self.store.conn().await?.query_opt(sql, &[&self.store.palace_key, &id]).await?;
        let Some(row) = row else { return Ok(None) };
        let [_, place, _] = artifact_places(&artifact_fields(&row));
        self.store.reveal(&place, row.get("sha256")).map(Some)
    }

    // ------------------------------------------------------------ several machines

    /// The name of this palace among the machines it is synced with. It is kept in the database,
    /// because every process that uses one database is the same replica.
    pub async fn replica(&self) -> Result<String> {
        if let Some(local) = self.local() {
            return blocking(|| local.replica());
        }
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
        let last: Option<String> =
            tx.query_one(sql, &[&self.store.palace_key, &latest(now)]).await?.get(0);
        Ok(after(now, last.as_deref(), replica))
    }

    /// The last event known from every replica. Two machines compare these to see what to fetch.
    pub async fn version_vector(&self) -> Result<Map<String, Value>> {
        self.replica().await?;
        if let Some(found) = self.read_local(Log::version_vector) {
            return found;
        }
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
        if let Some(found) = self.read_local(|log| log.operations(&origin, after, limit)) {
            return found;
        }
        let conn = self.store.conn().await?;
        let rows = conn.query(sql, &[&self.store.palace_key, &origin, &after, &limit]).await?;
        rows.iter().map(|r| event(self.store, r)).collect()
    }

    pub async fn has_artifact(&self, id: &str) -> Result<bool> {
        if let Some(found) = self.read_local(|log| log.has_artifact(id)) {
            return found;
        }
        let sql = "SELECT 1 FROM rustypalace.artifacts WHERE palace = $1 AND id = $2";
        let conn = self.store.conn().await?;
        Ok(conn.query_opt(sql, &[&self.store.palace_key, &id]).await?.is_some())
    }

    /// Adds an event from another machine exactly as it was written there. Returns whether it was
    /// new. It passes the checks local events pass, because a peer can send anything.
    pub async fn apply_event(&self, e: &Value, origin: &str) -> Result<bool> {
        self.store_event(&check_event(e, origin)?, false).await
    }

    /// Adds an event that `check_event` returned. `direct` says that it comes from the machine
    /// that wrote it. Then it takes the place of anything that another machine sent in its name.
    pub async fn store_event(&self, checked: &Value, direct: bool) -> Result<bool> {
        if let Some(new) = self.change_local(|log| log.apply(checked, direct)) {
            return new;
        }
        let field = |name: &str| checked[name].as_str();
        let (id, origin) = (field("id").unwrap_or_default(), field("origin_replica"));
        let seq = checked["origin_seq"].as_i64();
        let list = checked["artifact_ids"].as_array().into_iter().flatten();
        let artifacts: Vec<&str> = list.filter_map(Value::as_str).collect();
        let [body_place, meta_place] = event_places(checked);
        let body = self.store.hide(&body_place, field("body").unwrap_or_default())?;
        let meta = self.store.hide_value(&meta_place, &checked["metadata"])?;
        let palace = &self.store.palace_key;
        let mut conn = self.store.conn().await?;
        let tx = conn.transaction().await?;
        let mut ledger = self.store.ledger(&tx).await?;
        tx.execute(LOCK_LOG, &[palace]).await?;
        if Some(self.replica_in(&tx).await?.as_str()) == origin {
            return Ok(false);
        }
        let sql = "SELECT a FROM unnest($2::text[]) a WHERE NOT EXISTS
                   (SELECT 1 FROM rustypalace.artifacts WHERE palace = $1 AND id = a) LIMIT 1";
        if let Some(row) = tx.query_opt(sql, &[palace, &artifacts]).await? {
            bail!("event {id:?} needs artifact {:?}, which is not here", row.get::<_, String>(0));
        }
        if direct {
            let find = "SELECT * FROM rustypalace.events WHERE palace = $1 AND origin_replica = $2
                        AND (origin_seq = $3 OR id = $4)";
            let rows = tx.query(find, &[palace, &origin, &seq, &id]).await?;
            let same = |r: &Row| event(self.store, r).is_ok_and(|e| same_event(&e, checked));
            if rows.len() == 1 && same(&rows[0]) {
                return Ok(false);
            }
            for row in rows {
                let id: String = row.get("id");
                warn_replaced(event(self.store, &row).ok(), checked);
                let sql = format!(
                    "DELETE FROM rustypalace.events WHERE palace = $1 AND id = $2
                     RETURNING id, {}",
                    ledger::EVENT_TAG
                );
                let gone = tx.query(&sql, &[palace, &id]).await?;
                ledger.take_rows(self.store, ledger::EVENTS, &gone);
            }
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
                    &field("type"),
                    &field("stream"),
                    &field("room"),
                    &field("topic"),
                    &field("from_agent"),
                    &field("to_agent"),
                    &field("correlation_id"),
                    &field("branch"),
                    &field("base_commit"),
                    &field("status"),
                    &body,
                    &meta,
                    &artifacts,
                    &field("created_at"),
                    &origin,
                    &seq,
                    &field("hlc"),
                ],
            )
            .await?;
        if new == 1 {
            ledger.add(self.store, ledger::EVENTS, id, &ledger::tag(&body, &meta));
        }
        tx.execute("SELECT pg_notify($1, '')", &[&CHANNEL]).await?;
        let settled = ledger.settle(self.store, &tx).await?;
        tx.commit().await?;
        self.store.remember_tallies(settled);
        Ok(new == 1)
    }

    /// Adds an artifact from another machine, after checking its hash. Returns whether it was new.
    pub async fn apply_artifact(&self, a: &Value) -> Result<bool> {
        self.store_artifact(&check_artifact(a)?).await
    }
}

/// Says that a stored event is replaced by the word of its own machine, unless all that is new is
/// the signature.
pub fn warn_replaced(old: Option<Value>, new: &Value) {
    let bare = |e: &Value| {
        let mut e = e.clone();
        crate::sign::strip(&mut e);
        e
    };
    if old.is_none_or(|old| !same_event(&bare(&old), &bare(new))) {
        let (id, origin) = (&new["id"], &new["origin_replica"]);
        tracing::warn!("what was stored as event {id} is not what {origin} wrote, and is replaced");
    }
}

/// Whether an event that is stored is the one that is given.
pub fn same_event(stored: &Value, given: &Value) -> bool {
    given.as_object().is_some_and(|fields| fields.iter().all(|(k, v)| stored[k] == *v))
}

/// Checks an event from another machine, and returns it with only the fields that are known.
pub fn check_event(e: &Value, origin: &str) -> Result<Value> {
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
    let meta = metadata(&meta)?;
    let mut checked = json!({
        "id": id, "type": kind, "status": status, "body": body, "metadata": meta,
        "artifact_ids": artifacts, "origin_seq": seq, "origin_replica": origin, "hlc": hlc,
    });
    for field in ["stream", "room", "from_agent", "created_at"] {
        checked[field] = needed(field)?.into();
    }
    for field in ["topic", "to_agent", "correlation_id", "branch", "base_commit"] {
        checked[field] = maybe(field)?.into();
    }
    Ok(checked)
}

/// Checks an artifact from another machine, and its hash.
pub fn check_artifact(a: &Value) -> Result<Value> {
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
    Ok(json!({
        "id": id, "kind": kind, "sha256": digest, "size_bytes": content.len(),
        "content": content, "created_by": routing(text("created_by"), "created_by")?,
        "created_at": routing(text("created_at"), "created_at")?, "metadata": metadata(&meta)?,
        "origin_replica": optional(&origin, "origin_replica")?,
    }))
}

/// The clock values from here on are of a machine whose clock is wrong.
fn latest(now: i64) -> String {
    format!("{:013}", now + MAX_DRIFT_MS + 1)
}

fn after(now: i64, last: Option<&str>, replica: &str) -> String {
    let (ms, count) = match last.and_then(clock) {
        Some((ms, count)) if ms >= now => match count < 0xff_ffff {
            true => (ms, count + 1),
            false => (ms + 1, 0),
        },
        _ => (now, 0),
    };
    format!("{ms:013}-{count:06x}-{replica}")
}

/// The next clock value of a replica. `last` finds the highest one below a bound.
pub fn next_clock(
    replica: &str,
    last: impl FnOnce(String) -> Result<Option<String>>,
) -> Result<String> {
    let now = chrono::Utc::now().timestamp_millis();
    Ok(after(now, last(latest(now))?.as_deref(), replica))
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
