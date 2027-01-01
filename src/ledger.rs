//! Notices when rows of an encrypted palace were deleted, or replaced by earlier ones.
//!
//! Each encrypted row shows by itself that it was written with the key, and for its place. What a
//! row cannot show is that it is the newest one, or that another is missing. So each part of a
//! palace has a tally: the number of its rows, and a sum over all of them that nobody can work out
//! without the key. The tally is encrypted and changes in the same transaction as the rows. This
//! machine also remembers the newest tally that it saw, because the whole database, with its
//! tallies, could be put back to an earlier state.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use futures_util::TryStreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_postgres::Transaction;

use crate::config::Settings;
use crate::documents;
use crate::kg::Graph;
use crate::logstream;
use crate::seal::{Seal, tail};
use crate::store::{SUMMARIES, Store};

pub const FACTS: &str = "facts";
pub const EVENTS: &str = "events";
pub const ARTIFACTS: &str = "artifacts";
pub const REVISIONS: &str = "revisions";
/// Starts the names of the settings that hold the tallies.
const TALLY: &str = "tally:";

pub fn drawers(collection: &str) -> String {
    format!("drawers:{collection}")
}

/// Rows and how to tell that one is the same: the ends of its encrypted texts.
pub const EVENT_TAG: &str = "right(body, 24) || right(coalesce(metadata->>'_sealed', ''), 24)";
pub const ARTIFACT_TAG: &str =
    "right(content, 24) || right(coalesce(metadata->>'_sealed', ''), 24)";
pub const REVISION_TAG: &str =
    "right(document, 24) || right(coalesce(metadata->>'_sealed', ''), 24)";
pub const DRAWER_TAG: &str = "right(document, 24) || right(coalesce(metadata->>'_sealed', ''), 24)
    || coalesce(encode(substr(sealed_embedding, greatest(octet_length(sealed_embedding) - 15, 1)),
        'hex'), '')";

/// What `DRAWER_TAG` and the others give for rows that this program made.
pub fn tag(text: &str, meta: &Value) -> String {
    format!("{}{}", tail(text), tail(Seal::sealed_part(meta)))
}

pub fn vector_tag(sealed: &[u8]) -> String {
    hex::encode(&sealed[sealed.len().saturating_sub(16)..])
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Tally {
    /// Counts the changes.
    n: i64,
    rows: i64,
    sum: [u64; 4],
}

impl Tally {
    fn count(&mut self, seal: &Seal, part: &str, id: &str, tag: &str, sign: i64) {
        let proof = seal.proof("tally", &json!([part, id, tag]).to_string());
        self.rows += sign;
        for (sum, bytes) in self.sum.iter_mut().zip(proof.as_chunks::<8>().0) {
            let value = u64::from_le_bytes(*bytes);
            *sum = if sign > 0 { sum.wrapping_add(value) } else { sum.wrapping_sub(value) };
        }
    }

    fn add(&mut self, other: &Self) {
        self.rows += other.rows;
        for (sum, more) in self.sum.iter_mut().zip(other.sum) {
            *sum = sum.wrapping_add(more);
        }
    }

    fn holds(&self, other: &Self) -> bool {
        (self.rows, self.sum) == (other.rows, other.sum)
    }
}

// ---------------------------------------------------------------- what this machine saw

/// The newest tallies that this machine saw, in a file beside the keys.
#[derive(Default, Serialize, Deserialize)]
struct Seen {
    #[serde(default)]
    tallies: BTreeMap<String, Tally>,
    /// Parts that were once older than what this machine had seen. This stays until the user
    /// accepts it, because the count of changes goes on and hides it.
    #[serde(default)]
    older: BTreeSet<String>,
}

fn seen_file(settings: &Settings, palace: &str) -> PathBuf {
    settings.state_dir().join("keys").join(format!("{palace}.seen.json"))
}

impl Seen {
    fn load(settings: &Settings, palace: &str) -> Self {
        let read = std::fs::read(seen_file(settings, palace)).ok();
        read.and_then(|raw| serde_json::from_slice(&raw).ok()).unwrap_or_default()
    }

    /// Changes the file, one process at a time.
    fn change(settings: &Settings, palace: &str, work: impl FnOnce(&mut Self)) -> Result<()> {
        let path = seen_file(settings, palace);
        std::fs::create_dir_all(path.parent().context("the file has no folder")?)?;
        let lock = std::fs::File::create(path.with_extension("lock"))?;
        lock.lock()?;
        let mut seen = Self::load(settings, palace);
        work(&mut seen);
        let new = path.with_extension("new");
        std::fs::write(&new, serde_json::to_vec(&seen)?)?;
        std::fs::rename(&new, &path)?;
        Ok(())
    }

    fn is_older(&self, part: &str, tally: &Tally) -> bool {
        self.tallies
            .get(part)
            .is_some_and(|seen| tally.n < seen.n || (tally.n == seen.n && !tally.holds(seen)))
    }
}

/// Whether this machine used a palace in the bound form. Its record cannot go back from that.
pub fn was_bound(settings: &Settings, palace: &str) -> bool {
    !Seen::load(settings, palace).tallies.is_empty()
}

// ---------------------------------------------------------------- writing

/// The changes that one transaction makes to the tallies.
pub struct Ledger {
    /// `None` when the palace has no tallies.
    seen: Option<Seen>,
    changes: BTreeMap<String, Tally>,
}

/// Tallies to remember on this machine once the transaction is committed.
#[must_use]
pub struct Settled {
    tallies: BTreeMap<String, Tally>,
    older: BTreeSet<String>,
}

const LOCK: &str = "SELECT pg_advisory_xact_lock(hashtextextended('rustypalace-seal:' || $1, 0))";

impl Store {
    /// The place that a row of this collection is bound to.
    pub fn place(&self, id: &str) -> String {
        crate::store::place(&self.settings.collection, id)
    }

    pub fn bound(&self) -> Option<&Seal> {
        self.seal.as_deref().filter(|s| s.is_bound())
    }

    /// Starts a change of an encrypted palace. Those run one at a time, so that every tally counts
    /// the rows that the change before it left. Must come first in the transaction.
    pub async fn ledger(&self, tx: &Transaction<'_>) -> Result<Ledger> {
        let none = Ledger { seen: None, changes: BTreeMap::new() };
        let Some(seal) = &self.seal else { return Ok(none) };
        tx.execute(LOCK, &[&self.palace_key]).await?;
        let sql = "SELECT value->>'cipher' FROM rustypalace.settings
                   WHERE palace = $1 AND key = 'encryption'";
        let cipher: Option<String> =
            tx.query_opt(sql, &[&self.palace_key]).await?.and_then(|r| r.get(0));
        ensure!(
            cipher.as_deref() == Some(seal.cipher()),
            "the encryption of this palace changed. Start this program again"
        );
        let seen = seal.is_bound().then(|| Seen::load(&self.settings, &self.palace_key));
        Ok(Ledger { seen, ..none })
    }

    async fn tally(&self, tx: &Transaction<'_>, part: &str) -> Result<Tally> {
        let seal = self.bound().context("this palace has no tallies")?;
        let key = format!("{TALLY}{part}");
        let sql = "SELECT value FROM rustypalace.settings WHERE palace = $1 AND key = $2";
        match tx.query_opt(sql, &[&self.palace_key, &key]).await? {
            Some(row) => {
                let value = seal.reveal_value(&format!("settings/{key}"), &row.get(0));
                let value = value.with_context(|| format!("cannot open the tally of {part}"))?;
                Ok(serde_json::from_value(value)?)
            }
            None => Ok(Tally::default()),
        }
    }

    async fn write_tally(&self, tx: &Transaction<'_>, part: &str, tally: &Tally) -> Result<()> {
        let seal = self.bound().context("this palace has no tallies")?;
        let key = format!("{TALLY}{part}");
        let value = seal.close_value(&format!("settings/{key}"), &json!(tally))?;
        let sql = "INSERT INTO rustypalace.settings VALUES ($1, $2, $3)
                   ON CONFLICT (palace, key) DO UPDATE SET value = EXCLUDED.value";
        tx.execute(sql, &[&self.palace_key, &key, &value]).await?;
        Ok(())
    }

    /// Remembers the tallies of a transaction that was committed.
    pub fn remember_tallies(&self, settled: Settled) {
        if settled.tallies.is_empty() {
            return;
        }
        for part in &settled.older {
            self.warn_older(part);
        }
        let done = Seen::change(&self.settings, &self.palace_key, |seen| {
            for (part, tally) in settled.tallies {
                if seen.tallies.get(&part).is_none_or(|have| have.n < tally.n) {
                    seen.tallies.insert(part, tally);
                }
            }
            seen.older.extend(settled.older);
        });
        if let Err(e) = done {
            tracing::debug!("cannot remember the state of the palace: {e:#}");
        }
    }

    fn warn_older(&self, part: &str) {
        if let Some(seal) = &self.seal {
            let what = format!(
                "{} were put back to an earlier state since this machine last saw them. If you \
                 restored a backup, run `rustypalace encryption accept`",
                title(part)
            );
            seal.alarm(&format!("{part}/older"), Some(what));
        }
    }
}

/// What to call a part when talking to the user. Always in the plural.
fn title(part: &str) -> String {
    match part.strip_prefix("drawers:") {
        Some("mempalace_drawers") => "The drawers of this palace".into(),
        Some("mempalace_closets") => "The closets of this palace".into(),
        Some(other) => format!("The rows of the collection {other}"),
        None if part == REVISIONS => "The earlier versions of drawers".into(),
        None if part == EVENTS => "The messages of this palace".into(),
        None => format!("The {part} of this palace"),
    }
}

impl Ledger {
    /// For rewriting rows whose tally is made afterwards.
    pub(crate) fn uncounted() -> Self {
        Self { seen: Some(Seen::default()), changes: BTreeMap::new() }
    }

    pub fn is_kept(&self) -> bool {
        self.seen.is_some()
    }

    fn count(&mut self, store: &Store, part: &str, id: &str, tag: &str, sign: i64) {
        if let (Some(seal), true) = (store.bound(), self.is_kept()) {
            let slot = self.changes.entry(part.to_owned()).or_default();
            slot.count(seal, part, id, tag, sign);
        }
    }

    pub fn add(&mut self, store: &Store, part: &str, id: &str, tag: &str) {
        self.count(store, part, id, tag, 1);
    }

    pub fn take(&mut self, store: &Store, part: &str, id: &str, tag: &str) {
        self.count(store, part, id, tag, -1);
    }

    /// Takes out what `rows` give: ids and tags.
    pub fn take_rows(&mut self, store: &Store, part: &str, rows: &[tokio_postgres::Row]) {
        for row in rows {
            self.take(store, part, row.get(0), row.get(1));
        }
    }

    /// Writes the tallies. Nothing may change after this but the commit.
    pub async fn settle(self, store: &Store, tx: &Transaction<'_>) -> Result<Settled> {
        let mut settled = Settled { tallies: BTreeMap::new(), older: BTreeSet::new() };
        let Some(seen) = self.seen else { return Ok(settled) };
        for (part, change) in self.changes {
            if change == Tally::default() {
                continue;
            }
            let mut tally = store.tally(tx, &part).await?;
            if seen.is_older(&part, &tally) {
                settled.older.insert(part.clone());
            }
            tally.n += 1;
            tally.add(&change);
            store.write_tally(tx, &part, &tally).await?;
            settled.tallies.insert(part, tally);
        }
        Ok(settled)
    }
}

// ---------------------------------------------------------------- checking

impl Store {
    /// The parts of this palace that have a tally, or should have one.
    async fn parts(&self, tx: &Transaction<'_>) -> Result<BTreeSet<String>> {
        let own = [&self.settings.collection, "mempalace_closets", "mempalace_assets", SUMMARIES];
        let mut parts: BTreeSet<String> = own.iter().map(|c| drawers(c)).collect();
        parts.extend([REVISIONS, FACTS, EVENTS, ARTIFACTS].map(str::to_owned));
        let sql = "SELECT substr(key, length($2) + 1) FROM rustypalace.settings
                   WHERE palace = $1 AND starts_with(key, $2)";
        let rows = tx.query(sql, &[&self.palace_key, &TALLY]).await?;
        parts.extend(rows.iter().map(|r| r.get::<_, String>(0)));
        parts.extend(Seen::load(&self.settings, &self.palace_key).tallies.into_keys());
        Ok(parts)
    }

    /// Counts the rows that are there.
    async fn count_part(&self, tx: &Transaction<'_>, part: &str) -> Result<Tally> {
        let seal = self.bound().context("this palace has no tallies")?;
        let mut tally = Tally::default();
        let from = |table: &str, id: &str, tag: &str| {
            format!("SELECT {id}, {tag} FROM rustypalace.{table} WHERE palace = $1")
        };
        let sql = match part.strip_prefix("drawers:") {
            Some(collection) => {
                let store = self.sibling(collection);
                if !store.exists_in(tx).await? {
                    return Ok(tally);
                }
                store.tags_sql() + " AND $1::text IS NOT NULL"
            }
            None if part == REVISIONS => {
                from("revisions", "collection || '/' || drawer_id", REVISION_TAG)
            }
            None if part == FACTS => from("triples", "id", "coalesce(proof, '')"),
            None if part == EVENTS => from("events", "id", EVENT_TAG),
            None if part == ARTIFACTS => from("artifacts", "id", ARTIFACT_TAG),
            None => return Ok(tally),
        };
        let rows = tx.query_raw(&sql, [&self.palace_key]).await?;
        futures_util::pin_mut!(rows);
        while let Some(row) = rows.try_next().await? {
            tally.count(seal, part, row.get(0), row.get(1), 1);
        }
        Ok(tally)
    }

    /// Compares all rows with the tallies, or those of one part. What is wrong is remembered as
    /// an alarm, and also returned.
    pub async fn check_tallies(&self, only: Option<&str>) -> Result<Vec<String>> {
        let Some(seal) = self.bound() else { return Ok(vec![]) };
        // Read before the database, which can only be newer then.
        let seen = Seen::load(&self.settings, &self.palace_key);
        let mut conn = self.conn().await?;
        let level = tokio_postgres::IsolationLevel::RepeatableRead;
        let tx = conn.build_transaction().isolation_level(level).read_only(true).start().await?;
        let parts = match only {
            Some(part) => BTreeSet::from([part.to_owned()]),
            None => self.parts(&tx).await?,
        };
        let mut settled = Settled { tallies: BTreeMap::new(), older: BTreeSet::new() };
        for part in parts {
            let tally = match self.tally(&tx, &part).await {
                Ok(tally) => tally,
                Err(e) => {
                    seal.alarm(&part, Some(format!("{e:#}")));
                    continue;
                }
            };
            let found = self.count_part(&tx, &part).await?;
            let what = match found.rows - tally.rows {
                _ if found.holds(&tally) => None,
                0 => Some("were changed outside RustyPalace: some are not the newest ones".into()),
                n if n < 0 => Some(format!(
                    "were changed outside RustyPalace: there should be {}, and {} are left",
                    tally.rows, found.rows
                )),
                _ => Some(format!(
                    "were changed outside RustyPalace: there should be {}, and there are {}, so \
                     some that were deleted are back",
                    tally.rows, found.rows
                )),
            };
            let what = what.map(|what: String| {
                format!("{} {what}. See `rustypalace encryption check`", title(&part))
            });
            seal.alarm(&part, what);
            if seen.older.contains(&part) || seen.is_older(&part, &tally) {
                settled.older.insert(part.clone());
            }
            if tally.n > 0 {
                settled.tallies.insert(part, tally);
            }
        }
        tx.commit().await?;
        self.remember_tallies(settled);
        Ok(seal.alarms())
    }

    /// Checks again and again, for programs that keep running.
    pub async fn watch_tallies(&self) {
        const PAUSE: Duration = Duration::from_secs(3600);
        while self.bound().is_some() {
            if let Err(e) = self.check_tallies(None).await {
                tracing::warn!("cannot check the palace: {e:#}");
            }
            tokio::time::sleep(PAUSE).await;
        }
    }
}

/// A row that does not open, and so was not written here.
struct Damaged {
    table: &'static str,
    /// The collection of a drawer.
    collection: Option<String>,
    id: String,
    /// The number of a revision.
    seq: Option<i64>,
}

impl Damaged {
    fn name(&self) -> String {
        let table = match self.table {
            "triples" => "facts",
            "revisions" => "earlier versions",
            other => other,
        };
        match &self.collection {
            Some(collection) => format!("{table} of {collection}: {}", self.id),
            None => format!("{table}: {}", self.id),
        }
    }
}

const PART: i64 = 1_000;

impl Store {
    /// Opens every encrypted row, and returns those that do not open.
    async fn damaged(&self, tx: &Transaction<'_>) -> Result<Vec<Damaged>> {
        let seal = self.bound().context("this palace has no tallies")?;
        let mut out = Vec::new();
        for part in self.parts(tx).await? {
            let Some(collection) = part.strip_prefix("drawers:") else { continue };
            let store = self.sibling(collection);
            if !store.exists_in(tx).await? {
                continue;
            }
            let mut after = String::new();
            loop {
                let rows = store.sealed_rows(tx, &after, PART).await?;
                let Some(last) = rows.last() else { break };
                after = last.get(0);
                for row in &rows {
                    let id: String = row.get(0);
                    let place = store.place(&id);
                    let text = seal.reveal_drawer(&place, row.get(1), row.get(2));
                    let vector = row.get::<_, Option<&[u8]>>(3);
                    let vector = vector.map(|v| seal.reveal_vector(&place, v)).transpose();
                    if text.is_err() || vector.is_err() {
                        let collection = Some(collection.to_owned());
                        out.push(Damaged { table: "drawers", collection, id, seq: None });
                    }
                }
            }
        }
        // Everything else is small, or read in parts by its own key.
        let palace = &self.palace_key;
        let mut found = |table, id: String, seq, bad: bool| {
            if bad {
                out.push(Damaged { table, collection: None, id, seq });
            }
        };
        for (table, key) in [
            ("revisions", "seq::text"),
            ("events", "id"),
            ("artifacts", "id"),
            ("entities", "id"),
            ("triples", "id"),
            ("hallways", "id"),
            ("settings", "key"),
        ] {
            // Texts of digits sort by their length first.
            let order = if table == "revisions" { "seq" } else { key };
            let sql = format!(
                "DECLARE part NO SCROLL CURSOR FOR SELECT * FROM rustypalace.{table}
                 WHERE palace = {} ORDER BY {order}",
                crate::pg::quote_literal(palace)
            );
            tx.batch_execute(&sql).await?;
            loop {
                let rows = tx.query(&format!("FETCH {PART} FROM part"), &[]).await?;
                if rows.is_empty() {
                    break;
                }
                for row in &rows {
                    let text = |column: &str| row.get::<_, String>(column);
                    match table {
                        "revisions" => {
                            let bad = self.open_revision(row).is_err();
                            found(table, text("drawer_id"), Some(row.get("seq")), bad);
                        }
                        "events" => {
                            found(table, text("id"), None, logstream::event(self, row).is_err());
                        }
                        "artifacts" => {
                            found(table, text("id"), None, logstream::artifact(self, row).is_err());
                        }
                        "entities" => {
                            let bad = Graph::new(self).open_entity(row).is_err();
                            found(table, text("id"), None, bad);
                        }
                        "triples" => {
                            let bad = Graph::new(self).verify(row).is_err();
                            found(table, text("id"), None, bad);
                        }
                        "hallways" => {
                            let bad = crate::graph::hallway_names(self, row).is_err();
                            found(table, text("id"), None, bad);
                        }
                        _ => {
                            let (key, value) = (text("key"), row.get::<_, Value>("value"));
                            let place = format!("settings/{key}");
                            let bad = !OPEN_SETTINGS.contains(&key.as_str())
                                && seal.reveal_value(&place, &value).is_err();
                            found(table, key, None, bad);
                        }
                    }
                }
            }
            tx.batch_execute("CLOSE part").await?;
        }
        Ok(out)
    }

    /// Everything that is wrong with the stored data of an encrypted palace.
    pub async fn check_encryption(&self) -> Result<Value> {
        ensure!(self.seal.is_some(), "this palace is not encrypted");
        self.needs_bound()?;
        let alarms = self.check_tallies(None).await?;
        let mut conn = self.conn().await?;
        let level = tokio_postgres::IsolationLevel::RepeatableRead;
        let tx = conn.build_transaction().isolation_level(level).start().await?;
        let damaged: Vec<String> = self.damaged(&tx).await?.iter().map(Damaged::name).collect();
        tx.rollback().await?;
        Ok(json!({
            "success": alarms.is_empty() && damaged.is_empty(), "changed": alarms,
            "unreadable_count": damaged.len(),
            "unreadable": damaged.into_iter().take(100).collect::<Vec<_>>(),
        }))
    }

    fn needs_bound(&self) -> Result<()> {
        ensure!(
            self.bound().is_some(),
            "this palace uses the first form of encryption. Run `rustypalace encryption upgrade`"
        );
        Ok(())
    }

    /// Takes the palace as it is now to be right. With `delete`, rows that do not open are deleted
    /// first.
    pub async fn accept(&self, delete: bool) -> Result<Value> {
        ensure!(self.seal.is_some(), "this palace is not encrypted");
        self.needs_bound()?;
        let mut conn = self.conn().await?;
        let tx = conn.transaction().await?;
        self.ledger(&tx).await?;
        let damaged = self.damaged(&tx).await?;
        if !damaged.is_empty() && !delete {
            let names: Vec<String> = damaged.iter().take(10).map(Damaged::name).collect();
            bail!(
                "{} rows were changed outside RustyPalace and cannot be read: {}. Restore them \
                 from a backup, or delete them with --delete-unreadable",
                damaged.len(),
                names.join(", ")
            );
        }
        for row in &damaged {
            self.delete_damaged(&tx, row).await?;
        }
        let tallies = self.tally_all(&tx).await?;
        tx.commit().await?;
        self.accept_tallies(tallies)?;
        self.seal.as_ref().expect("checked above").silence();
        Ok(json!({"success": true, "deleted": damaged.len()}))
    }

    async fn delete_damaged(&self, tx: &Transaction<'_>, row: &Damaged) -> Result<()> {
        let palace = &self.palace_key;
        if let Some(collection) = &row.collection {
            return self.sibling(collection).delete_row(tx, &row.id).await;
        }
        if let Some(seq) = row.seq {
            let sql = "DELETE FROM rustypalace.revisions WHERE palace = $1 AND seq = $2";
            tx.execute(sql, &[palace, &seq]).await?;
            return Ok(());
        }
        if row.table == "entities" {
            let sql = "DELETE FROM rustypalace.triples
                       WHERE palace = $1 AND (subject = $2 OR object = $2)";
            tx.execute(sql, &[palace, &row.id]).await?;
        }
        let key = if row.table == "settings" { "key" } else { "id" };
        let sql = format!("DELETE FROM rustypalace.{} WHERE palace = $1 AND {key} = $2", row.table);
        tx.execute(&sql, &[palace, &row.id]).await?;
        Ok(())
    }

    /// Writes new tallies for the rows that are there.
    async fn tally_all(&self, tx: &Transaction<'_>) -> Result<BTreeMap<String, Tally>> {
        let seen = Seen::load(&self.settings, &self.palace_key);
        let mut out = BTreeMap::new();
        for part in self.parts(tx).await? {
            let mut tally = self.count_part(tx, &part).await?;
            let last = self.tally(tx, &part).await.map_or(0, |t| t.n);
            // Newer than everything that this machine knows of.
            tally.n = last.max(seen.tallies.get(&part).map_or(0, |t| t.n)) + 1;
            self.write_tally(tx, &part, &tally).await?;
            out.insert(part, tally);
        }
        Ok(out)
    }

    fn accept_tallies(&self, tallies: BTreeMap<String, Tally>) -> Result<()> {
        let done = Seen::change(&self.settings, &self.palace_key, |seen| {
            *seen = Seen { tallies, older: BTreeSet::new() };
        });
        done.context("cannot remember the state of the palace on this machine")
    }
}

/// Settings that hold nothing secret, and are needed before the key is.
const OPEN_SETTINGS: &[&str] = &["embedder", "encryption", "replica"];

// ---------------------------------------------------------------- upgrade

impl Store {
    /// Rewrites a palace in the first form of encryption, so that every text is bound to its
    /// place, and starts the tallies. All of it happens in one transaction. The palace must be
    /// opened again afterwards.
    pub async fn upgrade_encryption(&self) -> Result<Value> {
        let old = self.seal.clone().context("this palace is not encrypted")?;
        if old.is_bound() {
            return Ok(json!({"success": true, "note": "this palace is up to date"}));
        }
        // Events from before syncing get their origin now, because they are bound to it.
        logstream::Logstream::new(self, Default::default()).replica().await?;
        let record = self.setting("encryption").await?.context("the record is gone")?;
        let (new, record) = Seal::upgraded(&self.settings, &self.palace_key, &record)?;
        let mut next = self.sibling(&self.settings.collection);
        next.seal = Some(std::sync::Arc::new(new));
        let seal = next.seal.clone().expect("set above");
        let mut conn = self.conn().await?;
        let tx = conn.transaction().await?;
        self.ledger(&tx).await?;
        let palace = &self.palace_key;
        let mut counts: HashMap<&str, usize> = HashMap::new();

        for part in next.parts(&tx).await? {
            let Some(collection) = part.strip_prefix("drawers:") else { continue };
            let (from, to) = (self.sibling(collection), next.sibling(collection));
            if !to.exists_in(&tx).await? {
                continue;
            }
            let mut after = String::new();
            loop {
                let rows = from.sealed_rows(&tx, &after, PART).await?;
                let Some(last) = rows.last() else { break };
                after = last.get(0);
                to.reseal(&tx, &old, &rows).await?;
                *counts.entry("drawers").or_default() += rows.len();
            }
        }

        let sql = "SELECT * FROM rustypalace.revisions WHERE palace = $1 AND seq > $2
                   ORDER BY seq LIMIT $3";
        let mut after = 0_i64;
        loop {
            let rows = tx.query(sql, &[palace, &after, &PART]).await?;
            let Some(last) = rows.last() else { break };
            after = last.get("seq");
            for row in &rows {
                let (id, text, meta) = self.open_revision(row)?;
                let place = Self::revision_place(row.get("collection"), &id);
                let (text, meta) = seal.close_drawer(&place, &text, meta)?;
                let sql = "UPDATE rustypalace.revisions SET document = $2, metadata = $3
                           WHERE seq = $1";
                tx.execute(sql, &[&row.get::<_, i64>("seq"), &text, &meta]).await?;
            }
            *counts.entry("earlier_versions").or_default() += rows.len();
        }
        counts.insert("events", logstream::reseal(self, &next, &tx).await?);
        counts.insert("facts", Graph::new(self).reseal(&next, &tx).await?);
        crate::graph::reseal(self, &next, &tx).await?;
        documents::reseal(self, &next, &tx).await?;

        let sql = "SELECT key, value FROM rustypalace.settings WHERE palace = $1";
        for row in tx.query(sql, &[palace]).await? {
            let (key, value): (String, Value) = (row.get(0), row.get(1));
            if OPEN_SETTINGS.contains(&key.as_str()) || Seal::sealed_part(&value).is_empty() {
                continue;
            }
            let place = format!("settings/{key}");
            let value = seal.close_value(&place, &old.reveal_value(&place, &value)?)?;
            let sql = "UPDATE rustypalace.settings SET value = $3 WHERE palace = $1 AND key = $2";
            tx.execute(sql, &[palace, &key, &value]).await?;
        }
        let sql = "UPDATE rustypalace.settings SET value = $2
                   WHERE palace = $1 AND key = 'encryption'";
        tx.execute(sql, &[palace, &record]).await?;
        let tallies = next.tally_all(&tx).await?;
        tx.commit().await?;
        next.accept_tallies(tallies)?;
        Ok(json!({"success": true, "rewritten": counts}))
    }
}
