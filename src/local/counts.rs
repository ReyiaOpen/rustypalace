//! Counts of drawers by wing and room for a palace in Chroma.
//!
//! To count them reads a part of every drawer, which takes minutes in a palace of millions. So the
//! counts are kept in a database of their own, and each write of this program changes them by what
//! it changed. Chroma's own database gets no new tables or triggers, because MemPalace uses it too.
//!
//! The counts name the last write that they include. When another program wrote since, that is not
//! the last one of Chroma's tables, and the drawers are counted again.

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior};

use super::Local;
use super::chroma::{BOOKKEEPING, Collection, Parts, applied, field};
use super::facts::shared;
use super::filter::Params;

/// `upto` is the highest row that is counted so far. Changes to later rows are left out, because
/// the count comes to them.
const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS counted (
    segment TEXT PRIMARY KEY, upto INTEGER NOT NULL, seen INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS counts (
    segment TEXT NOT NULL, wing TEXT NOT NULL, room TEXT NOT NULL,
    n INTEGER NOT NULL, entries INTEGER NOT NULL,
    PRIMARY KEY (segment, wing, room)) WITHOUT ROWID;";

/// What the open transaction on Chroma's database changes. Each connection has its own.
pub const PENDING: &str = "
CREATE TEMP TABLE begun (segment TEXT PRIMARY KEY, seen INTEGER NOT NULL);
CREATE TEMP TABLE moved (
    segment TEXT NOT NULL, id INTEGER NOT NULL, wing TEXT NOT NULL, room TEXT NOT NULL,
    n INTEGER NOT NULL, entries INTEGER NOT NULL);";

const ADD: &str = "INSERT INTO counts VALUES (?1, ?2, ?3, ?4, ?5)
    ON CONFLICT DO UPDATE SET n = n + excluded.n, entries = entries + excluded.entries";

/// How many rows are counted at a time. Writes wait meanwhile.
const PART: i64 = 10_000;
/// Every drawer is counted.
const ALL: i64 = i64::MAX;
/// How often a count begins again because another program wrote.
const TRIES: usize = 3;

/// Drawers and entries by wing and room. A long entry is several drawers.
pub type Tally = BTreeMap<(String, String), (i64, i64)>;

/// The keys on which the counts depend.
pub const KEYS: [&str; 6] =
    ["wing", "room", "parent_drawer_id", "chunk_index", "ingest_mode", "is_sentinel"];

/// The wing and room of drawer `e`, and whether it is the first of an entry.
fn columns(p: &mut Params) -> String {
    let mut named = |key| format!("COALESCE(NULLIF({}, ''), 'unknown') AS {key}", field(key, p));
    let (wing, room) = (named("wing"), named("room"));
    format!(
        "{wing}, {room},
         (NOT EXISTS (SELECT 1 FROM embedding_metadata m WHERE m.id = e.id AND m.key = 'parent_drawer_id')
          OR EXISTS (SELECT 1 FROM embedding_metadata m WHERE m.id = e.id AND m.key = 'chunk_index'
                     AND (m.int_value = 0 OR m.float_value = 0))) AS entry"
    )
}

/// Notes that the drawer in `row` comes, or goes with `sign` -1, as it is at this moment.
pub fn note(db: &Connection, segment: &str, row: i64, sign: i64) -> Result<()> {
    let mut p = Params::default();
    let columns = columns(&mut p);
    let (segment, row, sign) = (p.push(segment.to_owned()), p.push(row), p.push(sign));
    let sql = format!(
        "INSERT INTO moved SELECT {segment}, {row}, wing, room, {sign}, {sign} * entry FROM (
             SELECT {columns} FROM (SELECT {row} AS id) e WHERE NOT {BOOKKEEPING})"
    );
    db.prepare_cached(&sql)?.execute(p.refs())?;
    Ok(())
}

impl Local {
    /// The database with the counts, which stays open in `slot`.
    fn open_counts<'a>(&self, slot: &'a mut Option<Connection>) -> Result<&'a mut Connection> {
        if slot.is_none() {
            let path = self.folder.join(".mempalace/rustypalace-counts.sqlite3");
            let db = shared(&path, SCHEMA)?;
            // If a power failure undoes the last changes, the drawers are counted again.
            db.execute_batch("PRAGMA synchronous = NORMAL")?;
            *slot = Some(db);
        }
        slot.as_mut().context("the counts were just opened")
    }

    /// Ends a transaction on Chroma's database, and changes the counts by what it changed. No
    /// failure of the counts stops a write: they then are out of date, which shows.
    pub(super) fn commit(&self, tx: Transaction<'_>) -> Result<()> {
        let begun: bool = tx.query_row("SELECT EXISTS (SELECT 1 FROM begun)", [], |r| r.get(0))?;
        if !begun {
            return Ok(tx.commit()?);
        }
        let told = |e: &anyhow::Error| tracing::debug!("the drawers are not counted: {e:#}");
        let mut slot = self.kept_counts.lock().unwrap_or_else(|e| e.into_inner());
        // Held until Chroma's tables have the change too, so that no count sees one without the
        // other.
        let change = self.open_counts(&mut slot).and_then(|counts| carry(&tx, counts));
        let change = change.inspect_err(told).ok();
        tx.execute_batch("DELETE FROM begun; DELETE FROM moved;")?;
        tx.commit()?;
        if let Some(change) = change {
            let _ = change.commit().inspect_err(|e| tracing::debug!("the counts are old: {e}"));
        }
        Ok(())
    }

    /// Forgets the counts, after the drawers were changed in another way than by writes.
    pub(super) fn forget_counts(&self) -> Result<()> {
        let mut slot = self.kept_counts.lock().unwrap_or_else(|e| e.into_inner());
        self.open_counts(&mut slot)?.execute_batch("DELETE FROM counted")?;
        Ok(())
    }
}

/// Brings the counts from the last write before `tx` to the last one in it.
fn carry<'a>(tx: &Connection, counts: &'a mut Connection) -> Result<Transaction<'a>> {
    let change = counts.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let mut begun = tx.prepare("SELECT segment, seen FROM begun")?;
    let mut rows = begun.query([])?;
    while let Some(row) = rows.next()? {
        let (segment, seen): (String, i64) = (row.get(0)?, row.get(1)?);
        let sql = "UPDATE counted SET seen = ?3 WHERE segment = ?1 AND seen = ?2 RETURNING upto";
        let now = applied(tx, &segment)?;
        let upto: Option<i64> =
            change.query_row(sql, (&segment, seen, now), |r| r.get(0)).optional()?;
        let Some(upto) = upto else { continue };
        let mut moved = tx.prepare(
            "SELECT segment, wing, room, sum(n), sum(entries) FROM moved
             WHERE segment = ?1 AND id <= ?2 GROUP BY 2, 3 HAVING sum(n) <> 0 OR sum(entries) <> 0",
        )?;
        add(&change, &mut moved, (&segment, upto))?;
    }
    Ok(change)
}

/// Adds the rows that a statement returns to the counts.
fn add(
    change: &Connection,
    find: &mut rusqlite::Statement<'_>,
    args: impl rusqlite::Params,
) -> Result<()> {
    let (mut rows, mut insert) = (find.query(args)?, change.prepare(ADD)?);
    while let Some(row) = rows.next()? {
        let (segment, wing, room): (String, String, String) =
            (row.get(0)?, row.get(1)?, row.get(2)?);
        insert.execute((segment, wing, room, row.get::<_, i64>(3)?, row.get::<_, i64>(4)?))?;
    }
    Ok(())
}

/// Counts the next rows. Returns whether all are counted now, or `None` when the count began
/// again.
fn step(counts: &mut Connection, db: &Connection, parts: &Parts) -> Result<Option<bool>> {
    let segment = &parts.table;
    let change = counts.transaction_with_behavior(TransactionBehavior::Immediate)?;
    // No write ends from here on, so what Chroma's tables hold fits the counts.
    let read = db.unchecked_transaction()?;
    let last = applied(&read, segment)?;
    let sql = "SELECT upto, seen FROM counted WHERE segment = ?1";
    let state: Option<(i64, i64)> =
        change.query_row(sql, [segment], |r| Ok((r.get(0)?, r.get(1)?))).optional()?;
    let Some((upto, _)) = state.filter(|(_, seen)| *seen == last) else {
        change.execute("DELETE FROM counts WHERE segment = ?1", [segment])?;
        change.execute("INSERT OR REPLACE INTO counted VALUES (?1, 0, ?2)", (segment, last))?;
        change.commit()?;
        return Ok(None);
    };
    if upto == ALL {
        return Ok(Some(true));
    }
    let sql = "SELECT max(id) FROM (SELECT id FROM embeddings WHERE id > ?1 ORDER BY id LIMIT ?2)";
    let next: Option<i64> = read.query_row(sql, (upto, PART), |r| r.get(0))?;
    if let Some(next) = next {
        let mut p = Params::default();
        let columns = columns(&mut p);
        let (segment, from, to) = (p.push(segment.clone()), p.push(upto), p.push(next));
        // By number, and not by the index on the ids, which would be read whole each time.
        let sql = format!(
            "SELECT {segment}, wing, room, count(*), sum(entry) FROM (
                 SELECT {columns} FROM embeddings e NOT INDEXED
                 WHERE e.id > {from} AND e.id <= {to} AND e.segment_id = {segment}
                     AND NOT {BOOKKEEPING}) GROUP BY 2, 3"
        );
        add(&change, &mut read.prepare(&sql)?, p.refs())?;
    }
    let sql = "UPDATE counted SET upto = ?2 WHERE segment = ?1";
    change.execute(sql, (segment, next.unwrap_or(ALL)))?;
    change.commit()?;
    Ok(Some(next.is_none()))
}

impl Collection {
    /// How many drawers and entries each room has. `None` when other programs write so often that
    /// a count is never done.
    pub fn tally(&self) -> Result<Option<Tally>> {
        ensure!(self.holds_drawers(), "only drawers are counted");
        let Some(r) = self.read()? else { return Ok(Some(Tally::new())) };
        let parts = r.parts;
        drop(r.db);
        let Some((db, _)) = self.local.chroma()? else { return Ok(Some(Tally::new())) };
        // A write can need the whole file while it waits for the counts.
        db.busy_timeout(Duration::from_secs(5))?;
        let mut begun = 0;
        loop {
            // Let go of after each part, so that writes get their turn.
            let mut slot = self.local.kept_counts.lock().unwrap_or_else(|e| e.into_inner());
            let counts = self.local.open_counts(&mut slot)?;
            if let Some(tally) = kept(&*counts.transaction()?, &db, &parts)? {
                return Ok(Some(tally));
            }
            match step(counts, &db, &parts)? {
                None if begun == TRIES => return Ok(None),
                None => begun += 1,
                Some(_) => {}
            }
        }
    }
}

/// The counts, if they are done and include the last write.
fn kept(counts: &Connection, db: &Connection, parts: &Parts) -> Result<Option<Tally>> {
    let last = applied(db, &parts.table)?;
    let sql =
        "SELECT EXISTS (SELECT 1 FROM counted WHERE segment = ?1 AND upto = ?2 AND seen = ?3)";
    if !counts.query_row(sql, (&parts.table, ALL, last), |r| r.get::<_, bool>(0))? {
        return Ok(None);
    }
    let sql = "SELECT wing, room, n, entries FROM counts WHERE segment = ?1 AND n > 0";
    let mut find = counts.prepare(sql)?;
    let rows =
        find.query_map([&parts.table], |r| Ok(((r.get(0)?, r.get(1)?), (r.get(2)?, r.get(3)?))))?;
    Ok(Some(rows.collect::<rusqlite::Result<_>>()?))
}
