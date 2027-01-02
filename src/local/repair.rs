//! Repairs the files of a palace. The drawers themselves are not changed here: what is made again is
//! all made from them, or from what is left of the old files.

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use anyhow::{Context, Result, ensure};
use rusqlite::Connection;

use super::check::{coverage, integrity, skipped};
use super::chroma::{
    Collection, DOCUMENT, Kind, Parts, applied, catch_up, find, put_right, set_applied,
};
use super::index::{Index, Rest, bloat, is_quiet, traces};
use super::sync::{Options, Source, rebuild, update};
use super::{Local, sync};

pub(super) const WORDS: &str = "embedding_fulltext_search";

/// Drops Chroma's index of words, also one that SQLite cannot open any more.
fn drop_words(db: &Connection) -> Result<()> {
    if db.execute_batch(&format!("DROP TABLE {WORDS}")).is_ok() {
        return Ok(());
    }
    db.execute_batch("PRAGMA writable_schema = ON")?;
    db.execute("DELETE FROM sqlite_master WHERE name = ?1", [WORDS])?;
    // Reads the list of tables again. Those that belonged to the index are now like all others.
    db.execute_batch("PRAGMA writable_schema = RESET")?;
    for part in ["data", "idx", "content", "docsize", "config"] {
        db.execute_batch(&format!("DROP TABLE IF EXISTS {WORDS}_{part}"))?;
    }
    Ok(())
}

/// Makes Chroma's index of words from the texts of the drawers. Returns their number.
pub(super) fn make_words(db: &Connection) -> Result<usize> {
    // As Chroma makes it.
    db.execute_batch(&format!(
        "CREATE VIRTUAL TABLE {WORDS} USING fts5(string_value, tokenize='trigram')"
    ))?;
    // The `+` keeps SQLite from looking the key up, and then sorting all texts in a temporary file.
    let sql = format!(
        "INSERT INTO {WORDS} (rowid, string_value) SELECT id, string_value
         FROM embedding_metadata WHERE +key = ?1 AND string_value IS NOT NULL ORDER BY id"
    );
    Ok(db.execute(&sql, [DOCUMENT])?)
}

impl Local {
    /// Makes the indexes of a damaged database again, which loses nothing. Fails, and changes
    /// nothing, when the damage is not only there.
    pub fn repair_database(&self) -> Result<()> {
        self.write(|tx, _| {
            tx.execute_batch("REINDEX")?;
            let (_, rest) = integrity(tx)?;
            ensure!(rest.is_empty(), "the damage is not only in the indexes of the database");
            Ok(())
        })?;
        Ok(())
    }

    /// Makes Chroma's index of words again. Returns the number of texts.
    pub fn repair_words(&self) -> Result<usize> {
        let (count, _) = self.write(|tx, _| {
            drop_words(tx)?;
            make_words(tx)
        })?;
        Ok(count)
    }

    /// While this is on, a vector index that lost drawers can be added to.
    pub fn set_repairing(&self, on: bool) {
        self.repairing.store(on, Ordering::Relaxed);
    }

    /// The names of all collections.
    pub fn collections(&self) -> Result<Vec<String>> {
        let Some((db, _)) = self.chroma()? else { return Ok(vec![]) };
        let mut find = db.prepare("SELECT name FROM collections ORDER BY name")?;
        Ok(find.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?)
    }
}

/// The write in the queue that has the newest vector of each drawer. Whatever the queue has is
/// newer than what the files hold, because Chroma drops the oldest writes first.
fn queued(db: &Connection, parts: &Parts) -> Result<HashMap<String, (i64, Kind)>> {
    let mut find = db.prepare(
        "SELECT seq_id, operation, id, vector IS NOT NULL FROM embeddings_queue
         WHERE topic = ?1 AND COALESCE(encoding, 'FLOAT32') = 'FLOAT32' ORDER BY seq_id",
    )?;
    let (mut rows, mut newest) = (find.query([parts.topic()])?, HashMap::new());
    while let Some(row) = rows.next()? {
        let (number, kind, id) = (row.get(0)?, Kind::of(row.get(1)?)?, row.get::<_, String>(2)?);
        match kind {
            Kind::Delete => drop(newest.remove(&id)),
            // Chroma ignores this for a drawer that it has.
            Kind::Add if newest.contains_key(&id) => {}
            _ if row.get(3)? => drop(newest.insert(id, (number, kind))),
            _ => {}
        }
    }
    Ok(newest)
}

impl Collection {
    /// Carries out the writes that Chroma's tables passed over because the number of the last
    /// write was wrong. Returns how many there were.
    pub fn repair_numbers(&self) -> Result<i64> {
        let (count, _) = self.local.write(|tx, lists| {
            let Some(parts) = find(tx, self.name(), lists)? else { return Ok(0) };
            let count = match skipped(tx, &parts)? {
                Some((first, count)) => {
                    // To carry out all that followed once more ends in the same state.
                    set_applied(tx, &parts.table, first - 1)?;
                    catch_up(tx, &parts)?;
                    count
                }
                None => 0,
            };
            if put_right(tx, &parts)? {
                catch_up(tx, &parts)?;
            }
            Ok(count)
        })?;
        Ok(count)
    }

    /// Brings back the vectors that are still in Chroma's queue or in its files. With `again`, the
    /// index is made again even if it looks right. Returns whether something was done, and the
    /// drawers whose vectors are lost.
    pub fn repair_index(&self, again: bool) -> Result<(bool, Vec<String>)> {
        let local = &self.local;
        let turn = local.turn()?;
        let _writing = turn.write_all()?;
        let Some((db, lists)) = local.chroma()? else { return Ok((false, vec![])) };
        let Some(parts) = find(&db, self.name(), lists)? else { return Ok((false, vec![])) };
        let (options, to) = (Options::read(&db, &parts)?, applied(&db, &parts.table)?);
        let folder = local.folder.join(&parts.vectors);
        sync::bring_back(local, &parts, &folder)?;
        let before = traces(&folder);
        let mut slot = None;
        Index::refresh(&mut slot, &db, &parts, &local.folder)?;
        let mut state = {
            let index = slot.take().context("the vector index is not open")?;
            coverage(&db, &parts, &index, &local.folder)?
        };
        let sound =
            state.broken.is_none() && state.extra == 0 && bloat(&folder).is_none() && !again;
        let wrong = applied(&db, &parts.vectors)? > to;
        if sound && state.missing.is_empty() {
            if wrong {
                set_applied(&db, &parts.vectors, to)?;
            }
            return Ok((wrong, vec![]));
        }
        ensure!(
            is_quiet(&folder, &before),
            "another program is writing the vector index of {}. Stop it, and run this again",
            self.name()
        );
        let queue = queued(&db, &parts)?;
        if sound {
            // The files are right, but do not have all that they say they have.
            let first = state.missing.iter().filter_map(|id| queue.get(id)).map(|(n, _)| *n).min();
            if first.is_none() && !wrong {
                return Ok((false, state.missing));
            }
            set_applied(&db, &parts.vectors, first.map_or(to, |first| first - 1))?;
            drop(db);
            update(local, &parts, &options, to, None)?;
            state.missing.retain(|id| !queue.contains_key(id));
            return Ok((true, state.missing));
        }
        let rest = Rest::open(&db, &parts, &folder, options.neighbours)
            .and_then(|rest| Ok((rest.places()?, rest)));
        let (places, rest) = match rest {
            Ok((places, rest)) => (places, Some(rest)),
            Err(e) => {
                tracing::debug!("nothing is left of the old index: {e:#}");
                (HashMap::new(), None)
            }
        };
        let (mut vectors, mut lost) = (Vec::new(), Vec::new());
        {
            let sql = "SELECT embedding_id FROM embeddings WHERE +segment_id = ?1 ORDER BY id";
            let mut find = db.prepare(sql)?;
            let mut rows = find.query([&parts.table])?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let source = match (queue.get(&id), places.get(&id)) {
                    (Some((_, Kind::Add)), Some(place)) => Source::Files(*place),
                    (Some((number, _)), _) => Source::Queue(*number),
                    (None, Some(place)) => Source::Files(*place),
                    (None, None) => {
                        lost.push(id);
                        continue;
                    }
                };
                vectors.push((id, source));
            }
        }
        rebuild(local, db, &parts, &options, &vectors, rest.as_ref(), to)?;
        Ok((true, lost))
    }

    /// Whether so many writes wait for the vector index that MemPalace would not search it.
    pub fn index_lags(&self) -> Result<bool> {
        sync::lags(&self.local, self.name())
    }

    /// Puts every waiting write into the vector index.
    pub fn finish_index(&self) -> Result<()> {
        let turn = self.local.turn()?;
        sync::finish(&self.local, self.name(), &turn)
    }
}
