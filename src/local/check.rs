//! Looks for damage in a palace in files: in Chroma's database, in its index of words, and in the
//! vector indexes. Nothing is changed.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rusqlite::{Connection, OpenFlags};
use serde_json::{Map, Value, json};

use super::chroma::{Collection, DOCUMENT, Parts, applied, check_version, find, impossible};
use super::index::{Index, bloat, is_quiet, traces};
use super::{Local, MODELS, SETTINGS};
use crate::encoding::mend;

/// How long to wait until nobody writes the files of an index any more.
const PATIENCE: Duration = Duration::from_secs(60);

/// Fewer vectors of deleted drawers than this are not worth a word.
const DEAD: usize = 1_000;

/// Something that is wrong with a palace.
#[derive(Debug, PartialEq)]
pub struct Problem {
    /// The collection or the file that it is about.
    pub part: String,
    pub what: String,
    pub fix: Fix,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fix {
    /// `repair` can deal with it.
    Repair,
    /// A database is damaged. `repair` saves what can still be read, and a backup has all of it.
    Salvage,
    /// It has to come from a backup.
    Restore,
    /// The problem itself says what to do.
    Told,
}

impl Problem {
    pub fn new(part: &str, what: impl Into<String>, fix: Fix) -> Self {
        Self { part: part.to_owned(), what: what.into(), fix }
    }

    pub fn to_json(&self) -> Value {
        let mut out = json!({"part": self.part, "problem": self.what});
        let fix = match self.fix {
            Fix::Told => return out,
            Fix::Repair => "run `rustypalace repair`",
            Fix::Salvage => {
                "bring back a backup with `rustypalace restore`, or save what can still be read \
                 with `rustypalace repair`"
            }
            Fix::Restore => "bring back a backup with `rustypalace restore`",
        };
        out["fix"] = fix.into();
        out
    }
}

/// The texts of a collection that were read with the wrong encoding.
#[derive(Default)]
pub struct Garbled {
    /// The drawers whose text `repair` can read again.
    pub ids: Vec<String>,
    /// How many texts hold null bytes.
    pub nulls: usize,
    /// How many of those are not UTF-16.
    pub others: usize,
}

impl Garbled {
    pub fn add(&mut self, id: String, text: &str) {
        let (null, mended) = (text.contains('\0'), mend(text).is_some());
        self.nulls += usize::from(null);
        self.others += usize::from(null && !mended);
        self.ids.extend(mended.then_some(id));
    }

    pub fn report(&self, name: &str, health: &mut Health) {
        if let [first, ..] = self.ids.as_slice() {
            let what = format!(
                "{} texts are UTF-16 that was read with the wrong encoding, such as that of {first}",
                self.ids.len()
            );
            health.problems.push(Problem::new(name, what, Fix::Repair));
        }
        if self.others > 0 {
            health.notes.push(format!(
                "{} texts of {name} hold null bytes, but are not UTF-16. `repair` leaves them as \
                 they are",
                self.others
            ));
        }
    }
}

/// What a check found.
#[derive(Default)]
pub struct Health {
    pub problems: Vec<Problem>,
    /// What the user should know, but need not act on.
    pub notes: Vec<String>,
    /// The state of each collection.
    pub collections: Map<String, Value>,
}

/// How the vectors of a collection match its drawers.
pub struct Coverage {
    pub rows: usize,
    /// The drawers without a vector.
    pub missing: Vec<String>,
    /// How many vectors belong to no drawer. Chroma fails when a search finds one of them.
    pub extra: usize,
    /// Why the files of the index cannot be used.
    pub broken: Option<String>,
}

pub fn coverage(db: &Connection, parts: &Parts, index: &Index, folder: &Path) -> Result<Coverage> {
    let labels = index.labels()?;
    let mut find = db.prepare("SELECT embedding_id FROM embeddings WHERE segment_id = ?1")?;
    let (mut rows, mut count, mut missing) = (find.query([&parts.table])?, 0, Vec::new());
    while let Some(row) = rows.next()? {
        let id = row.get_ref(0)?.as_str()?;
        count += 1;
        if !index.has(id, &labels) {
            missing.push(id.to_owned());
        }
    }
    let broken = index.broken().map(str::to_owned);
    let broken = broken.or_else(|| index.closed_to_chroma(&folder.join(&parts.vectors)));
    let extra = index.len().saturating_sub(count - missing.len());
    Ok(Coverage { rows: count, missing, extra, broken })
}

/// Writes that the queue holds and that the table says it has, although it does not: the first of
/// them, and how many. This happens when the number of the last write is wrong.
pub fn skipped(db: &Connection, parts: &Parts) -> Result<Option<(i64, i64)>> {
    // A row has the number of the last write that changed it.
    let sql = "WITH newest AS (
                   SELECT id, max(seq_id) AS seq, operation FROM embeddings_queue
                   WHERE topic = ?1 AND seq_id <= ?3 GROUP BY id)
               SELECT min(n.seq), count(*) FROM newest n
               LEFT JOIN embeddings e ON e.segment_id = ?2 AND e.embedding_id = n.id
               WHERE CASE n.operation WHEN 3 THEN e.id IS NOT NULL WHEN 0 THEN e.id IS NULL
                     WHEN 2 THEN e.id IS NULL ELSE 0 END
                  OR (n.operation IN (1, 2) AND typeof(e.seq_id) = 'integer'
                      AND e.seq_id < n.seq)";
    let done = applied(db, &parts.table)?;
    let found: (Option<i64>, i64) =
        db.query_row(sql, (parts.topic(), &parts.table, done), |r| Ok((r.get(0)?, r.get(1)?)))?;
    Ok(found.0.map(|first| (first, found.1)))
}

/// How many texts the index of words lacks, and how many it has that no drawer has.
pub fn words(db: &Connection) -> Result<(i64, i64)> {
    let missing = "SELECT count(*) FROM embedding_metadata m WHERE m.key = ?1
                   AND m.string_value IS NOT NULL AND NOT EXISTS (
                       SELECT 1 FROM embedding_fulltext_search_content c
                       WHERE c.id = m.id AND c.c0 = m.string_value)";
    let extra = "SELECT count(*) FROM embedding_fulltext_search_content c WHERE NOT EXISTS (
                     SELECT 1 FROM embedding_metadata m WHERE m.id = c.id AND m.key = ?1)";
    Ok((
        db.query_row(missing, [DOCUMENT], |r| r.get(0))?,
        db.query_row(extra, [DOCUMENT], |r| r.get(0))?,
    ))
}

/// The texts of each collection that were read with the wrong encoding.
fn garbled(db: &Connection) -> Result<BTreeMap<String, Garbled>> {
    let sql = "SELECT c.name, e.embedding_id, m.string_value FROM embedding_metadata m
               JOIN embeddings e ON e.id = m.id JOIN segments s ON s.id = e.segment_id
               JOIN collections c ON c.id = s.collection
               WHERE m.key = ?1 AND m.string_value IS NOT NULL AND is_suspect(m.string_value)
                   AND c.name <> 'mempalace_assets'";
    let (mut find, mut out) = (db.prepare(sql)?, BTreeMap::<String, Garbled>::new());
    let mut rows = find.query([DOCUMENT])?;
    while let Some(row) = rows.next()? {
        out.entry(row.get(0)?).or_default().add(row.get(1)?, row.get_ref(2)?.as_str()?);
    }
    Ok(out)
}

/// What SQLite itself finds wrong with a database: with the index of words, and with the rest.
pub fn integrity(db: &Connection) -> Result<(Vec<String>, Vec<String>)> {
    let (mut words, mut rest) = (Vec::new(), Vec::new());
    let mut look = || -> Result<()> {
        let mut find = db.prepare("PRAGMA quick_check(100)")?;
        let mut rows = find.query([])?;
        while let Some(row) = rows.next()? {
            for line in row.get::<_, String>(0)?.lines().filter(|l| !l.is_empty() && *l != "ok") {
                if line.starts_with("***") {
                    continue; // Only names the database.
                }
                match line.contains("fulltext_search") || line.to_lowercase().contains("fts5") {
                    true => words.push(line.to_owned()),
                    false => rest.push(line.to_owned()),
                }
            }
        }
        Ok(())
    };
    match look() {
        // Too damaged for SQLite to say more.
        Err(e) if is_damage(&e) => rest.push(e.root_cause().to_string()),
        done => done?,
    }
    Ok((words, rest))
}

/// Whether SQLite says that a file is damaged, and not only busy or out of reach.
pub fn is_damage(error: &anyhow::Error) -> bool {
    use rusqlite::ErrorCode::{DatabaseCorrupt, NotADatabase};
    let code = error.downcast_ref::<rusqlite::Error>().and_then(|e| e.sqlite_error_code());
    matches!(code, Some(NotADatabase | DatabaseCorrupt))
}

/// Opens a database that is only read.
pub fn read_only(path: &Path) -> Result<Connection> {
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let db = Connection::open_with_flags(path, flags)
        .with_context(|| format!("cannot open {}", path.display()))?;
    db.busy_timeout(Duration::from_secs(30))?;
    db.execute_batch("PRAGMA query_only = ON")?;
    Ok(db)
}

fn first(lines: &[String]) -> String {
    match lines {
        [] => String::new(),
        [one] => one.clone(),
        [one, more @ ..] => format!("{one}, and {} more", more.len()),
    }
}

impl Local {
    /// The texts of each collection that were read with the wrong encoding.
    pub fn garbled(&self) -> Result<BTreeMap<String, Garbled>> {
        self.chroma()?.map_or(Ok(BTreeMap::new()), |(db, _)| garbled(&db))
    }

    /// The databases beside Chroma's, and the other files that belong to the palace.
    pub fn side_files(&self) -> (Vec<PathBuf>, Vec<PathBuf>) {
        let databases = vec![
            self.facts_file(),
            self.folder.join(super::log::FILE),
            self.beside("hallways.sqlite3"),
        ];
        let others = vec![
            self.folder.join(SETTINGS),
            self.folder.join(MODELS),
            self.beside("tunnels.json"),
            self.beside("hallways.json"),
        ];
        let there = |all: Vec<PathBuf>| all.into_iter().filter(|p| p.is_file()).collect();
        (there(databases), there(others))
    }

    pub fn check(&self) -> Result<Health> {
        let mut health = Health::default();
        if let Err(e) = self.check_chroma(&mut health) {
            let what = format!("cannot be read: {e:#}");
            health.problems.push(Problem::new(super::chroma::FILE, what, Fix::Salvage));
        }
        let (databases, others) = self.side_files();
        let name =
            |path: &Path| path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        for path in databases {
            let found = read_only(&path).and_then(|db| {
                let (words, rest) = integrity(&db)?;
                Ok([words, rest].concat())
            });
            let (what, fix) = match found {
                Ok(lines) if lines.is_empty() => continue,
                Ok(lines) => (format!("is damaged: {}", first(&lines)), Fix::Salvage),
                Err(e) => (format!("cannot be read: {e:#}"), Fix::Restore),
            };
            health.problems.push(Problem::new(&name(&path), what, fix));
        }
        for path in others {
            let read = std::fs::read(&path).map_err(anyhow::Error::from).and_then(|bytes| {
                let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
                Ok(serde_json::from_slice::<Value>(bytes)?)
            });
            if let Err(e) = read {
                let what = format!("cannot be read: {e:#}");
                health.problems.push(Problem::new(&name(&path), what, Fix::Restore));
            }
        }
        Ok(health)
    }

    fn check_chroma(&self, health: &mut Health) -> Result<()> {
        let path = self.database();
        if path.metadata().map_or(0, |m| m.len()) == 0 {
            health.notes.push("nothing is stored here yet".into());
            return Ok(());
        }
        let (broken_words, rest) = integrity(&read_only(&path)?)?;
        if !rest.is_empty() {
            let what = format!("is damaged: {}", first(&rest));
            health.problems.push(Problem::new(super::chroma::FILE, what, Fix::Salvage));
            // Whatever else shows is likely to come from that.
            return Ok(());
        }
        if let Err(e) = check_version(&read_only(&path)?) {
            health.problems.push(Problem::new(super::chroma::FILE, format!("{e:#}"), Fix::Told));
            return Ok(());
        }
        let (db, lists) = self.chroma()?.context("the palace is gone")?;
        let garbled = garbled(&db)?;
        garbled.iter().for_each(|(name, texts)| texts.report(name, health));
        let nulls: usize = garbled.values().map(|texts| texts.nulls).sum();
        let words = match broken_words.as_slice() {
            [] => words(&db).map(|(missing, extra)| match (missing, extra) {
                (0, 0) => None,
                (0, extra) => Some(format!("holds {extra} texts that no drawer has")),
                (missing, _) => Some(format!("lacks the texts of {missing} drawers")),
            }),
            lines if nulls > 0 => Ok(Some(format!(
                "does not match the texts, which need not be damage: Chroma stops at the first \
                 null byte of a text, and {nulls} texts have some ({})",
                first(lines)
            ))),
            lines => Ok(Some(format!("is damaged: {}", first(lines)))),
        };
        if let Some(what) = words.unwrap_or_else(|e| Some(format!("cannot be read: {e:#}"))) {
            health.problems.push(Problem::new("word index", what, Fix::Repair));
        }
        let names: Vec<String> = db
            .prepare("SELECT name FROM collections ORDER BY name")?
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        for name in names {
            let Some(parts) = find(&db, &name, lists)? else { continue };
            self.check_in_peace(&db, &name, &parts, health)?;
        }
        Ok(())
    }

    /// Checks a collection, and looks again when a program wrote its index meanwhile. Without
    /// that, a sound index would pass for a damaged one whenever MemPalace writes.
    fn check_in_peace(
        &self,
        db: &Connection,
        name: &str,
        parts: &Parts,
        health: &mut Health,
    ) -> Result<()> {
        let folder = self.folder.join(&parts.vectors);
        let start = Instant::now();
        let mut found = loop {
            let before = traces(&folder);
            let mut found = Health::default();
            // All that is read shows the database as it is at one moment.
            db.execute_batch("BEGIN")?;
            if let Err(e) = self.check_collection(db, name, parts, &mut found) {
                let what = format!("cannot be read: {e:#}");
                found.problems.push(Problem::new(name, what, Fix::Restore));
            }
            db.execute_batch("COMMIT")?;
            if found.problems.is_empty() {
                break found;
            }
            if is_quiet(&folder, &before) {
                break found;
            }
            if start.elapsed() > PATIENCE {
                let what = "another program is writing the vector index all the time, so it could \
                            not be checked. Look again when that program is done";
                found.problems = vec![Problem::new(name, what, Fix::Told)];
                break found;
            }
        };
        health.problems.append(&mut found.problems);
        health.notes.append(&mut found.notes);
        health.collections.append(&mut found.collections);
        Ok(())
    }

    fn check_collection(
        &self,
        db: &Connection,
        name: &str,
        parts: &Parts,
        health: &mut Health,
    ) -> Result<()> {
        let mut found = |what: String| {
            health.problems.push(Problem::new(name, what, Fix::Repair));
        };
        if let Some((_, lost)) = skipped(db, parts)? {
            found(format!(
                "{lost} writes are in Chroma's queue but not among the drawers, because the \
                 number of the last write is wrong"
            ));
        }
        let (table, vectors) = (applied(db, &parts.table)?, applied(db, &parts.vectors)?);
        if let Some(number) = impossible(db, parts)? {
            found(format!(
                "the number of the last write is {number}, which no write has. MemPalace would \
                 ignore what is written from now on"
            ));
        }
        let waiting: i64 = db.query_row(
            "SELECT count(*) FROM embeddings_queue WHERE topic = ?1 AND seq_id > ?2",
            (parts.topic(), vectors),
            |r| r.get(0),
        )?;
        let mut slot = None;
        Index::refresh(&mut slot, db, parts, &self.folder)?;
        let index = slot.context("the vector index is not open")?;
        let coverage = coverage(db, parts, &index, &self.folder)?;
        let (rows, missing) = (coverage.rows, coverage.missing.len());
        if missing > 0 {
            let why = match &coverage.broken {
                Some(why) => format!(": Chroma's vector index cannot be read ({why})"),
                None if index.saved() == 0 && vectors > 0 => {
                    ": Chroma's vector index is gone".into()
                }
                None => String::new(),
            };
            found(format!("{missing} of {rows} drawers have no vector{why}"));
        } else if let Some(why) = &coverage.broken {
            found(format!("Chroma's vector index cannot be read ({why})"));
        } else if coverage.extra > 0 {
            found(format!("the vector index still has {} drawers that are gone", coverage.extra));
        } else if vectors > table {
            found("the vector index says that it has writes which were never made".into());
        }
        let folder = self.folder.join(&parts.vectors);
        if let Some(bytes) = bloat(&folder) {
            found(format!(
                "a fault of older versions of Chroma made a file of the vector index far too \
                 large: {} MB",
                bytes >> 20
            ));
        }
        let (live, dead) = (index.saved(), index.dead());
        if dead > DEAD && dead > live / 4 {
            health.notes.push(format!(
                "{dead} of the {} vectors in the index of {name} belong to drawers that were \
                 deleted, and still take up disk and memory. New drawers take their places. \
                 `rustypalace repair --rebuild --yes` removes them at once",
                live + dead
            ));
        }
        health.collections.insert(
            name.to_owned(),
            json!({
                "rows": rows, "with_vectors": rows - missing, "in_vector_index": live, "deleted_in_index": dead,
                "writes_waiting": waiting, "index_folder": parts.vectors,
            }),
        );
        Ok(())
    }
}

impl Collection {
    /// Which of these drawers have no vector. For `None`, all of them are looked at.
    pub fn without_vectors(&self, only: Option<&HashSet<String>>) -> Result<Vec<String>> {
        let Some((db, lists)) = self.local.chroma()? else { return Ok(vec![]) };
        let Some(parts) = find(&db, self.name(), lists)? else { return Ok(vec![]) };
        let mut slot = None;
        Index::refresh(&mut slot, &db, &parts, &self.local.folder)?;
        let index = slot.context("the vector index is not open")?;
        let mut missing = coverage(&db, &parts, &index, &self.local.folder)?.missing;
        missing.retain(|id| only.is_none_or(|only| only.contains(id)));
        Ok(missing)
    }
}

impl Local {
    /// What is wrong with the vector index of a collection, if drawers are missed because of it.
    pub fn index_problem(&self, name: &str) -> Result<Option<String>> {
        let Some((db, lists)) = self.chroma()? else { return Ok(None) };
        let Some(parts) = find(&db, name, lists)? else { return Ok(None) };
        db.execute_batch("BEGIN")?;
        let mut slot = None;
        Index::refresh(&mut slot, &db, &parts, &self.folder)?;
        Ok(slot.and_then(|index| index.problem()))
    }
}
