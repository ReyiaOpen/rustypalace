//! Copies a palace in files, and brings it back.
//!
//! A database is only copied and replaced through SQLite. Another program may be using it, and
//! SQLite's own way keeps to its locks.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use rusqlite::backup::{Backup, StepResult};
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;

use super::check::{integrity, is_damage, read_only};
use super::chroma::FILE;
use super::lock::FileLock;
use super::salvage::open_damaged;
use super::{Local, documents, facts, index, log, replace, sync};
use crate::backup::{Contents, private};

/// The parts of a backup: what was in the palace's folder, and what was beside it.
const PALACE: &str = "palace";
const BESIDE: &str = "beside";
const FACTS: &str = facts::FILE;
const LOG: &str = log::FILE;
const HALLWAYS: &str = "hallways.sqlite3";
const OLD_HALLWAYS: &str = "hallways.json";
const TUNNELS: &str = "tunnels.json";
const REVISIONS: &str = "drawer_revisions.jsonl";

/// Files of a palace that no backup has. The first names this copy for syncing, and two palaces
/// with one name would lose messages. The second can hold keys.
const LEFT_OUT: [&str; 2] = ["replica.json", "peers.json"];

fn is_database(name: &str) -> bool {
    [".sqlite3", ".sqlite", ".db"].iter().any(|end| name.ends_with(end))
}

/// Whether a file only exists while something is written.
fn is_passing(name: &str) -> bool {
    name.starts_with('.')
        || ["-wal", "-shm", "-journal", ".lock", ".part", ".tmp"].iter().any(|e| name.ends_with(e))
}

/// Copies one database into another, whatever that one held.
fn transfer(from: &Connection, to: &mut Connection) -> Result<()> {
    let copy = Backup::new(from, to)?;
    let mut patience = 600;
    loop {
        match copy.step(-1)? {
            StepResult::Done => return Ok(()),
            _ if patience > 0 => {
                patience -= 1;
                std::thread::sleep(Duration::from_millis(100));
            }
            _ => anyhow::bail!("another program keeps the database busy"),
        }
    }
}

/// Copies a database to a file that does not exist yet, or that is replaced.
fn copy_database(from: &Path, to: &Path) -> Result<()> {
    let copy = || -> Result<()> {
        let source = open_damaged(from)?;
        let mut target = Connection::open(to)?;
        target.busy_timeout(Duration::from_secs(30))?;
        transfer(&source, &mut target)?;
        // Without this the copy could need other files beside it, also to be read.
        let _ = target.execute_batch("PRAGMA journal_mode = DELETE");
        target.close().map_err(|(_, e)| e)?;
        Ok(())
    };
    let done = match copy() {
        // SQLite cannot even open it, so nobody can be using it.
        Err(e) if is_damage(&e) => std::fs::copy(from, to).map(drop).map_err(Into::into),
        done => done,
    };
    done.with_context(|| format!("cannot copy {}", from.display()))
}

/// Copies the files of one folder, without the folders in it.
fn copy_folder(from: &Path, to: &Path) -> Result<()> {
    private(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            let path = to.join(entry.file_name());
            std::fs::copy(entry.path(), &path)
                .with_context(|| format!("cannot copy {}", entry.path().display()))?;
        }
    }
    Ok(())
}

fn name_of(path: &Path) -> String {
    path.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

/// The plain files of a folder.
fn files(folder: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            out.push(entry.path());
        }
    }
    out.sort();
    Ok(out)
}

/// The folders of all vector indexes that a database names.
fn segments(db: &Connection) -> Result<Vec<String>> {
    let mut find = db.prepare("SELECT id FROM segments WHERE scope = 'VECTOR' ORDER BY id")?;
    let names = find.query_map([], |r| r.get::<_, String>(0))?;
    let mut out = names.collect::<rusqlite::Result<Vec<_>>>()?;
    // They are used as paths.
    out.retain(|id| id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'));
    Ok(out)
}

/// Counts the rows of each collection.
fn rows(db: &Connection) -> Result<BTreeMap<String, i64>> {
    let sql = "SELECT c.name, (SELECT count(*) FROM embeddings e WHERE e.segment_id = s.id)
               FROM collections c JOIN segments s ON s.collection = c.id AND s.scope = 'METADATA'";
    let mut find = db.prepare(sql)?;
    let found = find.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
    Ok(found.collect::<rusqlite::Result<_>>()?)
}

fn count(path: &Path, sql: &str) -> i64 {
    let count = || -> Result<i64> { Ok(read_only(path)?.query_row(sql, [], |r| r.get(0))?) };
    if path.is_file() { count().unwrap_or(0) } else { 0 }
}

const COUNT_FACTS: &str = "SELECT count(*) FROM triples";
const COUNT_EVENTS: &str = "SELECT count(*) FROM events";

impl Local {
    /// How large all files of the palace are together.
    pub fn bytes(&self) -> Result<u64> {
        fn size(folder: &Path) -> std::io::Result<u64> {
            let mut all = 0;
            for entry in std::fs::read_dir(folder)? {
                let entry = entry?;
                let kind = entry.file_type()?;
                if kind.is_dir() && !entry.file_name().to_string_lossy().starts_with('.') {
                    all += size(&entry.path())?;
                } else if kind.is_file() {
                    all += entry.metadata()?.len();
                }
            }
            Ok(all)
        }
        ensure!(self.folder.is_dir(), "there is no palace in {}", self.folder.display());
        Ok(size(&self.folder)?)
    }

    /// Copies the palace to a new folder. Other programs cannot write to it meanwhile.
    pub fn copy_to(&self, to: &Path) -> Result<Contents> {
        let database = self.database();
        let empty = database.metadata().map_or(0, |m| m.len()) == 0;
        ensure!(!empty, "there is no palace in {}", self.folder.display());
        let turn = self.turn()?;
        let _writing = turn.write_all()?;
        let (inside, beside) = (to.join(PALACE), to.join(BESIDE));
        private(&inside)?;
        private(&beside)?;
        copy_database(&database, &inside.join(FILE))?;
        let mut contents = Contents::default();
        {
            let copy = read_only(&inside.join(FILE))?;
            match segments(&copy) {
                Ok(segments) => {
                    for segment in segments {
                        let folder = self.folder.join(&segment);
                        if folder.is_dir() {
                            copy_folder(&folder, &inside.join(&segment))?;
                        }
                    }
                }
                Err(e) => contents.problems.push(format!("{FILE}: {e:#}")),
            }
            match rows(&copy) {
                Ok(rows) => contents.rows = rows,
                Err(e) => contents.problems.push(format!("{FILE}: {e:#}")),
            }
        }
        let facts = self.facts_file();
        for path in files(&self.folder)? {
            let name = name_of(&path);
            if name == FILE || name == FACTS || is_passing(&name) || LEFT_OUT.contains(&&*name) {
                continue;
            }
            match is_database(&name) {
                true => copy_database(&path, &inside.join(&name))?,
                false => {
                    let _lock = FileLock::wait(&path, &self.state)?;
                    std::fs::copy(&path, inside.join(&name))?;
                }
            }
        }
        if facts.is_file() {
            copy_database(&facts, &inside.join(FACTS))?;
        }
        for name in [HALLWAYS, OLD_HALLWAYS, TUNNELS] {
            let path = self.beside(name);
            if !path.is_file() {
                continue;
            }
            if name == HALLWAYS {
                copy_database(&path, &beside.join(name))?;
            } else {
                let _lock = FileLock::wait(&path, &self.state)?;
                std::fs::copy(&path, beside.join(name))?;
            }
        }
        for (name, part, sql) in [("facts", FACTS, COUNT_FACTS), ("messages", LOG, COUNT_EVENTS)] {
            let path = inside.join(part);
            if path.is_file() {
                contents.rows.insert(name.into(), count(&path, sql));
            }
        }
        // Reads all of what was written, and not what the palace has.
        let copied = files(&inside)?.into_iter().chain(files(&beside)?);
        for path in copied.filter(|p| is_database(&name_of(p))) {
            let (words, rest) = integrity(&read_only(&path)?)?;
            let lines = [words, rest].concat();
            if let Some(line) = lines.first() {
                contents.problems.push(format!("{}: {line}", name_of(&path)));
            }
        }
        for (name, problem) in self.lost_vectors() {
            contents.problems.push(format!("{name}: {problem}"));
        }
        Ok(contents)
    }

    /// What the vector index of each collection lacks.
    fn lost_vectors(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for name in self.collections().unwrap_or_default() {
            let problem = self.index_problem(&name).unwrap_or_else(|e| Some(format!("{e:#}")));
            out.extend(problem.map(|problem| (name, problem)));
        }
        out
    }

    /// Copies one of the files beside the drawers from another palace. Returns whether it did,
    /// because what this palace has is never replaced.
    pub fn adopt(&self, from: &Path, name: &str) -> Result<bool> {
        let to = if name == FACTS { self.facts_file() } else { self.folder.join(name) };
        if to == from {
            return Ok(true);
        }
        let _lock = FileLock::wait(&to, &self.state)?;
        let empty = match name {
            FACTS => count(&to, "SELECT count(*) FROM entities") + count(&to, COUNT_FACTS) == 0,
            LOG => count(&to, COUNT_EVENTS) == 0,
            _ => to.metadata().map_or(0, |m| m.len()) == 0,
        };
        if empty {
            match is_database(name) {
                true => copy_database(from, &to)?,
                false => replace(&to, &std::fs::read(from)?)?,
            }
        }
        Ok(empty)
    }

    /// Adds tunnels of another palace whose wings are both here. Returns how many were new.
    pub fn adopt_tunnels(&self, tunnels: Vec<Value>, wings: &BTreeSet<String>) -> Result<usize> {
        self.change_tunnels(|all| {
            let ids: HashSet<String> = all.iter().map(|t| t["id"].to_string()).collect();
            let before = all.len();
            all.extend(tunnels.into_iter().filter(|tunnel| {
                let here =
                    |side: &str| tunnel[side]["wing"].as_str().is_some_and(|w| wings.contains(w));
                here("source") && here("target") && !ids.contains(&tunnel["id"].to_string())
            }));
            Ok(all.len() - before)
        })
    }

    /// What there is in this palace, for a person to read.
    pub fn holds(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.database().metadata().is_ok_and(|m| m.len() > 0) {
            match read_only(&self.database()).and_then(|db| rows(&db)) {
                Ok(rows) => {
                    let all: i64 = rows.values().sum();
                    if all > 0 {
                        out.push(format!("drawers and closets: {all}"));
                    }
                }
                Err(_) => out.push("a database that cannot be read".into()),
            }
        }
        let log = self.folder.join(LOG);
        for (what, path, sql) in
            [("facts", self.facts_file(), COUNT_FACTS), ("messages", log, COUNT_EVENTS)]
        {
            let count = count(&path, sql);
            if count > 0 {
                out.push(format!("{what}: {count}"));
            }
        }
        out
    }

    /// Replaces this palace with the one in a backup. The caller has checked the backup.
    pub fn restore_from(&self, backup: &Path) -> Result<()> {
        let (inside, beside) = (backup.join(PALACE), backup.join(BESIDE));
        let turn = self.turn()?;
        let writing = turn.write_all()?;
        let work = self.folder.join(".mempalace");
        let segments = {
            let source = read_only(&inside.join(FILE))?;
            let now = match self.database().is_file() {
                true => read_only(&self.database()).and_then(|db| segments(&db)),
                false => Ok(vec![]),
            };
            let new = segments(&source)?;
            // The indexes are put in their places first. A palace that this was stopped in has an
            // index that does not fit, and that shows.
            for segment in new.iter().filter(|s| inside.join(s).is_dir()) {
                let fresh = work.join(format!("index-{segment}.new"));
                if fresh.exists() {
                    std::fs::remove_dir_all(&fresh)?;
                }
                copy_folder(&inside.join(segment), &fresh)?;
                for file in files(&fresh)? {
                    File::open(file)?.sync_all()?;
                }
                let (folder, old) =
                    (self.folder.join(segment), work.join(format!("index-{segment}.old")));
                if old.exists() {
                    std::fs::remove_dir_all(&old)?;
                }
                sync::exchange(&fresh, &folder, &old)?;
                let _ = std::fs::remove_dir_all(&old);
            }
            let kept: HashSet<&String> = new.iter().filter(|s| inside.join(s).is_dir()).collect();
            let now: HashSet<String> =
                now.unwrap_or_default().into_iter().chain(new.clone()).collect();
            now.into_iter().filter(|segment| !kept.contains(segment)).collect::<Vec<_>>()
        };
        self.put_back(&inside.join(FILE), &self.database())?;
        for segment in segments {
            let folder = self.folder.join(segment);
            if folder.is_dir() && index::holds_files(&folder) {
                std::fs::remove_dir_all(folder)?;
            }
        }
        let names: HashSet<String> = files(&inside)?.iter().map(|p| name_of(p)).collect();
        for name in names.iter().filter(|name| *name != FILE && !LEFT_OUT.contains(&name.as_str()))
        {
            let target = if name == FACTS { self.facts_file() } else { self.folder.join(name) };
            match is_database(name) {
                true => self.put_back(&inside.join(name), &target)?,
                false => {
                    let _lock = FileLock::wait(&target, &self.state)?;
                    replace(&target, &std::fs::read(inside.join(name))?)?;
                }
            }
        }
        // What came after the backup.
        let others = [LOG, documents::FILE].map(|name| (name, self.folder.join(name)));
        for (name, target) in others.into_iter().chain([(FACTS, self.facts_file())]) {
            if !names.contains(name) && target.is_file() {
                let mut db = Connection::open(&target)?;
                db.busy_timeout(Duration::from_secs(30))?;
                transfer(&Connection::open_in_memory()?, &mut db)?;
            }
        }
        for name in [REVISIONS, "replica.json"] {
            let path = self.folder.join(name);
            if !names.contains(name) && path.is_file() {
                let _lock = FileLock::wait(&path, &self.state)?;
                std::fs::remove_file(&path)?;
            }
        }
        self.add_links(&beside)?;
        drop(writing);
        self.forget();
        Ok(())
    }

    /// Puts a database from a backup in the place of another one.
    pub(super) fn put_back(&self, from: &Path, to: &Path) -> Result<()> {
        let source = read_only(from)?;
        if to == self.database() {
            self.forget_counts()?;
        }
        if to.is_file() {
            let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            let done = Connection::open_with_flags(to, flags).map_err(Into::into).and_then(
                |mut target| -> Result<()> {
                    target.busy_timeout(Duration::from_secs(30))?;
                    transfer(&source, &mut target)
                },
            );
            match done {
                Ok(()) => return Ok(()),
                // SQLite cannot even write over it, so nobody can be using it.
                Err(e) if is_damage(&e) => {}
                Err(e) => return Err(e.context(format!("cannot replace {}", to.display()))),
            }
        }
        let fresh =
            to.with_file_name(format!(".{}.{:08x}.part", name_of(to), rand::random::<u32>()));
        let done = std::fs::copy(from, &fresh)
            .and_then(|_| File::open(&fresh)?.sync_all())
            .and_then(|()| std::fs::rename(&fresh, to));
        if done.is_err() {
            let _ = std::fs::remove_file(&fresh);
        }
        done.with_context(|| format!("cannot write {}", to.display()))
    }

    /// Adds the tunnels and hallways of a backup to those that there are. Other palaces beside
    /// this one use the same files, so nothing is taken out of them.
    fn add_links(&self, beside: &Path) -> Result<()> {
        let tunnels = beside.join(TUNNELS);
        if tunnels.is_file() {
            let old: Vec<Value> = serde_json::from_slice(&std::fs::read(&tunnels)?)
                .with_context(|| format!("{} is damaged", tunnels.display()))?;
            self.change_tunnels(|all| {
                let ids: HashSet<String> = old.iter().map(|t| t["id"].to_string()).collect();
                all.retain(|t| !ids.contains(&t["id"].to_string()));
                all.extend(old);
                Ok(())
            })?;
        }
        self.add_hallways(&beside.join(HALLWAYS), &beside.join(OLD_HALLWAYS))
    }
}
