//! Takes what can still be read out of a damaged database, row by row, and puts it into a new one.
//!
//! SQLite stops at the first damaged page. The rows behind it are found again by asking for later
//! and later row numbers, until an answer comes. The damaged file is only read.

use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags, params_from_iter};

use super::Local;
use super::check::integrity;
use super::chroma::{DOCUMENT, check_version};
use super::repair::{WORDS, make_words};

/// How many row numbers are tried one by one before the steps grow.
const CLOSE: usize = 20_000;
/// No table comes near this many rows.
const LAST: i64 = 1 << 53;

/// Opens a database that may be damaged. It is only read.
pub fn open_damaged(path: &Path) -> Result<Connection> {
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let db = Connection::open_with_flags(path, flags)
        .with_context(|| format!("cannot open {}", path.display()))?;
    db.busy_timeout(Duration::from_secs(30))?;
    // With the second one, SQLite also opens a file that lost its end.
    db.execute_batch("PRAGMA query_only = ON; PRAGMA writable_schema = ON")?;
    Ok(db)
}

fn quoted(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// One table that is copied.
struct Table<'a> {
    from: &'a Connection,
    name: String,
}

impl Table<'_> {
    /// The first row number after `at`, when it can be found.
    fn next(&self, at: i64) -> rusqlite::Result<Option<i64>> {
        let sql =
            format!("SELECT rowid FROM {} WHERE rowid > ?1 ORDER BY rowid LIMIT 1", self.name);
        let mut find = self.from.prepare_cached(&sql)?;
        let mut rows = find.query([at])?;
        rows.next()?.map(|row| row.get(0)).transpose()
    }

    /// Whether a row is where its number says. One that damage made up is not.
    fn holds(&self, row: i64) -> bool {
        let sql = format!("SELECT 1 FROM {} WHERE rowid = ?1", self.name);
        let find = || self.from.prepare_cached(&sql)?.exists([row]);
        find().unwrap_or(false)
    }

    /// Whether all of a row can be read.
    fn is_whole(&self, row: i64) -> bool {
        let sql = format!("SELECT * FROM {} WHERE rowid = ?1", self.name);
        let find = || self.from.prepare_cached(&sql)?.exists([row]);
        find().unwrap_or(false)
    }

    /// The number before the next row that can be read. `None` when there is none.
    fn beyond_damage(&self, last: i64) -> Option<i64> {
        let (mut at, mut tried, mut step) = (last, 0, 1);
        while at < LAST {
            match self.next(at) {
                Ok(None) => return None,
                Ok(Some(row)) if self.holds(row) => {
                    if self.is_whole(row) {
                        return Some(row - 1);
                    }
                    at = row;
                }
                _ => {
                    tried += 1;
                    if tried > CLOSE {
                        step += step / 16 + 1;
                    }
                    at += step;
                }
            }
        }
        None
    }
}

/// Copies all rows of a table that can be read into one with the same columns. Returns whether
/// that is every row.
fn copy_table(from: &Connection, name: &str, to: &Connection, target: &str) -> Result<bool> {
    let columns = to.prepare(&format!("SELECT * FROM {} LIMIT 0", quoted(target)))?.column_count();
    let places = vec!["?"; columns].join(", ");
    // Rows that damage made up do not fit the rules of the table.
    let sql = format!("INSERT OR IGNORE INTO {} VALUES ({places})", quoted(target));
    let mut insert = to.prepare(&sql)?;
    let table = Table { from, name: quoted(name) };
    let sql = format!("SELECT rowid, * FROM {} WHERE rowid > ?1 ORDER BY rowid", table.name);
    let (mut last, mut whole) = (-1, true);
    loop {
        let mut copy = || -> rusqlite::Result<bool> {
            let mut find = from.prepare_cached(&sql)?;
            let mut rows = find.query([last])?;
            while let Some(row) = rows.next()? {
                let number: i64 = row.get(0)?;
                if number != last + 1 && !table.holds(number) {
                    return Ok(false);
                }
                let values: Vec<ValueRef<'_>> =
                    (1..=columns).map(|i| row.get_ref(i)).collect::<rusqlite::Result<_>>()?;
                insert.execute(params_from_iter(values))?;
                last = number;
            }
            Ok(true)
        };
        if copy().unwrap_or(false) {
            return Ok(whole);
        }
        whole = false;
        match table.beyond_damage(last) {
            Some(next) => last = next,
            None => return Ok(false),
        }
    }
}

/// Copies the tables of a damaged database into an empty one, except for those of the index of
/// words. Returns the tables that lost rows.
fn copy_all(from: &Connection, to: &Connection) -> Result<Vec<String>> {
    let sql = "SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY rowid";
    let list = || -> rusqlite::Result<Vec<(String, String, String)>> {
        let mut find = from.prepare(sql)?;
        find.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect()
    };
    let mut all = list().context("the list of its tables is damaged too")?;
    all.retain(|(_, name, _)| !name.starts_with("sqlite_") && !name.starts_with(WORDS));
    let (tables, others): (Vec<_>, Vec<_>) = all.into_iter().partition(|(kind, _, sql)| {
        kind == "table" && !sql.to_uppercase().starts_with("CREATE VIRTUAL")
    });
    let mut short = Vec::new();
    for (_, name, sql) in &tables {
        to.execute_batch(sql)?;
        if !copy_table(from, name, to, name)? {
            short.push(name.clone());
        }
    }
    for (_, _, sql) in others.iter().filter(|(kind, _, _)| kind != "table") {
        to.execute_batch(sql)?;
    }
    Ok(short)
}

/// What Chroma has twice helps where a table lost rows.
fn fill(from: &Connection, to: &Connection) -> Result<()> {
    // The index of words keeps the texts.
    to.execute_batch("CREATE TEMP TABLE texts (id INTEGER PRIMARY KEY, text)")?;
    // The texts are only a help, so it does not matter if this fails.
    let _ = copy_table(from, &format!("{WORDS}_content"), to, "texts");
    // The index of the ids has each id with its number. It can only be read up to the first
    // damaged page, from both ends.
    let mut insert = to.prepare(
        "INSERT OR IGNORE INTO embeddings (id, segment_id, embedding_id, seq_id)
         SELECT ?1, ?2, ?3, 0 WHERE EXISTS (SELECT 1 FROM texts WHERE id = ?1)
             OR EXISTS (SELECT 1 FROM embedding_metadata WHERE id = ?1)",
    )?;
    for order in ["ASC", "DESC"] {
        let sql = format!(
            "SELECT id, segment_id, embedding_id FROM embeddings
             INDEXED BY sqlite_autoindex_embeddings_1
             ORDER BY segment_id {order}, embedding_id {order}"
        );
        let mut copy = || -> rusqlite::Result<()> {
            let mut find = from.prepare(&sql)?;
            let mut rows = find.query([])?;
            while let Some(row) = rows.next()? {
                let id: i64 = row.get(0)?;
                insert.execute((id, row.get::<_, String>(1)?, row.get::<_, String>(2)?))?;
            }
            Ok(())
        };
        if copy().is_ok() {
            break;
        }
    }
    let sql = "INSERT OR IGNORE INTO embedding_metadata (id, key, string_value)
               SELECT t.id, ?1, t.text FROM texts t JOIN embeddings e ON e.id = t.id
               WHERE typeof(t.text) = 'text'";
    to.execute(sql, [DOCUMENT])?;
    Ok(to.execute_batch("DROP TABLE texts")?)
}

/// What a salvaged palace holds.
pub struct Salvaged {
    pub drawers: i64,
    /// Drawers that were left out, because their text is lost.
    pub lost: i64,
    /// Drawers that lost their wing or their room.
    pub homeless: i64,
}

/// Leaves out what is of no use any more, and makes the numbers of the writes fit.
fn tidy(db: &Connection) -> Result<Salvaged> {
    check_version(db).context("the list of Chroma's versions is lost")?;
    let count = |sql: &str| -> Result<i64> { Ok(db.query_row(sql, [], |r| r.get(0))?) };
    let kept = count(
        "SELECT count(*) FROM collections c WHERE
         (SELECT count(*) FROM segments s WHERE s.collection = c.id AND s.scope IN ('METADATA', 'VECTOR')) = 2",
    )?;
    ensure!(
        kept > 0 && kept == count("SELECT count(*) FROM collections")?,
        "the list of collections is lost"
    );
    // Pictures and sounds have no text of their own.
    db.execute_batch(
        "CREATE TEMP TABLE lost AS SELECT e.id FROM embeddings e
         LEFT JOIN segments s ON s.id = e.segment_id LEFT JOIN collections c ON c.id = s.collection
         WHERE c.name IS NULL OR (c.name <> 'mempalace_assets' AND NOT EXISTS (
             SELECT 1 FROM embedding_metadata m WHERE m.id = e.id AND m.key = 'chroma:document'))",
    )?;
    let lost = count("SELECT count(*) FROM lost")?
        + count(
            "SELECT count(*) FROM embedding_metadata m WHERE m.key = 'chroma:document'
             AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.id = m.id)",
        )?;
    db.execute_batch(
        "DELETE FROM embeddings WHERE id IN (SELECT id FROM lost);
         DROP TABLE lost;
         DELETE FROM embedding_metadata WHERE id NOT IN (SELECT id FROM embeddings);",
    )?;
    let arrays =
        count("SELECT count(*) FROM sqlite_master WHERE name = 'embedding_metadata_array'")?;
    if arrays > 0 {
        db.execute_batch(
            "DELETE FROM embedding_metadata_array WHERE id NOT IN (SELECT id FROM embeddings)",
        )?;
    }
    // Chroma numbers its next write after the last one in the queue. It would pass over one with
    // a lower number than the segments have seen.
    db.execute_batch(
        "UPDATE max_seq_id SET seq_id = (SELECT COALESCE(max(seq_id), 0) FROM embeddings_queue)
         WHERE typeof(seq_id) = 'integer'
         AND seq_id > (SELECT COALESCE(max(seq_id), 0) FROM embeddings_queue)",
    )?;
    let homeless = count(
        "SELECT count(*) FROM embeddings e JOIN segments s ON s.id = e.segment_id
         JOIN collections c ON c.id = s.collection
         WHERE c.name NOT IN ('mempalace_assets', 'mempalace_closets') AND 2 > (
             SELECT count(*) FROM embedding_metadata m WHERE m.id = e.id AND m.key IN ('wing', 'room')
             AND m.string_value IS NOT NULL)",
    )?;
    Ok(Salvaged { drawers: count("SELECT count(*) FROM embeddings")?, lost, homeless })
}

impl Local {
    /// Makes a new database of what a damaged one still has, checks it, and puts it in the place
    /// of the damaged one. `work` completes it before that.
    fn salvage_with<T>(
        &self,
        path: &Path,
        work: impl FnOnce(&Connection, &Connection) -> Result<T>,
    ) -> Result<(Vec<String>, T)> {
        let turn = self.turn()?;
        let _writing = turn.write_all()?;
        let folder = self.folder.join(".mempalace");
        std::fs::create_dir_all(&folder)?;
        let fresh = folder.join(format!("salvage-{:08x}.sqlite3", rand::random::<u32>()));
        let make = || -> Result<_> {
            let from = open_damaged(path)?;
            let to = Connection::open(&fresh)?;
            to.execute_batch(
                "PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF; PRAGMA foreign_keys = OFF;
                 PRAGMA temp_store = MEMORY; BEGIN",
            )?;
            let short = copy_all(&from, &to)?;
            let done = work(&from, &to)?;
            to.execute_batch("COMMIT")?;
            let (words, rest) = integrity(&to)?;
            ensure!(words.is_empty() && rest.is_empty(), "the new database is not in order");
            to.close().map_err(|(_, e)| e)?;
            Ok((short, done))
        };
        let made = make().and_then(|made| {
            self.put_back(&fresh, path)?;
            Ok(made)
        });
        let _ = std::fs::remove_file(&fresh);
        self.forget();
        made
    }

    /// Salvages Chroma's database.
    pub fn salvage_chroma(&self) -> Result<Salvaged> {
        let (short, salvaged) = self.salvage_with(&self.database(), |from, to| {
            fill(from, to)?;
            let salvaged = tidy(to)?;
            make_words(to)?;
            Ok(salvaged)
        })?;
        tracing::info!("these tables lost rows: {}", short.join(", "));
        Ok(salvaged)
    }

    /// Salvages one of the databases beside Chroma's. Returns the tables that lost rows.
    pub fn salvage_side(&self, path: &Path) -> Result<Vec<String>> {
        Ok(self.salvage_with(path, |_, _| Ok(()))?.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes over some pages of a table.
    fn damage(path: &Path, table: &str, pages: std::ops::Range<usize>) {
        use std::io::{Seek, SeekFrom, Write};
        let db = Connection::open(path).unwrap();
        let sql = "SELECT pageno FROM dbstat WHERE name = ?1 AND pagetype = 'leaf' ORDER BY path";
        let all: Vec<i64> = db
            .prepare(sql)
            .unwrap()
            .query_map([table], |r| r.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        let size: i64 = db.query_row("PRAGMA page_size", [], |r| r.get(0)).unwrap();
        db.close().unwrap();
        let mut file = std::fs::File::options().write(true).open(path).unwrap();
        for page in &all[pages] {
            file.seek(SeekFrom::Start(((page - 1) * size) as u64)).unwrap();
            file.write_all(&vec![0xa7; size as usize]).unwrap();
        }
    }

    #[test]
    fn rows_behind_damaged_pages_are_found() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("notes.sqlite3");
        let db = Connection::open(&path).unwrap();
        db.execute_batch(
            "CREATE TABLE notes (id INTEGER PRIMARY KEY, text TEXT NOT NULL);
             CREATE INDEX by_text ON notes (text);
             WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 5000)
             INSERT INTO notes SELECT CASE WHEN i > 4000 THEN i * 1000 ELSE i END,
                 'note ' || i || ' ' || hex(randomblob(40)) FROM n;",
        )
        .unwrap();
        db.close().unwrap();
        damage(&path, "notes", 3..4);
        damage(&path, "notes", 20..23);
        let from = open_damaged(&path).unwrap();
        assert!(!integrity(&from).unwrap().1.is_empty());
        let to = Connection::open_in_memory().unwrap();
        assert_eq!(copy_all(&from, &to).unwrap(), ["notes"]);
        let sql = "SELECT count(*), max(id), (SELECT count(*) FROM notes INDEXED BY by_text
                   WHERE text >= '') FROM notes WHERE text LIKE 'note %'";
        let (rows, last, indexed): (i64, i64, i64) =
            to.query_row(sql, [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).unwrap();
        // Four pages with about 40 rows each are gone, and nothing else.
        assert!((4_800..4_900).contains(&rows), "{rows}");
        assert_eq!((last, indexed), (5_000_000, rows));
    }
}
