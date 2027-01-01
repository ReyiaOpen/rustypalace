//! Palaces that MemPalace keeps in SQLite files: `sqlite_exact` (which `rust_exact` also uses) and
//! Chroma, which keeps its vectors in files of its own beside the database.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, bail, ensure};
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags, OptionalExtension, Row, params};
use serde_json::{Map, Value};
use serde_pickle::value::{HashableValue, Value as Pickled};

use super::{Out, Record};

pub const CHROMA: &str = "chroma.sqlite3";
pub const EXACT: &str = "sqlite_exact.sqlite3";

/// Whether a file is a database. MemPalace can leave an empty file behind when it looks for one.
/// This does not open the file: on Unix, closing it again would let go of all the locks that this
/// process has on that database.
pub fn is_database(path: &Path) -> bool {
    path.metadata().is_ok_and(|m| m.is_file() && m.len() >= 512)
}

/// Opens one of MemPalace's databases for reading only.
pub fn open(path: &Path) -> Result<Connection> {
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let db = Connection::open_with_flags(path, flags)
        .with_context(|| format!("cannot open {}", path.display()))?;
    db.busy_timeout(Duration::from_secs(30))?;
    Ok(db)
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

// ---------------------------------------------------------------- sqlite_exact

pub fn exact_names(folder: &Path) -> Result<Vec<String>> {
    let db = open(&folder.join(EXACT))?;
    let mut find = db.prepare("SELECT name FROM collections")?;
    Ok(find.query_map([], |r| r.get(0))?.collect::<Result<_, _>>()?)
}

/// This format notes the model in the database, and not in a file beside it.
pub fn exact_model(folder: &Path, collection: &str) -> Result<Option<String>> {
    let sql = "SELECT value FROM meta WHERE key = 'embedder_model:' || ?1";
    Ok(open(&folder.join(EXACT))?.query_row(sql, [collection], |r| r.get(0)).optional()?)
}

pub fn read_exact(folder: &Path, collection: &str, out: &mut Out) -> Result<()> {
    let db = open(&folder.join(EXACT))?;
    let mut find = db.prepare(
        "SELECT d.id, d.document, d.metadata_json, d.embedding FROM documents d
         JOIN collections c ON c.id = d.collection_id WHERE c.name = ?1 ORDER BY d.rowid",
    )?;
    let mut rows = find.query([collection])?;
    while let Some(row) = rows.next()? {
        let id: String = row.get(0)?;
        let meta: Option<String> = row.get(2)?;
        let metadata = serde_json::from_str(meta.as_deref().unwrap_or("{}"));
        let vector = row.get_ref(3)?.as_blob_or_null()?.map(floats).filter(|v| !v.is_empty());
        out.push(Record {
            metadata: metadata.with_context(|| format!("{id} has damaged metadata"))?,
            document: row.get::<_, Option<String>>(1)?.unwrap_or_default(),
            id,
            vector,
        })?;
    }
    Ok(())
}

// ---------------------------------------------------------------- chroma

const DOCUMENT: &str = "chroma:document";

pub fn chroma_names(folder: &Path) -> Result<Vec<String>> {
    let db = open(&folder.join(CHROMA))?;
    let mut find = db.prepare("SELECT name FROM collections")?;
    Ok(find.query_map([], |r| r.get(0))?.collect::<Result<_, _>>()?)
}

/// Chroma's vector index: hnswlib's file of fixed-size elements, and a pickled dictionary that
/// says which element holds which id.
struct Index {
    file: File,
    paths: [PathBuf; 2],
    written: Vec<SystemTime>,
    /// Where the vector of an id starts.
    places: HashMap<String, u64>,
    dimension: usize,
}

fn written(paths: &[PathBuf]) -> std::io::Result<Vec<SystemTime>> {
    paths.iter().map(|p| p.metadata()?.modified()).collect()
}

impl Index {
    /// `None` when the collection is too small for Chroma to have written the files.
    fn open(folder: &Path, dimension: usize) -> Result<Option<Self>> {
        let paths = [folder.join("data_level0.bin"), folder.join("index_metadata.pickle")];
        if !paths.iter().all(|p| p.is_file()) {
            return Ok(None);
        }
        let written = written(&paths)?;
        let options = serde_pickle::DeOptions::new().replace_unresolved_globals();
        let pickled = BufReader::new(File::open(&paths[1])?);
        let Pickled::Dict(mut notes) = serde_pickle::value_from_reader(pickled, options)? else {
            bail!("the list of ids is not a dictionary");
        };
        let labels = notes.remove(&HashableValue::String("id_to_label".into()));
        let Some(Pickled::Dict(labels)) = labels else { bail!("the list of ids is missing") };

        let mut header = [0; 52];
        File::open(folder.join("header.bin"))?.read_exact(&mut header)?;
        let number = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
        let (count, size, label_at, vector_at) = (number(20), number(28), number(36), number(44));
        let mut file = File::open(&paths[0])?;
        let bytes = dimension as u64 * 4;
        let fits = size < 1 << 24
            && label_at.checked_add(8).is_some_and(|end| end <= size)
            && vector_at.checked_add(bytes).is_some_and(|end| end <= size)
            && count
                .checked_mul(size)
                .is_some_and(|all| all <= file.metadata().map_or(0, |m| m.len()));
        ensure!(fits, "the sizes in header.bin do not fit data_level0.bin");

        let mut starts: HashMap<i64, u64> = HashMap::new();
        let (mut reader, mut element) = (BufReader::new(&mut file), vec![0; size as usize]);
        for i in 0..count {
            reader.read_exact(&mut element)?;
            let label = &element[label_at as usize..label_at as usize + 8];
            starts.insert(i64::from_le_bytes(label.try_into().unwrap()), i * size + vector_at);
        }
        let mut places = HashMap::new();
        for (id, label) in labels {
            if let (HashableValue::String(id), Pickled::I64(label)) = (id, label)
                && let Some(start) = starts.get(&label)
            {
                places.insert(id, *start);
            }
        }
        Ok(Some(Self { file, paths, written, places, dimension }))
    }

    fn vector(&mut self, id: &str) -> Result<Option<Vec<f32>>> {
        let Some(start) = self.places.get(id) else { return Ok(None) };
        let mut bytes = vec![0; self.dimension * 4];
        self.file.seek(SeekFrom::Start(*start))?;
        self.file.read_exact(&mut bytes)?;
        ensure!(
            written(&self.paths)? == self.written,
            "MemPalace wrote to this palace while it was read. Stop MemPalace, and run this again"
        );
        Ok(Some(floats(&bytes)))
    }
}

/// Numbers of writes are integers now, and were bytes in older versions.
fn sequence(value: ValueRef<'_>) -> i64 {
    match value {
        ValueRef::Integer(n) => n,
        ValueRef::Blob(b) => b.iter().fold(0, |n, byte| n << 8 | i64::from(*byte)),
        _ => 0,
    }
}

fn metadata_value(row: &Row<'_>) -> rusqlite::Result<Value> {
    if let Some(text) = row.get::<_, Option<String>>("string_value")? {
        return Ok(text.into());
    }
    if let Some(flag) = row.get::<_, Option<i64>>("bool_value")? {
        return Ok((flag != 0).into());
    }
    if let Some(whole) = row.get::<_, Option<i64>>("int_value")? {
        return Ok(whole.into());
    }
    Ok(row.get::<_, Option<f64>>("float_value")?.into())
}

/// A write that Chroma has queued, and has not yet carried out in its tables.
struct Write {
    number: i64,
    kind: i64,
}

impl Write {
    fn apply(&self, db: &Connection, id: &str, to: Option<Record>) -> Result<Option<Record>> {
        const ADD: i64 = 0;
        const UPDATE: i64 = 1;
        const UPSERT: i64 = 2;
        const DELETE: i64 = 3;
        let mut record = match (self.kind, to) {
            (DELETE, _) | (UPDATE, None) => return Ok(None),
            (ADD, Some(old)) => return Ok(Some(old)),
            (UPDATE | UPSERT, Some(old)) => old,
            (ADD | UPSERT, None) => Record { id: id.to_owned(), ..Record::default() },
            (kind, _) => bail!("Chroma queued a write of an unknown kind: {kind}"),
        };
        let sql = "SELECT metadata FROM embeddings_queue WHERE seq_id = ?1";
        let text: Option<String> = db.query_row(sql, [self.number], |r| r.get(0))?;
        let changes: Map<String, Value> = serde_json::from_str(text.as_deref().unwrap_or("{}"))?;
        for (key, value) in changes {
            match value {
                Value::Null => drop(record.metadata.remove(&key)),
                Value::String(text) if key == DOCUMENT => record.document = text,
                value => drop(record.metadata.insert(key, value)),
            }
        }
        Ok(Some(record))
    }
}

/// Reads a collection the way Chroma does: its tables, then the writes that are still queued. New
/// vectors are in the queue too, until there are enough of them to write the index again.
pub fn read_chroma(folder: &Path, collection: &str, out: &mut Out) -> Result<()> {
    let db = open(&folder.join(CHROMA))?;
    // Everything below sees the database as it is now.
    let _snapshot = db.unchecked_transaction()?;
    let sql = "SELECT id, dimension FROM collections WHERE name = ?1";
    let (collection, dimension): (String, Option<i64>) =
        db.query_row(sql, [collection], |r| Ok((r.get(0)?, r.get(1)?)))?;
    let segment = |scope: &str| -> Result<String> {
        let sql = "SELECT id FROM segments WHERE collection = ?1 AND scope = ?2";
        Ok(db.query_row(sql, [&collection, scope], |r| r.get(0))?)
    };
    let (table, vectors) = (segment("METADATA")?, segment("VECTOR")?);
    let mut index = match dimension {
        Some(dimension) => {
            Index::open(&folder.join(vectors), dimension as usize).unwrap_or_else(|e| {
                tracing::warn!(
                    "Chroma's vector index cannot be read, so its vectors are made again: {e:#}"
                );
                None
            })
        }
        None => None,
    };

    let sql = "SELECT seq_id FROM max_seq_id WHERE segment_id = ?1";
    let applied =
        db.query_row(sql, [&table], |r| Ok(sequence(r.get_ref(0)?))).optional()?.unwrap_or(0);
    let mut queued: HashMap<String, i64> = HashMap::new();
    let mut waiting: Vec<(String, Vec<Write>)> = Vec::new();
    let mut places: HashMap<String, usize> = HashMap::new();
    let mut find = db.prepare(
        "SELECT seq_id, operation, id, vector IS NOT NULL FROM embeddings_queue
         WHERE topic LIKE '%/' || ?1 ORDER BY seq_id",
    )?;
    let mut rows = find.query([&collection])?;
    while let Some(row) = rows.next()? {
        let write = Write { number: row.get(0)?, kind: row.get(1)? };
        let id: String = row.get(2)?;
        if row.get(3)? {
            queued.insert(id.clone(), write.number);
        }
        if write.number > applied {
            let place = *places.entry(id.clone()).or_insert_with(|| {
                waiting.push((id, Vec::new()));
                waiting.len() - 1
            });
            waiting[place].1.push(write);
        }
    }

    let mut finish = |record: Option<Record>, writes: &[Write], id: &str| -> Result<()> {
        let mut record = record;
        for write in writes {
            record = write.apply(&db, id, record)?;
        }
        let Some(mut record) = record else { return Ok(()) };
        record.vector = match (queued.get(id), &mut index) {
            (Some(number), _) => {
                let sql = "SELECT vector, encoding FROM embeddings_queue WHERE seq_id = ?1";
                db.query_row(sql, [number], |r| {
                    let known = r.get::<_, Option<String>>(1)?.is_none_or(|e| e == "FLOAT32");
                    Ok(known.then_some(floats(r.get_ref(0)?.as_blob()?)))
                })?
            }
            (None, Some(index)) => index.vector(id)?,
            (None, None) => None,
        };
        out.push(record)
    };
    // The `+` keeps SQLite from looking the segment up, and then sorting the whole palace, with its
    // texts, in a temporary file.
    let mut find = db.prepare(
        "SELECT e.id, e.embedding_id, m.key, m.string_value, m.int_value, m.float_value,
             m.bool_value
         FROM embeddings e LEFT JOIN embedding_metadata m ON m.id = e.id
         WHERE +e.segment_id = ?1 ORDER BY e.id",
    )?;
    let mut rows = find.query(params![table])?;
    let mut current: Option<(i64, Record)> = None;
    let mut done = |record: Record| -> Result<()> {
        let place = places.remove(&record.id);
        let writes = place.map(|p| std::mem::take(&mut waiting[p].1)).unwrap_or_default();
        let id = record.id.clone();
        finish(Some(record), &writes, &id)
    };
    while let Some(row) = rows.next()? {
        let number: i64 = row.get(0)?;
        if current.as_ref().is_none_or(|(n, _)| *n != number) {
            if let Some((_, record)) = current.take() {
                done(record)?;
            }
            current = Some((number, Record { id: row.get(1)?, ..Record::default() }));
        }
        let Some((_, record)) = &mut current else { continue };
        if let Some(key) = row.get::<_, Option<String>>(2)? {
            match (key.as_str(), metadata_value(row)?) {
                (DOCUMENT, Value::String(text)) => record.document = text,
                (_, Value::Null) => {}
                (_, value) => drop(record.metadata.insert(key, value)),
            }
        }
    }
    if let Some((_, record)) = current {
        done(record)?;
    }
    for (id, writes) in waiting.iter().filter(|(_, writes)| !writes.is_empty()) {
        finish(None, writes, id)?;
    }
    Ok(())
}
