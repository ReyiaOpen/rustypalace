//! Brings Chroma's vector index up to date. MemPalace turns vector search off when too many writes
//! wait for it, so this must not lag behind. The work is done in a copy, which then takes the
//! place of the old index at once: a program that stops halfway leaves the old one as it was.
//!
//! An index that is damaged or gone is not simply begun again with the newest drawers. Those that
//! were in it would stay out of every search, and nothing would show that. `repair` makes such an
//! index anew.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use hnswlib::{HnswDistanceFunction, HnswIndex, HnswIndexInitConfig, HnswIndexLoadConfig};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior};
use serde_json::Value;

use super::chroma::{HIGHEST, Kind, Parts, applied, find, set_applied};
use super::index::{self, NOTES, Notes, Rest, floats, space, stamp};
use super::lock::Turn;
use super::{Local, disk};

/// Milliseconds between the signs that tell MemPalace of an update.
const PAUSES: [u64; 7] = [50, 70, 90, 110, 130, 170, 230];

/// How Chroma was told to keep the index of a collection.
pub struct Options {
    space: String,
    pub neighbours: usize,
    construction: usize,
    /// How many writes may wait.
    threshold: i64,
}

impl Options {
    pub fn read(db: &Connection, parts: &Parts) -> Result<Self> {
        let sql = "SELECT schema_str FROM collections WHERE id = ?1";
        let schema: Option<String> = db.query_row(sql, [&parts.collection], |r| r.get(0))?;
        let schema: Value = serde_json::from_str(schema.as_deref().unwrap_or("null"))?;
        let own = &schema["keys"]["#embedding"]["float_list"]["vector_index"]["config"]["hnsw"];
        let number = |key: &str, old: &str, default: i64| -> Result<i64> {
            let sql = "SELECT int_value FROM collection_metadata
                       WHERE collection_id = ?1 AND key = 'hnsw:' || ?2";
            let noted: Option<Option<i64>> =
                db.query_row(sql, (&parts.collection, old), |r| r.get(0)).optional()?;
            Ok(own[key].as_i64().or(noted.flatten()).filter(|n| *n > 0).unwrap_or(default))
        };
        Ok(Self {
            space: space(db, parts)?,
            neighbours: number("max_neighbors", "M", 16)? as usize,
            construction: number("ef_construction", "construction_ef", 100)? as usize,
            threshold: number("sync_threshold", "sync_threshold", 1_000)?,
        })
    }
}

impl Options {
    fn distance(&self) -> HnswDistanceFunction {
        match self.space.as_str() {
            "cosine" => HnswDistanceFunction::Cosine,
            "ip" => HnswDistanceFunction::InnerProduct,
            _ => HnswDistanceFunction::Euclidean,
        }
    }

    /// A new index in the folder `fresh`, with room for `count` vectors.
    fn empty(&self, dimension: usize, count: usize, fresh: &Path) -> Result<HnswIndex> {
        Ok(HnswIndex::init(HnswIndexInitConfig {
            distance_function: self.distance(),
            dimensionality: dimension as i32,
            max_elements: count.max(100).next_power_of_two(),
            m: self.neighbours,
            ef_construction: self.construction,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(fresh.to_owned()),
        })?)
    }
}

/// What became of a drawer since the index was written.
#[derive(Default)]
struct Fate {
    /// Whether the index holds it, and whether that vector must go first.
    known: bool,
    dropped: bool,
    /// The write with its newest vector.
    vector: Option<i64>,
    last: i64,
}

/// How many writes wait before a large index is updated. An update copies all of its files and
/// holds them in memory. Searches compare with the waiting ones one by one, which takes a few
/// hundredths of a second for the most that there can be.
const MOST: i64 = 100_000;

/// Whether so many writes wait that the index must be updated.
pub fn is_due(local: &Local, name: &str, turn: &Turn) -> Result<bool> {
    let Some((db, lists)) = local.chroma()? else { return Ok(false) };
    let Some(parts) = find(&db, name, lists)? else { return Ok(false) };
    let options = Options::read(&db, &parts)?;
    let (from, to) = (applied(&db, &parts.vectors)?, applied(&db, &parts.table)?);
    if to - from < options.threshold {
        return Ok(false);
    }
    let folder = local.folder.join(&parts.vectors);
    let size = index::elements(&folder) as i64;
    let mut enough = (size / 100).min(MOST).max(options.threshold);
    if to - from < enough || turn.try_index().is_none() {
        return Ok(false);
    }
    if *turn.long.lock().unwrap() || local.has_miners()? {
        // While a mine goes on, the index can lag behind further.
        enough = (size / 5).max(options.threshold).max(2_000);
    }
    if local.refused.lock().unwrap().get(&parts.vectors) == Some(&stamp(&folder)) {
        return Ok(false); // It is still as damaged as it was.
    }
    // The numbers are shared with the other collections.
    let sql = "SELECT count(*) FROM embeddings_queue WHERE topic = ?1 AND seq_id > ?2";
    Ok(db.query_row(sql, (parts.topic(), from), |r| r.get::<_, i64>(0))? >= enough)
}

/// Whether more writes wait than Chroma itself would let.
pub fn lags(local: &Local, name: &str) -> Result<bool> {
    let Some((db, lists)) = local.chroma()? else { return Ok(false) };
    let Some(parts) = find(&db, name, lists)? else { return Ok(false) };
    let waiting = applied(&db, &parts.table)? - applied(&db, &parts.vectors)?;
    Ok(waiting >= Options::read(&db, &parts)?.threshold)
}

/// Updates the index while other tasks of this process go on writing. Other programs wait.
pub fn tend(local: &Local, name: &str, turn: &Turn) -> Result<()> {
    let Some(_index) = turn.try_index() else { return Ok(()) };
    let Some((db, lists)) = local.chroma()? else { return Ok(()) };
    let Some(parts) = find(&db, name, lists)? else { return Ok(()) };
    let (options, to) = (Options::read(&db, &parts)?, applied(&db, &parts.table)?);
    drop(db);
    update(local, &parts, &options, to, Some(turn))
}

/// Puts all waiting writes into the index, however few they are.
pub fn finish(local: &Local, name: &str, turn: &Turn) -> Result<()> {
    let Some((db, lists)) = local.chroma()? else { return Ok(()) };
    let Some(parts) = find(&db, name, lists)? else { return Ok(()) };
    let (options, to) = (Options::read(&db, &parts)?, applied(&db, &parts.table)?);
    drop(db);
    let _writing = turn.write_all()?;
    update(local, &parts, &options, to, None)
}

/// Whether the index can be added to. Where it is damaged or gone, that is only so when no drawer
/// was in it, because all that there are wait in the queue.
fn can_grow(
    local: &Local,
    db: &Connection,
    parts: &Parts,
    folder: &Path,
    listed: Result<()>,
    fates: &HashMap<String, Fate>,
) -> Result<bool> {
    let why = match index::check(db, parts, folder).and_then(|any| listed.map(|()| any)) {
        Ok(true) => return Ok(true),
        Ok(false) => "is gone".to_owned(),
        Err(e) => format!("cannot be read ({e:#})"),
    };
    if local.repairing.load(Ordering::Relaxed) {
        return Ok(false);
    }
    let mut find = db.prepare("SELECT embedding_id FROM embeddings WHERE segment_id = ?1")?;
    let mut rows = find.query([&parts.table])?;
    let mut lost = 0;
    while let Some(row) = rows.next()? {
        let fate = fates.get(row.get_ref(0)?.as_str()?);
        lost += usize::from(fate.is_none_or(|fate| fate.vector.is_none()));
    }
    ensure!(
        lost == 0,
        "Chroma's vector index {why}, and {lost} drawers were in it. New drawers wait until \
         `rustypalace repair` has made it again"
    );
    Ok(false)
}

/// Brings back an index that a program had moved away when it was stopped. Returns where it would
/// have been.
pub fn bring_back(local: &Local, parts: &Parts, folder: &Path) -> Result<PathBuf> {
    let old = local.folder.join(".mempalace").join(format!("index-{}.old", parts.vectors));
    if !folder.exists() && old.exists() {
        std::fs::rename(&old, folder)?;
    }
    Ok(old)
}

/// Puts the writes up to `to` into the index. With `turn`, others may write until the new index
/// takes its place. Without, the caller has the turn to write.
pub fn update(
    local: &Local,
    parts: &Parts,
    options: &Options,
    to: i64,
    turn: Option<&Turn>,
) -> Result<()> {
    let (db, _) = local.chroma()?.context("the palace is gone")?;
    let folder = local.folder.join(&parts.vectors);
    let work = local.folder.join(".mempalace");
    let old = bring_back(local, parts, &folder)?;
    let from = applied(&db, &parts.vectors)?;
    if from >= to {
        return Ok(()); // Another task of this process did it while this one waited.
    }
    let (mut notes, listed) = match Notes::read(&folder) {
        Ok(notes) => (notes, Ok(())),
        Err(_) if !folder.join(NOTES).exists() => (Notes::default(), Ok(())),
        Err(e) => (Notes::default(), Err(e)),
    };

    let mut fates: HashMap<String, Fate> = HashMap::new();
    {
        let mut find = db.prepare(
            "SELECT seq_id, operation, id, vector IS NOT NULL FROM embeddings_queue
             WHERE topic = ?1 AND seq_id > ?2 AND seq_id <= ?3 ORDER BY seq_id",
        )?;
        let mut rows = find.query((parts.topic(), from, to))?;
        while let Some(row) = rows.next()? {
            let (number, kind, id): (i64, _, String) =
                (row.get(0)?, Kind::of(row.get(1)?)?, row.get(2)?);
            let fate = fates.entry(id).or_insert_with_key(|id| {
                let known = notes.id_to_label.contains_key(id);
                Fate { known, ..Fate::default() }
            });
            let stored = fate.vector.is_some() || (fate.known && !fate.dropped);
            match kind {
                Kind::Delete => {
                    fate.vector = None;
                    fate.dropped = fate.known;
                }
                Kind::Add if stored => {}
                Kind::Update if !stored => {}
                _ if row.get(3)? => fate.vector = Some(number),
                _ => {}
            }
            fate.last = number;
        }
    }
    let had = can_grow(local, &db, parts, &folder, listed, &fates).inspect_err(|_| {
        local.refused.lock().unwrap().insert(parts.vectors.clone(), stamp(&folder));
    })?;
    if !had {
        // Nothing is known of the vectors that were there.
        notes = Notes::default();
        fates.values_mut().for_each(|fate| (fate.known, fate.dropped) = (false, false));
    }
    fates.retain(|_, fate| fate.vector.is_some() || fate.dropped);
    room_for_copy(local, &folder)?;

    let mut writing = None;
    if fates.is_empty() {
        writing = turn.map(Turn::write).transpose()?;
    } else {
        let dimension = parts.dimension.context("the collection has no dimension")?;
        let fresh = work.join(format!("index-{}.new", parts.vectors));
        for leftover in [&fresh, &old] {
            if leftover.exists() {
                std::fs::remove_dir_all(leftover)?;
            }
        }
        std::fs::create_dir_all(&fresh)?;
        let done =
            build(&db, options, dimension, &mut notes, &fates, had.then_some(&folder), &fresh)
                .and_then(|()| {
                    writing = turn.map(Turn::write).transpose()?;
                    exchange(&fresh, &folder, &old)
                });
        if done.is_err() {
            let _ = std::fs::remove_dir_all(&fresh);
        }
        done?;
    }
    set_applied(&db, &parts.vectors, to)?;
    drop(writing);
    let _ = std::fs::remove_dir_all(&old);
    purge(db, parts, to, turn)?;
    signal(local)
}

/// Fails when a second copy of an index would fill the disk.
fn room_for_copy(local: &Local, folder: &Path) -> Result<()> {
    let sizes = std::fs::read_dir(folder).into_iter().flatten().flatten();
    let size = sizes.filter_map(|file| Some(file.metadata().ok()?.len())).sum();
    disk::check(&local.folder, size, local.min_free, "a copy of the vector index")
}

/// Deletes the writes before `to` from the queue, if Chroma is told to. With `turn`, others may
/// write in between.
fn purge(mut db: Connection, parts: &Parts, to: i64, turn: Option<&Turn>) -> Result<()> {
    let sql = "SELECT json_extract(config_json_str, '$.automatically_purge')
               FROM embeddings_queue_config LIMIT 1";
    let purge: Option<Option<bool>> = db.query_row(sql, [], |r| r.get(0)).optional()?;
    if !purge.flatten().unwrap_or(false) {
        return Ok(());
    }
    let mut more = true;
    while more {
        let _writing = turn.map(Turn::write).transpose()?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        // Chroma keeps the last write, so that the numbers go on from there.
        let done = to.min(applied(&tx, &parts.table)?);
        let sql = "DELETE FROM embeddings_queue WHERE seq_id IN (
                       SELECT seq_id FROM embeddings_queue WHERE topic = ?1 AND seq_id < ?2
                       ORDER BY seq_id LIMIT 2000)";
        more = tx.execute(sql, (parts.topic(), done))? > 0;
        tx.commit()?;
    }
    Ok(())
}

/// Tells MemPalace of a new index.
fn signal(local: &Local) -> Result<()> {
    // It holds the index in memory, and opens it again when it sees a new time on the database. At
    // the end of some calls it takes the time that the file has then as its own doing, so a change
    // during such a call goes unseen. Hence the time changes more than once.
    for pause in PAUSES {
        std::thread::sleep(Duration::from_millis(pause));
        touch(&local.database())?;
    }
    Ok(())
}

/// Gives a database the present time. Opening it for that would be wrong: closing it again would
/// let go of all the locks that this process has on it.
#[cfg(unix)]
fn touch(path: &Path) -> Result<()> {
    use std::os::unix::ffi::OsStrExt;
    let name = std::ffi::CString::new(path.as_os_str().as_bytes())?;
    // SAFETY: the name ends in a zero and lives until the call returns. No times means now.
    let done = unsafe { libc::utimensat(libc::AT_FDCWD, name.as_ptr(), std::ptr::null(), 0) };
    ensure!(done == 0, "{}: {}", path.display(), std::io::Error::last_os_error());
    Ok(())
}

#[cfg(not(unix))]
fn touch(path: &Path) -> Result<()> {
    let file = std::fs::File::options().append(true).open(path)?;
    Ok(file.set_modified(std::time::SystemTime::now())?)
}

/// Writes the new index to the folder `fresh`.
fn build(
    db: &Connection,
    options: &Options,
    dimension: usize,
    notes: &mut Notes,
    fates: &HashMap<String, Fate>,
    now: Option<&PathBuf>,
    fresh: &Path,
) -> Result<()> {
    // The library only marks a vector as deleted, and never uses its place again. So the places of
    // deleted drawers go to new ones: those of now, and then those of earlier.
    let mut free: Vec<u32> = Vec::new();
    for (id, _) in fates.iter().filter(|(_, fate)| fate.dropped && fate.vector.is_none()) {
        notes.id_to_seq_id.remove(id);
        if let Some(label) = notes.id_to_label.remove(id) {
            notes.label_to_id.remove(&label);
            free.push(label);
        }
    }
    let new = |(id, fate): &(&String, &Fate)| {
        fate.vector.is_some() && !notes.id_to_label.contains_key(*id)
    };
    let wanted = fates.iter().filter(new).count().saturating_sub(free.len());
    let mut more = 0;
    let mut index = match now {
        Some(now) => {
            for file in std::fs::read_dir(now)? {
                let file = file?;
                if file.file_type()?.is_file() {
                    std::fs::copy(file.path(), fresh.join(file.file_name()))?;
                }
            }
            free.extend(index::revive(fresh, dimension, wanted, &notes.label_to_id, &free)?);
            HnswIndex::load(HnswIndexLoadConfig {
                distance_function: options.distance(),
                dimensionality: dimension as i32,
                persist_path: fresh.to_owned(),
                ef_search: 100,
            })?
        }
        None => options.empty(dimension, fates.len(), fresh)?,
    };
    // In a damaged index, some that the list has may not be in the files.
    let listed = notes.id_to_label.len() + free.len();
    more += listed.saturating_sub(index.len());
    let mut writes: Vec<(i64, u32)> = Vec::new();
    let mut order: Vec<(&String, &Fate)> = fates.iter().collect();
    order.sort_by_key(|(_, fate)| fate.last);
    for (id, fate) in order {
        let Some(vector) = fate.vector else { continue };
        let label = *notes.id_to_label.entry(id.clone()).or_insert_with(|| {
            free.pop().unwrap_or_else(|| {
                more += 1;
                notes.total_elements_added += 1;
                notes.total_elements_added
            })
        });
        notes.label_to_id.insert(label, id.clone());
        notes.id_to_seq_id.insert(id.clone(), fate.last as u64);
        writes.push((vector, label));
    }
    for label in free {
        index.delete(label as usize)?;
    }
    let needed = index.len_with_deleted() + more;
    if needed > index.capacity() {
        index.resize(needed.next_power_of_two())?;
    }
    let mut find = db.prepare("SELECT vector FROM embeddings_queue WHERE seq_id = ?1")?;
    for part in writes.chunks(2_000) {
        let mut vectors = Vec::with_capacity(part.len());
        for (number, label) in part {
            let vector = find.query_row([number], |r| Ok(floats(r.get_ref(0)?.as_blob()?)))?;
            ensure!(vector.len() == dimension, "a vector in the queue has another size");
            vectors.push((*label as usize, vector));
        }
        add(&index, &vectors)?;
    }
    save(index, dimension, notes, fresh)
}

/// Adds vectors by their labels, with all processors.
fn add(index: &HnswIndex, vectors: &[(usize, Vec<f32>)]) -> Result<()> {
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let some = |vectors: &[(usize, Vec<f32>)]| -> Result<()> {
        for (label, vector) in vectors {
            index.add(*label, vector)?;
        }
        Ok(())
    };
    // The first few make the graph that the others connect to.
    let alone = if index.len_with_deleted() == 0 { vectors.len().min(100) } else { 0 };
    some(&vectors[..alone])?;
    std::thread::scope(|scope| {
        let parts = vectors[alone..].chunks(vectors.len().div_ceil(workers).max(1));
        let jobs: Vec<_> = parts.map(|part| scope.spawn(|| some(part))).collect();
        jobs.into_iter().try_for_each(|job| job.join().expect("an index thread"))
    })
}

fn save(index: HnswIndex, dimension: usize, notes: &mut Notes, fresh: &Path) -> Result<()> {
    index.save()?;
    drop(index);
    index::trim(fresh, dimension)?;
    notes.dimensionality = Some(dimension as i32);
    // Chroma does without these numbers, but not with one that is too high.
    notes.id_to_seq_id.retain(|_, number| *number <= HIGHEST as u64);
    notes.max_seq_id = notes.max_seq_id.filter(|number| *number <= HIGHEST as u64);
    let mut file = std::io::BufWriter::new(std::fs::File::create(fresh.join(NOTES))?);
    serde_pickle::to_writer(&mut file, notes, Default::default())?;
    file.into_inner()?.sync_all()?;
    for file in std::fs::read_dir(fresh)? {
        std::fs::File::open(file?.path())?.sync_all()?;
    }
    Ok(())
}

/// Where a vector is that goes into an index which is made again.
#[derive(Clone, Copy)]
pub enum Source {
    /// The number of a write in the queue.
    Queue(i64),
    /// A place in the old files.
    Files(u32),
}

/// Makes an index of `vectors` and puts it in the place of the one that there is. It then holds
/// all writes up to `to`. The caller has the turn to write.
pub fn rebuild(
    local: &Local,
    db: Connection,
    parts: &Parts,
    options: &Options,
    vectors: &[(String, Source)],
    rest: Option<&Rest>,
    to: i64,
) -> Result<()> {
    let folder = local.folder.join(&parts.vectors);
    let work = local.folder.join(".mempalace");
    let named = |end: &str| work.join(format!("index-{}.{end}", parts.vectors));
    let (fresh, old) = (named("new"), named("old"));
    for leftover in [&fresh, &old] {
        if leftover.exists() {
            std::fs::remove_dir_all(leftover)?;
        }
    }
    room_for_copy(local, &folder)?;
    let done = || -> Result<()> {
        let dimension = parts.dimension.context("the collection has no dimension")?;
        std::fs::create_dir_all(&fresh)?;
        let index = options.empty(dimension, vectors.len(), &fresh)?;
        let mut notes = Notes::default();
        let mut find = db.prepare("SELECT vector FROM embeddings_queue WHERE seq_id = ?1")?;
        for part in vectors.chunks(2_000) {
            let mut found = Vec::with_capacity(part.len());
            for (id, source) in part {
                let vector = match (source, rest) {
                    (Source::Queue(number), _) => {
                        find.query_row([number], |r| Ok(floats(r.get_ref(0)?.as_blob()?)))?
                    }
                    (Source::Files(place), Some(rest)) => rest.vector(*place)?,
                    (Source::Files(_), None) => bail!("the old index is not open"),
                };
                ensure!(vector.len() == dimension, "a vector in the queue has another size");
                notes.total_elements_added += 1;
                let label = notes.total_elements_added;
                notes.id_to_label.insert(id.clone(), label);
                notes.label_to_id.insert(label, id.clone());
                notes.id_to_seq_id.insert(id.clone(), to as u64);
                found.push((label as usize, vector));
            }
            add(&index, &found)?;
        }
        save(index, dimension, &mut notes, &fresh)
    };
    let done = match vectors.is_empty() {
        // Without vectors there is no index. The damaged one only stands in the way.
        true if folder.exists() => {
            Ok(std::fs::create_dir_all(&work).and_then(|()| std::fs::rename(&folder, &old))?)
        }
        true => Ok(()),
        false => done().and_then(|()| exchange(&fresh, &folder, &old)),
    };
    if done.is_err() {
        let _ = std::fs::remove_dir_all(&fresh);
    }
    done?;
    set_applied(&db, &parts.vectors, to)?;
    purge(db, parts, to, None)?;
    signal(local)?;
    let _ = std::fs::remove_dir_all(&old);
    local.refused.lock().unwrap().remove(&parts.vectors);
    Ok(())
}

/// Puts the folder `fresh` in the place of `folder`, and the one that was there in `old`.
pub fn exchange(fresh: &Path, folder: &Path, old: &Path) -> Result<()> {
    if !folder.exists() {
        return Ok(std::fs::rename(fresh, folder)?);
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::ffi::OsStrExt;
        let name = |p: &Path| std::ffi::CString::new(p.as_os_str().as_bytes());
        let (a, b) = (name(fresh)?, name(folder)?);
        let at = libc::AT_FDCWD;
        // SAFETY: both names are strings that end in a zero and live until the call returns.
        let done =
            unsafe { libc::renameat2(at, a.as_ptr(), at, b.as_ptr(), libc::RENAME_EXCHANGE) };
        if done == 0 {
            return Ok(std::fs::rename(fresh, old)?);
        }
    }
    // Not every file system can exchange two folders. If this stops between the two steps, the
    // next write finds the old folder and puts it back.
    std::fs::rename(folder, old)?;
    std::fs::rename(fresh, folder)?;
    Ok(())
}
