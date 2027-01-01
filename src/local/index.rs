//! Search in Chroma's vector index. The index stays on the disk, and a search reads only the part
//! it needs, so a palace may be much larger than the memory.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, ensure};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};

use super::chroma::{HIGHEST, Kind, Parts, applied};
use super::names::Names;
use crate::memory::{dot, unit};

/// Up to this many vectors are all compared. Beyond that, a search follows the index's graph.
const SCAN: usize = 50_000;

/// Chroma's list of ids, which it keeps beside the index.
#[derive(Default, Serialize, Deserialize)]
pub struct Notes {
    pub dimensionality: Option<i32>,
    pub total_elements_added: u32,
    pub max_seq_id: Option<u64>,
    pub id_to_label: HashMap<String, u32>,
    pub label_to_id: HashMap<u32, String>,
    pub id_to_seq_id: HashMap<String, u64>,
}

pub const NOTES: &str = "index_metadata.pickle";
const DATA: &str = "data_level0.bin";
const LINKS: &str = "link_lists.bin";
const LENGTHS: &str = "length.bin";
/// A healthy file of links is far smaller than the vectors. A fault in old versions of Chroma
/// let it grow until the disk was full.
const BLOATED: u64 = 10;
const BLOATED_FROM: u64 = 64 << 20;
/// A write is still going on when the last one was less than this ago.
const MOMENT: Duration = Duration::from_secs(2);
/// Files that were written this lately have to stay the same for a while to count as quiet.
const LATELY: Duration = Duration::from_secs(30);
const QUIET: Duration = Duration::from_millis(500);
/// How often, and after how many milliseconds, files that are being written are opened again.
const TRIES: usize = 5;
const PAUSE: u64 = 100;

impl Notes {
    pub fn read(folder: &Path) -> Result<Self> {
        let file = BufReader::with_capacity(1 << 20, file(folder, NOTES)?);
        let options = serde_pickle::DeOptions::new().replace_unresolved_globals();
        serde_pickle::from_reader(file, options).context("the list of ids cannot be read")
    }
}

const HEADER: &str = "header.bin";

fn file(folder: &Path, name: &str) -> Result<File> {
    File::open(folder.join(name)).with_context(|| format!("cannot open {name}"))
}

/// Tells whether an index is still the one that was opened. A repair can put another one in its
/// place that holds the same writes.
pub type Stamp = Option<(SystemTime, u64)>;

pub fn stamp(folder: &Path) -> Stamp {
    let about = folder.join(NOTES).metadata().ok()?;
    Some((about.modified().ok()?, about.len()))
}

/// Changes with each write to the files of an index. Chroma writes them in place, one after the
/// other, and until it is done they look damaged.
pub fn traces(folder: &Path) -> Vec<Option<(SystemTime, u64)>> {
    let trace = |name: &&str| {
        let about = folder.join(name).metadata().ok()?;
        Some((about.modified().ok()?, about.len()))
    };
    [HEADER, DATA, LENGTHS, LINKS, NOTES].iter().map(trace).collect()
}

/// Whether a program wrote to the files less than `ago` before now.
fn written_since(folder: &Path, ago: Duration) -> bool {
    let last = traces(folder).into_iter().flatten().map(|(at, _)| at).max();
    // A time in the future comes from a clock that was set back, and tells nothing.
    last.is_some_and(|at| at.elapsed().map_or(true, |passed| passed < ago))
}

/// Whether the files are still as they were at `before`, and nobody is about to change them.
pub fn is_quiet(folder: &Path, before: &[Option<(SystemTime, u64)>]) -> bool {
    if written_since(folder, LATELY) {
        std::thread::sleep(QUIET);
    }
    traces(folder) == before
}

/// How large the file of links is, when that is far more than it can need.
pub fn bloat(folder: &Path) -> Option<u64> {
    let size = |name: &str| folder.join(name).metadata().map_or(0, |m| m.len());
    let links = size(LINKS);
    (links > BLOATED_FROM && links / BLOATED > size(DATA)).then_some(links)
}

#[cfg(unix)]
fn read_at(file: &File, bytes: &mut [u8], at: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, bytes, at)
}

#[cfg(windows)]
fn read_at(file: &File, mut bytes: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !bytes.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_read(file, bytes, at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        (bytes, at) = (&mut bytes[n..], at + n as u64);
    }
    Ok(())
}

/// A vector's distance and its place in the file. Orders by distance.
#[derive(Clone, Copy, PartialEq)]
struct Near(f32, u32);

impl Eq for Near {}

impl Ord for Near {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

impl PartialOrd for Near {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Keeps the `limit` smallest.
fn keep(heap: &mut BinaryHeap<Near>, limit: usize, near: Near) {
    if heap.len() < limit {
        heap.push(near);
    } else if heap.peek().is_some_and(|worst| near < *worst) {
        heap.pop();
        heap.push(near);
    }
}

/// Where the parts of an element are.
struct Shape {
    count: usize,
    size: usize,
    label_at: usize,
    vector_at: usize,
    top: i32,
    enter: u32,
}

impl Shape {
    /// Reads the header, and checks that it fits the data.
    fn read(folder: &Path, dimension: usize, bytes: u64) -> Result<Self> {
        let mut header = [0; 60];
        file(folder, HEADER)?.read_exact(&mut header).context("header.bin ends too early")?;
        let word = |at: usize| u32::from_le_bytes(header[at..at + 4].try_into().unwrap());
        let long = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap()) as usize;
        let (count, size, label_at, vector_at) = (long(20), long(28), long(36), long(44));
        let fits = word(0) == 1
            && size < 1 << 24
            && label_at.checked_add(8).is_some_and(|end| end <= size)
            && vector_at.checked_add(dimension * 4).is_some_and(|end| end <= label_at)
            && vector_at >= 8
            && vector_at.is_multiple_of(4)
            && (count as u64).checked_mul(size as u64).is_some_and(|all| all <= bytes);
        ensure!(fits, "the sizes in header.bin do not fit data_level0.bin");
        Ok(Self { count, size, label_at, vector_at, top: word(52) as i32, enter: word(56) })
    }

    /// What the header must have said, for as much of the data as there is.
    fn guess(dimension: usize, neighbours: usize, bytes: u64) -> Self {
        let vector_at = neighbours * 8 + 4;
        let label_at = vector_at + dimension * 4;
        let size = label_at + 8;
        let count = (bytes / size as u64) as usize;
        Self { count, size, label_at, vector_at, top: 0, enter: 0 }
    }
}

/// The files that hnswlib writes: a header, elements of one size with their nearest neighbours,
/// and the neighbours on the higher levels of the graph.
struct Files {
    data: File,
    count: usize,
    size: usize,
    label_at: usize,
    vector_at: usize,
    dimension: usize,
    /// Whether the vectors have length one.
    even: bool,
    /// How many neighbours an element has on the lowest level, and on the others.
    lowest: usize,
    higher: usize,
    top: i32,
    enter: u32,
    links: Vec<u8>,
    /// Where the neighbours of an element start in `links`.
    starts: HashMap<u32, usize>,
    names: Names,
    /// Where each label is, when they are not in order.
    places: OnceLock<HashMap<u32, u32>>,
}

/// One element, read from the file.
struct Element<'a> {
    files: &'a Files,
    bytes: &'a [u8],
}

impl Element<'_> {
    fn label(&self) -> u32 {
        let at = self.files.label_at;
        u64::from_le_bytes(self.bytes[at..at + 8].try_into().unwrap()) as u32
    }

    fn is_deleted(&self) -> bool {
        self.bytes[2] & 1 == 1
    }

    fn vector(&self) -> Vec<f32> {
        let at = self.files.vector_at;
        floats(&self.bytes[at..at + self.files.dimension * 4])
    }

    /// Cosine distance to a vector of length one.
    fn distance(&self, query: &[f32], space: &mut Vec<f32>) -> f32 {
        let at = self.files.vector_at;
        space.clear();
        let bytes = self.bytes[at..at + self.files.dimension * 4].as_chunks::<4>().0;
        space.extend(bytes.iter().map(|b| f32::from_le_bytes(*b)));
        let dot = dot(query, space);
        if self.files.even {
            return 1.0 - dot;
        }
        let length = space.iter().map(|x| x * x).sum::<f32>().sqrt();
        if length > 0.0 { 1.0 - dot / length } else { 1.0 }
    }

    fn neighbours(&self) -> Vec<u32> {
        self.files.neighbours(&self.bytes[..4 + self.files.lowest * 4])
    }
}

pub fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

impl Files {
    fn open(folder: &Path, dimension: usize, even: bool) -> Result<Self> {
        let data = file(folder, DATA)?;
        let shape = Shape::read(folder, dimension, data.metadata()?.len())?;
        let mut files = Self::with(data, shape, dimension, even, Names::read(folder)?);
        files.read_links(folder)?;
        Ok(files)
    }

    /// Opens what is left of a damaged index, without the links between the vectors.
    /// `neighbours` is how many of them Chroma was told to keep.
    fn salvage(folder: &Path, dimension: usize, neighbours: usize, even: bool) -> Result<Self> {
        let data = file(folder, DATA)?;
        let bytes = data.metadata()?.len();
        let shape = Shape::read(folder, dimension, bytes)
            .unwrap_or_else(|_| Shape::guess(dimension, neighbours, bytes));
        Ok(Self::with(data, shape, dimension, even, Names::read(folder)?))
    }

    /// Reads the links on the higher levels. Only what belongs to the elements is read, because
    /// the file can be far too large.
    fn read_links(&mut self, folder: &Path) -> Result<()> {
        let mut file = BufReader::with_capacity(1 << 20, file(folder, LINKS)?);
        let level = 4 + self.higher * 4;
        for element in 0..self.count as u32 {
            let mut size = [0; 4];
            match file.read_exact(&mut size) {
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                done => done?,
            }
            let size = u32::from_le_bytes(size) as usize;
            if size == 0 {
                continue;
            }
            let at = self.links.len();
            // No element is on more than a few levels.
            let whole = size.is_multiple_of(level) && size / level <= 64;
            ensure!(whole, "the sizes in {LINKS} do not fit");
            self.links.resize(at + size, 0);
            let read = file.read_exact(&mut self.links[at..]);
            read.with_context(|| format!("{LINKS} ends too early"))?;
            self.starts.insert(element, at);
        }
        Ok(())
    }

    fn with(data: File, shape: Shape, dimension: usize, even: bool, names: Names) -> Self {
        let Shape { count, size, label_at, vector_at, top, enter } = shape;
        let lowest = vector_at / 4 - 1;
        Self {
            data,
            count,
            size,
            label_at,
            vector_at,
            dimension,
            even,
            lowest,
            higher: lowest / 2,
            top,
            enter,
            links: Vec::new(),
            starts: HashMap::new(),
            names,
            places: OnceLock::new(),
        }
    }

    fn read<'a>(&'a self, place: u32, bytes: &'a mut Vec<u8>) -> Result<Element<'a>> {
        bytes.resize(self.size, 0);
        read_at(&self.data, bytes, u64::from(place) * self.size as u64)?;
        Ok(Element { files: self, bytes })
    }

    fn neighbours(&self, bytes: &[u8]) -> Vec<u32> {
        let (words, _) = bytes.as_chunks::<4>();
        let count = usize::from(u16::from_le_bytes([bytes[0], bytes[1]]));
        let all = words[1..].iter().take(count).map(|b| u32::from_le_bytes(*b));
        all.filter(|n| (*n as usize) < self.count).collect()
    }

    fn above(&self, element: u32, level: i32) -> Vec<u32> {
        let size = 4 + self.higher * 4;
        let start = self.starts.get(&element).map(|start| start + (level as usize - 1) * size);
        let bytes = start.and_then(|start| self.links.get(start..start + size));
        bytes.map_or(vec![], |bytes| self.neighbours(bytes))
    }

    /// Where the vector of an id is.
    fn place(&self, id: &str) -> Result<Option<u32>> {
        let Some(label) = self.names.label(id) else { return Ok(None) };
        let mut bytes = Vec::new();
        // Labels count from one, in the order in which the vectors came.
        if let Some(guess) = label.checked_sub(1).filter(|g| (*g as usize) < self.count)
            && self.read(guess, &mut bytes)?.label() == label
        {
            return Ok(Some(guess));
        }
        if self.places.get().is_none() {
            let mut places = HashMap::new();
            self.scan(0, self.count, |place, element| {
                places.insert(element.label(), place);
            })?;
            let _ = self.places.set(places);
        }
        Ok(self.places.get().and_then(|p| p.get(&label)).copied())
    }

    /// Reads a range of elements in order.
    fn scan(&self, from: usize, to: usize, mut see: impl FnMut(u32, &Element<'_>)) -> Result<()> {
        let part = ((1 << 20) / self.size).max(1);
        let mut bytes = vec![0; part * self.size];
        for start in (from..to).step_by(part) {
            let n = part.min(to - start);
            read_at(&self.data, &mut bytes[..n * self.size], (start * self.size) as u64)?;
            for (i, bytes) in bytes[..n * self.size].chunks_exact(self.size).enumerate() {
                see((start + i) as u32, &Element { files: self, bytes });
            }
        }
        Ok(())
    }

    /// Compares every vector.
    fn all(&self, query: &[f32], limit: usize, skip: &HashSet<u32>) -> Result<Vec<(f32, String)>> {
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
        let part = self.count.div_ceil(workers).max(1_000);
        let search = |start: usize| -> Result<_> {
            let (mut best, mut space) = (BinaryHeap::new(), Vec::new());
            self.scan(start, (start + part).min(self.count), |_, element| {
                let label = element.label();
                if self.is_shown(element, label, skip) {
                    keep(&mut best, limit, Near(element.distance(query, &mut space), label));
                }
            })?;
            Ok(best)
        };
        let found = std::thread::scope(|scope| {
            let starts = (0..self.count).step_by(part);
            let jobs: Vec<_> = starts.map(|start| scope.spawn(move || search(start))).collect();
            jobs.into_iter().map(|job| job.join().expect("a search thread")).collect::<Vec<_>>()
        });
        let mut best = BinaryHeap::new();
        for part in found {
            part?.into_iter().for_each(|near| keep(&mut best, limit, near));
        }
        let named = |n: Near| Some((n.0, self.names.id(n.1)?.to_owned()));
        Ok(best.into_iter().filter_map(named).collect())
    }

    /// Follows the graph from neighbour to neighbour, and keeps `width` candidates.
    fn walk(&self, query: &[f32], width: usize, skip: &HashSet<u32>) -> Result<Vec<(f32, String)>> {
        let (mut bytes, mut space) = (Vec::new(), Vec::new());
        let mut current = self.enter;
        let mut nearest = self.read(current, &mut bytes)?.distance(query, &mut space);
        for level in (1..=self.top).rev() {
            loop {
                let before = current;
                for next in self.above(before, level) {
                    let distance = self.read(next, &mut bytes)?.distance(query, &mut space);
                    if distance < nearest {
                        (nearest, current) = (distance, next);
                    }
                }
                if current == before {
                    break;
                }
            }
        }
        let mut seen = vec![false; self.count];
        let mut best: BinaryHeap<Near> = BinaryHeap::new();
        // Places that were found, with their neighbours, the nearest first.
        let mut open: BinaryHeap<Reverse<Near>> = BinaryHeap::new();
        let mut links: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut labels: HashMap<u32, u32> = HashMap::new();
        let mut next = vec![current];
        seen[current as usize] = true;
        loop {
            for place in next {
                let element = self.read(place, &mut bytes)?;
                let distance = element.distance(query, &mut space);
                if best.len() >= width && best.peek().is_some_and(|worst| distance >= worst.0) {
                    continue;
                }
                open.push(Reverse(Near(distance, place)));
                links.insert(place, element.neighbours());
                let label = element.label();
                if self.is_shown(&element, label, skip) {
                    labels.insert(place, label);
                    keep(&mut best, width, Near(distance, place));
                }
            }
            let Some(Reverse(near)) = open.pop() else { break };
            if best.len() >= width && best.peek().is_some_and(|worst| near.0 > worst.0) {
                break;
            }
            next = links.remove(&near.1).unwrap_or_default();
            next.retain(|n| !std::mem::replace(&mut seen[*n as usize], true));
        }
        let named = |n: Near| Some((n.0, self.names.id(*labels.get(&n.1)?)?.to_owned()));
        Ok(best.into_iter().filter_map(named).collect())
    }

    /// The labels of all vectors that are whole.
    fn labels(&self) -> Result<HashSet<u32>> {
        let mut labels = HashSet::with_capacity(self.count);
        self.scan(0, self.count, |_, element| {
            if !element.is_deleted() && element.vector().iter().all(|x| x.is_finite()) {
                labels.insert(element.label());
            }
        })?;
        Ok(labels)
    }

    fn is_shown(&self, element: &Element<'_>, label: u32, skip: &HashSet<u32>) -> bool {
        !element.is_deleted() && !skip.contains(&label) && self.names.id(label).is_some()
    }
}

/// The vectors of one collection: those in Chroma's files, and the writes that wait to go there.
pub struct Index {
    segment: String,
    /// The last write that the files hold, and the last one that was read from the queue.
    written: i64,
    read: i64,
    files: Option<Files>,
    /// Newer vectors by id. `None` for a drawer that was deleted.
    fresh: HashMap<String, Option<Box<[f32]>>>,
    /// The labels in the files that these replace.
    replaced: HashSet<u32>,
    /// Which files were opened.
    stamp: Stamp,
    /// Why the files cannot be used, and whether that is only because a program is writing them.
    broken: Option<String>,
    writing: bool,
    /// How many drawers there are, and how many of them have no vector.
    rows: usize,
    missing: usize,
}

impl Index {
    fn last(db: &Connection, parts: &Parts) -> Result<i64> {
        // The table's segment holds every write of this collection by now.
        applied(db, &parts.table)
    }

    pub fn is_current(&self, db: &Connection, parts: &Parts, palace: &Path) -> Result<bool> {
        Ok(self.segment == parts.vectors
            && self.written == applied(db, &parts.vectors)?
            && self.read == Self::last(db, parts)?
            && self.stamp == stamp(&palace.join(&parts.vectors)))
    }

    /// Whether `slot` has the files that are in the palace now.
    pub fn is_open(
        slot: &Option<Self>,
        db: &Connection,
        parts: &Parts,
        palace: &Path,
    ) -> Result<bool> {
        let written = applied(db, &parts.vectors)?;
        Ok(slot.as_ref().is_some_and(|i| {
            i.segment == parts.vectors
                && i.written == written
                && i.stamp == stamp(&palace.join(&parts.vectors))
        }))
    }

    /// Opens the files, which takes long for a large index. Nobody can write meanwhile if `db` has
    /// a transaction, so it should have none. Searches `refresh` what this returns.
    pub fn open(db: &Connection, parts: &Parts, palace: &Path) -> Result<Self> {
        let written = applied(db, &parts.vectors)?;
        let folder = palace.join(&parts.vectors);
        let mut now = stamp(&folder);
        let mut opened = open(db, parts, &folder);
        let mut writing = false;
        for _ in 0..TRIES {
            writing = opened.is_err() && written_since(&folder, MOMENT);
            if !writing {
                break;
            }
            std::thread::sleep(Duration::from_millis(PAUSE));
            now = stamp(&folder);
            opened = open(db, parts, &folder);
        }
        let (files, broken) = match opened {
            Ok(files) => (files, None),
            Err(e) => (None, Some(format!("{e:#}"))),
        };
        if let Some(files) = &files {
            files.names.label(""); // Puts the ids in order, for the first search.
        }
        Ok(Self {
            segment: parts.vectors.clone(),
            written,
            read: written,
            files,
            fresh: HashMap::new(),
            replaced: HashSet::new(),
            stamp: now,
            writing: writing && broken.is_some(),
            broken,
            rows: 0,
            missing: 1, // Not known yet.
        })
    }

    /// Reads what changed since the last search, or everything if the files were written again.
    pub fn refresh(
        slot: &mut Option<Self>,
        db: &Connection,
        parts: &Parts,
        palace: &Path,
    ) -> Result<()> {
        let last = Self::last(db, parts)?;
        let usable = slot.as_ref().is_some_and(|i| i.read <= last);
        if !usable || !Self::is_open(slot, db, parts, palace)? {
            *slot = Some(Self::open(db, parts, palace)?);
        }
        let index = slot.as_mut().context("the index was just opened")?;
        index.catch_up(db, parts, last)?;
        index.read = last;
        // New drawers come with their vectors, so none are missed later that were not before.
        if index.missing > 0 {
            let sql = "SELECT count(*) FROM embeddings WHERE segment_id = ?1";
            let rows: i64 = db.query_row(sql, [&parts.table], |r| r.get(0))?;
            index.rows = rows as usize;
            index.missing = index.rows.saturating_sub(index.len());
        }
        Ok(())
    }

    /// How many vectors there are.
    pub fn len(&self) -> usize {
        let old = self.files.as_ref().map_or(0, |f| f.names.len().min(f.count));
        let fresh = self.fresh.values().filter(|v| v.is_some()).count();
        old.saturating_sub(self.replaced.len()) + fresh
    }

    /// What is wrong, in words for the user. An index that is gone is no problem as long as no
    /// drawer needs it.
    pub fn problem(&self) -> Option<String> {
        if self.missing == 0 {
            return None;
        }
        let (missing, rows) = (self.missing, self.rows);
        if self.writing {
            return Some(format!(
                "search by meaning misses {missing} of {rows} drawers at this moment, because \
                 another program is writing Chroma's vector index. Search again when it is done"
            ));
        }
        let why = match (&self.broken, &self.files) {
            (Some(why), _) => format!(", because Chroma's vector index cannot be read ({why})"),
            (None, None) if self.written > 0 => ", because Chroma's vector index is gone".into(),
            _ => String::new(),
        };
        Some(format!(
            "{missing} of {rows} drawers have no vector{why}, so search by meaning misses them. \
             Run `rustypalace repair`"
        ))
    }

    pub fn broken(&self) -> Option<&str> {
        self.broken.as_deref()
    }

    /// Why Chroma cannot open files that can still be searched here.
    pub fn closed_to_chroma(&self, folder: &Path) -> Option<String> {
        let files = self.files.as_ref()?;
        let notes = match Notes::read(folder) {
            Ok(notes) => notes,
            Err(e) => return Some(format!("{e:#}")),
        };
        let highest = notes.id_to_seq_id.values().chain(&notes.max_seq_id).max();
        if let Some(number) = highest.filter(|number| **number > HIGHEST as u64) {
            return Some(format!("the list of ids has the number {number}, which is too high"));
        }
        let lengths = folder.join(LENGTHS).metadata().map_or(0, |m| m.len());
        (lengths < files.count as u64 * 4).then(|| format!("{LENGTHS} ends too early"))
    }

    /// The labels of all vectors in the files that can be used.
    pub fn labels(&self) -> Result<HashSet<u32>> {
        let Some(files) = &self.files else { return Ok(HashSet::new()) };
        files.labels()
    }

    /// Whether a drawer has a vector. `labels` are those of the files.
    pub fn has(&self, id: &str, labels: &HashSet<u32>) -> bool {
        match self.fresh.get(id) {
            Some(vector) => vector.is_some(),
            None => {
                let label = self.files.as_ref().and_then(|f| f.names.label(id));
                label.is_some_and(|label| labels.contains(&label))
            }
        }
    }

    /// Reads the writes up to `last` from the queue. Newer ones are not in the table yet.
    fn catch_up(&mut self, db: &Connection, parts: &Parts, last: i64) -> Result<()> {
        let mut find = db.prepare(
            "SELECT operation, id, vector, encoding FROM embeddings_queue
             WHERE topic = ?1 AND seq_id > ?2 AND seq_id <= ?3
             AND (vector IS NOT NULL OR operation = 3) ORDER BY seq_id",
        )?;
        let mut rows = find.query((parts.topic(), self.read, last))?;
        while let Some(row) = rows.next()? {
            let (kind, id) = (Kind::of(row.get(0)?)?, row.get::<_, String>(1)?);
            let known = match self.fresh.get(&id) {
                Some(vector) => vector.is_some(),
                None => match &self.files {
                    Some(files) => files.place(&id)?.is_some(),
                    None => false,
                },
            };
            let ignored = (kind == Kind::Add && known) || (kind == Kind::Update && !known);
            let encoding: Option<String> = row.get(3)?;
            if ignored || encoding.is_some_and(|e| e != "FLOAT32") {
                continue;
            }
            let vector = match row.get_ref(2)?.as_blob_or_null()? {
                // A vector of zeros has no direction. It stays, and counts as unrelated.
                Some(bytes) if kind != Kind::Delete => {
                    let vector = floats(bytes);
                    Some(unit(&vector).unwrap_or_else(|| vector.into()))
                }
                _ => None,
            };
            if let Some(label) = self.files.as_ref().and_then(|f| f.names.label(&id)) {
                self.replaced.insert(label);
            }
            self.fresh.insert(id, vector);
        }
        Ok(())
    }

    /// How many vectors are in Chroma's files.
    pub fn saved(&self) -> usize {
        self.files.as_ref().map_or(0, |f| f.names.len())
    }

    /// How many vectors in the files belong to drawers that are gone. Chroma only marks them.
    pub fn dead(&self) -> usize {
        self.files.as_ref().map_or(0, |f| f.count.saturating_sub(f.names.len()))
    }

    pub fn vector(&self, id: &str) -> Result<Option<Vec<f32>>> {
        if let Some(fresh) = self.fresh.get(id) {
            return Ok(fresh.as_ref().map(|v| v.to_vec()));
        }
        let Some(files) = &self.files else { return Ok(None) };
        let Some(place) = files.place(id)? else { return Ok(None) };
        let vector = files.read(place, &mut Vec::new())?.vector();
        Ok(Some(match files.even {
            true => vector,
            false => unit(&vector).map_or(vector, |v| v.to_vec()),
        }))
    }

    /// Cosine distance of a drawer. `None` when it has no vector.
    pub fn distance(&self, query: &[f32], id: &str) -> Result<Option<f64>> {
        let Some(query) = unit(query) else { return Ok(None) };
        Ok(self.vector(id)?.map(|v| 1.0 - f64::from(dot(&query, &v))))
    }

    /// Gives every vector to `take`, some at a time and from several threads.
    pub fn each(&self, take: impl Fn(&[(&str, Vec<f32>)]) + Sync) -> Result<()> {
        const PART: usize = 1_000;
        let fresh =
            self.fresh.iter().filter_map(|(id, v)| Some((id.as_str(), v.as_ref()?.to_vec())));
        take(&fresh.collect::<Vec<_>>());
        let Some(files) = &self.files else { return Ok(()) };
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
        let part = files.count.div_ceil(workers).max(PART);
        let read = &|start: usize| -> Result<()> {
            let mut some = Vec::with_capacity(PART);
            files.scan(start, (start + part).min(files.count), |_, element| {
                let label = element.label();
                if files.is_shown(element, label, &self.replaced) {
                    some.extend(files.names.id(label).map(|id| (id, element.vector())));
                }
                if some.len() == PART {
                    take(&some);
                    some.clear();
                }
            })?;
            take(&some);
            Ok(())
        };
        std::thread::scope(|scope| {
            let starts = (0..files.count).step_by(part);
            let jobs: Vec<_> = starts.map(|start| scope.spawn(move || read(start))).collect();
            jobs.into_iter().try_for_each(|job| job.join().expect("a reading thread"))
        })
    }

    /// The nearest of these drawers, compared one by one.
    pub fn among(&self, query: &[f32], ids: &[String], limit: usize) -> Result<Vec<(String, f64)>> {
        let Some(query) = unit(query) else { return Ok(vec![]) };
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
        let search = |ids: &[String]| -> Result<Vec<(f32, String)>> {
            let mut found = Vec::new();
            for id in ids {
                if let Some(vector) = self.vector(id)? {
                    found.push((1.0 - dot(&query, &vector), id.clone()));
                }
            }
            sort(&mut found, limit);
            Ok(found)
        };
        let parts = std::thread::scope(|scope| {
            let parts = ids.chunks(ids.len().div_ceil(workers).max(500));
            let jobs: Vec<_> = parts.map(|part| scope.spawn(|| search(part))).collect();
            jobs.into_iter().map(|job| job.join().expect("a search thread")).collect::<Vec<_>>()
        });
        let mut found = Vec::new();
        for part in parts {
            found.extend(part?);
        }
        sort(&mut found, limit);
        Ok(found.into_iter().map(|(d, id)| (id, f64::from(d))).collect())
    }

    /// The nearest drawers of the whole collection. `width` is how many candidates a search in
    /// the graph keeps, at least.
    pub fn nearest(&self, query: &[f32], limit: usize, width: usize) -> Result<Vec<(String, f64)>> {
        let Some(query) = unit(query) else { return Ok(vec![]) };
        let mut found: Vec<(f32, String)> = self
            .fresh
            .iter()
            .filter_map(|(id, v)| Some((1.0 - dot(&query, v.as_ref()?), id.clone())))
            .collect();
        if let Some(files) = &self.files {
            let old = match files.count <= SCAN || limit * 20 >= files.count || width == usize::MAX
            {
                true => files.all(&query, limit, &self.replaced)?,
                false => files.walk(&query, width.max(limit), &self.replaced)?,
            };
            found.extend(old);
        }
        sort(&mut found, limit);
        Ok(found.into_iter().map(|(d, id)| (id, f64::from(d))).collect())
    }
}

/// Opens the files of a collection's index. `None` when Chroma has written none.
fn open(db: &Connection, parts: &Parts, folder: &Path) -> Result<Option<Files>> {
    let Some(dimension) = parts.dimension.filter(|_| holds_files(folder)) else { return Ok(None) };
    // Chroma makes empty files at first. The list of ids comes with the first vectors.
    if !folder.join(NOTES).exists() && applied(db, &parts.vectors)? == 0 {
        return Ok(None);
    }
    Files::open(folder, dimension, space(db, parts)? == "cosine").map(Some)
}

/// Whether there is anything of an index in this folder.
pub fn holds_files(folder: &Path) -> bool {
    [NOTES, HEADER, DATA].iter().any(|name| folder.join(name).is_file())
}

/// Fails when the files of an index cannot be used. Returns whether there are any.
pub fn check(db: &Connection, parts: &Parts, folder: &Path) -> Result<bool> {
    Ok(open(db, parts, folder)?.is_some())
}

/// How many vectors the files hold, deleted ones included.
pub fn elements(folder: &Path) -> usize {
    let mut header = [0; 28];
    let read = file(folder, HEADER).and_then(|mut file| Ok(file.read_exact(&mut header)?));
    read.map_or(0, |()| u64::from_le_bytes(header[20..].try_into().unwrap()) as usize)
}

/// Cuts off the empty room at the end of the files that hnswlib has just written, which can be half
/// of them. Chroma does not write it either.
pub fn trim(folder: &Path, dimension: usize) -> Result<()> {
    let open = |name: &str| File::options().write(true).open(folder.join(name));
    let (data, lengths) = (open(DATA)?, open(LENGTHS)?);
    let shape = Shape::read(folder, dimension, data.metadata()?.len())?;
    data.set_len((shape.count * shape.size) as u64)?;
    if lengths.metadata()?.len() > shape.count as u64 * 4 {
        lengths.set_len(shape.count as u64 * 4)?;
    }
    Ok(())
}

/// Takes the mark off up to `wanted` deleted vectors, so that others can be written over them.
/// Returns their labels. `names` are the labels in use, and `free` those that are free already.
/// The files must be a copy that nobody has opened.
pub fn revive(
    folder: &Path,
    dimension: usize,
    wanted: usize,
    names: &HashMap<u32, String>,
    free: &[u32],
) -> Result<Vec<u32>> {
    let path = folder.join(DATA);
    let mut data = File::options().read(true).write(true).open(&path)?;
    let shape = Shape::read(folder, dimension, data.metadata()?.len())?;
    let wanted = wanted.min(shape.count.saturating_sub(names.len() + free.len()));
    let part = ((1 << 20) / shape.size).max(1);
    let (mut bytes, mut labels) = (vec![0; part * shape.size], Vec::new());
    for start in (0..shape.count).step_by(part) {
        if labels.len() >= wanted {
            break;
        }
        let at = (start * shape.size) as u64;
        let bytes = &mut bytes[..part.min(shape.count - start) * shape.size];
        read_at(&data, bytes, at)?;
        let before = labels.len();
        for element in bytes.chunks_exact_mut(shape.size) {
            let label = &element[shape.label_at..shape.label_at + 8];
            let label = u64::from_le_bytes(label.try_into().unwrap()) as u32;
            if labels.len() < wanted && element[2] & 1 == 1 && !names.contains_key(&label) {
                element[2] &= !1;
                labels.push(label);
            }
        }
        if labels.len() > before {
            data.seek(SeekFrom::Start(at))?;
            data.write_all(bytes)?;
        }
    }
    Ok(labels)
}

/// The vectors of a damaged index that can still be read.
pub struct Rest(Files);

impl Rest {
    pub fn open(db: &Connection, parts: &Parts, folder: &Path, neighbours: usize) -> Result<Self> {
        let dimension = parts.dimension.context("the collection has no dimension")?;
        let even = space(db, parts)? == "cosine";
        Files::salvage(folder, dimension, neighbours, even).map(Self)
    }

    /// Where the vector of each drawer is.
    pub fn places(&self) -> Result<HashMap<String, u32>> {
        let mut places = HashMap::new();
        self.0.scan(0, self.0.count, |place, element| {
            let vector = element.vector();
            let whole = vector.iter().all(|x| x.is_finite()) && vector.iter().any(|x| *x != 0.0);
            if whole
                && !element.is_deleted()
                && let Some(id) = self.0.names.id(element.label())
            {
                places.insert(id.to_owned(), place);
            }
        })?;
        Ok(places)
    }

    pub fn vector(&self, place: u32) -> Result<Vec<f32>> {
        Ok(self.0.read(place, &mut Vec::new())?.vector())
    }
}

/// Orders by distance, and keeps the first `limit`.
fn sort(found: &mut Vec<(f32, String)>, limit: usize) {
    let order =
        |a: &(f32, String), b: &(f32, String)| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1));
    if found.len() > limit && limit > 0 {
        found.select_nth_unstable_by(limit - 1, order);
    }
    found.truncate(limit);
    found.sort_by(order);
}

/// How the collection measures distances. Only MemPalace's first versions left this to Chroma.
pub fn space(db: &Connection, parts: &Parts) -> Result<String> {
    let own = "$.keys.\"#embedding\".float_list.vector_index.config.space";
    let sql = "SELECT COALESCE(json_extract(schema_str, ?2),
                   (SELECT str_value FROM collection_metadata
                    WHERE collection_id = ?1 AND key = 'hnsw:space'), 'l2')
               FROM collections WHERE id = ?1";
    Ok(db.query_row(sql, (&parts.collection, own), |r| r.get(0))?)
}
