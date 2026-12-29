//! Search in Chroma's vector index. The index stays on the disk, and a search reads only the part
//! it needs, so a palace may be much larger than the memory.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};

use super::chroma::{Kind, Parts, applied};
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

impl Notes {
    pub fn read(folder: &Path) -> Result<Self> {
        let file = BufReader::with_capacity(1 << 20, File::open(folder.join(NOTES))?);
        let options = serde_pickle::DeOptions::new().replace_unresolved_globals();
        serde_pickle::from_reader(file, options).context("the list of ids cannot be read")
    }
}

/// Whether Chroma has written an index to this folder. It waits until there is enough to write.
pub fn is_written(folder: &Path) -> bool {
    folder.join(NOTES).is_file() && folder.join("header.bin").is_file()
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
        let mut header = [0; 60];
        File::open(folder.join("header.bin"))?.read_exact(&mut header)?;
        let word = |at: usize| u32::from_le_bytes(header[at..at + 4].try_into().unwrap());
        let long = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap()) as usize;
        let (count, size, label_at, vector_at) = (long(20), long(28), long(36), long(44));
        let (top, enter) = (word(52) as i32, word(56));
        let data = File::open(folder.join(DATA))?;
        let bytes = data.metadata()?.len();
        let fits = word(0) == 1
            && size < 1 << 24
            && label_at.checked_add(8).is_some_and(|end| end <= size)
            && vector_at.checked_add(dimension * 4).is_some_and(|end| end <= label_at)
            && vector_at >= 8
            && vector_at.is_multiple_of(4)
            && (count as u64).checked_mul(size as u64).is_some_and(|all| all <= bytes);
        ensure!(fits, "the sizes in header.bin do not fit data_level0.bin");
        let lowest = vector_at / 4 - 1;
        let higher = lowest / 2;

        let links = std::fs::read(folder.join(LINKS))?;
        let (mut starts, mut at) = (HashMap::new(), 0);
        let level = 4 + higher * 4;
        for element in 0..count as u32 {
            let Some(size) = links.get(at..at + 4) else { break };
            let size = u32::from_le_bytes(size.try_into().unwrap()) as usize;
            at += 4;
            if size > 0 {
                let whole = size.is_multiple_of(level) && at + size <= links.len();
                ensure!(whole, "the sizes in {LINKS} do not fit");
                starts.insert(element, at);
                at += size;
            }
        }
        Ok(Self {
            data,
            count,
            size,
            label_at,
            vector_at,
            dimension,
            even,
            lowest,
            higher,
            top,
            enter,
            links,
            starts,
            names: Names::read(folder)?,
            places: OnceLock::new(),
        })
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
}

impl Index {
    fn last(db: &Connection, parts: &Parts) -> Result<i64> {
        // The table's segment holds every write of this collection by now.
        applied(db, &parts.table)
    }

    pub fn is_current(&self, db: &Connection, parts: &Parts) -> Result<bool> {
        Ok(self.segment == parts.vectors
            && self.written == applied(db, &parts.vectors)?
            && self.read == Self::last(db, parts)?)
    }

    /// Reads what changed since the last search, or everything if the files were written again.
    pub fn refresh(
        slot: &mut Option<Self>,
        db: &Connection,
        parts: &Parts,
        palace: &Path,
    ) -> Result<()> {
        let (written, last) = (applied(db, &parts.vectors)?, Self::last(db, parts)?);
        let usable = slot
            .as_ref()
            .is_some_and(|i| i.segment == parts.vectors && i.written == written && i.read <= last);
        if !usable {
            let folder = palace.join(&parts.vectors);
            let files = match parts.dimension.filter(|_| is_written(&folder)) {
                Some(dimension) => {
                    let even = space(db, parts)? == "cosine";
                    let files = Files::open(&folder, dimension, even);
                    files.map(Some).unwrap_or_else(|e| {
                        tracing::warn!(
                            "Chroma's vector index in {} cannot be read, so search misses the \
                             vectors in it: {e:#}. `mempalace repair` makes it again",
                            folder.display()
                        );
                        None
                    })
                }
                None => None,
            };
            *slot = Some(Self {
                segment: parts.vectors.clone(),
                written,
                read: written,
                files,
                fresh: HashMap::new(),
                replaced: HashSet::new(),
            });
        }
        let index = slot.as_mut().context("the index was just opened")?;
        index.catch_up(db, parts)?;
        index.read = last;
        Ok(())
    }

    fn catch_up(&mut self, db: &Connection, parts: &Parts) -> Result<()> {
        let mut find = db.prepare(
            "SELECT operation, id, vector, encoding FROM embeddings_queue
             WHERE topic = ?1 AND seq_id > ?2 AND (vector IS NOT NULL OR operation = 3)
             ORDER BY seq_id",
        )?;
        let mut rows = find.query((parts.topic(), self.read))?;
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
