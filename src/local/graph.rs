//! Adds vectors to Chroma's index, in the files that hnswlib keeps it in. hnswlib itself would
//! hold all of them in memory for that. Here the files are mapped, so the system keeps in memory
//! what there is room for, and nothing counts as taken by this program.
//!
//! Vectors are first written to their places. Only then are they linked to their neighbours, by
//! all processors at once, while no vector changes any more. The files must be a copy that no one
//! else has opened, because a stop halfway leaves them unfinished.
//!
//! The method is that of Malkov and Yashunin (arXiv 1603.09320), as hnswlib carries it out.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use anyhow::{Context, Result, ensure};
use memmap2::MmapRaw;

use super::index::{DATA, HEADER, LENGTHS, LINKS, Near, Shape, keep, upper_links};
use crate::memory::dot;

/// The bit in the first word of an element that marks it as deleted. The lower half of that word
/// is the number of neighbours.
const DELETED: u32 = 1 << 16;
/// Where the numbers are in the header that change.
const ROOM_AT: usize = 12;
const COUNT_AT: usize = 20;
const TOP_AT: usize = 52;
const ENTER_AT: usize = 56;
const KEPT_AT: usize = 76;
const SCALE_AT: usize = 84;
const WIDTH_AT: usize = 92;
const HEADER_SIZE: usize = 100;
/// How many locks the elements share.
const LOCKS: usize = 1 << 12;
/// So many make the graph that the others connect to.
const FIRST: usize = 100;

/// How the distance of two vectors is measured.
#[derive(Clone, Copy, PartialEq)]
pub enum Measure {
    /// The vectors get the length one.
    Cosine,
    Product,
    Euclidean,
}

impl Measure {
    pub fn of(space: &str) -> Self {
        match space {
            "cosine" => Self::Cosine,
            "ip" => Self::Product,
            _ => Self::Euclidean,
        }
    }

    fn distance(self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Self::Euclidean => a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum(),
            _ => 1.0 - dot(a, b),
        }
    }
}

/// The neighbours of one element on one level: their number, and room for the most there can be.
type Links = [AtomicU32];

fn neighbours(links: &Links) -> impl Iterator<Item = u32> + '_ {
    let count = links[0].load(Relaxed) as u16;
    links[1..].iter().take(count.into()).map(|n| n.load(Relaxed))
}

fn is_empty(links: &Links) -> bool {
    links[0].load(Relaxed) as u16 == 0
}

/// A search that reads them meanwhile sees some of the old and some of the new ones.
fn set(links: &Links, all: &[Near]) {
    for (link, near) in links[1..].iter().zip(all) {
        link.store(near.1, Relaxed);
    }
    links[0].store(links[0].load(Relaxed) & !0xffff | all.len() as u32, Relaxed);
}

/// An index that vectors are being written to.
pub struct Graph {
    folder: PathBuf,
    header: Vec<u8>,
    shape: Shape,
    dimension: usize,
    measure: Measure,
    data: File,
    lengths: File,
    /// How many elements there were at first, and the highest label that any of them can have.
    before: usize,
    highest: u32,
    /// The places of all labels that were there, when they are not in order.
    places: Option<HashMap<u32, u32>>,
    /// The neighbours above the lowest level, one level after the other.
    upper: HashMap<u32, Box<Links>>,
    /// The elements that have a new vector.
    written: Vec<u32>,
}

impl Graph {
    /// Begins an index without vectors. `kept` is how many neighbours an element gets, and `width`
    /// among how many near ones they are chosen.
    pub fn create(
        folder: &Path,
        dimension: usize,
        measure: Measure,
        kept: usize,
        width: usize,
    ) -> Result<Self> {
        let vector_at = 4 + kept * 8;
        let label_at = vector_at + dimension * 4;
        let mut header = 1u32.to_le_bytes().to_vec(); // The version.
        for number in [0, 0, 0, label_at + 8, label_at, vector_at] {
            header.extend((number as u64).to_le_bytes());
        }
        header.extend([0xff; 8]); // No highest level, and no element to enter by.
        for number in [kept, kept * 2, kept] {
            header.extend((number as u64).to_le_bytes());
        }
        header.extend((1.0 / (kept.max(2) as f64).ln()).to_le_bytes());
        header.extend((width.max(kept) as u64).to_le_bytes());
        std::fs::write(folder.join(HEADER), header)?;
        for name in [DATA, LENGTHS, LINKS] {
            File::create(folder.join(name))?;
        }
        Self::open(folder, dimension, measure, 0)
    }

    /// Opens a copy of an index. No label in it is above `highest`.
    pub fn open(folder: &Path, dimension: usize, measure: Measure, highest: u32) -> Result<Self> {
        let open = |name: &str| {
            let file = File::options().read(true).write(true).open(folder.join(name));
            file.with_context(|| format!("cannot open {name}"))
        };
        let (data, lengths) = (open(DATA)?, open(LENGTHS)?);
        let header = std::fs::read(folder.join(HEADER))?;
        ensure!(header.len() >= HEADER_SIZE, "{HEADER} ends too early");
        let shape = Shape::read(folder, dimension, data.metadata()?.len())?;
        ensure!(shape.size.is_multiple_of(4), "the sizes in {HEADER} do not fit");
        // hnswlib leaves empty room at the end, which can be half of a file.
        data.set_len((shape.count * shape.size) as u64)?;
        lengths.set_len(shape.count as u64 * 4)?;
        let higher = (shape.vector_at / 4 - 1) / 2;
        let mut upper = HashMap::new();
        upper_links(folder, shape.count, higher, |element, bytes| {
            let words = bytes.as_chunks::<4>().0.iter();
            upper.insert(element, words.map(|b| AtomicU32::new(u32::from_le_bytes(*b))).collect());
        })?;
        Ok(Self {
            folder: folder.to_owned(),
            header,
            dimension,
            measure,
            data,
            lengths,
            before: shape.count,
            highest,
            places: None,
            upper,
            written: Vec::new(),
            shape,
        })
    }

    fn long(&self, at: usize) -> usize {
        u64::from_le_bytes(self.header[at..at + 8].try_into().unwrap()) as usize
    }

    /// Where the element with this label is.
    fn place(&mut self, label: u32) -> Result<Option<u32>> {
        if label > self.highest {
            return Ok(None);
        }
        let Shape { size, label_at, .. } = self.shape;
        if let Some(places) = &self.places {
            return Ok(places.get(&label).copied());
        }
        // Labels count from one, in the order in which the vectors came.
        let guess = (label as usize).wrapping_sub(1);
        if guess < self.before {
            let mut found = [0; 4];
            self.data.seek(SeekFrom::Start((guess * size + label_at) as u64))?;
            std::io::Read::read_exact(&mut self.data, &mut found)?;
            if u32::from_le_bytes(found) == label {
                return Ok(Some(guess as u32));
            }
        }
        let map = MmapRaw::map_raw(&self.data)?;
        let pages = Pages { map: &map, shape: &self.shape, dimension: self.dimension };
        let places = (0..self.before as u32).map(|place| (pages.label(place), place)).collect();
        Ok(self.places.insert(places).get(&label).copied())
    }

    /// Marks these as deleted. Searches still pass through them.
    pub fn delete(&mut self, labels: &[u32]) -> Result<()> {
        for label in labels {
            if let Some(place) = self.place(*label)? {
                // The mark is in the third byte.
                self.data.seek(SeekFrom::Start(place as u64 * self.shape.size as u64 + 2))?;
                self.data.write_all(&[1])?;
            }
        }
        Ok(())
    }

    /// Writes vectors by their labels, each of which must come only once.
    pub fn put(&mut self, vectors: &[(u32, Vec<f32>)]) -> Result<()> {
        let Shape { size, label_at, vector_at, .. } = self.shape;
        let scale = f64::from_le_bytes(self.header[SCALE_AT..SCALE_AT + 8].try_into().unwrap());
        let (mut fresh, mut fresh_lengths) = (Vec::new(), Vec::new());
        let first = self.shape.count;
        for (label, vector) in vectors {
            ensure!(vector.len() == self.dimension, "a vector has another size");
            let length = match self.measure {
                Measure::Cosine => vector.iter().map(|x| x * x).sum::<f32>().sqrt(),
                _ => 1.0,
            };
            let even = 1.0 / (length + 1e-30);
            let bytes = vector.iter().flat_map(|x| (x * even).to_le_bytes());
            if let Some(place) = self.place(*label)? {
                let at = place as u64 * size as u64;
                self.data.seek(SeekFrom::Start(at + 2))?;
                self.data.write_all(&[0])?;
                self.data.seek(SeekFrom::Start(at + vector_at as u64))?;
                self.data.write_all(&bytes.collect::<Vec<_>>())?;
                self.lengths.seek(SeekFrom::Start(u64::from(place) * 4))?;
                self.lengths.write_all(&length.to_le_bytes())?;
                self.written.push(place);
                continue;
            }
            let place = self.shape.count as u32;
            self.shape.count += 1;
            fresh.resize(fresh.len() + vector_at, 0);
            fresh.extend(bytes);
            fresh.extend(u64::from(*label).to_le_bytes());
            fresh_lengths.extend(length.to_le_bytes());
            debug_assert_eq!(fresh.len() % size, 0, "{label_at}");
            let level = (-(1.0 - rand::random::<f64>()).ln() * scale) as usize;
            if level > 0 {
                let words = level * (1 + self.higher());
                self.upper.insert(place, (0..words).map(|_| AtomicU32::new(0)).collect());
            }
            self.written.push(place);
        }
        self.data.seek(SeekFrom::Start((first * size) as u64))?;
        self.data.write_all(&fresh)?;
        self.lengths.seek(SeekFrom::Start(first as u64 * 4))?;
        Ok(self.lengths.write_all(&fresh_lengths)?)
    }

    fn higher(&self) -> usize {
        (self.shape.vector_at / 4 - 1) / 2
    }

    /// Links the new vectors to their neighbours, and writes the rest of the files.
    pub fn finish(mut self) -> Result<()> {
        if self.shape.count > 0 {
            let map = MmapRaw::map_raw(&self.data)?;
            let (top, enter) = self.link(&map);
            (self.shape.top, self.shape.enter) = (top, enter);
            map.flush()?;
        }
        let count = self.shape.count;
        let room = self.long(ROOM_AT).max(count.next_power_of_two());
        for (at, number) in [(ROOM_AT, room), (COUNT_AT, count)] {
            self.header[at..at + 8].copy_from_slice(&(number as u64).to_le_bytes());
        }
        self.header[TOP_AT..TOP_AT + 4].copy_from_slice(&self.shape.top.to_le_bytes());
        self.header[ENTER_AT..ENTER_AT + 4].copy_from_slice(&self.shape.enter.to_le_bytes());
        std::fs::write(self.folder.join(HEADER), &self.header)?;
        let mut file = BufWriter::new(File::create(self.folder.join(LINKS))?);
        for place in 0..count as u32 {
            let words = self.upper.get(&place).map_or(&[][..], |links| links);
            file.write_all(&(words.len() as u32 * 4).to_le_bytes())?;
            for word in words {
                file.write_all(&word.load(Relaxed).to_le_bytes())?;
            }
        }
        Ok(file.flush()?)
    }

    /// Returns the highest level, and the element there that searches start from.
    fn link(&self, map: &MmapRaw) -> (i32, u32) {
        let mut linker = Linker {
            pages: Pages { map, shape: &self.shape, dimension: self.dimension },
            upper: &self.upper,
            measure: self.measure,
            higher: self.higher(),
            kept: self.long(KEPT_AT),
            width: self.long(WIDTH_AT).max(1),
            top: self.shape.top,
            enter: self.shape.enter,
            locks: (0..LOCKS).map(|_| Mutex::default()).collect(),
        };
        let mut waiting = self.written.clone();
        let level = |place: &u32| linker.level(*place);
        let changed: HashSet<u32> =
            waiting.iter().filter(|p| (**p as usize) < self.before).copied().collect();
        if changed.len() * 2 > self.before {
            // Too little is left to hold the graph together.
            waiting = (0..self.shape.count as u32).collect();
            waiting.iter().for_each(|place| linker.clear(*place));
            waiting.retain(|place| !linker.pages.is_deleted(*place));
            linker.top = -1;
        } else if !changed.is_empty() {
            waiting.extend(linker.cut_out(&changed));
            if changed.contains(&linker.enter) {
                let others = (0..self.before as u32).filter(|p| !changed.contains(p));
                let next = others.max_by_key(|p| (level(p), Reverse(*p))).unwrap_or_default();
                (linker.top, linker.enter) = (level(&next), next);
            }
        }
        // The highest of the new ones goes first, so that the others know where to start.
        let Some(at) =
            (0..waiting.len()).max_by_key(|at| (linker.level(waiting[*at]), Reverse(*at)))
        else {
            return (linker.top, linker.enter);
        };
        if linker.level(waiting[at]) > linker.top {
            let first = waiting.swap_remove(at);
            if linker.top >= 0 {
                linker.insert(first, &mut Seen::new(self.shape.count));
            }
            (linker.top, linker.enter) = (linker.level(first), first);
        }
        let alone = match waiting.len() + 1 >= self.shape.count {
            true => FIRST.min(waiting.len()),
            false => 0,
        };
        let mut seen = Seen::new(self.shape.count);
        waiting[..alone].iter().for_each(|place| linker.insert(*place, &mut seen));
        let start = || Seen::new(self.shape.count);
        together(&waiting[alone..], start, |seen, place| linker.insert(place, seen));
        (linker.top, linker.enter)
    }
}

/// Does some work for each of these with all processors. Each of them has one `start`.
fn together<T>(places: &[u32], start: impl Fn() -> T + Sync, work: impl Fn(&mut T, u32) + Sync) {
    let next = AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..workers.min(places.len()) {
            scope.spawn(|| {
                let mut own = start();
                while let Some(place) = places.get(next.fetch_add(1, Relaxed)) {
                    work(&mut own, *place);
                }
            });
        }
    });
}

/// The file with the vectors, and the neighbours on the lowest level.
struct Pages<'a> {
    map: &'a MmapRaw,
    shape: &'a Shape,
    dimension: usize,
}

impl Pages<'_> {
    /// Where an element starts, and the number of bytes in it.
    fn at(&self, place: u32) -> *mut u8 {
        let at = place as usize * self.shape.size;
        assert!(at + self.shape.size <= self.map.len(), "no element {place}");
        // SAFETY: this is within the map.
        unsafe { self.map.as_mut_ptr().add(at) }
    }

    fn links(&self, place: u32) -> &Links {
        // SAFETY: the map begins with a page, and sizes are multiples of four, so this is aligned.
        // An element begins with its links, which are only ever used as atomics.
        unsafe { std::slice::from_raw_parts(self.at(place).cast(), self.shape.vector_at / 4) }
    }

    fn vector(&self, place: u32) -> &[f32] {
        // SAFETY: as above. Nobody writes vectors while the file is mapped.
        unsafe {
            let start = self.at(place).add(self.shape.vector_at);
            std::slice::from_raw_parts(start.cast(), self.dimension)
        }
    }

    fn label(&self, place: u32) -> u32 {
        // SAFETY: as above, and for labels too.
        unsafe { self.at(place).add(self.shape.label_at).cast::<u32>().read_unaligned() }
    }

    fn is_deleted(&self, place: u32) -> bool {
        self.links(place)[0].load(Relaxed) & DELETED != 0
    }
}

/// The places that a search has come by.
struct Seen {
    bits: Vec<u64>,
    all: Vec<u32>,
}

impl Seen {
    fn new(count: usize) -> Self {
        Self { bits: vec![0; count.div_ceil(64)], all: Vec::new() }
    }

    fn clear(&mut self) {
        for place in self.all.drain(..) {
            self.bits[place as usize / 64] = 0;
        }
    }

    /// Whether it is new.
    fn add(&mut self, place: u32) -> bool {
        let (word, bit) = (&mut self.bits[place as usize / 64], 1 << (place % 64));
        let new = *word & bit == 0;
        if new {
            *word |= bit;
            self.all.push(place);
        }
        new
    }
}

struct Linker<'a> {
    pages: Pages<'a>,
    upper: &'a HashMap<u32, Box<Links>>,
    measure: Measure,
    /// How many neighbours there can be on the higher levels.
    higher: usize,
    /// How many a new element gets, and among how many they are chosen.
    kept: usize,
    width: usize,
    top: i32,
    enter: u32,
    /// Held by those who change the links of an element. Nobody takes two.
    locks: Vec<Mutex<()>>,
}

impl Linker<'_> {
    fn level(&self, place: u32) -> i32 {
        self.upper.get(&place).map_or(0, |links| links.len() / (1 + self.higher)) as i32
    }

    /// Empty when an element is not on this level, which only happens in damaged files.
    fn links(&self, place: u32, level: i32) -> Option<&Links> {
        if level == 0 {
            return Some(self.pages.links(place));
        }
        let (size, level) = (1 + self.higher, level as usize);
        self.upper.get(&place)?.get((level - 1) * size..level * size)
    }

    fn around(&self, place: u32, level: i32) -> impl Iterator<Item = u32> + '_ {
        let count = self.pages.shape.count as u32;
        self.links(place, level).into_iter().flat_map(neighbours).filter(move |n| *n < count)
    }

    fn distance(&self, vector: &[f32], place: u32) -> f32 {
        self.measure.distance(vector, self.pages.vector(place))
    }

    fn lock(&self, place: u32) -> std::sync::MutexGuard<'_, ()> {
        self.locks[place as usize % LOCKS].lock().unwrap()
    }

    fn clear(&self, place: u32) {
        (0..=self.level(place)).filter_map(|l| self.links(place, l)).for_each(|l| set(l, &[]));
    }

    /// Takes elements out of the graph whose vectors have changed. Their neighbours are linked to
    /// each other instead. Returns those that have none left.
    fn cut_out(&self, changed: &HashSet<u32>) -> Vec<u32> {
        let lonely = Mutex::new(HashSet::new());
        let places: Vec<u32> = changed.iter().copied().collect();
        together(
            &places,
            || (),
            |(), place| {
                for level in 0..=self.level(place) {
                    lonely.lock().unwrap().extend(self.bypass(place, level, changed));
                }
            },
        );
        places.iter().for_each(|place| self.clear(*place));
        let lonely = lonely.into_inner().unwrap();
        lonely.into_iter().filter(|place| *place != self.enter).collect()
    }

    /// Links the neighbours of an element to each other. Returns those that have none left.
    fn bypass(&self, place: u32, level: i32, changed: &HashSet<u32>) -> Vec<u32> {
        let mut near: Vec<u32> = self.around(place, level).collect();
        near.retain(|p| !changed.contains(p));
        let mut all: Vec<u32> = near.iter().flat_map(|p| self.around(*p, level)).collect();
        all.extend(&near);
        all.sort_unstable();
        all.dedup();
        all.retain(|p| !changed.contains(p) && !self.pages.is_deleted(*p));
        near.retain(|neighbour| {
            let Some(links) = self.links(*neighbour, level) else { return false };
            let _lock = self.lock(*neighbour);
            if !neighbours(links).any(|n| n == place) {
                return false;
            }
            let vector = self.pages.vector(*neighbour);
            let others = all.iter().filter(|p| *p != neighbour);
            let others = others.map(|p| Near(self.distance(vector, *p), *p)).collect();
            let chosen = self.choose(others, links.len() - 1);
            set(links, &chosen);
            chosen.is_empty() && level == 0 && !self.pages.is_deleted(*neighbour)
        });
        near
    }

    /// Goes to the nearest element on a level, from neighbour to neighbour.
    fn descend(&self, vector: &[f32], mut nearest: Near, level: i32) -> Near {
        loop {
            let next = self.around(nearest.1, level).map(|p| Near(self.distance(vector, p), p));
            match next.min() {
                Some(near) if near.0 < nearest.0 => nearest = near,
                _ => return nearest,
            }
        }
    }

    /// The nearest elements on a level, apart from `own`.
    fn search(&self, own: u32, from: Near, level: i32, seen: &mut Seen) -> Vec<Near> {
        let vector = self.pages.vector(own);
        seen.clear();
        seen.add(own);
        seen.add(from.1);
        let mut best = BinaryHeap::new();
        if from.1 != own && !self.pages.is_deleted(from.1) {
            best.push(from);
        }
        let mut open = BinaryHeap::from([Reverse(from)]);
        while let Some(Reverse(near)) = open.pop() {
            let is_full = best.len() >= self.width;
            if is_full && best.peek().is_some_and(|worst: &Near| near.0 > worst.0) {
                break;
            }
            for place in self.around(near.1, level) {
                // One that has no links is not in the graph yet, unless the others begin there.
                let is_out = || self.links(place, level).is_none_or(is_empty);
                if !seen.add(place) || (place != self.enter && is_out()) {
                    continue;
                }
                let next = Near(self.distance(vector, place), place);
                if best.len() < self.width || best.peek().is_some_and(|worst| next.0 < worst.0) {
                    open.push(Reverse(next));
                    if !self.pages.is_deleted(place) {
                        keep(&mut best, self.width, next);
                    }
                }
            }
        }
        best.into_vec()
    }

    /// Chooses neighbours in different directions: none that is nearer to another chosen one.
    fn choose(&self, mut all: Vec<Near>, most: usize) -> Vec<Near> {
        all.sort_unstable();
        if all.len() <= most {
            return all;
        }
        let mut chosen: Vec<Near> = Vec::with_capacity(most);
        for near in all {
            let vector = self.pages.vector(near.1);
            if chosen.iter().all(|other| self.distance(vector, other.1) >= near.0) {
                chosen.push(near);
                if chosen.len() == most {
                    break;
                }
            }
        }
        chosen
    }

    /// Links an element that has its vector, but no links yet.
    fn insert(&self, place: u32, seen: &mut Seen) {
        let (vector, own) = (self.pages.vector(place), self.level(place));
        if place == self.enter {
            return;
        }
        let mut from = Near(self.distance(vector, self.enter), self.enter);
        for level in (own + 1..=self.top).rev() {
            from = self.descend(vector, from, level);
        }
        let mut found = Vec::new();
        for level in (0..=own.min(self.top)).rev() {
            let near = self.search(place, from, level, seen);
            let mut chosen = self.choose(near, self.kept);
            match chosen.first() {
                Some(nearest) => from = *nearest,
                // All that it came by are deleted, but lead to the others.
                None => chosen.push(from),
            }
            found.push((level, chosen));
        }
        // All of its own links are there before others can come by.
        for (level, chosen) in &found {
            self.links(place, *level).into_iter().for_each(|links| set(links, chosen));
        }
        for (level, chosen) in found.iter().rev() {
            chosen.iter().for_each(|near| self.link_back(near.1, Near(near.0, place), *level));
        }
    }

    fn link_back(&self, place: u32, new: Near, level: i32) {
        let Some(links) = self.links(place, level) else { return };
        let _lock = self.lock(place);
        let old: Vec<u32> = self.around(place, level).collect();
        if old.contains(&new.1) {
            return;
        }
        if old.len() < links.len() - 1 {
            links[1 + old.len()].store(new.1, Relaxed);
            links[0].store(links[0].load(Relaxed) & !0xffff | (old.len() as u32 + 1), Relaxed);
            return;
        }
        let vector = self.pages.vector(place);
        let mut all: Vec<Near> =
            old.into_iter().map(|p| Near(self.distance(vector, p), p)).collect();
        all.push(new);
        set(links, &self.choose(all, links.len() - 1));
    }
}

#[cfg(test)]
mod tests {
    use hnswlib::{HnswDistanceFunction, HnswIndex, HnswIndexInitConfig, HnswIndexLoadConfig};

    use super::*;

    const SIZE: usize = 32;

    /// Vectors in groups, as those of real texts are.
    fn vector(seed: u32) -> Vec<f32> {
        use rand::{Rng, SeedableRng, rngs::StdRng};
        let mut group = StdRng::seed_from_u64(u64::from(seed % 40));
        let mut own = StdRng::seed_from_u64(u64::from(seed) + 1_000);
        (0..SIZE)
            .map(|_| group.random_range(-1.0..1.0f32) + own.random_range(-1.0..1.0f32))
            .collect()
    }

    fn theirs(folder: &Path, function: HnswDistanceFunction) -> HnswIndex {
        HnswIndex::load(HnswIndexLoadConfig {
            distance_function: function,
            dimensionality: SIZE as i32,
            persist_path: folder.to_owned(),
            ef_search: 100,
        })
        .unwrap()
    }

    /// The share of the ten nearest that hnswlib finds in the files. `all` has each label's seed.
    fn found(index: &HnswIndex, measure: Measure, all: &HashMap<u32, u32>) -> f64 {
        let even = |mut v: Vec<f32>| {
            if measure == Measure::Cosine {
                v = crate::memory::unit(&v).unwrap().into();
            }
            v
        };
        let vectors: Vec<_> = all.iter().map(|(l, seed)| (*l, even(vector(*seed)))).collect();
        let mut hits = 0;
        for n in 0..50 {
            let query = even(vector(1_000_000 + n));
            let mut near: Vec<_> =
                vectors.iter().map(|(l, v)| Near(measure.distance(&query, v), *l)).collect();
            near.sort_unstable();
            let right: HashSet<usize> = near[..10].iter().map(|near| near.1 as usize).collect();
            let (labels, _) = index.query(&query, 10, &[], &[]).unwrap();
            hits += labels.iter().filter(|label| right.contains(label)).count();
        }
        hits as f64 / 500.0
    }

    fn put(graph: &mut Graph, all: &mut HashMap<u32, u32>, labels: &[u32], shift: u32) {
        let some: Vec<_> = labels.iter().map(|l| (*l, vector(l + shift))).collect();
        some.chunks(700).for_each(|some| graph.put(some).unwrap());
        all.extend(labels.iter().map(|l| (*l, l + shift)));
    }

    #[test]
    fn hnswlib_finds_what_was_written() {
        for (measure, function) in [
            (Measure::Cosine, HnswDistanceFunction::Cosine),
            (Measure::Euclidean, HnswDistanceFunction::Euclidean),
        ] {
            let folder = tempfile::tempdir().unwrap();
            let (folder, mut all) = (folder.path(), HashMap::new());
            let mut graph = Graph::create(folder, SIZE, measure, 16, 100).unwrap();
            put(&mut graph, &mut all, &(1..=2_000).collect::<Vec<_>>(), 0);
            graph.finish().unwrap();
            let index = theirs(folder, function);
            assert_eq!(index.len(), 2_000);
            assert!(found(&index, measure, &all) > 0.97, "{}", found(&index, measure, &all));
            drop(index);

            // Some are added, some change, and some go, a few times over.
            for round in 1..=5 {
                let highest = 2_000 + (round - 1) * 200;
                let mut graph = Graph::open(folder, SIZE, measure, highest).unwrap();
                let gone: Vec<u32> = (1..=50).map(|n| round * 100 + n).collect();
                graph.delete(&gone).unwrap();
                all.retain(|label, _| !gone.contains(label));
                let changed = (0..200).map(|n| 900 + n * 5 + round);
                let new = highest + 1..=highest + 200;
                put(&mut graph, &mut all, &changed.chain(new).collect::<Vec<_>>(), round * 10_007);
                graph.finish().unwrap();
            }
            let index = theirs(folder, function);
            assert_eq!(index.len(), all.len());
            assert!(found(&index, measure, &all) > 0.96, "{}", found(&index, measure, &all));
            drop(index);

            // Every vector changes, those of deleted drawers too.
            let mut graph = Graph::open(folder, SIZE, measure, 3_000).unwrap();
            put(&mut graph, &mut all, &(1..=3_000).collect::<Vec<_>>(), 70_001);
            graph.finish().unwrap();
            let index = theirs(folder, function);
            assert_eq!(index.len(), 3_000);
            assert!(found(&index, measure, &all) > 0.96, "{}", found(&index, measure, &all));
        }
    }

    #[test]
    fn hnswlib_goes_on_with_the_files() {
        let folder = tempfile::tempdir().unwrap();
        let (folder, mut all) = (folder.path(), HashMap::new());
        let theirs_first = HnswIndex::init(HnswIndexInitConfig {
            distance_function: HnswDistanceFunction::Cosine,
            dimensionality: SIZE as i32,
            max_elements: 8_000,
            m: 16,
            ef_construction: 100,
            ef_search: 100,
            random_seed: 0,
            persist_path: Some(folder.to_owned()),
        })
        .unwrap();
        for label in 1..=2_000 {
            theirs_first.add(label as usize, &vector(label)).unwrap();
            all.insert(label, label);
        }
        theirs_first.save().unwrap();
        drop(theirs_first);
        let header = std::fs::read(folder.join(HEADER)).unwrap();
        assert_eq!(header.len(), HEADER_SIZE);
        let other = tempfile::tempdir().unwrap();
        drop(Graph::create(other.path(), SIZE, Measure::Cosine, 16, 100).unwrap());
        let ours = std::fs::read(other.path().join(HEADER)).unwrap();
        assert_eq!(ours[28..52], header[28..52]);
        assert_eq!(ours[60..], header[60..]);

        let mut graph = Graph::open(folder, SIZE, Measure::Cosine, 2_000).unwrap();
        put(&mut graph, &mut all, &(1_901..=4_000).collect::<Vec<_>>(), 50_000);
        graph.finish().unwrap();
        let index = theirs(folder, HnswDistanceFunction::Cosine);
        for label in 3_901..=4_100 {
            index.add(label as usize, &vector(label)).unwrap();
            all.insert(label, label);
        }
        index.save().unwrap();
        drop(index);
        let index = theirs(folder, HnswDistanceFunction::Cosine);
        assert_eq!(index.len(), 4_100);
        let share = found(&index, Measure::Cosine, &all);
        assert!(share > 0.96, "{share}");
    }

    #[test]
    fn the_smallest_ones_work() {
        let folder = tempfile::tempdir().unwrap();
        let (folder, mut all) = (folder.path(), HashMap::new());
        let create = Graph::create(folder, SIZE, Measure::Cosine, 16, 100).unwrap();
        create.finish().unwrap();
        let nearest = |seed: u32| {
            let index = theirs(folder, HnswDistanceFunction::Cosine);
            index.query(&vector(seed), 1, &[], &[]).unwrap().0
        };
        for label in 1..=5 {
            let mut graph = Graph::open(folder, SIZE, Measure::Cosine, label - 1).unwrap();
            put(&mut graph, &mut all, &[label], 0);
            graph.finish().unwrap();
            for other in 1..=label {
                assert_eq!(nearest(other), [other as usize]);
            }
        }
        for label in 1..=5 {
            // The only ones left are deleted or change, the one to begin with too.
            let mut graph = Graph::open(folder, SIZE, Measure::Cosine, 5).unwrap();
            graph.delete(&[label]).unwrap();
            put(&mut graph, &mut all, &[label % 5 + 1], 100);
            graph.finish().unwrap();
            assert_eq!(nearest(label % 5 + 101), [label as usize % 5 + 1]);
        }
    }
}
