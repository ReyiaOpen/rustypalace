//! The vectors of a whole collection in this process's memory, at full precision.
//!
//! A search first compares one bit for each dimension, which takes the vectors from 48 bytes or so
//! each, and then compares the closest of them at full precision. So it needs no graph, and a
//! drawer that changes only changes its own place.
//!
//! When memory gets short, blocks of vectors can be let go. Their bits stay, and the storage
//! compares the few that come into question.

use std::collections::{BinaryHeap, HashMap};
use std::hash::BuildHasher;

use hashbrown::{DefaultHashBuilder, HashTable};
use serde_json::Value;

use crate::memory::{dot, unit};
use crate::store::Query;

/// How many drawers one block holds. The cache grows by blocks, so that it never copies itself.
pub const BLOCK: usize = 1 << 13;
/// How many drawers are compared at full precision. Among 8.4 million, the five closest were always
/// within the first 2,000 by their bits.
pub const CLOSE: usize = 20_000;
/// How many are compared where that means to read the vectors from the storage.
const ASIDE: usize = 3_000;
/// The group of a place that is free.
const NONE: u32 = u32::MAX;

/// The drawers that a search is about. Only what the cache knows can be named here.
#[derive(Debug, Default, PartialEq)]
pub struct Scope {
    wings: Option<Vec<String>>,
    room: Option<String>,
}

impl Scope {
    /// `None` when a query asks for more than wings and a room.
    pub fn of(query: &Query) -> Option<Self> {
        let mut scope = Self::default();
        if query.since.is_some() || query.before.is_some() || query.after.is_some() {
            return None;
        }
        let Some(filter) = &query.filter else { return Some(scope) };
        for (key, value) in filter.as_object()? {
            match (key.as_str(), value) {
                ("wing", Value::String(wing)) => scope.wings = Some(vec![wing.clone()]),
                ("wing", Value::Object(any)) if any.len() == 1 => {
                    let names = any.get("$in")?.as_array()?.iter();
                    scope.wings =
                        Some(names.map(|n| n.as_str().map(str::to_owned)).collect::<Option<_>>()?);
                }
                ("room", Value::String(room)) => scope.room = Some(room.clone()),
                _ => return None,
            }
        }
        Some(scope)
    }

    fn covers(&self, wing: &str, room: &str) -> bool {
        self.wings.as_ref().is_none_or(|names| names.iter().any(|name| name == wing))
            && self.room.as_ref().is_none_or(|name| name == room)
    }
}

/// Room for a number of drawers. Each of them has its place in all of the lists.
struct Block {
    /// `None` while there is no room for them.
    vectors: Option<Box<[f32]>>,
    /// One bit for each dimension: whether the number is above zero.
    bits: Box<[u64]>,
    /// The wing and room, by number.
    groups: Box<[u32]>,
    /// The ids, one after the other, and where each starts and ends.
    text: String,
    ids: Box<[(u32, u32)]>,
    /// Goes up with each change, so that vectors which were read meanwhile are not taken.
    changes: u64,
}

impl Block {
    fn id(&self, at: usize) -> &str {
        let (start, end) = self.ids[at];
        &self.text[start as usize..end as usize]
    }

    fn name(&mut self, at: usize, id: &str) {
        let start = self.text.len() as u32;
        self.text.push_str(id);
        self.ids[at] = (start, self.text.len() as u32);
    }

    /// Lets go of an id. Its letters stay until there are more of those than of ids in use.
    fn unname(&mut self, at: usize) {
        self.ids[at] = (0, 0);
        let used: usize = self.ids.iter().map(|(start, end)| (end - start) as usize).sum();
        if self.text.len() > 2 * used + BLOCK {
            let mut text = String::with_capacity(used);
            for (start, end) in &mut self.ids {
                let id = &self.text[*start as usize..*end as usize];
                *start = text.len() as u32;
                text.push_str(id);
                *end = text.len() as u32;
            }
            self.text = text;
        }
    }
}

pub struct Cache {
    dimension: usize,
    blocks: Vec<Block>,
    hasher: DefaultHashBuilder,
    /// The places by id.
    places: HashTable<u32>,
    free: Vec<u32>,
    /// Whether new blocks go without vectors.
    pub tight: bool,
    /// The wings and rooms, and how many drawers each pair has.
    numbers: HashMap<(String, String), u32>,
    groups: Vec<(String, String, usize)>,
}

fn split(place: u32) -> (usize, usize) {
    (place as usize / BLOCK, place as usize % BLOCK)
}

/// In how many bits each drawer differs from a question, and how often each number came.
type Differing = (Vec<u16>, Vec<u32>);

/// How close a vector is, and its place. The best one is the greatest.
#[derive(Clone, Copy, PartialEq)]
struct Near(f32, u32);

impl Eq for Near {}

impl Ord for Near {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0).then(other.1.cmp(&self.1))
    }
}

impl PartialOrd for Near {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Makes a function that the compiler builds for several kinds of processor. The widest registers
/// that the present one has are about four times as fast as those that all have.
macro_rules! wide {
    ($(#[$about:meta])* fn $name:ident$(<$number:ident>)?($($arg:ident: $type:ty),*) -> $out:ty $body:block) => {
        $(#[$about])*
        fn $name$(<const $number: usize>)?($($arg: $type),*) -> $out {
            #[inline(always)]
            fn plain$(<const $number: usize>)?($($arg: $type),*) -> $out $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vpopcntdq,fma")]
                fn newest$(<const $number: usize>)?($($arg: $type),*) -> $out { plain$(::<$number>)?($($arg),*) }
                #[target_feature(enable = "avx2,fma,popcnt")]
                fn newer$(<const $number: usize>)?($($arg: $type),*) -> $out { plain$(::<$number>)?($($arg),*) }
                if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512vl")
                    && is_x86_feature_detected!("avx512vpopcntdq")
                    && is_x86_feature_detected!("fma")
                {
                    // SAFETY: the processor has what the function needs.
                    return unsafe { newest$(::<$number>)?($($arg),*) };
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
                    && is_x86_feature_detected!("popcnt")
                {
                    // SAFETY: as above.
                    return unsafe { newer$(::<$number>)?($($arg),*) };
                }
            }
            plain$(::<$number>)?($($arg),*)
        }
    };
}

/// Notes in how many bits each vector differs from `query`, and how often each number came. Those
/// of other groups get the highest number.
fn differ(block: &Block, query: &[u64], wanted: &[bool], out: &mut [u16], often: &mut [u32]) {
    // The compiler makes much faster code when it knows the length. These are the usual ones.
    match query.len() {
        6 => differ_by::<6>(block, query, wanted, out, often),
        8 => differ_by::<8>(block, query, wanted, out, often),
        12 => differ_by::<12>(block, query, wanted, out, often),
        16 => differ_by::<16>(block, query, wanted, out, often),
        24 => differ_by::<24>(block, query, wanted, out, often),
        _ => {
            for (at, out) in out.iter_mut().enumerate() {
                let bits = &block.bits[at * query.len()..][..query.len()];
                let n: u32 = bits.iter().zip(query).map(|(a, b)| (a ^ b).count_ones()).sum();
                note(block.groups[at], wanted, n, out, often);
            }
        }
    }
}

#[inline(always)]
fn note(group: u32, wanted: &[bool], n: u32, out: &mut u16, often: &mut [u32]) {
    *out = u16::MAX;
    if wanted.get(group as usize) == Some(&true) {
        *out = n as u16;
        often[n as usize] += 1;
    }
}

wide! {
    fn differ_by<WORDS>(block: &Block, query: &[u64], wanted: &[bool], out: &mut [u16], often: &mut [u32]) -> () {
        let Ok(query) = <&[u64; WORDS]>::try_from(query) else { return };
        for ((bits, group), out) in block.bits.as_chunks::<WORDS>().0.iter().zip(&block.groups).zip(out) {
            let n = (0..WORDS).map(|i| (bits[i] ^ query[i]).count_ones()).sum();
            note(*group, wanted, n, out, often);
        }
    }
}

wide! {
    /// Compares those at full precision that differ in no more than `most` bits.
    fn compare(block: &Block, first: u32, query: &[f32], bits: &[u16], most: u16,
               limit: usize, best: &mut BinaryHeap<std::cmp::Reverse<Near>>) -> () {
        let Some(vectors) = &block.vectors else { return };
        for (at, _) in bits.iter().enumerate().filter(|(_, n)| **n <= most) {
            let near = Near(dot(query, &vectors[at * query.len()..][..query.len()]), first + at as u32);
            if best.len() < limit {
                best.push(std::cmp::Reverse(near));
            } else if best.peek().is_some_and(|worst| near > worst.0) {
                best.pop();
                best.push(std::cmp::Reverse(near));
            }
        }
    }
}

impl Cache {
    pub fn new(dimension: usize) -> Self {
        Self {
            dimension,
            blocks: Vec::new(),
            hasher: DefaultHashBuilder::default(),
            places: HashTable::new(),
            free: Vec::new(),
            tight: false,
            numbers: HashMap::new(),
            groups: Vec::new(),
        }
    }

    /// How many bytes the vectors of one block take.
    pub fn block_size(&self) -> u64 {
        (BLOCK * self.dimension * 4) as u64
    }

    /// How many blocks there are, and how many of them have their vectors.
    pub fn blocks(&self) -> (usize, usize) {
        (self.blocks.len(), self.blocks.iter().filter(|b| b.vectors.is_some()).count())
    }

    /// Lets go of the vectors of up to `count` blocks.
    pub fn release(&mut self, count: usize) {
        self.blocks
            .iter_mut()
            .rev()
            .filter(|b| b.vectors.is_some())
            .take(count)
            .for_each(|b| b.vectors = None);
    }

    /// A block without vectors, with its ids and the number of its last change.
    pub fn bare(&self) -> Option<(usize, u64, Vec<String>)> {
        let number = self.blocks.iter().position(|b| b.vectors.is_none())?;
        let block = &self.blocks[number];
        let used = (0..BLOCK).filter(|at| block.groups[*at] != NONE);
        Some((number, block.changes, used.map(|at| block.id(at).to_owned()).collect()))
    }

    /// Gives a block its vectors back, unless it has changed since `bare` told of it.
    pub fn restore(&mut self, number: usize, changes: u64, found: &[(String, Vec<f32>)]) {
        if self.blocks[number].changes != changes {
            return;
        }
        let mut vectors = vec![0.0; BLOCK * self.dimension];
        for (id, vector) in found.iter().filter(|(_, v)| v.len() == self.dimension) {
            if let (Some(place), Some(vector)) = (self.find(id), unit(vector)) {
                vectors[split(place).1 * self.dimension..][..self.dimension]
                    .copy_from_slice(&vector);
            }
        }
        self.blocks[number].vectors = Some(vectors.into());
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn drawers(&self) -> usize {
        self.places.len()
    }

    fn id(&self, place: u32) -> &str {
        let (block, at) = split(place);
        self.blocks[block].id(at)
    }

    pub fn find(&self, id: &str) -> Option<u32> {
        self.places.find(self.hasher.hash_one(id), |place| self.id(*place) == id).copied()
    }

    /// Gives a drawer a place, or moves it to another wing and room. Without a vector it counts as
    /// unrelated to everything.
    pub fn put(&mut self, id: &str, wing: &str, room: &str) -> u32 {
        let group = self.group(wing, room);
        let place = self.find(id).unwrap_or_else(|| self.add(id));
        let (block, at) = split(place);
        let before = std::mem::replace(&mut self.blocks[block].groups[at], group);
        if before != NONE {
            self.groups[before as usize].2 -= 1;
        }
        self.groups[group as usize].2 += 1;
        place
    }

    fn group(&mut self, wing: &str, room: &str) -> u32 {
        *self.numbers.entry((wing.to_owned(), room.to_owned())).or_insert_with(|| {
            self.groups.push((wing.to_owned(), room.to_owned(), 0));
            self.groups.len() as u32 - 1
        })
    }

    fn add(&mut self, id: &str) -> u32 {
        if self.free.is_empty() {
            let first = (self.blocks.len() * BLOCK) as u32;
            self.blocks.push(Block {
                vectors: (!self.tight).then(|| vec![0.0; BLOCK * self.dimension].into()),
                bits: vec![0; BLOCK * self.dimension.div_ceil(64)].into(),
                groups: vec![NONE; BLOCK].into(),
                text: String::new(),
                ids: vec![(0, 0); BLOCK].into(),
                changes: 0,
            });
            self.free.extend((first..first + BLOCK as u32).rev());
        }
        let place = self.free.pop().expect("a block was just added");
        let (block, at) = split(place);
        self.blocks[block].name(at, id);
        let Self { blocks, hasher, places, .. } = self;
        let hash = |place: &u32| {
            let (block, at) = split(*place);
            hasher.hash_one(blocks[block].id(at))
        };
        places.insert_unique(hasher.hash_one(id), place, hash);
        place
    }

    /// Notes the vector of the drawer at a place.
    pub fn fill(&mut self, place: u32, vector: &[f32]) {
        let (block, at) = split(place);
        let words = self.dimension.div_ceil(64);
        let vector = unit(vector).unwrap_or_else(|| vec![0.0; self.dimension].into());
        let block = &mut self.blocks[block];
        block.changes += 1;
        block.bits[at * words..][..words].copy_from_slice(&signs(&vector));
        if let Some(vectors) = &mut block.vectors {
            vectors[at * self.dimension..][..self.dimension].copy_from_slice(&vector);
        }
    }

    pub fn remove(&mut self, id: &str) {
        let hash = self.hasher.hash_one(id);
        let Self { blocks, places, .. } = self;
        let same = |place: &u32| {
            let (block, at) = split(*place);
            blocks[block].id(at) == id
        };
        let Ok(entry) = places.find_entry(hash, same) else { return };
        let (place, _) = entry.remove();
        let (block, at) = split(place);
        let block = &mut self.blocks[block];
        block.unname(at);
        block.changes += 1;
        let words = self.dimension.div_ceil(64);
        block.bits[at * words..][..words].fill(0);
        if let Some(vectors) = &mut block.vectors {
            vectors[at * self.dimension..][..self.dimension].fill(0.0);
        }
        let group = std::mem::replace(&mut block.groups[at], NONE);
        self.groups[group as usize].2 -= 1;
        self.free.push(place);
    }

    /// The closest drawers with their distances, and the ids of those that the storage has to
    /// compare, because their vectors are not here. `all` leaves out none for its bits.
    pub fn nearest(&self, query: &[f32], scope: &Scope, limit: usize, all: bool) -> Found {
        let Some(query) = unit(query).filter(|q| q.len() == self.dimension && limit > 0) else {
            return Found::default();
        };
        let wanted: Vec<bool> =
            self.groups.iter().map(|(wing, room, _)| scope.covers(wing, room)).collect();
        let bits = signs(&query);
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
        let part = self.blocks.len().div_ceil(workers).max(1);
        let parts = || self.blocks.chunks(part);

        // How many differ in each number of bits tells where to stop.
        let count = |blocks: &[Block]| {
            let (mut out, mut often) = (vec![0; blocks.len() * BLOCK], vec![0; self.dimension + 1]);
            for (block, out) in blocks.iter().zip(out.as_chunks_mut::<BLOCK>().0) {
                differ(block, &bits, &wanted, out, &mut often);
            }
            (out, often)
        };
        let counted = side_by_side(parts(), count);
        let within = |close: usize| {
            let mut sum = 0;
            let reached = |n: &usize| {
                sum += counted.iter().map(|(_, often)| often[*n] as usize).sum::<usize>();
                sum >= close && !all
            };
            (0..=self.dimension).find(reached).unwrap_or(self.dimension) as u16
        };
        let (most, few) = (within(CLOSE.max(limit)), within(ASIDE.max(limit)));

        let close = |(i, (blocks, (differing, _))): (usize, (&[Block], &Differing))| {
            let (mut best, mut aside) = (BinaryHeap::new(), Vec::new());
            for (j, (block, bits)) in
                blocks.iter().zip(differing.as_chunks::<BLOCK>().0).enumerate()
            {
                let first = ((i * part + j) * BLOCK) as u32;
                compare(block, first, &query, bits, most, limit, &mut best);
                if block.vectors.is_none() {
                    let close = (first..).zip(bits).filter(|(_, n)| **n <= few);
                    aside.extend(close.map(|(place, n)| (*n, place)));
                }
            }
            (best, aside)
        };
        let (mut here, mut aside) = (Vec::new(), Vec::new());
        for (best, others) in side_by_side(parts().zip(&counted).enumerate(), close) {
            here.extend(best.into_iter().map(|near| near.0));
            aside.extend(others);
        }
        here.sort_unstable_by(|a, b| b.cmp(a));
        here.truncate(limit);
        if !all {
            aside.sort_unstable();
            aside.truncate(ASIDE.max(limit));
        }
        Found {
            here: here.iter().map(|n| (self.id(n.1).to_owned(), 1.0 - f64::from(n.0))).collect(),
            aside: aside.iter().map(|(_, place)| self.id(*place).to_owned()).collect(),
        }
    }
}

/// What a search found.
#[derive(Debug, Default, PartialEq)]
pub struct Found {
    /// The closest, with their distances.
    pub here: Vec<(String, f64)>,
    pub aside: Vec<String>,
}

impl Found {
    /// Adds the distances that the storage found.
    pub fn with(self, others: Vec<(String, f64)>, limit: usize) -> Vec<(String, f64)> {
        let mut all = self.here;
        all.extend(others);
        all.sort_by(|a, b| a.1.total_cmp(&b.1));
        all.truncate(limit);
        all
    }
}

fn signs(vector: &[f32]) -> Box<[u64]> {
    let word = |part: &[f32]| {
        part.iter().enumerate().fold(0, |word, (i, x)| word | (u64::from(*x > 0.0) << i))
    };
    vector.chunks(64).map(word).collect()
}

/// Does each piece of work on a thread of its own.
fn side_by_side<T: Send, R: Send>(
    work: impl Iterator<Item = T>,
    job: impl Fn(T) -> R + Sync,
) -> Vec<R> {
    let job = &job;
    std::thread::scope(|scope| {
        let jobs: Vec<_> = work.map(|part| scope.spawn(move || job(part))).collect();
        jobs.into_iter().map(|job| job.join().expect("a search thread")).collect()
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn vector(seed: usize) -> Vec<f32> {
        let mut x = (seed as u32 + 1).wrapping_mul(2_654_435_761);
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % 2001) as f32 - 1000.0
        };
        (0..70).map(|_| next()).collect()
    }

    fn scope(filter: Value) -> Option<Scope> {
        Scope::of(&Query { filter: Some(filter), ..Query::default() })
    }

    #[test]
    fn it_finds_the_same_as_comparing_all() {
        let mut cache = Cache::new(70);
        let count = 2 * BLOCK + 9_000;
        for i in 0..count {
            let place = cache.put(&format!("d{i}"), &format!("w{}", i % 3), "r");
            cache.fill(place, &vector(i));
        }
        let everywhere = Scope::default();
        let query = vector(count + 1);
        let all = cache.nearest(&query, &everywhere, 10, true).here;
        assert_eq!(all, cache.nearest(&query, &everywhere, 10, false).here);
        assert!(all.is_sorted_by(|a, b| a.1 <= b.1) && all.len() == 10);
        let (own, distance) = cache.nearest(&vector(17), &everywhere, 1, false).here.remove(0);
        assert!(own == "d17" && distance.abs() < 1e-5);
        let wings = scope(json!({"wing": {"$in": ["w1", "other"]}, "room": "r"})).unwrap();
        let found = cache.nearest(&query, &wings, count, false).here;
        assert!(found.len().abs_diff(count / 3) < 2);
        assert!(found.iter().all(|(id, _)| id[1..].parse::<usize>().unwrap() % 3 == 1));
    }

    #[test]
    fn it_follows_changes() {
        let mut cache = Cache::new(70);
        let wing = |name: &str| scope(json!({"wing": name})).unwrap();
        for i in 0..100 {
            let place = cache.put(&format!("d{i}"), "a", "r");
            cache.fill(place, &vector(i));
        }
        let place = cache.put("d5", "b", "r");
        assert_eq!(cache.nearest(&vector(5), &wing("b"), 9, false).here.len(), 1);
        cache.fill(place, &vector(500));
        assert_eq!(cache.nearest(&vector(500), &Scope::default(), 1, false).here[0].0, "d5");
        for i in 0..90 {
            cache.remove(&format!("d{i}"));
        }
        cache.remove("never there");
        assert_eq!(
            (cache.drawers(), cache.nearest(&vector(1), &wing("a"), 99, false).here.len()),
            (10, 10)
        );
        for i in 0..90 {
            cache.put(&format!("a longer name {i}"), "c", "r");
        }
        assert_eq!((cache.drawers(), cache.blocks.len()), (100, 1));
        assert!(cache.find("d3").is_none() && cache.find("a longer name 3").is_some());
        assert_eq!(cache.nearest(&vector(1), &wing("c"), 999, false).here.len(), 90);
    }

    #[test]
    fn it_gives_memory_back_and_takes_it_again() {
        let mut cache = Cache::new(70);
        let all: Vec<_> = (0..2 * BLOCK + 9).map(|i| (format!("d{i}"), vector(i))).collect();
        for (id, vector) in &all {
            let place = cache.put(id, "w", "r");
            cache.fill(place, vector);
        }
        let (query, everywhere) = (vector(all.len()), Scope::default());
        let search = |cache: &Cache| cache.nearest(&query, &everywhere, 10, false);
        let whole = search(&cache);
        assert_eq!((cache.blocks(), whole.aside.len()), ((3, 3), 0));
        cache.release(2);
        let part = search(&cache);
        assert_eq!(cache.blocks(), (3, 1));
        assert!((1_000..=ASIDE).contains(&part.aside.len()));
        let known: HashMap<_, _> = all.iter().cloned().collect();
        let to = |id: String| {
            let (a, b) = (unit(&query).unwrap(), unit(&known[&id]).unwrap());
            (id, 1.0 - f64::from(dot(&a, &b)))
        };
        let others = part.aside.iter().cloned().map(to).collect();
        let found = part.with(others, 10);
        assert!(found.iter().zip(&whole.here).all(|(a, b)| (a.1 - b.1).abs() < 1e-5));

        let (number, changes, ids) = cache.bare().unwrap();
        assert_eq!(ids.len(), BLOCK);
        let place = cache.find(&ids[0]).unwrap();
        cache.fill(place, &known[&ids[0]]);
        cache.restore(number, changes, &all);
        assert_eq!(cache.blocks(), (3, 1));
        while let Some((number, changes, _)) = cache.bare() {
            cache.restore(number, changes, &all);
        }
        assert_eq!((cache.blocks(), search(&cache)), ((3, 3), whole));
    }

    #[test]
    fn it_leaves_other_filters_to_the_storage() {
        assert!(scope(json!({"source_file": "x"})).is_none());
        assert!(scope(json!({"wing": {"$ne": "x"}})).is_none());
        let query = Query { after: Some("d".into()), ..Query::default() };
        assert!(Scope::of(&query).is_none());
        assert_eq!(Scope::of(&Query::default()), Some(Scope::default()));
    }
}
