//! Search for encrypted palaces. PostgreSQL only holds ciphertext, so the vectors and the words of
//! every drawer are decrypted into this process and compared here.

use std::collections::{HashMap, HashSet};

use crate::text;

/// What is kept of one drawer. Its text is not: search reads that from the database for the few
/// drawers it returns.
pub struct Entry {
    /// PostgreSQL's mark for the version of the row.
    pub version: i64,
    /// Scaled to length one. `None` when it has no direction.
    vector: Option<Box<[f32]>>,
    /// Sorted hashes of the distinct words.
    words: Box<[u32]>,
    /// Whether it is a memory, and not a mark that mining left.
    memory: bool,
}

/// The drawers of one collection.
#[derive(Default)]
pub struct Memory {
    /// The counter of writes when this was last read.
    pub seen: Option<i64>,
    pub rows: HashMap<String, Entry>,
}

fn hash(word: &str) -> u32 {
    // FNV-1a. Two words with one hash only add a candidate, which the ranking then drops.
    word.bytes().fold(0x811c_9dc5, |h, b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193))
}

pub fn hashes(words: impl IntoIterator<Item = String>) -> Box<[u32]> {
    let mut out: Vec<u32> = words.into_iter().map(|w| hash(&w)).collect();
    out.sort_unstable();
    out.dedup();
    out.into()
}

pub fn unit(vector: &[f32]) -> Option<Box<[f32]>> {
    let length = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    (length > 0.0).then(|| vector.iter().map(|x| x / length).collect())
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Separate sums let the compiler use the processor's wide registers.
    let mut sums = [0f32; 16];
    let ((x, x_rest), (y, y_rest)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (x, y) in x.iter().zip(y) {
        for i in 0..16 {
            sums[i] += x[i] * y[i];
        }
    }
    let rest: f32 = x_rest.iter().zip(y_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

impl Entry {
    pub fn new(version: i64, vector: Option<Vec<f32>>, document: &str, memory: bool) -> Self {
        let vector = vector.and_then(|v| unit(&v));
        Self { version, vector, words: hashes(text::tokenize(document)), memory }
    }

    /// Cosine distance to a vector of length one. No direction counts as unrelated.
    fn distance(&self, query: &[f32]) -> f64 {
        match &self.vector {
            Some(v) if v.len() == query.len() => 1.0 - f64::from(dot(v, query)),
            _ => 1.0,
        }
    }

    pub fn vector(&self) -> Option<&[f32]> {
        self.vector.as_deref()
    }
}

impl Memory {
    /// The memories, or only those in `only`.
    fn candidates<'a>(
        &'a self,
        only: Option<&'a HashSet<String>>,
    ) -> Box<dyn Iterator<Item = (&'a String, &'a Entry)> + 'a> {
        match only {
            Some(ids) => Box::new(ids.iter().filter_map(|id| self.rows.get_key_value(id))),
            None => Box::new(self.rows.iter().filter(|(_, e)| e.memory)),
        }
    }

    pub fn nearest(
        &self,
        query: &[f32],
        only: Option<&HashSet<String>>,
        limit: usize,
    ) -> Vec<(String, f64)> {
        let Some(query) = unit(query) else { return vec![] };
        let mut found: Vec<(f64, &String)> =
            self.candidates(only).map(|(id, e)| (e.distance(&query), id)).collect();
        let order =
            |a: &(f64, &String), b: &(f64, &String)| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1));
        if found.len() > limit && limit > 0 {
            found.select_nth_unstable_by(limit - 1, order);
        }
        found.truncate(limit);
        found.sort_by(order);
        found.into_iter().map(|(distance, id)| (id.clone(), distance)).collect()
    }

    /// The drawers that share the most of `words`, with their distance when `query` is given.
    pub fn sharing(
        &self,
        words: &[u32],
        query: Option<&[f32]>,
        only: Option<&HashSet<String>>,
        limit: usize,
    ) -> Vec<(String, Option<f64>)> {
        let query = query.and_then(unit);
        let shared = |e: &Entry| words.iter().filter(|w| e.words.binary_search(w).is_ok()).count();
        let mut found: Vec<(usize, &String, &Entry)> = self
            .candidates(only)
            .map(|(id, e)| (shared(e), id, e))
            .filter(|(n, ..)| *n > 0)
            .collect();
        // Among equals, short drawers say more about the words they share.
        found.sort_by(|a, b| (b.0, a.2.words.len(), a.1).cmp(&(a.0, b.2.words.len(), b.1)));
        found.truncate(limit);
        let distance = |e: &Entry| query.as_ref().map(|q| e.distance(q));
        found.into_iter().map(|(_, id, e)| (id.clone(), distance(e))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_finds_by_vector_and_by_word() {
        let mut m = Memory::default();
        let vectors = [vec![2.0, 0.0], vec![1.0, 1.0], vec![0.0, 0.0], vec![1.0, 0.0]];
        let texts = ["red apple", "green apple pie", "red", "[registry] red"];
        for (i, (v, t)) in vectors.into_iter().zip(texts).enumerate() {
            m.rows.insert(i.to_string(), Entry::new(1, Some(v), t, i != 3));
        }
        let near = m.nearest(&[3.0, 0.0], None, 2);
        assert_eq!(near[0], ("0".into(), 0.0));
        assert!(near[1].0 == "1" && (near[1].1 - 0.292_893).abs() < 1e-5);
        let only = HashSet::from(["1".to_owned()]);
        assert_eq!(m.nearest(&[3.0, 0.0], Some(&only), 9).len(), 1);
        let words = hashes(["red".to_owned(), "apple".to_owned()]);
        let found: Vec<String> =
            m.sharing(&words, None, None, 9).into_iter().map(|(id, _)| id).collect();
        assert_eq!(found, ["0", "2", "1"]);
        let a: Vec<f32> = (0..35).map(|i| i as f32).collect();
        assert_eq!(dot(&a, &a), a.iter().map(|x| x * x).sum::<f32>());
    }
}
