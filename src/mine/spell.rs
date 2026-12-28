//! Optional correction of typing mistakes in what the user wrote.
//!
//! Off unless asked for, because the palace is meant to keep text as written. Anything that may
//! be a name, a path or an identifier is left alone.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::sync::{LazyLock, Mutex};

use regex::Regex;

/// Words with how often each is used. From SymSpell (MIT, Wolf Garbe).
static WORDS: LazyLock<HashMap<String, u64>> = LazyLock::new(|| {
    let packed: &[u8] = include_bytes!("../../data/words-en.txt.gz");
    let mut text = String::new();
    flate2::read::GzDecoder::new(packed).read_to_string(&mut text).expect("valid word list");
    let pairs = text.lines().filter_map(|l| l.trim_start_matches('\u{feff}').split_once(' '));
    pairs.filter_map(|(word, n)| Some((word.to_owned(), n.trim().parse().ok()?))).collect()
});

#[derive(Default)]
pub struct Speller {
    /// Lower-case names of people and projects.
    pub names: HashSet<String>,
    seen: Mutex<HashMap<String, String>>,
}

impl Speller {
    pub fn new(names: HashSet<String>) -> Self {
        Self { names, seen: Mutex::default() }
    }

    pub fn correct(&self, text: &str) -> String {
        static TOKEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\S+").unwrap());
        TOKEN.replace_all(text, |c: &regex::Captures<'_>| self.token(&c[0])).into_owned()
    }

    fn token(&self, token: &str) -> String {
        static KEEP: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(concat!(
                r"[\d_`*#{}\[\]\\-]|[A-Z][a-z]+[A-Z]|^[A-Z_@#$%^&*()+=\[\]{}|<>?.:/\\]+$",
                r"|(?i:https?://|www\.|/Users/|~/|\.[a-z]{2,4}$)"
            ))
            .unwrap()
        });
        let body = token.trim_start_matches(|c| "'\"(<\u{2018}\u{201c}\u{ab}".contains(c));
        let word = body.trim_end_matches(|c| ".,!?;:'\")>\u{2019}\u{201d}\u{bb}".contains(c));
        let length = word.chars().count();
        if length < 4
            || KEEP.is_match(word)
            || word.starts_with(char::is_uppercase)
            || self.names.contains(&word.to_lowercase())
            || WORDS.contains_key(&word.to_lowercase())
        {
            return token.to_owned();
        }
        let fixed = {
            let mut seen = self.seen.lock().expect("the speller never panics");
            seen.entry(word.to_owned()).or_insert_with(|| closest(word)).clone()
        };
        let before = &token[..token.len() - body.len()];
        format!("{before}{fixed}{}", &body[word.len()..])
    }
}

/// The most used word one edit away, or two edits away when there is none.
fn closest(word: &str) -> String {
    let best = |words: &mut dyn Iterator<Item = String>| {
        words.filter_map(|w| WORDS.get(&w).map(|n| (*n, w))).max().map(|(_, w)| w)
    };
    let near = edits(word);
    let found = best(&mut near.iter().cloned())
        .or_else(|| best(&mut near.iter().flat_map(|w| edits(w).into_iter())));
    found.unwrap_or_else(|| word.to_owned())
}

fn edits(word: &str) -> Vec<String> {
    let chars: Vec<char> = word.chars().collect();
    let mut out = Vec::new();
    let build = |parts: &[&[char]]| parts.concat().into_iter().collect::<String>();
    for i in 0..=chars.len() {
        let (a, b) = chars.split_at(i);
        if let Some((_, rest)) = b.split_first() {
            out.push(build(&[a, rest]));
        }
        if b.len() > 1 {
            out.push(build(&[a, &[b[1], b[0]], &b[2..]]));
        }
        for c in ('a'..='z').chain(['\'']) {
            if !b.is_empty() {
                out.push(build(&[a, &[c], &b[1..]]));
            }
            out.push(build(&[a, &[c], b]));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_plain_typos_are_fixed() {
        let speller = Speller::new(HashSet::from(["zorblat".to_owned()]));
        assert_eq!(speller.correct("the qestion befor\nthis"), "the question before\nthis");
        let kept = "Niamh zorblat train_tset ~/befor chromaDB befor2 (Riley) kno";
        assert_eq!(speller.correct(kept), kept);
    }
}
