//! Patterns for finding names in text, for the languages MemPalace knows.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{LazyLock, Mutex};

use regex::{Regex, RegexBuilder};
use serde::Deserialize;
use serde_json::Value;

/// Longest name worth looking for. Longer runs without white space are paths, hashes or encoded
/// data.
const MAX_NAME_RUN: usize = 24;

#[derive(Default, Deserialize)]
#[serde(default)]
struct Section {
    candidate_pattern: String,
    multi_word_pattern: String,
    person_verb_patterns: Vec<String>,
    pronoun_patterns: Vec<String>,
    dialogue_patterns: Vec<String>,
    direct_address_pattern: String,
    project_verb_patterns: Vec<String>,
    stopwords: Vec<String>,
}

/// From MemPalace (MIT). Python needs extra rules for scripts that write vowels as marks. Here
/// `\b` already counts marks as part of a word.
static LANGUAGES: LazyLock<HashMap<String, Section>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../data/languages.json")).expect("valid language data")
});

static COMMON_WORDS: LazyLock<HashSet<&str>> =
    LazyLock::new(|| include_str!("../../data/common-words.txt").lines().collect());

/// Product names of several words, longest first.
static KNOWN_SYSTEMS: LazyLock<Vec<(&str, Phrase)>> = LazyLock::new(|| {
    let mut names: Vec<&str> = include_str!("../../data/known-systems.txt").lines().collect();
    names.sort_by_key(|n| std::cmp::Reverse(n.len()));
    names.into_iter().map(|n| (n, Phrase::new(n, false))).collect()
});

/// Capitalised words that start sentences or name roles, days and months.
const FILLER: &[&str] = &[
    "the",
    "this",
    "that",
    "these",
    "those",
    "when",
    "where",
    "what",
    "why",
    "who",
    "which",
    "how",
    "after",
    "before",
    "then",
    "now",
    "here",
    "there",
    "and",
    "but",
    "or",
    "yet",
    "so",
    "if",
    "else",
    "yes",
    "no",
    "maybe",
    "okay",
    "user",
    "assistant",
    "system",
    "tool",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

pub fn available() -> Vec<&'static str> {
    let mut found: Vec<&str> = LANGUAGES.keys().map(String::as_str).collect();
    found.sort_unstable();
    found
}

fn section(code: &str) -> Option<&'static Section> {
    let code = code.trim();
    LANGUAGES.iter().find(|(name, _)| name.eq_ignore_ascii_case(code)).map(|(_, s)| s)
}

/// A name to find as a whole word, in any case.
pub struct Phrase {
    pattern: Regex,
    /// Chinese, Japanese and Korean text joins names to the next word.
    open: (bool, bool),
}

impl Phrase {
    pub fn new(name: &str, cjk_joins: bool) -> Self {
        let mark = |c: &char| !matches!(u32::from(*c), 0xFE00..=0xFE0F | 0xE0100..=0xE01EF);
        let joins = |c: Option<char>| cjk_joins && c.is_some_and(is_cjk);
        let open = (joins(name.chars().next()), joins(name.chars().rev().find(mark)));
        let pattern = RegexBuilder::new(&regex::escape(name)).case_insensitive(true).build();
        Self { pattern: pattern.expect("an escaped name is a valid pattern"), open }
    }

    fn spans(&self, text: &str) -> Vec<(usize, usize)> {
        let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
        let (mut out, mut from) = (Vec::new(), 0);
        while let Some(m) = self.pattern.find_at(text, from) {
            let before = self.open.0 || !word(text[..m.start()].chars().next_back());
            let after = self.open.1 || !word(text[m.end()..].chars().next());
            if before && after {
                out.push((m.start(), m.end()));
                from = m.end();
            } else {
                from = m.start() + text[m.start()..].chars().next().map_or(1, char::len_utf8);
            }
        }
        out
    }

    pub fn is_in(&self, text: &str) -> bool {
        !self.spans(text).is_empty()
    }
}

fn is_cjk(c: char) -> bool {
    matches!(u32::from(c),
        0x3005 | 0x3006 | 0x3007 | 0x303B | 0x1100..=0x11FF | 0x2E80..=0x2EFF | 0x302E..=0x302F
        | 0x3040..=0x30FF | 0x3130..=0x318F | 0x31C0..=0x31FF | 0x3400..=0x4DBF
        | 0x4E00..=0x9FFF | 0xA960..=0xA97F | 0xAC00..=0xD7FF | 0xF900..=0xFAFF
        | 0xFF65..=0xFF9F | 0xFFA0..=0xFFDC | 0x1AFF0..=0x1AFFF | 0x1B000..=0x1B16F
        | 0x20000..=0x2A6DF | 0x2A700..=0x2EE5F | 0x2F800..=0x2FA1F | 0x30000..=0x3347F)
}

/// The patterns of the chosen languages together.
pub struct Lexicon {
    candidates: Vec<Regex>,
    phrases: Vec<Regex>,
    stopwords: HashSet<String>,
    /// Common English words are only filtered when English is one of the languages.
    english: bool,
    pronouns: Option<Regex>,
    person_verbs: Vec<&'static str>,
    dialogue: Vec<&'static str>,
    direct: Vec<&'static str>,
    project_verbs: Vec<&'static str>,
    compiled: Mutex<HashMap<String, Option<Regex>>>,
}

impl Lexicon {
    /// Unknown languages are left out. English is used when none is left.
    pub fn new(languages: &[String], ignored: &HashSet<String>) -> Self {
        let mut sections: Vec<&Section> = languages.iter().filter_map(|l| section(l)).collect();
        if sections.iter().all(|s| s.candidate_pattern.is_empty() && s.stopwords.is_empty()) {
            sections = section("en").into_iter().collect();
        }
        let wrap = |of: fn(&Section) -> &String| {
            let raw = sections.iter().map(|s| of(s)).filter(|p| !p.is_empty());
            raw.filter_map(|p| Regex::new(&format!(r"\b({p})\b")).ok()).collect::<Vec<_>>()
        };
        let list = |of: fn(&'static Section) -> &'static Vec<String>| {
            let mut seen = HashSet::new();
            let all = sections.iter().flat_map(|s| of(s)).map(String::as_str);
            all.filter(|p| seen.insert(*p)).collect::<Vec<_>>()
        };
        let pronouns = list(|s| &s.pronoun_patterns).join("|");
        let stopwords = sections.iter().flat_map(|s| &s.stopwords).map(|w| w.to_lowercase());
        Self {
            candidates: wrap(|s| &s.candidate_pattern),
            phrases: wrap(|s| &s.multi_word_pattern),
            stopwords: stopwords.chain(ignored.iter().cloned()).collect(),
            english: languages.is_empty() || languages.iter().any(|l| l.trim() == "en"),
            pronouns: (!pronouns.is_empty())
                .then(|| Regex::new(&format!("(?i){pronouns}")).ok())
                .flatten(),
            person_verbs: list(|s| &s.person_verb_patterns),
            dialogue: list(|s| &s.dialogue_patterns),
            direct: sections
                .iter()
                .map(|s| s.direct_address_pattern.as_str())
                .filter(|p| !p.is_empty())
                .collect(),
            project_verbs: list(|s| &s.project_verb_patterns),
            compiled: Mutex::default(),
        }
    }

    pub fn is_common(&self, word: &str) -> bool {
        self.english && COMMON_WORDS.contains(word.to_lowercase().as_str())
    }

    pub fn is_stopword(&self, word: &str) -> bool {
        self.stopwords.contains(&word.to_lowercase())
    }

    /// Counts names of several words that are known as one thing, and blanks them out, so that
    /// "Claude Code" is not also counted as "Claude" and "Code".
    fn known_systems(text: &str) -> (String, Vec<(String, usize)>) {
        let mut text = text.to_owned();
        let mut found = Vec::new();
        for (name, phrase) in KNOWN_SYSTEMS.iter() {
            let spans = phrase.spans(&text);
            if !spans.is_empty() {
                found.push(((*name).to_owned(), spans.len()));
            }
            for (start, end) in spans.into_iter().rev() {
                text.replace_range(start..end, &" ".repeat(end - start));
            }
        }
        (text, found)
    }

    /// Names with how often each occurs, first seen first.
    fn count(&self, text: &str, filler: bool) -> (String, Vec<(String, usize)>) {
        static RUN: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(&format!("[!-~]{{{MAX_NAME_RUN},}}")).unwrap());
        let (text, mut counts) = Self::known_systems(text);
        let short = RUN.replace_all(&text, " ");
        let mut index: HashMap<String, usize> =
            counts.iter().enumerate().map(|(i, (n, _))| (n.clone(), i)).collect();
        for pattern in &self.candidates {
            for m in pattern.find_iter(&short) {
                let word = m.as_str();
                let lower = word.to_lowercase();
                if self.stopwords.contains(&lower)
                    || (filler && FILLER.contains(&lower.as_str()))
                    || self.is_common(word)
                {
                    continue;
                }
                let at = *index.entry(word.to_owned()).or_insert_with(|| {
                    counts.push((word.to_owned(), 0));
                    counts.len() - 1
                });
                counts[at].1 += 1;
            }
        }
        (text, counts)
    }

    /// Names that occur at least twice, first seen first.
    pub fn repeated(&self, text: &str) -> Vec<(String, usize)> {
        let end = text.char_indices().nth(5000).map_or(text.len(), |(i, _)| i);
        let (_, counts) = self.count(&text[..end], true);
        counts.into_iter().filter(|(_, n)| *n >= 2).collect()
    }

    /// Names that occur at least three times, with their counts, most frequent first.
    pub fn candidates(&self, text: &str) -> Vec<(String, usize)> {
        let (text, mut counts) = self.count(text, false);
        counts.retain(|(name, _)| name.chars().count() >= 2);
        for pattern in &self.phrases {
            for m in pattern.find_iter(&text) {
                let phrase = m.as_str();
                if phrase.split_whitespace().any(|w| self.is_stopword(w)) {
                    continue;
                }
                match counts.iter_mut().find(|(name, _)| name == phrase) {
                    Some(found) => found.1 += 1,
                    None => counts.push((phrase.to_owned(), 1)),
                }
            }
        }
        counts.retain(|(_, n)| *n >= 3);
        counts.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        counts
    }

    fn pattern(&self, pattern: &str, name: &str) -> Option<Regex> {
        // A brace that does not hold the name makes the pattern invalid in Python as well.
        if pattern.replace("{name}", "").contains(['{', '}']) {
            return None;
        }
        let full = pattern.replace("{name}", &regex::escape(name));
        let mut compiled = self.compiled.lock().expect("nothing panics while it holds this");
        if compiled.len() > 2000 {
            compiled.clear();
        }
        let build = |p: &str| {
            RegexBuilder::new(p).case_insensitive(true).multi_line(p.starts_with('^')).build().ok()
        };
        compiled.entry(full.clone()).or_insert_with(|| build(&full)).clone()
    }

    fn hits(&self, patterns: &[&str], name: &str, text: &str) -> Vec<(String, usize)> {
        let count = |p: &&str| {
            let n = self.pattern(p, name)?.find_iter(text).count();
            (n > 0).then(|| ((*p).to_owned(), n))
        };
        patterns.iter().filter_map(count).collect()
    }

    /// Weighs signs that a name is a person against signs that it is a project.
    pub fn score(&self, name: &str, text: &str, lines: &[&str]) -> Score {
        let mut s = Score::default();
        for (pattern, n) in self.hits(&self.dialogue, name, text) {
            // One line such as `Created: 2026-04-21` is a label. Speakers come back.
            let bare = pattern.ends_with(r":\s") && !pattern.ends_with(r"[:\s]");
            if !(bare && n < 2) {
                s.person += 3 * n;
                s.person_signs.push(format!("dialogue marker ({n}x)"));
            }
        }
        for (_, n) in self.hits(&self.person_verbs, name, text) {
            s.person += 2 * n;
            s.person_signs.push(format!("'{name} ...' action ({n}x)"));
        }
        if let Some(pronouns) = &self.pronouns {
            let lower = name.to_lowercase();
            let near = |i: &usize| {
                let window = &lines[i.saturating_sub(2)..(i + 3).min(lines.len())];
                pronouns.is_match(&window.join(" "))
            };
            let named = (0..lines.len()).filter(|i| lines[*i].to_lowercase().contains(&lower));
            s.pronouns = named.filter(near).count();
            if s.pronouns > 0 {
                s.person += 2 * s.pronouns;
                s.person_signs.push(format!("pronoun nearby ({}x)", s.pronouns));
            }
        }
        let direct: usize = self.hits(&self.direct, name, text).iter().map(|(_, n)| n).sum();
        if direct > 0 {
            s.person += 4 * direct;
            s.person_signs.push(format!("addressed directly ({direct}x)"));
        }
        for (_, n) in self.hits(&self.project_verbs, name, text) {
            s.project += 2 * n;
            s.project_signs.push(format!("project verb ({n}x)"));
        }
        for (pattern, label) in [
            (r"\b{name}[-_]v?\d+(?:\.\d+)*\b", "versioned/hyphenated"),
            (r"\b{name}\.(py|js|ts|yaml|yml|json|sh)\b", "code file reference"),
        ] {
            let n: usize = self.hits(&[pattern], name, text).iter().map(|(_, n)| n).sum();
            if n > 0 {
                s.project += 3 * n;
                s.project_signs.push(format!("{label} ({n}x)"));
            }
        }
        s.person_signs.truncate(3);
        s.project_signs.truncate(3);
        s
    }
}

#[derive(Default)]
pub struct Score {
    pub person: usize,
    pub project: usize,
    pub pronouns: usize,
    pub person_signs: Vec<String>,
    pub project_signs: Vec<String>,
}

/// Words the user never wants as names, from `entity_stopwords.json` in the state folder.
pub fn ignored_words(state: &Path) -> HashSet<String> {
    let raw = std::fs::read_to_string(state.join("entity_stopwords.json")).unwrap_or_default();
    let data: Value = serde_json::from_str(&raw).unwrap_or_default();
    let words = data.get("words").unwrap_or(&data).as_array().cloned().unwrap_or_default();
    let words = words.iter().filter_map(Value::as_str).map(|w| w.trim().to_lowercase());
    words.filter(|w| !w.is_empty()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lexicon(languages: &[&str]) -> Lexicon {
        let languages: Vec<String> = languages.iter().map(|l| (*l).to_owned()).collect();
        Lexicon::new(&languages, &HashSet::new())
    }

    #[test]
    fn every_language_compiles() {
        for (code, s) in LANGUAGES.iter() {
            let l = lexicon(&[code]);
            let given = usize::from(!s.candidate_pattern.is_empty());
            assert!(l.candidates.len() >= given, "{code}");
            assert!(l.pronouns.is_some(), "{code}");
            let all = [&l.person_verbs, &l.dialogue, &l.direct, &l.project_verbs];
            for pattern in all.into_iter().flatten() {
                assert!(l.pattern(pattern, "Anna").is_some(), "{code}: {pattern}");
            }
        }
    }

    #[test]
    fn known_products_are_one_name() {
        let found =
            lexicon(&["en"]).repeated("Claude Code and Riley. Claude Code. Riley. Code Code");
        assert_eq!(found, [("Claude Code".to_owned(), 2), ("Riley".to_owned(), 2)]);
    }

    #[test]
    fn names_in_other_scripts_are_found() {
        let text = "अनीता ने कहा। अनीता गई। अनीता आई।";
        assert!(lexicon(&["hi"]).candidates(text).iter().any(|(n, _)| n == "अनीता"));
        assert!(Phrase::new("山田", true).is_in("昨日山田さんと"));
        assert!(!Phrase::new("Ana", true).is_in("Banana"));
    }

    #[test]
    fn people_are_told_from_projects() {
        let text = "Riley said hi. Riley asked her. Hey Riley, she laughed.\nbuilding Zorb with Zorb-core and Zorb.py";
        let lines: Vec<&str> = text.lines().collect();
        let l = lexicon(&["en"]);
        assert!(l.score("Riley", text, &lines).person > 8);
        let zorb = l.score("Zorb", text, &lines);
        assert!(zorb.project > 5, "{:?}", zorb.project_signs);
    }
}
