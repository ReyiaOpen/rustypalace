//! Writes one short line about each drawer in AAAK, the shorthand of MemPalace: who, what, a
//! sentence that says the most, feelings and marks. A summary leaves most of the text out, so it
//! never takes the place of its drawer.

use std::collections::HashMap;
use std::path::Path;
use std::sync::LazyLock;

use anyhow::{Context, Result};
use regex::Regex;
use serde_json::{Value, json};

use crate::palace::Palace;
use crate::store::{Change, Drawer, NewDrawer, Query};
use crate::text::canonical_wing;

const BATCH: i64 = 500;

/// Words that tell a feeling, and the code of the feeling.
const FEELINGS: &[(&str, &str)] = &[
    ("decided", "determ"),
    ("prefer", "convict"),
    ("worried", "anx"),
    ("excited", "excite"),
    ("frustrated", "frust"),
    ("confused", "confuse"),
    ("love", "love"),
    ("hate", "rage"),
    ("hope", "hope"),
    ("fear", "fear"),
    ("trust", "trust"),
    ("happy", "joy"),
    ("sad", "grief"),
    ("surprised", "surprise"),
    ("grateful", "grat"),
    ("curious", "curious"),
    ("wonder", "wonder"),
    ("anxious", "anx"),
    ("relieved", "relief"),
    ("satisf", "satis"),
    ("disappoint", "grief"),
    ("concern", "anx"),
];
/// Words that tell what kind of memory a text is.
const MARKS: &[(&str, &[&str])] = &[
    (
        "DECISION",
        &["decided", "chose", "switched", "migrated", "replaced", "instead of", "because"],
    ),
    ("ORIGIN", &["founded", "created", "started", "born", "launched", "first time"]),
    (
        "CORE",
        &["core", "fundamental", "essential", "principle", "belief", "always", "never forget"],
    ),
    ("PIVOT", &["turning point", "changed everything", "realized", "breakthrough", "epiphany"]),
    (
        "TECHNICAL",
        &[
            "api",
            "database",
            "architecture",
            "deploy",
            "infrastructure",
            "algorithm",
            "framework",
            "server",
            "config",
        ],
    ),
];
/// Words in sentences that say why.
const TELLING: &[&str] = &[
    "decided",
    "because",
    "instead",
    "prefer",
    "switched",
    "chose",
    "realized",
    "important",
    "key",
    "critical",
    "discovered",
    "learned",
    "conclusion",
    "solution",
    "reason",
    "why",
    "breakthrough",
    "insight",
];
const STOP: &str = "\
    the a an is are was were be been being have has had do does did will would could should may \
    might shall can to of in for on with at by from as into about between through during before \
    after above below up down out off over under again further then once here there when where why \
    how all each every both few more most other some such no nor not only own same so than too \
    very just don now and but or if while that this these those it its i we you he she they me him \
    her us them my your his our their what which who whom also much many like because since get got \
    use used using make made thing things way well really want need";

fn is_stop(word: &str) -> bool {
    static WORDS: LazyLock<std::collections::HashSet<&str>> =
        LazyLock::new(|| STOP.split_whitespace().collect());
    WORDS.contains(word)
}

/// Codes that stand for names in summaries.
#[derive(Default)]
pub struct Codes(Vec<(String, String)>);

impl Codes {
    /// Reads `{"entities": {"Alice": "ALC"}}`.
    pub fn load(path: &Path) -> Result<Self> {
        let shown = path.display();
        let raw = std::fs::read(path).with_context(|| format!("cannot read {shown}"))?;
        let file: Value =
            serde_json::from_slice(&raw).with_context(|| format!("{shown} is not valid JSON"))?;
        let codes = file["entities"].as_object().into_iter().flatten();
        // Names in lower case are often words too, so they are not looked for.
        let lower = |name: &str| name.to_lowercase() == name && name.to_uppercase() != name;
        let codes = codes.filter(|(name, _)| !lower(name));
        Ok(Self(codes.filter_map(|(n, c)| Some((n.clone(), c.as_str()?.to_owned()))).collect()))
    }

    fn find(&self, text: &str) -> Vec<String> {
        let lower = text.to_lowercase();
        let mut found: Vec<String> = Vec::new();
        for (name, code) in &self.0 {
            if lower.contains(&name.to_lowercase()) && !found.contains(code) {
                found.push(code.clone());
            }
        }
        if !found.is_empty() {
            return found;
        }
        // Words that start with a capital inside a sentence are probably names.
        for word in text.split_whitespace().skip(1) {
            let word: String = word.chars().filter(char::is_ascii_alphabetic).collect();
            let mut letters = word.chars();
            let capital = letters.next().is_some_and(|c| c.is_ascii_uppercase());
            let rest = letters.as_str();
            let name = capital && !rest.is_empty() && rest.chars().all(|c| c.is_ascii_lowercase());
            let code: String = word.chars().take(3).collect::<String>().to_uppercase();
            if name && !is_stop(&word.to_lowercase()) && !found.contains(&code) {
                found.push(code);
                if found.len() == 3 {
                    break;
                }
            }
        }
        found
    }
}

/// The three words that matter most: those used often, and names of things.
fn topics(text: &str) -> Vec<String> {
    static WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new("[a-zA-Z][a-zA-Z_-]{2,}").unwrap());
    let mut counts: Vec<(String, i64)> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    for word in WORD.find_iter(text).map(|m| m.as_str()) {
        let lower = word.to_ascii_lowercase();
        if is_stop(&lower) {
            continue;
        }
        let i = *at.entry(lower.clone()).or_insert_with(|| {
            counts.push((lower, 0));
            counts.len() - 1
        });
        let capital = word.starts_with(|c: char| c.is_ascii_uppercase());
        let inner = word[1..].contains(|c: char| c.is_ascii_uppercase());
        let joined = word.contains(['_', '-']) || inner;
        counts[i].1 += 1 + 2 * i64::from(capital) + 2 * i64::from(joined);
    }
    counts.sort_by_key(|(_, n)| -n);
    counts.into_iter().take(3).map(|(word, _)| word).collect()
}

/// The sentence that says the most, cut to a line.
fn sentence(text: &str) -> Option<String> {
    let mut best: Option<(i64, &str)> = None;
    for part in text.split(['.', '!', '?', '\n']).map(str::trim) {
        let length = part.chars().count();
        if length <= 10 {
            continue;
        }
        let lower = part.to_lowercase();
        let telling = TELLING.iter().filter(|w| lower.contains(**w)).count() as i64;
        let score = 2 * telling + i64::from(length < 80) + i64::from(length < 40)
            - 2 * i64::from(length > 150);
        if best.is_none_or(|(most, _)| score > most) {
            best = Some((score, part));
        }
    }
    best.map(|(_, part)| match part.chars().count() > 55 {
        true => part.chars().take(52).collect::<String>() + "...",
        false => part.to_owned(),
    })
}

fn signals<'a>(found: impl Iterator<Item = &'a str>) -> String {
    let mut out: Vec<&str> = Vec::new();
    for code in found {
        if !out.contains(&code) && out.len() < 3 {
            out.push(code);
        }
    }
    out.join("+")
}

/// The summary of one drawer.
pub fn summarize(drawer: &Drawer, codes: &Codes) -> String {
    let text = drawer.document.as_str();
    let lower = text.to_lowercase();
    let or = |value: String, other: &str| if value.is_empty() { other.to_owned() } else { value };
    let names: Vec<String> = codes.find(text).into_iter().take(3).collect();
    let mut parts =
        vec![format!("0:{}", or(names.join("+"), "???")), or(topics(text).join("_"), "misc")];
    parts.extend(sentence(text).map(|s| format!("\"{s}\"")));
    parts.push(signals(FEELINGS.iter().filter(|(w, _)| lower.contains(w)).map(|(_, code)| *code)));
    let marks = MARKS.iter().filter(|(_, words)| words.iter().any(|w| lower.contains(w)));
    parts.push(signals(marks.map(|(mark, _)| *mark)));
    parts.retain(|p| !p.is_empty());
    let line = parts.join("|");
    let meta = |key: &str| or(drawer.meta(key).to_owned(), "?");
    if drawer.meta("wing").is_empty() && drawer.meta("source_file").is_empty() {
        return line;
    }
    let source = Path::new(drawer.meta("source_file")).file_stem().unwrap_or_default();
    let source = or(source.to_string_lossy().into_owned(), "?");
    format!("{}|{}|{}|{source}\n{line}", meta("wing"), meta("room"), meta("date"))
}

/// About how many tokens a text is for a language model.
fn tokens(text: &str) -> i64 {
    ((text.split_whitespace().count() as f64 * 1.3) as i64).max(1)
}

impl Palace {
    /// Summarises the drawers of a wing or of the palace, and stores the summaries beside them.
    /// With `dry_run` it shows some and stores nothing.
    pub async fn compress(
        &self,
        wing: Option<&str>,
        codes: &Codes,
        dry_run: bool,
    ) -> Result<Value> {
        let wing = wing.map(canonical_wing).transpose()?;
        let query = Query { filter: wing.map(|w| json!({"wing": w})), ..Query::default() };
        let (mut offset, mut before, mut after) = (0, 0, 0);
        let mut shown = Vec::new();
        loop {
            let drawers = self.store.list(&query, Some(BATCH), offset, false).await?;
            let mut rows = Vec::new();
            for drawer in &drawers {
                let summary = summarize(drawer, codes);
                let (long, short) = (tokens(&drawer.document), tokens(&summary));
                before += long;
                after += short;
                if shown.len() < 10 {
                    shown.push(summary.clone());
                }
                let mut metadata = drawer.metadata.clone();
                let ratio = long as f64 / short as f64;
                metadata.insert("kind".into(), "aaak".into());
                metadata.insert("compression_ratio".into(), json!((ratio * 10.0).round() / 10.0));
                metadata.insert("original_tokens".into(), long.into());
                rows.push(NewDrawer { id: drawer.id.clone(), document: summary, metadata });
            }
            if !dry_run && !rows.is_empty() {
                self.file_in(&self.summaries, rows, Change::default()).await?;
            }
            offset += drawers.len() as i64;
            if (drawers.len() as i64) < BATCH {
                break;
            }
        }
        let mut out = json!({
            "dry_run": dry_run, "drawers": offset, "tokens_before": before, "tokens_after": after,
            "note": "token counts are estimates, and summaries leave most of the text out",
        });
        if dry_run {
            out["examples"] = json!(shown);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summaries_match_python() {
        // The expected lines come from Python MemPalace's Dialect.compress.
        let text = "We talked. Priya decided to use GraphQL instead of REST because the mobile \
                    app needs fewer calls! I am worried about caching.";
        let mut drawer = Drawer {
            id: "d".into(),
            document: text.into(),
            metadata: Default::default(),
            distance: None,
        };
        let expected = "0:PRI|graphql_rest_priya|\"Priya decided to use GraphQL instead of REST \
                        because...\"|determ+anx|DECISION";
        assert_eq!(summarize(&drawer, &Codes::default()), expected);
        let meta = json!({"wing": "app", "source_file": "/a/b.tar.md"});
        drawer.metadata = meta.as_object().unwrap().clone();
        drawer.document = "ok".into();
        assert_eq!(summarize(&drawer, &Codes::default()), "app|?|?|b.tar\n0:???|misc");
        let codes = Codes(vec![("Ok".into(), "OKK".into())]);
        assert!(summarize(&drawer, &codes).ends_with("\n0:OKK|misc"));
    }
}
