//! Validation, identifiers, lexical scoring and the stored-text escape format.
//!
//! Identifiers and stored forms match Python MemPalace so both programs can use the same tables.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use anyhow::{Result, bail};
use chrono::{DateTime, NaiveDate, SecondsFormat, Utc};
use regex::Regex;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

use crate::encoding::mend;

pub const MAX_NAME: usize = 128;
pub const MAX_CONTENT: usize = 100_000;
pub const ID_RECIPE: &str = "v3";

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Timestamp in the form Python's `datetime.isoformat()` writes.
pub fn now_iso() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false)
}

/// Most characters of a search that are used.
const QUERY: usize = 250;

/// Shortens a long search to its last question or, if it asks none, to its end. What people write
/// before the question, or a program puts there, would else outweigh it.
pub fn focus(query: &str) -> &str {
    static SENTENCE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#"[^\n。！？]*?(?:[.!?]+["')\]]*(?:\s|$)|[。！？\n]|$)"#).unwrap()
    });
    let asks = |s: &&str| {
        let end = s.trim_end_matches(['"', '\'', ')', ']']);
        end.ends_with(['?', '？']) && s.chars().count() >= 10
    };
    // Where the last characters of a text start.
    let end = |text: &str| -> usize {
        let Some((at, _)) = text.char_indices().rev().nth(QUERY - 1) else { return 0 };
        // It may be in the middle of a word.
        let whole = text[..at].is_empty() || text[..at].ends_with(char::is_whitespace);
        at + if whole { 0 } else { text[at..].find(char::is_whitespace).unwrap_or(0) }
    };
    if end(query) == 0 {
        return query;
    }
    let sentences = SENTENCE.find_iter(query).map(|s| s.as_str().trim());
    let text = sentences.filter(asks).last().unwrap_or(query);
    text[end(text)..].trim_start()
}

/// Whole-second UTC timestamp ending in `Z`, the canonical form for graph facts and events.
pub fn now_z() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true)
}

// ---------------------------------------------------------------- validation

pub fn sanitize_name(value: &str, field: &str) -> Result<String> {
    static SAFE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^[\w](?:[\w .'\-]*[\w.'\-])?$").unwrap());
    check_name(value, field, &SAFE)
}

/// The name of a wing to file in, kept as it is written. Wings may also use `:` and `~`, which
/// wikis have in the names of their spaces, and start with a hyphen, as some repositories do.
pub fn sanitize_wing(value: &str) -> Result<String> {
    static SAFE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^[\w~\-](?:[\w .'\-:~]*[\w.'\-:~])?$").unwrap());
    check_name(value, "wing", &SAFE)
}

fn check_name(value: &str, field: &str, safe: &Regex) -> Result<String> {
    let value = value.trim();
    if value.is_empty() {
        bail!("{field} must be a non-empty string");
    }
    if value.chars().count() > MAX_NAME {
        bail!("{field} exceeds maximum length of {MAX_NAME} characters");
    }
    if value.contains("..") || value.contains(['/', '\\']) {
        bail!("{field} contains invalid path characters");
    }
    if !safe.is_match(value) {
        bail!("{field} contains invalid characters");
    }
    Ok(value.to_owned())
}

/// Lower-case wing slug: spaces and hyphens become underscores.
pub fn wing_slug(name: &str) -> String {
    static BAD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\w.']+").unwrap());
    static DOTS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\.{2,}").unwrap());
    let slug = name.to_lowercase().replace([' ', '-'], "_");
    let slug = BAD.replace_all(&slug, "_");
    let slug = DOTS.replace_all(&slug, ".");
    let slug: String = slug.chars().take(120).collect();
    slug.trim_matches(['_', '.', '\'']).to_owned()
}

/// What the spellings of one wing have in common: names with the same key differ only in case and
/// in which separators they use. A `~` counts, because it tells a person's space from another one.
pub fn wing_key(name: &str) -> String {
    let parts: Vec<String> = name.trim().split('~').map(wing_slug).collect();
    match parts.iter().all(String::is_empty) {
        // A name of signs alone is only like itself.
        true => name.trim().to_owned(),
        false => parts.join("~"),
    }
}

/// The form that mining gives to the names of folders and to the wings it is told.
pub fn canonical_wing(value: &str) -> Result<String> {
    let name = sanitize_wing(value)?;
    let slug = wing_slug(&name);
    if slug.is_empty() {
        bail!("wing has no letters or digits");
    }
    Ok(slug)
}

/// Graph values may hold punctuation. `limit` is off for lookups so old long names stay reachable.
pub fn sanitize_fact(value: &str, field: &str, limit: bool) -> Result<String> {
    let value = value.trim();
    if value.is_empty() {
        bail!("{field} must be a non-empty string");
    }
    if value.contains('\0') {
        bail!("{field} contains null bytes");
    }
    if limit && value.chars().count() > MAX_NAME {
        bail!("{field} exceeds maximum length of {MAX_NAME} characters");
    }
    Ok(value.to_owned())
}

pub fn sanitize_content(value: &str) -> Result<()> {
    if value.trim().is_empty() {
        bail!("content must be a non-empty string");
    }
    if value.chars().count() > MAX_CONTENT {
        bail!("content exceeds maximum length of {MAX_CONTENT} characters");
    }
    if value.contains('\0') {
        let wide = "; it looks like UTF-16 that was read with the wrong encoding";
        bail!("content contains null bytes{}", if mend(value).is_some() { wide } else { "" });
    }
    Ok(())
}

/// Accepts `YYYY-MM-DD` or a whole-second UTC datetime, and returns it in canonical form.
pub fn sanitize_temporal(value: Option<&str>, field: &str) -> Result<Option<String>> {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    if value.len() == 10 && NaiveDate::parse_from_str(value, "%Y-%m-%d").is_ok() {
        return Ok(Some(value.to_owned()));
    }
    static UTC: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(Z|\+00:00)$").unwrap());
    if UTC.is_match(value)
        && let Ok(parsed) = DateTime::parse_from_rfc3339(value)
    {
        return Ok(Some(parsed.to_utc().to_rfc3339_opts(SecondsFormat::Secs, true)));
    }
    bail!("{field}={value:?} is not YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ")
}

/// Parses a search date bound. A value without an offset is read as UTC.
pub fn parse_instant(value: &str, field: &str) -> Result<DateTime<Utc>> {
    let v = value.trim();
    if let Ok(d) = DateTime::parse_from_rfc3339(&v.replacen(' ', "T", 1)) {
        return Ok(d.to_utc());
    }
    if let Ok(d) = NaiveDate::parse_from_str(v, "%Y-%m-%d") {
        return Ok(d.and_hms_opt(0, 0, 0).unwrap().and_utc());
    }
    for format in ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%dT%H:%M"] {
        if let Ok(d) = chrono::NaiveDateTime::parse_from_str(v, format) {
            return Ok(d.and_utc());
        }
    }
    bail!("{field}={value:?} is not an ISO date or datetime")
}

/// Date-only facts cover the whole day: they start at midnight and end at its last second.
pub fn temporal_start(v: &str) -> String {
    if v.len() == 10 { format!("{v}T00:00:00Z") } else { v.to_owned() }
}

pub fn temporal_end(v: &str) -> String {
    if v.len() == 10 { format!("{v}T23:59:59Z") } else { v.to_owned() }
}

// ---------------------------------------------------------------- identifiers

/// SHA-256 over length-prefixed parts, so different splits of the same text never collide.
fn parts_hash(parts: &[&str], len: usize) -> String {
    let key: String = parts.iter().map(|p| format!("{}:{p}", p.chars().count())).collect();
    sha256_hex(key.as_bytes())[..len].to_owned()
}

pub fn drawer_id(wing: &str, room: &str, content: &str) -> String {
    format!("drawer_{wing}_{room}_{}", parts_hash(&[wing, room, content], 24))
}

pub fn chunk_drawer_id(wing: &str, room: &str, source: &str, index: usize) -> String {
    format!("drawer_{wing}_{room}_{}", parts_hash(&[source, &index.to_string()], 24))
}

pub fn convo_drawer_id(wing: &str, room: &str, source: &str, mode: &str, index: usize) -> String {
    format!("drawer_{wing}_{room}_{}", parts_hash(&[source, mode, &index.to_string()], 24))
}

/// Id of the row that marks a conversation file as done.
pub fn registry_id(source: &str, mode: &str) -> String {
    format!("_reg_{}", parts_hash(&[source, mode], 24))
}

/// Id of one live exchange. The time tells repeated exchanges apart.
pub fn exchange_id(wing: &str, room: &str, source: &str, filed_at: &str, content: &str) -> String {
    format!("drawer_{wing}_{room}_{}", parts_hash(&[source, filed_at, content], 24))
}

/// Another id for a row whose own id is held by a drawer that was moved.
pub fn displaced_id(id: &str) -> String {
    let prefix = id.rsplit_once('_').map_or("", |(p, _)| p);
    format!("{prefix}_{}", parts_hash(&["displaced", id], 24))
}

pub fn triple_id(sub: &str, pred: &str, obj: &str, from: Option<&str>, recorded: &str) -> String {
    format!("t_{sub}_{pred}_{obj}_{}", parts_hash(&[from.unwrap_or("None"), recorded], 12))
}

/// Tunnels have no direction, so both argument orders give one id.
pub fn tunnel_id(a: (&str, &str), b: (&str, &str)) -> String {
    let mut ends = [format!("{}/{}", a.0, a.1), format!("{}/{}", b.0, b.1)];
    ends.sort();
    sha256_hex(format!("{}\u{2194}{}", ends[0], ends[1]).as_bytes())[..16].to_owned()
}

pub fn stamped_id(prefix: &str) -> String {
    let suffix: [u8; 6] = rand::random();
    format!("{prefix}_{}_{}", Utc::now().format("%Y%m%dT%H%M%SZ"), hex::encode(suffix))
}

/// Entity id: normalised name with spaces as `_`; literal `_` and `%` are percent-encoded.
pub fn entity_id(name: &str) -> String {
    let lower = name.nfc().collect::<String>().to_lowercase();
    let joined = lower.split_whitespace().collect::<Vec<_>>().join(" ");
    joined.replace('%', "%25").replace('_', "%5F").replace(' ', "_")
}

pub fn predicate_key(p: &str) -> String {
    p.to_lowercase().replace(' ', "_")
}

// ---------------------------------------------------------------- stored text

pub const ESCAPE_FLAG: &str = "_mempalace_escaped";
pub const ESCAPE_PREFIX: &str = "\u{1}mpesc:";

fn escape(text: &str, changed: &mut bool) -> String {
    // PostgreSQL text cannot hold NUL. Rust strings cannot hold lone surrogates, so only NUL
    // and text that already looks escaped need handling on the write side.
    if !text.contains('\0') && !text.starts_with(ESCAPE_PREFIX) {
        return text.to_owned();
    }
    *changed = true;
    format!("{ESCAPE_PREFIX}{}", text.replace('\\', "\\\\").replace('\0', "\\0"))
}

fn unescape(text: &str) -> String {
    let Some(body) = text.strip_prefix(ESCAPE_PREFIX) else {
        return text.to_owned();
    };
    let mut out = String::with_capacity(body.len());
    let mut chars = body.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('0') => out.push('\0'),
            Some('u') => {
                let code: String = chars.by_ref().take(4).collect();
                let c = u32::from_str_radix(&code, 16).ok().and_then(char::from_u32);
                out.push(c.unwrap_or('\u{FFFD}'));
            }
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    out
}

fn map_strings(value: &Value, f: &mut impl FnMut(&str) -> String) -> Value {
    match value {
        Value::String(s) => Value::String(f(s)),
        Value::Array(a) => Value::Array(a.iter().map(|v| map_strings(v, f)).collect()),
        Value::Object(o) => {
            Value::Object(o.iter().map(|(k, v)| (k.clone(), map_strings(v, f))).collect())
        }
        other => other.clone(),
    }
}

pub fn encode_record(doc: &str, meta: &Map<String, Value>) -> Result<(String, Value)> {
    let mut changed = false;
    let doc = escape(doc, &mut changed);
    let mut out = Map::new();
    for (k, v) in meta.iter().filter(|(k, _)| *k != ESCAPE_FLAG) {
        if k.contains('\0') {
            bail!("metadata key {k:?} contains a null byte");
        }
        out.insert(k.clone(), map_strings(v, &mut |s| escape(s, &mut changed)));
    }
    if changed {
        out.insert(ESCAPE_FLAG.into(), 1.into());
    }
    Ok((doc, Value::Object(out)))
}

pub fn decode_record(doc: String, meta: Value) -> (String, Map<String, Value>) {
    let Value::Object(mut meta) = meta else {
        return (doc, Map::new());
    };
    if meta.remove(ESCAPE_FLAG).is_none() {
        return (doc, meta);
    }
    let decoded = meta.iter().map(|(k, v)| (k.clone(), map_strings(v, &mut |s| unescape(s))));
    (unescape(&doc), decoded.collect())
}

pub fn encode_operand(value: &Value) -> Value {
    map_strings(value, &mut |s| escape(s, &mut false))
}

// ---------------------------------------------------------------- lexical scoring

pub fn is_cjk(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{4dbf}'
        | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{faff}')
}

/// Lower-case words of two or more characters. CJK runs become overlapping character pairs.
pub fn tokenize(text: &str) -> Vec<String> {
    static WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\w{2,}").unwrap());
    let lower = text.to_lowercase();
    let mut out = Vec::new();
    for word in WORD.find_iter(&lower) {
        let chars: Vec<char> = word.as_str().chars().collect();
        for run in chars.chunk_by(|a, b| is_cjk(*a) == is_cjk(*b)) {
            if is_cjk(run[0]) && run.len() > 1 {
                out.extend(run.windows(2).map(|w| w.iter().collect::<String>()));
                if run.len() > 2 {
                    out.push(run.iter().collect());
                }
            } else {
                out.push(run.iter().collect());
            }
        }
    }
    out
}

/// Okapi BM25 of `query` against each document, with IDF taken from the documents themselves.
pub fn bm25(query: &str, docs: &[&str]) -> Vec<f64> {
    const K1: f64 = 1.5;
    const B: f64 = 0.75;
    let terms: HashSet<String> = tokenize(query).into_iter().collect();
    let tokens: Vec<Vec<String>> = docs.iter().map(|d| tokenize(d)).collect();
    let total: usize = tokens.iter().map(Vec::len).sum();
    if terms.is_empty() || total == 0 {
        return vec![0.0; docs.len()];
    }
    let n = docs.len() as f64;
    let average = total as f64 / n;
    let counts: Vec<HashMap<&str, f64>> = tokens
        .iter()
        .map(|toks| {
            let mut m = HashMap::new();
            for t in toks.iter().filter(|t| terms.contains(*t)) {
                *m.entry(t.as_str()).or_insert(0.0) += 1.0;
            }
            m
        })
        .collect();
    let idf: HashMap<&str, f64> = terms
        .iter()
        .map(|t| {
            let df = counts.iter().filter(|c| c.contains_key(t.as_str())).count() as f64;
            (t.as_str(), ((n - df + 0.5) / (df + 0.5) + 1.0).ln())
        })
        .collect();
    counts
        .iter()
        .zip(&tokens)
        .map(|(tf, toks)| {
            let norm = K1 * (1.0 - B + B * toks.len() as f64 / average);
            tf.iter().map(|(t, f)| idf[t] * f * (K1 + 1.0) / (f + norm)).sum()
        })
        .collect()
}

/// Splits text into pieces of at most `size` characters that join back to the original.
pub fn split_chars(text: &str, size: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    chars.chunks(size).map(|c| c.iter().collect()).collect()
}

pub fn preview(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn long_searches_are_cut_to_the_question() {
        let long = "We moved billing to the new cluster, version 2.1, and it fails at night. ";
        let before = long.repeat(5);
        let is = |query: String, want: &str| assert_eq!(focus(&query), want);
        is("short. Is it? Yes".into(), "short. Is it? Yes");
        is("é".repeat(250), &"é".repeat(250));
        is(format!("{before}How do we rotate the key?"), "How do we rotate the key?");
        is(format!("What fails in v2.1? {before}Ok?"), "What fails in v2.1?");
        is(
            format!("{before}\nこれは何をするためのものですか？"),
            "これは何をするためのものですか？",
        );
        is(format!("She asked: \"who did it?\" {before}"), "She asked: \"who did it?\"");
        let end = focus(&before);
        assert!(before.ends_with(&format!(" {end}")) || end.len() < 250, "{end}");
        assert!((230..=250).contains(&end.len()) && end.ends_with("at night. "), "{end}");
        assert_eq!(focus(&"é".repeat(400)).chars().count(), 250);
        assert_eq!(focus(&format!("{}?", "why ".repeat(100))).chars().count(), 249);
    }

    #[test]
    fn names_are_checked() {
        assert!(sanitize_name("../etc", "room").is_err());
        assert!(sanitize_name("a/b", "room").is_err());
        assert!(sanitize_name("", "room").is_err());
        assert_eq!(canonical_wing("My Project-X").unwrap(), "my_project_x");
    }

    #[test]
    fn wings_keep_their_names() {
        for name in
            ["PaperPlanes", "garden-notes", "-kite-lab", "wiki:Team Notes", "wiki:~ann", "a.B"]
        {
            assert_eq!(sanitize_wing(name).unwrap(), name);
        }
        assert_eq!(canonical_wing("-kite-lab").unwrap(), "kite_lab");
        for name in ["", "a/b", "a..b", "a\nb", "a\0", "<b>"] {
            assert!(sanitize_wing(name).is_err(), "{name:?}");
        }
        assert_eq!(wing_key("Garden-Notes"), wing_key("garden_notes"));
        assert_eq!(wing_key("wiki:Ann"), wing_key("Wiki_ann"));
        assert_ne!(wing_key("wiki:~ann"), wing_key("wiki:ann"));
        assert_ne!(wing_key("~~"), wing_key(""));
    }

    #[test]
    fn nul_round_trips() {
        let meta = json!({"k": "a\0b\\"}).as_object().unwrap().clone();
        let (doc, stored) = encode_record("x\0\\0y", &meta).unwrap();
        assert!(!doc.contains('\0') && !stored.to_string().contains("\\u0000"));
        assert_eq!(decode_record(doc, stored), ("x\0\\0y".to_owned(), meta));
    }

    #[test]
    fn text_that_looks_escaped_is_kept() {
        let text = format!("{ESCAPE_PREFIX}\\0");
        let (doc, meta) = encode_record(&text, &Map::new()).unwrap();
        assert_eq!(decode_record(doc, meta).0, text);
    }

    #[test]
    fn cjk_becomes_pairs() {
        assert_eq!(tokenize("記憶宮"), ["記憶", "憶宮", "記憶宮"]);
    }

    #[test]
    fn rarer_terms_score_higher() {
        let s = bm25("postgres index", &["postgres one", "postgres index", "nothing here"]);
        assert!(s[1] > s[0] && s[0] > s[2] && s[2] == 0.0);
    }

    #[test]
    fn temporal_values_are_strict() {
        assert!(sanitize_temporal(Some("2026-02-30"), "d").is_err());
        assert!(sanitize_temporal(Some("2026"), "d").is_err());
        let v = sanitize_temporal(Some("2026-01-02T03:04:05+00:00"), "d").unwrap();
        assert_eq!(v.as_deref(), Some("2026-01-02T03:04:05Z"));
    }

    #[test]
    fn entity_ids_keep_punctuation() {
        assert_ne!(entity_id("O'Brien"), entity_id("OBrien"));
        assert_ne!(entity_id("a_b"), entity_id("a b"));
    }
}
