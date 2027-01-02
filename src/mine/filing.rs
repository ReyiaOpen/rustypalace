//! Replaces the drawers of one source file, and works out which files need it.
//!
//! The marks left on drawers are the ones Python MemPalace leaves, so either program can tell
//! what the other has already mined.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::LazyLock;

use anyhow::Result;
use regex::Regex;
use serde_json::{Map, Value, json};

use crate::encoding::Encoding;
use crate::ocr;
use crate::palace::Palace;
use crate::store::{Change, Drawer, NewDrawer, Store};
use crate::text::{displaced_id, parse_instant};

/// Raised when the text filed from the same source changes, so that files are mined again.
pub const NORMALIZE_VERSION: i64 = 3;

/// The mark for the version of the code that cut a conversation into drawers.
pub fn chunker_mark(mode: &str) -> (&'static str, i64) {
    match mode {
        "general" => ("general_extractor_version", 2),
        _ => ("convo_chunker_version", 3),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Producer {
    Project,
    Format,
    Convo,
    Registry,
    Sweep,
    Diary,
    Adapter,
    Manual,
    Unknown,
}

/// Which part of the program filed a drawer, read from the marks each one leaves.
pub fn producer(meta: &Map<String, Value>) -> Producer {
    let text = |key: &str| meta.get(key).and_then(Value::as_str).unwrap_or("");
    let has = |key: &str| meta.get(key).is_some_and(|v| !v.is_null());
    match text("ingest_mode") {
        "convos" => return Producer::Convo,
        "registry" => return Producer::Registry,
        "sweep" => return Producer::Sweep,
        "extract" => return Producer::Format,
        // Written by the first version of this port.
        "projects" => return Producer::Project,
        "" => {}
        _ => return Producer::Unknown,
    }
    if text("source_session") == "daily_diary" {
        Producer::Diary
    } else if text("type") == "diary_entry" {
        Producer::Manual
    } else if !text("adapter_name").is_empty() {
        Producer::Adapter
    } else if has("normalize_version") || has("chunk_total") {
        Producer::Project
    } else if has("id_recipe") {
        Producer::Manual
    } else if has("source_mtime") {
        Producer::Project
    } else {
        Producer::Unknown
    }
}

/// Whether the palace may be the only place this text still exists.
pub fn preserved(meta: &Map<String, Value>) -> bool {
    use Producer::{Convo, Diary, Manual, Sweep};
    matches!(producer(meta), Convo | Sweep | Diary | Manual)
}

/// The new drawers of one source, and which of its stored drawers they replace.
pub struct Refile<'a> {
    pub source: &'a str,
    pub owner: Producer,
    /// Conversations can be filed once by exchange and once by memory type.
    pub mode: Option<&'a str>,
    /// Leaves copies in other wings alone.
    pub wing: Option<&'a str>,
    pub rows: Vec<NewDrawer>,
    /// The row that marks a conversation file as done.
    pub completion: Option<NewDrawer>,
}

#[derive(Default)]
pub struct Filed {
    /// The drawers as they were filed. One that somebody moved stays where they put it.
    pub rows: Vec<(String, Map<String, Value>)>,
    /// Whether all text was already stored.
    pub unchanged: bool,
}

fn in_mode(meta: &Map<String, Value>, mode: Option<&str>) -> bool {
    let stored = meta.get("extract_mode").and_then(Value::as_str);
    let ingest = meta.get("ingest_mode").and_then(Value::as_str);
    match (mode, stored) {
        (None, _) => true,
        (Some(want), Some(have)) => want == have,
        (Some(want), None) => want == "exchange" && matches!(ingest, None | Some("convos")),
    }
}

fn owns(owner: Producer, meta: &Map<String, Value>) -> bool {
    let found = producer(meta);
    found == owner || (owner == Producer::Convo && found == Producer::Registry)
}

/// What a drawer says about itself, without what it says about the whole file.
fn own_fields(meta: &Map<String, Value>) -> BTreeMap<&String, &Value> {
    const FILE: &[&str] = &[
        "filed_at",
        "last_modified",
        "authored_at",
        "added_by",
        "source_mtime",
        "source_fingerprint",
        "chunk_total",
        "transforms",
        "source_encoding",
    ];
    meta.iter().filter(|(k, v)| !FILE.contains(&k.as_str()) && !v.is_null()).collect()
}

/// Whether the stored drawer can stay exactly as it is.
fn settled(stored: &Drawer, new: &NewDrawer, total: usize) -> bool {
    let has = |m: &Map<String, Value>, k: &str| m.get(k).is_some_and(|v| !v.is_null());
    if has(&new.metadata, "source_fingerprint") && !has(&stored.metadata, "source_fingerprint") {
        return false;
    }
    let old = stored.metadata.get("chunk_total").and_then(Value::as_f64);
    old.is_none_or(|n| n <= total as f64)
        && own_fields(&stored.metadata) == own_fields(&new.metadata)
}

/// Older versions gave every drawer of a transcript the newest date in the file.
fn dated_too_late(old: &Map<String, Value>, new: &Map<String, Value>) -> bool {
    let when = |m: &Map<String, Value>| {
        m.get("authored_at")?.as_str().and_then(|v| parse_instant(v, "authored_at").ok())
    };
    new.get("authored_at") != new.get("filed_at")
        && matches!((when(old), when(new)), (Some(a), Some(b)) if a > b)
}

impl Palace {
    /// Files a source's drawers and removes the ones they replace, all in one transaction.
    ///
    /// Text that did not change keeps its vector. Earlier text of a conversation is kept as a
    /// revision. Drawers another part of the program filed under the same path are left alone.
    pub async fn refile(&self, r: Refile<'_>) -> Result<Filed> {
        let stored = self.store.source_rows(r.source).await?;
        let scope: HashSet<String> = stored
            .iter()
            .filter(|d| owns(r.owner, &d.metadata) && in_mode(&d.metadata, r.mode))
            .filter(|d| r.wing.is_none_or(|w| d.meta("wing") == w))
            .map(|d| d.id.clone())
            .collect();
        let placed = keep_moved(&stored, r.rows, r.owner, r.mode, r.wing);
        let total = placed.rows.len();
        let by_id: HashMap<&str, &Drawer> = stored.iter().map(|d| (d.id.as_str(), d)).collect();
        let preserving = matches!(r.owner, Producer::Convo | Producer::Diary);
        let one_pass = r.completion.is_some();

        let mut change = Change::default();
        let mut keep: HashSet<String> = placed.spared;
        let mut out = Filed { rows: vec![], unchanged: total > 0 };
        let mut journal = |d: &Drawer, reason: &str| {
            if producer(&d.metadata) != Producer::Registry {
                let mut meta = d.metadata.clone();
                meta.insert("revision_reason".into(), reason.into());
                change.journal.push((d.id.clone(), d.document.clone(), meta));
            }
        };
        let mut upsert = Vec::new();
        for mut row in placed.rows {
            keep.insert(row.id.clone());
            row.metadata.insert("chunk_total".into(), total.into());
            out.rows.push((row.id.clone(), row.metadata.clone()));
            match by_id.get(row.id.as_str()) {
                Some(old) if old.document == row.document => {
                    if one_pass && settled(old, &row, total) {
                        if dated_too_late(&old.metadata, &row.metadata) {
                            let mut meta = old.metadata.clone();
                            let date = row.metadata["authored_at"].clone();
                            meta.insert("authored_at".into(), date);
                            change.restamp.push((row.id, meta));
                        }
                    } else {
                        change.restamp.push((row.id, row.metadata));
                    }
                }
                old => {
                    out.unchanged = false;
                    if let Some(old) = old
                        && (preserving || placed.journaled.contains(&old.id))
                    {
                        journal(old, "remine_overwrite");
                    }
                    upsert.push(row);
                }
            }
        }
        if let Some(mut row) = r.completion {
            // Another wing's mark can hold this id after its drawers were moved.
            while by_id
                .get(row.id.as_str())
                .is_some_and(|d| d.metadata.get("wing") != row.metadata.get("wing"))
            {
                row.id = displaced_id(&row.id);
            }
            keep.insert(row.id.clone());
            match by_id.get(row.id.as_str()) {
                Some(old) if old.document == row.document => {
                    change.restamp.push((row.id, row.metadata));
                }
                _ => upsert.push(row),
            }
        }
        let mut stale = Vec::new();
        for d in stored.iter().filter(|d| scope.contains(&d.id) && !keep.contains(&d.id)) {
            if preserving || placed.journaled.contains(&d.id) {
                journal(d, "remine_prune");
            }
            if producer(&d.metadata) != Producer::Registry {
                out.unchanged = false;
            }
            stale.push(d.id.clone());
        }
        change.delete = stale;
        self.file(upsert, change).await?;
        Ok(out)
    }
}

// ---------------------------------------------------------------- moved drawers

struct Placed {
    rows: Vec<NewDrawer>,
    /// Drawers whose text a person rewrote. They no longer come from the source.
    spared: HashSet<String>,
    /// Moved drawers whose text the source no longer has.
    journaled: HashSet<String>,
}

/// Moving a drawer to another wing or room keeps its id, which names where it was filed first.
fn filed_elsewhere(
    id: &str,
    meta: &Map<String, Value>,
    incoming: &HashMap<String, Map<String, Value>>,
) -> bool {
    if let Some(new) = incoming.get(id) {
        return meta.get("wing") != new.get("wing") || meta.get("room") != new.get("room");
    }
    let text = |k: &str| meta.get(k).and_then(Value::as_str).unwrap_or("");
    placed_in(id).is_some_and(|p| p != format!("{}_{}", text("wing"), text("room")))
}

fn placed_in(id: &str) -> Option<&str> {
    static ID: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^drawer_(.+)_[0-9a-f]{16,}$").unwrap());
    let place = ID.captures(id)?.get(1)?.as_str();
    (!place.starts_with("diary_v2_")).then_some(place)
}

/// Leaves drawers that somebody moved where they are, holding the text they held. Without this,
/// mining the source again would file that text a second time in its old place.
fn keep_moved(
    stored: &[Drawer],
    rows: Vec<NewDrawer>,
    owner: Producer,
    mode: Option<&str>,
    only: Option<&str>,
) -> Placed {
    let mut placed = Placed { rows, spared: HashSet::new(), journaled: HashSet::new() };
    let incoming: HashMap<_, _> =
        placed.rows.iter().map(|r| (r.id.clone(), r.metadata.clone())).collect();
    let wing = placed.rows.first().and_then(|r| r.metadata["wing"].as_str()).map(str::to_owned);
    let own: Vec<&Drawer> = stored
        .iter()
        .filter(|d| producer(&d.metadata) == owner && in_mode(&d.metadata, mode))
        .collect();
    let handle = |d: &Drawer| match d.meta("parent_drawer_id") {
        "" => d.id.clone(),
        parent => parent.to_owned(),
    };
    let elsewhere: Vec<&Drawer> = own
        .iter()
        .copied()
        .filter(|d| filed_elsewhere(&handle(d), &d.metadata, &incoming))
        .collect();
    if elsewhere.is_empty() {
        return placed;
    }
    let ours = |d: &Drawer| {
        if !filed_elsewhere(&d.id, &d.metadata, &incoming) {
            return false;
        }
        if incoming.contains_key(&d.id) {
            return true;
        }
        let Some(place) = placed_in(&d.id) else { return false };
        let old_wing = place.strip_suffix(&format!("_{}", d.meta("room")));
        match only {
            Some(only) => match old_wing {
                Some(w) => w == only,
                None => {
                    let wings = stored.iter().map(|d| d.meta("wing")).chain([only]);
                    let named = wings.filter(|w| place.starts_with(&format!("{w}_")));
                    named.max_by_key(|w| w.len()) == Some(only)
                }
            },
            // Moved into the wing this mine files to: an ordinary drawer of it from here on.
            None => {
                let here = Some(d.meta("wing")) == wing.as_deref();
                let from_here = place.starts_with(&format!("{}_", d.meta("wing")));
                !(here && !from_here && old_wing.is_some())
            }
        }
    };
    let texts: HashSet<&str> = placed.rows.iter().map(|r| r.document.as_str()).collect();
    let mut moved: Vec<&Drawer> = Vec::new();
    for d in &elsewhere {
        let (mine, known) = (ours(d), texts.contains(d.document.as_str()));
        if !d.meta("rewritten_at").is_empty() && !(mine && known) {
            placed.spared.insert(d.id.clone());
            continue;
        }
        if mine {
            moved.push(d);
        }
        if !known {
            placed.journaled.insert(d.id.clone());
        }
    }

    // Pairs each moved drawer with the new row that has its text: at its position, then anywhere,
    // then the most similar text that is new.
    let mut holder: HashMap<usize, &Drawer> = HashMap::new();
    let mut left: Vec<&Drawer> = Vec::new();
    for d in &moved {
        let at = placed.rows.iter().position(|r| {
            r.metadata["chunk_index"].as_i64() == Some(d.chunk_index()) && r.document == d.document
        });
        match at.filter(|i| !holder.contains_key(i)) {
            Some(i) => drop(holder.insert(i, d)),
            None => left.push(d),
        }
    }
    let mut unmatched: Vec<&Drawer> = Vec::new();
    for d in left {
        let free = |i: &usize| !holder.contains_key(i) && placed.rows[*i].document == d.document;
        match (0..placed.rows.len()).find(free) {
            Some(i) => drop(holder.insert(i, d)),
            None => unmatched.push(d),
        }
    }
    if !unmatched.is_empty() {
        let moved_ids: HashSet<&str> = moved.iter().map(|d| d.id.as_str()).collect();
        let others: HashSet<&str> = own
            .iter()
            .filter(|d| !moved_ids.contains(d.id.as_str()) && !placed.spared.contains(&d.id))
            .filter(|d| only.is_none_or(|w| d.meta("wing") == w))
            .map(|d| d.document.as_str())
            .collect();
        let fresh: Vec<(usize, &str)> = placed
            .rows
            .iter()
            .enumerate()
            .filter(|(i, r)| !holder.contains_key(i) && !others.contains(r.document.as_str()))
            .map(|(i, r)| (i, r.document.as_str()))
            .collect();
        for (i, d) in most_similar(&unmatched, &fresh) {
            holder.insert(i, d);
        }
    }

    let mut taken: HashSet<String> = moved.iter().map(|d| d.id.clone()).collect();
    for d in own.iter().filter(|d| placed.spared.contains(&d.id)) {
        taken.extend([d.id.clone(), handle(d)]);
    }
    for (i, row) in placed.rows.iter_mut().enumerate() {
        if let Some(d) = holder.get(&i) {
            row.id.clone_from(&d.id);
            for key in ["wing", "room"] {
                row.metadata.insert(key.into(), d.meta(key).into());
            }
        } else {
            while taken.contains(&row.id) {
                row.id = displaced_id(&row.id);
            }
        }
    }
    placed
}

/// Pairs old texts with the new texts they most likely became, which must keep half of them.
fn most_similar<'a>(old: &[&'a Drawer], new: &[(usize, &str)]) -> Vec<(usize, &'a Drawer)> {
    fn shingles(text: &str, step: usize) -> HashSet<String> {
        let chars: Vec<char> = text.chars().collect();
        let last = chars.len().saturating_sub(7).max(1);
        let end = |i: usize| (i + 8).min(chars.len());
        (0..last).step_by(step).map(|i| chars[i..end(i)].iter().collect()).collect()
    }
    let new: Vec<(usize, HashSet<String>)> =
        new.iter().map(|(i, t)| (*i, shingles(t, 1))).collect();
    let mut used = HashSet::new();
    let mut pairs = Vec::new();
    for d in old {
        let parts = shingles(&d.document, 4);
        let shared = |have: &HashSet<String>| parts.iter().filter(|s| have.contains(*s)).count();
        let best = new
            .iter()
            .filter(|(i, _)| !used.contains(i))
            .map(|(i, have)| (shared(have), *i))
            .max_by_key(|(n, i)| (*n, std::cmp::Reverse(*i)));
        if let Some((n, i)) = best
            && n > 0
            && 2 * n >= parts.len()
        {
            used.insert(i);
            pairs.push((i, *d));
        }
    }
    pairs
}

// ---------------------------------------------------------------- what is already mined

#[derive(Default)]
struct Group {
    seen: i64,
    total: f64,
    /// Some row does not say how many there should be. It is trusted.
    untracked: bool,
}

impl Group {
    fn complete(&self) -> bool {
        self.untracked || self.seen as f64 >= self.total
    }
}

/// Which sources are filed, in what state and in which wing. Read once for a whole mine.
#[derive(Default)]
pub struct Mined {
    /// Source, wing, and then the state the source was in when it was mined.
    states: HashMap<String, HashMap<(String, String), Group>>,
    wings: HashMap<String, String>,
}

impl Mined {
    /// Reads the state of `sources`. Conversations are compared by fingerprint, and other files
    /// by modification time, as in Python MemPalace.
    pub async fn read(
        store: &Store,
        sources: &[String],
        owner: Producer,
        mode: Option<&str>,
        ocr: bool,
        encoding: Option<Encoding>,
    ) -> Result<Self> {
        const FIELDS: &[&str] = &[
            "source_file",
            "wing",
            "ingest_mode",
            "extract_mode",
            "source_fingerprint",
            "source_mtime",
            "chunk_total",
            "normalize_version",
            "convo_chunker_version",
            "general_extractor_version",
            "source_session",
            "type",
            "adapter_name",
            "id_recipe",
            "is_sentinel",
            "ocr_version",
            "source_encoding",
        ];
        let mut mined = Self::default();
        let mut drawers: HashMap<String, BTreeMap<String, i64>> = HashMap::new();
        let mut registered: HashMap<String, HashSet<String>> = HashMap::new();
        for (key, count) in store.source_states(FIELDS, sources).await? {
            let meta: Map<String, Value> = FIELDS
                .iter()
                .zip(key)
                .filter_map(|(f, v)| Some(((*f).to_owned(), Value::String(v?))))
                .collect();
            let text = |k: &str| meta.get(k).and_then(Value::as_str).unwrap_or("");
            let number = |k: &str| text(k).parse::<f64>().ok();
            if !owns(owner, &meta) {
                continue;
            }
            let (source, wing) = (text("source_file").to_owned(), text("wing").to_owned());
            if !wing.is_empty() {
                let held =
                    drawers.entry(source.clone()).or_default().entry(wing.clone()).or_default();
                if text("ingest_mode") == "registry" {
                    registered.entry(source.clone()).or_default().insert(wing.clone());
                } else {
                    *held += count;
                }
            }
            let current = |k: &str, want: i64| number(k).is_some_and(|v| v >= want as f64);
            let chunker = mode.filter(|_| owner == Producer::Convo).map(chunker_mark);
            if !in_mode(&meta, mode)
                || !current("normalize_version", NORMALIZE_VERSION)
                || chunker.is_some_and(|(key, version)| !current(key, version))
            {
                continue;
            }
            // A PDF without text may be a scan from before this program could read those.
            let scan = !text("is_sentinel").is_empty() && source.to_lowercase().ends_with(".pdf");
            if ocr && scan && !current("ocr_version", ocr::VERSION) {
                continue;
            }
            // The user says now what was not recognised before.
            let read_as = text("source_encoding");
            let old = !read_as.is_empty() && !read_as.starts_with("utf");
            if old && encoding.is_some_and(|e| e.name() != read_as) {
                continue;
            }
            let state =
                if owner == Producer::Convo { "source_fingerprint" } else { "source_mtime" };
            if text(state).is_empty() {
                continue;
            }
            // A project file lives in one wing, so its drawers count together wherever they are.
            let wing = if owner == Producer::Convo { wing } else { String::new() };
            let states = mined.states.entry(source).or_default();
            let group = states.entry((wing, text(state).to_owned())).or_default();
            group.seen += count;
            match number("chunk_total") {
                Some(n) => group.total = group.total.max(n),
                None => group.untracked = true,
            }
        }
        for (source, held) in drawers {
            let filled = held.values().any(|n| *n > 0);
            let holding = || held.iter().filter(move |(_, n)| !filled || **n > 0);
            let marked = registered.get(&source);
            let with_mark: Vec<_> =
                holding().filter(|(w, _)| marked.is_some_and(|m| m.contains(*w))).collect();
            let choices = if with_mark.is_empty() { holding().collect() } else { with_mark };
            let best = choices.into_iter().min_by_key(|(w, n)| (-**n, (*w).clone()));
            if let Some((wing, _)) = best {
                let wing = wing.clone();
                mined.wings.insert(source, wing);
            }
        }
        Ok(mined)
    }

    /// The wing a conversation is already filed in.
    pub fn wing(&self, source: &str) -> Option<&str> {
        self.wings.get(source).map(String::as_str)
    }

    pub fn has_fingerprint(&self, source: &str, wing: &str, fingerprint: &str) -> bool {
        let key = (wing.to_owned(), fingerprint.to_owned());
        self.states.get(source).and_then(|s| s.get(&key)).is_some_and(Group::complete)
    }

    pub fn has_mtime(&self, source: &str, mtime: f64) -> bool {
        let same = |v: &str| v.parse::<f64>().is_ok_and(|v| (v - mtime).abs() < 0.001);
        self.states
            .get(source)
            .is_some_and(|s| s.iter().any(|((_, state), group)| same(state) && group.complete()))
    }
}

/// Filter for one source, whoever filed it.
pub fn by_source(source: &str) -> Value {
    json!({"source_file": source})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    fn row(id: &str, wing: &str, room: &str, i: i64, text: &str) -> NewDrawer {
        let metadata = meta(json!({
            "wing": wing, "room": room, "chunk_index": i, "normalize_version": 3,
        }));
        NewDrawer { id: id.into(), document: text.into(), metadata }
    }

    fn drawer(id: &str, wing: &str, room: &str, i: i64, text: &str) -> Drawer {
        let NewDrawer { id, document, metadata } = row(id, wing, room, i, text);
        Drawer { id, document, metadata, distance: None }
    }

    #[test]
    fn producers_are_told_apart() {
        let of = |v| producer(&meta(v));
        assert_eq!(of(json!({"ingest_mode": "convos"})), Producer::Convo);
        assert_eq!(of(json!({"normalize_version": 3, "id_recipe": "v3"})), Producer::Project);
        assert_eq!(of(json!({"id_recipe": "v3"})), Producer::Manual);
        assert_eq!(of(json!({"adapter_name": "media", "chunk_total": 1})), Producer::Adapter);
        assert_eq!(of(json!({})), Producer::Unknown);
        assert!(preserved(&meta(json!({"type": "diary_entry"}))));
    }

    #[test]
    fn a_moved_drawer_keeps_its_text_and_place() {
        let (a, b) = ("a".repeat(24), "b".repeat(24));
        let first = format!("drawer_w_r_{a}");
        let second = format!("drawer_w_r_{b}");
        let stored = [drawer(&first, "w", "kept", 0, "the first text of the file, in full")];
        // A line was added above it, so its text is now at the second position.
        let rows = vec![
            row(&first, "w", "r", 0, "something new"),
            row(&second, "w", "r", 1, "the first text of the file, in full"),
        ];
        let placed = keep_moved(&stored, rows, Producer::Project, None, None);
        assert_eq!(placed.rows[1].id, first);
        assert_eq!(placed.rows[1].metadata["room"], "kept");
        assert_ne!(placed.rows[0].id, first);
        assert!(placed.journaled.is_empty());
    }
}
