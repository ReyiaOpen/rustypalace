//! Files a project's text, or chat transcripts, as drawers.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::{Context, Result, bail, ensure};
use ignore::WalkBuilder;
use regex::Regex;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::graph;
use crate::palace::Palace;
use crate::store::{NewDrawer, Query, Replace};
use crate::text::{
    self, ID_RECIPE, chunk_drawer_id, convo_drawer_id, now_iso, sanitize_name, sha256_hex,
    wing_slug,
};

const MAX_FILE: u64 = 10 * 1024 * 1024;
const MAX_TRANSCRIPT: u64 = 200 * 1024 * 1024;
const MIN_CHUNK: usize = 50;
const SKIP_DIRS: &[&str] = &[
    "node_modules",
    "__pycache__",
    "venv",
    "env",
    "dist",
    "build",
    "coverage",
    "htmlcov",
    "target",
];
const SKIP_FILES: &[&str] =
    &["package-lock.json", "yarn.lock", "pnpm-lock.yaml", "mempalace.yaml", "entities.json"];
const EXTENSIONS: &[&str] = &[
    "txt", "md", "rst", "py", "js", "ts", "jsx", "tsx", "json", "jsonl", "yaml", "yml", "html",
    "css", "java", "go", "rs", "swift", "kt", "kts", "rb", "php", "sh", "csv", "sql", "toml",
    "tex", "bib", "c", "h", "cpp", "hpp", "cc", "cxx", "inl", "cs", "csproj", "sln", "razor",
    "cshtml", "al", "ps1", "vue", "svelte", "scala", "lua", "ex", "exs", "proto", "tf",
];

#[derive(Default)]
pub struct Options {
    pub wing: Option<String>,
    pub agent: String,
    pub limit: usize,
    pub dry_run: bool,
    pub include_subagents: bool,
}

#[derive(Default, Deserialize)]
struct ProjectConfig {
    wing: Option<String>,
    #[serde(default)]
    rooms: Vec<RoomConfig>,
}

#[derive(Deserialize)]
struct RoomConfig {
    name: String,
    #[serde(default)]
    keywords: Vec<String>,
}

#[derive(Default)]
struct Report {
    files: usize,
    unchanged: usize,
    drawers: usize,
    skipped: Vec<String>,
    rooms: BTreeMap<String, usize>,
}

struct Piece {
    text: String,
    lines: Option<(usize, usize)>,
}

// ---------------------------------------------------------------- chunking

/// Cuts text into overlapping drawers, preferring paragraph and then line breaks.
fn chunk_text(content: &str, size: usize, overlap: usize) -> Vec<Piece> {
    let chars: Vec<char> = content.trim().chars().collect();
    let overlap = overlap.min(size / 2);
    let mut out: Vec<Piece> = Vec::new();
    let (mut start, mut line, mut counted) = (0, 1, 0);
    while start < chars.len() {
        let mut end = (start + size).min(chars.len());
        if end < chars.len() {
            // A break in the first half would leave a tiny drawer, and could stop progress.
            let floor = start + size / 2 + 1;
            let paragraph =
                (floor..end - 1).rev().find(|i| chars[*i] == '\n' && chars[i + 1] == '\n');
            let newline = || (floor..end).rev().find(|i| chars[*i] == '\n');
            end = paragraph.or_else(newline).unwrap_or(end);
        }
        line += chars[counted..start].iter().filter(|c| **c == '\n').count();
        counted = start;
        let piece: String = chars[start..end].iter().collect();
        let last = line + piece.matches('\n').count();
        let piece = piece.trim();
        if piece.chars().count() >= MIN_CHUNK || (out.is_empty() && end == chars.len()) {
            out.push(Piece { text: piece.to_owned(), lines: Some((line, last)) });
        }
        if end == chars.len() {
            break;
        }
        start = end - overlap;
    }
    out
}

/// Splits long text after whitespace. The pieces join back to exactly the input.
fn split_words(text: &str, size: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let (mut out, mut start) = (Vec::new(), 0);
    while chars.len() - start > size {
        let window = start + size / 2..start + size;
        let cut = window.rev().find(|i| chars[*i].is_whitespace()).map_or(start + size, |i| i + 1);
        out.push(chars[start..cut].iter().collect());
        start = cut;
    }
    out.push(chars[start..].iter().collect());
    out
}

/// One drawer for each user turn and the reply after it, split when it is too long.
fn chunk_turns(transcript: &str, size: usize) -> Vec<Piece> {
    let mut units: Vec<String> = Vec::new();
    let mut quoted = false;
    for line in transcript.lines() {
        let is_user = line.starts_with('>');
        if units.is_empty() || (is_user && !quoted) {
            units.push(String::new());
        }
        quoted = is_user;
        let unit = units.last_mut().expect("a unit was just added");
        unit.push_str(line);
        unit.push('\n');
    }
    let pieces = units.iter().flat_map(|u| split_words(u.trim(), size));
    pieces.filter(|p| !p.trim().is_empty()).map(|text| Piece { text, lines: None }).collect()
}

// ---------------------------------------------------------------- entities

/// Names worth linking: CamelCase identifiers, and capitalised words found inside a sentence.
fn entities(content: &str) -> HashSet<String> {
    static CAMEL: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+\b").unwrap());
    static NAME: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[a-z,] ([A-Z][a-z]{2,}(?: [A-Z][a-z]{2,})?)\b").unwrap());
    let mut counts: HashMap<&str, usize> = HashMap::new();
    let names = NAME.captures_iter(content).filter_map(|c| c.get(1));
    for m in CAMEL.find_iter(content).chain(names) {
        *counts.entry(m.as_str()).or_default() += 1;
    }
    let mut found: Vec<_> = counts.into_iter().filter(|(_, n)| *n > 1).collect();
    found.sort_by_key(|(name, n)| (std::cmp::Reverse(*n), *name));
    found.into_iter().take(40).map(|(name, _)| name.to_owned()).collect()
}

fn entities_in(piece: &str, known: &HashSet<String>) -> String {
    let mut found: Vec<&str> =
        known.iter().map(String::as_str).filter(|e| piece.contains(e)).collect();
    found.sort_unstable();
    found.truncate(12);
    found.join(";")
}

// ---------------------------------------------------------------- transcripts

fn content_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let texts = parts.iter().filter_map(|p| match p {
                Value::String(s) => Some(s.as_str()),
                p => match p["type"].as_str() {
                    None | Some("text" | "input_text" | "output_text") => p["text"].as_str(),
                    _ => None,
                },
            });
            texts.collect::<Vec<_>>().join("\n")
        }
        Value::Object(o) => o.get("parts").map(content_text).unwrap_or_default(),
        _ => String::new(),
    }
}

/// Finds who spoke and what they said, in Claude Code, Codex, Claude and ChatGPT exports.
fn turn(item: &Value) -> Option<(bool, String)> {
    let message = [&item["message"], &item["payload"]].into_iter().find(|m| m.is_object());
    let m = message.unwrap_or(item);
    let role = [&m["role"], &m["sender"], &m["author"]["role"], &item["type"]];
    let user = match role.into_iter().find_map(Value::as_str)? {
        "user" | "human" => true,
        "assistant" | "model" => false,
        _ => return None,
    };
    let text = match content_text(&m["content"]) {
        t if t.is_empty() => m["text"].as_str().unwrap_or("").to_owned(),
        t => t,
    };
    (!text.trim().is_empty()).then(|| (user, text.trim().to_owned()))
}

fn turns_in(value: &Value, out: &mut Vec<(bool, String)>) {
    match value {
        Value::Array(items) => items.iter().for_each(|i| match turn(i) {
            Some(t) => out.push(t),
            None => turns_in(i, out),
        }),
        Value::Object(o) => {
            if let Some(nodes) = o.get("mapping").and_then(Value::as_object) {
                // ChatGPT stores messages as an unordered map of nodes.
                let mut nodes: Vec<&Value> = nodes.values().collect();
                let time = |n: &Value| n["message"]["create_time"].as_f64().unwrap_or(0.0);
                nodes.sort_by(|a, b| time(a).total_cmp(&time(b)));
                out.extend(nodes.into_iter().filter_map(turn));
            } else if let Some(list) =
                ["messages", "chat_messages", "conversations"].iter().find_map(|k| o.get(*k))
            {
                turns_in(list, out);
            }
        }
        _ => {}
    }
}

/// Reads a transcript as text in which user lines start with `>`.
fn transcript(path: &Path, raw: &str) -> Option<String> {
    let mut turns = Vec::new();
    match path.extension()?.to_str()? {
        "jsonl" => {
            let lines = raw.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok());
            turns.extend(lines.filter_map(|v| turn(&v)));
        }
        "json" => turns_in(&serde_json::from_str(raw).ok()?, &mut turns),
        "md" | "txt" => return Some(raw.to_owned()),
        _ => return None,
    }
    if turns.is_empty() {
        return None;
    }
    let mut out = String::new();
    for (user, text) in turns {
        if user {
            text.lines().for_each(|l| out += &format!("> {l}\n"));
        } else {
            out += &format!("{text}\n");
        }
        out.push('\n');
    }
    Some(out)
}

// ---------------------------------------------------------------- mining

fn walker(root: &Path, transcripts: bool) -> ignore::Walk {
    let mut builder = WalkBuilder::new(root);
    if transcripts {
        // Transcripts live in hidden folders, which ignore rules were not written for.
        builder.standard_filters(false);
    } else {
        // Ignore files count even when the project is not a git checkout.
        builder.require_git(false).filter_entry(|e| {
            let name = e.file_name().to_string_lossy();
            !(e.file_type().is_some_and(|t| t.is_dir()) && SKIP_DIRS.contains(&name.as_ref()))
        });
    }
    builder.sort_by_file_name(|a, b| a.cmp(b)).build()
}

fn files(root: &Path, transcripts: bool, subagents: bool) -> Vec<PathBuf> {
    walker(root, transcripts)
        .flatten()
        .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
        .map(ignore::DirEntry::into_path)
        .filter(|p| {
            let extension = p.extension().unwrap_or_default().to_string_lossy().to_lowercase();
            let name = p.file_name().unwrap_or_default().to_string_lossy();
            if transcripts {
                let inside = |d: &str| p.components().any(|c| c.as_os_str() == d);
                return ["jsonl", "json", "md", "txt"].contains(&extension.as_str())
                    && !name.ends_with(".meta.json")
                    && !inside("tool-results")
                    && (subagents || !inside("subagents"));
            }
            EXTENSIONS.contains(&extension.as_str()) && !SKIP_FILES.contains(&name.as_ref())
        })
        .collect()
}

fn load_config(root: &Path) -> Result<ProjectConfig> {
    for name in ["mempalace.yaml", "mempal.yaml"] {
        let path = root.join(name);
        if path.is_file() {
            let raw = std::fs::read_to_string(&path)?;
            return serde_yaml_ng::from_str(&raw)
                .with_context(|| format!("{} is not valid", path.display()));
        }
    }
    Ok(ProjectConfig::default())
}

fn room_for(relative: &Path, content: &str, config: &ProjectConfig) -> String {
    let same = |a: &str, b: &str| wing_slug(a) == wing_slug(b);
    let folders: Vec<String> = relative
        .parent()
        .map(|p| p.iter().map(|s| s.to_string_lossy().into_owned()).collect())
        .unwrap_or_default();
    let stem = relative.file_stem().unwrap_or_default().to_string_lossy();
    for folder in &folders {
        let hit = config
            .rooms
            .iter()
            .find(|r| same(folder, &r.name) || r.keywords.iter().any(|k| same(folder, k)));
        if let Some(room) = hit {
            return room.name.clone();
        }
    }
    if let Some(room) = config.rooms.iter().find(|r| same(&stem, &r.name)) {
        return room.name.clone();
    }
    let head = text::preview(content, 2000).to_lowercase();
    let score = |r: &RoomConfig| -> usize {
        let words = r.keywords.iter().chain([&r.name]).filter(|w| !w.is_empty());
        words.map(|w| head.matches(&w.to_lowercase()).count()).sum()
    };
    let best = config.rooms.iter().map(|r| (score(r), &r.name)).max_by_key(|(n, _)| *n);
    match (best, folders.first()) {
        (Some((n, name)), _) if n > 0 => name.clone(),
        (None, Some(folder)) => {
            let slug = wing_slug(folder);
            if slug.is_empty() { "general".into() } else { slug }
        }
        _ => "general".into(),
    }
}

/// Mines a folder, or one transcript. Files whose content has not changed are left alone.
pub async fn mine(palace: &Palace, source: &str, convos: bool, o: Options) -> Result<Value> {
    let root = Path::new(source).canonicalize().with_context(|| format!("cannot open {source}"))?;
    ensure!(convos || root.is_dir(), "{source} is not a folder");
    let store = &palace.store;
    let Some(_lock) = store.mining_lock().await? else {
        bail!("another mine is already running on this palace");
    };
    let config = if convos { ProjectConfig::default() } else { load_config(&root)? };
    let folder = root.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let wing = o.wing.as_ref().or(config.wing.as_ref()).unwrap_or(&folder);
    let wing = wing_slug(wing);
    ensure!(!wing.is_empty(), "cannot name a wing after {folder:?}; pass one");

    let known = store.group(&["source_file", "content_hash"], Some(json!({"wing": wing}))).await?;
    let known: HashSet<Vec<String>> = known.into_iter().map(|(key, _)| key).collect();
    let (base, list) = if root.is_file() {
        (root.parent().unwrap_or(&root).to_owned(), vec![root.clone()])
    } else {
        let (path, subagents) = (root.clone(), o.include_subagents);
        (root.clone(), tokio::task::spawn_blocking(move || files(&path, convos, subagents)).await?)
    };
    let (mode, limit) = (if convos { "convos" } else { "projects" }, palace.chunk_size());
    let overlap = store.settings.chunk_overlap as usize;
    let mut report = Report::default();
    for path in list {
        if o.limit > 0 && report.files >= o.limit {
            break;
        }
        let name = path.to_string_lossy().into_owned();
        let max = if convos { MAX_TRANSCRIPT } else { MAX_FILE };
        let raw = match tokio::fs::metadata(&path).await {
            Ok(m) if m.len() > max => {
                report.skipped.push(format!("{name}: larger than {} MB", max >> 20));
                continue;
            }
            Ok(_) => tokio::fs::read(&path).await,
            Err(e) => Err(e),
        };
        let raw = match raw {
            Ok(raw) => raw,
            Err(e) => {
                report.skipped.push(format!("{name}: {e}"));
                continue;
            }
        };
        let hash = sha256_hex(&raw);
        if known.contains(&vec![name.clone(), hash.clone()]) {
            report.unchanged += 1;
            continue;
        }
        let content = String::from_utf8_lossy(&raw).into_owned();
        let body = if convos { transcript(&path, &content) } else { Some(content) };
        let Some(body) = body else {
            report.skipped.push(format!("{name}: no conversation found"));
            continue;
        };
        let pieces = match convos {
            true => chunk_turns(&body, limit),
            false => chunk_text(&body, limit, overlap),
        };
        let relative = path.strip_prefix(&base).unwrap_or(&path);
        let room = if convos { "general".into() } else { room_for(relative, &body, &config) };
        let room = sanitize_name(&room, "room").unwrap_or_else(|_| "general".into());
        report.files += 1;
        report.drawers += pieces.len();
        *report.rooms.entry(room.clone()).or_default() += pieces.len();
        if o.dry_run {
            continue;
        }
        let (names, filed) = (entities(&body), now_iso());
        let mut rows = Vec::with_capacity(pieces.len());
        for (i, piece) in pieces.into_iter().enumerate() {
            let mut meta = json!({
                "wing": wing, "room": room, "source_file": name, "chunk_index": i,
                "added_by": o.agent, "filed_at": filed, "ingest_mode": mode, "content_hash": hash,
                "id_recipe": ID_RECIPE,
            });
            if let Some((first, last)) = piece.lines {
                meta["line_start"] = first.into();
                meta["line_end"] = last.into();
            }
            let found = entities_in(&piece.text, &names);
            if !found.is_empty() {
                meta["entities"] = found.into();
            }
            let id = match convos {
                true => convo_drawer_id(&wing, &room, &name, "exchange", i),
                false => chunk_drawer_id(&wing, &room, &name, i),
            };
            let metadata = meta.as_object().cloned().unwrap_or_default();
            rows.push(NewDrawer { id, document: piece.text, metadata });
        }
        // Drawers an agent filed by hand can name the same source file. Mined rows are the ones
        // with a miner's mark, `normalize_version` being the one Python MemPalace leaves.
        let old = json!({"wing": wing, "source_file": name, "$or": [
            {"ingest_mode": mode}, {"normalize_version": {"$exists": true}}]});
        palace.file(rows, Replace::Matching(old)).await?;
    }
    let hallways = match o.dry_run || report.files == 0 {
        true => None,
        false => Some(graph::rebuild_hallways(store, &wing).await?),
    };
    let more = report.skipped.len().saturating_sub(20);
    report.skipped.truncate(20);
    Ok(json!({
        "success": true, "wing": wing, "mode": mode, "dry_run": o.dry_run,
        "files_filed": report.files, "files_unchanged": report.unchanged,
        "drawers_filed": report.drawers, "rooms": report.rooms, "hallways": hallways,
        "skipped": report.skipped, "more_skipped": more,
    }))
}

/// Finds drawers mined from project files that are gone or now ignored. Deletes them on request.
/// Transcripts are left alone: chat tools delete old ones, and the palace is meant to outlive them.
pub async fn sync(
    palace: &Palace,
    project: Option<&str>,
    wing: Option<&str>,
    apply: bool,
) -> Result<Value> {
    ensure!(!apply || project.is_some(), "applying a sync needs project_dir");
    let root = match project {
        // A missing folder is more likely an unmounted disk than a deleted project.
        Some(p) => Some(Path::new(p).canonicalize().with_context(|| format!("cannot open {p}"))?),
        None => None,
    };
    let mut filter = Map::new();
    filter.insert("source_file".into(), json!({"$gt": ""}));
    filter.insert("ingest_mode".into(), json!({"$nin": ["convos", "registry"]}));
    if let Some(wing) = wing {
        filter.insert("wing".into(), wing_slug(wing).into());
    }
    let filter = Value::Object(filter);
    let sources = palace.store.group(&["source_file"], Some(filter.clone())).await?;
    let kept: Option<BTreeSet<PathBuf>> = match root.clone() {
        Some(r) => Some(
            tokio::task::spawn_blocking(move || files(&r, false, false).into_iter().collect())
                .await?,
        ),
        None => None,
    };
    let (mut missing, mut ignored, mut count) = (vec![], vec![], 0);
    for (key, n) in sources {
        let name = key.into_iter().next().unwrap_or_default();
        let path = PathBuf::from(&name);
        if !path.is_absolute() || root.as_ref().is_some_and(|r| !path.starts_with(r)) {
            continue;
        }
        if !path.exists() {
            missing.push(name);
        } else if kept.as_ref().is_some_and(|k| !k.contains(&path)) {
            ignored.push(name);
        } else {
            continue;
        }
        count += n;
    }
    let mut deleted = 0;
    if apply {
        let doomed: Vec<&String> = missing.iter().chain(&ignored).collect();
        let query = Query::filter(json!({"$and": [filter, {"source_file": {"$in": doomed}}]}));
        let rows = palace.store.list(&query, None, 0, false).await?;
        let ids: Vec<String> = rows.into_iter().map(|d| d.id).collect();
        deleted = palace.store.delete(&ids).await?;
    }
    Ok(json!({
        "success": true, "applied": apply, "missing": missing, "ignored": ignored,
        "matching_drawers": count, "deleted": deleted,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_overlap_and_keep_line_numbers() {
        let text = (1..=200).map(|i| format!("line number {i}\n")).collect::<String>();
        let chunks = chunk_text(&text, 400, 50);
        assert!(chunks.len() > 5);
        for c in &chunks {
            assert!(c.text.chars().count() <= 400);
        }
        assert_eq!(chunks[0].lines.unwrap().0, 1);
        assert_eq!(chunks.last().unwrap().lines.unwrap().1, 200);
        for i in 1..=200 {
            assert!(chunks.iter().any(|c| c.text.contains(&format!("line number {i}"))));
        }
    }

    #[test]
    fn large_overlap_still_ends() {
        assert!(!chunk_text(&"a\n".repeat(3000), 100, 5000).is_empty());
    }

    #[test]
    fn splitting_loses_nothing() {
        let text = "word ".repeat(500) + &"x".repeat(900);
        assert_eq!(split_words(&text, 300).concat(), text);
        assert!(split_words(&text, 300).iter().all(|p| p.chars().count() <= 300));
    }

    #[test]
    fn claude_code_transcripts_are_read() {
        let raw = r#"{"type":"user","message":{"role":"user","content":"why\npgvector?"}}
{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"it is SQL"},{"type":"tool_use","name":"x"}]}}
{"type":"summary","summary":"ignored"}
not json
{"type":"user","message":{"role":"user","content":"ok"}}"#;
        let t = transcript(Path::new("a.jsonl"), raw).unwrap();
        assert_eq!(t, "> why\n> pgvector?\n\nit is SQL\n\n> ok\n\n");
        assert_eq!(chunk_turns(&t, 800).len(), 2);
    }

    #[test]
    fn rooms_come_from_folders() {
        let none = ProjectConfig::default();
        assert_eq!(room_for(Path::new("src/api/a.rs"), "", &none), "src");
        assert_eq!(room_for(Path::new("a.rs"), "", &none), "general");
        let config: ProjectConfig =
            serde_yaml_ng::from_str("rooms: [{name: database, keywords: [sql]}]").unwrap();
        assert_eq!(room_for(Path::new("sql/a.rs"), "", &config), "database");
        assert_eq!(room_for(Path::new("x/a.rs"), "some sql", &config), "database");
        assert_eq!(room_for(Path::new("x/a.rs"), "", &config), "general");
    }
}
