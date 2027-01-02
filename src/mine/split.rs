//! Splits text files that hold several Claude Code sessions into one file for each session.

use std::collections::{BTreeSet, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::{Context, Result, ensure};
use regex::{Regex, RegexBuilder};
use serde_json::{Value, json};

use super::source;
use crate::encoding;

pub struct Options {
    /// A folder whose `.txt` files are looked at, or one file.
    pub source: PathBuf,
    /// Where the parts go. Unset: beside the original.
    pub output: Option<PathBuf>,
    pub min_sessions: usize,
    pub dry_run: bool,
}

/// Names from `known_names.json`: a list, or `names` with a `username_map`.
#[derive(Default)]
struct People {
    names: Vec<(String, Regex)>,
    users: Value,
}

impl People {
    fn load(state: &Path) -> Self {
        let raw = std::fs::read_to_string(state.join("known_names.json")).unwrap_or_default();
        let data: Value = serde_json::from_str(&raw).unwrap_or_default();
        let names = if data.is_array() { &data } else { &data["names"] };
        let pattern = |name: &str| {
            let pattern = format!(r"\b{}\b", regex::escape(name));
            RegexBuilder::new(&pattern).case_insensitive(true).build().ok()
        };
        let names = names.as_array().into_iter().flatten().filter_map(Value::as_str);
        let names = names.filter_map(|n| Some((n.to_owned(), pattern(n)?))).collect();
        Self { names, users: data["username_map"].clone() }
    }

    fn of(&self, lines: &[String]) -> Vec<String> {
        static HOME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"/Users/(\w+)/").unwrap());
        let text = lines[..lines.len().min(100)].concat();
        let named = self.names.iter().filter(|(_, p)| p.is_match(&text)).map(|(n, _)| n.clone());
        let mut found: BTreeSet<String> = named.collect();
        let user = HOME.captures(&text).and_then(|c| self.users[&c[1]].as_str());
        found.extend(user.map(str::to_owned));
        found.into_iter().collect()
    }
}

/// Where sessions start. A header soon followed by `Ctrl+E` is an old session that was resumed.
fn starts(lines: &[String]) -> Vec<usize> {
    let new = |i: usize| {
        let near = &lines[i..lines.len().min(i + 6)];
        !near.iter().any(|l| l.contains("Ctrl+E") || l.contains("previous messages"))
    };
    (0..lines.len()).filter(|i| lines[*i].contains("Claude Code v") && new(*i)).collect()
}

fn timestamp(lines: &[String]) -> Option<String> {
    static STAMP: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"⏺\s+(\d{1,2}:\d{2}\s+[AP]M)\s+\w+,\s+(\w+)\s+(\d{1,2}),\s+(\d{4})").unwrap()
    });
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let c = lines.iter().take(50).find_map(|l| STAMP.captures(l))?;
    let month = MONTHS.iter().position(|m| *m == &c[2]).map_or(0, |i| i + 1);
    let time = c[1].replace([':', ' '], "");
    Some(format!("{}-{month:02}-{:0>2}_{time}", &c[4], &c[3]))
}

fn subject(lines: &[String]) -> String {
    static SHELL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(\./|cd |ls |python|bash|git |cat |source |export |claude|./activate)")
            .unwrap()
    });
    static OTHER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\w\s-]").unwrap());
    let prompts = lines.iter().filter_map(|l| l.strip_prefix("> ")).map(str::trim);
    let prompt = prompts.filter(|p| p.chars().count() > 5).find(|p| !SHELL.is_match(p));
    let Some(prompt) = prompt else { return "session".into() };
    let words = OTHER.replace_all(prompt, "");
    let words = words.split_whitespace().collect::<Vec<_>>().join("-");
    words.chars().take(60).collect()
}

fn part_name(path: &Path, lines: &[String], session: Option<usize>, people: &People) -> String {
    static ODD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\w.\-]").unwrap());
    static LINES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"_+").unwrap());
    let when = match session {
        None => "part00".into(),
        Some(i) => timestamp(lines).unwrap_or_else(|| format!("part{:02}", i + 1)),
    };
    let mut who = people.of(lines);
    who.truncate(3);
    let who = if who.is_empty() { "unknown".into() } else { who.join("-") };
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let word = |c: char| c.is_alphanumeric() || c == '_' || c == '-';
    let stem: String = stem.chars().map(|c| if word(c) { c } else { '_' }).take(40).collect();
    let name = format!("{stem}__{when}_{who}_{}.txt", subject(lines));
    LINES.replace_all(&ODD.replace_all(&name, "_"), "_").into_owned()
}

/// `a.txt`, `a-2.txt`, `a-3.txt` and so on.
fn suffixed(name: &str) -> impl Iterator<Item = String> + '_ {
    let (stem, ending) = name.rfind('.').map_or((name, ""), |i| name.split_at(i));
    let more = (2..).map(move |n| format!("{stem}-{n}{ending}"));
    std::iter::once(name.to_owned()).chain(more)
}

/// Writes a part under the first free name. A file that already holds the same bytes is reused.
fn write(
    folder: &Path,
    name: &str,
    data: &[u8],
    used: &mut HashSet<PathBuf>,
    dry_run: bool,
) -> Result<(PathBuf, bool)> {
    for name in suffixed(name) {
        let path = folder.join(name);
        if used.contains(&path) {
            continue;
        }
        if let Ok(meta) = std::fs::symlink_metadata(&path) {
            let same = meta.is_file() && meta.len() == data.len() as u64;
            if same && std::fs::read(&path)? == data {
                used.insert(path.clone());
                return Ok((path, false));
            }
            continue;
        }
        used.insert(path.clone());
        if !dry_run {
            // `create_new` never follows a link or writes over another file.
            let mut file = match std::fs::File::create_new(&path) {
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                file => file.with_context(|| format!("cannot write {}", path.display()))?,
            };
            if let Err(e) = file.write_all(data) {
                let _ = std::fs::remove_file(&path);
                return Err(e.into());
            }
        }
        return Ok((path, true));
    }
    unreachable!("there is always another number")
}

/// Renames the original, so that its bytes stay and it is not mined beside its parts.
fn retire(path: &Path) -> Result<PathBuf> {
    let name = path.with_extension("mega_backup");
    let name = name.file_name().unwrap_or_default().to_string_lossy();
    let free = suffixed(&name).map(|n| path.with_file_name(n));
    let backup = free.into_iter().find(|p| std::fs::symlink_metadata(p).is_err());
    let backup = backup.expect("there is always another number");
    std::fs::rename(path, &backup)?;
    Ok(backup)
}

pub fn split(o: &Options, state: &Path) -> Result<Value> {
    let people = People::load(state);
    let files: Vec<PathBuf> = if o.source.is_file() {
        vec![o.source.clone()]
    } else {
        ensure!(o.source.is_dir(), "{} is not a file or a folder", o.source.display());
        let mut files: Vec<PathBuf> =
            std::fs::read_dir(&o.source)?.flatten().map(|e| e.path()).collect();
        files.retain(|p| p.extension().is_some_and(|e| e == "txt"));
        files.sort();
        files
    };
    let (mut split, mut skipped, mut written) = (Vec::new(), Vec::new(), 0);
    for path in files {
        let raw = match source::read_bytes(&path, source::MAX_FILE) {
            Ok((raw, _)) => raw,
            Err(e) => {
                skipped.push(format!("{e:#}"));
                continue;
            }
        };
        let text = match encoding::decode(&raw, None) {
            Ok((text, _)) => text,
            Err(e) => {
                skipped.push(format!("{}: {e:#}", path.display()));
                continue;
            }
        };
        let lines: Vec<String> = text.split_inclusive('\n').map(str::to_owned).collect();
        // The parts are cut from the bytes, so nothing in them changes. Lines of UTF-16 and of
        // mainframes do not end with one known byte, so those parts are written in UTF-8.
        let plain = raw.contains(&b'\n') && !raw.contains(&0);
        let bytes = if plain { &raw } else { text.as_bytes() };
        let bytes: Vec<&[u8]> = bytes.split_inclusive(|b| *b == b'\n').collect();
        let starts = starts(&lines);
        if starts.len() < o.min_sessions.max(2) {
            continue;
        }
        let mut parts = Vec::new();
        if lines[..starts[0]].iter().any(|l| !l.trim().is_empty()) {
            parts.push((None, 0..starts[0]));
        }
        for (i, start) in starts.iter().enumerate() {
            parts.push((Some(i), *start..starts.get(i + 1).copied().unwrap_or(lines.len())));
        }
        let folder = o.output.clone().or_else(|| path.parent().map(Path::to_owned));
        let folder = folder.unwrap_or_default();
        if !o.dry_run {
            std::fs::create_dir_all(&folder)?;
        }
        let (mut used, mut names) = (HashSet::new(), Vec::new());
        for (session, range) in parts {
            let name = part_name(&path, &lines[range.clone()], session, &people);
            let (part, new) = write(&folder, &name, &bytes[range].concat(), &mut used, o.dry_run)?;
            written += usize::from(new);
            names.push(json!({"file": part, "new": new}));
        }
        let backup = if o.dry_run { None } else { Some(retire(&path)?) };
        split.push(json!({
            "file": path, "sessions": starts.len(), "parts": names, "original_kept_as": backup,
        }));
    }
    Ok(json!({
        "success": true, "dry_run": o.dry_run, "files_split": split.len(),
        "files_written": written, "split": split, "skipped": skipped,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sessions_are_split_once() {
        let folder = std::env::temp_dir().join(format!("rustypalace-split-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("known_names.json"), r#"["Ana"]"#).unwrap();
        let text = "intro\nClaude Code v2\n⏺ 9:05 AM Monday, March 2, 2026\n> git status\n> Why is Ana's index slow?\na\nb\nClaude Code v2\nCtrl+E to show 5 previous messages\nClaude Code v2\nend \u{e9}";
        std::fs::write(folder.join("big.txt"), text).unwrap();
        let options =
            |dry_run| Options { source: folder.clone(), output: None, min_sessions: 2, dry_run };
        assert_eq!(split(&options(true), &folder).unwrap()["files_written"], 3);
        let out = split(&options(false), &folder).unwrap();
        let names: Vec<_> = out["split"][0]["parts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| PathBuf::from(p["file"].as_str().unwrap()))
            .collect();
        let name = names[1].file_name().unwrap().to_str().unwrap();
        assert_eq!(name, "big_2026-03-02_905AM_Ana_Why-is-Anas-index-slow.txt");
        let joined: String = names.iter().map(|p| std::fs::read_to_string(p).unwrap()).collect();
        assert_eq!(joined, text);
        assert!(folder.join("big.mega_backup").exists());
        assert_eq!(split(&options(false), &folder).unwrap()["files_split"], 0);
        // Parts of UTF-16 are written in UTF-8.
        let wide: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
        std::fs::write(folder.join("wide.txt"), wide).unwrap();
        let out = split(&options(false), &folder).unwrap();
        let parts = out["split"][0]["parts"].as_array().unwrap();
        let parts = parts.iter().map(|p| std::fs::read_to_string(p["file"].as_str().unwrap()));
        assert_eq!(parts.map(Result::unwrap).collect::<String>(), text);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
