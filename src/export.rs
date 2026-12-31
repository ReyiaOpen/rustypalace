//! Writes a palace as Markdown, a folder for each wing and a file for each room, as MemPalace's
//! own `export` does. It is for reading. A backup is what a palace can be brought back from.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use chrono::Local;
use serde_json::{Value, json};

use crate::backup::private;
use crate::local::{blocking, disk};
use crate::store::{Drawer, Query, Store};

const INDEX: &str = "index.md";
/// How the list of an export begins, by which an earlier one is known.
const TITLE: &str = "# Palace Export";
const PART: i64 = 1_000;

/// A name that every system takes for a file.
fn safe(name: &str) -> String {
    let clean = |c: char| if c.is_control() || r#"/\:*?"<>|"#.contains(c) { '_' } else { c };
    let name: String = name.chars().map(clean).collect();
    let name = name.trim_matches([' ', '.']);
    // Most file systems allow 255 bytes, and an end has to fit too.
    let mut end = name.len().min(180);
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    match &name[..end] {
        "" => "unknown".into(),
        name => name.into(),
    }
}

/// Finds a name that is not taken yet, also where capital letters make no difference.
fn claim(name: &str, end: &str, used: &mut HashSet<String>) -> String {
    let name = safe(name);
    let mut number = 1;
    loop {
        let one =
            if number == 1 { format!("{name}{end}") } else { format!("{name}-{number}{end}") };
        if used.insert(one.to_lowercase()) {
            return one;
        }
        number += 1;
    }
}

/// Opens a file for writing at its end. A link in its place is not followed.
fn open(path: &Path, new: bool) -> Result<File> {
    let mut options = OpenOptions::new();
    match new {
        true => options.write(true).create_new(true),
        false => options.append(true),
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    options.open(path).with_context(|| format!("cannot write {}", path.display()))
}

/// Makes room for an export: in a new folder, an empty one, or one with an earlier export, which
/// is removed.
fn clear(folder: &Path) -> Result<()> {
    let kind = folder.symlink_metadata();
    ensure!(!kind.is_ok_and(|m| m.is_symlink()), "{} is a link", folder.display());
    private(folder)?;
    let entries: Vec<_> = std::fs::read_dir(folder)?.collect::<std::io::Result<_>>()?;
    if entries.is_empty() {
        return Ok(());
    }
    let list = std::fs::read_to_string(folder.join(INDEX)).unwrap_or_default();
    ensure!(
        list.starts_with(TITLE),
        "{} is not empty, and holds no earlier export. Name a new folder",
        folder.display()
    );
    // Only what an export makes: files for reading, one folder deep.
    let is_page = |path: &Path| path.extension().is_some_and(|e| e == "md");
    for entry in entries {
        let (kind, path) = (entry.file_type()?, entry.path());
        if kind.is_file() && path.file_name().is_some_and(|n| n == INDEX) {
            continue; // The last to go, because it says what this folder is.
        }
        if !kind.is_dir() {
            continue;
        }
        for page in std::fs::read_dir(&path)? {
            let page = page?;
            if page.file_type()?.is_file() && is_page(&page.path()) {
                std::fs::remove_file(page.path())?;
            }
        }
        // It stays when the user put something else there.
        let _ = std::fs::remove_dir(&path);
    }
    Ok(std::fs::remove_file(folder.join(INDEX))?)
}

/// One cell of a table.
fn cell(text: &str) -> String {
    match text.is_empty() {
        true => "unknown".into(),
        false => text.replace('|', "\\|").replace(['\n', '\r'], " "),
    }
}

fn entry(d: &Drawer) -> String {
    format!(
        "## {}\n\n> {}\n\n| Field | Value |\n|-------|-------|\n| Source | {} |\n| Filed | {} |\n\
         | Added by | {} |\n\n---\n\n",
        d.id,
        d.document.replace('\n', "\n> "),
        cell(d.meta("source_file")),
        cell(d.meta("filed_at")),
        cell(d.meta("added_by")),
    )
}

/// Marks what has a meaning in a link.
fn encoded(name: &str) -> String {
    let plain = |b: &u8| b.is_ascii_alphanumeric() || b"-_.~".contains(b);
    let one = |b: u8| if plain(&b) { char::from(b).to_string() } else { format!("%{b:02X}") };
    name.bytes().map(one).collect()
}

pub async fn export(store: &Store, folder: &Path) -> Result<Value> {
    let folder = std::path::absolute(folder)?;
    let palace = PathBuf::from(store.settings.palace_path());
    ensure!(!folder.starts_with(&palace), "an export cannot be kept inside the palace");
    ensure!(store.exists().await?, "this palace is empty, so there is nothing to export");
    clear(&folder)?;

    let mut wings: HashMap<String, (PathBuf, HashSet<String>)> = HashMap::new();
    let mut taken = HashSet::from([INDEX.to_owned()]);
    let mut pages: HashMap<(String, String), PathBuf> = HashMap::new();
    let mut counts: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    let mut query = Query::default();
    loop {
        let drawers = store.list(&query, Some(PART), 0, false).await?;
        let Some(last) = drawers.last() else { break };
        query.after = Some(last.id.clone());
        blocking(|| -> Result<()> {
            disk::check(&folder, 0, store.settings.min_free_bytes(), "this export")?;
            let mut texts: BTreeMap<(String, String), String> = BTreeMap::new();
            for d in &drawers {
                let named = |key: &str, other: &str| match d.meta(key) {
                    "" => other.to_owned(),
                    name => name.to_owned(),
                };
                let place = (named("wing", "unknown"), named("room", "general"));
                *texts.entry(place).or_default() += &entry(d);
                let rooms = counts.entry(named("wing", "unknown")).or_default();
                *rooms.entry(named("room", "general")).or_default() += 1;
            }
            for ((wing, room), text) in texts {
                let (home, used) = match wings.get_mut(&wing) {
                    Some(known) => known,
                    None => {
                        let home = folder.join(claim(&wing, "", &mut taken));
                        private(&home)?;
                        wings.entry(wing.clone()).or_insert((home, HashSet::new()))
                    }
                };
                let key = (wing, room);
                if let Some(page) = pages.get(&key) {
                    open(page, false)?.write_all(text.as_bytes())?;
                    continue;
                }
                let page = home.join(claim(&key.1, ".md", used));
                let title = format!("# {} / {}\n\n", key.0, key.1);
                open(&page, true)?.write_all((title + &text).as_bytes())?;
                pages.insert(key, page);
            }
            Ok(())
        })?;
    }

    let mut list = format!(
        "{TITLE} — {}\n\n| Wing | Rooms | Drawers |\n|------|-------|---------|\n",
        Local::now().format("%Y-%m-%d")
    );
    for (wing, rooms) in &counts {
        let home = wings[wing].0.file_name().unwrap_or_default().to_string_lossy();
        list += &format!(
            "| [{}]({}/) | {} | {} |\n",
            cell(wing),
            encoded(&home),
            rooms.len(),
            rooms.values().sum::<u64>()
        );
    }
    open(&folder.join(INDEX), true)?.write_all(list.as_bytes())?;
    Ok(json!({
        "success": true, "folder": folder, "wings": counts.len(), "rooms": pages.len(),
        "drawers": counts.values().flat_map(BTreeMap::values).sum::<u64>(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_fit_every_file_system() {
        let mut used = HashSet::new();
        let mut next = |name: &str| claim(name, ".md", &mut used);
        assert_eq!(next("notes: a/b"), "notes_ a_b.md");
        assert_eq!(next("Notes: A/B"), "Notes_ A_B-2.md");
        assert_eq!(next("../.."), "_.md");
        assert_eq!(next(" . "), "unknown.md");
        assert!(next(&"é".repeat(300)).len() < 200);
        assert_eq!(encoded("a b(é)"), "a%20b%28%C3%A9%29");
    }
}
