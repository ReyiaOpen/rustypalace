//! Proposes rooms for a project from its folders and file names, and keeps them in its settings
//! file.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde_yaml_ng::{Mapping, Value as Yaml};

use super::scan::walk;
use crate::mine::project::{OWN_FILES, SKIP_DIRS, config_file};

/// Rooms, and the names of folders and files that belong in them.
const ROOMS: &[(&str, &[&str])] = &[
    ("frontend", &["frontend", "front_end", "client", "ui", "views", "components", "pages"]),
    (
        "backend",
        &[
            "backend",
            "back_end",
            "server",
            "api",
            "routes",
            "services",
            "controllers",
            "models",
            "database",
            "db",
        ],
    ),
    ("documentation", &["docs", "doc", "documentation", "wiki", "readme", "notes"]),
    ("design", &["design", "designs", "mockups", "wireframes", "assets", "storyboard"]),
    (
        "costs",
        &["costs", "cost", "budget", "finance", "financial", "pricing", "invoices", "accounting"],
    ),
    ("meetings", &["meetings", "meeting", "calls", "meeting_notes", "standup", "minutes"]),
    ("team", &["team", "staff", "hr", "hiring", "employees", "people"]),
    ("research", &["research", "references", "reading", "papers"]),
    ("planning", &["planning", "roadmap", "strategy", "specs", "requirements"]),
    ("testing", &["tests", "test", "testing", "qa"]),
    ("scripts", &["scripts", "tools", "utils"]),
    ("configuration", &["config", "configs", "settings", "infrastructure", "infra", "deploy"]),
];

#[derive(Clone, Debug, PartialEq)]
pub struct Room {
    pub name: String,
    pub description: String,
    pub keywords: Vec<String>,
}

fn general(description: &str) -> Room {
    Room { name: "general".into(), description: description.into(), keywords: Vec::new() }
}

/// Rooms for the folders at the top, and for well-known folders one level below them.
fn from_folders(root: &Path) -> Vec<Room> {
    let mut found: Vec<Room> = Vec::new();
    let mut add = |name: String, folder: &str| {
        if !found.iter().any(|r| r.name == name) {
            let keywords = vec![name.clone(), folder.to_lowercase()];
            found.push(Room { name, description: format!("Files from {folder}/"), keywords });
        }
    };
    let known = |folder: &str| {
        let folder = folder.to_lowercase().replace('-', "_");
        ROOMS.iter().find(|(_, names)| names.contains(&folder.as_str())).map(|(room, _)| *room)
    };
    let name = |path: &Path| path.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let folders = walk(root, 2, &mut |_, name| !SKIP_DIRS.contains(&name));
    let at = |level: usize| {
        let depth = root.components().count() + level;
        folders.iter().filter(move |f| f.path.components().count() == depth)
    };
    for folder in at(1).map(|f| name(&f.path)) {
        if let Some(room) = known(&folder) {
            add(room.to_owned(), &folder);
        } else if folder.chars().count() > 2 && folder.starts_with(char::is_alphabetic) {
            add(folder.to_lowercase().replace(['-', ' '], "_"), &folder);
        }
    }
    for folder in at(2).map(|f| name(&f.path)) {
        if let Some(room) = known(&folder) {
            add(room.to_owned(), &folder);
        }
    }
    if !found.iter().any(|r| r.name == "general") {
        found.push(general("Files that fit no other room"));
    }
    found
}

/// Rooms whose words occur in at least two file names.
fn from_files(root: &Path) -> Vec<Room> {
    let folders = walk(root, usize::MAX, &mut |_, name| !SKIP_DIRS.contains(&name));
    let files: Vec<String> = folders
        .iter()
        .flat_map(|f| &f.files)
        .map(|f| f.to_lowercase().replace(['-', ' '], "_"))
        .collect();
    let count = |words: &[&str]| -> usize {
        words.iter().map(|w| files.iter().filter(|f| f.contains(w)).count()).sum()
    };
    let mut counts: Vec<(&str, usize)> =
        ROOMS.iter().map(|(room, words)| (*room, count(words))).collect();
    counts.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    let rooms = counts.into_iter().filter(|(_, n)| *n >= 2).take(6).map(|(room, _)| Room {
        name: room.into(),
        description: format!("Files related to {room}"),
        keywords: vec![room.into()],
    });
    let rooms: Vec<Room> = rooms.collect();
    if rooms.is_empty() { vec![general("All project files")] } else { rooms }
}

pub fn propose(root: &Path) -> Vec<Room> {
    let rooms = from_folders(root);
    if rooms.len() > 1 { rooms } else { from_files(root) }
}

/// Whether a file can be written without going through a link to somewhere else.
pub fn is_plain(path: &Path) -> bool {
    std::fs::symlink_metadata(path).map_or(true, |m| m.is_file())
}

fn backup(path: &Path, raw: &[u8]) -> Result<PathBuf> {
    use std::io::Write;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    for n in 0..100 {
        let suffix = if n == 0 { String::new() } else { format!(".{n}") };
        let copy = path.with_file_name(format!("{name}.bak{suffix}"));
        match std::fs::File::create_new(&copy) {
            Ok(mut file) => {
                file.write_all(raw)?;
                return Ok(copy);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
        }
    }
    anyhow::bail!("there are 100 backups already")
}

/// Writes the wing and rooms to the project's `mempalace.yaml`, and keeps its other settings.
pub fn save(root: &Path, wing: &str, rooms: &[Room]) -> Result<PathBuf> {
    let old = config_file(root);
    let path = old.clone().unwrap_or_else(|| root.join(OWN_FILES[0]));
    ensure!(is_plain(&path), "{} is not a regular file, so it was left alone", path.display());
    let text = |s: &str| Yaml::String(s.to_owned());
    let mut config = Mapping::new();
    config.insert(text("wing"), text(wing));
    let rooms = rooms.iter().map(|r| {
        let mut room = Mapping::new();
        room.insert(text("name"), text(&r.name));
        room.insert(text("description"), text(&r.description));
        room.insert(text("keywords"), r.keywords.iter().map(|k| text(k)).collect());
        Yaml::Mapping(room)
    });
    config.insert(text("rooms"), rooms.collect());
    if let Some(old) = old {
        let raw = std::fs::read(&old).with_context(|| format!("cannot read {}", old.display()))?;
        let body = raw.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&raw);
        match serde_yaml_ng::from_slice(body) {
            Ok(Yaml::Mapping(settings)) if !settings.is_empty() => {
                for (key, value) in settings {
                    if !config.contains_key(&key) {
                        config.insert(key, value);
                    }
                }
            }
            _ if body.trim_ascii().is_empty() => {}
            _ => {
                let copy = backup(&old, &raw)
                    .with_context(|| format!("{} is broken and has no backup", old.display()))?;
                eprintln!(
                    "{} was not valid. It was kept as {}, and its settings start afresh.",
                    old.display(),
                    copy.display()
                );
            }
        }
    }
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&temporary, serde_yaml_ng::to_string(&config)?)?;
    std::fs::rename(&temporary, &path)?;
    Ok(path)
}

/// Keeps MemPalace's own files out of the project's repository.
pub fn ignore(root: &Path) -> Result<bool> {
    let path = root.join(".gitignore");
    if !root.join(".git").exists() || !is_plain(&path) {
        return Ok(false);
    }
    let raw = std::fs::read(&path).unwrap_or_default();
    let old = String::from_utf8_lossy(&raw);
    let config =
        config_file(root).and_then(|p| Some(p.file_name()?.to_string_lossy().into_owned()));
    let wanted = [config.unwrap_or_else(|| OWN_FILES[0].into()), "entities.json".into()];
    let missing: Vec<_> = wanted.iter().filter(|w| !old.lines().any(|l| l.trim() == **w)).collect();
    if missing.is_empty() {
        return Ok(false);
    }
    let gap = if old.is_empty() || old.ends_with('\n') { "" } else { "\n" };
    let lines: String = missing.iter().map(|m| format!("{m}\n")).collect();
    let mut file = std::fs::OpenOptions::new().append(true).create(true).open(&path)?;
    let block = format!("{gap}\n# MemPalace per-project files\n{lines}");
    std::io::Write::write_all(&mut file, block.as_bytes())?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mine::project::Config;

    fn names(rooms: &[Room]) -> Vec<&str> {
        rooms.iter().map(|r| r.name.as_str()).collect()
    }

    #[test]
    fn rooms_come_from_folders_or_files() {
        let dir = tempfile::tempdir().unwrap();
        for file in ["invoice-costs.md", "budget.md", "x.md"] {
            std::fs::write(dir.path().join(file), "x").unwrap();
        }
        assert_eq!(names(&propose(dir.path())), ["costs"]);
        for folder in ["Front-End/docs", "node_modules", "Big Idea/zzz", ".git", "ab"] {
            std::fs::create_dir_all(dir.path().join(folder)).unwrap();
        }
        let rooms = propose(dir.path());
        assert_eq!(names(&rooms), ["big_idea", "frontend", "documentation", "general"]);
        assert_eq!(rooms[1].keywords, ["frontend", "front-end"]);
    }

    #[test]
    fn settings_survive_and_broken_ones_are_kept() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("mempalace.yaml");
        std::fs::write(&config, "exclude_patterns: ['*.log']\nwing: old\n").unwrap();
        save(dir.path(), "shop", &[general("All")]).unwrap();
        let read = Config::load(dir.path()).unwrap();
        assert_eq!((read.wing.as_str(), read.exclude), ("shop", vec!["*.log".to_owned()]));
        std::fs::write(&config, "wing: [half").unwrap();
        save(dir.path(), "shop", &[general("All")]).unwrap();
        let kept = std::fs::read_to_string(dir.path().join("mempalace.yaml.bak")).unwrap();
        assert_eq!(kept, "wing: [half");
        assert_eq!(Config::load(dir.path()).unwrap().wing, "shop");
    }

    #[test]
    fn own_files_stay_out_of_git() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!ignore(dir.path()).unwrap());
        std::fs::create_dir(dir.path().join(".git")).unwrap();
        std::fs::write(dir.path().join(".gitignore"), "target").unwrap();
        assert!(ignore(dir.path()).unwrap());
        assert!(!ignore(dir.path()).unwrap());
        let text = std::fs::read_to_string(dir.path().join(".gitignore")).unwrap();
        assert!(text.starts_with("target\n") && text.ends_with("mempalace.yaml\nentities.json\n"));
    }
}
