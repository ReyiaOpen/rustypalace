//! Finds a project's text files, and turns each into drawers and closets.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;

use anyhow::{Context, Result};
use ignore::Match;
use ignore::gitignore::{Gitignore, GitignoreBuilder};
use regex::Regex;
use serde_json::{Map, Value};
use serde_yaml_ng::Value as Yaml;

use super::code;
use super::lang::{Lexicon, Phrase};
use crate::text::{canonical_wing, sanitize_name, sha256_hex, wing_slug};

/// Folders that hold generated files, caches or copies.
pub const SKIP_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    ".next",
    "coverage",
    ".mempalace",
    ".ruff_cache",
    ".mypy_cache",
    ".pytest_cache",
    ".cache",
    ".tox",
    ".nox",
    ".idea",
    ".vscode",
    ".ipynb_checkpoints",
    ".eggs",
    "htmlcov",
    "target",
    ".worktrees",
];
/// MemPalace's own files in a project.
pub const OWN_FILES: &[&str] =
    &["mempalace.yaml", "mempalace.yml", "mempal.yaml", "mempal.yml", "entities.json"];
const SKIP_FILES: &[&str] = &[".gitignore", "package-lock.json", "pnpm-lock.yaml", "yarn.lock"];
const EXTENSIONS: &[&str] = &[
    "txt", "md", "py", "js", "ts", "jsx", "tsx", "json", "jsonl", "yaml", "yml", "html", "css",
    "java", "go", "rs", "swift", "kt", "kts", "rb", "sh", "csv", "sql", "toml", "tex", "bib", "c",
    "h", "cpp", "hpp", "cc", "cxx", "inl", "cs", "csproj", "sln", "razor", "cshtml", "al", "ps1",
    // PHP and its templates.
    "php", "php3", "php4", "php5", "php7", "php8", "phtml", "phps", "phpt", "inc", "aw", "fcgi",
    "ctp", "module", "install", "profile", "theme", "engine", "twig", "blade", "tpl", "latte",
    "volt",
];
const HALLS: &[(&str, &[&str])] = &[
    (
        "emotions",
        &["scared", "afraid", "worried", "happy", "sad", "love", "hate", "feel", "cry", "tears"],
    ),
    (
        "consciousness",
        &["consciousness", "conscious", "aware", "real", "genuine", "soul", "exist", "alive"],
    ),
    ("memory", &["memory", "remember", "forget", "recall", "archive", "palace", "store"]),
    (
        "technical",
        &["code", "python", "script", "bug", "error", "function", "api", "database", "server"],
    ),
    ("identity", &["identity", "name", "who am i", "persona", "self"]),
    ("family", &["family", "kids", "children", "daughter", "son", "parent", "mother", "father"]),
    ("creative", &["game", "gameplay", "player", "app", "design", "art", "music", "story"]),
];

// ---------------------------------------------------------------- project file

#[derive(Clone, Default)]
pub struct Room {
    pub name: String,
    /// The spelling files are matched against, when the name had to be cleaned.
    spelling: Option<String>,
    pub keywords: Vec<String>,
}

impl Room {
    fn matches(&self) -> &str {
        self.spelling.as_deref().unwrap_or(&self.name)
    }
}

/// A project's `mempalace.yaml`. It can arrive with a cloned repository, so names are checked.
#[derive(Default)]
pub struct Config {
    pub wing: String,
    pub rooms: Vec<Room>,
    pub exclude: Vec<String>,
}

fn scalar(value: &Yaml) -> Option<String> {
    match value {
        Yaml::String(s) => Some(s.clone()),
        Yaml::Number(n) => Some(n.to_string()),
        Yaml::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn strings(value: &Yaml) -> Vec<String> {
    match value {
        Yaml::Sequence(items) => items.iter().filter_map(scalar).collect(),
        other => scalar(other).into_iter().collect(),
    }
}

pub fn config_file(root: &Path) -> Option<PathBuf> {
    OWN_FILES[..4].iter().map(|n| root.join(n)).find(|p| p.is_file())
}

impl Config {
    pub fn load(root: &Path) -> Result<Self> {
        let folder = wing_slug(&root.file_name().unwrap_or_default().to_string_lossy());
        let folder = if folder.is_empty() { "project".to_owned() } else { folder };
        let Some(path) = config_file(root) else {
            return Ok(Self { wing: folder, ..Self::default() });
        };
        let raw = std::fs::read_to_string(&path)?;
        let data: Yaml = serde_yaml_ng::from_str(&raw)
            .with_context(|| format!("{} is not valid", path.display()))?;
        let get = |v: &Yaml, k: &str| v.get(k).cloned().unwrap_or(Yaml::Null);
        let named = scalar(&get(&data, "wing")).unwrap_or_default();
        let wing = canonical_wing(&named).ok().or_else(|| Some(wing_slug(&named)));
        let mut rooms = Vec::new();
        for room in get(&data, "rooms").as_sequence().into_iter().flatten() {
            let Some(raw) = scalar(&get(room, "name")).or_else(|| scalar(room)) else { continue };
            let clean = sanitize_name(&raw, "room").ok();
            let slug = || Some(wing_slug(&raw)).filter(|s| !s.is_empty());
            let Some(name) = clean.clone().or_else(slug) else {
                tracing::warn!("a room in {} has no usable name", path.display());
                continue;
            };
            let spelling = clean.is_none().then_some(raw);
            rooms.push(Room { name, spelling, keywords: strings(&get(room, "keywords")) });
        }
        Ok(Self {
            wing: wing.filter(|w| !w.is_empty()).unwrap_or(folder),
            rooms,
            exclude: strings(&get(&data, "exclude_patterns")),
        })
    }

    /// The room for a file: by a folder's name, the file's name, or words in its text.
    pub fn room(&self, relative: &Path, content: &str) -> String {
        let tokens = |s: &str| -> HashSet<String> {
            s.split(['-', '_', '.', '/']).filter(|t| !t.is_empty()).map(str::to_owned).collect()
        };
        let same = |a: &str, b: &str| {
            let (a, b) = (a.to_lowercase(), b.to_lowercase());
            a == b || tokens(&a).contains(&b) || tokens(&b).contains(&a)
        };
        for folder in relative.parent().into_iter().flat_map(Path::iter) {
            let folder = folder.to_string_lossy();
            let hit = self.rooms.iter().find(|r| {
                same(&folder, r.matches()) || r.keywords.iter().any(|k| same(&folder, k))
            });
            if let Some(room) = hit {
                return room.name.clone();
            }
        }
        let stem = relative.file_stem().unwrap_or_default().to_string_lossy();
        if let Some(room) = self.rooms.iter().find(|r| same(&stem, r.matches())) {
            return room.name.clone();
        }
        let head: String = content.chars().take(2000).collect::<String>().to_lowercase();
        let mut scores: Vec<(&str, usize)> = Vec::new();
        for room in &self.rooms {
            let words = room.keywords.iter().map(String::as_str).chain([room.matches()]);
            let words = words.filter(|w| !w.is_empty());
            let score = words.map(|w| head.matches(&w.to_lowercase()).count()).sum();
            match scores.iter_mut().find(|(name, _)| *name == room.name) {
                Some(slot) => slot.1 += score,
                None => scores.push((&room.name, score)),
            }
        }
        let best = scores.into_iter().rev().max_by_key(|(_, n)| *n).filter(|(_, n)| *n > 0);
        best.map_or("general", |(name, _)| name).to_owned()
    }
}

// ---------------------------------------------------------------- files

/// What to leave out of a walk through a project.
#[derive(Clone, Default)]
pub struct Scan {
    pub no_gitignore: bool,
    /// Paths inside the project to include even when they are ignored.
    pub include: Vec<String>,
    pub exclude: Vec<String>,
}

struct Walk<'a> {
    root: &'a Path,
    include: Vec<PathBuf>,
    exclude: Gitignore,
    ignore: bool,
    accept: &'a dyn Fn(&Path) -> bool,
    files: Vec<PathBuf>,
    skipped: &'a mut Vec<String>,
}

/// Finds the files to mine, in a stable order.
pub fn scan(root: &Path, options: &Scan, skipped: &mut Vec<String>) -> Vec<PathBuf> {
    let accept = |path: &Path| {
        let extension = path.extension().unwrap_or_default().to_string_lossy().to_lowercase();
        EXTENSIONS.contains(&extension.as_str()) || code::is_code(path)
    };
    walk(root, options, &accept, skipped)
}

pub fn walk(
    root: &Path,
    options: &Scan,
    accept: &dyn Fn(&Path) -> bool,
    skipped: &mut Vec<String>,
) -> Vec<PathBuf> {
    let clean =
        |p: &String| Some(p.trim().trim_matches('/')).filter(|p| !p.is_empty()).map(PathBuf::from);
    let mut exclude = GitignoreBuilder::new(root);
    for pattern in &options.exclude {
        let _ = exclude.add_line(None, pattern.trim());
    }
    let mut walk = Walk {
        root,
        include: options.include.iter().filter_map(clean).collect(),
        exclude: exclude.build().unwrap_or_else(|_| Gitignore::empty()),
        ignore: !options.no_gitignore,
        accept,
        files: Vec::new(),
        skipped,
    };
    let mut rules = Vec::new();
    if walk.ignore
        && let Some(path) = repository_exclude(root)
    {
        let mut builder = GitignoreBuilder::new(root);
        for line in std::fs::read_to_string(path).unwrap_or_default().lines() {
            let _ = builder.add_line(None, line);
        }
        rules.extend(builder.build().ok());
    }
    walk.folder(root, &mut rules);
    walk.files
}

/// Git's own exclude file. In a linked worktree, `.git` is a file that points to it.
fn repository_exclude(root: &Path) -> Option<PathBuf> {
    let mut git = root.join(".git");
    if git.is_file() {
        let marker = std::fs::read_to_string(&git).ok()?;
        git = root.join(marker.trim().strip_prefix("gitdir:")?.trim());
    }
    if let Ok(common) = std::fs::read_to_string(git.join("commondir")) {
        git = git.join(common.trim());
    }
    Some(git.join("info").join("exclude")).filter(|p| p.is_file())
}

impl Walk<'_> {
    fn folder(&mut self, folder: &Path, rules: &mut Vec<Gitignore>) {
        let Ok(entries) = std::fs::read_dir(folder) else {
            self.skipped.push(format!("{}: cannot be listed", folder.display()));
            return;
        };
        let depth = rules.len();
        let own = folder.join(".gitignore");
        if self.ignore && own.is_file() {
            rules.push(Gitignore::new(&own).0);
        }
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(std::fs::DirEntry::file_name);
        let (mut files, mut folders) = (Vec::new(), Vec::new());
        for entry in entries {
            match entry.file_type() {
                Ok(t) if t.is_dir() => folders.push(entry.path()),
                Ok(t) => files.push((entry.path(), t)),
                Err(_) => {}
            }
        }
        for (path, kind) in files {
            let relative = path.strip_prefix(self.root).unwrap_or(&path);
            let forced = self.forced(relative);
            let exact = self.include.iter().any(|i| i == relative);
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let own = OWN_FILES.contains(&name.as_ref()) || SKIP_FILES.contains(&name.as_ref());
            if !forced && (own || self.ignored(&path, false, rules))
                || !(exact || (self.accept)(&path))
            {
                continue;
            }
            if kind.is_file() {
                self.files.push(path);
            } else if kind.is_symlink() {
                self.skipped.push(format!("{}: symbolic link", relative.display()));
            }
        }
        for path in folders {
            let relative = path.strip_prefix(self.root).unwrap_or(&path);
            if self.forced(relative) || !(generated(&path) || self.ignored(&path, true, rules)) {
                self.folder(&path, rules);
            }
        }
        rules.truncate(depth);
    }

    /// Whether the path, a folder above it or a path below it was asked for by name.
    fn forced(&self, relative: &Path) -> bool {
        self.include.iter().any(|i| relative.starts_with(i) || i.starts_with(relative))
    }

    fn ignored(&self, path: &Path, folder: bool, rules: &[Gitignore]) -> bool {
        let mut ignored = false;
        for rule in rules {
            match rule.matched(path, folder) {
                Match::Ignore(_) => ignored = true,
                Match::Whitelist(_) => ignored = false,
                Match::None => {}
            }
        }
        ignored || self.exclude.matched(path, folder).is_ignore()
    }
}

/// Whether a folder holds generated files, a copy of the project or a Python environment.
fn generated(path: &Path) -> bool {
    /// The parts of a Python environment, which can share a folder with the user's own files.
    const INTERNAL: &[&str] = &[
        "bin",
        "Scripts",
        "lib",
        "Lib",
        "lib64",
        "include",
        "Include",
        "tcl",
        "lib-python",
        "lib_pypy",
        "site-packages",
        "conda-meta",
    ];
    const OTHER: &[&str] = &[
        "pyvenv.cfg",
        ".gitignore",
        "CACHEDIR.TAG",
        ".lock",
        "pip-selfcheck.json",
        "local",
        "share",
        "etc",
        "man",
    ];
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let parent = path.parent().unwrap_or(path);
    let only_environment = || {
        path.join("conda-meta").is_dir()
            || is_environment(path)
                && std::fs::read_dir(path).is_ok_and(|entries| {
                    entries.flatten().all(|e| {
                        let name = e.file_name();
                        INTERNAL.iter().chain(OTHER).any(|own| name == *own)
                    })
                })
    };
    if INTERNAL.contains(&name.as_ref()) && is_environment(parent) {
        return true;
    }
    // These two are also common names for real content.
    if name == "env" || name == "venv" {
        return only_environment();
    }
    SKIP_DIRS.contains(&name.as_ref())
        || name.ends_with(".egg-info")
        || (name == "worktrees" && parent.file_name().is_some_and(|p| p == ".claude"))
        || only_environment()
}

fn is_environment(path: &Path) -> bool {
    let file = |p: &str| path.join(p).is_file();
    let legacy = || {
        (file("Scripts/activate") && path.join("Lib/site-packages").is_dir())
            || file("bin/activate")
                && std::fs::read_dir(path.join("lib")).is_ok_and(|entries| {
                    entries.flatten().any(|e| {
                        e.file_name().to_string_lossy().starts_with("python")
                            && e.path().join("site-packages").is_dir()
                    })
                })
    };
    file("pyvenv.cfg") || path.join("conda-meta").is_dir() || legacy()
}

/// `path` without `.` and `..` parts and without a link on the way.
pub fn resolve(source: &str) -> Result<PathBuf> {
    let path = Path::new(source);
    let path = match (path.strip_prefix("~"), dirs::home_dir()) {
        (Ok(rest), Some(home))
            if path.components().next() == Some(Component::Normal("~".as_ref())) =>
        {
            home.join(rest)
        }
        _ => path.to_owned(),
    };
    path.canonicalize().with_context(|| format!("cannot open {source}"))
}

// ---------------------------------------------------------------- drawers

#[derive(Debug)]
pub struct Piece {
    pub text: String,
    pub first: usize,
    pub last: usize,
    /// What the code in it defines, or is a part of.
    pub symbols: Vec<String>,
}

/// Cuts text into overlapping drawers, preferring paragraph and then line breaks. Lines are
/// counted from one in the trimmed text.
pub fn chunk(content: &str, size: usize, overlap: usize, min: usize) -> Vec<Piece> {
    let chars: Vec<char> = content.trim().chars().collect();
    // More overlap than this could stop progress.
    let overlap = overlap.min(size / 2);
    let mut out: Vec<Piece> = Vec::new();
    let (mut start, mut line, mut counted) = (0, 1, 0);
    while start < chars.len() {
        let mut end = (start + size).min(chars.len());
        if end < chars.len() {
            // A break in the first half would leave a tiny drawer.
            let floor = start + size / 2 + 1;
            let paragraph =
                (floor..end - 1).rev().find(|i| chars[*i] == '\n' && chars[i + 1] == '\n');
            let newline = || (floor..end).rev().find(|i| chars[*i] == '\n');
            end = paragraph.or_else(newline).unwrap_or(end);
        }
        line += chars[counted..start].iter().filter(|c| **c == '\n').count();
        counted = start;
        let raw: String = chars[start..end].iter().collect();
        let last = line + raw.matches('\n').count();
        let text = raw.trim();
        if text.chars().count() >= min {
            out.push(Piece { text: text.to_owned(), first: line, last, symbols: vec![] });
        }
        if end == chars.len() {
            break;
        }
        start = end - overlap;
    }
    out
}

/// The kind of content, by keywords near the start.
pub fn hall(content: &str) -> &'static str {
    let end = content.char_indices().nth(3000).map_or(content.len(), |(i, _)| i);
    let head = content[..end].to_lowercase();
    let mut best = ("general", 0);
    for (name, keywords) in HALLS {
        let score = keywords.iter().filter(|k| head.contains(**k)).count();
        if score > best.1 {
            best = (name, score);
        }
    }
    best.0
}

/// What is needed to find names in text.
pub struct Names {
    pub lexicon: Lexicon,
    /// Names the user confirmed.
    pub known: Vec<(String, Phrase)>,
}

impl Names {
    /// Confirmed names, and names that occur at least twice.
    pub fn entities(&self, content: &str) -> String {
        let known = self.known.iter().filter(|(_, p)| p.is_in(content)).map(|(n, _)| n.clone());
        let mut found: Vec<String> = known.collect();
        let repeated = self.lexicon.repeated(content).into_iter().map(|(name, _)| name);
        found.extend(repeated.filter(|n| n.chars().count() > 2));
        found.sort_unstable();
        found.dedup();
        found.truncate(25);
        found.join(";").replace('\n', " ")
    }
}

// ---------------------------------------------------------------- closets

/// The first drawers of a file, for its closets to point to.
pub struct Target<'a> {
    pub source: &'a str,
    pub wing: &'a str,
    pub room: &'a str,
    pub drawers: &'a [(String, Map<String, Value>)],
}

/// Lines that name a text's topics and point to its drawers. Packed, they make its closets.
pub fn closet_lines(content: &str, names: &Names, target: &Target<'_>) -> Vec<String> {
    static TOPIC: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"(?i)(?:built|fixed|wrote|added|pushed|tested|created|decided|migrated|reviewed",
            r"|deployed|configured|removed|updated)\s+[\w\s]{3,40}"
        ))
        .unwrap()
    });
    static HEADER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?m)^#{1,3}\s+(.{5,60})$").unwrap());
    static QUOTE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#""([^"]{15,150})""#).unwrap());

    let end = content.char_indices().nth(5000).map_or(content.len(), |(i, _)| i);
    let window = &content[..end];
    let mut found = names.lexicon.repeated(window);
    found.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    let entities: Vec<String> = found.into_iter().take(5).map(|(name, _)| name).collect();

    let actions = TOPIC.find_iter(window).map(|m| m.as_str());
    let headers = HEADER.captures_iter(window).filter_map(|c| Some(c.get(1)?.as_str()));
    let mut seen = HashSet::new();
    let topics = actions.chain(headers).map(|t| t.trim().to_lowercase());
    let topics = topics.filter(|t| seen.insert(t.clone())).take(12);
    let quotes = QUOTE.captures_iter(window).take(3).map(|c| c[0].to_owned());
    let mut prefixes: Vec<String> = topics.chain(quotes).collect();
    if prefixes.is_empty() {
        let stem = Path::new(target.source).file_stem().unwrap_or_default().to_string_lossy();
        let stem: String = stem.chars().take(40).collect();
        prefixes.push(format!("{}/{}/{stem}", target.wing, target.room));
    }

    let ids: Vec<&str> = target.drawers.iter().take(3).map(|(id, _)| id.as_str()).collect();
    let place = target.drawers.first().and_then(|(_, meta)| {
        let date = meta.get("content_date").or_else(|| meta.get("filed_at"))?.as_str()?;
        let date = date.split('T').next().filter(|d| !d.is_empty())?;
        Some(format!("{date}:L{}-L{}", meta.get("line_start")?, meta.get("line_end")?))
    });
    let middle = place.map(|p| format!("|{p}")).unwrap_or_default();
    let tail = format!("|{}{middle}|→{}", entities.join(";"), ids.join(","));
    prefixes.into_iter().map(|p| p + &tail).collect()
}

/// Fills closets up to 1500 characters without splitting a line.
pub fn pack(lines: impl Iterator<Item = String>) -> Vec<String> {
    let mut out: Vec<(String, usize)> = Vec::new();
    for line in lines {
        let length = line.chars().count() + 1;
        match out.last_mut() {
            Some((text, used)) if *used + length <= 1500 => {
                *text += &format!("\n{line}");
                *used += length;
            }
            _ => out.push((line, length)),
        }
    }
    out.into_iter().map(|(text, _)| text).collect()
}

/// What the ids of a file's closets start with. A number follows.
pub fn closet_base(wing: &str, room: &str, source: &str) -> String {
    format!("closet_{wing}_{room}_{}", &sha256_hex(source.as_bytes())[..24])
}

/// Counts by name, largest first.
pub fn ranked(counts: &BTreeMap<String, usize>) -> Vec<(&String, &usize)> {
    let mut all: Vec<_> = counts.iter().collect();
    all.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    all
}

/// How often each value occurs.
pub fn tally<T: std::hash::Hash + Eq>(items: impl IntoIterator<Item = T>) -> HashMap<T, usize> {
    let mut counts = HashMap::new();
    for item in items {
        *counts.entry(item).or_default() += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn put(root: &Path, path: &str, text: &str) {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    fn found(root: &Path, options: &Scan) -> Vec<String> {
        let files = scan(root, options, &mut vec![]);
        files.iter().map(|f| f.strip_prefix(root).unwrap().display().to_string()).collect()
    }

    #[test]
    fn ignore_rules_apply_and_can_be_overridden() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, ".git/info/exclude", "private.md\n");
        put(root, ".gitignore", "*.txt\nout/\n");
        for file in [
            "a.md",
            "a.txt",
            "private.md",
            "out/b.md",
            "sub/c.txt",
            ".github/d.yml",
            "e.blade.php",
            "node_modules/f.js",
            "env/prod/g.md",
            "venv/pyvenv.cfg",
            "venv/lib/h.py",
            "drafts/i.md",
            ".claude/worktrees/x/j.md",
            "package-lock.json",
            "k.bin",
        ] {
            put(root, file, "x");
        }
        put(root, "sub/.gitignore", "!c.txt\n");
        let mut options = Scan { exclude: vec!["drafts/".into()], ..Scan::default() };
        let plain = ["a.md", "e.blade.php", ".github/d.yml", "env/prod/g.md", "sub/c.txt"];
        assert_eq!(found(root, &options), plain);
        options.include = vec!["out/b.md".into(), "k.bin".into()];
        let more = found(root, &options);
        assert!(more.contains(&"out/b.md".into()) && more.contains(&"k.bin".into()));
        options.no_gitignore = true;
        assert!(found(root, &options).contains(&"private.md".into()));
    }

    #[test]
    fn rooms_match_folders_then_names_then_words() {
        let dir = tempfile::tempdir().unwrap();
        let yaml = "wing: My App\nrooms:\n- {name: frontend, keywords: [views]}\n- {name: 'a/b', keywords: [sql]}\n";
        put(dir.path(), "mempalace.yaml", yaml);
        let c = Config::load(dir.path()).unwrap();
        assert_eq!(c.wing, "my_app");
        assert_eq!(c.rooms[1].name, "a_b");
        assert_eq!(c.room(Path::new("frontend-app/x.md"), ""), "frontend");
        assert_eq!(c.room(Path::new("interviews/x.md"), ""), "general");
        assert_eq!(c.room(Path::new("x/frontend.md"), ""), "frontend");
        assert_eq!(c.room(Path::new("x/y.md"), "Some SQL here"), "a_b");
    }

    #[test]
    fn chunks_overlap_and_keep_line_numbers() {
        let text = (1..=200).map(|i| format!("line number {i}\n")).collect::<String>();
        let chunks = chunk(&text, 400, 50, 50);
        assert!(chunks.len() > 5);
        assert!(chunks.iter().all(|c| c.text.chars().count() <= 400));
        assert_eq!((chunks[0].first, chunks.last().unwrap().last), (1, 200));
        for i in 1..=200 {
            assert!(chunks.iter().any(|c| c.text.contains(&format!("line number {i}"))));
        }
        assert!(!chunk(&"a\n".repeat(3000), 100, 5000, 50).is_empty());
    }

    #[test]
    fn closets_point_to_drawers() {
        let names = Names { lexicon: Lexicon::new(&["en".into()], &HashSet::new()), known: vec![] };
        let meta = json!({"line_start": 1, "line_end": 9, "content_date": "2024-01-02"});
        let drawers = [("d1".to_owned(), meta.as_object().unwrap().clone())];
        let target = Target { source: "/x/notes.md", wing: "w", room: "r", drawers: &drawers };
        let text = "# Release plan\nRiley fixed the login page. Riley left.";
        let made = pack(closet_lines(text, &names, &target).into_iter());
        assert_eq!(
            made[0],
            "fixed the login page|Riley|2024-01-02:L1-L9|→d1\nrelease plan|Riley|2024-01-02:L1-L9|→d1"
        );
        assert_eq!(closet_lines("x", &names, &target)[0], "w/r/notes||2024-01-02:L1-L9|→d1");
    }
}
