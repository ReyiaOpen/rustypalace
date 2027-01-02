//! Finds projects by their manifests and repositories, and people by their commits.

use std::collections::{BTreeSet, HashMap};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;
use serde_json::Value;

use super::{Detected, Found};
use crate::encoding;
use crate::mine::project::SKIP_DIRS;
use crate::mine::source;

const MAX_DEPTH: usize = 6;
const MAX_FOUND: usize = 15;
const MAX_MANIFEST: u64 = 4 << 20;
/// Files that name a project, most telling first.
const MANIFESTS: &[&str] = &[
    "pyproject.toml",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "pom.xml",
    "settings.gradle",
    "settings.gradle.kts",
    "build.gradle",
    "build.gradle.kts",
];
/// Java repositories often hold several projects, each with a manifest from here on.
const FIRST_JAVA: usize = 4;

#[derive(Clone, Debug, Default)]
pub struct Project {
    pub name: String,
    root: PathBuf,
    manifest: Option<&'static str>,
    git: bool,
    commits: usize,
    pub own_commits: usize,
    pub mine: bool,
}

impl Project {
    fn found(&self) -> Found {
        let confidence = match () {
            () if self.mine => 0.99,
            () if self.git && self.commits > 0 => 0.7,
            () => 0.85,
        };
        let mut signs: Vec<String> = self.manifest.iter().map(|m| (*m).to_owned()).collect();
        if self.git {
            signs.push(match self.own_commits {
                0 => format!("{} commits, none by you", self.commits),
                n if self.mine => format!("{n} of your commits"),
                n => format!("{n} of {} commits by you", self.commits),
            });
        }
        if signs.is_empty() {
            signs.push(format!("{} conversations", self.commits));
        }
        Found {
            name: self.name.clone(),
            confidence,
            frequency: if self.own_commits > 0 { self.own_commits } else { self.commits },
            signs: vec![signs.join(", ")],
            certain: self.git || self.manifest.is_some(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Person {
    pub name: String,
    pub commits: usize,
    repos: BTreeSet<PathBuf>,
}

impl Person {
    fn found(&self) -> Found {
        let repos = self.repos.len();
        let confidence = match self.commits {
            100.. => 0.99,
            _ if repos >= 3 => 0.99,
            20.. => 0.85,
            _ => 0.65,
        };
        let s = |n| if n == 1 { "" } else { "s" };
        let (c, r) = (s(self.commits), s(repos));
        Found {
            name: self.name.clone(),
            confidence,
            frequency: self.commits,
            signs: vec![format!("{} commit{c} in {repos} project{r}", self.commits)],
            certain: true,
        }
    }
}

pub struct Folder {
    pub path: PathBuf,
    pub files: Vec<String>,
}

/// A folder and the folders in it, parents first. `enter` decides which ones to go into. Links
/// are not followed, so a walk stays inside the project and ends.
pub fn walk(root: &Path, depth: usize, enter: &mut dyn FnMut(&Path, &str) -> bool) -> Vec<Folder> {
    let mut out = Vec::new();
    let mut waiting = vec![(root.to_owned(), 0)];
    while let Some((path, level)) = waiting.pop() {
        if level > 0 {
            let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            if !enter(&path, &name) {
                continue;
            }
        }
        let (mut files, mut folders) = (Vec::new(), Vec::new());
        for entry in std::fs::read_dir(&path).into_iter().flatten().flatten() {
            match entry.file_type() {
                Ok(t) if t.is_dir() => folders.push(entry.path()),
                Ok(t) if t.is_file() => files.extend(entry.file_name().into_string().ok()),
                _ => {}
            }
        }
        files.sort_unstable();
        folders.sort_unstable();
        if level < depth {
            waiting.extend(folders.into_iter().rev().map(|f| (f, level + 1)));
        }
        out.push(Folder { path, files });
    }
    out
}

fn is_repo(path: &Path) -> bool {
    path.join(".git").exists()
}

fn worth_entering(name: &str) -> bool {
    !name.starts_with('.') && !SKIP_DIRS.contains(&name) && name != "vendor"
}

fn repositories(root: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = is_repo(root).then(|| root.to_owned()).into_iter().collect();
    walk(root, MAX_DEPTH, &mut |path, name| {
        if !worth_entering(name) {
            return false;
        }
        let repo = is_repo(path);
        if repo {
            found.push(path.to_owned());
        }
        !repo
    });
    found
}

fn read(path: &Path) -> Option<String> {
    let (raw, _) = source::read_bytes(path, MAX_MANIFEST).ok()?;
    Some(encoding::decode(&raw, None).ok()?.0)
}

fn gradle_name(path: &Path) -> Option<String> {
    static NAME: LazyLock<Regex> = LazyLock::new(|| {
        let value = r#"(?:"([^"']+)"|'([^"']+)')"#;
        let set = format!(r"(?m)^\s*rootProject\.name(?:\s*=\s*{value}|\.set\(\s*{value}\s*\))");
        Regex::new(&set).unwrap()
    });
    let text = read(path)?;
    let found = NAME.captures(&text)?.iter().skip(1).flatten().next()?;
    Some(found.as_str().trim().to_owned())
}

fn name_in(manifest: &str, path: &Path) -> Option<String> {
    let toml = |tables: &[&[&str]]| -> Option<String> {
        let data: toml::Table = read(path)?.parse().ok()?;
        tables.iter().find_map(|keys| {
            let start = data.get(keys[0])?;
            let table = keys[1..].iter().try_fold(start, |t, k| t.get(k))?;
            table.get("name")?.as_str().filter(|n| !n.is_empty()).map(str::to_owned)
        })
    };
    let name = match manifest {
        "pyproject.toml" => toml(&[&["project"], &["tool", "poetry"]]),
        "Cargo.toml" => toml(&[&["package"]]),
        "package.json" => {
            let data: Value = serde_json::from_str(&read(path)?).ok()?;
            data["name"].as_str().map(str::to_owned)
        }
        "go.mod" => {
            let text = read(path)?;
            let module = text.lines().find_map(|l| l.trim().strip_prefix("module "))?;
            module.split_whitespace().next()?.rsplit('/').next().map(str::to_owned)
        }
        "pom.xml" => {
            let text = read(path)?;
            let data = roxmltree::Document::parse(&text).ok()?;
            let id =
                data.root_element().children().find(|c| c.tag_name().name() == "artifactId")?;
            id.text().map(str::to_owned)
        }
        _ => {
            let settings =
                ["settings.gradle.kts", "settings.gradle"].map(|n| path.with_file_name(n));
            let settings = settings.iter().filter(|_| manifest.starts_with("build"));
            let named = settings.chain([&path.to_owned()]).find_map(|p| gradle_name(p));
            named.or_else(|| Some(path.parent()?.file_name()?.to_string_lossy().into_owned()))
        }
    };
    name.map(|n| n.trim().to_owned()).filter(|n| !n.is_empty())
}

/// The manifests of one repository, those nearest to its root first.
fn manifests(root: &Path) -> Vec<(usize, String, PathBuf)> {
    let folders = walk(root, MAX_DEPTH, &mut |path, name| worth_entering(name) && !is_repo(path));
    let mut found = Vec::new();
    for folder in folders {
        for (rank, manifest) in MANIFESTS.iter().enumerate() {
            if folder.files.iter().any(|f| f == manifest)
                && let Some(name) = name_in(manifest, &folder.path.join(manifest))
            {
                found.push((rank, name, folder.path.clone()));
            }
        }
    }
    found.sort_by_key(|(rank, _, path)| (path.components().count(), *rank, path.clone()));
    found
}

/// Runs git, and returns nothing when it fails or takes too long.
async fn git(repo: &Path, args: &[&str]) -> String {
    let mut command = tokio::process::Command::new("git");
    // A repository's own settings could name a program to check signatures with.
    command.args(["-c", "log.showSignature=false", "-c", "core.fsmonitor=false", "-C"]);
    command.arg(repo).args(args).stdin(std::process::Stdio::null()).kill_on_drop(true);
    match tokio::time::timeout(Duration::from_secs(10), command.output()).await {
        Ok(Ok(o)) if o.status.success() => String::from_utf8_lossy(&o.stdout).into_owned(),
        _ => String::new(),
    }
}

fn is_bot(name: &str, email: &str) -> bool {
    static NAMES: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"\[bot\]|^(dependabot|renovate|github-actions|actions-user|bot-|snyk|greenkeeper|semantic-release|allcontributors|auto-format|pre-commit-ci)|-bot$|\bbot$|-autoroll$",
        )
        .unwrap()
    });
    NAMES.is_match(&name.to_lowercase())
        || email.to_lowercase().contains("bot@")
        || email.to_lowercase().contains("[bot]@")
}

fn is_full_name(name: &str) -> bool {
    let parts: Vec<&str> = name.split_whitespace().collect();
    let capital = |p: &&str| p.chars().next().is_some_and(char::is_uppercase);
    parts.len() >= 2 && parts.first().is_some_and(capital) && parts.last().is_some_and(capital)
}

struct Commit {
    name: String,
    email: String,
    repo: PathBuf,
}

/// People commit under several names and addresses. Commits that share either are one person's.
fn people(commits: &[Commit]) -> Vec<Person> {
    let mut parents: Vec<usize> = Vec::new();
    let mut keys: HashMap<(bool, &str), usize> = HashMap::new();
    fn top(parents: &[usize], mut i: usize) -> usize {
        while parents[i] != i {
            i = parents[i];
        }
        i
    }
    let mut owners = Vec::new();
    for commit in commits {
        let mut id = |key| {
            *keys.entry(key).or_insert_with(|| {
                parents.push(parents.len());
                parents.len() - 1
            })
        };
        let name = id((true, commit.name.as_str()));
        let email = if commit.email.is_empty() { name } else { id((false, &commit.email)) };
        let (a, b) = (top(&parents, name), top(&parents, email));
        parents[a.max(b)] = a.min(b);
        owners.push(name);
    }
    let mut groups: Vec<(usize, Vec<&Commit>)> = Vec::new();
    for (commit, owner) in commits.iter().zip(owners) {
        let owner = top(&parents, owner);
        match groups.iter_mut().find(|(o, _)| *o == owner) {
            Some((_, group)) => group.push(commit),
            None => groups.push((owner, vec![commit])),
        }
    }
    let mut people: Vec<Person> = Vec::new();
    for (_, group) in groups {
        let mut names: Vec<(&str, usize)> = Vec::new();
        for commit in &group {
            match names.iter_mut().find(|(n, _)| *n == commit.name) {
                Some((_, count)) => *count += 1,
                None => names.push((&commit.name, 1)),
            }
        }
        names.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        let Some((name, _)) = names.into_iter().find(|(n, _)| is_full_name(n)) else { continue };
        let at = people.iter().position(|p| p.name == name).unwrap_or_else(|| {
            people.push(Person { name: name.to_owned(), ..Person::default() });
            people.len() - 1
        });
        people[at].commits += group.len();
        people[at].repos.extend(group.iter().map(|c| c.repo.clone()));
    }
    people.sort_by_key(|p| std::cmp::Reverse(p.commits));
    people
}

pub async fn scan(root: &Path) -> (Vec<Project>, Vec<Person>) {
    let repos = repositories(root);
    let mut projects: Vec<Project> = Vec::new();
    let mut commits = Vec::new();
    if repos.is_empty() {
        for (rank, name, root) in manifests(root) {
            if !projects.iter().any(|p| p.name == name) {
                let manifest = Some(MANIFESTS[rank]);
                projects.push(Project { name, root, manifest, ..Project::default() });
            }
        }
    }
    let home = repos.first().map_or(root, PathBuf::as_path);
    let me = git(home, &["config", "user.name"]).await.trim().to_owned();
    let my_email = git(home, &["config", "user.email"]).await.trim().to_owned();
    for repo in &repos {
        let mut found = manifests(repo);
        let main = found.iter().position(|(_, _, folder)| folder == repo).map(|i| found.remove(i));
        let log = git(repo, &["log", "--max-count=1000", "--format=%aN|%aE"]).await;
        let mut authors: Vec<(String, usize)> = Vec::new();
        let (mut total, mut own) = (0, 0);
        for (name, email) in log.lines().filter_map(|l| l.split_once('|')) {
            let (name, email) = (name.trim(), email.trim());
            if is_bot(name, email) {
                continue;
            }
            total += 1;
            let mine = |a: &str, b: &str| !a.is_empty() && a == b;
            own += usize::from(mine(&me, name) || mine(&my_email, email));
            match authors.iter_mut().find(|(n, _)| n == name) {
                Some((_, n)) => *n += 1,
                None => authors.push((name.to_owned(), 1)),
            }
            commits.push(Commit { name: name.into(), email: email.into(), repo: repo.clone() });
        }
        authors.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        let leads = authors.iter().take(5).any(|(n, _)| *n == me);
        let project = Project {
            name: main.as_ref().map_or_else(
                || repo.file_name().unwrap_or_default().to_string_lossy().into_owned(),
                |(_, name, _)| name.clone(),
            ),
            root: repo.clone(),
            manifest: main.map(|(rank, _, _)| MANIFESTS[rank]),
            git: true,
            commits: total,
            own_commits: own,
            mine: own > 0 && (leads || own * 10 >= total || own >= 20),
        };
        match projects.iter_mut().find(|p| p.name == project.name) {
            Some(old) if project.own_commits > old.own_commits => *old = project.clone(),
            Some(_) => {}
            None => projects.push(project.clone()),
        }
        for (rank, name, root) in found.into_iter().filter(|(rank, ..)| *rank >= FIRST_JAVA) {
            let part = Project { name, root, manifest: Some(MANIFESTS[rank]), ..project.clone() };
            match projects.iter_mut().find(|p| p.name == part.name) {
                Some(old) if old.manifest.is_none() && old.root == *repo => *old = part,
                Some(_) => {}
                None => projects.push(part),
            }
        }
    }
    (projects, people(&commits))
}

fn sessions(folder: &Path) -> Vec<PathBuf> {
    let files = std::fs::read_dir(folder).into_iter().flatten().flatten();
    let files = files.filter(|f| f.file_type().is_ok_and(|t| t.is_file())).map(|f| f.path());
    files.filter(|p| p.extension().is_some_and(|e| e == "jsonl")).collect()
}

/// Projects by the folders Claude Code keeps its transcripts in, one for each working folder.
pub fn claude_projects(root: &Path) -> Vec<Project> {
    let mut projects: Vec<Project> = Vec::new();
    let mut folders: Vec<PathBuf> =
        std::fs::read_dir(root).into_iter().flatten().flatten().map(|f| f.path()).collect();
    folders.sort_unstable();
    for folder in folders.into_iter().filter(|f| f.is_dir()) {
        let slug = folder.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let mut files = sessions(&folder);
        if !slug.starts_with('-') || files.is_empty() {
            continue;
        }
        files.sort_by_key(|f| std::cmp::Reverse(f.metadata().and_then(|m| m.modified()).ok()));
        // The folder's name cannot tell `my-app` from `my/app`, so a transcript is asked first.
        let told = files.iter().find_map(|f| {
            let lines = BufReader::new(std::fs::File::open(f).ok()?).lines().take(20);
            lines.map_while(Result::ok).find_map(|l| {
                let line: Value = serde_json::from_str(&l).ok()?;
                let cwd = line["cwd"].as_str()?.trim_end_matches(['/', '\\']);
                cwd.rsplit(['/', '\\']).next().filter(|n| !n.is_empty()).map(str::to_owned)
            })
        });
        let last = slug.split('-').rfind(|p| !p.is_empty()).unwrap_or(&slug).to_owned();
        let (name, count) = (told.unwrap_or(last), files.len());
        let project = Project {
            name,
            root: folder,
            commits: count,
            own_commits: count,
            mine: true,
            ..Project::default()
        };
        match projects.iter_mut().find(|p| p.name == project.name) {
            Some(old) if count > old.own_commits => *old = project,
            Some(_) => {}
            None => projects.push(project),
        }
    }
    projects
}

pub async fn detect(root: &Path) -> Detected {
    let (mut projects, people) = scan(root).await;
    for told in claude_projects(root) {
        match projects.iter_mut().find(|p| p.name.eq_ignore_ascii_case(&told.name)) {
            Some(old) if told.own_commits > old.own_commits => *old = told,
            Some(_) => {}
            None => projects.push(told),
        }
    }
    projects.sort_by(|a, b| {
        let key = |p: &Project| (!p.mine, usize::MAX - p.own_commits, usize::MAX - p.commits);
        key(a).cmp(&key(b)).then_with(|| a.name.cmp(&b.name))
    });
    Detected {
        people: people.iter().take(MAX_FOUND).map(Person::found).collect(),
        projects: projects.iter().take(MAX_FOUND).map(Project::found).collect(),
        ..Detected::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(root: &Path, path: &str, text: &str) {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    #[tokio::test]
    async fn manifests_name_projects() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(root, "a/pyproject.toml", "[tool.poetry]\nname = \"poet\"");
        write(root, "b/package.json", r#"{"name": "web"}"#);
        write(root, "c/Cargo.toml", "[workspace]\n");
        write(root, "d/go.mod", "module example.com/x/tool // note\n");
        let pom = r#"<project xmlns="x"><parent><artifactId>up</artifactId></parent>
            <artifactId>shop</artifactId></project>"#;
        write(root, "e/pom.xml", pom);
        write(root, "f/settings.gradle.kts", "rootProject.name = \"grad\"");
        write(root, "f/build.gradle.kts", "");
        write(root, "node_modules/x/package.json", r#"{"name": "no"}"#);
        let (mut projects, people) = scan(root).await;
        projects.sort_by(|a, b| a.root.cmp(&b.root));
        let names: Vec<_> = projects.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["poet", "web", "tool", "shop", "grad"]);
        assert!(people.is_empty());
    }

    #[tokio::test]
    async fn commits_name_people() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("shop");
        std::fs::create_dir(&repo).unwrap();
        git(&repo, &["init", "-q"]).await;
        git(&repo, &["config", "user.name", "Ada Lane"]).await;
        git(&repo, &["config", "user.email", "ada@x"]).await;
        for author in ["Ada Lane <ada@x>", "ada <ada@x>", "Bo Berg <bo@x>", "dependabot[bot] <d@x>"]
        {
            let author = format!("--author={author}");
            let args = ["-c", "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", "x"];
            let mut command = vec!["-c", "commit.gpgsign=false"];
            command.extend(&args[2..]);
            command.push(&author);
            git(&repo, &command).await;
        }
        let found = detect(dir.path()).await;
        let names =
            |f: &[Found]| f.iter().map(|f| (f.name.clone(), f.frequency)).collect::<Vec<_>>();
        assert_eq!(names(&found.projects), [("shop".to_owned(), 2)]);
        assert_eq!(names(&found.people), [("Ada Lane".to_owned(), 2), ("Bo Berg".to_owned(), 1)]);
        assert_eq!(found.projects[0].signs, ["2 of your commits"]);
    }

    #[test]
    fn transcripts_name_projects() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "-home-me-my-app/a.jsonl", "{}\n{\"cwd\": \"/home/me/my-app\"}\n");
        write(dir.path(), "-home-me-zorb/a.jsonl", "nonsense");
        write(dir.path(), "other/a.jsonl", "{}");
        let names: Vec<_> = claude_projects(dir.path()).into_iter().map(|p| p.name).collect();
        assert_eq!(names, ["my-app", "zorb"]);
    }
}
