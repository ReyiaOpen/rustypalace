//! Splits a wing that holds the chats of many projects, and gives old wings their proper names.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{BufRead, BufReader};
use std::sync::LazyLock;

use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Move, load_plan, relocate, save_plan, wing_option};
use crate::mine::Busy;
use crate::mine::registry::Registry;
use crate::palace::Palace;
use crate::store::Rows;
use crate::text::{canonical_wing, now_iso, wing_slug};

/// Folders that people keep their projects in.
const ROOTS: &[&str] = &["dev", "projects", "claude-projects", "src", "repos", "code", "work"];

#[derive(Serialize, Deserialize)]
struct Project {
    target: String,
    /// `existing` for a wing the palace has, or `derived` from the folder's name.
    #[serde(default)]
    how: String,
    #[serde(default)]
    drawers: i64,
}

#[derive(Serialize, Deserialize)]
struct Split {
    wing: String,
    #[serde(default)]
    planned_at: String,
    projects: BTreeMap<String, Project>,
    /// Drawers whose project is not known. They stay.
    #[serde(default)]
    unresolved: i64,
}

/// The folder a Codex session ran in, which its first lines tell.
fn codex_folder(path: &str) -> Option<String> {
    let file = BufReader::new(std::fs::File::open(path).ok()?);
    file.split(b'\n').take(3).map_while(Result::ok).find_map(|line| {
        let line: Value = serde_json::from_slice(&line).ok()?;
        let folder = line["cwd"].as_str().or(line["payload"]["cwd"].as_str())?;
        Some(folder.to_owned())
    })
}

/// The project a transcript belongs to: the name of its folder for Claude Code, which is the
/// project's path with hyphens, and the last folder of the working directory for Codex.
pub(super) fn project_key(source: &str) -> Option<String> {
    static CLAUDE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[/\\]\.claude[/\\]projects[/\\]([^/\\]+)[/\\]").unwrap());
    static CODEX: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[/\\]\.codex[/\\]sessions[/\\]").unwrap());
    if let Some(found) = CLAUDE.captures(source) {
        return Some(found[1].to_owned());
    }
    let folder = CODEX.is_match(source).then(|| codex_folder(source))??;
    let folder = folder.replace('\\', "/");
    let name = folder.trim_end_matches('/').rsplit('/').next()?;
    (!name.is_empty()).then(|| name.to_owned())
}

/// The wing for a project: the longest name of a wing that ends the key, or else what follows
/// the folder that people keep projects in. The second value tells if the wing exists.
pub(super) fn wing_of(key: &str, wings: &BTreeSet<String>) -> (String, bool) {
    static CODEX: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"-codex-worktrees-[0-9a-f]+-(.+)$").unwrap());
    static DRIVE: LazyLock<Regex> = LazyLock::new(|| Regex::new("^[a-zA-Z]--").unwrap());
    let lower = key.to_ascii_lowercase();
    // A worktree belongs to the project it was made from.
    for marker in ["-claude-worktrees-", "--worktrees-"] {
        if let Some(at) = lower.find(marker).filter(|at| *at > 0) {
            return wing_of(key[..at].trim_end_matches('-'), wings);
        }
    }
    let lower = key.to_lowercase().trim_matches('-').to_owned();
    if let Some(found) = CODEX.captures(&lower) {
        return wing_of(&found[1], wings);
    }
    let mut best: Option<(usize, &String)> = None;
    for wing in wings {
        let slug = wing_slug(wing);
        let ends = |name: &str| {
            !name.is_empty()
                && lower.strip_suffix(name).is_some_and(|r| r.is_empty() || r.ends_with('-'))
        };
        if (ends(&slug) || ends(&slug.replace('_', "-")))
            && best.is_none_or(|(length, _)| slug.len() > length)
        {
            best = Some((slug.len(), wing));
        }
    }
    if let Some((_, wing)) = best {
        return (wing.clone(), true);
    }
    let body = DRIVE.replace(key.trim_matches('-'), "").into_owned();
    let parts: Vec<&str> = body.split('-').filter(|p| !p.is_empty()).collect();
    let is = |part: &str, names: &[&str]| names.contains(&part.to_lowercase().as_str());
    let tail = match parts.iter().rposition(|p| is(p, ROOTS)) {
        Some(root) => &parts[root + 1..],
        None if parts.len() > 2 && is(parts[0], &["users", "home"]) => &parts[2..],
        None => &parts[..],
    };
    let name = wing_slug(&tail.join("_"));
    (if name.is_empty() { wing_slug(&body) } else { name }, false)
}

impl Palace {
    /// Plans or makes one wing for each project whose chats are in `wing`.
    pub async fn split_wing(&self, wing: &str, yes: bool) -> Result<Value> {
        let wing = self.store.one_wing(wing).await?;
        let name = format!("split-{wing}");
        let command = format!("rustypalace wings split {}", wing_option(&wing));
        let _lock = match yes {
            true => Some(self.store.mining_lock().await?.ok_or(Busy)?),
            false => None,
        };
        let sources = self.store.group(&["source_file"], Some(json!({"wing": wing}))).await?;
        let sources = sources.into_iter().map(|(mut s, n)| (s.remove(0), n));
        let sources: Vec<(Option<String>, String, i64)> =
            sources.map(|(s, n)| (project_key(&s), s, n)).collect();
        if !yes {
            let mut wings: BTreeSet<String> = self.store.taxonomy().await?.into_keys().collect();
            wings.remove(&wing);
            wings.remove("unknown");
            let mut plan = Split {
                wing: wing.clone(),
                planned_at: now_iso(),
                projects: BTreeMap::new(),
                unresolved: 0,
            };
            for (key, _, count) in sources {
                let Some(key) = key else {
                    plan.unresolved += count;
                    continue;
                };
                let project = plan.projects.entry(key).or_insert_with_key(|key| {
                    let (target, exists) = wing_of(key, &wings);
                    let how = if exists { "existing" } else { "derived" };
                    Project { target, how: how.into(), drawers: 0 }
                });
                project.drawers += count;
            }
            let mut out = serde_json::to_value(&plan)?;
            if plan.projects.is_empty() {
                out["note"] = "nothing to split: no drawer here is from a project's chats".into();
                return Ok(out);
            }
            out["saved_to"] = json!(save_plan(&self.store, &name, &plan)?);
            out["next"] =
                format!("change targets in that file if you like, then run `{command} --yes`")
                    .into();
            return Ok(out);
        }

        let plan: Split = load_plan(&self.store, &name, &command)?;
        ensure!(plan.wing == wing, "the plan is for wing {}, not {wing}", plan.wing);
        let mut targets: HashMap<&str, String> = HashMap::new();
        for (key, project) in &plan.projects {
            let target = canonical_wing(&project.target)
                .with_context(|| format!("project {key} has no valid target"))?;
            targets.insert(key, target);
        }
        let mut into: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        for (key, source, _) in sources {
            if let Some(target) = key.and_then(|k| targets.get(k.as_str()))
                && *target != wing
            {
                into.entry(target).or_default().push(source);
            }
        }
        let (stamp, filter) = (now_iso(), json!({"wing": wing}));
        let mut moves = Vec::new();
        for (target, sources) in &into {
            for store in [&self.store, &self.closets] {
                let patch = json!({"wing": target, "last_modified": stamp});
                let rows = Rows::Sources(sources);
                moves.push(Move { store, filter: filter.clone(), rows, patch });
            }
        }
        let (counts, _) = relocate(&self.store, &moves, &BTreeMap::new(), || Ok(())).await?;
        let (mut moved, mut closets) = (BTreeMap::new(), 0);
        for (target, count) in into.keys().zip(counts.chunks(2)) {
            moved.insert(*target, count[0]);
            closets += count[1];
        }
        let hallways = self.refresh_hallways([wing.as_str()].into_iter().chain(into.into_keys()));
        Ok(json!({
            "wing": wing, "moved": moved.values().sum::<u64>(), "into": moved,
            "closets_moved": closets, "hallways": hallways.await?,
        }))
    }

    /// Renames wings whose names are not in the form that mining gives them now, such as
    /// `My-App` or `_app`. A wing whose new name is taken joins the one that has it.
    pub async fn normalize_wings(&self, yes: bool) -> Result<Value> {
        let _lock = match yes {
            true => Some(self.store.mining_lock().await?.ok_or(Busy)?),
            false => None,
        };
        let drawers = self.store.taxonomy().await?;
        let closets = self.closets.taxonomy().await?;
        let mut registry = Registry::load(&self.store.settings.state_dir());
        let topics = registry.topics();
        let names = drawers.keys().chain(closets.keys()).chain(topics.iter().map(|(w, _)| w));
        let renames: BTreeMap<String, String> = names
            .map(|w| (w.clone(), wing_slug(w)))
            .filter(|(old, new)| !new.is_empty() && old != new)
            .collect();
        let count = |rooms: Option<&BTreeMap<String, i64>>| rooms.map_or(0, |r| r.values().sum());
        let plan: Vec<Value> = renames
            .iter()
            .map(|(old, new)| {
                let (d, c): (i64, i64) = (count(drawers.get(old)), count(closets.get(old)));
                json!({"wing": old, "new_name": new, "drawers": d, "closets": c,
                       "joins_existing_wing": drawers.contains_key(new)})
            })
            .collect();
        let mut out = json!({"dry_run": !yes, "wings": plan});
        if renames.is_empty() || !yes {
            if !renames.is_empty() {
                out["next"] = "add --yes to rename them".into();
            }
            return Ok(out);
        }
        // Fails before anything changes if the file of topics cannot be written.
        registry.rename_wings(&renames);
        let stamp = now_iso();
        let mut moves = Vec::new();
        for (old, new) in &renames {
            for store in [&self.store, &self.closets, &self.assets] {
                let patch = json!({"wing": new, "last_modified": stamp});
                moves.push(Move { store, filter: json!({"wing": old}), rows: Rows::All, patch });
            }
        }
        let last = || match topics.iter().any(|(w, _)| renames.contains_key(w)) {
            true => registry.save().map(drop),
            false => Ok(()),
        };
        let (_, tunnels) = relocate(&self.store, &moves, &renames, last).await?;
        out["tunnels"] = tunnels.into();
        let wings: BTreeSet<&str> = renames.values().map(String::as_str).collect();
        out["hallways"] = self.refresh_hallways(wings).await?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projects_find_their_wings() {
        let wings: BTreeSet<String> = ["app", "my_app", "Site"].map(str::to_owned).into();
        let wing = |key: &str| wing_of(key, &wings);
        assert_eq!(wing("-Users-ann-dev-my-app"), ("my_app".into(), true));
        assert_eq!(wing("-Users-ann-dev-site"), ("Site".into(), true));
        assert_eq!(wing("-Users-ann-dev-myapp"), ("myapp".into(), false));
        assert_eq!(wing("-home-ann-new-thing"), ("new_thing".into(), false));
        assert_eq!(wing("C--work-tools-dev-Zorb"), ("zorb".into(), false));
        assert_eq!(wing("-Users-ann-dev"), ("users_ann_dev".into(), false));
        assert_eq!(wing("-Users-ann-dev-app--claude-worktrees-fix-x"), ("app".into(), true));
        assert_eq!(wing("-Users-ann--codex-worktrees-1f0a-zorb"), ("zorb".into(), false));
    }

    #[test]
    fn transcripts_tell_their_project() {
        let key = project_key("/Users/a/.claude/projects/-Users-a-dev-x/s.jsonl");
        assert_eq!(key.as_deref(), Some("-Users-a-dev-x"));
        assert_eq!(project_key("/Users/a/notes.md"), None);
        let dir = tempfile::tempdir().unwrap();
        let sessions = dir.path().join(".codex/sessions/2026");
        std::fs::create_dir_all(&sessions).unwrap();
        let file = sessions.join("a.jsonl");
        std::fs::write(&file, "x\n{\"payload\": {\"cwd\": \"C:\\\\dev\\\\zorb\\\\\"}}\n").unwrap();
        assert_eq!(project_key(file.to_str().unwrap()).as_deref(), Some("zorb"));
        assert_eq!(project_key("/a/.codex/sessions/gone.jsonl"), None);
    }
}
