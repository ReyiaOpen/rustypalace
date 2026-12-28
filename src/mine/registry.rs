//! Names the user has confirmed, kept in the same files as Python MemPalace.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};

use super::lang::Phrase;

/// `known_entities.json`: names by category, and the topics of each wing.
#[derive(Clone, Default)]
pub struct Registry {
    path: PathBuf,
    data: Map<String, Value>,
}

impl Registry {
    /// A missing or unreadable file reads as empty. Only `save` cares about the difference.
    pub fn load(state: &Path) -> Self {
        let path = state.join("known_entities.json");
        let data = std::fs::read(&path).ok().and_then(|raw| parse(&raw));
        Self { path, data: data.unwrap_or_default() }
    }

    pub fn names(&self) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        let mut add = |list: &Value| {
            let items = list.as_array().into_iter().flatten().filter_map(Value::as_str);
            names.extend(items.filter(|n| !n.is_empty()).map(str::to_owned));
        };
        for (category, value) in &self.data {
            match value {
                Value::Object(wings) if category == "topics_by_wing" => {
                    wings.values().for_each(&mut add);
                }
                Value::Object(codes) => {
                    add(&codes.keys().cloned().collect::<Vec<_>>().into());
                }
                other => add(other),
            }
        }
        names
    }

    /// Names ready to look for in text.
    pub fn phrases(&self) -> Vec<(String, Phrase)> {
        self.names().into_iter().map(|n| (n.clone(), Phrase::new(&n, true))).collect()
    }

    pub fn topics(&self) -> Vec<(String, Vec<String>)> {
        let wings = self.data.get("topics_by_wing").and_then(Value::as_object);
        let topics = |v: &Value| -> Vec<String> {
            let items = v.as_array().into_iter().flatten().filter_map(Value::as_str);
            items.filter(|t| !t.trim().is_empty()).map(str::to_owned).collect()
        };
        let all = wings.into_iter().flatten().map(|(w, t)| (w.trim().to_owned(), topics(t)));
        all.filter(|(w, t)| !w.is_empty() && !t.is_empty()).collect()
    }

    /// Adds names to their categories, and replaces the topics of `wing`.
    pub fn merge(&mut self, found: &[(&str, Vec<String>)], wing: &str) {
        for (category, names) in found.iter().filter(|(_, n)| !n.is_empty()) {
            let slot = self.data.entry(*category).or_insert_with(|| json!([]));
            if !slot.is_array() && !slot.is_object() {
                *slot = json!([]);
            }
            for name in names.iter().filter(|n| !n.is_empty()) {
                let same = |v: &str| v.to_lowercase() == name.to_lowercase();
                match slot {
                    Value::Array(a) if !a.iter().any(|v| v.as_str().is_some_and(same)) => {
                        a.push(name.clone().into());
                    }
                    // The other form maps each name to a short code.
                    Value::Object(o) if !o.keys().any(|k| same(k)) => {
                        o.insert(name.clone(), Value::Null);
                    }
                    _ => {}
                }
            }
        }
        let topics = found.iter().find(|(c, _)| *c == "topics").map(|(_, t)| unique(t));
        let wings = self.data.entry("topics_by_wing").or_insert_with(|| json!({}));
        if !wings.is_object() {
            *wings = json!({});
        }
        let map = wings.as_object_mut().expect("it was just made an object");
        match topics.filter(|t| !t.is_empty()) {
            Some(topics) => drop(map.insert(wing.to_owned(), topics.into())),
            None => drop(map.shift_remove(wing)),
        }
        if map.is_empty() {
            self.data.shift_remove("topics_by_wing");
        }
    }

    /// Gives the topics of renamed wings to their new names.
    pub fn rename_wings(&mut self, renames: &BTreeMap<String, String>) {
        let Some(Value::Object(wings)) = self.data.get_mut("topics_by_wing") else { return };
        for (old, new) in renames {
            let Some(Value::Array(topics)) = wings.shift_remove(old) else { continue };
            let slot = wings.entry(new.clone()).or_insert_with(|| json!([]));
            if let Some(have) = slot.as_array_mut() {
                for topic in topics {
                    if !have.contains(&topic) {
                        have.push(topic);
                    }
                }
            }
        }
    }

    /// Writes the file, unless that would destroy one that could not be read.
    pub fn save(&self) -> Result<PathBuf> {
        match std::fs::read(&self.path) {
            Ok(raw) if parse(&raw).is_none() => {
                bail!("{} is not a JSON object, so it was left as it is", self.path.display())
            }
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                bail!("cannot read {}, so it was left as it is: {e}", self.path.display())
            }
            _ => {}
        }
        write_json(&self.path, &Value::Object(self.data.clone()))?;
        Ok(self.path.clone())
    }
}

fn parse(raw: &[u8]) -> Option<Map<String, Value>> {
    let raw = raw.strip_prefix(b"\xef\xbb\xbf").unwrap_or(raw);
    match serde_json::from_slice(raw).ok()? {
        Value::Object(o) => Some(o),
        _ => None,
    }
}

/// Without repeats in another case, keeping the first spelling.
pub fn unique(names: &[String]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    names.iter().filter(|n| !n.is_empty() && seen.insert(n.to_lowercase())).cloned().collect()
}

/// Writes through a temporary file, so a crash never leaves half a file.
pub fn write_json(path: &Path, value: &Value) -> Result<()> {
    let folder = path.parent().context("the path has no folder")?;
    std::fs::create_dir_all(folder).with_context(|| format!("cannot make {}", folder.display()))?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let temporary = folder.join(format!(".{name}.{}.tmp", std::process::id()));
    let done = std::fs::write(&temporary, serde_json::to_string_pretty(value)? + "\n")
        .and_then(|()| std::fs::rename(&temporary, path));
    if done.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    done.with_context(|| format!("cannot write {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_merge_and_topics_are_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let old =
            r#"{"people": {"Ann": "A"}, "projects": ["Zorb"], "topics_by_wing": {"w": ["old"]}}"#;
        std::fs::write(dir.path().join("known_entities.json"), old).unwrap();
        let mut r = Registry::load(dir.path());
        let names = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        r.merge(
            &[
                ("people", names(&["ann", "Bo"])),
                ("projects", names(&["ZORB", "New"])),
                ("topics", names(&["T1", "t1"])),
            ],
            "w",
        );
        r.save().unwrap();
        let r = Registry::load(dir.path());
        assert_eq!(r.names().into_iter().collect::<Vec<_>>(), ["Ann", "Bo", "New", "T1", "Zorb"]);
        assert_eq!(r.topics(), [("w".to_owned(), names(&["T1"]))]);
    }

    #[test]
    fn a_broken_file_is_not_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("known_entities.json"), "{ half").unwrap();
        assert!(Registry::load(dir.path()).save().is_err());
    }
}
