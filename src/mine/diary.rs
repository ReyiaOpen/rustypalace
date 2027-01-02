//! Files daily notes: Markdown files named by date, with a `## ` heading for each entry.

use std::sync::LazyLock;

use anyhow::{Result, ensure};
use regex::Regex;
use serde_json::{Map, Value, json};

use super::filing::{Producer, Refile};
use super::project::{self, Target};
use super::registry::write_json;
use super::{Busy, map, names, source};
use crate::palace::Palace;
use crate::store::NewDrawer;
use crate::text::{canonical_wing, now_iso, sha256_hex};

const ROOM: &str = "daily";

fn short(text: &str) -> String {
    sha256_hex(text.as_bytes())[..24].to_owned()
}

/// Each heading with the text below it. Text before the first heading is not an entry.
fn entries(text: &str) -> Vec<(&str, String)> {
    static HEADER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?m)^## .+").unwrap());
    let starts: Vec<_> = HEADER.find_iter(text).collect();
    let end = |i: usize| starts.get(i + 1).map_or(text.len(), |m| m.start());
    let entry = |i: usize| {
        let m = &starts[i];
        let (header, body) = (text[m.range()].trim(), text[m.end()..end(i)].trim());
        (header, if body.is_empty() { header.to_owned() } else { format!("{header}\n{body}") })
    };
    (0..starts.len()).map(entry).collect()
}

impl Palace {
    /// Files the days of a diary that are new or changed.
    pub async fn file_diary(&self, folder: &str, wing: &str, force: bool) -> Result<Value> {
        let folder = project::resolve(folder)?;
        ensure!(folder.is_dir(), "{} is not a folder", folder.display());
        let wing = &canonical_wing(wing)?;
        let _lock = self.store.mining_lock().await?.ok_or(Busy)?;
        let settings = &self.store.settings;
        // The same record of finished days as Python MemPalace keeps.
        let key = short(&format!("{}|{}", settings.palace_path(), folder.display()));
        let state_file = settings.state_dir().join(format!("state/diary_ingest_{key}.json"));
        let state = std::fs::read(&state_file).ok().and_then(|r| serde_json::from_slice(&r).ok());
        let mut state: Map<String, Value> = state.unwrap_or_default();

        let mut files: Vec<_> = std::fs::read_dir(&folder)?.flatten().map(|f| f.path()).collect();
        files.retain(|p| p.extension().is_some_and(|e| e == "md"));
        files.sort_unstable();
        let names = names(settings);
        let (mut days, mut unchanged, mut drawers) = (0, 0, 0);
        let mut skipped = Vec::new();
        for path in files {
            let name = path.to_string_lossy().into_owned();
            let file = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            let day = file.get(..10).filter(|d| {
                d.parse::<chrono::NaiveDate>().is_ok() && d.bytes().all(|b| b.is_ascii())
            });
            let Some(day) = day else {
                skipped.push(format!("{file}: the name does not start with a date"));
                continue;
            };
            let read = match source::read(&path, None) {
                Ok(read) => read,
                Err(e) => {
                    skipped.push(format!("{file}: {e:#}"));
                    continue;
                }
            };
            let entries = entries(&read.text);
            if read.text.trim().chars().count() < 50 || entries.is_empty() {
                skipped.push(format!("{file}: has no entries that start with `## `"));
                continue;
            }
            let key = format!("{wing}|{file}");
            let hash = sha256_hex(read.text.as_bytes());
            let known = state.get(&key).is_some_and(|s| s["content_hash"] == hash.as_str());
            if !force && known && !self.store.source_rows(&name).await?.is_empty() {
                unchanged += 1;
                continue;
            }
            let now = now_iso();
            let mut base = map(json!({
                "date": day, "wing": wing, "room": ROOM, "source_file": name,
                "source_session": "daily_diary", "filed_at": now,
            }));
            source::stamp(&mut base, &path, read.encoding);
            let found = names.entities(&read.text);
            if !found.is_empty() {
                base.insert("entities".into(), found.as_str().into());
            }
            let mut rows = Vec::new();
            for (n, (header, text)) in entries.iter().enumerate() {
                let letters: Vec<char> = text.chars().collect();
                for (part, piece) in letters.chunks(self.chunk_size()).enumerate() {
                    let mut meta = base.clone();
                    meta.extend(map(json!({
                        "chunk_index": rows.len(), "entry_index": n, "entry_chunk_index": part,
                        "entry_header_preview": header.chars().take(120).collect::<String>(),
                    })));
                    rows.push(NewDrawer {
                        id: format!(
                            "drawer_diary_v2_{}",
                            short(&format!("{wing}|{day}|{n}|{part}"))
                        ),
                        document: piece.iter().collect(),
                        metadata: meta,
                    });
                }
            }
            let refile = Refile {
                source: &name,
                owner: Producer::Diary,
                mode: None,
                wing: None,
                rows,
                completion: None,
            };
            let filed = self.refile(refile).await?;
            let mut lines = Vec::new();
            for (n, (_, text)) in entries.iter().enumerate() {
                let first = |(_, m): &&(String, Map<String, Value>)| {
                    m["entry_index"] == n && m["entry_chunk_index"] == 0
                };
                let drawers: Vec<_> = filed.rows.iter().filter(first).cloned().collect();
                let target = Target { source: &name, wing, room: ROOM, drawers: &drawers };
                lines.extend(project::closet_lines(text, &names, &target));
            }
            let target = Target { source: &name, wing, room: ROOM, drawers: &filed.rows };
            let extra = map(json!({"date": day, "entities": found}));
            let base = format!("closet_diary_{}", short(&format!("{wing}|{day}")));
            self.replace_closets(&target, &base, lines, extra).await?;
            let done = json!({
                "size": read.text.chars().count(), "content_hash": hash,
                "entry_count": entries.len(), "ingested_at": now,
            });
            state.insert(key, done);
            // Written after each day, so that a long run can be stopped.
            write_json(&state_file, &Value::Object(state.clone()))?;
            days += 1;
            drawers += filed.rows.len();
        }
        Ok(json!({
            "success": true, "wing": wing, "days_filed": days, "days_unchanged": unchanged,
            "drawers_filed": drawers, "skipped": skipped,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_day_is_cut_at_its_headings() {
        let text = "# Monday\nintro\n## 9:00 stand-up\nWe met.\n### detail\nx\n## Lunch\n";
        let found = entries(text);
        assert_eq!(
            found[0],
            ("## 9:00 stand-up", "## 9:00 stand-up\nWe met.\n### detail\nx".into())
        );
        assert_eq!(found[1], ("## Lunch", "## Lunch".into()));
        assert_eq!(found.len(), 2);
    }
}
