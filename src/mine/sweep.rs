//! Files every message of Claude Code sessions as a drawer of its own.
//!
//! Mining cuts a session into exchanges. A sweep is the safety net beside it: it picks up where
//! the last one stopped, message by message, and running it again files nothing twice.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};
use serde_json::{Value, json};

use super::transcript::python_json;
use super::{map, project, source};
use crate::encoding;
use crate::palace::Palace;
use crate::store::{Change, NewDrawer, Query};
use crate::text::now_iso;

struct Message {
    session: String,
    uuid: String,
    timestamp: String,
    role: String,
    content: String,
    encoding: &'static str,
}

/// A message's text. Tool calls and results are kept in full.
fn flatten(content: &Value) -> String {
    let json = |v: &Value| python_json(v, false);
    let block = |b: &Value| {
        let kind = b["type"].as_str().unwrap_or("");
        match kind {
            "text" => b["text"].as_str().unwrap_or("").to_owned(),
            "tool_use" => {
                let name = b["name"].as_str().unwrap_or("?");
                format!("[tool_use: {name} input={}]", json(b.get("input").unwrap_or(&json!({}))))
            }
            "tool_result" => {
                format!("[tool_result: {}]", json(b.get("content").unwrap_or(&json!(""))))
            }
            _ => format!("[{kind}: {}]", json(b)),
        }
    };
    match content {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => {
            let parts = blocks.iter().filter(|b| b.is_object()).map(block);
            parts.filter(|p| !p.is_empty()).collect::<Vec<_>>().join("\n")
        }
        Value::Null => String::new(),
        other => python_json(other, false),
    }
}

fn message(line: &str, encoding: &'static str) -> Option<Message> {
    let record: Value = serde_json::from_str(line.trim()).ok()?;
    let known =
        |v: &Value| v.as_str().filter(|r| matches!(*r, "user" | "assistant")).map(str::to_owned);
    let text = |k: &str| record[k].as_str().filter(|v| !v.is_empty()).map(str::to_owned);
    known(&record["type"])?;
    let content = flatten(&record["message"]["content"]);
    if content.trim().is_empty() {
        return None;
    }
    Some(Message {
        session: text("sessionId").or_else(|| text("session_id"))?,
        uuid: text("uuid")?,
        timestamp: text("timestamp")?,
        role: known(&record["message"]["role"])?,
        content,
        encoding,
    })
}

#[derive(Default)]
struct Swept {
    added: usize,
    present: usize,
    skipped: usize,
}

impl Palace {
    async fn sweep_file(&self, path: &Path) -> Result<(Swept, BTreeMap<String, Option<String>>)> {
        let file = path.to_owned();
        let messages: Vec<Message> = tokio::task::spawn_blocking(move || {
            let (raw, _) = source::read_bytes(&file, source::MAX_FILE)?;
            let (text, encoding) = encoding::decode(&raw, None)?;
            anyhow::Ok(text.split('\n').filter_map(|line| message(line, encoding)).collect())
        })
        .await??;
        let name = path.to_string_lossy();
        let mut swept = Swept::default();
        let mut cursors: BTreeMap<String, Option<String>> = BTreeMap::new();
        // A later line with the same id holds the message as it ended up.
        let mut rows: Vec<NewDrawer> = Vec::new();
        let mut places: HashMap<String, usize> = HashMap::new();
        for m in messages {
            if !cursors.contains_key(&m.session) {
                let filter = Query::filter(json!({"session_id": m.session}));
                let found = self.store.group(&["timestamp"], filter.filter).await?;
                let last = found.into_iter().filter_map(|(mut k, _)| k.pop());
                cursors.insert(m.session.clone(), last.filter(|t| !t.is_empty()).max());
            }
            // Messages can share a time, so the last one is looked at again.
            if cursors[&m.session].as_ref().is_some_and(|c| m.timestamp < *c) {
                swept.skipped += 1;
                continue;
            }
            let mut meta = map(json!({
                "session_id": m.session, "timestamp": m.timestamp, "message_uuid": m.uuid,
                "role": m.role, "source_file": name, "filed_at": now_iso(), "ingest_mode": "sweep",
            }));
            source::stamp(&mut meta, path, m.encoding);
            let id = format!("sweep_{}_{}", m.session, m.uuid);
            let document = format!("{}: {}", m.role.to_uppercase(), m.content);
            let row = NewDrawer { id: id.clone(), document, metadata: meta };
            match places.get(&id) {
                Some(i) => rows[*i] = row,
                None => {
                    places.insert(id, rows.len());
                    rows.push(row);
                }
            }
        }
        while !rows.is_empty() {
            let batch: Vec<NewDrawer> = rows.drain(..rows.len().min(64)).collect();
            let ids: Vec<String> = batch.iter().map(|r| r.id.clone()).collect();
            let stored = self.store.get(&ids).await?;
            let stored: HashMap<&str, &str> =
                stored.iter().map(|d| (d.id.as_str(), d.document.as_str())).collect();
            swept.present += stored.len();
            swept.added += batch.len() - stored.len();
            // Text that is already stored keeps its vector and only gets fresh metadata.
            let same = |r: &NewDrawer| stored.get(r.id.as_str()) == Some(&r.document.as_str());
            let (same, new): (Vec<_>, Vec<_>) = batch.into_iter().partition(same);
            let restamp = same.into_iter().map(|r| (r.id, r.metadata)).collect();
            self.file(new, Change { restamp, ..Change::default() }).await?;
        }
        Ok((swept, cursors))
    }

    /// Sweeps one session file, or every `.jsonl` file below a folder.
    pub async fn sweep(&self, from: &str) -> Result<Value> {
        let root = project::resolve(from)?;
        let lock = self.store.mining_lock().await?;
        ensure!(lock.is_some(), "another mine is already running on this palace");
        if root.is_file() {
            let (s, cursors) = self.sweep_file(&root).await?;
            return Ok(json!({
                "success": true, "drawers_added": s.added, "drawers_already_present": s.present,
                "drawers_skipped": s.skipped, "cursor_by_session": cursors,
            }));
        }
        let files: Vec<PathBuf> = ignore::WalkBuilder::new(&root)
            .standard_filters(false)
            .sort_by_file_path(|a, b| a.cmp(b))
            .build()
            .flatten()
            .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
            .map(ignore::DirEntry::into_path)
            .filter(|p| p.extension().is_some_and(|e| e == "jsonl"))
            .collect();
        let (mut total, mut done, mut failures) = (Swept::default(), 0, Vec::new());
        for file in &files {
            match self.sweep_file(file).await {
                Ok((s, _)) => {
                    done += 1;
                    total.added += s.added;
                    total.present += s.present;
                    total.skipped += s.skipped;
                }
                Err(e) => failures.push(json!({"file": file, "error": format!("{e:#}")})),
            }
        }
        Ok(json!({
            "success": failures.is_empty(), "files_attempted": files.len(),
            "files_succeeded": done, "drawers_added": total.added,
            "drawers_already_present": total.present, "drawers_skipped": total.skipped,
            "failures": failures,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_keep_tool_calls() {
        let line = r#"{"type":"assistant","uuid":"u","sessionId":"s","timestamp":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":[{"type":"text","text":"hi"},{"type":"tool_use","name":"Bash","input":{"b":1,"a":"x"}},{"type":"tool_result","content":"ok"}]}}"#;
        let m = message(line, "utf-8").unwrap();
        assert_eq!(
            m.content,
            "hi\n[tool_use: Bash input={\"b\": 1, \"a\": \"x\"}]\n[tool_result: \"ok\"]"
        );
        assert!(message(r#"{"type":"system","uuid":"u"}"#, "utf-8").is_none());
        assert!(message("{broken", "utf-8").is_none());
    }
}
