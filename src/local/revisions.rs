//! The earlier texts of drawers, one line for each, in MemPalace's own file.

use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use serde_json::{Map, Value, json};

use super::lock::FileLock;
use super::{Local, replace};
use crate::text::now_iso;

impl Local {
    fn revisions(&self) -> PathBuf {
        self.folder.join("drawer_revisions.jsonl")
    }

    /// Adds earlier texts. They are on the disk when this returns, before anything replaces them.
    pub fn keep_revisions(&self, texts: &[(String, String, Map<String, Value>)]) -> Result<()> {
        if texts.is_empty() {
            return Ok(());
        }
        let mut lines = String::new();
        for (id, content, metadata) in texts {
            let line = json!({
                "revision_id": hex::encode(rand::random::<[u8; 16]>()), "drawer_id": id,
                "content": content, "metadata": metadata, "recorded_at": now_iso(),
            });
            lines += &format!("{line}\n");
        }
        std::fs::create_dir_all(&self.folder)?;
        let path = self.revisions();
        let _lock = FileLock::wait(&path, &self.state)?;
        let mut options = OpenOptions::new();
        options.read(true).append(true).create(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file =
            options.open(&path).with_context(|| format!("cannot open {}", path.display()))?;
        if file.metadata()?.len() > 0 {
            let mut last = [0];
            file.seek(SeekFrom::End(-1))?;
            file.read_exact(&mut last)?;
            if last != *b"\n" {
                // A program stopped while it wrote the last line.
                lines.insert(0, '\n');
            }
        }
        file.write_all(lines.as_bytes())?;
        file.sync_all()?;
        Ok(())
    }

    /// Deletes the earlier texts of deleted drawers. Those that a mine left stay, as in MemPalace:
    /// their ids name a place in a file, which other drawers take over.
    pub fn drop_revisions(&self, ids: &[String]) -> Result<u64> {
        let path = self.revisions();
        if ids.is_empty() || !path.is_file() {
            return Ok(0);
        }
        let _lock = FileLock::wait(&path, &self.state)?;
        let text = std::fs::read(&path)?;
        let ids: HashSet<&str> = ids.iter().map(String::as_str).collect();
        let (mut kept, mut dropped) = (Vec::new(), 0);
        for line in text.split(|b| *b == b'\n').filter(|l| !l.trim_ascii().is_empty()) {
            let Ok(row) = serde_json::from_slice::<Value>(line) else { continue };
            let reason = row["metadata"]["revision_reason"].as_str().unwrap_or_default();
            let mined = ["remine_overwrite", "remine_prune"].contains(&reason);
            if !mined && row["drawer_id"].as_str().is_some_and(|id| ids.contains(id)) {
                dropped += 1;
            } else {
                kept.extend_from_slice(line);
                kept.push(b'\n');
            }
        }
        match (dropped, kept.is_empty()) {
            (0, _) => {}
            (_, true) => std::fs::remove_file(&path)?,
            _ => replace(&path, &kept)?,
        }
        Ok(dropped)
    }
}
