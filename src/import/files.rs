//! What MemPalace keeps in files, whatever its drawers are stored in: facts, tunnels, messages
//! and the earlier texts of drawers.

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use rusqlite::Row;
use serde_json::{Map, Value, json};
use tokio::sync::Notify;

use super::{Source, sqlite};
use crate::graph;
use crate::kg::{Entity, Graph, Provenance, Triple};
use crate::local::{Local, blocking};
use crate::logstream::Logstream;
use crate::palace::Palace;
use crate::text::{parse_instant, sha256_hex};

const FACTS: &str = "knowledge_graph.sqlite3";
const MESSAGES: &str = "logstream.sqlite3";
const REVISIONS: &str = "drawer_revisions.jsonl";
const TUNNELS: &str = "tunnels.json";
const NEW_TUNNELS: &str =
    "`rustypalace tunnels propose` suggests new ones between wings whose drawers share names";

/// A column that older versions of MemPalace may not have.
fn text(row: &Row<'_>, name: &str) -> Option<String> {
    row.get::<_, Option<String>>(name).ok().flatten()
}

fn json_text(row: &Row<'_>, name: &str) -> Value {
    let value = serde_json::from_str(text(row, name).as_deref().unwrap_or_default());
    Value::Object(value.unwrap_or_default())
}

type Facts = (Vec<Entity>, Vec<Triple>);

fn read_facts(path: &Path) -> Result<Facts> {
    let at = |row: &Row<'_>, name| parse_instant(&text(row, name)?, name).ok();
    let db = sqlite::open(path)?;
    let mut find = db.prepare("SELECT * FROM entities ORDER BY rowid")?;
    let entities = find.query_map([], |r| {
        Ok(Entity {
            id: r.get("id")?,
            name: r.get("name")?,
            kind: text(r, "type").unwrap_or_else(|| "unknown".into()),
            properties: json_text(r, "properties"),
            created: at(r, "created_at"),
        })
    })?;
    let entities = entities.collect::<Result<_, _>>()?;
    let mut find = db.prepare("SELECT * FROM triples ORDER BY rowid")?;
    let triples = find.query_map([], |r| {
        Ok(Triple {
            id: r.get("id")?,
            subject: r.get("subject")?,
            predicate: r.get("predicate")?,
            object: r.get("object")?,
            from: text(r, "valid_from"),
            to: text(r, "valid_to"),
            confidence: r.get::<_, Option<f64>>("confidence")?.unwrap_or(1.0),
            source: Provenance {
                closet: text(r, "source_closet"),
                file: text(r, "source_file"),
                drawer: text(r, "source_drawer_id"),
            },
            recorded: at(r, "extracted_at"),
        })
    })?;
    let triples = triples.collect::<Result<_, _>>()?;
    Ok((entities, triples))
}

fn read_tunnels(path: &Path) -> Result<Vec<Value>> {
    let text = std::fs::read_to_string(path)?;
    serde_json::from_str(text.trim_start_matches('\u{feff}'))
        .with_context(|| format!("{} is damaged", path.display()))
}

struct Messages {
    artifacts: Vec<Value>,
    events: Vec<Value>,
}

fn read_messages(folder: &Path) -> Result<Messages> {
    let db = sqlite::open(&folder.join(MESSAGES))?;
    // MemPalace numbers messages for syncing since version 3.4. Before that all were its own.
    let replica = std::fs::read(folder.join("replica.json")).ok();
    let replica = replica.and_then(|b| serde_json::from_slice::<Value>(&b).ok());
    let replica = replica.and_then(|v| Some(v["replica_id"].as_str()?.to_owned()));
    let replica = replica.unwrap_or_else(|| {
        format!("rep_{}", &sha256_hex(folder.to_string_lossy().as_bytes())[..32])
    });
    let mut find = db.prepare("SELECT * FROM artifacts ORDER BY rowid")?;
    let artifacts = find.query_map([], |r| {
        Ok(json!({
            "id": text(r, "id"), "kind": text(r, "kind"), "sha256": text(r, "sha256"),
            "content": text(r, "content"), "created_by": text(r, "created_by"),
            "created_at": text(r, "created_at"), "metadata": json_text(r, "metadata_json"),
            "origin_replica": text(r, "origin_replica").unwrap_or_else(|| replica.clone()),
        }))
    })?;
    let artifacts = artifacts.collect::<Result<_, _>>()?;
    let mut linked = db.prepare("SELECT artifact_id FROM event_artifacts WHERE event_id = ?1")?;
    let mut find = db.prepare("SELECT rowid AS number, * FROM events ORDER BY rowid")?;
    let events = find.query_map([], |r| {
        let number: i64 = r.get("number")?;
        let ids = linked.query_map([text(r, "id")], |r| r.get::<_, String>(0))?;
        let ids = ids.collect::<Result<Vec<_>, _>>()?;
        let mut event = json!({
            "metadata": json_text(r, "metadata_json"), "artifact_ids": ids,
            "origin_seq": r.get::<_, Option<i64>>("origin_seq").ok().flatten().unwrap_or(number),
            "origin_replica": text(r, "origin_replica").unwrap_or_else(|| replica.clone()),
            "hlc": text(r, "hlc"),
        });
        for name in [
            "id",
            "type",
            "stream",
            "room",
            "topic",
            "from_agent",
            "to_agent",
            "correlation_id",
            "branch",
            "base_commit",
            "status",
            "body",
            "created_at",
        ] {
            event[name] = text(r, name).into();
        }
        if event["hlc"].is_null() {
            let at = parse_instant(event["created_at"].as_str().unwrap_or_default(), "created_at");
            let ms = at.map_or(0, |at| at.timestamp_millis());
            event["hlc"] = format!("{ms:013}-{:06x}-{replica}", number.min(0xff_ffff)).into();
        }
        Ok(event)
    })?;
    let events = events.collect::<Result<_, _>>()?;
    Ok(Messages { artifacts, events })
}

impl Palace {
    /// The file with the facts of a palace, by the rules of MemPalace: older versions kept those
    /// of the standard palace beside its folder.
    fn facts_of(&self, source: &Source, warnings: &mut Vec<String>) -> Result<Option<PathBuf>> {
        if let Some(path) = &source.options.facts {
            anyhow::ensure!(sqlite::is_database(path), "{} is not a database", path.display());
            return Ok(Some(path.clone()));
        }
        let holds = |path: &Path| -> Result<bool> {
            if !sqlite::is_database(path) {
                return Ok(false);
            }
            let sql = "SELECT EXISTS (SELECT 1 FROM entities)";
            let holds = sqlite::open(path)?.query_row(sql, [], |r| r.get(0));
            holds.with_context(|| format!("cannot read {}", path.display()))
        };
        let own = source.folder.join(FACTS);
        if holds(&own)? {
            return Ok(Some(own));
        }
        let state = self.store.settings.state_dir();
        let beside = state.join(FACTS);
        if !holds(&beside)? {
            return Ok(None);
        }
        if source.folder == state.join("palace") {
            return Ok(Some(beside));
        }
        warnings.push(format!(
            "{0} holds facts that may belong to this palace or to another. To import them, run \
             this again with --facts {0}",
            beside.display()
        ));
        Ok(None)
    }

    async fn import_facts(&self, path: PathBuf, dry_run: bool) -> Result<Value> {
        let from = path.clone();
        let read = tokio::task::spawn_blocking(move || read_facts(&path)).await?;
        let (entities, triples) =
            read.with_context(|| format!("cannot read the facts in {}", from.display()))?;
        let mut out = json!({"from": from, "found": triples.len(), "names": entities.len()});
        if !dry_run {
            out["imported"] = Graph::new(&self.store).restore(&entities, &triples).await?.into();
        }
        Ok(out)
    }

    /// Several palaces can share the file, so this takes the tunnels between wings that are here.
    /// Nobody would miss tunnels until much later, so it warns when there are none to take.
    async fn import_tunnels(
        &self,
        source: &Source,
        out: &mut Value,
        warnings: &mut Vec<String>,
    ) -> Result<()> {
        let path = source.folder.with_file_name(TUNNELS);
        let at = path.display();
        if !path.is_file() {
            // MemPalace kept the tunnels of every palace there before version 3.3.6.
            let old = self.store.settings.state_dir().join(TUNNELS);
            let old = match old.is_file() {
                true => old.display().to_string(),
                false => "the tunnels.json of the old palace".into(),
            };
            warnings.push(format!(
                "no tunnels to import: there is no {at}. If the palace had tunnels, copy {old} to \
                 there and run this again. {NEW_TUNNELS}"
            ));
            return Ok(());
        }
        let all = read_tunnels(&path)?;
        let found = all.len();
        let mut done = json!({"found": found});
        if found == 0 {
            warnings.push(format!("no tunnels to import: {at} has none. {NEW_TUNNELS}"));
        } else if !source.options.dry_run {
            let wings: BTreeSet<String> = self.store.taxonomy().await?.into_keys().collect();
            let here = |end: &Value| end["wing"].as_str().is_some_and(|w| wings.contains(w));
            if !all.iter().any(|t| here(&t["source"]) && here(&t["target"])) {
                warnings.push(format!(
                    "no tunnels were imported: none of the {found} in {at} is between two wings of \
                     this palace. {NEW_TUNNELS}"
                ));
            }
            if let Some(chroma) = &self.store.chroma {
                if path == Path::new(&chroma.local.folder).with_file_name(TUNNELS) {
                    return Ok(());
                }
                done["imported"] = blocking(|| chroma.local.adopt_tunnels(all, &wings))?.into();
            } else {
                let (added, other) = graph::restore_tunnels(&self.store, &all, &wings).await?;
                done["imported"] = added.into();
                if other > 0 {
                    done["for_other_palaces"] = other.into();
                }
            }
        }
        out["tunnels"] = done;
        Ok(())
    }

    async fn import_messages(
        &self,
        folder: PathBuf,
        dry_run: bool,
        warnings: &mut Vec<String>,
    ) -> Result<Value> {
        let read = tokio::task::spawn_blocking(move || read_messages(&folder)).await?;
        let messages = read.context("cannot read logstream.sqlite3")?;
        let found = json!({"found": messages.events.len(), "artifacts": messages.artifacts.len()});
        if dry_run {
            return Ok(found);
        }
        let log = Logstream::new(&self.store, Arc::new(Notify::new()));
        let (mut out, mut imported, mut failed) = (found, 0, Vec::new());
        for artifact in &messages.artifacts {
            if let Err(e) = log.apply_artifact(artifact).await {
                failed.push(format!("{e:#}"));
            }
        }
        for event in &messages.events {
            let origin = event["origin_replica"].as_str().unwrap_or_default();
            match log.apply_event(event, origin).await {
                Ok(new) => imported += usize::from(new),
                Err(e) => failed.push(format!("{e:#}")),
            }
        }
        out["imported"] = imported.into();
        if let Some(first) = failed.first() {
            warnings.push(format!("{} messages were left out: {first}", failed.len()));
        }
        Ok(out)
    }

    async fn import_revisions(
        &self,
        path: &Path,
        dry_run: bool,
        warnings: &mut Vec<String>,
    ) -> Result<Value> {
        let (mut found, mut imported, mut damaged) = (0, 0, 0);
        for line in BufReader::new(std::fs::File::open(path)?).split(b'\n') {
            let line = line?;
            if line.trim_ascii().is_empty() {
                continue;
            }
            let row: Value = serde_json::from_slice(&line).unwrap_or_default();
            let at = row["recorded_at"].as_str().and_then(|t| parse_instant(t, "recorded_at").ok());
            let (Some(id), Some(text), Some(at)) =
                (row["drawer_id"].as_str(), row["content"].as_str(), at)
            else {
                damaged += 1;
                continue;
            };
            found += 1;
            if !dry_run {
                let metadata = row["metadata"].as_object().cloned().unwrap_or_else(Map::new);
                let metadata = Value::Object(metadata);
                imported +=
                    usize::from(self.store.restore_revision(id, text, &metadata, at).await?);
            }
        }
        if damaged > 0 {
            warnings.push(format!("{damaged} lines of {} cannot be read", path.display()));
        }
        Ok(match dry_run {
            true => json!({"found": found}),
            false => json!({"found": found, "imported": imported}),
        })
    }

    /// A palace in Chroma has the same files, so they are copied as they are.
    async fn copy_files(
        &self,
        local: &Local,
        source: &Source,
        out: &mut Value,
        warnings: &mut Vec<String>,
    ) -> Result<()> {
        let dry_run = source.options.dry_run;
        let facts = self.facts_of(source, warnings)?;
        let own = |name: &str| Some(source.folder.join(name)).filter(|path| path.is_file());
        let files = [
            ("facts", FACTS, facts),
            ("messages", MESSAGES, own(MESSAGES)),
            ("earlier_texts", REVISIONS, own(REVISIONS)),
        ];
        for (what, name, from) in files {
            let Some(from) = from else { continue };
            let done = match dry_run {
                true => json!({"from": from}),
                false => {
                    let copied = blocking(|| local.adopt(&from, name))?;
                    if !copied {
                        let theirs = from.display();
                        warnings
                            .push(format!("this palace has its own {name}, so {theirs} stays out"));
                    }
                    json!({"from": from, "copied": copied})
                }
            };
            out[what] = done;
        }
        Ok(())
    }

    pub(super) async fn import_files(
        &self,
        source: &Source,
        out: &mut Value,
        warnings: &mut Vec<String>,
    ) -> Result<()> {
        self.import_tunnels(source, out, warnings).await?;
        if let Some(chroma) = &self.store.chroma {
            return self.copy_files(&chroma.local, source, out, warnings).await;
        }
        let dry_run = source.options.dry_run;
        if let Some(path) = self.facts_of(source, warnings)? {
            out["facts"] = self.import_facts(path, dry_run).await?;
        }
        if sqlite::is_database(&source.folder.join(MESSAGES)) {
            let folder = source.folder.clone();
            out["messages"] = self.import_messages(folder, dry_run, warnings).await?;
        }
        let revisions = source.folder.join(REVISIONS);
        if revisions.is_file() {
            out["earlier_texts"] = self.import_revisions(&revisions, dry_run, warnings).await?;
        }
        Ok(())
    }
}
