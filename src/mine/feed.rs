//! Files the documents that a miner prints, one JSON object a line. `docs/miners.md` describes the
//! format.
//!
//! The miner only fetches. Everything that can lose or repeat drawers happens here: cutting, ids,
//! deleting, and remembering how far the miner got.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::process::Stdio;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::mpsc;

use super::Mode;
use super::refit::{Cutter, Plan, Sent};
use crate::documents::{self, Document};
use crate::encoding::mend;
use crate::palace::Palace;
use crate::store::{Change, Drawer, Query};
use crate::text::{now_iso, sanitize_name, sanitize_wing, sha256_hex};

/// Documents that are compared, embedded and stored together, and how much text they may have.
const BATCH: usize = 64;
const BATCH_BYTES: usize = 2 << 20;
/// The longest line. It is held in memory, and one document is stored in one transaction.
const MAX_LINE: u64 = 16 << 20;
/// A listing that would remove more documents of a wing than this, and more than one in
/// `LARGE_SHARE`, is more likely to be cut short.
const LARGE: usize = 10;
const LARGE_SHARE: usize = 5;
/// How many problems the report names.
const SHOWN: usize = 20;

/// Where the miner finds the checkpoint of its last run.
pub const CHECKPOINT: &str = "RUSTYPALACE_CHECKPOINT";

/// Fields of a drawer that say what it is and where it belongs. RustyPalace sets them itself.
const OWN: &[&str] = &[
    "added_by",
    "chunk_index",
    "chunk_total",
    "entities",
    "extract_mode",
    "filed_at",
    "hall",
    "ingest_mode",
    "is_sentinel",
    "language",
    "last_modified",
    "line_end",
    "line_start",
    "parent_drawer_id",
    "parent_entry_id",
    "room",
    "source_file",
    "symbols",
    "wing",
];

#[derive(Clone, Default)]
pub struct Options {
    pub agent: String,
    /// Stop after this many documents. 0 reads them all.
    pub limit: usize,
    pub dry_run: bool,
    /// Do not give the miner the checkpoint of its last run.
    pub from_start: bool,
    /// Also follow a listing that removes a large part of a wing.
    pub delete_many: bool,
}

// ---------------------------------------------------------------- lines

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct Complete {
    wing: String,
    sources: usize,
}

/// All that a line can have. Which of it belongs together is checked afterwards.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Raw {
    source: Option<String>,
    wing: Option<String>,
    room: Option<String>,
    text: Option<String>,
    version: Option<String>,
    metadata: Option<Map<String, Value>>,
    gone: Option<bool>,
    complete: Option<Complete>,
    checkpoint: Option<String>,
}

#[derive(Debug, PartialEq)]
enum Line {
    Document(Sent),
    Gone(String),
    Complete(Complete),
    Checkpoint(String),
}

fn parse(line: &[u8]) -> Result<Line> {
    let raw: Raw = serde_json::from_slice(line)?;
    let bare = |raw: &Raw| {
        raw.wing.is_none()
            && raw.room.is_none()
            && raw.text.is_none()
            && raw.version.is_none()
            && raw.metadata.is_none()
    };
    match raw {
        Raw { source: None, gone: None, complete: Some(complete), checkpoint: None, .. }
            if bare(&raw) =>
        {
            let wing = sanitize_wing(&complete.wing)?;
            Ok(Line::Complete(Complete { wing, ..complete }))
        }
        Raw { source: None, gone: None, complete: None, checkpoint: Some(ref place), .. }
            if bare(&raw) =>
        {
            ensure!(!place.contains('\0'), "the checkpoint contains null bytes");
            Ok(Line::Checkpoint(place.clone()))
        }
        Raw { source: Some(source), gone, complete: None, checkpoint: None, .. } => {
            ensure!(!source.trim().is_empty(), "source is empty");
            ensure!(!source.contains('\0'), "source contains null bytes");
            if gone == Some(true) {
                ensure!(raw.text.is_none(), "{source} has text and is gone");
                return Ok(Line::Gone(source));
            }
            let document = || {
                let wing = raw.wing.as_deref().context("it has no wing")?;
                let wing = sanitize_wing(wing)?;
                let room = raw.room.as_deref().map(|r| sanitize_name(r, "room")).transpose()?;
                let mut fields = raw.metadata.unwrap_or_default();
                fields.retain(|_, v| !v.is_null());
                for (key, value) in &fields {
                    let own = OWN.contains(&key.as_str()) || key.starts_with(['_', '\0']);
                    ensure!(!own && !key.is_empty(), "metadata cannot set {key:?}");
                    let plain = !value.is_array() && !value.is_object();
                    ensure!(plain, "metadata {key:?} is not a string, a number, true or false");
                }
                let version = raw.version.map(|v| v.replace('\0', ""));
                // No storage can search for a null byte, and no text needs one. UTF-16 that was
                // read with the wrong encoding is full of them.
                let text = raw.text.map(|t| match t.contains('\0') {
                    true => mend(&t).unwrap_or_else(|| t.replace('\0', "")),
                    false => t,
                });
                anyhow::Ok(Sent { source: source.clone(), wing, room, text, version, fields })
            };
            Ok(Line::Document(document().with_context(|| source.clone())?))
        }
        _ => bail!("it is neither a document, nor gone, complete or checkpoint"),
    }
}

/// Reads lines while earlier ones are being filed. What is wrong with a line is sent in its place,
/// and an error that ends the reading comes last.
async fn read(input: impl AsyncRead + Unpin, to: mpsc::Sender<Result<Result<Line, String>>>) {
    let mut input = BufReader::with_capacity(1 << 16, input);
    let mut line = Vec::new();
    for number in 1.. {
        line.clear();
        let found = match (&mut input).take(MAX_LINE + 1).read_until(b'\n', &mut line).await {
            Ok(0) => return,
            Ok(n) if n as u64 > MAX_LINE => {
                Err(anyhow::anyhow!("line {number} is longer than {} MB", MAX_LINE >> 20))
            }
            Ok(_) if line.trim_ascii().is_empty() => continue,
            Ok(_) => Ok(parse(&line).map_err(|e| format!("line {number}: {e:#}"))),
            Err(e) => Err(anyhow::Error::from(e).context("cannot read from the miner")),
        };
        let last = found.is_err();
        if to.send(found).await.is_err() || last {
            return;
        }
    }
}

// ---------------------------------------------------------------- one run

/// What is saved of a miner between two runs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct Progress {
    checkpoint: Option<String>,
    /// Wings that changed and whose names were not compared with others yet.
    unlinked: BTreeSet<String>,
}

#[derive(Default)]
struct Tally {
    read: usize,
    filed: usize,
    matched: usize,
    unchanged: usize,
    gone: usize,
    embedded: usize,
    relabelled: usize,
    deleted: usize,
    bad: usize,
    problems: Vec<String>,
    completed: Vec<Value>,
}

struct Run<'a> {
    palace: &'a Palace,
    name: &'a str,
    o: &'a Options,
    cutter: Arc<Cutter>,
    progress: Progress,
    /// The documents that were listed in each wing.
    listed: HashMap<String, HashSet<String>>,
    tally: Tally,
}

/// A document or the end of one, in the order of the miner.
enum Item {
    Sent(Sent),
    Gone(String),
}

impl Item {
    fn source(&self) -> &str {
        match self {
            Self::Sent(sent) => &sent.source,
            Self::Gone(source) => source,
        }
    }
}

/// Starts a miner and files what it prints. Without a command, the lines come from standard input.
pub async fn mine(palace: &Palace, name: &str, command: &[String], o: Options) -> Result<Value> {
    let Some((program, args)) = command.split_first() else {
        return mine_lines(palace, name, tokio::io::stdin(), o).await;
    };
    let start = |checkpoint: Option<&str>| -> Result<Child> {
        let mut miner = Command::new(program);
        miner.args(args).stdin(Stdio::null()).stdout(Stdio::piped()).kill_on_drop(true);
        match checkpoint {
            Some(place) => miner.env(CHECKPOINT, place),
            None => miner.env_remove(CHECKPOINT),
        };
        miner.spawn().with_context(|| format!("cannot start {program}"))
    };
    run(palace, name, o, |checkpoint| {
        let mut miner = start(checkpoint)?;
        let lines = miner.stdout.take().context("the miner has no output")?;
        Ok((lines, Some(miner)))
    })
    .await
}

/// Files lines that come from somewhere else.
pub async fn mine_lines(
    palace: &Palace,
    name: &str,
    lines: impl AsyncRead + Unpin + Send + 'static,
    o: Options,
) -> Result<Value> {
    run(palace, name, o, |_| Ok((lines, None))).await
}

async fn run<R: AsyncRead + Unpin + Send + 'static>(
    palace: &Palace,
    name: &str,
    o: Options,
    start: impl FnOnce(Option<&str>) -> Result<(R, Option<Child>)>,
) -> Result<Value> {
    super::check_label(name, "miner")?;
    let (store, settings) = (&palace.store, &palace.store.settings);
    let _lock = match o.dry_run {
        true => None,
        false => {
            let lock = store.miner_lock(name).await?;
            Some(lock.with_context(|| format!("the miner {name} is already running"))?)
        }
    };
    let saved = palace.setting(&format!("miner:{name}")).await?;
    let progress: Progress = saved.map(serde_json::from_value).transpose()?.unwrap_or_default();
    let checkpoint = progress.checkpoint.clone().filter(|_| !o.from_start);
    let mut run = Run {
        palace,
        name,
        o: &o,
        cutter: Arc::new(Cutter {
            names: super::names(settings),
            miner: name.to_owned(),
            agent: o.agent.clone(),
            now: now_iso(),
            size: palace.chunk_size(),
            overlap: settings.chunk_overlap as usize,
            split_code: !settings.plain_code,
        }),
        progress,
        listed: HashMap::new(),
        tally: Tally::default(),
    };
    let (input, miner) = start(checkpoint.as_deref())?;
    let (to, mut lines) = mpsc::channel(BATCH);
    let reader = tokio::spawn(read(input, to));
    let all = run.follow(&mut lines).await;
    drop(lines);
    if !matches!(all, Ok(true)) {
        // It may still be waiting for a line that nobody needs.
        reader.abort();
    }
    let ended = match (all?, miner) {
        (true, Some(mut miner)) => Some(miner.wait().await?),
        _ => None,
    };
    let links = run.link().await?;

    let t = run.tally;
    let skipped = t.completed.iter().any(|c| c.get("skipped").is_some());
    let failed = ended.filter(|status| !status.success());
    let mut out = json!({
        "success": t.bad == 0 && !skipped && failed.is_none(), "miner": name,
        "dry_run": o.dry_run, "documents_read": t.read, "documents_filed": t.filed,
        "documents_matched": t.matched, "documents_unchanged": t.unchanged,
        "documents_gone": t.gone, "drawers_embedded": t.embedded,
        "drawers_relabelled": t.relabelled, "drawers_deleted": t.deleted,
        "checkpoint": run.progress.checkpoint,
    });
    if !t.completed.is_empty() {
        out["completed"] = t.completed.into();
    }
    if t.bad > 0 {
        out["lines_failed"] = t.bad.into();
        out["problems"] = json!(t.problems);
    }
    if let Some(status) = failed {
        out["miner_failed"] = status.to_string().into();
    }
    out.as_object_mut().expect("it is an object").extend(links);
    Ok(out)
}

impl Run<'_> {
    /// Files what comes until the end or the limit. Returns whether it was the end.
    async fn follow(
        &mut self,
        lines: &mut mpsc::Receiver<Result<Result<Line, String>>>,
    ) -> Result<bool> {
        let (mut batch, mut bytes) = (Vec::new(), 0);
        while let Some(line) = lines.recv().await {
            let line = match line {
                Ok(line) => line,
                Err(e) => {
                    self.file(batch).await?;
                    return Err(e);
                }
            };
            match line {
                Err(problem) => self.problem(problem),
                Ok(Line::Document(sent)) => {
                    self.tally.read += 1;
                    let listed = self.listed.entry(sent.wing.clone()).or_default();
                    listed.insert(sent.source.clone());
                    bytes += sent.text.as_ref().map_or(0, String::len);
                    batch.push(Item::Sent(sent));
                }
                Ok(Line::Gone(source)) => {
                    for listed in self.listed.values_mut() {
                        listed.remove(&source);
                    }
                    batch.push(Item::Gone(source));
                }
                Ok(Line::Complete(complete)) => {
                    self.file(std::mem::take(&mut batch)).await?;
                    self.complete(complete).await?;
                }
                Ok(Line::Checkpoint(place)) => {
                    self.file(std::mem::take(&mut batch)).await?;
                    // What failed before it has to come again in the next run.
                    if self.tally.bad == 0 {
                        self.save(|p| p.checkpoint = Some(place)).await?;
                    }
                }
            }
            let enough = self.o.limit > 0 && self.tally.read >= self.o.limit;
            if enough || batch.len() >= BATCH || bytes >= BATCH_BYTES {
                self.file(std::mem::take(&mut batch)).await?;
                bytes = 0;
            }
            if enough {
                return Ok(false);
            }
        }
        self.file(batch).await?;
        Ok(true)
    }

    fn problem(&mut self, problem: String) {
        tracing::warn!("{problem}");
        self.tally.bad += 1;
        if self.tally.problems.len() < SHOWN {
            self.tally.problems.push(problem);
        }
    }

    async fn save(&mut self, change: impl FnOnce(&mut Progress)) -> Result<()> {
        let mut next = self.progress.clone();
        change(&mut next);
        if next != self.progress && !self.o.dry_run {
            let value = serde_json::to_value(&next)?;
            self.palace.set_setting(&format!("miner:{}", self.name), value).await?;
            self.progress = next;
        }
        Ok(())
    }

    async fn drawers(&self, sources: &[String]) -> Result<HashMap<String, Vec<Drawer>>> {
        let mut out: HashMap<String, Vec<Drawer>> = HashMap::new();
        if !sources.is_empty() {
            let query = Query::filter(json!({"source_file": {"$in": sources}}));
            for drawer in self.palace.store.list(&query, None, 0, false).await? {
                out.entry(drawer.meta("source_file").to_owned()).or_default().push(drawer);
            }
        }
        Ok(out)
    }

    async fn file(&mut self, batch: Vec<Item>) -> Result<()> {
        // Of two lines for one document, the later one counts.
        let mut seen = HashSet::new();
        let mut batch: Vec<Item> =
            batch.into_iter().rev().filter(|i| seen.insert(i.source().to_owned())).collect();
        batch.reverse();
        if batch.is_empty() {
            return Ok(());
        }
        let store = &self.palace.store;
        let sources: Vec<String> = batch.iter().map(|i| i.source().to_owned()).collect();
        let mut known = documents::load(store, &sources).await?;
        let filter = json!({"source_file": {"$in": sources}});
        let counts = store.group(&["source_file"], Some(filter)).await?;
        let counts: HashMap<String, i64> =
            counts.into_iter().filter_map(|(mut key, n)| Some((key.pop()?, n))).collect();

        let (mut gone, mut changed) = (Vec::new(), Vec::new());
        for item in batch {
            let source = item.source().to_owned();
            let held = counts.get(&source).copied().unwrap_or(0);
            let before = known.remove(&source);
            let sent = match item {
                Item::Gone(_) => {
                    if held > 0 || before.is_some() {
                        gone.push(source);
                    }
                    continue;
                }
                Item::Sent(sent) => sent,
            };
            let whole = before.as_ref().filter(|b| b.drawers == held);
            let Some(text) = &sent.text else {
                let same = whole.is_some_and(|b| {
                    (b.miner == self.name && b.wing == sent.wing)
                        && (sent.version.is_none() || b.version == sent.version)
                });
                match same {
                    true => self.tally.unchanged += 1,
                    false => self.problem(format!(
                        "{source}: it came without text, and this version is not in the palace"
                    )),
                }
                continue;
            };
            let digest = sha256_hex(store.private(text).as_bytes());
            let same = whole.is_some_and(|b| {
                (b.digest == digest && b.miner == self.name && b.version == sent.version)
                    && (b.wing == sent.wing && b.fields == sent.fields)
                    && sent.room.as_ref().is_none_or(|room| *room == b.room)
            });
            match same {
                true => self.tally.unchanged += 1,
                false => changed.push((sent, digest, before, held)),
            }
        }
        self.remove(&gone).await?;
        self.tally.gone += gone.len();
        self.refit(changed).await
    }

    /// Brings the drawers of documents up to date, and then what is remembered of those.
    async fn refit(&mut self, changed: Vec<(Sent, String, Option<Document>, i64)>) -> Result<()> {
        if changed.is_empty() {
            return Ok(());
        }
        let held = changed.iter().filter(|(.., held)| *held > 0);
        let held: Vec<String> = held.map(|(sent, ..)| sent.source.clone()).collect();
        let mut stored = self.drawers(&held).await?;
        let wings: BTreeSet<String> = changed
            .iter()
            .flat_map(|(sent, _, before, _)| [Some(&sent.wing), before.as_ref().map(|b| &b.wing)])
            .flatten()
            .cloned()
            .collect();
        let cutter = self.cutter.clone();
        let plan = move || -> Vec<Plan> {
            let plan = |(sent, digest, before, _): (Sent, String, Option<Document>, i64)| {
                let stored = stored.remove(&sent.source).unwrap_or_default();
                let text = sent.text.as_deref().unwrap_or_default();
                cutter.plan(&sent, text, digest, before.as_ref(), stored)
            };
            changed.into_iter().map(plan).collect()
        };
        let plans = tokio::task::spawn_blocking(plan).await?;

        let (mut rows, mut change) = (Vec::new(), Change::default());
        let (mut next, mut recut) = (Vec::new(), Vec::new());
        for plan in plans {
            match plan.new.is_empty() && plan.delete.is_empty() {
                true => self.tally.matched += 1,
                false => {
                    self.tally.filed += 1;
                    recut.push(plan.document.source.clone());
                }
            }
            self.tally.embedded += plan.new.len();
            self.tally.relabelled += plan.restamp.len();
            self.tally.deleted += plan.delete.len();
            rows.extend(plan.new);
            change.restamp.extend(plan.restamp);
            change.delete.extend(plan.delete);
            next.push(plan.document);
        }
        if self.o.dry_run {
            return Ok(());
        }
        self.save(|p| p.unlinked.extend(wings)).await?;
        let store = &self.palace.store;
        let deleted = change.delete.clone();
        if !rows.is_empty() || !change.restamp.is_empty() || !deleted.is_empty() {
            self.palace.file(rows, change).await?;
        }
        if !deleted.is_empty() {
            store.drop_revisions(&deleted).await?;
        }
        // Only documents that had drawers before can have closets, which name those.
        recut.retain(|source| held.contains(source));
        self.palace.drop_closets(&recut).await?;
        // Last, so that a run that is stopped before this compares these documents again.
        documents::save(store, &next).await
    }

    /// Deletes all drawers of documents, and what is remembered of those.
    async fn remove(&mut self, sources: &[String]) -> Result<()> {
        for sources in sources.chunks(BATCH) {
            let drawers: Vec<Drawer> =
                self.drawers(sources).await?.into_values().flatten().collect();
            self.tally.deleted += drawers.len();
            if self.o.dry_run {
                continue;
            }
            let wings: BTreeSet<String> =
                drawers.iter().map(|d| d.meta("wing").to_owned()).collect();
            self.save(|p| p.unlinked.extend(wings)).await?;
            let store = &self.palace.store;
            let ids: Vec<String> = drawers.into_iter().map(|d| d.id).collect();
            store.delete(&ids).await?;
            store.drop_revisions(&ids).await?;
            self.palace.drop_closets(sources).await?;
            documents::forget(store, sources).await?;
        }
        Ok(())
    }

    /// Removes the documents of a wing that were not listed, if the listing can be trusted.
    async fn complete(&mut self, complete: Complete) -> Result<()> {
        let Complete { wing, sources } = complete;
        let store = &self.palace.store;
        let listed = self.listed.get(&wing).cloned().unwrap_or_default();
        let known = documents::sources(store, self.name, &wing).await?;
        let gone: Vec<String> = known.iter().filter(|s| !listed.contains(*s)).cloned().collect();
        let large = gone.len() > LARGE && gone.len() * LARGE_SHARE > known.len();
        let skipped = if self.tally.bad > 0 {
            Some("a line before this one could not be used".to_owned())
        } else if listed.len() != sources {
            Some(format!("{} documents were listed, and not {sources}", listed.len()))
        } else if sources == 0 && !known.is_empty() && !self.o.delete_many {
            Some("the listing is empty; --delete-many follows it".to_owned())
        } else if large && !self.o.delete_many {
            Some(format!(
                "it would remove {} of {} documents; --delete-many follows it",
                gone.len(),
                known.len()
            ))
        } else {
            None
        };
        let mut out = json!({"wing": wing, "sources": sources});
        match skipped {
            Some(why) => {
                tracing::warn!("nothing was removed from {wing}: {why}");
                out["skipped"] = why.into();
            }
            None => {
                self.remove(&gone).await?;
                self.tally.gone += gone.len();
                out["removed"] = gone.len().into();
                // What other programs filed there is theirs, but can also be left over.
                let filter = json!({"wing": wing});
                let stored = store.group(&["source_file"], Some(filter)).await?;
                let known: HashSet<String> = known.into_iter().chain(listed).collect();
                let other = |key: &[String]| key[0] != "unknown" && !known.contains(&key[0]);
                out["not_from_this_miner"] =
                    stored.iter().filter(|(key, _)| other(key)).count().into();
            }
        }
        self.tally.completed.push(out);
        Ok(())
    }

    /// Finds names that occur together in the wings that changed, and links those to others.
    async fn link(&mut self) -> Result<Map<String, Value>> {
        if self.o.dry_run || self.progress.unlinked.is_empty() {
            return Ok(Map::new());
        }
        let wings = self.progress.unlinked.clone();
        let links = super::connect(self.palace, Mode::Projects, wings.iter()).await?;
        self.save(|p| p.unlinked.clear()).await?;
        Ok(super::map(links))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn problem(line: Value) -> String {
        format!("{:#}", parse(line.to_string().as_bytes()).unwrap_err())
    }

    #[test]
    fn lines_are_told_apart() {
        let of = |line: Value| parse(line.to_string().as_bytes()).unwrap();
        let all = json!({"source": "s", "wing": "wiki:X", "room": "r", "text": "a\0b",
            "version": "1", "metadata": {"trust": "low", "x": null}});
        let Line::Document(sent) = of(all) else { panic!() };
        assert_eq!((sent.text.as_deref(), sent.fields.len()), (Some("ab"), 1));
        assert_eq!(of(json!({"source": "s", "gone": true})), Line::Gone("s".into()));
        assert_eq!(of(json!({"checkpoint": "9"})), Line::Checkpoint("9".into()));
        let complete = Complete { wing: "w".into(), sources: 3 };
        assert_eq!(of(json!({"complete": complete_json()})), Line::Complete(complete));
    }

    fn complete_json() -> Value {
        json!({"wing": "w", "sources": 3})
    }

    #[test]
    fn lines_that_cannot_be_meant_are_refused() {
        assert!(problem(json!({"source": "s", "text": "t"})).contains("no wing"));
        assert!(problem(json!({"source": "s", "wing": "w", "txt": "t"})).contains("txt"));
        assert!(problem(json!({"source": "s", "wing": "../w"})).contains("wing"));
        assert!(problem(json!({"source": "s", "gone": true, "text": "t"})).contains("gone"));
        assert!(problem(json!({"checkpoint": "1", "wing": "w"})).contains("neither"));
        assert!(problem(json!({"complete": complete_json(), "source": "s"})).contains("neither"));
        for (key, value) in [("wing", json!("x")), ("tags", json!(["x"])), ("_sealed", json!(1))] {
            let line = json!({"source": "s", "wing": "w", "metadata": {key: value}});
            assert!(problem(line).contains(key));
        }
    }
}
