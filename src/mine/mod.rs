//! Reads folders, chat transcripts, office documents and media, and files them as drawers.

pub mod closets;
pub mod code;
pub mod convo;
pub mod dates;
pub mod decrypt;
pub mod diary;
pub mod entities;
pub mod feed;
pub mod filing;
pub mod formats;
pub mod general;
pub mod lang;
pub mod media;
pub mod project;
pub mod query;
pub mod refit;
pub mod registry;
pub mod source;
pub mod spell;
pub mod spelling;
pub mod split;
pub mod sweep;
pub mod transcript;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use futures_util::StreamExt;
use serde_json::{Map, Value, json};

use crate::encoding::Encoding;
use crate::graph;
use crate::ocr::{self, Scans};
use crate::palace::Palace;
use crate::store::{Change, NewDrawer, Query};
use crate::text::{
    ID_RECIPE, canonical_wing, chunk_drawer_id, convo_drawer_id, exchange_id, now_iso, registry_id,
    sanitize_name, sha256_hex, wing_slug,
};
use filing::{Mined, NORMALIZE_VERSION, Producer, Refile, chunker_mark};
use lang::Lexicon;
use project::{Config, Names, Scan, Target};
use registry::Registry;
use spell::Speller;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Code, notes and other text files.
    #[default]
    Projects,
    /// Chat transcripts.
    Convos,
    /// PDF, Word, PowerPoint, Excel, RTF and EPUB files. Scanned pages are read as pictures.
    Extract,
    /// Images, audio and video.
    Media,
}

#[derive(Clone, Default)]
pub struct Options {
    pub mode: Mode,
    pub wing: Option<String>,
    /// Use `wing` only for transcripts that are not filed yet.
    pub keep_wing: bool,
    pub agent: String,
    /// Stop after this many new files. 0 reads them all.
    pub limit: usize,
    pub dry_run: bool,
    /// Cut chats by kind of memory instead of by exchange.
    pub general: bool,
    pub include_subagents: bool,
    pub no_gitignore: bool,
    pub include_ignored: Vec<String>,
    /// The drawer that media belongs to.
    pub related_drawer: Option<String>,
    /// Overrides the setting of the same name.
    pub max_chunks: Option<usize>,
    /// For text files that are not in UTF-8, UTF-16 or UTF-32.
    pub encoding: Option<Encoding>,
}

/// Two mines of one palace would replace each other's drawers.
#[derive(Debug)]
pub struct Busy;

impl std::fmt::Display for Busy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("another mine is already running on this palace")
    }
}

impl std::error::Error for Busy {}

#[derive(Default)]
struct Report {
    files: usize,
    unchanged: usize,
    drawers: usize,
    skipped: Vec<String>,
    failed: usize,
    rooms: BTreeMap<String, usize>,
    wings: BTreeMap<String, usize>,
}

/// What every file of one mine needs. Shared with the threads that read files.
struct Shared {
    mode: Mode,
    names: Names,
    speller: Option<Arc<Speller>>,
    config: Config,
    root: PathBuf,
    agent: String,
    general: bool,
    size: usize,
    overlap: usize,
    min: Option<usize>,
    split_code: bool,
    max_chunks: usize,
    encoding: Option<Encoding>,
    scans: Scans,
}

/// What was read from one file.
struct Text {
    content: String,
    mtime: f64,
    encoding: &'static str,
    /// The drawers, when the file is source code, and its language.
    code: Option<(&'static str, Vec<project::Piece>)>,
}

/// One file, cut up and ready to file.
struct Ready {
    rows: Vec<NewDrawer>,
    completion: Option<NewDrawer>,
    /// The file's room, when all of it goes to one.
    room: String,
    content: String,
    /// Why nothing could be read, when that should not be tried again.
    problem: Option<anyhow::Error>,
}

/// Checks the name under which something is saved to be mined again.
fn check_label(name: &str, of: &str) -> Result<()> {
    let plain = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    ensure!(
        !name.is_empty() && name.len() <= 64 && name.chars().all(plain),
        "a {of}'s name may only use letters, digits, _ and - (64 at most)"
    );
    Ok(())
}

/// Loads the languages, the user's confirmed names and the words to ignore.
pub fn names(settings: &crate::config::Settings) -> Names {
    let state = settings.state_dir();
    let lexicon = Lexicon::new(&settings.languages, &lang::ignored_words(&state));
    Names { lexicon, known: Registry::load(&state).phrases() }
}

fn map(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(o) => o,
        _ => Map::new(),
    }
}

impl Shared {
    fn conversation(&self, path: &Path, name: &str, wing: &str) -> Result<Ready> {
        let file = source::read(path, self.encoding)?;
        let mut reading =
            transcript::Reading { correct: self.speller.clone(), ..Default::default() };
        let content = transcript::conversations(path, &file.text, &mut reading)?.join("\n\n");
        let mode = if self.general { "general" } else { "exchange" };
        let mut chunks: Vec<convo::Chunk> = if self.general {
            let found = general::extract(&content, self.size, reading.marked).into_iter();
            found.map(|(text, kind)| convo::Chunk::new(text, kind)).collect()
        } else {
            let found = convo::chunks(&content, self.size, self.min.unwrap_or(30)).into_iter();
            found
                .map(|text| (convo::room(&text), text))
                .map(|(r, t)| convo::Chunk::new(t, r))
                .collect()
        };
        convo::date(&mut chunks, if self.general { &[] } else { &reading.times });

        let filed = now_iso();
        let (mark, version) = chunker_mark(mode);
        let mut stamps = map(json!({
            "source_mtime": file.mtime, "source_fingerprint": file.fingerprint,
        }));
        if !chunks.is_empty() {
            let written = convo::last_written(path, &file.text);
            stamps.insert("authored_at".into(), written.unwrap_or_else(|| filed.clone()).into());
            if !reading.applied.is_empty() {
                let list: Vec<&str> = reading.applied.iter().copied().collect();
                stamps.insert("transforms".into(), list.join(",").into());
            }
            source::stamp(&mut stamps, path, file.encoding);
        }
        let row = |(i, chunk): (usize, convo::Chunk)| {
            let mut meta = map(json!({
                "wing": wing, "room": chunk.room, "hall": project::hall(&chunk.text),
                "source_file": name, "chunk_index": i, "added_by": self.agent, "filed_at": filed,
                "entities": entities::structural(&chunk.text).join(";"),
                "ingest_mode": "convos", "extract_mode": mode,
                "normalize_version": NORMALIZE_VERSION, "id_recipe": ID_RECIPE,
            }));
            meta.insert(mark.into(), version.into());
            meta.extend(stamps.clone());
            if let Some(written) = chunk.written {
                let at = written.unwrap_or_else(|| filed.clone());
                meta.insert("authored_at".into(), at.into());
            }
            let id = convo_drawer_id(wing, &chunk.room, name, mode, i);
            NewDrawer { id, document: chunk.text, metadata: meta }
        };
        let rows = chunks.into_iter().enumerate().map(row).collect();
        // Marks the file as done. It is all that is left of a file without text.
        let mut meta = map(json!({
            "wing": wing, "room": "_registry", "source_file": name, "added_by": self.agent,
            "filed_at": filed, "ingest_mode": "registry", "extract_mode": mode,
            "normalize_version": NORMALIZE_VERSION, "id_recipe": ID_RECIPE,
        }));
        meta.insert(mark.into(), version.into());
        meta.extend(stamps);
        let completion = Some(NewDrawer {
            id: registry_id(name, mode),
            document: format!("[registry] {name}"),
            metadata: meta,
        });
        Ok(Ready { rows, completion, room: String::new(), content, problem: None })
    }

    fn document(&self, path: &Path, name: &str, wing: &str) -> Result<Ready> {
        if self.mode == Mode::Extract {
            return self.office(path, name, wing);
        }
        let file = source::read(path, self.encoding)?;
        let notebook = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ipynb"));
        let content = if notebook {
            let cells = code::notebook(&file.text)?.into_iter().map(|(_, text)| text);
            cells.collect::<Vec<_>>().join("\n\n")
        } else {
            file.text.trim().to_owned()
        };
        let min = self.min.unwrap_or(50);
        ensure!(content.chars().count() >= min, "shorter than {min} characters");
        let code = self.cut(path, &file.text, notebook);
        let text = Text { content, mtime: file.mtime, encoding: file.encoding, code };
        self.pieces(path, name, wing, text)
    }

    /// Cuts source code along its structure. `None` for other text, which is cut by its lines.
    fn cut(
        &self,
        path: &Path,
        text: &str,
        notebook: bool,
    ) -> Option<(&'static str, Vec<project::Piece>)> {
        let min = self.min.unwrap_or(50);
        let cut = code::Cut { size: self.size, overlap: self.overlap, min };
        if notebook {
            return Some(("jupyter", code::split_notebook(&code::notebook(text).ok()?, cut)));
        }
        if !self.split_code {
            return None;
        }
        let language = code::language(path, text)?;
        Some((language, code::split(language, path, text, cut)?))
    }

    /// A document that cannot be read, or has no text, leaves a mark, so that it is not opened
    /// again until it changes.
    fn office(&self, path: &Path, name: &str, wing: &str) -> Result<Ready> {
        let (mut scanned, mut unread) = (0, false);
        let (content, mtime, problem) = match formats::extract(path, &|| self.scans.reader()) {
            Ok(found) => {
                if let Some(e) = found.unread {
                    // Without a mark, the file is tried again the next time.
                    ensure!(!found.text.trim().is_empty(), "{e:#}");
                    tracing::warn!("{name}: {e:#}");
                    unread = true;
                }
                scanned = found.scanned;
                (found.text.trim().to_owned(), found.mtime, None)
            }
            Err(e) => {
                (String::new(), std::fs::metadata(path).map_or(0.0, |m| source::mtime(&m)), Some(e))
            }
        };
        let mut ready = if content.is_empty() {
            Ready { rows: vec![], completion: None, room: "documents".into(), content, problem }
        } else {
            self.pieces(path, name, wing, Text { content, mtime, encoding: "utf-8", code: None })?
        };
        for row in &mut ready.rows {
            if scanned > 0 {
                row.metadata.insert("scanned_pages".into(), scanned.into());
            }
            if unread {
                row.metadata.remove("source_mtime");
            }
        }
        if ready.rows.is_empty() {
            let mut meta = map(json!({
                "wing": wing, "room": "documents", "source_file": name, "chunk_index": -1,
                "added_by": self.agent, "filed_at": now_iso(), "ingest_mode": "extract",
                "extract_mode": "format", "normalize_version": NORMALIZE_VERSION,
                "is_sentinel": true, "source_mtime": mtime,
            }));
            if self.scans.on() {
                meta.insert("ocr_version".into(), ocr::VERSION.into());
            }
            source::stamp(&mut meta, path, "utf-8");
            ready.completion = Some(NewDrawer {
                id: format!("sentinel_{wing}_{}", &sha256_hex(name.as_bytes())[..24]),
                document: "[empty]".into(),
                metadata: meta,
            });
        }
        Ok(ready)
    }

    fn pieces(&self, path: &Path, name: &str, wing: &str, text: Text) -> Result<Ready> {
        let Text { content, mtime, encoding, code } = text;
        let relative = path.strip_prefix(&self.root).unwrap_or(path);
        let room = self.config.room(relative, &content);
        let min = self.min.unwrap_or(50);
        let (language, chunks) = match code {
            Some((language, chunks)) => (Some(language), chunks),
            None => (None, project::chunk(&content, self.size, self.overlap, min)),
        };
        ensure!(
            self.max_chunks == 0 || chunks.len() <= self.max_chunks,
            "makes {} drawers, more than the limit of {}; see --max-chunks-per-file",
            chunks.len(),
            self.max_chunks
        );
        let filed = now_iso();
        let date = dates::of(path, &content, mtime);
        let row = |(i, piece): (usize, project::Piece)| {
            let mut meta = map(json!({
                "wing": wing, "room": room, "source_file": name, "chunk_index": i,
                "added_by": self.agent, "filed_at": filed, "normalize_version": NORMALIZE_VERSION,
                "id_recipe": ID_RECIPE, "source_mtime": mtime,
                "line_start": piece.first, "line_end": piece.last,
                "hall": project::hall(&piece.text),
            }));
            if self.mode == Mode::Extract {
                meta.insert("ingest_mode".into(), "extract".into());
                meta.insert("extract_mode".into(), "format".into());
            }
            if let Some((day, from)) = &date {
                meta.insert("content_date".into(), day.as_str().into());
                meta.insert("content_date_source".into(), (*from).into());
            }
            source::stamp(&mut meta, path, encoding);
            if let Some(language) = language {
                meta.insert("language".into(), language.into());
            }
            if !piece.symbols.is_empty() {
                meta.insert("symbols".into(), piece.symbols.join(";").into());
            }
            let entities = self.names.entities(&piece.text);
            if !entities.is_empty() {
                meta.insert("entities".into(), entities.into());
            }
            let id = chunk_drawer_id(wing, &room, name, i);
            NewDrawer { id, document: piece.text, metadata: meta }
        };
        let rows = chunks.into_iter().enumerate().map(row).collect();
        Ok(Ready { rows, completion: None, room, content, problem: None })
    }
}

/// How many files are read, embedded and stored side by side.
const FILES_AT_ONCE: usize = 8;

/// What became of one file.
enum Outcome {
    Unchanged,
    Skipped(String),
    Failed(String),
    Filed { wing: String, count: usize, rooms: Vec<(String, usize)> },
}

/// Mines a folder, or one transcript. Files that did not change are left alone.
pub async fn mine(palace: &Palace, from: &str, o: Options) -> Result<Value> {
    if o.mode == Mode::Media {
        return media::mine(palace, from, o).await;
    }
    let root = project::resolve(from)?;
    ensure!(o.mode == Mode::Convos || root.is_dir(), "{from} is not a folder");
    let (store, settings) = (&palace.store, &palace.store.settings);
    let _lock = match o.dry_run {
        true => None,
        false => {
            let lock = store.mining_lock().await?;
            if lock.is_none() {
                return Err(Busy.into());
            }
            lock
        }
    };
    let config = match o.mode {
        Mode::Convos => Config::default(),
        // Documents are often in folders that are not projects.
        Mode::Extract | Mode::Media => Config::load(&root).unwrap_or_default(),
        Mode::Projects => Config::load(&root)?,
    };
    let folder = wing_slug(&root.file_name().unwrap_or_default().to_string_lossy());
    let wing = match o.wing.as_deref().filter(|w| !w.trim().is_empty()) {
        Some(wing) => canonical_wing(wing)?,
        None => match o.mode {
            Mode::Convos => convo::default_wing(&root),
            Mode::Extract | Mode::Media => folder,
            Mode::Projects => config.wing.clone(),
        },
    };
    ensure!(!wing.is_empty(), "cannot name a wing after {}; pass one", root.display());

    let speller = settings.spellcheck.then(|| {
        let known = Registry::load(&settings.state_dir()).names();
        Arc::new(Speller::new(known.iter().map(|n| n.to_lowercase()).collect()))
    });
    let mut report = Report::default();
    let scan = Scan {
        no_gitignore: o.no_gitignore,
        include: o.include_ignored.clone(),
        exclude: config.exclude.clone(),
    };
    let shared = Arc::new(Shared {
        mode: o.mode,
        names: names(settings),
        speller,
        config,
        root: root.clone(),
        agent: o.agent.clone(),
        general: o.general,
        size: palace.chunk_size(),
        overlap: settings.chunk_overlap as usize,
        min: settings.min_chunk_size.map(|n| n as usize),
        split_code: !settings.plain_code,
        max_chunks: o.max_chunks.unwrap_or(settings.max_chunks_per_file),
        encoding: o.encoding,
        scans: Scans::new(settings),
    });
    let (mode, subagents) = (o.mode, o.include_subagents);
    let (files, skipped) = tokio::task::spawn_blocking(move || {
        let mut skipped = Vec::new();
        let files = match mode {
            Mode::Convos => convo::scan(&root, subagents, &mut skipped),
            Mode::Projects => project::scan(&root, &scan, &mut skipped),
            Mode::Extract | Mode::Media => {
                project::walk(&root, &scan, &formats::is_document, &mut skipped)
            }
        };
        (files, skipped)
    })
    .await?;
    report.skipped = skipped;

    let sources: Vec<String> = files.iter().map(|f| f.to_string_lossy().into_owned()).collect();
    let (owner, extract) = match mode {
        Mode::Projects => (Producer::Project, None),
        Mode::Extract | Mode::Media => (Producer::Format, Some("format")),
        Mode::Convos if o.general => (Producer::Convo, Some("general")),
        Mode::Convos => (Producer::Convo, Some("exchange")),
    };
    let mined = Mined::read(store, &sources, owner, extract, !settings.no_ocr, o.encoding).await?;
    let sticky = o.keep_wing || o.wing.as_deref().is_none_or(|w| w.trim().is_empty());
    // Files are read and filed side by side, so that the model gets text of several at once. With
    // a limit they go one by one, because only filed ones count.
    let connections = settings.pool_max.saturating_sub(1).max(1);
    let width = if o.limit > 0 { 1 } else { FILES_AT_ONCE.min(connections) };
    let (default_wing, o, mined, shared) = (&wing, &o, &mined, &shared);
    let (files, sources) = (&files, &sources);
    let done = (0..files.len()).map(|i| async move {
        let (path, name) = (&files[i], &sources[i]);
        // A transcript that is already filed, or was moved, stays in its wing.
        let filed = mined.wing(name).filter(|_| sticky && mode == Mode::Convos);
        let wing = filed.unwrap_or(default_wing).to_owned();
        let same = match std::fs::metadata(path) {
            Ok(m) if mode == Mode::Convos => {
                mined.has_fingerprint(name, &wing, &source::fingerprint(&m))
            }
            Ok(m) => mined.has_mtime(name, source::mtime(&m)),
            Err(_) => false,
        };
        if same {
            return Ok(Outcome::Unchanged);
        }
        let task = (shared.clone(), path.clone(), name.clone(), wing.clone());
        let ready = tokio::task::spawn_blocking(move || {
            let (shared, path, name, wing) = task;
            match shared.mode {
                Mode::Convos => shared.conversation(&path, &name, &wing),
                _ => shared.document(&path, &name, &wing),
            }
        })
        .await?;
        let ready = match ready {
            Ok(ready) => ready,
            Err(e) => return Ok(Outcome::Skipped(format!("{name}: {e:#}"))),
        };
        if ready.rows.is_empty() && ready.completion.is_none() {
            return Ok(Outcome::Skipped(format!("{name}: holds no text")));
        }
        let count = ready.rows.len();
        let problem = ready.problem.as_ref().map(|e| format!("{e:#}"));
        let rooms = project::tally(ready.rows.iter().filter_map(|r| r.metadata["room"].as_str()));
        let rooms: Vec<_> = rooms.into_iter().map(|(r, n)| (r.to_owned(), n)).collect();
        if !o.dry_run
            && let Err(e) = store_file(palace, shared, name, &wing, owner, extract, ready).await
        {
            // A broken file must not stop the others, but a broken database should.
            store
                .count(&Query::default())
                .await
                .with_context(|| format!("filing {name}: {e:#}"))?;
            return Ok(Outcome::Failed(format!("{name}: {e:#}")));
        }
        if count == 0 {
            let empty =
                if mode == Mode::Convos { "no conversation found" } else { "holds no text" };
            let why = problem.unwrap_or_else(|| empty.into());
            return Ok(Outcome::Skipped(format!("{name}: {why}")));
        }
        anyhow::Ok(Outcome::Filed { wing, count, rooms })
    });
    let mut done = std::pin::pin!(futures_util::stream::iter(done).buffered(width));
    while o.limit == 0 || report.files < o.limit {
        let Some(outcome) = done.next().await else { break };
        match outcome? {
            Outcome::Unchanged => report.unchanged += 1,
            Outcome::Skipped(why) => report.skipped.push(why),
            Outcome::Failed(why) => {
                report.failed += 1;
                report.skipped.push(why);
            }
            Outcome::Filed { wing, count, rooms } => {
                report.files += 1;
                report.drawers += count;
                *report.wings.entry(wing).or_default() += count;
                for (room, n) in rooms {
                    *report.rooms.entry(room).or_default() += n;
                }
            }
        }
    }

    let mut links = json!({});
    if !o.dry_run && report.files > 0 {
        links = connect(palace, mode, report.wings.keys()).await?;
    }
    let more = report.skipped.len().saturating_sub(20);
    report.skipped.truncate(20);
    let mode = match mode {
        Mode::Projects => "projects",
        Mode::Convos => "convos",
        Mode::Extract | Mode::Media => "extract",
    };
    let mut out = json!({
        "success": report.failed == 0, "wing": wing, "mode": mode, "dry_run": o.dry_run,
        "files_filed": report.files, "files_unchanged": report.unchanged,
        "files_failed": report.failed, "drawers_filed": report.drawers, "rooms": report.rooms,
        "skipped": report.skipped, "more_skipped": more,
    });
    if report.files > 0 && !o.dry_run {
        out["embedding"] = palace.embedding();
    }
    if report.wings.keys().any(|w| *w != wing) {
        out["wings"] = json!(report.wings);
    }
    if let (Value::Object(out), Value::Object(links)) = (&mut out, links) {
        out.extend(links);
    }
    Ok(out)
}

async fn store_file(
    palace: &Palace,
    shared: &Shared,
    name: &str,
    wing: &str,
    owner: Producer,
    mode: Option<&str>,
    mut ready: Ready,
) -> Result<()> {
    let convo = owner == Producer::Convo;
    if ready.problem.is_some() {
        // What was read from an earlier version of the file is better than nothing.
        return palace.file(ready.completion.into_iter().collect(), Change::default()).await;
    }
    if convo {
        // A drawer whose wing was changed keeps the id it had, so that it is not filed twice.
        let mut kept: HashMap<(String, i64), BTreeSet<String>> = HashMap::new();
        for d in palace.store.source_rows(name).await? {
            let own = d.meta("wing") == wing
                && d.meta("ingest_mode") == "convos"
                && Some(d.meta("extract_mode")) == mode
                && d.metadata.get("id_recipe") == Some(&json!(ID_RECIPE));
            if own {
                let key = (d.meta("room").to_owned(), d.chunk_index());
                kept.entry(key).or_default().insert(d.id);
            }
        }
        for row in &mut ready.rows {
            let room = row.metadata["room"].as_str().unwrap_or_default().to_owned();
            let key = (room, row.metadata["chunk_index"].as_i64().unwrap_or(0));
            if let Some(ids) = kept.get(&key).filter(|ids| !ids.contains(&row.id)) {
                row.id = ids.first().expect("a stored key has an id").clone();
            }
        }
    }
    let filed = palace
        .refile(Refile {
            source: name,
            owner,
            mode,
            wing: convo.then_some(wing),
            rows: ready.rows,
            completion: ready.completion,
        })
        .await?;
    if owner == Producer::Project {
        let room = ready.room.as_str();
        let target = Target { source: name, wing, room, drawers: &filed.rows };
        let lines = project::closet_lines(&ready.content, &shared.names, &target);
        let extra = map(json!({"entities": shared.names.entities(&ready.content)}));
        let base = project::closet_base(wing, room, name);
        palace.replace_closets(&target, &base, lines, extra).await?;
    }
    Ok(())
}

/// Finds names that occur together, and links wings that share names or topics.
async fn connect(
    palace: &Palace,
    mode: Mode,
    wings: impl Iterator<Item = &String> + Clone,
) -> Result<Value> {
    let (store, settings) = (&palace.store, &palace.store.settings);
    let (mut hallways, mut topics, mut entities) = (0, 0, 0);
    let mut out = Map::new();
    let known = Registry::load(&settings.state_dir()).topics();
    let names = names(settings);
    for wing in wings.clone() {
        let size = store.count(&Query::filter(json!({"wing": wing}))).await?;
        if mode != Mode::Extract {
            if settings.hallway_max_drawers > 0 && size > settings.hallway_max_drawers {
                let note = format!(
                    "{wing} has {size} drawers, so its hallways were not rebuilt; \
                     see --hallway-max-drawers"
                );
                out.insert("hallways_skipped".into(), note.into());
            } else {
                hallways += graph::rebuild_hallways(store, wing, &names).await?;
            }
        }
        if mode != Mode::Convos {
            topics +=
                graph::link_topics(store, wing, &known, settings.topic_tunnel_min_count).await?;
        }
    }
    if mode == Mode::Projects {
        // Once for all wings, because this reads the hallways of the whole palace.
        let shared = graph::shared_entities(store).await?;
        let wings: Vec<&str> = wings.map(String::as_str).collect();
        entities = graph::link_entities(store, &wings, &shared).await?;
    }
    out.insert("hallways".into(), hallways.into());
    out.insert("topic_tunnels".into(), topics.into());
    out.insert("entity_tunnels".into(), entities.into());
    Ok(out.into())
}

/// One exchange of a conversation that is still going on.
pub struct Exchange<'a> {
    pub wing: &'a str,
    pub room: &'a str,
    pub text: &'a str,
    pub source: &'a str,
    pub agent: &'a str,
    pub authored_at: Option<&'a str>,
    /// Added to the drawer. It cannot replace the fields every drawer has.
    pub extra: Map<String, Value>,
}

impl Palace {
    /// Files one exchange with the metadata mining gives it. A wing or room that is not valid
    /// falls back to a general one, because losing what was said would be worse.
    pub async fn file_exchange(&self, e: Exchange<'_>) -> Result<Option<String>> {
        let text = e.text.trim();
        if text.is_empty() {
            return Ok(None);
        }
        let or = |value: &str, field: &str, other: &str| {
            sanitize_name(value, field).unwrap_or_else(|error| {
                tracing::warn!("{error:#}; filing under {other}");
                other.to_owned()
            })
        };
        let (wing, room) =
            (or(e.wing, "wing", "wing_general"), or(e.room, "room", "conversations"));
        let filed = now_iso();
        let id = exchange_id(&wing, &room, e.source, &filed, &self.store.private(text));
        let (mark, version) = chunker_mark("exchange");
        let mut meta = map(json!({
            "wing": wing, "room": room, "hall": project::hall(text), "source_file": e.source,
            "chunk_index": 0, "added_by": e.agent, "filed_at": filed,
            "entities": entities::structural(text).join(";"),
            "authored_at": e.authored_at.unwrap_or(&filed), "ingest_mode": "convos",
            "extract_mode": "exchange", "normalize_version": NORMALIZE_VERSION,
            "id_recipe": ID_RECIPE,
        }));
        meta.insert(mark.into(), version.into());
        source::stamp(&mut meta, Path::new(e.source), "utf-8");
        for (key, value) in e.extra {
            meta.entry(key).or_insert(value);
        }
        let row = NewDrawer { id: id.clone(), document: text.to_owned(), metadata: meta };
        self.file(vec![row], Change::default()).await?;
        Ok(Some(id))
    }
}

/// Finds drawers mined from files that are gone or now ignored. Deletes them on request.
/// Transcripts are left alone: chat tools delete old ones, and the palace is meant to outlive them.
pub async fn sync(
    palace: &Palace,
    project: Option<&str>,
    wing: Option<&str>,
    apply: bool,
) -> Result<Value> {
    ensure!(!apply || project.is_some(), "applying a sync needs project_dir");
    let root = match project {
        // A missing folder is more likely an unmounted disk than a deleted project.
        Some(p) => Some(project::resolve(p)?),
        None => None,
    };
    let mut filter = Map::new();
    filter.insert("source_file".into(), json!({"$gt": ""}));
    filter.insert("ingest_mode".into(), json!({"$nin": ["convos", "registry", "sweep"]}));
    if let Some(wing) = palace.store.wing(wing).await? {
        filter.insert("wing".into(), wing.filter());
    }
    let filter = Value::Object(filter);
    let sources = palace.store.group(&["source_file"], Some(filter.clone())).await?;
    let kept: Option<BTreeSet<PathBuf>> = match root.clone() {
        Some(r) => Some(
            tokio::task::spawn_blocking(move || {
                let exclude = Config::load(&r).unwrap_or_default().exclude;
                let scan = Scan { exclude, ..Scan::default() };
                project::walk(&r, &scan, &|_| true, &mut vec![]).into_iter().collect()
            })
            .await?,
        ),
        None => None,
    };
    let (mut kept_drawers, mut missing, mut gitignored, mut out_of_scope) = (0, 0, 0, 0);
    let mut doomed: BTreeMap<String, i64> = BTreeMap::new();
    for (key, n) in sources {
        let name = key.into_iter().next().unwrap_or_default();
        let path = PathBuf::from(&name);
        if !path.is_absolute() || root.as_ref().is_some_and(|r| !path.starts_with(r)) {
            out_of_scope += n;
            continue;
        }
        if !path.exists() {
            missing += n;
        } else if kept.as_ref().is_some_and(|k| !k.contains(&path)) {
            gitignored += n;
        } else {
            kept_drawers += n;
            continue;
        }
        doomed.insert(name, n);
    }
    let mut removed = 0;
    if apply {
        let doomed: Vec<String> = doomed.keys().cloned().collect();
        let query = Query::filter(json!({"$and": [filter, {"source_file": {"$in": doomed}}]}));
        let rows = palace.store.list(&query, None, 0, false).await?;
        let ids: Vec<String> = rows.into_iter().map(|d| d.id).collect();
        removed = palace.store.delete(&ids).await?;
        palace.drop_closets(&doomed).await?;
    }
    Ok(json!({
        "success": true, "dry_run": !apply, "kept": kept_drawers, "missing": missing,
        "gitignored": gitignored, "out_of_scope": out_of_scope, "removed_drawers": removed,
        "by_source": doomed,
    }))
}

/// Refuses early when a value from a command or a tool is not one of the known words.
pub fn parse_mode(value: Option<&str>) -> Result<Mode> {
    Ok(match value {
        None | Some("projects") => Mode::Projects,
        Some("convos") => Mode::Convos,
        Some("extract") => Mode::Extract,
        Some("media") => Mode::Media,
        Some(other) => bail!("mode must be projects, convos, extract or media, not {other:?}"),
    })
}
