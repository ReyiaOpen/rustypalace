//! Moves a palace of Python MemPalace into PostgreSQL, whatever it is stored in, or into a new one
//! in Chroma. Nothing is mined again: drawers keep their ids, metadata and times, and their vectors when the model is the same.
//! The old palace is only read.

mod files;
mod lite;
mod remote;
pub(crate) mod sqlite;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use clap::ValueEnum;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::config::{EmbedderKind, Settings};
use crate::embed::Embedder;
use crate::local::{Local, MODELS, holds_chroma};
use crate::mine::Busy;
use crate::palace::Palace;
use crate::store::{Change, NewDrawer, Store};
use crate::text::decode_record;

/// How MemPalace stored a palace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Format {
    /// Chroma, which MemPalace uses unless told otherwise.
    Chroma,
    /// One SQLite file, which MemPalace calls sqlite_exact or rust_exact.
    Sqlite,
    Qdrant,
    /// A Milvus server, Zilliz Cloud, or Milvus Lite in the palace folder.
    Milvus,
    /// PostgreSQL. RustyPalace uses the same tables, so only the files beside them are imported.
    Postgres,
}

#[derive(Clone, Debug, Default, clap::Args)]
pub struct Options {
    /// Folder of the palace that MemPalace made (default: the folder of --palace).
    pub from: Option<PathBuf>,
    /// What the old palace is stored in. Needed only if its folder holds more than one.
    #[arg(long, value_enum)]
    pub format: Option<Format>,
    /// Address of the Qdrant or Milvus server, if it is not the one the palace names.
    #[arg(long)]
    pub url: Option<String>,
    /// Key of that server (default: MEMPALACE_QDRANT_API_KEY or MEMPALACE_MILVUS_TOKEN).
    #[arg(long, env = "RUSTYPALACE_IMPORT_KEY", hide_env_values = true)]
    pub key: Option<String>,
    /// The knowledge graph to import, if it is not in or beside the palace folder.
    #[arg(long)]
    pub facts: Option<PathBuf>,
    /// Replace drawers that are already here. Without this they are left alone.
    #[arg(long)]
    pub replace: bool,
    /// Count what there is, and import nothing.
    #[arg(long)]
    pub dry_run: bool,
}

/// One drawer as it was stored.
#[derive(Debug, Default)]
struct Record {
    id: String,
    document: String,
    metadata: Map<String, Value>,
    vector: Option<Vec<f32>>,
}

/// Where a reader puts what it finds. It waits while the database is behind.
pub(crate) struct Out {
    batch: Vec<Record>,
    to: mpsc::Sender<Vec<Record>>,
}

const BATCH: usize = 256;

impl Out {
    fn full(&mut self, record: Record) -> Option<Vec<Record>> {
        self.batch.push(record);
        (self.batch.len() >= BATCH).then(|| std::mem::take(&mut self.batch))
    }

    /// For readers on a thread of their own.
    fn push(&mut self, record: Record) -> Result<()> {
        match self.full(record) {
            Some(batch) => self.to.blocking_send(batch).map_err(|_| anyhow!("the import stopped")),
            None => Ok(()),
        }
    }

    async fn send(&mut self, record: Record) -> Result<()> {
        match self.full(record) {
            Some(batch) => self.to.send(batch).await.map_err(|_| anyhow!("the import stopped")),
            None => Ok(()),
        }
    }
}

enum Kind {
    Chroma,
    Exact,
    Lite(lite::Lite),
    Qdrant(remote::Server),
    Milvus(remote::Server),
    Postgres,
}

/// A palace that Python MemPalace made.
pub struct Source {
    folder: PathBuf,
    kind: Kind,
    options: Options,
}

fn formats(folder: &Path) -> Vec<Format> {
    let has = |name: &str| folder.join(name).exists();
    let database = |name: &str| sqlite::is_database(&folder.join(name));
    let checks = [
        (Format::Chroma, database(sqlite::CHROMA)),
        (Format::Sqlite, database(sqlite::EXACT)),
        (Format::Qdrant, has("qdrant_backend.json")),
        (Format::Milvus, has("milvus_backend.json") || has("milvus.db")),
        (Format::Postgres, has("pgvector_backend.json")),
    ];
    checks.into_iter().filter(|(_, found)| *found).map(|(format, _)| format).collect()
}

/// Whether Python MemPalace keeps drawers in this folder, or on a server that the folder names.
pub fn holds_python_palace(folder: &Path) -> bool {
    formats(folder).iter().any(|f| *f != Format::Postgres)
}

/// A key as MemPalace takes it: from the environment, or from a file the environment names.
fn secret(name: &str) -> Result<Option<String>> {
    if let Some(path) = std::env::var_os(format!("{name}_FILE")).filter(|p| !p.is_empty()) {
        let text = std::fs::read_to_string(&path);
        let text = text.with_context(|| format!("cannot read the file in {name}_FILE"))?;
        return Ok(Some(text.trim_end_matches(['\r', '\n']).to_owned()));
    }
    Ok(std::env::var(name).ok().filter(|key| !key.trim().is_empty()))
}

impl Source {
    pub fn find(settings: &Settings, options: &Options) -> Result<Self> {
        let folder = options.from.clone().unwrap_or_else(|| settings.palace_path().into());
        let folder = match (folder.strip_prefix("~"), dirs::home_dir()) {
            (Ok(rest), Some(home)) => home.join(rest),
            _ => std::path::absolute(&folder)?,
        };
        let at = folder.display();
        let found = formats(&folder);
        let format = match (options.format, &found[..]) {
            (Some(format), _) if found.contains(&format) => format,
            (Some(_), _) => bail!("{at} holds no palace in that format"),
            (None, [one]) => *one,
            (None, []) => bail!(
                "{at} holds no palace of MemPalace. Name its folder, which is \
                 ~/.mempalace/palace unless MemPalace was told otherwise"
            ),
            (None, several) => bail!("{at} holds palaces in {several:?}; pick one with --format"),
        };
        let marker = |name: &str, part: &str| -> Result<Value> {
            let path = folder.join(name);
            let bytes =
                std::fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
            Ok(serde_json::from_slice::<Value>(&bytes)?[part].take())
        };
        let server = |marker: &Value, address: &str, key: &str| {
            let given = options.url.as_deref();
            let url = given.or(marker[address].as_str()).context("the palace names no server")?;
            let prefix = marker["remote_prefix"].as_str().context("the palace names no table")?;
            let key = match &options.key {
                Some(key) => Some(key.clone()),
                None => secret(key)?,
            };
            remote::Server::new(url, key, prefix, marker["db_name"].as_str())
        };
        let kind = match format {
            Format::Chroma => Kind::Chroma,
            Format::Sqlite => Kind::Exact,
            Format::Postgres => Kind::Postgres,
            Format::Qdrant => {
                let marker = marker("qdrant_backend.json", "qdrant")?;
                Kind::Qdrant(server(&marker, "url", "MEMPALACE_QDRANT_API_KEY")?)
            }
            Format::Milvus => {
                let marker = match folder.join("milvus_backend.json").exists() {
                    true => marker("milvus_backend.json", "milvus")?,
                    false => Value::Null,
                };
                let uri = options.url.as_deref().or(marker["uri"].as_str()).unwrap_or_default();
                if uri.contains("://") {
                    Kind::Milvus(server(&marker, "uri", "MEMPALACE_MILVUS_TOKEN")?)
                } else {
                    // The palace may have been moved since the marker was written.
                    let here = folder.join("milvus.db");
                    let root = if here.exists() { here } else { PathBuf::from(uri) };
                    ensure!(
                        root.is_dir(),
                        "{} is from Milvus Lite 2; open the palace once with a current MemPalace",
                        root.display()
                    );
                    let root = match marker["db_name"].as_str() {
                        None | Some("" | "default") => root,
                        Some(name) => root.join("databases").join(name),
                    };
                    let prefix = marker["namespace"].as_str().and(marker["remote_prefix"].as_str());
                    let prefix = prefix.map(|p| format!("{p}_")).unwrap_or_default();
                    Kind::Lite(lite::Lite { collections: root.join("collections"), prefix })
                }
            }
        };
        Ok(Self { folder, kind, options: options.clone() })
    }

    fn format(&self) -> &'static str {
        match self.kind {
            Kind::Chroma => "chroma",
            Kind::Exact => "sqlite_exact",
            Kind::Lite(_) => "milvus lite",
            Kind::Qdrant(_) => "qdrant",
            Kind::Milvus(_) => "milvus",
            Kind::Postgres => "postgresql",
        }
    }

    /// What MemPalace noted as the model of a collection.
    fn model(&self, collection: &str) -> Result<Option<String>> {
        if let Kind::Exact = self.kind
            && let Some(name) = sqlite::exact_model(&self.folder, collection)?
        {
            return Ok(Some(name));
        }
        let Ok(bytes) = std::fs::read(self.folder.join(MODELS)) else { return Ok(None) };
        let note: Value = serde_json::from_slice(&bytes).unwrap_or_default();
        Ok(note[collection]["model_name"].as_str().map(str::to_owned))
    }

    /// The model for a new palace, when the user did not pick one: the one the vectors are from.
    pub fn pick_model(&self, collection: &str) -> Result<EmbedderKind> {
        // Older versions had only MiniLM, and noted nothing.
        match self.model(collection)?.as_deref() {
            None | Some("" | "minilm" | "default" | "all-MiniLM-L6-v2") => Ok(EmbedderKind::Minilm),
            Some("embeddinggemma") => Ok(EmbedderKind::Gemma),
            Some(other) => bail!(
                "the vectors of this palace are from the model {other}, which does not run inside \
                 RustyPalace. If a server offers it, add --embedder http --embed-url URL \
                 --embed-model NAME to keep the vectors. Or pick --embedder minilm or gemma, and \
                 new vectors are made from the text"
            ),
        }
    }

    async fn collections(&self, main: &str) -> Result<Vec<String>> {
        let known = [main, "mempalace_closets", "mempalace_assets", crate::store::SUMMARIES];
        let there = match &self.kind {
            Kind::Chroma => sqlite::chroma_names(&self.folder)?,
            Kind::Exact => sqlite::exact_names(&self.folder)?,
            Kind::Postgres => return Ok(vec![]),
            _ => {
                let mut there = Vec::new();
                for name in known {
                    let has = match &self.kind {
                        Kind::Lite(lite) => lite.has(name),
                        Kind::Qdrant(server) => server.qdrant_has(name).await?,
                        Kind::Milvus(server) => server.milvus_has(name).await?,
                        _ => false,
                    };
                    if has {
                        there.push(name.to_owned());
                    }
                }
                there
            }
        };
        ensure!(
            there.iter().any(|name| name == main),
            "the palace has no collection {main}, only {there:?}; name its drawers with --collection"
        );
        Ok(known
            .iter()
            .filter(|k| there.iter().any(|t| t == *k))
            .map(|k| (*k).to_owned())
            .collect())
    }

    async fn read(
        self: Arc<Self>,
        collection: String,
        to: mpsc::Sender<Vec<Record>>,
    ) -> Result<()> {
        let mut out = Out { batch: Vec::new(), to };
        let out = match &self.kind {
            Kind::Qdrant(server) => {
                server.read_qdrant(&collection, &mut out).await?;
                out
            }
            Kind::Milvus(server) => {
                server.read_milvus(&collection, &mut out).await?;
                out
            }
            Kind::Postgres => return Ok(()),
            Kind::Chroma | Kind::Exact | Kind::Lite(_) => {
                let source = self.clone();
                let read = move || -> Result<Out> {
                    match &source.kind {
                        Kind::Lite(lite) => lite.read(&collection, &mut out)?,
                        Kind::Exact => sqlite::read_exact(&source.folder, &collection, &mut out)?,
                        _ => sqlite::read_chroma(&source.folder, &collection, &mut out)?,
                    }
                    Ok(out)
                };
                tokio::task::spawn_blocking(read).await??
            }
        };
        if !out.batch.is_empty() {
            out.to.send(out.batch).await.ok().context("the import stopped")?;
        }
        Ok(())
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// Whether stored vectors are the ones this model makes. Embeds a few texts again to find out,
/// because a name alone can be wrong or missing. `None` when there is nothing to compare.
pub async fn same_model(
    embedder: &Embedder,
    stored: impl Iterator<Item = (&str, &[f32])>,
) -> Result<Option<bool>> {
    let mut sample: Vec<_> = stored.filter(|(text, _)| text.trim().len() >= 20).collect();
    sample.sort_by_key(|(text, _)| text.len());
    sample.truncate(5);
    if sample.is_empty() {
        return Ok(None);
    }
    let made = embedder.embed(sample.iter().map(|(text, _)| (*text).to_owned()).collect()).await?;
    let same = made
        .iter()
        .zip(&sample)
        .filter(|(new, (_, old))| new.len() == old.len() && cosine(new, old) > 0.98);
    Ok(Some(same.count() * 2 > sample.len()))
}

#[derive(Default)]
struct Count {
    found: usize,
    here: usize,
    kept: usize,
    made: usize,
    skipped: usize,
}

impl Palace {
    /// Copies one collection. `same` says whether its vectors can be kept, once that is known.
    async fn import_collection(
        &self,
        source: &Arc<Source>,
        store: &Store,
        same: &mut Option<bool>,
    ) -> Result<Count> {
        let name = &store.settings.collection;
        let (to, mut batches) = mpsc::channel(4);
        let reader = tokio::spawn(source.clone().read(name.clone(), to));
        let mut n = Count::default();
        while let Some(mut batch) = batches.recv().await {
            let before = n.found / 5000;
            n.found += batch.len();
            for record in &mut batch {
                let document = std::mem::take(&mut record.document);
                let metadata = Value::Object(std::mem::take(&mut record.metadata));
                (record.document, record.metadata) = decode_record(document, metadata);
            }
            if source.options.dry_run {
                continue;
            }
            if !source.options.replace {
                let ids: Vec<String> = batch.iter().map(|r| r.id.clone()).collect();
                let here = store.known(&ids).await?;
                batch.retain(|r| !here.contains(&r.id));
                n.here += here.len();
            }
            if batch.is_empty() {
                continue;
            }
            let embedder = self.embedder().await?;
            // The vector of a picture or sound is not one of its title.
            let is_media = *name == self.assets.settings.collection;
            if same.is_none() && !is_media {
                let stored =
                    batch.iter().filter_map(|r| Some((r.document.as_str(), r.vector.as_deref()?)));
                *same = same_model(embedder, stored).await?;
            }
            let keep = same.unwrap_or(false);
            if is_media {
                let all = batch.len();
                batch.retain(|r| keep && r.vector.is_some());
                n.skipped += all - batch.len();
            }
            let missing: Vec<String> = batch
                .iter()
                .filter(|r| !keep || r.vector.is_none())
                .map(|r| r.document.clone())
                .collect();
            n.made += missing.len();
            n.kept += batch.len() - missing.len();
            let mut made = match missing.is_empty() {
                true => vec![],
                false => embedder.embed(missing).await?,
            }
            .into_iter();
            let (mut rows, mut vectors) = (Vec::new(), Vec::new());
            for record in batch {
                let old = record.vector.filter(|_| keep);
                vectors.push(old.or_else(|| made.next()).context("a vector is missing")?);
                let Record { id, document, metadata, .. } = record;
                rows.push(NewDrawer { id, document, metadata });
            }
            store.upsert(embedder.name(), &rows, vectors, Change::default()).await?;
            if n.found / 5000 > before {
                tracing::info!("{} rows of {name} read", n.found);
            }
        }
        reader.await??;
        Ok(n)
    }

    /// Imports a palace of Python MemPalace. It can run again: what is here already stays as it
    /// is, so a second run finishes a first one that was stopped.
    pub async fn import(&self, source: Source) -> Result<Value> {
        let source = Arc::new(source);
        let dry_run = source.options.dry_run;
        if let Kind::Postgres = source.kind {
            ensure!(
                source.folder == Path::new(&self.store.settings.palace_path()),
                "this palace is in PostgreSQL already. Use it with --palace {}",
                source.folder.display()
            );
        }
        ensure!(
            self.store.chroma.is_none()
                || source.folder != Path::new(&self.store.settings.palace_path()),
            "a palace in Chroma is used as it is. To copy it, name another folder with --palace"
        );
        let _lock = match dry_run {
            true => None,
            false => Some(self.store.mining_lock().await?.ok_or(Busy)?),
        };
        let main = &self.store.settings.collection;
        let (mut same, mut counts, mut warnings) = (None, Map::new(), Vec::new());
        for name in source.collections(main).await? {
            let store = match &name {
                name if name == main => &self.store,
                name if *name == self.closets.settings.collection => &self.closets,
                name if *name == self.assets.settings.collection => &self.assets,
                _ => &self.summaries,
            };
            let n = self.import_collection(&source, store, &mut same).await;
            let n = n.with_context(|| format!("importing {name} stopped"))?;
            if n.skipped > 0 {
                warnings.push(format!(
                    "{} rows of {name} were left out, because their vectors are from another \
                     model. Mine those files again",
                    n.skipped
                ));
            }
            let count = match dry_run {
                true => json!({"found": n.found}),
                false => json!({
                    "found": n.found, "imported": n.kept + n.made, "already_here": n.here,
                    "vectors_kept": n.kept, "vectors_made": n.made,
                }),
            };
            counts.insert(name, count);
        }
        let mut out = json!({
            "success": true, "dry_run": dry_run, "from": source.folder, "format": source.format(),
            "model": self.store.settings.embedder_name(), "collections": counts,
        });
        self.import_files(&source, &mut out, &mut warnings).await?;
        if !dry_run {
            let folder = Path::new(self.store.settings.palace_path().as_str()).to_owned();
            if source.folder == folder && holds_chroma(&folder) {
                // Without an address in the settings, the old palace would be used otherwise.
                Local::new(&folder).set_setting("storage", "postgres".into())?;
            }
            let wings: Vec<String> = self.store.taxonomy().await?.into_keys().collect();
            out["hallways"] = self.refresh_hallways(wings.iter().map(String::as_str)).await?;
        }
        if !warnings.is_empty() {
            out["warnings"] = json!(warnings);
        }
        Ok(out)
    }
}
