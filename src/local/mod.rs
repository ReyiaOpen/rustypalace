//! Palaces in the files of Python MemPalace: drawers in Chroma, and facts, links and messages in
//! databases of their own beside it. MemPalace can go on using such a palace.

mod backup;
mod check;
mod chroma;
mod counts;
pub mod disk;
mod documents;
mod facts;
mod filter;
mod graph;
mod index;
pub mod links;
pub mod lock;
mod log;
mod names;
mod repair;
mod revisions;
mod salvage;
mod sync;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Map, Value, json};

pub use check::{Fix, Garbled, Health, Problem, integrity, read_only};
pub use chroma::FILE as DATABASE;
pub use chroma::{Collection, Retag};
pub use counts::Tally;
pub use facts::Facts;
use index::{Index, Stamp};
use lock::{FileLock, Turn};
pub use log::{Log, Selection};

/// Runs work that waits for the disk. The other tasks of this thread move to another one.
pub fn blocking<T>(work: impl FnOnce() -> T) -> T {
    use tokio::runtime::{Handle, RuntimeFlavor};
    match Handle::try_current().map(|h| h.runtime_flavor()) {
        Ok(RuntimeFlavor::MultiThread) => tokio::task::block_in_place(work),
        _ => work(),
    }
}

/// Writes a file so that a reader sees either the old or the new one.
pub fn replace(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let partial = path.with_file_name(format!(".{name}.{:08x}.part", rand::random::<u32>()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let done = options.open(&partial).and_then(|mut file| {
        file.write_all(bytes)?;
        file.sync_all()?;
        std::fs::rename(&partial, path)
    });
    if done.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    done.with_context(|| format!("cannot write {}", path.display()))
}

/// The files of one palace.
pub struct Local {
    pub folder: PathBuf,
    /// Where MemPalace keeps its locks: always in the user's own folder.
    state: PathBuf,
    /// Chroma's vector index of each collection, once a search has needed it.
    indexes: Mutex<HashMap<String, Arc<RwLock<Option<Index>>>>>,
    /// Held while one of them is opened.
    opening: Mutex<()>,
    counts: chroma::Counts,
    /// The database with the counts of drawers by wing and room.
    kept_counts: Mutex<Option<rusqlite::Connection>>,
    /// How many bytes must stay free on the disk.
    pub min_free: u64,
    /// Damaged vector indexes that nothing can be added to, as they were when that showed.
    refused: Mutex<HashMap<String, Stamp>>,
    /// Set while a repair fills the vector indexes again, so that it can begin a new one.
    repairing: AtomicBool,
    /// Whether this program keeps running, so that a vector index can be updated on the side.
    stays: AtomicBool,
    /// What the log has told of already.
    told: Mutex<HashSet<String>>,
}

impl Local {
    pub fn new(folder: &Path) -> Self {
        let state = dirs::home_dir().unwrap_or_default().join(".mempalace");
        Self {
            folder: folder.to_owned(),
            state,
            indexes: Mutex::default(),
            opening: Mutex::default(),
            counts: Mutex::default(),
            kept_counts: Mutex::default(),
            min_free: 0,
            refused: Mutex::default(),
            repairing: AtomicBool::new(false),
            stays: AtomicBool::new(false),
            told: Mutex::default(),
        }
    }

    /// Says that this program keeps running. Writes then no longer wait for the vector index.
    pub fn stay(&self) {
        self.stays.store(true, Ordering::Relaxed);
    }

    fn index(&self, collection: &str) -> Arc<RwLock<Option<Index>>> {
        self.indexes.lock().unwrap().entry(collection.to_owned()).or_default().clone()
    }

    /// Lets go of the vector indexes. The next search opens them again.
    pub fn forget(&self) {
        self.indexes.lock().unwrap().clear();
        self.counts.lock().unwrap().clear();
    }

    /// Logs a warning, unless it was logged before.
    fn warn(&self, text: String) {
        // The same thing said with other numbers is not new.
        let gist = text.chars().filter(|c| !c.is_ascii_digit()).collect();
        if self.told.lock().unwrap().insert(gist) {
            tracing::warn!("{text}");
        }
    }

    /// Fails when the disk is nearly full. Deleting is always allowed.
    fn check_disk(&self) -> Result<()> {
        disk::check(&self.folder, 0, self.min_free, "new drawers")
    }

    /// Waits for the turn to write this palace.
    fn turn(&self) -> Result<Arc<Turn>> {
        Turn::wait(&self.folder, &self.state, lock::PATIENCE)?.map_err(|holder| {
            anyhow!("{holder} is writing this palace. Try again when it has finished")
        })
    }

    /// Keeps a second run of the same miner out. `None` when one is under way.
    ///
    /// Others can write meanwhile, but all programs hold updates of the vector index back.
    pub fn miner(self: &Arc<Self>, name: &str) -> Result<Option<Miner>> {
        let Some(own) = FileLock::get(&self.folder.join(format!("miner:{name}")), &self.state)?
        else {
            return Ok(None);
        };
        let at_work = self.miners()?;
        at_work.lock_shared()?;
        Ok(Some(Miner { local: self.clone(), at_work: Some(at_work), _own: own }))
    }

    /// Keeps a second refresh of the tunnels out. Everybody can write meanwhile.
    pub fn links_lock(&self) -> Result<Option<FileLock>> {
        FileLock::get(&self.folder.join("links"), &self.state)
    }

    /// The file that every miner at work has a shared lock on.
    fn miners(&self) -> Result<std::fs::File> {
        lock::file(&self.folder.join("miners"), &self.state)
    }

    fn has_miners(&self) -> Result<bool> {
        match self.miners()?.try_lock() {
            Ok(()) => Ok(false),
            Err(std::fs::TryLockError::WouldBlock) => Ok(true),
            Err(std::fs::TryLockError::Error(e)) => Err(e.into()),
        }
    }

    /// The turn to mine, which keeps other programs from writing until it is dropped. `None` when
    /// another program has it, or when this one is mining already.
    pub fn mining(self: &Arc<Self>) -> Result<Option<Mining>> {
        let Ok(turn) = Turn::wait(&self.folder, &self.state, Duration::from_secs(1))? else {
            return Ok(None);
        };
        let mut long = turn.long.lock().unwrap();
        if std::mem::replace(&mut *long, true) {
            return Ok(None);
        }
        drop(long);
        Ok(Some(Mining { local: self.clone(), turn }))
    }
}

/// A miner at work, which takes the turn to write only for each write.
pub struct Miner {
    local: Arc<Local>,
    at_work: Option<std::fs::File>,
    _own: FileLock,
}

impl Drop for Miner {
    /// Ends the mine. What it wrote goes into the vector index now, unless others go on.
    fn drop(&mut self) {
        drop(self.at_work.take());
        blocking(|| match self.local.turn() {
            Ok(turn) => self.local.tend_all(&turn),
            Err(e) => tracing::warn!("the vector index is updated by a later write: {e:#}"),
        });
    }
}

pub struct Mining {
    local: Arc<Local>,
    turn: Arc<Turn>,
}

impl Drop for Mining {
    /// Ends the mine. What it wrote goes into the vector index now.
    fn drop(&mut self) {
        *self.turn.long.lock().unwrap() = false;
        blocking(|| self.local.tend_all(&self.turn));
    }
}

/// Reads the settings that RustyPalace keeps with a palace in files.
pub fn read_settings(folder: &Path) -> Result<Map<String, Value>> {
    read_object(&folder.join(SETTINGS))
}

fn read_object(path: &Path) -> Result<Map<String, Value>> {
    match std::fs::read(path) {
        Ok(bytes) => {
            serde_json::from_slice(&bytes).with_context(|| format!("{} is damaged", path.display()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Default::default()),
        Err(e) => bail!("cannot read {}: {e}", path.display()),
    }
}

impl Local {
    /// Changes one of the small files that hold settings.
    fn change(&self, name: &str, change: impl FnOnce(&mut Map<String, Value>)) -> Result<()> {
        std::fs::create_dir_all(&self.folder)?;
        let path = self.folder.join(name);
        let _lock = FileLock::wait(&path, &self.state)?;
        let mut all = read_object(&path)?;
        let before = all.clone();
        change(&mut all);
        if all != before {
            replace(&path, &serde_json::to_vec_pretty(&all)?)?;
        }
        Ok(())
    }

    pub fn setting(&self, key: &str) -> Result<Option<Value>> {
        Ok(read_settings(&self.folder)?.remove(key))
    }

    pub fn set_setting(&self, key: &str, value: Value) -> Result<()> {
        self.change(SETTINGS, |all| drop(all.insert(key.to_owned(), value)))
    }

    /// The model that MemPalace noted for a collection.
    pub fn noted_model(&self, collection: &str) -> Result<Option<String>> {
        let all = read_object(&self.folder.join(MODELS))?;
        let name = all.get(collection).and_then(|note| note["model_name"].as_str());
        Ok(name.filter(|name| !name.is_empty()).map(str::to_owned))
    }

    /// Notes the model where MemPalace looks for it, so that neither program mixes two models.
    pub fn note_model(&self, collection: &str, name: &str, dimension: usize) -> Result<()> {
        let note = json!({"model_name": name, "dimension": dimension});
        self.change(MODELS, |all| drop(all.insert(collection.to_owned(), note)))
    }
}

/// Whether a folder holds a palace in Chroma.
pub fn holds_chroma(folder: &Path) -> bool {
    crate::import::sqlite::is_database(&folder.join(chroma::FILE))
}

const SETTINGS: &str = "rustypalace.json";
/// Where MemPalace notes which model made the vectors of each collection.
pub const MODELS: &str = "mempalace_embedder.json";
