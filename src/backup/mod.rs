//! Backups of a palace: everything that is needed to have it back as it was, vectors included.
//!
//! A backup is a folder with a list of its files, `manifest.json`. It is written under another
//! name first, then read again and checked, and only then gets its own name. So a folder that
//! looks like a backup is a whole one. Keys are never part of it.

pub mod pg;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::config::{Settings, Storage};
use crate::local::{blocking, disk};
use crate::store::Store;
use crate::text::now_iso;

const MANIFEST: &str = "manifest.json";
/// Raised when an older version could not read a backup any more.
const FORMAT: u32 = 1;

/// Why a backup was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Kind {
    /// Somebody asked for it. These are never deleted here.
    Manual,
    Scheduled,
    BeforeRepair,
    BeforeRestore,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::Scheduled => "scheduled",
            Self::BeforeRepair => "before-repair",
            Self::BeforeRestore => "before-restore",
        }
    }
}

/// One file of a backup.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Part {
    name: String,
    bytes: u64,
    sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    format: u32,
    program: String,
    pub kind: Kind,
    pub created_at: String,
    /// `chroma` or `postgresql`.
    pub storage: String,
    /// The path that the palace has, and the name that it has in PostgreSQL.
    pub palace: String,
    pub palace_key: String,
    #[serde(default)]
    pub encrypted: bool,
    /// What was wrong with the palace already when this was made.
    #[serde(default)]
    pub problems: Vec<String>,
    /// How much there is of everything.
    pub rows: BTreeMap<String, i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tables: Vec<pg::Table>,
    /// The indexes for search that PostgreSQL has to build again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub indexes: Vec<Value>,
    files: Vec<Part>,
}

/// What a backup of one of the storages holds.
#[derive(Default)]
pub struct Contents {
    pub rows: BTreeMap<String, i64>,
    pub problems: Vec<String>,
    pub tables: Vec<pg::Table>,
    pub indexes: Vec<Value>,
}

/// Where the backups of a palace go when nothing else is said.
pub fn folder(settings: &Settings) -> Result<PathBuf> {
    let palace = PathBuf::from(settings.palace_path());
    let name = palace.file_name().context("a palace cannot be the root of a disk")?;
    let root = match &settings.backup_dir {
        Some(root) => std::path::absolute(root)?,
        None => palace.with_file_name("backups"),
    };
    Ok(root.join(name))
}

/// Makes a folder that only this user can look into.
pub fn private(folder: &Path) -> Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(folder).with_context(|| format!("cannot make the folder {}", folder.display()))
}

/// All files below a folder, by their names from there.
fn files_in(folder: &Path, below: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(folder.join(below))? {
        let entry = entry?;
        let name = below.join(entry.file_name());
        match entry.file_type()? {
            kind if kind.is_dir() => files_in(folder, &name, out)?,
            kind if kind.is_file() => out.push(name),
            _ => bail!("{} is not a file", name.display()),
        }
    }
    out.sort();
    Ok(())
}

fn digest(path: &Path) -> Result<(u64, String)> {
    let mut file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let (mut hash, mut bytes, mut all) = (Sha256::new(), vec![0; 1 << 20], 0);
    loop {
        match file.read(&mut bytes)? {
            0 => return Ok((all, hex::encode(hash.finalize()))),
            n => {
                hash.update(&bytes[..n]);
                all += n as u64;
            }
        }
    }
}

/// The name of a file, with the same marks between folders on every system.
fn part_name(path: &Path) -> String {
    let parts: Vec<_> = path.iter().map(|p| p.to_string_lossy()).collect();
    parts.join("/")
}

impl Manifest {
    pub fn read(backup: &Path) -> Result<Self> {
        let path = backup.join(MANIFEST);
        let text = std::fs::read(&path)
            .with_context(|| format!("{} is not a backup of RustyPalace", backup.display()))?;
        let value: Value = serde_json::from_slice(&text)
            .with_context(|| format!("{} is damaged", path.display()))?;
        let format = value["format"].as_u64().unwrap_or(0);
        ensure!(format > 0, "{} is not a backup of RustyPalace", backup.display());
        ensure!(format <= u64::from(FORMAT), "a newer version of RustyPalace made this backup");
        serde_json::from_value(value).with_context(|| format!("{} is damaged", path.display()))
    }

    /// Reads every file of a backup and compares it with the list. Returns what is wrong.
    pub fn verify(&self, backup: &Path) -> Result<Vec<String>> {
        let mut wrong = Vec::new();
        for part in &self.files {
            // The names are used as paths, and the list could have been changed.
            let path = Path::new(&part.name);
            let plain = path.components().all(|c| matches!(c, std::path::Component::Normal(_)));
            ensure!(plain, "{} is not a name that a backup has", part.name);
            match digest(&backup.join(path)) {
                Ok((bytes, sha256)) if bytes == part.bytes && sha256 == part.sha256 => {}
                Ok((bytes, _)) if bytes != part.bytes => wrong.push(format!(
                    "{} has {bytes} bytes, and should have {}",
                    part.name, part.bytes
                )),
                Ok(_) => wrong.push(format!("{} was changed", part.name)),
                Err(e) => wrong.push(format!("{}: {e:#}", part.name)),
            }
        }
        let mut names = Vec::new();
        files_in(backup, Path::new(""), &mut names)?;
        for name in names.iter().map(|name| part_name(name)).filter(|name| name != MANIFEST) {
            if !self.files.iter().any(|part| part.name == name) {
                wrong.push(format!("{name} was added"));
            }
        }
        for table in &self.tables {
            let listed = self.files.iter().any(|part| part.name == table.file);
            ensure!(listed, "{} is not in the list of files", table.file);
        }
        Ok(wrong)
    }

    fn about(&self, path: &Path) -> Value {
        let mut out = json!({
            "path": path, "kind": self.kind.name(), "created_at": self.created_at,
            "storage": self.storage, "palace": self.palace, "encrypted": self.encrypted,
            "bytes": self.files.iter().map(|f| f.bytes).sum::<u64>(), "rows": self.rows,
        });
        if !self.problems.is_empty() {
            out["problems"] = json!(self.problems);
        }
        out
    }
}

/// Makes a backup, and checks it. `to` names another folder for it.
pub async fn make(store: &Store, kind: Kind, to: Option<&Path>) -> Result<Value> {
    make_beside(store, kind, to, None).await
}

/// Makes a backup, and keeps `other` even if it is one of the oldest.
async fn make_beside(
    store: &Store,
    kind: Kind,
    to: Option<&Path>,
    other: Option<&Path>,
) -> Result<Value> {
    let root = match to {
        Some(to) => std::path::absolute(to)?,
        None => folder(&store.settings)?,
    };
    private(&root)?;
    let palace = PathBuf::from(store.settings.palace_path());
    if store.chroma.is_some() && root.starts_with(&palace) {
        bail!("a backup cannot be kept inside the palace");
    }
    let name = format!("{}-{}", Utc::now().format("%Y%m%d-%H%M%S%3f"), kind.name());
    let (path, partial) = (root.join(&name), root.join(format!(".{name}.part")));
    private(&partial)?;
    let made = fill(store, kind, &partial).await;
    let made = made.and_then(|manifest| {
        std::fs::rename(&partial, &path)?;
        Ok(manifest)
    });
    if made.is_err() {
        let _ = std::fs::remove_dir_all(&partial);
    }
    let manifest = made.context("no backup was made")?;
    let mut out = manifest.about(&path);
    out["success"] = true.into();
    if !manifest.problems.is_empty() {
        out["warning"] = "this palace is damaged, and so is this backup. Older backups are kept, \
                          and `rustypalace check` tells more"
            .into();
    }
    if kind != Kind::Manual && to.is_none() {
        let removed = prune(&store.settings, &manifest, other)?;
        if !removed.is_empty() {
            out["removed"] = json!(removed);
        }
    }
    Ok(out)
}

async fn fill(store: &Store, kind: Kind, partial: &Path) -> Result<Manifest> {
    let least = store.settings.min_free_bytes();
    let contents = match &store.chroma {
        Some(chroma) => blocking(|| {
            disk::check(partial, chroma.local.bytes()?, least, "this backup")?;
            chroma.local.copy_to(partial)
        })?,
        None => {
            disk::check(partial, 0, least, "this backup")?;
            store.dump(partial, least).await?
        }
    };
    let files = blocking(|| -> Result<Vec<Part>> {
        let mut names = Vec::new();
        files_in(partial, Path::new(""), &mut names)?;
        let read = |name: &PathBuf| -> Result<Part> {
            let path = partial.join(name);
            File::open(&path)?.sync_all()?;
            let (bytes, sha256) = digest(&path)?;
            Ok(Part { name: part_name(name), bytes, sha256 })
        };
        names.iter().map(read).collect()
    })?;
    let manifest = Manifest {
        format: FORMAT,
        program: format!("rustypalace {}", env!("CARGO_PKG_VERSION")),
        kind,
        created_at: now_iso(),
        storage: if store.chroma.is_some() { "chroma" } else { "postgresql" }.into(),
        palace: store.settings.palace_path(),
        palace_key: store.palace_key.clone(),
        encrypted: store.is_encrypted().await?,
        problems: contents.problems,
        rows: contents.rows,
        tables: contents.tables,
        indexes: contents.indexes,
        files,
    };
    crate::local::replace(&partial.join(MANIFEST), &serde_json::to_vec_pretty(&manifest)?)?;
    Ok(manifest)
}

/// The backups in a folder, the newest first.
fn found(root: &Path) -> Result<Vec<(PathBuf, Manifest)>> {
    let entries = match std::fs::read_dir(root) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
        Err(e) => bail!("cannot read {}: {e}", root.display()),
    };
    let mut out = Vec::new();
    for entry in entries {
        let entry = entry?;
        let hidden = entry.file_name().to_string_lossy().starts_with('.');
        if hidden || !entry.file_type()?.is_dir() {
            continue;
        }
        if let Ok(manifest) = Manifest::read(&entry.path()) {
            out.push((entry.path(), manifest));
        }
    }
    out.sort_by(|a, b| b.1.created_at.cmp(&a.1.created_at).then_with(|| b.0.cmp(&a.0)));
    Ok(out)
}

pub fn list(settings: &Settings, from: Option<&Path>) -> Result<Value> {
    let root = match from {
        Some(from) => std::path::absolute(from)?,
        None => folder(settings)?,
    };
    let all: Vec<Value> = found(&root)?.iter().map(|(path, m)| m.about(path)).collect();
    Ok(json!({"folder": root, "count": all.len(), "backups": all}))
}

/// Reads a backup again, and says whether it is still whole.
pub fn verify(backup: &Path) -> Result<Value> {
    let manifest = Manifest::read(backup)?;
    let wrong = manifest.verify(backup)?;
    let mut out = manifest.about(backup);
    out["success"] = wrong.is_empty().into();
    if !wrong.is_empty() {
        out["wrong"] = json!(wrong);
    }
    Ok(out)
}

/// Deletes the oldest backups of this palace that were not asked for by hand. Those of a damaged
/// palace are counted by themselves, so that they never take the place of a good one.
fn prune(settings: &Settings, new: &Manifest, other: Option<&Path>) -> Result<Vec<PathBuf>> {
    let keep = settings.max_backups;
    if keep == 0 {
        return Ok(vec![]);
    }
    let mut removed = Vec::new();
    let mine = |m: &Manifest| {
        m.palace_key == new.palace_key && m.storage == new.storage && m.kind != Kind::Manual
    };
    let (mut whole, mut damaged) = (0, 0);
    for (path, manifest) in found(&folder(settings)?)?.into_iter().filter(|(_, m)| mine(m)) {
        let count = if manifest.problems.is_empty() { &mut whole } else { &mut damaged };
        *count += 1;
        let same = |other: &Path| other.canonicalize().ok() == path.canonicalize().ok();
        if *count > keep && !other.is_some_and(same) {
            std::fs::remove_dir_all(&path)
                .with_context(|| format!("cannot delete the old backup {}", path.display()))?;
            removed.push(path);
        }
    }
    Ok(removed)
}

pub struct Restore {
    /// Replace what is in the palace.
    pub force: bool,
    /// Keep a backup of what is replaced.
    pub backup: bool,
}

/// Brings a palace back as it was when a backup was made.
pub async fn restore(settings: &Settings, backup: &Path, options: &Restore) -> Result<Value> {
    let manifest = Manifest::read(backup)?;
    let mut settings = settings.clone();
    let asked = settings.storage;
    let dsn = settings.dsn.as_deref().is_some_and(|dsn| !dsn.trim().is_empty());
    settings.storage = match manifest.storage.as_str() {
        "chroma" => {
            ensure!(
                asked != Storage::Postgres && !(asked == Storage::Auto && dsn),
                "this is a backup of a palace in Chroma. Add --storage chroma to have it back as \
                 it was, or bring it to PostgreSQL with `rustypalace import {}`",
                backup.join("palace").display()
            );
            Storage::Chroma
        }
        "postgresql" => {
            ensure!(asked != Storage::Chroma, "this is a backup of a palace in PostgreSQL");
            Storage::Postgres
        }
        other => bail!("this backup is of an unknown kind: {other}"),
    };
    let wrong = blocking(|| manifest.verify(backup))?;
    ensure!(wrong.is_empty(), "this backup is damaged: {}", wrong.join("; "));

    let store = Store::new(&settings)?;
    store.init().await?;
    let held = match &store.chroma {
        Some(chroma) => blocking(|| chroma.local.holds()),
        None => store.holds().await?,
    };
    let mut out = json!({"success": true, "restored": manifest.about(backup)});
    if !held.is_empty() {
        ensure!(
            options.force,
            "this palace already holds {}. Add --force to replace all of it",
            held.join(", ")
        );
        if options.backup {
            let kept = make_beside(&store, Kind::BeforeRestore, None, Some(backup)).await;
            let kept = kept.context(
                "nothing was changed. Add --no-backup to replace this palace without keeping it",
            )?;
            out["replaced"] = kept["path"].clone();
        }
    }
    let _mining = store
        .mining_lock()
        .await?
        .context("another program is writing this palace. Stop it, or wait until it is done")?;
    match &store.chroma {
        Some(chroma) => {
            blocking(|| {
                let bytes = manifest.files.iter().map(|f| f.bytes).sum();
                std::fs::create_dir_all(&chroma.local.folder)?;
                let what = "what this backup holds";
                disk::check(&chroma.local.folder, bytes, settings.min_free_bytes(), what)?;
                chroma.local.restore_from(backup)
            })?;
        }
        None => store.load(&manifest, backup).await?,
    }
    store.forget();
    let mut notes = Vec::new();
    if manifest.encrypted {
        notes.push(
            "this palace is encrypted, and its key is not in the backup. Once the key is in its \
             place, run `rustypalace encryption accept`",
        );
    }
    if !manifest.problems.is_empty() {
        notes.push("the palace was damaged when this backup was made. Run `rustypalace check`");
    }
    notes.push("programs that use this palace have to be started again");
    out["notes"] = json!(notes);
    Ok(out)
}
