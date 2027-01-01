//! The locks by which programs that write one palace take turns. They are the ones that Python
//! MemPalace takes, so the two never write at the same time.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, TryLockError, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use super::replace;
use crate::text::sha256_hex;

/// How long a write waits for another program to finish its own.
pub const PATIENCE: Duration = Duration::from_secs(10);

/// This process's turn to write a palace. It ends when the last user of it is dropped.
pub struct Turn {
    /// Closing these frees them.
    _files: Vec<File>,
    folder: PathBuf,
    /// Held during each write, because several tasks of this process share one turn.
    writing: Mutex<()>,
    /// Held while the files of a vector index are changed or copied. Taken before `writing`.
    index: Mutex<()>,
    /// Whether something here that takes long, such as mining, is under way.
    pub long: Mutex<bool>,
}

static TURNS: LazyLock<Mutex<HashMap<PathBuf, Weak<Turn>>>> = LazyLock::new(Default::default);

fn open(path: &Path, shared: bool) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Another user who may write this palace must be able to open the lock beside it, which
        // lies in a folder that is not MemPalace's own, so that one follows no link.
        options.mode(if shared { 0o644 } else { 0o600 });
        options.custom_flags(if shared { libc::O_NOFOLLOW | libc::O_NONBLOCK } else { 0 });
    }
    options.open(path)
}

/// Who holds a lock: its first byte is left alone, and the process and its command follow.
fn holder(file: &mut File) -> String {
    let mut bytes = Vec::new();
    let _ = file.seek(SeekFrom::Start(1)).and_then(|_| file.take(4096).read_to_end(&mut bytes));
    let text = String::from_utf8_lossy(&bytes).trim().to_owned();
    match text.split_once(' ') {
        Some((id, command)) => format!("process {id} ({command})"),
        None if !text.is_empty() => format!("process {text}"),
        None => "another program".into(),
    }
}

fn sign(file: &mut File) -> std::io::Result<()> {
    let command: Vec<String> = std::env::args().take(3).collect();
    let name = format!("{} {}", std::process::id(), command.join(" "));
    file.set_len(1 + name.len() as u64)?;
    file.seek(SeekFrom::Start(1))?;
    file.write_all(name.as_bytes())
}

/// Waits up to `patience` for the writes that this process has begun, and lets none begin after
/// that. For the end of the program.
pub fn last_writes(patience: Duration) {
    let until = Instant::now() + patience;
    let turns = TURNS.lock().unwrap_or_else(|e| e.into_inner());
    for turn in turns.values().filter_map(Weak::upgrade) {
        while Instant::now() < until {
            match turn.writing.try_lock() {
                Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(20)),
                free => {
                    std::mem::forget(free);
                    break;
                }
            }
        }
        // Keeps the files locked until the program is gone.
        std::mem::forget(turn);
    }
    std::mem::forget(turns);
}

/// The two locks of a palace. Versions of MemPalace before the one beside it was added take only
/// the one in the user's folder.
fn take(folder: &Path, state: &Path) -> Result<Result<Vec<File>, String>> {
    let name = folder.file_name().context("a palace cannot be the root of a disk")?;
    let beside = folder.with_file_name(format!(".{}.mempalace.lock", name.to_string_lossy()));
    let key = &sha256_hex(folder.to_string_lossy().as_bytes())[..16];
    let locks = state.join("locks");
    std::fs::create_dir_all(&locks)?;
    let mut files = Vec::new();
    for (path, shared) in [(beside, true), (locks.join(format!("mine_palace_{key}.lock")), false)] {
        let file = open(&path, shared).and_then(|mut file| match file.try_lock() {
            Ok(()) => {
                let _ = sign(&mut file);
                Ok(Ok(file))
            }
            Err(fs::TryLockError::WouldBlock) => Ok(Err(holder(&mut file))),
            Err(fs::TryLockError::Error(e)) => Err(e),
        });
        match file {
            Ok(Ok(file)) => files.push(file),
            Ok(Err(holder)) => return Ok(Err(holder)),
            Err(e) if shared => {
                tracing::debug!("no lock at {}: {e}", path.display());
            }
            Err(e) => bail!("cannot lock {}: {e}", path.display()),
        }
    }
    Ok(Ok(files))
}

impl Turn {
    /// Waits for this process's turn. `None` when another program still writes after `patience`.
    pub fn wait(
        folder: &Path,
        state: &Path,
        patience: Duration,
    ) -> Result<Result<Arc<Self>, String>> {
        std::fs::create_dir_all(folder)
            .with_context(|| format!("cannot make the folder {}", folder.display()))?;
        let folder = folder.canonicalize()?;
        let until = Instant::now() + patience;
        loop {
            let mut turns = TURNS.lock().unwrap();
            if let Some(turn) = turns.get(&folder).and_then(Weak::upgrade) {
                return Ok(Ok(turn));
            }
            let holder = match take(&folder, state)? {
                Ok(files) => {
                    let turn = Arc::new(Self {
                        _files: files,
                        folder: folder.clone(),
                        writing: Mutex::default(),
                        index: Mutex::default(),
                        long: Mutex::default(),
                    });
                    turns.insert(folder, Arc::downgrade(&turn));
                    return Ok(Ok(turn));
                }
                Err(holder) => holder,
            };
            drop(turns);
            if Instant::now() >= until {
                return Ok(Err(holder));
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Begins one write. MemPalace takes the file this leaves behind as a sign that a program was
    /// stopped while it wrote, and then checks the palace.
    pub fn write(&self) -> Result<Writing<'_>> {
        let guard = self.writing.lock().unwrap_or_else(|e| e.into_inner());
        let state = self.folder.join(".mempalace");
        std::fs::create_dir_all(&state)?;
        let started = state.join("write-in-flight");
        if started.symlink_metadata().is_ok() {
            std::fs::rename(&started, state.join("integrity-unclean"))?;
        }
        replace(&started, hex::encode(rand::random::<[u8; 16]>()).as_bytes())?;
        Ok(Writing { state, _guard: guard })
    }

    /// Lets this task alone change the vector indexes. Others may write drawers meanwhile. `None`
    /// when another task does so already.
    pub fn try_index(&self) -> Option<MutexGuard<'_, ()>> {
        match self.index.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// Begins a write that also changes or copies the files of the vector indexes.
    pub fn write_all(&self) -> Result<(Writing<'_>, MutexGuard<'_, ()>)> {
        let index = self.index.lock().unwrap_or_else(|e| e.into_inner());
        Ok((self.write()?, index))
    }
}

pub struct Writing<'a> {
    state: PathBuf,
    _guard: MutexGuard<'a, ()>,
}

impl Drop for Writing<'_> {
    fn drop(&mut self) {
        let started = self.state.join("write-in-flight");
        if let Err(e) = std::fs::rename(started, self.state.join("last-write")) {
            tracing::debug!("cannot note the end of a write: {e}");
        }
    }
}

/// Holds MemPalace's lock for one file, such as the one with the tunnels.
pub struct FileLock {
    path: PathBuf,
    _file: File,
}

fn path(of: &Path, state: &Path) -> Result<PathBuf> {
    let locks = state.join("locks");
    std::fs::create_dir_all(&locks)?;
    let key = &sha256_hex(of.to_string_lossy().as_bytes())[..16];
    Ok(locks.join(format!("{key}.lock")))
}

/// Opens a file to lock that stays there, for locks that several programs hold at once.
pub fn file(of: &Path, state: &Path) -> Result<File> {
    Ok(open(&path(of, state)?, false)?)
}

impl FileLock {
    pub fn wait(of: &Path, state: &Path) -> Result<Self> {
        Ok(Self::take(of, state, true)?.expect("it was waited for"))
    }

    /// `None` when another program holds the lock.
    pub fn get(of: &Path, state: &Path) -> Result<Option<Self>> {
        Self::take(of, state, false)
    }

    fn take(of: &Path, state: &Path, wait: bool) -> Result<Option<Self>> {
        let path = path(of, state)?;
        loop {
            let file = open(&path, false)?;
            match wait {
                true => file.lock()?,
                false => match file.try_lock() {
                    Ok(()) => {}
                    Err(fs::TryLockError::WouldBlock) => return Ok(None),
                    Err(fs::TryLockError::Error(e)) => return Err(e.into()),
                },
            }
            // The one before may have removed the file while this one waited for it.
            if same_file(&file, &path) {
                return Ok(Some(Self { path, _file: file }));
            }
        }
    }
}

#[cfg(unix)]
fn same_file(file: &File, path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let id = |m: std::fs::Metadata| (m.dev(), m.ino());
    matches!((file.metadata().map(id), path.metadata().map(id)), (Ok(a), Ok(b)) if a == b)
}

#[cfg(not(unix))]
fn same_file(_: &File, _: &Path) -> bool {
    true
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}
