//! Reads source files: safely, whole, and as text whatever their encoding is.

use std::fs::{File, Metadata};
use std::io::Read;
use std::path::Path;
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value};

use crate::encoding::{self, Encoding};

pub const MAX_FILE: u64 = 500 * 1024 * 1024;

pub struct Source {
    pub text: String,
    /// The name of the encoding that the file was in.
    pub encoding: &'static str,
    pub mtime: f64,
    pub fingerprint: String,
}

/// Modification time in seconds, as Python's `st_mtime` gives it.
pub fn mtime(meta: &Metadata) -> f64 {
    let since = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok());
    since.map_or(0.0, |d| d.as_secs() as f64 + f64::from(d.subsec_nanos()) * 1e-9)
}

/// Changes whenever a file does. The same text Python MemPalace stores.
#[cfg(unix)]
pub fn fingerprint(meta: &Metadata) -> String {
    use std::os::unix::fs::MetadataExt;
    let nanos = |s: i64, n: i64| i128::from(s) * 1_000_000_000 + i128::from(n);
    format!(
        "{}:{}:{}:{}",
        meta.ino(),
        meta.len(),
        nanos(meta.mtime(), meta.mtime_nsec()),
        nanos(meta.ctime(), meta.ctime_nsec())
    )
}

#[cfg(not(unix))]
pub fn fingerprint(meta: &Metadata) -> String {
    format!("0:{}:{}", meta.len(), (mtime(meta) * 1e9) as i128)
}

/// The inode of the folder that holds `path`. It tells a folder from a disk mounted over it.
#[cfg(unix)]
pub fn folder_identity(path: &Path) -> Option<String> {
    use std::os::unix::fs::MetadataExt;
    let ino = std::fs::metadata(path.parent()?).ok()?.ino();
    (ino != 0).then(|| ino.to_string())
}

#[cfg(not(unix))]
pub fn folder_identity(_: &Path) -> Option<String> {
    None
}

/// Opens a regular file. Never follows a link in the last component or blocks on a named pipe.
fn open(path: &Path) -> Result<(File, Metadata)> {
    let link = std::fs::symlink_metadata(path)?;
    ensure!(!link.is_symlink(), "symbolic links are skipped");
    ensure!(link.is_file(), "not a regular file");
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options.open(path)?;
    let meta = file.metadata()?;
    ensure!(meta.is_file(), "not a regular file");
    Ok((file, meta))
}

pub fn read_bytes(path: &Path, max: u64) -> Result<(Vec<u8>, Metadata)> {
    let (file, meta) = open(path).with_context(|| format!("cannot read {}", path.display()))?;
    let mut raw = Vec::new();
    (&file).take(max + 1).read_to_end(&mut raw)?;
    ensure!(raw.len() as u64 <= max, "{} is larger than {} MB", path.display(), max >> 20);
    if fingerprint(&file.metadata()?) != fingerprint(&meta) {
        bail!("{} changed while it was read; it will be read again next time", path.display());
    }
    Ok((raw, meta))
}

/// The start of a file, up to `most` characters.
pub fn head(path: &Path, most: usize) -> Result<String> {
    let (file, _) = open(path)?;
    let mut raw = Vec::new();
    file.take(most as u64 * 4).read_to_end(&mut raw)?;
    Ok(encoding::decode(&raw, None)?.0.chars().take(most).collect())
}

/// Reads a text file. `named` is the encoding of those that are not in UTF-8, UTF-16 or UTF-32.
pub fn read(path: &Path, named: Option<Encoding>) -> Result<Source> {
    let (raw, meta) = read_bytes(path, MAX_FILE)?;
    let (text, encoding) = encoding::decode(&raw, named)?;
    let text =
        if text.contains('\r') { text.replace("\r\n", "\n").replace('\r', "\n") } else { text };
    Ok(Source { text, encoding, mtime: mtime(&meta), fingerprint: fingerprint(&meta) })
}

/// What is known about the whole file, to store on each of its drawers.
pub fn stamp(meta: &mut Map<String, Value>, path: &Path, encoding: &str) {
    if let Some(folder) = folder_identity(path) {
        meta.insert("source_dir_ino".into(), folder.into());
    }
    if encoding != "utf-8" {
        meta.insert("source_encoding".into(), encoding.into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn links_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a"), "x").unwrap();
        std::os::unix::fs::symlink(dir.path().join("a"), dir.path().join("b")).unwrap();
        assert_eq!(read(&dir.path().join("a"), None).unwrap().text, "x");
        assert!(read(&dir.path().join("b"), None).is_err());
        assert!(read(dir.path(), None).is_err());
    }
}
