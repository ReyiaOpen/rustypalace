//! Reads source files: safely, whole, and without losing bytes that are not valid UTF-8.

use std::fs::{File, Metadata};
use std::io::Read;
use std::path::Path;
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value};

pub const MAX_FILE: u64 = 500 * 1024 * 1024;

pub struct Source {
    pub text: String,
    /// `utf-8` unless the file had a byte-order mark or bytes that are not UTF-8.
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
    Ok(String::from_utf8_lossy(&raw).chars().take(most).collect())
}

pub fn read(path: &Path) -> Result<Source> {
    let (raw, meta) = read_bytes(path, MAX_FILE)?;
    let (text, encoding) = decode(&raw);
    let text =
        if text.contains('\r') { text.replace("\r\n", "\n").replace('\r', "\n") } else { text };
    Ok(Source { text, encoding, mtime: mtime(&meta), fingerprint: fingerprint(&meta) })
}

/// Decodes UTF-8, and reads bytes that are not UTF-8 as Windows-1252, which maps every byte.
///
/// A file whose valid multi-byte characters outnumber its stray bytes is UTF-8 with a few bad
/// bytes. Python keeps those as lone surrogates, which neither Rust nor PostgreSQL text can
/// hold, so here only the stray bytes are read as Windows-1252.
pub fn decode(raw: &[u8]) -> (String, &'static str) {
    let marked = raw.strip_prefix(b"\xef\xbb\xbf");
    let body = marked.unwrap_or(raw);
    if let Ok(text) = std::str::from_utf8(body) {
        return (text.to_owned(), if marked.is_some() { "utf-8-sig" } else { "utf-8" });
    }
    let (mut mixed, mut stray, mut wide) = (String::with_capacity(body.len()), 0, 0);
    for chunk in body.utf8_chunks() {
        mixed.push_str(chunk.valid());
        wide += chunk.valid().chars().filter(|c| !c.is_ascii()).count();
        stray += chunk.invalid().len();
        mixed.push_str(&encoding_rs::WINDOWS_1252.decode_without_bom_handling(chunk.invalid()).0);
    }
    if marked.is_some() || wide > stray {
        let name = if marked.is_some() { "utf-8-sig+windows-1252" } else { "utf-8+windows-1252" };
        return (mixed, name);
    }
    (encoding_rs::WINDOWS_1252.decode_without_bom_handling(raw).0.into_owned(), "windows-1252")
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

    #[test]
    fn no_byte_is_lost() {
        assert_eq!(decode("héllo".as_bytes()), ("héllo".into(), "utf-8"));
        assert_eq!(decode(b"\xef\xbb\xbfhi"), ("hi".into(), "utf-8-sig"));
        assert_eq!(
            decode(b"caf\xe9 \x93x\x94"),
            ("caf\u{e9} \u{201c}x\u{201d}".into(), "windows-1252")
        );
        let mixed = ["ééé ".as_bytes(), b"\xe9"].concat();
        assert_eq!(decode(&mixed), ("ééé é".into(), "utf-8+windows-1252"));
    }

    #[cfg(unix)]
    #[test]
    fn links_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a"), "x").unwrap();
        std::os::unix::fs::symlink(dir.path().join("a"), dir.path().join("b")).unwrap();
        assert_eq!(read(&dir.path().join("a")).unwrap().text, "x");
        assert!(read(&dir.path().join("b")).is_err());
        assert!(read(dir.path()).is_err());
    }
}
