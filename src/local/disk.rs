//! How much room there is on a disk. Chroma's files are damaged most easily when it runs out, so a
//! write is refused while there is still some left.

use std::path::Path;

use anyhow::{Result, ensure};

/// The free bytes on the disk of `path`, or `None` where that cannot be found out.
#[cfg(unix)]
pub fn free(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    // The folder may not have been made yet.
    let path = path.ancestors().find(|p| p.exists())?;
    let name = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: all zeros is a value that this plain struct can have.
    let mut about: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: the name ends in a zero, and both live until the call returns.
    let done = unsafe { libc::statvfs(name.as_ptr(), &mut about) };
    #[allow(clippy::unnecessary_cast, clippy::useless_conversion)] // The types differ by system.
    (done == 0).then(|| u64::from(about.f_bavail).saturating_mul(about.f_frsize as u64))
}

#[cfg(not(unix))]
pub fn free(_: &Path) -> Option<u64> {
    None
}

/// Fails when there would be less than `least` left after `needed` more bytes. A `least` of 0
/// turns this off.
pub fn check(path: &Path, needed: u64, least: u64, what: &str) -> Result<()> {
    let Some(free) = free(path).filter(|_| least > 0) else { return Ok(()) };
    let megabytes = |bytes: u64| bytes.div_ceil(1 << 20);
    ensure!(
        free >= needed.saturating_add(least),
        "there is not enough room for {what}: {} MB are free, it needs {} MB, and {} MB have to \
         stay free. Nothing was written. Make room, or change the limit with --min-free-disk-mb",
        free >> 20,
        megabytes(needed),
        megabytes(least)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_full_disk_is_noticed() {
        let here = std::env::temp_dir();
        assert!(check(&here, 0, 1, "a test").is_ok());
        assert!(check(&here, 0, 0, "a test").is_ok());
        assert!(check(&here, u64::MAX, 0, "a test").is_ok());
        #[cfg(unix)]
        {
            let error = check(&here.join("not/made/yet"), 0, u64::MAX, "a test").unwrap_err();
            assert!(error.to_string().contains("Nothing was written"), "{error}");
        }
    }
}
