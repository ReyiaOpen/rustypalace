//! Files images, audio and video, for models that place them near text with the same meaning.
//!
//! The files stay where they are. The palace keeps their paths and vectors in a table of their
//! own, so ordinary search never meets them.

use std::path::Path;

use anyhow::{Result, bail, ensure};
use base64::Engine;
use serde_json::{Value, json};

use super::project::{self, Scan};
use super::{Busy, Options, map, source};
use crate::palace::Palace;
use crate::store::{Change, NewDrawer, Query};
use crate::text::{now_iso, sha256_hex, wing_slug};

/// A server takes the whole file in one request, a third larger than it is.
const MAX_FILE: u64 = 100 << 20;

const TYPES: &[(&str, &str, &str)] = &[
    ("png", "image", "image/png"),
    ("jpg", "image", "image/jpeg"),
    ("jpeg", "image", "image/jpeg"),
    ("webp", "image", "image/webp"),
    ("wav", "audio", "audio/x-wav"),
    ("mp3", "audio", "audio/mpeg"),
    ("m4a", "audio", "audio/mp4"),
    ("flac", "audio", "audio/flac"),
    ("mp4", "video", "video/mp4"),
    ("mov", "video", "video/quicktime"),
    ("m4v", "video", "video/x-m4v"),
    ("webm", "video", "video/webm"),
];

fn kind(path: &Path) -> Option<(&'static str, &'static str)> {
    let extension = path.extension()?.to_str()?.to_lowercase();
    TYPES.iter().find(|(e, ..)| *e == extension).map(|(_, kind, mime)| (*kind, *mime))
}

/// The file as part of a chat message, the form in which servers take media.
fn message(kind: &str, mime: &str, raw: &[u8]) -> Value {
    let data = base64::engine::general_purpose::STANDARD.encode(raw);
    let field = format!("{kind}_url");
    json!([{"role": "user", "content": [
        {"type": field, field: {"url": format!("data:{mime};base64,{data}")}}]}])
}

pub async fn mine(palace: &Palace, from: &str, o: Options) -> Result<Value> {
    let root = project::resolve(from)?;
    let folder = if root.is_dir() { root.clone() } else { root.with_file_name("") };
    let project = match o.wing.as_deref().map(str::trim).filter(|w| !w.is_empty()) {
        Some(wing) => wing.to_owned(),
        None => folder.file_name().unwrap_or_default().to_string_lossy().into_owned(),
    };
    let wing = Some(wing_slug(&project)).filter(|w| !w.is_empty()).unwrap_or("media".into());
    if let Some(id) = &o.related_drawer {
        ensure!(!palace.store.resolve(id).await?.is_empty(), "there is no drawer {id}");
    }
    let mut skipped = Vec::new();
    let mut files = if root.is_dir() {
        let scan = Scan {
            no_gitignore: o.no_gitignore,
            include: o.include_ignored.clone(),
            exclude: vec![],
        };
        project::walk(&root, &scan, &|p| kind(p).is_some(), &mut skipped)
    } else {
        ensure!(kind(&root).is_some(), "{from} is not an image, audio or video file");
        vec![root.clone()]
    };
    files.retain(|f| {
        let inside = f.strip_prefix(&folder).unwrap_or(f);
        !inside.iter().any(|part| part.to_string_lossy().starts_with('.'))
    });
    let embedder = palace.embedder().await?;
    let _lock = match o.dry_run {
        true => None,
        false => Some(palace.store.mining_lock().await?.ok_or(Busy)?),
    };
    let (mut filed, mut unchanged, mut failed) = (0, 0, Vec::new());
    for path in files {
        if o.limit > 0 && filed >= o.limit {
            break;
        }
        let name = path.to_string_lossy().into_owned();
        let Some((kind, mime)) = kind(&path) else { continue };
        let id = format!("media_{}", sha256_hex(name.as_bytes()));
        let old = palace.assets.get(std::slice::from_ref(&id)).await?.pop();
        let read = || -> Result<_> {
            let meta = std::fs::metadata(&path)?;
            let since = meta.modified()?.duration_since(std::time::UNIX_EPOCH)?;
            Ok((meta.len(), since.as_nanos() as i64))
        };
        let (size, mtime) = match read() {
            Ok(found) => found,
            Err(e) => {
                failed.push(format!("{name}: {e:#}"));
                continue;
            }
        };
        let related = o.related_drawer.as_deref();
        let same = old.as_ref().is_some_and(|d| {
            d.metadata.get("file_mtime_ns") == Some(&mtime.into())
                && d.metadata.get("file_size_bytes") == Some(&size.into())
                && d.meta("embedding_identity") == embedder.name()
                && d.meta("wing") == wing
                && related.is_none_or(|r| d.meta("related_drawer_id") == r)
        });
        if same {
            unchanged += 1;
            continue;
        }
        if o.dry_run {
            filed += 1;
            continue;
        }
        let vector = async {
            let (raw, _) = source::read_bytes(&path, MAX_FILE)?;
            embedder.embed_message(message(kind, mime, &raw)).await
        };
        let vector = match vector.await {
            Ok(vector) => vector,
            Err(e) => {
                failed.push(format!("{name}: {e:#}"));
                if filed == 0 && failed.len() == 5 {
                    bail!("no file could be embedded: {}", failed.join("; "));
                }
                continue;
            }
        };
        let title = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let now = now_iso();
        let since = old.as_ref().map(|d| d.meta("filed_at")).filter(|t| !t.is_empty());
        let related = related.or(old.as_ref().map(|d| d.meta("related_drawer_id")));
        let modified = chrono::DateTime::from_timestamp_nanos(mtime).to_rfc3339();
        let mut meta = map(json!({
            "asset_id": id, "source_id": format!("source_{}", sha256_hex(folder.to_string_lossy().trim_end_matches('/').as_bytes())),
            "source_path": name, "source_file": name, "media_type": kind, "mime_type": mime,
            "title": title, "project": project, "wing": wing, "room": "media",
            "inferred_wing": if kind == "audio" { "audio" } else { "visual" },
            "file_size_bytes": size, "file_mtime_ns": mtime, "file_modified_at": modified,
            "file_exists": true, "related_drawer_id": related,
            "embedding_model": embedder.name(), "embedding_identity": embedder.name(),
            "embedding_dimension": vector.len(), "indexed_at": now, "last_modified": now,
            "filed_at": since.unwrap_or(&now),
        }));
        meta.retain(|_, v| !v.is_null() && *v != "");
        let label = kind[..1].to_uppercase() + &kind[1..];
        let row = NewDrawer { id, document: format!("{label} asset: {title}"), metadata: meta };
        palace.assets.upsert(embedder.name(), &[row], vec![vector], Change::default()).await?;
        filed += 1;
    }
    ensure!(
        filed + unchanged > 0 || failed.is_empty(),
        "no file could be embedded: {}",
        failed.join("; ")
    );
    Ok(json!({
        "success": failed.is_empty(), "wing": wing, "mode": "media", "dry_run": o.dry_run,
        "files_filed": filed, "files_unchanged": unchanged, "files_failed": failed.len(),
        "failed": failed, "skipped": skipped,
    }))
}

impl Palace {
    /// Media near a vector, in the form of search results.
    pub async fn media_hits(
        &self,
        vector: &[f32],
        limit: i64,
        query: &Query,
    ) -> Result<Vec<Value>> {
        let Some(dimension) = self.assets.dimension().await? else { return Ok(vec![]) };
        ensure!(dimension == vector.len(), "media was filed with another embedding model");
        let rows = self.assets.nearest(vector, limit, query).await?;
        let hits = rows.into_iter().map(|d| {
            let path = d.meta("source_path");
            let distance = d.distance.unwrap_or(2.0);
            json!({
                "result_type": "asset", "asset_id": d.id, "text": d.document,
                "wing": d.meta("wing"), "room": d.meta("room"), "media_type": d.meta("media_type"),
                "mime_type": d.meta("mime_type"), "title": d.meta("title"),
                "source_file": d.meta("title"), "source_path": path,
                "drawer_id": d.metadata.get("related_drawer_id"),
                "available": std::path::Path::new(path).is_file(), "created_at": d.meta("filed_at"),
                "similarity": (1000.0 * (1.0 - distance).max(0.0)).round() / 1000.0,
                "distance": (10_000.0 * distance).round() / 10_000.0, "matched_via": "vector",
            })
        });
        Ok(hits.collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_becomes_a_message() {
        assert_eq!(kind(Path::new("a/B.JPG")), Some(("image", "image/jpeg")));
        assert_eq!(kind(Path::new("a.txt")), None);
        let made = message("audio", "audio/flac", b"abc");
        let part = &made[0]["content"][0];
        assert_eq!(part["audio_url"]["url"], "data:audio/flac;base64,YWJj");
        assert_eq!(part["type"], "audio_url");
    }
}
