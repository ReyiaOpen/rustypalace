//! Tunnels and hallways of a palace in files. MemPalace keeps them beside the palace's folder, so
//! palaces with the same parent folder share them.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use chrono::Utc;
use rusqlite::{Connection, TransactionBehavior, params};
use serde_json::{Map, Value, json};

use super::facts::shared;
use super::lock::FileLock;
use super::{Local, replace};
use crate::text::{now_iso, parse_instant, sha256_hex};

const HALLWAYS: &str = "
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS hallways (
    id TEXT PRIMARY KEY, wing TEXT, entity_a TEXT, entity_b TEXT, co_occurrence_count,
    signature TEXT NOT NULL, record TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_hallways_wing ON hallways(wing);";
/// What use of a link changes. A link that is made again keeps it.
const USE: [&str; 4] = ["strength", "stability", "last_activated", "access_count"];

/// A pair of names that drawers mention together: in how many, and in which rooms.
pub type Pair = ((String, String), (i64, BTreeSet<String>));

fn used(record: &mut Map<String, Value>, at: &str) {
    for (key, value) in USE.iter().zip([json!(1.0), json!(1.0), at.into(), 0.into()]) {
        record.entry(*key).or_insert(value);
    }
}

impl Local {
    pub(super) fn beside(&self, name: &str) -> PathBuf {
        self.folder.with_file_name(name)
    }

    /// All tunnels, as MemPalace writes them.
    pub fn tunnels(&self) -> Result<Vec<Value>> {
        let path = self.beside("tunnels.json");
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
            Err(e) => bail!("cannot read {}: {e}", path.display()),
        };
        let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
        serde_json::from_slice(bytes).with_context(|| format!("{} is damaged", path.display()))
    }

    pub fn change_tunnels<T>(
        &self,
        change: impl FnOnce(&mut Vec<Value>) -> Result<T>,
    ) -> Result<T> {
        let path = self.beside("tunnels.json");
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        let _lock = FileLock::wait(&path, &self.state)?;
        let mut all = self.tunnels()?;
        let before = all.clone();
        let done = change(&mut all)?;
        if all != before {
            replace(&path, &serde_json::to_vec_pretty(&all)?)?;
        }
        Ok(done)
    }

    /// Opens the hallways. The first write takes over the file in which older versions of
    /// MemPalace kept them.
    fn hallways(&self) -> Result<Connection> {
        let mut db = shared(&self.beside("hallways.sqlite3"), HALLWAYS)?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let sql = "SELECT EXISTS (SELECT 1 FROM meta WHERE key = 'json_imported')";
        let old = self.beside("hallways.json");
        let mut taken = false;
        if !tx.query_row(sql, [], |r| r.get::<_, bool>(0))? {
            let records = self.old_hallways()?;
            for record in &records {
                put(&tx, record)?;
            }
            taken = old.is_file();
            let note = json!({
                "source": taken.then_some(&old), "records": records.len(), "at": now_iso(),
            });
            let sql = "INSERT INTO meta (key, value) VALUES ('json_imported', ?1)";
            tx.execute(sql, [note.to_string()])?;
        }
        tx.commit()?;
        if taken {
            let kept = format!("hallways.json.imported-{}", Utc::now().format("%Y%m%dT%H%M%SZ"));
            if let Err(e) = std::fs::rename(&old, self.beside(&kept)) {
                tracing::warn!("{} is no longer used, but stays there: {e}", old.display());
            }
        }
        Ok(db)
    }

    fn old_hallways(&self) -> Result<Vec<Value>> {
        read_old(&self.beside("hallways.json"))
    }
}

/// The hallways that an older version of MemPalace kept in one file.
fn read_old(path: &Path) -> Result<Vec<Value>> {
    let Ok(bytes) = std::fs::read(path) else { return Ok(vec![]) };
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
    let mut all: Value =
        serde_json::from_slice(bytes).with_context(|| format!("{} is damaged", path.display()))?;
    let list = if all["hallways"].is_array() { all["hallways"].take() } else { all };
    let Value::Array(list) = list else { bail!("{} is damaged", path.display()) };
    Ok(list.into_iter().filter(Value::is_object).collect())
}

fn read_records(path: &Path) -> Result<Vec<Value>> {
    let db = crate::import::sqlite::open(path)?;
    let mut find = db.prepare("SELECT record FROM hallways")?;
    let texts = find.query_map([], |r| r.get::<_, String>(0))?;
    let read = |text: rusqlite::Result<String>| anyhow::Ok(serde_json::from_str(&text?)?);
    texts.map(read).collect()
}

impl Local {
    /// Adds the hallways of a backup, from the file of this version of MemPalace or of an older one.
    pub(super) fn add_hallways(&self, new: &Path, old: &Path) -> Result<()> {
        let records = if new.is_file() { read_records(new)? } else { read_old(old)? };
        if records.is_empty() {
            return Ok(());
        }
        let _lock = FileLock::wait(&self.beside("hallways.json"), &self.state)?;
        let mut db = self.hallways()?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        records.iter().try_for_each(|record| put(&tx, record))?;
        tx.commit()?;
        Ok(())
    }

    /// The hallways of a wing or of all wings, the strongest first.
    pub fn list_hallways(&self, wing: Option<&str>) -> Result<Vec<Value>> {
        let path = self.beside("hallways.sqlite3");
        let mut out: Vec<Value> = if crate::import::sqlite::is_database(&path) {
            read_records(&path)?
        } else {
            self.old_hallways()?
        };
        out.retain(|h| wing.is_none_or(|w| h["wing"] == w));
        let text = |h: &Value| h["id"].as_str().unwrap_or_default().to_owned();
        out.sort_by_cached_key(|h| {
            (std::cmp::Reverse(h["co_occurrence_count"].as_i64().unwrap_or(0)), text(h))
        });
        Ok(out)
    }

    /// Replaces the hallways of a wing. Those that stay keep how much they were used.
    pub fn replace_hallways(&self, wing: &str, pairs: &[Pair]) -> Result<()> {
        let _lock = FileLock::wait(&self.beside("hallways.json"), &self.state)?;
        let mut db = self.hallways()?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut old: HashMap<String, Value> = HashMap::new();
        {
            let mut find = tx.prepare("SELECT id, record FROM hallways WHERE wing = ?1")?;
            let mut rows = find.query([wing])?;
            while let Some(row) = rows.next()? {
                let record = serde_json::from_str(&row.get::<_, String>(1)?)?;
                old.insert(row.get(0)?, record);
            }
        }
        let now = now_iso();
        for ((a, b), (count, rooms)) in pairs {
            let id = hallway_id(wing, a, b);
            let mut record = json!({
                "id": id, "wing": wing, "entity_a": a, "entity_b": b,
                "co_occurrence_count": count, "rooms": rooms, "label": label(a, b, *count, rooms),
                "created_at": now, "created_by": "auto",
            });
            let before = old.remove(&id);
            if let Some(before) = &before {
                let derived = ["entity_a", "entity_b", "co_occurrence_count", "rooms", "label"];
                if derived.iter().all(|key| before[key] == record[key]) {
                    continue;
                }
                for key in USE.iter().filter(|key| !before[**key].is_null()) {
                    record[*key] = before[*key].clone();
                }
            }
            if let Some(record) = record.as_object_mut() {
                used(record, &now);
            }
            put(&tx, &record)?;
        }
        for id in old.keys() {
            tx.execute("DELETE FROM hallways WHERE id = ?1", [id])?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn delete_hallway(&self, id: &str) -> Result<bool> {
        let _lock = FileLock::wait(&self.beside("hallways.json"), &self.state)?;
        Ok(self.hallways()?.execute("DELETE FROM hallways WHERE id = ?1", [id])? > 0)
    }

    /// Hallways follow from the drawers, so those of a renamed wing are made again.
    pub fn drop_hallways(&self, wings: &[&String]) -> Result<()> {
        let _lock = FileLock::wait(&self.beside("hallways.json"), &self.state)?;
        let db = self.hallways()?;
        for wing in wings {
            db.execute("DELETE FROM hallways WHERE wing = ?1", [wing])?;
        }
        Ok(())
    }
}

fn hallway_id(wing: &str, a: &str, b: &str) -> String {
    let (a, b) = if a <= b { (a, b) } else { (b, a) };
    let digest = sha256_hex(format!("{wing}::{a}::{b}").as_bytes());
    format!("hallway_{wing}_{a}_{b}_{}", &digest[..8])
}

fn label(a: &str, b: &str, count: i64, rooms: &BTreeSet<String>) -> String {
    let first: Vec<&str> = rooms.iter().take(3).map(String::as_str).collect();
    let mut list = if first.is_empty() { "(no room tags)".into() } else { first.join(", ") };
    if rooms.len() > 3 {
        list += &format!(", +{} more", rooms.len() - 3);
    }
    let (number, s) = match rooms.len() {
        0 => ("no".into(), "s"),
        1 => ("1".to_owned(), ""),
        n => (n.to_string(), "s"),
    };
    format!("{a} \u{2194} {b} (co-occur in {count} drawers across {number} room{s}: {list})")
}

/// Writes one record. MemPalace compares `signature` with one that it makes in Python's own way,
/// so it writes such a record again the next time it mines the wing, and loses nothing by that.
fn put(db: &Connection, record: &Value) -> Result<()> {
    let text = |key: &str| record[key].as_str().unwrap_or_default().to_owned();
    let id = match text("id") {
        id if id.is_empty() => hallway_id(&text("wing"), &text("entity_a"), &text("entity_b")),
        id => id,
    };
    db.execute(
        "INSERT INTO hallways (id, wing, entity_a, entity_b, co_occurrence_count, signature, record)
         VALUES (?1, ?2, ?3, ?4, ?5, 'rustypalace', ?6)
         ON CONFLICT (id) DO UPDATE SET wing = excluded.wing, entity_a = excluded.entity_a,
             entity_b = excluded.entity_b, co_occurrence_count = excluded.co_occurrence_count,
             signature = excluded.signature, record = excluded.record",
        params![
            id,
            text("wing"),
            text("entity_a"),
            text("entity_b"),
            record["co_occurrence_count"].as_i64(),
            record.to_string(),
        ],
    )?;
    Ok(())
}

// ---------------------------------------------------------------- tunnels

fn end_of(wing: &str, room: &str, drawer: Option<&str>) -> Value {
    let mut end = json!({"wing": wing, "room": room});
    if let Some(drawer) = drawer {
        end["drawer_id"] = drawer.into();
    }
    end
}

/// One tunnel to make: its id, its two ends and what it says.
pub struct Tunnel<'a> {
    pub id: String,
    pub source: (&'a str, &'a str, Option<&'a str>),
    pub target: (&'a str, &'a str, Option<&'a str>),
    pub label: String,
    pub kind: &'a str,
}

impl Tunnel<'_> {
    pub fn is_new(&self, all: &[Value]) -> bool {
        all.iter().all(|t| t["id"] != self.id)
    }

    /// Adds the tunnel, or brings the one with its id up to date.
    pub fn put(&self, all: &mut Vec<Value>) -> Value {
        let now = now_iso();
        let ends = [("source", self.source), ("target", self.target)];
        let Some(old) = all.iter_mut().find(|t| t["id"] == self.id) else {
            let mut new = json!({"id": self.id});
            for (side, (wing, room, drawer)) in ends {
                new[side] = end_of(wing, room, drawer);
            }
            new["label"] = self.label.as_str().into();
            new["kind"] = self.kind.into();
            new["created_at"] = now.as_str().into();
            if let Some(new) = new.as_object_mut() {
                used(new, &now);
            }
            all.push(new.clone());
            return new;
        };
        // The same tunnel may have been made from its other end.
        let known: Vec<Value> = [&old["source"], &old["target"]].into_iter().cloned().collect();
        for (side, (wing, room, drawer)) in ends {
            let before = known.iter().find(|e| e["wing"] == wing && e["room"] == room);
            let drawer = drawer.or(before.and_then(|e| e["drawer_id"].as_str()));
            old[side] = end_of(wing, room, drawer);
        }
        old["label"] = self.label.as_str().into();
        old["kind"] = self.kind.into();
        old["updated_at"] = now.into();
        old.clone()
    }
}

/// Counts the use of a tunnel, as MemPalace does: each use makes it stronger, and a use after an
/// hour of rest makes it last longer.
pub fn follow(tunnel: &mut Value) {
    let now = Utc::now();
    let number = |key: &str, other: f64| tunnel[key].as_f64().unwrap_or(other);
    let rested = tunnel["last_activated"]
        .as_str()
        .and_then(|t| parse_instant(t, "last_activated").ok())
        .is_none_or(|t| (now - t).num_seconds() >= 3_600);
    let strength = (number("strength", 1.0) + 0.05).min(5.0);
    let stability = number("stability", 1.0) + if rested { 0.1 } else { 0.0 };
    let count = tunnel["access_count"].as_i64().unwrap_or(0) + 1;
    tunnel["strength"] = strength.into();
    tunnel["stability"] = stability.into();
    tunnel["last_activated"] = now_iso().into();
    tunnel["access_count"] = count.into();
}

/// A tunnel in the words of this program's answers.
pub fn shown(tunnel: &Value) -> Value {
    let text = |key: &str, other: &str| tunnel[key].as_str().unwrap_or(other).to_owned();
    json!({
        "id": tunnel["id"], "source": tunnel["source"], "target": tunnel["target"],
        "label": text("label", ""), "kind": text("kind", "explicit"),
        "access_count": tunnel["access_count"].as_i64().unwrap_or(0),
        "created_at": text("created_at", ""),
    })
}

/// Moves tunnels to the new names of their wings. One that then has the same ends as another
/// joins it. Returns how many tunnels changed.
pub fn rename_wings(all: &mut Vec<Value>, renames: &BTreeMap<String, String>) -> usize {
    let is_moved = |t: &Value| {
        ["source", "target"]
            .iter()
            .any(|side| t[side]["wing"].as_str().is_some_and(|w| renames.contains_key(w)))
    };
    let (moved, mut kept): (Vec<Value>, Vec<Value>) = all.drain(..).partition(is_moved);
    let count = moved.len();
    for mut tunnel in moved {
        for side in ["source", "target"] {
            let new = tunnel[side]["wing"].as_str().and_then(|w| renames.get(w));
            if let Some(new) = new {
                tunnel[side]["wing"] = new.as_str().into();
            }
        }
        let end = |side: &str| {
            let text = |key: &str| tunnel[side][key].as_str().unwrap_or_default().to_owned();
            (text("wing"), text("room"))
        };
        let (a, b) = (end("source"), end("target"));
        if a == b {
            continue;
        }
        let id = crate::text::tunnel_id((&a.0, &a.1), (&b.0, &b.1));
        tunnel["id"] = id.as_str().into();
        match kept.iter_mut().find(|t| t["id"] == id) {
            Some(same) => {
                let uses = |t: &Value| t["access_count"].as_i64().unwrap_or(0);
                same["access_count"] = (uses(same) + uses(&tunnel)).into();
                let made = |t: &Value| t["created_at"].as_str().unwrap_or_default().to_owned();
                same["created_at"] = made(same).min(made(&tunnel)).into();
            }
            None => kept.push(tunnel),
        }
    }
    *all = kept;
    count
}
