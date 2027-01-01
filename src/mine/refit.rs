//! Works out what has to change in the drawers of one document, so that as little as possible is
//! embedded again. Nothing here reads or writes the palace.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::Path;

use serde_json::{Map, Value, json};

use super::code::{self, Cut};
use super::project::{self, Names, Piece};
use crate::documents::Document;
use crate::store::{Drawer, NewDrawer};
use crate::text::{chunk_drawer_id, displaced_id};

/// What `ingest_mode` says on the drawers made here.
pub const MODE: &str = "miner";

/// The room of a document that names none and has no drawers yet.
const ROOM: &str = "general";

/// Text between two drawers of another program that is shorter than this, without its spaces, is
/// taken for what that program left out on purpose, such as a rule or a page number.
const GAP: usize = 50;

/// A document as its miner sent it.
#[derive(Clone, Debug, PartialEq)]
pub struct Sent {
    pub source: String,
    pub wing: String,
    pub room: Option<String>,
    /// `None` only says that the document is still there.
    pub text: Option<String>,
    pub version: Option<String>,
    /// What the miner wants on each drawer.
    pub fields: Map<String, Value>,
}

/// What all documents of a run are cut with.
pub struct Cutter {
    pub names: Names,
    pub miner: String,
    pub agent: String,
    pub now: String,
    pub size: usize,
    pub overlap: usize,
    pub split_code: bool,
}

/// What to do for one document.
#[derive(Default)]
pub struct Plan {
    /// Drawers to embed and store.
    pub new: Vec<NewDrawer>,
    /// Drawers that keep their text and vector.
    pub restamp: Vec<(String, Map<String, Value>)>,
    pub delete: Vec<String>,
    /// What to remember of the document.
    pub document: Document,
}

fn same(a: &Map<String, Value>, b: &Map<String, Value>) -> bool {
    let differ = |(k, v): (&String, &Value)| k != "last_modified" && b.get(k) != Some(v);
    let count = |m: &Map<String, Value>| m.keys().filter(|k| *k != "last_modified").count();
    count(a) == count(b) && !a.iter().any(differ)
}

/// Text without its white space, and where each byte of that was.
fn squeeze(text: &str) -> (String, Vec<usize>) {
    let (mut out, mut places) = (String::with_capacity(text.len()), Vec::with_capacity(text.len()));
    for (at, c) in text.char_indices().filter(|(_, c)| !c.is_whitespace()) {
        out.push(c);
        places.extend(at..at + c.len_utf8());
    }
    (out, places)
}

/// The parts of `text` that no drawer holds, or `None` if some drawer holds something else. White
/// space is not compared, because programs trim and join lines in their own ways.
fn gaps(text: &str, drawers: &[Drawer]) -> Option<Vec<Range<usize>>> {
    let (all, places) = squeeze(text);
    let (mut held, mut from) = (Vec::new(), 0);
    for drawer in drawers {
        let (part, _) = squeeze(&drawer.document);
        // The next one is usually further on, and can overlap this one.
        let at = all[from..].find(&part).map(|i| from + i).or_else(|| all.find(&part))?;
        held.push(at..at + part.len());
        from = at;
    }
    held.sort_by_key(|r| r.start);
    held.push(all.len()..all.len());
    let (mut out, mut end) = (Vec::new(), 0);
    for range in held {
        if range.start > end && all[end..range.start].chars().count() >= GAP {
            out.push(places[end]..places[range.start - 1] + 1);
        }
        end = end.max(range.end);
    }
    Some(out)
}

impl Cutter {
    /// Cuts source code along its structure, and other text by its paragraphs and lines.
    fn cut(&self, source: &str, text: &str) -> (Option<&'static str>, Vec<Piece>) {
        let path = Path::new(source);
        let cut = Cut { size: self.size, overlap: self.overlap, min: 50 };
        let language = self.split_code.then(|| code::language(path, text)).flatten();
        if let Some(language) = language
            && let Some(pieces) = code::split(language, path, text, cut).filter(|p| !p.is_empty())
        {
            return (Some(language), pieces);
        }
        // The miner chose to send it, so no text is too short to keep.
        (None, project::chunk(text, self.size, self.overlap, 1))
    }

    fn metadata(
        &self,
        sent: &Sent,
        room: &str,
        index: usize,
        language: Option<&str>,
        piece: &Piece,
    ) -> Map<String, Value> {
        let mut meta = super::map(json!({
            "wing": sent.wing, "room": room, "hall": project::hall(&piece.text),
            "source_file": sent.source, "chunk_index": index, "added_by": self.agent,
            "filed_at": self.now, "ingest_mode": MODE,
            "line_start": piece.first, "line_end": piece.last,
        }));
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
        meta.extend(sent.fields.clone());
        meta
    }

    /// Plans for a document whose `text` has the hash `digest`. `known` is what is remembered of
    /// it, and `stored` are its drawers.
    pub fn plan(
        &self,
        sent: &Sent,
        text: &str,
        digest: String,
        known: Option<&Document>,
        mut stored: Vec<Drawer>,
    ) -> Plan {
        stored.sort_by(|a, b| a.chunk_index().cmp(&b.chunk_index()).then_with(|| a.id.cmp(&b.id)));
        let room = (sent.room.clone())
            .or_else(|| known.map(|k| k.room.clone()))
            .or_else(|| stored.first().map(|d| d.meta("room").to_owned()))
            .filter(|room| !room.is_empty())
            .unwrap_or_else(|| ROOM.into());
        let mut plan = Plan {
            document: Document {
                source: sent.source.clone(),
                miner: self.miner.clone(),
                wing: sent.wing.clone(),
                room,
                version: sent.version.clone(),
                digest,
                fields: sent.fields.clone(),
                ..Document::default()
            },
            ..Plan::default()
        };
        // Nothing has to be cut if the text is the one the drawers were made from.
        let intact = known
            .is_some_and(|k| k.digest == plan.document.digest && k.drawers == stored.len() as i64);
        let foreign = known.is_none() && stored.iter().any(|d| d.meta("ingest_mode") != MODE);
        let missing = match intact {
            true => Some(vec![]),
            false if foreign => gaps(text, &stored),
            false => None,
        };
        match missing {
            Some(missing) => self.keep(&mut plan, sent, text, known, &stored, missing),
            None => self.replace(&mut plan, sent, text, known, stored),
        }
        plan
    }

    /// Keeps all drawers, with what the miner now says about them, and files the `missing` text.
    fn keep(
        &self,
        plan: &mut Plan,
        sent: &Sent,
        text: &str,
        known: Option<&Document>,
        stored: &[Drawer],
        missing: Vec<Range<usize>>,
    ) {
        for drawer in stored {
            let mut meta = drawer.metadata.clone();
            for field in known.iter().flat_map(|k| k.fields.keys()) {
                meta.remove(field);
            }
            meta.extend(sent.fields.clone());
            if !is_moved(drawer, known) {
                meta.insert("wing".into(), sent.wing.clone().into());
                if let Some(room) = &sent.room {
                    meta.insert("room".into(), room.clone().into());
                }
            }
            if !same(&meta, &drawer.metadata) {
                meta.insert("last_modified".into(), self.now.clone().into());
                plan.restamp.push((drawer.id.clone(), meta));
            }
            if known.is_none() && drawer.meta("entities").is_empty() {
                plan.document.names.push(self.names.entities(&drawer.document));
            }
        }
        plan.document.names.retain(|names| !names.is_empty());
        if let Some(known) = known {
            plan.document.names = known.names.clone();
        }
        let mut used: HashSet<String> = stored.iter().map(|d| d.id.clone()).collect();
        let last = stored.iter().map(Drawer::chunk_index).max().unwrap_or(0);
        let mut index = last.max(stored.len() as i64 - 1) as usize;
        for range in missing {
            let above = text[..range.start].matches('\n').count();
            for mut piece in project::chunk(&text[range], self.size, self.overlap, 1) {
                index += 1;
                (piece.first, piece.last) = (piece.first + above, piece.last + above);
                let metadata = self.metadata(sent, &plan.document.room, index, None, &piece);
                let id = free_id(sent, &plan.document.room, index, &mut used);
                plan.new.push(NewDrawer { id, document: piece.text, metadata });
            }
        }
        plan.document.drawers = (stored.len() + plan.new.len()) as i64;
    }

    /// Cuts the document again. A drawer whose text is still a piece of it keeps id and vector.
    fn replace(
        &self,
        plan: &mut Plan,
        sent: &Sent,
        text: &str,
        known: Option<&Document>,
        stored: Vec<Drawer>,
    ) {
        let (language, pieces) = self.cut(&sent.source, text);
        let mut by_text: HashMap<&str, Vec<&Drawer>> = HashMap::new();
        for drawer in stored.iter().rev() {
            by_text.entry(&drawer.document).or_default().push(drawer);
        }
        let old: Vec<Option<&Drawer>> =
            pieces.iter().map(|p| by_text.get_mut(p.text.as_str())?.pop()).collect();
        let mut used: HashSet<String> = old.iter().flatten().map(|d| d.id.clone()).collect();
        plan.document.drawers = pieces.len() as i64;
        for (index, (piece, old)) in pieces.into_iter().zip(old).enumerate() {
            let mut meta = self.metadata(sent, &plan.document.room, index, language, &piece);
            let Some(old) = old else {
                let id = free_id(sent, &plan.document.room, index, &mut used);
                plan.new.push(NewDrawer { id, document: piece.text, metadata: meta });
                continue;
            };
            // A drawer that somebody moved stays where they put it.
            let kept: &[&str] =
                if is_moved(old, known) { &["filed_at", "wing", "room"] } else { &["filed_at"] };
            for key in kept {
                if let Some(value) = old.metadata.get(*key) {
                    meta.insert((*key).into(), value.clone());
                }
            }
            if !same(&meta, &old.metadata) {
                meta.insert("last_modified".into(), self.now.clone().into());
                plan.restamp.push((old.id.clone(), meta));
            }
        }
        plan.delete = stored.into_iter().map(|d| d.id).filter(|id| !used.contains(id)).collect();
    }
}

/// Whether somebody moved a drawer since the miner filed it. It is not known before the first run.
fn is_moved(drawer: &Drawer, known: Option<&Document>) -> bool {
    known.is_some_and(|k| drawer.meta("wing") != k.wing || drawer.meta("room") != k.room)
}

/// An id for a new drawer. Its own can be held by a drawer that is now further down.
fn free_id(sent: &Sent, room: &str, index: usize, used: &mut HashSet<String>) -> String {
    let mut id = chunk_drawer_id(&sent.wing, room, &sent.source, index);
    while !used.insert(id.clone()) {
        id = displaced_id(&id);
    }
    id
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drawer(text: &str, index: usize) -> Drawer {
        let metadata = super::super::map(json!({"chunk_index": index}));
        Drawer { id: index.to_string(), document: text.into(), metadata, distance: None }
    }

    #[test]
    fn text_between_drawers_is_found() {
        let (a, b, c) = ("alpha ü beta ".repeat(9), "gamma delta ".repeat(9), "tail ".repeat(20));
        let text = format!("{a}\r\n\r\n{b}\n---\n{c}");
        let of = |parts: &[&str]| {
            let drawers: Vec<_> = parts.iter().enumerate().map(|(i, t)| drawer(t, i)).collect();
            let found = gaps(&text, &drawers)?;
            Some(found.into_iter().map(|r| text[r].to_owned()).collect::<Vec<_>>())
        };
        // Overlaps, other white space and the rule in between do not matter.
        let joined = format!("{}\n{}", &a[20..], b.trim());
        assert_eq!(of(&[&a, &joined, &c]), Some(vec![]));
        assert_eq!(of(&[&a, &b]).unwrap(), [format!("---\n{}", c.trim())]);
        assert_eq!(of(&[&b, &c]).unwrap(), [a.trim()]);
        assert_eq!(of(&[&a, "something else"]), None);
    }
}
