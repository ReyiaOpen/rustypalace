//! The ids of the drawers in Chroma's vector index, by the numbers that the index knows them by.
//! Half a million of them take about 35 MB.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, Result};

use super::index::{NOTES, Notes};

struct Name {
    label: u32,
    start: u32,
    length: u32,
}

#[derive(Default)]
pub struct Names {
    /// All ids, one after the other.
    text: String,
    /// Ordered by label.
    names: Vec<Name>,
    /// Positions in `names`, ordered by id. Made when an id is first looked up.
    order: OnceLock<Vec<u32>>,
    /// The highest label that was ever given.
    pub highest: u32,
}

impl Names {
    pub fn read(folder: &Path) -> Result<Self> {
        let file =
            File::open(folder.join(NOTES)).with_context(|| format!("cannot open {NOTES}"))?;
        let mut names = Self::default();
        if names.scan(BufReader::with_capacity(1 << 20, file)).is_none() {
            // Not in the form that Chroma writes now. The slower way knows every form.
            names = Self::default();
            let notes = Notes::read(folder)?;
            names.highest = notes.total_elements_added;
            for (id, label) in notes.id_to_label {
                names.add(&id, label)?;
            }
        }
        names.text.shrink_to_fit();
        names.names.shrink_to_fit();
        names.sort();
        Ok(names)
    }

    fn sort(&mut self) {
        self.names.sort_unstable_by_key(|n| n.label);
        self.order = OnceLock::new();
    }

    /// Adds an id that is not among them. It can be looked up after `sort`.
    pub fn add(&mut self, id: &str, label: u32) -> Result<()> {
        self.push(id, label).context("the list of ids is too long")
    }

    /// Takes out the ids with these labels.
    pub fn remove(&mut self, labels: &[u32]) {
        let gone: HashSet<u32> = labels.iter().copied().collect();
        self.names.retain(|name| !gone.contains(&name.label));
        self.order = OnceLock::new();
    }

    /// Writes the list for Chroma, as it is when all writes up to `number` are in the index.
    pub fn write(&self, folder: &Path, dimension: usize, number: u32) -> Result<()> {
        let mut out = BufWriter::with_capacity(1 << 20, File::create(folder.join(NOTES))?);
        out.write_all(b"\x80\x03}(")?;
        text(&mut out, "dimensionality")?;
        int(&mut out, dimension as u32)?;
        text(&mut out, "total_elements_added")?;
        int(&mut out, self.highest)?;
        text(&mut out, "max_seq_id")?;
        out.write_all(b"N")?; // Chroma has this number in its database.
        self.write_pairs(&mut out, "id_to_label", |out, name| {
            text(out, self.text(name))?;
            int(out, name.label)
        })?;
        self.write_pairs(&mut out, "label_to_id", |out, name| {
            int(out, name.label)?;
            text(out, self.text(name))
        })?;
        // The write that each drawer came with. Chroma does without, but not with one too high.
        self.write_pairs(&mut out, "id_to_seq_id", |out, name| {
            text(out, self.text(name))?;
            int(out, number)
        })?;
        out.write_all(b"u.")?;
        Ok(out.into_inner()?.sync_all()?)
    }

    fn write_pairs(
        &self,
        out: &mut Output,
        key: &str,
        pair: impl Fn(&mut Output, &Name) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        text(out, key)?;
        out.write_all(b"}")?;
        for some in self.names.chunks(1_000) {
            out.write_all(b"(")?;
            some.iter().try_for_each(|name| pair(out, name))?;
            out.write_all(b"u")?;
        }
        Ok(())
    }

    fn push(&mut self, id: &str, label: u32) -> Option<()> {
        let start = self.text.len().try_into().ok()?;
        self.text.push_str(id);
        self.names.push(Name { label, start, length: id.len().try_into().ok()? });
        self.highest = self.highest.max(label);
        Some(())
    }

    /// Reads the pairs of `id_to_label` straight from the pickled bytes, which is about ten times
    /// as fast as making all the lists in them. `None` when there is anything unexpected.
    fn scan(&mut self, input: impl BufRead) -> Option<()> {
        let mut input = Pickle { input, text: Vec::new() };
        loop {
            match input.token()? {
                Token::Text if input.text == b"id_to_label" => break,
                Token::Text if input.text == b"total_elements_added" => {
                    let Token::Number(highest) = input.token()? else { return None };
                    self.highest = highest.try_into().ok()?;
                }
                _ => {}
            }
        }
        if input.token()? != Token::Dict {
            return None;
        }
        let mut is_open = false;
        loop {
            match input.token()? {
                Token::Mark => is_open = true,
                // Another group of pairs begins with a mark. Anything else ends the list.
                _ if !is_open => return Some(()),
                Token::Text => match input.token_after()? {
                    Token::Number(label) => {
                        let id = std::str::from_utf8(&input.text).ok()?;
                        self.push(id, label.try_into().ok()?)?;
                    }
                    // This was the next key of the outer list.
                    Token::Dict => return Some(()),
                    _ => return None,
                },
                Token::Items => is_open = false,
                _ => return None,
            }
        }
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }

    fn text(&self, name: &Name) -> &str {
        &self.text[name.start as usize..(name.start + name.length) as usize]
    }

    pub fn id(&self, label: u32) -> Option<&str> {
        let found = self.names.binary_search_by_key(&label, |n| n.label).ok()?;
        Some(self.text(&self.names[found]))
    }

    pub fn label(&self, id: &str) -> Option<u32> {
        let order = self.order.get_or_init(|| {
            let mut order: Vec<u32> = (0..self.names.len() as u32).collect();
            order.sort_unstable_by_key(|n| self.text(&self.names[*n as usize]));
            order
        });
        let found = order.binary_search_by_key(&id, |n| self.text(&self.names[*n as usize]));
        Some(self.names[order[found.ok()?] as usize].label)
    }
}

type Output = BufWriter<File>;

/// Writes a text as Python's pickle format has it.
fn text(out: &mut Output, text: &str) -> std::io::Result<()> {
    out.write_all(b"X")?;
    out.write_all(&(text.len() as u32).to_le_bytes())?;
    out.write_all(text.as_bytes())
}

/// Writes a number.
fn int(out: &mut Output, number: u32) -> std::io::Result<()> {
    if number <= i32::MAX as u32 {
        out.write_all(b"J")?;
    } else {
        // With five bytes, as the highest bit of the last one is the sign.
        out.write_all(&[0x8a, 5])?;
    }
    out.write_all(&number.to_le_bytes())?;
    if number > i32::MAX as u32 { out.write_all(&[0]) } else { Ok(()) }
}

/// The parts of Python's pickle format that Chroma's list of ids is written with.
#[derive(PartialEq)]
enum Token {
    /// What it says is in `Pickle::text`.
    Text,
    Number(i64),
    None,
    Dict,
    Mark,
    /// Puts what came since the last mark into the list before it.
    Items,
    Other,
}

struct Pickle<R> {
    input: R,
    text: Vec<u8>,
}

impl<R: BufRead> Pickle<R> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let mut bytes = [0; N];
        self.input.read_exact(&mut bytes).ok()?;
        Some(bytes)
    }

    fn token(&mut self) -> Option<Token> {
        let [code] = self.take()?;
        if code != b'X' {
            return self.other(code);
        }
        let length = u32::from_le_bytes(self.take()?);
        self.text.clear();
        let read = self.input.by_ref().take(length.into()).read_to_end(&mut self.text).ok()?;
        (read == length as usize).then_some(Token::Text)
    }

    /// The token after a text, which stays as it is. `None` for another text.
    fn token_after(&mut self) -> Option<Token> {
        let [code] = self.take()?;
        self.other(code)
    }

    fn other(&mut self, code: u8) -> Option<Token> {
        Some(match code {
            b'J' => Token::Number(i32::from_le_bytes(self.take()?).into()),
            b'M' => Token::Number(u16::from_le_bytes(self.take()?).into()),
            b'K' => Token::Number(u8::from_le_bytes(self.take()?).into()),
            0x8a => {
                let [length] = self.take()?;
                let mut all = [0; 8];
                self.input.read_exact(all.get_mut(..length.into())?).ok()?;
                Token::Number(i64::from_le_bytes(all))
            }
            b'N' => Token::None,
            b'}' => Token::Dict,
            b'(' => Token::Mark,
            b'u' => Token::Items,
            0x80 => {
                self.take::<1>()?;
                Token::Other
            }
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chroma_reads_what_is_written() {
        for count in [0u32, 1, 1_000, 2_500] {
            let folder = tempfile::tempdir().unwrap();
            let mut names = Names::default();
            (1..=count).for_each(|n| names.add(&format!("drawer_ü{n}"), n * 2).unwrap());
            names.add("last", u32::MAX - 1).unwrap();
            names.remove(&[2]);
            names.write(folder.path(), 384, u32::MAX).unwrap();
            let notes = Notes::read(folder.path()).unwrap();
            assert_eq!((notes.dimensionality, notes.max_seq_id), (Some(384), None));
            assert_eq!(notes.total_elements_added, u32::MAX - 1);
            assert_eq!(notes.id_to_label.len(), count.max(1) as usize);
            assert_eq!(notes.label_to_id.len(), notes.id_to_label.len());
            assert_eq!(notes.id_to_seq_id.len(), notes.id_to_label.len());
            assert!(notes.id_to_seq_id.values().all(|n| *n == u64::from(u32::MAX)));
            for (id, label) in &notes.id_to_label {
                assert_eq!(&notes.label_to_id[label], id);
                assert!(id == "last" || *id == format!("drawer_ü{}", label / 2));
            }
            let again = Names::read(folder.path()).unwrap();
            assert_eq!((again.len(), again.highest), (names.len(), u32::MAX - 1));
            assert_eq!(again.label("last"), Some(u32::MAX - 1));
        }
    }

    #[test]
    fn both_ways_read_the_same_ids() {
        for count in [1usize, 2, 1_000, 1_001, 2_500] {
            let ids = (0..count).map(|i| (format!("drawer_ü{i}"), i as u32 * 3 + 1));
            let mut notes = Notes { id_to_label: ids.clone().collect(), ..Notes::default() };
            notes.dimensionality = Some(384);
            notes.total_elements_added = 7_501;
            notes.label_to_id = ids.clone().map(|(id, label)| (label, id)).collect();
            notes.id_to_seq_id = ids.clone().map(|(id, _)| (id, 1 << 40)).collect();
            let folder = tempfile::tempdir().unwrap();
            let bytes = serde_pickle::to_vec(&notes, Default::default()).unwrap();
            assert!(Names::default().scan(&bytes[..]).is_some(), "{count}");
            std::fs::write(folder.path().join(NOTES), bytes).unwrap();
            let names = Names::read(folder.path()).unwrap();
            assert_eq!(names.len(), count);
            for (id, label) in ids {
                assert_eq!(names.id(label), Some(id.as_str()));
                assert_eq!(names.label(&id), Some(label));
            }
            assert_eq!((names.id(2), names.label("drawer")), (None, None));
        }
    }
}
