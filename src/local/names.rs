//! The ids of the drawers in Chroma's vector index, by the numbers that the index knows them by.
//! Half a million of them take about 35 MB.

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
}

impl Names {
    pub fn read(folder: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(folder.join(NOTES)).with_context(|| format!("cannot open {NOTES}"))?;
        let mut names = Self::default();
        if names.scan(&bytes).is_none() {
            // Not in the form that Chroma writes now. The slower way knows every form.
            names = Self::default();
            for (id, label) in Notes::read(folder)?.id_to_label {
                names.push(&id, label).context("the list of ids is too long")?;
            }
        }
        names.text.shrink_to_fit();
        names.names.shrink_to_fit();
        names.names.sort_unstable_by_key(|n| n.label);
        Ok(names)
    }

    fn push(&mut self, id: &str, label: u32) -> Option<()> {
        let start = self.text.len().try_into().ok()?;
        self.text.push_str(id);
        self.names.push(Name { label, start, length: id.len().try_into().ok()? });
        Some(())
    }

    /// Reads the pairs of `id_to_label` straight from the pickled bytes, which is about ten times
    /// as fast as making all the lists in them. `None` when there is anything unexpected.
    fn scan(&mut self, bytes: &[u8]) -> Option<()> {
        let mut input = Pickle { bytes };
        while input.token()? != Token::Text("id_to_label") {}
        if input.token()? != Token::Dict {
            return None;
        }
        loop {
            match input.token()? {
                Token::Mark => {}
                Token::Text(id) => {
                    let Token::Number(label) = input.token()? else { return None };
                    self.push(id, label.try_into().ok()?)?;
                }
                Token::Items => {
                    // Another group of pairs begins with a mark. Anything else ends the list.
                    if input.bytes.first() != Some(&b'(') || input.bytes.get(1) != Some(&b'X') {
                        return Some(());
                    }
                    // The next key of the outer list begins in the same way, but is known.
                    let mut ahead = Pickle { bytes: input.bytes };
                    if [ahead.token()?, ahead.token()?].contains(&Token::Text("label_to_id")) {
                        return Some(());
                    }
                }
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

/// The parts of Python's pickle format that Chroma's list of ids is written with.
#[derive(PartialEq)]
enum Token<'a> {
    Text(&'a str),
    Number(i64),
    None,
    Dict,
    Mark,
    /// Puts what came since the last mark into the list before it.
    Items,
    Other,
}

struct Pickle<'a> {
    bytes: &'a [u8],
}

impl<'a> Pickle<'a> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (taken, rest) = self.bytes.split_first_chunk::<N>()?;
        self.bytes = rest;
        Some(*taken)
    }

    fn token(&mut self) -> Option<Token<'a>> {
        let [code] = self.take()?;
        Some(match code {
            b'X' => {
                let length = u32::from_le_bytes(self.take()?) as usize;
                let (text, rest) = self.bytes.split_at_checked(length)?;
                self.bytes = rest;
                Token::Text(std::str::from_utf8(text).ok()?)
            }
            b'J' => Token::Number(i32::from_le_bytes(self.take()?).into()),
            b'M' => Token::Number(u16::from_le_bytes(self.take()?).into()),
            b'K' => Token::Number(u8::from_le_bytes(self.take()?).into()),
            0x8a => {
                let [length] = self.take()?;
                let (digits, rest) = self.bytes.split_at_checked(length.into())?;
                self.bytes = rest;
                let mut all = [0; 8];
                all.get_mut(..digits.len())?.copy_from_slice(digits);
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
            assert!(Names::default().scan(&bytes).is_some(), "{count}");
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
