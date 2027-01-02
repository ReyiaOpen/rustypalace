//! Puts the letters of a line in the order they are read, for writing that runs from the right.

use unicode_bidi::{BidiClass, BidiInfo, Level, bidi_class};

const PAIRS: [(char, char); 6] =
    [('(', ')'), ('[', ']'), ('{', '}'), ('<', '>'), ('«', '»'), ('‹', '›')];

/// Whether more letters run from the right than from the left.
pub fn from_right<'a>(lines: impl Iterator<Item = &'a str>) -> bool {
    let (mut right, mut left) = (0, 0);
    for c in lines.flat_map(str::chars) {
        match bidi_class(c) {
            BidiClass::R | BidiClass::AL => right += 1,
            BidiClass::L => left += 1,
            _ => {}
        }
    }
    right > left
}

/// Turns the letters as they stand on the page, from left to right, into text. Words and numbers
/// that run from the left keep their order. `from_right` is the direction of the whole page.
pub fn logical(line: &str, from_right: bool) -> String {
    if !line.chars().any(|c| matches!(bidi_class(c), BidiClass::R | BidiClass::AL)) {
        return line.to_owned();
    }
    let level = if from_right { Level::rtl() } else { Level::ltr() };
    let info = BidiInfo::new(line, Some(level));
    let mut text = String::with_capacity(line.len());
    for paragraph in &info.paragraphs {
        // The same rule leads from text to the page and back.
        let (levels, runs) = info.visual_runs(paragraph, paragraph.range.clone());
        for run in runs {
            if levels[run.start].is_rtl() {
                text.extend(line[run].chars().rev().map(mirrored));
            } else {
                text += &line[run];
            }
        }
    }
    text
}

/// A bracket that opens looks the other way in writing that runs from the right.
fn mirrored(c: char) -> char {
    let other = PAIRS.iter().find_map(|&(open, close)| match c {
        _ if c == open => Some(close),
        _ if c == close => Some(open),
        _ => None,
    });
    other.unwrap_or(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_from_the_right_become_text() {
        // Each is written here as it stands on the page.
        for (right, page, text) in [
            (true, "םולש", "שלום"),
            (true, ".2026 תנשב (בא) םולש", "שלום (אב) בשנת 2026."),
            (true, "PostgreSQL םע םולש", "שלום עם PostgreSQL"),
            (false, "The word םולש is Hebrew", "The word שלום is Hebrew"),
            (false, "plain (text) 12", "plain (text) 12"),
        ] {
            assert_eq!(logical(page, right), text);
        }
    }
}
