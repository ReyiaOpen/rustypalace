//! Tells older encodings apart by how well their letters fit together.

use std::collections::HashSet;

use chardetng::{EncodingDetector, Iso2022JpDetection, Utf8Detection};
use encoding_rs::{
    IBM866, ISO_8859_3, ISO_8859_16, KOI8_U, MACINTOSH, WINDOWS_874, WINDOWS_1251, WINDOWS_1252,
    WINDOWS_1253, WINDOWS_1255, WINDOWS_1256, X_MAC_CYRILLIC,
};

use super::Encoding::{self, Page, Web};
use super::{ROWS, Row};

/// The letters of each script, from the most to the least common, and the signs of ordinary text.
const LETTERS: [&str; 5] = [
    "éäüöáóíàèãçêñåøßâôúõîûùòìëïæœąęłżśćńźčšžřěýůőűășşțţğıđāēīūģķļņėįųðþťďňľĺŕÿĉĝŝŭĥĵħġċŵŷ",
    "оеаинтсрвлкмдпуяыьгзбчйхжшюцщэфъёіїєґўјљњћђџѓќѕ",
    "αοιετσνηυρπκμλςωήίόάγδέύχθώφβξζψϊϋΐΰ",
    "اليمونرتبةعدسفهكقأحجشطصخإذزىئضغثآءظؤ",
    "יוהלאתמרבשנדםעחקפגכטסצזןךץףש",
];
const SIGNS: &str = "’“”–—…‘„«»·•°§©®™€£¥¢²³¹½¼¾±×÷º¿¡µª¬†‡¶¯\u{a0}\u{ad}№";

/// Files with this many different places with letters show their encoding clearly.
const CLEAR: usize = 20;

/// A byte with the ones before and after it.
type Place = [u8; 3];

/// Finds the encoding of text that is not UTF-8. It is Windows-1252 unless that reads badly.
pub fn guess(raw: &[u8]) -> Encoding {
    // Mainframes have other bytes for the space and the end of a line.
    let spaces = raw.iter().filter(|b| **b == 0x40).count();
    if spaces * 20 >= raw.len() && !raw.contains(&b' ') && !raw.contains(&b'\n') {
        let places = places(raw, |_| true);
        let pages = ROWS.iter().filter(|r| r.chars.len() == 192).map(Page);
        return best(&places, pages.map(|e| (e, 0.0)));
    }
    let mut detector = EncodingDetector::new(Iso2022JpDetection::Deny);
    detector.feed(raw, true);
    let found = detector.guess(None, Utf8Detection::Deny);
    let places = places(raw, |b| !b.is_ascii());
    let western = chars(Web(WINDOWS_1252));
    let west = fit(&places, &western);
    if west >= places.len() as f32 {
        // Signs alone fit everywhere, and a few letters often do.
        let letters = places.iter().filter(|p| is_letter(western[usize::from(p[1])])).count();
        let better = found.is_single_byte() && fit(&places, &chars(Web(found))) > 1.3 * west + 10.0;
        return Web(if letters >= CLEAR || better { found } else { WINDOWS_1252 });
    }
    if !found.is_single_byte() || found == WINDOWS_874 {
        return Web(found);
    }
    let first = [(WINDOWS_1252, 6.0), (found, 2.0)];
    let usual = [
        MACINTOSH,
        X_MAC_CYRILLIC,
        WINDOWS_1251,
        WINDOWS_1253,
        WINDOWS_1255,
        WINDOWS_1256,
        KOI8_U,
        IBM866,
    ];
    let rare = [ISO_8859_3, ISO_8859_16].map(|e| (e, -2.0));
    let web = first.into_iter().chain(usual.map(|e| (e, 0.0))).chain(rare);
    let pages = ROWS.iter().filter(|r| r.is_ascii());
    let ahead = |r: &Row| if ["cp437", "cp850"].contains(&r.name) { 0.0 } else { -2.0 };
    let pages = pages.map(|r| (Page(r), ahead(r)));
    best(&places, web.map(|(e, ahead)| (Web(e), ahead)).chain(pages))
}

/// The encoding that fits best. Each comes with what it has ahead of the others.
fn best(places: &[Place], encodings: impl Iterator<Item = (Encoding, f32)>) -> Encoding {
    let scored = encodings.map(|(e, ahead)| (fit(places, &chars(e)) + ahead, e));
    // The first one of those that fit as well.
    let found = scored.reduce(|a, b| if b.0 > a.0 { b } else { a });
    found.map_or(Web(WINDOWS_1252), |(_, e)| e)
}

/// What each byte stands for.
fn chars(encoding: Encoding) -> [char; 256] {
    let char = |byte: usize| encoding.text(&[byte as u8]).chars().next().unwrap_or('\u{fffd}');
    std::array::from_fn(char)
}

/// The different places of bytes. Those that come often say no more than others.
fn places(raw: &[u8], wanted: impl Fn(&u8) -> bool) -> Vec<Place> {
    let at = |i: Option<usize>| i.and_then(|i| raw.get(i)).copied().unwrap_or(b'\n');
    let all = raw.iter().enumerate().filter(|(_, b)| wanted(b));
    let all = all.map(|(i, b)| [at(i.checked_sub(1)), *b, at(Some(i + 1))]);
    let mut seen = HashSet::new();
    all.filter(|place| seen.insert(*place)).take(4000).collect()
}

fn fit(places: &[Place], chars: &[char; 256]) -> f32 {
    places.iter().map(|place| fits(place.map(|b| chars[usize::from(b)]))).sum()
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic() && !"µªº".contains(c)
}

fn script(c: char) -> usize {
    match c {
        '\u{0370}'..='\u{03ff}' => 2,
        '\u{0400}'..='\u{052f}' => 1,
        '\u{0590}'..='\u{05ff}' => 4,
        '\u{0600}'..='\u{06ff}' | '\u{fb50}'..='\u{feff}' => 3,
        _ => 0,
    }
}

/// Whether a character is a vowel or an accent of its own, in Hebrew, Arabic and Vietnamese.
fn is_mark(c: char) -> bool {
    matches!(c, '\u{300}'..='\u{36f}' | '\u{591}'..='\u{5c7}' | '\u{64b}'..='\u{652}')
}

/// How well a character fits between two others.
pub(super) fn fits([before, c, after]: [char; 3]) -> f32 {
    let (left, right) = (before.is_alphabetic(), after.is_alphabetic());
    let is_line = |c: char| matches!(c, '\u{2500}'..='\u{25a0}');
    let accented = |c: char| !c.is_ascii() && script(c) == 0 && c.is_alphabetic();
    if c.is_control() || c == '\u{fffd}' {
        -8.0
    } else if matches!(c, '\u{3000}'..='\u{3011}' | '\u{3041}'..='\u{30ff}') {
        2.5
    } else if matches!(c, '\u{4e00}'..='\u{9fff}' | '\u{ac00}'..='\u{d7a3}' | '\u{ff00}'..) {
        1.5
    } else if is_mark(c) {
        if left || is_mark(before) { 1.5 } else { -4.0 }
    } else if c.is_ascii_alphanumeric() {
        1.0
    } else if is_letter(c) {
        let other = |n: char| n.is_alphabetic() && script(n) != script(c);
        let turns = c.is_uppercase() && before.is_lowercase();
        if other(before) || other(after) || turns || c.is_lowercase() && after.is_uppercase() {
            return -4.0;
        }
        // No language has three of them in a row.
        if [before, c, after].into_iter().all(accented) {
            return -3.0;
        }
        // The dotted capital of Turkish is a plain letter when it is small.
        let small = if c == 'İ' { 'ı' } else { c.to_lowercase().next().unwrap_or(c) };
        let list = LETTERS[script(c)];
        let Some(rank) = list.chars().position(|l| l == small) else { return -1.0 };
        // Most text is in small letters.
        let small = if c.is_uppercase() { 0.0 } else { 0.5 };
        small + 2.5 * (1.0 - rank as f32 / list.chars().count() as f32)
    } else if is_line(c) {
        let beside = |n: char| is_line(n) || n.is_whitespace();
        if beside(before) && beside(after) { 1.5 } else { -2.0 }
    } else if left && right {
        if "’·•\u{ad}—–\u{a0}µ×…²³±-'_./:@&".contains(c) { 1.5 } else { -4.0 }
    } else if c.is_ascii() || SIGNS.contains(c) {
        1.5
    } else {
        -1.0
    }
}
