//! Turns the bytes of a file into text, whatever its encoding is.

mod guess;
mod mend;

use std::sync::LazyLock;

use anyhow::{Context, Result, ensure};
use encoding_rs::{GB18030, ISO_2022_JP, UTF_16BE, UTF_16LE, WINDOWS_1252};
use regex::bytes::Regex;

pub use mend::{STAND_INS, is_suspect, mend};

/// How much of a file is looked at to find its encoding.
const SAMPLE: usize = 1 << 20;

/// The largest file that is read again when it is partly UTF-16, which takes ten times its size in
/// memory.
const MENDED: usize = 32 << 20;

/// A line of `data/encodings.tsv`.
pub struct Row {
    name: &'static str,
    /// Other names without their punctuation, and numbers of code pages.
    also: &'static str,
    /// What the last bytes stand for, if browsers do not know the encoding. The other bytes are
    /// ASCII, or control characters of mainframes. `\u{fffd}` is a byte without a character.
    chars: Vec<char>,
}

static ROWS: LazyLock<Vec<Row>> = LazyLock::new(|| {
    let row = |line: &'static str| {
        let mut parts = line.split('\t');
        let mut next = || parts.next().unwrap_or_default();
        Row { name: next(), also: next(), chars: next().chars().collect() }
    };
    include_str!("../../data/encodings.tsv").lines().map(row).collect()
});

impl Row {
    fn is_ascii(&self) -> bool {
        self.chars.len() == 128
    }

    fn char(&self, byte: u8) -> char {
        match usize::from(byte).checked_sub(256 - self.chars.len()) {
            Some(at) => self.chars[at],
            None if self.is_ascii() => byte.into(),
            None => match byte {
                0x05 => '\t',
                0x0c | 0x0d => byte.into(),
                0x15 | 0x25 => '\n',
                0 => '\0',
                _ => '\u{fffd}',
            },
        }
    }
}

#[derive(Clone, Copy)]
pub enum Encoding {
    /// One that browsers know.
    Web(&'static encoding_rs::Encoding),
    /// One of DOS, of old Macs or of mainframes, with a byte for each character.
    Page(&'static Row),
    Utf32 {
        big: bool,
    },
}

impl Encoding {
    /// Finds an encoding by any of its usual names.
    pub fn named(name: &str) -> Result<Self> {
        let plain = |name: &str| {
            let letters = name.chars().filter(char::is_ascii_alphanumeric);
            letters.map(|c| c.to_ascii_lowercase()).collect::<String>()
        };
        let full = plain(name);
        // Such as `cp932`, `IBM437` and `windows-1252`.
        let number = ["cp", "ibm", "windows", "ms"].iter().find_map(|p| full.strip_prefix(p));
        let number = number.filter(|n| n.bytes().all(|b| b.is_ascii_digit()));
        let wanted = number.unwrap_or(&full);
        let is_it = |r: &&Row| plain(r.name) == wanted || r.also.split(' ').any(|n| n == wanted);
        let label = match ROWS.iter().find(is_it) {
            Some(Row { name: "utf-32le", .. }) => return Ok(Self::Utf32 { big: false }),
            Some(Row { name: "utf-32be", .. }) => return Ok(Self::Utf32 { big: true }),
            Some(row) if !row.chars.is_empty() => return Ok(Self::Page(row)),
            Some(row) => row.name,
            None => name.trim(),
        };
        let web = encoding_rs::Encoding::for_label_no_replacement(label.as_bytes());
        web.map(Self::Web).with_context(|| {
            let known: Vec<&str> = ROWS.iter().map(|r| r.name).collect();
            format!("the encoding {name:?} is not known; these are: {}", known.join(", "))
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Web(encoding) => {
                let is_it = |r: &&Row| r.name.eq_ignore_ascii_case(encoding.name());
                ROWS.iter().find(is_it).map_or(encoding.name(), |r| r.name)
            }
            Self::Page(row) => row.name,
            Self::Utf32 { big: false } => "utf-32le",
            Self::Utf32 { big: true } => "utf-32be",
        }
    }

    /// Whether characters take two or four bytes.
    fn is_wide(self) -> bool {
        matches!(self, Self::Utf32 { .. }) || [UTF_16LE, UTF_16BE].map(Self::Web).contains(&self)
    }

    /// The text. What cannot be read becomes `\u{fffd}`.
    pub fn text(self, raw: &[u8]) -> String {
        match self {
            Self::Web(encoding) => encoding.decode_without_bom_handling(raw).0.into_owned(),
            Self::Page(row) => raw.iter().map(|b| row.char(*b)).collect(),
            Self::Utf32 { big } => {
                let unit = |four: [u8; 4]| match big {
                    true => u32::from_be_bytes(four),
                    false => u32::from_le_bytes(four),
                };
                let read = |four: &[u8; 4]| char::from_u32(unit(*four)).unwrap_or('\u{fffd}');
                raw.as_chunks::<4>().0.iter().map(read).collect()
            }
        }
    }

    /// The text, unless much of it cannot be in this encoding.
    fn read(self, raw: &[u8]) -> Option<String> {
        let text = self.text(raw);
        let wide = text.chars().filter(|c| !c.is_ascii()).count();
        let odd = text.chars().filter(|c| is_odd(*c)).count();
        (odd * 50 <= wide).then_some(text)
    }
}

impl PartialEq for Encoding {
    fn eq(&self, other: &Self) -> bool {
        self.name() == other.name()
    }
}

/// Characters that no text has, or that stand for bytes that could not be read.
fn is_odd(c: char) -> bool {
    matches!(c, '\0'..='\x06' | '\x0e'..='\x1a' | '\x7f'..='\u{9f}' | '\u{fffd}')
}

/// Reads the bytes of a file, and says in which encoding they are. `named` is what the user says
/// of files that are not in UTF-8, UTF-16 or UTF-32.
pub fn decode(raw: &[u8], named: Option<Encoding>) -> Result<(String, &'static str)> {
    if let Some((text, name)) = marked(raw) {
        return Ok((without_nulls(text)?, name));
    }
    if !raw.contains(&0) {
        return Ok(unmarked(raw, named));
    }
    let whole = named.filter(|e| e.is_wide() && e.read(raw).is_some()).or(wide(raw));
    let whole = whole.map(|e| (e.text(raw), e.name()));
    // Windows PowerShell adds UTF-16 to the end of a file in another encoding.
    if raw.len() <= MENDED
        && whole.as_ref().is_none_or(|(text, _)| is_doubtful(text))
        && let Some(text) = mend(&utf8(raw).0)
    {
        return Ok(whole.filter(|w| w.0 == text).unwrap_or((text, "utf-8+utf-16")));
    }
    if let Some((text, name)) = whole {
        return Ok((without_nulls(text)?, name));
    }
    without_nulls(utf8(raw).0)?;
    let raw: Vec<u8> = raw.iter().copied().filter(|b| *b != 0).collect();
    Ok(unmarked(&raw, named))
}

/// Reads a file that starts with the mark of its encoding.
fn marked(raw: &[u8]) -> Option<(String, &'static str)> {
    let web = Encoding::Web;
    let marks: [(&[u8], Encoding); 5] = [
        (b"\xff\xfe\0\0", Encoding::Utf32 { big: false }),
        (b"\0\0\xfe\xff", Encoding::Utf32 { big: true }),
        (b"\xff\xfe", web(UTF_16LE)),
        (b"\xfe\xff", web(UTF_16BE)),
        (b"\x84\x31\x95\x33", web(GB18030)),
    ];
    if let Some(body) = raw.strip_prefix(b"\xef\xbb\xbf") {
        let (text, _, stray) = utf8(body);
        return Some((text, if stray == 0 { "utf-8-sig" } else { "utf-8-sig+windows-1252" }));
    }
    let found = marks.iter().find_map(|(mark, e)| Some((raw.strip_prefix(*mark)?, e)));
    found.map(|(body, encoding)| (encoding.text(body), encoding.name()))
}

/// Reads UTF-8, and the bytes in it that are not UTF-8 as Windows-1252. Also gives the number of
/// characters outside ASCII, and of such bytes.
fn utf8(raw: &[u8]) -> (String, usize, usize) {
    let (mut text, mut wide, mut stray) = (String::with_capacity(raw.len()), 0, 0);
    for chunk in raw.utf8_chunks() {
        text.push_str(chunk.valid());
        wide += chunk.valid().chars().filter(|c| !c.is_ascii()).count();
        stray += chunk.invalid().len();
        text.push_str(&WINDOWS_1252.decode_without_bom_handling(chunk.invalid()).0);
    }
    (text, wide, stray)
}

/// Reads a file in which every character of ASCII takes one byte, or none is there.
///
/// One whose valid characters outside ASCII outnumber its stray bytes is UTF-8 with a few bad
/// bytes. Python keeps those as lone surrogates, which neither Rust nor PostgreSQL text can
/// hold, so here only the stray bytes are read as Windows-1252.
fn unmarked(raw: &[u8], named: Option<Encoding>) -> (String, &'static str) {
    if raw.contains(&0x1b)
        && raw.is_ascii()
        && let Some(text) = ISO_2022_JP.decode_without_bom_handling_and_without_replacement(raw)
        && !text.is_ascii()
    {
        return (text.into_owned(), "iso-2022-jp");
    }
    if let Ok(text) = std::str::from_utf8(raw) {
        return (text.to_owned(), "utf-8");
    }
    let (text, wide, stray) = utf8(raw);
    if wide > stray {
        return (text, "utf-8+windows-1252");
    }
    let said = [named, declared(raw)].into_iter().flatten();
    for encoding in said.filter(|e| !e.is_wide()) {
        if let Some(text) = encoding.read(raw) {
            return (text, encoding.name());
        }
    }
    let first = raw.iter().position(|b| !b.is_ascii()).unwrap_or(0);
    let from = &raw[first.saturating_sub(1)..];
    let encoding = guess::guess(&from[..from.len().min(SAMPLE)]);
    (encoding.text(raw), encoding.name())
}

/// The encoding that web pages, XML, style sheets, mail and source code name in their first lines.
fn declared(raw: &[u8]) -> Option<Encoding> {
    static NAME: LazyLock<Regex> = LazyLock::new(|| {
        let before = r#"(?i-u)(?:@charset|(?:charset|coding)\s*[:=])\s*["']?"#;
        Regex::new(&format!("{before}([a-z][a-z0-9_:.-]*[0-9a-z])")).unwrap()
    });
    let names = NAME.captures_iter(&raw[..raw.len().min(1024)]);
    let names = names.filter_map(|found| std::str::from_utf8(found.extract::<1>().1[0]).ok());
    names.filter_map(|name| Encoding::named(name).ok()).next()
}

/// Recognises UTF-16 and UTF-32 without a mark. Most text in them has many null bytes.
fn wide(raw: &[u8]) -> Option<Encoding> {
    let start = &raw[..raw.len().min(SAMPLE)];
    let fours = start.as_chunks::<4>().0;
    for big in [false, true] {
        let whole = Encoding::Utf32 { big }.text(fours.as_flattened());
        if !fours.is_empty() && !whole.contains(['\0', '\u{fffd}']) {
            return Some(Encoding::Utf32 { big });
        }
    }
    let twos = start.as_chunks::<2>().0;
    let zeros = |at: usize| twos.iter().filter(|two| two[at] == 0).count();
    let big = zeros(0) > zeros(1);
    let unit =
        |two: &[u8; 2]| if big { u16::from_be_bytes(*two) } else { u16::from_le_bytes(*two) };
    let (mut all, mut bad, mut asian, mut blocks) = (0, 0, 0, [0; 256]);
    let mut last = None;
    for c in char::decode_utf16(twos.iter().map(unit)) {
        all += 1;
        match c {
            Ok('\0') if last == Some('\0') => {}
            Ok('\0' | '\u{e000}'..='\u{f8ff}') | Err(_) => bad += 1,
            Ok('\u{3000}'..='\u{9fff}' | '\u{ac00}'..='\u{d7ff}' | '\u{f900}'..) => asian += 1,
            Ok(c) => blocks[c as usize >> 8] += 1,
        }
        last = c.ok();
    }
    // Two letters in one byte each also look like one of the many characters of East Asia.
    let letters = start.iter().filter(|b| matches!(b, b'\n' | b'\r' | b' '..=b'~')).count();
    let one_script = blocks[0] + blocks[1..].iter().max().unwrap_or(&0) + asian;
    let found = all > 0 && bad * 100 <= all && one_script * 10 >= all * 8;
    let encoding = if big { UTF_16BE } else { UTF_16LE };
    (found && letters * 20 <= start.len() * 17).then_some(Encoding::Web(encoding))
}

/// Whether most of the letters of East Asia in a text could be two letters of ASCII each.
fn is_doubtful(text: &str) -> bool {
    let plain = |c: char| (c as u32).to_be_bytes()[2..].iter().all(|b| matches!(b, b' '..=b'~'));
    let asian = text.chars().filter(|c| matches!(c, '\u{3100}'..='\u{d7ff}'));
    let (mut doubtful, mut clear) = (0, 0);
    asian.for_each(|c| if plain(c) { doubtful += 1 } else { clear += 1 });
    doubtful > clear
}

/// Drops the null bytes that damage leaves in text files. Fails on files that are not text.
fn without_nulls(text: String) -> Result<String> {
    if !text.contains('\0') {
        return Ok(text);
    }
    let (mut all, mut odd, mut last) = (0, 0, ' ');
    for c in text.chars() {
        all += 1;
        // A damaged file has many in a row.
        odd += usize::from(is_odd(c) && !(c == '\0' && last == '\0'));
        last = c;
    }
    ensure!(odd < 2 || odd * 50 <= all, "it does not look like text");
    Ok(text.replace('\0', ""))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes text in an encoding.
    fn bytes(text: &str, name: &str) -> Vec<u8> {
        match Encoding::named(name).unwrap() {
            Encoding::Web(e) if e == UTF_16LE => {
                text.encode_utf16().flat_map(u16::to_le_bytes).collect()
            }
            Encoding::Web(e) if e == UTF_16BE => {
                text.encode_utf16().flat_map(u16::to_be_bytes).collect()
            }
            Encoding::Web(e) => e.encode(text).0.into_owned(),
            Encoding::Page(row) => {
                let byte = |c| (0..=255).find(|b| row.char(*b) == c).unwrap();
                text.chars().map(byte).collect()
            }
            Encoding::Utf32 { big: false } => {
                text.chars().flat_map(|c| u32::from(c).to_le_bytes()).collect()
            }
            Encoding::Utf32 { big: true } => {
                text.chars().flat_map(|c| u32::from(c).to_be_bytes()).collect()
            }
        }
    }

    #[track_caller]
    fn assert_read(raw: &[u8], text: &str, name: &str) {
        let (read, found) = decode(raw, None).unwrap();
        assert_eq!((read.as_str(), found), (text, name));
    }

    #[test]
    fn no_byte_is_lost() {
        assert_read(b"", "", "utf-8");
        assert_read("héllo".as_bytes(), "héllo", "utf-8");
        assert_read(b"\xef\xbb\xbfhi", "hi", "utf-8-sig");
        assert_read(b"caf\xe9 \x93x\x94", "café “x”", "windows-1252");
        let mixed = ["ééé ".as_bytes(), b"\xe9"].concat();
        assert_read(&mixed, "ééé é", "utf-8+windows-1252");
        // What a crash leaves in a log.
        assert_read(b"one\n\0\0\0\0\0\0\0\0two, caf\xe9", "one\ntwo, café", "windows-1252");
    }

    #[test]
    fn wide_text_needs_no_mark() {
        for text in [
            "hi",
            "{\"key\": \"value\"}\r\n",
            "Straße – café, 5 €",
            "Привет, мир!\n",
            "会議は 10 時から始まります。\n",
            "a 😀 smile",
        ] {
            for name in ["utf-16le", "utf-16be", "utf-32le", "utf-32be"] {
                assert_read(&bytes(text, name), text, name);
                assert_read(&bytes(&format!("\u{feff}{text}"), name), text, name);
            }
        }
        // What `>>` of Windows PowerShell leaves.
        let both = [b"started\r\n".to_vec(), bytes("Zażółć gęślą jaźń\r\n", "utf-16le")].concat();
        assert_read(&both, "started\r\nZażółć gęślą jaźń\r\n", "utf-8+utf-16");
    }

    #[test]
    fn older_encodings_are_told_apart() {
        let russian = "Съешь ещё этих мягких французских булок, да выпей чаю.\n";
        let japanese = "いろはにほへと ちりぬるを。東京の天気は晴れです。\n";
        let chinese = "今天天气很好，我们去公园散步吧。\n";
        let german = "Größere Übungen für Anfänger: süße Äpfel, heiße Öfen, schöne Grüße.\n";
        for (text, names) in [
            (russian, &["windows-1251", "koi8-u", "ibm866", "iso-8859-5", "x-mac-cyrillic"][..]),
            (japanese, &["shift_jis", "euc-jp", "iso-2022-jp"]),
            (chinese, &["gbk"]),
            ("今天天氣很好，我們去公園散步吧。\n", &["big5"]),
            ("오늘은 날씨가 좋아서 공원에 갔습니다.\n", &["euc-kr"]),
            ("Καλημέρα σε όλους, σήμερα είναι μια όμορφη μέρα.\n", &["windows-1253"]),
            ("שלום לכולם, היום יום יפה ואני הולך לטייל בפארק.\n", &["windows-1255"]),
            ("مرحبا بالجميع، اليوم هو يوم جميل للذهاب إلى الحديقة.\n", &["windows-1256"]),
            ("เป็นมนุษย์สุดประเสริฐเลิศคุณค่า\n", &["windows-874"]),
            ("Zażółć gęślą jaźń. Chrząszcz brzmi w trzcinie.\n", &["windows-1250", "cp852"]),
            (german, &["windows-1252", "cp437", "macintosh", "cp273"]),
        ] {
            for name in names {
                assert_read(&bytes(text, name), text, name);
            }
        }
    }

    #[test]
    fn files_and_users_name_encodings() {
        let text = "Straße";
        assert_read(&bytes(text, "cp850"), "Straáe", "windows-1252");
        let named = |raw: &[u8], name: &str| decode(raw, Some(Encoding::named(name)?));
        assert_eq!(named(&bytes(text, "cp850"), "IBM-850").unwrap(), (text.into(), "cp850"));
        // Only for files that do not show theirs, and that can be in it.
        assert_eq!(named("ñ".as_bytes(), "cp850").unwrap(), ("ñ".into(), "utf-8"));
        assert_eq!(named(b"\xe9t\xe9", "shift_jis").unwrap(), ("été".into(), "windows-1252"));
        assert!(named(b"", "klingon").unwrap_err().to_string().contains("x-mac-cyrillic"));
        for (said, text) in [
            ("<meta charset=\"koi8-r\"><p>", "мир"),
            ("<?xml version=\"1.0\" encoding='ISO-8859-2'?><a>", "żal"),
            ("# -*- coding: euc-jp -*-\n", "東京"),
        ] {
            let name = said.split(['"', '\'', ' ']).find(|w| w.contains('8') || w.contains("jp"));
            let whole = format!("{said}{text}");
            let name = Encoding::named(name.unwrap()).unwrap().name();
            assert_read(&bytes(&whole, name), &whole, name);
        }
    }

    #[test]
    fn names_are_known() {
        for (name, is) in [
            ("UTF8", "utf-8"),
            ("UTF-16", "utf-16le"),
            ("Latin-1", "windows-1252"),
            ("cp932", "shift_jis"),
            ("Shift JIS", "shift_jis"),
            ("windows_1251", "windows-1251"),
            ("IBM037", "cp037"),
            ("utf-32-be", "utf-32be"),
        ] {
            assert_eq!(Encoding::named(name).unwrap().name(), is, "{name}");
        }
        for row in ROWS.iter() {
            assert!(matches!(row.chars.len(), 0 | 128 | 192), "{}", row.name);
            assert_eq!(Encoding::named(row.name).unwrap().name(), row.name);
        }
    }

    #[test]
    fn what_is_not_text_is_refused() {
        let noise: Vec<u8> = (0..4000u32).map(|i| ((i * i * 31) >> 7) as u8).collect();
        for raw in [&b"\x7fELF\x02\x01\x01\0\0\0\0\0\0\0\0\0\x03\0\x3e\0"[..], &noise] {
            let error = decode(raw, None).unwrap_err().to_string();
            assert!(error.contains("not look like text"), "{error}");
        }
    }
}
