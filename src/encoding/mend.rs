//! Puts right text that is UTF-16 and was read with a character for each byte: `h\0i\0`.

use super::guess::fits;

/// What stands for a null byte. Some programs cannot keep it.
pub const STAND_INS: [char; 3] = ['\0', '\u{fffd}', '\u{2400}'];

/// What it costs to start reading two characters as one, and to stop.
const START: u32 = 8;
const STOP: u32 = 6;

/// How many units follow each other at least, on average.
const LONG: usize = 12;

/// Whether a text could be one for [`mend`].
pub fn is_suspect(text: &str) -> bool {
    STAND_INS.iter().any(|c| text.contains(*c))
}

/// Reads the parts of a text that are garbled UTF-16 again. Other parts, such as a title in front,
/// stay as they are. `None` if it has no such parts, or if they make no sense.
pub fn mend(text: &str) -> Option<String> {
    let zero = STAND_INS.into_iter().find(|z| text.contains(*z))?;
    let chars: Vec<char> = text.chars().collect();
    // Windows writes the small byte first, so this is the likely order.
    let [little, big] = [false, true].map(|big| read(&chars, zero, big));
    if big.0 > little.0 { big.1 } else { little.1 }
}

/// The byte that a character was, if it was one.
fn byte(c: char, zero: char) -> Option<u8> {
    match c {
        _ if c == zero => Some(0),
        '\0'..='\u{ff}' => Some(c as u8),
        _ => {
            let mut letter = [0; 4];
            let (bytes, _, lost) = encoding_rs::WINDOWS_1252.encode(c.encode_utf8(&mut letter));
            (!lost).then(|| bytes[0])
        }
    }
}

/// The large byte of most letters.
#[derive(Clone, Copy, PartialEq)]
enum Usual {
    One(u8),
    /// The letters of East Asia have many.
    Asian,
}

impl Usual {
    fn of(bytes: &[Option<u8>]) -> Self {
        let (mut often, mut high) = ([0; 0x20], 0);
        for b in bytes.iter().flatten() {
            match b {
                1..=8 | 0x0b | 0x0c | 0x0e..=0x1f => often[usize::from(*b)] += 1,
                // The large byte of Japanese syllables is a zero in ASCII.
                b'0' | 0x80.. => high += 1,
                _ => {}
            }
        }
        let most = (0..0x20).max_by_key(|b| often[usize::from(*b)]).unwrap_or(0);
        let asian = high * 5 >= bytes.len() && often[usize::from(most)] * 10 < bytes.len();
        if asian { Self::Asian } else { Self::One(most) }
    }
}

/// How unlikely a character is where nothing is wrong.
fn single(c: char, zero: char) -> u32 {
    match c {
        _ if c == zero => 8,
        '\t' | '\n' | '\r' | ' '..='~' => 0,
        '\0'..='\x1f' | '\x7f'..='\u{9f}' => 8,
        _ => 2 * u32::from(byte(c, zero).is_some()),
    }
}

/// How unlikely a unit of UTF-16 is.
fn double(unit: u16, usual: Usual) -> u32 {
    match unit {
        0 => 16,
        0x09 | 0x0a | 0x0d | 0x20..=0x7e => 0,
        1..=0x1f | 0x7f..=0x9f | 0x203b..=0x207f | 0xe000..=0xf8ff | 0xfff0..=0xffff => 8,
        0xa0..=0x01ff | 0x2000..=0x27ff | 0x3000..=0x30ff | 0xfeff => 1,
        _ if usual == Usual::One((unit >> 8) as u8) => 1,
        0x4e00..=0x9fff | 0xac00..=0xdfff if usual == Usual::Asian => 1,
        0x4e00..=0x9fff | 0xac00..=0xdfff => 4,
        _ => 8,
    }
}

/// Finds the best way to read a text: each character alone, or two of them as one unit. Gives how
/// well it reads, and the text if it was garbled.
fn read(chars: &[char], zero: char, big: bool) -> (f32, Option<String>) {
    let bytes: Vec<Option<u8>> = chars.iter().map(|c| byte(*c, zero)).collect();
    let usual = Usual::of(&bytes);
    let pair = |at: usize| {
        let (a, b) = (bytes[at]?, bytes[at + 1]?);
        Some(if big { u16::from_be_bytes([a, b]) } else { u16::from_le_bytes([a, b]) })
    };
    // What it costs to get to a place: when the last character was alone, and when it was half of
    // a unit. `from` says for each of them whether the one before was half of a unit too.
    let (mut before, mut costs) = ([0, START / 2], [0, START / 2]);
    let mut from = Vec::with_capacity(chars.len());
    for (at, c) in chars.iter().enumerate() {
        let cost = single(*c, zero);
        // Either end can have half of a unit.
        let (alone, stop) = match at {
            0 if *c == zero => (0, costs[1]),
            _ if at + 1 == chars.len() => (costs[0] + cost, costs[1]),
            _ => (costs[0] + cost, costs[1] + STOP + cost),
        };
        let mut next = [alone.min(stop), u32::MAX / 2];
        let mut ways = [stop < alone, false];
        if let Some(unit) = at.checked_sub(1).and_then(pair) {
            // Lines are drawn with one character over and over.
            let again = at >= 3 && chars[at - 3..at - 1] == chars[at - 1..=at] && unit != 0;
            let start = before[0] + if at == 2 { START / 2 } else { START };
            next[1] = before[1].min(start) + if again { 0 } else { double(unit, usual) };
            ways[1] = before[1] <= start;
        }
        from.push(ways);
        (before, costs) = (costs, next);
    }

    let (mut units, mut count) = (Vec::with_capacity(chars.len() / 2), Count::default());
    let (mut at, mut paired, mut last) = (chars.len(), costs[1] <= costs[0], usize::MAX);
    count.runs = usize::from(paired);
    while at > 0 {
        let way = from[at - 1][usize::from(paired)];
        count.runs += usize::from(way && !paired);
        at -= 1 + usize::from(paired);
        match paired.then(|| pair(at)).flatten() {
            Some(0xfeff) => {}
            Some(unit) => {
                count.add(unit);
                units.push(unit);
            }
            None if chars[at] == zero => {
                count.left += usize::from(last != at + 1);
                last = at;
            }
            None => units.extend(chars[at].encode_utf16(&mut [0; 2]).iter().rev()),
        }
        paired = way;
    }
    units.reverse();
    let text = String::from_utf16_lossy(&units);
    let read: Vec<char> = text.chars().collect();
    let wide = read.windows(3).filter(|w| !w[1].is_ascii());
    let fit = wide.map(|w| fits([w[0], w[1], w[2]])).sum::<f32>() - costs[0].min(costs[1]) as f32;
    // A letter that was cut in two at either end is lost.
    let text = text.trim_matches(|c: char| c.is_control() && !c.is_whitespace());
    (fit, count.convinces(chars.len()).then(|| text.to_owned()))
}

/// What the units are that were found in a text.
#[derive(Default)]
struct Count {
    units: usize,
    /// How many times units start after a character that stands alone.
    runs: usize,
    letters: usize,
    controls: usize,
    /// Stand-ins that are part of a unit, and those that are not. A run of them is one fault.
    used: usize,
    left: usize,
    /// Letters of East Asia, and those that could be two plain letters.
    asian: usize,
    doubtful: usize,
}

impl Count {
    fn add(&mut self, unit: u16) {
        let c = char::from_u32(unit.into());
        self.units += 1;
        self.letters += usize::from(c.is_none_or(char::is_alphanumeric));
        self.controls += usize::from(c.is_some_and(|c| c.is_control() && !c.is_whitespace()));
        self.used += usize::from((1..0x100).contains(&unit));
        if (0x3100..0xe000).contains(&unit) {
            let plain = unit.to_be_bytes().iter().all(|b| matches!(b, 0 | b' '..=b'~'));
            self.doubtful += usize::from(plain);
            self.asian += usize::from(!plain);
        }
    }

    /// Whether this is UTF-16. Text that lost its letters outside ASCII has stand-ins too, and a
    /// few of them can be in every second place: `v\u{fffd}g\u{fffd}tal`.
    fn convinces(&self, chars: usize) -> bool {
        self.used >= 4
            && self.used * 50 >= chars
            && self.left * 10 <= self.used
            && self.units >= LONG * self.runs
            && self.letters * 4 >= self.units
            && self.controls * 50 <= self.units
            && self.doubtful * 2 <= self.used + self.asian
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn latin(bytes: impl Iterator<Item = [u8; 2]>) -> String {
        bytes.flatten().map(char::from).collect()
    }

    fn garbled(text: &str) -> String {
        latin(text.encode_utf16().map(u16::to_le_bytes))
    }

    #[test]
    fn garbled_utf16_is_read_again() {
        for text in [
            "Hello, world!\r\nsecond line",
            "“Smart” quotes – and a • bullet… wait for the €5 offer",
            "Привет, мир! Как дела сегодня?",
            "Zażółć gęślą jaźń, 100 % pewne",
            "会議は 10 時 から 始まります。\n場所 は A 棟 です。",
            "a 😀 smile for you",
        ] {
            let little = garbled(text);
            assert_eq!(mend(&little).as_deref(), Some(text));
            let big = latin(text.encode_utf16().map(u16::to_be_bytes));
            assert_eq!(mend(&big).as_deref(), Some(text));
            // Programs that read Windows-1252, and that put something else in place of zero.
            let raw: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
            let windows = encoding_rs::WINDOWS_1252.decode_without_bom_handling(&raw).0;
            assert_eq!(mend(&windows).as_deref(), Some(text));
            assert_eq!(mend(&windows.replace('\0', "\u{fffd}")).as_deref(), Some(text));
            // A mark at the start, and a title in front.
            assert_eq!(mend(&format!("ÿþ{little}")).as_deref(), Some(text));
            let titled = format!("Café notes\n\n{little}");
            assert_eq!(mend(&titled), Some(format!("Café notes\n\n{text}")));
            let ended = format!("{little}\nThe end of it");
            assert_eq!(mend(&ended), Some(format!("{text}\nThe end of it")));
        }
        // A program that expects UTF-8 loses some letters, and only those stay lost.
        let text = "Die Straße bleibt bis Freitag gesperrt.";
        let raw: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
        let lossy = mend(&String::from_utf8_lossy(&raw));
        assert_eq!(lossy.as_deref(), Some(text.replace('ß', "\u{fffd}").as_str()));
        // Drawers can start and end in the middle of a character.
        let text = garbled("The quick brown fox");
        assert_eq!(mend(&text[1..]).as_deref(), Some("he quick brown fox"));
        assert_eq!(mend(&text[..text.len() - 1]).as_deref(), Some("The quick brown fox"));
        let text: String = garbled("Где моя копия? Её уже нет.").chars().skip(1).collect();
        assert_eq!(mend(&text).as_deref(), Some("де моя копия? Её уже нет."));
    }

    #[test]
    fn other_text_is_left_alone() {
        for text in [
            "plain text",
            "",
            "one\0two\0three\0four\0five\0six",
            "a lost \u{fffd} here and \u{fffd} there, caf\u{fffd}",
            "d'origine v\u{fffd}g\u{fffd}tale contr\u{fffd}l\u{fffd}",
            "bir d\u{fffd}k\u{fffd}nt\u{fffd} t\u{fffd}r\u{fffd} g\u{fffd}r\u{fffd}l",
            "<title>\u{fffd} \u{fffd} \u{fffd} \u{fffd} \u{fffd} \u{fffd} \u{fffd} \u{fffd} \u{fffd}</title>",
            "name\0\0\0\0\0\0\0\0other\0\0\0\0\0\0\0",
            "a␀b and the symbol ␀ again",
            "\0\0\0\0\0\0\0\0\0\0\0\0",
        ] {
            assert_eq!(mend(text), None, "{text:?}");
        }
    }
}
