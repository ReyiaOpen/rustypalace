//! The date a file is about, from its name, its front matter, its first lines or the disk.

use std::path::Path;
use std::sync::LazyLock;

use chrono::{DateTime, Local, NaiveDate};
use regex::Regex;

const MONTHS: [&str; 12] =
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];

/// The date and where it was found.
pub fn of(path: &Path, content: &str, mtime: f64) -> Option<(String, &'static str)> {
    let content = content.trim_start();
    let found = from_name(&path.file_stem().unwrap_or_default().to_string_lossy())
        .map(|d| (d, "filename"))
        .or_else(|| Some((from_front_matter(content)?, "frontmatter")))
        .or_else(|| Some((from_body(content)?, "body")))
        .or_else(|| {
            let at = DateTime::from_timestamp(mtime as i64, 0)?;
            Some((at.with_timezone(&Local).date_naive(), "mtime"))
        });
    found.map(|(date, source)| (date.format("%Y-%m-%d").to_string(), source))
}

fn number(text: &str) -> u32 {
    text.parse().unwrap_or(0)
}

fn iso(text: &str) -> Option<NaiveDate> {
    static ISO: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\b([0-9]{4})[-/.]([0-9]{1,2})[-/.]([0-9]{1,2})\b").unwrap());
    let c = ISO.captures(text)?;
    NaiveDate::from_ymd_opt(number(&c[1]) as i32, number(&c[2]), number(&c[3]))
}

/// A complete date in words or numbers. Anything less, such as "Nov 8", would need guessing.
fn natural(text: &str) -> Option<NaiveDate> {
    static DATE: LazyLock<Regex> = LazyLock::new(|| {
        let month = "(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?\
                     |sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)";
        Regex::new(&format!(
            r"(?i)\b([0-9]{{4}})[-/.\s]+([0-9]{{1,2}})[-/.\s]+([0-9]{{1,2}})\b|\b{month}\.?[-\s]+([0-9]{{1,2}})(?:st|nd|rd|th)?[,\s-]+([0-9]{{4}})\b|\b([0-9]{{1,2}})(?:st|nd|rd|th)?[-\s]+{month}\.?[,\s-]+([0-9]{{4}})\b"
        ))
        .unwrap()
    });
    let c = DATE.captures(text)?;
    let get = |i: usize| c.get(i).map_or("", |m| m.as_str());
    let month = |i: usize| {
        let name = get(i).to_lowercase();
        MONTHS.iter().position(|m| name.starts_with(m)).map_or(0, |m| m as u32 + 1)
    };
    let date = |y: usize, m: u32, d: u32| NaiveDate::from_ymd_opt(number(get(y)) as i32, m, d);
    if c.get(1).is_some() {
        let (a, b) = (number(get(2)), number(get(3)));
        return date(1, a, b).or_else(|| date(1, b, a));
    }
    if c.get(4).is_some() {
        return date(6, month(4), number(get(5)));
    }
    date(9, month(8), number(get(7)))
}

fn from_name(stem: &str) -> Option<NaiveDate> {
    static ORDINAL: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)\b([0-9]+)(?:st|nd|rd|th)\b").unwrap());
    let spaced = ORDINAL.replace_all(stem, "$1").replace(['-', '_'], " ");
    iso(stem).or_else(|| natural(&spaced))
}

/// The text between the `---` lines at the start, and the text after them.
fn split_front_matter(content: &str) -> Option<(&str, &str)> {
    let rest = content.strip_prefix("---")?;
    let end = rest.find("\n---")?;
    let after = &rest[end + 1..];
    Some((&rest[..end], after.split_once('\n').map_or("", |(_, body)| body)))
}

fn from_front_matter(content: &str) -> Option<NaiveDate> {
    let (head, _) = split_front_matter(content)?;
    let data: serde_yaml_ng::Value = serde_yaml_ng::from_str(head).ok()?;
    ["date", "created", "published"].iter().find_map(|key| {
        let value = data.get(key)?;
        let text = value.as_str().map_or_else(
            || value.as_u64().map(|n| n.to_string()).unwrap_or_default(),
            str::to_owned,
        );
        let day = text.get(..10).and_then(|d| NaiveDate::parse_from_str(d, "%Y-%m-%d").ok());
        let compact = || NaiveDate::parse_from_str(&text, "%Y%m%d").ok();
        day.or_else(compact)
            .or_else(|| iso(&text))
            .or_else(|| slashes(&text))
            .or_else(|| natural(&text))
    })
}

fn slashes(text: &str) -> Option<NaiveDate> {
    static SLASH: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\b([0-9]{1,2})[/-]([0-9]{1,2})[/-]([0-9]{2,4})\b").unwrap());
    let found: Vec<[u32; 3]> =
        SLASH.captures_iter(text).map(|c| [1, 2, 3].map(|i| number(&c[i]))).collect();
    let [a, b, year] = *found.first()?;
    let year = match year {
        0..=69 => 2000 + year,
        70..=99 => 1900 + year,
        _ => year,
    };
    // One first number over 12 shows that the whole file writes the day first.
    let day_first = found.iter().any(|d| d[0] > 12);
    let (month, day) = if day_first { (b, a) } else { (a, b) };
    NaiveDate::from_ymd_opt(year as i32, month, day)
}

fn from_body(content: &str) -> Option<NaiveDate> {
    let body = split_front_matter(content).map_or(content, |(_, body)| body);
    let head = body.split('\n').take(10).collect::<Vec<_>>().join("\n");
    iso(&head).or_else(|| slashes(&head)).or_else(|| natural(&head))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(name: &str, content: &str) -> (String, &'static str) {
        super::of(Path::new(name), content, 1_700_000_000.0).unwrap()
    }

    #[test]
    fn dates_are_found_in_order_of_trust() {
        let day = |s: &str, from| (s.to_owned(), from);
        assert_eq!(of("2024-11-08-notes.md", "1999-01-01"), day("2024-11-08", "filename"));
        assert_eq!(of("April-6th-2011-notes.md", ""), day("2011-04-06", "filename"));
        assert_eq!(
            of("a.md", "---\ncreated: 2020-02-03\n---\nx"),
            day("2020-02-03", "frontmatter")
        );
        assert_eq!(of("a.md", "On 8 Nov 2024 we"), day("2024-11-08", "body"));
        assert_eq!(of("a.md", "3/4/21 and 25/12/21"), day("2021-04-03", "body"));
        assert_eq!(of("a.md", "3/4/21"), day("2021-03-04", "body"));
        for junk in ["tmp_random_file_5.md", "notes.2024.md"] {
            assert_eq!(of(junk, "Version 3.3.6 with 1000 drawers").1, "mtime");
        }
    }
}
