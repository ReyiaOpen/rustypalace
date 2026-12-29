//! Sorts text into decisions, preferences, milestones, problems and emotions by keywords.

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;

const DECISION_MARKERS: &[&str] = &[
    r"\blet'?s (use|go with|try|pick|choose|switch to)\b",
    r"\bwe (should|decided|chose|went with|picked|settled on)\b",
    r"\bi'?m going (to|with)\b",
    r"\bbetter (to|than|approach|option|choice)\b",
    r"\binstead of\b",
    r"\brather than\b",
    r"\bthe reason (is|was|being)\b",
    r"\bbecause\b",
    r"\btrade-?off\b",
    r"\bpros and cons\b",
    r"\bover\b.*\bbecause\b",
    r"\barchitecture\b",
    r"\bapproach\b",
    r"\bstrategy\b",
    r"\bpattern\b",
    r"\bstack\b",
    r"\bframework\b",
    r"\binfrastructure\b",
    r"\bset (it |this )?to\b",
    r"\bconfigure\b",
    r"\bdefault\b",
];
const PREFERENCE_MARKERS: &[&str] = &[
    r"\bi prefer\b",
    r"\balways use\b",
    r"\bnever use\b",
    r"\bdon'?t (ever |like to )?(use|do|mock|stub|import)\b",
    r"\bi like (to|when|how)\b",
    r"\bi hate (when|how|it when)\b",
    r"\bplease (always|never|don'?t)\b",
    r"\bmy (rule|preference|style|convention) is\b",
    r"\bwe (always|never)\b",
    r"\bfunctional\b.*\bstyle\b",
    r"\bimperative\b",
    r"\bsnake_?case\b",
    r"\bcamel_?case\b",
    r"\btabs\b.*\bspaces\b",
    r"\bspaces\b.*\btabs\b",
    r"\buse\b.*\binstead of\b",
];
const MILESTONE_MARKERS: &[&str] = &[
    r"\bit works\b",
    r"\bit worked\b",
    r"\bgot it working\b",
    r"\bfixed\b",
    r"\bsolved\b",
    r"\bbreakthrough\b",
    r"\bfigured (it )?out\b",
    r"\bnailed it\b",
    r"\bcracked (it|the)\b",
    r"\bfinally\b",
    r"\bfirst time\b",
    r"\bfirst ever\b",
    r"\bnever (done|been|had) before\b",
    r"\bdiscovered\b",
    r"\brealized\b",
    r"\bfound (out|that)\b",
    r"\bturns out\b",
    r"\bthe key (is|was|insight)\b",
    r"\bthe trick (is|was)\b",
    r"\bnow i (understand|see|get it)\b",
    r"\bbuilt\b",
    r"\bcreated\b",
    r"\bimplemented\b",
    r"\bshipped\b",
    r"\blaunched\b",
    r"\bdeployed\b",
    r"\breleased\b",
    r"\bprototype\b",
    r"\bproof of concept\b",
    r"\bdemo\b",
    r"\bversion \d",
    r"\bv\d+\.\d+",
    r"\d+x (compression|faster|slower|better|improvement|reduction)",
    r"\d+% (reduction|improvement|faster|better|smaller)",
];
const PROBLEM_MARKERS: &[&str] = &[
    r"\b(bug|error|crash|fail|broke|broken|issue|problem)\b",
    r"\bdoesn'?t work\b",
    r"\bnot working\b",
    r"\bwon'?t\b.*\bwork\b",
    r"\bkeeps? (failing|crashing|breaking|erroring)\b",
    r"\broot cause\b",
    r"\bthe (problem|issue|bug) (is|was)\b",
    r"\bturns out\b.*\b(was|because|due to)\b",
    r"\bthe fix (is|was)\b",
    r"\bworkaround\b",
    r"\bthat'?s why\b",
    r"\bthe reason it\b",
    r"\bfixed (it |the |by )\b",
    r"\bsolution (is|was)\b",
    r"\bresolved\b",
    r"\bpatched\b",
    r"\bthe answer (is|was)\b",
    r"\b(had|need) to\b.*\binstead\b",
];
const EMOTION_MARKERS: &[&str] = &[
    r"\blove\b",
    r"\bscared\b",
    r"\bafraid\b",
    r"\bproud\b",
    r"\bhurt\b",
    r"\bhappy\b",
    r"\bsad\b",
    r"\bcry\b",
    r"\bcrying\b",
    r"\bmiss\b",
    r"\bsorry\b",
    r"\bgrateful\b",
    r"\bangry\b",
    r"\bworried\b",
    r"\blonely\b",
    r"\bbeautiful\b",
    r"\bamazing\b",
    r"\bwonderful\b",
    "i feel",
    "i'm scared",
    "i love you",
    "i'm sorry",
    "i can't",
    "i wish",
    "i miss",
    "i need",
    "never told anyone",
    "nobody knows",
];
const POSITIVE: &[&str] = &[
    "adore",
    "amazing",
    "beautiful",
    "breakthrough",
    "brilliant",
    "excited",
    "fantastic",
    "fixed",
    "grateful",
    "happy",
    "heart",
    "hug",
    "incredible",
    "joy",
    "love",
    "loving",
    "nailed",
    "perfect",
    "precious",
    "pride",
    "proud",
    "solved",
    "success",
    "thrilled",
    "warm",
    "wonderful",
    "working",
    "works",
];
const NEGATIVE: &[&str] = &[
    "awful",
    "blocked",
    "breaking",
    "breaks",
    "broke",
    "broken",
    "bug",
    "crash",
    "crashed",
    "crashing",
    "disaster",
    "error",
    "fail",
    "failed",
    "failing",
    "failure",
    "horrible",
    "impossible",
    "issue",
    "mess",
    "missing",
    "panic",
    "problem",
    "stuck",
    "terrible",
    "unable",
    "worse",
    "worst",
    "wrong",
];

/// The memory types in the order that breaks ties, each with its patterns.
static MARKERS: LazyLock<[(&str, Vec<Regex>); 5]> = LazyLock::new(|| {
    [
        ("decision", DECISION_MARKERS),
        ("preference", PREFERENCE_MARKERS),
        ("milestone", MILESTONE_MARKERS),
        ("problem", PROBLEM_MARKERS),
        ("emotional", EMOTION_MARKERS),
    ]
    .map(|(name, patterns)| (name, patterns.iter().map(|p| Regex::new(p).unwrap()).collect()))
});

/// Splits text into memories, each with its type. No text is dropped: what matches nothing is
/// "general".
/// `marked` says that user turns, and nothing else, start with `>`.
pub fn extract(text: &str, size: usize, marked: bool) -> Vec<(String, &'static str)> {
    let mut out = Vec::new();
    for segment in segments(text, marked) {
        let content = segment.trim();
        if !content.is_empty() {
            let kind = classify(&prose(&segment));
            out.extend(slices(content, size).into_iter().map(|piece| (piece, kind)));
        }
    }
    out
}

fn classify(text: &str) -> &'static str {
    static RESOLVED: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"\b(?:fixed|solved|resolved|patched|got it working|it works|nailed it",
            r"|figured (?:it )?out|the (?:fix|answer|solution))\b"
        ))
        .unwrap()
    });
    let lower = text.to_lowercase();
    let score = |patterns: &[Regex]| -> usize {
        patterns.iter().map(|p| p.find_iter(&lower).count()).sum()
    };
    let scores: Vec<(&str, usize)> = MARKERS.iter().map(|(k, p)| (*k, score(p))).collect();
    let mut best = ("general", 0);
    for found in &scores {
        if found.1 > best.1 {
            best = *found;
        }
    }
    if best.0 != "problem" {
        return best.0;
    }
    // A problem that was solved is a milestone, unless it reads as a feeling.
    let words: HashSet<&str> =
        lower.split(|c: char| !c.is_alphanumeric() && c != '_').filter(|w| !w.is_empty()).collect();
    let count = |list: &[&str]| list.iter().filter(|w| words.contains(*w)).count();
    let positive = count(POSITIVE) > count(NEGATIVE);
    let (milestone, emotional) = (scores[2].1 > 0, scores[4].1 > 0);
    if RESOLVED.is_match(&lower) {
        return if emotional && positive { "emotional" } else { "milestone" };
    }
    match (positive, milestone, emotional) {
        (true, true, _) => "milestone",
        (true, false, true) => "emotional",
        _ => "problem",
    }
}

/// The lines that are not code. Keywords in code say nothing about the memory.
fn prose(text: &str) -> String {
    static CODE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"^(?:[$#]\s",
            r"|(?:cd|source|echo|export|pip|npm|git|python|bash|curl|wget|mkdir|rm|cp|mv|ls|cat",
            r"|grep|find|chmod|sudo|brew|docker)\s",
            r"|```|(?:import|from|def|class|function|const|let|var|return)\s",
            r"|[A-Z_]{2,}=|\||-{2,}|[{}\[\]]\s*$|(?:if|for|while|try|except|elif|else:)\b",
            r"|\w+\.\w+\(|\w+ = \w+\.\w+)",
        ))
        .unwrap()
    });
    let (mut lines, mut code) = (Vec::new(), false);
    for line in text.split('\n') {
        let stripped = line.trim();
        if stripped.starts_with("```") {
            code = !code;
            continue;
        }
        let length = stripped.chars().count();
        let letters = stripped.chars().filter(|c| c.is_alphabetic()).count();
        // Too few letters for prose: a table, a hash or a row of numbers.
        let symbols = length > 10 && (letters as f64) < 0.4 * length as f64;
        if !code && !symbols && !CODE.is_match(stripped) {
            lines.push(line);
        }
    }
    let prose = lines.join("\n").trim().to_owned();
    if prose.is_empty() { text.to_owned() } else { prose }
}

/// Splits at speaker turns, or at paragraphs when there are fewer than three turns.
fn segments(text: &str, marked: bool) -> Vec<String> {
    static TURN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?:>\s|(?i:Human|User|Q|Assistant|AI|A|Claude|ChatGPT)\s*:)").unwrap()
    });
    let lines: Vec<&str> = text.split('\n').collect();
    // Inside a turn, `User:` is something that somebody wrote.
    let turn = |line: &str| match marked {
        true => line.trim_start().starts_with('>'),
        false => TURN.is_match(line.trim()),
    };
    if lines.iter().filter(|l| turn(l)).count() >= 3 {
        let mut out: Vec<Vec<&str>> = vec![vec![]];
        for line in lines {
            if turn(line) && !out[out.len() - 1].is_empty() {
                out.push(vec![]);
            }
            out.last_mut().expect("there is always one segment").push(line);
        }
        return out.into_iter().map(|s| s.join("\n")).collect();
    }
    let paragraphs: Vec<String> =
        text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()).map(str::to_owned).collect();
    if paragraphs.len() <= 1 && lines.len() > 20 {
        return lines.chunks(25).map(|c| c.join("\n")).collect();
    }
    paragraphs
}

/// Slices of at most `size` characters, cut after white space where possible.
fn slices(content: &str, size: usize) -> Vec<String> {
    let chars: Vec<char> = content.chars().collect();
    let (mut out, mut start) = (Vec::new(), 0);
    while start < chars.len() {
        let mut end = (start + size).min(chars.len());
        if end < chars.len() {
            end = super::convo::cut(&chars, start + 1, end);
        }
        out.push(chars[start..end].iter().collect());
        start = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memories_get_types() {
        let of = |t: &str| extract(t, 800, false)[0].1;
        assert_eq!(
            of("We decided to go with Postgres instead of SQLite because of locks."),
            "decision"
        );
        assert_eq!(of("I prefer tabs. Please never use spaces."), "preference");
        assert_eq!(of("There is a bug: the server keeps crashing."), "problem");
        assert_eq!(of("The bug was a crash error, and the fix is in."), "milestone");
        assert_eq!(of("Lunch is at noon."), "general");
    }

    #[test]
    fn nothing_is_dropped() {
        let text = "word ".repeat(400);
        let all: String = extract(&text, 300, false).into_iter().map(|(t, _)| t).collect();
        assert_eq!(all, text.trim());
    }
}
