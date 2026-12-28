//! Entities found by their shape: code spans, web addresses, paths and identifiers.

use std::collections::HashMap;
use std::sync::LazyLock;

use regex::Regex;

const MAX_ENTITIES: usize = 24;

/// The most frequent entities, first seen first when tied, in their first spelling.
pub fn structural(text: &str) -> Vec<String> {
    static PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
        [
            r"`([^`\n]{2,64})`",
            r#"(https?://[^\s)>\]}"']+)"#,
            r"\b([\w.-]+/[\w./-]*\.[A-Za-z][A-Za-z0-9]{0,4})\b",
            r"\b([A-Za-z][A-Za-z0-9_]+(?:\.[A-Za-z][A-Za-z0-9_]+)+)\b",
            r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b",
            r"\b(_?[a-z][a-z0-9]*(?:_[a-z0-9]+)+_?)\b",
        ]
        .map(|p| Regex::new(p).unwrap())
        .into()
    });
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut order: Vec<(String, String)> = Vec::new();
    for pattern in PATTERNS.iter() {
        for found in pattern.captures_iter(text).filter_map(|c| c.get(1)) {
            // `;` separates entities where they are stored.
            let token = found.as_str().replace(';', " ");
            let token = token.trim().trim_matches(|c| "`.,:()[]{}<>\"'".contains(c)).trim();
            if !(2..=64).contains(&token.chars().count()) {
                continue;
            }
            let key = token.to_lowercase();
            let count = counts.entry(key.clone()).or_default();
            if *count == 0 {
                order.push((key, token.to_owned()));
            }
            *count += 1;
        }
    }
    order.sort_by_key(|(key, _)| std::cmp::Reverse(counts[key]));
    order.into_iter().take(MAX_ENTITIES).map(|(_, token)| token).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entities_are_ranked_and_cleaned() {
        let text = "Use `obj.run()` with ChromaBackend and chromabackend in rag/foo.py. ChromaBackend, \
                    e.g. 1.2.3; see https://a.b/c?x;y and do_thing.";
        let found = structural(text);
        assert_eq!(found[..2], ["obj.run", "ChromaBackend"]);
        for want in ["obj.run", "https://a.b/c?x y", "rag/foo.py", "do_thing"] {
            assert!(found.iter().any(|f| f == want), "{want} in {found:?}");
        }
        assert!(!found.iter().any(|f| f == "e.g" || f == "1.2.3"));
    }
}
