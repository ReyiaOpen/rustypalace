//! Tells which spellings of an entity name the same thing, and which entities say nothing.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;

/// File endings that are left out when names are compared.
const CODE: &str = "\
    py js ts tsx jsx mjs cjs zig swift rs go md json yaml yml toml sh c h cpp hpp java kt rb php \
    html css sql txt cs vue svelte";
/// Tool names, common nouns and files that every project has.
const GENERIC: &str = "\
    bash read write edit grep glob task agent websearch webfetch toolsearch structuredoutput \
    askuserquestion skill monitor notebookedit todowrite app server service client gateway api \
    handler controller model view config settings utils util helpers helper index main core common \
    base test tests spec fixture mock github github.com gitlab git npm pip uv docker dockerfile \
    compose.yml docker-compose.yml package.json package-lock.json tsconfig.json pyproject.toml \
    requirements.txt readme readme.md changelog.md license .env .gitignore makefile lib src dist \
    build node_modules created_at updated_at id name type value data result results error errors \
    mod types routes router store page layout schema schemas models constants logger middleware \
    services component components hooks context styles style theme globals setup init __init__ \
    repository entity entities interfaces interface enums enum validators validator cargo.toml \
    cargo.lock go.mod go.sum gemfile gemfile.lock setup.py setup.cfg uv.lock poetry.lock yarn.lock \
    pnpm-lock.yaml roadmap.md contributing.md security.md license.md code_of_conduct.md todo.md \
    notes.md .eslintrc .prettierrc vite.config.ts next.config.js tailwind.config.js \
    webpack.config.js jest.config.js vitest.config.ts vercel.json fly.toml procfile created_by \
    updated_by deleted_at deleted_by user_id primary_key foreign_key is_active is_deleted \
    read_text write_text changedetectionstrategy changedetectionstrategy.onpush \
    changedetectionstrategy.eager changedetectorref oninit ondestroy onchanges injectable ngmodule \
    httpclient formsmodule commonmodule usestate useeffect usememo usecallback useref usecontext \
    usereducer afterviewinit routerlink docker-compose python.exe xcode.app assert_eq to_string \
    serde_json transformers.js tool_call tool_calls authored_at memory.used total_bytes \
    tsconfig.app tsconfig.spec failure_scenario db ctx.allocator powershell.exe cmd.exe valueerror \
    typeerror keyerror docker-compose.yaml source_file memory.total buffer.from hashmap hashset \
    vec box arc rc";
/// File endings of source code.
const SOURCE: &str = "\
    js mjs cjs ts tsx jsx py rs go rb php java kt swift cs c cc cpp h hpp zig css scss html vue \
    svelte sql sh";
/// Names that start a reference to a library or a runtime.
const LIBRARIES: &str = "\
    os sys json re pathlib subprocess asyncio typing datetime time logging math random collections \
    itertools functools shutil io tempfile unittest pytest np numpy pd pandas plt torch tf \
    document window console process page browser navigator locator expect react vue angular fs \
    path http https crypto util express next localstorage sessionstorage self this cls super";

fn list(words: &'static str) -> HashSet<&'static str> {
    words.split_whitespace().collect()
}

/// Whether a name says nothing about a project: `content`, `WebFetch`, `app.js`, `pathlib.Path`.
pub fn is_generic(name: &str) -> bool {
    static SHAPE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?:[a-z]{2,12}|/[A-Za-z0-9_-]+/?|[A-Z][A-Z0-9_]{2,15})$").unwrap()
    });
    static WORDS: LazyLock<HashSet<&str>> = LazyLock::new(|| list(GENERIC));
    static ENDINGS: LazyLock<HashSet<&str>> = LazyLock::new(|| list(SOURCE));
    static STARTS: LazyLock<HashSet<&str>> = LazyLock::new(|| list(LIBRARIES));
    let name = name.trim();
    let lower = name.to_lowercase();
    if SHAPE.is_match(name) || WORDS.contains(lower.trim_end_matches('/')) {
        return true;
    }
    let Some((head, tail)) = lower.rsplit_once('.').filter(|_| !lower.contains('/')) else {
        return false;
    };
    let first = head.split('.').next().unwrap_or(head);
    match ENDINGS.contains(tail) {
        true => WORDS.contains(head),
        false => STARTS.contains(first),
    }
}

/// An entity as a path: its folders, its name without a code ending, and that ending.
#[derive(PartialEq)]
struct Path {
    folders: Vec<String>,
    stem: String,
    ending: Option<String>,
}

impl Path {
    fn new(entity: &str) -> Self {
        static ENDINGS: LazyLock<HashSet<&str>> = LazyLock::new(|| list(CODE));
        let entity = entity.replace('\\', "/");
        let mut folders: Vec<String> =
            entity.split('/').filter(|p| !p.is_empty()).map(str::to_owned).collect();
        let name = folders.pop().unwrap_or_default().to_lowercase();
        let split = name.rsplit_once('.').filter(|(s, e)| !s.is_empty() && ENDINGS.contains(e));
        let (stem, ending) = match split {
            Some((stem, ending)) => (stem.to_owned(), Some(ending.to_owned())),
            None => (name.clone(), None),
        };
        Self { folders, stem, ending }
    }

    /// Whether the two can only be the same file: one path ends with the other.
    fn same(&self, other: &Self) -> bool {
        let endings = matches!((&self.ending, &other.ending), (Some(a), Some(b)) if a != b);
        self.stem == other.stem
            && !endings
            && (self.folders.ends_with(&other.folders) || other.folders.ends_with(&self.folders))
    }
}

/// The name of an entity without its folders and code ending, in lower case.
pub fn stem(entity: &str) -> String {
    Path::new(entity).stem
}

/// `git diff` names both sides of a change as `a/path` and `b/path`. Maps such pairs to the path.
fn without_diff_prefix(names: &[&str]) -> HashMap<String, String> {
    let all: HashSet<&str> = names.iter().copied().collect();
    let pair = |name: &str| {
        let (side, rest) = name.split_once('/')?;
        let other = match side {
            "a" => "b",
            "b" => "a",
            _ => return None,
        };
        all.contains(format!("{other}/{rest}").as_str()).then(|| (name.to_owned(), rest.to_owned()))
    };
    names.iter().filter_map(|n| pair(n)).collect()
}

/// Maps each spelling to the one that stands for its entity. A spelling that could mean more
/// than one file is left out: `user.py` beside `src/user.py` and `tests/user.py`.
pub fn canonical<'a>(entities: impl IntoIterator<Item = &'a str>) -> HashMap<String, String> {
    let mut groups: HashMap<String, BTreeSet<&str>> = HashMap::new();
    for entity in entities {
        groups.entry(Path::new(entity).stem).or_default().insert(entity);
    }
    let mut out = HashMap::new();
    for names in groups.into_values() {
        let names: Vec<&str> = names.into_iter().collect();
        if let [only] = names[..] {
            out.insert(only.to_owned(), only.to_owned());
            continue;
        }
        let diff = without_diff_prefix(&names);
        let path = |n: &str| Path::new(diff.get(n).map_or(n, String::as_str));
        let paths: Vec<Path> = names.iter().map(|n| path(n)).collect();
        let hosts: Vec<BTreeSet<usize>> = paths
            .iter()
            .map(|a| (0..paths.len()).filter(|j| a.same(&paths[*j])).collect())
            .collect();
        let clear = |i: usize| hosts[i].iter().all(|h| hosts[i].is_subset(&hosts[*h]));
        let mut open: BTreeSet<usize> = (0..names.len()).filter(|i| clear(*i)).collect();
        while let Some(first) = open.first().copied() {
            let cluster: Vec<usize> = hosts[first].intersection(&open).copied().collect();
            // The path with the most folders says the most. Without folders, the shortest name.
            let best = cluster.iter().min_by_key(|i| {
                let name = names[**i];
                let folders = std::cmp::Reverse(paths[**i].folders.len());
                (diff.contains_key(name), folders, name.chars().count(), name)
            });
            let best = names[*best.expect("a cluster holds its first name")];
            for i in cluster {
                out.insert(names[i].to_owned(), best.to_owned());
                open.remove(&i);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_names_are_recognised() {
        for name in ["content", "WebFetch", "app.js", "pathlib.Path", "/app", "MESSAGES", "Server"]
        {
            assert!(is_generic(name), "{name}");
        }
        for name in ["ChatStore", "store.baseURL", "src/main.zig", "MemPalace", "block_num"] {
            assert!(!is_generic(name), "{name}");
        }
    }

    #[test]
    fn spellings_of_one_file_join() {
        let of = |names: &[&str]| canonical(names.iter().copied());
        let one = of(&["ChatStore", "ChatStore.swift", "src/main.zig", "main.zig"]);
        assert_eq!(one["ChatStore.swift"], "ChatStore");
        assert_eq!(one["main.zig"], "src/main.zig");
        let two = of(&["user.py", "src/user.py", "tests/user.py"]);
        assert!(!two.contains_key("user.py"));
        assert_eq!(two["tests/user.py"], "tests/user.py");
        let headers = of(&["src/parser.c", "src/parser.h"]);
        assert_ne!(headers["src/parser.c"], headers["src/parser.h"]);
        let diff = of(&["a/src/x.py", "b/src/x.py", "x.py"]);
        assert_eq!(diff["a/src/x.py"], diff["b/src/x.py"]);
    }
}
