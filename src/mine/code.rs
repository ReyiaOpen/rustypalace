//! Cuts source code along its own structure: whole functions and classes where they fit.
//!
//! Reads the 25 languages that most people push on GitHub, by GitHub's Innovation Graph for the
//! second quarter of 2026. Nothing is dropped: every line of a file ends up in one of its drawers.

use std::ops::{ControlFlow, Range};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde_json::Value;
use tree_sitter::{Node, ParseOptions, Parser};

use super::project::{self, Piece};

/// Past this depth, or this long, code is cut by its lines instead.
const MAX_DEPTH: usize = 200;
const MAX_TIME: Duration = Duration::from_secs(10);
/// Names kept for one drawer, and the length of each.
const MAX_SYMBOLS: usize = 20;
const MAX_NAME: usize = 100;

/// Languages with the extensions and the file names they are known by.
const LANGUAGES: &[(&str, &[&str], &[&str])] = &[
    ("html", &["html", "htm", "xhtml"], &[]),
    ("javascript", &["js", "jsx", "mjs", "cjs"], &[]),
    ("css", &["css"], &[]),
    ("python", &["py", "pyi", "pyw"], &["sconstruct", "sconscript"]),
    ("typescript", &["ts", "mts", "cts", "tsx"], &[]),
    ("shell", &["sh", "bash", "zsh", "ksh", "bats"], &[".bashrc", ".zshrc", ".profile"]),
    ("dockerfile", &["dockerfile", "containerfile"], &["dockerfile", "containerfile"]),
    ("java", &["java"], &[]),
    ("cpp", &["cpp", "cc", "cxx", "c++", "hpp", "hh", "hxx", "h++", "inl", "ipp", "tpp"], &[]),
    ("c", &["c", "h"], &[]),
    ("jupyter", &["ipynb"], &[]),
    ("makefile", &["mk", "mak", "make"], &["makefile", "gnumakefile", "bsdmakefile"]),
    ("batch", &["bat", "cmd"], &[]),
    ("powershell", &["ps1", "psm1", "psd1"], &[]),
    (
        "php",
        &["php", "php3", "php4", "php5", "php7", "php8", "phtml", "phps", "phpt", "inc", "ctp"],
        &[],
    ),
    ("csharp", &["cs", "csx"], &[]),
    ("cmake", &["cmake"], &["cmakelists.txt"]),
    ("scss", &["scss"], &[]),
    ("kotlin", &["kt", "kts"], &[]),
    ("sql", &["sql", "pgsql", "plpgsql", "pls", "plsql"], &[]),
    ("swift", &["swift"], &[]),
    ("ruby", &["rb", "rake", "gemspec", "ru"], &["rakefile", "gemfile", "vagrantfile", "podfile"]),
    ("go", &["go"], &[]),
    ("rust", &["rs"], &[]),
    ("objective-c", &["m", "mm"], &[]),
];

/// The syntax that gives a piece of code a name. Grammars rarely use one word for two things,
/// so one list serves them all.
const DEFINITIONS: &[&str] = &[
    // Functions and methods
    "function_definition",
    "function_declaration",
    "generator_function_declaration",
    "function_item",
    "function_statement",
    "function_def",
    "macro_def",
    "macro_definition",
    "mixin_statement",
    "method_definition",
    "method_declaration",
    "class_method_definition",
    "method",
    "singleton_method",
    "constructor_declaration",
    "compact_constructor_declaration",
    "destructor_declaration",
    "init_declaration",
    "deinit_declaration",
    "preproc_function_def",
    // Types and what holds them
    "class",
    "class_definition",
    "class_declaration",
    "abstract_class_declaration",
    "class_statement",
    "class_specifier",
    "class_interface",
    "class_implementation",
    "struct_specifier",
    "union_specifier",
    "enum_specifier",
    "struct_item",
    "union_item",
    "enum_item",
    "trait_item",
    "impl_item",
    "mod_item",
    "struct_declaration",
    "record_declaration",
    "enum_declaration",
    "enum_statement",
    "delegate_declaration",
    "interface_declaration",
    "annotation_type_declaration",
    "protocol_declaration",
    "trait_declaration",
    "object_declaration",
    "module",
    "internal_module",
    "namespace_definition",
    "namespace_declaration",
    "file_scoped_namespace_declaration",
    "type_alias",
    "type_alias_declaration",
    "type_definition",
    "type_spec",
    // Databases, builds and styles
    "create_table",
    "create_function",
    "create_procedure",
    "create_view",
    "create_materialized_view",
    "create_index",
    "create_trigger",
    "create_type",
    "create_schema",
    "create_extension",
    "create_policy",
    "rule",
    "define_directive",
    "rule_set",
    "keyframes_statement",
    "from_instruction",
    "label",
];

/// In these languages a line starts a part that runs to the next such line.
const HEADINGS: &[&str] = &["from_instruction", "label"];

fn extension(path: &Path) -> String {
    path.extension().unwrap_or_default().to_string_lossy().to_lowercase()
}

/// The language a file is written in, by its name.
fn by_name(path: &Path) -> Option<&'static str> {
    let name = path.file_name()?.to_string_lossy().to_lowercase();
    let known = LANGUAGES.iter().find(|(_, _, names)| names.contains(&name.as_str()));
    // Such as Dockerfile.dev, and not Dockerfile.md, which is a text about one.
    let variant = || {
        let end = name.strip_prefix("dockerfile.").or(name.strip_prefix("containerfile."))?;
        let other = ["md", "txt", "rst", "bak", "orig"];
        (!other.contains(&end)).then_some("dockerfile")
    };
    known.map(|(language, ..)| *language).or_else(variant).or_else(|| {
        let extension = extension(path);
        let known = LANGUAGES.iter().find(|(_, all, _)| all.contains(&extension.as_str()));
        known.map(|(language, ..)| *language)
    })
}

pub fn is_code(path: &Path) -> bool {
    by_name(path).is_some()
}

/// The language of a file. Some extensions are shared, so its text decides between them.
pub fn language(path: &Path, content: &str) -> Option<&'static str> {
    let found = by_name(path)?;
    let line = |starts: &[&str]| {
        content.lines().any(|l| starts.iter().any(|s| l.trim_start().starts_with(s)))
    };
    const OBJECTIVE: &[&str] =
        &["@interface", "@implementation", "@protocol", "@import", "#import"];
    match (found, extension(path).as_str()) {
        ("c", "h") if line(OBJECTIVE) => Some("objective-c"),
        ("c", "h")
            if line(&["class ", "namespace ", "template<", "template <", "using ", "public:"]) =>
        {
            Some("cpp")
        }
        // MATLAB and Mathematica use the same extension.
        ("objective-c", "m") if !line(OBJECTIVE) => None,
        _ => Some(found),
    }
}

fn grammar(language: &str, extension: &str) -> Option<tree_sitter::Language> {
    Some(match language {
        "html" => tree_sitter_html::LANGUAGE.into(),
        "javascript" => tree_sitter_javascript::LANGUAGE.into(),
        "css" => tree_sitter_css::LANGUAGE.into(),
        "python" => tree_sitter_python::LANGUAGE.into(),
        "typescript" if extension == "tsx" => tree_sitter_typescript::LANGUAGE_TSX.into(),
        "typescript" => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
        "shell" => tree_sitter_bash::LANGUAGE.into(),
        "dockerfile" => tree_sitter_containerfile::LANGUAGE.into(),
        "java" => tree_sitter_java::LANGUAGE.into(),
        "cpp" => tree_sitter_cpp::LANGUAGE.into(),
        "c" => tree_sitter_c::LANGUAGE.into(),
        "makefile" => tree_sitter_make::LANGUAGE.into(),
        "batch" => tree_sitter_batch::LANGUAGE.into(),
        "powershell" => tree_sitter_powershell::LANGUAGE.into(),
        "php" => tree_sitter_php::LANGUAGE_PHP.into(),
        "csharp" => tree_sitter_c_sharp::LANGUAGE.into(),
        "cmake" => tree_sitter_cmake::LANGUAGE.into(),
        "scss" => tree_sitter_scss::language(),
        "kotlin" => tree_sitter_kotlin_ng::LANGUAGE.into(),
        "sql" => tree_sitter_sequel::LANGUAGE.into(),
        "swift" => tree_sitter_swift::LANGUAGE.into(),
        "ruby" => tree_sitter_ruby::LANGUAGE.into(),
        "go" => tree_sitter_go::LANGUAGE.into(),
        "rust" => tree_sitter_rust::LANGUAGE.into(),
        "objective-c" => tree_sitter_objc::LANGUAGE.into(),
        _ => return None,
    })
}

/// How to cut a file into drawers, in characters.
#[derive(Clone, Copy)]
pub struct Cut {
    pub size: usize,
    /// Repeated between the parts of code that has no structure to follow.
    pub overlap: usize,
    /// A shorter rest is added to the drawer before it.
    pub min: usize,
}

/// Cuts code into drawers. `None` when it cannot be parsed. Lines are counted from one in the
/// trimmed text.
pub fn split(language: &str, path: &Path, content: &str, cut: Cut) -> Option<Vec<Piece>> {
    let content = content.trim();
    let mut parser = Parser::new();
    parser.set_language(&grammar(language, &extension(path))?).ok()?;
    let started = Instant::now();
    let mut watch = |_: &tree_sitter::ParseState| match started.elapsed() > MAX_TIME {
        true => ControlFlow::Break(()),
        false => ControlFlow::Continue(()),
    };
    let options = ParseOptions::new().progress_callback(&mut watch);
    let bytes = content.as_bytes();
    let tree = parser.parse_with_options(
        &mut |at, _| &bytes[at.min(bytes.len())..],
        None,
        Some(options),
    )?;

    let splitter = Splitter { content, cut };
    let mut ranges = Vec::new();
    splitter.cut(0..content.len(), children(tree.root_node()), 0, &mut ranges);
    let mut symbols = Vec::new();
    definitions(tree.root_node(), content, &mut symbols);

    let (mut out, mut line, mut counted) = (Vec::new(), 1, 0);
    for range in splitter.join(ranges) {
        let raw = &content[range.clone()];
        let text = raw.trim_matches('\n').trim_end();
        let start = range.start + (raw.len() - raw.trim_start_matches('\n').len());
        line += content[counted..start].matches('\n').count();
        counted = start;
        let here = start..start + text.len();
        let names = named(&symbols, &here);
        for part in splitter.lines(text) {
            let (first, last) = (line + part.first - 1, line + part.last - 1);
            out.push(Piece { text: part.text, first, last, symbols: names.clone() });
        }
    }
    Some(out)
}

fn children(node: Node<'_>) -> Vec<Node<'_>> {
    node.children(&mut node.walk()).collect()
}

struct Splitter<'a> {
    content: &'a str,
    cut: Cut,
}

impl Splitter<'_> {
    fn chars(&self, range: Range<usize>) -> usize {
        // Counting bytes first is much faster, and settles most cases.
        if range.len() <= self.cut.size { range.len() } else { self.content[range].chars().count() }
    }

    /// Fills drawers with neighbouring nodes, and opens a node only when it is too large.
    /// `whole` also covers what lies between the nodes, so that nothing is lost.
    fn cut(
        &self,
        whole: Range<usize>,
        nodes: Vec<Node>,
        depth: usize,
        out: &mut Vec<Range<usize>>,
    ) {
        if self.chars(whole.clone()) <= self.cut.size || nodes.is_empty() || depth > MAX_DEPTH {
            out.push(whole);
            return;
        }
        let units = self.units(nodes);
        let (mut start, mut end) = (whole.start, whole.start);
        let last = units.len() - 1;
        for (i, unit) in units.into_iter().enumerate() {
            let stop = if i == last { whole.end } else { unit[unit.len() - 1].end_byte() };
            // Some grammars give a node that starts before the one in front of it ends.
            let stop = stop.clamp(end, whole.end);
            if self.chars(start..stop) <= self.cut.size {
                end = stop;
                continue;
            }
            let fits = self.chars(end..stop) <= self.cut.size;
            // The head of a function goes with the start of its body.
            let head = !fits && depth > 0 && self.chars(start..end) <= self.cut.size / 4;
            if head {
                end = start;
            } else if end > start {
                out.push(start..end);
            }
            if fits {
                (start, end) = (end, stop);
                continue;
            }
            // The comment above a function goes with its first lines.
            let mut inside = unit;
            if let Some(large) = inside.pop() {
                if inside.is_empty() {
                    inside = children(large);
                } else if large.end_byte() - large.start_byte() > self.cut.size {
                    inside.extend(children(large));
                } else {
                    inside.push(large);
                }
            }
            self.cut(end..stop, inside, depth + 1, out);
            (start, end) = (stop, stop);
        }
        if whole.end > start {
            out.push(start..whole.end);
        }
    }

    /// Groups nodes that belong together: comments and attributes with what follows them.
    fn units<'t>(&self, nodes: Vec<Node<'t>>) -> Vec<Vec<Node<'t>>> {
        let leads = |n: &Node| {
            let kind = n.kind();
            kind.contains("comment") || kind == "attribute_item" || kind == "decorator"
        };
        let mut units: Vec<Vec<Node>> = Vec::new();
        for node in nodes {
            let joins = units.last().and_then(|u| u.last()).is_some_and(|before| {
                let between = self.content.get(before.end_byte()..node.start_byte());
                leads(before) && between.is_some_and(|t| t.matches('\n').count() < 2)
            });
            match units.last_mut() {
                Some(unit) if joins => unit.push(node),
                _ => units.push(vec![node]),
            }
        }
        units
    }

    /// Adds a short rest, such as a closing brace, to the drawer before it, and a short start,
    /// such as the first line of a class, to the one after it.
    fn join(&self, ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
        let mut out: Vec<Range<usize>> = Vec::new();
        let short = |r: &Range<usize>| {
            let text = self.content[r.clone()].trim();
            text.chars().count() < self.cut.min
        };
        let closes = |r: &Range<usize>| {
            let text = self.content[r.clone()].trim();
            text.starts_with("end") || !text.contains(char::is_alphanumeric)
        };
        let mut start = None;
        let last = ranges.len().saturating_sub(1);
        for (i, range) in ranges.into_iter().enumerate() {
            let range = start.take().unwrap_or(range.start)..range.end;
            match out.last_mut() {
                Some(before) if short(&range) && (i == last || closes(&range)) => {
                    before.end = range.end;
                }
                _ if i < last && short(&range) => start = Some(range.start),
                _ => out.push(range),
            }
        }
        out
    }

    /// Cuts what is still too large, such as a long string, at its lines.
    fn lines(&self, text: &str) -> Vec<Piece> {
        let whole = |text: &str| Piece {
            text: text.to_owned(),
            first: 1,
            last: 1 + text.matches('\n').count(),
            symbols: vec![],
        };
        if text.trim().is_empty() {
            return vec![];
        }
        if text.chars().count() <= self.cut.size + self.cut.min {
            return vec![whole(text)];
        }
        project::chunk(text, self.cut.size, self.cut.overlap, 1)
    }
}

// ---------------------------------------------------------------- names

struct Symbol {
    range: Range<usize>,
    name: String,
}

/// Lists what the code defines, in order. A method is `Class.method`.
fn definitions(root: Node, content: &str, out: &mut Vec<Symbol>) {
    let mut cursor = root.walk();
    let mut open: Vec<(usize, String)> = Vec::new();
    let mut heading: Option<usize> = None;
    loop {
        let node = cursor.node();
        while open.last().is_some_and(|(end, _)| *end <= node.start_byte()) {
            open.pop();
        }
        if node.is_named()
            && node.parent().is_some()
            && let Some(own) = name(node, content)
        {
            let name = match open.last() {
                Some((_, outer)) if node.kind() != "rule_set" => format!("{outer}.{own}"),
                _ => own,
            };
            let mut range = node.byte_range();
            if HEADINGS.contains(&node.kind()) {
                if let Some(before) = heading {
                    let symbol: &mut Symbol = &mut out[before];
                    symbol.range.end = range.start;
                }
                heading = Some(out.len());
                range.end = content.len();
            } else {
                open.push((range.end, name.clone()));
            }
            out.push(Symbol { range, name });
        }
        if (cursor.depth() as usize) < MAX_DEPTH && cursor.goto_first_child() {
            continue;
        }
        while !cursor.goto_next_sibling() {
            if !cursor.goto_parent() {
                return;
            }
        }
    }
}

/// The name a node defines, if it defines one.
fn name(node: Node, content: &str) -> Option<String> {
    let kind = node.kind();
    let text = |n: Node| content.get(n.byte_range()).unwrap_or_default();
    let clean = |raw: &str| {
        let raw = raw.split_whitespace().collect::<Vec<_>>().join(" ").replace(';', ",");
        let short: String = raw.trim_matches([':', '"', '`']).chars().take(MAX_NAME).collect();
        (!short.is_empty()).then_some(short)
    };
    let first = |wanted: &dyn Fn(&str) -> bool| {
        children(node).into_iter().find(|n| n.is_named() && wanted(n.kind()))
    };
    // `const f = () => ...` and `exports.f = function ...`
    let function = |field: &str| {
        let value = node.child_by_field_name(field).map(|v| v.kind());
        matches!(value, Some("arrow_function" | "function_expression" | "function" | "class"))
    };
    match kind {
        "variable_declarator" if function("value") => {
            return clean(text(node.child_by_field_name("name")?));
        }
        "assignment_expression" if function("right") => {
            return clean(text(node.child_by_field_name("left")?));
        }
        _ if !DEFINITIONS.contains(&kind) => return None,
        // Naming a type to use it is not defining it.
        "struct_specifier" | "union_specifier" | "enum_specifier" | "class_specifier" => {
            node.child_by_field_name("body")?;
        }
        "rule_set" => return clean(text(first(&|k| k == "selectors")?)),
        "rule" => return clean(text(first(&|k| k == "targets")?)),
        "label" => return clean(text(node)),
        "from_instruction" => {
            return clean(text(first(&|k| k == "image_alias").or_else(|| first(&|_| true))?));
        }
        "impl_item" => {
            let subject = text(node.child_by_field_name("type")?);
            return clean(
                match node.child_by_field_name("trait") {
                    Some(of) => format!("{} for {subject}", text(of)),
                    None => subject.into(),
                }
                .as_str(),
            );
        }
        "function_def" | "macro_def" => {
            let head = first(&|k| k.ends_with("_command"))?;
            let list = children(head).into_iter().find(|n| n.kind() == "argument_list")?;
            return clean(text(list.named_child(0)?));
        }
        _ => {}
    }
    if let Some(found) = node.child_by_field_name("name") {
        let own = text(found);
        // Go puts the type a method belongs to in front of its name.
        if let Some(receiver) = node.child_by_field_name("receiver") {
            let of = text(receiver).trim_matches(['(', ')']).split(['*', ' ']).next_back()?;
            return clean(&format!("{of}.{own}"));
        }
        return clean(own);
    }
    // C names a function inside the shape of its type, as in `int *f(void)`.
    if let Some(mut inner) = node.child_by_field_name("declarator") {
        while let Some(next) = inner
            .child_by_field_name("declarator")
            .or_else(|| inner.named_child(0).filter(|_| inner.kind() == "reference_declarator"))
        {
            inner = next;
        }
        return clean(text(inner));
    }
    let named = |k: &str| {
        k.ends_with("identifier")
            || matches!(k, "simple_name" | "function_name" | "object_reference" | "keyframes_name")
    };
    clean(text(first(&named)?))
}

/// What a drawer defines, or else the innermost definition it is a part of.
fn named(symbols: &[Symbol], range: &Range<usize>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let inside = |s: &&Symbol| range.contains(&s.range.start);
    let around = |s: &&Symbol| s.range.start < range.start && s.range.end > range.start;
    let outer = symbols.iter().rev().find(around);
    for s in outer.into_iter().chain(symbols.iter().filter(inside)) {
        if !out.contains(&s.name) && out.len() < MAX_SYMBOLS {
            out.push(s.name.clone());
        }
    }
    out
}

// ---------------------------------------------------------------- notebooks

/// The cells of a Jupyter notebook, each with the language it is written in. Output is left out:
/// it is made from the code, and is often a picture.
pub fn notebook(raw: &str) -> Result<Vec<(String, String)>> {
    let data: Value = serde_json::from_str(raw).context("not a notebook")?;
    let main = data["metadata"]["kernelspec"]["language"]
        .as_str()
        .or(data["metadata"]["language_info"]["name"].as_str())
        .unwrap_or("python")
        .to_lowercase();
    // Notebooks from before 2015 keep their cells in worksheets.
    let cells = data["cells"].as_array().or(data["worksheets"][0]["cells"].as_array());
    let cells = cells.context("the notebook has no cells")?;
    let read = |cell: &Value| {
        let source = if cell["source"].is_null() { &cell["input"] } else { &cell["source"] };
        let text = match source {
            Value::Array(lines) => lines.iter().filter_map(Value::as_str).collect(),
            other => other.as_str().unwrap_or_default().to_owned(),
        };
        let language = if cell["cell_type"] == "code" { main.clone() } else { "markdown".into() };
        (language, text.trim().to_owned())
    };
    Ok(cells.iter().map(read).filter(|(_, text)| !text.is_empty()).collect())
}

/// Cuts a notebook into drawers that follow its cells. Lines are counted in the cells' joined text.
pub fn split_notebook(cells: &[(String, String)], cut: Cut) -> Vec<Piece> {
    let (mut out, mut line): (Vec<Piece>, usize) = (Vec::new(), 1);
    for (language, text) in cells {
        let size = text.chars().count();
        let fits = |p: &Piece| p.text.chars().count() + size + 2 <= cut.size;
        let parts = split(language, Path::new(""), text, cut)
            .unwrap_or_else(|| project::chunk(text, cut.size, cut.overlap, 1));
        let joined = parts.len() == 1 && out.last().is_some_and(fits);
        for part in parts {
            let (first, last) = (line + part.first - 1, line + part.last - 1);
            match out.last_mut() {
                // Text is often about the code right below it.
                Some(before) if joined => {
                    before.text = format!("{}\n\n{}", before.text, part.text);
                    before.last = last;
                    before.symbols.extend(part.symbols);
                }
                _ => out.push(Piece { first, last, ..part }),
            }
        }
        line += text.matches('\n').count() + 2;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUT: Cut = Cut { size: 800, overlap: 100, min: 50 };

    /// A small file in every language, and what it defines.
    const SAMPLES: &[(&str, &str, &str, &str)] = &[
        ("a.html", "html", "<body>\n<h1>Hi</h1>\n<script>let a = 1</script>\n</body>", ""),
        (
            "a.js",
            "javascript",
            "class A { b() {} }\nconst g = () => 1;\nexports.h = function () {};",
            "A;A.b;g;exports.h",
        ),
        ("a.css", "css", ".a, .b { color: red }\n@keyframes k { from { top: 0 } }", ".a, .b;k"),
        ("a.py", "python", "@dec\nclass A:\n  def b(self): pass\nasync def c(): pass", "A;A.b;c"),
        (
            "a.tsx",
            "typescript",
            "export const F = () => <p/>;\ninterface I { a: string }\ntype T = string;\nenum E { A }",
            "F;I;T;E",
        ),
        ("a.sh", "shell", "foo() { echo 1; }\nfunction bar { echo 2; }", "foo;bar"),
        (
            "Dockerfile.dev",
            "dockerfile",
            "FROM rust:1 AS build\nRUN cargo build\nFROM debian\nCOPY --from=build /x /y",
            "build;debian",
        ),
        ("A.java", "java", "class A { A() {} int b() { return 1; } }", "A;A.A;A.b"),
        (
            "a.cpp",
            "cpp",
            "namespace n { class B { int d() { return 1; } }; }\nint *n::B::c(int x) { return 0; }",
            "n;n.B;n.B.d;n::B::c",
        ),
        (
            "a.c",
            "c",
            "typedef struct { int a; } T;\nstruct S { int a; };\nstatic struct S *g(int x) { return 0; }",
            "T;S;g",
        ),
        ("Makefile", "makefile", "all: main.o\n\tcc -o x\n\nclean:\n\trm x\n", "all;clean"),
        ("a.bat", "batch", "@echo off\ncall :build\n:build\necho hi\n", "build"),
        (
            "a.ps1",
            "powershell",
            "function Get-Foo { 1 }\nclass A { [int] F() { return 1 } }",
            "Get-Foo;A;A.F",
        ),
        ("a.php", "php", "<?php\nclass B { function c() {} }\nfunction d() {}", "B;B.c;d"),
        (
            "a.cs",
            "csharp",
            "namespace N { class B { int C() { return 1; } } record R(int x); }",
            "N;N.B;N.B.C;N.R",
        ),
        ("CMakeLists.txt", "cmake", "function(foo a)\n set(a 1)\nendfunction()\n", "foo"),
        ("a.scss", "scss", "@mixin big($x) { a: $x }\n.a { .b { top: 0 } }", "big;.a;.b"),
        ("a.kt", "kotlin", "class A {\n fun f() = 1\n}\nobject B { }\nfun g() {}", "A;A.f;B;g"),
        (
            "a.sql",
            "sql",
            "CREATE TABLE app.users (id int);\nCREATE FUNCTION one() RETURNS int AS $$\nBEGIN\n  RETURN 1;\nEND;\n$$ LANGUAGE plpgsql;",
            "app.users;one",
        ),
        ("a.swift", "swift", "struct S {\n func f() -> Int { 1 }\n}\nprotocol P { }", "S;S.f;P"),
        ("a.rb", "ruby", "module A\n class B\n  def self.e; end\n end\nend", "A;A.B;A.B.e"),
        (
            "a.go",
            "go",
            "package a\ntype S struct { A int }\nfunc (s *S) F() {}\nfunc G() {}",
            "S;S.F;G",
        ),
        (
            "a.rs",
            "rust",
            "struct S;\nimpl Clone for S { fn f() {} }",
            "S;Clone for S;Clone for S.f",
        ),
        (
            "a.m",
            "objective-c",
            "#import <X.h>\n@implementation Foo\n- (void)bar:(int)x { y(); }\n@end",
            "Foo;Foo.bar",
        ),
    ];

    #[test]
    fn every_language_is_read() {
        let mut wrong = Vec::new();
        for (file, wanted, text, symbols) in SAMPLES {
            let path = Path::new(file);
            assert_eq!(language(path, text), Some(*wanted), "{file}");
            let pieces = split(wanted, path, text, CUT).unwrap();
            assert_eq!(pieces.len(), 1, "{file}");
            assert_eq!(pieces[0].text, text.trim(), "{file}");
            let found = pieces[0].symbols.join(";");
            if found != *symbols {
                wrong.push(format!("{file}: {found}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
        // The notebook test below reads the last one.
        assert_eq!(SAMPLES.len() + 1, LANGUAGES.len());
        assert_eq!(LANGUAGES.len(), 25);
    }

    #[test]
    fn shared_extensions_are_told_apart() {
        for (file, text, wanted) in [
            ("a.h", "int f(void);", Some("c")),
            ("a.h", "namespace a { }", Some("cpp")),
            ("a.h", "@interface A\n@end", Some("objective-c")),
            ("a.m", "function y = f(x)\n% MATLAB\nend", None),
            ("Dockerfile.md", "# About", None),
            ("a.txt", "class", None),
        ] {
            assert_eq!(language(Path::new(file), text), wanted, "{file} {text}");
        }
    }

    #[test]
    fn functions_stay_whole_and_nothing_is_lost() {
        let body = "    let value = compute(1, 2, 3);\n".repeat(12);
        let function = |n: usize| format!("/// Does step {n}.\nfn step_{n}() {{\n{body}}}\n\n");
        let long = format!("impl Big {{\n    fn all() {{\n{}    }}\n}}\n", body.repeat(5));
        let text = format!("use a::b;\n\n{}{}{}{long}", function(1), function(2), function(3));
        let pieces = split("rust", Path::new("a.rs"), &text, CUT).unwrap();
        for n in 1..4 {
            let whole = function(n);
            assert!(pieces.iter().any(|p| p.text.contains(whole.trim())), "{n}: {pieces:#?}");
        }
        assert!(pieces.iter().all(|p| p.text.chars().count() <= CUT.size + CUT.min));
        let squeeze = |t: &str| t.split_whitespace().collect::<String>();
        let all: String = pieces.iter().map(|p| squeeze(&p.text)).collect();
        assert_eq!(all, squeeze(&text));
        assert_eq!(pieces.last().unwrap().symbols, ["Big.all"]);
        let lines: Vec<&str> = text.trim().lines().collect();
        for p in &pieces {
            assert_eq!(p.text, lines[p.first - 1..p.last].join("\n"));
        }
    }

    #[test]
    fn text_without_structure_is_cut_by_length() {
        let text = format!("x = \"{}\"", "word ".repeat(900));
        let pieces = split("python", Path::new("a.py"), &text, CUT).unwrap();
        assert!(pieces.len() > 4 && pieces.iter().all(|p| p.text.chars().count() <= 850));
    }

    #[test]
    fn notebooks_are_read_by_cell() {
        let raw = r##"{"metadata": {"kernelspec": {"language": "python"}}, "cells": [
            {"cell_type": "markdown", "source": ["# Load\n", "the data"]},
            {"cell_type": "code", "source": "def load():\n    return 1", "outputs": [{"text": "noise"}]}
        ]}"##;
        let cells = notebook(raw).unwrap();
        let pieces = split_notebook(&cells, CUT);
        assert_eq!(pieces.len(), 1);
        assert_eq!(pieces[0].text, "# Load\nthe data\n\ndef load():\n    return 1");
        assert_eq!((pieces[0].first, pieces[0].last), (1, 5));
        assert_eq!(pieces[0].symbols, ["load"]);
        assert!(notebook("{}").is_err());
    }
}
