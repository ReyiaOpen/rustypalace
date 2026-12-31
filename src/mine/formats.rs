//! Reads the text of PDF, Word, PowerPoint, Excel, RTF and EPUB files, as Markdown where the
//! file says what is a heading, a list or a table. The files themselves are never changed.

use std::collections::{BTreeMap, HashMap};
use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::{Arc, LazyLock};

use anyhow::{Context, Error, Result, bail, ensure};
use calamine::{Data, Reader as _};
use rayon::prelude::*;
use regex::Regex;
use roxmltree::{Document, Node};

use super::source;
use crate::ocr::{Pages, Reader};

const EXTENSIONS: &[&str] = &["pdf", "docx", "pptx", "xlsx", "rtf", "epub"];
/// The most text to unpack from one part of a file. Small archives can unpack to anything.
const MAX_PART: u64 = 200 << 20;
/// The most text to unpack from all parts of a file, which may name one part many times.
const MAX_PARTS: u64 = 1 << 30;
/// How deep the elements of a document may be nested. The code below calls itself for each level,
/// and a full stack ends the whole program. Real documents stay below 100.
const MAX_DEPTH: usize = 256;
/// Tags that an EPUB page may leave open. Reading it takes longer the more there are.
const MAX_OPEN: usize = 10_000;
/// The deepest level of a list that Word itself can make. They count from 0.
const MAX_LEVEL: usize = 8;
/// The most cells in the table made from a sheet, empty ones included.
const MAX_CELLS: usize = 4_000_000;

pub fn is_document(path: &Path) -> bool {
    let extension = path.extension().unwrap_or_default().to_string_lossy().to_lowercase();
    EXTENSIONS.contains(&extension.as_str())
}

/// Whether macOS keeps the file in iCloud only. Reading it would wait for a download.
#[cfg(target_os = "macos")]
fn is_offloaded(path: &Path) -> bool {
    use std::os::macos::fs::MetadataExt;
    std::fs::symlink_metadata(path).is_ok_and(|m| m.st_flags() & 0x4000_0000 != 0)
}

#[cfg(not(target_os = "macos"))]
fn is_offloaded(_: &Path) -> bool {
    false
}

/// What came out of a document.
pub struct Extracted {
    pub text: String,
    pub mtime: f64,
    /// How many pages were read as pictures.
    pub scanned: usize,
    /// Why some pages were left out, when that may be different the next time.
    pub unread: Option<Error>,
}

pub fn extract(path: &Path, reader: GetReader) -> Result<Extracted> {
    ensure!(!is_offloaded(path), "is stored in iCloud only; download it first");
    let (raw, meta) = source::read_bytes(path, source::MAX_FILE)?;
    let extension = path.extension().unwrap_or_default().to_string_lossy().to_lowercase();
    let (mut scanned, mut unread) = (0, None);
    let text = if raw.is_empty() {
        String::new()
    } else {
        match extension.as_str() {
            "pdf" => pdf(&raw, reader).map(|found| {
                (scanned, unread) = (found.scanned, found.unread);
                found.text
            }),
            "docx" => docx(&raw),
            "pptx" => pptx(&raw),
            "xlsx" => xlsx(&raw),
            "epub" => epub(&raw),
            "rtf" => Ok(rtf(&source::decode(&raw).0)),
            _ => bail!("is not a kind of document that can be read"),
        }
        .with_context(|| format!("cannot read the {extension} file"))?
    };
    Ok(Extracted { text, mtime: source::mtime(&meta), scanned, unread })
}

// ---------------------------------------------------------------- PDF

/// Gets the models that read scanned pages, or `None` if that is turned off. It is only called when
/// there is such a page, because the models may have to be downloaded.
pub type GetReader<'a> = &'a dyn Fn() -> Result<Option<Arc<Reader>>>;

/// A page with fewer letters is read as a picture too, if it has pictures. Scanners and offices
/// add a line such as a page number or a stamp to the pictures.
const FEW: usize = 50;

fn letters(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphanumeric()).count()
}

/// Whether most of the text is nonsense, because the PDF does not say which letters it shows.
fn garbled(text: &str) -> bool {
    let odd = |c: &char| matches!(c, '\u{fffd}' | '\u{e000}'..='\u{f8ff}') || c.is_control();
    let shown = text.chars().filter(|c| !c.is_whitespace());
    shown.clone().filter(odd).count() * 3 > shown.count()
}

struct Pdf {
    text: String,
    scanned: usize,
    unread: Option<Error>,
}

/// The libraries stop with a panic on some files that break the PDF rules.
fn guard<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
        .unwrap_or_else(|_| bail!("the PDF breaks the format's rules"))
}

fn pdf(raw: &[u8], reader: GetReader) -> Result<Pdf> {
    let doc = guard(|| {
        let mut read = pdf_extract::Document::load_mem(raw)?;
        if read.is_encrypted() {
            read.decrypt("").ok().context("a password is needed")?;
        }
        Ok(read)
    })?;
    let mut pages: Vec<Result<String>> = Vec::new();
    let mut pictures = Vec::new();
    for (number, id) in doc.get_pages() {
        let page = guard(|| {
            let mut text = String::new();
            let mut output = pdf_extract::PlainTextOutput::new(&mut text);
            pdf_extract::output_doc_page(&doc, &mut output, number)?;
            let lines: Vec<&str> = text.lines().map(str::trim_end).collect();
            Ok(lines.join("\n").trim().to_owned())
        });
        let has_pictures = || doc.get_page_images(id).is_ok_and(|all| !all.is_empty());
        let as_picture = page.as_deref().map_or(true, |text| {
            text.is_empty() || garbled(text) || (letters(text) < FEW && has_pictures())
        });
        pictures.extend(as_picture.then_some(pages.len()));
        pages.push(page);
    }
    let (mut scanned, mut unread) = (0, None);
    let reader = if pictures.is_empty() { Ok(None) } else { reader() };
    match reader {
        Ok(Some(reader)) => {
            let read = guard(|| Pages::open(raw)).map(|drawn| {
                let read = |i: &usize| (*i, guard(|| reader.page(drawn.draw(*i)?)));
                pictures.par_iter().map(read).collect::<Vec<_>>()
            });
            let read = read.unwrap_or_else(|e| {
                tracing::warn!("the pages of a PDF cannot be drawn: {e:#}");
                vec![]
            });
            for (i, text) in read {
                let had = pages[i].as_deref().ok().filter(|t| !garbled(t)).map_or(0, letters);
                match text {
                    Ok(text) if letters(&text) > had => {
                        pages[i] = Ok(text);
                        scanned += 1;
                    }
                    Ok(_) => {}
                    Err(e) => tracing::warn!("page {} of a PDF cannot be read: {e:#}", i + 1),
                }
            }
        }
        Ok(None) => {}
        Err(e) => unread = Some(e.context("cannot read the scanned pages")),
    }
    let mut failed = None;
    let mut texts = Vec::new();
    for (i, page) in pages.into_iter().enumerate() {
        match page {
            Ok(text) => texts.push(text),
            Err(e) => {
                tracing::warn!("page {} of a PDF was left out: {e:#}", i + 1);
                failed = Some(e);
            }
        }
    }
    texts.retain(|t| !t.is_empty());
    match failed {
        Some(e) if texts.is_empty() && unread.is_none() => Err(e),
        _ => Ok(Pdf { text: texts.join("\n\n"), scanned, unread }),
    }
}

// ---------------------------------------------------------------- zipped XML

struct Package<'a> {
    archive: zip::ZipArchive<Cursor<&'a [u8]>>,
    /// How much more may be unpacked.
    left: u64,
}

impl<'a> Package<'a> {
    fn open(raw: &'a [u8]) -> Result<Self> {
        // Word and PowerPoint files with a password are not zip archives.
        ensure!(!raw.starts_with(b"\xd0\xcf\x11\xe0"), "it is encrypted, or in an older format");
        Ok(Self { archive: zip::ZipArchive::new(Cursor::new(raw))?, left: MAX_PARTS })
    }

    fn text(&mut self, name: &str) -> Result<String> {
        let part = self.archive.by_name(name).with_context(|| format!("{name} is missing"))?;
        let mut raw = Vec::new();
        part.take(MAX_PART + 1).read_to_end(&mut raw)?;
        let size = raw.len() as u64;
        ensure!(size <= MAX_PART, "{name} is too large");
        self.left = self.left.checked_sub(size).context("it unpacks to too much text")?;
        Ok(source::decode(&raw).0)
    }

    /// The targets of a part's relationships, by id, with the last word of their type.
    fn links(&mut self, part: &str) -> HashMap<String, (String, String)> {
        let (folder, name) = part.rsplit_once('/').unwrap_or(("", part));
        let Ok(text) = self.text(&format!("{folder}/_rels/{name}.rels")) else {
            return HashMap::new();
        };
        let Ok(doc) = parse(&text) else { return HashMap::new() };
        let links = doc.descendants().filter(|n| n.has_tag_name_local("Relationship"));
        let link = |n: Node<'_, '_>| {
            let target = n.attribute("Target")?;
            let target = match n.attribute("TargetMode") {
                Some("External") => target.to_owned(),
                _ => join(folder, target),
            };
            let kind = n.attribute("Type")?.rsplit('/').next()?.to_owned();
            Some((n.attribute("Id")?.to_owned(), (target, kind)))
        };
        links.filter_map(link).collect()
    }
}

/// Resolves a path inside an archive.
fn join(folder: &str, target: &str) -> String {
    let mut parts: Vec<&str> = match target.strip_prefix('/') {
        Some(_) => vec![],
        None => folder.split('/').filter(|p| !p.is_empty()).collect(),
    };
    for part in target.split('/') {
        match part {
            "" | "." => {}
            ".." => drop(parts.pop()),
            part => parts.push(part),
        }
    }
    parts.join("/")
}

fn parse(text: &str) -> Result<Document<'_>> {
    // EPUB pages often name a DTD. It is not read, and entities cannot refer to other files.
    let options = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    let doc = Document::parse_with_options(text, options)?;
    ensure!(depth(&doc) <= MAX_DEPTH, "its elements are nested too deeply");
    Ok(doc)
}

/// How many elements are inside each other at most, found without recursion.
fn depth(doc: &Document<'_>) -> usize {
    let mut depths: HashMap<roxmltree::NodeId, usize> = HashMap::new();
    // Parents come before their children.
    for node in doc.descendants().filter(Node::is_element) {
        let above = node.parent().and_then(|p| depths.get(&p.id())).copied().unwrap_or(0);
        depths.insert(node.id(), above + 1);
    }
    depths.into_values().max().unwrap_or(0)
}

/// How many tags of a page are open at once at most, whether or not they are ever closed.
fn open_tags(html: &str) -> usize {
    static TAG: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"<(/?)([a-zA-Z][^\s/>]*)[^<>]*?(/?)>").unwrap());
    const EMPTY: &[&str] =
        &["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "wbr"];
    let (mut now, mut most) = (0usize, 0);
    for tag in TAG.captures_iter(html) {
        if &tag[1] == "/" {
            now = now.saturating_sub(1);
        } else if tag[3].is_empty() && !EMPTY.contains(&tag[2].to_ascii_lowercase().as_str()) {
            now += 1;
            most = most.max(now);
        }
    }
    most
}

trait Local<'a, 'i> {
    fn has_tag_name_local(&self, name: &str) -> bool;
    fn child(&self, name: &str) -> Option<Node<'a, 'i>>;
    fn at(&self, path: &[&str]) -> Option<Node<'a, 'i>>;
    fn attr(&self, name: &str) -> Option<&'a str>;
}

/// Names without their namespaces, which differ between the strict and the common formats.
impl<'a, 'i> Local<'a, 'i> for Node<'a, 'i> {
    fn has_tag_name_local(&self, name: &str) -> bool {
        self.is_element() && self.tag_name().name() == name
    }
    fn child(&self, name: &str) -> Option<Node<'a, 'i>> {
        self.children().find(|n| n.has_tag_name_local(name))
    }
    fn at(&self, path: &[&str]) -> Option<Node<'a, 'i>> {
        path.iter().try_fold(*self, |n, name| n.child(name))
    }
    fn attr(&self, name: &str) -> Option<&'a str> {
        self.attributes().find(|a| a.name() == name).map(|a| a.value())
    }
}

fn table(rows: &[Vec<String>]) -> String {
    static BREAK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s*\n\s*").unwrap());
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    let line = |row: &Vec<String>| {
        let cell = |i: usize| {
            let text = row.get(i).map_or("", String::as_str).trim();
            BREAK.replace_all(text, " ").replace('|', "\\|")
        };
        format!("| {} |", (0..width).map(cell).collect::<Vec<_>>().join(" | "))
    };
    let mut lines: Vec<String> = rows.iter().map(line).collect();
    if width > 0 {
        lines.insert(1, format!("|{}", " --- |".repeat(width)));
    }
    lines.join("\n")
}

// ---------------------------------------------------------------- Word

#[derive(Default)]
struct Word {
    /// Style id to its name and its list number, if the style makes a list.
    styles: HashMap<String, (String, Option<(String, usize)>)>,
    /// List number and level to whether the items are numbered.
    ordered: HashMap<(String, usize), bool>,
    links: HashMap<String, (String, String)>,
    counters: HashMap<(String, usize), usize>,
    in_list: bool,
    notes: Vec<(String, String)>,
}

fn numbering(properties: Option<Node<'_, '_>>) -> Option<(String, usize)> {
    let list = properties?.child("numPr")?;
    let level = list.child("ilvl").and_then(|n| n.attr("val")?.parse().ok()).unwrap_or(0);
    let level = level.min(MAX_LEVEL);
    Some((list.child("numId")?.attr("val")?.to_owned(), level))
}

fn docx(raw: &[u8]) -> Result<String> {
    let mut package = Package::open(raw)?;
    let root = package.links("");
    let main = root.values().find(|(_, kind)| kind == "officeDocument").map(|(t, _)| t.clone());
    let main = main.unwrap_or_else(|| "word/document.xml".into());
    let body = package.text(&main)?;
    let mut word = Word { links: package.links(&main), ..Word::default() };
    let part = |links: &HashMap<String, (String, String)>, kind: &str| {
        links.values().find(|(_, k)| k == kind).map(|(target, _)| target.clone())
    };
    if let Some(text) = part(&word.links, "styles").and_then(|p| package.text(&p).ok()) {
        let doc = parse(&text)?;
        for style in doc.descendants().filter(|n| n.has_tag_name_local("style")) {
            let Some(id) = style.attr("styleId") else { continue };
            let name = style.child("name").and_then(|n| n.attr("val")).unwrap_or(id);
            let list = numbering(style.child("pPr"));
            word.styles.insert(id.to_owned(), (name.to_lowercase(), list));
        }
    }
    if let Some(text) = part(&word.links, "numbering").and_then(|p| package.text(&p).ok()) {
        let doc = parse(&text)?;
        let root = doc.root_element();
        let mut kinds: HashMap<(&str, usize), bool> = HashMap::new();
        for list in root.children().filter(|n| n.has_tag_name_local("abstractNum")) {
            for level in list.children().filter(|n| n.has_tag_name_local("lvl")) {
                let id = list.attr("abstractNumId").unwrap_or("");
                let index = level.attr("ilvl").and_then(|v| v.parse().ok()).unwrap_or(0);
                let format = level.child("numFmt").and_then(|n| n.attr("val"));
                kinds.insert((id, index), !matches!(format, Some("bullet" | "none") | None));
            }
        }
        for num in root.children().filter(|n| n.has_tag_name_local("num")) {
            let from = num.child("abstractNumId").and_then(|n| n.attr("val"));
            let (Some(id), Some(from)) = (num.attr("numId"), from) else { continue };
            for ((_, level), ordered) in kinds.iter().filter(|((k, _), _)| *k == from) {
                word.ordered.insert((id.to_owned(), *level), *ordered);
            }
        }
    }
    let mut noted = HashMap::new();
    for kind in ["footnotes", "endnotes"] {
        let Some(path) = part(&word.links, kind) else { continue };
        let Ok(text) = package.text(&path) else { continue };
        let doc = parse(&text)?;
        let single = &kind[..kind.len() - 1];
        for note in doc.descendants().filter(|n| n.has_tag_name_local(single)) {
            // Notes with a type hold the lines that separate notes from the text.
            if let (Some(id), None) = (note.attr("id"), note.attr("type")) {
                let text = word.blocks(note).join(" ");
                noted.insert((single.to_owned(), id.to_owned()), text.trim().to_owned());
            }
        }
    }
    let doc = parse(&body)?;
    let content = doc.root_element().child("body").context("the document has no body")?;
    let mut blocks = word.blocks(content);
    for (i, (kind, id)) in std::mem::take(&mut word.notes).into_iter().enumerate() {
        if let Some(text) = noted.get(&(kind, id)) {
            blocks.push(format!("[{}] {text}", i + 1));
        }
    }
    Ok(blocks.join("\n\n"))
}

impl Word {
    fn blocks(&mut self, parent: Node<'_, '_>) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        self.collect(parent, &mut out);
        out
    }

    fn collect(&mut self, parent: Node<'_, '_>, out: &mut Vec<String>) {
        for node in parent.children().filter(Node::is_element) {
            match node.tag_name().name() {
                "p" => {
                    let follows = self.in_list;
                    let (text, list) = self.paragraph(node);
                    if text.trim().is_empty() {
                        continue;
                    }
                    self.in_list = list;
                    match out.last_mut() {
                        Some(last) if list && follows => *last += &format!("\n{text}"),
                        _ => out.push(text),
                    }
                }
                "tbl" => {
                    self.in_list = false;
                    let mut rows = Vec::new();
                    for row in descend(node, "tr") {
                        let cells = descend(row, "tc");
                        rows.push(cells.into_iter().map(|c| self.blocks(c).join(" ")).collect());
                    }
                    self.in_list = false;
                    out.push(table(&rows));
                }
                // Deleted and moved-away text is no longer part of the document.
                "del" | "moveFrom" | "sectPr" | "pPr" => {}
                _ => self.collect(node, out),
            }
        }
    }

    fn paragraph(&mut self, node: Node<'_, '_>) -> (String, bool) {
        let properties = node.child("pPr");
        let style = properties.and_then(|p| p.child("pStyle")?.attr("val"));
        let (name, styled) = style.and_then(|s| self.styles.get(s)).cloned().unwrap_or_default();
        let mut runs: Vec<(String, bool, bool)> = Vec::new();
        let mut boxes = Vec::new();
        self.runs(node, &mut runs, &mut boxes);
        let heading = name.strip_prefix("heading ").and_then(|n| n.parse::<usize>().ok());
        let mut text = String::new();
        let mut i = 0;
        while i < runs.len() {
            // Runs that look alike are one word to the reader, however Word stored them.
            let (bold, italic) = (runs[i].1, runs[i].2);
            let end = (i..runs.len()).find(|j| (runs[*j].1, runs[*j].2) != (bold, italic));
            let end = end.unwrap_or(runs.len());
            let part: String = runs[i..end].iter().map(|r| r.0.as_str()).collect();
            i = end;
            let mark = match (bold && heading.is_none(), italic && heading.is_none()) {
                (true, true) => "***",
                (true, false) => "**",
                (false, true) => "*",
                _ => "",
            };
            let inner = part.trim();
            if mark.is_empty() || inner.is_empty() {
                text += &part;
            } else {
                let start = part.len() - part.trim_start().len();
                let (before, after) = (&part[..start], &part[start + inner.len()..]);
                text += &format!("{before}{mark}{inner}{mark}{after}");
            }
        }
        for text_box in boxes {
            text += &format!("\n\n{text_box}");
        }
        if let Some(level) = heading {
            return (format!("{} {}", "#".repeat(level.clamp(1, 6)), text.trim()), false);
        }
        let list = numbering(properties).or(styled).filter(|(id, _)| id != "0");
        let Some((id, level)) = list.filter(|_| !text.trim().is_empty()) else {
            return (text.trim_end().to_owned(), false);
        };
        let key = (id.clone(), level);
        let mark = if self.ordered.get(&key).copied().unwrap_or(false) {
            // A new item starts the levels below it again.
            self.counters.retain(|(other, l), _| *other != id || *l <= level);
            let n = self.counters.entry(key).or_default();
            *n += 1;
            format!("{n}.")
        } else {
            "*".into()
        };
        (format!("{}{mark} {}", "   ".repeat(level), text.trim()), true)
    }

    fn runs(
        &mut self,
        parent: Node<'_, '_>,
        out: &mut Vec<(String, bool, bool)>,
        boxes: &mut Vec<String>,
    ) {
        let on = |run: Node<'_, '_>, name: &str| {
            let set = run.child("rPr").and_then(|p| p.child(name));
            set.is_some_and(|n| !matches!(n.attr("val"), Some("0" | "false" | "none")))
        };
        for node in parent.children().filter(Node::is_element) {
            match node.tag_name().name() {
                "r" => {
                    let mut text = String::new();
                    for part in node.children().filter(Node::is_element) {
                        match part.tag_name().name() {
                            "t" => text += part.text().unwrap_or(""),
                            "tab" => text.push('\t'),
                            "br" | "cr" => text.push('\n'),
                            "noBreakHyphen" => text.push('-'),
                            "sym" => {
                                let code = part
                                    .attr("char")
                                    .and_then(|c| char::from_u32(u32::from_str_radix(c, 16).ok()?));
                                text.extend(code);
                            }
                            kind @ ("footnoteReference" | "endnoteReference") => {
                                let kind = kind.trim_end_matches("Reference").to_owned();
                                self.notes.push((kind, part.attr("id").unwrap_or("").to_owned()));
                                text += &format!("[{}]", self.notes.len());
                            }
                            "drawing" | "pict" | "object" | "AlternateContent" => {
                                self.drawing(part, &mut text, boxes);
                            }
                            _ => {}
                        }
                    }
                    out.push((text, on(node, "b"), on(node, "i")));
                }
                "hyperlink" => {
                    let mut inner = Vec::new();
                    self.runs(node, &mut inner, boxes);
                    let text: String = inner.iter().map(|r| r.0.as_str()).collect();
                    let target = node.attr("id").and_then(|id| self.links.get(id));
                    let text = match target {
                        Some((url, _)) if !text.trim().is_empty() => format!("[{text}]({url})"),
                        _ => text,
                    };
                    out.push((text, false, false));
                }
                "oMath" | "oMathPara" => {
                    let parts = node.descendants().filter(|n| n.has_tag_name_local("t"));
                    let text: String = parts.filter_map(|n| n.text()).collect();
                    out.push((format!("${text}$"), false, false));
                }
                "del" | "moveFrom" | "pPr" | "rPr" => {}
                _ => self.runs(node, out, boxes),
            }
        }
    }

    /// A picture's description, and the text of text boxes.
    fn drawing(&mut self, node: Node<'_, '_>, text: &mut String, boxes: &mut Vec<String>) {
        // A drawing is stored twice, the second time for older versions of Word.
        let node = match node.has_tag_name_local("AlternateContent") {
            true => node.child("Choice").or_else(|| node.child("Fallback")).unwrap_or(node),
            false => node,
        };
        let about = node.descendants().find(|n| n.has_tag_name_local("docPr"));
        if let Some(about) = about.and_then(|n| n.attr("descr")).filter(|d| !d.trim().is_empty()) {
            *text += &format!("![{}]", about.trim());
        }
        for content in descend(node, "txbxContent") {
            let in_list = std::mem::take(&mut self.in_list);
            boxes.extend(self.blocks(content));
            self.in_list = in_list;
        }
    }
}

/// The nearest elements with a name below a node. Does not look inside the ones it finds.
fn descend<'a, 'i>(node: Node<'a, 'i>, name: &str) -> Vec<Node<'a, 'i>> {
    let mut out = Vec::new();
    for child in node.children().filter(Node::is_element) {
        if child.has_tag_name_local(name) {
            out.push(child);
        } else if !matches!(child.tag_name().name(), "del" | "Fallback") {
            out.extend(descend(child, name));
        }
    }
    out
}

// ---------------------------------------------------------------- PowerPoint

fn pptx(raw: &[u8]) -> Result<String> {
    let mut package = Package::open(raw)?;
    let root = package.links("");
    let main = root.values().find(|(_, kind)| kind == "officeDocument").map(|(t, _)| t.clone());
    let main = main.unwrap_or_else(|| "ppt/presentation.xml".into());
    let (text, links) = (package.text(&main)?, package.links(&main));
    let doc = parse(&text)?;
    let slides = doc.descendants().filter(|n| n.has_tag_name_local("sldId"));
    // A slide also has a plain `id`; the one that names its file has a namespace.
    let id = |n: Node<'_, '_>| {
        let named = n.attributes().find(|a| a.name() == "id" && a.namespace().is_some());
        named.map(|a| a.value().to_owned())
    };
    let slides: Vec<String> =
        slides.filter_map(id).filter_map(|id| Some(links.get(&id)?.0.clone())).collect();
    let mut out = Vec::new();
    for (i, path) in slides.iter().enumerate() {
        let (text, links) = (package.text(path)?, package.links(path));
        let doc = parse(&text)?;
        let mut blocks = vec![format!("<!-- Slide number: {} -->", i + 1)];
        if let Some(tree) = doc.root_element().at(&["cSld", "spTree"]) {
            shapes(tree, &links, &mut package, &mut blocks);
        }
        let notes = links.values().find(|(_, kind)| kind == "notesSlide");
        if let Some((path, _)) = notes
            && let Ok(text) = package.text(path)
        {
            let doc = parse(&text)?;
            let shapes = doc.descendants().filter(|n| n.has_tag_name_local("sp"));
            let body = shapes.filter(|s| placeholder(*s) == Some("body")).filter_map(paragraphs);
            let text = body.collect::<Vec<_>>().join("\n");
            if !text.trim().is_empty() {
                blocks.push(format!("\n### Notes:\n{}", text.trim()));
            }
        }
        out.push(blocks.join("\n"));
    }
    Ok(out.join("\n\n"))
}

fn placeholder<'a>(shape: Node<'a, '_>) -> Option<&'a str> {
    let kind = shape.at(&["nvSpPr", "nvPr", "ph"])?;
    Some(kind.attr("type").unwrap_or("obj"))
}

fn paragraphs(shape: Node<'_, '_>) -> Option<String> {
    let line = |p: Node<'_, '_>| -> String {
        let text = |n: Node<'_, '_>| match n.tag_name().name() {
            "t" => n.text().map(str::to_owned),
            "br" => Some("\n".to_owned()),
            _ => None,
        };
        p.descendants().filter_map(text).collect()
    };
    let body = shape.child("txBody")?;
    let lines = body.children().filter(|n| n.has_tag_name_local("p")).map(line);
    Some(lines.collect::<Vec<_>>().join("\n")).filter(|t| !t.trim().is_empty())
}

fn shapes(
    tree: Node<'_, '_>,
    links: &HashMap<String, (String, String)>,
    package: &mut Package<'_>,
    out: &mut Vec<String>,
) {
    const KINDS: [&str; 4] = ["sp", "pic", "graphicFrame", "grpSp"];
    let place = |n: &Node<'_, '_>| {
        let direct = n.child("xfrm");
        let own = direct.or_else(|| n.at(&["spPr", "xfrm"])).or_else(|| n.at(&["grpSpPr", "xfrm"]));
        let offset = own.and_then(|x| x.child("off"));
        let number = |k: &str| offset.and_then(|o| o.attr(k)?.parse::<i64>().ok());
        // Shapes without a place of their own take it from the layout, where titles come first.
        (number("y").unwrap_or(i64::MIN), number("x").unwrap_or(i64::MIN))
    };
    let mut found: Vec<Node<'_, '_>> =
        tree.children().filter(|n| KINDS.contains(&n.tag_name().name())).collect();
    found.sort_by_key(place);
    for shape in found {
        match shape.tag_name().name() {
            "sp" => {
                let Some(text) = paragraphs(shape) else { continue };
                match placeholder(shape) {
                    Some("title" | "ctrTitle") => out.push(format!("# {}", text.trim_start())),
                    // Numbers and dates that repeat on every slide say nothing.
                    Some("sldNum" | "dt" | "ftr") => {}
                    _ => out.push(text),
                }
            }
            "pic" => {
                let about = shape.at(&["nvPicPr", "cNvPr"]);
                let text = about.and_then(|n| n.attr("descr").filter(|d| !d.trim().is_empty()));
                out.extend(text.map(|t| format!("![{}]", t.trim())));
            }
            "grpSp" => shapes(shape, links, package, out),
            _ => {
                for t in descend(shape, "tbl") {
                    let cell = |c: Node<'_, '_>| paragraphs(c).unwrap_or_default();
                    let rows: Vec<Vec<String>> = descend(t, "tr")
                        .into_iter()
                        .map(|r| descend(r, "tc").into_iter().map(cell).collect())
                        .collect();
                    out.push(table(&rows));
                }
                for c in descend(shape, "chart") {
                    let path = c.attr("id").and_then(|id| links.get(id)).map(|(p, _)| p.clone());
                    if let Some(text) = path.and_then(|p| package.text(&p).ok())
                        && let Ok(doc) = parse(&text)
                    {
                        out.push(chart(doc.root_element()));
                    }
                }
            }
        }
    }
}

/// A chart as a table of the numbers it shows.
fn chart(root: Node<'_, '_>) -> String {
    let points = |series: Node<'_, '_>, names: &[&str]| -> Vec<String> {
        let list = names.iter().find_map(|n| series.child(n));
        let points = list.map(|n| n.descendants().filter(|n| n.has_tag_name_local("pt")).collect());
        let points: Vec<Node<'_, '_>> = points.unwrap_or_default();
        points.iter().map(|p| p.child("v").and_then(|v| v.text()).unwrap_or("").into()).collect()
    };
    let series: Vec<Node<'_, '_>> =
        root.descendants().filter(|n| n.has_tag_name_local("ser")).collect();
    let mut head = vec!["Category".to_owned()];
    let mut rows: Vec<Vec<String>> = Vec::new();
    for (i, s) in series.iter().enumerate() {
        head.push(points(*s, &["tx"]).pop().unwrap_or_else(|| format!("Series {}", i + 1)));
        let labels = points(*s, &["cat", "xVal"]);
        for (j, value) in points(*s, &["val", "yVal"]).into_iter().enumerate() {
            if rows.len() <= j {
                rows.push(vec![labels.get(j).cloned().unwrap_or_default()]);
            }
            rows[j].resize(i + 1, String::new());
            rows[j].push(value);
        }
    }
    rows.insert(0, head);
    let title = root.at(&["chart", "title"]).map(|t| {
        let parts = t.descendants().filter(|n| n.has_tag_name_local("t"));
        parts.filter_map(|n| n.text()).collect::<String>()
    });
    let title = title.filter(|t| !t.trim().is_empty()).map(|t| format!(": {}", t.trim()));
    format!("\n### Chart{}\n\n{}", title.unwrap_or_default(), table(&rows))
}

// ---------------------------------------------------------------- Excel

fn xlsx(raw: &[u8]) -> Result<String> {
    // Opening it as a package first gives a clear message for a file with a password.
    Package::open(raw)?;
    let mut book: calamine::Xlsx<_> = calamine::open_workbook_from_rs(Cursor::new(raw))?;
    let mut out = Vec::new();
    for name in book.sheet_names() {
        let rows = match book.worksheet_cells_reader(&name) {
            Ok(cells) => sheet(cells).with_context(|| format!("the sheet {name}"))?,
            Err(_) => continue,
        };
        if !rows.is_empty() {
            out.push(format!("## {name}\n{}", table(&rows)));
        }
    }
    Ok(out.join("\n\n"))
}

/// The rows of a sheet that hold something. They are as wide as all of its used columns. Only
/// cells that exist take memory until it is known how large the table gets, because two cells
/// far apart are enough to claim billions between them.
fn sheet<R: Read + std::io::Seek>(
    mut cells: calamine::XlsxCellReader<'_, R>,
) -> Result<Vec<Vec<String>>> {
    let show = |d: &Data| match d {
        Data::Empty | Data::Error(_) => String::new(),
        Data::DateTime(at) if at.is_datetime() => match at.as_datetime() {
            Some(t) if t.time() == chrono::NaiveTime::MIN => t.date().to_string(),
            Some(t) => t.to_string(),
            None => at.to_string(),
        },
        other => other.to_string(),
    };
    let mut rows: BTreeMap<u32, Vec<(u32, String)>> = BTreeMap::new();
    let (mut first, mut last) = (u32::MAX, 0);
    loop {
        let cell = match cells.next_cell() {
            Ok(Some(cell)) => cell,
            Ok(None) => break,
            // A damaged sheet does not keep the others from being read.
            Err(_) => return Ok(vec![]),
        };
        let (row, column) = cell.get_position();
        let value = Data::from(cell.get_value().clone());
        if value == Data::Empty {
            continue;
        }
        (first, last) = (first.min(column), last.max(column));
        let text = show(&value);
        if !text.is_empty() {
            rows.entry(row).or_default().push((column, text));
        }
    }
    rows.retain(|_, cells| cells.iter().any(|(_, text)| !text.trim().is_empty()));
    if rows.is_empty() {
        return Ok(vec![]);
    }
    let width = (last - first) as usize + 1;
    ensure!(rows.len().saturating_mul(width) <= MAX_CELLS, "it has too many cells");
    let fill = |cells: Vec<(u32, String)>| {
        let mut row = vec![String::new(); width];
        for (column, text) in cells {
            row[(column - first) as usize] = text;
        }
        row
    };
    Ok(rows.into_values().map(fill).collect())
}

// ---------------------------------------------------------------- EPUB

fn epub(raw: &[u8]) -> Result<String> {
    static ESCAPE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\([!-/:-@\[-`{}~])").unwrap());
    let mut package = Package::open(raw)?;
    let container = package.text("META-INF/container.xml")?;
    let doc = parse(&container)?;
    let root = doc.descendants().find_map(|n| n.attr("full-path")).context("it names no book")?;
    let (folder, text) = (root.rsplit_once('/').map_or("", |(f, _)| f), package.text(root)?);
    let doc = parse(&text)?;
    let all = |name: &str| -> Vec<&str> {
        let found = doc.descendants().filter(|n| n.has_tag_name_local(name));
        found.filter_map(|n| n.text()).map(str::trim).filter(|t| !t.is_empty()).collect()
    };
    let facts = [
        ("Title", "title"),
        ("Authors", "creator"),
        ("Language", "language"),
        ("Publisher", "publisher"),
        ("Date", "date"),
        ("Description", "description"),
        ("Identifier", "identifier"),
    ];
    let facts = facts.iter().map(|(label, name)| (label, all(name))).filter(|(_, v)| !v.is_empty());
    let facts: Vec<String> =
        facts.map(|(label, v)| format!("**{label}:** {}", v.join(", "))).collect();
    let mut out = vec![facts.join("\n")];
    let items: HashMap<&str, &str> = doc
        .descendants()
        .filter(|n| n.has_tag_name_local("item"))
        .filter_map(|n| Some((n.attr("id")?, n.attr("href")?)))
        .collect();
    let converter = htmd::HtmlToMarkdown::builder()
        .skip_tags(vec!["script", "style", "head", "img", "svg"])
        .options(htmd::options::Options {
            bullet_list_marker: htmd::options::BulletListMarker::Asterisk,
            ul_bullet_spacing: 1,
            ol_number_spacing: 1,
            pad_table_cells: false,
            nesting_depth_limit: htmd::options::NestingDepthLimit::Error(MAX_DEPTH),
            ..Default::default()
        })
        .build();
    for page in doc.descendants().filter(|n| n.has_tag_name_local("itemref")) {
        let Some(href) = page.attr("idref").and_then(|id| items.get(id)) else { continue };
        let html = package.text(&join(folder, &unescape(href)))?;
        ensure!(open_tags(&html) <= MAX_OPEN, "a page has too many open tags");
        // Marks that keep Markdown from reading a character as its own would only hinder search.
        out.push(ESCAPE.replace_all(converter.convert(&html)?.trim(), "$1").into_owned());
    }
    out.retain(|p| !p.is_empty());
    Ok(out.join("\n\n"))
}

/// Undoes `%20` and the like in a link.
fn unescape(link: &str) -> String {
    let link = link.split('#').next().unwrap_or("");
    let (raw, mut out, mut i) = (link.as_bytes(), Vec::new(), 0);
    while i < raw.len() {
        let code = link.get(i + 1..i + 3).filter(|_| raw[i] == b'%');
        match code.and_then(|c| u8::from_str_radix(c, 16).ok()) {
            Some(byte) => {
                out.push(byte);
                i += 3;
            }
            None => {
                out.push(raw[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ---------------------------------------------------------------- RTF

/// Reads the text of a rich text file: groups in braces, and commands that start with `\`.
fn rtf(source: &str) -> String {
    static TOKEN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?is)\\([a-z]{1,32})(-?\d{1,10})?[ ]?|\\'([0-9a-f]{2})|\\([^a-z])|([{}])|[\r\n]+|(.)",
        )
        .unwrap()
    });
    static LINK: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"HYPERLINK\s+"?([^"\s]+)"#).unwrap());
    const HIDDEN: &[&str] = &[
        "fonttbl",
        "colortbl",
        "stylesheet",
        "info",
        "pict",
        "object",
        "header",
        "headerl",
        "headerr",
        "headerf",
        "footer",
        "footerl",
        "footerr",
        "footerf",
        "listtable",
        "listoverridetable",
        "generator",
        "themedata",
        "colorschememapping",
        "datastore",
        "latentstyles",
        "rsidtbl",
        "xmlnstbl",
        "fldinst",
        "bkmkstart",
        "bkmkend",
        "filetbl",
        "revtbl",
        "deleted",
        "nonshppict",
        "wgrffmtfilter",
        "pgdsctbl",
    ];
    #[derive(Clone, Copy)]
    struct Group {
        hidden: bool,
        /// How many characters after a `\u` stand in for it in old programs.
        skip: usize,
        /// Inside the part of a field that says what it does.
        field: bool,
    }
    let mut state = Group { hidden: false, skip: 1, field: false };
    let (mut stack, mut out): (Vec<Group>, String) = (Vec::new(), String::new());
    let (mut codepage, mut pending, mut bytes) = (encoding_rs::WINDOWS_1252, 0, Vec::new());
    let (mut instruction, mut link, mut high) = (String::new(), None::<(usize, String)>, None);
    let flush =
        |bytes: &mut Vec<u8>, codepage: &'static encoding_rs::Encoding, out: &mut String| {
            if !bytes.is_empty() {
                out.push_str(&codepage.decode_without_bom_handling(bytes).0);
                bytes.clear();
            }
        };
    for c in TOKEN.captures_iter(source) {
        if let Some(code) = c.get(3) {
            if pending > 0 {
                pending -= 1;
            } else if !state.hidden {
                // Characters of some code pages take two bytes, so bytes are read together.
                bytes.push(u8::from_str_radix(code.as_str(), 16).unwrap_or(b'?'));
            }
            continue;
        }
        flush(&mut bytes, codepage, &mut out);
        if let Some(brace) = c.get(5) {
            pending = 0;
            if brace.as_str() == "{" {
                stack.push(state);
                continue;
            }
            if state.field && !stack.last().is_some_and(|s| s.field) {
                let target = LINK.captures(&instruction).map(|m| m[1].to_owned());
                link = target.map(|t| (stack.len(), t)).or(link);
                instruction.clear();
            }
            state = stack.pop().unwrap_or(state);
            // The link's text is the group after its address, inside the same field.
            if let Some((depth, target)) = link.take_if(|(depth, _)| stack.len() + 1 < *depth) {
                debug_assert!(depth > 0);
                out += &format!("({target})");
            }
            continue;
        }
        if let Some(symbol) = c.get(4) {
            pending = 0;
            match symbol.as_str() {
                "*" => state.hidden = true,
                "~" if !state.hidden => out.push('\u{a0}'),
                "_" if !state.hidden => out.push('-'),
                "\n" | "\r" if !state.hidden => out.push('\n'),
                text @ ("{" | "}" | "\\") if !state.hidden => out.push_str(text),
                _ => {}
            }
            continue;
        }
        if let Some(text) = c.get(6) {
            if state.field {
                instruction += text.as_str();
            }
            if pending > 0 {
                pending -= 1;
            } else if !state.hidden {
                out += text.as_str();
            }
            continue;
        }
        let Some(word) = c.get(1) else { continue };
        let number = c.get(2).and_then(|n| n.as_str().parse::<i64>().ok());
        pending = 0;
        match word.as_str() {
            "fldinst" => state = Group { hidden: true, field: true, ..state },
            word if HIDDEN.contains(&word) => state.hidden = true,
            "ansicpg" => codepage = page(number.unwrap_or(1252)),
            "uc" => state.skip = number.unwrap_or(1).max(0) as usize,
            _ if state.hidden => {}
            "par" | "sect" | "page" | "line" | "row" | "softline" => out.push('\n'),
            "tab" => out.push('\t'),
            "cell" | "nestcell" => out.push('|'),
            "emdash" => out.push('—'),
            "endash" => out.push('–'),
            "bullet" => out.push('•'),
            "lquote" => out.push('‘'),
            "rquote" => out.push('’'),
            "ldblquote" => out.push('“'),
            "rdblquote" => out.push('”'),
            "emspace" | "enspace" | "qmspace" => out.push(' '),
            "u" => {
                // Numbers are signed 16-bit units, and rare characters take two of them.
                let unit = number.unwrap_or(0).rem_euclid(0x10000) as u16;
                let pair = high.take().map_or(vec![unit], |h| vec![h, unit]);
                if (0xD800..0xDC00).contains(&unit) && pair.len() == 1 {
                    high = Some(unit);
                } else {
                    out += &String::from_utf16_lossy(&pair);
                }
                pending = state.skip;
            }
            _ => {}
        }
    }
    flush(&mut bytes, codepage, &mut out);
    out
}

fn page(number: i64) -> &'static encoding_rs::Encoding {
    let label = match number {
        932 => "shift_jis".into(),
        936 => "gbk".into(),
        949 => "euc-kr".into(),
        950 => "big5".into(),
        10000 => "macintosh".into(),
        65001 => "utf-8".into(),
        874 | 1250..=1258 => format!("windows-{number}"),
        _ => "windows-1252".to_owned(),
    };
    encoding_rs::Encoding::for_label(label.as_bytes()).unwrap_or(encoding_rs::WINDOWS_1252)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_wait_until_they_can_be_read() {
        let scan = Path::new("tests/scans/lease.pdf");
        let found = extract(scan, &|| bail!("no network")).unwrap();
        assert_eq!((found.text.as_str(), found.scanned), ("", 0));
        assert!(format!("{:#}", found.unread.unwrap()).ends_with("no network"));
        let off = extract(scan, &|| Ok(None)).unwrap();
        assert!(off.text.is_empty() && off.unread.is_none());
        assert!(garbled("\u{fffd}\u{e001}a \u{fffd}\u{f8ff}") && !garbled("Søren (ø)\n2026"));
        assert!(!garbled(""));
    }

    fn zipped(parts: &[(&str, &str)]) -> Vec<u8> {
        use std::io::Write;
        let mut archive = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, text) in parts {
            archive.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
            archive.write_all(text.as_bytes()).unwrap();
        }
        archive.finish().unwrap().into_inner()
    }

    fn word(body: &str) -> Vec<u8> {
        let xml = format!(r#"<w:document xmlns:w="w"><w:body>{body}</w:body></w:document>"#);
        zipped(&[("word/document.xml", &xml)])
    }

    #[test]
    fn deep_nesting_is_refused_and_does_not_end_the_program() {
        let nest = |tag: &str, n: usize, inner: &str| {
            format!("{}{inner}{}", format!("<{tag}>").repeat(n), format!("</{tag}>").repeat(n))
        };
        let text = "<w:p><w:r><w:t>hello</w:t></w:r></w:p>";
        assert_eq!(docx(&word(&nest("w:sdt", 100, text))).unwrap(), "hello");
        let error = docx(&word(&nest("w:sdt", 50_000, text))).unwrap_err();
        assert!(error.to_string().contains("nested too deeply"), "{error}");

        let slide = nest("p:grpSp", 50_000, "");
        let slide =
            format!(r#"<p:sld xmlns:p="p"><p:cSld><p:spTree>{slide}</p:spTree></p:cSld></p:sld>"#);
        let parts = [
            ("ppt/presentation.xml", r#"<p xmlns:r="r"><sldId id="1" r:id="a"/></p>"#),
            (
                "ppt/_rels/presentation.xml.rels",
                r#"<R><Relationship Id="a" Type="x/slide" Target="s.xml"/></R>"#,
            ),
            ("ppt/s.xml", &slide),
        ];
        assert!(pptx(&zipped(&parts)).unwrap_err().to_string().contains("nested too deeply"));

        let book = |page: &str| {
            epub(&zipped(&[
                ("META-INF/container.xml", r#"<c><rootfile full-path="b.opf"/></c>"#),
                ("b.opf", r#"<p><item id="a" href="a.html"/><itemref idref="a"/></p>"#),
                ("a.html", page),
            ]))
        };
        assert_eq!(book(&nest("div", 100, "hello")).unwrap(), "hello");
        assert!(book(&nest("div", 5_000, "hello")).is_err());
        assert!(book(&"<div>".repeat(200_000)).is_err());
        assert_eq!(open_tags("<p>a<br><img src='x'><i/><b>c</b></p><p>"), 2);
    }

    #[test]
    fn numbers_in_a_document_do_not_claim_memory() {
        let item = |level: &str| {
            let list =
                format!(r#"<w:numPr><w:ilvl w:val="{level}"/><w:numId w:val="1"/></w:numPr>"#);
            let item = format!("<w:p><w:pPr>{list}</w:pPr><w:r><w:t>x</w:t></w:r></w:p>");
            docx(&word(&item)).unwrap()
        };
        assert_eq!(item("1"), "   * x");
        assert_eq!(item("1000000000000"), format!("{}* x", "   ".repeat(8)));

        let book = |rows: &str| {
            let sheet =
                format!(r#"<worksheet xmlns="{MAIN}"><sheetData>{rows}</sheetData></worksheet>"#);
            const MAIN: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
            const RELATED: &str =
                "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
            const PACKAGE: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
            let link = |kind: &str, to: &str| {
                format!(
                    r#"<Relationships xmlns="{PACKAGE}"><Relationship Id="a" Type="{RELATED}/{kind}" Target="{to}"/></Relationships>"#
                )
            };
            let main = format!(
                r#"<workbook xmlns="{MAIN}" xmlns:r="{RELATED}"><sheets><sheet name="S" sheetId="1" r:id="a"/></sheets></workbook>"#
            );
            xlsx(&zipped(&[
                ("_rels/.rels", &link("officeDocument", "xl/workbook.xml")),
                ("xl/workbook.xml", &main),
                ("xl/_rels/workbook.xml.rels", &link("worksheet", "s.xml")),
                ("xl/s.xml", &sheet),
            ]))
        };
        let row = |n: usize, cells: &[&str]| {
            let cells = cells.iter().map(|c| format!(r#"<c r="{c}{n}"><v>{n}</v></c>"#));
            format!(r#"<row r="{n}">{}</row>"#, cells.collect::<String>())
        };
        let small = book(&(row(2, &["B", "D"]) + &row(5, &["C"]))).unwrap();
        assert_eq!(small, "## S\n| 2 |  | 2 |\n| --- | --- | --- |\n|  | 5 |  |");
        // Two cells in the far corners are a small table.
        assert!(book(&(row(1, &["A"]) + &row(1_048_576, &["XFD"]))).is_ok());
        let wide = row(1, &["A", "XFD"]) + &(2..2000).map(|n| row(n, &["A"])).collect::<String>();
        assert!(format!("{:#}", book(&wide).unwrap_err()).contains("too many cells"));
    }

    #[test]
    #[ignore = "prints the text of the files named in RUSTYPALACE_DOCS"]
    fn show() {
        for file in std::env::var("RUSTYPALACE_DOCS").unwrap().split_whitespace() {
            match extract(Path::new(file), &|| Ok(None)) {
                Ok(found) => println!("===== {file}\n{}", found.text),
                Err(e) => println!("===== {file}\nERROR {e:#}"),
            }
        }
    }
}
