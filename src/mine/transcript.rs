//! Turns chat exports into one text form, in which each user turn starts with `>`.
//!
//! Reads Claude Code, Codex CLI, Gemini CLI, Pi, Aider, Continue.dev, Claude.ai, ChatGPT,
//! Google AI Studio and Slack. Anything else passes through as plain text.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, LazyLock};

use anyhow::{Result, bail};
use regex::Regex;
use serde_json::Value;

use super::spell::Speller;
use crate::text::parse_instant;

#[derive(Clone, Copy, PartialEq)]
pub enum Role {
    User,
    Assistant,
}
use Role::{Assistant, User};

struct Turn {
    role: Role,
    text: String,
    sent: Option<String>,
}

impl Turn {
    fn new(role: Role, text: impl Into<String>, sent: Option<&str>) -> Self {
        Self { role, text: text.into(), sent: sent.map(str::to_owned) }
    }
}

/// What reading one file did to its text, and when its exchanges were written.
#[derive(Default)]
pub struct Reading {
    pub applied: BTreeSet<&'static str>,
    /// Where each exchange starts, counted in characters that are not white space, and the
    /// latest time inside it. Empty when the format has no times.
    pub times: Vec<(usize, Option<String>)>,
    /// Whether this program wrote the `>` in front of user turns, and so no other line has one.
    pub marked: bool,
    /// Rewrites user turns. Off by default, because the palace keeps text as written.
    pub correct: Option<Arc<Speller>>,
}

impl Reading {
    fn note(&mut self, name: &'static str) {
        self.applied.insert(name);
    }

    /// Runs a parser, and forgets its notes when it finds nothing.
    fn attempt<T>(&mut self, parse: impl FnOnce(&mut Self) -> Option<T>) -> Option<T> {
        let before = std::mem::take(&mut self.applied);
        let found = parse(self);
        let tried = std::mem::replace(&mut self.applied, before);
        if found.is_some() {
            self.applied.extend(tried);
        }
        found
    }
}

/// Reads the conversations in a file. A bundle export gives one text for each.
pub fn conversations(path: &Path, content: &str, r: &mut Reading) -> Result<Vec<String>> {
    if content.trim().is_empty() {
        return Ok(vec![]);
    }
    // Before the `>` check, because Aider logs its own output on such lines.
    if path.file_name().is_some_and(|n| n == ".aider.chat.history.md")
        && let Some(text) = aider(content, r)
    {
        return Ok(vec![text]);
    }
    if content.split('\n').filter(|l| l.trim().starts_with('>')).take(3).count() == 3 {
        return Ok(vec![content.to_owned()]);
    }
    let extension = path.extension().unwrap_or_default().to_ascii_lowercase();
    if (extension == "json" || extension == "jsonl" || content.trim_start().starts_with(['{', '[']))
        && let Some(found) = json(content, r)?
    {
        return Ok(found);
    }
    Ok(vec![content.to_owned()])
}

fn json(content: &str, r: &mut Reading) -> Result<Option<Vec<String>>> {
    let lines = content.lines().map(str::trim).filter(|l| l.starts_with('{'));
    let lines: Vec<Value> = lines.filter_map(|l| serde_json::from_str(l).ok()).collect();
    if let Some(t) =
        r.attempt(|r| claude_code(&lines, r)).or_else(|| r.attempt(|r| codex(&lines, r)))
    {
        return Ok(Some(vec![t]));
    }
    if lines.iter().any(|l| l["type"] == "session_meta") {
        // Filing the raw JSON would bury the conversation once a later version can read it.
        bail!("no complete conversation in this Codex session yet");
    }
    if let Some(t) = r.attempt(|r| gemini_cli(&lines, r)).or_else(|| r.attempt(|r| pi(&lines, r))) {
        return Ok(Some(vec![t]));
    }
    drop(lines);
    let Ok(data) = serde_json::from_str::<Value>(content) else { return Ok(None) };
    let one = |t: Option<String>| t.map(|t| vec![t]);
    Ok(one(r.attempt(|r| gemini_json(&data, r)))
        .or_else(|| r.attempt(|r| claude_ai(&data, r)))
        .or_else(|| r.attempt(|r| chatgpt_export(&data, r)))
        .or_else(|| one(r.attempt(|r| chatgpt(&data, r))))
        .or_else(|| one(r.attempt(|r| continue_dev(&data, r))))
        .or_else(|| one(r.attempt(|r| slack(&data, r)))))
}

// ---------------------------------------------------------------- noise

/// Removes what Claude Code adds to messages: system tags, hook output and interface text.
/// Every pattern starts at a line start and none crosses a blank line, so a tag that is never
/// closed cannot take real text with it.
fn strip_noise(text: &str, r: &mut Reading) -> String {
    const TAGS: &[&str] = &[
        "system-reminder",
        "command-message",
        "command-name",
        "task-notification",
        "user-prompt-submit-hook",
        "hook_output",
    ];
    static LINES: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"(?m)^(?:> )?(?:CURRENT TIME:|VERIFIED FACTS \(do not contradict\)|AGENT SPECIALIZATION:",
            r"|Checking verified facts\.\.\.|Injecting timestamp\.\.\.|Starting background pipeline\.\.\.",
            r"|Checking emotional weights\.\.\.|Auto-save reminder\.\.\.|Checking pipeline\.\.\.",
            r"|MemPalace auto-save checkpoint\.",
            r"|Ran \d+ (?:Stop|PreCompact|PreToolUse|PostToolUse|UserPromptSubmit|Notification",
            r"|SessionStart|SessionEnd) hooks?|…\s*\+\d+ lines).*\n?",
        ))
        .unwrap()
    });
    static EXPAND: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\s*\[\d+\s+tokens?\]\s*\(ctrl\+o to expand\)").unwrap());
    static BLANKS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n{4,}").unwrap());

    let mut out = text.to_owned();
    for tag in TAGS {
        if out.contains(tag) {
            out = strip_tag(&out, tag);
        }
    }
    let out = LINES.replace_all(&out, "");
    let out = EXPAND.replace_all(&out, "");
    if out == text {
        return out.into_owned();
    }
    r.note("strip_tool_chrome");
    let collapsed = BLANKS.replace_all(&out, "\n\n\n");
    if collapsed != out {
        r.note("whitespace_collapse_internal");
    }
    collapsed.trim().to_owned()
}

fn strip_tag(text: &str, tag: &str) -> String {
    static BLANK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n\s*\n").unwrap());
    let open = Regex::new(&format!(r"(?m)^(?:> )?<{tag}(?:\s[^>]*)?>")).expect("a fixed pattern");
    let close = format!("</{tag}>");
    let (mut out, mut from) = (String::new(), 0);
    let mut kept = 0;
    while let Some(m) = open.find_at(text, from) {
        from = m.end();
        let Some(end) = text[m.end()..].find(&close).map(|i| m.end() + i) else { break };
        if BLANK.is_match(&text[m.end()..end]) {
            continue;
        }
        out += &text[kept..m.start()];
        let rest = text[end + close.len()..].trim_start_matches([' ', '\t']);
        kept = text.len() - rest.strip_prefix('\n').unwrap_or(rest).len();
        from = kept;
    }
    out + &text[kept..]
}

// ---------------------------------------------------------------- message content

/// JSON as Python's `json.dumps` writes it, which is the form Python MemPalace files.
pub fn python_json(value: &Value, compact: bool) -> String {
    fn string(s: &str, out: &mut String) {
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                ' '..='~' => out.push(c),
                _ => {
                    c.encode_utf16(&mut [0; 2]).iter().for_each(|u| *out += &format!("\\u{u:04x}"))
                }
            }
        }
        out.push('"');
    }
    fn write(v: &Value, comma: &str, colon: &str, out: &mut String) {
        match v {
            Value::String(s) => string(s, out),
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    out.push_str(if i > 0 { comma } else { "" });
                    write(item, comma, colon, out);
                }
                out.push(']');
            }
            Value::Object(o) => {
                out.push('{');
                for (i, (key, item)) in o.iter().enumerate() {
                    out.push_str(if i > 0 { comma } else { "" });
                    string(key, out);
                    out.push_str(colon);
                    write(item, comma, colon, out);
                }
                out.push('}');
            }
            other => out.push_str(&other.to_string()),
        }
    }
    let mut out = String::new();
    let (comma, colon) = if compact { (",", ":") } else { (", ", ": ") };
    write(value, comma, colon, &mut out);
    out
}

/// The first `max` characters.
fn head(text: &str, max: usize) -> &str {
    text.char_indices().nth(max).map_or(text, |(i, _)| &text[..i])
}

fn text_of<'a>(value: &'a Value, key: &str) -> &'a str {
    value[key].as_str().unwrap_or("")
}

fn join(parts: Vec<String>) -> String {
    let parts: Vec<String> = parts.into_iter().filter(|p| !p.is_empty()).collect();
    parts.join("\n").trim().to_owned()
}

fn content(value: &Value, tools: &HashMap<String, String>, r: &mut Reading) -> String {
    let items = match value {
        Value::String(s) => return s.trim().to_owned(),
        Value::Object(_) => return text_of(value, "text").trim().to_owned(),
        Value::Array(items) => items,
        _ => return String::new(),
    };
    let mut parts = Vec::new();
    for item in items {
        if let Some(s) = item.as_str() {
            parts.push(s.to_owned());
            continue;
        }
        if !item.is_object() {
            continue;
        }
        match item["type"].as_str() {
            Some("text") => parts.push(text_of(item, "text").to_owned()),
            Some("tool_use") => parts.push(tool_use(item, r)),
            Some("tool_result") => {
                let tool =
                    tools.get(text_of(item, "tool_use_id")).map_or("Unknown", String::as_str);
                parts.push(tool_result(&item["content"], tool, r));
            }
            _ => r.note("conversations.content_block_drop"),
        }
    }
    join(parts)
}

fn plain(value: &Value, r: &mut Reading) -> String {
    content(value, &HashMap::new(), r)
}

/// One line for a tool call.
fn tool_use(block: &Value, r: &mut Reading) -> String {
    let name = block["name"].as_str().unwrap_or("Unknown");
    let input = &block["input"];
    let mut hides = |shown: &[&str]| {
        let empty = |v: &Value| match v {
            Value::Null => true,
            Value::String(s) => s.is_empty(),
            Value::Array(a) => a.is_empty(),
            Value::Object(o) => o.is_empty(),
            _ => false,
        };
        let mut rest = input.as_object().into_iter().flatten();
        if rest.any(|(k, v)| !shown.contains(&k.as_str()) && !empty(v)) {
            r.note("conversations.tool_input_summarize");
        }
    };
    let path = || input["file_path"].as_str().unwrap_or("?");
    match name {
        "Bash" => {
            hides(&["command"]);
            let command = text_of(input, "command");
            let short = head(command, 200);
            if short.len() < command.len() {
                r.note("conversations.tool_input_summarize");
                return format!("[Bash] {short}...");
            }
            format!("[Bash] {command}")
        }
        "Read" => {
            let number = |v: &Value| match v {
                Value::Number(n) => n.as_f64().map(|n| n as i64),
                Value::String(s) => s.trim().parse().ok(),
                _ => None,
            };
            let (offset, limit) = (&input["offset"], &input["limit"]);
            if offset.is_null() || limit.is_null() {
                hides(&["file_path"]);
                return format!("[Read {}]", path());
            }
            hides(&["file_path", "offset", "limit"]);
            let shown = |v: &Value| v.as_str().map_or_else(|| v.to_string(), str::to_owned);
            match (number(offset), number(limit)) {
                (Some(o), Some(l)) => format!("[Read {}:{}-{}]", path(), shown(offset), o + l),
                _ => format!("[Read {}:{}+{}]", path(), shown(offset), shown(limit)),
            }
        }
        "Grep" => {
            let target = if text_of(input, "path").is_empty() { "glob" } else { "path" };
            hides(&["pattern", target]);
            format!("[Grep] {} in {}", text_of(input, "pattern"), text_of(input, target))
        }
        "Glob" => {
            hides(&["pattern"]);
            format!("[Glob] {}", text_of(input, "pattern"))
        }
        "Edit" | "Write" => {
            hides(&["file_path"]);
            format!("[{name} {}]", path())
        }
        _ => {
            let all = if input.is_object() { python_json(input, true) } else { "{}".into() };
            let short = head(&all, 200);
            if short.len() < all.len() {
                r.note("conversations.tool_input_summarize");
                return format!("[{name}] {short}...");
            }
            format!("[{name}] {all}")
        }
    }
}

/// A tool's output, shortened by a rule for each tool. File contents are left out, because the
/// files themselves are mined.
fn tool_result(value: &Value, tool: &str, r: &mut Reading) -> String {
    const LINES: usize = 20;
    let text = match value {
        Value::Array(items) => {
            let mut parts = Vec::new();
            for item in items {
                match item {
                    Value::String(s) => parts.push(s.as_str()),
                    Value::Object(_) if item["type"] == "text" => parts.push(text_of(item, "text")),
                    _ => r.note("conversations.content_block_drop"),
                }
            }
            parts.join("\n")
        }
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    };
    let text = text.trim();
    if text.is_empty() {
        return String::new();
    }
    if matches!(tool, "Read" | "Edit" | "Write") {
        r.note("tool_result_omitted");
        return String::new();
    }
    let lines: Vec<&str> = text.split('\n').collect();
    let mark = |lines: &[&str]| format!("→ {}", lines.join("\n→ "));
    let mut cut = || {
        r.note("tool_result_truncate");
        r.note("synthesized_marker");
    };
    match tool {
        "Bash" if lines.len() > 2 * LINES => {
            cut();
            let (first, last) = (&lines[..LINES], &lines[lines.len() - LINES..]);
            let omitted = lines.len() - 2 * LINES;
            format!("{}\n→ ... [{omitted} lines omitted] ...\n{}", mark(first), mark(last))
        }
        "Grep" | "Glob" if lines.len() > LINES => {
            cut();
            format!("{}\n→ ... [{} more matches]", mark(&lines[..LINES]), lines.len() - LINES)
        }
        "Bash" | "Grep" | "Glob" => mark(&lines),
        _ => {
            let short = head(text, 2048);
            if short.len() == text.len() {
                return format!("→ {text}");
            }
            cut();
            format!("→ {short}... [truncated, {} chars]", text.chars().count())
        }
    }
}

// ---------------------------------------------------------------- formats

fn later(a: Option<String>, b: Option<&str>) -> Option<String> {
    let when = |v: &str| parse_instant(v, "timestamp").ok();
    let a = a.filter(|a| when(a).is_some());
    match b.filter(|b| when(b).is_some()) {
        Some(b) if a.as_deref().is_none_or(|a| when(a) < when(b)) => Some(b.to_owned()),
        _ => a,
    }
}

/// How many characters are not white space. A transcript and its chunks share this position,
/// because chunking only ever changes white space.
pub fn ink(text: &str) -> usize {
    text.chars().filter(|c| !c.is_whitespace()).count()
}

/// Puts a backslash before each `>` that starts a line. Only the start of a user turn may look like
/// one: text that somebody quotes would otherwise be filed as the user's own words.
fn escape(text: &str) -> String {
    static QUOTE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?m)^(\s*)>").unwrap());
    QUOTE.replace_all(text, r"$1\>").into_owned()
}

fn render(turns: Vec<Turn>, r: &mut Reading) -> Option<String> {
    if turns.len() < 2 {
        return None;
    }
    let mut lines: Vec<String> = Vec::new();
    let mut times: Vec<(usize, Option<String>)> = Vec::new();
    let (mut position, mut answered) = (0, true);
    for turn in turns {
        // Only the first reply follows its question directly.
        if !lines.is_empty() && (turn.role == User || answered) {
            lines.push(String::new());
        }
        answered = turn.role == Assistant;
        let mut text = turn.text;
        if turn.role == User
            && let Some(speller) = r.correct.clone()
        {
            let corrected = speller.correct(&text);
            if corrected != text {
                r.note("spellcheck_user");
                text = corrected;
            }
        }
        text = escape(&text);
        if turn.role == User {
            text = format!("> {text}");
        }
        if turn.role == User || times.is_empty() {
            times.push((position, None));
        }
        let last = times.last_mut().expect("a time was just added");
        last.1 = later(last.1.take(), turn.sent.as_deref());
        position += ink(&text);
        lines.push(text);
    }
    lines.push(String::new());
    r.marked = true;
    if times.iter().any(|(_, t)| t.is_some()) {
        r.times = times;
    }
    Some(lines.join("\n"))
}

fn append(turns: &mut [Turn], text: &str, sent: Option<&str>) -> bool {
    match turns.last_mut() {
        Some(last) if last.role == Assistant => {
            last.text += &format!("\n{text}");
            last.sent = later(last.sent.take(), sent);
            true
        }
        _ => false,
    }
}

fn claude_code(lines: &[Value], r: &mut Reading) -> Option<String> {
    let mut turns: Vec<Turn> = Vec::new();
    let mut tools: HashMap<String, String> = HashMap::new();
    for entry in lines {
        let kind = text_of(entry, "type");
        if !matches!(kind, "human" | "user" | "assistant") || !entry["message"].is_object() {
            continue;
        }
        let body = &entry["message"]["content"];
        let sent = entry["timestamp"].as_str();
        let blocks = body.as_array();
        if kind == "assistant" {
            for block in blocks.into_iter().flatten().filter(|b| b["type"] == "tool_use") {
                let name = block["name"].as_str().unwrap_or("Unknown");
                tools.insert(text_of(block, "id").to_owned(), name.to_owned());
            }
        }
        let text = content(body, &tools, r);
        let text = if text.is_empty() { text } else { strip_noise(&text, r) };
        if text.is_empty() {
            continue;
        }
        if kind == "assistant" {
            if !append(&mut turns, &text, sent) {
                turns.push(Turn::new(Assistant, text, sent));
            }
        } else if blocks.is_some_and(|b| b.iter().all(|b| b["type"] == "tool_result")) {
            if !append(&mut turns, &text, sent) {
                r.note("tool_result_omitted");
            }
        } else {
            turns.push(Turn::new(User, text, sent));
        }
    }
    render(turns, r)
}

fn codex(lines: &[Value], r: &mut Reading) -> Option<String> {
    let (mut turns, mut responses) = (Vec::new(), Vec::new());
    let (mut session, mut subagent) = (false, false);
    for entry in lines {
        let (sent, payload) = (entry["timestamp"].as_str(), &entry["payload"]);
        match text_of(entry, "type") {
            "session_meta" => {
                session = true;
                subagent |= payload["source"].get("subagent").is_some();
            }
            "response_item" if payload.is_object() => match text_of(payload, "type") {
                "message" => responses
                    .extend(codex_message(payload).map(|(role, text)| Turn::new(role, text, sent))),
                kind if kind.ends_with("_output") => r.note("tool_result_omitted"),
                _ => r.note("conversations.content_block_drop"),
            },
            "event_msg" => {
                let text = text_of(payload, "message").trim();
                let role = match text_of(payload, "type") {
                    "user_message" => User,
                    "agent_message" => Assistant,
                    _ => continue,
                };
                if !text.is_empty() {
                    turns.push(Turn::new(role, text, sent));
                }
            }
            _ => {}
        }
    }
    // What a subagent is told was written by another agent, not by the user.
    if turns.is_empty() && !subagent {
        turns = responses;
    }
    if session { render(turns, r) } else { None }
}

/// A Codex response item, without the context Codex sends in the user's name.
pub fn codex_message(payload: &Value) -> Option<(Role, String)> {
    static IMAGE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^</?image\b[^>]*>$").unwrap());
    const CONTEXT: &[&str] = &[
        "<environment_context>",
        "<user_instructions>",
        "<user_shell_command>",
        "<turn_aborted>",
        "# AGENTS.md instructions for ",
    ];
    let (role, want) = match text_of(payload, "role") {
        "user" => (User, "input_text"),
        "assistant" => (Assistant, "output_text"),
        _ => return None,
    };
    let blocks = payload["content"].as_array()?;
    let kinds = payload["internal_chat_message_metadata_passthrough"]["content_item_kinds"]
        .as_array()
        .filter(|k| role == User && k.len() == blocks.len());
    let mut parts = Vec::new();
    for (i, block) in blocks.iter().enumerate() {
        let Some(text) = block["text"].as_str().filter(|_| block["type"] == want) else { continue };
        if kinds.is_some_and(|k| k[i] != "user.text" || IMAGE.is_match(text.trim())) {
            continue;
        }
        parts.push(text);
    }
    let text = parts.join("\n").trim().to_owned();
    let context = kinds.is_none() && role == User && CONTEXT.iter().any(|c| text.starts_with(c));
    (!text.is_empty() && !context).then_some((role, text))
}

fn gemini_cli(lines: &[Value], r: &mut Reading) -> Option<String> {
    let start = lines.iter().position(|l| l["type"] == "session_metadata")?;
    let mut turns = Vec::new();
    for entry in &lines[start..] {
        let role = match text_of(entry, "type") {
            "user" => User,
            "gemini" => Assistant,
            _ => continue,
        };
        let mut text = String::new();
        for block in entry["content"].as_array().into_iter().flatten().filter(|b| b.is_object()) {
            match block["text"].as_str() {
                Some(t) if !t.is_empty() => text += t,
                _ if block.as_object().is_some_and(|b| b.keys().any(|k| k != "text")) => {
                    r.note("conversations.content_block_drop");
                }
                _ => {}
            }
        }
        if !text.trim().is_empty() {
            turns.push(Turn::new(role, text, entry["timestamp"].as_str()));
        }
    }
    render(turns, r)
}

fn pi(lines: &[Value], r: &mut Reading) -> Option<String> {
    if !lines.iter().any(|l| l["type"] == "session" && l.get("version").is_some()) {
        return None;
    }
    let mut turns = Vec::new();
    for entry in lines.iter().filter(|l| l["type"] == "message") {
        let message = &entry["message"];
        let role = match text_of(message, "role") {
            "user" => User,
            "assistant" => Assistant,
            "toolResult" => {
                r.note("tool_result_omitted");
                continue;
            }
            _ => continue,
        };
        let text = plain(&message["content"], r);
        if !text.is_empty() {
            turns.push(Turn::new(role, text, entry["timestamp"].as_str()));
        }
    }
    render(turns, r)
}

fn gemini_json(data: &Value, r: &mut Reading) -> Option<String> {
    let list = data.get("contents").or_else(|| data.get("messages")).unwrap_or(data).as_array()?;
    // Only Gemini calls the assistant "model". Other exports are left to their own readers.
    let (mut turns, mut model) = (Vec::new(), false);
    for item in list.iter().filter(|i| i.is_object()) {
        let text = match item["parts"].as_array() {
            Some(parts) => {
                let mut text = String::new();
                for part in parts {
                    match part.as_str().or_else(|| part["text"].as_str()) {
                        Some(t) => text += t,
                        None => r.note("conversations.content_block_drop"),
                    }
                }
                text.trim().to_owned()
            }
            None => plain(&item["content"], r),
        };
        if text.is_empty() {
            continue;
        }
        let role = match text_of(item, "role") {
            "user" => User,
            "model" => {
                model = true;
                Assistant
            }
            "assistant" => Assistant,
            _ => {
                r.note("conversations.content_block_drop");
                continue;
            }
        };
        turns.push(Turn::new(role, text, None));
    }
    if model { render(turns, r) } else { None }
}

fn claude_ai(data: &Value, r: &mut Reading) -> Option<Vec<String>> {
    let data = data.get("messages").or_else(|| data.get("chat_messages")).unwrap_or(data);
    let list = data.as_array()?;
    let bundle = |c: &Value| c.get("chat_messages").is_some() || c.get("messages").is_some();
    if !list.first().is_some_and(bundle) {
        return claude_messages(list, r).map(|t| vec![t]);
    }
    let mut found = Vec::new();
    for conversation in list {
        let of = |k: &str| conversation[k].as_array().filter(|a| !a.is_empty());
        if let Some(messages) = of("chat_messages").or_else(|| of("messages")) {
            found.extend(r.attempt(|r| claude_messages(messages, r)));
        }
    }
    (!found.is_empty()).then_some(found)
}

fn claude_messages(items: &[Value], r: &mut Reading) -> Option<String> {
    let mut turns = Vec::new();
    for item in items.iter().filter(|i| i.is_object()) {
        let mut text = plain(&item["content"], r);
        if text.is_empty() {
            text = text_of(item, "text").trim().to_owned();
        }
        if text.is_empty() {
            continue;
        }
        let role = item["role"].as_str().filter(|r| !r.is_empty());
        let role = match role.unwrap_or_else(|| text_of(item, "sender")) {
            "user" | "human" => User,
            "assistant" | "ai" => Assistant,
            _ => {
                r.note("conversations.content_block_drop");
                continue;
            }
        };
        turns.push(Turn::new(role, text, None));
    }
    render(turns, r)
}

fn chatgpt_export(data: &Value, r: &mut Reading) -> Option<Vec<String>> {
    let conversations = data.as_array()?.iter();
    let found: Vec<String> = conversations.filter_map(|c| r.attempt(|r| chatgpt(c, r))).collect();
    (!found.is_empty()).then_some(found)
}

/// Follows the branch the conversation ended on, so drafts the user left are not filed.
fn chatgpt(data: &Value, r: &mut Reading) -> Option<String> {
    let mapping = data["mapping"].as_object()?;
    let walk = |start: Option<&str>, next: &dyn Fn(&Value) -> Option<String>| {
        let (mut path, mut seen) = (Vec::new(), HashSet::new());
        let mut id = start.map(str::to_owned);
        while let Some(current) = id.filter(|i| seen.insert(i.clone())) {
            let Some(node) = mapping.get(&current).filter(|n| n.is_object()) else { break };
            path.push(node);
            id = next(node);
        }
        path
    };
    let mut active =
        walk(data["current_node"].as_str(), &|n| n["parent"].as_str().map(str::to_owned));
    active.reverse();
    if let Some(text) = r.attempt(|r| chatgpt_messages(&active, r)) {
        return Some(text);
    }
    let roots = || mapping.iter().filter(|(_, n)| n.is_object() && n["parent"].is_null());
    let root = roots().find(|(_, n)| n["message"].is_null()).or_else(|| roots().next());
    let first =
        walk(root.map(|(id, _)| id.as_str()), &|n| n["children"][0].as_str().map(str::to_owned));
    r.attempt(|r| chatgpt_messages(&first, r))
}

fn chatgpt_messages(path: &[&Value], r: &mut Reading) -> Option<String> {
    let mut turns = Vec::new();
    for message in path.iter().map(|n| &n["message"]).filter(|m| m.is_object()) {
        let parts: Vec<&Value> =
            message["content"]["parts"].as_array().into_iter().flatten().collect();
        let texts: Vec<&str> =
            parts.iter().filter_map(|p| p.as_str()).filter(|p| !p.is_empty()).collect();
        if parts.iter().any(|p| p.is_object() || p.is_array()) {
            r.note("conversations.content_block_drop");
        }
        let text = texts.join(" ").trim().to_owned();
        if text.is_empty() {
            continue;
        }
        let role = match text_of(&message["author"], "role") {
            "user" => User,
            "assistant" => Assistant,
            "tool" => {
                r.note("tool_result_omitted");
                continue;
            }
            _ => {
                r.note("conversations.content_block_drop");
                continue;
            }
        };
        if texts.len() > 1 {
            r.note("line_join_spaces");
        }
        turns.push(Turn::new(role, text, None));
    }
    render(turns, r)
}

fn continue_dev(data: &Value, r: &mut Reading) -> Option<String> {
    let mut turns: Vec<Turn> = Vec::new();
    for item in data.get("history")?.as_array()?.iter().filter(|i| i.is_object()) {
        let text = match &item["content"] {
            Value::String(s) => s.trim().to_owned(),
            Value::Array(blocks) => {
                let mut parts = Vec::new();
                for block in blocks {
                    match block {
                        Value::String(s) => parts.push(s.clone()),
                        b if b["type"] == "text" => parts.push(text_of(b, "text").to_owned()),
                        _ => r.note("conversations.content_block_drop"),
                    }
                }
                join(parts)
            }
            _ => continue,
        };
        if text.is_empty() {
            continue;
        }
        match text_of(item, "role") {
            "user" => turns.push(Turn::new(User, text, None)),
            "assistant" => turns.push(Turn::new(Assistant, text, None)),
            "tool" if append(&mut turns, &format!("[tool] {text}"), None) => {
                r.note("synthesized_marker");
            }
            "tool" => r.note("tool_result_omitted"),
            _ => r.note("conversations.content_block_drop"),
        }
    }
    render(turns, r)
}

/// A Slack channel has no user and assistant, so speakers take turns in those roles, and each
/// message names who wrote it.
fn slack(data: &Value, r: &mut Reading) -> Option<String> {
    static NAME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(^|\s)\[").unwrap());
    let (mut turns, mut roles) = (Vec::new(), HashMap::new());
    let mut last = Assistant;
    for item in data.as_array()?.iter().filter(|i| i["type"] == "message") {
        let name = [&item["user"], &item["username"]].into_iter().find_map(|v| match v {
            Value::String(s) if !s.is_empty() => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        });
        // A crafted name must not look like the start of another message.
        let unsafe_name = |c: char| matches!(c, '[' | ']') || c < ' ';
        let name = name.unwrap_or_default().replace(unsafe_name, "_").trim().to_owned();
        let name = if name.is_empty() { "unknown".to_owned() } else { name };
        let some = |v: &Value| v.as_array().is_some_and(|a| !a.is_empty());
        if some(&item["files"]) || some(&item["attachments"]) {
            r.note("conversations.content_block_drop");
        }
        // Nor may anything inside a message.
        let text = NAME.replace_all(text_of(item, "text").trim(), r"$1\[");
        if text.is_empty() {
            continue;
        }
        let next = if last == User { Assistant } else { User };
        last = *roles.entry(name.clone()).or_insert(next);
        turns.push(Turn::new(last, format!("[{name}] {text}"), None));
    }
    let text = render(turns, r)?;
    r.note("speaker_role_assignment");
    r.note("synthesized_marker");
    Some(
        text + "\n[source: slack-export | multi-party chat — speaker roles are positional, not verified]",
    )
}

/// Aider writes prompts as `#### ` lines and its own output as `> ` lines, both ending in two
/// spaces. Without the spaces, the same marks are a heading or a quote inside a reply.
fn aider(text: &str, r: &mut Reading) -> Option<String> {
    fn flush(turns: &mut Vec<Turn>, prompt: &[&str], reply: &[String]) {
        for (role, text) in [(User, prompt.join("\n")), (Assistant, reply.join("\n"))] {
            if !text.trim().is_empty() {
                turns.push(Turn::new(role, text.trim(), None));
            }
        }
    }
    let lines: Vec<&str> = text.split('\n').collect();
    let breaks = lines.iter().any(|l| l.starts_with("#### ") && l.ends_with("  "));
    let (mut turns, mut opening) = (Vec::new(), Vec::new());
    let (mut prompt, mut reply): (Option<Vec<&str>>, Vec<String>) = (None, Vec::new());
    for line in lines {
        if (line.starts_with("#### ") || line == "####") && (line.ends_with("  ") || !breaks) {
            let line = line.get(5..).unwrap_or("");
            match &mut prompt {
                // Each line of a long prompt gets its own mark.
                Some(p) if reply.iter().all(|l| l.trim().is_empty()) => p.push(line),
                p => {
                    if let Some(p) = p {
                        flush(&mut turns, p, &reply);
                    }
                    *p = Some(vec![line]);
                }
            }
            reply.clear();
            continue;
        }
        let output = line.strip_prefix("> ").filter(|l| l.ends_with("  "));
        let line = output.map_or_else(|| line.to_owned(), |l| format!("→ {l}"));
        if prompt.is_some() { reply.push(line) } else { opening.push(line) }
    }
    if let Some(p) = &prompt {
        flush(&mut turns, p, &reply);
    }
    if turns.len() < 2 {
        return None;
    }
    let opening = opening.join("\n");
    if !opening.trim().is_empty() {
        turns.insert(0, Turn::new(Assistant, opening.trim(), None));
    }
    render(turns, r)
}
