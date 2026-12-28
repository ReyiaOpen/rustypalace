//! Saves conversations while people work, when their AI client calls `rustypalace hook run`.
//!
//! A hook must never hold up or break the client. It only counts and answers, and a second
//! process, which outlives it, does the saving. Whatever goes wrong is written to `hook.log`.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use serde_json::{Map, Value, json};

use crate::config::Settings;
use crate::mcp;
use crate::mine::{self, Mode, Options, registry::write_json, transcript};
use crate::palace::{Access, Palace};
use crate::text::{now_iso, wing_slug};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Client {
    ClaudeCode,
    Codex,
    Dsh,
    Cursor,
    Antigravity,
    Devin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Event {
    /// The agent finished an answer. Every 15 messages the conversation is saved.
    Stop,
    SessionStart,
    /// The conversation ended. It is saved once more.
    SessionEnd,
    /// The client is about to shorten the conversation. It is saved first.
    Precompact,
    /// The agent is about to call a tool. Wrong arguments are explained.
    PreToolUse,
}

/// How many of the user's last messages go into a checkpoint, and how much of each.
const RECENT: usize = 30;
const EXCERPT: usize = 200;
/// A client waits this long at most for the save before it shortens a conversation.
const COMPACT_WAIT: Duration = Duration::from_secs(25);
/// A save that started longer ago than this has died.
const STALE: Duration = Duration::from_secs(3600);
const BUSY_WAIT: Duration = Duration::from_secs(300);

impl Client {
    fn name(self) -> String {
        self.to_possible_value().expect("no client is hidden").get_name().to_owned()
    }

    /// The name the client's agent reads its diary under.
    fn agent(self) -> String {
        match self {
            Client::ClaudeCode => "claude".into(),
            Client::Cursor => "cursor-ide".into(),
            other => other.name(),
        }
    }
}

struct Log(PathBuf);

impl Log {
    fn open(settings: &Settings) -> Self {
        Self(settings.state_dir().join("rustypalace-hooks"))
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn file(&self) -> Result<std::fs::File> {
        make_private(&self.0)?;
        Ok(std::fs::OpenOptions::new().create(true).append(true).open(self.path("hook.log"))?)
    }

    fn say(&self, message: &str) {
        let line = format!("[{}] {message}\n", chrono::Local::now().format("%F %T"));
        if let Ok(mut file) = self.file() {
            let _ = file.write_all(line.as_bytes());
        }
    }
}

/// Transcripts are private, so nobody else may read what is kept about them.
fn make_private(folder: &Path) -> Result<()> {
    std::fs::create_dir_all(folder)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(folder, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// What a client said about the conversation. Clients use different names for the same things.
struct Call {
    session: String,
    transcript: Option<PathBuf>,
    workspace: String,
    /// The agent stopped because of what an earlier hook made it do.
    again: bool,
    data: Value,
}

impl Call {
    fn read(data: Value) -> Self {
        let text = |keys: &[&str]| {
            let found = keys.iter().find_map(|k| data[*k].as_str().filter(|v| !v.is_empty()));
            found.unwrap_or_default().to_owned()
        };
        let first = |key: &str| data[key][0].as_str().map(str::to_owned);
        let session = text(&["session_id", "conversation_id", "conversationId"]);
        let session: String = session
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
            .take(100)
            .collect();
        let workspace = first("workspace_roots").or(first("workspacePaths"));
        let again = match &data["stop_hook_active"] {
            Value::Bool(b) => *b,
            Value::String(s) => matches!(s.to_lowercase().as_str(), "true" | "1" | "yes" | "on"),
            _ => data["loop_count"].as_i64().unwrap_or(0) > 0,
        };
        Self {
            session: if session.is_empty() { "unknown".into() } else { session },
            transcript: transcript_path(&text(&["transcript_path", "transcriptPath"])),
            workspace: workspace.unwrap_or_else(|| text(&["cwd"])),
            again,
            data,
        }
    }

    fn wing(&self) -> String {
        if !self.workspace.is_empty() {
            return folder_wing(&self.workspace);
        }
        self.transcript.as_deref().map_or_else(|| "sessions".into(), project_wing)
    }
}

fn transcript_path(given: &str) -> Option<PathBuf> {
    let path = match given.strip_prefix("~/") {
        Some(rest) => dirs::home_dir()?.join(rest),
        None => PathBuf::from(given),
    };
    let above = path.components().any(|c| c == std::path::Component::ParentDir);
    let kind = path.extension().is_some_and(|e| e == "jsonl" || e == "json");
    (kind && !above && path.is_file()).then(|| path.canonicalize().ok())?
}

fn on(name: &str) -> Option<bool> {
    match std::env::var(name).ok()?.trim().to_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Answers one hook. `arguments` are those of this process, to start the saving process with.
/// Returns what to print and the exit code.
pub async fn run(settings: &Settings, client: Client, event: Event, input: &str) -> (Value, i32) {
    let log = Log::open(settings);
    let call = Call::read(serde_json::from_str(input).unwrap_or_default());
    if event == Event::PreToolUse {
        return check_call(&call.data);
    }
    let off =
        on("MEMPAL_DISABLE_HOOK") == Some(true) || on("MEMPALACE_HOOKS_AUTO_SAVE") == Some(false);
    if off {
        return (json!({}), 0);
    }
    let answer = match event {
        Event::Stop => stop(settings, client, &call, &log).await,
        Event::SessionStart => start(settings, client, &call, &log).await,
        Event::SessionEnd => end(settings, client, &call, &log).await,
        _ => compact(settings, client, &call, &log).await,
    };
    let answer = answer.unwrap_or_else(|e| {
        log.say(&format!("{event:?} hook of {}: {e:#}", client.name()));
        json!({})
    });
    (answer, 0)
}

/// The settings that `mempalace_hook_settings` changes. A database that does not answer at once
/// must not hold up the client, so the usual values apply then.
async fn preferences(settings: &Settings) -> (bool, bool, bool) {
    let read = async {
        let palace = Palace::open(settings).await?;
        palace.setting("hooks").await
    };
    let stored = tokio::time::timeout(Duration::from_secs(2), read).await;
    let stored = stored.ok().and_then(Result::ok).flatten().unwrap_or_default();
    let flag = |key: &str, other: bool| stored[key].as_bool().unwrap_or(other);
    (flag("auto_save", true), flag("silent_save", true), flag("desktop_toast", false))
}

async fn stop(settings: &Settings, client: Client, call: &Call, log: &Log) -> Result<Value> {
    // Antigravity says when work goes on in the background, or when the session broke.
    let busy = call.data["fullyIdle"] == false || call.data["terminationReason"] == "error";
    if busy || (call.again && client == Client::Cursor) {
        return Ok(json!({}));
    }
    let interval = std::env::var("MEMPAL_SAVE_INTERVAL").ok().and_then(|n| n.parse().ok());
    let interval = interval.filter(|n| *n > 0).unwrap_or(15);
    let mark = log.path(&format!("{}_last_save", call.session));
    let last = std::fs::read_to_string(&mark).ok().and_then(|t| t.trim().parse::<usize>().ok());
    let last = last.unwrap_or(0);
    let (count, messages) = match client {
        // Their transcripts come in many shapes, so their answers are counted.
        Client::Cursor | Client::Antigravity => {
            let counter = log.path(&format!("{}_stops", call.session));
            let before = std::fs::read_to_string(&counter).ok().and_then(|t| t.trim().parse().ok());
            let count = before.unwrap_or(0usize) + 1;
            make_private(&log.0)?;
            std::fs::write(&counter, count.to_string())?;
            (count, vec![])
        }
        _ => match &call.transcript {
            Some(path) => said(&std::fs::read(path)?),
            None => (0, vec![]),
        },
    };
    // A transcript that got shorter was cut by the client, so counting starts again.
    if count < last {
        std::fs::write(&mark, count.to_string())?;
    }
    if count == 0 || count < last + interval {
        return Ok(json!({}));
    }
    let (auto, silent, toast) = preferences(settings).await;
    if !auto {
        return Ok(json!({}));
    }
    let wing = call.wing();
    if !silent && client != Client::Antigravity {
        if call.again {
            return Ok(json!({}));
        }
        make_private(&log.0)?;
        std::fs::write(&mark, count.to_string())?;
        save(call, client, log, &[], None, false)?;
        let agent = client.agent();
        if client == Client::Cursor {
            return Ok(json!({"followup_message": format!(
                "MemPalace save checkpoint. Call mempalace_checkpoint once with \
                 items=[{{wing: {wing}, room: <short topic>, content: <verbatim quote>}}, ...] for \
                 the key topics, decisions and quotes of this session, and \
                 diary={{agent_name: {agent}, wing: {wing}, entry: <AAAK-format summary>}}. Then stop."
            )}));
        }
        return Ok(json!({"decision": "block", "reason": format!(
            "MemPalace auto-save checkpoint. Use mempalace_diary_write (session summary) and \
             mempalace_add_drawer (quotes, decisions, code) to save session content. Do NOT use \
             native auto-memory files. Write diary entry to wing={wing}."
        )}));
    }
    let themes = themes(&messages);
    let count_of = messages.len();
    if save(call, client, log, &messages, Some(count), toast)?.is_none() {
        return Ok(json!({}));
    }
    if !matches!(client, Client::ClaudeCode | Client::Codex | Client::Dsh) || count_of == 0 {
        return Ok(json!({}));
    }
    let tag =
        if themes.is_empty() { String::new() } else { format!(" \u{2014} {}", themes.join(", ")) };
    Ok(json!({"systemMessage": format!(
        "\u{2726} checkpoint queued \u{2014} {count_of} messages being woven into the palace{tag}"
    )}))
}

async fn start(settings: &Settings, client: Client, call: &Call, log: &Log) -> Result<Value> {
    let wing = call.wing();
    match client {
        Client::Cursor => {
            let agent = client.agent();
            Ok(json!({"additional_context": format!(
                "MemPalace wake-up. The Cursor workspace maps to wing={wing}. Before answering \
                 anything that touches past work in this project, call mempalace_search \
                 (wing={wing}, query=<relevant keywords>) and mempalace_diary_read \
                 (agent_name={agent}, wing={wing}, last_n=10). Use what you find verbatim where it \
                 answers the question; never summarise the user's own words."
            )}))
        }
        // Antigravity asks before every call of the model. Only the first is a start.
        Client::Antigravity if call.data["invocationNum"] == 1 => {
            make_private(&log.0)?;
            let once = log.path(&format!("{}_woke", call.session));
            if std::fs::OpenOptions::new().write(true).create_new(true).open(once).is_err() {
                return Ok(json!({}));
            }
            let read = async { Palace::open(settings).await?.wake_up(Some(&wing)).await };
            let text = tokio::time::timeout(Duration::from_secs(3), read).await??;
            Ok(json!({"injectSteps": [{"ephemeralMessage": text}]}))
        }
        _ => Ok(json!({})),
    }
}

async fn end(settings: &Settings, client: Client, call: &Call, log: &Log) -> Result<Value> {
    // Clients give this hook about a second, so settings are read by the process that saves.
    let _ = settings;
    let messages = match &call.transcript {
        Some(path) => said(&std::fs::read(path)?).1,
        None => vec![],
    };
    save(call, client, log, &messages, None, false)?;
    for leftover in ["last_save", "stops", "woke"] {
        let _ = std::fs::remove_file(log.path(&format!("{}_{leftover}", call.session)));
    }
    Ok(json!({}))
}

async fn compact(settings: &Settings, client: Client, call: &Call, log: &Log) -> Result<Value> {
    if !preferences(settings).await.0 {
        return Ok(json!({}));
    }
    let Some(mut child) = save(call, client, log, &[], None, false)? else { return Ok(json!({})) };
    let started = Instant::now();
    while started.elapsed() < COMPACT_WAIT && child.try_wait()?.is_none() {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    Ok(json!({}))
}

// ---------------------------------------------------------------- the saving process

/// Starts a process that saves, unless one is still at work on this conversation. A session's last
/// save does not wait for the one before it.
fn save(
    call: &Call,
    client: Client,
    log: &Log,
    messages: &[String],
    mark: Option<usize>,
    toast: bool,
) -> Result<Option<Child>> {
    make_private(&log.0)?;
    let kind = if mark.is_some() { "checkpoint" } else { "save" };
    let job = log.path(&format!("{}_{kind}.json", call.session));
    if let Ok(meta) = std::fs::metadata(&job) {
        let age = SystemTime::now().duration_since(meta.modified()?).unwrap_or_default();
        if age < STALE {
            log.say(&format!("{} is still being saved", call.session));
            return Ok(None);
        }
        std::fs::remove_file(&job)?;
    }
    let entry = (!messages.is_empty()).then(|| {
        let topics: Vec<String> =
            messages.iter().rev().take(10).rev().map(|m| cut(m, 80)).collect();
        format!(
            "CHECKPOINT:{}|session:{}|msgs:{}|recent:{}",
            chrono::Local::now().format("%F"),
            call.session,
            messages.len(),
            topics.join("|")
        )
    });
    let content = json!({
        "session": call.session, "transcript": call.transcript, "wing": call.wing(),
        "agent": client.agent(), "entry": entry, "messages": messages.len(), "count": mark,
        "toast": toast, "at": now_iso(),
    });
    let mut file = match std::fs::OpenOptions::new().write(true).create_new(true).open(&job) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    file.write_all(content.to_string().as_bytes())?;
    drop(file);
    // The same settings on the command line, and the job in place of the event.
    let mut command = Command::new(std::env::current_exe()?);
    command.args(std::env::args_os().skip(1)).arg("--job").arg(&job);
    command.stdin(Stdio::null()).stdout(log.file()?).stderr(log.file()?);
    #[cfg(unix)]
    {
        // Signals to the client's terminal should not reach it.
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    match command.spawn() {
        Ok(child) => {
            log.say(&format!("saving {} ({kind})", call.session));
            Ok(Some(child))
        }
        Err(e) => {
            let _ = std::fs::remove_file(&job);
            Err(e).context("cannot start the saving process")
        }
    }
}

/// Files a checkpoint in the agent's diary, then mines the transcript and the project folder.
pub async fn work(settings: &Settings, job: &Path) -> Result<()> {
    let log = Log::open(settings);
    ensure!(job.starts_with(&log.0), "{} is not a job of these hooks", job.display());
    let content: Value = serde_json::from_slice(&std::fs::read(job)?)?;
    let session = content["session"].as_str().unwrap_or("unknown").to_owned();
    let done = perform(settings, &content, &log).await;
    let _ = std::fs::remove_file(job);
    match &done {
        Ok(()) => log.say(&format!("saved {session}")),
        Err(e) => log.say(&format!("could not save {session}: {e:#}")),
    }
    done
}

async fn perform(settings: &Settings, job: &Value, log: &Log) -> Result<()> {
    let palace = Palace::open(settings).await?;
    let auto = palace.setting("hooks").await?.is_none_or(|s| s["auto_save"] != false);
    if !auto {
        return Ok(());
    }
    let text = |key: &str| job[key].as_str().unwrap_or_default();
    if let Some(entry) = job["entry"].as_str() {
        let entry = json!({
            "agent_name": text("agent"), "entry": entry, "topic": "checkpoint", "wing": text("wing"),
        });
        let access = Access { write: true, files: true };
        mcp::run(
            &palace,
            "mempalace_diary_write",
            entry.as_object().cloned().unwrap_or_default(),
            access,
        )
        .await?;
    }
    // Only a checkpoint that is stored counts. Otherwise the next answer tries again.
    if let Some(count) = job["count"].as_u64() {
        std::fs::write(log.path(&format!("{}_last_save", text("session"))), count.to_string())?;
        let filed = json!({"count": job["messages"], "timestamp": job["at"]});
        palace.set_setting("last_checkpoint", filed).await?;
    }
    if job["toast"] == true {
        let body = format!("Checkpoint saved - {} messages archived", job["messages"]);
        let mut toast = Command::new("notify-send");
        let _ =
            toast.args(["--app-name=MemPalace", "MemPalace", &body]).stderr(Stdio::null()).spawn();
    }
    let mut problem = Ok(());
    if let Some(path) = job["transcript"].as_str() {
        let options = Options {
            mode: Mode::Convos,
            wing: Some(text("wing").to_owned()),
            keep_wing: true,
            agent: "mempalace".into(),
            ..Options::default()
        };
        problem = mine_when_free(&palace, path, options).await;
    }
    if let Some(folder) = std::env::var("MEMPAL_DIR").ok().filter(|d| Path::new(d).is_dir()) {
        let options = Options { agent: "mempalace".into(), ..Options::default() };
        mine_when_free(&palace, &folder, options).await?;
    }
    problem
}

/// Nobody repeats a mine that a hook started, so it waits for another one to finish.
async fn mine_when_free(palace: &Palace, from: &str, options: Options) -> Result<()> {
    let started = Instant::now();
    loop {
        match mine::mine(palace, from, options.clone()).await {
            Err(e) if e.is::<mine::Busy>() && started.elapsed() < BUSY_WAIT => {
                tokio::time::sleep(Duration::from_secs(3)).await;
            }
            done => return done.map(drop).with_context(|| format!("mining {from}")),
        }
    }
}

// ---------------------------------------------------------------- transcripts

fn cut(text: &str, most: usize) -> String {
    text.chars().take(most).collect()
}

/// Messages that clients write in the user's name. They open with one of these.
const NOT_THE_USER: &[&str] = &[
    "<command-message>",
    "<command-name>",
    "<command-args>",
    "<system-reminder>",
    "<local-command-caveat>",
    "<local-command-stdout>",
    "<task-notification>",
    "[SYSTEM NOTIFICATION",
    "[Request interrupted by user",
    "[Image:",
    "Base directory for this skill:",
    "Another Claude session sent a message:",
    "The app was quit while you were working.",
];

/// How many messages the user sent, and the start of the last ones.
fn said(raw: &[u8]) -> (usize, Vec<String>) {
    let (mut count, mut events, mut items) = (0, 0, 0);
    let (mut messages, mut from_items) = (Vec::new(), Vec::new());
    let (mut has_events, mut subagent) = (false, false);
    let own = |text: &str| {
        !text.trim().is_empty() && !NOT_THE_USER.iter().any(|n| text.trim_start().starts_with(n))
    };
    let start = |text: &str| cut(text.trim(), EXCERPT);
    for line in raw.split(|b| *b == b'\n') {
        let Ok(entry) = serde_json::from_slice::<Value>(line) else { continue };
        let (message, payload) = (&entry["message"], &entry["payload"]);
        if message["role"] == "user" {
            let text = match &message["content"] {
                Value::Array(blocks) => {
                    // Results of tools also come in the user's name.
                    if !blocks.is_empty() && blocks.iter().all(|b| b["type"] == "tool_result") {
                        continue;
                    }
                    let texts = blocks.iter().filter_map(|b| b["text"].as_str());
                    texts.collect::<Vec<_>>().join(" ")
                }
                other => other.as_str().unwrap_or_default().to_owned(),
            };
            if !text.contains("<command-message>") {
                count += 1;
            }
            if own(&text) {
                messages.push(start(&text));
            }
            continue;
        }
        match entry["type"].as_str() {
            Some("session_meta") => subagent |= payload["source"].get("subagent").is_some(),
            Some("event_msg") => {
                let text = payload["message"].as_str().unwrap_or_default();
                let user = payload["type"] == "user_message";
                has_events |=
                    (user || payload["type"] == "agent_message") && !text.trim().is_empty();
                if user && !text.contains("<command-message>") {
                    events += 1;
                }
                if user && own(text) {
                    messages.push(start(text));
                }
            }
            Some("response_item") => {
                if let Some((transcript::Role::User, text)) = transcript::codex_message(payload) {
                    items += 1;
                    if own(&text) {
                        from_items.push(start(&text));
                    }
                }
            }
            _ => {}
        }
    }
    if !has_events && !subagent {
        messages.extend(from_items);
    }
    let skip = messages.len().saturating_sub(RECENT);
    (count + if events > 0 { events } else { items }, messages.split_off(skip))
}

/// Words that say what the messages are about.
fn themes(messages: &[String]) -> Vec<String> {
    const COMMON: &str = "the a an and or but in on at to for of is it i me my you your we our \
        this that with from by was were be been are not no yes can do did dont will would should \
        could have has had lets let just also like so if then ok okay sure yeah hey hi here there \
        what when where how why which some all any each every about into out up down over after \
        before between get got make made need want use used using check look see run try know think \
        right now still already really very much more most too file files code one two new first \
        last next thing things way well";
    let (mut counts, mut order) = (HashMap::<String, usize>::new(), Vec::new());
    for word in messages.iter().flat_map(|m| m.split_whitespace()) {
        let word = word.trim_matches(|c: char| c.is_ascii_punctuation()).to_lowercase();
        let fits = word.chars().count() >= 4 && word.chars().all(char::is_alphabetic);
        if fits && !COMMON.split_whitespace().any(|c| c == word) {
            let n = counts.entry(word.clone()).or_default();
            if *n == 0 {
                order.push(word);
            }
            *n += 1;
        }
    }
    order.sort_by_key(|w| std::cmp::Reverse(counts[w]));
    order.truncate(3);
    order
}

// ---------------------------------------------------------------- wings

/// The wing of the project a folder belongs to. The home folder belongs to none.
fn folder_wing(folder: &str) -> String {
    let folder = folder.replace('\\', "/");
    let folder = folder.trim_end_matches('/');
    let home = dirs::home_dir().unwrap_or_default().to_string_lossy().replace('\\', "/");
    if folder.eq_ignore_ascii_case(home.trim_end_matches('/')) {
        let system = match std::env::consts::OS {
            "macos" => "mac",
            other => other,
        };
        return format!("{system}_workstation");
    }
    let project = main_checkout(Path::new(folder)).map(|p| p.to_string_lossy().into_owned());
    let mut project = project.as_deref().unwrap_or(folder);
    for marker in ["/.claude/worktrees/", "/.worktrees/"] {
        project = project.split(marker).next().unwrap_or(project);
    }
    slug(project.rsplit('/').next().unwrap_or_default())
}

fn slug(name: &str) -> String {
    Some(wing_slug(name)).filter(|s| !s.is_empty()).unwrap_or_else(|| "sessions".into())
}

/// The main folder of a repository, when `folder` is in one of its linked worktrees.
fn main_checkout(folder: &Path) -> Option<PathBuf> {
    let first = |path: &Path| {
        let text = std::fs::read_to_string(path).ok()?;
        text.lines().next().map(|l| l.trim().to_owned()).filter(|l| !l.is_empty())
    };
    let home = dirs::home_dir();
    for at in folder.ancestors().take(64) {
        if Some(at) == home.as_deref() || at.join(".git").is_dir() {
            return None;
        }
        let pointer = at.join(".git");
        if !pointer.is_file() {
            continue;
        }
        let git = at.join(first(&pointer)?.strip_prefix("gitdir:")?.trim());
        // Submodules have a pointer as well, but nothing in common with another folder.
        let common = git.join(first(&git.join("commondir"))?).canonicalize().ok()?;
        let name = common.file_name()?.to_string_lossy().into_owned();
        return match name.strip_suffix(".git") {
            _ if name.starts_with('.') => common.parent().map(Path::to_path_buf),
            Some(bare) => Some(common.with_file_name(bare)),
            None => Some(common),
        };
    }
    None
}

/// The wing of the project a transcript is about: by the folder it names, or else by the name of
/// the folder it is in, where Claude Code writes the project's path with dashes.
fn project_wing(transcript: &Path) -> String {
    use std::io::BufRead;
    if let Ok(file) = std::fs::File::open(transcript) {
        for line in std::io::BufReader::new(file).lines().take(200).map_while(Result::ok) {
            let Ok(entry) = serde_json::from_str::<Value>(&line) else { continue };
            let folder = entry["cwd"].as_str().or(entry["payload"]["cwd"].as_str());
            if let Some(folder) = folder.filter(|f| !f.trim_matches(['/', '\\']).is_empty()) {
                return folder_wing(folder);
            }
        }
    }
    let path = transcript.to_string_lossy();
    let Some(folder) = path.split("/.claude/projects/-").nth(1).and_then(|p| p.split('/').next())
    else {
        return "sessions".into();
    };
    let mut name = folder;
    for marker in ["-claude-worktrees-", "--worktrees-"] {
        name = name.split(marker).next().unwrap_or(name);
    }
    for start in ["Users-", "home-"] {
        if let Some((_, rest)) = name.strip_prefix(start).and_then(|r| r.split_once('-')) {
            name = rest;
        }
    }
    let parents =
        ["git-", "dev-", "projects-", "Projects-", "src-", "code-", "work-", "Documents-"];
    slug(parents.iter().find_map(|p| name.strip_prefix(p)).unwrap_or(name))
}

// ---------------------------------------------------------------- tool calls

/// Explains wrong arguments of a MemPalace tool. Devin reports them as a broken connection.
fn check_call(data: &Value) -> (Value, i32) {
    let fine = (json!({"decision": "approve"}), 0);
    let (name, input) = (data["tool_name"].as_str().unwrap_or_default(), &data["tool_input"]);
    let (server, tool, arguments) = if name == "mcp_call_tool" {
        let text = |key: &str| input[key].as_str().unwrap_or_default().to_owned();
        (text("server_name"), text("tool_name"), &input["arguments"])
    } else {
        let mut parts = name.strip_prefix("mcp__").unwrap_or_default().splitn(2, "__");
        let mut next = || parts.next().unwrap_or_default().to_owned();
        let wrapped = if input["arguments"].is_object() { &input["arguments"] } else { input };
        (next(), next(), wrapped)
    };
    if !server.to_lowercase().contains("palace") {
        return fine;
    }
    let given = arguments.as_object().cloned().unwrap_or_default();
    let Some(problem) = mcp::explain(&tool, given) else { return fine };
    let reason = format!("invalid arguments for {server}/{tool}: {problem}");
    (json!({"decision": "block", "reason": reason}), 2)
}

// ---------------------------------------------------------------- installation

/// Where a client keeps its hooks.
fn config_file(client: Client, project: Option<&Path>) -> Result<PathBuf> {
    let home = dirs::home_dir().context("there is no home folder")?;
    Ok(match (client, project) {
        (Client::ClaudeCode, None) => home.join(".claude/settings.json"),
        (Client::ClaudeCode, Some(p)) => p.join(".claude/settings.local.json"),
        (Client::Codex, p) => p.unwrap_or(&home).join(".codex/hooks.json"),
        (Client::Cursor, p) => p.unwrap_or(&home).join(".cursor/hooks.json"),
        (Client::Devin, None) => home.join(".config/devin/config.json"),
        (Client::Devin, Some(p)) => p.join(".devin/config.local.json"),
        (Client::Antigravity, None) => home.join(".gemini/config/plugins/rustypalace/hooks.json"),
        (Client::Antigravity, Some(_)) => bail!("Antigravity has no hooks for one project"),
        (Client::Dsh, _) => {
            bail!("add `rustypalace hook run --harness dsh` to its settings by hand")
        }
    })
}

fn is_ours(entry: &Value) -> bool {
    let ours = |e: &Value| {
        let command = e["command"].as_str().unwrap_or_default();
        command.contains("rustypalace") && command.contains(" hook run ")
    };
    ours(entry) || entry["hooks"].as_array().is_some_and(|h| h.iter().any(ours))
}

/// The hooks a client gets: the name it has for the event, and the entry.
fn entries(client: Client, program: &str) -> Vec<(&'static str, Value)> {
    let command = |event: &str| {
        format!("{} hook run --hook {event} --harness {}", quoted(program), client.name())
    };
    let nested = |event: &str, timeout: u32, matcher: Option<&str>| {
        let mut entry = Map::new();
        if let Some(matcher) = matcher {
            entry.insert("matcher".into(), matcher.into());
        }
        let hook = json!({"type": "command", "command": command(event), "timeout": timeout});
        entry.insert("hooks".into(), json!([hook]));
        Value::Object(entry)
    };
    match client {
        Client::ClaudeCode => vec![
            ("Stop", nested("stop", 30, None)),
            ("SessionEnd", nested("session-end", 10, None)),
            ("PreCompact", nested("precompact", 60, None)),
        ],
        Client::Codex | Client::Dsh => vec![
            ("Stop", nested("stop", 30, Some("*"))),
            ("PreCompact", nested("precompact", 60, Some("*"))),
        ],
        Client::Cursor => vec![
            ("stop", json!({"command": command("stop"), "loop_limit": 1})),
            ("preCompact", json!({"command": command("precompact")})),
            ("sessionStart", json!({"command": command("session-start")})),
        ],
        Client::Antigravity => vec![
            ("Stop", json!({"type": "command", "command": command("stop"), "timeout": 30})),
            (
                "PreInvocation",
                json!({"type": "command", "command": command("session-start"), "timeout": 5}),
            ),
        ],
        Client::Devin => vec![("PreToolUse", nested("pre-tool-use", 2, Some("mcp")))],
    }
}

fn quoted(program: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "/._-+".contains(c);
    if program.chars().all(plain) {
        return program.to_owned();
    }
    format!("'{}'", program.replace('\'', r"'\''"))
}

/// Adds the hooks to a client's settings, or takes them out. Everything else in there stays.
/// Returns the file and its new content.
pub fn install(
    client: Client,
    project: Option<&Path>,
    remove: bool,
    dry_run: bool,
) -> Result<(PathBuf, Value)> {
    let mut path = config_file(client, project)?;
    // Settings are often links into a folder under version control.
    if let Ok(real) = path.canonicalize() {
        path = real;
    }
    let old = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e).with_context(|| format!("cannot read {}", path.display())),
    };
    let mut config = match old.trim() {
        "" => Map::new(),
        text => serde_json::from_str::<Map<String, Value>>(text).with_context(|| {
            format!("{} is not a JSON object; it was not changed", path.display())
        })?,
    };
    let program = std::env::current_exe()?.to_string_lossy().into_owned();
    let root = if client == Client::Antigravity { "rustypalace" } else { "hooks" };
    if client == Client::Cursor {
        config.entry("version").or_insert(json!(1));
    }
    let hooks = config.entry(root).or_insert(json!({}));
    let hooks = hooks.as_object_mut().with_context(|| format!("{root} is not an object"))?;
    for list in hooks.values_mut().filter_map(Value::as_array_mut) {
        list.retain(|e| !is_ours(e));
    }
    if !remove {
        for (event, entry) in entries(client, &program) {
            let list = hooks.entry(event).or_insert(json!([]));
            list.as_array_mut().with_context(|| format!("{event} is not a list"))?.push(entry);
        }
    }
    hooks.retain(|_, list| list.as_array().is_none_or(|l| !l.is_empty()));
    if hooks.is_empty() {
        config.shift_remove(root);
    }
    let config = Value::Object(config);
    if dry_run || (remove && old.is_empty()) {
        return Ok((path, config));
    }
    let mode = std::fs::metadata(&path).map(|m| m.permissions()).ok();
    write_json(&path, &config)?;
    if let Some(mode) = mode {
        std::fs::set_permissions(&path, mode)?;
    }
    if client == Client::Antigravity {
        let plugin = path.with_file_name("plugin.json");
        if remove {
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(&plugin);
        } else {
            write_json(
                &plugin,
                &json!({
                    "$schema": "https://antigravity.google/schemas/v1/plugin.json",
                    "name": "rustypalace", "displayName": "RustyPalace",
                    "version": env!("CARGO_PKG_VERSION"), "license": "MIT",
                    "description": "Saves conversations to a palace in PostgreSQL",
                }),
            )?;
        }
    }
    Ok((path, config))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_users_words_count() {
        let user = |content: Value| json!({"type": "user", "message": {"role": "user", "content": content}});
        let lines = [
            user(json!("Fix the parser today")),
            user(json!([{"type": "tool_result", "content": "x"}])),
            user(json!("<command-message>init</command-message>")),
            user(json!([{"type": "text", "text": "  Then test the parser  "}])),
            user(json!("<system-reminder>x</system-reminder>")),
            json!({"type": "assistant", "message": {"role": "assistant", "content": "Done"}}),
        ];
        let raw = lines.map(|l| l.to_string()).join("\n") + "\n{\"half";
        let (count, messages) = said(raw.as_bytes());
        assert_eq!(
            (count, &messages[..]),
            (3, &["Fix the parser today".into(), "Then test the parser".into()][..])
        );
        assert_eq!(themes(&messages), ["parser", "today", "test"]);

        let codex = [
            json!({"type": "event_msg", "payload": {"type": "user_message", "message": "Hello there"}}),
            json!({"type": "response_item", "payload": {"type": "message", "role": "user",
                "content": [{"type": "input_text", "text": "Hello there"}]}}),
        ];
        let raw = codex.map(|l| l.to_string()).join("\n");
        assert_eq!(said(raw.as_bytes()), (1, vec!["Hello there".into()]));
    }

    #[test]
    fn wings_follow_projects() {
        assert_eq!(folder_wing("/data/My App/"), "my_app");
        assert_eq!(folder_wing("/data/app/.claude/worktrees/fix-1"), "app");
        let home = dirs::home_dir().unwrap();
        assert!(folder_wing(&home.to_string_lossy()).ends_with("_workstation"));
        for (folder, wing) in [
            ("-Users-me-dev-claude-code", "claude_code"),
            ("-home-me-shop--claude-worktrees-x", "shop"),
        ] {
            let path = format!("/none/.claude/projects/{folder}/s.jsonl");
            assert_eq!(project_wing(Path::new(&path)), wing);
        }
        let dir = tempfile::tempdir().unwrap();
        let (main, tree) = (dir.path().join("main-app"), dir.path().join("elsewhere"));
        std::fs::create_dir_all(main.join(".git/worktrees/elsewhere")).unwrap();
        std::fs::create_dir_all(tree.join("src")).unwrap();
        let git = main.join(".git/worktrees/elsewhere");
        std::fs::write(git.join("commondir"), "../..\n").unwrap();
        std::fs::write(tree.join(".git"), format!("gitdir: {}\n", git.display())).unwrap();
        assert_eq!(folder_wing(&tree.join("src").to_string_lossy()), "main_app");
    }

    #[test]
    fn wrong_arguments_are_explained() {
        let call = |tool: &str, input: Value| {
            check_call(
                &json!({"tool_name": format!("mcp__mempalace__{tool}"), "tool_input": input}),
            )
        };
        assert_eq!(call("mempalace_search", json!({"query": "x"})).1, 0);
        let (answer, code) = call("mempalace_search", json!({"limit": 3}));
        assert_eq!(code, 2);
        assert!(answer["reason"].as_str().unwrap().contains("query"), "{answer}");
        assert_eq!(call("mempalace_search", json!({"query": "x", "candidate_strategy": "?"})).1, 2);
        assert_eq!(check_call(&json!({"tool_name": "mcp__other__mempalace_search"})).1, 0);
        assert_eq!(check_call(&json!([])).1, 0);
    }

    #[test]
    fn installing_keeps_other_settings() {
        let dir = tempfile::tempdir().unwrap();
        for client in [Client::ClaudeCode, Client::Codex, Client::Cursor, Client::Devin] {
            let (path, _) = install(client, Some(dir.path()), false, false).unwrap();
            install(client, Some(dir.path()), false, false).unwrap();
            let read =
                || -> Value { serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap() };
            let mut config = read();
            for (_, list) in config["hooks"].as_object().unwrap() {
                assert_eq!(list.as_array().unwrap().len(), 1, "{client:?} was added twice");
            }
            config["theme"] = json!("dark");
            config["hooks"]["Other"] = json!([{"command": "mine.sh"}]);
            write_json(&path, &config).unwrap();
            install(client, Some(dir.path()), true, false).unwrap();
            let left = read();
            assert_eq!(left["theme"], "dark");
            assert_eq!(left["hooks"], json!({"Other": [{"command": "mine.sh"}]}));
            std::fs::write(&path, "{ broken").unwrap();
            assert!(install(client, Some(dir.path()), false, false).is_err());
        }
    }
}
