//! Tool definitions and the MCP server.

mod light;

use std::sync::{Arc, LazyLock};

use anyhow::{Context, Result, bail};
use rmcp::model::{
    CacheScope, CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock,
    Implementation, ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig,
    Tool, ToolAnnotations,
};
use rmcp::service::RequestContext;
use rmcp::{ErrorData, RoleServer, ServerHandler};
use serde_json::{Map, Value, json};

use crate::palace::{Access, PAGE, PROTOCOL, Palace};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Effect {
    Read,
    Write,
    Delete,
}
use Effect::{Delete, Read, Write};

pub struct ToolSpec {
    pub name: &'static str,
    description: &'static str,
    effect: Effect,
    schema: Map<String, Value>,
}

impl ToolSpec {
    /// The name without `mempalace_`.
    fn short(&self) -> &'static str {
        self.name.split_once('_').map_or(self.name, |(_, name)| name)
    }

    pub fn writes(&self) -> bool {
        self.effect != Read
    }
}

fn text(description: &str) -> Value {
    json!({"type": "string", "description": description})
}
fn flag(description: &str) -> Value {
    json!({"type": "boolean", "description": description})
}
fn number(description: &str) -> Value {
    json!({"type": "number", "description": description})
}
fn int(description: &str, min: i64, max: Option<i64>) -> Value {
    let mut v = json!({"type": "integer", "description": description, "minimum": min});
    if let Some(max) = max {
        v["maximum"] = max.into();
    }
    v
}
fn choice(description: &str, values: &[&str]) -> Value {
    json!({"type": "string", "description": description, "enum": values})
}
fn list(description: &str, items: Value) -> Value {
    json!({"type": "array", "description": description, "items": items})
}

const BATCH: &str = "mempalace_batch_upsert";
const REPLACE: &str = "mempalace_replace_source";
const CHECKPOINT: &str = "mempalace_checkpoint";

const STATUSES: &[&str] =
    &["open", "claimed", "ready", "applied", "blocked", "failed", "superseded"];

fn spec(
    name: &'static str,
    effect: Effect,
    description: &'static str,
    required: &[&str],
    properties: Value,
) -> ToolSpec {
    let schema = json!({
        "type": "object", "properties": properties, "required": required,
        "additionalProperties": false,
    });
    ToolSpec { name, description, effect, schema: schema.as_object().cloned().unwrap_or_default() }
}

pub static TOOLS: LazyLock<Vec<ToolSpec>> = LazyLock::new(|| {
    let author = "Who is filing this";
    let drawer = json!({
        "type": "object", "required": ["wing", "room", "content"], "additionalProperties": false,
        "properties": {
            "drawer_id": text("Your id for it. Made from the text if left out"),
            "wing": text("Wing, kept as you write it"), "room": text("Room"),
            "content": text("The exact text"),
            "source_file": text("Where the text came from"), "added_by": text(author),
            "extra_metadata": json!({"type": "object", "description": "Extra fields"}),
        },
    });
    let when = "ISO date or datetime. UTC unless it has an offset";
    let event_filters = || {
        json!({
            "stream": text("Only this stream"), "room": text("Only this room"),
            "topic": text("Only this topic"), "type": text("Only this event type"),
            "to_agent": text("Only events for this agent, including broadcasts to '*'"),
            "from_agent": text("Your own name. It does not filter; use writer for that"),
            "writer": text("Only events this agent wrote"),
            "correlation_id": text("Only this task or conversation"),
            "status": choice("Only this status", STATUSES),
            "since_event_id": text("Only events after this one. Use it to resume"),
            "since_created_at": text("Only events created at or after this UTC time"),
            "limit": json!({"type": "integer", "minimum": 1, "description": "Most events to return, up to 500 (default 50)"}),
        })
    };
    let with = |mut base: Value, extra: Value| {
        if let (Some(b), Some(e)) = (base.as_object_mut(), extra.as_object()) {
            b.extend(e.clone());
        }
        base
    };
    vec![
        spec(
            "mempalace_status",
            Read,
            "Overview of the palace: drawer counts by wing and room, and how to use it. Call this first in a session.",
            &[],
            json!({}),
        ),
        spec(
            "mempalace_list_wings",
            Read,
            "List every wing with its drawer count.",
            &[],
            json!({}),
        ),
        spec(
            "mempalace_list_rooms",
            Read,
            "List rooms with their drawer counts, in one wing or in all.",
            &[],
            json!({"wing": text("Only this wing")}),
        ),
        spec(
            "mempalace_get_taxonomy",
            Read,
            "Drawer counts for every room of every wing.",
            &[],
            json!({"wing": text("Only this wing")}),
        ),
        spec(
            "mempalace_get_aaak_spec",
            Read,
            "Explain AAAK, the shorthand used in diary entries.",
            &[],
            json!({}),
        ),
        spec(
            "mempalace_kg_query",
            Read,
            "Look up facts about an entity in the knowledge graph, with the dates they held.",
            &["entity"],
            json!({
                "entity": text("Person, project or thing to look up"),
                "as_of": text("Only facts true at this time (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ)"),
                "direction": choice("Facts about the entity, facts that point to it, or both (default)", &["outgoing", "incoming", "both"]),
            }),
        ),
        spec(
            "mempalace_kg_add",
            Write,
            "Add a fact: subject, predicate, object, and optionally when it held.",
            &["subject", "predicate", "object"],
            json!({
                "subject": text("Who or what the fact is about"),
                "predicate": text("The relationship, such as works_on"),
                "object": text("What the subject is related to"),
                "valid_from": text("When it became true (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ)"),
                "valid_to": text("When it stopped being true, for a fact that has already ended"),
                "source_closet": text("Closet the fact came from"),
                "source_file": text("File the fact came from"),
                "source_drawer_id": text("Drawer the fact came from"),
            }),
        ),
        spec(
            "mempalace_kg_invalidate",
            Write,
            "End a fact that is no longer true. It stays in the history.",
            &["subject", "predicate", "object"],
            json!({
                "subject": text("Subject of the fact"), "predicate": text("Its relationship"),
                "object": text("Its object"), "ended": text("When it ended (default: today)"),
            }),
        ),
        spec(
            "mempalace_kg_supersede",
            Write,
            "Replace a fact's value in one step, for things that have one value at a time, such as an employer.",
            &["subject", "predicate", "old_object", "new_object"],
            json!({
                "subject": text("Subject of the fact"), "predicate": text("Its relationship"),
                "old_object": text("Value that is ending"), "new_object": text("Value that replaces it"),
                "at": text("When the change happened (default: now)"),
            }),
        ),
        spec(
            "mempalace_kg_timeline",
            Read,
            "Facts in date order, for one entity or for all.",
            &[],
            json!({
                "entity": text("Only facts that mention this entity"),
                "limit": int("Facts per page (default 100)", 1, Some(100)),
                "offset": int("Facts to skip", 0, None),
            }),
        ),
        spec(
            "mempalace_kg_stats",
            Read,
            "Count the graph's entities, facts and relationship types.",
            &[],
            json!({}),
        ),
        spec(
            "mempalace_traverse",
            Read,
            "Walk from a room to rooms that share a wing with it.",
            &["start_room"],
            json!({
                "start_room": text("Room to start from"),
                "max_hops": json!({"type": "integer", "description": "Steps to take, up to 10 (default 2)"}),
            }),
        ),
        spec(
            "mempalace_find_tunnels",
            Read,
            "Find rooms that appear in more than one wing.",
            &[],
            json!({
                "wing_a": text("Only rooms in this wing"), "wing_b": text("And also in this wing"),
            }),
        ),
        spec(
            "mempalace_graph_stats",
            Read,
            "Count rooms, tunnels and the links between wings.",
            &[],
            json!({}),
        ),
        spec(
            "mempalace_create_tunnel",
            Write,
            "Link a room in one wing to a room in another. Repeating a link updates its label.",
            &["source_wing", "source_room", "target_wing", "target_room"],
            json!({
                "source_wing": text("Wing at one end"), "source_room": text("Room at that end"),
                "target_wing": text("Wing at the other end"), "target_room": text("Room at that end"),
                "label": text("How the two are related"),
                "source_drawer_id": text("Drawer at the first end"),
                "target_drawer_id": text("Drawer at the other end"),
            }),
        ),
        spec(
            "mempalace_list_tunnels",
            Read,
            "List links between wings: those made with mempalace_create_tunnel first, then those \
             found through shared names and topics.",
            &[],
            json!({
                "wing": text("Only links that touch this wing"),
                "limit": int("Links per page (default 500)", 1, Some(1000)),
                "offset": int("Links to skip", 0, None),
            }),
        ),
        spec(
            "mempalace_delete_tunnel",
            Delete,
            "Delete a link.",
            &["tunnel_id"],
            json!({"tunnel_id": text("Link to delete")}),
        ),
        spec(
            "mempalace_follow_tunnels",
            Read,
            "Show what a room is linked to, with a preview of linked drawers.",
            &["wing", "room"],
            json!({
                "wing": text("Wing to start in"), "room": text("Room to start in"),
            }),
        ),
        spec(
            "mempalace_list_hallways",
            Read,
            "List names that appear together in a wing's drawers, most frequent first.",
            &[],
            json!({
                "wing": text("Only this wing"),
                "limit": int("Pairs per page (default 100)", 1, Some(500)),
                "offset": int("Pairs to skip", 0, None),
            }),
        ),
        spec(
            "mempalace_delete_hallway",
            Delete,
            "Delete one pair of names. Mining the wing again can bring it back.",
            &["hallway_id"],
            json!({"hallway_id": text("Pair to delete")}),
        ),
        spec(
            "mempalace_search",
            Read,
            "Search memories from past sessions by meaning and wording. For this conversation, use what is already in context.",
            &["query"],
            json!({
                "query": text("A short question or keywords. A long text is cut to its last question, or to its end"),
                "limit": int("Most results to return (default 5)", 1, Some(100)),
                "wing": text("Only this wing"), "room": text("Only this room"),
                "source_file": text("Only this file: the full source_path from an earlier result"),
                "since": text(&format!("Only drawers filed at or after this {when}")),
                "before": text(&format!("Only drawers filed before this {when}")),
                "max_distance": number("Drop results further than this cosine distance (0 is identical, 2 is opposite)"),
                "candidate_strategy": choice("vector searches by meaning (default), lexical by words, and union by both", &["vector", "union", "lexical"]),
                "query_task": choice("What the query looks for. Searches are general", &["search"]),
                "context": text("Background of the search. It does not change the results"),
                "include_media": flag("Also find images, audio and video that were mined, by their meaning"),
            }),
        ),
        spec(
            "mempalace_check_duplicate",
            Read,
            "Check whether the palace already holds something close to this text.",
            &["content"],
            json!({
                "content": text("Text to check"),
                "threshold": number("How similar counts as a duplicate, from 0 to 1 (default 0.9)"),
            }),
        ),
        spec(
            "mempalace_add_drawer",
            Write,
            "File text word for word. Filing the same text in the same room twice keeps one copy.",
            &["wing", "room", "content"],
            json!({
                "wing": text("Wing, usually a project name"), "room": text("Room, a short topic"),
                "content": text("The exact text to keep. Do not summarise it"),
                "source_file": text("Where the text came from"),
                "added_by": text(author), "created_by": text("Same as added_by"),
                "from_agent": text("Same as added_by"),
            }),
        ),
        spec(
            CHECKPOINT,
            Write,
            "Save a session in one call: files each item that is not a duplicate, then writes a diary entry.",
            &["items"],
            json!({
                "items": list("Texts to file", json!({
                    "type": "object", "required": ["wing", "room", "content"],
                    "properties": {"wing": text("Wing"), "room": text("Room"), "content": text("The exact text")},
                })),
                "diary": json!({
                    "type": "object", "description": "Diary entry to write afterwards",
                    "properties": {
                        "agent_name": text("Your name"), "entry": text("The entry, in AAAK"),
                        "topic": text("Topic"), "wing": text("Wing to write it in"),
                    },
                }),
                "dedup_threshold": number("How similar counts as a duplicate, from 0 to 1 (default 0.9)"),
                "added_by": text(author), "created_by": text("Same as added_by"),
                "from_agent": text("Same as added_by"),
            }),
        ),
        spec(
            "mempalace_get_drawer",
            Read,
            "Fetch a drawer's full text and metadata.",
            &["drawer_id"],
            json!({"drawer_id": text("Drawer to fetch")}),
        ),
        spec(
            "mempalace_get_drawers",
            Read,
            "Fetch up to 500 drawers. A missing one is reported in its place.",
            &["drawer_ids"],
            json!({"drawer_ids": list("Drawers to fetch", json!({"type": "string"}))}),
        ),
        spec(
            "mempalace_list_drawers",
            Read,
            "List drawers a page at a time, with filters.",
            &[],
            json!({
                "wing": text("Only this wing"), "room": text("Only this room"),
                "since": text(&format!("Only drawers filed at or after this {when}")),
                "before": text(&format!("Only drawers filed before this {when}")),
                "limit": int("Drawers per page (default 20)", 1, Some(PAGE)),
                "after": text("Only drawers after this id: next_after from the page before, or an empty text for the first page. Faster than offset in a large palace, and leaves out the total"),
                "offset": int("Drawers to skip", 0, None),
                "sort": choice("By id (default), or newest first", &["storage", "recent"]),
                "include_content": flag("Return full text, not only a preview"),
            }),
        ),
        spec(
            BATCH,
            Write,
            "File up to 1000 drawers under your own ids, for programs that mine. A drawer with the same id is replaced, and unchanged text is not embedded again. A bad drawer is skipped and listed in failed, and success is then false.",
            &["drawers"],
            json!({
                "drawers": list("Drawers to file. Each is kept as one drawer, however long", drawer.clone()),
            }),
        ),
        spec(
            REPLACE,
            Delete,
            "Make the drawers of one file those you give, up to 10000. Unchanged ones are kept as they are, changed ones are updated, and the file's other drawers are deleted. A bad drawer is skipped and listed in failed, success is then false, and its old version stays.",
            &["source_file", "drawers"],
            json!({
                "source_file": text("The file's full stored path"),
                "drawers": list("All drawers of the file. Each is kept as one drawer, however long", drawer),
            }),
        ),
        spec(
            "mempalace_get_by_source",
            Read,
            "Fetch every drawer that came from one file, with its full text and metadata.",
            &["source_file"],
            json!({"source_file": text("The file's full stored path")}),
        ),
        spec(
            "mempalace_update_drawer",
            Write,
            "Change a drawer's text, wing or room. The old text is kept as a revision.",
            &["drawer_id"],
            json!({
                "drawer_id": text("Drawer to change"), "content": text("New text"),
                "wing": text("New wing"), "room": text("New room"),
            }),
        ),
        spec(
            "mempalace_delete_drawer",
            Delete,
            "Delete a drawer and its revisions for good.",
            &["drawer_id"],
            json!({"drawer_id": text("Drawer to delete")}),
        ),
        spec(
            "mempalace_delete_drawers",
            Delete,
            "Delete up to 500 drawers and their revisions for good.",
            &["drawer_ids"],
            json!({"drawer_ids": list("Drawers to delete", json!({"type": "string"}))}),
        ),
        spec(
            "mempalace_delete_by_source",
            Delete,
            "Delete every drawer that came from one file. Only counts them unless dry_run is false.",
            &["source_file"],
            json!({
                "source_file": text("The file's full stored path"),
                "dry_run": flag("Count without deleting (default true)"),
            }),
        ),
        spec(
            "mempalace_mine",
            Write,
            "File a folder of code and notes, chat transcripts, office documents, or the rows of a saved database query. What did not change is skipped.",
            &["source"],
            json!({
                "source": text("Folder to read, one transcript in convos mode, or the name of a query that the user saved in query mode"),
                "mode": choice("projects for code and notes (default), convos for chat transcripts, extract for PDF (also scanned), Word, PowerPoint, Excel, RTF and EPUB files, media for images, audio and video, query for a saved database query", &["projects", "convos", "extract", "media", "query"]),
                "extract": choice("In convos mode: one drawer per exchange (default), or general for decisions, preferences, milestones, problems and emotions", &["exchange", "general"]),
                "wing": text("Wing to file in (default: the folder's name)"),
                "agent": text("Name recorded on each drawer"),
                "limit": int("Most changed files to file (0 for all)", 0, None),
                "dry_run": flag("Report without filing"),
                "include_subagents": flag("In convos mode, also read subagent transcripts"),
                "keep_wing": flag("In convos mode, leave transcripts already filed in the wing they are in"),
                "no_gitignore": flag("Read files that .gitignore excludes"),
                "related_drawer_id": text("In media mode, the drawer that the files belong to"),
                "include_ignored": list("Paths to read even if .gitignore excludes them", json!({"type": "string"})),
                "max_chunks_per_file": int("Skip a file that would make more drawers than this (0 for no limit)", 0, None),
                "encoding": text("Encoding of text files that are not in UTF-8, UTF-16 or UTF-32, such as shift_jis or cp850 (default: found out for each file)"),
            }),
        ),
        spec(
            "mempalace_sync",
            Delete,
            "Find drawers whose project files are gone or now ignored. Only reports them unless apply is true.",
            &[],
            json!({
                "project_dir": text("Project folder to check. Needed to apply"),
                "wing": text("Only this wing"), "apply": flag("Delete what is found"),
            }),
        ),
        spec(
            "mempalace_diary_write",
            Write,
            "Write an entry in your own diary, for your later sessions.",
            &["agent_name"],
            json!({
                "agent_name": text("Your name. Each agent has its own diary"),
                "entry": text("The entry, in AAAK"), "content": text("Same as entry"),
                "topic": text("Topic (default: general)"),
                "wing": text("Wing to write in (default: your own)"),
            }),
        ),
        spec(
            "mempalace_diary_read",
            Read,
            "Read your latest diary entries.",
            &["agent_name"],
            json!({
                "agent_name": text("Your name"),
                "last_n": json!({"type": "integer", "description": "Entries to read, up to 100 (default 10)"}),
                "wing": text("Wing to read from (default: all)"),
            }),
        ),
        spec(
            "mempalace_hook_settings",
            Read,
            "Show the settings that client hooks read, or change them.",
            &[],
            json!({
                "auto_save": flag("Save conversations at all"),
                "silent_save": flag("Save in the background, and do not ask the agent to do it"),
                "desktop_toast": flag("Show a desktop notification after a save"),
            }),
        ),
        spec(
            "mempalace_memories_filed_away",
            Read,
            "Say when the last checkpoint ran and how many drawers it filed.",
            &[],
            json!({}),
        ),
        spec(
            "mempalace_reconnect",
            Read,
            "Open new database connections and drop cached facts about the tables.",
            &[],
            json!({}),
        ),
        spec(
            "mempalace_mesh_peers",
            Read,
            "Show the machines this palace syncs its logstream with, and how the last sync went.",
            &[],
            json!({}),
        ),
        spec(
            "mempalace_event_append",
            Write,
            "Add an event to the log that agents share. Events cannot be changed; correct one by adding another.",
            &["type", "stream", "room", "from_agent"],
            json!({
                "type": text("Kind of event, such as task.reply"),
                "stream": text("Stream, such as project/billing"), "room": text("Channel in the stream"),
                "topic": text("Topic"), "from_agent": text("Your name"),
                "to_agent": text("Agent it is for, or '*' for all"),
                "correlation_id": text("Id shared by a request and its replies"),
                "branch": text("Git branch"), "base_commit": text("Commit the work started from"),
                "status": choice("Status", STATUSES), "body": text("Message, up to 256 KiB"),
                "metadata": json!({"type": "object", "description": "Extra fields"}),
                "artifact_ids": list("Stored artifacts it refers to", json!({"type": "string"})),
            }),
        ),
        spec(
            "mempalace_task_create",
            Write,
            "Ask another agent to do something. Returns a line to paste to that agent. Show the task to the user first.",
            &["project", "from_agent", "to_agent", "goal", "branch", "base_commit", "done"],
            json!({
                "project": text("Project name"), "from_agent": text("Your name"),
                "to_agent": text("Agent that should do it"), "goal": text("What to do"),
                "branch": text("Git branch to work on"),
                "base_commit": text("Commit id to start from. Branch and tag names are refused"),
                "done": text("How to tell that it is done"),
            }),
        ),
        spec(
            "mempalace_event_list",
            Read,
            "List events. Newest first, or oldest first when resuming from since_event_id.",
            &[],
            with(
                event_filters(),
                json!({
                    "before_event_id": text("Only events before this one"),
                    "order": choice("Order to return them in", &["asc", "desc"]),
                    "preview": flag("Shorten long messages"),
                }),
            ),
        ),
        spec(
            "mempalace_event_wait",
            Read,
            "Wait until a matching event exists. On a timeout, call it again with the last since_event_id.",
            &[],
            with(
                event_filters(),
                json!({
                    "timeout_ms": json!({"type": "integer", "description": "Longest wait in milliseconds, up to 300000 (default 60000)"}),
                }),
            ),
        ),
        spec(
            "mempalace_event_ack",
            Write,
            "Acknowledge an event, with an optional status.",
            &["event_id", "from_agent"],
            json!({
                "event_id": text("Event to acknowledge"), "from_agent": text("Your name"),
                "status": choice("Status", STATUSES), "body": text("Message"), "topic": text("Topic"),
            }),
        ),
        spec(
            "mempalace_artifact_put",
            Write,
            "Store a patch, file, log, JSON document or note exactly as given.",
            &["kind", "content", "created_by"],
            json!({
                "kind": choice("Kind of artifact", &["patch", "file", "log", "json", "note"]),
                "content": text("The exact content, up to 4 MiB"), "created_by": text("Your name"),
                "metadata": json!({"type": "object", "description": "Extra fields"}),
            }),
        ),
        spec(
            "mempalace_artifact_get",
            Read,
            "Fetch a stored artifact.",
            &["artifact_id"],
            json!({"artifact_id": text("Artifact to fetch")}),
        ),
        spec(
            "mempalace_patch_submit",
            Write,
            "Store a patch and announce it with a patch.ready event.",
            &["content", "from_agent", "stream"],
            json!({
                "content": text("The diff, with its final newline"), "from_agent": text("Your name"),
                "stream": text("Stream to announce it in"), "room": text("Channel (default: patches)"),
                "topic": text("Topic"), "to_agent": text("Agent it is for"),
                "correlation_id": text("Task it answers"), "branch": text("Git branch"),
                "base_commit": text("Commit the diff applies to"), "body": text("Message"),
                "metadata": json!({"type": "object", "description": "Extra fields"}),
            }),
        ),
        spec(
            "rustypalace_pg_status",
            Read,
            "Show the PostgreSQL version, extensions, table and indexes behind this palace.",
            &[],
            json!({}),
        ),
    ]
});

pub fn find(name: &str) -> Option<&'static ToolSpec> {
    TOOLS.iter().find(|t| t.name == name)
}

/// Switches that widen what is read. A sloppy value must not turn them on.
const STRICT: &[&str] =
    &["include_media", "include_subagents", "include_ignored", "keep_wing", "no_gitignore"];

/// Reads a value that a client sent in another type, such as "5" or 5.0 for 5.
fn convert(kind: &str, value: &Value) -> Option<Value> {
    let text = value.as_str().map(str::trim);
    match kind {
        "integer" => match text {
            Some(text) => text.parse::<i64>().ok().map(Value::from),
            // Up to 2^53 every whole number has a float of its own.
            None => value
                .as_f64()
                .filter(|f| f.fract() == 0.0 && f.abs() <= 9_007_199_254_740_992.0)
                .map(|f| Value::from(f as i64)),
        },
        "number" => text?.parse::<f64>().ok().filter(|f| f.is_finite()).map(Value::from),
        "boolean" => match text.map(str::to_ascii_lowercase).as_deref() {
            Some("true" | "yes" | "on" | "1") => Some(true.into()),
            Some("false" | "no" | "off" | "0") => Some(false.into()),
            Some(_) => None,
            None => value.as_i64().filter(|n| matches!(n, 0 | 1)).map(|n| (n == 1).into()),
        },
        "string" => value.is_i64().then(|| value.to_string().into()),
        "array" | "object" => serde_json::from_str(text?).ok(),
        _ => None,
    }
}

/// Checks a value against a schema, for the keywords the tools use, and turns what was sent in
/// another type into the right one, unless it has to be `exact`.
fn fit(schema: &Value, value: &mut Value, path: &str, exact: bool) -> Result<()> {
    let kind = schema["type"].as_str().unwrap_or_default();
    let matches = |value: &Value| match kind {
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "number" => value.is_number(),
        "integer" => value.is_i64(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => true,
    };
    if !matches(value) {
        let converted = if exact || STRICT.contains(&path) { None } else { convert(kind, value) };
        *value = converted
            .filter(|v| matches(v))
            .with_context(|| format!("{path} must be of type {kind}"))?;
    }
    if let Some(allowed) = schema["enum"].as_array().filter(|a| !a.contains(value)) {
        let names: Vec<&str> = allowed.iter().filter_map(Value::as_str).collect();
        bail!("{path} must be one of: {}", names.join(", "));
    }
    if let Some(n) = value.as_i64() {
        if let Some(min) = schema["minimum"].as_i64().filter(|min| n < *min) {
            bail!("{path} must be at least {min}, not {n}");
        }
        if let Some(max) = schema["maximum"].as_i64().filter(|max| n > *max) {
            bail!("{path} must be at most {max}, not {n}");
        }
    }
    if let Some(items) = value.as_array_mut().filter(|_| schema["items"].is_object()) {
        for item in items {
            fit(&schema["items"], item, &format!("each item of {path}"), exact)?;
        }
    }
    let (Some(object), Some(properties)) =
        (value.as_object_mut(), schema["properties"].as_object())
    else {
        return Ok(());
    };
    for key in schema["required"].as_array().into_iter().flatten().filter_map(Value::as_str) {
        if !object.contains_key(key) {
            bail!("missing argument {key}");
        }
    }
    for (key, value) in object {
        match properties.get(key) {
            Some(s) => fit(s, value, key, exact)?,
            None if schema["additionalProperties"] == false => bail!("unknown argument {key}"),
            None => {}
        }
    }
    Ok(())
}

fn fit_call(tool: &ToolSpec, mut args: Map<String, Value>) -> Result<Map<String, Value>> {
    // Some clients send null for arguments they leave out.
    args.retain(|_, v| !v.is_null());
    let mut schema = Value::Object(tool.schema.clone());
    for (name, list) in [(BATCH, "drawers"), (REPLACE, "drawers"), (CHECKPOINT, "items")] {
        if tool.name == name {
            // It checks each drawer by itself, so that a bad one does not keep out the others.
            schema["properties"][list]["items"] = Value::Null;
        }
    }
    let mut args = Value::Object(args);
    fit(&schema, &mut args, "arguments", false)?;
    let Value::Object(args) = args else { bail!("arguments must be of type object") };
    Ok(args)
}

/// Checks one drawer of a batch. A program sent it, so a value of another type is a mistake.
pub fn check_drawer(drawer: &mut Value) -> Result<()> {
    let batch = find(BATCH).context("there is no such tool")?;
    fit(&batch.schema["properties"]["drawers"]["items"], drawer, "a drawer", true)
}

/// What is wrong with a tool's arguments, if anything. Tools that do not exist are not checked.
pub fn explain(name: &str, args: Map<String, Value>) -> Option<String> {
    fit_call(find(name)?, args).err().map(|e| format!("{e:#}"))
}

/// Checks access and arguments, then runs a tool.
pub async fn run(
    palace: &Palace,
    name: &str,
    args: Map<String, Value>,
    access: Access,
) -> Result<Value> {
    let Some(tool) = find(name) else { bail!("unknown tool {name:?}") };
    if tool.writes() && !access.write {
        bail!("this key can only read, and {name} writes");
    }
    let args = fit_call(tool, args)?;
    let _writing = tool.writes().then(|| palace.writing());
    palace.call(name, args, access).await
}

#[derive(Clone)]
pub struct Server {
    palace: Arc<Palace>,
    access: Access,
    light: bool,
}

impl Server {
    pub fn new(palace: Arc<Palace>, access: Access) -> Self {
        Self { palace, access, light: false }
    }

    /// The same palace behind three tools that take commands.
    pub fn light(self) -> Self {
        Self { light: true, ..self }
    }

    /// Access granted to this request's API key, or this server's own for stdio.
    fn access(&self, context: &RequestContext<RoleServer>) -> Access {
        let parts = context.extensions.get::<http::request::Parts>();
        parts.and_then(|p| p.extensions.get::<Access>()).copied().unwrap_or(self.access)
    }
}

impl ServerHandler for Server {
    fn get_info(&self) -> ServerConfig {
        let mut info = ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_instructions(if self.light { light::PROTOCOL } else { PROTOCOL });
        let name = if self.light { "rustypalace-light" } else { "rustypalace" };
        info.server_info = Implementation::new(name, env!("CARGO_PKG_VERSION"));
        info
    }

    async fn list_tools(
        &self,
        _: Option<PaginatedRequestParams>,
        context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        let access = self.access(&context);
        let files = |t: &ToolSpec| matches!(t.name, "mempalace_mine" | "mempalace_sync");
        let tools = if self.light { &*light::LIGHT } else { &*TOOLS };
        let tools = tools
            .iter()
            .filter(|t| (access.write || !t.writes()) && (access.files || !files(t)))
            .map(|t| {
                Tool::new(t.name, t.description, Arc::new(t.schema.clone())).with_annotations(
                    ToolAnnotations::new()
                        .read_only(t.effect == Read && t.name != "mempalace_hook_settings")
                        .destructive(t.effect == Delete)
                        .open_world(false),
                )
            });
        Ok(ListToolsResult::with_all_items(tools.collect())
            .with_ttl_ms(300_000)
            .with_cache_scope(CacheScope::Private))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let name = request.name.as_ref();
        let tools = if self.light { &*light::LIGHT } else { &*TOOLS };
        if !tools.iter().any(|t| t.name == name) {
            return Err(ErrorData::invalid_params(format!("unknown tool {name}"), None));
        }
        let access = self.access(&context);
        let args = request.arguments.unwrap_or_default();
        let call = async {
            match self.light {
                true => light::run(&self.palace, name, args, access).await,
                false => run(&self.palace, name, args, access).await,
            }
        };
        let result = tokio::select! {
            result = call => result,
            _ = context.ct.cancelled() => Err(anyhow::anyhow!("cancelled")),
        };
        let result = match result {
            Ok(value) => CallToolResult::success(vec![ContentBlock::text(value.to_string())]),
            Err(error) => {
                tracing::warn!(tool = %request.name, "{error:#}");
                let body = json!({"success": false, "error": format!("{error:#}")});
                CallToolResult::error(vec![ContentBlock::text(body.to_string())])
            }
        };
        Ok(result.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schemas_are_checked() {
        let schema = Value::Object(find("mempalace_search").unwrap().schema.clone());
        let try_args = |mut v: Value| fit(&schema, &mut v, "arguments", false).map(|()| v);
        assert!(try_args(json!({"query": "x", "limit": 3})).is_ok());
        assert!(try_args(json!({})).is_err());
        assert!(try_args(json!({"query": {}})).is_err());
        assert!(try_args(json!({"query": "x", "limit": 101})).is_err());
        assert!(try_args(json!({"query": "x", "wnig": "y"})).is_err());
        assert!(try_args(json!({"query": "x", "candidate_strategy": "magic"})).is_err());
        // Only a real `true` opens the search to other files.
        assert!(try_args(json!({"query": "x", "include_media": "true"})).is_err());
    }

    #[test]
    fn values_of_another_type_are_converted() {
        let fits = |kind: &str, value: Value| {
            let mut value = value;
            fit(&json!({"type": kind}), &mut value, "x", false).ok().map(|()| value)
        };
        for five in [json!(5), json!(5.0), json!("5"), json!(" 5 ")] {
            assert_eq!(fits("integer", five), Some(json!(5)));
        }
        for bad in [json!(5.5), json!("5.5"), json!(true), json!(""), json!(u64::MAX), json!(1e300)]
        {
            assert_eq!(fits("integer", bad), None);
        }
        assert_eq!(fits("number", json!("0.5")), Some(json!(0.5)));
        assert_eq!(fits("number", json!("NaN")), None);
        assert_eq!(fits("boolean", json!("False")), Some(json!(false)));
        assert_eq!(fits("boolean", json!(1)), Some(json!(true)));
        assert_eq!(fits("boolean", json!("perhaps")), None);
        assert_eq!(fits("string", json!(7)), Some(json!("7")));
        assert_eq!(fits("array", json!("[\"a\"]")), Some(json!(["a"])));
        assert_eq!(fits("object", json!("[1]")), None);
    }
}
