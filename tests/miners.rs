//! Tests of `mine-from`, on PostgreSQL or on Chroma's files. See tests/common for where.

mod common;

use clap::Parser;
use rustypalace::backup::{self, Kind, Restore};
use rustypalace::config::Settings;
use rustypalace::create::Creation;
use rustypalace::graph;
use rustypalace::mcp;
use rustypalace::mine::feed::{self, Options};
use rustypalace::palace::{Access, Palace};
use rustypalace::store::{Change, Drawer, NewDrawer, Query};
use serde_json::{Map, Value, json};

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    settings: Settings,
}

fn settings(name: &str, extra: &[&str]) -> Option<Settings> {
    let palace = common::palace(name)?;
    let state = std::env::temp_dir().join("rustypalace-tests").to_string_lossy().into_owned();
    let args = ["test", "--embedder", "hash", "--state-dir", &state];
    let args = args.into_iter().chain(palace.iter().map(String::as_str));
    Some(Cli::parse_from(args.chain(extra.iter().copied())).settings)
}

macro_rules! palace {
    ($name:expr) => {
        match settings($name, &[]) {
            Some(s) => Palace::open(&s).await.unwrap(),
            None => return,
        }
    };
}

fn options() -> Options {
    Options { agent: "test".into(), ..Options::default() }
}

/// Sends lines under the name `wiki`.
async fn send(p: &Palace, lines: &[Value], o: Options) -> Value {
    let text: String = lines.iter().map(|line| format!("{line}\n")).collect();
    feed::mine_lines(p, "wiki", std::io::Cursor::new(text.into_bytes()), o).await.unwrap()
}

fn page(n: usize, text: &str) -> Value {
    json!({"source": format!("wiki:DOCS/{n}"), "wing": "wiki:DOCS", "text": text})
}

fn complete(sources: usize) -> Value {
    json!({"complete": {"wing": "wiki:DOCS", "sources": sources}})
}

/// A text of several drawers, each paragraph of which is different.
fn long(word: &str) -> String {
    let paragraph = |i| format!("{word} {i} ").repeat(30).trim_end().to_owned();
    (0..12).map(paragraph).collect::<Vec<_>>().join("\n\n")
}

async fn drawers(p: &Palace, source: &str) -> Vec<Drawer> {
    let mut rows = p.store.source_rows(source).await.unwrap();
    rows.sort_by_key(Drawer::chunk_index);
    rows
}

async fn count(p: &Palace) -> i64 {
    p.store.count(&Query::default()).await.unwrap()
}

fn same(out: &Value, want: Value) {
    for (key, value) in want.as_object().unwrap() {
        assert_eq!(&out[key], value, "{key} in {out:#}");
    }
}

#[tokio::test]
async fn only_what_changed_is_filed() {
    let p = palace!("miner");
    let mut first = page(1, &long("alpha"));
    first["metadata"] = json!({"trust": "low", "stars": 3});
    let pages = [first.clone(), page(2, "short"), page(3, "")];
    let look = Options { dry_run: true, ..options() };
    let seen = send(&p, &pages, look).await;
    same(&seen, json!({"documents_filed": 2, "dry_run": true}));
    assert_eq!(count(&p).await, 0);

    let done = send(&p, &pages, options()).await;
    same(&done, json!({"success": true, "documents_read": 3, "documents_filed": 2}));
    assert_eq!(done["drawers_embedded"], seen["drawers_embedded"]);
    let before = drawers(&p, "wiki:DOCS/1").await;
    assert!(before.len() > 3);
    for row in &before {
        assert_eq!((row.meta("trust"), &row.metadata["stars"]), ("low", &json!(3)));
        assert_eq!((row.meta("wing"), row.meta("room")), ("wiki:DOCS", "general"));
    }
    let again = send(&p, &pages, options()).await;
    same(&again, json!({"documents_unchanged": 3, "documents_filed": 0, "drawers_embedded": 0}));

    // A new version of the same text writes nothing, and a new label embeds nothing.
    first["version"] = "2".into();
    let done = send(&p, std::slice::from_ref(&first), options()).await;
    same(&done, json!({"documents_matched": 1, "drawers_relabelled": 0, "drawers_embedded": 0}));
    first["metadata"] = json!({"trust": "high"});
    let done = send(&p, std::slice::from_ref(&first), options()).await;
    same(&done, json!({"drawers_relabelled": before.len(), "drawers_embedded": 0}));
    let row = &drawers(&p, "wiki:DOCS/1").await[0];
    assert!(row.meta("trust") == "high" && !row.metadata.contains_key("stars"));

    // More text at the end leaves the drawers before it alone. One that was moved stays there.
    let mut moved = before[1].clone();
    moved.metadata.insert("room".into(), "chosen".into());
    p.store.set_metadata(&[moved]).await.unwrap();
    first["text"] = format!("{}\n\n{}", long("alpha"), long("omega")).into();
    let done = send(&p, &[first.clone()], options()).await;
    same(&done, json!({"documents_filed": 1, "success": true}));
    let after = drawers(&p, "wiki:DOCS/1").await;
    assert_eq!(after[0].id, before[0].id);
    assert_eq!((&after[1].id, after[1].meta("room")), (&before[1].id, "chosen"));
    assert!(after.last().unwrap().document.contains("omega 11"));
    assert!(done["drawers_embedded"].as_u64().unwrap() <= after.len() as u64 - 3);

    // Text above it moves everything down, and what is still a drawer keeps its vector and id.
    first["text"] = "tiny".into();
    send(&p, &[first.clone()], options()).await;
    assert_eq!(drawers(&p, "wiki:DOCS/1").await.len(), 1);
    first["text"] = json!("class Cart {}\n");
    first["source"] = "repo://shop/src/Cart.cs".into();
    send(&p, &[first.clone()], options()).await;
    assert_eq!(drawers(&p, "repo://shop/src/Cart.cs").await[0].document, "class Cart {}");

    // A drawer that somebody deleted comes back.
    let id = drawers(&p, "wiki:DOCS/2").await[0].id.clone();
    p.store.delete(&[id]).await.unwrap();
    same(&send(&p, &pages[1..2], options()).await, json!({"drawers_embedded": 1}));
    let gone = send(&p, &[json!({"source": "wiki:DOCS/2", "gone": true})], options()).await;
    same(&gone, json!({"documents_gone": 1, "drawers_deleted": 1, "success": true}));
    assert!(drawers(&p, "wiki:DOCS/2").await.is_empty());
}

#[tokio::test]
async fn null_bytes_do_not_get_in() {
    let p = palace!("miner-nulls");
    let text = "Die Straße bleibt bis Freitag gesperrt.";
    let garbled: String = text.encode_utf16().flat_map(u16::to_le_bytes).map(char::from).collect();
    let lines = [page(1, &garbled), page(2, "one\0two")];
    same(&send(&p, &lines, options()).await, json!({"documents_filed": 2}));
    assert_eq!(drawers(&p, "wiki:DOCS/1").await[0].document, text);
    assert_eq!(drawers(&p, "wiki:DOCS/2").await[0].document, "onetwo");
}

#[tokio::test]
async fn a_listing_cut_short_removes_nothing() {
    let p = palace!("miner-complete");
    let pages: Vec<Value> = (0..40).map(|n| page(n, &format!("page {n}"))).collect();
    let other = json!({"wing": "wiki:DOCS", "room": "r", "source_file": "by hand"});
    let other = other.as_object().unwrap().clone();
    let row = NewDrawer { id: "other".into(), document: "a note".into(), metadata: other };
    p.file(vec![row], Change::default()).await.unwrap();
    let all = [pages.clone(), vec![complete(40)]].concat();
    let done = send(&p, &all, options()).await;
    same(&done, json!({"success": true, "documents_filed": 40}));
    same(&done["completed"][0], json!({"removed": 0, "not_from_this_miner": 1}));

    let kept = |out: &Value, why: &str| {
        assert_eq!(out["success"], false);
        let skipped = out["completed"][0]["skipped"].as_str().unwrap();
        assert!(skipped.contains(why), "{skipped}");
    };
    // It stopped early: the end never came, the number is another, or it counted its own lines.
    same(&send(&p, &pages[..5], options()).await, json!({"documents_gone": 0}));
    let short = [&pages[..30], &[complete(40)]].concat();
    kept(&send(&p, &short, options()).await, "30 documents were listed, and not 40");
    let short = [&pages[..5], &[complete(5)]].concat();
    kept(&send(&p, &short, options()).await, "35 of 40");
    kept(&send(&p, &[complete(0)], options()).await, "empty");
    let bad = json!({"source": "wiki:DOCS/39", "wing": "wiki:DOCS", "text": "x", "oops": 1});
    let broken = [&pages[..39], &[bad, complete(39)]].concat();
    kept(&send(&p, &broken, options()).await, "could not be used");
    assert_eq!(count(&p).await, 41);

    // Unchanged documents can be listed without their text.
    let seen = |n: usize| json!({"source": format!("wiki:DOCS/{n}"), "wing": "wiki:DOCS"});
    let mut list: Vec<Value> = (2..40).map(seen).collect();
    list.push(complete(38));
    let done = send(&p, &list, options()).await;
    same(&done, json!({"success": true, "documents_unchanged": 38, "documents_gone": 2}));
    assert_eq!(count(&p).await, 39);
    let done = send(&p, &short, Options { delete_many: true, ..options() }).await;
    same(&done, json!({"success": true, "documents_gone": 35}));
    assert_eq!(count(&p).await, 6, "five pages and the note of somebody else");
    let done = send(&p, &[seen(99)], options()).await;
    same(&done, json!({"success": false, "lines_failed": 1}));
}

/// Files a text as a miner of somebody's own does, with other cuts and ids.
async fn file_elsewhere(p: &Palace, source: &str, parts: &[&str]) {
    let row = |(i, text): (usize, &&str)| {
        let meta = json!({"wing": "wiki:DOCS", "room": "pages", "source_file": source,
            "chunk_index": i, "filed_at": "2026-01-01T00:00:00", "note": "kept"});
        let metadata: Map<String, Value> = meta.as_object().unwrap().clone();
        let id = format!("drawer_wiki:DOCS_pages_{source}{i}");
        NewDrawer { id, document: text.trim().to_owned(), metadata }
    };
    let rows = parts.iter().enumerate().map(row).collect();
    p.file(rows, Change::default()).await.unwrap();
}

#[tokio::test]
async fn drawers_that_are_there_already_are_recognised() {
    let p = palace!("miner-existing");
    // The names are only in what is there already, in two wings.
    let text = "Ada Lovelace met Grace Hopper. Later Ada Lovelace wrote to Grace Hopper. ";
    let parts: Vec<String> = (0..4).map(|i| format!("{text}Letter {i}. ").repeat(4)).collect();
    let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
    let whole = parts.join("\r\n\r\n");
    file_elsewhere(&p, "wiki:DOCS/1", &parts).await;
    file_elsewhere(&p, "wiki:DOCS/2", &parts).await;
    file_elsewhere(&p, "wiki:DOCS/3", &parts[..3]).await;
    let before = drawers(&p, "wiki:DOCS/1").await;

    let mut labelled = page(2, &whole);
    labelled["metadata"] = json!({"trust": "low"});
    let done = send(&p, &[page(1, &whole), labelled, page(3, &whole)], options()).await;
    same(&done, json!({"documents_matched": 2, "documents_filed": 1, "drawers_deleted": 0}));
    assert_eq!(done["drawers_relabelled"], 4, "only those of the page with a label");
    let after = drawers(&p, "wiki:DOCS/1").await;
    assert_eq!(after.len(), 4);
    for (a, b) in before.iter().zip(&after) {
        assert_eq!((&a.id, &a.document, &a.metadata), (&b.id, &b.document, &b.metadata));
    }
    for row in drawers(&p, "wiki:DOCS/2").await {
        assert_eq!((row.meta("trust"), row.meta("note")), ("low", "kept"));
    }
    // Only what was added since is filed.
    let third = drawers(&p, "wiki:DOCS/3").await;
    assert_eq!(third[..3].iter().filter(|d| d.meta("note") == "kept").count(), 3);
    assert!(third[3..].iter().all(|d| d.document.contains("Letter 3")));
    assert_eq!(done["drawers_embedded"], third.len() - 3);

    // Their names link this wing with another that the miner fills.
    let other: Vec<Value> = (0..4)
        .map(|n| json!({"source": format!("chat:{n}"), "wing": "chats", "text": text}))
        .collect();
    let done = send(&p, &other, options()).await;
    assert!(done["entity_tunnels"].as_u64().unwrap() > 0, "{done:#}");
    let tunnels = graph::list_tunnels(&p.store, Some("wiki:DOCS")).await.unwrap();
    assert!(tunnels.iter().any(|t| t.to_string().contains("chats")), "{tunnels:?}");
    let again = send(&p, &[page(1, &whole), page(3, &whole)], options()).await;
    same(&again, json!({"documents_unchanged": 2}));

    // An edit in the middle cuts the page anew, and repeats no text that is a drawer already.
    let edited = whole.replacen("Letter 1", "Postcard", 1);
    let done = send(&p, &[page(1, &edited)], options()).await;
    same(&done, json!({"documents_filed": 1, "success": true}));
    let after = drawers(&p, "wiki:DOCS/1").await;
    assert!(after.iter().any(|d| d.document.contains("Postcard")));
    assert!(after.iter().all(|d| d.meta("ingest_mode") == "miner"));
}

#[tokio::test]
async fn a_checkpoint_is_handed_back() {
    let p = palace!("miner-checkpoint");
    let script = |lines: &str| -> Vec<String> {
        let echo =
            r#"printf '{"source":"at","wing":"w","text":"%s"}\n' "$RUSTYPALACE_CHECKPOINT-""#;
        vec!["sh".into(), "-c".into(), format!("{echo}; {lines}")]
    };
    let run = |lines: &str, o: Options| {
        let (p, command) = (&p, script(lines));
        async move { feed::mine(p, "feed", &command, o).await.unwrap() }
    };
    let started = async || drawers(&p, "at").await[0].document.clone();
    let done = run(r#"echo '{"checkpoint":"one"}'"#, options()).await;
    same(&done, json!({"success": true, "checkpoint": "one"}));
    assert_eq!(started().await, "-");

    // Nothing after a line that failed counts as done, and neither does a miner that failed.
    let bad = r#"echo 'log'; echo '{"checkpoint":"two"}'; exit 3"#;
    let done = run(bad, options()).await;
    same(&done, json!({"success": false, "checkpoint": "one", "lines_failed": 1}));
    assert!(done["miner_failed"].as_str().unwrap().contains('3'));
    assert_eq!(started().await, "one-");
    run("true", Options { from_start: true, ..options() }).await;
    assert_eq!(started().await, "-");

    // A limit stops a miner that would go on.
    let endless = "while true; do echo; sleep 0.1; done";
    let done = run(endless, Options { limit: 1, ..options() }).await;
    same(&done, json!({"success": true, "documents_read": 1}));
}

#[tokio::test]
async fn a_backup_knows_what_was_mined() {
    let backups = tempfile::tempdir().unwrap();
    let root = backups.path().to_str().unwrap();
    let Some(s) = settings("miner-backup", &["--backup-dir", root]) else { return };
    let p = Palace::open(&s).await.unwrap();
    let place = json!({"checkpoint": "one"});
    send(&p, &[page(1, "one"), page(2, "two"), place], options()).await;
    let made = backup::make(&p.store, Kind::Manual, None).await.unwrap();
    send(&p, &[page(1, "three"), json!({"checkpoint": "two"})], options()).await;
    let force = Restore { force: true, backup: false };
    let path = std::path::Path::new(made["path"].as_str().unwrap());
    backup::restore(&s, path, &force).await.unwrap();
    drop(p);
    let p = Palace::open(&s).await.unwrap();
    let done = send(&p, &[page(1, "one"), page(2, "two")], options()).await;
    same(&done, json!({"documents_unchanged": 2, "checkpoint": "one"}));
}

/// Each update copies the whole index, which takes minutes in a large palace.
#[tokio::test(flavor = "multi_thread")]
async fn the_index_of_chroma_is_updated_when_the_miner_ends() {
    use tokio::io::AsyncWriteExt;
    if !common::on_chroma() {
        return;
    }
    let s = settings("miner-index", &[]).unwrap();
    let p = std::sync::Arc::new(Palace::open(&s).await.unwrap());
    let has_index = || {
        let files = std::fs::read_dir(s.palace_path()).unwrap();
        files.flatten().any(|f| f.path().join("data_level0.bin").is_file())
    };
    let (mut miner, lines) = tokio::io::duplex(1 << 16);
    let run = {
        let p = p.clone();
        tokio::spawn(async move { feed::mine_lines(&p, "wiki", lines, options()).await.unwrap() })
    };
    for n in 0..1_200 {
        miner.write_all(format!("{}\n", page(n, &format!("page {n}"))).as_bytes()).await.unwrap();
    }
    miner.write_all(b"{\"checkpoint\":\"1\"}\n").await.unwrap();
    while p.store.setting("miner:wiki").await.unwrap().is_none_or(|v| v["checkpoint"].is_null()) {
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    // Another program that writes now leaves the index alone too.
    let other = Palace::open(&s).await.unwrap();
    file_elsewhere(&other, "elsewhere", &["a note"]).await;
    assert!(!has_index());
    drop(miner);
    assert_eq!(run.await.unwrap()["documents_filed"], 1_200);
    assert!(has_index());
}

#[tokio::test]
async fn an_encrypted_palace_hides_what_a_miner_says() {
    if common::on_chroma() {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let key = folder.path().join("palace.key");
    let arg = key.to_str().unwrap();
    let Some(s) = settings("miner-sealed", &["--palace-key-file", arg]) else { return };
    let creation = Creation { encrypt: true, ask: Box::new(|| Ok(None)) };
    let (p, _) = Palace::create(&s, creation).await.unwrap();
    let text = "Ada Lovelace met Grace Hopper. Later Ada Lovelace wrote to Grace Hopper.";
    file_elsewhere(&p, "wiki:DOCS/1", &[text]).await;
    let mut line = page(1, text);
    line["metadata"] = json!({"trust": "zanzibar"});
    same(&send(&p, std::slice::from_ref(&line), options()).await, json!({"documents_matched": 1}));
    same(&send(&p, &[line], options()).await, json!({"documents_unchanged": 1}));
    assert_eq!(drawers(&p, "wiki:DOCS/1").await[0].meta("trust"), "zanzibar");
    let sql = "SELECT to_jsonb(d)::text FROM rustypalace.documents d WHERE palace = $1";
    let conn = p.store.conn().await.unwrap();
    let row: String = conn.query_one(sql, &[&p.store.palace_key]).await.unwrap().get(0);
    assert!(!row.contains("zanzibar") && !row.contains("Ada"), "{row}");
}

/// Tunnels for drawers that a program sent over MCP, which list no names.
#[tokio::test]
async fn names_in_sent_drawers_link_wings() {
    let p = palace!("sent-names");
    let access = Access { write: true, files: false };
    let file = async |wing: &str, text: &str| {
        let drawer = |i| {
            json!({"drawer_id": format!("{wing}-{i}"), "wing": wing, "room": "pages",
                "content": format!("{text} Letter {i}."), "source_file": format!("{wing}/{i}")})
        };
        let args = json!({"drawers": (0..4).map(drawer).collect::<Vec<_>>()});
        let args = args.as_object().unwrap().clone();
        let done = mcp::run(&p, "mempalace_batch_upsert", args, access).await.unwrap();
        assert_eq!(done["success"], true, "{done:#}");
    };
    let linked = async |wing: &str| graph::list_tunnels(&p.store, Some(wing)).await.unwrap();
    let text = "Lovelace met Hopper. Later Lovelace wrote to Hopper.";
    file("wiki:One", text).await;
    file("-two", text).await;
    file("three", "nobody is named here").await;
    graph::create_tunnel(&p.store, end("three"), end("-two"), "by hand").await.unwrap();

    let done = p.refresh_tunnels(false).await.unwrap();
    same(&done, json!({"wings": 3, "wings_changed": 3, "shared_names": 2, "entity_tunnels": 2}));
    let found = linked("wiki:One").await;
    assert_eq!(found.len(), 2);
    assert!(found.iter().all(|t| t["kind"] == "entity" && t.to_string().contains("-two")));
    assert_eq!(drawers(&p, "wiki:One/1").await[0].meta("entities"), "", "drawers stay as they are");

    let args = json!({"limit": 1}).as_object().unwrap().clone();
    let first = mcp::run(&p, "mempalace_list_tunnels", args, access).await.unwrap();
    assert_eq!((first.as_array().unwrap().len(), &first[0]["label"]), (1, &json!("by hand")));

    // What did not change is not read again, and its tunnels stay.
    let again = p.refresh_tunnels(false).await.unwrap();
    same(&again, json!({"wings_changed": 0, "entity_tunnels": 2}));
    assert_eq!(linked("wiki:One").await, found);
    same(&p.refresh_tunnels(true).await.unwrap(), json!({"wings_changed": 3}));

    // The same number of drawers with another text, and a wing that is gone.
    file("-two", "all names were taken out").await;
    let gone: Vec<String> = (0..4).map(|i| format!("three-{i}")).collect();
    p.store.delete(&gone).await.unwrap();
    let done = p.refresh_tunnels(false).await.unwrap();
    same(&done, json!({"wings": 2, "wings_changed": 2, "entity_tunnels": 0}));
    assert!(linked("wiki:One").await.is_empty());
    assert_eq!(linked("-two").await[0]["label"], "by hand");
}

fn end(wing: &str) -> graph::End<'_> {
    graph::End { wing, room: "pages", drawer: None }
}

/// Names that a drawer lists count once, also where the database cannot read them.
#[tokio::test]
async fn listed_names_of_an_encrypted_palace_count_once() {
    let keys = tempfile::tempdir().unwrap();
    let key = keys.path().join("key");
    let Some(s) = settings("sealed-names", &["--palace-key-file", key.to_str().unwrap()]) else {
        return;
    };
    if s.uses_chroma() {
        return;
    }
    let creation = Creation { encrypt: true, ask: Box::new(|| Ok(None)) };
    let (p, _) = Palace::create(&s, creation).await.unwrap();
    let text = "Lovelace met Hopper. Later Lovelace wrote to Hopper.";
    let row = |i: usize| {
        let mut metadata = json!({"wing": "w", "room": "r"});
        if i < 3 {
            metadata["entities"] = "Hopper;Lovelace".into();
        }
        let metadata = metadata.as_object().unwrap().clone();
        NewDrawer { id: i.to_string(), document: format!("{text} {i}"), metadata }
    };
    p.file((0..5).map(row).collect(), Change::default()).await.unwrap();
    p.refresh_tunnels(false).await.unwrap();
    let found = graph::list_hallways(&p.store, Some("w"), 10, 0).await.unwrap();
    same(&found["hallways"][0], json!({"entity_a": "Hopper", "co_occurrence_count": 5}));
}
