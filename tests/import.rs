//! Imports of palaces that Python MemPalace made. tests/palaces/make.py made the files. The
//! servers are stand-ins that answer as Qdrant and Milvus do.
//!
//! Like the other database tests, these need RUSTYPALACE_TEST_DSN.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::http::{HeaderMap, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use regex::Regex;
use rustypalace::config::Settings;
use rustypalace::create::Creation;
use rustypalace::embed::Embedder;
use rustypalace::graph;
use rustypalace::import::{Format, Options, Source};
use rustypalace::mcp;
use rustypalace::palace::{Access, Palace};
use rustypalace::store::Drawer;
use serde_json::{Value, json};
use tempfile::TempDir;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    settings: Settings,
}

/// Settings for the palace in a folder, or `None` when there is no database to test with.
fn settings(palace: &Path, extra: &[&str]) -> Option<Settings> {
    let Ok(dsn) = std::env::var("RUSTYPALACE_TEST_DSN") else {
        eprintln!("skipped: RUSTYPALACE_TEST_DSN is not set");
        return None;
    };
    let state = palace.join("no-state");
    let (palace, state) = (palace.to_str().unwrap(), state.to_str().unwrap());
    let args = ["test", "--dsn", &dsn, "--palace", palace, "--state-dir", state];
    Some(Cli::parse_from(args.iter().chain(extra)).settings)
}

fn unpack(name: &str) -> (TempDir, PathBuf) {
    let folder = tempfile::tempdir().unwrap();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/palaces/{name}.tar.gz"));
    let packed = flate2::read::GzDecoder::new(std::fs::File::open(packed).unwrap());
    tar::Archive::new(packed).unpack(folder.path()).unwrap();
    let palace = folder.path().join(name).join("palace");
    (folder, palace)
}

fn from(folder: &Path) -> Options {
    Options { from: Some(folder.to_owned()), ..Options::default() }
}

async fn import(settings: &Settings, options: &Options, encrypt: bool) -> (Palace, Value) {
    let creation = Creation { encrypt, ask: Box::new(|| Ok(None)) };
    let (palace, _) = Palace::create(settings, creation).await.unwrap();
    let source = Source::find(settings, options).unwrap();
    let done = palace.import(source).await.unwrap();
    (palace, done)
}

async fn drawers(palace: &Palace) -> BTreeMap<String, Drawer> {
    let ids: Vec<String> = (0..700).map(|i| format!("drawer_{i}")).collect();
    let found = palace.store.get(&ids).await.unwrap();
    found.into_iter().map(|d| (d.id.clone(), d)).collect()
}

fn text(i: usize, word: &str) -> String {
    format!("row number{i} says {word}{} about thing{}", i % 7, i * 31 % 1000)
}

fn meta(i: usize) -> Value {
    json!({"wing": format!("w{}", i % 2), "room": "r", "n": i, "third": i as f64 / 3.0,
           "even": i.is_multiple_of(2), "source_file": format!("/files/é{i}")})
}

fn count(found: usize, kept: usize, made: usize) -> Value {
    json!({"found": found, "imported": kept + made, "already_here": 0, "vectors_kept": kept,
           "vectors_made": made})
}

/// Every file of a palace except the ones SQLite makes while it reads.
fn contents(folder: &Path, into: &mut BTreeMap<PathBuf, Vec<u8>>) {
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            contents(&path, into);
        } else if !path.to_string_lossy().ends_with("-shm")
            && std::fs::metadata(&path).unwrap().len() > 0
        {
            into.insert(path.clone(), std::fs::read(&path).unwrap());
        }
    }
}

#[tokio::test]
async fn palaces_in_files_are_imported() {
    for (name, format) in
        [("chroma", "chroma"), ("sqlite_exact", "sqlite_exact"), ("milvus", "milvus lite")]
    {
        let (old, folder) = unpack(name);
        // The new palace is in the same folder, as when somebody switches.
        let Some(s) = settings(&folder, &["--embedder", "hash"]) else { return };
        let (mut before, mut after) = (BTreeMap::new(), BTreeMap::new());
        contents(old.path(), &mut before);
        let (palace, done) = import(&s, &Options::default(), false).await;
        contents(old.path(), &mut after);
        // From now on this folder stands for the palace in PostgreSQL, also without an address.
        let note = after.remove(&folder.join("rustypalace.json"));
        assert_eq!(note.is_some(), name == "chroma");
        assert!(!Settings { dsn: None, ..s.clone() }.uses_chroma());
        assert!(before == after, "{name} was changed");
        let rows = drawers(&palace).await;
        let n = rows.len();
        assert_eq!(n, if name == "chroma" { 49 } else { 30 }, "{name}");
        assert_eq!(done["format"], format);
        assert_eq!(done["collections"], json!({"mempalace_drawers": count(n, n, 0)}), "{name}");
        // Only the palace in Chroma has a file of tunnels.
        let warnings = done["warnings"].as_array().map_or(0, Vec::len);
        assert_eq!(warnings, usize::from(name != "chroma"), "{name}: {}", done["warnings"]);

        for i in [0, 5, 6, 20, 29] {
            let row = &rows[&format!("drawer_{i}")];
            let word = if i == 5 || i == 6 { "second" } else { "first" };
            assert_eq!(row.document, text(i, word), "{name}");
            assert_eq!(Value::Object(row.metadata.clone()), meta(i), "{name}");
        }
        assert!(!rows.contains_key("drawer_1"), "{name}: a deleted drawer came back");

        let (palace, again) = import(&s, &Options::default(), false).await;
        let counts = &again["collections"]["mempalace_drawers"];
        assert_eq!((&counts["already_here"], &counts["imported"]), (&json!(n), &json!(0)));
        let options = Options { replace: true, ..Options::default() };
        let (_, again) = import(&s, &options, false).await;
        assert_eq!(again["collections"]["mempalace_drawers"]["imported"], n);
        assert_eq!(drawers(&palace).await.len(), n);
    }
}

#[tokio::test]
async fn writes_that_chroma_has_only_queued_count() {
    let (_old, folder) = unpack("chroma");
    let Some(s) = settings(&folder, &["--embedder", "hash"]) else { return };
    let (palace, _) = import(&s, &Options::default(), false).await;
    let rows = drawers(&palace).await;
    assert_eq!(rows["drawer_10"].document, "queued text about ten");
    assert_eq!(rows["drawer_10"].metadata["n"], 1000);
    assert_eq!(rows["drawer_10"].metadata["even"], true);
    assert!(!rows.contains_key("drawer_11"));
    assert_eq!(rows["drawer_12"].document, text(12, "first"));
    assert_eq!(rows["drawer_12"].metadata["room"], "moved");
    assert!(!rows["drawer_12"].metadata.contains_key("n"));
    assert_eq!(rows["drawer_99"].document, "queued text about ninety nine");
}

#[tokio::test]
async fn facts_tunnels_messages_and_earlier_texts_come_along() {
    for encrypt in [false, true] {
        let (old, folder) = unpack("chroma");
        let key = old.path().join("key");
        let extra = ["--embedder", "hash", "--palace-key-file", key.to_str().unwrap()];
        let Some(s) = settings(&old.path().join("new"), &extra) else { return };
        let (palace, done) = import(&s, &from(&folder), encrypt).await;
        assert_eq!((&done["facts"]["found"], &done["facts"]["imported"]), (&json!(2), &json!(2)));
        assert_eq!(done["tunnels"], json!({"found": 2, "imported": 1, "for_other_palaces": 1}));
        assert_eq!(done["messages"], json!({"found": 2, "artifacts": 1, "imported": 2}));
        assert_eq!(done["earlier_texts"], json!({"found": 1, "imported": 1}));

        let access = Access { write: true, files: true };
        let call = async |tool: &str, args: Value| {
            mcp::run(&palace, tool, args.as_object().unwrap().clone(), access).await.unwrap()
        };
        let facts = call("mempalace_kg_query", json!({"entity": "ada o'neil"})).await;
        let now = &facts["active_facts"][0];
        assert_eq!(
            (&now["subject"], &now["object"]),
            (&json!("Ada O'Neil"), &json!("under_score 100%"))
        );
        let before = &facts["historical_facts"][0];
        assert_eq!(
            (&before["object"], &before["valid_to"]),
            (&json!("Aarhus"), &json!("2026-02-01"))
        );
        let tunnels = graph::list_tunnels(&palace.store, None).await.unwrap();
        assert_eq!(tunnels[0]["id"], "aaaa");
        assert_eq!(tunnels[0]["created_at"], "2026-01-02T03:04:05+00:00");
        let events = call("mempalace_event_list", json!({})).await;
        assert_eq!(events["events"][0]["body"], "build 1 ü");
        let artifact = events["events"][0]["artifact_ids"][0].as_str().unwrap();
        let artifact = call("mempalace_artifact_get", json!({"artifact_id": artifact})).await;
        assert!(artifact.to_string().contains("+++ b"));
        assert_eq!(drawers(&palace).await.len(), 49);

        let (_, again) = import(&s, &from(&folder), false).await;
        for part in ["facts", "tunnels", "messages", "earlier_texts"] {
            assert_eq!(again[part]["imported"], 0, "{part}");
        }
    }
}

#[tokio::test]
async fn an_import_without_tunnels_warns() {
    let (old, folder) = unpack("chroma");
    let file = folder.with_file_name("tunnels.json");
    let all = std::fs::read_to_string(&file).unwrap();
    let all: Vec<Value> = serde_json::from_str(&all).unwrap();
    let end = json!({"wing": "elsewhere", "room": "r"});
    let other = json!([{"id": "cccc", "source": end, "target": all[0]["target"]}]);
    for storage in ["postgres", "chroma"] {
        let new = old.path().join(format!("new-{storage}/palace"));
        let extra = ["--embedder", "hash", "--storage", storage];
        let Some(s) = settings(&new, &extra) else { return };
        let run = async |dry_run: bool| {
            let options = Options { dry_run, ..from(&folder) };
            let mut done = import(&s, &options, false).await.1;
            (done["tunnels"].take(), done["warnings"].take().to_string())
        };
        std::fs::write(&file, other.to_string()).unwrap();
        let (tunnels, warnings) = run(false).await;
        assert_eq!(tunnels["imported"], 0);
        assert!(warnings.contains("none of the 1 in"), "{storage}: {warnings}");

        std::fs::write(&file, "[]").unwrap();
        for dry_run in [true, false] {
            let (tunnels, warnings) = run(dry_run).await;
            assert_eq!(tunnels["found"], 0);
            assert!(warnings.contains("has none"), "{storage}: {warnings}");
        }

        std::fs::remove_file(&file).unwrap();
        let (tunnels, warnings) = run(true).await;
        assert!(tunnels.is_null() && warnings.contains("there is no"), "{storage}: {warnings}");
        let legacy = s.state_dir().join("tunnels.json");
        std::fs::create_dir_all(s.state_dir()).unwrap();
        std::fs::write(&legacy, "[]").unwrap();
        assert!(run(true).await.1.contains(legacy.to_str().unwrap()));
        std::fs::remove_file(&legacy).unwrap();

        // Tunnels that are here already are no reason to warn.
        std::fs::write(&file, json!(all).to_string()).unwrap();
        for imported in [1, 0] {
            let (tunnels, warnings) = run(false).await;
            assert_eq!(tunnels["imported"], imported, "{storage}");
            assert!(!warnings.contains("no tunnels"), "{storage}: {warnings}");
        }
    }
}

#[tokio::test]
async fn vectors_of_another_model_are_made_again() {
    let (old, folder) = unpack("sqlite_exact");
    let Some(s) = settings(&old.path().join("new"), &["--embedder", "hash"]) else { return };
    // Turn every stored vector around, so that it is not the one its text makes.
    let db = rusqlite::Connection::open(folder.join("sqlite_exact.sqlite3")).unwrap();
    let turned = |bytes: Vec<u8>| -> Vec<u8> {
        bytes.chunks(4).rev().flat_map(|b| b.iter().copied()).collect()
    };
    let rows: Vec<(i64, Vec<u8>)> = {
        let mut find = db.prepare("SELECT rowid, embedding FROM documents").unwrap();
        let rows = find.query_map([], |r| Ok((r.get(0)?, r.get(1)?))).unwrap();
        rows.map(Result::unwrap).collect()
    };
    for (row, vector) in rows {
        let args = rusqlite::params![turned(vector), row];
        db.execute("UPDATE documents SET embedding = ?1 WHERE rowid = ?2", args).unwrap();
    }
    drop(db);
    let options = Options { dry_run: true, ..from(&folder) };
    let (palace, done) = import(&s, &options, false).await;
    assert_eq!(done["collections"], json!({"mempalace_drawers": {"found": 30}}));
    assert!(drawers(&palace).await.is_empty());
    let (palace, done) = import(&s, &from(&folder), false).await;
    assert_eq!(done["collections"]["mempalace_drawers"], count(30, 0, 30));
    let args = json!({"query": text(20, "first"), "limit": 1});
    let access = Access { write: false, files: false };
    let args = args.as_object().unwrap().clone();
    let found = mcp::run(&palace, "mempalace_search", args, access).await.unwrap();
    assert_eq!(found["results"][0]["text"], text(20, "first"));
}

#[test]
fn the_folder_decides_the_format_and_the_model() {
    let (old, folder) = unpack("chroma");
    let new = old.path().join("new");
    let s = Cli::parse_from(["test", "--palace", new.to_str().unwrap()]).settings;
    let error = |options: &Options| format!("{:#}", Source::find(&s, options).err().unwrap());
    assert!(error(&Options::default()).contains("holds no palace of MemPalace"));
    let wrong = Options { format: Some(Format::Qdrant), ..from(&folder) };
    assert!(error(&wrong).contains("holds no palace in that format"));

    // Without a note the palace is from a time when there was only MiniLM.
    let model = |options: &Options| {
        let source = Source::find(&s, options).unwrap();
        source.pick_model("mempalace_drawers").map(|m| format!("{m:?}"))
    };
    assert_eq!(model(&from(&folder)).unwrap(), "Minilm");
    let note = |model: &str| {
        let note = json!({"mempalace_drawers": {"model_name": model, "dimension": 384}});
        std::fs::write(folder.join("mempalace_embedder.json"), note.to_string()).unwrap();
    };
    note("embeddinggemma");
    assert_eq!(model(&from(&folder)).unwrap(), "Gemma");
    note("nomic-embed-text");
    assert!(model(&from(&folder)).unwrap_err().to_string().contains("nomic-embed-text"));

    std::fs::write(folder.join("qdrant_backend.json"), "{}").unwrap();
    assert!(error(&from(&folder)).contains("pick one with --format"));
    let one = Options { format: Some(Format::Chroma), ..from(&folder) };
    assert!(Source::find(&s, &one).is_ok());
}

// ---------------------------------------------------------------- servers

const ROWS: usize = 600;

/// What the servers hold: the rows by id, in the order of the ids.
async fn held() -> Arc<BTreeMap<String, Value>> {
    let texts: Vec<String> = (0..ROWS).map(|i| text(i, "first")).collect();
    let vectors = Embedder::Hash.embed(texts.clone()).await.unwrap();
    let rows = texts.into_iter().zip(vectors).enumerate().map(|(i, (document, vector))| {
        let id = format!("drawer_{i}");
        (id.clone(), json!({"id": id, "document": document, "metadata": meta(i), "vector": vector}))
    });
    Arc::new(rows.collect())
}

async fn serve(app: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

async fn import_from_server(name: &str, app: Router, address: &str) {
    let folder = tempfile::tempdir().unwrap();
    let old = folder.path().join("old");
    std::fs::create_dir(&old).unwrap();
    let Some(s) = settings(&folder.path().join("new"), &["--embedder", "hash"]) else { return };
    let url = serve(app).await;
    let marker = json!({"backend": name, name: {address: url, "remote_prefix": "mempalace_ab"}});
    std::fs::write(old.join(format!("{name}_backend.json")), marker.to_string()).unwrap();
    let options = Options { key: Some("secret".into()), ..from(&old) };
    let (palace, done) = import(&s, &options, false).await;
    assert_eq!(done["collections"], json!({"mempalace_drawers": count(ROWS, ROWS, 0)}));
    let rows = drawers(&palace).await;
    for i in [0, 1, 299, ROWS - 1] {
        let row = &rows[&format!("drawer_{i}")];
        assert_eq!(row.document, text(i, "first"));
        assert_eq!(Value::Object(row.metadata.clone()), meta(i));
    }

    let wrong = Options { key: Some("wrong".into()), ..from(&old) };
    let error = palace.import(Source::find(&s, &wrong).unwrap()).await.unwrap_err();
    assert!(format!("{error:#}").contains("401"), "{error:#}");
}

fn allowed(headers: &HeaderMap, name: &str, value: &str) -> Result<(), StatusCode> {
    let given = headers.get(name).is_some_and(|v| v == value);
    given.then_some(()).ok_or(StatusCode::UNAUTHORIZED)
}

#[tokio::test]
async fn a_palace_on_qdrant_is_imported() {
    let rows = held().await;
    let scroll = async move |headers: HeaderMap, Json(body): Json<Value>| {
        allowed(&headers, "api-key", "secret")?;
        let (start, limit) =
            (body["offset"].as_u64().unwrap_or(0), body["limit"].as_u64().unwrap());
        let (start, limit) = (start as usize, limit as usize);
        let points: Vec<Value> = rows
            .values()
            .skip(start)
            .take(limit)
            .map(|r| {
                let payload = json!({"mempalace_id": r["id"], "document": r["document"],
                                     "metadata": r["metadata"]});
                json!({"id": "5b1f", "payload": payload, "vector": r["vector"]})
            })
            .collect();
        let next = (start + limit < rows.len()).then_some(start + limit);
        Ok::<_, StatusCode>(Json(json!({"result": {"points": points, "next_page_offset": next}})))
    };
    let there = async |headers: HeaderMap| {
        allowed(&headers, "api-key", "secret").map(|()| Json(json!({"result": {}})))
    };
    let app = Router::new()
        .route("/collections/mempalace_ab_mempalace_drawers", get(there))
        .route("/collections/mempalace_ab_mempalace_drawers/points/scroll", post(scroll));
    import_from_server("qdrant", app, "url").await;
}

#[tokio::test]
async fn a_palace_on_milvus_is_imported() {
    let rows = held().await;
    let answer = |data: Value| Json(json!({"code": 0, "data": data}));
    let query = async move |headers: HeaderMap, Json(body): Json<Value>| {
        allowed(&headers, "authorization", "Bearer secret")?;
        assert_eq!(body["collectionName"], "mempalace_ab_mempalace_drawers");
        let range = Regex::new(r#"^id > "([^"]*)"(?: and id <= "([^"]*)")?$"#).unwrap();
        let range = range.captures(body["filter"].as_str().unwrap()).unwrap();
        let until = range.get(2).map(|m| m.as_str());
        let inside = |id: &&String| {
            id.as_str() > &range[1] && until.is_none_or(|until| id.as_str() <= until)
        };
        let ids: Vec<&String> = rows.keys().filter(inside).collect();
        if body["outputFields"] == json!(["count(*)"]) {
            return Ok(answer(json!([{"count(*)": ids.len()}])));
        }
        // Milvus promises no order.
        let limit = body["limit"].as_u64().unwrap() as usize;
        let found: Vec<&Value> = ids.iter().rev().take(limit).map(|id| &rows[*id]).collect();
        Ok::<_, StatusCode>(answer(json!(found)))
    };
    let has = async move |headers: HeaderMap, Json(body): Json<Value>| {
        allowed(&headers, "authorization", "Bearer secret")?;
        let has = body["collectionName"] == "mempalace_ab_mempalace_drawers";
        Ok::<_, StatusCode>(answer(json!({"has": has})))
    };
    let app = Router::new()
        .route("/v2/vectordb/collections/has", post(has))
        .route("/v2/vectordb/collections/load", post(async move || answer(json!({}))))
        .route("/v2/vectordb/entities/query", post(query));
    import_from_server("milvus", app, "uri").await;
}
