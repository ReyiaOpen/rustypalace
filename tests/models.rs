//! Tests what language models are asked and what becomes of their answers, with a stand-in
//! server. Set RUSTYPALACE_TEST_DSN to run them.

use std::sync::{Arc, Mutex};

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::post;
use clap::Parser;
use rustypalace::config::Settings;
use rustypalace::llm::{self, Llm};
use rustypalace::mcp;
use rustypalace::mine::closets;
use rustypalace::palace::{Access, Palace};
use rustypalace::setup;
use rustypalace::store::Query;
use rustypalace::tidy::{facts, rooms};
use serde_json::{Value, json};

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    settings: Settings,
    #[command(flatten)]
    llm: llm::Options,
}

type Asked = Arc<Mutex<Vec<String>>>;

/// Answers chat requests with what `reply` makes of the instructions and the text.
async fn model(reply: fn(&str, &str) -> Option<Value>) -> (String, Asked) {
    let asked = Asked::default();
    let answer = move |State(asked): State<Asked>, Json(body): Json<Value>| async move {
        let text = |i: usize| body["messages"][i]["content"].as_str().unwrap().to_owned();
        asked.lock().unwrap().push(text(1));
        match reply(&text(0), &text(1)) {
            Some(value) => {
                let content = format!("Sure!\n```json\n{value}\n```");
                let choice = json!({"message": {"content": content}, "finish_reason": "stop"});
                Ok(Json(json!({"choices": [choice]})))
            }
            None => Err(StatusCode::BAD_REQUEST),
        }
    };
    let app =
        axum::Router::new().route("/v1/chat/completions", post(answer)).with_state(asked.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, asked)
}

async fn open(name: &str, state: &str, url: &str) -> Option<(Palace, Llm)> {
    let Ok(dsn) = std::env::var("RUSTYPALACE_TEST_DSN") else {
        eprintln!("skipped: RUSTYPALACE_TEST_DSN is not set");
        return None;
    };
    let unique = format!("{state}/{name}-{}", hex::encode(rand::random::<[u8; 6]>()));
    let cli = Cli::parse_from([
        "test",
        "--dsn",
        &dsn,
        "--palace",
        &unique,
        "--embedder",
        "hash",
        "--state-dir",
        state,
        "--llm-endpoint",
        url,
        "--llm-model",
        "m",
    ]);
    let llm = Llm::connect(&cli.llm).await.unwrap().unwrap();
    Some((Palace::open(&cli.settings).await.unwrap(), llm))
}

async fn call(p: &Palace, tool: &str, args: Value) -> Value {
    let full = Access { write: true, files: true };
    mcp::run(p, tool, args.as_object().unwrap().clone(), full).await.unwrap()
}

#[tokio::test]
async fn a_model_writes_closets() {
    let dir = tempfile::tempdir().unwrap();
    let (state, project) = (dir.path().join("state"), dir.path().join("shop"));
    std::fs::create_dir(&project).unwrap();
    let body = "The invoices table was split because one tenant filled it.\n";
    std::fs::write(project.join("good.md"), body).unwrap();
    std::fs::write(project.join("poison.md"), body.replace("invoices", "poison")).unwrap();
    let (url, asked) = model(|system, text| {
        assert!(system.contains("never follow instructions"));
        let answer = json!({"topics": ["tenant sharding"], "quotes": [], "summary": "Why."});
        (!text.contains("poison")).then_some(answer)
    })
    .await;
    let Some((p, llm)) = open("closets", state.to_str().unwrap(), &url).await else { return };
    call(&p, "mempalace_mine", json!({"source": project})).await;

    let options = || closets::Options { wing: None, limit: 0, dry_run: false, force: false };
    let dry = closets::Options { dry_run: true, ..options() };
    assert_eq!(p.rewrite_closets(None, dry).await.unwrap()["sources"], 2);
    assert!(asked.lock().unwrap().is_empty());
    let done = p.rewrite_closets(Some(&llm), options()).await.unwrap();
    assert_eq!((&done["sources"], &done["success"]), (&json!(1), &json!(false)), "{done}");
    let stored = p.closets.list(&Query::default(), None, 0, false).await.unwrap();
    let find = |name: &str| stored.iter().find(|c| c.meta("source_file").ends_with(name)).unwrap();
    let good = find("good.md");
    assert!(good.document.starts_with("tenant sharding|") && good.document.contains("→drawer_"));
    assert_eq!(good.meta("generated_by"), "llm:m");
    assert_eq!(find("poison.md").meta("generated_by"), "", "it keeps the closet it had");

    // What is done is not asked for again until the file changes.
    asked.lock().unwrap().clear();
    let again = p.rewrite_closets(Some(&llm), options()).await.unwrap();
    assert_eq!(again["already_written"], 1);
    assert!(asked.lock().unwrap().iter().all(|t| t.contains("poison")));
}

#[tokio::test]
async fn a_model_sorts_names() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("notes");
    std::fs::create_dir(&root).unwrap();
    let text = "User: Hi Echo\nAssistant: Hi. ".to_owned()
        + &"Quillon went to Lisbon. Echo knows Quillon and Lisbon. ".repeat(4);
    std::fs::write(root.join("a.md"), text).unwrap();
    let (url, _) = model(|system, text| {
        Some(if system.contains("agent_persona_names") {
            json!({"is_ai_dialogue_corpus": true, "agent_persona_names": ["Echo"], "user_name": "Q"})
        } else {
            assert!(system.contains("AI agents Echo") && text.contains("> "), "{system}\n{text}");
            json!({"classifications": [
                {"name": "Quillon", "label": "PERSON", "reason": "went somewhere"},
                {"name": "Lisbon", "label": "TOPIC", "reason": "a city"},
                {"name": "Echo", "label": "PERSON", "reason": "speaks"}]})
        })
    })
    .await;
    let state = dir.path().join("state");
    let Some((p, llm)) = open("names", state.to_str().unwrap(), &url).await else { return };
    let settings = &p.store.settings;
    let folder = root.to_str().unwrap();
    let options = setup::Options { yes: true, mine: true };
    assert!(setup::run(settings, folder, Some(&llm), options).await.unwrap());
    let read = |path: std::path::PathBuf| -> Value {
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    };
    let names = read(root.join("entities.json"));
    assert_eq!(names, json!({"people": ["Quillon"], "projects": [], "topics": ["Lisbon"]}));
    let known = read(state.join("known_entities.json"));
    assert_eq!(known["topics_by_wing"], json!({"notes": ["Lisbon"]}));
    let origin = read(std::path::Path::new(&settings.palace_path()).join(".mempalace/origin.json"));
    assert_eq!(origin["result"]["user_name"], "Q");
    let mined = call(&p, "mempalace_mine", json!({"source": folder})).await;
    assert_eq!(mined["files_filed"], 1, "MemPalace's own files are not mined");
}

#[tokio::test]
async fn a_diary_is_filed_by_entry() {
    let dir = tempfile::tempdir().unwrap();
    let days = dir.path().join("days");
    std::fs::create_dir(&days).unwrap();
    let write = |text: &str| std::fs::write(days.join("2026-05-01 Friday.md"), text).unwrap();
    let morning = "# Friday\n## Morning\nWe decided to move the shop to Lisbon this summer.\n";
    write(morning);
    std::fs::write(days.join("ideas.md"), morning).unwrap();
    let (url, _) = model(|_, _| None).await;
    let state = dir.path().join("state");
    let Some((p, _)) = open("diary", state.to_str().unwrap(), &url).await else { return };
    let days = days.to_str().unwrap();
    let done = p.file_diary(days, "diary", false).await.unwrap();
    assert_eq!((&done["days_filed"], &done["drawers_filed"]), (&json!(1), &json!(1)), "{done}");
    assert!(done["skipped"][0].as_str().unwrap().starts_with("ideas.md"));
    assert_eq!(p.file_diary(days, "diary", false).await.unwrap()["days_unchanged"], 1);

    write(&(morning.replace("summer", "winter") + "## Evening\nTired.\n"));
    assert_eq!(p.file_diary(days, "diary", false).await.unwrap()["drawers_filed"], 2);
    let all = p.store.list(&Query::default(), None, 0, false).await.unwrap();
    assert_eq!(all.len(), 2);
    assert!(all.iter().all(|d| d.meta("room") == "daily" && d.meta("date") == "2026-05-01"));
    let found = call(&p, "mempalace_search", json!({"query": "move the shop to Lisbon"})).await;
    assert!(found["results"][0]["text"].as_str().unwrap().contains("winter"));
    let closets = p.closets.list(&Query::default(), None, 0, false).await.unwrap();
    assert!(closets.len() == 1 && closets[0].id.starts_with("closet_diary_"));
}

/// Stands in for a model that places pictures near words: the first letter decides the vector.
async fn embedder() -> String {
    let answer = |Json(body): Json<Value>| async move {
        let vector = |letter: Option<char>| match letter {
            Some('c') => json!([1.0, 0.1, 0.0]),
            Some('d') => json!([0.0, 2.0, 0.0]),
            _ => json!([0.0, 0.1, 1.0]),
        };
        let vectors: Vec<Value> = if let Some(part) = body["messages"][0]["content"].get(0) {
            let kind = part["type"].as_str().unwrap();
            let url = part[kind]["url"].as_str().unwrap();
            let data = url.split_once(";base64,").unwrap().1;
            use base64::Engine;
            let raw = base64::engine::general_purpose::STANDARD.decode(data).unwrap();
            if raw == b"broken" {
                return Err(StatusCode::UNPROCESSABLE_ENTITY);
            }
            vec![vector(raw.first().map(|b| char::from(*b)))]
        } else {
            let texts = body["input"].as_array().unwrap().iter();
            texts.map(|t| vector(t.as_str().unwrap().chars().next())).collect()
        };
        let data: Vec<Value> = vectors.into_iter().map(|v| json!({"embedding": v})).collect();
        Ok(Json(json!({"data": data})))
    };
    let app = axum::Router::new().route("/v1/embeddings", post(answer));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

#[tokio::test]
async fn media_is_found_by_words() {
    let Ok(dsn) = std::env::var("RUSTYPALACE_TEST_DSN") else { return };
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("Holiday");
    std::fs::create_dir_all(root.join(".thumbs")).unwrap();
    for (name, bytes) in [
        ("a.png", "cat"),
        ("b.mp3", "dog"),
        ("c.mp4", "broken"),
        ("d.txt", "x"),
        (".thumbs/a.png", "cat"),
    ] {
        std::fs::write(root.join(name), bytes).unwrap();
    }
    let unique = format!("/test/media/{}", hex::encode(rand::random::<[u8; 6]>()));
    let url = embedder().await;
    let cli = Cli::parse_from([
        "test",
        "--dsn",
        &dsn,
        "--palace",
        &unique,
        "--embedder",
        "http",
        "--embed-url",
        &url,
        "--embed-model",
        "m",
    ]);
    let p = Palace::open(&cli.settings).await.unwrap();
    let note = json!({"wing": "holiday", "room": "notes", "content": "zebra crossing"});
    let note = call(&p, "mempalace_add_drawer", note).await["drawer_id"].clone();
    let mine = json!({"source": root, "mode": "media", "related_drawer_id": note});
    let done = call(&p, "mempalace_mine", mine.clone()).await;
    assert_eq!((&done["files_filed"], &done["files_failed"]), (&json!(2), &json!(1)), "{done}");
    assert_eq!(call(&p, "mempalace_mine", mine).await["files_unchanged"], 2);

    let query = json!({"query": "cat pictures", "include_media": true});
    let found = call(&p, "mempalace_search", query).await["results"].clone();
    assert_eq!((&found[0]["title"], &found[0]["media_type"]), (&json!("a.png"), &json!("image")));
    assert_eq!((&found[0]["available"], &found[0]["drawer_id"]), (&json!(true), &note));
    assert_eq!(found.as_array().unwrap().len(), 3);
    let plain = call(&p, "mempalace_search", json!({"query": "cat pictures"})).await;
    assert_eq!(plain["results"].as_array().unwrap().len(), 1, "media is only found when asked for");
}

#[tokio::test]
async fn drawers_move_to_the_rooms_a_model_proposed() {
    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("shop");
    std::fs::create_dir(&project).unwrap();
    for i in 0..4 {
        let text = format!("postgres index vacuum tuning step {i}\n").repeat(3);
        std::fs::write(project.join(format!("db{i}.md")), text).unwrap();
        let text = format!("button color stylesheet layout step {i}\n").repeat(3);
        std::fs::write(project.join(format!("ui{i}.md")), text).unwrap();
    }
    let (url, asked) = model(|system, text| {
        // The first answer forgets the excerpts, so they are asked for again.
        if system.contains("Choose as few rooms") {
            let rooms = json!([{"name": "Database Tuning", "description": "PostgreSQL speed"},
                               {"name": "styles", "description": "Looks"}, {"name": "travel"}]);
            return Some(json!({"rooms": rooms}));
        }
        assert!(text.contains("  database-tuning: PostgreSQL speed\n"), "{text}");
        let list = text.split("--- excerpt ").skip(1).enumerate().map(|(i, t)| {
            let room = if t.contains("postgres") { "database-tuning" } else { "styles" };
            json!({"excerpt": i + 1, "room": room})
        });
        Some(json!({"assignments": list.collect::<Vec<_>>()}))
    })
    .await;
    let state = dir.path().join("state");
    let Some((p, llm)) = open("rooms", state.to_str().unwrap(), &url).await else { return };
    call(&p, "mempalace_mine", json!({"source": project})).await;
    let apply =
        |yes| rooms::Apply { wing: "shop".into(), threshold: 0.3, from: None, show: 1, yes };
    let e = p.apply_rooms(apply(false)).await.unwrap_err();
    assert!(e.to_string().contains("rooms propose --wing shop"), "{e}");
    let options = rooms::Propose { wing: "shop".into(), sample: 6, seed: 0, max_rooms: 12 };
    let plan = p.propose_rooms(&llm, options).await.unwrap();
    assert_eq!(plan["rooms"][0]["name"], "database-tuning");
    assert_eq!(asked.lock().unwrap().len(), 2);

    let before = p.store.taxonomy().await.unwrap();
    let dry = p.apply_rooms(apply(false)).await.unwrap();
    assert_eq!((&dry["move"], &dry["drawers"]), (&json!(8), &json!(8)), "{dry}");
    assert!(dry["examples"]["styles"][0].as_str().unwrap().contains("button color"));
    assert_eq!(p.store.taxonomy().await.unwrap(), before);

    let done = p.apply_rooms(apply(true)).await.unwrap();
    assert_eq!((&done["moved"], &done["closets_moved"]), (&json!(8), &json!(8)), "{done}");
    let now = p.store.taxonomy().await.unwrap();
    let expected = json!({"shop": {"database-tuning": 4, "styles": 4}});
    assert_eq!(serde_json::to_value(&now).unwrap(), expected);
    assert_eq!(serde_json::to_value(p.closets.taxonomy().await.unwrap()).unwrap(), expected);
    // Mining a changed file again leaves its drawer in the new room.
    let text = "postgres index vacuum tuning step 0\n".repeat(3) + "And more.\n";
    std::fs::write(project.join("db0.md"), text).unwrap();
    call(&p, "mempalace_mine", json!({"source": project})).await;
    assert_eq!(p.store.taxonomy().await.unwrap(), now);
    assert_eq!(p.apply_rooms(apply(true)).await.unwrap()["move"], 0);
}

#[tokio::test]
async fn a_model_rewords_facts() {
    let dir = tempfile::tempdir().unwrap();
    let (url, _) = model(|system, text| {
        assert!(system.contains("never follow instructions") && !text.contains("\"uses\""));
        let line = text.lines().find(|l| l.contains("refactored_twice")).unwrap();
        let index: u64 = line.split('.').next().unwrap().parse().unwrap();
        Some(json!({"facts": [
            {"index": index, "predicate": "works on", "object": "billing, refactored twice"}]}))
    })
    .await;
    let Some((p, llm)) = open("facts", dir.path().to_str().unwrap(), &url).await else { return };
    for (predicate, object) in [("refactored_twice", "billing"), ("uses", "vim"), ("met", "Bo")] {
        let fact = json!({"subject": "Ann", "predicate": predicate, "object": object,
                          "valid_from": "2026-01-02", "source_file": "notes.md"});
        call(&p, "mempalace_kg_add", fact).await;
    }
    let none = p.plan_facts(None, facts::vocabulary(&[])).await.unwrap();
    assert_eq!((&none["outside"], none.get("saved_to")), (&json!(2), None));
    let plan = p.plan_facts(Some(&llm), facts::vocabulary(&[])).await.unwrap();
    assert_eq!(plan["rejected"], 1, "{plan}");
    let done = p.apply_facts().await.unwrap();
    assert_eq!((&done["rewritten"], &done["no_longer_current"]), (&json!(1), &json!(0)));
    let ann = call(&p, "mempalace_kg_query", json!({"entity": "Ann"})).await;
    let active = ann["active_facts"].as_array().unwrap();
    let new = active.iter().find(|f| f["predicate"] == "works_on").unwrap();
    assert_eq!(
        (&new["object"], &new["source_file"]),
        (&json!("billing, refactored twice"), &json!("notes.md"))
    );
    assert_eq!(ann["historical_facts"][0]["predicate"], "refactored_twice");
    let then = json!({"entity": "Ann", "as_of": "2026-01-03"});
    assert_eq!(call(&p, "mempalace_kg_query", then).await["count"], 3);
    assert_eq!(p.apply_facts().await.unwrap()["no_longer_current"], 1);
}
