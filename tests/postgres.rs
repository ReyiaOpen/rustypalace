//! Tests against a real PostgreSQL server with pgvector.
//!
//! Set RUSTYPALACE_TEST_DSN to run them. The role needs to create extensions and schemas.
//! Each test uses its own palace name, and leaves its tables behind for inspection.

use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use rand::{Rng, SeedableRng};
use rustypalace::config::{IndexKind, Layout, Precision, Settings};
use rustypalace::mcp;
use rustypalace::palace::{Access, Palace};
use rustypalace::store::{Change, IndexOptions, NewDrawer, Query};
use rustypalace::tidy::summaries::Codes;
use serde_json::{Map, Value, json};

const FULL: Access = Access { write: true, files: true };

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    settings: Settings,
}

fn settings(name: &str, extra: &[&str]) -> Option<Settings> {
    let Ok(dsn) = std::env::var("RUSTYPALACE_TEST_DSN") else {
        eprintln!("skipped: RUSTYPALACE_TEST_DSN is not set");
        return None;
    };
    let unique = format!("/test/{name}/{}", hex::encode(rand::random::<[u8; 6]>()));
    let mut args = vec!["test", "--dsn", &dsn, "--palace", &unique, "--embedder", "hash"];
    args.extend(extra);
    Some(Cli::parse_from(args).settings)
}

async fn call(p: &Palace, tool: &str, args: Value) -> Value {
    mcp::run(p, tool, args.as_object().unwrap().clone(), FULL).await.unwrap()
}

async fn fails(p: &Palace, tool: &str, args: Value) -> String {
    let result = mcp::run(p, tool, args.as_object().unwrap().clone(), FULL).await;
    format!("{:#}", result.unwrap_err())
}

macro_rules! palace {
    ($name:expr $(, $arg:expr)*) => {
        match settings($name, &[$($arg),*]) {
            Some(s) => Arc::new(Palace::open(&s).await.unwrap()),
            None => return,
        }
    };
}

fn drawer(id: &str, text: &str, meta: Value) -> NewDrawer {
    NewDrawer { id: id.into(), document: text.into(), metadata: meta.as_object().unwrap().clone() }
}

#[tokio::test]
async fn drawers_work_in_every_layout() {
    for layout in ["per-palace", "shared", "schema"] {
        let p = palace!("layout", "--layout", layout);
        let add = json!({"wing": "My App", "room": "db", "content": "we chose postgres"});
        let first = call(&p, "mempalace_add_drawer", add.clone()).await;
        let id = first["drawer_id"].as_str().unwrap().to_owned();
        assert_eq!(first["wing"], "my_app");
        assert_eq!(call(&p, "mempalace_add_drawer", add).await["reason"], "already_exists");

        let long = "naïve 記憶 text\n".repeat(200);
        let args = json!({"wing": "my_app", "room": "db", "content": long});
        let big = call(&p, "mempalace_add_drawer", args).await;
        assert!(big["chunks"].as_u64().unwrap() > 1);
        let got = call(&p, "mempalace_get_drawer", json!({"drawer_id": big["drawer_id"]})).await;
        assert_eq!(got["content"], long);
        let listed = call(&p, "mempalace_list_drawers", json!({"include_content": true})).await;
        assert_eq!((&listed["total"], &listed["count"]), (&json!(2), &json!(2)));
        assert!(listed["drawers"].as_array().unwrap().iter().any(|d| d["content"] == long));

        let hits = call(&p, "mempalace_search", json!({"query": "postgres"})).await;
        assert_eq!(hits["results"][0]["drawer_id"], id, "{layout}");
        for (text, chunks) in [("short now".to_owned(), 1), ("y".repeat(2000), 3)] {
            let args = json!({"drawer_id": big["drawer_id"], "content": text, "room": "moved"});
            call(&p, "mempalace_update_drawer", args).await;
            let got =
                call(&p, "mempalace_get_drawer", json!({"drawer_id": big["drawer_id"]})).await;
            assert_eq!((&got["content"], &got["chunks"]), (&json!(text), &json!(chunks)));
            assert_eq!(got["room"], "moved");
        }
        let args = json!({"drawer_ids": [id, big["drawer_id"], "nope"]});
        let gone = call(&p, "mempalace_delete_drawers", args).await;
        assert_eq!((&gone["deleted"], &gone["errors"]), (&json!(2), &json!(1)));
        assert_eq!(call(&p, "mempalace_status", json!({})).await["total_drawers"], 0);
    }
}

#[tokio::test]
async fn palaces_do_not_see_each_other() {
    for layout in ["per-palace", "shared", "schema"] {
        let a = palace!("a", "--layout", layout);
        let b = palace!("b", "--layout", layout);
        let add = json!({"wing": "w", "room": "r", "content": "secret plan"});
        let id = call(&a, "mempalace_add_drawer", add).await["drawer_id"].clone();
        call(&a, "mempalace_kg_add", json!({"subject": "Ana", "predicate": "is", "object": "x"}))
            .await;
        let hits = call(&b, "mempalace_search", json!({"query": "secret plan"})).await;
        assert_eq!(hits["results"], json!([]));
        fails(&b, "mempalace_delete_drawer", json!({"drawer_id": id})).await;
        assert_eq!(call(&b, "mempalace_kg_stats", json!({})).await["triples"], 0);
        assert_eq!(a.store.count(&Query::default()).await.unwrap(), 1);
    }
}

#[tokio::test]
async fn row_level_security_holds_without_the_scope_predicate() {
    let Some(s) = settings("rls", &["--layout", "shared", "--rls"]) else { return };
    // Its own database, because policies would apply to the other tests' shared tables.
    let admin = Palace::open(&settings("admin", &[]).unwrap()).await.unwrap();
    let name = format!("rls_{}", hex::encode(rand::random::<[u8; 6]>()));
    let conn = admin.store.conn().await.unwrap();
    conn.batch_execute(&format!("CREATE DATABASE {name}")).await.unwrap();
    conn.batch_execute(&format!("CREATE ROLE {name} LOGIN PASSWORD 'rls'")).await.unwrap();
    let (base, _) = s.dsn.rsplit_once('/').unwrap();
    let host = base.rsplit_once('@').map_or("localhost", |(_, h)| h);
    let owner = Settings { dsn: format!("{base}/{name}"), ..s.clone() };
    let owner = Palace::open(&owner).await.unwrap();
    let grants = format!(
        "GRANT USAGE ON SCHEMA rustypalace TO {name};
         GRANT ALL ON ALL TABLES IN SCHEMA rustypalace TO {name};"
    );
    owner.store.conn().await.unwrap().batch_execute(&grants).await.unwrap();
    let add = json!({"wing": "w", "room": "r", "content": "owned by one palace"});
    call(&owner, "mempalace_add_drawer", add).await;

    // A superuser bypasses policies, so look as an ordinary role.
    let role = format!("postgresql://{name}:rls@{host}/{name}");
    for (key, visible) in [(owner.store.palace_key.as_str(), 1i64), ("someone_else", 0)] {
        let pool =
            rustypalace::pg::pool(&Settings { dsn: role.clone(), ..s.clone() }, key).unwrap();
        let conn = pool.get().await.unwrap();
        let row = conn.query_one("SELECT count(*) FROM rustypalace.records", &[]).await.unwrap();
        assert_eq!(row.get::<_, i64>(0), visible, "{key}");
    }
}

/// Scattered points, the same on every run. Neat shapes such as a circle are a poor test:
/// pgvector's own HNSW graph can break where a thin line of points is its only path.
fn scattered(n: usize) -> Vec<Vec<f32>> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let mut normal = || {
        let (u, v): (f32, f32) = (rng.random(), rng.random());
        (-2.0 * (1.0 - u).ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    };
    (0..n).map(|_| (0..32).map(|_| normal()).collect()).collect()
}

#[tokio::test]
async fn every_index_finds_neighbours_and_filtered_rows() {
    const N: usize = 3000;
    let kinds = [
        (IndexKind::Hnsw, Precision::Full),
        (IndexKind::Hnsw, Precision::Half),
        (IndexKind::Hnsw, Precision::Binary),
        (IndexKind::Ivfflat, Precision::Full),
        (IndexKind::Ivfflat, Precision::Half),
        (IndexKind::Ivfflat, Precision::Binary),
    ];
    for layout in ["per-palace", "shared", "schema"] {
        let p = palace!("index", "--layout", layout);
        let rows: Vec<NewDrawer> = (0..N)
            .map(|i| {
                let wing = if i % 500 == 0 { "rare" } else { "common" };
                drawer(&format!("d{i:05}"), "x", json!({"wing": wing, "room": "r"}))
            })
            .collect();
        let vectors = scattered(N);
        p.store.upsert("test", &rows, vectors.clone(), Change::default()).await.unwrap();
        let queries: Vec<_> = vectors.iter().step_by(N / 20).collect();
        let mut truth = Vec::new();
        for q in &queries {
            let found = p.store.nearest(q, 10, &Query::default()).await.unwrap();
            truth.push(found.into_iter().map(|d| d.id).collect::<Vec<_>>());
        }
        assert_eq!(truth[1][0], "d00150");
        let rare = Query::filter(json!({"wing": "rare"}));
        for (kind, precision) in kinds {
            let o = IndexOptions { kind, precision, m: 16, ef_construction: 64, lists: None };
            let name = p.store.create_vector_index(&o).await.unwrap();
            let indexes = p.store.vector_indexes().await.unwrap();
            let label = format!("{layout} {kind:?} {precision:?}");
            assert_eq!(indexes.len(), 1, "{label}");
            assert_eq!((&indexes[0].name, indexes[0].kind), (&name, kind), "{label}");
            assert_eq!(indexes[0].precision, precision, "{label}");

            let mut hits = 0;
            for (q, truth) in queries.iter().zip(&truth) {
                let found = p.store.nearest(q, 10, &Query::default()).await.unwrap();
                assert!(found.is_sorted_by_key(|d| d.distance.unwrap()), "{label}");
                hits += found.iter().filter(|d| truth.contains(&d.id)).count();
            }
            let recall = hits as f64 / (10 * queries.len()) as f64;
            println!("{label}: recall {recall}");
            // IVFFlat visits 4 of its 10 lists here, and binary keeps one bit per dimension.
            let least = match (kind, precision) {
                (IndexKind::Hnsw, Precision::Full | Precision::Half) => 0.95,
                _ => 0.4,
            };
            assert!(recall >= least, "{label}: recall {recall}");
            // Only 6 rows match. An index scan alone would often miss some of them.
            assert_eq!(p.store.nearest(queries[0], 6, &rare).await.unwrap().len(), 6, "{label}");
            p.store.drop_vector_indexes().await.unwrap();
        }
    }
}

#[tokio::test]
async fn the_planner_uses_each_index() {
    for layout in ["per-palace", "shared"] {
        let p = palace!("plan", "--layout", layout, "--pool-max", "1");
        let n = 5000;
        let rows: Vec<_> = (0..n)
            .map(|i| drawer(&format!("{i}"), &format!("word{i}"), json!({"wing": "w"})))
            .collect();
        let vectors = scattered(n);
        p.store.upsert("test", &rows, vectors.clone(), Change::default()).await.unwrap();
        let o = |precision| IndexOptions {
            kind: IndexKind::Hnsw,
            precision,
            m: 16,
            ef_construction: 64,
            lists: None,
        };
        let scans = "SELECT COALESCE(sum(idx_scan), 0)::bigint FROM pg_stat_user_indexes
                     WHERE indexrelname = $1";
        for precision in [Precision::Full, Precision::Half, Precision::Binary] {
            let name = p.store.create_vector_index(&o(precision)).await.unwrap();
            p.store.nearest(&vectors[7], 5, &Query::default()).await.unwrap();
            // One pooled connection, so this flushes the statistics of the search above.
            let conn = p.store.conn().await.unwrap();
            conn.execute("SELECT pg_stat_force_next_flush()", &[]).await.unwrap();
            let used: i64 = conn.query_one(scans, &[&name]).await.unwrap().get(0);
            drop(conn);
            assert!(used > 0, "{layout} {precision:?} was not used");
            p.store.drop_vector_indexes().await.unwrap();
        }
    }
}

#[tokio::test]
async fn word_search_works_both_ways() {
    for mode in ["fts", "trgm", "auto"] {
        let p = palace!("lexical", "--lexical", mode);
        for text in ["set pool.max_size to 20", "nothing to see", "宮殿の記憶を検索", "100% done"]
        {
            let args = json!({"wing": "w", "room": "r", "content": text});
            call(&p, "mempalace_add_drawer", args).await;
        }
        p.store.create_lexical_index(mode == "trgm").await.unwrap();
        let find = async |q: &str| {
            let args = json!({"query": q, "candidate_strategy": "lexical"});
            let found = call(&p, "mempalace_search", args).await;
            found["results"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["text"].clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(find("what is the max_size?").await, ["set pool.max_size to 20"], "{mode}");
        assert_eq!(find("pool").await, ["set pool.max_size to 20"], "{mode}");
        assert!(find("' | !x & (").await.is_empty(), "{mode}");
        if mode != "fts" {
            assert_eq!(find("記憶").await, ["宮殿の記憶を検索"], "{mode}");
        }
        let args = json!({"query": "pool size", "candidate_strategy": "union", "limit": 1});
        let union = call(&p, "mempalace_search", args).await;
        assert_eq!(union["results"][0]["matched_via"], "vector+lexical");
    }
}

#[tokio::test]
async fn filters_run_in_sql() {
    let p = palace!("filters");
    let rows = vec![
        drawer("a", "1", json!({"wing": "w", "n": 1, "tag": "red", "list": [1, 2]})),
        drawer("b", "2", json!({"wing": "w", "n": 10, "tag": "blue\0", "list": [1]})),
        drawer("c", "3", json!({"wing": "v", "n": "text"})),
    ];
    let v = scattered(3);
    p.store.upsert("test", &rows, v, Change::default()).await.unwrap();
    for (filter, expected) in [
        (json!({"wing": "w"}), "ab"),
        (json!({"n": {"$gt": 1}}), "b"),
        (json!({"n": {"$lte": 10}}), "ab"),
        (json!({"n": {"$gte": "a"}}), "c"),
        (json!({"$or": [{"n": 1}, {"wing": "v"}]}), "ac"),
        (json!({"$and": [{"wing": "w"}, {"tag": {"$ne": "red"}}]}), "b"),
        (json!({"wing": {"$nin": ["w"]}}), "c"),
        (json!({"wing": {"$in": []}}), ""),
        (json!({"tag": {"$contains": "re"}}), "a"),
        (json!({"tag": "blue\0"}), "b"),
        (json!({"tag": {"$exists": false}}), "c"),
        (json!({"list": [1]}), "b"),
    ] {
        let rows = p.store.list(&Query::filter(filter.clone()), None, 0, false).await.unwrap();
        let ids: String = rows.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(ids, expected, "{filter}");
    }
    let b = &p.store.get(&["b".into()]).await.unwrap()[0];
    assert_eq!(b.metadata["tag"], "blue\0");
}

#[tokio::test]
async fn date_bounds_compare_instants() {
    let p = palace!("dates");
    let meta = |at: &str| json!({"wing": "w", "room": "r", "filed_at": at});
    let rows = vec![
        drawer("early", "1", meta("2026-01-01T23:30:00-02:00")), // 01:30 on the 2nd, UTC.
        drawer("late", "2", meta("2026-01-03T00:00:00.123456+00:00")),
        drawer("broken", "3", meta("2026-13-45")),
    ];
    let v = scattered(3);
    p.store.upsert("test", &rows, v, Change::default()).await.unwrap();
    let ids = async |args: Value| {
        let found = call(&p, "mempalace_list_drawers", args).await;
        found["drawers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d["drawer_id"].clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(ids(json!({"since": "2026-01-02"})).await, ["early", "late"]);
    assert_eq!(ids(json!({"since": "2026-01-02", "before": "2026-01-03"})).await, ["early"]);
    assert_eq!(ids(json!({"sort": "recent"})).await, ["late", "early", "broken"]);
}

#[tokio::test]
async fn models_and_sizes_never_mix() {
    let p = palace!("models");
    let row = || vec![drawer("a", "x", json!({"wing": "w"}))];
    p.store.upsert("one", &row(), vec![vec![1.0, 0.0]], Change::default()).await.unwrap();
    let other = p.store.upsert("two", &row(), vec![vec![1.0, 0.0]], Change::default()).await;
    assert!(other.unwrap_err().to_string().contains("filed with one"));
    let size = p.store.upsert("one", &row(), vec![vec![1.0]], Change::default()).await;
    assert!(size.unwrap_err().to_string().contains("2-dimension"));
}

#[tokio::test]
async fn facts_have_a_history() {
    let p = palace!("kg");
    let add = |s: &str, pr: &str, o: &str, from: &str| json!({"subject": s, "predicate": pr, "object": o, "valid_from": from});
    let first =
        call(&p, "mempalace_kg_add", add("Ana Diaz", "works at", "Acme", "2024-01-01")).await;
    let again =
        call(&p, "mempalace_kg_add", add("ana  diaz", "works_at", "ACME", "2024-01-01")).await;
    assert_eq!(first["triple_id"], again["triple_id"]);
    let args = json!({"subject": "Ana Diaz", "predicate": "works_at", "old_object": "Acme",
                      "new_object": "Globex", "at": "2025-06-01"});
    call(&p, "mempalace_kg_supersede", args).await;
    let at = async |as_of: &str| {
        let q = json!({"entity": "Ana Diaz", "as_of": as_of});
        let found = call(&p, "mempalace_kg_query", q).await;
        found["facts"].as_array().unwrap().iter().map(|f| f["object"].clone()).collect::<Vec<_>>()
    };
    assert_eq!(at("2024-05-05").await, ["Acme"]);
    assert_eq!(at("2025-06-01").await, ["Globex"]);
    assert!(at("2023-01-01").await.is_empty());

    // A partial name resolves when it can only mean one entity.
    let found = call(&p, "mempalace_kg_query", json!({"entity": "Diaz"})).await;
    assert_eq!((&found["entity"], &found["count"]), (&json!("Ana Diaz"), &json!(2)));
    assert_eq!(found["historical_facts"][0]["object"], "Acme");

    let end = json!({"subject": "Ana Diaz", "predicate": "works_at", "object": "Globex",
                     "ended": "2020-01-01"});
    assert!(fails(&p, "mempalace_kg_invalidate", end).await.contains("before"));
    assert_eq!(at("2025-07-01").await, ["Globex"], "a refused end must change nothing");
    let none = json!({"subject": "Ana Diaz", "predicate": "works_at", "object": "Nobody"});
    assert!(fails(&p, "mempalace_kg_invalidate", none).await.contains("no open fact"));
    let line = call(&p, "mempalace_kg_timeline", json!({"entity": "Ana Diaz", "limit": 1})).await;
    assert_eq!((&line["count"], &line["total"]), (&json!(1), &json!(2)));
    let stats = call(&p, "mempalace_kg_stats", json!({})).await;
    assert_eq!((&stats["current_facts"], &stats["expired_facts"]), (&json!(1), &json!(1)));
}

#[tokio::test]
async fn concurrent_writers_agree() {
    let p = palace!("race");
    let fact = json!({"subject": "a", "predicate": "is", "object": "b"});
    let same = json!({"wing": "w", "room": "r", "content": "the same words"});
    let mut jobs = tokio::task::JoinSet::new();
    for i in 0..16 {
        let (p, fact, same) = (p.clone(), fact.clone(), same.clone());
        jobs.spawn(async move {
            call(&p, "mempalace_kg_add", fact).await;
            call(&p, "mempalace_add_drawer", same).await;
            let event = json!({"type": "note", "stream": "s", "room": "r",
                               "from_agent": format!("agent{i}")});
            call(&p, "mempalace_event_append", event).await;
        });
    }
    while let Some(job) = jobs.join_next().await {
        job.unwrap();
    }
    assert_eq!(call(&p, "mempalace_kg_stats", json!({})).await["triples"], 1);
    assert_eq!(p.store.count(&Query::default()).await.unwrap(), 1);
    assert_eq!(call(&p, "mempalace_event_list", json!({})).await["count"], 16);
}

#[tokio::test]
async fn agents_hand_over_work() {
    let p = palace!("log");
    let q = p.clone();
    let task = json!({"project": "Billing", "from_agent": "ana", "to_agent": "bo", "goal": "fix",
                      "branch": "main", "base_commit": "abc1234", "done": "tests pass"});
    let waiting = tokio::spawn(async move {
        let started = std::time::Instant::now();
        let args = json!({"to_agent": "bo", "timeout_ms": 20_000});
        (call(&q, "mempalace_event_wait", args).await, started.elapsed())
    });
    tokio::time::sleep(Duration::from_millis(700)).await;
    let made = call(&p, "mempalace_task_create", task.clone()).await;
    let (event, waited) = waiting.await.unwrap();
    assert_eq!(event["events"][0]["id"], made["event"]["id"]);
    assert!(waited < Duration::from_millis(1700), "the notification did not wake it: {waited:?}");

    let id = made["event"]["id"].clone();
    let ack = json!({"event_id": id, "from_agent": "bo", "status": "claimed"});
    let ack = call(&p, "mempalace_event_ack", ack).await;
    assert_eq!(ack["event"]["to_agent"], "ana");
    assert_eq!(ack["event"]["correlation_id"], made["correlation_id"]);
    let patch = json!({"content": "--- a\n+++ b", "from_agent": "bo", "stream": "project/billing",
                       "correlation_id": made["correlation_id"]});
    let patch = call(&p, "mempalace_patch_submit", patch).await;
    assert!(patch["artifact"]["warnings"][0].as_str().unwrap().contains("newline"));
    let got =
        call(&p, "mempalace_artifact_get", json!({"artifact_id": patch["artifact"]["id"]})).await;
    assert_eq!(got["artifact"]["content"], "--- a\n+++ b");

    let rest = call(&p, "mempalace_event_list", json!({"since_event_id": id})).await;
    let kinds: Vec<_> = rest["events"].as_array().unwrap().iter().map(|e| &e["type"]).collect();
    assert_eq!(kinds, ["event.ack", "patch.ready"]);
    let args = json!({"to_agent": "nobody", "timeout_ms": 50});
    assert_eq!(call(&p, "mempalace_event_wait", args).await["timed_out"], true);
    let mut branch = task;
    branch["base_commit"] = "main".into();
    fails(&p, "mempalace_task_create", branch).await;
}

#[tokio::test]
async fn sessions_are_saved_and_read_back() {
    let p = palace!("diary");
    let long = "day one | ".repeat(200);
    let args = json!({
        "items": [
            {"wing": "app", "room": "db", "content": "use pgvector for search"},
            {"wing": "app", "room": "db", "content": "use pgvector for search!"},
            {"wing": "../x", "room": "db", "content": "bad wing here"},
        ],
        "diary": {"agent_name": "Claude", "entry": long},
    });
    let saved = call(&p, "mempalace_checkpoint", args).await;
    let counts = ["filed", "duplicates", "errors"].map(|k| saved[k].as_i64().unwrap());
    assert_eq!(counts, [1, 1, 1], "{saved}");
    call(&p, "mempalace_diary_write", json!({"agent_name": "claude", "content": "day two"})).await;
    let read = call(&p, "mempalace_diary_read", json!({"agent_name": "CLAUDE"})).await;
    assert_eq!(read["entries"][0]["content"], "day two");
    assert_eq!(read["entries"][1]["content"], long);
    assert_eq!(read["total"], 2);
    let filed = call(&p, "mempalace_memories_filed_away", json!({})).await;
    assert_eq!(filed["count"], 1);
}

#[tokio::test]
async fn rooms_are_linked_across_wings() {
    let p = palace!("graph");
    for (wing, room) in [("code", "auth"), ("team", "auth"), ("team", "hiring"), ("home", "garden")]
    {
        let args = json!({"wing": wing, "room": room, "content": format!("{wing} {room}")});
        call(&p, "mempalace_add_drawer", args).await;
    }
    let walk = call(&p, "mempalace_traverse", json!({"start_room": "auth"})).await;
    let rooms: Vec<_> = walk.as_array().unwrap().iter().map(|r| &r["room"]).collect();
    assert_eq!(rooms, ["auth", "hiring"]);
    let shared = call(&p, "mempalace_find_tunnels", json!({"wing_a": "code"})).await;
    assert_eq!(shared[0]["wings"], json!(["code", "team"]));

    let link = json!({"source_wing": "team", "source_room": "hiring", "target_wing": "home",
                      "target_room": "garden", "label": "one"});
    let made = call(&p, "mempalace_create_tunnel", link).await;
    let back = json!({"source_wing": "home", "source_room": "garden", "target_wing": "team",
                      "target_room": "hiring", "label": "two"});
    assert_eq!(call(&p, "mempalace_create_tunnel", back).await["id"], made["id"]);
    let next =
        call(&p, "mempalace_follow_tunnels", json!({"wing": "team", "room": "hiring"})).await;
    assert_eq!((&next[0]["connected_wing"], &next[0]["label"]), (&json!("home"), &json!("two")));
    let bad = json!({"source_wing": "team", "source_room": "nope", "target_wing": "home",
                     "target_room": "garden"});
    assert!(fails(&p, "mempalace_create_tunnel", bad).await.contains("does not exist"));
    call(&p, "mempalace_delete_tunnel", json!({"tunnel_id": made["id"]})).await;
    assert_eq!(call(&p, "mempalace_list_tunnels", json!({})).await, json!([]));
}

#[tokio::test]
async fn mining_follows_the_files() {
    let p = palace!("mine");
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("proj");
    let write = |name: &str, text: &str| {
        let path = root.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    let body = "The service asks PgBouncer for a connection, then PgBouncer calls StoreLayer.\n\
                StoreLayer writes rows. StoreLayer and PgBouncer retry together on failure.\n";
    write("src/db.rs", &body.repeat(30));
    write("notes.md", "Notes about the release, long enough to be worth a drawer of their own.");
    write("tiny.md", "too short");
    write("secret.md", "ignored text");
    write("node_modules/x.js", "dependency");
    write(".gitignore", "secret.md\n");
    let args = json!({"source": root});
    let first = call(&p, "mempalace_mine", args.clone()).await;
    assert_eq!(first["files_filed"], 2, "{first}");
    assert_eq!(first["rooms"].as_object().unwrap().keys().collect::<Vec<_>>(), ["general"]);
    let count = p.store.count(&Query::default()).await.unwrap();
    assert_eq!(first["drawers_filed"], count);
    let halls = call(&p, "mempalace_list_hallways", json!({"wing": "proj"})).await;
    assert_eq!(halls["hallways"][0]["entity_a"], "PgBouncer", "{halls}");

    assert_eq!(call(&p, "mempalace_mine", args.clone()).await["files_unchanged"], 2);
    // An agent's own drawer about the same file must survive a new mine of that file.
    let source = root.canonicalize().unwrap().join("src/db.rs");
    let own =
        json!({"wing": "proj", "room": "general", "content": "my view", "source_file": source});
    call(&p, "mempalace_add_drawer", own).await;
    let main = "fn main() { println!(\"a new body, with nothing left of the old one\") }";
    write("src/db.rs", main);
    call(&p, "mempalace_mine", args).await;
    let list =
        call(&p, "mempalace_list_drawers", json!({"room": "general", "include_content": true}))
            .await;
    let mut texts: Vec<_> = list["drawers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["content"].as_str().unwrap())
        .collect();
    texts.sort();
    texts.retain(|t| !t.starts_with("Notes"));
    assert_eq!(texts, [main, "my view"]);
    let hits = call(&p, "mempalace_search", json!({"query": "nothing left of the old one"})).await;
    let hit = &hits["results"][0];
    assert_eq!((&hit["language"], &hit["symbols"]), (&json!("rust"), &json!("main")), "{hit}");

    std::fs::remove_file(root.join("notes.md")).unwrap();
    let report = call(&p, "mempalace_sync", json!({"project_dir": root})).await;
    assert_eq!((&report["matching_drawers"], &report["deleted"]), (&json!(1), &json!(0)));
    let report = call(&p, "mempalace_sync", json!({"project_dir": root, "apply": true})).await;
    assert_eq!(report["deleted"], 1);
    let missing = json!({"project_dir": "/no/such/disk", "apply": true});
    fails(&p, "mempalace_sync", missing).await;
}

#[tokio::test]
async fn transcripts_are_mined() {
    let p = palace!("convos");
    let dir = tempfile::tempdir().unwrap();
    let line = |role: &str, text: &str| {
        json!({"type": role, "message": {"role": role, "content": text}}).to_string() + "\n"
    };
    let file = dir.path().join("s.jsonl");
    let talk = line("user", "why postgres?") + &line("assistant", "one database for all of it");
    std::fs::write(&file, talk).unwrap();
    let args = json!({"source": file, "mode": "convos", "wing": "chat"});
    assert_eq!(call(&p, "mempalace_mine", args).await["drawers_filed"], 1);
    let hits = call(&p, "mempalace_search", json!({"query": "postgres"})).await;
    assert_eq!(hits["results"][0]["text"], "> why postgres?\none database for all of it");
    std::fs::remove_file(&file).unwrap();
    let report =
        call(&p, "mempalace_sync", json!({"project_dir": dir.path(), "apply": true})).await;
    assert_eq!(report["deleted"], 0, "transcripts outlive their files");
}

#[tokio::test]
async fn read_access_cannot_write() {
    let p = palace!("access");
    let read = Access { write: false, files: false };
    for tool in mcp::TOOLS.iter().filter(|t| t.writes()) {
        let error = mcp::run(&p, tool.name, Map::new(), read).await.unwrap_err();
        assert!(error.to_string().contains("only read"), "{}", tool.name);
    }
    let set = json!({"silent_save": false}).as_object().unwrap().clone();
    assert!(mcp::run(&p, "mempalace_hook_settings", set, read).await.is_err());
    assert!(mcp::run(&p, "mempalace_status", Map::new(), read).await.is_ok());
}

#[tokio::test]
async fn a_new_palace_is_empty_not_broken() {
    let p = palace!("empty");
    for (tool, args) in [
        ("mempalace_status", json!({})),
        ("mempalace_search", json!({"query": "x", "candidate_strategy": "union"})),
        ("mempalace_check_duplicate", json!({"content": "x"})),
        ("mempalace_list_drawers", json!({})),
        ("mempalace_graph_stats", json!({})),
        ("mempalace_reconnect", json!({})),
        ("rustypalace_pg_status", json!({})),
    ] {
        call(&p, tool, args).await;
    }
    assert_eq!(p.store.settings.layout, Layout::PerPalace);
}

/// Needs the self-signed certificate that Debian's PostgreSQL packages install.
#[tokio::test]
async fn certificates_are_checked() {
    let mut s = settings("tls", &[]);
    let Some(s) = s.as_mut() else { return };
    let cert = std::path::Path::new("/etc/ssl/certs/ssl-cert-snakeoil.pem");
    if !cert.exists() || !s.dsn.contains("@localhost/") {
        return;
    }
    s.dsn = s.dsn.replace("@localhost/", "@127.0.0.1/") + "?sslmode=require";
    s.pg_ca_file = Some(cert.into());
    // The certificate is trusted here, but it names another host.
    let error = format!("{:#}", Palace::open(s).await.err().unwrap());
    // The certificate can be installed next to a server in a container that has no TLS.
    if !error.contains("does not support TLS") {
        assert!(error.contains("--pg-ca-file"), "{error}");
    }
}

/// Opening a palace used to lock the shared table, which deadlocked with index builds.
#[tokio::test]
async fn opening_a_palace_does_not_wait_for_writers() {
    let p = palace!("open", "--layout", "shared");
    call(&p, "mempalace_add_drawer", json!({"wing": "w", "room": "r", "content": "x"})).await;
    let mut conn = p.store.conn().await.unwrap();
    let writer = conn.transaction().await.unwrap();
    writer.batch_execute("LOCK TABLE rustypalace.records IN ROW EXCLUSIVE MODE").await.unwrap();
    let s = settings("open", &["--layout", "shared"]).unwrap();
    let opened = tokio::time::timeout(Duration::from_secs(5), Palace::open(&s)).await;
    opened.expect("blocked by a writer").unwrap();
}

/// Serves a palace on a free port, for another palace to sync with.
async fn serve(p: &std::sync::Arc<Palace>, key: &str) -> String {
    let options = rustypalace::http::HttpOptions {
        bind: "127.0.0.1:0".parse().unwrap(),
        api_key: Some(key.into()),
        read_key: None,
        allowed_hosts: vec![],
        allow_files: false,
    };
    let app = rustypalace::http::router(p.clone(), options, Default::default()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

#[tokio::test]
async fn logstreams_sync_between_machines() {
    let key = "a-key-of-enough-length";
    let folder = tempfile::tempdir().unwrap();
    let file = |name: &str| folder.path().join(name).to_str().unwrap().to_owned();
    let (af, bf) = (file("a.json"), file("b.json"));
    let a = std::sync::Arc::new(palace!("mesh_a", "--peers", &af));
    let b = std::sync::Arc::new(palace!("mesh_b", "--peers", &bf));
    let (at_a, at_b) = (serve(&a, key).await, serve(&b, key).await);
    std::fs::write(file("key"), format!("{key}\n")).unwrap();
    let peer = |name: &str, url: &str| json!({"name": name, "url": url, "token_file": "key"});
    let dead = json!({"name": "dead", "url": "http://127.0.0.1:9"});
    std::fs::write(&af, json!({"peers": [dead, peer("b", &at_b)]}).to_string()).unwrap();
    std::fs::write(&bf, json!({"peers": [peer("a", &at_a)]}).to_string()).unwrap();

    let say = |body: &str| json!({"type": "note", "stream": "s", "room": "r", "from_agent": "x", "body": body});
    let patch = json!({"stream": "s", "room": "r", "from_agent": "x", "content": "--- a\n+++ b\n"});
    call(&a, "mempalace_patch_submit", patch).await;
    call(&a, "mempalace_event_append", say("from a")).await;
    call(&b, "mempalace_event_append", say("from b")).await;
    let done = rustypalace::mesh::round(&b).await.unwrap();
    assert_eq!((&done[0]["pulled_events"], &done[0]["pulled_artifacts"]), (&json!(2), &json!(1)));
    let done = rustypalace::mesh::round(&a).await.unwrap();
    assert!(done[0]["error"].is_string(), "{done:?}");
    assert_eq!(done[1]["pulled_events"], 1, "{done:?}");
    assert_eq!(rustypalace::mesh::round(&b).await.unwrap()[0]["pulled_events"], 0);

    let bodies = async |p: &Palace| {
        let list = call(p, "mempalace_event_list", json!({"stream": "s"})).await;
        let events = list["events"].as_array().unwrap().clone();
        let mut out: Vec<_> =
            events.into_iter().map(|e| (e["hlc"].to_string(), e["id"].to_string())).collect();
        out.sort();
        out
    };
    assert_eq!(bodies(&a).await, bodies(&b).await);
    // An event written after a sync comes later on every machine's clock.
    let late = call(&a, "mempalace_event_append", say("later")).await;
    let last = bodies(&b).await.pop().unwrap().0;
    assert!(late["event"]["hlc"].as_str().unwrap() > last.trim_matches('"'));
    let view = call(&a, "mempalace_mesh_peers", json!({})).await;
    assert_eq!(view["peers"][0]["reachable"], false);
    assert_eq!(view["peers"][1]["reachable"], true);
    assert!(!view.to_string().contains(key));

    let log = a.log();
    let origin = "rep_000000000000";
    let good = json!({"id": "evt_1", "type": "note", "stream": "s", "room": "r", "from_agent": "x",
        "body": "", "created_at": "2026-01-01T00:00:00Z", "origin_replica": origin,
        "origin_seq": 1, "hlc": format!("1767225600000-000000-{origin}")});
    for (field, value) in [
        ("origin_replica", json!("other")),
        ("origin_seq", json!("1")),
        ("origin_seq", json!(0)),
        ("hlc", json!("soon")),
        ("type", json!("Bad Type")),
        ("id", json!("a\nb")),
        ("artifact_ids", json!(["art_missing"])),
    ] {
        let mut bad = good.clone();
        bad[field] = value;
        assert!(log.apply_event(&bad, origin).await.is_err(), "{field}");
    }
    assert!(log.apply_event(&good, origin).await.unwrap());
    assert!(!log.apply_event(&good, origin).await.unwrap());
    let art = json!({"id": "art_1", "kind": "note", "sha256": "00", "content": "x",
        "created_by": "x", "created_at": "2026-01-01T00:00:00Z"});
    assert!(log.apply_artifact(&art).await.unwrap_err().to_string().contains("hash"));
}

#[tokio::test]
async fn wings_are_split_by_project_and_renamed() {
    for layout in ["per-palace", "shared", "schema"] {
        let dir = tempfile::tempdir().unwrap();
        let state = dir.path().to_str().unwrap();
        let p = palace!("wings", "--layout", layout, "--state-dir", state);
        let chat = |project: &str| format!("/u/.claude/projects/-Users-ann-dev-{project}/s.jsonl");
        let row = |id: &str, wing: &str, source: &str| {
            let meta = json!({"wing": wing, "room": "general", "source_file": source,
                              "entities": "Ann;Zorb"});
            drawer(id, &format!("text of {id}"), meta)
        };
        let (zorb, app) = (chat("zorb"), chat("my-app"));
        let mut rows = vec![
            row("a", "chats", &zorb),
            row("b", "chats", &zorb),
            row("c", "chats", &app),
            row("d", "chats", "/u/notes.md"),
            row("e", "my_app", "/u/dev/my-app/x.md"),
            row("mark", "chats", &zorb),
            row("f", "My-App", "/u/old.md"),
        ];
        rows[5].metadata.insert("is_sentinel".into(), true.into());
        p.file(rows, Change::default()).await.unwrap();
        let closet = row("closet", "chats", &zorb);
        let vector = vec![vec![1.0_f32; 384]];
        p.closets.upsert("hash", &[closet], vector, Change::default()).await.unwrap();

        let plan = p.split_wing("chats", false).await.unwrap();
        assert_eq!(plan["projects"]["-Users-ann-dev-my-app"]["how"], "existing", "{plan}");
        assert_eq!(plan["projects"]["-Users-ann-dev-zorb"]["drawers"], 2);
        assert_eq!(plan["unresolved"], 1);
        // The user chooses another name.
        let path = plan["saved_to"].as_str().unwrap();
        let text = std::fs::read_to_string(path).unwrap();
        std::fs::write(path, text.replace("\"zorb\"", "\"Zorb Two\"")).unwrap();
        let done = p.split_wing("chats", true).await.unwrap();
        assert_eq!((&done["moved"], &done["closets_moved"]), (&json!(3), &json!(1)), "{done}");
        assert_eq!(done["into"]["zorb_two"], 2);
        assert_eq!(done["hallways"]["rebuilt"], json!({"chats": 0, "zorb_two": 1, "my_app": 1}));
        let marks = p.store.source_rows(&zorb).await.unwrap();
        assert!(marks.iter().all(|m| m.meta("wing") == "zorb_two"), "the mark moved too");

        let tunnel = json!({"source_wing": "My-App", "source_room": "general",
                            "target_wing": "chats", "target_room": "general", "label": "x"});
        call(&p, "mempalace_create_tunnel", tunnel).await;
        let sql = "UPDATE rustypalace.tunnels SET source_wing = 'My-App' WHERE palace = $1
                       AND source_wing = 'my_app'";
        p.store.conn().await.unwrap().execute(sql, &[&p.store.palace_key]).await.unwrap();
        let topics = json!({"topics_by_wing": {"My-App": ["a", "b"], "my_app": ["b"]}});
        std::fs::write(dir.path().join("known_entities.json"), topics.to_string()).unwrap();
        let audit = p.audit().await.unwrap();
        assert_eq!(audit["naming"]["wing_drift"], json!([["My-App", "my_app"]]), "{audit}");
        let dry = p.normalize_wings(false).await.unwrap();
        assert_eq!(dry["wings"][0]["joins_existing_wing"], true);
        assert_eq!(dry["wings"].as_array().unwrap().len(), 1);
        let done = p.normalize_wings(true).await.unwrap();
        assert_eq!(done["tunnels"], 1, "{done}");
        assert_eq!(p.store.taxonomy().await.unwrap()["my_app"]["general"], 3);
        let tunnels = call(&p, "mempalace_list_tunnels", json!({"wing": "my_app"})).await;
        assert!(tunnels.to_string().contains("\"wing\":\"my_app\""), "{tunnels}");
        let names = std::fs::read_to_string(dir.path().join("known_entities.json")).unwrap();
        let names: Value = serde_json::from_str(&names).unwrap();
        assert_eq!(names["topics_by_wing"], json!({"my_app": ["b", "a"]}));
        assert_eq!(p.normalize_wings(true).await.unwrap()["wings"], json!([]));
    }
}

#[tokio::test]
async fn tunnels_are_proposed_and_pruned() {
    let dir = tempfile::tempdir().unwrap();
    let p = palace!("proposals", "--state-dir", dir.path().to_str().unwrap());
    let mut rows = Vec::new();
    for wing in ["one", "two"] {
        for i in 0..3 {
            let meta = json!({"wing": wing, "room": "r", "entities": "Zorb Engine;Quillon Smith"});
            rows.push(drawer(&format!("{wing}{i}"), "text", meta));
        }
    }
    p.file(rows, Change::default()).await.unwrap();
    p.rebuild_hallways(None).await.unwrap();
    let audit = p.audit().await.unwrap();
    assert_eq!(audit["tunnels"]["unlinked_wings"], json!(["one", "two"]), "{audit}");
    assert_eq!(audit["scores"]["tunnels"], 0);
    let plan = p.propose_tunnels(1, false).await.unwrap();
    assert_eq!((&plan["candidates"], &plan["tunnels"][0]["strength"]), (&json!(2), &json!(3)));
    assert_eq!(p.propose_tunnels(1, true).await.unwrap()["created"], 1);
    assert_eq!(p.propose_tunnels(1, true).await.unwrap()["already_there"], 1);
    let audit = p.audit().await.unwrap();
    assert_eq!(audit["scores"]["tunnels"], 100);
    // Mining works derived tunnels out again, and leaves approved ones alone.
    rustypalace::graph::link_entities(&p.store, "one").await.unwrap();
    let tunnels = rustypalace::graph::list_tunnels(&p.store, None).await.unwrap();
    assert_eq!(tunnels.iter().filter(|t| t["kind"] == "approved").count(), 1);

    p.store.delete(&["two0".into(), "two1".into(), "two2".into()]).await.unwrap();
    let dry = p.prune_tunnels(false).await.unwrap();
    assert_eq!((&dry["dangling"], &dry["useless"]), (&json!(2), &json!(2)), "{dry}");
    assert_eq!(p.prune_tunnels(true).await.unwrap()["deleted"], 2);
    assert_eq!(p.prune_tunnels(true).await.unwrap()["total"], 0);
}

#[tokio::test]
async fn summaries_go_when_their_drawer_changes() {
    for layout in ["per-palace", "shared"] {
        let p = palace!("summaries", "--layout", layout);
        for i in 0..3 {
            let text = format!("We decided to use PostgreSQL for service {i}.");
            let args = json!({"wing": "w", "room": "general", "content": text});
            call(&p, "mempalace_add_drawer", args).await;
        }
        let dry = p.compress(None, &Codes::default(), true).await.unwrap();
        assert!(dry["examples"][0].as_str().unwrap().contains("|DECISION"), "{dry}");
        assert!(!p.summaries.exists().await.unwrap() || layout == "shared");
        let done = p.compress(Some("w"), &Codes::default(), false).await.unwrap();
        assert_eq!(done["drawers"], 3);
        let ids = async || -> Vec<String> {
            let rows = p.summaries.list(&Query::default(), None, 0, false).await.unwrap();
            assert!(rows.iter().all(|r| r.meta("kind") == "aaak"));
            rows.into_iter().map(|r| r.id).collect()
        };
        let all = ids().await;
        assert_eq!(all.len(), 3);
        call(&p, "mempalace_delete_drawer", json!({"drawer_id": all[0]})).await;
        assert_eq!(ids().await, all[1..]);
        let new = json!({"drawer_id": all[1], "content": "Something else."});
        call(&p, "mempalace_update_drawer", new).await;
        assert_eq!(ids().await, all[2..]);
        call(&p, "mempalace_update_drawer", json!({"drawer_id": all[2], "room": "db"})).await;
        assert!(ids().await.is_empty());
    }
}
