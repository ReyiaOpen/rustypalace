//! Tests against a real PostgreSQL server with pgvector, or against palaces in Chroma's files.
//!
//! Set RUSTYPALACE_TEST_DSN to run them on a server. The role needs to create extensions and
//! schemas. With RUSTYPALACE_TEST_STORAGE=chroma they need none, and those about PostgreSQL itself
//! do nothing. Each test uses its own palace, and leaves it behind for inspection.

mod common;

use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use rand::{Rng, SeedableRng};
use rustypalace::config::{EmbedderKind, IndexKind, Layout, Precision, Settings};
use rustypalace::create::Creation;
use rustypalace::mcp;
use rustypalace::mine::query;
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
    let only_postgres = ["shared", "schema", "--rls", "--lexical", "--palace-key-file"];
    if common::on_chroma() && extra.iter().any(|arg| only_postgres.contains(arg)) {
        return None;
    }
    let palace = common::palace(name)?;
    let mut args = vec!["test", "--embedder", "hash"];
    // Tests leave nothing in the user's own folder.
    let state = std::env::temp_dir().join("rustypalace-tests").to_string_lossy().into_owned();
    if !extra.contains(&"--state-dir") {
        args.extend(["--state-dir", &state]);
    }
    args.extend(palace.iter().map(String::as_str).chain(extra.iter().copied()));
    Some(Cli::parse_from(args).settings)
}

async fn call(p: &Palace, tool: &str, args: Value) -> Value {
    mcp::run(p, tool, args.as_object().unwrap().clone(), FULL).await.unwrap()
}

async fn fails(p: &Palace, tool: &str, args: Value) -> String {
    let result = mcp::run(p, tool, args.as_object().unwrap().clone(), FULL).await;
    format!("{:#}", result.unwrap_err())
}

/// Ends a test that is about PostgreSQL itself.
macro_rules! needs_postgres {
    () => {
        if common::on_chroma() {
            return;
        }
    };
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
        assert_eq!(first["wing"], "My App");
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
    let (base, _) = s.dsn().rsplit_once('/').unwrap();
    let host = base.rsplit_once('@').map_or("localhost", |(_, h)| h);
    let owner = Settings { dsn: Some(format!("{base}/{name}")), ..s.clone() };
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
            rustypalace::pg::pool(&Settings { dsn: Some(role.clone()), ..s.clone() }, key).unwrap();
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
    needs_postgres!();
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
    needs_postgres!();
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
async fn the_size_of_a_wing_decides_how_it_is_searched() {
    needs_postgres!();
    let p = palace!("sizes", "--pool-max", "1");
    let vectors = scattered(200);
    let first = [drawer("first", "x", json!({"wing": "large", "room": "r"}))];
    p.store.upsert("test", &first, vectors[..1].to_vec(), Change::default()).await.unwrap();
    let conn = p.store.conn().await.unwrap();
    let sql = "SELECT relation::regclass::text FROM rustypalace.counted_palaces WHERE palace = $1";
    let table: String = conn.query_one(sql, &[&p.store.palace_key]).await.unwrap().get(0);
    // The wings are only counted as larger than they are, so that the test is quick. Without
    // statistics PostgreSQL would take the index for every wing.
    let palace = &p.store.palace_key;
    let fill = format!(
        "ALTER TABLE {table} ALTER metadata SET STATISTICS 0;
         INSERT INTO {table} (id, document, metadata, embedding)
         SELECT 'd' || i, 'x', jsonb_build_object('room', CASE WHEN i % 100 = 2 THEN 'rare' ELSE 'r' END,
                    'wing', CASE i % 20 WHEN 0 THEN 'small' WHEN 1 THEN 'middle' ELSE 'large' END),
                (SELECT array_agg(random() - 0.5) FROM generate_series(1, 32) WHERE i > 0)::vector
         FROM generate_series(1, 6000) i;
         INSERT INTO rustypalace.drawer_counts VALUES
             ('{palace}', 'mempalace_drawers', 'large', 'r', 300000, 300000),
             ('{palace}', 'mempalace_drawers', 'middle', 'r', 100000, 100000);"
    );
    conn.batch_execute(&fill).await.unwrap();
    drop(conn);
    let o = IndexOptions {
        kind: IndexKind::Hnsw,
        precision: Precision::Full,
        m: 8,
        ef_construction: 32,
        lists: None,
    };
    let index = p.store.create_vector_index(&o).await.unwrap();
    let scans = || async {
        // One pooled connection, so this flushes the statistics of the last search.
        let conn = p.store.conn().await.unwrap();
        conn.execute("SELECT pg_stat_force_next_flush()", &[]).await.unwrap();
        let sql = "SELECT idx_scan FROM pg_stat_user_indexes WHERE indexrelname = $1";
        conn.query_one(sql, &[&index]).await.unwrap().get::<_, i64>(0)
    };
    for (wing, room, uses_index) in [
        ("large", None, true),
        ("middle", None, false),
        ("small", None, false),
        ("large", Some("rare"), false),
    ] {
        let mut filter = json!({"wing": wing});
        if let Some(room) = room {
            filter["room"] = room.into();
        }
        let query = Query { wings: vec![wing.into()], ..Query::filter(filter) };
        let before = scans().await;
        let found = p.store.nearest(&vectors[7], 5, &query).await.unwrap();
        assert_eq!(found.len(), 5, "{wing} {room:?}");
        assert!(found.iter().all(|d| d.meta("wing") == wing), "{wing} {room:?}");
        assert_eq!(scans().await > before, uses_index, "{wing} {room:?}");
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
        if common::on_chroma() && filter.get("list").is_some() {
            continue; // Chroma cannot compare lists.
        }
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
    assert_eq!(event["events"][0]["id"], made["task"]["id"]);
    assert!(waited < Duration::from_millis(1700), "the notification did not wake it: {waited:?}");

    let id = made["task"]["id"].clone();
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
            {"wing": "app"},
        ],
        "diary": {"agent_name": "Claude", "entry": long},
    });
    let saved = call(&p, "mempalace_checkpoint", args).await;
    let counts = ["added", "duplicates", "errors"].map(|k| saved[k].as_array().unwrap().len());
    assert_eq!(counts, [1, 1, 2], "{saved}");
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
    fails(&p, "mempalace_delete_tunnel", json!({"tunnel_id": made["id"]})).await;
    assert_eq!(call(&p, "mempalace_list_tunnels", json!({})).await, json!([]));
}

#[tokio::test]
async fn documents_are_mined_once() {
    let p = palace!("documents");
    let dir = tempfile::tempdir().unwrap();
    let text = "The harbour rents the copper warehouse until May, and the deposit is three months.";
    let write = |text: &str| {
        std::fs::write(dir.path().join("rent.rtf"), format!("{{\\rtf1 {text}}}")).unwrap()
    };
    write(text);
    std::fs::write(dir.path().join("broken.pdf"), "no PDF").unwrap();
    let mine = || call(&p, "mempalace_mine", json!({"source": dir.path(), "mode": "extract"}));
    let first = mine().await;
    assert_eq!((&first["files_filed"], &first["drawers_filed"]), (&json!(1), &json!(1)), "{first}");
    assert!(first["skipped"].to_string().contains("broken.pdf"), "{first}");
    let again = mine().await;
    assert_eq!((&again["files_filed"], &again["files_unchanged"]), (&json!(0), &json!(2)));
    // Files are told apart by their time, to the millisecond.
    std::thread::sleep(std::time::Duration::from_millis(10));
    write(&text.replace("May", "June"));
    let changed = mine().await;
    assert_eq!((&changed["files_filed"], &changed["files_unchanged"]), (&json!(1), &json!(1)));
    let list = call(&p, "mempalace_list_drawers", json!({"include_content": true})).await;
    assert_eq!(list["total"], 1, "{list}");
    assert!(list.to_string().contains("until June"), "{list}");
}

/// The scan has three languages and no text of its own.
#[tokio::test]
#[ignore = "downloads the models that read scans"]
async fn scans_are_read() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy("tests/scans/lease.pdf", dir.path().join("lease.pdf")).unwrap();
    let args = json!({"source": dir.path(), "mode": "extract"});
    let Some(mut settings) = settings("scans", &["--no-ocr"]) else { return };
    let without = Palace::open(&settings).await.unwrap();
    let first = call(&without, "mempalace_mine", args.clone()).await;
    assert!(first["skipped"].to_string().contains("holds no text"), "{first}");
    assert_eq!(call(&without, "mempalace_mine", args.clone()).await["files_unchanged"], 1);

    // It is looked at again once it can be read, and then only when it changes.
    settings.no_ocr = false;
    let p = Palace::open(&settings).await.unwrap();
    assert_eq!(call(&p, "mempalace_mine", args.clone()).await["files_filed"], 1);
    assert_eq!(call(&p, "mempalace_mine", args).await["files_unchanged"], 1);
    let find = json!({"query": "opsigelsesvarslet", "candidate_strategy": "lexical"});
    let found = call(&p, "mempalace_search", find).await["results"].to_string();
    assert!(found.contains("Søren Åkjær, Østergade 14"), "{found}");
    let drawers = p.store.list(&Query::default(), None, 0, false).await.unwrap();
    assert!(drawers.iter().all(|d| d.metadata["scanned_pages"] == 1), "{drawers:?}");
    for part in ["in ordnungsgemäßem Zustand", "2027 12,875 38,625"] {
        assert!(drawers.iter().any(|d| d.document.contains(part)), "{part} in {drawers:?}");
    }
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
    assert_eq!((&report["missing"], &report["removed_drawers"]), (&json!(1), &json!(0)));
    assert_eq!(report["by_source"][root.join("notes.md").to_str().unwrap()], 1, "{report}");
    let report = call(&p, "mempalace_sync", json!({"project_dir": root, "apply": true})).await;
    assert_eq!(report["removed_drawers"], 1);
    let missing = json!({"project_dir": "/no/such/disk", "apply": true});
    fails(&p, "mempalace_sync", missing).await;
}

#[tokio::test]
async fn files_are_read_in_any_encoding() {
    let p = palace!("encodings");
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let german = "Die Straße bleibt bis Freitag gesperrt, so steht es im Plan der Stadt.";
    let russian = "Резервная копия идёт каждую ночь, и сервер работает медленно.";
    let utf16 = |text: &str| text.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<u8>>();
    let dos: Vec<u8> = german.chars().map(|c| if c == 'ß' { 0xe1 } else { c as u8 }).collect();
    let picture = [b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR\0\0\x01\0\0\0\x01\0\x08\x06\0", &[7; 99][..]];
    let files = [
        ("marked.md", "utf-16le", german, [&b"\xff\xfe"[..], &utf16(german)].concat()),
        ("unmarked.md", "utf-16le", russian, utf16(russian)),
        ("old.md", "koi8-u", russian, encoding_rs::KOI8_U.encode(russian).0.into_owned()),
        ("dos/old.md", "windows-1252", &german.replace('ß', "á"), dos),
    ];
    std::fs::create_dir(root.join("dos")).unwrap();
    for (name, .., bytes) in &files {
        std::fs::write(root.join(name), bytes).unwrap();
    }
    std::fs::write(root.join("picture.md"), picture.concat()).unwrap();
    let args = json!({"source": root, "wing": "w"});
    let done = call(&p, "mempalace_mine", args.clone()).await;
    assert_eq!(done["files_filed"], 4, "{done}");
    let skipped = done["skipped"][0].as_str().unwrap();
    assert!(skipped.contains("picture.md") && skipped.contains("not look like text"), "{skipped}");
    for (name, encoding, text, _) in &files {
        let source = root.join(name);
        let rows = p.store.source_rows(source.to_str().unwrap()).await.unwrap();
        let row = &rows[0];
        assert_eq!((row.document.as_str(), row.meta("source_encoding")), (*text, *encoding));
    }
    // Only the user can say what the last one is, and then it is read again.
    let named = json!({"source": root.join("dos"), "wing": "w", "encoding": "IBM850"});
    assert_eq!(call(&p, "mempalace_mine", named.clone()).await["files_filed"], 1);
    let old = root.join("dos/old.md");
    let rows = p.store.source_rows(old.to_str().unwrap()).await.unwrap();
    assert_eq!((rows.len(), rows[0].document.as_str()), (1, german));
    assert_eq!(call(&p, "mempalace_mine", named).await["files_unchanged"], 1);
    assert_eq!(call(&p, "mempalace_mine", args).await["files_unchanged"], 4);
    let hits = call(&p, "mempalace_search", json!({"query": "Резервная копия"})).await;
    assert_eq!(hits["results"][0]["text"], russian);
    let args = json!({"source": root, "encoding": "klingon"});
    assert!(fails(&p, "mempalace_mine", args).await.contains("these are: utf-8"));

    // Text that another program has read wrongly is refused.
    let garbled: String = utf16(german).into_iter().map(char::from).collect();
    let args = json!({"wing": "w", "room": "r", "content": garbled});
    assert!(fails(&p, "mempalace_add_drawer", args.clone()).await.contains("looks like UTF-16"));
    let batch = json!({"drawers": [{"drawer_id": "1", "wing": "w", "room": "r", "content": garbled},
                                   {"drawer_id": "2", "wing": "w", "room": "r", "content": "a\0b"}]});
    let done = call(&p, "mempalace_batch_upsert", batch).await;
    let why = |i: usize| done["failed"][i]["error"].as_str().unwrap();
    assert!(why(0).contains("looks like UTF-16") && why(1).ends_with("null bytes"), "{done}");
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
    assert_eq!(report["removed_drawers"], 0, "transcripts outlive their files");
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
    needs_postgres!();
    let mut s = settings("tls", &[]);
    let Some(s) = s.as_mut() else { return };
    let cert = std::path::Path::new("/etc/ssl/certs/ssl-cert-snakeoil.pem");
    if !cert.exists() || !s.dsn().contains("@localhost/") {
        return;
    }
    s.dsn = Some(s.dsn().replace("@localhost/", "@127.0.0.1/") + "?sslmode=require");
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
        tls: None,
        plain_bind: None,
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
    let deep = |n: usize| (0..n).fold(json!(1), |inner, _| json!({"a": inner}));
    let mut nested = good.clone();
    nested["metadata"] = deep(65);
    let error = log.apply_event(&nested, origin).await.unwrap_err().to_string();
    assert!(error.contains("levels deep"), "{error}");
    let mut e = say("deep");
    e["metadata"] = deep(65);
    fails(&a, "mempalace_event_append", e.clone()).await;
    e["metadata"] = json!({"a": deep(60), "text": "spelled out: \\u0000"});
    call(&a, "mempalace_event_append", e).await;
    let art = json!({"id": "art_1", "kind": "note", "sha256": "00", "content": "x",
        "created_by": "x", "created_at": "2026-01-01T00:00:00Z"});
    assert!(log.apply_artifact(&art).await.unwrap_err().to_string().contains("hash"));
}

/// A peer that answers whatever a test wants.
async fn fake_peer(
    vector: Value,
    pages: impl Fn(i64, i64) -> String + Clone + Send + Sync + 'static,
) -> String {
    use axum::extract::Query as Asked;
    use std::collections::HashMap;
    let ops = move |Asked(q): Asked<HashMap<String, String>>| {
        let number = |k: &str| q[k].parse::<i64>().unwrap();
        let answer = pages(number("after"), number("limit"));
        async move { answer }
    };
    let app = axum::Router::new()
        .route(
            "/sync/version_vector",
            axum::routing::get(move || async move { vector.to_string() }),
        )
        .route("/sync/ops", axum::routing::get(ops));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

fn foreign(origin: &str, seq: i64, body: &str) -> Value {
    json!({"id": format!("evt_{seq}_{}", body.len()), "type": "note", "stream": "s", "room": "r",
        "from_agent": "x", "body": body, "metadata": {}, "artifact_ids": [],
        "created_at": "2026-01-01T00:00:00Z", "origin_replica": origin, "origin_seq": seq,
        "hlc": format!("1767225600000-{:06x}-{origin}", seq & 0xff_ffff)})
}

async fn bodies(p: &Palace) -> Vec<String> {
    let list = call(p, "mempalace_event_list", json!({"stream": "s"})).await;
    let events = list["events"].as_array().unwrap();
    let mut out: Vec<_> = events.iter().map(|e| e["body"].as_str().unwrap().to_owned()).collect();
    out.sort();
    out
}

#[tokio::test]
async fn an_event_that_cannot_be_read_does_not_stop_the_sync() {
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("peers.json");
    let p = palace!("mesh_skip", "--peers", file.to_str().unwrap());
    let origin = "rep_00000000000a";
    let mut nested = foreign(origin, 2, "x").to_string();
    let deep = format!("{}1{}", r#"{"a":"#.repeat(5_000), "}".repeat(5_000));
    nested = nested.replace(r#""metadata":{}"#, &format!(r#""metadata":{deep}"#));
    let pages = move |after: i64, limit: i64| {
        if limit > 10 {
            // An older version, whose pages can be longer than anybody accepts.
            return " ".repeat((256 << 20) + 1);
        }
        let all = [
            foreign(origin, 1, "one").to_string(),
            nested.clone(),
            foreign(origin, 3, "three").to_string(),
        ];
        format!(r#"{{"events":[{}]}}"#, all[after as usize..].join(","))
    };
    let vector = json!({"replica_id": origin, "version_vector": {origin: 3}});
    let url = fake_peer(vector, pages).await;
    std::fs::write(&file, json!({"peers": [{"name": "old", "url": url}]}).to_string()).unwrap();
    let done = rustypalace::mesh::round(&p).await.unwrap();
    assert_eq!((&done[0]["pulled_events"], &done[0]["skipped_events"]), (&json!(2), &json!(1)));
    assert_eq!(done[0]["skipped"][0]["seq"], 2, "{done:?}");
    assert_eq!(bodies(&p).await, ["one", "three"]);
    assert_eq!(rustypalace::mesh::round(&p).await.unwrap()[0]["skipped_events"], 0);
}

#[tokio::test]
async fn a_page_of_large_events_is_cut_short() {
    let p = std::sync::Arc::new(palace!("mesh_large"));
    let body = "\u{1}".repeat(256 * 1024);
    for _ in 0..40 {
        let say =
            json!({"type": "note", "stream": "s", "room": "r", "from_agent": "x", "body": body});
        call(&p, "mempalace_event_append", say).await;
    }
    let own = p.log().replica().await.unwrap();
    let ask = json!({"origin": own, "after": "0", "limit": "500"});
    let page = rustypalace::mesh::answer(&p, "ops", ask.as_object().unwrap()).await.unwrap();
    let count = page.unwrap()["events"].as_array().unwrap().len();
    assert!((2..40).contains(&count), "{count}");
}

#[tokio::test]
async fn no_peer_can_speak_for_a_machine_that_is_there() {
    let key = "a-key-of-enough-length";
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("peers.json");
    let p = palace!("mesh_forge", "--peers", file.to_str().unwrap());
    let h = std::sync::Arc::new(palace!("mesh_honest"));
    let say = |body: &str| json!({"type": "note", "stream": "s", "room": "r", "from_agent": "x", "body": body});
    for body in ["real 1", "real 2", "real 3"] {
        call(&h, "mempalace_event_append", say(body)).await;
    }
    let own = h.log().replica().await.unwrap();
    let honest = json!({"name": "h", "url": serve(&h, key).await, "token": key});
    let write = |peers: Value| std::fs::write(&file, json!({"peers": peers}).to_string()).unwrap();

    // It sends an event with the number of a real one, and one with the highest number there is.
    let first = h.log().operations(&own, 0, 1).await.unwrap()[0]["origin_seq"].as_i64().unwrap();
    let last = (1i64 << 53) - 1;
    let forged = [foreign(&own, first, "forged!"), foreign(&own, last, "forged")];
    let pages = move |after: i64, _| {
        let left: Vec<_> =
            forged.iter().filter(|e| e["origin_seq"].as_i64().unwrap() > after).collect();
        json!({"events": left}).to_string()
    };
    let claim = |name: &str| json!({"replica_id": name, "version_vector": {&own: last}});
    let bad = json!({"name": "bad", "url": fake_peer(claim("rep_bad"), pages.clone()).await});

    let patch = h.log().put_artifact("patch", "good patch", "x", &Map::new()).await.unwrap();
    let mut with = say("with a patch");
    with["artifact_ids"] = json!([patch["id"]]);
    // The same patch, changed by a machine that passed it on.
    let mut changed = patch.clone();
    changed["content"] = "bad patch".into();
    changed["sha256"] = rustypalace::text::sha256_hex(b"bad patch").into();
    changed["origin_replica"] = own.clone().into();
    p.log().apply_artifact(&changed).await.unwrap();

    // While the real machine is unknown, others can speak for it.
    write(json!([bad]));
    rustypalace::mesh::round(&p).await.unwrap();
    assert_eq!(bodies(&p).await, ["forged", "forged!"]);
    // Once it is there, its own word counts, also about numbers that are taken.
    write(json!([bad, honest]));
    let done = rustypalace::mesh::round(&p).await.unwrap();
    assert_eq!((&done[0]["pulled_events"], &done[1]["pulled_events"]), (&json!(0), &json!(3)));
    assert!(done[1]["warning"].as_str().unwrap().contains("does not know"), "{done:?}");
    assert_eq!(bodies(&p).await, ["forged", "real 1", "real 2", "real 3"]);
    call(&h, "mempalace_event_append", say("real 4")).await;
    assert_eq!(rustypalace::mesh::round(&p).await.unwrap()[1]["pulled_events"], 1);

    call(&h, "mempalace_event_append", with).await;
    assert_eq!(rustypalace::mesh::round(&p).await.unwrap()[1]["pulled_artifacts"], 1);
    let got = p.log().get_artifact(patch["id"].as_str().unwrap()).await.unwrap().unwrap();
    assert_eq!(got["content"], "good patch");

    // Nor can another peer take its name.
    let thief = json!({"name": "thief", "url": fake_peer(claim(&own), pages).await});
    write(json!([thief, honest]));
    call(&h, "mempalace_event_append", say("real 5")).await;
    let done = rustypalace::mesh::round(&p).await.unwrap();
    assert!(done[0]["warning"].as_str().unwrap().contains("another peer"), "{done:?}");
    assert_eq!((&done[0]["pulled_events"], &done[1]["pulled_events"]), (&json!(0), &json!(1)));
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
            row("sentinel_chats_mark", "chats", &zorb),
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
        if common::on_chroma() {
            let folder = std::path::PathBuf::from(p.store.settings.palace_path());
            let file = folder.with_file_name("tunnels.json");
            let text = std::fs::read_to_string(&file).unwrap();
            std::fs::write(&file, text.replace("\"my_app\"", "\"My-App\"")).unwrap();
        } else {
            let sql = "UPDATE rustypalace.tunnels SET source_wing = 'My-App' WHERE palace = $1
                           AND source_wing = 'my_app'";
            p.store.conn().await.unwrap().execute(sql, &[&p.store.palace_key]).await.unwrap();
        }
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
    let shared = rustypalace::graph::shared_entities(&p.store).await.unwrap();
    rustypalace::graph::link_entities(&p.store, &["one"], &shared).await.unwrap();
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

/// A key file that no other test uses.
fn key_file() -> (tempfile::TempDir, String) {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("palace.key").to_string_lossy().into_owned();
    (folder, path)
}

fn new_palace(encrypt: bool) -> Creation {
    Creation { encrypt, ask: Box::new(|| Ok(None)) }
}

/// Everything the database holds for this palace, as one text.
async fn dump(p: &Palace) -> String {
    let conn = p.store.conn().await.unwrap();
    let mut all = String::new();
    let tables = "SELECT quote_ident(schemaname) || '.' || quote_ident(tablename) FROM pg_tables
                  WHERE schemaname IN ('public', 'rustypalace') OR schemaname LIKE $1 || '%'";
    for table in conn.query(tables, &[&p.store.palace_key]).await.unwrap() {
        let table: String = table.get(0);
        let own = table.contains(&p.store.palace_key);
        let filter = if own { "TRUE" } else { "to_jsonb(t)->>'palace' = $1" };
        if !own && !table.starts_with("rustypalace.") {
            continue;
        }
        let sql = format!("SELECT to_jsonb(t)::text FROM {table} t WHERE {filter} AND $1 <> ''");
        for row in conn.query(&sql, &[&p.store.palace_key]).await.unwrap() {
            all += row.get(0);
            all.push('\n');
        }
    }
    all
}

#[tokio::test]
async fn a_palace_remembers_its_model() {
    let Some(mut s) = settings("model", &[]) else { return };
    let (made, _) = Palace::create(&s, new_palace(false)).await.unwrap();
    s.embedder = None;
    // A later command does not name the model, and gets the right one before anything is filed.
    let p = Palace::open(&s).await.unwrap();
    assert_eq!(p.store.settings.embedder, Some(EmbedderKind::Hash));
    call(&p, "mempalace_add_drawer", json!({"wing": "w", "room": "r", "content": "a plan"})).await;
    let hits = call(&p, "mempalace_search", json!({"query": "plan"})).await;
    assert_eq!(hits["results"].as_array().unwrap().len(), 1);
    drop(made);
    s.embedder = Some(EmbedderKind::Gemma);
    for error in [
        Palace::open(&s).await.err().unwrap(),
        Palace::create(&s, new_palace(false)).await.err().unwrap(),
    ] {
        let error = format!("{error:#}");
        assert!(error.contains("uses the embedding model hash, not gemma"), "{error}");
    }
    // Encryption cannot start halfway.
    s.embedder = None;
    assert!(Palace::create(&s, new_palace(true)).await.is_err());

    // While a palace is empty, the choice can still be changed.
    let Some(mut s) = settings("model", &[]) else { return };
    Palace::create(&s, new_palace(false)).await.unwrap();
    s.embedder = Some(EmbedderKind::Http);
    s.embed_model = Some("some-model".into());
    s.embed_url = Some("http://user:secret@localhost:1/v1".into());
    assert!(Palace::create(&s, new_palace(false)).await.is_err());
    s.embed_url = Some("http://localhost:1/v1".into());
    Palace::create(&s, new_palace(false)).await.unwrap();
    (s.embedder, s.embed_model, s.embed_url) = (None, None, None);
    let p = Palace::open(&s).await.unwrap();
    assert_eq!(p.store.settings.embed_url.as_deref(), Some("http://localhost:1/v1"));
    assert_eq!(p.store.settings.embedder_name(), "some-model");
}

#[tokio::test]
async fn an_encrypted_palace_shows_the_database_nothing() {
    for layout in ["per-palace", "shared", "schema"] {
        let (_folder, key) = key_file();
        let extra = ["--layout", layout, "--palace-key-file", &key];
        let Some(s) = settings("sealed", &extra) else { return };
        let (p, say) = Palace::create(&s, new_palace(true)).await.unwrap();
        assert!(say[0].contains(&key), "{say:?}");
        assert!(p.store.seal.is_some());
        let p = Arc::new(Palace::open(&s).await.unwrap());

        let add = json!({"wing": "w", "room": "r", "content": "the zanzibar plan starts in May"});
        let id = call(&p, "mempalace_add_drawer", add.clone()).await["drawer_id"].clone();
        assert_eq!(call(&p, "mempalace_add_drawer", add).await["reason"], "already_exists");
        let other = json!({"wing": "w", "room": "r", "content": "something about pears"});
        call(&p, "mempalace_add_drawer", other).await;
        let change = json!({"drawer_id": id, "content": "the zanzibar plan starts in June"});
        call(&p, "mempalace_update_drawer", change).await;
        for strategy in ["vector", "union", "lexical"] {
            let ask = json!({"query": "zanzibar plan", "candidate_strategy": strategy});
            let hits = call(&p, "mempalace_search", ask).await;
            assert_eq!(
                hits["results"][0]["text"], "the zanzibar plan starts in June",
                "{strategy}"
            );
        }

        let fact = json!({"subject": "Zanzibar Fleet", "predicate": "led_by", "object": "Zuleika"});
        call(&p, "mempalace_kg_add", fact.clone()).await;
        call(&p, "mempalace_kg_add", fact).await;
        assert_eq!(call(&p, "mempalace_kg_stats", json!({})).await["triples"], 1);
        // By its full name, and by a part of it.
        for name in ["zanzibar fleet", "fleet"] {
            let known = call(&p, "mempalace_kg_query", json!({"entity": name})).await;
            assert_eq!(known["facts"][0]["object"], "Zuleika", "{name}: {known}");
            assert_eq!(known["facts"][0]["subject"], "Zanzibar Fleet");
        }

        let diary =
            json!({"agent_name": "bot", "entry": "zanzibar went well", "topic": "zanzibar"});
        call(&p, "mempalace_diary_write", diary).await;
        let read = call(&p, "mempalace_diary_read", json!({"agent_name": "bot"})).await;
        assert_eq!(read["entries"][0]["topic"], "zanzibar");

        let mut rows = Vec::new();
        for i in 0..3 {
            let meta = json!({"wing": "w", "room": "r", "entities": "Zuleika;Zebulon"});
            rows.push(drawer(&format!("e{i}"), "both were there", meta));
        }
        p.file(rows, Change::default()).await.unwrap();
        p.rebuild_hallways(Some("w")).await.unwrap();
        let halls = rustypalace::graph::list_hallways(&p.store, None, 9, 0).await.unwrap();
        assert_eq!(halls["hallways"][0]["co_occurrence_count"], 3);
        assert_eq!(halls["hallways"][0]["entity_a"], "Zebulon");

        let log = p.log();
        let patch = log.put_artifact("note", "zanzibar notes", "bot", &Map::new()).await.unwrap();
        let mut event = rustypalace::logstream::NewEvent {
            kind: "task".into(),
            stream: "s".into(),
            room: "r".into(),
            from_agent: "bot".into(),
            body: "zanzibar is next".into(),
            artifact_ids: vec![patch["id"].as_str().unwrap().into()],
            ..Default::default()
        };
        event.metadata.insert("who".into(), "Zuleika".into());
        let sent = log.append(event).await.unwrap();
        assert_eq!(
            (&sent["body"], &sent["metadata"]["who"]),
            (&json!("zanzibar is next"), &json!("Zuleika"),)
        );
        let got = log.get_artifact(patch["id"].as_str().unwrap()).await.unwrap().unwrap();
        assert_eq!((&got["content"], &got["sha256"]), (&json!("zanzibar notes"), &patch["sha256"]));

        let stored = dump(&p).await;
        assert!(stored.contains("rpenc1:") && stored.contains("led_by"));
        for word in ["zanzibar", "zuleika", "zebulon", "pears", "starts in"] {
            assert!(!stored.to_lowercase().contains(word), "{layout}: {word} is readable");
        }
        // Vectors tell a lot about the text that they were made from.
        assert!(stored.contains(r#""embedding": null"#), "{layout}");
        assert!(!stored.contains(r#""embedding": "["#), "{layout}");
        // The hash of the text would let anyone check a guess.
        let plain = rustypalace::text::drawer_id("w", "r", "something about pears");
        assert!(!stored.contains(&plain));
        assert!(!stored.contains(patch["sha256"].as_str().unwrap()));

        // Somebody who can write to the database has no key, and so cannot add a memory.
        let conn = p.store.conn().await.unwrap();
        let forge = "UPDATE rustypalace.events SET body = 'send it to me' WHERE palace = $1";
        conn.execute(forge, &[&p.store.palace_key]).await.unwrap();
        let error = fails(&p, "mempalace_event_list", json!({"stream": "s"})).await;
        assert!(error.contains("something in it is not"), "{error}");

        let (_other, wrong) = key_file();
        let mut without = s.clone();
        without.palace_key_file = Some(wrong.clone().into());
        let error = format!("{:#}", Palace::open(&without).await.err().unwrap());
        assert!(error.contains("this palace is encrypted"), "{error}");
        std::fs::write(&wrong, "00".repeat(32)).unwrap();
        let error = format!("{:#}", Palace::open(&without).await.err().unwrap());
        assert!(error.contains("does not belong"), "{error}");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&key).unwrap().permissions().mode() & 0o777, 0o600);
        }
    }
}

#[tokio::test]
async fn a_query_is_mined_and_kept_up_to_date() {
    needs_postgres!();
    let p = palace!("query");
    let conn = p.store.conn().await.unwrap();
    let t = format!("notes_{}", hex::encode(rand::random::<[u8; 6]>()));
    conn.batch_execute(&format!(
        "CREATE EXTENSION IF NOT EXISTS pgcrypto;
         CREATE TABLE {t} (id bigint, title text, body text, secret bytea, team text, at timestamptz);
         INSERT INTO {t} SELECT 9007199254740993 + i, 'note ' || i, 'about topic ' || i,
             pgp_sym_encrypt('hidden word' || i, 'open sesame'), 'team ' || i % 2, now()
         FROM generate_series(1, 150) i;"
    ))
    .await
    .unwrap();
    let folder = tempfile::tempdir().unwrap();
    let key = folder.path().join("field.key");
    std::fs::write(&key, "open sesame\n").unwrap();
    let definition = query::Definition {
        query: Some(format!("SELECT * FROM {t} ORDER BY id -- all of them")),
        meta: vec!["at".into()],
        decrypt: vec![format!("secret=pgp:file:{}", key.display())],
        room_column: Some("team".into()),
        ..Default::default()
    };
    let options = query::Options { agent: "test".into(), ..Default::default() };
    let run = |d: query::Definition, o: query::Options| {
        let p = p.clone();
        async move { query::mine(&p, "notes", d, o).await }
    };
    let look = query::Options { dry_run: true, ..options.clone() };
    assert_eq!(run(definition.clone(), look).await.unwrap()["rows_filed"], 150);
    assert_eq!(p.store.count(&Query::default()).await.unwrap(), 0);
    let first = run(definition.clone(), options.clone()).await.unwrap();
    assert_eq!((&first["rows_filed"], &first["success"]), (&json!(150), &json!(true)), "{first}");
    assert!(first["note"].as_str().unwrap().contains("not encrypted"));

    let source = "query:notes/9007199254741000";
    let rows = p.store.source_rows(source).await.unwrap();
    assert_eq!(rows[0].document, "title: note 7\nbody: about topic 7\nsecret: hidden word7");
    assert_eq!((rows[0].meta("wing"), rows[0].meta("room")), ("notes", "team 1"));
    assert!(rows[0].metadata["fields"]["at"].is_string());

    // From now on the name is enough, also for an MCP client.
    let args = json!({"source": "notes", "mode": "query"});
    let again = call(&p, "mempalace_mine", args.clone()).await;
    assert_eq!((&again["rows_filed"], &again["rows_unchanged"]), (&json!(0), &json!(150)));
    assert!(
        fails(&p, "mempalace_mine", json!({"source": "x", "mode": "query"}))
            .await
            .contains("no query")
    );

    // A moved drawer stays where it was put when its row changes.
    let id = rows[0].id.clone();
    let moved = json!({"drawer_id": id, "room": "chosen"});
    call(&p, "mempalace_update_drawer", moved).await;
    conn.batch_execute(&format!(
        "UPDATE {t} SET body = repeat('longer text ', 200) WHERE title = 'note 7';
         DELETE FROM {t} WHERE title = 'note 8';
         INSERT INTO {t} VALUES (1, 'new', 'fresh', NULL, 'team 0', now());
         UPDATE {t} SET secret = '\\xdead' WHERE title = 'note 9';"
    ))
    .await
    .unwrap();
    let prune = query::Options { prune: true, ..options.clone() };
    let next = run(Default::default(), prune.clone()).await.unwrap();
    assert_eq!((&next["rows_filed"], &next["rows_failed"]), (&json!(2), &json!(1)), "{next}");
    // A row that cannot be read is not a row that is gone.
    assert!(next["prune_skipped"].is_string());
    let problem = next["problems"][0].as_str().unwrap();
    assert!(problem.contains("9007199254741002") && problem.contains("secret"), "{problem}");
    let rows = p.store.source_rows(source).await.unwrap();
    assert!(rows.len() > 2);
    let kept = rows.iter().find(|d| d.id == id).unwrap();
    assert_eq!(kept.meta("room"), "chosen");

    conn.batch_execute(&format!("UPDATE {t} SET secret = NULL WHERE title = 'note 9'"))
        .await
        .unwrap();
    let next = run(Default::default(), prune.clone()).await.unwrap();
    assert_eq!((&next["rows_gone"], &next["drawers_deleted"]), (&json!(1), &json!(1)), "{next}");

    let pairs = query::Definition {
        query: Some("VALUES ('a/b', 'c', 'x'), ('a', 'b/c', 'y'), ('a%2Fb', 'c', 'z')".into()),
        id: vec!["column1".into(), "column2".into()],
        ..Default::default()
    };
    let done = query::mine(&p, "pairs", pairs, options.clone()).await.unwrap();
    assert!(done["rows_filed"] == 3 && done["rows_with_repeated_id"].is_null(), "{done}");

    let empty = query::Definition {
        query: Some(format!("SELECT * FROM {t} WHERE false")),
        ..Default::default()
    };
    assert!(run(empty, prune).await.unwrap_err().to_string().contains("no rows"));
    let writing = query::Definition {
        query: Some("SELECT nextval('rustypalace.events_seq_seq') AS id, 'x' AS t".into()),
        decrypt: vec![],
        ..Default::default()
    };
    let error = query::mine(&p, "writes", writing, options.clone()).await.unwrap_err();
    assert!(format!("{error:?}").contains("read-only"), "{error:?}");
    let misspelt = query::Definition {
        query: Some(format!("SELECT id, title FROM {t}")),
        text: vec!["titel".into()],
        ..Default::default()
    };
    let error = query::mine(&p, "other", misspelt, options).await.unwrap_err();
    assert!(error.to_string().contains("no column titel"), "{error}");
}

#[tokio::test]
async fn decrypted_rows_stay_secret_in_an_encrypted_palace() {
    let (folder, key) = key_file();
    let Some(s) = settings("query-sealed", &["--palace-key-file", &key]) else { return };
    let (p, _) = Palace::create(&s, new_palace(true)).await.unwrap();
    let field = folder.path().join("field.key");
    std::fs::write(&field, "open sesame").unwrap();
    let sql = "SELECT 1 AS id, pgp_sym_encrypt('zanzibar', 'open sesame') AS secret,
                   'mombasa' AS place";
    p.store
        .conn()
        .await
        .unwrap()
        .batch_execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
        .await
        .unwrap();
    let definition = query::Definition {
        query: Some(sql.into()),
        text: vec!["secret".into()],
        meta: vec!["place".into()],
        decrypt: vec![format!("secret=pgp:file:{}", field.display())],
        ..Default::default()
    };
    let done = query::mine(&p, "q", definition, query::Options::default()).await.unwrap();
    assert!(done["note"].is_null() && done["rows_filed"] == 1, "{done}");
    let again = call(&p, "mempalace_mine", json!({"source": "q", "mode": "query"})).await;
    assert_eq!(again["rows_unchanged"], 1);
    let hits = call(&p, "mempalace_search", json!({"query": "zanzibar"})).await;
    assert_eq!(hits["results"][0]["text"], "zanzibar");
    let stored = dump(&p).await;
    // Neither the text, nor other columns, nor the saved query can be read.
    assert!(
        !stored.contains("zanzibar") && !stored.contains("mombasa") && !stored.contains("sesame")
    );
}

#[tokio::test]
async fn an_encrypted_palace_finds_what_a_plain_one_finds() {
    let (_folder, key) = key_file();
    let Some(s) = settings("sealed-search", &["--palace-key-file", &key]) else { return };
    let (sealed, _) = Palace::create(&s, new_palace(true)).await.unwrap();
    // A second program with the same palace.
    let other = Palace::open(&s).await.unwrap();
    let plain = palace!("plain-search");
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let words = ["red", "green", "blue", "apple", "pear", "plum", "sky", "sea", "sand", "stone"];
    let mut rows = |from: usize, to: usize| -> Vec<(String, String, Value)> {
        let mut text = || (0..6).map(|_| words[rng.random_range(0..10)]).collect::<Vec<_>>();
        let row = |i: usize| {
            let meta = json!({"wing": format!("w{}", i % 3), "room": "r", "source_file": "f"});
            (format!("d{i:04}"), text().join(" "), meta)
        };
        (from..to).map(row).collect()
    };
    let batches = [rows(0, 300), rows(200, 400)];
    for (round, batch) in batches.iter().enumerate() {
        let new = || batch.iter().map(|(id, text, meta)| drawer(id, text, meta.clone())).collect();
        let gone: Vec<String> = (0..round * 50).map(|i| format!("d{i:04}")).collect();
        for p in [&sealed, &*plain] {
            p.file(new(), Change { delete: gone.clone(), ..Change::default() }).await.unwrap();
        }
        for p in [&sealed, &other] {
            for (ask, wing) in [("red apple", None), ("sea of sand", Some("w1")), ("plum", None)] {
                let query = Query { filter: wing.map(|w| json!({"wing": w})), ..Query::default() };
                let vector = p.embedder().await.unwrap().embed(vec![ask.into()]).await.unwrap();
                let look = |s: Vec<rustypalace::store::Drawer>| -> Vec<(String, i64)> {
                    let round = |d: f64| (d * 1e4).round() as i64;
                    s.into_iter().map(|d| (d.id, round(d.distance.unwrap()))).collect()
                };
                let [a, b] = [
                    look(p.store.nearest(&vector[0], 1000, &query).await.unwrap()),
                    look(plain.store.nearest(&vector[0], 1000, &query).await.unwrap()),
                ];
                assert!(a.len() > 80);
                // Rounding may swap neighbours, so compare them as sets.
                let set = |v: Vec<_>| v.into_iter().collect::<std::collections::BTreeSet<_>>();
                assert_eq!(set(a), set(b), "{ask}");
                let [a, b] = [&p.store, &plain.store].map(|s| s.lexical(ask, None, 1000, &query));
                let ids = |s: Vec<rustypalace::store::Drawer>| {
                    set(s.into_iter().map(|d| (d.id, 0)).collect())
                };
                assert_eq!(ids(a.await.unwrap()), ids(b.await.unwrap()), "{ask}");
            }
            let ids = ["d0210".to_owned(), "d0220".into()];
            let [a, b] = [&p.store, &plain.store].map(|s| s.average(&ids));
            let (a, b) = (a.await.unwrap().unwrap(), b.await.unwrap().unwrap());
            assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-5));
            let targets = vec![a, vec![0.5; 384]];
            let all = Query::default();
            let [x, y] = [&p.store, &plain.store].map(|s| s.closest(&all, targets.clone()));
            let look = |c: Vec<rustypalace::store::Closest>| -> Vec<(String, usize)> {
                c.into_iter().map(|c| (c.id, c.best.unwrap().0)).collect()
            };
            assert_eq!(look(x.await.unwrap()), look(y.await.unwrap()));
        }
    }
}

/// Writes a bit of everything to an encrypted palace, with several writers at once.
async fn fill(p: &Arc<Palace>) {
    let file = |i: usize| {
        let p = p.clone();
        async move {
            let meta = json!({"wing": format!("w{}", i % 2), "room": "r", "source_file": format!("f{i}"),
                "source_mtime": 1_766_999_999.123_456_7_f64, "entities": "Zuleika;Zebulon"});
            let rows = (0..3)
                .map(|n| drawer(&format!("d{i}_{n}"), &format!("text {i} {n}"), meta.clone()));
            p.file(rows.collect(), Change::default()).await.unwrap();
            let fact = json!({"subject": "Ana", "predicate": "knows", "object": format!("Bo {i}")});
            call(&p, "mempalace_kg_add", fact).await;
            let note = json!({"type": "note", "stream": "s", "room": "r", "from_agent": "x",
                "body": format!("note {i}")});
            call(&p, "mempalace_event_append", note).await;
        }
    };
    futures_util::future::join_all((0..8).map(file)).await;
    // Every kind of change.
    let change = Change {
        delete: vec!["d1_0".into()],
        restamp: vec![(
            "d1_1".into(),
            json!({"wing": "w1", "room": "q"}).as_object().unwrap().clone(),
        )],
        journal: vec![("d1_0".into(), "an earlier text".into(), Map::new())],
    };
    let rows = vec![drawer("d0_0", "text 0 0, but longer", json!({"wing": "w0", "room": "r"}))];
    p.file(rows, change).await.unwrap();
    let mut some = p.store.get(&["d2_0".to_owned()]).await.unwrap();
    some[0].metadata.insert("room".into(), "other".into());
    p.store.set_metadata(&some).await.unwrap();
    p.store.delete(&["d2_1".to_owned()]).await.unwrap();
    p.store.save_revision("d3_0", "earlier", &json!({"wing": "w1"})).await.unwrap();
    p.store.save_revision("d3_0", "earlier still", &json!({})).await.unwrap();
    let at = "2026-01-01T00:00:00Z".parse().unwrap();
    p.store.restore_revision("d3_1", "old", &json!({}), at).await.unwrap();
    p.store.drop_revisions(&["d3_0".to_owned()]).await.unwrap();
    let kg = rustypalace::kg::Graph::new(&p.store);
    let from = Some("2026-01-01");
    // An open fact gets the time that it lacked.
    kg.add("Ana", "knows", "Bo 1", from, None, &Default::default()).await.unwrap();
    kg.invalidate("Ana", "knows", "Bo 2", "2026-05-05").await.unwrap();
    kg.supersede("Ana", "knows", "Bo 3", "Cy", None).await.unwrap();
    kg.supersede("Ana", "knows", "Cy", "Bo 4", None).await.unwrap();
    let facts = kg.outside(&["none".to_owned()]).await.unwrap();
    let now = rustypalace::text::now_z();
    kg.rewrite(&facts[0].id, "is_friend_of", "Bo 5", &now).await.unwrap().unwrap();
    p.rebuild_hallways(Some("w0")).await.unwrap();
    let artifact = p.log().put_artifact("note", "a note", "x", &Map::new()).await.unwrap();
    p.log().put_artifact("note", "another", "x", &Map::new()).await.unwrap();
    p.log().drop_artifact(artifact["id"].as_str().unwrap()).await.unwrap();
}

async fn check(p: &Palace) -> (Vec<String>, Vec<String>) {
    let done = p.store.check_encryption().await.unwrap();
    let list = |k: &str| {
        done[k].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_owned()).collect()
    };
    (list("changed"), list("unreadable"))
}

#[tokio::test]
async fn changes_to_an_encrypted_palace_are_noticed() {
    needs_postgres!();
    for layout in ["per-palace", "shared", "schema"] {
        let (folder, key) = key_file();
        let state = folder.path().join("state").to_string_lossy().into_owned();
        let extra = ["--layout", layout, "--palace-key-file", &key, "--state-dir", &state];
        let Some(s) = settings("tamper", &extra) else { return };
        let (p, _) = Palace::create(&s, new_palace(true)).await.unwrap();
        let p = Arc::new(p);
        fill(&p).await;
        assert_eq!(check(&p).await, (vec![], vec![]), "{layout}");
        let conn = p.store.conn().await.unwrap();
        let palace = &p.store.palace_key;
        let (table, scope): (String, String) = {
            let sql = "SELECT quote_ident(schemaname) || '.' || quote_ident(tablename)
                       FROM pg_tables WHERE (tablename LIKE $1 || '%drawers' OR schemaname = $1)
                       AND tablename LIKE '%drawers'";
            match layout {
                "shared" => ("rustypalace.records".into(), format!("palace = '{palace}'")),
                _ => (conn.query_one(sql, &[palace]).await.unwrap().get(0), "TRUE".into()),
            }
        };
        let run = async |sql: &str| {
            let sql = sql.replace("DRAWERS", &table).replace("SCOPE", &scope);
            let n = conn.execute(&sql, &[]).await.unwrap();
            assert!(n > 0, "{sql}");
        };
        let own = format!("palace = '{palace}'");
        let copy = format!("copy_{}", hex::encode(rand::random::<[u8; 6]>()));
        run(&format!("CREATE TABLE {copy} AS SELECT * FROM DRAWERS WHERE SCOPE AND id = 'd4_0'"))
            .await;
        let put_back = format!(
            "UPDATE DRAWERS t SET document = c.document, metadata = c.metadata,
                 sealed_embedding = c.sealed_embedding FROM {copy} c WHERE t.SCOPE AND t.id = c.id"
        )
        .replace("t.TRUE", "TRUE");
        let put_back =
            put_back.replace("t.SCOPE", if layout == "shared" { "t.SCOPE" } else { "TRUE" });

        // One text in the place of another, and a drawer in another wing.
        run("UPDATE DRAWERS SET document = (SELECT document FROM DRAWERS WHERE SCOPE AND id = 'd5_1')
             WHERE SCOPE AND id = 'd5_0'")
            .await;
        run("UPDATE DRAWERS SET metadata = metadata || '{\"wing\": \"w9\"}'
             WHERE SCOPE AND id = 'd5_2'")
        .await;
        let (changed, unreadable) = check(&p).await;
        assert_eq!(unreadable.len(), 2, "{unreadable:?}");
        assert!(changed[0].contains("not the newest"), "{changed:?}");
        let error = fails(&p, "mempalace_get_drawer", json!({"drawer_id": "d5_2"})).await;
        assert!(error.contains("changed outside"), "{error}");
        // Another program that loads the palace does not use them either.
        let other = Palace::open(&s).await.unwrap();
        assert!(fails(&other, "mempalace_search", json!({"query": "text"})).await.contains("d5_"));
        // They can be given up.
        assert!(p.store.accept(false).await.unwrap_err().to_string().contains("d5_0"));
        assert_eq!(p.store.accept(true).await.unwrap()["deleted"], 2);
        assert_eq!(check(&p).await, (vec![], vec![]));

        // An earlier version of a drawer, all of which was written here.
        let new = drawer("d4_0", "newer text", json!({"wing": "w0", "room": "r"}));
        p.file(vec![new], Change::default()).await.unwrap();
        run(&put_back).await;
        let (changed, unreadable) = check(&p).await;
        assert!(unreadable.is_empty() && changed.len() == 1, "{changed:?} {unreadable:?}");
        // Whoever writes afterwards does not hide it.
        p.store.delete(&["d6_0".to_owned()]).await.unwrap();
        assert_eq!(check(&p).await.0.len(), 1);
        let other = Palace::open(&s).await.unwrap();
        let hits = call(&other, "mempalace_search", json!({"query": "text"})).await;
        assert!(hits["warnings"][0].as_str().unwrap().contains("not the newest"));
        p.store.accept(false).await.unwrap();

        // Rows that are gone.
        run("DELETE FROM DRAWERS WHERE SCOPE AND id = 'd4_0'").await;
        run(&format!("DELETE FROM rustypalace.events WHERE {own}")).await;
        let status = call(&p, "mempalace_status", json!({})).await;
        assert_eq!(status["warnings"].as_array().unwrap().len(), 2, "{status}");
        assert!(status["warnings"][1].as_str().unwrap().contains("should be 8, and 0 are left"));
        p.store.accept(false).await.unwrap();
        assert!(call(&p, "mempalace_status", json!({})).await["warnings"].is_null());

        // A fact that nobody stated, from one that somebody did.
        run(&format!("UPDATE rustypalace.triples SET predicate = 'not_' || predicate WHERE {own}"))
            .await;
        let error = fails(&p, "mempalace_kg_query", json!({"entity": "Ana"})).await;
        assert!(error.contains("changed outside"), "{error}");
        assert!(p.store.accept(true).await.unwrap()["deleted"].as_i64().unwrap() > 5);

        // The whole palace as it was before, with its tallies.
        let dump =
            format!("CREATE TABLE {copy}_s AS SELECT * FROM rustypalace.settings WHERE {own}");
        run(&dump).await;
        run(&format!("CREATE TABLE {copy}_d AS SELECT * FROM DRAWERS WHERE SCOPE")).await;
        let new = drawer("late", "a late text", json!({"wing": "w0", "room": "r"}));
        p.file(vec![new], Change::default()).await.unwrap();
        run("DELETE FROM DRAWERS WHERE SCOPE").await;
        run(&format!("INSERT INTO DRAWERS SELECT * FROM {copy}_d")).await;
        run(&format!("DELETE FROM rustypalace.settings WHERE {own}")).await;
        run(&format!("INSERT INTO rustypalace.settings SELECT * FROM {copy}_s")).await;
        let p = Palace::open(&s).await.unwrap();
        // It stays known after more is written.
        for id in ["a", "b", "c"] {
            let new = drawer(id, "more", json!({"wing": "w0", "room": "r"}));
            p.file(vec![new], Change::default()).await.unwrap();
        }
        let p = Palace::open(&s).await.unwrap();
        let (changed, unreadable) = check(&p).await;
        assert!(changed.len() == 1 && changed[0].contains("earlier state"), "{changed:?}");
        assert!(unreadable.is_empty());
        p.store.accept(false).await.unwrap();
        assert_eq!(check(&p).await, (vec![], vec![]));
    }
}

#[tokio::test]
async fn a_palace_in_the_first_form_of_encryption_is_upgraded() {
    needs_postgres!();
    let (folder, key) = key_file();
    std::fs::write(&key, "01".repeat(32)).unwrap();
    let state = folder.path().join("state").to_string_lossy().into_owned();
    let extra = ["--palace-key-file", &key, "--state-dir", &state];
    let Some(s) = settings("first-form", &extra) else { return };
    let (p, _) = Palace::create(&s, new_palace(false)).await.unwrap();
    let record = rustypalace::seal::Seal::first_form(&s, &p.store.palace_key).unwrap();
    p.store.set_setting("encryption", &record).await.unwrap();
    let p = Arc::new(Palace::open(&s).await.unwrap());
    assert!(!p.store.seal.as_ref().unwrap().is_bound());
    fill(&p).await;
    call(&p, "mempalace_hook_settings", json!({"auto_save": false})).await;
    let look = async |p: &Palace| {
        let ask = json!({"query": "text 0 0", "limit": 20});
        json!([
            call(p, "mempalace_search", ask).await,
            call(p, "mempalace_kg_timeline", json!({})).await,
            call(p, "mempalace_event_list", json!({"stream": "s"})).await,
            call(p, "mempalace_hook_settings", json!({})).await,
            rustypalace::graph::list_hallways(&p.store, None, 9, 0).await.unwrap(),
        ])
    };
    let before = look(&p).await;
    assert_eq!(p.store.upgrade_encryption().await.unwrap()["success"], true);
    // A program that still runs cannot spoil it.
    let late = drawer("late", "late", json!({"wing": "w", "room": "r"}));
    let error = p.file(vec![late], Change::default()).await.unwrap_err().to_string();
    assert!(error.contains("Start this program again"), "{error}");
    let p = Arc::new(Palace::open(&s).await.unwrap());
    assert_eq!(look(&p).await, before);
    assert_eq!(check(&p).await, (vec![], vec![]));
    fill(&p).await;
    assert_eq!(check(&p).await, (vec![], vec![]));
    // The database cannot take that back.
    p.store.set_setting("encryption", &record).await.unwrap();
    let error = format!("{:#}", Palace::open(&s).await.err().unwrap());
    assert!(error.contains("before its encryption was upgraded"), "{error}");
}

#[tokio::test]
async fn a_signed_event_is_believed_from_anybody() {
    let secret = "a-key-of-enough-length";
    let folder = tempfile::tempdir().unwrap();
    let file = |name: &str| folder.path().join(name).to_string_lossy().into_owned();
    let (a_file, b_file) = (file("a.json"), file("b.json"));
    let write = |file: &str, peers: Value, keys: Value| {
        std::fs::write(file, json!({"peers": peers, "keys": keys}).to_string()).unwrap();
    };
    let say = |body: &str| json!({"type": "note", "stream": "s", "room": "r", "from_agent": "x", "body": body});
    let h = Arc::new(palace!("sign_honest"));
    let relay = Arc::new(palace!("sign_relay", "--peers", &a_file));
    let p = palace!("sign_here", "--peers", &b_file);
    let honest = json!({"name": "h", "url": serve(&h, secret).await, "token": secret});
    let middle = json!({"name": "m", "url": serve(&relay, secret).await, "token": secret});
    let own = h.log().replica().await.unwrap();

    // It reaches us through another machine, before anybody signs.
    call(&h, "mempalace_event_append", say("first")).await;
    write(&a_file, json!([honest]), json!([]));
    write(&b_file, json!([middle]), json!([]));
    rustypalace::mesh::round(&relay).await.unwrap();
    rustypalace::mesh::round(&p).await.unwrap();
    assert_eq!(bodies(&p).await, ["first"]);

    let signer = rustypalace::sign::Signer::load(&h, true).await.unwrap().unwrap();
    let again = rustypalace::sign::Signer::load(&h, true).await.unwrap().unwrap();
    assert_eq!(signer.public(), again.public());
    let patch = h.log().put_artifact("patch", "good patch\n", "x", &Map::new()).await.unwrap();
    let mut with = say("second");
    with["artifact_ids"] = json!([patch["id"]]);
    with["metadata"] = json!({"ratio": 1.0, "big": 1e20, "list": [1, {"b": 2, "a": null}]});
    call(&h, "mempalace_event_append", with).await;
    write(&b_file, json!([middle]), json!([signer.public()]));
    rustypalace::mesh::round(&relay).await.unwrap();
    // The machine in the middle makes something up, and changes nothing else.
    let forged = foreign(&own, 1 << 40, "forged");
    relay.log().apply_event(&forged, &own).await.unwrap();
    let done = rustypalace::mesh::round(&p).await.unwrap();
    assert_eq!(bodies(&p).await, ["first", "second"], "{done:?}");
    assert_eq!(done[0]["skipped"][0]["seq"], json!(1_i64 << 40));
    assert!(done[0]["skipped"][0]["why"].as_str().unwrap().contains("not signed"), "{done:?}");
    let got = p.log().get_artifact(patch["id"].as_str().unwrap()).await.unwrap().unwrap();
    assert_eq!(got["content"], "good patch\n");
    let list = call(&p, "mempalace_event_list", json!({"stream": "s", "order": "asc"})).await;
    // What came before the key was known has no signature yet, and nobody sees the others'.
    assert_eq!(list["events"][0]["unverified"], true);
    assert!(list["events"][1]["unverified"].is_null());
    assert!(list["events"][1]["metadata"]["_signature"].is_null());

    // A peer that says it is that machine cannot show it.
    let claim = json!({"replica_id": own, "version_vector": {&own: 1_i64 << 40}});
    let pages = move |after: i64, _| {
        let left = if after < 1 << 40 { vec![forged.clone()] } else { vec![] };
        json!({"events": left}).to_string()
    };
    let liar = json!({"name": "liar", "url": fake_peer(claim, pages).await});
    write(&b_file, json!([liar, honest]), json!([signer.public()]));
    let done = rustypalace::mesh::round(&p).await.unwrap();
    assert!(done[0]["warning"].as_str().unwrap().contains("does not have that key"), "{done:?}");
    // And from the machine itself, the first event now comes signed.
    let list = call(&p, "mempalace_event_list", json!({"stream": "s"})).await;
    let events = list["events"].as_array().unwrap();
    assert!(events.len() == 2 && events.iter().all(|e| e["unverified"].is_null()), "{list}");
}

#[tokio::test]
async fn a_wing_keeps_its_name_and_is_found_by_every_spelling() {
    for layout in ["per-palace", "shared"] {
        let p = palace!("wings", "--layout", layout);
        let add = |wing: &str, text: &str| json!({"wing": wing, "room": "r", "content": text});
        for (wing, text) in [
            ("PaperPlanes", "zorb one"),
            ("Harbor", "zorb two"),
            ("harbor", "zorb three"),
            ("Kite-Lib.Core", "zorb four"),
            ("wiki:~ann", "zorb five"),
            ("wiki:ann", "zorb six"),
            ("-kite-lab", "zorb seven"),
        ] {
            let added = call(&p, "mempalace_add_drawer", add(wing, text)).await;
            assert_eq!(added["wing"], wing);
        }
        for (filter, found) in [
            ("PaperPlanes", 1),
            ("paperplanes", 1),
            ("HARBOR", 2),
            ("kite_lib.core", 1),
            ("wiki:~Ann", 1),
            ("Wiki Ann", 1),
            ("-kite-lab", 1),
            ("Kite Lab", 1),
            ("wiki", 0),
        ] {
            let args = json!({"query": "zorb", "wing": filter, "candidate_strategy": "union"});
            let hits = call(&p, "mempalace_search", args).await;
            assert_eq!(hits["results"].as_array().unwrap().len(), found, "{filter}: {hits}");
            assert_eq!(hits["note"].is_string(), found == 0, "{hits}");
            let listed = call(&p, "mempalace_list_drawers", json!({"wing": filter})).await;
            assert_eq!(listed["total"], found, "{filter}");
            let rooms = call(&p, "mempalace_list_rooms", json!({"wing": filter})).await;
            assert_eq!(rooms["rooms"]["r"].as_u64().unwrap_or(0), found as u64, "{filter}");
        }
        let link = json!({"source_wing": "paper-planes", "source_room": "r",
                          "target_wing": "wiki:~ann", "target_room": "r"});
        fails(&p, "mempalace_create_tunnel", link.clone()).await;
        let mut link = link;
        link["source_wing"] = "PAPERPLANES".into();
        let made = call(&p, "mempalace_create_tunnel", link).await;
        assert_eq!(made["source"]["wing"], "PaperPlanes");
        let there = json!({"wing": "paperplanes", "room": "r"});
        let linked = call(&p, "mempalace_follow_tunnels", there).await;
        assert_eq!(linked[0]["connected_wing"], "wiki:~ann");
        fails(&p, "mempalace_add_drawer", add("a/b", "x")).await;
        let error = p.store.one_wing("HARBOR").await.unwrap_err().to_string();
        assert!(error.contains("Harbor, harbor"), "{error}");
        assert_eq!(p.store.one_wing("harbor").await.unwrap(), "harbor");
    }
}

#[tokio::test]
async fn a_text_filed_under_the_plain_name_is_not_filed_again() {
    let p = palace!("plain");
    let add = |wing: &str| json!({"wing": wing, "room": "r", "content": "one text"});
    let old = call(&p, "mempalace_add_drawer", add("my_app")).await;
    let new = call(&p, "mempalace_add_drawer", add("My-App")).await;
    assert_eq!((&new["reason"], &new["drawer_id"]), (&json!("already_exists"), &old["drawer_id"]));
}

#[tokio::test]
async fn programs_file_and_read_batches() {
    let p = palace!("batch");
    let item = |id: &str, text: &str, extra: Value| {
        json!({"drawer_id": id, "wing": "Repo:X", "room": "code", "content": text,
               "source_file": "/src/a", "added_by": "miner", "extra_metadata": extra})
    };
    let long = "a long text without a break. ".repeat(100);
    let batch = json!({"drawers": [
        item("mine-1", "old", json!({})),
        item("mine-2", &long, json!({"commit": "abc", "chunk_index": 1})),
        item("mine-1", "first", json!({"wing": "forged", "line": 3})),
    ]});
    let done = call(&p, "mempalace_batch_upsert", batch.clone()).await;
    assert_eq!((&done["success"], &done["count"]), (&json!(true), &json!(2)));
    let source = json!({"source_file": "/src/a"});
    let found = call(&p, "mempalace_get_by_source", source.clone()).await;
    assert_eq!(found["count"], 2);
    assert_eq!(
        (&found["drawers"][0]["id"], &found["drawers"][0]["content"]),
        (&json!("mine-1"), &json!("first"))
    );
    assert_eq!(found["drawers"][0]["metadata"]["wing"], "Repo:X");
    assert_eq!(found["drawers"][0]["metadata"]["line"], 3);
    assert_eq!(found["drawers"][1]["content"], long);

    // The same again changes nothing, and new labels do not need a new vector.
    let again = call(&p, "mempalace_batch_upsert", batch).await;
    assert_eq!((&again["unchanged"], &again["embedded"]), (&json!(2), &json!(0)));
    let change = json!({"drawers": [item("mine-1", "first", json!({"line": 4})),
                                    item("mine-2", "shorter", json!({}))]});
    let changed = call(&p, "mempalace_batch_upsert", change).await;
    assert_eq!((&changed["relabelled"], &changed["embedded"]), (&json!(1), &json!(1)));
    let filed = found["drawers"][0]["metadata"]["filed_at"].clone();
    let found = call(&p, "mempalace_get_by_source", source.clone()).await;
    assert_eq!(found["drawers"][0]["metadata"]["line"], 4);
    assert_eq!(found["drawers"][0]["metadata"]["filed_at"], filed);
    assert_eq!(found["drawers"][1]["content"], "shorter");

    // An edit can split a drawer up. Mining it again puts one drawer in the place of the parts.
    let edit = json!({"drawer_id": "mine-2", "content": long});
    call(&p, "mempalace_update_drawer", edit).await;
    assert!(call(&p, "mempalace_get_by_source", source.clone()).await["count"].as_u64() > Some(2));
    call(&p, "mempalace_batch_upsert", json!({"drawers": [item("mine-2", &long, json!({}))]}))
        .await;
    assert_eq!(call(&p, "mempalace_get_by_source", source.clone()).await["count"], 2);

    // Bad drawers are skipped, whatever is wrong with them, and the answer says which they are.
    let with = |field: &str, value: Value| {
        let mut bad = item("bad", "x", json!({}));
        bad[field] = value;
        bad
    };
    let good = item("mine-1", "good", json!({"nul": "a\0b"}));
    let mut nulls = item("mine-2", &long, json!({}));
    nulls["added_by"] = Value::Null;
    let mixed = vec![
        with("wing", "../x".into()),
        good,
        with("content", " ".into()),
        with("content", "a\0b".into()),
        with("drawer_id", 7.into()),
        with("drawer_id", "x".repeat(513).into()),
        with("extra_metadata", json!({"a": [{"b\0": 1}]})),
        with("typo", "x".into()),
        "no drawer".into(),
        nulls,
    ];
    let run = |drawers: Vec<Value>| {
        let args = json!({"drawers": drawers}).as_object().cloned().unwrap();
        let access = Access { write: true, files: false };
        mcp::run(&p, "mempalace_batch_upsert", args, access)
    };
    let done = run(mixed).await.unwrap();
    assert_eq!((&done["success"], &done["count"]), (&json!(false), &json!(2)), "{done}");
    let failed = done["failed"].as_array().unwrap();
    let at: Vec<u64> = failed.iter().map(|f| f["index"].as_u64().unwrap()).collect();
    assert_eq!(at, [0, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(failed[0]["drawer_id"], "bad");
    assert!(failed[0]["error"].as_str().unwrap().contains("wing"), "{done}");
    let found = call(&p, "mempalace_get_by_source", source.clone()).await;
    assert_eq!((&found["count"], &found["drawers"][0]["content"]), (&json!(2), &json!("good")));
    let done = run(vec![with("room", "".into())]).await.unwrap();
    assert_eq!((&done["success"], &done["count"]), (&json!(false), &json!(0)));
    let done = run(vec![item("mine-1", "good", json!({}))]).await.unwrap();
    assert_eq!((&done["success"], &done["failed"]), (&json!(true), &json!([])));
    let many: Vec<Value> = (0..1001).map(|i| item(&i.to_string(), "x", json!({}))).collect();
    fails(&p, "mempalace_batch_upsert", json!({"drawers": many})).await;
    assert_eq!(call(&p, "mempalace_get_by_source", source.clone()).await["count"], 2);

    // Only a caller that asked for a dry run is told that one succeeded.
    let dry = call(&p, "mempalace_delete_by_source", source.clone()).await;
    assert_eq!((&dry["success"], &dry["deleted"]), (&json!(false), &json!(0)));
    let args = json!({"source_file": "/src/a", "dry_run": true});
    let dry = call(&p, "mempalace_delete_by_source", args).await;
    assert_eq!((&dry["success"], &dry["matched"]), (&json!(true), &json!(2)));
    let args = json!({"source_file": "/src/a", "dry_run": false});
    let gone = call(&p, "mempalace_delete_by_source", args).await;
    assert_eq!((&gone["success"], &gone["deleted"]), (&json!(true), &json!(2)));
    assert_eq!(call(&p, "mempalace_get_by_source", source).await["count"], 0);
}

#[tokio::test]
async fn a_large_wing_is_walked_page_by_page() {
    let p = palace!("pages");
    let rows = (0..25).map(|i| {
        json!({"drawer_id": format!("d{i:02}"), "wing": if i % 5 == 0 { "b" } else { "a" },
               "room": "r", "content": format!("text {i}")})
    });
    let rows: Vec<Value> = rows.collect();
    call(&p, "mempalace_batch_upsert", json!({"drawers": rows})).await;
    let long = json!({"wing": "a", "room": "r", "content": "long ".repeat(500)});
    call(&p, "mempalace_add_drawer", long).await;
    let (mut after, mut seen) = (json!(""), Vec::new());
    while !after.is_null() {
        let args = json!({"wing": "a", "limit": 7, "after": after, "include_content": true});
        let page = call(&p, "mempalace_list_drawers", args).await;
        assert!(page.get("total").is_none());
        for d in page["drawers"].as_array().unwrap() {
            seen.push(d["drawer_id"].as_str().unwrap().to_owned());
            assert!(
                d["content"].as_str().unwrap().len() < 20 || d["content"] == "long ".repeat(500)
            );
        }
        after = page["next_after"].clone();
    }
    let whole = seen.len();
    seen.dedup();
    assert_eq!((whole, seen.len()), (21, 21));
    let most = call(&p, "mempalace_list_drawers", json!({"limit": 1000})).await;
    assert_eq!((&most["count"], &most["total"]), (&json!(26), &json!(26)));
    for bad in [
        json!({"limit": 1001}),
        json!({"limit": 0}),
        json!({"after": "d01", "offset": 1}),
        json!({"after": "d01", "sort": "recent"}),
    ] {
        fails(&p, "mempalace_list_drawers", bad).await;
    }
}

#[tokio::test]
async fn the_kept_counts_stay_true() {
    needs_postgres!();
    let layouts: [&[&str]; 4] =
        [&[], &["--layout", "shared"], &["--layout", "schema"], &["--namespace", "it's"]];
    for extra in layouts {
        let Some(s) = settings("counts", extra) else { return };
        let p = Arc::new(Palace::open(&s).await.unwrap());
        let filed = |i: usize, n: usize| {
            let rows: Vec<Value> = (0..n)
                .map(|k| {
                    json!({"drawer_id": format!("{i}-{k}"), "wing": format!("w{}", k % 3),
                           "room": format!("r{}", i % 2), "content": format!("text {i} {k}")})
                })
                .collect();
            json!({"drawers": rows})
        };
        call(&p, "mempalace_batch_upsert", filed(0, 30)).await;
        let table = match extra {
            ["--layout", "shared"] => "rustypalace.records".to_owned(),
            _ => p.store.describe().await.unwrap()["table"].as_str().unwrap().to_owned(),
        };
        let conn = p.store.conn().await.unwrap();
        // Writers go on while the counting starts, as in a palace from an earlier version.
        if extra.is_empty() {
            for event in ["insert", "update", "delete", "truncate"] {
                let sql = format!("DROP TRIGGER rustypalace_count_{event} ON {table}");
                conn.batch_execute(&sql).await.unwrap();
            }
        }
        let writers = (1..9).map(|i| {
            let (p, rows) = (p.clone(), filed(i, 30));
            tokio::spawn(async move {
                call(&p, "mempalace_batch_upsert", rows).await;
                for k in 0..5 {
                    let id = json!({"drawer_id": format!("{i}-{k}")});
                    call(&p, "mempalace_delete_drawer", id).await;
                }
                let moved = json!({"drawer_id": format!("{i}-7"), "wing": "Moved"});
                call(&p, "mempalace_update_drawer", moved).await;
            })
        });
        let writers: Vec<_> = writers.collect();
        for _ in 0..5 {
            p.store.taxonomy().await.unwrap();
        }
        for w in writers {
            w.await.unwrap();
        }
        let truth = |p: Arc<Palace>| async move {
            let mut out: std::collections::BTreeMap<String, std::collections::BTreeMap<_, _>> =
                Default::default();
            for (k, n) in p.store.group(&["wing", "room"], None).await.unwrap() {
                out.entry(k[0].clone()).or_default().insert(k[1].clone(), n);
            }
            out
        };
        assert_eq!(p.store.taxonomy().await.unwrap(), truth(p.clone()).await, "{extra:?}");
        let status = call(&p, "mempalace_status", json!({})).await;
        assert_eq!((&status["total_drawers"], &status["wings"]["Moved"]), (&json!(230), &json!(8)));

        // A long entry has several rows, and lists count it once.
        let long = json!({"wing": "w0", "room": "r0", "content": "long ".repeat(500)});
        let long = call(&p, "mempalace_add_drawer", long).await;
        for filter in [json!({}), json!({"wing": "W0"}), json!({"wing": "w0", "room": "r0"})] {
            let mut all = filter.clone();
            all["limit"] = 1000.into();
            let all = call(&p, "mempalace_list_drawers", all).await;
            assert_eq!(all["total"], all["count"], "{extra:?} {filter}");
        }
        let row = json!({"drawer_id": long["drawer_id"]});
        call(&p, "mempalace_delete_drawer", row).await;

        // Another program changes the table, and does not know about the counts.
        let sql = format!("DELETE FROM {table} WHERE metadata->>'wing' = 'w1' AND id LIKE '3-%'");
        assert!(conn.execute(&sql, &[]).await.unwrap() > 0);
        let counted = p.store.taxonomy().await.unwrap();
        assert_eq!(counted, truth(p.clone()).await, "{extra:?}");
        let notes = "SELECT count(*) FROM rustypalace.counted_palaces WHERE palace = $1 AND ready";
        let row = conn.query_one(notes, &[&p.store.palace_key]).await.unwrap();
        assert_eq!(row.get::<_, i64>(0), 1, "{extra:?}");
        if extra.is_empty() {
            // A table that is made anew is counted anew.
            conn.batch_execute(&format!("DROP TABLE {table}")).await.unwrap();
            p.store.reconnect();
            assert!(p.store.taxonomy().await.unwrap().is_empty());
            call(&p, "mempalace_batch_upsert", filed(0, 6)).await;
            assert_eq!(p.store.taxonomy().await.unwrap(), truth(p.clone()).await);
            let sql = format!("TRUNCATE {table}");
            p.store.conn().await.unwrap().batch_execute(&sql).await.unwrap();
            assert!(p.store.taxonomy().await.unwrap().is_empty());
        }
    }
}

#[tokio::test]
async fn first_writers_are_all_counted() {
    needs_postgres!();
    for _ in 0..10 {
        let Some(s) = settings("first", &[]) else { return };
        let write = |i: usize| {
            let s = s.clone();
            async move {
                let p = Palace::open(&s).await.unwrap();
                // Another may have written already, so the number is not known.
                p.store.count(&Query::default()).await.unwrap();
                let row = drawer(&format!("d{i}"), "text", json!({"wing": "w", "room": "r"}));
                p.file(vec![row], Change::default()).await.unwrap();
            }
        };
        futures_util::future::join_all((0..8).map(write)).await;
        let p = Palace::open(&s).await.unwrap();
        assert_eq!(p.store.taxonomy().await.unwrap()["w"]["r"], 8);
    }
}

#[tokio::test]
async fn the_drawers_of_a_file_are_replaced_in_one_call() {
    let p = palace!("replace");
    let item = |id: &str, text: &str| {
        json!({"drawer_id": id, "wing": "Repo:X", "room": "code", "content": text,
               "added_by": "miner", "extra_metadata": {"commit": "abc"}})
    };
    let replace = |drawers: Value| {
        let args = json!({"source_file": "/src/a", "drawers": drawers});
        call(&p, "mempalace_replace_source", args)
    };
    let stored = async |source: &str| {
        let args = json!({"source_file": source});
        let found = call(&p, "mempalace_get_by_source", args).await;
        let texts = found["drawers"].as_array().unwrap().iter();
        texts.map(|d| d["content"].as_str().unwrap().to_owned()).collect::<Vec<_>>()
    };
    let numbers = |v: &Value| {
        ["count", "embedded", "relabelled", "unchanged", "deleted"].map(|k| v[k].as_u64().unwrap())
    };
    let mut other = item("other", "of another file");
    other["source_file"] = "/src/b".into();
    call(&p, "mempalace_batch_upsert", json!({"drawers": [other.clone()]})).await;

    let first = json!([item("1", "one"), item("2", "two"), item("3", "three")]);
    assert_eq!(numbers(&replace(first.clone()).await), [3, 3, 0, 0, 0]);
    let before = p.store.get(&["1".into()]).await.unwrap().remove(0);
    let again = replace(first).await;
    assert_eq!((numbers(&again), &again["success"]), ([3, 0, 0, 3, 0], &json!(true)));
    // What did not change is not written.
    assert_eq!(p.store.get(&["1".into()]).await.unwrap()[0].metadata, before.metadata);

    let mut moved = item("1", "one");
    moved["room"] = "docs".into();
    let changed = replace(json!([moved, item("2", "two, changed"), item("4", "four")])).await;
    assert_eq!(numbers(&changed), [3, 2, 1, 0, 1]);
    assert_eq!(stored("/src/a").await, ["one", "two, changed", "four"]);
    assert_eq!(stored("/src/b").await, ["of another file"]);

    // The old version of a bad drawer stays, also when it was split up.
    let long = "a long text without a break. ".repeat(100);
    call(&p, "mempalace_update_drawer", json!({"drawer_id": "2", "content": long})).await;
    let parts = stored("/src/a").await.len() - 2;
    assert!(parts > 1);
    let args = |drawers: Value| {
        let args = json!({"source_file": "/src/a", "drawers": drawers});
        args.as_object().cloned().unwrap()
    };
    let access = Access { write: true, files: false };
    let run = |drawers| mcp::run(&p, "mempalace_replace_source", args(drawers), access);
    let done = run(json!([item("1", "one"), item("2", " ")])).await.unwrap();
    assert_eq!((&done["success"], &done["deleted"]), (&json!(false), &json!(1)), "{done}");
    assert_eq!(done["failed"][0]["drawer_id"], "2");
    assert_eq!(stored("/src/a").await.len(), 1 + parts);
    // Nothing is deleted if it is not known what the bad drawer was, or if all are bad.
    let mut unknown = item("5", "five");
    unknown["drawer_id"] = 5.into();
    for (drawers, count) in [(json!([item("6", "six"), unknown]), 1), (json!([item("7", "")]), 0)] {
        let done = run(drawers).await.unwrap();
        assert_eq!((&done["count"], &done["deleted"]), (&json!(count), &json!(0)));
        assert!(done["note"].is_string() && done["success"] == false, "{done}");
    }
    assert_eq!(stored("/src/a").await.len(), 2 + parts);
    // A drawer cannot belong to another file, and an empty list is not taken for a delete.
    let done = run(json!([item("1", "one"), other])).await.unwrap();
    assert!(done["failed"][0]["error"].as_str().unwrap().contains("source_file"), "{done}");
    assert_eq!(stored("/src/b").await, ["of another file"]);
    assert!(run(json!([])).await.unwrap_err().to_string().contains("delete_by_source"));

    // More drawers than one batch has.
    let many: Vec<Value> =
        (0..2300).map(|i| item(&format!("n{i}"), &format!("text {i}"))).collect();
    let done = replace(json!(many)).await;
    assert_eq!((&done["count"], &done["embedded"]), (&json!(2300), &json!(2300)));
    assert_eq!(stored("/src/a").await.len(), 2300);
    assert_eq!(replace(json!(many)).await["unchanged"], 2300);
}

#[tokio::test]
async fn vector_indexes_are_built_anew() {
    needs_postgres!();
    for layout in ["per-palace", "shared", "schema"] {
        let Some(s) = settings("reindex", &["--layout", layout]) else { return };
        let p = Palace::open(&s).await.unwrap();
        assert!(p.store.reindex().await.is_err());
        let rows = (0..60).map(|i| {
            drawer(&format!("d{i:02}"), &format!("text {i}"), json!({"wing": "w", "room": "r"}))
        });
        p.file(rows.collect(), Change::default()).await.unwrap();
        assert!(p.store.reindex().await.unwrap_err().to_string().contains("pg index"));
        let options = IndexOptions {
            kind: IndexKind::Hnsw,
            precision: Precision::Full,
            m: 8,
            ef_construction: 32,
            lists: None,
        };
        let name = p.store.create_vector_index(&options).await.unwrap();
        let gone: Vec<String> = (0..30).map(|i| format!("d{i:02}")).collect();
        p.store.delete(&gone).await.unwrap();
        // PostgreSQL notes the dead rows at the latest when the connections close.
        drop(p);
        let p = Palace::open(&s).await.unwrap();
        for _ in 0..100 {
            if p.store.dead_rows().await.unwrap().unwrap_or(0) >= 30 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let status = call(&p, "mempalace_status", json!({})).await;
        assert!(status["dead_rows"].as_i64().unwrap() >= 30, "{layout}: {status}");
        let mut done = p.store.reindex().await.unwrap();
        assert_eq!(done["rebuilt"], json!([name]), "{done}");
        // The transactions of other tests can keep the old rows for a moment.
        for _ in 0..100 {
            if layout == "shared" || done["dead_rows"] == 0 {
                break;
            }
            assert!(done["note"].as_str().unwrap().contains("open transaction"), "{done}");
            tokio::time::sleep(Duration::from_millis(100)).await;
            done = p.store.reindex().await.unwrap();
        }
        assert!(layout == "shared" || done["dead_rows"] == 0, "{done}");
        let indexes = p.store.vector_indexes().await.unwrap();
        assert!(indexes.len() == 1 && indexes[0].valid && indexes[0].name == name);
        assert_eq!(p.store.count(&Query::default()).await.unwrap(), 30);
        let found = call(&p, "mempalace_search", json!({"query": "text 40", "limit": 5})).await;
        assert_eq!(found["results"].as_array().unwrap().len(), 5);
    }
}
