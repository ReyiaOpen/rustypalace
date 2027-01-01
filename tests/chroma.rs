//! Works on a palace that Python MemPalace made in Chroma, where it is. It needs no database.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use clap::Parser;
use rand::{Rng, SeedableRng};
use rustypalace::config::{EmbedderKind, Settings, Storage};
use rustypalace::create::Creation;
use rustypalace::mcp;
use rustypalace::palace::{Access, Palace};
use rustypalace::store::{Change, NewDrawer, Query};
use serde_json::{Value, json};
use tempfile::TempDir;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    settings: Settings,
}

fn settings(palace: &Path, extra: &[&str]) -> Settings {
    let args = ["test", "--palace", palace.to_str().unwrap()];
    let mut s = Cli::parse_from(args.into_iter().chain(extra.iter().copied())).settings;
    s.dsn = None; // The tests may run with an address in the environment.
    s
}

/// The palace in the folder `chroma` of the tests. See tests/palaces/make.py for what is in it.
fn unpack() -> (TempDir, PathBuf) {
    let folder = tempfile::tempdir().unwrap();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/palaces/chroma.tar.gz");
    let packed = flate2::read::GzDecoder::new(std::fs::File::open(packed).unwrap());
    tar::Archive::new(packed).unpack(folder.path()).unwrap();
    let palace = folder.path().join("chroma/palace");
    (folder, palace)
}

async fn call(p: &Palace, tool: &str, args: Value) -> Value {
    let full = Access { write: true, files: true };
    mcp::run(p, tool, args.as_object().unwrap().clone(), full).await.unwrap()
}

fn drawer(id: &str, text: &str, meta: Value) -> NewDrawer {
    NewDrawer { id: id.into(), document: text.into(), metadata: meta.as_object().unwrap().clone() }
}

#[tokio::test]
async fn a_palace_of_mempalace_is_used_where_it_is() {
    let (_old, folder) = unpack();
    let s = settings(&folder, &["--embedder", "hash"]);
    assert!(s.uses_chroma(), "the files in the folder decide");
    assert!(!Settings { dsn: Some("host=db".into()), ..s.clone() }.uses_chroma());
    let p = Palace::open(&s).await.unwrap();
    assert_eq!(call(&p, "mempalace_status", json!({})).await["total_drawers"], 49);

    // The last writes were only queued when the program that made this palace stopped.
    let found = call(&p, "mempalace_search", json!({"query": "queued ninety"})).await;
    assert_eq!(found["results"][0]["drawer_id"], "drawer_99");
    let args = json!({"query": "queued ten", "wing": "w0", "candidate_strategy": "lexical"});
    let found = call(&p, "mempalace_search", args).await;
    assert_eq!(found["results"][0]["text"], "queued text about ten");
    let ids = ["drawer_10", "drawer_11", "drawer_12"].map(str::to_owned);
    let rows = p.store.get(&ids).await.unwrap();
    assert_eq!(rows.len(), 2, "one was deleted");
    assert_eq!(rows[0].metadata["n"], 1000);
    assert_eq!(rows[1].meta("room"), "moved");

    // What is kept beside the drawers.
    let facts = call(&p, "mempalace_kg_query", json!({"entity": "ada o'neil"})).await;
    assert_eq!(facts["active_facts"][0]["object"], "under_score 100%");
    assert_eq!(facts["historical_facts"][0]["valid_to"], "2026-02-01");
    let tunnels = call(&p, "mempalace_follow_tunnels", json!({"wing": "w0", "room": "r"})).await;
    assert!(tunnels.to_string().contains("w1"), "{tunnels}");
    let events = call(&p, "mempalace_event_list", json!({})).await;
    let bodies: Vec<_> =
        events["events"].as_array().unwrap().iter().map(|e| e["body"].clone()).collect();
    assert_eq!(bodies, ["build 1 ü", "build 0 ü"]);

    // Changes are there for a program that opens the palace afresh.
    let add = json!({"wing": "w2", "room": "new", "content": "walrus sightings"});
    let id = call(&p, "mempalace_add_drawer", add).await["drawer_id"].clone();
    let change = json!({"drawer_id": "drawer_5", "content": "otter sightings"});
    call(&p, "mempalace_update_drawer", change).await;
    call(&p, "mempalace_delete_drawer", json!({"drawer_id": "drawer_6"})).await;
    let fact = json!({"subject": "Ada O'Neil", "predicate": "saw", "object": "a walrus"});
    call(&p, "mempalace_kg_add", fact).await;
    let ack = json!({"event_id": events["events"][0]["id"], "from_agent": "bob"});
    call(&p, "mempalace_event_ack", ack).await;
    drop(p);
    let p = Palace::open(&s).await.unwrap();
    let found = call(&p, "mempalace_search", json!({"query": "walrus sightings"})).await;
    assert_eq!(found["results"][0]["drawer_id"], id);
    assert_eq!(found["results"][1]["drawer_id"], "drawer_5");
    assert_eq!(p.store.get(&["drawer_6".into()]).await.unwrap().len(), 0);
    assert_eq!(p.store.count(&Query::default()).await.unwrap(), 49);
    let events = call(&p, "mempalace_event_list", json!({"to_agent": "ada"})).await;
    assert_eq!(events["events"][0]["type"], "event.ack");
    let earlier = std::fs::read_to_string(folder.join("drawer_revisions.jsonl")).unwrap();
    assert_eq!(earlier.lines().count(), 2, "{earlier}");
}

#[tokio::test]
async fn a_palace_keeps_its_model() {
    let (_old, folder) = unpack();
    // The vectors are not those of the model that such palaces have by default.
    let p =
        Palace::open(&settings(&folder, &["--embedder", "http", "--embed-url", "http://[::1]:9"]))
            .await
            .unwrap();
    let vector = vec![vec![1.0; 384]];
    let rows = [drawer("x", "x", json!({"wing": "w"}))];
    p.store.upsert("one", &rows, vector.clone(), Change::default()).await.unwrap();
    let other = p.store.upsert("two", &rows, vector, Change::default()).await.unwrap_err();
    assert!(other.to_string().contains("one"), "{other:#}");
    let small = p.store.upsert("one", &rows, vec![vec![1.0; 3]], Change::default()).await;
    assert!(small.is_err());
}

/// The index of this palace is written after every 20 changes.
#[tokio::test]
async fn the_vector_index_follows_the_writes() {
    let (_old, folder) = unpack();
    let s = settings(&folder, &["--embedder", "hash"]);
    let mut p = Palace::open(&s).await.unwrap();
    let mut rng = rand::rngs::StdRng::seed_from_u64(5);
    let mut want: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let old: Vec<String> = (0..100).map(|i| format!("drawer_{i}")).collect();
    p.store.delete(&old).await.unwrap();
    for round in 0..25 {
        let ids: Vec<String> = (0..rng.random_range(1..15))
            .map(|_| format!("d{}", rng.random_range(0..120)))
            .collect();
        if rng.random_bool(0.3) {
            p.store.delete(&ids).await.unwrap();
            ids.iter().for_each(|id| drop(want.remove(id)));
        } else {
            let ids: Vec<String> =
                ids.into_iter().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
            let rows: Vec<_> = ids
                .iter()
                .map(|id| drawer(id, id, json!({"wing": format!("w{}", round % 3), "n": round})))
                .collect();
            let vectors: Vec<Vec<f32>> = ids
                .iter()
                .map(|_| (0..384).map(|_| rng.random_range(-1.0..1.0)).collect())
                .collect();
            p.store
                .upsert(rustypalace::embed::HASH_NAME, &rows, vectors.clone(), Change::default())
                .await
                .unwrap();
            want.extend(ids.into_iter().zip(vectors));
        }
        if round % 7 == 0 {
            p = Palace::open(&s).await.unwrap();
        }
        assert_eq!(p.store.count(&Query::default()).await.unwrap() as usize, want.len());
        for (id, vector) in want.iter().take(5) {
            let found = p.store.nearest(vector, 3, &Query::default()).await.unwrap();
            assert_eq!(&found[0].id, id, "round {round}");
            assert!(found[0].distance.unwrap().abs() < 1e-5, "round {round}");
        }
    }
    let about = p.store.describe().await.unwrap();
    let index = &about["vector_index"];
    assert!(index["writes_waiting"].as_i64().unwrap() < 20, "{about}");
    assert!(index["vectors"].as_u64().unwrap() > 40, "{about}");
    let left: Vec<_> = std::fs::read_dir(folder.join(".mempalace")).unwrap().collect();
    let is_index = |name: &std::ffi::OsStr| name.to_string_lossy().starts_with("index-");
    assert!(!left.iter().any(|f| is_index(&f.as_ref().unwrap().file_name())), "{left:?}");
}

/// Counts every drawer, as the kept counts should have it.
async fn truth(p: &Palace) -> BTreeMap<String, BTreeMap<String, i64>> {
    let mut out: BTreeMap<String, BTreeMap<String, i64>> = BTreeMap::new();
    for (k, n) in p.store.group(&["wing", "room"], None).await.unwrap() {
        out.entry(k[0].clone()).or_default().insert(k[1].clone(), n);
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn the_kept_counts_stay_true() {
    let (_old, folder) = unpack();
    let s = settings(&folder, &["--embedder", "hash"]);
    let p = Arc::new(Palace::open(&s).await.unwrap());
    let filed = |i: usize| {
        let row = |k: usize| {
            json!({"drawer_id": format!("{i}-{k}"), "wing": format!("w{}", k % 3),
                   "room": format!("r{}", i % 2), "content": format!("text {i} {k}")})
        };
        json!({"drawers": (0..30).map(row).collect::<Vec<_>>()})
    };
    // Writers go on while the counting starts, also through another copy of the palace.
    let mut writers = Vec::new();
    for i in 0..8 {
        let p = if i % 2 == 0 { p.clone() } else { Arc::new(Palace::open(&s).await.unwrap()) };
        let rows = filed(i);
        writers.push(tokio::spawn(async move {
            call(&p, "mempalace_batch_upsert", rows).await;
            for k in 0..3 {
                let id = json!({"drawer_id": format!("{i}-{k}")});
                call(&p, "mempalace_delete_drawer", id).await;
            }
            let moved = json!({"drawer_id": format!("{i}-7"), "wing": "Moved"});
            call(&p, "mempalace_update_drawer", moved).await;
        }));
    }
    for _ in 0..5 {
        p.store.taxonomy().await.unwrap();
    }
    for w in writers {
        w.await.unwrap();
    }
    let counted = p.store.taxonomy().await.unwrap();
    assert_eq!(counted, truth(&p).await);
    assert_eq!(counted["Moved"].values().sum::<i64>(), 8);

    // Whether the counts include the last write without a new count.
    let open = |path: &str| rusqlite::Connection::open(folder.join(path)).unwrap();
    let segment: String = open("chroma.sqlite3")
        .query_row(
            "SELECT s.id FROM segments s JOIN collections c ON c.id = s.collection
             WHERE c.name = 'mempalace_drawers' AND s.scope = 'METADATA'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    let is_current = || {
        let last: i64 = open("chroma.sqlite3")
            .query_row("SELECT seq_id FROM max_seq_id WHERE segment_id = ?1", [&segment], |r| {
                r.get(0)
            })
            .unwrap();
        let (seen, upto): (i64, i64) = open(".mempalace/rustypalace-counts.sqlite3")
            .query_row("SELECT seen, upto FROM counted WHERE segment = ?1", [&segment], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .unwrap();
        (seen, upto) == (last, i64::MAX)
    };
    // A long entry has several rows, and lists count it once.
    let long = json!({"wing": "w0", "room": "r0", "content": "long ".repeat(500)});
    call(&p, "mempalace_add_drawer", long).await;
    let same = filed(0)["drawers"][5].clone();
    call(&p, "mempalace_batch_upsert", json!({"drawers": [same]})).await;
    assert!(is_current());
    assert_eq!(p.store.taxonomy().await.unwrap(), truth(&p).await);
    for filter in [json!({}), json!({"wing": "W0"}), json!({"wing": "w0", "room": "r0"})] {
        let mut all = filter.clone();
        all["limit"] = 1000.into();
        let all = call(&p, "mempalace_list_drawers", all).await;
        assert_eq!(all["total"], all["count"], "{filter}");
    }
    let backup = folder.join("../backup");
    p.store.chroma.as_ref().unwrap().local.copy_to(&backup).unwrap();
    let before = p.store.taxonomy().await.unwrap();

    // Another program queues a write, and carries out a second one itself.
    let db = open("chroma.sqlite3");
    let queue = "INSERT INTO embeddings_queue (operation, topic, id, metadata)
                 SELECT ?1, topic, ?2, ?3 FROM embeddings_queue ORDER BY seq_id DESC LIMIT 1";
    db.execute(queue, (1, "1-10", r#"{"wing": "queued"}"#)).unwrap();
    let counted = p.store.taxonomy().await.unwrap();
    assert_eq!(counted["queued"]["r1"], 1);
    assert!(is_current());
    db.execute_batch(&format!(
        "UPDATE embedding_metadata SET string_value = 'theirs' WHERE key = 'wing'
             AND id = (SELECT id FROM embeddings WHERE embedding_id = '1-11');
         UPDATE max_seq_id SET seq_id = seq_id + 1 WHERE segment_id = '{segment}'"
    ))
    .unwrap();
    assert!(!is_current());
    let counted = p.store.taxonomy().await.unwrap();
    assert_eq!(counted["theirs"]["r1"], 1);
    assert_eq!(counted, truth(&p).await);
    drop(db);

    p.store.chroma.as_ref().unwrap().local.restore_from(&backup).unwrap();
    assert_eq!(p.store.taxonomy().await.unwrap(), before);
    assert_eq!(truth(&p).await, before);
}

/// A server updates the index on the side, while others write and search.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn writes_go_on_while_the_index_is_updated() {
    let (_old, folder) = unpack();
    let s = settings(&folder, &["--embedder", "hash"]);
    let p = Arc::new(Palace::open(&s).await.unwrap());
    p.store.chroma.as_ref().unwrap().local.stay();
    let vector = |i: usize, k: usize| -> Vec<f32> {
        let mut rng = rand::rngs::StdRng::seed_from_u64((i * 1_000 + k) as u64);
        (0..384).map(|_| rng.random_range(-1.0..1.0)).collect()
    };
    let writers = (0..6).map(|i| {
        let p = p.clone();
        tokio::spawn(async move {
            for k in 0..40 {
                let id = format!("n{i}-{k}");
                let rows = [drawer(&id, &id, json!({"wing": "new"}))];
                let model = rustypalace::embed::HASH_NAME;
                p.store.upsert(model, &rows, vec![vector(i, k)], Change::default()).await.unwrap();
                if k % 4 == 0 {
                    p.store.delete(&[format!("n{i}-{}", k / 2)]).await.unwrap();
                }
                let found = p.store.nearest(&vector(i, k), 1, &Query::default()).await.unwrap();
                assert!(found[0].id == id || k == 0, "{id}: {}", found[0].id);
            }
        })
    });
    for writer in writers.collect::<Vec<_>>() {
        writer.await.unwrap();
    }
    // Waits for an update that is still under way.
    let chroma = p.store.chroma.as_ref().unwrap();
    chroma.finish_index().unwrap();
    let about = p.store.describe().await.unwrap();
    let index = &about["vector_index"];
    assert_eq!(index["writes_waiting"], 0, "{about}");
    let count = p.store.count(&Query::default()).await.unwrap();
    assert_eq!(index["vectors"], count, "{about}");
    // From the files alone.
    let p = Palace::open(&s).await.unwrap();
    for (i, k) in [(0, 39), (3, 21), (5, 33)] {
        let found = p.store.nearest(&vector(i, k), 1, &Query::default()).await.unwrap();
        assert_eq!(found[0].id, format!("n{i}-{k}"));
    }
}

/// Lists and counts take other ways through a wing with many drawers than through a small one.
#[tokio::test]
async fn pages_of_a_large_wing() {
    let (_old, folder) = unpack();
    let p = Palace::open(&settings(&folder, &["--embedder", "hash"])).await.unwrap();
    let mut all = Vec::new();
    for i in 0..7_000_usize {
        let (wing, room) = (if i % 20 == 0 { "small" } else { "large" }, format!("r{}", i % 3));
        let id = match i % 50 {
            7 => format!("own-{i}"), // Not every id begins with the wing.
            _ => format!("drawer_{wing}_{room}_{:04}", i * 7_919 % 7_000),
        };
        let mut meta = json!({"wing": wing, "room": room, "chunk_index": i % 4});
        if i % 5 == 0 {
            meta["parent_drawer_id"] = format!("p{i}").into();
        }
        all.push(drawer(&id, "x", meta));
    }
    let mut vector = vec![0.0; 384];
    vector[0] = 1.0;
    for rows in all.chunks(1_000) {
        let model = rustypalace::embed::HASH_NAME;
        let vectors = vec![vector.clone(); rows.len()];
        p.store.upsert(model, rows, vectors, Change::default()).await.unwrap();
    }
    all.sort_by(|a, b| a.id.cmp(&b.id));
    let entry = json!({"$or": [{"parent_drawer_id": {"$exists": false}}, {"chunk_index": 0}]});
    for (wing, room) in
        [("large", None), ("small", None), ("large", Some("r1")), ("small", Some("r2"))]
    {
        let is_entry = |d: &NewDrawer| {
            !d.metadata.contains_key("parent_drawer_id") || d.metadata["chunk_index"] == 0
        };
        let covered = |d: &&NewDrawer| {
            d.metadata["wing"] == wing
                && room.is_none_or(|room| d.metadata["room"] == room)
                && is_entry(d)
        };
        let want: Vec<&str> = all.iter().filter(covered).map(|d| d.id.as_str()).collect();
        let mut scope = json!({"wing": wing});
        if let Some(room) = room {
            scope["room"] = room.into();
        }
        let mut query = Query::filter(json!({"$and": [entry, scope]}));
        assert_eq!(p.store.count(&query).await.unwrap() as usize, want.len());
        for offset in [0, 50, want.len() - 30] {
            let page = p.store.list(&query, Some(50), offset as i64, false).await.unwrap();
            let page: Vec<&str> = page.iter().map(|d| d.id.as_str()).collect();
            assert_eq!(page, want[offset..want.len().min(offset + 50)], "{wing} {room:?} {offset}");
        }
        query.after = Some(want[99].to_owned());
        let page = p.store.list(&query, Some(5), 0, false).await.unwrap();
        assert_eq!(page.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(), want[100..105]);
    }
}

#[tokio::test]
async fn one_program_mines_at_a_time() {
    let folder = tempfile::tempdir().unwrap();
    let notes = folder.path().join("notes");
    std::fs::create_dir(&notes).unwrap();
    std::fs::write(notes.join("a.md"), "The harbour closes at nine in winter.\n".repeat(5))
        .unwrap();
    let mut s = settings(&folder.path().join("palace"), &["--embedder", "hash"]);
    assert!(!s.uses_chroma(), "an empty folder does not ask for Chroma");
    s.storage = Storage::Chroma;
    let creation = || Creation { encrypt: false, ask: Box::new(|| Ok(None)) };
    let (p, _) = Palace::create(&s, creation()).await.unwrap();
    assert!(
        Settings { storage: Storage::Auto, ..s.clone() }.uses_chroma(),
        "but a new palace does"
    );
    let encrypted = Creation { encrypt: true, ..creation() };
    assert!(Palace::create(&s, encrypted).await.is_err());

    let mine = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_rustypalace"));
        command.arg("--palace").arg(folder.path().join("palace")).arg("mine").arg(&notes);
        command.env_remove("MEMPALACE_PGVECTOR_DSN").output().unwrap()
    };
    let lock = p.store.mining_lock().await.unwrap();
    assert!(lock.is_some() && p.store.mining_lock().await.unwrap().is_none());
    let refused = mine();
    assert!(!refused.status.success(), "{refused:?}");
    drop(lock);
    let done = mine();
    assert!(done.status.success(), "{done:?}");
    // The other program took the model that this palace was made with, and this one sees its work.
    assert_eq!(p.store.settings.embedder, Some(EmbedderKind::Hash));
    let found = call(&p, "mempalace_search", json!({"query": "harbour winter"})).await;
    assert!(found["results"][0]["text"].as_str().unwrap().contains("harbour"), "{found}");
}
