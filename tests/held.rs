//! Tests of the vectors that `serve --in-memory` holds, on either storage. See `postgres.rs` for
//! how to run them.

mod common;

use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use rustypalace::config::Settings;
use rustypalace::mcp;
use rustypalace::palace::{Access, Palace};
use rustypalace::store::{Change, Drawer, NewDrawer, Query};
use serde_json::{Value, json};

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    settings: Settings,
}

fn settings(extra: &[&str]) -> Option<Settings> {
    let palace = common::palace("held")?;
    let state = std::env::temp_dir().join("rustypalace-tests").to_string_lossy().into_owned();
    let args = ["test", "--embedder", "hash", "--state-dir", &state].into_iter();
    Some(
        Cli::parse_from(args.chain(palace.iter().map(String::as_str)).chain(extra.iter().copied()))
            .settings,
    )
}

fn vector(seed: usize) -> Vec<f32> {
    use rand::{Rng, SeedableRng};
    let mut random = rand::rngs::StdRng::seed_from_u64(seed as u64);
    (0..384).map(|_| random.random_range(-1.0..1.0)).collect()
}

/// Files drawers `d<n>` with the vector of the same number, in one of three wings.
async fn file(palace: &Palace, numbers: impl Iterator<Item = usize>) {
    file_as(palace, numbers, |n| n).await;
}

async fn file_as(
    palace: &Palace,
    numbers: impl Iterator<Item = usize>,
    seed: impl Fn(usize) -> usize,
) {
    let numbers: Vec<usize> = numbers.collect();
    let drawer = |n: &usize| {
        let about = json!({"wing": format!("w{}", n % 3), "room": "r", "added_by": "test"});
        let metadata = about.as_object().unwrap().clone();
        NewDrawer { id: format!("d{n}"), document: format!("text {n}"), metadata }
    };
    let rows: Vec<_> = numbers.iter().map(drawer).collect();
    let vectors = numbers.iter().map(|n| vector(seed(*n))).collect();
    palace.store.upsert("rustypalace-hash", &rows, vectors, Change::default()).await.unwrap();
}

fn wing(name: &str) -> Query {
    Query { filter: Some(json!({"wing": name})), wings: vec![name.into()], ..Query::default() }
}

async fn nearest(palace: &Palace, seed: usize, query: &Query) -> Vec<(String, Value)> {
    let found = palace.store.nearest(&vector(seed), 5, query).await.unwrap();
    told(found)
}

/// Searches in memory, and fails when the storage would have to answer.
async fn in_memory(palace: &Palace, seed: usize, query: &Query) -> Vec<(String, Value)> {
    told(palace.store.nearest_held(&vector(seed), 5, query).await.unwrap().unwrap())
}

fn told(found: Vec<Drawer>) -> Vec<(String, Value)> {
    found.into_iter().map(|d| (d.id, json!(format!("{:.4}", d.distance.unwrap())))).collect()
}

fn drawers(palace: &Palace) -> Option<usize> {
    palace.store.in_memory().map(|held| held.drawers)
}

/// Holds a palace as the server does, and waits until it is in memory.
async fn hold(settings: &Settings, keep_free: u64) -> Arc<Palace> {
    let palace = Arc::new(Palace::open(settings).await.unwrap());
    let held = palace.clone();
    tokio::spawn(async move { held.hold(Some(keep_free)).await });
    for _ in 0..400 {
        if palace.store.in_memory().is_some() {
            return palace;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("the palace was not loaded");
}

#[tokio::test(flavor = "multi_thread")]
async fn memory_finds_what_the_storage_finds() {
    // With all memory kept free, only the bits are held, and the storage compares the vectors.
    for (extra, keep_free) in [(&[][..], 0), (&["--layout", "shared"], 0), (&[], u64::MAX / 2)] {
        if common::on_chroma() && !extra.is_empty() {
            continue;
        }
        let Some(settings) = settings(extra) else { return };
        let other = Palace::open(&settings).await.unwrap();
        file(&other, 0..300).await;
        let held = hold(&settings, keep_free).await;
        assert_eq!(drawers(&held), Some(300));
        for seed in 1000..1010 {
            for query in [Query::default(), wing("w1"), wing("nowhere")] {
                let found = in_memory(&held, seed, &query).await;
                assert_eq!(found, nearest(&other, seed, &query).await);
            }
        }

        // What another program changes is there in the next search.
        file(&other, 300..310).await;
        file_as(&other, 7..8, |_| 5000).await;
        assert_eq!(in_memory(&held, 305, &Query::default()).await[0].0, "d305");
        assert_eq!(in_memory(&held, 5000, &wing("w1")).await[0].0, "d7");
        assert_ne!(in_memory(&held, 7, &Query::default()).await[0].0, "d7");
        let moved = json!({"drawer_id": "d7", "wing": "w2"}).as_object().unwrap().clone();
        let full = Access { write: true, files: true };
        mcp::run(&other, "mempalace_update_drawer", moved, full).await.unwrap();
        assert_eq!(in_memory(&held, 5000, &wing("w2")).await[0].0, "d7");
        assert_ne!(in_memory(&held, 5000, &wing("w1")).await[0].0, "d7");
        other.store.delete(&["d305".into()]).await.unwrap();
        assert_ne!(in_memory(&held, 305, &Query::default()).await[0].0, "d305");
        file(&other, 305..306).await;
        assert_eq!(in_memory(&held, 305, &Query::default()).await[0].0, "d305");
        for seed in 2000..2010 {
            let all = Query::default();
            assert_eq!(in_memory(&held, seed, &all).await, nearest(&other, seed, &all).await);
        }
        assert_eq!(drawers(&held), Some(310));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn every_write_is_found_while_others_write() {
    let Some(settings) = settings(&[]) else { return };
    let first = Palace::open(&settings).await.unwrap();
    file(&first, 0..100).await;
    let held = hold(&settings, 0).await;
    // Enough for Chroma's index to be written again several times meanwhile.
    let writers = (1..4).map(|writer| {
        let (settings, held) = (settings.clone(), held.clone());
        tokio::spawn(async move {
            let own = Palace::open(&settings).await.unwrap();
            for turn in 0..8 {
                let start = writer * 100_000 + turn * 150;
                file(&own, start..start + 150).await;
                let last = start + 149;
                let found = nearest(&held, last, &Query::default()).await;
                assert_eq!(found[0].0, format!("d{last}"));
                own.store.delete(&[format!("d{last}")]).await.unwrap();
                let found = nearest(&held, last, &Query::default()).await;
                assert_ne!(found[0].0, format!("d{last}"));
            }
        })
    });
    for writer in writers.collect::<Vec<_>>() {
        writer.await.unwrap();
    }
    let all = 100 + 3 * 8 * 149;
    for _ in 0..100 {
        if drawers(&held) == Some(all) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(drawers(&held), Some(all));
    for seed in 3000..3010 {
        let (a, b) = (Query::default(), wing("w0"));
        assert_eq!(nearest(&held, seed, &b).await, nearest(&first, seed, &b).await);
        assert_eq!(nearest(&held, seed, &a).await, nearest(&first, seed, &a).await);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_warms_up_postgres() {
    let Some(settings) = settings(&[]) else { return };
    let palace = Palace::open(&settings).await.unwrap();
    assert_eq!(palace.warm(true).await.unwrap().bytes, 0);
    file(&palace, 0..300).await;
    let (all, some) = (palace.warm(true).await.unwrap(), palace.warm(false).await.unwrap());
    // Chroma's files are read by this program itself.
    assert!(all.bytes >= some.bytes);
    assert_eq!(some.bytes > 0, !common::on_chroma());
}
