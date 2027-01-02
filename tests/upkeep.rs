//! Checks, repairs, backups and exports. Damaged palaces in Chroma's files need no database. The
//! other tests run on both storages, see tests/common/mod.rs.

mod common;

use std::collections::BTreeSet;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::Parser;
use rusqlite::Connection;
use rustypalace::backup::{self, Kind, Restore};
use rustypalace::config::Settings;
use rustypalace::create::Creation;
use rustypalace::export;
use rustypalace::import::{Options, Source};
use rustypalace::mcp;
use rustypalace::palace::{Access, Palace};
use rustypalace::store::{Change, NewDrawer, Query};
use rustypalace::upkeep::{self, Repair};
use serde_json::{Value, json};
use tempfile::TempDir;

const FULL: Access = Access { write: true, files: true };
const REPAIR: Repair = Repair { yes: true, backup: false, rebuild: false };
const DATABASE: &str = "chroma.sqlite3";

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    settings: Settings,
}

fn parse(palace: &[String], extra: &[&str]) -> Settings {
    let args = ["test", "--embedder", "hash"].into_iter().chain(palace.iter().map(String::as_str));
    Cli::parse_from(args.chain(extra.iter().copied())).settings
}

/// A new palace for a test, or `None` when there is nowhere to keep one.
fn settings(name: &str, extra: &[&str]) -> Option<Settings> {
    let only_postgres = ["shared", "schema"];
    if common::on_chroma() && extra.iter().any(|arg| only_postgres.contains(arg)) {
        return None;
    }
    Some(parse(&common::palace(name)?, extra))
}

async fn call(p: &Palace, tool: &str, args: Value) -> Value {
    mcp::run(p, tool, args.as_object().unwrap().clone(), FULL).await.unwrap()
}

fn drawer(id: &str, text: &str, meta: Value) -> NewDrawer {
    NewDrawer { id: id.into(), document: text.into(), metadata: meta.as_object().unwrap().clone() }
}

/// What is left of UTF-16 after a program read it with a character for each byte.
fn garbled(text: &str) -> String {
    text.encode_utf16().flat_map(u16::to_le_bytes).map(char::from).collect()
}

#[tokio::test]
async fn garbled_texts_are_read_again() {
    let folder = tempfile::tempdir().unwrap();
    let key = folder.path().join("palace.key").to_string_lossy().into_owned();
    for encrypt in [false, true] {
        if encrypt && common::on_chroma() {
            return;
        }
        let extra = ["--palace-key-file", key.as_str()];
        let extra = if encrypt { &extra[..] } else { &[] };
        let Some(s) = settings("garbled", extra) else { return };
        let creation = Creation { encrypt, ask: Box::new(|| Ok(None)) };
        let (p, _) = Palace::create(&s, creation).await.unwrap();
        let street = "Die Straße über den Fluß bleibt gesperrt.\r\nBis Freitag – mindestens.";
        let server = "Сервер работает медленно, потому что идёт резервная копия.";
        let good = (0..6).map(|i| (format!("good{i}"), format!("Invoice {i} is sent on Monday.")));
        let bad = [
            ("first", garbled(street)),
            ("second", garbled(server).replace('\0', "\u{fffd}")),
            ("other", "one\0two\0three".to_owned()),
        ];
        let meta = json!({"wing": "w", "room": "r", "hall": "general", "source_file": "/a"});
        let texts = good.chain(bad.map(|(id, text)| (id.to_owned(), text)));
        let rows = texts.map(|(id, text)| drawer(&id, &text, meta.clone())).collect();
        p.file(rows, Change::default()).await.unwrap();

        let report = upkeep::check(&s).await.unwrap();
        assert_eq!(report["success"], false, "{report}");
        assert!(problems(&report).contains("2 texts are UTF-16"), "{report}");
        assert!(report["notes"].to_string().contains("1 texts of"), "{report}");
        let plan = Repair { yes: false, ..REPAIR };
        assert_eq!(upkeep::repair(&s, &plan).await.unwrap()["changed"], false);
        let done = upkeep::repair(&s, &REPAIR).await.unwrap();
        assert_eq!((&done["success"], &done["changed"]), (&json!(true), &json!(true)), "{done}");
        assert!(done["repaired"].to_string().contains("read 2 garbled texts again"), "{done}");

        let p = Palace::open(&s).await.unwrap();
        for (id, text, encoding) in [
            ("good1", "Invoice 1 is sent on Monday.", ""),
            ("first", &street.replace('\r', ""), "utf-16"),
            ("second", server, "utf-16"),
            ("other", "one\0two\0three", ""),
        ] {
            let row = p.store.get(&[id.into()]).await.unwrap().remove(0);
            let about = (row.meta("source_encoding"), row.meta("wing"), row.meta("source_file"));
            assert_eq!((row.document.as_str(), about), (text, (encoding, "w", "/a")));
        }
        for (words, way) in [("резервная копия", "lexical"), (server, "vector")] {
            let args = json!({"query": words, "candidate_strategy": way, "limit": 1});
            let hits = call(&p, "mempalace_search", args).await;
            assert_eq!(hits["results"][0]["drawer_id"], "second", "{way}: {hits}");
        }
        assert_eq!(upkeep::repair(&s, &REPAIR).await.unwrap()["changed"], false);
        if encrypt {
            // Rows that were changed from outside do not get in the way.
            let table = p.store.describe().await.unwrap()["table"].as_str().unwrap().to_owned();
            let sql = format!("UPDATE {table} SET document = 'changed' WHERE id = 'good1'");
            p.store.conn().await.unwrap().batch_execute(&sql).await.unwrap();
            let report = upkeep::check(&s).await.unwrap();
            assert!(problems(&report).contains("changed outside"), "{report}");
        }
    }
}

// ---------------------------------------------------------------- damaged palaces in Chroma

/// The palace in the folder `chroma` of the tests, with 49 drawers. Its index is written after
/// every 20 changes.
fn unpack() -> (TempDir, PathBuf, Settings) {
    let folder = tempfile::tempdir().unwrap();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/palaces/chroma.tar.gz");
    let packed = flate2::read::GzDecoder::new(std::fs::File::open(packed).unwrap());
    tar::Archive::new(packed).unpack(folder.path()).unwrap();
    let palace = folder.path().join("chroma/palace");
    let s = in_folder(&palace);
    (folder, palace, s)
}

fn in_folder(palace: &Path) -> Settings {
    let args = ["--storage", "chroma", "--palace", palace.to_str().unwrap()].map(str::to_owned);
    let mut s = parse(&args, &[]);
    s.dsn = None; // The tests may run with an address in the environment.
    s
}

fn sql(palace: &Path, text: &str) {
    let db = Connection::open(palace.join(DATABASE)).unwrap();
    db.execute_batch("PRAGMA foreign_keys = OFF").unwrap();
    db.execute_batch(text).unwrap();
}

/// The folder of the vector index.
fn index(palace: &Path) -> PathBuf {
    let db = Connection::open(palace.join(DATABASE)).unwrap();
    let find = "SELECT id FROM segments WHERE scope = 'VECTOR'";
    palace.join(db.query_row(find, [], |r| r.get::<_, String>(0)).unwrap())
}

fn overwrite(path: &Path, at: u64, bytes: &[u8]) {
    let mut file = std::fs::File::options().write(true).open(path).unwrap();
    file.seek(SeekFrom::Start(at)).unwrap();
    file.write_all(bytes).unwrap();
}

/// Makes the files of the index look as if they were written a while ago, so that nothing waits for
/// a program that may still be writing them.
fn age(palace: &Path) {
    let then = std::time::SystemTime::now() - std::time::Duration::from_secs(60);
    for file in std::fs::read_dir(index(palace)).into_iter().flatten().flatten() {
        let file = std::fs::File::options().write(true).open(file.path()).unwrap();
        file.set_modified(then).unwrap();
    }
}

fn cut(path: &Path, parts: u64) {
    let file = std::fs::File::options().write(true).open(path).unwrap();
    file.set_len(file.metadata().unwrap().len() / parts).unwrap();
}

/// How many of the drawers are the first that a search for their own text finds.
async fn found(s: &Settings, ids: &BTreeSet<String>) -> usize {
    let p = Palace::open(s).await.unwrap();
    let ids: Vec<String> = ids.iter().cloned().collect();
    let mut n = 0;
    for d in p.store.get(&ids).await.unwrap() {
        let vector = p.embedder().await.unwrap().embed(vec![d.document.clone()]).await.unwrap();
        let hits = p.store.nearest(&vector[0], 1, &Query::default()).await.unwrap();
        n += usize::from(hits.first().is_some_and(|hit| hit.distance.unwrap().abs() < 1e-5));
    }
    n
}

async fn ids(s: &Settings) -> BTreeSet<String> {
    let p = Palace::open(s).await.unwrap();
    let all: Vec<String> = (0..200).map(|i| format!("drawer_{i}")).collect();
    p.store.get(&all).await.unwrap().into_iter().map(|d| d.id).collect()
}

fn problems(report: &Value) -> String {
    let all = report["problems"].as_array().unwrap().iter();
    all.map(|p| format!("{}: {}\n", p["part"].as_str().unwrap(), p["problem"].as_str().unwrap()))
        .collect()
}

#[tokio::test]
async fn a_sound_palace_has_nothing_to_repair() {
    let (_old, folder, s) = unpack();
    let state = |name: &str| std::fs::read(folder.join(name)).unwrap();
    let before = state(DATABASE);
    let report = upkeep::check(&s).await.unwrap();
    assert_eq!((&report["success"], problems(&report)), (&json!(true), String::new()));
    let about = &report["collections"]["mempalace_drawers"];
    assert_eq!((&about["rows"], &about["with_vectors"]), (&json!(49), &json!(49)));
    let done = upkeep::repair(&s, &REPAIR).await.unwrap();
    assert_eq!((&done["success"], &done["changed"]), (&json!(true), &json!(false)));
    assert!(before == state(DATABASE), "a check changed the palace");
    // It can still be asked for.
    let again = upkeep::repair(&s, &Repair { rebuild: true, ..REPAIR }).await.unwrap();
    assert_eq!((&again["success"], &again["changed"]), (&json!(true), &json!(true)), "{again}");
    assert_eq!(found(&s, &ids(&s).await).await, 49);
}

#[tokio::test]
async fn a_damaged_vector_index_is_noticed_and_repaired() {
    type Damage = fn(&Path);
    let cases: [(&str, Damage, &str); 8] = [
        ("gone", |p| std::fs::remove_dir_all(index(p)).unwrap(), "index is gone"),
        (
            "no list",
            |p| std::fs::remove_file(index(p).join("index_metadata.pickle")).unwrap(),
            "cannot open index_metadata.pickle",
        ),
        (
            "half a list",
            |p| cut(&index(p).join("index_metadata.pickle"), 2),
            "list of ids cannot be read",
        ),
        (
            "header",
            |p| overwrite(&index(p).join("header.bin"), 20, &[0xff; 24]),
            "header.bin do not fit",
        ),
        ("few vectors", |p| cut(&index(p).join("data_level0.bin"), 8), "header.bin do not fit"),
        ("lengths", |p| cut(&index(p).join("length.bin"), 4), "length.bin ends too early"),
        (
            "a number",
            |p| sql(p, "UPDATE max_seq_id SET seq_id = 1234567890123456789"),
            "have no vector",
        ),
        (
            "deleted rows",
            |p| sql(p, "DELETE FROM embeddings WHERE id BETWEEN 20 AND 29"),
            "that are gone",
        ),
    ];
    for (name, damage, says) in cases {
        let (_old, _, s) = unpack();
        let mut have = ids(&s).await;
        let (_other, folder, s) = unpack();
        damage(&folder);
        age(&folder);
        if name == "deleted rows" {
            have = ids(&s).await;
            assert_eq!(have.len(), 39);
        }
        let report = upkeep::check(&s).await.unwrap();
        assert_eq!(report["success"], false, "{name}");
        assert!(problems(&report).contains(says), "{name}: {report}");
        let plan = upkeep::repair(&s, &Repair { yes: false, ..REPAIR }).await.unwrap();
        assert_eq!((&plan["changed"], problems(&plan)), (&json!(false), problems(&report)));
        let done = upkeep::repair(&s, &REPAIR).await.unwrap();
        assert_eq!(done["success"], true, "{name}: {done}");
        assert_eq!(found(&s, &have).await, have.len(), "{name}: {done}");
        assert_eq!(ids(&s).await, have, "{name}: a repair changed the drawers");
    }
}

#[tokio::test]
async fn an_index_that_is_being_written_is_not_damaged() {
    let (_old, folder, s) = unpack();
    let p = Palace::open(&s).await.unwrap();
    let list = index(&folder).join("index_metadata.pickle");
    let whole = std::fs::read(&list).unwrap();
    let part = whole.len() / 4;
    // Chroma writes the file in place, and a large one takes a while.
    std::fs::write(&list, &whole[..part]).unwrap();
    let writer = std::thread::spawn(move || {
        for parts in 2..=4 {
            std::thread::sleep(std::time::Duration::from_millis(400));
            let end = if parts == 4 { whole.len() } else { part * parts };
            std::fs::write(&list, &whole[..end]).unwrap();
        }
    });
    let problem = p.store.index_problem().unwrap().unwrap();
    assert!(problem.contains("at this moment") && !problem.contains("repair"), "{problem}");
    let report = upkeep::check(&s).await.unwrap();
    assert_eq!(report["success"], true, "{report}");
    writer.join().unwrap();
    assert_eq!(p.store.index_problem().unwrap(), None);
}

/// How many vectors the files of the index have, those of deleted drawers among them.
fn entries(palace: &Path) -> u64 {
    let header = std::fs::read(index(palace).join("header.bin")).unwrap();
    let number = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
    let size = index(palace).join("data_level0.bin").metadata().unwrap().len();
    assert_eq!(size, number(20) * number(28), "there is empty room at the end");
    number(20)
}

#[tokio::test]
async fn new_drawers_take_the_places_of_deleted_ones() {
    let (_old, folder, s) = unpack();
    let p = Palace::open(&s).await.unwrap();
    let add = async |first: usize| {
        let rows = (first..first + 40).map(|i| {
            let text = format!("harbour log {i}");
            drawer(&format!("drawer_{i}"), &text, json!({"wing": "w", "room": "r"}))
        });
        p.file(rows.collect(), Change::default()).await.unwrap();
    };
    let delete = async |first: usize| {
        let delete = (first..first + 40).map(|i| format!("drawer_{i}")).collect();
        p.file(vec![], Change { delete, ..Change::default() }).await.unwrap();
    };
    add(100).await;
    assert_eq!(entries(&folder), 89);
    // The index is written after 20 changes, so it has them as deleted before the next ones come.
    delete(100).await;
    let report = upkeep::check(&s).await.unwrap();
    let drawers = &report["collections"]["mempalace_drawers"];
    assert_eq!(drawers["deleted_in_index"], 40, "{report}");
    for first in [150, 100, 100] {
        add(first).await;
        assert_eq!(entries(&folder), 89);
        let have = ids(&s).await;
        assert_eq!((have.len(), found(&s, &have).await), (89, 89));
        delete(first).await;
    }
    // More than there are places for.
    add(100).await;
    add(150).await;
    assert_eq!(entries(&folder), 129);
    // Deleted and written again at once, as when a changed file is mined.
    let ids_now: Vec<String> = (100..140).map(|i| format!("drawer_{i}")).collect();
    let rows = ids_now
        .iter()
        .map(|id| drawer(id, &format!("a new log for {id}"), json!({"wing": "w", "room": "r"})));
    let change = Change { delete: ids_now.clone(), ..Change::default() };
    p.file(rows.collect(), change).await.unwrap();
    assert_eq!(entries(&folder), 129);
    let have = ids(&s).await;
    assert_eq!((have.len(), found(&s, &have).await), (129, 129));
    assert_eq!(upkeep::check(&s).await.unwrap()["success"], true);
}

#[tokio::test]
async fn a_wrong_number_stays_out_of_chromas_files() {
    let (_old, folder, s) = unpack();
    sql(&folder, "UPDATE max_seq_id SET seq_id = 1234567890123456789");
    let p = Palace::open(&s).await.unwrap();
    assert!(problems(&upkeep::check(&s).await.unwrap()).contains("which no write has"));
    // Many more than the 20 changes after which an index is written.
    for i in 100..130 {
        let text = format!("harbour log {i}");
        let rows = vec![drawer(&format!("drawer_{i}"), &text, json!({"wing": "w", "room": "r"}))];
        p.file(rows, Change::default()).await.unwrap();
    }
    drop(p);
    let report = upkeep::check(&s).await.unwrap();
    assert_eq!(report["success"], true, "the first write puts it right: {report}");
    let have = ids(&s).await;
    assert_eq!((have.len(), found(&s, &have).await), (79, 79));
}

#[tokio::test]
async fn mining_does_not_hide_a_lost_index() {
    let (_old, folder, s) = unpack();
    std::fs::remove_dir_all(index(&folder)).unwrap();
    let p = Palace::open(&s).await.unwrap();
    let search = json!({"query": "row number5"});
    let warned = call(&p, "mempalace_search", search.clone()).await["warnings"].to_string();
    assert!(warned.contains("rustypalace repair"), "{warned}");
    // Many more than the 20 changes after which an index is written.
    for i in 100..160 {
        let text = format!("harbour log {i}");
        let rows = vec![drawer(&format!("drawer_{i}"), &text, json!({"wing": "w", "room": "r"}))];
        p.file(rows, Change::default()).await.unwrap();
    }
    let hits = call(&p, "mempalace_search", json!({"query": "harbour log 123"})).await;
    assert_eq!(hits["results"][0]["drawer_id"], "drawer_123", "new drawers are found");
    // Old ones too, by their words.
    let hits = call(&p, "mempalace_search", search).await;
    assert_eq!(hits["results"][0]["drawer_id"], "drawer_5", "{hits}");
    assert!(hits["warnings"].to_string().contains("rustypalace repair"), "{hits}");
    drop(p);
    assert_eq!(upkeep::check(&s).await.unwrap()["success"], false);
    let done = upkeep::repair(&s, &REPAIR).await.unwrap();
    assert_eq!(done["success"], true, "{done}");
    let have = ids(&s).await;
    assert_eq!((have.len(), found(&s, &have).await), (109, 109));
}

#[tokio::test]
async fn a_damaged_word_index_is_made_again() {
    let texts = "DELETE FROM embedding_fulltext_search WHERE rowid < 9";
    let shape = "PRAGMA writable_schema = ON; UPDATE sqlite_master SET sql = 'CREATE VIRTUAL TABLE
                 embedding_fulltext_search USING nothing(x)' WHERE name = 'embedding_fulltext_search'";
    for damage in [texts, shape, "DROP TABLE embedding_fulltext_search"] {
        let (_old, folder, s) = unpack();
        sql(&folder, damage);
        let report = upkeep::check(&s).await.unwrap();
        assert_eq!(report["success"], false, "{damage}: {report}");
        let done = upkeep::repair(&s, &REPAIR).await.unwrap();
        assert_eq!(done["success"], true, "{damage}: {done}");
        let p = Palace::open(&s).await.unwrap();
        for i in [0, 5, 40] {
            let words = format!("number{i} ");
            let args = json!({"query": words, "candidate_strategy": "lexical", "limit": 1});
            let hits = call(&p, "mempalace_search", args).await;
            assert_eq!(hits["results"][0]["drawer_id"], format!("drawer_{i}"), "{damage}");
        }
    }
}

/// The pages of a table or index that hold its rows.
fn pages(path: &Path, name: &str) -> Vec<i64> {
    let db = Connection::open(path).unwrap();
    let mut find = db
        .prepare("SELECT pageno FROM dbstat WHERE name = ?1 AND pagetype = 'leaf' ORDER BY path")
        .unwrap();
    find.query_map([name], |r| r.get(0)).unwrap().map(Result::unwrap).collect()
}

#[tokio::test]
async fn a_damaged_database_gives_back_what_it_can() {
    let page = 4096;
    for (name, table) in [
        ("an index", "embedding_metadata_string_value"),
        ("metadata", "embedding_metadata"),
        ("the ids", "embeddings"),
    ] {
        let (_old, folder, s) = unpack();
        let path = folder.join(DATABASE);
        let have = ids(&s).await;
        let all = pages(&path, table);
        overwrite(&path, (all[all.len() / 2] as u64 - 1) * page, &vec![0xa7; page as usize]);
        let report = upkeep::check(&s).await.unwrap();
        assert!(problems(&report).contains("is damaged"), "{name}: {report}");
        let done = upkeep::repair(&s, &REPAIR).await.unwrap();
        assert_eq!(done["success"], true, "{name}: {done}");
        // The index of words has every text a second time, and an index has every id.
        assert_eq!(ids(&s).await, have, "{name}: {done}");
        assert_eq!(found(&s, &have).await, have.len(), "{name}: {done}");
    }
    // Without its end.
    let (_old, folder, s) = unpack();
    cut(&folder.join(DATABASE), 2);
    assert!(problems(&upkeep::check(&s).await.unwrap()).contains("is damaged"));
    match upkeep::repair(&s, &REPAIR).await {
        Ok(done) => assert_eq!(done["success"], true, "{done}"),
        Err(e) => assert!(format!("{e:#}").contains("rustypalace restore"), "{e:#}"),
    }
}

#[tokio::test]
async fn facts_are_saved_from_a_damaged_file() {
    let (_old, folder, s) = unpack();
    let path = folder.join("knowledge_graph.sqlite3");
    let all = pages(&path, "idx_triples_subject");
    overwrite(&path, (all[0] as u64 - 1) * 4096, &[0xa7; 4096]);
    let report = upkeep::check(&s).await.unwrap();
    assert!(problems(&report).starts_with("knowledge_graph.sqlite3: is damaged"), "{report}");
    let done = upkeep::repair(&s, &REPAIR).await.unwrap();
    assert_eq!(done["success"], true, "{done}");
    let p = Palace::open(&s).await.unwrap();
    let facts = call(&p, "mempalace_kg_query", json!({"entity": "ada o'neil"})).await;
    assert_eq!(facts["active_facts"][0]["object"], "under_score 100%");
}

#[tokio::test]
async fn a_full_disk_is_noticed_before_it_does_harm() {
    let (_old, _folder, mut s) = unpack();
    s.min_free_disk_mb = 1e12;
    let p = Palace::open(&s).await.unwrap();
    let add = json!({"wing": "w", "room": "r", "content": "one more"});
    let full = mcp::run(&p, "mempalace_add_drawer", add.as_object().unwrap().clone(), FULL).await;
    assert!(format!("{:#}", full.unwrap_err()).contains("not enough room"));
    assert!(backup::make(&p.store, Kind::Manual, None).await.is_err());
    call(&p, "mempalace_delete_drawer", json!({"drawer_id": "drawer_5"})).await;
    assert_eq!(p.store.count(&Query::default()).await.unwrap(), 48);
    assert!(problems(&upkeep::check(&s).await.unwrap()).starts_with("disk: "));
}

#[tokio::test]
async fn a_palace_can_be_copied_into_a_new_one_in_chroma() {
    let (old, folder, s) = unpack();
    // As one from an older version of Chroma, which is only read by an import.
    sql(&folder, "DELETE FROM migrations WHERE dir = 'sysdb' AND version = 10");
    let refused = upkeep::check(&s).await.unwrap();
    assert!(problems(&refused).contains("--storage chroma --palace NEW_FOLDER"), "{refused}");
    let new = in_folder(&old.path().join("new/palace"));
    let copy = async || {
        let options = Options { from: Some(folder.clone()), ..Options::default() };
        let creation = Creation { encrypt: false, ask: Box::new(|| Ok(None)) };
        let (p, _) = Palace::create(&new, creation).await.unwrap();
        let done = p.import(Source::find(&new, &options).unwrap()).await.unwrap();
        (p, done)
    };
    let (p, done) = copy().await;
    assert_eq!(done["collections"]["mempalace_drawers"]["vectors_kept"], 49, "{done}");
    let facts = call(&p, "mempalace_kg_query", json!({"entity": "ada o'neil"})).await;
    assert_eq!(facts["active_facts"][0]["object"], "under_score 100%");
    let events = call(&p, "mempalace_event_list", json!({})).await;
    assert_eq!(events["events"].as_array().unwrap().len(), 2);
    let tunnels = call(&p, "mempalace_follow_tunnels", json!({"wing": "w0", "room": "r"})).await;
    assert!(tunnels.to_string().contains("w1"), "{tunnels}");
    // What came later is not replaced.
    let fact = json!({"subject": "Ada O'Neil", "predicate": "saw", "object": "a walrus"});
    call(&p, "mempalace_kg_add", fact).await;
    drop(p);
    let (p, again) = copy().await;
    assert_eq!(again["collections"]["mempalace_drawers"]["already_here"], 49);
    let facts = call(&p, "mempalace_kg_query", json!({"entity": "ada o'neil"})).await;
    assert_eq!(facts["active_facts"].as_array().unwrap().len(), 2, "{facts}");
    assert_eq!(upkeep::check(&new).await.unwrap()["success"], true);
    assert_eq!(found(&new, &ids(&new).await).await, 49);
}

// ---------------------------------------------------------------- on both storages

/// Writes a bit of everything.
async fn fill(p: &Palace) {
    let long = "The harbour closes at nine in winter, and at ten in summer.\n".repeat(60);
    for (room, text) in [("db", "we chose postgres"), ("db", &long), ("web", "naïve 記憶 text")]
    {
        for wing in ["App", "Site"] {
            let args = json!({"wing": wing, "room": room, "content": format!("{wing}: {text}")});
            call(p, "mempalace_add_drawer", args).await;
        }
    }
    let fact = json!({"subject": "Ana", "predicate": "works_on", "object": "App",
                      "valid_from": "2026-01-01"});
    call(p, "mempalace_kg_add", fact).await;
    let tunnel = json!({"source_wing": "App", "source_room": "db", "target_wing": "Site",
                        "target_room": "web", "label": "same data"});
    call(p, "mempalace_create_tunnel", tunnel).await;
    for i in 0..3 {
        let note = json!({"type": "note", "stream": "s", "room": "r", "from_agent": "ana",
                          "body": format!("note {i}")});
        call(p, "mempalace_event_append", note).await;
    }
    let rows = p.store.get(&["none".into()]).await.unwrap();
    assert!(rows.is_empty());
    p.store.save_revision("d1", "an earlier text", &json!({"wing": "App"})).await.unwrap();
    for wing in ["App", "Site"] {
        p.rebuild_hallways(Some(wing)).await.unwrap();
    }
}

/// All that a user can see of a palace.
async fn everything(p: &Palace) -> Value {
    let mut out = json!({});
    for (tool, args) in [
        ("mempalace_list_drawers", json!({"include_content": true, "limit": 100})),
        ("mempalace_get_taxonomy", json!({})),
        ("mempalace_search", json!({"query": "harbour winter"})),
        ("mempalace_search", json!({"query": "postgres", "candidate_strategy": "lexical"})),
        ("mempalace_kg_query", json!({"entity": "Ana"})),
        ("mempalace_list_tunnels", json!({})),
        ("mempalace_event_list", json!({"stream": "s"})),
    ] {
        let mut answer = call(p, tool, args.clone()).await;
        // Marks of the machine, which a palace that is brought back gets anew.
        if let Some(Value::Array(events)) = answer.get_mut("events") {
            events.iter_mut().for_each(|e| e["origin_replica"] = Value::Null);
        }
        out[format!("{tool} {args}")] = answer;
    }
    out
}

#[track_caller]
fn assert_same(now: &Value, before: &Value, what: &str) {
    for (key, value) in before.as_object().unwrap() {
        assert_eq!(&now[key], value, "{what}: {key}");
    }
}

const FORCE: Restore = Restore { force: true, backup: true };

#[tokio::test]
async fn a_backup_brings_everything_back() {
    for layout in ["per-palace", "shared", "schema"] {
        let backups = tempfile::tempdir().unwrap();
        let root = backups.path().to_str().unwrap();
        let extra: &[&str] = match common::on_chroma() {
            true if layout == "per-palace" => &["--backup-dir", root],
            true => return,
            false => &["--backup-dir", root, "--layout", layout],
        };
        let Some(s) = settings("backup", extra) else { return };
        let p = Palace::open(&s).await.unwrap();
        fill(&p).await;
        let before = everything(&p).await;
        let made = backup::make(&p.store, Kind::Manual, None).await.unwrap();
        assert_eq!((&made["kind"], made.get("problems")), (&json!("manual"), None), "{made}");
        let path = PathBuf::from(made["path"].as_str().unwrap());
        assert_eq!(backup::verify(&path).unwrap()["success"], true);

        let id = before.to_string().split("\"drawer_id\":\"").nth(1).unwrap().to_owned();
        let id = id.split('"').next().unwrap();
        call(&p, "mempalace_delete_drawer", json!({"drawer_id": id})).await;
        let add = json!({"wing": "Other", "room": "x", "content": "after the backup"});
        call(&p, "mempalace_add_drawer", add).await;
        let ended = json!({"subject": "Ana", "predicate": "works_on", "object": "App"});
        call(&p, "mempalace_kg_invalidate", ended).await;
        let refused = backup::restore(&s, &path, &Restore { force: false, backup: true }).await;
        assert!(format!("{:#}", refused.unwrap_err()).contains("--force"));
        assert_ne!(everything(&p).await, before);
        let done = backup::restore(&s, &path, &FORCE).await.unwrap();
        assert!(done["replaced"].as_str().unwrap().ends_with("before-restore"), "{done}");
        drop(p);
        let p = Palace::open(&s).await.unwrap();
        assert_same(&everything(&p).await, &before, layout);
        assert_eq!(upkeep::check(&s).await.unwrap()["success"], true);

        // Into a palace that does not exist yet.
        let Some(other) = settings("copy", extra) else { return };
        backup::restore(&other, &path, &Restore { force: false, backup: true }).await.unwrap();
        let copy = Palace::open(&other).await.unwrap();
        let mut there = everything(&copy).await;
        let palace = |v: &mut Value| {
            let text = v.to_string().replace(&other.palace_path(), &s.palace_path());
            *v = serde_json::from_str(&text).unwrap();
        };
        palace(&mut there);
        // All palaces of a database count their messages together.
        let mut old = before.clone();
        for all in [&mut there, &mut old] {
            let events = &mut all["mempalace_event_list {\"stream\":\"s\"}"]["events"];
            events.as_array_mut().unwrap().iter_mut().for_each(|e| e["seq"] = Value::Null);
        }
        assert_same(&there, &old, layout);
        // It can be written to, and both go their own ways.
        let add = json!({"wing": "Other", "room": "x", "content": "only in the copy"});
        call(&copy, "mempalace_add_drawer", add).await;
        let note = json!({"type": "note", "stream": "s", "room": "r", "from_agent": "bo",
                          "body": "only in the copy"});
        call(&copy, "mempalace_event_append", note).await;
        assert_same(&everything(&p).await, &before, layout);
        assert_eq!(upkeep::check(&other).await.unwrap()["success"], true);

        // One that was changed is not used.
        let more = path.join("more.txt");
        std::fs::write(&more, "x").unwrap();
        assert!(backup::verify(&path).unwrap()["wrong"].to_string().contains("was added"));
        std::fs::remove_file(&more).unwrap();
        assert_eq!(backup::verify(&path).unwrap()["success"], true);
        let changed = std::fs::read_dir(&path).unwrap().map(|f| f.unwrap().path());
        let inside = |p: &PathBuf| p.extension().is_some_and(|e| e == "gz");
        let file =
            changed.filter(inside).max().unwrap_or_else(|| path.join("palace").join(DATABASE));
        overwrite(&file, 20, b"?");
        assert_eq!(backup::verify(&path).unwrap()["success"], false);
        let refused = backup::restore(&s, &path, &FORCE).await.unwrap_err();
        assert!(format!("{refused:#}").contains("was changed"), "{refused:#}");
        assert_same(&everything(&p).await, &before, layout);
    }
}

#[tokio::test]
async fn only_old_automatic_backups_are_deleted() {
    let backups = tempfile::tempdir().unwrap();
    let extra = ["--backup-dir", backups.path().to_str().unwrap(), "--max-backups", "2"];
    let Some(s) = settings("prune", &extra) else { return };
    let p = Palace::open(&s).await.unwrap();
    fill(&p).await;
    let mut kinds = vec![Kind::Manual; 3];
    kinds.extend([Kind::Scheduled; 4]);
    for kind in kinds {
        backup::make(&p.store, kind, None).await.unwrap();
    }
    let list = backup::list(&s, None).unwrap();
    let kinds: Vec<&str> =
        list["backups"].as_array().unwrap().iter().map(|b| b["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["scheduled", "scheduled", "manual", "manual", "manual"]);
}

#[tokio::test]
async fn an_encrypted_palace_is_brought_back_with_its_key() {
    if common::on_chroma() {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let name = |file: &str| folder.path().join(file).to_string_lossy().into_owned();
    let (key, state, backups) = (name("palace.key"), name("state"), name("backups"));
    let extra = ["--palace-key-file", &key, "--state-dir", &state, "--backup-dir", &backups];
    let Some(s) = settings("sealed", &extra) else { return };
    let creation = Creation { encrypt: true, ask: Box::new(|| Ok(None)) };
    let (p, _) = Palace::create(&s, creation).await.unwrap();
    fill(&p).await;
    let before = everything(&p).await;
    let made = backup::make(&p.store, Kind::Manual, None).await.unwrap();
    let path = PathBuf::from(made["path"].as_str().unwrap());
    for file in std::fs::read_dir(&path).unwrap() {
        let bytes = std::fs::read(file.unwrap().path()).unwrap();
        let mut text = Vec::new();
        let packed = std::io::copy(&mut flate2::read::GzDecoder::new(&bytes[..]), &mut text);
        let text = if packed.is_ok() { text } else { bytes };
        assert!(!text.windows(8).any(|w| w == b"e chose " || w == b"harbour "), "plain text");
    }
    let add = json!({"wing": "Other", "room": "x", "content": "after the backup"});
    call(&p, "mempalace_add_drawer", add).await;
    let done = backup::restore(&s, &path, &FORCE).await.unwrap();
    assert!(done["notes"].to_string().contains("encryption accept"), "{done}");
    drop(p);
    let p = Palace::open(&s).await.unwrap();
    p.store.accept(false).await.unwrap();
    assert_same(&everything(&p).await, &before, "sealed");
    assert_eq!(upkeep::check(&s).await.unwrap()["success"], true);
    // Its contents are tied to its name.
    let other = settings("other", &extra).unwrap();
    let refused = backup::restore(&other, &path, &FORCE).await.unwrap_err();
    assert!(format!("{refused:#}").contains("under its own name"), "{refused:#}");
}

#[tokio::test]
async fn an_index_that_was_not_finished_is_built_again() {
    if common::on_chroma() {
        return;
    }
    let Some(s) = settings("index", &["--layout", "schema"]) else { return };
    let p = Palace::open(&s).await.unwrap();
    fill(&p).await;
    let about = p.store.describe().await.unwrap();
    let table = about["table"].as_str().unwrap();
    let conn = p.store.conn().await.unwrap();
    conn.batch_execute(&format!("CREATE INDEX half ON {table} ((metadata->>'room'))"))
        .await
        .unwrap();
    assert_eq!(upkeep::check(&s).await.unwrap()["success"], true);
    // What a build that was stopped leaves behind.
    let sql = "UPDATE pg_index SET indisvalid = false WHERE indrelid = to_regclass($1)
               AND indexrelid::regclass::text LIKE '%half'";
    if conn.execute(sql, &[&table]).await.is_err() {
        eprintln!("skipped: the role is no superuser");
        return;
    }
    let report = upkeep::check(&s).await.unwrap();
    assert!(problems(&report).contains("half was not finished"), "{report}");
    let done = upkeep::repair(&s, &REPAIR).await.unwrap();
    assert_eq!(
        (&done["success"], &done["built_again"]),
        (&json!(true), &json!(["half"])),
        "{done}"
    );
    let counted = upkeep::analyze(&p.store).await.unwrap();
    assert!(counted["analyzed"].to_string().contains("drawers"), "{counted}");
}

#[tokio::test]
async fn an_index_that_is_being_built_is_left_alone() {
    if common::on_chroma() {
        return;
    }
    let Some(s) = settings("building", &[]) else { return };
    let p = Palace::open(&s).await.unwrap();
    fill(&p).await;
    let table = p.store.describe().await.unwrap()["table"].as_str().unwrap().to_owned();
    // The build waits for this transaction, so it goes on for as long as the test needs.
    let conn = p.store.conn().await.unwrap();
    conn.batch_execute(&format!("BEGIN; UPDATE {table} SET document = document")).await.unwrap();
    let builder = p.store.conn().await.unwrap();
    let sql = format!("CREATE INDEX CONCURRENTLY ON {table} ((metadata->>'room'))");
    let build = tokio::spawn(async move { builder.batch_execute(&sql).await });
    let mut report = Value::Null;
    for _ in 0..100 {
        report = upkeep::check(&s).await.unwrap();
        assert_eq!(report["success"], true, "{report}");
        if report["notes"].to_string().contains("is building an index") {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(report["notes"].to_string().contains("not in use yet"), "{report}");
    let done = upkeep::repair(&s, &REPAIR).await.unwrap();
    assert_eq!((&done["success"], &done["changed"]), (&json!(true), &json!(false)), "{done}");
    let (unfinished, building) = p.store.unfinished().await.unwrap();
    assert!(building);
    assert!(!p.store.build_again(&unfinished[0]).await.unwrap());
    conn.batch_execute("COMMIT").await.unwrap();
    build.await.unwrap().unwrap();
    let report = upkeep::check(&s).await.unwrap();
    assert!(!report["notes"].to_string().contains("is building an index"), "{report}");
}

#[tokio::test]
async fn an_export_can_be_read() {
    let Some(s) = settings("export", &[]) else { return };
    let p = Arc::new(Palace::open(&s).await.unwrap());
    fill(&p).await;
    let add = json!({"wing": "notes: a/b", "room": "..", "content": "odd names"});
    p.file(vec![drawer("odd", "odd names", add)], Change::default()).await.unwrap();
    let folder = tempfile::tempdir().unwrap();
    let to = folder.path().join("export");
    let done = export::export(&p.store, &to).await.unwrap();
    let rows = p.store.count(&Query::default()).await.unwrap();
    assert_eq!((&done["wings"], &done["drawers"]), (&json!(3), &json!(rows)), "{done}");
    let read = |name: &str| std::fs::read_to_string(to.join(name)).unwrap();
    assert!(read("App/db.md").contains("> App: we chose postgres"));
    assert!(read("Site/web.md").contains("naïve 記憶 text"));
    assert!(read("notes_ a_b/unknown.md").contains("odd names"));
    let list = read("index.md");
    assert!(list.contains("notes: a/b") && list.contains("App"), "{list}");
    // A second one takes the place of the first, but not of anything else.
    call(&p, "mempalace_delete_drawer", json!({"drawer_id": "odd"})).await;
    export::export(&p.store, &to).await.unwrap();
    assert!(!to.join("notes_ a_b").exists() && to.join("App/db.md").exists());
    std::fs::write(folder.path().join("mine.txt"), "x").unwrap();
    assert!(export::export(&p.store, folder.path()).await.is_err());
}
