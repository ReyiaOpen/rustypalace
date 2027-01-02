//! Finds out whether a palace is in order, and repairs it.

use anyhow::{Context, Result, bail, ensure};
use futures_util::TryStreamExt;
use serde_json::{Value, json};

use crate::backup::{self, Kind};
use crate::config::Settings;
use crate::encoding::{STAND_INS, mend};
use crate::local::{DATABASE, Fix, Garbled, Health, Local, Problem, blocking, disk};
use crate::mine::project::hall;
use crate::palace::Palace;
use crate::store::{Change, MiningLock, NewDrawer, Store};
use crate::text::{ESCAPE_PREFIX, now_iso};

/// From this many drawers on, a search without an index takes noticeably long.
const LARGE: i64 = 50_000;
/// How many texts are turned into vectors at once.
const PART: usize = 256;
/// Pictures and sounds, which have no text of their own.
const ASSETS: &str = "mempalace_assets";

fn report(store: &Store, health: &Health) -> Value {
    let storage = if store.chroma.is_some() { "chroma" } else { "postgresql" };
    let mut out = json!({
        "success": health.problems.is_empty(), "storage": storage,
        "palace": store.settings.palace_path(),
        "problems": health.problems.iter().map(Problem::to_json).collect::<Vec<_>>(),
        "collections": health.collections,
    });
    if !health.notes.is_empty() {
        out["notes"] = json!(health.notes);
    }
    out
}

fn check_disk(store: &Store, health: &mut Health) {
    let (least, folder) = (store.settings.min_free_bytes(), store.settings.palace_path());
    if let Err(e) = disk::check(folder.as_ref(), 0, least, "new drawers") {
        health.problems.push(Problem::new("disk", format!("{e:#}"), Fix::Told));
    }
}

/// Looks for everything that can be wrong with the storage of a palace. Changes nothing.
pub async fn check(settings: &Settings) -> Result<Value> {
    let store = Store::new(settings)?;
    if let Some(chroma) = &store.chroma {
        // Not through the palace, which does not open when its database is damaged.
        let mut health = blocking(|| chroma.local.check())?;
        check_disk(&store, &mut health);
        return Ok(report(&store, &health));
    }
    let palace = Palace::open(settings).await?;
    let health = palace.store.check_postgres().await?;
    Ok(report(&palace.store, &health))
}

impl Store {
    async fn check_postgres(&self) -> Result<Health> {
        let mut health = Health::default();
        let names = [&self.settings.collection, "mempalace_closets", ASSETS];
        for name in names {
            let store = self.sibling(name);
            if !store.exists().await? {
                continue;
            }
            let indexes = store.index_rows().await?;
            let (unfinished, building) = store.unfinished().await?;
            for index in unfinished {
                if building {
                    health.notes.push(format!(
                        "PostgreSQL is building an index for {name} at this moment, so {index} is \
                         not in use yet"
                    ));
                    continue;
                }
                let what = format!("the index {index} was not finished, so it is not used");
                health.problems.push(Problem::new(name, what, Fix::Repair));
            }
            let about = store.table_state().await?;
            let rows = about["rows"].as_i64().unwrap_or(0);
            let (dead, analyzed) = (about["dead"].as_i64().unwrap_or(0), &about["analyzed"]);
            if *analyzed == false && rows + dead > 1_000 {
                health.notes.push(format!(
                    "PostgreSQL has never counted what is in {name}, so it may plan searches \
                     badly. Run `rustypalace pg analyze`"
                ));
            }
            // PostgreSQL cleans a vector index drawer by drawer, and starts at a fifth of the rows.
            let vectors =
                indexes.iter().any(|(_, sql, valid)| *valid && sql.contains("USING hnsw"));
            if vectors && dead > 10_000 && dead > rows / 10 {
                health.notes.push(format!(
                    "{dead} old rows of {name} are still in its vector index, and PostgreSQL takes \
                     long to remove them. `rustypalace pg reindex` is quicker"
                ));
            } else if dead > 10_000 && dead > rows / 4 {
                health.notes.push(format!(
                    "{dead} old rows of {name} still take up room. PostgreSQL removes them by \
                     itself, unless autovacuum is off"
                ));
            }
            if name == self.settings.collection && rows > LARGE && self.seal.is_none() {
                let vectors = store.vector_indexes().await?;
                if !building && vectors.iter().all(|i| !i.valid) {
                    health.notes.push(format!(
                        "a search by meaning compares all {rows} drawers. Build an index with \
                         `rustypalace pg index`"
                    ));
                }
                if !indexes.iter().any(|(_, sql, _)| sql.contains("'wing'")) {
                    health.notes.push(
                        "lists of a large wing are slow without an index. Build one with \
                         `rustypalace pg wing-index`"
                            .into(),
                    );
                }
            }
            if name != ASSETS {
                store.garbled().await?.report(name, &mut health);
            }
            health.collections.insert(name.to_owned(), about);
        }
        // Counted only when the server keeps checksums of its files.
        let sql = "SELECT COALESCE(checksum_failures, 0) FROM pg_stat_database
                   WHERE datname = current_database()";
        let failures: i64 = self.conn().await?.query_one(sql, &[]).await?.get(0);
        if failures > 0 {
            let what = format!("PostgreSQL found {failures} damaged pages in this database");
            health.problems.push(Problem::new("database", what, Fix::Restore));
        }
        if self.bound().is_some() {
            let found = self.check_encryption().await?;
            if found["success"] != true {
                let what = "rows were changed outside RustyPalace. `rustypalace encryption check` \
                            tells which";
                health.problems.push(Problem::new("encryption", what, Fix::Told));
            }
        }
        Ok(health)
    }

    /// The texts of a table in PostgreSQL that were read with the wrong encoding.
    async fn garbled(&self) -> Result<Garbled> {
        // What is encrypted can only be looked at here. All else with a null byte is escaped.
        let sql = format!(
            "SELECT id, document, metadata, NULL::float8 FROM {} WHERE {} AND ({}
                 OR starts_with(document, $1) OR strpos(document, $2) > 0
                 OR strpos(document, $3) > 0)",
            self.table,
            self.scope,
            self.seal.is_some()
        );
        let [_, lost, symbol] = STAND_INS.map(String::from);
        let conn = self.conn().await?;
        let found = conn.query_raw(&sql, [ESCAPE_PREFIX, &lost, &symbol]).await?;
        let (mut rows, mut out) = (std::pin::pin!(found), Garbled::default());
        while let Some(row) = rows.try_next().await? {
            // A row that cannot be decrypted is a matter for `check_encryption`.
            if let Ok(drawer) = self.row(&row) {
                out.add(drawer.id, &drawer.document);
            }
        }
        Ok(out)
    }

    /// What PostgreSQL noted about the table, which is quick to ask and nearly right.
    async fn table_state(&self) -> Result<Value> {
        let sql = "SELECT GREATEST(c.reltuples, s.n_live_tup)::bigint, s.n_dead_tup,
                       s.last_analyze IS NOT NULL OR s.last_autoanalyze IS NOT NULL
                           OR c.reltuples >= 0,
                       pg_total_relation_size(c.oid)
                   FROM pg_class c LEFT JOIN pg_stat_all_tables s ON s.relid = c.oid
                   WHERE c.oid = to_regclass($1)";
        let row = self.conn().await?.query_one(sql, &[&self.table]).await?;
        Ok(json!({
            "rows": row.get::<_, Option<i64>>(0).unwrap_or(0),
            "dead": row.get::<_, Option<i64>>(1).unwrap_or(0),
            "analyzed": row.get::<_, bool>(2), "bytes": row.get::<_, Option<i64>>(3),
        }))
    }

    /// Builds the indexes again that were not finished. Returns their names.
    async fn repair_indexes(&self) -> Result<Vec<String>> {
        let mut done = Vec::new();
        for name in [&self.settings.collection, "mempalace_closets", ASSETS] {
            let store = self.sibling(name);
            if !store.exists().await? {
                continue;
            }
            for index in store.unfinished().await?.0 {
                if store.build_again(&index).await? {
                    done.push(index);
                }
            }
        }
        Ok(done)
    }
}

pub struct Repair {
    /// Do it, and not only say what would be done.
    pub yes: bool,
    /// Make a backup first.
    pub backup: bool,
    /// Make the vector indexes again even if they look right.
    pub rebuild: bool,
}

/// Repairs what `check` finds, as far as that is possible.
pub async fn repair(settings: &Settings, options: &Repair) -> Result<Value> {
    let store = Store::new(settings)?;
    let before = check(settings).await?;
    let nothing = before["success"] == true && !(options.rebuild && store.chroma.is_some());
    if nothing && options.yes && finish_indexes(&store)? {
        let mut out = check(settings).await?;
        out["changed"] = true.into();
        out["note"] = "the vector index was brought up to date".into();
        return Ok(out);
    }
    if nothing || !options.yes {
        let mut out = before;
        out["changed"] = false.into();
        out["note"] = match nothing {
            true => "nothing has to be repaired",
            false => "nothing was changed. Add --yes to repair this",
        }
        .into();
        return Ok(out);
    }
    let mut built = Vec::new();
    let (done, backup) = if store.chroma.is_some() {
        repair_files(&store, settings, options).await?
    } else {
        let palace = Palace::open(settings).await?;
        built = palace.store.repair_indexes().await?;
        repair_rows(&palace, options).await?
    };
    let mut out = check(settings).await?;
    out["changed"] = (!done.is_empty() || !built.is_empty()).into();
    out["repaired"] = json!(done);
    if store.chroma.is_none() {
        out["built_again"] = json!(built);
    }
    if let Some(backup) = backup {
        out["backup"] = backup;
    }
    Ok(out)
}

/// Updates the vector indexes of Chroma for which many writes wait. Returns whether there were any.
fn finish_indexes(store: &Store) -> Result<bool> {
    let Some(chroma) = &store.chroma else { return Ok(false) };
    let mut any = false;
    for name in blocking(|| chroma.local.collections())? {
        if let Some(collection) = &store.sibling(&name).chroma
            && blocking(|| collection.index_lags())?
        {
            blocking(|| collection.finish_index())?;
            any = true;
        }
    }
    Ok(any)
}

/// Keeps other mines out, and makes a backup if that is wanted.
async fn prepare(store: &Store, options: &Repair) -> Result<(MiningLock, Option<Value>)> {
    let lock = store
        .mining_lock()
        .await?
        .context("another program is writing this palace. Stop it, or wait until it is done")?;
    if !options.backup {
        return Ok((lock, None));
    }
    let made = backup::make(store, Kind::BeforeRepair, None).await;
    let made = made.context("nothing was repaired. Add --no-backup to do it without one")?;
    Ok((lock, Some(made["path"].clone())))
}

/// Reads garbled text in PostgreSQL again.
async fn repair_rows(palace: &Palace, options: &Repair) -> Result<(Vec<String>, Option<Value>)> {
    let mut garbled = Vec::new();
    for name in [&palace.store.settings.collection, "mempalace_closets"] {
        let store = palace.store.sibling(name);
        if store.exists().await? {
            garbled.push((store.garbled().await?.ids, store, name));
        }
    }
    garbled.retain(|(ids, ..)| !ids.is_empty());
    if garbled.is_empty() {
        return Ok((vec![], None));
    }
    let (_mining, kept) = prepare(&palace.store, options).await?;
    let mut done = Vec::new();
    for (ids, store, name) in garbled {
        done.push(mend_texts(palace, &store, name, &ids).await?);
    }
    Ok((done, kept))
}

/// Reads garbled text again, and makes new vectors for it. Returns what was done.
async fn mend_texts(palace: &Palace, store: &Store, name: &str, ids: &[String]) -> Result<String> {
    tracing::info!("{name}: {} garbled texts are read again", ids.len());
    let mut count = 0;
    for (number, part) in ids.chunks(PART).enumerate() {
        let mut rows = Vec::new();
        for drawer in store.get(part).await? {
            let Some(text) = mend(&drawer.document) else { continue };
            let (document, mut metadata) = (text.replace("\r\n", "\n"), drawer.metadata);
            if metadata.contains_key("hall") {
                metadata.insert("hall".into(), hall(&document).into());
            }
            metadata.insert("source_encoding".into(), "utf-16".into());
            metadata.insert("last_modified".into(), now_iso().into());
            rows.push(NewDrawer { id: drawer.id, document, metadata });
        }
        count += rows.len();
        palace.file_in(store, rows, Change::default()).await?;
        if number % 20 == 19 {
            tracing::info!("{name}: {} of {}", (number + 1) * PART, ids.len());
        }
    }
    Ok(format!("{name}: read {count} garbled texts again, and made new vectors for them"))
}

async fn repair_files(
    store: &Store,
    settings: &Settings,
    options: &Repair,
) -> Result<(Vec<String>, Option<Value>)> {
    let local = &store.chroma.as_ref().context("this palace is not in files")?.local;
    let (_mining, kept) = prepare(store, options).await?;
    let health = blocking(|| local.check())?;
    let has = |part: &str| health.problems.iter().any(|p| p.part == part);
    let mut done = Vec::new();
    let damaged =
        |part: &str| health.problems.iter().any(|p| p.part == part && p.fix == Fix::Salvage);
    if damaged(DATABASE) {
        done.push(repair_database(local)?);
    }
    for path in local.side_files().0 {
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        if damaged(&name) {
            let short = blocking(|| local.salvage_side(&path)).with_context(|| {
                format!("{name} is too damaged. Bring back a backup with `rustypalace restore`")
            })?;
            done.push(match short.as_slice() {
                [] => format!("{name}: made a new file, and nothing was lost"),
                short => format!(
                    "{name}: made a new file with what could still be read. Some of its {} are lost",
                    short.join(" and ")
                ),
            });
        }
    }
    if has("word index") {
        let texts = blocking(|| local.repair_words())?;
        done.push(format!("made the word index again, with {texts} texts"));
    }
    let mut palace = None;
    local.set_repairing(true);
    let vectors = repair_vectors(store, settings, options, &mut palace, &mut done).await;
    local.set_repairing(false);
    vectors?;
    // Last, because this changes the word index and the vector index too.
    for (name, texts) in blocking(|| local.garbled())? {
        if texts.ids.is_empty() {
            continue;
        }
        let own = store.sibling(&name);
        let palace = opened(&mut palace, settings).await?;
        done.push(mend_texts(palace, &own, &name, &texts.ids).await?);
        let collection = own.chroma.as_ref().context("this palace is not in files")?;
        blocking(|| collection.finish_index())?;
    }
    Ok((done, kept))
}

/// Opens the palace for the first repair that needs its model.
async fn opened<'a>(palace: &'a mut Option<Palace>, settings: &Settings) -> Result<&'a Palace> {
    Ok(match palace {
        Some(palace) => palace,
        None => palace.insert(Palace::open(settings).await?),
    })
}

fn repair_database(local: &Local) -> Result<String> {
    if blocking(|| local.repair_database()).is_ok() {
        return Ok(format!("{DATABASE}: made its indexes again, and nothing was lost"));
    }
    let saved = blocking(|| local.salvage_chroma())
        .context("the database is too damaged. Bring back a backup with `rustypalace restore`")?;
    let mut out = format!(
        "{DATABASE}: made a new file with the {} drawers and closets that could be read",
        saved.drawers
    );
    if saved.lost > 0 {
        out += &format!(". The text of {} is lost", saved.lost);
    }
    if saved.homeless > 0 {
        out += &format!(". {} of them lost their wing or room", saved.homeless);
    }
    Ok(out)
}

async fn repair_vectors(
    store: &Store,
    settings: &Settings,
    options: &Repair,
    palace: &mut Option<Palace>,
    done: &mut Vec<String>,
) -> Result<()> {
    let local = &store.chroma.as_ref().context("this palace is not in files")?.local;
    for name in blocking(|| local.collections())? {
        let own = store.sibling(&name);
        let collection = own.chroma.as_ref().context("this palace is not in files")?;
        let writes = blocking(|| collection.repair_numbers())?;
        if writes > 0 {
            done.push(format!("{name}: brought back {writes} writes that were passed over"));
        }
        let (changed, lost) = blocking(|| collection.repair_index(options.rebuild))?;
        if changed {
            done.push(format!("{name}: made the vector index again from what was left of it"));
        }
        if lost.is_empty() {
            continue;
        }
        if name == ASSETS {
            done.push(format!(
                "{name}: {} pictures and sounds lost their vectors. Those come from the files, so \
                 mine them again",
                lost.len()
            ));
            continue;
        }
        let embedder = opened(palace, settings).await?.embedder().await?;
        tracing::info!("{name}: {} drawers need a new vector", lost.len());
        for (number, ids) in lost.chunks(PART).enumerate() {
            let drawers = own.get(ids).await?;
            let texts = drawers.iter().map(|d| d.document.clone()).collect();
            let vectors = embedder.embed(texts).await?;
            ensure!(vectors.len() == drawers.len(), "the model left out some drawers");
            let rows: Vec<(String, Vec<f32>)> =
                drawers.into_iter().map(|d| d.id).zip(vectors).collect();
            blocking(|| collection.add_vectors(&rows))?;
            if number % 20 == 19 {
                tracing::info!("{name}: {} of {}", (number + 1) * PART, lost.len());
            }
        }
        blocking(|| collection.finish_index())?;
        done.push(format!("{name}: made new vectors for {} drawers", lost.len()));
    }
    Ok(())
}

/// Lets PostgreSQL count what is in the tables of this palace.
pub async fn analyze(store: &Store) -> Result<Value> {
    if store.chroma.is_some() {
        bail!("this palace is in Chroma's files, which need no such thing");
    }
    Ok(json!({"success": true, "analyzed": store.analyze().await?}))
}
