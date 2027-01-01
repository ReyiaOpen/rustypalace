//! Finds out whether a palace is in order, and repairs one in Chroma's files.

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

use crate::backup::{self, Kind};
use crate::config::Settings;
use crate::local::{DATABASE, Fix, Health, Local, Problem, blocking, disk};
use crate::palace::Palace;
use crate::store::Store;

/// From this many drawers on, a search without an index takes noticeably long.
const LARGE: i64 = 50_000;
/// How many texts are turned into vectors at once.
const PART: usize = 256;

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
        let names = [&self.settings.collection, "mempalace_closets", "mempalace_assets"];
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
        for name in [&self.settings.collection, "mempalace_closets", "mempalace_assets"] {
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
    if store.chroma.is_none() {
        let palace = Palace::open(settings).await?;
        let done = palace.store.repair_indexes().await?;
        let mut out = check(settings).await?;
        out["changed"] = (!done.is_empty()).into();
        out["built_again"] = json!(done);
        return Ok(out);
    }
    let (done, backup) = repair_files(&store, settings, options).await?;
    let mut out = check(settings).await?;
    out["changed"] = (!done.is_empty()).into();
    out["repaired"] = json!(done);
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

async fn repair_files(
    store: &Store,
    settings: &Settings,
    options: &Repair,
) -> Result<(Vec<String>, Option<Value>)> {
    let local = &store.chroma.as_ref().context("this palace is not in files")?.local;
    let _mining = store
        .mining_lock()
        .await?
        .context("another program is writing this palace. Stop it, or wait until it is done")?;
    let mut kept = None;
    if options.backup {
        let made = backup::make(store, Kind::BeforeRepair, None).await;
        let made = made.context("nothing was repaired. Add --no-backup to do it without one")?;
        kept = Some(made["path"].clone());
    }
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
    local.set_repairing(true);
    let vectors = repair_vectors(store, settings, options, &mut done).await;
    local.set_repairing(false);
    vectors?;
    Ok((done, kept))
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
    done: &mut Vec<String>,
) -> Result<()> {
    let local = &store.chroma.as_ref().context("this palace is not in files")?.local;
    let mut palace = None;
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
        if name == "mempalace_assets" {
            done.push(format!(
                "{name}: {} pictures and sounds lost their vectors. Those come from the files, so \
                 mine them again",
                lost.len()
            ));
            continue;
        }
        if palace.is_none() {
            palace = Some(Palace::open(settings).await?);
        }
        let embedder = palace.as_ref().context("the palace was just opened")?.embedder().await?;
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
