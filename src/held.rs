//! Keeps the vectors of a palace in the memory of `serve`, and follows what any program writes.
//!
//! In PostgreSQL, triggers note the ids of the drawers that change, as long as a server asks for
//! it. In Chroma, its own queue tells. Each search first takes in what was written before it, and
//! the storage reads and checks the drawers that are found. Whenever the memory cannot answer, the
//! storage does.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use futures_util::TryStreamExt;
use pgvector::Vector;
use serde::Serialize;

use crate::cache::{Cache, Scope};
use crate::filter::Params;
use crate::local::blocking;
use crate::palace::Palace;
use crate::room::Room;
use crate::store::{Drawer, NOT_BOOKKEEPING, Query, Store};

/// How often the memory takes in changes when nobody searches, and grows again if there is room.
const TICK: Duration = Duration::from_secs(1);
/// How often to look whether memory is short. Other programs can take a lot in a second.
const GLANCE: Duration = Duration::from_millis(100);
/// How long to wait after something went wrong.
const PATIENCE: Duration = Duration::from_secs(60);
/// A search does not wait for more changes than this. The storage answers it.
const MANY: usize = 2_000;
/// Found beside what was asked for, in case some drawers are gone or have moved.
const SPARE: usize = 32;
/// Ids are noted while a server has asked for it within this many minutes.
const LEASE: i32 = 60;

/// `changed_drawers` holds ids only while `held_palaces` says that a server needs them. They can
/// be those of several palaces, so only the owner of the table sees them.
pub const SETUP: &str = "
CREATE TABLE IF NOT EXISTS rustypalace.held_palaces (
    relation oid PRIMARY KEY, asked timestamptz NOT NULL);
CREATE TABLE IF NOT EXISTS rustypalace.changed_drawers (
    n bigint GENERATED ALWAYS AS IDENTITY, relation oid NOT NULL, id text,
    writer bigint NOT NULL, at timestamptz NOT NULL DEFAULT clock_timestamp());
CREATE INDEX IF NOT EXISTS changed_drawers_writer
    ON rustypalace.changed_drawers (relation, writer);
ALTER TABLE rustypalace.changed_drawers ENABLE ROW LEVEL SECURITY;
CREATE OR REPLACE FUNCTION rustypalace.note_changes() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE writer bigint;
BEGIN
    IF NOT EXISTS (SELECT 1 FROM rustypalace.held_palaces
                   WHERE relation = TG_RELID AND asked > now() - interval '60 minutes') THEN
        RETURN NULL;
    END IF;
    writer := pg_current_xact_id()::text::bigint;
    IF TG_OP = 'INSERT' THEN
        INSERT INTO rustypalace.changed_drawers (relation, id, writer)
            SELECT TG_RELID, id, writer FROM added;
    ELSIF TG_OP = 'DELETE' THEN
        INSERT INTO rustypalace.changed_drawers (relation, id, writer)
            SELECT TG_RELID, id, writer FROM removed;
    ELSIF TG_OP = 'UPDATE' THEN
        INSERT INTO rustypalace.changed_drawers (relation, id, writer)
            SELECT TG_RELID, id, writer FROM added UNION SELECT TG_RELID, id, writer FROM removed;
    ELSE
        INSERT INTO rustypalace.changed_drawers (relation, id, writer)
            VALUES (TG_RELID, NULL, writer);
    END IF;
    RETURN NULL;
END $$;
REVOKE ALL ON FUNCTION rustypalace.note_changes() FROM PUBLIC;
";

/// A drawer as the storage has it now.
pub struct Fresh {
    pub id: String,
    /// The wing and room. `None` for a drawer that is gone.
    pub place: Option<(String, String)>,
    /// `None` when the one in memory is still right.
    pub vector: Option<Vec<f32>>,
}

/// What was written to a palace in Chroma.
pub struct Changes {
    /// The last write that is among them.
    pub to: i64,
    pub rows: Vec<Fresh>,
    /// Whether there are no more.
    pub all: bool,
}

/// How far the memory has followed the storage.
enum Feed {
    Table {
        relation: u32,
        /// Writers from this one on may have noted something that was not seen yet.
        from: i64,
        /// The notes of those writers that were seen.
        seen: Vec<(i64, i64)>,
        /// When the server was last asked, by its own clock, in seconds.
        at: f64,
        renewed: f64,
    },
    Files {
        segment: String,
        seen: i64,
    },
}

#[derive(PartialEq)]
enum Step {
    Current,
    /// There are more changes than a search should wait for.
    Behind,
}

/// How much is in memory.
#[derive(Debug, Serialize)]
pub struct Holding {
    pub drawers: usize,
    /// The vectors that are there, and all that could be.
    pub vector_bytes: u64,
    pub all_bytes: u64,
}

/// What a store keeps in memory.
#[derive(Default)]
pub struct Held {
    cache: Arc<RwLock<Option<Cache>>>,
    feed: tokio::sync::Mutex<Option<Feed>>,
    ready: AtomicBool,
    /// Drawers that a search found here and not in the storage.
    doubtful: Mutex<Vec<String>>,
}

impl Held {
    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    fn take_in(&self, rows: &[Fresh]) -> Result<()> {
        let mut cache = self.cache.write().unwrap();
        let cache = cache.as_mut().context("nothing is in memory")?;
        for row in rows {
            let Some((wing, room)) = &row.place else {
                cache.remove(&row.id);
                continue;
            };
            let place = cache.put(&row.id, wing, room);
            if let Some(vector) = &row.vector {
                ensure!(vector.len() == cache.dimension(), "the vectors have another size now");
                cache.fill(place, vector);
            }
        }
        Ok(())
    }
}

fn least(room: Room, keep_free: Option<u64>) -> u64 {
    keep_free.unwrap_or(room.total / 10)
}

fn is_short(keep_free: Option<u64>) -> bool {
    Room::now().is_some_and(|room| room.free < least(room, keep_free))
}

/// Has the system get back each large piece of memory as soon as it is freed. Left to itself, glibc
/// stops doing so once some piece of up to 32 MB was freed, as happens while Chroma's list of ids
/// is read. Vectors that were let go then stayed with this process.
fn give_back_freed_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: it only changes a setting of the allocator, which takes a lock for that.
    unsafe {
        libc::mallopt(libc::M_MMAP_THRESHOLD, 1 << 20);
    }
}

/// Gives back what loading has freed in small pieces, such as a list of all ids.
fn give_back_scraps() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: it only touches memory that the allocator knows to be free.
    unsafe {
        libc::malloc_trim(0);
    }
}

/// Lets go of vectors when memory is short. Returns whether there is room for more of them.
fn fit(cache: &mut Cache, keep_free: Option<u64>) -> bool {
    let Some(room) = Room::now() else { return true };
    let least = least(room, keep_free);
    let block = cache.block_size();
    if room.free < least {
        cache.release(((least - room.free) / block + 1) as usize);
    }
    cache.tight = room.free < least + 2 * block;
    // Some more than that, so that it does not take and give back the same block all the time.
    room.free > least + least / 4 + 2 * block
}

impl Palace {
    /// Holds the vectors in memory until the program ends, and leaves `keep_free` bytes to others.
    pub async fn hold(&self, keep_free: Option<u64>) {
        give_back_freed_memory();
        let caches = [&self.store, &self.closets].map(|store| Arc::downgrade(&store.held.cache));
        // On a thread of its own, because the work of the others can take longer than there is
        // time: they read files, and wait for the disk.
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(GLANCE);
                let caches: Vec<_> = caches.iter().filter_map(Weak::upgrade).collect();
                if caches.is_empty() {
                    return;
                }
                for cache in caches {
                    if is_short(keep_free)
                        && let Some(cache) = &mut *cache.write().unwrap()
                    {
                        fit(cache, keep_free);
                    }
                }
            }
        });
        let stores = [&self.store, &self.closets].map(|store| store.hold(keep_free));
        futures_util::future::join_all(stores).await;
    }
}

impl Store {
    async fn hold(&self, keep_free: Option<u64>) {
        if self.seal.is_some() {
            return; // An encrypted palace is always searched in memory.
        }
        let (mut all, mut told) = (true, String::new());
        loop {
            let pause = match self.tend(keep_free, &mut all).await {
                Ok(()) => TICK,
                Err(error) => {
                    let why = format!("{error:#}");
                    if why != told {
                        let name = &self.settings.collection;
                        tracing::warn!("{name} is searched in the storage for now: {why}");
                        told = why;
                    }
                    self.let_go().await;
                    PATIENCE
                }
            };
            tokio::time::sleep(pause).await;
        }
    }

    async fn let_go(&self) {
        let mut feed = self.held.feed.lock().await;
        self.held.ready.store(false, Ordering::Release);
        *feed = None;
        *self.held.cache.write().unwrap() = None;
    }

    /// Loads the palace, or takes in what changed and looks at the room there is.
    async fn tend(&self, keep_free: Option<u64>, all: &mut bool) -> Result<()> {
        if !self.held.is_ready() {
            let start = Instant::now();
            let Some(dimension) = self.dimension().await? else { return Ok(()) };
            self.bring_in(dimension, keep_free).await?;
            while self.follow(true).await? != Step::Current {}
            self.held.ready.store(true, Ordering::Release);
            give_back_scraps();
            *all = self.told(Some(start.elapsed()), *all);
            return Ok(());
        }
        while self.follow(true).await? != Step::Current {}
        let doubtful = std::mem::take(&mut *self.held.doubtful.lock().unwrap());
        if !doubtful.is_empty() {
            let _feed = self.held.feed.lock().await;
            self.held.take_in(&self.fresh(&doubtful).await?)?;
        }
        let start = Instant::now();
        loop {
            let more = match &mut *self.held.cache.write().unwrap() {
                Some(cache) => fit(cache, keep_free),
                None => false,
            };
            if !more || start.elapsed() > TICK || !self.fill_one().await? {
                break;
            }
        }
        *all = self.told(None, *all);
        Ok(())
    }

    /// Logs what is in memory when it was `loaded`, or when that is all of it again or no longer.
    /// Returns whether it is.
    fn told(&self, loaded: Option<Duration>, before: bool) -> bool {
        let Some(Holding { drawers, vector_bytes, all_bytes }) = self.in_memory() else {
            return before;
        };
        let (name, all) = (&self.settings.collection, vector_bytes == all_bytes);
        let gb = |bytes| bytes as f64 / f64::from(1 << 30);
        let held = format!("{:.1} of {:.1} GB of vectors", gb(vector_bytes), gb(all_bytes));
        match loaded {
            Some(time) => {
                let seconds = time.as_secs_f64();
                tracing::info!("{name}: {drawers} drawers in memory after {seconds:.0} s, {held}");
            }
            None if all != before => tracing::info!("{name}: {held} in memory, as there is room"),
            None => {}
        }
        all
    }

    /// What is searched in memory, once it is ready.
    pub fn in_memory(&self) -> Option<Holding> {
        let cache = self.held.cache.read().unwrap();
        let cache = cache.as_ref().filter(|_| self.held.is_ready())?;
        let (blocks, full) = cache.blocks();
        let bytes = |blocks| blocks as u64 * cache.block_size();
        Some(Holding {
            drawers: cache.drawers(),
            vector_bytes: bytes(full),
            all_bytes: bytes(blocks),
        })
    }

    /// Reads the vectors of a block that had to do without. Returns whether there was one.
    async fn fill_one(&self) -> Result<bool> {
        let bare = self.held.cache.read().unwrap().as_ref().and_then(|cache| cache.bare());
        let Some((number, changes, ids)) = bare else { return Ok(false) };
        let mut found = Vec::with_capacity(ids.len());
        for part in ids.chunks(MANY) {
            let rows = self.fresh(part).await?.into_iter();
            found.extend(rows.filter_map(|row| Some((row.id, row.vector?))));
        }
        if let Some(cache) = &mut *self.held.cache.write().unwrap() {
            cache.restore(number, changes, &found);
        }
        Ok(true)
    }

    /// Drawers as the storage has them, with their vectors.
    async fn fresh(&self, ids: &[String]) -> Result<Vec<Fresh>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.fresh(ids));
        }
        let sql = format!("{} AND id = ANY($1)", self.rows_sql());
        let rows = self.conn().await?.query(&sql, &[&ids]).await?;
        let mut rows: HashMap<String, Fresh> =
            rows.iter().map(|row| (row.get(0), fresh(row))).collect();
        let gone = |id: &String| Fresh { id: id.clone(), place: None, vector: None };
        Ok(ids.iter().map(|id| rows.remove(id).unwrap_or_else(|| gone(id))).collect())
    }

    fn rows_sql(&self) -> String {
        format!(
            "SELECT id, COALESCE(metadata->>'wing', ''), COALESCE(metadata->>'room', ''), embedding
             FROM {} WHERE {} AND {NOT_BOOKKEEPING} AND embedding IS NOT NULL",
            self.table, self.scope
        )
    }

    async fn bring_in(&self, dimension: usize, keep_free: Option<u64>) -> Result<()> {
        let cache = Mutex::new(Cache::new(dimension));
        fit(&mut cache.lock().unwrap(), keep_free);
        let (cache, feed) = if let Some(chroma) = &self.chroma {
            let fit = |cache: &mut Cache| _ = fit(cache, keep_free);
            let (segment, seen) = blocking(|| chroma.load(&cache, &fit))?;
            (cache, Feed::Files { segment, seen })
        } else {
            let feed = self.watch_table().await?;
            (self.load_table(cache, keep_free).await?, feed)
        };
        *self.held.feed.lock().await = Some(feed);
        *self.held.cache.write().unwrap() = Some(cache.into_inner().unwrap());
        Ok(())
    }

    /// Sees to it that the ids of changed drawers are noted from now on.
    async fn watch_table(&self) -> Result<Feed> {
        let mut conn = self.conn().await?;
        let tx = conn.transaction().await?;
        // When the lock is there, no writer is left that began before its changes were noted.
        tx.batch_execute(&format!(
            "SET LOCAL lock_timeout = '5s'; LOCK TABLE {} IN SHARE ROW EXCLUSIVE MODE",
            self.table
        ))
        .await
        .context("another program is writing")?;
        let sql = "SELECT to_regclass($1)::oid, ARRAY(SELECT tgname::text FROM pg_trigger
                       WHERE tgrelid = to_regclass($1) AND tgname LIKE 'rustypalace\\_note\\_%'
                       AND tgenabled IN ('O', 'A')),
                       row_security_active('rustypalace.changed_drawers')";
        let row = tx.query_one(sql, &[&self.table]).await?;
        let (relation, there): (u32, Vec<String>) = (row.get(0), row.get(1));
        ensure!(!row.get::<_, bool>(2), "this role may not see which drawers change");
        for (event, tables) in crate::counts::EVENTS {
            let name = format!("rustypalace_note_{event}");
            if !there.contains(&name) {
                let sql = format!(
                    "DROP TRIGGER IF EXISTS {name} ON {table};
                     CREATE TRIGGER {name} AFTER {event} ON {table} {tables}
                         FOR EACH STATEMENT EXECUTE FUNCTION rustypalace.note_changes()",
                    table = self.table
                );
                tx.batch_execute(&sql).await?;
            }
        }
        let sql = "INSERT INTO rustypalace.held_palaces VALUES ($1, now())
                   ON CONFLICT (relation) DO UPDATE SET asked = now()";
        tx.execute(sql, &[&relation]).await?;
        tx.commit().await?;
        let sql = "SELECT pg_snapshot_xmin(pg_current_snapshot())::text::bigint,
                       extract(epoch FROM now())::float8";
        let row = conn.query_one(sql, &[]).await?;
        let (from, at) = (row.get(0), row.get(1));
        Ok(Feed::Table { relation, from, seen: Vec::new(), at, renewed: at })
    }

    /// Reads the table over several connections, each a part of it at a time.
    async fn load_table(
        &self,
        cache: Mutex<Cache>,
        keep_free: Option<u64>,
    ) -> Result<Mutex<Cache>> {
        const PARTS: u32 = 256;
        let conn = self.conn().await?;
        let sql =
            "SELECT pg_relation_size(to_regclass($1)) / current_setting('block_size')::bigint,
                       current_setting('server_version_num')::int >= 140000";
        let row = conn.query_one(sql, &[&self.table]).await?;
        drop(conn);
        // Older versions read the whole table for each part.
        let (pages, by_part): (i64, bool) = (row.get(0), row.get(1));
        let parts = if by_part { PARTS.min(pages as u32 / 100 + 1) } else { 1 };
        let pages = pages as u32 / parts + 1;
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let workers = cores.min(self.settings.pool_max.div_ceil(2)).min(parts as usize);
        let (cache, next) = (Arc::new(cache), AtomicU32::new(0));
        let work = || async {
            let conn = self.conn().await?;
            loop {
                let part = next.fetch_add(1, Ordering::Relaxed);
                if part >= parts {
                    return anyhow::Ok(());
                }
                let mut sql = self.rows_sql();
                if part > 0 {
                    sql += &format!(" AND ctid >= '({},0)'", part * pages);
                }
                if part + 1 < parts {
                    sql += &format!(" AND ctid < '({},0)'", (part + 1) * pages);
                }
                let rows = conn.query_raw(&sql, std::iter::empty::<i32>()).await?;
                let mut rows = std::pin::pin!(rows.try_chunks(1_000));
                while let Some(rows) = rows.try_next().await? {
                    let cache = cache.clone();
                    let keep = move || {
                        // Making the numbers out of bytes takes the longest, and needs no lock.
                        let rows: Vec<Fresh> = rows.iter().map(fresh).collect();
                        let mut cache = cache.lock().unwrap();
                        for row in &rows {
                            let (Some((wing, room)), Some(vector)) = (&row.place, &row.vector)
                            else {
                                continue;
                            };
                            if vector.len() == cache.dimension() {
                                let place = cache.put(&row.id, wing, room);
                                cache.fill(place, vector);
                            }
                        }
                        fit(&mut cache, keep_free);
                    };
                    tokio::task::spawn_blocking(keep).await?;
                }
            }
        };
        futures_util::future::try_join_all((0..workers).map(|_| work())).await?;
        Arc::into_inner(cache).context("the cache is still being filled")
    }

    /// Takes in what was written. `patient` is for the work in the background.
    async fn follow(&self, patient: bool) -> Result<Step> {
        let mut feed = self.held.feed.lock().await;
        match feed.as_mut().context("nothing is in memory")? {
            Feed::Files { segment, seen } => {
                let chroma = self.chroma.as_ref().context("this palace is not in Chroma")?;
                let known = |id: &str| {
                    self.held.cache.read().unwrap().as_ref().is_some_and(|c| c.find(id).is_some())
                };
                let changes = blocking(|| chroma.changes(segment, *seen, MANY, patient, &known))?;
                let Some(changes) = changes else { return Ok(Step::Behind) };
                self.held.take_in(&changes.rows)?;
                *seen = changes.to;
                Ok(if changes.all { Step::Current } else { Step::Behind })
            }
            Feed::Table { relation, from, seen, at, renewed } => {
                let sql = "SELECT pg_snapshot_xmin(pg_current_snapshot())::text::bigint,
                               extract(epoch FROM now())::float8, to_regclass($1)::oid,
                               c.writers, c.numbers, c.ids
                           FROM (SELECT COALESCE(array_agg(writer), '{}') AS writers,
                                     COALESCE(array_agg(n), '{}') AS numbers,
                                     COALESCE(array_agg(id), '{}') AS ids
                                 FROM rustypalace.changed_drawers
                                 WHERE relation = $2 AND writer >= $3 AND n <> ALL($4)) AS c";
                let numbers: Vec<i64> = seen.iter().map(|(_, n)| *n).collect();
                let conn = self.conn().await?;
                let sql = conn.prepare_cached(sql).await?;
                let row = conn.query_one(&sql, &[&self.table, relation, from, &numbers]).await?;
                let (next, now): (i64, f64) = (row.get(0), row.get(1));
                if row.get::<_, Option<u32>>(2) != Some(*relation) {
                    bail!("the table was made again");
                }
                if now - *at > f64::from(LEASE) * 30.0 {
                    bail!("the server was away for too long");
                }
                let ids: Vec<Option<String>> = row.get(5);
                if ids.len() > MANY && !patient {
                    return Ok(Step::Behind);
                }
                let mut ids: Vec<String> =
                    ids.into_iter().collect::<Option<_>>().context("the table was emptied")?;
                ids.sort_unstable();
                ids.dedup();
                drop(conn);
                for part in ids.chunks(MANY) {
                    self.held.take_in(&self.fresh(part).await?)?;
                }
                let writers: Vec<i64> = row.get(3);
                seen.extend(writers.into_iter().zip(row.get::<_, Vec<i64>>(4)));
                seen.retain(|(writer, _)| *writer >= next);
                if now - *renewed > f64::from(LEASE) * 5.0 {
                    let conn = self.conn().await?;
                    let sql =
                        "UPDATE rustypalace.held_palaces SET asked = now() WHERE relation = $1";
                    conn.execute(sql, &[relation]).await?;
                    // Another server has had the time to see these too.
                    let sql = "DELETE FROM rustypalace.changed_drawers WHERE relation = $1
                               AND writer < $2 AND at < now() - interval '60 minutes'";
                    conn.execute(sql, &[relation, &next]).await?;
                    *renewed = now;
                }
                (*from, *at) = (next, now);
                Ok(Step::Current)
            }
        }
    }

    /// The nearest drawers by the vectors in memory. `None` when the storage has to search.
    pub async fn nearest_held(
        &self,
        vector: &[f32],
        limit: usize,
        query: &Query,
    ) -> Result<Option<Vec<Drawer>>> {
        if !self.held.is_ready() {
            return Ok(None);
        }
        let Some(scope) = Scope::of(query) else { return Ok(None) };
        match self.follow(false).await {
            Ok(Step::Current) => {}
            Ok(Step::Behind) => return Ok(None),
            Err(error) => {
                // The work in the background meets the same, says so, and begins again.
                tracing::debug!("cannot follow the storage: {error:#}");
                return Ok(None);
            }
        }
        let wanted = limit + SPARE;
        let found = blocking(|| {
            let cache = self.held.cache.read().unwrap();
            cache.as_ref().map(|c| c.nearest(vector, &scope, wanted, self.settings.exact))
        });
        let Some(mut found) = found else { return Ok(None) };
        let aside = std::mem::take(&mut found.aside);
        let others = match aside.is_empty() {
            true => vec![],
            false => self.distances(vector, &aside, wanted).await?,
        };
        let mut found = found.with(others, wanted);
        let all = found.len() < wanted;
        let ids: Vec<String> = found.iter().map(|(id, _)| id.clone()).collect();
        let mut rows = self.covered_rows(&ids, query).await?;
        let mut gone = Vec::new();
        found.retain(|(id, _)| {
            let there = rows.contains_key(id);
            if !there {
                gone.push(id.clone());
            }
            there
        });
        if !gone.is_empty() {
            self.held.doubtful.lock().unwrap().extend(gone);
        }
        if found.len() < limit && !all {
            return Ok(None);
        }
        found.truncate(limit);
        let with = |(id, distance): (String, f64)| {
            Some(Drawer { distance: Some(distance), ..rows.remove(&id)? })
        };
        Ok(Some(found.into_iter().filter_map(with).collect()))
    }

    /// Compares these drawers in the storage.
    async fn distances(
        &self,
        vector: &[f32],
        ids: &[String],
        limit: usize,
    ) -> Result<Vec<(String, f64)>> {
        if let Some(chroma) = &self.chroma {
            return blocking(|| chroma.among(vector, ids, limit));
        }
        let sql = format!(
            "SELECT id, embedding <=> $1::vector FROM {} WHERE {} AND id = ANY($2)
             AND embedding IS NOT NULL ORDER BY 2 LIMIT $3",
            self.table, self.scope
        );
        let vector = Vector::from(vector.to_vec());
        let rows = self.conn().await?.query(&sql, &[&vector, &ids, &(limit as i64)]).await?;
        let distance = |d: f64| if d.is_nan() { 1.0 } else { d };
        Ok(rows.iter().map(|r| (r.get(0), distance(r.get(1)))).collect())
    }

    /// Those of these drawers that a query covers, by id.
    async fn covered_rows(&self, ids: &[String], query: &Query) -> Result<HashMap<String, Drawer>> {
        let rows = if let Some(chroma) = &self.chroma {
            blocking(|| chroma.covered(ids, query))?
        } else {
            let mut p = Params::default();
            let filter = self.where_sql(query, &mut p)?;
            let ids = p.push(ids.to_vec());
            let sql = format!(
                "SELECT id, document, metadata, NULL::float8 FROM {} WHERE {filter} AND id = ANY({ids})",
                self.table
            );
            let rows = self.conn().await?.query(&sql, &p.refs()).await?;
            rows.iter().map(|r| self.row(r)).collect::<Result<_>>()?
        };
        Ok(rows.into_iter().map(|d| (d.id.clone(), d)).collect())
    }
}

fn fresh(row: &tokio_postgres::Row) -> Fresh {
    let vector: Vector = row.get(3);
    Fresh { id: row.get(0), place: Some((row.get(1), row.get(2))), vector: Some(vector.into()) }
}
