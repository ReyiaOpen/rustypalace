//! Counts of drawers by wing and room, which triggers keep up to date.
//!
//! Counting by a field of `metadata` reads every drawer, which takes long in a palace of millions.
//! So each statement that changes drawers also notes by how much it changed the counts. Triggers do
//! that, and not this program, because Python MemPalace can write to the same table.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use anyhow::Result;
use deadpool_postgres::Object;
use tokio_postgres::{IsolationLevel, Transaction};

use crate::config::Layout;
use crate::local::{Tally, blocking};
use crate::pg::quote_literal;
use crate::store::{LOCK_CLASS, NOT_BOOKKEEPING, Store, lock_id};

/// `drawer_counts` holds changes, not totals: writers only add rows, so they never wait for each other.
/// `counted_palaces` keeps the table's identity, because a table that was made anew has not been counted.
const TABLES: &str = "
CREATE TABLE IF NOT EXISTS rustypalace.counted_palaces (
    palace text NOT NULL, collection text NOT NULL, relation oid NOT NULL,
    ready boolean NOT NULL DEFAULT false, PRIMARY KEY (palace, collection));
CREATE TABLE IF NOT EXISTS rustypalace.drawer_counts (
    palace text NOT NULL, collection text NOT NULL, wing text NOT NULL, room text NOT NULL,
    n bigint NOT NULL, entries bigint NOT NULL);
CREATE INDEX IF NOT EXISTS drawer_counts_palace ON rustypalace.drawer_counts (palace, collection);
";

const WING: &str = "COALESCE(NULLIF(metadata->>'wing', ''), 'unknown')";
const ROOM: &str = "COALESCE(NULLIF(metadata->>'room', ''), 'unknown')";

/// Rows that start an entry. Long entries have several rows, and lists show the first.
pub const IS_ENTRY: &str =
    "(metadata->'parent_drawer_id' IS NULL OR metadata @> '{\"chunk_index\": 0}')";

pub const EVENTS: [(&str, &str); 4] = [
    ("insert", "REFERENCING NEW TABLE AS added"),
    ("update", "REFERENCING OLD TABLE AS removed NEW TABLE AS added"),
    ("delete", "REFERENCING OLD TABLE AS removed"),
    ("truncate", ""),
];

/// The function behind the triggers. In a table of one palace, the triggers name it. The shared
/// table has columns that do.
fn function(shared: bool) -> String {
    let (name, owner) = match shared {
        true => ("count_shared", "palace, collection"),
        false => ("count_own", "TG_ARGV[0], TG_ARGV[1]"),
    };
    let rows = |table: &str, sign: &str| {
        format!(
            "SELECT {owner}, {WING}, {ROOM}, {sign}count(*), {sign}count(*) FILTER (WHERE {IS_ENTRY})
             FROM {table} WHERE {NOT_BOOKKEEPING}
             GROUP BY 1, 2, 3, 4"
        )
    };
    let (added, removed) = (rows("added", ""), rows("removed", "-"));
    let gone = match shared {
        true => "TRUE",
        false => "palace = TG_ARGV[0] AND collection = TG_ARGV[1]",
    };
    // It runs as its owner, because programs that write drawers may have no rights here.
    format!(
        "CREATE OR REPLACE FUNCTION rustypalace.{name}() RETURNS trigger
             LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
         DECLARE before text := COALESCE(current_setting('rustypalace.palace', true), '');
         BEGIN
             IF TG_NARGS = 2 THEN
                 PERFORM set_config('rustypalace.palace', TG_ARGV[0], true);
             END IF;
             IF TG_OP = 'INSERT' THEN
                 INSERT INTO rustypalace.drawer_counts {added};
             ELSIF TG_OP = 'DELETE' THEN
                 INSERT INTO rustypalace.drawer_counts {removed};
             ELSIF TG_OP = 'UPDATE' THEN
                 INSERT INTO rustypalace.drawer_counts
                     SELECT p, c, w, r, sum(n), sum(e)
                     FROM ({added} UNION ALL {removed}) AS t(p, c, w, r, n, e)
                     GROUP BY p, c, w, r HAVING sum(n) <> 0 OR sum(e) <> 0;
             ELSE
                 DELETE FROM rustypalace.drawer_counts WHERE {gone};
             END IF;
             IF TG_NARGS = 2 THEN
                 PERFORM set_config('rustypalace.palace', before, true);
             END IF;
             RETURN NULL;
         END $$;
         REVOKE ALL ON FUNCTION rustypalace.{name}() FROM PUBLIC;"
    )
}

pub fn setup() -> String {
    format!("{TABLES}{}{}", function(false), function(true))
}

impl Store {
    fn triggers(&self) -> String {
        let shared = self.settings.layout == Layout::Shared;
        let call = match shared {
            true => "rustypalace.count_shared()".to_owned(),
            false => format!(
                "rustypalace.count_own({}, {})",
                quote_literal(&self.palace_key),
                quote_literal(&self.settings.collection)
            ),
        };
        let one = |(event, tables): &(&str, &str)| {
            format!(
                "CREATE TRIGGER rustypalace_count_{event} AFTER {event} ON {table} {tables}
                     FOR EACH STATEMENT EXECUTE FUNCTION {call};",
                table = self.table
            )
        };
        EVENTS.iter().map(one).collect()
    }

    /// Removes triggers that were turned off, or of which some are gone. This has to wait for
    /// readers too, so it is only done when there are any.
    async fn drop_triggers(&self, tx: &Transaction<'_>) -> Result<()> {
        let sql = "SELECT quote_ident(tgname) FROM pg_trigger
                   WHERE tgrelid = to_regclass($1) AND tgname LIKE 'rustypalace\\_count\\_%'";
        for row in tx.query(sql, &[&self.table]).await? {
            let name: String = row.get(0);
            tx.batch_execute(&format!("DROP TRIGGER {name} ON {}", self.table)).await?;
        }
        Ok(())
    }

    async fn mark(&self, tx: &Transaction<'_>, ready: bool) -> Result<()> {
        let mine: [&(dyn tokio_postgres::types::ToSql + Sync); 2] =
            [&self.palace_key, &self.settings.collection];
        let sql = "DELETE FROM rustypalace.drawer_counts WHERE palace = $1 AND collection = $2";
        tx.execute(sql, &mine).await?;
        let sql =
            "INSERT INTO rustypalace.counted_palaces VALUES ($1, $2, to_regclass($3)::oid, $4)
                   ON CONFLICT (palace, collection) DO UPDATE
                   SET relation = EXCLUDED.relation, ready = EXCLUDED.ready";
        tx.execute(sql, &[mine[0], mine[1], &self.table, &ready]).await?;
        Ok(())
    }

    /// Counts a table that `tx` has just made. A failure only means that it is counted later.
    pub(crate) async fn count_from_the_start(&self, tx: &mut Transaction<'_>) -> Result<()> {
        let part = tx.transaction().await?;
        let done = async {
            part.batch_execute(&self.triggers()).await?;
            self.mark(&part, true).await
        };
        match done.await {
            Ok(()) => part.commit().await?,
            Err(error) => {
                tracing::debug!("the drawers of this palace are not counted yet: {error:#}");
                part.rollback().await?;
            }
        }
        Ok(())
    }

    /// Whether the counts can be used, and whether the triggers are in place.
    async fn count_state(&self, conn: &tokio_postgres::Client) -> Result<(bool, bool)> {
        let sql = "SELECT COALESCE((SELECT ready AND relation = to_regclass($3)::oid
                       FROM rustypalace.counted_palaces WHERE palace = $1 AND collection = $2), false),
                   (SELECT count(*) = 4 FROM pg_trigger WHERE tgrelid = to_regclass($3)
                       AND tgname LIKE 'rustypalace\\_count\\_%' AND tgenabled IN ('O', 'A'))";
        let row = conn
            .query_one(sql, &[&self.palace_key, &self.settings.collection, &self.table])
            .await?;
        let triggers: bool = row.get(1);
        Ok((row.get::<_, bool>(0) && triggers, triggers))
    }

    /// Puts the triggers in place and counts the drawers there are. Writers wait only while the
    /// triggers are made, not while the drawers are counted.
    async fn start_counting(&self) -> Result<()> {
        // Closing the connection frees the lock, also when the caller gives up.
        let mut conn = Object::take(self.conn().await?);
        let lock = lock_id(&format!("count:{}:{}", self.palace_key, self.settings.collection));
        conn.execute("SELECT pg_advisory_lock($1, $2)", &[&LOCK_CLASS, &lock]).await?;
        let (ready, there) = self.count_state(&conn).await?;
        if ready {
            return Ok(()); // Another program was faster.
        }
        let tx = conn.transaction().await?;
        tx.batch_execute(&format!(
            "SET LOCAL lock_timeout = '3s'; LOCK TABLE {} IN SHARE ROW EXCLUSIVE MODE",
            self.table
        ))
        .await?;
        if !there {
            self.drop_triggers(&tx).await?;
            tx.batch_execute(&self.triggers()).await?;
        }
        self.mark(&tx, false).await?;
        tx.commit().await?;
        // Every change that this snapshot does not see is noted by a trigger, in a row that it
        // does not see either.
        let tx = conn
            .build_transaction()
            .isolation_level(IsolationLevel::RepeatableRead)
            .start()
            .await?;
        self.mark(&tx, true).await?;
        let sql = format!(
            "INSERT INTO rustypalace.drawer_counts SELECT $1, $2, {WING}, {ROOM}, count(*),
                 count(*) FILTER (WHERE {IS_ENTRY})
             FROM {} WHERE {} AND {NOT_BOOKKEEPING} GROUP BY 3, 4",
            self.table, self.scope
        );
        tx.execute(&sql, &[&self.palace_key, &self.settings.collection]).await?;
        tx.commit().await?;
        Ok(())
    }

    /// Whether the counts can be used, after an attempt to start them.
    async fn is_counted(&self) -> Result<bool> {
        if self.pool.is_none() || !self.holds_drawers || !self.exists().await? {
            return Ok(false);
        }
        let conn = self.conn().await?;
        let ready = self.count_state(&conn).await?.0;
        drop(conn);
        if ready {
            return Ok(true);
        }
        let again = Duration::from_secs(300);
        if self.uncounted.lock().unwrap().is_some_and(|at| at.elapsed() < again) {
            return Ok(false);
        }
        match self.start_counting().await {
            Ok(()) => Ok(true),
            Err(error) => {
                // Such as a role that may only read. The drawers themselves can be counted.
                tracing::debug!("cannot keep counts of the drawers: {error:#}");
                *self.uncounted.lock().unwrap() = Some(Instant::now());
                Ok(false)
            }
        }
    }

    /// The counts of a palace in Chroma.
    fn chroma_counts(&self) -> Option<Tally> {
        let chroma = self.chroma.as_ref().filter(|_| self.holds_drawers)?;
        // Such as a palace that may only be read. The drawers themselves can be counted.
        let told = |e: &anyhow::Error| tracing::debug!("cannot keep counts of the drawers: {e:#}");
        blocking(|| chroma.tally()).inspect_err(told).ok().flatten()
    }

    /// Counts by wing and room, or `None` where they are not kept.
    pub(crate) async fn counted(&self) -> Result<Option<BTreeMap<String, BTreeMap<String, i64>>>> {
        if let Some(tally) = self.chroma_counts() {
            let mut out: BTreeMap<String, BTreeMap<String, i64>> = BTreeMap::new();
            for ((wing, room), (n, _)) in tally {
                out.entry(wing).or_default().insert(room, n);
            }
            return Ok(Some(out));
        }
        if !self.is_counted().await? {
            return Ok(None);
        }
        let sql = "SELECT wing, room, sum(n)::bigint, count(*) FROM rustypalace.drawer_counts
                   WHERE palace = $1 AND collection = $2 GROUP BY 1, 2";
        let mine: [&(dyn tokio_postgres::types::ToSql + Sync); 2] =
            [&self.palace_key, &self.settings.collection];
        let conn = self.conn().await?;
        let rows = conn.query(sql, &mine).await?;
        let mut out: BTreeMap<String, BTreeMap<String, i64>> = BTreeMap::new();
        for row in rows.iter().filter(|r| r.get::<_, i64>(2) > 0) {
            out.entry(row.get(0)).or_default().insert(row.get(1), row.get(2));
        }
        let noted: i64 = rows.iter().map(|r| r.get::<_, i64>(3)).sum();
        if noted > 2 * rows.len() as i64 + 1000 {
            // Rows that another program is adding up at this moment are gone when their turn comes.
            let sql = "WITH old AS (
                           DELETE FROM rustypalace.drawer_counts WHERE palace = $1 AND collection = $2
                           RETURNING wing, room, n, entries)
                       INSERT INTO rustypalace.drawer_counts
                       SELECT $1, $2, wing, room, sum(n), sum(entries) FROM old
                       GROUP BY 3, 4 HAVING sum(n) <> 0 OR sum(entries) <> 0";
            if let Err(error) = conn.execute(sql, &mine).await {
                tracing::debug!("cannot add up the counts of drawers: {error:#}");
            }
        }
        Ok(Some(out))
    }

    /// How many entries some wings and a room have, or `None` where that is not kept.
    pub async fn count_entries(
        &self,
        wings: Option<&[String]>,
        room: Option<&str>,
    ) -> Result<Option<i64>> {
        Ok(self.sums(wings, room).await?.map(|(_, entries)| entries))
    }

    /// How many drawers and entries some wings and a room have, or `None` where that is not kept.
    pub(crate) async fn sums(
        &self,
        wings: Option<&[String]>,
        room: Option<&str>,
    ) -> Result<Option<(i64, i64)>> {
        if let Some(tally) = self.chroma_counts() {
            let wanted = |(w, r): &(String, String)| {
                wings.is_none_or(|all| all.contains(w)) && room.is_none_or(|one| one == r)
            };
            let found = tally.iter().filter(|(place, _)| wanted(place));
            return Ok(Some(found.fold((0, 0), |sum, (_, n)| (sum.0 + n.0, sum.1 + n.1))));
        }
        if !self.is_counted().await? {
            return Ok(None);
        }
        let sql = "SELECT COALESCE(sum(n), 0)::bigint, COALESCE(sum(entries), 0)::bigint
                   FROM rustypalace.drawer_counts
                   WHERE palace = $1 AND collection = $2
                       AND ($3::text[] IS NULL OR wing = ANY($3)) AND ($4::text IS NULL OR room = $4)";
        let conn = self.conn().await?;
        let mine: [&(dyn tokio_postgres::types::ToSql + Sync); 4] =
            [&self.palace_key, &self.settings.collection, &wings, &room];
        let row = conn.query_one(sql, &mine).await?;
        Ok(Some((row.get(0), row.get(1))))
    }

    pub(crate) async fn counted_wings(&self) -> Result<Option<Vec<String>>> {
        if !self.is_counted().await? {
            return Ok(None);
        }
        let sql = "SELECT wing FROM rustypalace.drawer_counts WHERE palace = $1 AND collection = $2
                   GROUP BY 1 HAVING sum(n) > 0 ORDER BY 1";
        let conn = self.conn().await?;
        let rows = conn.query(sql, &[&self.palace_key, &self.settings.collection]).await?;
        Ok(Some(rows.iter().map(|r| r.get(0)).collect()))
    }
}
