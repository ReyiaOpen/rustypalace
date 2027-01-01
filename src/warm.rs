//! Loads the palace into the memory of PostgreSQL's server, so that the first searches after a
//! restart need not wait for the disk.

use std::time::Instant;

use anyhow::{Context, Result};

use crate::palace::Palace;
use crate::store::Store;

/// What was loaded.
#[derive(Debug, Default)]
pub struct Warmed {
    pub bytes: i64,
    /// What did not fit beside it.
    pub left_out: i64,
}

impl Palace {
    /// Loads as much as PostgreSQL is told that memory can hold. Vectors are left out when this
    /// program holds them itself.
    pub async fn warm(&self, vectors: bool) -> Result<Warmed> {
        let mut done = Warmed::default();
        for store in [&self.store, &self.closets] {
            store.warm(vectors, &mut done).await?;
        }
        Ok(done)
    }

    /// Does it for a server that starts, and logs how it went.
    pub async fn warm_up(&self, vectors: bool) {
        let start = Instant::now();
        let gb = |bytes: i64| bytes as f64 / f64::from(1 << 30);
        match self.warm(vectors).await {
            Ok(Warmed { bytes: 0, left_out: 0 }) => {}
            Ok(Warmed { bytes, left_out }) => {
                let seconds = start.elapsed().as_secs_f64();
                tracing::info!("loaded {:.1} GB of the palace in {seconds:.0} s", gb(bytes));
                if left_out > 0 {
                    tracing::info!(
                        "{:.1} GB were left out, because PostgreSQL's effective_cache_size has no \
                         room for them. Raise it if the server has the memory",
                        gb(left_out)
                    );
                }
            }
            Err(error) => tracing::warn!("the first searches may be slow: {error:#}"),
        }
    }
}

impl Store {
    /// Loads the parts of the table in the order in which searches miss them most: indexes, then
    /// texts and metadata, then what PostgreSQL keeps apart, which is mostly vectors.
    async fn warm(&self, vectors: bool, done: &mut Warmed) -> Result<()> {
        if self.pool.is_none() || !self.exists().await? {
            return Ok(());
        }
        let conn = self.conn().await?;
        let there = "SELECT to_regproc('pg_prewarm') IS NOT NULL";
        if !conn.query_one(there, &[]).await?.get::<_, bool>(0) {
            conn.batch_execute("CREATE EXTENSION IF NOT EXISTS pg_prewarm")
                .await
                .context("the palace is only loaded into memory with the extension pg_prewarm")?;
        }
        let sql = "WITH palace AS (SELECT oid, reltoastrelid FROM pg_class
                       WHERE oid = to_regclass($1)),
                   parts AS (
                       SELECT i.indexrelid AS part, 1 AS turn FROM pg_index i, palace p
                       WHERE i.indrelid IN (p.oid, p.reltoastrelid) AND i.indisvalid
                       UNION ALL SELECT oid, 2 FROM palace
                       UNION ALL SELECT reltoastrelid, 3 FROM palace
                       WHERE reltoastrelid <> 0 AND $2)
                   SELECT part, pg_relation_size(part),
                       pg_size_bytes(current_setting('effective_cache_size'))
                   FROM parts ORDER BY turn, 2";
        for row in conn.query(sql, &[&self.table, &vectors]).await? {
            let (part, size, room): (u32, i64, i64) = (row.get(0), row.get(1), row.get(2));
            if done.bytes + size > room {
                done.left_out += size;
                continue;
            }
            conn.execute("SELECT pg_prewarm($1::oid::regclass, 'read')", &[&part]).await?;
            done.bytes += size;
        }
        Ok(())
    }
}
