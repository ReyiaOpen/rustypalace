//! Temporal knowledge graph: facts with a start and an end.

use std::collections::HashMap;

use anyhow::{Result, bail};
use chrono::{DateTime, Utc};
use deadpool_postgres::Transaction;
use serde_json::{Value, json};
use tokio_postgres::Row;
use tokio_postgres::types::ToSql;

use crate::local::{Facts, blocking};
use crate::store::Store;
use crate::text::{
    entity_id, now_iso, now_z, predicate_key, sanitize_temporal, temporal_end, temporal_start,
    triple_id,
};

/// SQL that turns date-only values into the instant they start or end at.
const START: &str = "(CASE WHEN length(t.valid_from) = 10 THEN t.valid_from || 'T00:00:00Z' \
                     ELSE t.valid_from END) COLLATE \"C\"";
const END: &str = "(CASE WHEN length(t.valid_to) = 10 THEN t.valid_to || 'T23:59:59Z' \
                   ELSE t.valid_to END) COLLATE \"C\"";

#[derive(Default, Clone)]
pub struct Provenance {
    pub closet: Option<String>,
    pub file: Option<String>,
    pub drawer: Option<String>,
}

/// A current fact, with the names of its subject and object.
pub struct Fact {
    pub id: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
}

/// A name in the graph of another palace.
pub struct Entity {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub properties: Value,
    pub created: Option<DateTime<Utc>>,
}

/// A fact in the graph of another palace. Its ends are ids there.
pub struct Triple {
    pub id: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub from: Option<String>,
    pub to: Option<String>,
    pub confidence: f64,
    pub source: Provenance,
    pub recorded: Option<DateTime<Utc>>,
}

pub struct Graph<'a> {
    store: &'a Store,
}

pub fn check_order(from: Option<&str>, to: Option<&str>) -> Result<()> {
    if let (Some(from), Some(to)) = (from, to)
        && temporal_end(to) < temporal_start(from)
    {
        bail!("the end {to} is before the start {from}");
    }
    Ok(())
}

impl<'a> Graph<'a> {
    pub fn new(store: &'a Store) -> Self {
        Self { store }
    }

    fn palace(&self) -> &str {
        &self.store.palace_key
    }

    /// Reads the facts of a palace in files. `None` for a palace in PostgreSQL. One that has no
    /// facts yet gives `T`'s empty value.
    fn local<T: Default>(&self, work: impl FnOnce(&Facts) -> Result<T>) -> Option<Result<T>> {
        let chroma = self.store.chroma.as_ref()?;
        Some(blocking(|| match chroma.local.facts(false)? {
            Some(facts) => work(&facts),
            None => Ok(T::default()),
        }))
    }

    /// Changes the facts of a palace in files.
    fn change_local<T>(&self, work: impl FnOnce(&mut Facts) -> Result<T>) -> Option<Result<T>> {
        let chroma = self.store.chroma.as_ref()?;
        Some(blocking(|| work(&mut chroma.local.writable_facts()?)))
    }

    /// The id of a name. In an encrypted palace it does not tell the name.
    fn id(&self, name: &str) -> String {
        self.store.private(&entity_id(name))
    }

    /// Graph writes for one palace run one at a time, so check-then-write steps cannot race.
    async fn lock(&self, tx: &Transaction<'_>) -> Result<()> {
        let sql =
            "SELECT pg_advisory_xact_lock(hashtextextended('rustypalace-kg:' || $1::text, 0))";
        tx.execute(sql, &[&self.palace()]).await?;
        Ok(())
    }

    async fn entity(&self, tx: &Transaction<'_>, name: &str) -> Result<String> {
        let (id, name) = (self.id(name), self.store.hide(name)?);
        let sql = "INSERT INTO rustypalace.entities (palace, id, name) VALUES ($1, $2, $3)
                   ON CONFLICT DO NOTHING";
        tx.execute(sql, &[&self.palace(), &id, &name]).await?;
        Ok(id)
    }

    #[allow(clippy::too_many_arguments)]
    async fn insert(
        &self,
        tx: &Transaction<'_>,
        subject: &str,
        predicate: &str,
        object: &str,
        from: Option<&str>,
        to: Option<&str>,
        source: &Provenance,
    ) -> Result<String> {
        let id = triple_id(subject, predicate, object, from, &now_iso());
        tx.execute(
            "INSERT INTO rustypalace.triples (palace, id, subject, predicate, object, valid_from,
                 valid_to, source_closet, source_file, source_drawer_id)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
            &[
                &self.palace(),
                &id,
                &subject,
                &predicate,
                &object,
                &from,
                &to,
                &source.closet,
                &source.file,
                &source.drawer,
            ],
        )
        .await?;
        Ok(id)
    }

    /// Adds a fact. Adding one that is already open fills in its missing details instead.
    pub async fn add(
        &self,
        subject: &str,
        predicate: &str,
        object: &str,
        from: Option<&str>,
        to: Option<&str>,
        source: &Provenance,
    ) -> Result<String> {
        check_order(from, to)?;
        let predicate = predicate_key(predicate);
        if let Some(id) =
            self.change_local(|f| f.add(subject, &predicate, object, from, to, source))
        {
            return id;
        }
        let mut conn = self.store.conn().await?;
        let tx = conn.transaction().await?;
        self.lock(&tx).await?;
        let (sub, obj) = (self.entity(&tx, subject).await?, self.entity(&tx, object).await?);
        let existing = if to.is_none() {
            tx.query_opt(
                "UPDATE rustypalace.triples SET valid_from = COALESCE(valid_from, $5),
                     source_closet = COALESCE(source_closet, $6),
                     source_file = COALESCE(source_file, $7),
                     source_drawer_id = COALESCE(source_drawer_id, $8)
                 WHERE palace = $1 AND subject = $2 AND predicate = $3 AND object = $4
                     AND valid_to IS NULL RETURNING id",
                &[
                    &self.palace(),
                    &sub,
                    &predicate,
                    &obj,
                    &from,
                    &source.closet,
                    &source.file,
                    &source.drawer,
                ],
            )
            .await?
        } else {
            tx.query_opt(
                "SELECT id FROM rustypalace.triples
                 WHERE palace = $1 AND subject = $2 AND predicate = $3 AND object = $4
                     AND valid_from IS NOT DISTINCT FROM $5 AND valid_to = $6
                     AND source_closet IS NOT DISTINCT FROM $7
                     AND source_file IS NOT DISTINCT FROM $8
                     AND source_drawer_id IS NOT DISTINCT FROM $9 LIMIT 1",
                &[
                    &self.palace(),
                    &sub,
                    &predicate,
                    &obj,
                    &from,
                    &to,
                    &source.closet,
                    &source.file,
                    &source.drawer,
                ],
            )
            .await?
        };
        let id = match existing {
            Some(row) => row.get(0),
            None => self.insert(&tx, &sub, &predicate, &obj, from, to, source).await?,
        };
        tx.commit().await?;
        Ok(id)
    }

    async fn close(
        &self,
        tx: &Transaction<'_>,
        subject: &str,
        predicate: &str,
        object: &str,
        ended: &str,
    ) -> Result<u64> {
        let rows = tx
            .query(
                "UPDATE rustypalace.triples SET valid_to = $5
                 WHERE palace = $1 AND subject = $2 AND predicate = $3 AND object = $4
                     AND valid_to IS NULL RETURNING valid_from",
                &[&self.palace(), &subject, &predicate, &object, &ended],
            )
            .await?;
        for row in &rows {
            check_order(row.get(0), Some(ended))?; // An error rolls the update back.
        }
        Ok(rows.len() as u64)
    }

    /// Adds the facts of another palace, with their ids and times. Those that are here already
    /// stay as they are. Returns how many were new.
    pub async fn restore(&self, entities: &[Entity], triples: &[Triple]) -> Result<u64> {
        let mut conn = self.store.conn().await?;
        let tx = conn.transaction().await?;
        self.lock(&tx).await?;
        let named = tx
            .prepare(
                "INSERT INTO rustypalace.entities AS e (palace, id, name, type, properties, created_at)
                 VALUES ($1, $2, $3, $4, $5, COALESCE($6, now()))
                 ON CONFLICT (palace, id) DO UPDATE SET type = EXCLUDED.type
                     WHERE e.type = 'unknown' AND EXCLUDED.type <> 'unknown'",
            )
            .await?;
        // Older versions of MemPalace made ids in another way, so each one is looked up.
        let mut ids: HashMap<&str, String> = HashMap::new();
        for e in entities {
            let (id, name) = (self.id(&e.name), self.store.hide(&e.name)?);
            let properties = self.store.hide_value(&e.properties)?;
            let args: [&(dyn ToSql + Sync); 6] =
                [&self.palace(), &id, &name, &e.kind, &properties, &e.created];
            tx.execute(&named, &args).await?;
            ids.insert(&e.id, id);
        }
        let fact = tx
            .prepare(
                "INSERT INTO rustypalace.triples (palace, id, subject, predicate, object, valid_from,
                     valid_to, confidence, source_closet, source_file, source_drawer_id, extracted_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, COALESCE($12, now()))
                 ON CONFLICT DO NOTHING",
            )
            .await?;
        let mut added = 0;
        for t in triples {
            for end in [&t.subject, &t.object] {
                if !ids.contains_key(end.as_str()) {
                    let id = self.entity(&tx, &end.replace('_', " ")).await?;
                    ids.insert(end, id);
                }
            }
            // Old versions took any text as a time. One that cannot be read is kept as it is.
            let time = |t: &Option<String>| {
                sanitize_temporal(t.as_deref(), "time").unwrap_or_else(|_| t.clone())
            };
            added += tx
                .execute(
                    &fact,
                    &[
                        &self.palace(),
                        &self.store.private(&t.id),
                        &ids[t.subject.as_str()],
                        &predicate_key(&t.predicate),
                        &ids[t.object.as_str()],
                        &time(&t.from),
                        &time(&t.to),
                        &t.confidence,
                        &t.source.closet,
                        &t.source.file,
                        &t.source.drawer,
                        &t.recorded,
                    ],
                )
                .await?;
        }
        tx.commit().await?;
        Ok(added)
    }

    /// Ends an open fact. Returns how many facts matched.
    pub async fn invalidate(&self, s: &str, p: &str, o: &str, ended: &str) -> Result<u64> {
        if let Some(n) = self.change_local(|f| f.invalidate(s, &predicate_key(p), o, ended)) {
            return n;
        }
        let mut conn = self.store.conn().await?;
        let tx = conn.transaction().await?;
        self.lock(&tx).await?;
        let n = self.close(&tx, &self.id(s), &predicate_key(p), &self.id(o), ended).await?;
        tx.commit().await?;
        Ok(n)
    }

    /// Ends one fact and starts its replacement at the same instant, in one transaction.
    pub async fn supersede(
        &self,
        subject: &str,
        predicate: &str,
        old: &str,
        new: &str,
        at: Option<&str>,
    ) -> Result<String> {
        if entity_id(old) == entity_id(new) {
            bail!("the old and new values are the same");
        }
        let at = at.map(temporal_start).unwrap_or_else(now_z);
        let predicate = predicate_key(predicate);
        if let Some(id) = self.change_local(|f| f.supersede(subject, &predicate, old, new, &at)) {
            return id;
        }
        let mut conn = self.store.conn().await?;
        let tx = conn.transaction().await?;
        self.lock(&tx).await?;
        let (sub, new) = (self.entity(&tx, subject).await?, self.entity(&tx, new).await?);
        self.close(&tx, &sub, &predicate, &self.id(old), &at).await?;
        let open = tx
            .query_opt(
                "SELECT id FROM rustypalace.triples WHERE palace = $1 AND subject = $2
                     AND predicate = $3 AND object = $4 AND valid_to IS NULL",
                &[&self.palace(), &sub, &predicate, &new],
            )
            .await?;
        let id = match open {
            Some(row) => row.get(0),
            None => {
                let source = Provenance::default();
                self.insert(&tx, &sub, &predicate, &new, Some(&at), None, &source).await?
            }
        };
        tx.commit().await?;
        Ok(id)
    }

    fn fact(&self, row: &Row) -> Result<Value> {
        let to: Option<String> = row.get("valid_to");
        Ok(json!({
            "subject": self.store.reveal(row.get("subject_name"))?,
            "predicate": row.get::<_, String>("predicate"),
            "object": self.store.reveal(row.get("object_name"))?,
            "valid_from": row.get::<_, Option<String>>("valid_from"),
            "current": to.is_none(),
            "valid_to": to,
            "confidence": row.get::<_, f64>("confidence"),
            "source_closet": row.get::<_, Option<String>>("source_closet"),
            "source_file": row.get::<_, Option<String>>("source_file"),
        }))
    }

    const FACTS: &'static str = "SELECT t.*, s.name AS subject_name, o.name AS object_name
        FROM rustypalace.triples t
        JOIN rustypalace.entities s ON s.palace = t.palace AND s.id = t.subject
        JOIN rustypalace.entities o ON o.palace = t.palace AND o.id = t.object
        WHERE t.palace = $1";

    async fn facts_of(&self, id: &str, as_of: Option<&str>, direction: &str) -> Result<Vec<Value>> {
        if let Some(facts) = self.local(|f| f.facts_of(id, as_of, direction)) {
            return facts;
        }
        let as_of = as_of.map(temporal_start);
        let conn = self.store.conn().await?;
        let mut out = Vec::new();
        for (name, column) in [("outgoing", "subject"), ("incoming", "object")] {
            if direction != "both" && direction != name {
                continue;
            }
            let sql = format!(
                "{} AND t.{column} = $2 AND ($3::text IS NULL OR
                     ((t.valid_from IS NULL OR {START} <= $3) AND (t.valid_to IS NULL OR {END} > $3)))
                 ORDER BY t.valid_from NULLS FIRST, t.id",
                Self::FACTS
            );
            for row in conn.query(&sql, &[&self.palace(), &id, &as_of]).await? {
                let mut fact = self.fact(&row)?;
                fact["direction"] = name.into();
                out.push(fact);
            }
        }
        Ok(out)
    }

    /// Entities whose name contains `name` as whole words.
    async fn candidates(&self, name: &str) -> Result<Vec<(String, String)>> {
        let id = entity_id(name);
        if id.chars().count() < 3 {
            return Ok(vec![]);
        }
        if let Some(found) = self.local(|f| f.candidates(name)) {
            return found;
        }
        if self.store.seal.is_some() {
            // Only this program can read the names.
            let sql = "SELECT id, name FROM rustypalace.entities WHERE palace = $1";
            let mut found = Vec::new();
            for row in self.store.conn().await?.query(sql, &[&self.palace()]).await? {
                let name = self.store.reveal(row.get(1))?;
                let words = entity_id(&name);
                if words != id && format!("_{words}_").contains(&format!("_{id}_")) {
                    found.push((words.chars().count(), row.get(0), name));
                }
            }
            found.sort();
            return Ok(found.into_iter().take(5).map(|(_, id, name)| (id, name)).collect());
        }
        let sql = "SELECT id, name FROM rustypalace.entities WHERE palace = $1 AND id <> $2
                   AND strpos('_' || id || '_', '_' || $2 || '_') > 0 ORDER BY length(id), id LIMIT 5";
        let rows = self.store.conn().await?.query(sql, &[&self.palace(), &id]).await?;
        Ok(rows.iter().map(|r| (r.get(0), r.get(1))).collect())
    }

    async fn is_known(&self, id: &str) -> Result<bool> {
        if let Some(known) = self.local(|f| f.is_known(id)) {
            return known;
        }
        let sql = "SELECT 1 FROM rustypalace.entities WHERE palace = $1 AND id = $2";
        let conn = self.store.conn().await?;
        Ok(conn.query_opt(sql, &[&self.palace(), &id]).await?.is_some())
    }

    pub async fn query(&self, name: &str, as_of: Option<&str>, direction: &str) -> Result<Value> {
        let id = match self.local(|f| f.id(name)) {
            Some(id) => id?,
            None => self.id(name),
        };
        let mut facts = self.facts_of(&id, as_of, direction).await?;
        let mut out = json!({"entity": name, "as_of": as_of});
        if facts.is_empty() {
            let candidates = self.candidates(name).await?;
            let known = self.is_known(&id).await?;
            // One clear match stands in for a name the graph does not have.
            if let ([(only, full)], false) = (candidates.as_slice(), known) {
                facts = self.facts_of(only, as_of, direction).await?;
                out["entity"] = full.as_str().into();
                out["resolved_from"] = name.into();
            }
            if facts.is_empty() && !candidates.is_empty() {
                let list = candidates.iter().map(|(id, name)| json!({"id": id, "name": name}));
                out["candidates"] = list.collect();
            }
        }
        let (mut active, mut past, mut future) = (vec![], vec![], vec![]);
        let now = now_z();
        for f in &facts {
            let started = f["valid_from"].as_str().is_none_or(|v| temporal_start(v) <= now);
            let open = f["valid_to"].as_str().is_none_or(|v| temporal_end(v) > now);
            match (as_of.is_some() || (started && open), started) {
                (true, _) => active.push(f.clone()),
                (false, true) => past.push(f.clone()),
                (false, false) => future.push(f.clone()),
            }
        }
        out["active_facts"] = active.into();
        out["historical_facts"] = past.into();
        out["future_facts"] = future.into();
        out["count"] = facts.len().into();
        out["facts"] = facts.into();
        Ok(out)
    }

    pub async fn timeline(&self, name: Option<&str>, limit: i64, offset: i64) -> Result<Value> {
        let (facts, total) = match self.local(|f| f.timeline(name, limit, offset)) {
            Some(found) => found?,
            None => self.stored_timeline(name, limit, offset).await?,
        };
        Ok(json!({
            "entity": name.unwrap_or("all"), "count": facts.len(), "timeline": facts,
            "total": total, "offset": offset, "limit": limit,
        }))
    }

    async fn stored_timeline(
        &self,
        name: Option<&str>,
        limit: i64,
        offset: i64,
    ) -> Result<(Vec<Value>, i64)> {
        let id = name.map(|n| self.id(n));
        let filter = "($2::text IS NULL OR t.subject = $2 OR t.object = $2)";
        let conn = self.store.conn().await?;
        let sql = format!(
            "{} AND {filter} ORDER BY {START} NULLS LAST, t.extracted_at, t.id LIMIT $3 OFFSET $4",
            Self::FACTS
        );
        let rows = conn.query(&sql, &[&self.palace(), &id, &limit, &offset]).await?;
        let sql =
            format!("SELECT count(*) FROM rustypalace.triples t WHERE t.palace = $1 AND {filter}");
        let total: i64 = conn.query_one(&sql, &[&self.palace(), &id]).await?.get(0);
        Ok((rows.iter().map(|r| self.fact(r)).collect::<Result<_>>()?, total))
    }

    /// Current facts whose predicate is not one of `vocabulary`.
    pub async fn outside(&self, vocabulary: &[String]) -> Result<Vec<Fact>> {
        if let Some(facts) = self.local(|f| f.outside(vocabulary)) {
            return facts;
        }
        let sql = format!(
            "{} AND t.valid_to IS NULL AND NOT t.predicate = ANY($2)
             ORDER BY t.valid_from NULLS FIRST, t.predicate, t.id",
            Self::FACTS
        );
        let rows = self.store.conn().await?.query(&sql, &[&self.palace(), &vocabulary]).await?;
        let fact = |r: &Row| {
            Ok(Fact {
                id: r.get("id"),
                subject: self.store.reveal(r.get("subject_name"))?,
                predicate: r.get("predicate"),
                object: self.store.reveal(r.get("object_name"))?,
            })
        };
        rows.iter().map(fact).collect()
    }

    /// Ends the current fact `id` at the instant `at`, and starts the same fact in other words.
    /// What is known about its source stays. Returns None if the fact is no longer current.
    pub async fn rewrite(
        &self,
        id: &str,
        predicate: &str,
        object: &str,
        at: &str,
    ) -> Result<Option<String>> {
        let predicate = predicate_key(predicate);
        if let Some(id) = self.change_local(|f| f.rewrite(id, &predicate, object, at)) {
            return id;
        }
        let mut conn = self.store.conn().await?;
        let tx = conn.transaction().await?;
        self.lock(&tx).await?;
        let sql = "UPDATE rustypalace.triples SET valid_to = $3
                   WHERE palace = $1 AND id = $2 AND valid_to IS NULL
                   RETURNING subject, valid_from";
        let Some(old) = tx.query_opt(sql, &[&self.palace(), &id, &at]).await? else {
            return Ok(None);
        };
        check_order(old.get(1), Some(at))?; // An error rolls the update back.
        let (subject, object): (String, String) = (old.get(0), self.entity(&tx, object).await?);
        let new = triple_id(&subject, &predicate, &object, Some(at), &now_iso());
        // Another current fact may already say this.
        let sql = "INSERT INTO rustypalace.triples (palace, id, subject, predicate, object,
                       valid_from, confidence, source_closet, source_file, source_drawer_id)
                   SELECT palace, $3, subject, $4, $5, $6, confidence, source_closet, source_file,
                       source_drawer_id FROM rustypalace.triples WHERE palace = $1 AND id = $2
                   ON CONFLICT (palace, subject, predicate, object) WHERE valid_to IS NULL
                       DO UPDATE SET valid_to = NULL RETURNING id";
        let args: [&(dyn tokio_postgres::types::ToSql + Sync); 6] =
            [&self.palace(), &id, &new, &predicate, &object, &at];
        let id = tx.query_one(sql, &args).await?.get(0);
        tx.commit().await?;
        Ok(Some(id))
    }

    /// How many current facts use each predicate.
    pub async fn predicates(&self) -> Result<Vec<(String, i64)>> {
        if let Some(found) = self.local(Facts::predicates) {
            return found;
        }
        let sql = "SELECT predicate, count(*) FROM rustypalace.triples
                   WHERE palace = $1 AND valid_to IS NULL GROUP BY 1 ORDER BY 1";
        let rows = self.store.conn().await?.query(sql, &[&self.palace()]).await?;
        Ok(rows.iter().map(|r| (r.get(0), r.get(1))).collect())
    }

    pub async fn stats(&self) -> Result<Value> {
        let (entities, triples, current, kinds) = match self.local(Facts::stats) {
            Some(found) => found?,
            None => {
                let sql = "SELECT (SELECT count(*) FROM rustypalace.entities WHERE palace = $1),
                               count(*), count(*) FILTER (WHERE valid_to IS NULL),
                               COALESCE(array_agg(DISTINCT predicate ORDER BY predicate), '{}')
                           FROM rustypalace.triples WHERE palace = $1";
                let row = self.store.conn().await?.query_one(sql, &[&self.palace()]).await?;
                (row.get(0), row.get(1), row.get(2), row.get(3))
            }
        };
        Ok(json!({
            "entities": entities, "triples": triples, "current_facts": current,
            "expired_facts": triples - current, "relationship_types": kinds,
        }))
    }
}
