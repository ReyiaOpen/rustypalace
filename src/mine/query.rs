//! Mines the rows of a database query, so that a palace can sit on data that lives in PostgreSQL.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use futures_util::TryStreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::decrypt::{self, Field};
use super::project::{self, Names};
use super::{Busy, Mode, Report};
use crate::palace::Palace;
use crate::pg;
use crate::store::{Change, NewDrawer};
use crate::text::{canonical_wing, chunk_drawer_id, now_iso, sanitize_name, wing_slug};

/// Rows that are compared, embedded and stored together.
const BATCH: usize = 64;
const DEFAULT_SOURCE: &str = "RUSTYPALACE_SOURCE_DSN";

/// A query and what its columns mean. It is saved in the palace by its name, without passwords or
/// keys: it only says where those are.
#[derive(Clone, Debug, Default, Serialize, Deserialize, clap::Args)]
#[serde(default)]
pub struct Definition {
    /// The query, such as "SELECT id, title, body FROM notes". It runs in a read-only transaction.
    #[arg(long, value_name = "SQL")]
    pub query: Option<String>,
    /// Variable that holds the connection string of the database to read. Without it, that is
    /// RUSTYPALACE_SOURCE_DSN, or else the palace's own database.
    #[arg(long, value_name = "VARIABLE")]
    pub dsn_env: Option<String>,
    /// Columns that identify a row (default: id).
    #[arg(long, value_delimiter = ',', value_name = "COLUMNS")]
    pub id: Vec<String>,
    /// Columns to remember as text (default: all others).
    #[arg(long, value_delimiter = ',', value_name = "COLUMNS")]
    pub text: Vec<String>,
    /// Columns to keep beside the text, as metadata.
    #[arg(long, value_delimiter = ',', value_name = "COLUMNS")]
    pub meta: Vec<String>,
    /// Column to decrypt: COLUMN=METHOD, with the method pgp, fernet, aes-gcm or aes-cbc. The key
    /// is read from RUSTYPALACE_FIELD_KEY, or from COLUMN=METHOD:env:NAME or
    /// COLUMN=METHOD:file:PATH. Repeat for more columns.
    #[arg(long, value_name = "COLUMN=METHOD")]
    pub decrypt: Vec<String>,
    /// Wing to file in (default: the name).
    #[arg(long)]
    pub wing: Option<String>,
    /// Room to file in (default: rows).
    #[arg(long)]
    pub room: Option<String>,
    /// Column that names each row's room.
    #[arg(long, value_name = "COLUMN")]
    pub room_column: Option<String>,
}

#[derive(Clone, Default)]
pub struct Options {
    pub agent: String,
    /// Stop after this many new or changed rows. 0 files them all.
    pub limit: usize,
    pub dry_run: bool,
    /// Delete drawers whose rows the query no longer returns.
    pub prune: bool,
}

impl Definition {
    /// Lets what was given now replace what was saved before.
    fn over(self, old: Self) -> Self {
        let list = |new: Vec<String>, old| if new.is_empty() { old } else { new };
        Self {
            query: self.query.or(old.query),
            dsn_env: self.dsn_env.or(old.dsn_env),
            id: list(self.id, old.id),
            text: list(self.text, old.text),
            meta: list(self.meta, old.meta),
            decrypt: list(self.decrypt, old.decrypt),
            wing: self.wing.or(old.wing),
            room: self.room.or(old.room),
            room_column: self.room_column.or(old.room_column),
        }
    }

    /// Checks everything that can be checked without the database, and completes the defaults.
    fn check(&mut self) -> Result<()> {
        if self.id.is_empty() {
            self.id.push("id".into());
        }
        for spec in &self.decrypt {
            let (column, ..) = decrypt::split(spec)?;
            // Ids become part of the name of the source, which stays readable.
            ensure!(
                !self.id.iter().any(|c| c == column) && self.room_column.as_deref() != Some(column),
                "{column} is encrypted, so it cannot identify a row or name its room"
            );
        }
        Ok(())
    }

    fn dsn(&self, palace: &Palace) -> Result<String> {
        let read = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
        match &self.dsn_env {
            Some(name) => read(name).with_context(|| format!("the variable {name} is not set")),
            None => Ok(read(DEFAULT_SOURCE).unwrap_or_else(|| palace.store.settings.dsn().into())),
        }
    }
}

/// One row, ready to be compared with what is stored.
struct Row {
    source: String,
    room: String,
    text: String,
    fields: Map<String, Value>,
}

/// What every row needs. Shared with the threads that decrypt.
struct Reader {
    definition: Definition,
    decrypt: Vec<Field>,
    name: String,
    room: String,
}

fn filled(row: &Map<String, Value>, column: &str) -> Option<String> {
    row.get(column).and_then(Value::as_str).filter(|v| !v.trim().is_empty()).map(str::to_owned)
}

impl Reader {
    /// Errors name the row and the column, and never what is in them.
    fn read(&self, mut row: Map<String, Value>) -> Result<Row> {
        let d = &self.definition;
        let mut id = Vec::new();
        for column in &d.id {
            let part = filled(&row, column);
            id.push(part.with_context(|| format!("a row has nothing in its id column {column}"))?);
        }
        // The parts are told apart by `/`, so one inside a part is written in another way.
        // Otherwise the rows ("a/b", "c") and ("a", "b/c") would be one.
        if id.len() > 1 {
            id = id.iter().map(|part| part.replace('%', "%25").replace('/', "%2F")).collect();
        }
        let id = id.join("/");
        for field in &self.decrypt {
            if let Some(value) = filled(&row, &field.column) {
                let plain = field.open(&value).with_context(|| {
                    format!("row {id}: cannot decrypt {} (wrong key or method?)", field.column)
                })?;
                row.insert(field.column.clone(), plain.into());
            }
        }
        let room = d.room_column.as_ref().and_then(|c| filled(&row, c));
        let room = room.and_then(|r| sanitize_name(&r, "room").ok());
        let text = match d.text.as_slice() {
            [only] => filled(&row, only).unwrap_or_default(),
            [] => {
                let used = |c: &String| {
                    d.id.contains(c) || d.meta.contains(c) || d.room_column.as_ref() == Some(c)
                };
                let columns: Vec<&String> = row.keys().filter(|c| !used(c)).collect();
                lines(&row, &columns)
            }
            some => lines(&row, &some.iter().collect::<Vec<_>>()),
        };
        let fields = d.meta.iter().filter_map(|c| Some((c.clone(), filled(&row, c)?.into())));
        Ok(Row {
            source: format!("query:{}/{id}", self.name),
            room: room.unwrap_or_else(|| self.room.clone()),
            text: text.trim().to_owned(),
            fields: fields.collect(),
        })
    }
}

fn lines(row: &Map<String, Value>, columns: &[&String]) -> String {
    let line = |c: &&String| Some(format!("{c}: {}", filled(row, c)?.trim()));
    columns.iter().filter_map(line).collect::<Vec<_>>().join("\n")
}

/// The counts of one run.
#[derive(Default)]
struct Tally {
    read: usize,
    filed: usize,
    unchanged: usize,
    empty: usize,
    failed: usize,
    repeated: usize,
    drawers: usize,
    problems: Vec<String>,
    seen: HashSet<String>,
    report: Report,
}

/// Runs a query and files its rows. Rows that did not change are left alone. Without a query,
/// the one saved under `name` runs again.
pub async fn mine(palace: &Palace, name: &str, given: Definition, o: Options) -> Result<Value> {
    let store = &palace.store;
    let plain = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    ensure!(
        !name.is_empty() && name.len() <= 64 && name.chars().all(plain),
        "a query's name may only use letters, digits, _ and - (64 at most)"
    );
    let key = format!("query:{name}");
    let saved = palace.setting(&key).await?;
    let mut definition = match &saved {
        Some(saved) => given.over(serde_json::from_value(saved.clone())?),
        None => given,
    };
    let Some(sql) = definition.query.clone() else {
        bail!("no query is saved as {name:?}; pass one with --query");
    };
    definition.check()?;
    ensure!(!o.prune || o.limit == 0, "--prune needs all rows, so leave --limit out");
    let wing = match &definition.wing {
        Some(wing) => canonical_wing(wing)?,
        None => wing_slug(name),
    };
    let room = sanitize_name(definition.room.as_deref().unwrap_or("rows"), "room")?;
    let fields = definition.decrypt.iter().map(|s| s.parse()).collect::<Result<Vec<Field>>>()?;
    let reader = Arc::new(Reader {
        definition: definition.clone(),
        decrypt: fields,
        name: name.to_owned(),
        room,
    });
    let _lock = match o.dry_run {
        true => None,
        false => Some(store.mining_lock().await?.ok_or(Busy)?),
    };

    let mut client = pg::connect(&definition.dsn(palace)?, &store.settings).await?;
    let tx = client.build_transaction().read_only(true).start().await?;
    // The same values must always look the same, or every row would seem to have changed.
    tx.batch_execute("SET LOCAL TimeZone = 'UTC'; SET LOCAL bytea_output = 'hex';").await?;
    // Every value as text, with the columns in order. The line breaks end a comment in the query.
    let sql = sql.trim().trim_end_matches(';');
    let sql = format!(
        "SELECT (SELECT json_object_agg(key, value) FROM json_each_text(row_to_json(q)))
         FROM (\n{sql}\n) AS q"
    );
    let none: [&(dyn tokio_postgres::types::ToSql + Sync); 0] = [];
    let rows = tx.query_raw(&sql, none).await.context("the query failed")?;
    futures_util::pin_mut!(rows);

    let names = super::names(&store.settings);
    let mut tally = Tally::default();
    let mut columns_known = false;
    let mut batch = Vec::new();
    loop {
        let row = rows.try_next().await.context("the query failed")?;
        let last = row.is_none();
        if let Some(row) = row {
            let row: Option<Value> = row.get(0);
            let Some(Value::Object(row)) = row else { bail!("the query returns no columns") };
            if !columns_known {
                known_columns(&definition, &row)?;
                columns_known = true;
            }
            tally.read += 1;
            batch.push(row);
        }
        if batch.len() >= BATCH || (last && !batch.is_empty()) {
            let room = if o.limit > 0 { o.limit - tally.filed } else { usize::MAX };
            file(palace, &reader, &wing, &names, std::mem::take(&mut batch), &o, room, &mut tally)
                .await?;
        }
        if last || (o.limit > 0 && tally.filed >= o.limit) {
            break;
        }
    }

    let mut out = json!({
        "success": tally.failed == 0, "query": name, "wing": wing, "dry_run": o.dry_run,
        "rows_read": tally.read, "rows_filed": tally.filed, "rows_unchanged": tally.unchanged,
        "rows_empty": tally.empty, "rows_failed": tally.failed, "drawers_filed": tally.drawers,
    });
    if tally.repeated > 0 {
        out["rows_with_repeated_id"] = tally.repeated.into();
    }
    if !tally.problems.is_empty() {
        out["problems"] = json!(tally.problems);
    }
    if o.prune && tally.failed > 0 {
        out["prune_skipped"] = "some rows could not be read, so nothing was deleted".into();
    } else if o.prune {
        // An empty answer is more likely a mistake than a table that lost every row.
        ensure!(tally.read > 0, "the query returned no rows, so nothing was deleted");
        let filed = store.group(&["source_file"], Some(json!({"query_name": name}))).await?;
        let gone = filed.into_iter().filter_map(|(mut key, _)| key.pop());
        let gone: Vec<String> = gone.filter(|s| !tally.seen.contains(s)).collect();
        out["rows_gone"] = gone.len().into();
        if !o.dry_run {
            let mut ids = Vec::new();
            for source in &gone {
                ids.extend(store.source_rows(source).await?.into_iter().map(|d| d.id));
            }
            out["drawers_deleted"] = store.delete(&ids).await?.into();
        }
    }
    if !o.dry_run {
        let definition = serde_json::to_value(&definition)?;
        if saved.as_ref() != Some(&definition) {
            palace.set_setting(&key, definition).await?;
        }
        if tally.filed > 0 {
            let links = super::connect(palace, Mode::Projects, &tally.report).await?;
            out.as_object_mut().expect("it is an object").extend(super::map(links));
        }
    }
    if !reader.decrypt.is_empty() && store.seal.is_none() {
        out["note"] =
            "This palace is not encrypted, so it holds the decrypted text in the open.".into();
    }
    Ok(out)
}

/// Refuses a misspelt column at once, before it is silently missing from every drawer.
fn known_columns(d: &Definition, row: &Map<String, Value>) -> Result<()> {
    let decrypted = d.decrypt.iter().filter_map(|s| Some(decrypt::split(s).ok()?.0));
    let named = d.id.iter().chain(&d.text).chain(&d.meta).chain(&d.room_column);
    for column in named.map(String::as_str).chain(decrypted) {
        ensure!(
            row.contains_key(column),
            "the query has no column {column}. It has: {}",
            row.keys().cloned().collect::<Vec<_>>().join(", ")
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn file(
    palace: &Palace,
    reader: &Arc<Reader>,
    wing: &str,
    names: &Names,
    batch: Vec<Map<String, Value>>,
    o: &Options,
    mut left: usize,
    tally: &mut Tally,
) -> Result<()> {
    let store = &palace.store;
    let shared = reader.clone();
    let read = move || batch.into_iter().map(|row| shared.read(row)).collect::<Vec<_>>();
    let mut rows = Vec::new();
    for row in tokio::task::spawn_blocking(read).await? {
        match row {
            Ok(row) if !tally.seen.insert(row.source.clone()) => tally.repeated += 1,
            Ok(row) => rows.push(row),
            Err(e) => {
                tally.failed += 1;
                if tally.problems.len() < 20 {
                    tally.problems.push(format!("{e:#}"));
                }
            }
        }
    }
    let sources: Vec<String> = rows.iter().map(|r| r.source.clone()).collect();
    let mut stored: HashMap<String, Vec<String>> = HashMap::new();
    for (key, _) in store.source_states(&["source_file", "row_hash"], &sources).await? {
        if let [Some(source), hash] = key.as_slice() {
            stored.entry(source.clone()).or_default().push(hash.clone().unwrap_or_default());
        }
    }
    let settings = &store.settings;
    let (size, overlap) = (palace.chunk_size(), settings.chunk_overlap as usize);
    let filed = now_iso();
    let (mut new, mut change) = (Vec::new(), Change::default());
    for row in rows {
        let content = json!([wing, row.room, row.text, row.fields]).to_string();
        let hash = crate::text::sha256_hex(store.private(&content).as_bytes());
        let known = stored.get(&row.source);
        if known.is_some_and(|k| k.iter().all(|h| *h == hash)) {
            tally.unchanged += 1;
            continue;
        }
        if row.text.is_empty() && known.is_none() {
            tally.empty += 1;
            continue;
        }
        if left == 0 {
            break;
        }
        left -= 1;
        // Rows are often short, so no text is too short to keep.
        let mut pieces: Vec<String> =
            project::chunk(&row.text, size, overlap, 1).into_iter().map(|p| p.text).collect();
        if pieces.is_empty() && !row.text.is_empty() {
            pieces.push(row.text.clone());
        }
        let old = match known {
            Some(_) => store.source_rows(&row.source).await?,
            None => vec![],
        };
        let mut kept = HashSet::new();
        let total = pieces.len();
        for (i, text) in pieces.into_iter().enumerate() {
            let id = chunk_drawer_id(wing, &row.room, &row.source, i);
            // A drawer that was moved keeps its id, and stays where somebody put it.
            let (mut wing, mut room) = (wing.to_owned(), row.room.clone());
            if let Some(moved) = old.iter().find(|d| d.id == id) {
                (wing, room) = (moved.meta("wing").to_owned(), moved.meta("room").to_owned());
            }
            *tally.report.wings.entry(wing.clone()).or_default() += 1;
            let mut meta = super::map(json!({
                "wing": wing, "room": room, "hall": project::hall(&text),
                "source_file": row.source, "chunk_index": i, "chunk_total": total,
                "added_by": o.agent, "filed_at": filed, "ingest_mode": "query",
                "query_name": reader.name, "row_hash": hash,
            }));
            if !row.fields.is_empty() {
                meta.insert("fields".into(), row.fields.clone().into());
            }
            let entities = names.entities(&text);
            if !entities.is_empty() {
                meta.insert("entities".into(), entities.into());
            }
            kept.insert(id.clone());
            new.push(NewDrawer { id, document: text, metadata: meta });
        }
        change.delete.extend(old.into_iter().map(|d| d.id).filter(|id| !kept.contains(id)));
        tally.filed += 1;
        tally.drawers += total;
    }
    if !o.dry_run && (!new.is_empty() || !change.delete.is_empty()) {
        palace.file(new, change).await?;
    }
    Ok(())
}
