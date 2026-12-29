//! What is decided when a palace is created: its embedding model, and whether it is encrypted.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::config::{EmbedderKind, Settings};
use crate::embed::{GEMMA_NAME, HASH_NAME, MINILM_NAME};
use crate::import;
use crate::seal::Seal;
use crate::store::Store;

/// The embedding model recorded with a palace. Keys for servers are never recorded.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Model {
    pub kind: EmbedderKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

impl Model {
    /// The model that vectors under this recorded name come from. Python MemPalace has names of
    /// its own.
    fn named(name: &str) -> Self {
        let kind = match name {
            MINILM_NAME | "minilm" | "default" => EmbedderKind::Minilm,
            GEMMA_NAME | "embeddinggemma" => EmbedderKind::Gemma,
            HASH_NAME => EmbedderKind::Hash,
            _ => EmbedderKind::Http,
        };
        // Python does not record which model an endpoint served.
        let http = kind == EmbedderKind::Http && name != "openai-compat";
        Self { kind, name: http.then(|| name.to_owned()), url: None }
    }

    /// The model that the settings ask for, if they do.
    fn asked(settings: &Settings) -> Option<Self> {
        let kind = settings.embedder?;
        let http = kind == EmbedderKind::Http;
        Some(Self {
            kind,
            name: settings.embed_model.clone().filter(|_| http),
            url: settings.embed_url.clone().filter(|_| http),
        })
    }

    fn label(&self) -> &str {
        match self.kind {
            EmbedderKind::Minilm => "minilm",
            EmbedderKind::Gemma => "gemma",
            EmbedderKind::Hash => "hash",
            EmbedderKind::Http => self.name.as_deref().unwrap_or("a model on a server"),
        }
    }

    /// Whether the settings can be used with this palace. The address of a server may change.
    fn accepts(&self, asked: &Self) -> bool {
        self.kind == asked.kind
            && (asked.name.is_none() || self.name.is_none() || asked.name == self.name)
    }

    fn apply(&self, settings: &mut Settings) {
        settings.embedder = Some(self.kind);
        if settings.embed_model.is_none() {
            settings.embed_model.clone_from(&self.name);
        }
        if settings.embed_url.is_none() {
            settings.embed_url.clone_from(&self.url);
        }
    }
}

const FIND: &str = "SELECT key, value FROM rustypalace.settings
                    WHERE palace = $1 AND key IN ('embedder', 'encryption')";
const SAVE: &str = "INSERT INTO rustypalace.settings VALUES ($1, $2, $3)
                    ON CONFLICT (palace, key) DO UPDATE SET value = EXCLUDED.value";

async fn records(store: &Store) -> Result<(Option<Model>, Option<Value>)> {
    let (mut model, mut encryption) = (None, None);
    for row in store.conn().await?.query(FIND, &[&store.palace_key]).await? {
        let value: Value = row.get(1);
        match row.get(0) {
            "embedder" => {
                let read = serde_json::from_value(value);
                model = Some(read.context("this palace uses a model that this version lacks")?);
            }
            _ => encryption = Some(value),
        }
    }
    Ok((model, encryption))
}

/// The model of a palace without a record, from what either program noted while filing.
async fn found(store: &Store) -> Result<Option<Model>> {
    let sql = "SELECT model FROM rustypalace.embedders WHERE palace = $1 AND collection = $2";
    let args: [&(dyn tokio_postgres::types::ToSql + Sync); 2] =
        [&store.palace_key, &store.settings.collection];
    if let Some(row) = store.conn().await?.query_opt(sql, &args).await? {
        return Ok(Some(Model::named(row.get(0))));
    }
    let path = Path::new(&store.settings.palace_path()).join(PYTHON_NOTE);
    let note: Value = match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_default(),
        Err(_) => return Ok(None),
    };
    Ok(note[&store.settings.collection]["model_name"].as_str().map(Model::named))
}

pub const PYTHON_NOTE: &str = "mempalace_embedder.json";

/// Leaves the note by which Python MemPalace knows the model of a palace, so that it refuses to
/// mix vectors too. It only matters on machines where both programs run. The note of a palace that
/// MemPalace stores in another place is about those vectors, and stays as it is.
fn note_for_python(settings: &Settings, model: &Model) -> Result<()> {
    let (name, dimension) = match model.kind {
        EmbedderKind::Minilm => ("minilm", 384),
        EmbedderKind::Gemma => ("embeddinggemma", 384),
        _ => return Ok(()),
    };
    let folder = settings.palace_path();
    if import::holds_python_palace(Path::new(&folder)) {
        return Ok(());
    }
    let path = Path::new(&folder).join(PYTHON_NOTE);
    let mut note = match std::fs::read(&path) {
        Ok(bytes) => serde_json::from_slice::<Value>(&bytes)?,
        Err(_) => json!({}),
    };
    ensure!(note.is_object(), "{} is damaged", path.display());
    note[&settings.collection] = json!({"model_name": name, "dimension": dimension});
    std::fs::create_dir_all(&folder)?;
    let partial = path.with_extension(format!("{}.part", std::process::id()));
    std::fs::write(&partial, serde_json::to_vec_pretty(&note)?)?;
    std::fs::rename(partial, path)?;
    Ok(())
}

/// Whether nothing was ever stored in this palace.
async fn is_empty(store: &Store) -> Result<bool> {
    if store.dimension().await?.is_some() {
        return Ok(false);
    }
    let tables = ["revisions", "entities", "tunnels", "hallways", "events", "artifacts"];
    let checks = tables
        .map(|table| format!("NOT EXISTS (SELECT 1 FROM rustypalace.{table} WHERE palace = $1)"));
    let sql = format!("SELECT {}", checks.join(" AND "));
    Ok(store.conn().await?.query_one(&sql, &[&store.palace_key]).await?.get(0))
}

/// What to do about a palace that is being created.
pub struct Creation {
    pub encrypt: bool,
    /// Picks a model when none was named. Called only for a palace that is new.
    pub ask: Box<dyn Fn() -> Result<Option<EmbedderKind>> + Send + Sync>,
}

/// Completes `settings` with what is recorded about the palace, and checks that the two agree.
/// With `creation`, first records the choices for a new palace. Returns lines to tell the user.
pub async fn settle(
    store: &Store,
    settings: &mut Settings,
    creation: Option<Creation>,
) -> Result<(Option<Arc<Seal>>, Vec<String>)> {
    let (mut saved, mut encryption) = records(store).await?;
    let mut asked = Model::asked(settings);
    let (mut seal, mut say) = (None, Vec::new());
    if let Some(Creation { encrypt, ask }) = creation {
        let empty = is_empty(store).await?;
        if asked.is_none()
            && saved.is_none()
            && empty
            && let Some(kind) = ask()?
        {
            settings.embedder = Some(kind);
            asked = Model::asked(settings);
        }
        if let Some(model) = &asked {
            if model.kind == EmbedderKind::Http {
                ensure!(
                    model.name.is_some() && model.url.is_some(),
                    "the http embedder needs --embed-url and --embed-model"
                );
                // A password in the address would be readable in the database.
                let url = reqwest::Url::parse(model.url.as_deref().unwrap_or_default())?;
                ensure!(
                    url.username().is_empty() && url.password().is_none(),
                    "leave the password out of --embed-url, and pass it with --embed-key"
                );
            }
            let current = match (&saved, empty) {
                (_, true) => None,
                (Some(saved), false) => Some(saved.clone()),
                (None, false) => found(store).await?,
            };
            if let Some(current) = current.filter(|c| !c.accepts(model)) {
                refuse(&current, model)?;
            }
            let args = [&store.palace_key, "embedder"];
            let value = serde_json::to_value(model)?;
            store.conn().await?.execute(SAVE, &[&args[0], &args[1], &value]).await?;
            if let Err(e) = note_for_python(settings, model) {
                tracing::debug!("no note for Python MemPalace: {e:#}");
            }
            saved = Some(model.clone());
        }
        if encrypt && encryption.is_none() {
            ensure!(empty, "only a new palace can be encrypted, and this one already holds data");
            let (_, record, made) = Seal::create(settings, &store.palace_key)?;
            // Of two processes that do this at once, the first one wins.
            let sql = "INSERT INTO rustypalace.settings VALUES ($1, 'encryption', $2)
                       ON CONFLICT DO NOTHING";
            store.conn().await?.execute(sql, &[&store.palace_key, &record]).await?;
            encryption = records(store).await?.1;
            if let Some(path) = made {
                say.push(format!(
                    "A new key is in {}. Keep a copy somewhere safe: without it, nobody can read \
                     this palace again.",
                    path.display()
                ));
            }
        }
    }
    let known = match saved {
        Some(model) => Some(model),
        None => found(store).await?,
    };
    if let (Some(known), Some(asked)) = (&known, &asked)
        && !known.accepts(asked)
    {
        refuse(known, asked)?;
    }
    match known {
        Some(known) => known.apply(settings),
        None => settings.embedder = Some(settings.embedder.unwrap_or(EmbedderKind::Minilm)),
    }
    if let Some(record) = encryption {
        seal = Some(Arc::new(Seal::open(settings, &store.palace_key, &record)?));
    }
    Ok((seal, say))
}

fn refuse(known: &Model, asked: &Model) -> Result<()> {
    bail!(
        "this palace uses the embedding model {}, not {}. Leave out --embedder (and \
         RUSTYPALACE_EMBEDDER), or create another palace for the other model",
        known.label(),
        asked.label()
    )
}
