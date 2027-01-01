//! Settings, shared by the command line and the environment.

use std::path::{Path, PathBuf};

use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};

/// Where drawers, facts and messages are kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Storage {
    /// PostgreSQL when its address is given. Otherwise Chroma if the palace folder already holds a
    /// Chroma palace, and PostgreSQL on this machine if it does not.
    Auto,
    Postgres,
    /// The files of Python MemPalace, which can go on using them.
    Chroma,
}

/// How palaces map to PostgreSQL tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Layout {
    /// One table per palace and collection, named the way Python MemPalace names it.
    PerPalace,
    /// One table for every palace, scoped by palace and collection columns.
    Shared,
    /// One PostgreSQL schema per palace.
    Schema,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum IndexKind {
    Hnsw,
    Ivfflat,
}

/// What the vector index stores. The table always keeps full-precision vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Precision {
    /// 32-bit floats, up to 2,000 dimensions.
    Full,
    /// 16-bit floats, up to 4,000 dimensions.
    Half,
    /// One bit per dimension, re-ranked with the full vectors.
    Binary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Lexical {
    /// Full text search, or trigram matching when the query has Chinese or Japanese text.
    Auto,
    /// `tsvector` full text search.
    Fts,
    /// Substring matching, indexed by `pg_trgm`.
    Trgm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Fusion {
    /// Weighted sum of vector similarity and normalised BM25.
    Weighted,
    /// Reciprocal rank fusion.
    Rrf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EmbedderKind {
    /// all-MiniLM-L6-v2 run locally, the model Python MemPalace uses by default.
    Minilm,
    /// EmbeddingGemma 300M run locally. Knows more than 100 languages, and is about ten times
    /// slower than MiniLM on a CPU.
    #[value(alias = "embeddinggemma")]
    Gemma,
    /// Any OpenAI-compatible `/embeddings` endpoint, such as Ollama.
    Http,
    /// Hashed bag of words. Needs no model, and finds shared words, not shared meaning.
    Hash,
}

/// What runs a local model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Device {
    /// An NVIDIA GPU if ONNX Runtime can use one, and the CPU otherwise.
    Auto,
    Cpu,
    /// Fail if the GPU cannot be used.
    Cuda,
}

#[derive(Clone, Debug, Args)]
pub struct Settings {
    /// Where the palace is kept.
    #[arg(long, global = true, env = "RUSTYPALACE_STORAGE", value_enum, default_value = "auto")]
    pub storage: Storage,
    /// PostgreSQL connection string (default: postgresql://localhost:5432/mempalace).
    #[arg(long, global = true, env = "MEMPALACE_PGVECTOR_DSN", hide_env_values = true)]
    pub dsn: Option<String>,
    /// Palace path. It identifies the palace; its hash is part of the table name.
    #[arg(long, global = true, env = "MEMPALACE_PALACE_PATH")]
    pub palace: Option<String>,
    /// Tenant name, added to the table name.
    #[arg(long, global = true, env = "MEMPALACE_PGVECTOR_NAMESPACE")]
    pub namespace: Option<String>,
    /// Name that several machines use for one palace, in place of the palace path.
    #[arg(long, global = true, env = "MEMPALACE_PGVECTOR_SHARED_NAMESPACE")]
    pub shared_namespace: Option<String>,
    #[arg(
        long,
        global = true,
        env = "MEMPALACE_COLLECTION_NAME",
        default_value = "mempalace_drawers"
    )]
    pub collection: String,
    #[arg(
        long,
        global = true,
        env = "RUSTYPALACE_LAYOUT",
        value_enum,
        default_value = "per-palace"
    )]
    pub layout: Layout,
    /// Enforce palace separation with row-level security (shared layout only).
    #[arg(long, global = true, env = "RUSTYPALACE_RLS")]
    pub rls: bool,
    /// Largest number of pooled connections.
    #[arg(long, global = true, env = "RUSTYPALACE_POOL_MAX", default_value_t = 10)]
    pub pool_max: usize,
    /// PEM file with an extra certificate authority for TLS connections.
    #[arg(long, global = true, env = "RUSTYPALACE_PG_CA_FILE")]
    pub pg_ca_file: Option<PathBuf>,

    /// HNSW candidate list size. pgvector's default is 40. A palace in Chroma uses four times as
    /// many, because they cost little there. In PostgreSQL, a search in one wing of more than 250,000
    /// drawers always uses 1000.
    #[arg(long, global = true, env = "RUSTYPALACE_EF_SEARCH", default_value_t = 100)]
    pub ef_search: u32,
    /// IVFFlat lists to visit. Unset uses the square root of the list count.
    #[arg(long, global = true, env = "RUSTYPALACE_PROBES")]
    pub probes: Option<u32>,
    /// Skip vector indexes and compare every row.
    #[arg(long, global = true, env = "RUSTYPALACE_EXACT")]
    pub exact: bool,
    #[arg(long, global = true, env = "RUSTYPALACE_LEXICAL", value_enum, default_value = "auto")]
    pub lexical: Lexical,
    #[arg(
        long,
        global = true,
        env = "MEMPALACE_HYBRID_FUSION",
        value_enum,
        default_value = "weighted"
    )]
    pub fusion: Fusion,

    /// The model that turns text into vectors. `init` records it with a new palace, and later
    /// commands use the recorded one. A palace without a record uses minilm.
    #[arg(long, global = true, env = "RUSTYPALACE_EMBEDDER", value_enum)]
    pub embedder: Option<EmbedderKind>,
    /// Base URL for the `http` embedder, such as http://localhost:11434/v1.
    #[arg(long, global = true, env = "RUSTYPALACE_EMBED_URL")]
    pub embed_url: Option<String>,
    #[arg(long, global = true, env = "RUSTYPALACE_EMBED_MODEL")]
    pub embed_model: Option<String>,
    #[arg(long, global = true, env = "RUSTYPALACE_EMBED_KEY", hide_env_values = true)]
    pub embed_key: Option<String>,
    /// Directory that holds the local model files.
    #[arg(long, global = true, env = "RUSTYPALACE_MODEL_DIR")]
    pub model_dir: Option<PathBuf>,
    /// What runs the local models. A GPU needs `rustypalace engine install cuda`.
    #[arg(long, global = true, env = "RUSTYPALACE_DEVICE", value_enum, default_value = "auto")]
    pub device: Device,
    /// Your own ONNX Runtime library, or the folder it is in.
    #[arg(long, global = true, env = "RUSTYPALACE_ONNXRUNTIME")]
    pub onnxruntime: Option<PathBuf>,
    /// File with the key of an encrypted palace. RUSTYPALACE_PALACE_KEY can hold the key itself.
    #[arg(long, global = true, env = "RUSTYPALACE_PALACE_KEY_FILE")]
    pub palace_key_file: Option<PathBuf>,

    /// Drawer size in characters.
    #[arg(long, global = true, env = "MEMPALACE_CHUNK_SIZE", default_value_t = 800,
          value_parser = clap::value_parser!(u32).range(100..=20_000))]
    pub chunk_size: u32,
    /// Characters repeated between neighbouring drawers. At most half the drawer size is used.
    #[arg(long, global = true, env = "MEMPALACE_CHUNK_OVERLAP", default_value_t = 100)]
    pub chunk_overlap: u32,
    /// Shortest text to file as its own drawer. Unset: 50 for files, 30 for chats.
    #[arg(long, global = true, env = "MEMPALACE_MIN_CHUNK_SIZE")]
    pub min_chunk_size: Option<u32>,
    /// Skip a file that makes more drawers than this. 0 turns the limit off.
    #[arg(long, global = true, env = "MEMPALACE_MAX_CHUNKS_PER_FILE", default_value_t = 50_000)]
    pub max_chunks_per_file: usize,
    /// Cut source code by its length, as Python MemPalace does, and not by function and class.
    #[arg(long, global = true, env = "RUSTYPALACE_PLAIN_CODE")]
    pub plain_code: bool,
    /// Languages whose names are recognised, such as `en,de`.
    #[arg(
        long,
        global = true,
        env = "MEMPALACE_ENTITY_LANGUAGES",
        value_delimiter = ',',
        default_value = "en"
    )]
    pub languages: Vec<String>,
    /// Correct typing mistakes in what the user wrote when mining chats.
    #[arg(long, global = true, env = "MEMPALACE_CONVO_SPELLCHECK")]
    pub spellcheck: bool,
    /// Leave out the scanned pages of PDFs, instead of reading them with text recognition.
    #[arg(long, global = true, env = "RUSTYPALACE_NO_OCR")]
    pub no_ocr: bool,
    /// Folder with the files of confirmed names, shared with Python MemPalace.
    #[arg(long, global = true, env = "RUSTYPALACE_STATE_DIR")]
    pub state_dir: Option<PathBuf>,
    /// The machines to sync the logstream with (default: peers.json in the palace folder).
    #[arg(long, global = true, env = "RUSTYPALACE_PEERS")]
    pub peers: Option<PathBuf>,
    /// Seconds between syncs while the HTTP server runs. 0 turns them off.
    #[arg(long, global = true, env = "MEMPALACE_SYNC_INTERVAL", default_value_t = 15.0)]
    pub sync_interval: f64,
    /// Do not rebuild hallways after mining into a wing with more drawers than this. 0: no limit.
    #[arg(
        long,
        global = true,
        env = "MEMPALACE_HALLWAY_AUTO_MAX_WING_DRAWERS",
        default_value_t = 100_000
    )]
    pub hallway_max_drawers: i64,
    /// How many topics two wings must share before mining links them.
    #[arg(long, global = true, env = "MEMPALACE_TOPIC_TUNNEL_MIN_COUNT", default_value_t = 1)]
    pub topic_tunnel_min_count: usize,
    /// Refuse to write to a palace in Chroma when less than this many megabytes would stay free on
    /// its disk. Backups keep to it too. 0 turns this off.
    #[arg(
        long,
        global = true,
        env = "MEMPALACE_MIN_FREE_DISK_MB",
        default_value_t = 1024.0,
        value_parser = megabytes
    )]
    pub min_free_disk_mb: f64,
    /// Folder for the backups of all palaces (default: `backups` beside the palace).
    #[arg(long, global = true, env = "RUSTYPALACE_BACKUP_DIR")]
    pub backup_dir: Option<PathBuf>,
    /// How many automatic backups of a palace to keep. 0 keeps them all.
    #[arg(long, global = true, env = "MEMPALACE_MAX_BACKUPS", default_value_t = 10)]
    pub max_backups: usize,
}

fn megabytes(text: &str) -> Result<f64, String> {
    let number = text.trim().parse::<f64>().ok().filter(|n| n.is_finite() && *n >= 0.0);
    number.ok_or_else(|| "give a number of megabytes".into())
}

impl Settings {
    pub fn dsn(&self) -> &str {
        let given = self.dsn.as_deref().filter(|dsn| !dsn.trim().is_empty());
        given.unwrap_or("postgresql://localhost:5432/mempalace")
    }

    /// Whether the palace is one of Python MemPalace's, in Chroma.
    pub fn uses_chroma(&self) -> bool {
        match self.storage {
            Storage::Postgres => false,
            Storage::Chroma => true,
            Storage::Auto => {
                let folder = PathBuf::from(self.palace_path());
                self.dsn.as_deref().is_none_or(|dsn| dsn.trim().is_empty())
                    && crate::local::holds_chroma(&folder)
                    // A palace that was imported stays in PostgreSQL.
                    && crate::local::read_settings(&folder)
                        .is_ok_and(|notes| notes.get("storage").is_none_or(|s| s != "postgres"))
            }
        }
    }

    pub fn palace_path(&self) -> String {
        if let Some(p) = self.palace.as_deref().filter(|p| !p.trim().is_empty()) {
            let p = match (p.strip_prefix("~/"), dirs::home_dir()) {
                (Some(rest), Some(home)) => home.join(rest),
                _ => PathBuf::from(p),
            };
            let absolute = std::path::absolute(&p).unwrap_or(p);
            return absolute.to_string_lossy().trim_end_matches('/').to_owned();
        }
        let home = dirs::home_dir().unwrap_or_default();
        home.join(".mempalace").join("palace").to_string_lossy().into_owned()
    }

    /// The least that must stay free on the disk of a palace in files.
    pub fn min_free_bytes(&self) -> u64 {
        (self.min_free_disk_mb * f64::from(1 << 20)) as u64
    }

    pub fn peers_file(&self) -> PathBuf {
        self.peers.clone().unwrap_or_else(|| Path::new(&self.palace_path()).join("peers.json"))
    }

    pub fn host_name(&self) -> String {
        let name = std::fs::read_to_string("/proc/sys/kernel/hostname").ok();
        let name = name.or_else(|| std::env::var("HOSTNAME").ok()).unwrap_or_default();
        name.trim().to_owned()
    }

    /// The model that makes the vectors, in the words of the settings.
    pub fn embedder_name(&self) -> String {
        match self.embedder.unwrap_or(EmbedderKind::Minilm) {
            EmbedderKind::Http => self.embed_model.clone().unwrap_or_else(|| "http".into()),
            EmbedderKind::Minilm => "minilm".into(),
            EmbedderKind::Gemma => "embeddinggemma".into(),
            EmbedderKind::Hash => "hash".into(),
        }
    }

    pub fn state_dir(&self) -> PathBuf {
        let home = || dirs::home_dir().unwrap_or_default().join(".mempalace");
        self.state_dir.clone().unwrap_or_else(home)
    }

    pub fn model_dir(&self, kind: EmbedderKind) -> PathBuf {
        let name = match kind {
            EmbedderKind::Gemma => "embeddinggemma-300m",
            _ => "all-MiniLM-L6-v2",
        };
        self.model_dir
            .clone()
            .unwrap_or_else(|| dirs::cache_dir().unwrap_or_default().join("rustypalace").join(name))
    }
}
