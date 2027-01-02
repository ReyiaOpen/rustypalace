use std::io::{IsTerminal, Read};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use rmcp::ServiceExt;
use rustypalace::backup;
use rustypalace::config::{EmbedderKind, IndexKind, Precision, Settings, Storage};
use rustypalace::create::Creation;
use rustypalace::embed;
use rustypalace::engine::{self, Build};
use rustypalace::export;
use rustypalace::graph;
use rustypalace::hooks;
use rustypalace::http::{self, Files, HttpOptions};
use rustypalace::import;
use rustypalace::llm::{self, Llm};
use rustypalace::local;
use rustypalace::mcp::{self, Server};
use rustypalace::mesh;
use rustypalace::mine::{closets, feed, project, query, split};
use rustypalace::palace::{Access, Palace};
use rustypalace::setup;
use rustypalace::sign::Signer;
use rustypalace::store::{IndexOptions, Store};
use rustypalace::tidy::{audit, facts, rooms, summaries};
use rustypalace::upkeep;
use serde_json::{Value, json};

/// Long-term memory for AI agents, stored in PostgreSQL with pgvector, or in a palace of Python
/// MemPalace as it is.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(flatten)]
    settings: Settings,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Create the palace, and set a project up for mining if a folder is given.
    ///
    /// It is made in PostgreSQL, or in Chroma's files with `--storage chroma`.
    ///
    /// A new palace can choose its model with --embedder: `minilm`, which is small and fast, or
    /// `gemma`, which knows many languages. The palace remembers it, so no later command has to
    /// name it.
    Init {
        /// The project. Its people, projects and rooms are detected and saved in it.
        folder: Option<String>,
        /// Accept what is detected without asking.
        #[arg(long, short)]
        yes: bool,
        /// Mine the project afterwards without asking.
        #[arg(long)]
        auto_mine: bool,
        /// Encrypt what this new palace stores. Makes a key if there is none.
        #[arg(long)]
        encrypt: bool,
        #[command(flatten)]
        llm: llm::Options,
    },
    /// Move a palace of Python MemPalace into PostgreSQL, without mining anything again.
    ///
    /// Reads palaces in Chroma, SQLite, Qdrant and Milvus, and leaves them as they are. Facts,
    /// tunnels, messages and earlier texts come along. Stop MemPalace first. Run it again to
    /// finish an import that was stopped. With --storage chroma and another --palace, the new
    /// palace is in Chroma. That is how one from an older version of Chroma is brought up to date.
    Import {
        #[command(flatten)]
        options: import::Options,
        /// Encrypt the new palace. Makes a key if there is none.
        #[arg(long)]
        encrypt: bool,
    },
    /// Run the MCP server on standard input and output.
    Mcp {
        /// Offer only the tools that read.
        #[arg(long)]
        read_only: bool,
        /// Offer three tools that take short commands, in place of all. Their descriptions take
        /// up less of a model's context.
        #[arg(long)]
        light: bool,
    },
    /// Run the MCP server over HTTP: every tool at /mcp, and three that take commands at
    /// /mcp/light.
    Serve {
        #[arg(long, env = "RUSTYPALACE_BIND", default_value = "127.0.0.1:8765")]
        bind: SocketAddr,
        /// Key that allows every tool. Clients send it as a bearer token.
        #[arg(long, env = "RUSTYPALACE_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
        /// Key that allows only the tools that read.
        #[arg(long, env = "RUSTYPALACE_READ_KEY", hide_env_values = true)]
        read_key: Option<String>,
        /// Host name clients may use, besides localhost. Repeat for more.
        #[arg(long = "allowed-host", env = "RUSTYPALACE_ALLOWED_HOSTS", value_delimiter = ',')]
        allowed_hosts: Vec<String>,
        /// Let callers with the full key mine and sync files on this machine.
        #[arg(long)]
        allow_files: bool,
        /// PEM file with the server's certificate, and those between it and its authority. The
        /// server then speaks HTTPS. A renewed certificate is taken up within a minute.
        #[arg(long, env = "RUSTYPALACE_TLS_CERT", requires = "tls_key")]
        tls_cert: Option<PathBuf>,
        /// PEM file with the key of the certificate.
        #[arg(long, env = "RUSTYPALACE_TLS_KEY", requires = "tls_cert")]
        tls_key: Option<PathBuf>,
        /// Also listen here without TLS, such as 127.0.0.1:8765, for programs on this machine.
        #[arg(long, env = "RUSTYPALACE_PLAIN_BIND", requires = "tls_cert")]
        plain_bind: Option<SocketAddr>,
        /// Do not load the palace into the memory of PostgreSQL's server at the start.
        #[arg(long, env = "RUSTYPALACE_NO_WARM_UP")]
        no_warm_up: bool,
        /// Hold all vectors in memory at full precision and search them there. Gives memory back
        /// when other programs need it.
        #[arg(long, env = "RUSTYPALACE_IN_MEMORY")]
        in_memory: bool,
        /// How many GB of memory to leave to other programs. A tenth of all if not given.
        #[arg(long, env = "RUSTYPALACE_KEEP_FREE", value_name = "GB", requires = "in_memory")]
        keep_free: Option<f64>,
    },
    /// File a folder of code and documents, or chat transcripts.
    Mine {
        source: String,
        /// projects for code and notes, convos for chat transcripts, or extract for PDF, Word,
        /// PowerPoint, Excel, RTF and EPUB files, or media for images, audio and video.
        #[arg(long, default_value = "projects", value_parser = ["projects", "convos", "extract", "media"])]
        mode: String,
        /// Same as --mode convos.
        #[arg(long, conflicts_with = "mode")]
        convos: bool,
        /// For chats: one drawer per exchange, or general for decisions, problems and milestones.
        #[arg(long, value_parser = ["exchange", "general"])]
        extract: Option<String>,
        #[arg(long)]
        wing: Option<String>,
        /// For chats: leave transcripts that are already filed in the wing they are in.
        #[arg(long)]
        keep_wing: bool,
        /// Name recorded on each drawer.
        #[arg(long)]
        agent: Option<String>,
        /// Most changed files to file. 0 means all.
        #[arg(long, default_value_t = 0)]
        limit: i64,
        #[arg(long)]
        dry_run: bool,
        /// For chats: also read subagent transcripts.
        #[arg(long)]
        include_subagents: bool,
        /// Read files that .gitignore excludes.
        #[arg(long)]
        no_gitignore: bool,
        /// Path to read even if .gitignore excludes it. Repeat for more.
        #[arg(long, value_delimiter = ',')]
        include_ignored: Vec<String>,
        /// Skip a file that would make more drawers than this. 0 means no limit.
        #[arg(long)]
        max_chunks_per_file: Option<usize>,
        /// Encoding of text files that are not in UTF-8, UTF-16 or UTF-32, such as shift_jis or
        /// cp850. Found out for each file if not given.
        #[arg(long, value_name = "NAME")]
        encoding: Option<String>,
        /// First find out again whether the files are conversations with an AI.
        #[arg(long)]
        redetect_origin: bool,
        /// For media: the drawer that the files belong to.
        #[arg(long)]
        related_drawer_id: Option<String>,
    },
    /// File the rows of a database query, one or more drawers each.
    ///
    /// The query is saved under its name, so later runs only need the name. They file new and
    /// changed rows and skip the others.
    MineQuery {
        /// Name for the query, which becomes part of the source of its drawers.
        name: String,
        #[command(flatten)]
        definition: query::Definition,
        /// Name recorded on each drawer.
        #[arg(long, default_value = "mempalace")]
        agent: String,
        /// Most new or changed rows to file. 0 means all.
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Delete the drawers of rows that the query no longer returns.
        #[arg(long)]
        prune: bool,
        #[arg(long, conflicts_with = "every")]
        dry_run: bool,
        /// Keep running, and look for changes again after this many seconds.
        #[arg(long, value_name = "SECONDS", value_parser = clap::value_parser!(u64).range(1..))]
        every: Option<u64>,
    },
    /// Run a program that fetches documents, and file what it prints: one line of JSON each.
    ///
    /// RustyPalace cuts the documents, finds the names in them, files only what changed and
    /// remembers how far the program got. docs/miners.md describes the lines.
    MineFrom {
        /// Name for the miner. Its documents and its checkpoint are remembered under it.
        name: String,
        /// The program and its arguments, after `--`. Without one, the lines come from standard
        /// input.
        #[arg(last = true)]
        command: Vec<String>,
        /// Name recorded on each drawer.
        #[arg(long, default_value = "mempalace")]
        agent: String,
        /// Stop after this many documents. 0 means all.
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Count what would be embedded, relabelled and deleted, and change nothing.
        #[arg(long)]
        dry_run: bool,
        /// Start the program without the checkpoint of its last run.
        #[arg(long)]
        from_start: bool,
        /// Follow a complete listing even if it removes a large part of a wing.
        #[arg(long)]
        delete_many: bool,
    },
    /// File every message of Claude Code transcripts that mining missed, one drawer each.
    Sweep { source: String },
    /// File a folder of daily notes: Markdown files named by date, such as 2026-05-01.md, with a
    /// `## ` heading for each entry.
    Diary {
        folder: String,
        #[arg(long, default_value = "diary")]
        wing: String,
        /// Also file days that did not change.
        #[arg(long)]
        force: bool,
    },
    /// Let a language model write the closets, which are the index that search uses.
    Closets {
        #[arg(long)]
        wing: Option<String>,
        /// Most sources to do. 0 means all.
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Show how much would be sent to the model.
        #[arg(long)]
        dry_run: bool,
        /// Also rewrite closets that this model wrote before.
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        llm: llm::Options,
    },
    /// Cut transcript files that hold several sessions into one file per session.
    Split {
        source: PathBuf,
        /// Where to write the sessions (default: next to each file).
        #[arg(long)]
        output: Option<PathBuf>,
        /// Leave files with fewer sessions alone.
        #[arg(long, default_value_t = 2)]
        min_sessions: usize,
        #[arg(long)]
        dry_run: bool,
    },
    /// Search the palace.
    Search {
        query: Vec<String>,
        #[arg(long)]
        wing: Option<String>,
        #[arg(long)]
        room: Option<String>,
        #[arg(long, default_value_t = 5)]
        limit: i64,
        /// vector, union or lexical.
        #[arg(long, default_value = "union")]
        strategy: String,
        /// Also find images, audio and video by their meaning.
        #[arg(long)]
        include_media: bool,
        #[arg(long)]
        json: bool,
    },
    /// Show drawer counts by wing and room.
    Status,
    /// Report drawers whose project files are gone, and delete them with --apply.
    Sync {
        project_dir: Option<String>,
        #[arg(long)]
        wing: Option<String>,
        #[arg(long)]
        apply: bool,
    },
    /// Fetch new logstream events from the machines in peers.json, once.
    /// `serve` does this by itself.
    SyncPeers {
        /// Fetch from this address only, such as https://host.example:8765.
        #[arg(long)]
        peer: Option<String>,
        /// Key for --peer.
        #[arg(long, env = "RUSTYPALACE_PEER_TOKEN", hide_env_values = true, default_value = "")]
        token: String,
    },
    /// Print this palace's key for `keys` in the peers.json of other machines.
    ///
    /// From then on it signs its events, and machines that list the key take them from any peer,
    /// but accept nothing in its name that is not signed.
    SyncKey,
    /// Check and repair an encrypted palace.
    #[command(subcommand)]
    Encryption(EncryptionCommand),
    /// Run any MCP tool with JSON arguments.
    Call {
        tool: String,
        #[arg(default_value = "{}")]
        arguments: String,
    },
    /// Print the text to start a conversation with: who the agent is and what matters most.
    WakeUp {
        #[arg(long)]
        wing: Option<String>,
    },
    /// Score how easy it is to find things by walking through the palace, and say what helps.
    Audit {
        #[arg(long)]
        json: bool,
        /// Exit with code 2 if the overall score is lower.
        #[arg(long, value_name = "SCORE")]
        fail_under: Option<i64>,
    },
    /// Give a wing rooms that fit what is in it.
    #[command(subcommand)]
    Rooms(RoomsCommand),
    /// Split a wing that holds many projects, or tidy the names of wings.
    #[command(subcommand)]
    Wings(WingsCommand),
    /// Propose tunnels between wings, or remove useless ones.
    #[command(subcommand)]
    Tunnels(TunnelsCommand),
    /// List names that are often mentioned together in a wing.
    Hallways {
        #[arg(long)]
        wing: Option<String>,
        #[arg(long, default_value_t = 50)]
        limit: i64,
        /// First work them out again from the drawers.
        #[arg(long)]
        rebuild: bool,
    },
    /// Tidy the knowledge graph.
    #[command(subcommand)]
    Kg(KgCommand),
    /// Store a short summary beside each drawer. Drawers keep their text.
    Compress {
        #[arg(long)]
        wing: Option<String>,
        /// Show some summaries and store nothing.
        #[arg(long)]
        dry_run: bool,
        /// Codes for names, as {"entities": {"Alice": "ALC"}}. Taken from entities.json in this
        /// folder if there is one.
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Look for damage in the storage of the palace, and say what helps. Changes nothing.
    ///
    /// Exits with an error when something is wrong, so that a timer can call it.
    Check,
    /// Repair what `check` finds: indexes that are damaged, incomplete or were not finished, and
    /// text that was read with the wrong encoding.
    ///
    /// Without --yes, it only says what is wrong. No other drawers are changed.
    Repair {
        #[arg(long)]
        yes: bool,
        /// Do not make a backup first.
        #[arg(long)]
        no_backup: bool,
        /// Make the vector indexes of a palace in Chroma again, even if they look right.
        #[arg(long)]
        rebuild: bool,
    },
    /// Make a backup of the palace, and read it again to check it.
    ///
    /// It holds drawers, vectors, facts, tunnels and messages. Keys are not in it.
    #[command(args_conflicts_with_subcommands = true)]
    Backup {
        #[command(subcommand)]
        command: Option<BackupCommand>,
        /// Another folder to put the backup in. The palace's own backups are not cleaned up then.
        #[arg(long, value_name = "FOLDER")]
        to: Option<PathBuf>,
        /// For timers: old backups of this kind are deleted, up to --max-backups.
        #[arg(long)]
        scheduled: bool,
    },
    /// Bring the palace back as it was when a backup was made.
    Restore {
        /// The folder of the backup, as `backup list` shows it.
        backup: PathBuf,
        /// Replace a palace that holds something. It is backed up first.
        #[arg(long)]
        force: bool,
        /// Do not back up what is replaced.
        #[arg(long)]
        no_backup: bool,
    },
    /// Write all drawers as Markdown, with a folder for each wing and a file for each room.
    Export { folder: PathBuf },
    /// Save conversations automatically from AI clients.
    #[command(subcommand)]
    Hook(HookCommand),
    /// Install and test ONNX Runtime, which runs the local models faster, also on a GPU.
    #[command(subcommand)]
    Engine(EngineCommand),
    /// Inspect PostgreSQL and manage indexes.
    #[command(subcommand)]
    Pg(PgCommand),
}

#[derive(Subcommand)]
enum BackupCommand {
    /// Show the backups of this palace, the newest first.
    List {
        /// The folder to look in, if it is not the usual one.
        #[arg(long, value_name = "FOLDER")]
        from: Option<PathBuf>,
    },
    /// Read a backup and compare it with its list of files.
    Verify { backup: PathBuf },
}

#[derive(Subcommand)]
enum EngineCommand {
    /// Download ONNX Runtime, and for a GPU also NVIDIA's libraries. They are used from then on.
    Install {
        #[arg(value_enum, default_value = "cpu")]
        build: Build,
    },
    /// Run a local model on the CPU, and on the GPU if there is one, and compare speed and
    /// vectors. Tests EmbeddingGemma unless --embedder minilm is given. Needs no database.
    Check,
}

#[derive(Subcommand)]
enum EncryptionCommand {
    /// Find rows that were changed, deleted or put back outside RustyPalace.
    Check,
    /// Take the palace as it is now to be right, after you restored a backup or lost rows.
    Accept {
        /// First delete the rows that cannot be read.
        #[arg(long)]
        delete_unreadable: bool,
    },
    /// Rewrite a palace that uses the first form of encryption, which does not notice such changes.
    ///
    /// Make a backup and stop all other programs that use the palace first.
    Upgrade,
}

#[derive(Subcommand)]
enum RoomsCommand {
    /// Ask a language model for rooms, from a sample of the wing. Saves them for you to edit.
    Propose {
        #[arg(long)]
        wing: String,
        /// Drawers to show the model.
        #[arg(long, default_value_t = 60, value_parser = clap::value_parser!(i64).range(1..=1000))]
        sample: i64,
        /// Another number picks other drawers.
        #[arg(long, default_value_t = 0)]
        seed: i64,
        #[arg(long, default_value_t = 12, value_parser = clap::value_parser!(u8).range(1..=100))]
        max_rooms: u8,
        #[command(flatten)]
        llm: llm::Options,
    },
    /// Show how many drawers would move to the saved rooms, and move them with --yes.
    Apply {
        #[arg(long)]
        wing: String,
        /// Drawers that are less similar to every room than this stay, from 0 to 1.
        #[arg(long, default_value_t = 0.3)]
        threshold: f64,
        /// Rooms whose drawers may move, or `all`. Without it, the rooms that mining makes for
        /// any project: general, technical, architecture, planning and problems.
        #[arg(long, value_delimiter = ',')]
        from: Option<Vec<String>>,
        /// Show this many drawers for each room.
        #[arg(long, default_value_t = 0)]
        show: usize,
        #[arg(long)]
        yes: bool,
    },
}

#[derive(Subcommand)]
enum WingsCommand {
    /// Give each project whose chats are in a wing its own wing. Saves a plan for you to edit,
    /// and carries it out with --yes.
    Split {
        #[arg(long)]
        wing: String,
        #[arg(long)]
        yes: bool,
    },
    /// Rename wings such as `My-App` or `_app` to the form that mining uses now.
    Normalize {
        #[arg(long)]
        yes: bool,
    },
}

#[derive(Subcommand)]
enum TunnelsCommand {
    /// Find names that wings share. Saves a list for you to edit, and makes the tunnels with
    /// --yes.
    Propose {
        #[arg(long, default_value_t = 60)]
        max: usize,
        #[arg(long)]
        yes: bool,
    },
    /// Link wings whose drawers mention the same names, also in drawers that other programs sent.
    /// Reads only wings that changed since the last time. Mining does this for what it files.
    Refresh {
        /// Read all wings again, for example after adding names with `init`.
        #[arg(long)]
        all: bool,
    },
    /// Find tunnels to wings that are gone, repeated ones and ones on names that say nothing.
    /// Deletes them with --yes.
    Prune {
        #[arg(long)]
        yes: bool,
    },
}

#[derive(Subcommand)]
enum KgCommand {
    /// Let a language model reword facts so that they share a few predicates. Saves a plan for
    /// you to edit, and carries it out with --yes.
    Normalize {
        /// The predicates to use, separated by commas.
        #[arg(long, value_delimiter = ',')]
        vocabulary: Vec<String>,
        #[arg(long)]
        yes: bool,
        #[command(flatten)]
        llm: llm::Options,
    },
}

#[derive(Subcommand)]
enum HookCommand {
    /// Answer a hook. Clients call this, with what happened as JSON on standard input.
    Run {
        #[arg(long, value_enum)]
        hook: hooks::Event,
        #[arg(long, value_enum, default_value = "claude-code")]
        harness: hooks::Client,
        #[arg(long, hide = true)]
        job: Option<PathBuf>,
    },
    /// Add the hooks to a client's settings.
    Install {
        #[arg(long, value_enum)]
        harness: hooks::Client,
        /// Only for the project in this folder.
        #[arg(long)]
        project: Option<PathBuf>,
        /// Show the settings without writing them.
        #[arg(long)]
        dry_run: bool,
    },
    /// Take the hooks out of a client's settings.
    Uninstall {
        #[arg(long, value_enum)]
        harness: hooks::Client,
        #[arg(long)]
        project: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum PgCommand {
    /// Show the server version, extensions, table and indexes.
    Status,
    /// Build a vector index without blocking writes.
    Index {
        #[arg(long, value_enum, default_value = "hnsw")]
        kind: IndexKind,
        #[arg(long, value_enum, default_value = "full")]
        precision: Precision,
        /// HNSW: links per vector.
        #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(u32).range(2..=100))]
        m: u32,
        /// HNSW: candidates considered while building.
        #[arg(long, default_value_t = 200, value_parser = clap::value_parser!(u32).range(4..=1000))]
        ef_construction: u32,
        /// IVFFlat: number of lists. Chosen from the row count when unset.
        #[arg(long)]
        lists: Option<u32>,
    },
    /// Build an index for word search.
    LexicalIndex {
        /// Use pg_trgm, which also serves Chinese and Japanese, in place of full text search.
        #[arg(long)]
        trigram: bool,
    },
    /// Build the index that pages through a large wing. New palaces have it already.
    WingIndex,
    /// Build the vector indexes anew without blocking writes, and clean up deleted rows. For after
    /// a large share of the drawers was deleted or replaced.
    Reindex,
    /// Drop this palace's vector indexes. Searches then compare every row.
    DropIndexes,
    /// Let PostgreSQL count what is in the tables, so that it plans searches well.
    Analyze,
}

fn show(value: &Value) {
    println!("{}", serde_json::to_string_pretty(value).unwrap_or_default());
}

/// Shows a result, and fails with `error` when it was no success.
fn done(result: &Value, error: &'static str) -> Result<()> {
    show(result);
    if result["success"] != true {
        bail!(error);
    }
    Ok(())
}

fn warn(result: &Value) {
    for warning in result["warnings"].as_array().into_iter().flatten() {
        eprintln!("Warning: {}\n", warning.as_str().unwrap_or_default());
    }
}

async fn keep(
    settings: &Settings,
    command: Option<BackupCommand>,
    to: Option<PathBuf>,
    scheduled: bool,
) -> Result<()> {
    match command {
        Some(BackupCommand::List { from }) => show(&backup::list(settings, from.as_deref())?),
        Some(BackupCommand::Verify { backup }) => {
            return done(&backup::verify(&backup)?, "this backup is damaged");
        }
        None => {
            let store = Store::new(settings)?;
            store.init().await?;
            let kind = if scheduled { backup::Kind::Scheduled } else { backup::Kind::Manual };
            let made = backup::make(&store, kind, to.as_deref()).await?;
            show(&made);
            if let Some(warning) = made["warning"].as_str() {
                bail!("{warning}");
            }
        }
    }
    Ok(())
}

/// Lets the user pick the model of a new palace, when there is somebody to ask.
fn ask_model() -> Result<Option<EmbedderKind>> {
    let input = std::io::stdin();
    if !input.is_terminal() || !std::io::stderr().is_terminal() {
        return Ok(None);
    }
    eprintln!(
        "This is a new palace. Which model should turn its text into vectors?\n\
         1. MiniLM: small and fast, for English (80 MB)\n\
         2. EmbeddingGemma: more than 100 languages, about ten times slower on a CPU (330 MB)\n\
         For a model on a server, stop here and use --embedder http.\n\
         Every memory in a palace uses the same model, so this cannot be changed later."
    );
    loop {
        eprint!("Model [1]: ");
        let mut line = String::new();
        if input.read_line(&mut line)? == 0 {
            bail!("no model was picked");
        }
        match line.trim().to_lowercase().as_str() {
            "" | "1" | "minilm" => return Ok(Some(EmbedderKind::Minilm)),
            "2" | "gemma" | "embeddinggemma" => return Ok(Some(EmbedderKind::Gemma)),
            _ => eprintln!("Type 1 or 2."),
        }
    }
}

async fn model(options: &llm::Options) -> Result<Llm> {
    let model = Llm::connect(options).await?;
    model.context("name a model with --llm-model, and see --help for how to reach it")
}

/// Desktop apps start hooks and servers without the user's shell settings, so those can also be
/// kept in a file. What is set already wins.
fn load_settings_file() {
    let home = || dirs::home_dir().unwrap_or_default().join(".mempalace");
    let folder = std::env::var_os("RUSTYPALACE_STATE_DIR").map_or_else(home, PathBuf::from);
    let text = std::fs::read_to_string(folder.join("rustypalace.env")).unwrap_or_default();
    for line in text.lines().map(str::trim).filter(|l| !l.starts_with('#')) {
        let Some((name, value)) = line.split_once('=') else { continue };
        let name = name.trim();
        if !name.is_empty() && std::env::var_os(name).is_none() {
            // SAFETY: no other thread has started yet.
            unsafe { std::env::set_var(name, value.trim().trim_matches(['"', '\''])) };
        }
    }
}

fn main() -> Result<()> {
    load_settings_file();
    tokio::runtime::Runtime::new()?.block_on(start())
}

async fn start() -> Result<()> {
    let cli = Cli::parse();
    // Standard output carries MCP messages, so logs go to standard error.
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| "warn,rustypalace=info,tract_onnx=error,ort=error".into());
    tracing_subscriber::fmt().with_env_filter(filter).with_writer(std::io::stderr).init();

    // Splitting only touches files, so it works without a database.
    if let Command::Split { source, output, min_sessions, dry_run } = cli.command {
        let options = split::Options { source, output, min_sessions, dry_run };
        show(&split::split(&options, &cli.settings.state_dir())?);
        return Ok(());
    }

    if let Command::Engine(command) = &cli.command {
        match command {
            EngineCommand::Install { build } => {
                println!("Installed in {}", engine::install(*build).await?.display());
            }
            EngineCommand::Check => {
                let done = embed::check(&cli.settings).await?;
                show(&done);
                if done["success"] != true {
                    bail!("the model does not work everywhere it should");
                }
            }
        }
        return Ok(());
    }

    // Hooks open the database themselves, because they must answer even when it is down.
    let command = match cli.command {
        Command::Hook(command) => return hook(&cli.settings, command).await,
        other => other,
    };

    // These must also work on a palace that is too damaged to be opened.
    let command = match command {
        Command::Check => {
            let found = upkeep::check(&cli.settings).await?;
            return done(&found, "something is wrong with this palace");
        }
        Command::Repair { yes, no_backup, rebuild } => {
            let options = upkeep::Repair { yes, backup: !no_backup, rebuild };
            let found = upkeep::repair(&cli.settings, &options).await?;
            return done(&found, "something is still wrong with this palace");
        }
        Command::Backup { command, to, scheduled } => {
            return keep(&cli.settings, command, to, scheduled).await;
        }
        Command::Restore { backup, force, no_backup } => {
            let options = backup::Restore { force, backup: !no_backup };
            show(&backup::restore(&cli.settings, &backup, &options).await?);
            return Ok(());
        }
        other => other,
    };

    let mut settings = cli.settings;
    if let Command::Import { .. } = command {
        // A palace in Chroma is only made when that is asked for.
        if settings.storage == Storage::Auto {
            settings.storage = Storage::Postgres;
        }
    }
    let create = async |encrypt: bool, ask: Box<dyn Fn() -> _ + Send + Sync>| {
        let (palace, say) = Palace::create(&settings, Creation { encrypt, ask }).await?;
        say.iter().for_each(|line| eprintln!("{line}"));
        anyhow::Ok(palace)
    };
    let palace = match &command {
        Command::Init { yes: true, encrypt, .. } => create(*encrypt, Box::new(|| Ok(None))).await?,
        Command::Init { encrypt, .. } => create(*encrypt, Box::new(ask_model)).await?,
        Command::Import { options, encrypt } if !options.dry_run => {
            // Found first, so that a wrong folder does not make a palace.
            let source = import::Source::find(&settings, options)?;
            let collection = settings.collection.clone();
            let ask = move || source.pick_model(&collection).map(Some);
            create(*encrypt, Box::new(ask)).await?
        }
        _ => Palace::open(&settings).await?,
    };
    let palace = Arc::new(palace);
    let access = Access { write: true, files: true };
    let call = |tool: &'static str, mut args: Value| {
        // Options that were not given are left out.
        if let Some(o) = args.as_object_mut() {
            o.retain(|_, v| !v.is_null());
        }
        let palace = palace.clone();
        async move {
            mcp::run(&palace, tool, args.as_object().cloned().unwrap_or_default(), access).await
        }
    };
    match command {
        Command::Init { folder: None, .. } => show(&palace.store.describe().await?),
        Command::Init { folder: Some(folder), yes, auto_mine, llm, .. } => {
            let settings = &palace.store.settings;
            let encrypted = if palace.store.seal.is_some() { ", and is encrypted" } else { "" };
            println!("This palace uses the model {}{encrypted}.", settings.embedder_name());
            // Setup works without a model, so one that cannot be reached does not stop it.
            let model = Llm::connect(&llm).await.unwrap_or_else(|e| {
                eprintln!("No model is used: {e:#}");
                None
            });
            let options = setup::Options { yes, mine: auto_mine };
            if setup::run(&palace.store.settings, &folder, model.as_ref(), options).await? {
                show(&call("mempalace_mine", json!({"source": folder})).await?);
            }
        }
        Command::Import { options, .. } => {
            let source = import::Source::find(&palace.store.settings, &options)?;
            let imported = palace.import(source).await?;
            show(&imported);
            warn(&imported);
        }
        Command::Mcp { read_only, light } => {
            let access = Access { write: !read_only, files: !read_only };
            watch(&palace);
            let server = Server::new(palace.clone(), access);
            let server = if light { server.light() } else { server };
            let service = server.serve(rmcp::transport::stdio()).await?;
            service.waiting().await?;
        }
        Command::Serve {
            bind,
            api_key,
            read_key,
            allowed_hosts,
            allow_files,
            tls_cert,
            tls_key,
            plain_bind,
            no_warm_up,
            in_memory,
            keep_free,
        } => {
            let some = |k: Option<String>| k.filter(|k| !k.is_empty());
            let (api_key, read_key) = (some(api_key), some(read_key));
            let tls = tls_cert.zip(tls_key).map(|(cert, key)| Files { cert, key });
            let options = HttpOptions {
                bind,
                api_key,
                read_key,
                allowed_hosts,
                allow_files,
                tls,
                plain_bind,
            };
            watch(&palace);
            if !no_warm_up {
                let palace = palace.clone();
                tokio::spawn(async move { palace.warm_up(!in_memory).await });
            }
            if in_memory {
                let palace = palace.clone();
                let keep_free = keep_free.map(|gb| (gb * f64::from(1 << 30)) as u64);
                tokio::spawn(async move { palace.hold(keep_free).await });
            }
            http::serve(palace.clone(), options).await?;
            // What still runs only reads, such as a count, or can be stopped at any point. Without
            // this, the program would wait for it.
            local::lock::last_writes(std::time::Duration::from_secs(30));
            std::process::exit(0);
        }
        Command::Mine {
            source,
            mode,
            convos,
            extract,
            wing,
            keep_wing,
            agent,
            limit,
            dry_run,
            include_subagents,
            no_gitignore,
            include_ignored,
            max_chunks_per_file,
            encoding,
            redetect_origin,
            related_drawer_id,
        } => {
            if redetect_origin {
                let root = project::resolve(&source)?;
                show(&setup::origin::detect(&palace.store.settings, &root, None).await?);
            }
            let mode = if convos { "convos".into() } else { mode };
            let args = json!({
                "source": source, "mode": mode, "extract": extract, "wing": wing,
                "keep_wing": keep_wing, "agent": agent, "limit": limit, "dry_run": dry_run,
                "include_subagents": include_subagents, "no_gitignore": no_gitignore,
                "include_ignored": include_ignored, "max_chunks_per_file": max_chunks_per_file,
                "related_drawer_id": related_drawer_id, "encoding": encoding,
            });
            show(&call("mempalace_mine", args).await?);
        }
        Command::MineQuery { name, definition, agent, limit, prune, dry_run, every } => {
            let options = query::Options { agent, limit, dry_run, prune };
            let first = query::mine(&palace, &name, definition, options.clone()).await?;
            show(&first);
            let Some(every) = every else {
                if first["success"] != true {
                    bail!("some rows could not be filed");
                }
                return Ok(());
            };
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(every)).await;
                // The database may only be away for a while.
                let again = query::Definition::default();
                match query::mine(&palace, &name, again, options.clone()).await {
                    Ok(done) if done["rows_filed"] != 0 || done["success"] != true => show(&done),
                    Ok(_) => {}
                    Err(e) => tracing::warn!("{e:#}"),
                }
            }
        }
        Command::MineFrom { name, command, agent, limit, dry_run, from_start, delete_many } => {
            let options = feed::Options { agent, limit, dry_run, from_start, delete_many };
            let result = feed::mine(&palace, &name, &command, options).await?;
            done(&result, "not everything was done; see above")?;
        }
        Command::Sweep { source } => show(&palace.sweep(&source).await?),
        Command::Diary { folder, wing, force } => {
            show(&palace.file_diary(&folder, &wing, force).await?);
        }
        Command::Closets { wing, limit, dry_run, force, llm } => {
            let model = if dry_run { None } else { Some(model(&llm).await?) };
            let options = closets::Options { wing, limit, dry_run, force };
            let done = palace.rewrite_closets(model.as_ref(), options).await?;
            show(&done);
            if done["success"] != true {
                bail!("some closets were not rewritten");
            }
        }
        Command::Split { .. }
        | Command::Hook(_)
        | Command::Engine(_)
        | Command::Check
        | Command::Repair { .. }
        | Command::Backup { .. }
        | Command::Restore { .. } => {
            unreachable!("handled before the palace is opened")
        }
        Command::Export { folder } => show(&export::export(&palace.store, &folder).await?),
        Command::WakeUp { wing } => println!("{}", palace.wake_up(wing.as_deref()).await?),
        Command::Search { query, wing, room, limit, strategy, include_media, json } => {
            let args = json!({
                "query": query.join(" "), "wing": wing, "room": room, "limit": limit,
                "candidate_strategy": strategy, "include_media": include_media,
            });
            let found = call("mempalace_search", args).await?;
            warn(&found);
            if json {
                show(&found);
                return Ok(());
            }
            let results = found["results"].as_array().cloned().unwrap_or_default();
            if results.is_empty() {
                println!("Nothing found.");
            }
            for r in results {
                let text = |k: &str| r[k].as_str().unwrap_or("").to_owned();
                println!(
                    "{} / {}  {}  similarity {}",
                    text("wing"),
                    text("room"),
                    text("source_file"),
                    r["similarity"]
                );
                println!("{}\n", text("text"));
            }
        }
        Command::Status => {
            let taxonomy = call("mempalace_get_taxonomy", json!({})).await?;
            show(&taxonomy["taxonomy"]);
            if let Some(problem) = palace.store.index_problem()? {
                warn(&json!({"warnings": [problem]}));
            }
        }
        Command::Sync { project_dir, wing, apply } => {
            let args = json!({"project_dir": project_dir, "wing": wing, "apply": apply});
            show(&call("mempalace_sync", args).await?);
        }
        Command::SyncPeers { peer, token } => {
            let done = match peer {
                Some(url) => {
                    let peer = mesh::Peer { name: url.clone(), url, token, token_file: None };
                    vec![mesh::pull_once(&palace, &peer).await?]
                }
                None => mesh::round(&palace).await?,
            };
            if done.is_empty() {
                bail!("no peers in {}", palace.store.settings.peers_file().display());
            }
            show(&json!(done));
            if done.iter().any(|r| r.get("error").is_some()) {
                bail!("some peers could not be reached");
            }
        }
        Command::SyncKey => {
            let signer = Signer::load(&palace, true).await?.context("no key was made")?;
            println!("{}", signer.public());
        }
        Command::Encryption(EncryptionCommand::Check) => {
            let found = palace.store.check_encryption().await?;
            show(&found);
            if found["success"] != true {
                bail!("the palace was changed outside RustyPalace");
            }
        }
        Command::Encryption(EncryptionCommand::Accept { delete_unreadable }) => {
            show(&palace.store.accept(delete_unreadable).await?);
        }
        Command::Encryption(EncryptionCommand::Upgrade) => {
            show(&palace.store.upgrade_encryption().await?);
        }
        Command::Audit { json, fail_under } => {
            let report = palace.audit().await?;
            if json {
                show(&report);
            } else {
                print!("{}", audit::render(&report));
            }
            let overall = report["scores"]["overall"].as_i64();
            if fail_under.is_some_and(|least| overall.is_some_and(|score| score < least)) {
                std::process::exit(2);
            }
        }
        Command::Rooms(RoomsCommand::Propose { wing, sample, seed, max_rooms, llm }) => {
            let options = rooms::Propose { wing, sample, seed, max_rooms: max_rooms.into() };
            show(&palace.propose_rooms(&model(&llm).await?, options).await?);
        }
        Command::Rooms(RoomsCommand::Apply { wing, threshold, from, show: examples, yes }) => {
            let options = rooms::Apply { wing, threshold, from, show: examples, yes };
            show(&palace.apply_rooms(options).await?);
        }
        Command::Wings(WingsCommand::Split { wing, yes }) => {
            show(&palace.split_wing(&wing, yes).await?);
        }
        Command::Wings(WingsCommand::Normalize { yes }) => {
            show(&palace.normalize_wings(yes).await?);
        }
        Command::Tunnels(TunnelsCommand::Propose { max, yes }) => {
            show(&palace.propose_tunnels(max, yes).await?);
        }
        Command::Tunnels(TunnelsCommand::Refresh { all }) => {
            show(&palace.refresh_tunnels(all).await?);
        }
        Command::Tunnels(TunnelsCommand::Prune { yes }) => {
            show(&palace.prune_tunnels(yes).await?);
        }
        Command::Hallways { wing, limit, rebuild } => {
            if rebuild {
                palace.rebuild_hallways(wing.as_deref()).await?;
            }
            show(&graph::list_hallways(&palace.store, wing.as_deref(), limit, 0).await?);
        }
        Command::Kg(KgCommand::Normalize { yes: true, .. }) => show(&palace.apply_facts().await?),
        Command::Kg(KgCommand::Normalize { vocabulary, llm, .. }) => {
            let model = Llm::connect(&llm).await?;
            show(&palace.plan_facts(model.as_ref(), facts::vocabulary(&vocabulary)).await?);
        }
        Command::Compress { wing, dry_run, config } => {
            let here = Some(PathBuf::from("entities.json")).filter(|p| p.is_file());
            let codes = match config.or(here) {
                Some(path) => summaries::Codes::load(&path)?,
                None => summaries::Codes::default(),
            };
            show(&palace.compress(wing.as_deref(), &codes, dry_run).await?);
        }
        Command::Call { tool, arguments } => {
            let args = serde_json::from_str(&arguments)?;
            show(&mcp::run(&palace, &tool, args, access).await?);
        }
        Command::Pg(command) => match command {
            PgCommand::Status => show(&palace.store.describe().await?),
            PgCommand::Index { kind, precision, m, ef_construction, lists } => {
                let options = IndexOptions { kind, precision, m, ef_construction, lists };
                println!("{}", palace.store.create_vector_index(&options).await?);
            }
            PgCommand::LexicalIndex { trigram } => {
                println!("{}", palace.store.create_lexical_index(trigram).await?);
            }
            PgCommand::WingIndex => println!("{}", palace.store.create_wing_index().await?),
            PgCommand::Reindex => show(&palace.store.reindex().await?),
            PgCommand::Analyze => show(&upkeep::analyze(&palace.store).await?),
            PgCommand::DropIndexes => show(&json!(palace.store.drop_vector_indexes().await?)),
        },
    }
    Ok(())
}

/// Gets a palace ready for a server, and looks for changes to an encrypted one while it runs.
fn watch(palace: &Arc<Palace>) {
    if let Some(chroma) = &palace.store.chroma {
        chroma.local.stay();
    }
    let palace = palace.clone();
    tokio::spawn(async move { palace.store.watch_tallies().await });
}

async fn hook(settings: &Settings, command: HookCommand) -> Result<()> {
    let installed = |harness, project: Option<PathBuf>, remove, dry_run| {
        let (path, config) = hooks::install(harness, project.as_deref(), remove, dry_run)?;
        if dry_run {
            show(&config);
        } else {
            println!("{} is up to date. Restart the client.", path.display());
        }
        Ok(())
    };
    match command {
        HookCommand::Run { job: Some(job), .. } => hooks::work(settings, &job).await,
        HookCommand::Run { hook, harness, job: None } => {
            let mut input = String::new();
            let _ = std::io::stdin().read_to_string(&mut input);
            let (answer, code) = hooks::run(settings, harness, hook, &input).await;
            println!("{answer}");
            std::process::exit(code);
        }
        HookCommand::Install { harness, project, dry_run } => {
            installed(harness, project, false, dry_run)
        }
        HookCommand::Uninstall { harness, project } => installed(harness, project, true, false),
    }
}
