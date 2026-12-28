use std::io::Read;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use rmcp::ServiceExt;
use rustypalace::config::{IndexKind, Precision, Settings};
use rustypalace::hooks;
use rustypalace::http::{self, HttpOptions};
use rustypalace::llm::{self, Llm};
use rustypalace::mcp::{self, Server};
use rustypalace::mesh;
use rustypalace::mine::{closets, project, split};
use rustypalace::palace::{Access, Palace};
use rustypalace::setup;
use rustypalace::store::IndexOptions;
use serde_json::{Value, json};

/// Long-term memory for AI agents, stored in PostgreSQL with pgvector.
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
    /// Create the database objects, and set a project up for mining if a folder is given.
    Init {
        /// The project. Its people, projects and rooms are detected and saved in it.
        folder: Option<String>,
        /// Accept what is detected without asking.
        #[arg(long, short)]
        yes: bool,
        /// Mine the project afterwards without asking.
        #[arg(long)]
        auto_mine: bool,
        #[command(flatten)]
        llm: llm::Options,
    },
    /// Run the MCP server on standard input and output.
    Mcp {
        /// Offer only the tools that read.
        #[arg(long)]
        read_only: bool,
    },
    /// Run the MCP server over HTTP.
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
        /// First find out again whether the files are conversations with an AI.
        #[arg(long)]
        redetect_origin: bool,
        /// For media: the drawer that the files belong to.
        #[arg(long)]
        related_drawer_id: Option<String>,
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
    /// Save conversations automatically from AI clients.
    #[command(subcommand)]
    Hook(HookCommand),
    /// Inspect PostgreSQL and manage indexes.
    #[command(subcommand)]
    Pg(PgCommand),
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
        #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(2..=100))]
        m: u32,
        /// HNSW: candidates considered while building.
        #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u32).range(4..=1000))]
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
    /// Drop this palace's vector indexes. Searches then compare every row.
    DropIndexes,
}

fn show(value: &Value) {
    println!("{}", serde_json::to_string_pretty(value).unwrap_or_default());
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
        .unwrap_or_else(|_| "warn,rustypalace=info".into());
    tracing_subscriber::fmt().with_env_filter(filter).with_writer(std::io::stderr).init();

    // Splitting only touches files, so it works without a database.
    if let Command::Split { source, output, min_sessions, dry_run } = cli.command {
        let options = split::Options { source, output, min_sessions, dry_run };
        show(&split::split(&options, &cli.settings.state_dir())?);
        return Ok(());
    }

    // Hooks open the database themselves, because they must answer even when it is down.
    let command = match cli.command {
        Command::Hook(command) => return hook(&cli.settings, command).await,
        other => other,
    };

    let palace = Arc::new(Palace::open(&cli.settings).await?);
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
        Command::Init { folder: Some(folder), yes, auto_mine, llm } => {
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
        Command::Mcp { read_only } => {
            let access = Access { write: !read_only, files: !read_only };
            let service =
                Server::new(palace.clone(), access).serve(rmcp::transport::stdio()).await?;
            service.waiting().await?;
        }
        Command::Serve { bind, api_key, read_key, allowed_hosts, allow_files } => {
            let some = |k: Option<String>| k.filter(|k| !k.is_empty());
            let (api_key, read_key) = (some(api_key), some(read_key));
            let options = HttpOptions { bind, api_key, read_key, allowed_hosts, allow_files };
            http::serve(palace.clone(), options).await?;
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
                "related_drawer_id": related_drawer_id,
            });
            show(&call("mempalace_mine", args).await?);
        }
        Command::Sweep { source } => show(&palace.sweep(&source).await?),
        Command::Diary { folder, wing, force } => {
            show(&palace.file_diary(&folder, &wing, force).await?);
        }
        Command::Closets { wing, limit, dry_run, force, llm } => {
            let model = if dry_run { None } else { Llm::connect(&llm).await? };
            if model.is_none() && !dry_run {
                bail!("name a model with --llm-model, and see --help for how to reach it");
            }
            let options = closets::Options { wing, limit, dry_run, force };
            let done = palace.rewrite_closets(model.as_ref(), options).await?;
            show(&done);
            if done["success"] != true {
                bail!("some closets were not rewritten");
            }
        }
        Command::Split { .. } | Command::Hook(_) => {
            unreachable!("handled before the palace is opened")
        }
        Command::WakeUp { wing } => println!("{}", palace.wake_up(wing.as_deref()).await?),
        Command::Search { query, wing, room, limit, strategy, include_media, json } => {
            let args = json!({
                "query": query.join(" "), "wing": wing, "room": room, "limit": limit,
                "candidate_strategy": strategy, "include_media": include_media,
            });
            let found = call("mempalace_search", args).await?;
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
        }
        Command::Sync { project_dir, wing, apply } => {
            let args = json!({"project_dir": project_dir, "wing": wing, "apply": apply});
            show(&call("mempalace_sync", args).await?);
        }
        Command::SyncPeers { peer, token } => {
            let done = match peer {
                Some(url) => {
                    let peer = mesh::Peer { name: url.clone(), url, token, token_file: None };
                    vec![mesh::pull(&palace, &peer).await?]
                }
                None => mesh::round(&palace).await?,
            };
            if done.is_empty() {
                bail!("no peers in {}", cli.settings.peers_file().display());
            }
            show(&json!(done));
            if done.iter().any(|r| r.get("error").is_some()) {
                bail!("some peers could not be reached");
            }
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
            PgCommand::DropIndexes => show(&json!(palace.store.drop_vector_indexes().await?)),
        },
    }
    Ok(())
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
