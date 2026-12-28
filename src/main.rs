use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use rmcp::ServiceExt;
use rustypalace::config::{IndexKind, Precision, Settings};
use rustypalace::http::{self, HttpOptions};
use rustypalace::mcp::{self, Server};
use rustypalace::mesh;
use rustypalace::mine::split;
use rustypalace::palace::{Access, Palace};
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
    /// Create the database objects and show what was set up.
    Init,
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
        /// PowerPoint, Excel, RTF and EPUB files.
        #[arg(long, default_value = "projects", value_parser = ["projects", "convos", "extract"])]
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
    },
    /// File every message of Claude Code transcripts that mining missed, one drawer each.
    Sweep { source: String },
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
    /// Inspect PostgreSQL and manage indexes.
    #[command(subcommand)]
    Pg(PgCommand),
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

#[tokio::main]
async fn main() -> Result<()> {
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
    match cli.command {
        Command::Init => show(&palace.store.describe().await?),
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
        } => {
            let mode = if convos { "convos".into() } else { mode };
            let args = json!({
                "source": source, "mode": mode, "extract": extract, "wing": wing,
                "keep_wing": keep_wing, "agent": agent, "limit": limit, "dry_run": dry_run,
                "include_subagents": include_subagents, "no_gitignore": no_gitignore,
                "include_ignored": include_ignored, "max_chunks_per_file": max_chunks_per_file,
            });
            show(&call("mempalace_mine", args).await?);
        }
        Command::Sweep { source } => show(&palace.sweep(&source).await?),
        Command::Split { .. } => unreachable!("handled before the palace is opened"),
        Command::Search { query, wing, room, limit, strategy, json } => {
            let args = json!({
                "query": query.join(" "), "wing": wing, "room": room, "limit": limit,
                "candidate_strategy": strategy,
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
