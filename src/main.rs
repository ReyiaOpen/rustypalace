use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::Result;
use clap::{Parser, Subcommand};
use rmcp::ServiceExt;
use rustypalace::config::{IndexKind, Precision, Settings};
use rustypalace::http::{self, HttpOptions};
use rustypalace::mcp::{self, Server};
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
        /// Read chat transcripts.
        #[arg(long)]
        convos: bool,
        #[arg(long)]
        wing: Option<String>,
        /// Most changed files to file. 0 means all.
        #[arg(long, default_value_t = 0)]
        limit: i64,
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
        Command::Mine { source, convos, wing, limit, dry_run } => {
            let mode = if convos { "convos" } else { "projects" };
            let args = json!({
                "source": source, "mode": mode, "wing": wing, "limit": limit, "dry_run": dry_run,
            });
            show(&call("mempalace_mine", args).await?);
        }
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
