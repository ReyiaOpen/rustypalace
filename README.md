# RustyPalace

Long-term memory for AI agents, stored in PostgreSQL. RustyPalace is a Rust port of
[MemPalace](https://github.com/MemPalace/mempalace) that keeps everything in one PostgreSQL
database, searches it with pgvector, and serves it over MCP.

It files the exact text of your code, notes and chats as *drawers*, sorted into *wings* and *rooms*.
Search combines vector similarity with word matching. It is one program, with no Python.

## Quick start

You need PostgreSQL with [pgvector](https://github.com/pgvector/pgvector), and Rust 1.91 or later.

```sh
docker compose up -d                  # or use your own server
export MEMPALACE_PGVECTOR_DSN=postgresql://palace:palace@localhost/mempalace
export MEMPALACE_PALACE_PATH=~/.mempalace/palace

cargo install --path .
rustypalace init
rustypalace mine ~/code/my-project
rustypalace mine ~/.claude/projects --convos --wing chats
rustypalace search "why did we choose this database"
```

The first search or mine downloads the all-MiniLM-L6-v2 model (about 80 MB) and checks its hash.
After that, text never leaves your machine.

## Use it over MCP

On your machine, over standard input and output:

```sh
claude mcp add rustypalace -- rustypalace mcp
```

For a team, over HTTP. Clients send a key as a bearer token:

```sh
export RUSTYPALACE_API_KEY=...        # every tool
export RUSTYPALACE_READ_KEY=...       # only the tools that read
rustypalace serve --bind 0.0.0.0:8765 --allowed-host palace.example.com
```

`/mcp` speaks MCP, `POST /api/tools/{name}` runs one tool with a JSON body, and `/healthz` reports
health. The server refuses to listen beyond this machine without a key, and it speaks plain HTTP, so
put it behind a proxy that adds TLS. HTTP callers cannot make it read its own files unless you pass
`--allow-files`.

MCP revisions 2024-11-05 to 2026-07-28 work, both with and without the `initialize` handshake.

## Choose how PostgreSQL is used

| Choice | Options |
| --- | --- |
| `--layout` | `per-palace`: one table each, as Python MemPalace does (default). `shared`: one table for all, with optional row-level security (`--rls`). `schema`: one schema each. |
| `pg index --kind` | `hnsw` or `ivfflat`. With no index, search compares every row, which is exact and fine for small palaces. |
| `pg index --precision` | `full`, `half` (16-bit floats) or `binary` (one bit per dimension, re-ranked with the full vectors). |
| `--lexical` | `fts` (full text), `trgm` (substrings), or `auto`, which picks trigrams for Chinese and Japanese. |
| `--fusion` | `weighted` or `rrf` (reciprocal rank fusion). |
| `--embedder` | `minilm` (local), `http` (any OpenAI-compatible endpoint, such as Ollama) or `hash` (no model). |

Filters always run inside PostgreSQL. When an index returns too few rows, the search is repeated
without it, so a narrow filter does not lose results. `rustypalace --help` lists every setting.

Row-level security only protects against roles that are neither superusers nor marked `BYPASSRLS`.

**TLS.** Remote connections check the server certificate; name a private authority with
`--pg-ca-file`. `sslmode=prefer` still falls back to plain text if the server has no TLS, so use
`sslmode=require` for remote servers. Connections to this machine skip TLS unless you set `sslmode`.

## Share a database with Python MemPalace

The default layout uses the table names, columns, drawer ids and settings of MemPalace's pgvector
backend, so both programs can use one palace. This was checked with MemPalace 3.12.1: each reads and
searches what the other filed, and both give the same text the same id and vector.

- Each keeps its own mark for "this file has not changed", so a file last mined by one is filed
  again, once, when the other mines it. This does not create duplicates.
- The knowledge graph, tunnels, hallways and logstream are separate. Python keeps them in local
  files; RustyPalace keeps them in the `rustypalace` schema.

## Not ported

- Text extraction from office documents, and media search
- Closets, mesh sync between machines, and the hook scripts
- Storage other than PostgreSQL (ChromaDB, SQLite, Qdrant, Milvus)
- pg_sorted_heap and Apache AGE, which some forks use

## Development

```sh
RUSTYPALACE_TEST_DSN=postgresql://palace:palace@localhost/mempalace cargo test
```

Without that variable the database tests are skipped. They leave their tables behind, so use a
throwaway database. The role must be able to create extensions, databases and roles.

## Credits

MIT licensed. The design, tool names and storage format come from MemPalace. The choice of layouts
and search methods was informed by its open pull requests and by
[mempalace-postgres](https://github.com/malakhov-dmitrii/mempalace-postgres) and
[mempalace-server](https://github.com/sefodo26/mempalace-server).
RustyPalace is not an official MemPalace project.
