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
rustypalace init ~/code/my-project    # find its people, projects and rooms
rustypalace mine ~/code/my-project
rustypalace mine ~/.claude/projects --convos --wing chats
rustypalace search "why did we choose this database"
```

The first search or mine downloads the all-MiniLM-L6-v2 model (about 80 MB) and checks its hash.
After that, no text leaves your machine unless you name a language model or embedding server on
another one.

## What it reads

| Command | Reads |
| --- | --- |
| `mine FOLDER` | Code, notes and other text files. Follows `.gitignore` and `mempalace.yaml`. |
| `mine FOLDER --mode convos` | Chats from Claude Code, Claude.ai, ChatGPT, Codex, Gemini, Slack and others. `--extract general` files decisions, preferences, milestones, problems and emotions in place of whole exchanges. |
| `mine FOLDER --mode extract` | PDF, Word, PowerPoint, Excel, RTF and EPUB files. |
| `mine FOLDER --mode media` | Images, audio and video. Needs a model that embeds them; see below. |
| `sweep FOLDER` | Every message of Claude Code sessions, one drawer each, as a safety net beside mining. |
| `diary FOLDER` | Daily notes named by date, such as `2026-05-01.md`, one drawer or more for each `## ` entry. |
| `split FOLDER` | Cuts transcript files that hold several sessions into one file each. |

Files that did not change are skipped. When a chat changes, its earlier text is kept as a revision.

**Setup.** `init FOLDER` finds projects by their manifests and git history, people by their commits
and by how the text speaks of them, and rooms by folder names. It asks you to confirm (`--yes`
accepts everything), then writes `mempalace.yaml` and `entities.json` to the project.

**Source code** is cut at functions, classes and other definitions, and each drawer records its
`language` and `symbols`. This works for the 25 languages with the most developers on GitHub: HTML,
JavaScript, CSS, Python, TypeScript, Shell, Dockerfile, Java, C++, C, Jupyter Notebook, Makefile,
Batchfile, PowerShell, PHP, C#, CMake, SCSS, Kotlin, PL/pgSQL, Swift, Ruby, Go, Rust and Objective-C.
The list is the number of people who pushed code in each, from the
[GitHub Innovation Graph](https://github.com/github/innovationgraph) for the second quarter of 2026.
Other text files are cut by length at line and paragraph breaks. `--plain-code` does that for code
too.

**Media** goes to the server named by `--embedder http --embed-url URL --embed-model NAME`, as the
`messages` of a `/v1/embeddings` request, which is how vLLM takes it. The palace keeps the path and
the vector, not the file. `search --include-media` finds it. This was only tested with a stand-in
server, not with a real model.

**Language models** are optional. `init` uses one to sort uncertain names, `closets` to write the
closets, the short index entries that lift a file in search, and `rooms propose` and `kg normalize`
to suggest changes. Name it with `--llm-provider` (`ollama`,
`openai-compat` or `anthropic`), `--llm-model` and `--llm-endpoint`. A server outside your network is
refused until you add `--accept-external-llm`, because excerpts of your files are sent to it.

## Reorganise a palace

Mining sorts memories by simple rules, so a palace that grew for a while is worth tidying. Start with
`rustypalace audit`, which scores how easy it is to find things by walking through the palace, and
names the command that helps with what it finds.

| Command | What it does |
|---|---|
| `audit` | Scores rooms, names, tunnels and facts. `--fail-under 70` is for scheduled checks. |
| `rooms propose --wing W` | Has a language model suggest rooms that fit the wing, from a sample. |
| `rooms apply --wing W` | Moves each drawer to the room whose examples it is closest to. |
| `wings split --wing W` | Gives each project whose chats landed in one wing its own wing. |
| `wings normalize` | Renames wings such as `My-App` to `my_app`, joining spellings of one name. |
| `tunnels propose` | Suggests links between wings that share people, files or ideas. |
| `tunnels prune` | Deletes links to wings that are gone, repeated ones and ones on empty words. |
| `hallways --rebuild` | Works out again which names go together in a wing. |
| `kg normalize` | Has a language model reword facts so that they share a few predicates. |
| `compress` | Stores a one-line summary beside each drawer, in the AAAK shorthand. |

Except for `compress` and `hallways`, nothing changes until you add `--yes`. The proposals are saved
as JSON files that you can edit first, in the format of Python MemPalace, under `~/.mempalace/plans`.
A move of drawers and closets is one transaction, so it happens fully or not at all, and mining a
changed file later leaves drawers where they were moved. Facts keep their history: a question about
an earlier date still finds the old wording. Summaries leave most of the text out, search does not
use them, and one is deleted when its drawer changes.

## Save conversations automatically

```sh
rustypalace hook install --harness claude-code     # or codex, cursor, antigravity, devin
```

The hooks save a session every 15 messages, before it is compacted and when it ends. They work in the
background and answer at once, even when the database is down. For Devin, the hook only checks the
arguments of palace tools before they run. `--project FOLDER` installs them for one project,
`--dry-run` shows the change, and `hook uninstall` removes them. The MCP tool
`mempalace_hook_settings` turns saving off or on.

Desktop apps do not see your shell's variables. Put them, one `NAME=value` on each line, in
`~/.mempalace/rustypalace.env`.

`rustypalace wake-up` prints a short text to start a session with: `~/.mempalace/identity.txt` and
the newest or most important drawers.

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

## Use it on several machines

Machines share drawers by using one PostgreSQL server. If each has its own database, `serve` can
still sync the logstream (events, tasks and patches that agents hand to each other) between them, and
with Python MemPalace. List the others in `peers.json` in the palace folder:

```json
{"peers": [{"name": "laptop", "url": "https://laptop.example:8765", "token_file": "laptop.key"}]}
```

Each server asks its peers for news every 15 seconds (`--sync-interval`). `rustypalace sync-peers`
does it once.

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
backend, so both programs can use one palace. Checked against the development version of MemPalace
from December 2026: both cut the same project, chat and diary files into drawers with the same ids and
text, and each skips what the other has filed. MemPalace 3.12.1 cuts chats a little differently.

- **Source code is cut differently** unless you pass `--plain-code`. Both programs can still read and
  search it. A file stays as it is until it changes, and then the program that mines it next decides
  how it is cut. Python skips some files that RustyPalace reads, such as Dockerfiles and notebooks.
- Text from office documents differs in details such as empty table cells.
- The knowledge graph, tunnels, hallways and logstream are separate. Python keeps them in local
  files; RustyPalace keeps them in the `rustypalace` schema.

## Why not pg_sorted_heap or Apache AGE

Some forks use these PostgreSQL extensions. RustyPalace uses neither for now.

- [pg_sorted_heap](https://github.com/skuznetsov/pg_sorted_heap) reports faster vector search than
  pgvector: 1.4 ms and 2.0 ms on its test with 103,260 vectors. But its index
  [is not used](https://github.com/skuznetsov/pg_sorted_heap/blob/main/docs/limitations.md) when a
  query has other conditions, and every palace search has some. It also has vector types of its own, so
  a palace could not be shared with Python MemPalace.
- [Apache AGE](https://github.com/apache/age) adds a graph database with the Cypher language. The
  palace's graph tools follow a link or two at a time, which plain tables do as well.
  [Azure](https://techcommunity.microsoft.com/blog/adforpostgresql/-/4413894) offers it, but the lists
  of [Amazon RDS](https://docs.aws.amazon.com/AmazonRDS/latest/PostgreSQLReleaseNotes/postgresql-extensions.html)
  (PostgreSQL 17 to 19) and
  [Google Cloud SQL](https://docs.cloud.google.com/sql/docs/postgres/extensions) do not have it. It
  would be worth adding for questions that follow many links.

## Not ported

- Storage other than PostgreSQL (ChromaDB, SQLite, Qdrant, Milvus)
- `hallways --prune-spellings`, because two spellings of one name are never stored here, and
  `kg import-legacy`, which copies facts between SQLite files
- The background daemon, backups, and repair of damaged local databases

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
Code is parsed with [Tree-sitter](https://tree-sitter.github.io) grammars. The spelling word list
comes from [SymSpell](https://github.com/wolfgarbe/SymSpell) (MIT, Wolf Garbe).

RustyPalace is not an official MemPalace project.
