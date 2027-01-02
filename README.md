# RustyPalace

Long-term memory for AI agents. RustyPalace is a Rust port of
[MemPalace](https://github.com/MemPalace/mempalace) that keeps everything in one PostgreSQL
database, searches it with pgvector, and serves it over MCP. It also works directly on the palaces that
MemPalace keeps in Chroma.

It files the exact text of your code, notes and chats as *drawers*, sorted into *wings* and *rooms*.
Search combines vector similarity with word matching. It is one program, with no Python.

## Quick start

You need PostgreSQL with [pgvector](https://github.com/pgvector/pgvector), Rust 1.92 or later, and a
C++ compiler. Without PostgreSQL, add `--storage chroma` to `init`; see the next section.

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

In a terminal, `init` asks which embedding model a new palace should use. The first search or mine
downloads that model and checks its hash.
After that, no text leaves your machine unless you name a language model or embedding server on
another one.

## Bring your MemPalace

**Keep it where it is.** A palace in Chroma, which is what MemPalace makes by default, works as it is.
No PostgreSQL is needed, and MemPalace can go on using it:

```sh
rustypalace status --storage chroma
```

[Use a palace in Chroma](docs/chroma.md) says when to choose this, and how it does with large palaces.

**Or move it into PostgreSQL,** with its facts, tunnels and messages. This reads all of MemPalace's
storage formats: Chroma, SQLite, Qdrant and Milvus. Nothing is mined again, and the old palace stays as
it is. [How to switch](docs/switching.md) has the steps.

```sh
rustypalace import ~/.mempalace/palace
```

Mining with MiniLM is about four times as fast as in MemPalace, and about 2.5 times as fast when
MemPalace is told to use all cores (its default is half). [The comparison](docs/speed.md) has the
figures, and how to repeat them.

## Pick a model for each palace

The embedding model turns text into the vectors that search compares. Pick it when you create a
palace, and later commands, hooks and MCP servers use it without being told:

```sh
rustypalace init --palace ~/.mempalace/notes --embedder gemma
```

| `--embedder` | Model |
| --- | --- |
| `minilm` | all-MiniLM-L6-v2, run locally. Small (80 MB), fast, and trained on English. The default, as in Python MemPalace. |
| `gemma` | EmbeddingGemma 300M, run locally. Knows more than 100 languages (330 MB). About eight times slower than MiniLM on a CPU, so see the next section. Use of the model falls under the [Gemma terms](https://ai.google.dev/gemma/terms). |
| `http` | Any OpenAI-compatible endpoint, such as Ollama, named by `--embed-url` and `--embed-model`. The key (`RUSTYPALACE_EMBED_KEY`) is not saved. |
| `hash` | No model. Finds shared words, not shared meaning. |

Vectors of two models cannot be compared, so a palace refuses any other model once it holds
something. To change the model, create another palace and mine again. `import` can do this for a palace
of Python MemPalace.

## Make the local models faster

MiniLM and EmbeddingGemma run without anything else, but they run two to three times as fast in ONNX
Runtime. This downloads Microsoft's build (28 MB), and every command uses it from then on:

```sh
rustypalace engine install
```

| 4 CPU cores | Built-in engine | ONNX Runtime |
| --- | --- | --- |
| MiniLM | 33 drawers a second | 82 |
| EmbeddingGemma | 5 drawers a second | 10 |

Both engines make the same vectors, so you can switch at any time and still share a palace with
Python MemPalace.

**On an NVIDIA GPU** (Linux, or WSL 2 on Windows):

```sh
nvidia-smi                          # shows the driver version
rustypalace engine install cuda     # driver 580 or later, and a GTX 16, RTX 20 or later GPU
rustypalace engine install cuda12   # or this: driver 525 or later, and a GTX 10, Quadro P or later GPU
rustypalace engine check            # runs EmbeddingGemma on the CPU and the GPU, and compares them
```

You need the driver but not the CUDA toolkit: NVIDIA's libraries are part of the download, 1.3 GB for
`cuda` and 2 GB for `cuda12`, which is only there for x86-64. `engine check` needs no database. It
prints the speed of each, how similar their vectors are, and what is wrong if the GPU cannot be used.

- Without `--device`, the GPU is used if it works, and the CPU otherwise, with a warning.
  `--device cuda` fails instead, and `--device cpu` leaves the GPU alone.
- Before a GPU is used it has to turn a known text into the right vector. Text it has no memory for is
  done in smaller parts, and at last on the CPU.
- A search goes ahead of what is mined. Batches grow and shrink with the speed and the memory of the GPU,
  and aim to take less than 0.3 seconds, because a search waits for the one that runs.
- To see what is in use, look at `embedding` in the report of `mine`, in `mempalace_status` and in
  `/statusz`. It names the engine, counts the texts, and says why a GPU is not used. `nvidia-smi` lists
  `rustypalace` while it uses the GPU.
- `engine install` is per user. Run it as the user that the server runs as, or give the server
  `--onnxruntime` with the folder that `engine install` names.
- The packages come from PyPI, where Microsoft and NVIDIA publish them, and each is checked against a
  hash in this program. `--onnxruntime PATH` uses a library of your own.
- The CUDA builds have not run on a real GPU yet. They were tested up to the point where they ask the
  driver for one.

## What it reads

| Command | Reads |
| --- | --- |
| `mine FOLDER` | Code, notes and other text files. Follows `.gitignore` and `mempalace.yaml`. |
| `mine FOLDER --mode convos` | Chats from Claude Code, Claude.ai, ChatGPT, Codex, Gemini, Slack and others. `--extract general` files decisions, preferences, milestones, problems and emotions in place of whole exchanges. |
| `mine FOLDER --mode extract` | PDF, Word, PowerPoint, Excel, RTF and EPUB files. Scanned PDFs are read with text recognition (OCR); see below. |
| `mine FOLDER --mode media` | Images, audio and video. Needs a model that embeds them; see below. |
| `mine-query NAME --query SQL` | The rows of a PostgreSQL query; see below. |
| `mine-from NAME -- PROGRAM` | What a program of yours fetches and prints, one line of JSON for each document. [How to write one](docs/miners.md). |
| `sweep FOLDER` | Every message of Claude Code sessions, one drawer each, as a safety net beside mining. |
| `diary FOLDER` | Daily notes named by date, such as `2026-05-01.md`, one drawer or more for each `## ` entry. |
| `split FOLDER` | Cuts transcript files that hold several sessions into one file each. |

In chats, only what the user wrote starts with `>`. A line that starts with it elsewhere, such as a quote
in an answer, is filed as `\>`, so that nobody else's words pass for the user's.

Files that did not change are skipped. When a chat changes, its earlier text is kept as a revision.

### Encodings

Text files can be in UTF-8, UTF-16 or UTF-32, with or without a byte-order mark, and in about 70 older
encodings: those of Windows, ISO 8859, DOS and old Macs, Shift-JIS, EUC-JP, GB18030, Big5, EUC-KR, KOI8, and
EBCDIC of mainframes. A file is recognised by what it says itself, such as `charset` in a web page, or by
how well its letters fit together. One with only a few letters outside ASCII can leave doubt, and is then
read as Windows-1252. If files come out wrong, name their encoding:

```sh
rustypalace mine FOLDER --encoding cp850
```

That counts for every file in the folder that is not in UTF-8, UTF-16 or UTF-32, and reads those again that
were mined before. `source_encoding` in the metadata of a drawer says in which encoding the file was, if not
in UTF-8. Files that are not text are skipped, and the report names them.

Chats, daily notes and project files are read in the same way. UTF-7, HZ, ISO-2022-KR and Johab are not
supported.

## Mine a database

`mine-query` puts a palace on top of data in PostgreSQL. You choose the query, and each row it returns
becomes a drawer, or more if it is long:

```sh
export RUSTYPALACE_SOURCE_DSN=postgresql://reader@db.example/shop?sslmode=require
rustypalace mine-query tickets --query "SELECT id, subject, body, team, notes FROM tickets" \
    --room-column team --decrypt notes=pgp:env:NOTES_KEY
rustypalace mine-query tickets                 # later: only new and changed rows
rustypalace mine-query tickets --every 300     # keep looking every five minutes
```

The query is saved in the palace under its name, without passwords or keys. MCP clients can run a saved
query again (`mempalace_mine` with `mode: query`), but cannot bring their own. Without
`RUSTYPALACE_SOURCE_DSN` or `--dsn-env`, the palace's own database is read.

- The query runs in a read-only transaction. Use a role that can only read what you want mined.
- `--id` names the columns that identify a row (default: `id`). They become part of the drawer's source,
  joined by `/`. With several columns, a `/` inside a value is written `%2F`, and a `%` as `%25`.
- `--text` picks the columns to remember (default: all others), and `--meta` keeps columns beside them.
- `--prune` deletes the drawers of rows that the query no longer returns. It does nothing if the query
  returns no rows or some rows could not be read.

**Encrypted columns.** `--decrypt COLUMN=METHOD` decrypts a column before it is filed. The key comes from
`RUSTYPALACE_FIELD_KEY`, or from another variable or a file (`COLUMN=METHOD:env:NAME`,
`COLUMN=METHOD:file:PATH`), never from the command line. Values may be `bytea`, hexadecimal or base64.

| Method | Reads |
| --- | --- |
| `pgp` | What pgcrypto's `pgp_sym_encrypt` and `pgp_pub_encrypt` make. The key is the password, or a private key without a password. |
| `fernet` | Tokens of Python's `cryptography` package. |
| `aes-gcm` | AES-GCM with a 12-byte nonce in front, and the tag before or after the text. Also `nonce:tag:text`, as many Node.js programs write it. |
| `aes-cbc` | AES-CBC with PKCS#7 padding and the 16-byte IV in front, or `iv:text`. |

AES keys are 16, 24 or 32 bytes in hexadecimal or base64. The decryption happens in RustyPalace, so the
source database never sees the key. A row that cannot be decrypted is reported and skipped. **The palace
then holds the decrypted text**, so encrypt the palace too, or protect it like the source.

## Encrypt a palace

```sh
rustypalace init --encrypt
```

An encrypted palace keeps ciphertext in PostgreSQL (AES-256-GCM), and RustyPalace decrypts it on your
machine. `init` writes a new key to `~/.mempalace/keys`, unless `--palace-key-file` or
`RUSTYPALACE_PALACE_KEY` names one. **Without the key the palace is lost, so keep a copy.** Other machines
need the same key. Only a new palace can be encrypted, and servers that already had it open must be
restarted.

| Encrypted | Still readable in the database |
| --- | --- |
| The text of drawers, closets, summaries and earlier versions | Names of wings, rooms and halls, and the tunnels between them, which can name a person or topic |
| Vectors | Paths and names of source files, the ids of mined rows, and the versions of documents that miners sent |
| Names of people and things in drawers, facts and hallways | The verbs of facts, their dates, and which facts share a name |
| Bodies of messages and artifacts, and saved queries | Who sent messages to whom, their topics, all times and sizes |

It protects against someone who can read the database, its backups or its disk. It does not protect
against someone on your machine, or an MCP client with a key to your server. Plans that the reorganising
commands write to `~/.mempalace/plans` are not encrypted.

**Changes from outside.** Someone who can write to the database has no key, so RustyPalace refuses to read
text of theirs, a row that took the place of another, a drawer that was moved to another wing or room, and a
fact that was changed. An encrypted tally of the drawers, facts, messages, artifacts and earlier versions
shows when some were deleted, or replaced by older ones. Each machine also remembers the last tally that it
saw, in `~/.mempalace/keys`, and so notices when the whole database goes back in time. You get a warning in
the log, in the status and with search results. Servers check everything every hour, and so does
`mempalace_status`. Other commands check the drawers when they search.

```sh
rustypalace encryption check     # name the rows that cannot be read, and what is missing
rustypalace encryption accept    # take the palace as it is, for example after restoring a backup
rustypalace encryption upgrade   # for encrypted palaces made before this was added
```

A warning does not bring rows back, so keep backups. A machine that never opened the palace cannot tell that
it is shown an old copy. Tunnels and times of filing in the database's own columns are not covered, and
somebody who controls the server itself could change a fact while it is being written. Stop all other
programs that use the palace, and make a backup, before you upgrade it.

PostgreSQL cannot search what it cannot read, so the first search loads the vectors and hashes of the
words into memory, and later ones only load what changed. On 4 cores, with MiniLM-sized vectors:

| Drawers | Loading | Memory | Search |
| --- | --- | --- | --- |
| 10,000 | 0.2 s | 40 MB | 6 ms |
| 100,000 | 2.3 s | 250 MB | 50 ms |

Every command that searches loads the palace again, so use `mcp` or `serve` for a large one. Vector and
word indexes do not apply, and Python MemPalace cannot read an encrypted palace.

## Setup, source code and media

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

**Scanned PDFs** are read with text recognition, inside the program. Pages without text of their own
are drawn and read by two small models of
[PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR), which are downloaded once (31 MB) when the first
such page is found. They know 50 languages: English, Chinese, Japanese, and others with Latin letters,
such as Danish and German. Languages with Cyrillic, Greek or Arabic letters are not among them. Tilted,
sideways and upside-down pages and pages with columns work. On 4 CPU cores, 15 pages took 11 seconds
with ONNX Runtime (`engine install`) and 29 without. Pages that we printed and scanned by program came
out with almost no wrong letters. In 24 real forms from the [FUNSD](https://guillaumejaume.github.io/FUNSD/)
set, many of them old faxes and some filled in by hand, 92% of the words were found. Pictures on a page
that has text, and photos of pages (JPG, PNG), are not read. `--no-ocr` leaves scans out.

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
| `tunnels refresh` | Links all wings whose drawers mention the same names, [also in drawers that other programs sent](docs/tunnels.md). For a timer. |
| `tunnels propose` | Suggests links between wings that share people, files or ideas. |
| `tunnels prune` | Deletes links to wings that are gone, repeated ones and ones on empty words. |
| `hallways --rebuild` | Works out again which names go together in a wing. |
| `kg normalize` | Has a language model reword facts so that they share a few predicates. |
| `compress` | Stores a one-line summary beside each drawer, in the AAAK shorthand. |

Except for `compress`, `hallways` and `tunnels refresh`, nothing changes until you add `--yes`. The proposals are saved
as JSON files that you can edit first, in the format of Python MemPalace, under `~/.mempalace/plans`.
A move of drawers and closets is one transaction, so it happens fully or not at all, and mining a
changed file later leaves drawers where they were moved. Facts keep their history: a question about
an earlier date still finds the old wording. Summaries leave most of the text out, search does not
use them, and one is deleted when its drawer changes.

## Check, repair and back up

| Command | What it does |
|---|---|
| `check` | Looks for damage: in Chroma's database, vectors and word index, or in PostgreSQL's indexes. |
| `repair --yes` | Makes a backup, then repairs what `check` found. |
| `backup` | Copies the whole palace, vectors and facts included, and checks the copy. |
| `backup --scheduled` | The same for a timer. The ten newest stay, and those made by hand are never deleted. |
| `backup list`, `backup verify B` | Shows the backups, or checks one again. |
| `restore B` | Brings a palace back, here or under another name. |
| `export FOLDER` | Writes all drawers as Markdown, for reading. |

These work on both storages. [More about them](docs/upkeep.md), and about what a backup leaves out: keys,
above all.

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

With `rustypalace mcp --light`, or `/mcp/light` over HTTP, a model gets [three tools](#three-tools-in-place-of-all)
in place of all.

For a team, over HTTP. Clients send a key as a bearer token:

```sh
export RUSTYPALACE_API_KEY=...        # every tool
export RUSTYPALACE_READ_KEY=...       # only the tools that read
rustypalace serve --bind 0.0.0.0:8765 --allowed-host palace.example.com
```

`/mcp` speaks MCP, `POST /api/tools/{name}` runs one tool with a JSON body, and `/healthz` reports
health. The server refuses to listen beyond this machine without a key. HTTP callers cannot make it read its
own files unless you pass `--allow-files`.

Give the server a certificate, and it speaks HTTPS:

```sh
rustypalace serve --bind 0.0.0.0:8443 --allowed-host palace.example.com \
  --tls-cert cert.pem --tls-key key.pem --plain-bind 127.0.0.1:8765
```

`cert.pem` holds the certificate, and after it those between it and its authority. Clients have to use a name
that it covers, and that `--allowed-host` allows. When the files are replaced by a renewed certificate, the
server takes it up within a minute, without a restart. `--plain-bind` also opens plain HTTP to programs on
this machine, and to no other.

MCP revisions 2024-11-05 to 2026-07-28 work, both with and without the `initialize` handshake.
A client needs no session either, so a restart of the server disconnects nobody.

`GET /logstream/stream` sends new events of the logstream as server-sent events, to a client with either
key. It takes the filters of `mempalace_event_list`, such as `?stream=project/billing`, and goes on after
`since_event_id`, or the `Last-Event-ID` header, if one is given.

`/health`, or `/healthz`, needs no key and answers `{"status": "ok", "write_queue_depth": 0}`, or with status
503 if the storage cannot be reached. `write_queue_depth` is the number of calls that write and have not
ended, so a miner can slow down while it is high.

`/statusz` needs a key, and says since when the server runs, how it answered so far, which clients it saw
last, and what it holds in memory.

### Three tools in place of all

The descriptions of all tools take about 30 KB of a model's context. The light server has three tools that do
the same and take 8 KB: `palace_query` reads, `palace_exec` changes, and `palace_coordinate` works with other
agents. Each takes a command:

```text
FIND "token expiry" IN billing/auth SINCE 2026-01-01 LIMIT 5
KG Ana AS OF 2026-04-01
ADD IN billing/auth "Tokens last an hour" SOURCE auth.py
KG SUPERSEDE Ana -> works at: Acme => Initech AT 2026-09-01
EVENT INBOX to:ana
```

These are the commands of MemPalace's light server, and the tools' descriptions list them. What to do, and
the words that start a clause, are in capitals. Everything else is text, which `palace_query` searches for if
there is no command. Text with spaces goes in quotes, where `\"` is a quote mark. In place of a command, a
tool also takes the name of a full tool and its arguments, such as
`{"target": "search", "query": "token expiry", "wing": "billing"}`.

### For clients of Python MemPalace

All of its tools are here, under the same names. They take the same arguments, and a number or a switch may
come as text, such as `"5"` or `"true"`. Results use the same names for what both have, and leave out a few
details, such as the strength of a tunnel. These differences are meant:

- A call that fails is always marked as failed (`isError`), and says `success: false`.
- `mempalace_delete_by_source` without `dry_run` answers `success: false`, because nothing was deleted.
- `mempalace_mine` answers with counts, not with the text that the command line prints.
- `matched_via` in a search result says `vector`, `lexical` or both, where Python says `drawer`.
- An empty search is refused, and so is deleting a tunnel that is not there.

In the three light tools, these are meant too:

- Commands in lower case are text, and a command with words that it does not know is refused, not run without
  them.
- Text is kept as it is written. Python drops the colon of `TODO: call Ana`, and the apostrophe of `don't`.
- A wing is the one that is named. Python also takes `team_billing` for `billing` if no other ends like it.
- A call without a command has to say what to do. Python guesses it from the arguments.

Left out: `include_source_bytes` of `mempalace_get_drawer`, and `cli_compatible` and the code mode
(`query_task`) of `mempalace_search`.

### For programs that mine

| Tool | What it does |
| --- | --- |
| `mempalace_batch_upsert` | Files up to 1,000 drawers under your own ids: `{"drawers": [{"drawer_id", "wing", "room", "content", "source_file", "added_by", "extra_metadata"}]}`. A drawer with the same id is replaced. Text that did not change is not embedded again. A bad drawer is skipped and listed in `failed` as `{"index", "drawer_id", "error"}`, and `success` is then false. |
| `mempalace_replace_source` | Makes the drawers of one file those you give: `{"source_file", "drawers": [...]}`, up to 10,000, in the same form. Unchanged ones are not written, changed ones are updated, and the file's other drawers are deleted. If a drawer is bad, its old version stays. |
| `mempalace_get_by_source` | Every drawer of one `source_file`: `{"drawers": [{"id", "content", "metadata"}], "count"}`. |
| `mempalace_delete_by_source` | Deletes only with `dry_run: false`. Without `dry_run` it deletes nothing and answers `success: false`. |
| `mempalace_list_drawers` | Up to 1,000 drawers a page. A larger `limit` is an error. |

To read a large wing, start `mempalace_list_drawers` with `after: ""` and pass the `next_after` of each
answer to the next call, until it is null. These pages do not get slower the further you are, and leave out the total.

**Names of wings** are kept as you write them, such as `PaperPlanes`, `garden-notes` or
`wiki:~ann`. Filters ignore case and which separators a name has, and cover every spelling that is
stored: `harbor` also finds `Harbor`. A `~` does count. If no wing has the name, the answer has a
`note` that says so. `mine` still files folders under plain names, such as `my_app`. On the command line,
write `--wing=-kite-lab` for a name that starts with a hyphen.

## Use it on several machines

Machines share drawers by using one PostgreSQL server. If each has its own database, or its own palace
in Chroma, `serve` can still sync the logstream (events, tasks and patches that agents hand to each
other) between them, and with Python MemPalace. List the others in `peers.json` in the palace folder:

```json
{"peers": [{"name": "laptop", "url": "https://laptop.example:8765", "token_file": "laptop.key"}]}
```

Each server asks its peers for news every 15 seconds (`--sync-interval`). `rustypalace sync-peers`
does it once.

List every machine that writes events on every other one, if they can reach each other. A machine that is
listed speaks for itself: its events are taken from nobody else while it is there, and replace what
others sent in its name. For a machine that is not listed, or is away, the word of the peers that pass its
events on is all there is, unless it signs them. An event that cannot be read is left out and named in the
log, and does not stop the ones after it.

**Signed events.** Run `rustypalace sync-key` on a machine to print its public key, and add that to
`peers.json` on the others:

```json
{"peers": [], "keys": ["rep_b899fc0b5ba08d0a98772ca2ea7cead9:P36Zxp6ZPwtHnqrK/fc8EHMfEwNAK1Yk9FKHSTvZ2vU"]}
```

From then on they take that machine's events from any peer, also through Python MemPalace, and refuse
anything in its name that it did not sign. Compare the key over a channel you trust. Once `keys` is in use,
events that nothing vouches for are shown with `"unverified": true`: those of machines without a key, which
include all that run Python MemPalace, and those that arrived before the key was listed, until the machine
itself is reached again. The private key is kept in the PostgreSQL database, because all who share it are
one machine to the others, and beside your other keys for a palace in Chroma. So whoever can read an
unencrypted database can sign in its name.

## Choose how PostgreSQL is used

| Choice | Options |
| --- | --- |
| `--layout` | `per-palace`: one table each, as Python MemPalace does (default). `shared`: one table for all, with optional row-level security (`--rls`). `schema`: one schema each. |
| `pg index --kind` | `hnsw` or `ivfflat`. With no index, search compares every row, which is exact and fine for small palaces. |
| `pg index --precision` | `full`, `half` (16-bit floats) or `binary` (one bit per dimension, re-ranked with the full vectors). |
| `pg index --m`, `--ef-construction` | How thorough an `hnsw` index is (32 and 200). Lower values build faster and miss more. |
| `pg reindex` | Builds the vector indexes anew and cleans up deleted rows, without blocking writes. [When to run it](docs/scale.md#adding-and-deleting-many-drawers). |
| `pg wing-index` | Builds the index that pages through a large wing. Palaces that RustyPalace creates have it already. |
| `--lexical` | `fts` (full text), `trgm` (substrings), or `auto`, which picks trigrams for Chinese and Japanese. |
| `--fusion` | `weighted` or `rrf` (reciprocal rank fusion). |

Filters always run inside PostgreSQL. When an index returns too few rows, the search is repeated
without it, so a narrow filter does not lose results. `rustypalace --help` lists every setting.

[Large palaces](docs/scale.md) has figures for 10 million drawers, which index to choose,
how fast searches in one wing are, and how much memory PostgreSQL needs. With enough memory,
[`serve --in-memory`](docs/scale.md#all-vectors-in-memory) is the fastest way to search one, on either storage.

Row-level security only protects against roles that are neither superusers nor marked `BYPASSRLS`.

**TLS.** Remote connections to PostgreSQL check the server certificate; name a private authority with
`--pg-ca-file`. `sslmode=prefer` still falls back to plain text if the server has no TLS, so use
`sslmode=require` for remote servers. Connections to this machine skip TLS unless you set `sslmode`.

**Local sockets and passwords.** `host=/var/run/postgresql dbname=mempalace` connects over a local socket.
A password that the connection string leaves out is taken from `PGPASSWORD`.

## Share a database with Python MemPalace

This section is about PostgreSQL. For a palace in Chroma, see [its own page](docs/chroma.md).

The default layout uses the table names, columns, drawer ids and settings of MemPalace's pgvector
backend, so both programs can use one palace. Checked against the development version of MemPalace
from December 2026: both cut the same project, chat and diary files into drawers with the same ids and
text, and each skips what the other has filed. The one exception is a chat with quoted lines, which
RustyPalace marks (see "What it reads"). MemPalace 3.12.1 cuts chats a little differently.

- **Source code is cut differently** unless you pass `--plain-code`. Both programs can still read and
  search it. A file stays as it is until it changes, and then the program that mines it next decides
  how it is cut. Python skips some files that RustyPalace reads, such as Dockerfiles and notebooks.
- Text from office documents differs in details such as empty table cells.
- Both can use one palace with EmbeddingGemma: they take the same model file and make the same vectors.
  Python has to be told with `MEMPALACE_EMBEDDING_MODEL=embeddinggemma`. RustyPalace leaves a note in the
  palace folder by which Python refuses another model.
- The knowledge graph, tunnels, hallways and logstream are separate. Python keeps them in local
  files; RustyPalace keeps them in the `rustypalace` schema. `rustypalace import` copies what is in the
  files.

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

- Storage other than PostgreSQL and Chroma. Palaces in SQLite, Qdrant and Milvus can be
  [imported](docs/switching.md), but not used in place
- `hallways --prune-spellings`, because two spellings of one name are never stored here, and
  `kg import-legacy`, which copies facts between SQLite files
- The background daemon, and changing the model that a palace in Chroma has noted (`palace set-embedder`)

## Development

```sh
RUSTYPALACE_TEST_DSN=postgresql://palace:palace@localhost/mempalace cargo test
RUSTYPALACE_TEST_STORAGE=chroma cargo test      # the same tests on palaces in Chroma
```

Without either variable the tests that need a palace of their own are skipped. They leave their tables
behind, so use a throwaway database. The role must be able to create extensions, databases and roles.

## Credits

MIT licensed. The design, tool names and storage format come from MemPalace. The choice of layouts
and search methods was informed by its open pull requests and by
[mempalace-postgres](https://github.com/malakhov-dmitrii/mempalace-postgres) and
[mempalace-server](https://github.com/sefodo26/mempalace-server).
Chroma's index is written in the form of [its own library](https://github.com/chroma-core/hnswlib) (Apache 2.0), which
the tests read it with.
Scanned pages are drawn by [hayro](https://github.com/LaurenzV/hayro) and read by the models of
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (both Apache 2.0).
Code is parsed with [Tree-sitter](https://tree-sitter.github.io) grammars. The spelling word list
comes from [SymSpell](https://github.com/wolfgarbe/SymSpell) (MIT, Wolf Garbe).

RustyPalace is not an official MemPalace project.
