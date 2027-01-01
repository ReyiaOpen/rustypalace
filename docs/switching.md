# Switch from MemPalace

`rustypalace import` moves a palace of Python MemPalace into PostgreSQL. Nothing is mined again, and
the old palace is only read, so you can go back to it.

If your palace is in Chroma and works well there, you do not have to move it: RustyPalace can
[use it where it is](chroma.md).

1. Stop MemPalace: close the programs that use it, and run `mempalace daemon stop` if you use its
   daemon.
2. Import the palace. Without a folder this takes `~/.mempalace/palace`:

   ```sh
   export MEMPALACE_PGVECTOR_DSN=postgresql://palace:palace@localhost/mempalace
   rustypalace import --dry-run      # counts what is there
   rustypalace import
   ```

3. Give your client the new server, and take out the old one. For Claude Code:

   ```sh
   claude mcp remove mempalace
   claude mcp add rustypalace -- rustypalace mcp
   rustypalace hook install --harness claude-code
   ```

   The tools have the same names. Also take the hooks of MemPalace out of the client's settings, or
   every session is saved twice.

From then on, mine the same folders with `rustypalace mine`. It skips the files that the old palace has
already filed and that have not changed.

## What can be imported

| MemPalace backend | Read from |
| --- | --- |
| `chroma` (its default) | `chroma.sqlite3` and the index folders beside it. Also palaces that Chroma 0.6 wrote. |
| `sqlite_exact`, `rust_exact` | `sqlite_exact.sqlite3` |
| `qdrant` | The server named in the palace folder |
| `milvus` | The server or Zilliz Cloud address named in the palace folder, or Milvus Lite's `milvus.db` folder |
| `pgvector` | Nothing to move: RustyPalace uses the same tables. `import` fetches what is kept in files. |

The format is recognised by the files in the folder. Servers get the key in
`MEMPALACE_QDRANT_API_KEY` or `MEMPALACE_MILVUS_TOKEN`, or in `RUSTYPALACE_IMPORT_KEY`. `--url` is for a
server that has moved.

- **Drawers** and closets keep their ids, text, metadata and times. So do pictures and sounds, and the
  summaries of `compress`.
- **Vectors** are kept if they come from the model of the new palace. The import makes a few of them
  again and compares, because a name alone can be wrong. Otherwise, or if Chroma's index files are
  damaged, it makes new ones from the text.
- **Facts**, with their history, come from `knowledge_graph.sqlite3`. Old versions kept that file
  beside the palace; name it with `--facts` if it is not found.
- **Tunnels** come from `tunnels.json`, beside the palace folder. You get a warning if that file is not
  there, has no tunnels, or has none between two wings of this palace. `--dry-run` cannot tell the last.
- **Messages** in the logstream and the earlier texts of drawers come along too. Hallways are worked out
  again.

## Choose the new palace

A new palace gets the model the old one had. Pick another, or encrypt the palace, while importing:

```sh
rustypalace import ~/.mempalace/palace --palace ~/.mempalace/new --embedder gemma
rustypalace import ~/.mempalace/palace --palace ~/.mempalace/secret --encrypt
```

If the vectors came from a model on a server, name it with `--embedder http`, `--embed-url` and
`--embed-model`, or pick `minilm` or `gemma` to make new ones.

## Good to know

- Run the import again if it was stopped. What is here already is left alone, and only the rest is
  added. That also brings back a drawer you have deleted here in the meantime. `--replace` takes the
  old palace's version of every drawer.
- Both programs can stay in use, but they do not follow each other: what MemPalace files later is only
  here after another import. If both should work on one palace, use MemPalace's `pgvector` backend. See
  [Share a database with Python MemPalace](../README.md#share-a-database-with-python-mempalace).
- MemPalace's `config.json` is not read. The environment variables it knows work here too, such as
  `MEMPALACE_PALACE_PATH`. The files of people and projects in `~/.mempalace`, and the `mempalace.yaml` in
  each project, are used by both.
- If the new palace has the folder of an old one in Chroma, the import leaves a note there
  (`rustypalace.json`), so that the folder's name stands for the palace in PostgreSQL from then on. To use
  the old one, add `--storage chroma`.
- Palaces in SQLite, Qdrant and Milvus can only be imported, not used in place.
- With `--storage chroma` and another `--palace`, the new palace is in Chroma. Facts, messages and earlier
  texts are then copied as files, but not over those that the new palace has already.

Every format was tested with a palace that MemPalace itself filled (December 2026), with Qdrant 1.17,
Milvus 2.6 and Milvus Lite 3.2. Every drawer, its metadata and its vector were compared with what
MemPalace reads. Zilliz Cloud has not been tried.
