# Use a palace in Chroma

Python MemPalace keeps a palace in Chroma unless it is told otherwise. RustyPalace can work on such a
palace where it is: no PostgreSQL, no import, and MemPalace can go on using it.

```sh
export MEMPALACE_PALACE_PATH=~/.mempalace/palace      # this is the default
rustypalace status
rustypalace search "why did we choose this database"
rustypalace mine ~/code/my-project
claude mcp add rustypalace -- rustypalace mcp
```

RustyPalace uses Chroma when the palace folder holds a Chroma palace and no address of a PostgreSQL
server is given. If `MEMPALACE_PGVECTOR_DSN` is set, add `--storage chroma`, or set
`RUSTYPALACE_STORAGE=chroma`. This also makes a new palace in Chroma:

```sh
rustypalace init --storage chroma --palace ~/.mempalace/notes
```

## Chroma or PostgreSQL

| | Chroma | PostgreSQL |
| --- | --- | --- |
| Needs | Nothing: a folder with files | A server with pgvector |
| Writers | One program at a time. Reading always works. | Many at once, from several machines |
| Share with Python MemPalace | Everything | Drawers and closets, with its `pgvector` backend |
| Encryption, row-level security, choice of indexes | No | Yes |
| `mine-query` | Yes. The rows still come from PostgreSQL. | Yes |

Keep a palace in Chroma if it is on one machine and works well there. To move it later, run
`rustypalace import --dsn ADDRESS`, see [Switch from MemPalace](switching.md).

## Both programs on one palace

Everything is stored the way MemPalace stores it: drawers and closets in `chroma.sqlite3`, vectors in
Chroma's index files, and facts, tunnels, hallways, messages and earlier texts in the files beside
them. What one program writes, the other finds in its next search.

- Both take the same locks. While one mines, the other can read but not write. RustyPalace waits up
  to ten seconds for its turn and then says which program has it. MemPalace does not wait.
- Two servers for the same client are not needed. Take MemPalace's out, or every tool is there twice.
- Both must use the same embedding model. RustyPalace checks a few stored vectors before its first
  search, and refuses the palace if they come from another model.
- RustyPalace adds one file of its own, `rustypalace.json`, with a few settings.
- **Source code is cut differently** unless you pass `--plain-code`. Both programs can still read and
  search it.

## Very large palaces

Measured with a palace of 500,000 drawers (4 GB on disk) of made-up text, on 4 CPU cores with 15 GB of
memory. Both programs ran as MCP servers, one after the other. MemPalace was its development version
3.13.0, set to use all cores.

| | RustyPalace | MemPalace |
| --- | --- | --- |
| First `status` after the start | 2.1 s | 5.9 s |
| First search | 0.7 s | 6.0 s |
| Search | 24 ms | 55 ms |
| Search in a wing of 12,700 drawers | 169 ms | 232 ms |
| Search in a room of 55,000 drawers | 325 ms | 467 ms |
| Search by words only, with common words | 213 ms | |
| List the wings and rooms, first | about 2 s | 1.6 s |
| List them again | 2 ms | 1 ms |
| List drawers, newest first | 82 ms | 19 s |
| Check for a duplicate | 22 ms | 141 ms |
| Add a drawer | 19 ms | 2.3 s |
| Search right after adding one | 25 ms | 177 ms |
| Walk the rooms (`mempalace_traverse`) | 3.1 s | 2.2 s |
| Memory of the program | 0.3 to 0.6 GB | 0.7 to 1.9 GB |

Filing is about 830 drawers a second plus the time to embed them, which is most of the time with a
local model. Mining two changed files into this palace took just over 2 s.

- **These times hold when the files are in the system's memory.** After a restart, or when other
  programs need the memory, the first searches read from the disk. On the slow disk of the test machine
  they took up to 15 s, and one walk through all rooms took two minutes. An SSD and as much free memory
  as the folder is large help most.
- Search in the whole palace follows Chroma's graph, which can miss a drawer. Compared with checking
  every vector, it found 99.7% of the ten closest drawers. `--ef-search` sets how widely it looks, and
  `--exact` checks every vector.
- **[`rustypalace serve --in-memory`](scale.md#all-vectors-in-memory) is faster and misses less.** It holds all
  vectors in the server's memory, also those that MemPalace files meanwhile. With 300,000 drawers on the same
  kind of machine it was ready after 2 seconds, and this is how 60 searches each did. The last column is how
  many of the 5 closest drawers were found in the whole palace:

  | | Whole palace | Wing of 45,000 drawers | Slowest | Found |
  | --- | --- | --- | --- | --- |
  | `serve` | 16 ms | 104 ms | 251 ms | 92% |
  | `serve --in-memory` | 8 ms | 12 ms | 15 ms | 99% |

- **`status` stays quick while drawers are filed.** RustyPalace counts the drawers of each wing and room once,
  and then changes the counts with each write. They are in `.mempalace/rustypalace-counts.sqlite3`, and Chroma's
  own files have nothing new in them. With 8.4 million drawers the first count took one minute, in small
  parts between which others can write. With 3 million, `status` then took 26 ms (median) while one program filed
  drawers all the time. It counts again after MemPalace has written, and you can delete the file at any time
  while no RustyPalace is running.
- **Writes and searches go on while the vector index is updated.** An update copies all files of the index
  and then adds the new vectors in that copy. So a server does it on the side, and not before 1,000 writes
  wait, or 1% of the palace if that is more, and 100,000 at most. Searches find the waiting ones too. In a
  palace of 1 million drawers the longest wait for a write during an update was 0.7 s, where it had been 19 s. Programs other than
  that server wait until the update is done. If the server is stopped halfway, the old index stays, and a
  later write updates it.
- **An update needs little memory.** The server reads and writes the files where they are, and holds only the
  list of ids. With 1 million drawers its own memory was 0.3 GB at most, where it had been 2.6 GB with Chroma's
  library, and 1.9 instead of 4.2 GB with `--in-memory`. Linux also keeps the files themselves in memory while
  there is room, and tools such as `top` count that as the server's (`RssFile`). It gives that memory back when
  programs need it. Limited to 1.2 GB in all, less than the files have, an update took 28 s and not 3. Chroma
  finds the same share of drawers as in an index that its own library has written.
- **The next page of a large wing takes as long as that of a small one.** With 8.4 million drawers, the first
  page of a wing of 718,000 took 1.8 s, and 1,000 more with `after` took 0.06 s.
- **Drawers are looked up by their file or wing directly.** To find the 20 drawers of one file among 8.4 million
  takes under 1 ms in the database.
- PostgreSQL is the better place when several programs write at once, or when you want to choose the
  index.

## Limits

- Chroma's files must have the format of Chroma 1.5, which MemPalace uses now. A palace that an older
  version wrote is refused. [Copy it into a new one](upkeep.md#damage-in-chroma), which takes seconds.
- To change the model or to encrypt the contents, import the palace into PostgreSQL.
- The `pg` commands and the options `--layout`, `--rls`, `--lexical` and `--pg-ca-file` do not apply.
- Do not put the folder on a network drive or in a synced folder. Chroma's database, like any in
  SQLite, needs file locks that work.
- Make a [backup](upkeep.md) before the first use, as with any tool that is new to your data:
  `rustypalace backup`. `rustypalace check` tells whether the palace is in order.

This was tested with MemPalace 3.13 and Chroma 1.5.9 on Linux: both programs mined, edited, deleted and
searched in one palace, in turn and at the same moment, and Chroma's own reader then found every drawer
and every vector.
