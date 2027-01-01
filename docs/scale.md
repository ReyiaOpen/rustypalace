# Large palaces

How RustyPalace does with 10 million drawers in PostgreSQL, and how to set it up for that many.

## 10 million drawers

26 GB of made-up drawers in 1,600 wings. The largest wing has 1,482,846 drawers and most have a few
thousand, as in a palace that has grown for years.

| | Time |
| --- | --- |
| Wings and rooms with their counts (`mempalace_get_taxonomy`) | 30 ms |
| First 1,000 drawers of the largest wing, with the total | 77 ms |
| Each next 1,000, with `after` | 57 ms |
| The same in a wing of 192,102 drawers, read from disk | 5.6 s, then 0.9 s |
| 1,000 drawers from position 100,000, with `offset` | 17 s |
| All drawers of one file (`mempalace_get_by_source`) | 3 ms |
| Search by words, with a rare one among them | 2 ms |
| Search by words that are in millions of drawers | 0.4 to 0.6 s |

- **Page with `after`, not `offset`.** `offset` reads all that it skips.
- **Counts are kept by triggers**, so what Python MemPalace writes is counted too. A palace from an
  earlier version is counted once, when the server starts. That took 13 seconds here.
- **Very common words are not ranked against every drawer.** When a word is in so many that this would
  take long, the best of a part of them are shown. With a rarer word beside it, the drawers with the
  rare word come first.
- **Palaces from an earlier version, or from Python MemPalace**, need `rustypalace pg wing-index` once.
  It does not block writing.

## Which vector index

With no index, a search by meaning compares every drawer, so a large palace needs one. An index can
miss some of the closest drawers. This is how many of the 10 closest it found with 1 million drawers,
in 60 searches:

| `pg index` | Time to build | Size | `--ef-search 40` | `100` (default) | `400` |
| --- | --- | --- | --- | --- | --- |
| `--m 16 --ef-construction 64`, the defaults of pgvector | 5 min | 1.9 GB | 93% | 97% | 99.7% |
| `--m 32 --ef-construction 200`, the defaults here | 31 min | 2.0 GB | 98% | 99.5% | 100% |

A search took 10 ms, 16 ms and 67 ms with the index from the second row, without the time that a model
needs for the question. `--exact` compares every drawer, so you can check your own palace against it.

With 10 million drawers, a full index needs more memory to build than this machine had. `pg index
--precision binary --m 16 --ef-construction 100` keeps one bit per dimension and compares the best
candidates by their full vectors. It took 36 minutes to build with `maintenance_work_mem` at 7 GB, has
3.3 GB, and found 98% of the 10 closest drawers in 46 ms.

## Searching in one wing

How many drawers the wing has, or the room if the search names one too, decides how a search by meaning
finds the closest ones:

| Drawers | How they are searched |
| --- | --- |
| Up to 10,000 | All are compared, so none is missed |
| Up to 250,000 | All are compared, on several cores |
| More | With the vector index, which looks further than in a search of the whole palace |

This is how 120 searches in wings did, and 24 in the whole palace, with 8.4 million drawers in 1,600 wings
and a `binary` index. The times leave out what a model needs for the question. The last column is how
many of the 5 closest drawers were found.

| Drawers in the wing | Searches | Median | 95th percentile | Slowest | Found |
| --- | --- | --- | --- | --- | --- |
| under 10,000 | 48 | 8 ms | 30 ms | 34 ms | 100% |
| 10,000 to 100,000 | 24 | 57 ms | 178 ms | 202 ms | 100% |
| 100,000 to 250,000 | 21 | 335 ms | 566 ms | 588 ms | 100% |
| 600,000 to 1.26 million, with the index | 27 | 81 ms | 131 ms | 145 ms | 83% |
| All wings | 120 | 42 ms | 398 ms | 588 ms | 96% |
| The whole palace | 24 | 22 ms | 35 ms | 38 ms | 53% |

- **Why 250,000.** In wings of 100,000 to 250,000 drawers the index took at most 351 ms, but found only 55%
  of the closest drawers. Most of what it comes across there is in other wings.
- **Why RustyPalace decides, and not PostgreSQL.** PostgreSQL cannot tell how many drawers a wing has from
  a filter on `metadata`. It expected 840 in a wing of 118,348, and read all of it on one core. Before, the
  slowest of these searches took 682 ms, and 78% of the closest drawers were found.
- **It needs the counts that the triggers keep.** Without them, as when the role may not create triggers,
  PostgreSQL decides. It also does so in a wing above 250,000 when the search names a file or dates as well.
- **`max_parallel_workers_per_gather` sets how many cores one search may use.** PostgreSQL's default of 2 adds
  two to the first, and was used here. When no cores are free, the search runs on one. Wings of 100,000
  to 250,000 drawers then took up to 0.8 seconds.
- **`--ef-search` does not change a search in a larger wing**, which always uses 1,000, the most that
  pgvector allows. `--exact` compares all drawers, also there.
- **The first searches after PostgreSQL starts are slow**, because the drawers are read from the disk. The
  median was 236 ms, and the slowest took 4.7 s.
- **The index finds less here than in the table above**, probably because these made-up vectors form
  groups that hardly touch. Compare some searches with and without `--exact` to see how it does with yours.

## How much memory

RustyPalace itself needs little: 35 MB with 8.4 million drawers, and the model if it runs in the program.
The palace is on the disk, and searches are fast when PostgreSQL's server has it in free memory. These are
its parts with 8.4 million drawers, vectors of 384 dimensions and a `binary` index:

| Part | Size | Read by |
| --- | --- | --- |
| The index for searches by meaning | 2.8 GB | Searches of the whole palace and of wings above 250,000 drawers |
| Texts and metadata | 7.6 GB | Every search |
| Other indexes | 1.1 GB | Every search |
| Vectors | 13 GB | Every search, most of all in wings of up to 250,000 drawers |

The same searches with less and less memory for PostgreSQL and its files. The questions were new ones, after
240 others:

| Memory | In a wing: median | 95th percentile | In the whole palace: median |
| --- | --- | --- | --- |
| 4 GB | 311 ms | 2.3 s | 349 ms |
| 6 GB | 278 ms | 1.6 s | 260 ms |
| 8 GB | 205 ms | 950 ms | 125 ms |
| 14 GB | 116 ms | 503 ms | 54 ms |
| 14 GB, the same questions again, so that all they need is in memory | 47 ms | 445 ms | 24 ms |

- **Best: all of it in memory.** `table_bytes` in `rustypalace pg status` is the size of everything, 24 GB
  here. A server with 32 GB for PostgreSQL has room for that.
- **At least: everything but the vectors**, 11.5 GB here. Then 16 GB are enough.
- **Longer vectors need more.** Each dimension takes 4 bytes for each drawer, so 768 dimensions make this
  palace about 13 GB larger. A `full` index has the vectors too: 2 GB for each million drawers
  with 384 dimensions, in place of 0.3 GB with `binary`.

Settings for a server with 32 GB that does little else:

```
shared_buffers = 4GB
effective_cache_size = 24GB
max_parallel_workers_per_gather = 2
```

- **Do not give most of the memory to `shared_buffers`.** What is in there is often in the system's file
  cache as well. With 14 GB in all, new questions in a wing took 166 ms with 4 GB, and 118 ms with 1.5 GB.
  The values for 32 GB follow from that, and were not measured.
- **`maintenance_work_mem` only matters while an index is built.** For that, 7 GB were enough for a `binary`
  index. Set it back afterwards.
- **After a restart, `rustypalace serve` loads the palace** in the background, as far as `effective_cache_size`
  says that there is room: the indexes, then texts and metadata, then the vectors. That needs PostgreSQL's
  extension `pg_prewarm`. Everything but the vectors, 11.3 GB, took 19 seconds here. First searches in a wing
  then took 215 ms at the median, and not 298 ms. `--no-warm-up` turns it off.

## All vectors in memory

```sh
rustypalace serve --in-memory
```

holds every vector in the server's own memory at full precision, and searches there. It works with PostgreSQL
and with Chroma. The same searches as above, with 8.4 million drawers:

| | Median | 95th percentile | Slowest | Found |
| --- | --- | --- | --- | --- |
| In a wing, by PostgreSQL | 42 ms | 398 ms | 588 ms | 96% |
| In a wing, `--in-memory` | 32 ms | 42 ms | 52 ms | 100% |
| The whole palace, by PostgreSQL | 22 ms | 35 ms | 38 ms | 53% |
| The whole palace, `--in-memory` | 42 ms | 47 ms | 49 ms | 100% |

- **How it searches.** It compares one bit for each dimension with every drawer that the search is about, and
  then the 20,000 closest of them at full precision. With `--exact` it compares all at full precision.
  The 5 closest were always among the first 2,000 by their bits here, and among the first 245 in a test with 9,263
  pieces of real code and the model `minilm`.
- **How much memory.** 1.5 GB for each million drawers with 384 dimensions, and 3 GB with 768 (derived).
  8.4 million drawers took 12.8 GB. It grows in small blocks, so it never needs room for a second copy.
- **When memory gets short, it gives some back.** A tenth of the machine's memory, or of the limit of the
  container, stays free for other programs. `--keep-free GB` sets another size. Blocks of vectors then go, and
  the storage compares the few of their drawers that come into question. They return when there is room. What
  goes, the system gets back at once. The ids and one bit for each dimension stay. While
  another program took 5 GB within 8 seconds, the server went from 12 to 7 GB, and searches in a wing took
  129 ms at the median and 275 ms at most.
- **It is ready soon.** 8.4 million drawers took 45 seconds when PostgreSQL's files were in memory. Until
  then the storage answers, as it does for searches that name a file or dates.
- **Changes show at once, whoever makes them.** Before each search it takes in what was written since the last
  one. In PostgreSQL, triggers note the ids of changed drawers while such a server runs, and the role must be
  allowed to create them. Every drawer that is found is read from the storage before it is shown.
- **Only `serve` does this.** Run one server for all clients, because each would hold a copy of its own.
- **Chroma gains more.** See [very large palaces in Chroma](chroma.md#very-large-palaces).
- **PostgreSQL still needs its memory for texts and metadata**, but no longer for the vectors.
- `/statusz` shows under `in_memory` how many drawers are held, and how much of their vectors.

## Adding and deleting many drawers

- **Load first, build the index afterwards.** Adding to an `hnsw` index is slow: about 25 ms for each
  drawer with the index from the second row, or 100 drawers a second from four clients at once.
  `pg index` does not block writing.
- **Deleting is quick.** 20,000 calls of `mempalace_delete_by_source`, four at a time, took 27 seconds.
  After a quarter of the drawers was deleted, searches still found 99% of the 10 closest.
- **Replace files instead of deleting and filing them again.** `mempalace_replace_source` does not
  write drawers that did not change, so they leave nothing to clean up. That works only if their
  metadata stays the same too, so do not put the time of the run into `extra_metadata`.
- **After deleting or changing a large share, run `rustypalace pg reindex`.** It builds the index anew
  and then has PostgreSQL clean up the table (`VACUUM`), without blocking writes. It needs room on the disk
  for a second index. `VACUUM` alone repairs the old index drawer by drawer. With 200,000 drawers of which
  10% were deleted, `pg reindex` took one minute, and `VACUUM` alone had not finished after 200 seconds.
- **`dead_rows` in `mempalace_status` says when.** It is PostgreSQL's estimate of the rows still to be
  cleaned up. Unless you change `autovacuum_vacuum_scale_factor`, PostgreSQL starts the slow cleaning by
  itself when they are 20% of the table, so run `pg reindex` before that, at a quiet time.
- The counts were the same as the number of drawers in the table after each of these steps.

## How it was measured

On 31 December 2026, on a cloud machine with 4 cores of an Intel Xeon at 2.10 GHz and 15 GB of memory,
with PostgreSQL 16 and pgvector 0.8.1 on the same machine. `shared_buffers` was 1.5 GB, and `fsync` and
`synchronous_commit` were off, so writing is slower on a server that must not lose data. The texts are
random words that are as frequent as in English. The vectors have 384 dimensions and are made up too:
each lies near one of 20,000 topics. Real texts can be easier or harder to tell apart, so check with
`--exact` before you rely on the percentages.

The searches in one wing, and those with less memory, were measured on 1 January 2027 in the same way, on
a processor at 2.30 GHz. Those with `--in-memory` too, with `shared_buffers` at 256 MB so that the server
had room for all vectors.
