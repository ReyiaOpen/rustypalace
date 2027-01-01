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

A search by meaning in a wing or room of up to 250,000 drawers compares all of them, so it misses none.
From 10,000 drawers on, PostgreSQL uses several cores for that, as many as `max_parallel_workers_per_gather`
allows. In a larger wing the search uses the vector index, and looks further in it than a search of the
whole palace. All this depends on the counts that the triggers keep. Without them, PostgreSQL decides, and
it can read a wing of any size.

With 8.4 million drawers in 1,600 wings and a `binary` index, 120 searches in wings of all sizes and 24
in the whole palace took this long, without the time that a model needs for the question:

| | Median | 95th percentile | Slowest |
| --- | --- | --- | --- |
| In a wing | 42 ms | 398 ms | 588 ms |
| In a wing of 100,000 to 250,000 drawers | 335 ms | 566 ms | 588 ms |
| In a wing, right after PostgreSQL started | 236 ms | 2.1 s | 4.7 s |
| In the whole palace | 22 ms | 35 ms | 38 ms |

In wings they found 96% of the 5 closest drawers, and in the whole palace 53%. That is worse than in the
table above, probably because these made-up vectors form groups that hardly touch. `--exact` shows how
the index does with yours.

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

The searches in one wing were measured on 1 January 2027 in the same way, on a processor at 2.30 GHz.
