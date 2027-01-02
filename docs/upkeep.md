# Check, repair and back up a palace

```sh
rustypalace check                  # looks for damage, and changes nothing
rustypalace repair                 # says what it would repair
rustypalace repair --yes           # makes a backup, then repairs
rustypalace backup                 # copies the whole palace
rustypalace backup list
rustypalace restore BACKUP         # brings a palace back
```

All of them work on both storages, and answer in JSON. `check`, `backup verify` and `repair` end with
an error when something is still wrong, so a timer can tell you.

## Backups

A backup is a folder with everything that is needed to have the palace back: drawers and closets with
their vectors, facts, tunnels, hallways, messages and earlier texts. Nothing has to be embedded again.
It is read again after it was written and compared with a list of checksums. Only then does it get its
name, so a folder that looks like a backup is a whole one.

- **Where.** In `backups` beside the palace folder, such as `~/.mempalace/backups/palace`. Change that with
  `--backup-dir` or `RUSTYPALACE_BACKUP_DIR`, or name a folder for one backup with `--to`. A backup on
  the same disk does not help when that disk fails, so copy it to another machine.
- **Every night**, with a line for `cron`:

  ```
  0 3 * * *  rustypalace backup --scheduled
  ```

  The ten newest automatic backups stay (`--max-backups`, 0 keeps all). Those that you make by hand are
  never deleted. If the palace is damaged, its backups are counted apart, so they never push out the good
  ones.
- **While the palace is in use.** In PostgreSQL nobody has to wait: the backup shows the palace as it was
  at one moment. In Chroma other programs can read, but not write until the files are copied. A backup
  waits ten seconds for a program that is mining, and then gives up.
- **Bringing one back.** `restore` checks the backup first. It refuses a palace that holds something
  until you add `--force`, and then makes a backup of that as well. In PostgreSQL it all happens in one
  transaction. Name another `--palace` or `--dsn` to make a copy. Start programs that use the palace again
  afterwards.

What a backup does not have:

- **Keys.** An [encrypted palace](../README.md#encrypt-a-palace) stays encrypted in its backup, and is of
  no use without the key, so keep that somewhere else. It can only be brought back under its own name.
  Then run `rustypalace encryption accept`, because an older state looks like tampering.
- **The name of this machine for [syncing](../README.md#use-it-on-several-machines), and the list of the
  other machines** (`peers.json`). Two palaces with one name would lose messages, so a palace that is
  brought back gets a new name. Give the others its new `sync-key`.
- **Other palaces.** In Chroma, all palaces in one folder share the files with tunnels and hallways.
  Those of the backup are added to them, and nothing is taken out.
- **PostgreSQL itself.** To save a whole database with its roles and settings, use `pg_dump` or the backups
  of your provider.

A backup from Chroma comes back in Chroma, and one from PostgreSQL in PostgreSQL. To move from Chroma to
PostgreSQL, [import](switching.md) the folder `palace` in the backup.

## Damage in Chroma

Chroma keeps drawers in a database, and their vectors in files beside it. When those files are lost or
damaged, Chroma starts new ones without a word, and every drawer from before is missing from searches by
meaning. RustyPalace says so in the `warnings` of `search` and `status` and in its log, finds such drawers
by their words as long as that lasts, and does not start new files over the old ones.

| What `check` finds | What `repair --yes` does |
| --- | --- |
| The vector index is damaged, incomplete, or gone | Takes the vectors that are left in its files and in Chroma's queue, and embeds only the other drawers again |
| A file of the index has grown far too large, a fault of older versions of Chroma | Writes the index again |
| The number of the last write is wrong, so writes were passed over | Carries them out |
| The index of words is damaged or incomplete | Makes it again from the texts |
| The database is damaged | Makes its indexes again. If that is not enough, takes every row that can still be read into a new database, and says how many drawers are lost |
| The file with facts, messages or hallways is damaged | The same |
| Texts are UTF-16 that was read in the wrong encoding | Reads them again, and makes new vectors for them. [More about that](#garbled-text) |

- `repair` makes a backup first, unless you add `--no-backup`. When a database is damaged, look at your
  older backups before you repair: they may have what the repair cannot save.
- If you stop it halfway, run it again. It goes on with what is left.
- Embedding is the slow part, at about the speed of mining. All else takes seconds: on 4 CPU cores, an
  index of 7,500 drawers with a damaged header was back in 3 s.
- If nothing is wrong, `repair --yes` updates Chroma's vector index when 1,000 writes or more wait for it.
  Do that before MemPalace uses a large palace again, because it turns search by meaning off when too many
  wait.
- `--rebuild` makes the vector indexes again even when they look right. Chroma keeps the vectors of
  deleted drawers in its files and in memory. New drawers that RustyPalace files take their places, so
  the index does not grow while drawers come and go. MemPalace does not do that. `check` says when there
  are many, and `--rebuild` removes them at once: an index of 163,000 drawers took half a minute.
- `check` reads all of Chroma's database, so it takes a while on a very large palace. MemPalace may write
  meanwhile. While it writes its index, the files look damaged, so `check` waits until they are quiet.
- MemPalace can use the palace afterwards. Close it during a repair.

This was tried with a palace of 7,505 real drawers that was damaged in ten ways. After nine of the
repairs, five searches found the same 50 drawers as before the damage. In one of these nine, pages of the
database had been overwritten, and 14 drawers had lost their wing or room. The tenth had lost the end of its
database, and a third of its drawers with it. MemPalace could use all ten afterwards.

**Full disks.** Less than 1 GB of free space stops new drawers, new index files and backups, before
anything is written. Deleting still works. `--min-free-disk-mb` changes the limit, and 0 turns it off. In
PostgreSQL it only applies to backups, because the server may have another disk.

**Older versions of Chroma** wrote files that RustyPalace does not write to. Copy such a palace into a new
one. The old one is only read:

```sh
rustypalace import ~/.mempalace/palace --storage chroma --palace ~/.mempalace/new
```

## Upkeep in PostgreSQL

PostgreSQL looks after its own files, so there is less to do. `check` reports pages with wrong checksums,
index builds that were stopped, encrypted rows that were changed from outside, and [garbled
text](#garbled-text). `repair --yes` builds those indexes again, without keeping others from the table, and
puts the text right. An index that is still being built is no problem, and `repair` leaves it alone. `check`
also notes when an index would help, or when `rustypalace pg analyze` would: it counts the rows again, so
that PostgreSQL plans searches well. Autovacuum does this too, but later. After many drawers were deleted or
changed, it suggests [`rustypalace pg reindex`](scale.md#adding-and-deleting-many-drawers).

## Garbled text

UTF-16 has two bytes for most letters. A program that reads such a file as if every byte were a letter
leaves a null byte after each one, or a `�` in its place. No search for words finds that text, and a search
by meaning hardly does. `check` counts such drawers in both storages, and `repair --yes` reads their text
again, and makes new vectors and index entries. Their ids, wings and other fields stay, and
`source_encoding` is set to `utf-16`, so that they can be found.

- Correct the program that filed them first, or the next run brings them back.
- Only the garbled part of a text is changed, and not a title in front of it, for example. Text that has
  null bytes for another reason, or that lost its accented letters (`caf�`), stays as it is. So does garbled
  Japanese and Chinese text in which null bytes are too rare to be sure.
- In Chroma, text with null bytes makes the index of words look damaged, although nothing is lost: when
  Chroma fills the index it stops at the first null byte of a text, and newer versions of SQLite expect the
  rest as well. `repair` makes the index again before it changes the texts.

## Export

```sh
rustypalace export ~/palace-as-text
```

This writes every drawer as Markdown, with a folder for each wing, a file for each room and an
`index.md`. It is for reading, searching with other tools or keeping in Git. It has no vectors, facts or
tunnels, so it is no backup. A second export into the same folder replaces the first.
