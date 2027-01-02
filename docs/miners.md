# Write your own miner

A miner is any program that prints one line of JSON for each document. It only fetches: from a wiki, a
ticket system, a chat, a code host. RustyPalace does the rest. It cuts the text, makes the ids, finds the
names, embeds only what changed, removes what is gone and remembers how far the miner got.

```sh
rustypalace mine-from wiki -- my-wiki-miner --space DOCS
```

`wiki` is the name of the miner, and what follows `--` is the program with its arguments. Without a
program, the lines come from standard input: `my-wiki-miner | rustypalace mine-from wiki`. It works the same
on PostgreSQL and on Chroma.

A whole miner in Python:

```python
import json, os

since = os.environ.get("RUSTYPALACE_CHECKPOINT")      # not set in the first run
pages, total, now = fetch_pages(changed_after=since)  # your part

for page in pages:
    line = {"source": f"wiki:DOCS/{page.id}", "wing": "wiki:DOCS", "version": str(page.version)}
    if page.changed:
        line["text"] = page.text
    print(json.dumps(line))

print(json.dumps({"complete": {"wing": "wiki:DOCS", "sources": total}}))
print(json.dumps({"checkpoint": now}))
```

## The lines

Each line is one JSON object in UTF-8, of at most 16 MB. Empty lines are ignored. Log messages belong on
standard error, which is passed on. Lines count in their order.

### A document

```json
{"source": "wiki:DOCS/12345", "wing": "wiki:DOCS", "text": "...", "version": "17", "metadata": {"trust": "low"}}
```

| Field | |
| --- | --- |
| `source` | What identifies the document, the same in every run. It becomes `source_file` of its drawers. If it ends like the name of a source file (`repo://shop/src/Cart.cs`), the text is cut as code. |
| `wing` | The wing to file in, kept as it is written. |
| `text` | The whole text, and not only what changed. Null bytes are dropped. If they come from UTF-16 that your program read in the wrong encoding, the text is put right. An empty text leaves the document without drawers. Without `text`, the line only says that the document is still there as it was. |
| `room` | Optional. Without it, drawers stay in the room they are in, and new documents go to `general`. |
| `version` | Optional. Anything that changes with the document, such as a number or a commit. It is compared when a line has no `text`. |
| `metadata` | Optional. Fields to put on every drawer of the document: strings, numbers, `true` or `false`. |

A field that is not in this table is refused, so that a misspelt one does not go unnoticed.

**Mark text that is not to be trusted** with `metadata`. Every drawer of the document then has the field,
under the name and with the value that you chose, and `mempalace_get_by_source` and `mempalace_get_drawer`
return it. RustyPalace gives it no meaning of its own. When a later line leaves a field out, it is taken off
the drawers again. Changing it does not embed anything. Fields that RustyPalace sets itself cannot be given:
`wing`, `room`, `hall`, `source_file`, `chunk_index`, `chunk_total`, `added_by`, `filed_at`, `last_modified`,
`ingest_mode`, `extract_mode`, `entities`, `language`, `symbols`, `line_start`, `line_end`, `is_sentinel`,
`parent_drawer_id`, `parent_entry_id`, and names that start with `_`.

### A document that is gone

```json
{"source": "wiki:DOCS/12345", "gone": true}
```

Deletes all drawers of the document.

### The end of a listing

```json
{"complete": {"wing": "wiki:DOCS", "sources": 1462}}
```

Says that every document of the wing was listed in this run, with or without `text`, and how many there are.
Only then are the documents that were not listed removed. Nothing is removed if

- the number of different documents listed for the wing is another one,
- a line before it could not be used, or
- it would remove more than a fifth of the wing's documents and more than 10, or all of them. Look at the
  report, and run it again with `--delete-many` if that is right.

**Take the number from the source** if it tells you one. A miner that counts its own lines also counts a list
that was cut short, and then only the last rule is left to notice.

Only documents that came from a miner of this name are removed. `not_from_this_miner` in the report counts
the other sources in the wing. Right after you move to this format, those can be documents that were gone
before the first run, and RustyPalace does not delete them by itself.

### A checkpoint

```json
{"checkpoint": "2027-01-01T20:00:00Z"}
```

Any text that tells the miner where to go on. It is saved once everything before it is stored, and the next
run finds it in the environment variable `RUSTYPALACE_CHECKPOINT`. After a line that could not be used, no
checkpoint is saved, so that the next run sends the same again. `--from-start` runs the miner without its
checkpoint. Use it also when you have restored an old backup.

Everything before a checkpoint or a `complete` is filed at once. Otherwise documents are collected to groups
of 64.

## The run

| Option | |
| --- | --- |
| `--dry-run` | Counts what would be embedded, relabelled and deleted, and changes nothing. |
| `--limit N` | Stops the miner after N documents. |
| `--agent NAME` | The name in `added_by`. |
| `--from-start` | Does not give the miner its checkpoint. |
| `--delete-many` | Follows a complete listing that removes a large part of a wing. |

The report says what happened to the documents (`documents_filed`, `documents_matched`, which needed nothing
embedded, `documents_unchanged`, `documents_gone`) and to drawers (`drawers_embedded`, `drawers_relabelled`,
`drawers_deleted`). The command ends with an error if `success` is false: a line could not be used
(`problems`), a listing was not followed (`completed`), or the miner itself ended with an error
(`miner_failed`). What was filed until then stays.

A miner can be stopped and started again at any time. Two miners with different names can run side by side,
and a second run of the same one is refused. In Chroma, a miner gives up when another program, such as
`mine`, writes the palace for more than ten seconds on end. Let a timer start it again. An update of Chroma's vector
index copies all of it, so while a miner runs, every program holds those back until a fifth of the palace has
changed, as `mine` does. New drawers are found before that too, and the index is updated when the miner ends.

A document belongs to its miner with all drawers that have its `source` as `source_file`. When it changes,
drawers with other text are deleted, also one that somebody added by hand. A drawer that was moved to another
wing or room stays there as long as its text is in the document.

## If the palace is already filled

The first run finds drawers that another program filed, whatever their ids are, by their `source_file` and
their text. So send the `source` that they have in `source_file`.

- If all drawers of a document are in its text, they stay as they are, with their ids and vectors. White space
  does not matter, and neither does where the other program made its cuts. Text that no drawer holds is filed
  in addition, if it has 50 characters or more.
- If some drawer has text that is not in the document, the document is cut again. Drawers that come out the
  same still keep their vector. This is also what happens if the other program put something of its own in
  front of each drawer, such as the title of the page. Send the text in a way that contains it, or the
  document is embedded again.
- `wing`, `room` and `metadata` of the line are put on the drawers if they have other ones.

**Look before the first run.** This changes nothing, and `drawers_embedded` shows how much would be embedded:

```sh
rustypalace mine-from wiki --dry-run --limit 1000 -- my-wiki-miner --space DOCS
```

The names in drawers that stay are not written into them, because in PostgreSQL that would index each of
those again. They are found in the text, and count for [hallways and tunnels](tunnels.md) like the others.

In a test with 10,000 documents in 40,000 drawers, on 16 cores, the first run over drawers of another program
took 15 seconds on PostgreSQL and 9 on Chroma, and a run without changes under 2 seconds on both.
