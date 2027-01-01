# Tunnels between wings

A tunnel links two wings. Some are made by hand, with `mempalace_create_tunnel`. Others are made because
drawers in both wings mention the same people, projects or things.

`rustypalace mine` and `mine-from` make those for the wings they file into. Drawers that arrive in another
way, with `mempalace_batch_upsert`, `mempalace_replace_source` or an import, get theirs from this command:

```sh
rustypalace tunnels refresh
```

It is safe to run while the palace is in use. Writes go on, and nothing is written into the drawers, so no
index changes. Run it every night, with a line for `cron`:

```
30 3 * * *  rustypalace tunnels refresh
```

## What it does

1. It looks for wings that changed since the last run. Only those are read, so the first run takes longest.
   A run that was stopped goes on where it was. `--all` reads every wing again, which helps after you
   confirmed new names with `init`.
2. It finds the names in each drawer, in the way mining does: names that occur at least twice in the drawer,
   and those you confirmed. If a drawer lists its names in `entities`, separated by `;`, those count
   instead. A program can send them in `extra_metadata`.
3. It counts which names occur together in a wing. These pairs are the hallways.
4. It links wings that share a name. In both of them the name must occur beside one same other name in three
   drawers or more. A name in more than a quarter of all wings links nothing. Each wing picks its 25
   strongest links.

Tunnels made by hand or with `tunnels propose` stay. Those of this command go when the names are gone.

`mempalace_list_tunnels` shows those made by hand first, 500 at a time. Ask with a `wing` in a large palace.

## Speed

With made-up drawers in 3,600 wings, on 4 cores:

| | First run | Nothing changed |
| --- | --- | --- |
| PostgreSQL, 1 million drawers | 72 s | 3 s |
| Chroma, 200,000 drawers | 20 s | 3 s |

It took up to 360 MB of memory. The time grows with the number of drawers in the wings that changed.
