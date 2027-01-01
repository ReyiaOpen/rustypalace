//! The palace graph: rooms shared between wings, explicit tunnels, and hallways inside a wing.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use anyhow::{Result, bail};
use deadpool_postgres::Transaction;
use rayon::prelude::*;
use serde_json::{Value, json};
use tokio_postgres::Row;

use crate::local::{blocking, links};
use crate::mine::project::Names;
use crate::mine::spelling::{canonical, is_generic};
use crate::store::{Query, Store};
use crate::text::{parse_instant, preview, sha256_hex, tunnel_id, wing_key, wing_slug};

#[derive(Default)]
struct Room {
    wings: BTreeSet<String>,
    halls: BTreeSet<String>,
    count: i64,
    last_date: String,
}

async fn rooms(store: &Store) -> Result<BTreeMap<String, Room>> {
    let mut out: BTreeMap<String, Room> = BTreeMap::new();
    for (key, count) in store.group(&["room", "wing", "hall", "date"], None).await? {
        let [room, wing, hall, date] = key.try_into().expect("four grouped fields");
        if room == "unknown" || wing == "unknown" {
            continue;
        }
        let node = out.entry(room).or_default();
        node.wings.insert(wing);
        node.count += count;
        if hall != "unknown" {
            node.halls.insert(hall);
        }
        if date != "unknown" && date > node.last_date {
            node.last_date = date;
        }
    }
    Ok(out)
}

/// Rooms reachable from `start` by stepping between rooms that share a wing.
pub async fn traverse(store: &Store, start: &str, max_hops: usize) -> Result<Value> {
    let rooms = rooms(store).await?;
    if !rooms.contains_key(start) {
        let words: Vec<String> =
            start.to_lowercase().split(['-', '_', ' ']).map(str::to_owned).collect();
        let near = rooms.keys().filter(|r| {
            let r = r.to_lowercase();
            words.iter().any(|w| !w.is_empty() && r.contains(w.as_str()))
        });
        return Ok(json!({
            "error": format!("Room '{start}' not found"),
            "suggestions": near.take(5).collect::<Vec<_>>(),
        }));
    }
    let mut hops: HashMap<&str, (usize, Vec<&String>)> = HashMap::from([(start, (0, vec![]))]);
    let mut queue = VecDeque::from([start]);
    while let Some(current) = queue.pop_front() {
        let depth = hops[current].0;
        if depth >= max_hops {
            continue;
        }
        for (name, room) in &rooms {
            let shared: Vec<&String> = room.wings.intersection(&rooms[current].wings).collect();
            if !shared.is_empty() && !hops.contains_key(name.as_str()) {
                hops.insert(name, (depth + 1, shared));
                queue.push_back(name);
            }
        }
    }
    let mut found: Vec<_> = hops.into_iter().collect();
    found.sort_by_key(|(name, (hop, _))| (*hop, -rooms[*name].count, *name));
    let list = found.iter().take(50).map(|(name, (hop, via))| {
        let r = &rooms[*name];
        let mut v = json!({
            "room": name, "wings": r.wings, "halls": r.halls, "count": r.count, "hop": hop,
        });
        if *hop > 0 {
            v["connected_via"] = json!(via);
        }
        v
    });
    Ok(list.collect())
}

/// Rooms whose name appears in two or more wings.
pub async fn find_tunnels(store: &Store, a: Option<&str>, b: Option<&str>) -> Result<Value> {
    let wanted: Vec<String> = [a, b].into_iter().flatten().map(wing_key).collect();
    let rooms = rooms(store).await?;
    let mut found: Vec<_> = rooms
        .iter()
        .filter(|(_, r)| r.wings.len() > 1)
        .filter(|(_, r)| wanted.iter().all(|w| r.wings.iter().any(|have| wing_key(have) == *w)))
        .collect();
    found.sort_by_key(|(name, r)| (-r.count, *name));
    let list = found.iter().take(50).map(|(name, r)| {
        json!({
            "room": name, "wings": r.wings, "halls": r.halls, "count": r.count,
            "recent": r.last_date,
        })
    });
    Ok(list.collect())
}

async fn count_tunnels(store: &Store) -> Result<i64> {
    if let Some(chroma) = &store.chroma {
        return Ok(blocking(|| chroma.local.tunnels())?.len() as i64);
    }
    let sql = "SELECT count(*) FROM rustypalace.tunnels WHERE palace = $1";
    Ok(store.conn().await?.query_one(sql, &[&store.palace_key]).await?.get(0))
}

pub async fn stats(store: &Store) -> Result<Value> {
    let rooms = rooms(store).await?;
    let explicit = count_tunnels(store).await?;
    let mut per_wing: BTreeMap<&str, usize> = BTreeMap::new();
    for wing in rooms.values().flat_map(|r| &r.wings) {
        *per_wing.entry(wing).or_default() += 1;
    }
    let pairs = |r: &Room| r.wings.len() * (r.wings.len() - 1) / 2;
    let edges: usize = rooms.values().map(pairs).sum();
    let mut tunnels: Vec<_> = rooms.iter().filter(|(_, r)| r.wings.len() > 1).collect();
    let tunnel_rooms = tunnels.len();
    tunnels.sort_by_key(|(name, r)| (std::cmp::Reverse(r.wings.len()), *name));
    let top: Vec<Value> = tunnels
        .iter()
        .take(10)
        .map(|(name, r)| json!({"room": name, "wings": r.wings, "count": r.count}))
        .collect();
    Ok(json!({
        "total_rooms": rooms.len(),
        "total_room_instances": rooms.values().map(|r| r.wings.len()).sum::<usize>(),
        "tunnel_rooms": tunnel_rooms, "passive_tunnel_rooms": tunnel_rooms, "explicit_tunnels": explicit, "total_edges": edges,
        "total_connections": edges as i64 + explicit, "rooms_per_wing": per_wing,
        "top_tunnels": top,
    }))
}

// ---------------------------------------------------------------- explicit tunnels

pub struct End<'a> {
    pub wing: &'a str,
    pub room: &'a str,
    pub drawer: Option<&'a str>,
}

fn tunnel(row: &Row) -> Value {
    let end = |side: &str| {
        let mut v = json!({
            "wing": row.get::<_, String>(format!("{side}_wing").as_str()),
            "room": row.get::<_, String>(format!("{side}_room").as_str()),
        });
        if let Some(id) = row.get::<_, Option<String>>(format!("{side}_drawer_id").as_str()) {
            v["drawer_id"] = id.into();
        }
        v
    };
    json!({
        "id": row.get::<_, String>("id"), "source": end("source"), "target": end("target"),
        "label": row.get::<_, String>("label"), "kind": row.get::<_, String>("kind"),
        "access_count": row.get::<_, i64>("traversals"),
        "created_at": row.get::<_, chrono::DateTime<chrono::Utc>>("created_at").to_rfc3339(),
    })
}

/// The spelling of a wing that has this room. The name as given wins, if it has it too.
pub async fn wing_with_room(store: &Store, wing: &str, room: &str) -> Result<String> {
    let names = store.wing(Some(wing)).await?.map(|w| w.names).unwrap_or_default();
    for name in &names {
        let filter = json!({"wing": name, "room": room});
        if store.count(&Query::filter(filter)).await? > 0 {
            return Ok(name.clone());
        }
    }
    Ok(wing.trim().to_owned())
}

pub async fn create_tunnel(store: &Store, a: End<'_>, b: End<'_>, label: &str) -> Result<Value> {
    for (side, end) in [("Source", &a), ("Target", &b)] {
        let filter = json!({"wing": end.wing, "room": end.room});
        if store.count(&Query::filter(filter)).await? == 0 {
            bail!("{side} room '{}' does not exist in wing '{}'", end.room, end.wing);
        }
    }
    let id = tunnel_id((a.wing, a.room), (b.wing, b.room));
    if let Some(chroma) = &store.chroma {
        let new = links::Tunnel {
            id,
            source: (a.wing, a.room, a.drawer),
            target: (b.wing, b.room, b.drawer),
            label: label.to_owned(),
            kind: "explicit",
        };
        let made = blocking(|| chroma.local.change_tunnels(|all| Ok(new.put(all))))?;
        return Ok(links::shown(&made));
    }
    let sql = "INSERT INTO rustypalace.tunnels AS t (palace, id, source_wing, source_room,
                   target_wing, target_room, label, source_drawer_id, target_drawer_id)
               VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
               ON CONFLICT (palace, id) DO UPDATE SET label = EXCLUDED.label,
                   source_wing = EXCLUDED.source_wing, source_room = EXCLUDED.source_room,
                   target_wing = EXCLUDED.target_wing, target_room = EXCLUDED.target_room,
                   source_drawer_id = COALESCE(EXCLUDED.source_drawer_id,
                       CASE WHEN t.source_wing = EXCLUDED.source_wing
                           AND t.source_room = EXCLUDED.source_room
                       THEN t.source_drawer_id ELSE t.target_drawer_id END),
                   target_drawer_id = COALESCE(EXCLUDED.target_drawer_id,
                       CASE WHEN t.target_wing = EXCLUDED.target_wing
                           AND t.target_room = EXCLUDED.target_room
                       THEN t.target_drawer_id ELSE t.source_drawer_id END)
               RETURNING *";
    let row = store
        .conn()
        .await?
        .query_one(
            sql,
            &[
                &store.palace_key,
                &id,
                &a.wing,
                &a.room,
                &b.wing,
                &b.room,
                &label,
                &a.drawer,
                &b.drawer,
            ],
        )
        .await?;
    Ok(tunnel(&row))
}

/// Adds the tunnels of another palace whose wings are both here. Returns how many were new, and
/// how many lead to other wings.
pub async fn restore_tunnels(
    store: &Store,
    tunnels: &[Value],
    wings: &BTreeSet<String>,
) -> Result<(u64, usize)> {
    let sql = "INSERT INTO rustypalace.tunnels (palace, id, source_wing, source_room, target_wing,
                   target_room, label, source_drawer_id, target_drawer_id, kind, created_at)
               VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, COALESCE($11, now()))
               ON CONFLICT DO NOTHING";
    let conn = store.conn().await?;
    let (mut added, mut other) = (0, 0);
    for tunnel in tunnels {
        let text = |v: &Value| v.as_str().filter(|t| !t.is_empty()).map(str::to_owned);
        let end = |side: &str| Some((text(&tunnel[side]["wing"])?, text(&tunnel[side]["room"])?));
        let (Some(a), Some(b)) = (end("source"), end("target")) else { continue };
        if !wings.contains(&a.0) || !wings.contains(&b.0) {
            other += 1;
            continue;
        }
        let id = text(&tunnel["id"]).unwrap_or_else(|| tunnel_id((&a.0, &a.1), (&b.0, &b.1)));
        let at = text(&tunnel["created_at"]).and_then(|t| parse_instant(&t, "created_at").ok());
        let args: [&(dyn tokio_postgres::types::ToSql + Sync); 11] = [
            &store.palace_key,
            &id,
            &a.0,
            &a.1,
            &b.0,
            &b.1,
            &tunnel["label"].as_str().unwrap_or_default(),
            &text(&tunnel["source"]["drawer_id"]),
            &text(&tunnel["target"]["drawer_id"]),
            &tunnel["kind"].as_str().unwrap_or("explicit"),
            &at,
        ];
        added += conn.execute(sql, &args).await?;
    }
    Ok((added, other))
}

pub async fn list_tunnels(store: &Store, wing: Option<&str>) -> Result<Vec<Value>> {
    let sql = "SELECT * FROM rustypalace.tunnels WHERE palace = $1
               AND ($2::text[] IS NULL OR source_wing = ANY($2) OR target_wing = ANY($2))
               ORDER BY created_at, id";
    let wing = store.wing(wing).await?.map(|w| w.names);
    if let Some(chroma) = &store.chroma {
        let touches =
            |t: &Value, w: &[String]| w.iter().any(|w| ends(t).any(|end| end["wing"] == *w));
        let all = blocking(|| chroma.local.tunnels())?;
        let own = all.iter().filter(|t| wing.as_ref().is_none_or(|w| touches(t, w)));
        return Ok(own.map(links::shown).collect());
    }
    let rows = store.conn().await?.query(sql, &[&store.palace_key, &wing]).await?;
    Ok(rows.iter().map(tunnel).collect())
}

pub async fn delete_tunnel(store: &Store, id: &str) -> Result<bool> {
    Ok(delete_tunnels(store, &[id.to_owned()]).await? > 0)
}

/// A page of tunnels for a client. Those that somebody made come before the derived ones, of
/// which a large palace has tens of thousands.
pub async fn page_of_tunnels(
    store: &Store,
    wing: Option<&str>,
    limit: i64,
    offset: i64,
) -> Result<Value> {
    let mut all = list_tunnels(store, wing).await?;
    all.sort_by_key(|t| t["kind"] == "entity" || t["kind"] == "topic");
    Ok(all.into_iter().skip(offset.max(0) as usize).take(limit.max(0) as usize).collect())
}

fn ends(tunnel: &Value) -> impl Iterator<Item = &Value> {
    ["source", "target"].into_iter().map(|side| &tunnel[side])
}

fn is_at(end: &Value, wings: &[String], room: &str) -> bool {
    end["room"] == room && wings.iter().any(|w| end["wing"] == *w)
}

/// The tunnels that start or end in a room, the most used first.
async fn tunnels_of(store: &Store, wings: &[String], room: &str) -> Result<Vec<Value>> {
    if let Some(chroma) = &store.chroma {
        let mut found = blocking(|| chroma.local.tunnels())?;
        found.retain(|t| ends(t).any(|end| is_at(end, wings, room)));
        let mut found: Vec<Value> = found.iter().map(links::shown).collect();
        found.sort_by_key(|t| std::cmp::Reverse(t["access_count"].as_i64()));
        return Ok(found);
    }
    let sql = "SELECT * FROM rustypalace.tunnels WHERE palace = $1
               AND ((source_wing = ANY($2) AND source_room = $3)
                   OR (target_wing = ANY($2) AND target_room = $3))
               ORDER BY traversals DESC, created_at, id";
    let rows = store.conn().await?.query(sql, &[&store.palace_key, &wings, &room]).await?;
    Ok(rows.iter().map(tunnel).collect())
}

/// Lists what a room's tunnels lead to. `record` counts the crossing.
pub async fn follow(store: &Store, wing: &str, room: &str, record: bool) -> Result<Vec<Value>> {
    let wings = store.wing(Some(wing)).await?.map(|w| w.names).unwrap_or_default();
    let tunnels = tunnels_of(store, &wings, room).await?;
    let mut out = Vec::new();
    for t in &tunnels {
        let outgoing = is_at(&t["source"], &wings, room);
        let other = if outgoing { &t["target"] } else { &t["source"] };
        let mut link = json!({
            "direction": if outgoing { "outgoing" } else { "incoming" },
            "connected_wing": other["wing"], "connected_room": other["room"],
            "label": t["label"], "tunnel_id": t["id"], "drawer_id": other["drawer_id"],
        });
        if let Some(id) = other["drawer_id"].as_str()
            && let Some(first) = store.resolve(id).await?.first()
        {
            link["drawer_preview"] = preview(&first.document, 300).into();
        }
        out.push(link);
    }
    if record && !tunnels.is_empty() {
        let ids: Vec<&str> = tunnels.iter().filter_map(|t| t["id"].as_str()).collect();
        if let Some(chroma) = &store.chroma {
            let count = |all: &mut Vec<Value>| {
                let own =
                    all.iter_mut().filter(|t| t["id"].as_str().is_some_and(|i| ids.contains(&i)));
                own.for_each(links::follow);
                Ok(())
            };
            blocking(|| chroma.local.change_tunnels(count))?;
            return Ok(out);
        }
        let sql = "UPDATE rustypalace.tunnels SET traversals = traversals + 1
                   WHERE palace = $1 AND id = ANY($2)";
        store.conn().await?.execute(sql, &[&store.palace_key, &ids]).await?;
    }
    Ok(out)
}

// ---------------------------------------------------------------- derived tunnels

/// A tunnel between two wings that share something, for `kind` "topic" or "entity".
struct Link {
    wing: String,
    other: String,
    name: String,
}

/// Makes `links` all derived tunnels of `wings`. Tunnels that stay keep their crossings.
async fn replace_links(store: &Store, wings: &[&str], kind: &str, links: &[Link]) -> Result<usize> {
    let rooms: Vec<String> = links.iter().map(|l| format!("{kind}:{}", l.name)).collect();
    let labels: Vec<String> = links.iter().map(|l| format!("shared {kind}: {}", l.name)).collect();
    let id = |(l, room): (&Link, &String)| tunnel_id((&l.wing, room), (&l.other, room));
    let ids: Vec<String> = links.iter().zip(&rooms).map(id).collect();
    if let Some(chroma) = &store.chroma {
        let replace = |all: &mut Vec<Value>| {
            let stay: HashSet<&str> = ids.iter().map(String::as_str).collect();
            let own: HashSet<&str> = wings.iter().copied().collect();
            let is = |v: &Value, set: &HashSet<&str>| v.as_str().is_some_and(|v| set.contains(v));
            all.retain(|t| {
                t["kind"] != kind
                    || !ends(t).any(|end| is(&end["wing"], &own))
                    || is(&t["id"], &stay)
            });
            let text = |t: &Value| t["id"].as_str().unwrap_or_default().to_owned();
            let mut known: HashSet<String> = all.iter().map(text).collect();
            for (i, link) in links.iter().enumerate() {
                let new = links::Tunnel {
                    id: ids[i].clone(),
                    source: (&link.wing, &rooms[i], None),
                    target: (&link.other, &rooms[i], None),
                    label: labels[i].clone(),
                    kind,
                };
                if known.insert(new.id.clone()) {
                    all.push(new.made());
                }
            }
            Ok(())
        };
        blocking(|| chroma.local.change_tunnels(replace))?;
        return Ok(links.len());
    }
    let mut conn = store.conn().await?;
    let tx = conn.transaction().await?;
    let sql = "DELETE FROM rustypalace.tunnels WHERE palace = $1 AND kind = $2
               AND (source_wing = ANY($3) OR target_wing = ANY($3))
               AND NOT EXISTS (SELECT 1 FROM unnest($4::text[]) AS stay (id) WHERE stay.id = tunnels.id)";
    tx.execute(sql, &[&store.palace_key, &kind, &wings, &ids]).await?;
    let sql = "INSERT INTO rustypalace.tunnels
                   (palace, kind, id, source_wing, source_room, target_wing, target_room, label)
               SELECT $1, $2, id, source, room, target, room, label
               FROM unnest($3::text[], $4::text[], $5::text[], $6::text[], $7::text[])
                   AS new (id, source, room, target, label)
               ON CONFLICT (palace, id) DO NOTHING";
    let (from, to): (Vec<&str>, Vec<&str>) =
        links.iter().map(|l| (l.wing.as_str(), l.other.as_str())).unzip();
    tx.execute(sql, &[&store.palace_key, &kind, &ids, &from, &rooms, &to, &labels]).await?;
    tx.commit().await?;
    Ok(links.len())
}

/// Links a wing to every wing with which it shares at least `min` confirmed topics.
pub async fn link_topics(
    store: &Store,
    wing: &str,
    topics: &[(String, Vec<String>)],
    min: usize,
) -> Result<usize> {
    let of = |w: &str| -> BTreeMap<String, &String> {
        let own = topics.iter().filter(|(name, _)| wing_slug(name) == w);
        own.flat_map(|(_, t)| t).map(|t| (t.trim().to_lowercase(), t)).collect()
    };
    let own = of(wing);
    if own.is_empty() {
        return Ok(0);
    }
    let others: BTreeSet<String> =
        topics.iter().map(|(w, _)| wing_slug(w)).filter(|w| w != wing).collect();
    let mut links = Vec::new();
    for other in others {
        let theirs = of(&other);
        let shared: Vec<&String> = own.keys().filter(|k| theirs.contains_key(*k)).collect();
        if shared.len() >= min.max(1) {
            for key in shared {
                let name = if wing < other.as_str() { own[key] } else { theirs[key] };
                let (wing, other) = (wing.to_owned(), other.clone());
                links.push(Link { wing, other, name: name.trim().to_owned() });
            }
        }
    }
    replace_links(store, &[wing], "topic", &links).await
}

/// The places of the names of a hallway, with everything else that it says.
fn hallway_places(id: &str, wing: &str, count: i64, rooms: &Value) -> [String; 2] {
    let rest = json!([id, wing, count, rooms]);
    [format!("hallways/a/{rest}"), format!("hallways/b/{rest}")]
}

/// The two names of a stored hallway.
pub(crate) fn hallway_names(store: &Store, row: &Row) -> Result<[String; 2]> {
    let rooms: Value = row.get("rooms");
    let [a, b] = hallway_places(row.get("id"), row.get("wing"), row.get("count"), &rooms);
    Ok([store.reveal(&a, row.get("entity_a"))?, store.reveal(&b, row.get("entity_b"))?])
}

/// Encrypts the hallways of `old` again for `new`.
pub(crate) async fn reseal(old: &Store, new: &Store, tx: &Transaction<'_>) -> Result<()> {
    let sql = "SELECT * FROM rustypalace.hallways WHERE palace = $1";
    for row in tx.query(sql, &[&old.palace_key]).await? {
        let (id, rooms): (String, Value) = (row.get("id"), row.get("rooms"));
        let [a, b] = hallway_names(old, &row)?;
        let places = hallway_places(&id, row.get("wing"), row.get("count"), &rooms);
        let (a, b) = (new.hide(&places[0], &a)?, new.hide(&places[1], &b)?);
        let sql = "UPDATE rustypalace.hallways SET entity_a = $3, entity_b = $4
                   WHERE palace = $1 AND id = $2";
        tx.execute(sql, &[&old.palace_key, &id, &a, &b]).await?;
    }
    Ok(())
}

/// The two names, the wing and the count of every hallway.
async fn all_hallways(store: &Store) -> Result<Vec<([String; 2], String, i64)>> {
    if let Some(chroma) = &store.chroma {
        let text = |h: &Value, key: &str| h[key].as_str().unwrap_or_default().to_owned();
        let all = blocking(|| chroma.local.list_hallways(None))?;
        let row = |h: &Value| {
            let names = [text(h, "entity_a"), text(h, "entity_b")];
            (names, text(h, "wing"), h["co_occurrence_count"].as_i64().unwrap_or(0))
        };
        return Ok(all.iter().map(row).collect());
    }
    let sql = "SELECT * FROM rustypalace.hallways WHERE palace = $1";
    let rows = store.conn().await?.query(sql, &[&store.palace_key]).await?;
    let row = |r: &Row| Ok((hallway_names(store, r)?, r.get("wing"), r.get("count")));
    rows.iter().map(row).collect()
}

/// Entities with strong hallways in two or more wings, and how strong they are in each. An
/// entity found in many wings is vocabulary, and links nothing.
pub async fn shared_entities(store: &Store) -> Result<BTreeMap<String, BTreeMap<String, i64>>> {
    const MIN: i64 = 3;
    let mut strongest: BTreeMap<(String, String), i64> = BTreeMap::new();
    for (names, wing, count) in all_hallways(store).await? {
        for name in names {
            let slot = strongest.entry((name, wing.clone())).or_default();
            *slot = (*slot).max(count);
        }
    }
    let rows: Vec<(String, String, i64)> =
        strongest.into_iter().map(|((entity, wing), n)| (entity, wing, n)).collect();
    let wings: BTreeSet<&String> = rows.iter().map(|(_, w, _)| w).collect();
    let most = (wings.len() / 4).max(3);
    let useful = || rows.iter().filter(|(e, ..)| !is_generic(e));
    let names = canonical(useful().map(|(e, ..)| e.as_str()));
    let mut entities: BTreeMap<String, BTreeMap<String, i64>> = BTreeMap::new();
    for (entity, wing, count) in useful() {
        if let Some(name) = names.get(entity) {
            let slot = entities.entry(name.clone()).or_default().entry(wing.clone()).or_default();
            *slot = (*slot).max(*count);
        }
    }
    entities.retain(|_, wings| wings.len() <= most);
    entities.values_mut().for_each(|wings| wings.retain(|_, count| *count >= MIN));
    entities.retain(|_, wings| wings.len() > 1);
    Ok(entities)
}

/// Links wings to others that have hallways with the same entity. `entities` are the shared ones.
/// Returns how many tunnels there are.
pub async fn link_entities(
    store: &Store,
    wings: &[&str],
    entities: &BTreeMap<String, BTreeMap<String, i64>>,
) -> Result<usize> {
    const MOST: usize = 25;
    let mut of: HashMap<&str, Vec<(&String, i64)>> = HashMap::new();
    for (name, counts) in entities {
        for (wing, count) in counts {
            of.entry(wing).or_default().push((name, *count));
        }
    }
    let mut chosen = BTreeSet::new();
    for wing in wings {
        let mut links: Vec<(i64, &String, &String)> = Vec::new();
        for (name, own) in of.get(wing).into_iter().flatten() {
            let others = entities[*name].iter().filter(|(other, _)| other != wing);
            links.extend(others.map(|(other, count)| (-own.min(count), *name, other)));
        }
        links.sort_unstable();
        for (_, name, other) in links.into_iter().take(MOST) {
            // Both wings can have chosen it.
            let (a, b) = if *wing < other.as_str() { (*wing, &**other) } else { (&**other, *wing) };
            chosen.insert((a, b, name));
        }
    }
    let link = |(a, b, name): (&str, &str, &String)| Link {
        wing: a.to_owned(),
        other: b.to_owned(),
        name: name.clone(),
    };
    let links: Vec<Link> = chosen.into_iter().map(link).collect();
    replace_links(store, wings, "entity", &links).await
}

/// Makes a tunnel that the user approved from a list. Mining leaves it alone.
pub async fn approve_tunnel(store: &Store, a: &str, b: &str, entity: &str) -> Result<()> {
    let room = format!("entity:{entity}");
    let id = tunnel_id((a, &room), (b, &room));
    if let Some(chroma) = &store.chroma {
        let new = links::Tunnel {
            id,
            source: (a, &room, None),
            target: (b, &room, None),
            label: format!("shared entity: {entity}"),
            kind: "approved",
        };
        return blocking(|| {
            chroma.local.change_tunnels(|all| {
                new.put(all);
                Ok(())
            })
        });
    }
    let sql = "INSERT INTO rustypalace.tunnels (palace, id, source_wing, source_room, target_wing,
                   target_room, label, kind) VALUES ($1, $2, $3, $4, $5, $4, $6, 'approved')
               ON CONFLICT (palace, id) DO UPDATE SET kind = EXCLUDED.kind";
    let label = format!("shared entity: {entity}");
    store.conn().await?.execute(sql, &[&store.palace_key, &id, &a, &room, &b, &label]).await?;
    Ok(())
}

pub async fn delete_tunnels(store: &Store, ids: &[String]) -> Result<u64> {
    if let Some(chroma) = &store.chroma {
        let delete = |all: &mut Vec<Value>| {
            let before = all.len();
            all.retain(|t| !t["id"].as_str().is_some_and(|i| ids.iter().any(|id| id == i)));
            Ok((before - all.len()) as u64)
        };
        return blocking(|| chroma.local.change_tunnels(delete));
    }
    let sql = "DELETE FROM rustypalace.tunnels WHERE palace = $1 AND id = ANY($2)";
    Ok(store.conn().await?.execute(sql, &[&store.palace_key, &ids]).await?)
}

/// Moves tunnels and hallways to the new names of their wings. A tunnel that then has the same
/// ends as another joins it. Returns how many tunnels changed.
pub async fn rename_wings(
    store: &Store,
    tx: &Transaction<'_>,
    renames: &BTreeMap<String, String>,
) -> Result<usize> {
    let old: Vec<&String> = renames.keys().collect();
    // Hallways follow from the drawers, so the caller rebuilds them.
    let sql = "DELETE FROM rustypalace.hallways WHERE palace = $1 AND wing = ANY($2)";
    tx.execute(sql, &[&store.palace_key, &old]).await?;
    let sql = "DELETE FROM rustypalace.tunnels WHERE palace = $1
               AND (source_wing = ANY($2) OR target_wing = ANY($2)) RETURNING *";
    let rows = tx.query(sql, &[&store.palace_key, &old]).await?;
    for row in &rows {
        let text = |column: &str| row.get::<_, String>(column);
        let new = |wing: String| renames.get(&wing).cloned().unwrap_or(wing);
        let (a, b) = (new(text("source_wing")), new(text("target_wing")));
        let (from, to) = (text("source_room"), text("target_room"));
        if (&a, &from) == (&b, &to) {
            continue;
        }
        let sql = "INSERT INTO rustypalace.tunnels AS t (palace, id, source_wing, source_room,
                       target_wing, target_room, label, source_drawer_id, target_drawer_id,
                       traversals, created_at, kind)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                   ON CONFLICT (palace, id) DO UPDATE SET
                       traversals = t.traversals + EXCLUDED.traversals,
                       created_at = LEAST(t.created_at, EXCLUDED.created_at)";
        tx.execute(
            sql,
            &[
                &store.palace_key,
                &tunnel_id((&a, &from), (&b, &to)),
                &a,
                &from,
                &b,
                &to,
                &text("label"),
                &row.get::<_, Option<String>>("source_drawer_id"),
                &row.get::<_, Option<String>>("target_drawer_id"),
                &row.get::<_, i64>("traversals"),
                &row.get::<_, chrono::DateTime<chrono::Utc>>("created_at"),
                &text("kind"),
            ],
        )
        .await?;
    }
    Ok(rows.len())
}

// ---------------------------------------------------------------- hallways

/// How many drawers of a wing mention a set of names, separated by `;`, in each room. The names
/// of drawers that do not list them are found in their text, and only counted here: writing them
/// into the drawers would make PostgreSQL index each of those again.
async fn mentions(store: &Store, wing: &str, names: &Names) -> Result<HashMap<[String; 2], i64>> {
    const PAGE: usize = 2_000;
    let listed = store.group(&["entities", "room"], Some(json!({"wing": wing}))).await?;
    let listed = listed.into_iter().map(|(key, n)| ([key[0].clone(), key[1].clone()], n));
    let mut out: HashMap<[String; 2], i64> =
        listed.filter(|(key, _)| key[0] != "unknown").collect();
    let mut query = Query {
        filter: Some(json!({"wing": wing, "entities": {"$exists": false}})),
        wings: vec![wing.to_owned()],
        ..Query::default()
    };
    loop {
        let page = store.list(&query, Some(PAGE as i64), 0, false).await?;
        let found: Vec<String> =
            blocking(|| page.par_iter().map(|d| names.entities(&d.document)).collect());
        for (drawer, found) in page.iter().zip(found) {
            // The filter cannot see what an encrypted drawer lists.
            if found.is_empty() || !drawer.meta("entities").is_empty() {
                continue;
            }
            let room = if drawer.meta("room").is_empty() { "unknown" } else { drawer.meta("room") };
            *out.entry([found, room.to_owned()]).or_default() += 1;
        }
        match page.last() {
            Some(last) if page.len() == PAGE => query.after = Some(last.id.clone()),
            _ => return Ok(out),
        }
    }
}

/// Rebuilds a wing's hallways: pairs of entities named together in at least two drawers.
pub async fn rebuild_hallways(store: &Store, wing: &str, names: &Names) -> Result<usize> {
    let mut pairs: HashMap<(String, String), (i64, BTreeSet<String>)> = HashMap::new();
    let split = |list: &str| -> Vec<String> {
        let names = list.split(';').map(str::trim).filter(|e| !e.is_empty() && *e != "unknown");
        names.map(str::to_owned).collect()
    };
    let rows = mentions(store, wing, names).await?;
    let rows: Vec<_> = rows.iter().map(|([names, room], n)| (split(names), room, *n)).collect();
    let names = canonical(rows.iter().flat_map(|(names, ..)| names).map(String::as_str));
    for (entities, room, count) in rows {
        let entities: BTreeSet<&String> = entities.iter().filter_map(|e| names.get(e)).collect();
        let entities: Vec<&String> = entities.into_iter().collect();
        for (i, a) in entities.iter().enumerate() {
            for b in &entities[i + 1..] {
                let slot = pairs.entry(((*a).clone(), (*b).clone())).or_default();
                slot.0 += count;
                slot.1.insert(room.clone());
            }
        }
    }
    let mut found: Vec<_> = pairs.into_iter().filter(|(_, (n, _))| *n >= 2).collect();
    found.sort_by(|a, b| b.1.0.cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
    if let Some(chroma) = &store.chroma {
        blocking(|| chroma.local.replace_hallways(wing, &found))?;
        return Ok(found.len());
    }
    found.truncate(2_000);
    let mut conn = store.conn().await?;
    let tx = conn.transaction().await?;
    let sql = "DELETE FROM rustypalace.hallways WHERE palace = $1 AND wing = $2";
    tx.execute(sql, &[&store.palace_key, &wing]).await?;
    let (mut ids, mut names, mut others) = (Vec::new(), Vec::new(), Vec::new());
    let (mut counts, mut all_rooms) = (Vec::new(), Vec::new());
    for ((a, b), (count, rooms)) in &found {
        let id = store.private(&format!("{wing}\0{a}\0{b}"));
        let id = sha256_hex(id.as_bytes())[..16].to_owned();
        let rooms = json!(rooms);
        let [place_a, place_b] = hallway_places(&id, wing, *count, &rooms);
        names.push(store.hide(&place_a, a)?);
        others.push(store.hide(&place_b, b)?);
        ids.push(id);
        counts.push(*count);
        all_rooms.push(rooms);
    }
    let sql = "INSERT INTO rustypalace.hallways (palace, wing, id, entity_a, entity_b, count, rooms)
               SELECT $1, $2, * FROM unnest($3::text[], $4::text[], $5::text[], $6::int8[], $7::jsonb[])
               ON CONFLICT (palace, id) DO NOTHING";
    let row: [&(dyn tokio_postgres::types::ToSql + Sync); 7] =
        [&store.palace_key, &wing, &ids, &names, &others, &counts, &all_rooms];
    tx.execute(sql, &row).await?;
    tx.commit().await?;
    Ok(found.len())
}

pub async fn list_hallways(
    store: &Store,
    wing: Option<&str>,
    limit: i64,
    offset: i64,
) -> Result<Value> {
    let wing = store.wing(wing).await?.map(|w| w.names);
    if let Some(chroma) = &store.chroma {
        let mut all = blocking(|| chroma.local.list_hallways(None))?;
        if let Some(names) = &wing {
            all.retain(|h| names.iter().any(|w| h["wing"] == *w));
        }
        let page = all.iter().skip(offset.max(0) as usize).take(limit.max(0) as usize);
        let keys = ["id", "wing", "entity_a", "entity_b", "co_occurrence_count", "rooms"];
        let row = |h: &Value| -> Value { keys.iter().map(|k| (*k, h[*k].clone())).collect() };
        let list: Vec<Value> = page.map(row).collect();
        return Ok(json!({
            "count": list.len(), "hallways": list, "total": all.len(), "offset": offset,
            "limit": limit,
        }));
    }
    let conn = store.conn().await?;
    let filter = "palace = $1 AND ($2::text[] IS NULL OR wing = ANY($2))";
    let sql = format!("SELECT count(*) FROM rustypalace.hallways WHERE {filter}");
    let total: i64 = conn.query_one(&sql, &[&store.palace_key, &wing]).await?.get(0);
    let sql = format!(
        "SELECT id, wing, entity_a, entity_b, count, rooms FROM rustypalace.hallways
         WHERE {filter} ORDER BY count DESC, id LIMIT $3 OFFSET $4"
    );
    let rows = conn.query(&sql, &[&store.palace_key, &wing, &limit, &offset]).await?;
    let list: Vec<Value> = rows
        .iter()
        .map(|r| {
            let [a, b] = hallway_names(store, r)?;
            Ok(json!({
                "id": r.get::<_, String>(0), "wing": r.get::<_, String>(1),
                "entity_a": a, "entity_b": b,
                "co_occurrence_count": r.get::<_, i64>(4), "rooms": r.get::<_, Value>(5),
            }))
        })
        .collect::<Result<_>>()?;
    Ok(json!({
        "count": list.len(), "hallways": list, "total": total, "offset": offset, "limit": limit,
    }))
}

pub async fn delete_hallway(store: &Store, id: &str) -> Result<bool> {
    if let Some(chroma) = &store.chroma {
        return blocking(|| chroma.local.delete_hallway(id));
    }
    let sql = "DELETE FROM rustypalace.hallways WHERE palace = $1 AND id = $2";
    Ok(store.conn().await?.execute(sql, &[&store.palace_key, &id]).await? > 0)
}
