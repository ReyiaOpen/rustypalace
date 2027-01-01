//! Proposes tunnels between wings that share names, and removes tunnels that are of no use.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use futures_util::{StreamExt, TryStreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{load_plan, save_plan};
use crate::graph;
use crate::mine;
use crate::mine::spelling::{canonical, is_generic, stem};
use crate::palace::Palace;
use crate::text::{now_iso, wing_slug};

/// What each wing was like when its names were last worked out.
const SEEN: &str = "links:seen";
/// How many wings are read side by side.
const AT_ONCE: usize = 4;
const PLAN: &str = "tunnels";
const COMMAND: &str = "rustypalace tunnels propose";

#[derive(Clone, Serialize, Deserialize)]
struct Proposal {
    entity: String,
    wing_a: String,
    wing_b: String,
    /// In how many drawers the wing with fewer of them names the entity beside another.
    #[serde(default)]
    strength: i64,
}

#[derive(Serialize, Deserialize)]
struct Plan {
    #[serde(default)]
    planned_at: String,
    #[serde(default)]
    candidates: usize,
    tunnels: Vec<Proposal>,
}

/// Tells whether two tunnels link the same things under other spellings.
struct Spellings(std::collections::HashMap<String, String>);

/// The two ends of a tunnel in a fixed order, because tunnels have no direction.
type Ends = [(String, String); 2];

impl Spellings {
    fn new<'a>(tunnels: &'a [Value], entities: impl Iterator<Item = &'a String>) -> Self {
        let rooms = tunnels.iter().flat_map(|t| [&t["source"]["room"], &t["target"]["room"]]);
        let named = rooms.filter_map(|r| r.as_str()?.strip_prefix("entity:"));
        Self(canonical(named.chain(entities.map(String::as_str))))
    }

    fn end(&self, wing: &str, room: &str) -> (String, String) {
        let room = match room.strip_prefix("entity:") {
            Some(name) => format!("entity:{}", self.0.get(name).map_or(name, String::as_str)),
            None => stem(room),
        };
        (wing_slug(wing), room)
    }

    fn ends(&self, a: (&str, &str), b: (&str, &str)) -> Ends {
        let mut ends = [self.end(a.0, a.1), self.end(b.0, b.1)];
        ends.sort();
        ends
    }

    fn of(&self, tunnel: &Value) -> Ends {
        let [a, b] = sides(tunnel);
        self.ends(a, b)
    }
}

fn sides(tunnel: &Value) -> [(&str, &str); 2] {
    let text = |side: &str, key: &str| tunnel[side][key].as_str().unwrap_or("");
    ["source", "target"].map(|side| (text(side, "wing"), text(side, "room")))
}

/// Tunnels sorted into useful ones and the reasons against the others.
pub(super) struct Judged<'a> {
    pub generic: usize,
    pub dangling: usize,
    pub duplicates: usize,
    pub kept: Vec<&'a Value>,
}

pub(super) fn judge<'a>(
    tunnels: &'a [Value],
    wings: impl Iterator<Item = &'a String>,
    entities: impl Iterator<Item = &'a String>,
) -> Judged<'a> {
    let wings: HashSet<String> = wings.map(|w| wing_slug(w)).collect();
    let spellings = Spellings::new(tunnels, entities);
    let mut out = Judged { generic: 0, dangling: 0, duplicates: 0, kept: vec![] };
    let mut seen = HashSet::new();
    // Of tunnels that link the same things, the one that was followed most stays.
    let mut order: Vec<&Value> = tunnels.iter().collect();
    order.sort_by_key(|t| std::cmp::Reverse(t["access_count"].as_i64()));
    for tunnel in order {
        let sides = sides(tunnel);
        if sides.iter().any(|(_, r)| r.strip_prefix("entity:").is_some_and(is_generic)) {
            out.generic += 1;
        } else if sides.iter().any(|(w, _)| !wings.contains(&wing_slug(w))) {
            out.dangling += 1;
        } else if !seen.insert(spellings.of(tunnel)) {
            out.duplicates += 1;
        } else {
            out.kept.push(tunnel);
        }
    }
    out
}

/// The strongest links that are not there yet. Links that reach a wing without tunnels go first.
fn choose(
    shared: &BTreeMap<String, BTreeMap<String, i64>>,
    wings: &BTreeSet<String>,
    tunnels: &[Value],
    most: usize,
) -> (Vec<Proposal>, usize) {
    let spellings = Spellings::new(tunnels, shared.keys());
    let known: HashSet<Ends> = tunnels.iter().map(|t| spellings.of(t)).collect();
    let mut rows = Vec::new();
    for (entity, counts) in shared {
        let mut within: Vec<_> = counts.iter().filter(|(w, _)| wings.contains(*w)).collect();
        within.sort_by_key(|(wing, n)| (-**n, *wing));
        let room = format!("entity:{entity}");
        for (i, (a, more)) in within.iter().enumerate() {
            for (b, less) in &within[i + 1..] {
                if !known.contains(&spellings.ends((a, &room), (b, &room))) {
                    rows.push(Proposal {
                        entity: entity.clone(),
                        wing_a: (*a).clone(),
                        wing_b: (*b).clone(),
                        strength: **more.min(less),
                    });
                }
            }
        }
    }
    let order = |p: &Proposal| (-p.strength, p.entity.clone(), p.wing_a.clone(), p.wing_b.clone());
    rows.sort_by_key(order);
    let found = rows.len();
    let mut reached: BTreeSet<String> =
        tunnels.iter().flat_map(|t| sides(t).map(|(w, _)| wing_slug(w))).collect();
    let (first, rest): (Vec<Proposal>, Vec<Proposal>) = rows.into_iter().partition(|p| {
        let ends = [wing_slug(&p.wing_a), wing_slug(&p.wing_b)];
        let new = ends.iter().any(|w| !reached.contains(w));
        reached.extend(ends);
        new
    });
    let mut chosen: Vec<Proposal> = first.into_iter().chain(rest).take(most).collect();
    chosen.sort_by_key(order);
    (chosen, found)
}

impl Palace {
    /// Saves a list of tunnels worth having, or makes the tunnels of the saved list.
    pub async fn propose_tunnels(&self, most: usize, yes: bool) -> Result<Value> {
        let wings: BTreeSet<String> = self.store.taxonomy().await?.into_keys().collect();
        let tunnels = graph::list_tunnels(&self.store, None).await?;
        if !yes {
            let shared = graph::shared_entities(&self.store).await?;
            let (chosen, candidates) = choose(&shared, &wings, &tunnels, most);
            let mut out = json!({"candidates": candidates, "tunnels": chosen});
            if chosen.is_empty() {
                out["note"] = "no two wings share a name strongly enough for a new tunnel".into();
                return Ok(out);
            }
            let plan = Plan { planned_at: now_iso(), candidates, tunnels: chosen };
            out["saved_to"] = json!(save_plan(&self.store, PLAN, &plan)?);
            out["next"] = format!(
                "delete the ones you do not want from that file, then run `{COMMAND} --yes`"
            )
            .into();
            return Ok(out);
        }
        let plan: Plan = load_plan(&self.store, PLAN, COMMAND)?;
        ensure!(!plan.tunnels.is_empty(), "the plan has no tunnels");
        let names: Vec<String> = plan.tunnels.iter().map(|t| t.entity.clone()).collect();
        let spellings = Spellings::new(&tunnels, names.iter());
        let mut known: HashSet<Ends> = tunnels.iter().map(|t| spellings.of(t)).collect();
        let (mut created, mut existing, mut gone) = (0, 0, 0);
        for t in &plan.tunnels {
            let room = format!("entity:{}", t.entity.trim());
            if t.entity.trim().is_empty()
                || !wings.contains(&t.wing_a)
                || !wings.contains(&t.wing_b)
            {
                gone += 1;
            } else if known.insert(spellings.ends((&t.wing_a, &room), (&t.wing_b, &room))) {
                graph::approve_tunnel(&self.store, &t.wing_a, &t.wing_b, t.entity.trim()).await?;
                created += 1;
            } else {
                existing += 1;
            }
        }
        Ok(json!({"created": created, "already_there": existing, "wing_is_gone": gone}))
    }

    /// Works out the names of all wings that changed since the last time, and then the tunnels
    /// between all wings. This is for drawers that programs sent, because mining does it itself.
    pub async fn refresh_tunnels(&self, everything: bool) -> Result<Value> {
        let store = &self.store;
        let _lock = store.links_lock().await?.context("the tunnels are being refreshed already")?;
        let saved = self.setting(SEEN).await?.filter(|_| !everything);
        let mut seen: BTreeMap<String, String> =
            saved.map(serde_json::from_value).transpose()?.unwrap_or_default();
        let marks = store.wing_marks().await?;
        // The hallways of a wing that is gone go too.
        let gone = seen.keys().filter(|wing| !marks.contains_key(*wing));
        let changed = marks.iter().filter(|(wing, mark)| seen.get(*wing) != Some(*mark));
        let changed: Vec<String> = changed.map(|(wing, _)| wing).chain(gone).cloned().collect();
        let names = mine::names(&store.settings);
        let build = async |wing: String| {
            let built = graph::rebuild_hallways(store, &wing, &names).await;
            built.map(|_| wing)
        };
        let mut done = std::pin::pin!(
            futures_util::stream::iter(changed.iter().cloned().map(build))
                .buffer_unordered(AT_ONCE)
        );
        let (mut count, mut saved) = (0, Instant::now());
        while let Some(wing) = done.try_next().await? {
            count += 1;
            match marks.get(&wing) {
                Some(mark) => seen.insert(wing, mark.clone()),
                None => seen.remove(&wing),
            };
            if saved.elapsed() > Duration::from_secs(30) {
                // So that a run that is stopped goes on from here.
                self.set_setting(SEEN, json!(seen)).await?;
                tracing::info!("{count} of {} wings done", changed.len());
                saved = Instant::now();
            }
        }
        let shared = graph::shared_entities(store).await?;
        let wings: Vec<&str> = marks.keys().map(String::as_str).collect();
        let tunnels = graph::link_entities(store, &wings, &shared).await?;
        self.set_setting(SEEN, json!(seen)).await?;
        Ok(json!({
            "wings": marks.len(), "wings_changed": changed.len(), "shared_names": shared.len(),
            "entity_tunnels": tunnels,
        }))
    }

    /// Finds tunnels that lead nowhere, repeat another or are on a name that says nothing.
    pub async fn prune_tunnels(&self, yes: bool) -> Result<Value> {
        let wings = self.store.taxonomy().await?;
        let tunnels = graph::list_tunnels(&self.store, None).await?;
        let judged = judge(&tunnels, wings.keys(), std::iter::empty());
        let kept: HashSet<&str> = judged.kept.iter().filter_map(|t| t["id"].as_str()).collect();
        let doomed: Vec<&Value> =
            tunnels.iter().filter(|t| !kept.contains(t["id"].as_str().unwrap_or(""))).collect();
        let mut out = json!({
            "dry_run": !yes, "total": tunnels.len(), "useless": doomed.len(),
            "generic": judged.generic, "dangling": judged.dangling,
            "duplicates": judged.duplicates,
        });
        if yes {
            let ids: Vec<String> =
                doomed.iter().filter_map(|t| t["id"].as_str()).map(str::to_owned).collect();
            out["deleted"] = graph::delete_tunnels(&self.store, &ids).await?.into();
        } else if !doomed.is_empty() {
            let show = |t: &&Value| {
                let [a, b] = sides(t);
                format!("{}/{} <-> {}/{}", a.0, a.1, b.0, b.1)
            };
            out["examples"] = doomed.iter().take(10).map(show).collect();
            out["next"] = "add --yes to delete them".into();
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tunnel(a: (&str, &str), b: (&str, &str), traversals: i64) -> Value {
        json!({"id": format!("{a:?}{b:?}"), "access_count": traversals,
               "source": {"wing": a.0, "room": a.1}, "target": {"wing": b.0, "room": b.1}})
    }

    #[test]
    fn useless_tunnels_are_found() {
        let wings: Vec<String> = ["a", "b"].map(str::to_owned).into();
        let tunnels = [
            tunnel(("a", "entity:zorb.rs"), ("b", "entity:zorb.rs"), 0),
            tunnel(("b", "entity:src/zorb.rs"), ("a", "entity:src/zorb.rs"), 3),
            tunnel(("a", "entity:README.md"), ("b", "entity:README.md"), 0),
            tunnel(("a", "db"), ("gone", "db"), 0),
            tunnel(("a", "db"), ("b", "ui"), 0),
        ];
        let j = judge(&tunnels, wings.iter(), std::iter::empty());
        assert_eq!((j.generic, j.dangling, j.duplicates), (1, 1, 1));
        assert_eq!(j.kept, [&tunnels[1], &tunnels[4]]);
    }

    #[test]
    fn lonely_wings_are_linked_first() {
        let counts = |list: &[(&str, i64)]| -> BTreeMap<String, i64> {
            list.iter().map(|(w, n)| ((*w).to_owned(), *n)).collect()
        };
        let shared = [
            ("Ann".to_owned(), counts(&[("a", 9), ("b", 8)])),
            ("Bo".to_owned(), counts(&[("a", 7), ("b", 9)])),
            ("Zorb".to_owned(), counts(&[("a", 3), ("c", 4), ("gone", 9)])),
        ]
        .into();
        let wings: BTreeSet<String> = ["a", "b", "c"].map(str::to_owned).into();
        let old = [tunnel(("b", "entity:Ann"), ("a", "entity:Ann"), 0)];
        let (chosen, found) = choose(&shared, &wings, &old, 1);
        assert_eq!((found, chosen[0].entity.as_str(), chosen[0].strength), (2, "Zorb", 3));
        assert_eq!(choose(&shared, &wings, &[], 9).0.len(), 3);
    }
}
