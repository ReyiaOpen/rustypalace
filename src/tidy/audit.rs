//! Scores how easy it is to find things by walking through the palace, and names what is in the
//! way. The scores are those of Python MemPalace, except that hallways have none: it counts pairs
//! of two spellings of one name, which this program never stores.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use anyhow::Result;
use serde_json::{Value, json};

use super::links::{Judged, judge};
use super::wing_option;
use super::wings::{project_key, wing_of};
use crate::graph;
use crate::kg::Graph;
use crate::palace::Palace;
use crate::text::wing_slug;

/// Rooms that mining makes for any project.
pub const GENERIC_ROOMS: [&str; 5] =
    ["general", "technical", "architecture", "planning", "problems"];
/// A wing with this many drawers at most is tiny.
const TINY: i64 = 5;
/// How much detail the report gives.
const MOST: usize = 10;

type Rooms = BTreeMap<String, BTreeMap<String, i64>>;

/// The same for spellings of one name: `release-3.6.0` and `release_3_6_0`, `test` and `tests`.
pub fn drift_key(name: &str) -> String {
    let key: String = name
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        .collect();
    match key.strip_suffix('s') {
        Some(short) if key.len() > 3 => short.to_owned(),
        _ => key,
    }
}

fn score(share: f64) -> i64 {
    (100.0 * share).clamp(0.0, 100.0).round() as i64
}

fn rounded(share: f64) -> f64 {
    (share * 10_000.0).round() / 10_000.0
}

fn list(names: &[String], most: usize) -> String {
    let shown = names[..names.len().min(most)].join(", ");
    match names.len().saturating_sub(most) {
        0 => shown,
        more => format!("{shown} and {more} more"),
    }
}

fn percent(share: &Value) -> String {
    format!("{:.0}%", share.as_f64().unwrap_or(0.0) * 100.0)
}

fn rooms(wings: &Rooms) -> Value {
    let total: i64 = wings.values().flat_map(BTreeMap::values).sum();
    let all = || wings.iter().flat_map(|(w, rooms)| rooms.iter().map(move |(r, n)| (w, r, *n)));
    let generic: i64 =
        all().filter(|(_, r, _)| GENERIC_ROOMS.contains(&r.as_str())).map(|(.., n)| n).sum();
    let names: BTreeSet<&String> = all().map(|(_, r, _)| r).collect();
    let mut flat = Vec::new();
    for (wing, rooms) in wings {
        let size: i64 = rooms.values().sum();
        let Some((room, most)) = rooms.iter().max_by_key(|(_, n)| **n) else { continue };
        let share = *most as f64 / size as f64;
        if size >= 100 && share >= 0.9 {
            flat.push((
                -size,
                json!({
                    "wing": wing, "room": room, "drawers": size, "share": rounded(share),
                }),
            ));
        }
    }
    flat.sort_by_key(|(size, _)| *size);
    json!({
        "total_drawers": total, "wings": wings.len(), "distinct_rooms": names.len(),
        "generic_drawers": generic,
        "generic_share": rounded(generic as f64 / total.max(1) as f64),
        "flat_wings": flat.into_iter().map(|(_, f)| f).collect::<Vec<_>>(),
    })
}

/// Names that are spelled in more than one way.
fn spellings<'a>(names: impl Iterator<Item = &'a String>) -> Vec<BTreeSet<&'a String>> {
    let mut groups: BTreeMap<String, BTreeSet<&String>> = BTreeMap::new();
    for name in names {
        groups.entry(drift_key(name)).or_default().insert(name);
    }
    groups.into_values().filter(|g| g.len() > 1).collect()
}

fn naming(wings: &Rooms, projects: &BTreeMap<String, BTreeMap<String, i64>>) -> Value {
    let drift = spellings(wings.keys());
    let room_drift: Vec<Value> = spellings(wings.values().flat_map(BTreeMap::keys))
        .into_iter()
        .map(|rooms| {
            let within = wings.iter().filter(|(_, r)| rooms.iter().any(|n| r.contains_key(*n)));
            json!({"rooms": rooms, "wings": within.map(|(w, _)| w).collect::<Vec<_>>()})
        })
        .collect();
    let mut nested = Vec::new();
    for a in wings.keys() {
        for b in wings.keys().filter(|b| *b != a) {
            let (short, long) = (wing_slug(a), wing_slug(b));
            let inside = long.strip_prefix(&short).is_some_and(|r| r.starts_with('_'));
            if !short.is_empty() && inside && drift_key(a) != drift_key(b) {
                nested.push([a, b]);
            }
        }
    }
    let size = |wing: &String| wings.get(wing).map_or(0, |r| r.values().sum::<i64>());
    let tiny: Vec<&String> = wings.keys().filter(|w| size(w) <= TINY).collect();
    let mut mixed: Vec<(i64, Value)> = projects
        .iter()
        .filter(|(wing, projects)| projects.len() >= 5 && size(wing) >= 500)
        .map(|(wing, projects)| {
            let mut top: Vec<_> = projects.iter().collect();
            top.sort_by_key(|(name, n)| (-**n, *name));
            top.truncate(5);
            (
                -size(wing),
                json!({
                    "wing": wing, "projects": projects.len(), "drawers": size(wing), "top": top,
                }),
            )
        })
        .collect();
    mixed.sort_by_key(|(size, _)| *size);
    json!({
        "wing_drift": drift, "wing_prefix_pairs": nested, "room_drift": room_drift,
        "tiny_wings": tiny, "mixed_wings": mixed.into_iter().map(|(_, m)| m).collect::<Vec<_>>(),
    })
}

fn names(value: &Value) -> Vec<String> {
    let text = |v: &Value| v.as_str().map_or_else(|| v.to_string(), str::to_owned);
    value.as_array().into_iter().flatten().map(text).collect()
}

/// What stands out, in sentences, with the command that helps.
fn findings(report: &Value) -> Vec<(&'static str, String)> {
    let mut out = Vec::new();
    let (rooms, naming) = (&report["rooms"], &report["naming"]);
    let (tunnels, facts) = (&report["tunnels"], &report["knowledge_graph"]);
    if rooms["generic_share"].as_f64() >= Some(0.5) {
        out.push((
            "rooms",
            format!(
                "{} of {} drawers ({}) are in rooms that any project has, so rooms tell little. \
             Run `rustypalace rooms propose --wing WING`.",
                rooms["generic_drawers"],
                rooms["total_drawers"],
                percent(&rooms["generic_share"])
            ),
        ));
    }
    for flat in rooms["flat_wings"].as_array().into_iter().flatten().take(3) {
        out.push((
            "rooms",
            format!(
                "{} has {} of its {} drawers in {}.",
                names(&json!([flat["wing"]]))[0],
                percent(&flat["share"]),
                flat["drawers"],
                names(&json!([flat["room"]]))[0]
            ),
        ));
    }
    let drift = naming["wing_drift"].as_array().into_iter().flatten();
    out.extend(drift.map(|group| {
        let text = "One wing is spelled in several ways";
        (
            "naming",
            format!("{text}: {}. Run `rustypalace wings normalize`.", list(&names(group), 6)),
        )
    }));
    let drift: Vec<&Value> = naming["room_drift"].as_array().into_iter().flatten().collect();
    for group in drift.iter().take(5) {
        out.push((
            "naming",
            format!(
                "One room is spelled in several ways: {} (in {}).",
                list(&names(&group["rooms"]), 6),
                list(&names(&group["wings"]), 4)
            ),
        ));
    }
    if drift.len() > 5 {
        out.push(("naming", format!("{} more rooms are; see --json.", drift.len() - 5)));
    }
    let nested = naming["wing_prefix_pairs"].as_array().into_iter().flatten();
    let nested: Vec<String> = nested.map(|p| names(p).join(" / ")).collect();
    if !nested.is_empty() {
        out.push((
            "naming",
            format!("Perhaps one project twice: {}. Not scored.", list(&nested, 5)),
        ));
    }
    for mixed in naming["mixed_wings"].as_array().into_iter().flatten().take(4) {
        let wing = mixed["wing"].as_str().unwrap_or("");
        out.push((
            "naming",
            format!(
                "{wing} holds chats of {} projects in {} drawers. \
             Run `rustypalace wings split {}`.",
                mixed["projects"],
                mixed["drawers"],
                wing_option(wing)
            ),
        ));
    }
    let tiny = names(&naming["tiny_wings"]);
    if tiny.len() >= 3 {
        out.push((
            "naming",
            format!("{} wings have {TINY} drawers or fewer: {}.", tiny.len(), list(&tiny, 6)),
        ));
    }
    if tunnels["artifact_share"].as_f64() >= Some(0.1) {
        out.push((
            "tunnels",
            format!(
                "{} of {} tunnels are of no use: {} lead to a wing that is gone, {} repeat another \
             and {} are on a name that says nothing. Run `rustypalace tunnels prune`.",
                tunnels["artifacts"],
                tunnels["total"],
                tunnels["dangling"],
                tunnels["duplicates"],
                tunnels["generic"]
            ),
        ));
    }
    let unlinked = names(&tunnels["unlinked_wings"]);
    if !unlinked.is_empty() {
        out.push((
            "tunnels",
            format!(
                "{} of {} wings that share names with others have no tunnel: {}. \
             Run `rustypalace tunnels propose`.",
                unlinked.len(),
                tunnels["linkable_wings"],
                list(&unlinked, 6)
            ),
        ));
    }
    if tunnels["never_followed_share"].as_f64() >= Some(0.9) {
        out.push((
            "tunnels",
            format!(
                "{} of {} tunnels were never followed. Not scored.",
                tunnels["never_followed"], tunnels["total"]
            ),
        ));
    }
    if facts["triples"].as_i64() > Some(0) && facts["predicate_reuse"].as_f64() < Some(0.5) {
        out.push((
            "knowledge graph",
            format!(
                "{} current facts use {} predicates, {} of them once, so facts are hard to find by \
             relation. Run `rustypalace kg normalize`.",
                facts["current_facts"], facts["distinct_predicates"], facts["one_off_predicates"]
            ),
        ));
    }
    out
}

impl Palace {
    pub async fn audit(&self) -> Result<Value> {
        let wings = self.store.taxonomy().await?;
        let mut projects: BTreeMap<String, BTreeMap<String, i64>> = BTreeMap::new();
        let known: BTreeSet<String> = wings.keys().cloned().collect();
        let chats = json!({"source_file": {"$contains": ".claude"}});
        for (key, n) in self.store.group(&["wing", "source_file"], Some(chats)).await? {
            if let Some(project) = project_key(&key[1]) {
                let project = wing_of(&project, &known).0;
                *projects.entry(key[0].clone()).or_default().entry(project).or_default() += n;
            }
        }

        let tunnels = graph::list_tunnels(&self.store, None).await?;
        let shared = graph::shared_entities(&self.store).await?;
        let Judged { generic, dangling, duplicates, kept } =
            judge(&tunnels, wings.keys(), shared.keys());
        let linked: BTreeSet<String> = kept
            .iter()
            .flat_map(|t| [&t["source"], &t["target"]])
            .map(|end| wing_slug(end["wing"].as_str().unwrap_or("")))
            .collect();
        let linkable: BTreeSet<&String> =
            shared.values().flat_map(BTreeMap::keys).filter(|w| wings.contains_key(*w)).collect();
        let unlinked: Vec<&&String> =
            linkable.iter().filter(|w| !linked.contains(&wing_slug(w))).collect();
        let share = |n: usize, of: usize| n as f64 / of.max(1) as f64;
        let useless = generic + dangling + duplicates;
        let unused = tunnels.iter().filter(|t| t["access_count"] == 0).count();
        let coverage = 1.0 - share(unlinked.len(), linkable.len());
        let sound = 1.0 - share(useless, tunnels.len());

        let (rooms, naming) = (rooms(&wings), naming(&wings, &projects));
        let stats = Graph::new(&self.store).predicates().await?;
        let current: i64 = stats.iter().map(|(_, n)| n).sum();
        let mut facts = Graph::new(&self.store).stats().await?;
        let once = stats.iter().filter(|(_, n)| *n == 1);
        let reuse = if current == 0 { 0.0 } else { 1.0 - stats.len() as f64 / current as f64 };
        facts.as_object_mut().expect("stats are an object").shift_remove("relationship_types");
        facts["distinct_predicates"] = stats.len().into();
        facts["one_off_predicates"] = once.clone().count().into();
        facts["one_off_sample"] = once.take(MOST).map(|(p, _)| p.as_str()).collect();
        facts["predicate_reuse"] = rounded(reuse).into();

        let filled = rooms["total_drawers"] != 0;
        let length = |key: &str| naming[key].as_array().map_or(0, Vec::len) as i64;
        let drift = length("wing_drift") + length("room_drift") + length("mixed_wings");
        let mut scores = json!({
            "rooms": filled.then(|| score(1.0 - rooms["generic_share"].as_f64().unwrap_or(0.0))),
            "naming": filled.then(|| (100 - 10 * drift).max(0)),
            "tunnels": (!tunnels.is_empty() || !linkable.is_empty())
                .then(|| score(sound * coverage)),
            "knowledge_graph": (facts["triples"] != 0).then(|| score(reuse)),
        });
        let present: Vec<i64> =
            scores.as_object().into_iter().flatten().filter_map(|(_, v)| v.as_i64()).collect();
        let overall = present.iter().sum::<i64>() as f64 / present.len().max(1) as f64;
        scores["overall"] = json!((!present.is_empty()).then(|| overall.round() as i64));
        let hallways = graph::list_hallways(&self.store, None, 0, 0).await?;
        let mut report = json!({
            "scores": scores, "rooms": rooms, "naming": naming,
            "tunnels": {
                "total": tunnels.len(), "artifacts": useless, "generic": generic,
                "dangling": dangling, "duplicates": duplicates,
                "artifact_share": rounded(share(useless, tunnels.len())),
                "never_followed": unused,
                "never_followed_share": rounded(share(unused, tunnels.len())),
                "linkable_wings": linkable.len(), "unlinked_wings": unlinked,
                "coverage": rounded(coverage),
            },
            "hallways": {"total": hallways["total"]}, "knowledge_graph": facts,
        });
        let found = findings(&report);
        report["findings"] =
            found.iter().map(|(layer, text)| json!({"layer": layer, "text": text})).collect();
        Ok(report)
    }
}

/// The report as text for a person.
pub fn render(report: &Value) -> String {
    const LAYERS: [(&str, &str); 5] = [
        ("overall", "the average of the others"),
        ("rooms", "drawers outside rooms that any project has"),
        ("naming", "wings and rooms with one spelling and one project"),
        ("tunnels", "useful tunnels, and wings that they reach"),
        ("knowledge_graph", "facts that share their predicate with others"),
    ];
    let mut out = String::new();
    for (key, meaning) in LAYERS {
        let score = report["scores"][key].as_i64();
        let number = score.map_or("n/a".into(), |s| s.to_string());
        let filled = score.unwrap_or(0) as usize / 10;
        let bar = "#".repeat(filled) + &".".repeat(10 - filled);
        let _ = writeln!(out, "  {:<16}{number:>4}  {bar}  {meaning}", key.replace('_', " "));
    }
    let rooms = &report["rooms"];
    let _ = writeln!(
        out,
        "\n  {} drawers, {} wings, {} rooms, {} tunnels, {} hallways, {} facts\n",
        rooms["total_drawers"],
        rooms["wings"],
        rooms["distinct_rooms"],
        report["tunnels"]["total"],
        report["hallways"]["total"],
        report["knowledge_graph"]["triples"]
    );
    let findings = report["findings"].as_array().cloned().unwrap_or_default();
    for f in &findings {
        let text = |key: &str| f[key].as_str().unwrap_or("").to_owned();
        let _ = writeln!(out, "  {}: {}", text("layer"), text("text"));
    }
    if findings.is_empty() {
        out += "  Nothing stands out.\n";
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_drift() {
        assert_eq!(drift_key("Release-3.6.0"), drift_key("release_3_6_0"));
        assert_eq!(drift_key("tests"), drift_key("test"));
        assert_ne!(drift_key("bus"), drift_key("bu"));
        let wing = |rooms: &[(&str, i64)]| -> BTreeMap<String, i64> {
            rooms.iter().map(|(r, n)| ((*r).to_owned(), *n)).collect()
        };
        let wings: Rooms = [
            ("my-app".to_owned(), wing(&[("general", 95), ("test", 5)])),
            ("my_app".to_owned(), wing(&[("tests", 1)])),
            ("my_app_web".to_owned(), wing(&[("ui", 900)])),
        ]
        .into();
        let r = rooms(&wings);
        assert_eq!((&r["generic_drawers"], &r["total_drawers"]), (&json!(95), &json!(1001)));
        assert_eq!(r["flat_wings"][0]["wing"], "my_app_web");
        assert_eq!(r["flat_wings"][1]["share"], 0.95);
        let many = (0..5).map(|i| (format!("p{i}"), 10)).collect();
        let n = naming(&wings, &[("my_app_web".to_owned(), many)].into());
        assert_eq!(n["wing_drift"], json!([["my-app", "my_app"]]));
        assert_eq!(n["room_drift"][0]["rooms"], json!(["test", "tests"]));
        assert_eq!(n["tiny_wings"], json!(["my_app"]));
        assert_eq!(n["wing_prefix_pairs"].as_array().unwrap().len(), 2);
        assert_eq!(n["mixed_wings"][0]["projects"], 5);
    }
}
