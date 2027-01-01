//! Reorganises a palace after mining. Each command first shows or saves what it would do, and
//! changes the palace only when it is told to. A change is one transaction.

pub mod audit;
pub mod facts;
pub mod links;
pub mod rooms;
pub mod summaries;
pub mod wings;

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use crate::graph;
use crate::local::links::rename_wings;
use crate::local::{Retag, blocking};
use crate::mine::registry::write_json;
use crate::mine::{self, Busy};
use crate::palace::Palace;
use crate::store::{Query, Rows, Store};

/// The file where a plan waits for the user to read and change it.
fn plan_path(store: &Store, name: &str) -> PathBuf {
    let plans = store.settings.state_dir().join("plans").join(&store.palace_key);
    plans.join(format!("{}.json", name.replace(['/', '\\'], "_")))
}

fn save_plan(store: &Store, name: &str, plan: &impl Serialize) -> Result<PathBuf> {
    let path = plan_path(store, name);
    write_json(&path, &serde_json::to_value(plan)?)?;
    Ok(path)
}

fn load_plan<T: DeserializeOwned>(store: &Store, name: &str, first: &str) -> Result<T> {
    let path = plan_path(store, name);
    let text = std::fs::read(&path)
        .with_context(|| format!("there is no plan at {}; run `{first}` first", path.display()))?;
    serde_json::from_slice(&text).with_context(|| format!("{} is not valid", path.display()))
}

/// Names a wing on the command line, where a name after a space must not start with a hyphen.
fn wing_option(wing: &str) -> String {
    let sign = if wing.starts_with('-') { '=' } else { ' ' };
    format!("--wing{sign}{wing}")
}

/// Drawers of one collection that get another wing or room.
struct Move<'a> {
    store: &'a Store,
    filter: Value,
    rows: Rows<'a>,
    patch: Value,
}

/// Makes all moves in one transaction, and moves tunnels to the new names of their wings. `last`
/// runs right before the transaction ends. Returns how many drawers each move changed, and how
/// many tunnels changed.
async fn relocate(
    store: &Store,
    moves: &[Move<'_>],
    renames: &BTreeMap<String, String>,
    last: impl FnOnce() -> Result<()>,
) -> Result<(Vec<u64>, usize)> {
    if let Some(chroma) = &store.chroma {
        let moves: Vec<Retag> = moves
            .iter()
            .map(|m| Retag {
                collection: &m.store.settings.collection,
                filter: &m.filter,
                rows: m.rows,
                patch: &m.patch,
            })
            .collect();
        return blocking(|| {
            let mut tunnels = 0;
            let counts = chroma.retag(&moves, |_| {
                if !renames.is_empty() {
                    let local = &chroma.local;
                    local.drop_hallways(&renames.keys().collect::<Vec<_>>())?;
                    tunnels = local.change_tunnels(|all| Ok(rename_wings(all, renames)))?;
                }
                last()
            })?;
            Ok((counts, tunnels))
        });
    }
    let mut conn = store.conn().await?;
    let tx = conn.transaction().await?;
    let mut ledger = store.ledger(&tx).await?;
    let mut counts = Vec::new();
    for m in moves {
        counts.push(m.store.retag(&tx, &mut ledger, &m.filter, m.rows, &m.patch).await?);
    }
    let tunnels = match renames.is_empty() {
        true => 0,
        false => graph::rename_wings(store, &tx, renames).await?,
    };
    let settled = ledger.settle(store, &tx).await?;
    last()?;
    tx.commit().await?;
    store.remember_tallies(settled);
    Ok((counts, tunnels))
}

impl Palace {
    /// Works out the hallways of one wing, or of all, however large they are.
    pub async fn rebuild_hallways(&self, wing: Option<&str>) -> Result<()> {
        let _lock = self.store.mining_lock().await?.ok_or(Busy)?;
        let wings = match wing {
            Some(_) => self.store.wing(wing).await?.map(|w| w.names).unwrap_or_default(),
            None => self.store.taxonomy().await?.into_keys().collect(),
        };
        let names = mine::names(&self.store.settings);
        for wing in wings {
            graph::rebuild_hallways(&self.store, &wing, &names).await?;
        }
        Ok(())
    }

    /// Rebuilds hallways after drawers changed wing or room, except for wings that are too large
    /// to do that without being asked.
    pub(crate) async fn refresh_hallways(
        &self,
        wings: impl IntoIterator<Item = &str>,
    ) -> Result<Value> {
        let most = self.store.settings.hallway_max_drawers;
        let names = mine::names(&self.store.settings);
        let (mut built, mut skipped) = (Map::new(), Vec::new());
        for wing in wings {
            let size = self.store.count(&Query::filter(json!({"wing": wing}))).await?;
            if most > 0 && size > most {
                skipped.push(wing);
            } else {
                let count = graph::rebuild_hallways(&self.store, wing, &names).await?;
                built.insert(wing.to_owned(), count.into());
            }
        }
        let mut out = json!({ "rebuilt": built });
        if !skipped.is_empty() {
            out["too_large"] = json!(skipped);
            out["hint"] = "run `rustypalace hallways --rebuild --wing WING` for these".into();
        }
        Ok(out)
    }
}
