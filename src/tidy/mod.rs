//! Reorganises a palace after mining. Each command first shows or saves what it would do, and
//! changes the palace only when it is told to. A change is one transaction.

pub mod audit;
pub mod facts;
pub mod links;
pub mod rooms;
pub mod summaries;
pub mod wings;

use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use crate::graph;
use crate::mine::Busy;
use crate::mine::registry::write_json;
use crate::palace::Palace;
use crate::store::{Query, Store};
use crate::text::canonical_wing;

/// The file where a plan waits for the user to read and change it.
fn plan_path(store: &Store, name: &str) -> PathBuf {
    let plans = store.settings.state_dir().join("plans").join(&store.palace_key);
    plans.join(format!("{name}.json"))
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

impl Palace {
    /// Works out the hallways of one wing, or of all, however large they are.
    pub async fn rebuild_hallways(&self, wing: Option<&str>) -> Result<()> {
        let _lock = self.store.mining_lock().await?.ok_or(Busy)?;
        let wings = match wing {
            Some(wing) => vec![canonical_wing(wing)?],
            None => self.store.taxonomy().await?.into_keys().collect(),
        };
        for wing in wings {
            graph::rebuild_hallways(&self.store, &wing).await?;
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
        let (mut built, mut skipped) = (Map::new(), Vec::new());
        for wing in wings {
            let size = self.store.count(&Query::filter(json!({"wing": wing}))).await?;
            if most > 0 && size > most {
                skipped.push(wing);
            } else {
                let count = graph::rebuild_hallways(&self.store, wing).await?;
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
