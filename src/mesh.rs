//! Keeps the logstreams of palaces on several machines the same, over HTTP.
//!
//! Every replica asks its peers what they have and fetches what it lacks, so two replicas that
//! ask each other agree without a leader. The addresses, the messages and `peers.json` are those
//! of Python MemPalace, so the two programs can sync with each other. As there, only events and
//! artifacts travel. Machines that should share drawers can use one PostgreSQL database.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use crate::logstream::MAX_SEQ;
use crate::palace::Palace;
use crate::store::Query;
use crate::text::now_z;

const PAGE: i64 = 500;
/// Pages fetched for one origin in one round. The next round carries on.
const MAX_PAGES: usize = 200;
/// Room for a full page of the largest events.
const MAX_ANSWER: usize = 256 << 20;

#[derive(Clone)]
pub struct Peer {
    pub name: String,
    pub url: String,
    pub token: String,
    pub token_file: Option<PathBuf>,
}

impl Peer {
    /// The key to send. A file is read every time, so that a new key needs no restart.
    fn key(&self) -> Result<String> {
        let Some(path) = &self.token_file else { return Ok(self.token.clone()) };
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("cannot read token_file {}", path.display()))?;
        let key = text.trim_end_matches(['\r', '\n']);
        ensure!(!key.trim().is_empty(), "token_file {} is empty", path.display());
        Ok(key.to_owned())
    }
}

/// Reads `peers.json`. No file means no peers.
pub fn peers(palace: &Palace) -> Result<Vec<Peer>> {
    let path = palace.store.settings.peers_file();
    let raw = match std::fs::read(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
        other => other.with_context(|| format!("cannot read {}", path.display()))?,
    };
    let folder = path.parent().unwrap_or(&path);
    let read = || {
        let data: Value = serde_json::from_slice(&raw)?;
        let list = data["peers"].as_array().context("it needs a list named peers")?;
        let one = |peer: &Value| {
            let text = |key: &str| peer[key].as_str().unwrap_or_default().trim().to_owned();
            let (url, token) = (text("url"), text("token"));
            ensure!(!url.is_empty(), "every peer needs a url");
            let file = text("token_file");
            ensure!(token.is_empty() || file.is_empty(), "{url} sets both token and token_file");
            let token_file = (!file.is_empty()).then(|| match file.strip_prefix("~/") {
                Some(rest) => dirs::home_dir().unwrap_or_default().join(rest),
                None => folder.join(&file),
            });
            let name = Some(text("name")).filter(|n| !n.is_empty()).unwrap_or(url.clone());
            Ok(Peer { name, url, token, token_file })
        };
        list.iter().map(one).collect::<Result<Vec<_>>>()
    };
    read().with_context(|| format!("{} is malformed", path.display()))
}

struct Link {
    client: reqwest::Client,
    base: String,
    key: String,
}

impl Link {
    fn open(peer: &Peer) -> Result<Self> {
        // A redirect would hand the key to another server.
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(60))
            .build()?;
        Ok(Self { client, base: peer.url.trim_end_matches('/').to_owned(), key: peer.key()? })
    }

    async fn get(&self, path: &str, query: &[(&str, String)]) -> Result<Value> {
        let mut request = self.client.get(format!("{}{path}", self.base)).query(query);
        if !self.key.is_empty() {
            request = request.bearer_auth(&self.key);
        }
        let response = request.send().await.map_err(|e| e.without_url())?;
        ensure!(response.status().is_success(), "{path} answered {}", response.status());
        let (mut body, mut parts) = (Vec::new(), response.bytes_stream());
        while let Some(part) = parts.next().await {
            body.extend_from_slice(&part?);
            ensure!(body.len() <= MAX_ANSWER, "{path} sent too much");
        }
        serde_json::from_slice(&body).with_context(|| format!("{path} did not answer with JSON"))
    }
}

/// Fetches what one peer has and this palace lacks. An event is added only after its artifacts,
/// and adding twice changes nothing, so a round that breaks off is finished by the next one.
pub async fn pull(palace: &Palace, peer: &Peer) -> Result<Value> {
    let (link, log) = (Link::open(peer)?, palace.log());
    let remote = link.get("/sync/version_vector", &[]).await?;
    let theirs = remote["version_vector"].as_object().context("version_vector is not an object")?;
    let (own, ours) = (log.replica().await?, log.version_vector().await?);
    let (mut events, mut artifacts, mut origins) = (0, 0, Map::new());
    for (origin, top) in theirs {
        let top = top.as_i64().filter(|n| (0..=MAX_SEQ).contains(n));
        let top = top.with_context(|| format!("version_vector[{origin:?}] is not a number"))?;
        if *origin == own {
            continue;
        }
        let mut after = ours.get(origin).and_then(Value::as_i64).unwrap_or(0);
        let mut pulled = 0;
        for _ in 0..MAX_PAGES {
            if after >= top {
                break;
            }
            let query = [
                ("origin", origin.clone()),
                ("after", after.to_string()),
                ("limit", PAGE.to_string()),
            ];
            let page = link.get("/sync/ops", &query).await?;
            let page = page["events"].as_array().context("events is not a list")?;
            if page.is_empty() {
                break;
            }
            for event in page {
                // A peer that keeps sending the same page would hold this round for ever.
                let seq = event["origin_seq"].as_i64().filter(|n| *n > after);
                let seq = seq.with_context(|| format!("{origin} did not go on after {after}"))?;
                for id in event["artifact_ids"].as_array().into_iter().flatten() {
                    let id = id.as_str().context("an artifact id is not a string")?;
                    if log.has_artifact(id).await? {
                        continue;
                    }
                    let found = link.get("/sync/artifact", &[("id", id.to_owned())]).await?;
                    if log.apply_artifact(&found["artifact"]).await? {
                        artifacts += 1;
                    }
                }
                if log.apply_event(event, origin).await? {
                    pulled += 1;
                }
                after = seq;
            }
        }
        if pulled > 0 {
            events += pulled;
            origins.insert(origin.clone(), pulled.into());
        }
    }
    Ok(json!({
        "peer_name": peer.name, "peer_url": peer.url, "peer_replica": remote["replica_id"],
        "pulled_events": events, "pulled_artifacts": artifacts, "per_origin": origins,
        "remote_version_vector": theirs, "remote_profile": remote["profile"],
        "remote_profiles": remote["profiles"],
    }))
}

/// Pulls from every peer once and records how it went. A peer that is down does not stop the rest.
pub async fn round(palace: &Palace) -> Result<Vec<Value>> {
    let peers = peers(palace)?;
    if peers.is_empty() {
        return Ok(vec![]);
    }
    let before = state(palace).await?;
    let (mut known, mut statuses) = (object(&before["profiles"]), Map::new());
    let mut out = Vec::new();
    for peer in peers {
        let mut status = object(&before["peers"][&peer.name]);
        status.insert("url".into(), peer.url.as_str().into());
        let result = match pull(palace, &peer).await {
            Ok(done) => {
                status.extend(object(&json!({
                    "replica_id": done["peer_replica"], "reachable": true, "last_error": null,
                    "last_success_at": now_z(), "last_pulled_events": done["pulled_events"],
                    "last_pulled_artifacts": done["pulled_artifacts"],
                    "remote_version_vector": done["remote_version_vector"],
                })));
                let mut told = object(&done["remote_profiles"]);
                if let Some(id) =
                    done["peer_replica"].as_str().filter(|_| done["remote_profile"].is_object())
                {
                    status.insert("profile".into(), done["remote_profile"].clone());
                    told.insert(id.to_owned(), done["remote_profile"].clone());
                }
                learn(&mut known, told);
                done
            }
            Err(e) => {
                let error = format!("{e:#}");
                status.extend(object(&json!({
                    "reachable": false, "last_error": error, "last_error_at": now_z(),
                })));
                json!({"peer_name": peer.name, "peer_url": peer.url, "error": error})
            }
        };
        statuses.insert(peer.name, status.into());
        out.push(result);
    }
    let state = json!({"peers": statuses, "profiles": known, "written_at": now_z()});
    palace.set_setting("mesh", state).await?;
    Ok(out)
}

/// Keeps the newest description of each replica.
fn learn(known: &mut Map<String, Value>, told: Map<String, Value>) {
    for (origin, profile) in told {
        let at = |p: &Value| p["advertised_at"].as_str().unwrap_or_default().to_owned();
        if profile.is_object() && known.get(&origin).is_none_or(|have| at(have) < at(&profile)) {
            known.insert(origin, profile);
        }
    }
}

fn object(value: &Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

async fn state(palace: &Palace) -> Result<Value> {
    Ok(palace.setting("mesh").await?.unwrap_or_default())
}

/// What this palace tells its peers about itself.
async fn profile(palace: &Palace) -> Result<Value> {
    let drawers = palace.store.count(&Query::default()).await?;
    let own = palace.log().replica().await?;
    let mut roles = vec!["replica", "compute"];
    if palace.log().version_vector().await?.contains_key(&own) {
        roles.push("agents");
    }
    Ok(json!({
        "roles": roles, "drawers": drawers, "advertised_at": now_z(),
        "accelerator": {"provider": "CPU", "embedder": palace.store.settings.embedder_name()},
        "hardware": format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
    }))
}

async fn profiles(palace: &Palace, own: &str, profile: &Value) -> Result<Value> {
    let mut known = object(&state(palace).await?["profiles"]);
    known.insert(own.to_owned(), profile.clone());
    Ok(known.into())
}

/// Answers a peer. `None` when the path is not one of these.
pub async fn answer(
    palace: &Palace,
    path: &str,
    query: &Map<String, Value>,
) -> Result<Option<Value>> {
    let log = palace.log();
    let text = |key: &str| query.get(key).and_then(Value::as_str).unwrap_or_default();
    let number = |key: &str, other: i64| match text(key) {
        "" => Ok(other),
        given => given.parse::<i64>().with_context(|| format!("{key} is not a number")),
    };
    Ok(Some(match path {
        "version_vector" => {
            let (own, profile) = (log.replica().await?, profile(palace).await?);
            json!({
                "replica_id": own, "version_vector": log.version_vector().await?,
                "profiles": profiles(palace, &own, &profile).await?, "profile": profile,
            })
        }
        "ops" => {
            let origin = text("origin");
            let events =
                log.operations(origin, number("after", 0)?, number("limit", PAGE)?).await?;
            json!({"origin": origin, "count": events.len(), "events": events})
        }
        "artifact" => match log.get_artifact(text("id")).await? {
            Some(artifact) => json!({"artifact": artifact}),
            None => bail!("no such artifact"),
        },
        "peers" => estate(palace).await?,
        _ => return Ok(None),
    }))
}

/// Who the peers are and how the last sync with each went. Keys are never part of it.
pub async fn estate(palace: &Palace) -> Result<Value> {
    let (log, state) = (palace.log(), state(palace).await?);
    let (own, vector) = (log.replica().await?, log.version_vector().await?);
    let mut named = vec![own.clone()];
    let mut list = Vec::new();
    for peer in peers(palace)? {
        let mut entry = object(&json!({"name": peer.name}));
        entry.extend(object(&state["peers"][&peer.name]));
        entry.insert("url".into(), peer.url.into());
        named.extend(entry.get("replica_id").and_then(Value::as_str).map(str::to_owned));
        list.push(entry);
    }
    let unnamed: Vec<&String> = vector.keys().filter(|k| !named.contains(k)).collect();
    let profile = profile(palace).await?;
    let profiles = profiles(palace, &own, &profile).await?;
    Ok(json!({
        "self": {
            "replica_id": own, "name": palace.store.settings.host_name(),
            "version_vector": vector, "profile": profile,
        },
        "peers": list, "unnamed_origins": unnamed, "origin_profiles": profiles,
        "sync_interval_s": palace.store.settings.sync_interval,
        "estate_source": {"published_at": state["written_at"]},
    }))
}

/// Syncs again and again until stopped. `peers.json` is read every time, so peers can be added
/// while the server runs.
pub async fn run(palace: Arc<Palace>, stop: CancellationToken) {
    let wait = Duration::from_secs_f64(palace.store.settings.sync_interval.clamp(1.0, 86_400.0));
    let mut said = String::new();
    loop {
        tokio::select! {
            _ = stop.cancelled() => return,
            _ = tokio::time::sleep(wait) => {}
        }
        let done = tokio::select! {
            _ = stop.cancelled() => return,
            done = round(&palace) => done,
        };
        // The same trouble is logged once, and not on every round.
        let mut trouble = String::new();
        match done {
            Err(e) => trouble = format!("peer sync: {e:#}"),
            Ok(results) => {
                for r in results {
                    let name = r["peer_name"].as_str().unwrap_or_default();
                    if let Some(error) = r["error"].as_str() {
                        trouble += &format!("peer sync with {name}: {error}\n");
                    } else if r["pulled_events"] != 0 {
                        tracing::info!("peer sync with {name}: {} new events", r["pulled_events"]);
                    }
                }
            }
        }
        if trouble != said && !trouble.is_empty() {
            tracing::warn!("{}", trouble.trim_end());
        }
        said = trouble;
    }
}
