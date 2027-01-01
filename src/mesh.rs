//! Keeps the logstreams of palaces on several machines the same, over HTTP.
//!
//! Every replica asks its peers what they have and fetches what it lacks, so two replicas that
//! ask each other agree without a leader. The addresses, the messages and `peers.json` are those
//! of Python MemPalace, so the two programs can sync with each other. As there, only events and
//! artifacts travel. Machines that should share drawers can use one PostgreSQL database.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail, ensure};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use crate::logstream::{Logstream, MAX_SEQ, check_artifact, check_event};
use crate::palace::Palace;
use crate::sign::{self, Keys, Signer};
use crate::store::Query;
use crate::text::now_z;

const PAGE: i64 = 500;
/// Pages fetched for one origin in one round. The next round carries on.
const MAX_PAGES: usize = 200;
const MAX_ANSWER: usize = 256 << 20;
/// A page ends after the event with which it gets this long. JSON writes some characters as six,
/// so a page of the largest events could be longer than any peer accepts.
const FULL_PAGE: usize = 32 << 20;
/// How many of the events that were left out are named in a report.
const MAX_NAMED: usize = 20;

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

/// Reads `peers.json`: the peers, and the keys of machines that sign. No file means no peers.
pub fn peers(palace: &Palace) -> Result<(Vec<Peer>, Keys)> {
    let path = palace.store.settings.peers_file();
    let raw = match std::fs::read(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Default::default()),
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
        let peers = list.iter().map(one).collect::<Result<Vec<_>>>()?;
        anyhow::Ok((peers, sign::parse_keys(&data["keys"])?))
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

    /// Fetches the bytes of an answer.
    async fn fetch(&self, path: &str, query: &[(&str, String)]) -> Result<Answer> {
        let mut request = self.client.get(format!("{}{path}", self.base)).query(query);
        if !self.key.is_empty() {
            request = request.bearer_auth(&self.key);
        }
        let response = request.send().await.map_err(|e| e.without_url())?;
        let status = response.status();
        if matches!(status.as_u16(), 400 | 404) {
            return Ok(Answer::Refused(status));
        }
        ensure!(status.is_success(), "{path} answered {status}");
        let (mut body, mut parts) = (Vec::new(), response.bytes_stream());
        while let Some(part) = parts.next().await {
            body.extend_from_slice(&part?);
            if body.len() > MAX_ANSWER {
                return Ok(Answer::TooMuch);
            }
        }
        Ok(Answer::Body(body))
    }

    async fn get(&self, path: &str, query: &[(&str, String)]) -> Result<Value> {
        match self.fetch(path, query).await? {
            Answer::Body(body) => serde_json::from_slice(&body)
                .with_context(|| format!("{path} did not answer with JSON")),
            Answer::TooMuch => bail!("{path} sent too much"),
            Answer::Refused(status) => bail!("{path} answered {status}"),
        }
    }

    /// Fetches the next events of one machine. They are not read yet, so that one that cannot be
    /// read does not stand in the way of the others.
    async fn page(&self, origin: &str, after: i64, limit: &mut i64) -> Result<Vec<Box<RawValue>>> {
        #[derive(Deserialize)]
        struct Page {
            events: Vec<Box<RawValue>>,
        }
        const PATH: &str = "/sync/ops";
        loop {
            let query = [
                ("origin", origin.to_owned()),
                ("after", after.to_string()),
                ("limit", limit.to_string()),
            ];
            match self.fetch(PATH, &query).await? {
                Answer::Body(body) => {
                    let page: Page = serde_json::from_slice(&body)
                        .with_context(|| format!("{PATH} did not answer with a list of events"))?;
                    return Ok(page.events);
                }
                // Versions that do not limit the size of a page send fewer events when asked.
                Answer::TooMuch if *limit > 1 => *limit = (*limit / 8).max(1),
                Answer::TooMuch => bail!("{PATH} sent too much"),
                Answer::Refused(status) => bail!("{PATH} answered {status}"),
            }
        }
    }
}

enum Answer {
    Body(Vec<u8>),
    TooMuch,
    /// The peer says that there is no such thing.
    Refused(reqwest::StatusCode),
}

/// A peer that answered, and what it said it has.
struct Contact {
    link: Link,
    remote: Value,
    /// Off when the key of the machine that it says it is is known, and it does not have it.
    proven: bool,
}

impl Contact {
    async fn open(peer: &Peer, keys: &Keys) -> Result<Self> {
        let link = Link::open(peer)?;
        let nonce = hex::encode(rand::random::<[u8; 16]>());
        let query = [("challenge", nonce.clone())];
        // Only somebody who listed keys can use the answer.
        let query = if keys.is_empty() { &[][..] } else { &query };
        let remote = link.get("/sync/version_vector", query).await?;
        ensure!(remote["version_vector"].is_object(), "version_vector is not an object");
        let name = remote["replica_id"].as_str().unwrap_or_default();
        let proven =
            keys.get(name).is_none_or(|key| sign::is_proven(key, name, &nonce, &remote["proof"]));
        Ok(Self { link, remote, proven })
    }

    fn replica(&self) -> Option<&str> {
        self.remote["replica_id"].as_str().filter(|_| self.proven)
    }
}

/// Which peer is which machine, by the name of its replica. `now` and `before` hold what each
/// peer says now, and what it said when it was first met. When several claim one name, only the
/// one that had it before is believed, and if none had, nobody is.
fn owners<'a>(now: &[Option<&'a str>], before: &[Option<&'a str>]) -> HashMap<&'a str, usize> {
    let mut claims: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, (now, before)) in now.iter().zip(before).enumerate() {
        if let Some(name) = now.or(*before) {
            claims.entry(name).or_default().push(i);
        }
    }
    let settle = |(name, all): (&'a str, Vec<usize>)| {
        let had: Vec<usize> = all.iter().copied().filter(|i| before[*i] == Some(name)).collect();
        match (all.as_slice(), had.as_slice()) {
            ([one], _) | (_, [one]) => Some((name, *one)),
            _ => None,
        }
    };
    claims.into_iter().filter_map(settle).collect()
}

/// Whose events to take from a peer.
struct Terms<'a> {
    /// The replica that this peer is, if that is believed.
    direct: Option<&'a str>,
    /// Other machines that were reached in this round, and can speak for themselves.
    present: HashSet<&'a str>,
    /// The machines whose events must be signed, whoever they come from.
    keys: &'a Keys,
}

/// Fetches what one peer has and this palace lacks. An event is added only after its artifacts,
/// and adding twice changes nothing, so a round that breaks off is finished by the next one.
///
/// Events can also come from a machine that did not write them, which may have changed them or
/// made them up. So `read`, which says how far each machine's own word was read, only counts what
/// came from the machine itself, and nothing that others say can move it.
async fn pull(
    palace: &Palace,
    peer: &Peer,
    contact: &Contact,
    terms: &Terms<'_>,
    read: &mut Map<String, Value>,
) -> Result<Value> {
    let (link, log, remote) = (&contact.link, palace.log(), &contact.remote);
    let theirs = remote["version_vector"].as_object().context("version_vector is not an object")?;
    let (own, ours) = (log.replica().await?, log.version_vector().await?);
    let (mut events, mut artifacts, mut origins) = (0, 0, Map::new());
    let (mut skipped, mut unknown) = (Vec::new(), None);
    for (origin, top) in theirs {
        let top = top.as_i64().filter(|n| (0..=MAX_SEQ).contains(n));
        let top = top.with_context(|| format!("version_vector[{origin:?}] is not a number"))?;
        if *origin == own || terms.present.contains(origin.as_str()) {
            continue;
        }
        let direct = terms.direct == Some(origin.as_str());
        let have = ours.get(origin).and_then(Value::as_i64).unwrap_or(0);
        let mut after = have;
        if direct {
            after = read.get(origin).and_then(Value::as_i64).unwrap_or(0).min(have);
            if have > top {
                unknown = Some(format!(
                    "there are events here in the name of {}, up to number {have}, that it does \
                     not know: it only has {top}",
                    peer.name
                ));
            }
        }
        let (mut pulled, mut limit) = (0, PAGE);
        for _ in 0..MAX_PAGES {
            if after >= top {
                break;
            }
            let page = link.page(origin, after, &mut limit).await?;
            if page.is_empty() {
                break;
            }
            for raw in page {
                #[derive(Deserialize)]
                struct Place {
                    origin_seq: i64,
                }
                // A peer that keeps sending the same page would hold this round for ever.
                let place = serde_json::from_str::<Place>(raw.get()).ok();
                let seq = place.map(|p| p.origin_seq).filter(|n| *n > after);
                let seq = seq.with_context(|| format!("{origin} did not go on after {after}"))?;
                match take(&log, link, &raw, origin, direct, terms.keys).await? {
                    Ok((new, more)) => {
                        pulled += usize::from(new);
                        artifacts += more;
                    }
                    Err(why) => {
                        skipped.push(json!({"origin": origin, "seq": seq, "why": why.to_string()}));
                    }
                }
                after = seq;
                if direct {
                    read.insert(origin.clone(), after.into());
                }
            }
        }
        if pulled > 0 {
            events += pulled;
            origins.insert(origin.clone(), pulled.into());
        }
    }
    let count = skipped.len();
    skipped.truncate(MAX_NAMED);
    Ok(json!({
        "peer_name": peer.name, "peer_url": peer.url, "peer_replica": remote["replica_id"],
        "pulled_events": events, "pulled_artifacts": artifacts, "per_origin": origins,
        "skipped_events": count, "skipped": skipped, "warning": unknown,
        "remote_version_vector": theirs, "remote_profile": remote["profile"],
        "remote_profiles": remote["profiles"],
    }))
}

/// Adds one event and its artifacts. The inner error says why the event can never be added, and
/// the outer one that something else went wrong, so that it should be tried again.
async fn take(
    log: &Logstream<'_>,
    link: &Link,
    raw: &RawValue,
    origin: &str,
    direct: bool,
    keys: &Keys,
) -> Result<Result<(bool, usize)>> {
    let event = serde_json::from_str(raw.get()).map_err(anyhow::Error::from);
    let event = match event.and_then(|e: Value| check_event(&e, origin)) {
        Ok(event) => event,
        Err(e) => return Ok(Err(e)),
    };
    let hashes = match keys.get(origin).map(|key| sign::verify(key, &event)).transpose() {
        Ok(hashes) => hashes,
        Err(e) => return Ok(Err(e)),
    };
    // A signed event is the word of its machine, whoever passed it on.
    let direct = direct || hashes.is_some();
    let mut added = 0;
    for id in event["artifact_ids"].as_array().into_iter().flatten().filter_map(Value::as_str) {
        let have = match direct {
            // Another machine may have sent something else under this id.
            true => log.get_artifact(id).await?,
            false if log.has_artifact(id).await? => continue,
            false => None,
        };
        let signed = hashes.as_ref().and_then(|hashes| hashes.get(id));
        if signed.is_some() && signed == have.as_ref().map(|have| &have["sha256"]) {
            continue;
        }
        let Answer::Body(body) = link.fetch("/sync/artifact", &[("id", id.to_owned())]).await?
        else {
            return Ok(Err(anyhow!("its artifact {id:?} cannot be fetched")));
        };
        let found = serde_json::from_slice::<Value>(&body).map_err(anyhow::Error::from);
        let checked = found.and_then(|found| {
            let checked = check_artifact(&found["artifact"])?;
            let right = hashes.as_ref().is_none_or(|h| h.get(id) == Some(&checked["sha256"]));
            ensure!(checked["id"] == id && right, "another artifact came in place of {id:?}");
            Ok(checked)
        });
        match (checked, have) {
            (Ok(new), Some(old)) if new["sha256"] == old["sha256"] => {}
            (Ok(new), Some(old)) => {
                if new["origin_replica"] != origin || old["origin_replica"] != origin {
                    return Ok(Err(anyhow!("there is another artifact {id:?} here")));
                }
                tracing::warn!("artifact {id:?} was not what {origin:?} wrote, and is replaced");
                log.drop_artifact(id).await?;
                added += usize::from(log.store_artifact(&new).await?);
            }
            (Ok(artifact), None) => added += usize::from(log.store_artifact(&artifact).await?),
            (Err(e), _) => return Ok(Err(e)),
        }
    }
    Ok(Ok((log.store_event(&event, direct).await?, added)))
}

/// Pulls from one address that is not in `peers.json`. Nothing is known about who answers there, so
/// its word about any machine counts no more than that of others.
pub async fn pull_once(palace: &Palace, peer: &Peer) -> Result<Value> {
    let (_, keys) = peers(palace)?;
    let contact = Contact::open(peer, &keys).await?;
    let terms = Terms { direct: None, present: HashSet::new(), keys: &keys };
    pull(palace, peer, &contact, &terms, &mut Map::new()).await
}

/// Pulls from every peer once and records how it went. A peer that is down does not stop the rest.
pub async fn round(palace: &Palace) -> Result<Vec<Value>> {
    let (peers, keys) = peers(palace)?;
    if peers.is_empty() {
        return Ok(vec![]);
    }
    let before = state(palace).await?;
    let (mut known, mut statuses) = (object(&before["profiles"]), Map::new());
    let mut read = object(&before["read"]);
    let mut pinned = object(&before["pinned"]);
    pinned.retain(|name, _| keys.contains_key(name));
    for (name, key) in &keys {
        // What came before the key was known is read again, now with its signature.
        let key = Value::from(hex::encode(key));
        if pinned.get(name) != Some(&key) {
            read.remove(name);
            pinned.insert(name.clone(), key);
        }
    }
    // All are asked first, to know which machines can speak for themselves.
    let contacts =
        futures_util::future::join_all(peers.iter().map(|p| Contact::open(p, &keys))).await;
    let now: Vec<_> = contacts.iter().map(|c| c.as_ref().ok()?.replica()).collect();
    let was: Vec<_> =
        peers.iter().map(|p| before["peers"][&p.name]["replica_id"].as_str()).collect();
    let owners = owners(&now, &was);
    let mut out = Vec::new();
    for (i, (peer, contact)) in peers.iter().zip(&contacts).enumerate() {
        let mut status = object(&before["peers"][&peer.name]);
        status.insert("url".into(), peer.url.as_str().into());
        let believed = now[i].is_none_or(|name| owners.get(name) == Some(&i));
        let done = match contact {
            Err(e) => Err(anyhow!("{e:#}")),
            Ok(contact) => {
                let others = owners.iter().filter(|(_, at)| **at != i && contacts[**at].is_ok());
                let present = others.map(|(name, _)| *name).collect();
                let terms = Terms { direct: now[i].filter(|_| believed), present, keys: &keys };
                pull(palace, peer, contact, &terms, &mut read).await
            }
        };
        let result = match done {
            Ok(mut done) => {
                if !believed {
                    done["warning"] = format!(
                        "it says that it is {}, and so does another peer. If both are one machine, \
                         keep one of them in peers.json. Otherwise one of them is not what it says",
                        now[i].unwrap_or_default()
                    )
                    .into();
                }
                if contact.as_ref().is_ok_and(|c| !c.proven) {
                    done["warning"] = "it says that it is a machine whose key is in peers.json, \
                                       but it does not have that key"
                        .into();
                }
                status.extend(object(&json!({
                    "replica_id": now[i].filter(|_| believed), "reachable": true, "last_error": null,
                    "last_success_at": now_z(), "last_pulled_events": done["pulled_events"],
                    "last_pulled_artifacts": done["pulled_artifacts"],
                    "last_skipped": done["skipped"], "warning": done["warning"],
                    "remote_version_vector": done["remote_version_vector"],
                })));
                let mut told = object(&done["remote_profiles"]);
                if let Some(id) = now[i].filter(|_| believed && done["remote_profile"].is_object())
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
                    "reachable": contact.is_ok(), "last_error": error, "last_error_at": now_z(),
                })));
                json!({"peer_name": peer.name, "peer_url": peer.url, "error": error})
            }
        };
        statuses.insert(peer.name.clone(), status.into());
        out.push(result);
    }
    let state = json!({
        "peers": statuses, "profiles": known, "read": read, "pinned": pinned, "written_at": now_z(),
    });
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
    let provider = if palace.on_gpu() { "CUDA" } else { "CPU" };
    Ok(json!({
        "roles": roles, "drawers": drawers, "advertised_at": now_z(),
        "accelerator": {"provider": provider, "embedder": palace.store.settings.embedder_name()},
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
            let mut out = json!({
                "replica_id": own, "version_vector": log.version_vector().await?,
                "profiles": profiles(palace, &own, &profile).await?, "profile": profile,
            });
            let nonce = text("challenge");
            if !nonce.is_empty()
                && nonce.len() <= 128
                && let Some(signer) = Signer::load(palace, false).await?
            {
                out["proof"] = signer.prove(nonce);
            }
            out
        }
        "ops" => {
            let origin = text("origin");
            let mut events =
                log.operations(origin, number("after", 0)?, number("limit", PAGE)?).await?;
            if origin == log.replica().await?
                && let Some(signer) = Signer::load(palace, false).await?
            {
                for event in &mut events {
                    let mut hashes = Map::new();
                    for id in event["artifact_ids"].as_array().into_iter().flatten() {
                        let id = id.as_str().unwrap_or_default();
                        hashes.insert(id.to_owned(), log.artifact_hash(id).await?.into());
                    }
                    signer.sign(event, hashes);
                }
            }
            let mut size = 0;
            let fits = events.iter().take_while(|e| {
                let room = size < FULL_PAGE;
                size += e.to_string().len();
                room
            });
            let fits = fits.count();
            events.truncate(fits);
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
    let (peers, keys) = peers(palace)?;
    for peer in peers {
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
        "peers": list, "unnamed_origins": unnamed, "signing_origins": keys.keys().collect::<Vec<_>>(), "origin_profiles": profiles,
        "sync_interval_s": palace.store.settings.sync_interval,
        "estate_source": {"published_at": state["written_at"]},
    }))
}

/// Prepares events to be shown. Once keys are in use, an event that nothing vouches for says so.
pub async fn present(palace: &Palace, events: &mut [Value]) -> Result<()> {
    let (_, keys) = peers(palace)?;
    let own = if keys.is_empty() { String::new() } else { palace.log().replica().await? };
    for event in events {
        let origin = event["origin_replica"].as_str().unwrap_or_default();
        let good = || keys.get(origin).is_some_and(|key| sign::verify(key, event).is_ok());
        let unverified = !keys.is_empty() && origin != own && !good();
        sign::strip(event);
        if unverified {
            event["unverified"] = true.into();
        }
    }
    Ok(())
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
                    if let Some(warning) = r["warning"].as_str() {
                        trouble += &format!("peer sync with {name}: {warning}\n");
                    }
                    for left in r["skipped"].as_array().into_iter().flatten() {
                        trouble += &format!(
                            "peer sync with {name}: event {} of {} was left out: {}\n",
                            left["seq"],
                            left["origin"].as_str().unwrap_or_default(),
                            left["why"].as_str().unwrap_or_default()
                        );
                    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_belongs_to_the_peer_that_had_it() {
        let both = [Some("a"), Some("a")];
        // Nobody was met before, so nobody is believed.
        assert_eq!(owners(&both, &[None, None]).get("a"), None);
        assert_eq!(owners(&both, &[None, Some("a")]).get("a"), Some(&1));
        // Also while the peer that had it is away.
        assert_eq!(owners(&[Some("a"), None], &[None, Some("a")]).get("a"), Some(&1));
        assert_eq!(owners(&[Some("b"), None], &[Some("a"), None]).get("b"), Some(&0));
    }
}
