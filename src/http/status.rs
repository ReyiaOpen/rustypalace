//! What the server was asked since it started, and by whom, for `/statusz`.

use std::collections::BTreeMap;
use std::net::{IpAddr, SocketAddr};
use std::time::{Duration, Instant};

use axum::extract::ConnectInfo;
use axum::http::{HeaderMap, HeaderName, Request, StatusCode, header};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::text::now_iso;

/// Clients that are remembered, the latest ones.
const CLIENTS: usize = 50;
/// How long after its last request a client counts as active.
const ACTIVE: Duration = Duration::from_secs(120);
/// Longest text that is kept of a header. Anyone can send one.
const LONGEST: usize = 160;

/// What tells clients apart.
#[derive(PartialEq)]
struct Identity {
    peer: Option<IpAddr>,
    /// The client's own address, if a proxy passed it on. A client can also make it up.
    hint: String,
    host: String,
    user_agent: String,
}

pub struct Asked {
    who: Identity,
    method: String,
    path: String,
}

struct Client {
    asked: Asked,
    status: u16,
    authenticated: bool,
    requests: u64,
    seen: Instant,
    seen_at: String,
}

pub struct Requests {
    since: Instant,
    since_at: String,
    by_status: BTreeMap<u16, u64>,
    /// The latest one is last.
    clients: Vec<Client>,
}

fn cut(text: &str) -> String {
    text.chars().take(LONGEST).collect()
}

impl Asked {
    pub fn new<T>(request: &Request<T>) -> Self {
        let text = |headers: &HeaderMap, name: HeaderName| {
            cut(headers.get(name).and_then(|h| h.to_str().ok()).unwrap_or_default().trim())
        };
        let header = |name: HeaderName| text(request.headers(), name);
        let peer = request.extensions().get::<ConnectInfo<SocketAddr>>().map(|c| c.0.ip());
        let passed_on = header(HeaderName::from_static("x-forwarded-for"));
        let hint = match passed_on.split(',').next().map(str::trim).filter(|h| !h.is_empty()) {
            Some(first) => first.to_owned(),
            None => header(HeaderName::from_static("x-real-ip")),
        };
        let who = Identity {
            peer,
            hint,
            host: header(header::HOST),
            user_agent: header(header::USER_AGENT),
        };
        Self { who, method: request.method().to_string(), path: cut(request.uri().path()) }
    }
}

impl Requests {
    pub fn new() -> Self {
        let (by_status, clients) = (BTreeMap::new(), Vec::new());
        Self { since: Instant::now(), since_at: now_iso(), by_status, clients }
    }

    pub fn add(&mut self, asked: Asked, status: StatusCode, authenticated: bool) {
        let status = status.as_u16();
        *self.by_status.entry(status).or_default() += 1;
        let before = match self.clients.iter().position(|c| c.asked.who == asked.who) {
            Some(known) => self.clients.remove(known).requests,
            None => 0,
        };
        if self.clients.len() == CLIENTS {
            self.clients.remove(0);
        }
        let (seen, seen_at, requests) = (Instant::now(), now_iso(), before + 1);
        self.clients.push(Client { asked, status, authenticated, requests, seen, seen_at });
    }

    /// Adds what it knows to the answer, under the names that Python MemPalace uses.
    pub fn describe(&self, out: &mut Value) {
        out["server"]["started_at"] = self.since_at.as_str().into();
        out["server"]["uptime_seconds"] = (self.since.elapsed().as_millis() as f64 / 1e3).into();
        out["requests"] =
            json!({"total": self.by_status.values().sum::<u64>(), "by_status": self.by_status});
        let active = self.clients.iter().rev().take_while(|c| c.seen.elapsed() <= ACTIVE);
        out["clients"] = json!({
            "active_window_seconds": ACTIVE.as_secs(),
            "active": active.map(Client::describe).collect::<Vec<_>>(),
            "recent": self.clients.iter().rev().map(Client::describe).collect::<Vec<_>>(),
        });
    }
}

impl Client {
    fn describe(&self) -> Value {
        let Asked { who, method, path } = &self.asked;
        let peer = who.peer.map(|p| p.to_string()).unwrap_or_default();
        let hint = if who.hint.is_empty() { &peer } else { &who.hint };
        let id = Sha256::digest([hint, &who.user_agent, &who.host].map(String::as_str).join("|"));
        json!({
            "client_id": hex::encode(&id[..8]), "peer": peer, "peer_hint": hint, "host": who.host,
            "user_agent": who.user_agent, "last_seen": self.seen_at, "request_count": self.requests,
            "last_method": method, "last_path": path, "last_status": self.status,
            "authenticated": self.authenticated,
        })
    }
}
