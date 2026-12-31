//! MCP over Streamable HTTP, a small JSON endpoint for each tool, and API keys.

use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::{Result, bail};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio_util::sync::CancellationToken;

use crate::mcp::{self, Server};
use crate::mesh;
use crate::palace::{Access, Palace};

/// Holds a full batch of drawers.
const MAX_BODY: usize = 64 * 1024 * 1024;

pub struct HttpOptions {
    pub bind: SocketAddr,
    pub api_key: Option<String>,
    pub read_key: Option<String>,
    pub allowed_hosts: Vec<String>,
    pub allow_files: bool,
}

struct Shared {
    palace: Arc<Palace>,
    options: HttpOptions,
    hosts: Vec<String>,
}

fn same(given: &str, key: &Option<String>) -> bool {
    // Hashes have one length, so the comparison does not reveal the key's length.
    key.as_ref().is_some_and(|k| Sha256::digest(given).ct_eq(&Sha256::digest(k)).into())
}

fn access(headers: &HeaderMap, o: &HttpOptions) -> Option<Access> {
    if o.api_key.is_none() && o.read_key.is_none() {
        return Some(Access { write: true, files: o.allow_files });
    }
    let given = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let (scheme, given) = given.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    if same(given.trim(), &o.api_key) {
        return Some(Access { write: true, files: o.allow_files });
    }
    same(given.trim(), &o.read_key).then_some(Access { write: false, files: false })
}

/// Refuses names this server was not told about, so a web page cannot reach it by pointing its
/// own domain at this address.
fn host_allowed(headers: &HeaderMap, uri: &http::Uri, hosts: &[String]) -> bool {
    let named = headers.get(header::HOST).and_then(|h| h.to_str().ok());
    let Some(authority) = named.or(uri.authority().map(|a| a.as_str())) else { return false };
    let Ok(parsed) = authority.parse::<http::uri::Authority>() else { return false };
    let host = parsed.host().trim_matches(['[', ']']);
    hosts.iter().any(|h| h.eq_ignore_ascii_case(host) || h.eq_ignore_ascii_case(authority))
}

fn refuse(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({"error": message}))).into_response()
}

/// The protocol asks clients to accept JSON and event streams. Answers here are JSON, so a client
/// that takes JSON, or did not say what it takes, is served too.
fn accept_json(headers: &mut HeaderMap) {
    let all = headers.get_all(header::ACCEPT);
    let given: Vec<&str> = all.iter().filter_map(|h| h.to_str().ok()).collect();
    let given = given.join(",").to_ascii_lowercase();
    let json = ["*/*", "application/*", "application/json"].iter().any(|kind| given.contains(kind));
    if given.trim().is_empty() || json {
        let both = HeaderValue::from_static("application/json, text/event-stream");
        headers.insert(header::ACCEPT, both);
    }
}

async fn guard(State(s): State<Arc<Shared>>, mut request: Request<Body>, next: Next) -> Response {
    if !host_allowed(request.headers(), request.uri(), &s.hosts) {
        return refuse(StatusCode::FORBIDDEN, "host not allowed; see --allowed-host");
    }
    let Some(access) = access(request.headers(), &s.options) else {
        let mut response = refuse(StatusCode::UNAUTHORIZED, "a valid API key is required");
        response.headers_mut().insert(header::WWW_AUTHENTICATE, "Bearer".parse().unwrap());
        return response;
    };
    request.extensions_mut().insert(access);
    accept_json(request.headers_mut());
    next.run(request).await
}

async fn health(State(s): State<Arc<Shared>>) -> Response {
    let ping = s.palace.store.ping();
    match tokio::time::timeout(std::time::Duration::from_secs(5), ping).await {
        Ok(Ok(_)) => {
            let depth = s.palace.write_queue_depth();
            Json(json!({"status": "ok", "write_queue_depth": depth})).into_response()
        }
        _ => refuse(StatusCode::SERVICE_UNAVAILABLE, "the storage of the palace is not reachable"),
    }
}

async fn sync(
    State(s): State<Arc<Shared>>,
    Path(path): Path<String>,
    Query(query): Query<Map<String, Value>>,
) -> Response {
    match mesh::answer(&s.palace, &path, &query).await {
        Ok(Some(value)) => Json(value).into_response(),
        Ok(None) => refuse(StatusCode::NOT_FOUND, "not found"),
        Err(error) => refuse(StatusCode::BAD_REQUEST, &format!("{error:#}")),
    }
}

async fn tool(
    State(s): State<Arc<Shared>>,
    Extension(access): Extension<Access>,
    Path(name): Path<String>,
    Json(args): Json<Map<String, Value>>,
) -> Response {
    match mcp::find(&name) {
        None => return refuse(StatusCode::NOT_FOUND, "no such tool"),
        Some(t) if t.writes() && !access.write => {
            return refuse(StatusCode::FORBIDDEN, "this key can only read");
        }
        _ => {}
    }
    match mcp::run(&s.palace, &name, args, access).await {
        Ok(value) => Json(value).into_response(),
        Err(error) => refuse(StatusCode::BAD_REQUEST, &format!("{error:#}")),
    }
}

pub fn router(
    palace: Arc<Palace>,
    options: HttpOptions,
    stop: CancellationToken,
) -> Result<Router> {
    let open = options.api_key.is_none() && options.read_key.is_none();
    if open && !options.bind.ip().is_loopback() {
        bail!(
            "set RUSTYPALACE_API_KEY before listening on {}: it is reachable from other machines",
            options.bind
        );
    }
    if [&options.api_key, &options.read_key].into_iter().flatten().any(|k| k.trim().len() < 16) {
        bail!("API keys must be at least 16 characters");
    }
    if options.api_key.is_some() && options.api_key == options.read_key {
        bail!("the read key must differ from the full key");
    }
    let mut hosts = vec!["localhost".to_owned(), "127.0.0.1".into(), "::1".into()];
    hosts.extend(options.allowed_hosts.iter().cloned());
    let config = StreamableHttpServerConfig::default()
        .with_allowed_hosts(hosts.clone())
        // Nothing is kept between requests, so a client need not shake hands first, and a restart
        // of the server ends nobody's session.
        .with_legacy_session_mode(false)
        .with_json_response(true)
        .with_max_request_body_bytes(MAX_BODY)
        .with_cancellation_token(stop);
    let server = Server::new(palace.clone(), Access { write: false, files: false });
    let service = StreamableHttpService::new(
        move || Ok(server.clone()),
        LocalSessionManager::default().into(),
        config,
    );
    let shared = Arc::new(Shared { palace, options, hosts });
    Ok(Router::new()
        .route_service("/mcp", service)
        .route("/api/tools/{name}", post(tool))
        .route("/sync/{path}", get(sync))
        .layer(from_fn_with_state(shared.clone(), guard))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .route("/healthz", get(health))
        .route("/health", get(health))
        .with_state(shared))
}

pub async fn serve(palace: Arc<Palace>, options: HttpOptions) -> Result<()> {
    let stop = CancellationToken::new();
    let bind = options.bind;
    let app = router(palace.clone(), options, stop.clone())?;
    if palace.store.settings.sync_interval > 0.0 {
        tokio::spawn(mesh::run(palace.clone(), stop.clone()));
    }
    let listener = tokio::net::TcpListener::bind(bind).await?;
    // Counting the drawers takes long the first time in a large palace, so do not leave it to the
    // first client.
    let counting = palace.clone();
    tokio::spawn(async move {
        if let Err(error) = counting.store.taxonomy().await {
            tracing::debug!("cannot count the drawers: {error:#}");
        }
    });
    tracing::info!("MCP server on http://{}/mcp", listener.local_addr()?);
    let shutdown = async move {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("signal handlers can be installed");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
        stop.cancel();
    };
    axum::serve(listener, app).with_graceful_shutdown(shutdown).await?;
    Ok(())
}
