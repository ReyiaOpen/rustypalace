//! MCP over Streamable HTTP, a small JSON endpoint for each tool, and API keys.

mod status;
mod tls;

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::{IntoResponse, Response, Sse, sse};
use axum::routing::{get, post};
use axum::serve::{Listener, ListenerExt};
use axum::{Extension, Json, Router};
use futures_util::StreamExt;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use crate::mcp::{self, Server};
use crate::mesh;
use crate::palace::{Access, Palace};
use status::{Asked, Requests};
pub use tls::Files;

/// Holds a full batch of drawers.
const MAX_BODY: usize = 64 * 1024 * 1024;

pub struct HttpOptions {
    pub bind: SocketAddr,
    pub api_key: Option<String>,
    pub read_key: Option<String>,
    pub allowed_hosts: Vec<String>,
    pub allow_files: bool,
    /// Serves HTTPS with this certificate.
    pub tls: Option<Files>,
    /// Where programs on this machine also find the server, without TLS.
    pub plain_bind: Option<SocketAddr>,
}

/// Event streams that may be open at once. Each holds a connection and looks for news.
const MAX_STREAMS: usize = 64;

struct Shared {
    palace: Arc<Palace>,
    streams: Arc<Semaphore>,
    stop: CancellationToken,
    options: HttpOptions,
    hosts: Vec<String>,
    requests: Mutex<Requests>,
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

/// Takes note of every request for `/statusz`.
async fn note(State(s): State<Arc<Shared>>, request: Request<Body>, next: Next) -> Response {
    let asked = Asked::new(&request);
    let authenticated = request.headers().contains_key(header::AUTHORIZATION)
        && access(request.headers(), &s.options).is_some();
    let response = next.run(request).await;
    s.requests.lock().unwrap().add(asked, response.status(), authenticated);
    response
}

async fn statusz(State(s): State<Arc<Shared>>) -> Json<Value> {
    let (store, options) = (&s.palace.store, &s.options);
    let mut out = json!({
        "ok": reachable(&s.palace).await,
        "server": {
            "name": "rustypalace", "version": env!("CARGO_PKG_VERSION"), "transport": "http",
            "scheme": if options.tls.is_some() { "https" } else { "http" },
            "bind_host": options.bind.ip(), "port": options.bind.port(),
        },
        "palace": {
            "path_hash": hex::encode(&Sha256::digest(store.settings.palace_path())[..8]),
            "backend": if store.chroma.is_some() { "chroma" } else { "pgvector" },
        },
        "in_memory": store.in_memory(),
        "writer": {"read_only": false, "write_queue_depth": s.palace.write_queue_depth()},
        "embedding": s.palace.embedding(),
        "event_streams": MAX_STREAMS - s.streams.available_permits(),
    });
    s.requests.lock().unwrap().describe(&mut out);
    Json(out)
}

async fn reachable(palace: &Palace) -> bool {
    let ping = tokio::time::timeout(std::time::Duration::from_secs(5), palace.store.ping());
    ping.await.is_ok_and(|answer| answer.is_ok())
}

async fn health(State(s): State<Arc<Shared>>) -> Response {
    if !reachable(&s.palace).await {
        let message = "the storage of the palace is not reachable";
        return refuse(StatusCode::SERVICE_UNAVAILABLE, message);
    }
    let depth = s.palace.write_queue_depth();
    Json(json!({"status": "ok", "write_queue_depth": depth})).into_response()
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

/// Sends events as they are added, as server-sent events.
async fn events(
    State(s): State<Arc<Shared>>,
    headers: HeaderMap,
    Query(mut filters): Query<Map<String, Value>>,
) -> Response {
    let Ok(place) = s.streams.clone().try_acquire_owned() else {
        return refuse(StatusCode::SERVICE_UNAVAILABLE, "too many event streams are open");
    };
    // A client that lost its connection says where it was, and asks for the same address again.
    if let Some(last) = headers.get("last-event-id").and_then(|h| h.to_str().ok()) {
        filters.insert("since_event_id".into(), last.into());
    }
    // As in Python MemPalace, this names the writer here, unlike in the tools.
    if let Some(from) = filters.remove("from_agent") {
        filters.entry("writer").or_insert(from);
    }
    let found = match s.palace.clone().follow_events(filters).await {
        Ok(found) => found,
        Err(error) => return refuse(StatusCode::BAD_REQUEST, &format!("{error:#}")),
    };
    let frames = found.map(move |event| {
        let _open = &place;
        // A line break would end the field.
        let id = event["id"].as_str().unwrap_or_default().replace(['\r', '\n', '\0'], " ");
        sse::Event::default().id(id).event("logstream").json_data(&event)
    });
    let frames = frames.take_until(s.stop.clone().cancelled_owned());
    Sse::new(frames).keep_alive(sse::KeepAlive::default()).into_response()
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
    if let Some(plain) = options.plain_bind {
        ensure!(options.tls.is_some(), "--plain-bind adds to a server that uses TLS");
        ensure!(plain.ip().is_loopback(), "--plain-bind must be an address of this machine alone");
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
        .with_cancellation_token(stop.clone());
    let server = Server::new(palace.clone(), Access { write: false, files: false });
    let service = |server: Server| {
        let sessions = LocalSessionManager::default();
        StreamableHttpService::new(move || Ok(server.clone()), sessions.into(), config.clone())
    };
    let (light, full) = (service(server.clone().light()), service(server));
    let shared = Arc::new(Shared {
        palace,
        streams: Arc::new(Semaphore::new(MAX_STREAMS)),
        stop,
        options,
        hosts,
        requests: Mutex::new(Requests::new()),
    });
    Ok(Router::new()
        .route_service("/mcp", full)
        .route_service("/mcp/light", light)
        .route("/api/tools/{name}", post(tool))
        .route("/sync/{path}", get(sync))
        .route("/logstream/stream", get(events))
        .route("/statusz", get(statusz))
        .layer(from_fn_with_state(shared.clone(), guard))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .route("/healthz", get(health))
        .route("/health", get(health))
        .layer(from_fn_with_state(shared.clone(), note))
        .with_state(shared))
}

/// How long requests may still take when the server is asked to stop.
const GRACE: Duration = Duration::from_secs(5);

/// Answers the clients of one address until the server stops.
async fn answer<L>(listener: L, app: Router, stop: CancellationToken) -> Result<()>
where
    L: Listener<Addr = SocketAddr>,
{
    // A wrapped listener is one whose clients' addresses axum passes on, whatever it is.
    let listener = listener.tap_io(|_| {});
    let app = app.into_make_service_with_connect_info::<SocketAddr>();
    let serving = axum::serve(listener, app).with_graceful_shutdown(stop.clone().cancelled_owned());
    tokio::select! {
        done = serving => done?,
        () = async { stop.cancelled().await; tokio::time::sleep(GRACE).await } => {
            tracing::info!("stopped before every request was answered");
        }
    }
    Ok(())
}

async fn listen(bind: SocketAddr) -> Result<TcpListener> {
    TcpListener::bind(bind).await.with_context(|| format!("cannot listen on {bind}"))
}

pub async fn serve(palace: Arc<Palace>, options: HttpOptions) -> Result<()> {
    let stop = CancellationToken::new();
    let (bind, plain_bind, tls) = (options.bind, options.plain_bind, options.tls.clone());
    let app = router(palace.clone(), options, stop.clone())?;
    let main = listen(bind).await?;
    let scheme = if tls.is_some() { "https" } else { "http" };
    let mut urls = vec![format!("{scheme}://{}/mcp", main.local_addr()?)];
    let secure = tls.map(tls::Files::open).transpose()?;
    let plain = match plain_bind {
        Some(address) => Some(listen(address).await?),
        None => None,
    };
    if let Some(plain) = &plain {
        urls.push(format!("http://{}/mcp", plain.local_addr()?));
    }
    if palace.store.settings.sync_interval > 0.0 {
        tokio::spawn(mesh::run(palace.clone(), stop.clone()));
    }
    // So that the first search is as fast as the next, and the log says what the model runs on.
    let model = palace.clone();
    tokio::spawn(async move {
        if let Err(error) = model.embedder().await {
            tracing::warn!("cannot load the embedding model: {error:#}");
        }
    });
    // Counting the drawers takes long the first time in a large palace, so do not leave it to the
    // first client.
    tokio::spawn(async move {
        if let Err(error) = palace.store.taxonomy().await {
            tracing::debug!("cannot count the drawers: {error:#}");
        }
    });
    tracing::info!("MCP server on {}", urls.join(" and "));
    let stopping = stop.clone();
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::spawn(async move {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
        stopping.cancel();
    });
    let Some(certificate) = secure else { return answer(main, app, stop).await };
    let also = async {
        match plain {
            Some(plain) => answer(plain, app.clone(), stop.clone()).await,
            None => Ok(()),
        }
    };
    tokio::try_join!(answer(certificate.listen(main), app.clone(), stop.clone()), also)?;
    Ok(())
}
