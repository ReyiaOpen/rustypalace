//! Runs the built program as an MCP server and talks to it with the SDK's own client.

mod common;

use std::process::Stdio;

use rmcp::ServiceExt;
use rmcp::model::CallToolRequestParams;
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::transport::{StreamableHttpClientTransport, TokioChildProcess};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};

const FULL: &str = "full-key-0123456789";
const READ: &str = "read-key-0123456789";

fn command() -> Option<Command> {
    let mut c = Command::new(env!("CARGO_BIN_EXE_rustypalace"));
    c.args(common::palace("mcp")?).args(["--embedder", "hash"]).kill_on_drop(true);
    Some(c)
}

fn request(name: &'static str, args: Value) -> CallToolRequestParams {
    CallToolRequestParams::new(name).with_arguments(args.as_object().unwrap().clone())
}

fn body(result: &rmcp::model::CallToolResult) -> Value {
    serde_json::from_str(&result.content[0].as_text().unwrap().text).unwrap()
}

#[tokio::test]
async fn stdio_serves_the_sdk_client() {
    let Some(mut c) = command() else { return };
    c.arg("mcp");
    let client = ().serve(TokioChildProcess::new(c).unwrap()).await.unwrap();
    let tools = client.list_all_tools().await.unwrap();
    assert_eq!(tools.len(), rustypalace::mcp::TOOLS.len());
    let add = json!({"wing": "w", "room": "r", "content": "hello palace", "source_file": null});
    let added = client.call_tool(request("mempalace_add_drawer", add)).await.unwrap();
    assert_eq!(body(&added)["success"], true);
    let bad = client.call_tool(request("mempalace_search", json!({"q": "x"}))).await.unwrap();
    assert_eq!(bad.is_error, Some(true));
    assert_eq!(body(&bad)["success"], false);
    // Some clients send every value as text.
    let typed = json!({"limit": "1", "include_content": "true"});
    let listed = client.call_tool(request("mempalace_list_drawers", typed)).await.unwrap();
    assert_eq!(body(&listed)["drawers"][0]["content"], "hello palace", "{listed:?}");
    client.cancel().await.unwrap();
}

/// Sends raw lines, as a client that predates or postdates the SDK would.
#[tokio::test]
async fn stdio_speaks_old_and_new_protocol_versions() {
    let meta = json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "t", "version": "1"},
    });
    let new = vec![
        json!({"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": meta}}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"_meta": meta}}),
    ];
    let old = |version: &str| {
        vec![
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": version, "capabilities": {},
                "clientInfo": {"name": "t", "version": "1"}}}),
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        ]
    };
    for (version, lines) in [
        ("2026-07-28", new),
        ("2025-11-25", old("2025-11-25")),
        ("2025-06-18", old("2025-06-18")),
        ("2025-03-26", old("2025-03-26")),
        ("2024-11-05", old("2024-11-05")),
    ] {
        let Some(mut c) = command() else { return };
        c.arg("mcp").stdin(Stdio::piped()).stdout(Stdio::piped());
        let mut child = c.spawn().unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap()).lines();
        for line in lines {
            stdin.write_all(format!("{line}\n").as_bytes()).await.unwrap();
            if line.get("id").is_none() {
                continue;
            }
            let answer: Value =
                serde_json::from_str(&stdout.next_line().await.unwrap().unwrap()).unwrap();
            let result = &answer["result"];
            assert!(answer.get("error").is_none(), "{version}: {answer}");
            match line["method"].as_str().unwrap() {
                "initialize" => assert_eq!(result["protocolVersion"], version),
                "tools/list" => assert!(result["tools"].as_array().unwrap().len() > 40),
                _ => assert!(result.to_string().contains("2026-07-28"), "{result}"),
            }
        }
    }
}

async fn serve() -> Option<(Child, String)> {
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut c = command()?;
    c.args([
        "serve",
        "--bind",
        &format!("127.0.0.1:{port}"),
        "--api-key",
        FULL,
        "--read-key",
        READ,
    ]);
    let child = c.spawn().unwrap();
    let url = format!("http://127.0.0.1:{port}");
    for _ in 0..100 {
        if reqwest::get(format!("{url}/healthz")).await.is_ok_and(|r| r.status().is_success()) {
            return Some((child, url));
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    panic!("the server did not start");
}

#[tokio::test]
async fn http_checks_keys() {
    let Some((_server, url)) = serve().await else { return };
    let connect = |key: &str| {
        let config =
            StreamableHttpClientTransportConfig::with_uri(format!("{url}/mcp")).auth_header(key);
        ().serve(StreamableHttpClientTransport::from_config(config))
    };
    let add = json!({"wing": "w", "room": "r", "content": "over http"});
    let full = connect(FULL).await.unwrap();
    let added = full.call_tool(request("mempalace_add_drawer", add.clone())).await.unwrap();
    assert_eq!(body(&added)["success"], true);
    let mine = full.call_tool(request("mempalace_mine", json!({"source": "/etc"}))).await.unwrap();
    assert_eq!(mine.is_error, Some(true), "HTTP callers cannot read files by default");

    let read = connect(READ).await.unwrap();
    let names: Vec<_> = read.list_all_tools().await.unwrap().into_iter().map(|t| t.name).collect();
    assert!(names.iter().any(|n| n == "mempalace_search"));
    assert!(!names.iter().any(|n| n == "mempalace_add_drawer"));
    let refused = read.call_tool(request("mempalace_add_drawer", add.clone())).await.unwrap();
    assert_eq!(refused.is_error, Some(true));
    let found =
        read.call_tool(request("mempalace_search", json!({"query": "http"}))).await.unwrap();
    assert_eq!(body(&found)["results"][0]["text"], "over http");
    assert!(connect("wrong-key-0123456789").await.is_err());

    let http = reqwest::Client::new();
    // Clients that never shake hands, and name neither a version nor a session.
    for (method, params) in [
        ("tools/list", json!({})),
        ("tools/call", json!({"name": "mempalace_status", "arguments": {}})),
    ] {
        let ask = json!({"jsonrpc": "2.0", "id": 7, "method": method, "params": params});
        let answer = http.post(format!("{url}/mcp")).bearer_auth(READ).json(&ask).send().await;
        let answer = answer.unwrap();
        let status = answer.status();
        let text = answer.text().await.unwrap();
        assert_eq!(status, 200, "{method}: {text}");
        let answer: Value = serde_json::from_str(&text).unwrap();
        assert!(answer["result"].is_object(), "{method}: {answer}");
    }
    for path in ["health", "healthz"] {
        let health: Value =
            http.get(format!("{url}/{path}")).send().await.unwrap().json().await.unwrap();
        assert_eq!(health, json!({"status": "ok", "write_queue_depth": 0}));
    }

    let post = |tool: &str, key: &str| {
        http.post(format!("{url}/api/tools/{tool}")).bearer_auth(key).json(&json!({}))
    };
    for (request, status) in [
        (post("mempalace_status", READ), 200),
        (post("mempalace_status", "nope"), 401),
        (post("mempalace_diary_write", READ), 403),
        (post("mempalace_search", READ), 400),
        (post("nothing", FULL), 404),
        (post("mempalace_status", FULL).header("Host", "evil.example"), 403),
        (http.post(format!("{url}/mcp")).body("{}"), 401),
    ] {
        assert_eq!(request.send().await.unwrap().status(), status);
    }
}

#[tokio::test]
async fn events_are_streamed() {
    let Some((mut server, url)) = serve().await else { return };
    let http = reqwest::Client::new();
    let append = async |body: &str| {
        let event = json!({"type": "note", "stream": "s", "room": "r", "from_agent": "ana",
                           "body": body});
        let made = http.post(format!("{url}/api/tools/mempalace_event_append"));
        let made = made.bearer_auth(FULL).json(&event).send().await.unwrap();
        let made: Value = made.json().await.unwrap();
        made["event"]["id"].as_str().unwrap().to_owned()
    };
    let open = |query: &str, key: &str| {
        http.get(format!("{url}/logstream/stream{query}")).bearer_auth(key).send()
    };
    let first = append("before").await;
    assert_eq!(open("", "nope").await.unwrap().status(), 401);
    assert_eq!(open("?since_event_id=evt_none", READ).await.unwrap().status(), 400);

    // One takes what is new, the other goes on after an event it has seen.
    let mut live = open("?stream=s&from_agent=ana", READ).await.unwrap();
    assert_eq!(live.headers()["content-type"], "text/event-stream");
    let second = append("after").await;
    // A browser that reconnects repeats the address, and its header is newer.
    let resumed = open("?since_event_id=evt_old", READ);
    assert_eq!(resumed.await.unwrap().status(), 400);
    let resumed = http.get(format!("{url}/logstream/stream?since_event_id=evt_old"));
    let resumed = resumed.bearer_auth(READ).header("Last-Event-ID", &first).send();
    let mut resumed = resumed.await.unwrap();
    for stream in [&mut live, &mut resumed] {
        let wait = std::time::Duration::from_secs(5);
        let frame = tokio::time::timeout(wait, stream.chunk()).await.unwrap().unwrap().unwrap();
        let frame = String::from_utf8(frame.to_vec()).unwrap();
        assert!(frame.contains(&format!("id: {second}")), "{frame}");
        assert!(frame.contains("event: logstream") && !frame.contains("before"), "{frame}");
    }

    // An open stream does not keep the server from stopping.
    unsafe { libc::kill(server.id().unwrap() as i32, libc::SIGTERM) };
    let stopped = tokio::time::timeout(std::time::Duration::from_secs(5), server.wait()).await;
    assert!(stopped.unwrap().unwrap().success());
}

#[tokio::test]
async fn an_open_server_stays_on_this_machine() {
    let Some(mut c) = command() else { return };
    let output = c.args(["serve", "--bind", "0.0.0.0:0"]).output().await.unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("RUSTYPALACE_API_KEY"));
}
