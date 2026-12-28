//! Runs the built program the way AI clients run their hooks.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

struct Client<'a> {
    dsn: String,
    palace: String,
    state: &'a Path,
}

impl Client<'_> {
    fn run(&self, args: &[&str], input: &str) -> (String, bool) {
        let mut command = Command::new(env!("CARGO_BIN_EXE_rustypalace"));
        command.args(["--dsn", &self.dsn, "--palace", &self.palace, "--embedder", "hash"]);
        command.arg("--state-dir").arg(self.state).args(args);
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = command.spawn().unwrap();
        child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
        let output = child.wait_with_output().unwrap();
        (String::from_utf8(output.stdout).unwrap(), output.status.success())
    }

    fn hook(&self, event: &str, harness: &str, input: Value) -> Value {
        let args = ["hook", "run", "--hook", event, "--harness", harness];
        let (out, fine) = self.run(&args, &input.to_string());
        assert!(fine, "{out}");
        serde_json::from_str(&out).unwrap()
    }

    fn call(&self, tool: &str, args: Value) -> Value {
        serde_json::from_str(&self.run(&["call", tool, &args.to_string()], "").0).unwrap()
    }

    /// Waits until every save has finished.
    fn settle(&self) {
        let started = Instant::now();
        let folder = self.state.join("rustypalace-hooks");
        let busy = || {
            let files = std::fs::read_dir(&folder).into_iter().flatten().flatten();
            files.into_iter().any(|f| f.path().extension().is_some_and(|e| e == "json"))
        };
        while busy() {
            assert!(started.elapsed() < Duration::from_secs(60), "the save did not finish");
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

#[test]
fn conversations_are_saved_by_hooks() {
    let Ok(dsn) = std::env::var("RUSTYPALACE_TEST_DSN") else {
        eprintln!("skipped: RUSTYPALACE_TEST_DSN is not set");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let palace = format!("/test/hooks/{}", hex::encode(rand::random::<[u8; 6]>()));
    let client = Client { dsn, palace, state: dir.path() };
    let transcript = dir.path().join("s1.jsonl");
    let write = |turns: usize| {
        let line = |role: &str, text: String| json!({"type": role, "cwd": "/work/shop", "message": {"role": role, "content": text}});
        let lines: Vec<String> = (0..turns)
            .flat_map(|n| {
                [
                    line("user", format!("Why does invoice {n} fail?")),
                    line("assistant", format!("Because the invoice table lacks row {n}.")),
                ]
            })
            .map(|l| l.to_string() + "\n")
            .collect();
        std::fs::write(&transcript, lines.concat()).unwrap();
    };
    let said = json!({"session_id": "../s1", "transcript_path": transcript});

    write(14);
    assert_eq!(client.hook("stop", "claude-code", said.clone()), json!({}));
    write(15);
    let answer = client.hook("stop", "claude-code", said.clone());
    let message = answer["systemMessage"].as_str().unwrap();
    assert!(message.contains("15 messages") && message.contains("invoice"), "{message}");
    client.settle();
    assert_eq!(client.hook("stop", "claude-code", said.clone()), json!({}), "saved already");

    let diary = client.call("mempalace_diary_read", json!({"agent_name": "claude"}));
    assert!(diary.to_string().contains("CHECKPOINT:"), "{diary}");
    let find = |query: &str| {
        let found = client.call("mempalace_search", json!({"query": query, "wing": "shop"}));
        found["results"].to_string()
    };
    assert!(find("invoice table lacks row 14").contains("lacks row 14."));
    let filed = client.call("mempalace_memories_filed_away", json!({}));
    assert_eq!(filed["count"], 15);
    let (wake, _) = client.run(&["wake-up", "--wing", "shop"], "");
    assert!(wake.contains("ESSENTIAL STORY") && wake.contains("lacks row"), "{wake}");

    // The end of a session saves what came after the last checkpoint.
    write(17);
    assert_eq!(client.hook("session-end", "claude-code", said.clone()), json!({}));
    client.settle();
    assert!(find("invoice table lacks row 16").contains("lacks row 16."));
    write(18);
    assert_eq!(client.hook("precompact", "claude-code", said.clone()), json!({}));
    assert!(
        find("invoice table lacks row 17").contains("lacks row 17."),
        "saved before it returns"
    );

    client.call("mempalace_hook_settings", json!({"silent_save": false}));
    write(33);
    let answer = client.hook("stop", "claude-code", said.clone());
    assert_eq!(answer["decision"], "block");
    assert!(answer["reason"].as_str().unwrap().ends_with("wing=shop."), "{answer}");
    client.settle();
    let log = std::fs::read_to_string(dir.path().join("rustypalace-hooks/hook.log")).unwrap();
    assert!(!log.contains("could not"), "{log}");
}

/// Whatever happens, a client gets an answer it understands, and soon.
#[test]
fn hooks_never_break_a_client() {
    let dir = tempfile::tempdir().unwrap();
    let transcript = dir.path().join("s.jsonl");
    let line = json!({"message": {"role": "user", "content": "hello"}}).to_string() + "\n";
    std::fs::write(&transcript, line.repeat(20)).unwrap();
    let dsn = "postgresql://nobody@127.0.0.1:9/none".to_owned();
    let client = Client { dsn, palace: "/test/none".into(), state: dir.path() };
    let started = Instant::now();
    for input in ["", "nonsense", "[]", "{\"session_id\": 5, \"transcript_path\": null}"] {
        for event in ["stop", "session-start", "session-end", "precompact"] {
            let (out, fine) = client.run(&["hook", "run", "--hook", event], input);
            assert!(fine);
            assert!(serde_json::from_str::<Value>(&out).unwrap().is_object(), "{event}: {out}");
        }
        client.settle();
    }
    let said = json!({"session_id": "s", "transcript_path": transcript});
    client.hook("stop", "claude-code", said.clone());
    client.settle();
    // A checkpoint that could not be stored is tried again after the next answer.
    let again = client.hook("stop", "claude-code", said);
    assert!(again["systemMessage"].is_string());
    client.settle();
    assert!(started.elapsed() < Duration::from_secs(60));
    let log = std::fs::read_to_string(dir.path().join("rustypalace-hooks/hook.log")).unwrap();
    assert!(log.contains("could not save s:"), "{log}");
}
