// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end graph typed-text oracle over the OpenAI Completions API.
//!
//! A graph node's authored typed text must reach typed-text-only formatters:
//! string `content` and `type: "text"` parts cross in message order,
//! space-joined into one logical prompt per node (the documented graph
//! typed-text bridge).
//! This suite captures the real HTTP request body the native CLI dispatches
//! and pins the exact `prompt` field, so a regression that drops the authored
//! text (an empty `prompt` array) fails here instead of passing behind a wire
//! the server never inspected.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use crate::common;

fn binary() -> &'static str {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))
}

// Same child-process contract as the gRPC graph suite: frame the request with
// its terminating newline, then keep stdin open until the child exits so the
// control reader does not latch a graceful cancellation mid-run.
fn run_child(request: &Value) -> Output {
    let request = common::direct_request(request.clone());
    let mut child = Command::new(binary())
        .arg("--execute-v2")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin
        .write_all(serde_json::to_string(&request).unwrap().as_bytes())
        .unwrap();
    stdin.write_all(b"\n").unwrap();
    let output = child.wait_with_output().unwrap();
    drop(stdin);
    output
}

/// stdout is the duplex event stream: select the `run_terminal` line rather
/// than parsing the whole stream as one JSON value.
fn terminal_json_line(output: &Output) -> Value {
    output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .filter_map(|line| serde_json::from_slice::<Value>(line).ok())
        .find(|event| event["event"] == "run_terminal")
        .unwrap_or_else(|| {
            panic!(
                "stdout carries no run_terminal event: stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
        })
}

fn graph_request(artifact_dir: &Path, url: &str) -> Value {
    json!({
        "protocol_version": 2,
        "operation": "execute",
        "run": {
            "benchmark_id": "graph-completions-text",
            "artifact_dir": artifact_dir,
            "random_seed": 7,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "graph-model"}]},
                "endpoint": {
                    "type": "completions",
                    "urls": [url],
                    "streaming": false,
                    "use_server_token_count": false,
                    "timeout_seconds": 10.0,
                    "connection_reuse": "pooled",
                    "http2": false,
                    "wait_for_model_timeout": 0.0
                },
                "datasets": [{"options": {},
                    "type": "file",
                    "format": "dag_jsonl",
                    "sampling": "sequential",
                    "records": [{
                        "session_id": "solo",
                        "turns": [{
                            "messages": [
                                {"role": "user", "content": "first authored line"},
                                {"role": "user", "content": "second authored line"}
                            ],
                            "max_tokens": 4,
                            "streaming": false
                        }]
                    }]
                }],
                "tokenizer": {
                    "name": "cl100k_base",
                    "revision": "main",
                    "trust_remote_code": false,
                    "apply_chat_template": false
                },
                "phases": [{
                    "type": "concurrency",
                    "name": "profiling",
                    "exclude_from_results": false,
                    "sessions": 1,
                    "concurrency": 1
                }],
                "transport": {"type": "http"},
                "runtime": {"workers": 1}
            }
        }
    })
}

type CapturedBodies = Arc<Mutex<Vec<Value>>>;

async fn completions(
    State(captured): State<CapturedBodies>,
    Json(body): Json<Value>,
) -> Json<Value> {
    captured.lock().unwrap().push(body);
    Json(json!({
        "id": "cmpl-graph-text",
        "object": "text_completion",
        "created": 0,
        "model": "graph-model",
        "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 6, "completion_tokens": 1, "total_tokens": 7}
    }))
}

async fn start_server() -> (
    String,
    CapturedBodies,
    oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let captured: CapturedBodies = Arc::new(Mutex::new(Vec::new()));
    let app = Router::new()
        .route("/v1/completions", post(completions))
        .with_state(captured.clone());
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    (format!("http://{address}"), captured, shutdown_tx, server)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_typed_text_reaches_completions_prompt() {
    let (url, captured, shutdown, server) = start_server().await;

    let temporary = tempfile::tempdir().unwrap();
    let artifact_dir = temporary.path().join("graph-completions-run");
    let request = graph_request(&artifact_dir, &url);
    let output = tokio::task::spawn_blocking(move || run_child(&request))
        .await
        .unwrap();
    let terminal = terminal_json_line(&output);
    assert!(
        output.status.success(),
        "terminal={terminal} stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["protocol_version"], 2);
    assert_eq!(terminal["success"], true);
    assert_eq!(terminal["run_metadata"]["transport"], "http");
    assert_eq!(terminal["run_metadata"]["workload"], "graph");

    let bodies = captured.lock().unwrap().clone();
    assert_eq!(
        bodies.len(),
        1,
        "one graph node produces exactly one HTTP inference POST, got {}",
        bodies.len()
    );
    let body = &bodies[0];
    assert_eq!(
        body["model"], "graph-model",
        "graph node dispatches the configured model: {body}"
    );
    assert_eq!(
        body["stream"], false,
        "non-streaming completions selection crosses: {body}"
    );
    assert_eq!(
        body["max_tokens"], 4,
        "authored per-turn max_tokens crosses: {body}"
    );
    // Wire oracle: the exact authored typed text — string `content`
    // messages in message order, space-joined into one logical prompt. An
    // empty `prompt` array here means the typed-text bridge dropped the
    // authored text between the graph prompt and the formatter turn.
    assert_eq!(
        body["prompt"],
        json!("first authored line second authored line"),
        "completions prompt carries the exact authored typed text: {body}"
    );

    let report: Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.join("aiperf-v2.json")).unwrap())
            .unwrap();
    assert_eq!(report["run"]["transport"], "http");
    assert_eq!(report["run"]["workload"], "graph");
    assert_eq!(
        report["metrics"]["request_count"]["series"][0]["stats"]["total"], 1.0,
        "graph-over-HTTP report must carry one record per dispatched node"
    );

    let _ = shutdown.send(());
    server.await.unwrap();
}
