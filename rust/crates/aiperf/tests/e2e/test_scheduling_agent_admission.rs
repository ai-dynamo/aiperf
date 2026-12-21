// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native parent/engine proof of agent-only request reservation. The scripted
//! provider never submits early, so retirement cannot admit a second root.

use std::collections::BTreeSet;
use std::fs;
use std::sync::{Arc, Mutex};

use axum::{Router, body::Body, extract::State, http::Response, routing::post};
use serde_json::{Value, json};

use crate::common::AIPerfHarness;

async fn echo_forever(
    State(bodies): State<Arc<Mutex<Vec<Value>>>>,
    axum::Json(body): axum::Json<Value>,
) -> Response<Body> {
    let index = {
        let mut bodies = bodies.lock().unwrap();
        let index = bodies.len();
        bodies.push(body);
        index
    };
    let chunk = json!({"id": format!("reply-{index}"), "choices": [{"index": 0,
        "delta": {"role": "assistant", "tool_calls": [{"index": 0,
            "id": format!("echo-{index}"), "type": "function",
            "function": {"name": "echo", "arguments": "{\"text\":\"ok\"}"}}]},
        "finish_reason": "tool_calls"}]});
    let usage = json!({"id": format!("reply-{index}"), "choices": [],
        "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}});
    Response::builder()
        .header("content-type", "text/event-stream")
        .body(Body::from(format!(
            "data: {chunk}\n\ndata: {usage}\n\ndata: [DONE]\n\n"
        )))
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn profile_agent_request_reservation_admits_one_of_two_roots() {
    let harness = AIPerfHarness::new().await;
    let bodies = Arc::new(Mutex::new(Vec::new()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = Router::new()
        .route("/v1/chat/completions", post(echo_forever))
        .with_state(bodies.clone());
    let server = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    let dir = tempfile::tempdir().unwrap();
    let tasks = dir.path().join("tasks.jsonl");
    fs::write(&tasks, "{\"task_id\":\"a\",\"instruction\":\"TASK_A\"}\n{\"task_id\":\"b\",\"instruction\":\"TASK_B\"}\n").unwrap();
    let config = dir.path().join("agent.yaml");
    fs::write(&config, format!(
        "schemaVersion: \"2.0\"\nrandomSeed: 17\nbenchmark:\n  model: mock\n  endpoint:\n    url: http://{address}/v1/chat/completions\n    type: chat\n    streaming: true\n  agent:\n    kind: native\n    preset: echo\n    limits: {{ model_calls: 20 }}\n    sampling: {{ temperature: 0.0, max_output_tokens: 16 }}\n  dataset:\n    type: agent_tasks\n    path: {}\n  profiling:\n    type: concurrency\n    concurrency: 2\n    requests: 6\n    sessions: 2\nruntime:\n  workers: 1\n", tasks.display()
    )).unwrap();
    let result = harness.run_timeout(
        &format!(
            "--config {} --export-level raw --ui simple --tokenizer builtin",
            config.display()
        ),
        30,
    );
    server.abort();
    assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
    assert!(!result.stderr.contains("received termination signal"));
    let records = result.artifacts.jsonl();
    let raw = result.artifacts.raw_records();
    assert_eq!(records.len(), 6);
    assert_eq!(raw.len(), 6);
    let sessions: BTreeSet<_> = records
        .iter()
        .map(|row| row["metadata"]["x_correlation_id"].as_str().unwrap())
        .collect();
    assert_eq!(sessions.len(), 1, "{sessions:?}");
    assert!(sessions.iter().all(|id| !id.is_empty()));
    let ids: BTreeSet<_> = records
        .iter()
        .map(|row| row["metadata"]["x_request_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids.len(), 6);
    assert_eq!(
        raw.iter()
            .map(|row| row["metadata"]["x_request_id"].as_str().unwrap())
            .collect::<BTreeSet<_>>(),
        ids
    );
    for row in records.iter().chain(&raw) {
        assert!(row["error"].is_null(), "{row}");
        assert!(sessions.contains(row["metadata"]["x_correlation_id"].as_str().unwrap()));
    }
    let bodies = bodies.lock().unwrap();
    assert_eq!(bodies.len(), 6);
    let instructions: BTreeSet<_> = bodies
        .iter()
        .map(|body| body["messages"][1]["content"].as_str().unwrap())
        .collect();
    assert_eq!(
        instructions.len(),
        1,
        "one task, independent of sampler order"
    );
    assert!(
        instructions
            .iter()
            .all(|task| matches!(*task, "TASK_A" | "TASK_B"))
    );
    for body in bodies.iter() {
        assert_eq!(body["model"], "mock");
        assert_eq!(body["stream"], true);
        assert_eq!(body["tools"][0]["function"]["name"], "echo");
    }
}
