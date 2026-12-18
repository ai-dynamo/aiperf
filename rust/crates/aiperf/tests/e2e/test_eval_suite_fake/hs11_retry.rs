// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A successful transport retry keeps the first scored (zero) trial.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use axum::{Router, body::Body, extract::State, http::Response, routing::post};

use super::*;

async fn retry_reply(State(calls): State<Arc<AtomicUsize>>) -> Response<Body> {
    let index = calls.fetch_add(1, Ordering::SeqCst);
    if index < 2 {
        return Response::builder()
            .status(429)
            .header("content-type", "application/json")
            .body(Body::from(r#"{"error":{"message":"scripted rate limit"}}"#))
            .unwrap();
    }
    let chunk = json!({"id":"retry-success","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"submit-1","type":"function","function":{"name":"submit","arguments":"{}"}}]},"finish_reason":"tool_calls"}]});
    let usage = json!({"id":"retry-success","choices":[],"usage":{"prompt_tokens":8,"completion_tokens":2,"total_tokens":10}});
    Response::builder()
        .header("content-type", "text/event-stream")
        .body(Body::from(format!(
            "data: {chunk}\n\ndata: {usage}\n\ndata: [DONE]\n\n"
        )))
        .unwrap()
}

async fn always_unavailable(State(calls): State<Arc<AtomicUsize>>) -> Response<Body> {
    calls.fetch_add(1, Ordering::SeqCst);
    Response::builder()
        .status(503)
        .header("content-type", "application/json")
        .body(Body::from(r#"{"error":{"message":"scripted outage"}}"#))
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hs11_eval_model_call_retry_bound_stops_a_dead_endpoint() {
    let fixture = Fixture::new();
    let harness = mock().await;
    let calls = Arc::new(AtomicUsize::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let router = Router::new()
        .route("/v1/chat/completions", post(always_unavailable))
        .with_state(calls.clone());
    let server = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    let config = full_config(&fixture, &url);
    let document = fs::read_to_string(&config)
        .unwrap()
        .replace("max_trials: 1", "max_trials: 1, model_call_max_attempts: 2")
        .replace("model_calls: 4", "model_calls: 1");
    fs::write(&config, document).unwrap();
    let script = fixture.script("hs11-bound-fake.json", &json!({}));
    let run = fixture.root.path().join("hs11-bound-run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run.display()),
        &[(FAKE_ENV, script.to_str().unwrap())],
    );
    server.abort();
    assert!(
        !result.stderr.contains("unknown field"),
        "{}",
        result.stderr
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "finite physical call bound: {}",
        result.stderr
    );
    let outcome = results(&run);
    assert_eq!(outcome.len(), 1);
    assert_eq!(outcome[0]["classification"]["kind"], "excluded");
    assert_eq!(
        outcome[0]["classification"]["reason"],
        "invalid_measurement"
    );
    assert!(outcome[0]["reward"].is_null());
    let events = journal(&run);
    assert_eq!(of_kind(&events, "trial_started").len(), 1);
    assert_eq!(of_kind(&events, "trial_finished").len(), 1);
    assert!(of_kind(&events, "trial_retry").is_empty());
    let key = &of_kind(&events, "trial_finished")[0]["key"];
    let records: Vec<Value> =
        fs::read_to_string(run.join(key_directory(key)).join("records.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
    assert_eq!(records.len(), 2);
    assert_eq!(
        records[1]["retry_of"],
        records[0]["metadata"]["x_request_id"]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hs11_same_conversation_retry_keeps_one_scored_attempt_and_three_records() {
    let fixture = Fixture::new();
    let harness = mock().await;
    let calls = Arc::new(AtomicUsize::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let router = Router::new()
        .route("/v1/chat/completions", post(retry_reply))
        .with_state(calls.clone());
    let server = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    let config = full_config(&fixture, &url);
    let document = fs::read_to_string(&config)
        .unwrap()
        .replace("max_trials: 1", "max_trials: 1, model_call_max_attempts: 3")
        .replace("model_calls: 4", "model_calls: 1");
    fs::write(&config, document).unwrap();
    let script = fixture.script("hs11-fake.json", &json!({}));
    let run = fixture.root.path().join("hs11-run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run.display()),
        &[(FAKE_ENV, script.to_str().unwrap())],
    );
    server.abort();
    assert!(
        result.success(),
        "stdout={} stderr={}",
        result.stdout,
        result.stderr
    );
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    let outcome = results(&run);
    assert_eq!(outcome.len(), 1);
    assert_eq!(outcome[0]["classification"]["kind"], "scored");
    // Deliberately no patch: this is score retention, not solver accuracy.
    assert_eq!(outcome[0]["reward"], 0.0);
    let events = journal(&run);
    assert_eq!(of_kind(&events, "trial_started").len(), 1);
    assert_eq!(of_kind(&events, "trial_finished").len(), 1);
    assert!(of_kind(&events, "trial_retry").is_empty());
    let key = &of_kind(&events, "trial_finished")[0]["key"];
    let records: Vec<Value> =
        fs::read_to_string(run.join(key_directory(key)).join("records.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
    assert_eq!(records.len(), 3);
    assert!(records[0].get("retry_of").is_none());
    for index in 1..3 {
        assert_eq!(
            records[index]["retry_of"],
            records[index - 1]["metadata"]["x_request_id"]
        );
        assert_eq!(
            records[index]["metadata"]["x_correlation_id"],
            records[0]["metadata"]["x_correlation_id"]
        );
    }
    let merged: Vec<Value> = fs::read_to_string(run.join("records/a.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(merged.len(), 3);
    for index in 1..3 {
        assert_eq!(merged[index]["retry_of"], records[index]["retry_of"]);
    }
}
