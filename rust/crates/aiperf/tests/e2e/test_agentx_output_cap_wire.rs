// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP-level control: endpoint-extra-owned output caps on the real
//! wire for the recorded-19/extra-3 case.
//!
//! The recording-dispatcher control
//! (the engine runtime integration suite's
//! extra_owned_output_caps_survive_pressure_and_profiling_dispatch test) proves
//! the materialized body; this control proves the actual socket: a real axum
//! server observes every chat POST body for a recorded-19 trace with
//! endpoint-extra cap 3, joined to raw records by X-Request-ID. BOTH the
//! warmup primer (temporary cap-1 override must NOT overwrite the extra-owned
//! 3) and the profiling turns (recorded 19 must NOT overwrite the extra-owned
//! 3) cross the socket with `max_completion_tokens == 3` — the
//! warmup request carried 1 (equal-cap 19→1 defect) or failed admission
//! (missing-slot defect). Harness shape is copied from
//! `test_agentx_export_identity.rs`'s axum prefix suites.

use crate::common;
use common::*;

use serde_json::{Value, json};
use std::fs;

/// One 64-token block, so `in` is an exact multiple of `hash_ids.len()`.
const BLOCK: u64 = 64;

/// A plain single-request WEKA turn over `hashes` (owning-suite shape).
fn turn_at(t: f64, hashes: &[u64], out: u64) -> Value {
    json!({
        "t": t,
        "type": "n",
        "model": "test-model",
        "in": BLOCK * hashes.len() as u64,
        "out": out,
        "hash_ids": hashes,
        "input_types": ["text"],
        "output_types": ["text"],
        "stop": "end_turn",
        "api_time": 0.05,
        "think_time": 0.0,
    })
}

/// A whole WEKA trace document (owning-suite shape).
fn trace(id: &str, requests: Vec<Value>) -> Value {
    json!({
        "id": id,
        "models": ["test-model"],
        "block_size": BLOCK,
        "hash_id_scope": "local",
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": requests,
    })
}

/// Write one `.json` document per trace into a fresh temp dir; the WEKA
/// loader reads every `.json` in a directory non-recursively.
fn write_trace_dir(traces: &[Value]) -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().expect("weka fixture tempdir");
    for (i, t) in traces.iter().enumerate() {
        std::fs::write(
            dir.path().join(format!("trace-{i:03}.json")),
            serde_json::to_vec(t).expect("serialize weka trace"),
        )
        .expect("write weka trace");
    }
    let path = dir.path().display().to_string();
    (dir, path)
}

/// Config v2 document for a file-format WEKA run (owning-suite shape).
fn weka_config(mock_url: &str, trace_dir: &str, ratio: f64, phases: Value) -> Value {
    json!({
        "schemaVersion": "2.0",
        "randomSeed": 7,
        "benchmark": {
            "model": "test-model",
            "endpoint": {"url": mock_url, "type": "chat", "streaming": true},
            "trajectoryStartMinRatio": ratio,
            "trajectoryStartMaxRatio": ratio,
            "dataset": {"type": "file", "path": trace_dir, "format": "weka_trace"},
            "phases": phases,
            "artifacts": {"records": ["jsonl"], "raw": true},
        }
    })
}

/// The request payload's output cap under the selected modern spelling
/// (`use_legacy_max_tokens: false` is the declared default,
/// set by the workloads canonical-options endpoint module): the cap must occupy
/// `max_completion_tokens` exactly, with NO `max_tokens` key present —
/// serializing the cap solely as `max_tokens` fails here even
/// though the numeric value would match.
fn modern_cap(payload: &Value) -> u64 {
    assert!(
        payload.get("max_tokens").is_none(),
        "max_tokens key present under the modern-spelling configuration: {payload:#?}"
    );
    payload["max_completion_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("missing modern-spelling output cap: {payload:#?}"))
}

/// Streaming SSE body for one chat completion (owning-suite shape).
fn content_sse(output_tokens: u64) -> String {
    let content = json!({
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": null}],
    });
    let terminal = json!({
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 8, "completion_tokens": output_tokens,
                  "total_tokens": 8 + output_tokens},
    });
    format!("data: {content}\n\ndata: {terminal}\n\ndata: [DONE]\n\n")
}

/// One observed socket request: the native X-Request-ID and the full body.
#[derive(Clone, Debug)]
struct WireRequest {
    id: String,
    body: Value,
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn extra_owned_output_cap_reaches_the_wire_in_warmup_and_profiling() {
    use axum::{
        Router,
        http::{HeaderMap, StatusCode, header},
        routing::post,
    };
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    let requests = Arc::new(Mutex::new(Vec::new()));
    let seen = requests.clone();
    let app = Router::new().route(
        "/v1/chat/completions",
        post(
            move |headers: HeaderMap, axum::Json(body): axum::Json<Value>| {
                let seen = seen.clone();
                async move {
                    let id = headers
                        .get("x-request-id")
                        .expect("native request id header")
                        .to_str()
                        .unwrap()
                        .to_owned();
                    uuid::Uuid::parse_str(&id).expect("actual wire UUID");
                    seen.lock().unwrap().push(WireRequest {
                        id,
                        body: body.clone(),
                    });
                    (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, "text/event-stream")],
                        content_sse(modern_cap(&body)),
                    )
                }
            },
        ),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    // One four-turn trace, every turn recorded with output cap 19. Ratio 0.5
    // places t* at 0.15: turns 0-1 are mid-flight (warmup primes turn 1 under
    // the temporary cap-1 representation), profiling replays turns 2-3.
    let requests_fixture: Vec<Value> = [0.0, 0.1, 0.2, 0.3]
        .into_iter()
        .enumerate()
        .map(|(i, t)| {
            let hashes: Vec<u64> = (1..=i as u64 + 1).collect();
            turn_at(t, &hashes, 19)
        })
        .collect();
    let (_traces, trace_dir) = write_trace_dir(&[trace("cap-trace", requests_fixture)]);
    let config_dir = tempfile::tempdir().expect("cap config dir");
    let config_path = config_dir.path().join("benchmark.json");
    let mut config = weka_config(
        &url,
        &trace_dir,
        0.5,
        json!([{"name": "profiling", "kind": "profiling", "type": "concurrency",
                "concurrency": 1, "requests": 2}]),
    );
    // The extra-owned cap: endpoint-declared generation authority over the
    // wire's max_completion_tokens field.
    config["benchmark"]["endpoint"]["extra"] = json!({"max_completion_tokens": 3});
    config["benchmark"]["endpoint"]["useServerTokenCount"] = json!(true);
    config["benchmark"]["endpoint"]["waitForModelTimeout"] = json!(0.0);
    fs::write(&config_path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();

    let h = AIPerfHarness::new().await;
    let result = h.run_env_timeout_in_artifact_dir(
        &format!(
            "--config {} --replay-engine trajectory --dispatch centralized \
             --workers-max 1 --export-level raw --no-server-metrics \
             --no-gpu-telemetry --ui none",
            config_path.display(),
        ),
        &[],
        300,
        h.artifact_path(),
    );
    server.abort();
    assert!(result.success(), "{}", result.stderr);

    // The real socket observed exactly the primer plus the two profiling turns.
    let wire = requests.lock().unwrap().clone();
    assert_eq!(wire.len(), 3, "actual HTTP requests: {wire:?}");
    let raw = result.artifacts.raw_records();
    assert_eq!(raw.len(), 3, "{raw:#?}");
    let raw_by_id: BTreeMap<_, _> = raw
        .iter()
        .map(|row| (row["metadata"]["x_request_id"].as_str().unwrap(), row))
        .collect();
    let mut phases = BTreeMap::new();
    for request in &wire {
        // Every socket body carries the extra-owned cap 3 — never the warmup
        // temporary 1, never the recorded 19.
        assert_eq!(modern_cap(&request.body), 3, "{request:?}");
        assert!(
            !request.body["messages"].as_array().unwrap().is_empty(),
            "{request:?}"
        );
        let row = raw_by_id
            .get(request.id.as_str())
            .expect("wire request joins a raw record");
        assert_eq!(modern_cap(&row["payload"]), 3, "{row:#?}");
        assert_eq!(row["status"], 200, "{row:#?}");
        assert!(row.get("error").is_none_or(Value::is_null), "{row:#?}");
        let phase = row["metadata"]["phase_kind"].as_str().unwrap().to_owned();
        let turn_index = row["metadata"]["turn_index"].as_u64().unwrap();
        assert_eq!(
            row["metadata"]["source_trace_id"],
            json!("cap-trace"),
            "{row:#?}"
        );
        phases
            .entry(phase)
            .or_insert_with(Vec::new)
            .push(turn_index);
    }
    // Both phases crossed the socket: the warmup primer on turn 1 (temporary
    // cap) and profiling on the recorded turns 2-3 (recorded cap).
    assert_eq!(
        phases.get("warmup").map(Vec::as_slice),
        Some(&[1][..]),
        "{phases:?}"
    );
    assert_eq!(
        phases.get("profiling").map(Vec::as_slice),
        Some(&[2, 3][..]),
        "{phases:?}"
    );
}
