// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Product coverage for native thread-per-core HTTP placement.
//!
//! Each worker owns its scheduler and persistent transport connection. Phase
//! accounting is merged at the worker group join.

use std::io::Write;
use std::net::SocketAddr;
use std::process::{Command, Output, Stdio};
use std::sync::{Arc, Mutex};

use axum::{
    Router,
    extract::{ConnectInfo, State},
    http::header,
    response::IntoResponse,
    routing::post,
};
use serde_json::{Value, json};

use crate::common;

#[derive(Clone, Default)]
struct ConnectionLog {
    peers: Arc<Mutex<Vec<SocketAddr>>>,
}

async fn chat(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    State(log): State<ConnectionLog>,
) -> impl IntoResponse {
    log.peers.lock().unwrap().push(peer);
    let body = concat!(
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"fixture-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"answer\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"fixture-model\",\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1}}\n\n",
        "data: [DONE]\n\n",
    );
    ([(header::CONTENT_TYPE, "text/event-stream")], body)
}

fn benchmark_run(source: Value) -> Value {
    let mut endpoint = source["resources"]["endpoints"]["profiles"][0].clone();
    endpoint.as_object_mut().unwrap().remove("id");
    json!({
        "benchmark_id": source["identity"]["benchmark_id"],
        "artifact_dir": source["artifact_target"],
        "random_seed": source["identity"]["random_seed"],
        "cfg": {
            "models": source["resources"]["models"],
            "endpoint": endpoint,
            "datasets": [source["workload"]["config"]["dataset"]],
            "phases": source["workload"]["config"]["phases"],
            "tokenizer": source["workload"]["config"]["tokenizer"],
            "transport": {"type": source["transport"]["type"]},
            // The default dispatch is `Centralized`, whose single issuer owns
            // the whole worker-group partition and routes credits dynamically
            // — the per-connection balanced-slice invariant below is a
            // property of the sliced admission mode, so pin `Independent`.
            // `workers_min` floors the resolution at the authored 3, the
            // sanctioned override for "spawn exactly this many workers".
            "runtime": {
                "workers": source["workload"]["config"]["worker_count"],
                "workers_min": 3,
                "dispatch": "independent"
            }
        }
    })
}

fn run_child(mut request: Value) -> Output {
    request["run"] = benchmark_run(request["run"].take());
    let request = common::direct_request(request);
    let bytes = serde_json::to_vec(&request).unwrap();
    let mut child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("--execute-v2")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(&bytes).unwrap();
    stdin.write_all(b"\n").unwrap();
    // `read_direct_request` accepts a request only at newline or EOF. A newline
    // delimits this frame while retaining the duplex control channel until the
    // scheduled workload reaches its terminal event.
    // Drain stdout/stderr while the child runs; the terminal summary can exceed
    // the pipe capacity and the protocol writer has a bounded send deadline.
    let output = child.wait_with_output().unwrap();
    drop(stdin);
    output
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn v2_independent_workers_own_persistent_connections_with_balanced_slices() {
    let connection_log = ConnectionLog::default();
    let app = Router::new()
        .route("/v1/chat/completions", post(chat))
        .with_state(connection_log.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
        .unwrap()
    });

    let artifacts = tempfile::tempdir().unwrap();
    let artifact_target = artifacts.path().join("thread-per-core");
    let request = json!({
        "protocol_version": 2,
        "operation": "execute",
        "run": {
            "identity": {
                "benchmark_id": "thread-per-core-product",
                "random_seed": 11
            },
            "artifact_target": artifact_target,
            "resources": {
                "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                "endpoints": {"profiles": [{
                    "id": "default",
                    "type": "chat",
                    "urls": [format!("http://{address}")],
                    "streaming": true,
                    "use_server_token_count": true,
                    "wait_for_model_timeout": 0.0
                }]}
            },
            "transport": {"type": "http", "config": {}},
            "workload": {"type": "scheduled", "config": {
                "worker_count": 3,
                "dataset": {"turn_delay_ratio": 1.0,
                    "type": "synthetic",
                    // Thread-per-core sharding partitions requests by conversation
                    // residue class (`two_level_partition`); a dataset narrower than
                    // `worker_count` caps `workers` down before any worker spawns
                    // (see `execute_prepared_native_plan_uncommitted_with_runtime_factories`
                    // in `runtime/src/engine/execute/entrypoints.rs`). Three entries
                    // keep all three `worker_count=3` workers populated.
                    "entries": 3,
                    "sampling": "sequential",
                    "prompts": {
                        "batch_size": 1,
                        "random_corpus_style": "vllm",
                        "isl": {"value": 4.0},
                        "osl": {"value": 1.0}
                    }
                },
                "tokenizer": {
                    "name": "cl100k_base",
                    "revision": "main",
                    "trust_remote_code": false,
                    "apply_chat_template": false
                },
                "phases": [{
                    "type": "concurrency",
                    "name": "warmup",
                    "exclude_from_results": true,
                    "requests": 3,
                    // One in-flight request per thread: `Independent` slices
                    // this 3-wide cap into a one-wide share per worker.
                    "concurrency": 3
                }, {
                    "type": "concurrency",
                    "name": "profiling",
                    "exclude_from_results": false,
                    "requests": 6,
                    "concurrency": 3
                }]
            }}
        }
    });
    let output = tokio::task::spawn_blocking(move || run_child(request))
        .await
        .unwrap();

    assert!(
        output.status.success(),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let terminal: Value = serde_json::from_slice(
        output
            .stdout
            .split(|byte| *byte == b'\n')
            .rfind(|line| !line.is_empty())
            .expect("direct V2 execution emits a terminal JSONL event"),
    )
    .unwrap();
    assert_eq!(terminal["success"], true, "{terminal}");
    assert_eq!(terminal["run_metadata"]["transport"], "http");
    assert_eq!(terminal["run_metadata"]["workload"], "scheduled");

    let peers = connection_log.peers.lock().unwrap().clone();
    assert_eq!(peers.len(), 9, "one server request per authored turn");

    // Each of the three thread-per-core workers owns one persistent
    // worker-local connection (at most one in-flight request per thread + HTTP
    // keep-alive), so the run uses exactly three distinct peers: `Independent`
    // hands each thread a static share of the authored request budget and a
    // one-wide slice of the 3-wide concurrency cap (`slice_phase_for_thread`).
    let distinct: std::collections::BTreeSet<_> = peers.iter().collect();
    assert_eq!(
        distinct.len(),
        3,
        "worker_count=3 must open exactly three worker-local connections: {peers:?}"
    );

    // Deterministic-per-topology slice: the authored budgets of warmup(3) and
    // profiling(6) split into each thread's `owned_positions` over three threads
    // — 1 warmup + 2 profiling = 3 turns per connection. That budget split is
    // static; the cross-thread interleaving *order* is a benign scheduling
    // race, but the per-connection turn counts are fixed.
    for peer in &distinct {
        let count = peers.iter().filter(|p| p == peer).count();
        assert_eq!(
            count, 3,
            "each worker-local connection must dispatch its balanced 3-turn slice: {peers:?}"
        );
    }

    let report: Value =
        serde_json::from_slice(&std::fs::read(artifact_target.join("aiperf-v2.json")).unwrap())
            .unwrap();
    assert_eq!(
        report["warmup_metrics"]["request_count"]["series"][0]["stats"]["total"], 3.0,
        "warmup accounting must sum to the phase budget after the sharded merge: {report}"
    );
    assert_eq!(
        report["metrics"]["request_count"]["series"][0]["stats"]["total"], 6.0,
        "profiling accounting must sum to the phase budget after the sharded merge: {report}"
    );

    server.abort();
}
