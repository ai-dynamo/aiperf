// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process-level byte parity for native WEKA and Dynamo graph inputs.

use std::io::{Read, Write};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

use axum::{
    Router,
    body::Bytes,
    extract::State,
    http::{HeaderMap, header},
    response::{IntoResponse, Response},
    routing::post,
};
use serde_json::{Value, json};
use wait_timeout::ChildExt;

use crate::common;

#[derive(Debug)]
struct CapturedRequest {
    body: Bytes,
    session_id: Option<String>,
    parent_session_id: Option<String>,
    session_final: Option<String>,
    correlation_id: Option<String>,
}

#[derive(Default)]
struct WireCapture {
    requests: Mutex<Vec<CapturedRequest>>,
}

async fn chat(
    State(capture): State<Arc<WireCapture>>,
    headers: HeaderMap,
    body: Bytes,
) -> impl IntoResponse {
    let header = |name: &'static str| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    };
    capture.requests.lock().unwrap().push(CapturedRequest {
        body,
        session_id: header("x-dynamo-session-id"),
        parent_session_id: header("x-dynamo-parent-session-id"),
        session_final: header("x-dynamo-session-final"),
        correlation_id: header("x-correlation-id"),
    });
    (
        [(header::CONTENT_TYPE, "text/event-stream")],
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hidden\",\"content\":\"ok\"}}]}\n\n\
         data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":1}}\n\n\
         data: [DONE]\n\n",
    )
}

fn capabilities() -> Value {
    serde_json::to_value(
        aiperf::execute_mode::capabilities_catalog().expect("capabilities catalog"),
    )
    .expect("catalog to Value")
}

fn benchmark_run(source: Value) -> Value {
    let mut endpoint = source["resources"]["endpoints"]["profiles"][0].clone();
    endpoint.as_object_mut().unwrap().remove("id");
    let mut cfg = json!({
        "models": source["resources"]["models"],
        "endpoint": endpoint,
        "datasets": [source["workload"]["config"]["dataset"]],
        "phases": source["workload"]["config"]["phases"],
        "tokenizer": source["workload"]["config"]["tokenizer"],
        "transport": {"type": source["transport"]["type"]},
        "runtime": {"workers": source["workload"]["config"]["worker_count"]}
    });
    if let Some(engine) = source["workload"]["config"].get("replay_engine") {
        cfg["replay_engine"] = engine.clone();
    }
    // Side-channel telemetry producers live at the canonical top level of
    // `cfg` (`gpu_telemetry`, `server_metrics`, `network_latency`); the graph
    // path accepts and runs them exactly as the scheduled path does. The
    // authored source nests them under `resources.sidecars` for readability.
    if let Some(sidecars) = source["resources"]["sidecars"].as_object() {
        let cfg = cfg.as_object_mut().unwrap();
        for (name, body) in sidecars {
            cfg.insert(name.clone(), body.clone());
        }
    }
    json!({
        "benchmark_id": source["identity"]["benchmark_id"],
        "artifact_dir": source["artifact_target"],
        "random_seed": source["identity"]["random_seed"],
        "cfg": cfg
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
    stdin.flush().unwrap();
    let mut stdout_pipe = child.stdout.take().unwrap();
    let stdout = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stdout_pipe.read_to_end(&mut bytes).unwrap();
        bytes
    });
    let mut stderr_pipe = child.stderr.take().unwrap();
    let stderr = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stderr_pipe.read_to_end(&mut bytes).unwrap();
        bytes
    });
    let status = match child.wait_timeout(Duration::from_secs(30)).unwrap() {
        Some(status) => status,
        None => {
            child.kill().unwrap();
            let _ = child.wait();
            panic!("native execute child did not drain and shut down within 30 seconds")
        }
    };
    drop(stdin);
    Output {
        status,
        stdout: stdout.join().unwrap(),
        stderr: stderr.join().unwrap(),
    }
}

fn direct_request(mut request: Value) -> Value {
    request["run"] = benchmark_run(request["run"].take());
    common::direct_request(request)
}

fn synthesis() -> Value {
    json!({
        "speedup_ratio": 1.0,
        "prefix_len_multiplier": 1.0,
        "prefix_root_multiplier": 1,
        "prompt_len_multiplier": 1.0,
        "output_len_multiplier": 1.0,
        "idle_gap_cap_seconds": 60.0,
        "corpus": "sonnet"
    })
}

fn hermes_trace() -> Value {
    json!({
        "config": "sanitized-config",
        "model": "sanitized-model",
        "hardware": "sanitized-hardware",
        "engine": "sanitized-engine",
        "harness": "sanitized-harness",
        "task_id": "sanitized-task",
        "trial": 1,
        "tools": [{"type": "function", "function": {"name": "must-stay-inert"}}],
        "turns": [{
            "prompt_tokens": 3,
            "uncached_prompt_tokens": 3,
            "completion_tokens": 4,
            "input_messages": [{"role": "system", "content": "sanitized system"}],
            "output_message": {"role": "assistant", "content": "sanitized response"},
            "prefill_s": 0.125,
            "decode_s": 0.25
        }],
        "totals": {
            "prompt_tokens_peak": 3,
            "uncached_prompt_tokens": 3,
            "completion_tokens": 4,
            "prefill_s": 0.125,
            "decode_s": 0.25,
            "total_s": 0.375
        }
    })
}

fn hermes_trace_with_calls(call_count: usize) -> Value {
    let mut trace = hermes_trace();
    let turns = (0..call_count)
        .map(|index| {
            json!({
                "prompt_tokens": 3,
                "uncached_prompt_tokens": 3,
                "completion_tokens": 4,
                "input_messages": [{"role": "user", "content": format!("request-{index}")}],
                "output_message": {"role": "assistant", "content": format!("recorded-{index}")},
                "prefill_s": 0.125,
                "decode_s": 0.25
            })
        })
        .collect::<Vec<_>>();
    trace["turns"] = json!(turns);
    trace["totals"]["prompt_tokens_peak"] = json!(3);
    trace["totals"]["uncached_prompt_tokens"] = json!(3 * call_count);
    trace["totals"]["completion_tokens"] = json!(4 * call_count);
    trace["totals"]["prefill_s"] = json!(0.125 * call_count as f64);
    trace["totals"]["decode_s"] = json!(0.25 * call_count as f64);
    trace["totals"]["total_s"] = json!(0.375 * call_count as f64);
    trace
}

#[derive(Default)]
struct HangingCapture {
    requests: AtomicUsize,
    started: tokio::sync::Notify,
}

async fn hanging_chat(State(capture): State<Arc<HangingCapture>>, _body: Bytes) -> Response {
    capture.requests.fetch_add(1, Ordering::SeqCst);
    capture.started.notify_one();
    std::future::pending::<Response>().await
}

struct FailFastCapture {
    requests: AtomicUsize,
    rendezvous: Arc<Barrier>,
}

struct ConcurrentCapture {
    requests: AtomicUsize,
    rendezvous: Arc<Barrier>,
}

async fn concurrent_chat(
    State(capture): State<Arc<ConcurrentCapture>>,
    _body: Bytes,
) -> impl IntoResponse {
    capture.requests.fetch_add(1, Ordering::SeqCst);
    let rendezvous = capture.rendezvous.clone();
    tokio::task::spawn_blocking(move || rendezvous.wait())
        .await
        .expect("provider concurrency rendezvous task");
    (
        [(header::CONTENT_TYPE, "text/event-stream")],
        "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n\
         data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":1}}\n\n\
         data: [DONE]\n\n",
    )
}

async fn fail_fast_chat(State(capture): State<Arc<FailFastCapture>>, _body: Bytes) -> Response {
    let ordinal = capture.requests.fetch_add(1, Ordering::SeqCst);
    let rendezvous = capture.rendezvous.clone();
    tokio::task::spawn_blocking(move || rendezvous.wait())
        .await
        .expect("provider rendezvous task");
    if ordinal == 0 {
        return (
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            "sanitized provider failure",
        )
            .into_response();
    }
    std::future::pending::<Response>().await
}

fn exo_recording() -> Value {
    let tools = json!([{"type": "function", "function": {"name": "must-stay-inert"}}]);
    let request_messages = json!([{"role": "system", "content": "sanitized system"}]);
    json!({
        "format": "mini-swe-agent-recording-1.0",
        "mini_version": "sanitized-version",
        "task": "sanitized task",
        "metadata": {
            "instance_id": "sanitized-harness:sanitized-task:trial-1",
            "model_name": "sanitized-model",
            "benchmark": "EXO-hermes-sanity-checks",
            "source": {
                "project": "EXO",
                "format": "hermes-v2026.5.16-trace",
                "path": "source.json",
                "config": "sanitized-config",
                "hardware": "sanitized-hardware",
                "engine": "sanitized-engine",
                "speculative": null,
                "harness": "sanitized-harness",
                "task_id": "sanitized-task",
                "trial": 1,
                "score": null,
                "totals": {
                    "prompt_tokens_peak": 3,
                    "uncached_prompt_tokens": 3,
                    "completion_tokens": 4,
                    "prefill_s": 0.125,
                    "decode_s": 0.25,
                    "total_s": 0.375
                }
            },
            "conversion": {
                "suite": "EXO Hermes Sanity Checks",
                "mode": "inference_only",
                "history_reconstruction": "concatenated Hermes input_messages deltas",
                "recorded_tools_in_provider_request": true,
                "tool_execution_events": 0,
                "absolute_timestamps_available": false,
                "sampling_parameters_available": false
            },
            "tools": tools
        },
        "summary": {
            "started_at": 0.0,
            "finished_at": 0.375,
            "total_duration_ns": 375000000,
            "total_duration_ms": 375.0,
            "model_calls": 1,
            "tool_calls": 0,
            "model_duration_ns": 375000000,
            "model_duration_ms": 375.0,
            "tool_duration_ns": 0,
            "tool_duration_ms": 0.0,
            "model_time_fraction": 1.0,
            "tool_time_fraction": 0.0
        },
        "events": [{
            "id": 0,
            "type": "model_call",
            "timestamp": 0.0,
            "step": 0,
            "duration_ns": 375000000,
            "duration_ms": 375.0,
            "request_messages": request_messages,
            "provider_request": {
                "model": "sanitized-model",
                "messages": request_messages,
                "stream": true,
                "tools": tools,
                "tool_choice": "auto"
            },
            "response_message": {
                "role": "assistant",
                "content": "sanitized response",
                "extra": {
                    "actions": [],
                    "cost": 0.0,
                    "response": {"usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "total_tokens": 7
                    }},
                    "timing": {
                        "source": "EXO-hermes-sanity-checks",
                        "ttft_duration_ms": 125.0,
                        "generation_duration_ms": 250.0,
                        "stream_total_duration_ms": 375.0,
                        "recorded_prompt_tokens": 3,
                        "recorded_uncached_prompt_tokens": 3,
                        "recorded_completion_tokens": 4,
                        "streamed": true
                    }
                }
            },
            "actions": [],
            "cost": 0.0
        }],
        "trajectory": {"messages": [
            {"role": "system", "content": "sanitized system"},
            {"role": "assistant", "content": "sanitized response"}
        ]}
    })
}

fn exo_manifest(recording: &str) -> Value {
    json!({
        "format": "EXO-hermes-sanity-checks-conversion-1.0",
        "source": "sanitized-source",
        "output_compression": "none",
        "scanned": 1,
        "converted": 1,
        "filters": {
            "config": null,
            "harness": null,
            "task_id": null,
            "trial": null,
            "limit": null
        },
        "recordings": [{
            "recording": recording,
            "source": "source.json",
            "config": "sanitized-config",
            "hardware": "sanitized-hardware",
            "engine": "sanitized-engine",
            "speculative": null,
            "harness": "sanitized-harness",
            "task_id": "sanitized-task",
            "trial": 1,
            "score": null,
            "model_calls": 1,
            "prompt_tokens_peak": 3,
            "completion_tokens": 4,
            "recorded_total_s": 0.375
        }]
    })
}

fn request(
    endpoint: &str,
    artifact_target: &std::path::Path,
    benchmark_id: &str,
    dataset: Value,
) -> Value {
    json!({
        "protocol_version": 2,
        "operation": "execute",
        "run": {
            "identity": {"benchmark_id": benchmark_id, "random_seed": 20_260_707_u64},
            "artifact_target": artifact_target,
            "resources": {
                "models": {
                    "strategy": "round_robin",
                    "items": [{"name": "recorded-model"}]
                },
                "endpoints": {"profiles": [{
                    "id": "default",
                    "type": "chat",
                    "urls": [endpoint],
                    "streaming": true,
                    "use_server_token_count": true,
                    "wait_for_model_timeout": 0.0,
                    "wait_for_model_interval": 5.0,
                    "wait_for_model_mode": "inference"
                }]}
            },
            "transport": {"type": "http", "config": {}},
            "workload": {"type": "graph", "config": {
                "worker_count": 1,
                "dataset": dataset,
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
                    "seamless": false,
                    "sessions": 1,
                    "concurrency": 1
                }]
            }}
        }
    })
}

fn assert_success(output: &Output) {
    assert!(
        output.status.success(),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let terminal = terminal(output);
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["success"], true);
}

fn terminal(output: &Output) -> Value {
    output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<Value>(line).unwrap())
        .find(|event| event["event"] == "run_terminal")
        .expect("native child emits run_terminal")
}

#[test]
fn native_execute_reports_the_smallest_rejected_weka_peak() {
    let temporary = tempfile::tempdir().unwrap();
    let mut selected_synthesis = synthesis();
    selected_synthesis["max_context_length"] = json!(20);
    let dataset = json!({
        "type": "file",
        "format": "weka_trace",
        "sampling": "sequential",
        "options": {},
        "synthesis": selected_synthesis,
        "records": [
            {
                "id": "large",
                "models": ["recorded-model"],
                "block_size": 16,
                "hash_id_scope": "local",
                "requests": [{
                    "t": 0.0,
                    "type": "n",
                    "model": "recorded-model",
                    "in": 120,
                    "out": 4,
                    "hash_ids": [1]
                }]
            },
            {
                "id": "small",
                "models": ["recorded-model"],
                "block_size": 16,
                "hash_id_scope": "local",
                "requests": [{
                    "t": 0.0,
                    "type": "n",
                    "model": "recorded-model",
                    "in": 40,
                    "out": 4,
                    "hash_ids": [1]
                }]
            }
        ]
    });
    let output = run_child(request(
        "http://127.0.0.1:1",
        &temporary.path().join("rejected-artifacts"),
        "rejected-weka-peak",
        dataset,
    ));
    assert!(
        !output.status.success(),
        "native execute unexpectedly succeeded"
    );
    let terminal = terminal(&output);
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["success"], false);
    let message = terminal["errors"]
        .as_array()
        .and_then(|errors| errors.first())
        .and_then(|error| error["message"].as_str())
        .expect("failed native run must include one diagnostic");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        message.contains("Smallest trace requires 44 tokens; raise --max-context-length to at least that (e.g. --max-context-length 44) to admit any trace."),
        "terminal={terminal}"
    );
    assert!(
        !stderr.contains("Connection refused"),
        "context rejection must precede endpoint I/O: stderr={stderr}"
    );
}

/// A graph run must accept and run the same GPU/network/server telemetry
/// side-channels the scheduled path does. Telemetry is a barrier-synchronized
/// side-channel, not part of the workload, so an enabled-but-unreachable source
/// is tolerated (it logs and is skipped) and the run still completes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_run_accepts_enabled_but_unreachable_telemetry_sidecars() {
    let app = Router::new()
        .route("/v1/chat/completions", post(chat))
        .with_state(Arc::new(WireCapture::default()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let endpoint = format!("http://{address}");
    let temporary = tempfile::tempdir().unwrap();
    let dynamo_path = temporary.path().join("trace.jsonl");
    let dynamo_record = json!({
        "schema": "dynamo.request.trace.v1",
        "event_type": "request_end",
        "event_time_unix_ms": 1_000_200,
        "event_source": "dynamo",
        "agent_context": {"session_id": "telemetry"},
        "request": {
            "request_id": "request-0",
            "model": "recorded-model",
            "input_tokens": 16,
            "output_tokens": 1,
            "cached_tokens": 0,
            "request_received_ms": 1_000_000,
            "total_time_ms": 200,
            "ttft_ms": 100,
            "replay": {
                "trace_block_size": 16,
                "input_length": 16,
                "input_sequence_hashes": [123456789]
            }
        }
    });
    std::fs::write(&dynamo_path, serde_json::to_vec(&dynamo_record).unwrap()).unwrap();

    let dataset = json!({
        "type": "file",
        "format": "dynamo_trace",
        "sampling": "sequential",
        "options": {},
        "synthesis": synthesis(),
        "path": dynamo_path
    });
    let mut request = request(
        &endpoint,
        &temporary.path().join("telemetry-artifacts"),
        "graph-telemetry",
        dataset,
    );
    // An unreachable DCGM endpoint plus a fixed-mean network calibration and a
    // server-metrics scrape target: none reachable, all authored in the
    // canonical top-level telemetry vocabulary the direct wire accepts.
    request["run"]["resources"]["sidecars"] = json!({
        "gpu_telemetry": {
            "enabled": true,
            "collector": "dcgm",
            "mode": "summary",
            "metrics_file": null,
            "urls": ["http://127.0.0.1:1/metrics"]
        },
        "network_latency": {"enabled": true, "mean_ms": 0.25, "ping_interval": 1.0},
        "server_metrics": {
            "enabled": true,
            "formats": ["json"],
            "urls": ["http://127.0.0.1:1/metrics"],
            "discovery": {"mode": "auto", "namespace": null, "label_selector": null}
        }
    });
    let output = tokio::task::spawn_blocking(move || run_child(request))
        .await
        .unwrap();
    assert_success(&output);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn config_v2_weka_and_dynamo_dispatch_byte_identical_http_bodies() {
    let capture = Arc::new(WireCapture::default());
    let app = Router::new()
        .route("/v1/chat/completions", post(chat))
        .with_state(capture.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let capabilities = capabilities();
    assert!(
        capabilities["transport"].get("http").is_some(),
        "{capabilities}"
    );
    let endpoint = format!("http://{address}");
    let temporary = tempfile::tempdir().unwrap();
    let dynamo_path = temporary.path().join("trace.jsonl");
    let dynamo_record = json!({
        "schema": "dynamo.request.trace.v1",
        "event_type": "request_end",
        "event_time_unix_ms": 1_000_200,
        "event_source": "dynamo",
        "agent_context": {"session_id": "parity"},
        "request": {
            "request_id": "request-0",
            "model": "recorded-model",
            "input_tokens": 16,
            "output_tokens": 1,
            "cached_tokens": 0,
            "request_received_ms": 1_000_000,
            "total_time_ms": 200,
            "ttft_ms": 100,
            "replay": {
                "trace_block_size": 16,
                "input_length": 16,
                "input_sequence_hashes": [123456789]
            }
        }
    });
    std::fs::write(&dynamo_path, serde_json::to_vec(&dynamo_record).unwrap()).unwrap();

    let weka_dataset = json!({
        "type": "file",
        "format": "weka_trace",
        "sampling": "sequential",
        "options": {},
        "synthesis": synthesis(),
        "records": [{
            "id": "parity",
            "models": ["recorded-model"],
            "block_size": 16,
            // 'global' stays here on purpose: with the
            // graph arm pinned, the oracle-strict trajectory rejection is off this
            // path, and 'local' would confound the byte-identity comparison —
            // per-trace scope changes the synthesized bytes
            // (the `content.rs` module in graph-recorded-trace).
            "hash_id_scope": "global",
            "requests": [{
                "t": 0.0,
                "type": "s",
                "model": "recorded-model",
                "in": 16,
                "out": 1,
                "hash_ids": [123456789],
                "api_time": 0.2,
                "ttft": 0.1
            }]
        }]
    });
    let dynamo_dataset = json!({
        "type": "file",
        "format": "dynamo_trace",
        "sampling": "sequential",
        "options": {},
        "synthesis": synthesis(),
        "path": dynamo_path
    });
    let weka_artifacts = temporary.path().join("weka-artifacts");
    let dynamo_artifacts = temporary.path().join("dynamo-artifacts");

    let mut weka = request(
        &endpoint,
        &weka_artifacts,
        "weka-recorded-parity",
        weka_dataset,
    );
    // Byte-identity with the Dynamo trace is a graph-compilation property;
    // pin the graph arm (the default trajectory arm reconstructs
    // differently).
    weka["run"]["workload"]["config"]["replay_engine"] = json!("graph");
    assert_success(
        &tokio::task::spawn_blocking(move || run_child(weka))
            .await
            .unwrap(),
    );
    let dynamo = request(
        &endpoint,
        &dynamo_artifacts,
        "dynamo-recorded-parity",
        dynamo_dataset,
    );
    assert_success(
        &tokio::task::spawn_blocking(move || run_child(dynamo))
            .await
            .unwrap(),
    );

    let captured = capture.requests.lock().unwrap();
    assert_eq!(captured.len(), 2);
    let weka = captured
        .iter()
        .find(|request| request.session_id.is_none())
        .expect("WEKA request without Dynamo identity headers");
    let dynamo = captured
        .iter()
        .find(|request| request.session_id.is_some())
        .expect("Dynamo request with identity headers");
    assert_eq!(weka.body, dynamo.body, "exact HTTP request body bytes");

    let body: Value = serde_json::from_slice(&weka.body).unwrap();
    assert_eq!(body["model"], "recorded-model");
    assert_eq!(body["max_completion_tokens"], 1);
    assert_eq!(body["stream"], true);
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    assert_eq!(body["messages"][0]["role"], "user");
    assert!(
        body["messages"][0]["content"]
            .as_str()
            .is_some_and(|content| !content.is_empty())
    );
    assert_eq!(
        dynamo.session_id.as_deref(),
        Some("parity::phase-0::parity::instance-0")
    );
    assert_eq!(dynamo.parent_session_id, None);
    assert_eq!(dynamo.session_final.as_deref(), Some("true"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_execute_v2_routes_request_replay_and_preserves_first_history() {
    let capture = Arc::new(WireCapture::default());
    let app = Router::new()
        .route("/v1/chat/completions", post(chat))
        .with_state(capture.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let temporary = tempfile::tempdir().unwrap();
    let recording = temporary.path().join("recording.json");
    let manifest = temporary.path().join("manifest.json");
    // Derive expectations from the immutable fixture bytes before handing
    // them to the native child.  This makes the artifact assertion prove that
    // the importer preserved the acquired EXO identities, rather than merely
    // proving that it emitted some digest-shaped strings.
    let recording_bytes = serde_json::to_vec(&exo_recording()).unwrap();
    let manifest_bytes = serde_json::to_vec(&exo_manifest("recording.json")).unwrap();
    let expected_manifest_digest = blake3::hash(&manifest_bytes).to_hex().to_string();
    let expected_source_digests = json!([
        {"source_name": "manifest.json", "blake3": expected_manifest_digest},
        {
            "source_name": "recording.json",
            "blake3": blake3::hash(&recording_bytes).to_hex().to_string()
        }
    ]);
    std::fs::write(&recording, recording_bytes).unwrap();
    std::fs::write(&manifest, manifest_bytes).unwrap();
    let dataset = json!({
        "type": "file",
        "format": "agent_recording",
        "path": "manifest.json",
        "sampling": "sequential",
        "options": {},
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0,
            "replay_root": temporary.path(),
            "source_format": "exo_hermes_sanity_checks"
        }
    });
    let run = request(
        &format!("http://{address}"),
        &temporary.path().join("request-replay-artifacts"),
        "request-replay-native",
        dataset,
    );
    let output = tokio::task::spawn_blocking(move || run_child(run))
        .await
        .unwrap();
    assert_success(&output);

    let captured = capture.requests.lock().unwrap();
    assert_eq!(captured.len(), 1);
    let body: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(
        body["messages"],
        json!([{"role": "system", "content": "sanitized system"}])
    );
    assert_eq!(body["model"], "recorded-model");
    assert_eq!(body["max_completion_tokens"], 4);
    assert_eq!(body["stream"], true);
    assert!(
        body.get("tools").is_none(),
        "recorded tools stay inert: {body}"
    );
    assert!(
        body.get("tool_choice").is_none(),
        "recorded tool choice stays inert: {body}"
    );

    let requests = std::fs::read_to_string(
        temporary
            .path()
            .join("request-replay-artifacts/request-replay/requests.jsonl"),
    )
    .expect("raw request replay artifact");
    let provenance = std::fs::read_to_string(
        temporary
            .path()
            .join("request-replay-artifacts/request-replay/provenance.jsonl"),
    )
    .expect("source provenance artifact");
    let results = std::fs::read_to_string(
        temporary
            .path()
            .join("request-replay-artifacts/request-replay/results.jsonl"),
    )
    .expect("live result artifact");
    let request_fact: Value = serde_json::from_str(requests.lines().next().unwrap()).unwrap();
    let result_fact: Value = serde_json::from_str(results.lines().next().unwrap()).unwrap();
    let provenance_fact: Value = serde_json::from_str(provenance.lines().next().unwrap()).unwrap();
    assert_eq!(request_fact["messages"], body["messages"]);
    // The artifact contract keeps its field names on the graph route.
    for field in [
        "call_index",
        "session_index",
        "trace_identity",
        "scheduled_offset_ns",
        "started_ns",
        "max_output_tokens",
        "exclusion",
        "messages",
    ] {
        assert!(
            request_fact.get(field).is_some(),
            "request fact lacks {field}: {request_fact}"
        );
    }
    for field in [
        "call_index",
        "trace_identity",
        "started_ns",
        "completed_ns",
        "elapsed_ns",
        "exclusion",
        "assistant_message",
        "response",
        "completion_tokens",
    ] {
        assert!(
            result_fact.get(field).is_some(),
            "result fact lacks {field}: {result_fact}"
        );
    }
    for field in [
        "assistant_message",
        "response_text",
        "finish_reason",
        "response_id",
    ] {
        assert!(
            result_fact["response"].get(field).is_some(),
            "result response lacks {field}: {result_fact}"
        );
    }
    for field in [
        "call_index",
        "trace_identity",
        "recorded_response",
        "source",
    ] {
        assert!(
            provenance_fact.get(field).is_some(),
            "provenance fact lacks {field}: {provenance_fact}"
        );
    }
    assert_eq!(request_fact["call_index"], 0);
    assert_eq!(request_fact["max_output_tokens"], 4);
    assert_eq!(request_fact["exclusion"], Value::Null);
    assert_eq!(result_fact["assistant_message"]["role"], "assistant");
    assert_eq!(result_fact["assistant_message"]["content"], "ok");
    assert_eq!(
        result_fact["response"]["assistant_message"]["content"],
        "ok"
    );
    assert_eq!(
        result_fact["response"]["response_text"], "ok",
        "request-replay keeps visible content, not the reasoning-inclusive outputs join"
    );
    assert_eq!(
        provenance_fact["recorded_response"]["role"], "assistant",
        "{provenance_fact}"
    );
    // The wire correlation identity is the request-replay identity.
    let trace_identity = request_fact["trace_identity"].as_str().unwrap();
    assert_eq!(
        captured[0].correlation_id.as_deref(),
        Some(format!("request-replay:{trace_identity}:0").as_str())
    );
    assert_eq!(
        provenance_fact["source"]["corpus"]["source_format"],
        "hermes-v2026.5.16-trace"
    );
    assert_eq!(
        provenance_fact["source"]["corpus"]["exo_manifest_digest"], expected_manifest_digest,
        "EXO manifest digest must preserve the exact acquired manifest bytes: {provenance_fact}"
    );
    assert_eq!(
        provenance_fact["source"]["corpus"]["source_digests"], expected_source_digests,
        "EXO provenance must retain the ordered acquired manifest and recording identities: {provenance_fact}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_request_replay_accepts_hermes_json_directory_and_zip_sources() {
    let capture = Arc::new(WireCapture::default());
    let app = Router::new()
        .route("/v1/chat/completions", post(chat))
        .with_state(capture.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let temporary = tempfile::tempdir().unwrap();
    let trace = serde_json::to_vec(&hermes_trace()).unwrap();
    let json_source = temporary.path().join("trace.json");
    std::fs::write(&json_source, &trace).unwrap();
    let directory = temporary.path().join("traces");
    std::fs::create_dir(&directory).unwrap();
    std::fs::write(directory.join("trace.json"), &trace).unwrap();
    let archive = temporary.path().join("traces.zip");
    let archive_file = std::fs::File::create(&archive).unwrap();
    let mut writer = zip::ZipWriter::new(archive_file);
    writer
        .start_file("trace.json", zip::write::SimpleFileOptions::default())
        .unwrap();
    writer.write_all(&trace).unwrap();
    writer.finish().unwrap();

    for (index, source) in [&json_source, &directory, &archive].into_iter().enumerate() {
        let dataset = json!({
            "type": "file",
            "format": "agent_recording",
            "path": source,
            "sampling": "sequential",
            "options": {},
            "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "hermes"}
        });
        let run = request(
            &format!("http://{address}"),
            &temporary.path().join(format!("source-{index}-artifacts")),
            &format!("request-replay-source-{index}"),
            dataset,
        );
        let output = tokio::task::spawn_blocking(move || run_child(run))
            .await
            .unwrap();
        assert_success(&output);
    }

    let captured = capture.requests.lock().unwrap();
    assert_eq!(captured.len(), 3);
    for request in &*captured {
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(
            body["messages"],
            json!([{"role": "system", "content": "sanitized system"}])
        );
        assert_eq!(body["max_completion_tokens"], 4);
        assert!(body.get("tools").is_none(), "tools leaked into {body}");
        assert!(
            body.get("tool_choice").is_none(),
            "tool choice leaked into {body}"
        );
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_execute_v2_rejects_unsafe_request_replay_before_traffic() {
    use std::os::unix::fs::symlink;

    let capture = Arc::new(WireCapture::default());
    let app = Router::new()
        .route("/v1/chat/completions", post(chat))
        .with_state(capture.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let temporary = tempfile::tempdir().unwrap();
    let target = temporary.path().join("target.json");
    let source = temporary.path().join("trace.json");
    std::fs::write(&target, serde_json::to_vec(&hermes_trace()).unwrap()).unwrap();
    symlink(&target, &source).unwrap();
    let dataset = json!({
        "type": "file",
        "format": "agent_recording",
        "path": source,
        "sampling": "sequential",
        "options": {},
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "hermes"}
    });
    let run = request(
        &format!("http://{address}"),
        &temporary.path().join("unsafe-request-replay-artifacts"),
        "request-replay-unsafe",
        dataset,
    );
    let output = tokio::task::spawn_blocking(move || run_child(run))
        .await
        .unwrap();

    assert!(!output.status.success());
    assert!(capture.requests.lock().unwrap().is_empty());
    let terminal = terminal(&output);
    let message = terminal["errors"][0]["message"].as_str().unwrap();
    assert!(
        message.contains("symlink") || message.contains("regular file"),
        "{message}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_request_replay_uses_phase_concurrency_and_request_budget() {
    let capture = Arc::new(ConcurrentCapture {
        requests: AtomicUsize::new(0),
        rendezvous: Arc::new(Barrier::new(2)),
    });
    let app = Router::new()
        .route("/v1/chat/completions", post(concurrent_chat))
        .with_state(capture.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let temporary = tempfile::tempdir().unwrap();
    let source = temporary.path().join("trace.json");
    std::fs::write(
        &source,
        serde_json::to_vec(&hermes_trace_with_calls(3)).unwrap(),
    )
    .unwrap();
    let dataset = json!({
        "type": "file",
        "format": "agent_recording",
        "path": source,
        "sampling": "sequential",
        "options": {},
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "hermes"}
    });
    let mut run = request(
        &format!("http://{address}"),
        &temporary.path().join("phase-policy-artifacts"),
        "request-replay-phase-policy",
        dataset,
    );
    run["run"]["workload"]["config"]["worker_count"] = json!(1);
    run["run"]["workload"]["config"]["phases"][0]["concurrency"] = json!(2);
    run["run"]["workload"]["config"]["phases"][0]["requests"] = json!(2);

    let output = tokio::task::spawn_blocking(move || run_child(run))
        .await
        .unwrap();
    assert_success(&output);
    assert_eq!(
        capture.requests.load(Ordering::SeqCst),
        2,
        "the authored phase request budget, not the three-call corpus or one runtime worker, controls admission"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_request_replay_provider_failure_cancels_peers_and_preserves_failure() {
    // The first failed call latches the request-only fail-fast policy, which
    // stops admission and cancels the hung in-flight peer.
    let capture = Arc::new(FailFastCapture {
        requests: AtomicUsize::new(0),
        rendezvous: Arc::new(Barrier::new(2)),
    });
    let app = Router::new()
        .route("/v1/chat/completions", post(fail_fast_chat))
        .with_state(capture.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let temporary = tempfile::tempdir().unwrap();
    let source = temporary.path().join("trace.json");
    std::fs::write(
        &source,
        serde_json::to_vec(&hermes_trace_with_calls(3)).unwrap(),
    )
    .unwrap();
    let artifact_dir = temporary.path().join("provider-failure-artifacts");
    let dataset = json!({
        "type": "file",
        "format": "agent_recording",
        "path": source,
        "sampling": "sequential",
        "options": {},
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "hermes"}
    });
    let mut run = request(
        &format!("http://{address}"),
        &artifact_dir,
        "request-replay-provider-failure",
        dataset,
    );
    run["run"]["workload"]["config"]["phases"][0]["concurrency"] = json!(2);
    run["run"]["workload"]["config"]["phases"][0]["requests"] = json!(3);

    let output = tokio::task::spawn_blocking(move || run_child(run))
        .await
        .unwrap();
    assert!(!output.status.success());
    assert_eq!(capture.requests.load(Ordering::SeqCst), 2);
    let terminal = terminal(&output);
    let message = terminal["errors"][0]["message"].as_str().unwrap();
    // The graph route reports the failed call as a provider failure of its
    // request-replay trace.
    assert_eq!(
        terminal["errors"][0]["code"], "execution_failed",
        "{terminal}"
    );
    assert!(
        message.contains("model provider failed") && message.contains("request-replay:"),
        "provider failure must survive adapter terminalization: {terminal}"
    );
    assert!(
        !message.contains("direct engine cancelled")
            && !message.contains("request-replay execution cancelled"),
        "an ordinary provider failure must not become SIGINT cancellation: {terminal}"
    );
    let results = std::fs::read_to_string(artifact_dir.join("request-replay/results.jsonl"))
        .unwrap_or_else(|error| {
            panic!(
                "fail-fast results artifact: {error}; terminal: {terminal}; stderr: {}",
                String::from_utf8_lossy(&output.stderr)
            )
        });
    let facts = results
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert!(
        facts.iter().any(|fact| fact["cancelled"] == true),
        "{facts:?}"
    );
    assert!(
        facts.iter().any(|fact| fact.get("error").is_some()),
        "{facts:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_request_replay_control_cancellation_drains_and_writes_artifacts() {
    let capture = Arc::new(HangingCapture::default());
    let app = Router::new()
        .route("/v1/chat/completions", post(hanging_chat))
        .with_state(capture.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let temporary = tempfile::tempdir().unwrap();
    let source = temporary.path().join("trace.json");
    std::fs::write(&source, serde_json::to_vec(&hermes_trace()).unwrap()).unwrap();
    let artifact_dir = temporary.path().join("external-cancel-artifacts");
    let dataset = json!({
        "type": "file",
        "format": "agent_recording",
        "path": source,
        "sampling": "sequential",
        "options": {},
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "hermes"}
    });
    let request = direct_request(request(
        &format!("http://{address}"),
        &artifact_dir,
        "request-replay-external-cancel",
        dataset,
    ));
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
    stdin
        .write_all(&serde_json::to_vec(&request).unwrap())
        .unwrap();
    stdin.write_all(b"\n").unwrap();
    stdin.flush().unwrap();
    let mut stdout_pipe = child.stdout.take().unwrap();
    let stdout = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stdout_pipe.read_to_end(&mut bytes).unwrap();
        bytes
    });
    let mut stderr_pipe = child.stderr.take().unwrap();
    let stderr = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stderr_pipe.read_to_end(&mut bytes).unwrap();
        bytes
    });

    tokio::time::timeout(Duration::from_secs(10), async {
        while capture.requests.load(Ordering::SeqCst) == 0 {
            capture.started.notified().await;
        }
    })
    .await
    .expect("provider request must start");
    stdin
        .write_all(
            br#"{"protocol_version":2,"command_id":"cancel-replay","command":{"type":"cancel"}}
"#,
        )
        .unwrap();
    stdin.flush().unwrap();
    let status = match child.wait_timeout(Duration::from_secs(10)).unwrap() {
        Some(status) => status,
        None => {
            child.kill().unwrap();
            let _ = child.wait();
            panic!("external request-replay cancellation did not drain the executor")
        }
    };
    drop(stdin);
    let output = Output {
        status,
        stdout: stdout.join().unwrap(),
        stderr: stderr.join().unwrap(),
    };
    assert!(!output.status.success());
    let events = output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert!(
        events.iter().any(|event| {
            event["event"] == "control_result"
                && event["command_id"] == "cancel-replay"
                && event["outcome"] == "accepted"
        }),
        "{events:?}"
    );
    let terminal = events
        .iter()
        .find(|event| event["event"] == "run_terminal")
        .expect("cancelled terminal event");
    assert_eq!(output.status.code(), Some(130));
    assert_eq!(terminal["outcome"], "cancelled");
    assert_eq!(terminal["success"], false);
    assert_eq!(terminal["errors"][0]["code"], "cancelled");
    assert!(
        !terminal["errors"][0]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("transport"),
        "external cancellation must not be reported as a transport failure: {terminal}"
    );
    let results = std::fs::read_to_string(artifact_dir.join("request-replay/results.jsonl"))
        .expect("external-cancellation results artifact");
    assert!(
        results.lines().any(|line| {
            serde_json::from_str::<Value>(line).is_ok_and(|fact| fact["cancelled"] == true)
        }),
        "{results}"
    );
}

/// The wire-level half: a hand-built `RunRequestV2` carrying
/// `dataset.graph.source_format: aiperf_trajectory` crosses `--execute-v2` and
/// the engine replays the trajectory's recorded calls. The parent-resolved
/// half (Config v2 → the self-spawned `--execute-v2`) is the e2e side
/// (`tests/e2e/test_aiperf_trajectory_replay.rs`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_execute_v2_replays_an_aiperf_trajectory_source() {
    use aiperf_core::model::agent::limits::AgentCounters;
    use aiperf_core::model::agent::limits::AgentLimits;
    use aiperf_core::model::agent::limits::AgentTimeLedger;
    use aiperf_core::model::agent::limits::ChildLimits;
    use aiperf_core::model::agent::limits::TokenLimits;
    use aiperf_core::model::agent::spec::TrajectoryMode;
    use aiperf_core::model::agent::stop::AgentStopReason;
    use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
    use aiperf_core::model::agent::trajectory::AgentPath;
    use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
    use aiperf_core::model::agent::trajectory::ModelCallIndex;
    use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
    use aiperf_core::model::agent::trajectory::StartedEvent;
    use aiperf_core::model::agent::trajectory::StoppedEvent;
    use aiperf_core::model::agent::trajectory::TrajectoryEvent;
    use aiperf_core::model::agent::trajectory::TrajectoryRecord;
    use aiperf_core::model::agent::trajectory::Usage;
    use aiperf_core::model::exchange::measure::FinishReason;
    use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
    use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};

    // The fixture: a two-call session written by the production trajectory
    // writer (Full mode: trajectory.jsonl + blobs.idx + blobs/<sha256>).
    let temporary = tempfile::tempdir().unwrap();
    let attempt = temporary.path().join("trial-0");
    std::fs::create_dir(&attempt).unwrap();
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .unwrap();
    let blob = |bytes: &'static [u8]| sink.blob(bytes::Bytes::from_static(bytes)).expect("blob");
    let limits = AgentLimits {
        max_parallel_tool_calls: std::num::NonZeroU8::MIN,
        model_calls: NonZeroU32::new(4).unwrap(),
        tool_calls: None,
        max_tool_calls_per_turn: Some(NonZeroU32::new(32).unwrap()),
        command_timeout_ns: NonZeroU64::new(60_000_000_000).unwrap(),
        tokens: TokenLimits::default(),
        context_tokens: None,
        enable_summarize: false,
        proactive_summarization_threshold: None,
        wall_time_ns: None,
        working_time_ns: None,
        history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).unwrap()),
        max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).unwrap(),
        consecutive_format_errors: Some(NonZeroU8::new(3).unwrap()),
        children: ChildLimits::default(),
    };
    let base = 1_000_000_000_i64;
    let record = |seq: u64, at_ns: i64, event: TrajectoryEvent| TrajectoryRecord {
        persistence: None,
        seq,
        path: AgentPath::root(),
        at_ns,
        event,
    };
    let planned = |seq: u64, at_ns: i64, call: u32, appended: Vec<_>| {
        record(
            seq,
            at_ns,
            TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: ModelCallIndex::new(call),
                appended,
                policy_records: Vec::new(),
                tools: Some(blob(br#"[{"function":{"name":"echo","parameters":{"type":"object"}},"type":"function"}]"#)),
                sampling: blob(br#"{"max_tokens":4096,"temperature":0.7}"#),
                max_output_tokens: Some(4096),
            }),
        )
    };
    let completed = |seq: u64, at_ns: i64, call: u32, message: &'static [u8]| {
        record(
            seq,
            at_ns,
            TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
                call: ModelCallIndex::new(call),
                message: blob(message),
                tool_calls: vec![],
                finish: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 9,
                    cached_prompt_tokens: 0,
                    completion_tokens: 3,
                },
                record_uuid: uuid::Uuid::new_v4(),
            }),
        )
    };
    let records = vec![
        record(
            0,
            base,
            TrajectoryEvent::Started(Box::new(StartedEvent {
                program: AgentDefinitionDigest::new("b".repeat(64)).unwrap(),
                limits,
                parent_call: None,
                session_id: "stdio-trajectory".to_owned(),
            })),
        ),
        planned(
            1,
            base + 1_000,
            0,
            vec![
                blob(br#"{"role":"system","content":"s"}"#),
                blob(br#"{"role":"user","content":"first"}"#),
            ],
        ),
        completed(
            2,
            base + 2_000_000_000,
            0,
            br#"{"role":"assistant","content":"a1"}"#,
        ),
        planned(
            3,
            base + 2_500_000_000,
            1,
            vec![
                blob(br#"{"role":"assistant","content":"a1"}"#),
                blob(br#"{"role":"user","content":"second"}"#),
            ],
        ),
        completed(
            4,
            base + 3_000_000_000,
            1,
            br#"{"role":"assistant","content":"a2"}"#,
        ),
        record(
            5,
            base + 3_000_001_000,
            TrajectoryEvent::Stopped(Box::new(StoppedEvent {
                stop: AgentStopReason::Submitted,
                ledger: AgentTimeLedger::default(),
                counters: AgentCounters::default(),
            })),
        ),
    ];
    for record in records {
        sink.submit(record).await.unwrap();
    }
    sink.close().await.unwrap();

    let capture = Arc::new(WireCapture::default());
    let app = Router::new()
        .route("/v1/chat/completions", post(chat))
        .with_state(capture.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let dataset = json!({
        "type": "file",
        "format": "agent_recording",
        "path": attempt,
        "sampling": "sequential",
        "options": {},
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "aiperf_trajectory"}
    });
    let run = request(
        &format!("http://{address}"),
        &temporary.path().join("trajectory-replay-artifacts"),
        "trajectory-replay",
        dataset,
    );
    let output = tokio::task::spawn_blocking(move || run_child(run))
        .await
        .unwrap();
    assert_success(&output);

    let captured = capture.requests.lock().unwrap();
    assert_eq!(captured.len(), 2, "one replayed request per recorded call");
    let first: Value = serde_json::from_slice(&captured[0].body).unwrap();
    let second: Value = serde_json::from_slice(&captured[1].body).unwrap();
    assert_eq!(
        first["messages"],
        json!([
            {"role": "system", "content": "s"},
            {"role": "user", "content": "first"}
        ])
    );
    assert_eq!(
        second["messages"],
        json!([
            {"role": "system", "content": "s"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "second"}
        ])
    );
    for body in [&first, &second] {
        assert_eq!(body["model"], json!("recorded-model"));
        assert_eq!(body["max_completion_tokens"], json!(4096));
        assert_eq!(body["temperature"], json!(0.7));
        assert_eq!(
            body["tools"],
            json!([{"type": "function", "function": {"name": "echo", "parameters": {"type": "object"}}}]),
            "the recorded tools payload is offered: {body}"
        );
    }
}
