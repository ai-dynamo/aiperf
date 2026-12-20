// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

use std::io::{Read, Write};
use std::process::{Command, Stdio};

use aiperf_core::protocol::runner_v2::{RunRequestV2, decode_run_request_v2};
use serde_json::{Value, json};

fn graph_rows() -> Vec<serde_json::Value> {
    vec![
        json!({
            "session_id": "root",
            "turns": [
                {
                    "messages": [{"role": "user", "content": "root-0"}],
                    "forks": [{"child": "fork", "background": true}],
                    "spawns": [{"children": ["spawn"], "join_at": 1}],
                    "max_tokens": 1,
                },
                {
                    "messages": [{"role": "user", "content": "root-1"}],
                    "max_tokens": 1,
                },
            ],
        }),
        json!({
            "session_id": "fork",
            "turns": [
                {
                    "messages": [{"role": "user", "content": "fork-0"}],
                    "max_tokens": 1,
                }
            ],
        }),
        json!({
            "session_id": "spawn",
            "turns": [
                {
                    "messages": [{"role": "user", "content": "spawn-0"}],
                    "max_tokens": 1,
                }
            ],
        }),
    ]
}

fn online_graph_request(h: &AIPerfHarness) -> Value {
    json!({
        "protocol_version": 2,
        "run": {
            "benchmark_id": "e2e-online-graph",
            "artifact_dir": h.artifact_path(),
            "cli_command": null,
            "label": "",
            "random_seed": 7,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {},
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": DEFAULT_MODEL}]},
                "endpoint": {
                    "type": "chat",
                    "url_strategy": "round_robin",
                    "urls": [format!("{}/v1/chat/completions", h.mock.url)],
                    "streaming": true,
                    "use_legacy_max_tokens": false,
                    "per_chunk_usage": false,
                    "use_server_token_count": true,
                    "timeout_seconds": 21600.0,
                    "connection_reuse": "pooled",
                    "ssl_verify": true,
                    "connection_limit": 2500,
                    "keepalive_timeout": 300.0,
                    "download_video_content": false,
                    "polling_interval_seconds": 0.1,
                    "extra": {},
                    "headers": {},
                    "http2": false,
                    "wait_for_model_timeout": 0.0,
                    "wait_for_model_interval": 5.0,
                    "wait_for_model_mode": "inference",
                    "proxy_from_env": false
                },
                "datasets": [{
                    "type": "file",
                    "format": "dag_jsonl",
                    "sampling": "sequential",
                    "options": {},
                    "records": graph_rows()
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
                    "seamless": false,
                    "sessions": 1,
                    "concurrency": 2
                }],
                "transport": {"type": "http"},
                "runtime": {"workers": 2, "workers_min": null, "worker_groups": 1, "ui": "none"},
                "metrics": {"slos": {}, "steady_state": {"enabled": false}},
                "artifacts": {"trace": false, "inputs_path": "inputs.json", "records_path": "profile_export.jsonl"},
                "export": {
                    "visibility": {"dev_mode": false, "show_internal_metrics": false, "show_experimental_metrics": false},
                    "genai_perf": {"enabled": false, "json": false, "csv": false},
                    "console_txt": {"enabled": false, "width": 140, "title": "AIPerf", "metrics": {}, "model_names": [], "usage_diff_threshold_pct": 10.0, "osl_mismatch_threshold_pct": 5.0, "osl_mismatch_max_tokens": 50.0},
                    "server_metrics": {"json": false, "csv": false},
                    "plugin_exporters": []
                },
                "gpu_telemetry": {"enabled": false, "collector": "dcgm", "mode": "summary", "metrics_file": null, "urls": []},
                "server_metrics": {"enabled": false, "formats": ["json"], "urls": [], "discovery": {"mode": "auto", "namespace": null, "label_selector": null}},
                "network_latency": {"enabled": false, "mean_ms": null, "ping_interval": 1.0},
                "accuracy": null,
                "agent": null,
                "endpoint_profiles": {},
                "scenario": null,
                "replay_engine": null,
                "burst_phase_starts": null,
                "system_idle_gap_cap_seconds": null,
                "ignore_trace_delays": false,
                "trajectory_start_min_ratio": 0.25,
                "trajectory_start_max_ratio": 0.75,
                "unsafe_override": false
            }
        }
    })
}

fn execute_graph_request(request: Value) -> std::process::Output {
    let request: RunRequestV2 =
        serde_json::from_value(request).expect("complete typed graph request fixture");
    // The envelope's production serializer restores required nullable fields
    // omitted by BenchmarkRun's standalone Serialize implementation.
    let mut request_wire = serde_json::to_vec(&request).expect("encode canonical graph request");
    decode_run_request_v2(&request_wire)
        .expect("canonical graph request satisfies strict wire codec");
    request_wire.push(b'\n');
    let mut child = Command::new(exec_binary())
        .arg("--execute-v2")
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn aiperf execute");
    let mut stdin = child.stdin.take().expect("aiperf stdin");
    stdin.write_all(&request_wire).unwrap();
    stdin.flush().unwrap();
    let mut stdout_pipe = child.stdout.take().expect("aiperf stdout");
    let stdout = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stdout_pipe.read_to_end(&mut bytes).unwrap();
        bytes
    });
    let mut stderr_pipe = child.stderr.take().expect("aiperf stderr");
    let stderr = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stderr_pipe.read_to_end(&mut bytes).unwrap();
        bytes
    });
    let status = child.wait().unwrap();
    drop(stdin);
    let stdout = stdout.join().expect("drain aiperf stdout");
    let stderr = stderr.join().expect("drain aiperf stderr");
    std::process::Output {
        status,
        stdout,
        stderr,
    }
}

#[tokio::test]
async fn test_online_graph_terminal_reports_run_metadata() {
    let h = AIPerfHarness::new().await;
    let output = execute_graph_request(online_graph_request(&h));
    let std::process::Output {
        status,
        stdout,
        stderr,
    } = output;
    assert!(
        status.success(),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&stdout),
        String::from_utf8_lossy(&stderr)
    );
    let terminal = stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<Value>(line).expect("protocol-v2 event JSON"))
        .find(|event| event["event"] == "run_terminal")
        .expect("run_terminal event");
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["success"], true);
    assert_eq!(
        terminal["run_metadata"]["transport"], "http",
        "terminal={terminal}"
    );
    assert_eq!(
        terminal["run_metadata"]["workload"], "graph",
        "terminal={terminal}"
    );

    // This graph has a real root turn-1 join on the spawned child. Inspect the
    // emitted native report, not only the graph's internal BranchTally event.
    let artifacts = ArtifactReader {
        dir: h.artifact_path().to_path_buf(),
    };
    let report = artifacts.native_json();
    assert_eq!(report["branch_stats"]["parents_suspended"], 1, "{report:#}");
    assert_eq!(report["branch_stats"]["parents_resumed"], 1, "{report:#}");
}

async fn graph_http_admission_harness() -> AIPerfHarness {
    // Request capture is opt-in; without it a zero-wire assertion is vacuous.
    AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 8,
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    })
    .await
}

fn single_terminal_graph_http_run(h: &AIPerfHarness, endpoint_type: &str) -> RunResult {
    let input = write_jsonl(
        h.artifact_path(),
        "terminal.dag.jsonl",
        &[json!({
            "session_id": "root",
            "turns": [{
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "streaming": false
            }]
        })],
    )
    .display()
    .to_string();
    h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type {endpoint_type} \
             --input-file {input} --custom-dataset-type dag_jsonl --num-conversations 1 \
             --concurrency 1 --random-seed 7 --export-level raw --ui simple",
            h.mock.url
        ),
        300,
    )
}

fn captured_graph_http_inference_requests(h: &AIPerfHarness) -> usize {
    // Capture also wraps the 404 fallback, so a misdispatched /v1/realtime
    // request is recorded despite having no handler. Chat witnesses readiness;
    // Responses is retained as an additional wrong-route inference control.
    h.mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| {
            matches!(
                capture.route.as_str(),
                "/v1/realtime" | "/v1/responses" | "/v1/chat/completions"
            )
        })
        .count()
}

#[tokio::test]
async fn graph_http_capture_records_realtime_fallback() {
    let h = graph_http_admission_harness().await;
    // Startup has completed its /health polling. Exclude that harness traffic
    // before the POST so the exact snapshot witnesses only the fallback probe.
    h.mock.state.clear_request_captures();
    let body = json!({"model": DEFAULT_MODEL, "input": "capture fallback control"});
    let response = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .expect("loopback capture probe client")
        .post(format!("{}/v1/realtime", h.mock.url))
        .json(&body)
        .send()
        .await
        .expect("POST to the realtime fallback");
    assert_eq!(response.status(), reqwest::StatusCode::NOT_FOUND);
    let captures = h.mock.state.request_captures();
    assert_eq!(captures.len(), 1, "the fallback request must be captured");
    assert_eq!(captures[0].method, "POST");
    assert_eq!(captures[0].route, "/v1/realtime");
    assert_eq!(
        serde_json::from_slice::<Value>(&captures[0].body).expect("captured fallback body"),
        body
    );
    assert_eq!(
        captured_graph_http_inference_requests(&h),
        1,
        "the refusal oracle must count an actual misdispatch to /v1/realtime"
    );
}

#[tokio::test]
async fn graph_realtime_over_http_refused_at_profile_binding() {
    let h = graph_http_admission_harness().await;
    let r = single_terminal_graph_http_run(&h, "realtime");
    assert!(
        !r.success(),
        "realtime over HTTP must be refused, got success: {}",
        r.output()
    );
    // Pin diagnostic forwarding through the native CLI, not only the unit's
    // direct factory construction.
    let output = r.output();
    assert!(
        output.contains("no HTTP/SSE fallback") && output.contains("realtime"),
        "refusal must name the endpoint and missing fallback capability: {output}"
    );
    assert_eq!(
        captured_graph_http_inference_requests(&h),
        0,
        "profile binding must refuse before captured realtime/chat/Responses inference"
    );
}

async fn assert_graph_http_endpoint_admitted(endpoint_type: &str, route: &str) {
    let h = graph_http_admission_harness().await;
    let r = single_terminal_graph_http_run(&h, endpoint_type);
    assert!(
        r.success(),
        "{endpoint_type} over HTTP must remain admitted: {}",
        r.output()
    );
    assert_eq!(
        h.mock
            .state
            .request_captures()
            .iter()
            .filter(|capture| capture.route == route)
            .count(),
        1,
        "the single graph node must reach the expected {endpoint_type} inference route"
    );
    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 1, "expected one raw graph record");
    assert_eq!(records[0]["status"], 200, "{}", records[0]);
    assert!(records[0]["error"].is_null(), "{}", records[0]);
}

#[tokio::test]
async fn graph_chat_over_http_remains_admitted() {
    assert_graph_http_endpoint_admitted("chat", "/v1/chat/completions").await;
}

#[tokio::test]
async fn graph_responses_over_http_uses_declared_fallback() {
    assert_graph_http_endpoint_admitted("responses", "/v1/responses").await;
}

fn graph_mixed_profile_readiness_request(h: &AIPerfHarness, additional_endpoint: &str) -> Value {
    // Additional profiles belong to the strict native request contract, not
    // public Config-v2 authoring. Reuse the complete request fixture above.
    let mut request = online_graph_request(h);
    let cfg = &mut request["run"]["cfg"];
    cfg["endpoint"]["urls"] = json!([h.mock.url]);
    cfg["endpoint"]["streaming"] = json!(false);
    cfg["endpoint"]["wait_for_model_timeout"] = json!(30.0);
    cfg["endpoint"]["wait_for_model_interval"] = json!(0.1);
    cfg["endpoint_profiles"] = json!({
        "additional": {
            "type": additional_endpoint,
            "urls": [h.mock.url],
            "streaming": false,
            "wait_for_model_timeout": 0.0
        }
    });
    cfg["datasets"][0]["records"] = json!([{
        "session_id": "root",
        "turns": [{
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
            "streaming": false
        }]
    }]);
    cfg["tokenizer"]["name"] = json!(default_tokenizer());
    cfg["runtime"]["workers"] = json!(1);
    cfg["phases"][0]["concurrency"] = json!(1);
    cfg["artifacts"]["raw_path"] = json!("profile_export_raw.jsonl");
    request
}

#[tokio::test]
async fn graph_mixed_realtime_profile_refused_before_chat_readiness() {
    let h = graph_http_admission_harness().await;
    let result = execute_graph_request(graph_mixed_profile_readiness_request(&h, "realtime"));
    let output = format!(
        "{}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(
        !result.status.success(),
        "invalid graph must fail: {output}"
    );
    assert!(
        output.contains("no HTTP/SSE fallback")
            && output.contains("realtime")
            && output.contains("additional"),
        "the additional profile must fail capability admission: {output}"
    );
    assert_eq!(
        captured_graph_http_inference_requests(&h),
        0,
        "invalid graph admission must precede even the valid chat profile's readiness inference"
    );
}

#[tokio::test]
async fn graph_chat_readiness_and_responses_profile_remain_admitted() {
    let h = graph_http_admission_harness().await;
    // Responses declares HTTP fallback but not a readiness request. Keep that
    // profile's readiness disabled while witnessing the chat readiness probe.
    let result = execute_graph_request(graph_mixed_profile_readiness_request(&h, "responses"));
    assert!(
        result.status.success(),
        "valid mixed graph must run: stdout={} stderr={}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    let captures = h.mock.state.request_captures();
    let chat_bodies: Vec<Value> = captures
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice(&capture.body).expect("captured chat request JSON"))
        .collect();
    assert_eq!(
        chat_bodies.len(),
        2,
        "one readiness probe and one graph node"
    );
    assert!(
        chat_bodies.iter().any(|body| {
            body["messages"] == json!([{"role": "user", "content": "Lo"}])
                && body["max_tokens"] == 1
        }),
        "the dialect-owned chat readiness probe must still reach the server: {chat_bodies:?}"
    );
    assert!(
        chat_bodies
            .iter()
            .any(|body| { body["messages"] == json!([{"role": "user", "content": "hello"}]) }),
        "the graph request must be distinct from readiness: {chat_bodies:?}"
    );
    assert!(
        captures
            .iter()
            .all(|capture| capture.route != "/v1/responses"),
        "an unused Responses profile with readiness disabled must not send inference"
    );
    let records = ArtifactReader {
        dir: h.artifact_path().to_path_buf(),
    }
    .raw_records();
    assert_eq!(records.len(), 1, "readiness is not a benchmark raw record");
    assert_eq!(records[0]["status"], 200, "{}", records[0]);
    assert!(records[0]["error"].is_null(), "{}", records[0]);
}
