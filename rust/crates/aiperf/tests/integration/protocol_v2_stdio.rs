// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process-level coverage for strict protocol-v2 bootstrap and validation.

use std::io::Write;
use std::process::{Command, Output, Stdio};
#[cfg(target_os = "linux")]
use std::thread;
#[cfg(target_os = "linux")]
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::common;

fn runner_capabilities() -> Value {
    serde_json::to_value(
        aiperf::execute_mode::capabilities_catalog().expect("capabilities catalog"),
    )
    .expect("catalog to Value")
}

fn request() -> Value {
    json!({
        "protocol_version": 2,
        "run": {
            "benchmark_id": "v2-process",
            "artifact_dir": "/tmp/aiperf-v2-never-created",
            "cfg": {
                "models": {"items": [{"name": "mock-model"}]},
                "endpoint": {
                    "type": "chat",
                    "urls": ["http://127.0.0.1:9"],
                    "streaming": true
                },
                "datasets": [{"prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm"}, "sampling": "sequential", "turn_delay_ratio": 1.0, "type": "synthetic", "entries": 1}],
                "phases": [{
                    "name": "profiling",
                    "type": "concurrency",
                    "exclude_from_results": false,
                    "concurrency": 1,
                    "requests": 1
                }],
                "transport": {"type": "http"},
                "runtime": {"workers": 1}
            },
            "cli_command": null,
            "label": "",
            "random_seed": null,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {}
        }
    })
}

fn graph_grpc_request() -> Value {
    let mut request = request();
    request["run"]["cfg"]["transport"]["type"] = json!("grpc");
    request["run"]["cfg"]["datasets"] = json!([{
        "type": "file",
        "format": "dag_jsonl",
        "sampling": "sequential",
        "options": {},
        "records": [{
            "session_id": "static-validation",
            "turns": [{"messages": [{"role": "user", "content": "hello"}]}]
        }]
    }]);
    request
}

fn run(request: &Value, flag: &str) -> Output {
    run_with_env(request, flag, &[])
}

fn run_with_env(request: &Value, flag: &str, environment: &[(&str, &str)]) -> Output {
    run_document(&common::direct_request(request.clone()), flag, environment)
}

/// Run one already-canonical stdin document verbatim.
///
/// [`run_with_env`] repairs a concise fixture into the canonical direct
/// request first, so it cannot express a document the repair must not touch.
/// Only the pre-v2 bare run needs this path: `common::direct_request` passes
/// unknown members through verbatim, so the closed-envelope refusals still use
/// [`run`].
fn run_document(document: &Value, flag: &str, environment: &[(&str, &str)]) -> Output {
    let mut child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg(flag)
    .envs(environment.iter().copied())
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin
        .write_all(serde_json::to_string(document).unwrap().as_bytes())
        .unwrap();
    stdin.write_all(b"\n").unwrap();
    stdin.flush().unwrap();

    // Execute treats control-stdin EOF as caller cancellation. Keep the duplex
    // session open until the child exits; every terminal path exits explicitly.
    let output = child.wait_with_output().unwrap();
    drop(stdin);
    output
}

fn one_json_line(stdout: &[u8]) -> Value {
    let lines = stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>();
    assert_eq!(lines.len(), 1, "stdout={}", String::from_utf8_lossy(stdout));
    serde_json::from_slice(lines[0]).unwrap()
}

fn assert_static_rejection(request: &Value, expected_message: &str) {
    let output = run(request, "--validate-v2");
    let response = one_json_line(&output.stdout);

    assert_eq!(output.status.code(), Some(1));
    assert_eq!(response["event"], "run_validation");
    assert_eq!(response["success"], false);
    assert_eq!(response["completeness"], "static");
    assert_eq!(response["errors"][0]["code"], "invalid_run");
    assert!(
        response["errors"][0]["message"]
            .as_str()
            .is_some_and(|message| message.contains(expected_message)),
        "response={response}"
    );
}

#[test]
fn execute_v2_rejects_invalid_rate_series_with_phase_context() {
    let directory = tempfile::tempdir().unwrap();
    let mut input = request();
    input["run"]["artifact_dir"] = json!(directory.path());
    input["run"]["cfg"]["phases"] = json!([{
        "name": "profiling",
        "type": "constant",
        "exclude_from_results": false,
        "requests": 1,
        "rate": 5.0,
        "rate_series": {
            "points": [
                {"time_s": 0.0, "qps": 2.0},
                {"time_s": 5.0, "qps": 0.0},
            ]
        }
    }]);
    let output = run(&input, "--execute-v2");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "stdout:\n{}\nstderr:\n{stderr}",
        String::from_utf8_lossy(&output.stdout),
    );
    let events = output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<Value>(line).expect("protocol event"))
        .collect::<Vec<_>>();
    assert_eq!(events.first().expect("run_started")["event"], "run_started");
    let terminal = events.last().expect("terminal event");
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["success"], false);
    assert_eq!(terminal["stage"], "execution");
    assert_eq!(terminal["errors"][0]["code"], "execution_failed");
    let message = terminal["errors"][0]["message"]
        .as_str()
        .expect("terminal error message");
    for expected in [
        "phase 0 rate_series",
        "point 1",
        "qps must be greater than 0",
    ] {
        assert!(
            message.contains(expected),
            "execute-v2 terminal error must contain {expected:?}:\nstdout:\n{}\nstderr:\n{stderr}",
            String::from_utf8_lossy(&output.stdout),
        );
    }
}

fn accept_origin(listener: &std::net::TcpListener) -> std::net::TcpStream {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false).unwrap();
                stream
                    .set_read_timeout(Some(std::time::Duration::from_secs(30)))
                    .unwrap();
                return stream;
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(
                    std::time::Instant::now() < deadline,
                    "origin accept timed out"
                );
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(error) => panic!("origin accept failed: {error}"),
        }
    }
}

fn assert_public_dataset_503(
    name: &str,
    format: &str,
    path: &str,
    attempts: usize,
    reason: &str,
    credentialed: bool,
) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let body = "x".repeat(600);
    let reason = reason.to_owned();
    let expected_reason = aiperf_core::model::exchange::redact::redact_diagnostic(&reason);
    let origin = std::thread::spawn(move || {
        for _ in 0..attempts {
            let mut stream = accept_origin(&listener);
            let mut request = [0; 8192];
            assert!(std::io::Read::read(&mut stream, &mut request).unwrap() > 0);
            std::io::Write::write_all(
                &mut stream,
                format!(
                    "HTTP/1.1 503 {reason}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
                .as_bytes(),
            )
            .unwrap();
        }
    });
    let url = if credentialed {
        format!("http://dataset-user:dataset-password@{address}{path}?api_key=dataset-query-secret")
    } else {
        format!("http://{address}{path}")
    };
    let scratch = tempfile::tempdir().unwrap();
    let cache = scratch.path().join("cache");
    let mut input = request();
    input["run"]["artifact_dir"] = json!(scratch.path().join("artifacts"));
    input["run"]["cfg"]["tokenizer"] = json!({"name": "cl100k_base", "revision": "main", "trust_remote_code": false, "apply_chat_template": false});
    input["run"]["cfg"]["endpoint"]["wait_for_model_timeout"] = json!(0.0);
    input["run"]["cfg"]["datasets"] = json!([{
        "type": "public",
        "name": name,
        "format": format,
        "source": {"type": "url", "url": url},
        "options": {},
        "sampling": "sequential"
    }]);
    let output = run_with_env(
        &input,
        "--execute-v2",
        &[
            ("AIPERF_DATASET_CACHE_DIR", cache.to_str().unwrap()),
            ("HF_HUB_OFFLINE", "1"),
            ("NETRC", ""),
        ],
    );
    let diagnostic = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    if let Err(error) = origin.join() {
        panic!("origin task failed: {error:?}; diagnostic={diagnostic}");
    }
    assert_eq!(output.status.code(), Some(1));
    let tag = if name == "sharegpt" {
        "ShareGPT"
    } else {
        "SpecBench"
    };
    let redacted_url = aiperf_core::model::exchange::redact::redact_url(&url);
    let expected = format!(
        "Failed to download {tag} dataset from {redacted_url}: HTTP 503 {expected_reason}: {}...",
        "x".repeat(500)
    );
    assert!(diagnostic.contains(&expected), "diagnostic={diagnostic}");
    if credentialed {
        for secret in [
            "dataset-user",
            "dataset-password",
            "dataset-query-secret",
            "reason-user",
            "reason-password",
            url.as_str(),
        ] {
            assert!(
                !diagnostic.contains(secret),
                "leaked {secret:?}: {diagnostic}"
            );
        }
    }
    assert!(
        !cache.exists() || std::fs::read_dir(&cache).unwrap().count() == 0,
        "a failed public download must not leave a cache entry"
    );
}

#[test]
fn direct_sharegpt_http_error_names_the_dataset_url_status_type_and_bounded_body() {
    assert_public_dataset_503(
        "sharegpt",
        "sharegpt",
        "/sharegpt.json",
        1,
        "Service Unavailable",
        false,
    );
}

#[test]
fn direct_spec_bench_http_error_names_the_dataset_url_status_type_and_bounded_body() {
    assert_public_dataset_503(
        "spec_bench",
        "spec_bench",
        "/question.jsonl",
        1,
        "Service Unavailable",
        false,
    );
}

#[test]
fn direct_public_dataset_http_error_redacts_url_credentials_and_preserves_reason() {
    assert_public_dataset_503(
        "spec_bench",
        "spec_bench",
        "/question.jsonl",
        1,
        "Dataset Backend Refusal https://reason-user:reason-password@reason.invalid/",
        true,
    );
}

#[test]
fn direct_public_dataset_refused_redirect_keeps_the_structured_acquisition_error() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let origin = std::thread::spawn(move || {
        let mut stream = accept_origin(&listener);
        let mut request = [0; 8192];
        assert!(std::io::Read::read(&mut stream, &mut request).unwrap() > 0);
        std::io::Write::write_all(
            &mut stream,
            b"HTTP/1.1 302 Dataset Redirect\r\nLocation: http://example.invalid/steal\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )
        .unwrap();
    });
    let scratch = tempfile::tempdir().unwrap();
    let cache = scratch.path().join("cache");
    let url = format!("http://{address}/question.jsonl");
    let mut input = request();
    input["run"]["artifact_dir"] = json!(scratch.path().join("artifacts"));
    input["run"]["cfg"]["tokenizer"] = json!({"name": "cl100k_base", "revision": "main", "trust_remote_code": false, "apply_chat_template": false});
    input["run"]["cfg"]["endpoint"]["wait_for_model_timeout"] = json!(0.0);
    input["run"]["cfg"]["datasets"] = json!([{
        "type": "public", "name": "spec_bench", "format": "spec_bench",
        "source": {"type": "url", "url": url},
        "options": {}, "sampling": "sequential"
    }]);
    let output = run_with_env(
        &input,
        "--execute-v2",
        &[
            ("AIPERF_DATASET_CACHE_DIR", cache.to_str().unwrap()),
            ("HF_HUB_OFFLINE", "1"),
            ("NETRC", ""),
        ],
    );
    let diagnostic = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    if let Err(error) = origin.join() {
        panic!("origin task failed: {error:?}; diagnostic={diagnostic}");
    }
    assert_eq!(output.status.code(), Some(1));
    assert!(
        diagnostic.contains(&format!(
            "Failed to download SpecBench dataset from {url}: HTTP 302 Dataset Redirect:"
        )),
        "diagnostic={diagnostic}"
    );
    assert!(
        diagnostic.contains(
            "AIPerf refuses redirects that leave the original origin — download the file yourself and load the local copy with --input-file"
        ),
        "the redirect remedy must survive: {diagnostic}"
    );
    assert!(!cache.exists() || std::fs::read_dir(&cache).unwrap().count() == 0);
}

fn assert_public_dataset_parse_error(name: &str, format: &str, path: &str) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let origin = std::thread::spawn(move || {
        let mut stream = accept_origin(&listener);
        let mut request = [0; 8192];
        assert!(std::io::Read::read(&mut stream, &mut request).unwrap() > 0);
        let body = "not valid json";
        std::io::Write::write_all(
            &mut stream,
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .as_bytes(),
        )
        .unwrap();
    });
    let scratch = tempfile::tempdir().unwrap();
    let mut input = request();
    input["run"]["artifact_dir"] = json!(scratch.path().join("artifacts"));
    input["run"]["cfg"]["tokenizer"] = json!({"name": "cl100k_base", "revision": "main", "trust_remote_code": false, "apply_chat_template": false});
    input["run"]["cfg"]["endpoint"]["wait_for_model_timeout"] = json!(0.0);
    input["run"]["cfg"]["datasets"] = json!([{
        "type": "public",
        "name": name,
        "format": format,
        "source": {"type": "url", "url": format!("http://{address}{path}")},
        "options": {},
        "sampling": "sequential"
    }]);
    let output = run_with_env(
        &input,
        "--execute-v2",
        &[
            (
                "AIPERF_DATASET_CACHE_DIR",
                scratch.path().join("cache").to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "1"),
            ("NETRC", ""),
        ],
    );
    let diagnostic = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    if let Err(error) = origin.join() {
        panic!("origin task failed: {error:?}; diagnostic={diagnostic}");
    }
    assert_eq!(output.status.code(), Some(1));
    assert!(
        diagnostic.contains("inline record 0: invalid JSON: expected ident at line 1 column 2"),
        "the native origin and parser detail must survive: {diagnostic}"
    );
    assert!(
        !diagnostic.contains("Failed to download"),
        "a successful fetch with malformed content is not a download failure: {diagnostic}"
    );
}

#[test]
fn direct_sharegpt_malformed_200_keeps_the_parse_error() {
    assert_public_dataset_parse_error("sharegpt", "sharegpt", "/sharegpt.json");
}

#[test]
fn direct_spec_bench_malformed_200_keeps_the_parse_error() {
    assert_public_dataset_parse_error("spec_bench", "spec_bench", "/question.jsonl");
}

#[test]
fn direct_public_dataset_connection_failure_preserves_the_transport_type() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/question.jsonl", listener.local_addr().unwrap());
    drop(listener);
    let scratch = tempfile::tempdir().unwrap();
    let cache = scratch.path().join("cache");
    let mut input = request();
    input["run"]["artifact_dir"] = json!(scratch.path().join("artifacts"));
    input["run"]["cfg"]["tokenizer"] = json!({"name": "cl100k_base", "revision": "main", "trust_remote_code": false, "apply_chat_template": false});
    input["run"]["cfg"]["endpoint"]["wait_for_model_timeout"] = json!(0.0);
    input["run"]["cfg"]["datasets"] = json!([{
        "type": "public", "name": "spec_bench", "format": "spec_bench",
        "source": {"type": "url", "url": url},
        "options": {}, "sampling": "sequential"
    }]);
    let output = run_with_env(
        &input,
        "--execute-v2",
        &[
            ("AIPERF_DATASET_CACHE_DIR", cache.to_str().unwrap()),
            ("HF_HUB_OFFLINE", "1"),
            ("NETRC", ""),
        ],
    );
    assert_eq!(output.status.code(), Some(1));
    let diagnostic = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        diagnostic.contains(&format!(
            "Failed to download SpecBench dataset from {url}: ClientConnectorError:"
        )),
        "diagnostic={diagnostic}"
    );
    assert!(!cache.exists() || std::fs::read_dir(&cache).unwrap().count() == 0);
}

#[test]
fn direct_idle_gap_cap_accepts_autodetected_graph_files() {
    let directory = tempfile::tempdir().unwrap();
    for (name, row) in [
        (
            "trace.json",
            json!({"id":"s", "models":[], "block_size":64,
            "hash_id_scope":"local", "requests":[]}),
        ),
        (
            "dag.jsonl",
            json!({"session_id":"s", "turns":[{"messages":[]}]}),
        ),
    ] {
        let path = directory.path().join(name);
        std::fs::write(&path, row.to_string()).unwrap();
        let mut input = request();
        input["run"]["cfg"]["datasets"] = json!([{
            "type":"file", "path":path, "sampling":"sequential", "options":{}
        }]);
        input["run"]["cfg"]["system_idle_gap_cap_seconds"] = json!(0.0);
        let output = run(&input, "--validate-v2");
        let response = one_json_line(&output.stdout);
        assert!(output.status.success(), "{response}");
        assert_eq!(response["success"], true, "{response}");
    }
}

#[test]
fn direct_idle_gap_cap_rejects_autodetected_non_graph_before_endpoint_dispatch() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("ordinary.jsonl");
    std::fs::write(&path, "{\"text\":\"hello\"}\n").unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut input = request();
    input["run"]["cfg"]["endpoint"]["urls"] =
        json!([format!("http://{}", listener.local_addr().unwrap())]);
    input["run"]["cfg"]["datasets"] = json!([{
        "type":"file", "path":path, "sampling":"sequential", "options":{}
    }]);
    input["run"]["cfg"]["system_idle_gap_cap_seconds"] = json!(10.0);
    assert_static_rejection(
        &input,
        "requires a graph replay dataset or scheduled agentic_replay phase",
    );
    let output = run(&input, "--execute-v2");
    assert_eq!(output.status.code(), Some(1));
    let diagnostic = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        diagnostic.contains("requires a graph replay dataset or scheduled agentic_replay phase"),
        "{diagnostic}"
    );
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

#[test]
fn direct_v2_normalizes_unsupported_streaming_before_prefill_validation() {
    let mut input = request();
    input["run"]["cfg"]["endpoint"]["type"] = json!("embeddings");
    input["run"]["cfg"]["phases"][0]["prefill_concurrency"] = json!(1);

    // Embeddings cannot stream. The fallback must clear the typed run before
    // the non-streaming prefill guard reads it, not only in the prepared view.
    assert_static_rejection(&input, "prefill_concurrency");
}

#[test]
fn direct_v2_unsupported_streaming_exports_the_normalized_typed_run() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let origin = std::thread::spawn(move || {
        let mut stream = accept_origin(&listener);
        let mut request = [0; 8192];
        assert!(std::io::Read::read(&mut stream, &mut request).unwrap() > 0);
        let body = json!({
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.25, 0.75]}],
            "model": "mock-model",
            "usage": {"prompt_tokens": 2, "total_tokens": 2}
        })
        .to_string();
        std::io::Write::write_all(
            &mut stream,
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .as_bytes(),
        )
        .unwrap();
    });

    let scratch = tempfile::tempdir().unwrap();
    let artifact_dir = scratch.path().join("artifacts");
    let mut input = common::direct_request(request());
    input["run"]["artifact_dir"] = json!(artifact_dir);
    input["run"]["cfg"]["tokenizer"] = json!({
        "name": "builtin", "revision": "main", "trust_remote_code": false,
        "apply_chat_template": false
    });
    input["run"]["cfg"]["endpoint"]["type"] = json!("chat_embeddings");
    input["run"]["cfg"]["endpoint"]["urls"] = json!([url]);
    input["run"]["cfg"]["endpoint"]["wait_for_model_timeout"] = json!(0.0);
    input["run"]["cfg"]["runtime"]["ui"] = json!("none");
    input["run"]["cfg"]["export"]["genai_perf"] =
        json!({"enabled": true, "json": true, "csv": false});

    let output = run(&input, "--execute-v2");
    let diagnostic = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    origin
        .join()
        .unwrap_or_else(|_| panic!("origin failed: {diagnostic}"));
    assert!(output.status.success(), "diagnostic={diagnostic}");
    let summary: Value = serde_json::from_slice(
        &std::fs::read(artifact_dir.join("profile_export_aiperf.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        summary["input_config"]["endpoint"]["streaming"],
        json!(false),
        "the direct-v2 export must not retain the stale authored streaming flag: {summary}"
    );
}

#[test]
fn direct_validation_rejects_mvp_unpinned_hf_corpus() {
    let mut authored = request();
    let cfg = &mut authored["run"]["cfg"];
    cfg["scenario"] = json!("inferencex-agentx-mvp");
    cfg["datasets"] = json!([{
        "type": "public", "name": "weka_hf", "format": "weka_trace",
        "sampling": "sequential",
        "source": {"type": "hugging_face", "dataset": "other/repo", "split": "train"},
        "options": {},
        "cache_bust": {"target": "first_turn_prefix"}
    }]);
    cfg["phases"][0]["duration"] = json!(900);
    cfg["phases"][0]["timing_mode"] = json!("agentic_replay");
    cfg["system_idle_gap_cap_seconds"] = json!(10.0);
    assert_static_rejection(&authored, "only allows --public-dataset weka_hf");

    authored["run"]["cfg"]["unsafe_override"] = json!(true);
    let output = run(&authored, "--validate-v2");
    assert_no_diagnostic_canary(&output);
    let response = one_json_line(&output.stdout);
    assert!(output.status.success(), "{response}");
    assert_eq!(response["success"], true, "{response}");

    authored["run"]["cfg"]["unsafe_override"] = json!(false);
    authored["run"]["cfg"]["datasets"][0]["source"]["dataset"] =
        json!("semianalysisai/cc-traces-weka-062126");
    let output = run(&authored, "--validate-v2");
    assert_no_diagnostic_canary(&output);
    let response = one_json_line(&output.stdout);
    assert!(output.status.success(), "{response}");
    assert_eq!(response["success"], true, "{response}");
}

#[test]
fn profile_rejects_mvp_unpinned_hf_corpus_before_loading() {
    let scratch = tempfile::tempdir().unwrap();
    let artifacts = scratch.path().join("artifacts");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--model",
        "mock-model",
        "--endpoint-type",
        "chat",
        "--url",
        "http://127.0.0.1:9",
        "--tokenizer",
        "builtin",
        "--dry-run",
        "--public-dataset",
        "weka_hf",
        "--hf-weka-dataset",
        "other/repo",
        "--scenario",
        "inferencex-agentx-mvp",
        "--concurrency",
        "1",
        "--artifact-dir",
        artifacts.to_str().unwrap(),
    ])
    .env("HF_HUB_OFFLINE", "1")
    .output()
    .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        diagnostics.contains("only allows --public-dataset weka_hf"),
        "{diagnostics}"
    );
    assert!(
        diagnostics.contains("--hf-weka-dataset semianalysisai/cc-traces-weka-062126"),
        "{diagnostics}"
    );
    assert!(!artifacts.join("aiperf-v2.json").exists());
    assert!(!artifacts.join("profile_export_aiperf.json").exists());
}

fn assert_protocol_rejection(request: &Value, expected_message: &str) {
    assert_protocol_failure(&run(request, "--validate-v2"), expected_message);
}

/// Assert one already-canonical stdin document is refused at the protocol
/// boundary, without the fixture repair [`run`] performs.
fn assert_document_protocol_rejection(document: &Value, expected_message: &str) {
    assert_protocol_failure(
        &run_document(document, "--validate-v2", &[]),
        expected_message,
    );
}

fn assert_no_diagnostic_canary(output: &Output) {
    for bytes in [&output.stdout, &output.stderr] {
        assert!(
            !String::from_utf8_lossy(bytes).contains("sk-CANARY-498"),
            "protocol rejection must not echo authored keys or values"
        );
    }
}

fn assert_protocol_failure(output: &Output, expected_message: &str) {
    assert_no_diagnostic_canary(output);
    let response = one_json_line(&output.stdout);

    assert_eq!(output.status.code(), Some(2));
    assert_eq!(response["event"], "run_validation");
    assert_eq!(response["success"], false);
    assert_eq!(response["errors"][0]["code"], "invalid_request");
    assert!(
        response["errors"][0]["message"]
            .as_str()
            .is_some_and(|message| message.contains(expected_message)),
        "response={response}"
    );
}

#[cfg(target_os = "linux")]
fn wait_until_shutdown_signals_are_blocked(pid: u32) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let status = std::fs::read_to_string(format!("/proc/{pid}/status"))
            .expect("read direct engine process status");
        let signal_mask = status
            .lines()
            .find_map(|line| line.strip_prefix("SigBlk:\t"))
            .and_then(|mask| u64::from_str_radix(mask, 16).ok())
            .expect("parse direct engine blocked-signal mask");
        let sigint = 1_u64 << (libc::SIGINT - 1);
        let sigterm = 1_u64 << (libc::SIGTERM - 1);
        if (signal_mask & (sigint | sigterm)) == (sigint | sigterm) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "direct engine did not block SIGINT/SIGTERM before stdin readiness"
        );
        thread::sleep(Duration::from_millis(10));
    }
}

/// A direct engine must retain its JSONL contract when cancellation arrives
/// before stdin closes; the Python parent keeps stdin open while writing the
/// private request, so default signal termination would otherwise leave it
/// without a terminal envelope.
#[cfg(target_os = "linux")]
fn assert_direct_cancellation_during_stdin_wait(flag: &str, signal: libc::c_int) {
    let expected_exit = if flag == "--validate-v2" {
        1
    } else if signal == libc::SIGTERM {
        143
    } else {
        130
    };
    let mut child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg(flag)
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("start direct engine");

    // The process mask is readiness: delivery now cannot select the SIGUSR1
    // diagnostics thread or take the default process disposition.
    wait_until_shutdown_signals_are_blocked(child.id());
    let status = unsafe { libc::kill(child.id() as libc::pid_t, signal) };
    assert_eq!(status, 0, "deliver shutdown signal to direct engine");

    // Do not close our stdin pipe yet: cancellation must wake the native
    // poller itself, not merely be noticed after the parent supplies EOF.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = child.try_wait().expect("poll direct engine") {
            assert_eq!(status.code(), Some(expected_exit));
            break;
        }
        assert!(
            Instant::now() < deadline,
            "direct engine did not emit its cancellation failure before stdin closed"
        );
        thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().expect("reap direct engine");
    let response = one_json_line(&output.stdout);
    assert_eq!(output.status.code(), Some(expected_exit));
    assert_eq!(response["success"], false);
    assert_eq!(response["errors"][0]["code"], "cancelled");
    if flag == "--validate-v2" {
        assert_eq!(response["event"], "run_validation");
        assert_eq!(response["completeness"], "static");
    } else {
        assert_eq!(response["event"], "run_terminal");
        assert_eq!(response["stage"], "execution");
    }
}

#[cfg(target_os = "linux")]
fn distributed_rate_series_request(artifact_dir: &std::path::Path) -> Value {
    let mut distributed_request = request();
    distributed_request["run"]["artifact_dir"] = json!(artifact_dir);
    distributed_request["run"]["cfg"]["runtime"]["worker_groups"] = json!(2);
    distributed_request["run"]["cfg"]["runtime"]["workers"] = json!(2);
    distributed_request["run"]["cfg"]["runtime"]["dispatch"] = json!("centralized");
    distributed_request["run"]["cfg"]["tokenizer"] = json!({
        "name": "builtin",
        "revision": "main",
        "trust_remote_code": false,
        "apply_chat_template": false
    });
    distributed_request["run"]["cfg"]["datasets"][0]["entries"] = json!(2);
    distributed_request["run"]["cfg"]["phases"] = json!([{
        "name": "profiling",
        "type": "constant",
        "exclude_from_results": false,
        "seamless": false,
        "requests": 2,
        "rate": 2.0,
        "rate_series": {
            "points": [
                {"time_s": 0.0, "qps": 2.0},
                {"time_s": 5.0, "qps": 4.0},
            ]
        }
    }]);
    distributed_request
}

#[cfg(target_os = "linux")]
fn assert_direct_controller_cancellation(signal: libc::c_int) {
    let expected_exit = if signal == libc::SIGTERM { 143 } else { 130 };
    let temporary = tempfile::tempdir().expect("temporary controller fixture");
    let marker = temporary.path().join("controller-start.events");
    let distributed_request = distributed_rate_series_request(temporary.path());
    let request = common::direct_request(distributed_request);
    let mut child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("--execute-v2")
    .env("AIPERF_E2E_CONTROLLER_START_MARKER", &marker)
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("start distributed direct engine");
    child
        .stdin
        .as_mut()
        .expect("controller stdin")
        .write_all(
            format!(
                "{}\n",
                serde_json::to_string(&request).expect("serialize request")
            )
            .as_bytes(),
        )
        .expect("write controller request");

    // Readiness means the controller launched every worker group, passed the
    // registration + replay-preflight barrier, and triggered START. The
    // controller's own registration budget is 300s; a loaded debug-process
    // startup can cross a 10s bound, so this bounds a genuinely wedged
    // launch without racing a slow one.
    let deadline = Instant::now() + Duration::from_secs(60);
    while !marker.exists() {
        if Instant::now() >= deadline {
            child.kill().expect("stop unready direct controller");
            let output = child
                .wait_with_output()
                .expect("reap unready direct controller");
            panic!(
                "distributed controller did not reach its post-launch readiness marker; stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
        }
        thread::sleep(Duration::from_millis(10));
    }
    let status = unsafe { libc::kill(child.id() as libc::pid_t, signal) };
    assert_eq!(status, 0, "deliver shutdown signal to direct controller");

    // The post-signal bound must cover the controller's graceful cancel path,
    // not just a fast early return: the cancel broadcast waits
    // through the route deadline (min(register timeout, cancel drain) = 10s)
    // plus the ack deadline (cancel drain + 2s transport margin = 12s),
    // escalates unacked groups through the 5s process-shutdown timeout, then
    // still polls the execution future for a partial report through the 15s
    // CONTROLLER_CANCEL_REPORT_DRAIN_TIMEOUT before terminalization. That sums
    // past 40s before engine teardown, so a hung-engine detector set below it
    // can only false-fire; 60s bounds the worst case with headroom.
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if let Some(status) = child.try_wait().expect("poll direct controller") {
            assert_eq!(status.code(), Some(expected_exit));
            break;
        }
        assert!(
            Instant::now() < deadline,
            "distributed direct engine did not cancel after its controller started"
        );
        thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().expect("reap direct controller");
    let events = output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<Value>(line).expect("controller event"))
        .collect::<Vec<_>>();
    assert_eq!(events.first().expect("run_started")["event"], "run_started");
    let response = events.last().expect("terminal event");
    assert_eq!(output.status.code(), Some(expected_exit));
    assert_eq!(response["event"], "run_terminal");
    assert_eq!(response["success"], false);
    assert_eq!(response["stage"], "execution");
    assert_eq!(response["errors"][0]["code"], "cancelled");
    assert!(response["report_path"].is_null());
}

/// The cancellation tests below drive the valid form of this same centralized
/// request through the post-launch START marker. Invalidating one QPS must
/// instead refuse admission before that marker can exist. START is published
/// only after every worker group launched and registered, so this process
/// boundary proves "before START"; the controller's recording startup probe
/// proves the same refusal precedes worker-group launcher execution. The
/// artifact directory does not exist beforehand, so it must not exist after
/// the refusal either: the controller refuses before preparing its root.
#[test]
#[cfg(target_os = "linux")]
fn direct_controller_rejects_invalid_rate_series_before_start() {
    let temporary = tempfile::tempdir().expect("temporary controller fixture");
    let marker = temporary.path().join("invalid-series-start.events");
    let artifact_dir = temporary.path().join("never-created");
    let mut input = distributed_rate_series_request(&artifact_dir);
    input["run"]["cfg"]["phases"][0]["rate_series"]["points"][1]["qps"] = json!(0.0);
    let output = run_with_env(
        &input,
        "--execute-v2",
        &[(
            "AIPERF_E2E_CONTROLLER_START_MARKER",
            marker.to_str().expect("UTF-8 marker path"),
        )],
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "stdout:\n{}\nstderr:\n{stderr}",
        String::from_utf8_lossy(&output.stdout),
    );
    let events = output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<Value>(line).expect("protocol event"))
        .collect::<Vec<_>>();
    let terminal = events.last().expect("terminal event");
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["success"], false);
    assert_eq!(terminal["stage"], "execution");
    assert_eq!(terminal["errors"][0]["code"], "distributed_run_failed");
    let message = terminal["errors"][0]["message"]
        .as_str()
        .expect("terminal error message");
    for expected in [
        "admitting controller-owned routing",
        "controller-owned routing rejected phase \"profiling\"'s rate_series",
        "point 1",
        "qps must be greater than 0",
    ] {
        assert!(
            message.contains(expected),
            "controller terminal error must contain {expected:?}:\n{terminal}"
        );
        assert!(
            stderr.contains(expected),
            "controller stderr must contain {expected:?}:\n{stderr}"
        );
    }
    assert!(
        !marker.exists(),
        "an invalid centralized series must not reach post-launch START"
    );
    assert!(
        std::fs::symlink_metadata(&artifact_dir).is_err(),
        "an invalid centralized series must not create the artifact directory: {}",
        artifact_dir.display()
    );
}

#[test]
#[cfg(target_os = "linux")]
fn direct_execute_sigint_during_stdin_wait_emits_terminal_envelope() {
    assert_direct_cancellation_during_stdin_wait("--execute-v2", libc::SIGINT);
}

#[test]
#[cfg(target_os = "linux")]
fn direct_execute_sigint_during_controller_wait_emits_terminal_envelope() {
    assert_direct_controller_cancellation(libc::SIGINT);
}

#[test]
#[cfg(target_os = "linux")]
fn direct_execute_sigterm_during_controller_wait_emits_terminal_envelope() {
    assert_direct_controller_cancellation(libc::SIGTERM);
}

#[test]
#[cfg(target_os = "linux")]
fn direct_execute_sigterm_during_stdin_wait_emits_terminal_envelope() {
    assert_direct_cancellation_during_stdin_wait("--execute-v2", libc::SIGTERM);
}

#[test]
#[cfg(target_os = "linux")]
fn direct_validation_sigterm_during_stdin_wait_emits_validation_envelope() {
    assert_direct_cancellation_during_stdin_wait("--validate-v2", libc::SIGTERM);
}

/// One byte past the house request bound also fails the direct request read
/// closed before decode: the `--validate-v2` failure envelope carries the
/// exact over-limit refusal text the bounded read single-sources. The child
/// drains exactly the cap-plus-one bytes the parent writes before refusing,
/// so the write completes with no EPIPE race.
#[test]
fn direct_request_over_limit_names_the_bound_in_the_failure_envelope() {
    let oversized = vec![b'x'; aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES + 1];
    let mut child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("--validate-v2")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("start --validate-v2");
    child
        .stdin
        .take()
        .expect("piped --validate-v2 stdin")
        .write_all(&oversized)
        .expect("write the over-limit request");
    let output = child
        .wait_with_output()
        .expect("collect --validate-v2 output");
    assert_eq!(output.status.code(), Some(2));
    let response = one_json_line(&output.stdout);
    assert_eq!(response["event"], "run_validation");
    assert_eq!(response["success"], false);
    assert_eq!(response["errors"][0]["code"], "invalid_request");
    assert_eq!(
        response["errors"][0]["message"],
        "invalid protocol-v2 request: run request exceeds the 64 MiB limit",
        "the envelope carries the single-sourced refusal text byte-exactly: {response}"
    );
}

#[test]
fn direct_validation_rejects_config_cross_field_errors() {
    let mut duplicate_phases = request();
    let mut duplicate = duplicate_phases["run"]["cfg"]["phases"][0].clone();
    duplicate["name"] = json!("PROFILING");
    duplicate_phases["run"]["cfg"]["phases"]
        .as_array_mut()
        .unwrap()
        .push(duplicate);
    assert_static_rejection(&duplicate_phases, "duplicate phase name");

    let mut no_stop = request();
    no_stop["run"]["cfg"]["phases"][0]
        .as_object_mut()
        .unwrap()
        .remove("requests");
    assert_static_rejection(&no_stop, "at least one of 'requests'");

    // oracle ordering (pinned ai-dynamo/aiperf @ 62510dc2b): a
    // both-faulty run — a duplicated phase name that is also a reserved name/kind
    // mismatch — surfaces the reserved-name error, not the duplicate-name
    // error, because the oracle's phase-construction validators bind while
    // the phases list decodes, ahead of the config-level duplicate check.
    let mut both_faulty = request();
    both_faulty["run"]["cfg"]["phases"][0]["name"] = json!("warmup");
    both_faulty["run"]["cfg"]["phases"][0]["kind"] = json!("profiling");
    let duplicate = both_faulty["run"]["cfg"]["phases"][0].clone();
    both_faulty["run"]["cfg"]["phases"]
        .as_array_mut()
        .unwrap()
        .push(duplicate);
    assert_static_rejection(
        &both_faulty,
        "Phase name 'warmup' is reserved for kind 'warmup'; got kind 'profiling'.",
    );

    // oracle ordering (pinned ai-dynamo/aiperf @ 62510dc2b): a
    // both-faulty run — a duplicated phase name on phases that also declare no
    // stop condition — surfaces the stop-condition error, not the duplicate-name
    // error, because the oracle's phase-construction validators bind while
    // the phases list decodes, ahead of the config-level duplicate check.
    let mut stop_and_duplicate = request();
    stop_and_duplicate["run"]["cfg"]["phases"][0]
        .as_object_mut()
        .unwrap()
        .remove("requests");
    let duplicate = stop_and_duplicate["run"]["cfg"]["phases"][0].clone();
    stop_and_duplicate["run"]["cfg"]["phases"]
        .as_array_mut()
        .unwrap()
        .push(duplicate);
    assert_static_rejection(&stop_and_duplicate, "at least one of 'requests'");

    // oracle ordering (pinned ai-dynamo/aiperf @ 62510dc2b): a
    // both-faulty run — a duplicated phase name on phases that also set
    // grace_period without duration — surfaces the grace-period error, not the
    // duplicate-name error, because the oracle's phase-construction
    // validators bind while the phases list decodes, ahead of the
    // config-level duplicate check.
    let mut grace_and_duplicate = request();
    grace_and_duplicate["run"]["cfg"]["phases"][0]["grace_period"] = json!(30.0);
    let duplicate = grace_and_duplicate["run"]["cfg"]["phases"][0].clone();
    grace_and_duplicate["run"]["cfg"]["phases"]
        .as_array_mut()
        .unwrap()
        .push(duplicate);
    assert_static_rejection(&grace_and_duplicate, "grace_period requires duration");

    // oracle ordering (pinned ai-dynamo/aiperf @ 62510dc2b): a
    // both-faulty run — a reserved name/kind mismatch on a phase that also
    // sets adaptive_scale without the required duration — surfaces the
    // adaptive-scale error, not the reserved-name error, because the oracle's
    // inherited mixin `mode="after"` validator runs ahead of
    // `_validate_phase_constraints` on the same phase instance.
    let mut adaptive_and_reserved = request();
    adaptive_and_reserved["run"]["cfg"]["phases"][0]["name"] = json!("warmup");
    adaptive_and_reserved["run"]["cfg"]["phases"][0]["kind"] = json!("profiling");
    adaptive_and_reserved["run"]["cfg"]["phases"][0]["adaptive_scale"] = json!({
        "control_variable": "concurrency",
        "minimum": 1, "maximum": 64,
        "assessment_period_seconds": 10.0,
        "sustain_duration_seconds": 5.0,
        "min_completed_requests": 100,
        "strategy_type": "sla",
        "step_policy": "linear",
        "base_step": 1,
        "max_step_multiplier": 4,
        "step_percent": 10.0,
        "sla_filters": []
    });
    assert_static_rejection(
        &adaptive_and_reserved,
        "adaptive_scale requires an explicit duration",
    );

    let mut first_seamless = request();
    first_seamless["run"]["cfg"]["phases"][0]["seamless"] = json!(true);
    assert_static_rejection(&first_seamless, "seamless");

    // oracle: exclude_from_results must agree with
    // the phase kind (profiling is always included), and grace_period requires
    // duration. The CLI's Config-v2 conversion rejects both at authoring; the
    // engine's static validation rejects them here for wire producers that
    // bypass the CLI. The request fixture omits `kind`, so the first case also
    // pins canonical-name role inference at this layer.
    let mut excluded_profiling = request();
    excluded_profiling["run"]["cfg"]["phases"][0]["exclude_from_results"] = json!(true);
    assert_static_rejection(
        &excluded_profiling,
        "exclude_from_results must be false for kind 'profiling'",
    );

    let mut orphaned_grace = request();
    orphaned_grace["run"]["cfg"]["phases"][0]["grace_period"] = json!(30.0);
    assert_static_rejection(&orphaned_grace, "grace_period requires duration");

    let mut nonstreaming_prefill = request();
    nonstreaming_prefill["run"]["cfg"]["endpoint"]["streaming"] = json!(false);
    nonstreaming_prefill["run"]["cfg"]["phases"][0]["prefill_concurrency"] = json!(1);
    assert_static_rejection(&nonstreaming_prefill, "prefill_concurrency");
}

#[test]
fn direct_validation_rejects_reserved_phase_name_kind_mismatch() {
    // oracle: the canonical names `warmup`
    // and `profiling` are reserved for phases of that kind. Each case is
    // self-consistent apart from the name/kind mismatch, so only the
    // reserved-name rule can fire.
    let mut warmup_named_profiling = request();
    warmup_named_profiling["run"]["cfg"]["phases"][0]["name"] = json!("warmup");
    warmup_named_profiling["run"]["cfg"]["phases"][0]["kind"] = json!("profiling");
    assert_static_rejection(
        &warmup_named_profiling,
        "Phase name 'warmup' is reserved for kind 'warmup'; got kind 'profiling'.",
    );

    let mut profiling_named_warmup = request();
    profiling_named_warmup["run"]["cfg"]["phases"][0]["kind"] = json!("warmup");
    profiling_named_warmup["run"]["cfg"]["phases"][0]["exclude_from_results"] = json!(true);
    assert_static_rejection(
        &profiling_named_warmup,
        "Phase name 'profiling' is reserved for kind 'profiling'; got kind 'warmup'.",
    );

    // The reserved set is exact and case-sensitive: a case-variant name with
    // an explicit kind is an ordinary named phase.
    let mut case_variant = request();
    case_variant["run"]["cfg"]["phases"][0]["name"] = json!("Warmup");
    case_variant["run"]["cfg"]["phases"][0]["kind"] = json!("profiling");
    let output = run(&case_variant, "--validate-v2");
    let response = one_json_line(&output.stdout);
    assert!(
        output.status.success(),
        "response={response}, stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(response["event"], "run_validation");
    assert_eq!(response["success"], true);
}

#[test]
fn direct_validation_accepts_the_speed_bench_public_wire_forms() {
    // Consumer half of the CLI producer-consumer pair: the exact coordinates
    // `--public-dataset speed_bench_coding` authors (pinned catalog revision)
    // must strict-decode and statically validate at the engine boundary
    // without touching the network.
    let mut speed_bench = request();
    speed_bench["run"]["cfg"]["datasets"] = json!([{
        "type": "public",
        "name": "speed_bench_coding",
        "format": "speed_bench",
        "sampling": "sequential",
        "source": {
            "type": "hugging_face",
            "dataset": "nvidia/SPEED-Bench",
            "subset": "qualitative",
            "split": "test",
            "revision": "fa4e669bee2a4393c56aa8ed05a7c667897f9590"
        },
        "options": {"category": "coding"}
    }]);
    let output = run(&speed_bench, "--validate-v2");
    let response = one_json_line(&output.stdout);
    assert!(
        output.status.success(),
        "response={response}, stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(response["event"], "run_validation");
    assert_eq!(response["success"], true);

    for (name, category) in [
        ("speed_bench_throughput_100k", None),
        ("speed_bench_throughput_100k_mixed", Some("mixed")),
    ] {
        let options = category.map_or_else(|| json!({}), |category| json!({"category": category}));
        let mut speed_bench = request();
        speed_bench["run"]["cfg"]["datasets"] = json!([{
            "type": "public",
            "name": name,
            "format": "speed_bench",
            "sampling": "sequential",
            "source": {
                "type": "hugging_face",
                "dataset": "nvidia/SPEED-Bench",
                "subset": "throughput_100k",
                "split": "test",
                "revision": "fa4e669bee2a4393c56aa8ed05a7c667897f9590"
            },
            "options": options
        }]);
        let output = run(&speed_bench, "--validate-v2");
        let response = one_json_line(&output.stdout);
        assert!(
            output.status.success(),
            "{name}: response={response}, stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(response["event"], "run_validation");
        assert_eq!(response["success"], true);
    }
}

#[test]
fn direct_validation_rejects_unknown_and_conflicting_scenarios() {
    let mut unknown = request();
    unknown["run"]["cfg"]["scenario"] = json!("not-a-scenario");
    assert_static_rejection(&unknown, "unknown scenario");

    let mut nonstreaming = request();
    nonstreaming["run"]["cfg"]["scenario"] = json!("inferencex-agentx-mvp");
    nonstreaming["run"]["cfg"]["endpoint"]["streaming"] = json!(false);
    assert_static_rejection(&nonstreaming, "endpoint.streaming");

    let mut conflicting = request();
    conflicting["run"]["cfg"]["scenario"] = json!("inferencex-agentx-mvp");
    conflicting["run"]["cfg"]["datasets"][0]["prompts"] = json!({
        "batch_size": 1,
        "isl": {"mean": 550.0, "stddev": 0.0},
        "random_corpus_style": "vllm",
        "cache_bust": {"target": "warmup_isolation_system"},
    });
    conflicting["run"]["cfg"]["datasets"][0]["system_prompt"] = json!("system");
    assert_static_rejection(&conflicting, "agentic_replay");
}

#[test]
fn direct_validation_rejects_invalid_weka_loader_options() {
    for (options, expected) in [
        (
            json!({"inter_turn_delay_cap_seconds": "1.5"}),
            "finite non-negative range",
        ),
        (
            json!({"inter_turn_delay_cap_seconds": -1}),
            "finite non-negative range",
        ),
        (json!({"unknown_cap": 1}), "unsupported WEKA loader option"),
    ] {
        let mut input = request();
        input["run"]["cfg"]["replay_engine"] = json!("trajectory");
        input["run"]["cfg"]["runtime"]["dispatch"] = json!("centralized");
        input["run"]["cfg"]["datasets"] = json!([{
            "type": "file", "format": "weka_trace", "path": "/tmp/not-loaded-invalid-weka.json",
            "sampling": "sequential",
            "options": options
        }]);
        let output = run(&input, "--execute-v2");
        assert!(
            !output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        let diagnostics = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(diagnostics.contains(expected), "{diagnostics}");
        assert!(
            !diagnostics.contains("No such file"),
            "options must fail before source access: {diagnostics}"
        );
    }
}

#[test]
fn direct_validation_rejects_mvp_inter_turn_delay_caps() {
    let mut base = request();
    base["run"]["cfg"]["scenario"] = json!("inferencex-agentx-mvp");
    base["run"]["cfg"]["datasets"] = json!([{
        "type": "public", "name": "weka_hf", "format": "weka_trace",
        "sampling": "sequential",
        "source": {"type": "hugging_face", "dataset": "semianalysisai/cc-traces-weka-062126", "split": "train"},
        "options": {},
        "cache_bust": {"target": "first_turn_prefix"}
    }]);
    base["run"]["cfg"]["system_idle_gap_cap_seconds"] = json!(10.0);
    base["run"]["cfg"]["phases"][0]["duration"] = json!(900.0);
    base["run"]["cfg"]["phases"][0]["timing_mode"] = json!("agentic_replay");

    for cap in [None, Some(json!(null))] {
        let mut uncapped = base.clone();
        if let Some(cap) = cap {
            uncapped["run"]["cfg"]["datasets"][0]["options"] =
                json!({"inter_turn_delay_cap_seconds": cap});
        }
        let output = run(&uncapped, "--validate-v2");
        let response = one_json_line(&output.stdout);
        assert!(output.status.success(), "response={response}");
        assert_eq!(response["success"], true);
    }

    for cap in [0.0, 1.5] {
        let mut capped = base.clone();
        capped["run"]["cfg"]["datasets"][0]["options"] =
            json!({"inter_turn_delay_cap_seconds": cap});
        assert_static_rejection(
            &capped,
            "forbids a per-turn delay cap (--inter-turn-delay-cap-seconds); remove the cap or set unsafe_override=true (--unsafe-override) for a non-comparable run with submission_valid=false",
        );
        let output = run(&capped, "--execute-v2");
        assert_eq!(output.status.code(), Some(1));
        for expected in [
            "forbids a per-turn delay cap",
            "unsafe_override=true",
            "--unsafe-override",
            "submission_valid=false",
        ] {
            assert!(String::from_utf8_lossy(&output.stdout).contains(expected));
        }

        capped["run"]["cfg"]["unsafe_override"] = json!(true);
        let output = run(&capped, "--validate-v2");
        let response = one_json_line(&output.stdout);
        assert!(output.status.success(), "response={response}");
        assert_eq!(response["success"], true);
    }
}

#[test]
fn profile_rejects_mvp_inter_turn_delay_cap_before_loading() {
    let scratch = tempfile::tempdir().unwrap();
    let artifacts = scratch.path().join("artifacts");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--model",
        "mock-model",
        "--endpoint-type",
        "chat",
        "--url",
        "http://127.0.0.1:9",
        "--tokenizer",
        "builtin",
        "--dry-run",
        "--public-dataset",
        "weka_hf",
        "--hf-weka-dataset",
        "semianalysisai/cc-traces-weka-062126",
        "--scenario",
        "inferencex-agentx-mvp",
        "--inter-turn-delay-cap-seconds",
        "1.5",
        "--concurrency",
        "1",
        "--artifact-dir",
        artifacts.to_str().unwrap(),
    ])
    .env("HF_HUB_OFFLINE", "1")
    .output()
    .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    for expected in [
        "forbids a per-turn delay cap",
        "unsafe_override=true",
        "--unsafe-override",
        "submission_valid=false",
    ] {
        assert!(diagnostics.contains(expected), "{diagnostics}");
    }
    assert!(!artifacts.join("profile_export_aiperf.json").exists());
}

#[test]
fn direct_validation_classifies_case_variant_profiling_names_consistently() {
    // oracle: profiling-role resolution is exact
    // and case-sensitive at every layer. This request is what the aligned CLI
    // timing-mode defaulters produce for a kindless case-variant phase —
    // nothing stamped on it. Core config validation rejects this kindless
    // measured phase before the scenario-lock validator: it would otherwise
    // execute as profiling outside the scenario's lock. Excluded from results
    // it runs as warmup and is admitted.
    let mut consistent = request();
    consistent["run"]["cfg"]["scenario"] = json!("inferencex-agentx-mvp");
    // The wire shape the CLI materializes for `--public-dataset weka_hf`:
    // name stays `weka_hf` (the scenario loader requirement keys on it) while
    // the format is the composed graph format `weka_trace`.
    consistent["run"]["cfg"]["datasets"] = json!([{
        "type": "public",
        "name": "weka_hf",
        "format": "weka_trace",
        "sampling": "sequential",
        "source": {
            "type": "hugging_face",
            "dataset": "semianalysisai/cc-traces-weka-062126",
            "subset": "default",
            "split": "train"
        },
        "options": {},
        "cache_bust": {"target": "first_turn_prefix"}
    }]);
    consistent["run"]["cfg"]["system_idle_gap_cap_seconds"] = json!(10.0);
    consistent["run"]["cfg"]["phases"] = json!([
        {
            "name": "main", "kind": "profiling", "type": "concurrency",
            "concurrency": 1, "requests": 1, "duration": 900,
            "timing_mode": "agentic_replay"
        },
        {"name": "Profiling", "type": "concurrency", "concurrency": 1, "requests": 1}
    ]);
    assert_static_rejection(
        &consistent,
        "Phase 'Profiling': kind is required for non-canonical phase names",
    );
    consistent["run"]["cfg"]["phases"][1]["exclude_from_results"] = json!(true);
    let output = run(&consistent, "--validate-v2");
    let response = one_json_line(&output.stdout);
    assert!(
        output.status.success(),
        "response={response}, stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(response["event"], "run_validation");
    assert_eq!(response["success"], true);
}

#[test]
fn direct_validation_rejects_recorded_agent_static_lock_conflicts() {
    let mut non_authoritative_tokens = graph_grpc_request();
    non_authoritative_tokens["run"]["cfg"]["scenario"] = json!("recorded-agent-default");
    non_authoritative_tokens["run"]["cfg"]["endpoint"]["use_server_token_count"] = json!(false);
    non_authoritative_tokens["run"]["cfg"]["phases"][0]["timing_mode"] = json!("agentic_replay");
    non_authoritative_tokens["run"]["cfg"]["datasets"][0]["format"] = json!("agent_recording");
    assert_static_rejection(&non_authoritative_tokens, "endpoint.use_server_token_count");

    let mut unsafe_virtual_clock = non_authoritative_tokens;
    unsafe_virtual_clock["run"]["cfg"]["unsafe_override"] = json!(true);
    unsafe_virtual_clock["run"]["cfg"]["endpoint"]["use_server_token_count"] = json!(true);
    unsafe_virtual_clock["run"]["cfg"]["transport"] = json!({"type": "dry_run"});
    assert_static_rejection(&unsafe_virtual_clock, "virtual clock");
}

#[test]
fn direct_protocol_rejects_unsupported_runtime_workers_max() {
    let mut request = request();
    request["run"]["cfg"]["runtime"]["workers_max"] = json!(4);
    assert_protocol_rejection(&request, "workers_max");
}

// The wire boundary is exactly `RunRequestV2 { protocol_version: 2, run }`;
// no other request shape is accepted. These tests pin that at the process
// boundary: the shipped binary refuses a wrong version, an unknown envelope
// member, a missing discriminator, and a bare run without the envelope
// instead of coercing any of them. Unknown members *inside*
// the run are already covered by
// `unknown_v2_fields_fail_as_protocol_errors_without_side_effects` and
// `authored_workload_field_is_rejected`.

#[test]
fn direct_protocol_refuses_every_non_v2_protocol_version() {
    // A contiguous range around the accepted value plus the extremes: the
    // predicate is `version != 2`, so sampling only 0/1/3/MAX left the
    // neighbourhood of the boundary and the low integers untested.
    let sampled = (0_u32..=16)
        .filter(|version| *version != 2)
        .chain([u32::MAX]);
    for version in sampled {
        let mut request = request();
        request["protocol_version"] = json!(version);
        assert_protocol_rejection(
            &request,
            &format!("runner protocol {version} is unsupported; expected 2"),
        );
    }
}

#[test]
fn direct_protocol_refuses_a_missing_protocol_version() {
    let mut request = request();
    request
        .as_object_mut()
        .expect("fixture request object")
        .remove("protocol_version");
    assert_protocol_rejection(&request, "missing_field at `protocol_version`");
}

#[test]
fn direct_protocol_refuses_an_unknown_envelope_field() {
    let mut request = request();
    request["unexpected_inputs"] = json!({"sk-CANARY-498": "sk-CANARY-498"});
    assert_protocol_rejection(&request, "unknown_field at `*`");
}

#[test]
fn direct_protocol_refuses_an_unversioned_bare_run() {
    // The canonical run is otherwise valid, so the only defect is the absent
    // protocol-v2 envelope: the closed request admits exactly two members.
    let canonical = common::direct_request(request());
    let bare_run = canonical["run"].clone();
    assert_document_protocol_rejection(&bare_run, "unknown_field at `*`");
}

#[test]
fn direct_modes_reject_invalid_http_environment_before_selection() {
    for flag in ["--validate-v2", "--execute-v2"] {
        for (mut candidate, name, value) in [
            (request(), "AIPERF_HTTP_METRICS_SCRAPE_READ_TIMEOUT", "0.5"),
            (graph_grpc_request(), "AIPERF_HTTP_SO_RCVBUF", "1023"),
        ] {
            let root = tempfile::tempdir().unwrap();
            let artifact_dir = root.path().join("artifacts");
            candidate["run"]["artifact_dir"] = json!(artifact_dir.to_string_lossy());
            if name == "AIPERF_HTTP_SO_RCVBUF" {
                candidate["run"]["cfg"]["endpoint"]["urls"] = json!(["grpc://127.0.0.1:50051"]);
            }

            let output = run_with_env(&candidate, flag, &[(name, value)]);
            assert_eq!(output.status.code(), Some(1), "flag={flag} name={name}");
            let response = one_json_line(&output.stdout);
            if flag == "--validate-v2" {
                assert_eq!(response["event"], "run_validation");
                assert_eq!(response["errors"][0]["code"], "invalid_run");
            } else {
                assert_eq!(response["event"], "run_terminal");
                assert_eq!(response["stage"], "validation");
                assert_eq!(response["success"], false);
            }
            let diagnostics = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(diagnostics.contains(name), "flag={flag}: {diagnostics}");
            assert!(
                !artifact_dir.exists(),
                "invalid direct environment created artifacts"
            );
        }
    }

    // Normalization supplies complete disabled telemetry policies. A valid
    // HTTP request passes the new admission check, and a valid non-HTTP request
    // reaches its own static-selection diagnostic rather than an HTTP policy.
    let valid_http = run(&request(), "--validate-v2");
    assert!(valid_http.status.success(), "{valid_http:?}");
    assert_eq!(one_json_line(&valid_http.stdout)["success"], true);

    let mut valid_grpc = graph_grpc_request();
    valid_grpc["run"]["cfg"]["endpoint"]["urls"] = json!(["grpc://127.0.0.1:50051"]);
    let valid_grpc = run(&valid_grpc, "--validate-v2");
    let response = one_json_line(&valid_grpc.stdout);
    assert_eq!(valid_grpc.status.code(), Some(1));
    assert_eq!(response["event"], "run_validation");
    assert_eq!(response["errors"][0]["code"], "invalid_run");
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&valid_grpc.stdout),
        String::from_utf8_lossy(&valid_grpc.stderr)
    );
    assert!(
        !diagnostics.contains("invalid HTTP environment"),
        "{diagnostics}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn execute_invalid_http_environment_does_not_persist_inherited_ledger_bytes() {
    use sha2::Digest;
    use std::io::Seek;
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;

    let root = tempfile::tempdir().unwrap();
    let ledger_path = root.path().join("ledger.jsonl");
    let ledger = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&ledger_path)
        .unwrap();
    let mut handoff = tempfile::tempfile().unwrap();
    let binary = crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"));
    let executable_sha256 = sha2::Sha256::digest(std::fs::read(binary).unwrap())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let parent = aiperf_core::host_probe::process_memory::KernelProcessIdentity::current().unwrap();

    // Match the production descriptor contract without asking the profile
    // parent to mask the direct-engine admission path under test.
    let duplicate_above_64 = |descriptor| {
        // SAFETY: fcntl duplicates this owned descriptor with close-on-exec set.
        let duplicated = unsafe { libc::fcntl(descriptor, libc::F_DUPFD_CLOEXEC, 64) };
        assert!(duplicated >= 64, "duplicate descriptor above 64");
        duplicated
    };
    let ledger_fd = duplicate_above_64(ledger.as_raw_fd());
    let encoded = serde_json::to_vec(&json!({
        "schema_version": "aiperf.private-disposition-handoff.v1",
        "benchmark_id": "v2-process",
        "arm": "native",
        "launch_receipt_id": "direct-http-env-negative",
        "executable_sha256": executable_sha256,
        "parent": parent,
        "ledger_fd": ledger_fd,
    }))
    .unwrap();
    handoff.write_all(&encoded).unwrap();
    handoff.seek(std::io::SeekFrom::Start(0)).unwrap();
    let handoff_fd = duplicate_above_64(handoff.as_raw_fd());

    let mut command = Command::new(binary);
    command
        .arg("--execute-v2")
        .env(
            "AIPERF_PRIVATE_DISPOSITION_HANDOFF_FD",
            handoff_fd.to_string(),
        )
        .env("AIPERF_HTTP_SO_RCVBUF", "1023")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // SAFETY: only async-signal-safe fcntl calls; the parent retains the
    // original files and duplicates through spawn, and only this child inherits.
    unsafe {
        command.pre_exec(move || {
            for descriptor in [handoff_fd, ledger_fd] {
                if libc::fcntl(descriptor, libc::F_SETFD, 0) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    let mut child = command.spawn().unwrap();
    drop(handoff);
    drop(ledger);
    // SAFETY: spawn duplicated these descriptors into the child; the parent's
    // copies are not needed after the spawn.
    unsafe {
        libc::close(handoff_fd);
        libc::close(ledger_fd);
    }

    let document = common::direct_request(graph_grpc_request());
    let mut stdin = child.stdin.take().unwrap();
    stdin
        .write_all(serde_json::to_string(&document).unwrap().as_bytes())
        .unwrap();
    stdin.write_all(b"\n").unwrap();
    stdin.flush().unwrap();
    let output = child.wait_with_output().unwrap();
    drop(stdin);

    assert_eq!(output.status.code(), Some(1));
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        diagnostics.contains("AIPERF_HTTP_SO_RCVBUF"),
        "{diagnostics}"
    );
    // This process-level witness is intentionally limited to persisted bytes.
    // CaptureLedger buffers its header, so an empty file alone could not prove
    // that adoption never started; execute_mode's pre-adoption validation order
    // is the no-writer-start control. No externally visible ledger bytes leak.
    assert!(
        std::fs::read(&ledger_path).unwrap().is_empty(),
        "invalid HTTP environment persisted inherited ledger bytes"
    );
}

#[test]
fn capabilities_emit_plugins_shaped_catalog() {
    let capabilities = runner_capabilities();

    assert_eq!(capabilities["schema_version"], "1.0");
    assert!(
        capabilities["transport"].get("http").is_some(),
        "{capabilities}"
    );
    assert!(capabilities["endpoint"].get("chat").is_some());
    assert!(capabilities.get("supported_pairs").is_none());
    assert!(capabilities.get("distribution_id").is_none());
}

// Static gRPC validation enforces the documented scheme policy ("grpc:// and
// grpcs:// — one scheme across all targets, mixing is refused") before dataset acquisition and
// execution preparation.
// This fixture's `chat` endpoint over gRPC therefore fails statically on its
// `http://` URL, before the capability check below is reached. That the standard
// `chat` endpoint owns no gRPC operation is itself refused by the same static
// validation (`grpc_execution.rs::validate_grpc_run`) for every engine, and
// re-checked on the graph path by
// `prepared_graph_grpc_runtime_rejects_endpoints_without_a_grpc_operation` in
// `aiperf_engine::graph::execution`.
#[test]
fn grpc_transport_rejects_non_grpc_url_schemes_statically() {
    let output = run(&graph_grpc_request(), "--validate-v2");
    let response = one_json_line(&output.stdout);

    assert_eq!(output.status.code(), Some(1));
    assert_eq!(response["event"], "run_validation");
    assert_eq!(response["protocol_version"], 2);
    assert_eq!(response["benchmark_id"], "v2-process");
    assert_eq!(response["success"], false);
    assert_eq!(response["completeness"], "static");
    assert_eq!(response["errors"][0]["code"], "invalid_run");
    assert!(
        response["errors"][0]["message"]
            .as_str()
            .unwrap()
            .contains("requires grpc:// or grpcs:// URLs")
    );
}

/// An explicitly selected `http` transport never dials a non-http(s) URL.
///
/// The oracle resolves an omitted transport from the endpoint URL's scheme
/// against the registered transports' `url_schemes` metadata
/// (`inference_client.py:29-54` at the pinned revision).
/// Native does the same (`AIPerfRegistry::transport_for_url`), so a bare
/// `grpc://` URL now selects the gRPC transport. This test pins the case the
/// scheme selection must not rescue: a run that *authored* the `http`
/// transport against a `grpc://`/`grpcs://`/`ws://`/`wss://` URL is refused
/// statically instead of dialing a rewritten base URL
/// (`aiperf_engine::request::http_execution::validate_online_run`).
#[test]
fn http_transport_refuses_non_http_url_schemes_statically() {
    for (url, expected) in [
        (
            "grpc://127.0.0.1:50051",
            "requires http:// or https:// URLs",
        ),
        (
            "grpcs://127.0.0.1:50051",
            "requires http:// or https:// URLs",
        ),
        ("ws://127.0.0.1:8080", "requires http:// or https:// URLs"),
        ("wss://127.0.0.1:8443", "requires http:// or https:// URLs"),
    ] {
        let mut request = request();
        request["run"]["cfg"]["endpoint"]["urls"] = json!([url]);
        assert_static_rejection(&request, expected);
    }
}

#[test]
fn authored_workload_field_is_rejected() {
    let mut authored = request();
    authored["run"]["cfg"]["workload"] = json!({"type": "scheduled", "sk-CANARY-498": 42});
    let output = run(&authored, "--validate-v2");
    assert_no_diagnostic_canary(&output);
    let response = one_json_line(&output.stdout);

    assert_eq!(output.status.code(), Some(2));
    assert_eq!(response["event"], "run_validation");
    assert_eq!(response["errors"][0]["code"], "invalid_request");
    assert!(
        response["errors"][0]["message"]
            .as_str()
            .is_some_and(|message| message.contains("unknown_field at `run.cfg.*`"))
    );
}

#[test]
fn unknown_v2_fields_fail_as_protocol_errors_without_side_effects() {
    let mut authored = request();
    authored["run"]["sk-CANARY-498"] = json!("sk-CANARY-498");
    let output = run(&authored, "--validate-v2");
    assert_no_diagnostic_canary(&output);
    let response = one_json_line(&output.stdout);

    assert_eq!(output.status.code(), Some(2));
    assert_eq!(response["event"], "run_validation");
    assert_eq!(response["errors"][0]["code"], "invalid_request");
    assert!(
        response["errors"][0]["message"]
            .as_str()
            .unwrap()
            .contains("unknown_field at `run.*`")
    );
}

// This process witness needs Unix JSONL framing with an open control channel.
#[cfg(unix)]
#[test]
fn execute_rejects_invalid_body_budget_before_preparation() {
    let artifacts = tempfile::tempdir().unwrap();
    let destination = artifacts.path().join("must-not-exist");
    let missing_source = artifacts.path().join("missing-mooncake.jsonl");
    let missing_tokenizer = artifacts.path().join("missing-Kimi-K3-tokenizer");
    let mut input = request();
    input["run"]["artifact_dir"] = json!(destination);
    input["run"]["cfg"]["datasets"] = json!([{
        "type": "file", "format": "mooncake_trace", "sampling": "sequential",
        "options": {}, "path": missing_source,
    }]);
    input["run"]["cfg"]["tokenizer"] = json!({
        "name": missing_tokenizer, "revision": "main", "trust_remote_code": false,
        "apply_chat_template": false,
    });
    let validation = run_with_env(&input, "--validate-v2", &[("AIPERF_BODY_MAX_SLICES", "0")]);
    assert_eq!(validation.status.code(), Some(0), "{validation:?}");
    assert_eq!(one_json_line(&validation.stdout)["success"], true);
    let request = common::direct_request(input);
    let mut child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("--execute-v2")
    .env("AIPERF_BODY_MAX_SLICES", "0")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .unwrap();
    // Unix treats EOF as cancellation after reading the JSONL request.
    let mut stdin = child.stdin.take().unwrap();
    writeln!(stdin, "{}", serde_json::to_string(&request).unwrap()).unwrap();
    let output = child.wait_with_output().unwrap();
    drop(stdin);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let events: Vec<Value> = output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice(line).unwrap())
        .collect();
    let terminal = events.last().expect("failed terminal envelope");
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["success"], false);
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        diagnostics.contains("AIPERF_BODY_MAX_SLICES"),
        "{diagnostics}"
    );
    assert_eq!(terminal["stage"], "preparation");
    assert!(!diagnostics.contains("invalid dataset:"), "{diagnostics}");
    assert!(
        !diagnostics.contains("missing-mooncake.jsonl"),
        "{diagnostics}"
    );
    assert!(
        !diagnostics.contains("missing-Kimi-K3-tokenizer"),
        "{diagnostics}"
    );
    assert!(!diagnostics.contains("CONFIGURED"), "{diagnostics}");
    assert!(
        !destination.exists(),
        "invalid startup setting created artifacts"
    );
}

#[test]
fn execute_uses_typed_terminal_and_validation_exit_one() {
    let output = run(&graph_grpc_request(), "--execute-v2");
    let response = one_json_line(&output.stdout);

    assert_eq!(output.status.code(), Some(1));
    assert_eq!(response["event"], "run_terminal");
    assert_eq!(response["protocol_version"], 2);
    assert_eq!(response["stage"], "validation");
    assert_eq!(response["success"], false);
}

/// This process's `RunTerminalV2` carries a per-process `Sequencer` value,
/// and `dispatch` shares exactly one `Sequencer` instance across
/// every `write_v2_*` call reachable in a process. The
/// one-terminal-envelope protocol means only one such call ever completes
/// per process, so its first (and only) draw from the shared sequencer is
/// `0`; a duplex test that constructs a prior
/// `run_started` event ahead of this same terminal in one process is the
/// guard for the sequencer actually incrementing instead of
/// resetting per call.
#[test]
fn protocol_failure_terminal_carries_sequence_zero() {
    let output = run(&graph_grpc_request(), "--execute-v2");
    let response = one_json_line(&output.stdout);

    assert_eq!(output.status.code(), Some(1));
    assert_eq!(response["event"], "run_terminal");
    assert_eq!(response["sequence"], 0);
    assert_eq!(response["outcome"], "failed");
}

/// The binary is self-contained: it must not carry a DT_NEEDED entry for the
/// allocator provider, which is only staged in the Cargo target directory and
/// would break a relocated install.
#[test]
#[cfg(target_os = "linux")]
fn binary_does_not_depend_on_the_allocator_provider() {
    let output = std::process::Command::new("ldd")
        .arg(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .output()
        .expect("ldd runs on linux");
    let listed = String::from_utf8_lossy(&output.stdout);
    assert!(
        !listed.contains("aiperf_alloc_v1"),
        "aiperf must not link libaiperf_alloc_v1.so; got:\n{listed}"
    );
}

/// The eval execution request and the benchmark execution request share one
/// house bound, and the wire owner cannot import the CLI's constant downward.
///
/// The private execution boundary requires this direct equality assertion here, in the one
/// suite that can import both owners, so the two constants cannot drift apart
/// behind a comment or a duplicated literal.
#[test]
fn the_eval_execution_request_shares_the_house_request_bound() {
    assert_eq!(
        aiperf_eval::model::wire::eval_run::request::MAX_EVAL_RUN_REQUEST_BYTES,
        aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES,
        "the eval execution request must obey the same 64 MiB house bound as the \
         benchmark execution request"
    );
}
