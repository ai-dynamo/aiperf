// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process coverage for executable protocol-v2 online configurations.

use std::io::Write;
use std::process::{Command, Output, Stdio};

use axum::{
    Json, Router,
    http::header,
    response::IntoResponse,
    routing::{get, post},
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use url::Url;

use crate::common;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mixed_profile_responses_counts_follow_resolved_endpoint() {
    for streaming in [false, true] {
        for default_server_counts in [false, true] {
            for (has_usage, client_echo) in [false, true].into_iter().flat_map(|has_usage| {
                [false, true].map(move |client_echo| (has_usage, client_echo))
            }) {
                let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
                let mut response = json!({
                    "id": "resp-1", "object": "response", "status": "completed",
                    "output_text": "answer"
                });
                if has_usage {
                    response["usage"] = json!({
                        "input_tokens": 6, "output_tokens": 4,
                        "output_tokens_details": {"reasoning_tokens": 1}
                    });
                }
                if client_echo {
                    response["store"] = json!(true);
                }
                let handler_capture = captured.clone();
                let app = Router::new().route("/v1/responses", post(move |Json(body): Json<Value>| {
                    let capture = handler_capture.clone();
                    let response = response.clone();
                    async move {
                        capture.lock().unwrap().push(body);
                        if streaming {
                            let wire = format!("data: {}\n\ndata: {}\n\n",
                                json!({"type": "response.output_text.delta", "delta": "answer"}),
                                json!({"type": "response.completed", "response": response}));
                            ([(header::CONTENT_TYPE, "text/event-stream")], wire).into_response()
                        } else {
                            Json(response).into_response()
                        }
                    }
                }));
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let address = listener.local_addr().unwrap();
                let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
                let profile = |server_counts: bool| {
                    let mut endpoint = json!({
                        "type": "responses", "urls": [format!("http://{address}")],
                        "streaming": streaming, "use_server_token_count": server_counts,
                        "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                        "wait_for_model_mode": "inference"
                    });
                    if server_counts {
                        endpoint["extra"] = json!({"store": true});
                    }
                    endpoint
                };
                let session = |id: &str, uses_default: bool| {
                    let turns: Vec<_> = ["first question", "second question"]
                        .into_iter()
                        .map(|text| {
                            let mut turn = json!({
                                "messages": [{"role": "user", "content": text}],
                                "streaming": streaming, "max_tokens": 4
                            });
                            if !uses_default {
                                turn["endpoint"] = json!("other");
                            }
                            turn
                        })
                        .collect();
                    json!({"session_id": id, "turns": turns})
                };
                let artifacts = tempfile::tempdir().unwrap();
                let artifact_dir = artifacts.path().join("mixed-profile");
                let request = json!({
                    "protocol_version": 2, "operation": "execute",
                    "run": {
                        "benchmark_id": "mixed-profile-counts", "artifact_dir": artifact_dir,
                        "random_seed": 7,
                        "cfg": {
                            "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                            "endpoint": profile(default_server_counts),
                            "endpoint_profiles": {"other": profile(!default_server_counts)},
                            "datasets": [{"options": {}, "type": "file", "format": "dag_jsonl", "sampling": "sequential",
                                "records": [session("server", default_server_counts), session("client", !default_server_counts)]}],
                            "tokenizer": {"name": "cl100k_base", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
                            "phases": [{"type": "concurrency", "name": "profiling", "exclude_from_results": false, "sessions": 2, "concurrency": 1}],
                            "transport": {"type": "http"}, "runtime": {"workers": 1},
                            "artifacts": {"trace": false, "inputs_path": "inputs.json", "records_path": "records.jsonl", "raw_path": "raw.jsonl"}
                        }
                    }
                });
                let output = tokio::task::spawn_blocking(move || run_child(request, &[]))
                    .await
                    .unwrap();
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(
                    output.status.success(),
                    "streaming={streaming} default_server_counts={default_server_counts} has_usage={has_usage}: stdout={} stderr={stderr}",
                    String::from_utf8_lossy(&output.stdout)
                );
                // Only the client-count endpoint lacks storage opt-in; echoed
                // store engages chaining there and warns once across its turns.
                let warning = "Responses chaining engaged without endpoint storage opt-in";
                let mut warning_count = stderr.matches(warning).count();
                for path in glob::glob(&format!("{}/**/*.log", artifact_dir.display()))
                    .unwrap()
                    .filter_map(Result::ok)
                {
                    warning_count += std::fs::read_to_string(path)
                        .unwrap()
                        .matches(warning)
                        .count();
                }
                assert_eq!(
                    warning_count,
                    usize::from(client_echo),
                    "client_echo={client_echo}, default_server_counts={default_server_counts}: {stderr}"
                );
                let wires = captured.lock().unwrap().clone();
                assert_eq!(wires.len(), 4);
                assert_eq!(wires[1]["previous_response_id"], "resp-1");
                assert_eq!(wires[1]["input"].as_array().unwrap().len(), 1);
                if client_echo {
                    assert_eq!(wires[3]["previous_response_id"], "resp-1");
                    assert_eq!(wires[3]["input"].as_array().unwrap().len(), 1);
                } else {
                    assert!(wires[3].get("previous_response_id").is_none());
                }
                let records: Vec<Value> =
                    std::fs::read_to_string(artifact_dir.join("records.jsonl"))
                        .unwrap()
                        .lines()
                        .map(|line| serde_json::from_str(line).unwrap())
                        .collect();
                assert_eq!(records.len(), 4);
                for (index, record) in records.iter().enumerate() {
                    let metrics = &record["metrics"];
                    let server_counts = index < 2 || (client_echo && index == 3);
                    assert!(record["error"].is_null(), "{record}");
                    if server_counts && !has_usage {
                        for name in [
                            "input_sequence_length",
                            "output_sequence_length",
                            "output_token_count",
                            "reasoning_token_count",
                        ] {
                            assert!(
                                metrics.get(name).is_none(),
                                "strict absent server usage: {record}"
                            );
                        }
                    } else {
                        assert_eq!(
                            metrics["input_sequence_length"]["value"],
                            if server_counts {
                                6.0
                            } else if index == 2 {
                                2.0
                            } else {
                                5.0
                            },
                            "{record}"
                        );
                        assert_eq!(
                            metrics["output_sequence_length"]["value"],
                            if server_counts { 4.0 } else { 1.0 },
                            "{record}"
                        );
                        assert_eq!(
                            metrics["output_token_count"]["value"],
                            if server_counts { 3.0 } else { 1.0 },
                            "{record}"
                        );
                    }
                    if server_counts && has_usage {
                        assert_eq!(metrics["reasoning_token_count"]["value"], 1.0, "{record}");
                    }
                    assert_eq!(
                        metrics.get("usage_prompt_tokens_diff_pct").is_some(),
                        !server_counts && has_usage,
                        "{record}"
                    );
                    if server_counts {
                        for name in [
                            "usage_completion_tokens_diff_pct",
                            "usage_reasoning_tokens_diff_pct",
                            "usage_discrepancy_count",
                        ] {
                            assert!(metrics.get(name).is_none(), "{record}");
                        }
                    }
                }
                let raw = std::fs::read_to_string(artifact_dir.join("raw.jsonl")).unwrap();
                let raw_records: Vec<Value> = raw
                    .lines()
                    .map(|line| serde_json::from_str(line).unwrap())
                    .collect();
                assert_eq!(raw_records.len(), 4);
                for (index, raw_record) in raw_records.iter().enumerate() {
                    assert_eq!(raw_record["payload"], wires[index], "{raw_record}");
                    let responses = raw_record["responses"].as_array().unwrap();
                    let response: Value = if streaming {
                        assert_eq!(responses.len(), 2, "{raw_record}");
                        let delta: Value = serde_json::from_str(
                            responses[0]["packets"][0]["value"].as_str().unwrap(),
                        )
                        .unwrap();
                        assert_eq!(delta["delta"], "answer");
                        let completed: Value = serde_json::from_str(
                            responses[1]["packets"][0]["value"].as_str().unwrap(),
                        )
                        .unwrap();
                        completed["response"].clone()
                    } else {
                        assert_eq!(responses.len(), 1, "{raw_record}");
                        serde_json::from_str(responses[0]["text"].as_str().unwrap()).unwrap()
                    };
                    assert_eq!(response["output_text"], "answer");
                    assert_eq!(response.get("usage").is_some(), has_usage);
                    if has_usage {
                        assert_eq!(
                            response["usage"],
                            json!({
                                "input_tokens": 6, "output_tokens": 4,
                                "output_tokens_details": {"reasoning_tokens": 1}
                            })
                        );
                    }
                }
                server.abort();
            }
        }
    }
}

/// Repeated continuation opportunities warn once per independently prepared
/// endpoint, not once globally and not once per turn.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn responses_chaining_warning_is_scoped_per_endpoint() {
    fn app(captured: std::sync::Arc<std::sync::Mutex<Vec<Value>>>) -> Router {
        Router::new().route(
            "/v1/responses",
            post(move |Json(body): Json<Value>| {
                let captured = captured.clone();
                async move {
                    captured.lock().unwrap().push(body);
                    Json(json!({
                        "id": "resp-1", "object": "response", "status": "completed",
                        "output_text": "answer", "store": true
                    }))
                    .into_response()
                }
            }),
        )
    }
    let captures = [
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
    ];
    let mut servers = Vec::new();
    let mut addresses = Vec::new();
    for captured in captures.clone() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        addresses.push(listener.local_addr().unwrap());
        servers.push(tokio::spawn(async move {
            axum::serve(listener, app(captured.clone())).await.unwrap()
        }));
    }
    let artifacts = tempfile::tempdir().unwrap();
    let artifact_dir = artifacts.path().join("warning-suppression");
    let endpoint = |index: usize| {
        json!({
            "type": "responses", "urls": [format!("http://{}", addresses[index])],
            "streaming": false, "use_server_token_count": false,
            "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
            "wait_for_model_mode": "inference"
        })
    };
    let session = |id: &str, turns: usize, other: bool| {
        let turns: Vec<_> = (0..turns)
            .map(|turn| {
                let mut value = json!({
                    "messages": [{"role": "user", "content": format!("{id}-{turn}")}],
                    "streaming": false, "max_tokens": 4
                });
                if other {
                    value["endpoint"] = json!("other");
                }
                value
            })
            .collect();
        json!({"session_id": id, "turns": turns})
    };
    let request = json!({
        "protocol_version": 2, "operation": "execute",
        "run": {
            "benchmark_id": "warning-suppression", "artifact_dir": artifact_dir,
            "random_seed": 7,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                "endpoint": endpoint(0),
                "endpoint_profiles": {"other": endpoint(1)},
                "datasets": [{"options": {}, "type": "file", "format": "dag_jsonl", "sampling": "sequential",
                    "records": [session("first", 3, false), session("second", 2, true)]}],
                "tokenizer": {"name": "cl100k_base", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
                "phases": [{"type": "concurrency", "name": "profiling", "exclude_from_results": false, "sessions": 2, "concurrency": 1}],
                "transport": {"type": "http"}, "runtime": {"workers": 1},
                "artifacts": {"trace": false, "inputs_path": "inputs.json", "records_path": "records.jsonl", "raw_path": "raw.jsonl"}
            }
        }
    });
    let output = tokio::task::spawn_blocking(move || run_child(request, &[]))
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let warning = "Responses chaining engaged without endpoint storage opt-in";
    let mut warning_count = String::from_utf8_lossy(&output.stderr)
        .matches(warning)
        .count();
    for path in glob::glob(&format!("{}/**/*.log", artifact_dir.display()))
        .unwrap()
        .filter_map(Result::ok)
    {
        warning_count += std::fs::read_to_string(path)
            .unwrap()
            .matches(warning)
            .count();
    }
    assert_eq!(warning_count, 2, "one warning per endpoint: {output:?}");
    for (index, captured) in captures.iter().enumerate() {
        let wires = captured.lock().unwrap().clone();
        assert_eq!(
            wires.len(),
            3 - index,
            "endpoint {index} continuation count"
        );
        for (turn, wire) in wires.iter().enumerate().skip(1) {
            assert_eq!(
                wire["previous_response_id"], "resp-1",
                "endpoint {index} turn {turn}"
            );
        }
    }
    for server in servers {
        server.abort();
    }
}

#[derive(Clone, Debug)]
struct PartialGraphUpload {
    method: axum::http::Method,
    uri: axum::http::Uri,
    headers: axum::http::HeaderMap,
    body: axum::body::Bytes,
}

struct PartialGraphWitness {
    root: std::path::PathBuf,
    artifacts: std::path::PathBuf,
    output: Output,
    timed_out: bool,
    input_error: Option<String>,
    uploads: Vec<PartialGraphUpload>,
    wav: Vec<u8>,
}

// Keep stdin alive through exit: EOF would turn this ordinary refusal into
// cancellation. Drain both pipes concurrently so diagnostic volume cannot stall
// the child, and kill/reap this owned process if the fixture deadline expires.
async fn run_partial_graph_child(request: &Value) -> (Output, bool, Option<String>) {
    let mut child = tokio::process::Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("--execute-v2")
    .env("AIPERF_DISABLE_FLATGRAPH", "1")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .kill_on_drop(true)
    .spawn()
    .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();
    let stdout_reader = tokio::spawn(async move {
        let mut bytes = Vec::new();
        stdout.read_to_end(&mut bytes).await.unwrap();
        bytes
    });
    let stderr_reader = tokio::spawn(async move {
        let mut bytes = Vec::new();
        stderr.read_to_end(&mut bytes).await.unwrap();
        bytes
    });
    let mut frame = serde_json::to_vec(request).unwrap();
    frame.push(b'\n');
    let deadline = std::time::Duration::from_secs(60);
    let result = tokio::time::timeout(deadline, async {
        let input_error = stdin
            .write_all(&frame)
            .await
            .err()
            .map(|error| error.to_string());
        (child.wait().await.unwrap(), input_error)
    })
    .await;
    let timed_out = result.is_err();
    let (status, input_error) = match result {
        Ok(result) => result,
        Err(_) => {
            child.kill().await.unwrap();
            (child.wait().await.unwrap(), None)
        }
    };
    drop(stdin);
    let stdout = stdout_reader.await.unwrap();
    let stderr = stderr_reader.await.unwrap();
    (
        Output {
            status,
            stdout,
            stderr,
        },
        timed_out,
        input_error,
    )
}

async fn partial_current_audio_witness(multiphase: bool) -> PartialGraphWitness {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;

    let root = tempfile::tempdir().unwrap().keep();
    let artifacts = root.join("artifacts");
    let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let handler_capture = captured.clone();
    let app = Router::new().fallback(
        move |method: axum::http::Method,
              uri: axum::http::Uri,
              headers: axum::http::HeaderMap,
              body: axum::body::Bytes| {
            let captured = handler_capture.clone();
            async move {
                let transcription =
                    method == axum::http::Method::POST && uri.path() == "/v1/audio/transcriptions";
                captured.lock().unwrap().push(PartialGraphUpload {
                    method,
                    uri,
                    headers,
                    body,
                });
                if transcription {
                    Json(json!({"text": "completed A"})).into_response()
                } else {
                    axum::http::StatusCode::NOT_FOUND.into_response()
                }
            }
        },
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    // Held PCM WAV, not a generator, resolver or acquisition path.
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&196_u32.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&8_000_u32.to_le_bytes());
    wav.extend_from_slice(&16_000_u32.to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&160_u32.to_le_bytes());
    wav.resize(204, 0);
    wav[44..46].copy_from_slice(&97_i16.to_le_bytes());
    let mut turns = Vec::new();
    if multiphase {
        turns.push(json!({
            "model": "current-node-a", "streaming": false, "max_tokens": 4,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "current prompt a"},
                {"type": "input_audio", "input_audio": {"format": "wav", "data": STANDARD.encode(&wav)}}
            ]}]
        }));
    }
    turns.push(json!({
        "model": "current-node-refusal", "streaming": false, "max_tokens": 4,
        "messages": [{"role": "user", "content": "current text only; no earlier-turn fallback"}]
    }));
    let phases: Vec<Value> = if multiphase {
        vec![("prior", 1), ("failed", 2), ("unstarted", 1)]
    } else {
        vec![("profiling", 1)]
    }
    .into_iter()
    .map(|(name, requests)| {
        json!({
            "type": "concurrency", "name": name, "kind": "profiling", "exclude_from_results": false,
            "seamless": false, "sessions": 1, "requests": requests, "concurrency": 1
        })
    })
    .collect();
    let mut request = common::direct_request(json!({
        "protocol_version": 2,
        "run": {
            "benchmark_id": "partial-current-audio", "artifact_dir": artifacts, "random_seed": 7,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                "endpoint": {"type": "audio_transcription", "urls": [format!("http://{address}")],
                    "streaming": false, "wait_for_model_timeout": 0.0},
                "datasets": [{"options": {}, "type": "file", "format": "dag_jsonl", "sampling": "sequential",
                    "records": [{"session_id": "root", "turns": turns}]}],
                "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
                "phases": phases, "transport": {"type": "http"}, "runtime": {"workers": 1},
                "artifacts": {"trace": false, "inputs_path": "inputs.json", "records_path": "records.jsonl", "raw_path": "raw.jsonl"}
            }
        }
    }));
    request["run"]["cfg"]["export"]["genai_perf"] =
        json!({"enabled": true, "json": true, "csv": false});
    std::fs::write(
        root.join("request.json"),
        serde_json::to_vec_pretty(&request).unwrap(),
    )
    .unwrap();
    std::fs::write(root.join("held.wav"), &wav).unwrap();
    let (output, timed_out, input_error) = run_partial_graph_child(&request).await;
    server.abort();
    let _ = server.await;
    let uploads = captured.lock().unwrap().clone();
    std::fs::write(root.join("stdout.jsonl"), &output.stdout).unwrap();
    std::fs::write(root.join("stderr.log"), &output.stderr).unwrap();
    let captures: Vec<Value> = uploads.iter().enumerate().map(|(index, upload)| {
        let body_path = format!("http-{index}.body");
        std::fs::write(root.join(&body_path), &upload.body).unwrap();
        json!({"method": upload.method.as_str(), "uri": upload.uri.to_string(),
            "headers": upload.headers.iter().map(|(name, value)| (name.as_str(), value.to_str().unwrap())).collect::<std::collections::BTreeMap<_, _>>(),
            "body_path": body_path})
    }).collect();
    std::fs::write(
        root.join("captures.json"),
        serde_json::to_vec_pretty(&json!({
            "timed_out": timed_out, "input_error": input_error, "exit_code": output.status.code(), "captures": captures
        }))
        .unwrap(),
    )
    .unwrap();
    eprintln!(
        "retained partial-current-audio native witness: {}",
        root.display()
    );
    PartialGraphWitness {
        root,
        artifacts,
        output,
        timed_out,
        input_error,
        uploads,
        wav,
    }
}

fn partial_graph_json(path: impl AsRef<std::path::Path>) -> Value {
    let path = path.as_ref();
    serde_json::from_slice(
        &std::fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display())),
    )
    .unwrap()
}

fn partial_graph_rows(path: impl AsRef<std::path::Path>) -> Vec<Value> {
    let path = path.as_ref();
    std::fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn assert_partial_graph_terminal(witness: &PartialGraphWitness, names: &[&str]) -> Value {
    use aiperf_core::protocol::runner_v2::event::{
        PhaseCompletionReasonV2, PhaseKindV2, PhaseLifecycleStateV2, PhaseStateV2,
    };
    use aiperf_core::protocol::runner_v2::{DiagnosticV2, FailureStageV2};

    assert!(
        !witness.timed_out,
        "deadline expired: {}",
        witness.root.display()
    );
    assert!(
        witness.input_error.is_none(),
        "{witness_error:?}: {root}",
        witness_error = witness.input_error,
        root = witness.root.display()
    );
    assert_eq!(
        witness.output.status.code(),
        Some(1),
        "{}",
        witness.root.display()
    );
    let events: Vec<Value> = std::str::from_utf8(&witness.output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let sequences: Vec<u64> = events
        .iter()
        .map(|event| event["sequence"].as_u64().unwrap())
        .collect();
    assert!(
        sequences.windows(2).all(|pair| pair[0] < pair[1]),
        "{events:#?}"
    );
    let terminals: Vec<_> = events
        .iter()
        .filter(|event| event["event"] == "run_terminal")
        .collect();
    assert_eq!(terminals.len(), 1, "{events:#?}");
    let terminal = terminals[0];
    assert_eq!(events.last().unwrap(), terminal);
    assert_eq!(terminal["protocol_version"], 2);
    assert_eq!(terminal["outcome"], "failed");
    assert_eq!(terminal["success"], false);
    assert_eq!(
        serde_json::from_value::<FailureStageV2>(terminal["stage"].clone()).unwrap(),
        FailureStageV2::Execution
    );
    let errors: Vec<DiagnosticV2> = serde_json::from_value(terminal["errors"].clone()).unwrap();
    assert_eq!(errors.len(), 1, "{terminal}");
    assert_eq!(errors[0].code, "execution_failed");
    let failed_phase = names.last().unwrap();
    assert!(
        errors[0].message.starts_with(&format!(
            "phase \"{failed_phase}\" failed: phase execution failed: graph trace \""
        )),
        "{terminal}"
    );
    assert!(
        errors[0].message.ends_with(concat!(
            " failed (Sink): invalid endpoint request: audio transcription requires audio content; ",
            "scheduled synthetic runs can generate audio inputs with --audio-length-mean and --audio-batch-size; ",
            "dag_jsonl graph runs require current-authored held WAV input_audio"
        )),
        "{terminal}"
    );
    let path = witness
        .artifacts
        .canonicalize()
        .unwrap()
        .join("aiperf-v2.json");
    assert_eq!(terminal["report_path"], json!(path));
    assert!(
        !witness
            .artifacts
            .join(".aiperf_results_ready.json")
            .exists()
    );
    let states: Vec<PhaseStateV2> = events
        .iter()
        .filter(|event| event["event"] == "phase_state")
        .map(|event| serde_json::from_value(event.clone()).unwrap())
        .collect();
    let mut observed = Vec::new();
    let mut revisions = std::collections::BTreeMap::new();
    for state in &states {
        assert_eq!(state.protocol_version, 2);
        assert_eq!(state.benchmark_id, "partial-current-audio");
        assert_eq!(state.phase_kind, PhaseKindV2::Profiling);
        if let Some(previous) = revisions.insert(state.phase_index, state.revision) {
            assert!(state.revision > previous, "{states:#?}");
        }
        let index = state.phase_index as usize;
        if index < names.len() {
            assert_eq!(state.phase_name, names[index]);
        } else {
            assert_eq!(names.len(), 2);
            assert_eq!(index, 2);
            assert_eq!(state.phase_name, "unstarted");
        }
        if matches!(
            state.state,
            PhaseLifecycleStateV2::Started | PhaseLifecycleStateV2::Complete
        ) {
            let index = state.phase_index as usize;
            assert!(
                index < names.len(),
                "unstarted phase acquired lifecycle facts: {states:#?}"
            );
            assert_eq!(state.phase_name, names[index]);
            observed.push((index, state.state));
        }
        if state.state == PhaseLifecycleStateV2::Complete {
            assert!(
                matches!(
                    state.completion_reason,
                    Some(PhaseCompletionReasonV2::Completed | PhaseCompletionReasonV2::Failed)
                ),
                "{state:?}"
            );
            if names.len() == 2 && state.phase_index == 0 {
                assert_eq!(
                    state.completion_reason,
                    Some(PhaseCompletionReasonV2::Completed)
                );
            }
        }
        if state.phase_index as usize >= names.len() {
            assert_eq!(state.state, PhaseLifecycleStateV2::Created, "{state:?}");
        }
    }
    let expected: Vec<_> = (0..names.len())
        .flat_map(|index| {
            [
                (index, PhaseLifecycleStateV2::Started),
                (index, PhaseLifecycleStateV2::Complete),
            ]
        })
        .collect();
    assert_eq!(
        observed, expected,
        "actual phase starts, not run_started: {states:#?}"
    );
    let report = partial_graph_json(path);
    assert_eq!(report["run"]["workload"], "graph");
    assert_eq!(report["run"]["mode"], "graph");
    assert!(report["metrics"].is_object(), "{report}");
    report
}

fn partial_graph_native_count(report: &Value) -> f64 {
    let aggregates: Vec<_> = report["metrics"]["request_count"]["series"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|series| series.get("labels").is_none_or(Value::is_null))
        .collect();
    assert_eq!(aggregates.len(), 1, "{report}");
    aggregates[0]["stats"]["total"].as_f64().unwrap()
}

// Inspect actual declared multipart boundaries, not a substring search that
// could mistake an earlier or secondary upload for the owned current WAV.
fn assert_partial_graph_wav(upload: &PartialGraphUpload, wav: &[u8]) {
    fn offset(bytes: &[u8], delimiter: &[u8]) -> usize {
        bytes
            .windows(delimiter.len())
            .position(|window| window == delimiter)
            .unwrap()
    }
    let content_type = upload.headers["content-type"].to_str().unwrap();
    let mut parameters = content_type.split(';');
    assert_eq!(parameters.next().unwrap().trim(), "multipart/form-data");
    let boundaries: Vec<_> = parameters
        .filter_map(|parameter| {
            let (name, value) = parameter.trim().split_once('=')?;
            name.eq_ignore_ascii_case("boundary")
                .then_some(value.trim_matches('"'))
        })
        .collect();
    assert_eq!(boundaries.len(), 1);
    let boundary = boundaries[0];
    assert!(!boundary.is_empty() && boundary.len() <= 70 && !boundary.contains(['\r', '\n']));
    let delimiter = format!("\r\n--{boundary}");
    let mut remaining = upload
        .body
        .strip_prefix(format!("--{boundary}\r\n").as_bytes())
        .unwrap();
    let mut names = std::collections::BTreeSet::new();
    loop {
        let end = offset(remaining, b"\r\n\r\n");
        let headers: std::collections::BTreeMap<_, _> = std::str::from_utf8(&remaining[..end])
            .unwrap()
            .split("\r\n")
            .map(|line| {
                let (name, value) = line.split_once(':').unwrap();
                (name.to_ascii_lowercase(), value.trim())
            })
            .collect();
        let mut disposition = headers["content-disposition"].split(';');
        assert_eq!(disposition.next().unwrap(), "form-data");
        let attributes: std::collections::BTreeMap<_, _> = disposition
            .map(|part| {
                let (name, value) = part.trim().split_once('=').unwrap();
                (
                    name,
                    value.strip_prefix('"').unwrap().strip_suffix('"').unwrap(),
                )
            })
            .collect();
        let name = attributes["name"];
        assert!(names.insert(name.to_owned()), "duplicate multipart field");
        let body = &remaining[end + 4..];
        let end = offset(body, delimiter.as_bytes());
        match name {
            "file" => {
                assert_eq!(attributes["filename"], "audio.wav");
                assert_eq!(headers["content-type"], "audio/wav");
                assert_eq!(&body[..end], wav);
            }
            "model" => assert_eq!(&body[..end], b"current-node-a"),
            _ => panic!("unexpected multipart field {name}"),
        }
        remaining = &body[end + delimiter.len()..];
        if remaining == b"--\r\n" {
            break;
        }
        remaining = remaining.strip_prefix(b"\r\n").unwrap();
    }
    assert_eq!(
        names,
        ["file".to_owned(), "model".to_owned()]
            .into_iter()
            .collect()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn started_current_consumer_refusal_commits_empty_incomplete_native_report() {
    let witness = partial_current_audio_witness(false).await;
    let report = assert_partial_graph_terminal(&witness, &["profiling"]);
    assert!(witness.uploads.is_empty(), "{:?}", witness.uploads);
    assert!(partial_graph_rows(witness.artifacts.join("records.jsonl")).is_empty());
    assert!(partial_graph_rows(witness.artifacts.join("raw.jsonl")).is_empty());
    // Empty populations have no measured request-count series; never turn an
    // absent/null metric into a fabricated successful zero-request outcome.
    assert!(
        report["metrics"]
            .get("request_count")
            .is_none_or(Value::is_null),
        "{report}"
    );
    // The incomplete native report survives, but an empty population does not
    // produce a GenAI-Perf summary (the nonempty partial neighbor does).
    assert!(!witness.artifacts.join("records.json").exists());
    assert!(!witness.artifacts.join("phase_manifest.json").exists());
    assert!(!witness.artifacts.join("phases").exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn current_consumer_failure_keeps_prior_phase_complete_and_unstarted_absent() {
    let witness = partial_current_audio_witness(true).await;
    let report = assert_partial_graph_terminal(&witness, &["prior", "failed"]);
    let records = partial_graph_rows(witness.artifacts.join("records.jsonl"));
    let raw = partial_graph_rows(witness.artifacts.join("raw.jsonl"));
    assert_eq!(witness.uploads.len(), 2, "{:?}", witness.uploads);
    assert_eq!(records.len(), 2);
    assert_eq!(raw.len(), 2);
    let mut phases = std::collections::BTreeSet::new();
    let mut uuids = std::collections::BTreeSet::new();
    for upload in &witness.uploads {
        assert_eq!(upload.method, axum::http::Method::POST);
        assert_eq!(upload.uri.path(), "/v1/audio/transcriptions");
        assert_partial_graph_wav(upload, &witness.wav);
        let uuid = upload.headers["x-request-id"].to_str().unwrap();
        assert!(uuids.insert(uuid.to_owned()), "distinct real request UUIDs");
        let matching: Vec<_> = records
            .iter()
            .filter(|row| row["metadata"]["x_request_id"] == uuid)
            .collect();
        let matching_raw: Vec<_> = raw
            .iter()
            .filter(|row| row["metadata"]["x_request_id"] == uuid)
            .collect();
        assert_eq!(matching.len(), 1);
        assert_eq!(matching_raw.len(), 1);
        let index = matching[0]["metadata"]["phase_index"].as_u64().unwrap();
        assert!(index < 2 && phases.insert(index));
        for row in [matching[0], matching_raw[0]] {
            let metadata = &row["metadata"];
            assert_eq!(metadata["phase_index"], index);
            assert_eq!(
                metadata["phase_name"],
                if index == 0 { "prior" } else { "failed" }
            );
            assert_eq!(metadata["phase_kind"], "profiling");
            assert_eq!(metadata["benchmark_phase"], "profiling");
            assert_eq!(metadata["turn_index"], 0);
            assert_eq!(metadata["agent_depth"], 0);
            assert_eq!(metadata["was_cancelled"], false);
            assert!(row.get("error").is_none_or(Value::is_null), "{row}");
        }
        assert!(
            matching[0]["metrics"]["request_latency"]["value"]
                .as_f64()
                .is_some_and(|value| value.is_finite() && value > 0.0)
        );
        let raw = matching_raw[0];
        assert_eq!(raw["status"], 200);
        assert_eq!(
            raw["request_headers"]["content-type"],
            upload.headers["content-type"].to_str().unwrap()
        );
        let responses = raw["responses"].as_array().unwrap();
        assert_eq!(responses.len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(responses[0]["text"].as_str().unwrap()).unwrap(),
            json!({"text": "completed A"})
        );
    }
    assert_eq!(phases, [0, 1].into_iter().collect());
    assert_eq!(partial_graph_native_count(&report), 2.0);
    let root = partial_graph_json(witness.artifacts.join("records.json"));
    assert_eq!(root["is_complete"], false);
    assert_eq!(root["request_count"]["avg"], 2.0);
    for (name, complete) in [("prior", true), ("failed", false)] {
        let phase = partial_graph_json(
            witness
                .artifacts
                .join(format!("phases/{name}/records.json")),
        );
        assert_eq!(phase["is_complete"], complete, "{phase}");
        assert_eq!(phase["request_count"]["avg"], 1.0, "{phase}");
    }
    let manifest = partial_graph_json(witness.artifacts.join("phase_manifest.json"));
    let phases = manifest["phases"].as_array().unwrap();
    assert_eq!(phases.len(), 2);
    for (index, name) in ["prior", "failed"].into_iter().enumerate() {
        assert_eq!(phases[index]["phase_index"], index);
        assert_eq!(phases[index]["phase_name"], name);
    }
    let mut directories: Vec<_> = std::fs::read_dir(witness.artifacts.join("phases"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    directories.sort();
    assert_eq!(
        directories,
        [
            std::ffi::OsString::from("failed"),
            std::ffi::OsString::from("prior")
        ]
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GraphDuplexAction {
    Cancel,
    Eof,
    Malformed,
    Succeed,
}

#[derive(Clone, Debug, Default)]
struct GraphDuplexObservation {
    started: Option<aiperf_core::protocol::runner_v2::event::PhaseStateV2>,
    progress: Option<aiperf_core::protocol::runner_v2::event::PhaseProgressV2>,
}

struct GraphDuplexWitness {
    native: PartialGraphWitness,
    action: GraphDuplexAction,
    benchmark_id: String,
    command_id: String,
    before_action: GraphDuplexObservation,
    posts_before_action: usize,
    action_performed: bool,
    cleanup_errors: Vec<String>,
}

// Incrementally retain the complete physical wire, including any post-terminal
// tail. Notifications only recognize typed facts; malformed output is retained
// for the final oracle, not repaired or treated as a successful handshake.
async fn drain_graph_duplex_stdout(
    mut stdout: tokio::process::ChildStdout,
    path: std::path::PathBuf,
    benchmark_id: String,
    observations: tokio::sync::watch::Sender<GraphDuplexObservation>,
) -> std::io::Result<()> {
    let mut retained = std::fs::File::create(path)?;
    let mut pending = Vec::new();
    let mut buffer = [0_u8; 8192];
    loop {
        let count = stdout.read(&mut buffer).await?;
        if count == 0 {
            return Ok(());
        }
        retained.write_all(&buffer[..count])?;
        pending.extend_from_slice(&buffer[..count]);
        while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
            let line: Vec<_> = pending.drain(..=end).collect();
            let Ok(event) = serde_json::from_slice::<Value>(&line) else {
                continue;
            };
            if event["benchmark_id"] != benchmark_id {
                continue;
            }
            if event["event"] == "phase_state" {
                if let Ok(state) = serde_json::from_value::<
                    aiperf_core::protocol::runner_v2::event::PhaseStateV2,
                >(event)
                    && state.phase_index == 0
                    && state.phase_name == "profiling"
                    && state.state
                        == aiperf_core::protocol::runner_v2::event::PhaseLifecycleStateV2::Started
                {
                    observations.send_modify(|seen| seen.started = Some(state));
                }
            } else if event["event"] == "phase_progress"
                && let Ok(progress) = serde_json::from_value::<
                    aiperf_core::protocol::runner_v2::event::PhaseProgressV2,
                >(event)
                && progress.phase_index == 0
                && progress.phase_name == "profiling"
            {
                observations.send_modify(|seen| seen.progress = Some(progress));
            }
        }
    }
}

async fn graph_duplex_witness(action: GraphDuplexAction) -> GraphDuplexWitness {
    use aiperf_core::protocol::runner_v2::{ControlCommandV2, ControlV2};
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use tokio::sync::{oneshot, watch};

    let root = tempfile::tempdir().unwrap().keep();
    let artifacts = root.join("artifacts");
    let benchmark_id = format!(
        "graph-duplex-{}",
        root.file_name().unwrap().to_str().unwrap()
    );
    let command_id = format!("{benchmark_id}-cancel-after-start-and-post");
    let uploads = Arc::new(Mutex::new(Vec::<PartialGraphUpload>::new()));
    let handler_uploads = uploads.clone();
    let (http_seen, mut http_receiver) = watch::channel(0_usize);
    let (release_response, held_response) = watch::channel(false);
    let app = Router::new().fallback(
        move |method: axum::http::Method,
              uri: axum::http::Uri,
              headers: axum::http::HeaderMap,
              body: axum::body::Bytes| {
            let uploads = handler_uploads.clone();
            let http_seen = http_seen.clone();
            let mut held_response = held_response.clone();
            async move {
                let is_inference = method == axum::http::Method::POST
                    && uri.path() == "/v1/chat/completions";
                let index = {
                    let mut captured = uploads.lock().unwrap();
                    let index = captured.len();
                    captured.push(PartialGraphUpload { method, uri, headers, body });
                    index
                };
                if !is_inference {
                    return axum::http::StatusCode::NOT_FOUND.into_response();
                }
                http_seen.send_replace(index + 1);
                // No automatic success response can race a cancel, EOF or bad
                // control: only the supervisor releases this barrier, after
                // process exit for those arms. Cleanup releases every handler.
                if held_response.wait_for(|released| *released).await.is_err() {
                    return axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
                Json(json!({
                    "id": format!("graph-reply-{index}"), "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "answer"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 6, "completion_tokens": 1, "total_tokens": 7}
                })).into_response()
            }
        },
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (shutdown, stopped) = oneshot::channel();
    let mut server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stopped.await;
            })
            .await
    });
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&196_u32.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&8_000_u32.to_le_bytes());
    wav.extend_from_slice(&16_000_u32.to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&160_u32.to_le_bytes());
    wav.resize(204, 0);
    wav[44..46].copy_from_slice(&97_i16.to_le_bytes());
    let mut request = common::direct_request(json!({
        "protocol_version": 2,
        "run": {
            "benchmark_id": benchmark_id, "artifact_dir": artifacts, "random_seed": 7,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                "endpoint": {"type": "chat", "urls": [format!("http://{address}")],
                    "streaming": false, "proxy_from_env": false, "timeout_seconds": 90.0,
                    "wait_for_model_timeout": 0.0},
                "datasets": [{"options": {}, "type": "file", "format": "dag_jsonl", "sampling": "sequential",
                    "records": [{"session_id": "held-media-then-text", "turns": [
                        {"streaming": false, "max_tokens": 4, "messages": [{"role": "user", "content": [
                            {"type": "text", "text": "current held media"},
                            {"type": "input_audio", "input_audio": {"format": "wav", "data": STANDARD.encode(&wav)}}
                        ]}]},
                        {"streaming": false, "max_tokens": 4,
                            "messages": [{"role": "user", "content": "dependent text"}]}
                    ]}]}],
                "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
                "phases": [{"type": "concurrency", "name": "profiling", "kind": "profiling",
                    "exclude_from_results": false, "seamless": false, "sessions": 1, "concurrency": 1}],
                "transport": {"type": "http"}, "runtime": {"workers": 1, "stats_interval": 0.01},
                "artifacts": {"trace": false, "inputs_path": "inputs.json", "records_path": "records.jsonl", "raw_path": "raw.jsonl"}
            }
        }
    }));
    if action == GraphDuplexAction::Succeed {
        // Summary JSON is opt-in; records_path supplies its records.json stem.
        request["run"]["cfg"]["export"]["genai_perf"] =
            json!({"enabled": true, "json": true, "csv": false});
    }
    let mut request_wire = serde_json::to_vec(&request).unwrap();
    request_wire.push(b'\n');
    let mut control_wire = match action {
        GraphDuplexAction::Cancel => serde_json::to_vec(&ControlV2 {
            protocol_version: 2,
            command_id: command_id.clone(),
            command: ControlCommandV2::Cancel,
        })
        .unwrap(),
        GraphDuplexAction::Malformed => b"not-json".to_vec(),
        GraphDuplexAction::Eof | GraphDuplexAction::Succeed => Vec::new(),
    };
    if !control_wire.is_empty() {
        control_wire.push(b'\n');
    }
    std::fs::write(root.join("request.jsonl"), &request_wire).unwrap();
    std::fs::write(root.join("control.jsonl"), &control_wire).unwrap();
    std::fs::write(root.join("held.wav"), &wav).unwrap();
    let mut child = tokio::process::Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("--execute-v2")
    .env_clear()
    .env("AIPERF_DISABLE_FLATGRAPH", "1")
    .env("NO_PROXY", "127.0.0.1,localhost")
    .env("no_proxy", "127.0.0.1,localhost")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .kill_on_drop(true)
    .spawn()
    .unwrap();
    let mut stdin = child.stdin.take();
    let (observations, mut seen) = watch::channel(GraphDuplexObservation::default());
    let mut stdout_reader = tokio::spawn(drain_graph_duplex_stdout(
        child.stdout.take().unwrap(),
        root.join("stdout.jsonl"),
        benchmark_id.clone(),
        observations,
    ));
    let mut stderr = child.stderr.take().unwrap();
    let stderr_path = root.join("stderr.log");
    let mut stderr_reader = tokio::spawn(async move {
        let mut retained = std::fs::File::create(stderr_path)?;
        let mut buffer = [0_u8; 8192];
        loop {
            let count = stderr.read(&mut buffer).await?;
            if count == 0 {
                return Ok::<_, std::io::Error>(());
            }
            retained.write_all(&buffer[..count])?;
        }
    });
    let mut before_action = GraphDuplexObservation::default();
    let mut posts_before_action = 0;
    let mut action_performed = false;
    let result = tokio::time::timeout(Duration::from_secs(60), async {
        stdin.as_mut().unwrap().write_all(&request_wire).await?;
        seen.wait_for(|observed| observed.started.is_some())
            .await
            .map_err(std::io::Error::other)?;
        http_receiver
            .wait_for(|count| *count > 0)
            .await
            .map_err(std::io::Error::other)?;
        if action != GraphDuplexAction::Malformed {
            // Every arm that checks progress clocks first awaits actual delivery
            // while the root is held. The existing callback cadence is two real
            // seconds; stats_interval gates summaries, not progress delivery.
            seen.wait_for(|observed| {
                observed.progress.as_ref().is_some_and(|progress| {
                    progress.stats.requests_sent > 0 && progress.stats.requests_completed == 0
                })
            })
            .await
            .map_err(std::io::Error::other)?;
        }
        before_action = seen.borrow().clone();
        posts_before_action = *http_receiver.borrow();
        match action {
            GraphDuplexAction::Cancel | GraphDuplexAction::Malformed => {
                stdin.as_mut().unwrap().write_all(&control_wire).await?;
            }
            GraphDuplexAction::Eof => {
                drop(stdin.take());
            }
            GraphDuplexAction::Succeed => {
                release_response.send_replace(true);
            }
        }
        action_performed = true;
        child.wait().await
    })
    .await;
    let timed_out = result.is_err();
    let mut cleanup_errors = Vec::new();
    let (status, input_error) = match result {
        Ok(Ok(status)) => (status, None),
        other => {
            let error = match other {
                Ok(Err(error)) => Some(error.to_string()),
                Err(_) => None,
                Ok(Ok(_)) => unreachable!(),
            };
            // A timeout is ALWAYS fixture failure, never forced-termination proof.
            if let Err(error) = child.start_kill() {
                cleanup_errors.push(error.to_string());
            }
            (child.wait().await.unwrap(), error)
        }
    };
    drop(stdin);
    release_response.send_replace(true);
    let _ = shutdown.send(());
    match tokio::time::timeout(Duration::from_secs(5), &mut server).await {
        Ok(Ok(Ok(()))) => {}
        other => {
            cleanup_errors.push(format!("server cleanup: {other:?}"));
            server.abort();
            let _ = server.await;
        }
    }
    for (name, reader) in [
        ("stdout", &mut stdout_reader),
        ("stderr", &mut stderr_reader),
    ] {
        match tokio::time::timeout(Duration::from_secs(5), &mut *reader).await {
            Ok(Ok(Ok(()))) => {}
            other => {
                cleanup_errors.push(format!("{name} full drain: {other:?}"));
                reader.abort();
                let _ = reader.await;
            }
        }
    }
    let output = Output {
        status,
        stdout: std::fs::read(root.join("stdout.jsonl")).unwrap(),
        stderr: std::fs::read(root.join("stderr.log")).unwrap(),
    };
    let uploads = uploads.lock().unwrap().clone();
    let captures: Vec<_> = uploads.iter().enumerate().map(|(index, upload)| {
        let path = format!("http-{index}.body");
        std::fs::write(root.join(&path), &upload.body).unwrap();
        json!({"method": upload.method.as_str(), "uri": upload.uri.to_string(), "body_path": path,
            "headers": upload.headers.iter().map(|(name, value)|
                (name.as_str(), value.to_str().unwrap())).collect::<std::collections::BTreeMap<_, _>>()})
    }).collect();
    // Retain both passing and failing arms BEFORE any behavior assertion, with
    // exact request/control/HTTP bytes and the engine's unmodified artifacts.
    std::fs::write(root.join("captures.json"), serde_json::to_vec_pretty(&json!({
        "action": format!("{action:?}"), "action_performed": action_performed,
        "started_before_action": before_action.started, "progress_before_action": before_action.progress,
        "posts_before_action": posts_before_action,
        "timed_out": timed_out, "input_error": input_error, "cleanup_errors": cleanup_errors,
        "exit_code": output.status.code(), "captures": captures
    })).unwrap()).unwrap();
    eprintln!("retained causal graph duplex witness: {}", root.display());
    GraphDuplexWitness {
        native: PartialGraphWitness {
            root,
            artifacts,
            output,
            timed_out,
            input_error,
            uploads,
            wav,
        },
        action,
        benchmark_id,
        command_id,
        before_action,
        posts_before_action,
        action_performed,
        cleanup_errors,
    }
}

fn assert_graph_duplex_wire(witness: &GraphDuplexWitness) -> Vec<Value> {
    use aiperf_core::protocol::runner_v2::event::{
        PhaseKindV2, PhaseLifecycleStateV2, RunEventKindV2,
    };
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let native = &witness.native;
    assert!(
        !native.timed_out,
        "fixture deadline: {}",
        native.root.display()
    );
    assert!(
        native.input_error.is_none(),
        "{:?}: {}",
        native.input_error,
        native.root.display()
    );
    assert!(
        witness.cleanup_errors.is_empty(),
        "{:?}: {}",
        witness.cleanup_errors,
        native.root.display()
    );
    assert!(
        witness.action_performed,
        "no causal action: {}",
        native.root.display()
    );
    let started = witness
        .before_action
        .started
        .as_ref()
        .expect("typed Started before action");
    assert_eq!(started.phase_index, 0);
    assert_eq!(started.phase_name, "profiling");
    assert_eq!(started.phase_kind, PhaseKindV2::Profiling);
    assert_eq!(started.state, PhaseLifecycleStateV2::Started);
    assert_eq!(started.completion_reason, None);
    assert_eq!(
        witness.posts_before_action, 1,
        "actual held POST BEFORE action"
    );
    let first = &native.uploads[0];
    assert!(uuid::Uuid::parse_str(first.headers["x-request-id"].to_str().unwrap()).is_ok());
    let payload: Value = serde_json::from_slice(&first.body).unwrap();
    assert_eq!(payload["model"], "fixture-model");
    assert_eq!(
        payload["messages"][0]["content"][0],
        json!({"type": "text", "text": "current held media"})
    );
    let audio = &payload["messages"][0]["content"][1]["input_audio"];
    assert_eq!(audio["format"], "wav");
    assert_eq!(
        STANDARD.decode(audio["data"].as_str().unwrap()).unwrap(),
        native.wav
    );
    for upload in &native.uploads {
        assert_eq!(upload.method, axum::http::Method::POST);
        assert_eq!(upload.uri.path(), "/v1/chat/completions");
    }
    assert!(
        native.output.stdout.ends_with(b"\n"),
        "complete physical frames"
    );
    let events: Vec<Value> = std::str::from_utf8(&native.output.stdout)
        .unwrap()
        .lines()
        .map(|line| {
            assert!(line.len() < 1024 * 1024, "bounded event frame");
            let event: Value = serde_json::from_str(line).unwrap();
            serde_json::from_value::<RunEventKindV2>(event["event"].clone()).unwrap();
            assert_eq!(event["protocol_version"], 2);
            assert_eq!(event["benchmark_id"], witness.benchmark_id);
            event
        })
        .collect();
    assert_eq!(events.first().unwrap()["event"], "run_started");
    assert_eq!(events[0]["sequence"], 0);
    assert_eq!(
        events
            .iter()
            .filter(|event| event["event"] == "run_started")
            .count(),
        1
    );
    assert!(
        events
            .windows(2)
            .all(|pair| pair[0]["sequence"].as_u64().unwrap()
                < pair[1]["sequence"].as_u64().unwrap()),
        "{events:#?}"
    );
    assert!(
        events
            .iter()
            .any(|event| event["sequence"] == started.sequence && event["state"] == "started")
    );
    if witness.action != GraphDuplexAction::Malformed {
        let progress = witness
            .before_action
            .progress
            .as_ref()
            .expect("delivered in-flight progress before action");
        assert!(progress.sequence > started.sequence);
        assert!(progress.stats.requests_sent > 0);
        assert_eq!(progress.stats.requests_completed, 0);
        let delivered = events
            .iter()
            .find(|event| {
                event["event"] == "phase_progress" && event["sequence"] == progress.sequence
            })
            .expect("received progress remains in the full retained wire");
        assert_eq!(
            &serde_json::from_value::<aiperf_core::protocol::runner_v2::event::PhaseProgressV2>(
                delivered.clone()
            )
            .unwrap(),
            progress
        );
    }
    events
}

fn assert_graph_duplex_lifecycle(
    events: &[Value],
    reason: aiperf_core::protocol::runner_v2::event::PhaseCompletionReasonV2,
) {
    use aiperf_core::protocol::runner_v2::event::{
        PhaseKindV2, PhaseLifecycleStateV2, PhaseProgressV2, PhaseStateV2,
    };
    let states: Vec<PhaseStateV2> = events
        .iter()
        .filter(|event| event["event"] == "phase_state")
        .map(|event| serde_json::from_value(event.clone()).unwrap())
        .collect();
    assert_eq!(
        states.len(),
        4,
        "exactly once, including no extra phase: {states:#?}"
    );
    let run_started = events[0]["started_at_ns"].as_i64().unwrap();
    assert!(run_started > 0);
    for (revision, (state, expected)) in states
        .iter()
        .zip([
            PhaseLifecycleStateV2::Created,
            PhaseLifecycleStateV2::Started,
            PhaseLifecycleStateV2::SendingComplete,
            PhaseLifecycleStateV2::Complete,
        ])
        .enumerate()
    {
        assert_eq!(state.phase_index, 0);
        assert_eq!(state.phase_name, "profiling");
        assert_eq!(state.phase_kind, PhaseKindV2::Profiling);
        assert_eq!(state.revision, revision as u64);
        assert_eq!(state.state, expected);
        assert_eq!(state.completion_reason, (revision == 3).then_some(reason));
        // run_started is SystemTime Unix ns; phase facts use the sidecar's
        // single real-clock UTC anchor, not time since process/phase creation.
        assert!(state.observed_at_ns >= run_started, "{state:?}");
    }
    assert!(
        states
            .windows(2)
            .all(|pair| pair[0].observed_at_ns <= pair[1].observed_at_ns)
    );
    let progress: Vec<PhaseProgressV2> = events
        .iter()
        .filter(|event| event["event"] == "phase_progress")
        .map(|event| serde_json::from_value(event.clone()).unwrap())
        .collect();
    // The fixture explicitly awaits an in-flight receipt before acting. Later
    // views, including the final one, may be discarded at terminal handoff.
    assert!(!progress.is_empty());
    assert!(
        progress
            .windows(2)
            .all(|pair| pair[0].revision < pair[1].revision),
        "delivered progress revisions must increase"
    );
    for update in &progress {
        assert_eq!(update.phase_index, 0);
        assert_eq!(update.phase_name, "profiling");
        assert_eq!(update.phase_kind, PhaseKindV2::Profiling);
        let start = update.stats.start_ns.unwrap();
        assert!(run_started <= start && start <= states[1].observed_at_ns);
        assert!(start <= update.observed_at_ns);
        // on_progress and on_phase_complete both observe the terminal snapshot.
        // The latter may be observed AFTER the deduplicated Complete event;
        // lifecycle timestamps precede observation, not the other way around.
        if let Some(end) = update.stats.sent_end_ns {
            assert!(end <= states[2].observed_at_ns);
        }
        if let Some(end) = update.stats.requests_end_ns {
            assert!(end <= states[3].observed_at_ns);
        }
        for end in [
            update.stats.sent_end_ns,
            update.stats.requests_end_ns,
            update.stats.records_end_ns,
        ]
        .into_iter()
        .flatten()
        {
            assert!(start <= end && end <= update.observed_at_ns, "{update:?}");
        }
        assert_eq!(update.stats.requests_end_ns, update.stats.records_end_ns);
        let stats = &update.stats;
        for count in [
            stats.requests_sent,
            stats.requests_completed,
            stats.requests_cancelled,
            stats.request_errors,
            stats.success_records,
            stats.error_records,
        ]
        .into_iter()
        .chain(stats.final_requests_completed)
        {
            assert!(
                count <= 2,
                "progress counter exceeds two-node fixture: {update:?}"
            );
        }
        assert!(stats.requests_completed + stats.requests_cancelled <= stats.requests_sent);
        assert!(stats.success_records + stats.error_records <= 2);
        for count in [
            stats.sent_sessions,
            stats.completed_sessions,
            stats.cancelled_sessions,
        ] {
            assert!(
                count <= 1,
                "progress session counter exceeds fixture: {update:?}"
            );
        }
        for value in [
            stats.expected_duration_sec,
            stats.expected_grace_period_sec,
            stats.requests_per_second,
            stats.records_per_second,
            stats.requests_eta_sec,
            stats.records_eta_sec,
        ]
        .into_iter()
        .flatten()
        {
            assert!(
                value.is_finite(),
                "nonfinite delivered progress: {update:?}"
            );
        }
    }
}

fn assert_graph_duplex_terminal(
    events: &[Value],
    outcome: aiperf_core::protocol::runner_v2::RunOutcomeV2,
) -> &Value {
    use aiperf_core::protocol::runner_v2::{DiagnosticV2, RunOutcomeV2};
    let terminals: Vec<_> = events
        .iter()
        .filter(|event| event["event"] == "run_terminal")
        .collect();
    assert_eq!(terminals.len(), 1);
    let terminal = terminals[0];
    assert_eq!(
        events.last().unwrap(),
        terminal,
        "full drained wire has sole LAST terminal"
    );
    assert_eq!(terminal["outcome"], serde_json::to_value(outcome).unwrap());
    assert_eq!(terminal["success"], outcome == RunOutcomeV2::Succeeded);
    let errors: Vec<DiagnosticV2> = terminal
        .get("errors")
        .map(|errors| serde_json::from_value(errors.clone()).unwrap())
        .unwrap_or_default();
    if outcome == RunOutcomeV2::Succeeded {
        assert!(errors.is_empty(), "{terminal}");
    }
    terminal
}

// Pure oracle input, not a native graph witness: the writer may deliver only
// this in-flight view before draining reliable Complete and the final terminal.
fn graph_duplex_oracle_inflight_events() -> Vec<Value> {
    use aiperf_core::protocol::runner_v2::event::{
        PhaseCompletionReasonV2, PhaseKindV2, PhaseLifecycleStateV2, PhaseProgressStatsV2,
        PhaseProgressV2, PhaseStateV2, RunEventKindV2,
    };
    const UTC: i64 = 1_700_000_000_000_000_000;
    let mut events = vec![json!({
        "protocol_version": 2, "event": "run_started", "sequence": 0,
        "benchmark_id": "progress-oracle", "started_at_ns": UTC,
    })];
    for (revision, (state, sequence, elapsed)) in [
        (PhaseLifecycleStateV2::Created, 1, 10),
        (PhaseLifecycleStateV2::Started, 2, 10),
        (PhaseLifecycleStateV2::SendingComplete, 4, 30),
        (PhaseLifecycleStateV2::Complete, 5, 40),
    ]
    .into_iter()
    .enumerate()
    {
        events.push(
            serde_json::to_value(PhaseStateV2 {
                protocol_version: 2,
                event: RunEventKindV2::PhaseState,
                sequence,
                benchmark_id: "progress-oracle".to_owned(),
                phase_index: 0,
                phase_name: "profiling".to_owned(),
                phase_kind: PhaseKindV2::Profiling,
                revision: revision as u64,
                state,
                observed_at_ns: UTC + elapsed,
                completion_reason: (state == PhaseLifecycleStateV2::Complete)
                    .then_some(PhaseCompletionReasonV2::Completed),
            })
            .unwrap(),
        );
    }
    events.insert(
        3,
        serde_json::to_value(PhaseProgressV2 {
            protocol_version: 2,
            event: RunEventKindV2::PhaseProgress,
            sequence: 3,
            benchmark_id: "progress-oracle".to_owned(),
            phase_index: 0,
            phase_name: "profiling".to_owned(),
            phase_kind: PhaseKindV2::Profiling,
            revision: 7,
            observed_at_ns: UTC + 20,
            stats: PhaseProgressStatsV2 {
                start_ns: Some(UTC + 5),
                requests_sent: 1,
                sent_sessions: 1,
                ..Default::default()
            },
        })
        .unwrap(),
    );
    events.push(json!({
        "protocol_version": 2, "event": "run_terminal", "sequence": 6,
        "benchmark_id": "progress-oracle", "outcome": "succeeded", "success": true,
    }));
    events
}

#[test]
fn graph_progress_oracle_accepts_inflight_only_before_reliable_complete() {
    let events = graph_duplex_oracle_inflight_events();
    assert_graph_duplex_lifecycle(
        &events,
        aiperf_core::protocol::runner_v2::event::PhaseCompletionReasonV2::Completed,
    );
    assert_graph_duplex_terminal(
        &events,
        aiperf_core::protocol::runner_v2::RunOutcomeV2::Succeeded,
    );
}

#[test]
#[should_panic(expected = "progress counter exceeds two-node fixture")]
fn graph_progress_oracle_rejects_counter_over_fixture_bound() {
    let mut events = graph_duplex_oracle_inflight_events();
    events[3]["stats"]["requests_sent"] = json!(3);
    assert_graph_duplex_lifecycle(
        &events,
        aiperf_core::protocol::runner_v2::event::PhaseCompletionReasonV2::Completed,
    );
}

#[test]
#[should_panic(expected = "delivered progress revisions must increase")]
fn graph_progress_oracle_rejects_nonincreasing_delivered_revision() {
    let mut events = graph_duplex_oracle_inflight_events();
    events.insert(4, events[3].clone());
    assert_graph_duplex_lifecycle(
        &events,
        aiperf_core::protocol::runner_v2::event::PhaseCompletionReasonV2::Completed,
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_cancel_after_started_and_held_post_correlates_and_drains_terminal() {
    use aiperf_core::protocol::runner_v2::event::{ControlResultV2, PhaseCompletionReasonV2};
    use aiperf_core::protocol::runner_v2::{ControlCommandV2, ControlOutcomeV2, RunOutcomeV2};
    let witness = graph_duplex_witness(GraphDuplexAction::Cancel).await;
    let events = assert_graph_duplex_wire(&witness);
    assert_eq!(witness.native.output.status.code(), Some(130));
    assert_eq!(
        witness.native.uploads.len(),
        1,
        "dependent node never dispatched"
    );
    let replies: Vec<ControlResultV2> = events
        .iter()
        .filter(|event| event["event"] == "control_result")
        .map(|event| serde_json::from_value(event.clone()).unwrap())
        .collect();
    assert_eq!(replies.len(), 1);
    assert_eq!(replies[0].command_id, witness.command_id);
    assert_eq!(replies[0].command, ControlCommandV2::Cancel);
    assert_eq!(replies[0].outcome, ControlOutcomeV2::Accepted);
    assert_eq!(replies[0].reason, None);
    assert!(replies[0].sequence > witness.before_action.started.as_ref().unwrap().sequence);
    // The held HTTP root has not returned, even if logical sending is complete.
    // ClockPhaseRunner::finish_returning records Cancelled when that wait is interrupted.
    // This does not relabel any already-completed phase in the failure fixtures.
    assert_graph_duplex_lifecycle(&events, PhaseCompletionReasonV2::Cancelled);
    assert_graph_duplex_terminal(&events, RunOutcomeV2::Cancelled);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_stdin_eof_after_started_and_held_post_cancels_and_drains_terminal() {
    use aiperf_core::protocol::runner_v2::RunOutcomeV2;
    use aiperf_core::protocol::runner_v2::event::PhaseCompletionReasonV2;
    let witness = graph_duplex_witness(GraphDuplexAction::Eof).await;
    let events = assert_graph_duplex_wire(&witness);
    assert_eq!(witness.native.output.status.code(), Some(130));
    assert_eq!(witness.native.uploads.len(), 1);
    assert!(
        !events
            .iter()
            .any(|event| event["event"] == "control_result")
    );
    assert_graph_duplex_lifecycle(&events, PhaseCompletionReasonV2::Cancelled);
    assert_graph_duplex_terminal(&events, RunOutcomeV2::Cancelled);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_malformed_control_after_started_and_held_post_fails_closed_with_protocol_terminal() {
    use aiperf_core::protocol::runner_v2::event::PhaseCompletionReasonV2;
    use aiperf_core::protocol::runner_v2::{FailureStageV2, RunOutcomeV2};
    let witness = graph_duplex_witness(GraphDuplexAction::Malformed).await;
    let events = assert_graph_duplex_wire(&witness);
    assert_eq!(witness.native.output.status.code(), Some(2));
    assert_eq!(witness.native.uploads.len(), 1);
    // A frame that cannot be decoded has no admitted `command_id`, so no
    // `control_result` is invented. The engine rejects it by cooperatively
    // cancelling execution, flushing records and exporters through ordinary
    // teardown, then emitting a failed protocol-stage terminal and exiting `2`;
    // it never exits abruptly from the control-reader thread.
    assert!(
        !events
            .iter()
            .any(|event| event["event"] == "control_result")
    );
    assert_graph_duplex_lifecycle(&events, PhaseCompletionReasonV2::Cancelled);
    let terminal = assert_graph_duplex_terminal(&events, RunOutcomeV2::Failed);
    assert_eq!(
        serde_json::from_value::<FailureStageV2>(terminal["stage"].clone()).unwrap(),
        FailureStageV2::Protocol
    );
    assert!(
        terminal["errors"]
            .as_array()
            .expect("terminal errors")
            .iter()
            .any(|error| error["code"] == "invalid_control"),
        "{terminal}"
    );
    // The rejection is reported at the control boundary. The reader's own
    // reason string is deliberately not echoed (it may carry unadmitted
    // control bytes), so the child reports the rejection generically
    // (execute_mode.rs `watch_control_reader`).
    assert!(
        String::from_utf8_lossy(&witness.native.output.stderr).contains("control channel rejected")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_success_media_text_dag_has_exact_lifecycle_utc_and_record_http_join() {
    use aiperf_core::protocol::runner_v2::RunOutcomeV2;
    use aiperf_core::protocol::runner_v2::event::PhaseCompletionReasonV2;
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    let witness = graph_duplex_witness(GraphDuplexAction::Succeed).await;
    let events = assert_graph_duplex_wire(&witness);
    assert_eq!(witness.native.output.status.code(), Some(0));
    assert!(
        witness
            .before_action
            .progress
            .as_ref()
            .unwrap()
            .stats
            .requests_sent
            > 0
    );
    assert_graph_duplex_lifecycle(&events, PhaseCompletionReasonV2::Completed);
    let terminal = assert_graph_duplex_terminal(&events, RunOutcomeV2::Succeeded);
    assert!(
        !events
            .iter()
            .any(|event| event["event"] == "control_result")
    );
    // Terminal handoff may discard pending coalesced progress. Authoritative
    // final counts come from the exact HTTP/record/raw/report/summary joins.
    let native = &witness.native;
    let records = partial_graph_rows(native.artifacts.join("records.jsonl"));
    let raw = partial_graph_rows(native.artifacts.join("raw.jsonl"));
    assert_eq!(native.uploads.len(), 2);
    assert_eq!(records.len(), 2);
    assert_eq!(raw.len(), 2);
    let mut ids = std::collections::BTreeSet::new();
    for (index, upload) in native.uploads.iter().enumerate() {
        let id = upload.headers["x-request-id"].to_str().unwrap();
        assert!(uuid::Uuid::parse_str(id).is_ok());
        assert!(ids.insert(id));
        let joined: Vec<_> = records
            .iter()
            .filter(|row| row["metadata"]["x_request_id"] == id)
            .collect();
        let captured: Vec<_> = raw
            .iter()
            .filter(|row| row["metadata"]["x_request_id"] == id)
            .collect();
        assert_eq!(joined.len(), 1);
        assert_eq!(captured.len(), 1);
        for row in [joined[0], captured[0]] {
            assert_eq!(row["metadata"]["phase_index"], 0);
            assert_eq!(row["metadata"]["phase_name"], "profiling");
            assert_eq!(row["metadata"]["phase_kind"], "profiling");
            assert_eq!(row["metadata"]["turn_index"], index);
            assert_eq!(row["metadata"]["was_cancelled"], false);
            assert!(row.get("error").is_none_or(Value::is_null));
        }
        let payload: Value = serde_json::from_slice(&upload.body).unwrap();
        assert_eq!(
            captured[0]["payload"], payload,
            "actual UUID-correlated sent body"
        );
        assert_eq!(captured[0]["status"], 200);
        let reply: Value =
            serde_json::from_str(captured[0]["responses"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(reply["id"], format!("graph-reply-{index}"));
        assert_eq!(reply["choices"][0]["message"]["content"], "answer");
        if index == 0 {
            let audio = &payload["messages"][0]["content"][1]["input_audio"];
            assert_eq!(audio["format"], "wav");
            assert_eq!(
                STANDARD.decode(audio["data"].as_str().unwrap()).unwrap(),
                native.wav
            );
        } else {
            let messages = payload["messages"].as_array().unwrap();
            assert_eq!(
                messages.last().unwrap(),
                &json!({"role": "user", "content": "dependent text"})
            );
            assert!(
                messages
                    .iter()
                    .any(|message| message == &json!({"role": "assistant", "content": "answer"})),
                "dependent child uses actual root response: {payload}"
            );
        }
    }
    let report_path = native
        .artifacts
        .canonicalize()
        .unwrap()
        .join("aiperf-v2.json");
    assert_eq!(terminal["report_path"], json!(report_path));
    let report = partial_graph_json(report_path);
    assert_eq!(report["run"]["workload"], "graph");
    assert_eq!(report["run"]["mode"], "graph");
    assert_eq!(partial_graph_native_count(&report), 2.0);
    let summary = partial_graph_json(native.artifacts.join("records.json"));
    assert_eq!(summary["is_complete"], true);
    assert_eq!(summary["request_count"]["avg"], 2.0);
}

const COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const TOKENIZER_JSON: &str = r#"{
  "version":"1.0",
  "truncation":null,
  "padding":null,
  "added_tokens":[
    {"id":0,"content":"[UNK]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
  ],
  "normalizer":null,
  "pre_tokenizer":{"type":"Whitespace"},
  "post_processor":null,
  "decoder":null,
  "model":{"type":"WordLevel","vocab":{"[UNK]":0,"root":1,"answer":2},"unk_token":"[UNK]"}
}"#;

fn capabilities() -> Value {
    serde_json::to_value(
        aiperf::execute_mode::capabilities_catalog().expect("capabilities catalog"),
    )
    .expect("catalog to Value")
}

fn run_child(request: Value, environment: &[(&str, &str)]) -> Output {
    let request = common::direct_request(request);
    let bytes = serde_json::to_vec(&request).unwrap();
    let mut child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("--execute-v2")
    .envs(environment.iter().copied())
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .unwrap();
    // Frame the request with its terminating newline: the direct request is
    // newline-delimited (read_direct_request stops at the first `\n`), so a
    // caller that keeps stdin open must terminate the frame itself — only an
    // EOF-terminated final frame decodes without one. Then keep stdin open
    // until the child exits: the control reader latches a graceful
    // cancellation on frontend EOF, so dropping the pipe right after the
    // request cancels the run mid-execution. Process exit never blocks on
    // stdin close (every terminal path ends in `std::process::exit`).
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(&bytes).unwrap();
    stdin.write_all(b"\n").unwrap();
    let output = child.wait_with_output().unwrap();
    drop(stdin);
    output
}

#[test]
fn graph_adapter_and_profile_references_fail_during_preparation() {
    let artifacts = tempfile::tempdir().unwrap();
    let artifact_dir = artifacts.path().join("preparation-failed");
    let request = json!({
        "protocol_version": 2,
        "operation": "execute",
        "run": {
            "benchmark_id": "online-v2-invalid-graph",
            "artifact_dir": artifact_dir,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                "endpoint": {
                    "type": "chat",
                    "urls": ["http://127.0.0.1:1"],
                    "streaming": true,
                    "wait_for_model_timeout": 0.0,
                    "wait_for_model_interval": 5.0,
                    "wait_for_model_mode": "inference"
                },
                "datasets": [{"options": {},
                    "type": "file",
                    "format": "dag_jsonl",
                    "sampling": "sequential",
                    "records": [{
                        "session_id": "root",
                        "turns": [{
                            "messages": [{"role": "user", "content": "root"}],
                            "endpoint": "missing-profile",
                            "max_tokens": 1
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
    });
    let output = run_child(request, &[]);
    assert!(!output.status.success(), "{output:?}");
    // stdout is the duplex event stream: `run_started` first, then the
    // terminal envelope. Select the `run_terminal` line rather than parsing
    // the whole stream as one JSON value.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let terminal: Value = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|event| event["event"] == "run_terminal")
        .expect("stdout carries a run_terminal event");
    assert_eq!(terminal["stage"], "preparation");
    assert!(
        terminal["errors"][0]["message"]
            .as_str()
            .unwrap()
            .contains("missing-profile")
    );
    // Execution pins the output root before dataset preparation, even when
    // preparation refuses the run. No successful native report may be published.
    assert!(artifact_dir.is_dir());
    assert!(!artifact_dir.join("aiperf-v2.json").exists());
}

async fn model_metadata() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "application/json")],
        format!(r#"{{"sha":"{COMMIT}"}}"#),
    )
}

async fn tokenizer_json() -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "application/json")], TOKENIZER_JSON)
}

async fn tokenizer_config() -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "application/json")], "{}")
}

async fn chat() -> impl IntoResponse {
    let body = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\n",
        "data: [DONE]\n\n",
    );
    ([(header::CONTENT_TYPE, "text/event-stream")], body)
}

async fn content_server_chat(Json(payload): Json<Value>) -> impl IntoResponse {
    let image_url = payload["messages"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|message| message["content"].as_array().into_iter().flatten())
        .find(|content| content["type"] == "image_url")
        .and_then(|content| content["image_url"]["url"].as_str())
        .expect("chat request contains one image URL");
    assert!(
        image_url.starts_with("http://127.0.0.1:"),
        "synthetic image was not externalized: {image_url}"
    );
    let parsed = Url::parse(image_url).unwrap();
    let address = format!(
        "{}:{}",
        parsed.host_str().unwrap(),
        parsed.port_or_known_default().unwrap()
    );
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(
            format!(
                "GET {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
                parsed.path(),
                parsed.host_str().unwrap()
            )
            .as_bytes(),
        )
        .await
        .unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).await.unwrap();
    assert!(response.starts_with(b"HTTP/1.1 200 OK"));
    let body = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|index| &response[index + 4..])
        .unwrap();
    assert!(body.starts_with(b"\x89PNG\r\n\x1a\n"));
    chat().await
}

async fn kserve_v1_predict(Json(payload): Json<Value>) -> impl IntoResponse {
    let text = payload["instances"][0]["text"].as_str().unwrap();
    assert!(!text.is_empty());
    Json(json!({"predictions": [{"output": "answer"}]}))
}

async fn vllm_generate(Json(payload): Json<Value>) -> impl IntoResponse {
    assert_eq!(payload["model"], "fixture-model");
    assert_eq!(payload["stream"], false);
    assert_eq!(payload["sampling_params"]["max_tokens"], 3);
    let token_ids = payload["token_ids"].as_array().unwrap();
    assert_eq!(token_ids.len(), 4);
    assert!(token_ids.iter().all(Value::is_u64));
    assert!(payload.get("prompt").is_none());
    assert!(payload.get("messages").is_none());
    Json(json!({
        "request_id": "server-request",
        "choices": [{
            "index": 0,
            "token_ids": [90, 91, 92],
            "finish_reason": "stop"
        }]
    }))
}

async fn sglang_generate(Json(payload): Json<Value>) -> impl IntoResponse {
    assert_eq!(payload["stream"], true);
    assert_eq!(payload["sampling_params"]["ignore_eos"], true);
    assert_eq!(payload["sampling_params"]["max_new_tokens"], 3);
    assert_eq!(payload["input_ids"].as_array().map(Vec::len), Some(4));
    assert!(payload.get("model").is_none());
    let body = concat!(
        "data: {\"model\":\"fixture-sglang\",\"output_ids\":[90],\"meta_info\":{\"id\":\"request-1\",\"prompt_tokens\":4,\"completion_tokens\":1}}\n\n",
        "data: {\"model\":\"fixture-sglang\",\"output_ids\":[90,91],\"meta_info\":{\"id\":\"request-1\",\"prompt_tokens\":4,\"completion_tokens\":2}}\n\n",
        "data: {\"model\":\"fixture-sglang\",\"output_ids\":[90,91,92],\"meta_info\":{\"id\":\"request-1\",\"prompt_tokens\":4,\"completion_tokens\":3,\"finish_reason\":\"stop\"}}\n\n",
        "data: [DONE]\n\n"
    );
    ([(header::CONTENT_TYPE, "text/event-stream")], body)
}

async fn sglang_generate_incremental(Json(payload): Json<Value>) -> impl IntoResponse {
    assert_eq!(payload["stream"], true);
    assert_eq!(payload["sampling_params"]["max_new_tokens"], 3);
    let body = concat!(
        "data: {\"output_ids\":[90],\"meta_info\":{\"prompt_tokens\":4,\"completion_tokens\":1}}\n\n",
        "data: {\"output_ids\":[91],\"meta_info\":{\"prompt_tokens\":4,\"completion_tokens\":2}}\n\n",
        "data: {\"output_ids\":[92],\"meta_info\":{\"prompt_tokens\":4,\"completion_tokens\":3,\"finish_reason\":\"stop\"}}\n\n",
        "data: [DONE]\n\n"
    );
    ([(header::CONTENT_TYPE, "text/event-stream")], body)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_readiness_uses_oracle_paths_without_changing_benchmark_dispatch() {
    use std::sync::{Arc, Mutex};

    for (path, base_suffix, readiness_uri, benchmark_uri) in [
        (None, "", "/v1/chat/completions", "/v1/chat/completions"),
        (Some("/q8-custom"), "", "/q8-custom", "/q8-custom"),
        (
            Some("/q8-custom"),
            "/proxy/?tenant=blue",
            "/proxy/q8-custom?tenant=blue",
            "/proxy/q8-custom?tenant=blue",
        ),
        (Some("/q8-custom/"), "", "/q8-custom/", "/q8-custom"),
        (
            Some("/models/{model_name}/chat"),
            "",
            "/models/%7Bmodel_name%7D/chat",
            "/models/fixture-model/chat",
        ),
    ] {
        for mode in ["inference", "both"] {
            let requests = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
            let chat_requests = requests.clone();
            let models_requests = requests.clone();
            let models_route = if base_suffix.is_empty() {
                "/v1/models"
            } else {
                "/proxy/v1/models"
            };
            let models_uri = if base_suffix.is_empty() {
                "/v1/models"
            } else {
                "/proxy/v1/models?tenant=blue"
            };
            // Accept every POST so the captured targets, rather than route
            // existence, distinguish readiness from benchmark construction.
            let app = Router::new()
                .route(
                    models_route,
                    get(move |uri: axum::http::Uri| {
                        let requests = models_requests.clone();
                        async move {
                            requests
                                .lock()
                                .unwrap()
                                .push((uri.to_string(), Value::Null));
                            Json(json!({"data": [{"id": "fixture-model"}]}))
                        }
                    }),
                )
                .fallback_service(post(
                    move |uri: axum::http::Uri, Json(payload): Json<Value>| {
                        let requests = chat_requests.clone();
                        async move {
                            requests.lock().unwrap().push((uri.to_string(), payload));
                            chat().await
                        }
                    },
                ));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let artifacts = tempfile::tempdir().unwrap();
            let artifact_dir = artifacts.path().join("chat-readiness");
            let mut request = json!({
                "protocol_version": 2,
                "operation": "execute",
                "run": {
                    "benchmark_id": "chat-readiness-route",
                    "artifact_dir": artifact_dir,
                    "random_seed": 9,
                    "cfg": {
                        "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                        "endpoint": {
                            "type": "chat", "urls": [format!("http://{address}{base_suffix}")],
                            "streaming": true, "wait_for_model_timeout": 5.0,
                            "wait_for_model_interval": 0.01, "wait_for_model_mode": mode
                        },
                        "datasets": [{"turn_delay_ratio": 1.0,
                            "type": "synthetic", "entries": 1, "sampling": "sequential",
                            "prompts": {"batch_size": 1, "random_corpus_style": "vllm", "isl": {"value": 4.0}, "osl": {"value": 1.0}}
                        }],
                        "tokenizer": {
                            "name": "cl100k_base", "revision": "main",
                            "trust_remote_code": false, "apply_chat_template": false
                        },
                        "phases": [{
                            "type": "concurrency", "name": "profiling",
                            "exclude_from_results": false, "requests": 1, "concurrency": 1
                        }],
                        "transport": {"type": "http"}, "runtime": {"workers": 1}
                    }
                }
            });
            if let Some(path) = path {
                request["run"]["cfg"]["endpoint"]["path"] = json!(path);
            }
            let output = tokio::task::spawn_blocking(move || run_child(request, &[]))
                .await
                .unwrap();
            server.abort();
            assert!(
                output.status.success(),
                "path={path:?} mode={mode} stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            let requests = requests.lock().unwrap();
            let mut expected_paths = Vec::new();
            if mode == "both" {
                expected_paths.push(models_uri);
            }
            expected_paths.extend([readiness_uri, benchmark_uri]);
            assert_eq!(
                requests
                    .iter()
                    .map(|(path, _)| path.as_str())
                    .collect::<Vec<_>>(),
                expected_paths,
                "path={path:?} mode={mode}: captured HTTP requests={requests:?}"
            );
            let inference = &requests[requests.len() - 2].1;
            assert_eq!(
                inference,
                &json!({
                    "messages": [{"role": "user", "content": "Lo"}],
                    "max_tokens": 1, "model": "fixture-model"
                })
            );
            assert_eq!(requests.last().unwrap().1["stream"], true);
            let report: Value = serde_json::from_slice(
                &std::fs::read(artifact_dir.join("aiperf-v2.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(
                report["metrics"]["request_count"]["series"][0]["stats"]["total"],
                1.0
            );
        }
    }
}

async fn assert_openai_readiness_wire(endpoint: &str, default_path: &str, probe: Value) {
    use std::sync::{Arc, Mutex};

    for (path, base_suffix, readiness_uri, benchmark_uri) in [
        (None, "", default_path, default_path),
        (
            Some("/models/{model_name}/custom/"),
            "/proxy/?tenant=blue",
            "/proxy/models/%7Bmodel_name%7D/custom/?tenant=blue",
            "/proxy/models/fixture-model/custom?tenant=blue",
        ),
    ] {
        for mode in ["inference", "models", "both"] {
            let requests = Arc::new(Mutex::new(Vec::<(String, Value, String)>::new()));
            let post_requests = requests.clone();
            let models_requests = requests.clone();
            let is_embeddings = endpoint == "embeddings";
            let models_route = if base_suffix.is_empty() {
                "/v1/models"
            } else {
                "/proxy/v1/models"
            };
            let models_uri = if base_suffix.is_empty() {
                "/v1/models"
            } else {
                "/proxy/v1/models?tenant=blue"
            };
            let app = Router::new()
                .route(
                    models_route,
                    get(move |uri: axum::http::Uri, headers: axum::http::HeaderMap| {
                        let requests = models_requests.clone();
                        async move {
                            requests.lock().unwrap().push((
                                uri.to_string(), Value::Null,
                                headers[header::AUTHORIZATION].to_str().unwrap().to_owned(),
                            ));
                            Json(json!({"data": [{"id": "fixture-model"}]}))
                        }
                    }),
                )
                .fallback_service(post(
                    move |uri: axum::http::Uri, headers: axum::http::HeaderMap, Json(payload): Json<Value>| {
                        let requests = post_requests.clone();
                        async move {
                            requests.lock().unwrap().push((
                                uri.to_string(), payload,
                                headers[header::AUTHORIZATION].to_str().unwrap().to_owned(),
                            ));
                            Json(if is_embeddings {
                                json!({"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}], "usage": {"prompt_tokens": 4, "total_tokens": 4}})
                            } else {
                                json!({"object": "text_completion", "choices": [{"text": "answer", "finish_reason": "stop"}], "usage": {"prompt_tokens": 4, "completion_tokens": 1}})
                            })
                        }
                    },
                ));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let artifacts = tempfile::tempdir().unwrap();
            let artifact_dir = artifacts.path().join("openai-readiness");
            let mut request = json!({
                "protocol_version": 2, "operation": "execute",
                "run": {
                    "benchmark_id": "openai-readiness-wire", "artifact_dir": artifact_dir, "random_seed": 9,
                    "cfg": {
                        "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                        "endpoint": {
                            "type": endpoint, "urls": [format!("http://{address}{base_suffix}")],
                            "streaming": false, "api_key": "wire-fixture-key",
                            "wait_for_model_timeout": 3.0, "wait_for_model_interval": 0.01,
                            "wait_for_model_mode": mode
                        },
                        "datasets": [{"turn_delay_ratio": 1.0,
                            "type": "synthetic", "entries": 1, "sampling": "sequential",
                            "prompts": {"batch_size": 1, "random_corpus_style": "vllm", "isl": {"value": 4.0}, "osl": {"value": 1.0}}
                        }],
                        "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
                        "phases": [{"type": "concurrency", "name": "profiling", "exclude_from_results": false, "requests": 1, "concurrency": 1}],
                        "transport": {"type": "http"}, "runtime": {"workers": 1}
                    }
                }
            });
            if let Some(path) = path {
                request["run"]["cfg"]["endpoint"]["path"] = json!(path);
            }
            let output = tokio::task::spawn_blocking(move || run_child(request, &[]))
                .await
                .unwrap();
            server.abort();
            let requests = requests.lock().unwrap();
            assert!(
                output.status.success(),
                "endpoint={endpoint} mode={mode} path={path:?} captured HTTP requests={requests:?} stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            let mut expected_paths = Vec::new();
            if mode != "inference" {
                expected_paths.push(models_uri);
            }
            if mode != "models" {
                expected_paths.push(readiness_uri);
            }
            expected_paths.push(benchmark_uri);
            assert_eq!(
                requests
                    .iter()
                    .map(|(uri, _, _)| uri.as_str())
                    .collect::<Vec<_>>(),
                expected_paths
            );
            assert!(
                requests
                    .iter()
                    .all(|(_, _, auth)| auth == "Bearer wire-fixture-key")
            );
            if mode != "models" {
                assert_eq!(&requests[requests.len() - 2].1, &probe);
            }
            let benchmark = &requests.last().unwrap().1;
            assert_eq!(benchmark["model"], "fixture-model");
            assert!(benchmark.get("messages").is_none());
            if is_embeddings {
                let input = benchmark
                    .get("input")
                    .and_then(Value::as_array)
                    .expect("benchmark embeddings input is a string array");
                assert!(!input.is_empty());
                assert!(input.iter().all(|value| {
                    value
                        .as_str()
                        .is_some_and(|text| !text.is_empty() && text != "Lo")
                }));
            } else {
                let prompt = benchmark
                    .get("prompt")
                    .and_then(Value::as_str)
                    .expect("benchmark completions prompt is a string");
                assert!(!prompt.is_empty());
                assert_ne!(prompt, "Lo");
            }
            let report: Value = serde_json::from_slice(
                &std::fs::read(artifact_dir.join("aiperf-v2.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(
                report["metrics"]["request_count"]["series"][0]["stats"]["total"],
                1.0
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_model_readiness_sends_dialect_probe_and_benchmark() {
    assert_openai_readiness_wire(
        "completions",
        "/v1/completions",
        json!({"prompt": "Lo", "max_tokens": 1, "model": "fixture-model"}),
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn embeddings_model_readiness_sends_dialect_probe_and_benchmark() {
    assert_openai_readiness_wire(
        "embeddings",
        "/v1/embeddings",
        json!({"input": "Lo", "model": "fixture-model"}),
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scheduled_pair_executes_kserve_v1_endpoint_only_through_v2() {
    let app = Router::new().route("/v1/models/fixture-model:predict", post(kserve_v1_predict));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    assert!(
        capabilities()["transport"].get("http").is_some(),
        "catalog must expose the HTTP transport"
    );
    let artifacts = tempfile::tempdir().unwrap();
    let artifact_dir = artifacts.path().join("kserve-v1-run");
    let request = json!({
        "protocol_version": 2,
        "operation": "execute",
        "run": {
            "benchmark_id": "online-v2-kserve-v1",
            "artifact_dir": artifact_dir,
            "random_seed": 9,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                "endpoint": {
                    "type": "kserve_v1_predict",
                    "urls": [format!("http://{address}")],
                    "streaming": false,
                    "wait_for_model_timeout": 0.0
                },
                "datasets": [{"turn_delay_ratio": 1.0,
                    "type": "synthetic",
                    "entries": 1,
                    "sampling": "sequential",
                    "prompts": {"batch_size": 1, "random_corpus_style": "vllm",
                        "isl": {"value": 4.0},
                        "osl": {"value": 1.0}
                    }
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
                    "requests": 1,
                    "concurrency": 1
                }],
                "transport": {"type": "http"},
                "runtime": {"workers": 1}
            }
        }
    });
    let output = tokio::task::spawn_blocking(move || run_child(request, &[]))
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    // stdout is the duplex event stream: `run_started` first, then the
    // terminal envelope. Select the `run_terminal` line rather than parsing
    // the whole stream as one JSON value.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let terminal: Value = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|event| event["event"] == "run_terminal")
        .expect("stdout carries a run_terminal event");
    assert_eq!(terminal["protocol_version"], 2);
    assert_eq!(terminal["success"], true);
    assert_eq!(terminal["run_metadata"]["transport"], "http");
    assert_eq!(terminal["run_metadata"]["workload"], "scheduled");
    let report: Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.join("aiperf-v2.json")).unwrap())
            .unwrap();
    assert_eq!(
        report["run"]["endpoint_profiles"],
        json!([{"profile_id": "default", "endpoint_id": "kserve_v1_predict"}])
    );
    assert_eq!(
        report["metrics"]["request_count"]["series"][0]["stats"]["total"], 1.0,
        "report={report}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scheduled_pair_executes_vllm_token_arrays_without_text_round_trip() {
    let app = Router::new().route("/inference/v1/generate", post(vllm_generate));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let descriptor = &capabilities()["endpoint"]["vllm_generate"]["metadata"];
    assert_eq!(descriptor["requires_raw_token_ids"], true);
    assert_eq!(descriptor["tokenizes_input"], false);
    assert_eq!(descriptor["produces_tokens"], true);

    let artifacts = tempfile::tempdir().unwrap();
    let artifact_dir = artifacts.path().join("vllm-generate-run");
    let request = json!({
        "protocol_version": 2,
        "operation": "execute",
        "run": {
            "benchmark_id": "online-v2-vllm-generate",
            "artifact_dir": artifact_dir,
            "random_seed": 19,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                "endpoint": {
                    "type": "vllm_generate",
                    "urls": [format!("http://{address}")],
                    "streaming": false,
                    "wait_for_model_timeout": 0.0
                },
                "datasets": [{"turn_delay_ratio": 1.0,
                    "type": "synthetic",
                    "entries": 1,
                    "sampling": "sequential",
                    "prompts": {"batch_size": 1, "random_corpus_style": "vllm",
                        "isl": {"value": 4.0},
                        "osl": {"value": 3.0}
                    }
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
                    "requests": 1,
                    "concurrency": 1
                }],
                "transport": {"type": "http"},
                "runtime": {"workers": 1}
            }
        }
    });
    let output = tokio::task::spawn_blocking(move || run_child(request, &[]))
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    // stdout is the duplex event stream: `run_started` first, then the
    // terminal envelope. Select the `run_terminal` line rather than parsing
    // the whole stream as one JSON value.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let terminal: Value = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|event| event["event"] == "run_terminal")
        .expect("stdout carries a run_terminal event");
    assert_eq!(terminal["success"], true);
    let report: Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.join("aiperf-v2.json")).unwrap())
            .unwrap();
    assert_eq!(
        report["run"]["endpoint_profiles"],
        json!([{"profile_id": "default", "endpoint_id": "vllm_generate"}])
    );
    assert_eq!(
        report["metrics"]["total_usage_prompt_tokens"]["series"][0]["stats"]["value"],
        4.0
    );
    assert_eq!(
        report["metrics"]["total_usage_completion_tokens"]["series"][0]["stats"]["value"],
        3.0
    );
    assert_eq!(
        report["metrics"]["total_isl"]["series"][0]["stats"]["value"], 4.0,
        "the authored token array must be the measured input length"
    );
    assert_eq!(
        report["metrics"]["total_output_tokens"]["series"][0]["stats"]["value"], 3.0,
        "non-text response IDs must emit one output-token observation per ID"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scheduled_pair_executes_sglang_token_stream_only_through_v2() {
    let app = Router::new().route("/generate", post(sglang_generate));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let descriptor = &capabilities()["endpoint"]["sglang_generate"]["metadata"];
    assert_eq!(descriptor["supports_streaming"], true);
    assert_eq!(descriptor["requires_raw_token_ids"], true);
    assert_eq!(descriptor["token_context_policy"], "cumulative_captured");
    let artifacts = tempfile::tempdir().unwrap();
    let artifact_dir = artifacts.path().join("sglang-generate-run");
    let request = json!({
        "protocol_version": 2, "operation": "execute",
        "run": {"benchmark_id": "online-v2-sglang-generate", "artifact_dir": artifact_dir,
            "random_seed": 20,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                "endpoint": {"type": "sglang_generate", "urls": [format!("http://{address}")], "streaming": true, "wait_for_model_timeout": 0.0},
                "datasets": [{"turn_delay_ratio": 1.0, "type": "synthetic", "entries": 1, "sampling": "sequential", "prompts": {"batch_size": 1, "random_corpus_style": "vllm", "isl": {"value": 4.0}, "osl": {"value": 3.0}}}],
                "tokenizer": {"name": "cl100k_base", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
                "phases": [{"type": "concurrency", "name": "profiling", "exclude_from_results": false, "requests": 1, "concurrency": 1}],
                "transport": {"type": "http"}, "runtime": {"workers": 1}
            }
        }
    });
    let output = tokio::task::spawn_blocking(move || run_child(request, &[]))
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.join("aiperf-v2.json")).unwrap())
            .unwrap();
    assert_eq!(
        report["metrics"]["total_isl"]["series"][0]["stats"]["value"],
        4.0
    );
    assert_eq!(
        report["metrics"]["total_output_tokens"]["series"][0]["stats"]["value"],
        3.0
    );
    assert_eq!(
        report["metrics"]["total_usage_prompt_tokens"]["series"][0]["stats"]["value"],
        4.0
    );
    assert_eq!(
        report["metrics"]["total_usage_completion_tokens"]["series"][0]["stats"]["value"],
        3.0
    );
    assert!(
        report["metrics"]["time_to_first_token"]
            .get("series")
            .is_some()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scheduled_pair_normalizes_incremental_sglang_token_stream() {
    let app = Router::new().route("/incremental", post(sglang_generate_incremental));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let artifacts = tempfile::tempdir().unwrap();
    let artifact_dir = artifacts.path().join("sglang-incremental-run");
    let request = json!({
        "protocol_version": 2, "operation": "execute",
        "run": {"benchmark_id": "online-v2-sglang-incremental", "artifact_dir": artifact_dir,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                "endpoint": {"type": "sglang_generate", "urls": [format!("http://{address}")], "path": "/incremental", "streaming": true, "wait_for_model_timeout": 0.0, "extra": {"stream_output_mode": "incremental"}},
                "datasets": [{"turn_delay_ratio": 1.0, "type": "synthetic", "entries": 1, "sampling": "sequential", "prompts": {"batch_size": 1, "random_corpus_style": "vllm", "isl": {"value": 4.0}, "osl": {"value": 3.0}}}],
                "tokenizer": {"name": "cl100k_base", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
                "phases": [{"type": "concurrency", "name": "profiling", "exclude_from_results": false, "requests": 1, "concurrency": 1}],
                "transport": {"type": "http"}, "runtime": {"workers": 1}
            }
        }
    });
    let output = tokio::task::spawn_blocking(move || run_child(request, &[]))
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.join("aiperf-v2.json")).unwrap())
            .unwrap();
    assert_eq!(
        report["metrics"]["total_output_tokens"]["series"][0]["stats"]["value"],
        3.0
    );
    assert_eq!(
        report["metrics"]["total_usage_completion_tokens"]["series"][0]["stats"]["value"],
        3.0
    );
}

#[test]
fn vllm_token_requirement_fails_during_dataset_preparation() {
    let artifacts = tempfile::tempdir().unwrap();
    let artifact_dir = artifacts.path().join("preparation-failed");
    let request = json!({
        "protocol_version": 2,
        "operation": "execute",
        "run": {
            "benchmark_id": "vllm-generate-invalid-dataset",
            "artifact_dir": artifact_dir,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                "endpoint": {
                    "type": "vllm_generate",
                    "urls": ["http://127.0.0.1:1"],
                    "streaming": false,
                    "wait_for_model_timeout": 0.0
                },
                "datasets": [{"options": {},
                    "type": "file",
                    "format": "single_turn",
                    "sampling": "sequential",
                    "records": [{"text": "this must not be tokenized on dispatch"}]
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
                    "requests": 1,
                    "concurrency": 1
                }],
                "transport": {"type": "http"},
                "runtime": {"workers": 1}
            }
        }
    });

    let output = run_child(request, &[]);
    assert!(!output.status.success(), "{output:?}");
    // stdout is the duplex event stream: `run_started` first, then the
    // terminal envelope. Select the `run_terminal` line rather than parsing
    // the whole stream as one JSON value.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let terminal: Value = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|event| event["event"] == "run_terminal")
        .expect("stdout carries a run_terminal event");
    assert_eq!(terminal["stage"], "preparation");
    assert!(
        terminal["errors"][0]["message"]
            .as_str()
            .unwrap()
            .contains("raw_token_ids")
    );
    // Execution pins the output root before dataset preparation, even when
    // preparation refuses the run. No successful native report may be published.
    assert!(artifact_dir.is_dir());
    assert!(!artifact_dir.join("aiperf-v2.json").exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scheduled_pair_serves_generated_image_urls_for_the_full_run_lifecycle() {
    let app = Router::new().route("/v1/chat/completions", post(content_server_chat));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let port_reservation = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let content_port = port_reservation.local_addr().unwrap().port();
    drop(port_reservation);
    let artifacts = tempfile::tempdir().unwrap();
    let artifact_dir = artifacts.path().join("content-server-run");
    let content_dir = artifacts.path().join("content");
    std::fs::create_dir(&content_dir).unwrap();
    let request = json!({
        "protocol_version": 2,
        "operation": "execute",
        "run": {
            "benchmark_id": "online-v2-content-server",
            "artifact_dir": artifact_dir,
            "random_seed": 9,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                "endpoint": {
                    "type": "chat",
                    "urls": [format!("http://{address}")],
                    "streaming": true,
                    "wait_for_model_timeout": 0.0
                },
                "content_server": {
                    "enabled": true,
                    "host": "127.0.0.1",
                    "port": content_port,
                    "content_dir": content_dir,
                    "max_tracked_records": 100
                },
                "datasets": [{"turn_delay_ratio": 1.0,
                    "type": "synthetic",
                    "entries": 1,
                    "sampling": "sequential",
                    "prompts": {"batch_size": 1, "random_corpus_style": "vllm",
                        "isl": {"value": 4.0},
                        "osl": {"value": 1.0}
                    },
                    "images": {
                        "batch_size": 1,
                        "width": {"value": 4.0},
                        "height": {"value": 3.0},
                        "format": "png",
                        "source": "noise",
                        "source_sampling": "random-with-replacement"
                    }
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
                    "requests": 1,
                    "concurrency": 1
                }],
                "transport": {"type": "http"},
                "runtime": {"workers": 1}
            }
        }
    });
    let output = tokio::task::spawn_blocking(move || run_child(request, &[]))
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    // stdout is the duplex event stream: `run_started` first, then the
    // terminal envelope. Select the `run_terminal` line rather than parsing
    // the whole stream as one JSON value.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let terminal: Value = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|event| event["event"] == "run_terminal")
        .expect("stdout carries a run_terminal event");
    assert_eq!(terminal["success"], true);
    let image_path = content_dir.join("images/img_000001.png");
    assert!(
        std::fs::read(image_path)
            .unwrap()
            .starts_with(b"\x89PNG\r\n\x1a\n")
    );

    let released = tokio::net::TcpListener::bind(("127.0.0.1", content_port))
        .await
        .expect("content-server listener is released when the run exits");
    drop(released);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_pair_executes_direct_dag_with_remote_tokenizer_over_stdio() {
    let app = Router::new()
        .route(
            "/api/models/fixture/model/revision/locked",
            get(model_metadata),
        )
        .route(
            &format!("/fixture/model/resolve/{COMMIT}/tokenizer.json"),
            get(tokenizer_json),
        )
        .route(
            &format!("/fixture/model/resolve/{COMMIT}/tokenizer_config.json"),
            get(tokenizer_config),
        )
        .route("/v1/chat/completions", post(chat));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    assert!(
        capabilities()["transport"].get("http").is_some(),
        "catalog must expose the HTTP transport"
    );
    let artifacts = tempfile::tempdir().unwrap();
    let artifact_dir = artifacts.path().join("graph-run");
    let cache = artifacts.path().join("cache");
    let endpoint = format!("http://{address}");
    let request = json!({
        "protocol_version": 2,
        "operation": "execute",
        "run": {
            "benchmark_id": "online-v2-graph",
            "artifact_dir": artifact_dir,
            "random_seed": 7,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                "endpoint": {
                    "type": "chat",
                    "urls": [endpoint],
                    "streaming": true,
                    "use_server_token_count": true,
                    "wait_for_model_timeout": 0.0,
                    "wait_for_model_interval": 5.0,
                    "wait_for_model_mode": "inference"
                },
                "endpoint_profiles": {
                    "judge": {
                        "type": "chat_completions",
                        "urls": [endpoint],
                        "streaming": true,
                        "use_server_token_count": true,
                        "wait_for_model_timeout": 0.0,
                        "wait_for_model_interval": 5.0,
                        "wait_for_model_mode": "inference"
                    }
                },
                "datasets": [{"options": {},
                    "type": "file",
                    "format": "dag_jsonl",
                    "sampling": "sequential",
                    "records": [{
                        "session_id": "root",
                        "turns": [{
                            "messages": [{"role": "user", "content": "root"}],
                            "max_tokens": 1
                        }]
                    }]
                }],
                "tokenizer": {
                    "name": "fixture/model",
                    "revision": "locked",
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
    });
    let output = tokio::task::spawn_blocking(move || {
        run_child(
            request,
            &[
                ("HF_ENDPOINT", endpoint.as_str()),
                ("AIPERF_CACHE_DIR", cache.to_str().unwrap()),
            ],
        )
    })
    .await
    .unwrap();
    assert!(
        output.status.success(),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    // stdout is the duplex event stream: `run_started` first, then the
    // terminal envelope. Select the `run_terminal` line rather than parsing
    // the whole stream as one JSON value.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let terminal: Value = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|event| event["event"] == "run_terminal")
        .expect("stdout carries a run_terminal event");
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["success"], true);
    assert_eq!(terminal["run_metadata"]["transport"], "http");
    assert_eq!(terminal["run_metadata"]["workload"], "graph");
    let report: Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.join("aiperf-v2.json")).unwrap())
            .unwrap();
    assert_eq!(report["run"]["transport"], "http");
    assert_eq!(report["run"]["workload"], "graph");
    assert_eq!(report["run"]["extensions"], json!([]));
    assert_eq!(
        report["run"]["endpoint_profiles"],
        json!([
            {"profile_id": "default", "endpoint_id": "chat"},
            {"profile_id": "judge", "endpoint_id": "chat"}
        ])
    );
    assert_eq!(report["run"]["mode"], "graph");
    assert_eq!(
        report["metrics"]["request_count"]["series"][0]["stats"]["total"],
        1.0
    );
}
