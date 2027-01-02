// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use common::*;

use std::io::{Read, Write};
use std::process::{Command, Stdio};

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::tokenizers::TiktokenTokenizer;
use serde_json::{Value, json};

/// Non-SSE response JSON is stored verbatim in `responses[].text`.
fn non_streaming_body(record: &Value) -> Option<Value> {
    let responses = record.get("responses").and_then(Value::as_array)?;
    for resp in responses {
        if let Some(text) = resp.get("text").and_then(Value::as_str)
            && let Ok(body) = serde_json::from_str::<Value>(text)
        {
            return Some(body);
        }
    }
    None
}

/// Independently derive client ISL from each raw request the native binary
/// actually sent, then join it to the processed record by request UUID.
fn assert_ollama_isl_matches_sent_bodies(result: &RunResult, endpoint_type: &str) {
    let tokenizer = TiktokenTokenizer::builtin();
    let raw = result.artifacts.raw_records();
    let processed = result.artifacts.jsonl();
    let raw_by_id = records_by_request_id(&raw, "Ollama raw");
    let processed_by_id = records_by_request_id(&processed, "Ollama processed");
    assert!(raw_by_id.keys().eq(processed_by_id.keys()));
    assert!(!raw_by_id.is_empty());

    for (id, raw) in &raw_by_id {
        let payload = &raw["payload"];
        let mut texts = Vec::new();
        match endpoint_type {
            "ollama_generate" => {
                if let Some(system) = payload["system"].as_str().filter(|text| !text.is_empty()) {
                    texts.push(system);
                }
                texts.push(payload["prompt"].as_str().expect("Generate prompt"));
            }
            "ollama_chat" => {
                for message in payload["messages"].as_array().expect("Chat messages") {
                    texts.push(message["content"].as_str().expect("Chat content"));
                }
            }
            _ => panic!("unexpected Ollama endpoint {endpoint_type}"),
        }
        let expected = tokenizer
            .count(&texts.join(" "))
            .expect("tokenize sent body");
        assert!(expected > 0);
        let actual = processed_by_id[id]["metrics"]["input_sequence_length"]["value"]
            .as_f64()
            .unwrap_or_else(|| panic!("missing client ISL for {id}: {}", processed_by_id[id]));
        assert_eq!(actual, expected as f64, "wrong client ISL for {id}: {raw}");
    }
}

async fn run_native_ollama_embedding(
    h: &AIPerfHarness,
    endpoint_type: &str,
    endpoint_extra: Value,
) -> ArtifactReader {
    let request = json!({
        "protocol_version": 2,
        "run": {
            "benchmark_id": format!("e2e-{endpoint_type}"),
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
                "models": {"strategy": "round_robin", "items": [{"name": "nomic-embed-text"}]},
                "endpoint": {
                    "type": endpoint_type,
                    "url_strategy": "round_robin",
                    "urls": [h.mock.url.clone()],
                    "streaming": false,
                    "use_legacy_max_tokens": false,
                    "use_server_token_count": true,
                    "per_chunk_usage": false,
                    "timeout_seconds": 21600.0,
                    "connection_reuse": "pooled",
                    "ssl_verify": true,
                    "connection_limit": 2500,
                    "keepalive_timeout": 300.0,
                    "download_video_content": false,
                    "polling_interval_seconds": 0.1,
                    "extra": endpoint_extra,
                    "headers": {},
                    "http2": false,
                    "wait_for_model_timeout": 0.0,
                    "wait_for_model_interval": 5.0,
                    "wait_for_model_mode": "inference",
                    "proxy_from_env": false
                },
                "datasets": [{"prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm"}, "sampling": "sequential", "turn_delay_ratio": 1.0, "type": "synthetic", "entries": 2}],
                "tokenizer": {
                    "name": "cl100k_base",
                    "revision": "main",
                    "trust_remote_code": false,
                    "apply_chat_template": false
                },
                "phases": [{
                    "type": "concurrency",
                    "kind": "profiling",
                    "name": "profiling",
                    "exclude_from_results": false,
                    "seamless": false,
                    "requests": 2,
                    "concurrency": 1
                }],
                "artifacts": {
                    "trace": false,
                    "inputs_path": "inputs.json",
                    "records_path": "profile_export.jsonl",
                    "raw_path": "profile_export_raw.jsonl"
                },
                "transport": {"type": "http"},
                "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"},
                "metrics": {"slos": {}, "steady_state": {"enabled": false}},
                "export": {
                    "visibility": {"dev_mode": false, "show_internal_metrics": false, "show_experimental_metrics": false},
                    "genai_perf": {"enabled": false, "json": false, "csv": false},
                    "console_txt": {
                        "enabled": false,
                        "width": 140,
                        "title": "AIPerf",
                        "metrics": {},
                        "model_names": [],
                        "usage_diff_threshold_pct": 10.0,
                        "osl_mismatch_threshold_pct": 5.0,
                        "osl_mismatch_max_tokens": 50.0
                    },
                    "server_metrics": {"json": false, "csv": false},
                    "plugin_exporters": []
                },
                "gpu_telemetry": {
                    "enabled": false,
                    "collector": "dcgm",
                    "mode": "summary",
                    "metrics_file": null,
                    "urls": []
                },
                "server_metrics": {
                    "enabled": false,
                    "formats": ["json"],
                    "urls": [],
                    "discovery": {"mode": "auto", "namespace": null, "label_selector": null}
                },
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
    });
    let mut child = Command::new(exec_binary())
        .arg("--execute-v2")
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn aiperf execute");
    // `--execute-v2` uses one duplex JSONL channel: EOF means the frontend
    // disconnected and requests cooperative cancellation. Keep the control
    // side open until the terminal event, exactly as the native profile parent
    // does, while draining both output pipes to avoid a child-pipe deadlock.
    let mut stdin = child.stdin.take().expect("aiperf stdin");
    let mut request_wire = serde_json::to_vec(&request).unwrap();
    request_wire.push(b'\n');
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
    assert!(
        status.success(),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&stdout),
        String::from_utf8_lossy(&stderr)
    );
    let terminal = String::from_utf8_lossy(&stdout)
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).expect("protocol-v2 event JSON"))
        .find(|event| event["event"] == "run_terminal")
        .expect("run_terminal event");
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["success"], true);
    ArtifactReader {
        dir: h.artifact_path().to_path_buf(),
    }
}

/// Token-native Generate returns integer `choices[].token_ids`.
#[tokio::test]
async fn vllm_generate_raw_records_carry_token_ids() {
    if cfg!(target_os = "macos") {
        return;
    }
    const ISL: usize = 64;
    const OSL: usize = 8;
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type vllm_generate \
         --request-count 6 --concurrency 2 --workers-max 1 \
         --synthetic-input-tokens-mean {ISL} --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "vllm_generate run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 6, "expected 6 raw records");
    for (i, rec) in records.iter().enumerate() {
        assert_eq!(
            rec.get("status").and_then(Value::as_u64),
            Some(200),
            "record {i}: status not 200\n{rec}"
        );
        let body = non_streaming_body(rec)
            .unwrap_or_else(|| panic!("record {i}: no parseable non-streaming body\n{rec}"));

        let token_ids = body
            .pointer("/choices/0/token_ids")
            .and_then(Value::as_array)
            .unwrap_or_else(|| panic!("record {i}: missing choices[0].token_ids\n{body}"));
        assert_eq!(
            token_ids.len(),
            OSL,
            "record {i}: OSL (token_ids count) {} != requested cap {OSL}",
            token_ids.len()
        );
        assert!(
            token_ids.iter().all(Value::is_u64),
            "record {i}: token_ids must be integers, got {token_ids:?}"
        );

        assert_eq!(
            body.pointer("/usage/prompt_tokens").and_then(Value::as_u64),
            Some(ISL as u64),
            "record {i}: usage.prompt_tokens != ISL {ISL}"
        );
        assert_eq!(
            body.pointer("/usage/completion_tokens")
                .and_then(Value::as_u64),
            Some(OSL as u64),
            "record {i}: usage.completion_tokens != OSL {OSL}"
        );
        assert_eq!(
            body.get("model").and_then(Value::as_str),
            Some("gpt-4"),
            "record {i}: model mismatch"
        );
    }
}

#[tokio::test]
async fn sglang_generate_raw_records_carry_cumulative_token_stream() {
    if cfg!(target_os = "macos") {
        return;
    }
    const ISL: usize = 16;
    const OSL: usize = 4;
    const TTFT_MS: f64 = 100.0;
    const ITL_MS: f64 = 10.0;
    let h = AIPerfHarness::new_with(tuned_mock_config(TTFT_MS, ITL_MS)).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type sglang_generate \
         --endpoint-path /sglang/generate --streaming \
         --request-count 2 --concurrency 1 --workers-max 1 \
         --synthetic-input-tokens-mean {ISL} --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "sglang_generate run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 2);
    for record in records {
        assert_eq!(record.get("status").and_then(Value::as_u64), Some(200));
        assert_eq!(
            record["payload"]["input_ids"].as_array().map(Vec::len),
            Some(ISL)
        );
        assert_eq!(
            record["payload"]["sampling_params"]["max_new_tokens"].as_u64(),
            Some(OSL as u64)
        );
        let frames: Vec<(i64, Value)> = record["responses"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|response| {
                let perf_ns = response.get("perf_ns")?.as_i64()?;
                let frame = response["packets"][0]["value"].as_str()?;
                serde_json::from_str(frame)
                    .ok()
                    .map(|frame| (perf_ns, frame))
            })
            .collect();
        let output_lengths: Vec<usize> = frames
            .iter()
            .filter_map(|(_, frame)| frame["output_ids"].as_array().map(Vec::len))
            .collect();
        assert_eq!(output_lengths, (1..=OSL).collect::<Vec<_>>());
        assert!(frames.iter().all(|(_, frame)| {
            frame.get("model").and_then(Value::as_str) == Some("mock-sglang")
                && frame
                    .pointer("/meta_info/prompt_tokens")
                    .and_then(Value::as_u64)
                    == Some(ISL as u64)
        }));
        let final_frame = frames.last().map(|(_, frame)| frame).unwrap();
        assert_eq!(
            final_frame
                .pointer("/meta_info/completion_tokens")
                .and_then(Value::as_u64),
            Some(OSL as u64)
        );
        assert_eq!(
            final_frame
                .pointer("/meta_info/finish_reason")
                .and_then(Value::as_str),
            Some("length")
        );

        let first_perf = frames.first().map(|(perf_ns, _)| *perf_ns).unwrap();
        let start_perf = record["start_perf_ns"].as_i64().unwrap();
        let ttft_ms = (first_perf - start_perf) as f64 / 1e6;
        if ttft_ms >= TTFT_MS / 4.0 {
            assert!(
                (ttft_ms - TTFT_MS).abs() <= 50.0,
                "TTFT {ttft_ms:.2}ms did not match tuned mock"
            );
            let mean_itl_ms = frames
                .windows(2)
                .map(|pair| (pair[1].0 - pair[0].0) as f64 / 1e6)
                .sum::<f64>()
                / (OSL - 1) as f64;
            assert!(
                (mean_itl_ms - ITL_MS).abs() <= 4.0,
                "ITL {mean_itl_ms:.2}ms did not match tuned mock"
            );
            let latency_ms = (record["metadata"]["request_end_monotonic_ns"]
                .as_i64()
                .unwrap()
                - record["metadata"]["request_start_monotonic_ns"]
                    .as_i64()
                    .unwrap()) as f64
                / 1e6;
            assert!(
                (latency_ms - (TTFT_MS + (OSL - 1) as f64 * ITL_MS)).abs() <= 62.0,
                "request latency {latency_ms:.2}ms did not match tuned mock"
            );
        }
    }
}

#[tokio::test]
async fn ollama_generate_raw_records_carry_streamed_text_and_final_usage() {
    if cfg!(target_os = "macos") {
        return;
    }
    const ISL: usize = 16;
    const OSL: usize = 4;
    const TTFT_MS: f64 = 100.0;
    const ITL_MS: f64 = 10.0;
    let h = AIPerfHarness::new_with(tuned_mock_config(TTFT_MS, ITL_MS)).await;
    let r = h.run(&format!(
        "--model llama3.2 --url {} --endpoint-type ollama_generate \
         --endpoint-path /api/generate --streaming \
         --request-count 2 --concurrency 1 --workers-max 1 \
         --synthetic-input-tokens-mean {ISL} --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --export-level raw --ui simple --tokenizer builtin",
        h.mock.url
    ));
    assert!(
        r.success(),
        "ollama_generate run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 2);
    for record in &records {
        assert_eq!(record.get("status").and_then(Value::as_u64), Some(200));
        let frames: Vec<Value> = record["responses"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|response| {
                let frame = response["packets"][0]["value"].as_str()?;
                serde_json::from_str(frame).ok()
            })
            .collect();
        assert!(
            frames.len() > 1,
            "expected multiple NDJSON lines per request"
        );
        let final_frame = frames.last().unwrap();
        assert_eq!(final_frame["done"], true);
        assert!(final_frame["eval_count"].as_u64().unwrap() > 0);
        assert!(final_frame["prompt_eval_count"].as_u64().unwrap() > 0);
    }
    assert_ollama_isl_matches_sent_bodies(&r, "ollama_generate");
}

#[tokio::test]
async fn ollama_generate_non_streaming_returns_one_complete_response_object() {
    if cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model llama3.2 --url {} --endpoint-type ollama_generate \
         --endpoint-path /api/generate --streaming false \
         --request-count 1 --concurrency 1 --workers-max 1 \
         --synthetic-input-tokens-mean 16 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 4 --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "non-streaming ollama_generate run failed: {}",
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 1);
    let record = &records[0];
    let body = non_streaming_body(record)
        .unwrap_or_else(|| panic!("no parseable non-streaming body\n{record}"));
    assert_eq!(body["done"], true);
    assert!(body["eval_count"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn ollama_chat_raw_records_carry_streamed_text_and_final_usage() {
    if cfg!(target_os = "macos") {
        return;
    }
    const ISL: usize = 16;
    const OSL: usize = 4;
    const TTFT_MS: f64 = 100.0;
    const ITL_MS: f64 = 10.0;
    let h = AIPerfHarness::new_with(tuned_mock_config(TTFT_MS, ITL_MS)).await;
    let r = h.run(&format!(
        "--model llama3.2 --url {} --endpoint-type ollama_chat \
         --endpoint-path /api/chat --streaming \
         --request-count 2 --concurrency 1 --workers-max 1 \
         --synthetic-input-tokens-mean {ISL} --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --export-level raw --ui simple --tokenizer builtin",
        h.mock.url
    ));
    assert!(
        r.success(),
        "ollama_chat run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 2);
    for record in &records {
        assert_eq!(record.get("status").and_then(Value::as_u64), Some(200));
        let frames: Vec<Value> = record["responses"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|response| {
                let frame = response["packets"][0]["value"].as_str()?;
                serde_json::from_str(frame).ok()
            })
            .collect();
        assert!(
            frames.len() > 1,
            "expected multiple NDJSON lines per request"
        );
        let final_frame = frames.last().unwrap();
        assert_eq!(final_frame["done"], true);
        assert_eq!(final_frame["message"]["role"], "assistant");
        assert!(final_frame["eval_count"].as_u64().unwrap() > 0);
        assert!(final_frame["prompt_eval_count"].as_u64().unwrap() > 0);
    }
    assert_ollama_isl_matches_sent_bodies(&r, "ollama_chat");
}

#[tokio::test]
async fn ollama_chat_non_streaming_returns_one_complete_response_object() {
    if cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model llama3.2 --url {} --endpoint-type ollama_chat \
         --endpoint-path /api/chat --streaming false \
         --request-count 1 --concurrency 1 --workers-max 1 \
         --synthetic-input-tokens-mean 16 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 4 --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "non-streaming ollama_chat run failed: {}",
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 1);
    let record = &records[0];
    let body = non_streaming_body(record)
        .unwrap_or_else(|| panic!("no parseable non-streaming body\n{record}"));
    assert_eq!(body["done"], true);
    assert!(!body["message"]["content"].as_str().unwrap().is_empty());
    assert!(body["eval_count"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn ollama_raw_metrics_use_final_extra_body_inputs() {
    if cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new().await;
    for (endpoint_type, endpoint_path, extra) in [
        (
            "ollama_generate",
            "/api/generate",
            r#"{"prompt":"final generate prompt","system":"final system","messages":[{"role":"user","content":"wrong messages field"}],"images":["valid",7]}"#,
        ),
        (
            "ollama_chat",
            "/api/chat",
            r#"{"messages":[{"role":"system","content":"final system"},{"role":"user","content":"final chat prompt","images":["valid",7]}],"input":[{"role":"user","content":"wrong input field"}]}"#,
        ),
    ] {
        let r = h.run(&format!(
            "--model llama3.2 --url {} --endpoint-type {endpoint_type} \
             --endpoint-path {endpoint_path} --streaming false \
             --request-count 1 --concurrency 1 --workers-max 1 \
             --synthetic-input-tokens-mean 16 --synthetic-input-tokens-stddev 0 \
             --output-tokens-mean 4 --output-tokens-stddev 0 \
             --extra-inputs '{extra}' --export-level raw --ui simple --tokenizer builtin",
            h.mock.url
        ));
        assert!(
            r.success(),
            "overridden {endpoint_type} run failed: {}",
            r.stderr
        );
        assert_ollama_isl_matches_sent_bodies(&r, endpoint_type);
        for record in r.artifacts.jsonl() {
            assert!(
                record["metrics"].get("num_images").is_none(),
                "malformed native images emitted an exact count: {record}"
            );
        }
    }
}

#[tokio::test]
async fn ollama_embed_raw_records_carry_embedding_batches() {
    if cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new().await;
    let artifacts = run_native_ollama_embedding(&h, "ollama_embed", json!({})).await;
    let records = artifacts.raw_records();
    assert_eq!(records.len(), 2);
    for (index, record) in records.iter().enumerate() {
        assert_eq!(record.get("status").and_then(Value::as_u64), Some(200));
        assert_eq!(
            record["payload"]["input"].as_array().map(Vec::len),
            Some(1),
            "record {index}: modern request must use its input batch wire"
        );
        let body = non_streaming_body(record)
            .unwrap_or_else(|| panic!("record {index}: no parseable response body\n{record}"));
        let embeddings = body["embeddings"]
            .as_array()
            .unwrap_or_else(|| panic!("record {index}: missing embeddings output\n{body}"));
        assert_eq!(embeddings.len(), 1);
        assert_eq!(embeddings[0].as_array().map(Vec::len), Some(768));
    }
}

#[tokio::test]
async fn ollama_embed_raw_records_use_the_final_overridden_input() {
    if cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new().await;
    let artifacts =
        run_native_ollama_embedding(&h, "ollama_embed", json!({"input": "hello"})).await;
    let raw_records = artifacts.raw_records();
    assert_eq!(raw_records.len(), 2);
    for (index, record) in raw_records.iter().enumerate() {
        assert_eq!(record["payload"]["input"], "hello", "record {index}");
    }
}

#[tokio::test]
async fn ollama_embeddings_raw_records_carry_one_legacy_embedding() {
    if cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new().await;
    let artifacts = run_native_ollama_embedding(&h, "ollama_embeddings", json!({})).await;
    let records = artifacts.raw_records();
    assert_eq!(records.len(), 2);
    for (index, record) in records.iter().enumerate() {
        assert_eq!(record.get("status").and_then(Value::as_u64), Some(200));
        assert!(
            record["payload"]["prompt"].is_string(),
            "record {index}: an Ollama embeddings request must use its prompt wire"
        );
        let body = non_streaming_body(record)
            .unwrap_or_else(|| panic!("record {index}: no parseable response body\n{record}"));
        assert_eq!(body["embedding"].as_array().map(Vec::len), Some(768));
    }
}

#[tokio::test]
async fn sglang_generate_replays_captured_token_ids_on_the_second_turn() {
    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "sglang_two_turn.jsonl",
        &[serde_json::json!({
            "session_id": "sglang-replay",
            "turns": [
                {"raw_token_ids": [11, 12]},
                {"raw_token_ids": [21]}
            ]
        })],
    )
    .display()
    .to_string();
    let result = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type sglang_generate \
             --endpoint-path /sglang/generate --streaming --input-file {input} \
             --custom-dataset-type multi_turn --num-conversations 1 --concurrency 1 \
             --output-tokens-mean 2 --output-tokens-stddev 0 --export-level raw \
             --ui simple --tokenizer builtin",
            h.mock.url
        ),
        300,
    );
    assert!(result.success(), "SGLang replay failed: {}", result.stderr);
    let mut records = result.artifacts.raw_records();
    records.sort_by_key(|record| record["metadata"]["turn_index"].as_u64());
    assert_eq!(records.len(), 2);
    assert_eq!(
        records[0]["payload"]["input_ids"],
        serde_json::json!([11, 12])
    );
    assert_eq!(
        records[1]["payload"]["input_ids"],
        serde_json::json!([11, 12, 11, 12, 21])
    );
}

/// `kserve_chat` routes `/openai/v1/chat/completions` through chat SSE.
#[tokio::test]
async fn openai_v1_chat_alias_raw_timing_and_data() {
    if cfg!(target_os = "macos") {
        return;
    }
    const TTFT_MS: f64 = 100.0;
    const ITL_MS: f64 = 10.0;
    const OSL: usize = 8;

    let h = AIPerfHarness::new_with(tuned_mock_config(TTFT_MS, ITL_MS)).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type kserve_chat --streaming \
         --concurrency 2 --request-count 6 \
         --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "kserve_chat alias run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 6, "expected 6 raw records");
    if timing_fast_forwarded(&records, TTFT_MS) {
        return;
    }
    assert_raw_records_timing_and_data(
        &records,
        // TTFT error is one-sided: the mock's first-token delay is a 100ms sleep,
        // and a sleep only resolves to host scheduler wakeup granularity, so every
        // measured TTFT rounds UP, never down. Under full-suite load the overshoot
        // has been observed at +14ms and +22ms, and it has no load-independent
        // bound -- so the band is sized against what it must DETECT rather than
        // against the last observed sample. The regressions this guards are a
        // dropped or doubled first-token delay, each of which moves TTFT by
        // 100ms; 50ms separates those cleanly while absorbing scheduler noise.
        &TunedExpectations::new(TTFT_MS, ITL_MS, OSL)
            .model("gpt-4")
            .tol_ms(50.0, 4.0),
    );
}

/// Collect `(perf_ns, delta_text)` for every `response.output_text.delta` SSE
/// frame in one raw record.
fn responses_deltas(record: &Value) -> Vec<(i64, String)> {
    let mut out = Vec::new();
    let Some(responses) = record.get("responses").and_then(Value::as_array) else {
        return out;
    };
    for resp in responses {
        let perf_ns = resp.get("perf_ns").and_then(Value::as_i64).unwrap_or(0);
        let Some(packets) = resp.get("packets").and_then(Value::as_array) else {
            continue;
        };
        for packet in packets {
            if packet.get("name").and_then(Value::as_str) != Some("data") {
                continue;
            }
            let Some(raw) = packet.get("value").and_then(Value::as_str) else {
                continue;
            };
            let Ok(obj) = serde_json::from_str::<Value>(raw.trim()) else {
                continue;
            };
            if obj.get("type").and_then(Value::as_str) == Some("response.output_text.delta")
                && let Some(delta) = obj.get("delta").and_then(Value::as_str)
            {
                out.push((perf_ns, delta.to_string()));
            }
        }
    }
    out
}

/// Returns terminal `response.completed` output-token usage.
fn responses_completed_output_tokens(record: &Value) -> Option<u64> {
    let responses = record.get("responses").and_then(Value::as_array)?;
    for resp in responses {
        let packets = resp.get("packets").and_then(Value::as_array)?;
        for packet in packets {
            if packet.get("name").and_then(Value::as_str) != Some("data") {
                continue;
            }
            let Some(raw) = packet.get("value").and_then(Value::as_str) else {
                continue;
            };
            let Ok(obj) = serde_json::from_str::<Value>(raw.trim()) else {
                continue;
            };
            if obj.get("type").and_then(Value::as_str) == Some("response.completed")
                && let Some(tokens) = obj
                    .pointer("/response/usage/output_tokens")
                    .and_then(Value::as_u64)
            {
                return Some(tokens);
            }
        }
    }
    None
}

// Honor explicit coarse-host slack without accepting dropped or doubled delays.
// Half the tuned gap separates nominal timing from either gross regression.
fn responses_itl_tolerance_ms(itl_ms: f64, slack_ms: f64) -> f64 {
    (4.0 + slack_ms).min(itl_ms / 2.0)
}

#[test]
fn responses_itl_tolerance_preserves_gross_regression_detection() {
    assert_eq!(responses_itl_tolerance_ms(20.0, 0.0), 4.0);
    for slack in [0.0, 6.0, 100.0] {
        let tolerance = responses_itl_tolerance_ms(20.0, slack);
        assert!((0.0..20.0).contains(&tolerance));
        for observed in [0.0_f64, 8.0, 32.0, 40.0] {
            assert!((observed - 20.0).abs() > tolerance);
        }
    }
    assert_eq!(responses_itl_tolerance_ms(20.0, 6.0), 10.0);
}

/// Wire and captured metric anchors run in parallel; tuned host-clock bounds
/// additionally run in `make test-e2e-rust-timing-serial`.
#[tokio::test]
async fn responses_streaming_raw_records_carry_deltas_and_usage() {
    if cfg!(target_os = "macos") {
        return;
    }
    const TTFT_MS: f64 = 100.0;
    // Leave room for CI's declared 6ms slack while keeping dropped/doubled
    // gaps outside the half-target tolerance cap.
    const ITL_MS: f64 = 20.0;
    const OSL: usize = 8;

    let h = AIPerfHarness::new_with(tuned_mock_config(TTFT_MS, ITL_MS)).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type responses --streaming \
         --concurrency 2 --request-count 6 \
         --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "responses run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 6, "expected 6 raw records");

    let first_deltas = responses_deltas(&records[0]);
    let start_perf = records[0].get("start_perf_ns").and_then(Value::as_i64);
    let measured_ttft = match (start_perf, first_deltas.first()) {
        (Some(start), Some((perf, _))) => Some((perf - start) as f64 / 1e6),
        _ => None,
    };
    assert_raw_records_wire_consistent(&records, &r.artifacts.jsonl(), OSL, None);
    let check_timing = serial_timing_tier();
    if check_timing {
        assert!(
            measured_ttft.is_some_and(|t| t >= TTFT_MS / 4.0),
            "strict timing tier requires real timers, measured TTFT {measured_ttft:?}"
        );
    } else {
        eprintln!("wire/self-consistency tier; strict TTFT/ITL: make test-e2e-rust-timing-serial");
    }

    for (i, rec) in records.iter().enumerate() {
        assert_eq!(
            rec.get("status").and_then(Value::as_u64),
            Some(200),
            "record {i}: status not 200\n{rec}"
        );

        let deltas = responses_deltas(rec);
        assert_eq!(
            deltas.len(),
            OSL,
            "record {i}: {} output_text.delta frames != requested cap {OSL}",
            deltas.len()
        );
        assert!(
            deltas.iter().all(|(_, text)| !text.is_empty()),
            "record {i}: a delta frame carried empty text"
        );

        assert_eq!(
            responses_completed_output_tokens(rec),
            Some(OSL as u64),
            "record {i}: response.completed usage.output_tokens != {OSL}"
        );

        if !check_timing {
            continue;
        }

        let start = rec
            .get("start_perf_ns")
            .and_then(Value::as_i64)
            .expect("start_perf_ns");
        let ttft_ms = (deltas[0].0 - start) as f64 / 1e6;
        // One-sided: the mock's first-token sleep only resolves to host scheduler
        // wakeup granularity, so TTFT always overshoots, with no load-independent
        // bound. Sized against the regression it must detect (a dropped or doubled
        // 100ms delay), not against the last observed overshoot.
        assert!(
            (ttft_ms - TTFT_MS).abs() <= 50.0,
            "record {i}: TTFT {ttft_ms:.2}ms not within 50ms of tuned {TTFT_MS}ms"
        );

        let perfs: Vec<i64> = deltas.iter().map(|(p, _)| *p).collect();
        let gaps: Vec<f64> = perfs
            .windows(2)
            .map(|pair| (pair[1] - pair[0]) as f64 / 1e6)
            .collect();
        let mean_itl = gaps.iter().sum::<f64>() / gaps.len() as f64;
        let tolerance = responses_itl_tolerance_ms(ITL_MS, itl_slack_ms());
        assert!(
            (mean_itl - ITL_MS).abs() <= tolerance,
            "record {i}: mean ITL {mean_itl:.3}ms not within {tolerance}ms of tuned {ITL_MS}ms"
        );
    }
}

/// Valid vLLM reasoning is retained in the native parsed reasoning channel.
/// `outputs.json` `response_text` is the oracle's reasoning-then-content join,
/// with the reasoning channel also kept in the native `reasoning_text`.
#[tokio::test]
async fn responses_nonstreaming_reasoning_text_is_retained() {
    if cfg!(target_os = "macos") {
        return;
    }
    const REQUESTS: usize = 4;

    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model openai/gpt-oss-20b --url {} --endpoint-type responses \
         --concurrency 2 --request-count {REQUESTS} \
         --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 512 --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "non-streaming responses reasoning run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS, "expected {REQUESTS} raw records");
    for (i, rec) in records.iter().enumerate() {
        assert_eq!(
            rec.get("status").and_then(Value::as_u64),
            Some(200),
            "record {i}: status not 200\n{rec}"
        );
    }

    let outputs_path = r
        .artifacts
        .find_file("**/outputs.json")
        .expect("outputs.json exported at raw level");
    let outputs: Value = serde_json::from_slice(&std::fs::read(outputs_path).unwrap()).unwrap();
    let rows = outputs["data"].as_array().expect("outputs.data");
    assert_eq!(
        rows.len(),
        REQUESTS,
        "every record survives to outputs.json"
    );
    for (i, row) in rows.iter().enumerate() {
        let reasoning = row["reasoning_text"].as_str().unwrap_or("");
        assert!(
            !reasoning.is_empty(),
            "row {i}: reasoning_text must retain the reasoning_text content parts: {row}"
        );
        let response = row["response_text"].as_str().unwrap_or("");
        assert!(
            response.starts_with(reasoning) && response.len() > reasoning.len(),
            "row {i}: response_text must be reasoning followed by the visible answer: {row}"
        );
    }
}

/// A both-present reasoning item contributes its full reasoning, not its
/// summary, to native client-side reasoning and total output token accounting.
#[tokio::test]
async fn responses_nonstreaming_reasoning_content_excludes_summary_from_token_counts() {
    if cfg!(target_os = "macos") {
        return;
    }

    let cfg = MockServerConfig {
        fast: true,
        workers: 1,
        no_tokenizer: true,
        ..Default::default()
    };
    let mock = MockServer::start_with_router(cfg, |router, _| {
        router.route(
            "/reasoning-content-and-summary",
            axum::routing::post(|| async {
                axum::Json(json!({
                    "id": "resp-reasoning-content-and-summary",
                    "object": "response",
                    "status": "completed",
                    "model": "openai/gpt-oss-20b",
                    "output": [{
                        "type": "reasoning",
                        "content": [{"type": "reasoning_text", "text": "one two"}],
                        "summary": [{"type": "summary_text", "text": "three four five"}]
                    }],
                    "usage": {"input_tokens": 1, "output_tokens": 4, "total_tokens": 5}
                }))
            }),
        )
    });
    let h = AIPerfHarness {
        mock,
        artifact_dir: tempfile::TempDir::new().expect("create artifact tempdir"),
    };
    let r = h.run(&format!(
        "--model openai/gpt-oss-20b --url {} --endpoint /reasoning-content-and-summary \
         --endpoint-type responses --concurrency 1 --request-count 1 \
         --synthetic-input-tokens-mean 8 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 4 --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "both-present non-streaming responses run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let raw_records = r.artifacts.raw_records();
    assert_eq!(raw_records.len(), 1, "expected one raw record");
    let body = non_streaming_body(&raw_records[0]).expect("parseable non-streaming response");
    assert_eq!(
        body.pointer("/output/0/content/0/text")
            .and_then(Value::as_str),
        Some("one two")
    );
    assert_eq!(
        body.pointer("/output/0/summary/0/text")
            .and_then(Value::as_str),
        Some("three four five")
    );

    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 1, "expected one processed record");
    let record = &records[0];
    for metric in ["reasoning_token_count", "output_sequence_length"] {
        assert_eq!(
            record["metrics"][metric]["value"].as_f64(),
            Some(2.0),
            "{metric} must count reasoning_text only, not summary_text: {record}"
        );
    }
}
