// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end SGLang runtime.v1 gRPC runs against the mock frontend.
//!
//! The mock serves the same prost messages the native runner encodes and
//! decodes (`aiperf_core::grpc_protocols::sglang`, field-exact with upstream
//! `sgl-project/sglang` main), so this exercises the production path from CLI
//! config through endpoint lowering, the Tonic transport, stream reduction,
//! metrics, and raw artifact export. Interop against a real SGLang server is
//! the opt-in `test_sglang_runtime_v1_official` contract.

use crate::common;
use common::*;

use serde_json::json;

const REQUESTS: u32 = 4;
const OUTPUT_TOKENS: usize = 8;

fn config(grpc_url: &str, endpoint: &str, mode: &str, record: serde_json::Value) -> String {
    serde_yaml::to_string(&json!({
        "schemaVersion": "2.0",
        "benchmark": {
            "models": [DEFAULT_MODEL],
            "endpoint": {
                "urls": [grpc_url],
                "type": endpoint,
                "streaming": true,
                "waitForModelTimeout": 5.0,
                "waitForModelInterval": 0.1,
                "extra": {
                    "stream_output_mode": mode,
                    "sampling_params": {
                        "temperature": 0.0,
                        "ignore_eos": true,
                        "max_new_tokens": OUTPUT_TOKENS as i64,
                        "min_new_tokens": OUTPUT_TOKENS as i64,
                    },
                },
            },
            "dataset": {
                "type": "file",
                "format": "single_turn",
                "sampling": "sequential",
                "records": [record],
            },
            "phases": [{
                "name": "profiling",
                "type": "concurrency",
                "requests": REQUESTS,
                "concurrency": 2,
            }],
            "gpuTelemetry": {"enabled": false},
            "serverMetrics": {"enabled": false},
            "transport": {"type": "grpc"},
            "runtime": {"ui": "none"},
        },
    }))
    .expect("serialize SGLang gRPC config")
}

async fn run_endpoint(
    endpoint: &str,
    incremental: bool,
    record: serde_json::Value,
) -> (AIPerfHarness, RunResult) {
    let mock_cfg = MockServerConfig {
        sglang_incremental_streaming_output: incremental,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with_grpc_config(mock_cfg).await;
    let grpc_url = h
        .mock
        .grpc_url
        .clone()
        .expect("mock started with grpc listener");
    let tmp = tempfile::TempDir::new().unwrap();
    let cfg_file = tmp.path().join("sglang_grpc.yaml");
    let mode = if incremental {
        "incremental"
    } else {
        "cumulative"
    };
    std::fs::write(&cfg_file, config(&grpc_url, endpoint, mode, record)).unwrap();

    let r = h.run(&format!(
        "--config {} --export-level raw",
        cfg_file.display()
    ));
    assert!(
        r.success(),
        "{endpoint} {mode} grpc run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    (h, r)
}

fn decoded_frames(endpoint: &str, record: &serde_json::Value) -> Vec<serde_json::Value> {
    assert_eq!(record["status"], 200, "{endpoint}: {record:#}");
    assert!(record["error"].is_null(), "{endpoint}: {record:#}");
    record["responses"]
        .as_array()
        .unwrap_or_else(|| panic!("{endpoint}: raw record has no responses: {record:#}"))
        .iter()
        .map(|response| {
            let text = response["text"].as_str().unwrap_or_else(|| {
                panic!("{endpoint}: raw gRPC response is not JSON text: {response:#}")
            });
            serde_json::from_str(text).unwrap_or_else(|error| {
                panic!("{endpoint}: decode raw gRPC response {text:?}: {error}")
            })
        })
        .collect()
}

fn assert_run(endpoint: &str, incremental: bool, r: &RunResult) {
    assert_eq!(r.artifacts.request_count() as u32, REQUESTS);
    let json = r.artifacts.json();
    for metric in ["time_to_first_token", "inter_token_latency"] {
        let average = json[metric]["avg"]
            .as_f64()
            .unwrap_or_else(|| panic!("{endpoint}: missing {metric} in report: {json:#}"));
        assert!(
            average.is_finite() && average > 0.0,
            "{endpoint}: {metric} must be finite and positive, got {average}"
        );
    }
    // The client's own reduction, not just the mock's frames: every request
    // must collapse to exactly the generated token count.
    let osl_avg = json["output_sequence_length"]["avg"]
        .as_f64()
        .unwrap_or_else(|| panic!("{endpoint}: missing output_sequence_length: {json:#}"));
    assert_eq!(
        osl_avg, OUTPUT_TOKENS as f64,
        "{endpoint}: client reduced output length must be {OUTPUT_TOKENS}, got {osl_avg}"
    );

    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), REQUESTS as usize, "{endpoint}: raw record count");
    for record in &raw {
        let frames = decoded_frames(endpoint, record);
        assert_eq!(
            frames.len(),
            OUTPUT_TOKENS,
            "{endpoint}: one frame per generated token, final frame terminal"
        );
        let terminal = frames
            .iter()
            .filter(|frame| frame["finished"].as_bool() == Some(true))
            .count();
        assert_eq!(
            terminal, 1,
            "{endpoint}: stream must carry exactly one finished frame: {frames:#?}"
        );
        let final_frame = frames.last().expect("frames checked nonempty");
        assert_eq!(
            final_frame["meta_info"]["completion_tokens"].as_str(),
            Some(OUTPUT_TOKENS.to_string().as_str()),
            "{endpoint}: final frame must report the full completion count: {final_frame:#}"
        );
        if incremental {
            let deltas: usize = frames
                .iter()
                .map(|frame| {
                    frame["output_ids"]
                        .as_array()
                        .map(|ids| ids.len())
                        .unwrap_or_else(|| if frame["text"].is_string() { 1 } else { 0 })
                })
                .sum();
            assert_eq!(
                deltas, OUTPUT_TOKENS,
                "{endpoint}: incremental frames must each carry one delta: {frames:#?}"
            );
        } else {
            // Cumulative: every frame repeats the full prefix, each one exactly
            // one element longer than the last, ending at the full output.
            let mut previous: Option<serde_json::Value> = None;
            for frame in &frames {
                let current = if let Some(ids) = frame["output_ids"].as_array() {
                    json!(ids)
                } else {
                    json!(
                        frame["text"]
                            .as_str()
                            .expect("frame carries output_ids or text")
                    )
                };
                if let Some(previous) = previous {
                    let grown = match (&previous, &current) {
                        (serde_json::Value::Array(a), serde_json::Value::Array(b)) => {
                            b.len() == a.len() + 1 && b.starts_with(a)
                        }
                        (serde_json::Value::String(a), serde_json::Value::String(b)) => {
                            b.starts_with(a.as_str()) && b.len() > a.len()
                        }
                        _ => false,
                    };
                    assert!(
                        grown,
                        "{endpoint}: cumulative frame must extend the previous prefix by one: \
                         {previous} -> {current}"
                    );
                }
                previous = Some(current);
            }
            let final_frame = frames.last().expect("frames checked nonempty");
            if let Some(ids) = final_frame["output_ids"].as_array() {
                assert_eq!(
                    ids.len(),
                    OUTPUT_TOKENS,
                    "{endpoint}: final cumulative frame must carry the full output: {final_frame:#}"
                );
            }
        }
    }
}

async fn run_pair(endpoint: &str, record: serde_json::Value) {
    for incremental in [false, true] {
        let (h, r) = run_endpoint(endpoint, incremental, record.clone()).await;
        assert_run(endpoint, incremental, &r);
        drop(h);
    }
}

#[tokio::test]
async fn test_sglang_runtime_v1_generate_grpc() {
    run_pair(
        "sglang_runtime_v1_generate",
        json!({"raw_token_ids": [101, 102, 103], "output_length": OUTPUT_TOKENS as i64}),
    )
    .await;
}

#[tokio::test]
async fn test_sglang_runtime_v1_text_generate_grpc() {
    run_pair(
        "sglang_runtime_v1_text_generate",
        json!({
            "text": "Write eight short words about GPU inference.",
            "output_length": OUTPUT_TOKENS as i64,
        }),
    )
    .await;
}
