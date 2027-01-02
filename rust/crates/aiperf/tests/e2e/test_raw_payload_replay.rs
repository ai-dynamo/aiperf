// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

use serde_json::json;

#[tokio::test]
async fn test_raw_payload_replays_authored_body_verbatim() {
    let h = AIPerfHarness::new().await;

    let payload = json!({
        "messages": [{"role": "user", "content": "raw-payload body"}],
        "model": DEFAULT_MODEL,
        "stream": false,
        "max_tokens": 7,
        "temperature": 0.01,
        "vendor_flag": {"preserve": true},
    });

    let input_dir = tempfile::TempDir::new().unwrap();
    let input_file = write_text(
        input_dir.path(),
        "payloads.jsonl",
        &format!("{}\n", serde_json::to_string(&payload).unwrap()),
    );

    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
                 --custom-dataset-type raw_payload --input-file {} \
                 --concurrency 1 --num-conversations 1 --workers-max 1 \
                 --export-level raw --ui simple",
            h.mock.url,
            input_file.display()
        ),
        120,
    );

    assert!(r.success(), "run failed: {}", r.stderr);
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 1);
    assert_eq!(raw[0]["payload"], payload);
}

#[tokio::test]
async fn test_request_id_field_matches_wire_header_raw_payload_and_export() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 8,
        no_tokenizer: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let input_dir = tempfile::TempDir::new().unwrap();
    let input_file = write_text(
        input_dir.path(),
        "payloads.jsonl",
        &format!(
            "{{\"rid\":\"from-dataset\",\"messages\":[{{\"role\":\"user\",\"content\":\"request ID body\"}}],\"model\":\"{DEFAULT_MODEL}\",\"stream\":false,\"max_tokens\":7,\"n\":1,\"ratio\":1e20}}\n"
        ),
    );

    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --custom-dataset-type raw_payload --input-file {} \
             --concurrency 1 --num-conversations 1 --workers-max 1 \
             --export-level raw --ui simple",
            h.mock.url,
            input_file.display()
        ),
        &[("AIPERF_ENDPOINT_REQUEST_ID_FIELD", "rid")],
    );

    assert!(r.success(), "run failed: {}", r.stderr);
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 1);
    let exported_id = raw[0]["metadata"]["x_request_id"]
        .as_str()
        .expect("exported request ID");
    assert_eq!(raw[0]["payload"]["rid"], exported_id);
    assert_eq!(raw[0]["payload"]["n"], 1);

    let captures = h.mock.state.request_captures();
    let capture = captures
        .iter()
        .find(|capture| capture.route == "/v1/chat/completions")
        .expect("body-capturing inference request");
    assert_eq!(
        capture
            .header("x-request-id")
            .and_then(|value| { std::str::from_utf8(value).ok() }),
        Some(exported_id),
        "wire header and exported UUID agree"
    );
    let wire: serde_json::Value =
        serde_json::from_slice(&capture.body).expect("captured JSON request body");
    assert_eq!(wire, raw[0]["payload"], "raw export equals captured body");
    assert_eq!(wire["rid"], exported_id);
    assert!(
        capture
            .body
            .windows(b"1e+20".len())
            .any(|window| window == b"1e+20"),
        "enabled injection retains oracle exponent spelling: {}",
        String::from_utf8_lossy(&capture.body)
    );
}

#[tokio::test]
async fn test_inputs_json_replays_stored_payload_verbatim() {
    let h = AIPerfHarness::new().await;

    let payload = json!({
        "messages": [{"role": "user", "content": "inputs-json body"}],
        "model": DEFAULT_MODEL,
        "stream": false,
        "max_tokens": 9,
        "temperature": 0.02,
        "vendor_flag": {"preserve": "inputs"},
    });

    let input_dir = tempfile::TempDir::new().unwrap();
    let inputs = json!({
        "data": [
            {
                "session_id": "session-raw-replay",
                "payloads": [payload],
            }
        ]
    });
    let input_file = write_text(
        input_dir.path(),
        "inputs.json",
        &serde_json::to_string(&inputs).unwrap(),
    );

    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
                 --custom-dataset-type inputs_json --input-file {} \
                 --concurrency 1 --num-conversations 1 --workers-max 1 \
                 --export-level raw --ui simple",
            h.mock.url,
            input_file.display()
        ),
        120,
    );

    assert!(r.success(), "run failed: {}", r.stderr);
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 1);
    assert_eq!(raw[0]["payload"], payload);
}
