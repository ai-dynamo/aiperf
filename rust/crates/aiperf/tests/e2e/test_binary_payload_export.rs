// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Binary response accounting and raw artifacts match the upstream six-request journey.

use crate::common;
use common::*;

use axum::Router;
use axum::http::header;
use axum::response::IntoResponse;
use axum::routing::post;
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

async fn binary_accounting(export_level: &str) {
    let counter = Arc::new(AtomicUsize::new(0));
    let served = counter.clone();
    let router = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let served = served.clone();
            async move {
                if served.fetch_add(1, Ordering::SeqCst) == 0 {
                    axum::Json(json!({
                        "id": "chat-control", "object": "chat.completion", "model": "gpt-4",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "control"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
                    })).into_response()
                } else {
                    ([(header::CONTENT_TYPE, "application/octet-stream")],
                        (0..=255).collect::<Vec<u8>>()).into_response()
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    let harness = AIPerfHarness::new().await;
    let result = harness.run_timeout(
        &format!(
            "--model gpt-4 --url http://{address}/v1/chat/completions \
            --endpoint-type chat --request-count 6 --concurrency 2 --workers-max 1 \
            --isl 8 --osl 4 --osl-stddev 0 --export-level {export_level} --ui none"
        ),
        60,
    );
    server.abort();
    assert!(
        result.success(),
        "stdout: {}\nstderr: {}",
        result.stdout,
        result.stderr
    );
    assert_eq!(counter.load(Ordering::SeqCst), 6);
    let report = result.artifacts.json();
    assert_eq!(report["request_count"]["avg"], 1.0, "{report}");
    assert_eq!(report["error_request_count"]["avg"], 5.0, "{report}");
    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), 6);
    assert_eq!(
        records
            .iter()
            .filter(|record| record["error"]["type"] == "InvalidInferenceResultError")
            .count(),
        5
    );
    if export_level == "raw" {
        let raw = result.artifacts.raw_records();
        assert_eq!(raw.len(), 6);
        let binary: Vec<_> = raw
            .iter()
            .filter(|row| row["error"]["type"] == "InvalidInferenceResultError")
            .collect();
        assert_eq!(binary.len(), 5);
        for record in binary {
            let response = &record["responses"][0];
            assert_eq!(response["content_type"], "application/octet-stream");
            assert!(response.get("text").is_none());
            assert!(response.get("body_base64").is_none());
            assert_eq!(
                URL_SAFE
                    .decode(response["raw_bytes"].as_str().unwrap())
                    .unwrap(),
                (0..=255).collect::<Vec<u8>>()
            );
        }
        let control = raw.iter().find(|row| row["error"].is_null()).unwrap();
        let body: Value =
            serde_json::from_str(control["responses"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "control");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn binary_responses_complete_with_records_export() {
    binary_accounting("records").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn binary_responses_complete_with_raw_export() {
    binary_accounting("raw").await;
}
