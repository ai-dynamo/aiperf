// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Warmup requests are excluded from profiling metrics and retained separately
//! in the native outputs artifact.

use crate::common;
use common::*;

use std::collections::HashMap;
use std::net::TcpListener as StdTcpListener;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::{
    Json, Router,
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{get, post},
};
use serde_json::json;

#[tokio::test]
async fn test_warmup_phase() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {} \
         --endpoint-type chat \
         --warmup-request-count 5 \
         --request-count 15 \
         --concurrency {DEFAULT_CONCURRENCY} \
         --workers-max 8 \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success());
    assert_eq!(r.artifacts.request_count() as u32, 15);
}

#[tokio::test]
async fn outputs_json_partitions_warmup_with_native_row_contract() {
    let server = DelayedReadinessChatServer::start_inverted();
    let dataset = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        dataset.path(),
        (0..4)
            .map(|session| {
                format!("{{\"session_id\":\"session-{session}\",\"text\":\"session-{session}\"}}\n")
            })
            .collect::<String>(),
    )
    .unwrap();
    let h = AIPerfHarness::new().await;
    let wall_before_ns = wall_now_ns();
    let r = h.run(&format!(
        "--model mock-model --url {} --endpoint-type chat --tokenizer builtin \
         --input-file {} --custom-dataset-type single_turn \
         --dataset-sampling-strategy sequential --warmup-request-count 2 \
         --request-count 4 --concurrency 2 --workers-max 1 \
         --export-level raw --export-outputs-json --ui simple",
        server.url,
        dataset.path().display()
    ));
    let wall_after_ns = wall_now_ns();
    assert!(r.success(), "profile failed: {}", r.stderr);
    // Coarse sanity bound only; the readiness-wait test below pins the
    // projection against server receipt with a tight tolerance.
    let wall_slack_ns = 1_000_000_000;

    let document = r.artifacts.read_json_file("**/outputs.json");
    assert_eq!(document["schema_version"], "1.1");
    let mut document_keys: Vec<_> = document
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    document_keys.sort_unstable();
    assert_eq!(document_keys, ["data", "schema_version", "warmup"]);

    for (array, phase, count) in [("data", "profiling", 4), ("warmup", "warmup", 2)] {
        let rows = document[array].as_array().expect("outputs phase array");
        assert_eq!(rows.len(), count, "{array} count");
        assert!(
            rows.windows(2).all(|pair| {
                (
                    pair[0]["session_num"].as_u64().unwrap(),
                    pair[0]["turn_index"].as_u64().unwrap(),
                ) <= (
                    pair[1]["session_num"].as_u64().unwrap(),
                    pair[1]["turn_index"].as_u64().unwrap(),
                )
            }),
            "single-worker exact-fold {array} rows are not coordinate-sorted: {rows:?}"
        );
        for row in rows {
            assert_eq!(row["benchmark_phase"], phase);
            assert!(
                row["response_text"].is_string() || row["reasoning_text"].is_string(),
                "missing visible and reasoning response: {row}"
            );
            assert!(row["metrics"].is_object(), "missing metrics: {row}");
            assert!(row["request_start_monotonic_ns"].is_i64());
            assert!(row["request_end_monotonic_ns"].is_i64());
            assert!(
                row["request_end_monotonic_ns"].as_i64().unwrap()
                    >= row["request_start_monotonic_ns"].as_i64().unwrap()
            );
            // Python parity: wall-clock epoch nanoseconds (`time.time_ns()`).
            let start_ns = row["request_start_ns"].as_i64().expect("request_start_ns");
            let end_ns = row["request_end_ns"].as_i64().expect("request_end_ns");
            assert!(start_ns <= end_ns, "wall start after end: {row}");
            assert!(
                start_ns >= wall_before_ns - wall_slack_ns
                    && end_ns <= wall_after_ns + wall_slack_ns,
                "wall timestamps outside the run window \
                 [{wall_before_ns}, {wall_after_ns}]: {row}"
            );
            assert!(row.get("output_token_ids").is_none());
            let mut keys: Vec<_> = row
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            assert_eq!(
                keys,
                [
                    "benchmark_phase",
                    "conversation_id",
                    "metrics",
                    "reasoning_text",
                    "request_end_monotonic_ns",
                    "request_end_ns",
                    "request_start_monotonic_ns",
                    "request_start_ns",
                    "response_text",
                    "session_num",
                    "turn_index",
                    "x_request_id",
                ],
                "native row differs from the Python 1.1 projection plus native extras: {row}"
            );
        }
    }
    let rows = document["data"].as_array().unwrap();
    assert!(
        rows.windows(2).any(|pair| {
            pair[0]["request_end_monotonic_ns"].as_i64().unwrap()
                > pair[1]["request_end_monotonic_ns"].as_i64().unwrap()
        }),
        "single-worker fixture must invert completion order before final sorting: {rows:?}"
    );
    assert_eq!(r.artifacts.request_count(), 4.0);
}

fn wall_now_ns() -> i64 {
    i64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("wall clock after the Unix epoch")
            .as_nanos(),
    )
    .expect("wall clock fits i64 nanoseconds")
}

/// A chat server that reports "not ready" (503 on `/v1/models`) for a fixed
/// delay, then serves non-streaming completions while recording each
/// request's server-side wall-clock receipt time keyed by `X-Request-ID`.
struct DelayedReadinessChatServer {
    url: String,
    receipts: Arc<Mutex<HashMap<String, i64>>>,
    runtime: Option<tokio::runtime::Runtime>,
}

impl DelayedReadinessChatServer {
    fn start(ready_after: Duration) -> Self {
        Self::start_with_policy(ready_after, false)
    }

    fn start_inverted() -> Self {
        Self::start_with_policy(Duration::ZERO, true)
    }

    fn start_with_policy(ready_after: Duration, invert_completions: bool) -> Self {
        let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind readiness fixture");
        let port = listener.local_addr().expect("fixture address").port();
        listener
            .set_nonblocking(true)
            .expect("set readiness fixture nonblocking");
        let ready_at = Instant::now() + ready_after;
        let receipts: Arc<Mutex<HashMap<String, i64>>> = Arc::default();
        let chat_receipts = receipts.clone();
        let router = Router::new()
            .route(
                "/v1/models",
                get(move || async move {
                    if Instant::now() < ready_at {
                        StatusCode::SERVICE_UNAVAILABLE.into_response()
                    } else {
                        Json(json!({"object": "list", "data": [{"id": "mock-model"}]}))
                            .into_response()
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |headers: HeaderMap, body: Json<serde_json::Value>| {
                    let received_ns = wall_now_ns();
                    if let Some(id) = headers.get("x-request-id").and_then(|v| v.to_str().ok()) {
                        chat_receipts
                            .lock()
                            .unwrap()
                            .insert(id.to_string(), received_ns);
                    }
                    let delayed = body["messages"][0]["content"]
                        .as_str()
                        .is_some_and(|text| text.contains("session-0") || text.contains("session-2"));
                    async move {
                        // With concurrency two, even-numbered authored sessions
                        // deterministically finish after their odd successors.
                        if invert_completions && delayed {
                            tokio::time::sleep(Duration::from_millis(200)).await;
                        }
                        Json(json!({
                            "id": "chatcmpl-fixture",
                            "object": "chat.completion",
                            "created": 0,
                            "model": "mock-model",
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": "ready now"},
                                "finish_reason": "stop"
                            }],
                            "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}
                        }))
                    }
                }),
            );
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("start readiness fixture runtime");
        runtime.spawn(async move {
            let listener =
                tokio::net::TcpListener::from_std(listener).expect("adopt readiness listener");
            let _ = axum::serve(listener, router).await;
        });
        Self {
            url: format!("http://127.0.0.1:{port}"),
            receipts,
            runtime: Some(runtime),
        }
    }
}

impl Drop for DelayedReadinessChatServer {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

/// `request_start_ns` must name the instant the request was sent, not an
/// instant shifted by setup time before the run origin. A 2 s readiness wait
/// separates engine preparation from the run origin; a projection on the wrong
/// origin lands seconds away from the server's own receipt timestamp.
#[tokio::test]
async fn outputs_json_wall_clock_matches_server_receipt_after_readiness_wait() {
    let server = DelayedReadinessChatServer::start(Duration::from_secs(2));
    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model mock-model --url {} --endpoint-type chat \
             --tokenizer builtin --synthetic-input-tokens-mean 8 \
             --synthetic-input-tokens-stddev 0 --request-count 3 --concurrency 1 \
             --workers-max 1 --export-level raw --export-outputs-json --ui simple \
             --wait-for-model-mode models --wait-for-model-timeout 30 \
             --wait-for-model-interval 0.2",
            server.url
        ),
        120,
    );
    assert!(r.success(), "profile failed:\n{}\n{}", r.stdout, r.stderr);

    let receipts = server.receipts.lock().unwrap().clone();
    let document = r.artifacts.read_json_file("**/outputs.json");
    let rows = document["data"].as_array().expect("outputs data array");
    assert_eq!(rows.len(), 3, "{document}");
    // Same host, same wall clock: the send precedes receipt by loopback latency.
    // 250 ms is generous for that and far below the 2 s a wrong origin causes.
    let tolerance_ns = 250_000_000;
    for row in rows {
        let request_id = row["x_request_id"].as_str().expect("x_request_id");
        let received_ns = *receipts
            .get(request_id)
            .unwrap_or_else(|| panic!("server never saw {request_id}: {receipts:?}"));
        let start_ns = row["request_start_ns"].as_i64().expect("request_start_ns");
        let end_ns = row["request_end_ns"].as_i64().expect("request_end_ns");
        assert!(
            (received_ns - start_ns).abs() <= tolerance_ns,
            "request_start_ns {start_ns} is {} ms from server receipt {received_ns}: {row}",
            (received_ns - start_ns) / 1_000_000
        );
        assert!(
            end_ns >= received_ns - tolerance_ns && end_ns - start_ns <= 2 * tolerance_ns,
            "request_end_ns {end_ns} inconsistent with receipt {received_ns}: {row}"
        );
    }
}
