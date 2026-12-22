// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;
use axum::Router;
use axum::body::Body;
use axum::http::{StatusCode, header};
use axum::routing::post;
use futures::StreamExt;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The native CLI must expose the dataset's head budget, not the six-hour
/// inference total, and return the normal failure status before any dispatch.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn remote_input_head_timeout_names_the_budget_and_exits_one() {
    let h = AIPerfHarness::new().await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut request = [0_u8; 4096];
        let _ = tokio::io::AsyncReadExt::read(&mut stream, &mut request)
            .await
            .unwrap();
        std::future::pending::<()>().await;
        drop(stream);
    });
    let cache = h.artifact_path().join("remote-cache");
    // The harness forces Hub offline for hermetic tokenizers. This case owns
    // its loopback origin and must reach the response-head budget, so opt only
    // this child out of both remote-offline switches. Production offline
    // refusal and all other children's defaults remain unchanged.
    let result = h.run_env_timeout_in_artifact_dir(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file http://{address}/dataset.jsonl --custom-dataset-type single_turn \
             --request-count 1 --workers-max 1 --tokenizer builtin --ui none \
             --no-gpu-telemetry --no-server-metrics",
            h.mock.url
        ),
        &[
            ("AIPERF_DATASET_REMOTE_READ_TIMEOUT", "1"),
            ("AIPERF_DATASET_REMOTE_CONNECT_TIMEOUT", "30"),
            ("AIPERF_DATASET_REMOTE_OFFLINE", "0"),
            ("HF_HUB_OFFLINE", "0"),
            ("AIPERF_DATASET_REMOTE_CACHE_DIR", cache.to_str().unwrap()),
            ("AIPERF_DATASET_ACCEPT_ENCODING", "identity"),
            ("NETRC", ""),
        ],
        20,
        h.artifact_path(),
    );
    server.abort();
    assert_eq!(result.exit_code, 1, "{}", result.output());
    assert!(
        result.output().contains(
            "TimeoutError: response head timeout after 1000000000ns; caused by: CancelledError()"
        ),
        "{}",
        result.output()
    );
}

#[cfg(unix)]
#[tokio::test]
async fn progress_stall_fails_promptly_and_finalizes_server_metrics() {
    let cfg = MockServerConfig {
        fast: false,
        no_tokenizer: true,
        ttft: 600_000.0,
        ttft_jitter_cv: 0.0,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;
    let start = std::time::Instant::now();
    let result = h.run_env_with_binary(
        std::path::Path::new(&exec_binary()),
        &format!(
            "-m {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
            --concurrency 1 --request-count 5 --workers-max 1 --tokenizer builtin \
            --ui none --no-gpu-telemetry",
            h.mock.url
        ),
        &[
            ("AIPERF_RECORD_PROGRESS_STALL_TIMEOUT", "5"),
            ("AIPERF_RECORD_PROGRESS_STALL_CHECK_INTERVAL", "1"),
        ],
        30,
    );
    assert!(start.elapsed() < std::time::Duration::from_secs(30));
    assert_eq!(result.exit_code, 1, "{}", result.output());
    assert!(
        result.output().contains("Benchmark stalled"),
        "{}",
        result.output()
    );
    assert!(
        result.output().contains("progress_stall"),
        "{}",
        result.output()
    );
    let metrics = result.artifacts.server_metrics_json();
    assert!(
        metrics["summary"]["endpoints_successful"]
            .as_array()
            .is_some_and(|endpoints| !endpoints.is_empty()),
        "server metrics were not finalized: {metrics}"
    );
    // The default policy exports the finalized summary, not opt-in raw scrapes.
}

#[cfg(unix)]
#[tokio::test]
async fn streaming_activity_past_the_stall_timeout_completes_without_a_stall() {
    // 100ms TTFT then one 1s ITL chunk per token: the run outlives the 2s
    // stall timeout many times over, but every delivered chunk is progress.
    let cfg = MockServerConfig {
        fast: false,
        no_tokenizer: true,
        ttft: 100.0,
        ttft_jitter_cv: 0.0,
        itl: 1_000.0,
        itl_jitter_cv: 0.0,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;
    let result = h.run_env_with_binary(
        std::path::Path::new(&exec_binary()),
        &format!(
            "-m {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
            --concurrency 1 --request-count 1 --workers-max 1 --tokenizer builtin \
            --output-tokens-mean 8 --output-tokens-stddev 0 \
            --ui none --no-gpu-telemetry",
            h.mock.url
        ),
        &[
            ("AIPERF_RECORD_PROGRESS_STALL_TIMEOUT", "2"),
            ("AIPERF_RECORD_PROGRESS_STALL_CHECK_INTERVAL", "1"),
        ],
        60,
    );
    assert_eq!(result.exit_code, 0, "{}", result.output());
    assert!(
        !result.output().contains("Benchmark stalled"),
        "streaming progress was not counted: {}",
        result.output()
    );
}

#[cfg(unix)]
#[tokio::test]
async fn ndjson_streaming_activity_past_the_stall_timeout_completes_without_a_stall() {
    // Native-only NDJSON delivery (Ollama) is real response progress even
    // though the oracle's counter covers only SSE/AWS framing. The mock's
    // Ollama handlers ignore `num_predict` and size the completion from the
    // prompt's word count: the count lands in
    // [floor(0.8 * words), floor(1.2 * words)], capped at max(2 * words, 16).
    // That ceiling is only an upper budget, so the ISL must be large enough
    // that the actual stream outlasts the stall timeout. A small ISL finishes
    // in about a second and would pass even with the progress signal removed.
    // `--use-server-token-count` makes the record report the mock's actual
    // count, so the non-vacuity guard below can assert on it directly.
    let cfg = MockServerConfig {
        fast: false,
        no_tokenizer: true,
        ttft: 100.0,
        ttft_jitter_cv: 0.0,
        itl: 1_000.0,
        itl_jitter_cv: 0.0,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;
    let result = h.run_env_with_binary(
        std::path::Path::new(&exec_binary()),
        &format!(
            "-m {DEFAULT_MODEL} --url {} --endpoint-type ollama_chat --streaming \
            --concurrency 1 --request-count 1 --workers-max 1 --tokenizer builtin \
            --isl 16 --isl-stddev 0 --use-server-token-count \
            --ui none --no-gpu-telemetry",
            h.mock.url
        ),
        &[
            ("AIPERF_RECORD_PROGRESS_STALL_TIMEOUT", "2"),
            ("AIPERF_RECORD_PROGRESS_STALL_CHECK_INTERVAL", "1"),
        ],
        60,
    );
    assert_eq!(result.exit_code, 0, "{}", result.output());
    assert!(
        !result.output().contains("Benchmark stalled"),
        "NDJSON streaming progress was not counted: {}",
        result.output()
    );
    // Non-vacuity guard: the request must outlast the 2 s stall timeout, or a
    // missing progress signal could never fire and this test would pass
    // without exercising the path it claims to cover.
    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), 1, "one request record: {records:?}");
    let output_tokens = records[0]["metrics"]["output_sequence_length"]["value"]
        .as_f64()
        .expect("per-record output token count");
    assert!(
        output_tokens >= 5.0,
        "the mock produced {output_tokens} completion tokens; the stream is too \
         short to outlast the 2 s stall timeout"
    );
    let latency_ms = records[0]["metrics"]["request_latency"]["value"]
        .as_f64()
        .expect("per-record request latency in milliseconds");
    println!("NDJSON_PROGRESS output_tokens={output_tokens} latency_ms={latency_ms}");
    assert!(
        latency_ms > 2_000.0,
        "request latency {latency_ms} ms must exceed the 2 s stall timeout; \
         the stream is too short to exercise the NDJSON progress path"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn graph_progress_stall_finalizes_server_metrics_summary_and_records() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: false,
        no_tokenizer: true,
        ttft: 600_000.0,
        ttft_jitter_cv: 0.0,
        ..MockServerConfig::default()
    })
    .await;
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/dag/spawn_minimal.dag.jsonl"
    );
    let start = std::time::Instant::now();
    let result = h.run_env_with_binary(
        std::path::Path::new(&exec_binary()),
        &format!(
            "-m {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {fixture} --custom-dataset-type dag_jsonl --num-conversations 1 \
             --concurrency 1 --workers-max 1 --tokenizer builtin --ui none \
             --server-metrics-formats json jsonl --export-level raw --no-gpu-telemetry",
            h.mock.url
        ),
        &[
            ("AIPERF_RECORD_PROGRESS_STALL_TIMEOUT", "5"),
            ("AIPERF_RECORD_PROGRESS_STALL_CHECK_INTERVAL", "1"),
        ],
        30,
    );
    assert!(start.elapsed() < std::time::Duration::from_secs(30));
    assert_eq!(result.exit_code, 1, "{}", result.output());
    assert!(
        result.output().contains("Benchmark stalled"),
        "{}",
        result.output()
    );
    assert!(
        result.output().contains("progress_stall"),
        "{}",
        result.output()
    );
    let metrics = result.artifacts.server_metrics_json();
    assert!(
        metrics["summary"]["endpoints_successful"]
            .as_array()
            .is_some_and(|endpoints| !endpoints.is_empty()),
        "server metrics were not finalized: {metrics}"
    );
    assert!(!result.artifacts.server_metrics_jsonl().is_empty());
}

fn assert_retention_path(log: &str, sketch: bool) {
    let marker = log
        .lines()
        .find(|line| line.contains("record retention path selected"))
        .unwrap_or_else(|| panic!("capture retention marker missing:\n{log}"));
    assert!(
        marker.contains(&format!("sketch_mode={sketch}")),
        "{marker}"
    );
    assert!(
        marker.contains(&format!("exact_fold={}", !sketch)),
        "{marker}"
    );
}

#[test]
fn retention_assertion_rejects_missing_or_wrong_capture_arm() {
    for sketch in [false, true] {
        let marker = format!(
            "record retention path selected sketch_mode={sketch} exact_fold={}",
            !sketch
        );
        assert_retention_path(&marker, sketch);
        for mutated in [
            marker.replace("record retention path selected", "unrelated event"),
            marker.replace(&format!("sketch_mode={sketch}"), "sketch_mode=unknown"),
            marker.replace(&format!("exact_fold={}", !sketch), "exact_fold=unknown"),
        ] {
            assert!(std::panic::catch_unwind(|| assert_retention_path(&mutated, sketch)).is_err());
        }
        assert!(std::panic::catch_unwind(|| assert_retention_path(&marker, !sketch)).is_err());
    }
}

/// Drive real resident payload materialization, scheduled credit issuance and
/// native HTTP preparation. The malformed header fails before a connection can
/// be opened, rather than installing an artificial failed dispatch outcome.
#[tokio::test]
async fn credit_pretransport_failure_preserves_optional_error_isl_exports() {
    let h = AIPerfHarness::new().await;
    // Centralized dispatch uses worker-local credit materialization and terminal
    // return even with one worker; two workers also exercise pool routing.
    for (workers, sketch) in [(1, false), (2, false), (1, true), (2, true)] {
        for text in [false, true] {
            let label = format!("credit-failure-workers-{workers}-sketch-{sketch}-text-{text}");
            // A verbatim Responses payload authors the complete image-only
            // input shape: no text component is introduced by composition.
            let input = if text {
                json!("known input token count")
            } else {
                json!([{"role": "user", "content": [{
                    "type": "input_image", "image_url": "https://example.invalid/image.png"
                }]}])
            };
            let dataset = h.artifact_path().join(format!("{label}-inputs.json"));
            std::fs::write(
                &dataset,
                serde_json::to_vec(&json!({"data": [{
                    "session_id": label,
                    "payloads": [{"model": DEFAULT_MODEL, "input": input, "max_output_tokens": 2}]
                }]}))
                .unwrap(),
            )
            .unwrap();
            let config = h.artifact_path().join(format!("{label}-config.json"));
            std::fs::write(
                &config,
                serde_json::to_vec(&json!({
                    "schemaVersion": "2.0",
                    "benchmark": {
                        "model": DEFAULT_MODEL,
                        "endpoint": {
                            "url": h.mock.url,
                            "type": "responses", "streaming": false,
                            "headers": {"X-Invalid-Credit-Witness": "invalid\nheader"}
                        },
                        "dataset": {"type": "file", "format": "inputs_json", "path": dataset},
                        "profiling": {"type": "concurrency", "sessions": 1, "concurrency": 1}
                    },
                    "runtime": {"workers": workers, "dispatch": "centralized"}
                }))
                .unwrap(),
            )
            .unwrap();
            let sketch_flag = if sketch { "--sketch-metrics" } else { "" };
            let result = h.run_env_in(
                &format!("--config {} --tokenizer builtin --wait-for-model-timeout 0 \
                    --dataset-sampling-strategy sequential --random-seed 7 \
                    --no-server-metrics --no-gpu-telemetry --export-level raw --ui none {sketch_flag}", config.display()),
                &label,
                // Retention-path selection is an internal DEBUG event, not a
                // user-visible INFO line. Enable it to prove both memory arms.
                &[("AIPERF_LOG", "aiperf=debug"), ("AIPERF_RUNTIME_EXACT_FOLD", "1")],
            );
            assert_eq!(result.exit_code, 1, "{}\n{}", result.stdout, result.stderr);
            let log = std::fs::read_to_string(
                result
                    .artifacts
                    .find_file("**/aiperf.log")
                    .expect("run log"),
            )
            .unwrap();
            assert_retention_path(&log, sketch);
            assert!(
                log.contains("invalid request header value"),
                "{log}\n{}",
                result.stderr
            );
            // The oracle-shaped profile export omits error-only metrics. Inspect
            // the authoritative native-v2 metric series, which exports them in
            // both sketch and exact-fold modes.
            let native = result.artifacts.native_json();
            let metrics = &native["metrics"];
            assert_eq!(
                metrics["error_request_count"]["series"][0]["stats"]["total"].as_f64(),
                Some(1.0),
                "{metrics}"
            );
            let count = metrics["error_isl"]["series"][0]["stats"]["avg"].as_f64();
            if text {
                assert_eq!(
                    count,
                    Some(4.0),
                    "exact attempted-body count lost: {metrics}"
                );
            } else {
                assert!(
                    metrics.get("error_isl").is_none(),
                    "image-only input fabricated a measurement: {metrics}"
                );
                assert!(metrics.get("total_error_isl").is_none(), "{metrics}");
            }
            if workers == 1 && !sketch && text {
                // The same authored payload measures exactly four tokens on a
                // successful send. INFO still carries the useful failure cause,
                // independently of DEBUG-only retention-path evidence.
                let info = h.run_env_in(
                    &format!(
                        "--config {} --tokenizer builtin --wait-for-model-timeout 0 \
                        --no-server-metrics --no-gpu-telemetry --ui none",
                        config.display()
                    ),
                    "credit-failure-info",
                    &[("AIPERF_LOG", "aiperf=info")],
                );
                assert_eq!(info.exit_code, 1, "{}", info.output());
                let info_log = run_logs(&info.artifacts);
                assert!(
                    info_log.contains("invalid request header value"),
                    "{info_log}"
                );
                assert!(
                    !info_log.contains("record retention path selected"),
                    "{info_log}"
                );
                let strict = h.run_in(
                    &format!(
                        "--config {} --tokenizer builtin --wait-for-model-timeout 0 \
                        --no-server-metrics --no-gpu-telemetry --ui none --use-server-token-count",
                        config.display()
                    ),
                    "credit-failure-strict-server",
                );
                assert_eq!(strict.exit_code, 1, "{}", strict.output());
                let strict_native = strict.artifacts.native_json();
                assert!(
                    strict_native["metrics"].get("error_isl").is_none(),
                    "{strict_native}"
                );
                assert!(
                    strict_native["metrics"].get("total_error_isl").is_none(),
                    "{strict_native}"
                );
                let strict_rows = strict.artifacts.jsonl();
                assert_eq!(strict_rows.len(), 1);
                assert!(
                    strict_rows[0]["metrics"].get("error_isl").is_none(),
                    "{strict_rows:?}"
                );
                let mut success_config: Value =
                    serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
                success_config["benchmark"]["endpoint"]["headers"] = json!({});
                let success_path = h.artifact_path().join("credit-success-control.json");
                std::fs::write(&success_path, serde_json::to_vec(&success_config).unwrap())
                    .unwrap();
                let success = h.run_in(
                    &format!(
                        "--config {} --tokenizer builtin --wait-for-model-timeout 0 \
                        --no-server-metrics --no-gpu-telemetry --ui none",
                        success_path.display()
                    ),
                    "credit-success-control",
                );
                assert!(success.success(), "{}", success.output());
                let success_rows = success.artifacts.jsonl();
                assert_eq!(success_rows.len(), 1);
                assert_eq!(
                    success_rows[0]["metrics"]["input_sequence_length"]["value"].as_f64(),
                    count
                );
            }
            println!("{label} exported native metric rows: {metrics}");
            if sketch {
                // Sketch intentionally emits no per-record artifact. Its actual
                // exported native metric rows, not a synthetic JSONL row, are above.
                assert!(
                    result
                        .artifacts
                        .find_file("**/*profile_export.jsonl")
                        .is_none()
                );
            } else {
                let rows = result.artifacts.jsonl();
                assert_eq!(rows.len(), 1, "{rows:?}");
                let failed = rows
                    .iter()
                    .find(|row| record_error(row).is_some())
                    .expect("failed credit row");
                let correlation = failed["metadata"]["x_correlation_id"]
                    .as_str()
                    .expect("failed credit correlation");
                assert!(!correlation.is_empty(), "{failed}");
                assert_eq!(
                    failed["metadata"]["root_correlation_id"].as_str(),
                    Some(correlation),
                    "centralized worker terminal record preserves root lineage: {failed}"
                );
                let row_count = failed["metrics"]["error_isl"]["value"].as_f64();
                assert_eq!(row_count, count, "{failed}");
                if !text {
                    assert!(failed["metrics"].get("error_isl").is_none(), "{failed}");
                }
                println!("{label} exported record: {failed}");
                let raw = result.artifacts.raw_records();
                assert_eq!(raw.len(), 1, "{raw:?}");
                let failed = raw
                    .iter()
                    .find(|row| record_error(row).is_some())
                    .expect("failed raw credit row");
                assert!(
                    failed.get("status").is_none(),
                    "HTTP transport unexpectedly started: {failed}",
                );
            }
        }
    }
}

/// Native client-contract proof (no Python WebSocket transport): the same
/// canonical Responses payload keeps optional ISL through connect and post-send
/// failures, and agrees with the successful sent-body count.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn websocket_failures_preserve_optional_error_isl_after_attempt() {
    use aiperf_mock_server::config::WebSocketMode;
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        websocket_mode: WebSocketMode::TurnSerialized,
        ..MockServerConfig::default()
    })
    .await;
    let held = tokio::net::TcpSocket::new_v4().unwrap();
    held.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let dead_url = format!("ws://{}", held.local_addr().unwrap());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let failing_url = format!("ws://{}", listener.local_addr().unwrap());
    let received = Arc::new(AtomicUsize::new(0));
    let received_server = received.clone();
    let server = tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            let received = received_server.clone();
            tokio::spawn(async move {
                let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
                let frame = socket.next().await.unwrap().unwrap();
                assert!(matches!(
                    frame,
                    tokio_tungstenite::tungstenite::Message::Text(_)
                ));
                received.fetch_add(1, Ordering::SeqCst);
                socket.close(None).await.unwrap();
            });
        }
    });
    for text in [false, true] {
        // WebSocket materialization requires structured turns, not the opaque
        // inputs_json payloads used by the HTTP witness above.
        let dataset = h.artifact_path().join(format!("ws-error-isl-{text}.jsonl"));
        let input = if text {
            json!({"text":"known input token count","output_length":2})
        } else {
            json!({"images":["https://example.invalid/image.png"],"output_length":2})
        };
        std::fs::write(
            &dataset,
            serde_json::to_vec(&json!({"session_id":"ws-isl","turns":[input]})).unwrap(),
        )
        .unwrap();
        for (kind, url) in [
            ("success", h.mock.url.replace("http://", "ws://")),
            ("connect", dead_url.clone()),
            ("post-send", failing_url.clone()),
        ] {
            let before = received.load(Ordering::SeqCst);
            let config = h.artifact_path().join(format!("ws-{kind}-{text}.json"));
            std::fs::write(
                &config,
                serde_json::to_vec(&json!({
                    "schemaVersion":"2.0",
                    "benchmark": {"model":DEFAULT_MODEL,"transport":{"type":"websocket"},
                        "endpoint":{"url":url,"type":"responses","streaming":true,"path":"/mock/websocket/turns"},
                        "dataset":{"type":"file","format":"multi_turn","path":dataset},
                        "profiling":{"type":"concurrency","requests":1,"concurrency":1}},
                    "runtime":{"workers":1,"dispatch":"centralized"}
                }))
                .unwrap(),
            )
            .unwrap();
            let result = h.run_in(
                &format!(
                    "--config {} --tokenizer builtin --wait-for-model-timeout 0 \
                --no-server-metrics --no-gpu-telemetry --export-level raw --ui none",
                    config.display()
                ),
                &format!("ws-{kind}-{text}"),
            );
            assert_eq!(
                result.exit_code,
                if kind == "success" { 0 } else { 1 },
                "{}",
                result.output()
            );
            let rows = result.artifacts.jsonl();
            assert_eq!(rows.len(), 1, "{rows:?}");
            let tag = if kind == "success" {
                "input_sequence_length"
            } else {
                "error_isl"
            };
            assert_eq!(
                rows[0]["metrics"][tag]["value"].as_f64(),
                text.then_some(4.0),
                "{rows:?}"
            );
            let raw = result.artifacts.raw_records();
            assert_eq!(raw.len(), 1);
            if kind == "post-send" {
                assert!(
                    received.load(Ordering::SeqCst) > before,
                    "application bytes reached peer"
                );
                assert_eq!(raw[0]["status"].as_u64(), Some(101), "{raw:?}");
            } else if kind == "connect" {
                assert!(raw[0].get("status").is_none(), "{raw:?}");
            }
        }
    }
    server.abort();
    let _ = server.await;
}

// Accept one real inference exchange, then remove the listener before returning
// its successful response. Subsequent native dispatches necessarily see a dead
// server, not an HTTP provider error or a fixture-controlled retry response.
fn one_success_then_dead_server() -> (std::net::SocketAddr, std::thread::JoinHandle<()>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let listener = tokio::net::TcpListener::from_std(listener).unwrap();
            let (mut stream, _) = tokio::time::timeout(std::time::Duration::from_secs(30), listener.accept()).await.unwrap().unwrap();
            drop(listener);
            let mut bytes = Vec::new();
            let header_end = loop {
                let mut chunk = [0; 4096];
                let count = stream.read(&mut chunk).await.unwrap();
                assert!(count > 0);
                bytes.extend_from_slice(&chunk[..count]);
                assert!(bytes.len() < 1_048_576);
                if let Some(offset) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
                    break offset + 4;
                }
            };
            let headers = String::from_utf8_lossy(&bytes[..header_end]);
            assert!(headers.starts_with("POST /v1/chat/completions HTTP/1.1"), "{headers}");
            let length: usize = headers.lines().find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length").then(|| value.trim().parse().unwrap())
            }).unwrap();
            assert!(length < 1_048_576);
            while bytes.len() < header_end + length {
                let mut chunk = [0; 4096];
                let count = stream.read(&mut chunk).await.unwrap();
                assert!(count > 0);
                bytes.extend_from_slice(&chunk[..count]);
            }
            let body = r#"{"id":"outage-proof","object":"chat.completion","model":"mock-model","choices":[{"index":0,"message":{"role":"assistant","content":"alive"},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":1,"total_tokens":9}}"#;
            stream.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
            stream.shutdown().await.unwrap();
        });
    });
    (address, server)
}

fn dead_server_profile_args(address: std::net::SocketAddr, requests: u32, extra: &str) -> String {
    format!(
        "--model mock-model --tokenizer builtin --url http://{address} --endpoint-type chat \
        --request-count {requests} --concurrency 1 --workers-max 1 --isl 8 --osl 1 --osl-stddev 0 \
        --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry --export-level raw --ui none {extra}"
    )
}

#[tokio::test]
async fn dead_server_connect_backoff_retains_mixed_success_exit_zero() {
    let h = AIPerfHarness::new().await;
    let (address, server) = one_success_then_dead_server();
    let result = h.run_env_timeout_in_artifact_dir(
        &dead_server_profile_args(address, 4, ""),
        &[("AIPERF_TIMING_CONNECT_FAILURE_BACKOFF", "1")],
        30,
        h.artifact_path(),
    );
    server.join().unwrap();
    let records = result.artifacts.raw_records();
    assert_eq!(result.exit_code, 0, "{}\n{records:?}", result.stderr);
    assert_eq!(records.len(), 4);
    // The failed-request hint is a file-only WARNING: logged after the
    // end-of-run summary, it reaches `logs/aiperf.log`, never the console.
    let run_log = run_logs(&result.artifacts);
    assert!(
        run_log.contains("75.0% of requests failed; --failed-request-threshold R"),
        "{run_log}"
    );
    assert_eq!(
        run_log.matches("opts into failure.").count(),
        1,
        "{run_log}"
    );
    assert!(
        !result.output().contains("opts into failure."),
        "the file-only hint must not trail the console summary: {}",
        result.output()
    );
    let logs = result.output();
    assert_eq!(
        logs.matches("Connect-failure admission backoff engaged")
            .count(),
        1,
        "{logs}"
    );
    // Retain the actual child INFO line in --nocapture proof logs, not only
    // a count assertion hidden by the passing harness.
    eprintln!(
        "{}",
        logs.lines()
            .find(|line| line.contains("Connect-failure admission backoff engaged"))
            .unwrap()
    );
    assert!(
        result
            .artifacts
            .dir
            .join("profile_export_console.txt")
            .is_file(),
        "console export must not depend on server metrics"
    );
    // Record-arrival order is the documented contract, not a defect:
    // "The streaming writers emit rows in record-arrival order on both
    // engines, not a globally timestamp-sorted order". A record is appended when its
    // worker report joins its terminal settlement
    // (`aiperf_engine::capture::execute::capture`), and the concurrency slot is
    // released before that join completes, so a later request's fail-fast
    // connect error can land before the in-flight success's record. Assert on
    // record content and dispatch stamps, never on file position.
    let mut successes: Vec<&Value> = Vec::new();
    let mut failures: Vec<&Value> = Vec::new();
    for record in &records {
        if record_status(record) == Some(200) {
            successes.push(record);
        } else {
            failures.push(record);
        }
    }
    assert_eq!(successes.len(), 1, "{records:?}");
    assert!(record_error(successes[0]).is_none(), "{records:?}");
    assert!(
        failures
            .iter()
            .all(|row| error_type(row) == Some("ClientConnectorError")),
        "{records:?}"
    );
    // The one-shot server serves exactly the first connection it accepts, so
    // the successful record must belong to the first dispatched request.
    let success_start = successes[0]["metadata"]["request_start_monotonic_ns"]
        .as_i64()
        .unwrap();
    assert!(
        failures.iter().all(|row| {
            row["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .unwrap()
                > success_start
        }),
        "the successful request must be dispatched first: {records:?}"
    );
    // A native mixed-success run has no all-failed guidance, so the
    // classified failure must survive into the run log at normal verbosity.
    let log = run_logs(&result.artifacts);
    let log_groups: Vec<&str> = log
        .lines()
        .filter(|line| line.contains("request error group"))
        .collect();
    assert_eq!(
        log_groups.len(),
        1,
        "mixed native run must log exactly its one classified group: {log}"
    );
    let log_flat = log.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        log_flat.contains("ClientConnectorError") && log_flat.contains("ConnectionRefusedError"),
        "classified connect failure missing from the run log: {log}"
    );
    // Pin the native producer → completion classification → Clock-paced issuer
    // boundary from raw dispatch stamps, not subprocess wall-clock duration.
    // The backoff gaps live between consecutive failures in dispatch order,
    // which the raw file order need not match.
    failures.sort_by_key(|row| {
        row["metadata"]["request_start_monotonic_ns"]
            .as_i64()
            .unwrap()
    });
    for (index, delay) in [(0, 250_000_000_i64), (1, 500_000_000)] {
        let completed = failures[index]["metadata"]["request_end_monotonic_ns"]
            .as_i64()
            .unwrap();
        let next = failures[index + 1]["metadata"]["request_start_monotonic_ns"]
            .as_i64()
            .unwrap();
        assert!(
            next - completed >= delay,
            "connect failure admission spun: {records:?}"
        );
    }
}

#[tokio::test]
async fn dead_server_threshold_opt_in_still_aborts_mixed_success_run() {
    let h = AIPerfHarness::new().await;
    let (address, server) = one_success_then_dead_server();
    // Existing threshold policy waits for max(concurrency, 10) samples. Twelve
    // authored requests cross that grace floor; bounded backoff takes ~23s.
    let result = h.run_env_timeout_in_artifact_dir(
        &dead_server_profile_args(address, 12, "--failed-request-threshold 0.25"),
        &[("AIPERF_TIMING_CONNECT_FAILURE_BACKOFF", "1")],
        60,
        h.artifact_path(),
    );
    server.join().unwrap();
    assert!(
        !result.success(),
        "opt-in threshold must fail: {}",
        result.output()
    );
    assert!(
        result.output().contains("failed_request_threshold"),
        "{}",
        result.output()
    );
    let records = result.artifacts.raw_records();
    assert!(
        records.len() == 10,
        "threshold should stop admission: {records:?}"
    );
    // Same record-arrival-order caveat as
    // dead_server_connect_backoff_retains_mixed_success_exit_zero: classify by
    // content, not file position.
    let successes: Vec<&Value> = records
        .iter()
        .filter(|record| record_status(record) == Some(200))
        .collect();
    assert_eq!(successes.len(), 1, "{records:?}");
    assert!(
        records
            .iter()
            .filter(|record| record_status(record) != Some(200))
            .all(|row| error_type(row) == Some("ClientConnectorError")),
        "{records:?}"
    );
    // The one-shot server serves exactly the first connection it accepts, so
    // the successful record must belong to the first dispatched request.
    let success_start = successes[0]["metadata"]["request_start_monotonic_ns"]
        .as_i64()
        .unwrap();
    assert!(
        records
            .iter()
            .filter(|record| record_status(record) != Some(200))
            .all(|row| {
                row["metadata"]["request_start_monotonic_ns"]
                    .as_i64()
                    .unwrap()
                    > success_start
            }),
        "the successful request must be dispatched first: {records:?}"
    );
}

/// Exercise native Config v2 → engine → real refused socket → exported stamps.
/// No dispatcher outcome or transport error is supplied by the test.
async fn non_http_dead_target_backoff(transport: &str, endpoint: &str, scheme: &str) {
    non_http_dead_target_backoff_impl(Some(transport), transport, endpoint, scheme).await;
}

/// The same run with **no authored `benchmark.transport`**: the endpoint URL's
/// scheme must select `transport` end to end. A run that fell back to `http`
/// would be refused by the HTTP transport's scheme gate instead of reaching
/// the refused socket.
async fn non_http_dead_target_backoff_without_authored_transport(
    transport: &str,
    endpoint: &str,
    scheme: &str,
) {
    non_http_dead_target_backoff_impl(None, transport, endpoint, scheme).await;
}

async fn non_http_dead_target_backoff_impl(
    authored_transport: Option<&str>,
    transport: &str,
    endpoint: &str,
    scheme: &str,
) {
    let h = AIPerfHarness::new().await;
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = socket.local_addr().unwrap();
    let config = h
        .artifact_path()
        .join(format!("{transport}-dead-target.json"));
    let mut benchmark = json!({
        "model": "mock-model",
        "endpoint": {"url": format!("{scheme}://{address}"), "type": endpoint, "streaming": false},
        "dataset": {"type": "synthetic", "entries": 4, "prompts": {"isl": 8, "osl": 1}},
        "profiling": {"type": "concurrency", "requests": 4, "concurrency": 1}
    });
    if let Some(authored) = authored_transport {
        benchmark["transport"] = json!({"type": authored});
    }
    std::fs::write(
        &config,
        serde_json::to_vec(&json!({
            "schemaVersion": "2.0",
            "benchmark": benchmark,
            "runtime": {"workers": 1, "dispatch": "centralized"}
        }))
        .unwrap(),
    )
    .unwrap();
    // The backoff this test pins is opt-in; without it the oracle pacing
    // admits the retries immediately.
    let result = h.run_env_timeout_in_artifact_dir(
        &format!(
            "--config {} --tokenizer builtin --wait-for-model-timeout 0 --random-seed 7 \
            --no-server-metrics --no-gpu-telemetry --export-level raw --ui none",
            config.display()
        ),
        &[("AIPERF_TIMING_CONNECT_FAILURE_BACKOFF", "1")],
        30,
        h.artifact_path(),
    );
    assert!(
        result
            .artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_some(),
        "{transport} failed before producing raw records: {}\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(result.exit_code, 1, "{}\n{}", result.stdout, result.stderr);
    assert_eq!(records.len(), 4, "{}\n{records:?}", result.stderr);
    assert!(
        records.iter().all(|row| record_error(row).is_some()),
        "{records:?}"
    );
    for row in &records {
        assert_eq!(error_type(row), Some("ConnectError"), "{row}");
        assert_eq!(
            row["error"]["code"].as_u64(),
            (transport == "grpc").then_some(503),
            "{row}"
        );
    }
    for (index, delay) in [(0, 250_000_000_i64), (1, 500_000_000), (2, 1_000_000_000)] {
        let completed = records[index]["metadata"]["request_end_monotonic_ns"]
            .as_i64()
            .unwrap();
        let next = records[index + 1]["metadata"]["request_start_monotonic_ns"]
            .as_i64()
            .unwrap();
        assert!(
            next - completed >= delay,
            "{transport} connect failure admission spun: {records:?}"
        );
        eprintln!(
            "connect_backoff_receipt transport={transport} raw_end_ns={completed} raw_next_start_ns={next} gap_ns={} error_type={} error_code={:?}",
            next - completed,
            error_type(&records[index]).unwrap(),
            records[index]["error"]["code"].as_u64()
        );
    }
    let logs = format!("{}\n{}", result.stdout, result.stderr);
    assert_eq!(
        logs.matches("Connect-failure admission backoff engaged")
            .count(),
        1,
        "{logs}"
    );
}

#[tokio::test]
async fn websocket_dead_target_connect_backoff() {
    non_http_dead_target_backoff("websocket", "responses", "ws").await;
}

#[tokio::test]
async fn grpc_dead_target_connect_backoff() {
    non_http_dead_target_backoff("grpc", "kserve_v2_infer", "grpc").await;
}

/// End-to-end proof that an omitted `benchmark.transport` is selected from the
/// endpoint URL's scheme: the run reaches the refused socket over the selected
/// transport instead of being refused by the HTTP transport's scheme gate.
#[tokio::test]
async fn websocket_dead_target_selected_from_the_url_scheme() {
    non_http_dead_target_backoff_without_authored_transport("websocket", "responses", "ws").await;
}

#[tokio::test]
async fn grpc_dead_target_selected_from_the_url_scheme() {
    non_http_dead_target_backoff_without_authored_transport("grpc", "kserve_v2_infer", "grpc")
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn websocket_non_connect_backoff_controls() {
    for is_timeout in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let router = Router::new().fallback({
            let calls = calls.clone();
            move || {
                let calls = calls.clone();
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    if is_timeout {
                        futures::future::pending::<()>().await;
                    }
                    StatusCode::SERVICE_UNAVAILABLE
                }
            }
        });
        let (address, server) = redirect_server(router).await;
        let h = AIPerfHarness::new().await;
        let config = h.artifact_path().join("websocket-negative.json");
        std::fs::write(
            &config,
            serde_json::to_vec(&json!({
                "schemaVersion": "2.0",
                "benchmark": {
                    "model": "mock-model",
                    "transport": {"type": "websocket"},
                    "endpoint": {"url": format!("ws://{address}"), "type": "responses"},
                    "dataset": {"type": "synthetic", "entries": 4, "prompts": {"isl": 8, "osl": 1}},
                    "profiling": {"type": "concurrency", "requests": 4, "concurrency": 1}
                },
                "runtime": {"workers": 1, "dispatch": "centralized"}
            }))
            .unwrap(),
        )
        .unwrap();
        let result = h.run_timeout(
            &format!(
                "--config {} --tokenizer builtin --wait-for-model-timeout 0 \
             --request-timeout-seconds 0.1 --random-seed 7 \
             --no-server-metrics --no-gpu-telemetry --export-level raw --ui none",
                config.display()
            ),
            30,
        );
        server.abort();
        assert_eq!(result.exit_code, 1, "{}\n{}", result.stdout, result.stderr);
        let records = result.artifacts.raw_records();
        assert_eq!(records.len(), 4, "{records:?}");
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        let expected = if is_timeout {
            "TimeoutError"
        } else {
            "HttpError"
        };
        assert!(
            records.iter().all(|row| error_type(row) == Some(expected)),
            "{records:?}"
        );
        for pair in records.windows(2) {
            let end = pair[0]["metadata"]["request_end_monotonic_ns"]
                .as_i64()
                .unwrap();
            let next = pair[1]["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .unwrap();
            assert!(
                // A deliberate admission backoff is seconds and announces
                // itself in the log, which the assertion below checks
                // deterministically. This bound only has to rule out such a
                // delay, so it is wide enough to survive a loaded runner
                // stalling between requests: at 250 ms it failed whenever the
                // scheduler, not the product, added the gap.
                next - end < 2_000_000_000,
                "non-connect failure gained a backoff gap: {records:?}"
            );
        }
        let logs = format!("{}\n{}", result.stdout, result.stderr);
        assert!(
            !logs.contains("Connect-failure admission backoff engaged"),
            "{logs}"
        );
    }
}

fn record_error(record: &Value) -> Option<&Value> {
    record.get("error").filter(|e| !e.is_null())
}

/// Every `logs/aiperf.log` under the artifact root (a distributed run keeps
/// one per role), concatenated in glob order. The log assertions read
/// this surface, not just the JSON/JSONL/console exports.
fn run_logs(artifacts: &common::ArtifactReader) -> String {
    let history = artifacts.dir.join(".aiperf-history");
    let pattern = artifacts
        .dir
        .join("**/logs/aiperf.log")
        .to_string_lossy()
        .to_string();
    glob::glob(&pattern)
        .expect("run-log glob is valid")
        .filter_map(Result::ok)
        .filter(|path| !path.starts_with(&history) && path.is_file())
        .map(|path| std::fs::read_to_string(&path).unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n")
}

fn error_code(record: &Value) -> Option<u64> {
    record.pointer("/error/code").and_then(Value::as_u64)
}

fn error_type(record: &Value) -> Option<&str> {
    record.pointer("/error/type").and_then(Value::as_str)
}

fn record_status(record: &Value) -> Option<u64> {
    record.get("status").and_then(Value::as_u64)
}

fn content_chunk_count(record: &Value) -> usize {
    let Some(responses) = record.get("responses").and_then(Value::as_array) else {
        return 0;
    };
    let mut n = 0;
    for resp in responses {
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
            let trimmed = raw.trim();
            if trimmed == "[DONE]" {
                continue;
            }
            if let Ok(obj) = serde_json::from_str::<Value>(trimmed)
                && packet_has_content(&obj)
            {
                n += 1;
            }
        }
    }
    n
}

/// True when a streamed data line carries generated-token content. OpenAI
/// streaming puts it at `/choices/0/delta/content`; Ollama's native NDJSON
/// dialects use `/response` (`/api/generate`) and `/message/content`
/// (`/api/chat`). A packet with none of those pointers, with the pointer
/// present but null, or with an empty string, is framing only and is not
/// counted as a content chunk. The empty-string case is the terminal
/// `done: true` line both Ollama streams end with, which the mock builds with
/// an empty `response`/`message.content`; counting it would report `osl + 1`
/// content chunks for every successful native request.
fn packet_has_content(line: &Value) -> bool {
    ["/choices/0/delta/content", "/response", "/message/content"]
        .iter()
        .filter_map(|pointer| line.pointer(pointer))
        .any(|content| content.as_str().is_some_and(|text| !text.is_empty()))
}

#[test]
fn content_chunk_counting_ignores_empty_and_absent_content() {
    // A real generated-token line for each dialect is content.
    for line in [
        json!({"choices": [{"delta": {"content": " tok0"}}]}),
        json!({"model": "m", "response": " tok0", "done": false}),
        json!({"model": "m", "message": {"role": "assistant", "content": " tok0"}, "done": false}),
    ] {
        assert!(packet_has_content(&line), "{line}");
    }
    // A whitespace-only token is still generated content, not framing.
    for line in [
        json!({"choices": [{"delta": {"content": " "}}]}),
        json!({"model": "m", "response": " ", "done": false}),
        json!({"model": "m", "message": {"role": "assistant", "content": " "}, "done": false}),
    ] {
        assert!(packet_has_content(&line), "{line}");
    }
    // The terminal `done: true` line of both Ollama dialects carries an empty
    // string, and the OpenAI terminal chunk carries no content at all: neither
    // is a content chunk.
    for line in [
        json!({"model": "m", "response": "", "done": true, "done_reason": "stop"}),
        json!({"model": "m", "message": {"role": "assistant", "content": ""}, "done": true}),
        json!({"choices": [{"delta": {"role": "assistant"}, "finish_reason": "stop"}]}),
        json!({"choices": [{"delta": {"content": null}}]}),
        json!({"model": "m", "response": null, "done": true}),
        json!({"error": "mock midstream NDJSON error"}),
        json!({"model": "m", "done": true}),
    ] {
        assert!(!packet_has_content(&line), "{line}");
    }
}

fn error_cfg() -> MockServerConfig {
    MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        ..MockServerConfig::default()
    }
}

async fn redirect_server(router: Router) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind redirect fixture");
    let address = listener.local_addr().expect("fixture address");
    let server = tokio::spawn(async move {
        axum::serve(listener, router)
            .await
            .expect("serve redirect fixture");
    });
    (address, server)
}

fn redirect_profile_args(address: std::net::SocketAddr, extra: &str) -> String {
    format!(
        "--model gpt-4 --url http://{address}/v1/chat/completions \
         --endpoint-type chat --request-count 1 --concurrency 1 --workers-max 1 \
         --isl 8 --osl 4 --osl-stddev 0 --export-level raw --ui none {extra}"
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[cfg(target_os = "linux")]
async fn oracle_tcp_refusal_artifacts() {
    let corpus: Value = serde_json::from_str(include_str!(
        "../../../../contracts/errors/from_exception.json"
    ))
    .unwrap();
    let mut expected = corpus["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "connect_refused")
        .unwrap()["oracle"]
        .clone();
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = socket.local_addr().unwrap();
    for key in ["message", "cause"] {
        expected[key] = json!(
            expected[key]
                .as_str()
                .unwrap()
                .replace("port=8000", &format!("port={}", address.port()))
                .replace(", 8000)", &format!(", {})", address.port()))
        );
    }
    let harness = AIPerfHarness::new_with(error_cfg()).await;
    let result = harness.run_timeout(&format!(
        "{} --tokenizer builtin --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry",
        redirect_profile_args(address, "")), 60);
    assert_eq!(result.exit_code, 1, "{}", result.stderr);
    let raw = result.artifacts.raw_records();
    assert_eq!(raw.len(), 1);
    // Both artifact projections omit absent codes; retain the captured oracle
    // fixture unchanged and normalize only this projection expectation.
    if expected.get("code").is_some_and(Value::is_null) {
        expected.as_object_mut().unwrap().remove("code");
    }
    assert_eq!(raw[0]["error"], expected);
    assert_eq!(result.artifacts.jsonl()[0]["error"], expected);
    drop(socket);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn oracle_error_object_artifacts() {
    let corpus: Value = serde_json::from_str(include_str!(
        "../../../../contracts/errors/from_exception.json"
    ))
    .unwrap();
    let harness = AIPerfHarness::new_with(error_cfg()).await;
    for case in corpus["cases"].as_array().unwrap().iter().filter(|case| {
        matches!(
            case["name"].as_str(),
            Some("sse_plain" | "sse_quote" | "sse_cap" | "http" | "timeout" | "cancelled")
        )
    }) {
        let name = case["name"].as_str().unwrap().to_owned();
        let mut expected = case["oracle"].clone();
        // Deliberate security divergence: direct body text is not
        // repr-wrapped/capped, but credentials still cannot be persisted.
        expected["message"] = json!(aiperf_core::model::exchange::redact::redact_error_detail(
            expected["message"].as_str().unwrap()
        ));
        let response_case = case.clone();
        let route_name = name.clone();
        let router = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let case = response_case.clone();
                let name = route_name.clone();
                async move {
                    if name == "timeout" || name == "cancelled" {
                        std::future::pending::<()>().await;
                    }
                    if name == "http" {
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            [(header::CONTENT_TYPE, "text/plain")],
                            case["oracle"]["message"].as_str().unwrap().to_owned(),
                        );
                    }
                    let detail = case["input"]["message"]
                        .as_str()
                        .unwrap()
                        .strip_prefix("Error occurred in SSE response: ")
                        .unwrap();
                    let body = format!(
                        "data: {}\n\n",
                        json!({"error":{"message":detail,"code":429}})
                    );
                    (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, "text/event-stream")],
                        body,
                    )
                }
            }),
        );
        let (address, server) = redirect_server(router).await;
        let extra = match name.as_str() {
            "timeout" => "--request-timeout-seconds 0.1",
            "cancelled" => "--request-cancellation-rate 100 --request-cancellation-delay 0.1234",
            "http" => "",
            _ => "--streaming",
        };
        let result = harness.run_timeout_in_artifact_dir(
            &format!("{} --tokenizer builtin --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry", redirect_profile_args(address, extra)),
            60, &harness.artifact_path().join(format!("oracle-{name}")),
        );
        server.abort();
        assert_eq!(
            result.exit_code, 1,
            "{name}: {}\n{}",
            result.stdout, result.stderr
        );
        let raw = result.artifacts.raw_records();
        assert_eq!(raw.len(), 1, "{name}: {raw:?}");
        // Raw and profile projections both omit absent codes. Normalize the
        // expectation before either comparison, not the captured oracle file.
        if expected.get("code").is_some_and(Value::is_null) {
            expected.as_object_mut().unwrap().remove("code");
        }
        assert_eq!(raw[0]["error"], expected, "{name}: raw record error");
        let records = result.artifacts.jsonl();
        assert_eq!(records.len(), 1, "{name}: {records:?}");
        assert_eq!(
            records[0]["error"], expected,
            "{name}: profile record error"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn unsigned_same_origin_redirect_records_final_chat_response() {
    let hits = Arc::new(AtomicUsize::new(0));
    let final_hits = hits.clone();
    let router = Router::new()
        .route(
            "/v1/chat/completions",
            post(|| async {
                let body = futures::stream::once(async {
                    Ok::<_, std::io::Error>(bytes::Bytes::from_static(b"partial"))
                })
                .chain(futures::stream::pending());
                (
                    StatusCode::TEMPORARY_REDIRECT,
                    [(header::LOCATION, "/final")],
                    Body::from_stream(body),
                )
            }),
        )
        .route(
            "/final",
            post(move || {
                let final_hits = final_hits.clone();
                async move {
                    final_hits.fetch_add(1, Ordering::SeqCst);
                    axum::Json(json!({
                        "id": "redirected-chat",
                        "object": "chat.completion",
                        "model": "gpt-4",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "redirected"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
                    }))
                }
            }),
        );
    let (address, server) = redirect_server(router).await;
    let harness = AIPerfHarness::new().await;
    let result = harness.run_timeout(&redirect_profile_args(address, ""), 60);
    server.abort();
    assert!(result.success(), "stderr: {}", result.stderr);
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 1, "{records:?}");
    assert_eq!(record_status(&records[0]), Some(200));
    assert!(record_error(&records[0]).is_none(), "{}", records[0]);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    let body = records[0]
        .pointer("/responses/0/text")
        .and_then(Value::as_str);
    let body: Value = serde_json::from_str(body.expect("raw response text")).unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "redirected");
}

#[tokio::test(flavor = "multi_thread")]
async fn cross_origin_authorization_redirect_fails_without_contacting_destination() {
    let hits = Arc::new(AtomicUsize::new(0));
    let destination_hits = hits.clone();
    let destination = Router::new().route(
        "/steal",
        post(move || {
            let destination_hits = destination_hits.clone();
            async move {
                destination_hits.fetch_add(1, Ordering::SeqCst);
                StatusCode::OK
            }
        }),
    );
    let (destination_address, destination_server) = redirect_server(destination).await;
    let origin = Router::new().route(
        "/v1/chat/completions",
        post(move || async move {
            (
                StatusCode::TEMPORARY_REDIRECT,
                [(
                    header::LOCATION,
                    format!("http://{destination_address}/steal?token=private-location"),
                )],
            )
        }),
    );
    let (origin_address, origin_server) = redirect_server(origin).await;
    let harness = AIPerfHarness::new().await;
    let result = harness.run(&redirect_profile_args(origin_address, "--api-key secret"));
    origin_server.abort();
    destination_server.abort();
    assert!(!result.success(), "redirect refusal must fail the run");
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 1, "{records:?}");
    assert_eq!(record_status(&records[0]), Some(307));
    assert_eq!(error_type(&records[0]), Some("Temporary Redirect"));
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    assert!(
        !records[0].to_string().contains("secret"),
        "raw artifact must not expose Authorization"
    );
    assert!(
        !records[0].to_string().contains("private-location"),
        "raw artifact must not expose the refused Location query"
    );
    assert!(
        !record_error(&records[0])
            .expect("redirect error")
            .to_string()
            .contains("private-location"),
        "error diagnostic must not expose the refused Location query"
    );
    for output in [&result.stdout, &result.stderr] {
        assert!(
            !output.contains("private-location"),
            "console output must not expose the refused Location query: {output}"
        );
        assert!(
            !output.contains("secret"),
            "console output must not expose Authorization: {output}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn terminal_multiple_choices_redacts_location_in_raw_artifact() {
    let hits = Arc::new(AtomicUsize::new(0));
    let destination_hits = hits.clone();
    let router = Router::new()
        .route(
            "/v1/chat/completions",
            post(|| async {
                (
                    StatusCode::MULTIPLE_CHOICES,
                    [(header::LOCATION, "/other?token=private-location")],
                )
            }),
        )
        .route(
            "/other",
            post(move || {
                let destination_hits = destination_hits.clone();
                async move {
                    destination_hits.fetch_add(1, Ordering::SeqCst);
                    StatusCode::OK
                }
            }),
        );
    let (address, server) = redirect_server(router).await;
    let harness = AIPerfHarness::new().await;
    let result = harness.run(&redirect_profile_args(address, ""));
    server.abort();
    assert!(!result.success(), "terminal 300 must fail the run");
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 1, "{records:?}");
    assert_eq!(record_status(&records[0]), Some(300));
    assert_eq!(error_type(&records[0]), Some("Multiple Choices"));
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    assert!(
        !records[0].to_string().contains("private-location"),
        "terminal Location query must not be exported"
    );
    for output in [&result.stdout, &result.stderr] {
        assert!(
            !output.contains("private-location"),
            "console output must not expose the terminal Location query: {output}"
        );
    }
}

#[tokio::test]
async fn injected_429_status_code_shows_in_raw_records() {
    let mut cfg = error_cfg();
    cfg.error_rate = 45.0;
    cfg.error_status_codes = vec![429];
    cfg.error_retry_after = 3;

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat \
         --request-count 40 --concurrency 4 --workers-max 1 \
         --random-seed 7 --export-level raw --ui simple",
        h.mock.url,
    ));
    assert!(r.success(), "stderr: {}", r.stderr);

    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        40,
        "expected 40 raw records (mix of ok + error)"
    );

    let errored: Vec<&Value> = records
        .iter()
        .filter(|r| record_error(r).is_some())
        .collect();
    let ok: Vec<&Value> = records
        .iter()
        .filter(|r| record_error(r).is_none())
        .collect();

    assert!(
        !errored.is_empty(),
        "expected at least one injected error at error-rate 45%"
    );
    assert!(
        !ok.is_empty(),
        "expected at least one success at error-rate 45% (proves a real mix, not all-error)"
    );

    for rec in &errored {
        assert_eq!(
            error_code(rec),
            Some(429),
            "errored record must carry the injected 429 code, got {:?}\n{rec}",
            error_code(rec)
        );
        assert_eq!(
            error_type(rec),
            Some("Too Many Requests"),
            "429 must classify as an HTTP transport error\n{rec}"
        );
        assert_eq!(
            record_status(rec),
            Some(429),
            "errored record status must be 429\n{rec}"
        );
    }

    assert!(
        records
            .iter()
            .all(|r| error_code(r) != Some(500) && record_status(r) != Some(500)),
        "configured status selection must not emit an unconfigured 500"
    );
}

#[tokio::test]
async fn injected_status_code_menu_is_walked() {
    let mut cfg = error_cfg();
    cfg.error_rate = 100.0;
    cfg.error_status_codes = vec![429, 503, 400];

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat \
         --request-count 30 --concurrency 4 --workers-max 1 \
         --random-seed 7 --export-level raw --ui simple",
        h.mock.url,
    ));
    // Every request errored, so the run legitimately exits non-zero. The raw
    // records must still be written, which is what this test is about.
    assert_ne!(
        r.exit_code, 0,
        "a 100% error-rate run must exit non-zero; stderr: {}",
        r.stderr
    );

    let records = r.artifacts.raw_records();
    assert!(
        !records.is_empty(),
        "raw records must be written even when every request errors; stderr: {}",
        r.stderr
    );

    let mut seen = std::collections::BTreeSet::new();
    for rec in &records {
        let code = error_code(rec)
            .unwrap_or_else(|| panic!("every record should be errored at 100% error-rate\n{rec}"));
        assert!(
            [429u64, 503, 400].contains(&code),
            "injected code {code} not in the configured menu {{429,503,400}}\n{rec}"
        );
        seen.insert(code);
    }
    assert!(
        seen.len() >= 2,
        "expected the seeded selection to walk >1 menu code, saw {seen:?}"
    );
}

#[tokio::test]
async fn midstream_sse_error_truncates_record_and_run_completes() {
    let mut cfg = error_cfg();
    cfg.error_midstream_rate = 0.5;

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --output-tokens-mean 20 --output-tokens-stddev 0 \
         --request-count 24 --concurrency 4 --workers-max 1 \
         --random-seed 7 --export-level raw --ui simple",
        h.mock.url,
    ));
    assert!(
        r.success(),
        "run with mid-stream errors should still complete; stderr: {}",
        r.stderr
    );
    assert!(
        !r.artifacts.json().is_null(),
        "a summary report (profile_export_aiperf.json) must be written"
    );

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 24, "expected 24 raw records");

    let errored: Vec<&Value> = records
        .iter()
        .filter(|r| record_error(r).is_some())
        .collect();
    let ok: Vec<&Value> = records
        .iter()
        .filter(|r| record_error(r).is_none())
        .collect();

    assert!(
        !errored.is_empty(),
        "expected at least one mid-stream SSE error at rate 0.5"
    );
    assert!(
        !ok.is_empty(),
        "expected at least one full streaming success at rate 0.5"
    );

    for rec in &errored {
        assert_eq!(
            error_type(rec),
            Some("SSEResponseError"),
            "mid-stream failure must classify as an SSE response error\n{rec}"
        );
        assert_eq!(
            error_code(rec),
            Some(502),
            "SSE error carries pseudo-status 502\n{rec}"
        );
        let chunks = content_chunk_count(rec);
        assert!(
            (1..=3).contains(&chunks),
            "truncated record should carry 1..=3 partial content chunks, got {chunks}\n{rec}"
        );
    }

    for rec in &ok {
        assert_eq!(
            content_chunk_count(rec),
            20,
            "successful streaming record should carry the full 20-token output\n{rec}"
        );
    }
}

#[tokio::test]
async fn ollama_midstream_error_lines_fail_native_requests() {
    for endpoint in ["ollama_generate", "ollama_chat"] {
        let mut cfg = error_cfg();
        cfg.error_midstream_rate = 0.5;
        let h = AIPerfHarness::new_with(cfg).await;
        let r = h.run(&format!(
            "--model gpt-4 --url {} --endpoint-type {endpoint} --streaming \
             --output-tokens-mean 20 --output-tokens-stddev 0 \
             --request-count 24 --concurrency 1 --workers-max 1 \
             --random-seed 7 --export-level raw --ui simple",
            h.mock.url,
        ));
        assert!(r.success(), "{endpoint}: {}", r.stderr);
        let records = r.artifacts.raw_records();
        assert_eq!(records.len(), 24);
        let failed: Vec<_> = records
            .iter()
            .filter(|rec| record_error(rec).is_some())
            .collect();
        assert!(!failed.is_empty(), "the fault draw must emit error lines");
        assert!(
            failed.len() < records.len(),
            "the control draw must also succeed"
        );
        for record in failed {
            assert_eq!(record_status(record), Some(200));
            assert_eq!(error_type(record), Some("SSEResponseError"));
            assert_eq!(error_code(record), Some(502));
            assert!((1..=3).contains(&content_chunk_count(record)), "{record}");
        }
    }
}

#[tokio::test]
async fn midstream_structured_sse_error_fails_request() {
    // A server that hits a mid-generation failure (GPT-OSS Harmony
    // parser error) sends an OpenAI-compatible structured error envelope
    // `data: {"error": {...}}` inside the already-started HTTP-200 SSE stream,
    // followed by `data: [DONE]`. The request must be classified as a failure —
    // the partial response is retained on the record but must not count as a
    // success.
    let mut cfg = error_cfg();
    cfg.error_midstream_structured_rate = 0.5;

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --output-tokens-mean 20 --output-tokens-stddev 0 \
         --request-count 24 --concurrency 4 --workers-max 1 \
         --random-seed 7 --export-level raw --ui simple",
        h.mock.url,
    ));
    assert!(
        r.success(),
        "run with mid-stream structured errors should still complete; stderr: {}",
        r.stderr
    );

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 24, "expected 24 raw records");

    let errored: Vec<&Value> = records
        .iter()
        .filter(|r| record_error(r).is_some())
        .collect();
    let ok: Vec<&Value> = records
        .iter()
        .filter(|r| record_error(r).is_none())
        .collect();

    assert!(
        !errored.is_empty(),
        "expected at least one mid-stream structured SSE error at rate 0.5"
    );
    assert!(
        !ok.is_empty(),
        "expected at least one full streaming success at rate 0.5"
    );

    for rec in &errored {
        assert_eq!(
            record_status(rec),
            Some(200),
            "the structured error arrives inside an HTTP-200 stream\n{rec}"
        );
        assert_eq!(
            error_type(rec),
            Some("SSEResponseError"),
            "structured mid-stream failure must classify as an SSE response error\n{rec}"
        );
        assert_eq!(
            error_code(rec),
            Some(500),
            "the envelope's own 500 code must be preserved\n{rec}"
        );
        let chunks = content_chunk_count(rec);
        assert!(
            (1..=3).contains(&chunks),
            "failed record should carry 1..=3 partial content chunks, got {chunks}\n{rec}"
        );
    }

    for rec in &ok {
        assert_eq!(
            content_chunk_count(rec),
            20,
            "successful streaming record should carry the full 20-token output\n{rec}"
        );
    }
}

#[tokio::test]
async fn deep_structured_sse_error_exports_the_recursion_limit_escape() {
    // An error value nested past the oracle's 254-level
    // orjson.dumps budget escapes as the oracle's uncaught
    // `TypeError("Recursion limit reached")`, not an `SSEResponseError`. The
    // exported record is the artifact-boundary proof: type `TypeError`, no
    // `code` key (the raw projection omits absent optional error fields, as
    // `oracle_error_object_artifacts` documents against the captured oracle
    // corpus), the exception repr without the `Error occurred in SSE
    // response:` prefix, and a one-element `["TypeError"]` cause chain —
    // while the delivered content prefix stays on the record.
    let mut cfg = error_cfg();
    cfg.error_midstream_structured_rate = 0.5;
    cfg.error_midstream_structured_depth = 300;

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --output-tokens-mean 20 --output-tokens-stddev 0 \
         --request-count 24 --concurrency 4 --workers-max 1 \
         --random-seed 7 --export-level raw --ui simple",
        h.mock.url,
    ));
    assert!(
        r.success(),
        "run with deep structured errors should still complete; stderr: {}",
        r.stderr
    );

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 24, "expected 24 raw records");

    let errored: Vec<&Value> = records
        .iter()
        .filter(|r| record_error(r).is_some())
        .collect();
    assert!(
        !errored.is_empty(),
        "expected at least one deep structured SSE error at rate 0.5"
    );

    for rec in &errored {
        assert_eq!(
            record_status(rec),
            Some(200),
            "the deep structured error arrives inside an HTTP-200 stream\n{rec}"
        );
        assert_eq!(
            error_type(rec),
            Some("TypeError"),
            "the depth escape exports the oracle's uncaught-TypeError type name\n{rec}"
        );
        assert_eq!(
            rec.pointer("/error/code"),
            None,
            "the depth escape is code-less: the key is omitted, never null\n{rec}"
        );
        assert_eq!(
            rec.pointer("/error/message").and_then(Value::as_str),
            Some("TypeError('Recursion limit reached')"),
            "the depth escape message is a TypeError repr\n{rec}"
        );
        assert_eq!(
            rec.pointer("/error/cause_chain"),
            Some(&json!(["TypeError"])),
            "the depth escape's cause chain names the oracle's type\n{rec}"
        );
        let chunks = content_chunk_count(rec);
        assert!(
            (1..=3).contains(&chunks),
            "failed record should carry 1..=3 partial content chunks, got {chunks}\n{rec}"
        );
    }

    // The causal metadata reaches the SUMMARY surface, not just the
    // per-record one — the grouped `error_summary` entry for the depth escape
    // keeps the bounded cause chain alongside code/type/message.
    let summary = r.artifacts.json();
    let groups = summary["error_summary"]
        .as_array()
        .expect("summary error groups");
    let escape = groups
        .iter()
        .find(|group| group["error_details"]["type"] == "TypeError")
        .expect("a summary error group for the depth escape");
    assert_eq!(
        escape["error_details"]["cause_chain"],
        json!(["TypeError"]),
        "the summary group keeps the depth escape's cause chain\n{escape}"
    );
}

// One composed response reaches actual local and distributed default surfaces.
// Literal LF, escaped quotes and the terminal backslash are server bytes, not
// serialized spellings. The unterminated query must remain at end of body.
const COMPOSED_ERROR_SECRETS: &str = concat!(
    " https://split-user:private-prefix\nsplit-secret@host.test/v1 ",
    "?opaque='private-query\nmultiline-query-tail' ",
    "password=\"prefix\\\" escaped-secret-tail\" ",
    "Cookie: first=cookie-secret-a; second=cookie-secret-b\n",
    "Set-Cookie: first=cookie-secret-c; second=cookie-secret-d; HttpOnly\n",
    "Authorization Bearer parity-auth-secret\n",
    "invalid authorization bearer parity-auth-secret\n",
    "x-api-key parity-api-key-secret\n",
    "ocp-apim-subscription-key parity-subscription-secret\n",
    "cookie session=parity-cookie-secret\n",
    "Set-Cookie sid=parity-set-cookie-secret\n",
    "x_authorization: Bearer parity-auth-secret\n",
    // A hyphenated name the crate's own header classifier calls sensitive but
    // the bounded assignment list does not name. The bare-vendor path above is
    // already covered; this closes the classified-name path on real artifacts.
    "X-Tenant-Credential: parity-classified-secret\n",
    r#"token=\"parity-escaped-quote-secret\""#,
    "\nHost: host.test\n",
    "Authorization: Bearer auth-secret-prefix\n auth-secret-tail\n",
    "X-Request-ID: component-42 with readable prose",
    " https://host.test/v1?opaque=\"terminal-backslash-secret\\",
);
const ERROR_SECRET_SENTINELS: &[&str] = &[
    "private-query",
    "private-credential",
    "private-user",
    "quoted-user",
    "credential-tail",
    "quoted-query-tail",
    "split-user",
    "private-prefix",
    "split-secret",
    "multiline-query-tail",
    "escaped-secret-tail",
    "cookie-secret-a",
    "cookie-secret-b",
    "cookie-secret-c",
    "cookie-secret-d",
    "auth-secret-prefix",
    "auth-secret-tail",
    "terminal-backslash-secret",
    "parity-auth-secret",
    "parity-api-key-secret",
    "parity-subscription-secret",
    "parity-cookie-secret",
    "parity-set-cookie-secret",
    "parity-escaped-quote-secret",
    "parity-classified-secret",
];

/// Inspect actual default-export artifacts, not raw-mode records or archived runs.
/// The ERROR line carrying the oracle's primary reason for a run in which all
/// `count` inference requests failed.
///
/// Local and distributed controller terminals project the same primary ERROR
/// sentence without leaking the native diagnostic code into that sentence.
fn all_failed_primary_line(stdout: &str, count: u64) -> Option<&str> {
    let primary =
        format!("All {count} inference request(s) failed; no successful responses were collected.");
    stdout
        .lines()
        .find(|line| line.contains(" ERROR ") && line.contains(&primary))
}

fn assert_default_failure_fidelity(
    result: &RunResult,
    count: u64,
    code: Option<u64>,
    kind: &str,
    cause: &str,
    inspect_records: bool,
) {
    assert_eq!(
        result.exit_code, 1,
        "stdout: {}\nstderr: {}",
        result.stdout, result.stderr
    );
    let path = result.artifacts.dir.join("aiperf-v2.json");
    assert!(
        path.is_absolute() && path.is_file(),
        "missing named failure artifact; stdout: {}\nstderr: {}",
        result.stdout,
        result.stderr
    );
    // The failed run's primary guidance is the ERROR log line on stdout, like
    // the oracle's console handler. It is the oracle's controller reason for a
    // pure all-failed run: no native cause prose and no artifact pointer. The
    // peer cause and its redaction are pinned on the structured native,
    // summary, record and log fields below instead.
    let terminal = all_failed_primary_line(&result.stdout, count)
        .unwrap_or_else(|| panic!("no all-failed ERROR line on stdout: {}", result.output()));
    for stale in ["Top cause(s):", "Details:", "AIPerf run failed: Top"] {
        assert!(
            !terminal.contains(stale),
            "primary all-failed reason carries native detail prose {stale:?}: {terminal}"
        );
    }
    // Every request failed: like the oracle, no metrics summary prints and
    // the exit-errors panel carries the failure's primary reason. The panel
    // wraps its reason like the oracle's textwrap, so the exact reason is
    // pinned on the unwrapped ERROR line above.
    assert!(
        result.stdout.contains("AIPerf System Exit Errors") && result.stdout.contains("Reason:"),
        "failed-run exit-errors panel was suppressed: {}",
        result.stdout
    );
    assert!(
        result
            .artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_none(),
        "detail must not implicitly enable raw exports"
    );

    let native = result.artifacts.native_json();
    assert_eq!(native["summary"]["was_cancelled"], false);
    let groups = native["errors"].as_array().expect("native grouped errors");
    let groups_len = groups.len();
    assert!(!groups.is_empty());
    assert_eq!(
        groups
            .iter()
            .map(|group| group["count"].as_u64().unwrap())
            .sum::<u64>(),
        count
    );
    for group in groups {
        assert_eq!(group["type"], kind);
        assert!(
            !group["message"]
                .as_str()
                .unwrap()
                .contains(['\u{1b}', '\u{009b}'])
        );
        assert_eq!(group["code"].as_u64(), code);
        assert!(
            group["message"].as_str().unwrap().contains(cause),
            "{group}"
        );
    }
    for name in [
        "profile_export_aiperf.json",
        "profile_export_aiperf.csv",
        "profile_export_console.txt",
    ] {
        assert!(
            !result.artifacts.dir.join(name).exists(),
            "the all-failed oracle guard must skip {name}"
        );
    }
    if inspect_records {
        let records = result.artifacts.jsonl();
        assert_eq!(records.len(), count as usize);
        let mut workers = std::collections::BTreeSet::new();
        for record in &records {
            assert_eq!(error_type(record), Some(kind), "{record}");
            assert_eq!(error_code(record), code, "{record}");
            assert!(record["error"]["message"].as_str().unwrap().contains(cause));
            workers.insert(record["metadata"]["worker_id"].as_str().unwrap());
            for raw_field in [
                "payload",
                "responses",
                "request_headers",
                "response_headers",
            ] {
                assert!(
                    record.get(raw_field).is_none(),
                    "raw field {raw_field} leaked into records"
                );
            }
        }
        // The default worker count is `max(1, int(cpus * 0.75) - 1)` (capped by
        // the run's concurrency), so default sharding exists only from 4 CPUs
        // up; a 2 vCPU runner legitimately resolves to a single worker.
        if default_workers_can_shard() {
            assert!(
                workers.len() > 1,
                "default worker sharding was not exercised: {workers:?}"
            );
        }
        eprintln!("default error fidelity inspected {count} records on worker labels {workers:?}");
    }
    // The run log is the fourth required surface. The classified
    // code/type/message must survive into `logs/aiperf.log` at normal
    // verbosity for every failed run — all-failed and mixed-success alike.
    let log = run_logs(&result.artifacts);
    assert!(
        log.contains("request error group"),
        "run log carries no classified error group; artifacts: {}",
        result.artifacts.dir.display()
    );
    let log_groups: Vec<&str> = log
        .lines()
        .filter(|line| line.contains("request error group"))
        .collect();
    // At least one classified group line per native error group: a
    // distributed run's log also carries each worker slice's own copy of
    // its groups, so the count is a lower bound, not an exact equality.
    assert!(
        log_groups.len() >= groups_len,
        "run log must carry at least one classified group line per native error group: {log}"
    );
    // A redacted message can carry retained newlines, so its log rendering
    // spans lines: match against the whitespace-normalized log, not per line.
    let log_flat = log.split_whitespace().collect::<Vec<_>>().join(" ");
    for group in native["errors"].as_array().expect("native grouped errors") {
        let message = group["message"].as_str().expect("grouped message");
        let flat_message = message.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            log_flat.contains(&flat_message),
            "classified group missing from the run log\n  expected message: {flat_message:?}\n  log: {log}"
        );
    }
    let surfaces = [
        result.stdout.clone(),
        result.stderr.clone(),
        native.to_string(),
        log,
    ];
    for surface in surfaces {
        for &secret in ERROR_SECRET_SENTINELS {
            assert!(!surface.contains(secret), "error detail leaked {secret}");
        }
    }
    if inspect_records {
        let rows = serde_json::to_string(&result.artifacts.jsonl()).unwrap();
        for &secret in ERROR_SECRET_SENTINELS {
            assert!(!rows.contains(secret), "default records leaked {secret}");
        }
    }
}

fn default_error_profile_args(address: std::net::SocketAddr, extra: &str) -> String {
    default_error_profile_url_args(&format!("http://{address}"), extra)
}

fn default_error_profile_url_args(origin: &str, extra: &str) -> String {
    // No --export-level or --workers-max: prove the actual product defaults.
    format!(
        "--model gpt-4 --url {origin}/v1/chat/completions \
             --endpoint-type chat --request-count 16 --concurrency 4 \
             --isl 8 --osl 4 --osl-stddev 0 --ui none {extra}"
    )
}

/// One wire-level fault a raw-TCP fixture answers every connection with.
#[derive(Debug, Clone, Copy)]
enum WireFault {
    /// Read the request, then close before any response byte.
    CloseBeforeHead,
    /// Read the request, then reset the connection (`SO_LINGER` 0).
    ResetBeforeHead,
    /// Answer with a status line that is not valid HTTP.
    MalformedStatus,
    /// Declare a 100-byte body, send 5 bytes, close.
    TruncatedLength,
    /// Start a chunked SSE stream with one content frame, then close.
    TruncatedSse,
    /// Answer a TLS ClientHello with a plaintext HTTP response.
    PlaintextToTls,
}

async fn read_request_head_and_body(stream: &mut tokio::net::TcpStream) -> Option<()> {
    use tokio::io::AsyncReadExt;
    let mut bytes = Vec::new();
    let header_end = loop {
        let mut chunk = [0; 4096];
        let count = stream.read(&mut chunk).await.ok()?;
        if count == 0 {
            return None;
        }
        bytes.extend_from_slice(&chunk[..count]);
        if let Some(offset) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
            break offset + 4;
        }
    };
    let headers = String::from_utf8_lossy(&bytes[..header_end]).into_owned();
    let length: usize = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse().ok())?
        })
        .unwrap_or(0);
    while bytes.len() < header_end + length {
        let mut chunk = [0; 4096];
        let count = stream.read(&mut chunk).await.ok()?;
        if count == 0 {
            return None;
        }
        bytes.extend_from_slice(&chunk[..count]);
    }
    Some(())
}

async fn answer_with_fault(mut stream: tokio::net::TcpStream, fault: WireFault) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    if let WireFault::PlaintextToTls = fault {
        let mut hello = [0; 512];
        let _ = stream.read(&mut hello).await;
        let _ = stream
            .write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
            .await;
        return;
    }
    if read_request_head_and_body(&mut stream).await.is_none() {
        return;
    }
    let reply: &[u8] = match fault {
        WireFault::CloseBeforeHead | WireFault::PlaintextToTls => return,
        WireFault::ResetBeforeHead => {
            let _ = stream.set_zero_linger();
            return;
        }
        WireFault::MalformedStatus => b"HTTP/1.1 abc garbage\r\n\r\n",
        WireFault::TruncatedLength => {
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{\"a\":"
        }
        WireFault::TruncatedSse => {
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n\
              30\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n\r\n"
        }
    };
    let _ = stream.write_all(reply).await;
    let _ = stream.flush().await;
}

async fn wire_fault_server(
    fault: WireFault,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind wire-fault fixture");
    let address = listener.local_addr().expect("fixture address");
    let server = tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            tokio::spawn(answer_with_fault(stream, fault));
        }
    });
    (address, server)
}

/// Each wire fault exports the exception class the pinned oracle's aiohttp
/// client reported for the same fault (probed against raw fault servers):
/// the error type is the oracle's, while the kind — and so retry and suite
/// classification — is unchanged.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wire_faults_export_the_oracle_exception_class() {
    for (fault, scheme, extra, kind, cause) in [
        (
            WireFault::CloseBeforeHead,
            "http",
            "",
            "ServerDisconnectedError",
            "connection closed before message completed",
        ),
        (
            WireFault::ResetBeforeHead,
            "http",
            "",
            "ClientOSError",
            "send: ",
        ),
        (
            WireFault::MalformedStatus,
            "http",
            "",
            "ClientResponseError",
            "send: ",
        ),
        (
            WireFault::TruncatedLength,
            "http",
            "",
            "ClientPayloadError",
            "error reading a body from connection",
        ),
        (
            WireFault::TruncatedSse,
            "http",
            "--streaming",
            "ClientPayloadError",
            "error reading a body from connection",
        ),
        (
            WireFault::PlaintextToTls,
            "https",
            "",
            "ClientConnectorSSLError",
            "TLS handshake to",
        ),
    ] {
        let (address, server) = wire_fault_server(fault).await;
        let harness = AIPerfHarness::new().await;
        let result = harness.run_timeout(
            &default_error_profile_url_args(&format!("{scheme}://{address}"), extra),
            90,
        );
        server.abort();
        eprintln!("wire fault {fault:?} -> expecting {kind}");
        assert_default_failure_fidelity(&result, 16, None, kind, cause, true);
    }
}

/// An unresolvable host is the oracle's `ClientConnectorDNSError`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dns_failure_exports_the_oracle_exception_class() {
    let harness = AIPerfHarness::new().await;
    let result = harness.run_timeout(
        &default_error_profile_url_args("http://aiperf-e2e-unresolvable.invalid:80", ""),
        90,
    );
    assert_default_failure_fidelity(&result, 16, None, "ClientConnectorDNSError", "dns: ", true);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_error_fidelity_http_auth_and_server_failures_without_raw() {
    for (status, cause) in [
        (StatusCode::UNAUTHORIZED, "authentication rejected"),
        (StatusCode::INTERNAL_SERVER_ERROR, "inference server failed"),
    ] {
        let body = format!(
            "{cause}: https://private-user:private-credential@host.test/v1?opaque=private-query //private-user:private-credential@host.test/v1 https://quoted-user:private'credential-tail@host.test/v1?opaque='private-query with quoted-query-tail' //quoted-user:private'credential-tail@host.test/http://other.test //quoted-user:private'credential-tail@host.test/v1?next=https://other.test&opaque='private-query with quoted-query-tail' /v1?opaque=private-query \u{1b}[2J {COMPOSED_ERROR_SECRETS}"
        );
        let router = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let body = body.clone();
                async move { (status, body) }
            }),
        );
        let (address, server) = redirect_server(router).await;
        let harness = AIPerfHarness::new().await;
        let result = harness.run_timeout(&default_error_profile_args(address, ""), 60);
        server.abort();
        assert_default_failure_fidelity(
            &result,
            16,
            Some(u64::from(status.as_u16())),
            status.canonical_reason().unwrap(),
            cause,
            true,
        );
        assert!(
            result
                .artifacts
                .native_json()
                .to_string()
                .contains("component-42 with readable prose")
        );
        assert!(
            result
                .artifacts
                .native_json()
                .to_string()
                .contains("host.test")
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn authorization_prose_keeps_structural_details_pointer_local_and_distributed() {
    for body in [
        "401 Authorization Required",
        "Authorization header is missing",
    ] {
        let requests = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&requests);
        let router = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                seen.fetch_add(1, Ordering::SeqCst);
                async move { (StatusCode::UNAUTHORIZED, body) }
            }),
        );
        let (address, server) = redirect_server(router).await;
        for extra in ["--workers-max 1", "--worker-groups 2 --workers-max 2"] {
            let h = AIPerfHarness::new().await;
            let result = h.run_timeout(&format!(
                "--model mock-model --tokenizer builtin --url http://{address}/v1/chat/completions \
                 --endpoint-type chat --request-count 4 --concurrency 2 --isl 8 --osl 1 \
                 --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry --ui none {extra}"
            ), 90);
            assert_eq!(result.exit_code, 1, "{}", result.stderr);
            let expected =
                std::path::absolute(result.artifacts.dir.join("aiperf-v2.json")).unwrap();
            // The pure all-failed primary reason is the oracle's controller
            // sentence: authorization-looking peer prose cannot reach it, and
            // it carries no native cause text or report pointer. The committed
            // report and its redacted structured groups hold the details.
            let terminal = all_failed_primary_line(&result.stdout, 4)
                .unwrap_or_else(|| panic!("no all-failed line: {}", result.stdout));
            for stale in ["Top cause(s):", "Details:", body] {
                assert!(
                    !terminal.contains(stale),
                    "{body}, {extra}: primary reason carries {stale:?}: {terminal}"
                );
            }
            assert!(
                expected.is_file(),
                "the committed native report must exist at {}",
                expected.display()
            );
            let native = result.artifacts.native_json();
            assert_eq!(native["errors"][0]["count"], 4);
            assert_eq!(native["errors"][0]["code"], 401);
            assert!(
                native["errors"][0]["message"]
                    .as_str()
                    .unwrap()
                    .contains("<redacted>")
            );
            eprintln!("A13_DETAILS_PASS body={body:?} {extra} {terminal}");
        }
        server.abort();
        assert_eq!(
            requests.load(Ordering::SeqCst),
            8,
            "both execution modes must reach the provider"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_error_fidelity_connection_refusal_without_raw() {
    // Reserve a bound-but-not-listening port throughout the run: deterministic
    // refusal without racing another process that might claim a released port.
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = socket.local_addr().unwrap();
    let harness = AIPerfHarness::new().await;
    let result = harness.run_timeout(&default_error_profile_args(address, ""), 60);
    drop(socket);
    assert_default_failure_fidelity(
        &result,
        16,
        None,
        "ClientConnectorError",
        "ConnectionRefusedError",
        true,
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_error_fidelity_response_timeout_without_raw() {
    let router = Router::new().route(
        "/v1/chat/completions",
        post(|| async { futures::future::pending::<(StatusCode, &'static str)>().await }),
    );
    let (address, server) = redirect_server(router).await;
    let harness = AIPerfHarness::new().await;
    let result = harness.run_timeout(
        &default_error_profile_args(address, "--request-timeout-seconds 0.2"),
        60,
    );
    server.abort();
    assert_default_failure_fidelity(&result, 16, None, "TimeoutError", "TimeoutError()", true);
}

/// A 200 whose body is not inference content (an nginx
/// HTML page) is the oracle's record-level `InvalidInferenceResultError`
/// with the pinned no-content message, not the generic native-transport
/// fallback — grouped in the run summary and named by the all-failed
/// guidance.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_error_fidelity_html_body_on_200_without_raw() {
    let router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            (
                StatusCode::OK,
                [(header::CONTENT_TYPE, "text/html")],
                "<html>\r\n<head><title>Welcome to nginx!</title></head>\r\n\
                 <body><h1>Welcome to nginx!</h1></body>\r\n</html>\r\n",
            )
        }),
    );
    let (address, server) = redirect_server(router).await;
    let harness = AIPerfHarness::new().await;
    let result = harness.run_timeout(&default_error_profile_args(address, ""), 60);
    server.abort();
    assert_default_failure_fidelity(
        &result,
        16,
        None,
        "InvalidInferenceResultError",
        "No parsed content responses",
        true,
    );
    // Upstream a4627193's record-level classification is the exception class
    // name with its repr-style message and a null code.
    let native = result.artifacts.native_json();
    let group = &native["errors"][0];
    // Grouped native ReportError intentionally retains an explicit null code.
    assert_eq!(group.get("code"), Some(&serde_json::Value::Null), "{group}");
    assert_eq!(
        group["message"].as_str().expect("grouped message"),
        "InvalidInferenceResultError('Invalid inference result: No parsed content \
         responses were received from the server (only usage/metadata, null data, \
         or [DONE] markers)')",
        "{group}"
    );
}

/// An empty SSE body (HTTP 200, `text/event-stream`, zero bytes) never produced
/// a raw response, so the oracle's record-level classification — executed
/// before parsed-record validation — takes the short `No responses were
/// received` note, not the no-content form the one-frame fixtures pin. This is
/// the demonstrated oracle output shape for chat/completions/responses.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_error_fidelity_empty_sse_body_on_200_without_raw() {
    let router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            (
                StatusCode::OK,
                [(header::CONTENT_TYPE, "text/event-stream")],
                "",
            )
        }),
    );
    let (address, server) = redirect_server(router).await;
    let harness = AIPerfHarness::new().await;
    // The request must be streaming: a non-streaming exchange stores the
    // empty body as one empty text response (the oracle does the same and
    // takes the long note), while an empty SSE stream yields no raw
    // response at all — the oracle's zero-response short-note case.
    let result = harness.run_timeout(&default_error_profile_args(address, "--streaming"), 60);
    server.abort();
    assert_default_failure_fidelity(
        &result,
        16,
        None,
        "InvalidInferenceResultError",
        "No responses were received",
        true,
    );
    let native = result.artifacts.native_json();
    let group = &native["errors"][0];
    // Grouped native ReportError intentionally retains an explicit null code.
    assert_eq!(group.get("code"), Some(&serde_json::Value::Null), "{group}");
    assert_eq!(
        group["message"].as_str().expect("grouped message"),
        "InvalidInferenceResultError('Invalid inference result: No responses were received')",
        "{group}"
    );
}

/// Finding #2: the artifact directory is caller-authored and
/// validated only against empty paths. A pure all-failed run's primary reason
/// is the oracle's controller sentence, so it emits no report pointer at all:
/// a directory spelling that carries a credential-shaped substring and control
/// bytes must not reach that reason. Pointer sanitization itself stays pinned
/// where a pointer is still emitted (mixed cancellation guidance;
/// `aiperf_core::model::report::report_view` `sanitized_report_pointer_keeps_path_shapes_and_redacts_credentials`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn all_failed_primary_reason_carries_no_pointer_for_authored_artifact_dir() {
    let router = Router::new().route(
        "/v1/chat/completions",
        post(|| async { (StatusCode::UNAUTHORIZED, "gateway rejected the credentials") }),
    );
    let (address, server) = redirect_server(router).await;
    let root = tempfile::tempdir().unwrap();
    let artifact_dir = root
        .path()
        .join("api_key=TEST_ONLY_SECRET\u{1}pointer\u{7}");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let harness = AIPerfHarness::new().await;
    let result = harness.run_timeout_in_artifact_dir(
        &default_error_profile_args(address, ""),
        60,
        &artifact_dir,
    );
    server.abort();
    assert_eq!(
        result.exit_code, 1,
        "stdout: {}\nstderr: {}",
        result.stdout, result.stderr
    );
    // Scope the leak checks to the primary reason: the run's own echo
    // surfaces (export paths, input echo, Log File) print the authored
    // artifact-dir spelling by design.
    let terminal = all_failed_primary_line(&result.stdout, 16)
        .unwrap_or_else(|| panic!("no all-failed ERROR line: {}", result.output()));
    assert!(
        !terminal.contains("Details:") && !terminal.contains("aiperf-v2.json"),
        "pure all-failed primary reason must not carry a report pointer: {terminal}"
    );
    assert!(
        !terminal.contains("TEST_ONLY_SECRET")
            && !terminal.chars().any(|ch| ch == '\u{1}' || ch == '\u{7}'),
        "artifact-dir fragment leaked into the primary reason: {terminal:?}"
    );
}

/// The provider routes by the prepared credit phase, not callback arrival order.
/// Inspect actual group records before cleanup so group-local worker IDs cannot
/// masquerade as proof that both groups execute both phases.
#[cfg(all(unix, feature = "distributed"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_phase_request_materialization_preserves_active_phase() {
    const PUBLIC: &str = "phase-public-marker";
    const ERROR: &str = "phase-provider-rejected";

    struct AbortServer(tokio::task::AbortHandle);
    impl Drop for AbortServer {
        fn drop(&mut self) {
            self.0.abort();
        }
    }
    struct ReleaseTerminalGate(std::path::PathBuf);
    impl Drop for ReleaseTerminalGate {
        fn drop(&mut self) {
            let _ = std::fs::write(self.0.join("release"), b"release");
        }
    }

    let warmup_hits = Arc::new(AtomicUsize::new(0));
    let profiling_hits = Arc::new(AtomicUsize::new(0));
    let received_warmup = Arc::clone(&warmup_hits);
    let received_profiling = Arc::clone(&profiling_hits);
    let router = Router::new().route(
        "/v1/chat/completions",
        post(move |axum::Json(payload): axum::Json<Value>| {
            let warmup = Arc::clone(&received_warmup);
            let profiling = Arc::clone(&received_profiling);
            async move {
                assert_eq!(payload["text"], PUBLIC, "actual corpus text reaches the provider");
                assert_eq!(payload["model"], "m");
                match payload["phase"].as_str().expect("prepared credit phase") {
                    "warmup" => {
                        warmup.fetch_add(1, Ordering::SeqCst);
                        (StatusCode::SERVICE_UNAVAILABLE, axum::Json(json!({
                            "error": {"message": ERROR}
                        })))
                    }
                    "profiling" => {
                        profiling.fetch_add(1, Ordering::SeqCst);
                        (StatusCode::OK, axum::Json(json!({
                            "id": "phase-echo", "object": "chat.completion", "model": "m",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "phase provider echoed"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}
                        })))
                    }
                    phase => panic!("unexpected prepared credit phase {phase:?}"),
                }
            }
        }),
    );
    let (address, server) = redirect_server(router).await;
    let _abort_server = AbortServer(server.abort_handle());
    let fixture = tempfile::tempdir().unwrap();
    let config = fixture.path().join("active-phases.yaml");
    let body = serde_json::to_string(
        &json!({
            "model": "m", "text": "{{ text }}", "phase": "{{ request_info.credit_phase }}"
        })
        .to_string(),
    )
    .unwrap();
    // A scheduled corpus continues after warmup provider errors. Do not override
    // the authored request budgets with a profiling-only session count.
    std::fs::write(&config, format!(
        "schemaVersion: \"2.0\"\nrandomSeed: 7\nbenchmark:\n  model: m\n  endpoint:\n    url: http://{address}/v1/chat/completions\n    type: template\n    streaming: false\n    template:\n      body: {body}\n  dataset:\n    type: file\n    format: single_turn\n    sampling: sequential\n    options: {{}}\n    records:\n      - {{session_id: t1, text: {PUBLIC}}}\n      - {{session_id: t2, text: {PUBLIC}}}\n  phases:\n    - {{name: warmup, type: concurrency, concurrency: 2, requests: 4}}\n    - {{name: profiling, type: concurrency, concurrency: 2, requests: 4}}\n"
    )).unwrap();

    for worker_groups in [1, 2] {
        let harness = AIPerfHarness::new().await;
        let scratch = tempfile::tempdir().unwrap();
        let gate = (worker_groups == 2).then(|| tempfile::tempdir().unwrap());
        let mut environment = vec![
            ("TMPDIR", scratch.path().to_str().unwrap()),
            ("AIPERF_LOG", "aiperf=info"),
        ];
        if let Some(gate) = &gate {
            // Test phase materialization, not least-loaded placement. Pin each
            // phase's credits to actual groups so completion order and transient
            // phase-start dispatchability cannot change the asserted 2/2 share.
            environment.extend([
                ("AIPERF_E2E_FAULTS", "1"),
                ("AIPERF_E2E_MODULO_CREDIT_PLACEMENT", "1"),
                (
                    "AIPERF_E2E_WORKER_TERMINAL_GATE",
                    gate.path().to_str().unwrap(),
                ),
            ]);
        }
        let mut args = vec![
            "profile".to_owned(),
            "--config".to_owned(),
            config.display().to_string(),
            "--worker-groups".to_owned(),
            worker_groups.to_string(),
        ];
        args.extend(["--workers-max".to_owned(), worker_groups.to_string()]);
        args.extend(
            [
                "--tokenizer",
                "builtin",
                "--export-level",
                "raw",
                "--no-server-metrics",
                "--no-gpu-telemetry",
                "--ui",
                "none",
                "--artifact-dir",
            ]
            .map(str::to_owned),
        );
        args.push(harness.artifact_path().display().to_string());
        let startup_deadline = std::time::Instant::now() + std::time::Duration::from_secs(90);
        let mut profile = common::spawn_child_with_binary(
            std::path::Path::new(&exec_binary()),
            args,
            &environment,
            &[
                "AIPERF_E2E_FAULTS",
                "AIPERF_E2E_MODULO_CREDIT_PLACEMENT",
                "AIPERF_E2E_WORKER_TERMINAL_GATE",
                "AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME",
            ],
            90,
            harness.artifact_path(),
            None,
        );
        // Declared after the child: unwind releases workers before the owned
        // RunningProfile guard reaps the native process.
        let release = gate
            .as_ref()
            .map(|gate| ReleaseTerminalGate(gate.path().to_path_buf()));
        let mut worker_dirs = std::collections::BTreeSet::new();
        let mut request_worker_groups = std::collections::BTreeMap::new();
        if let Some(gate) = &gate {
            let ready = [gate.path().join("ready-0"), gate.path().join("ready-1")];
            let mut hold_deadline = None;
            let deadline = loop {
                let observed = ready.each_ref().map(|path| path.is_file());
                let now = std::time::Instant::now();
                if observed.iter().any(|ready| *ready) && hold_deadline.is_none() {
                    hold_deadline = Some(now + std::time::Duration::from_secs(45));
                }
                let deadline =
                    hold_deadline.map_or(startup_deadline, |hold| hold.min(startup_deadline));
                assert!(
                    now < deadline,
                    "worker artifact readiness exceeded startup/hold budget"
                );
                assert!(
                    profile
                        .try_wait()
                        .expect("check native child liveness")
                        .is_none(),
                    "native child exited before actual group inspection; ready={observed:?}, warmup_callbacks={}, profiling_callbacks={}",
                    warmup_hits.load(Ordering::SeqCst),
                    profiling_hits.load(Ordering::SeqCst),
                );
                if observed.iter().all(|ready| *ready) {
                    break deadline;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            };
            let scratch_root = std::fs::canonicalize(scratch.path()).unwrap();
            for (group, ready) in ready.iter().enumerate() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "group inspection exceeded hold budget"
                );
                let named_dir = std::path::PathBuf::from(std::fs::read_to_string(ready).unwrap());
                assert!(
                    std::fs::symlink_metadata(&named_dir)
                        .unwrap()
                        .file_type()
                        .is_dir()
                );
                let worker_dir = std::fs::canonicalize(named_dir).unwrap();
                assert!(
                    worker_dir.starts_with(&scratch_root) && worker_dirs.insert(worker_dir.clone())
                );
                let raw_path = worker_dir.join("profile_export_raw.jsonl");
                assert!(
                    std::fs::symlink_metadata(&raw_path)
                        .unwrap()
                        .file_type()
                        .is_file()
                );
                let raw = std::fs::read_to_string(raw_path).unwrap();
                let records = serde_json::Deserializer::from_str(&raw)
                    .into_iter::<Value>()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
                assert_eq!(records.len(), 4);
                for phase in ["warmup", "profiling"] {
                    assert_eq!(
                        records
                            .iter()
                            .filter(|record| record["metadata"]["benchmark_phase"] == phase)
                            .count(),
                        2,
                        "each actual group must contribute both phases"
                    );
                }
                // The pin snakes across two groups, so this group owns credits
                // {0,3} of each phase and the other owns {1,2}. Asserting the
                // ordinals is what catches a worker deriving them from the
                // autonomous residue stride: that would stamp {0,2} and {1,3},
                // which still merges without collision and would otherwise pass
                // every count, phase and identity check in this test.
                let expected_session_nums: [i64; 2] = if group == 0 { [0, 3] } else { [1, 2] };
                for phase in ["warmup", "profiling"] {
                    let mut session_nums: Vec<i64> = records
                        .iter()
                        .filter(|record| record["metadata"]["benchmark_phase"] == phase)
                        .map(|record| record["metadata"]["session_num"].as_i64().unwrap())
                        .collect();
                    session_nums.sort_unstable();
                    assert_eq!(
                        session_nums, expected_session_nums,
                        "group {group} must own the pinned phase ordinals in {phase}"
                    );
                }
                for record in records {
                    let phase = record["metadata"]["benchmark_phase"].as_str().unwrap();
                    let rid = record["metadata"]["x_request_id"]
                        .as_str()
                        .filter(|rid| !rid.is_empty())
                        .unwrap();
                    assert!(
                        request_worker_groups
                            .insert((phase.to_owned(), rid.to_owned()), group)
                            .is_none()
                    );
                }
            }
            assert_eq!(request_worker_groups.len(), 8);
            assert!(
                std::time::Instant::now() < deadline,
                "inspection exceeded hold budget"
            );
            std::fs::write(gate.path().join("release"), b"release").unwrap();
        }
        drop(release);
        let result = profile.finish();
        assert_eq!(result.exit_code, 0, "{}", result.output());
        let logs = run_logs(&result.artifacts);
        assert_eq!(
            logs.contains("trusted e2e modulo credit placement enabled"),
            worker_groups == 2,
            "phase fixture placement must be active only in the two-group run: {logs}"
        );
        assert_eq!(warmup_hits.swap(0, Ordering::SeqCst), 4);
        assert_eq!(profiling_hits.swap(0, Ordering::SeqCst), 4);
        assert_eq!(result.artifacts.request_count(), 4.0);
        let records = result.artifacts.raw_records();
        assert_eq!(records.len(), 8);
        if worker_groups == 2 {
            let identities = records
                .iter()
                .map(|record| {
                    (
                        record["metadata"]["benchmark_phase"]
                            .as_str()
                            .unwrap()
                            .to_owned(),
                        record["metadata"]["x_request_id"]
                            .as_str()
                            .unwrap()
                            .to_owned(),
                    )
                })
                .collect::<std::collections::BTreeSet<_>>();
            assert_eq!(identities.len(), records.len());
            assert_eq!(
                identities,
                request_worker_groups.keys().cloned().collect(),
                "merged records must be the exact inspected group-record union"
            );
        }
        for phase in ["warmup", "profiling"] {
            let phase_records = records
                .iter()
                .filter(|record| record["metadata"]["benchmark_phase"] == phase)
                .collect::<Vec<_>>();
            assert_eq!(phase_records.len(), 4);
            if worker_groups == 2 {
                let groups = phase_records
                    .iter()
                    .map(|record| {
                        let rid = record["metadata"]["x_request_id"].as_str().unwrap();
                        request_worker_groups[&(phase.to_owned(), rid.to_owned())]
                    })
                    .collect::<std::collections::BTreeSet<_>>();
                assert_eq!(groups, [0, 1].into_iter().collect());
            }
            for record in phase_records {
                assert_eq!(
                    record["payload"]["phase"], phase,
                    "prepared payload must match actual phase: {record}"
                );
                assert_eq!(
                    record_error(record).is_some(),
                    phase == "warmup",
                    "{record}"
                );
                if phase == "warmup" {
                    assert_eq!(error_code(record), Some(503));
                } else {
                    assert!(
                        record["responses"]
                            .to_string()
                            .contains("phase provider echoed")
                    );
                }
            }
        }
        assert_eq!(
            harness
                .artifact_path()
                .join("distributed-heartbeat.json")
                .is_file(),
            worker_groups == 2
        );
        let manifest: Value = serde_json::from_str(
            &std::fs::read_to_string(harness.artifact_path().join("phase_manifest.json")).unwrap(),
        )
        .unwrap();
        let phases = manifest["phases"].as_array().unwrap();
        assert_eq!(phases.len(), 2);
        for (phase, name) in phases.iter().zip(["warmup", "profiling"]) {
            assert_eq!(phase["phase_name"], name);
            assert!(phase["start_ns"].as_i64().unwrap() < phase["end_ns"].as_i64().unwrap());
            assert_eq!(phase["total_request_count"], 4);
            assert_eq!(
                phase["successful_request_count"],
                if name == "profiling" { 4 } else { 0 }
            );
            assert_eq!(
                phase["error_request_count"],
                if name == "warmup" { 4 } else { 0 }
            );
            for key in ["metrics_json", "metrics_csv"] {
                let relative = std::path::Path::new(phase[key].as_str().unwrap());
                assert!(
                    relative
                        .components()
                        .all(|part| matches!(part, std::path::Component::Normal(_)))
                );
                assert!(relative.starts_with(format!("phases/{name}")));
                let path = harness.artifact_path().join(relative);
                assert!(
                    std::fs::symlink_metadata(&path)
                        .unwrap()
                        .file_type()
                        .is_file()
                );
                let text = std::fs::read_to_string(path).unwrap();
                assert!(!text.is_empty());
                if key == "metrics_json" {
                    let summary: Value = serde_json::from_str(&text).unwrap();
                    let errors = summary["error_summary"].as_array().unwrap();
                    if name == "warmup" {
                        assert_eq!(
                            errors
                                .iter()
                                .map(|error| error["count"].as_u64().unwrap())
                                .sum::<u64>(),
                            4
                        );
                        assert!(errors.iter().any(|error| {
                            error["error_details"]["message"]
                                .as_str()
                                .unwrap()
                                .contains(ERROR)
                        }));
                    } else {
                        assert!(errors.is_empty());
                    }
                }
            }
        }
        assert!(
            worker_dirs.iter().all(|path| !path.exists()),
            "actual group directories must be removed"
        );
        assert!(
            std::fs::read_dir(scratch.path())
                .unwrap()
                .all(|entry| !entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with("aiperf-distributed-")),
            "controller must remove its owned worker scratch tree"
        );
    }
    server.abort();
    assert!(server.await.unwrap_err().is_cancelled());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_error_fidelity_worker_group_summary_without_raw() {
    let router = Router::new().route("/v1/chat/completions", post(|| async {
        (StatusCode::SERVICE_UNAVAILABLE, format!("inference server failed: https://private-user:private-credential@host.test/v1?opaque=private-query //private-user:private-credential@host.test/v1 https://quoted-user:private'credential-tail@host.test/v1?opaque='private-query with quoted-query-tail' //quoted-user:private'credential-tail@host.test/http://other.test //quoted-user:private'credential-tail@host.test/v1?next=https://other.test&opaque='private-query with quoted-query-tail' {COMPOSED_ERROR_SECRETS}"))
    }));
    let (address, server) = redirect_server(router).await;
    let harness = AIPerfHarness::new().await;
    let result = harness.run_timeout(
        &default_error_profile_args(address, "--worker-groups 2"),
        90,
    );
    server.abort();
    // Distributed summary fidelity is the required boundary here; local cases
    // above separately prove default records plus multiple worker attribution.
    assert_default_failure_fidelity(
        &result,
        16,
        Some(503),
        "Service Unavailable",
        "inference server failed",
        false,
    );
    // The typed wire diagnostic stays `distributed_run_failed` with the
    // `all_requests_failed:` outcome prefix (pinned by the `execute_mode.rs`
    // terminal test and `exit_errors.rs` projection test); the console no
    // longer prints those codes. Its projection is the oracle controller's:
    // the exit panel names `system_controller` / `export_results`, and the
    // controller's own diagnostic carries the primary reason, proving the
    // distributed controller path produced this failure.
    let output = result.output();
    assert!(
        output.contains("Service: system_controller")
            && output.contains("Operation: export_results"),
        "distributed all-failed exit panel must project the oracle controller: {output}"
    );
    assert!(
        output.contains(
            "distributed run failed error=All 16 inference request(s) failed. \
             No successful responses were collected"
        ),
        "distributed controller diagnostic must carry the primary reason: {output}"
    );
    // Pure all-failed primary guidance is the oracle's controller reason; the
    // native cause prose is not appended to it, so no console surface (the
    // formatted terminal or the separately routed controller diagnostic)
    // carries `Top cause(s):`. The peer cause stays in the redacted structured
    // groups pinned by `assert_default_failure_fidelity`.
    assert_eq!(
        result.output().matches("Top cause(s):").count(),
        0,
        "{}",
        result.output()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_error_fidelity_mixed_worker_slices_keep_success_and_failed_details() {
    let failed = Arc::new(AtomicUsize::new(0));
    let succeeded = Arc::new(AtomicUsize::new(0));
    let router = Router::new().route("/v1/chat/completions", post({
        let failed = Arc::clone(&failed);
        let succeeded = Arc::clone(&succeeded);
        move |axum::Json(payload): axum::Json<Value>| {
            let failed = Arc::clone(&failed);
            let succeeded = Arc::clone(&succeeded);
            async move {
                let position = payload["source_position"].as_u64().unwrap();
                if position % 2 == 0 {
                    failed.fetch_add(1, Ordering::SeqCst);
                    (StatusCode::SERVICE_UNAVAILABLE, format!("inference server failed //quoted-user:private'credential-tail@host.test/http://other.test?opaque='private-query with quoted-query-tail' {COMPOSED_ERROR_SECRETS}"))
                } else {
                    succeeded.fetch_add(1, Ordering::SeqCst);
                    (StatusCode::OK, json!({
                        "id": "mixed-slice-response", "object": "chat.completion", "model": "gpt-4",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "success"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9}
                    }).to_string())
                }
            }
        }
    }));
    let (address, server) = redirect_server(router).await;
    let harness = AIPerfHarness::new().await;
    let dataset = harness.artifact_path().join("mixed-inputs.json");
    let sessions: Vec<_> = (0..16).map(|position| json!({
        "session_id": format!("mixed-{position}"),
        "payloads": [{"model": "gpt-4", "messages": [{"role": "user", "content": "mixed slice"}], "max_tokens": 1, "source_position": position}]
    })).collect();
    std::fs::write(&dataset, json!({"data": sessions}).to_string()).unwrap();
    // Resident positions are owned by index % group_count. Thus group0 owns
    // only even (failed) sessions and group1 owns only odd (successful) ones;
    // request completion order cannot change the slice outcome. One worker per
    // group keeps that residue-class attribution explicit; other fixtures prove
    // default multi-worker sharding.
    let config = harness.artifact_path().join("mixed-slices.yaml");
    std::fs::write(&config, format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: gpt-4\n  endpoint:\n    url: http://{address}/v1/chat/completions\n    type: chat\n    streaming: false\n  dataset:\n    type: file\n    format: inputs_json\n    path: {}\n  profiling:\n    type: concurrency\n    sessions: 16\n    concurrency: 4\nruntime:\n  workers: 2\n  worker_groups: 2\n", dataset.display()
    )).unwrap();
    let result = harness.run_timeout(&format!("--config {} --ui none", config.display()), 90);
    server.abort();
    assert_eq!(result.exit_code, 0, "{}", result.stderr);
    assert_eq!(failed.load(Ordering::SeqCst), 8);
    assert_eq!(succeeded.load(Ordering::SeqCst), 8);
    assert_eq!(result.artifacts.request_count(), 8.0);
    assert!(!result.artifacts.was_cancelled());
    let native = result.artifacts.native_json();
    let groups = native["errors"].as_array().unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0]["count"], 8);
    assert_eq!(groups[0]["code"], 503);
    assert_eq!(groups[0]["type"], "Service Unavailable");
    assert!(
        groups[0]["message"]
            .as_str()
            .unwrap()
            .contains("inference server failed")
    );
    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), 16);
    let positions: std::collections::BTreeSet<_> = records
        .iter()
        .map(|row| {
            let position = row["metadata"]["session_num"].as_u64().unwrap();
            assert_eq!(record_error(row).is_some(), position % 2 == 0, "{row}");
            if position % 2 == 0 {
                assert_eq!(error_code(row), Some(503));
            }
            position
        })
        .collect();
    assert_eq!(positions, (0..16).collect());
    assert!(
        native
            .to_string()
            .contains("component-42 with readable prose")
    );
    assert!(native.to_string().contains("host.test"));
    assert!(
        result
            .artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_none()
    );
    // A mixed-success run composes no all-failed guidance, so the
    // run log is where the classified per-request failures must live. The
    // merged group must appear at normal verbosity with its sanitized
    // message.
    let log = run_logs(&result.artifacts);
    let log_groups: Vec<&str> = log
        .lines()
        .filter(|line| line.contains("request error group"))
        .collect();
    // A lower bound: the merged group plus each worker slice's own copy.
    assert!(
        log_groups.len() >= groups.len(),
        "run log must carry the merged classified group (plus slice copies): {log}"
    );
    // The CONTROLLER's merged group line specifically — worker slices emit
    // their own copies into the same log file, so a plain content search
    // could pass on a slice copy alone if the controller emission regressed.
    // The role field names the emitting surface.
    let merged_lines: Vec<&str> = log_groups
        .iter()
        .copied()
        .filter(|line| line.contains("role=\"controller\""))
        .collect();
    assert_eq!(
        merged_lines.len(),
        groups.len(),
        "controller's merged group line missing from the run log: {log}"
    );
    // A redacted message can carry retained newlines, so its log rendering
    // spans lines: match against the whitespace-normalized merged lines.
    let merged_flat = merged_lines
        .iter()
        .flat_map(|line| line.split_whitespace())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        merged_flat.contains("Service Unavailable")
            && merged_flat.contains("inference server failed"),
        "classified mixed-run group missing from the controller's merged line: {log}"
    );
    for surface in [
        result.stdout,
        result.stderr,
        native.to_string(),
        result.artifacts.json().to_string(),
        serde_json::to_string(&records).unwrap(),
        log,
    ] {
        for &secret in ERROR_SECRET_SENTINELS {
            assert!(
                !surface.contains(secret),
                "mixed slice detail leaked {secret}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_error_fidelity_worker_group_export_failure_is_not_deferred() {
    // Use an export-eligible mixed run: the oracle's all-failed guard
    // deliberately skips the exporter plane this test faults.
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        error_rate: 50.0,
        error_status_codes: vec![503],
        ..MockServerConfig::default()
    })
    .await;
    let blocked = harness.artifact_path().join("blocked-exports");
    std::fs::write(&blocked, "not a directory").unwrap();
    let args = format!(
        "--model gpt-4 --url {} --endpoint-type chat --request-count 16 --concurrency 4 --worker-groups 2 --isl 8 --osl 4 --ui none",
        harness.mock.url
    );
    let blocked = blocked.display().to_string();
    let result = harness.run_env(&args, &[("AIPERF_EXPORT_SUBDIR", &blocked)]);
    assert_eq!(
        result.exit_code, 1,
        "stdout: {}\nstderr: {}",
        result.stdout, result.stderr
    );
    assert!(
        result.output().contains("export_failed"),
        "blocked controller/worker exports must retain their failure classification: {}",
        result.output()
    );
    // Worker partition publication precedes worker exporters. Depending on the
    // process-watcher poll, the controller may already have committed its report.
    // This fixture blocks both roles; it is not worker-only failure evidence.
    let report_path = result.artifacts.dir.join("aiperf-v2.json");
    if report_path.exists() {
        let report: Value = serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
        assert!(report.is_object(), "committed report must remain readable");
        assert!(report.to_string().contains("Service Unavailable"));
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_error_fidelity_failed_echo_quietly_rejects_unsafe_console_inputs() {
    use std::os::unix::ffi::OsStrExt;
    const SENTINEL: &str = "private-console-sentinel";
    for kind in ["symlink", "directory", "fifo", "oversized", "invalid-utf8"] {
        // Exercise failed-export presentation with a mixed run whose exporters
        // actually run; an all-failed tally skips them before this fault.
        // The summary arrives over protocol v2, never by reading this artifact.
        let harness = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            no_tokenizer: true,
            random_seed: Some(7),
            error_rate: 50.0,
            error_status_codes: vec![503],
            ..MockServerConfig::default()
        })
        .await;
        let console = harness.artifact_path().join("profile_export_console.txt");
        match kind {
            "symlink" => {
                let target = harness.artifact_path().join("private-target.txt");
                std::fs::write(&target, SENTINEL).unwrap();
                std::os::unix::fs::symlink(&target, &console).unwrap();
            }
            "directory" => std::fs::create_dir(&console).unwrap(),
            "fifo" => {
                let fifo = std::ffi::CString::new(console.as_os_str().as_bytes()).unwrap();
                assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
            }
            "oversized" => {
                std::fs::write(&console, SENTINEL).unwrap();
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(&console)
                    .unwrap()
                    .set_len((aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES + 1) as u64)
                    .unwrap();
            }
            "invalid-utf8" => std::fs::write(&console, [0xff]).unwrap(),
            _ => unreachable!(),
        }
        // Block exports at a separate destination so the planted root input
        // survives. The committed native report remains the failure authority.
        let blocked = harness.artifact_path().join("blocked-exports");
        std::fs::write(&blocked, "not a directory").unwrap();
        let args = format!(
            "--model gpt-4 --url {} --endpoint-type chat --request-count 16 --concurrency 4 --isl 8 --osl 4 --ui none",
            harness.mock.url
        );
        let blocked = blocked.display().to_string();
        let result = harness.run_env(&args, &[("AIPERF_EXPORT_SUBDIR", &blocked)]);
        assert_eq!(result.exit_code, 1, "{kind}: {}", result.stderr);
        assert!(
            result.output().contains("export_failed"),
            "{kind}: {}",
            result.output()
        );
        let report_path = result.artifacts.dir.join("aiperf-v2.json");
        let report: Value = serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
        assert!(report.to_string().contains("Service Unavailable"), "{kind}");
        for output in [&result.stdout, &result.stderr] {
            assert!(!output.contains(SENTINEL), "unsafe {kind} input was echoed");
            assert!(
                !output.contains("Could not display failed-run summary"),
                "rejected {kind} input must quietly skip: {output}"
            );
        }
        assert!(
            result.stdout.contains("CLI Command:"),
            "a mixed-success export failure still renders its trusted protocol summary ({kind}): {}",
            result.stdout
        );
        assert!(
            result.stdout.contains("AIPerf System Exit Errors"),
            "{kind}"
        );
        // No presentation path follows, replaces, or repairs the planted leaf.
        let metadata = std::fs::symlink_metadata(&console).expect("planted input remains");
        match kind {
            "symlink" => {
                assert!(metadata.file_type().is_symlink());
                assert_eq!(std::fs::read_to_string(&console).unwrap(), SENTINEL);
            }
            "directory" => assert!(metadata.is_dir()),
            "fifo" => {
                use std::os::unix::fs::FileTypeExt;
                assert!(metadata.file_type().is_fifo());
            }
            "oversized" => assert_eq!(
                metadata.len(),
                (aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES + 1) as u64
            ),
            "invalid-utf8" => assert_eq!(std::fs::read(&console).unwrap(), [0xff]),
            _ => unreachable!(),
        }
    }
}

#[cfg(debug_assertions)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_error_fidelity_worker_group_report_commit_failure_is_not_deferred() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        error_rate: 100.0,
        error_status_codes: vec![503],
        ..MockServerConfig::default()
    })
    .await;
    let args = format!(
        "--model gpt-4 --url {} --endpoint-type chat --request-count 16 --concurrency 4 --worker-groups 2 --isl 8 --osl 4 --ui none",
        harness.mock.url
    );
    let result = harness.run_env(&args, &[("AIPERF_TEST_REPORT_COMMIT_FAIL_GROUP", "1")]);
    assert_eq!(result.exit_code, 1, "{}", result.stderr);
    assert!(
        result.output().contains("report_commit_failed"),
        "{}",
        result.output()
    );
    assert!(
        result
            .output()
            .contains("before partition publication for worker group 1"),
        "{}",
        result.output()
    );
    assert!(
        !result.artifacts.dir.join("aiperf-v2.json").exists(),
        "a missing worker partition must prevent complete merged-report publication"
    );
}

/// Mid-run server death keeps the oracle's crash-classification
/// shape (executed against the pinned oracle 62510dc2b in the probe
/// series): requests completed before the crash stay clean, connections
/// refused after the crash export `ClientConnectorError`, the run finishes
/// (exit 0, not cancelled), and the error summary carries the typed mix.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mid_run_server_death_exports_oracle_crash_classification() {
    // A raw TCP fixture that answers eight requests with a minimal valid
    // chat completion, then drops the listener — later connects are refused
    // exactly as after a server crash.
    async fn crash_after_eight() -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind crash fixture");
        let address = listener.local_addr().expect("fixture address");
        let server = tokio::spawn(async move {
            let mut answered = 0u32;
            while let Ok((mut stream, _)) = listener.accept().await {
                if answered >= 8 {
                    // The crash: drop the LISTENER so later connects are
                    // refused (ClientConnectorError), not accepted-then-closed.
                    drop(stream);
                    break;
                }
                if read_request_head_and_body(&mut stream).await.is_none() {
                    continue;
                }
                let body = "{\"id\":\"chatcmpl-x\",\"object\":\"chat.completion\",\"created\":1,\
                    \"model\":\"mock-model\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\
                    \"usage\":{\"prompt_tokens\":2,\"completion_tokens\":2,\"total_tokens\":4}}";
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(),
                    body
                );
                use tokio::io::AsyncWriteExt;
                if stream.write_all(reply.as_bytes()).await.is_err() {
                    continue;
                }
                let _ = stream.flush().await;
                answered += 1;
            }
        });
        (address, server)
    }

    let (address, server) = crash_after_eight().await;
    let harness = AIPerfHarness::new().await;
    let result = harness.run_timeout(
        &default_error_profile_url_args(&format!("http://{address}"), ""),
        120,
    );
    server.abort();

    assert_eq!(
        result.exit_code, 0,
        "a mixed crash run exits 0 like the oracle; stdout: {}\nstderr: {}",
        result.stdout, result.stderr
    );
    let report = result.artifacts.json();
    assert_eq!(
        report["was_cancelled"].as_bool(),
        Some(false),
        "a server crash is not a cancellation: {report}"
    );
    let records = result.artifacts.jsonl();
    assert!(!records.is_empty(), "per-request records exist: {report}");
    let mut clean = 0u32;
    let mut connector = 0u32;
    for record in &records {
        match record.get("error") {
            None | Some(serde_json::Value::Null) => clean += 1,
            Some(err) => {
                // The oracle's crash family: refused connects export
                // ClientConnectorError, reset/closed in-flight connections
                // export ClientOSError or ServerDisconnectedError (all
                // pinned per-fault in wire_faults_export_the_oracle_exception_class).
                let class = err["type"].as_str().unwrap_or_default();
                assert!(
                    matches!(
                        class,
                        "ClientConnectorError" | "ClientOSError" | "ServerDisconnectedError"
                    ),
                    "post-crash failure outside the oracle's crash classes: {record}"
                );
                connector += 1;
            }
        }
    }
    assert!(
        clean > 0 && connector > 0,
        "partial success + typed crash errors: clean={clean} connector={connector}"
    );
    let summary = report["error_summary"].as_array().expect("error_summary");
    assert!(
        summary.iter().any(|entry| {
            matches!(
                entry["error_details"]["type"].as_str(),
                Some("ClientConnectorError" | "ClientOSError" | "ServerDisconnectedError")
            )
        }),
        "the error summary carries the oracle's class: {summary:?}"
    );
}
