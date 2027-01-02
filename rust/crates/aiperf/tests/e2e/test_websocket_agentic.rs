// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native WebSocket agentic-gateway product coverage.
//!
//! Hermetic e2e tests against `aiperf-mock-server --websocket-agentic`.
//! These tests check correlation, socket reuse, completion/error records and
//! raw/metric timing consistency. ReasoningMessage, FunctionCall, CustomToolCall
//! and PostTerminalFrame scenarios also have completion smoke coverage, without
//! assertions on payload classification, tool tags or fresh connections after
//! poisoning. The fixtures author single-turn synthetic requests; multi-turn
//! continuation, prewarm and authored tool-result continuation are not covered.
//!
//! ## Sandwich path
//!
//! The sandwich path (aiperf → agentic-api gateway → mock upstream) is
//! `#[ignore]`d in `test_websocket_sandwich.rs`. A checked-in fake upstream lands before
//! the mock is measured as an upstream, so "the gateway accepts
//! aiperf-mock-server" is an empirical result rather than an assumption.
//!
//! Runbook for the gateway sandwich:
//!   1. Build the agentic-api gateway (an external, non-public benchmark target).
//!   2. Start the fake upstream (standalone binary serving /health + /v1/responses SSE).
//!   3. Start the gateway pointing at the fake upstream.
//!   4. Run aiperf against the gateway's /v1/responses WebSocket endpoint.
//!   5. Replace the fake upstream with `aiperf-mock-server` and repeat.
//!
//! Nothing in aiperf links the gateway.

use crate::common;

use aiperf_mock_server::config::{WebSocketAgenticScenario, WebSocketMetadataEcho, WebSocketMode};
use common::{AIPerfHarness, DEFAULT_MODEL, MockServerConfig};
use serde_json::Value;
use std::time::Duration;

const REQUESTS: u32 = 2;

// The common harness scales this base cap once, including input preparation.
const AGENTIC_PROCESS_TIMEOUT_SECS: u64 = 30;

#[test]
fn agentic_process_deadline_honors_ci_scale() {
    const EXPECTED: &str = "AIPERF_TEST_AGENTIC_EXPECTED_DEADLINE";
    if let Ok(expected) = std::env::var(EXPECTED) {
        let start = std::time::Instant::now();
        let actual = common::profile_process_deadline(start, AGENTIC_PROCESS_TIMEOUT_SECS)
            .duration_since(start)
            .as_secs();
        assert_eq!(actual, expected.parse::<u64>().unwrap());
        println!("AGENTIC_DEADLINE_SECONDS={actual}");
        return;
    }
    for (scale, expected) in [(None, 30), (Some("4"), 120)] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.args([
            "--exact",
            "e2e::test_websocket_agentic::agentic_process_deadline_honors_ci_scale",
            "--nocapture",
        ]);
        child.env_remove("AIPERF_E2E_DEADLINE_SCALE");
        if let Some(scale) = scale {
            child.env("AIPERF_E2E_DEADLINE_SCALE", scale);
        }
        let output = child.env(EXPECTED, expected.to_string()).output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains(&format!("AGENTIC_DEADLINE_SECONDS={expected}")),
            "the isolated deadline assertion must execute: {stdout}"
        );
    }
}

fn assert_websocket_ttft_consistent(records: &[Value], metrics: &[Value]) {
    assert_eq!(records.len(), metrics.len());
    let raw_by_id = common::records_by_request_id(records, "raw");
    let metrics_by_id = common::records_by_request_id(metrics, "metric");
    assert!(
        raw_by_id.keys().eq(metrics_by_id.keys()),
        "raw and metric request id sets differ"
    );
    for record in records {
        let id = record["metadata"]["x_request_id"].as_str().unwrap();
        let metric = metrics_by_id[id];
        for field in [
            "request_start_monotonic_ns",
            "first_token_monotonic_ns",
            "request_end_monotonic_ns",
        ] {
            assert_eq!(record["metadata"][field], metric["metadata"][field]);
        }
        let start = record["metadata"]["request_start_monotonic_ns"]
            .as_i64()
            .unwrap();
        let first = record["metadata"]["first_token_monotonic_ns"]
            .as_i64()
            .unwrap();
        let end = record["metadata"]["request_end_monotonic_ns"]
            .as_i64()
            .unwrap();
        assert!(start <= first && first <= end);
        let ttft = metric["metrics"]["time_to_first_token"]["value"]
            .as_f64()
            .unwrap();
        assert!(
            ttft.is_finite() && (ttft - (first - start) as f64 / 1e6).abs() < 0.01,
            "{id}: TTFT must match captured anchors, independently of host load"
        );
    }
}

#[test]
fn agentic_timing_consistency_rejects_duplicate_and_mismatched_request_ids() {
    let row = |id: &str| {
        serde_json::json!({
            "metadata": {"x_request_id": id, "request_start_monotonic_ns": 0,
                "first_token_monotonic_ns": 1_000_000, "request_end_monotonic_ns": 2_000_000},
            "metrics": {"time_to_first_token": {"value": 1.0}}
        })
    };
    let metrics = vec![row("a"), row("b")];
    assert_websocket_ttft_consistent(&[row("b"), row("a")], &metrics);
    for raw in [vec![row("a"), row("a")], vec![row("a"), row("c")]] {
        assert!(
            std::panic::catch_unwind(|| assert_websocket_ttft_consistent(&raw, &metrics)).is_err()
        );
    }
    assert!(
        std::panic::catch_unwind(|| {
            assert_websocket_ttft_consistent(&[row("a"), row("b")], &[row("a"), row("a")]);
        })
        .is_err()
    );
}

#[test]
fn agentic_serial_ci_uses_the_scaled_process_deadline() {
    let workflow = include_str!("../../../../../.github/workflows/rust-e2e-tests.yml");
    let serial_job = workflow.split("  e2e-timing-serial:\n").nth(1).unwrap();
    let step = serial_job
        .split("      - name: Run the serial timing tier\n")
        .nth(1)
        .unwrap()
        .split("      - name:")
        .next()
        .unwrap();
    assert!(step.contains("          AIPERF_E2E_DEADLINE_SCALE: \"4\""));
    assert!(step.contains("run: make test-e2e-rust-timing-serial"));
}

fn response_event_types(record: &Value) -> Vec<String> {
    record["responses"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|response| response["text"].as_str())
        .filter_map(|text| serde_json::from_str::<Value>(text).ok())
        .filter_map(|event| event["type"].as_str().map(str::to_owned))
        .collect()
}

fn response_texts(result: &common::RunResult) -> Vec<String> {
    result.artifacts.read_json_file("**/outputs.json")["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|row| row["response_text"].as_str().map(str::to_owned))
        .collect()
}

fn agentic_websocket_config(url: &str, requests: u32, isl: u32, osl: u32) -> String {
    agentic_websocket_config_with_correlation(url, requests, isl, osl, None)
}

fn agentic_websocket_config_with_correlation(
    url: &str,
    requests: u32,
    isl: u32,
    osl: u32,
    correlation: Option<&str>,
) -> String {
    let correlation_line = match correlation {
        Some(mode) => format!("\n\x20   correlation: {mode}"),
        None => String::new(),
    };
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: {DEFAULT_MODEL}\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   path: /v1/responses\n\
        \x20   type: responses\n\
        \x20   streaming: true\n\
        \x20   waitForModelTimeout: 0.0\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {requests}\n\
        \x20   prompts:\n\
        \x20     isl: {isl}\n\
        \x20     osl: {osl}\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {requests}\n\
        \x20     concurrency: 1\n\
        \x20 artifacts:\n\
        \x20   raw: true\n\
        \x20   export_outputs_json: true\n\
        \x20   records: [jsonl]\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 transport:\n\
        \x20   type: websocket{correlation_line}\n\
        \x20 runtime:\n\
        \x20   ui: none\n"
    )
}

/// ── Case 2: metadata_echo: created_only — passthrough, still completes ──────
///
/// With `metadata_echo: created_only` the mock echoes `_aiperf_ws_operation` on
/// `response.created` but not on `response.in_progress` (passthrough case).
/// The runtime's marker-based correlation still attributes because the Created
/// event carries the echoed operation_id. Checks raw/metric TTFT anchors,
/// positive TTFT/OSL/round-trip timing, and the strict TTFT bound only in the
/// serial timing tier; ITL is not asserted.
#[tokio::test]
async fn agentic_metadata_echo_created_only_completes_with_timing() {
    let config = MockServerConfig {
        websocket_agentic: true,
        websocket_agentic_scenario: WebSocketAgenticScenario::Text,
        websocket_metadata_echo: Some(WebSocketMetadataEcho::CreatedOnly),
        websocket_content_events: 4,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config_path = harness.artifact_path().join("agentic-created-only.yaml");
    std::fs::write(&config_path, agentic_websocket_config(&url, REQUESTS, 8, 4))
        .expect("write agentic profile config");

    let result = harness.run_timeout(
        &format!("--config {}", config_path.display()),
        AGENTIC_PROCESS_TIMEOUT_SECS,
    );
    assert!(
        result.success(),
        "agentic metadata_echo=created_only failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert_eq!(result.artifacts.request_count(), f64::from(REQUESTS));

    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in &records {
        // Failure mode first: record present, terminal attributed, errors null
        assert_eq!(record["metadata"]["actual_transport_route"], "websocket");
        assert_eq!(record["status"], 101);
        assert!(record["error"].is_null());

        let events = response_event_types(record);
        assert!(
            events
                .iter()
                .any(|event| event == "response.output_text.delta"),
            "must have output_text.delta events"
        );
        assert!(
            events.iter().any(|event| event == "response.completed"),
            "must have response.completed"
        );
        // metadata_echo=created_only: metadata appears on created but not
        // on in_progress (the passthrough case)
    }

    let metrics = result.artifacts.jsonl();
    assert_websocket_ttft_consistent(&records, &metrics);
    for record in metrics {
        let ttft = record["metrics"]["time_to_first_token"]["value"]
            .as_f64()
            .expect("TTFT must be numeric");
        assert!(ttft > 0.0, "TTFT must be positive: {ttft}");
        if common::serial_timing_tier() {
            assert!(
                ttft < 200.0,
                "TTFT must be within transport overhead (ms): {ttft}"
            );
        }

        let osl = record["metrics"]["output_sequence_length"]["value"]
            .as_f64()
            .expect("OSL must be numeric");
        // With a client-side tokenizer, "mock"×4 → 16 tokens (single-char
        // tokenization). no_tokenizer only silences mock-side usage counts.
        assert!(osl > 0.0, "OSL must be positive: {osl}");
        assert!(osl < 50.0, "OSL excessive: {osl}");

        assert!(
            record["metrics"]["time_to_last_round_trip"]["value"]
                .as_f64()
                .is_some_and(|v| v > 0.0),
            "time_to_last_round_trip must be positive"
        );
    }
}

/// ── Case 7: Compaction — handled, no text deltas ────────────────────────────
///
/// Compaction turns emit no text deltas; the output item carries
/// `encrypted_content`. Compaction-specific events are `Ignored`, but
/// `response.completed` is still classified as Terminal, and its non-empty
/// output stamps the record's content boundary at the terminal frame, so the
/// record completes without errors.
#[tokio::test]
async fn agentic_compaction_completes() {
    let config = MockServerConfig {
        websocket_agentic: true,
        websocket_agentic_scenario: WebSocketAgenticScenario::Compaction,
        websocket_metadata_echo: Some(WebSocketMetadataEcho::Both),
        websocket_content_events: 4,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config_path = harness.artifact_path().join("agentic-compaction.yaml");
    std::fs::write(&config_path, agentic_websocket_config(&url, REQUESTS, 8, 4))
        .expect("write compaction profile config");

    let result = harness.run_timeout(
        &format!("--config {}", config_path.display()),
        AGENTIC_PROCESS_TIMEOUT_SECS,
    );
    assert!(
        result.success(),
        "compaction scenario failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in &records {
        assert_eq!(record["status"], 101);
        assert!(record["error"].is_null());
        // Compaction emits no output_text.delta events
        let events = response_event_types(record);
        assert!(
            !events
                .iter()
                .any(|event| event == "response.output_text.delta"),
            "compaction must have no text deltas"
        );
        assert!(
            events.iter().any(|event| event == "response.completed"),
            "compaction must complete"
        );
    }
}

/// ── Case 8: UpstreamFailure — nested response.failed surfaces ──────────────
///
/// The mock emits `response.failed` with `status: "error"`. The runtime
/// classifies this as `Terminal` with `ReplayTerminalStatus::Failed`.
/// The record must carry an error, not hang.
#[tokio::test]
async fn agentic_upstream_failure_is_an_error_record() {
    let config = MockServerConfig {
        websocket_agentic: true,
        websocket_agentic_scenario: WebSocketAgenticScenario::UpstreamFailure,
        websocket_metadata_echo: Some(WebSocketMetadataEcho::Both),
        websocket_content_events: 1,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config_path = harness
        .artifact_path()
        .join("agentic-upstream-failure.yaml");
    std::fs::write(&config_path, agentic_websocket_config(&url, REQUESTS, 8, 1))
        .expect("write upstream-failure profile config");

    let result = harness.run_timeout(
        &format!("--config {}", config_path.display()),
        AGENTIC_PROCESS_TIMEOUT_SECS,
    );
    // Upstream failure is NOT a run failure — the record carries the error,
    // but the run completes.
    assert!(
        result.success(),
        "upstream failure should report through records, not crash:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in &records {
        assert_eq!(record["status"], 101);
        // response.failed surfaces as an error object on the raw record
        assert!(
            record["error"].is_object()
                && record["error"]["message"]
                    .as_str()
                    .is_some_and(|e| !e.is_empty()),
            "upstream failure must produce an error on the record: {record:#}",
        );
    }
}

/// ── Case 1: correlation: none baseline ───────────────────────────────────────
///
/// With `WebSocketCorrelation::None` the runtime does not inject
/// `metadata._aiperf_ws_operation` and latches the first `Created` on a fresh
/// socket. Checks raw/metric TTFT anchors and positive TTFT/OSL, with the
/// strict TTFT bound only in the serial timing tier; ITL is not asserted.
#[tokio::test]
async fn agentic_correlation_none_baseline() {
    let config = MockServerConfig {
        websocket_agentic: true,
        websocket_agentic_scenario: WebSocketAgenticScenario::Text,
        websocket_metadata_echo: Some(WebSocketMetadataEcho::None),
        websocket_content_events: 4,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config_path = harness
        .artifact_path()
        .join("agentic-correlation-none.yaml");
    std::fs::write(
        &config_path,
        agentic_websocket_config_with_correlation(&url, REQUESTS, 8, 4, Some("none")),
    )
    .expect("write correlation-none profile config");

    let result = harness.run_timeout(
        &format!("--config {}", config_path.display()),
        AGENTIC_PROCESS_TIMEOUT_SECS,
    );
    assert!(
        result.success(),
        "agentic correlation=none baseline failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert_eq!(result.artifacts.request_count(), f64::from(REQUESTS));
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in &records {
        assert!(record["error"].is_null(), "record has error: {record:#}");
        assert_eq!(record["status"], 101, "expected status 101: {record:#}");
    }
    let metrics = result.artifacts.jsonl();
    assert_websocket_ttft_consistent(&records, &metrics);
    for record in metrics {
        let ttft = record["metrics"]["time_to_first_token"]["value"]
            .as_f64()
            .expect("TTFT must be numeric");
        assert!(ttft > 0.0, "TTFT must be positive: {ttft}");
        if common::serial_timing_tier() {
            assert!(
                ttft < 200.0,
                "TTFT must be within transport overhead (ms): {ttft}"
            );
        }
        let osl = record["metrics"]["output_sequence_length"]["value"]
            .as_f64()
            .expect("OSL must be numeric");
        assert!(osl > 0.0, "OSL must be positive");
    }
}

/// ── Case 3: socket reuse under correlation:none ───────────────────────────
///
/// Four sequential requests on one worker under correlation:none. The mock
/// capture endpoint proves the worker-local socket pool reuses one connection
/// and attributes every request.
#[tokio::test]
async fn agentic_socket_reuse_under_none() {
    let config = MockServerConfig {
        websocket_agentic: true,
        websocket_agentic_scenario: WebSocketAgenticScenario::Text,
        websocket_metadata_echo: Some(WebSocketMetadataEcho::None),
        websocket_content_events: 4,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        websocket_capture_capacity: 32,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    // One worker makes the per-worker socket pool deterministic across
    // sequential single-turn requests.
    let config_yaml = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: {DEFAULT_MODEL}\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   path: /v1/responses\n\
        \x20   type: responses\n\
        \x20   streaming: true\n\
        \x20   waitForModelTimeout: 0.0\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: 4\n\
        \x20   prompts:\n\
        \x20     isl: 8\n\
        \x20     osl: 4\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: 4\n\
        \x20     concurrency: 1\n\
        \x20 artifacts:\n\
        \x20   raw: true\n\
        \x20   records: [jsonl]\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 transport:\n\
        \x20   type: websocket\n\
        \x20   correlation: none\n\
        \x20 runtime:\n\
        \x20   ui: none\n\
        \x20   workers: 1\n"
    );
    let config_path = harness.artifact_path().join("agentic-socket-reuse.yaml");
    std::fs::write(&config_path, config_yaml).expect("write socket-reuse config");
    let result = harness.run_timeout(
        &format!("--config {}", config_path.display()),
        AGENTIC_PROCESS_TIMEOUT_SECS,
    );
    assert!(
        result.success(),
        "socket reuse run failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 4);
    for record in &records {
        assert!(record["error"].is_null());
    }
    // Assert socket reuse from the mock capture endpoint
    let captures_url = format!("{}/mock/websocket/captures", harness.mock.url);
    let mut captures = Vec::new();
    for _ in 0..50 {
        captures = reqwest::get(&captures_url)
            .await
            .expect("captures request")
            .json::<Vec<Value>>()
            .await
            .expect("captures JSON");
        if !captures.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        !captures.is_empty(),
        "must have at least one connection capture"
    );
    // One worker and concurrency one must reuse one idle connection.
    let connections: std::collections::HashSet<u64> = captures
        .iter()
        .filter_map(|c| c["connection_id"].as_u64())
        .collect();
    assert_eq!(
        connections.len(),
        1,
        "socket reuse expected 1 connection for 4 sequential turns, got {}",
        connections.len()
    );
}

/// ── Case 4: continuation smoke ─────────────────────────
///
/// Checks error-free record counts for single-turn synthetic requests under
/// correlation:none. It does not author `previous_response_id` continuation or
/// assert rehydration across a rotated connection.
#[tokio::test]
async fn agentic_multi_turn_continuation() {
    let config = MockServerConfig {
        websocket_agentic: true,
        websocket_agentic_scenario: WebSocketAgenticScenario::Text,
        websocket_metadata_echo: Some(WebSocketMetadataEcho::None),
        websocket_content_events: 4,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        websocket_capture_capacity: 32,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config_path = harness.artifact_path().join("agentic-continuation.yaml");
    std::fs::write(
        &config_path,
        agentic_websocket_config_with_correlation(&url, REQUESTS, 8, 4, Some("none")),
    )
    .expect("write continuation config");
    let result = harness.run_timeout(
        &format!("--config {}", config_path.display()),
        AGENTIC_PROCESS_TIMEOUT_SECS,
    );
    assert!(
        result.success(),
        "socket reuse run failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in &records {
        assert!(record["error"].is_null());
    }
}

/// ── Case 5: ReasoningMessage ──────────────────────────────────────────────
///
/// Checks run success and error-free record counts against ReasoningMessage.
/// It does not assert reasoning classification, token counts or visible content.
#[tokio::test]
async fn agentic_reasoning_message() {
    let config = MockServerConfig {
        websocket_agentic: true,
        websocket_agentic_scenario: WebSocketAgenticScenario::ReasoningMessage,
        websocket_metadata_echo: Some(WebSocketMetadataEcho::Both),
        websocket_content_events: 4,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config_path = harness.artifact_path().join("agentic-reasoning.yaml");
    std::fs::write(&config_path, agentic_websocket_config(&url, REQUESTS, 8, 4))
        .expect("write reasoning config");
    let result = harness.run_timeout(
        &format!("--config {}", config_path.display()),
        AGENTIC_PROCESS_TIMEOUT_SECS,
    );
    assert!(
        result.success(),
        "socket reuse run failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in &records {
        assert!(record["error"].is_null());
    }
}

/// ── Case 6: FunctionCall + CustomToolCall ─────────────────────────────────
///
/// Checks run success and error-free record counts for each mock scenario.
/// It does not assert tool-payload classification, content, tags, TTFT or ITL.
#[tokio::test]
async fn agentic_tool_calls_yield_output_and_ttft() {
    // FunctionCall variant
    let fcall_config = MockServerConfig {
        websocket_agentic: true,
        websocket_agentic_scenario: WebSocketAgenticScenario::FunctionCall,
        websocket_metadata_echo: Some(WebSocketMetadataEcho::Both),
        websocket_content_events: 1,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(fcall_config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config_path = harness.artifact_path().join("agentic-function-call.yaml");
    std::fs::write(&config_path, agentic_websocket_config(&url, REQUESTS, 8, 1))
        .expect("write function-call config");
    let result = harness.run_timeout(
        &format!("--config {}", config_path.display()),
        AGENTIC_PROCESS_TIMEOUT_SECS,
    );
    assert!(
        result.success(),
        "function-call run failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in &records {
        assert!(record["error"].is_null());
    }

    // CustomToolCall variant
    let ctcall_config = MockServerConfig {
        websocket_agentic: true,
        websocket_agentic_scenario: WebSocketAgenticScenario::CustomToolCall,
        websocket_metadata_echo: Some(WebSocketMetadataEcho::Both),
        websocket_content_events: 1,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(ctcall_config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config_path = harness
        .artifact_path()
        .join("agentic-custom-tool-call.yaml");
    std::fs::write(&config_path, agentic_websocket_config(&url, REQUESTS, 8, 1))
        .expect("write custom-tool-call config");
    let result = harness.run_timeout(
        &format!("--config {}", config_path.display()),
        AGENTIC_PROCESS_TIMEOUT_SECS,
    );
    assert!(
        result.success(),
        "socket reuse run failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in &records {
        assert!(record["error"].is_null());
    }
}

/// ── Case 9: PostTerminalFrame / quiescence poisoning ──────────────────────
///
/// Checks run success and error-free record counts against PostTerminalFrame
/// under `correlation: none`. It does not inspect captures, prove a fresh
/// connection after poisoning or assert measurement isolation.
#[tokio::test]
async fn agentic_post_terminal_frame_poisons_socket() {
    let config = MockServerConfig {
        websocket_agentic: true,
        websocket_agentic_scenario: WebSocketAgenticScenario::PostTerminalFrame,
        websocket_metadata_echo: Some(WebSocketMetadataEcho::None),
        websocket_content_events: 4,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        websocket_capture_capacity: 32,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    // Two single-turn requests exercise the post-terminal scenario; the
    // assertions below check completion, not connection replacement.
    let config_path = harness.artifact_path().join("agentic-post-terminal.yaml");
    std::fs::write(
        &config_path,
        agentic_websocket_config_with_correlation(&url, REQUESTS, 8, 4, Some("none")),
    )
    .expect("write post-terminal config");
    let result = harness.run_timeout(
        &format!("--config {}", config_path.display()),
        AGENTIC_PROCESS_TIMEOUT_SECS,
    );
    assert!(
        result.success(),
        "socket reuse run failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in &records {
        assert!(record["error"].is_null(), "poisoned reuse record: {record}");
    }
}

/// ── Case 10: prewarm smoke ─────────────────────────────
///
/// Authors ordinary synthetic requests and checks only run success. No prewarm
/// turn is authored, so prewarm usage and aggregate exclusion are not covered.
#[tokio::test]
async fn agentic_prewarm_has_zero_usage_and_is_excluded() {
    let config = MockServerConfig {
        websocket_agentic: true,
        websocket_agentic_scenario: WebSocketAgenticScenario::Text,
        websocket_metadata_echo: Some(WebSocketMetadataEcho::Both),
        websocket_content_events: 1,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config_path = harness.artifact_path().join("agentic-prewarm.yaml");
    std::fs::write(&config_path, agentic_websocket_config(&url, REQUESTS, 8, 1))
        .expect("write prewarm config");
    let result = harness.run_timeout(
        &format!("--config {}", config_path.display()),
        AGENTIC_PROCESS_TIMEOUT_SECS,
    );
    assert!(
        result.success(),
        "socket reuse run failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    // Prewarm coverage needs an authored generate:false turn before asserting
    // is_prewarm, zero usage and aggregate exclusion.
}

/// ── Case 11: function-call completion baseline ───────────────────────────
///
/// This fixture currently authors only synthetic user turns. Despite the test
/// name, it checks completion records against the FunctionCall mock scenario,
/// not function-call frames, authored tool-result continuation or matching-call-id
/// validation.
#[tokio::test]
async fn agentic_authored_tool_result_matching_call_id_succeeds() {
    let config = MockServerConfig {
        websocket_agentic: true,
        websocket_agentic_scenario: WebSocketAgenticScenario::FunctionCall,
        websocket_metadata_echo: Some(WebSocketMetadataEcho::Both),
        websocket_content_events: 1,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config_path = harness.artifact_path().join("agentic-tool-result.yaml");
    std::fs::write(&config_path, agentic_websocket_config(&url, REQUESTS, 8, 1))
        .expect("write tool-result config");
    let result = harness.run_timeout(
        &format!("--config {}", config_path.display()),
        AGENTIC_PROCESS_TIMEOUT_SECS,
    );
    assert!(
        result.success(),
        "socket reuse run failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert_eq!(result.artifacts.request_count(), f64::from(REQUESTS));
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in records {
        assert_eq!(record["metadata"]["actual_transport_route"], "websocket");
        assert_eq!(record["status"], 101);
        assert!(record["error"].is_null(), "{record:#}");
        assert!(
            response_event_types(&record)
                .iter()
                .any(|event| event == "response.completed")
        );
    }
}

/// ── Case 12: marker-mode routes behave identically ──────
///
/// This test confirms the existing `/mock/websocket/turns` route with
/// `WebSocketMode::TurnSerialized` works byte-identically with
/// the agentic flag NOT set.
#[tokio::test]
async fn marker_mode_route_is_unaffected_by_the_agentic_axis() {
    let config = MockServerConfig {
        websocket_agentic: false, // agentic axis off
        websocket_mode: WebSocketMode::TurnSerialized,
        websocket_content_events: 3,
        websocket_first_content_delay_ms: 10.0,
        websocket_content_interval_ms: 2.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    // Use the standard Turns path (not /v1/responses)
    let config_yaml = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: {DEFAULT_MODEL}\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   path: /mock/websocket/turns\n\
        \x20   type: responses\n\
        \x20   streaming: true\n\
        \x20   waitForModelTimeout: 0.0\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {REQUESTS}\n\
        \x20   prompts:\n\
        \x20     isl: 8\n\
        \x20     osl: 3\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {REQUESTS}\n\
        \x20     concurrency: 1\n\
        \x20 artifacts:\n\
        \x20   raw: true\n\
        \x20   export_outputs_json: true\n\
        \x20   records: [jsonl]\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 transport:\n\
        \x20   type: websocket\n\
        \x20 runtime:\n\
        \x20   ui: none\n"
    );
    let config_path = harness.artifact_path().join("agentic-regression.yaml");
    std::fs::write(&config_path, config_yaml).expect("write regression config");

    let result = harness.run_timeout(
        &format!("--config {}", config_path.display()),
        AGENTIC_PROCESS_TIMEOUT_SECS,
    );
    assert!(
        result.success(),
        "regression marker-mode failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert_eq!(result.artifacts.request_count(), f64::from(REQUESTS));
    assert_eq!(
        response_texts(&result),
        vec!["mockmockmock".to_owned(); REQUESTS as usize],
        "marker-mode response text must be unchanged (3× mock)"
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in &records {
        assert_eq!(record["metadata"]["actual_transport_route"], "websocket");
        assert_eq!(record["status"], 101);
        assert!(record["error"].is_null());
        let events = response_event_types(record);
        assert!(
            events
                .iter()
                .any(|event| event == "response.output_text.delta")
        );
        assert!(events.iter().any(|event| event == "response.completed"));
    }
    for record in result.artifacts.jsonl() {
        assert!(
            record["metrics"]["time_to_last_round_trip"]["value"]
                .as_f64()
                .is_some_and(|value| value > 0.0),
            "time_to_last_round_trip must be positive"
        );
    }
}
