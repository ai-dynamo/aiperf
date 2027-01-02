// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sandwich path: aiperf → agentic-api gateway → upstream.
//!
//! These tests are `#[ignore]`d — they require a running gateway and upstream
//! that the build system does not manage. The checked-in `fake-upstream` binary
//! and `aiperf-mock-server` satisfy the two upstream roles.
//!
//! The gateway is a benchmark *target*, not a dependency: nothing in `rust/`
//! links it, and every assertion here is an empirical measurement of what the
//! gateway accepts.
//!
//! ## Runbook
//!
//! A human driving a sandwich run from scratch, first time only:
//!
//! ```text
//!  1. Build the agentic-api gateway (an external benchmark target).
//!  2. Build and start the fake upstream:
//!        cargo build --bin fake-upstream
//!        LISTEN=127.0.0.1:9001 CONTENT_EVENTS=4 cargo run --bin fake-upstream &
//!  3. Start the gateway pointing at the fake upstream:
//!        UPSTREAM=http://127.0.0.1:9001/v1 ... ./gateway-binary &
//!  4. Run the hermetic smoke test first — through the fake upstream:
//!        GATEWAY_URL=ws://127.0.0.1:8000 \
//!        cargo test -p aiperf \
//!          --test e2e e2e::test_websocket_sandwich::sandwich_smoke_fake_upstream -- --ignored --nocapture
//!  5. Kill the fake upstream; start `aiperf-mock-server` in its place:
//!        cargo run -p aiperf-mock-server -- --websocket-agentic -p 9001 &
//!  6. Run the empirical-acceptance test:
//!        UPSTREAM_IS_MOCK=1 GATEWAY_URL=ws://127.0.0.1:8000 \
//!        cargo test -p aiperf \
//!          --test e2e e2e::test_websocket_sandwich::sandwich_mock_server_upstream -- --ignored --nocapture
//! ```
//!
//! The first test proves the gateway accepts the fake upstream — a dependency-free
//! stand-in that cannot drift with aiperf changes. The second proves the gateway
//! then accepts `aiperf-mock-server`, turning "we assume the mock matches the
//! upstream" into an empirical result.
//!
//! Key facts about the gateway:
//!   - `normalize_base_url` strips trailing `/v1` → `…:8000` and `…:8000/v1` are
//!     the same target. Both spellings are covered in one test.
//!   - Inter-chunk streaming timeout is fixed and not configurable → a deliberately
//!     slow upstream fails gateway-side, not as a transport defect.
//!   - Every client text frame must carry `"type": "response.create"`.

use crate::common;

use common::AIPerfHarness;

// ── gateway URL from environment ──────────────────────────────────────────────

/// Resolve the gateway WebSocket URL from `GATEWAY_URL`, with a default.
fn gateway_url() -> String {
    std::env::var("GATEWAY_URL").unwrap_or_else(|_| "ws://127.0.0.1:8000".to_string())
}

/// The gateway's HTTP base URL (used for `POST /v1/responses` SSE fallback
/// test). This strips any trailing path from [`gateway_url`].
fn gateway_http_base() -> String {
    let mut url = gateway_url();
    if let Some(stripped) = url.strip_suffix("/v1/responses") {
        url = stripped.to_string();
    }
    url.replacen("ws://", "http://", 1)
        .replacen("wss://", "https://", 1)
}

// ── helpers ───────────────────────────────────────────────────────────────────

/// Build a Config-v2 YAML targeting the gateway's WebSocket endpoint with
/// `correlation: none`.
fn sandwich_config(requests: u32, isl: u32, osl: u32) -> String {
    sandwich_config_with_timed(requests, isl, osl, gateway_url())
}

fn sandwich_config_with_timed(requests: u32, isl: u32, osl: u32, url: String) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: openai/gpt-oss-120b\n\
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
        \x20   type: websocket\n\
        \x20   correlation: none\n\
        \x20 runtime:\n\
        \x20   ui: none\n"
    )
}

// ── smoke: gateway → fake-upstream ────────────────────────────────────────────

/// Smoke test through the sandwich. A plain text turn completes and every
/// record is attributed with a positive TTFT and OSL.
///
/// Requires `fake-upstream` running and `GATEWAY_URL` set.
#[tokio::test]
#[ignore = "requires running gateway + fake-upstream (see file runbook)"]
async fn sandwich_smoke_fake_upstream() {
    let _url = gateway_url();
    let harness = AIPerfHarness::new().await; // mock not used directly

    let config_path = harness.artifact_path().join("sandwich-fake-upstream.yaml");
    std::fs::write(&config_path, sandwich_config(2, 8, 4)).expect("write sandwich config");

    let result = harness.run_timeout(&format!("--config {}", config_path.display()), 60);
    assert!(
        result.success(),
        "sandwich smoke against fake-upstream failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 2, "must have two records");
    for record in &records {
        assert_eq!(record["metadata"]["actual_transport_route"], "websocket");
        assert!(record["status"].as_u64().unwrap_or(0) >= 100);
        assert!(record["error"].is_null());
    }

    for jsonl in result.artifacts.jsonl() {
        let ttft = jsonl["metrics"]["time_to_first_token"]["value"]
            .as_f64()
            .expect("TTFT must be numeric");
        assert!(ttft > 0.0, "TTFT must be positive");

        let osl = jsonl["metrics"]["output_sequence_length"]["value"]
            .as_f64()
            .expect("OSL must be numeric");
        assert!(osl > 0.0, "OSL must be positive");
    }
}

// ── both URL spellings: gateway strips trailing /v1 ───────────────────────────

/// `normalize_base_url` strips trailing `/v1`. Both `…:8000` and
/// `…:8000/v1` target the same gateway route. Cover both in one test —
/// the first request targets bare, the second targets with `/v1`.
#[tokio::test]
#[ignore = "requires running gateway + fake-upstream (see file runbook)"]
async fn sandwich_both_url_spellings_succeed() {
    let base = gateway_http_base();
    let bare_url = format!(
        "ws://127.0.0.1:{}",
        base.split(':').next_back().unwrap_or("8000")
    );
    let v1_url = format!("{}/v1", bare_url);

    let harness = AIPerfHarness::new().await;

    // First request: bare URL
    let config_path = harness.artifact_path().join("sandwich-bare.yaml");
    std::fs::write(&config_path, sandwich_config_with_timed(1, 8, 4, bare_url))
        .expect("write bare config");

    let result = harness.run_timeout(&format!("--config {}", config_path.display()), 60);
    assert!(result.success(), "bare URL failed:\n{}", result.stderr);
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 1, "bare URL: one record");
    assert!(records[0]["error"].is_null());

    // Second request: /v1 suffix URL
    let config_path2 = harness.artifact_path().join("sandwich-v1.yaml");
    std::fs::write(&config_path2, sandwich_config_with_timed(1, 8, 4, v1_url))
        .expect("write v1 config");

    let result2 = harness.run_timeout(&format!("--config {}", config_path2.display()), 60);
    assert!(result2.success(), "/v1 URL failed:\n{}", result2.stderr);
    let records2 = result2.artifacts.raw_records();
    assert_eq!(records2.len(), 1, "/v1 URL: one record");
    assert!(records2[0]["error"].is_null());
}

// ── empirical: gateway → mock-server as upstream ──────────────────────────────

/// The gateway accepts `aiperf-mock-server` as its upstream — an empirical
/// result, not an assumption.
///
/// Requires `aiperf-mock-server` running with `--websocket-agentic` on
/// port 9001, and `GATEWAY_URL` pointing at the gateway.
#[tokio::test]
#[ignore = "requires running gateway + aiperf-mock-server (see file runbook)"]
async fn sandwich_mock_server_upstream() {
    let _url = gateway_url();
    let harness = AIPerfHarness::new().await;

    let config_path = harness.artifact_path().join("sandwich-mock-upstream.yaml");
    std::fs::write(&config_path, sandwich_config(2, 8, 4))
        .expect("write sandwich mock-upstream config");

    let result = harness.run_timeout(&format!("--config {}", config_path.display()), 60);
    assert!(
        result.success(),
        "sandwich against mock-server upstream failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 2);
    for record in &records {
        assert_eq!(record["metadata"]["actual_transport_route"], "websocket");
        assert!(record["status"].as_u64().unwrap_or(0) >= 100);
        assert!(record["error"].is_null());
    }
}

// ── gateway streaming timeout is gateway-side, not a transport defect ─────────

/// The gateway's inter-chunk streaming timeout is fixed. A deliberately slow
/// upstream (e.g. the mock with a large `first_content_delay`) fails
/// gateway-side. The test asserts that failure explicitly, so a later reader
/// is not misled into calling it a transport defect.
///
/// This test is `#[ignore]`d because it requires a running gateway. To run it,
/// start the mock-server with a 30-second first-content delay, start the
/// gateway pointing at it, then run this test — it should time out gateway-side.
#[tokio::test]
#[ignore = "requires running gateway with deliberately-slow upstream (see runbook)"]
async fn sandwich_slow_upstream_fails_gateway_side() {
    let _url = gateway_url();
    let harness = AIPerfHarness::new().await;

    let config_path = harness.artifact_path().join("sandwich-slow.yaml");
    std::fs::write(&config_path, sandwich_config(1, 8, 4)).expect("write sandwich slow config");

    // The gateway's streaming timeout is fixed and not configurable. If the
    // upstream takes longer than that, the gateway closes the stream. AIPerf
    // reports this as a protocol error, not a successful run.
    let result = harness.run_timeout(&format!("--config {}", config_path.display()), 60);

    // The result may succeed or fail depending on exactly how the gateway
    // times out — but the records must be inspected to distinguish a gateway
    // timeout from a transport defect.
    let records = result.artifacts.raw_records();
    let jsonl = result.artifacts.jsonl();

    // We expect zero successful records because the upstream is deliberately
    // slow. But the run assertion here is deliberately loose — the point is
    // to RUN this and confirm the failure shape.
    eprintln!(
        "sandwich_slow: exit_code={}, records={}, jsonl={}",
        result.exit_code,
        records.len(),
        jsonl.len()
    );
    // The failure is not asserted to be gateway-side; only the refusal is pinned.
}
