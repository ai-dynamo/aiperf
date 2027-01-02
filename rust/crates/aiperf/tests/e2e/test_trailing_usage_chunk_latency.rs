// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `request_latency` metric must end at the last content-bearing response,
//! not the transport terminal. This exercises the real `aiperf-mock-server`
//! `chat_stream` handler with a deliberate, configurable delay
//! (`trailing_usage_delay_ms`) between the last content chunk and the
//! trailing `stream_options.include_usage` usage-only chunk, so a
//! terminal-anchored latency and a last-content-anchored latency are
//! observably different.
//!
//! Two artifact legs pin the two bounds apart:
//!
//!   * `profile_export_raw.jsonl` — the raw record's
//!     `request_end_monotonic_ns` is the transport terminal (oracle parity:
//!     the exported `request_end_ns` is the last SSE response's arrival, usage
//!     chunk and `[DONE]` included), so the raw-bounds latency expectation is
//!     `ttft + (osl-1)*itl + trailing_usage_delay_ms`. This leg proves the
//!     trailing delay really happened — without it the metric leg below could
//!     pass against a mock that never delayed at all.
//!   * `outputs.json` — the per-record `metrics.request_latency` entry is the
//!     store's content-bounded `latency_ns()`
//!     (`last_content_ns.unwrap_or(end_ns) - start_ns`, matching the Python
//!     `content_responses[-1].perf_ns` boundary), so its expectation is
//!     `ttft + (osl-1)*itl` with the trailing delay EXCLUDED. This leg is the
//!     contract the test name states.

use crate::common;
use common::*;

const TTFT_MS: f64 = 100.0;
const ITL_MS: f64 = 10.0;
const OSL: usize = 8;
const TRAILING_USAGE_DELAY_MS: f64 = 250.0;

#[tokio::test]
async fn distributed_retained_heartbeat_excludes_trailing_usage_delay() {
    if cfg!(target_os = "macos") {
        return;
    }
    let mut cfg = tuned_mock_config(TTFT_MS, ITL_MS);
    cfg.trailing_usage_delay_ms = TRAILING_USAGE_DELAY_MS;
    let h = AIPerfHarness::new_with(cfg).await;
    // Raw/output artifacts can stream through exact-fold too; select the
    // retained Records producer explicitly so its terminal sketches are exercised.
    let r = h.run_env(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --concurrency 2 --request-count 4 --worker-groups 2 \
         --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --export-level raw --export-outputs-json --ui simple",
            h.mock.url
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", "0")],
    );
    assert!(r.success(), "distributed tuned run failed: {}", r.stderr);
    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 4);
    let heartbeat = r.artifacts.read_json_file("**/distributed-heartbeat.json");
    assert_eq!(heartbeat["counters"]["issued"], 4);
    assert_eq!(heartbeat["counters"]["completed"], 4);
    assert_eq!(heartbeat["counters"]["errored"], 0);
    let report = r.artifacts.native_json();
    assert_eq!(heartbeat["schema_version"], 2);
    for metric in [
        "time_to_first_token",
        "inter_token_latency",
        "request_latency",
    ] {
        let actual = &heartbeat["metrics"][metric];
        let expected = &report["metrics"][metric];
        assert!(!expected.is_null(), "missing report metric {metric}");
        // The final summary carries the report's complete percentile band,
        // rather than recomputing approximate percentiles from live sketches.
        assert_eq!(actual, expected, "{metric}");
        assert_eq!(actual["series"][0]["stats"]["count"], 4);
    }
    if !timing_fast_forwarded(&records, TTFT_MS) {
        let expected = TunedExpectations::new(TTFT_MS, ITL_MS, OSL)
            .model("gpt-4")
            .trailing_usage_delay_ms(TRAILING_USAGE_DELAY_MS);
        assert_raw_records_timing_and_data(&records, &expected);
    }
}

#[tokio::test]
async fn request_latency_excludes_trailing_usage_chunk_delay() {
    if cfg!(target_os = "macos") {
        return;
    }
    let mut cfg = tuned_mock_config(TTFT_MS, ITL_MS);
    cfg.trailing_usage_delay_ms = TRAILING_USAGE_DELAY_MS;

    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --concurrency 1 --request-count 3 \
         --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --export-level raw --export-outputs-json --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "tuned run failed: {}", r.stderr);

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 3, "expected 3 raw records");
    if timing_fast_forwarded(&records, TTFT_MS) {
        return;
    }

    // Terminal-anchored leg: the raw record bounds must show the full
    // trailing delay, proving the usage chunk really did trail the last
    // content chunk by 250ms (and that the raw record keeps the transport
    // terminal for consumers that want it).
    let expected = TunedExpectations::new(TTFT_MS, ITL_MS, OSL)
        .model("gpt-4")
        .trailing_usage_delay_ms(TRAILING_USAGE_DELAY_MS);
    assert_raw_records_timing_and_data(&records, &expected);
    if !serial_timing_tier() {
        return;
    }

    // Content-bounded leg: the per-record `request_latency` metric (display
    // unit: ms) must exclude the trailing usage-chunk delay. The tight
    // tolerance is exactly what fails when the metric ends at the transport
    // terminal instead of the last content response.
    let expected_metric_latency = TTFT_MS + (OSL.saturating_sub(1)) as f64 * ITL_MS;
    let latency_tol = expected.ttft_tol_ms + (OSL.saturating_sub(1)) as f64 * expected.itl_tol_ms;
    let outputs = r.artifacts.read_json_file("**/outputs.json");
    let rows = outputs["data"].as_array().expect("outputs.json data array");
    assert_eq!(rows.len(), 3, "expected 3 outputs.json data rows");
    for (index, row) in rows.iter().enumerate() {
        let request_latency = row["metrics"]["request_latency"]
            .as_f64()
            .unwrap_or_else(|| panic!("row {index}: no metrics.request_latency\n{row}"));
        assert!(
            (request_latency - expected_metric_latency).abs() <= latency_tol,
            "row {index}: request_latency {request_latency:.2}ms is not within \
             {latency_tol}ms of tuned {expected_metric_latency:.2}ms \
             (ttft + (osl-1)*itl; the {TRAILING_USAGE_DELAY_MS}ms trailing \
             usage-chunk delay must be excluded)"
        );
    }
}
