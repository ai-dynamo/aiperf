// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A run in which every inference request failed exits 1 without the oracle's
//! post-run summary exporters, while its diagnostic report and error records
//! remain available.

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;
use serde_json::Value;

/// A port nothing is listening on, so every request fails before send.
const CLOSED_PORT_URL: &str = "http://127.0.0.1:59999";

fn counter_total(report: &Value, name: &str) -> f64 {
    report
        .pointer(&format!("/{name}/avg"))
        .or_else(|| report.get(name))
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
}

/// Read the retained native report after proving that the real process skipped
/// the oracle's final summary, console and readiness outputs.
fn native_report_after_export_guard(r: &RunResult) -> Value {
    for name in [
        "profile_export_aiperf.json",
        "profile_export_aiperf.csv",
        "profile_export_console.txt",
        ".aiperf_results_ready.json",
    ] {
        assert!(
            !r.artifacts.dir.join(name).exists(),
            "an all-failed run must not publish {name}; artifacts: {}",
            artifact_inventory(&r.artifacts.dir)
        );
    }
    r.artifacts.native_json()
}

fn metric_stat(report: &Value, metric: &str, stat: &str) -> f64 {
    report
        .pointer(&format!("/metrics/{metric}/series/0/stats/{stat}"))
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("{metric}.{stat} missing from native report: {report}"))
}

fn assert_failed_run_span(report: &Value) {
    let (start, end) = (
        report["summary"]["start_time"].as_i64(),
        report["summary"]["end_time"].as_i64(),
    );
    assert!(
        start.is_some() && end.is_some() && start <= end,
        "invalid all-error run span: {report}"
    );
}

#[tokio::test]
async fn every_request_failing_at_connect_exits_non_zero() {
    // The harness only supplies the artifact dir and tokenizer here; the run
    // deliberately targets a closed port rather than the mock server.
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;

    // The backoff is opt-in, so the default behavior is only exercised when the
    // inherited environment does not carry the opt-in.
    let r = h.run_env_without(
        &format!(
            "--model gpt-4 --url {CLOSED_PORT_URL} --endpoint-type chat \
             --request-count 4 --concurrency 2 --workers-max 1 --ui simple \
             --export-level raw"
        ),
        &[],
        &["AIPERF_TIMING_CONNECT_FAILURE_BACKOFF"],
    );

    assert_eq!(
        r.exit_code, 1,
        "a run in which every request failed must exit 1; stdout: {}\nstderr: {}",
        r.stdout, r.stderr
    );

    let report = native_report_after_export_guard(&r);
    assert_eq!(
        metric_stat(&report, "error_request_count", "total"),
        4.0,
        "all four requests should be recorded as errors: {report}"
    );
    assert!(report["metrics"]["request_count"].is_null());
    assert_eq!(r.artifacts.raw_records().len(), 4);
    assert_failed_run_span(&report);
    // The connect-failure backoff is opt-in, so the default run never
    // discloses an engaged backoff.
    let logs = format!("{}\n{}", r.stdout, r.stderr);
    assert!(
        !logs.contains("Connect-failure admission backoff engaged"),
        "{logs}"
    );
}

#[tokio::test]
async fn fully_injected_server_errors_exit_non_zero() {
    // Same contract when the server answers but every answer is an error: the
    // requests reached a live endpoint, so this covers the post-send path.
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        error_rate: 100.0,
        error_status_codes: vec![503],
        ..MockServerConfig::default()
    })
    .await;

    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat \
         --request-count 8 --concurrency 2 --workers-max 1 \
         --random-seed 7 --ui simple --export-level raw",
        h.mock.url,
    ));

    assert_eq!(
        r.exit_code, 1,
        "a 100% server-error run must exit 1; stdout: {}\nstderr: {}",
        r.stdout, r.stderr
    );
    let report = native_report_after_export_guard(&r);
    assert_eq!(
        metric_stat(&report, "error_request_count", "total"),
        8.0,
        "all eight requests should be recorded as errors: {report}"
    );
    assert!(report["metrics"]["request_count"].is_null());
    assert_eq!(r.artifacts.raw_records().len(), 8);
    assert_failed_run_span(&report);
}

#[tokio::test]
async fn partially_failed_run_still_exits_zero() {
    // The guard must fire only when *zero* requests succeeded; a run with a mix
    // of successes and errors remains a successful run.
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        error_rate: 50.0,
        error_status_codes: vec![503],
        ..MockServerConfig::default()
    })
    .await;

    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat \
         --request-count 40 --concurrency 4 --workers-max 1 \
         --random-seed 7 --ui simple",
        h.mock.url,
    ));

    assert_eq!(
        r.exit_code, 0,
        "a partially failed run must still exit zero; stdout: {}\nstderr: {}",
        r.stdout, r.stderr
    );
    let report = r.artifacts.json();
    let errors = counter_total(&report, "error_request_count");
    let successes = counter_total(&report, "request_count");
    assert!(
        errors > 0.0 && successes > 0.0,
        "the 50% error rate should yield both successes and errors \
         (errors={errors}, successes={successes}): {report}"
    );
}
