// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

const ZERO_SUCCESS_TIMEOUT_SECS: u64 = 60;

fn assert_final_summary_exports_absent(result: &RunResult) {
    for name in [
        "profile_export_aiperf.json",
        "profile_export_aiperf.csv",
        "profile_export_console.txt",
        ".aiperf_results_ready.json",
    ] {
        assert!(
            !result.artifacts.dir.join(name).exists(),
            "a zero-success run must not publish {name}; artifacts: {}",
            artifact_inventory(&result.artifacts.dir)
        );
    }
}

fn native_counter_total(report: &serde_json::Value, name: &str) -> Option<f64> {
    report
        .pointer(&format!("/metrics/{name}/series/0/stats/total"))
        .and_then(serde_json::Value::as_f64)
}

/// Every policy-cancelled HTTP request must fail the run, not just produce
/// cancelled per-request records under a successful process exit.
#[tokio::test]
async fn all_mock_server_requests_cancelled_exit_non_zero() {
    let h = AIPerfHarness::new_with(tuned_mock_config(1500.0, 5.0)).await;
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --request-count 4 --concurrency 2 --workers-max 1 \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 2 \
             --request-cancellation-rate 100 --request-cancellation-delay 0 \
             --random-seed 42 --tokenizer builtin --export-level raw --ui none",
            h.mock.url
        ),
        ZERO_SUCCESS_TIMEOUT_SECS,
    );

    assert_eq!(r.exit_code, 1, "stdout: {}\nstderr: {}", r.stdout, r.stderr);
    assert!(
        r.output()
            .contains("all_requests_cancelled: All 4 inference request(s) were cancelled"),
        "wrong terminal failure: stdout: {}\nstderr: {}",
        r.stdout,
        r.stderr
    );
    let records = r.artifacts.jsonl();
    assert_eq!(
        records.len(),
        4,
        "all issued requests must be recorded: {records:#?}"
    );
    for record in records {
        assert_eq!(record["metadata"]["was_cancelled"].as_bool(), Some(true));
        assert_eq!(record["error"]["code"].as_i64(), Some(499));
        assert_eq!(
            record["error"]["type"].as_str(),
            Some("RequestCancellationError")
        );
    }
    assert_final_summary_exports_absent(&r);
    let report = r.artifacts.native_json();
    assert_eq!(
        native_counter_total(&report, "error_request_count"),
        Some(4.0)
    );
    assert!(report["metrics"]["request_count"].is_null());
}

/// The configured post-send timer uses RequestCancellationError/499 in the
/// pinned oracle, independently of the selected artifact presentation.
#[tokio::test]
async fn selected_configured_timer_cancellation_keeps_native_error_identity() {
    for exact in [false, true] {
        let h = AIPerfHarness::new_with(tuned_mock_config(1500.0, 5.0)).await;
        let result = h.run_env_timeout_in_artifact_dir(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --request-count 4 --concurrency 2 --workers-max 1 \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 2 \
             --request-cancellation-rate 100 --request-cancellation-delay 0 \
             --random-seed 42 --tokenizer builtin --export-level raw --ui none \
             --profile-artifact-contract agentx-1.0.12",
                h.mock.url
            ),
            &[("AIPERF_RUNTIME_EXACT_FOLD", if exact { "1" } else { "0" })],
            ZERO_SUCCESS_TIMEOUT_SECS,
            h.artifact_path(),
        );
        assert_eq!(result.exit_code, 1, "{}", result.output());
        assert!(
            result.output().contains("all_requests_cancelled"),
            "{}",
            result.output()
        );
        let records = result.artifacts.jsonl();
        assert_eq!(records.len(), 4);
        for record in records {
            assert_eq!(record["metadata"]["was_cancelled"], true);
            assert_eq!(record["error"]["type"], "RequestCancellationError");
            assert_eq!(record["error"]["code"], 499);
            assert_eq!(
                record["error"]["message"],
                "Request cancelled 0.000s after being sent"
            );
        }
        assert_final_summary_exports_absent(&result);
        let report = result.artifacts.native_json();
        let errors = report["errors"].as_array().unwrap();
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0]["count"], 4);
        assert_eq!(errors[0]["type"], "RequestCancellationError");
        assert_eq!(errors[0]["code"], 499);
        assert_eq!(
            errors[0]["message"],
            "Request cancelled 0.000s after being sent"
        );
    }
}

#[tokio::test]
async fn duration_cutoff_with_no_completed_records_exits_non_zero() {
    let h = AIPerfHarness::new_with(tuned_mock_config(10_000.0, 5.0)).await;
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --request-rate 100 --arrival-pattern constant --request-count 20 \
             --concurrency 2 --workers-max 1 --benchmark-duration 2 \
             --benchmark-grace-period 0 --synthetic-input-tokens-mean 8 \
             --output-tokens-mean 2 --tokenizer builtin --export-level raw --ui none",
            h.mock.url
        ),
        ZERO_SUCCESS_TIMEOUT_SECS,
    );

    assert_eq!(r.exit_code, 1, "stdout: {}\nstderr: {}", r.stdout, r.stderr);
    assert!(
        r.output().contains(
            "no_requests_completed: No inference requests completed before the run ended"
        ),
        "wrong terminal failure: stdout: {}\nstderr: {}",
        r.stdout,
        r.stderr
    );
    assert!(
        r.output()
            .contains("phase deadline elapsed before any request completed"),
        "the deadline must cut off in-flight HTTP requests: {}",
        r.output()
    );
    assert!(
        r.artifacts.jsonl().is_empty(),
        "no completed request records expected"
    );
    assert!(
        r.artifacts.raw_records().is_empty(),
        "no raw request records expected"
    );
    let report = r.artifacts.native_json();
    assert!(
        !report.is_null(),
        "native report must survive zero-record failure"
    );
    assert_final_summary_exports_absent(&r);
    assert!(report["metrics"]["request_count"].is_null());
}

/// Request cancellation doesn't break pipeline.
#[tokio::test]
async fn test_request_cancellation() {
    let h = AIPerfHarness::new().await;
    let timeout = if cfg!(target_os = "windows") {
        300
    } else {
        120
    };
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --request-count 50 --concurrency 5 --random-seed 42 \
             --image-width-mean 64 --image-height-mean 64 --osl 100000 \
             --request-cancellation-rate 30 --request-cancellation-delay 0 \
             --ui simple",
            h.mock.url
        ),
        timeout,
    );

    for request in r.artifacts.jsonl() {
        let was_cancelled = request["metadata"]["was_cancelled"]
            .as_bool()
            .unwrap_or(false);
        if was_cancelled {
            assert!(!request["error"].is_null());
            assert_eq!(request["error"]["code"].as_i64().unwrap(), 499);
            assert_eq!(
                request["error"]["type"].as_str().unwrap(),
                "RequestCancellationError"
            );
            let error_isl = &request["metrics"]["error_isl"];
            assert!(!error_isl.is_null());
            assert!(error_isl["value"].as_f64().unwrap() > 0.0);
        }
    }

    let json = r.artifacts.json();
    assert_eq!(json["was_cancelled"].as_bool(), Some(false));
    let error_summary = &json["error_summary"];
    assert!(!error_summary.is_null());
    let summary = error_summary.as_array().unwrap();
    assert!(!summary.is_empty());
    assert!(summary[0]["count"].as_i64().unwrap() > 0);
    assert_eq!(summary[0]["error_details"]["code"].as_i64().unwrap(), 499);
    assert_eq!(
        summary[0]["error_details"]["type"].as_str().unwrap(),
        "RequestCancellationError"
    );
}

/// Accept every connection and never answer, so a TLS handshake never finishes
/// and no request body is ever sent.
async fn silent_tls_peer() -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind silent peer");
    let address = listener.local_addr().expect("silent peer address");
    let task = tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((stream, _)) = listener.accept().await {
            held.push(stream);
        }
    });
    (address, task)
}

/// A request that never finishes sending under request cancellation reports
/// the oracle's `RequestSendTimeout` (code 0) in both the per-record export and
/// the error summary, not a generic `TimeoutError` or a 499 cancellation
/// (oracle @ 62510dc2b).
#[tokio::test(flavor = "multi_thread")]
async fn unsent_request_under_cancellation_reports_request_send_timeout() {
    let (address, peer) = silent_tls_peer().await;
    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url https://{address}/v1/chat/completions \
             --endpoint-type chat --request-count 2 --concurrency 1 --workers-max 1 \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 2 \
             --request-timeout-seconds 0.5 \
             --request-cancellation-rate 100 --request-cancellation-delay 1 \
             --random-seed 42 --tokenizer builtin --export-level raw --ui none"
        ),
        ZERO_SUCCESS_TIMEOUT_SECS,
    );
    peer.abort();

    assert_eq!(r.exit_code, 1, "stdout: {}\nstderr: {}", r.stdout, r.stderr);
    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 2, "records: {records:#?}");
    for record in &records {
        assert_eq!(
            record["error"]["type"].as_str(),
            Some("RequestSendTimeout"),
            "record: {record:#}"
        );
        assert_eq!(
            record["error"]["code"].as_i64(),
            Some(0),
            "record: {record:#}"
        );
        assert_eq!(
            record["error"]["message"].as_str(),
            Some("Timed out waiting for request to be sent")
        );
        assert_ne!(record["metadata"]["was_cancelled"].as_bool(), Some(true));
    }

    assert_final_summary_exports_absent(&r);
    let report = r.artifacts.native_json();
    let summary = report["errors"].as_array().cloned().unwrap_or_default();
    assert_eq!(summary.len(), 1, "summary: {summary:#?}");
    assert_eq!(summary[0]["count"].as_i64(), Some(2));
    assert_eq!(summary[0]["type"].as_str(), Some("RequestSendTimeout"));
    assert_eq!(summary[0]["code"].as_i64(), Some(0));
}

/// A duration deadline with zero or finite grace cancels the phase. Like the
/// oracle's phase-cancelled credit, each
/// in-flight request the deadline abandons produces no record — on the fold
/// path and on the retained-record path (`AIPERF_RUNTIME_EXACT_FOLD=0`) alike.
/// At concurrency 3 with a 900ms TTFT, two waves complete by 1.8s and the third
/// (due at 2.7s) outlives both a 2s deadline and a 0.2s grace.
#[tokio::test]
async fn grace_expiry_abandons_in_flight_requests_without_records_in_either_capture_mode() {
    for (grace, exact_fold) in [("0", "1"), ("0", "0"), ("0.2", "1"), ("0.2", "0")] {
        let h = AIPerfHarness::new_with(tuned_mock_config(900.0, 5.0)).await;
        let r = h.run_env(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
                 --concurrency 3 --workers-max 1 --benchmark-duration 2 \
                 --benchmark-grace-period {grace} --synthetic-input-tokens-mean 8 \
                 --output-tokens-mean 2 --tokenizer builtin --export-level raw --ui none",
                h.mock.url
            ),
            &[("AIPERF_RUNTIME_EXACT_FOLD", exact_fold)],
        );
        let case = format!("grace={grace} exact_fold={exact_fold}");
        assert_eq!(
            r.exit_code, 0,
            "{case}: stdout: {}\nstderr: {}",
            r.stdout, r.stderr
        );
        let records = r.artifacts.jsonl();
        assert!(records.len() >= 3, "{case}: {} records", records.len());
        for record in &records {
            assert!(
                record.get("error").is_none_or(serde_json::Value::is_null),
                "{case}: an abandoned request left a record: {record}"
            );
        }
        let raw = r.artifacts.raw_records();
        assert_eq!(raw.len(), records.len(), "{case}: raw rows");
        assert!(
            raw.iter()
                .all(|row| row.get("error").is_none_or(serde_json::Value::is_null)),
            "{case}: an abandoned request left a raw row"
        );
        let report = r.artifacts.json();
        assert_eq!(
            report["request_count"]["avg"].as_f64(),
            Some(records.len() as f64),
            "{case}: {report}"
        );
        assert!(
            report["error_request_count"].is_null(),
            "{case}: abandoned requests counted as errors: {report}"
        );
    }
}

/// The retained-record path keeps zero-success deadline cutoffs record-free,
/// matching the fold path's `duration_cutoff_with_no_completed_records_exits_non_zero`.
#[tokio::test]
async fn retained_capture_duration_cutoff_with_no_completed_records_leaves_no_records() {
    let h = AIPerfHarness::new_with(tuned_mock_config(10_000.0, 5.0)).await;
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --request-rate 100 --arrival-pattern constant --request-count 20 \
             --concurrency 2 --workers-max 1 --benchmark-duration 2 \
             --benchmark-grace-period 0 --synthetic-input-tokens-mean 8 \
             --output-tokens-mean 2 --tokenizer builtin --export-level raw --ui none",
            h.mock.url
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", "0")],
    );
    assert_eq!(r.exit_code, 1, "stdout: {}\nstderr: {}", r.stdout, r.stderr);
    assert!(
        r.output().contains(
            "no_requests_completed: No inference requests completed before the run ended"
        ),
        "wrong terminal failure: stdout: {}\nstderr: {}",
        r.stdout,
        r.stderr
    );
    assert!(
        r.artifacts.jsonl().is_empty(),
        "no request records expected"
    );
    assert!(
        r.artifacts.raw_records().is_empty(),
        "no raw request records expected"
    );
    assert_final_summary_exports_absent(&r);
}

/// A simulated request cancellation is not a phase cancellation: the retained
/// path keeps every cancelled request's record exactly as the fold path does.
#[tokio::test]
async fn retained_capture_keeps_simulated_request_cancellation_records() {
    let h = AIPerfHarness::new_with(tuned_mock_config(1500.0, 5.0)).await;
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --request-count 4 --concurrency 2 --workers-max 1 \
             --synthetic-input-tokens-mean 8 --output-tokens-mean 2 \
             --request-cancellation-rate 100 --request-cancellation-delay 0 \
             --random-seed 42 --tokenizer builtin --export-level raw --ui none",
            h.mock.url
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", "0")],
    );
    assert_eq!(r.exit_code, 1, "stdout: {}\nstderr: {}", r.stdout, r.stderr);
    let records = r.artifacts.jsonl();
    assert_eq!(
        records.len(),
        4,
        "every simulated cancellation keeps its record"
    );
    for record in &records {
        assert_eq!(record["metadata"]["was_cancelled"].as_bool(), Some(true));
    }
    assert_final_summary_exports_absent(&r);
    let report = r.artifacts.native_json();
    assert_eq!(
        native_counter_total(&report, "error_request_count"),
        Some(4.0)
    );
}
