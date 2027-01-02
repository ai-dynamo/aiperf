// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `context_overflow_count` end-to-end coverage against a deterministically
//! erroring `aiperf-mock-server`.
//!
//! `aiperf_workloads::agentx::scenario::is_context_overflow_response`, wired in
//! `RunCapture::record_http_exchange`, classifies every errored record's
//! captured error text against a case-insensitive substring allowlist and
//! sums the classified-true count. The runtime reads the allowlist from
//! `AIPERF_AGENTX_CONTEXT_OVERFLOW_SUBSTRINGS`. The mock server's injected-error
//! body is a fixed `"Simulated error (status {code})"` string (no body-content
//! knob exists), so this test widens the allowlist via that env var rather than
//! adding a mock-server capability purely to satisfy a test -- the widened
//! allowlist still exercises the real classification and accumulation path
//! against the real captured error text of a real HTTP exchange.

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;
use serde_json::Value;

fn counter_total(report: &Value, name: &str) -> f64 {
    report
        .pointer(&format!("/metrics/{name}/series/0/stats/total"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
}

fn error_message(record: &Value) -> Option<&str> {
    record.pointer("/error/message").and_then(Value::as_str)
}

/// Every injected 400 is classified as context-overflow: the widened allowlist
/// matches the mock's fixed error body, so `context_overflow_count` equals the
/// full injected-error count and every raw record's captured error text is
/// visible for direct inspection.
#[tokio::test]
async fn injected_errors_matching_allowlist_are_classified_as_context_overflow() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        error_rate: 100.0,
        error_status_codes: vec![400],
        ..MockServerConfig::default()
    })
    .await;

    let r = h.run_env(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat \
             --request-count 6 --concurrency 2 --workers-max 1 \
             --random-seed 7 --export-level raw --ui simple",
            h.mock.url,
        ),
        &[(
            "AIPERF_AGENTX_CONTEXT_OVERFLOW_SUBSTRINGS",
            r#"["simulated error"]"#,
        )],
    );

    // A 100%-error run exits 1 (see test_all_requests_failed.rs); the native
    // diagnostic report and raw records are still persisted.
    assert_ne!(
        r.exit_code, 0,
        "a 100% server-error run must exit non-zero; stdout: {}\nstderr: {}",
        r.stdout, r.stderr
    );

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 6, "expected 6 raw records, all errored");
    for rec in &records {
        let message = error_message(rec).unwrap_or_default();
        assert!(
            message.to_lowercase().contains("simulated error"),
            "every injected error must carry the mock's fixed body text, got {message:?}\n{rec}"
        );
    }

    let report = r.artifacts.native_json();
    assert_eq!(
        counter_total(&report, "error_request_count"),
        6.0,
        "all six requests should be recorded as errors: {report}"
    );
    assert_eq!(
        counter_total(&report, "context_overflow_count"),
        6.0,
        "every errored record's message matched the widened allowlist, so all \
         six should classify as context-overflow: {report}"
    );
}

/// The default (unwidened) allowlist does not match the mock's fixed error
/// body, so `context_overflow_count` stays 0 even though every request errors
/// -- proves the metric does not fire on every error unconditionally, only on
/// classified text.
#[tokio::test]
async fn injected_errors_not_matching_default_allowlist_are_not_classified() {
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
         --request-count 4 --concurrency 2 --workers-max 1 \
         --random-seed 7 --export-level raw --ui simple",
        h.mock.url,
    ));

    assert_ne!(r.exit_code, 0, "stdout: {}\nstderr: {}", r.stdout, r.stderr);

    let report = r.artifacts.native_json();
    assert_eq!(
        counter_total(&report, "error_request_count"),
        4.0,
        "all four requests should be recorded as errors: {report}"
    );
    assert_eq!(
        counter_total(&report, "context_overflow_count"),
        0.0,
        "the mock's fixed error body never matches the default allowlist \
         (\"context length\", \"maximum context\", \"context_length_exceeded\", \
         \"prompt is too long\"), so no record should classify: {report}"
    );
}

/// Profiling turns the pinned seed/trace dispatches under `--request-count 2`;
/// the mock rejects each one.
const PROFILING_SKIPPED: f64 = 2.0;

/// Under `--scenario inferencex-agentx-mvp` (AGENTIC_REPLAY timing, trajectory
/// replay path only; graph classifies no overflows yet), a classified
/// context-overflow record takes Python's records-side skip path: it is in no
/// metric, no error summary, and not in `profile_export.jsonl`, but it keeps its
/// raw row flagged `metadata.context_overflow_skip`. With no profiling records,
/// the oracle's export guard also omits the final summary exporters; the native
/// diagnostic report retains `skipped_context_overflow_count` merged into
/// `context_overflow_count`.
#[tokio::test]
async fn agentic_replay_context_overflows_take_the_skip_path() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        error_rate: 100.0,
        error_status_codes: vec![400],
        ..MockServerConfig::default()
    })
    .await;
    let leaf = |t: f64, hash: u64| {
        serde_json::json!({
            "t": t, "type": "s", "model": "m", "in": 16, "out": 4,
            "hash_ids": [hash], "api_time": 0.05, "ttft": 0.02
        })
    };
    let trace = serde_json::json!({
        "id": "trace-1",
        "models": ["m"],
        "block_size": 16,
        "hash_id_scope": "local",
        "requests": [leaf(0.0, 1), leaf(1.0, 2), leaf(2.0, 3), leaf(3.0, 4)],
    });
    let trace_path = write_text(h.artifact_path(), "weka.jsonl", &format!("{trace}\n"));

    let r = h.run_env(
        &format!(
            "--model mock-model --url {} --endpoint-type chat \
             --tokenizer cl100k_base \
             --input-file {} --custom-dataset-type weka_trace \
             --scenario inferencex-agentx-mvp --replay-engine trajectory --unsafe-override \
             --dispatch centralized \
             --random-seed 7 --request-count 2 --concurrency 1 --workers-max 1 \
             --export-level raw --ui simple",
            h.mock.url,
            trace_path.display(),
        ),
        &[(
            "AIPERF_AGENTX_CONTEXT_OVERFLOW_SUBSTRINGS",
            r#"["simulated error"]"#,
        )],
    );

    // Every profiling overflow is skipped, leaving no profiling records. The
    // oracle records its no-results exit error and returns before the final
    // exporters; raw per-request evidence and native diagnostics still remain.
    assert_eq!(r.exit_code, 1, "{}", r.output());
    for name in [
        "profile_export_aiperf.json",
        "profile_export_aiperf.csv",
        "profile_export_console.txt",
        ".aiperf_results_ready.json",
    ] {
        assert!(
            !r.artifacts.dir.join(name).exists(),
            "a zero-record abort must not publish {name}; artifacts: {}",
            artifact_inventory(&r.artifacts.dir)
        );
    }
    let report = r.artifacts.native_json();
    let raw = r.artifacts.raw_records();
    let raw_skipped = |phase: &str| {
        raw.iter()
            .filter(|record| {
                record["metadata"]["benchmark_phase"] == phase
                    && record["metadata"]["context_overflow_skip"] == true
            })
            .count() as f64
    };
    // Python's raw writer is a worker-side observer that never checks the
    // skip flag: every skipped overflow keeps its raw row, flagged in metadata.
    assert!(
        raw.iter()
            .all(|record| record["metadata"]["context_overflow_skip"] == true
                && error_message(record).is_some()),
        "every raw row is a flagged, errored overflow: {raw:?}"
    );
    let skipped = raw_skipped("profiling");
    assert_eq!(
        skipped, PROFILING_SKIPPED,
        "stdout: {}\nstderr: {}\n{report}",
        r.stdout, r.stderr
    );
    // The native report stores this side channel as a bare top-level number.
    // Python's MetricsJsonExporter uses a top-level `{unit, avg}` object in
    // profile_export_aiperf.json instead. Only the merged context_overflow_count
    // is an ordinary native metric-series entry.
    assert_eq!(
        report["skipped_context_overflow_count"].as_f64(),
        Some(skipped),
        "{report}"
    );
    assert_eq!(
        counter_total(&report, "context_overflow_count"),
        skipped,
        "the skip count is merged into context_overflow_count: {report}"
    );
    // This single-trace run's warmup dispatches nothing, so no warmup skip
    // count is present in either the raw records or native metrics.
    assert_eq!(raw_skipped("warmup"), 0.0);
    assert_eq!(
        counter_total(&report, "error_request_count"),
        0.0,
        "skipped overflows are not errors: {report}"
    );
    // Native reports omit the empty error-group collection.
    assert!(report.get("errors").is_none(), "{report}");
    // RecordsManager keeps skipped overflows out of the records-side export.
    let records = r
        .artifacts
        .find_file("**/*profile_export.jsonl")
        .map(|path| std::fs::read_to_string(path).unwrap())
        .unwrap_or_default();
    assert_eq!(
        records.trim(),
        "",
        "records.jsonl carries no skipped overflow"
    );
    // Python's outputs.json writer is a worker-side observer too: every skipped
    // profiling overflow keeps its outputs.json row.
    let outputs_path = r
        .artifacts
        .find_file("**/outputs.json")
        .expect("--export-level raw writes outputs.json");
    let outputs: Value = serde_json::from_slice(&std::fs::read(outputs_path).unwrap()).unwrap();
    let flagged: std::collections::BTreeSet<&str> = raw
        .iter()
        .filter(|record| record["metadata"]["benchmark_phase"] == "profiling")
        .filter_map(|record| record["metadata"]["x_request_id"].as_str())
        .collect();
    let output_ids: std::collections::BTreeSet<&str> = outputs["data"]
        .as_array()
        .expect("outputs.json data")
        .iter()
        .filter_map(|row| row["x_request_id"].as_str())
        .collect();
    assert_eq!(flagged.len(), PROFILING_SKIPPED as usize);
    assert_eq!(output_ids, flagged, "{outputs}");
}
