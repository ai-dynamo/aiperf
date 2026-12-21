// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A classified context overflow during the WARMUP phase is a
//! workload/window mismatch, not a sick pool. The graph engine records it
//! (the row keeps its raw artifacts flagged `metadata.context_overflow_skip`
//! and the skip side channel lands in `warmup_metrics.context_overflow_count`)
//! and terminates the trace cleanly instead of aborting the run, so the run
//! reaches PROFILING and exports. Genuine (unclassified) warmup failures keep
//! the degraded-pool protection: the run still aborts with the
//! `trajectory_warmup_failed` envelope naming the failed traces.
//!
//! The mock's injected-error body is the fixed `"Simulated error (status
//! {code})"` string, so classification is exercised by widening
//! `AIPERF_AGENTX_CONTEXT_OVERFLOW_SUBSTRINGS` (the supported product knob)
//! rather than a mock body-content knob — the same approach as
//! `test_context_overflow.rs`. Phase selectivity comes from the mock's opt-in
//! `--error-budget`: the seeded draw selects every request (`--error-rate
//! 100`) and the budget caps injection at exactly the warmup request count,
//! so warmup overflows and profiling runs clean against one mock instance.

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;
use serde_json::Value;

/// Three-turn lanes: warmup dispatches the snapshot primer and one quota turn,
/// leaving one post-frontier turn per lane for profiling.
const WARMUP_REQUESTS_PER_LANE: u32 = 1;
/// 2 lanes x (1 primer + 1 quota).
const WARMUP_REQUESTS: u64 = 4;
const PROFILING_REQUESTS: u64 = 2;

fn turn_at(t: f64, hashes: &[u64]) -> Value {
    serde_json::json!({
        "t": t,
        "type": "n",
        "model": "test-model",
        "in": 64 * hashes.len() as u64,
        "out": 8,
        "hash_ids": hashes,
        "input_types": ["text"],
        "output_types": ["text"],
        "stop": "end_turn",
        "api_time": 0.05,
        "think_time": 0.0,
    })
}

fn trace(id: &str, requests: Vec<Value>) -> Value {
    serde_json::json!({
        "id": id,
        "models": ["test-model"],
        "block_size": 64,
        "hash_id_scope": "local",
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": requests,
    })
}

/// Write the two-lane WEKA fixture and the warmup+profiling phase config, and
/// run the graph path against `mock_url` with `extra_env`.
fn run_warmup_overflow(
    h: &AIPerfHarness,
    extra_env: &[(&str, &str)],
) -> (tempfile::TempDir, RunResult) {
    let fixture = tempfile::tempdir().expect("warmup overflow fixture tempdir");
    let trace_dir = fixture.path().join("traces");
    std::fs::create_dir(&trace_dir).expect("create WEKA trace directory");
    for lane in ["lane-a", "lane-b"] {
        std::fs::write(
            trace_dir.join(format!("{lane}.json")),
            serde_json::to_vec(&trace(
                lane,
                vec![
                    turn_at(0.0, &[1]),
                    turn_at(1.0, &[1, 2]),
                    turn_at(2.0, &[1, 2, 3]),
                ],
            ))
            .expect("serialize three-turn WEKA trace"),
        )
        .expect("write three-turn WEKA trace");
    }
    let config = fixture.path().join("benchmark.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: test-model\n\
             \x20 endpoint:\n\
             \x20   url: {}\n\
             \x20   type: chat\n\
             \x20   streaming: true\n\
             \x20 trajectoryStartMinRatio: 0.25\n\
             \x20 trajectoryStartMaxRatio: 0.25\n\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {}\n\
             \x20   format: weka_trace\n\
             \x20 phases:\n\
             \x20   - name: warmup\n\
             \x20     type: concurrency\n\
             \x20     concurrency: 2\n\
             \x20     warmup_requests_per_lane: {WARMUP_REQUESTS_PER_LANE}\n\
             \x20   - name: profiling\n\
             \x20     type: concurrency\n\
             \x20     concurrency: 2\n\
             \x20     requests: {PROFILING_REQUESTS}\n\
             \x20 artifacts:\n\
             \x20   records: [jsonl]\n\
             \x20   raw: true\n\
             runtime:\n\
             \x20 workers: 2\n",
            h.mock.url,
            trace_dir.display(),
        ),
    )
    .expect("write warmup overflow config");

    let result = h.run_env_in(
        &format!(
            "--config {} --replay-engine graph --export-level raw --ui none",
            config.display()
        ),
        "run",
        extra_env,
    );
    (fixture, result)
}

fn mock_all_400(error_budget: Option<u64>) -> MockServerConfig {
    MockServerConfig {
        fast: true,
        random_seed: Some(7),
        error_rate: 100.0,
        error_status_codes: vec![400],
        error_budget,
        ..MockServerConfig::default()
    }
}

/// The widened allowlist matches the mock's fixed injected-error body, so
/// every injected 400 classifies as a context overflow through the real
/// `is_context_overflow_response` seam.
const WIDENED_ALLOWLIST: (&str, &str) = (
    "AIPERF_AGENTX_CONTEXT_OVERFLOW_SUBSTRINGS",
    r#"["simulated error"]"#,
);

fn counter_total(report: &Value, name: &str) -> f64 {
    report
        .pointer(&format!("/{name}/avg"))
        .or_else(|| report.get(name))
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
}

/// Target behavior: every warmup request overflows and classifies;
/// none of it aborts the run. The run reaches profiling, completes, and the
/// export carries the warmup overflow count.
#[tokio::test]
async fn classified_warmup_overflow_is_recorded_and_does_not_abort() {
    let h = AIPerfHarness::new_with(mock_all_400(Some(WARMUP_REQUESTS))).await;
    let (_fixture, r) = run_warmup_overflow(&h, &[WIDENED_ALLOWLIST]);

    assert!(
        r.success(),
        "a warmup-only context overflow must not abort the run; exit {}\nstdout: {}\nstderr: {}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let raw = r.artifacts.raw_records();
    let warmup: Vec<&Value> = raw
        .iter()
        .filter(|record| record["metadata"]["phase_name"] == "warmup")
        .collect();
    let profiling: Vec<&Value> = raw
        .iter()
        .filter(|record| record["metadata"]["phase_name"] == "profiling")
        .collect();
    assert_eq!(
        warmup.len(),
        WARMUP_REQUESTS as usize,
        "every warmup request left a raw row: {raw:?}"
    );
    assert_eq!(
        profiling.len(),
        PROFILING_REQUESTS as usize,
        "profiling ran clean after the overflowed warmup: {raw:?}"
    );
    for record in &warmup {
        let message = record
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or_default();
        assert!(
            message.to_lowercase().contains("simulated error"),
            "warmup row carries the injected overflow body: {record}"
        );
        assert_eq!(
            record["metadata"]["context_overflow_skip"],
            Value::Bool(true),
            "classified warmup overflow rides the records-side skip path: {record}"
        );
    }
    assert!(
        profiling
            .iter()
            .all(|record| record.get("error").is_none_or(Value::is_null)
                && record["metadata"]["context_overflow_skip"] == Value::Bool(false)),
        "profiling rows are clean and unflagged: {profiling:?}"
    );

    let report = r.artifacts.json();
    assert_eq!(
        report["warmup_metrics"]["context_overflow_count"],
        serde_json::json!({"unit": "requests", "avg": WARMUP_REQUESTS as f64}),
        "the warmup overflow count lands in the export: {report}"
    );
    assert_eq!(
        counter_total(&report, "skipped_context_overflow_count"),
        0.0,
        "no profiling-phase skip occurred: {report}"
    );
    assert_eq!(
        counter_total(&report, "error_request_count"),
        0.0,
        "skipped overflows are not errors: {report}"
    );
}

/// Negative boundary: an UNCLASSIFIED warmup failure (the default allowlist
/// never matches the mock's fixed body) keeps the degraded-pool protection —
/// the run aborts before profiling with the `trajectory_warmup_failed`
/// envelope.
#[tokio::test]
async fn unclassified_warmup_failure_still_aborts_with_named_envelope() {
    let h = AIPerfHarness::new_with(mock_all_400(None)).await;
    let (_fixture, r) = run_warmup_overflow(&h, &[]);

    assert_ne!(
        r.exit_code, 0,
        "a genuine warmup failure must still abort; stdout: {}\nstderr: {}",
        r.stdout, r.stderr
    );
    assert!(
        r.stdout.contains("trajectory_warmup_failed"),
        "the abort names the warmup-failure envelope on stdout: {}",
        r.stdout
    );
}

/// Phase scoping: the exemption never leaks into PROFILING. With the budget
/// one past the warmup count, the first profiling request overflows too, and
/// the run still dies — but on the profiling failure, not the warmup gate.
#[tokio::test]
async fn profiling_phase_overflow_is_not_exempted() {
    let h = AIPerfHarness::new_with(mock_all_400(Some(WARMUP_REQUESTS + 1))).await;
    let (_fixture, r) = run_warmup_overflow(&h, &[WIDENED_ALLOWLIST]);

    assert_ne!(
        r.exit_code, 0,
        "a profiling-phase overflow keeps the graph fail-fast default; \
         stdout: {}\nstderr: {}",
        r.stdout, r.stderr
    );
    assert!(
        !r.stderr.contains("trajectory_warmup_failed"),
        "the warmup gate does not fire — every warmup overflow was exempted: {}",
        r.stderr
    );
}
