// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-binary replay of every scheduling oracle case no other suite runs.
//!
//! `scheduling_python_62510dc2b.json` carries 17 pinned oracle cases. Only five
//! are referenced by `test_scheduling_shapes` / `test_scheduling_budget`. This
//! driver executes the remaining twelve (the error, cancel and drain
//! continuation vectors) through the real binary and a deterministic mock:
//!
//! * the per-session chains the oracle issued (conversation, turn) must be the
//!   chains the native run issued, including every continuation after a failed
//!   or cancelled return (`handle_credit_return` ignores the error);
//! * a failed case must reach the wire as errored records and a cancelled case
//!   as cancelled records, with the run exiting non-zero because every request
//!   failed;
//! * for completed cases the native run must not issue earlier than the oracle
//!   timeline. Only the lower bound is asserted: real-clock jitter can delay an
//!   issue but pacing can never advance it, so the bound is load-insensitive.
//!
//! Exact virtual `issued_ns` timelines belong to a `SimClock` driver over the
//! workload seams; this suite proves reachability and chain semantics only.
//!
//! The final test is a registry guard: a fixture case that no suite names fails
//! it, so a case cannot silently lose its driver.

use std::collections::BTreeMap;
use std::path::Path;

use crate::common::{AIPerfHarness, tuned_mock_config};
use serde_json::Value;

use super::scheduling_fixtures::{fixture_case, multi_turn_row};

/// Pacing may be late under load but never early; allow a small clock skew.
const EARLY_ISSUE_SLACK_MS: f64 = 5.0;

fn write_dataset(dir: &Path, input: &Value) -> (std::path::PathBuf, usize) {
    let fixed = input["kind"] == "fixed";
    let path = dir.join("oracle-case.jsonl");
    let mut lines = String::new();
    let mut count = 0_usize;
    for conversation in input["conversations"].as_array().unwrap() {
        if fixed {
            for turn in conversation["turns"].as_array().unwrap() {
                let mut turn = turn.clone();
                turn["session_id"] = conversation["session_id"].clone();
                lines.push_str(&turn.to_string());
                lines.push('\n');
                count += 1;
            }
        } else {
            lines.push_str(&multi_turn_row(conversation).to_string());
            lines.push('\n');
            count += 1;
        }
    }
    std::fs::write(&path, lines).unwrap();
    (path, count)
}

fn profile_args(input: &Value, url: &str, dataset: &Path, entries: usize) -> String {
    let mut args = format!(
        "--model gpt-4 --url {url} --endpoint-type chat --streaming --tokenizer cl100k_base \
         --workers-max 1 --output-tokens-mean 1 --output-tokens-stddev 0 \
         --export-level raw --ui none --input-file {}",
        dataset.display()
    );
    let duration = input["duration_ms"]
        .as_f64()
        .map(|milliseconds| milliseconds / 1000.0);
    match input["kind"].as_str().unwrap() {
        "rate" => {
            args.push_str(&format!(
                " --custom-dataset-type multi_turn --request-rate {} --arrival-pattern constant",
                input["rate"]
            ));
        }
        "user" => {
            args.push_str(&format!(
                " --custom-dataset-type multi_turn --num-users {} --user-centric-rate {}",
                input["users"], input["rate"]
            ));
        }
        "fixed" => {
            args.push_str(&format!(
                " --fixed-schedule --custom-dataset-type mooncake_trace --num-dataset-entries {entries}"
            ));
            if input["auto_offset"] == true {
                args.push_str(" --fixed-schedule-auto-offset");
            }
            if let Some(offset) = input["start_offset"].as_u64() {
                args.push_str(&format!(" --fixed-schedule-start-offset {offset}"));
            }
        }
        other => panic!("unsupported oracle case kind {other}"),
    }
    if let Some(requests) = input["requests"].as_u64() {
        args.push_str(&format!(" --request-count {requests}"));
    }
    if let Some(sessions) = input["sessions"].as_u64() {
        args.push_str(&format!(" --num-conversations {sessions}"));
    }
    if let Some(seconds) = duration {
        args.push_str(&format!(" --benchmark-duration {seconds}"));
    }
    if input["terminal"] == "canceled" {
        args.push_str(&format!(
            " --request-cancellation-rate 100 --request-cancellation-delay {}",
            input["latency_ms"].as_f64().unwrap() / 1000.0
        ));
    }
    args
}

type Chain = Vec<(String, u64)>;

fn oracle_chains(case: &Value) -> Vec<Chain> {
    let mut sessions = BTreeMap::<String, Chain>::new();
    for issued in case["issued"].as_array().unwrap() {
        sessions
            .entry(issued["session"].as_str().unwrap().to_owned())
            .or_default()
            .push((
                issued["conversation"].as_str().unwrap().to_owned(),
                issued["turn"].as_u64().unwrap(),
            ));
    }
    let mut chains: Vec<_> = sessions.into_values().collect();
    chains.sort();
    chains
}

/// Run one oracle case through the native binary and compare it with the
/// pinned oracle issuance.
async fn run_oracle_case(name: &str) {
    let case = fixture_case(name);
    let input = &case["input"];
    let terminal = input["terminal"].as_str().unwrap_or("completed");
    let latency_ms = input["latency_ms"].as_f64().unwrap();
    // A cancelled return needs the request still in flight when the client
    // cancels it, so the mock outlives the cancellation delay.
    let mock_latency_ms = if terminal == "canceled" {
        latency_ms + 1000.0
    } else {
        latency_ms
    };
    let mut mock = tuned_mock_config(mock_latency_ms, 0.0);
    if terminal == "failed" {
        mock.error_rate = 100.0;
        mock.error_status_codes = vec![503];
    }
    let harness = if terminal == "failed" {
        // The mock's pre-stream error injection is otherwise immediate, which
        // cannot exercise the oracle's late-error re-anchoring vector. Delay
        // the complete error response by the fixture's authored latency; no
        // partial content or tokenizer work changes the continuation callback.
        let delay = std::time::Duration::from_secs_f64(latency_ms / 1000.0);
        AIPerfHarness::new_with_router(mock, move |router, _state| {
            router.layer(axum::middleware::from_fn(
                move |request: axum::http::Request<axum::body::Body>,
                      next: axum::middleware::Next| async move {
                    tokio::time::sleep(delay).await;
                    next.run(request).await
                },
            ))
        })
        .await
    } else {
        AIPerfHarness::new_with(mock).await
    };
    let dir = tempfile::tempdir().unwrap();
    let (dataset, entries) = write_dataset(dir.path(), input);
    let result = harness.run_timeout(
        &profile_args(input, &harness.mock.url, &dataset, entries),
        60,
    );
    if terminal == "completed" {
        assert!(
            result.success(),
            "{name}: exit {}\nstdout:\n{}\nstderr:\n{}",
            result.exit_code,
            result.stdout,
            result.stderr
        );
    } else {
        assert_eq!(
            result.exit_code, 1,
            "{name}: every {terminal} request must fail the run\n{}\n{}",
            result.stdout, result.stderr
        );
    }

    let mut rows = result.artifacts.jsonl();
    rows.sort_by_key(|row| {
        row["metadata"]["credit_issued_monotonic_ns"]
            .as_i64()
            .unwrap_or_else(|| panic!("{name}: row without an issue stamp: {row}"))
    });
    let expected = case["issued"].as_array().unwrap();
    assert_eq!(
        rows.len(),
        expected.len(),
        "{name}: the native run issued a different number of requests than the oracle"
    );

    let mut native_sessions = BTreeMap::<String, Chain>::new();
    for row in &rows {
        let metadata = &row["metadata"];
        native_sessions
            .entry(metadata["x_correlation_id"].as_str().unwrap().to_owned())
            .or_default()
            .push((
                metadata["conversation_id"].as_str().unwrap().to_owned(),
                metadata["turn_index"].as_u64().unwrap(),
            ));
        let was_cancelled = metadata["was_cancelled"].as_bool().unwrap_or(false);
        match terminal {
            "canceled" => assert!(was_cancelled, "{name}: {row}"),
            "failed" => {
                assert!(!row["error"].is_null(), "{name}: expected an error: {row}");
                assert!(!was_cancelled, "{name}: {row}");
            }
            _ => {
                assert!(row["error"].is_null(), "{name}: unexpected error: {row}");
                assert!(!was_cancelled, "{name}: {row}");
            }
        }
    }
    let mut native: Vec<Chain> = native_sessions.into_values().collect();
    native.sort();
    assert_eq!(
        native,
        oracle_chains(&case),
        "{name}: the issued per-session chains must match the oracle, including every \
         continuation after a {terminal} return\nnative rows: {rows:#?}"
    );

    if terminal == "completed" {
        let origin_native = rows[0]["metadata"]["credit_issued_monotonic_ns"]
            .as_i64()
            .unwrap();
        let origin_oracle = expected[0]["issued_ns"].as_i64().unwrap();
        for (row, expected) in rows.iter().zip(expected) {
            let native_ms = (row["metadata"]["credit_issued_monotonic_ns"]
                .as_i64()
                .unwrap()
                - origin_native) as f64
                / 1e6;
            let oracle_ms = (expected["issued_ns"].as_i64().unwrap() - origin_oracle) as f64 / 1e6;
            assert!(
                native_ms + EARLY_ISSUE_SLACK_MS >= oracle_ms,
                "{name}: {} turn {} issued at +{native_ms:.1}ms, before the oracle's +{oracle_ms:.1}ms",
                expected["conversation"],
                expected["turn"]
            );
        }
    }
}

macro_rules! oracle_case {
    ($test:ident, $name:literal) => {
        #[tokio::test]
        async fn $test() {
            run_oracle_case($name).await;
        }
    };
}

oracle_case!(rate_continuation_priority, "rate_continuation_priority");
oracle_case!(
    rate_think_time_and_session_drain,
    "rate_think_time_and_session_drain"
);
oracle_case!(rate_duration_drain, "rate_duration_drain");
oracle_case!(rate_error_continuation, "rate_error_continuation");
oracle_case!(
    rate_cancelled_return_continuation,
    "rate_cancelled_return_continuation"
);
oracle_case!(
    rate_cap_mid_session_late_errors,
    "rate_cap_mid_session_late_errors"
);
oracle_case!(
    fixed_manual_offset_equal_deadlines,
    "fixed_manual_offset_equal_deadlines"
);
oracle_case!(fixed_error_continues, "fixed_error_continues");
oracle_case!(
    fixed_cancelled_return_continues,
    "fixed_cancelled_return_continues"
);
oracle_case!(user_duration_drain, "user_duration_drain");
oracle_case!(user_late_error_reanchors, "user_late_error_reanchors");
oracle_case!(
    user_cancelled_return_continues,
    "user_cancelled_return_continues"
);

/// Every pinned oracle case must be named by a suite that executes it.
///
/// The names are read from the fixture and searched, as quoted literals, in
/// the sources of the suites that call `fixture_case` / `run_case` /
/// `oracle_case!`. A case added to the fixture without a driver, or a driver
/// deleted while its case remains, fails here instead of going unexercised.
#[test]
fn every_scheduling_oracle_case_is_executed_by_a_suite() {
    let fixture: Value =
        serde_json::from_str(aiperf_test_support::SCHEDULING_PYTHON_62510DC2B).unwrap();
    let suites = [
        include_str!("test_scheduling_shapes.rs"),
        include_str!("test_scheduling_budget.rs"),
        include_str!("test_scheduling_oracle_cases.rs"),
    ]
    .join("\n");
    let unreferenced: Vec<String> = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| case["input"]["name"].as_str().unwrap().to_owned())
        .filter(|name| !suites.contains(&format!("\"{name}\"")))
        .collect();
    assert!(
        unreferenced.is_empty(),
        "scheduling oracle cases without an executing driver: {unreferenced:?}"
    );
}

// ---------------------------------------------------------------------------
// Fixed-schedule offset policy: timing-vector capture and controls.
//
// The twelve oracle cases above, and the five already run elsewhere, replay one
// offset policy per case body. An auto-offset body is the same trace as a plain
// fixed body, so none of them can tell `auto_offset` true from false or from a
// manual `start_offset`: all three issue the same relative gaps. The only
// observable differences are (a) which entries survive the start offset and
// (b) how long the run waits before its first issue. This section captures both
// for one trace so the policy is checked by its own evidence instead of being
// inferred from a body that cannot disagree.
// ---------------------------------------------------------------------------

/// Relative timestamps; each arm chooses its absolute trace origin.
const OFFSET_TRACE: [(&str, u64); 3] = [("c0", 0), ("c1", 50), ("c2", 120)];

/// A missed normalization must exceed the existing 60s process watchdog, without
/// imposing a wall-time ceiling on healthy startup, tokenization or reporting.
const EXPLICIT_OFFSET_ORIGIN_MS: u64 = 86_400_000;

struct OffsetArm {
    /// (conversation, issue time in ms relative to the first issue), oldest first.
    vector: Vec<(String, f64)>,
}

async fn run_offset_arm(extra: &str, origin_ms: u64) -> OffsetArm {
    let harness = AIPerfHarness::new_with(tuned_mock_config(10.0, 0.0)).await;
    let dir = tempfile::tempdir().unwrap();
    let dataset = dir.path().join("offset-trace.jsonl");
    let mut lines = String::new();
    for (conversation, timestamp) in OFFSET_TRACE {
        lines.push_str(
            &serde_json::json!({
                "session_id": conversation,
                "timestamp": origin_ms + timestamp,
                "text": conversation,
                "input_length": 1,
                "output_length": 1,
            })
            .to_string(),
        );
        lines.push('\n');
    }
    std::fs::write(&dataset, lines).unwrap();
    let args = format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming --tokenizer cl100k_base \
         --workers-max 1 --output-tokens-mean 1 --output-tokens-stddev 0 \
         --export-level raw --ui none --input-file {} --fixed-schedule \
         --custom-dataset-type mooncake_trace --num-dataset-entries {} {extra}",
        harness.mock.url,
        dataset.display(),
        OFFSET_TRACE.len()
    );
    let result = harness.run_timeout(&args, 60);
    assert!(result.success(), "{extra}: {}", result.stderr);
    let mut rows = result.artifacts.jsonl();
    rows.sort_by_key(|row| {
        row["metadata"]["credit_issued_monotonic_ns"]
            .as_i64()
            .expect("issue stamp")
    });
    let origin = rows[0]["metadata"]["credit_issued_monotonic_ns"]
        .as_i64()
        .unwrap();
    let vector = rows
        .iter()
        .map(|row| {
            (
                row["metadata"]["conversation_id"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
                (row["metadata"]["credit_issued_monotonic_ns"]
                    .as_i64()
                    .unwrap()
                    - origin) as f64
                    / 1e6,
            )
        })
        .collect();
    OffsetArm { vector }
}

fn assert_never_early(arm: &OffsetArm, expected_ms: &[(&str, f64)], label: &str) {
    let conversations: Vec<&str> = arm.vector.iter().map(|(name, _)| name.as_str()).collect();
    let expected_names: Vec<&str> = expected_ms.iter().map(|(name, _)| *name).collect();
    assert_eq!(conversations, expected_names, "{label}: surviving entries");
    for ((name, native), (_, oracle)) in arm.vector.iter().zip(expected_ms) {
        assert!(
            native + EARLY_ISSUE_SLACK_MS >= *oracle,
            "{label}: {name} issued at +{native:.1}ms, before the schedule's +{oracle:.1}ms"
        );
    }
}

/// Explicit auto-offset shifts a distant first timestamp to zero without
/// dropping entries; a manual start offset at the second timestamp drops the
/// first entry. Both arms must finish within the unchanged process watchdog:
/// replaying the absolute one-day timestamp cannot masquerade as normalization.
/// Exact first-issue timing belongs to the fixed-schedule SimClock companion,
/// not an upper bound on this process's startup and reporting wall time.
#[tokio::test]
async fn explicit_auto_and_manual_fixed_offsets_replay_different_entries() {
    let auto = run_offset_arm("--fixed-schedule-auto-offset", EXPLICIT_OFFSET_ORIGIN_MS).await;
    assert_never_early(
        &auto,
        &[("c0", 0.0), ("c1", 50.0), ("c2", 120.0)],
        "auto offset",
    );

    let manual = run_offset_arm(
        &format!(
            "--fixed-schedule-start-offset {}",
            EXPLICIT_OFFSET_ORIGIN_MS + 50
        ),
        EXPLICIT_OFFSET_ORIGIN_MS,
    )
    .await;
    assert_never_early(&manual, &[("c1", 0.0), ("c2", 70.0)], "manual offset");
}
