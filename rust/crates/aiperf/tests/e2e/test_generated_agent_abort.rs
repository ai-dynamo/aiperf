// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Planned compaction abort attempts (`no_mutation_aborted`), end to end
//! through `aiperf profile` on a single process.
//!
//! The profile plans every compaction operation as an aborted attempt followed
//! by an `apply_once` attempt. The mock's fixed TTFT is far longer than the
//! planned abort deadline, so each aborted attempt is canceled client-side by
//! its own deadline before the first token. The tests read the per-request
//! export and the run report and assert:
//!
//! - every aborted attempt carries `cancelled_by_plan: true`, and every
//!   `apply_once` attempt succeeds and carries no `cancelled_by_plan`;
//! - the planned aborts are excluded from `error_request_count` and from the
//!   error summary, the run exits 0, and `--plan-fidelity-gate` passes it;
//! - when the deadline is longer than the response, the attempt completes, its
//!   row says `cancelled_by_plan: false`, and `--plan-fidelity-gate` fails the
//!   run on the single-process path (exit 1, `plan_fidelity_gate_failed`).

use std::path::{Path, PathBuf};

use aiperf_mock_server::config::MockServerConfig;
use aiperf_workloads::graph::generated_agent::model::CompactionExpectedEffect;
use aiperf_workloads::graph::generated_agent::{GeneratorConfig, TreePlanner};

use crate::common::*;

/// The mock's fixed time to first token, in milliseconds.
const SLOW_TTFT_MS: f64 = 300.0;

/// One tree of three turns with tools, subagents and completion disabled. The
/// context window is small enough that compaction is due before every later
/// turn, and every compaction operation plans an aborted first attempt.
fn profile(abort_after_ms: u64) -> String {
    format!(
        r#"schema_version = 5
seed = 42
[load]
num_sessions = 1
concurrent_sessions = 1
restart_delay_ms = {{ kind = "fixed", value = 0 }}
[trajectory]
turns = {{ kind = "fixed", value = 3 }}
think_time_ms = {{ kind = "fixed", value = 0 }}
output_tokens = {{ kind = "fixed", value = 8 }}
[tokens]
block_size = 4
system_prefix_tokens = {{ kind = "fixed", value = 8 }}
tool_catalog_tokens = {{ kind = "fixed", value = 8 }}
repository_tokens = {{ kind = "fixed", value = 8 }}
session_tokens = {{ kind = "fixed", value = 8 }}
user_tokens = {{ kind = "fixed", value = 8 }}
tool_result_tokens = {{ kind = "fixed", value = 8 }}
context_window_tokens = 96
[behavior]
tool_probability = 0.0
parallel_tool_probability = 0.0
subagent_probability = 0.0
swarm_probability = 0.0
completion_probability = 0.0
[compaction]
trigger_fraction = 0.5
summary_input_tokens = {{ kind = "fixed", value = 8 }}
summary_output_tokens = {{ kind = "fixed", value = 8 }}
retained_recent_tokens = 8
abort_probability = 1.0
retry_probability = 0.0
max_attempts = 2
abort_after_ms = {{ kind = "fixed", value = {abort_after_ms} }}
"#
    )
}

fn write_profile(text: &str) -> (tempfile::TempDir, PathBuf) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("abort.toml");
    std::fs::write(&path, text).unwrap();
    (directory, path)
}

/// The plan's own count of requests and of aborted attempts.
fn planned_counts(text: &str) -> (usize, usize) {
    let config = GeneratorConfig::parse(text).unwrap().resolve().unwrap();
    let planner = TreePlanner::new(config).unwrap();
    let trees = planner.tree_count().expect("a streams profile is finite");
    let mut requests = 0;
    let mut aborts = 0;
    for index in 0..trees {
        let tree = planner.plan_tree(index).unwrap();
        requests += tree.nodes.len();
        aborts += tree
            .nodes
            .iter()
            .filter(|node| {
                node.compaction_attempt.as_ref().is_some_and(|attempt| {
                    attempt.expected_effect == CompactionExpectedEffect::NoMutationAborted
                })
            })
            .count();
    }
    (requests, aborts)
}

/// A mock whose TTFT is far beyond the planned abort deadline.
fn slow_mock() -> MockServerConfig {
    MockServerConfig {
        fast: false,
        workers: 8,
        no_tokenizer: true,
        ttft: SLOW_TTFT_MS,
        itl: 1.0,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        ..Default::default()
    }
}

/// The documented journey on one process (no `--worker-groups`), with `extra`
/// appended. `ignore_eos` makes each successful request report exactly its
/// planned output budget, so the gate judges only the abort.
fn run(h: &AIPerfHarness, profile: &Path, extra: &str) -> RunResult {
    h.run_without_tokenizer(&format!(
        "--model generated-model --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type generated_agent --tokenizer builtin \
         --extra-inputs ignore_eos:true --ui simple {extra}",
        h.mock.url,
        profile.display()
    ))
}

/// The per-request rows whose plan marks them with `expected_effect`.
fn rows_with_effect<'a>(
    rows: &'a [serde_json::Value],
    expected_effect: &str,
) -> Vec<&'a serde_json::Value> {
    rows.iter()
        .filter(|row| row["metadata"]["compaction_expected_effect"] == expected_effect)
        .collect()
}

fn has_error(row: &serde_json::Value) -> bool {
    row.get("error").is_some_and(|error| !error.is_null())
}

fn counter(report: &serde_json::Value, name: &str) -> f64 {
    report
        .pointer(&format!("/{name}/avg"))
        .or_else(|| report.get(name))
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0)
}

/// Each aborted attempt is canceled by its own deadline, is credited to the
/// plan rather than counted as an error, and releases the `apply_once` attempt
/// that follows it.
#[tokio::test]
async fn planned_aborts_fire_and_are_not_errors() {
    const ABORT_AFTER_MS: u64 = 20;
    let text = profile(ABORT_AFTER_MS);
    let (planned_requests, planned_aborts) = planned_counts(&text);
    assert!(
        planned_aborts > 0,
        "the profile must plan at least one aborted attempt or this test proves nothing"
    );
    let (_directory, path) = write_profile(&text);

    for gate in ["", "--plan-fidelity-gate"] {
        let h = AIPerfHarness::new_with(slow_mock()).await;
        let result = run(&h, &path, gate);
        assert_eq!(result.exit_code, 0, "gate={gate:?}: {}", result.output());

        let rows = result.artifacts.jsonl();
        assert_eq!(
            rows.len(),
            planned_requests,
            "every planned request has one row: {rows:#?}"
        );

        let aborted = rows_with_effect(&rows, "no_mutation_aborted");
        assert_eq!(aborted.len(), planned_aborts, "{rows:#?}");
        for row in &aborted {
            assert_eq!(
                row["metadata"]["cancelled_by_plan"],
                serde_json::json!(true),
                "the planned deadline fired: {row}"
            );
            // The client cancellation is still the row's terminal: it is
            // errored at the transport, just not counted as an error.
            assert!(has_error(row), "a fired abort keeps its 499 row: {row}");
        }

        let applied = rows_with_effect(&rows, "apply_once");
        assert_eq!(
            applied.len(),
            planned_aborts,
            "each aborted attempt is followed by one apply_once attempt: {rows:#?}"
        );
        for row in &applied {
            assert!(!has_error(row), "the apply_once attempt succeeds: {row}");
            assert!(
                row["metadata"].get("cancelled_by_plan").is_none(),
                "only planned-abort rows carry cancelled_by_plan: {row}"
            );
            assert_eq!(
                row["metadata"]["predecessor_failed"],
                serde_json::json!(false),
                "a fired planned abort is not a failed predecessor: {row}"
            );
        }
        assert!(
            rows.iter()
                .filter(|row| row["metadata"]["compaction_expected_effect"]
                    != "no_mutation_aborted")
                .all(|row| !has_error(row)),
            "only the planned aborts end errored: {rows:#?}"
        );

        let report = result.artifacts.json();
        assert_eq!(
            counter(&report, "error_request_count"),
            0.0,
            "planned aborts are excluded from the error count: {report}"
        );
        assert_eq!(
            report["error_summary"],
            serde_json::json!([]),
            "planned aborts are excluded from the error summary: {report}"
        );
    }
}

/// A deadline longer than the response never fires: the attempt completes,
/// its row says so, and the single-process plan-fidelity gate fails the run.
#[tokio::test]
async fn an_unfired_planned_abort_fails_the_single_process_gate() {
    const NEVER_FIRES_MS: u64 = 60_000;
    let text = profile(NEVER_FIRES_MS);
    let (_, planned_aborts) = planned_counts(&text);
    assert!(planned_aborts > 0);
    let (_directory, path) = write_profile(&text);

    // The default mock is fast, so every response beats the deadline.
    let h = AIPerfHarness::new().await;
    let gated = run(&h, &path, "--plan-fidelity-gate");
    assert_eq!(gated.exit_code, 1, "{}", gated.output());
    assert!(
        gated.output().contains("plan_fidelity_gate_failed"),
        "the gate names its failure: {}",
        gated.output()
    );
    assert!(
        gated.output().contains(&format!(
            "{planned_aborts} planned abort(s) did not end aborted"
        )),
        "the gate fails on the unfired aborts: {}",
        gated.output()
    );

    let rows = gated.artifacts.jsonl();
    let aborted = rows_with_effect(&rows, "no_mutation_aborted");
    assert_eq!(aborted.len(), planned_aborts, "{rows:#?}");
    for row in &aborted {
        assert_eq!(
            row["metadata"]["cancelled_by_plan"],
            serde_json::json!(false),
            "an attempt that completed before its deadline was not aborted: {row}"
        );
        assert!(!has_error(row), "{row}");
    }
}
