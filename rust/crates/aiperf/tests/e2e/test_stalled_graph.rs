// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A graph whose barrier cycle deadlocks part of the trace must fail the run by
//! name through the real `aiperf profile` path, never hang and never drop the
//! deadlocked nodes silently.
//!
//! `barrier-cycle.conditional.yaml`: `a` dispatch-triggers `c`, `b`
//! completion-triggers `c`, and `b` requires `c`'s output. `a` is the runnable
//! branch; `b` and `c` park on each other. Static placement admits the plan
//! because `a` can fire, so the deadlock is only observable at run time.

use crate::common;
use common::*;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/graph_tools/barrier-cycle.conditional.yaml"
);

#[tokio::test]
async fn a_barrier_cycle_beside_a_runnable_branch_fails_the_run_by_name() {
    let harness = AIPerfHarness::new().await;
    // The generous timeout only turns a hang into a failure; the run itself must
    // end as soon as the runnable branch drains.
    let result = harness.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type conditional_graph --num-conversations 1 --concurrency 1 \
             --workers-max 1 --export-level raw --ui simple",
            harness.mock.url
        ),
        120,
    );
    let output = format!("{}\n{}", result.stdout, result.stderr);
    assert_ne!(
        result.exit_code, 0,
        "a stalled trace must not report success:\n{output}"
    );
    assert!(
        output.contains("stalled"),
        "the failure names the stall:\n{output}"
    );
    assert!(
        output.contains("node \"b\" waiting on channel \"c_out\" (written by \"c\")"),
        "the parked reader is named with its channel and writer:\n{output}"
    );
    assert!(
        output.contains("node \"c\" waiting on completion of \"b\""),
        "the barrier target is named with its unreached source:\n{output}"
    );
    // The runnable branch happened and stays recorded in the native artifacts:
    // exactly one raw record, for node `a` (the correlation id ends with the
    // node id); the parked nodes `b` and `c` never reached the wire.
    let raw = result.artifacts.raw_records();
    let nodes: Vec<&str> = raw
        .iter()
        .map(|record| {
            record["metadata"]["x_correlation_id"]
                .as_str()
                .and_then(|id| id.rsplit(':').next())
                .unwrap_or_else(|| panic!("record without a correlation id: {record}"))
        })
        .collect();
    assert_eq!(
        nodes,
        ["a"],
        "only the completed branch's request is recorded:\n{output}"
    );
}

const CUTOFF_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/e2e/fixtures/conditional/stalled_cutoff.yaml"
);

/// A sending cutoff beside a residual cycle: the run still succeeds (a valid
/// cutoff is never a failure), and the only user-visible trace of the deadlock
/// is one warn line. It must
/// reach the user under the DEFAULT logging environment (no `AIPERF_LOG`, no
/// `RUST_LOG`), both on the console and in the log file, naming the stalled
/// nodes and not the abandoned pending work.
#[tokio::test]
async fn a_cutoff_beside_a_residual_cycle_warns_by_name_under_default_logging() {
    let harness = AIPerfHarness::new().await;
    // The subprocess inherits this test process's environment, so an ambient
    // `AIPERF_LOG` / `RUST_LOG` filter could hide the line (an error-only filter)
    // or make this pass without proving DEFAULT logging (a permissive one). Strip
    // both so the run uses the product's default filter.
    let result = harness.run_env_without(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {CUTOFF_FIXTURE} \
             --custom-dataset-type conditional_graph --num-conversations 1 --concurrency 1 \
             --workers-max 1 --benchmark-duration 3 --benchmark-grace-period 20 \
             --export-level raw --ui simple",
            harness.mock.url
        ),
        &[],
        &["AIPERF_LOG", "RUST_LOG"],
    );
    assert_eq!(
        result.exit_code, 0,
        "a valid cutoff stays a success even with a residual cycle:\n{}\n{}",
        result.stdout, result.stderr
    );
    let console = format!("{}\n{}", result.stdout, result.stderr);
    let log = std::fs::read_to_string(result.artifacts.dir.join("logs/aiperf.log"))
        .unwrap_or_else(|error| panic!("no log file: {error}\n{console}"));
    let message = "trace truncated with nodes that were already deadlocked and could never \
                   have run, with or without the cutoff";
    let named = "stalled_nodes=\"b\" waiting on channel \"c_out\" (written by \"c\"); \
                 \"c\" waiting on completion of \"b\"";
    for (surface, text) in [("console", &console), ("log file", &log)] {
        let lines: Vec<&str> = text.lines().filter(|line| line.contains(message)).collect();
        assert_eq!(
            lines.len(),
            1,
            "{surface}: exactly one warn line for the affected trace:\n{text}"
        );
        let line = lines[0];
        assert!(
            line.contains("WARNING"),
            "{surface}: logged as a warning: {line}"
        );
        assert!(
            line.contains(named),
            "{surface}: names the stalled nodes: {line}"
        );
        assert!(
            !line.contains("slow"),
            "{surface}: the abandoned pending work is not named: {line}"
        );
    }
}
