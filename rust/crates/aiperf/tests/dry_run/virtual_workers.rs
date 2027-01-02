// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end coverage for single-reactor dry-run virtual workers.

use crate::common;

use std::collections::{BTreeMap, BTreeSet};

use common::{Artifacts, run_config};
use serde_json::Value;

fn config(runtime: &str, virtual_workers: &str, profiling: &str) -> String {
    let virtual_workers = virtual_workers
        .lines()
        .map(|line| format!("  {line}"))
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        r#"schemaVersion: "2.0"
randomSeed: 7
runtime:
{runtime}
benchmark:
  model: openai/gpt-oss-120b
  tokenizer: {{name: cl100k_base}}
  transport:
    type: dry_run
    clock: sim
    ttft_ms: 10
    itl_ms: 2
    virtual_workers:
{virtual_workers}
  endpoint:
    type: chat
    url: http://127.0.0.1:8000
    streaming: true
  dataset:
    type: synthetic
    prompts: {{isl: 20, osl: 4}}
  profiling:
{profiling}
  artifacts:
    dir: $ARTIFACT_DIR
"#
    )
}

fn records_by_session(records: &[Value]) -> BTreeMap<String, BTreeSet<String>> {
    let mut assignments = BTreeMap::<String, BTreeSet<String>>::new();
    for record in records {
        assignments
            .entry(
                record["metadata"]["x_correlation_id"]
                    .as_str()
                    .expect("correlation id")
                    .to_owned(),
            )
            .or_default()
            .insert(
                record["metadata"]["worker_id"]
                    .as_str()
                    .expect("worker id")
                    .to_owned(),
            );
    }
    assignments
}

#[test]
fn graph_virtual_clock_reports_one_prepared_reactor_not_eight_requested_workers() {
    // The floor preserves eight through generic concurrency capping; only the
    // later virtual-clock placement reduces the prepared width to one.
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/dag/multi_root_single_turn.dag.jsonl"
    );
    let yaml = format!(
        r#"schemaVersion: "2.0"
randomSeed: 7
runtime:
  workers: 8
  workers_min: 8
  ui: none
benchmark:
  model: test-chat-model
  tokenizer: {{name: cl100k_base}}
  transport: {{type: dry_run, clock: sim, ttft_ms: 10, itl_ms: 2}}
  endpoint: {{type: chat, url: "http://127.0.0.1:8000", streaming: true}}
  dataset: {{type: file, path: "{fixture}", format: dag_jsonl}}
  profiling: {{type: concurrency, sessions: 1, concurrency: 1}}
  artifacts: {{dir: $ARTIFACT_DIR}}
"#
    );
    let run = run_config(&yaml);
    run.assert_success();
    let raw = run.artifacts.native_report();
    assert_eq!(raw["run"]["requested_workers"], 8);
    assert_eq!(raw["run"]["executed_workers"], 1);
    assert_eq!(raw["run"]["graph"]["worker_count"], 1);
    assert_eq!(raw["run"]["graph"]["root_count"], 2);
    assert!(raw["run"].get("graph_facts_omission").is_none());
}

#[test]
fn centralized_routing_keeps_multiturn_sessions_affine() {
    let yaml = config(
        "  workers: 4\n  dispatch: centralized",
        "    enabled: true",
        "    type: concurrency\n    sessions: 8\n    concurrency: 4",
    )
    .replace(
        "    prompts: {isl: 20, osl: 4}",
        "    prompts: {isl: 20, osl: 4}\n    turns: {mean: 3, stddev: 0}",
    );
    let run = run_config(&yaml);
    run.assert_success();
    assert!(
        records_by_session(&run.artifacts.jsonl())
            .values()
            .all(|workers| workers.len() == 1),
        "centralized routing moved a session between workers"
    );
}

#[test]
fn worker_profiles_scale_ttft_and_itl_after_placement() {
    let yaml = config(
        "  workers: 2\n  dispatch: centralized",
        "    enabled: true\n    profiles:\n      - worker: 1\n        ttft_multiplier: 2.0\n        itl_multiplier: 1.5",
        "    type: concurrency\n    requests: 2\n    concurrency: 2",
    );
    let run = run_config(&yaml);
    run.assert_success();
    for record in run.artifacts.jsonl() {
        let worker = record["metadata"]["worker_id"].as_str().expect("worker id");
        let expected = if worker == "dry-run-1" {
            (20.0, 3.0)
        } else {
            (10.0, 2.0)
        };
        assert_eq!(
            Artifacts::metric(&record, "time_to_first_token"),
            expected.0
        );
        assert_eq!(
            Artifacts::metric(&record, "inter_token_latency"),
            expected.1
        );
    }
}

/// With virtual workers off, records carry no virtual placement at all: no
/// `worker_assignment_index`, and a `worker_id` naming the REAL shard that ran the
/// request rather than a modeled `dry-run-{n}` slot.
///
/// `worker_id == "rust-0"` for every record of a 4-worker run would be the
/// export's fallback for a record no executing worker stamped, not an
/// observation: the artifact would claim one worker executed all four shards'
/// requests.
#[test]
fn disabled_mode_reports_the_real_shard_and_no_virtual_placement() {
    const WORKERS: u64 = 4;
    let yaml = config(
        "  workers: 4\n  dispatch: independent",
        "    enabled: false",
        "    type: concurrency\n    requests: 3\n    concurrency: 2",
    );
    let run = run_config(&yaml);
    run.assert_success();
    for record in run.artifacts.jsonl() {
        let worker = record["metadata"]["worker_id"]
            .as_str()
            .expect("worker id")
            .to_owned();
        let index: u64 = worker
            .strip_prefix("rust-")
            .and_then(|suffix| suffix.parse().ok())
            .unwrap_or_else(|| {
                panic!("a non-virtual run names a real shard as rust-{{n}}, got {worker}")
            });
        assert!(
            index < WORKERS,
            "worker_id {worker} is outside the run's 0..{WORKERS} worker grid"
        );
        assert!(record["metadata"].get("worker_assignment_index").is_none());
    }
}

#[test]
fn cancellation_records_are_terminal_and_later_assignments_continue() {
    let yaml = config(
        "  workers: 3\n  dispatch: centralized",
        "    enabled: true",
        "    type: concurrency\n    requests: 6\n    concurrency: 2\n    cancellation: {rate: 100, delay: 0}",
    );
    let run = run_config(&yaml);
    assert!(
        !run.success(),
        "an all-cancelled run must fail its terminal outcome: {}",
        String::from_utf8_lossy(&run.output.stderr)
    );
    assert!(
        !String::from_utf8_lossy(&run.output.stderr)
            .contains("All 6 inference request(s) were cancelled"),
        "must not add a native-only all-cancelled diagnostic: {}",
        String::from_utf8_lossy(&run.output.stderr)
    );
    let records = run.artifacts.jsonl();
    assert_eq!(records.len(), 6);
    for (index, record) in records.iter().enumerate() {
        assert_eq!(record["metadata"]["was_cancelled"], true);
        assert_eq!(record["error"]["code"], 499);
        assert_eq!(record["metadata"]["worker_assignment_index"], index as u64);
    }
}

#[test]
fn virtual_workers_reject_independent_and_real_clock() {
    let sharded = config(
        "  workers: 2\n  dispatch: independent",
        "    enabled: true",
        "    type: concurrency\n    requests: 2\n    concurrency: 1",
    );
    let run = run_config(&sharded);
    assert!(!run.success());
    assert!(
        String::from_utf8_lossy(&run.output.stderr).contains("do not yet support runtime.dispatch")
    );

    let real = config(
        "  workers: 2\n  dispatch: centralized",
        "    enabled: true",
        "    type: concurrency\n    requests: 2\n    concurrency: 1",
    )
    .replace("clock: sim", "clock: real");
    let run = run_config(&real);
    assert!(!run.success());
    assert!(String::from_utf8_lossy(&run.output.stderr).contains("require clock: sim"));
}
