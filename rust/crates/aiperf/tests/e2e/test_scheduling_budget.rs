// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-binary tight-budget proof against oracle 62510dc2b vectors.
//! One group exercises the changed local StopChecker across worker threads;
//! two groups characterize the separate controller issuer over OS processes.
//! Real-clock chain shapes remain latency-sensitive despite wide fixture margins.

use std::collections::{BTreeMap, BTreeSet};

use crate::common::{self, AIPerfHarness, tuned_mock_config};
use serde_json::Value;

use super::scheduling_fixtures::{fixture_case, multi_turn_row};

async fn run_case(name: &str, worker_groups: usize) -> common::RunResult {
    let case = fixture_case(name);
    let input = &case["input"];
    let cancelled = input["terminal"] == "canceled";
    let latency_ms = input["latency_ms"].as_f64().unwrap();
    let mock_latency_ms = if cancelled {
        latency_ms + 1000.0
    } else {
        latency_ms
    };
    let harness = AIPerfHarness::new_with(tuned_mock_config(mock_latency_ms, 0.0)).await;
    let dir = tempfile::tempdir().unwrap();
    let dataset_path = dir.path().join("conversations.jsonl");
    let mut dataset = String::new();
    for conversation in input["conversations"].as_array().unwrap() {
        dataset.push_str(&multi_turn_row(conversation).to_string());
        dataset.push('\n');
    }
    std::fs::write(&dataset_path, dataset).unwrap();
    let config_path = dir.path().join("budget.yaml");
    std::fs::write(
        &config_path,
        format!(
            r#"schemaVersion: "2.0"
randomSeed: 7
runtime:
  workers: 4
  worker_groups: {worker_groups}
  dispatch: centralized
  ui: none
benchmark:
  model: gpt-4
  tokenizer: {{name: cl100k_base}}
  endpoint:
    type: chat
    url: {}
    streaming: true
  dataset:
    type: file
    format: multi_turn
    path: {}
  phases:
    - name: profiling
      type: constant
      rate: {}
      requests: {}
  artifacts:
    raw: true
    records: [jsonl]
"#,
            harness.mock.url,
            dataset_path.display(),
            input["rate"],
            input["requests"]
        ),
    )
    .unwrap();
    let cancellation = if cancelled {
        format!(
            " --request-cancellation-rate 100 --request-cancellation-delay {}",
            latency_ms / 1000.0
        )
    } else {
        String::new()
    };
    let result = harness.run_timeout(
        &format!("--config {}{cancellation}", config_path.display()),
        60,
    );
    let heartbeat_path = result.artifacts.find_file("**/distributed-heartbeat.json");
    assert_eq!(
        heartbeat_path.is_some(),
        worker_groups > 1,
        "{name}: dispatch path (exit {}): {}",
        result.exit_code,
        result.stderr
    );
    let mut rows = result.artifacts.jsonl();
    rows.sort_by_key(|row| {
        row["metadata"]["credit_issued_monotonic_ns"]
            .as_i64()
            .unwrap()
    });
    let expected = case["issued"].as_array().unwrap();
    let cap = input["requests"].as_u64().unwrap() as usize;
    assert_eq!(
        rows.len(),
        expected.len(),
        "{name}: same oracle issued count"
    );
    assert_eq!(expected.len(), cap, "{name}: oracle exhausts the wire cap");
    if let Some(heartbeat_path) = heartbeat_path {
        let heartbeat: Value =
            serde_json::from_slice(&std::fs::read(heartbeat_path).unwrap()).unwrap();
        let counters = &heartbeat["counters"];
        assert_eq!(counters["issued"].as_u64(), Some(cap as u64));
        let completed = counters["completed"].as_u64().unwrap();
        let errored = counters["errored"].as_u64().unwrap();
        assert_eq!(
            completed + errored,
            cap as u64,
            "{name}: all credits settled"
        );
        assert_eq!(errored, if cancelled { cap as u64 } else { 0 });
    }
    let workers: BTreeSet<_> = rows
        .iter()
        .map(|row| row["metadata"]["worker_id"].as_str().unwrap())
        .collect();
    assert!(
        workers.len() > 1,
        "{name}: must reach multiple executing workers: {workers:?}"
    );
    let mut native_sessions = BTreeMap::<String, Vec<usize>>::new();
    let mut oracle_sessions = BTreeMap::<String, Vec<usize>>::new();
    for (row, expected) in rows.iter().zip(expected) {
        assert!(
            row["metadata"]["request_end_monotonic_ns"]
                .as_i64()
                .is_some(),
            "{name}: no stuck credit"
        );
        assert_eq!(
            row["metadata"]["was_cancelled"].as_bool().unwrap_or(false),
            cancelled,
            "{name}: cancellation disposition"
        );
        assert_eq!(row["error"].is_null(), !cancelled, "{name}: terminal error");
        native_sessions
            .entry(
                row["metadata"]["x_correlation_id"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
            )
            .or_default()
            .push(row["metadata"]["turn_index"].as_u64().unwrap() as usize);
        oracle_sessions
            .entry(expected["session"].as_str().unwrap().to_owned())
            .or_default()
            .push(expected["turn"].as_u64().unwrap() as usize);
    }
    let mut native_chains: Vec<_> = native_sessions.into_values().collect();
    let mut oracle_chains: Vec<_> = oracle_sessions.into_values().collect();
    native_chains.sort();
    oracle_chains.sort();
    assert_eq!(
        native_chains, oracle_chains,
        "{name}: same complete/truncated chains, disregarding worker assignment and wake jitter"
    );
    result
}

#[tokio::test]
async fn distributed_tight_wire_cap_drains_and_matches_oracle_truncated_chains() {
    for name in [
        "rate_tight_cap_truncates_owed_chains",
        "rate_cap_exact_session_boundary",
    ] {
        let result = run_case(name, 2).await;
        assert!(result.success(), "{name}: {}", result.stderr);
    }
}

#[tokio::test]
async fn distributed_cancelled_returns_drain_without_overrunning_tight_cap() {
    // The adjacent pin checks the shared merged all-cancelled verdict.
    // This proof keeps strict issued/settled, cancellation and chain accounting.
    run_case("rate_tight_cap_cancelled_returns_drain", 2).await;
}

#[tokio::test]
async fn local_centralized_workers_enforce_wire_cap_and_drain() {
    for _ in 0..3 {
        for name in [
            "rate_tight_cap_truncates_owed_chains",
            "rate_cap_exact_session_boundary",
        ] {
            let result = run_case(name, 1).await;
            assert!(result.success(), "{name}: {}", result.stderr);
        }
    }
    let result = run_case("rate_tight_cap_cancelled_returns_drain", 1).await;
    assert_eq!(result.exit_code, 1, "{}", result.stderr);
    assert!(
        result.stdout.contains("all_requests_cancelled"),
        "{}",
        result.stdout
    );
}

#[tokio::test]
async fn distributed_all_cancelled_must_exit_nonzero() {
    let result = run_case("rate_tight_cap_cancelled_returns_drain", 2).await;
    assert_eq!(result.exit_code, 1, "{}", result.stderr);
    assert!(
        result.stdout.contains("all_requests_cancelled"),
        "{}",
        result.stdout
    );
}
