// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-free orchestrator-spine DAG coverage.
//!
//! Ports the oracle's DAG orchestrator-spine integration tests — the base
//! spine, aiforward, and per-round variants — which
//! exercise the `orchestrator: true` AND-join spine pattern (a coordinator
//! session with no turns of its own that only spawns and joins children per
//! round) against `tests/fixtures/dag/orchestrator_spine*.dag.jsonl`.
//! `test_dag_full_topology.rs` and `test_dag_spawn.rs` cover other DAG shapes
//! but neither exercises the request-free spine or its `rounds` list form.

use crate::common;
use common::*;

use serde_json::Value;

const ORCHESTRATOR_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dag/orchestrator_spine.dag.jsonl"
);
const AIFORWARD_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dag/orchestrator_spine_aiforward.dag.jsonl"
);
const PER_ROUND_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dag/orchestrator_spine_per_round.dag.jsonl"
);

/// Extract the text of a single chat message, flattening string or list content.
fn text_of(msg: &Value) -> Option<String> {
    match msg.get("content") {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                } else if let Value::String(s) = p {
                    out.push_str(s);
                }
            }
            if out.is_empty() { None } else { Some(out) }
        }
        _ => None,
    }
}

/// Current-turn user text in a raw record's accumulated payload, used to
/// recover the authored sentinel (`"a-u0"`, `"t1-b-u1"`, ...). Earlier user
/// messages remain in the conversation history, so the current turn is last.
fn current_user_text(rec: &Value) -> Option<String> {
    rec["payload"]["messages"]
        .as_array()?
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .and_then(text_of)
}

fn assert_branch_stats(
    summary: &Value,
    children: u64,
    suspended: u64,
    resumed: u64,
    admitted: u64,
    completed_to_end: u64,
) {
    let stats = &summary["branch_stats"];
    assert!(!stats.is_null(), "branch_stats must exist: {summary}");
    for (field, expected) in [
        ("children_spawned", children),
        ("children_completed", children),
        ("children_errored", 0),
        ("children_truncated", 0),
        ("children_delayed", 0),
        ("parents_suspended", suspended),
        ("parents_resumed", resumed),
        ("parents_failed_due_to_child_error", 0),
        ("joins_suppressed", 0),
        ("joins_abandoned", 0),
        ("graphs_admitted", admitted),
        ("graphs_completed_to_end", completed_to_end),
    ] {
        assert_eq!(stats[field], expected, "branch_stats.{field}: {stats}");
    }
}

#[tokio::test]
async fn test_dag_orchestrator_spine() {
    assert!(
        std::path::Path::new(ORCHESTRATOR_FIXTURE).exists(),
        "fixture missing: {ORCHESTRATOR_FIXTURE}"
    );

    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model test-model --random-seed 42 --url {} --endpoint-type chat --input-file {ORCHESTRATOR_FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 1 --concurrency 1 \
             --workers-max 2 --export-level raw --ui simple",
            h.mock.url
        ),
        300,
    );
    assert!(r.success(), "run failed: {}", r.stderr);

    // 2 rounds x (branch-a: 2 turns + branch-b: 1 turn) = 6 requests.
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 6, "expected 6 raw records, got {}", raw.len());

    let sentinels = ["a-u0", "a-u1", "b-u0"];
    let mut seen: Vec<String> = raw.iter().filter_map(current_user_text).collect();
    seen.sort();
    let mut want: Vec<String> = sentinels
        .iter()
        .flat_map(|s| std::iter::repeat_n(s.to_string(), 2))
        .collect();
    want.sort();
    assert_eq!(
        seen, want,
        "expected each branch turn to fire twice (once per round)"
    );

    for rec in &raw {
        assert!(
            !rec["metadata"]["parent_correlation_id"].is_null(),
            "every orchestrator-spine child must carry parent linkage: {rec}"
        );
    }

    assert_branch_stats(&r.artifacts.json(), 4, 2, 2, 1, 1);
}

#[tokio::test]
async fn test_dag_spine_aiforward() {
    assert!(
        std::path::Path::new(AIFORWARD_FIXTURE).exists(),
        "fixture missing: {AIFORWARD_FIXTURE}"
    );

    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model test-model --random-seed 42 --url {} --endpoint-type chat --input-file {AIFORWARD_FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 1 --concurrency 1 \
             --workers-max 2 --export-level raw --ui simple",
            h.mock.url
        ),
        300,
    );
    assert!(r.success(), "run failed: {}", r.stderr);

    // 3 rounds x (branch-a: 4 turns + branch-b: 2 turns) = 18 requests.
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 18, "expected 18 raw records, got {}", raw.len());

    for rec in &raw {
        assert!(
            !rec["metadata"]["parent_correlation_id"].is_null(),
            "every orchestrator-spine child must carry parent linkage: {rec}"
        );
    }

    assert_branch_stats(&r.artifacts.json(), 6, 3, 3, 1, 1);
}

#[tokio::test]
async fn test_dag_spine_per_round() {
    assert!(
        std::path::Path::new(PER_ROUND_FIXTURE).exists(),
        "fixture missing: {PER_ROUND_FIXTURE}"
    );

    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model test-model --random-seed 42 --url {} --endpoint-type chat --input-file {PER_ROUND_FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 2 --concurrency 2 \
             --workers-max 2 --export-level raw --ui simple",
            h.mock.url
        ),
        300,
    );
    assert!(r.success(), "run failed: {}", r.stderr);

    // 2 conversations x 2 rounds x (branch-a: 4 turns + branch-b: 2 turns) = 24 requests.
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 24, "expected 24 raw records, got {}", raw.len());

    // Every authored per-round turn sentinel (t{round}-{branch}-u{turn}) must
    // fire exactly twice — once per conversation.
    let mut sentinels = Vec::new();
    for round in 0..2 {
        for turn in 0..4 {
            sentinels.push(format!("t{round}-a-u{turn}"));
        }
        for turn in 0..2 {
            sentinels.push(format!("t{round}-b-u{turn}"));
        }
    }
    let mut seen: Vec<String> = raw.iter().filter_map(current_user_text).collect();
    seen.sort();
    let mut want: Vec<String> = sentinels
        .into_iter()
        .flat_map(|s| std::iter::repeat_n(s, 2))
        .collect();
    want.sort();
    assert_eq!(
        seen, want,
        "expected each per-round branch turn to fire twice (once per conversation)"
    );

    // Each conversation's graph instance must be attributable to a distinct
    // root, and every child linked back to its coordinator.
    let mut roots: Vec<String> = raw
        .iter()
        .filter_map(|rec| rec["metadata"]["root_correlation_id"].as_str())
        .map(str::to_string)
        .collect();
    roots.sort();
    roots.dedup();
    assert_eq!(
        roots.len(),
        2,
        "expected 2 distinct graph-instance roots (one per conversation), got {roots:?}"
    );
    for rec in &raw {
        assert!(
            !rec["metadata"]["parent_correlation_id"].is_null(),
            "every per-round spine child must carry parent linkage: {rec}"
        );
    }

    // message_array_with_responses must not leak turn 0's content into turn 1
    // of the same branch: each branch-a turn 1 payload must not contain the
    // branch's turn 0 sentinel text.
    for rec in &raw {
        if current_user_text(rec).as_deref() == Some("t0-a-u1")
            || current_user_text(rec).as_deref() == Some("t1-a-u1")
        {
            let messages = rec["payload"]["messages"]
                .as_array()
                .expect("messages array");
            let joined: String = messages.iter().filter_map(text_of).collect();
            assert!(
                !joined.contains("-u0"),
                "turn 1 payload must not accumulate turn 0 content: {rec}"
            );
        }
    }

    assert_branch_stats(&r.artifacts.json(), 8, 4, 4, 2, 2);
}
