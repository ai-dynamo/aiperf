// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Agent DAG identity and WEKA retry history on raw records.
//!
//! Under `--scenario inferencex-agentx-mvp --replay-engine trajectory` the
//! agentic loader reconstructs a WEKA `subagent` entry as its own
//! conversation linked to the trace root, and the replay workload stamps each
//! sampled session from the tree lineage: the root keeps the
//! `(0, None, None)` defaults while the child carries `agent_depth` 1 with
//! parent/root correlation ids resolved to the root's RUNTIME session id —
//! the oracle's branch-orchestrator parent rule, observable here on real
//! `records.jsonl` rows end to end.

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;
use serde_json::{Value, json};

/// One 64-token block, so `in` is an exact multiple of `hash_ids.len()`.
const BLOCK: u64 = 64;

/// A plain single-request WEKA turn over `hashes`, sized to one block per hash.
fn normal(t: f64, hashes: &[u64]) -> Value {
    json!({
        "t": t,
        "type": "n",
        "model": "test-model",
        "in": BLOCK * hashes.len() as u64,
        "out": 8,
        "hash_ids": hashes,
        "input_types": ["text"],
        "output_types": ["text"],
        "stop": "end_turn",
        "api_time": 0.05,
        "think_time": 0.0,
    })
}

/// A subagent marker wrapping one inner request: the entry the trajectory
/// reconstruction splits into a linked child conversation.
fn subagent_marker(t: f64, agent_id: &str, hashes: &[u64]) -> Value {
    json!({
        "t": t,
        "type": "subagent",
        "agent_id": agent_id,
        "subagent_type": "Explore",
        "duration_ms": 100,
        "total_tokens": 100,
        "tool_use_count": 1,
        "status": "completed",
        "models": ["test-model"],
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": [normal(0.0, hashes)],
    })
}

#[tokio::test]
async fn composed_weka_retries_replace_dispatched_history_through_native_profile() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        ..MockServerConfig::default()
    })
    .await;
    // Repeating the same block-aligned window with zero recorded output takes
    // the synthesizer's unchanged_retry branch, re-emitting it with a reset.
    // The server still produces a live reply (the sendable cap is at least one).
    let requests: Vec<Value> = [0.0, 0.1, 0.2]
        .into_iter()
        .map(|timestamp| {
            let mut request = normal(timestamp, &[1, 2]);
            request["out"] = json!(0);
            request
        })
        .collect();
    let trace = json!({
        "id":"retry-trace", "models":["test-model"], "block_size":BLOCK,
        "hash_id_scope":"local", "tool_tokens":0, "system_tokens":0,
        "requests":requests,
    });
    let path = write_text(h.artifact_path(), "weka-retry.jsonl", &format!("{trace}\n"));
    let result = h.run_env(
        &format!(
            "--model test-model --url {} --endpoint-type chat --tokenizer cl100k_base \
         --input-file {} --custom-dataset-type weka_trace \
         --scenario inferencex-agentx-mvp --replay-engine trajectory --unsafe-override \
         --trajectory-start-min-ratio 0.0 --trajectory-start-max-ratio 0.0 \
         --dispatch centralized --random-seed 7 --request-count 3 --concurrency 1 --workers-max 1 \
         --export-level raw --no-gpu-telemetry --no-server-metrics --no-auto-plot --ui none",
            h.mock.url,
            path.display()
        ),
        &[],
    );
    // The fast mock may fail the scenario's metric-coverage gate after exports;
    // require all three successful HTTP records, not merely a present artifact.
    let raw = result.artifacts.raw_records();
    assert_eq!(raw.len(), 3, "{}: {raw:#?}", result.stderr);
    let first = &raw[0]["payload"]["messages"];
    assert_eq!(first.as_array().unwrap().len(), 1, "{raw:#?}");
    assert_eq!(
        first.to_string().matches("[rid:").count(),
        1,
        "default first-turn marker must survive every reset"
    );
    for (index, row) in raw.iter().enumerate() {
        assert_eq!(row["metadata"]["conversation_id"], "retry-trace");
        assert_eq!(row["metadata"]["turn_index"], index, "{row}");
        assert_eq!(
            row["metadata"]["x_correlation_id"], raw[0]["metadata"]["x_correlation_id"],
            "one continuing session, not three fresh first turns"
        );
        assert_eq!(row["status"], 200, "{row}");
        assert_eq!(row["metadata"]["was_cancelled"], false, "{row}");
        assert!(!row["responses"].as_array().unwrap().is_empty(), "{row}");
        assert!(row["error"].is_null(), "{row}");
        assert_eq!(
            &row["payload"]["messages"], first,
            "a reset must drop prior authored messages AND live replies: {row}"
        );
    }
}

#[tokio::test]
async fn trajectory_weka_reset_responses_is_a_preparation_failure_not_a_dropped_lane() {
    let h = AIPerfHarness::new().await;
    let requests: Vec<Value> = [0.0, 0.1]
        .into_iter()
        .map(|timestamp| {
            let mut request = normal(timestamp, &[1, 2]);
            request["out"] = json!(0);
            request
        })
        .collect();
    let trace = json!({"id":"reset-responses", "models":["test-model"], "block_size":BLOCK, "hash_id_scope":"local", "tool_tokens":0, "system_tokens":0, "requests":requests});
    let path = write_text(
        h.artifact_path(),
        "responses-reset.jsonl",
        &format!("{trace}\n"),
    );
    let result = h.run_env(
        &format!(
            "--model test-model --url {} --endpoint-type responses --tokenizer cl100k_base \
         --input-file {} --custom-dataset-type weka_trace --scenario inferencex-agentx-mvp \
         --replay-engine trajectory --unsafe-override --trajectory-start-min-ratio 0.0 \
         --trajectory-start-max-ratio 0.0 --dispatch centralized --random-seed 7 \
         --request-count 2 --concurrency 1 --workers-max 1 --export-level raw \
         --no-gpu-telemetry --no-server-metrics --no-auto-plot --ui none",
            h.mock.url,
            path.display()
        ),
        &[],
    );
    let diagnostics = format!("{}\n{}", result.stdout, result.stderr);
    assert!(!result.success(), "{diagnostics}");
    assert!(diagnostics.contains("preparation_failed"), "{diagnostics}");
    assert!(
        diagnostics
            .contains("recorded source programs require independently compiled Chat messages"),
        "{diagnostics}"
    );
    assert!(
        !diagnostics.contains("insufficient_profile_metric_coverage"),
        "must fail before a phase runs: {diagnostics}"
    );
}

#[tokio::test]
async fn agentic_replay_stamps_agent_dag_identity_on_raw_records() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        ..MockServerConfig::default()
    })
    .await;
    // One root turn plus one subagent child: the root conversation is the
    // trace id, the child is `<trace>::sa:<agent_id>` linked back to it.
    let trace = json!({
        "id": "dag-trace",
        "models": ["test-model"],
        "block_size": BLOCK,
        "hash_id_scope": "local",
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": [
            normal(0.0, &[1]),
            subagent_marker(0.5, "agent_001", &[2]),
        ],
    });
    let trace_path = write_text(h.artifact_path(), "weka.jsonl", &format!("{trace}\n"));

    let r = h.run_env(
        &format!(
            "--model test-model --url {} --endpoint-type chat \
             --tokenizer cl100k_base \
             --input-file {} --custom-dataset-type weka_trace \
             --scenario inferencex-agentx-mvp --replay-engine trajectory --unsafe-override \
             --trajectory-start-min-ratio 0.0 --trajectory-start-max-ratio 0.0 \
             --dispatch centralized \
             --random-seed 7 --request-count 2 --concurrency 1 --workers-max 1 \
             --export-level raw --ui simple",
            h.mock.url,
            trace_path.display(),
        ),
        &[],
    );
    // The trajectory-start window is pinned at 0 so the shared t* lands on the
    // root's first turn: the scenario default samples t* uniformly over the
    // tree's whole timeline, which would slice the single-turn root away as
    // pre-t* history and orphan the child's lineage.
    //
    // The exit code is deliberately not asserted: this scenario hard-codes a
    // 95% profile-metric-coverage gate and the fast mock's responses accrue no
    // TTFT/ITL coverage, so a healthy two-request run still exits nonzero
    // after exporting. The records are written before that gate fires (the
    // same decoupling `test_context_overflow.rs` relies on).
    let raw = r.artifacts.raw_records();
    assert_eq!(
        raw.len(),
        2,
        "one root turn plus one child turn within --request-count 2: {raw:#?}"
    );

    let row_for = |conversation: &str| -> &Value {
        raw.iter()
            .find(|rec| rec["metadata"]["conversation_id"] == conversation)
            .unwrap_or_else(|| panic!("no raw record for conversation {conversation}: {raw:#?}"))
    };

    // The root session keeps the DAG defaults at the stamping seam (parent
    // `None`, root `None` = self); the export row serializes the oracle's
    // `effective_root_correlation_id` (`root or x_correlation_id`,
    // records.rs), so the root row names ITSELF as its lineage root and
    // omits the parent id.
    let root = row_for("dag-trace");
    let root_uuid = root["metadata"]["x_correlation_id"].as_str().unwrap();
    uuid::Uuid::parse_str(root_uuid).expect("root runtime session UUID");
    assert_ne!(root_uuid, "dag-trace");
    assert_eq!(root["metadata"]["agent_depth"], json!(0));
    assert!(
        root["metadata"].get("parent_correlation_id").is_none(),
        "a tree root carries no parent correlation id: {root}"
    );
    assert_eq!(
        root["metadata"]["root_correlation_id"],
        json!(root_uuid),
        "a root session is its own lineage root on the exported row: {root}"
    );

    // The child stamps depth 1 with parent AND root resolved to the root
    // session's runtime correlation id (never the unlinked template-space id
    // of a sibling or itself).
    let child = row_for("dag-trace::sa:agent_001");
    let child_uuid = child["metadata"]["x_correlation_id"].as_str().unwrap();
    uuid::Uuid::parse_str(child_uuid).expect("child runtime session UUID");
    assert_ne!(child_uuid, root_uuid);
    assert_ne!(child_uuid, "dag-trace::sa:agent_001");
    assert_eq!(child["metadata"]["agent_depth"], json!(1));
    assert_eq!(
        child["metadata"]["parent_correlation_id"],
        json!(root_uuid),
        "the stamped parent is the root session's runtime correlation id: {child}"
    );
    assert_eq!(
        child["metadata"]["root_correlation_id"],
        json!(root_uuid),
        "the stamped root is the root session's runtime correlation id: {child}"
    );
}

#[tokio::test]
async fn initial_tree_lane_tstar_places_distinct_warmup_and_profiling_turns_on_raw_wire() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        ..MockServerConfig::default()
    })
    .await;
    let trace = |id: &str| {
        let requests: Vec<Value> = [0.0, 0.02, 0.03, 0.04, 0.1]
            .into_iter()
            .enumerate()
            .map(|(i, ts)| {
                let hashes: Vec<u64> = (1..=i as u64 + 1).collect();
                let mut request = normal(ts, &hashes);
                request["out"] = json!(8 * (i + 1));
                request["api_time"] = json!(0.0);
                request
            })
            .collect();
        json!({
            "id": id, "models": ["test-model"], "block_size": BLOCK,
            "hash_id_scope": "local", "tool_tokens": 0, "system_tokens": 0,
            "requests": requests,
        })
    };
    // Dataset order assigns a to lane zero and b to lane one. The independent
    // t* goldens below distinguish b's lane-one seed from its lane-zero seed.
    let path = write_text(
        h.artifact_path(),
        "lane-tstar.jsonl",
        &format!("{}\n{}\n", trace("a"), trace("b")),
    );
    let result = h.run_env(
        &format!(
            "--model test-model --url {} --endpoint-type chat --tokenizer cl100k_base \
             --input-file {} --custom-dataset-type weka_trace \
             --scenario inferencex-agentx-mvp --replay-engine trajectory --unsafe-override \
             --trajectory-start-min-ratio 0.2 --trajectory-start-max-ratio 0.8 \
             --dispatch centralized --random-seed 7 --benchmark-duration 1 \
             --benchmark-grace-period 1 --concurrency 2 --workers-max 1 \
             --export-level raw --ui simple",
            h.mock.url,
            path.display()
        ),
        &[],
    );
    // The one-second profiling phase is below the scenario's 900-second
    // coverage-gate minimum, so this run must complete successfully.
    assert!(
        result.success(),
        "exit_code={}\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    println!("initial_lane_profile_exit_code={}", result.exit_code);
    let raw = result.artifacts.raw_records();
    let warmup_rows = |source: &str| {
        raw.iter()
            .filter(|row| {
                row["metadata"]["source_trace_id"] == source
                    && row["metadata"]["phase_kind"] == "warmup"
            })
            .collect::<Vec<_>>()
    };
    let a_warm = warmup_rows("a");
    let b_warm = warmup_rows("b");
    assert_eq!(a_warm.len(), 1);
    assert_eq!(b_warm.len(), 1);
    assert_ne!(
        a_warm[0]["metadata"]["x_correlation_id"],
        b_warm[0]["metadata"]["x_correlation_id"]
    );
    // Oracle NumPy draws over [20,80] ms: a/0=48.93262402890808,
    // b/1=25.947788776433015. b/0=33.76201518905992 would drop the 24-token turn.
    for (id, warmup, expected_turns, expected_caps) in [
        ("a", a_warm[0], vec![4_u64], vec![40_u64]),
        ("b", b_warm[0], vec![2_u64, 3, 4], vec![24_u64, 32, 40]),
    ] {
        let root = warmup["metadata"]["x_correlation_id"].as_str().unwrap();
        uuid::Uuid::parse_str(root).expect("realized warmup root UUID");
        assert_eq!(warmup["metadata"]["benchmark_phase"], "warmup");
        assert_eq!(warmup["metadata"]["root_correlation_id"], root);
        assert_eq!(warmup["metadata"]["agent_depth"], 0);
        assert!(warmup["metadata"].get("parent_correlation_id").is_none());
        assert_eq!(warmup["metadata"]["turn_index"], expected_turns[0] - 1);
        assert_eq!(
            warmup["metadata"]["source_outer_idx"],
            expected_turns[0] - 1
        );
        assert_eq!(warmup["payload"]["max_completion_tokens"], 1);
        assert!(warmup["error"].is_null(), "{warmup:#?}");
        let marker = warmup["cache_bust_marker"].as_str().unwrap();
        assert!(
            warmup["payload"]["messages"][0]["content"]
                .as_str()
                .unwrap()
                .starts_with(marker)
        );
        let mut rows: Vec<_> = raw
            .iter()
            .filter(|row| {
                row["metadata"]["x_correlation_id"] == root
                    && row["metadata"]["phase_kind"] == "profiling"
            })
            .collect();
        rows.sort_by_key(|row| row["metadata"]["turn_index"].as_u64().unwrap());
        let lineage: Vec<_> = raw
            .iter()
            .filter(|row| row["metadata"]["source_trace_id"] == id)
            .take(8)
            .map(|row| row["metadata"].clone())
            .collect();
        let actual: Vec<_> = rows
            .iter()
            .map(|row| row["payload"]["max_completion_tokens"].as_u64().unwrap())
            .collect();
        assert_eq!(
            actual, expected_caps,
            "{id} lost its warmup root: {lineage:#?}"
        );
        let turns: Vec<_> = rows
            .iter()
            .map(|row| row["metadata"]["turn_index"].as_u64().unwrap())
            .collect();
        assert_eq!(turns, expected_turns, "{id}: original profiling cursors");
        for row in rows {
            assert_eq!(row["metadata"]["benchmark_phase"], "profiling");
            assert_eq!(row["metadata"]["source_trace_id"], id);
            assert_eq!(
                row["metadata"]["source_outer_idx"],
                row["metadata"]["turn_index"]
            );
            assert_eq!(row["metadata"]["root_correlation_id"], root);
            assert_eq!(row["metadata"]["agent_depth"], 0);
            assert!(row["metadata"].get("parent_correlation_id").is_none());
            assert_eq!(row["cache_bust_marker"], marker);
            assert!(
                row["payload"]["messages"][0]["content"]
                    .as_str()
                    .unwrap()
                    .starts_with(marker)
            );
            assert_eq!(row["status"], 200);
            assert!(row["error"].is_null(), "{row:#?}");
        }
    }
    let user_turns = |row: &Value| {
        row["payload"]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|message| message["role"] == "user")
            .count()
    };
    assert_eq!(user_turns(a_warm[0]), 4, "{:#?}", a_warm[0]);
    assert_eq!(user_turns(b_warm[0]), 2, "{:#?}", b_warm[0]);
    println!(
        "raw_warmup_user_turns a={} b={}",
        user_turns(a_warm[0]),
        user_turns(b_warm[0])
    );
}
