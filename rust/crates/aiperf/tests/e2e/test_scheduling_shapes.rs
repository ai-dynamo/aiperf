// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-binary request reachability for fixed/user scheduling, oracle 62510dc2b.
//! Exact virtual timelines live in scheduling_python_parity; shared-host HTTP
//! coverage proves counts, identity, order and bounded real-clock replay offsets.

use std::collections::BTreeMap;

use crate::common::{AIPerfHarness, skip_unless_default_workers_shard, tuned_mock_config};
use serde_json::Value;

use super::scheduling_fixtures::{fixture_case, multi_turn_row};

/// Ordinary steady default execution remains sharded, but lifecycle
/// diagnostics and the empty-deadline warning belong to the aggregate owner.
#[tokio::test]
async fn steady_default_workers_emit_one_aggregate_lifecycle_per_phase() {
    if skip_unless_default_workers_shard(
        "steady_default_workers_emit_one_aggregate_lifecycle_per_phase",
    ) {
        return;
    }
    let h = AIPerfHarness::new_with(tuned_mock_config(5.0, 0.0)).await;
    let fixture = tempfile::tempdir().unwrap();
    let path = fixture.path().join("steady.json");
    let config = serde_json::json!({
        "schemaVersion": "2.0",
        "randomSeed": 7,
        "runtime": {"ui": "none"},
        "benchmark": {
            "model": "gpt-4", "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
            "endpoint": {"type": "chat", "url": h.mock.url, "streaming": true},
            "dataset": {"type": "synthetic", "entries": 64, "prompts": {"isl": 8, "osl": 1}},
            "phases": [
                {"name": "steady-low", "kind": "profiling", "type": "concurrency", "concurrency": 4, "requests": 16},
                {"name": "steady-high", "kind": "profiling", "type": "concurrency", "concurrency": 8, "requests": 16}
            ],
            "artifacts": {"raw": true, "records": ["jsonl"]}
        }
    });
    std::fs::write(&path, config.to_string()).unwrap();
    // No workers flag or runtime.workers: this is the public default topology.
    let r = h.run_timeout(&format!("--config {} --tokenizer builtin --no-gpu-telemetry --no-server-metrics --no-auto-plot --log-level info", path.display()), 30);
    assert!(r.success(), "{}", r.stderr);
    let topology = &r.artifacts.native_json()["run"];
    assert!(
        topology["executed_workers"].as_u64().unwrap() > 1,
        "{topology}"
    );
    let output = format!("{}\n{}", r.stdout, r.stderr);
    // Initialization and the profiling banner are run-wide; phase edges are
    // per phase, not per shard. Two profiling phases must not repeat the banner.
    for message in [
        "AIPerf System is PROFILING",
        "Initialized 2 phase(s)",
        "All credits completed",
    ] {
        assert_eq!(output.matches(message).count(), 1, "{message}: {output}");
    }
    let raw = r.artifacts.raw_records();
    for phase in ["steady-low", "steady-high"] {
        let records: Vec<_> = raw
            .iter()
            .filter(|row| row["metadata"]["phase_name"] == phase)
            .collect();
        assert_eq!(records.len(), 16, "{phase}");
        assert!(
            records
                .iter()
                .all(|row| row["status"] == 200 && row["metadata"]["was_cancelled"] == false)
        );
        for edge in [
            "started |",
            "sending complete |",
            "complete | completed=16, cancelled=0, errors=0",
        ] {
            let message = format!("Phase {phase} (profiling) {edge}");
            assert_eq!(output.matches(&message).count(), 1, "{message}: {output}");
        }
    }
    assert!(
        !output.contains("before any request completed"),
        "successful phases must not emit an empty warning: {output}"
    );
    println!(
        "steady lifecycle receipt topology={topology} phases=2 raw_count={} banner=1 initialized=1 phase_edges=1 empty_warnings=0",
        raw.len()
    );
}

/// Two named phases share the profiling metrics role, but must never share
/// fixed readiness state. Each phase has its own effective view and fresh epoch.
#[tokio::test]
async fn fixed_named_profiling_phases_default_and_four_workers_own_separate_origins() {
    let h = AIPerfHarness::new_with(tuned_mock_config(5.0, 0.0)).await;
    let fixture = tempfile::tempdir().unwrap();
    let trace_path = fixture.path().join("shifted-phases.jsonl");
    let offsets_ms = [0_i64, 200, 400, 600, 1200, 1400, 1600, 1800];
    let mut lines = String::new();
    for (index, offset) in offsets_ms.iter().enumerate() {
        lines.push_str(
            &serde_json::json!({
                "session_id": format!("phase-trace-{index}"),
                "timestamp": 5000 + offset,
                "text_input": format!("prompt {index}"),
                "output_length": 1
            })
            .to_string(),
        );
        lines.push('\n');
    }
    std::fs::write(&trace_path, lines).unwrap();
    let short = serde_json::json!({"name": "fixed-short", "kind": "profiling", "type": "fixed_schedule", "auto_offset": true, "end_offset": 5600});
    let long = serde_json::json!({"name": "fixed-long", "kind": "profiling", "type": "fixed_schedule", "auto_offset": true, "end_offset": 6800});
    let unbounded = serde_json::json!({"name": "fixed-unbounded", "kind": "profiling", "type": "fixed_schedule", "auto_offset": true});
    // The oracle filters the shared loaded trace using the first offset-bearing
    // phase. Later phases cannot recover those rows, but must own fresh epochs.
    // A wider first window controls that all eight rows survive in both phases.
    for (phases, expected_phases) in [
        (
            serde_json::json!([short, long]),
            [("fixed-short", 4), ("fixed-long", 4)],
        ),
        (
            serde_json::json!([long, unbounded]),
            [("fixed-long", 8), ("fixed-unbounded", 8)],
        ),
    ] {
        for workers in [Some(4), None] {
            let path = fixture.path().join("fixed-phases.json");
            let mut config = serde_json::json!({
                "schemaVersion": "2.0", "randomSeed": 7,
                "runtime": {"ui": "none"},
                "benchmark": {
                    "model": "gpt-4", "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
                    "endpoint": {"type": "chat", "url": h.mock.url, "streaming": true},
                    "dataset": {"type": "file", "format": "mooncake_trace", "path": trace_path, "entries": 8},
                    "phases": phases,
                    "artifacts": {"raw": true, "records": ["jsonl"]}
                }
            });
            if let Some(workers) = workers {
                config["runtime"]["workers"] = Value::from(workers);
            }
            std::fs::write(&path, config.to_string()).unwrap();
            // Deliberately no duration bound: the process timeout must expose a
            // reused/exhausted rendezvous instead of permitting silent truncation.
            let r = h.run_timeout(&format!("--config {} --tokenizer builtin --no-gpu-telemetry --no-server-metrics --no-auto-plot", path.display()), 20);
            assert!(r.success(), "workers={workers:?}: {}", r.stderr);
            let topology = &r.artifacts.native_json()["run"];
            // An authored count runs as authored. The default is the oracle's
            // CPU-derived worker formula: centralized dispatch has one issuer, so
            // the corpus size does not cap the worker pool.
            let expected_workers = match workers {
                Some(workers) => Value::from(workers),
                None => topology["requested_workers"].clone(),
            };
            assert_eq!(topology["executed_workers"], expected_workers, "{topology}");
            let raw = r.artifacts.raw_records();
            assert_eq!(
                raw.len(),
                expected_phases
                    .iter()
                    .map(|(_, count)| count)
                    .sum::<usize>()
            );
            let records = r.artifacts.jsonl();
            assert_eq!(records.len(), raw.len());
            assert!(records.iter().all(|row| row["error"].is_null()));
            let mut previous_end = None;
            for (phase, count) in expected_phases {
                let expected = &offsets_ms[..count];
                let phase_rows: Vec<_> = raw
                    .iter()
                    .filter(|row| row["metadata"]["phase_name"] == phase)
                    .collect();
                assert_eq!(
                    phase_rows.len(),
                    expected.len(),
                    "workers={workers:?} phase={phase}"
                );
                let mut starts = Vec::with_capacity(phase_rows.len());
                let mut last_end = 0;
                for row in phase_rows {
                    assert_eq!(row["status"], 200);
                    assert_eq!(row["metadata"]["was_cancelled"], false);
                    starts.push(
                        row["metadata"]["request_start_monotonic_ns"]
                            .as_i64()
                            .unwrap(),
                    );
                    last_end = last_end.max(
                        row["metadata"]["request_end_monotonic_ns"]
                            .as_i64()
                            .unwrap(),
                    );
                }
                starts.sort_unstable();
                if let Some(previous_end) = previous_end {
                    assert!(
                        starts[0] >= previous_end,
                        "second phase reused the first epoch: {starts:?}"
                    );
                }
                let actual: Vec<_> = starts
                    .iter()
                    .map(|start| (*start - starts[0]) as f64 / 1e6)
                    .collect();
                for (actual_offset, expected_offset) in actual.iter().zip(expected) {
                    assert!(
                        (actual_offset - *expected_offset as f64).abs() <= 50.0,
                        "workers={workers:?} phase={phase} expected={expected:?} actual={actual:?}"
                    );
                }
                previous_end = Some(last_end);
                println!(
                    "named fixed origins receipt workers={workers:?} topology={topology} phase={phase} count={} first_start_ns={} offsets_ms={actual:?}",
                    starts.len(),
                    starts[0]
                );
            }
        }
    }
}

fn assert_terminal_chains(rows: &[Value], expected: usize, start_field: &str) {
    assert_eq!(rows.len(), expected);
    let mut chains = BTreeMap::<String, Vec<(i64, u64)>>::new();
    for row in rows {
        let metadata = &row["metadata"];
        let issued = metadata[start_field].as_i64().unwrap();
        let ended = metadata["request_end_monotonic_ns"].as_i64().unwrap();
        assert!(ended >= issued);
        assert!(row["error"].is_null(), "unexpected terminal error: {row}");
        chains
            .entry(metadata["x_correlation_id"].as_str().unwrap().to_owned())
            .or_default()
            .push((issued, metadata["turn_index"].as_u64().unwrap()));
    }
    for chain in chains.values_mut() {
        chain.sort_unstable();
        for (index, (_, turn)) in chain.iter().enumerate() {
            assert_eq!(
                *turn, index as u64,
                "no duplicate or missing in-session wire"
            );
        }
    }
}

async fn run_fixed_trace(extra_args: &str) -> Vec<Value> {
    let input = fixture_case("fixed_precedence_and_overlap")["input"].clone();
    let dir = tempfile::tempdir().unwrap();
    let dataset_path = dir.path().join("fixed.jsonl");
    let mut lines = String::new();
    for conversation in input["conversations"].as_array().unwrap() {
        for turn in conversation["turns"].as_array().unwrap() {
            let mut turn = turn.clone();
            turn["session_id"] = conversation["session_id"].clone();
            lines.push_str(&turn.to_string());
            lines.push('\n');
        }
    }
    std::fs::write(&dataset_path, lines).unwrap();
    let harness = AIPerfHarness::new_with(tuned_mock_config(15.0, 0.0)).await;
    let result = harness.run_timeout(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming --fixed-schedule \
         --custom-dataset-type mooncake_trace --input-file {} --tokenizer cl100k_base \
         --num-dataset-entries 6 --workers-max 1 --output-tokens-mean 1 --output-tokens-stddev 0 \
         --export-level raw --ui none {extra_args}",
            harness.mock.url,
            dataset_path.display(),
        ),
        60,
    );
    assert!(result.success(), "{}", result.stderr);
    // Read before the harness drops its owned temporary artifact directory.
    result.artifacts.jsonl()
}

#[tokio::test]
async fn fixed_python_trace_reaches_http_with_stable_correlations_and_all_turns() {
    let rows = run_fixed_trace("").await;
    assert_terminal_chains(&rows, 6, "request_start_monotonic_ns");
    for row in &rows {
        let metadata = &row["metadata"];
        // Every fixed entry is issued as a stamped credit, as in the oracle.
        assert!(metadata["credit_issued_monotonic_ns"].is_i64());
        assert_eq!(
            metadata["x_correlation_id"].as_str().unwrap(),
            format!(
                "fixed-schedule-{}",
                metadata["conversation_id"].as_str().unwrap()
            )
        );
    }
}

/// Oracle parity (pinned 62510dc2b): a fixed-schedule trace whose
/// second conversation is
/// entirely untimed hard-fails BEFORE any request is issued, naming the
/// conversation — the oracle's setup-phase raise — instead of silently
/// replaying only the timed subset. The partially-untimed fixture keeps its
/// first record timed so both engines' plan-time first-record probes pass and
/// the failure is pinned to the dataset-build seam
/// (`dataset/runtime_dataset.rs::filter_first_turn_window`).
#[tokio::test]
async fn fixed_partially_untimed_trace_fails_before_any_request() {
    let input = fixture_case("fixed_precedence_and_overlap")["input"].clone();
    let dir = tempfile::tempdir().unwrap();
    let dataset_path = dir.path().join("partially-untimed.jsonl");
    let mut lines = String::new();
    for conversation in input["conversations"].as_array().unwrap() {
        for turn in conversation["turns"].as_array().unwrap() {
            let mut turn = turn.clone();
            turn["session_id"] = conversation["session_id"].clone();
            if conversation["session_id"] == "c1" {
                // The second conversation is left entirely untimed.
                turn.as_object_mut().unwrap().remove("timestamp");
                turn.as_object_mut().unwrap().remove("delay");
            }
            lines.push_str(&turn.to_string());
            lines.push('\n');
        }
    }
    std::fs::write(&dataset_path, lines).unwrap();
    let harness = AIPerfHarness::new_with(tuned_mock_config(15.0, 0.0)).await;
    let result = harness.run_timeout(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming --fixed-schedule \
         --custom-dataset-type mooncake_trace --input-file {} --tokenizer cl100k_base \
         --num-dataset-entries 6 --workers-max 1 --output-tokens-mean 1 --output-tokens-stddev 0 \
         --export-level raw --ui none",
            harness.mock.url,
            dataset_path.display(),
        ),
        60,
    );
    assert!(
        !result.success(),
        "a partially-untimed fixed trace must fail: {}",
        result.stdout
    );
    let output = format!("{}\n{}", result.stdout, result.stderr);
    assert!(
        output.contains("First turn of c1 missing timestamp_ms"),
        "the failure names the untimed conversation: {output}"
    );
    assert!(
        !output.contains("AIPerf System is PROFILING"),
        "the run fails before the phase starts issuing requests: {output}"
    );
}

/// A fixed phase's `concurrency` caps concurrently open conversations, as the
/// oracle's `FixedSchedulePhase.concurrency` does through `issue_credit`'s
/// session slot: with a cap of one, conversation `c1` (due at 1050ms) waits
/// until `c0`'s whole chain (1000ms, 1120ms, then +40ms) has completed.
#[tokio::test]
async fn fixed_concurrency_caps_open_conversations() {
    let capped = run_fixed_trace("--concurrency 1").await;
    assert_terminal_chains(&capped, 6, "request_start_monotonic_ns");
    let spans = conversation_spans(&capped);
    assert!(
        spans[1].0 >= spans[0].1,
        "a capped replay opened a second conversation before the first closed: {spans:?}"
    );
    // Control: without the cap the same trace overlaps the conversations.
    let spans = conversation_spans(&run_fixed_trace("").await);
    assert!(spans[1].0 < spans[0].1, "uncapped control: {spans:?}");
}

/// Each conversation's `(first start, last end)`, ordered by first start.
fn conversation_spans(rows: &[Value]) -> Vec<(i64, i64)> {
    let mut spans = BTreeMap::<String, (i64, i64)>::new();
    for row in rows {
        let metadata = &row["metadata"];
        let start = metadata["request_start_monotonic_ns"].as_i64().unwrap();
        let end = metadata["request_end_monotonic_ns"].as_i64().unwrap();
        let span = spans
            .entry(metadata["x_correlation_id"].as_str().unwrap().to_owned())
            .or_insert((start, end));
        span.0 = span.0.min(start);
        span.1 = span.1.max(end);
    }
    let mut spans: Vec<_> = spans.into_values().collect();
    spans.sort_unstable();
    assert_eq!(spans.len(), 2, "{spans:?}");
    spans
}

/// A request cap bounds wire turns, including a partial multi-turn replay.
#[tokio::test]
async fn fixed_trace_respects_authored_request_cap() {
    for (cap, expected) in [(2, 2), (8, 6)] {
        let rows = run_fixed_trace(&format!("--request-count {cap}")).await;
        assert_eq!(rows.len(), expected);
        assert!(rows.iter().all(|row| row["error"].is_null()));
    }
}

/// A cap below the thread count leaves an idle shard without holding the
/// active shard's fixed-origin barrier.
#[tokio::test]
async fn fixed_request_cap_below_worker_count_finishes_without_origin_deadlock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("one-request.jsonl");
    let rows: String = (0..4)
        .map(|i| {
            format!(
                "{}\n",
                serde_json::json!({
                    "timestamp":i*60000, "text_input":format!("prompt {i}"), "output_length":1
                })
            )
        })
        .collect();
    std::fs::write(&path, rows).unwrap();
    let h = AIPerfHarness::new_with(tuned_mock_config(5.0, 0.0)).await;
    let result = h.run_timeout(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming --fixed-schedule \
         --custom-dataset-type mooncake_trace --input-file {} --tokenizer builtin \
         --dispatch independent --workers-max 2 --request-count 1 --export-level raw --ui none",
            h.mock.url,
            path.display()
        ),
        30,
    );
    assert!(result.success(), "{}", result.stderr);
    assert_eq!(result.artifacts.native_json()["run"]["executed_workers"], 2);
    assert_eq!(result.artifacts.jsonl().len(), 1);
}

/// Positive budgets leave unused roots on every shard. A continuation can
/// consume the final credit while its shard is sleeping toward a later root.
#[tokio::test]
async fn fixed_positive_request_caps_skip_unused_trace_gaps_and_drain() {
    for workers in [1, 2] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("capped.jsonl");
        let trace = [
            serde_json::json!({"session_id":"a", "timestamp":0, "text_input":"a0", "output_length":1}),
            serde_json::json!({"session_id":"b", "timestamp":0, "text_input":"b0", "output_length":1}),
            serde_json::json!({"session_id":"a", "timestamp":10, "text_input":"a1", "output_length":1}),
            serde_json::json!({"session_id":"b", "timestamp":10, "text_input":"b1", "output_length":1}),
            serde_json::json!({"session_id":"unused-a", "timestamp":60000, "text_input":"unused a", "output_length":1}),
            serde_json::json!({"session_id":"unused-b", "timestamp":60000, "text_input":"unused b", "output_length":1}),
        ];
        std::fs::write(
            &path,
            trace
                .iter()
                .map(|row| format!("{row}\n"))
                .collect::<String>(),
        )
        .unwrap();
        let mut cfg = tuned_mock_config(5.0, 0.0);
        cfg.request_capture_capacity = 16;
        let h = AIPerfHarness::new_with(cfg).await;
        h.mock.state.clear_request_captures();
        let result = h.run_timeout(&format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming --fixed-schedule \
             --custom-dataset-type mooncake_trace --input-file {} --tokenizer builtin \
             --dispatch independent --workers-max {workers} --request-count 4 --export-level raw --ui none",
             h.mock.url, path.display()), 30);
        assert!(result.success(), "workers={workers}: {}", result.stderr);
        assert_eq!(
            result.artifacts.native_json()["run"]["executed_workers"],
            workers
        );
        let rows = result.artifacts.raw_records();
        assert_eq!(rows.len(), 4);
        assert_eq!(result.artifacts.request_count(), 4.0);
        assert!(rows.iter().all(|row| row["error"].is_null()
            && row["status"] == 200
            && row["metadata"]["was_cancelled"] == false));
        let captures = h.mock.state.request_captures();
        let posts: Vec<_> = captures
            .iter()
            .filter(|capture| capture.method == "POST")
            .collect();
        assert_eq!(posts.len(), 4, "{captures:?}");
    }
}

/// A Config v2 authored fixed type accepts offset edits through the real CLI;
/// an authored rate still replaces that type and cannot inherit its offsets.
#[tokio::test]
async fn fixed_config_type_accepts_cli_offsets_and_preserves_rate_replacement() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("configured.jsonl");
    std::fs::write(&path, "{\"timestamp\":0,\"text_input\":\"first\",\"output_length\":1}\n{\"timestamp\":10,\"text_input\":\"second\",\"output_length\":1}\n").unwrap();
    let mut cfg = tuned_mock_config(5.0, 0.0);
    cfg.request_capture_capacity = 32;
    let h = AIPerfHarness::new_with(cfg).await;
    let config = dir.path().join("fixed.json");
    std::fs::write(
        &config,
        serde_json::json!({
            "schemaVersion":"2.0",
            "benchmark": {
                "model":"gpt-4",
                "endpoint":{"url":h.mock.url,"type":"chat","streaming":true},
                "dataset":{"type":"file","path":path,"format":"mooncake_trace"},
                "phases":{"type":"fixed_schedule","auto_offset":false,"requests":2}
            }
        })
        .to_string(),
    )
    .unwrap();
    let base = format!(
        "--config {} --tokenizer builtin --workers-max 1 --export-level raw --ui none --no-gpu-telemetry --no-server-metrics --no-auto-plot",
        config.display()
    );
    for (index, flags) in [
        "--fixed-schedule-start-offset 0",
        "--fixed-schedule-end-offset 20",
        "--fixed-schedule-auto-offset true",
        "--fixed-schedule-auto-offset false",
        "--request-rate 1000",
    ]
    .into_iter()
    .enumerate()
    {
        h.mock.state.clear_request_captures();
        let result = h.run_in(&format!("{base} {flags}"), &format!("accepted-{index}"));
        assert!(result.success(), "{flags}: {}", result.stderr);
        assert_eq!(result.artifacts.request_count(), 2.0);
        assert_eq!(result.artifacts.raw_records().len(), 2);
        assert_eq!(
            h.mock
                .state
                .request_captures()
                .iter()
                .filter(|capture| capture.method == "POST")
                .count(),
            2
        );
    }
    h.mock.state.clear_request_captures();
    let refused = h.run_in(
        &format!("{base} --request-rate 1000 --fixed-schedule-end-offset 20"),
        "refused",
    );
    assert!(!refused.success());
    assert!(
        format!("{}\n{}", refused.stdout, refused.stderr)
            .contains("fixed-schedule offset options require --fixed-schedule")
    );
    assert!(h.mock.state.request_captures().is_empty());
}

#[tokio::test]
async fn fixed_offsets_without_explicit_flag_reject_before_any_http_request() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("automatic.jsonl");
    std::fs::write(&path, "{\"timestamp\":0,\"text_input\":\"first\",\"output_length\":1}\n{\"timestamp\":40,\"text_input\":\"second\",\"output_length\":1}\n").unwrap();
    let mut cfg = tuned_mock_config(5.0, 0.0);
    cfg.request_capture_capacity = 16;
    let h = AIPerfHarness::new_with(cfg).await;
    // Harness startup polls /health before the CLI owns any network work.
    h.mock.state.clear_request_captures();
    let result = h.run_timeout(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --custom-dataset-type mooncake_trace --input-file {} --tokenizer builtin \
         --fixed-schedule-start-offset 20 --fixed-schedule-end-offset 60 --ui none",
            h.mock.url,
            path.display()
        ),
        30,
    );
    assert!(!result.success());
    let output = format!("{}\n{}", result.stdout, result.stderr);
    assert!(
        output.contains("fixed-schedule offset options require --fixed-schedule"),
        "{output}"
    );
    assert!(h.mock.state.request_captures().is_empty());
}

/// Two nested JSONL records contain six wire turns; line count is no cap.
#[tokio::test]
async fn fixed_nested_trace_without_cap_replays_every_turn() {
    let dir = tempfile::tempdir().unwrap();
    let dataset_path = dir.path().join("nested.jsonl");
    let lines: String = (0..2)
        .map(|i| {
            let turns: Vec<_> = (0..3)
                .map(|j| {
                    serde_json::json!({
                        "timestamp": i * 10 + j * 50,
                        "text": format!("prompt {i}:{j}"), "output_length": 1
                    })
                })
                .collect();
            format!(
                "{}\n",
                serde_json::json!({
                    "session_id":format!("nested-{i}"), "turns": turns
                })
            )
        })
        .collect();
    std::fs::write(&dataset_path, lines).unwrap();
    let h = AIPerfHarness::new_with(tuned_mock_config(5.0, 0.0)).await;
    let result = h.run_timeout(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming --fixed-schedule \
         --custom-dataset-type multi_turn --input-file {} --tokenizer builtin \
         --workers-max 1 --export-level raw --ui none",
            h.mock.url,
            dataset_path.display()
        ),
        30,
    );
    assert!(result.success(), "{}", result.stderr);
    let rows = result.artifacts.jsonl();
    assert_eq!(rows.len(), 6);
    assert!(rows.iter().all(|row| row["error"].is_null()));
}

#[tokio::test]
async fn fixed_ids_reuse_safely_across_phases_on_centralized_workers() {
    let input = fixture_case("fixed_precedence_and_overlap")["input"].clone();
    let dir = tempfile::tempdir().unwrap();
    let dataset_path = dir.path().join("phases.jsonl");
    let mut lines = String::new();
    for index in 0..4 {
        for (turn_index, turn) in input["conversations"][index % 2]["turns"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let mut turn = turn.clone();
            turn["session_id"] = Value::String(format!("c{index}"));
            // Deterministic schedule composition: first turns cluster at
            // index*10 ms and every continuation lands at 5000 ms, so both
            // phases replay the same four sessions in the same order —
            // identical session sets keep centralized worker placement stable.
            turn["timestamp"] = if turn_index == 0 {
                Value::from(index * 10)
            } else {
                Value::from(5000)
            };
            if let Some(object) = turn.as_object_mut() {
                object.remove("delay");
            }
            lines.push_str(&turn.to_string());
            lines.push('\n');
        }
    }
    std::fs::write(&dataset_path, lines).unwrap();
    let harness = AIPerfHarness::new_with(tuned_mock_config(15.0, 0.0)).await;
    let config_path = dir.path().join("phases.json");
    let config = serde_json::json!({
        "schemaVersion": "2.0",
        "randomSeed": 7,
        "runtime": {"workers": 4, "worker_groups": 1, "dispatch": "centralized", "ui": "none"},
        "benchmark": {
            "model": "gpt-4", "tokenizer": {"name": "cl100k_base"},
            "endpoint": {"type": "chat", "url": harness.mock.url, "streaming": true},
            "dataset": {"type": "file", "format": "mooncake_trace", "path": dataset_path, "entries": 12},
            "phases": [
                // A capped replay may leave chains unfinished; the next phase
                // must replay the same fixed identities to completion.
                {"name": "first", "kind": "profiling", "type": "fixed_schedule", "auto_offset": true, "requests": 4},
                {"name": "complete", "kind": "profiling", "type": "fixed_schedule", "auto_offset": true}
            ],
            "artifacts": {"raw": true, "records": ["jsonl"]}
        }
    });
    std::fs::write(&config_path, config.to_string()).unwrap();
    let result = harness.run_timeout(&format!("--config {}", config_path.display()), 60);
    assert!(result.success(), "{}", result.stderr);
    let rows = result.artifacts.jsonl();
    let first: Vec<_> = rows
        .iter()
        .filter(|r| r["metadata"]["phase_name"] == "first")
        .cloned()
        .collect();
    let complete: Vec<_> = rows
        .iter()
        .filter(|r| r["metadata"]["phase_name"] == "complete")
        .cloned()
        .collect();
    assert_eq!(first.len(), 4);
    assert!(first.iter().all(|row| row["error"].is_null()));
    assert_terminal_chains(&complete, 12, "request_start_monotonic_ns");
    let worker_ids: std::collections::BTreeSet<_> = complete
        .iter()
        .map(|row| row["metadata"]["worker_id"].as_str().unwrap())
        .collect();
    assert!(
        worker_ids.len() > 1,
        "must exercise worker-local materializers"
    );
    // Fixed identities repeat across phases, but worker cohorts may change.
    // The second cohort must complete chains for the same correlations;
    // opaque worker-id equality is not an execution-placement contract.
    let correlations = |rows: &[Value]| {
        rows.iter()
            .map(|row| {
                row["metadata"]["x_correlation_id"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            })
            .collect::<std::collections::BTreeSet<_>>()
    };
    let first_correlations = correlations(&first);
    assert_eq!(first_correlations.len(), 4);
    assert_eq!(first_correlations, correlations(&complete));
}

/// Duration truncation leaves four incomplete session chains; the next phase
/// replays their fixed identities to completion on the same worker labels.
/// This does NOT prove worker-local materializer-cache reuse: HTTP multi-turn
/// bodies are now issuer-materialized (`DatasetFixedScheduleSource::build_schedule`,
/// `PreparedNativeConversationSourceFactory::build`, `CreditBodyPlan::select`,
/// and `RequestRateWorkload::build_new_session_turn`). The gRPC worker-state
/// counterpart is
/// `turn_execution::grpc_operation_carrier_tests::centralized_grpc_worker_replays_a_truncated_fixed_id_in_the_next_phase`
/// in `aiperf-engine` (worker-materializer turn-0 self-heal; no session close).
#[tokio::test]
async fn fixed_ids_reuse_safely_after_a_truncated_phase_on_centralized_workers() {
    let input = fixture_case("fixed_precedence_and_overlap")["input"].clone();
    let dir = tempfile::tempdir().unwrap();
    let dataset_path = dir.path().join("truncated-phases.jsonl");
    let mut lines = String::new();
    for index in 0..4 {
        for (turn_index, turn) in input["conversations"][index % 2]["turns"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let mut turn = turn.clone();
            turn["session_id"] = Value::String(format!("c{index}"));
            // All first turns finish well before the one-second deadline;
            // continuations at five seconds cannot enter the truncated phase.
            // Four admissions rotate through the four centralized workers once.
            turn["timestamp"] = Value::from(if turn_index == 0 { index * 10 } else { 5000 });
            turn.as_object_mut().unwrap().remove("delay");
            lines.push_str(&turn.to_string());
            lines.push('\n');
        }
    }
    std::fs::write(&dataset_path, lines).unwrap();
    let harness = AIPerfHarness::new_with(tuned_mock_config(15.0, 0.0)).await;
    let config_path = dir.path().join("truncated-phases.json");
    let config = serde_json::json!({
        "schemaVersion": "2.0",
        "randomSeed": 7,
        "runtime": {"workers": 4, "worker_groups": 1, "dispatch": "centralized", "ui": "none"},
        "benchmark": {
            "model": "gpt-4", "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
            "endpoint": {"type": "chat", "url": harness.mock.url, "streaming": true},
            "dataset": {"type": "file", "format": "mooncake_trace", "path": dataset_path, "entries": 12},
            "phases": [
                // The first phase stops at its duration bound; the second replays the full trace.
                {"name": "truncated", "kind": "profiling", "type": "fixed_schedule", "auto_offset": true, "duration": 1},
                {"name": "complete", "kind": "profiling", "type": "fixed_schedule", "auto_offset": true}
            ],
            "artifacts": {"raw": true, "records": ["jsonl"]}
        }
    });
    std::fs::write(&config_path, config.to_string()).unwrap();
    let result = harness.run_timeout(
        &format!(
            "--config {} --no-gpu-telemetry --no-server-metrics --no-auto-plot",
            config_path.display()
        ),
        60,
    );
    assert!(result.success(), "{}", result.stderr);
    let rows = result.artifacts.jsonl();
    let phase_rows = |phase| {
        rows.iter()
            .filter(|row| row["metadata"]["phase_name"] == phase)
            .cloned()
            .collect::<Vec<_>>()
    };
    let truncated = phase_rows("truncated");
    let complete = phase_rows("complete");
    assert_terminal_chains(&truncated, 4, "request_start_monotonic_ns");
    assert_terminal_chains(&complete, 12, "request_start_monotonic_ns");
    let worker_ids: std::collections::BTreeSet<_> = truncated
        .iter()
        .map(|row| row["metadata"]["worker_id"].as_str().unwrap())
        .collect();
    assert_eq!(
        worker_ids.len(),
        4,
        "truncated phase must route incomplete chains across all four execution workers"
    );
    // Same-worker routing is a deliberate internal fixture requirement, not
    // a public placement contract or evidence of worker-local HTTP body state.
    for first in &truncated {
        let replay: Vec<_> = complete
            .iter()
            .filter(|row| {
                row["metadata"]["x_correlation_id"] == first["metadata"]["x_correlation_id"]
            })
            .collect();
        assert_eq!(replay.len(), 3, "every truncated session replays all turns");
        assert!(
            replay
                .iter()
                .all(|row| row["metadata"]["worker_id"] == first["metadata"]["worker_id"]),
            "the same worker must reuse the incomplete correlation: {first}; replay={replay:?}"
        );
    }
    // The prompt-seeded mock can emit identical assistant bytes in both phases,
    // so literal absence of the truncated response text would reject valid
    // replay. Pin fresh root bodies and the exact assistant-slot counts on
    // both continuations. Same-role replacement of a fresh reply with a stale
    // reply is NOT distinguished: identical mock bytes cannot prove provenance.
    let raw = result.artifacts.raw_records();
    let mut checked_turns = [0_usize; 3];
    for row in raw
        .iter()
        .filter(|row| row["metadata"]["phase_name"] == "complete")
    {
        let turn = row["metadata"]["turn_index"].as_u64().unwrap() as usize;
        assert!(
            turn < checked_turns.len(),
            "unexpected complete-phase turn: {row}"
        );
        checked_turns[turn] += 1;
        let messages = row["payload"]["messages"].as_array().unwrap();
        let roles: Vec<_> = messages
            .iter()
            .map(|message| message["role"].as_str().unwrap())
            .collect();
        let expected = match turn {
            0 => vec!["user"],
            1 => vec!["user", "assistant", "user"],
            2 => vec!["user", "assistant", "user", "assistant", "user"],
            _ => unreachable!("turn index bounded above"),
        };
        assert_eq!(
            roles, expected,
            "complete turn {turn} must not retain extra truncated-phase assistant slots: {row}"
        );
    }
    assert_eq!(
        checked_turns,
        [4, 4, 4],
        "must inspect every complete-phase wire body"
    );
}

#[tokio::test]
async fn user_python_churn_shape_reaches_http_and_drains_its_wire_cap() {
    let input = fixture_case("user_steady_state_churn")["input"].clone();
    let dir = tempfile::tempdir().unwrap();
    let dataset_path = dir.path().join("users.jsonl");
    std::fs::write(
        &dataset_path,
        format!("{}\n", multi_turn_row(&input["conversations"][0])),
    )
    .unwrap();
    let harness = AIPerfHarness::new_with(tuned_mock_config(10.0, 0.0)).await;
    let result = harness.run_timeout(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --custom-dataset-type multi_turn --input-file {} --tokenizer cl100k_base \
         --num-users 2 --user-centric-rate 20 --request-count 8 --workers-max 1 \
         --output-tokens-mean 1 --output-tokens-stddev 0 --export-level raw --ui none",
            harness.mock.url,
            dataset_path.display(),
        ),
        60,
    );
    assert!(result.success(), "{}", result.stderr);
    assert_terminal_chains(&result.artifacts.jsonl(), 8, "credit_issued_monotonic_ns");
}

/// Two user-centric phases in one run must not share a session id space.
/// `metadata.x_correlation_id` is documented as the unique user-session
/// identifier, but every
/// phase builds its own `UserCentricWorkload` whose plan restarts the dense
/// local user-id sequence, so the second phase re-issues the first phase's
/// ids for different sessions and consumers grouping by the id alone
/// (`_group_into_sessions`, `build_payload`) merge them. Pin the
/// contract on the written records: the distinct correlation ids must equal
/// the number of sessions (one turn-0 row each) across BOTH phases, with
/// `--workers-max 1` so only the phase axis is exercised (the shard axis is
/// the sibling defect).
#[tokio::test]
async fn user_centric_session_ids_stay_run_global_across_phases() {
    let input = fixture_case("user_steady_state_churn")["input"].clone();
    let dir = tempfile::tempdir().unwrap();
    let dataset_path = dir.path().join("users.jsonl");
    std::fs::write(
        &dataset_path,
        format!("{}\n", multi_turn_row(&input["conversations"][0])),
    )
    .unwrap();
    let harness = AIPerfHarness::new_with(tuned_mock_config(10.0, 0.0)).await;
    let config_path = dir.path().join("two_phase_user_centric.json");
    std::fs::write(
        &config_path,
        serde_json::json!({
            "schemaVersion": "2.0",
            "randomSeed": 7,
            "benchmark": {
                "models": ["gpt-4"],
                "endpoint": {"urls": [harness.mock.url], "type": "chat", "streaming": true},
                "dataset": {
                    "type": "file",
                    "format": "multi_turn",
                    "path": dataset_path.display().to_string(),
                },
                "phases": [
                    {"name": "warm", "kind": "profiling", "type": "user_centric", "users": 2, "rate": 20, "requests": 8},
                    {"name": "hot", "kind": "profiling", "type": "user_centric", "users": 2, "rate": 20, "requests": 8},
                ],
            },
        })
        .to_string(),
    )
    .unwrap();
    let result = harness.run_timeout(
        &format!(
            "--config {} --tokenizer cl100k_base --workers-max 1 --export-level raw --ui none",
            config_path.display(),
        ),
        90,
    );
    assert!(result.success(), "{}", result.stderr);
    let rows = result.artifacts.raw_records();
    // Each session issues exactly one turn 0, so turn-0 rows count sessions
    // even where two phases minted the same correlation id.
    let mut sessions_per_phase: BTreeMap<String, usize> = BTreeMap::new();
    let mut ids_per_phase: BTreeMap<String, std::collections::BTreeSet<String>> = BTreeMap::new();
    for row in &rows {
        let metadata = &row["metadata"];
        let phase = metadata["phase_name"].as_str().unwrap().to_owned();
        ids_per_phase
            .entry(phase.clone())
            .or_default()
            .insert(metadata["x_correlation_id"].as_str().unwrap().to_owned());
        if metadata["turn_index"] == 0 {
            *sessions_per_phase.entry(phase).or_default() += 1;
        }
    }
    assert_eq!(
        sessions_per_phase.len(),
        2,
        "both authored phases must run: {rows:?}"
    );
    for (phase, sessions) in &sessions_per_phase {
        assert!(
            *sessions > 2,
            "phase {phase} must churn past its two initial users: {rows:?}"
        );
    }
    let total_sessions: usize = sessions_per_phase.values().sum();
    let distinct_ids: std::collections::BTreeSet<_> = rows
        .iter()
        .map(|row| row["metadata"]["x_correlation_id"].as_str().unwrap())
        .collect();
    assert_eq!(
        distinct_ids.len(),
        total_sessions,
        "distinct x_correlation_id values must equal distinct sessions across \
         phases; per-phase sessions {sessions_per_phase:?}, per-phase ids \
         {ids_per_phase:?}: a per-phase id space restart merges different \
         phases' sessions"
    );
}

/// Sharded user-centric runs must keep session correlation ids run-global.
/// `metadata.x_correlation_id` is documented as the unique user-session
/// identifier, but under
/// per-thread dispatch (`--dispatch independent`) every worker thread's
/// `UserCentricWorkload` minted from the same per-shard-local id sequence, so
/// `--workers-max N > 1` exported N colliding id spaces and per-session
/// grouping merged different workers' sessions. Pin the contract on the
/// written records: the distinct correlation ids must equal the number of
/// sessions (one turn-0 row each) with all four workers engaged.
#[tokio::test]
async fn user_centric_sharded_session_ids_stay_run_global() {
    let input = fixture_case("user_steady_state_churn")["input"].clone();
    let dir = tempfile::tempdir().unwrap();
    let dataset_path = dir.path().join("users.jsonl");
    // Eight distinct three-turn conversations: the corpus-size admission clamp
    // would otherwise collapse the worker grid to one thread, and per-shard
    // residue classes must be nonempty for every worker to shard.
    let mut lines = String::new();
    for i in 0..8 {
        let mut conversation = multi_turn_row(&input["conversations"][0]);
        conversation["session_id"] = serde_json::Value::String(format!("c{i}"));
        lines.push_str(&format!("{conversation}\n"));
    }
    std::fs::write(&dataset_path, lines).unwrap();
    let harness = AIPerfHarness::new_with(tuned_mock_config(10.0, 0.0)).await;
    let result = harness.run_timeout(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --custom-dataset-type multi_turn --input-file {} --tokenizer cl100k_base \
         --num-users 4 --user-centric-rate 20 --request-count 24 \
         --workers-max 4 --dispatch independent \
         --output-tokens-mean 1 --output-tokens-stddev 0 --export-level raw --ui none",
            harness.mock.url,
            dataset_path.display(),
        ),
        60,
    );
    assert!(result.success(), "{}", result.stderr);
    let rows = result.artifacts.raw_records();
    let worker_ids: std::collections::BTreeSet<_> = rows
        .iter()
        .map(|row| row["metadata"]["worker_id"].as_str().unwrap())
        .collect();
    assert_eq!(
        worker_ids.len(),
        4,
        "the phase must actually shard across four workers: {rows:?}"
    );
    // Each session issues exactly one turn 0, so turn-0 rows count sessions
    // even where two shards minted the same correlation id.
    let sessions = rows
        .iter()
        .filter(|row| row["metadata"]["turn_index"] == 0)
        .count();
    assert!(
        sessions > 4,
        "the request budget must churn past the four initial users: {rows:?}"
    );
    let distinct_ids: std::collections::BTreeSet<_> = rows
        .iter()
        .map(|row| row["metadata"]["x_correlation_id"].as_str().unwrap())
        .collect();
    assert_eq!(
        distinct_ids.len(),
        sessions,
        "distinct x_correlation_id values must equal distinct sessions; \
         per-shard id spaces merge different workers' sessions: {rows:?}"
    );
}

/// Filtering leaves sparse resident positions. The native planner and source
/// must agree on the resulting independent worker ownership and wire budgets.
#[tokio::test]
async fn fixed_window_budgets_match_actual_independent_worker_partitions() {
    use std::collections::BTreeSet;

    let fixture = tempfile::tempdir().unwrap();
    let path = fixture.path().join("sparse-window.jsonl");
    let turn_counts = [1, 3, 2, 5, 1, 4, 2];
    let lines: String = [0, 20, 90, 40, 50, 120, 30]
        .into_iter()
        .zip(turn_counts)
        .enumerate()
        .map(|(root, (timestamp, count))| {
            let turns: Vec<_> = (0..count)
                .map(|turn| {
                    serde_json::json!({
                        "timestamp": timestamp + turn,
                        "text": format!("root-{root}-turn-{turn}"), "output_length": 1,
                    })
                })
                .collect();
            format!(
                "{}\n",
                serde_json::json!({"session_id": format!("root-{root}"), "turns": turns})
            )
        })
        .collect();
    std::fs::write(&path, lines).unwrap();
    let expected: BTreeSet<_> = [1, 3, 4, 6]
        .into_iter()
        .flat_map(|root| {
            (0..turn_counts[root]).map(move |turn| (format!("root-{root}"), turn as u64))
        })
        .collect();
    assert_eq!(expected.len(), 11);
    for workers in [2, 3] {
        for cap in [None, Some(7)] {
            let mut config = tuned_mock_config(5.0, 0.0);
            config.request_capture_capacity = 32;
            let h = AIPerfHarness::new_with(config).await;
            h.mock.state.clear_request_captures();
            let limit = cap
                .map(|cap| format!("--request-count {cap}"))
                .unwrap_or_default();
            let result = h.run(
                &format!(
                    "--model gpt-4 --url {} --endpoint-type chat --streaming \
                     --input-file {} --custom-dataset-type multi_turn --tokenizer builtin \
                     --fixed-schedule --fixed-schedule-start-offset 10 --fixed-schedule-end-offset 60 \
                     --dispatch independent --workers-max {workers} --worker-groups 1 \
                     {limit} --export-level raw --ui none",
                    h.mock.url, path.display(),
                ),
            );
            result.retain_proof(
                "fixed_window_budgets_match_actual_independent_worker_partitions",
                &format!("workers-{workers}-cap-{}", cap.unwrap_or(11)),
                serde_json::json!({"workers": workers, "request_cap": cap}),
                &[("inference", h.mock.state.request_captures())],
            );
            assert!(
                result.success(),
                "workers={workers}, cap={cap:?}: {}\n{}",
                result.stdout,
                result.stderr
            );
            assert_eq!(
                result.artifacts.native_json()["run"]["executed_workers"],
                workers
            );
            let count = cap.unwrap_or(11);
            let records = result.artifacts.raw_records();
            assert_eq!(records.len(), count);
            assert_eq!(result.artifacts.request_count(), count as f64);
            assert!(records.iter().all(|record| record["error"].is_null()
                && record["status"] == 200
                && record["metadata"]["was_cancelled"] == false));
            let mut identities = BTreeSet::new();
            let mut observed = BTreeMap::<String, usize>::new();
            for record in &records {
                let metadata = &record["metadata"];
                let root = metadata["conversation_id"].as_str().unwrap();
                let turn = metadata["turn_index"].as_u64().unwrap();
                let worker = metadata["worker_id"].as_str().unwrap();
                assert!(
                    identities.insert((root.to_owned(), turn)),
                    "duplicate replay turn"
                );
                let owner = match (workers, root) {
                    (2, "root-1" | "root-4") | (3, "root-1" | "root-6") => "rust-0",
                    (2, "root-3" | "root-6") | (3, "root-3") => "rust-1",
                    (3, "root-4") => "rust-2",
                    _ => panic!("unexpected root {root} for {workers} workers"),
                };
                assert_eq!(worker, owner);
                *observed.entry(worker.to_owned()).or_default() += 1;
            }
            assert!(identities.is_subset(&expected));
            if cap.is_none() {
                assert_eq!(identities, expected);
            }
            let expected_budgets = match (workers, cap) {
                (2, None) => vec![4, 7],
                (2, Some(_)) => vec![4, 3],
                (3, None) => vec![5, 5, 1],
                (3, Some(_)) => vec![3, 3, 1],
                _ => unreachable!(),
            };
            assert_eq!(observed.into_values().collect::<Vec<_>>(), expected_budgets);
            let captures = h.mock.state.request_captures();
            let posts: Vec<_> = captures
                .iter()
                .filter(|capture| capture.method == "POST")
                .collect();
            assert_eq!(posts.len(), count);
            let mut wire = BTreeSet::new();
            for capture in posts {
                let body: Value = serde_json::from_slice(&capture.body).unwrap();
                let current = body["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .rev()
                    .find(|message| message["role"] == "user")
                    .unwrap()["content"]
                    .to_string();
                let identity = expected
                    .iter()
                    .filter(|(root, turn)| current.contains(&format!("{root}-turn-{turn}")))
                    .max_by_key(|(_, turn)| *turn)
                    .unwrap()
                    .clone();
                assert!(wire.insert(identity), "duplicate request on HTTP wire");
            }
            assert_eq!(wire, identities);
        }
    }
}
