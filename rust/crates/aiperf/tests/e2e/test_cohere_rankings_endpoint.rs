// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

use std::path::{Path, PathBuf};

#[cfg(unix)]
use super::test_ctrl_c_cancellation::{
    Shutdown, assert_no_profile_results_terminal, run_with_shutdown_gate_when,
};
#[cfg(unix)]
use std::time::Duration;

/// A single-turn rankings dataset: named `query`/`passages` text groups, the
/// shape the Cohere flavor's payload consumes
/// (`{"model", "query", "documents"}`).
fn create_cohere_dataset(dir: &Path, num_entries: usize) -> PathBuf {
    let mut records = Vec::new();
    for i in 0..num_entries {
        records.push(serde_json::json!({
            "texts": [
                {"name": "query", "contents": [format!("What is AI topic {i}?")]},
                {"name": "passages", "contents": [format!("AI passage {i}a"), format!("AI passage {i}b")]},
            ]
        }));
    }
    write_jsonl(dir, "cohere_rankings.jsonl", &records)
}

/// Wire-shape leg of the executed comparison: the native binary's
/// dispatched Cohere rerank bodies, read back from the raw export, must carry
/// the oracle-captured payload shape — `{"model", "query", "documents"}` with
/// the passages flattened in order and no other keys.
/// Exact value equality against the oracle capture is pinned at the endpoint
/// seam by
/// `cohere_rankings_oracle_goldens.rs`;
/// this run proves the shape survives dataset load, scheduling, and transport
/// dispatch to the mock's `/v2/rerank` route unchanged.
#[tokio::test]
async fn cohere_wire_payload_matches_the_oracle_captured_shape() {
    let h = AIPerfHarness::new().await;
    let dataset = create_cohere_dataset(h.artifact_path(), 2);
    let r = h.run(&format!(
        "--model test-reranker --url {} --endpoint-type cohere_rankings \
         --input-file {} --custom-dataset-type single_turn \
         --request-count 2 --concurrency 1 --workers-max 1 \
         --export-level raw --ui none",
        h.mock.url,
        dataset.display(),
    ));
    assert!(
        r.success(),
        "cohere rankings run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let mut records = r.artifacts.raw_records();
    assert_eq!(records.len(), 2, "one raw record per dispatched request");
    records.sort_by_key(|row| row["metadata"]["global_dispatch_index"].as_u64().unwrap());
    for (i, record) in records.iter().enumerate() {
        assert_eq!(
            record["payload"],
            serde_json::json!({
                "model": "test-reranker",
                "query": format!("What is AI topic {i}?"),
                "documents": [format!("AI passage {i}a"), format!("AI passage {i}b")],
            }),
            "record {i}: wire payload must carry exactly the oracle-captured shape",
        );
    }
}

/// Merge-order leg of the executed comparison: endpoint `extra`
/// applies first and the turn's `extra_body` wins on conflict — on the wire,
/// not just at the endpoint seam (fixture case `fmt_extra_merge_precedence`).
#[tokio::test]
async fn cohere_endpoint_extra_merges_before_turn_extra_body_on_the_wire() {
    let h = AIPerfHarness::new().await;
    let dataset = write_jsonl(
        h.artifact_path(),
        "cohere_extra.jsonl",
        &[serde_json::json!({
            "texts": [
                {"name": "query", "contents": ["rank this"]},
                {"name": "passages", "contents": ["a passage"]},
            ],
            "extra": {"top_k": 10}
        })],
    );
    let r = h.run(&format!(
        "--model test-reranker --url {} --endpoint-type cohere_rankings \
         --input-file {} --custom-dataset-type single_turn \
         --request-count 1 --concurrency 1 --workers-max 1 \
         --extra-inputs '{{\"top_k\":5,\"return_scores\":true}}' \
         --export-level raw --ui none",
        h.mock.url,
        dataset.display(),
    ));
    assert!(
        r.success(),
        "cohere rankings run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 1);
    assert_eq!(
        records[0]["payload"],
        serde_json::json!({
            "model": "test-reranker",
            "query": "rank this",
            "documents": ["a passage"],
            "top_k": 10,
            "return_scores": true,
        }),
        "endpoint extra merges first; the turn extra_body wins the shared key",
    );
}

/// Cancellation witness for the Cohere rankings endpoint: a
/// SIGINT-cancelled cohere_rankings run terminates gracefully (no hang) and
/// every request the signal abandons in flight leaves no record — the
/// No-results terminal (exit 1, no summary export) — on the fold
/// path and on the retained-record path (`AIPERF_RUNTIME_EXACT_FOLD=0`) alike.
/// This is the phase-orchestration sending-cancellation behavior the chat
/// witness pins in test_ctrl_c_cancellation.rs, driven here through the
/// Cohere run shape (`/v2/rerank`, non-streaming, no tokens), and it matches
/// the merged abandonment standard
/// (test_rankings_endpoint.rs::test_ctrl_c_rankings_abandoned_requests_leave_no_record_in_either_capture_mode).
///
/// A SIGINT-cancelled rankings run abandons its in-flight requests without a
/// record: the mock's `ranking_base_latency` holds the response for 60s (well
/// past the signal), the causal gate waits for the `/v2/rerank` in-progress
/// gauge to prove a request is pending, and the abandoned request must leave
/// no completed or error record in either capture mode.
#[cfg(unix)]
#[tokio::test]
async fn ctrl_c_cancels_cohere_rankings_run() {
    for exact_fold in ["1", "0"] {
        let h = AIPerfHarness::new_with(MockServerConfig {
            ranking_base_latency: 60_000.0,
            ranking_per_passage_latency: 0.0,
            ..tuned_mock_config(60_000.0, 0.0)
        })
        .await;
        let dataset = create_cohere_dataset(h.artifact_path(), 5);
        let in_progress = h
            .mock
            .state
            .recorder
            .metrics
            .aiperf
            .REQUESTS_IN_PROGRESS
            .with_label_values(&["/v2/rerank"]);
        let r = run_with_shutdown_gate_when(
            &h,
            &format!(
                "--model test-reranker --url {} --endpoint-type cohere_rankings \
                 --input-file {} --custom-dataset-type single_turn \
                 --benchmark-duration 30 --concurrency 4 --workers-max 1 \
                 --random-seed 42 --export-level raw --ui none",
                h.mock.url,
                dataset.display(),
            ),
            Duration::from_millis(300),
            1,
            0,
            false,
            Shutdown::Interrupt,
            false,
            Some(Duration::from_secs(if cfg!(debug_assertions) {
                10
            } else {
                3
            })),
            &[("AIPERF_RUNTIME_EXACT_FOLD", exact_fold)],
            || in_progress.get() >= 1,
        );
        // Every request was still pending at the signal, so the profiling
        // phase recorded nothing: no completion and no error. That is the
        // No-results terminal (exit 1, no summary export), which the guard only
        // reaches when the abandoned requests were counted neither as
        // successes nor as errors.
        assert_no_profile_results_terminal(&r);
        // The held request was pending at the signal (the in-progress gate),
        // and its 60s handler latency means it never completed — so nothing
        // may be recorded for it.
        for (lane, pattern) in [
            ("record", "**/*profile_export.jsonl"),
            ("raw record", "**/*profile_export_raw.jsonl"),
        ] {
            // Absence is the expected shape here, and is asserted rather than
            // skipped: a `None` and an empty file both mean "nothing was
            // recorded", while any content fails.
            let recorded = r
                .artifacts
                .find_file(pattern)
                .map(|path| std::fs::read_to_string(&path).unwrap())
                .unwrap_or_default();
            assert!(
                recorded.trim().is_empty(),
                "exact_fold={exact_fold}: an abandoned pending request left a {lane}: {recorded}"
            );
        }
    }
}
