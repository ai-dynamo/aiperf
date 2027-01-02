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

fn create_rankings_dataset(dir: &Path, num_entries: usize) -> PathBuf {
    let mut records = Vec::new();
    for i in 0..num_entries {
        records.push(serde_json::json!({
            "texts": [
                {"name": "query", "contents": [format!("What is AI topic {i}?")]},
                {"name": "passages", "contents": [format!("AI passage {i}")]},
            ]
        }));
    }
    write_jsonl(dir, "rankings.jsonl", &records)
}

#[tokio::test]
async fn test_rankings_with_custom_dataset_nim_rankings() {
    rankings_with_custom_dataset("nim_rankings").await;
}

#[tokio::test]
async fn test_rankings_with_custom_dataset_hf_tei_rankings() {
    rankings_with_custom_dataset("hf_tei_rankings").await;
}

#[tokio::test]
async fn test_rankings_with_custom_dataset_cohere_rankings() {
    rankings_with_custom_dataset("cohere_rankings").await;
}

async fn rankings_with_custom_dataset(endpoint_type: &str) {
    let h = AIPerfHarness::new().await;
    let dataset_path = create_rankings_dataset(h.artifact_dir.path(), 5);

    let r = h.run(&format!(
        "--model test-reranker --url {} --endpoint-type {endpoint_type} \
         --input-file {} --custom-dataset-type single_turn \
         --request-count 10 --concurrency 2 --workers-max 1 --ui simple",
        h.mock.url,
        dataset_path.display(),
    ));

    assert!(r.success(), "stderr: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 10);
}

#[tokio::test]
async fn test_rankings_with_synthetic_data() {
    let h = AIPerfHarness::new().await;

    let r = h.run(&format!(
        "--model test-reranker --url {} --endpoint-type nim_rankings \
         --request-count 10 --concurrency 2 --workers-max 1 \
         --rankings-passages-mean 6 --rankings-passages-stddev 2 \
         --rankings-passages-prompt-token-mean 32 --rankings-passages-prompt-token-stddev 8 \
         --rankings-query-prompt-token-mean 16 --rankings-query-prompt-token-stddev 4 \
         --ui simple",
        h.mock.url,
    ));

    assert!(r.success(), "stderr: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, 10);
}

/// Cancellation witness for the rankings endpoint: a SIGINT-cancelled
/// nim_rankings run terminates gracefully (no hang), and every request the
/// signal abandons in flight leaves no record, on the fold path and on the
/// retained-record path (`AIPERF_RUNTIME_EXACT_FOLD=0`) alike. This is the
/// phase-orchestration sending-cancellation behavior the chat witness pins in
/// test_ctrl_c_cancellation.rs, driven here through the rankings run shape
/// (`/v1/ranking`, non-streaming, no tokens).
///
/// A SIGINT-cancelled rankings run abandons its in-flight requests without a
/// record: the mock's `ranking_base_latency` holds the response for 60s (well
/// past the signal), the causal gate waits for the `/v1/ranking` in-progress
/// gauge to prove a request is pending, and the abandoned request must leave
/// no completed or error record in either capture mode.
#[cfg(unix)]
#[tokio::test]
async fn test_ctrl_c_rankings_abandoned_requests_leave_no_record_in_either_capture_mode() {
    for exact_fold in ["1", "0"] {
        let h = AIPerfHarness::new_with(MockServerConfig {
            ranking_base_latency: 60_000.0,
            ranking_per_passage_latency: 0.0,
            ..tuned_mock_config(60_000.0, 0.0)
        })
        .await;
        let dataset_path = create_rankings_dataset(h.artifact_dir.path(), 5);
        let in_progress = h
            .mock
            .state
            .recorder
            .metrics
            .aiperf
            .REQUESTS_IN_PROGRESS
            .with_label_values(&["/v1/ranking"]);
        let r = run_with_shutdown_gate_when(
            &h,
            &format!(
                "--model test-reranker --url {} --endpoint-type nim_rankings \
                 --input-file {} --custom-dataset-type single_turn \
                 --benchmark-duration 30 --concurrency 4 --workers-max 1 \
                 --random-seed 42 --export-level raw --ui none",
                h.mock.url,
                dataset_path.display(),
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
