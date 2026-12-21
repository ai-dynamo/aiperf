// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `session_num` is the issuer's per-configured-phase credit number.
//!
//! The oracle restarts its `CreditCounter` for every phase and exports
//! `credit_num` as `session_num`. These
//! runs pin that numbering at one worker — where every turn of the run shares a
//! single issuer — after warmups that issue a budgeted, a duration-bounded, and
//! an early-stopped number of requests, across two named profiling phases, on
//! the fold path and on the retained-record path (`AIPERF_RUNTIME_EXACT_FOLD=0`).

use crate::common;
use common::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Profiling phases `p1` (3 requests) and `p2` (2 requests) after `warmup`.
async fn run_phases(warmup: Value, exact_fold: &str) -> BTreeMap<String, Vec<u64>> {
    let h = AIPerfHarness::new_with(tuned_mock_config(5.0, 0.0)).await;
    let fixture = tempfile::tempdir().unwrap();
    let path = fixture.path().join("phases.json");
    let config = json!({
        "schemaVersion": "2.0",
        "randomSeed": 7,
        "runtime": {"ui": "none", "workers": 1},
        "benchmark": {
            "model": "gpt-4", "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
            "endpoint": {"type": "chat", "url": h.mock.url, "streaming": true},
            "dataset": {"type": "synthetic", "entries": 64, "prompts": {"isl": 8, "osl": 1}},
            "phases": [
                warmup,
                {"name": "p1", "kind": "profiling", "type": "concurrency", "concurrency": 1, "requests": 3},
                {"name": "p2", "kind": "profiling", "type": "concurrency", "concurrency": 1, "requests": 2}
            ],
            "artifacts": {"raw": true, "records": ["jsonl"]}
        }
    });
    std::fs::write(&path, config.to_string()).unwrap();
    let r = h.run_env(
        &format!(
            "--config {} --tokenizer builtin --no-gpu-telemetry --no-server-metrics --no-auto-plot",
            path.display()
        ),
        &[("AIPERF_RUNTIME_EXACT_FOLD", exact_fold)],
    );
    assert!(r.success(), "exact_fold={exact_fold}: {}", r.stderr);
    let mut by_phase: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for row in r.artifacts.jsonl() {
        let metadata = &row["metadata"];
        by_phase
            .entry(
                metadata["phase_name"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string(),
            )
            .or_default()
            .push(metadata["session_num"].as_u64().expect("session_num"));
    }
    for numbers in by_phase.values_mut() {
        numbers.sort_unstable();
    }
    by_phase
}

async fn assert_profiling_numbers_restart(warmup: Value) {
    for exact_fold in ["1", "0"] {
        let by_phase = run_phases(warmup.clone(), exact_fold).await;
        assert_eq!(
            by_phase.get("p1"),
            Some(&vec![0, 1, 2]),
            "exact_fold={exact_fold}: {by_phase:?}"
        );
        assert_eq!(
            by_phase.get("p2"),
            Some(&vec![0, 1]),
            "exact_fold={exact_fold}: {by_phase:?}"
        );
    }
}

#[tokio::test]
async fn session_num_restarts_per_configured_phase_after_a_counted_warmup() {
    assert_profiling_numbers_restart(json!(
        {"name": "warmup", "kind": "warmup", "type": "concurrency", "concurrency": 1, "requests": 2}
    ))
    .await;
}

#[tokio::test]
async fn session_num_restarts_after_a_duration_only_warmup() {
    assert_profiling_numbers_restart(json!(
        {"name": "warmup", "kind": "warmup", "type": "concurrency", "concurrency": 1, "duration": 0.3}
    ))
    .await;
}

#[tokio::test]
async fn session_num_restarts_after_an_early_stopped_warmup() {
    // A large request budget the duration cuts short: the issued frontier is
    // far below the authored budget.
    assert_profiling_numbers_restart(json!(
        {"name": "warmup", "kind": "warmup", "type": "concurrency", "concurrency": 1,
         "requests": 100000, "duration": 0.3}
    ))
    .await;
}
