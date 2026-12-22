// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! RealClock spot-check: a `runtime.dispatch: independent` run with
//! `workers > 1` OS-thread workers against a live `aiperf-mock-server`
//! process stamps one run-wide `session_num` sequence across every worker
//! thread.
//!
//! `runtime.workers` and `runtime.dispatch` are runtime-section fields; this
//! test authors them in a Config-v2 document so the authored runtime block is
//! exactly what the run resolves.

use crate::common;
use common::*;

const TTFT_MS: f64 = 40.0;
const ITL_MS: f64 = 5.0;
const OSL: usize = 8;
const ISL: usize = 32;
const WORKERS: u32 = 4;
// Evenly divides `WORKERS`, so `admitting_workers` spawns every authored
// worker thread and each owns a non-empty slice of the cap.
const CONCURRENCY: u32 = 4;
const REQUEST_COUNT: u64 = 24;

/// A `workers=4`, single worker-group, `runtime.dispatch: independent` run's `session_num` is a
/// dense, collision-free `0..REQUEST_COUNT` run-wide sequence in the merged
/// `profile_export_raw.jsonl` — i.e. it is issued once per dispatch across ALL worker OS
/// threads, not restarted at zero on each thread (a per-thread phase-local counter would have four
/// worker threads each emit `0, 1, 2, ...` and collide in the merged artifact set).
#[tokio::test]
async fn independent_dispatch_real_clock_session_num_is_unique_across_workers() {
    if cfg!(target_os = "macos") {
        return;
    }

    let h = AIPerfHarness::new_with(tuned_mock_config(TTFT_MS, ITL_MS)).await;

    let files = tempfile::TempDir::new().unwrap();
    let cfg_body = format!(
        "schemaVersion: \"2.0\"\n\
         randomSeed: 20260720\n\
         \n\
         benchmark:\n\
        \x20 model: gpt-4\n\
        \x20 endpoint:\n\
        \x20   url: {url}/v1/chat/completions\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   prompts:\n\
        \x20     isl: {ISL}\n\
        \x20     osl: {OSL}\n\
        \x20 profiling:\n\
        \x20   type: concurrency\n\
        \x20   requests: {REQUEST_COUNT}\n\
        \x20   concurrency: {CONCURRENCY}\n\
        \x20 artifacts:\n\
        \x20   raw: true\n\
        \x20   records:\n\
        \x20     - jsonl\n\
         \n\
        \x20 runtime:\n\
        \x20   workers: {WORKERS}\n\
        \x20   dispatch: independent\n",
        url = h.mock.url,
    );
    let cfg = files.path().join("independent_dispatch_session_num.yaml");
    std::fs::write(&cfg, cfg_body).unwrap();

    let r = h.run(&format!("--config {} --ui simple", cfg.display()));
    assert!(
        r.success(),
        "independent-dispatch RealClock run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        REQUEST_COUNT as usize,
        "expected exactly {REQUEST_COUNT} raw records, got {}: full run stdout:\n{}",
        records.len(),
        r.stdout
    );

    let mut session_nums: Vec<i64> = records
        .iter()
        .map(|r| {
            r["metadata"]["session_num"]
                .as_i64()
                .expect("record missing metadata.session_num")
        })
        .collect();
    session_nums.sort_unstable();
    assert_eq!(
        session_nums,
        (0..REQUEST_COUNT as i64).collect::<Vec<_>>(),
        "session_num must be a dense, collision-free 0..{REQUEST_COUNT} run-wide sequence \
         across all {WORKERS} worker threads, got: {session_nums:?}"
    );

    // records.jsonl (the retained-record path) must agree with raw.jsonl (the
    // exact-fold-adjacent path) on the same dense sequence.
    let mut jsonl_session_nums: Vec<i64> = r
        .artifacts
        .jsonl()
        .iter()
        .map(|r| {
            r["metadata"]["session_num"]
                .as_i64()
                .expect("record missing metadata.session_num")
        })
        .collect();
    jsonl_session_nums.sort_unstable();
    assert_eq!(
        jsonl_session_nums, session_nums,
        "records.jsonl session_num sequence must match raw.jsonl's"
    );
}
