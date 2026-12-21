// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The plan-time trace sniff opens the authored `--input-file` path
//! with no-follow semantics (`open_regular_file`: `symlink_metadata` +
//! `O_NOFOLLOW` + post-open fstat), so a *symlinked* Mooncake trace aborts
//! under default flags while the auto fixed-schedule promotion probe reads
//! it. An explicit `--fixed-schedule`/`--no-fixed-schedule` skips that probe
//! entirely, and dataset ingestion canonicalizes the link, so the same run
//! then succeeds. The pinned oracle's `_first_record_has_timestamp` follows
//! symlinks and swallows probe errors — a deliberate hardening difference.
//!
//! The sibling refusal at the fixed-schedule record *count* preflight (an
//! unauthored `--request-count` under `--fixed-schedule`) is already pinned
//! by `test_trace_count_preflight.rs`; the success arms here author the
//! request count so that probe does not gate them.
#![cfg(unix)]

use crate::common;
use common::*;

use serde_json::{Value, json};

/// A valid numeric Mooncake trace — two sessions of two timestamped turns,
/// no `hash_ids`.
fn traces() -> Vec<Value> {
    vec![
        json!({"session_id": "s1", "timestamp": 0, "input_length": 64, "output_length": 8}),
        json!({"session_id": "s1", "timestamp": 50, "input_length": 64, "output_length": 8}),
        json!({"session_id": "s2", "timestamp": 10, "input_length": 64, "output_length": 8}),
        json!({"session_id": "s2", "timestamp": 60, "input_length": 64, "output_length": 8}),
    ]
}

fn args(h: &AIPerfHarness, input: &std::path::Path, extra: &str) -> String {
    format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type mooncake_trace \
         --request-count 4 --concurrency 1 --workers-max 1 --ui simple {extra}",
        h.mock.url,
        input.display(),
    )
}

/// Default flags: the auto-promotion sniff refuses the symlinked trace before
/// any endpoint traffic, naming the no-follow regular-file guard.
#[tokio::test]
async fn mooncake_symlink_default_flags_abort_at_the_sniff() {
    let h = AIPerfHarness::new().await;
    let target = write_jsonl(h.artifact_path(), "mooncake-real.jsonl", &traces());
    let link = h.artifact_path().join("mooncake-link.jsonl");
    std::os::unix::fs::symlink(&target, &link).expect("symlink");

    let r = h.run_timeout(&args(&h, &link, ""), 60);

    assert_ne!(r.exit_code, 0, "stderr:\n{}", r.stderr);
    assert!(
        r.stderr.contains("must be a regular file"),
        "expected the no-follow refusal; stderr:\n{}",
        r.stderr
    );
}

/// The same symlinked trace succeeds once the schedule is explicit: the sniff
/// is skipped and dataset ingestion canonicalizes the link.
#[tokio::test]
async fn mooncake_symlink_explicit_schedule_flags_succeed() {
    let h = AIPerfHarness::new().await;
    let target = write_jsonl(h.artifact_path(), "mooncake-real.jsonl", &traces());
    let link = h.artifact_path().join("mooncake-link.jsonl");
    std::os::unix::fs::symlink(&target, &link).expect("symlink");

    for (arm, extra) in [
        ("fixed", "--fixed-schedule"),
        ("no-fixed", "--no-fixed-schedule"),
    ] {
        let r = h.run_timeout_in_artifact_dir(
            &args(&h, &link, extra),
            120,
            &h.artifact_path().join(arm),
        );
        assert!(
            r.success(),
            "symlinked trace with {extra} failed:\nstdout:\n{}\nstderr:\n{}",
            r.stdout,
            r.stderr
        );
        assert_eq!(r.artifacts.request_count() as usize, 4, "{extra} arm");
    }
}

/// The control: the same trace addressed directly auto-promotes under default
/// flags and runs.
#[tokio::test]
async fn mooncake_direct_default_flags_succeed() {
    let h = AIPerfHarness::new().await;
    let target = write_jsonl(h.artifact_path(), "mooncake-real.jsonl", &traces());

    let r = h.run_timeout(&args(&h, &target, ""), 120);

    assert!(
        r.success(),
        "direct trace under default flags failed:\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    assert_eq!(r.artifacts.request_count() as usize, 4);
}
