// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! End-to-end coverage for the replay send-lag family
//! (`replay_send_schedule_offset` / `replay_sched_lag_p50` / `p90` / `p99` /
//! `replay_sched_degraded`), ported from Python's replay send-lag metrics.
//!
//! A real wall-clock run cannot pin exact lag values (OS/scheduler jitter is
//! part of what these metrics measure), so this asserts the shape the family
//! must have: present with a sane ordering on a fixed-schedule replay run,
//! and entirely absent on an ordinary concurrency run against the same
//! deterministic mock target.

use crate::common;
use common::*;

use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const REPLAY_SCHED_KEYS: [&str; 4] = [
    "replay_sched_lag_p50",
    "replay_sched_lag_p90",
    "replay_sched_lag_p99",
    "replay_sched_degraded",
];

fn create_mooncake_trace_file(dir: &Path, traces: &[Value]) -> PathBuf {
    write_jsonl(dir, "traces.jsonl", traces)
}

fn avg(export: &Value, key: &str) -> f64 {
    export[key]["avg"]
        .as_f64()
        .unwrap_or_else(|| panic!("{key} missing or non-numeric in export: {export}"))
}

#[tokio::test]
async fn test_fixed_schedule_run_reports_replay_sched_lag_family() {
    let h = AIPerfHarness::new().await;
    // Evenly spaced offered timestamps give every percentile a distinct
    // interpolated sample to land on.
    let traces: Vec<Value> = (0..20)
        .map(|i| json!({"timestamp": i * 50, "text_input": "Describe the weather.", "output_length": 5}))
        .collect();
    let trace_file = create_mooncake_trace_file(h.artifact_dir.path(), &traces);
    let request_count = traces.len();

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {} --custom-dataset-type mooncake_trace \
         --request-count {request_count} --fixed-schedule --workers-max 1 --ui simple \
         --export-level raw",
        h.mock.url,
        trace_file.display(),
    ));

    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as usize, request_count);

    let export = r.artifacts.json();
    let p50 = avg(&export, "replay_sched_lag_p50");
    let p90 = avg(&export, "replay_sched_lag_p90");
    let p99 = avg(&export, "replay_sched_lag_p99");
    let degraded = avg(&export, "replay_sched_degraded");

    // Anchored to the least-late request: never negative, non-decreasing
    // across percentiles.
    assert!(p50 >= 0.0, "p50 lag must be non-negative, got {p50}");
    assert!(p90 >= p50, "p90 ({p90}) must be >= p50 ({p50})");
    assert!(p99 >= p90, "p99 ({p99}) must be >= p90 ({p99})");
    assert!(
        degraded == 0.0 || degraded == 1.0,
        "replay_sched_degraded must be boolean-valued, got {degraded}"
    );

    // The internal per-record building block stays hidden from raw per-record
    // export (`MetricFlags::INTERNAL`), matching Python's
    // `ReplaySendScheduleOffsetMetric`.
    let raw_records = r.artifacts.raw_records();
    assert_eq!(raw_records.len(), request_count);
    for record in &raw_records {
        assert!(
            record.get("replay_send_schedule_offset").is_none(),
            "internal replay_send_schedule_offset leaked into raw per-record export"
        );
    }
}

#[tokio::test]
async fn test_non_fixed_schedule_run_has_no_replay_sched_lag_keys() {
    let h = AIPerfHarness::new().await;
    let request_count = 10;

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --synthetic-input-tokens-mean 20 --output-tokens-mean 5 \
         --request-count {request_count} --concurrency 2 --workers-max 1 --ui simple",
        h.mock.url
    ));

    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as usize, request_count);

    let export = r.artifacts.json();
    for key in REPLAY_SCHED_KEYS {
        assert!(
            export.get(key).is_none(),
            "unexpected {key} in export from a non-fixed-schedule run"
        );
    }
}
