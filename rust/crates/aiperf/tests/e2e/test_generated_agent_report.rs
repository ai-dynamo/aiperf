// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `generated_agent` source's report-facing facts, end to end through
//! `aiperf profile`.
//!
//! The plan's ideal prefix-cache hit rate is not assumed to reach the report.
//! The adapter stamps `theoretical_prefix_cache_hit_blocks` /
//! `_total_blocks` on every node, the terminal capture accumulates them per
//! lifecycle subphase, and the report carries the ratio as
//! `theoretical_prefix_cache_hit`. This suite proves the last hop: it runs the
//! documented journey and compares the exported metric with the plan
//! summary's own `ideal_prefix_hit_rate`, which the planner crate computes
//! from the plan rather than from the wire.

use std::path::{Path, PathBuf};

use crate::common::*;

/// Six trees on three stream slots.
///
/// The plan is far below `SUMMARY_SAMPLE_TREES` (1000), so the plan summary
/// samples all of it and its rate and the report's rate cover the same
/// requests. The shared prefix is four blocks (`system_prefix_tokens` plus
/// `tool_catalog_tokens`, over `block_size`), so every tree's first node
/// reports hits and every node reports misses: the rate is strictly between
/// zero and one.
const PROFILE: &str = r#"schema_version = 5
seed = 42
[load]
num_sessions = 6
concurrent_sessions = 3
restart_delay_ms = { kind = "fixed", value = 0 }
[trajectory]
turns = { kind = "fixed", value = 2 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 8 }
[tokens]
block_size = 4
system_prefix_tokens = { kind = "fixed", value = 8 }
tool_catalog_tokens = { kind = "fixed", value = 8 }
repository_tokens = { kind = "fixed", value = 8 }
session_tokens = { kind = "fixed", value = 8 }
user_tokens = { kind = "fixed", value = 8 }
tool_result_tokens = { kind = "fixed", value = 8 }
context_window_tokens = 4096
"#;

fn write_profile() -> (tempfile::TempDir, PathBuf) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("streams.toml");
    std::fs::write(&path, PROFILE).unwrap();
    (directory, path)
}

/// The documented journey's flags. No `--request-count`, so the profile's own
/// finite plan is the stop condition and every planned request is sent.
fn run(h: &AIPerfHarness, profile: &Path) -> RunResult {
    h.run_without_tokenizer(&format!(
        "--model generated-model --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type generated_agent --tokenizer builtin \
         --ui simple",
        h.mock.url,
        profile.display()
    ))
}

#[tokio::test]
async fn the_report_shows_the_plans_ideal_prefix_cache_hit_rate() {
    let (_directory, profile) = write_profile();
    let h = AIPerfHarness::new().await;
    let result = run(&h, &profile);
    assert!(result.success(), "{}", result.output());

    let summary = result
        .artifacts
        .read_json_file("**/generated_agent_plan_summary.json");
    let planned = summary["per_request"]["ideal_prefix_hit_rate"]
        .as_f64()
        .unwrap_or_else(|| panic!("the plan summary carries the ideal hit rate: {summary}"));
    assert!(
        planned > 0.0 && planned < 1.0,
        "the profile must carry both a hit and a miss or this comparison is vacuous: {summary}"
    );

    let report = result.artifacts.json();
    let metric = &report["theoretical_prefix_cache_hit"];
    assert!(
        !metric.is_null(),
        "a generated trace's report carries the theoretical prefix-cache metric: {report}"
    );
    assert_eq!(metric["unit"], "%", "{metric}");
    let hits = metric["sum"]
        .as_i64()
        .unwrap_or_else(|| panic!("hit blocks: {metric}"));
    let total = metric["count"]
        .as_i64()
        .unwrap_or_else(|| panic!("total blocks: {metric}"));
    assert!(total > 0, "the metric counted blocks: {metric}");
    assert!(
        hits > 0 && hits < total,
        "the plan's rate is strictly between zero and one, so the metric is \
         neither a coerced miss nor a full hit: {metric}"
    );
    assert_eq!(
        metric["avg"].as_f64(),
        Some(100.0 * hits as f64 / total as f64),
        "the ratio is the accumulated blocks, not a per-request average: {metric}"
    );

    // The two sides are computed from different inputs by different crates —
    // the planner's plan summary from the plan, the report from the wire
    // records — so agreement is the claim, not a tautology. The rates are
    // equal in exact arithmetic; the tolerance absorbs the summaries' two
    // different but equivalent f64 expressions of the same ratio.
    let reported = hits as f64 / total as f64;
    assert!(
        (reported - planned).abs() < 1e-9,
        "the report's rate {reported} is the plan's own ideal rate {planned}"
    );
}
