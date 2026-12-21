// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `generated_agent` arrival-schedule profile in a single worker group, and
//! `--agent-arrival-rate-scale`, end to end through `aiperf profile`.
//!
//! The profile is an open-loop arrival schedule: one short bucket at a fixed
//! session rate. The run is made once with the profile's own schedule and once
//! with `--agent-arrival-rate-scale 2`, against a mock with a fixed TTFT and
//! ITL. From the per-request export and the startup artifacts the tests assert:
//!
//! - each tree's first request is dispatched no earlier than its planned
//!   arrival offset (a lower bound, so not load-sensitive) — the single-process
//!   counterpart of the distributed suite's arrival check;
//! - the run plans exactly what the in-process planner plans for the same
//!   profile and scale: the published plan summary equals
//!   `PlanSummary::sample` of a `TreePlanner` built with the scale applied, and
//!   the run sends every planned tree and no other. The scaled schedule plans
//!   more trees than the unscaled one, so a dropped override cannot pass;
//! - the plan context records the scale (`null` without one) and the
//!   weaker condition it implies;
//! - a streams profile refuses the scale rather than silently ignoring it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use aiperf_mock_server::config::MockServerConfig;
use aiperf_workloads::graph::generated_agent::{GeneratorConfig, PlanSummary, TreePlanner};

use crate::common::*;

/// One three-second bucket at 120 sessions per minute: about six trees on the
/// profile's own schedule, about twelve at twice the rate.
const ARRIVALS_PROFILE: &str = r#"schema_version = 5
seed = 42
[load.arrivals]
bucket_minutes = 0.05
sessions_per_minute = [120.0]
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

/// The same trajectory on two stream slots: a profile with no arrival
/// schedule to scale.
const STREAMS_PROFILE: &str = r#"schema_version = 5
seed = 42
[load]
num_sessions = 2
concurrent_sessions = 1
restart_delay_ms = { kind = "fixed", value = 0 }
[trajectory]
turns = { kind = "fixed", value = 2 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 8 }
"#;

const SCALE: f64 = 2.0;

fn write_profile(directory: &Path, name: &str, text: &str) -> PathBuf {
    let path = directory.join(name);
    std::fs::write(&path, text).unwrap();
    path
}

/// The in-process planner for `profile` with `scale` applied before the
/// arrival schedule is sampled, as the run's own planner loader does.
fn planner(profile: &str, scale: Option<f64>) -> TreePlanner {
    let mut config = GeneratorConfig::parse(profile).unwrap().resolve().unwrap();
    if let Some(scale) = scale {
        config.apply_arrival_rate_scale(scale).unwrap();
    }
    TreePlanner::new(config).unwrap()
}

/// A mock with a fixed, small TTFT and ITL and no jitter.
fn fixed_latency_mock() -> MockServerConfig {
    MockServerConfig {
        workers: 8,
        no_tokenizer: true,
        ttft: 5.0,
        itl: 1.0,
        ..MockServerConfig::default()
    }
}

fn run(h: &AIPerfHarness, profile: &Path, extra: &str) -> RunResult {
    h.run_without_tokenizer(&format!(
        "--model generated-model --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type generated_agent --tokenizer builtin \
         --ui simple {extra}",
        h.mock.url,
        profile.display()
    ))
}

/// The earliest request start of every tree the run sent, keyed by tree index.
fn first_starts(run: &RunResult) -> BTreeMap<u64, i64> {
    let mut first: BTreeMap<u64, i64> = BTreeMap::new();
    for record in run.artifacts.jsonl() {
        let metadata = &record["metadata"];
        let correlation = metadata["x_correlation_id"]
            .as_str()
            .unwrap_or_else(|| panic!("a graph record carries its correlation: {record}"));
        let (_, tail) = correlation
            .split_once("generated-agent-tree-")
            .unwrap_or_else(|| {
                panic!("a generated_agent correlation names its tree: {correlation}")
            });
        let tree: u64 = tail[..8].parse().unwrap();
        let start = metadata["request_start_monotonic_ns"]
            .as_i64()
            .unwrap_or_else(|| panic!("a sent request has its start: {record}"));
        first
            .entry(tree)
            .and_modify(|earliest| *earliest = (*earliest).min(start))
            .or_insert(start);
    }
    first
}

/// One arrival-scheduled run checked against the in-process planner for the
/// same scale: plan summary, plan context, tree set, and per-tree arrival
/// floors. Returns the planned tree count.
fn assert_arrivals_follow_the_plan(result: &RunResult, scale: Option<f64>) -> usize {
    assert!(result.success(), "{}", result.output());
    let planner = planner(ARRIVALS_PROFILE, scale);
    let offsets = planner
        .arrivals()
        .expect("an arrivals profile plans an arrival schedule")
        .arrival_ms
        .clone();
    assert!(!offsets.is_empty(), "the schedule plans trees");

    let summary = result
        .artifacts
        .read_json_file("**/generated_agent_plan_summary.json");
    assert_eq!(
        summary,
        serde_json::to_value(PlanSummary::sample(&planner).unwrap()).unwrap(),
        "the run plans what the in-process planner plans at scale {scale:?}"
    );

    let context = result
        .artifacts
        .read_json_file("**/generated_agent_plan_context.json");
    assert_eq!(
        context["arrival_rate_scale"].as_f64(),
        scale,
        "the plan context records the scale: {context}"
    );
    let overridden = context["weaker_conditions"]
        .as_array()
        .unwrap_or_else(|| panic!("the plan context lists its weaker conditions: {context}"))
        .iter()
        .any(|label| {
            label
                .as_str()
                .is_some_and(|label| label.contains("arrival rate override"))
        });
    assert_eq!(
        overridden,
        scale.is_some(),
        "a scale, and only a scale, is a weaker condition: {context}"
    );

    let first = first_starts(result);
    assert_eq!(
        first.keys().copied().collect::<Vec<_>>(),
        (0..offsets.len() as u64).collect::<Vec<_>>(),
        "every planned arrival tree ran, and no other"
    );
    // Record stamps share the run's monotonic timeline, whose origin is no
    // later than the run start the planned offsets count from.
    for (tree, start) in &first {
        let floor = i64::try_from(offsets[*tree as usize]).unwrap() * 1_000_000;
        assert!(
            *start >= floor,
            "tree {tree} dispatched at {start} ns, before its planned offset {floor} ns"
        );
    }
    offsets.len()
}

#[tokio::test]
async fn a_single_group_dispatches_each_tree_at_its_planned_arrival_and_honours_a_rate_scale() {
    let directory = tempfile::tempdir().unwrap();
    let profile = write_profile(directory.path(), "arrivals.toml", ARRIVALS_PROFILE);

    let h = AIPerfHarness::new_with(fixed_latency_mock()).await;
    let unscaled = run(&h, &profile, "");
    let unscaled_trees = assert_arrivals_follow_the_plan(&unscaled, None);

    let h = AIPerfHarness::new_with(fixed_latency_mock()).await;
    let scaled = run(&h, &profile, &format!("--agent-arrival-rate-scale {SCALE}"));
    let scaled_trees = assert_arrivals_follow_the_plan(&scaled, Some(SCALE));

    assert!(
        scaled_trees > unscaled_trees,
        "doubling the rate plans more trees ({scaled_trees} vs {unscaled_trees}), so the \
         scaled run cannot pass on the profile's own schedule"
    );
}

#[tokio::test]
async fn a_streams_profile_refuses_an_arrival_rate_scale() {
    let directory = tempfile::tempdir().unwrap();
    let profile = write_profile(directory.path(), "streams.toml", STREAMS_PROFILE);

    let h = AIPerfHarness::new_with(fixed_latency_mock()).await;
    let refused = run(&h, &profile, &format!("--agent-arrival-rate-scale {SCALE}"));
    assert_ne!(refused.exit_code, 0, "{}", refused.output());
    assert!(
        refused
            .output()
            .contains("an arrival-rate scale applies to an arrival schedule"),
        "the refusal names the mismatch: {}",
        refused.output()
    );
}
