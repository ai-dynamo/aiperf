// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A duration-bounded `generated_agent` stream, end to end through
//! `aiperf profile`.
//!
//! A profile whose `[load]` section sets `duration_minutes` and no
//! `num_sessions` has no finite tree count, so nothing can be lowered up front:
//! the run plans each tree on demand through the lazy source. Every other
//! generated-agent suite drives a finite plan; this one runs the lazy path for
//! a few seconds against a mock with fixed TTFT and ITL and checks the raw
//! records, the report's plan-on-demand marker and the lazy truncation
//! artifact.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::common::*;

/// Two stream slots for three seconds, two fixed turns per tree, with every
/// action and compaction off so each request asks for exactly `OSL` tokens.
const PROFILE: &str = r#"schema_version = 5
seed = 42
[load]
concurrent_sessions = 2
startup_interval_ms = 0
restart_delay_ms = { kind = "fixed", value = 0 }
duration_minutes = 0.05
[trajectory]
turns = { kind = "fixed", value = 2 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 8 }
[behavior]
tool_probability = 0.0
parallel_tool_probability = 0.0
subagent_probability = 0.0
swarm_probability = 0.0
completion_probability = 0.0
[compaction]
enabled = false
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

/// The profile's fixed per-request output length.
const OSL: usize = 8;
const TTFT_MS: f64 = 20.0;
const ITL_MS: f64 = 5.0;
/// The profile's `concurrent_sessions`.
const STREAMS: usize = 2;

fn write_profile() -> (tempfile::TempDir, PathBuf) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("stream.toml");
    std::fs::write(&path, PROFILE).unwrap();
    (directory, path)
}

fn run(h: &AIPerfHarness, profile: &Path) -> RunResult {
    h.run_without_tokenizer(&format!(
        "--model generated-model --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type generated_agent --tokenizer builtin \
         --export-level raw --ui simple",
        h.mock.url,
        profile.display()
    ))
}

/// The planned tree a record belongs to, from its correlation id.
fn tree_of(record: &serde_json::Value) -> Option<u64> {
    let correlation = record["metadata"]["x_correlation_id"].as_str()?;
    let (_, rest) = correlation.split_once("generated-agent-tree-")?;
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// The duration-bounded stream runs on the lazy source, sends well-formed
/// requests from trees planned past the first round, reports that it planned
/// on demand, publishes its truncation report and exits cleanly.
#[tokio::test]
async fn a_duration_bounded_stream_runs_on_trees_planned_on_demand() {
    let (_directory, profile) = write_profile();
    let h = AIPerfHarness::new_with(tuned_mock_config(TTFT_MS, ITL_MS)).await;
    let result = run(&h, &profile);
    assert!(result.success(), "{}", result.output());

    // Every exported record is a planned tree's request, and its raw wire
    // agrees with its metrics: exactly `OSL` content frames, ordered anchors.
    let records = result.artifacts.raw_records();
    let metrics = result.artifacts.jsonl();
    assert!(!records.is_empty(), "{}", result.output());
    assert_raw_records_wire_consistent(&records, &metrics, OSL, Some("generated-model"));
    let trees: BTreeSet<u64> = metrics
        .iter()
        .map(|record| tree_of(record).unwrap_or_else(|| panic!("not a planned tree: {record}")))
        .collect();
    // A first round lowers one tree per slot; reaching past it proves the
    // source kept planning as slots released.
    assert!(
        trees.len() > 2 * STREAMS,
        "the stream ran only trees {trees:?}: {}",
        result.output()
    );

    // The report marks the lazy path: no retained roots, planned on demand.
    let report = result.artifacts.native_json();
    let graph = &report["run"]["graph"];
    assert_eq!(graph["input_format"], "generated_agent", "{graph}");
    assert_eq!(
        graph["planned_on_demand"],
        serde_json::json!(true),
        "{graph}"
    );
    assert_eq!(graph["root_count"], 0, "{graph}");
    assert_eq!(graph["node_count"], 0, "{graph}");

    // The lazy path publishes the trees it cut short, evaluated even when
    // none was.
    let truncations = result
        .artifacts
        .read_json_file("**/generated_agent_lazy_truncations.json");
    assert_eq!(truncations["evaluated"], serde_json::json!(true));
    assert!(truncations["trees"].is_array(), "{truncations}");
}
