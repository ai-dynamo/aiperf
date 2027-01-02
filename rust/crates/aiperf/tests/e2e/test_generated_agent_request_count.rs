// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `--request-count` on a `generated_agent` run, end to end through
//! `aiperf profile`.
//!
//! A `source_paced` phase needs no stop bound: the profile's own finite plan
//! ends the run, so the CLI's request-count auto-fill must not fire
//! for it — a default of 10 would truncate the profile's authored tree count
//! rather than bound the run. An authored `--request-count` still stands and
//! still caps admission on a statically lowered phase, and must not be mistaken
//! for a dataset entry count (the `generated_agent` adapter refuses
//! `dataset.entries` by name). A lazily planned phase — a profile file whose
//! `[load]` section is duration-only — refuses a request count instead; phase
//! preparation owns that refusal, since `config validate` never reads the file.
//!
//! The profile below plans twenty-two requests, so an inert default of 10
//! shows up as a truncated run.

use std::path::{Path, PathBuf};

use crate::common::*;

/// Six trees on three stream slots.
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

/// The profile's own plan: the oracle's `expected_totals.requests` for this
/// config, as reported by the Python AIPerf planner, and the number the run
/// writes into `generated_agent_plan_summary.json`.
///
/// It is well above `num_sessions * turns` = 12 because the profile leaves the
/// subagent, compaction and tool settings at their defaults, and those add
/// turns to a tree: the oracle reports a per-tree request p90 and max of 10
/// against a p50 of 2. The plan is seeded, so 22 is exact.
const PLANNED_REQUESTS: u64 = 22;

/// The CLI's request-count auto-fill default. The plan has to exceed
/// it, or this suite would pass even if the auto-fill fired.
const AUTO_FILL_DEFAULT: u64 = 10;

fn write_profile() -> (tempfile::TempDir, PathBuf) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("streams.toml");
    std::fs::write(&path, PROFILE).unwrap();
    (directory, path)
}

/// The documented journey's flags, with `extra` appended.
fn run(h: &AIPerfHarness, profile: &Path, extra: &str) -> RunResult {
    h.run_without_tokenizer(&format!(
        "--model generated-model --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type generated_agent --tokenizer builtin \
         --ui simple {extra}",
        h.mock.url,
        profile.display()
    ))
}

/// The number of planned requests the run actually sent: every record whose
/// correlation names a planned tree.
fn sent(run: &RunResult) -> usize {
    run.artifacts
        .jsonl()
        .iter()
        .filter(|record| {
            record["metadata"]["x_correlation_id"]
                .as_str()
                .is_some_and(|correlation| correlation.contains("generated-agent-tree-"))
        })
        .count()
}

/// Without `--request-count` the profile's own plan is the stop condition, so
/// every planned request is sent — the auto-fill of 10 does not truncate it.
#[tokio::test]
async fn the_documented_journey_sends_the_profiles_whole_plan() {
    let (_directory, profile) = write_profile();
    let h = AIPerfHarness::new().await;
    let result = run(&h, &profile, "");
    assert!(result.success(), "{}", result.output());
    const {
        assert!(
            PLANNED_REQUESTS > AUTO_FILL_DEFAULT,
            "the plan must exceed the auto-fill default or this test proves nothing"
        );
    }
    // The run's own plan is the authority for what it should have sent; the
    // pinned constant above only checks that the plan is still the one the
    // oracle produces for this profile.
    //
    // The comparison is on `f64`: the oracle writes these totals as JSON
    // numbers with a fractional part (`"requests": 1415.0`), and the
    // artifact is a byte-parity contract, so `as_u64()` would read `None`.
    let summary = result
        .artifacts
        .read_json_file("**/generated_agent_plan_summary.json");
    assert_eq!(
        summary["expected_totals"]["requests"].as_f64(),
        Some(PLANNED_REQUESTS as f64),
        "the run's plan drifted from the oracle's: {summary}"
    );
    assert_eq!(
        sent(&result),
        PLANNED_REQUESTS as usize,
        "the profile's plan is the stop condition: {}",
        result.output()
    );
}

/// An authored `--request-count` still stands and still caps admission: the
/// run sends exactly that many requests and is not refused as a dataset entry
/// count.
#[tokio::test]
async fn an_authored_request_count_still_caps_admission() {
    let (_directory, profile) = write_profile();
    let h = AIPerfHarness::new().await;
    let result = run(&h, &profile, "--request-count 5");
    assert!(result.success(), "{}", result.output());
    assert_eq!(
        sent(&result),
        5,
        "an authored --request-count caps admission: {}",
        result.output()
    );
}
