// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hostile `generated_agent` profiles, end to end through `aiperf profile`.
//!
//! The profile is untrusted input read no-follow and bounded to 1 MiB. Both
//! guards are unit-tested on the adapter; these prove the product surface
//! keeps them on both authoring paths:
//!
//! - `--input-file` keeps the authored path for this format
//!   (`keeps_authored_input_path`), so a symlink is not canonicalized away
//!   before the no-follow open refuses it;
//! - a Config-v2 `--config` dataset path is never canonicalized.
//!
//! Each refusal is checked against a regular-file control through the same
//! command, so a refusal for any other reason fails the test, and a refused
//! run must write no plan artifact and send no request.
//!
//! The profile's content is refused the same way: non-finite numbers, a
//! unsupported schema version (3, 4, or 5 carrying `agent`), an unknown
//! field and a `[limits]` value above the AIPerf cap each fail before a single
//! request with the planner's own reason, as does a harness header dialect
//! combined with the correlation-ID `x-dynamo-session-id` toggle.

use std::path::{Path, PathBuf};

use crate::common::*;

/// A small finite profile: two single-turn trees.
const PROFILE: &str = r#"schema_version = 5
seed = 42
[load]
num_sessions = 2
concurrent_sessions = 1
restart_delay_ms = { kind = "fixed", value = 0 }
[trajectory]
turns = { kind = "fixed", value = 1 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 4 }
[tokens]
block_size = 4
system_prefix_tokens = { kind = "fixed", value = 4 }
tool_catalog_tokens = { kind = "fixed", value = 4 }
repository_tokens = { kind = "fixed", value = 4 }
session_tokens = { kind = "fixed", value = 4 }
user_tokens = { kind = "fixed", value = 4 }
tool_result_tokens = { kind = "fixed", value = 4 }
context_window_tokens = 4096
"#;

/// The profile read bound.
const MAX_PROFILE_BYTES: usize = 1024 * 1024;

fn write(directory: &Path, name: &str, text: &str) -> PathBuf {
    let path = directory.join(name);
    std::fs::write(&path, text).unwrap();
    path
}

/// The documented `--input-file` journey against `profile`.
fn run_input_file(h: &AIPerfHarness, profile: &Path) -> RunResult {
    h.run_without_tokenizer(&format!(
        "--model generated-model --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type generated_agent --tokenizer builtin --ui simple",
        h.mock.url,
        profile.display()
    ))
}

/// The same run authored as a Config-v2 document naming `profile`.
#[cfg(unix)]
fn run_config(h: &AIPerfHarness, directory: &Path, profile: &Path) -> RunResult {
    let config = write(
        directory,
        "generated-agent.yaml",
        &format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: generated-model\n\
             \x20 endpoint: {{type: chat, url: \"{url}\", streaming: true}}\n\
             \x20 dataset: {{type: file, format: generated_agent, path: \"{path}\", sampling: sequential}}\n\
             \x20 phases: {{name: profiling, type: source_paced}}\n",
            url = h.mock.url,
            path = profile.display()
        ),
    );
    h.run_without_tokenizer(&format!(
        "--config {} --tokenizer builtin --ui simple",
        config.display()
    ))
}

/// A refused run: nonzero exit, the expected reason, no plan, no requests.
fn assert_refused(result: &RunResult, reason: &str) {
    assert!(
        !result.success(),
        "the run must be refused: {}",
        result.output()
    );
    assert!(
        result.output().contains(reason),
        "the refusal names {reason:?}: {}",
        result.output()
    );
    assert!(
        result
            .artifacts
            .find_file("**/generated_agent_plan_summary.json")
            .is_none(),
        "a refused profile publishes no plan summary"
    );
    assert!(
        result
            .artifacts
            .find_file("**/*profile_export.jsonl")
            .is_none()
            || result.artifacts.jsonl().is_empty(),
        "a refused profile sends no request"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn input_file_refuses_a_symlinked_profile() {
    let directory = tempfile::tempdir().unwrap();
    let target = write(directory.path(), "profile.toml", PROFILE);
    let link = directory.path().join("link.toml");
    std::os::unix::fs::symlink(&target, &link).unwrap();

    let control = run_input_file(&AIPerfHarness::new().await, &target);
    assert!(
        control.success(),
        "regular-file control: {}",
        control.output()
    );

    let refused = run_input_file(&AIPerfHarness::new().await, &link);
    assert_refused(&refused, "not a regular file");
}

#[cfg(unix)]
#[tokio::test]
async fn config_refuses_a_symlinked_profile() {
    let directory = tempfile::tempdir().unwrap();
    let target = write(directory.path(), "profile.toml", PROFILE);
    let link = directory.path().join("link.toml");
    std::os::unix::fs::symlink(&target, &link).unwrap();

    let control = run_config(&AIPerfHarness::new().await, directory.path(), &target);
    assert!(
        control.success(),
        "regular-file control: {}",
        control.output()
    );

    let refused = run_config(&AIPerfHarness::new().await, directory.path(), &link);
    assert_refused(&refused, "not a regular file");
}

/// The control is the same profile without the padding comment, read through
/// the same command on every platform, so the refusal is the size's alone.
#[tokio::test]
async fn input_file_refuses_a_profile_over_one_mebibyte() {
    let directory = tempfile::tempdir().unwrap();
    let regular = write(directory.path(), "profile.toml", PROFILE);
    let oversized = format!("{PROFILE}# {}\n", "x".repeat(MAX_PROFILE_BYTES));
    let profile = write(directory.path(), "huge.toml", &oversized);

    let control = run_input_file(&AIPerfHarness::new().await, &regular);
    assert!(
        control.success(),
        "regular-file control: {}",
        control.output()
    );

    let refused = run_input_file(&AIPerfHarness::new().await, &profile);
    assert_refused(
        &refused,
        &format!("over the {MAX_PROFILE_BYTES}-byte limit"),
    );
}

/// One hostile profile: a name for the artifact subdirectory and the failure
/// message, the profile text, and the fragment its refusal must contain.
struct HostileProfile {
    name: &'static str,
    profile: String,
    reason: String,
}

/// Every content-level hostile case, each built from [`PROFILE`] so the edit
/// is the only thing wrong with it.
fn hostile_profiles() -> Vec<HostileProfile> {
    let cap = aiperf_workloads::graph::generated_agent::limits()
        .expect("the effective generated-agent limits")
        .max_nodes;
    let edited = |from: &str, to: &str| {
        assert!(PROFILE.contains(from), "PROFILE has {from:?}");
        PROFILE.replacen(from, to, 1)
    };
    vec![
        HostileProfile {
            name: "nan-probability",
            profile: format!("{PROFILE}[behavior]\ntool_probability = nan\n"),
            reason: "invalid `tool_probability`: must be between zero and one".to_owned(),
        },
        HostileProfile {
            name: "inf-fraction",
            profile: format!("{PROFILE}[compaction]\ntrigger_fraction = inf\n"),
            reason: "invalid `compaction.trigger_fraction`: must be between zero and one"
                .to_owned(),
        },
        HostileProfile {
            name: "schema-3",
            profile: edited("schema_version = 5", "schema_version = 3"),
            reason: "unsupported generator schema version 3, expected 5".to_owned(),
        },
        HostileProfile {
            name: "unknown-field",
            profile: edited("seed = 42\n", "seed = 42\nturn_count = 3\n"),
            reason: "unknown field `turn_count`".to_owned(),
        },
        HostileProfile {
            name: "max-nodes-above-cap",
            profile: format!("{PROFILE}[limits]\nmax_nodes = {}\n", cap + 1),
            reason: format!(
                "`limits.max_nodes` is {}, above the AIPerf cap of {cap}",
                cap + 1
            ),
        },
    ]
}

/// Every content-level hostile profile is refused by `aiperf profile` before a
/// request, with the planner's reason, and publishes no plan summary. One mock
/// serves every case; each run writes into its own artifact subdirectory.
#[tokio::test]
async fn input_file_refuses_every_hostile_profile_before_any_request() {
    let directory = tempfile::tempdir().unwrap();
    let h = AIPerfHarness::new().await;
    for case in hostile_profiles() {
        let profile = write(
            directory.path(),
            &format!("{}.toml", case.name),
            &case.profile,
        );
        let refused = h.run_env_in(
            &format!(
                "--model generated-model --url {} --endpoint-type chat --streaming \
                 --input-file {} --custom-dataset-type generated_agent --tokenizer builtin \
                 --ui simple",
                h.mock.url,
                profile.display()
            ),
            case.name,
            &[],
        );
        assert_refused(&refused, &case.reason);
    }
}

/// The correlation-ID `x-dynamo-session-id` toggle would add a header the plan
/// never sends, so a run that also selects a harness header dialect is refused
/// before any request. The control runs the same dialect without the toggle.
#[tokio::test]
async fn input_file_refuses_a_dialect_with_the_dynamo_correlation_id_toggle() {
    const TOGGLE: &str = "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID";
    let directory = tempfile::tempdir().unwrap();
    let profile = write(directory.path(), "profile.toml", PROFILE);
    let h = AIPerfHarness::new().await;
    let args = format!(
        "--model generated-model --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type generated_agent --tokenizer builtin \
         --ui simple --agent-harness-headers claude-code",
        h.mock.url,
        profile.display()
    );

    let control = h.run_env_in(&args, "control", &[(TOGGLE, "false")]);
    assert!(control.success(), "dialect control: {}", control.output());

    let refused = h.run_env_in(&args, "toggle", &[(TOGGLE, "true")]);
    assert_refused(
        &refused,
        &format!("refuses a harness header dialect with {TOGGLE} enabled"),
    );
}
