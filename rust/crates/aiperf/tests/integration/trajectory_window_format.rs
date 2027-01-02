// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! A trajectory-start bound must be refused on a dataset that never reads one.
//!
//! Only the recorded-trace graph compilers read `synthesis.trajectory_start_*`
//! (`graph_input::prepare_recorded_file`/`prepare_recorded_public`). Without
//! the refusal, authoring the bound anywhere else stamps a `synthesis` block
//! onto a dataset input that rejects it, and an `agent_recording` replay fails
//! with a serde error naming a field the user never wrote. Both doors -- the
//! flag and the `benchmark.trajectoryStart*Ratio` key -- are covered against
//! the real Mini-SWE-Agent recording fixture.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn swe_fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/recorded_agent_replay/swe_recording")
}

/// A minimal `agent_recording` replay config over the real recording fixture,
/// optionally carrying a config-authored trajectory window.
fn write_agent_recording_config(path: &Path, artifact_dir: &Path, window: bool) {
    let fixture = swe_fixture_root();
    let window = if window {
        "\x20 trajectoryStartMinRatio: 0.6\n\x20 trajectoryStartMaxRatio: 0.6\n"
    } else {
        ""
    };
    fs::write(
        path,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: openai/qwen3-coder:30b\n\
             \x20 tokenizer:\n\
             \x20   name: cl100k_base\n\
             \x20 endpoint:\n\
             \x20   type: chat\n\
             \x20   url: http://127.0.0.1:9\n\
             \x20   streaming: true\n\
             {window}\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {recording}\n\
             \x20   format: agent_recording\n\
             \x20   graph:\n\
             \x20     replay_root: {root}\n\
             \x20     execute_tools: true\n\
             \x20     allow_host_tools: true\n\
             \x20 profiling:\n\
             \x20   concurrency: 1\n\
             \x20   sessions: 1\n\
             \x20 artifacts:\n\
             \x20   dir: {artifacts}\n",
            recording = fixture.join("recording.json.zst").display(),
            root = fixture.display(),
            artifacts = artifact_dir.display(),
        ),
    )
    .expect("write recorded-agent config fixture");
}

fn run_profile(config: &Path, extra: &[&str]) -> std::process::Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "--config",
        config.to_str().expect("config path utf8"),
    ]);
    command.args(extra);
    command.output().expect("spawn aiperf profile --config")
}

fn assert_refused(output: &std::process::Output) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !output.status.success(),
        "agent_recording must not accept a trajectory window\nstdout:\n{stdout}\nstderr:\n{stderr}",
    );
    assert!(
        !stderr.contains("unknown field `synthesis`"),
        "the refusal must name the knob, not a serde field nobody wrote\nstderr:\n{stderr}",
    );
    assert!(
        stderr.contains("trajectory-start") && stderr.contains("agent_recording"),
        "unexpected failure:\nstdout:\n{stdout}\nstderr:\n{stderr}",
    );
}

#[test]
fn cli_trajectory_bound_is_refused_on_agent_recording() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_agent_recording_config(&config, &artifact_dir, false);

    assert_refused(&run_profile(
        &config,
        &[
            "--trajectory-start-min-ratio",
            "0.6",
            "--trajectory-start-max-ratio",
            "0.6",
        ],
    ));
}

#[test]
fn yaml_trajectory_bound_is_refused_on_agent_recording() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_agent_recording_config(&config, &artifact_dir, true);

    assert_refused(&run_profile(&config, &[]));
}

/// The refusal must be scoped to the authored window: the same fixture with no
/// bound still resolves to a runnable request.
#[test]
fn agent_recording_without_a_trajectory_bound_still_resolves() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");
    write_agent_recording_config(&config, &artifact_dir, false);

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "config",
        "validate",
        config.to_str().expect("config path utf8"),
    ])
    .output()
    .expect("spawn aiperf config validate");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "an unwindowed agent_recording replay must validate\nstdout:\n{stdout}\nstderr:\n{stderr}",
    );
}

/// `--hf-format` selects a loader only alongside `--hf-dataset`, so a consuming
/// format reaches no compiler on its own. Naming the format alone reads as a
/// contradiction -- "only these formats implement it, but yours is one of
/// them" -- so the refusal names the absent selector, as the sibling
/// `--max-context-length` gate does.
#[test]
fn a_lone_consuming_hf_format_is_refused_by_naming_the_missing_dataset() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "-m",
        "mock-model",
        "--endpoint-type",
        "chat",
        "--url",
        "http://127.0.0.1:9",
        "--dry-run",
        "--hf-format",
        "weka_trace",
        "--trajectory-start-min-ratio",
        "0.4",
        "--trajectory-start-max-ratio",
        "0.6",
    ])
    .output()
    .expect("spawn aiperf profile");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!output.status.success(), "must fail closed:\n{text}");
    assert!(
        text.contains("--hf-format weka_trace reaches one only with --hf-dataset"),
        "{text}"
    );
}
