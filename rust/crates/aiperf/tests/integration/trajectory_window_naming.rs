// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! An unusable trajectory window is refused by the spelling that authored it.
//!
//! A half-authored pair completes from the documented 0.25/0.75 defaults, so
//! `trajectoryStartMinRatio: 0.9` alone resolves to the invalid `(0.9, 0.75)`.
//! The refusal must name the config key the user wrote and mark the side nobody
//! authored as a default -- quoting `--trajectory-start-max-ratio` sends the
//! reader looking for a flag that is not on the command line.

use std::fs;
use std::path::Path;
use std::process::Command;

/// Where the half-authored bound is written: the config root, or the
/// `dataset.synthesis` block that carries it to the graph `t*` window.
enum Spelling {
    Root,
    Synthesis,
}

fn write_config(path: &Path, trace: &Path, spelling: &Spelling) {
    let (root, synthesis) = match spelling {
        Spelling::Root => ("\x20 trajectoryStartMinRatio: 0.9\n", ""),
        Spelling::Synthesis => (
            "",
            "\x20   synthesis:\n\x20     trajectoryStartMinRatio: 0.9\n",
        ),
    };
    write_config_with_windows(path, trace, root, synthesis, "");
}

fn write_config_with_windows(path: &Path, trace: &Path, root: &str, synthesis: &str, phase: &str) {
    fs::write(
        path,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: mock-model\n\
             \x20 tokenizer:\n\
             \x20   name: cl100k_base\n\
             \x20 endpoint:\n\
             \x20   type: chat\n\
             \x20   url: http://127.0.0.1:9\n\
             \x20 transport:\n\
             \x20   type: dry_run\n\
             \x20   ttft_ms: 1\n\
             \x20   itl_ms: 1\n\
             {root}\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {trace}\n\
             \x20   format: weka_trace\n\
             {synthesis}\
             \x20 phases:\n\
             \x20   type: concurrency\n\
             {phase}\
             \x20   requests: 2\n\
             \x20   concurrency: 1\n",
            trace = trace.display(),
        ),
    )
    .expect("write config fixture");
}

fn write_ratio_config(path: &Path, trace: &Path, per_phase: bool, min: f64, max: f64) {
    let indent = if per_phase { "\x20  " } else { "\x20" };
    let window = format!(
        "{indent} trajectoryStartMinRatio: {min}\n{indent} trajectoryStartMaxRatio: {max}\n"
    );
    let (root, phase) = if per_phase {
        ("", window.as_str())
    } else {
        (window.as_str(), "")
    };
    write_config_with_windows(path, trace, root, "", phase);
}

fn validate_config(path: &Path) -> std::process::Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "config",
        "validate",
        path.to_str().expect("config path utf8"),
    ])
    .output()
    .expect("spawn aiperf config validate")
}

fn write_weka_trace(path: &Path) {
    let trace = serde_json::json!({
        "id": "trace-1",
        "models": ["m"],
        "block_size": 16,
        "hash_id_scope": "local",
        "requests": [{
            "t": 0.0, "type": "s", "model": "m", "in": 16, "out": 4,
            "hash_ids": [1], "api_time": 0.05, "ttft": 0.02
        }],
    });
    fs::write(path, format!("{trace}\n")).expect("write weka trace fixture");
}

/// Run `command` against a config carrying the half-authored bound and return
/// the refusal text.
fn refusal(subcommand: &[&str], spelling: Spelling) -> String {
    let scratch = tempfile::tempdir().expect("tempdir");
    let trace = scratch.path().join("weka.jsonl");
    let config = scratch.path().join("config.yaml");
    write_weka_trace(&trace);
    write_config(&config, &trace, &spelling);

    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args(subcommand);
    command.arg(config.to_str().expect("config path utf8"));
    let output = command.output().expect("spawn aiperf");
    assert!(
        !output.status.success(),
        "an unusable trajectory window must fail closed:\nstdout:\n{}",
        String::from_utf8_lossy(&output.stdout),
    );
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn assert_names_no_flag(text: &str) {
    assert!(
        !text.contains("--trajectory-start"),
        "the refusal quotes a CLI flag nobody typed:\n{text}"
    );
    assert!(
        text.contains("trajectory_start_max_ratio (unauthored default)"),
        "the unauthored bound must be marked as the default that completed the \
         pair:\n{text}"
    );
}

#[test]
fn config_validate_names_the_root_key_that_authored_the_window() {
    let text = refusal(&["config", "validate"], Spelling::Root);
    assert!(
        text.contains("benchmark.trajectory_start_min_ratio (0.9)"),
        "{text}"
    );
    assert_names_no_flag(&text);
}

#[test]
fn config_validate_names_the_synthesis_key_that_authored_the_window() {
    let text = refusal(&["config", "validate"], Spelling::Synthesis);
    assert!(
        text.contains("benchmark.dataset.synthesis.trajectory_start_min_ratio (0.9)"),
        "{text}"
    );
    assert_names_no_flag(&text);
}

#[test]
fn profile_config_names_the_synthesis_key_that_authored_the_window() {
    let text = refusal(&["profile", "--config"], Spelling::Synthesis);
    assert!(
        text.contains("benchmark.dataset.synthesis.trajectory_start_min_ratio (0.9)"),
        "{text}"
    );
    assert_names_no_flag(&text);
}

/// The flag-only path has no config key to name, so the typed side is the flag
/// and the completed side is still the default.
#[test]
fn the_flag_only_path_names_the_flag_and_the_default() {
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
        "--trajectory-start-min-ratio",
        "0.9",
    ])
    .output()
    .expect("spawn aiperf profile");
    assert!(!output.status.success(), "must fail closed");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains("--trajectory-start-min-ratio (0.9)"),
        "{text}"
    );
    assert!(
        text.contains("trajectory_start_max_ratio (unauthored default)"),
        "{text}"
    );
}

#[test]
fn cli_rejects_trajectory_ratios_outside_the_unit_interval() {
    for (flag, value) in [
        ("--trajectory-start-min-ratio", "-0.01"),
        ("--trajectory-start-max-ratio", "2"),
    ] {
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
            "--show-env",
            flag,
            value,
        ])
        .output()
        .expect("spawn aiperf profile");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!output.status.success(), "{flag} {value}: {text}");
        assert!(
            text.contains(&format!("{flag} must be in [0.0, 1.0]")),
            "{flag} {value}: {text}"
        );
    }
}

#[test]
fn root_and_phase_yaml_reject_trajectory_ratios_outside_the_unit_interval() {
    for per_phase in [false, true] {
        let scratch = tempfile::tempdir().expect("tempdir");
        let trace = scratch.path().join("weka.jsonl");
        let config = scratch.path().join("config.yaml");
        write_weka_trace(&trace);
        write_ratio_config(&config, &trace, per_phase, 0.25, 2.0);

        let output = validate_config(&config);
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!output.status.success(), "per_phase={per_phase}: {text}");
        assert!(
            text.contains("trajectory") && text.contains("must be in [0.0, 1.0]"),
            "per_phase={per_phase}: {text}"
        );
    }
}

#[test]
fn cli_root_and_phase_yaml_accept_unit_interval_boundaries() {
    for per_phase in [false, true] {
        let scratch = tempfile::tempdir().expect("tempdir");
        let trace = scratch.path().join("weka.jsonl");
        let config = scratch.path().join("config.yaml");
        write_weka_trace(&trace);
        write_ratio_config(&config, &trace, per_phase, 0.0, 1.0);

        let output = validate_config(&config);
        assert!(output.status.success(), "per_phase={per_phase}: {output:?}");
    }

    let scratch = tempfile::tempdir().expect("tempdir");
    let trace = scratch.path().join("weka.jsonl");
    let config = scratch.path().join("config.yaml");
    write_weka_trace(&trace);
    write_config_with_windows(&config, &trace, "", "", "");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--show-env",
        "--config",
        config.to_str().expect("config path utf8"),
        "--trajectory-start-min-ratio",
        "0",
        "--trajectory-start-max-ratio",
        "1",
    ])
    .output()
    .expect("spawn aiperf profile");
    assert!(output.status.success(), "{output:?}");
}
