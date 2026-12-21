// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `--max-context-length` must be refused on formats that never consume it.
//!
//! Only the recorded trace compilers apply the peak prompt+output
//! filter-then-cap (`weka_trace`, `tracelab`, `dynamo_trace`, and the weka
//! public arm). On any other dataset the value reaches no loader, so accepting
//! it silently hides an authoring error.

use std::fs;
use std::path::Path;
use std::process::Command;

fn write_trace(path: &Path) {
    fs::write(
        path,
        concat!(
            r#"{"timestamp":0,"input_length":48,"output_length":8,"hash_ids":[1]}"#,
            "\n"
        ),
    )
    .expect("write trace fixture");
}

/// A minimal dry-run mooncake config, optionally carrying an authored
/// `synthesis.maxContextLength`.
fn write_config(path: &Path, trace: &Path, artifact_dir: &Path, authored: bool) {
    let synthesis = if authored {
        "\x20   synthesis:\n\x20     maxContextLength: 8000\n"
    } else {
        ""
    };
    fs::write(
        path,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: mock-model\n\
             \x20 endpoint:\n\
             \x20   type: chat\n\
             \x20   url: http://127.0.0.1:9\n\
             \x20   streaming: true\n\
             \x20 transport:\n\
             \x20   type: dry_run\n\
             \x20   ttft_ms: 1\n\
             \x20   itl_ms: 1\n\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {}\n\
             \x20   format: mooncake_trace\n\
             {synthesis}\
             \x20 phases:\n\
             \x20   type: concurrency\n\
             \x20   requests: 1\n\
             \x20   concurrency: 1\n\
             \x20 artifacts:\n\
             \x20   dir: {}\n",
            trace.display(),
            artifact_dir.display(),
        ),
    )
    .expect("write config fixture");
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

fn assert_rejected(output: &std::process::Output) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !output.status.success(),
        "mooncake_trace must not accept max_context_length\nstdout:\n{stdout}\nstderr:\n{stderr}",
    );
    assert!(
        stderr.contains("max-context-length") && stderr.contains("mooncake_trace"),
        "unexpected failure:\nstdout:\n{stdout}\nstderr:\n{stderr}",
    );
}

#[test]
fn cli_max_context_length_is_rejected_on_a_non_consuming_format() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let trace = scratch.path().join("trace.jsonl");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");

    write_trace(&trace);
    write_config(&config, &trace, &artifact_dir, false);

    assert_rejected(&run_profile(&config, &["--max-context-length", "8100"]));
}

#[test]
fn yaml_max_context_length_is_rejected_on_a_non_consuming_format() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let trace = scratch.path().join("trace.jsonl");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");

    write_trace(&trace);
    write_config(&config, &trace, &artifact_dir, true);

    assert_rejected(&run_profile(&config, &[]));
}

/// The consuming formats must stay authorable: `weka_trace` lowers through the
/// compiler that implements the filter, so validation accepts the value.
#[test]
fn weka_trace_still_accepts_max_context_length() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let trace = scratch.path().join("trace.jsonl");
    let config = scratch.path().join("config.yaml");
    let artifact_dir = scratch.path().join("artifacts");

    write_trace(&trace);
    write_config(&config, &trace, &artifact_dir, true);
    let source = fs::read_to_string(&config).expect("read config fixture");
    fs::write(
        &config,
        source.replace("format: mooncake_trace", "format: weka_trace"),
    )
    .expect("rewrite config fixture");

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
        !stderr.contains("only consumed by the recorded"),
        "weka_trace must keep accepting max_context_length\nstdout:\n{stdout}\nstderr:\n{stderr}",
    );
    assert!(
        output.status.success(),
        "weka_trace config must validate\nstdout:\n{stdout}\nstderr:\n{stderr}",
    );
}

/// `--hf-dataset` selects an arbitrary Hugging Face repository by ID, so a
/// repo id that happens to contain the substring "weka" (e.g. a third-party
/// dataset named after WekaIO) must not be mistaken for the `weka_trace`/
/// `weka_hf` catalog entries the max-context-length gate is scoped to.
#[test]
fn cli_max_context_length_is_rejected_on_an_hf_dataset_named_like_weka() {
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
        "--hf-dataset",
        "someorg/weka-chatlogs",
        "--max-context-length",
        "8100",
    ])
    .output()
    .expect("spawn aiperf profile");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !output.status.success(),
        "an arbitrary --hf-dataset repo id containing \"weka\" must not be treated as a Weka trace\nstdout:\n{stdout}\nstderr:\n{stderr}",
    );
    assert!(
        stderr.contains("--max-context-length") && stderr.contains("Weka"),
        "unexpected failure:\nstdout:\n{stdout}\nstderr:\n{stderr}",
    );
}
