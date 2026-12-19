// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf config validate` admits the canonical benchmark logging group,
//! keeps genuinely retired runtime keys distinct from misspelled unknown keys.

use crate::common;

use std::process::Command;

use common::exec_binary;

/// The smallest otherwise-valid Config-v2 document with `benchmark_yaml`
/// spliced in verbatim as an extra benchmark-root block.
fn write_config(dir: &std::path::Path, name: &str, benchmark_yaml: &str) -> std::path::PathBuf {
    let document = format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: gpt-4\n  tokenizer: {{name: builtin}}\n  endpoint:\n    url: http://localhost:8000\n  dataset:\n    type: synthetic\n    prompts:\n      isl: 8\n      osl: 4\n  phases:\n    type: concurrency\n    concurrency: 1\n    requests: 1\n  {benchmark_yaml}"
    );
    let path = dir.join(name);
    std::fs::write(&path, document).expect("write Config-v2 fixture");
    path
}

/// Run `aiperf config validate <path>` with no server and no tokenizer;
/// decode failures must never reach either.
fn validate(path: &std::path::Path) -> std::process::Output {
    Command::new(exec_binary())
        .arg("config")
        .arg("validate")
        .arg(path)
        .output()
        .expect("spawn aiperf config validate")
}

#[test]
fn config_validate_accepts_canonical_benchmark_logging() {
    let dir = tempfile::tempdir().expect("create fixture directory");
    let path = write_config(dir.path(), "logging.yaml", "logging: {level: DEBUG}\n");
    let output = validate(&path);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout: {stdout}\nstderr: {stderr}"
    );
    assert!(stdout.contains("Configuration valid"), "{stdout}");
    assert!(!stderr.contains("Python AIPerf"), "{stderr}");
}

#[test]
fn config_validate_still_names_a_genuinely_retired_runtime_key() {
    let dir = tempfile::tempdir().expect("create fixture directory");
    let path = write_config(
        dir.path(),
        "retired-runtime.yaml",
        "runtime: {recordProcessors: 2}\n",
    );
    let output = validate(&path);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("Python AIPerf runtime key `recordProcessors`"),
        "{stderr}"
    );
    assert!(!stderr.contains("unknown field"), "{stderr}");
}

#[test]
fn config_validate_keeps_the_typo_signal_for_a_benchmark_root_near_miss() {
    let dir = tempfile::tempdir().expect("create fixture directory");
    // `loging` matches no retired-key table entry.
    let path = write_config(dir.path(), "typo.yaml", "loging: debug\n");

    let output = validate(&path);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "an unknown benchmark-root key must fail validation: {stderr}"
    );
    assert!(
        stderr.contains("unknown field"),
        "a typo must keep the generic unknown-field rejection: {stderr}"
    );
    assert!(
        stderr.contains("loging"),
        "the typo rejection must name the authored key: {stderr}"
    );
    assert!(
        !stderr.contains("Python AIPerf benchmark key"),
        "a typo must not be mistaken for a deliberate removal: {stderr}"
    );
}
