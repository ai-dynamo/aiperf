// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! An authored `--api-key` alongside `--auth-type sigv4` warns on stderr
//! (once, naming the exact consequence) while the config still validates:
//! signing replaces API-key auth and the endpoints drop the key, so a shared
//! config keeping a key must not be blocked from enabling signing — but the
//! never-sent key must not go unnoticed either (upstream 0787354a). The
//! redacted serialization
//! placeholder is skipped, and a key without signing intent stays silent.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// The oracle's exact warning text, probed at ai-dynamo/aiperf 0787354a on
/// Python 3.13.12 (`RequestSignerType.SIGV4` renders as `sigv4`).
const ORACLE_WARNING: &str = "--api-key is ignored when --auth-type sigv4 is set: \
     request signing replaces API-key auth, so the key is not sent. \
     Drop --api-key to silence this warning.";

/// The returned `TempDir` guard removes the directory when the test ends;
/// binding it (`let (_dir, path) = ...`) is what keeps the file alive.
fn write_config(name: &str, body: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("create temp dir");
    let path = dir.path().join(name);
    std::fs::write(&path, body).expect("write config");
    (dir, path)
}

fn config_validate(path: &Path) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate", &path.to_string_lossy()])
    .output()
    .expect("run aiperf config validate")
}

fn sigv4_config(extra_endpoint: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: \"https://mock.local\", {extra_endpoint}}}\n  dataset: {{type: synthetic, entries: 1, prompts: {{isl: 8, osl: 10}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n"
    )
}

#[test]
fn api_key_with_sigv4_warns_on_stderr_and_still_validates() {
    let (_dir, path) = write_config(
        "sigv4-with-key.yaml",
        &sigv4_config(
            "auth_type: sigv4, aws_region: us-east-1, aws_service: sagemaker, api_key: sk-never-sent",
        ),
    );
    let output = config_validate(&path);
    assert!(
        output.status.success(),
        "the pair warns, not errors: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(ORACLE_WARNING),
        "stderr must carry the oracle's warning text, got:\n{stderr}"
    );
    assert!(
        !stderr.contains("sk-never-sent"),
        "the key itself never appears in diagnostics:\n{stderr}"
    );
    let expanded = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "config",
        "expand",
        &path.to_string_lossy(),
        "--format",
        "json",
    ])
    .output()
    .expect("expand config with signing and API key");
    assert!(expanded.status.success(), "{expanded:?}");
    let stderr = String::from_utf8_lossy(&expanded.stderr);
    assert_eq!(stderr.matches(ORACLE_WARNING).count(), 1, "{stderr}");
    assert!(!stderr.contains("sk-never-sent"), "{stderr}");
    let preview: serde_json::Value =
        serde_json::from_slice(&expanded.stdout).expect("warnings leave preview JSON clean");
    assert_eq!(preview["variations"].as_array().unwrap().len(), 1);
}

/// An invalid `AIPERF_AWS_CREDENTIAL_RERESOLVE_INTERVAL` fails
/// benchmark/config-validating commands at startup while help and version
/// exit cleanly — the oracle loads its settings model only with the run
/// machinery (probed at ai-dynamo/aiperf 0787354a: `--help`, `--version`,
/// `profile --help` exit 0; `config validate` and `profile` raise the
/// settings ValidationError).
#[test]
fn invalid_reresolve_interval_fails_real_commands_but_not_help_or_version() {
    let garbage = [("AIPERF_AWS_CREDENTIAL_RERESOLVE_INTERVAL", "not-a-number")];
    for args in [vec!["--version"], vec!["--help"], vec!["profile", "--help"]] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(&args)
        .envs(garbage)
        .output()
        .expect("run aiperf info path");
        assert!(
            output.status.success(),
            "{args:?} must exit cleanly with an invalid interval:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let (_dir, path) = write_config(
        "bearer.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"https://mock.local\"}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 10}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    );
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate", &path.to_string_lossy()])
    .envs(garbage)
    .output()
    .expect("run aiperf config validate");
    assert!(
        !output.status.success(),
        "config validate must fail with an invalid interval:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("AIPERF_AWS_CREDENTIAL_RERESOLVE_INTERVAL"),
        "the failure names the variable:\n{stderr}"
    );
}

#[test]
fn api_key_alone_and_sigv4_alone_stay_silent() {
    let (_dir, with_sigv4) = write_config(
        "sigv4-no-key.yaml",
        &sigv4_config("auth_type: sigv4, aws_region: us-east-1, aws_service: sagemaker"),
    );
    let output = config_validate(&with_sigv4);
    assert!(
        output.status.success(),
        "sigv4 without a key validates: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("--api-key is ignored"),
        "no key, no warning:\n{stderr}"
    );

    let (_dir, plain) = write_config(
        "bearer.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"https://mock.local\", api_key: sk-bearer}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 10}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    );
    let output = config_validate(&plain);
    assert!(
        output.status.success(),
        "plain bearer config validates: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("--api-key is ignored"),
        "bearer auth keeps the key, so no warning:\n{stderr}"
    );
}
