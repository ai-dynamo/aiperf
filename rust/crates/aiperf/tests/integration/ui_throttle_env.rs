// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::process::Command;

const ENV: &str = "AIPERF_UI_MIN_UPDATE_PERCENT";

#[test]
fn invalid_ui_throttle_fails_before_profile_artifacts_even_when_headless() {
    let mode = "profile";
    for value in [
        "", "invalid", "0", "-1", "0.009", "100.01", "NaN", "inf", "-inf",
    ] {
        let directory = tempfile::tempdir().unwrap();
        let artifact = directory.path().join("must-not-exist");
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            mode,
            "--model",
            "mock-model",
            "--ui",
            "none",
            "--artifact-dir",
        ])
        .arg(&artifact)
        .env(ENV, value)
        .output()
        .unwrap();
        assert!(!output.status.success(), "{mode} accepted {value}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(ENV),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!artifact.exists(), "{mode} created artifacts for {value}");
    }
}

#[test]
fn invalid_ui_throttle_does_not_break_profile_help() {
    let mode = "profile";
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([mode, "--help"])
    .env(ENV, "invalid")
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "{mode}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!String::from_utf8_lossy(&output.stderr).contains(ENV));
}

#[test]
fn ui_throttle_is_validated_at_config_and_distributed_role_startup() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("config.yaml");
    std::fs::write(&config, "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, type: chat}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n").unwrap();
    let config = config.to_str().unwrap();
    for value in [None, Some("25")] {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command.args(["config", "validate", config]).env_remove(ENV);
        if let Some(value) = value {
            command.env(ENV, value);
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    for args in [
        vec!["config", "validate", config],
        vec!["config", "validate", "/missing-ui-throttle-config.yaml"],
        vec![
            "controller",
            "--benchmark-run",
            "/missing-ui-throttle-run.json",
        ],
        vec!["worker-group"],
    ] {
        for value in ["bogus", "0", " 1_0"] {
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args(&args)
            .env(ENV, value)
            .output()
            .unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success(), "{args:?} accepted {value:?}");
            assert!(stderr.contains(ENV), "{args:?}: {stderr}");
            assert!(stderr.contains(&format!("{value:?}")), "{stderr}");
            assert!(stderr.contains("0.01..=100"), "{stderr}");
        }
    }
}

#[test]
fn invalid_ui_throttle_preserves_config_and_role_help() {
    for args in [
        vec!["config", "validate", "--help"],
        vec!["controller", "--help"],
        vec!["worker-group", "--help"],
    ] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(args)
        .env(ENV, "bogus")
        .output()
        .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!String::from_utf8_lossy(&output.stderr).contains(ENV));
    }
}

#[cfg(unix)]
#[test]
fn non_unicode_ui_throttle_is_rejected() {
    use std::os::unix::ffi::OsStringExt;
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["profile", "--model", "mock-model", "--ui", "none"])
    .env(ENV, std::ffi::OsString::from_vec(vec![0xff]))
    .output()
    .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains(ENV));
}
