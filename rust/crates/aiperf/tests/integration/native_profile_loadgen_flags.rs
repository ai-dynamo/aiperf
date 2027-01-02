// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public profile load-generator flags must project to the strict v2 run.

use std::process::Command;

#[test]
fn native_profile_projects_rate_duration_and_runtime_flags() {
    let artifact_dir = tempfile::tempdir().expect("create artifact directory");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--model",
        "mock-model",
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--request-count",
        "2",
        "--concurrency",
        "1",
        "--request-rate",
        "50",
        "--arrival-pattern",
        "gamma",
        "--arrival-smoothness",
        "2",
        "--benchmark-duration",
        "1",
        "--benchmark-grace-period",
        "0",
        "--worker-groups",
        "1",
        "--ui",
        "none",
        "--artifact-dir",
        artifact_dir.path().to_str().expect("UTF-8 artifact path"),
    ])
    .output()
    .expect("spawn native aiperf profile");

    assert!(
        output.status.success(),
        "native profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let summary: serde_json::Value = serde_json::from_slice(
        &std::fs::read(artifact_dir.path().join("profile_export_aiperf.json"))
            .expect("read profile summary"),
    )
    .expect("decode profile summary");
    let input = &summary["input_config"];
    assert_eq!(input["runtime"]["worker_groups"], 1);
    let phase = &input["phases"][0];
    assert_eq!(phase["type"], "gamma");
    assert_eq!(phase["rate"], 50.0);
    assert_eq!(phase["smoothness"], 2.0);
    assert_eq!(phase["duration"], 1.0);
    assert_eq!(phase["grace_period"], 0.0);
}
