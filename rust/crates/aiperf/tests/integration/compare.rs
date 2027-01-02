// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native comparison diagnostics over summary artifacts.

use std::process::Command;

#[test]
fn missing_stat_refusal_names_the_discrete_format_vocabulary() {
    let dir = tempfile::tempdir().unwrap();
    let left = dir.path().join("left.json");
    let right = dir.path().join("right.json");
    let summary = r#"{"request_throughput":{"unit":"requests/sec","avg":10.0}}"#;
    std::fs::write(&left, summary).unwrap();
    std::fs::write(&right, summary).unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("compare")
    .arg(&left)
    .arg(&right)
    .args(["--stat", "p80"])
    .output()
    .expect("run missing-stat comparison");

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("carries the \"p80\" stat"), "{stderr}");
    let expected = concat!(
        "a stat a summary export can write (avg, min, max, sum, count, ",
        "p1, p5, p10, p25, p50, p75, p90, p95, p99, std)"
    );
    assert!(stderr.contains(expected), "{stderr}");
    assert!(!stderr.contains("p50..p99"), "{stderr}");
    assert!(
        output.stdout.is_empty(),
        "a refusal must not render a comparison"
    );
    assert_eq!(std::fs::read_to_string(&left).unwrap(), summary);
    assert_eq!(std::fs::read_to_string(&right).unwrap(), summary);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
}
