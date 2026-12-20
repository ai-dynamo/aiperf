// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `aiperf metrics list` / `metrics describe` command contract coverage.

use std::process::Command;

#[test]
fn metrics_list_includes_known_id() {
    let out = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["metrics", "list"])
    .output()
    .expect("run");
    assert!(out.status.success(), "status: {:?}", out.status);
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(
        s.contains("aiperf.request_latency"),
        "list output missing known id; got:\n{s}"
    );
}

#[test]
fn metrics_list_markdown_emits_table() {
    let out = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["metrics", "list", "--markdown"])
    .output()
    .expect("run");
    assert!(out.status.success(), "status: {:?}", out.status);
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("| id |"), "markdown header missing; got:\n{s}");
    assert!(
        s.contains("aiperf.request_latency"),
        "markdown missing known id; got:\n{s}"
    );
}

#[test]
fn metrics_describe_prints_header() {
    let out = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["metrics", "describe", "aiperf.request_latency"])
    .output()
    .expect("run");
    assert!(out.status.success(), "status: {:?}", out.status);
    let s = String::from_utf8_lossy(&out.stdout);
    // The definition's header must appear in the describe output.
    assert!(
        s.contains("Request Latency"),
        "describe output missing header; got:\n{s}"
    );
    assert!(
        s.contains("aiperf.request_latency"),
        "describe output missing id; got:\n{s}"
    );
}

#[test]
fn metrics_describe_unknown_fails_cleanly() {
    let out = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["metrics", "describe", "aiperf.not_a_real_metric"])
    .output()
    .expect("run");
    // The metric registry is compiled into the binary, so an unknown id is an
    // invalid argument value decided from argv alone: usage code 2, not the
    // runtime-failure code 1.
    assert_eq!(out.status.code(), Some(2), "expected usage exit code 2");
    let s = String::from_utf8_lossy(&out.stderr);
    assert!(
        s.contains("unknown metric"),
        "expected clean error; got stderr:\n{s}"
    );
}

#[test]
fn metrics_describe_resolves_emitted_analyzer_row_names() {
    // The dataset-analysis CSV emits concrete row names composed from the
    // analyzer base concepts (the results `dataset_analysis` export):
    // bare aggregates, `turn<N>_*` and `conv[<id>]_*` rows. A name the tool
    // itself printed must be describable, with or without the `analyzer.`
    // namespace, and the description must name the base definition it
    // resolved to.
    for (name, base) in [
        ("turn0_isl", "analyzer.per_turn_isl"),
        ("turn3_osl", "analyzer.per_turn_osl"),
        ("turn12_think_time_ms", "analyzer.per_turn_think_time_ms"),
        ("analyzer.turn0_isl", "analyzer.per_turn_isl"),
        ("turns_per_conversation", "analyzer.turns_per_conversation"),
        ("isl", "analyzer.isl"),
        ("osl", "analyzer.osl"),
        ("total", "analyzer.total"),
        ("isl_osl_ratio", "analyzer.isl_osl_ratio"),
        ("queue_delay_ms", "analyzer.queue_delay_ms"),
        ("conv[a]_isl", "analyzer.isl"),
        ("analyzer.conv[a]_osl", "analyzer.osl"),
    ] {
        let out = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["metrics", "describe", name])
        .output()
        .expect("run");
        assert!(
            out.status.success(),
            "describe {name:?} must succeed; status: {:?}, stderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let s = String::from_utf8_lossy(&out.stdout);
        let id = s
            .lines()
            .find_map(|line| line.strip_prefix("id:"))
            .map(str::trim);
        assert_eq!(
            id,
            Some(base),
            "describe {name:?} must report the resolved base id {base:?}; got:\n{s}"
        );
    }
}
