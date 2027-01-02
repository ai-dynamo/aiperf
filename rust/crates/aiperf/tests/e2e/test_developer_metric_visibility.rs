// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Developer-gated internal/experimental metric visibility.
//!
//! Python gates both classes behind `AIPERF_DEV_MODE` plus the per-class
//! `AIPERF_DEV_SHOW_INTERNAL_METRICS` / `AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS`
//! toggles (`validate_dev_mode`). These tests inspect
//! the raw summary JSON/CSV, console text, and per-record JSONL artifacts.

use crate::common;
use common::*;

/// Internal record metric produced by every native request.
const INTERNAL_TAG: &str = "credit_drop_latency";
const INTERNAL_HEADER: &str = "Credit Drop Latency";
/// Experimental record metric produced by every streaming request.
const EXPERIMENTAL_TAG: &str = "stream_setup_latency";
const EXPERIMENTAL_HEADER: &str = "Stream Setup Latency";
/// Internal aggregate that must never reach per-record artifacts.
const NO_RECORD_TAG: &str = "min_request_timestamp";

const INTERNAL_TITLE: &str = "NVIDIA AIPerf | Internal Metrics";
const EXPERIMENTAL_TITLE: &str = "NVIDIA AIPerf | Experimental Metrics";

async fn harness() -> AIPerfHarness {
    AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..Default::default()
    })
    .await
}

fn run_case(h: &AIPerfHarness, env: &[(&str, &str)]) -> RunResult {
    let result = h.run_env_without(
        &format!(
            "--model test-model --url {} --endpoint-type chat --streaming \
             --request-count 4 --concurrency 1 --workers-max 1 \
             --export-level records --ui simple --tokenizer builtin",
            h.mock.url
        ),
        env,
        &[
            "AIPERF_DEV_MODE",
            "AIPERF_DEV_SHOW_INTERNAL_METRICS",
            "AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS",
        ],
    );
    assert!(
        result.success(),
        "profile failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    result
}

fn console_text(result: &RunResult) -> String {
    let path = result
        .artifacts
        .find_file("**/profile_export_console.txt")
        .expect("profile_export_console.txt");
    std::fs::read_to_string(path).expect("read console artifact")
}

fn record_metric_keys(result: &RunResult) -> Vec<Vec<String>> {
    result
        .artifacts
        .jsonl()
        .iter()
        .map(|record| {
            record["metrics"]
                .as_object()
                .expect("record metrics object")
                .keys()
                .cloned()
                .collect()
        })
        .collect()
}

fn assert_hidden(result: &RunResult) {
    let json = result.artifacts.json();
    for tag in [INTERNAL_TAG, EXPERIMENTAL_TAG, NO_RECORD_TAG] {
        assert!(json.get(tag).is_none(), "summary JSON leaked {tag}");
    }
    assert!(json.get("request_latency").is_some());
    let csv = result.artifacts.csv();
    assert!(!csv.contains(INTERNAL_HEADER), "{csv}");
    assert!(!csv.contains(EXPERIMENTAL_HEADER), "{csv}");
    let console = console_text(result);
    assert!(!console.contains(INTERNAL_TITLE), "{console}");
    assert!(!console.contains(EXPERIMENTAL_TITLE), "{console}");
    assert!(!console.contains(INTERNAL_HEADER), "{console}");
    let records = record_metric_keys(result);
    assert!(!records.is_empty());
    for keys in &records {
        assert!(!keys.iter().any(|k| k == INTERNAL_TAG), "{keys:?}");
        assert!(!keys.iter().any(|k| k == EXPERIMENTAL_TAG), "{keys:?}");
    }
}

#[tokio::test]
async fn developer_metrics_are_hidden_by_default() {
    let h = harness().await;
    assert_hidden(&run_case(&h, &[]));
}

#[tokio::test]
async fn show_flags_without_dev_mode_are_disabled() {
    let h = harness().await;
    assert_hidden(&run_case(
        &h,
        &[
            ("AIPERF_DEV_SHOW_INTERNAL_METRICS", "true"),
            ("AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS", "true"),
        ],
    ));
}

#[tokio::test]
async fn dev_mode_admits_internal_and_experimental_metrics_in_every_artifact() {
    let h = harness().await;
    let result = run_case(
        &h,
        &[
            ("AIPERF_DEV_MODE", "true"),
            ("AIPERF_DEV_SHOW_INTERNAL_METRICS", "true"),
            ("AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS", "true"),
        ],
    );

    let json = result.artifacts.json();
    for tag in [INTERNAL_TAG, EXPERIMENTAL_TAG, NO_RECORD_TAG] {
        assert!(json.get(tag).is_some(), "summary JSON missing {tag}");
    }
    let csv = result.artifacts.csv();
    assert!(csv.contains(INTERNAL_HEADER), "{csv}");
    assert!(csv.contains(EXPERIMENTAL_HEADER), "{csv}");

    // Python's console-exporter registry order: experimental, internal, primary.
    let console = console_text(&result);
    let experimental = console
        .find(EXPERIMENTAL_TITLE)
        .unwrap_or_else(|| panic!("experimental table missing:\n{console}"));
    let internal = console
        .find(INTERNAL_TITLE)
        .unwrap_or_else(|| panic!("internal table missing:\n{console}"));
    // The primary table is the one carrying the public request-latency row.
    let primary = console
        .find("Request Latency")
        .unwrap_or_else(|| panic!("primary table missing:\n{console}"));
    assert!(experimental < internal && internal < primary, "{console}");
    assert!(console[experimental..internal].contains(EXPERIMENTAL_HEADER));
    assert!(!console[experimental..internal].contains(INTERNAL_HEADER));
    assert!(console[internal..primary].contains(INTERNAL_HEADER));
    assert!(!console[primary..].contains(INTERNAL_HEADER), "{console}");

    let records = record_metric_keys(&result);
    assert!(!records.is_empty());
    for keys in &records {
        assert!(keys.iter().any(|k| k == INTERNAL_TAG), "{keys:?}");
        assert!(keys.iter().any(|k| k == EXPERIMENTAL_TAG), "{keys:?}");
        assert!(!keys.iter().any(|k| k == NO_RECORD_TAG), "{keys:?}");
    }
}

#[tokio::test]
async fn dev_mode_show_flags_are_independent() {
    let h = harness().await;
    let result = run_case(
        &h,
        &[
            ("AIPERF_DEV_MODE", "1"),
            ("AIPERF_DEV_SHOW_INTERNAL_METRICS", "1"),
        ],
    );
    let json = result.artifacts.json();
    assert!(json.get(INTERNAL_TAG).is_some());
    assert!(json.get(EXPERIMENTAL_TAG).is_none());
    let console = console_text(&result);
    assert!(console.contains(INTERNAL_TITLE));
    assert!(!console.contains(EXPERIMENTAL_TITLE));
}
