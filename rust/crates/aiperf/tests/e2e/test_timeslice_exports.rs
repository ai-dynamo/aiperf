// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timeslice exports.
//!
//! Python registers `timeslice_json` / `timeslice_csv` data exporters that
//! write `profile_export_aiperf_timeslices.{json,csv}` whenever the run
//! produced timeslices, i.e. whenever `--slice-duration` is set. Both apply
//! the developer metric-visibility filter. These tests inspect
//! the raw artifacts.

use crate::common;
use common::*;

const JSON_NAME: &str = "profile_export_aiperf_timeslices.json";
const CSV_NAME: &str = "profile_export_aiperf_timeslices.csv";
const CSV_HEADER: &str = "Timeslice,Start_NS,End_NS,Metric,Unit,Stat,Value";

/// Internal record metric produced by every native request.
const INTERNAL_TAG: &str = "credit_drop_latency";
const INTERNAL_HEADER: &str = "Credit Drop Latency";
/// Experimental record metric produced by every streaming request.
const EXPERIMENTAL_TAG: &str = "stream_setup_latency";
const EXPERIMENTAL_HEADER: &str = "Stream Setup Latency";

async fn harness() -> AIPerfHarness {
    AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..Default::default()
    })
    .await
}

/// A slice far longer than the run keeps the slice count deterministic: the
/// whole run lands in exactly one partial slice clipped to the run end.
fn run_case(h: &AIPerfHarness, extra: &str, env: &[(&str, &str)]) -> RunResult {
    let result = h.run_env_without(
        &format!(
            "--model test-model --url {} --endpoint-type chat --streaming \
             --request-count 4 --concurrency 1 --workers-max 1 \
             --ui simple --tokenizer builtin {extra}",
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

fn timeslice_json(result: &RunResult) -> serde_json::Value {
    let path = result.artifacts.dir.join(JSON_NAME);
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

fn timeslice_csv(result: &RunResult) -> String {
    let path = result.artifacts.dir.join(CSV_NAME);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn csv_metrics(csv: &str) -> Vec<String> {
    csv.split("\r\n")
        .skip(1)
        .filter(|line| !line.is_empty())
        .map(|line| {
            line.split(',')
                .nth(3)
                .unwrap_or_else(|| panic!("short CSV row {line:?}"))
                .to_owned()
        })
        .collect()
}

fn single_slice(json: &serde_json::Value) -> &serde_json::Map<String, serde_json::Value> {
    let slices = json["timeslices"].as_array().expect("timeslices array");
    assert_eq!(slices.len(), 1, "{json:#}");
    slices[0].as_object().expect("timeslice object")
}

#[tokio::test]
async fn slice_duration_writes_both_timeslice_artifacts() {
    let h = harness().await;
    let result = run_case(&h, "--slice-duration 3600", &[]);

    let json = timeslice_json(&result);
    let root: Vec<&String> = json.as_object().expect("root object").keys().collect();
    assert_eq!(root, ["timeslices", "input_config"], "{json:#}");
    let slice = single_slice(&json);
    let start = slice["start_ns"].as_i64().expect("start_ns");
    let end = slice["end_ns"].as_i64().expect("end_ns");
    // Python clips the last slice's end to the run end and marks it partial.
    assert!(end > start && end - start < 3_600_000_000_000, "{json:#}");
    assert_eq!(slice["is_complete"], serde_json::Value::Bool(false));
    let latency = slice["request_latency"]
        .as_object()
        .expect("request_latency in slice");
    assert_eq!(latency["unit"], "ms");
    assert_eq!(latency["count"], 4, "{json:#}");
    assert!(latency["avg"].as_f64().is_some_and(f64::is_finite));
    for tag in [INTERNAL_TAG, EXPERIMENTAL_TAG] {
        assert!(!slice.contains_key(tag), "timeslice JSON leaked {tag}");
    }

    let csv = timeslice_csv(&result);
    assert!(csv.starts_with(&format!("{CSV_HEADER}\r\n")), "{csv}");
    let prefix = format!("0,{start},{end},");
    for line in csv.split("\r\n").skip(1).filter(|line| !line.is_empty()) {
        assert!(line.starts_with(&prefix), "{line:?} in\n{csv}");
    }
    let metrics = csv_metrics(&csv);
    // Python writes the registry display header, not the tag.
    assert!(metrics.iter().any(|m| m == "Request Latency"), "{csv}");
    assert!(!metrics.iter().any(|m| m == "request_latency"), "{csv}");
    assert!(
        csv.contains(&format!("{prefix}Request Latency,ms,avg,")),
        "{csv}"
    );
    assert!(!csv.contains(INTERNAL_HEADER), "{csv}");
    assert!(!csv.contains(EXPERIMENTAL_HEADER), "{csv}");
}

#[tokio::test]
async fn mixed_success_failure_slice_omits_only_adjusted_std() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        error_rate: 50.0,
        error_status_codes: vec![503],
        workers: 1,
        ..Default::default()
    })
    .await;
    let result = h.run(&format!(
        "--model test-model --url {} --endpoint-type chat --streaming \
         --request-count 40 --concurrency 4 --workers-max 1 --random-seed 7 \
         --slice-duration 3600 --ui simple --tokenizer builtin",
        h.mock.url
    ));
    assert!(
        result.success(),
        "mixed profile failed: stdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let summary = result.artifacts.json();
    assert!(summary["request_count"]["avg"].as_f64().unwrap() > 0.0);
    assert!(summary["error_request_count"]["avg"].as_f64().unwrap() > 0.0);
    let adjusted_summary = summary["adj_request_latency"]
        .as_object()
        .expect("summary JSON adjusted request-latency object");
    assert!(
        !adjusted_summary.contains_key("std"),
        "summary JSON must omit the oracle's uncomputed adjusted std: {adjusted_summary:#?}"
    );

    // Native-v2 retains the authoritative present-nonfinite state as null.
    let native = result.artifacts.native_json();
    let native_adjusted = &native["metrics"]["adj_request_latency"]["series"][0]["stats"];
    assert!(
        native_adjusted
            .get("std")
            .is_some_and(serde_json::Value::is_null),
        "native-v2 adjusted std must remain explicit null: {native_adjusted:#?}"
    );

    // Summary CSV's finite-only projection blanks that cell instead of
    // leaking a nan/inf token or inventing a finite standard deviation.
    let summary_csv =
        std::fs::read_to_string(result.artifacts.dir.join("profile_export_aiperf.csv"))
            .expect("mixed-run summary CSV");
    let mut lines = summary_csv.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    let std_index = header.iter().position(|name| *name == "std").unwrap();
    let adjusted_row = lines
        .find(|line| line.starts_with("adj_request_latency "))
        .expect("summary CSV adjusted request-latency row");
    let cells: Vec<&str> = adjusted_row.split(',').collect();
    assert_eq!(cells[std_index], "", "summary CSV: {summary_csv}");

    let json = timeslice_json(&result);
    let slice = single_slice(&json);
    let adjusted = slice["adj_request_latency"]
        .as_object()
        .expect("mixed slice carries error-adjusted request latency");
    assert!(adjusted["avg"].is_null(), "{adjusted:#?}");
    assert!(adjusted["min"].as_f64().is_some_and(f64::is_finite));
    assert!(adjusted["count"].as_u64().unwrap() > 0);
    assert!(
        !adjusted.contains_key("std"),
        "uncomputed adjusted std must be absent, not null: {adjusted:#?}"
    );
    for key in ["avg", "max", "sum", "p99"] {
        assert!(
            adjusted.get(key).is_some_and(serde_json::Value::is_null),
            "other non-finite adjusted stats retain {key}: {adjusted:#?}"
        );
    }

    let csv = timeslice_csv(&result);
    let adjusted_rows: Vec<&str> = csv
        .lines()
        .filter(|line| line.contains("Request Latency (error-adjusted),ms,"))
        .collect();
    assert!(
        adjusted_rows.iter().any(|line| line.ends_with(",avg,")),
        "adjusted avg row must remain present with a blank cell: {csv}"
    );
    assert!(
        !adjusted_rows.iter().any(|line| line.contains(",std,")),
        "adjusted std row must be absent: {csv}"
    );
}

#[tokio::test]
async fn no_slice_duration_writes_no_timeslice_artifacts() {
    let h = harness().await;
    let result = run_case(&h, "", &[]);
    assert!(
        result
            .artifacts
            .dir
            .join("profile_export_aiperf.json")
            .is_file()
    );
    assert!(!result.artifacts.dir.join(JSON_NAME).exists());
    assert!(!result.artifacts.dir.join(CSV_NAME).exists());
}

#[tokio::test]
async fn custom_export_prefix_names_timeslice_artifacts() {
    let h = harness().await;
    let result = run_case(
        &h,
        "--slice-duration 3600 --profile-export-prefix myrun",
        &[],
    );
    assert!(result.artifacts.dir.join("myrun_timeslices.json").is_file());
    assert!(result.artifacts.dir.join("myrun_timeslices.csv").is_file());
    assert!(!result.artifacts.dir.join(JSON_NAME).exists());
}

#[tokio::test]
async fn dev_mode_admits_developer_metrics_in_timeslices() {
    let h = harness().await;
    let result = run_case(
        &h,
        "--slice-duration 3600",
        &[
            ("AIPERF_DEV_MODE", "true"),
            ("AIPERF_DEV_SHOW_INTERNAL_METRICS", "true"),
            ("AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS", "true"),
        ],
    );
    let json = timeslice_json(&result);
    let slice = single_slice(&json);
    for tag in [INTERNAL_TAG, EXPERIMENTAL_TAG, "request_latency"] {
        assert!(slice.contains_key(tag), "timeslice JSON missing {tag}");
    }
    let metrics = csv_metrics(&timeslice_csv(&result));
    assert!(metrics.iter().any(|m| m == INTERNAL_HEADER), "{metrics:?}");
    assert!(
        metrics.iter().any(|m| m == EXPERIMENTAL_HEADER),
        "{metrics:?}"
    );
}

/// The run-scoped derived latencies
/// (`effective_latency`, `credit_to_start_latency`) are SUMMARY_VISIBLE on the
/// default path but the oracle derives them only for the overall
/// summary — never per slice — so the default timeslice JSON/CSV exclude them
/// while the summary JSON carries them.
#[tokio::test]
async fn derived_latencies_are_summary_visible_but_excluded_from_timeslices_by_default() {
    let h = harness().await;
    let result = run_case(&h, "--slice-duration 3600", &[]);

    let json = timeslice_json(&result);
    let slice = single_slice(&json);
    for tag in ["effective_latency", "credit_to_start_latency"] {
        assert!(
            !slice.contains_key(tag),
            "timeslice JSON leaked run-scoped derived latency {tag}"
        );
    }
    let csv = timeslice_csv(&result);
    assert!(!csv.contains("Effective Latency"), "{csv}");
    assert!(!csv.contains("Credit-to-Start Latency"), "{csv}");

    let summary_path = result.artifacts.dir.join("profile_export_aiperf.json");
    let summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&summary_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", summary_path.display())),
    )
    .unwrap_or_else(|e| panic!("parse {}: {e}", summary_path.display()));
    for tag in ["effective_latency", "credit_to_start_latency"] {
        assert!(
            summary.get(tag).is_some(),
            "summary JSON lost default-visible derived latency {tag}"
        );
    }
}
