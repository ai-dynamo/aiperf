// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

use serde_json::Value;

// `--sketch-metrics` (and `AIPERF_METRICS_SKETCH`) swaps the per-record value
// vectors for bounded-memory t-digests. Counts and extrema stay exact, percentiles
// become estimates, and per-record outputs are unavailable.
//
// Latency percentiles are not compared across the two runs: these are two separate
// live runs, so their latencies differ for reasons that have nothing to do with the
// sketch. What is comparable is the pinned-length distributions, whose exact
// aggregates must agree between the exact and sketch runs value for value.
// Percentiles remain estimates.

const REQUEST_COUNT: u32 = 12;
const ISL: u32 = 16;
const OSL: u32 = 4;

fn workload(h: &AIPerfHarness, extra: &str) -> String {
    format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --synthetic-input-tokens-mean {ISL} --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --request-count {REQUEST_COUNT} --concurrency 2 --random-seed 7 \
         --export-level raw {extra} --ui none",
        h.mock.url
    )
}

/// Fields the sketch contract retains exactly.
fn exact_summary_fields(metric: &Value, label: &str) -> Vec<(String, f64)> {
    let object = metric
        .as_object()
        .unwrap_or_else(|| panic!("{label} is not a summary object: {metric}"));
    let mut fields: Vec<(String, f64)> = object
        .iter()
        .filter_map(|(key, value)| {
            matches!(key.as_str(), "avg" | "count" | "min" | "max" | "sum")
                .then(|| value.as_f64().map(|v| (key.clone(), v)))
                .flatten()
        })
        .collect();
    fields.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(
        !fields.is_empty(),
        "{label} has no numeric fields: {metric}"
    );
    fields
}

/// Requested input and output lengths make this workload reproducible, while
/// observed output token counts can still differ with client tokenization. The
/// sketch preserves exact aggregates; percentiles remain estimates.
#[tokio::test]
async fn sketch_metrics_preserve_exact_aggregates_for_deterministic_distributions() {
    let exact = {
        let h = AIPerfHarness::new().await;
        let r = h.run(&workload(&h, ""));
        assert!(r.success(), "exact run failed: {}", r.stderr);
        r.artifacts.json()
    };
    let sketch = {
        let h = AIPerfHarness::new().await;
        let r = h.run(&workload(&h, "--sketch-metrics"));
        assert!(r.success(), "sketch run failed: {}", r.stderr);
        r.artifacts.json()
    };

    for metric in [
        "input_sequence_length",
        "output_sequence_length",
        "request_count",
    ] {
        assert_eq!(
            exact_summary_fields(&exact[metric], &format!("exact {metric}")),
            exact_summary_fields(&sketch[metric], &format!("sketch {metric}")),
            "{metric} exact aggregates must match under --sketch-metrics; \
             exact: {:#}, sketch: {:#}",
            exact[metric],
            sketch[metric]
        );
    }

    // Latency percentiles are estimates, but they must still be present, finite,
    // monotonic, and bracketed by the exact extrema the mode promises to keep.
    let latency = &sketch["request_latency"];
    let value = |key: &str| {
        latency[key]
            .as_f64()
            .unwrap_or_else(|| panic!("sketch request_latency.{key} missing: {latency:#}"))
    };
    assert_eq!(
        value("count"),
        f64::from(REQUEST_COUNT),
        "sketch must retain an exact count: {latency:#}"
    );
    let mut previous = value("min");
    for key in ["p1", "p25", "p50", "p90", "p99", "max"] {
        let current = value(key);
        assert!(
            current.is_finite() && current >= previous,
            "sketch request_latency is not monotonic at {key}: {latency:#}"
        );
        previous = current;
    }
}

/// Sketch mode trades per-record retention for bounded memory, so the per-record
/// exports are unavailable even when `--export-level raw` asks for them. The
/// control run proves the same workload does produce them without the flag.
#[tokio::test]
async fn sketch_metrics_suppresses_per_record_exports() {
    let h = AIPerfHarness::new().await;
    let control = h.run(&workload(&h, ""));
    assert!(control.success(), "control run failed: {}", control.stderr);
    assert_eq!(
        control.artifacts.raw_records().len(),
        REQUEST_COUNT as usize,
        "the control run must write per-record output"
    );

    assert!(
        control.artifacts.find_file("**/outputs.json").is_some(),
        "the raw control must also enable model outputs"
    );
    let h = AIPerfHarness::new().await;
    let sketched = h.run(&workload(&h, "--sketch-metrics"));
    assert!(sketched.success(), "sketch run failed: {}", sketched.stderr);
    assert!(
        sketched
            .artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_none(),
        "sketch mode must not write profile_export_raw.jsonl"
    );
    assert!(
        sketched
            .artifacts
            .find_file("**/*profile_export.jsonl")
            .is_none(),
        "sketch mode must not write profile_export.jsonl"
    );
    assert!(
        sketched.artifacts.find_file("**/outputs.json").is_none(),
        "sketch mode must not write model outputs"
    );
    // The summary is still produced: this is bounded retention, not a disabled run.
    assert_eq!(
        sketched.artifacts.json()["request_count"]["avg"].as_f64(),
        Some(f64::from(REQUEST_COUNT))
    );
}

#[tokio::test]
async fn selected_sketch_keeps_public_per_record_outputs_disabled() {
    let h = AIPerfHarness::new().await;
    let result = h.run(&workload(
        &h,
        "--sketch-metrics --profile-artifact-contract agentx-1.0.12",
    ));
    assert!(
        result.success(),
        "selected sketch failed: {}",
        result.stderr
    );
    for pattern in [
        "**/outputs.json",
        "**/*profile_export.jsonl",
        "**/*profile_export_raw.jsonl",
    ] {
        assert!(
            result.artifacts.find_file(pattern).is_none(),
            "public sketch admission must suppress {pattern}"
        );
    }
    let summary = result.artifacts.json();
    assert_eq!(summary["schema_version"], "1.4");
    assert_eq!(
        summary["metadata"]["aiperf_native"]["profile_artifact_contract"],
        "agentx-1.0.12"
    );
    assert_eq!(
        summary["metadata"]["aiperf_native"]["input_config_residual"]["/metrics/sketch"],
        true
    );
}

/// `AIPERF_METRICS_SKETCH` is documented as the environment equivalent of the flag
/// and must select the same mode.
#[tokio::test]
async fn sketch_metrics_env_var_matches_the_flag() {
    let h = AIPerfHarness::new().await;
    let r = h.run_env(&workload(&h, ""), &[("AIPERF_METRICS_SKETCH", "1")]);

    assert!(r.success(), "env-selected sketch run failed: {}", r.stderr);
    assert!(
        r.artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_none(),
        "AIPERF_METRICS_SKETCH=1 must select sketch mode, but per-record output was written"
    );
    assert_eq!(
        r.artifacts.json()["request_count"]["avg"].as_f64(),
        Some(f64::from(REQUEST_COUNT))
    );
}

/// A sketch run's profiling summary is windowed on the profiling lifecycle
/// like the exact run's; the window bounds the rate duration and must never
/// empty the summary, with a warmup phase ahead of profiling.
#[tokio::test]
async fn sketch_metrics_keep_a_non_empty_lifecycle_windowed_summary_after_warmup() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&workload(&h, "--sketch-metrics --warmup-request-count 3"));
    assert!(r.success(), "sketch warmup run failed: {}", r.stderr);
    let summary = r.artifacts.json();
    assert_eq!(
        summary["request_count"]["avg"].as_f64(),
        Some(f64::from(REQUEST_COUNT)),
        "profiling count excludes warmup and survives the lifecycle window: {summary:#}"
    );
    assert_eq!(
        summary["request_latency"]["count"].as_f64(),
        Some(f64::from(REQUEST_COUNT)),
        "latency statistics survive the lifecycle window: {summary:#}"
    );
    let throughput = summary["request_throughput"]["avg"]
        .as_f64()
        .unwrap_or_else(|| panic!("request_throughput missing: {summary:#}"));
    assert!(
        throughput.is_finite() && throughput > 0.0,
        "rate metrics divide by the lifecycle duration: {throughput}"
    );
}

/// Sketch retention keeps no per-record timestamps or per-record columns, so it
/// cannot produce timeslice windows, steady-state windows or per-record
/// network-adjusted distributions; the oracle's t-digest only replaces ICL
/// storage and keeps every one of those exact. Combining them must be an
/// explicit, labeled refusal through the normal profile error output instead of
/// a success that silently drops the surface. (A parameter sweep is NOT refused:
/// every variation summarizes correctly under sketch retention; only the
/// per-request sweep curves inside one run are unavailable, documented in the
/// metrics spec.)
async fn assert_labeled_sketch_refusal(extra: &str, surface: &str) {
    let h = AIPerfHarness::new().await;
    let r = h.run(&workload(&h, &format!("--sketch-metrics {extra}")));
    let output = r.output();
    assert!(
        !r.success(),
        "--sketch-metrics with {surface} must be refused, not silently degraded: {output}"
    );
    let lowered = output.to_ascii_lowercase();
    assert!(
        lowered.contains("sketch") && lowered.contains(surface),
        "the refusal must name both sketch metrics and {surface:?}: {output}"
    );
}

#[tokio::test]
async fn sketch_metrics_with_timeslices_is_a_labeled_refusal() {
    assert_labeled_sketch_refusal("--slice-duration 1", "slice").await;
}

#[tokio::test]
async fn sketch_metrics_with_network_adjustment_is_a_labeled_refusal() {
    assert_labeled_sketch_refusal("--network-latency-automatic", "network").await;
}
