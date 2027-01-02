// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contract and backend tests for the MLflow exporter.
//!
//! Metric, parameter, and tag payloads are asserted directly. REST behavior uses
//! an in-process recording HTTP server, and FileStore behavior uses a temp directory.

use super::*;

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::export::mlflow::ExportConfig;
use aiperf_core::model::metrics::NativeReport;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportCounterStats;
use aiperf_core::model::report::report_output::ReportDistributionStats;
use aiperf_core::model::report::report_output::ReportHistogramStats;
use aiperf_core::model::report::report_output::ReportRatioStats;
use aiperf_core::model::report::report_output::ReportScalarStats;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportValue;

// --- report construction helpers -------------------------------------------

fn distribution(
    avg: Option<ReportValue>,
    min: Option<f64>,
    max: Option<f64>,
    std: Option<f64>,
    count: Option<usize>,
    percentiles: &[(&str, f64)],
) -> ReportStats {
    ReportStats::Distribution(ReportDistributionStats {
        count,
        avg,
        min: min.map(ReportValue::Finite),
        max: max.map(ReportValue::Finite),
        std: std.map(ReportValue::Finite),
        sum: None,
        percentiles: percentiles
            .iter()
            .map(|(k, v)| (k.to_string(), ReportValue::Finite(*v)))
            .collect(),
    })
}

fn entry(metric_type: &'static str, stats: ReportStats) -> MetricEntry {
    MetricEntry {
        metric_type,
        unit: "ms".to_string(),
        group: "default",
        higher_is_better: false,
        series: vec![MetricSeries {
            labels: None,
            endpoint_url: None,
            stats,
            timeslices: Vec::new(),
        }],
    }
}

/// Build a synthetic native report exercising every stat shape.
fn sample_report() -> NativeReport {
    let mut report = NativeReport::new(
        &aiperf_core::model::metrics::AccumulatorSummary::new(),
        None,
    );
    report.aiperf_version = "9.9.9".to_string();
    report.summary.was_cancelled = false;

    let mut metrics = BTreeMap::new();
    metrics.insert(
        "request_latency".to_string(),
        entry(
            "distribution",
            distribution(
                Some(ReportValue::Finite(100.0)),
                Some(10.0),
                Some(200.0),
                Some(5.0),
                Some(3),
                &[("p50", 90.0), ("p90", 150.0), ("p99", 199.0)],
            ),
        ),
    );
    // A non-finite average is omitted while finite sibling stats remain.
    metrics.insert(
        "adj_request_latency".to_string(),
        entry(
            "distribution",
            distribution(
                Some(ReportValue::NonFinite(f64::NAN)),
                Some(1.0),
                None,
                None,
                None,
                &[],
            ),
        ),
    );
    metrics.insert(
        "request_count".to_string(),
        entry(
            "counter",
            ReportStats::Counter(ReportCounterStats {
                total: ReportValue::Finite(3.0),
                rate: Some(ReportValue::Finite(1.5)),
                rate_avg: None,
                rate_min: None,
                rate_max: None,
                rate_std: None,
            }),
        ),
    );
    metrics.insert(
        "error_request_count".to_string(),
        entry(
            "counter",
            ReportStats::Counter(ReportCounterStats {
                total: ReportValue::Finite(1.0),
                rate: None,
                rate_avg: None,
                rate_min: None,
                rate_max: None,
                rate_std: None,
            }),
        ),
    );
    // What the metrics engine derives for 3 successes + 1 error: the
    // authoritative completed count the synthetic MLflow key must follow.
    metrics.insert(
        "completed_request_count".to_string(),
        entry(
            "scalar",
            ReportStats::Scalar(ReportScalarStats {
                count: Some(1),
                value: ReportValue::Finite(4.0),
            }),
        ),
    );
    metrics.insert(
        "request_throughput".to_string(),
        entry(
            "scalar",
            ReportStats::Scalar(ReportScalarStats {
                count: Some(1),
                value: ReportValue::Finite(1.5),
            }),
        ),
    );
    report.metrics = metrics;
    report
}

fn sample_config(tracking_uri: &str) -> MlflowExportConfig {
    MlflowExportConfig {
        enabled: true,
        tracking_uri: Some(tracking_uri.to_string()),
        experiment: Some("aiperf".to_string()),
        run_name: Some("my-run".to_string()),
        parent_run_id: None,
        tags: BTreeMap::from([("team".to_string(), "perf".to_string())]),
        artifact_globs: Vec::new(),
        benchmark_id: Some("abcdef1234567".to_string()),
        aiperf_version: None,
        params: BTreeMap::from([
            ("endpoint.type".to_string(), "chat".to_string()),
            ("endpoint.models".to_string(), "m".to_string()),
            ("timing.mode".to_string(), "concurrency".to_string()),
        ]),
        total_expected_requests: Some(4.0),
        export_timeout_seconds: Some(10),
    }
}

// --- payload parity tests --------------------------------------------------

#[test]
fn metric_payload_key_scheme_matches_python() {
    // Averages use the bare metric tag; other stats use `tag.stat`.
    let report = sample_report();
    let cfg = sample_config("http://unused");
    let payload = build_metric_payload(&report, &cfg).expect("metric payload builds");

    // Distribution: bare tag == avg, plus each present stat suffixed.
    assert_eq!(payload.get("request_latency"), Some(&100.0));
    assert_eq!(payload.get("request_latency.min"), Some(&10.0));
    assert_eq!(payload.get("request_latency.max"), Some(&200.0));
    assert_eq!(payload.get("request_latency.std"), Some(&5.0));
    assert_eq!(payload.get("request_latency.count"), Some(&3.0));
    assert_eq!(payload.get("request_latency.p50"), Some(&90.0));
    assert_eq!(payload.get("request_latency.p90"), Some(&150.0));
    assert_eq!(payload.get("request_latency.p99"), Some(&199.0));

    // Non-finite avg is skipped; its finite tail survives.
    assert!(!payload.contains_key("adj_request_latency"));
    assert_eq!(payload.get("adj_request_latency.min"), Some(&1.0));

    // Counter total -> bare tag; rate is NOT a `_STAT_FIELDS` member and is never keyed.
    assert_eq!(payload.get("request_count"), Some(&3.0));
    assert!(!payload.contains_key("request_count.rate"));
    assert_eq!(payload.get("error_request_count"), Some(&1.0));

    // Scalar value -> bare tag.
    assert_eq!(payload.get("request_throughput"), Some(&1.5));
    assert_eq!(payload.get("completed_request_count"), Some(&4.0));

    // Synthetic completed-request metric: 3 successes + 1 error = 4, sourced
    // from the authoritative `completed_request_count` — never the
    // success-only `request_count` (3.0).
    assert_eq!(payload.get("aiperf.completed_requests"), Some(&4.0));
    assert_eq!(payload.get("aiperf.total_expected_requests"), Some(&4.0));
}

/// The oracle's `_STAT_FIELDS` keep count/sum for the prefix-cache
/// ratio (total blocks / hit blocks); the native projection must carry them
/// through (`flatten_report_stats`) rather than logging only the bare avg.
#[test]
fn prefix_cache_ratio_keeps_count_and_sum() {
    let report = report_with(vec![(
        "theoretical_prefix_cache_hit",
        entry(
            "ratio",
            ReportStats::Ratio(ReportRatioStats {
                count: 40,
                sum: 30,
                avg: ReportValue::Finite(75.0),
                current: ReportValue::Finite(75.0),
            }),
        ),
    )]);
    let cfg = sample_config("http://unused");
    let payload = build_metric_payload(&report, &cfg).expect("metric payload builds");
    assert_eq!(payload.get("theoretical_prefix_cache_hit"), Some(&75.0));
    // The oracle logs the integer block counts alongside the percentage.
    assert_eq!(
        payload.get("theoretical_prefix_cache_hit.count"),
        Some(&40.0)
    );
    assert_eq!(payload.get("theoretical_prefix_cache_hit.sum"), Some(&30.0));
    // `current` stays internal (`STAT_KEYS` drops it in the oracle's JSON).
    assert!(!payload.contains_key("theoretical_prefix_cache_hit.current"));
}

/// The oracle's `MLflowDataExporter._build_metric_payload` iterates
/// `ProfileResults.records`, into which `AccuracySummary.to_metric_results()`
/// injects the `accuracy.*` rows from a dedicated channel. The native builder
/// reads the same rows from the same owner, so they reach MLflow under the
/// oracle's `{tag}.count` / `{tag}.sum` key scheme with no `system/` namespace
/// (accuracy tags are not allowlisted diagnostics).
///
/// The rows must not come from the report's metric map: `accuracy.unparsed`
/// carries a retired, producer-less `INTERNAL` catalog row, and the oracle
/// emits it anyway.
#[test]
fn accuracy_rows_reach_the_mlflow_payload() {
    let report = accuracy_report();
    let payload = build_metric_payload(&report, &sample_config("http://unused"))
        .expect("metric payload builds");

    // The oracle's `_STAT_FIELDS` loop publishes `count` and `sum`; the
    // accuracy `MetricResult` has no `avg`, so no bare tag is published.
    for tag in [
        "accuracy.overall",
        "accuracy.task.Algebra",
        "accuracy.task.Sailing",
        "accuracy.unparsed",
        "accuracy.unparsed.task.Algebra",
        "accuracy.unparsed.task.Sailing",
    ] {
        assert!(
            !payload.contains_key(tag),
            "{tag} has no avg, so no bare tag may be published"
        );
        assert!(payload.contains_key(&format!("{tag}.count")), "{tag}.count");
        assert!(payload.contains_key(&format!("{tag}.sum")), "{tag}.sum");
    }
    assert_eq!(payload.get("accuracy.overall.count"), Some(&2.0));
    assert_eq!(payload.get("accuracy.overall.sum"), Some(&2.0));
    assert_eq!(payload.get("accuracy.task.Sailing.count"), Some(&2.0));
    assert_eq!(payload.get("accuracy.task.Sailing.sum"), Some(&1.0));
    assert_eq!(payload.get("accuracy.unparsed.sum"), Some(&0.0));
    assert!(
        !payload.keys().any(|key| key.starts_with("system/accuracy")),
        "accuracy tags are not allowlisted diagnostics"
    );
}

#[test]
fn all_zero_accuracy_retains_overall_count_and_sum_in_mlflow() {
    let mut report = accuracy_report();
    let summary = &mut report.accuracy.as_mut().unwrap().summary;
    summary.overall = Default::default();
    for rollup in summary.per_task.values_mut() {
        *rollup = Default::default();
    }

    let payload = build_metric_payload(&report, &sample_config("http://unused"))
        .expect("metric payload builds");
    for tag in [
        "accuracy.overall",
        "accuracy.task.Algebra",
        "accuracy.task.Sailing",
        "accuracy.unparsed",
        "accuracy.unparsed.task.Algebra",
        "accuracy.unparsed.task.Sailing",
    ] {
        assert_eq!(payload.get(&format!("{tag}.count")), Some(&0.0));
        assert_eq!(payload.get(&format!("{tag}.sum")), Some(&0.0));
        assert!(
            !payload.contains_key(tag),
            "{tag} must not invent a zero accuracy rate"
        );
    }
}

/// A report carrying an accuracy analysis and no metric-map accuracy rows, so
/// the payload can only get them from the dedicated channel.
fn accuracy_report() -> NativeReport {
    use aiperf_core::model::report::accuracy_output::{
        AccuracyAnalysis, AccuracyRollup, AccuracySummary, TaskId,
    };

    let rollup = |n: usize, correct: usize, unparsed: usize| AccuracyRollup {
        n,
        correct_count: correct,
        unparsed_count: unparsed,
        ..AccuracyRollup::default()
    };
    let mut report = report_with(Vec::new());
    report.accuracy = Some(AccuracyAnalysis {
        summary: AccuracySummary {
            overall: rollup(2, 2, 0),
            per_task: BTreeMap::from([
                (TaskId::new("Algebra"), rollup(3, 3, 0)),
                (TaskId::new("Sailing"), rollup(2, 1, 1)),
            ]),
        },
        accuracy_at_load: None,
        correct_answers_per_kwh: None,
    });
    report
}

// --- system/ namespace grouping (upstream 31a80897) --------------------------

fn scalar_entry(value: f64) -> MetricEntry {
    entry(
        "scalar",
        ReportStats::Scalar(ReportScalarStats {
            count: Some(1),
            value: ReportValue::Finite(value),
        }),
    )
}

/// A scalar entry with the oracle energy-analyzer's construction:
/// `count=None`, so no `{tag}.count` key may be published.
fn energy_scalar_entry(value: f64) -> MetricEntry {
    entry(
        "scalar",
        ReportStats::Scalar(ReportScalarStats {
            count: None,
            value: ReportValue::Finite(value),
        }),
    )
}

/// Report carrying exactly the given metrics and no `completed_request_count`,
/// so the synthetic completed-request key is the genuinely-empty-phase `0.0`.
fn report_with(metrics: Vec<(&str, MetricEntry)>) -> NativeReport {
    let mut report = NativeReport::new(
        &aiperf_core::model::metrics::AccumulatorSummary::new(),
        None,
    );
    report.metrics = metrics
        .into_iter()
        .map(|(name, metric)| (name.to_string(), metric))
        .collect();
    report
}

#[test]
fn metric_payload_groups_only_allowlisted_diagnostics_under_system_namespace() {
    // Port of upstream's parametrized prefix table: classified diagnostics map
    // to `system/<tag>`; primary, timestamp, and custom names — including
    // names that merely share a prefix with an allowlisted family — are
    // unchanged, and an already-prefixed name is left alone.
    let cases: &[(&str, &str)] = &[
        ("http_req_waiting", "system/http_req_waiting"),
        (
            "http_req_connection_reused",
            "system/http_req_connection_reused",
        ),
        ("credit_drop_latency", "system/credit_drop_latency"),
        ("inter_chunk_latency", "system/inter_chunk_latency"),
        ("error_isl", "system/error_isl"),
        ("total_error_isl", "system/total_error_isl"),
        ("num_images", "system/num_images"),
        ("video_peak_memory", "system/video_peak_memory"),
        (
            "usage_prompt_cache_read_tokens",
            "system/usage_prompt_cache_read_tokens",
        ),
        (
            "total_usage_completion_tokens",
            "system/total_usage_completion_tokens",
        ),
        (
            "overall_usage_prompt_cache_read_pct",
            "system/overall_usage_prompt_cache_read_pct",
        ),
        (
            "usage_prompt_tokens_diff_pct",
            "system/usage_prompt_tokens_diff_pct",
        ),
        ("requested_osl", "system/requested_osl"),
        ("osl_mismatch_count", "system/osl_mismatch_count"),
        (
            "osl_mismatch_full_length_count",
            "system/osl_mismatch_full_length_count",
        ),
        ("nvidia_total_gpu_power", "system/nvidia_total_gpu_power"),
        ("amd_energy_per_user", "system/amd_energy_per_user"),
        (
            "nvidia_energy_delay_product",
            "system/nvidia_energy_delay_product",
        ),
        ("amd_goodput_per_watt", "system/amd_goodput_per_watt"),
        ("time_to_first_token", "time_to_first_token"),
        ("request_throughput", "request_throughput"),
        ("error_request_count", "error_request_count"),
        ("benchmark_duration", "benchmark_duration"),
        ("min_request_timestamp", "min_request_timestamp"),
        ("max_response_timestamp", "max_response_timestamp"),
        ("accuracy.correct", "accuracy.correct"),
        ("video_inference_time", "video_inference_time"),
        ("custom_latency", "custom_latency"),
        ("http_req_custom", "http_req_custom"),
        ("usage_custom", "usage_custom"),
        ("nvidia_custom_power", "nvidia_custom_power"),
        ("system/http_req_waiting", "system/http_req_waiting"),
    ];
    for (tag, expected_key) in cases {
        let report = report_with(vec![(tag, scalar_entry(2.5))]);
        let payload = build_metric_payload(&report, &sample_config("http://unused"))
            .expect("metric payload builds");
        // A scalar MetricResult lowers through the oracle's scalar branch
        // (avg, count=1), so MLflow publishes the bare tag and `{tag}.count`.
        let expected = BTreeMap::from([
            (expected_key.to_string(), 2.5),
            (format!("{expected_key}.count"), 1.0),
            ("aiperf.completed_requests".to_string(), 0.0),
            ("aiperf.total_expected_requests".to_string(), 4.0),
        ]);
        assert_eq!(payload, expected, "tag {tag}");
    }
}

#[test]
fn metric_payload_full_export_matches_python_namespacing() {
    // Port of upstream's full-export map: the allowlisted diagnostic's avg,
    // p95, count, and sum all land under `system/` with the usual suffixes,
    // while the primary latency stays bare. Upstream additionally asserts the
    // records are unchanged; here the report is borrowed immutably, so that is
    // structural rather than asserted.
    let report = report_with(vec![
        (
            "http_req_waiting",
            entry(
                "histogram",
                ReportStats::Histogram(ReportHistogramStats {
                    count: 2,
                    sum: ReportValue::Finite(5.0),
                    avg: Some(ReportValue::Finite(2.5)),
                    count_rate: None,
                    sum_rate: None,
                    percentiles: BTreeMap::from([("p95".to_string(), ReportValue::Finite(4.0))]),
                    buckets: BTreeMap::new(),
                }),
            ),
        ),
        ("time_to_first_token", scalar_entry(12.0)),
        ("usage_completion_tokens", scalar_entry(3.0)),
        ("amd_total_gpu_energy", energy_scalar_entry(9.0)),
    ]);
    let payload = build_metric_payload(&report, &sample_config("http://unused"))
        .expect("metric payload builds");
    // Computed scalar entries lower through the oracle's scalar branch, so
    // each publishes `{tag}.count = 1`; the GPU-telemetry energy
    // entry carries the oracle energy analyzer's `count=None`, so NO
    // `.count` key is published for it.
    let expected = BTreeMap::from([
        ("system/http_req_waiting".to_string(), 2.5),
        ("system/http_req_waiting.p95".to_string(), 4.0),
        ("system/http_req_waiting.count".to_string(), 2.0),
        ("system/http_req_waiting.sum".to_string(), 5.0),
        ("time_to_first_token".to_string(), 12.0),
        ("time_to_first_token.count".to_string(), 1.0),
        ("system/usage_completion_tokens".to_string(), 3.0),
        ("system/usage_completion_tokens.count".to_string(), 1.0),
        ("system/amd_total_gpu_energy".to_string(), 9.0),
        ("aiperf.completed_requests".to_string(), 0.0),
        ("aiperf.total_expected_requests".to_string(), 4.0),
    ]);
    assert_eq!(payload, expected);
}

#[test]
fn metric_payload_rejects_normalized_key_collisions_in_either_source_order() {
    // The report map is a sorted BTreeMap, so "http_req_waiting" iterates
    // before "system/http_req_waiting" (the generated key is inserted first),
    // while "system/usage_prompt_tokens" iterates before
    // "usage_prompt_tokens" (the pre-prefixed custom key is inserted first).
    // Both orders must fail with the key and both sources named.
    for (bare, prefixed) in [
        ("http_req_waiting", "system/http_req_waiting"),
        ("usage_prompt_tokens", "system/usage_prompt_tokens"),
    ] {
        for field in ["avg", "p95"] {
            // Stat shapes carrying exactly one field, so exactly one key
            // collides: a bare-key avg or a `.p95` percentile.
            let stats = || {
                if field == "avg" {
                    ReportStats::Scalar(ReportScalarStats {
                        count: Some(1),
                        value: ReportValue::Finite(2.5),
                    })
                } else {
                    distribution(None, None, None, None, None, &[("p95", 4.0)])
                }
            };
            let report = report_with(vec![
                (bare, entry("scalar", stats())),
                (prefixed, entry("scalar", stats())),
            ]);
            let error = build_metric_payload(&report, &sample_config("http://unused"))
                .expect_err("normalized duplicate keys must fail");
            let message = format!("{error:#}");
            let suffix = if field == "avg" { "" } else { ".p95" };
            let expected_key = format!("system/{bare}{suffix}");
            assert!(
                message.contains(&format!("Duplicate MLflow metric key '{expected_key}'")),
                "message must name the colliding key: {message}"
            );
            assert!(
                message.contains(&format!("'{bare}.{field}'"))
                    && message.contains(&format!("'{prefixed}.{field}'")),
                "message must name both sources: {message}"
            );
        }
    }
}

#[test]
fn metric_payload_rejects_bookkeeping_key_collisions() {
    // A report metric named exactly `aiperf.completed_requests` collides with
    // the always-emitted reserved bookkeeping key.
    let report = report_with(vec![("aiperf.completed_requests", scalar_entry(42.0))]);
    let error = build_metric_payload(&report, &sample_config("http://unused"))
        .expect_err("bookkeeping collision must fail");
    let message = format!("{error:#}");
    assert!(
        message.contains("Duplicate MLflow metric key 'aiperf.completed_requests'")
            && message.contains("'benchmark bookkeeping'")
            && message.contains("'aiperf.completed_requests.avg'"),
        "message must name the key and both sources: {message}"
    );

    // `aiperf.total_expected_requests` collides when the configured total
    // reserves the key.
    let report = report_with(vec![("aiperf.total_expected_requests", scalar_entry(42.0))]);
    let error = build_metric_payload(&report, &sample_config("http://unused"))
        .expect_err("bookkeeping collision must fail");
    let message = format!("{error:#}");
    assert!(
        message.contains("Duplicate MLflow metric key 'aiperf.total_expected_requests'"),
        "message must name the colliding key: {message}"
    );
}

#[test]
fn metric_payload_allows_a_record_to_use_an_absent_bookkeeping_key() {
    // With no configured total, `aiperf.total_expected_requests` is never
    // reserved and a record may use the key itself (upstream parity).
    let mut cfg = sample_config("http://unused");
    cfg.total_expected_requests = None;
    let report = report_with(vec![("aiperf.total_expected_requests", scalar_entry(42.0))]);
    let payload = build_metric_payload(&report, &cfg).expect("metric payload builds");
    // The scalar record entry publishes its trivial `.count` too.
    let expected = BTreeMap::from([
        ("aiperf.completed_requests".to_string(), 0.0),
        ("aiperf.total_expected_requests".to_string(), 42.0),
        ("aiperf.total_expected_requests.count".to_string(), 1.0),
    ]);
    assert_eq!(payload, expected);
}

#[test]
fn system_namespace_allowlist_is_grounded_in_the_native_catalog() {
    // The allowlist is the upstream 78-tag set plus
    // `osl_mismatch_full_length_count`, expressed as catalog ids, so a
    // catalog rename is a compile error here; no entry is already namespaced.
    assert_eq!(SYSTEM_METRIC_TAGS.len(), 79);
    let mut seen = std::collections::BTreeSet::new();
    for id in SYSTEM_METRIC_TAGS {
        assert!(seen.insert(id), "duplicate allowlist entry: {id}");
        assert!(
            !id.as_str().starts_with("system/"),
            "allowlist entry must be a bare tag: {id}"
        );
    }
    // Primary metrics, timestamps, and the unprefixed vendor-generic
    // energy/efficiency family are never classified as diagnostics.
    for name in [
        "request_latency",
        "time_to_first_token",
        "request_throughput",
        "error_request_count",
        "completed_request_count",
        "benchmark_duration",
        "min_request_timestamp",
        "max_response_timestamp",
        "accuracy.correct",
        "video_inference_time",
        "total_gpu_power",
        "total_gpu_energy",
        "output_tokens_per_joule",
        "energy_per_user",
        "average_gpu_power",
        "energy_delay_product",
        "performance_per_watt",
        "output_tps_per_watt",
        "goodput_per_watt",
        "energy_per_total_token",
        "energy_per_output_token",
        "energy_per_request",
    ] {
        let id = MetricTagId::resolve(name).expect("native catalog tag");
        assert!(
            !SYSTEM_METRIC_TAGS.contains(&id),
            "{name} must stay outside the system/ namespace"
        );
    }
}

#[test]
fn system_namespace_allowlist_matches_the_oracle_set_verbatim() {
    // Golden vector transcribed from the pinned oracle's
    // `MLflowDataExporter._SYSTEM_METRIC_TAGS` (ai-dynamo/aiperf
    // 62510dc2b2d86a2d7a07be1a4eacdefb03369f89), plus
    // `osl_mismatch_full_length_count`, which the current Python exporter
    // groups with the other OSL diagnostics. The count pin above proves
    // cardinality; this set-equality pin proves the membership — the
    // metric-naming parity claim for the `system/` grouping. The native side
    // resolves through `MetricTagId`, so a catalog rename still fails to
    // compile rather than silently drifting.
    const ORACLE_SYSTEM_TAGS: &[&str] = &[
        "amd_average_gpu_power",
        "amd_energy_delay_product",
        "amd_energy_per_output_token",
        "amd_energy_per_request",
        "amd_energy_per_total_token",
        "amd_energy_per_user",
        "amd_goodput_per_watt",
        "amd_output_tokens_per_joule",
        "amd_output_tps_per_watt",
        "amd_performance_per_watt",
        "amd_total_gpu_energy",
        "amd_total_gpu_power",
        "credit_drop_latency",
        "error_isl",
        "http_req_blocked",
        "http_req_chunks_received",
        "http_req_chunks_sent",
        "http_req_connecting",
        "http_req_connection_overhead",
        "http_req_connection_reused",
        "http_req_data_received",
        "http_req_data_sent",
        "http_req_dns_lookup",
        "http_req_duration",
        "http_req_receiving",
        "http_req_sending",
        "http_req_total",
        "http_req_waiting",
        "inter_chunk_latency",
        "num_images",
        "nvidia_average_gpu_power",
        "nvidia_energy_delay_product",
        "nvidia_energy_per_output_token",
        "nvidia_energy_per_request",
        "nvidia_energy_per_total_token",
        "nvidia_energy_per_user",
        "nvidia_goodput_per_watt",
        "nvidia_output_tokens_per_joule",
        "nvidia_output_tps_per_watt",
        "nvidia_performance_per_watt",
        "nvidia_total_gpu_energy",
        "nvidia_total_gpu_power",
        "osl_mismatch_count",
        "osl_mismatch_diff_pct",
        "osl_mismatch_full_length_count",
        "overall_usage_prompt_cache_read_pct",
        "requested_osl",
        "total_error_isl",
        "total_usage_accepted_prediction_tokens",
        "total_usage_completion_audio_tokens",
        "total_usage_completion_tokens",
        "total_usage_prompt_audio_seconds",
        "total_usage_prompt_audio_tokens",
        "total_usage_prompt_cache_miss_tokens",
        "total_usage_prompt_cache_read_tokens",
        "total_usage_prompt_cache_write_tokens",
        "total_usage_prompt_tokens",
        "total_usage_reasoning_tokens",
        "total_usage_rejected_prediction_tokens",
        "total_usage_tool_use_prompt_tokens",
        "total_usage_total_tokens",
        "usage_accepted_prediction_tokens",
        "usage_completion_audio_tokens",
        "usage_completion_tokens",
        "usage_completion_tokens_diff_pct",
        "usage_discrepancy_count",
        "usage_prompt_audio_seconds",
        "usage_prompt_audio_tokens",
        "usage_prompt_cache_miss_tokens",
        "usage_prompt_cache_read_tokens",
        "usage_prompt_cache_write_tokens",
        "usage_prompt_tokens",
        "usage_prompt_tokens_diff_pct",
        "usage_reasoning_tokens",
        "usage_reasoning_tokens_diff_pct",
        "usage_rejected_prediction_tokens",
        "usage_tool_use_prompt_tokens",
        "usage_total_tokens",
        "video_peak_memory",
    ];
    assert_eq!(
        ORACLE_SYSTEM_TAGS.len(),
        78,
        "oracle golden transcription must hold all 79 tags"
    );
    let native: std::collections::BTreeSet<&str> =
        SYSTEM_METRIC_TAGS.iter().map(|id| id.as_str()).collect();
    let oracle: std::collections::BTreeSet<&str> = ORACLE_SYSTEM_TAGS.iter().copied().collect();
    let missing: Vec<_> = oracle.difference(&native).collect();
    let extra: Vec<_> = native.difference(&oracle).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "system/ allowlist drifted from the oracle: missing {missing:?}, extra {extra:?}"
    );
}

/// Executed-oracle golden: the pinned oracle's pure payload builders
/// (`MLflowDataExporter._build_metric_payload` / `_build_tag_payload` /
/// `resolve_artifact_path` / `uploaded_artifact_names` and module constants)
/// were run on fixed synthetic inputs and their JSON output committed as a
/// fixture (oracle pin 62510dc2b2d86a2d7a07be1a4eacdefb03369f89). This test re-derives each
/// surface natively on the same inputs so the Python-vs-Rust comparison is
/// executed, not source-inferred.
#[test]
fn oracle_surface_fixture_matches_native_payloads() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/export_mlflow/fixtures/mlflow_oracle_surface_62510dc2b.json"
    ))
    .expect("oracle surface fixture parses");

    // Metric keys for the probe's synthetic records. The oracle emits a
    // non-finite avg (`nan_metric`: NaN in the fixture); native omits
    // non-finite stats — the recorded tightening — so the oracle's key set has
    // exactly one extra key. The probe drove `aiperf.completed_requests` from
    // `results.completed` directly; native sources it from the
    // `completed_request_count` metric, which then also exports its
    // own bare key — the single native-only key here.
    let report = report_with(vec![
        (
            "completed_request_count",
            entry(
                "scalar",
                ReportStats::Scalar(ReportScalarStats {
                    count: None,
                    value: ReportValue::Finite(3.0),
                }),
            ),
        ),
        (
            "request_latency",
            entry(
                "distribution",
                distribution(
                    Some(ReportValue::Finite(10.0)),
                    Some(1.0),
                    Some(20.0),
                    Some(2.0),
                    Some(4),
                    &[("p50", 9.0), ("p99", 19.0)],
                ),
            ),
        ),
        (
            "http_req_waiting",
            entry(
                "distribution",
                distribution(
                    Some(ReportValue::Finite(1.5)),
                    None,
                    None,
                    None,
                    None,
                    &[("p99", 3.0)],
                ),
            ),
        ),
        (
            "nan_metric",
            entry(
                "distribution",
                distribution(
                    Some(ReportValue::NonFinite(f64::NAN)),
                    None,
                    None,
                    None,
                    Some(2),
                    &[],
                ),
            ),
        ),
    ]);
    let mut cfg = sample_config("http://unused");
    cfg.total_expected_requests = Some(5.0);
    let payload = build_metric_payload(&report, &cfg).expect("metric payload builds");
    let oracle_metrics = fixture["metric_payload"].as_object().unwrap();
    for (key, value) in &payload {
        if key == "completed_request_count" {
            continue; // native-only sourcing artifact; see comment above
        }
        let oracle_value = oracle_metrics.get(key).and_then(serde_json::Value::as_f64);
        assert_eq!(
            Some(*value),
            oracle_value,
            "native key {key} diverges from the oracle payload"
        );
    }
    let native_keys: std::collections::BTreeSet<_> = payload.keys().collect();
    let oracle_keys: std::collections::BTreeSet<_> = oracle_metrics.keys().collect();
    let oracle_only: Vec<&str> = oracle_keys
        .difference(&native_keys)
        .map(|s| s.as_str())
        .collect();
    let native_only: Vec<&str> = native_keys
        .difference(&oracle_keys)
        .map(|s| s.as_str())
        .collect();
    assert_eq!(
        oracle_only,
        ["nan_metric"],
        "only the non-finite omission may diverge: {oracle_only:?}"
    );
    assert_eq!(
        native_only,
        ["completed_request_count"],
        "only the bookkeeping source metric may be native-only: {native_only:?}"
    );

    // The duplicate-key export error is string-identical to the oracle's.
    let dup_report = report_with(vec![
        ("http_req_waiting", scalar_entry(1.0)),
        ("system/http_req_waiting", scalar_entry(2.0)),
    ]);
    let error = build_metric_payload(&dup_report, &sample_config("http://unused"))
        .expect_err("duplicate key must fail");
    assert_eq!(
        format!("{error:#}"),
        fixture["duplicate_key_error"].as_str().unwrap()
    );

    // Artifact destinations: both sides resolve a destination DIRECTORY per
    // file (the upload call appends the basename); they must agree exactly.
    let destinations = fixture["artifact_destinations"].as_object().unwrap();
    for (relative, oracle_dir) in destinations {
        let relative = std::path::Path::new(relative);
        let native = resolve_artifact_path(relative);
        assert_eq!(
            native,
            oracle_dir.as_str().unwrap(),
            "destination mismatch for {relative:?}"
        );
    }

    // The metadata name-space difference, pinned: the oracle records
    // source-relative names (and a bare mlflow_export.json); native records
    // destination paths (asserted in the export-plan tests).
    let oracle_names: Vec<&str> = fixture["uploaded_artifact_names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(oracle_names.contains(&"sub/x.csv"));
    assert!(!oracle_names.contains(&"exports/sub/x.csv"));
    assert_eq!(
        fixture["metadata_file_appended_as"].as_str().unwrap(),
        "mlflow_export.json"
    );

    // Tag payload: identical for the same inputs, including user-override of
    // the built-in version tag and the lowercase cancellation bool.
    let report = report_with(vec![]);
    let mut cfg = sample_config("http://unused");
    cfg.benchmark_id = Some("bench-123".to_string());
    cfg.tags = BTreeMap::from([
        ("owner".to_string(), "ci".to_string()),
        ("aiperf.version".to_string(), "user-override".to_string()),
    ]);
    let native_tags = build_tag_payload(&report, &cfg);
    let oracle_tags: BTreeMap<String, String> =
        serde_json::from_value(fixture["tags"].clone()).unwrap();
    assert_eq!(native_tags, oracle_tags);

    // Constants: stat fields, plot suffixes, and the default artifact globs
    // (the oracle's ten; native adds root *.tsv — the recorded divergence).
    let stat_fields: Vec<&str> = fixture["stat_fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let mut expected_stats = vec!["avg", "min", "max", "std", "sum", "count"];
    expected_stats.extend(PERCENTILE_STAT_KEYS);
    expected_stats.sort_unstable();
    let mut oracle_stats = stat_fields.clone();
    oracle_stats.sort_unstable();
    assert_eq!(oracle_stats, expected_stats);

    let plot_suffixes: Vec<&str> = fixture["plot_suffixes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let mut native_suffixes: Vec<String> = PLOT_SUFFIXES.iter().map(|s| format!(".{s}")).collect();
    native_suffixes.sort_unstable();
    assert_eq!(
        plot_suffixes, native_suffixes,
        "plot suffix sets must match"
    );

    let default_globs: Vec<&str> = fixture["default_artifact_globs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let native_globs = resolved_globs(&sample_config("http://unused"));
    assert_eq!(default_globs.len() + 1, native_globs.len());
    assert!(native_globs.contains(&"*.tsv".to_string()));
    for glob in &default_globs {
        assert!(
            native_globs.contains(&glob.to_string()),
            "oracle default glob {glob} missing natively"
        );
    }
}

#[test]
fn export_plan_build_propagates_metric_key_collisions() {
    // The failure surfaces from `ExportPlan::build` — and thus from
    // `Exporter::export` under the Advisory failure policy — not only from
    // the payload helper.
    let report = report_with(vec![
        ("http_req_waiting", scalar_entry(2.5)),
        ("system/http_req_waiting", scalar_entry(3.5)),
    ]);
    let error = ExportPlan::build(
        &report,
        Path::new("unused-artifacts"),
        &sample_config("http://unused"),
    )
    .err()
    .expect("collision propagates out of ExportPlan::build");
    assert!(format!("{error:#}").contains("Duplicate MLflow metric key 'system/http_req_waiting'"));
}

#[test]
fn completed_requests_counts_an_error_only_phase() {
    // 0 successes + 3 errors: the derived `completed_request_count` is 3 and
    // must be exported as-is even though `request_count` is absent.
    let mut report = sample_report();
    report.metrics.remove("request_count");
    report.metrics.insert(
        "error_request_count".to_string(),
        entry(
            "counter",
            ReportStats::Counter(ReportCounterStats {
                total: ReportValue::Finite(3.0),
                rate: None,
                rate_avg: None,
                rate_min: None,
                rate_max: None,
                rate_std: None,
            }),
        ),
    );
    report.metrics.insert(
        "completed_request_count".to_string(),
        entry(
            "scalar",
            ReportStats::Scalar(ReportScalarStats {
                count: Some(1),
                value: ReportValue::Finite(3.0),
            }),
        ),
    );

    let payload = build_metric_payload(&report, &sample_config("http://unused"))
        .expect("metric payload builds");

    assert_eq!(payload.get("aiperf.completed_requests"), Some(&3.0));
}

#[test]
fn completed_requests_is_zero_only_for_a_genuinely_empty_phase() {
    // The metrics engine marks `completed_request_count` Absent only when the
    // phase processed no requests at all, and the report drops Absent metrics
    // — so a missing key is exactly the genuinely-empty case, exported as an
    // explicit `0.0` (Python's `ProfileResults.completed` field is likewise
    // always present). The key must never be silently absent from the payload.
    let mut report = sample_report();
    report.metrics.remove("request_count");
    report.metrics.remove("error_request_count");
    report.metrics.remove("completed_request_count");

    let payload = build_metric_payload(&report, &sample_config("http://unused"))
        .expect("metric payload builds");

    assert_eq!(payload.get("aiperf.completed_requests"), Some(&0.0));
}

#[test]
fn completed_requests_counts_partial_records_of_a_cancelled_run() {
    // A cancelled run's report carries the requests processed so far; the
    // exporter must publish that partial count rather than the planned total
    // or zero.
    let mut report = sample_report();
    report.summary.was_cancelled = true;
    report.metrics.insert(
        "completed_request_count".to_string(),
        entry(
            "scalar",
            ReportStats::Scalar(ReportScalarStats {
                count: Some(1),
                value: ReportValue::Finite(2.0),
            }),
        ),
    );

    let payload = build_metric_payload(&report, &sample_config("http://unused"))
        .expect("metric payload builds");

    assert_eq!(payload.get("aiperf.completed_requests"), Some(&2.0));
}

#[test]
fn completed_requests_never_reads_warmup_metrics() {
    // Warmup rows live in a separate report map; they must not inflate the
    // profiling-phase completed count.
    let mut report = sample_report();
    report.warmup_metrics = Some(BTreeMap::from([(
        "completed_request_count".to_string(),
        entry(
            "scalar",
            ReportStats::Scalar(ReportScalarStats {
                count: Some(1),
                value: ReportValue::Finite(99.0),
            }),
        ),
    )]));

    let payload = build_metric_payload(&report, &sample_config("http://unused"))
        .expect("metric payload builds");

    assert_eq!(payload.get("aiperf.completed_requests"), Some(&4.0));
}

#[test]
fn summary_series_selection_prefers_unique_unlabeled_aggregate() {
    let mut report = sample_report();
    report.metrics.insert(
        "mixed_series".to_string(),
        MetricEntry {
            metric_type: "scalar",
            unit: "ms".to_string(),
            group: "default",
            higher_is_better: false,
            series: vec![
                MetricSeries {
                    labels: Some(BTreeMap::from([("model".to_string(), "a".to_string())])),
                    endpoint_url: None,
                    stats: ReportStats::Scalar(ReportScalarStats {
                        count: Some(1),
                        value: ReportValue::Finite(1.0),
                    }),
                    timeslices: Vec::new(),
                },
                MetricSeries {
                    labels: None,
                    endpoint_url: None,
                    stats: ReportStats::Scalar(ReportScalarStats {
                        count: Some(1),
                        value: ReportValue::Finite(2.0),
                    }),
                    timeslices: Vec::new(),
                },
            ],
        },
    );

    let payload = build_metric_payload(&report, &sample_config("http://unused"))
        .expect("metric payload builds");

    assert_eq!(payload.get("mixed_series"), Some(&2.0));
}

#[test]
fn summary_series_selection_skips_missing_or_ambiguous_aggregates() {
    let mut report = sample_report();
    let scalar = |value: &str| MetricSeries {
        labels: Some(BTreeMap::from([("model".to_string(), value.to_string())])),
        endpoint_url: None,
        stats: ReportStats::Scalar(ReportScalarStats {
            count: Some(1),
            value: ReportValue::Finite(1.0),
        }),
        timeslices: Vec::new(),
    };
    report.metrics.insert(
        "labeled_only".to_string(),
        MetricEntry {
            metric_type: "scalar",
            unit: "ms".to_string(),
            group: "default",
            higher_is_better: false,
            series: vec![scalar("a"), scalar("b")],
        },
    );
    report.metrics.insert(
        "ambiguous".to_string(),
        MetricEntry {
            metric_type: "scalar",
            unit: "ms".to_string(),
            group: "default",
            higher_is_better: false,
            series: vec![
                MetricSeries {
                    labels: None,
                    endpoint_url: None,
                    stats: ReportStats::Scalar(ReportScalarStats {
                        count: Some(1),
                        value: ReportValue::Finite(1.0),
                    }),
                    timeslices: Vec::new(),
                },
                MetricSeries {
                    labels: None,
                    endpoint_url: None,
                    stats: ReportStats::Scalar(ReportScalarStats {
                        count: Some(1),
                        value: ReportValue::Finite(2.0),
                    }),
                    timeslices: Vec::new(),
                },
            ],
        },
    );
    report.metrics.insert(
        "sole_labeled".to_string(),
        MetricEntry {
            metric_type: "scalar",
            unit: "ms".to_string(),
            group: "default",
            higher_is_better: false,
            series: vec![scalar("only")],
        },
    );

    let payload = build_metric_payload(&report, &sample_config("http://unused"))
        .expect("metric payload builds");

    assert!(!payload.contains_key("labeled_only"));
    assert!(!payload.contains_key("ambiguous"));
    assert_eq!(payload.get("sole_labeled"), Some(&1.0));
}

#[test]
fn tag_payload_matches_python() {
    // System tags precede user tags.
    let report = sample_report();
    let cfg = sample_config("http://unused");
    let tags = build_tag_payload(&report, &cfg);
    assert_eq!(tags.get("aiperf.version"), Some(&"9.9.9".to_string()));
    assert_eq!(tags.get("aiperf.was_cancelled"), Some(&"false".to_string()));
    assert_eq!(tags.get("benchmark_id"), Some(&"abcdef1234567".to_string()));
    assert_eq!(tags.get("team"), Some(&"perf".to_string()));
}

#[test]
fn run_name_prefers_cli_then_benchmark_then_epoch() {
    // Run-name precedence is explicit name, benchmark prefix, then epoch.
    let mut cfg = sample_config("http://unused");
    assert_eq!(resolve_run_name(&cfg), "my-run");
    cfg.run_name = None;
    assert_eq!(resolve_run_name(&cfg), "aiperf-abcdef12");
    cfg.benchmark_id = None;
    assert!(resolve_run_name(&cfg).starts_with("aiperf-"));
}

#[test]
fn glob_matcher_handles_defaults() {
    assert!(glob_match("*.json", "profile_export.json"));
    assert!(!glob_match("*.json", "sub/profile_export.json"));
    assert!(glob_match("**/*.png", "plots/a/b.png"));
    assert!(glob_match("**/*.png", "b.png"));
    assert!(glob_match("*_timeslices.*", "latency_timeslices.csv"));
    assert!(!glob_match("*.csv", "a.json"));
}

const FAILURE_TSV_HEADER: &[u8] = b"adapter\ttask_id\tclassification\tcause\n";
const FAILURE_TSV_ROWS: &[u8] =
    b"adapter\ttask_id\tclassification\tcause\nrecorded\ttask-1\tfailed\trequest_error\n";

fn artifact_selection_fixture() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("nested")).unwrap();
    std::fs::create_dir(dir.path().join("plots")).unwrap();
    for (name, bytes) in [
        ("failures.tsv", FAILURE_TSV_ROWS),
        ("custom_failures.tsv", FAILURE_TSV_HEADER),
        ("profile_export.json", b"{}".as_slice()),
        ("profile_export.csv", b"metric,value\n".as_slice()),
        ("nested/custom_failures.tsv", FAILURE_TSV_ROWS),
        ("custom_failures.txt", FAILURE_TSV_HEADER),
        ("notes.txt", b"not an artifact".as_slice()),
        ("plots/latency.png", b"plot fixture".as_slice()),
        ("mlflow_export.json", b"stale metadata".as_slice()),
    ] {
        std::fs::write(dir.path().join(name), bytes).unwrap();
    }
    dir
}

#[test]
fn artifact_selection_defaults_and_explicit_replacements() {
    let dir = artifact_selection_fixture();
    let mut cfg = sample_config("http://unused");
    let selected = collect_artifacts(dir.path(), &cfg);
    let names: Vec<_> = selected.iter().map(ResolvedArtifact::destination).collect();
    assert_eq!(
        names,
        [
            "exports/custom_failures.tsv",
            "exports/failures.tsv",
            "plots/latency.png",
            "exports/profile_export.csv",
            "exports/profile_export.json",
        ]
    );
    for (name, bytes) in [
        ("custom_failures.tsv", FAILURE_TSV_HEADER),
        ("failures.tsv", FAILURE_TSV_ROWS),
    ] {
        let artifact = selected.iter().find(|a| a.file_name == name).unwrap();
        assert_eq!(std::fs::read(&artifact.source).unwrap(), bytes);
    }

    for (globs, expected) in [
        (vec!["*.json"], vec!["exports/profile_export.json"]),
        (
            vec!["nested/custom_failures.tsv"],
            vec!["exports/nested/custom_failures.tsv"],
        ),
        (
            vec!["custom_failures.txt"],
            vec!["exports/custom_failures.txt"],
        ),
        (
            vec!["*.tsv", "failures.tsv", "custom_failures.tsv"],
            vec!["exports/custom_failures.tsv", "exports/failures.tsv"],
        ),
        (vec!["../outside.tsv"], vec![]),
        (vec!["mlflow_export.json"], vec![]),
    ] {
        cfg.artifact_globs = globs.iter().map(|s| s.to_string()).collect();
        let names: Vec<_> = collect_artifacts(dir.path(), &cfg)
            .iter()
            .map(ResolvedArtifact::destination)
            .collect();
        assert_eq!(names, expected, "replacement globs: {globs:?}");
    }
}

#[test]
fn artifact_selection_never_includes_reserved_selected_spool_scratch() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("nested")).unwrap();
    let private = ".aiperf_selected_outputs.00000000-0000-0000-0000-000000000001.tmp";
    for path in [
        dir.path().join(private),
        dir.path().join("nested").join(private),
    ] {
        std::fs::write(path, b"private provider text and indexes").unwrap();
    }
    std::fs::write(
        dir.path().join("outputs.json"),
        b"published selected document",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("ordinary.tmp"),
        b"authored ordinary artifact",
    )
    .unwrap();
    let mut cfg = sample_config("http://unused");
    for globs in [vec!["*", "**/*"], vec!["*.tmp", "**/*.tmp"], vec![private]] {
        cfg.artifact_globs = globs.into_iter().map(str::to_string).collect();
        let selected = collect_artifacts(dir.path(), &cfg);
        assert!(
            selected
                .iter()
                .all(|artifact| artifact.file_name != private)
        );
        if cfg
            .artifact_globs
            .iter()
            .any(|glob| glob == "*" || glob == "*.tmp")
        {
            assert!(
                selected
                    .iter()
                    .any(|artifact| artifact.file_name == "ordinary.tmp")
            );
        }
    }
    let selected = collect_artifacts(dir.path(), &sample_config("http://unused"));
    assert_eq!(
        selected
            .iter()
            .map(|artifact| artifact.file_name.as_str())
            .collect::<Vec<_>>(),
        ["outputs.json"]
    );
}

#[test]
fn selected_scratch_exclusion_is_the_exact_reserved_leaf_pattern() {
    let dir = tempfile::tempdir().unwrap();
    let reserved = [
        ".aiperf_selected_outputs.reserved.tmp",
        ".aiperf_selected_outputs..tmp",
        ".aiperf_selected_outputs.tmp",
    ];
    let ordinary = [
        ".aiperf_selected_outputs",
        ".aiperf_selected_outputs_tmp",
        ".aiperf_selected_outputs.authored.TMP",
        ".aiperf_selected_outputs.authored.tmp.json",
        "aiperf_selected_outputs.authored.tmp",
        "ordinary.tmp",
    ];
    for name in reserved.iter().chain(&ordinary) {
        std::fs::write(dir.path().join(name), b"authored bytes").unwrap();
    }
    let parent = ".aiperf_selected_outputs.directory.tmp";
    std::fs::create_dir(dir.path().join(parent)).unwrap();
    std::fs::write(
        dir.path().join(parent).join("outputs.json"),
        b"published bytes",
    )
    .unwrap();
    let mut cfg = sample_config("http://unused");
    cfg.artifact_globs = vec!["**/*".into()];
    let selected = collect_artifacts(dir.path(), &cfg);
    let names = selected
        .iter()
        .map(|artifact| {
            artifact
                .source
                .strip_prefix(dir.path())
                .unwrap()
                .to_string_lossy()
                .replace(std::path::MAIN_SEPARATOR, "/")
        })
        .collect::<Vec<_>>();
    let mut expected = ordinary
        .iter()
        .map(|name| name.to_string())
        .collect::<Vec<_>>();
    expected.push(format!("{parent}/outputs.json"));
    expected.sort();
    assert_eq!(names, expected);
    for name in reserved {
        assert_eq!(
            std::fs::read(dir.path().join(name)).unwrap(),
            b"authored bytes"
        );
    }
}

#[test]
fn file_store_custom_globs_copy_published_outputs_but_never_selected_scratch() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(artifact_dir.join("nested")).unwrap();
    let private = ".aiperf_selected_outputs.00000000-0000-0000-0000-000000000001.tmp";
    for path in [
        artifact_dir.join(private),
        artifact_dir.join("nested").join(private),
    ] {
        std::fs::write(path, b"private provider text and indexes").unwrap();
    }
    for (name, bytes) in [
        ("outputs.json", b"published bytes".as_slice()),
        ("ordinary.tmp", b"authored artifact".as_slice()),
    ] {
        std::fs::write(artifact_dir.join(name), bytes).unwrap();
    }
    let mut cfg = sample_config(&format!("file://{}", root.display()));
    cfg.artifact_globs = vec!["**/*".into(), private.into()];
    MlflowExporter
        .export(
            &sample_report(),
            &artifact_dir,
            &ExportConfig {
                mlflow: cfg,
                ..ExportConfig::default()
            },
        )
        .unwrap();
    let destination = one_run_dir(&root).join("artifacts/exports");
    assert_eq!(
        std::fs::read(destination.join("outputs.json")).unwrap(),
        b"published bytes"
    );
    assert_eq!(
        std::fs::read(destination.join("ordinary.tmp")).unwrap(),
        b"authored artifact"
    );
    assert!(!destination.join(private).exists());
    assert!(!destination.join("nested").exists());
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.join("mlflow_export.json")).unwrap())
            .unwrap();
    let mut uploaded = metadata["uploaded_artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap())
        .collect::<Vec<_>>();
    uploaded.sort();
    assert_eq!(
        uploaded,
        [
            "exports/mlflow_export.json",
            "exports/ordinary.tmp",
            "exports/outputs.json"
        ]
    );
    assert_eq!(
        std::fs::read(artifact_dir.join(private)).unwrap(),
        b"private provider text and indexes"
    );
}

#[cfg(unix)]
#[test]
fn artifact_selection_excludes_canonical_outside_root_tsv() {
    let dir = artifact_selection_fixture();
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().join("outside.tsv");
    std::fs::write(&target, b"outside sentinel").unwrap();
    std::os::unix::fs::symlink(&target, dir.path().join("linked.tsv")).unwrap();
    let selected = collect_artifacts(dir.path(), &sample_config("http://unused"));
    assert!(selected.iter().any(|a| a.file_name == "failures.tsv"));
    assert!(!selected.iter().any(|a| a.file_name == "linked.tsv"));
}

// --- REST backend test -----------------------------------------------------

#[derive(Clone)]
struct Recorded {
    method: String,
    path: String,
    body: Vec<u8>,
}

/// A tiny recording HTTP server: accepts one request per connection, records
/// method/path/body, and answers with canned MLflow responses. Enough to assert
/// the exact bodies the exporter sends.
struct MockServer {
    addr: String,
    socket_address: std::net::SocketAddr,
    requests: Arc<Mutex<Vec<Recorded>>>,
    request_ready: Arc<tokio::sync::Notify>,
    response_gate: Arc<(Mutex<bool>, std::sync::Condvar)>,
    log_batch_failures: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

/// Whether the mock's `get-by-name` reports the experiment as already existing
/// (200 with an id) or missing (404, forcing the create path).
#[derive(Clone, Copy, Eq, PartialEq)]
enum ExperimentState {
    Missing,
    Existing,
    MissingNonProxy,
    MetadataUploadDisconnect,
    CredentialArtifactUri,
    ArtifactUriMismatch,
    HangingUpdate,
    RunBenchmarkMismatch,
    UpdateFailure,
    DelayedFinishedUpdate,
    DelayedFirstLogBatch,
}

impl MockServer {
    fn start() -> Self {
        Self::start_with(ExperimentState::Missing)
    }

    fn start_with(state: ExperimentState) -> Self {
        Self::start_custom(state, 0)
    }

    fn start_failing_log_batches(failures: usize) -> Self {
        Self::start_custom(ExperimentState::Missing, failures)
    }

    fn start_custom(state: ExperimentState, failures: usize) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let socket_address = listener.local_addr().unwrap();
        let addr = format!("http://{socket_address}");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let request_ready = Arc::new(tokio::sync::Notify::new());
        let response_gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let log_batch_failures = Arc::new(AtomicUsize::new(failures));
        let experiment_exists = Arc::new(AtomicBool::new(state == ExperimentState::Existing));
        let stop = Arc::new(AtomicBool::new(false));
        let requests_thread = requests.clone();
        let request_ready_thread = request_ready.clone();
        let response_gate_thread = response_gate.clone();
        let failures_thread = log_batch_failures.clone();
        let delayed_thread = Arc::new(AtomicBool::new(false));
        let experiment_thread = experiment_exists.clone();
        let stop_thread = stop.clone();
        let handle = std::thread::spawn(move || {
            while !stop_thread.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        if stop_thread.load(Ordering::Acquire) {
                            break;
                        }
                        if let Some(rec) = read_request(&mut stream) {
                            let disconnect = state == ExperimentState::MetadataUploadDisconnect
                                && rec.method == "PUT"
                                && rec.path.ends_with("/exports/mlflow_export.json");
                            let delay_finished = state == ExperimentState::DelayedFinishedUpdate
                                && rec.path.contains("runs/update")
                                && serde_json::from_slice::<serde_json::Value>(&rec.body)
                                    .ok()
                                    .and_then(|body| {
                                        body.get("status")
                                            .and_then(serde_json::Value::as_str)
                                            .map(|status| status == "FINISHED")
                                    })
                                    .unwrap_or(false);
                            let hang_update = state == ExperimentState::HangingUpdate
                                && rec.path.contains("runs/update");
                            let delay_first_log_batch = state
                                == ExperimentState::DelayedFirstLogBatch
                                && rec.path.contains("runs/log-batch")
                                && !delayed_thread.swap(true, Ordering::AcqRel);
                            let should_fail = rec.path.contains("runs/log-batch")
                                && failures_thread
                                    .try_update(Ordering::AcqRel, Ordering::Acquire, |remaining| {
                                        remaining.checked_sub(1)
                                    })
                                    .is_ok();
                            let response = if should_fail {
                                http_response(
                                    500,
                                    r#"{"error_code":"TEMPORARY","message":"retry"}"#,
                                )
                            } else {
                                canned_response(
                                    &rec.path,
                                    state,
                                    experiment_thread.load(Ordering::Acquire),
                                )
                            };
                            if rec.path.contains("experiments/create") {
                                experiment_thread.store(true, Ordering::Release);
                            }
                            // Record before responding: the client unblocks on the
                            // response, so pushing afterwards lets a test observe
                            // `requests()` without its own final request in it.
                            requests_thread.lock().unwrap().push(rec);
                            request_ready_thread.notify_waiters();
                            if disconnect {
                                continue;
                            }
                            // Hold accepted responses until the test has advanced
                            // the client's virtual deadline. Retries queue behind
                            // this response and are served after explicit release.
                            if hang_update || delay_finished || delay_first_log_batch {
                                let (lock, released) = &*response_gate_thread;
                                let mut ready = lock.lock().unwrap();
                                while !*ready && !stop_thread.load(Ordering::Acquire) {
                                    ready = released.wait(ready).unwrap();
                                }
                                if hang_update || stop_thread.load(Ordering::Acquire) {
                                    continue;
                                }
                            }
                            let _ = stream.write_all(response.as_bytes());
                            let _ = stream.flush();
                        }
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        });
        MockServer {
            addr,
            socket_address,
            requests,
            request_ready,
            response_gate,
            log_batch_failures,
            stop,
            handle: Some(handle),
        }
    }

    fn requests(&self) -> Vec<Recorded> {
        self.requests.lock().unwrap().clone()
    }

    async fn wait_for_request(&self, path: &str) {
        loop {
            let notified = self.request_ready.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self
                .requests()
                .iter()
                .any(|request| request.path.contains(path))
            {
                return;
            }
            notified.await;
        }
    }

    fn release_response(&self) {
        let (lock, released) = &*self.response_gate;
        *lock.lock().unwrap() = true;
        released.notify_all();
    }

    fn remaining_log_batch_failures(&self) -> usize {
        self.log_batch_failures.load(Ordering::Acquire)
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.release_response();
        // Wake a blocking accept as well as any held response.
        let _ = std::net::TcpStream::connect(self.socket_address);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn read_request(stream: &mut std::net::TcpStream) -> Option<Recorded> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    // Read until end of headers.
    let header_end = loop {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let header_text = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = header_text.lines();
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();
    let content_length = header_text
        .lines()
        .find_map(|l| {
            let lower = l.to_ascii_lowercase();
            lower
                .strip_prefix("content-length:")
                .map(|v| v.trim().parse::<usize>().unwrap_or(0))
        })
        .unwrap_or(0);
    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    Some(Recorded { method, path, body })
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn canned_response(path: &str, state: ExperimentState, experiment_exists: bool) -> String {
    let (code, body) = if path.contains("experiments/get-by-name") {
        if experiment_exists {
            (
                200,
                r#"{"experiment":{"experiment_id":"7","name":"aiperf"}}"#.to_string(),
            )
        } else {
            match state {
                // Force the create path.
                ExperimentState::Missing
                | ExperimentState::MissingNonProxy
                | ExperimentState::MetadataUploadDisconnect
                | ExperimentState::CredentialArtifactUri
                | ExperimentState::ArtifactUriMismatch
                | ExperimentState::HangingUpdate
                | ExperimentState::RunBenchmarkMismatch
                | ExperimentState::UpdateFailure
                | ExperimentState::DelayedFinishedUpdate
                | ExperimentState::DelayedFirstLogBatch => (
                    404,
                    r#"{"error_code":"RESOURCE_DOES_NOT_EXIST","message":"no experiment"}"#
                        .to_string(),
                ),
                ExperimentState::Existing => panic!("existing state starts present"),
            }
        }
    } else if path.contains("experiments/create") {
        (200, r#"{"experiment_id":"7"}"#.to_string())
    } else if path.contains("runs/create") {
        let artifact_uri = match state {
            ExperimentState::MissingNonProxy => "s3://bucket/7/run-xyz/artifacts",
            ExperimentState::CredentialArtifactUri | ExperimentState::ArtifactUriMismatch => {
                "s3://bucket/7/run-xyz/artifacts?X-AmZ-SiGnAtUrE=artifact-secret&response-content-type=application%2Fjson&x-goog-%63redential=encoded-credential#artifact-fragment"
            }
            ExperimentState::Missing
            | ExperimentState::Existing
            | ExperimentState::MetadataUploadDisconnect
            | ExperimentState::HangingUpdate
            | ExperimentState::RunBenchmarkMismatch
            | ExperimentState::UpdateFailure
            | ExperimentState::DelayedFinishedUpdate
            | ExperimentState::DelayedFirstLogBatch => "mlflow-artifacts:/7/run-xyz/artifacts",
        };
        (
            200,
            format!(
                r#"{{"run":{{"info":{{"run_id":"run-xyz","run_name":"my-run","artifact_uri":"{artifact_uri}"}}}}}}"#
            ),
        )
    } else if path.contains("runs/get") {
        let benchmark_id = if state == ExperimentState::RunBenchmarkMismatch {
            "other-benchmark"
        } else {
            "abcdef1234567"
        };
        let artifact_uri = match state {
            ExperimentState::CredentialArtifactUri => {
                "s3://bucket/7/run-xyz/artifacts?X-AmZ-SiGnAtUrE=artifact-secret&response-content-type=application%2Fjson&x-goog-%63redential=encoded-credential#artifact-fragment"
            }
            ExperimentState::ArtifactUriMismatch => {
                "s3://bucket/7/run-xyz/artifacts?X-AmZ-SiGnAtUrE=artifact-secret&response-content-type=text%2Fplain&x-goog-%63redential=encoded-credential#artifact-fragment"
            }
            _ => "mlflow-artifacts:/7/run-xyz/artifacts",
        };
        (
            200,
            format!(
                r#"{{"run":{{"info":{{"run_id":"run-xyz","run_name":"my-run","experiment_id":"7","artifact_uri":"{artifact_uri}"}},"data":{{"tags":[{{"key":"benchmark_id","value":"{benchmark_id}"}}]}}}}}}"#
            ),
        )
    } else if path.contains("runs/update") && state == ExperimentState::UpdateFailure {
        (
            500,
            r#"{"error_code":"TEMPORARY","message":"update failed"}"#.to_string(),
        )
    } else {
        (200, "{}".to_string())
    };
    http_response(code, &body)
}

fn http_response(code: u16, body: &str) -> String {
    format!(
        "HTTP/1.1 {code} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

#[test]
fn default_tsv_rest_upload_preserves_bytes_and_replacement_policy() {
    for explicit_json_only in [false, true] {
        let server = MockServer::start();
        let dir = artifact_selection_fixture();
        let mut cfg = sample_config(&server.addr);
        if explicit_json_only {
            cfg.artifact_globs = vec!["*.json".into()];
        }
        let export_cfg = ExportConfig {
            mlflow: cfg,
            ..ExportConfig::default()
        };
        MlflowExporter
            .export(&sample_report(), dir.path(), &export_cfg)
            .unwrap();

        let requests = server.requests();
        let uploads: Vec<_> = requests.iter().filter(|r| r.method == "PUT").collect();
        let prefix = "/api/2.0/mlflow-artifacts/artifacts/7/run-xyz/artifacts/";
        let uploaded: BTreeMap<_, _> = uploads
            .iter()
            .map(|r| (r.path.strip_prefix(prefix).unwrap(), r.body.as_slice()))
            .collect();
        assert_eq!(uploads.len(), uploaded.len(), "duplicate destination PUT");
        let expected = if explicit_json_only {
            vec!["exports/mlflow_export.json", "exports/profile_export.json"]
        } else {
            vec![
                "exports/custom_failures.tsv",
                "exports/failures.tsv",
                "exports/mlflow_export.json",
                "exports/profile_export.csv",
                "exports/profile_export.json",
                "plots/latency.png",
            ]
        };
        assert_eq!(uploaded.keys().copied().collect::<Vec<_>>(), expected);
        if !explicit_json_only {
            assert_eq!(uploaded["exports/failures.tsv"], FAILURE_TSV_ROWS);
            assert_eq!(uploaded["exports/custom_failures.tsv"], FAILURE_TSV_HEADER);
        }
        assert_eq!(uploaded["exports/profile_export.json"], b"{}");
        assert_ne!(uploaded["exports/mlflow_export.json"], b"stale metadata");
    }
}

#[test]
fn rest_upload_sends_expected_experiment_run_and_log_batch_bodies() {
    let server = MockServer::start();
    let report = sample_report();
    let cfg = sample_config(&server.addr);
    let export_cfg = ExportConfig {
        mlflow: cfg,
        ..ExportConfig::default()
    };
    // A dedicated, mostly-empty artifact dir with one matching file, so the
    // proxy-upload path runs deterministically (never scanning the whole /tmp).
    let artifact_dir =
        std::env::temp_dir().join(format!("aiperf-mlflow-rest-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&artifact_dir);
    std::fs::create_dir_all(&artifact_dir).unwrap();
    std::fs::write(artifact_dir.join("profile_export.json"), b"{}").unwrap();

    MlflowExporter
        .export(&report, &artifact_dir, &export_cfg)
        .expect("REST export should succeed against the mock server");

    let requests = server.requests();
    let paths: Vec<&str> = requests.iter().map(|r| r.path.as_str()).collect();
    assert!(paths.iter().any(|p| p.contains("experiments/get-by-name")));
    assert!(paths.iter().any(|p| p.contains("experiments/create")));
    // `get-by-name` must be a GET (POST returns 405 from a real MLflow server).
    assert!(
        requests
            .iter()
            .any(|r| r.path.contains("experiments/get-by-name") && r.method == "GET")
    );
    // Artifact uploaded through the mlflow-artifacts proxy under exports/.
    assert!(requests.iter().any(|r| {
        r.method == "PUT"
            && r.path.contains(
                "mlflow-artifacts/artifacts/7/run-xyz/artifacts/exports/profile_export.json",
            )
    }));
    let _ = std::fs::remove_dir_all(&artifact_dir);
    assert!(
        requests
            .iter()
            .any(|r| r.path.contains("runs/create") && r.method == "POST")
    );
    assert!(
        requests
            .iter()
            .any(|r| r.path.contains("runs/update") && r.method == "POST")
    );

    // Merge every log-batch body and assert the aggregate metric/param/tag sets.
    let mut metric_keys = std::collections::BTreeSet::new();
    let mut param_keys = std::collections::BTreeSet::new();
    let mut tag_keys = std::collections::BTreeSet::new();
    for req in requests
        .iter()
        .filter(|r| r.path.contains("runs/log-batch"))
    {
        let value: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
        for m in value["metrics"].as_array().into_iter().flatten() {
            metric_keys.insert(m["key"].as_str().unwrap().to_string());
        }
        for p in value["params"].as_array().into_iter().flatten() {
            param_keys.insert(p["key"].as_str().unwrap().to_string());
        }
        for t in value["tags"].as_array().into_iter().flatten() {
            tag_keys.insert(t["key"].as_str().unwrap().to_string());
        }
    }

    for key in [
        "request_latency",
        "request_latency.p50",
        "request_latency.min",
        "request_count",
        "request_throughput",
        "aiperf.completed_requests",
        "aiperf.total_expected_requests",
    ] {
        assert!(metric_keys.contains(key), "missing metric key {key}");
    }
    for key in ["endpoint.type", "endpoint.models", "timing.mode"] {
        assert!(param_keys.contains(key), "missing param key {key}");
    }
    for key in [
        "aiperf.version",
        "aiperf.was_cancelled",
        "benchmark_id",
        "team",
    ] {
        assert!(tag_keys.contains(key), "missing tag key {key}");
    }
}

/// Reuses an existing experiment via GET without creating it again.
#[test]
fn rest_upload_reuses_existing_experiment_without_create() {
    let server = MockServer::start_with(ExperimentState::Existing);
    let report = sample_report();
    let cfg = sample_config(&server.addr);
    let export_cfg = ExportConfig {
        mlflow: cfg,
        ..ExportConfig::default()
    };
    let artifact_dir =
        std::env::temp_dir().join(format!("aiperf-mlflow-existing-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&artifact_dir);
    std::fs::create_dir_all(&artifact_dir).unwrap();

    MlflowExporter
        .export(&report, &artifact_dir, &export_cfg)
        .expect("REST export should succeed reusing the existing experiment");

    let requests = server.requests();
    let _ = std::fs::remove_dir_all(&artifact_dir);

    assert!(
        requests
            .iter()
            .any(|r| r.path.contains("experiments/get-by-name") && r.method == "GET"),
        "expected a GET experiments/get-by-name"
    );
    assert!(
        !requests
            .iter()
            .any(|r| r.path.contains("experiments/create")),
        "must not create an experiment that already exists"
    );
    assert!(
        requests
            .iter()
            .any(|r| r.path.contains("runs/create") && r.method == "POST"),
        "expected the run to be created"
    );
}

#[test]
fn rest_upload_times_out_on_dead_server() {
    // Bind and drop the listener so connection trials fail immediately.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);

    let report = sample_report();
    let mut cfg = sample_config(&addr);
    cfg.export_timeout_seconds = Some(2);
    let export_cfg = ExportConfig {
        mlflow: cfg,
        ..ExportConfig::default()
    };
    let result = MlflowExporter.export(&report, &std::env::temp_dir(), &export_cfg);
    assert!(result.is_err(), "dead server must surface an error");
}

#[test]
fn malformed_tracking_uri_diagnostics_redact_userinfo() {
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let tracking_uri = "http://user:secret@[::1";
    let export_cfg = ExportConfig {
        mlflow: sample_config(tracking_uri),
        ..ExportConfig::default()
    };

    let error = MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap_err()
        .to_string();

    assert!(
        !error.contains("secret"),
        "diagnostic leaked userinfo: {error}"
    );
    assert!(
        error.contains("<redacted>"),
        "diagnostic should retain a useful redacted URI: {error}"
    );
}

#[test]
fn metadata_redacts_canonical_credential_query_names_without_rewriting_benign_params() {
    let tracking_uri = "https://user:password@mlflow.example/api?\
                        API%5FKEY=tracking-secret&region=us-west-2&\
                        token_count=64&&flag#tracking-fragment";
    let identity = MlflowRunIdentity {
        experiment: "aiperf".to_string(),
        run_id: "run-with-signed-artifacts".to_string(),
        run_name: "signed-artifacts".to_string(),
        parent_run_id: None,
        artifact_uri: "s3://bucket/run/artifacts?\
                       X-AmZ-SiGnAtUrE=artifact-secret&\
                       response-content-type=application%2Fjson&\
                       x-goog-%63redential=encoded-credential#artifact-fragment"
            .to_string(),
    };

    let metadata =
        metadata::MlflowExportMetadata::live(tracking_uri, None, &identity, 1_000_000_000);

    assert_eq!(
        metadata.tracking_uri,
        "https://<redacted>@mlflow.example/api?\
         API%5FKEY=<redacted>&region=us-west-2&\
         token_count=64&&flag#tracking-fragment"
    );
    assert_eq!(
        metadata.artifact_uri,
        "s3://bucket/run/artifacts?\
         X-AmZ-SiGnAtUrE=<redacted>&\
         response-content-type=application%2Fjson&\
         x-goog-%63redential=<redacted>#artifact-fragment"
    );
    assert!(metadata::artifact_uri_matches(
        &identity.artifact_uri,
        &metadata.artifact_uri
    ));
    assert!(!metadata::artifact_uri_matches(
        &identity.artifact_uri,
        "s3://bucket/run/artifacts?\
         X-AmZ-SiGnAtUrE=<redacted>&\
         response-content-type=text%2Fplain&\
         x-goog-%63redential=<redacted>#artifact-fragment"
    ));
    assert!(!metadata::artifact_uri_matches(
        &identity.artifact_uri,
        "s3://other-bucket/run/artifacts?\
         X-AmZ-SiGnAtUrE=<redacted>&\
         response-content-type=application%2Fjson&\
         x-goog-%63redential=<redacted>#artifact-fragment"
    ));
}

#[test]
fn credential_artifact_uri_remains_redacted_and_reuses_the_live_rest_run() {
    let server = MockServer::start_with(ExperimentState::CredentialArtifactUri);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&server.addr, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let run_id = prepared.identity().run_id.clone();
    let (service, handle, _control) = prepared.into_parts();
    handle.seal();
    run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));
    let metadata_path = artifact_dir.join("mlflow_export.json");
    let live_bytes = std::fs::read(&metadata_path).unwrap();
    let persisted: serde_json::Value = serde_json::from_slice(&live_bytes).unwrap();

    assert_eq!(
        persisted["artifact_uri"],
        "s3://bucket/7/run-xyz/artifacts?\
         X-AmZ-SiGnAtUrE=<redacted>&response-content-type=application%2Fjson&\
         x-goog-%63redential=<redacted>#artifact-fragment"
    );
    assert_eq!(persisted["run_id"].as_str(), Some(run_id.as_str()));
    assert!(!String::from_utf8_lossy(&live_bytes).contains("artifact-secret"));
    assert!(!String::from_utf8_lossy(&live_bytes).contains("encoded-credential"));

    let export_cfg = ExportConfig {
        mlflow: sample_config(&server.addr),
        ..ExportConfig::default()
    };
    MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap();

    let final_bytes = std::fs::read(&metadata_path).unwrap();
    let final_metadata: serde_json::Value = serde_json::from_slice(&final_bytes).unwrap();
    assert_eq!(final_metadata["artifact_uri"], persisted["artifact_uri"]);
    assert_eq!(final_metadata["run_id"].as_str(), Some(run_id.as_str()));
    assert_eq!(final_metadata["reused_live_run"], true);
    assert!(!String::from_utf8_lossy(&final_bytes).contains("artifact-secret"));
    assert!(!String::from_utf8_lossy(&final_bytes).contains("encoded-credential"));
    assert_eq!(
        server
            .requests()
            .iter()
            .filter(|request| request.path.contains("runs/create"))
            .count(),
        1,
        "final export must reuse the credential-bearing live run"
    );
}

#[test]
fn rest_reuse_rejects_benign_artifact_uri_mismatch_after_redaction() {
    let server = MockServer::start_with(ExperimentState::ArtifactUriMismatch);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&server.addr, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.seal();
    run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    let export_cfg = ExportConfig {
        mlflow: sample_config(&server.addr),
        ..ExportConfig::default()
    };
    MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap();

    assert_eq!(
        server
            .requests()
            .iter()
            .filter(|request| request.path.contains("runs/create"))
            .count(),
        2,
        "a benign artifact URI mismatch must fail closed and create a new run"
    );
}

// --- FileStore backend test ------------------------------------------------

#[test]
fn file_store_writes_mlruns_layout() {
    let temp = std::env::temp_dir().join(format!("aiperf-mlflow-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    let root = temp.join("mlruns");
    let tracking_uri = format!("file://{}", root.display());

    // Seed an artifact so the artifact copy path runs.
    let artifact_dir = temp.join("artifacts_src");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    std::fs::write(artifact_dir.join("profile_export.json"), b"{}").unwrap();

    let report = sample_report();
    let cfg = sample_config(&tracking_uri);
    let export_cfg = ExportConfig {
        mlflow: cfg,
        ..ExportConfig::default()
    };
    MlflowExporter
        .export(&report, &artifact_dir, &export_cfg)
        .expect("file store export should succeed");

    // One experiment dir, one run dir.
    let exp_dir = std::fs::read_dir(&root)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.is_dir() && !p.file_name().unwrap().to_string_lossy().starts_with('.'))
        .expect("experiment dir");
    assert!(exp_dir.join("meta.yaml").exists());

    let run_dir = std::fs::read_dir(&exp_dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.is_dir())
        .expect("run dir");

    // Metrics, parameters, and tags each occupy their FileStore subtree.
    assert!(run_dir.join("metrics/request_latency").exists());
    assert!(run_dir.join("metrics/request_latency.p50").exists());
    assert!(run_dir.join("params/endpoint.type").exists());
    assert_eq!(
        std::fs::read_to_string(run_dir.join("tags/aiperf.version")).unwrap(),
        "9.9.9"
    );
    assert!(run_dir.join("tags/mlflow.runName").exists());

    let meta = std::fs::read_to_string(run_dir.join("meta.yaml")).unwrap();
    assert!(meta.contains("status: 3"), "run should be FINISHED");

    assert!(
        run_dir
            .join("artifacts/exports/profile_export.json")
            .exists()
    );

    let _ = std::fs::remove_dir_all(&temp);
}

/// A FileStore root whose path has `:` before an `@` persists its artifact
/// location verbatim: the scheme-less userinfo heuristic must not replace the
/// path prefix with the redaction marker. Unix-only because Windows paths
/// cannot contain `:` outside the drive prefix.
#[cfg(unix)]
#[test]
fn file_store_metadata_keeps_artifact_paths_that_contain_at_signs() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp
        .path()
        .join("a:b")
        .join("alice@corp.com")
        .join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    std::fs::write(artifact_dir.join("profile_export.json"), b"{}").unwrap();
    let export_cfg = ExportConfig {
        mlflow: sample_config(&format!("file://{}", root.display())),
        ..ExportConfig::default()
    };
    MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .expect("file store export should succeed");

    let persisted: serde_json::Value = serde_json::from_slice(
        &std::fs::read(artifact_dir.join(metadata::METADATA_FILE_NAME)).unwrap(),
    )
    .unwrap();
    let artifact_uri = persisted["artifact_uri"]
        .as_str()
        .expect("persisted artifact URI");
    assert!(
        artifact_uri.starts_with(&root.display().to_string()),
        "the FileStore artifact path lost its prefix: {artifact_uri}"
    );
    assert!(artifact_uri.ends_with("artifacts"), "{artifact_uri}");
    assert!(
        !artifact_uri.contains(aiperf_core::model::exchange::redact::REDACTED_VALUE),
        "{artifact_uri}"
    );
}

#[test]
fn file_store_log_batch_rejects_unsafe_metric_keys() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let cfg = sample_config(&format!("file://{}", root.display()));
    let run = file_store::create_run(&root, &cfg, "aiperf", "unsafe-keys")
        .expect("file store run should be created");

    // Every rejection arm of the fail-closed key guard in `log_batch`:
    // parent traversal (`ParentDir`), absolute path (`RootDir`), the empty
    // key (explicit check; an empty component iterator would vacuously pass
    // `.all()`), and a leading-dot key (`CurDir`). A mid-path `.` is NOT a
    // rejection case: `Path::components()` normalizes `a/./b` to `a/b`, so
    // such keys are accepted as plain relative paths and covered by the
    // happy-path layout test above.
    for key in ["../x", "/abs", "", "./x"] {
        let metric = MlflowMetric {
            key: key.to_string(),
            value: 1.0,
            timestamp_ms: 1,
            step: 0,
        };
        let err = file_store::log_batch(&root, &run, &[metric], &BTreeMap::new(), &BTreeMap::new())
            .expect_err("unsafe metric key must be rejected");
        assert!(
            err.to_string().contains("not a safe relative path"),
            "unexpected error for {key:?}: {err}"
        );
    }

    // Fail-closed means no side effects: the run's metrics directory is
    // still empty and no key escaped or created a path outside it.
    let run_dir = file_store::run_dir(&root, &run).unwrap();
    assert!(
        std::fs::read_dir(run_dir.join("metrics"))
            .unwrap()
            .next()
            .is_none(),
        "a rejected key must not write any metric file"
    );
    assert!(
        !run_dir.join("x").exists(),
        "`../x` must not escape into the run directory"
    );
}

#[test]
fn file_store_rejects_unsafe_tag_and_param_keys() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");

    // The shared rule must keep accepting namespaced keys: a `/` is a plain
    // relative path separator, exactly as it is for a `system/`-prefixed
    // metric key. The FileStore writer does not create the intermediate
    // directory, so the write itself may still fail with an IO error — but it
    // must never fail with the path-safety refusal.
    let mut cfg = sample_config(&format!("file://{}", root.display()));
    cfg.tags
        .insert("team.suite/name".to_string(), "bench".to_string());
    if let Err(error) = file_store::create_run(&root, &cfg, "aiperf", "namespaced-tag") {
        assert!(
            !error.to_string().contains("not a safe relative path"),
            "a namespaced tag key must not be refused by the path guard: {error}"
        );
    }

    // A flat user tag still reaches `tags/` through the guarded writer.
    let cfg = sample_config(&format!("file://{}", root.display()));
    let run = file_store::create_run(&root, &cfg, "aiperf", "flat-tag")
        .expect("a flat tag key must be accepted");
    let run_dir = file_store::run_dir(&root, &run).unwrap();
    assert_eq!(
        std::fs::read_to_string(run_dir.join("tags/team")).unwrap(),
        "perf"
    );

    // Every rejection arm of the shared key guard, reached through the tag
    // path that `--mlflow-tag` feeds: parent traversal, an absolute path, the
    // empty key, and a leading-dot key. The absolute key is rooted in the
    // tempdir so an unguarded write could never touch a real system path.
    let absolute = temp.path().join("escaped-absolute");
    let absolute = absolute.to_str().unwrap();
    for key in ["../../escaped", absolute, "", "./x"] {
        let mut cfg = sample_config(&format!("file://{}", root.display()));
        cfg.tags.insert(key.to_string(), "1".to_string());
        let err = file_store::create_run(&root, &cfg, "aiperf", "unsafe-tag")
            .expect_err("unsafe tag key must be rejected");
        assert!(
            err.to_string().contains("not a safe relative path"),
            "unexpected error for {key:?}: {err}"
        );
    }

    // `../../escaped` would have landed in the experiment directory, one level
    // above the run's `tags/`: prove nothing escaped.
    let experiment_dir = run_dir.parent().expect("run dir has an experiment parent");
    assert!(
        !experiment_dir.join("escaped").exists(),
        "a rejected tag key must not write into the experiment directory"
    );

    // Parameters share the same guard, so the single rule cannot drift apart
    // between the two FileStore subtrees.
    let mut params = BTreeMap::new();
    params.insert("../escaped-param".to_string(), "1".to_string());
    let err = file_store::log_batch(&root, &run, &[], &params, &BTreeMap::new())
        .expect_err("unsafe param key must be rejected");
    assert!(
        err.to_string().contains("not a safe relative path"),
        "unexpected error: {err}"
    );
    assert!(!run_dir.join("escaped-param").exists());
}

fn run_async<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(future)
}

fn live_config(tracking_uri: &str, artifact_dir: &Path) -> MlflowLiveConfig {
    MlflowLiveConfig {
        export: sample_config(tracking_uri),
        artifact_dir: artifact_dir.to_path_buf(),
        queue_capacity: 4,
        max_batch_records: 1,
        flush_interval_ns: 100_000_000,
        request_timeout_ns: 1_000_000_000,
    }
}

fn one_run_dir(root: &Path) -> PathBuf {
    let exp_dir = std::fs::read_dir(root)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.is_dir() && !path.file_name().unwrap().to_string_lossy().starts_with('.'))
        .expect("experiment directory");
    let runs: Vec<_> = std::fs::read_dir(exp_dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    assert_eq!(runs.len(), 1, "live and final export must share one run");
    runs.into_iter().next().unwrap()
}

#[test]
fn file_store_live_batches_reuse_one_run_for_final_export() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    std::fs::write(artifact_dir.join("profile_export.json"), b"{}").unwrap();
    let tracking_uri = format!("file://{}", root.display());

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&tracking_uri, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let run_id = prepared.identity().run_id.clone();
    let (service, handle, _control) = prepared.into_parts();
    assert_eq!(
        handle.emit_histogram("request_latency", 10.0, None),
        MlflowEmitDisposition::Accepted
    );
    assert_eq!(
        handle.add_counter("request_count", 1.0, Some("profiling")),
        MlflowEmitDisposition::Accepted
    );
    assert_eq!(
        handle.add_counter("request_count", 2.0, Some("profiling")),
        MlflowEmitDisposition::Accepted
    );
    handle.seal();
    let outcome = run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));
    assert_eq!(outcome.delivered_batches, 3);

    let export_cfg = ExportConfig {
        mlflow: sample_config(&tracking_uri),
        ..ExportConfig::default()
    };
    MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap();

    let run_dir = one_run_dir(&root);
    assert_eq!(run_dir.file_name().unwrap().to_string_lossy(), run_id);
    let histogram = std::fs::read_to_string(run_dir.join("metrics/live.request_latency")).unwrap();
    let counter =
        std::fs::read_to_string(run_dir.join("metrics/live.request_count.profiling")).unwrap();
    assert!(histogram.lines().any(|line| line.ends_with(" 0")));
    let counter_points: Vec<_> = counter
        .lines()
        .map(|line| {
            let fields: Vec<_> = line.split_whitespace().collect();
            (
                fields[1].parse::<f64>().unwrap(),
                fields[2].parse::<u64>().unwrap(),
            )
        })
        .collect();
    assert_eq!(counter_points, vec![(1.0, 1), (3.0, 2)]);
    assert!(
        std::fs::read_to_string(run_dir.join("meta.yaml"))
            .unwrap()
            .contains("status: 3")
    );
}

#[test]
fn file_store_final_failure_after_reuse_marks_run_killed() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let tracking_uri = format!("file://{}", root.display());

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&tracking_uri, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let run_id = prepared.identity().run_id.clone();
    let (service, handle, _control) = prepared.into_parts();
    handle.seal();
    run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    let run_dir = one_run_dir(&root);
    std::fs::remove_dir_all(run_dir.join("metrics")).unwrap();
    std::fs::write(run_dir.join("metrics"), b"not a directory").unwrap();
    let export_cfg = ExportConfig {
        mlflow: sample_config(&tracking_uri),
        ..ExportConfig::default()
    };

    assert!(
        MlflowExporter
            .export(&sample_report(), &artifact_dir, &export_cfg)
            .is_err()
    );
    assert_eq!(run_dir.file_name().unwrap().to_string_lossy(), run_id);
    let meta = std::fs::read_to_string(run_dir.join("meta.yaml")).unwrap();
    assert!(
        meta.contains("status: 5"),
        "failed final export must mark the reused run KILLED"
    );
}

#[test]
fn file_store_late_finished_cannot_overwrite_killed() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let tracking_uri = format!("file://{}", root.display());

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&tracking_uri, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let run = prepared.identity().clone();
    let (service, handle, _control) = prepared.into_parts();
    handle.seal();
    run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    let killed = MlflowClient::new(&tracking_uri).unwrap();
    run_async(killed.terminate(&run, "KILLED")).unwrap();
    let late_finished = MlflowClient::new(&tracking_uri).unwrap();
    run_async(late_finished.terminate(&run, "FINISHED")).unwrap();

    let meta = std::fs::read_to_string(one_run_dir(&root).join("meta.yaml")).unwrap();
    assert!(
        meta.contains("status: 5"),
        "late FINISHED must not downgrade a KILLED FileStore run"
    );
}

#[test]
fn absolute_snapshots_preserve_values_and_optional_phase() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let tracking_uri = format!("file://{}", root.display());

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&tracking_uri, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    assert_eq!(
        handle.emit_snapshot("request_count", 4.0, Some("profiling")),
        MlflowEmitDisposition::Accepted
    );
    assert_eq!(
        handle.emit_snapshot("request_count", 7.0, Some("profiling")),
        MlflowEmitDisposition::Accepted
    );
    handle.seal();
    assert_eq!(
        handle.emit_snapshot("request_count", 8.0, Some("profiling")),
        MlflowEmitDisposition::Closed
    );
    let outcome = run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));
    assert_eq!(outcome.delivered_batches, 2);

    let run_dir = one_run_dir(&root);
    let values: Vec<f64> =
        std::fs::read_to_string(run_dir.join("metrics/live.request_count.profiling"))
            .unwrap()
            .lines()
            .map(|line| line.split_whitespace().nth(1).unwrap().parse().unwrap())
            .collect();
    assert_eq!(values, vec![4.0, 7.0]);
}

#[test]
fn metadata_is_redacted_final_and_uploaded_with_actual_artifacts() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    std::fs::write(artifact_dir.join("profile_export.json"), b"{}").unwrap();
    let tracking_uri = format!("file://{}", root.display());
    assert!(
        !metadata::redact_tracking_uri("https://user:secret@mlflow.example/api").contains("secret")
    );
    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&tracking_uri, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.emit_histogram("request_latency", 1.0, None);
    handle.seal();
    run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    let live_bytes = std::fs::read(artifact_dir.join("mlflow_export.json")).unwrap();
    let live: serde_json::Value = serde_json::from_slice(&live_bytes).unwrap();
    assert_eq!(live["live_streaming"], true);
    assert!(!live["tracking_uri"].as_str().unwrap().contains("secret"));
    assert!(
        !artifact_dir
            .join("mlflow_export.json.tmp")
            .try_exists()
            .unwrap()
    );

    let export_cfg = ExportConfig {
        mlflow: sample_config(&tracking_uri),
        ..ExportConfig::default()
    };
    MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap();

    let final_bytes = std::fs::read(artifact_dir.join("mlflow_export.json")).unwrap();
    let final_metadata: serde_json::Value = serde_json::from_slice(&final_bytes).unwrap();
    assert_eq!(final_metadata["reused_live_run"], true);
    assert!(final_metadata["exported_at_ns"].as_u64().is_some());
    let uploaded = final_metadata["uploaded_artifacts"].as_array().unwrap();
    assert!(
        uploaded
            .iter()
            .any(|path| path == "exports/profile_export.json")
    );
    assert!(
        uploaded
            .iter()
            .any(|path| path == "exports/mlflow_export.json")
    );

    let run_dir = one_run_dir(&root);
    assert_eq!(
        std::fs::read(run_dir.join("artifacts/exports/mlflow_export.json")).unwrap(),
        final_bytes
    );
}

#[test]
fn bounded_live_ingress_evicts_oldest_and_keeps_newest_batch() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let tracking_uri = format!("file://{}", root.display());
    let mut config = live_config(&tracking_uri, &artifact_dir);
    config.queue_capacity = 2;

    let prepared = run_async(MlflowLiveService::prepare(
        config,
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    assert_eq!(
        handle.emit_histogram("latency", 1.0, None),
        MlflowEmitDisposition::Accepted
    );
    assert_eq!(
        handle.emit_histogram("latency", 2.0, None),
        MlflowEmitDisposition::Accepted
    );
    assert_eq!(
        handle.emit_histogram("latency", 3.0, None),
        MlflowEmitDisposition::Evicted
    );
    handle.seal();
    let outcome = run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));
    assert_eq!(outcome.queue_evicted_events, 1);

    let run_dir = one_run_dir(&root);
    let values: Vec<f64> = std::fs::read_to_string(run_dir.join("metrics/live.latency"))
        .unwrap()
        .lines()
        .map(|line| line.split_whitespace().nth(1).unwrap().parse().unwrap())
        .collect();
    assert_eq!(values, vec![2.0, 3.0]);
}

#[test]
fn initialization_failure_leaves_no_stale_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();

    let result = run_async(MlflowLiveService::prepare(
        live_config("ftp://unsupported", &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ));

    assert!(result.is_err());
    assert!(!artifact_dir.join("mlflow_export.json").exists());
}

#[test]
fn metadata_publication_failure_bounds_hanging_rest_cleanup_and_preserves_io_error() {
    let server = MockServer::start_with(ExperimentState::HangingUpdate);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifact-file");
    std::fs::write(&artifact_dir, b"not a directory").unwrap();
    let mut config = live_config(&server.addr, &artifact_dir);
    config.request_timeout_ns = 100_000_000;

    let simulated = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn Clock> = simulated.clone();
    let error = match run_async(async {
        let preparation = MlflowLiveService::prepare(config, clock);
        tokio::pin!(preparation);
        let expire_cleanup = async {
            server.wait_for_request("runs/update").await;
            assert_eq!(simulated.next_event_time(), Some(100_000_000));
            simulated.advance_to(100_000_000);
        };
        tokio::select! {
            biased;
            result = &mut preparation => panic!("cleanup completed before its virtual deadline: {:?}", result.err()),
            () = expire_cleanup => preparation.await,
        }
    }) {
        Ok(_) => panic!("metadata publication through a regular file must fail"),
        Err(error) => error,
    };

    assert_eq!(simulated.now_ns(), 100_000_000);
    let io_error = error
        .downcast_ref::<std::io::Error>()
        .expect("metadata publication must retain its original I/O error");
    assert!(
        matches!(
            io_error.kind(),
            std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::NotADirectory
        ),
        "unexpected metadata publication error: {error:#}"
    );
    let updates: Vec<_> = server
        .requests()
        .into_iter()
        .filter(|request| request.path.contains("runs/update"))
        .collect();
    assert_eq!(updates.len(), 1);
    let body: serde_json::Value = serde_json::from_slice(&updates[0].body).unwrap();
    assert_eq!(body["status"], "KILLED");
}

#[test]
fn retry_backoff_is_exponential_and_capped() {
    assert_eq!(mlflow_retry_delay_ns(0), 1_000_000_000);
    assert_eq!(mlflow_retry_delay_ns(1), 2_000_000_000);
    assert_eq!(mlflow_retry_delay_ns(5), 32_000_000_000);
    assert_eq!(mlflow_retry_delay_ns(6), 60_000_000_000);
    assert_eq!(mlflow_retry_delay_ns(100), 60_000_000_000);
}

#[test]
fn rest_live_batches_reuse_one_run_for_final_export() {
    let server = MockServer::start();
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    std::fs::write(artifact_dir.join("profile_export.json"), b"{}").unwrap();

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&server.addr, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.emit_histogram("request_latency", 1.0, None);
    handle.emit_histogram("request_latency", 2.0, None);
    handle.seal();
    let live = run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));
    assert_eq!(live.delivered_batches, 2);

    let export_cfg = ExportConfig {
        mlflow: sample_config(&server.addr),
        ..ExportConfig::default()
    };
    MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap();

    let requests = server.requests();
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.path.contains("runs/create"))
            .count(),
        1
    );
    let mut live_points = Vec::new();
    for request in requests
        .iter()
        .filter(|request| request.path.contains("runs/log-batch"))
    {
        let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
        for metric in body["metrics"].as_array().into_iter().flatten() {
            if metric["key"] == "live.request_latency" {
                live_points.push((
                    metric["step"].as_u64().unwrap(),
                    metric["timestamp"].as_u64().unwrap(),
                ));
            }
        }
    }
    assert_eq!(
        live_points.iter().map(|point| point.0).collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert!(live_points[1].1 > live_points[0].1);
    assert!(
        requests
            .iter()
            .any(|request| request.path.contains("runs/update"))
    );
    assert!(requests.iter().any(|request| {
        request.method == "PUT" && request.path.ends_with("/exports/mlflow_export.json")
    }));
}

#[test]
fn rest_final_failure_after_reuse_sends_killed_update() {
    let server = MockServer::start_failing_log_batches(1);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&server.addr, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.seal();
    run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));
    let export_cfg = ExportConfig {
        mlflow: sample_config(&server.addr),
        ..ExportConfig::default()
    };

    let error = MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap_err();
    assert!(
        error.to_string().contains("log-batch failed"),
        "the original final-export error must be preserved: {error:#}"
    );
    let updates: Vec<_> = server
        .requests()
        .into_iter()
        .filter(|request| request.path.contains("runs/update"))
        .collect();
    assert_eq!(updates.len(), 1);
    let body: serde_json::Value = serde_json::from_slice(&updates[0].body).unwrap();
    assert_eq!(body["status"], "KILLED");
}

#[test]
fn rest_killed_cleanup_failure_preserves_original_export_error() {
    let server = MockServer::start_custom(ExperimentState::UpdateFailure, 1);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&server.addr, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.seal();
    run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));
    let export_cfg = ExportConfig {
        mlflow: sample_config(&server.addr),
        ..ExportConfig::default()
    };

    let error = MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap_err();
    assert!(
        error.to_string().contains("log-batch failed"),
        "cleanup failure replaced the original export error: {error:#}"
    );
    assert_eq!(
        server
            .requests()
            .iter()
            .filter(|request| request.path.contains("runs/update"))
            .count(),
        1
    );
}

#[test]
fn rest_terminal_updates_are_serialized_after_finished_timeout() {
    let server = MockServer::start_with(ExperimentState::DelayedFinishedUpdate);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&server.addr, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let run = prepared.identity().clone();
    let (service, handle, _control) = prepared.into_parts();
    handle.seal();
    run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    let client = MlflowClient::new(&server.addr).unwrap();
    let simulated = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn Clock> = simulated.clone();
    let error = run_async(async {
        let finishing = finish_run(&client, &run, &clock, clock.now_ns() + 10_000_000);
        tokio::pin!(finishing);
        let expire_finished = async {
            server.wait_for_request("runs/update").await;
            assert_eq!(simulated.next_event_time(), Some(10_000_000));
            let timers_before_expiry = simulated.scheduled_count();
            simulated.advance_to(10_000_000);
            // A cleanup timer proves the FINISHED timeout was observed before
            // its held response is released; a simultaneous response could win.
            while simulated.scheduled_count() == timers_before_expiry {
                tokio::task::yield_now().await;
            }
            server.release_response();
        };
        tokio::select! {
            biased;
            _ = &mut finishing => panic!("FINISHED completed before its virtual deadline"),
            () = expire_finished => finishing.await,
        }
    })
    .unwrap_err();
    assert_eq!(simulated.now_ns(), 10_000_000);
    assert!(
        error
            .to_string()
            .contains("before FINISHED was acknowledged")
    );

    let statuses: Vec<_> = server
        .requests()
        .into_iter()
        .filter(|request| request.path.contains("runs/update"))
        .map(|request| {
            serde_json::from_slice::<serde_json::Value>(&request.body).unwrap()["status"]
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(statuses, ["FINISHED", "KILLED"]);
}

#[test]
fn failed_live_batch_is_retained_and_forced_shutdown_retries_without_backoff() {
    let server = MockServer::start_failing_log_batches(1);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let mut config = live_config(&server.addr, &artifact_dir);
    config.request_timeout_ns = 10_000_000_000;

    let prepared = run_async(MlflowLiveService::prepare(
        config,
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.emit_histogram("request_latency", 1.0, None);

    let server_ref = &server;
    let outcome = run_async(async {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async move {
                let service_task = tokio::task::spawn_local(
                    service.run(Rc::new(aiperf_core::clock::SimClock::new())),
                );
                while server_ref.remaining_log_batch_failures() != 0 {
                    tokio::task::yield_now().await;
                }
                handle.seal();
                service_task.await.unwrap()
            })
            .await
    });

    assert_eq!(outcome.attempted_batches, 2);
    assert_eq!(outcome.retry_attempts, 1);
    assert_eq!(outcome.delivered_batches, 1);
    assert_eq!(outcome.failed_batches, 0);
    let log_batches = server
        .requests()
        .iter()
        .filter(|request| request.path.contains("runs/log-batch"))
        .count();
    assert_eq!(log_batches, 2);
}

#[test]
fn sealed_first_flush_gets_one_bounded_retry_before_telemetry_loss() {
    // When no flush happens before sealing (a scheduling-delayed
    // service task, or events that only land at phase end), the first delivery
    // trial IS the sealed final flush. Its failure must get exactly one
    // immediate retry instead of becoming telemetry loss outright.
    let server = MockServer::start_failing_log_batches(1);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let config = live_config(&server.addr, &artifact_dir);

    let prepared = run_async(MlflowLiveService::prepare(
        config,
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.emit_histogram("request_latency", 1.0, None);
    // Seal before the service ever polls: the first flush is the sealed one.
    handle.seal();
    let outcome = run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    assert_eq!(outcome.attempted_batches, 2);
    assert_eq!(outcome.retry_attempts, 1);
    assert_eq!(outcome.delivered_batches, 1);
    assert_eq!(outcome.failed_batches, 0);
    let log_batches = server
        .requests()
        .iter()
        .filter(|request| request.path.contains("runs/log-batch"))
        .count();
    assert_eq!(log_batches, 2);
}

#[test]
fn sealed_first_flush_reports_loss_after_the_bounded_retry() {
    // Same shape, but the backend keeps rejecting: the one bounded retry is
    // exhausted and the loss is reported exactly once.
    let server = MockServer::start_failing_log_batches(10);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let config = live_config(&server.addr, &artifact_dir);

    let prepared = run_async(MlflowLiveService::prepare(
        config,
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.emit_histogram("request_latency", 1.0, None);
    handle.seal();
    let outcome = run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    assert_eq!(outcome.attempted_batches, 2);
    assert_eq!(outcome.retry_attempts, 1);
    assert_eq!(outcome.delivered_batches, 0);
    assert_eq!(outcome.failed_batches, 1);
}

#[test]
fn sealed_retry_after_timeout_duplicates_an_accepted_but_unacknowledged_batch() {
    // At-least-once witness: live delivery is at-least-once. The
    // backend accepts the first send (recorded before its delayed response)
    // but the response lands past the request timeout; the bounded sealed
    // retry then delivers the same points again. The client records one
    // delivery while the server holds both batches — a retried batch is
    // rebuilt with fresh timestamps, so the duplicate lands as distinct
    // points. This test pins that duplication; nothing in the retry contract
    // claims duplicate-free delivery.
    let server = MockServer::start_with(ExperimentState::DelayedFirstLogBatch);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let config = live_config(&server.addr, &artifact_dir);

    let prepared = run_async(MlflowLiveService::prepare(
        config,
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.emit_histogram("request_latency", 1.0, None);
    handle.seal();
    let simulated = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn Clock> = simulated.clone();
    let outcome = run_async(async {
        let delivery = service.run(clock);
        tokio::pin!(delivery);
        let expire_accepted_batch = async {
            server.wait_for_request("runs/log-batch").await;
            assert_eq!(simulated.next_event_time(), Some(1_000_000_000));
            let timers_before_expiry = simulated.scheduled_count();
            simulated.advance_to(1_000_000_000);
            // Keep the response held until the timed-out trial has scheduled
            // its bounded retry, so response readiness cannot mask the timeout.
            while simulated.scheduled_count() == timers_before_expiry {
                tokio::task::yield_now().await;
            }
            server.release_response();
        };
        tokio::select! {
            biased;
            _ = &mut delivery => panic!("delivery completed before the accepted batch timed out"),
            () = expire_accepted_batch => delivery.await,
        }
    });
    assert_eq!(simulated.now_ns(), 1_000_000_000);

    // Client view: first trial timed out, the one bounded retry delivered.
    assert_eq!(outcome.attempted_batches, 2);
    assert_eq!(outcome.retry_attempts, 1);
    assert_eq!(outcome.delivered_batches, 1);
    assert_eq!(outcome.failed_batches, 0);
    // Server view: BOTH trials were accepted — the duplicate is real.
    let log_batches = server
        .requests()
        .iter()
        .filter(|request| request.path.contains("runs/log-batch"))
        .count();
    assert_eq!(
        log_batches, 2,
        "at-least-once: the timed-out accepted batch is duplicated by the retry"
    );
}

#[test]
fn retry_overflow_drops_evicted_failed_points_without_discarding_newest() {
    let server = MockServer::start_failing_log_batches(1);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let mut config = live_config(&server.addr, &artifact_dir);
    config.queue_capacity = 16;
    config.max_batch_records = 1;
    config.request_timeout_ns = 10_000_000_000;

    let prepared = run_async(MlflowLiveService::prepare(
        config,
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.emit_histogram("request_latency", 1.0, None);

    let server_ref = &server;
    let outcome = run_async(async {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async move {
                let service_task = tokio::task::spawn_local(
                    service.run(Rc::new(aiperf_core::clock::SimClock::new())),
                );
                while server_ref.remaining_log_batch_failures() != 0 {
                    tokio::task::yield_now().await;
                }
                for value in 2..=7 {
                    handle.emit_histogram("request_latency", value as f64, None);
                }
                handle.seal();
                service_task.await.unwrap()
            })
            .await
    });

    assert_eq!(outcome.delivered_batches, 1);
    assert_eq!(outcome.buffer_evicted_points, 6);
    let attempted_values: Vec<f64> = server
        .requests()
        .iter()
        .filter(|request| request.path.contains("runs/log-batch"))
        .map(|request| {
            let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
            body["metrics"][0]["value"].as_f64().unwrap()
        })
        .collect();
    assert_eq!(attempted_values, vec![1.0, 7.0]);
}

#[test]
fn incompatible_live_metadata_creates_a_new_run() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let tracking_uri = format!("file://{}", root.display());

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&tracking_uri, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.emit_histogram("request_latency", 1.0, None);
    handle.seal();
    run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.join("mlflow_export.json")).unwrap())
            .unwrap();
    metadata["benchmark_id"] = serde_json::Value::String("different".to_string());
    std::fs::write(
        artifact_dir.join("mlflow_export.json"),
        serde_json::to_vec_pretty(&metadata).unwrap(),
    )
    .unwrap();

    let export_cfg = ExportConfig {
        mlflow: sample_config(&tracking_uri),
        ..ExportConfig::default()
    };
    MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap();

    let exp_dir = std::fs::read_dir(&root)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.is_dir())
        .unwrap();
    let run_count = std::fs::read_dir(exp_dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| entry.path().is_dir())
        .count();
    assert_eq!(run_count, 2);
}

#[test]
fn file_store_rejects_run_id_from_another_experiment() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    let other_artifact_dir = temp.path().join("other-artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    std::fs::create_dir_all(&other_artifact_dir).unwrap();
    let tracking_uri = format!("file://{}", root.display());

    let first = run_async(MlflowLiveService::prepare(
        live_config(&tracking_uri, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (first_service, first_handle, _first_control) = first.into_parts();
    first_handle.seal();
    run_async(first_service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    let mut other_config = live_config(&tracking_uri, &other_artifact_dir);
    other_config.export.experiment = Some("other".to_string());
    let other = run_async(MlflowLiveService::prepare(
        other_config,
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let other_run_id = other.identity().run_id.clone();
    let (other_service, other_handle, _other_control) = other.into_parts();
    other_handle.seal();
    run_async(other_service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    let metadata_path = artifact_dir.join("mlflow_export.json");
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&metadata_path).unwrap()).unwrap();
    metadata["run_id"] = serde_json::Value::String(other_run_id);
    std::fs::write(
        &metadata_path,
        serde_json::to_vec_pretty(&metadata).unwrap(),
    )
    .unwrap();

    let export_cfg = ExportConfig {
        mlflow: sample_config(&tracking_uri),
        ..ExportConfig::default()
    };
    MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap();

    let aiperf_experiment = std::fs::read_dir(&root)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            std::fs::read_to_string(path.join("meta.yaml"))
                .map(|meta| meta.contains("name: aiperf"))
                .unwrap_or(false)
        })
        .unwrap();
    let run_count = std::fs::read_dir(aiperf_experiment)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| entry.path().is_dir())
        .count();
    assert_eq!(run_count, 2);
}

#[test]
fn file_store_rejects_same_experiment_run_with_another_benchmark() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    let other_artifact_dir = temp.path().join("other-artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    std::fs::create_dir_all(&other_artifact_dir).unwrap();
    let tracking_uri = format!("file://{}", root.display());

    let first = run_async(MlflowLiveService::prepare(
        live_config(&tracking_uri, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (first_service, first_handle, _first_control) = first.into_parts();
    first_handle.seal();
    run_async(first_service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    let mut other_config = live_config(&tracking_uri, &other_artifact_dir);
    other_config.export.benchmark_id = Some("other-benchmark".to_string());
    let other = run_async(MlflowLiveService::prepare(
        other_config,
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (other_service, other_handle, _other_control) = other.into_parts();
    other_handle.seal();
    run_async(other_service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    let metadata_path = artifact_dir.join("mlflow_export.json");
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&metadata_path).unwrap()).unwrap();
    let other_metadata: serde_json::Value = serde_json::from_slice(
        &std::fs::read(other_artifact_dir.join("mlflow_export.json")).unwrap(),
    )
    .unwrap();
    for key in [
        "run_id",
        "run_name",
        "parent_run_id",
        "artifact_uri",
        "experiment",
    ] {
        metadata[key] = other_metadata[key].clone();
    }
    std::fs::write(
        &metadata_path,
        serde_json::to_vec_pretty(&metadata).unwrap(),
    )
    .unwrap();

    let export_cfg = ExportConfig {
        mlflow: sample_config(&tracking_uri),
        ..ExportConfig::default()
    };
    MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap();

    let experiment_dir = std::fs::read_dir(&root)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.is_dir())
        .unwrap();
    let run_count = std::fs::read_dir(experiment_dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| entry.path().is_dir())
        .count();
    assert_eq!(run_count, 3);
}

/// Every file under `dir`, keyed by its path relative to `dir`.
fn tree_bytes(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, out);
            } else {
                let relative = path.strip_prefix(root).unwrap().to_path_buf();
                out.insert(relative, std::fs::read(&path).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(dir, dir, &mut out);
    out
}

/// The FileStore run directory derived for `sample_config`'s run identity.
fn sample_run_dir(root: &Path, cfg: &MlflowExportConfig, ordinal: u32) -> PathBuf {
    let experiment_id = file_store::derive_experiment_id("aiperf");
    let run_id = file_store::derive_run_id(
        &experiment_id,
        cfg.benchmark_id.as_deref(),
        "my-run",
        None,
        ordinal,
    );
    root.join(experiment_id).join(run_id)
}

#[test]
fn file_store_ids_derive_from_the_experiment_name_and_run_identity() {
    let created = |benchmark_id: &str| {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("mlruns");
        let mut cfg = sample_config(&format!("file://{}", root.display()));
        cfg.benchmark_id = Some(benchmark_id.to_string());
        let run = file_store::create_run(&root, &cfg, "aiperf", "my-run").unwrap();
        let experiment_id = file_store::run_dir(&root, &run)
            .unwrap()
            .parent()
            .and_then(Path::file_name)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        (experiment_id, run.run_id)
    };

    // A fresh store reproduces both ids from the same inputs.
    let (experiment_id, run_id) = created("bench-a");
    assert_eq!(created("bench-a"), (experiment_id.clone(), run_id.clone()));
    assert_eq!(experiment_id, file_store::derive_experiment_id("aiperf"));
    assert_eq!(
        run_id,
        file_store::derive_run_id(&experiment_id, Some("bench-a"), "my-run", None, 0)
    );
    // The experiment id follows the name alone; the run id follows the run.
    let (other_experiment_id, other_run_id) = created("bench-b");
    assert_eq!(other_experiment_id, experiment_id);
    assert_ne!(other_run_id, run_id);
    assert_ne!(file_store::derive_experiment_id("other"), experiment_id);

    // MLflow's id shapes: at most 15 decimal digits, 32 lowercase hex digits.
    assert!(
        !experiment_id.is_empty()
            && experiment_id.len() <= 15
            && experiment_id.bytes().all(|byte| byte.is_ascii_digit()),
        "{experiment_id}"
    );
    assert_eq!(run_id.len(), 32, "{run_id}");
    assert!(
        run_id
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
        "{run_id}"
    );

    // Every run-identity input separates, and an absent field is not empty.
    let base = file_store::derive_run_id("1", Some("b"), "n", None, 0);
    for other in [
        file_store::derive_run_id("2", Some("b"), "n", None, 0),
        file_store::derive_run_id("1", Some("c"), "n", None, 0),
        file_store::derive_run_id("1", None, "n", None, 0),
        file_store::derive_run_id("1", Some("b"), "m", None, 0),
        file_store::derive_run_id("1", Some("b"), "n", Some("p"), 0),
        file_store::derive_run_id("1", Some("b"), "n", None, 1),
    ] {
        assert_ne!(other, base);
    }
    assert_ne!(
        file_store::derive_run_id("1", None, "n", None, 0),
        file_store::derive_run_id("1", Some(""), "n", None, 0)
    );
}

/// The live run whose metadata publication failed keeps ordinal zero, killed.
/// The final export claims the next ordinal instead of adopting or rewriting it.
#[test]
fn file_store_final_export_after_failed_live_metadata_claims_the_next_ordinal() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let tracking_uri = format!("file://{}", root.display());
    let cfg = sample_config(&tracking_uri);
    let blocked = temp.path().join("artifact-file");
    std::fs::write(&blocked, b"not a directory").unwrap();
    let live = run_async(MlflowLiveService::prepare(
        live_config(&tracking_uri, &blocked),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ));
    assert!(
        live.is_err(),
        "metadata publication through a regular file must fail"
    );
    let live_run = tree_bytes(&sample_run_dir(&root, &cfg, 0));
    let live_meta = String::from_utf8_lossy(&live_run[Path::new("meta.yaml")]).into_owned();
    assert!(live_meta.contains("status: 5"), "{live_meta}");

    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    std::fs::write(artifact_dir.join("profile_export.json"), b"{}").unwrap();
    let export_cfg = ExportConfig {
        mlflow: cfg.clone(),
        ..ExportConfig::default()
    };
    MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap();

    assert_eq!(
        tree_bytes(&sample_run_dir(&root, &cfg, 0)),
        live_run,
        "the killed live run is neither adopted nor rewritten"
    );
    let final_run_dir = sample_run_dir(&root, &cfg, 1);
    let final_meta = std::fs::read_to_string(final_run_dir.join("meta.yaml")).unwrap();
    assert!(final_meta.contains("status: 3"), "{final_meta}");
    assert!(final_run_dir.join("metrics/request_latency").exists());
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.join("mlflow_export.json")).unwrap())
            .unwrap();
    assert_eq!(
        metadata["run_id"],
        final_run_dir
            .file_name()
            .unwrap()
            .to_string_lossy()
            .as_ref()
    );
}

/// Executions that reuse one authored benchmark id each get their own run: the
/// second claims the next ordinal and never adopts or rewrites the first.
#[test]
fn file_store_reused_benchmark_id_never_adopts_an_existing_run() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let cfg = sample_config(&format!("file://{}", root.display()));
    let export_cfg = ExportConfig {
        mlflow: cfg.clone(),
        ..ExportConfig::default()
    };

    let first_artifacts = temp.path().join("first");
    std::fs::create_dir_all(&first_artifacts).unwrap();
    MlflowExporter
        .export(&sample_report(), &first_artifacts, &export_cfg)
        .unwrap();
    let first_run = tree_bytes(&sample_run_dir(&root, &cfg, 0));
    assert!(String::from_utf8_lossy(&first_run[Path::new("meta.yaml")]).contains("status: 3"));

    let second_artifacts = temp.path().join("second");
    std::fs::create_dir_all(&second_artifacts).unwrap();
    MlflowExporter
        .export(&sample_report(), &second_artifacts, &export_cfg)
        .unwrap();

    assert_eq!(
        tree_bytes(&sample_run_dir(&root, &cfg, 0)),
        first_run,
        "the first execution's run is untouched"
    );
    let second_run_dir = sample_run_dir(&root, &cfg, 1);
    let second_meta = std::fs::read_to_string(second_run_dir.join("meta.yaml")).unwrap();
    assert!(second_meta.contains("status: 3"), "{second_meta}");
    assert_eq!(
        std::fs::read_to_string(second_run_dir.join("tags/benchmark_id")).unwrap(),
        "abcdef1234567"
    );
    let experiment_dir = second_run_dir.parent().unwrap();
    let runs = std::fs::read_dir(experiment_dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| entry.path().is_dir())
        .count();
    assert_eq!(runs, 2);
}

#[test]
fn file_store_derived_experiment_id_never_rewrites_or_shadows_another_experiment() {
    let id = file_store::derive_experiment_id("aiperf");
    let store = || {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("mlruns");
        std::fs::create_dir_all(&root).unwrap();
        let cfg = sample_config(&format!("file://{}", root.display()));
        (temp, root, cfg)
    };
    let refusal = |root: &Path, cfg: &MlflowExportConfig| match file_store::create_run(
        root, cfg, "aiperf", "my-run",
    ) {
        Ok(run) => panic!("unexpectedly created {run:?}"),
        Err(error) => error.to_string(),
    };

    // Another experiment's directory at the derived id is not rewritten.
    let (_temp, root, cfg) = store();
    std::fs::create_dir(root.join(&id)).unwrap();
    let foreign = format!("experiment_id: '{id}'\nname: someone-else\n");
    std::fs::write(root.join(&id).join("meta.yaml"), &foreign).unwrap();
    let error = refusal(&root, &cfg);
    assert!(error.contains("belongs to another experiment"), "{error}");
    assert_eq!(
        std::fs::read_to_string(root.join(&id).join("meta.yaml")).unwrap(),
        foreign
    );

    // A deleted experiment kept under the derived id is not shadowed.
    let (_temp, root, cfg) = store();
    std::fs::create_dir_all(root.join(".trash").join(&id)).unwrap();
    let error = refusal(&root, &cfg);
    assert!(error.contains("deleted state"), "{error}");
    assert!(!root.join(&id).exists());

    // A same-name creation interrupted before its metadata converges on it.
    let (_temp, root, cfg) = store();
    std::fs::create_dir(root.join(&id)).unwrap();
    let run = file_store::create_run(&root, &cfg, "aiperf", "my-run").unwrap();
    assert_eq!(
        file_store::run_dir(&root, &run).unwrap().parent().unwrap(),
        root.join(&id)
    );
    let meta = std::fs::read_to_string(root.join(&id).join("meta.yaml")).unwrap();
    assert!(meta.contains("name: aiperf"), "{meta}");
}

#[test]
fn file_store_concurrent_same_name_experiment_creators_all_converge() {
    const CREATORS: usize = 16;
    for interrupted in [false, true] {
        for round in 0..4 {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path().join("mlruns");
            std::fs::create_dir(&root).unwrap();
            let experiment_id = file_store::derive_experiment_id("aiperf");
            let experiment_dir = root.join(&experiment_id);
            if interrupted {
                std::fs::create_dir(&experiment_dir).unwrap();
            }
            let cfg = sample_config(&format!("file://{}", root.display()));
            let barrier = std::sync::Barrier::new(CREATORS);
            let runs = std::thread::scope(|scope| {
                let threads: Vec<_> = (0..CREATORS)
                    .map(|creator| {
                        let root = &root;
                        let barrier = &barrier;
                        let mut cfg = cfg.clone();
                        cfg.benchmark_id = Some(format!("creator-{creator}"));
                        scope.spawn(move || {
                            barrier.wait();
                            file_store::create_run(root, &cfg, "aiperf", "my-run")
                        })
                    })
                    .collect();
                threads
                    .into_iter()
                    .map(|thread| {
                        thread.join().unwrap().unwrap_or_else(|error| {
                            panic!("same-name creator rejected (interrupted={interrupted}, round={round}): {error:#}")
                        })
                    })
                    .collect::<Vec<_>>()
            });
            let ids: std::collections::BTreeSet<_> = runs.iter().map(|run| &run.run_id).collect();
            assert_eq!(ids.len(), CREATORS);
            for (creator, run) in runs.iter().enumerate() {
                assert_eq!(
                    file_store::run_dir(&root, run).unwrap().parent().unwrap(),
                    experiment_dir
                );
                assert!(
                    file_store::validate_run(&root, run, Some(&format!("creator-{creator}")))
                        .unwrap()
                );
            }
            let metadata = std::fs::read_to_string(experiment_dir.join("meta.yaml")).unwrap();
            assert!(metadata.contains("name: aiperf\n"), "{metadata}");
            assert!(metadata.contains(&format!("experiment_id: '{experiment_id}'\n")));
            assert!(metadata.contains("lifecycle_stage: active\n"));
            assert!(std::fs::read_dir(&experiment_dir).unwrap().all(|entry| {
                !aiperf_core::fsio::staging_name::is_staging_name(
                    &entry.unwrap().file_name().to_string_lossy(),
                    "meta.yaml",
                )
            }));
        }
    }
}

#[test]
fn file_store_failed_experiment_publication_cleans_staging_and_can_retry() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let experiment_dir = root.join(file_store::derive_experiment_id("aiperf"));
    let metadata_path = experiment_dir.join("meta.yaml");
    std::fs::create_dir_all(&metadata_path).unwrap();
    let cfg = sample_config(&format!("file://{}", root.display()));

    assert!(file_store::create_run(&root, &cfg, "aiperf", "my-run").is_err());
    let entries: Vec<_> = std::fs::read_dir(&experiment_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(entries, [std::ffi::OsString::from("meta.yaml")]);
    assert!(
        metadata_path.is_dir(),
        "the occupied destination is untouched"
    );

    std::fs::remove_dir(&metadata_path).unwrap();
    let run = file_store::create_run(&root, &cfg, "aiperf", "my-run").unwrap();
    assert_eq!(
        file_store::run_dir(&root, &run).unwrap().parent().unwrap(),
        experiment_dir
    );
    assert!(metadata_path.is_file());
}

#[cfg(unix)]
#[test]
fn file_store_experiment_publication_preserves_modes_and_skips_staged_symlinks() {
    use std::os::unix::fs::PermissionsExt as _;

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let experiment_dir = root.join(file_store::derive_experiment_id("aiperf"));
    std::fs::create_dir_all(&experiment_dir).unwrap();
    let foreign = temp.path().join("foreign.yaml");
    std::fs::write(&foreign, b"foreign").unwrap();
    let occupied = experiment_dir.join(aiperf_core::fsio::staging_name::staging_name(
        "meta.yaml",
        std::process::id(),
        24_000,
    ));
    std::os::unix::fs::symlink(&foreign, &occupied).unwrap();
    let _forced = aiperf_core::fsio::staging_name::force_ordinals_from(24_000);
    let cfg = sample_config(&format!("file://{}", root.display()));

    file_store::create_run(&root, &cfg, "aiperf", "my-run").unwrap();
    assert_eq!(
        std::fs::metadata(experiment_dir.join("meta.yaml"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        std::fs::metadata(&foreign).unwrap().permissions().mode() & 0o777,
        "experiment metadata retains the mode of ordinary FileStore files"
    );
    assert!(occupied.is_symlink());
    assert_eq!(std::fs::read(&foreign).unwrap(), b"foreign");
}

#[cfg(unix)]
#[test]
fn file_store_experiment_metadata_never_follows_or_replaces_a_symlink() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let experiment_id = file_store::derive_experiment_id("aiperf");
    let experiment_dir = root.join(&experiment_id);
    std::fs::create_dir_all(&experiment_dir).unwrap();
    let target = temp.path().join("foreign.yaml");
    let foreign = format!("experiment_id: '{experiment_id}'\nname: aiperf\n");
    std::fs::write(&target, &foreign).unwrap();
    let metadata_path = experiment_dir.join("meta.yaml");
    std::os::unix::fs::symlink(&target, &metadata_path).unwrap();
    let cfg = sample_config(&format!("file://{}", root.display()));

    assert!(file_store::create_run(&root, &cfg, "aiperf", "my-run").is_err());
    assert!(metadata_path.is_symlink());
    assert_eq!(std::fs::read_to_string(&target).unwrap(), foreign);
    assert_eq!(std::fs::read_dir(&experiment_dir).unwrap().count(), 1);
}

#[test]
fn file_store_run_ordinals_have_no_artificial_cap() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let cfg = sample_config(&format!("file://{}", root.display()));
    file_store::create_run(&root, &cfg, "aiperf", "my-run").unwrap();
    for ordinal in 1..64 {
        std::fs::create_dir(sample_run_dir(&root, &cfg, ordinal)).unwrap();
    }
    let experiment_id = file_store::derive_experiment_id("aiperf");
    let experiment_dir = root.join(&experiment_id);
    let before = tree_bytes(&experiment_dir);

    let run = file_store::create_run(&root, &cfg, "aiperf", "my-run").unwrap();
    assert_eq!(
        run.run_id,
        file_store::derive_run_id(
            &experiment_id,
            cfg.benchmark_id.as_deref(),
            "my-run",
            None,
            64,
        )
    );
    assert_eq!(
        file_store::run_dir(&root, &run).unwrap(),
        sample_run_dir(&root, &cfg, 64)
    );

    let after = tree_bytes(&experiment_dir);
    for (path, contents) in before {
        assert_eq!(after.get(&path), Some(&contents), "modified {path:?}");
    }
}

#[test]
fn rest_rejects_metadata_run_id_not_returned_by_lookup() {
    let server = MockServer::start();
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&server.addr, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.seal();
    run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    let metadata_path = artifact_dir.join("mlflow_export.json");
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&metadata_path).unwrap()).unwrap();
    metadata["run_id"] = serde_json::Value::String("unrelated-run".to_string());
    std::fs::write(
        &metadata_path,
        serde_json::to_vec_pretty(&metadata).unwrap(),
    )
    .unwrap();

    let export_cfg = ExportConfig {
        mlflow: sample_config(&server.addr),
        ..ExportConfig::default()
    };
    MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap();

    let requests = server.requests();
    assert!(
        requests
            .iter()
            .any(|request| request.path.contains("runs/get"))
    );
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.path.contains("runs/create"))
            .count(),
        2
    );
}

#[test]
fn rest_rejects_backend_run_with_another_benchmark() {
    let server = MockServer::start_with(ExperimentState::RunBenchmarkMismatch);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&server.addr, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.seal();
    run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));

    let export_cfg = ExportConfig {
        mlflow: sample_config(&server.addr),
        ..ExportConfig::default()
    };
    MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap();

    assert_eq!(
        server
            .requests()
            .iter()
            .filter(|request| request.path.contains("runs/create"))
            .count(),
        2
    );
}

#[test]
fn missing_parent_falls_back_to_root_without_stale_hierarchy() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let tracking_uri = format!("file://{}", root.display());
    let mut config = live_config(&tracking_uri, &artifact_dir);
    config.export.parent_run_id = Some("missing-parent".to_string());

    let prepared = run_async(MlflowLiveService::prepare(
        config,
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    assert_eq!(prepared.identity().parent_run_id, None);
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.join("mlflow_export.json")).unwrap())
            .unwrap();
    assert!(metadata["parent_run_id"].is_null());
}

#[test]
fn rest_non_proxy_artifacts_are_skipped_without_failing_run() {
    let server = MockServer::start_with(ExperimentState::MissingNonProxy);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    std::fs::write(artifact_dir.join("profile_export.json"), b"{}").unwrap();
    let export_cfg = ExportConfig {
        mlflow: sample_config(&server.addr),
        ..ExportConfig::default()
    };

    MlflowExporter
        .export(&sample_report(), &artifact_dir, &export_cfg)
        .unwrap();

    let requests = server.requests();
    assert!(!requests.iter().any(|request| request.method == "PUT"));
    assert!(
        requests
            .iter()
            .any(|request| request.path.contains("runs/update"))
    );
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.join("mlflow_export.json")).unwrap())
            .unwrap();
    assert_eq!(metadata["uploaded_artifacts"], serde_json::json!([]));
}

#[test]
fn metadata_upload_disconnect_rewrites_claim_and_still_terminates_run() {
    let server = MockServer::start_with(ExperimentState::MetadataUploadDisconnect);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    std::fs::write(artifact_dir.join("profile_export.json"), b"{}").unwrap();
    let export_cfg = ExportConfig {
        mlflow: sample_config(&server.addr),
        ..ExportConfig::default()
    };

    assert!(
        MlflowExporter
            .export(&sample_report(), &artifact_dir, &export_cfg)
            .is_err()
    );

    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.join("mlflow_export.json")).unwrap())
            .unwrap();
    assert!(
        !metadata["uploaded_artifacts"]
            .as_array()
            .unwrap()
            .iter()
            .any(|path| path == "exports/mlflow_export.json")
    );
    assert!(
        server
            .requests()
            .iter()
            .any(|request| request.path.contains("runs/update"))
    );
}

#[cfg(unix)]
#[test]
fn file_store_delivery_does_not_block_async_runtime() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let tracking_uri = format!("file://{}", root.display());

    let mut config = live_config(&tracking_uri, &artifact_dir);
    config.max_batch_records = 2;
    let prepared = run_async(MlflowLiveService::prepare(
        config,
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let run_dir = one_run_dir(&root);
    let progress = run_dir.join("metrics/live.before");
    let fifo = run_dir.join("metrics/live.blocked");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .unwrap();
    assert!(status.success());
    let (service, handle, _control) = prepared.into_parts();
    handle.emit_histogram("before", 2.0, None);
    handle.emit_histogram("blocked", 1.0, None);
    handle.seal();

    let (release, released) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        released.recv().unwrap();
        let mut file = std::fs::File::open(fifo).unwrap();
        let mut contents = String::new();
        file.read_to_string(&mut contents).unwrap();
        contents
    });

    let outcome = run_async(async {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let delivery = service.run(clock.clone());
                tokio::pin!(delivery);
                let unblock = async {
                    // Both metrics share one synchronous FileStore operation. If it
                    // runs on the reactor, the FIFO prevents this progress observer
                    // from being polled, so it cannot release the reader.
                    while !progress.exists() {
                        tokio::task::yield_now().await;
                    }
                    assert_eq!(clock.next_event_time(), Some(1_000_000_000));
                    release.send(()).unwrap();
                };
                tokio::select! {
                    biased;
                    _ = &mut delivery => panic!("delivery completed before FIFO release"),
                    () = unblock => delivery.await,
                }
            })
            .await
    });

    assert_eq!(outcome.delivered_batches, 1);
    assert!(std::fs::read_to_string(progress).unwrap().contains("2 0"));
    assert!(reader.join().unwrap().contains("1 0"));
}

#[test]
fn file_store_abort_is_idempotent_and_marks_run_killed() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let tracking_uri = format!("file://{}", root.display());

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&tracking_uri, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, control) = prepared.into_parts();
    handle.emit_histogram("request_latency", 1.0, None);
    handle.seal();
    let _outcome = run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));
    let abort = run_async(control.abort(Rc::new(aiperf_core::clock::SimClock::new())));
    let repeated = run_async(control.abort(Rc::new(aiperf_core::clock::SimClock::new())));

    assert_eq!(abort.termination_attempts, 1);
    assert_eq!(abort.termination_failures, 0);
    assert_eq!(repeated, abort);
    let meta = std::fs::read_to_string(one_run_dir(&root).join("meta.yaml")).unwrap();
    assert!(meta.contains("status: 5"), "aborted run must be KILLED");
}

#[test]
fn file_store_seal_leaves_run_active_for_final_export() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("mlruns");
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();
    let tracking_uri = format!("file://{}", root.display());

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&tracking_uri, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.seal();
    let _outcome = run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));
    let meta = std::fs::read_to_string(one_run_dir(&root).join("meta.yaml")).unwrap();
    assert!(
        meta.contains("status: 1"),
        "sealed live run must stay RUNNING"
    );
}

#[test]
fn rest_abort_is_idempotent_and_sends_one_killed_update() {
    let server = MockServer::start();
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&server.addr, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, control) = prepared.into_parts();
    handle.seal();
    let _outcome = run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));
    let abort = run_async(control.abort(Rc::new(aiperf_core::clock::SimClock::new())));
    let repeated = run_async(control.abort(Rc::new(aiperf_core::clock::SimClock::new())));

    assert_eq!(abort.termination_attempts, 1);
    assert_eq!(abort.termination_failures, 0);
    assert_eq!(repeated, abort);
    let updates: Vec<_> = server
        .requests()
        .into_iter()
        .filter(|request| request.path.contains("runs/update"))
        .collect();
    assert_eq!(updates.len(), 1);
    let body: serde_json::Value = serde_json::from_slice(&updates[0].body).unwrap();
    assert_eq!(body["status"], "KILLED");
}

#[test]
fn rest_seal_does_not_send_terminal_update() {
    let server = MockServer::start();
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&server.addr, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, _control) = prepared.into_parts();
    handle.seal();
    let _outcome = run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));
    assert!(
        !server
            .requests()
            .iter()
            .any(|request| request.path.contains("runs/update"))
    );
}

#[test]
fn rest_abort_termination_failure_is_warning_only_and_counted() {
    let server = MockServer::start_with(ExperimentState::UpdateFailure);
    let temp = tempfile::tempdir().unwrap();
    let artifact_dir = temp.path().join("artifacts");
    std::fs::create_dir_all(&artifact_dir).unwrap();

    let prepared = run_async(MlflowLiveService::prepare(
        live_config(&server.addr, &artifact_dir),
        Rc::new(aiperf_core::clock::SimClock::new()),
    ))
    .unwrap();
    let (service, handle, control) = prepared.into_parts();
    handle.seal();
    let _outcome = run_async(service.run(Rc::new(aiperf_core::clock::SimClock::new())));
    let abort = run_async(control.abort(Rc::new(aiperf_core::clock::SimClock::new())));

    assert_eq!(abort.termination_attempts, 1);
    assert_eq!(abort.termination_failures, 1);
    assert_eq!(
        server
            .requests()
            .iter()
            .filter(|request| request.path.contains("runs/update"))
            .count(),
        1
    );
}

#[test]
fn artifact_walk_excludes_only_private_stores() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    std::fs::create_dir(root.join("visible")).unwrap();
    std::fs::create_dir(root.join(".hidden")).unwrap();
    std::fs::create_dir(root.join(".aiperf-server-metrics-deadbeef")).unwrap();
    std::fs::write(root.join("visible/records.jsonl"), b"records").unwrap();
    std::fs::write(root.join(".hidden/outputs.json"), b"outputs").unwrap();
    std::fs::write(
        root.join(".aiperf-server-metrics-parquet-wire.jsonl"),
        b"wire",
    )
    .unwrap();
    std::fs::write(
        root.join(".aiperf-server-metrics-deadbeef/history.sqlite"),
        b"private",
    )
    .unwrap();

    let mut files = Vec::new();
    walk_files(root, root, &mut files);
    files.sort_by(|left, right| left.1.cmp(&right.1));

    assert_eq!(files.len(), 3);
    assert_eq!(
        files[0].1,
        Path::new(".aiperf-server-metrics-parquet-wire.jsonl")
    );
    assert_eq!(files[1].1, Path::new(".hidden/outputs.json"));
    assert_eq!(files[2].1, Path::new("visible/records.jsonl"));
}

#[test]
fn file_store_copy_failure_fails_instead_of_dropping_the_artifact() {
    let root = tempfile::tempdir().unwrap();
    let identity = MlflowRunIdentity {
        experiment: "aiperf".to_string(),
        run_id: "run-copy-failure".to_string(),
        run_name: "copy-failure".to_string(),
        parent_run_id: None,
        artifact_uri: String::new(),
    };
    let present = root.path().join("present.json");
    std::fs::write(&present, b"{}").unwrap();
    let artifacts = vec![
        ResolvedArtifact {
            source: present,
            artifact_path: "exports".to_string(),
            file_name: "present.json".to_string(),
        },
        ResolvedArtifact {
            source: root.path().join("vanished.json"),
            artifact_path: "exports".to_string(),
            file_name: "vanished.json".to_string(),
        },
    ];

    let error = file_store::copy_artifacts(root.path(), &identity, &artifacts)
        .expect_err("a planned artifact that cannot be copied must fail the export");

    assert!(
        format!("{error:#}").contains("vanished.json"),
        "the error names the artifact that was not stored: {error:#}"
    );
}
