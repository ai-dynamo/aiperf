// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden byte-contract tests for the AIPerf v1 summary sink.
//!
//! Fixtures pin indentation, field order, CRLF records, metric shapes, and
//! omission rules.

use super::*;
use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport};
use aiperf_core::model::report::export_config::GenaiPerfEnvelope;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportCounterStats;
use aiperf_core::model::report::report_output::ReportDistributionStats;
use aiperf_core::model::report::report_output::ReportError;
use aiperf_core::model::report::report_output::ReportGpuTelemetryFailure;
use aiperf_core::model::report::report_output::ReportGpuTelemetryStatus;
use aiperf_core::model::report::report_output::ReportScalarStats;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportValue;
use std::collections::BTreeMap;

/// A finite report value.
fn fin(value: f64) -> ReportValue {
    ReportValue::Finite(value)
}

/// Build a metric entry from one unlabeled series.
fn entry(metric_type: &'static str, unit: &str, stats: ReportStats) -> MetricEntry {
    MetricEntry {
        metric_type,
        unit: unit.to_owned(),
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

/// Build a distribution metric from its full stat set.
fn dist(
    unit: &str,
    count: usize,
    avg: Option<ReportValue>,
    min: Option<ReportValue>,
    max: Option<ReportValue>,
    std: Option<ReportValue>,
    percentiles: BTreeMap<String, ReportValue>,
) -> MetricEntry {
    entry(
        "distribution",
        unit,
        ReportStats::Distribution(ReportDistributionStats {
            count: Some(count),
            avg,
            min,
            max,
            std,
            sum: avg.map(|value| match value {
                ReportValue::Finite(avg) => fin(avg * count as f64),
                ReportValue::NonFinite(value) => ReportValue::NonFinite(value),
                ReportValue::Absent => ReportValue::Absent,
            }),
            percentiles,
        }),
    )
}

fn pcts(values: [f64; 9]) -> BTreeMap<String, ReportValue> {
    PERCENTILE_LABELS
        .iter()
        .zip(values)
        .map(|(label, value)| ((*label).to_owned(), fin(value)))
        .collect()
}

fn scalar(unit: &str, value: f64) -> MetricEntry {
    entry(
        "scalar",
        unit,
        ReportStats::Scalar(ReportScalarStats {
            count: Some(1),
            value: fin(value),
        }),
    )
}

fn counter(unit: &str, total: f64) -> MetricEntry {
    entry(
        "counter",
        unit,
        ReportStats::Counter(ReportCounterStats {
            total: fin(total),
            rate: None,
            rate_avg: None,
            rate_min: None,
            rate_max: None,
            rate_std: None,
        }),
    )
}

fn report_with(metrics: BTreeMap<String, MetricEntry>) -> NativeReport {
    let mut report = NativeReport::new(&AccumulatorSummary::new(), None);
    // Pin the version so the golden strings are stable across releases.
    report.aiperf_version = "0.0.0-test".to_owned();
    report.metrics = metrics;
    report.summary.was_cancelled = false;
    report
}

#[test]
fn summary_json_omits_only_genuine_adjusted_nonfinite_std() {
    let distribution = |std| {
        dist(
            "ms",
            2,
            Some(fin(1.0)),
            Some(fin(1.0)),
            Some(fin(1.0)),
            std,
            pcts([1.0; 9]),
        )
    };
    let report = report_with(BTreeMap::from([
        (
            "adj_request_latency".to_owned(),
            distribution(Some(ReportValue::NonFinite(f64::NAN))),
        ),
        (
            "request_latency".to_owned(),
            distribution(Some(ReportValue::NonFinite(f64::NAN))),
        ),
        (
            "adj_request_count".to_owned(),
            distribution(Some(ReportValue::NonFinite(f64::NAN))),
        ),
        (
            "adj_time_to_first_token".to_owned(),
            distribution(Some(fin(0.0))),
        ),
        (
            "adj_decode_duration".to_owned(),
            distribution(Some(fin(f64::NAN))),
        ),
        (
            "adj_inter_token_latency".to_owned(),
            distribution(Some(fin(f64::INFINITY))),
        ),
        (
            "adj_effective_latency".to_owned(),
            distribution(Some(fin(f64::NEG_INFINITY))),
        ),
    ]));

    let json: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    assert!(json["adj_request_latency"].get("std").is_none());
    for tag in [
        "adj_decode_duration",
        "adj_inter_token_latency",
        "adj_effective_latency",
    ] {
        assert!(
            json[tag].get("std").is_none(),
            "{tag} retained a non-finite adjusted std"
        );
    }
    assert!(
        json["request_latency"]
            .get("std")
            .is_some_and(Value::is_null)
    );
    assert!(
        json["adj_request_count"]
            .get("std")
            .is_some_and(Value::is_null)
    );
    assert_eq!(json["adj_time_to_first_token"]["std"], 0.0);
}

fn cfg(stem: Option<&str>) -> ExportConfig {
    ExportConfig {
        genai_perf: GenaiPerfExportConfig {
            enabled: true,
            // Both formats must be requested explicitly; `enabled` alone selects neither.
            json: true,
            csv: true,
            stem: stem.map(str::to_owned),
            envelope: GenaiPerfEnvelope::default(),
        },
        ..ExportConfig::default()
    }
}

/// Default-visibility shims: shadow the glob-imported renderers so fixtures
/// stay focused on the summary contract, not the developer visibility policy.
fn render_json(report: &dyn ReportView, cfg: &GenaiPerfExportConfig) -> anyhow::Result<String> {
    super::render_json(report, cfg, MetricVisibility::default())
}

fn render_csv(report: &dyn ReportView, cfg: &GenaiPerfExportConfig) -> anyhow::Result<String> {
    super::render_csv(report, cfg, MetricVisibility::default())
}

// Representative fixture covering distributions, scalars, counters, and
// filtering of internal metrics.
fn streaming_report() -> NativeReport {
    let metrics = BTreeMap::from([
        (
            "request_latency".to_owned(),
            dist(
                "ms",
                3,
                Some(fin(200.0)),
                Some(fin(100.0)),
                Some(fin(300.0)),
                Some(fin(50.25)),
                pcts([
                    101.0, 105.0, 110.0, 125.0, 150.0, 175.0, 190.0, 195.0, 199.0,
                ]),
            ),
        ),
        (
            "time_to_first_token".to_owned(),
            dist(
                "ms",
                3,
                Some(fin(10.0)),
                Some(fin(5.0)),
                Some(fin(15.0)),
                Some(fin(2.5)),
                pcts([5.5, 6.0, 6.5, 7.5, 10.0, 12.5, 14.0, 14.5, 14.9]),
            ),
        ),
        ("request_throughput".to_owned(), scalar("requests/sec", 4.0)),
        ("request_count".to_owned(), counter("requests", 3.0)),
        ("goodput".to_owned(), scalar("requests/sec", 2.0)),
        // INTERNAL flag -> dropped from both artifacts.
        ("min_request_timestamp".to_owned(), scalar("ns", 123.0)),
    ]);
    report_with(metrics)
}

#[test]
fn summary_observation_reuses_the_v1_projection_and_filters_internal_metrics() {
    let report = streaming_report();
    let observation = summary_observation(&report, MetricVisibility::default());

    assert!(!observation.metrics.contains_key("min_request_timestamp"));
    let latency = &observation.metrics["request_latency"];
    assert_eq!(latency.unit, "ms");
    assert_eq!(latency.stats[&SummaryStat::Avg], 200.0);
    assert_eq!(latency.stats[&SummaryStat::P99], 199.0);
    assert_eq!(latency.stats[&SummaryStat::Std], 50.25);
    assert_eq!(latency.stats[&SummaryStat::Count], 3.0);
    assert_eq!(latency.stats[&SummaryStat::Sum], 600.0);
    // Scalars carry avg only, like the reference scalar JSON result.
    assert_eq!(
        observation.metrics["request_throughput"].stats,
        BTreeMap::from([(SummaryStat::Avg, 4.0)])
    );
    assert_eq!(
        observation.metrics["request_count"].stats,
        BTreeMap::from([(SummaryStat::Avg, 3.0)])
    );
}

/// The run summary observation carries the oracle's `accuracy.*` rows.
///
/// The oracle materializes its accuracy summary into `ProfileResults.records`
/// from a dedicated channel, so its sweep-aggregate reader
/// (`local_executor` adopts every exported metric dict with a `unit` key, and
/// `aggregation/confidence.py` aggregates every `STAT_KEYS` stat) sees them.
/// The native observation must do the same, and it must not depend on the
/// report's metric map: `accuracy.unparsed` carries a retired, producer-less
/// `INTERNAL` catalog row, so a metric-map read would drop it even though the
/// oracle emits it.
#[test]
fn summary_observation_carries_accuracy_rows() {
    let report = accuracy_report_without_metric_rows();
    let observation = summary_observation(&report, MetricVisibility::default());

    // Oracle order is overall, tasks sorted, unparsed overall, unparsed tasks.
    let names: Vec<&str> = observation
        .metrics
        .keys()
        .map(String::as_str)
        .filter(|name| name.starts_with("accuracy."))
        .collect();
    assert_eq!(
        names,
        vec![
            "accuracy.overall",
            "accuracy.task.Algebra",
            "accuracy.task.Sailing",
            "accuracy.unparsed",
            "accuracy.unparsed.task.Algebra",
            "accuracy.unparsed.task.Sailing",
        ]
    );

    // Each row carries the evaluated population and the numerator, and no
    // ratio value: the oracle's accuracy `MetricResult` has no `avg`.
    assert_eq!(observation.metrics["accuracy.overall"].unit, "ratio");
    assert_eq!(
        observation.metrics["accuracy.overall"].stats,
        BTreeMap::from([(SummaryStat::Sum, 2.0), (SummaryStat::Count, 2.0)])
    );
    assert_eq!(
        observation.metrics["accuracy.unparsed"].stats,
        BTreeMap::from([(SummaryStat::Sum, 0.0), (SummaryStat::Count, 2.0)])
    );
    assert_eq!(
        observation.metrics["accuracy.task.Sailing"].stats,
        BTreeMap::from([(SummaryStat::Sum, 1.0), (SummaryStat::Count, 2.0)])
    );

    // Developer visibility changes nothing: the rows never come from the
    // catalog-gated metric map.
    let developer = summary_observation(
        &report,
        MetricVisibility {
            dev_mode: true,
            show_internal_metrics: true,
            show_experimental_metrics: false,
        },
    );
    assert_eq!(
        developer.metrics["accuracy.unparsed"].stats,
        observation.metrics["accuracy.unparsed"].stats
    );
}

/// A report carrying an accuracy analysis and no metric-map accuracy rows, so
/// the observation can only get them from the dedicated channel.
fn accuracy_report_without_metric_rows() -> NativeReport {
    use aiperf_core::model::report::accuracy_output::{
        AccuracyAnalysis, AccuracyRollup, AccuracySummary, TaskId,
    };

    let rollup = |n: usize, correct: usize, unparsed: usize| AccuracyRollup {
        n,
        correct_count: correct,
        unparsed_count: unparsed,
        ..AccuracyRollup::default()
    };
    let mut report = report_with(BTreeMap::new());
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

#[test]
fn json_matches_python_oracle_streaming_goodput() {
    let report = streaming_report();
    let json = render_json(&report, &cfg(None).genai_perf).unwrap();
    assert_eq!(json, include_str!("../golden/v1_streaming.json"));
    assert!(!json.contains("min_request_timestamp"));
}

#[test]
fn csv_matches_python_oracle_streaming_goodput() {
    let report = streaming_report();
    let csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
    let expected = "Metric,avg,min,max,sum,p1,p5,p10,p25,p50,p75,p90,p95,p99,std\r\n\
Request Latency (ms),200.00,100.00,300.00,600.00,101.00,105.00,110.00,125.00,150.00,175.00,190.00,195.00,199.00,50.25\r\n\
Time to First Token (ms),10.00,5.00,15.00,30.00,5.50,6.00,6.50,7.50,10.00,12.50,14.00,14.50,14.90,2.50\r\n\
\r\n\
Metric,Value\r\n\
Goodput (requests/sec),2.00\r\n\
Request Count,3.00\r\n\
Request Throughput (requests/sec),4.00\r\n";
    assert_eq!(csv, expected);
    assert!(!csv.contains("Minimum Request Timestamp"));
}

#[test]
fn non_finite_tail_is_null_in_json_and_blank_in_csv() {
    // avg / max / std / p99 / sum are present-but-non-finite in the native
    // report: JSON keeps the key as null and CSV deliberately renders an empty
    // cell under the accepted-different disposition.
    let mut percentiles = BTreeMap::new();
    percentiles.insert("p50".to_owned(), fin(150.0));
    percentiles.insert("p99".to_owned(), ReportValue::NonFinite(f64::NAN));
    let metrics = BTreeMap::from([(
        "request_latency".to_owned(),
        dist(
            "ms",
            2,
            Some(ReportValue::NonFinite(f64::NAN)),
            Some(fin(100.0)),
            Some(ReportValue::NonFinite(f64::NAN)),
            Some(ReportValue::NonFinite(f64::NAN)),
            percentiles,
        ),
    )]);
    let report = report_with(metrics);

    let json = render_json(&report, &cfg(None).genai_perf).unwrap();
    assert_eq!(json, include_str!("../golden/v1_nonfinite.json"));

    let csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
    let expected = "Metric,avg,min,max,sum,p1,p5,p10,p25,p50,p75,p90,p95,p99,std\r\n\
Request Latency (ms),,100.00,,,,,,,150.00,,,,,\r\n";
    assert_eq!(csv, expected);
}

/// A required statistic slot that no measurement filled is `ReportValue::Absent`
/// — a blank CSV cell — not `NonFinite(NaN)`. A non-finite *measurement* in the
/// same slot is also blank under the accepted-different summary CSV policy.
/// JSON cannot distinguish them: both serialize as `null`.
#[test]
fn absent_required_slot_is_blank_in_csv_not_nan() {
    let counter_with_total = |total: ReportValue| {
        entry(
            "counter",
            "requests",
            ReportStats::Counter(ReportCounterStats {
                total,
                rate: None,
                rate_avg: None,
                rate_min: None,
                rate_max: None,
                rate_std: None,
            }),
        )
    };

    let absent = report_with(BTreeMap::from([(
        "request_count".to_owned(),
        counter_with_total(ReportValue::Absent),
    )]));
    assert_eq!(
        render_csv(&absent, &cfg(None).genai_perf).unwrap(),
        "Metric,Value\r\nRequest Count,\r\n",
        "an unfilled required slot is a blank cell, never a fabricated `nan`"
    );
    let absent_json: Value =
        serde_json::from_str(&render_json(&absent, &cfg(None).genai_perf).unwrap()).unwrap();
    assert_eq!(
        absent_json["request_count"].get("avg"),
        Some(&Value::Null),
        "JSON keeps the required key present with null"
    );

    let non_finite = report_with(BTreeMap::from([(
        "request_count".to_owned(),
        counter_with_total(ReportValue::NonFinite(f64::INFINITY)),
    )]));
    assert_eq!(
        render_csv(&non_finite, &cfg(None).genai_perf).unwrap(),
        "Metric,Value\r\nRequest Count,\r\n",
        "a present non-finite measurement is blank under the accepted summary policy"
    );
}

/// The aggregate CSV byte-compares against the pinned oracle's real
/// `MetricsCsvExporter` output over identical metric inputs. The golden is
/// captured by driving the live exporter (real visibility filtering, tag-sorted
/// sections, CRLF records), and the fixture JSON carries the inputs. The one
/// accepted-different disposition: the oracle's CSV path has no
/// `scrub_non_finite`, so a present non-finite stat renders as the literal
/// `nan`, while native blanks non-finite cells (the
/// `non_finite_tail_is_null_in_json_and_blank_in_csv` behavior above). The
/// fixture's Inter Token Latency row exercises it; the assertion therefore
/// compares only after projecting those cells to the native blank form. The
/// summary CSV artifact is not byte-comparable to the oracle on a run that
/// carries a present non-finite stat. The disposition is recorded
/// as an accepted-different policy.
#[test]
fn csv_matches_oracle_exporter_bytes_modulo_documented_nonfinite_blank() {
    let fixture: Value =
        serde_json::from_str(include_str!("../golden/oracle_summary.csv.fixture.json")).unwrap();
    assert_eq!(
        fixture["provenance"]["oracle_revision"].as_str().unwrap(),
        "62510dc2b2d86a2d7a07be1a4eacdefb03369f89",
        "the CSV golden was not captured from the pinned oracle"
    );
    let golden = include_str!("../golden/oracle_summary.csv");
    bind_golden_provenance(&fixture, golden.as_bytes());
    // The divergence must actually be exercised: the oracle's Inter Token
    // Latency row carries present-but-non-finite stats as literal `nan` cells.
    let golden_itl = golden
        .lines()
        .find(|line| line.starts_with("Inter Token Latency (ms),"))
        .expect("golden must carry the non-finite Inter Token Latency row")
        .trim_end_matches('\r');
    let cells: Vec<&str> = golden_itl.split(',').collect();
    assert_eq!(
        cells.len(),
        15,
        "Metric header plus STAT_KEYS: {golden_itl}"
    );
    // Exactly avg, max, sum, p99, std (columns 1, 3, 4, 13, 14) are the
    // present-but-non-finite cells the oracle renders as literal `nan`.
    let nan_columns: Vec<usize> = cells
        .iter()
        .enumerate()
        .filter_map(|(index, cell)| (*cell == "nan").then_some(index))
        .collect();
    assert_eq!(
        nan_columns,
        [1, 3, 4, 13, 14],
        "the golden must exercise exactly the five non-finite cells: {golden_itl}"
    );
    let report = oracle_csv_fixture_report(&fixture);
    let csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
    let expected = golden
        .split_inclusive("\r\n")
        .map(|line| {
            if line.starts_with("Inter Token Latency (ms),") {
                line.replacen("nan", "", 5)
            } else {
                line.to_string()
            }
        })
        .collect::<String>();
    assert_eq!(
        csv, expected,
        "native CSV must equal the oracle except for the five documented blank cells"
    );
}

/// The summary JSON byte-compares against the pinned
/// oracle's real `MetricsJsonExporter` output over identical metric inputs
/// (live capture, exercising the exporter's real envelope assembly, registry
/// visibility filtering, and `to_json_result` projection), modulo the documented
/// schema-1.8 envelope differences: the `schema_version` token, the
/// `runtime_submission_invalid_reasons` field the 1.4 capture predates (it is a
/// declared `JsonExportData` field, spliced into its 1.6 position after
/// `was_cancelled`), and the release/config echo blocks (`aiperf_version`,
/// `input_config`, `run_info`) whose authoring fidelity is owned by the
/// canonical-authoring contract, not this gate.
#[test]
fn json_matches_live_oracle_exporter_modulo_documented_envelope() {
    let fixture: Value =
        serde_json::from_str(include_str!("../golden/oracle_summary.json.fixture.json")).unwrap();
    assert_eq!(
        fixture["provenance"]["oracle_revision"].as_str().unwrap(),
        "62510dc2b2d86a2d7a07be1a4eacdefb03369f89",
        "the summary JSON golden was not captured from the pinned oracle"
    );
    let golden = include_str!("../golden/oracle_summary.json");
    bind_golden_provenance(&fixture, golden.as_bytes());

    // Project the live oracle document into the documented native envelope:
    // schema 1.8 token, pinned test version, no config/run echo, and the
    // declared runtime_submission_invalid_reasons spliced into its reference
    // position after `was_cancelled` (the same projection the DTO-level
    // goldens' native_additions records).
    let mut projected: serde_json::Map<String, Value> = serde_json::from_str(golden).unwrap();
    assert_eq!(projected["schema_version"], "1.4", "oracle schema token");
    // shift_remove preserves document order; remove() would swap the tail.
    assert!(
        projected.shift_remove("input_config").is_some(),
        "the live capture must carry the config echo this gate excludes"
    );
    assert!(
        !projected.contains_key("run_info"),
        "the fixture runs without a run, so no run_info is expected"
    );
    projected["schema_version"] = Value::String("1.8".to_owned());
    projected["aiperf_version"] = Value::String("0.0.0-test".to_owned());
    assert!(
        !projected.contains_key("runtime_submission_invalid_reasons"),
        "the 1.4 capture predates the field this projection splices in"
    );
    // `runtime_submission_invalid_reasons` immediately follows `was_cancelled`
    // in the oracle's `JsonExportData` model.
    let mut reordered = serde_json::Map::new();
    for (key, value) in projected {
        let after_was_cancelled = key == "was_cancelled";
        reordered.insert(key, value);
        if after_was_cancelled {
            reordered.insert(
                "runtime_submission_invalid_reasons".to_owned(),
                Value::Array(Vec::new()),
            );
        }
    }
    let expected = serde_json::to_string_pretty(&reordered).unwrap();

    let report = oracle_csv_fixture_report(&fixture);
    let json = render_json(&report, &cfg(None).genai_perf).unwrap();
    assert_eq!(
        json, expected,
        "native summary JSON must equal the live oracle bytes modulo the documented envelope"
    );
}

/// Bind the committed golden bytes and the committed oracle source manifest
/// to the digests the capture recorded, so a stale or hand-edited golden
/// fails here rather than comparing against nothing.
fn bind_golden_provenance(fixture: &Value, golden_bytes: &[u8]) {
    use sha2::Digest;
    let provenance = &fixture["provenance"];
    assert_eq!(
        format!("{:x}", sha2::Sha256::digest(golden_bytes)),
        provenance["golden_sha256"].as_str().unwrap(),
        "golden bytes drifted from the recorded digest; regenerate with \
         generate_output_artifact_goldens.py"
    );
    let manifest = include_str!("../../../../../contracts/oracle-62510dc2b-manifest.json");
    assert_eq!(
        format!("{:x}", sha2::Sha256::digest(manifest.as_bytes())),
        provenance["oracle_source_manifest_sha256"]
            .as_str()
            .unwrap(),
        "the committed oracle source manifest does not match the capture's"
    );
}

/// Build the native report from the golden generator's committed fixture.
fn oracle_csv_fixture_report(fixture: &Value) -> NativeReport {
    // The oracle's CSV stats spell non-finite values literally; the fixture
    // records them as those spellings.
    let stat = |value: &Value| match value {
        Value::String(text) => match text.as_str() {
            "NaN" | "nan" => ReportValue::NonFinite(f64::NAN),
            "inf" | "Infinity" => ReportValue::NonFinite(f64::INFINITY),
            "-inf" | "-Infinity" => ReportValue::NonFinite(f64::NEG_INFINITY),
            other => panic!("unexpected non-finite fixture spelling {other:?}"),
        },
        Value::Number(number) => fin(number.as_f64().unwrap()),
        other => panic!("fixture stats are numbers or non-finite spellings: {other}"),
    };
    let mut metrics = BTreeMap::new();
    for metric in fixture["metrics"].as_array().unwrap() {
        let tag = metric["tag"].as_str().unwrap().to_owned();
        let unit = metric["unit"].as_str().unwrap();
        let entry = match metric["kind"].as_str().unwrap() {
            "distribution" => {
                let percentiles = PERCENTILE_LABELS
                    .iter()
                    .filter_map(|label| {
                        metric
                            .get(label)
                            .map(|value| ((*label).to_owned(), stat(value)))
                    })
                    .collect();
                dist(
                    unit,
                    metric["count"].as_u64().unwrap() as usize,
                    Some(stat(&metric["avg"])),
                    Some(stat(&metric["min"])),
                    Some(stat(&metric["max"])),
                    Some(stat(&metric["std"])),
                    percentiles,
                )
            }
            "scalar" => scalar(unit, metric["avg"].as_f64().unwrap()),
            "counter" => counter(unit, metric["avg"].as_f64().unwrap()),
            kind => panic!("unknown fixture metric kind {kind}"),
        };
        metrics.insert(tag, entry);
    }
    report_with(metrics)
}

#[test]
fn json_omits_unanchored_times_and_emits_cancelled_completion_status() {
    let mut report = streaming_report();
    report.summary.start_time = Some(4_164_000);
    report.summary.end_time = Some(5_000_000);
    report.summary.was_cancelled = true;
    let raw = render_json(&report, &cfg(None).genai_perf).unwrap();
    let json: Value = serde_json::from_str(&raw).unwrap();
    assert!(json.get("start_time").is_none());
    assert!(json.get("end_time").is_none());
    assert_eq!(json["is_complete"], false);
    assert_eq!(
        json["incomplete_reason"],
        "Run cancelled before all records were processed."
    );

    report.summary.start_time = Some(0);
    report.summary.end_time = None;
    report.summary.was_cancelled = false;
    let raw = render_json(&report, &cfg(None).genai_perf).unwrap();
    let json: Value = serde_json::from_str(&raw).unwrap();
    assert!(json.get("start_time").is_none());
    assert!(json.get("end_time").is_none());
    assert!(json.get("incomplete_reason").is_none());
    assert!(json.get("branch_stats").is_none());
    assert_eq!(json["is_complete"], true);
}

#[test]
fn json_marks_a_degraded_run_incomplete_and_prefers_its_reason_over_cancellation() {
    const REASON: &str = "distributed run lost 1 of 4 worker group(s) to the credit \
        issuer's liveness eviction: worker group 2 (holding 10 credit(s))";
    let mut report = streaming_report();
    report.summary.incomplete_reason = Some(REASON.to_owned());
    let raw = render_json(&report, &cfg(None).genai_perf).unwrap();
    let json: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(json["was_cancelled"], false);
    assert_eq!(json["is_complete"], false);
    assert_eq!(json["incomplete_reason"], REASON);

    // The degradation reason outranks the canned cancellation wording, matching
    // the oracle's precedence.
    report.summary.was_cancelled = true;
    let raw = render_json(&report, &cfg(None).genai_perf).unwrap();
    let json: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(json["is_complete"], false);
    assert_eq!(json["incomplete_reason"], REASON);
}

#[test]
fn json_dates_run_relative_times_through_the_run_utc_origin() {
    // Origin 2023-11-14T22:13:20Z; t = 4.1645 ms and 1.5 s after it.
    let origin_utc_ns = 1_700_000_000_000_000_000;
    let mut report = streaming_report();
    report.summary.run_origin_utc_ns = Some(origin_utc_ns);
    report.summary.start_time = Some(4_164_500);
    report.summary.end_time = Some(1_500_000_000);
    let raw = render_json(&report, &cfg(None).genai_perf).unwrap();
    let json: Value = serde_json::from_str(&raw).unwrap();
    let local = |micros: i64| {
        Local
            .timestamp_micros(micros)
            .single()
            .unwrap()
            .format("%Y-%m-%dT%H:%M:%S")
            .to_string()
    };
    // CPython `datetime.fromtimestamp(1700000000004164500 / 1_000_000_000)`
    // prints `.004164`: the correctly rounded quotient is 1700000000.0041645.
    let start = format!("{}.004164", local(origin_utc_ns / 1_000));
    let end = format!("{}.500000", local(origin_utc_ns / 1_000 + 1_500_000));
    assert_eq!(json["start_time"], start.as_str());
    assert_eq!(json["end_time"], end.as_str());
    let keys: Vec<&str> = json
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let at = |key: &str| keys.iter().position(|candidate| *candidate == key).unwrap();
    assert!(at("error_summary") < at("start_time") && at("start_time") < at("end_time"));

    // A whole-second instant drops the fraction, as `isoformat()` does.
    report.summary.start_time = Some(0);
    let json: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    assert_eq!(json["start_time"], local(origin_utc_ns / 1_000).as_str());

    // A fraction that rounds to 1_000_000 us carries into the next second,
    // matching CPython (`...20.9999998` -> `...21`).
    report.summary.start_time = Some(999_999_700);
    let json: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    assert_eq!(
        json["start_time"],
        local(origin_utc_ns / 1_000 + 1_000_000).as_str()
    );
}

#[test]
fn local_time_matches_cpython_int_division_rounding() {
    // (ns, CPython `datetime.fromtimestamp(ns / 1_000_000_000)` microseconds
    // under TZ=UTC). A double-rounded `(ns as f64) / 1e9` misses the last two.
    for (ns, micros) in [
        (1_700_000_000_004_164_500_i64, ".004164"),
        (1_730_257_678_620_673_558, ".620674"),
        (1_758_264_056_588_578_648, ".588579"),
    ] {
        let formatted = format_local_time(ns).unwrap();
        assert!(
            formatted.ends_with(micros),
            "{ns} formatted as {formatted}, CPython prints {micros}"
        );
        let whole_seconds = Local
            .timestamp_opt(ns / 1_000_000_000, 0)
            .single()
            .unwrap()
            .format("%Y-%m-%dT%H:%M:%S")
            .to_string();
        assert_eq!(formatted, format!("{whole_seconds}{micros}"));
    }
    assert_eq!(
        correctly_rounded_seconds(1_700_000_000_004_164_500),
        1_700_000_000.004_164_5
    );
    assert_eq!(correctly_rounded_seconds(0), 0.0);
    assert_eq!(correctly_rounded_seconds(1), 1e-9);
}

/// Oracle-derived: the expected bit patterns are CPython's
/// `struct.pack('>d', ns / 1_000_000_000)` (int/int true division, correctly
/// rounded). The negative cases are the ones a `(ns as f64) / 1e9` fallback
/// gets wrong: above 2^53 the integer conversion rounds first, so the double
/// rounding lands one ulp away from CPython.
#[test]
fn correctly_rounded_seconds_matches_cpython_signed_division() {
    for (ns, bits) in [
        (0_i64, 0x0000_0000_0000_0000_u64),
        (1, 0x3e11_2e0b_e826_d695),
        (-1, 0xbe11_2e0b_e826_d695),
        (-997_500, 0xbf50_57d1_782d_3847),
        (-1_000_000_000, 0xbff0_0000_0000_0000),
        (-1_500_000_000, 0xbff8_0000_0000_0000),
        (-1_700_000_000_004_164_500, 0xc1d9_54fc_4000_443b),
        (1_700_000_000_004_164_500, 0x41d9_54fc_4000_443b),
        (1_730_257_678_620_673_558, 0x41d9_c868_c3a7_b91e),
        (1_758_264_056_588_578_648, 0x41da_333e_be25_ab46),
        (-7_912_173_452_126_928_423, 0xc1fd_79a2_f8c2_07e6),
        (i64::MAX, 0x4201_2e0b_e826_d695),
        (i64::MIN, 0xc201_2e0b_e826_d695),
    ] {
        assert_eq!(
            correctly_rounded_seconds(ns).to_bits(),
            bits,
            "ns={ns} does not match CPython's correctly rounded quotient"
        );
    }
}

#[test]
fn non_streaming_report_omits_absent_streaming_metrics() {
    // No streaming metrics in the report -> none appear (the AIPerf exporters
    // are presence-driven; there is no genai-perf-style streaming skip list).
    let metrics = BTreeMap::from([
        (
            "request_latency".to_owned(),
            dist(
                "ms",
                1,
                Some(fin(120.0)),
                Some(fin(120.0)),
                Some(fin(120.0)),
                Some(fin(0.0)),
                pcts([120.0; 9]),
            ),
        ),
        ("request_throughput".to_owned(), scalar("requests/sec", 8.0)),
    ]);
    let report = report_with(metrics);

    let json = render_json(&report, &cfg(None).genai_perf).unwrap();
    assert!(!json.contains("time_to_first_token"));
    assert!(!json.contains("inter_token_latency"));
    // error_summary is always emitted (empty here); the sink is presence-driven.
    assert!(json.contains("\"error_summary\": []"));

    let csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
    assert!(!csv.contains("Time to First Token"));
}

#[test]
fn websocket_lag_distributions_render_only_when_present() {
    let report = report_with(BTreeMap::from([
        (
            "time_to_last_round_trip".to_owned(),
            dist(
                "ms",
                1,
                Some(fin(300.0)),
                Some(fin(300.0)),
                Some(fin(300.0)),
                Some(fin(0.0)),
                pcts([300.0; 9]),
            ),
        ),
        (
            "avg_round_trip_time".to_owned(),
            dist(
                "ms",
                1,
                Some(fin(250.0)),
                Some(fin(250.0)),
                Some(fin(250.0)),
                Some(fin(0.0)),
                pcts([250.0; 9]),
            ),
        ),
    ]));

    let json = render_json(&report, &cfg(None).genai_perf).unwrap();
    assert!(json.contains("time_to_last_round_trip"));
    assert!(json.contains("avg_round_trip_time"));
    let csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
    assert!(csv.contains("Time to Last Round Trip (ms),300"));
    assert!(csv.contains("Average Round Trip Time (ms),250"));

    let absent = report_with(BTreeMap::new());
    let json = render_json(&absent, &cfg(None).genai_perf).unwrap();
    assert!(!json.contains("round_trip"));
    let csv = render_csv(&absent, &cfg(None).genai_perf).unwrap();
    assert!(!csv.contains("Round Trip"));
}

#[test]
fn goodput_metric_present_regardless_of_flag() {
    // The v1 summary emits the goodput metric whenever the report carries it.
    let metrics = BTreeMap::from([("goodput".to_owned(), scalar("requests/sec", 1.5))]);
    let report = report_with(metrics);

    let json = render_json(&report, &cfg(None).genai_perf).unwrap();
    assert!(json.contains("\"goodput\": {"));
    assert!(json.contains("\"avg\": 1.5"));
}

#[test]
fn export_writes_both_aiperf_files_with_stemmed_names() {
    let report = streaming_report();
    let dir = std::env::temp_dir().join(format!("aiperf-genai-perf-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = cfg(None);

    GenaiPerfV1Exporter.export(&report, &dir, &config).unwrap();

    let json_path = dir.join("profile_export_aiperf.json");
    let csv_path = dir.join("profile_export_aiperf.csv");
    assert!(json_path.exists());
    assert!(csv_path.exists());
    assert_eq!(
        std::fs::read_to_string(&json_path).unwrap(),
        include_str!("../golden/v1_streaming.json")
    );
    assert!(std::fs::read_to_string(&csv_path).unwrap().contains("\r\n"));

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn export_writes_custom_stem_files_without_aiperf_infix() {
    // An authored stem never carries the `_aiperf` infix that only
    // an unset stem carries, matching Python's `ArtifactsConfig._base()`.
    let report = report_with(BTreeMap::new());
    let dir = std::env::temp_dir().join(format!(
        "aiperf-genai-perf-custom-stem-test-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let config = cfg(Some("myrun"));

    GenaiPerfV1Exporter.export(&report, &dir, &config).unwrap();

    assert!(dir.join("myrun.json").exists());
    assert!(dir.join("myrun.csv").exists());
    assert!(!dir.join("myrun_aiperf.json").exists());
    assert!(!dir.join("myrun_aiperf.csv").exists());

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn export_renames_both_files_under_an_explicit_default_stem() {
    // The oracle keys the rename on whether `prefix` is set, never on its
    // value: an authored `profile_export` stem writes `profile_export.json`,
    // not the default `profile_export_aiperf.json`.
    let report = report_with(BTreeMap::new());
    let dir = std::env::temp_dir().join(format!(
        "aiperf-genai-perf-explicit-default-stem-test-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let config = cfg(Some("profile_export"));

    GenaiPerfV1Exporter.export(&report, &dir, &config).unwrap();

    assert!(dir.join("profile_export.json").exists());
    assert!(dir.join("profile_export.csv").exists());
    assert!(!dir.join("profile_export_aiperf.json").exists());
    assert!(!dir.join("profile_export_aiperf.csv").exists());

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn floating_statistics_keep_two_decimals_even_at_zero() {
    assert_eq!(format_number(Some(128.0)), "128.00");
    assert_eq!(format_number(Some(0.0)), "0.00");
    assert_eq!(format_number(Some(-4.0)), "-4.00");
}

#[test]
fn csv_integer_counts_and_ratio_sums_do_not_round_through_f64() {
    let projected = project_stats(
        &ReportStats::Ratio(
            aiperf_core::model::report::report_output::ReportRatioStats {
                count: u64::MAX,
                sum: u64::MAX - 1,
                avg: fin(0.0),
                current: fin(0.0),
            },
        ),
        "%".to_owned(),
        "cache hit".to_owned(),
    )
    .unwrap();
    assert_eq!(format_stat_csv(&projected, "count"), u64::MAX.to_string());
    assert_eq!(
        format_stat_csv(&projected, "sum"),
        (u64::MAX - 1).to_string()
    );
    assert_eq!(format_stat_csv(&projected, "avg"), "0.00");
}

#[test]
fn format_number_renders_non_integral_values_with_two_decimals() {
    assert_eq!(format_number(Some(128.5)), "128.50");
    assert_eq!(format_number(Some(0.1)), "0.10");
}

#[test]
fn format_number_renders_absent_as_empty() {
    assert_eq!(format_number(None), "");
}

#[test]
fn private_summary_stem_resolver_keeps_announcements_and_written_files_aligned() {
    let report = report_with(BTreeMap::new());
    for stem in [None, Some("profile_export"), Some("custom")] {
        for (json, csv) in [(true, true), (true, false), (false, true)] {
            let dir = tempfile::tempdir().unwrap();
            let mut config = cfg(stem);
            config.genai_perf.json = json;
            config.genai_perf.csv = csv;
            GenaiPerfV1Exporter
                .export(&report, dir.path(), &config)
                .unwrap();
            let announced = GenaiPerfV1Exporter
                .announced_files(&report, &config)
                .into_iter()
                .map(|file| file.file_name)
                .collect::<std::collections::BTreeSet<_>>();
            let written = std::fs::read_dir(dir.path())
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect::<std::collections::BTreeSet<_>>();
            assert_eq!(announced, written, "{stem:?}: json={json}, csv={csv}");
            let base = stem.unwrap_or("profile_export_aiperf");
            assert_eq!(written.contains(&format!("{base}.json")), json);
            assert_eq!(written.contains(&format!("{base}.csv")), csv);
        }
    }
    for stem in [
        "",
        "../evil",
        "nested/name",
        "nested\\name",
        "nul\0name",
        // Windows drive/volume prefixes: `PathBuf::push` replaces the artifact
        // directory with them, so they must be refused on every platform.
        "C:foo",
        "C:",
        "c:bench",
        "C:\\foo",
        "foo:bar",
    ] {
        let config = cfg(Some(stem));
        let dir = tempfile::tempdir().unwrap();
        assert!(
            GenaiPerfV1Exporter
                .export(&report, dir.path(), &config)
                .is_err()
        );
        assert!(
            GenaiPerfV1Exporter
                .announced_files(&report, &config)
                .is_empty()
        );
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
}

#[test]
fn export_rejects_path_traversal_stem() {
    let report = report_with(BTreeMap::new());
    let dir = std::env::temp_dir();
    let config = cfg(Some("../evil"));
    assert!(GenaiPerfV1Exporter.export(&report, &dir, &config).is_err());
}

#[test]
fn empty_report_emits_only_scalar_top_level_fields() {
    let report = report_with(BTreeMap::new());
    let json = render_json(&report, &cfg(None).genai_perf).unwrap();
    assert!(json.contains("\"schema_version\": \"1.8\""));
    assert!(json.contains("\"aiperf_version\": \"0.0.0-test\""));
    assert!(json.contains("\"was_cancelled\": false"));
    // No metric objects.
    assert!(!json.contains("request_latency"));

    // No metrics -> both CSV sections empty -> empty file.
    let csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
    assert_eq!(csv, "");
}

#[test]
fn schema_1_6_keeps_declared_full_response_fields_and_runtime_reasons() {
    let report = report_with(BTreeMap::from([
        (
            "output_token_throughput_per_user".into(),
            scalar("tokens/sec", 2.0),
        ),
        ("full_decode_duration".into(), scalar("ms", 100.0)),
        (
            "full_response_inter_token_latency".into(),
            scalar("ms", 10.0),
        ),
        (
            "full_response_output_token_throughput_per_user".into(),
            scalar("tokens/sec", 100.0),
        ),
        ("output_sequence_length".into(), scalar("tokens", 10.0)),
    ]));
    let rendered = render_json(&report, &cfg(None).genai_perf).unwrap();
    // Pin native schema-1.8 rendering and the declared full-response field order.
    // Scalar payloads exercise layout only, not oracle statistic-shape parity.
    // The frozen 62510dc2b raw fixture predates these declared metric fields.
    assert_eq!(
        rendered,
        include_str!("../golden/v1_schema_1_6_scalar_layout.json")
    );
    let json: Value = serde_json::from_str(&rendered).unwrap();
    let keys = json
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    assert_eq!(
        keys,
        [
            "schema_version",
            "aiperf_version",
            "output_token_throughput_per_user",
            "full_decode_duration",
            "full_response_inter_token_latency",
            "full_response_output_token_throughput_per_user",
            "output_sequence_length",
            "was_cancelled",
            "runtime_submission_invalid_reasons",
            "is_complete",
            "error_summary",
        ]
    );
    assert_eq!(
        json["runtime_submission_invalid_reasons"],
        serde_json::json!([])
    );
    assert!(json.get("metadata").is_none());
}

#[test]
fn runtime_reasons_survive_a_same_named_custom_metric_in_declared_order() {
    let report = report_with(BTreeMap::from([
        (
            "runtime_submission_invalid_reasons".into(),
            scalar("requests", 999.0),
        ),
        ("custom_metric".into(), scalar("requests", 7.0)),
    ]));
    let mut config = cfg(None).genai_perf;
    config.envelope.runtime_submission_invalid_reasons = vec!["first".into(), "second".into()];

    let rendered = render_json(&report, &config).unwrap();
    // Aggregate readback must see the authoritative array, not the metric-shaped
    // value that could replace it during reference-extra insertion.
    let json: Value = serde_json::from_str(&rendered).unwrap();
    assert_eq!(
        json["runtime_submission_invalid_reasons"],
        serde_json::json!(["first", "second"])
    );
    assert_eq!(json["custom_metric"]["avg"], 7.0);
    let keys = json
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let position = |key: &str| keys.iter().position(|candidate| *candidate == key).unwrap();
    let cancelled = position("was_cancelled");
    let reasons = position("runtime_submission_invalid_reasons");
    let complete = position("is_complete");
    assert_eq!(reasons, cancelled + 1, "raw root keys: {keys:?}");
    assert_eq!(complete, reasons + 1, "raw root keys: {keys:?}");
}

#[test]
fn schema_1_6_metadata_folds_runtime_failure_without_a_run_info_alias() {
    let report = report_with(BTreeMap::new());
    let mut config = cfg(None).genai_perf;
    config.envelope.run_info =
        Some(serde_json::json!({"agentx": {"native_submission_valid": true}}));
    config.envelope.runtime_submission_invalid_reasons =
        vec!["insufficient_profile_metric_coverage".into()];
    config.envelope.metadata.insert(
        "dataset".into(),
        serde_json::json!({"source_type":"public_dataset","loader":"weka"}),
    );
    config.envelope.metadata.insert(
        "metric_duration_coverage".into(),
        serde_json::json!([{
            "phase_name":"profiling", "expected_duration_seconds":1800.0,
            "required_ratio":0.95,"ttft_ratio":0.944,"inter_token_latency_ratio":0.5,
        }]),
    );
    config.envelope.submission = Some(
        aiperf_core::model::report::aggregate_output::ScenarioSubmission {
            scenario: "inferencex-agentx-mvp".into(),
            submission_valid: true,
            submission_invalid_reasons: Vec::new(),
        },
    );
    let json: Value = serde_json::from_str(&render_json(&report, &config).unwrap()).unwrap();
    assert_eq!(json["metadata"]["submission_valid"], false);
    assert_eq!(
        json["metadata"]["submission_invalid_reasons"],
        serde_json::json!(["insufficient_profile_metric_coverage"])
    );
    assert_eq!(
        json["metadata"]["metric_duration_coverage"][0]["phase_name"],
        "profiling"
    );
    assert!(json["run_info"].get("agentx").is_none());
    assert_eq!(
        json["metadata"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        [
            "dataset",
            "metric_duration_coverage",
            "scenario",
            "submission_valid",
            "submission_invalid_reasons"
        ]
    );
}

#[test]
fn pooled_spec_decode_histogram_is_full_in_json_and_absent_from_csv() {
    let mut report = report_with(BTreeMap::new());
    report.pooled_spec_decode_acceptance_histogram =
        Some(BTreeMap::from([(0, 1), (8, 1), (12, 2)]));

    let json = render_json(&report, &cfg(None).genai_perf).unwrap();
    let value: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(
        value["pooled_spec_decode_acceptance_histogram"],
        serde_json::json!({"0": 1, "8": 1, "12": 2})
    );
    assert_eq!(render_csv(&report, &cfg(None).genai_perf).unwrap(), "");
}

#[test]
fn pooled_spec_decode_histogram_json_preserves_counts_past_u64() {
    let mut report = report_with(BTreeMap::new());
    report.pooled_spec_decode_acceptance_histogram =
        Some(BTreeMap::from([(0, u128::from(u64::MAX) + 1)]));

    let json = render_json(&report, &cfg(None).genai_perf).unwrap();
    assert!(json.contains("\"0\": 18446744073709551616"));
}

#[test]
fn absent_spec_decode_histogram_is_omitted_from_v1_json() {
    let json = render_json(&report_with(BTreeMap::new()), &cfg(None).genai_perf).unwrap();
    assert!(!json.contains("pooled_spec_decode_acceptance_histogram"));
}

fn gpu_series(gpu: &str, uuid: &str, endpoint: &str, stats: ReportStats) -> MetricSeries {
    MetricSeries {
        labels: Some(BTreeMap::from([
            ("gpu".to_owned(), gpu.to_owned()),
            ("gpu_uuid".to_owned(), uuid.to_owned()),
            ("model_name".to_owned(), "NVIDIA H200".to_owned()),
            ("platform".to_owned(), "nvidia".to_owned()),
            ("hostname".to_owned(), "localhost".to_owned()),
        ])),
        endpoint_url: Some(endpoint.to_owned()),
        stats,
        timeslices: Vec::new(),
    }
}

fn gauge_stats(avg: f64, min: f64, max: f64, std: f64) -> ReportStats {
    ReportStats::Distribution(ReportDistributionStats {
        count: Some(2),
        avg: Some(fin(avg)),
        min: Some(fin(min)),
        max: Some(fin(max)),
        std: Some(fin(std)),
        sum: None,
        percentiles: pcts([min, min, min, avg, avg, avg, max, max, max]),
    })
}

#[test]
fn default_dcgm_identity_projects_into_the_actual_summary() {
    const ENDPOINT: &str = "http://localhost:9400/metrics";
    let metrics = BTreeMap::from([(
        "nvidia_power_usage".to_owned(),
        MetricEntry {
            metric_type: "distribution",
            unit: "W".to_owned(),
            group: "default",
            higher_is_better: false,
            series: vec![gpu_series(
                "0",
                "GPU-A",
                ENDPOINT,
                gauge_stats(250.0, 200.0, 300.0, 20.0),
            )],
        },
    )]);
    let mut report = report_with(metrics);
    report.summary.gpu_telemetry = Some(ReportGpuTelemetryStatus {
        enabled: true,
        endpoints_configured: vec![ENDPOINT.to_string()],
        endpoints_reachable: vec![ENDPOINT.to_string()],
        ..Default::default()
    });

    let telemetry = render_telemetry_data(&report).expect("default telemetry present");
    let endpoints = telemetry["endpoints"].as_object().unwrap();
    assert!(endpoints.contains_key("localhost:9400"), "{endpoints:?}");
    assert_eq!(
        telemetry["summary"]["endpoints_configured"],
        serde_json::json!([ENDPOINT])
    );
    assert_eq!(
        telemetry["summary"]["endpoints_successful"],
        serde_json::json!([ENDPOINT])
    );
}

#[test]
fn telemetry_data_projects_gpu_series_grouped_by_endpoint_and_gpu() {
    const ENDPOINT: &str = "http://127.0.0.1:9400/dcgm1/metrics";
    let metrics = BTreeMap::from([
        (
            "nvidia_energy_consumption".to_owned(),
            MetricEntry {
                metric_type: "counter",
                unit: "MJ".to_owned(),
                group: "default",
                higher_is_better: false,
                series: vec![
                    gpu_series(
                        "0",
                        "GPU-A",
                        ENDPOINT,
                        ReportStats::Counter(ReportCounterStats {
                            total: fin(0.5),
                            rate: Some(fin(0.1)),
                            rate_avg: None,
                            rate_min: None,
                            rate_max: None,
                            rate_std: None,
                        }),
                    ),
                    gpu_series(
                        "1",
                        "GPU-B",
                        ENDPOINT,
                        ReportStats::Counter(ReportCounterStats {
                            total: fin(0.7),
                            rate: Some(fin(0.2)),
                            rate_avg: None,
                            rate_min: None,
                            rate_max: None,
                            rate_std: None,
                        }),
                    ),
                ],
            },
        ),
        (
            "nvidia_power_usage".to_owned(),
            MetricEntry {
                metric_type: "distribution",
                unit: "W".to_owned(),
                group: "default",
                higher_is_better: false,
                series: vec![
                    gpu_series(
                        "0",
                        "GPU-A",
                        ENDPOINT,
                        gauge_stats(300.0, 100.0, 500.0, 40.0),
                    ),
                    gpu_series(
                        "1",
                        "GPU-B",
                        ENDPOINT,
                        gauge_stats(320.0, 120.0, 520.0, 44.0),
                    ),
                ],
            },
        ),
        // A non-GPU request metric (unlabeled series) that must be excluded.
        ("request_latency".to_owned(), scalar("ms", 1.0)),
    ]);
    let mut report = report_with(metrics);

    let telemetry = render_telemetry_data(&report).expect("telemetry present");

    // One endpoint, keyed by the scheme-stripped, /metrics-trimmed display URL.
    let endpoints = telemetry["endpoints"].as_object().unwrap();
    assert_eq!(endpoints.len(), 1);
    let endpoint = &endpoints["127.0.0.1:9400/dcgm1"];

    let gpus = endpoint["gpus"].as_object().unwrap();
    assert_eq!(
        gpus.keys().collect::<Vec<_>>(),
        vec!["gpu_0", "gpu_1"],
        "GPUs keyed by index, first-seen order"
    );

    let gpu0 = &gpus["gpu_0"];
    assert_eq!(gpu0["gpu_index"], 0);
    assert_eq!(gpu0["gpu_name"], "NVIDIA H200");
    assert_eq!(gpu0["gpu_uuid"], "GPU-A");
    assert_eq!(gpu0["platform"], "nvidia");
    assert_eq!(gpu0["hostname"], "localhost");

    let gpu0_metrics = gpu0["metrics"].as_object().unwrap();
    // Report BTreeMap order is alphabetical: nvidia_energy_consumption before nvidia_power_usage.
    assert_eq!(
        gpu0_metrics.keys().collect::<Vec<_>>(),
        vec!["nvidia_energy_consumption", "nvidia_power_usage"]
    );

    // Gauge: {unit,avg,p1..p99,min,max,std,count}; no sum.
    let gauge = gpu0_metrics["nvidia_power_usage"].as_object().unwrap();
    assert_eq!(gauge["unit"], "W");
    assert_eq!(gauge["avg"], 300.0);
    assert_eq!(gauge["min"], 100.0);
    assert_eq!(gauge["max"], 500.0);
    assert_eq!(gauge["std"], 40.0);
    assert_eq!(gauge["count"], 2);
    assert_eq!(gauge["p50"], 300.0);
    assert!(!gauge.contains_key("sum"), "gauges never carry sum");

    // Counter: {unit,avg} only — the oracle reports a single delta value, not
    // a distribution, so min/max/sum stay absent rather than replaying the total.
    let counter = gpu0_metrics["nvidia_energy_consumption"]
        .as_object()
        .unwrap();
    assert_eq!(counter["unit"], "MJ");
    assert_eq!(counter["avg"], 0.5);
    assert!(!counter.contains_key("min"));
    assert!(!counter.contains_key("max"));
    assert!(!counter.contains_key("sum"));
    assert!(!counter.contains_key("std"));
    assert!(!counter.contains_key("count"));
    assert!(!counter.contains_key("p50"));

    // The CSV consumes the same population, with the oracle's identity/stat
    // columns and signal order (power before energy), not metric-name order.
    let csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
    assert!(csv.contains("\r\n\r\nEndpoint,GPU_Index,GPU_Name,GPU_UUID,Platform,Metric,avg,min,max,sum,p1,p5,p10,p25,p50,p75,p90,p95,p99,std,Hostname\r\n"));
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .from_reader(csv.as_bytes());
    let rows: Vec<_> = reader
        .records()
        .map(Result::unwrap)
        .filter(|row| row.get(0) == Some("127.0.0.1:9400/dcgm1"))
        .collect();
    assert_eq!(rows.len(), 4);
    assert_eq!(&rows[0][1], "0");
    assert_eq!(&rows[0][3], "GPU-A");
    assert_eq!(&rows[0][5], "NVIDIA GPU Power Usage (W)");
    assert_eq!(&rows[0][6], "300.00");
    assert_eq!(&rows[0][7], "100.00");
    assert_eq!(&rows[0][9], "");
    assert_eq!(&rows[0][20], "localhost");
    assert_eq!(&rows[1][5], "NVIDIA Energy Consumption (MJ)");
    assert_eq!(&rows[1][6], "0.50");
    assert_eq!(&rows[1][7], "");
    assert_eq!(&rows[2][3], "GPU-B");

    // The unlabeled request metric never leaks into telemetry.
    let telemetry_str = telemetry.to_string();
    assert!(!telemetry_str.contains("request_latency"));

    // Summary carries the raw (un-normalized) endpoint URL for configured/successful.
    let summary = &telemetry["summary"];
    assert_eq!(
        summary["endpoints_configured"],
        serde_json::json!([ENDPOINT])
    );
    assert_eq!(
        summary["endpoints_successful"],
        serde_json::json!([ENDPOINT])
    );
    assert!(summary.get("start_time").is_none());
    assert!(summary.get("end_time").is_none());

    // And the whole block is spliced into the top-level JSON before input_config.
    let json = render_json(&report, &cfg(None).genai_perf).unwrap();
    assert!(json.contains("\"telemetry_data\""));

    // An anchored run dates the telemetry summary with the same run times.
    report.summary.run_origin_utc_ns = Some(1_700_000_000_000_000_000);
    report.summary.start_time = Some(0);
    report.summary.end_time = Some(2_000_000_000);
    let summary = &render_telemetry_data(&report).unwrap()["summary"];
    let root: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    assert_eq!(summary["start_time"], root["start_time"]);
    assert_eq!(summary["end_time"], root["end_time"]);
    assert!(summary["end_time"].is_string());
    let header = crate::export::server_metrics::PhaseExportHeader {
        phase_index: 2,
        profiling_index: Some(1),
        phase_name: "second".to_owned(),
        phase_kind: "profiling".to_owned(),
        start_ns: Some(10),
        end_ns: Some(20),
        was_cancelled: false,
    };
    let content = phase_gpu_telemetry_json(&header, &report).unwrap();
    let phase: Value = serde_json::from_str(&content).unwrap();
    assert_eq!(phase["schema_version"], 1);
    assert_eq!(phase["phase"]["phase_index"], 2);
    assert_eq!(phase["phase"]["profiling_index"], 1);
    assert_eq!(phase["data"], render_telemetry_data(&report).unwrap());
    assert_eq!(phase["warnings"], serde_json::json!([]));
    assert!(content.starts_with("{\n  \"data\": {"));
    assert!(content.ends_with('\n'));
}

#[test]
fn telemetry_csv_preserves_nonfinite_tokens_that_json_projects_to_null() {
    const ENDPOINT: &str = "http://localhost:9400/metrics";
    let metrics = BTreeMap::from([(
        "nvidia_power_usage".to_owned(),
        MetricEntry {
            metric_type: "distribution",
            unit: "W".to_owned(),
            group: "default",
            higher_is_better: false,
            series: vec![gpu_series(
                "0",
                "GPU-A",
                ENDPOINT,
                ReportStats::Distribution(ReportDistributionStats {
                    count: Some(2),
                    avg: Some(ReportValue::NonFinite(f64::NAN)),
                    min: Some(ReportValue::Absent),
                    max: Some(ReportValue::NonFinite(f64::INFINITY)),
                    std: Some(ReportValue::NonFinite(f64::NEG_INFINITY)),
                    sum: None,
                    percentiles: BTreeMap::new(),
                }),
            )],
        },
    )]);
    let report = report_with(metrics);

    let telemetry = render_telemetry_data(&report).unwrap();
    let metric =
        &telemetry["endpoints"]["localhost:9400"]["gpus"]["gpu_0"]["metrics"]["nvidia_power_usage"];
    for key in ["avg", "min", "max", "std"] {
        assert_eq!(metric.get(key), Some(&Value::Null), "{key}");
    }

    let csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
    let row = csv
        .lines()
        .find(|line| line.starts_with("localhost:9400,"))
        .expect("GPU telemetry row");
    let cells: Vec<&str> = row.trim_end_matches('\r').split(',').collect();
    assert_eq!(cells[6], "nan", "avg: {row}");
    assert_eq!(cells[7], "", "required absent min: {row}");
    assert_eq!(cells[8], "inf", "max: {row}");
    assert_eq!(cells[19], "-inf", "std: {row}");
}

#[test]
fn authored_default_url_has_one_reachable_source_and_one_unreachable_failure() {
    const ENDPOINT: &str = "http://localhost:9400/metrics";
    let report_with_status = |status: ReportGpuTelemetryStatus| {
        let mut report = report_with(BTreeMap::from([(
            "nvidia_power_usage".to_owned(),
            MetricEntry {
                metric_type: "distribution",
                unit: "W".to_owned(),
                group: "default",
                higher_is_better: false,
                series: vec![gpu_series(
                    "0",
                    "GPU-A",
                    ENDPOINT,
                    gauge_stats(250.0, 200.0, 300.0, 240.0),
                )],
            },
        )]));
        report.summary.gpu_telemetry = Some(status);
        report
    };

    let reachable = report_with_status(ReportGpuTelemetryStatus {
        enabled: true,
        endpoints_configured: vec![ENDPOINT.to_string()],
        endpoints_reachable: vec![ENDPOINT.to_string()],
        failures: Vec::new(),
        ..Default::default()
    });
    let telemetry = render_telemetry_data(&reachable).unwrap();
    assert_eq!(
        telemetry["summary"]["endpoints_configured"],
        serde_json::json!([ENDPOINT])
    );
    assert_eq!(
        telemetry["summary"]["endpoints_successful"],
        serde_json::json!([ENDPOINT])
    );
    assert_eq!(telemetry["error_summary"], serde_json::json!([]));
    assert_eq!(telemetry["endpoints"].as_object().unwrap().len(), 1);
    let csv = render_csv(&reachable, &cfg(None).genai_perf).unwrap();
    let rows: Vec<&str> = csv
        .lines()
        .filter(|line| line.starts_with("localhost:9400,"))
        .collect();
    assert!(!rows.is_empty());
    assert_eq!(
        rows.len(),
        rows.iter().collect::<std::collections::BTreeSet<_>>().len(),
        "duplicate GPU rows: {rows:?}"
    );

    let mut unreachable = report_with_status(ReportGpuTelemetryStatus {
        enabled: false,
        endpoints_configured: vec![ENDPOINT.to_string()],
        endpoints_reachable: Vec::new(),
        failures: vec![ReportGpuTelemetryFailure {
            endpoint: ENDPOINT.to_string(),
            stage: "configure".to_string(),
            reason: "source_unavailable".to_string(),
            count: 1,
            phase_index: None,
        }],
        ..Default::default()
    });
    unreachable.metrics.clear();
    let telemetry = render_telemetry_data(&unreachable).unwrap();
    assert_eq!(
        telemetry["summary"]["endpoints_configured"],
        serde_json::json!([ENDPOINT])
    );
    assert_eq!(
        telemetry["summary"]["endpoints_successful"],
        serde_json::json!([])
    );
    assert_eq!(telemetry["error_summary"][0]["count"], 1);
    assert_eq!(telemetry["endpoints"], serde_json::json!({}));
}

#[test]
fn mixed_default_collision_preserves_authored_reachable_and_failing_occurrences() {
    const ENDPOINT: &str = "http://localhost:9400/metrics";
    const OTHER: &str = "http://gpu-node:9500/metrics";
    for implicit_miss_already_filtered in [false, true] {
        let configured = if implicit_miss_already_filtered {
            vec![ENDPOINT.to_string(), OTHER.to_string()]
        } else {
            vec![
                ENDPOINT.to_string(),
                ENDPOINT.to_string(),
                OTHER.to_string(),
            ]
        };
        let implicit_endpoints = if implicit_miss_already_filtered {
            Vec::new()
        } else {
            vec![ENDPOINT.to_string()]
        };
        let mut reachable = report_with(BTreeMap::new());
        reachable.summary.gpu_telemetry = Some(ReportGpuTelemetryStatus {
            enabled: true,
            endpoints_configured: configured.clone(),
            endpoints_reachable: vec![ENDPOINT.to_string(), OTHER.to_string()],
            failures: Vec::new(),
            implicit_dcgm_endpoints: implicit_endpoints.clone(),
            implicit_dcgm_unreachable: vec![ENDPOINT.to_string()],
            ..Default::default()
        });
        let telemetry = render_telemetry_data(&reachable).unwrap();
        assert_eq!(
            telemetry["summary"]["endpoints_configured"],
            serde_json::json!([ENDPOINT, OTHER]),
            "filtered={implicit_miss_already_filtered}"
        );
        assert_eq!(
            telemetry["summary"]["endpoints_successful"],
            serde_json::json!([ENDPOINT, OTHER])
        );
        assert_eq!(telemetry["error_summary"], serde_json::json!([]));

        let mut failing = report_with(BTreeMap::new());
        failing.summary.gpu_telemetry = Some(ReportGpuTelemetryStatus {
            enabled: true,
            endpoints_configured: configured,
            endpoints_reachable: vec![OTHER.to_string()],
            failures: vec![ReportGpuTelemetryFailure {
                endpoint: ENDPOINT.to_string(),
                stage: "configure".to_string(),
                reason: "source_unavailable".to_string(),
                count: 1,
                phase_index: None,
            }],
            implicit_dcgm_endpoints: implicit_endpoints,
            implicit_dcgm_unreachable: vec![ENDPOINT.to_string()],
            ..Default::default()
        });
        let telemetry = render_telemetry_data(&failing).unwrap();
        assert_eq!(
            telemetry["summary"]["endpoints_configured"],
            serde_json::json!([ENDPOINT, OTHER]),
            "filtered={implicit_miss_already_filtered}"
        );
        assert_eq!(
            telemetry["summary"]["endpoints_successful"],
            serde_json::json!([OTHER])
        );
        assert_eq!(telemetry["error_summary"][0]["count"], 1);
    }
}

#[test]
fn telemetry_error_summary_carries_retained_source_failures() {
    let mut report = report_with(BTreeMap::new());
    report.summary.gpu_telemetry = Some(ReportGpuTelemetryStatus {
        enabled: false,
        endpoints_configured: vec!["http://gpu-host:9400/metrics".to_string()],
        failures: Vec::new(),
        ..Default::default()
    });
    let failure = |endpoint: &str, stage: &str, reason: &str| ReportGpuTelemetryFailure {
        endpoint: endpoint.to_string(),
        stage: stage.to_string(),
        reason: reason.to_string(),
        count: 1,
        phase_index: None,
    };
    let status = report.summary.gpu_telemetry.as_mut().unwrap();
    // Deliberately record the lexicographically later source first. Native
    // ordering is deterministic, not a claim of cross-partition arrival order.
    status.record_failure(failure(
        "pynvml://localhost",
        "shutdown",
        "shutdown timed out",
    ));
    let repeated = failure(
        "http://gpu-host:9400/metrics",
        "configure",
        "source_unavailable",
    );
    status.record_failure(repeated.clone());
    status.record_failure(repeated);

    let telemetry = render_telemetry_data(&report).expect("degraded telemetry still exports");
    assert_eq!(
        telemetry["error_summary"],
        serde_json::json!([
            {
                "error_details": {
                    "type": "GpuTelemetrySourceUnavailable",
                    "message": "http://gpu-host:9400/metrics at configure: source_unavailable",
                },
                "count": 2,
            },
            {
                "error_details": {
                    "type": "GpuTelemetryShutdownError",
                    "message": "pynvml://localhost at shutdown: shutdown timed out",
                },
                "count": 1,
            },
        ])
    );
    // The summary JSON the operator reads carries the same rows, so a degraded
    // run cannot present itself as clean.
    let json: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    assert_eq!(
        json["telemetry_data"]["error_summary"],
        telemetry["error_summary"]
    );
}

#[test]
fn telemetry_error_summary_filters_only_implicit_configure_misses() {
    let default0 = "http://localhost:9400/metrics";
    let default1 = "http://localhost:9401/metrics";
    let failure = |endpoint: &str, stage: &str, count: usize| ReportGpuTelemetryFailure {
        endpoint: endpoint.to_string(),
        stage: stage.to_string(),
        reason: "source_unavailable".to_string(),
        count,
        phase_index: None,
    };

    let mut implicit_only = report_with(BTreeMap::new());
    implicit_only.summary.gpu_telemetry = Some(ReportGpuTelemetryStatus {
        enabled: false,
        failures: vec![
            failure(default0, "configure", 1),
            failure(default1, "configure", 1),
        ],
        implicit_dcgm_unreachable: vec![default0.to_string(), default1.to_string()],
        ..Default::default()
    });
    let telemetry = render_telemetry_data(&implicit_only).unwrap();
    assert_eq!(telemetry["error_summary"], serde_json::json!([]));
    assert_eq!(
        telemetry["summary"]["endpoints_configured"],
        serde_json::json!([])
    );

    let mut hand_built_implicit_only = report_with(BTreeMap::new());
    hand_built_implicit_only.summary.gpu_telemetry = Some(ReportGpuTelemetryStatus {
        enabled: false,
        endpoints_configured: vec![default0.to_string(), default0.to_string()],
        failures: vec![failure(default0, "configure", 2)],
        implicit_dcgm_endpoints: vec![default0.to_string(), default0.to_string()],
        implicit_dcgm_unreachable: vec![default0.to_string(), default0.to_string()],
        ..Default::default()
    });
    let telemetry = render_telemetry_data(&hand_built_implicit_only).unwrap();
    assert_eq!(telemetry["error_summary"], serde_json::json!([]));

    let authored = "http://gpu-host:9400/metrics";
    for (reachable, implicit_occurrences) in [(Vec::new(), 1), (vec![default0], 2)] {
        let mut configured = vec![default0.to_string(); implicit_occurrences + 1];
        configured.push(authored.to_string());
        let mut mixed = report_with(BTreeMap::new());
        mixed.summary.gpu_telemetry = Some(ReportGpuTelemetryStatus {
            enabled: !reachable.is_empty(),
            endpoints_configured: configured,
            endpoints_reachable: reachable
                .iter()
                .map(|endpoint| (*endpoint).to_string())
                .collect(),
            failures: vec![
                failure(authored, "configure", 1),
                failure(default0, "baseline", 1),
                // One implicit configure miss and one authored configure failure
                // share this grouped row. Their occurrence provenance is
                // ambiguous, so the whole group remains visible.
                failure(default0, "configure", 2),
            ],
            implicit_dcgm_endpoints: vec![default0.to_string(); implicit_occurrences],
            implicit_dcgm_unreachable: vec![default0.to_string()],
            ..Default::default()
        });
        let telemetry = render_telemetry_data(&mixed).unwrap();
        assert_eq!(
            telemetry["error_summary"],
            serde_json::json!([
                {
                    "error_details": {
                        "type": "GpuTelemetrySourceUnavailable",
                        "message": "http://gpu-host:9400/metrics at configure: source_unavailable",
                    },
                    "count": 1,
                },
                {
                    "error_details": {
                        "type": "GpuTelemetrySourceError",
                        "message": "http://localhost:9400/metrics at baseline: source_unavailable",
                    },
                    "count": 1,
                },
                {
                    "error_details": {
                        "type": "GpuTelemetrySourceUnavailable",
                        "message": "http://localhost:9400/metrics at configure: source_unavailable",
                    },
                    "count": 2,
                },
            ]),
            "reachable={reachable:?} implicit_occurrences={implicit_occurrences}"
        );
    }
}

#[test]
fn telemetry_data_empty_envelope_when_lifecycle_ran_without_gpu_series() {
    let metrics = BTreeMap::from([("request_latency".to_owned(), scalar("ms", 1.0))]);
    let mut report = report_with(metrics);
    assert!(render_telemetry_data(&report).is_none());
    let json = render_json(&report, &cfg(None).genai_perf).unwrap();
    assert!(!json.contains("telemetry_data"));
    assert!(
        !render_csv(&report, &cfg(None).genai_perf)
            .unwrap()
            .contains("Endpoint")
    );
    report.summary.gpu_telemetry = Some(Default::default());
    let telemetry = render_telemetry_data(&report).expect("completed telemetry lifecycle envelope");
    assert_eq!(
        telemetry,
        serde_json::json!({
            "summary": {"endpoints_configured": [], "endpoints_successful": []},
            "endpoints": {},
            "error_summary": [],
        })
    );
    let json: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    assert_eq!(json["telemetry_data"], telemetry);
    assert_eq!(
        telemetry
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["summary", "endpoints", "error_summary"]
    );
    report.summary.run_origin_utc_ns = Some(1_700_000_000_000_000_000);
    report.summary.start_time = Some(9_000_000_000);
    report.summary.end_time = Some(10_000_000_000);
    report.summary.gpu_telemetry_start_utc_ns = Some(1_700_000_000_001_000_000);
    report.summary.gpu_telemetry_end_utc_ns = Some(1_700_000_000_002_000_000);
    let dated = render_telemetry_data(&report).unwrap();
    assert_eq!(
        dated["summary"]["start_time"],
        format_local_time(1_700_000_000_001_000_000).unwrap()
    );
    assert_eq!(
        dated["summary"]["end_time"],
        format_local_time(1_700_000_000_002_000_000).unwrap()
    );
    assert_ne!(dated["summary"]["start_time"], run_times(&report)[0].1);
    assert_eq!(
        dated["summary"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        [
            "endpoints_configured",
            "endpoints_successful",
            "start_time",
            "end_time"
        ]
    );
    let status = report.summary.gpu_telemetry.as_mut().unwrap();
    status.endpoints_configured = vec![
        "https://authored.invalid:9400#gpu-source-2".into(),
        "http://localhost:9400/metrics".into(),
        "http://localhost:9401/metrics".into(),
    ];
    status.endpoints_reachable = vec!["http://localhost:9401/metrics".into()];
    let filtered = render_telemetry_data(&report).unwrap();
    assert_eq!(
        filtered["summary"]["endpoints_configured"],
        serde_json::json!([
            "https://authored.invalid:9400#gpu-source-2",
            "http://localhost:9401/metrics"
        ])
    );
    assert_eq!(
        filtered["summary"]["endpoints_successful"],
        serde_json::json!(["http://localhost:9401/metrics"])
    );
    assert_eq!(filtered["endpoints"], serde_json::json!({}));
    assert!(
        render_csv(&report, &cfg(None).genai_perf)
            .unwrap()
            .contains("Endpoint")
    );
}

#[test]
fn telemetry_csv_retains_custom_zero_and_optional_identity_columns() {
    let endpoint = "http://localhost:9400/metrics";
    let mut first = gpu_series("0", "GPU-A", endpoint, gauge_stats(0.0, 0.0, 0.0, 0.0));
    first
        .labels
        .as_mut()
        .unwrap()
        .insert("hostname".into(), "rack,one".into());
    let mut second = gpu_series("1", "GPU-B", endpoint, gauge_stats(0.0, 0.0, 0.0, 0.0));
    second.labels.as_mut().unwrap().remove("hostname");
    let invalid = gpu_series(
        "-1",
        "GPU-invalid",
        endpoint,
        gauge_stats(0.0, 0.0, 0.0, 0.0),
    );
    let report = report_with(BTreeMap::from([(
        "sm_clock".into(),
        MetricEntry {
            metric_type: "distribution",
            unit: "GHz".into(),
            group: "default",
            higher_is_better: false,
            series: vec![first, second, invalid],
        },
    )]));
    let csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
    assert!(csv.starts_with("\r\n\r\nEndpoint,"));
    assert!(csv.contains("sm_clock (GHz),0.00,0.00,0.00,"));
    assert!(csv.contains("\"rack,one\"\r\n"));
    assert!(csv.contains(",None\r\n"));
    assert!(!csv.contains("GPU-invalid"));
    assert!(!csv.contains("Namespace"));
    assert!(!csv.contains("Pod Name"));
}

/// Every declared id resolves in the metric catalog.
///
/// `JSON_METRIC_ORDER` is a hand-written list of catalog spellings that
/// controls v1 field order. A typo or a renamed metric does not fail --
/// the entry simply never matches, and the metric silently drops to the
/// alphabetical extras at the end of the document.
#[test]
fn declared_json_metric_order_resolves_in_the_catalog() {
    for id in super::JSON_METRIC_ORDER {
        assert!(
            MetricTagId::resolve(id).is_some(),
            "JSON_METRIC_ORDER entry {id:?} is not a catalog metric id"
        );
    }
    let mut seen = std::collections::HashSet::new();
    for id in super::JSON_METRIC_ORDER {
        assert!(seen.insert(*id), "JSON_METRIC_ORDER lists {id:?} twice");
    }
}

/// Python `MetricsJsonExporter` AGENTIC_REPLAY skip-path merge, driven from a real
/// accumulator: the profiling skip count becomes `context_overflow_count` (no
/// metric-path overflow) plus `skipped_context_overflow_count`, and the warmup skip
/// count is appended to `warmup_metrics` as `context_overflow_count`.
#[test]
fn skipped_context_overflow_is_merged_into_the_summary_json() {
    use crate::metrics::MetricsAccumulator;
    use aiperf_core::model::metrics::ingest::ModelEndpoint;
    use aiperf_core::model::metrics::{ExportContext, Phase, RecordIngest, RunOutcome};
    // Production shape: a labeled model/endpoint dimension, so every metric's
    // labeled inference series selects the aggregate instead of colliding
    // with a duplicate unlabeled one.
    let labeled = |mut record: RecordIngest| {
        record.dimensions = ModelEndpoint {
            endpoint_url: Some("https://endpoint-a/v1/chat/completions".to_string()),
            model: Some("model-a".to_string()),
        };
        record
    };
    let skipped = |start: i64, phase: Phase| {
        let mut record = RecordIngest::minimal(start, start + 10, phase);
        record.errored = true;
        record.context_overflow = true;
        record.context_overflow_skip = true;
        labeled(record)
    };
    let mut accumulator = MetricsAccumulator::new();
    accumulator.process_record(&labeled(RecordIngest::minimal(0, 10, Phase::Profiling)));
    accumulator.process_record(&skipped(20, Phase::Profiling));
    accumulator.process_record(&skipped(30, Phase::Profiling));
    accumulator.process_record(&skipped(40, Phase::Warmup));
    let outcome = RunOutcome {
        warmup: Some(accumulator.export_results(&ExportContext::phase(Phase::Warmup))),
        ..RunOutcome::default()
    };
    let report = NativeReport::from_outcome(
        &accumulator.export_results(&ExportContext::phase(Phase::Profiling)),
        &outcome,
    );
    assert_eq!(report.skipped_context_overflow_count, 2);

    let json: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    let expected = serde_json::json!({"unit": "requests", "avg": 2.0});
    assert_eq!(json["skipped_context_overflow_count"], expected);
    assert_eq!(json["context_overflow_count"]["avg"], 2.0);
    assert_eq!(json["warmup_metrics"]["context_overflow_count"]["avg"], 1.0);
    assert!(json["error_summary"].as_array().unwrap().is_empty());
}

/// Composed construction+export proof for the single-layer skip fold: a
/// NativeReporter-built report with one in-metric classified overflow and one
/// skip-path overflow folds once at construction. The exporter and the
/// submission inputs must render that folded count unchanged, never adding
/// the skip count a second time.
#[test]
fn composed_native_fold_is_not_added_a_second_time() {
    use crate::metrics::MetricsAccumulator;
    use aiperf_core::model::metrics::ingest::ModelEndpoint;
    use aiperf_core::model::metrics::{ExportContext, Phase, RecordIngest, RunOutcome};
    let classified = |start: i64| {
        let mut record = RecordIngest::minimal(start, start + 10, Phase::Profiling);
        record.errored = true;
        record.context_overflow = true;
        // Production shape: a labeled model/endpoint dimension, so the
        // metric's labeled inference series selects the aggregate instead of
        // colliding with a duplicate unlabeled one.
        record.dimensions = ModelEndpoint {
            endpoint_url: Some("https://endpoint-a/v1/chat/completions".to_string()),
            model: Some("model-a".to_string()),
        };
        record
    };
    let skipped = |start: i64| {
        let mut record = classified(start);
        record.context_overflow_skip = true;
        record
    };
    let mut accumulator = MetricsAccumulator::new();
    accumulator.process_record(&classified(0));
    accumulator.process_record(&skipped(20));
    let profiling_summary = accumulator.export_results(&ExportContext::phase(Phase::Profiling));
    // The in-metric classified record counts once; the skip-path record only
    // feeds the side channel.
    assert_eq!(
        profiling_summary.finite_value(MetricTagId::ContextOverflowCount),
        Some(1.0),
        "the classified overflow is one in-metric count"
    );
    assert_eq!(
        profiling_summary.skipped_context_overflow_count(),
        1,
        "the skip-path overflow is one side-channel count"
    );
    let report = NativeReport::from_outcome(&profiling_summary, &RunOutcome::default());
    // The construction fold: 1 in-metric + 1 skipped = 2 on the aggregate
    // series, ahead of the labeled inference series.
    let folded = report
        .metrics()
        .get("context_overflow_count")
        .expect("the fold produces a context_overflow_count entry");
    let ReportStats::Counter(stats) = &folded.series[0].stats else {
        panic!("a count is counter-shaped: {folded:?}")
    };
    assert_eq!(
        stats.total,
        ReportValue::Finite(2.0),
        "the fold adds the skip count once: {folded:?}"
    );
    assert_eq!(report.skipped_context_overflow_count, 1);
    let json: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    assert_eq!(
        json["context_overflow_count"]["avg"], 2.0,
        "construction folds 1 in-metric + 1 skipped once: {json}"
    );
    assert_eq!(json["skipped_context_overflow_count"]["avg"], 1.0);
    let mut envelope = cfg(None).genai_perf.envelope;
    envelope.submission = Some(
        aiperf_core::model::report::aggregate_output::ScenarioSubmission {
            scenario: "inferencex-agentx-mvp".into(),
            submission_valid: true,
            submission_invalid_reasons: Vec::new(),
        },
    );
    let inputs = run_submission_inputs(&report, &envelope).unwrap();
    assert_eq!(
        inputs.context_overflow_count, 2,
        "the submission reads the already-folded metric, not a second merge"
    );
    assert_eq!(
        inputs.total_responses, 2,
        "the one in-metric error plus the one skipped response"
    );
}

/// A report's metric-path `context_overflow_count` renders unchanged — the
/// skip fold happened at construction — the skip side channel still
/// publishes, and a run with no skips emits neither key.
#[test]
fn skipped_context_overflow_passes_through_and_publishes_the_side_channel() {
    let mut report = report_with(BTreeMap::from([(
        "context_overflow_count".to_owned(),
        counter("requests", 1.0),
    )]));
    let plain: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    assert!(plain.get("skipped_context_overflow_count").is_none());
    let metric_path = plain["context_overflow_count"].clone();

    report.skipped_context_overflow_count = 3;
    let rendered: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    assert_eq!(
        rendered["context_overflow_count"], metric_path,
        "the exporter renders the already-folded metric, never a second merge"
    );
    assert_eq!(rendered["skipped_context_overflow_count"]["avg"], 3.0);
}

#[test]
fn submission_inputs_keep_counts_and_reason_channels_unevaluated() {
    let mut report = report_with(BTreeMap::from([
        ("request_count".into(), counter("requests", 9.0)),
        ("error_request_count".into(), counter("requests", 1.0)),
        // The construction-folded value: one in-metric overflow plus the two
        // skips carried on the side channel below.
        ("context_overflow_count".into(), counter("requests", 3.0)),
    ]));
    report.skipped_context_overflow_count = 2;
    let mut envelope = cfg(None).genai_perf.envelope;
    envelope.submission = Some(
        aiperf_core::model::report::aggregate_output::ScenarioSubmission {
            scenario: "inferencex-agentx-mvp".into(),
            submission_valid: true,
            submission_invalid_reasons: Vec::new(),
        },
    );
    envelope.runtime_submission_invalid_reasons =
        vec!["insufficient_profile_metric_coverage".into()];
    let inputs = run_submission_inputs(&report, &envelope).unwrap();
    assert_eq!(inputs.total_responses, 12);
    assert_eq!(inputs.context_overflow_count, 3);
    assert!(inputs.validator_submission.submission_valid);
    assert!(
        inputs
            .validator_submission
            .submission_invalid_reasons
            .is_empty()
    );
    assert_eq!(
        inputs.runtime_invalid_reasons,
        vec!["insufficient_profile_metric_coverage"]
    );
    let verdict = inputs.evaluate(0.01);
    assert_eq!(
        verdict.submission_invalid_reasons,
        vec![
            "context_overflow_rate_exceeded",
            "insufficient_profile_metric_coverage"
        ]
    );
    assert!(run_submission_inputs(&report, &cfg(None).genai_perf.envelope).is_none());
}

/// An unlabeled run's folded count survives projection ambiguity: ambiguity
/// across unlabeled inference series suppresses the catalog metric, but the
/// submission reads the aggregate's total rather than losing the fold.
#[test]
fn submission_reads_the_folded_aggregate_when_unlabeled_series_are_ambiguous() {
    let mut ambiguous = counter("requests", 3.0);
    // A second unlabeled series beside the aggregate: the selection rule
    // cannot pick, so the catalog metric does not project.
    ambiguous.series.push(MetricSeries {
        labels: None,
        endpoint_url: None,
        stats: ReportStats::Counter(ReportCounterStats {
            total: fin(1.0),
            rate: None,
            rate_avg: None,
            rate_min: None,
            rate_max: None,
            rate_std: None,
        }),
        timeslices: Vec::new(),
    });
    let mut report = report_with(BTreeMap::from([(
        "context_overflow_count".into(),
        ambiguous,
    )]));
    report.skipped_context_overflow_count = 2;
    let mut envelope = cfg(None).genai_perf.envelope;
    envelope.submission = Some(
        aiperf_core::model::report::aggregate_output::ScenarioSubmission {
            scenario: "inferencex-agentx-mvp".into(),
            submission_valid: true,
            submission_invalid_reasons: Vec::new(),
        },
    );
    let inputs = run_submission_inputs(&report, &envelope).unwrap();
    assert_eq!(
        inputs.context_overflow_count, 3,
        "the folded aggregate total (1 in-metric + 2 skips) survives ambiguity"
    );
    assert_eq!(
        inputs.total_responses, 2,
        "the two skips still count toward attempted responses"
    );
    let rendered: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    assert_eq!(
        rendered["context_overflow_count"],
        serde_json::json!({"unit": "requests", "avg": 3.0}),
        "the accepted contract folds the aggregate into the summary even when \
         the projection is ambiguous — never re-merged: {rendered}"
    );
    assert_eq!(
        rendered["skipped_context_overflow_count"]["avg"], 2.0,
        "the raw skip count still publishes: {rendered}"
    );
}

#[test]
fn developer_visibility_admits_internal_and_experimental_summary_metrics() {
    let metrics = BTreeMap::from([
        ("request_latency".to_owned(), scalar("ms", 1.0)),
        ("credit_drop_latency".to_owned(), scalar("ms", 2.0)),
        ("stream_setup_latency".to_owned(), scalar("ms", 3.0)),
    ]);
    let report = report_with(metrics);
    let genai = &cfg(None).genai_perf;
    let render = |visibility| {
        (
            super::render_json(&report, genai, visibility).unwrap(),
            super::render_csv(&report, genai, visibility).unwrap(),
        )
    };

    let (json, csv) = render(MetricVisibility::default());
    assert!(json.contains("\"request_latency\""));
    assert!(!json.contains("credit_drop_latency"));
    assert!(!json.contains("stream_setup_latency"));
    assert!(!csv.contains("Credit Drop Latency"));

    let (json, csv) = render(MetricVisibility {
        dev_mode: true,
        show_internal_metrics: true,
        show_experimental_metrics: false,
    });
    assert!(json.contains("\"credit_drop_latency\""));
    assert!(!json.contains("stream_setup_latency"));
    assert!(csv.contains("Credit Drop Latency"));

    let (json, _) = render(MetricVisibility {
        dev_mode: true,
        show_internal_metrics: false,
        show_experimental_metrics: true,
    });
    assert!(!json.contains("credit_drop_latency"));
    assert!(json.contains("\"stream_setup_latency\""));
}

#[test]
fn branch_stats_serializes_in_oracle_field_order() {
    // Oracle wire contract: `branch_stats` keys render in the oracle's
    // BranchStats field order. The
    // struct's declaration order is that pinned order and aiperf-results
    // enables serde_json preserve_order, so the serde_json::to_value inside
    // merge_branch_stats emits keys in oracle order. Values are distinct per
    // field (1..=12 in declaration order), so any reorder — including an
    // adjacent swap — or drop shows up under the wrong key. Pin the exact
    // rendered object so a field-order drift fails here.
    let stats = BranchStats {
        children_spawned: 1,
        children_completed: 2,
        children_errored: 3,
        children_truncated: 4,
        children_delayed: 5,
        parents_suspended: 6,
        parents_resumed: 7,
        parents_failed_due_to_child_error: 8,
        joins_suppressed: 9,
        joins_abandoned: 10,
        graphs_admitted: 11,
        graphs_completed_to_end: 12,
    };
    let mut root = Map::new();
    merge_branch_stats(&mut root, Some(&stats)).unwrap();
    assert_eq!(
        serde_json::to_string(&root["branch_stats"]).unwrap(),
        "{\"children_spawned\":1,\"children_completed\":2,\"children_errored\":3,\
         \"children_truncated\":4,\"children_delayed\":5,\"parents_suspended\":6,\
         \"parents_resumed\":7,\"parents_failed_due_to_child_error\":8,\
         \"joins_suppressed\":9,\"joins_abandoned\":10,\"graphs_admitted\":11,\"graphs_completed_to_end\":12}"
    );
}

/// Schema 1.7: the truncation early-end counters ride the run summary as plain
/// integers in `JsonExportData` declaration order — after `branch_stats`,
/// before `warmup_metrics` — and are omitted entirely when the option is off
/// (`MetricsJsonExporter._splice_run_level_aggregates`).
#[test]
fn truncation_early_end_counters_serialize_in_oracle_position() {
    let mut report = report_with(BTreeMap::new());
    report.summary.conversations_ended_on_truncation = Some(4);
    report.summary.turns_skipped_on_truncation = Some(9);
    // Both neighbours must be present or the position assertions below would
    // prove nothing: an absent `branch_stats` / `warmup_metrics` is omitted
    // from the document entirely.
    report.branch_stats = Some(BranchStats {
        children_spawned: 1,
        ..BranchStats::default()
    });
    report.warmup_metrics = Some(BTreeMap::from([(
        "request_count".to_owned(),
        scalar("requests", 3.0),
    )]));
    let json = render_json(&report, &cfg(None).genai_perf).unwrap();
    let parsed: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed["schema_version"], "1.8");
    assert_eq!(parsed["conversations_ended_on_truncation"], 4);
    assert_eq!(parsed["turns_skipped_on_truncation"], 9);
    let keys: Vec<&str> = parsed
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let position = |key: &str| keys.iter().position(|candidate| *candidate == key).unwrap();
    assert!(position("branch_stats") < position("conversations_ended_on_truncation"));
    assert!(
        position("conversations_ended_on_truncation") < position("turns_skipped_on_truncation")
    );
    assert!(position("turns_skipped_on_truncation") < position("warmup_metrics"));
}

/// The counters are absent — not `0` — when the run never enabled
/// `end_conversation_on_truncation`, matching the oracle's `exclude_none`
/// projection of an unset `ProfileResults` field.
#[test]
fn truncation_early_end_counters_are_omitted_when_unset() {
    let report = report_with(BTreeMap::new());
    let json = render_json(&report, &cfg(None).genai_perf).unwrap();
    let parsed: Value = serde_json::from_str(&json).unwrap();
    assert!(parsed.get("conversations_ended_on_truncation").is_none());
    assert!(parsed.get("turns_skipped_on_truncation").is_none());
}

#[test]
fn run_info_follows_the_reference_shape_with_native_fields_trailing() {
    let envelope = serde_json::json!({
        "artifact_dir": "/tmp/run",
        "cli_command": "aiperf profile --model m",
        "label": "",
        "random_seed": 42,
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
        "agentx": {"native_submission_valid": true},
        "random_seed_replay_scope": "fresh_materialization",
    });
    let projected = reference_run_info(&envelope, Some(&Value::String("abc".into())));
    let keys = projected
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    assert_eq!(
        keys,
        [
            "benchmark_id",
            "random_seed",
            "trial",
            "cli_command",
            "artifact_dir",
            "variables",
            "random_seed_replay_scope",
        ]
    );

    let sweep = serde_json::json!({
        "label": "run_0001",
        "trial": 1,
        "variation": {"index": 2, "label": "concurrency_40", "values": {"c": 40}},
        "sweep_id": "s",
    });
    let projected = reference_run_info(&sweep, None);
    assert_eq!(
        projected,
        serde_json::json!({
            "sweep_id": "s", "trial": 1, "run_label": "run_0001",
            "variation_label": "concurrency_40", "variation_index": 2,
            "variation_values": {"c": 40},
            "variation": {"index": 2, "label": "concurrency_40", "values": {"c": 40}},
        })
    );
    let keys = projected
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(
        keys,
        [
            "sweep_id",
            "trial",
            "run_label",
            "variation_label",
            "variation_index",
            "variation_values",
            "variation"
        ]
    );
}

#[test]
fn extra_metrics_keep_the_reference_tail_and_trail_native_only_metrics() {
    let report = report_with(BTreeMap::from([
        ("total_token_throughput".into(), scalar("tokens/sec", 1.0)),
        ("effective_latency".into(), scalar("ms", 1.0)),
        ("credit_to_start_latency".into(), scalar("ms", 1.0)),
        ("active_total_throughput".into(), scalar("tokens/sec", 1.0)),
        ("effective_concurrency".into(), scalar("requests", 1.0)),
        (
            "e2e_normalized_interactivity_p75".into(),
            scalar("tokens/sec/user", 1.0),
        ),
        ("full_decode_duration".into(), scalar("ms", 1.0)),
        ("decode_duration".into(), scalar("ms", 1.0)),
    ]));
    let json: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    let keys = json
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .filter(|key| {
            ![
                "schema_version",
                "aiperf_version",
                "was_cancelled",
                "is_complete",
                "error_summary",
                "runtime_submission_invalid_reasons",
            ]
            .contains(key)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        keys,
        [
            "full_decode_duration",
            "decode_duration",
            "total_token_throughput",
            "effective_concurrency",
            "active_total_throughput",
            "credit_to_start_latency",
            "effective_latency",
            "e2e_normalized_interactivity_p75",
        ]
    );
}

/// The full-response family is a reference metric family at the oracle tip
/// (`a56e9873`), so the CSV's alphabetical tag sort must place it among the
/// other reference rows instead of trailing it as native-only output.
/// `full_decode_duration` sorts between `e2e_output_token_throughput` and
/// `http_req_blocked`, exactly as the tip's `sorted(records.items())` does.
#[test]
fn csv_places_full_response_metrics_in_the_reference_alphabetical_order() {
    let report = report_with(BTreeMap::from([
        (
            "http_req_blocked".to_owned(),
            dist(
                "ms",
                1,
                Some(fin(5.0)),
                Some(fin(5.0)),
                Some(fin(5.0)),
                Some(fin(0.0)),
                pcts([5.0; 9]),
            ),
        ),
        (
            "full_response_output_token_throughput_per_user".to_owned(),
            dist(
                "",
                1,
                Some(fin(4.0)),
                Some(fin(4.0)),
                Some(fin(4.0)),
                Some(fin(0.0)),
                pcts([4.0; 9]),
            ),
        ),
        (
            "full_response_inter_token_latency".to_owned(),
            dist(
                "ms",
                1,
                Some(fin(3.0)),
                Some(fin(3.0)),
                Some(fin(3.0)),
                Some(fin(0.0)),
                pcts([3.0; 9]),
            ),
        ),
        (
            "full_decode_duration".to_owned(),
            dist(
                "ms",
                1,
                Some(fin(2.0)),
                Some(fin(2.0)),
                Some(fin(2.0)),
                Some(fin(0.0)),
                pcts([2.0; 9]),
            ),
        ),
        (
            "e2e_output_token_throughput".to_owned(),
            dist(
                "",
                1,
                Some(fin(1.0)),
                Some(fin(1.0)),
                Some(fin(1.0)),
                Some(fin(0.0)),
                pcts([1.0; 9]),
            ),
        ),
    ]));
    let csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
    let names: Vec<&str> = csv
        .lines()
        .skip(1)
        .take_while(|line| !line.trim_end_matches('\r').is_empty())
        .map(|line| line.split(',').next().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "E2E Output Token Throughput",
            "Full Decode Duration (ms)",
            "Full-Response Inter Token Latency (ms)",
            "Full-Response Output Token Throughput Per User",
            "HTTP Blocked (ms)",
        ]
    );
}

#[test]
fn error_summary_keeps_report_order_and_cause_fields() {
    let mut report = report_with(BTreeMap::new());
    report.errors = vec![
        ReportError {
            projection_parts: Vec::new(),
            code: Some(503),
            error_type: "HttpError".into(),
            message: "unavailable".into(),
            cause: Some("connection reset".into()),
            cause_chain: Some(vec!["HttpError".into(), "hyper::Error".into()]),
            count: 2,
        },
        ReportError {
            projection_parts: Vec::new(),
            code: None,
            error_type: "ATimeout".into(),
            message: "timed out".into(),
            cause: None,
            cause_chain: None,
            count: 1,
        },
    ];
    let json: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    assert_eq!(
        json["error_summary"],
        serde_json::json!([
            {"error_details": {"code": 503, "type": "HttpError", "message": "unavailable",
                "cause": "connection reset", "cause_chain": ["HttpError", "hyper::Error"]},
             "count": 2},
            {"error_details": {"type": "ATimeout", "message": "timed out"}, "count": 1},
        ])
    );
    let first = json["error_summary"][0]["error_details"]
        .as_object()
        .unwrap();
    assert_eq!(
        first.keys().map(String::as_str).collect::<Vec<_>>(),
        ["code", "type", "message", "cause", "cause_chain"]
    );
}

/// The oracle's 1.6 `server_metrics_error_summary`: the same
/// `ErrorDetailsCount` shape as `error_summary`, placed immediately before it,
/// and omitted entirely when collection reported no failure.
#[test]
fn server_metrics_error_summary_precedes_error_summary_and_is_omitted_when_empty() {
    let report = report_with(BTreeMap::new());
    let json: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    assert!(json.get("server_metrics_error_summary").is_none());

    let mut report = report_with(BTreeMap::new());
    report.summary.server_metrics_error_summary = vec![ReportError {
        projection_parts: Vec::new(),
        code: Some(500),
        error_type: "ServerMetricsHttpStatusError".into(),
        message: "http://host:9090/metrics: server metrics endpoint returned HTTP 500".into(),
        cause: None,
        cause_chain: None,
        count: 3,
    }];
    let rendered = render_json(&report, &cfg(None).genai_perf).unwrap();
    let json: Value = serde_json::from_str(&rendered).unwrap();
    assert_eq!(
        json["server_metrics_error_summary"],
        serde_json::json!([
            {"error_details": {"code": 500, "type": "ServerMetricsHttpStatusError",
                "message": "http://host:9090/metrics: server metrics endpoint returned HTTP 500"},
             "count": 3},
        ])
    );
    // Inference `error_summary` stays present and empty: telemetry failures are
    // not inference failures.
    assert_eq!(json["error_summary"], serde_json::json!([]));
    let keys = json
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let position = |key: &str| keys.iter().position(|candidate| *candidate == key).unwrap();
    assert!(position("is_complete") < position("server_metrics_error_summary"));
    assert!(position("server_metrics_error_summary") < position("error_summary"));
}

/// Keep every frozen raw-oracle fixture and value. The native schema inserts
/// the declared full-response fields after per-user throughput, and the
/// declared `runtime_submission_invalid_reasons` field, which the frozen raw
/// dumps predate, lands between `was_cancelled` and `is_complete`; the
/// remaining additions are the native-only metrics, which trail the reference
/// envelope without reordering its keys.
#[test]
fn native_goldens_are_the_raw_oracle_dumps_plus_only_native_additions() {
    for (raw, native) in [
        (
            include_str!("../golden/oracle/v1_streaming.json"),
            include_str!("../golden/v1_streaming.json"),
        ),
        (
            include_str!("../golden/oracle/v1_nonfinite.json"),
            include_str!("../golden/v1_nonfinite.json"),
        ),
        (
            include_str!("../golden/oracle/v1_schema_1_6_scalar_layout.json"),
            include_str!("../golden/v1_schema_1_6_scalar_layout.json"),
        ),
    ] {
        let mut expected: Map<String, Value> = serde_json::from_str(raw).unwrap();
        let native_keys: Map<String, Value> = serde_json::from_str(native).unwrap();
        assert_eq!(expected["schema_version"], "1.4");
        expected.insert("schema_version".to_owned(), Value::from("1.8"));
        // The 1.4 captures predate `runtime_submission_invalid_reasons`, a
        // declared `JsonExportData` field. Splice it into its reference position
        // (immediately after `was_cancelled`) before the native-only metrics.
        let mut declared = Map::new();
        for (key, value) in expected {
            let insert_full_response = key == "output_token_throughput_per_user";
            let insert_reasons = key == "was_cancelled";
            declared.insert(key, value);
            if insert_reasons {
                declared.insert(
                    "runtime_submission_invalid_reasons".to_owned(),
                    Value::Array(Vec::new()),
                );
            }
            if insert_full_response {
                for field in [
                    "full_decode_duration",
                    "full_response_inter_token_latency",
                    "full_response_output_token_throughput_per_user",
                ] {
                    if let Some(value) = native_keys.get(field) {
                        declared.insert(field.to_owned(), value.clone());
                    }
                }
            }
        }
        let mut expected = declared;
        for (key, value) in native_keys.iter().filter(|(key, _)| {
            aiperf_core::model::metrics::export_order::is_native_only_metric(key)
        }) {
            expected.insert(key.clone(), value.clone());
        }
        assert_eq!(serde_json::to_string_pretty(&expected).unwrap(), native);
    }
}

/// Summary `error_summary` items carry the first-seen record's
/// bounded causal metadata when present, in the oracle's `ErrorDetailsCount`
/// shape (`{"error_details": {code?, type, message, cause?, cause_chain?},
/// "count": N}` under its `exclude_none` dump — see the executed-oracle
/// capture `export_stats_oracle_contract.json`).
#[test]
fn error_summary_carries_bounded_causal_metadata_like_the_oracle() {
    let mut report = report_with(BTreeMap::new());
    report.errors = vec![
        ReportError {
            projection_parts: Vec::new(),
            code: Some(500),
            error_type: "HttpError".to_owned(),
            message: "inference server failed".to_owned(),
            count: 2,
            cause: Some("TcpConnectFailure('connection refused')".to_owned()),
            cause_chain: Some(vec!["HttpError".to_owned(), "TcpConnectFailure".to_owned()]),
        },
        ReportError {
            projection_parts: Vec::new(),
            code: None,
            error_type: "NativeRequestError".to_owned(),
            message: "request failed".to_owned(),
            count: 1,
            cause: None,
            cause_chain: None,
        },
    ];

    let raw = render_json(&report, &cfg(None).genai_perf).unwrap();
    let json: Value = serde_json::from_str(&raw).unwrap();
    let summary = &json["error_summary"];
    let with_cause = &summary[0];
    assert_eq!(
        with_cause["error_details"]["cause"],
        "TcpConnectFailure('connection refused')"
    );
    assert_eq!(
        with_cause["error_details"]["cause_chain"],
        serde_json::json!(["HttpError", "TcpConnectFailure"])
    );
    assert_eq!(with_cause["count"], 2);
    // Absent metadata is omitted entirely, never an explicit null.
    let without_cause = &summary[1];
    let details = without_cause["error_details"].as_object().unwrap();
    assert!(!details.contains_key("cause"));
    assert!(!details.contains_key("cause_chain"));
    assert!(!details.contains_key("code"));
}

#[test]
fn summary_full_response_fields_follow_per_user_throughput_in_declared_order() {
    // This is a serializer ordering control, not an oracle statistic-shape fixture.
    let report = report_with(BTreeMap::from([
        (
            "output_token_throughput_per_user".into(),
            scalar("tokens/sec", 2.0),
        ),
        ("full_decode_duration".into(), scalar("ms", 100.0)),
        (
            "full_response_inter_token_latency".into(),
            scalar("ms", 10.0),
        ),
        (
            "full_response_output_token_throughput_per_user".into(),
            scalar("tokens/sec", 100.0),
        ),
        ("output_sequence_length".into(), scalar("tokens", 10.0)),
    ]));
    let rendered = render_json(&report, &cfg(None).genai_perf).unwrap();
    let json: Value = serde_json::from_str(&rendered).unwrap();
    assert_eq!(json["schema_version"], "1.8");
    assert_eq!(
        json["runtime_submission_invalid_reasons"],
        serde_json::json!([])
    );
    assert_eq!(json["full_decode_duration"]["avg"], 100.0);
    assert_eq!(json["full_response_inter_token_latency"]["avg"], 10.0);
    assert_eq!(
        json["full_response_output_token_throughput_per_user"]["avg"],
        100.0
    );
    let keys = json
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let start = keys
        .iter()
        .position(|key| *key == "output_token_throughput_per_user")
        .unwrap();
    assert_eq!(
        &keys[start..start + 5],
        [
            "output_token_throughput_per_user",
            "full_decode_duration",
            "full_response_inter_token_latency",
            "full_response_output_token_throughput_per_user",
            "output_sequence_length",
        ],
        "full-response metrics must be declared fields, not appended after the envelope"
    );
}

/// An accuracy summary with two tasks and a non-zero unparsed numerator.
///
/// The oracle's `to_metric_results` emits overall, tasks sorted, unparsed
/// overall, unparsed tasks sorted; every row is `unit="ratio"` with the
/// evaluated population as `count` and the numerator as `sum`, and never an
/// `avg`. Pinning a multi-task summary with a non-zero unparsed count covers
/// the numerator mapping and the sorted order that a single all-correct task
/// cannot.
fn accuracy_report() -> NativeReport {
    use aiperf_core::model::report::accuracy_output::AccuracyAnalysis;
    use aiperf_core::model::report::accuracy_output::AccuracyRollup;
    use aiperf_core::model::report::accuracy_output::AccuracySummary;
    use aiperf_core::model::report::accuracy_output::TaskId;

    let rollup = |n: usize, correct: usize, unparsed: usize| AccuracyRollup {
        n,
        correct_count: correct,
        unparsed_count: unparsed,
        ..AccuracyRollup::default()
    };
    let mut report = report_with(BTreeMap::from([(
        "request_count".to_owned(),
        counter("requests", 4.0),
    )]));
    report.accuracy = Some(AccuracyAnalysis {
        summary: AccuracySummary {
            overall: rollup(4, 3, 1),
            per_task: BTreeMap::from([
                (TaskId::new("Sailing"), rollup(2, 2, 0)),
                (TaskId::new("Algebra"), rollup(2, 1, 1)),
            ]),
        },
        accuracy_at_load: None,
        correct_answers_per_kwh: None,
    });
    report
}

#[test]
fn accuracy_rows_match_the_oracle_order_and_shape() {
    let report = accuracy_report();
    let json: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();

    // Exact object equality pins the absent `avg` and every other omitted key.
    for (tag, count, sum) in [
        ("accuracy.overall", 4, 3),
        ("accuracy.task.Algebra", 2, 1),
        ("accuracy.task.Sailing", 2, 2),
        ("accuracy.unparsed", 4, 1),
        ("accuracy.unparsed.task.Algebra", 2, 1),
        ("accuracy.unparsed.task.Sailing", 2, 0),
    ] {
        assert_eq!(
            json[tag],
            serde_json::json!({"unit": "ratio", "count": count, "sum": sum}),
            "{tag}"
        );
    }

    // Oracle order: overall, tasks sorted, unparsed overall, unparsed tasks
    // sorted — and after every declared perf-metric key.
    let keys: Vec<&str> = json
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let accuracy_keys: Vec<&str> = keys
        .iter()
        .copied()
        .filter(|key| key.starts_with("accuracy."))
        .collect();
    assert_eq!(
        accuracy_keys,
        [
            "accuracy.overall",
            "accuracy.task.Algebra",
            "accuracy.task.Sailing",
            "accuracy.unparsed",
            "accuracy.unparsed.task.Algebra",
            "accuracy.unparsed.task.Sailing",
        ]
    );
    let request_count = keys.iter().position(|key| *key == "request_count").unwrap();
    let first_accuracy = keys
        .iter()
        .position(|key| *key == "accuracy.overall")
        .unwrap();
    // After every declared *perf metric* key. This fixture declares only
    // `request_count`; envelope placement is independent and is not part of
    // this comparison.
    assert!(first_accuracy > request_count, "{keys:?}");
    // ...and the six rows are one contiguous block: no metric is interleaved.
    let accuracy_positions: Vec<usize> = keys
        .iter()
        .enumerate()
        .filter(|(_, key)| key.starts_with("accuracy."))
        .map(|(index, _)| index)
        .collect();
    assert_eq!(
        accuracy_positions,
        (first_accuracy..first_accuracy + 6).collect::<Vec<_>>(),
        "{keys:?}"
    );

    // CSV: the same rows, sorted by tag in the system section, each with an
    // empty value cell because the oracle-shaped row has no `avg`.
    let csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
    let lines: Vec<&str> = csv
        .split('\n')
        .map(|line| line.trim_end_matches('\r'))
        .collect();
    let start = lines
        .iter()
        .position(|line| *line == "Metric,Value")
        .expect("system section header");
    assert_eq!(
        &lines[start + 1..start + 7],
        [
            "Accuracy (Overall) (ratio),",
            "Accuracy (Algebra) (ratio),",
            "Accuracy (Sailing) (ratio),",
            "Accuracy Unparsed (Overall) (ratio),",
            "Accuracy Unparsed (Algebra) (ratio),",
            "Accuracy Unparsed (Sailing) (ratio),",
        ]
    );
}

/// A task that received no dispatched requests still carries its rows.
///
/// The per-task map is zero-filled over the loaded dataset's resolved task
/// universe before it reaches this exporter, so a starved task contributes
/// `count=0, sum=0` rows. The pinned oracle builds its map from tasks that have
/// records only and emits no accuracy rows at all when nothing is in scope, so
/// this is a documented native-only divergence. Pinning the rendered shape keeps
/// a change from silently dropping those rows or rendering them as `0%`.
#[test]
fn accuracy_rows_keep_a_zero_request_task() {
    use aiperf_core::model::report::accuracy_output::AccuracyAnalysis;
    use aiperf_core::model::report::accuracy_output::AccuracyRollup;
    use aiperf_core::model::report::accuracy_output::AccuracySummary;
    use aiperf_core::model::report::accuracy_output::TaskId;

    let rollup = |n: usize, correct: usize| AccuracyRollup {
        n,
        correct_count: correct,
        ..AccuracyRollup::default()
    };
    let mut report = report_with(BTreeMap::from([(
        "request_count".to_owned(),
        counter("requests", 2.0),
    )]));
    report.accuracy = Some(AccuracyAnalysis {
        summary: AccuracySummary {
            overall: rollup(2, 2),
            per_task: BTreeMap::from([
                (TaskId::new("Physics"), rollup(0, 0)),
                (TaskId::new("Sailing"), rollup(2, 2)),
            ]),
        },
        accuracy_at_load: None,
        correct_answers_per_kwh: None,
    });

    let json: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    for tag in ["accuracy.task.Physics", "accuracy.unparsed.task.Physics"] {
        assert_eq!(
            json[tag],
            serde_json::json!({"unit": "ratio", "count": 0, "sum": 0}),
            "{tag}"
        );
    }
    // The population is still the graded one: a starved task must not inflate
    // the overall row.
    assert_eq!(
        json["accuracy.overall"],
        serde_json::json!({"unit": "ratio", "count": 2, "sum": 2})
    );

    let csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
    assert!(
        csv.contains("Accuracy (Physics) (ratio),\r\n")
            || csv.contains("Accuracy (Physics) (ratio),\n"),
        "{csv}"
    );
}

#[test]
fn accuracy_rows_keep_overall_for_an_all_zero_task_universe() {
    use aiperf_core::model::report::accuracy_output::AccuracyAnalysis;
    use aiperf_core::model::report::accuracy_output::AccuracyRollup;
    use aiperf_core::model::report::accuracy_output::AccuracySummary;
    use aiperf_core::model::report::accuracy_output::TaskId;

    let mut report = report_with(BTreeMap::new());
    report.accuracy = Some(AccuracyAnalysis {
        summary: AccuracySummary {
            overall: AccuracyRollup::default(),
            per_task: BTreeMap::from([
                (TaskId::new("math"), AccuracyRollup::default()),
                (TaskId::new("physics"), AccuracyRollup::default()),
            ]),
        },
        accuracy_at_load: None,
        correct_answers_per_kwh: None,
    });

    let json: Value =
        serde_json::from_str(&render_json(&report, &cfg(None).genai_perf).unwrap()).unwrap();
    for tag in [
        "accuracy.overall",
        "accuracy.task.math",
        "accuracy.task.physics",
        "accuracy.unparsed",
        "accuracy.unparsed.task.math",
        "accuracy.unparsed.task.physics",
    ] {
        assert_eq!(
            json[tag],
            serde_json::json!({"unit": "ratio", "count": 0, "sum": 0}),
            "{tag} must retain zero counts without inventing a rate"
        );
    }

    let csv = render_csv(&report, &cfg(None).genai_perf).unwrap();
    for header in [
        "Accuracy (Overall) (ratio),",
        "Accuracy (math) (ratio),",
        "Accuracy (physics) (ratio),",
        "Accuracy Unparsed (Overall) (ratio),",
        "Accuracy Unparsed (math) (ratio),",
        "Accuracy Unparsed (physics) (ratio),",
    ] {
        assert!(
            csv.lines().any(|line| line == header),
            "missing {header:?}: {csv}"
        );
    }
}

#[path = "selected_summary_tests.rs"]
mod selected_summary;
