// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the offline `.wandb` W&B sink.
//!
//! The run-dir layout, the `wandb.Table` file contract, and the tag/config
//! projection are asserted directly. When a W&B SDK interpreter is available,
//! it additionally decodes the emitted file and checks run, summary, and exit records.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::*;
use crate::export::wandb::ExportConfig;
use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport};
use aiperf_core::model::report::export_config::ConsoleMetricMeta;
use aiperf_core::model::report::export_config::ConsoleTxtExportConfig;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportDistributionStats;
use aiperf_core::model::report::report_output::ReportScalarStats;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportValue;

/// Create a unique empty scratch directory under the system temp dir.
fn scratch_dir(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "aiperf-wandb-{tag}-{}-{nanos}-{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A small profiling report with two scalar metrics.
fn sample_report() -> NativeReport {
    let mut summary = AccumulatorSummary::new();
    summary.insert_finite(MetricTagId::RequestThroughput, 123.456);
    // Ten seconds in BenchmarkDuration's nanosecond storage unit.
    summary.insert_finite(MetricTagId::BenchmarkDuration, 10_000_000_000.0);
    NativeReport::new(&summary, None)
}

/// An enabled export config that projects config + cli_command.
fn sample_cfg() -> ExportConfig {
    ExportConfig {
        wandb: WandbExportConfig {
            project: Some("aiperf-demo".to_string()),
            entity: Some("nv-team".to_string()),
            run_name: None,
            tags: vec!["mytag".to_string()],
            benchmark_id: Some("abcd1234 effgh".to_string()),
            aiperf_version: None,
            config_json: Some(r#"{"a":1,"nested":{"x":"y"}}"#.to_string()),
            cli_command: Some("aiperf profile --secret redacted".to_string()),
            sync_url: None,
            online: false,
        },
        console_txt: sample_console_cfg(),
        ..ExportConfig::default()
    }
}

/// Console metadata registering every metric tag the test fixtures use, all in
/// the visible `default` group with no filtering flags, so the console
/// visibility/order filter in [`build_metric_rows`] passes them through.
fn sample_console_cfg() -> ConsoleTxtExportConfig {
    let mut metrics = BTreeMap::new();
    for (order, name) in [
        "request_throughput",
        "benchmark_duration",
        "mixed_series",
        "labeled_only",
        "ambiguous",
        "sole_labeled",
    ]
    .into_iter()
    .enumerate()
    {
        metrics.insert(name.to_string(), console_meta("default", order as u32));
    }
    ConsoleTxtExportConfig {
        metrics,
        ..ConsoleTxtExportConfig::default()
    }
}

/// Locate the single `offline-run-*` directory the exporter creates.
fn find_run_dir(artifact_dir: &Path) -> PathBuf {
    let wandb = artifact_dir.join("wandb");
    let mut runs: Vec<PathBuf> = std::fs::read_dir(&wandb)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("offline-run-"))
        })
        .collect();
    assert_eq!(runs.len(), 1, "expected exactly one offline run dir");
    runs.pop().unwrap()
}

#[test]
fn direct_online_without_project_is_enabled_and_rejected_before_effects() {
    let dir = tempfile::tempdir().unwrap();
    let artifact_dir = dir.path().join("not-created");
    assert!(!WandbExporter.enabled(&ExportConfig::default()));
    for project in [None, Some("   ".to_string())] {
        let cfg: ExportConfig = serde_json::from_value(serde_json::json!({
            "wandb": {"online": true, "project": project}
        }))
        .unwrap();
        assert!(WandbExporter.enabled(&cfg));
        let error = WandbExporter
            .export(&sample_report(), &artifact_dir, &cfg)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("project"));
        assert!(!artifact_dir.exists());
    }
}

/// The two `wandb: invalid sync URL` messages must not echo the raw
/// `--wandb-sync-url`. `WandbExporter::failure_policy()` is `Advisory`, so the
/// export dispatch logs the error with `tracing::warn!` straight into the
/// persisted run log — it never reaches the CLI error boundary, and the
/// value-scrub store never records a query-parameter credential at any length.
/// Both emission sites therefore redact at the emission site with `redact_url`.
///
/// Both arms are reached without network I/O:
/// - an out-of-range port fails `url::Url::parse` (the `with_context` arm);
/// - a raw space in the path is accepted by `url::Url::parse` (it percent-encodes
///   on serialization) but rejected by hyper's `Uri` parse inside
///   `send_one_shot`, reaching the `OneShotHttpError::UrlParse` arm.
#[test]
fn sync_url_parse_errors_redact_the_endpoint() {
    const TOKEN: &str = "supersecret-token-value";
    // The two cases exercise the two distinct emission sites. The `with_context`
    // arm ends at the closing quote; the `OneShotHttpError::UrlParse` arm appends
    // `: <hyper error>`, so `ends_with('"')` pins which site a case reached — a
    // change that makes one arm unreachable is then visible rather than silently
    // dropping coverage.
    for (endpoint, ends_at_quote) in [
        (
            // An out-of-range port fails `url::Url::parse` before any I/O.
            format!("http://127.0.0.1:99999/api/wandb/runs?token={TOKEN}"),
            true,
        ),
        (
            // A raw space is accepted by `url::Url::parse` (percent-encoded on
            // serialization) but rejected by hyper's `Uri` parse inside
            // `send_one_shot`, so this reaches the `UrlParse` arm — still no I/O.
            format!("http://127.0.0.1:8000/api wandb/runs?token={TOKEN}"),
            false,
        ),
    ] {
        let error = sync_datastore(&endpoint, "proj", None, "run-id", Vec::new())
            .expect_err("a malformed sync URL must fail")
            .to_string();
        assert!(
            error.contains("<redacted>"),
            "the sync-URL error must carry the redaction marker: {error}"
        );
        assert!(
            !error.contains(TOKEN),
            "the raw sync-URL credential must not survive: {error}"
        );
        assert_eq!(
            error.ends_with('"'),
            ends_at_quote,
            "unexpected emission site for {endpoint}: {error}"
        );
    }
}

#[cfg(not(unix))]
#[test]
fn non_unix_online_export_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let cfg: ExportConfig = serde_json::from_value(serde_json::json!({
        "wandb": {"online": true, "project": "sample"}
    }))
    .unwrap();
    let error = WandbExporter
        .export(&sample_report(), dir.path(), &cfg)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("no-follow file access"));
    assert!(!dir.path().join("wandb").exists());
}

#[test]
fn export_writes_run_dir_layout() {
    let dir = scratch_dir("layout");
    WandbExporter
        .export(&sample_report(), &dir, &sample_cfg())
        .unwrap();

    let run_dir = find_run_dir(&dir);
    let name = run_dir.file_name().unwrap().to_str().unwrap();
    assert!(name.starts_with("offline-run-"));

    // The `.wandb` transaction log is present and non-empty.
    let wandb_files: Vec<_> = std::fs::read_dir(&run_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("wandb"))
        .collect();
    assert_eq!(wandb_files.len(), 1);
    assert!(std::fs::metadata(&wandb_files[0]).unwrap().len() > 7);

    // The media table file uses the W&B table shape under the SDK's
    // content-addressed name.
    let table_bytes = std::fs::read(media_table_path(&run_dir)).unwrap();
    let table: serde_json::Value = serde_json::from_slice(&table_bytes).unwrap();
    let columns = table["columns"].as_array().unwrap();
    assert_eq!(columns[0], serde_json::json!("Metric"));
    let expected_cols: Vec<serde_json::Value> = std::iter::once(serde_json::json!("Metric"))
        .chain(STAT_COLUMN_KEYS.iter().map(|k| serde_json::json!(k)))
        .collect();
    assert_eq!(columns, &expected_cols);

    // One row per report metric; each row is Metric + 7 stat cells.
    let data = table["data"].as_array().unwrap();
    assert_eq!(data.len(), 2, "two scalar metrics in the report");
    for row in data {
        let cells = row.as_array().unwrap();
        assert_eq!(cells.len(), 1 + STAT_COLUMN_KEYS.len());
        assert!(cells[0].is_string());
    }

    // The native environment capture is the producing tool pin.
    let requirements = std::fs::read_to_string(run_dir.join("files/requirements.txt")).unwrap();
    let version = sample_report().aiperf_version().to_owned();
    assert_eq!(requirements, format!("aiperf=={version}\n"));
}

/// Locate the single content-addressed media table file in the run dir and
/// assert its name carries the sha256 of its own bytes.
fn media_table_path(run_dir: &Path) -> PathBuf {
    let table_dir = run_dir.join("files").join("media/table");
    let tables: Vec<_> = std::fs::read_dir(&table_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    assert_eq!(tables.len(), 1, "exactly one media table file");
    let path = tables.into_iter().next().unwrap();
    let name = path.file_name().unwrap().to_str().unwrap().to_string();
    let bytes = std::fs::read(&path).unwrap();
    let (expected_rel, sha) = table_media_name(&bytes);
    assert_eq!(name, format!("summary_metrics_0_{}.table.json", &sha[..20]));
    assert_eq!(format!("media/table/{name}"), expected_rel);
    path
}

#[test]
fn scalar_metric_populates_avg_column_only() {
    // The oracle's scalar/counter records are avg-only `MetricResult`s, so its
    // table builder reads None for every other stat; the W&B table mirrors
    // that exactly — only the avg column carries the lone value.
    let rows = build_metric_rows(&sample_report(), &sample_console_cfg());
    assert_eq!(rows.len(), 2);
    for row in &rows {
        let avg = row.cells[0];
        assert!(avg.is_some(), "scalar avg must be present");
        for (i, cell) in row.cells.iter().enumerate().skip(1) {
            assert_eq!(*cell, None, "scalar {} stays null", STAT_COLUMN_KEYS[i]);
        }
    }
}

#[test]
fn offline_datastore_round_trip_preserves_raw_scalars_and_completion_gate() {
    for (incomplete_reason, was_cancelled) in [
        (None, false),
        (Some("record-stall watchdog"), false),
        (None, true),
    ] {
        let mut report = sample_report();
        report.summary.incomplete_reason = incomplete_reason.map(str::to_owned);
        report.summary.was_cancelled = was_cancelled;
        let dir = scratch_dir("scalar-round-trip");
        WandbExporter.export(&report, &dir, &sample_cfg()).unwrap();
        let run_dir = find_run_dir(&dir);
        let wandb_file = std::fs::read_dir(&run_dir)
            .unwrap()
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .find(|path| path.extension().and_then(|ext| ext.to_str()) == Some("wandb"))
            .unwrap();
        let records = offline_fixture_records(&wandb_file);
        let history = records
            .iter()
            .find_map(|record| record.history.as_ref())
            .unwrap();
        let summary = records
            .iter()
            .find_map(|record| record.summary.as_ref())
            .unwrap();
        let history_keys: Vec<_> = history.item.iter().map(|item| item.key.as_str()).collect();
        let summary_keys: Vec<_> = summary
            .update
            .iter()
            .map(|item| item.key.as_str())
            .collect();
        assert_eq!(history_keys, summary_keys);
        assert!(
            history_keys
                .iter()
                .all(|key| !key.starts_with("summary_metrics/"))
        );

        if incomplete_reason.is_some() || was_cancelled {
            assert_eq!(
                history_keys,
                ["_step", "_runtime"],
                "explicitly incomplete and cancelled-only reports both omit metric scalars"
            );
        } else {
            assert_eq!(
                history_keys,
                [
                    "metrics/request_throughput/avg",
                    "metrics/benchmark_duration/avg",
                    "_step",
                    "_runtime",
                ]
            );
            assert_eq!(history.item[0].value_json, "123.456");
            assert_eq!(history.item[1].value_json, "10.0");
            assert_eq!(summary.update[0].value_json, "123.456");
        }
        let table: serde_json::Value =
            serde_json::from_slice(&std::fs::read(media_table_path(&run_dir)).unwrap()).unwrap();
        assert!(
            table["data"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| row[1] == serde_json::json!(123.46)),
            "the table remains rounded across complete, incomplete, and cancelled-only states"
        );
    }
}

#[test]
fn metric_labels_match_python_short_headers_and_unit_policy() {
    let report = sample_report();
    let mut cfg = sample_console_cfg();
    cfg.metrics.get_mut("request_throughput").unwrap().header = "Throughput".to_string();
    cfg.metrics.get_mut("benchmark_duration").unwrap().header = "Benchmark Duration".to_string();
    let labels: Vec<_> = build_metric_rows(&report, &cfg)
        .into_iter()
        .map(|row| row.label)
        .collect();
    assert!(labels.contains(&"Req/sec".to_string()));
    assert!(labels.contains(&"Duration".to_string()));
    assert!(
        !labels
            .iter()
            .any(|label| label.starts_with("request_throughput"))
    );

    let throughput = &report.metrics["request_throughput"];
    assert_eq!(
        metric_label("custom_metric", throughput, "Custom Header"),
        format!("Custom Header ({})", throughput.unit)
    );
    assert_eq!(
        metric_label("custom_metric", throughput, ""),
        format!("custom_metric ({})", throughput.unit)
    );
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

    let row = build_metric_rows(&report, &sample_console_cfg())
        .into_iter()
        .find(|row| row.label == "mixed_series (ms)")
        .expect("mixed metric row");

    assert_eq!(row.cells[0], Some(2.0));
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

    let rows = build_metric_rows(&report, &sample_console_cfg());

    assert!(!rows.iter().any(|row| row.label == "labeled_only (ms)"));
    assert!(!rows.iter().any(|row| row.label == "ambiguous (ms)"));
    assert!(rows.iter().any(|row| row.label == "sole_labeled (ms)"));
}

#[test]
fn build_metric_rows_filters_and_sorts_like_console_table() {
    // Mirrors the console Real-Time Metrics table: only registered, visible
    // metrics survive, and rows are ordered by `display_order` rather than by
    // metric name.
    let mut report = sample_report();
    let scalar = |value: f64| MetricSeries {
        labels: None,
        endpoint_url: None,
        stats: ReportStats::Scalar(ReportScalarStats {
            count: Some(1),
            value: ReportValue::Finite(value),
        }),
        timeslices: Vec::new(),
    };
    let entry = |group: &'static str| MetricEntry {
        metric_type: "scalar",
        unit: "ms".to_string(),
        group,
        higher_is_better: false,
        series: vec![scalar(1.0)],
    };
    report
        .metrics
        .insert("internal_metric".to_string(), entry("default"));
    report
        .metrics
        .insert("experimental_metric".to_string(), entry("default"));
    report
        .metrics
        .insert("error_only_metric".to_string(), entry("default"));
    report
        .metrics
        .insert("spec_decode_metric".to_string(), entry("spec_decode"));
    report
        .metrics
        .insert("unregistered_metric".to_string(), entry("default"));
    report
        .metrics
        .insert("visible_first".to_string(), entry("default"));
    report
        .metrics
        .insert("visible_second".to_string(), entry("active"));

    let mut metrics = BTreeMap::new();
    metrics.insert(
        "internal_metric".to_string(),
        ConsoleMetricMeta {
            internal: true,
            ..console_meta("default", 0)
        },
    );
    metrics.insert(
        "experimental_metric".to_string(),
        ConsoleMetricMeta {
            experimental: true,
            ..console_meta("default", 1)
        },
    );
    metrics.insert(
        "error_only_metric".to_string(),
        ConsoleMetricMeta {
            error_only: true,
            ..console_meta("default", 2)
        },
    );
    metrics.insert(
        "spec_decode_metric".to_string(),
        console_meta("spec_decode", 3),
    );
    // "unregistered_metric" is intentionally left out of `metrics`.
    metrics.insert("visible_first".to_string(), console_meta("default", 20));
    metrics.insert("visible_second".to_string(), console_meta("active", 10));

    let cfg = ConsoleTxtExportConfig {
        metrics,
        ..ConsoleTxtExportConfig::default()
    };

    let rows = build_metric_rows(&report, &cfg);
    let labels: Vec<&str> = rows.iter().map(|row| row.label.as_str()).collect();

    assert!(!labels.contains(&"internal_metric (ms)"));
    assert!(!labels.contains(&"experimental_metric (ms)"));
    assert!(!labels.contains(&"error_only_metric (ms)"));
    assert!(!labels.contains(&"spec_decode_metric (ms)"));
    assert!(!labels.contains(&"unregistered_metric (ms)"));
    assert!(labels.contains(&"visible_first (ms)"));
    assert!(labels.contains(&"visible_second (ms)"));

    let visible_first_idx = labels
        .iter()
        .position(|l| *l == "visible_first (ms)")
        .unwrap();
    let visible_second_idx = labels
        .iter()
        .position(|l| *l == "visible_second (ms)")
        .unwrap();
    assert!(
        visible_second_idx < visible_first_idx,
        "display_order 10 must sort before display_order 20"
    );
}

/// The SUMMARY_VISIBLE classification keeps `effective_latency` out of the developer-internal
/// console class, so the W&B summary table admits an `Eff Latency (ms)` row
/// while the oracle's registry-gated W&B exporter
/// can never emit it — the metric is
/// unregistered there. The console metadata below is
/// derived from the catalog (the production `developer_internal()` path), not
/// hand-built, so the pin fails if the classification is removed.
#[test]
fn summary_visible_derived_latency_is_admitted_into_the_wandb_table() {
    let mut report = sample_report();
    report.metrics.insert(
        "effective_latency".to_string(),
        MetricEntry {
            metric_type: "distribution",
            unit: "ms".to_string(),
            group: "effective",
            higher_is_better: false,
            series: vec![MetricSeries {
                labels: None,
                endpoint_url: None,
                stats: ReportStats::Distribution(
                    aiperf_core::model::report::report_output::ReportDistributionStats {
                        count: Some(2),
                        avg: Some(ReportValue::Finite(7.0)),
                        min: Some(ReportValue::Finite(7.0)),
                        max: Some(ReportValue::Finite(7.0)),
                        std: None,
                        sum: None,
                        percentiles: BTreeMap::new(),
                    },
                ),
                timeslices: Vec::new(),
            }],
        },
    );
    // Catalog-derived metadata, mirroring canonical_plan's
    // default_console_metrics: removing the SUMMARY_VISIBLE
    // classification flips `internal` true and turns this pin red.
    let spec = aiperf_core::model::metrics::catalog::CATALOG
        .iter()
        .find(|spec| spec.def.id == "effective_latency")
        .expect("effective_latency is registered");
    let catalog_meta = ConsoleMetricMeta {
        header: spec.def.header.to_owned(),
        group: spec.console_group.as_str().to_owned(),
        display_order: spec.def.display_order,
        internal: spec.flags.developer_internal(),
        experimental: spec
            .flags
            .contains(aiperf_core::model::metrics::catalog::MetricFlags::EXPERIMENTAL),
        error_only: false,
        cache_hint: false,
        http_trace: false,
    };
    assert!(
        !catalog_meta.internal,
        "the pin tests SUMMARY_VISIBLE admission; the classification is gone"
    );
    let mut cfg = sample_console_cfg();
    cfg.metrics
        .insert("effective_latency".to_string(), catalog_meta);
    let rows = build_metric_rows(&report, &cfg);
    let labels: Vec<&str> = rows.iter().map(|row| row.label.as_str()).collect();
    assert!(labels.contains(&"Eff Latency (ms)"), "{labels:?}");
}

/// Shared, all-flags-clear console metadata builder for
/// [`build_metric_rows_filters_and_sorts_like_console_table`].
fn console_meta(group: &str, order: u32) -> ConsoleMetricMeta {
    ConsoleMetricMeta {
        header: String::new(),
        group: group.to_string(),
        display_order: Some(order),
        internal: false,
        experimental: false,
        error_only: false,
        cache_hint: false,
        http_trace: false,
    }
}

#[test]
fn round2_matches_python_rounding() {
    assert_eq!(round2(123.456), 123.46);
    assert_eq!(round2(10.0), 10.0);
    assert_eq!(round2(1.005_000_1), 1.01);
    // Exact binary half boundaries: Python `round` ties to even, so these must
    // NOT use `f64::round` (ties away from zero) semantics.
    assert_eq!(round2(0.125), 0.12, "round(0.125, 2) == 0.12 in Python");
    assert_eq!(round2(0.375), 0.38, "round(0.375, 2) == 0.38 in Python");
    assert_eq!(round2(2.675), 2.67, "round(2.675, 2) == 2.67 in Python");
    assert_eq!(round2(-0.125), -0.12, "round(-0.125, 2) == -0.12 in Python");
}

#[test]
fn tags_prepend_version_and_benchmark() {
    let report = sample_report();
    let cfg = WandbExportConfig {
        tags: vec!["user-a".to_string(), "user-b".to_string()],
        benchmark_id: Some("0123456789abcdef".to_string()),
        ..Default::default()
    };
    let tags = build_tags(&report, &cfg);
    assert_eq!(tags[0], format!("aiperf-{}", report.aiperf_version));
    assert_eq!(tags[1], "benchmark-01234567");
    assert_eq!(&tags[2..], &["user-a".to_string(), "user-b".to_string()]);
}

#[test]
fn config_items_split_object_and_append_cli() {
    let cfg = WandbExportConfig {
        config_json: Some(r#"{"a":1,"nested":{"x":"y"}}"#.to_string()),
        cli_command: Some("aiperf profile".to_string()),
        ..Default::default()
    };
    let items = build_config_items(&cfg).unwrap();
    assert_eq!(items[0].key, "_wandb");
    assert_eq!(items[0].value_json, "{}");
    let by_key: std::collections::HashMap<_, _> = items
        .iter()
        .map(|i| (i.key.as_str(), i.value_json.as_str()))
        .collect();
    assert_eq!(by_key.get("a"), Some(&"1"));
    assert_eq!(by_key.get("nested"), Some(&r#"{"x":"y"}"#));
    assert_eq!(
        by_key.get("aiperf.cli_command"),
        Some(&r#""aiperf profile""#)
    );
}

#[test]
fn config_items_keep_exact_wide_record_ids() {
    let wide = r#"[{"id":"AA","hash_ids":[18446744073709551616]},{"id":"AB","hash_ids":[18446744073709551617]}]"#;
    let signed = r#"{"boundary":-9223372036854775808,"wide":-9223372036854775809}"#;
    for source in [
        format!(r#"{{"datasets":{wide},"signed_values":{signed}}}"#),
        "{\n \"datasets\": [ {\"id\": \"AA\", \"hash_ids\": [ 18446744073709551616 ]}, {\"id\": \"AB\", \"hash_ids\": [ 18446744073709551617 ]} ], \"signed_values\": {\"boundary\": -9223372036854775808, \"wide\": -9223372036854775809}\n}".to_owned(),
    ] {
        let cfg = WandbExportConfig {
            config_json: Some(source),
            ..Default::default()
        };
        let items = build_config_items(&cfg).unwrap();
        assert_eq!(items.len(), 3);
        assert_eq!(items[0].key, "_wandb");
        assert_eq!(items[1].key, "datasets");
        assert_eq!(items[1].value_json, wide);
        assert_eq!(items[2].key, "signed_values");
        assert_eq!(items[2].value_json, signed, "generic config JSON, not WEKA hash admission");
    }
}

#[test]
fn config_items_preserve_value_order_and_scalar_normalization() {
    let raw = r#"{"z":1e2,"a":{"z":1,"a":"A\n\t世界","z":2},"z":-0,"array":[1.2500,true,null]}"#;
    let serde_json::Value::Object(baseline) = serde_json::from_str(raw).unwrap() else {
        panic!("object fixture");
    };
    let expected: Vec<_> = baseline
        .iter()
        .map(|(key, value)| (key.clone(), serde_json::to_string(value).unwrap()))
        .collect();
    let cfg = WandbExportConfig {
        config_json: Some(raw.to_owned()),
        ..Default::default()
    };
    let actual: Vec<_> = build_config_items(&cfg)
        .unwrap()
        .into_iter()
        .skip(1)
        .map(|item| (item.key, item.value_json))
        .collect();
    assert_eq!(
        actual, expected,
        "emitted items must match the source object key order and scalar normalization"
    );
    assert_eq!(
        actual
            .iter()
            .map(|(key, _)| key.as_str())
            .collect::<Vec<_>>(),
        ["z", "a", "array"]
    );
}

#[test]
fn config_items_recursive_duplicates_keep_last_exact_values() {
    let raw = r#"{"z":0,"datasets":[{"id":"discarded","hash_ids":[18446744073709551616]}],"z":1,"datasets":[{"id":"AA","id":"AB","hash_ids":[18446744073709551616],"hash_ids":[18446744073709551617]}]}"#;
    let cfg = WandbExportConfig {
        config_json: Some(raw.to_owned()),
        ..Default::default()
    };
    let items = build_config_items(&cfg).unwrap();
    assert_eq!(
        items
            .iter()
            .map(|item| item.key.as_str())
            .collect::<Vec<_>>(),
        ["_wandb", "z", "datasets"]
    );
    assert_eq!(items[1].value_json, "1");
    assert_eq!(
        items[2].value_json,
        r#"[{"id":"AB","hash_ids":[18446744073709551617]}]"#
    );
}

#[test]
fn config_items_preserve_value_admission_domain_and_depth() {
    let mut cases = [
        "{}",
        "null",
        "false",
        "[]",
        "\"text\"",
        "",
        "{",
        "{} trailing",
        r#"{"n":NaN}"#,
        r#"{"n":Infinity}"#,
        r#"{"n":1e400}"#,
        r#"{"n":-1e400}"#,
        r#"{"n":01}"#,
        r#"{"text":"\uD800"}"#,
        r#"{"n":1.25,"n":2.5}"#,
        r#"{"n":18446744073709551616}"#,
        r#"{"n":-9223372036854775809}"#,
    ]
    .map(str::to_owned)
    .to_vec();
    cases.push(format!(
        "{{\"nested\":{}0{}}}",
        "[".repeat(160),
        "]".repeat(160)
    ));
    cases.push(format!("{{\"n\":{}}}", "9".repeat(400)));
    for raw in cases {
        let expected =
            serde_json::from_str::<serde_json::Value>(&raw).is_ok_and(|value| value.is_object());
        let cfg = WandbExportConfig {
            config_json: Some(raw.clone()),
            ..Default::default()
        };
        assert_eq!(
            build_config_items(&cfg).is_ok(),
            expected,
            "same admission for {raw:?}"
        );
    }
    let absent = build_config_items(&WandbExportConfig::default()).unwrap();
    assert_eq!(absent.len(), 1);
    assert_eq!(absent[0].key, "_wandb");

    // Discover the actual admission boundary for both container shapes. This
    // byte cap only bounds the probe; no particular accepted depth is assumed.
    const MAX_BOUNDARY_PROBE_BYTES: usize = 16 * 1024;
    for objects in [false, true] {
        let mut payload = "18446744073709551617".to_owned();
        let mut deepest = None;
        let rejected = loop {
            let source = format!(r#"{{"nested":{payload}}}"#);
            assert!(
                source.len() < MAX_BOUNDARY_PROBE_BYTES,
                "Value oracle must reach a bounded rejection"
            );
            if serde_json::from_str::<serde_json::Value>(&source).is_err() {
                break source;
            }
            deepest = Some((source, payload.clone()));
            payload = if objects {
                format!(r#"{{"next":{payload}}}"#)
            } else {
                format!("[{payload}]")
            };
        };
        let (source, expected_payload) = deepest.expect("wide leaf is admitted before nesting");
        let items = build_config_items(&WandbExportConfig {
            config_json: Some(source),
            ..Default::default()
        })
        .expect("the deepest Value-admitted tree must remain accepted");
        assert_eq!(items.len(), 2);
        assert_eq!(items[1].key, "nested");
        assert_eq!(
            items[1].value_json, expected_payload,
            "deepest admitted tree preserves the exact wide leaf"
        );
        assert!(
            build_config_items(&WandbExportConfig {
                config_json: Some(rejected),
                ..Default::default()
            })
            .is_err(),
            "the next oracle-rejected nesting must still fail"
        );
    }
}

/// Read the deliberately small fixture datastore independently of its writer.
/// Reject truncation, fragmentation, checksum corruption and duplicate run records.
fn offline_fixture_records(path: &Path) -> Vec<proto::Record> {
    use prost::Message as _;
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..7], b":W&B\xe1\xbe\x00");
    assert!(
        bytes.len() < 32768,
        "this small witness must not span blocks"
    );
    let mut records = Vec::new();
    let mut pos = 7;
    while pos < bytes.len() {
        assert!(pos + 7 <= bytes.len(), "complete frame header");
        let checksum = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        let len = usize::from(u16::from_le_bytes(
            bytes[pos + 4..pos + 6].try_into().unwrap(),
        ));
        let dtype = bytes[pos + 6];
        assert_eq!(dtype, 1, "the small fixture uses only FULL frames");
        assert!(
            len > 0 && pos + 7 + len <= bytes.len(),
            "complete frame body"
        );
        let data = &bytes[pos + 7..pos + 7 + len];
        let mut crc = u32::MAX;
        for byte in std::iter::once(dtype).chain(data.iter().copied()) {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ if crc & 1 != 0 { 0xedb8_8320 } else { 0 };
            }
        }
        assert_eq!(checksum, !crc, "independent IEEE CRC-32 check");
        let record = proto::Record::decode(data).unwrap();
        assert_eq!(record.num, records.len() as i64 + 1);
        records.push(record);
        pos += 7 + len;
    }
    assert_eq!(pos, bytes.len());
    assert_eq!(
        records.iter().filter(|record| record.run.is_some()).count(),
        1
    );
    assert_eq!(
        records
            .iter()
            .filter(|record| record.exit.is_some())
            .count(),
        1
    );
    assert_eq!(records.last().unwrap().exit.as_ref().unwrap().exit_code, 0);
    records
}

#[test]
fn offline_export_keeps_exact_wide_record_ids() {
    let wide = r#"[{"id":"AA","hash_ids":[18446744073709551616]},{"id":"AB","hash_ids":[18446744073709551617]}]"#;
    let signed = r#"{"boundary":-9223372036854775808,"wide":-9223372036854775809}"#;
    let mut cfg = sample_cfg();
    cfg.wandb.config_json = Some(format!(
        r#"{{"datasets":{wide},"signed_values":{signed},"model":"m"}}"#
    ));
    let dir = tempfile::tempdir().unwrap();
    WandbExporter
        .export(&sample_report(), dir.path(), &cfg)
        .unwrap();
    let run_dir = find_run_dir(dir.path());
    let files: Vec<_> = std::fs::read_dir(&run_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "wandb"))
        .collect();
    assert_eq!(files.len(), 1, "inspect the one actual datastore");
    let records = offline_fixture_records(&files[0]);
    let run = records
        .iter()
        .find_map(|record| record.run.as_ref())
        .unwrap();
    let items = &run.config.as_ref().unwrap().update;
    assert_eq!(
        items
            .iter()
            .map(|item| item.key.as_str())
            .collect::<Vec<_>>(),
        [
            "_wandb",
            "datasets",
            "signed_values",
            "model",
            "aiperf.cli_command"
        ]
    );
    let signed_item = items
        .iter()
        .find(|item| item.key == "signed_values")
        .unwrap();
    assert_eq!(
        signed_item.value_json, signed,
        "full emitted protobuf signed payload"
    );
    let signed_tokens: BTreeMap<String, Box<serde_json::value::RawValue>> =
        serde_json::from_str(&signed_item.value_json).unwrap();
    assert_eq!(signed_tokens["boundary"].get(), "-9223372036854775808");
    assert_eq!(signed_tokens["wide"].get(), "-9223372036854775809");
    let datasets = items.iter().find(|item| item.key == "datasets").unwrap();
    assert_eq!(
        datasets.value_json, wide,
        "exact protobuf config payload, not a substring"
    );
    let rows: Vec<BTreeMap<String, Box<serde_json::value::RawValue>>> =
        serde_json::from_str(&datasets.value_json).unwrap();
    assert_eq!(rows.len(), 2);
    let mut observed = Vec::new();
    for row in rows {
        let id: String = serde_json::from_str(row["id"].get()).unwrap();
        let ids: Vec<Box<serde_json::value::RawValue>> =
            serde_json::from_str(row["hash_ids"].get()).unwrap();
        assert_eq!(ids.len(), 1);
        observed.push((id, ids[0].get().to_owned()));
    }
    assert_eq!(
        observed,
        [
            ("AA".to_owned(), "18446744073709551616".to_owned()),
            ("AB".to_owned(), "18446744073709551617".to_owned()),
        ],
        "both actual record identities and bare scalar tokens survive distinctly"
    );
}

#[test]
fn config_json_must_be_object() {
    let cfg = WandbExportConfig {
        config_json: Some("[1,2,3]".to_string()),
        ..Default::default()
    };
    assert!(build_config_items(&cfg).is_err());
}

#[test]
fn default_run_name_from_benchmark_id() {
    assert_eq!(
        default_run_name_wandb(Some("abcd1234 effff")),
        "aiperf-abcd1234"
    );
    // No id: the oracle falls back to `aiperf-{int(time.time())}`.
    for absent in [None, Some("")] {
        let name = default_run_name_wandb(absent);
        let epoch = name.strip_prefix("aiperf-").expect("epoch fallback prefix");
        assert!(epoch.parse::<u64>().expect("epoch digits") > 0, "{name}");
    }
}

#[test]
fn cell_json_handles_absent_and_non_finite_values() {
    assert_eq!(cell_json(None), serde_json::Value::Null);
    assert_eq!(cell_json(Some(1.5)), serde_json::json!(1.5));
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(cell_json(Some(value)), serde_json::Value::Null);
    }
}

#[test]
fn large_record_spans_blocks_and_round_trips() {
    // A record larger than a 32768-byte block must split FIRST/MIDDLE*/LAST and
    // round-trip through the W&B SDK.
    let Some(python) = wandb_python() else {
        eprintln!("skipping: no wandb-bearing python (set AIPERF_WANDB_PYTHON)");
        return;
    };

    let big = "x".repeat(80_000);
    let record = proto::Record {
        num: 1,
        run: Some(proto::RunRecord {
            run_id: "spanid00".to_string(),
            project: "big".to_string(),
            config: Some(proto::ConfigRecord {
                update: vec![proto::ConfigItem {
                    key: "blob".to_string(),
                    nested_key: Vec::new(),
                    value_json: serde_json::to_string(&big).unwrap(),
                }],
                info: None,
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut store = datastore::DataStore::new();
    store.write(&record.to_bytes());

    let dir = scratch_dir("span");
    let path = dir.join("run-spanid00.wandb");
    std::fs::write(&path, store.into_bytes()).unwrap();

    let script = r#"
import sys, json
from wandb.sdk.internal.datastore import DataStore
from wandb.proto import wandb_internal_pb2 as pb
ds = DataStore(); ds.open_for_scan(sys.argv[1])
data = ds.scan_data()
r = pb.Record(); r.ParseFromString(data)
print(json.dumps({"len": len(r.run.config.update[0].value_json)}))
"#;
    let output = Command::new(&python)
        .arg("-c")
        .arg(script)
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "span decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let decoded: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    // 80000 chars + 2 quote chars in the JSON string.
    assert_eq!(decoded["len"], 80_002);
}

/// Locked W&B SDK version for the gated decode path: the record-stream
/// contract is bound to the pinned oracle's uv.lock.
const WANDB_LOCKED_SDK: &str = "0.28.2";

fn wandb_imports_at(python: &Path) -> bool {
    Command::new(python)
        .args(["-c", "import wandb"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn assert_locked_sdk(python: &Path) {
    let output = Command::new(python)
        .args(["-c", "import wandb; print(wandb.__version__)"])
        .output()
        .expect("query wandb version");
    let version = String::from_utf8_lossy(&output.stdout).trim().to_string();
    assert_eq!(
        version,
        WANDB_LOCKED_SDK,
        "W&B SDK must be the locked {WANDB_LOCKED_SDK} (pinned oracle uv.lock); \
         got {version} from {}",
        python.display()
    );
}

/// Name of the environment variable naming an explicit W&B SDK interpreter.
const AIPERF_WANDB_PYTHON_ENV: &str = "AIPERF_WANDB_PYTHON";

/// Locate the W&B SDK interpreter for independent decoding. An explicitly set
/// `AIPERF_WANDB_PYTHON` must exist, import wandb, and match the locked SDK —
/// an invalid explicit interpreter FAILS rather than falling back or silently
/// skipping; absent-and-unset skips with a loud log line.
///
/// The read goes through the environment owner; a non-Unicode value is treated
/// as absent, so a corrupt value still reaches the default interpreter probe
/// instead of failing the harness.
fn wandb_python() -> Option<PathBuf> {
    if let Some(p) = aiperf_core::env::read_raw(AIPERF_WANDB_PYTHON_ENV)
        .ok()
        .flatten()
    {
        let p = PathBuf::from(p);
        assert!(
            p.exists() && wandb_imports_at(&p),
            "AIPERF_WANDB_PYTHON is set but is not a wandb-bearing interpreter: {}",
            p.display()
        );
        assert_locked_sdk(&p);
        return Some(p);
    }
    let candidate = aiperf_test_support::workspace_root().join(".venv/bin/python");
    if candidate.exists() && wandb_imports_at(&candidate) {
        assert_locked_sdk(&candidate);
        return Some(candidate);
    }
    eprintln!(
        "LOUD SKIP: no wandb-bearing python at the default .venv path; \
         SDK-decode gates skipped (set AIPERF_WANDB_PYTHON to an interpreter \
         with wandb {WANDB_LOCKED_SDK} to run them)"
    );
    None
}

/// Decode the emitted `.wandb` with the wandb SDK itself and assert record
/// contents. Skipped (not failed) when no wandb interpreter is available.
#[test]
fn wandb_file_decodes_with_sdk() {
    let Some(python) = wandb_python() else {
        eprintln!("skipping: no wandb-bearing python (set AIPERF_WANDB_PYTHON)");
        return;
    };

    let dir = scratch_dir("decode");
    WandbExporter
        .export(&sample_report(), &dir, &sample_cfg())
        .unwrap();
    let run_dir = find_run_dir(&dir);
    let wandb_file = std::fs::read_dir(&run_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|x| x.to_str()) == Some("wandb"))
        .unwrap();

    let script = r#"
import sys, json
from wandb.sdk.internal.datastore import DataStore
from wandb.proto import wandb_internal_pb2 as pb
ds = DataStore(); ds.open_for_scan(sys.argv[1])
kinds = []
run = None
history_items = []
summary_items = []
have_summary = have_history = have_exit = False
while True:
    data = ds.scan_data()
    if data is None: break
    r = pb.Record(); r.ParseFromString(data)
    which = r.WhichOneof("record_type")
    kinds.append(which)
    if which == "run": run = r.run
    if which == "summary":
        have_summary = True
        summary_items = [{"key": i.key, "value_json": i.value_json} for i in r.summary.update]
    if which == "history":
        have_history = True
        history_items = [{"key": i.key, "value_json": i.value_json} for i in r.history.item]
    if which == "exit": have_exit = True
assert run is not None, "no run record"
out = {
    "project": run.project,
    "entity": run.entity,
    "display_name": run.display_name,
    "tags": list(run.tags),
    "config_keys": [c.key for c in run.config.update],
    "kinds": kinds,
    "history_items": history_items,
    "summary_items": summary_items,
    "have_summary": have_summary,
    "have_history": have_history,
    "have_exit": have_exit,
}
print(json.dumps(out))
"#;
    let output = Command::new(&python)
        .arg("-c")
        .arg(script)
        .arg(&wandb_file)
        .output()
        .expect("run wandb decode");
    assert!(
        output.status.success(),
        "decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let decoded: serde_json::Value = serde_json::from_slice(&output.stdout).expect("decode json");

    assert_eq!(decoded["project"], "aiperf-demo");
    assert_eq!(decoded["entity"], "nv-team");
    assert_eq!(decoded["display_name"], "aiperf-abcd1234");
    let tags: Vec<String> = decoded["tags"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap().to_string())
        .collect();
    assert!(tags.iter().any(|t| t.starts_with("aiperf-")));
    assert!(tags.contains(&"benchmark-abcd1234".to_string()));
    assert!(tags.contains(&"mytag".to_string()));
    let config_keys: Vec<String> = decoded["config_keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap().to_string())
        .collect();
    assert!(config_keys.contains(&"_wandb".to_string()));
    assert!(config_keys.contains(&"a".to_string()));
    assert!(config_keys.contains(&"aiperf.cli_command".to_string()));
    assert_eq!(decoded["have_summary"], true);
    assert_eq!(decoded["have_history"], true);
    assert_eq!(decoded["have_exit"], true);
    let expected_scalars = serde_json::json!([
        {"key": "metrics/request_throughput/avg", "value_json": "123.456"},
        {"key": "metrics/benchmark_duration/avg", "value_json": "10.0"},
        {"key": "_step", "value_json": "0"},
        {"key": "_runtime", "value_json": "0"},
    ]);
    assert_eq!(decoded["history_items"], expected_scalars);
    assert_eq!(decoded["summary_items"], expected_scalars);
}

/// Console metadata built from the production catalog, exactly as the CLI plan
/// builds `ConsoleTxtExportConfig.metrics`.
fn catalog_console_cfg() -> ConsoleTxtExportConfig {
    use aiperf_core::model::metrics::capabilities::Capabilities;
    use aiperf_core::model::metrics::catalog::{CATALOG, MetricFlags};

    let metrics = CATALOG
        .iter()
        .map(|spec| {
            (
                spec.def.id.to_string(),
                ConsoleMetricMeta {
                    header: spec.def.header.to_owned(),
                    group: spec.console_group.as_str().to_owned(),
                    display_order: spec.def.display_order,
                    internal: spec.flags.developer_internal(),
                    experimental: spec.flags.contains(MetricFlags::EXPERIMENTAL),
                    error_only: spec.applies.contains(Capabilities::UNSUCCESSFUL),
                    cache_hint: false,
                    http_trace: spec.applies.contains(Capabilities::HTTP_TRACE),
                },
            )
        })
        .collect();
    ConsoleTxtExportConfig {
        metrics,
        ..ConsoleTxtExportConfig::default()
    }
}

/// A metric entry with one unlabeled series of the given stats.
fn golden_entry(unit: &str, stats: ReportStats) -> MetricEntry {
    MetricEntry {
        metric_type: "scalar",
        unit: unit.to_string(),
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

fn finite(value: f64) -> Option<ReportValue> {
    Some(ReportValue::Finite(value))
}

#[test]
fn finite_variant_with_non_finite_payload_is_omitted() {
    let mut report = NativeReport::new(&AccumulatorSummary::new(), None);
    report.metrics.insert(
        "request_latency".to_string(),
        golden_entry(
            "ms",
            ReportStats::Distribution(ReportDistributionStats {
                count: Some(10),
                avg: finite(f64::NAN),
                min: finite(f64::INFINITY),
                max: finite(f64::NEG_INFINITY),
                std: None,
                sum: None,
                percentiles: BTreeMap::from([
                    ("p99".to_string(), ReportValue::Finite(9.875)),
                    ("p90".to_string(), ReportValue::NonFinite(f64::NAN)),
                    ("p50".to_string(), ReportValue::Finite(5.25)),
                ]),
            }),
        ),
    );

    let rows = build_metric_rows(&report, &catalog_console_cfg());
    assert_eq!(
        build_metric_scalars(&rows, true),
        [
            ("metrics/request_latency/p99".to_string(), 9.875),
            ("metrics/request_latency/p50".to_string(), 5.25),
        ],
        "NaN and both infinities are omitted even inside ReportValue::Finite"
    );
    let items = build_history_items(&rows, true);
    assert_eq!(
        items
            .iter()
            .map(|item| item.key.as_str())
            .collect::<Vec<_>>(),
        [
            "metrics/request_latency/p99",
            "metrics/request_latency/p50",
            "_step",
            "_runtime",
        ]
    );
    assert!(
        items.iter().all(|item| item.value_json != "null"),
        "omitted cells must not leave scalar keys whose JSON value is null"
    );
}

/// The pinned oracle's W&B export decisions, compared as parsed JSON values
/// (schema `aiperf.wandb-oracle/1`):
/// summary-table labels/cells/row order exactly, run tags except the version
/// tag each side stamps for itself, the with-benchmark-id run name, and the
/// config transport by feeding the oracle's captured payload through the
/// native item builder and comparing the reconstructed map. The oracle
/// fixture's excluded tags (group NONE, ERROR_ONLY, SPEC_DECODE group) must
/// produce no native rows.
#[test]
fn wandb_oracle_golden() {
    let golden: serde_json::Value = serde_json::from_slice(
        &std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/export_wandb/golden/wandb_oracle.json"),
        )
        .expect("read wandb oracle golden"),
    )
    .expect("parse wandb oracle golden");
    assert_eq!(golden["schema"], "aiperf.wandb-oracle/1");

    // The same records the dump script constructed on the oracle.
    let mut report = NativeReport::new(&AccumulatorSummary::new(), None);
    report.metrics.insert(
        "time_to_first_token".to_string(),
        golden_entry(
            "ms",
            ReportStats::Distribution(ReportDistributionStats {
                count: Some(10),
                avg: finite(0.125),
                min: finite(0.1),
                max: finite(9.9),
                std: finite(1.1),
                sum: None,
                percentiles: BTreeMap::from([
                    ("p99".to_string(), ReportValue::Finite(8.8)),
                    ("p90".to_string(), ReportValue::Finite(7.7)),
                    ("p50".to_string(), ReportValue::Finite(0.5)),
                ]),
            }),
        ),
    );
    report.metrics.insert(
        "request_throughput".to_string(),
        golden_entry(
            "req/s",
            ReportStats::Scalar(ReportScalarStats {
                value: ReportValue::Finite(42.5),
                count: Some(1),
            }),
        ),
    );
    report.metrics.insert(
        "completed_request_count".to_string(),
        golden_entry(
            "requests",
            ReportStats::Counter(
                aiperf_core::model::report::report_output::ReportCounterStats {
                    total: ReportValue::Finite(970.0),
                    rate: None,
                    rate_avg: None,
                    rate_min: None,
                    rate_max: None,
                    rate_std: None,
                },
            ),
        ),
    );
    report.metrics.insert(
        "request_latency".to_string(),
        golden_entry(
            "ms",
            ReportStats::Distribution(ReportDistributionStats {
                count: None,
                avg: Some(ReportValue::NonFinite(f64::NAN)),
                min: finite(1.0),
                max: Some(ReportValue::NonFinite(f64::NAN)),
                std: None,
                sum: None,
                percentiles: BTreeMap::new(),
            }),
        ),
    );
    // Filtered out on both sides: group NONE, ERROR_ONLY, and the SPEC_DECODE
    // group, which the W&B table does not render.
    for (tag, value) in [
        ("benchmark_duration", 9.5),
        ("error_request_count", 3.0),
        ("spec_decode_acceptance_length", 2.5),
    ] {
        report.metrics.insert(
            tag.to_string(),
            golden_entry(
                "requests",
                ReportStats::Scalar(ReportScalarStats {
                    value: ReportValue::Finite(value),
                    count: Some(1),
                }),
            ),
        );
    }

    let rows = build_metric_rows(&report, &catalog_console_cfg());
    let actual_rows: Vec<serde_json::Value> = rows
        .iter()
        .map(|row| {
            let mut cells = vec![serde_json::Value::String(row.label.clone())];
            for cell in row.cells {
                cells.push(match cell {
                    Some(value) => serde_json::Value::String(json_number(round2(value))),
                    None => serde_json::Value::Null,
                });
            }
            serde_json::Value::Array(cells)
        })
        .collect();
    assert_eq!(
        &serde_json::Value::Array(actual_rows),
        &golden["rows"],
        "summary_metrics rows differ from the oracle golden"
    );
    assert_eq!(
        golden["columns"],
        serde_json::json!(["Metric", "avg", "min", "max", "p99", "p90", "p50", "std"]),
        "column order"
    );

    let scalars = build_metric_scalars(&rows, true);
    assert_eq!(
        scalars.len(),
        10,
        "only finite visible cells become scalars"
    );
    assert_eq!(
        scalars.first(),
        Some(&("metrics/time_to_first_token/avg".to_string(), 0.125)),
        "scalars retain the unrounded value while the table renders 0.12"
    );
    assert_eq!(
        scalars.last(),
        Some(&("metrics/completed_request_count/avg".to_string(), 970.0))
    );
    assert!(
        !scalars.iter().any(|(key, _)| {
            matches!(
                key.as_str(),
                "metrics/request_latency/avg" | "metrics/request_latency/max"
            )
        }),
        "non-finite cells are skipped"
    );
    assert!(
        build_metric_scalars(&rows, false).is_empty(),
        "incomplete results emit no comparable metric scalars"
    );

    // Tags: the version tag differs by construction (each side stamps its own
    // `aiperf-<version>`); the benchmark and user tags must match exactly.
    let mut cfg = WandbExportConfig {
        tags: vec!["fixture-tag".to_string()],
        benchmark_id: Some("abcd1234-payload".to_string()),
        ..Default::default()
    };
    let native_tags = build_tags(&report, &cfg);
    assert!(native_tags[0].starts_with("aiperf-"));
    let golden_tags = golden["tags"].as_array().expect("golden tags");
    assert!(golden_tags[0].as_str().unwrap().starts_with("aiperf-"));
    assert_eq!(&native_tags[1..], &golden_tags[1..], "non-version tags");

    assert_eq!(
        default_run_name_wandb(Some("abcd1234-payload")),
        golden["run_name_with_id"].as_str().unwrap(),
        "run name with id"
    );

    // Config transport: feed the oracle's own payload bytes through the
    // native item builder; the reconstructed map must equal the oracle's
    // payload (the native sink prepends its `_wandb` bookkeeping entry; the
    // projection that produces these bytes upstream has its own parity gate).
    let payload_text = serde_json::to_string(&golden["config_payload"]).expect("payload text");
    cfg.config_json = Some(payload_text);
    let items = build_config_items(&cfg).expect("config items");
    let mut projected = serde_json::Map::new();
    for item in items {
        if item.key == "_wandb" {
            continue;
        }
        projected.insert(
            item.key.clone(),
            serde_json::from_str(&item.value_json).expect("value json"),
        );
    }
    assert_eq!(
        serde_json::Value::Object(projected),
        golden["config_payload"],
        "config payload"
    );
}

/// The golden's artifact-selection section: the oracle's glob list does not
/// select root TSV files, follows the symlink (deduped against its target),
/// and is case-sensitive; the native predicate adds the failures.tsv lineage,
/// skips symlinks, and is case-insensitive — the recorded extensions.
#[cfg(unix)]
#[test]
fn wandb_oracle_golden_artifact_selection() {
    let golden: serde_json::Value = serde_json::from_slice(
        &std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/export_wandb/golden/wandb_oracle.json"),
        )
        .expect("read wandb oracle golden"),
    )
    .expect("parse wandb oracle golden");

    let oracle_names: Vec<&str> = golden["artifact_names"]
        .as_array()
        .expect("golden artifact names")
        .iter()
        .map(|name| name.as_str().unwrap())
        .collect();
    assert!(
        oracle_names.contains(&"link.json"),
        "oracle follows symlinks"
    );
    assert!(
        !oracle_names.contains(&"failures.tsv"),
        "oracle has no tsv glob"
    );
    assert!(
        !oracle_names.contains(&"plots/x.PNG"),
        "oracle glob is case-sensitive"
    );
    for name in [
        "out.csv",
        "run_timeslices.csv",
        "data.jsonl",
        "m.parquet",
        "plots/latency.html",
    ] {
        assert!(oracle_names.contains(&name), "oracle selects {name}");
        assert!(
            crate::export::wandb::online::artifact_selected(!name.contains('/'), name),
            "native selects {name}"
        );
    }
    assert!(crate::export::wandb::online::artifact_selected(
        true,
        "failures.tsv"
    ));
    assert!(crate::export::wandb::online::artifact_selected(
        false,
        "plots/x.PNG"
    ));
    assert!(!crate::export::wandb::online::artifact_selected(
        false,
        "nested/deep.json"
    ));
}

/// Pin the native offline datastore's extended inventory — the
/// SDK-decodable stream (header, run, files(requirements.txt), telemetry,
/// artifact(run_table), files(media), telemetry, history, summary, telemetry,
/// exit; the aiperf-run artifact record joins when eligible files exist) and
/// the staged tree (content-addressed `media/table/summary_metrics_0_<hash>.
/// table.json`, `requirements.txt`, the staged run_table payload copy, no
/// debug logs). The pinned oracle's offline stream under locked SDK 0.28.2 is
/// the fourteen-record superset (the recorded oracle cells).
/// Skipped (not failed) when no wandb-bearing interpreter
/// is available.
#[test]
fn native_offline_datastore_inventory_matches_the_recorded_extension() {
    let Some(python) = wandb_python() else {
        eprintln!("skipping: no wandb-bearing python (set AIPERF_WANDB_PYTHON)");
        return;
    };

    let dir = scratch_dir("inventory");
    WandbExporter
        .export(&sample_report(), &dir, &sample_cfg())
        .unwrap();
    let run_dir = find_run_dir(&dir);

    // Staged file tree (relative paths).
    let mut staged = Vec::new();
    let mut stack = vec![run_dir.clone()];
    while let Some(current) = stack.pop() {
        for entry in std::fs::read_dir(&current).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else {
                staged.push(
                    path.strip_prefix(&run_dir)
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .to_string(),
                );
            }
        }
    }
    staged.sort();

    let script = r#"
import sys, json
from wandb.sdk.internal.datastore import DataStore
from wandb.proto import wandb_internal_pb2 as pb
ds = DataStore(); ds.open_for_scan(sys.argv[1])
kinds = []
artifacts = []
telemetries = []
run_telemetry = None
while True:
    data = ds.scan_data()
    if data is None: break
    r = pb.Record(); r.ParseFromString(data)
    which = r.WhichOneof("record_type")
    kinds.append(which)
    if which == "run" and r.run.HasField("telemetry"):
        t = r.run.telemetry
        run_telemetry = {"platform": t.platform, "python_version": t.python_version,
                         "cli_version": t.cli_version, "offline": t.feature.offline,
                         "table": t.feature.table, "finish": t.feature.finish}
    if which == "artifact":
        a = r.artifact
        artifacts.append({
            "name": a.name, "type": a.type, "aliases": list(a.aliases),
            "finalize": a.finalize, "digest": a.digest,
            "storage_policy": a.manifest.storage_policy,
            "entries": [{"path": c.path, "local_path": c.local_path, "size": c.size,
                         "digest": c.digest} for c in a.manifest.contents],
        })
    if which == "telemetry":
        t = r.telemetry
        telemetries.append({"platform": t.platform, "python_version": t.python_version,
                            "cli_version": t.cli_version, "offline": t.feature.offline,
                            "table": t.feature.table, "finish": t.feature.finish})
print(json.dumps({"kinds": kinds, "artifacts": artifacts, "telemetries": telemetries,
                  "run_telemetry": run_telemetry}))
"#;
    let wandb_file = run_dir
        .read_dir()
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|x| x.to_str()) == Some("wandb"))
        .unwrap();
    let output = Command::new(&python)
        .arg("-c")
        .arg(script)
        .arg(&wandb_file)
        .output()
        .expect("run wandb decode");
    assert!(
        output.status.success(),
        "decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let decoded: serde_json::Value = serde_json::from_slice(&output.stdout).expect("decode json");
    let kinds: Vec<String> = serde_json::from_value(decoded["kinds"].clone()).expect("kinds");

    assert_eq!(
        kinds,
        if cfg!(unix) {
            vec![
                "header",
                "run",
                "files",
                "telemetry",
                "artifact",
                "files",
                "telemetry",
                "history",
                "summary",
                "telemetry",
                "exit",
            ]
        } else {
            // Non-Unix staging is fail-closed: no artifact records.
            vec![
                "header",
                "run",
                "files",
                "telemetry",
                "files",
                "telemetry",
                "history",
                "summary",
                "telemetry",
                "exit",
            ]
        },
        "native offline record stream is the recorded extended stream (no eligible files here)"
    );

    // The staged run-dir tree is the media table, requirements.txt, and the
    // datastore; the run_table payload copy lives under wandb/artifacts/.
    let media_name = staged
        .iter()
        .find(|f| f.starts_with("files/media/table/summary_metrics_0_"))
        .expect("content-addressed media table file")
        .clone();
    assert!(
        media_name.ends_with(".table.json"),
        "media table name: {media_name}"
    );
    assert_eq!(
        staged,
        [
            media_name,
            "files/requirements.txt".to_string(),
            wandb_file
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .to_string(),
        ],
        "native staged tree is media table + requirements.txt + datastore"
    );

    // The SDK's own decoder reads the artifact and telemetry records.
    let artifacts = decoded["artifacts"].as_array().unwrap();
    if cfg!(unix) {
        assert_eq!(artifacts.len(), 1, "only the implicit run_table artifact");
    } else {
        assert!(artifacts.is_empty(), "non-Unix staging is fail-closed");
    }
    #[cfg(unix)]
    {
        assert_eq!(artifacts[0]["type"], "run_table");
        assert_eq!(artifacts[0]["aliases"], serde_json::json!(["latest"]));
        assert_eq!(artifacts[0]["finalize"], true);
        assert_eq!(artifacts[0]["storage_policy"], "wandb-storage-policy-v1");
        let entries = artifacts[0]["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["path"], "summary_metrics.table.json");
        let local_path = entries[0]["local_path"].as_str().unwrap();
        assert!(
            local_path.contains("wandb/artifacts/staging/"),
            "run_table payload references the staged copy: {local_path}"
        );
        assert_eq!(
            std::fs::metadata(local_path).unwrap().len() as i64,
            entries[0]["size"].as_i64().unwrap(),
            "staged copy size matches the manifest entry"
        );
    }

    let telemetries = decoded["telemetries"].as_array().unwrap();
    assert_eq!(
        telemetries.len(),
        3,
        "init + table + finish telemetry records"
    );
    assert_eq!(telemetries[0]["table"], false);
    assert_eq!(telemetries[0]["finish"], false);
    assert_eq!(telemetries[1]["table"], true);
    assert_eq!(telemetries[2]["finish"], true);
    for t in telemetries {
        assert_eq!(t["offline"], true);
        assert_eq!(t["platform"], telemetry_platform());
        // No Python/SDK facts are fabricated by the native writer.
        assert_eq!(t["python_version"], "");
        assert_eq!(t["cli_version"], "");
    }
    let run_telemetry = &decoded["run_telemetry"];
    assert_eq!(run_telemetry["offline"], true);
    assert_eq!(run_telemetry["platform"], telemetry_platform());
}

/// The implicit `run_table` artifact record: SDK-shaped identity, aliases,
/// storage policy, and a manifest entry referencing the staged Table.to_json
/// payload copy with a content-matching digest.
#[cfg(unix)]
#[test]
fn offline_run_table_artifact_record_matches_sdk_shape() {
    let dir = scratch_dir("run-table-artifact");
    let report = sample_report();
    let cfg = sample_cfg();
    WandbExporter.export(&report, &dir, &cfg).unwrap();
    let run_dir = find_run_dir(&dir);
    let wandb_file = std::fs::read_dir(&run_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|x| x.to_str()) == Some("wandb"))
        .unwrap();
    let records = offline_fixture_records(&wandb_file);

    let run_id = records
        .iter()
        .find_map(|record| record.run.as_ref())
        .unwrap()
        .run_id
        .clone();
    let artifacts: Vec<_> = records
        .iter()
        .filter_map(|record| record.artifact.as_ref())
        .collect();
    assert_eq!(artifacts.len(), 1, "no eligible files: only run_table");
    let artifact = artifacts[0];
    assert_eq!(artifact.run_id, run_id);
    assert_eq!(artifact.name, format!("run-{run_id}-summary_metrics"));
    assert_eq!(artifact.r#type, "run_table");
    assert_eq!(artifact.project, "aiperf-demo");
    assert_eq!(artifact.entity, "nv-team");
    assert_eq!(artifact.aliases, ["latest"]);
    assert!(artifact.finalize);
    assert_eq!(artifact.client_id.len(), 128);
    assert_eq!(artifact.sequence_client_id.len(), 128);
    assert_ne!(artifact.client_id, artifact.sequence_client_id);

    let manifest = artifact.manifest.as_ref().unwrap();
    assert_eq!(manifest.version, 1);
    assert_eq!(manifest.storage_policy, "wandb-storage-policy-v1");
    assert_eq!(manifest.storage_policy_config.len(), 1);
    assert_eq!(manifest.storage_policy_config[0].key, "storageLayout");
    assert_eq!(manifest.storage_policy_config[0].value_json, "\"V2\"");
    assert_eq!(manifest.contents.len(), 1);
    let entry = &manifest.contents[0];
    assert_eq!(entry.path, "summary_metrics.table.json");
    let staged = std::fs::read(&entry.local_path).unwrap();
    assert_eq!(entry.size as usize, staged.len());
    assert_eq!(
        entry.digest,
        base64::engine::general_purpose::STANDARD.encode(md5::Md5::digest(&staged))
    );
    assert_eq!(
        artifact.digest,
        crate::export::wandb::online::manifest_digest_hex(
            [("summary_metrics.table.json", entry.digest.as_str())].into_iter()
        )
    );
    // The staged copy holds the Table.to_json payload, not the media JSON.
    let rows = build_metric_rows(&report, &cfg.console_txt);
    assert_eq!(
        staged,
        crate::export::wandb::online::artifact_table_json(&rows).unwrap()
    );
    assert!(entry.local_path.contains("wandb/artifacts/staging/"));
}

/// The manifest digest algorithm is pinned against captured locked-SDK oracle
/// bytes (the probe's run_table and aiperf-run manifests), so a
/// prefix, separator, or name-sorting regression in the production helper
/// fails against the oracle's own recorded digests — not against itself.
#[cfg(unix)]
#[test]
fn manifest_digest_matches_captured_oracle_bytes() {
    assert_eq!(
        crate::export::wandb::online::manifest_digest_hex(
            [("summary_metrics.table.json", "fnbOFxFYouT6xFbcNKKP8Q==")].into_iter()
        ),
        "d74c51e0623bb7fc5f4ac46dfc707607"
    );
    assert_eq!(
        crate::export::wandb::online::manifest_digest_hex(
            [
                ("out.csv", "ndTkYSaMgDT1yFZOFVxnpg=="),
                ("plots/latency.html", "ndTkYSaMgDT1yFZOFVxnpg=="),
                ("profile_export_aiperf.json", "ndTkYSaMgDT1yFZOFVxnpg=="),
            ]
            .into_iter()
        ),
        "00e1c687c1956cd52625beca72ea517c"
    );
    // Name-sorting is the caller's contract: the same entries unsorted must
    // diverge from the oracle's sorted-order digest.
    assert_ne!(
        crate::export::wandb::online::manifest_digest_hex(
            [
                ("profile_export_aiperf.json", "ndTkYSaMgDT1yFZOFVxnpg=="),
                ("out.csv", "ndTkYSaMgDT1yFZOFVxnpg=="),
                ("plots/latency.html", "ndTkYSaMgDT1yFZOFVxnpg=="),
            ]
            .into_iter()
        ),
        "00e1c687c1956cd52625beca72ea517c"
    );
}

/// Telemetry records carry the honest native field set: offline + init flags
/// always, the table flag after the table logs, finish at the end, and the
/// SDK-vocabulary platform string.
#[test]
fn offline_telemetry_records_carry_native_flags() {
    let dir = scratch_dir("telemetry");
    WandbExporter
        .export(&sample_report(), &dir, &sample_cfg())
        .unwrap();
    let run_dir = find_run_dir(&dir);
    let wandb_file = std::fs::read_dir(&run_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|x| x.to_str()) == Some("wandb"))
        .unwrap();
    let records = offline_fixture_records(&wandb_file);

    let run = records
        .iter()
        .find_map(|record| record.run.as_ref())
        .unwrap();
    let embedded = run.telemetry.as_ref().expect("run record telemetry");
    assert!(embedded.feature.as_ref().unwrap().offline);

    let telemetries: Vec<_> = records
        .iter()
        .filter_map(|record| record.telemetry.as_ref())
        .collect();
    assert_eq!(telemetries.len(), 3);
    let flags: Vec<(bool, bool)> = telemetries
        .iter()
        .map(|t| {
            let f = t.feature.as_ref().unwrap();
            (f.table, f.finish)
        })
        .collect();
    assert_eq!(flags, [(false, false), (true, false), (true, true)]);
    for t in telemetries {
        let f = t.feature.as_ref().unwrap();
        assert!(f.offline && f.set_init_name && f.set_init_tags && f.set_init_config);
        assert_eq!(t.platform, telemetry_platform());
    }
}

/// The versioned `aiperf-run` artifact stages copies of the eligible files
/// (the SDK's mutable-policy semantics): manifest entries name the staged
/// copies under `wandb/artifacts/staging/export-<run_id>/`, with digests and
/// sizes verified against the staged bytes. Symlinked entries are refused,
/// and the staged copies are independent of the sources after export.
#[cfg(unix)]
#[test]
fn offline_aiperf_run_artifact_stages_copies() {
    let dir = scratch_dir("aiperf-run-artifact");
    let root = dir.canonicalize().unwrap();
    for (rel, bytes) in [
        ("profile_export_aiperf.json", b"{}".as_slice()),
        ("out.csv", b"a,b\n".as_slice()),
        ("failures.tsv", b"col\n".as_slice()),
        ("plots/latency.html", b"<html></html>".as_slice()),
        ("images/logo.PNG", b"png".as_slice()),
        ("nested/deep.json", b"{}".as_slice()),
    ] {
        let path = dir.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }
    std::fs::create_dir_all(dir.join("wandb")).unwrap();
    std::fs::write(dir.join("wandb/state.run"), b"x").unwrap();
    std::os::unix::fs::symlink(dir.join("out.csv"), dir.join("link.csv")).unwrap();

    WandbExporter
        .export(&sample_report(), &dir, &sample_cfg())
        .unwrap();
    let run_dir = find_run_dir(&dir);
    let wandb_file = std::fs::read_dir(&run_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|x| x.to_str()) == Some("wandb"))
        .unwrap();
    let records = offline_fixture_records(&wandb_file);
    let run_id = records
        .iter()
        .find_map(|record| record.run.as_ref())
        .unwrap()
        .run_id
        .clone();
    let artifacts: Vec<_> = records
        .iter()
        .filter_map(|record| record.artifact.as_ref())
        .collect();
    assert_eq!(artifacts.len(), 2, "run_table + aiperf-run artifacts");
    let artifact = artifacts
        .iter()
        .find(|a| a.r#type == "aiperf-run")
        .expect("aiperf-run artifact record");
    assert_eq!(artifact.name, format!("aiperf-{run_id}"));
    assert!(artifact.finalize);
    assert_eq!(artifact.aliases, ["latest"]);

    let manifest = artifact.manifest.as_ref().unwrap();
    let paths: Vec<&str> = manifest.contents.iter().map(|e| e.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            "failures.tsv",
            "images/logo.PNG",
            "out.csv",
            "plots/latency.html",
            "profile_export_aiperf.json",
        ],
        "root data files + recursive media, path-sorted; symlink and nested JSON excluded"
    );
    let staging_prefix = root
        .join("wandb/artifacts/staging")
        .join(format!("export-{run_id}"))
        .join("aiperf-run");
    for entry in &manifest.contents {
        let staged_path = PathBuf::from(&entry.local_path);
        assert!(
            staged_path.starts_with(&staging_prefix),
            "manifest names the staged copy in the aiperf-run namespace: {}",
            entry.local_path
        );
        assert_eq!(staged_path, staging_prefix.join(&entry.path));
        let staged_bytes = std::fs::read(&staged_path).unwrap();
        let source_bytes = std::fs::read(root.join(&entry.path)).unwrap();
        assert_eq!(staged_bytes, source_bytes, "staged copy mirrors the source");
        assert_eq!(entry.size as usize, staged_bytes.len());
        assert_eq!(
            entry.digest,
            base64::engine::general_purpose::STANDARD.encode(md5::Md5::digest(&staged_bytes))
        );
    }
    assert_eq!(
        artifact.digest,
        crate::export::wandb::online::manifest_digest_hex(
            manifest
                .contents
                .iter()
                .map(|entry| (entry.path.as_str(), entry.digest.as_str()))
        )
    );
    // The staged copies are independent of the sources after export: deleting
    // a source leaves the manifest's bytes intact for a later `wandb sync`.
    std::fs::remove_file(root.join("out.csv")).unwrap();
    assert_eq!(
        std::fs::read(staging_prefix.join("out.csv")).unwrap(),
        b"a,b\n"
    );
}

/// A pre-existing symlink at the staging path fails the export closed rather
/// than redirecting the staged writes outside the artifact tree.
#[cfg(unix)]
#[test]
fn offline_staging_refuses_preexisting_symlink() {
    let dir = scratch_dir("staging-symlink");
    let decoy = scratch_dir("staging-decoy");
    std::fs::create_dir_all(dir.join("wandb")).unwrap();
    std::os::unix::fs::symlink(&decoy, dir.join("wandb/artifacts")).unwrap();

    let result = WandbExporter.export(&sample_report(), &dir, &sample_cfg());
    assert!(
        result.is_err(),
        "staging through a symlink must fail closed"
    );
    let escaped: Vec<_> = std::fs::read_dir(&decoy).unwrap().collect();
    assert!(
        escaped.is_empty(),
        "no bytes escaped into the symlink target"
    );
    // The staged datastore was never produced: the run dir has no .wandb file.
    let run_dir = find_run_dir(&dir);
    assert!(
        !run_dir.read_dir().unwrap().filter_map(|e| e.ok()).any(|e| e
            .path()
            .extension()
            .and_then(|x| x.to_str())
            == Some("wandb")),
        "no datastore without successful staging"
    );
}

/// A benchmark file named `summary_metrics.table.json` at the artifact root
/// is eligible for the `aiperf-run` bundle; it must not collide with the
/// generated run_table payload's staged leaf, which lives in the reserved
/// `run_table/` staging namespace.
#[cfg(unix)]
#[test]
fn offline_staging_namespaces_generated_and_collected_payloads() {
    let dir = scratch_dir("staging-namespace");
    std::fs::write(
        dir.join("summary_metrics.table.json"),
        b"{\"custom\":true}\n",
    )
    .unwrap();
    std::fs::write(dir.join("out.csv"), b"a,b\n").unwrap();
    WandbExporter
        .export(&sample_report(), &dir, &sample_cfg())
        .unwrap();
    let run_dir = find_run_dir(&dir);
    let wandb_file = std::fs::read_dir(&run_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|x| x.to_str()) == Some("wandb"))
        .unwrap();
    let records = offline_fixture_records(&wandb_file);
    let artifacts: Vec<_> = records
        .iter()
        .filter_map(|record| record.artifact.as_ref())
        .collect();
    assert_eq!(artifacts.len(), 2, "run_table + aiperf-run artifacts");
    let table = artifacts
        .iter()
        .find(|a| a.r#type == "run_table")
        .expect("run_table artifact record");
    let bundle = artifacts
        .iter()
        .find(|a| a.r#type == "aiperf-run")
        .expect("aiperf-run artifact record");
    let table_entry = &table.manifest.as_ref().unwrap().contents[0];
    assert!(
        table_entry
            .local_path
            .contains("run_table/summary_metrics.table.json"),
        "generated payload stages in the reserved namespace: {}",
        table_entry.local_path
    );
    let bundle_entry = bundle
        .manifest
        .as_ref()
        .unwrap()
        .contents
        .iter()
        .find(|e| e.path == "summary_metrics.table.json")
        .expect("root source file joins the aiperf-run bundle");
    assert_ne!(
        bundle_entry.local_path, table_entry.local_path,
        "collected and generated payloads occupy distinct leaves"
    );
    assert_eq!(
        std::fs::read(&bundle_entry.local_path).unwrap(),
        b"{\"custom\":true}\n",
        "the collected copy carries the source bytes"
    );
    let rows = build_metric_rows(&sample_report(), &sample_cfg().console_txt);
    assert_eq!(
        std::fs::read(&table_entry.local_path).unwrap(),
        crate::export::wandb::online::artifact_table_json(&rows).unwrap(),
        "the generated leaf carries the Table.to_json payload"
    );
}

/// A source DIRECTORY layout that mirrors the generated payload's reserved
/// namespace (`run_table/summary_metrics.table.json/plot.html` — a directory
/// named like the generated leaf) must not collide with it: collected copies
/// stage under their own `aiperf-run/` namespace.
#[cfg(unix)]
#[test]
fn offline_staging_separates_collected_and_generated_namespaces() {
    let dir = scratch_dir("staging-namespaces");
    let nested = dir.join("run_table/summary_metrics.table.json");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::write(nested.join("plot.html"), b"<html></html>").unwrap();
    WandbExporter
        .export(&sample_report(), &dir, &sample_cfg())
        .unwrap();
    let run_dir = find_run_dir(&dir);
    let wandb_file = std::fs::read_dir(&run_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|x| x.to_str()) == Some("wandb"))
        .unwrap();
    let records = offline_fixture_records(&wandb_file);
    let run_id = records
        .iter()
        .find_map(|record| record.run.as_ref())
        .unwrap()
        .run_id
        .clone();
    let artifacts: Vec<_> = records
        .iter()
        .filter_map(|record| record.artifact.as_ref())
        .collect();
    assert_eq!(artifacts.len(), 2, "run_table + aiperf-run artifacts");
    let root = dir.canonicalize().unwrap();
    let export_dir = root
        .join("wandb/artifacts/staging")
        .join(format!("export-{run_id}"));
    let table = artifacts
        .iter()
        .find(|a| a.r#type == "run_table")
        .expect("run_table artifact record");
    let bundle = artifacts
        .iter()
        .find(|a| a.r#type == "aiperf-run")
        .expect("aiperf-run artifact record");
    let table_leaf = &table.manifest.as_ref().unwrap().contents[0].local_path;
    assert_eq!(
        PathBuf::from(table_leaf),
        export_dir.join("run_table/summary_metrics.table.json")
    );
    let bundle_entry = bundle
        .manifest
        .as_ref()
        .unwrap()
        .contents
        .iter()
        .find(|e| e.path == "run_table/summary_metrics.table.json/plot.html")
        .expect("nested source file joins the aiperf-run bundle");
    assert_eq!(
        PathBuf::from(&bundle_entry.local_path),
        export_dir.join("aiperf-run/run_table/summary_metrics.table.json/plot.html"),
        "collected copies stage under their own namespace"
    );
}
