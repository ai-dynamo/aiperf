// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Round-trip tests for the native server-metrics Parquet sink.
//!
//! The primary test writes a synthetic wire JSONL, runs the sink, reads the
//! Parquet back with the `parquet`/`arrow` reader, and asserts the column schema,
//! the row values (including gauge/counter deltas and histogram normalization),
//! and the `aiperf.schema_version` metadata. An availability-gated integration
//! test independently reconstructs the expected table when its dependencies exist.

use std::fs::File;
use std::io::Write as _;
use std::path::Path;

use arrow::array::{Array, Float64Array, Int64Array, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use super::*;
use crate::export::parquet::{ExportConfig, Exporter};
use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport};
use aiperf_core::model::report::export_config::ParquetExportConfig;
use aiperf_core::model::report::report_output::ReportServerMetricsMetadata;
use aiperf_core::model::report::report_output::ReportServerMetricsPhaseRange;

/// Synthetic wire JSONL exercising a labeled counter, an unlabeled gauge, and an
/// unlabeled histogram, each with a warmup reference sample before the profiling
/// boundary `[100, 300]`.
const WIRE_JSONL: &str = r#"
{"endpoint_url":"http://s1/metrics","timestamp_ns":50,"metrics":{"http_requests_total":{"type":"counter","description":"Total requests","samples":[{"labels":{"method":"GET"},"value":10.0}]},"latency_seconds":{"type":"histogram","description":"Request latency","samples":[{"buckets":{"0.5":1.0,"1.0":2.0,"+Inf":2.0},"sum":1.0,"count":2.0}]},"queue_size":{"type":"gauge","description":"Queue depth","samples":[{"value":1.0}]}}}
{"endpoint_url":"http://s1/metrics","timestamp_ns":150,"metrics":{"http_requests_total":{"type":"counter","description":"Total requests","samples":[{"labels":{"method":"GET"},"value":30.0}]},"queue_size":{"type":"gauge","description":"Queue depth","samples":[{"value":5.0}]}}}
{"endpoint_url":"http://s1/metrics","timestamp_ns":200,"metrics":{"latency_seconds":{"type":"histogram","description":"Request latency","samples":[{"buckets":{"0.5":3.0,"1.0":5.0,"+Inf":6.0},"sum":5.0,"count":6.0}]}}}
{"endpoint_url":"http://s1/metrics","timestamp_ns":250,"metrics":{"http_requests_total":{"type":"counter","description":"Total requests","samples":[{"labels":{"method":"GET"},"value":50.0}]},"queue_size":{"type":"gauge","description":"Queue depth","samples":[{"value":7.0}]}}}
"#;

/// Histogram buckets evolve across the warmup reference and profiling samples.
const EVOLVING_HISTOGRAM_WIRE_JSONL: &str = r#"
{"endpoint_url":"http://s1/metrics","timestamp_ns":50,"metrics":{"latency_seconds":{"type":"histogram","description":"Request latency","samples":[{"buckets":{"1.0":2.0,"+Inf":2.0},"sum":2.0,"count":2.0}]}}}
{"endpoint_url":"http://s1/metrics","timestamp_ns":150,"metrics":{"latency_seconds":{"type":"histogram","description":"Request latency","samples":[{"buckets":{"0.5":2.0,"1.0":3.0,"+Inf":3.0},"sum":3.0,"count":3.0}]}}}
{"endpoint_url":"http://s1/metrics","timestamp_ns":200,"metrics":{"latency_seconds":{"type":"histogram","description":"Request latency","samples":[{"buckets":{"0.5":4.0,"2.0":6.0,"+Inf":6.0},"sum":6.0,"count":6.0}]}}}
"#;

fn report_with_boundary(start_ns: i64, end_ns: i64) -> NativeReport {
    let summary = AccumulatorSummary::new();
    let mut report = NativeReport::new(&summary, None);
    report.summary.server_metrics = Some(ReportServerMetricsMetadata {
        profiling: Some(ReportServerMetricsPhaseRange { start_ns, end_ns }),
        ..ReportServerMetricsMetadata::default()
    });
    report
}

fn enabled_cfg() -> ExportConfig {
    ExportConfig {
        parquet: ParquetExportConfig {
            enabled: true,
            preserve_wire: false,
            stem: None,
        },
        ..ExportConfig::default()
    }
}

fn write_wire(dir: &Path, jsonl: &str) {
    let mut file = File::create(dir.join(WIRE_FILENAME)).unwrap();
    file.write_all(jsonl.as_bytes()).unwrap();
}

fn read_back(
    path: &Path,
) -> (
    arrow::datatypes::SchemaRef,
    arrow::record_batch::RecordBatch,
) {
    let file = File::open(path).unwrap();
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
    let schema = builder.schema().clone();
    let mut reader = builder.build().unwrap();
    let batch = reader.next().expect("one batch").unwrap();
    (schema, batch)
}

fn strings(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<Option<String>> {
    let col = batch.column_by_name(name).unwrap();
    let arr = col.as_any().downcast_ref::<StringArray>().unwrap();
    (0..arr.len())
        .map(|i| {
            if arr.is_null(i) {
                None
            } else {
                Some(arr.value(i).to_string())
            }
        })
        .collect()
}

fn floats(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<Option<f64>> {
    let col = batch.column_by_name(name).unwrap();
    let arr = col.as_any().downcast_ref::<Float64Array>().unwrap();
    (0..arr.len())
        .map(|i| {
            if arr.is_null(i) {
                None
            } else {
                Some(arr.value(i))
            }
        })
        .collect()
}

fn ints(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<i64> {
    let col = batch.column_by_name(name).unwrap();
    let arr = col.as_any().downcast_ref::<Int64Array>().unwrap();
    (0..arr.len()).map(|i| arr.value(i)).collect()
}

#[test]
fn writes_schema_rows_and_metadata() {
    let dir = tempfile::tempdir().unwrap();
    write_wire(dir.path(), WIRE_JSONL);

    let report = report_with_boundary(100, 300);
    ParquetExporter
        .export(&report, dir.path(), &enabled_cfg())
        .unwrap();

    let output = dir.path().join(OUTPUT_FILENAME);
    assert!(output.exists(), "parquet file should be created");
    let (schema, batch) = read_back(&output);

    // Column schema: fixed head, one discovered label column ("method"), fixed tail.
    let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(
        names,
        vec![
            "endpoint_url",
            "metric_name",
            "metric_type",
            "unit",
            "description",
            "timestamp_ns",
            "method",
            "value",
            "sum",
            "count",
            "bucket_le",
            "bucket_count",
        ]
    );

    // 2 counter rows + 3 histogram-bucket rows + 2 gauge rows = 7. Row order is
    // first-seen metric key order (alphabetical within the first record).
    assert_eq!(batch.num_rows(), 7);

    assert_eq!(
        strings(&batch, "metric_name"),
        vec![
            Some("http_requests_total".to_string()),
            Some("http_requests_total".to_string()),
            Some("latency_seconds".to_string()),
            Some("latency_seconds".to_string()),
            Some("latency_seconds".to_string()),
            Some("queue_size".to_string()),
            Some("queue_size".to_string()),
        ]
    );
    assert_eq!(
        strings(&batch, "metric_type"),
        vec![
            Some("counter".to_string()),
            Some("counter".to_string()),
            Some("histogram".to_string()),
            Some("histogram".to_string()),
            Some("histogram".to_string()),
            Some("gauge".to_string()),
            Some("gauge".to_string()),
        ]
    );
    assert_eq!(
        strings(&batch, "unit"),
        vec![
            Some("requests".to_string()),
            Some("requests".to_string()),
            Some("seconds".to_string()),
            Some("seconds".to_string()),
            Some("seconds".to_string()),
            None,
            None,
        ]
    );
    assert_eq!(
        ints(&batch, "timestamp_ns"),
        vec![150, 250, 200, 200, 200, 150, 250]
    );
    assert_eq!(
        strings(&batch, "method"),
        vec![
            Some("GET".to_string()),
            Some("GET".to_string()),
            None,
            None,
            None,
            None,
            None,
        ]
    );

    // Counter cumulative deltas from the ts=50 reference (10): 20, 40. Gauges raw: 5, 7.
    assert_eq!(
        floats(&batch, "value"),
        vec![
            Some(20.0),
            Some(40.0),
            None,
            None,
            None,
            Some(5.0),
            Some(7.0),
        ]
    );
    // Histogram deltas from the ts=50 reference: sum 4, count 4, buckets 2/3/4.
    assert_eq!(
        floats(&batch, "sum"),
        vec![None, None, Some(4.0), Some(4.0), Some(4.0), None, None]
    );
    assert_eq!(
        floats(&batch, "count"),
        vec![None, None, Some(4.0), Some(4.0), Some(4.0), None, None]
    );
    assert_eq!(
        strings(&batch, "bucket_le"),
        vec![
            None,
            None,
            Some("0.5".to_string()),
            Some("1.0".to_string()),
            Some("+Inf".to_string()),
            None,
            None,
        ]
    );
    assert_eq!(
        floats(&batch, "bucket_count"),
        vec![None, None, Some(2.0), Some(3.0), Some(4.0), None, None]
    );

    // Schema-level key-value metadata carries schema_version 1.0.
    let schema_version = schema
        .metadata()
        .get("aiperf.schema_version")
        .map(String::as_str);
    assert_eq!(schema_version, Some("1.0"));
    assert_eq!(
        schema
            .metadata()
            .get("aiperf.label_columns")
            .map(String::as_str),
        Some(r#"["method"]"#)
    );
}

/// Every `aiperf.*` file-metadata key the documented schema promises and the
/// reference exporter emits, minus the two that describe a Python runtime this
/// writer does not have.
///
/// The reference's `_build_parquet_metadata`
/// (`a56e9873:src/aiperf/server_metrics/parquet_exporter.py:290-380`) writes
/// all of these; `docs/server-metrics/server-metrics-parquet-schema.md`
/// ("File Metadata") documents all of them. A reader following the documented
/// contract looks up `aiperf.benchmark_id`, so the writer must emit all seven.
#[test]
fn writes_the_documented_run_provenance_metadata() {
    let dir = tempfile::tempdir().unwrap();
    write_wire(dir.path(), WIRE_JSONL);

    let mut cfg = enabled_cfg();
    cfg.server_metrics.benchmark_id = Some("0123456789ab".to_string());
    cfg.server_metrics.concurrency = Some("None".to_string());
    cfg.server_metrics.request_rate = Some("10.0".to_string());
    cfg.server_metrics.input_config =
        aiperf_core::model::report::export_config::ProjectedConfigView::new(
            serde_json::json!({"phases": [{"type": "poisson", "rate": 10.0}]}),
            Vec::new(),
            aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS,
        )
        .unwrap();
    // Provenance comes from the run's models, which the producer injects here.
    // The console filter is set to a DIFFERENT model on purpose: it is a display
    // preference and may name a model the run never measured, so it must not
    // leak into provenance.
    cfg.server_metrics.model_names = vec!["Qwen/Qwen3-0.6B".to_string()];
    cfg.console_txt.model_names = vec!["some-other-model".to_string()];

    ParquetExporter
        .export(&report_with_boundary(100, 300), dir.path(), &cfg)
        .unwrap();

    let (schema, _) = read_back(&dir.path().join(OUTPUT_FILENAME));
    let metadata = schema.metadata();
    let get = |key: &str| metadata.get(key).map(String::as_str);

    assert_eq!(get("aiperf.benchmark_id"), Some("0123456789ab"));
    assert_eq!(get("aiperf.concurrency"), Some("None"));
    assert_eq!(get("aiperf.request_rate"), Some("10.0"));
    assert_eq!(
        get("aiperf.model_names"),
        Some(r#"["Qwen/Qwen3-0.6B"]"#),
        "model_names is the run's measured models, not the console display filter"
    );
    let input_config = get("aiperf.input_config").expect("input_config is present");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(input_config).unwrap(),
        serde_json::json!({"phases": [{"type": "poisson", "rate": 10.0}]}),
        "input_config is the producer's config object, not a re-rendered copy"
    );

    // The export timestamp is the write instant: parseable, UTC, and not a
    // run-timeline value.
    let stamp = get("aiperf.export_timestamp_utc").expect("export timestamp is present");
    let parsed = chrono::DateTime::parse_from_rfc3339(stamp)
        .unwrap_or_else(|error| panic!("{stamp:?} is not RFC 3339: {error}"));
    assert_eq!(
        parsed.offset().local_minus_utc(),
        0,
        "the reference stamps UTC"
    );

    // `hostname` is an OS fact this writer can read on unix; where the platform
    // exposes none the key is honestly absent.
    #[cfg(unix)]
    assert!(
        get("aiperf.hostname").is_some_and(|name| !name.is_empty()),
        "unix exposes a host name"
    );

    // The two Python-runtime facts are never fabricated by the native writer.
    assert_eq!(
        get("aiperf.python_version"),
        None,
        "the native binary has no Python runtime to report"
    );
    assert_eq!(
        get("aiperf.pyarrow_version"),
        None,
        "the native writer is not PyArrow"
    );
}

/// `aiperf.profiling_duration_seconds` must carry Python's `str(float)`
/// spelling, not Rust's `Display`.
///
/// The reference writes `str(duration_ns / 1_000_000_000)`
/// (`a56e9873:src/aiperf/server_metrics/parquet_exporter.py:330-332`). Python's
/// true division yields a float, and `str(float)` keeps the `.0` on an integral
/// value (`5.0`) and uses a signed, two-digit-exponent scientific form below
/// 1e-4 (`2e-07`). Rust's `Display` would emit `5` and `0.0000002`. Probed
/// against CPython 3.12:
///   str(5_000_000_000 / 1_000_000_000) -> "5.0"
///   str(200 / 1_000_000_000)           -> "2e-07"
///   str(1_000 / 1_000_000_000)         -> "1e-06"
///   str(1_000_000 / 1_000_000_000)     -> "0.001"
#[test]
fn profiling_duration_seconds_uses_python_float_spelling() {
    // (start_ns, end_ns, expected Python `str(float)` of the duration)
    let cases = [
        (0, 5_000_000_000, "5.0"),
        (0, 1_500_000_000, "1.5"),
        (0, 1_000_000_000, "1.0"),
        (0, 1_000_000, "0.001"),
        (0, 1_000, "1e-06"),
        (100, 300, "2e-07"),
    ];
    for (start_ns, end_ns, expected) in cases {
        let dir = tempfile::tempdir().unwrap();
        write_wire(dir.path(), WIRE_JSONL);
        ParquetExporter
            .export(
                &report_with_boundary(start_ns, end_ns),
                dir.path(),
                &enabled_cfg(),
            )
            .unwrap();

        let (schema, _) = read_back(&dir.path().join(OUTPUT_FILENAME));
        let metadata = schema.metadata();
        assert_eq!(
            metadata
                .get("aiperf.profiling_duration_seconds")
                .map(String::as_str),
            Some(expected),
            "duration {end_ns}-{start_ns} ns must render Python's str(float) spelling"
        );
        // The nanosecond cell is an integer and must stay one.
        let expected_ns = (end_ns - start_ns).to_string();
        assert_eq!(
            metadata
                .get("aiperf.profiling_duration_ns")
                .map(String::as_str),
            Some(expected_ns.as_str()),
        );
    }
}

#[test]
fn histogram_bucket_schema_expands() {
    let dir = tempfile::tempdir().unwrap();
    write_wire(dir.path(), EVOLVING_HISTOGRAM_WIRE_JSONL);

    ParquetExporter
        .export(&report_with_boundary(100, 300), dir.path(), &enabled_cfg())
        .unwrap();

    let (_, batch) = read_back(&dir.path().join(OUTPUT_FILENAME));
    assert_eq!(
        ints(&batch, "timestamp_ns"),
        vec![150, 150, 150, 150, 200, 200, 200, 200]
    );
    assert_eq!(
        strings(&batch, "bucket_le"),
        vec![
            Some("0.5".to_string()),
            Some("1.0".to_string()),
            Some("2.0".to_string()),
            Some("+Inf".to_string()),
            Some("0.5".to_string()),
            Some("1.0".to_string()),
            Some("2.0".to_string()),
            Some("+Inf".to_string()),
        ]
    );
    assert_eq!(
        floats(&batch, "bucket_count"),
        vec![
            Some(2.0),
            Some(1.0),
            Some(0.0),
            Some(1.0),
            Some(4.0),
            Some(0.0),
            Some(6.0),
            Some(4.0),
        ]
    );
}

#[test]
fn missing_profiling_boundary_skips_without_error() {
    let dir = tempfile::tempdir().unwrap();
    write_wire(dir.path(), WIRE_JSONL);

    let summary = AccumulatorSummary::new();
    let report = NativeReport::new(&summary, None); // no server_metrics metadata
    ParquetExporter
        .export(&report, dir.path(), &enabled_cfg())
        .unwrap();
    assert!(
        !dir.path().join(OUTPUT_FILENAME).exists(),
        "no server-metrics data must not create a parquet file"
    );
    assert!(
        !dir.path().join(WIRE_FILENAME).exists(),
        "the private wire input must be consumed on the no-boundary skip"
    );
}

#[test]
fn missing_profiling_boundary_removes_parent_resolved_wire_input() {
    let dir = tempfile::tempdir().unwrap();
    write_wire(dir.path(), WIRE_JSONL);
    let sink_dir = dir.path().join("sink");
    std::fs::create_dir(&sink_dir).unwrap();

    let summary = AccumulatorSummary::new();
    let report = NativeReport::new(&summary, None);
    ParquetExporter
        .export(&report, &sink_dir, &enabled_cfg())
        .unwrap();
    assert!(!dir.path().join(WIRE_FILENAME).exists());
}

#[test]
fn preserve_wire_retains_worker_input_for_controller() {
    let dir = tempfile::tempdir().unwrap();
    write_wire(dir.path(), WIRE_JSONL);
    let summary = AccumulatorSummary::new();
    let report = NativeReport::new(&summary, None);
    let mut cfg = enabled_cfg();
    cfg.parquet.preserve_wire = true;
    ParquetExporter.export(&report, dir.path(), &cfg).unwrap();
    assert!(
        dir.path().join(WIRE_FILENAME).exists(),
        "distributed worker input must survive for controller concatenation"
    );
}

#[test]
fn non_positive_profiling_boundary_is_still_an_error() {
    let dir = tempfile::tempdir().unwrap();
    write_wire(dir.path(), WIRE_JSONL);

    let report = report_with_boundary(300, 300);
    let err = ParquetExporter
        .export(&report, dir.path(), &enabled_cfg())
        .unwrap_err();
    assert!(
        err.to_string().contains("positive profiling boundary"),
        "unexpected error: {err}"
    );
}

#[test]
fn empty_in_range_data_skips_file_creation() {
    let dir = tempfile::tempdir().unwrap();
    write_wire(dir.path(), WIRE_JSONL);

    // A boundary that excludes every sample (all timestamps are < 10_000).
    let report = report_with_boundary(10_000, 20_000);
    ParquetExporter
        .export(&report, dir.path(), &enabled_cfg())
        .unwrap();
    assert!(
        !dir.path().join(OUTPUT_FILENAME).exists(),
        "no rows should mean no file"
    );
}

#[test]
fn empty_server_parquet_results_remove_stale_generation() {
    let mut observed = Vec::new();
    for name in ["missing-boundary", "no-in-range-rows"] {
        let dir = tempfile::tempdir().unwrap();
        write_wire(dir.path(), WIRE_JSONL);
        let output = dir.path().join(OUTPUT_FILENAME);
        std::fs::write(&output, b"stale prior generation").unwrap();
        let report = if name == "missing-boundary" {
            NativeReport::new(&AccumulatorSummary::new(), None)
        } else {
            report_with_boundary(10_000, 20_000)
        };

        ParquetExporter
            .export(&report, dir.path(), &enabled_cfg())
            .unwrap();
        observed.push((name, std::fs::read(&output).ok()));
    }
    assert_eq!(
        observed,
        vec![("missing-boundary", None), ("no-in-range-rows", None)]
    );
}

#[test]
fn custom_stem_renames_the_output_file() {
    let dir = tempfile::tempdir().unwrap();
    write_wire(dir.path(), WIRE_JSONL);

    let report = report_with_boundary(100, 300);
    let cfg = ExportConfig {
        parquet: ParquetExportConfig {
            enabled: true,
            preserve_wire: false,
            stem: Some("bench".to_string()),
        },
        ..ExportConfig::default()
    };
    ParquetExporter.export(&report, dir.path(), &cfg).unwrap();

    assert!(dir.path().join("bench_server_metrics.parquet").exists());
    assert!(!dir.path().join(OUTPUT_FILENAME).exists());
}

#[test]
fn path_traversal_stem_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    write_wire(dir.path(), WIRE_JSONL);

    let report = report_with_boundary(100, 300);
    let cfg = ExportConfig {
        parquet: ParquetExportConfig {
            enabled: true,
            preserve_wire: false,
            stem: Some("../evil".to_string()),
        },
        ..ExportConfig::default()
    };
    assert!(ParquetExporter.export(&report, dir.path(), &cfg).is_err());
}

/// An explicitly empty label map names the same series as an absent one, and a
/// non-empty label map names a different series.
///
/// Series identity is the sorted label pairs, so `"labels":{}` and no `labels`
/// field must fold into one series. The wire-shaped lookup index that avoids
/// rebuilding an owned key per sample is keyed by the decoded label map, so it
/// depends on this normalization to keep agreeing with the series identity.
#[test]
fn empty_and_absent_labels_name_the_same_series() {
    const WIRE: &str = concat!(
        r#"{"endpoint_url":"http://s1/metrics","timestamp_ns":150,"metrics":{"queue_size":{"type":"gauge","description":"Queue depth","samples":[{"labels":{},"value":1.0}]}}}"#,
        "\n",
        r#"{"endpoint_url":"http://s1/metrics","timestamp_ns":250,"metrics":{"queue_size":{"type":"gauge","description":"Queue depth","samples":[{"value":2.0}]}}}"#,
        "\n",
        r#"{"endpoint_url":"http://s1/metrics","timestamp_ns":350,"metrics":{"queue_size":{"type":"gauge","description":"Queue depth","samples":[{"labels":{"host":"a"},"value":3.0}]}}}"#,
        "\n",
        r#"{"endpoint_url":"http://s1/metrics","timestamp_ns":450,"metrics":{"queue_size":{"type":"gauge","description":"Queue depth","samples":[{"labels":{"host":"b"},"value":4.0}]}}}"#,
        "\n",
    );
    let dir = tempfile::tempdir().unwrap();
    write_wire(dir.path(), WIRE);
    let report = report_with_boundary(100, 500);
    ParquetExporter
        .export(&report, dir.path(), &enabled_cfg())
        .unwrap();

    let (schema, batch) = read_back(&dir.path().join(OUTPUT_FILENAME));
    // The unlabeled series contributes no label column value; `host` is the only
    // discovered label column.
    assert_eq!(
        strings(&batch, "host"),
        vec![None, None, Some("a".to_string()), Some("b".to_string())]
    );
    assert_eq!(
        ints(&batch, "timestamp_ns"),
        vec![150, 250, 350, 450],
        "the empty-label and absent-label samples must share one series"
    );
    assert_eq!(
        floats(&batch, "value"),
        vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0)]
    );
    assert_eq!(schema.fields().len(), 12);
}

/// A wire record without a trailing newline still decodes, and blank physical
/// lines are skipped.
///
/// The reader reuses one line buffer instead of allocating a `String` per
/// record, so the last record arrives without the newline `BufRead::lines`
/// would have stripped.
#[test]
fn final_record_without_trailing_newline_and_blank_lines_still_decode() {
    const WIRE: &str = concat!(
        "\n",
        r#"{"endpoint_url":"http://s1/metrics","timestamp_ns":150,"metrics":{"queue_size":{"type":"gauge","description":"Queue depth","samples":[{"value":1.0}]}}}"#,
        "\n\n   \n",
        r#"{"endpoint_url":"http://s1/metrics","timestamp_ns":250,"metrics":{"queue_size":{"type":"gauge","description":"Queue depth","samples":[{"value":2.0}]}}}"#,
    );
    let dir = tempfile::tempdir().unwrap();
    write_wire(dir.path(), WIRE);
    let report = report_with_boundary(100, 300);
    ParquetExporter
        .export(&report, dir.path(), &enabled_cfg())
        .unwrap();

    let (_, batch) = read_back(&dir.path().join(OUTPUT_FILENAME));
    assert_eq!(ints(&batch, "timestamp_ns"), vec![150, 250]);
}

/// Cross-check the produced Parquet against an independent table reconstruction.
///
/// The test is skipped unless `pyarrow` and the AIPerf package are importable.
#[test]
fn cross_check_against_python_exporter() {
    let Some(python) = locate_python() else {
        eprintln!("SKIP cross_check_against_python_exporter: no pyarrow+aiperf python found");
        return;
    };

    let dir = tempfile::tempdir().unwrap();
    write_wire(dir.path(), WIRE_JSONL);
    let report = report_with_boundary(100, 300);
    ParquetExporter
        .export(&report, dir.path(), &enabled_cfg())
        .unwrap();
    // The sink consumes the wire file, so restore it for the independent check.
    write_wire(dir.path(), WIRE_JSONL);

    let script = dir.path().join("cross_check.py");
    std::fs::write(&script, PYTHON_CROSS_CHECK).unwrap();

    let output = std::process::Command::new(&python)
        .arg(&script)
        .arg(dir.path().join(WIRE_FILENAME))
        .arg(dir.path().join(OUTPUT_FILENAME))
        .arg("100")
        .arg("300")
        .output()
        .expect("spawn python cross-check");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if stdout.contains("SKIP") {
        eprintln!(
            "SKIP cross_check_against_python_exporter: {}",
            stdout.trim()
        );
        return;
    }
    assert!(
        output.status.success() && stdout.contains("OK"),
        "python cross-check failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
}

fn locate_python() -> Option<std::path::PathBuf> {
    if let Ok(path) = std::env::var("AIPERF_VENV_PYTHON") {
        let path = std::path::PathBuf::from(path);
        if path.exists() {
            return Some(path);
        }
    }
    let candidate = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.venv/bin/python");
    candidate.exists().then_some(candidate)
}

const PYTHON_CROSS_CHECK: &str = r#"
import json
import math
import sys

try:
    import pyarrow.parquet as pq
    from aiperf.common.models.server_metrics_models import (
        ServerMetricsRecord,
        TimeRangeFilter,
    )
    from aiperf.server_metrics.parquet_exporter import ServerMetricsParquetExporter
    from aiperf.server_metrics.storage import ServerMetricsHierarchy
except Exception as exc:  # noqa: BLE001
    print(f"SKIP import: {exc!r}")
    sys.exit(0)

wire_path, parquet_path, start_ns, end_ns = sys.argv[1:5]
start_ns, end_ns = int(start_ns), int(end_ns)

hierarchy = ServerMetricsHierarchy()
with open(wire_path, "rb") as source:
    for line in source:
        if not line.strip():
            continue
        hierarchy.add_record(ServerMetricsRecord.model_validate(json.loads(line)))


class Adapter:
    def get_hierarchy_for_export(self):
        return hierarchy


# Build the oracle exporter without running __init__ (which needs a full run cfg).
exporter = object.__new__(ServerMetricsParquetExporter)
exporter._accumulator = Adapter()
exporter._time_filter = TimeRangeFilter(start_ns=start_ns, end_ns=end_ns)

reserved = exporter._get_reserved_names()
label_keys = {k for k in exporter._discover_all_label_keys() if k not in reserved}
schema = exporter._build_pyarrow_schema(label_keys)
rows = exporter._collect_all_rows(label_keys)

expected = {col: [] for col in schema.names}
for row in rows:
    for col in schema.names:
        value = row.get(col)
        if col == "metric_type" and value is not None:
            value = value.value if hasattr(value, "value") else str(value)
        expected[col].append(value)

table = pq.read_table(parquet_path)

if list(table.column_names) != list(schema.names):
    print(f"FAIL columns: {table.column_names} != {schema.names}")
    sys.exit(1)


def eq(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)
    return a == b


for col in schema.names:
    got = table.column(col).to_pylist()
    want = expected[col]
    if len(got) != len(want) or not all(eq(x, y) for x, y in zip(got, want)):
        print(f"FAIL column {col}: rust={got} python={want}")
        sys.exit(1)

meta = table.schema.metadata or {}
if meta.get(b"aiperf.schema_version") != b"1.0":
    print(f"FAIL schema_version metadata: {meta.get(b'aiperf.schema_version')!r}")
    sys.exit(1)

want_duration = str((end_ns - start_ns) / 1_000_000_000).encode("utf-8")
got_duration = meta.get(b"aiperf.profiling_duration_seconds")
if got_duration != want_duration:
    print(f"FAIL profiling_duration_seconds metadata: rust={got_duration!r} python={want_duration!r}")
    sys.exit(1)

print("OK")
"#;
