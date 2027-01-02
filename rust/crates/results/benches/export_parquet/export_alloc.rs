// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-export allocation receipt for the server-metrics Parquet sink.
//!
//! One measured sample is exactly one complete `ParquetExporter::export`:
//! wire-file read and decode, hierarchy construction, row collection, Arrow
//! columnarization, and the Parquet write. No stage is measured on its own, so
//! a saving that only moves work between stages cannot register here. Fixture
//! staging and the read-back of the produced artifact happen outside the
//! measured interval.
//!
//! The instrument is the allocation count and byte total from a counting global
//! allocator, which are deterministic integers; wall-clock nanoseconds are a
//! secondary signal only. A checksum of the logical table and stable metadata
//! guards against changes to the exported content across iterations.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-results --bench export_parquet_export_alloc
//! ```

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[path = "../support/counting_allocator.rs"]
mod counting_allocator;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;

use std::fs::File;
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport};
use aiperf_core::model::report::export_config::{ExportConfig, ParquetExportConfig};
use aiperf_core::model::report::report_output::{
    ReportServerMetricsMetadata, ReportServerMetricsPhaseRange,
};
use aiperf_results::export::parquet::ParquetExporter;
use aiperf_results::report::model::exporter::Exporter;

/// Wire-file basename written by the runner into the artifact directory.
const WIRE_FILENAME: &str = ".aiperf-server-metrics-parquet-wire.jsonl";
/// Output basename.
const OUTPUT_FILENAME: &str = "server_metrics_export.parquet";

/// Metric families per scrape.
const FAMILIES: usize = 20;
/// Scrapes (wire records) in the fixture.
const SCRAPES: usize = 500;
/// Profiling window covering every scrape.
const START_NS: i64 = 1_000;
const END_NS: i64 = 1_000_000_000;

const DEFAULT_ITERATIONS: u32 = 10;
const WARMUP_PASSES: u32 = 2;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }
    let iterations = std::env::var("AIPERF_BENCH_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(DEFAULT_ITERATIONS);
    assert!(iterations > 0, "iteration count must be positive");

    let directory = tempfile::tempdir().expect("temporary export directory");
    let wire = wire_jsonl();
    let report = report_with_boundary(START_NS, END_NS);
    let config = enabled_config();

    // Warm the allocator, the parquet writer's lazily built tables, and record
    // the table content the measured iterations must reproduce.
    for _ in 0..WARMUP_PASSES {
        stage_wire(directory.path(), &wire);
        run_export(directory.path(), &report, &config);
        EXPECTED_CHECKSUM
            .compare_exchange(
                0,
                artifact_checksum(directory.path()),
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .ok();
    }

    let mut allocation_count = 0u64;
    let mut allocated_bytes = 0u64;
    let mut nanoseconds = 0u128;
    for _ in 0..iterations {
        stage_wire(directory.path(), &wire);
        let probe = AllocationProbe::start();
        let started = Instant::now();
        run_export(directory.path(), &report, &config);
        let elapsed = started.elapsed().as_nanos();
        let sample = probe.finish();
        allocation_count += sample.allocation_count;
        allocated_bytes += sample.allocated_bytes;
        nanoseconds += elapsed;
        assert_eq!(
            artifact_checksum(directory.path()),
            EXPECTED_CHECKSUM.load(Ordering::Relaxed),
            "exported table content changed"
        );
    }
    let iterations = u64::from(iterations);
    println!(
        "{{\"export\":\"server_metrics_parquet\",\"iterations\":{iterations},\
         \"records\":{SCRAPES},\"families\":{FAMILIES},\
         \"allocation_count\":{},\"allocated_bytes\":{},\
         \"allocs_per_record\":{:.3},\"nanoseconds\":{},\
         \"checksum\":{}}}",
        allocation_count / iterations,
        allocated_bytes / iterations,
        allocation_count as f64 / (iterations * SCRAPES as u64) as f64,
        nanoseconds / u128::from(iterations),
        EXPECTED_CHECKSUM.load(Ordering::Relaxed),
    );
}

/// The artifact checksum the first warmup export produced.
static EXPECTED_CHECKSUM: AtomicU64 = AtomicU64::new(0);

fn stage_wire(directory: &Path, wire: &str) {
    let mut file = File::create(directory.join(WIRE_FILENAME)).expect("wire file");
    file.write_all(wire.as_bytes()).expect("wire bytes");
}

fn run_export(directory: &Path, report: &NativeReport, config: &ExportConfig) {
    ParquetExporter
        .export(report, directory, config)
        .expect("parquet export");
}

/// Logical content of the produced artifact: schema field names and types,
/// key-value metadata in sorted order, and every row value.
///
/// The raw file bytes are not usable as the guard: the Parquet footer's
/// key-value metadata is emitted in `HashMap` iteration order, so two
/// byte-identical exports differ in that ordering alone. Folding the sorted
/// metadata and every cell still fails on any change to the exported table. The
/// export timestamp is validated but excluded because it changes on every write.
fn artifact_checksum(directory: &Path) -> u64 {
    use arrow::array::{Array, Float64Array, Int64Array, StringArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let file = File::open(directory.join(OUTPUT_FILENAME)).expect("exported parquet");
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("parquet reader");
    let schema = builder.schema().clone();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for field in schema.fields() {
        fold_text(&mut hash, field.name());
        fold_text(&mut hash, &format!("{:?}", field.data_type()));
    }
    let timestamp = schema
        .metadata()
        .get("aiperf.export_timestamp_utc")
        .expect("export timestamp metadata");
    let timestamp = chrono::DateTime::parse_from_rfc3339(timestamp).expect("RFC3339 timestamp");
    assert_eq!(
        timestamp.offset().local_minus_utc(),
        0,
        "timestamp must be UTC"
    );
    let mut metadata: Vec<(&String, &String)> = schema.metadata().iter().collect();
    metadata.sort();
    for (key, value) in metadata {
        fold_text(&mut hash, key);
        if key != "aiperf.export_timestamp_utc" {
            fold_text(&mut hash, value);
        }
    }
    let mut reader = builder.build().expect("parquet batch reader");
    for batch in &mut reader {
        let batch = batch.expect("parquet batch");
        fold_u64(&mut hash, batch.num_rows() as u64);
        for column in batch.columns() {
            let values = column.as_any();
            if let Some(text) = values.downcast_ref::<StringArray>() {
                for index in 0..text.len() {
                    fold_text(
                        &mut hash,
                        if text.is_null(index) {
                            "\u{0}"
                        } else {
                            text.value(index)
                        },
                    );
                }
            } else if let Some(integers) = values.downcast_ref::<Int64Array>() {
                for index in 0..integers.len() {
                    fold_u64(&mut hash, integers.value(index) as u64);
                }
            } else if let Some(floats) = values.downcast_ref::<Float64Array>() {
                for index in 0..floats.len() {
                    fold_u64(&mut hash, floats.value(index).to_bits());
                }
            } else {
                panic!("unexpected exported column type");
            }
        }
    }
    hash
}

fn fold_text(hash: &mut u64, text: &str) {
    fold_u64(hash, text.len() as u64);
    for byte in text.bytes() {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn fold_u64(hash: &mut u64, value: u64) {
    for byte in value.to_le_bytes() {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn report_with_boundary(start_ns: i64, end_ns: i64) -> NativeReport {
    let summary = AccumulatorSummary::new();
    let mut report = NativeReport::new(&summary, None);
    report.summary.server_metrics = Some(ReportServerMetricsMetadata {
        profiling: Some(ReportServerMetricsPhaseRange { start_ns, end_ns }),
        ..ReportServerMetricsMetadata::default()
    });
    report
}

fn enabled_config() -> ExportConfig {
    ExportConfig {
        parquet: ParquetExportConfig {
            enabled: true,
            preserve_wire: false,
            stem: None,
        },
        ..ExportConfig::default()
    }
}

/// One scrape per line: `FAMILIES` families, half labeled, with the profiling
/// window's worth of cumulative values.
fn wire_jsonl() -> String {
    let mut out = String::new();
    for scrape in 0..SCRAPES {
        let timestamp_ns = START_NS + (scrape as i64) * 1_000_000;
        out.push_str("{\"endpoint_url\":\"http://127.0.0.1:8000/metrics\",");
        out.push_str(&format!("\"timestamp_ns\":{timestamp_ns},\"metrics\":{{"));
        for family in 0..FAMILIES {
            if family > 0 {
                out.push(',');
            }
            let value = (scrape as f64) * 1.5 + family as f64;
            if family % 2 == 0 {
                out.push_str(&format!(
                    "\"counter_{family}_total\":{{\"type\":\"counter\",\
                     \"description\":\"Counter number {family}\",\
                     \"samples\":[{{\"labels\":{{\"method\":\"GET\",\"code\":\"200\"}},\
                     \"value\":{value}}}]}}"
                ));
            } else {
                out.push_str(&format!(
                    "\"gauge_{family}\":{{\"type\":\"gauge\",\
                     \"description\":\"Gauge number {family}\",\
                     \"samples\":[{{\"value\":{value}}}]}}"
                ));
            }
        }
        out.push_str("}}\n");
    }
    out
}
