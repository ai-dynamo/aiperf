// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole record-export pass allocation and wall-clock receipt.
//!
//! Compares the exact-row metric projection against the record-tier
//! reduction inside ONE binary, interleaving the two cases so
//! machine drift affects both equally. Each measurement is a complete JSONL
//! export pass: writer creation, every row, and the flush. The two cases must
//! emit byte-identical files, which the run checks.
//!
//! Run with `cargo bench -p aiperf-results --bench records_records_export_pass`.
//! Timings include allocation-counter overhead.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::{AllocationProbe, AllocationSample};
use aiperf_core::model::metrics::accumulator::RecordMetricValues;
use aiperf_core::model::metrics::captured::{CapturedModelOutput, CapturedRecord};
use aiperf_core::model::metrics::{MetricsConfig, Phase, RecordIngest, TokenCounts};
use aiperf_results::metrics::MetricsAccumulator;
use aiperf_results::records::{
    OutputsWallClock, create_export_writer, write_record_jsonl_row,
    write_record_jsonl_row_with_values,
};
use serde_json::json;
use uuid::Uuid;

#[cfg(not(windows))]
#[path = "../support/counting_allocator.rs"]
mod counting_allocator;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }
    whole_export_pass();
}

/// The deterministic success record `exporter_capture`'s corpus carries: three
/// token arrivals, known token counts, and a fixed response body.
fn corpus_record() -> CapturedRecord {
    let mut ingest = RecordIngest::minimal(1_000_000, 11_000_000, Phase::Profiling);
    ingest.first_token_ns = Some(6_000_000);
    ingest.set_token_arrivals(&[6_000_000, 8_000_000, 11_000_000]);
    ingest.tokens = TokenCounts {
        input: Some(8),
        output: Some(3),
        requested_output: Some(3),
        ..TokenCounts::default()
    };
    CapturedRecord {
        uuid: Uuid::from_u128(0x11),
        x_correlation_id: "allocation-probe".into(),
        output: CapturedModelOutput::from_parts("deterministic output", None),
        raw: None,
        ingest,
    }
}

/// The record-tier reduction projection: a throwaway single-row accumulator,
/// the full record-tier reduction, and each distribution's average. The two measured cases differ
/// only in this projection; both feed the same row builder and serializer.
fn reduction_values(captured: &CapturedRecord, config: &MetricsConfig) -> RecordMetricValues {
    let mut accumulator = MetricsAccumulator::with_config(config.clone());
    let corrected;
    let record = if captured.ingest.context_overflow_skip {
        corrected = {
            let mut copy = captured.ingest.clone();
            copy.context_overflow_skip = false;
            copy
        };
        &corrected
    } else {
        &captured.ingest
    };
    accumulator.process_record_unindexed(record);
    accumulator
        .export_record_results()
        .into_values()
        .filter_map(|result| Some((result.source_tag?, result.representative_value())))
        .collect()
}

#[derive(Clone, Copy)]
enum Case {
    /// Reduction values fed through the shared row builder.
    Reduction,
    /// Exact row: `write_record_jsonl_row` projects the values itself.
    ExactRow,
}

impl Case {
    fn name(self) -> &'static str {
        match self {
            Self::Reduction => "reduction",
            Self::ExactRow => "exact_row",
        }
    }
}

struct Measurement {
    elapsed_ns: u64,
    sample: AllocationSample,
}

fn measure_pass(
    path: &Path,
    captured: &CapturedRecord,
    config: &MetricsConfig,
    case: Case,
    corpus_records: u64,
) -> Measurement {
    let probe = AllocationProbe::start();
    let start = Instant::now();
    let mut writer = create_export_writer(path, "probe directory", "probe output")
        .expect("create exporter sample writer");
    for _ in 0..corpus_records {
        match case {
            Case::Reduction => {
                let values = reduction_values(captured, config);
                write_record_jsonl_row_with_values(
                    &mut writer,
                    captured,
                    config,
                    false,
                    &OutputsWallClock::Virtual,
                    &values,
                )
                .expect("export deterministic record");
            }
            Case::ExactRow => {
                write_record_jsonl_row(
                    &mut writer,
                    captured,
                    config,
                    false,
                    &OutputsWallClock::Virtual,
                )
                .expect("export deterministic record");
            }
        }
    }
    writer.flush().expect("flush exporter sample");
    let elapsed_ns =
        u64::try_from(start.elapsed().as_nanos()).expect("export repetition duration fits u64");
    Measurement {
        elapsed_ns,
        sample: probe.finish(),
    }
}

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn whole_export_pass() {
    const CORPUS_RECORDS: u64 = 50_000;
    const ITERATIONS: usize = 5;

    let captured = corpus_record();
    let config = MetricsConfig::default();
    let directory = tempfile::tempdir().expect("temporary export directory");
    let reduction_path = directory.path().join("reduction.jsonl");
    let exact_row_path = directory.path().join("exact-row.jsonl");

    // Warm each projection's one-time initialization outside the measured
    // intervals: the serializer, the catalog, and the reduction's result map.
    write_record_jsonl_row(
        &mut std::io::sink(),
        &captured,
        &config,
        false,
        &OutputsWallClock::Virtual,
    )
    .expect("warm exporter serializer");
    let _ = reduction_values(&captured, &config);

    let mut reduction = Vec::with_capacity(ITERATIONS);
    let mut exact_row = Vec::with_capacity(ITERATIONS);
    for iteration in 0..ITERATIONS {
        // Alternate the order so a systematic ordering effect cancels out.
        let order = if iteration % 2 == 0 {
            [Case::Reduction, Case::ExactRow]
        } else {
            [Case::ExactRow, Case::Reduction]
        };
        for case in order {
            let path = match case {
                Case::Reduction => &reduction_path,
                Case::ExactRow => &exact_row_path,
            };
            let measurement = measure_pass(path, &captured, &config, case, CORPUS_RECORDS);
            println!(
                "AIPERF_ALLOCATION_SAMPLE {}",
                json!({
                    "path": "records_export_pass",
                    "case": case.name(),
                    "iteration": iteration,
                    "corpus_records": CORPUS_RECORDS,
                    "allocation_count": measurement.sample.allocation_count,
                    "allocated_bytes": measurement.sample.allocated_bytes,
                    "allocation_count_per_record":
                        measurement.sample.allocation_count as f64 / CORPUS_RECORDS as f64,
                    "allocated_bytes_per_record":
                        measurement.sample.allocated_bytes as f64 / CORPUS_RECORDS as f64,
                    "export_nanoseconds": measurement.elapsed_ns,
                    "export_nanoseconds_per_record":
                        measurement.elapsed_ns as f64 / CORPUS_RECORDS as f64,
                })
            );
            match case {
                Case::Reduction => reduction.push(measurement),
                Case::ExactRow => exact_row.push(measurement),
            }
        }
    }

    let reduction_bytes = std::fs::read(&reduction_path).expect("read reduction export");
    let exact_row_bytes = std::fs::read(&exact_row_path).expect("read exact-row export");
    let content_blake3 = format!("blake3:{}", blake3::hash(&exact_row_bytes));
    assert_eq!(
        reduction_bytes, exact_row_bytes,
        "the two projections must emit identical bytes"
    );

    let mut reduction_times: Vec<u64> = reduction.iter().map(|m| m.elapsed_ns).collect();
    let mut exact_row_times: Vec<u64> = exact_row.iter().map(|m| m.elapsed_ns).collect();
    let reduction_median = median(&mut reduction_times);
    let exact_row_median = median(&mut exact_row_times);
    let reduction_allocations: Vec<u64> = reduction
        .iter()
        .map(|m| m.sample.allocation_count)
        .collect();
    let exact_row_allocations: Vec<u64> = exact_row
        .iter()
        .map(|m| m.sample.allocation_count)
        .collect();
    let reduction_bytes_total: Vec<u64> =
        reduction.iter().map(|m| m.sample.allocated_bytes).collect();
    let exact_row_bytes_total: Vec<u64> =
        exact_row.iter().map(|m| m.sample.allocated_bytes).collect();

    println!(
        "AIPERF_EXPORT_PASS_SUMMARY {}",
        json!({
            "path": "records_export_pass",
            "iterations": ITERATIONS,
            "corpus_records": CORPUS_RECORDS,
            "reduction_median_nanoseconds": reduction_median,
            "exact_row_median_nanoseconds": exact_row_median,
            "reduction_median_nanoseconds_per_record":
                reduction_median as f64 / CORPUS_RECORDS as f64,
            "exact_row_median_nanoseconds_per_record":
                exact_row_median as f64 / CORPUS_RECORDS as f64,
            "median_time_ratio": exact_row_median as f64 / reduction_median as f64,
            "reduction_allocation_count": reduction_allocations,
            "exact_row_allocation_count": exact_row_allocations,
            "reduction_allocated_bytes": reduction_bytes_total,
            "exact_row_allocated_bytes": exact_row_bytes_total,
            "content_blake3": content_blake3,
            "content_identical": true,
        })
    );
}
