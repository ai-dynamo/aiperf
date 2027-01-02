// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole per-record artifact pass: fallback re-projection vs fold-value reuse.
//!
//! The fallback path folds each record with `process_record` (discarding the
//! projection) and then hands the record to the streaming lane with
//! `values = None`, so every artifact lowering rebuilds a throwaway single-row
//! accumulator to re-derive the same per-record values. This bench
//! drives both shapes end to end through the real lane (records JSONL, CSV,
//! Parquet when built, and outputs.json) and checks that the two write
//! byte-identical files.
//!
//! Elapsed time and allocations are taken in separate passes: an active
//! allocation interval updates shared counters per allocation and would distort
//! wall-clock.
//!
//! Run with `cargo bench -p aiperf-results --bench records_fold_reuse_pass`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::{AllocationProbe, AllocationSample};
use aiperf_core::model::metrics::accumulator::MetricsConfig;
use aiperf_core::model::metrics::captured::{CapturedModelOutput, CapturedRecord};
use aiperf_core::model::metrics::{Phase, RecordIngest, TokenCounts};
use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
use aiperf_results::metrics::MetricsAccumulator;
use aiperf_results::records::{
    OutputsArtifact, OutputsWallClock, RecordArtifact, RecordArtifactLane,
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
    whole_pass();
}

/// One deterministic success record with a distinct absolute request slot.
fn corpus_record(index: usize) -> CapturedRecord {
    let start = 1_000_000 + index as i64 * 1_000_000;
    let mut ingest = RecordIngest::minimal(start, start + 10_000_000, Phase::Profiling);
    ingest.request_index = Some(index);
    ingest.first_token_ns = Some(start + 5_000_000);
    ingest.set_token_arrivals(&[start + 5_000_000, start + 7_000_000, start + 10_000_000]);
    ingest.tokens = TokenCounts {
        input: Some(8),
        output: Some(3),
        requested_output: Some(3),
        ..TokenCounts::default()
    };
    CapturedRecord {
        uuid: Uuid::from_u128(index as u128 + 1),
        x_correlation_id: format!("fold-reuse-{index}"),
        output: CapturedModelOutput::from_parts("deterministic output", None),
        raw: None,
        ingest,
    }
}

#[derive(Clone, Copy)]
enum Case {
    /// Fallback: fold with `process_record`, then let every lowering
    /// re-project through a throwaway accumulator.
    Fallback,
    /// Fold values: fold with `process_record_and_project_values` and thread the
    /// projection through the lane.
    FoldValues,
    /// Null control: the same fallback projection, but entered through
    /// `write_with_record_values(..., None)`. Identical to `Fallback` by
    /// construction, so its delta is the measurement floor.
    Null,
}

impl Case {
    fn name(self) -> &'static str {
        match self {
            Self::Fallback => "fallback",
            Self::FoldValues => "fold_values",
            Self::Null => "null",
        }
    }
}

fn build_lane(directory: &Path, config: &MetricsConfig) -> RecordArtifactLane {
    RecordArtifactLane::new(
        Some(RecordArtifact {
            path: directory.join("records.jsonl"),
            wall_clock: OutputsWallClock::Virtual,
        }),
        None,
        Some(directory.join("records.csv")),
        Some(RecordArtifact {
            path: directory.join("records.parquet"),
            wall_clock: OutputsWallClock::Virtual,
        }),
        Some(OutputsArtifact {
            path: directory.join("outputs.json"),
            wall_clock: OutputsWallClock::Virtual,
        }),
        false,
        aiperf_core::model::metrics::RecordMetricPolicy::of(config),
        ProfileArtifactContract::Native,
    )
    .expect("build streaming lane")
    .expect("lane requested")
}

fn drive(directory: &Path, records: &[CapturedRecord], config: &MetricsConfig, case: Case) {
    let lane = build_lane(directory, config);
    let mut accumulator = MetricsAccumulator::with_config(config.clone());
    for record in records {
        match case {
            Case::Fallback => {
                accumulator.process_record(&record.ingest);
                lane.write(record, config).expect("fallback lane write");
            }
            Case::FoldValues => {
                let values = accumulator.process_record_and_project_values(&record.ingest);
                lane.write_with_record_values(record, config, values.as_ref())
                    .expect("fold-values lane write");
            }
            Case::Null => {
                accumulator.process_record(&record.ingest);
                lane.write_with_record_values(record, config, None)
                    .expect("null lane write");
            }
        }
    }
    lane.finish().expect("finish lane");
}

fn measure_elapsed(
    directory: &Path,
    records: &[CapturedRecord],
    config: &MetricsConfig,
    case: Case,
) -> u64 {
    let start = Instant::now();
    drive(directory, records, config, case);
    u64::try_from(start.elapsed().as_nanos()).expect("pass duration fits u64")
}

fn measure_allocations(
    directory: &Path,
    records: &[CapturedRecord],
    config: &MetricsConfig,
    case: Case,
) -> AllocationSample {
    let probe = AllocationProbe::start();
    drive(directory, records, config, case);
    probe.finish()
}

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

/// One `Vec::with_capacity(8192)` per iteration is exactly one allocation of
/// 8192 bytes. The sample confirms the counting allocator's resolution and
/// gives the per-allocation floor the deltas are read against.
fn pad_floor_sample() -> AllocationSample {
    const PAD_BYTES: usize = 8 * 1024;
    const PAD_ALLOCATIONS: usize = 100_000;
    let probe = AllocationProbe::start();
    for _ in 0..PAD_ALLOCATIONS {
        let pad: Vec<u8> = Vec::with_capacity(PAD_BYTES);
        std::hint::black_box(&pad);
    }
    probe.finish()
}

fn read(directory: &Path, name: &str) -> Vec<u8> {
    std::fs::read(directory.join(name)).unwrap_or_else(|error| panic!("read {name}: {error}"))
}

fn whole_pass() {
    const CORPUS_RECORDS: usize = 200_000;
    const ITERATIONS: usize = 5;

    let config = MetricsConfig::default();
    let records: Vec<CapturedRecord> = (0..CORPUS_RECORDS).map(corpus_record).collect();
    let root = tempfile::tempdir().expect("temporary export directory");
    let fallback_dir = root.path().join("fallback");
    let fold_dir = root.path().join("fold-values");
    let null_dir = root.path().join("null");
    std::fs::create_dir_all(&fallback_dir).expect("fallback directory");
    std::fs::create_dir_all(&fold_dir).expect("fold directory");
    std::fs::create_dir_all(&null_dir).expect("null directory");

    // Warm the one-time catalog/serializer initialization outside every measured
    // interval.
    let warm = tempfile::tempdir().expect("warm directory");
    drive(warm.path(), &records[..1], &config, Case::Fallback);
    drive(warm.path(), &records[..1], &config, Case::FoldValues);

    let mut fallback_times = Vec::with_capacity(ITERATIONS);
    let mut fold_times = Vec::with_capacity(ITERATIONS);
    for iteration in 0..ITERATIONS {
        let order = if iteration % 2 == 0 {
            [Case::Fallback, Case::FoldValues]
        } else {
            [Case::FoldValues, Case::Fallback]
        };
        for case in order {
            let directory = match case {
                Case::Fallback => &fallback_dir,
                Case::FoldValues => &fold_dir,
                Case::Null => &null_dir,
            };
            let elapsed = measure_elapsed(directory, &records, &config, case);
            match case {
                Case::Fallback => fallback_times.push(elapsed),
                Case::FoldValues => fold_times.push(elapsed),
                Case::Null => {}
            }
        }
    }

    let fallback_allocations =
        measure_allocations(&fallback_dir, &records, &config, Case::Fallback);
    let fold_allocations = measure_allocations(&fold_dir, &records, &config, Case::FoldValues);

    // Null control: the same fallback projection entered through
    // `write_with_record_values(..., None)`. It is the same code path as
    // `Fallback` by construction, so its delta is the measurement floor.
    let null_allocations = measure_allocations(&null_dir, &records, &config, Case::Null);
    let null_elapsed = measure_elapsed(&null_dir, &records, &config, Case::Null);
    let fallback_elapsed_control =
        measure_elapsed(&fallback_dir, &records, &config, Case::Fallback);

    // 8 KiB pad floor: one `Vec::with_capacity(8192)` per iteration is exactly
    // one allocation of 8192 bytes. This confirms the counting allocator's
    // resolution and gives the per-allocation floor the deltas are read against.
    let pad_floor = pad_floor_sample();

    // The two shapes must emit identical bytes for every artifact; the asserts
    // below enforce it, so a completed run is a byte-identity proof.
    let mut blake3_digests = serde_json::Map::new();
    for name in [
        "records.jsonl",
        "records.csv",
        "outputs.json",
        "records.parquet",
    ] {
        let fallback_path: PathBuf = fallback_dir.join(name);
        if !fallback_path.exists() {
            continue;
        }
        let fallback_bytes = read(&fallback_dir, name);
        let fold_bytes = read(&fold_dir, name);
        assert_eq!(fallback_bytes, fold_bytes, "{name} must be byte-identical");
        blake3_digests.insert(
            name.to_owned(),
            json!(format!("blake3:{}", blake3::hash(&fold_bytes))),
        );
    }

    let fallback_median = median(&mut fallback_times);
    let fold_median = median(&mut fold_times);

    println!(
        "AIPERF_ALLOCATION_SAMPLE {}",
        json!({
            "path": "fold_reuse_pass",
            "case": Case::Fallback.name(),
            "corpus_records": CORPUS_RECORDS,
            "allocation_count": fallback_allocations.allocation_count,
            "allocated_bytes": fallback_allocations.allocated_bytes,
            "allocation_count_per_record":
                fallback_allocations.allocation_count as f64 / CORPUS_RECORDS as f64,
            "allocated_bytes_per_record":
                fallback_allocations.allocated_bytes as f64 / CORPUS_RECORDS as f64,
            "nanoseconds_per_record": fallback_median as f64 / CORPUS_RECORDS as f64,
        })
    );
    println!(
        "AIPERF_ALLOCATION_SAMPLE {}",
        json!({
            "path": "fold_reuse_pass",
            "case": Case::FoldValues.name(),
            "corpus_records": CORPUS_RECORDS,
            "allocation_count": fold_allocations.allocation_count,
            "allocated_bytes": fold_allocations.allocated_bytes,
            "allocation_count_per_record":
                fold_allocations.allocation_count as f64 / CORPUS_RECORDS as f64,
            "allocated_bytes_per_record":
                fold_allocations.allocated_bytes as f64 / CORPUS_RECORDS as f64,
            "nanoseconds_per_record": fold_median as f64 / CORPUS_RECORDS as f64,
        })
    );
    println!(
        "AIPERF_FOLD_REUSE_SUMMARY {}",
        json!({
            "path": "fold_reuse_pass",
            "iterations": ITERATIONS,
            "corpus_records": CORPUS_RECORDS,
            "fallback_median_nanoseconds_per_record":
                fallback_median as f64 / CORPUS_RECORDS as f64,
            "fold_values_median_nanoseconds_per_record":
                fold_median as f64 / CORPUS_RECORDS as f64,
            "median_time_ratio": fold_median as f64 / fallback_median as f64,
            "fallback_allocation_count": fallback_allocations.allocation_count,
            "fold_values_allocation_count": fold_allocations.allocation_count,
            "allocation_count_ratio":
                fold_allocations.allocation_count as f64
                    / fallback_allocations.allocation_count as f64,
            "fallback_allocated_bytes": fallback_allocations.allocated_bytes,
            "fold_values_allocated_bytes": fold_allocations.allocated_bytes,
            "null_allocation_count": null_allocations.allocation_count,
            "null_allocated_bytes": null_allocations.allocated_bytes,
            "null_elapsed_nanoseconds_per_record":
                null_elapsed as f64 / CORPUS_RECORDS as f64,
            "fallback_control_elapsed_nanoseconds_per_record":
                fallback_elapsed_control as f64 / CORPUS_RECORDS as f64,
            "null_elapsed_delta_ratio":
                null_elapsed as f64 / fallback_elapsed_control as f64,
            "pad_floor_allocation_count": pad_floor.allocation_count,
            "pad_floor_allocated_bytes": pad_floor.allocated_bytes,
            "pad_floor_bytes_per_allocation":
                pad_floor.allocated_bytes as f64 / pad_floor.allocation_count as f64,
            "content_identical": true,
            "content_blake3": blake3_digests,
        })
    );
}
