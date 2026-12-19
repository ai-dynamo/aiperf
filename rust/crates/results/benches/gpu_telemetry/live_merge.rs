// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controlled comparison of the GPU live-sample merge strategies.
//!
//! The correctness tests assert equal statistics and exact percentiles for
//! either strategy, so they cannot justify the choice between them. This bench
//! measures both on identical inputs:
//!
//! - `hybrid` (current `LiveStats::extend`): insert each value in place when
//!   the batch is at most `INSERT_IN_PLACE_MAX`, otherwise sort the batch once
//!   and merge it.
//! - `always_merge` (rejected alternative): sort the batch once and merge it
//!   for every batch size.
//!
//! Two shapes are measured:
//!
//! - `one_sample_non_append`: one fresh value that sorts *below* the retained
//!   maximum, so the hybrid path shifts the tail of the retained vector and the
//!   always-merge path rebuilds the whole vector into a new allocation. This is
//!   the common live-publish shape: gauge samples arrive in timestamp order but
//!   arbitrary value order, so the new value is rarely the maximum.
//! - `large_rebuild`: one batch larger than `INSERT_IN_PLACE_MAX`. Both paths
//!   take the sort-and-merge branch here, so this case is a control that must
//!   show no difference; a difference would mean the replicas diverge.
//!
//! `LiveStats::extend` owns its batch in both branches, so each strategy
//! receives an owned copy of every batch inside the timed region and neither
//! is credited with avoiding that copy.
//!
//! Elapsed time and allocations are taken in separate passes: an active
//! allocation interval updates shared counters per allocation and would distort
//! wall-clock. The strategies are value-only replicas of `LiveStats::extend`;
//! this is not the accumulator, the reducer, or an end-to-end publish
//! measurement.
//!
//! Run with `cargo bench -p aiperf-results --bench gpu_telemetry_live_merge`.

use std::hint::black_box;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::{AllocationProbe, AllocationSample};
use serde_json::json;

#[cfg(not(windows))]
#[path = "../support/counting_allocator.rs"]
mod counting_allocator;

/// New values per metric at or below which the hybrid strategy inserts in place
/// instead of rebuilding; mirrors the accumulator's threshold.
const INSERT_IN_PLACE_MAX: usize = 16;

/// One `partition_point` plus `Vec::insert` (one shift) per value.
fn insert_in_place(sorted: &mut Vec<f64>, fresh: &[f64]) {
    for &value in fresh {
        let position = sorted.partition_point(|x| x.total_cmp(&value).is_le());
        sorted.insert(position, value);
    }
}

/// Sort the batch once and merge it into the retained values in one linear
/// pass, appending when the batch already sorts past the tail.
fn sort_and_merge(sorted: &mut Vec<f64>, mut fresh: Vec<f64>) {
    if fresh.is_empty() {
        return;
    }
    fresh.sort_by(f64::total_cmp);
    if sorted
        .last()
        .is_none_or(|last| fresh[0].total_cmp(last).is_ge())
    {
        sorted.extend(fresh);
        return;
    }
    let old = std::mem::take(sorted);
    let mut merged = Vec::with_capacity(old.len() + fresh.len());
    let (mut left, mut right) = (old.into_iter().peekable(), fresh.into_iter().peekable());
    while let (Some(&a), Some(&b)) = (left.peek(), right.peek()) {
        if a.total_cmp(&b).is_le() {
            merged.push(a);
            left.next();
        } else {
            merged.push(b);
            right.next();
        }
    }
    merged.extend(left);
    merged.extend(right);
    *sorted = merged;
}

/// The current `LiveStats::extend` strategy: insert in place for a small
/// batch, sort and merge for a large one.
fn run_hybrid(retained: &[f64], batches: &[Vec<f64>]) -> Vec<f64> {
    let mut sorted = retained.to_vec();
    for batch in batches {
        let batch = batch.clone();
        if batch.len() <= INSERT_IN_PLACE_MAX {
            insert_in_place(&mut sorted, &batch);
        } else {
            sort_and_merge(&mut sorted, batch);
        }
    }
    sorted
}

/// The rejected alternative: sort and merge for every batch size.
fn run_always_merge(retained: &[f64], batches: &[Vec<f64>]) -> Vec<f64> {
    let mut sorted = retained.to_vec();
    for batch in batches {
        sort_and_merge(&mut sorted, batch.clone());
    }
    sorted
}

fn timed<F: FnOnce() -> Vec<f64>>(run: F) -> u128 {
    let started = Instant::now();
    let out = run();
    black_box(&out);
    started.elapsed().as_nanos()
}

fn allocations<F: FnOnce() -> Vec<f64>>(run: F) -> AllocationSample {
    let probe = AllocationProbe::start();
    let out = run();
    black_box(&out);
    probe.finish()
}

fn median(values: &mut [u128]) -> u128 {
    values.sort_unstable();
    values[values.len() / 2]
}

/// A sorted population of `len` distinct values `0.0..len`.
fn sorted_population(len: usize) -> Vec<f64> {
    #[allow(clippy::cast_precision_loss)]
    (0..len).map(|value| value as f64).collect()
}

/// `len` values in a scrambled order, so a merge cannot take the append path.
fn unsorted_population(len: usize, stride: usize) -> Vec<f64> {
    #[allow(clippy::cast_precision_loss)]
    (0..len)
        .map(|index| ((index * stride) % len) as f64)
        .collect()
}

fn measure_case(case: &str, retained: &[f64], batches: &[Vec<f64>], iterations: usize) -> u128 {
    let expected = run_hybrid(retained, batches);
    let merged = run_always_merge(retained, batches);
    assert_eq!(
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        merged.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "the two paths must produce identical sorted values"
    );

    // Warm both paths before timing so neither pays first-touch page faults.
    black_box(run_hybrid(retained, batches));
    black_box(run_always_merge(retained, batches));

    let mut insert_times = Vec::with_capacity(iterations);
    let mut merge_times = Vec::with_capacity(iterations);
    for iteration in 0..iterations {
        // Alternate which path runs first so a thermal or cache drift does not
        // systematically favour one.
        if iteration % 2 == 0 {
            insert_times.push(timed(|| run_hybrid(retained, batches)));
            merge_times.push(timed(|| run_always_merge(retained, batches)));
        } else {
            merge_times.push(timed(|| run_always_merge(retained, batches)));
            insert_times.push(timed(|| run_hybrid(retained, batches)));
        }
    }

    let insert_allocations = allocations(|| run_hybrid(retained, batches));
    let merge_allocations = allocations(|| run_always_merge(retained, batches));

    let insert_median = median(&mut insert_times);
    let merge_median = median(&mut merge_times);
    for (method, nanoseconds, sample) in [
        ("hybrid", insert_median, insert_allocations),
        ("always_merge", merge_median, merge_allocations),
    ] {
        println!(
            "AIPERF_ALLOCATION_SAMPLE {}",
            json!({
                "path": "gpu_telemetry_live_merge",
                "case": case,
                "retained_values": retained.len(),
                "publishes": batches.len(),
                "batch_values": batches.iter().map(Vec::len).sum::<usize>(),
                "method": method,
                "median_nanoseconds": nanoseconds,
                "allocation_count": sample.allocation_count,
                "allocated_bytes": sample.allocated_bytes,
            })
        );
    }
    println!(
        "AIPERF_GPU_LIVE_MERGE_SUMMARY {}",
        json!({
            "path": "gpu_telemetry_live_merge",
            "case": case,
            "retained_values": retained.len(),
            "publishes": batches.len(),
            "iterations": iterations,
            "hybrid_median_nanoseconds": insert_median,
            "always_merge_median_nanoseconds": merge_median,
            "always_merge_over_hybrid_time_ratio":
                merge_median as f64 / insert_median as f64,
            "hybrid_allocation_count": insert_allocations.allocation_count,
            "always_merge_allocation_count": merge_allocations.allocation_count,
        })
    );
    merge_median
}

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown benchmark argument");
    }
    const ITERATIONS: usize = 5;
    const ONE_SAMPLE_PUBLISHES: usize = 500;

    for retained_len in [1_000_usize, 10_000, 100_000] {
        let retained = sorted_population(retained_len);
        let max = retained.last().copied().unwrap_or(0.0);

        // Every fresh value sorts below the retained maximum, so every publish
        // is non-append for the always-merge path.
        #[allow(clippy::cast_precision_loss)]
        let one_sample: Vec<Vec<f64>> = (0..ONE_SAMPLE_PUBLISHES)
            .map(|index| vec![(index as f64 * 0.37) % max])
            .collect();
        measure_case("one_sample_non_append", &retained, &one_sample, ITERATIONS);

        // One rebuild the size of the retained history, scrambled so the merge
        // path (not the append shortcut) runs.
        let rebuild = vec![unsorted_population(retained_len, 7)];
        measure_case("large_rebuild", &retained, &rebuild, ITERATIONS);
    }
}
