// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Isolated System-allocator probe for exact ragged gathering.
//!
//! Run with `cargo bench -p aiperf-results --bench metrics_ragged_gather`.
//! The baseline reproduces a per-element growth strategy over canonical slots
//! through public accessors; it is not an execution of a separate binary.
//! Timings include allocation-counter overhead and do not establish report-tail
//! attribution, application-allocator performance, or end-to-end speedup.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use aiperf_results::metrics::store::{ListMetricBackend, RaggedSeries};

struct CountingAllocator;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static REALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Every operation delegates unchanged arguments to System. Counters
// neither allocate nor dereference allocation pointers. This binary is serial.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: The caller supplies the allocator contract's valid layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: The caller supplies the allocator contract's valid layout.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: Allocations originate from System with this same layout.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) {
            REALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: The caller supplies the original allocation and valid size.
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn growing_baseline(series: &RaggedSeries, mask: &[bool]) -> Vec<f64> {
    let mut selected = Vec::new();
    for row in 0..series.lengths().len() {
        if mask.get(row).copied().unwrap_or(false)
            && let Some(values) = series.values_for_record(row)
        {
            selected.extend_from_slice(values);
        }
    }
    selected
}

fn measure(gather: impl FnOnce() -> Vec<f64>) -> (Vec<f64>, u128, usize, usize) {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    REALLOCATIONS.store(0, Ordering::Relaxed);
    ACTIVE.store(true, Ordering::SeqCst);
    let started = Instant::now();
    let values = black_box(gather());
    let elapsed = started.elapsed().as_nanos();
    ACTIVE.store(false, Ordering::SeqCst);
    (
        values,
        elapsed,
        ALLOCATIONS.load(Ordering::Relaxed),
        REALLOCATIONS.load(Ordering::Relaxed),
    )
}

fn main() {
    for (name, rows, width, stride) in [
        ("small_dense", 256, 37, 1),
        ("large_dense", 4096, 1024, 1),
        ("large_sparse", 4096, 1024, 16),
        ("empty_selection", 4096, 1024, usize::MAX),
    ] {
        let mut series = RaggedSeries::new();
        series.prepare_rows(rows);
        for row in (0..rows).rev() {
            let values: Vec<_> = (0..width)
                .map(|index| ((row * width + index) % 65_521) as f64)
                .collect();
            series.add_for_record(row, &values);
        }
        let mask: Vec<_> = (0..rows)
            .map(|row| stride != usize::MAX && row % stride == 0)
            .collect();
        black_box(growing_baseline(&series, &mask));
        black_box(series.values_for_mask(&mask));

        for iteration in 0..10 {
            // Alternate measurement order while retaining both outputs for the
            // exact comparison. No fixture construction or logging is counted.
            let (baseline, candidate) = if iteration % 2 == 0 {
                let baseline = measure(|| growing_baseline(&series, &mask));
                let candidate = measure(|| series.values_for_mask(&mask));
                (baseline, candidate)
            } else {
                let candidate = measure(|| series.values_for_mask(&mask));
                let baseline = measure(|| growing_baseline(&series, &mask));
                (baseline, candidate)
            };
            assert_eq!(baseline.0.len(), candidate.0.len());
            assert!(
                baseline
                    .0
                    .iter()
                    .zip(&candidate.0)
                    .all(|(left, right)| left.to_bits() == right.to_bits())
            );
            assert_eq!(candidate.3, 0, "reserved gather grew for {name}");
            if candidate.0.is_empty() {
                assert_eq!(candidate.2, 0);
            } else {
                assert_eq!(candidate.2, 1);
                assert!(baseline.3 > 0, "growth control did not grow for {name}");
            }
            println!(
                "{}",
                serde_json::json!({
                    "case": name,
                    "iteration": iteration,
                    "rows": rows,
                    "width": width,
                    "selected_values": candidate.0.len(),
                    "baseline_ns": baseline.1,
                    "candidate_ns": candidate.1,
                    "baseline_allocations": baseline.2,
                    "baseline_reallocations": baseline.3,
                    "candidate_allocations": candidate.2,
                    "candidate_reallocations": candidate.3,
                    "equal_value_bits": true,
                    "allocator": "System",
                    "baseline": "previous_growth_strategy_via_public_accessors",
                })
            );
        }
    }
}
