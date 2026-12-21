// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Self-test for the WEKA benchmark's allocation instrument.
//!
//! The compile phase fans its CPU work out to the rayon global pool. A
//! thread-local allocation counter on the main thread therefore cannot see
//! worker allocations, and a load-phase count produced that way is wrong rather
//! than merely absent. This module proves the process-wide interval is correct
//! and measures what it costs, before any receipt quotes its numbers:
//!
//! 1. An allocating fan-out workload reports a nonzero count, repeated.
//! 2. The same repeats report a spread small enough to quote a single number.
//! 3. A no-op span reports zero.
//! 4. The process-wide count on that workload is at least the main-thread-only
//!    count on the same span — the worker allocations the thread-local
//!    interval misses. The workload also allocates on the calling thread, so
//!    the thread-local interval is shown to still count what it always did
//!    rather than merely reporting zero.
//! 5. The counting pass costs a measured amount over the same pass with no
//!    interval open.
//!
//! Run: `cargo run -p aiperf-engine --release --example runtime_weka_bench -- --self-test`

use std::time::Duration;

use rayon::prelude::*;
use serde_json::json;

use super::probe;

/// Fan-out work items. Spread over the pool so the main thread does a small
/// share of the allocating.
const ITEMS: usize = 4096;
/// Allocations each item makes: one `String` each, into a pre-sized `Vec` so
/// the item's own allocation count does not depend on growth strategy.
const ALLOCS_PER_ITEM: usize = 64;
/// Allocations the calling thread makes itself, outside the parallel region.
const MAIN_THREAD_ALLOCS: usize = 16;
/// Repeats per measurement. Enough to see the spread, few enough to run twice.
const REPEATS: usize = 7;
/// A repeat-to-repeat spread wider than this means the count is not quotable as
/// a single number.
const STABILITY_THRESHOLD_RELATIVE: f64 = 0.01;

/// A workload that allocates on the calling thread **and** on every rayon
/// worker.
///
/// The main-thread leg is what proves the thread-local interval still works: on
/// a pure fan-out the calling thread can do no allocating at all, so a
/// thread-local count of zero would be indistinguishable from a broken probe.
/// With this leg a thread-local interval must report the main-thread
/// allocations and nothing else, while the process-wide interval must report
/// both.
fn workload() {
    let mut on_calling_thread = Vec::with_capacity(MAIN_THREAD_ALLOCS);
    for index in 0..MAIN_THREAD_ALLOCS {
        on_calling_thread.push(std::hint::black_box(format!("main:{index}")));
    }
    (0..ITEMS).into_par_iter().for_each(|item| {
        let mut kept = Vec::with_capacity(ALLOCS_PER_ITEM);
        for index in 0..ALLOCS_PER_ITEM {
            kept.push(std::hint::black_box(format!("{item}:{index}")));
        }
        std::hint::black_box(kept);
    });
    std::hint::black_box(on_calling_thread);
}

fn stats(values: &[u64]) -> serde_json::Value {
    let min = values.iter().copied().min().unwrap_or(0);
    let max = values.iter().copied().max().unwrap_or(0);
    let mean = values.iter().sum::<u64>() as f64 / values.len() as f64;
    let spread = max - min;
    json!({
        "repeats": values,
        "min": min,
        "max": max,
        "mean": mean,
        "spread_abs": spread,
        "spread_relative": if mean > 0.0 { spread as f64 / mean } else { 0.0 },
    })
}

fn mean_ns(durations: &[Duration]) -> f64 {
    durations.iter().map(Duration::as_nanos).sum::<u128>() as f64 / durations.len() as f64
}

pub(super) fn run() -> anyhow::Result<()> {
    // Warm the pool so worker threads exist, and so their first-touch
    // allocations and the once-only rayon thread spawn are not attributed to a
    // measured repeat.
    workload();
    workload();

    let mut process_calls = Vec::with_capacity(REPEATS);
    let mut process_bytes = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        let (_, totals) = probe::counted_by_process(workload);
        process_calls.push(totals.calls);
        process_bytes.push(totals.bytes);
    }

    let mut thread_calls = Vec::with_capacity(REPEATS);
    let mut thread_bytes = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        let (_, totals) = probe::counted_by_thread(workload);
        thread_calls.push(totals.calls);
        thread_bytes.push(totals.bytes);
    }

    let mut noop_calls = Vec::with_capacity(REPEATS);
    let mut noop_bytes = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        let (_, totals) = probe::counted_by_process(|| ());
        noop_calls.push(totals.calls);
        noop_bytes.push(totals.bytes);
    }

    // Overhead: the same workload, alternating counting and uncounted passes so
    // drift affects both arms equally.
    let mut counting_durations = Vec::with_capacity(REPEATS);
    let mut uncounted_durations = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        let (_, elapsed, _) = probe::timed_counted(workload);
        counting_durations.push(elapsed);
        let (_, elapsed) = probe::timed_uncounted(workload);
        uncounted_durations.push(elapsed);
    }

    let process = stats(&process_calls);
    let thread = stats(&thread_calls);
    let noop = stats(&noop_calls);
    let process_mean = process["mean"].as_f64().unwrap_or(0.0);
    let thread_mean = thread["mean"].as_f64().unwrap_or(0.0);
    let process_spread = process["spread_relative"].as_f64().unwrap_or(1.0);
    // serde_json has no infinity, so an unmeasurable ratio is reported as null
    // rather than a fabricated number.
    let fan_out_ratio = if thread_mean > 0.0 {
        json!(process_mean / thread_mean)
    } else {
        serde_json::Value::Null
    };
    let counting_ns = mean_ns(&counting_durations);
    let uncounted_ns = mean_ns(&uncounted_durations);
    let added_ns = counting_ns - uncounted_ns;
    let allocations_per_repeat = process_mean;

    let allocating_nonzero = process["min"].as_u64().unwrap_or(0) > 0;
    let stable = process_spread <= STABILITY_THRESHOLD_RELATIVE;
    let noop_is_zero = noop["max"].as_u64() == Some(0);
    let fan_out_covered = process_mean >= thread_mean;
    // The thread-local interval must still count the calling thread's own
    // allocations. A zero here would mean the existing `dispatch` path broke,
    // not that the fan-out is covered.
    let thread_local_still_works = thread["min"].as_u64().unwrap_or(0) > 0;

    println!(
        "{}",
        json!({
            "kind": "weka_alloc_instrument_self_test",
            "workload": {
                "items": ITEMS,
                "allocs_per_item": ALLOCS_PER_ITEM,
                "main_thread_allocs": MAIN_THREAD_ALLOCS,
                "repeats": REPEATS,
                "rayon_threads": rayon::current_num_threads(),
            },
            "process_global": {"calls": process, "bytes": stats(&process_bytes)},
            "thread_local": {"calls": thread, "bytes": stats(&thread_bytes)},
            "noop_span": {"calls": noop, "bytes": stats(&noop_bytes)},
            "fan_out_ratio": fan_out_ratio,
            "overhead": {
                "counting_ns_per_repeat": counting_ns,
                "uncounted_ns_per_repeat": uncounted_ns,
                "added_ns_per_repeat": added_ns,
                "added_relative": if uncounted_ns > 0.0 { added_ns / uncounted_ns } else { 0.0 },
                "allocations_per_repeat": allocations_per_repeat,
                "added_ns_per_allocation": if allocations_per_repeat > 0.0 { added_ns / allocations_per_repeat } else { 0.0 },
                "uncounted_ns_per_allocation": if allocations_per_repeat > 0.0 { uncounted_ns / allocations_per_repeat } else { 0.0 },
                "scope": "same binary, same workload, alternating passes; counting arm has a process-wide interval open, uncounted arm has none",
            },
            "checks": {
                "allocating_workload_nonzero": allocating_nonzero,
                "allocating_workload_stable": stable,
                "stability_threshold_relative": STABILITY_THRESHOLD_RELATIVE,
                "noop_span_is_zero": noop_is_zero,
                "process_global_at_least_thread_local": fan_out_covered,
                "thread_local_still_counts_calling_thread": thread_local_still_works,
            },
            "scope": "in-process self-test of the counting allocator; not a load-speed receipt",
        })
    );

    anyhow::ensure!(
        allocating_nonzero,
        "allocating workload reported zero allocations"
    );
    anyhow::ensure!(
        stable,
        "allocating workload count is not stable across repeats"
    );
    anyhow::ensure!(noop_is_zero, "a no-op span reported nonzero allocations");
    anyhow::ensure!(
        fan_out_covered,
        "process-wide count is below the main-thread-only count"
    );
    anyhow::ensure!(
        thread_local_still_works,
        "the thread-local interval counted nothing on the calling thread"
    );
    Ok(())
}
