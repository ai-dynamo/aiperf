// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-accumulation-pass allocation and wall-clock receipt.
//!
//! Measures allocation count, allocated bytes, and elapsed time for one complete
//! pass over a fixed record corpus: accumulator construction, every
//! `process_record`, and (for the `*_summarize` cases) the final reduction.
//! Sub-stage numbers are deliberately not reported: a stage-level saving that
//! does not move the whole pass is not a win.
//!
//! Every case also prints a content checksum of the exported result map, taken
//! outside the timed region, so a baseline/optimized swap can be shown to
//! produce identical metric values.
//!
//! Run with `cargo bench -p aiperf-results --bench metrics_accumulation_pass`.
//! `AIPERF_BENCH_ITERATIONS` (default 5), `AIPERF_BENCH_WARMUP` (default 1) and
//! `AIPERF_BENCH_BINARY` (a label echoed into every row) support interleaved
//! baseline/optimized runs of the same bench source.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use aiperf_core::model::exchange::dispatch::ObservedSpecDecodeAcceptance;
use aiperf_core::model::metrics::accumulator::MetricsConfig;
use aiperf_core::model::metrics::ingest::{ModelEndpoint, RecordIngest, TokenCounts, UsageMetrics};
use aiperf_core::model::metrics::storage::MetricsStorageMode;
use aiperf_core::model::metrics::window::{ExportContext, Phase};
use aiperf_results::metrics::MetricsAccumulator;

struct CountingAllocator;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static ALLOCATED_BYTES: AtomicUsize = AtomicUsize::new(0);
static REALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static REALLOCATED_BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Every operation delegates unchanged arguments to System. Counters
// neither allocate nor dereference allocation pointers. This binary is serial.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            ALLOCATED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: The caller supplies the allocator contract's valid layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            ALLOCATED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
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
            REALLOCATED_BYTES.fetch_add(size, Ordering::Relaxed);
        }
        // SAFETY: The caller supplies the original allocation and valid size.
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[derive(Clone, Copy, Debug)]
struct Receipt {
    allocations: usize,
    allocated_bytes: usize,
    reallocations: usize,
    reallocated_bytes: usize,
    elapsed_ns: u128,
}

fn measure<T>(run: impl FnOnce() -> T) -> (T, Receipt) {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ALLOCATED_BYTES.store(0, Ordering::Relaxed);
    REALLOCATIONS.store(0, Ordering::Relaxed);
    REALLOCATED_BYTES.store(0, Ordering::Relaxed);
    ACTIVE.store(true, Ordering::SeqCst);
    let started = Instant::now();
    let value = black_box(run());
    let elapsed_ns = started.elapsed().as_nanos();
    ACTIVE.store(false, Ordering::SeqCst);
    (
        value,
        Receipt {
            allocations: ALLOCATIONS.load(Ordering::Relaxed),
            allocated_bytes: ALLOCATED_BYTES.load(Ordering::Relaxed),
            reallocations: REALLOCATIONS.load(Ordering::Relaxed),
            reallocated_bytes: REALLOCATED_BYTES.load(Ordering::Relaxed),
            elapsed_ns,
        },
    )
}

/// FNV-1a over the exported result map, taken outside the timed region.
fn content_checksum(accumulator: &MetricsAccumulator) -> u64 {
    let summary = accumulator.export_results(&ExportContext::all());
    let bytes = serde_json::to_vec(summary.result_map()).expect("result map serializes");
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn streaming_record(index: usize, with_gaps: bool) -> RecordIngest {
    let start_ns = (index as i64) * 5_000_000;
    let end_ns = start_ns + 50_000_000;
    let mut record = RecordIngest::minimal(start_ns, end_ns, Phase::Profiling);
    record.admit_ns = Some(start_ns - 5_000_000);
    record.credit_drop_ns = Some(start_ns - 2_000_000);
    record.first_token_ns = Some(start_ns + 20_000_000);
    record.second_token_ns = Some(start_ns + 30_000_000);
    record.first_output_token_ns = record.first_token_ns;
    record.last_content_ns = Some(start_ns + 45_000_000);
    if with_gaps {
        record.set_token_arrivals(&[
            start_ns + 20_000_000,
            start_ns + 30_000_000,
            start_ns + 40_000_000,
            start_ns + 45_000_000,
        ]);
    }
    record.dimensions = ModelEndpoint::default();
    record.tokens = TokenCounts {
        input: Some(100),
        client_input: Some(100),
        output: Some(9),
        reasoning: Some(1),
        requested_output: Some(10),
        first_content_chunk_tokens: None,
        output_token_ids_count: None,
        server_error_input: None,
        uses_server_counts: false,
        first_content_chunk_explicit_empty: false,
    };
    record.usage = UsageMetrics {
        prompt_tokens: Some(100),
        completion_tokens: Some(10),
        total_tokens: Some(110),
        reasoning_tokens: Some(1),
        prompt_cache_read_tokens: Some(50),
        ..UsageMetrics::default()
    };
    record
}

fn spec_decode_record(index: usize) -> RecordIngest {
    let mut record = streaming_record(index, true);
    record.spec_decode_acceptance = Some(ObservedSpecDecodeAcceptance {
        engine: "sglang".to_owned(),
        mean_acceptance_length: 2.5,
        draft_acceptance_rate: 0.6,
        acceptance_histogram: [(0, 2), (1, 3), (2, 2), (3, 1)].into_iter().collect(),
        num_accepted_draft_tokens: 14,
        num_draft_tokens: 24,
        num_spec_steps: 8,
        num_spec_tokens: Some(4),
        completion_tokens: Some(10),
        per_step_accepted: None,
        per_step_drafted: None,
    });
    record
}

fn run_pass(
    config: MetricsConfig,
    records: &[RecordIngest],
    summarize: bool,
) -> MetricsAccumulator {
    let mut accumulator = MetricsAccumulator::with_config(config);
    for record in records {
        accumulator.process_record(record);
    }
    if summarize {
        black_box(accumulator.summarize());
    } else {
        black_box(accumulator.record_count());
    }
    accumulator
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let iterations = env_usize("AIPERF_BENCH_ITERATIONS", 5);
    let warmup = env_usize("AIPERF_BENCH_WARMUP", 1);
    let binary = std::env::var("AIPERF_BENCH_BINARY").unwrap_or_else(|_| "unknown".to_owned());

    let rows = 4096usize;
    let plain: Vec<_> = (0..rows)
        .map(|index| streaming_record(index, true))
        .collect();
    let no_gaps: Vec<_> = (0..rows)
        .map(|index| streaming_record(index, false))
        .collect();
    let spec: Vec<_> = (0..rows).map(spec_decode_record).collect();

    let exact = MetricsConfig::default();
    let sketch = MetricsConfig {
        storage_mode: MetricsStorageMode::Sketch { compression: 100.0 },
        ..MetricsConfig::default()
    };

    let cases: Vec<(&str, MetricsConfig, &Vec<RecordIngest>, bool)> = vec![
        ("exact_streaming", exact.clone(), &plain, false),
        ("exact_streaming_summarize", exact.clone(), &plain, true),
        ("exact_no_gaps", exact.clone(), &no_gaps, false),
        ("exact_spec_decode", exact.clone(), &spec, false),
        ("sketch_streaming", sketch.clone(), &plain, false),
        ("sketch_streaming_summarize", sketch.clone(), &plain, true),
        ("sketch_spec_decode", sketch, &spec, false),
    ];

    for (name, config, records, summarize) in cases {
        for _ in 0..warmup {
            black_box(run_pass(config.clone(), records, summarize));
        }
        for iteration in 0..iterations {
            let (accumulator, receipt) = measure(|| run_pass(config.clone(), records, summarize));
            let checksum = content_checksum(&accumulator);
            println!(
                "{}",
                serde_json::json!({
                    "binary": binary,
                    "case": name,
                    "iteration": iteration,
                    "rows": records.len(),
                    "summarize": summarize,
                    "allocations": receipt.allocations,
                    "allocated_bytes": receipt.allocated_bytes,
                    "reallocations": receipt.reallocations,
                    "reallocated_bytes": receipt.reallocated_bytes,
                    "elapsed_ns": receipt.elapsed_ns,
                    "checksum": checksum,
                    "allocator": "System",
                })
            );
        }
    }
}
