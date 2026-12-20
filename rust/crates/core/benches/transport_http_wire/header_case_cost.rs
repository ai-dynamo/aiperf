// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Allocation and timing probe for the exact production casing-cache source.
//! Run `cargo bench -p aiperf-core --bench transport_http_wire_header_case_cost`.
//! Fixture/header construction and cache warmup are outside measured loops.
//! Allocation and timing passes are separate; timing disables the counters.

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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

// Compile the production private modules directly, without adding a public
// benchmark-only API or copying their implementation into the harness.
#[allow(dead_code)]
#[path = "../../src/transport_http_wire/client/wire_headers.rs"]
pub(crate) mod wire_headers;
// The attached sources name `crate::model::exchange` and
// `crate::transport_http_wire::client`; bind both at this harness's root.
mod model {
    pub(crate) use aiperf_core::model::exchange;
}
mod transport_http_wire {
    pub(crate) mod client {
        pub(crate) use crate::wire_headers;
    }
}
#[allow(dead_code)]
#[path = "../../src/transport_http_wire/client/header_case.rs"]
mod header_case;

static COUNT: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static REALLOCS: AtomicU64 = AtomicU64::new(0);

struct CountingAllocator;

// SAFETY: every operation delegates unchanged to System with its original
// pointer/layout contract; counters never allocate or affect returned storage.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT.load(Relaxed) {
            CALLS.fetch_add(1, Relaxed);
            BYTES.fetch_add(layout.size() as u64, Relaxed);
        }
        // SAFETY: the caller supplied the allocator's required valid layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNT.load(Relaxed) {
            CALLS.fetch_add(1, Relaxed);
            BYTES.fetch_add(layout.size() as u64, Relaxed);
        }
        // SAFETY: the caller supplied the allocator's required valid layout.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: pointer/layout are forwarded unchanged to their allocator.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if COUNT.load(Relaxed) {
            REALLOCS.fetch_add(1, Relaxed);
            BYTES.fetch_add(size as u64, Relaxed);
        }
        // SAFETY: the caller's live allocation and new size contract is unchanged.
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn shape(index: usize) -> wire_headers::WireHeaders {
    let mut headers = wire_headers::WireHeaders::new();
    for name in [
        "User-Agent",
        "X-Request-ID",
        "X-Correlation-ID",
        "Accept",
        "Content-Type",
        "X-Session-Affinity",
    ] {
        headers.insert(
            wire_headers::WireName::parse(name).unwrap(),
            http::HeaderValue::from_static("value"),
        );
    }
    headers.insert(
        wire_headers::WireName::parse(&format!("X-Turn-{index}")).unwrap(),
        http::HeaderValue::from_static("value"),
    );
    headers
}

fn measure(name: &str, iterations: usize, mut operation: impl FnMut(usize)) {
    CALLS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    REALLOCS.store(0, Relaxed);
    COUNT.store(true, Relaxed);
    for index in 0..iterations {
        operation(black_box(index));
    }
    COUNT.store(false, Relaxed);
    let calls = CALLS.load(Relaxed);
    let bytes = BYTES.load(Relaxed);
    let reallocs = REALLOCS.load(Relaxed);
    let mut samples = [0.0; 9];
    for sample in &mut samples {
        let start = Instant::now();
        for index in 0..iterations {
            operation(black_box(index));
        }
        *sample = start.elapsed().as_nanos() as f64 / iterations as f64;
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "{{\"case\":\"{name}\",\"iterations\":{iterations},\"alloc_calls_per_op\":{},\"realloc_calls_per_op\":{},\"gross_allocated_bytes_per_op\":{},\"ns_per_op_min\":{},\"ns_per_op_median\":{},\"ns_per_op_max\":{},\"timing_samples_ns\":{:?}}}",
        calls as f64 / iterations as f64,
        reallocs as f64 / iterations as f64,
        bytes as f64 / iterations as f64,
        samples[0],
        samples[4],
        samples[8],
        samples
    );
}

fn main() {
    let iterations = std::env::var("HEADER_CASE_BENCH_ITERATIONS").map_or(131_072, |raw| {
        raw.parse::<usize>().expect("positive integer iterations")
    });
    assert!(iterations > 0);
    let shapes: Vec<_> = (0..128).map(shape).collect();
    let cache = header_case::HeaderCaseCache::default();
    for headers in &shapes {
        drop(cache.extensions(headers).unwrap());
    }
    let prepared = cache.extensions(&shapes[0]).unwrap();
    measure("prepared_extension_clone", iterations, |_| {
        drop(black_box(prepared.clone()))
    });
    measure("stable_shape_first_cached", iterations, |_| {
        drop(black_box(cache.extensions(black_box(&shapes[0])).unwrap()))
    });
    measure("changing_32_cached_shapes", iterations, |index| {
        drop(black_box(
            cache.extensions(black_box(&shapes[index % 32])).unwrap(),
        ))
    });
    measure("retained_shape_64th", iterations, |_| {
        drop(black_box(cache.extensions(black_box(&shapes[63])).unwrap()))
    });
    measure("saturated_128_shapes_mixed", iterations, |index| {
        drop(black_box(
            cache.extensions(black_box(&shapes[index % 128])).unwrap(),
        ))
    });
    measure("overflow_64_shapes_uncached", iterations, |index| {
        drop(black_box(
            cache
                .extensions(black_box(&shapes[64 + index % 64]))
                .unwrap(),
        ))
    });
    measure("cold_stable_shape", iterations, |_| {
        let cold = header_case::HeaderCaseCache::default();
        drop(black_box(cold.extensions(black_box(&shapes[0])).unwrap()));
    });
}
