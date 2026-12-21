// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scaling law for the text-interning path.
//!
//! `cargo bench -p aiperf-core --bench intern_scaling`
//!
//! Four shapes separate the three candidate cost drivers of
//! [`LayeredSegmentBuilder::intern_text`]:
//!
//! | shape | distinct | occurrences | bytes | isolates |
//! |-------|----------|-------------|-------|----------|
//! | `P`   | 100 000  | 100 000     | 25.6 MB | baseline |
//! | `T`   | 1 600 000| 1 600 000   | 25.6 MB | per-occurrence + per-distinct, same bytes as `P` |
//! | `Q`   | 100 000  | 100 000     | 410 MB  | per-byte, same occurrences as `P` |
//! | `R`   | 100 000  | 1 600 000   | 410 MB  | per-occurrence, same bytes as `Q` |
//!
//! `P` vs `Q` varies bytes only. `Q` vs `R` varies occurrences only (the
//! repeated texts dedup, so stored bytes are unchanged). `P` vs `T` varies
//! occurrences and distinct count together at constant bytes.
//!
//! Prints one JSON line per shape with wall nanoseconds and allocation counts.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::host_probe::test_util::ThreadLocalCountingAllocator;
use aiperf_core::segment_store::LayeredSegmentBuilder;

#[global_allocator]
static ALLOCATOR: ThreadLocalCountingAllocator = ThreadLocalCountingAllocator::new();

const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";

/// Distinct deterministic ASCII text of exactly `length` bytes.
fn text(index: u64, length: usize) -> String {
    let head = format!("row{index:09}-");
    if length <= head.len() {
        return head[..length].to_string();
    }
    let mut out = String::with_capacity(length);
    out.push_str(&head);
    let mut state = index
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    while out.len() < length {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(ALPHABET[(state >> 33) as usize % ALPHABET.len()] as char);
    }
    out
}

struct Shape {
    name: &'static str,
    distinct: u64,
    occurrences: u64,
    bytes: usize,
}

fn run(shape: &Shape) -> (u64, u64, u64) {
    // Materialize every authored text outside the measured region: the bench
    // measures interning, not text construction.
    let texts: Vec<String> = (0..shape.distinct)
        .map(|index| text(index, shape.bytes))
        .collect();
    let probe = AllocationProbe::start();
    let mut builder = LayeredSegmentBuilder::new();
    let started = Instant::now();
    let mut handles = 0_u64;
    for occurrence in 0..shape.occurrences {
        let index = occurrence % shape.distinct;
        builder
            .intern_text_str("user", &texts[index as usize], 1)
            .expect("intern text");
        handles += 1;
    }
    let elapsed = started.elapsed().as_nanos() as u64;
    let sample = probe.finish();
    assert_eq!(handles, shape.occurrences);
    (elapsed, sample.allocation_count, sample.allocated_bytes)
}

fn main() {
    let shapes = [
        Shape {
            name: "P",
            distinct: 100_000,
            occurrences: 100_000,
            bytes: 256,
        },
        Shape {
            name: "T",
            distinct: 1_600_000,
            occurrences: 1_600_000,
            bytes: 16,
        },
        Shape {
            name: "Q",
            distinct: 100_000,
            occurrences: 100_000,
            bytes: 4096,
        },
        Shape {
            name: "R",
            distinct: 100_000,
            occurrences: 1_600_000,
            bytes: 256,
        },
    ];
    for shape in &shapes {
        let (ns, allocations, allocated_bytes) = run(shape);
        println!(
            "{{\"shape\":\"{}\",\"distinct\":{},\"occurrences\":{},\"text_bytes\":{},\
             \"interned_bytes\":{},\"nanoseconds\":{},\"ns_per_occurrence\":{:.1},\
             \"ns_per_byte\":{:.4},\"allocations\":{},\"allocated_bytes\":{}}}",
            shape.name,
            shape.distinct,
            shape.occurrences,
            shape.bytes,
            shape.occurrences * shape.bytes as u64,
            ns,
            ns as f64 / shape.occurrences as f64,
            ns as f64 / (shape.occurrences * shape.bytes as u64) as f64,
            allocations,
            allocated_bytes,
        );
    }
}
