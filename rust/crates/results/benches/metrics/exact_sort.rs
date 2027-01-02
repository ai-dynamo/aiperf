// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Isolate serial versus parallel total-order sorting, without changing production.
//!
//! Run with `cargo bench -p aiperf-results --bench metrics_exact_sort -- --threads=16`.
//! Add `--full-volume` for a synthetic 279,366,915-value population. Construction,
//! cloning, equality checks and destruction are outside the sort timing. This is
//! not an application-allocator, complete reduction, or report-tail measurement.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::hint::black_box;
use std::time::Instant;

use rayon::prelude::*;

fn timed_sort(values: &mut [f64], parallel: bool) -> u128 {
    let started = Instant::now();
    if parallel {
        values.par_sort_unstable_by(f64::total_cmp);
    } else {
        values.sort_unstable_by(f64::total_cmp);
    }
    black_box(values);
    started.elapsed().as_nanos()
}

fn equal_bits(left: &[f64], right: &[f64]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

fn main() {
    let mut threads = 16;
    let mut full_volume = false;
    for argument in std::env::args().skip(1) {
        if let Some(value) = argument.strip_prefix("--threads=") {
            threads = value.parse::<usize>().expect("threads must be an integer");
            assert!((1..=64).contains(&threads), "threads must be in 1..=64");
        } else if argument == "--full-volume" {
            full_volume = true;
        } else {
            assert_eq!(argument, "--bench", "unknown benchmark argument");
        }
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("build isolated benchmark pool");
    pool.install(|| {
        // Exercise the bit-total-order contract, including NaN payloads, outside
        // timed finite-population measurements. Equal total-order keys have equal bits.
        let edge = [
            -0.0,
            0.0,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::from_bits(0x7ff8_0000_0000_0001),
            f64::from_bits(0xfff8_0000_0000_0001),
            1.0,
            -1.0,
        ]
        .repeat(8192);
        let mut serial = edge.clone();
        serial.sort_unstable_by(f64::total_cmp);
        for _ in 0..5 {
            let mut parallel = edge.clone();
            parallel.par_sort_unstable_by(f64::total_cmp);
            assert!(equal_bits(&serial, &parallel));
        }
        let mut sizes = vec![65_536, 1_048_576, 8_388_608];
        if full_volume {
            sizes.push(279_366_915);
        }
        for count in sizes {
            let mut state = 42_u64;
            let input: Vec<_> = (0..count)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    // Synthetic integer-nanosecond-like gaps, not retained live samples.
                    ((state >> 16) % 1_000_000_000) as f64
                })
                .collect();
            let distinct_prefix = input
                .iter()
                .take(1024)
                .map(|value| value.to_bits())
                .collect::<std::collections::HashSet<_>>()
                .len();
            assert!(
                distinct_prefix > 256,
                "fixture must bypass the kernel's low-cardinality regime"
            );
            let mut warmup = input.clone();
            timed_sort(&mut warmup, true);
            drop(warmup);
            for iteration in 0..5 {
                // Give each method the same freshly-cloned input state, while
                // alternating which sorted output remains live for its peer.
                let (serial, parallel, serial_ns, parallel_ns) = if iteration % 2 == 0 {
                    let mut serial = input.clone();
                    let serial_ns = timed_sort(&mut serial, false);
                    let mut parallel = input.clone();
                    let parallel_ns = timed_sort(&mut parallel, true);
                    (serial, parallel, serial_ns, parallel_ns)
                } else {
                    let mut parallel = input.clone();
                    let parallel_ns = timed_sort(&mut parallel, true);
                    let mut serial = input.clone();
                    let serial_ns = timed_sort(&mut serial, false);
                    (serial, parallel, serial_ns, parallel_ns)
                };
                assert!(equal_bits(&serial, &parallel));
                println!(
                    "{}",
                    serde_json::json!({
                        "case": "synthetic_high_cardinality_integer_gaps", "values": count,
                        "threads": threads, "iteration": iteration,
                        "serial_first": iteration % 2 == 0,
                        "serial_ns": serial_ns, "parallel_ns": parallel_ns,
                        "equal_sorted_bits": true, "distinct_first_1024": distinct_prefix,
                        "scope": "sort_only_not_kernel_or_end_to_end",
                    })
                );
            }
        }
    });
}
