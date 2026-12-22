// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Seeded Poisson inter-arrival schedule emitted as JSONL.
//!
//! Drives the real `aiperf_workloads::timing` Poisson interval generator (the one the scheduled
//! runtime uses), drawing the `timing.request.poisson_interval` stream derived off a
//! root seed under the configured RNG backend. Integer nanoseconds make JSONL
//! comparisons exact.
//!
//! Usage: `cargo run -p aiperf-engine --example runtime_poisson_intervals -- <root_seed> <rate> <count>`

use aiperf_core::protocol::protocol_dto::ArrivalPattern;
use aiperf_core::rng::RngRoot;
use aiperf_workloads::adaptive::make_interval_generator;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let root_seed: u64 = args.next().and_then(|a| a.parse().ok()).unwrap_or(42);
    let rate: f64 = args.next().and_then(|a| a.parse().ok()).unwrap_or(50.0);
    let count: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(64);

    // Same derivation the reproducible run uses: the generator derives the
    // `timing.request.poisson_interval` stream from the run root under the
    // configured RNG backend.
    let mut generator = make_interval_generator(
        ArrivalPattern::Poisson,
        Some(rate),
        None,
        RngRoot::new(Some(root_seed)),
    )?;

    let mut cumulative_ns: i64 = 0;
    for i in 0..count {
        let interval_ns = generator.next_interval_ns();
        cumulative_ns += interval_ns;
        // Compact JSONL: one object per line, integer nanoseconds (exact across langs).
        println!("{{\"i\":{i},\"interval_ns\":{interval_ns},\"cumulative_ns\":{cumulative_ns}}}");
    }
    eprintln!("poisson: root_seed={root_seed} rate={rate} count={count}");
    Ok(())
}
