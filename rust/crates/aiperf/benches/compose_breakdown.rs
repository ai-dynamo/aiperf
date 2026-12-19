// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sub-phase breakdown of `compose_stock_application()`.
//!
//! Startup pays application composition once per process, and `aiperf profile`
//! pays it twice (the planning parent and the `--execute-v2` child). This
//! benchmark attributes that interval to the exact steps composition runs, using
//! the bench-only `aiperf_engine::runtime::coordinator::bench_phases` log the production
//! path records into when the `bench-support` feature is enabled.
//!
//! The distribution identity is measured against a real shipped binary supplied
//! as the first argument, because the benchmark's own executable is not the
//! hundreds-of-MiB image a real process hashes. Every other phase runs in
//! process.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf --bench compose_breakdown --features bench-support -- <aiperf-binary>
//! ```
//!
//! One JSON line is printed with `cold` and `warm` maps from sub-phase name to
//! `{"nanoseconds":..,"allocation_count":..,"allocated_bytes":..}`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver;
use aiperf_engine::runtime::application::Application;
use aiperf_engine::runtime::coordinator::bench_phases;
use aiperf_engine::runtime::extensions::{AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory};
use aiperf_results::report::io::distribution_identity::{
    ExecutableImageSource, distribution_id_from_source,
};
use aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver;
use aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver;

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Process-global counting allocator for the measured interval.
#[global_allocator]
static ALLOCATOR: counting_allocator::CountingAllocator = counting_allocator::CountingAllocator;

/// Timed iterations after warmup, unless `AIPERF_BENCH_ITERATIONS` overrides.
const DEFAULT_ITERATIONS: u32 = 11;
/// Warmup passes, so first-touch page faults and lazily built tables are warm.
const WARMUP_PASSES: u32 = 2;

fn main() {
    let mut image_path: Option<PathBuf> = None;
    for argument in std::env::args().skip(1) {
        if argument == "--bench" {
            continue;
        }
        assert!(
            image_path.is_none(),
            "compose_breakdown takes a single aiperf binary path"
        );
        image_path = Some(PathBuf::from(argument));
    }
    let image_path = image_path.expect("usage: compose_breakdown <aiperf-binary>");
    assert!(
        image_path.is_file(),
        "image path is not a file: {}",
        image_path.display()
    );

    let iterations = std::env::var("AIPERF_BENCH_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(DEFAULT_ITERATIONS);
    assert!(iterations > 0, "iteration count must be positive");

    bench_phases::set_alloc_reader(|| {
        let reading = counting_allocator::read();
        (reading.allocation_count, reading.allocated_bytes)
    });

    // The cold pass is the first composition in this process: it pays every
    // lazily built table and first-touch page fault a real invocation pays.
    let cold = measure_once(&image_path);
    for _ in 0..WARMUP_PASSES {
        let _ = measure_once(&image_path);
    }

    let capacity = usize::try_from(iterations).expect("iteration count fits in usize");
    let mut warm: BTreeMap<&'static str, Vec<SubPhase>> = BTreeMap::new();
    let mut warm_totals = Vec::with_capacity(capacity);
    for _ in 0..iterations {
        let pass = measure_once(&image_path);
        warm_totals.push(pass.total_nanoseconds);
        for (name, sample) in pass.phases {
            warm.entry(name).or_default().push(sample);
        }
    }

    let cold_json = sub_phase_json(&cold.phases);
    let warm_json: Vec<String> = warm
        .iter_mut()
        .map(|(name, samples)| {
            let nanoseconds =
                median_u128(&mut samples.iter().map(|s| s.nanoseconds).collect::<Vec<_>>());
            let allocation_count = median_u64(
                &mut samples
                    .iter()
                    .map(|s| s.allocation_count)
                    .collect::<Vec<_>>(),
            );
            let allocated_bytes = median_u64(
                &mut samples
                    .iter()
                    .map(|s| s.allocated_bytes)
                    .collect::<Vec<_>>(),
            );
            format!(
                "\"{name}\":{{\"nanoseconds\":{nanoseconds},\
                 \"allocation_count\":{allocation_count},\
                 \"allocated_bytes\":{allocated_bytes}}}"
            )
        })
        .collect();

    println!(
        "{{\"iterations\":{iterations},\"image_bytes\":{},\
         \"cold_total_nanoseconds\":{},\"cold_phases\":{{{}}},\
         \"warm_total_nanoseconds\":{},\"warm_phases\":{{{}}}}}",
        std::fs::metadata(&image_path)
            .expect("image metadata")
            .len(),
        cold.total_nanoseconds,
        cold_json.join(","),
        median_u128(&mut warm_totals),
        warm_json.join(","),
    );
}

/// One sub-phase's elapsed time and allocation delta.
#[derive(Clone, Copy)]
struct SubPhase {
    nanoseconds: u128,
    allocation_count: u64,
    allocated_bytes: u64,
}

/// One complete composition pass.
struct Pass {
    total_nanoseconds: u128,
    phases: Vec<(&'static str, SubPhase)>,
}

/// Open the supplied image path as the executable-image source.
struct PathImageSource<'a>(&'a Path);

impl ExecutableImageSource for PathImageSource<'_> {
    fn open_image(&self) -> std::io::Result<File> {
        File::open(self.0)
    }
}

/// Run composition once, recording every sub-phase.
fn measure_once(image_path: &Path) -> Pass {
    bench_phases::reset();
    let started = Instant::now();

    let distribution_id = bench_phases::record_wall("compose.distribution_id", || {
        distribution_id_from_source(&PathImageSource(image_path)).expect("hash runner image")
    });
    bench_phases::record_wall("compose.endpoint_policy", || {
        aiperf_core::endpoints::capture_endpoint_policy().expect("capture endpoint policy")
    });
    let stock = bench_phases::record_wall("compose.registry_stock", || {
        BuiltinAIPerfRegistryFactory
            .build()
            .expect("build stock registry")
    });
    bench_phases::record_wall("compose.registry_option_inventory", || {
        stock
            .option_inventory()
            .expect("derive registry option inventory")
    });
    drop(stock);
    let application = bench_phases::record_wall("compose.application_new", || {
        Application::new(
            distribution_id,
            &aiperf::host::accuracy_native::NativeAIPerfRegistryFactory,
            aiperf_engine::runtime::execution_factories::native_execution_factories(),
            Arc::new(BuiltinRunnerGraphInputAdapterResolver::new()),
            Arc::new(BuiltinRunnerDatasetInputAdapterResolver::new()),
            Arc::new(BuiltinRunnerSidecarInputAdapterResolver::new()),
        )
        .expect("compose stock application")
    });
    let catalog = bench_phases::record_wall("compose.catalog", || application.catalog());
    bench_phases::record_wall("compose.catalog_serialize", || {
        serde_json::to_vec(&catalog).expect("serialize catalog")
    });

    let total_nanoseconds = started.elapsed().as_nanos();
    let phases = bench_phases::take();
    Pass {
        total_nanoseconds,
        phases: phases
            .into_iter()
            .map(|(name, nanoseconds, allocation_count, allocated_bytes)| {
                (
                    name,
                    SubPhase {
                        nanoseconds,
                        allocation_count,
                        allocated_bytes,
                    },
                )
            })
            .collect(),
    }
}

fn sub_phase_json(phases: &[(&'static str, SubPhase)]) -> Vec<String> {
    phases
        .iter()
        .map(|(name, sample)| {
            format!(
                "\"{name}\":{{\"nanoseconds\":{},\"allocation_count\":{},\
                 \"allocated_bytes\":{}}}",
                sample.nanoseconds, sample.allocation_count, sample.allocated_bytes
            )
        })
        .collect()
}

fn median_u128(values: &mut [u128]) -> u128 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn median_u64(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}
