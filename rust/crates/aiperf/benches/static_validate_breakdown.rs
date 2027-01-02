// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sub-phase breakdown of the CLI child's static-admission interval.
//!
//! The CLI-boundary receipt (`cli_dataset_load`) reports `static_validate` as
//! one number. This benchmark attributes that number to the individual checks
//! `Coordinator::validate_run_static` runs, using the bench-only
//! `aiperf_engine::runtime::coordinator::bench_phases` log the production path records
//! into when the `bench-support` feature is enabled.
//!
//! The first pass is reported separately: it is the cold admission a real
//! `aiperf profile` invocation pays exactly once.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf --bench static_validate_breakdown --features bench-support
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
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use aiperf_core::protocol::runner_v2::{RunRequestV2, decode_run_request_v2};
use aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver;
use aiperf_engine::runtime::application::Application;
use aiperf_engine::runtime::coordinator::bench_phases;
use aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver;
use aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver;
use aiperf_workloads::static_validation::RunRole;
use serde_json::json;

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Process-global counting allocator for the measured interval.
#[global_allocator]
static ALLOCATOR: counting_allocator::CountingAllocator = counting_allocator::CountingAllocator;

/// Rows in the row-oriented fixture, matching the CLI-boundary receipt.
const ROWS: usize = 300;
/// Approximate literal prompt size per record, in bytes.
const PROMPT_BYTES: usize = 512;
/// Timed iterations after warmup, unless `AIPERF_BENCH_ITERATIONS` overrides.
const DEFAULT_ITERATIONS: u32 = 15;
/// Warmup passes, so first-touch page faults and lazily built tables are warm.
const WARMUP_PASSES: u32 = 3;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(
            argument, "--bench",
            "unknown static_validate_breakdown argument"
        );
    }
    let iterations = std::env::var("AIPERF_BENCH_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(DEFAULT_ITERATIONS);
    assert!(iterations > 0, "iteration count must be positive");

    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let fixture = write_jsonl(directory.path(), "single_turn.jsonl", &single_turn_rows());
    let artifact_directory = directory.path().join("artifacts");
    let argv = profile_argv(&fixture, &artifact_directory);

    let plan = aiperf::profile::bench_support::compile(&argv).expect("compile profile");
    let request = aiperf::profile::bench_support::prepare(plan).expect("prepare plan");
    let encoded = serde_json::to_vec(&request).expect("encode request");
    let decoded: RunRequestV2 = decode_run_request_v2(&encoded).expect("decode request");
    let application = compose_application();

    counting_allocator::start();

    // The cold pass is the first admission in this process: it pays every
    // lazily built table and first-touch page fault a real invocation pays.
    let cold = measure_once(&application, &decoded);
    for _ in 0..WARMUP_PASSES {
        let _ = measure_once(&application, &decoded);
    }

    let capacity = usize::try_from(iterations).expect("iteration count fits in usize");
    let mut warm: BTreeMap<&'static str, Vec<SubPhase>> = BTreeMap::new();
    let mut warm_totals = Vec::with_capacity(capacity);
    let mut warm_allocation_counts = Vec::with_capacity(capacity);
    let mut warm_allocated_bytes = Vec::with_capacity(capacity);
    for _ in 0..iterations {
        let pass = measure_once(&application, &decoded);
        assert_eq!(
            pass.checksum, cold.checksum,
            "validated run content drifted between passes"
        );
        warm_totals.push(pass.total_nanoseconds);
        warm_allocation_counts.push(pass.total_allocation_count);
        warm_allocated_bytes.push(pass.total_allocated_bytes);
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
        "{{\"arm\":\"single_turn\",\"iterations\":{iterations},\
         \"cold_total_nanoseconds\":{},\"cold_allocation_count\":{},\
         \"cold_allocated_bytes\":{},\"cold_phases\":{{{}}},\
         \"warm_total_nanoseconds\":{},\"warm_allocation_count\":{},\
         \"warm_allocated_bytes\":{},\"warm_phases\":{{{}}},\
         \"rows\":{ROWS},\"checksum\":{}}}",
        cold.total_nanoseconds,
        cold.total_allocation_count,
        cold.total_allocated_bytes,
        cold_json.join(","),
        median_u128(&mut warm_totals),
        median_u64(&mut warm_allocation_counts),
        median_u64(&mut warm_allocated_bytes),
        warm_json.join(","),
        cold.checksum,
    );
}

/// One sub-phase's elapsed time and allocation delta.
#[derive(Clone, Copy)]
struct SubPhase {
    nanoseconds: u128,
    allocation_count: u64,
    allocated_bytes: u64,
}

/// One complete `validate_run_static` pass.
struct Pass {
    total_nanoseconds: u128,
    total_allocation_count: u64,
    total_allocated_bytes: u64,
    phases: Vec<(&'static str, SubPhase)>,
    checksum: u64,
}

/// Run static admission once, recording every sub-phase.
fn measure_once(application: &Application, request: &RunRequestV2) -> Pass {
    bench_phases::set_alloc_reader(|| {
        let reading = counting_allocator::read();
        (reading.allocation_count, reading.allocated_bytes)
    });
    bench_phases::reset();
    let before = counting_allocator::read();
    let started = Instant::now();
    application
        .validate_run_static(&request.run, RunRole::InitialPython)
        .expect("static validation");
    let total_nanoseconds = started.elapsed().as_nanos();
    let delta = counting_allocator::delta(before, counting_allocator::read());
    let phases = bench_phases::take();
    let checksum = run_checksum(request);
    Pass {
        total_nanoseconds,
        total_allocation_count: delta.allocation_count,
        total_allocated_bytes: delta.allocated_bytes,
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
        checksum,
    }
}

/// Stable fold over the validated run's authored identity and config.
///
/// Static admission must not mutate the run, so folding the decoded request
/// after validation is a cross-leg content identity for the validation input.
fn run_checksum(request: &RunRequestV2) -> u64 {
    let bytes = serde_json::to_vec(&request.run).expect("re-encode validated run");
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
    }
    hash
}

fn sub_phase_json(phases: &[(&'static str, SubPhase)]) -> Vec<String> {
    phases
        .iter()
        .map(|(name, sample)| {
            format!(
                "\"{name}\":{{\"nanoseconds\":{},\
                 \"allocation_count\":{},\"allocated_bytes\":{}}}",
                sample.nanoseconds, sample.allocation_count, sample.allocated_bytes
            )
        })
        .collect()
}

/// Compose the same application the `--execute-v2` child composes.
fn compose_application() -> Application {
    Application::new(
        "blake3:0000000000000000000000000000000000000000000000000000000000000000",
        &aiperf::host::accuracy_native::NativeAIPerfRegistryFactory,
        aiperf_engine::runtime::execution_factories::native_execution_factories(),
        Arc::new(BuiltinRunnerGraphInputAdapterResolver::new()),
        Arc::new(BuiltinRunnerDatasetInputAdapterResolver::new()),
        Arc::new(BuiltinRunnerSidecarInputAdapterResolver::new()),
    )
    .expect("compose stock application")
}

/// The argv a user would author for a single-turn file dataset, minus the
/// leading `profile` token.
fn profile_argv(fixture: &Path, artifact_directory: &Path) -> Vec<String> {
    [
        "--model",
        "openai/gpt-oss-120b",
        "--endpoint-type",
        "chat",
        "--streaming",
        "--tokenizer",
        "cl100k_base",
        "--output-tokens-mean",
        "4",
        "--output-tokens-stddev",
        "0",
        "--input-file",
        fixture.to_str().expect("fixture path is UTF-8"),
        "--custom-dataset-type",
        "single_turn",
        "--num-conversations",
        "30",
        "--concurrency",
        "1",
        "--random-seed",
        "24184",
        "--dry-run",
        "--artifact-dir",
        artifact_directory.to_str().expect("artifact path is UTF-8"),
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

fn median_u64(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn median_u128(values: &mut [u128]) -> u128 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn filler(index: usize) -> String {
    let mut text = format!("row {index:04} ");
    while text.len() < PROMPT_BYTES {
        text.push_str(
            "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor ",
        );
    }
    text
}

fn write_jsonl(directory: &Path, name: &str, rows: &[String]) -> PathBuf {
    let mut bytes = String::new();
    for row in rows {
        bytes.push_str(row);
        bytes.push('\n');
    }
    let path = directory.join(name);
    std::fs::write(&path, bytes).expect("fixture file");
    path
}

fn single_turn_rows() -> Vec<String> {
    (0..ROWS)
        .map(|index| {
            json!({
                "session_id": format!("session-{}", index / 10),
                "text": filler(index),
                "output_length": 64 + (index % 32),
                "timestamp": index as f64 * 1.5,
            })
            .to_string()
        })
        .collect()
}
