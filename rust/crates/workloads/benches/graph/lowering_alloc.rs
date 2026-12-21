// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-load receipt for the graph lowering entry point.
//!
//! Measures the real public path a `dag_jsonl` run takes from an authored
//! source to the executable work product: `compile_dag_jsonl_input` in full,
//! including source parsing, per-turn token counting, message interning,
//! catalog construction, graph lowering, and bundle assembly. No internal
//! helper is measured and no per-stage counter is reported, because a stage
//! receipt collapses when the whole load is measured.
//!
//! Both instruments are reported for every iteration: heap allocation
//! count/bytes (deterministic, thread-local probe) and elapsed wall-clock
//! nanoseconds. The bench prints one JSON line per run so a driver can
//! interleave baseline and optimized executables and take a median across
//! runs; a single shot is inadmissible on this shared machine.
//!
//! A content checksum over the produced bundle is printed and asserted stable
//! across the internal iterations, so a faster run cannot be a different run.
//!
//! This arm selects no `PromptCorpus`: it lowers an authored `dag_jsonl`
//! document and pays per-turn token counting on that authored text. It is the
//! authored-DAG arm, not a recorded-format arm, so its content-preparation cost
//! is not comparable to the corpus-driven recorded loaders.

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
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe;
use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::graph_input_config::GraphInputConfig;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::dag_source::{DagJsonlProgram, load_dag_jsonl_program};
use aiperf_workloads::graph::input::compile_dag_jsonl_input;
use bytes::Bytes;
use serde_json::json;

#[path = "support/program_checksum.rs"]
mod program_checksum;
use program_checksum::{bundle_checksum, program_checksum};

/// Routes every allocation through the host probe so the measured interval
/// sees exactly the allocations the lowering path makes.
struct CountingSystem;

unsafe impl GlobalAlloc for CountingSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            allocation_probe::record_allocation(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            allocation_probe::record_allocation(layout.size());
        }
        pointer
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let replacement = unsafe { System.realloc(pointer, layout, size) };
        if !replacement.is_null() {
            allocation_probe::record_allocation(size);
        }
        replacement
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingSystem = CountingSystem;

/// Root conversations in the fixture.
const ROOTS: usize = 120;
/// Turns per root conversation.
const ROOT_TURNS: usize = 8;
/// Turns in each branch child conversation.
const CHILD_TURNS: usize = 3;
/// Internal iterations per process run; the driver repeats the run itself.
const ITERATIONS: usize = 5;
/// Unmeasured warmup loads so the first measured iteration is not a cold run.
const WARMUP_ITERATIONS: usize = 3;

fn user_turn(root: usize, turn: usize) -> serde_json::Value {
    json!({
        "messages": [{
            "role": "user",
            "content": format!(
                "Turn {turn}: continue the analysis of case {root} with {turn} observations, \
                 a short rationale, and the next action to take."
            ),
        }],
        "delay": 10.0,
        "model": "meta/llama-3.1-8b-instruct",
        "max_tokens": 128,
    })
}

fn child_turn(child: &str, turn: usize) -> serde_json::Value {
    json!({
        "messages": [{
            "role": "user",
            "content": format!("Child {child} turn {turn}: expand on the branch with detail."),
        }],
        "delay": 5.0,
    })
}

/// A realistic multi-root authored DAG: every root carries a background FORK at
/// turn 2 and a two-child SPAWN at turn 4 that the root joins at turn 6, so the
/// fixture traverses fork lineage, spawn lineage, join prerequisites, and both
/// entry-edge shapes rather than a single linear chain.
fn fixture() -> Bytes {
    let mut conversations = Vec::with_capacity(ROOTS * 4);
    for root in 0..ROOTS {
        let root_id = format!("root-{root:04}");
        let fork_child = format!("{root_id}-fork");
        let spawn_a = format!("{root_id}-spawn-a");
        let spawn_b = format!("{root_id}-spawn-b");

        let mut turns = Vec::with_capacity(ROOT_TURNS);
        for turn in 0..ROOT_TURNS {
            let mut value = user_turn(root, turn);
            if turn == 0 {
                value["messages"] = json!([
                    {"role": "system", "content": format!("You are the agent for case {root}.")},
                    {"role": "user", "content": format!("Begin case {root}.")},
                ]);
            }
            if turn == 2 {
                value["forks"] = json!([{"child": fork_child, "background": true}]);
            }
            if turn == 4 {
                value["spawns"] = json!([{"children": [spawn_a, spawn_b], "join_at": 6}]);
            }
            turns.push(value);
        }
        conversations.push(json!({"session_id": root_id, "turns": turns}));

        for child in [&fork_child, &spawn_a, &spawn_b] {
            let turns = (0..CHILD_TURNS)
                .map(|turn| child_turn(child, turn))
                .collect::<Vec<_>>();
            conversations.push(json!({"session_id": child, "turns": turns}));
        }
    }
    // A real `dag_jsonl` source is JSONL: one authored conversation per line.
    let mut document = Vec::new();
    for conversation in conversations {
        serde_json::to_writer(&mut document, &conversation).expect("fixture row serializes");
        document.push(b'\n');
    }
    Bytes::from(document)
}

/// Which measured region this run times.
///
/// `compile` is the accepted whole-load form (`compile_dag_jsonl_input ->
/// bundle`). `load` times the named sub-phase
/// (`load_dag_jsonl_program -> DagJsonlProgram`), so a phase receipt and a
/// whole-load receipt can be taken from the same binary pair.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Compile,
    Load,
}

fn phase() -> Phase {
    match std::env::var("AIPERF_GRAPH_BENCH_PHASE").as_deref() {
        Ok("load") => Phase::Load,
        Ok("compile") | Err(_) => Phase::Compile,
        Ok(other) => panic!("AIPERF_GRAPH_BENCH_PHASE must be compile or load, got {other:?}"),
    }
}

/// The work product of one measured run, held past the timer so the content
/// checksum is computed outside the measured region.
enum WorkProduct {
    Compile(aiperf_core::model::graph::input::GraphInputBundle),
    Load(DagJsonlProgram),
}

#[derive(Clone, Copy)]
struct Sample {
    elapsed_ns: u128,
    allocations: u64,
    bytes: u64,
    checksum: u64,
    roots: usize,
    nodes: usize,
}

/// Effective CPU count this run may use.
///
/// Reads the cgroup v2 quota instead of `nproc`: a quota-limited pod reports
/// far fewer effective CPUs than it has logical ones, and corpus fan-out is
/// bound by the effective count.
fn effective_cpus() -> u64 {
    if let Ok(quota) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max") {
        let mut fields = quota.split_whitespace();
        let max = fields.next().unwrap_or("max");
        // A zero period is malformed; filtering it here keeps the quota
        // interpretation a single expression rather than a nested condition.
        let period = fields
            .next()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|period| *period > 0);
        if let (Ok(quota), Some(period)) = (max.parse::<u64>(), period) {
            return quota.div_ceil(period);
        }
    }
    std::thread::available_parallelism()
        .map(|count| count.get() as u64)
        .unwrap_or(1)
}

fn median(mut values: Vec<u128>) -> u128 {
    values.sort_unstable();
    values[values.len() / 2]
}

/// Override a bench loop bound for cold/warm measurement.
fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a positive integer")),
        Err(_) => default,
    }
}

/// The authored source this run lowers.
///
/// `AIPERF_GRAPH_BENCH_SOURCE` names a `dag_jsonl` corpus file, so a driver can
/// scale the load past the built-in fixture and hand both legs byte-identical
/// input. Without it the built-in fixture is used, keeping the default arm
/// unchanged.
fn authored_source() -> Bytes {
    match std::env::var("AIPERF_GRAPH_BENCH_SOURCE") {
        Ok(path) => Bytes::from(
            std::fs::read(&path).unwrap_or_else(|error| panic!("{path} must read: {error}")),
        ),
        Err(_) => fixture(),
    }
}

fn main() {
    let warmup = env_usize("AIPERF_GRAPH_BENCH_WARMUP", WARMUP_ITERATIONS);
    let iterations = env_usize("AIPERF_GRAPH_BENCH_ITERATIONS", ITERATIONS);
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown experiment argument");
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");
    let tokenizer = TiktokenTokenizer::builtin();
    let source = authored_source();
    let source_bytes = source.len();
    let phase = phase();

    // Input construction is not part of the load: the measured region is
    // exactly the public entry-point call, bytes in and work product out.
    for _ in 0..warmup {
        let config = GraphInputConfig {
            load: LoadConfig::new(DatasetSource::Bytes(source.clone())),
            root_limit: None,
        };
        match phase {
            Phase::Compile => drop(
                runtime
                    .block_on(compile_dag_jsonl_input(config, &tokenizer))
                    .expect("fixture lowers"),
            ),
            Phase::Load => drop(
                runtime
                    .block_on(load_dag_jsonl_program(&config.load))
                    .expect("fixture validates"),
            ),
        }
    }

    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let config = GraphInputConfig {
            load: LoadConfig::new(DatasetSource::Bytes(source.clone())),
            root_limit: None,
        };
        let probe = AllocationProbe::start();
        let started = Instant::now();
        let product = match phase {
            Phase::Compile => WorkProduct::Compile(
                runtime
                    .block_on(compile_dag_jsonl_input(config, &tokenizer))
                    .expect("fixture lowers"),
            ),
            Phase::Load => WorkProduct::Load(
                runtime
                    .block_on(load_dag_jsonl_program(&config.load))
                    .expect("fixture validates"),
            ),
        };
        let elapsed_ns = started.elapsed().as_nanos();
        let allocation = probe.finish();
        // Content identity is computed outside the measured region, matching the
        // accepted whole-load form: the checksum serializes the work product and
        // is not part of the load.
        let (checksum, roots, nodes) = match &product {
            WorkProduct::Compile(bundle) => (
                bundle_checksum(black_box(bundle)),
                bundle.metadata.root_count,
                bundle.metadata.node_count,
            ),
            WorkProduct::Load(program) => {
                let turns = program
                    .conversations
                    .iter()
                    .map(|conversation| conversation.turns.len())
                    .sum();
                (
                    program_checksum(black_box(program)),
                    program.conversations.len(),
                    turns,
                )
            }
        };
        drop(product);
        samples.push(Sample {
            elapsed_ns,
            allocations: allocation.allocation_count,
            bytes: allocation.allocated_bytes,
            checksum,
            roots,
            nodes,
        });
    }

    let checksum = samples[0].checksum;
    assert!(
        samples.iter().all(|sample| sample.checksum == checksum),
        "iterations must produce the same work product"
    );
    let elapsed = median(samples.iter().map(|sample| sample.elapsed_ns).collect());
    let allocations = median(samples.iter().map(|s| s.allocations as u128).collect());
    let bytes = median(samples.iter().map(|s| s.bytes as u128).collect());
    let roots = samples[0].roots;
    let nodes = samples[0].nodes;
    let effective_cpus = effective_cpus();
    let phase_name = match phase {
        Phase::Compile => "compile",
        Phase::Load => "load",
    };
    eprintln!(
        "{{\"scenario\":\"dag_jsonl_lowering\",\"phase\":\"{phase_name}\",\"roots\":{roots},\
         \"nodes\":{nodes},\"iterations\":{iterations},\"elapsed_ns_median\":{elapsed},\
         \"allocations_median\":{allocations},\"bytes_median\":{bytes},\
         \"source_bytes\":{source_bytes},\"effective_cpus\":{effective_cpus},\
         \"checksum\":\"{checksum:016x}\"}}"
    );
}
