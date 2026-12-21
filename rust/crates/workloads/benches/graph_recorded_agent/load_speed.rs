// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Recorded-agent load calibration: `cargo bench -p aiperf-workloads --bench graph_recorded_agent_load_speed`.
//!
//! The bench drives the crate's whole bytes-to-graph load — strict discovery
//! and validation of the recording bytes, then lowering into the executable
//! [`GraphInputBundle`], which is the same pair of calls the product adapter
//! makes — and prints a single machine-readable JSON line describing one whole
//! load: the median allocation count, allocated bytes, and wall time, plus the
//! node count and a content checksum.
//!
//! Allocation counts are the primary instrument: wall-clock alone cannot
//! separate a real change from machine drift.
//!
//! Every graph load-speed arm uses the process-global allocation probe and takes
//! elapsed time in a separate, probe-free pass: content preparation can fan out
//! over rayon, so a thread-local interval would miss worker allocations, while
//! an active probe would serialize the counters and inflate wall time. The
//! receipt's `allocation_count` comes from a counted load and `nanoseconds` from
//! an uncounted load of the same fixture. A cold receipt runs the two passes in
//! two fresh processes (`AIPERF_GRAPH_BENCH_ALLOC_FIRST=1` selects the allocation
//! order), so both instruments sample the first load; a warm receipt runs both
//! passes in one process, where both are steady-state.
//!
//! This arm does not select a [`PromptCorpus`](aiperf_workloads::graph::recorded_trace::PromptCorpus):
//! its content is the authored recording text, resolved through the builtin
//! replay profile. Its load therefore tokenizes the fixture's own messages
//! rather than a shared synthetic corpus, which is a content-preparation cost
//! the corpus-driven arms do not have in the same form. Cross-arm comparisons
//! must account for that difference.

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
use std::path::PathBuf;
use std::time::Instant;

use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_workloads::graph::recorded_agent::{
    BuiltinReplayRequestProfileResolver, discover_recorded_agent_recording_bytes,
    lower_recorded_agent_corpus,
};
use serde_json::{Value, json};

#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Agent turns in the fixture. Each turn contributes one LLM node, one tool
/// node, and two static edges, so the loaded graph carries several hundred
/// nodes and edges.
const TURNS: usize = 256;
/// Retained conversation length per request, matching a context-truncated
/// agent transcript.
const HISTORY_CAP: usize = 20;
/// Measured iterations. Each iteration is one complete bytes-to-graph load.
const DEFAULT_ITERATIONS: u64 = 10;
/// Unmeasured iterations that warm caches and the allocator.
const WARMUP_ITERATIONS: u64 = 2;

/// Override a bench loop bound for cold/warm measurement.
fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a positive integer")),
        Err(_) => default,
    }
}

/// Whether an on/off environment flag is set.
fn env_flag(name: &str) -> bool {
    match std::env::var_os(name) {
        Some(value) => {
            let value = value.as_encoded_bytes();
            let value = value.trim_ascii();
            value.eq_ignore_ascii_case(b"1")
                || value.eq_ignore_ascii_case(b"true")
                || value.eq_ignore_ascii_case(b"yes")
                || value.eq_ignore_ascii_case(b"on")
        }
        None => false,
    }
}

/// The two measured passes.
#[derive(Clone, Copy)]
enum BenchPass {
    Elapsed,
    Alloc,
}

/// Measured passes in execution order.
///
/// A process-global probe may not stay active while a load is timed, so a
/// receipt takes its two instruments from two passes. A cold receipt must
/// sample each instrument from the first load of a fresh process, so the cold
/// protocol runs the bench twice: `AIPERF_GRAPH_BENCH_ALLOC_FIRST=1` puts the
/// allocation pass first, and the default order puts the elapsed pass first.
/// Warm receipts use the default order; both passes are then steady-state.
fn bench_passes(alloc_first: bool) -> [BenchPass; 2] {
    if alloc_first {
        [BenchPass::Alloc, BenchPass::Elapsed]
    } else {
        [BenchPass::Elapsed, BenchPass::Alloc]
    }
}

fn main() {
    let warmup = env_usize("AIPERF_GRAPH_BENCH_WARMUP", WARMUP_ITERATIONS as usize);
    let iterations = env_usize("AIPERF_GRAPH_BENCH_ITERATIONS", parse_iterations());
    let recording = fixture();
    let fixture_bytes = recording.len();
    for _ in 0..warmup {
        black_box(load(recording.to_vec()));
    }

    let mut allocation_counts = Vec::with_capacity(iterations);
    let mut allocated_bytes = Vec::with_capacity(iterations);
    let mut elapsed_nanos = Vec::with_capacity(iterations);
    let mut expected_nodes: Option<u64> = None;
    let mut expected_checksum = None;

    // Both instruments always run; only their order changes. See
    // `bench_passes`: the cold protocol runs this bench twice so each
    // instrument samples the first load of a fresh process.
    let alloc_first = env_flag("AIPERF_GRAPH_BENCH_ALLOC_FIRST");
    // Load ordinal (1-based) of the first load each instrument samples. A cold
    // default-order receipt therefore reports `allocation_load: 2`, which is
    // why the cold protocol runs the allocation order in a fresh process.
    let allocation_load = warmup + if alloc_first { 0 } else { iterations } + 1;
    let elapsed_load = warmup + if alloc_first { iterations } else { 0 } + 1;
    for pass in bench_passes(alloc_first) {
        match pass {
            BenchPass::Elapsed => {
                // Elapsed pass: no probe is active, so the process-global
                // counters are untouched and cross-worker counter updates cannot
                // distort wall time.
                for _ in 0..iterations {
                    // Owning the source bytes is input construction, not load;
                    // the measured region is the crate's discovery-plus-lowering
                    // call with that input.
                    let source = recording.to_vec();
                    let start = Instant::now();
                    let bundle = black_box(load(source));
                    let elapsed = start.elapsed();

                    // The checksum is observed outside the measured interval so
                    // its own allocations and hashing never enter the counters.
                    let nodes = bundle.metadata.node_count as u64;
                    assert_eq!(
                        *expected_nodes.get_or_insert(nodes),
                        nodes,
                        "the loaded graph must be identical on every iteration"
                    );
                    let observed = checksum(&bundle);
                    assert_eq!(
                        *expected_checksum.get_or_insert(observed),
                        observed,
                        "the loaded graph must be identical on every iteration"
                    );
                    elapsed_nanos
                        .push(u64::try_from(elapsed.as_nanos()).expect("iteration fits u64"));
                }
            }
            BenchPass::Alloc => {
                // Allocation pass: the same load, counted. Its wall-clock is not
                // reported. The probe is process-global so allocations made on
                // rayon workers during content preparation are included.
                for _ in 0..iterations {
                    let source = recording.to_vec();
                    let probe =
                        aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe::start(
                        );
                    let bundle = black_box(load(source));
                    let sample = probe.finish();
                    let nodes = bundle.metadata.node_count as u64;
                    assert_eq!(
                        *expected_nodes.get_or_insert(nodes),
                        nodes,
                        "the loaded graph must be identical on every iteration"
                    );
                    allocation_counts.push(sample.allocation_count);
                    allocated_bytes.push(sample.allocated_bytes);
                }
            }
        }
    }
    let nodes = expected_nodes.expect("at least one measured iteration");

    assert!(
        nodes > 0,
        "the fixture recording must load at least one node"
    );
    let allocation_count = median(&mut allocation_counts);
    let allocated_bytes = median(&mut allocated_bytes);
    let nanoseconds = median(&mut elapsed_nanos);
    println!(
        "{{\"format\":\"recorded-agent\",\"iterations\":{iterations},\"allocation_load\":{allocation_load},\"elapsed_load\":{elapsed_load},\
         \"allocation_count\":{allocation_count},\"allocated_bytes\":{allocated_bytes},\
         \"nanoseconds\":{nanoseconds},\"ns_per_node\":{:.3},\
         \"nodes\":{nodes},\"fixture_bytes\":{fixture_bytes},\
         \"effective_cpus\":{effective_cpus},\"checksum\":{}}}",
        nanoseconds as f64 / nodes as f64,
        expected_checksum.unwrap_or(0),
        fixture_bytes = fixture_bytes,
        effective_cpus = effective_cpus(),
    );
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

/// Median of one measured quantity across the measured iterations.
fn median(values: &mut [u64]) -> u64 {
    assert!(!values.is_empty(), "at least one measured iteration");
    values.sort_unstable();
    values[values.len() / 2]
}

fn parse_iterations() -> usize {
    let mut iterations = DEFAULT_ITERATIONS as usize;
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--bench" => {}
            "--iterations" => {
                iterations = arguments
                    .next()
                    .expect("--iterations needs a value")
                    .parse()
                    .expect("--iterations must be a positive integer");
            }
            other => panic!("unknown calibration argument {other:?}"),
        }
    }
    assert!(iterations > 0, "iterations must be positive");
    iterations
}

/// Load one recording from bytes into the executable graph bundle.
fn load(recording: Vec<u8>) -> GraphInputBundle {
    let corpus =
        discover_recorded_agent_recording_bytes(PathBuf::from("bench-recording.json"), recording)
            .expect("bench recording validates");
    let resolver = BuiltinReplayRequestProfileResolver::new(true, 32_768, true, true, true, false)
        .expect("bench replay profile resolves");
    let mut store = LayeredSegmentBuilder::new();
    lower_recorded_agent_corpus(&corpus, &resolver, &mut store).expect("bench recording lowers")
}

/// Content-sensitive digest of the loaded graph and its interned segments.
fn checksum(bundle: &GraphInputBundle) -> u64 {
    let mut hasher = blake3::Hasher::new();
    let programs = serde_json::to_vec(&bundle.programs).expect("lowered programs serialize");
    hasher.update(&programs);
    hasher.update(bundle.metadata.format.as_bytes());
    hasher.update(&bundle.metadata.root_count.to_le_bytes());
    hasher.update(&bundle.metadata.node_count.to_le_bytes());
    for handle in bundle.segments.handles() {
        hasher.update(&handle.raw().to_le_bytes());
        let Some(bytes) = bundle.segments.node(handle).and_then(|view| view.bytes) else {
            continue;
        };
        hasher.update(bundle.segments.bytes(bytes).expect("segment bytes resolve"));
    }
    let digest = hasher.finalize();
    let head: [u8; 8] = digest.as_bytes()[..8]
        .try_into()
        .expect("blake3 digests are 32 bytes");
    u64::from_le_bytes(head)
}

/// One representative Mini-SWE-Agent recording: growing tool-bearing message
/// history, recorded usage, and one executed shell command per turn.
fn fixture() -> Vec<u8> {
    let mut events = Vec::with_capacity(TURNS * 2);
    let mut id = 1_u64;
    let mut timestamp = 1.0_f64;
    for turn in 0..TURNS {
        let tool_call_id = format!("call_{turn}");
        let command = format!("python -m pytest tests/test_module_{turn}.py -q");
        let arguments = json!({ "command": command.clone() }).to_string();
        events.push(json!({
            "id": id,
            "type": "model_call",
            "timestamp": timestamp,
            "duration_ns": 1_500_000_u64,
            "provider_request": {
                "messages": history(turn),
                "tools": tools(),
                "tool_choice": "auto",
                "parallel_tool_calls": false,
                "model": "recorded-agent-model",
                "temperature": 0.7,
                "top_p": 0.8,
                "max_tokens": 4096_u64,
            },
            "response_message": {
                "role": "assistant",
                "content": assistant_content(turn),
                "tool_calls": [{
                    "id": tool_call_id.clone(),
                    "type": "function",
                    "function": { "name": "bash", "arguments": arguments },
                }],
                "extra": {
                    "actions": [{ "command": command.clone(), "tool_call_id": tool_call_id.clone() }],
                    "response": {
                        "id": format!("chatcmpl-{turn}"),
                        "model": "recorded-agent-model",
                        "usage": {
                            "prompt_tokens": 1_000_u64 + turn as u64 * 37,
                            "completion_tokens": 64_u64 + (turn as u64 % 17),
                        },
                    },
                },
            },
        }));
        id += 1;
        timestamp += 1.0;
        events.push(json!({
            "id": id,
            "type": "tool_call",
            "timestamp": timestamp,
            "duration_ns": 4_000_000_u64 + turn as u64 * 1_000,
            "action": { "command": command, "tool_call_id": tool_call_id },
        }));
        id += 1;
        timestamp += 0.5;
    }
    let recording = json!({
        "format": "mini-swe-agent-recording-1.0",
        "metadata": {
            "instance_id": "bench-recorded-agent",
            "benchmark": "swebench",
            "docker_image": "docker.io/swebench/bench.eval.x86_64.bench-recorded-agent:latest",
            "instance": { "instance_id": "bench-recorded-agent", "repo": "bench/repo" },
        },
        "events": events,
    });
    serde_json::to_vec(&recording).expect("bench recording serializes")
}

/// Retained request history for one turn, truncated to [`HISTORY_CAP`] entries.
fn history(turn: usize) -> Vec<Value> {
    let mut messages = Vec::with_capacity(HISTORY_CAP);
    messages.push(json!({ "role": "system", "content": system_content() }));
    let retained = (HISTORY_CAP - 2) / 2;
    for step in turn.saturating_sub(retained)..turn {
        messages.push(json!({ "role": "assistant", "content": assistant_content(step) }));
        messages.push(json!({ "role": "tool", "content": tool_content(step) }));
    }
    messages.push(json!({ "role": "user", "content": user_content(turn) }));
    messages
}

fn tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the task workspace and return its combined output.",
            "parameters": {
                "type": "object",
                "properties": { "command": { "type": "string", "description": "Shell command to execute." } },
                "required": ["command"],
            },
        },
    }])
}

fn system_content() -> String {
    "You are a software engineering agent. Inspect the repository, edit source files, and run the \
     test suite until every failing test passes. Report each command you run and never invent \
     command output."
        .repeat(4)
}

fn assistant_content(step: usize) -> String {
    format!(
        "Step {step}: I will inspect the failing test and the code it exercises before editing. {}",
        "Reading the surrounding implementation to confirm the expected behavior. ".repeat(6)
    )
}

fn tool_content(step: usize) -> String {
    format!(
        "{}::{} PASSED\n{}",
        "tests/test_module",
        step,
        "collected 12 items, 12 passed in 0.42s\n".repeat(8)
    )
}

fn user_content(turn: usize) -> String {
    format!(
        "Continue the task. Turn {turn}. {}",
        "Fix the remaining failing test without changing unrelated behavior. ".repeat(3)
    )
}
