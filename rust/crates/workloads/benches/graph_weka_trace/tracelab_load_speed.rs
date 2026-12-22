// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! TraceLab whole-load calibration:
//! `cargo bench -p aiperf-workloads --bench graph_weka_trace_tracelab_load_speed`.
//!
//! Measures the public TraceLab load path — [`compile_tracelab_trace_input`]
//! from in-memory JSONL bytes to the loaded [`GraphInputBundle`] — and prints
//! one JSON receipt line describing a single whole load: the median allocation
//! count, allocated bytes, and wall time, plus the trace/node counts and a
//! content checksum.
//!
//! This is a separate target from the WEKA `load_speed` bench so the two
//! formats keep independent receipts and the WEKA arm's fixture is untouched.
//!
//! The corpus is generated to a byte target (`AIPERF_TRACELAB_BENCH_BYTES`,
//! default 1 GiB) because the conversion cost is dominated by the per-round
//! hash chains and the per-request rows, not by the trace count: a few-hundred
//! row fixture hides the work a real corpus does. Round shape is tunable
//! (`AIPERF_TRACELAB_BENCH_ROUNDS`, `..._BASE_TOKENS`, `..._STEP_TOKENS`).
//!
//! The instrument is the allocation count; the receipt also reports the median
//! per-iteration elapsed time. The rayon pool is pinned to one worker so the
//! receipt is a pure function of the fixture and the counters reproduce across
//! machines; the allocator counts across threads regardless.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

use std::fmt::Write as _;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::graph::model::ExecutableGraphNode;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::recorded_trace::{PromptCorpus, RecordedTraceInputConfig};
use aiperf_workloads::graph::weka_trace::compile_tracelab_trace_input;
use serde_json::json;

/// Default corpus byte target: the scale a whole-load receipt is stated at.
const DEFAULT_CORPUS_BYTES: usize = 1024 * 1024 * 1024;
/// Default rounds per session.
const DEFAULT_ROUNDS: usize = 64;
/// Default first-round context, in tokens.
const DEFAULT_BASE_TOKENS: u64 = 1_024;
/// Default per-round context growth, in tokens.
const DEFAULT_STEP_TOKENS: u64 = 256;
/// TraceLab's default cache-block size, matching the loader's `block_size`.
/// The converter derives each round's hash chain from `input_tokens_total`
/// divided by this, so it sets the fixture's per-round chain length.
const BLOCK_SIZE: u64 = 64;
/// Model name carried by every request.
const MODEL: &str = "claude-sonnet-4-5-20250929";
const WARMUP_ITERATIONS: u64 = 2;
const MEASURED_ITERATIONS: u64 = 10;

/// Override a bench loop bound or fixture shape from the environment.
fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a positive integer")),
        Err(_) => default,
    }
}

fn main() {
    let warmup = env_usize("AIPERF_TRACELAB_BENCH_WARMUP", WARMUP_ITERATIONS as usize);
    let iterations = env_usize(
        "AIPERF_TRACELAB_BENCH_ITERATIONS",
        MEASURED_ITERATIONS as usize,
    );
    let corpus_bytes = env_usize("AIPERF_TRACELAB_BENCH_BYTES", DEFAULT_CORPUS_BYTES);
    let rounds = env_usize("AIPERF_TRACELAB_BENCH_ROUNDS", DEFAULT_ROUNDS);
    let base_tokens = env_usize(
        "AIPERF_TRACELAB_BENCH_BASE_TOKENS",
        DEFAULT_BASE_TOKENS as usize,
    );
    let step_tokens = env_usize(
        "AIPERF_TRACELAB_BENCH_STEP_TOKENS",
        DEFAULT_STEP_TOKENS as usize,
    );
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }

    // Diagnostic only: with `AIPERF_TRACELAB_BENCH_TRACE` set, install a
    // subscriber so `AIPERF_WEKA_TIMING`'s per-phase debug lines are visible
    // and the receipt can say where the load spends its time. Off by default:
    // a subscriber allocates, and it must never enter a measured interval.
    if std::env::var_os("AIPERF_TRACELAB_BENCH_TRACE").is_some() {
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .init();
    }

    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .expect("install the single-worker rayon pool");

    let fixture = build_fixture(corpus_bytes, rounds, base_tokens as u64, step_tokens as u64);
    // The concrete byte type is inferred from `DatasetSource::Bytes`, so the
    // bench needs no additional dependency edge of its own.
    let source = DatasetSource::Bytes(fixture.into_bytes().into());
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the TraceLab calibration runtime");

    let mut expected_nodes = None;
    for _ in 0..warmup {
        let bundle = compile(&runtime, &source, &tokenizer);
        let nodes = node_count(&bundle);
        assert!(nodes > 0, "fixture lowered to an empty graph");
        expected_nodes = Some(nodes);
    }

    let mut allocation_counts = Vec::with_capacity(iterations);
    let mut allocated_bytes = Vec::with_capacity(iterations);
    let mut elapsed_nanos = Vec::with_capacity(iterations);

    // Elapsed pass: no allocation probe is active, so the sample is not
    // distorted by the allocator's cross-thread counters.
    for _ in 0..iterations {
        let config = calibration_config(&source);
        let start = Instant::now();
        let bundle = runtime
            .block_on(compile_tracelab_trace_input(config, &tokenizer))
            .expect("compile the TraceLab calibration fixture");
        let elapsed = start.elapsed();
        let nodes = node_count(&bundle);
        let expected = *expected_nodes.get_or_insert(nodes);
        assert_eq!(
            nodes, expected,
            "every iteration must load the whole fixture"
        );
        elapsed_nanos.push(u64::try_from(elapsed.as_nanos()).expect("iteration fits u64"));
    }

    let expected_nodes = expected_nodes.expect("at least one measured iteration");

    // Allocation pass: the same load again, this time counted. Its wall-clock is
    // not reported.
    for _ in 0..iterations {
        let config = calibration_config(&source);
        let probe = AllocationProbe::start();
        let bundle = runtime
            .block_on(compile_tracelab_trace_input(config, &tokenizer))
            .expect("compile the TraceLab calibration fixture");
        let sample = probe.finish();
        assert_eq!(
            node_count(&bundle),
            expected_nodes,
            "every counted iteration must load the whole fixture"
        );
        allocation_counts.push(sample.allocation_count);
        allocated_bytes.push(sample.allocated_bytes);
    }

    // Outside the measured interval: the fold itself allocates, and it must not
    // enter the counters it is used to interpret.
    let bundle = compile(&runtime, &source, &tokenizer);
    assert_eq!(
        node_count(&bundle),
        expected_nodes,
        "checksum load must be the whole fixture"
    );
    let checksum = checksum(&bundle);
    let traces = bundle.programs.len();

    let allocation_count = median(&mut allocation_counts);
    let allocated_bytes = median(&mut allocated_bytes);
    let nanoseconds = median(&mut elapsed_nanos);
    println!(
        "{}",
        json!({
            "format": "tracelab",
            "corpus_bytes": corpus_bytes,
            "rounds": rounds,
            "base_tokens": base_tokens,
            "step_tokens": step_tokens,
            "blocks_per_round_max": (base_tokens as u64
                + step_tokens as u64 * (rounds.saturating_sub(1) as u64))
                / BLOCK_SIZE,
            "iterations": iterations,
            "allocation_count": allocation_count,
            "allocated_bytes": allocated_bytes,
            "nanoseconds": nanoseconds,
            "ns_per_node": per_node(nanoseconds, expected_nodes as u64),
            "traces": traces,
            "nodes": expected_nodes,
            "checksum": checksum,
        })
    );
}

/// Median of one measured quantity across the measured iterations.
fn median(values: &mut [u64]) -> u64 {
    assert!(!values.is_empty(), "at least one measured iteration");
    values.sort_unstable();
    values[values.len() / 2]
}

/// Compile the fixture through the public TraceLab load path.
fn compile(
    runtime: &tokio::runtime::Runtime,
    source: &DatasetSource,
    tokenizer: &TiktokenTokenizer,
) -> GraphInputBundle {
    runtime
        .block_on(compile_tracelab_trace_input(
            calibration_config(source),
            tokenizer,
        ))
        .expect("compile the TraceLab calibration fixture")
}

/// Production-shaped replay policy for the fixture corpus.
fn calibration_config(source: &DatasetSource) -> RecordedTraceInputConfig {
    RecordedTraceInputConfig {
        load: LoadConfig::new(source.clone()),
        root_limit: None,
        max_context_length: None,
        max_osl: None,
        idle_gap_cap_seconds: None,
        prompt_corpus: PromptCorpus::Coding,
        content_root_seed: 1234,
        window_size: None,
        suppress_preparation_timing: false,
        weka_nested_timestamp_basis: None,
    }
}

/// Four-decimal per-node ratio, so the receipt reads the same on every run.
fn per_node(total: u64, nodes: u64) -> f64 {
    let ratio = total as f64 / nodes as f64;
    (ratio * 10_000.0).round() / 10_000.0
}

/// Total executable nodes across every loaded trace.
fn node_count(bundle: &GraphInputBundle) -> usize {
    bundle
        .programs
        .iter()
        .map(|program| program.profiling.graph.total_node_count())
        .sum()
}

/// Stable fold over the loaded graph: FNV-1a 64 over the trace identities, every
/// node (in `BTreeMap` order) and every static edge. Any content change moves it.
fn checksum(bundle: &GraphInputBundle) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    hash = fold(
        hash,
        u64::try_from(bundle.programs.len()).expect("trace count fits u64"),
    );
    hash = fold_bytes(hash, bundle.metadata.format.as_bytes());
    for program in &bundle.programs {
        let plan = &program.profiling;
        hash = fold_bytes(hash, plan.trace.id.as_bytes());
        hash = fold(
            hash,
            u64::try_from(plan.graph.nodes.len()).expect("node count fits u64"),
        );
        for (node_id, node) in plan.graph.nodes.iter() {
            hash = fold_bytes(hash, node_id.as_bytes());
            match node {
                ExecutableGraphNode::Llm(node) => {
                    hash = fold_bytes(hash, b"llm");
                    hash = fold_bytes(hash, node.output.as_bytes());
                    hash = fold(hash, u64::from(node.streaming));
                    hash = fold(
                        hash,
                        u64::try_from(node.max_tokens.unwrap_or(0)).expect("max tokens fit u64"),
                    );
                }
                ExecutableGraphNode::Tool(node) => {
                    hash = fold_bytes(hash, b"tool");
                    hash = fold_bytes(hash, node.output.as_bytes());
                    for command in &node.commands {
                        hash = fold_bytes(hash, command.as_bytes());
                    }
                }
                ExecutableGraphNode::NoRequest(node) => {
                    hash = fold_bytes(hash, b"no_request");
                    hash = fold_bytes(hash, node.output.as_bytes());
                }
            }
        }
        hash = fold(
            hash,
            u64::try_from(plan.graph.edges.len()).expect("edge count fits u64"),
        );
        for edge in &plan.graph.edges {
            hash = fold_bytes(hash, edge.source.as_bytes());
            hash = fold_bytes(hash, edge.target.as_bytes());
            hash = fold(
                hash,
                edge.delay_after_predecessor_us.unwrap_or(0.0).to_bits(),
            );
        }
    }
    hash
}

fn fold(hash: u64, value: u64) -> u64 {
    fold_bytes(hash, &value.to_le_bytes())
}

fn fold_bytes(hash: u64, bytes: &[u8]) -> u64 {
    let mut hash = hash;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// Build a JSONL corpus of `session` rows until it reaches `target_bytes`.
///
/// Each session is one TraceLab trajectory: `rounds` cumulative rounds whose
/// `prefix_tokens` equals the previous round's `input_tokens_total`, so the
/// converter's hash chain is fully reused round to round — the shape a real
/// coding-agent session records. Every round carries the timing events and a
/// tool call the format requires.
fn build_fixture(target_bytes: usize, rounds: usize, base_tokens: u64, step: u64) -> String {
    assert!(rounds > 0, "a session needs at least one round");
    let per_session = estimate_session_bytes(rounds);
    let sessions = target_bytes.div_ceil(per_session).max(1);
    let mut jsonl = String::with_capacity(target_bytes + per_session);
    for session in 0..sessions {
        if session > 0 {
            jsonl.push('\n');
        }
        write_session(&mut jsonl, session, rounds, base_tokens, step);
    }
    jsonl
}

/// Conservative per-session byte estimate used only to size the corpus.
fn estimate_session_bytes(rounds: usize) -> usize {
    rounds * 900
}

fn write_session(out: &mut String, session: usize, rounds: usize, base: u64, step: u64) {
    let mut previous_total = 0_u64;
    for round in 0..rounds {
        if round > 0 {
            out.push('\n');
        }
        let total = base + step * round as u64;
        let prefix = previous_total.min(total);
        // One round per second, so the recorded span grows with the round
        // count and every timestamp stays inside a real minute.
        let (minute, second) = ((round / 60) % 60, round % 60);
        write!(
            out,
            "{{\"provider\":\"claude\",\"project\":\"project-{:02}\",\"user\":\"user-{:02}\",\
             \"session_id\":\"claude:session-{session:08}\",\"round_index\":{round},\
             \"model\":\"{MODEL}\",\"input_tokens_total\":{total},\"prefix_tokens\":{prefix},\
             \"newly_append_tokens\":{new},\"output_tokens\":{output},\
             \"reasoning_output_tokens\":{reasoning},\
             \"first_input_event_type\":\"{first}\",\"timing_events\":[\
             {{\"event_type\":\"{first}\",\"timestamp\":\"2026-05-31T12:{minute:02}:{second:02}.100Z\"}},\
             {{\"event_type\":\"tool_call\",\"timestamp\":\"2026-05-31T12:{minute:02}:{second:02}.400Z\"}},\
             {{\"event_type\":\"tool_result\",\"timestamp\":\"2026-05-31T12:{minute:02}:{second:02}.700Z\"}},\
             {{\"event_type\":\"text\",\"timestamp\":\"2026-05-31T12:{minute:02}:{second:02}.900Z\"}}],\
             \"tools\":[{{\"tool_name\":\"Read\",\"emitted_at\":\"2026-05-31T12:{minute:02}:{second:02}.400Z\",\
             \"result_at\":\"2026-05-31T12:{minute:02}:{second:02}.700Z\",\"tool_wall_latency_ms\":300}}]}}",
            session % 8,
            session % 5,
            new = total.saturating_sub(prefix),
            output = 180 + (round % 4) * 40,
            reasoning = if round % 3 == 0 { 64 } else { 0 },
            first = if round == 0 { "user_message" } else { "tool_result" },
        )
        .expect("write into a String");
        previous_total = total;
    }
}
