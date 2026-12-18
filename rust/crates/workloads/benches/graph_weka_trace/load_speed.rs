// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! WEKA trace load-speed calibration:
//! `cargo bench -p aiperf-workloads --bench graph_weka_trace_load_speed`.
//!
//! Measures the public WEKA load path — [`compile_weka_trace_input`] from
//! in-memory JSONL bytes to the loaded [`GraphInputBundle`] — over a
//! deterministic fixture of a few hundred graph nodes and prints one JSON
//! receipt line describing a single whole load: the median allocation count,
//! allocated bytes, and wall time, plus the node count and a content checksum.
//!
//! Allocation counts are the primary evidence: they are exact integers produced
//! by the counting allocator, so comparing two builds is not sensitive to
//! machine drift on a shared host. Timing is reported as a secondary,
//! interleaved-comparison signal only. The checksum is a stable fold over the
//! loaded graph, so any change in loaded content is detectable independently of
//! both counters.
//!
//! The rayon pool is pinned to one worker: the compile fans traces out over the
//! pool, and the loaded content is identical for any worker count, so pinning it
//! keeps the receipt a pure function of the fixture. The allocator counts across
//! threads, so a worker-count change could not hide allocations anyway.
//!
//! # Prompt corpus
//!
//! The default corpus is [`PromptCorpus::Coding`], the production default
//! (`prompts.corpus` falls back to `"coding"`). Two recorded-format arms that
//! selected different corpora were not measuring the same content-preparation
//! work, so this bench states its corpus in the receipt and follows the product
//! default. `AIPERF_GRAPH_BENCH_CORPUS=coding|sonnet|random` overrides it for a
//! corpus experiment.
//!
//! The coding corpus is seeded and therefore rebuilt and re-encoded on every
//! load; that cost is part of a real cold load. `random` is the corpus-excluded
//! diagnostic because it tokenizes no static corpus.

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
use aiperf_workloads::graph::weka_trace::compile_weka_trace_input;
use serde_json::json;

/// Recorded traces in the fixture corpus.
const TRACES: usize = 8;
/// Top-level conversation turns per trace.
const TURNS: usize = 48;
/// Nested subagent turns per trace.
const SUBAGENT_TURNS: usize = 16;
/// Cache-block size, matching the published WEKA corpora.
const BLOCK_SIZE: usize = 16;
/// System-prompt tokens shared by every turn of a trace.
const SYSTEM_TOKENS: usize = 1_200;
/// Model name carried by every request.
const MODEL: &str = "claude-sonnet-4-5-20250929";
const WARMUP_ITERATIONS: u64 = 3;
const MEASURED_ITERATIONS: u64 = 10;

/// Override a bench loop bound for cold/warm measurement.
fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a positive integer")),
        Err(_) => default,
    }
}

fn main() {
    let warmup = env_usize("AIPERF_GRAPH_BENCH_WARMUP", WARMUP_ITERATIONS as usize);
    let iterations = env_usize(
        "AIPERF_GRAPH_BENCH_ITERATIONS",
        MEASURED_ITERATIONS as usize,
    );
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }

    // The in-memory fixture pins one worker so the receipt is a pure function of
    // the fixture. A real corpus file is measured through the same public load
    // path, and there the pool width is part of the configuration under test:
    // `AIPERF_WEKA_BENCH_THREADS` sets it explicitly.
    let threads = env_usize("AIPERF_WEKA_BENCH_THREADS", 1);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .expect("install the WEKA calibration rayon pool");

    // `AIPERF_WEKA_BENCH_PATH` measures a real corpus through the file source
    // branch; without it the deterministic in-memory fixture is used.
    let source = match std::env::var_os("AIPERF_WEKA_BENCH_PATH") {
        Some(path) => DatasetSource::Path(std::path::PathBuf::from(path)),
        None => DatasetSource::Bytes(in_memory_fixture()),
    };
    let fixture_bytes = match &source {
        DatasetSource::Bytes(bytes) => bytes.len(),
        DatasetSource::Path(path) => std::fs::metadata(path).map(|m| m.len()).unwrap_or(0) as usize,
        _ => 0,
    };
    let tokenizer = TiktokenTokenizer::builtin();
    let corpus = bench_corpus();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the WEKA calibration runtime");

    let mut expected_nodes = None;
    for _ in 0..warmup {
        let bundle = compile(&runtime, &source, &tokenizer, corpus);
        let nodes = node_count(&bundle);
        assert!(nodes > 0, "fixture lowered to an empty graph");
        expected_nodes = Some(nodes);
    }

    let mut allocation_counts = Vec::with_capacity(iterations);
    let mut allocated_bytes = Vec::with_capacity(iterations);
    let mut elapsed_nanos = Vec::with_capacity(iterations);

    // Elapsed pass: no allocation probe is active, so the allocator's counters
    // are untouched and the sample is not distorted by cross-worker atomics.
    let elapsed_with_probe = env_flag("AIPERF_BENCH_ELAPSED_WITH_PROBE");
    for _ in 0..iterations {
        // The configuration is rebuilt outside the measured interval: it owns an
        // HTTP fetcher and the root RNG, which are not part of the load path.
        let config = calibration_config(&source, corpus);
        let (bundle, elapsed) = if elapsed_with_probe {
            // Diagnostic: the defective ordering, with the probe active while
            // the load is timed.
            let probe = AllocationProbe::start();
            let start = Instant::now();
            let bundle = runtime
                .block_on(compile_weka_trace_input(config, &tokenizer))
                .expect("compile the WEKA calibration fixture");
            let elapsed = start.elapsed();
            let _ = probe.finish();
            (bundle, elapsed)
        } else {
            let start = Instant::now();
            let bundle = runtime
                .block_on(compile_weka_trace_input(config, &tokenizer))
                .expect("compile the WEKA calibration fixture");
            (bundle, start.elapsed())
        };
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
        let config = calibration_config(&source, corpus);
        let probe = AllocationProbe::start();
        let bundle = runtime
            .block_on(compile_weka_trace_input(config, &tokenizer))
            .expect("compile the WEKA calibration fixture");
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
    let bundle = compile(&runtime, &source, &tokenizer, corpus);
    assert_eq!(
        node_count(&bundle),
        expected_nodes,
        "checksum load must be the whole fixture"
    );
    let checksum = checksum(&bundle);

    let allocation_count = median(&mut allocation_counts);
    let allocated_bytes = median(&mut allocated_bytes);
    let nanoseconds = median(&mut elapsed_nanos);
    println!(
        "{}",
        json!({
            "format": "weka-trace",
            "iterations": iterations,
            "allocation_count": allocation_count,
            "allocated_bytes": allocated_bytes,
            "nanoseconds": nanoseconds,
            "ns_per_node": per_node(nanoseconds, expected_nodes as u64),
            "nodes": expected_nodes,
            "corpus": corpus_label(corpus),
            "fixture_bytes": fixture_bytes,
            "effective_cpus": effective_cpus(),
            "rayon_threads": threads,
            "checksum": checksum,
        })
    );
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

/// Compile the fixture through the public WEKA load path.
fn compile(
    runtime: &tokio::runtime::Runtime,
    source: &DatasetSource,
    tokenizer: &TiktokenTokenizer,
    corpus: PromptCorpus,
) -> GraphInputBundle {
    runtime
        .block_on(compile_weka_trace_input(
            calibration_config(source, corpus),
            tokenizer,
        ))
        .expect("compile the WEKA calibration fixture")
}

/// The selected prompt corpus for this run.
///
/// Defaults to the production corpus so a cross-arm comparison measures the
/// same content-preparation work in every recorded-format loader.
fn bench_corpus() -> PromptCorpus {
    let value = std::env::var("AIPERF_GRAPH_BENCH_CORPUS").unwrap_or_else(|_| "coding".into());
    PromptCorpus::parse(&value).unwrap_or_else(|error| {
        panic!("AIPERF_GRAPH_BENCH_CORPUS must be coding, sonnet, or random: {error}")
    })
}

/// Canonical receipt spelling of a selected corpus.
fn corpus_label(corpus: PromptCorpus) -> &'static str {
    match corpus {
        PromptCorpus::Coding => "coding",
        PromptCorpus::Sonnet => "sonnet",
        PromptCorpus::Random => "random",
    }
}

/// Production-shaped replay policy for the fixture corpus.
fn calibration_config(source: &DatasetSource, corpus: PromptCorpus) -> RecordedTraceInputConfig {
    RecordedTraceInputConfig {
        load: LoadConfig::new(source.clone()),
        root_limit: None,
        max_context_length: None,
        max_osl: None,
        idle_gap_cap_seconds: None,
        prompt_corpus: corpus,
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

/// In-memory JSONL fixture: `TRACES` traces, each a cumulative cache-block
/// conversation of `TURNS` streaming turns plus one nested subagent marker.
/// Hash ids exceed `u64::MAX`, the shape real WEKA corpora produce.
///
/// The concrete byte type is inferred from `DatasetSource::Bytes`, so the bench
/// needs no additional dependency edge of its own.
fn in_memory_fixture<T: Clone + From<Vec<u8>>>() -> T {
    T::from(fixture_jsonl().into_bytes())
}

fn fixture_jsonl() -> String {
    let mut jsonl = String::new();
    for trace in 0..TRACES {
        if trace > 0 {
            jsonl.push('\n');
        }
        write_trace(&mut jsonl, trace);
    }
    jsonl
}

fn write_trace(out: &mut String, trace: usize) {
    write!(
        out,
        "{{\"id\":\"weka-trace-{trace:04}\",\"models\":[\"{MODEL}\"],\
         \"block_size\":{BLOCK_SIZE},\"hash_id_scope\":\"local\",\"tool_tokens\":0,\
         \"system_tokens\":{SYSTEM_TOKENS},\"requests\":["
    )
    .expect("write into a String");
    for turn in 0..TURNS {
        if turn > 0 {
            out.push(',');
        }
        // Cumulative lineage: every turn extends the previous hash chain, so the
        // trace stays one conversation instead of fanning out into siblings.
        let blocks = SYSTEM_TOKENS / BLOCK_SIZE + turn * 3;
        let start = turn as f64 * 4.5;
        write!(
            out,
            "{{\"t\":{start:.3},\"type\":\"s\",\"model\":\"{MODEL}\",\"in\":{},\
             \"out\":{},\"hash_ids\":[",
            blocks * BLOCK_SIZE,
            320 + (turn % 5) * 40,
        )
        .expect("write into a String");
        write_hashes(out, trace, blocks);
        out.push_str("],\"ttft\":0.412}");
    }
    out.push(',');
    let marker = TURNS as f64 * 4.5;
    write!(
        out,
        "{{\"t\":{marker:.3},\"type\":\"subagent\",\"agent_id\":\"weka-trace-{trace:04}-agent\",\
         \"subagent_type\":\"Explore\",\"duration_ms\":8400,\"total_tokens\":9000,\
         \"tool_use_count\":12,\"status\":\"completed\",\"models\":[\"{MODEL}\"],\"requests\":["
    )
    .expect("write into a String");
    for inner in 0..SUBAGENT_TURNS {
        if inner > 0 {
            out.push(',');
        }
        let blocks = 40 + inner * 2;
        write!(
            out,
            "{{\"t\":{:.3},\"type\":\"n\",\"model\":\"{MODEL}\",\"in\":{},\"out\":{},\
             \"hash_ids\":[",
            0.25 + inner as f64 * 0.5,
            blocks * BLOCK_SIZE,
            180 + (inner % 3) * 30,
        )
        .expect("write into a String");
        write_hashes(out, trace, blocks);
        out.push_str("],\"api_time\":0.9}");
    }
    // Close the subagent's request list and object, then the trace's.
    out.push_str("]}]}");
}

/// Write `count` cache-block hash ids, all wider than `u64::MAX`.
fn write_hashes(out: &mut String, trace: usize, count: usize) {
    for index in 0..count {
        if index > 0 {
            out.push(',');
        }
        write!(out, "{}", hash_value(trace, index)).expect("write into a String");
    }
}

/// Deterministic wide hash id: above `u64::MAX`, below `i128::MAX`.
fn hash_value(trace: usize, index: usize) -> u128 {
    20_000_000_000_000_000_000 + (trace * 100_000 + index) as u128 * 7_919
}
