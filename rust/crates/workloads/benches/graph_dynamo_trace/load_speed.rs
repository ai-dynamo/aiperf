// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo trace load-speed calibration:
//! `cargo bench -p aiperf-workloads --bench graph_dynamo_trace_load_speed`.
//!
//! Measures [`compile_dynamo_trace_input`] — the whole bytes-to-graph loader,
//! record parsing, session grouping, selection, and lowering — over an
//! in-memory JSONL capture of a few hundred request_end nodes, and prints one
//! JSON receipt line describing a single whole load: the median allocation
//! count, allocated bytes, and wall time, plus the node count and a content
//! checksum.
//!
//! Allocation counts are the primary evidence: they are exact integers
//! produced by the counting allocator, so comparing two builds is not
//! sensitive to machine drift on a shared host. Timing is reported as a
//! secondary, interleaved-comparison signal only. The checksum is a stable
//! fold over the lowered programs, so any change in loaded content is
//! detectable independently of both counters.
//!
//! Every graph load-speed arm uses the process-global allocation probe and takes
//! elapsed time in a separate, probe-free pass: prompt-corpus tokenization fans
//! out over rayon, so a thread-local interval would miss worker allocations,
//! while an active probe would serialize the counters and inflate wall time. The
//! receipt's `allocation_count` comes from a counted load and `nanoseconds` from
//! an uncounted load of the same fixture. A cold receipt runs the two passes in
//! two fresh processes (`AIPERF_GRAPH_BENCH_ALLOC_FIRST=1` selects the allocation
//! order), so both instruments sample the first load; a warm receipt runs both
//! passes in one process, where both are steady-state.
//!
//! `AIPERF_DYNAMO_BENCH_PATH` replaces the embedded fixture with an authored
//! capture, so a receipt can describe a real corpus; the embedded node-count
//! assertion applies only to the embedded fixture.
//!
//! # Fixture fidelity
//!
//! Every turn reports `cached_tokens: 448` of a 520-token input: 28 of its 33
//! replay block hashes are cache hits. The fixture therefore emits a fixed
//! 28-block prefix that is shared by a root session and every subagent it
//! spawns (a subagent inherits the parent's system prompt), and only the
//! trailing `NEW_BLOCKS` blocks are turn-specific. A capture whose records
//! claim prefix hits while publishing a fresh hash for every block would make
//! the content synthesizer encode blocks the real workload never encodes. The
//! bench asserts the claim against the blocks it actually emits before timing
//! anything.
//!
//! # Prompt corpus
//!
//! The default corpus is [`PromptCorpus::Coding`], the production default
//! (`prompts.corpus` falls back to `"coding"`). Every recorded-format arm
//! selects the same corpus, so their content-preparation cost is comparable;
//! the bench states its corpus in the receipt and follows the product
//! default. `AIPERF_GRAPH_BENCH_CORPUS=coding|sonnet|random` overrides it for a
//! corpus experiment. The coding corpus is seeded and built once per process:
//! later loads reuse the finished token stream from the process corpus cache,
//! so a warm receipt excludes that fixed cost and a cold one includes it;
//! `random` is the corpus-excluded diagnostic because it tokenizes no static
//! corpus.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

use std::time::Instant;

use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::dynamo_trace::compile_dynamo_trace_input;
use aiperf_workloads::graph::recorded_trace::{
    PromptCorpus, RecordedTraceError, RecordedTraceInputConfig,
};
use bytes::Bytes;
use serde_json::{Value, json};

/// Root agent sessions in the fixture.
const ROOT_SESSIONS: usize = 12;
/// Subagent sessions spawned under each root.
const CHILDREN_PER_ROOT: usize = 3;
/// Turns (request_end records) recorded per session.
const TURNS_PER_SESSION: usize = 6;
/// Replay block size shared by every record, as a real capture publishes it.
const BLOCK_SIZE: u64 = 16;
/// Recorded input length of every turn, in tokens.
const INPUT_TOKENS: i64 = 520;
/// Tokens the capture reports as cache hits: the fixed prefix every turn reuses.
const CACHED_TOKENS: i64 = 448;
/// Blocks that cached prefix covers.
const CACHED_BLOCKS: usize = (CACHED_TOKENS / BLOCK_SIZE as i64) as usize;
/// Hashes a capture publishes for [`INPUT_TOKENS`]: one per touched block,
/// including the trailing partial block.
const HASH_COUNT: usize = (INPUT_TOKENS / BLOCK_SIZE as i64) as usize + 1;
/// Trailing blocks unique to one turn; the rest of the hash list is the prefix.
const NEW_BLOCKS: usize = HASH_COUNT - CACHED_BLOCKS;
/// Full blocks in [`INPUT_TOKENS`]; the denominator of the recorded hit rate.
const FULL_BLOCKS: i64 = INPUT_TOKENS / BLOCK_SIZE as i64;
/// Agent sessions in the fixture: roots plus their subagents.
const SESSIONS: usize = ROOT_SESSIONS * (1 + CHILDREN_PER_ROOT);
/// Distinct replay block hashes the fixture emits: one shared prefix per root
/// family plus fresh trailing blocks per turn.
const DISTINCT_BLOCKS: usize =
    ROOT_SESSIONS * CACHED_BLOCKS + SESSIONS * TURNS_PER_SESSION * NEW_BLOCKS;
/// Lowered inference nodes the fixture must always produce.
const NODES: u64 = (ROOT_SESSIONS * (1 + CHILDREN_PER_ROOT) * TURNS_PER_SESSION) as u64;
const WARMUP_ITERATIONS: u64 = 2;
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
    let iterations = env_usize(
        "AIPERF_GRAPH_BENCH_ITERATIONS",
        MEASURED_ITERATIONS as usize,
    );
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }

    let tokenizer = TiktokenTokenizer::builtin();
    let corpus = bench_corpus();
    let (source, emitted) = fixture();
    assert_fixture_fidelity(&emitted);
    // The embedded fixture is the default calibration input.
    // `AIPERF_DYNAMO_BENCH_PATH` replaces it with an authored capture, so a
    // receipt can describe a real corpus instead of an invented one; the
    // embedded node-count assertion and the fidelity check only apply to the
    // embedded fixture.
    let authored = std::env::var("AIPERF_DYNAMO_BENCH_PATH").ok();
    let source = match &authored {
        Some(path) => Bytes::from(std::fs::read(path).expect("read the Dynamo trace corpus")),
        None => source,
    };
    let fixture_bytes = source.len();
    let expected_nodes = authored.is_none().then_some(NODES);
    let load_config = LoadConfig::new(DatasetSource::Bytes(source));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the Dynamo trace calibration runtime");

    for _ in 0..warmup {
        let config = calibration_config(&load_config, corpus);
        let bundle = load(&runtime, config, &tokenizer).expect("warm the Dynamo trace loader");
        if let Some(nodes) = expected_nodes {
            assert_eq!(bundle.metadata.node_count as u64, nodes);
        }
    }

    let mut allocation_counts = Vec::with_capacity(iterations);
    let mut allocated_bytes = Vec::with_capacity(iterations);
    let mut elapsed_nanos = Vec::with_capacity(iterations);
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
                    // Input construction is not part of the load; the measured
                    // region is exactly the public entry-point call, bytes in
                    // and bundle out.
                    let config = calibration_config(&load_config, corpus);
                    let start = Instant::now();
                    let bundle =
                        load(&runtime, config, &tokenizer).expect("load the Dynamo trace fixture");
                    let elapsed = start.elapsed();
                    if let Some(nodes) = expected_nodes {
                        assert_eq!(
                            bundle.metadata.node_count as u64, nodes,
                            "every iteration must lower the whole fixture"
                        );
                    }
                    elapsed_nanos
                        .push(u64::try_from(elapsed.as_nanos()).expect("iteration fits u64"));
                }
            }
            BenchPass::Alloc => {
                // Allocation pass: the same load, counted. Its wall-clock is not
                // reported. Prompt-corpus tokenization fans out over rayon, so
                // the process-global probe is what makes every worker allocation
                // count.
                for _ in 0..iterations {
                    let config = calibration_config(&load_config, corpus);
                    let probe =
                        aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe::start(
                        );
                    let bundle =
                        load(&runtime, config, &tokenizer).expect("load the Dynamo trace fixture");
                    let sample = probe.finish();
                    if let Some(nodes) = expected_nodes {
                        assert_eq!(
                            bundle.metadata.node_count as u64, nodes,
                            "every counted iteration must lower the whole fixture"
                        );
                    }
                    allocation_counts.push(sample.allocation_count);
                    allocated_bytes.push(sample.allocated_bytes);
                }
            }
        }
    }

    // Outside the measured interval: the fold itself allocates, and it must not
    // enter the counters it is used to interpret.
    let bundle = load(
        &runtime,
        calibration_config(&load_config, corpus),
        &tokenizer,
    )
    .expect("load the fixture for its checksum");
    if let Some(nodes) = expected_nodes {
        assert_eq!(bundle.metadata.node_count as u64, nodes);
    }
    let nodes = bundle.metadata.node_count as u64;
    let checksum = checksum(&bundle);

    let allocation_count = median(&mut allocation_counts);
    let allocated_bytes = median(&mut allocated_bytes);
    let nanoseconds = median(&mut elapsed_nanos);
    // Opt-in: the split re-reads every document three more times, so it stays
    // out of the default calibration cost.
    let split = if std::env::var_os("AIPERF_GRAPH_BENCH_PARSE_SPLIT").is_some() {
        parse_split(&runtime, &load_config, iterations)
    } else {
        Value::Null
    };
    println!(
        "{}",
        json!({
            "format": "dynamo-trace",
            "iterations": iterations,
            "allocation_load": allocation_load,
            "elapsed_load": elapsed_load,
            "allocation_count": allocation_count,
            "allocated_bytes": allocated_bytes,
            "nanoseconds": nanoseconds,
            "ns_per_node": per_node(nanoseconds, nodes),
            "nodes": nodes,
            "corpus": corpus_label(corpus),
            "fixture_cached_tokens": CACHED_TOKENS,
            "fixture_distinct_blocks": DISTINCT_BLOCKS,
            "fixture_bytes": fixture_bytes,
            "effective_cpus": effective_cpus(),
            "checksum": checksum,
            "parse_split": split,
        })
    );
}

/// Diagnostic split of the record-parse work, outside the measured interval.
///
/// `value_decode_ns` is a plain `serde_json::from_str::<Value>` over every
/// document — the pure generic-tree build, and therefore an upper bound on what
/// `capture_record`'s own decode costs. `parse_record_ns` is the shipped
/// whole-record parse. Their difference is the typed read out of the tree.
fn parse_split(runtime: &tokio::runtime::Runtime, load: &LoadConfig, iterations: usize) -> Value {
    let documents = runtime
        .block_on(aiperf_workloads::graph::recorded_trace::source::load_dynamo_documents(load))
        .expect("re-read the fixture documents for the parse split");
    let mut value_ns = Vec::with_capacity(iterations);
    let mut capture_ns = Vec::with_capacity(iterations);
    let mut parse_ns = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        let mut sink = 0_u64;
        for document in &documents {
            let value: Value = serde_json::from_str(document.get()).expect("decode a document");
            sink = sink.wrapping_add(value.as_object().map_or(0, |object| object.len() as u64));
        }
        value_ns.push(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        std::hint::black_box(sink);

        let start = Instant::now();
        let mut sink = 0_u64;
        for (order, document) in documents.iter().enumerate() {
            let (value, hashes) =
                aiperf_workloads::graph::dynamo_trace::dynamo::schema::capture_record_for_bench(
                    document, order,
                )
                .expect("capture a document");
            sink = sink.wrapping_add(
                value.as_object().map_or(0, |object| object.len() as u64) + hashes as u64,
            );
        }
        capture_ns.push(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        std::hint::black_box(sink);

        let start = Instant::now();
        let mut count = 0_u64;
        for (order, document) in documents.iter().enumerate() {
            if aiperf_workloads::graph::dynamo_trace::dynamo::schema::parse_record(document, order)
                .expect("parse a document")
                .is_some()
            {
                count += 1;
            }
        }
        parse_ns.push(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        std::hint::black_box(count);
    }
    json!({
        "documents": documents.len(),
        "value_decode_ns": median(&mut value_ns),
        "capture_record_ns": median(&mut capture_ns),
        "parse_record_ns": median(&mut parse_ns),
    })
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

/// The loader configuration the product path uses for this fixture.
fn calibration_config(load: &LoadConfig, corpus: PromptCorpus) -> RecordedTraceInputConfig {
    RecordedTraceInputConfig {
        load: load.clone(),
        root_limit: None,
        max_context_length: None,
        max_osl: None,
        idle_gap_cap_seconds: Some(60.0),
        prompt_corpus: corpus,
        content_root_seed: 42,
        window_size: None,
        suppress_preparation_timing: false,
        weka_nested_timestamp_basis: None,
    }
}

/// One full bytes-to-graph load with the config the product path uses.
fn load(
    runtime: &tokio::runtime::Runtime,
    config: RecordedTraceInputConfig,
    tokenizer: &TiktokenTokenizer,
) -> Result<GraphInputBundle, RecordedTraceError> {
    runtime.block_on(compile_dynamo_trace_input(config, tokenizer))
}

/// Four-decimal per-node ratio, so the receipt reads the same on every run.
fn per_node(total: u64, nodes: u64) -> f64 {
    let ratio = total as f64 / nodes as f64;
    (ratio * 10_000.0).round() / 10_000.0
}

/// Stable fold over the lowered programs: FNV-1a 64 over the program count,
/// the reported node count, and the canonical JSON of every program. The
/// workspace's `serde_json` keeps object keys ordered, so the fold is
/// deterministic.
fn checksum(bundle: &GraphInputBundle) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    hash = fold(
        hash,
        u64::try_from(bundle.programs.len()).expect("program count fits u64"),
    );
    hash = fold(
        hash,
        u64::try_from(bundle.metadata.node_count).expect("node count fits u64"),
    );
    let serialized = serde_json::to_vec(&bundle.programs).expect("serialize lowered programs");
    hash = fold(
        hash,
        u64::try_from(serialized.len()).expect("program length fits u64"),
    );
    fold_bytes(hash, &serialized)
}

fn fold(hash: u64, value: u64) -> u64 {
    fold_bytes(hash, &value.to_le_bytes())
}

fn fold_bytes(hash: u64, bytes: &[u8]) -> u64 {
    let mut hash = hash;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// In-memory JSONL fixture: agent session trees of `request_end` turns, each
/// carrying a recorded replay block-hash prefix, interleaved with the tool
/// events a real capture records around every turn.
/// The fixture bytes and the per-turn hash lists the records actually carry.
///
/// The hash lists are handed back so the fidelity check can inspect what the
/// fixture emitted instead of recomputing it from the same constants: a
/// call-site wiring error (two positional `usize` seeds swapped, say) changes
/// these values but would leave a recomputation untouched.
fn fixture() -> (Bytes, Vec<Vec<u64>>) {
    let mut jsonl = String::with_capacity(1024 * 1024);
    let mut emitted = Vec::with_capacity(SESSIONS * TURNS_PER_SESSION);
    for root in 0..ROOT_SESSIONS {
        let root_id = format!("agent-{root:03}");
        let root_base = 1_700_000_000_000_i64 + (root as i64) * 100_000;
        // A root and every subagent it spawns share the parent's system
        // prompt, so the cached prefix is a per-family constant.
        push_session(
            &mut jsonl,
            &root_id,
            None,
            root_base,
            root,
            session_seed(root, None),
            &mut emitted,
        );
        for child in 0..CHILDREN_PER_ROOT {
            let child_id = format!("{root_id}/sub-{child}");
            let child_base = root_base + 1_000 + (child as i64) * 10_000;
            push_session(
                &mut jsonl,
                &child_id,
                Some(&root_id),
                child_base,
                root,
                session_seed(root, Some(child)),
                &mut emitted,
            );
        }
    }
    (Bytes::from(jsonl), emitted)
}

/// One recorded session: a turn's tool events and its `request_end` record.
fn push_session(
    jsonl: &mut String,
    session_id: &str,
    parent_session_id: Option<&str>,
    base_ms: i64,
    family_seed: usize,
    session_seed: usize,
    emitted: &mut Vec<Vec<u64>>,
) {
    for turn in 0..TURNS_PER_SESSION {
        let start_ms = base_ms + (turn as i64) * 1_000;
        let tool_call_id = format!("{session_id}/tool-{turn}");
        let context = json!({
            "session_id": session_id,
            "parent_session_id": parent_session_id,
            "trajectory_id": session_id,
        });
        for (event_type, offset_ms, status) in [
            ("tool_start", 0_i64, "running"),
            ("tool_end", 500_i64, "succeeded"),
        ] {
            let record = json!({
                "schema": "dynamo.request.trace.v1",
                "event_type": event_type,
                "event_time_unix_ms": start_ms + offset_ms,
                "event_source": "dynamo",
                "agent_context": context,
                "tool": {
                    "tool_call_id": tool_call_id,
                    "tool_class": "shell",
                    "status": status,
                    "duration_ms": 500.0,
                },
            });
            jsonl.push_str(&record.to_string());
            jsonl.push('\n');
        }
        // The values this turn's record carries, kept so the fidelity check
        // inspects what was serialized rather than recomputing it.
        let hashes = block_hash_values(family_seed, session_seed, turn);
        let record = json!({
            "schema": "dynamo.request.trace.v1",
            "event_type": "request_end",
            "event_time_unix_ms": start_ms + 900,
            "event_source": "dynamo",
            "agent_context": context,
            "request": {
                "request_id": format!("{session_id}/turn-{turn}"),
                "model": "meta-llama/Llama-3.3-70B-Instruct",
                "input_tokens": INPUT_TOKENS,
                "output_tokens": 128,
                "cached_tokens": CACHED_TOKENS,
                "request_received_ms": start_ms,
                "total_time_ms": 900.0,
                "ttft_ms": 42.5,
                "avg_itl_ms": 6.75,
                // Recorded hit rate is over whole blocks, not the 520-token input.
                "kv_hit_rate": CACHED_TOKENS as f64 / (FULL_BLOCKS * BLOCK_SIZE as i64) as f64,
                "worker": {"decode_worker_id": 3, "decode_dp_rank": 0},
                "replay": {
                    "trace_block_size": BLOCK_SIZE,
                    "input_length": INPUT_TOKENS,
                    "input_sequence_hashes": hashes
                        .iter()
                        .copied()
                        .map(Value::from)
                        .collect::<Vec<Value>>(),
                },
            },
        });
        jsonl.push_str(&record.to_string());
        jsonl.push('\n');
        emitted.push(hashes);
    }
}

/// Deterministic recorded block hashes for one turn.
///
/// The first [`CACHED_BLOCKS`] hashes are the family's shared prefix, which is
/// exactly the prefix the record claims as `cached_tokens`. Only the trailing
/// [`NEW_BLOCKS`] hashes are turn-specific, so the synthesizer encodes the new
/// content of a turn rather than all 33 blocks.
fn block_hash_values(family_seed: usize, session_seed: usize, turn: usize) -> Vec<u64> {
    let mut hashes = Vec::with_capacity(HASH_COUNT);
    for block in 0..CACHED_BLOCKS {
        hashes.push(shared_prefix_hash(family_seed, block));
    }
    for block in 0..NEW_BLOCKS {
        hashes.push(tail_block_hash(session_seed, turn, block));
    }
    hashes
}

/// High-bit domains for the two hash kinds.
///
/// Prefix and turn hashes must never coincide: a trailing block that equals a
/// cached block would silently turn a claimed cache miss into a hit.
const PREFIX_DOMAIN_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;
const TAIL_DOMAIN_TAG: u64 = 0x8000_0000_0000_0000;

/// One block of the per-family cached prefix.
fn shared_prefix_hash(family_seed: usize, block: usize) -> u64 {
    ((family_seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((block as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93)))
        & PREFIX_DOMAIN_MASK
}

/// One turn-specific trailing block.
fn tail_block_hash(session_seed: usize, turn: usize, block: usize) -> u64 {
    ((session_seed as u64)
        .wrapping_mul(0x94D0_49BB_1331_11EB)
        .wrapping_add((turn as u64).wrapping_mul(0x0100_0000_01b3))
        .wrapping_add((block as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93)))
        | TAIL_DOMAIN_TAG
}

/// Fixture-local identity of one session inside its root family.
///
/// Session zero is the root agent; every subagent gets the next value, so no
/// two sessions share a turn-specific block.
fn session_seed(root: usize, child: Option<usize>) -> usize {
    root * (1 + CHILDREN_PER_ROOT) + child.map_or(0, |index| index + 1)
}

/// Prove the fixture's cache claim against the blocks it actually emits.
///
/// A fixture that reports `cached_tokens` while publishing a distinct hash for
/// every block measures encoding work the real workload does not do. This check
/// fails loudly if the prefix stops being shared, if a "new" block collides
/// with the prefix, or if the record's cached-token count stops matching the
/// shared block count.
fn assert_fixture_fidelity(emitted: &[Vec<u64>]) {
    assert_eq!(
        CACHED_TOKENS % BLOCK_SIZE as i64,
        0,
        "cached tokens must cover whole blocks"
    );
    const {
        assert!(
            CACHED_TOKENS < INPUT_TOKENS,
            "a turn must add something beyond its cached prefix"
        )
    };
    assert_eq!(
        HASH_COUNT,
        FULL_BLOCKS as usize + 1,
        "hashes cover every full block plus the partial tail"
    );
    assert_eq!(
        emitted.len(),
        SESSIONS * TURNS_PER_SESSION,
        "every turn must emit one hash list"
    );

    let mut distinct = std::collections::HashSet::with_capacity(DISTINCT_BLOCKS);
    for session in emitted.chunks(TURNS_PER_SESSION) {
        let prefix = &session[0][..CACHED_BLOCKS];
        for hashes in session {
            assert_eq!(hashes.len(), HASH_COUNT);
            assert_eq!(
                &hashes[..CACHED_BLOCKS],
                prefix,
                "every turn must reuse its family's cached prefix"
            );
            assert!(
                !hashes[CACHED_BLOCKS..]
                    .iter()
                    .any(|hash| prefix.contains(hash)),
                "a turn-specific block must not be a prefix hit"
            );
            distinct.extend(hashes.iter().copied());
        }
    }
    assert_eq!(
        distinct.len(),
        DISTINCT_BLOCKS,
        "fixture must emit exactly the shared prefixes plus one fresh tail per turn"
    );
}
