// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Recorded-trace load calibration:
//! `cargo bench -p aiperf-workloads --bench graph_recorded_trace_load_speed`.
//!
//! This crate is the shared substrate the recorded-format compilers build on,
//! so it has no single `compile_*_input` wrapper. The whole load is the
//! composition production makes: [`load_aiperf_documents`] over in-memory JSONL
//! bytes (bytes → documents), the format adapter that maps documents to
//! [`RecordedRequest`] (the mapping the format compilers own), and
//! [`lower_recorded_graph`] (requests → `GraphRecord`). One measured iteration
//! covers that entire composition in a single allocation-and-time interval, so
//! a change anywhere on the load path moves the receipt.
//!
//! The fixture is a deterministic in-memory corpus: eight chains of forty
//! turns, interleaved in admission order, with shared prefixes, forks, and
//! explicit causal parents. That exercises the trie, the causal-join and
//! start-anchor passes, and the in-memory JSONL splitter the loader uses.
//!
//! The printed line describes one whole load: the median allocation count,
//! allocated bytes, and wall time over `MEASURED_ITERATIONS`, plus the node
//! count and a content checksum. Allocation counts are the primary signal
//! (single-shot wall clock on this host drifts), so every arm uses the
//! process-global allocation probe and takes elapsed time in a separate,
//! probe-free pass: content preparation can fan out over rayon, so a
//! thread-local interval would miss worker allocations, while an active probe
//! would serialize the counters and inflate wall time. A cold receipt runs the
//! two passes in two fresh processes (`AIPERF_GRAPH_BENCH_ALLOC_FIRST=1` selects
//! the allocation order), so both instruments sample the first load; a warm
//! receipt runs both passes in one process, where both are steady-state.
//!
//! This arm selects no `PromptCorpus`: it drives the shared lowering substrate
//! with [`FixtureContent`], a deterministic one-character-per-token content
//! synthesizer. It therefore measures trie, causal-join, and lowering work
//! without any corpus tokenization, and is not directly comparable to the
//! corpus-driven format arms on content-preparation cost.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe;
use aiperf_core::model::exchange::headers::HeaderList;
use aiperf_core::model::graph::model::GraphRecord;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::recorded_trace::{
    BlockHash, IdleWarpMode, RecordedGraphLowering, RecordedRequest, RecordedTraceError,
    content::RecordedContentSynthesizer, lower_recorded_graph, source::load_aiperf_documents,
};
use bytes::Bytes;
use serde_json::Value;

#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Token block size the fixture and the lowering share.
const BLOCK_SIZE: usize = 16;
/// Independent conversation chains in the fixture.
const CHAINS: usize = 8;
/// Turns per chain; `CHAINS * TURNS_PER_CHAIN` is the fixture node count.
const TURNS_PER_CHAIN: usize = 40;
/// Fixture node count, asserted against the lowered result.
const NODES: usize = CHAINS * TURNS_PER_CHAIN;
const WARMUP_ITERATIONS: usize = 10;
const MEASURED_ITERATIONS: usize = 100;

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
    let warmup = env_usize("AIPERF_GRAPH_BENCH_WARMUP", WARMUP_ITERATIONS);
    let iterations = env_usize("AIPERF_GRAPH_BENCH_ITERATIONS", MEASURED_ITERATIONS);
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }

    let source = fixture_jsonl();
    let fixture_bytes = source.len();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");
    let config = LoadConfig::new(DatasetSource::Bytes(Bytes::from(source)));

    for _ in 0..warmup {
        let graph = load(&runtime, &config);
        assert_eq!(graph.nodes.len(), NODES, "fixture node count");
    }

    let mut allocation_counts = Vec::with_capacity(iterations);
    let mut allocated_bytes = Vec::with_capacity(iterations);
    let mut elapsed_nanos = Vec::with_capacity(iterations);
    let mut nodes = 0_usize;
    let mut checksum = None;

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
                    let started = Instant::now();
                    let graph = load(&runtime, &config);
                    let elapsed = started.elapsed();

                    nodes = graph.nodes.len();
                    assert_eq!(nodes, NODES, "every iteration must load the whole fixture");
                    assert!(
                        graph.edges.len() >= NODES,
                        "every node keeps at least one incoming edge"
                    );
                    // The checksum is observed outside the measured interval so
                    // its own allocations and hashing never enter the counters.
                    let observed = graph_checksum(&graph);
                    assert_eq!(
                        *checksum.get_or_insert(observed),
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
                    let probe = AllocationProbe::start();
                    let graph = load(&runtime, &config);
                    let sample = probe.finish();
                    assert_eq!(
                        graph.nodes.len(),
                        NODES,
                        "every counted iteration must load the whole fixture"
                    );
                    allocation_counts.push(sample.allocation_count);
                    allocated_bytes.push(sample.allocated_bytes);
                }
            }
        }
    }

    let allocation_count = median(&mut allocation_counts);
    let allocated_bytes = median(&mut allocated_bytes);
    let nanoseconds = median(&mut elapsed_nanos);
    println!(
        "{{\"format\":\"recorded-trace\",\"iterations\":{iterations},\"allocation_load\":{allocation_load},\"elapsed_load\":{elapsed_load},\
         \"allocation_count\":{allocation_count},\"allocated_bytes\":{allocated_bytes},\
         \"nanoseconds\":{nanoseconds},\"ns_per_node\":{:.1},\
         \"nodes\":{nodes},\"fixture_bytes\":{fixture_bytes},\
         \"effective_cpus\":{effective_cpus},\"checksum\":{}}}",
        nanoseconds as f64 / nodes as f64,
        checksum.unwrap_or(0),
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

/// One whole load: bytes → documents → requests → lowered graph.
fn load(runtime: &tokio::runtime::Runtime, config: &LoadConfig) -> GraphRecord {
    let documents = runtime
        .block_on(load_aiperf_documents(config))
        .expect("parse fixture documents");
    let requests = requests_from_documents(&documents);
    let mut content = FixtureContent;
    let mut store = LayeredSegmentBuilder::new();
    lower_recorded_graph(lowering(requests, &mut content, &mut store)).expect("lower fixture graph")
}

/// Lowering configuration shared by the warmup and measured iterations.
fn lowering<'a>(
    requests: Vec<RecordedRequest>,
    content: &'a mut FixtureContent,
    store: &'a mut LayeredSegmentBuilder,
) -> RecordedGraphLowering<'a> {
    RecordedGraphLowering {
        requests,
        block_size: BLOCK_SIZE,
        idle_gap_cap_seconds: Some(2.0),
        idle_warp_mode: IdleWarpMode::BusyPeriod,
        hash_scope: None,
        tail_scope: "load-speed",
        content,
        store,
        content_parent_min_match_blocks: Some(2),
        fork_parent_message_layout: false,
        suppress_preparation_timing: false,
        emit_prefix_cache_blocks: true,
    }
}

/// Stable digest of the loaded graph content.
///
/// `GraphRecord` serializes deterministically (sorted node/state maps, edges in
/// emission order), so the same lowering must always produce the same digest.
fn graph_checksum(graph: &GraphRecord) -> u64 {
    let encoded = serde_json::to_vec(graph).expect("serialize lowered graph");
    let digest = blake3::hash(&encoded);
    let mut prefix = [0_u8; 8];
    prefix.copy_from_slice(&digest.as_bytes()[..8]);
    u64::from_le_bytes(prefix)
}

/// Deterministic content source: block ids drive the tokens, and decoding is a
/// cheap one-character-per-token stand-in for a tokenizer round trip.
struct FixtureContent;

impl RecordedContentSynthesizer for FixtureContent {
    fn block_tokens(
        &mut self,
        hashes: &[BlockHash],
        block_size: usize,
        _trace_scope: Option<&str>,
    ) -> Result<Vec<u32>, RecordedTraceError> {
        let mut tokens = Vec::with_capacity(hashes.len() * block_size);
        for hash in hashes {
            let seed = (*hash as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for offset in 0..block_size {
                tokens.push((seed.wrapping_add(offset as u64) % 50_000) as u32);
            }
        }
        Ok(tokens)
    }

    fn tail_tokens(&self, count: usize, seed: &str) -> Vec<u32> {
        let digest = blake3::hash(seed.as_bytes());
        let bytes = digest.as_bytes();
        (0..count)
            .map(|index| u32::from(bytes[index % 32]))
            .collect()
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, RecordedTraceError> {
        Ok(tokens
            .iter()
            .map(|token| char::from(b'a' + (*token % 26) as u8))
            .collect())
    }
}

/// Build the authored JSONL corpus the loader parses.
///
/// Eight chains of forty turns, emitted in [`admission_schedule`] order so the
/// chains interleave. Chain 0 grows a shared prefix by four blocks a turn;
/// every other chain forks from an earlier chain's turn (chains 4 and 6 fork
/// from another fork, so a same-chain continuation has real sibling terminals)
/// and then grows independently. Start times overlap across chains so the
/// interval-frontier and start-anchor passes have real work, and every non-first
/// turn names its predecessor as the explicit causal parent (the WEKA/Dynamo
/// continuation shape).
fn fixture_jsonl() -> Vec<u8> {
    let mut out = String::new();
    let mut hashes: Vec<Vec<i64>> = vec![Vec::new(); CHAINS];
    for (order, (chain, turn)) in admission_schedule().into_iter().enumerate() {
        if turn == 0 {
            hashes[chain] = (0..chain_prefix_blocks(chain) as i64).collect();
        } else {
            let new_base: i64 = if chain == 0 {
                4
            } else {
                1_000_000 + chain as i64 * 10_000
            };
            for offset in 0..4 {
                hashes[chain].push(new_base + ((turn - 1) * 4 + offset) as i64);
            }
        }
        let input_tokens = hashes[chain].len() * BLOCK_SIZE;
        let output_tokens = 16 + (turn % 4) * 8;
        let causal_parent_id = if turn == 0 {
            fork_parent(chain)
                .map(|(parent_chain, parent_turn)| format!("c{parent_chain}t{parent_turn}"))
        } else {
            Some(format!("c{chain}t{}", turn - 1))
        };
        let document = serde_json::json!({
            "node_id": format!("c{chain}t{turn}"),
            "chain_id": format!("c{chain}"),
            "turn_index": turn,
            "order": order,
            "hash_ids": hashes[chain].clone(),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "start_seconds": chain_start_seconds(chain) + turn as f64 * 0.75,
            "duration_seconds": 0.5 + (turn % 3) as f64 * 0.25,
            "model": "fixture-model",
            "streaming": true,
            "ttft_seconds": 0.05 + (turn % 5) as f64 * 0.01,
            "causal_parent_id": causal_parent_id,
            "max_tokens": output_tokens,
            "adapter_metadata": {"source": "load_speed-fixture"},
        });
        out.push_str(&serde_json::to_string(&document).expect("fixture document"));
        out.push('\n');
    }
    out.into_bytes()
}

/// `(chain, turn)` pairs in admission order.
///
/// Acyclicity invariant: a node is admitted only after the causal parent it
/// names. A forked chain's first turn is scheduled at its fork parent's slot and
/// ordered after it (fork parents always carry a lower chain index); every later
/// turn follows its predecessor one slot later. Sorting by `(slot, chain)` keeps
/// the chains interleaved while remaining a linear extension of the
/// causal-parent relation. The lowering adds a join edge from every other-chain
/// terminal admitted between a turn and its same-chain successor, so a fork
/// admitted before its own ancestor would make that ancestor's successor wait on
/// its own descendant and close a cycle.
fn admission_schedule() -> Vec<(usize, usize)> {
    let mut slots = (0..CHAINS)
        .flat_map(|chain| {
            (0..TURNS_PER_CHAIN).map(move |turn| (fork_slot(chain) + turn, chain, turn))
        })
        .collect::<Vec<_>>();
    slots.sort_unstable();
    slots
        .into_iter()
        .map(|(_, chain, turn)| (chain, turn))
        .collect()
}

/// Admission slot of a chain's first turn: its fork parent's slot.
fn fork_slot(chain: usize) -> usize {
    match fork_parent(chain) {
        None => 0,
        Some((parent_chain, parent_turn)) => fork_slot(parent_chain) + parent_turn,
    }
}

/// `(parent_chain, parent_turn)` a chain forks from, or `None` for chain 0.
fn fork_parent(chain: usize) -> Option<(usize, usize)> {
    match chain {
        0 => None,
        1 => Some((0, 4)),
        2 => Some((0, 8)),
        3 => Some((0, 12)),
        4 => Some((1, 0)),
        5 => Some((0, 16)),
        6 => Some((2, 0)),
        7 => Some((0, 20)),
        _ => unreachable!("fixture chain index"),
    }
}

/// Blocks a chain's first turn shares with its fork parent.
fn chain_prefix_blocks(chain: usize) -> usize {
    match fork_parent(chain) {
        None => 4,
        Some((parent_chain, parent_turn)) => {
            if parent_chain == 0 {
                (parent_turn + 1) * 4
            } else {
                chain_prefix_blocks(parent_chain)
            }
        }
    }
}

/// Recorded start time of a chain's first turn: just after its fork parent.
fn chain_start_seconds(chain: usize) -> f64 {
    match fork_parent(chain) {
        None => 0.0,
        Some((parent_chain, parent_turn)) => {
            chain_start_seconds(parent_chain) + parent_turn as f64 * 0.75 + 0.1
        }
    }
}

/// Fixture-only adapter from the parsed documents to the lowering's typed input.
fn requests_from_documents(documents: &[Value]) -> Vec<RecordedRequest> {
    documents
        .iter()
        .enumerate()
        .map(|(index, document)| RecordedRequest {
            node_id: document["node_id"]
                .as_str()
                .expect("fixture node_id")
                .to_owned(),
            chain_id: document["chain_id"]
                .as_str()
                .expect("fixture chain_id")
                .to_owned(),
            turn_index: document["turn_index"].as_u64().expect("fixture turn") as usize,
            order: document["order"].as_u64().unwrap_or(index as u64) as usize,
            hash_ids: document["hash_ids"]
                .as_array()
                .expect("fixture hash_ids")
                .iter()
                .map(|hash| hash.as_i64().expect("fixture hash id") as i128)
                .collect(),
            input_tokens: document["input_tokens"].as_u64().expect("fixture input") as usize,
            output_tokens: document["output_tokens"].as_u64().expect("fixture output") as usize,
            start_seconds: document["start_seconds"].as_f64().expect("fixture start"),
            duration_seconds: document["duration_seconds"]
                .as_f64()
                .expect("fixture duration"),
            model: document["model"].as_str().map(str::to_owned),
            streaming: document["streaming"].as_bool().unwrap_or(false),
            ttft_seconds: document["ttft_seconds"].as_f64(),
            causal_parent_id: document["causal_parent_id"].as_str().map(str::to_owned),
            async_ancestors: HashSet::new(),
            max_tokens: document["max_tokens"].as_u64().expect("fixture max_tokens") as usize,
            extra_headers: HeaderList::new(),
            adapter_metadata: document["adapter_metadata"]
                .as_object()
                .map(|metadata| {
                    metadata
                        .iter()
                        .map(|(key, value)| (key.clone(), value.clone()))
                        .collect::<BTreeMap<_, _>>()
                })
                .unwrap_or_default(),
            explicit_tags: None,
            block_lens: None,
        })
        .collect()
}
