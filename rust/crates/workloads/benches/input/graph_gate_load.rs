// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-load receipt for the graph execution boundary's refusal pass.
//!
//! `cargo bench -p aiperf-workloads --features alloc-probe --bench input_graph_gate_load`
//!
//! One invocation loads one authored corpus through the product execution entry
//! point, [`load_execution_graph_input`] — the adapter pass *and* the boundary's
//! [`validate_lowered_bundle`] pass — and reports the allocation receipt for
//! that single load. That is the unit this bench exists to measure: the adapter
//! crates have their own `load_speed` benches, which stop at
//! `compile_*_input` and therefore cannot see the boundary pass at all.
//!
//! # One load per process
//!
//! The load is performed exactly once per process, so the sampled unit is the
//! process: the harness runs this binary fresh per sample and takes the median
//! across samples. A second load in the same process would read a warm page
//! cache with different allocator state.
//!
//! # Instrument
//!
//! `allocation_count` and `allocated_bytes` come from the product instrument:
//! `AIPERF_DATASET_ALLOCATIONS` makes [`DatasetLoadTimingRecorder`] open one
//! process-global interval around the load, and the installed
//! [`CountingAllocator`] feeds the same counter a measured `aiperf profile`
//! load uses. `nanoseconds` is reported for orientation only and is perturbed
//! by the active counter; the harness takes `process_wall` around the whole
//! process for the lead wall-clock metric.
//!
//! `checksum` folds over the loaded content, so two builds can be proven to
//! load identical graphs. A change that alters the produced graph fails the
//! harness's checksum comparison instead of silently reporting a smaller
//! allocation count.
//!
//! # Inputs
//!
//! `AIPERF_GATE_BENCH_FORMAT` is `dag_jsonl` or `aiperf_trace`.
//! `AIPERF_GATE_BENCH_PATH` names the corpus file.
//! `AIPERF_GATE_BENCH_GENERATE_TRACE=<path>` writes a synthetic
//! `aiperf.trace.v1` corpus and exits, so a lane can build its fixture without
//! a network fetch.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::path::Path;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::COUNTING_ALLOCATOR_INSTALLED;
use aiperf_core::host_probe::test_util::CountingAllocator;
use aiperf_core::host_probe::test_util::ProcessGlobal;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::dataset_timing::DATASET_ALLOCATIONS_ENV;
use aiperf_workloads::dataset::dataset_timing::DatasetLoadTimingRecorder;
use aiperf_workloads::dataset::dataset_timing::LoadContentIdentity;
use aiperf_workloads::dataset::dataset_timing::LoadSource;
use aiperf_workloads::dataset::dataset_timing::dataset_allocations_requested;
use aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver;
use aiperf_workloads::input::graph_input::GraphInputContext;
use aiperf_workloads::input::graph_input::GraphInputExecutionPolicy;
use aiperf_workloads::input::graph_input::load_execution_graph_input;
use serde_json::Value;
use serde_json::json;
use serde_json::value::RawValue;

// The product instrument opens a process-global interval and reads the same
// counter this allocator feeds. `ProcessGlobal` because a load may fan out over
// the rayon pool.
#[global_allocator]
static ALLOCATOR: CountingAllocator<ProcessGlobal> = CountingAllocator::new();

/// Sessions in the generated `aiperf.trace.v1` fixture.
const TRACE_SESSIONS: u64 = 400;
/// Subagent chains in each generated session.
const CHAINS: u64 = 5;
/// Turns per chain.
const TURNS: u64 = 10;
/// Recorded cache-block size.
const BLOCK_SIZE: u64 = 16;
/// Recorded model identity.
const MODEL: &str = "claude-sonnet-4-5-20250929";

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }

    if let Ok(destination) = std::env::var("AIPERF_GATE_BENCH_GENERATE_TRACE") {
        generate_trace_corpus(Path::new(&destination));
        return;
    }

    let format = std::env::var("AIPERF_GATE_BENCH_FORMAT")
        .unwrap_or_else(|_| panic!("AIPERF_GATE_BENCH_FORMAT must be dag_jsonl or aiperf_trace"));
    let path = std::env::var("AIPERF_GATE_BENCH_PATH")
        .unwrap_or_else(|_| panic!("AIPERF_GATE_BENCH_PATH must name the corpus file"));

    let document = json!({
        "type": "file",
        "format": format,
        "sampling": "sequential",
        "path": path,
    });
    let raw = RawValue::from_string(document.to_string()).expect("authored input is valid JSON");

    let tokenizer = TiktokenTokenizer::builtin();
    // A fixed run seed makes the loaded content a function of the corpus, so
    // the checksum can prove two builds produced the same graph. With `None`
    // the recorded adapters draw their content seed per process and neither the
    // checksum nor the allocation count is reproducible.
    let context = GraphInputContext {
        tokenizer: &tokenizer,
        run_random_seed: Some(42),
        load_timing: None,
    };
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("benchmark runtime");

    // A count is only a measurement if an allocator can observe it and a
    // recorder was asked to take it. Written as `if`/`panic!` so
    // `clippy::assertions_on_constants` does not reject the bench build.
    if !COUNTING_ALLOCATOR_INSTALLED {
        panic!("this build has no counting allocator; build with --features alloc-probe");
    }
    assert!(
        dataset_allocations_requested(),
        "{DATASET_ALLOCATIONS_ENV} must be set: the allocation receipt is taken \
         by the product instrument, not by this binary"
    );

    let recorder = DatasetLoadTimingRecorder::real();
    recorder.note_source(LoadSource {
        kind: "local_file",
        path: Some(path.clone()),
        is_remote_ref: false,
        resolved_path: None,
        name: None,
        seed: None,
        content: LoadContentIdentity::for_local_file(Path::new(&path)),
    });

    let start = Instant::now();
    let prepared = runtime
        .block_on(load_execution_graph_input(
            &resolver,
            &raw,
            &context,
            "chat",
            GraphInputExecutionPolicy::default(),
            Some(&recorder),
        ))
        .expect("the authored corpus loads");
    let elapsed = start.elapsed();
    let timings = recorder.finish();

    let total = timings
        .allocation_total
        .expect("an active allocation interval always records a total");

    let bundle = &prepared.bundle;
    assert!(
        !bundle.programs.is_empty(),
        "corpus must lower to at least one root"
    );
    let checksum = checksum(bundle);

    println!(
        "{{\"format\":\"{format}\",\"samples\":1,\
         \"allocation_count\":{},\"allocated_bytes\":{},\"nanoseconds\":{},\
         \"roots\":{},\"nodes\":{},\"checksum\":\"{:016x}\",\
         \"threads_observed\":{},\
         \"timing_collected\":{},\"allocation_instrument\":{},\"load_index\":{}}}",
        total.count,
        total.bytes,
        elapsed.as_nanos() as u64,
        bundle.metadata.root_count,
        bundle.metadata.node_count,
        checksum,
        timings.threads_observed,
        timings.timing_collected,
        COUNTING_ALLOCATOR_INSTALLED,
        timings.load_index,
    );
}

/// Write a synthetic `aiperf.trace.v1` corpus of [`TRACE_SESSIONS`] sessions.
fn generate_trace_corpus(destination: &Path) {
    let mut out = Vec::new();
    for session in 0..TRACE_SESSIONS {
        out.extend(
            serde_json::to_vec(&trace_document(session))
                .expect("encode the fixture aiperf.trace.v1 session"),
        );
        out.push(b'\n');
    }
    std::fs::write(destination, out).expect("write the generated trace corpus");
}

fn block_id(session: u64, chain: u64, slot: u64, turn: u64) -> u64 {
    session * 1_000_000_000 + chain * 1_000_000 + slot * 1_000 + turn + 1
}

/// One `aiperf.trace.v1` session: a main chain plus subagent chains sharing a
/// growing prompt prefix, with realistic timing, usage and graph payloads.
fn trace_document(session: u64) -> Value {
    let session_id = 10_007_u64 + session;
    let mut segments: Vec<Value> = Vec::new();
    let mut calls: Vec<Value> = Vec::new();
    let mut clock_ms = 0.0_f64;

    for chain in 0..CHAINS {
        let agent_id = (chain > 0).then_some(2_000 + session * 1_000 + chain);
        let parent_agent_id = match chain {
            0 | 1 => None,
            other => Some(2_000 + session * 1_000 + other - 1),
        };

        let system = segments.len();
        segments.push(json!({
            "role": "system",
            "kind": ["system"],
            "hash_ids": [block_id(session, chain, 0, 0), block_id(session, chain, 0, 1)],
            "tokens": 2 * BLOCK_SIZE,
        }));
        let mut prefix: Vec<usize> = vec![system];
        let mut previous_call: Option<usize> = None;

        for turn in 0..TURNS {
            let user = segments.len();
            segments.push(json!({
                "role": "user",
                "kind": ["text"],
                "hash_ids": [
                    block_id(session, chain, 1, turn),
                    block_id(session, chain, 2, turn),
                    block_id(session, chain, 3, turn),
                ],
                "tokens": 3 * BLOCK_SIZE - 7,
            }));
            let assistant = segments.len();
            segments.push(json!({
                "role": "assistant",
                "kind": ["response"],
                "hash_ids": [block_id(session, chain, 4, turn), block_id(session, chain, 5, turn)],
                "tokens": 2 * BLOCK_SIZE,
                "tool_calls": [{"id": format!("toolu_{chain}_{turn}"), "name": "read_file"}],
            }));
            prefix.push(user);

            let call_index = calls.len();
            clock_ms += 1_250.0;
            let mut call = json!({
                "ts": clock_ms,
                "model": MODEL,
                "ttft_ms": 180.0 + (turn as f64) * 3.5,
                "e2e_latency_ms": 1_400.0 + (turn as f64) * 11.0,
                "segment_refs": prefix,
                "response_refs": [assistant],
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 96 + turn,
                    "cache_read_input_tokens": 512,
                },
                "agent_id": agent_id,
                "parent_agent_id": parent_agent_id,
            });
            if let Some(previous) = previous_call {
                call["previous_ref"] = json!(previous);
            }
            if turn % 5 == 0 {
                call["request_kind"] = json!("chat");
            }
            calls.push(call);
            previous_call = Some(call_index);
            prefix.push(assistant);

            if turn % 2 == 1 {
                let tool = segments.len();
                segments.push(json!({
                    "role": "tool",
                    "kind": ["tool_result"],
                    "hash_ids": [block_id(session, chain, 6, turn), block_id(session, chain, 7, turn)],
                    "tokens": 2 * BLOCK_SIZE - 2,
                }));
                prefix.push(tool);
            }
        }
    }

    json!({
        "schema": "aiperf.trace.v1",
        "session_id": session_id,
        "block_size": BLOCK_SIZE,
        "source_metadata": {
            "provider": "anthropic",
            "generator": "aiperf-trace-capture",
            "models": [MODEL],
            "tool_count": 12,
        },
        "hash_id_salt": session_id,
        "time_anchor_ms": 1_760_000_000_000_u64,
        "segments": segments,
        "inference_calls": calls,
        "role_counts": {"system": CHAINS, "user": CHAINS * TURNS},
        "meta": {"agent_count": CHAINS, "turn_seconds": 1.25},
    })
}

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fold_bytes(mut digest: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        digest ^= u64::from(*byte);
        digest = digest.wrapping_mul(FNV_PRIME);
    }
    digest
}

fn fold_usize(digest: u64, value: usize) -> u64 {
    fold_bytes(digest, &(value as u64).to_le_bytes())
}

fn fold_optional_float(digest: u64, value: Option<f64>) -> u64 {
    match value {
        Some(value) => fold_bytes(digest, &value.to_bits().to_le_bytes()),
        None => fold_bytes(digest, &[0xff]),
    }
}

/// Stable 64-bit fold over the loaded graph content.
fn checksum(bundle: &GraphInputBundle) -> u64 {
    let mut digest = fold_bytes(FNV_OFFSET_BASIS, bundle.metadata.format.as_bytes());
    digest = fold_usize(digest, bundle.metadata.root_count);
    digest = fold_usize(digest, bundle.metadata.node_count);

    for program in &bundle.programs {
        let graph = &program.profiling.graph;
        digest = fold_bytes(digest, program.profiling.trace.id.as_bytes());
        for (node_id, node) in graph.nodes.iter() {
            digest = fold_bytes(digest, node_id.as_bytes());
            digest = fold_bytes(
                digest,
                &serde_json::to_vec(node).expect("serialize a loaded graph node"),
            );
        }
        for edge in &graph.edges {
            digest = fold_bytes(digest, edge.source.as_bytes());
            digest = fold_bytes(digest, edge.target.as_bytes());
            digest = fold_optional_float(digest, edge.delay_after_predecessor_us);
            digest = fold_optional_float(digest, edge.min_start_delay_us);
            digest = fold_optional_float(digest, edge.delay_after_predecessor_start_us);
            digest = fold_optional_float(digest, edge.delay_after_predecessor_first_token_us);
        }
    }

    let mut payloads: Vec<u64> = bundle
        .segments
        .handles()
        .map(|handle| {
            let mut payload = FNV_OFFSET_BASIS;
            if let Some(node) = bundle.segments.node(handle) {
                payload = fold_bytes(payload, node.role().unwrap_or_default().as_bytes());
                payload = fold_usize(payload, node.token_count().unwrap_or(0));
                if let Some(view) = node.bytes
                    && let Ok(bytes) = bundle.segments.bytes(view)
                {
                    payload = fold_bytes(payload, bytes);
                }
            }
            payload
        })
        .collect();
    payloads.sort_unstable();
    for payload in payloads {
        digest = fold_bytes(digest, &payload.to_le_bytes());
    }
    digest
}
