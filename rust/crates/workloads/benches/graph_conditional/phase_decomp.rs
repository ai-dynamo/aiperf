// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase decomposition of the conditional-graph whole-load path.
//!
//! `AIPERF_COND_CORPUS=<path> cargo bench -p aiperf-workloads --bench graph_conditional_phase_decomp`
//!
//! The public entry point is one sequence of phases:
//!
//! 1. decode + raw-to-clean conversion (`parse_authored_graph`),
//! 2. prompt/program compilation (`compile_prompts`),
//! 3. per trace: branch resolution + taken-subgraph pruning (`resolve_and_prune`),
//! 4. per trace: replay fold + flat-graph emission (`fold_replay_and_emit`),
//! 5. segment-store freeze.
//!
//! This reports the allocation count and wall time of each phase, plus two
//! sub-phases of the fold that are trace-independent by construction: the
//! emitted LLM node map and the state channel map. The fold builds each of
//! them once per topology (or once per document, for the state map) and shares
//! it. The benchmark reconstructs them per trace to expose the cost of
//! independent construction without adding production instrumentation.
//!
//! Allocation counts are exact integers and are the primary evidence; wall time
//! is reported from probe-free passes because the counting probe serializes the
//! allocator's counters.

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
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::model::graph::model::{ChannelSpec, ExecutableGraphNode, GraphRecord, LlmNode};
use aiperf_core::segment_store::layered::LayeredSegmentBuilder;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::graph::conditional::{
    CompiledPrompts, StructuralValidationCache, compile_prompts, compile_state_map,
    fold_replay_and_emit, parse_authored_graph, resolve_and_prune,
};
use serde_json::Value;

#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

const ITERATIONS: usize = 40;

fn main() {
    let path = std::env::var("AIPERF_COND_CORPUS")
        .expect("AIPERF_COND_CORPUS must name an authored conditional-graph corpus");
    let bytes = std::fs::read(&path).expect("read the corpus");
    let tokenizer = TiktokenTokenizer::builtin();

    // Warm the tokenizer's one-time encode-path preparation before measuring.
    {
        let doc = parse_authored_graph(&bytes).expect("parse");
        let mut store = LayeredSegmentBuilder::new();
        let _ = compile_prompts(&doc.graph, &mut store, &tokenizer).expect("compile");
    }

    let parse = measure(|| {
        let doc = parse_authored_graph(&bytes).expect("parse");
        std::hint::black_box(&doc);
    });

    let doc = parse_authored_graph(&bytes).expect("parse");
    let traces = doc.traces.len();

    let compile = measure(|| {
        let mut store = LayeredSegmentBuilder::new();
        let prompts = compile_prompts(&doc.graph, &mut store, &tokenizer).expect("compile");
        std::hint::black_box(&prompts);
    });

    let mut store = LayeredSegmentBuilder::new();
    let prompts = compile_prompts(&doc.graph, &mut store, &tokenizer).expect("compile");

    let resolve = measure(|| {
        for trace in &doc.traces {
            let taken = resolve_and_prune(&doc.graph, trace, 0).expect("resolve");
            std::hint::black_box(&taken);
        }
    });

    let fold = measure(|| {
        let mut cache = StructuralValidationCache::default();
        for trace in &doc.traces {
            let taken = resolve_and_prune(&doc.graph, trace, 0).expect("resolve");
            let folded = fold_replay_and_emit(
                &taken,
                trace.clone(),
                &doc.graph.state,
                compile_state_map(&doc.graph.state),
                &prompts,
                &mut cache,
            )
            .expect("fold");
            std::hint::black_box(&folded);
        }
    });

    // The trace-independent sub-phases the fold rebuilds per trace. Mirrors
    // `fold_replay_and_emit`'s node and state map construction exactly.
    let node_map = measure(|| {
        for trace in &doc.traces {
            let taken = resolve_and_prune(&doc.graph, trace, 0).expect("resolve");
            let nodes = build_llm_nodes(&taken, &prompts);
            std::hint::black_box(&nodes);
        }
    });

    let state_map = measure(|| {
        for _ in &doc.traces {
            let map: BTreeMap<String, ChannelSpec> = doc
                .graph
                .state
                .iter()
                .map(|(name, spec)| {
                    (
                        name.clone(),
                        ChannelSpec {
                            channel_type: spec.channel_type,
                            reducer: spec.reducer,
                            unused_output: false,
                        },
                    )
                })
                .collect();
            std::hint::black_box(&map);
        }
    });

    let freeze = measure(|| {
        let mut store = LayeredSegmentBuilder::new();
        let _ = compile_prompts(&doc.graph, &mut store, &tokenizer).expect("compile");
        let frozen = store.freeze().expect("freeze");
        std::hint::black_box(&frozen);
    });

    println!(
        "{{\"corpus\":{path:?},\"traces\":{traces},\
         \"parse_alloc\":{},\"parse_ns\":{},\
         \"compile_alloc\":{},\"compile_ns\":{},\
         \"resolve_alloc\":{},\"resolve_ns\":{},\
         \"fold_alloc\":{},\"fold_ns\":{},\
         \"node_map_alloc\":{},\"node_map_ns\":{},\
         \"state_map_alloc\":{},\"state_map_ns\":{},\
         \"freeze_alloc\":{},\"freeze_ns\":{}}}",
        parse.0,
        parse.1,
        compile.0,
        compile.1,
        resolve.0,
        resolve.1,
        fold.0,
        fold.1,
        node_map.0,
        node_map.1,
        state_map.0,
        state_map.1,
        freeze.0,
        freeze.1,
    );
}

/// `(allocation_count, median_nanoseconds)` for one phase.
fn measure(mut run: impl FnMut()) -> (u64, u64) {
    // Allocation count: one probe pass; counts are exact and deterministic.
    let probe = AllocationProbe::start();
    run();
    let sample = probe.finish();
    // Wall time: probe-free passes, median.
    let mut samples = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        let start = Instant::now();
        run();
        samples.push(start.elapsed().as_nanos() as u64);
    }
    samples.sort_unstable();
    (sample.allocation_count, samples[samples.len() / 2])
}

/// Mirror of the fold's LLM node-map construction.
fn build_llm_nodes(
    taken: &aiperf_workloads::graph::conditional::TakenGraph<'_>,
    prompts: &CompiledPrompts,
) -> BTreeMap<String, ExecutableGraphNode> {
    let mut nodes: BTreeMap<String, ExecutableGraphNode> = BTreeMap::new();
    for (&id, node) in taken.nodes.iter() {
        let aiperf_workloads::graph::conditional::AuthoredNode::Llm(llm) = node else {
            continue;
        };
        let program = prompts.per_node.get(id).copied().expect("compiled prompt");
        let mut metadata = llm.metadata.clone();
        if llm.terminal_for_user {
            metadata.insert("terminal_for_user".to_string(), Value::Bool(true));
        }
        nodes.insert(
            id.to_string(),
            ExecutableGraphNode::Llm(LlmNode {
                output: llm.output.clone(),
                streaming: llm.streaming,
                inputs: llm.inputs.clone(),
                min_start_delay_us: llm.min_start_delay_us,
                max_tokens: llm.max_tokens,
                program,
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata,
            }),
        );
    }
    nodes
}

#[allow(dead_code)]
fn _assert_graph_record(_: &GraphRecord) {}
