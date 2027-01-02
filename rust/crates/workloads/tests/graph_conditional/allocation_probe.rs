// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Allocation-baseline guard for the conditional-graph load path.
//!
//! A trace's recorded `replay_outputs` are the dominant field of an authored
//! conditional-graph document. Folding a trace must **move** those decoded
//! payloads into the emitted `TraceRecord.initial_state`; cloning them
//! duplicates the largest part of the document once per trace. This probe pins
//! the whole load's allocation count through the public entry point, so a
//! clone of the payloads fails here rather than only in the bench receipt.
//!
//! Allocation *counts* are exact integers and do not depend on the system
//! allocator, so the bound is portable across the supported targets. The
//! counting allocator is the integration binary's one allocator
//! (`tests/integration.rs`).

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::graph_input_config::GraphInputConfig;
use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::conditional::compile_conditional_graph_input;

/// Recorded replay nodes in the probe fixture. Each carries a payload of
/// [`OBJECTS_PER_PAYLOAD`] objects, so the clone this probe forbids is a
/// measurable share of the whole load.
const REPLAY_NODES: usize = 24;
const OBJECTS_PER_PAYLOAD: usize = 16;

/// Upper bound on one warm load of the probe fixture.
///
/// Measured 44 828 allocations when payloads move into the emitted plan;
/// cloning every recorded payload instead allocates 47 924.
const MAX_LOAD_ALLOCATIONS: u64 = 46_000;

fn fixture() -> String {
    let mut document = String::new();
    document.push_str("graph:\n  state:\n");
    document.push_str("    out: {type: text}\n");
    document.push_str("    results: {type: json}\n");
    document.push_str("  nodes:\n");
    document.push_str("    llm: {node_type: llm, prompt: [\"go\"], output: out}\n");
    for index in 0..REPLAY_NODES {
        document.push_str(&format!(
            "    rp{index:03}: {{node_type: replay, outputs: [results], duration_ms: 1}}\n"
        ));
    }
    document.push_str("  edges:\n");
    document.push_str("    - {source: START, target: llm}\n");
    document.push_str("    - {source: llm, target: rp000}\n");
    for index in 0..REPLAY_NODES {
        let target = if index + 1 == REPLAY_NODES {
            "END".to_string()
        } else {
            format!("rp{:03}", index + 1)
        };
        document.push_str(&format!(
            "    - {{source: rp{index:03}, target: {target}}}\n"
        ));
    }
    document.push_str("traces:\n  - id: probe\n    replay_outputs:\n");
    for index in 0..REPLAY_NODES {
        document.push_str(&format!("      rp{index:03}: {{results: ["));
        for object in 0..OBJECTS_PER_PAYLOAD {
            if object > 0 {
                document.push_str(", ");
            }
            document.push_str(&format!(
                "{{title: \"result {index}-{object}\", url: \"https://example.invalid/{index}/{object}\", \
note: \"recorded tool payload {index}-{object}\"}}"
            ));
        }
        document.push_str("]}\n");
    }
    document
}

fn load(
    runtime: &tokio::runtime::Runtime,
    source: &[u8],
    tokenizer: &TiktokenTokenizer,
) -> GraphInputBundle {
    let config = GraphInputConfig {
        load: LoadConfig::new(DatasetSource::Bytes(source.to_vec().into())),
        root_limit: None,
    };
    runtime
        .block_on(compile_conditional_graph_input(config, tokenizer, 0))
        .expect("the probe fixture loads")
}

#[test]
fn replay_payloads_move_into_the_emitted_plan_without_a_clone() {
    let source = fixture();
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("probe runtime");

    // Warm the tokenizer's one-time encode-path preparation, mirroring the
    // product: the measured load takes the linear-time path.
    let _ = load(&runtime, source.as_bytes(), &tokenizer);

    let probe = AllocationProbe::start();
    let bundle = load(&runtime, source.as_bytes(), &tokenizer);
    let sample = probe.finish();

    // Every recorded payload reached the emitted plan, so the bound below is
    // measuring the fold that produced it rather than an empty trace.
    assert_eq!(bundle.programs.len(), 1);
    let seeded = &bundle.programs[0].profiling.trace.initial_state;
    assert_eq!(seeded.len(), 1);
    let results = seeded["results"]
        .as_array()
        .expect("recorded array payload");
    assert_eq!(results.len(), OBJECTS_PER_PAYLOAD);
    assert_eq!(
        results[0]["title"],
        format!("result {}-0", REPLAY_NODES - 1),
        "the last replay node's recorded payload seeds the channel"
    );

    assert!(
        sample.allocation_count <= MAX_LOAD_ALLOCATIONS,
        "the conditional-graph load allocated {} times, past the measured bound of \
         {MAX_LOAD_ALLOCATIONS}; recorded replay payloads must move into the emitted \
         plan rather than be cloned",
        sample.allocation_count,
    );
}
