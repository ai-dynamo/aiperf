// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wall-clock cost of graph inspection, the per-plan work behind
//! `aiperf graph validate` / `explain` / `visualize`, measured through its
//! public entry point `inspect_bundle`.
//!
//! This is a measurement arm, not a gate: it is `#[ignore]`d and prints one JSON
//! line per (shape, size). It lives under `tests/` rather than in a
//! `#[cfg(test)]` unit module because it times with the monotonic `Instant`,
//! which the workspace's unit-test virtual-time rule excludes
//! from the unit-test tree.
//!
//! **Comparing revisions is a two-executable comparison.** The arm calls only
//! the public `inspect_bundle`, so this file compiles unchanged against any
//! base commit that exposes it, and the base arm is that revision's real
//! `inspect_plan`, not a reconstruction of it: copy this file and its `mod`
//! line in `tests/integration.rs` into a checkout of the base commit, build
//! both executables, and interleave their runs. Every line carries a BLAKE3
//! checksum over the complete inspection output. It is asserted stable across
//! this run's iterations, and the baseline and current executables must print
//! the same checksum for every (shape, size), so a faster run cannot be a
//! different run.
//!
//! Two shapes are measured because readiness cost depends on wave structure: a
//! chain admits one node per wave (`n` waves), a star admits the hub and then
//! every leaf in one wave (2 waves).
//!
//! Only whole-inspection time is reported. Per-layer attribution (scheduler
//! build, readiness pass, topology walk) needs crate-private functions and is
//! not measured here.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use aiperf_core::model::graph::driver::TraceDriverSpec;
use aiperf_core::model::graph::input::{GraphInputBundle, GraphInputMetadata};
use aiperf_core::model::graph::model::{
    GraphRecord, GraphTracePlan, GraphTraceProgram, TraceRecord,
};
use aiperf_workloads::graph::inspect::{
    GraphBundleInspection, GraphInspectionOptions, ReadinessInspection, inspect_bundle,
};
use serde_json::{Map, Value, json};

const SIZES: [usize; 3] = [100, 1_000, 10_000];
const SAMPLES: usize = 9;

fn record(state: Map<String, Value>, nodes: Map<String, Value>, edges: Vec<Value>) -> GraphRecord {
    let document = json!({"state": state, "nodes": nodes, "edges": edges});
    serde_json::from_str(&document.to_string()).expect("the generated graph must decode")
}

fn messages_channel() -> Value {
    json!({"type": "messages", "reducer": "add_messages"})
}

/// A deep chain: `n_i` gates on `n_{i-1}`'s output, so the readiness wave
/// loop admits exactly one node per wave.
fn chain(n: usize) -> GraphRecord {
    let mut state = Map::new();
    let mut nodes = Map::new();
    let mut edges = vec![json!({"source": "START", "target": "n_000000"})];
    for i in 0..n {
        state.insert(format!("out_{i:06}"), messages_channel());
        let mut node = json!({"output": format!("out_{i:06}")});
        if i > 0 {
            node["inputs"] = json!([{"channel": format!("out_{:06}", i - 1), "count": 1}]);
            edges.push(json!({"source": format!("n_{:06}", i - 1), "target": format!("n_{i:06}")}));
        }
        nodes.insert(format!("n_{i:06}"), node);
    }
    edges.push(json!({"source": format!("n_{:06}", n - 1), "target": "END"}));
    record(state, nodes, edges)
}

/// A star: `hub` fans out to `n - 1` leaves that each gate on the hub's
/// output, so the readiness wave loop admits the hub and then every leaf in
/// one wave.
fn star(n: usize) -> GraphRecord {
    let mut state = Map::new();
    let mut nodes = Map::new();
    let mut edges = vec![json!({"source": "START", "target": "hub"})];
    state.insert("out_hub".into(), messages_channel());
    nodes.insert("hub".into(), json!({"output": "out_hub"}));
    for i in 1..n {
        let leaf = format!("leaf_{i:06}");
        state.insert(format!("out_{i:06}"), messages_channel());
        let node = json!({
            "output": format!("out_{i:06}"),
            "inputs": [{"channel": "out_hub", "count": 1}]
        });
        nodes.insert(leaf.clone(), node);
        edges.push(json!({"source": "hub", "target": leaf}));
        edges.push(json!({"source": leaf, "target": "END"}));
    }
    record(state, nodes, edges)
}

fn bundle(graph: GraphRecord) -> GraphInputBundle {
    let node_count = graph.llm_node_count();
    let program = GraphTraceProgram {
        report_session_num: None,
        request_identity: None,
        profiling: GraphTracePlan {
            graph,
            trace: TraceRecord {
                id: "t".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: Some(0),
        },
        warmup: None,
        environment: None,
        replay: None,
        driver: TraceDriverSpec::static_graph(),
    };
    GraphInputBundle {
        programs: vec![program],
        segments: Arc::new(aiperf_core::segment_store::LayeredSegmentStore::default()),
        metadata: GraphInputMetadata {
            format: "test".into(),
            root_count: 1,
            node_count,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    }
}

/// Content checksum over the complete inspection output.
fn checksum(inspection: &GraphBundleInspection) -> String {
    blake3::hash(format!("{inspection:?}").as_bytes())
        .to_hex()
        .to_string()
}

fn measure(shape: &str, n: usize, expected_waves: usize, bundle: &GraphInputBundle) {
    let options = GraphInspectionOptions::default();
    // The reference call also warms the allocator before the timed samples.
    let reference = inspect_bundle(bundle, options);
    match &reference.programs[0].profiling.readiness {
        ReadinessInspection::Available { waves } => {
            assert_eq!(waves.len(), expected_waves, "{shape} n={n}: wave count");
        }
        other => panic!("{shape} n={n}: inspection must render readiness waves, got {other:?}"),
    }
    let expected = checksum(&reference);

    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let started = Instant::now();
        let inspection = black_box(inspect_bundle(black_box(bundle), options));
        samples.push(started.elapsed());
        assert_eq!(
            checksum(&inspection),
            expected,
            "{shape} n={n}: every iteration must produce the same inspection"
        );
    }
    samples.sort_unstable();
    eprintln!(
        "{{\"shape\":\"{shape}\",\"n\":{n},\"samples\":{SAMPLES},\"min_ns\":{},\
         \"median_ns\":{},\"max_ns\":{},\"checksum\":\"{expected}\"}}",
        samples[0].as_nanos(),
        samples[SAMPLES / 2].as_nanos(),
        samples[SAMPLES - 1].as_nanos(),
    );
}

#[test]
#[ignore = "measurement instrument; run with --ignored --nocapture"]
fn inspection_cost() {
    for n in SIZES {
        measure("chain", n, n, &bundle(chain(n)));
        measure("star", n, 2, &bundle(star(n)));
    }
}
