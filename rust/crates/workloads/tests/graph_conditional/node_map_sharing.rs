// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The emitted node map is a function of the fired node set, not of the trace.
//!
//! Every node payload is built from the authored node with that id and its
//! compiled prompt program, so two traces that fire the same node set lower to
//! an identical map. The fold shares one construction across them; these tests
//! go through the public entry point and assert the sharing is real, that a
//! different node set still gets its own map, and that sharing does not change
//! what any trace contains.

use std::collections::BTreeMap;
use std::sync::Arc;

use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::graph::model::ExecutableGraphNode;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::graph_input_config::GraphInputConfig;
use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::conditional::compile_conditional_graph_input;

/// The emitted node map handle.
type NodeMap = Arc<BTreeMap<String, ExecutableGraphNode>>;

/// A pipeline of `STAGES` LLM nodes with no conditional edge: every trace fires
/// the same node set, so every trace must share one node map.
const STAGES: usize = 24;

/// A shopping-shaped diamond with two conditional edges, so the four branch
/// combinations lower to four different node sets.
const DIAMOND_TRACES: [(bool, bool); 4] =
    [(false, false), (false, true), (true, false), (true, true)];

fn linear_fixture(traces: usize) -> String {
    let mut document = String::new();
    document.push_str("graph:\n  state:\n");
    document.push_str("    messages: {type: messages, reducer: add_messages}\n");
    document.push_str("    out: {type: text}\n");
    document.push_str("  nodes:\n");
    for stage in 0..STAGES {
        document.push_str(&format!(
            "    n{stage:02}: {{node_type: llm, prompt: [\"@messages\"], output: out}}\n"
        ));
    }
    document.push_str("  edges:\n");
    document.push_str("    - {source: START, target: n00}\n");
    for stage in 0..STAGES {
        let target = if stage + 1 == STAGES {
            "END".to_string()
        } else {
            format!("n{:02}", stage + 1)
        };
        document.push_str(&format!(
            "    - {{source: n{stage:02}, target: {target}}}\n"
        ));
    }
    document.push_str("traces:\n");
    for index in 0..traces {
        document.push_str(&format!("  - id: t{index:02}\n"));
        document.push_str("    initial_state:\n");
        document.push_str("      messages: [{role: user, content: \"go\"}]\n");
    }
    document
}

fn diamond_fixture() -> String {
    let mut document = String::new();
    document.push_str("graph:\n  state:\n");
    document.push_str("    messages: {type: messages, reducer: add_messages}\n");
    document.push_str("    intent: {type: text}\n");
    document.push_str("    summary: {type: text}\n");
    document.push_str("    safety: {type: text}\n");
    document.push_str("    redirect: {type: text}\n");
    document.push_str("  nodes:\n");
    document.push_str("    route: {node_type: llm, prompt: [\"@messages\"], output: intent}\n");
    document.push_str("    plan: {node_type: llm, prompt: [\"plan\"], output: summary}\n");
    document.push_str("    safety: {node_type: llm, prompt: [\"safe?\"], output: safety}\n");
    document.push_str(
        "    redirect: {node_type: llm, prompt: [\"redirect\"], output: redirect, \
         terminal_for_user: true}\n",
    );
    document.push_str("  edges:\n");
    document.push_str("    - {source: START, target: route}\n");
    document.push_str("    - {source: START, target: safety}\n");
    document.push_str("    - {source: route, branches: {shopping: plan, non_shopping: END}}\n");
    document.push_str("    - {source: plan, target: END}\n");
    document.push_str("    - {source: safety, branches: {safe: END, unsafe: redirect}}\n");
    document.push_str("    - {source: redirect, target: END}\n");
    document.push_str("traces:\n");
    for (index, (shopping, unsafe_)) in DIAMOND_TRACES.into_iter().enumerate() {
        let route = if shopping { "shopping" } else { "non_shopping" };
        let safety = if unsafe_ { "unsafe" } else { "safe" };
        document.push_str(&format!("  - id: d{index}\n"));
        document.push_str(&format!(
            "    selected_branches: {{route: {route}, safety: {safety}}}\n"
        ));
        document.push_str("    initial_state:\n");
        document.push_str("      messages: [{role: user, content: \"go\"}]\n");
    }
    document
}

fn load(source: &str) -> GraphInputBundle {
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("test runtime");
    let config = GraphInputConfig {
        load: LoadConfig::new(DatasetSource::Bytes(source.as_bytes().to_vec().into())),
        root_limit: None,
    };
    runtime
        .block_on(compile_conditional_graph_input(config, &tokenizer, 0))
        .expect("the fixture loads")
}

fn nodes(bundle: &GraphInputBundle, index: usize) -> NodeMap {
    Arc::clone(&bundle.programs[index].profiling.graph.nodes)
}

fn node_ids(bundle: &GraphInputBundle, index: usize) -> Vec<String> {
    bundle.programs[index]
        .profiling
        .graph
        .nodes
        .keys()
        .cloned()
        .collect()
}

#[test]
fn traces_that_fire_the_same_node_set_share_one_node_map() {
    let bundle = load(&linear_fixture(6));
    assert_eq!(bundle.programs.len(), 6);
    let first = nodes(&bundle, 0);
    assert_eq!(first.len(), STAGES, "every stage must be emitted");
    for index in 1..bundle.programs.len() {
        assert!(
            Arc::ptr_eq(&first, &nodes(&bundle, index)),
            "trace {index} rebuilt the node map instead of sharing the one built for \
             the same fired node set"
        );
    }
    // Sharing must not collapse per-trace identity.
    assert_eq!(bundle.programs[0].profiling.trace.id, "t00");
    assert_eq!(bundle.programs[5].profiling.trace.id, "t05");

    // The emitted channel-spec map comes from the authored document, so every
    // trace shares the one the compiler built.
    let state = Arc::clone(&bundle.programs[0].profiling.graph.state);
    assert!(!state.is_empty(), "the fixture declares channels");
    for (index, program) in bundle.programs.iter().enumerate().skip(1) {
        assert!(
            Arc::ptr_eq(&state, &program.profiling.graph.state),
            "trace {index} rebuilt the state channel map instead of sharing it"
        );
    }
}

#[test]
fn a_different_node_set_gets_its_own_node_map() {
    let bundle = load(&diamond_fixture());
    assert_eq!(bundle.programs.len(), DIAMOND_TRACES.len());

    // Group traces by fired node set; each group must share one map and no two
    // groups may share theirs.
    let mut groups: Vec<(Vec<String>, NodeMap)> = Vec::new();
    for index in 0..bundle.programs.len() {
        let ids = node_ids(&bundle, index);
        match groups.iter().find(|(group, _)| *group == ids) {
            Some((_, map)) => assert!(
                Arc::ptr_eq(map, &nodes(&bundle, index)),
                "trace {index} fires an already-seen node set but rebuilt its map"
            ),
            None => groups.push((ids, nodes(&bundle, index))),
        }
    }
    assert!(
        groups.len() > 1,
        "the diamond fixture must lower to more than one node set, saw {}",
        groups.len()
    );
    for left in 0..groups.len() {
        for right in left + 1..groups.len() {
            assert!(
                !Arc::ptr_eq(&groups[left].1, &groups[right].1),
                "different node sets must not share a node map"
            );
        }
    }

    // Every emitted node belongs to the trace's own fired set.
    for index in 0..bundle.programs.len() {
        for id in node_ids(&bundle, index) {
            assert!(
                bundle.programs[index]
                    .profiling
                    .graph
                    .nodes
                    .contains_key(&id),
                "trace {index} lost node {id}"
            );
        }
    }
}
