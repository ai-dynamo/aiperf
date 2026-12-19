// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored `dag_jsonl` chain depth must not be limited by the caller's stack.
//!
//! `lower_catalog`'s `expand_conversation` -> `expand_conversation_inner` ->
//! `expand_branch` recursion runs once per authored conversation-chain level.
//! The lowering stack is sized from the catalog's own chain depth. On the
//! caller's stack, a chain deep enough to exhaust it would abort the process
//! (`has overflowed its stack`, exit 134) instead of returning a graph, while
//! the identical topology authored as `conditional_graph` validates fine, so
//! the two graph formats would disagree on what depth they can handle.

use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::graph_input_config::GraphInputConfig;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::input::compile_dag_jsonl_input;
use serde_json::{Value, json};

/// Depth chosen to exceed the caller-stack abort threshold: measured between 950
/// levels (exit 0) and 1000 levels (exit 134) on an 8 MiB main-thread stack,
/// and far past a `std::thread` default of 2 MiB.
const DEEP_CHAIN: usize = 1_000;

async fn lower(value: Value) -> GraphInputBundle {
    compile_dag_jsonl_input(
        GraphInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(value)),
            root_limit: None,
        },
        &TiktokenTokenizer::builtin(),
    )
    .await
    .expect("authored dag_jsonl must lower")
}

/// One linear FORK chain of `depth` conversations, each forking to the next.
fn fork_chain(depth: usize) -> Value {
    let rows = (0..depth)
        .map(|index| {
            let mut turn = json!({
                "messages": [{"role": "user", "content": format!("level {index}")}],
            });
            if index + 1 < depth {
                turn["forks"] = json!([{"child": format!("chain-{}", index + 1)}]);
            }
            json!({"session_id": format!("chain-{index}"), "turns": [turn]})
        })
        .collect::<Vec<_>>();
    json!(rows)
}

/// LLM nodes the lowering emitted for the authored chain conversations.
fn chain_nodes(bundle: &GraphInputBundle) -> usize {
    bundle
        .programs
        .iter()
        .flat_map(|program| program.profiling.graph.nodes.values())
        .filter(|node| {
            node.metadata()
                .and_then(|metadata| metadata.get("conversation_id"))
                .and_then(Value::as_str)
                .is_some_and(|id| id.starts_with("chain-"))
        })
        .count()
}

#[tokio::test]
async fn deep_fork_chain_lowers_instead_of_overflowing_the_stack() {
    let bundle = lower(fork_chain(DEEP_CHAIN)).await;
    assert_eq!(bundle.metadata.format, "dag_jsonl");
    assert_eq!(bundle.programs.len(), 1);
    assert_eq!(chain_nodes(&bundle), DEEP_CHAIN);
    assert!(
        aiperf_core::model::graph::validate::validate(&bundle.programs[0].profiling.graph)
            .is_empty(),
        "the deep chain must lower to a valid graph, not merely avoid the abort"
    );
}

#[tokio::test]
async fn shallow_fork_chain_still_lowers() {
    // The control: a chain below the inline threshold keeps taking the
    // caller's-stack path and lowers identically.
    let bundle = lower(fork_chain(3)).await;
    assert_eq!(chain_nodes(&bundle), 3);
    assert!(
        aiperf_core::model::graph::validate::validate(&bundle.programs[0].profiling.graph)
            .is_empty()
    );
}
