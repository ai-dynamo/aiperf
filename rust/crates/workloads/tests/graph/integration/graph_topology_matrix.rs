// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Diagnostic matrix: what `dag_jsonl` lowering accepts and refuses.
//!
//! Each arm drives one authored topology through the same public entry point a
//! run uses (`compile_dag_jsonl_input`) and prints whether it was accepted and,
//! when refused, the retained cause. It is a measurement arm, not a gate: the
//! point is to record the actual accept/refuse decision per topology rather
//! than to assert one.

use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::graph_input_config::GraphInputConfig;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::input::compile_dag_jsonl_input;
use serde_json::{Value, json};

async fn drive(label: &str, rows: Value) {
    let config = GraphInputConfig {
        load: LoadConfig::new(DatasetSource::Inline(rows)),
        root_limit: None,
    };
    let outcome = compile_dag_jsonl_input(config, &TiktokenTokenizer::builtin()).await;
    match outcome {
        Ok(bundle) => {
            let nodes = bundle
                .programs
                .iter()
                .map(|program| program.profiling.graph.nodes.len())
                .sum::<usize>();
            let issues = bundle
                .programs
                .iter()
                .flat_map(|program| {
                    aiperf_workloads::graph::validate::validate_detailed(&program.profiling.graph)
                })
                .map(|issue| issue.code)
                .collect::<Vec<_>>();
            eprintln!(
                "{{\"topology\":\"{label}\",\"accepted\":true,\"roots\":{},\"nodes\":{nodes},\
                 \"issues\":{issues:?}}}",
                bundle.programs.len()
            );
        }
        Err(error) => {
            eprintln!(
                "{{\"topology\":\"{label}\",\"accepted\":false,\"cause\":{}}}",
                serde_json::to_string(&error.to_string()).unwrap()
            );
        }
    }
}

fn one_turn(session: &str, content: &str) -> Value {
    json!({"session_id": session, "turns": [{"messages": [{"role": "user", "content": content}]}]})
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "diagnostic matrix; prints the accept/refuse decision per authored topology"]
async fn dag_jsonl_topology_matrix() {
    // Single node.
    drive("single_node", json!([one_turn("only", "hello")])).await;

    // Empty source.
    drive("empty_source", json!([])).await;

    // Cycle: a -> b -> a.
    drive(
        "cycle_a_b_a",
        json!([
            {"session_id": "a", "turns": [{"messages": [{"role": "user", "content": "a"}],
                                           "forks": [{"child": "b"}]}]},
            {"session_id": "b", "turns": [{"messages": [{"role": "user", "content": "b"}],
                                           "forks": [{"child": "a"}]}]},
        ]),
    )
    .await;

    // Self-loop: a -> a.
    drive(
        "self_loop_a_a",
        json!([
            {"session_id": "a", "turns": [{"messages": [{"role": "user", "content": "a"}],
                                           "forks": [{"child": "a"}]}]},
        ]),
    )
    .await;

    // Duplicate fork edge: a forks to b twice.
    drive(
        "duplicate_fork_edge",
        json!([
            {"session_id": "a", "turns": [{"messages": [{"role": "user", "content": "a"}],
                                           "forks": [{"child": "b"}, {"child": "b"}]}]},
            one_turn("b", "b"),
        ]),
    )
    .await;

    // Edge to a conversation that does not exist.
    drive(
        "fork_to_unknown_child",
        json!([
            {"session_id": "a", "turns": [{"messages": [{"role": "user", "content": "a"}],
                                           "forks": [{"child": "ghost"}]}]},
        ]),
    )
    .await;

    // Diamond: a forks to b and c; both fork to d.
    drive(
        "diamond_a_bc_d",
        json!([
            {"session_id": "a", "turns": [{"messages": [{"role": "user", "content": "a"}],
                                           "forks": [{"child": "b"}, {"child": "c"}]}]},
            {"session_id": "b", "turns": [{"messages": [{"role": "user", "content": "b"}],
                                           "forks": [{"child": "d"}]}]},
            {"session_id": "c", "turns": [{"messages": [{"role": "user", "content": "c"}],
                                           "forks": [{"child": "d"}]}]},
            one_turn("d", "d"),
        ]),
    )
    .await;

    // Negative per-turn delay.
    drive(
        "negative_delay",
        json!([{"session_id": "a", "turns": [{"messages": [{"role": "user", "content": "a"}],
                                              "delay": -5.0}]}]),
    )
    .await;

    // Per-turn delay too large to fit signed i64 nanoseconds once converted.
    // JSON cannot carry NaN or Infinity, so a non-finite authored delay is not
    // reachable through this input surface at all; the out-of-range arm is.
    drive(
        "out_of_range_delay",
        json!([{"session_id": "a", "turns": [{"messages": [{"role": "user", "content": "a"}],
                                              "delay": 1e300}]}]),
    )
    .await;

    // Zero delay.
    drive(
        "zero_delay",
        json!([{"session_id": "a", "turns": [{"messages": [{"role": "user", "content": "a"}],
                                              "delay": 0.0}]}]),
    )
    .await;

    // Duplicate session id.
    drive(
        "duplicate_session_id",
        json!([one_turn("dup", "one"), one_turn("dup", "two")]),
    )
    .await;
}
