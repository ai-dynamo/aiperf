// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Measured scaling of `dag_jsonl` lowering with authored fork-chain depth.
//!
//! The cycle witness answers from a membership set in O(1) per expansion. A linear FORK chain nests one
//! `expand_conversation` per level; scanning the whole active ancestor path
//! before every recursive expansion (as `self.active_path.ordered.iter().any(..)`
//! would) would be O(depth) per level and O(depth^2) over the whole lowering.
//! These arms print the measured figures to compare against that bound.
//!
//! These are measurement arms, not assertions: they print one JSON line per
//! depth so a driver can compare runs. They are `#[ignore]`d because they are
//! slow at the top end and are not a correctness gate.

use std::time::Instant;

use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::graph_input_config::GraphInputConfig;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::input::compile_dag_jsonl_input;
use serde_json::{Value, json};

/// A linear FORK chain: conversation `i` forks to `i + 1`.
fn linear_fork_chain(depth: usize) -> Value {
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

/// A fork chain where every level forks to two children: the next chain level
/// and a terminal leaf. `depth` chain conversations plus `depth - 1` leaves.
fn binary_fork_chain(depth: usize) -> Value {
    let mut rows = Vec::with_capacity(depth * 2);
    for index in 0..depth {
        let mut turn = json!({
            "messages": [{"role": "user", "content": format!("level {index}")}],
        });
        let mut forks = Vec::new();
        if index + 1 < depth {
            forks.push(json!({"child": format!("chain-{}", index + 1)}));
            forks.push(json!({"child": format!("leaf-{index}")}));
        }
        if !forks.is_empty() {
            turn["forks"] = Value::Array(forks);
        }
        rows.push(json!({"session_id": format!("chain-{index}"), "turns": [turn]}));
        if index + 1 < depth {
            rows.push(json!({
                "session_id": format!("leaf-{index}"),
                "turns": [{"messages": [{"role": "user", "content": format!("leaf {index}")}]}],
            }));
        }
    }
    json!(rows)
}

async fn measure(label: &str, depth: usize, rows: Value) {
    let config = GraphInputConfig {
        load: LoadConfig::new(DatasetSource::Inline(rows)),
        root_limit: None,
    };
    let started = Instant::now();
    let bundle = compile_dag_jsonl_input(config, &TiktokenTokenizer::builtin())
        .await
        .expect("authored dag_jsonl must lower");
    let elapsed = started.elapsed();
    let nodes = bundle
        .programs
        .iter()
        .map(|program| program.profiling.graph.nodes.len())
        .sum::<usize>();
    eprintln!(
        "{{\"scenario\":\"{label}\",\"depth\":{depth},\"nodes\":{nodes},\
         \"elapsed_ms\":{:.3}}}",
        elapsed.as_secs_f64() * 1000.0
    );
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "measurement arm; prints dag_jsonl lowering scaling with fork-chain depth"]
async fn dag_jsonl_lowering_scales_with_fork_chain_depth() {
    for depth in [100usize, 1_000, 5_000, 10_000, 20_000, 40_000] {
        measure("linear_fork_chain", depth, linear_fork_chain(depth)).await;
    }
    for depth in [100usize, 1_000, 5_000, 10_000] {
        measure("binary_fork_chain", depth, binary_fork_chain(depth)).await;
    }
}
