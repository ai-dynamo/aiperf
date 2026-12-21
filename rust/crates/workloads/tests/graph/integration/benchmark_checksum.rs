// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Regression pins for the exact checksum implementation the calibration uses.

#[path = "../../../benches/graph/support/program_checksum.rs"]
mod program_checksum;

use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig, RowOrigin};
use aiperf_workloads::graph::dag_source::{DagJsonlSpawn, load_dag_jsonl_program};
use program_checksum::{bundle_checksum, program_checksum};
use serde_json::json;

#[tokio::test]
async fn compiled_bundle_fingerprint_covers_equal_length_segment_changes() {
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use aiperf_workloads::dataset::graph_input_config::GraphInputConfig;
    use aiperf_workloads::graph::input::compile_dag_jsonl_input;

    let tokenizer = TiktokenTokenizer::builtin();
    let mut bundles = Vec::new();
    for marker in ["left", "rght", "left"] {
        let load = LoadConfig::new(DatasetSource::Inline(json!([{
            "session_id": "root",
            "turns": [{
                "messages": [{"role": "user", "content": "q"}],
                "extra": {"marker": marker}
            }]
        }])));
        let config = GraphInputConfig {
            load,
            root_limit: None,
        };
        bundles.push(compile_dag_jsonl_input(config, &tokenizer).await.unwrap());
    }
    // Dense handles and byte-view shapes are identical; only the backing
    // request-body bytes differ. A count-only fold cannot distinguish it.
    assert_eq!(
        serde_json::to_vec(&bundles[0].programs).unwrap(),
        serde_json::to_vec(&bundles[1].programs).unwrap()
    );
    assert_eq!(bundles[0].segments.len(), bundles[1].segments.len());
    assert_ne!(bundle_checksum(&bundles[0]), bundle_checksum(&bundles[1]));
    assert_eq!(bundle_checksum(&bundles[0]), bundle_checksum(&bundles[2]));
}

#[tokio::test]
async fn variable_length_program_fields_have_unambiguous_boundaries() {
    let base = load_dag_jsonl_program(&LoadConfig::new(DatasetSource::Inline(json!([
        {"session_id":"root","turns":[{"messages":[{"role":"user","content":"q"}]}]}
    ]))))
    .await
    .unwrap();
    let mut left = base.clone();
    let mut right = base.clone();
    left.conversations[0].pre_session_spawns = vec!["ab".into(), "c".into()];
    right.conversations[0].pre_session_spawns = vec!["a".into(), "bc".into()];
    assert_ne!(program_checksum(&left), program_checksum(&right));

    let mut left = base.clone();
    let mut right = base.clone();
    left.conversations[0].origin = RowOrigin::Inline { index: 1 };
    left.conversations[0].session_id = "2ab".into();
    right.conversations[0].origin = RowOrigin::Inline { index: 12 };
    right.conversations[0].session_id = "ab".into();
    assert_ne!(program_checksum(&left), program_checksum(&right));

    let mut left = base.clone();
    let mut right = base.clone();
    left.conversations[0].turns[0].spawns.push(DagJsonlSpawn {
        children: vec!["ab".into(), "c".into()],
        join_at: None,
    });
    right.conversations[0].turns[0].spawns.push(DagJsonlSpawn {
        children: vec!["a".into(), "bc".into()],
        join_at: None,
    });
    assert_ne!(program_checksum(&left), program_checksum(&right));
    assert_eq!(program_checksum(&base), program_checksum(&base.clone()));
}
