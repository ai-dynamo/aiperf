// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serialization transports only a graph's prompt and channel-name closure.

use std::collections::BTreeMap;
use std::sync::Arc;

use aiperf_core::model::graph::model::{GraphRecord, LlmNode};
use aiperf_core::segment_store::program::body::ContiguousBody;
use aiperf_core::segment_store::program::{
    Hole, ProgramBuilder, ProgramId, PromptCounts, PromptItem, SpliceKey, SpliceSource,
};
use aiperf_core::segment_store::{LayeredSegmentBuilder, SegmentStore};
use bytes::Bytes;

struct Replies;

impl SpliceSource for Replies {
    fn wires(&self, key: SpliceKey) -> &[Bytes] {
        assert_eq!(key, SpliceKey(0));
        &[]
    }

    fn counts(&self, _: SpliceKey) -> PromptCounts {
        PromptCounts::default()
    }

    fn hole_values(&self, key: SpliceKey) -> &[Bytes] {
        assert_eq!(key, SpliceKey(1));
        static VALUES: [Bytes; 1] = [Bytes::from_static(b"live")];
        &VALUES
    }
}

fn node(program: ProgramId) -> LlmNode {
    let mut node: LlmNode = serde_json::from_value(serde_json::json!({"output":"reply"})).unwrap();
    node.program = program;
    node
}

#[test]
fn placement_remaps_prefixes_splices_and_holes_without_changing_prompt_bytes() {
    let mut store = LayeredSegmentBuilder::new();
    let message = store
        .intern_raw(Bytes::from_static(br#"{"role":"user","content":"name"}"#))
        .unwrap();
    let view = (store).view(message).unwrap();
    let mut programs = ProgramBuilder::new();
    programs
        .node(None, &[PromptItem::Splice(SpliceKey(0))], 0, 0, &store)
        .unwrap();
    let prefix = programs
        .node(None, &[PromptItem::Seg(view)], 7, 2, &store)
        .unwrap();
    let leaf = programs
        .node(
            Some(prefix),
            &[
                PromptItem::Splice(SpliceKey(2)),
                PromptItem::Patched {
                    wire: view,
                    holes: vec![Hole {
                        range: 26..30,
                        value: 0,
                    }]
                    .into_boxed_slice(),
                    from: SpliceKey(4),
                },
            ],
            3,
            1,
            &store,
        )
        .unwrap();
    let graph = GraphRecord {
        programs: programs.finish(),
        program_channels: Arc::new(vec![
            "unrelated".into(),
            "unused".into(),
            "reply".into(),
            "unused2".into(),
            "ids".into(),
        ]),
        nodes: BTreeMap::from([
            ("first".into(), node(prefix).into()),
            ("last".into(), node(leaf).into()),
            ("empty".into(), node(ProgramId::EMPTY).into()),
        ])
        .into(),
        ..GraphRecord::default()
    };
    let encoded = serde_json::to_vec(&graph).unwrap();
    let placed: GraphRecord = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(placed.programs.len(), 2);
    assert_eq!(placed.program_channels.as_ref(), &["reply", "ids"]);
    let placed_leaf = placed.nodes["last"].as_llm().unwrap().program;
    let placed_prefix = placed.nodes["first"].as_llm().unwrap().program;
    assert_eq!(
        placed.programs.node(placed_leaf).unwrap().prefix,
        Some(placed_prefix)
    );
    assert_eq!(
        placed.nodes["empty"].as_llm().unwrap().program,
        ProgramId::EMPTY
    );
    assert_eq!(
        placed.programs.node(placed_leaf).unwrap().counts,
        graph.programs.node(leaf).unwrap().counts
    );
    assert_eq!(
        placed
            .programs
            .splice_keys(placed_leaf)
            .unwrap()
            .collect::<Vec<_>>(),
        [SpliceKey(0), SpliceKey(1)]
    );
    placed.programs.validate(&store).unwrap();
    let expected = br#"{"role":"user","content":"name"},{"role":"user","content":"live"}"#;
    let mut sink = ContiguousBody::new(&store, expected.len());
    placed
        .programs
        .cursor()
        .evaluate(&placed.programs, placed_leaf, &Replies, &mut sink)
        .unwrap();
    assert_eq!(sink.finish().unwrap().as_ref(), expected);
    assert_eq!(serde_json::to_vec(&placed).unwrap(), encoded);
    assert_eq!(graph.programs.len(), 3);
    assert_eq!(graph.program_channels.len(), 5);
    assert_eq!(graph.nodes["last"].as_llm().unwrap().program, leaf);
}

#[test]
fn empty_graph_omits_the_shared_catalog_and_unknown_references_fail_closed() {
    let store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let program = programs
        .node(None, &[PromptItem::Splice(SpliceKey(3))], 0, 0, &store)
        .unwrap();
    let mut graph = GraphRecord {
        programs: programs.finish(),
        program_channels: Arc::new(vec!["unrelated".into()]),
        ..GraphRecord::default()
    };
    let encoded = serde_json::to_value(&graph).unwrap();
    assert!(encoded.get("programs").is_none());
    assert!(encoded.get("program_channels").is_none());
    Arc::make_mut(&mut graph.nodes).insert("call".into(), node(program).into());
    assert!(
        serde_json::to_vec(&graph)
            .unwrap_err()
            .to_string()
            .contains("unknown graph prompt channel key")
    );
    Arc::make_mut(&mut graph.nodes)
        .get_mut("call")
        .unwrap()
        .as_llm_mut()
        .unwrap()
        .program = serde_json::from_value(serde_json::json!(12345)).unwrap();
    assert!(serde_json::to_vec(&graph).is_err());
}
