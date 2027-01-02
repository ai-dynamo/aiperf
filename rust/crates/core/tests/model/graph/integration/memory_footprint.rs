// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Graph diagnostics include topology tables, authored programs and JSON backing.

use aiperf_core::host_probe::memory_footprint::MemoryBasis;
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::graph::model::GraphRecord;
use std::sync::Arc;

#[test]
fn shared_prompt_owners_are_transported_and_counted_once_across_views() {
    use aiperf_core::model::graph::channel_keys::ChannelKeyBuilder;
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
    use std::sync::Arc;

    let store = LayeredSegmentBuilder::new();
    let mut channels = ChannelKeyBuilder::default();
    let key = channels.intern("reply").unwrap();
    let mut programs = ProgramBuilder::new();
    let program = programs
        .node(None, &[PromptItem::Splice(key)], 0, 0, &store)
        .unwrap();
    let mut graph = GraphRecord {
        programs: programs.finish(),
        program_channels: Arc::new(channels.finish()),
        ..GraphRecord::default()
    };
    let mut node: aiperf_core::model::graph::model::LlmNode =
        serde_json::from_value(serde_json::json!({"output":"reply"})).unwrap();
    node.program = program;
    Arc::make_mut(&mut graph.nodes).insert("call".into(), node.into());
    let view = graph.clone();
    assert!(Arc::ptr_eq(&view.programs, &graph.programs));
    assert!(Arc::ptr_eq(&view.program_channels, &graph.program_channels));
    let mut tracker = MemoryTracker::default();
    graph.record_memory(&mut tracker);
    view.record_memory(&mut tracker);
    let report = tracker.finish();
    assert_eq!(
        report
            .components
            .iter()
            .find(|row| row.name == "program.nodes")
            .unwrap()
            .elements,
        1
    );
    assert_eq!(
        report
            .components
            .iter()
            .find(|row| row.name == "graph.program_channels.name")
            .unwrap()
            .elements,
        5
    );
    let decoded: GraphRecord =
        serde_json::from_slice(&serde_json::to_vec(&graph).unwrap()).unwrap();
    assert_eq!(decoded.program_channels[key.0 as usize], "reply");
    assert_eq!(
        decoded
            .programs
            .splice_keys(program)
            .unwrap()
            .collect::<Vec<_>>(),
        [key]
    );
}

#[test]
fn current_turn_handle_storage_is_counted_without_reading_message_bytes() {
    use aiperf_core::model::exchange::endpoint::Handle;
    use aiperf_core::model::graph::model::LlmNode;

    let mut node: LlmNode = serde_json::from_value(serde_json::json!({"output":"reply"})).unwrap();
    let mut handles = Vec::with_capacity(4);
    handles.extend([Handle::from_parts(1, 0), Handle::from_parts(1, 1)]);
    node.current_turn_messages = Some(handles);
    let report = node.memory_footprint();
    let component = report
        .components
        .iter()
        .find(|component| component.name == "graph.llm.current_turn_messages")
        .expect("retained handle storage");
    assert_eq!(component.elements, 2);
    assert_eq!(component.basis, MemoryBasis::RequestedCapacity);
    assert!(!report.overflowed);
}

#[test]
fn graph_indexes_and_nested_metadata_are_measured_without_serializing_the_owner() {
    let graph: GraphRecord = serde_json::from_value(serde_json::json!({
        "state": {"reply": {"type":"messages", "reducer":"add_messages"}},
        "nodes": {"node": {"output":"reply",
            "metadata":{"nested":{"array":["retained"]}}}},
        "edges": [{"source":"START", "target":"node"}]
    }))
    .unwrap();
    let report = graph.memory_footprint();
    assert!(report.untracked_owners.is_empty());
    assert!(!report.overflowed);
    for name in [
        "graph.channels",
        "graph.nodes",
        "graph.programs.owner",
        "graph.llm.metadata.arrays",
        "graph.llm.metadata.strings",
        "graph.edges",
    ] {
        assert!(
            report
                .components
                .iter()
                .any(|row| row.name == name && row.elements > 0),
            "{name}"
        );
    }
    assert!(
        report
            .components
            .iter()
            .any(|row| row.name == "graph.nodes"
                && row.basis == MemoryBasis::TableCapacityLowerBound)
    );
}

/// Recorded tool nodes own a disposition vector and optional BLAKE3 hash
/// strings; the census must include their allocated capacity exactly once.
#[test]
fn tool_dispositions_and_output_hashes_are_counted_with_spare_capacity() {
    use aiperf_core::model::graph::model::{
        ExecutableGraphNode, RecordedToolDisposition, ToolDisposition, ToolExecutionSemantics,
        ToolNode,
    };

    let mut dispositions = Vec::with_capacity(4);
    let mut hash = String::with_capacity(128);
    hash.push_str(&"0f".repeat(32));
    let hash_bytes = hash.capacity();
    dispositions.push(RecordedToolDisposition {
        disposition: ToolDisposition::Execute,
        exit_code: Some(0),
        output_blake3: Some(hash),
    });
    dispositions.push(RecordedToolDisposition {
        disposition: ToolDisposition::Poll,
        exit_code: None,
        output_blake3: None,
    });
    let disposition_slots = dispositions.capacity();
    let node = ToolNode {
        output: "reply".to_owned(),
        commands: vec!["ls -la".to_owned()],
        tool_call_ids: vec!["call-1".to_owned()],
        dispositions,
        execution_semantics: ToolExecutionSemantics::Standard,
        timeout_ns: None,
    };
    let mut without_dispositions = GraphRecord::default();
    let mut cleared = node.clone();
    cleared.dispositions = Vec::new();
    Arc::make_mut(&mut without_dispositions.nodes)
        .insert("tool".into(), ExecutableGraphNode::Tool(cleared));
    // Clone truncates spare capacity; measure the original node so the census
    // sees the vector and hash capacities a recording actually holds.
    let mut with_dispositions = GraphRecord::default();
    Arc::make_mut(&mut with_dispositions.nodes)
        .insert("tool".into(), ExecutableGraphNode::Tool(node));

    let with_report = with_dispositions.memory_footprint();
    let without_report = without_dispositions.memory_footprint();

    let disposition_row = with_report
        .components
        .iter()
        .find(|row| row.name == "graph.tool.dispositions")
        .expect("disposition vector allocation must be measured");
    assert_eq!(disposition_row.elements, 2);
    assert_eq!(disposition_row.capacity, disposition_slots as u64);
    assert_eq!(
        disposition_row.accounted_bytes,
        (disposition_slots * std::mem::size_of::<RecordedToolDisposition>()) as u64
    );
    let hash_row = with_report
        .components
        .iter()
        .find(|row| row.name == "graph.tool.disposition.output_blake3")
        .expect("recorded output hash strings must be measured");
    assert_eq!(hash_row.accounted_bytes, hash_bytes as u64);

    // The delta between identical nodes is exactly the disposition vector
    // capacity plus the owned hash buffer: complete coverage, no double count.
    let delta = with_report
        .accounted_bytes
        .unwrap()
        .checked_sub(without_report.accounted_bytes.unwrap())
        .unwrap();
    assert_eq!(
        delta,
        (disposition_slots * std::mem::size_of::<RecordedToolDisposition>() + hash_bytes) as u64
    );
}

/// Authored tool nodes carry no dispositions; the census must not invent bytes.
#[test]
fn empty_tool_dispositions_add_no_allocation_bytes() {
    use aiperf_core::model::graph::model::{ExecutableGraphNode, ToolNode};

    let node: ToolNode = serde_json::from_value(serde_json::json!({
        "output": "reply",
        "commands": ["ls -la"],
        "tool_call_ids": ["call-1"],
    }))
    .unwrap();
    let mut graph = GraphRecord::default();
    Arc::make_mut(&mut graph.nodes).insert("tool".into(), ExecutableGraphNode::Tool(node));
    let report = graph.memory_footprint();
    assert!(
        report
            .components
            .iter()
            .any(|row| row.name == "graph.tool.commands" && row.elements == 1),
        "tool commands remain measured"
    );
    let disposition_bytes = report
        .components
        .iter()
        .filter(|row| row.name.starts_with("graph.tool.disposition"))
        .map(|row| row.accounted_bytes)
        .sum::<u64>();
    assert_eq!(disposition_bytes, 0);
}

/// A recorded-graph JSON payload carrying dispositions and a retained BLAKE3
/// hash must be measured through the real `GraphRecord` visitor. This covers
/// the deserialized shape the recorded-agent lowering produces; it does not
/// execute the lowering itself.
#[test]
fn recorded_tool_node_dispositions_are_measured_through_the_graph_visitor() {
    let hash = "0f".repeat(32);
    let graph: GraphRecord = serde_json::from_value(serde_json::json!({
        "nodes": {"tool": {
            "kind": "tool",
            "output": "reply",
            "commands": ["ls -la", "cat log"],
            "tool_call_ids": ["call-1", "call-2"],
            "dispositions": [
                {"disposition": "execute", "exit_code": 0, "output_blake3": hash},
                {"disposition": "poll"}
            ]
        }}
    }))
    .unwrap();
    let report = graph.memory_footprint();
    let disposition_row = report
        .components
        .iter()
        .find(|row| row.name == "graph.tool.dispositions")
        .expect("disposition vector allocation must be measured");
    assert_eq!(disposition_row.elements, 2);
    assert!(
        disposition_row.accounted_bytes
            >= 2 * std::mem::size_of::<aiperf_core::model::graph::model::RecordedToolDisposition>()
                as u64
    );
    let hash_row = report
        .components
        .iter()
        .find(|row| row.name == "graph.tool.disposition.output_blake3")
        .expect("recorded output hash strings must be measured");
    assert!(hash_row.accounted_bytes >= hash.len() as u64);
    assert!(
        report
            .components
            .iter()
            .any(|row| row.name == "graph.tool.commands" && row.elements == 2),
        "tool commands remain measured"
    );
}
