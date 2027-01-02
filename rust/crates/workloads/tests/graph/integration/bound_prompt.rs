// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bound program allocation and snapshot lifetime contracts.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::sync::Arc;

use aiperf_core::host_probe::allocation_probe;
use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::model::graph::model::{GraphRecord, LlmNode};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
use aiperf_workloads::graph::materialize::{PromptMaterializer, SegmentItemsMaterializer};
use bytes::Bytes;

struct CountingSystem;

unsafe impl GlobalAlloc for CountingSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            allocation_probe::record_allocation(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            allocation_probe::record_allocation(layout.size());
        }
        pointer
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let replacement = unsafe { System.realloc(pointer, layout, size) };
        if !replacement.is_null() {
            allocation_probe::record_allocation(size);
        }
        replacement
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingSystem = CountingSystem;

fn graph(
    store: &dyn aiperf_core::segment_store::SegmentStore,
    handle: aiperf_core::model::exchange::endpoint::Handle,
    depth: usize,
) -> (GraphRecord, LlmNode) {
    let mut builder = ProgramBuilder::default();
    let mut prefix = None;
    for _ in 0..depth {
        prefix = Some(
            builder
                .node(
                    prefix,
                    &[PromptItem::Seg((store).view(handle).unwrap())],
                    0,
                    0,
                    store,
                )
                .unwrap(),
        );
    }
    let mut node: LlmNode = serde_json::from_str(r#"{"output":"reply"}"#).unwrap();
    node.program = prefix.unwrap();
    (
        GraphRecord {
            programs: builder.finish(),
            ..GraphRecord::default()
        },
        node,
    )
}

#[test]
fn prepared_binding_and_counting_allocate_no_fragment_lists() {
    let mut builder = LayeredSegmentBuilder::new();
    let handle = builder
        .intern_raw(Bytes::from_static(br#"{"role":"user","content":"hello"}"#))
        .unwrap();
    let store = Arc::new(builder.freeze().unwrap());
    let materializer = SegmentItemsMaterializer::new(store.clone());
    for depth in [1, 16, 64, 256] {
        let (graph, node) = graph(store.as_ref(), handle, depth);
        materializer.prepare_graph(&graph);
        let probe = AllocationProbe::start();
        let prompt = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
        let counts = prompt.counts().unwrap();
        let usage = probe.finish();
        assert_eq!(counts.messages, depth as u64);
        assert_eq!(usage.allocation_count, 0, "depth {depth}");
        assert_eq!(usage.allocated_bytes, 0, "depth {depth}");
    }
}

#[test]
fn prepared_request_fields_do_not_reparse_additional_body() {
    use aiperf_core::model::graph::model::LlmRequestSpec;
    use aiperf_workloads::graph::materialize::GraphPrompt;
    let mut store = LayeredSegmentBuilder::new();
    let body_wire = Bytes::from_static(br#"{"temperature":0.7,"top_p":0.9}"#);
    let body = store.intern_raw(body_wire.clone()).unwrap();
    let invalid = store
        .intern_raw(Bytes::from_static(br#"{"messages":[]}"#))
        .unwrap();
    let materializer = SegmentItemsMaterializer::new(Arc::new(store.freeze().unwrap()));
    let mut node: LlmNode = serde_json::from_str(r#"{"output":"reply"}"#).unwrap();
    node.request = Some(LlmRequestSpec::new(None, None, Some(body)));
    let mut graph = GraphRecord::default();
    Arc::make_mut(&mut graph.nodes).insert("node".into(), node.clone().into());
    materializer.prepare_graph(&graph);
    for _ in 0..3 {
        let probe = AllocationProbe::start();
        let request = materializer
            .materialize_request(&node, GraphPrompt::empty())
            .unwrap();
        let usage = probe.finish();
        assert_eq!(usage.allocation_count, 0);
        assert_eq!(request.additional_body.as_ref(), Some(&body_wire));
    }
    node.request = Some(LlmRequestSpec::new(None, None, Some(invalid)));
    let first = materializer
        .materialize_request(&node, GraphPrompt::empty())
        .unwrap_err();
    let second = materializer
        .materialize_request(&node, GraphPrompt::empty())
        .unwrap_err();
    assert_eq!(first, second);
}

#[test]
fn channel_capture_and_binding_allocations_do_not_scale_with_fragments() {
    use aiperf_core::model::graph::model::{ChannelSpec, ChannelType, ReducerName};
    use aiperf_core::segment_store::program::SpliceKey;
    use aiperf_workloads::graph::channel_store::VersionedChannelStore;
    use std::rc::Rc;
    let store = Arc::new(aiperf_core::segment_store::LayeredSegmentStore::default());
    let mut programs = ProgramBuilder::default();
    let program = programs
        .node(
            None,
            &[PromptItem::Splice(SpliceKey(0))],
            0,
            0,
            store.as_ref(),
        )
        .unwrap();
    let graph = GraphRecord {
        programs: programs.finish(),
        program_channels: Arc::new(vec!["messages".into()]),
        ..GraphRecord::default()
    };
    let mut node: LlmNode = serde_json::from_str(r#"{"output":"reply"}"#).unwrap();
    node.program = program;
    let materializer = SegmentItemsMaterializer::new(store);
    materializer.prepare_graph(&graph);
    let specs = BTreeMap::from([(
        "messages".into(),
        ChannelSpec {
            channel_type: ChannelType::Messages,
            reducer: ReducerName::AddMessages,
            unused_output: false,
        },
    )]);
    let mut first_usage = None;
    for fragments in [1, 16, 64, 256] {
        let messages = serde_json::Value::Array((0..fragments).map(|i| serde_json::json!({"id":i.to_string(), "role":"assistant","content":"reply"})).collect());
        let channels = VersionedChannelStore::new(
            &BTreeMap::from([("messages".into(), messages)]),
            &specs,
            &BTreeMap::new(),
        )
        .unwrap();
        let owners = channels.capture_selected(["messages"]).unwrap();
        let owner = owners["messages"].clone();
        drop(owners);
        let strong = Rc::strong_count(&owner);
        let probe = AllocationProbe::start();
        let captured = channels.capture_selected(["messages"]).unwrap();
        let prompt = materializer.build(&graph, &node, captured).unwrap();
        let counts = prompt.counts().unwrap();
        let usage = probe.finish();
        assert_eq!(counts.messages, fragments);
        let measured = (usage.allocation_count, usage.allocated_bytes);
        assert_eq!(
            *first_usage.get_or_insert(measured),
            measured,
            "fragments {fragments}"
        );
        assert_eq!(Rc::strong_count(&owner), strong + 1);
        drop(prompt);
        assert_eq!(Rc::strong_count(&owner), strong);
    }
}

#[test]
fn inventory_deduplicates_store_and_in_flight_channel_owners() {
    use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
    use aiperf_core::host_probe::memory_footprint::MemoryTracker;
    use aiperf_core::model::graph::model::{ChannelSpec, ChannelType, ReducerName};
    use aiperf_core::segment_store::program::SpliceKey;
    use aiperf_workloads::graph::channel_store::VersionedChannelStore;
    use aiperf_workloads::graph::reducers::ChanVal;
    let store = Arc::new(aiperf_core::segment_store::LayeredSegmentStore::default());
    let mut programs = ProgramBuilder::default();
    let program = programs
        .node(
            None,
            &[PromptItem::Splice(SpliceKey(0))],
            0,
            0,
            store.as_ref(),
        )
        .unwrap();
    let graph = GraphRecord {
        programs: programs.finish(),
        program_channels: Arc::new(vec!["messages".into()]),
        ..GraphRecord::default()
    };
    let mut node: LlmNode = serde_json::from_str(r#"{"output":"reply"}"#).unwrap();
    node.program = program;
    let materializer = SegmentItemsMaterializer::new(store);
    materializer.prepare_graph(&graph);
    let channels = VersionedChannelStore::new(
        &BTreeMap::from([(
            "messages".into(),
            serde_json::json!([{"role":"assistant","content":"reply"}]),
        )]),
        &BTreeMap::from([(
            "messages".into(),
            ChannelSpec {
                channel_type: ChannelType::Messages,
                reducer: ReducerName::AddMessages,
                unused_output: false,
            },
        )]),
        &BTreeMap::new(),
    )
    .unwrap();
    let captured = channels.capture_selected(["messages"]).unwrap();
    let ChanVal::EncodedMessages { wires, .. } = captured["messages"].as_ref() else {
        panic!("encoded channel")
    };
    let wire_len = wires[0].len();
    let first = materializer.build(&graph, &node, captured).unwrap();
    let second = materializer
        .build(
            &graph,
            &node,
            channels.capture_selected(["messages"]).unwrap(),
        )
        .unwrap();
    let mut tracker = MemoryTracker::default();
    channels.record_memory(&mut tracker);
    materializer.record_memory(&mut tracker);
    first.record_memory(&mut tracker);
    second.record_memory(&mut tracker);
    let report = tracker.finish();
    let component = |name| {
        report
            .components
            .iter()
            .find(|row| row.name == name)
            .unwrap()
    };
    assert_eq!(component("graph.channel.value_owner").elements, 1);
    assert_eq!(component("graph.prompt.catalog_owner").elements, 1);
    assert_eq!(component("graph.prompt.cursor_owner").elements, 1);
    assert_eq!(component("graph.channel.wire_slots").elements, 2);
    assert_eq!(
        component("graph.channel.wire_bytes").accounted_bytes,
        wire_len as u64
    );
    assert!(report.untracked_owners.is_empty());
    drop(channels);
    drop(materializer);
    assert!(first.memory_footprint().accounted_bytes.unwrap() > wire_len as u64);
}

#[test]
fn typed_transcript_and_trace_hash_programs_refuse_http_message_projection() {
    for trace_ids in [false, true] {
        let mut store = LayeredSegmentBuilder::new();
        let item = if trace_ids {
            PromptItem::TraceHashIds(store.intern_trace_hash_ids([1, 2], 16).unwrap())
        } else {
            PromptItem::Transcript(store.intern_text("user", "typed transcript", 7).unwrap())
        };
        let mut programs = ProgramBuilder::new();
        let program = programs.node(None, &[item], 7, 0, &store).unwrap();
        let mut node: LlmNode =
            serde_json::from_value(serde_json::json!({"output":"reply"})).unwrap();
        node.program = program;
        let graph = GraphRecord {
            programs: programs.finish(),
            nodes: BTreeMap::from([("call".into(), node.clone().into())]).into(),
            ..GraphRecord::default()
        };
        let materializer = SegmentItemsMaterializer::new(Arc::new(store.freeze().unwrap()));
        let prompt = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
        assert!(
            prompt.message_array().is_err(),
            "typed-only data must never become HTTP JSON"
        );
    }
}

#[test]
fn in_flight_prompt_keeps_its_catalog_after_new_window_admission() {
    let mut builder = LayeredSegmentBuilder::new();
    let handle = builder
        .intern_raw(Bytes::from_static(
            br#"{ "role" : "user", "content" : "old" }"#,
        ))
        .unwrap();
    let store = Arc::new(builder.freeze().unwrap());
    let materializer = SegmentItemsMaterializer::new(store.clone());
    let (old_graph, old_node) = graph(store.as_ref(), handle, 64);
    let old_arena = Arc::downgrade(&old_graph.programs);
    materializer.prepare_graph(&old_graph);
    let old_prompt = materializer
        .build(&old_graph, &old_node, BTreeMap::new())
        .unwrap();
    let old_bytes = old_prompt.message_array().unwrap();
    let (next_graph, next_node) = graph(store.as_ref(), handle, 1);
    materializer.prepare_graph(&next_graph);
    let next_prompt = materializer
        .build(&next_graph, &next_node, BTreeMap::new())
        .unwrap();
    drop(old_graph);
    drop(next_graph);
    drop(materializer);
    drop(store);
    assert!(old_arena.upgrade().is_some());
    assert_eq!(old_prompt.message_array().unwrap(), old_bytes);
    assert_eq!(old_prompt.counts().unwrap().messages, 64);
    assert_eq!(next_prompt.counts().unwrap().messages, 1);
    drop(old_prompt);
    assert!(old_arena.upgrade().is_none());
}
