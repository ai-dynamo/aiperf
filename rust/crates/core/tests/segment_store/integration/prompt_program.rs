// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared prompt programs preserve bytes, share prefixes, and evaluate allocation-free.

use std::alloc::{GlobalAlloc, Layout, System};

use aiperf_core::host_probe::allocation_probe;
use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{
    BodySink, ByteView, Hole, ProgramArena, ProgramBuilder, ProgramCursor, ProgramId, PromptCounts,
    PromptItem, SpliceKey, SpliceSource,
};
use aiperf_core::segment_store::segment::SegmentStore;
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
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let replacement = unsafe { System.realloc(pointer, layout, size) };
        if !replacement.is_null() {
            allocation_probe::record_allocation(size);
        }
        replacement
    }
}
#[global_allocator]
static ALLOCATOR: CountingSystem = CountingSystem;

#[test]
fn importing_arenas_hash_conses_prefixes_and_preserves_dynamic_accounting() {
    use aiperf_core::segment_store::program::emission::ProgramEmission;
    let mut store = LayeredSegmentBuilder::new();
    let first = store
        .intern_raw(Bytes::from_static(br#"{"id":"static"}"#))
        .unwrap();
    let patched = store
        .intern_raw(Bytes::from_static(br#"{"id":"old"}"#))
        .unwrap();
    let mut sources = Vec::new();
    for tokens in [2, 5] {
        let mut builder = ProgramBuilder::new();
        let root = builder
            .node(
                None,
                &[PromptItem::Seg(ByteView::new(&store, first).unwrap())],
                7,
                1,
                &store,
            )
            .unwrap();
        let id = builder
            .node(
                Some(root),
                &[
                    PromptItem::Splice(SpliceKey(0)),
                    PromptItem::Patched {
                        wire: ByteView::new(&store, patched).unwrap(),
                        holes: vec![Hole {
                            range: 7..10,
                            value: 0,
                        }]
                        .into_boxed_slice(),
                        from: SpliceKey(1),
                    },
                ],
                tokens,
                0,
                &store,
            )
            .unwrap();
        sources.push((builder.finish(), id));
    }
    let mut combined = ProgramBuilder::new();
    let mut roots = Vec::new();
    for (source, id) in &sources {
        let mapping = combined.import(source, &store).unwrap();
        assert_eq!(mapping[&ProgramId::EMPTY], ProgramId::EMPTY);
        roots.push(mapping[id]);
        let count = combined.arena().len();
        assert_eq!(combined.import(source, &store).unwrap()[id], mapping[id]);
        assert_eq!(combined.arena().len(), count);
    }
    let combined = combined.finish();
    combined.validate(&store).unwrap();
    assert_eq!(combined.len(), 3);
    let values = Source {
        messages: vec![Bytes::from_static(br#"{"id":"reply"}"#)],
        holes: vec![Bytes::from_static(b"longer")],
    };
    for ((original, id), imported) in sources.iter().zip(roots) {
        let mut original_cursor = original.cursor();
        let mut imported_cursor = combined.cursor();
        let mut original =
            ProgramEmission::new(original, *id, &store, &values, &mut original_cursor);
        let mut imported =
            ProgramEmission::new(&combined, imported, &store, &values, &mut imported_cursor);
        assert_eq!(original.counts().unwrap(), imported.counts().unwrap());
        assert_eq!(
            original.materialize().unwrap(),
            imported.materialize().unwrap()
        );
    }
}

#[test]
fn reserved_envelopes_stream_static_dynamic_and_patched_messages_without_a_list() {
    use aiperf_core::model::exchange::endpoint::Overrides;
    use aiperf_core::segment_store::body_plan::{BodyPlan, JsonEmitter, emit_program};
    use aiperf_core::segment_store::program::emission::ProgramEmission;
    use serde_json::{Map, Value};

    let mut store = LayeredSegmentBuilder::new();
    let first = store
        .intern_raw(Bytes::from_static(br#"{"id":"static"}"#))
        .unwrap();
    let patched = store
        .intern_raw(Bytes::from_static(br#"{"id":"old"}"#))
        .unwrap();
    let mut builder = ProgramBuilder::new();
    let root = builder
        .node(
            None,
            &[PromptItem::Seg(ByteView::new(&store, first).unwrap())],
            7,
            1,
            &store,
        )
        .unwrap();
    let program = builder
        .node(
            Some(root),
            &[
                PromptItem::Splice(SpliceKey(0)),
                PromptItem::Patched {
                    wire: ByteView::new(&store, patched).unwrap(),
                    holes: vec![Hole {
                        range: 7..10,
                        value: 0,
                    }]
                    .into_boxed_slice(),
                    from: SpliceKey(1),
                },
            ],
            2,
            0,
            &store,
        )
        .unwrap();
    let arena = builder.finish();
    let source = Source {
        messages: vec![Bytes::from_static(
            br#"{"role":"assistant","content":"live"}"#,
        )],
        holes: vec![Bytes::from_static(b"new")],
    };
    let mut fields = Map::new();
    fields.insert("model".into(), Value::String("m".into()));
    fields.insert("messages".into(), Value::Null);
    fields.insert("stream".into(), Value::Bool(true));
    let plan = BodyPlan::from_object_reserving(&fields, &["messages"]).unwrap();
    let mut overrides = Overrides::new();
    overrides.insert("limit", Value::from(4));
    let mut cursor = arena.cursor();
    let mut invocation = ProgramEmission::new(&arena, program, &store, &source, &mut cursor);
    let probe = AllocationProbe::start();
    let counts = invocation.counts().unwrap();
    let len = invocation.array_len().unwrap();
    let allocations = probe.finish();
    assert_eq!(allocations.allocation_count, 0);
    assert_eq!((counts.tokens, counts.images, counts.messages), (12, 1, 3));
    let array = br#"[{"id":"static"},{"role":"assistant","content":"live"},{"id":"new"}]"#;
    assert_eq!(len, array.len());
    let wire = emit_program(
        &plan,
        &store,
        &overrides,
        &mut invocation,
        &aiperf_core::segment_store::body_plan::RequestBindings::default(),
        JsonEmitter::default(),
    )
    .unwrap();
    assert_eq!(wire.as_ref(), br#"{"model":"m","messages":[{"id":"static"},{"role":"assistant","content":"live"},{"id":"new"}],"stream":true,"limit":4}"#);
    assert_eq!(invocation.materialize().unwrap().as_ref(), array);
    assert!(
        plan.materialize_standalone().is_err(),
        "an unbound envelope must still fail closed"
    );
}

#[test]
fn measurement_skips_static_prefixes_and_preserves_repeated_splices_after_archive_restore() {
    let mut store = LayeredSegmentBuilder::new();
    let plain = store
        .intern_raw(Bytes::from_static(br#"{"id":"static"}"#))
        .unwrap();
    let patched = store
        .intern_raw(Bytes::from_static(br#"{"id":"old"}"#))
        .unwrap();
    let mut builder = ProgramBuilder::new();
    let mut root = ProgramId::EMPTY;
    for _ in 0..100 {
        root = builder
            .node(
                Some(root),
                &[PromptItem::Seg(ByteView::new(&store, plain).unwrap())],
                0,
                0,
                &store,
            )
            .unwrap();
    }
    let program = builder
        .node(
            Some(root),
            &[
                PromptItem::Splice(SpliceKey(0)),
                PromptItem::Patched {
                    wire: ByteView::new(&store, patched).unwrap(),
                    holes: vec![Hole {
                        range: 7..10,
                        value: 0,
                    }]
                    .into_boxed_slice(),
                    from: SpliceKey(1),
                },
                PromptItem::Splice(SpliceKey(0)),
            ],
            9,
            1,
            &store,
        )
        .unwrap();
    let arena = builder.finish();
    let restored: ProgramArena =
        serde_json::from_slice(&serde_json::to_vec(arena.as_ref()).unwrap()).unwrap();
    let source = Source {
        messages: vec![Bytes::from_static(br#"{"reply":1}"#)],
        holes: vec![Bytes::from_static(b"longer")],
    };
    for arena in [arena.as_ref(), &restored] {
        arena.validate(&store).unwrap();
        let mut cursor = arena.cursor();
        let mut sink = Sink {
            store: &store,
            bytes: Vec::new(),
            messages: 0,
        };
        let emitted = cursor.evaluate(arena, program, &source, &mut sink).unwrap();
        let probe = AllocationProbe::start();
        let measured = arena.measure(program, &source).unwrap();
        let allocations = probe.finish();
        assert_eq!(allocations.allocation_count, 0);
        assert_eq!(measured, emitted);
        assert_eq!(
            (measured.tokens, measured.images, measured.messages),
            (15, 1, 103)
        );
        assert_eq!(
            measured.bytes + measured.messages - 1,
            sink.bytes.len() as u64
        );
        assert_eq!(
            arena.measure(root, &source).unwrap(),
            arena.node(root).unwrap().counts
        );
        assert!(arena.measure(program, &Source::default()).is_err());
    }
}

#[test]
fn shared_envelope_binds_generation_numbers_in_place_with_one_body_allocation() {
    use aiperf_core::model::exchange::endpoint::Overrides;
    use aiperf_core::segment_store::body_plan::{
        BodyPlan, JsonEmitter, RequestBindings, emit_program,
    };
    use aiperf_core::segment_store::program::emission::ProgramEmission;
    let store = LayeredSegmentBuilder::new();
    let arena = ProgramBuilder::new().finish();
    let source = Source::default();
    let mut cursor = arena.cursor();
    let mut invocation =
        ProgramEmission::new(&arena, ProgramId::EMPTY, &store, &source, &mut cursor);
    let mut fields = serde_json::Map::new();
    fields.insert("model".into(), serde_json::json!("m"));
    fields.insert("messages".into(), serde_json::Value::Null);
    fields.insert("max_tokens".into(), serde_json::json!(1));
    fields.insert("stream".into(), serde_json::json!(true));
    let mut envelope = BodyPlan::from_object_reserving(&fields, &["messages"]).unwrap();
    envelope.reserve_output_token_limit("max_tokens").unwrap();
    let overrides = Overrides::new();
    for value in [0, 9, 10, 1024, u32::MAX] {
        let bindings = RequestBindings {
            output_token_limit: Some(value),
        };
        let probe = AllocationProbe::start();
        let body = emit_program(
            &envelope,
            &store,
            &overrides,
            &mut invocation,
            &bindings,
            JsonEmitter::default(),
        )
        .unwrap();
        let usage = probe.finish();
        assert_eq!(usage.allocation_count, 1);
        assert_eq!(usage.allocated_bytes, body.len() as u64);
        assert_eq!(
            body.as_ref(),
            format!("{{\"model\":\"m\",\"messages\":[],\"max_tokens\":{value},\"stream\":true}}")
                .as_bytes()
        );
    }
    assert!(
        emit_program(
            &envelope,
            &store,
            &overrides,
            &mut invocation,
            &RequestBindings::default(),
            JsonEmitter::default()
        )
        .is_err()
    );
    assert!(envelope.reserve_output_token_limit("stream").is_err());
    assert!(envelope.reserve_output_token_limit("missing").is_err());
    assert!(envelope.materialize_standalone().is_err());
    let mut numeric_only = BodyPlan::new().int("max_tokens", 1);
    numeric_only
        .reserve_output_token_limit("max_tokens")
        .unwrap();
    assert!(numeric_only.materialize_standalone().is_err());
}

#[test]
fn program_envelopes_reject_absent_or_ambiguous_reserved_fields() {
    use aiperf_core::model::exchange::endpoint::Overrides;
    use aiperf_core::segment_store::body_plan::{BodyPlan, JsonEmitter, emit_program};
    use aiperf_core::segment_store::program::emission::ProgramEmission;

    let store = LayeredSegmentBuilder::new();
    let arena = ProgramBuilder::new().finish();
    let source = Source::default();
    let mut cursor = arena.cursor();
    let mut invocation =
        ProgramEmission::new(&arena, ProgramId::EMPTY, &store, &source, &mut cursor);
    let fields = serde_json::json!({"messages":null, "other":null});
    for names in [&[][..], &["messages", "other"][..]] {
        let plan = BodyPlan::from_object_reserving(fields.as_object().unwrap(), names).unwrap();
        assert!(
            emit_program(
                &plan,
                &store,
                &Overrides::new(),
                &mut invocation,
                &aiperf_core::segment_store::body_plan::RequestBindings::default(),
                JsonEmitter::default()
            )
            .is_err()
        );
    }
    let plan = BodyPlan::from_object_reserving(fields.as_object().unwrap(), &["messages"]).unwrap();
    let wire = emit_program(
        &plan,
        &store,
        &Overrides::new(),
        &mut invocation,
        &aiperf_core::segment_store::body_plan::RequestBindings::default(),
        JsonEmitter::default(),
    )
    .unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&wire).unwrap(),
        serde_json::json!({"messages":[],"other":null})
    );
}

#[derive(Default)]
struct Source {
    messages: Vec<Bytes>,
    holes: Vec<Bytes>,
}
impl SpliceSource for Source {
    fn wires(&self, key: SpliceKey) -> &[Bytes] {
        if key.0 == 0 { &self.messages } else { &[] }
    }
    fn counts(&self, key: SpliceKey) -> PromptCounts {
        PromptCounts {
            tokens: if key.0 == 0 { 3 } else { 0 },
            ..PromptCounts::default()
        }
    }
    fn hole_values(&self, _: SpliceKey) -> &[Bytes] {
        &self.holes
    }
}

struct Sink<'a> {
    store: &'a dyn SegmentStore,
    bytes: Vec<u8>,
    messages: usize,
}
impl BodySink for Sink<'_> {
    fn message(&mut self) {
        if self.messages != 0 {
            self.bytes.push(b',');
        }
        self.messages += 1;
    }
    fn view(&mut self, view: ByteView) {
        self.bytes
            .extend_from_slice(view.bytes(self.store).unwrap());
    }
    fn owned(&mut self, bytes: &Bytes) {
        self.bytes.extend_from_slice(bytes);
    }
    fn inline(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }
}

#[test]
fn prefixes_are_shared_and_evaluation_preserves_exact_wires_without_allocations() {
    let mut store = LayeredSegmentBuilder::new();
    let handle = store
        .intern_raw(Bytes::from_static(
            br#"{ "role" : "user", "content":"hi" }"#,
        ))
        .unwrap();
    let wire = ByteView::new(&store, handle).unwrap();
    let mut arena = ProgramBuilder::new();
    let root = arena
        .node(None, &[PromptItem::Seg(wire)], 2, 1, &store)
        .unwrap();
    assert_eq!(
        root,
        arena
            .node(None, &[PromptItem::Seg(wire)], 2, 1, &store)
            .unwrap()
    );
    let mut leaf = root;
    for _ in 0..4096 {
        leaf = arena
            .node(
                Some(leaf),
                &[PromptItem::Splice(SpliceKey(0)), PromptItem::Seg(wire)],
                2,
                1,
                &store,
            )
            .unwrap();
    }
    let arena = arena.finish();
    assert_eq!(arena.len(), 4097);
    assert_eq!(arena.item_count(), 8193);
    assert_eq!(arena.splice_keys(root).unwrap().count(), 0);
    assert_eq!(
        arena.splice_keys(leaf).unwrap().collect::<Vec<_>>(),
        [SpliceKey(0)]
    );
    let source = Source {
        messages: vec![Bytes::from_static(
            br#"{"role":"assistant","content":"ok"}"#,
        )],
        holes: vec![],
    };
    let mut sink = Sink {
        store: &store,
        bytes: Vec::with_capacity(1024 * 1024),
        messages: 0,
    };
    let mut cursor = ProgramCursor::default();
    cursor.prepare(&arena);
    let empty = ProgramArena::default();
    let probe = AllocationProbe::start();
    cursor.prepare(&empty);
    let counts = cursor.evaluate(&arena, leaf, &source, &mut sink).unwrap();
    let sample = probe.finish();
    assert_eq!(sample.allocation_count, 0);
    assert_eq!(counts.tokens, 4097 * 2 + 4096 * 3);
    assert_eq!(counts.images, 4097);
    assert_eq!(counts.messages, 8193);
    assert_eq!(counts.bytes as usize + sink.messages - 1, sink.bytes.len());
    assert!(sink.bytes.starts_with(br#"{ "role" : "user", "content":"hi" },{"role":"assistant","content":"ok"},{ "role" : "user", "content":"hi" }"#));
}

#[test]
fn patched_message_changes_only_the_selected_bytes() {
    let mut store = LayeredSegmentBuilder::new();
    let original = br#"{"role":"tool","tool_call_id":"old","content":"ok"}"#;
    let handle = store.intern_raw(Bytes::from_static(original)).unwrap();
    let wire = ByteView::new(&store, handle).unwrap();
    let offset = original
        .windows(5)
        .position(|bytes| bytes == br#""old""#)
        .unwrap() as u32;
    let mut arena = ProgramBuilder::new();
    let program = arena
        .node(
            None,
            &[PromptItem::Patched {
                wire,
                holes: vec![Hole {
                    range: offset..offset + 5,
                    value: 0,
                }]
                .into_boxed_slice(),
                from: SpliceKey(0),
            }],
            5,
            0,
            &store,
        )
        .unwrap();
    let arena = arena.finish();
    let source = Source {
        messages: vec![],
        holes: vec![Bytes::from_static(br#""live\"id""#)],
    };
    let mut sink = Sink {
        store: &store,
        bytes: Vec::new(),
        messages: 0,
    };
    let counts = arena
        .cursor()
        .evaluate(&arena, program, &source, &mut sink)
        .unwrap();
    assert_eq!(
        sink.bytes,
        br#"{"role":"tool","tool_call_id":"live\"id","content":"ok"}"#
    );
    assert_eq!(counts.bytes as usize, sink.bytes.len());
    assert!(
        arena
            .cursor()
            .evaluate(&arena, program, &Source::default(), &mut sink)
            .is_err()
    );
}

#[test]
fn store_placement_preserves_program_ids_and_refuses_changed_content() {
    let mut source = LayeredSegmentBuilder::new();
    let handle = source.intern_raw(Bytes::from_static(b"{}")).unwrap();
    let mut builder = ProgramBuilder::new();
    let id = builder
        .node(
            None,
            &[PromptItem::Seg(ByteView::new(&source, handle).unwrap())],
            0,
            0,
            &source,
        )
        .unwrap();
    let arena = builder.finish();
    let mut target = LayeredSegmentBuilder::new();
    target.intern_raw(Bytes::from_static(b"null")).unwrap();
    let mapped = target.intern_raw(Bytes::from_static(b"{}")).unwrap();
    let mut relocation = aiperf_core::segment_store::StoreRelocation::new();
    relocation.import_all(&source, &mut target).unwrap();
    let target = target.freeze().unwrap();
    let placed = arena.relocate(&source, &target, &relocation).unwrap();
    assert_eq!(
        placed.node(id).unwrap().counts,
        arena.node(id).unwrap().counts
    );
    assert_eq!(
        placed.own_items(id).unwrap(),
        &[PromptItem::Seg(target.view(mapped).unwrap())]
    );
    assert_eq!(
        arena.own_items(id).unwrap(),
        &[PromptItem::Seg(source.view(handle).unwrap())]
    );
    // A relocation that never imported the source's content refuses placement.
    assert!(
        arena
            .relocate(
                &source,
                &target,
                &aiperf_core::segment_store::StoreRelocation::new()
            )
            .is_err()
    );
}

#[test]
fn empty_programs_need_no_storage_and_survive_placement() {
    let store = LayeredSegmentBuilder::new();
    let mut builder = ProgramBuilder::new();
    assert_eq!(ProgramId::default(), ProgramId::EMPTY);
    assert_eq!(
        builder.node(None, &[], 0, 0, &store).unwrap(),
        ProgramId::EMPTY
    );
    assert!(builder.arena().is_empty());
    let root = builder
        .node(
            Some(ProgramId::EMPTY),
            &[PromptItem::Splice(SpliceKey(0))],
            0,
            0,
            &store,
        )
        .unwrap();
    assert_eq!(builder.node(Some(root), &[], 0, 0, &store).unwrap(), root);
    assert_eq!(builder.arena().node(root).unwrap().prefix, None);
    let arena = builder.finish();
    let (closure, mapping) = arena.closure(&[ProgramId::EMPTY, root]).unwrap();
    assert_eq!(closure.len(), 1);
    assert_eq!(mapping[&ProgramId::EMPTY], ProgramId::EMPTY);
    let (empty, mapping) = arena.closure(&[ProgramId::EMPTY]).unwrap();
    assert!(empty.is_empty());
    assert_eq!(mapping[&ProgramId::EMPTY], ProgramId::EMPTY);
    let restored: ProgramArena =
        serde_json::from_slice(&serde_json::to_vec(&empty).unwrap()).unwrap();
    assert!(restored.own_items(ProgramId::EMPTY).unwrap().is_empty());
    assert_eq!(restored.splice_keys(ProgramId::EMPTY).unwrap().count(), 0);
    let mut cursor = restored.cursor();
    let mut sink = Sink {
        store: &store,
        bytes: Vec::new(),
        messages: 0,
    };
    let source = Source::default();
    let probe = AllocationProbe::start();
    let counts = cursor
        .evaluate(&restored, ProgramId::EMPTY, &source, &mut sink)
        .unwrap();
    let sample = probe.finish();
    assert_eq!(sample.allocation_count, 0);
    assert_eq!(counts, PromptCounts::default());
    assert!(sink.bytes.is_empty());
}

#[test]
fn lowering_rejects_invalid_wires_holes_and_views() {
    let mut store = LayeredSegmentBuilder::new();
    let invalid = store.intern_raw(Bytes::from_static(b"[1]")).unwrap();
    let wire = ByteView::new(&store, invalid).unwrap();
    let mut arena = ProgramBuilder::new();
    assert!(
        arena
            .node(None, &[PromptItem::Seg(wire)], 0, 0, &store)
            .is_err()
    );
    assert!(wire.slice(0..4).is_err());
    let valid = store.intern_raw(Bytes::from_static(b"{}")).unwrap();
    let wire = ByteView::new(&store, valid).unwrap();
    assert!(
        arena
            .node(
                None,
                &[PromptItem::Patched {
                    wire,
                    holes: vec![Hole {
                        range: 1..3,
                        value: 0
                    }]
                    .into_boxed_slice(),
                    from: SpliceKey(0)
                }],
                0,
                0,
                &store
            )
            .is_err()
    );
}
