// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact token-array field reservation for prompt-program envelopes.

use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::body_plan::{BodyPlan, JsonEmitter, RequestBindings, emit_program};
use aiperf_core::segment_store::program::emission::ProgramEmission;
use aiperf_core::segment_store::program::{
    ByteView, ProgramBuilder, ProgramCursor, ProgramId, PromptCounts, PromptItem, SpliceKey,
    SpliceSource,
};
use bytes::Bytes;

struct NoSplices;
impl SpliceSource for NoSplices {
    fn wires(&self, _: SpliceKey) -> &[Bytes] {
        &[]
    }
    fn counts(&self, _: SpliceKey) -> PromptCounts {
        PromptCounts::default()
    }
    fn hole_values(&self, _: SpliceKey) -> &[Bytes] {
        &[]
    }
}

#[test]
fn token_array_reservation_preserves_exact_field_bytes_and_order() {
    for field in ["token_ids", "input_ids"] {
        for mut plan in [
            BodyPlan::new()
                .str("before", "first")
                .wire_field(field, Bytes::from_static(b"[ 1, 2 ,4294967295 ]"))
                .str("after", "last"),
            BodyPlan::new()
                .str("before", "first")
                .literal(field, serde_json::json!([0, 1, u32::MAX]))
                .str("after", "last"),
        ] {
            let expected = plan.materialize_standalone().unwrap();
            let interior = plan.take_token_array(field).unwrap();
            let mut store = LayeredSegmentBuilder::new();
            let mut builder = ProgramBuilder::new();
            let handle = store.intern_raw(interior).unwrap();
            let items = [PromptItem::TokenIds(ByteView::new(&store, handle).unwrap())];
            let id = builder
                .node(Some(ProgramId::EMPTY), &items, 0, 0, &store)
                .unwrap();
            let arena = builder.finish();
            let store = store.freeze().unwrap();
            let mut cursor = ProgramCursor::default();
            let mut emission = ProgramEmission::new(&arena, id, &store, &NoSplices, &mut cursor);
            let actual = emit_program(
                &plan,
                &store,
                &Overrides::new(),
                &mut emission,
                &RequestBindings::default(),
                JsonEmitter::default(),
            )
            .unwrap();
            assert_eq!(actual, expected);
            assert!(plan.take_token_array(field).is_err());
        }
    }
}

#[test]
fn token_spans_round_trip_validate_and_remap_without_weakening_messages() {
    let mut store = LayeredSegmentBuilder::new();
    let handle = store
        .intern_raw(Bytes::from_static(b" 1, 2 ,4294967295 "))
        .unwrap();
    let view = ByteView::new(&store, handle).unwrap();
    let mut builder = ProgramBuilder::new();
    assert!(
        builder
            .node(None, &[PromptItem::Seg(view)], 0, 0, &store)
            .is_err()
    );
    let id = builder
        .node(None, &[PromptItem::TokenIds(view)], 3, 0, &store)
        .unwrap();
    let arena = builder.finish();
    let decoded: aiperf_core::segment_store::program::ProgramArena =
        serde_json::from_slice(&serde_json::to_vec(arena.as_ref()).unwrap()).unwrap();
    decoded.validate(&store).unwrap();
    assert_eq!(decoded.node(id).unwrap().counts.tokens, 3);
    assert_eq!(decoded.node(id).unwrap().counts.messages, 1);
    let remapped = {
        let mut relocation = aiperf_core::segment_store::StoreRelocation::new();
        let mut target = LayeredSegmentBuilder::new();
        relocation.import_all(&store, &mut target).unwrap();
        let target = target.freeze().unwrap();
        let remapped = decoded.relocate(&store, &target, &relocation).unwrap();
        remapped.validate(&target).unwrap();
        remapped
    };
    let remapped = remapped.remap_splices(Ok).unwrap();
    remapped.validate(&store).unwrap();
    assert_eq!(
        remapped.own_items(id).unwrap(),
        &[PromptItem::TokenIds(view)]
    );
    for wire in [
        b"".as_slice(),
        b" ",
        b"{}",
        b"-1",
        b"1,",
        b"1,true",
        b"4294967296",
    ] {
        let handle = store.intern_raw(Bytes::copy_from_slice(wire)).unwrap();
        let mut builder = ProgramBuilder::new();
        assert!(
            builder
                .node(
                    None,
                    &[PromptItem::TokenIds(ByteView::new(&store, handle).unwrap())],
                    0,
                    0,
                    &store
                )
                .is_err(),
            "{wire:?}"
        );
    }
}

#[test]
fn rejected_token_arrays_leave_the_original_envelope_untouched() {
    for wire in [
        b" [1]".as_slice(),
        b"[1] ",
        b"[-1]",
        b"[4294967296]",
        b"[1.5]",
        b"[true]",
        b"[\"1\"]",
        b"{}",
        b"[1,]",
        b"[]",
        b"[ ]",
    ] {
        let mut plan = BodyPlan::new().wire_field("token_ids", Bytes::copy_from_slice(wire));
        let original = plan.clone();
        assert!(plan.take_token_array("token_ids").is_err(), "{wire:?}");
        assert_eq!(plan, original);
    }
}
