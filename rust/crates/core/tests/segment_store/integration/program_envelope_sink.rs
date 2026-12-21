// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact whole-envelope emission through contiguous and retaining body sinks.

use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::body_plan::{
    BodyPlan, JsonEmitter, RequestBindings, emit_program, emit_program_contiguous,
    emit_program_to_sink, program_body_len,
};
use aiperf_core::segment_store::program::body::{StorePin, VectoredBodySink};
use aiperf_core::segment_store::program::emission::ProgramEmission;
use aiperf_core::segment_store::program::{
    ByteView, ProgramBuilder, PromptCounts, PromptItem, SpliceKey, SpliceSource,
};
use bytes::Bytes;
use std::sync::Arc;

use aiperf_core::segment_store::program::ProgramId;

#[test]
fn envelope_sink_retains_large_static_views_after_owners_drop() {
    let mut store = LayeredSegmentBuilder::new();
    let wire =
        Bytes::from(serde_json::to_vec(&serde_json::json!({"content": "λ".repeat(1024)})).unwrap());
    let handle = store.intern_raw(wire).unwrap();
    let mut builder = ProgramBuilder::new();
    let id = builder
        .node(
            None,
            &[PromptItem::Seg(ByteView::new(&store, handle).unwrap())],
            0,
            0,
            &store,
        )
        .unwrap();
    let arena = builder.finish();
    let store = Arc::new(store.freeze().unwrap());
    let source = Replies(Vec::new());
    let bindings = RequestBindings::default();
    let mut plan = BodyPlan::new().wire_array("messages", Vec::new());
    plan.take_wire_array("messages").unwrap();
    let mut cursor = arena.cursor();
    let mut emission = ProgramEmission::new(&arena, id, store.as_ref(), &source, &mut cursor);
    let expected = emit_program(
        &plan,
        store.as_ref(),
        &Overrides::new(),
        &mut emission,
        &bindings,
        JsonEmitter::default(),
    )
    .unwrap();
    let mut sink = VectoredBodySink::new(StorePin::new(store.clone()));
    emit_program_to_sink(&plan, store.as_ref(), &mut emission, &bindings, &mut sink).unwrap();
    let body = sink.finish().unwrap();
    assert_eq!(
        body.slice_count(),
        3,
        "large store view stays between inline brackets"
    );
    drop(store);
    drop(arena);
    let body = aiperf_core::segment_store::body_plan::RequestBody::views(body).unwrap();
    assert_eq!(body.to_wire().unwrap(), expected);
    assert_eq!(body.clone().into_wire().unwrap(), expected);
    let aiperf_core::segment_store::body_plan::RequestBody::Views(mut views) = body else {
        panic!("a view body must stay pinned across the request boundary");
    };
    use bytes::Buf;
    let first = views.chunk().len();
    views.advance(first);
    let first = views.chunk();
    assert!(first.starts_with(br#"{"content":"#));
    assert_eq!(
        views.remaining(),
        expected.len() - br#"{"messages":["#.len()
    );
}

#[test]
fn envelope_sink_handles_empty_prompt_and_rejects_unbound_envelopes() {
    let store = LayeredSegmentBuilder::new().freeze().unwrap();
    let arena = ProgramBuilder::new().finish();
    let source = Replies(Vec::new());
    let mut cursor = arena.cursor();
    let mut emission = ProgramEmission::new(&arena, ProgramId::EMPTY, &store, &source, &mut cursor);
    let bindings = RequestBindings::default();
    let mut plan = BodyPlan::new().wire_array("messages", Vec::new());
    plan.take_wire_array("messages").unwrap();
    assert_eq!(
        emit_program_contiguous(&plan, &store, &mut emission, &bindings)
            .unwrap()
            .as_ref(),
        br#"{"messages":[]}"#
    );
    assert!(
        emit_program_contiguous(
            &BodyPlan::new().str("model", "m"),
            &store,
            &mut emission,
            &bindings
        )
        .is_err()
    );
    assert!(
        emit_program_contiguous(
            &BodyPlan::Prebuilt(Bytes::from_static(b"{}")),
            &store,
            &mut emission,
            &bindings
        )
        .is_err()
    );
    plan = plan.literal("max_tokens", serde_json::json!(1));
    plan.reserve_output_token_limit("max_tokens").unwrap();
    assert!(emit_program_contiguous(&plan, &store, &mut emission, &bindings).is_err());
}

struct Replies(Vec<Bytes>);
impl SpliceSource for Replies {
    fn wires(&self, _: SpliceKey) -> &[Bytes] {
        &self.0
    }
    fn counts(&self, _: SpliceKey) -> PromptCounts {
        PromptCounts::default()
    }
    fn hole_values(&self, _: SpliceKey) -> &[Bytes] {
        &[]
    }
}

#[test]
fn envelope_sinks_match_json_emitter_for_static_dynamic_and_token_fields() {
    for tokens in [false, true] {
        let mut store = LayeredSegmentBuilder::new();
        let static_wire = if tokens {
            Bytes::from_static(b" 1, 2 ")
        } else {
            Bytes::from_static(br#"{"role":"user","content":"static"}"#)
        };
        let handle = store.intern_raw(static_wire).unwrap();
        let tools = store
            .intern_raw(Bytes::from_static(b"[ { \"type\" : \"function\" } ]"))
            .unwrap();
        let mut builder = ProgramBuilder::new();
        let view = ByteView::new(&store, handle).unwrap();
        let id = builder
            .node(
                None,
                &[
                    if tokens {
                        PromptItem::TokenIds(view)
                    } else {
                        PromptItem::Seg(view)
                    },
                    PromptItem::Splice(SpliceKey(0)),
                ],
                2,
                0,
                &store,
            )
            .unwrap();
        let arena = builder.finish();
        let store = Arc::new(store.freeze().unwrap());
        let pin = StorePin::new(store.clone());
        let replies = Replies(vec![if tokens {
            Bytes::from_static(b"3,4")
        } else {
            Bytes::from_static(br#"{"role":"assistant","content":"dynamic"}"#)
        }]);
        let mut plan = BodyPlan::new()
            .str("model", "model")
            .segment("tools", tools)
            .wire_array("reserved", Vec::new())
            .wire_field("opaque", Bytes::from_static(b"[ 9, 8 ]"))
            .wire_array("other", [Bytes::from_static(br#"{"x":1}"#)])
            .literal("escaped\"field", serde_json::json!("unicode λ\n"))
            .literal("max_tokens", serde_json::json!(1));
        plan.take_wire_array("reserved").unwrap();
        plan.reserve_output_token_limit("max_tokens").unwrap();
        for limit in [1, 9, 10, 1000, u32::MAX] {
            let bindings = RequestBindings {
                output_token_limit: Some(limit),
            };
            let mut cursor = arena.cursor();
            let mut emission =
                ProgramEmission::new(&arena, id, store.as_ref(), &replies, &mut cursor);
            let expected = emit_program(
                &plan,
                store.as_ref(),
                &Overrides::new(),
                &mut emission,
                &bindings,
                JsonEmitter::default(),
            )
            .unwrap();
            assert_eq!(
                program_body_len(&plan, store.as_ref(), &mut emission, &bindings).unwrap(),
                expected.len()
            );
            assert_eq!(
                emit_program_contiguous(&plan, store.as_ref(), &mut emission, &bindings).unwrap(),
                expected
            );
            let mut vectored = VectoredBodySink::new(pin.clone());
            emit_program_to_sink(
                &plan,
                store.as_ref(),
                &mut emission,
                &bindings,
                &mut vectored,
            )
            .unwrap();
            assert_eq!(vectored.finish().unwrap().into_contiguous(), expected);
        }
    }
}
