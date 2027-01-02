// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase-specific compiled roots and snapshot replacement fallback witnesses.

use std::sync::Arc;

use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpoint, RawEndpointConfig};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::body_plan::RequestBody;
use aiperf_core::segment_store::segment::MediaKind;
use aiperf_workloads::dataset::model::{ContentGroup, Conversation, ConversationContextMode, Turn};
use aiperf_workloads::dataset::request::{
    ConversationSession, EndpointRequestMaterializer, MaterializedRequest,
};
use aiperf_workloads::dataset::{Dataset, ResidentDatasetView};
use bytes::Bytes;
use smallvec::smallvec;

fn chat_endpoint() -> Box<dyn PreparedEndpoint> {
    EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap()
}

fn materialize(
    session: &ConversationSession,
    endpoint: &dyn PreparedEndpoint,
    phase: CreditPhase,
) -> MaterializedRequest {
    session
        .materialize_prepared(
            &EndpointRequestMaterializer,
            endpoint,
            "model",
            phase,
            &Overrides::new(),
            None,
        )
        .unwrap()
}

fn first_system_dataset() -> Dataset {
    let mut builder = LayeredSegmentBuilder::new();
    let host = builder
        .intern_text(
            String::from("system"),
            Bytes::from_static(b"host policy"),
            2,
        )
        .unwrap();
    let text = builder
        .intern_text(
            String::from("system"),
            Bytes::from_static(b"trace policy"),
            5,
        )
        .unwrap();
    let image = builder
        .intern_media(
            MediaKind::Image,
            Bytes::from_static(b"http://example/image.png"),
        )
        .unwrap();
    // Accepted prelowered message wires retain authored JSON key order. The
    // composed media describes the same message and supplies warmup's re-render.
    // A content-first wire makes phase-dependent first-system folding observable.
    let lowered = builder
        .intern_message(
            "system",
            Bytes::from_static(
                br#"{"content":[{"type":"text","text":"trace policy"},{"type":"image_url","image_url":{"url":"http://example/image.png"}}],"role":"system"}"#,
            ),
            &[] as &[u32],
        )
        .unwrap();
    let mut conversation = Conversation::new("warmup-root");
    conversation.system = Some(host);
    conversation.turns.push(Turn {
        role: Some("system".into()),
        content: smallvec![
            ContentGroup {
                kind: MediaKind::Text,
                name: "".into(),
                handles: smallvec![text],
                uuids: smallvec![],
                intentional_empty: false,
            },
            ContentGroup {
                kind: MediaKind::Image,
                name: "".into(),
                handles: smallvec![image],
                uuids: smallvec![],
                intentional_empty: false,
            },
        ],
        body: smallvec![lowered],
        body_is_lowered: true,
        input_tokens: Some(5),
        max_tokens: Some(12),
        ..Turn::default()
    });
    Dataset::new(
        vec![conversation],
        Arc::new(builder.freeze().unwrap()),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        ConversationContextMode::MessageArrayWithResponses,
    )
    .unwrap()
}

fn effective_images(request: &MaterializedRequest, endpoint: &dyn PreparedEndpoint) -> Option<u32> {
    let wire = request.body.to_wire().unwrap();
    let value = serde_json::from_slice(&wire).unwrap();
    let extracted = endpoint.extract_payload_inputs(&value);
    if !extracted.owns_image_count {
        return request.image_count;
    }
    if let Some(known) = request.image_count {
        assert_eq!(
            known, extracted.image_count,
            "compiled evidence must describe the actual wire"
        );
    }
    Some(extracted.image_count)
}

#[test]
fn distinct_warmup_root_uses_compiled_views_without_changing_profile_root() {
    let endpoint = chat_endpoint();
    let baseline = first_system_dataset();
    let mut prepared = baseline.clone();
    prepared.lower_programs(endpoint.as_ref(), "model").unwrap();
    let mut ordinary = ConversationSession::new(Arc::new(baseline), "warmup-root".into()).unwrap();
    let prepared = Arc::new(prepared);
    assert!(ResidentDatasetView::full(prepared.clone()).has_prepared_request(0, 0));
    let mut compiled = ConversationSession::new(prepared, "warmup-root".into()).unwrap();
    ordinary.advance_to(0).unwrap();
    compiled.advance_to(0).unwrap();
    let selected_root = format!("{:?}", compiled.pin_context().unwrap());
    let mut phase_wires = Vec::new();
    for phase in [
        CreditPhase::Warmup,
        CreditPhase::Profiling,
        CreditPhase::Warmup,
    ] {
        let expected = materialize(&ordinary, endpoint.as_ref(), phase);
        let actual = materialize(&compiled, endpoint.as_ref(), phase);
        assert!(
            matches!(&actual.body, RequestBody::Views(_)),
            "{phase:?} must emit its compiled program, not formatter fallback"
        );
        let wire = actual.body.to_wire().unwrap();
        assert_eq!(wire, expected.body.to_wire().unwrap(), "{phase:?}");
        assert_eq!(actual.input_tokens, expected.input_tokens);
        assert_eq!(actual.input_tokens, Some(7));
        assert_eq!(
            effective_images(&actual, endpoint.as_ref()),
            effective_images(&expected, endpoint.as_ref())
        );
        assert_eq!(actual.image_count, Some(1));
        assert_eq!(actual.max_tokens, Some(12));
        assert_eq!(actual.streaming, expected.streaming);
        assert_eq!(actual.model, expected.model);
        assert_eq!(actual.turn_index, 0);
        assert!(actual.is_final_turn);
        assert_eq!(
            format!("{:?}", compiled.pin_context().unwrap()),
            selected_root
        );
        let body: serde_json::Value = serde_json::from_slice(&wire).unwrap();
        let media = serde_json::json!([
            {"type": "text", "text": "trace policy"},
            {"type": "image_url", "image_url": {"url": "http://example/image.png"}}
        ]);
        let messages = if phase == CreditPhase::Warmup {
            serde_json::json!([{
                "role": "system",
                "content": [
                    {"type": "text", "text": "host policy\n\n"},
                    {"type": "text", "text": "trace policy"},
                    {"type": "image_url", "image_url": {"url": "http://example/image.png"}}
                ]
            }])
        } else {
            serde_json::json!([
                {"role": "system", "content": "host policy"},
                {"content": media, "role": "system"}
            ])
        };
        assert_eq!(body["messages"], messages, "{phase:?}");
        phase_wires.push(wire);
    }
    assert_ne!(phase_wires[0], phase_wires[1]);
    assert_eq!(phase_wires[0], phase_wires[2]);
}

#[test]
fn snapshot_replacement_raw_tail_matches_unprepared_and_defers_missing_count_errors() {
    let endpoint = chat_endpoint();
    let mut builder = LayeredSegmentBuilder::new();
    let mut conversation = Conversation::new("snapshot-root");
    for (index, messages) in [
        serde_json::json!([{"role": "user", "content": "old root"}]),
        serde_json::json!([{"role": "user", "content": "replacement root"}]),
        serde_json::json!([
            {"role": "user", "content": "replacement root"},
            {"role": "user", "content": "uncompiled tail"}
        ]),
        serde_json::json!([
            {"role": "user", "content": "replacement root"},
            {"role": "user", "content": "uncompiled tail"},
            {"role": "user", "content": "missing count"}
        ]),
    ]
    .into_iter()
    .enumerate()
    {
        let raw = if index == 2 {
            serde_json::json!({"model":"model", "messages":messages, "stream":false})
        } else {
            messages
        };
        let handle = builder
            .intern_raw(Bytes::from(serde_json::to_vec(&raw).unwrap()))
            .unwrap();
        conversation.turns.push(Turn {
            raw_messages: (index != 2).then_some(handle),
            body: Turn::dispatch_body((index == 2).then_some(handle), None, &[]),
            input_tokens: (index < 2).then_some(index as u64 + 1),
            ..Turn::default()
        });
    }
    let baseline = Dataset::new(
        vec![conversation],
        Arc::new(builder.freeze().unwrap()),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        ConversationContextMode::MessageArrayWithResponses,
    )
    .unwrap();
    let mut prepared = baseline.clone();
    prepared.lower_programs(endpoint.as_ref(), "model").unwrap();
    let mut ordinary =
        ConversationSession::new(Arc::new(baseline), "snapshot-root".into()).unwrap();
    let mut compiled =
        ConversationSession::new(Arc::new(prepared), "snapshot-root".into()).unwrap();
    let root_identity = |session: &ConversationSession| {
        let pin = format!("{:?}", session.pin_context().unwrap());
        pin.rsplit_once(", turn:").unwrap().0.to_string()
    };
    let mut replacement_root = None;
    for index in 0..3 {
        ordinary.advance_to(index).unwrap();
        compiled.advance_to(index).unwrap();
        let expected = materialize(&ordinary, endpoint.as_ref(), CreditPhase::Profiling);
        let actual = materialize(&compiled, endpoint.as_ref(), CreditPhase::Profiling);
        assert_eq!(
            actual.body.to_wire().unwrap(),
            expected.body.to_wire().unwrap()
        );
        assert_eq!(actual.input_tokens, expected.input_tokens);
        assert_eq!(
            effective_images(&actual, endpoint.as_ref()),
            effective_images(&expected, endpoint.as_ref())
        );
        if index < 2 {
            assert!(matches!(&actual.body, RequestBody::Views(_)));
            if index == 1 {
                let root = root_identity(&compiled);
                assert!(root.contains("Compiled("));
                assert!(root.contains("first_turn: 1"));
                replacement_root = Some(root);
            }
        } else {
            assert_eq!(
                root_identity(&compiled),
                *replacement_root.as_ref().unwrap()
            );
            assert!(matches!(&actual.body, RequestBody::Wire(_)));
            let body: serde_json::Value =
                serde_json::from_slice(&actual.body.to_wire().unwrap()).unwrap();
            assert_eq!(
                body["messages"],
                serde_json::json!([
                    {"role": "user", "content": "replacement root"},
                    {"role": "user", "content": "uncompiled tail"}
                ])
            );
            assert_eq!(actual.input_tokens, None);
        }
    }
    for session in [&mut ordinary, &mut compiled] {
        session.advance_to(3).unwrap();
        let error = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap_err();
        match error {
            aiperf_workloads::dataset::DatasetError::Validation(message) => assert_eq!(
                message,
                "message-array turn is missing a composed input token count",
            ),
            other => panic!("missing count must retain its typed validation error: {other:?}"),
        }
    }
    assert_eq!(root_identity(&compiled), replacement_root.unwrap());
}
