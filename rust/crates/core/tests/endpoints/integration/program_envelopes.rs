// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prepared message dialects share the same reserved BodyPlan for program emission.

use aiperf_core::endpoints::RawEndpointConfig;
use aiperf_core::endpoints::models::Turn;
use aiperf_core::endpoints::registry::{EndpointRegistry, PreparedRequest};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::body_plan::{JsonEmitter, emit_program};
use aiperf_core::segment_store::program::emission::ProgramEmission;
use aiperf_core::segment_store::program::{
    ByteView, ProgramBuilder, PromptCounts, PromptItem, SpliceKey, SpliceSource,
};
use bytes::Bytes;
use serde_json::json;

struct Reply(Bytes);

impl SpliceSource for Reply {
    fn wires(&self, key: SpliceKey) -> &[Bytes] {
        assert_eq!(key, SpliceKey(0));
        std::slice::from_ref(&self.0)
    }
    fn counts(&self, _: SpliceKey) -> PromptCounts {
        PromptCounts::default()
    }
    fn hole_values(&self, _: SpliceKey) -> &[Bytes] {
        &[]
    }
}

#[test]
fn program_envelopes_match_regular_dialects_and_do_not_need_prompt_turns() {
    let registry = EndpointRegistry::builtin().unwrap();
    let user = Bytes::from_static(br#"{"role":"user","content":"question"}"#);
    let reply = Reply(Bytes::from_static(
        br#"{"role":"assistant","content":"answer"}"#,
    ));
    let mut store = LayeredSegmentBuilder::new();
    let handle = store.intern_raw(user.clone()).unwrap();
    let mut builder = ProgramBuilder::new();
    let program = builder
        .node(
            None,
            &[
                PromptItem::Seg(ByteView::new(&store, handle).unwrap()),
                PromptItem::Splice(SpliceKey(0)),
            ],
            0,
            0,
            &store,
        )
        .unwrap();
    let arena = builder.finish();
    let store = store.freeze().unwrap();
    for dialect in ["chat", "responses", "messages"] {
        for streaming in [false, true] {
            let endpoint = registry
                .prepare(
                    &RegistryId::new(dialect).unwrap(),
                    RawEndpointConfig {
                        streaming,
                        ..RawEndpointConfig::default()
                    },
                )
                .unwrap();
            for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
                let turn = Turn {
                    lowered: Some([user.clone(), reply.0.clone()].into_iter().collect()),
                    model: Some("node-model".into()),
                    max_tokens: Some(17),
                    raw_tools: Some(vec![json!({"name":"tool"})]),
                    raw_system: Some(vec![json!({"type":"text","text":"system"})]),
                    extra_body: Some(serde_json::from_value(json!({"seed":42})).unwrap()),
                    ..Turn::default()
                };
                let turns = [turn.clone()];
                let request = PreparedRequest::new(
                    "default-model",
                    &turns,
                    None,
                    None,
                    phase,
                    None,
                    None,
                    None,
                );
                let expected = endpoint
                    .format_payload(&request)
                    .unwrap()
                    .materialize_standalone()
                    .unwrap();
                let metadata_turns = [Turn {
                    lowered: None,
                    ..turn
                }];
                let metadata = PreparedRequest::new(
                    "default-model",
                    &metadata_turns,
                    None,
                    None,
                    phase,
                    None,
                    None,
                    None,
                );
                let envelope = endpoint
                    .format_program_envelope(&metadata)
                    .unwrap()
                    .unwrap();
                assert!(envelope.materialize_standalone().is_err());
                let mut cursor = arena.cursor();
                let mut invocation =
                    ProgramEmission::new(&arena, program, &store, &reply, &mut cursor);
                let actual = emit_program(
                    &envelope,
                    &store,
                    &Overrides::new(),
                    &mut invocation,
                    &aiperf_core::segment_store::body_plan::RequestBindings {
                        output_token_limit: Some(17),
                    },
                    JsonEmitter::default(),
                )
                .unwrap();
                assert_eq!(
                    actual, expected,
                    "{dialect}, streaming={streaming}, phase={phase:?}"
                );
            }
        }
    }
}

#[test]
fn endpoint_reader_requires_sealed_wires_and_preparation_copies_exact_bytes() {
    use aiperf_core::model::exchange::endpoint::Handle;
    use aiperf_core::model::exchange::endpoint::SegmentReader;
    use aiperf_core::segment_store::segment::{SegmentStore, SegmentStoreReader};

    let mut builder = LayeredSegmentBuilder::new();
    let exact = b" {\"role\": \"custom-role\", \"content\":\"hello\"} \n";
    let message = builder
        .intern_message("custom-role", exact, [7, u32::MAX])
        .unwrap();
    let raw = builder.intern_raw(b" { \"seed\" : 42 } ").unwrap();
    let tokens = builder
        .intern_token_ids_with_wire([1, 2], b"[ 1 , 2 ]")
        .unwrap();
    let text = builder.intern_text("user", b"hello", 1).unwrap();
    let media = builder
        .intern_media(
            aiperf_core::segment_store::segment::MediaKind::Audio,
            b"wav,AAAA",
        )
        .unwrap();
    let hashes = builder.intern_trace_hash_ids([-3, 4, -3], 512).unwrap();
    assert!(SegmentStoreReader::new(&builder).wire(message).is_none());
    let prepared = SegmentStoreReader::for_preparation(&builder)
        .wire(message)
        .unwrap();
    assert_eq!(prepared.as_ref(), exact);
    for handle in [text, media, hashes, Handle::new(u32::MAX)] {
        assert!(
            SegmentStoreReader::for_preparation(&builder)
                .wire(handle)
                .is_none()
        );
    }
    builder.intern_raw(vec![b'x'; 2 * 1024 * 1024]).unwrap();
    let store = builder.freeze().unwrap();
    let reader = SegmentStoreReader::new(&store);
    let wire = reader.wire(message).unwrap();
    assert_eq!(wire.as_ref(), exact);
    assert_eq!(
        wire.as_ptr(),
        store.bytes(store.view(message).unwrap()).unwrap().as_ptr()
    );
    assert_eq!(reader.wire(raw).unwrap().as_ref(), b" { \"seed\" : 42 } ");
    assert_eq!(reader.wire(tokens).unwrap().as_ref(), b"[ 1 , 2 ]");
    let node = store.node(message).unwrap();
    assert_eq!(node.role(), Some("custom-role"));
    assert_eq!(node.token_ids(), Some([7, u32::MAX].as_slice()));
    for handle in [text, media, hashes, Handle::new(u32::MAX)] {
        assert!(reader.wire(handle).is_none());
    }
    assert!(store.view(hashes).is_err());
    drop(store);
    assert_eq!(wire.as_ref(), exact);
    assert_eq!(prepared.as_ref(), exact);
}

#[test]
fn generation_slots_reuse_envelopes_and_preserve_authored_overrides() {
    use aiperf_core::segment_store::body_plan::RequestBindings;
    use aiperf_core::segment_store::program::ProgramId;
    let registry = EndpointRegistry::builtin().unwrap();
    let store = LayeredSegmentBuilder::new();
    let arena = ProgramBuilder::new().finish();
    let reply = Reply(Bytes::from_static(b"{}"));
    let mut cursor = arena.cursor();
    let mut invocation =
        ProgramEmission::new(&arena, ProgramId::EMPTY, &store, &reply, &mut cursor);
    for (dialect, field) in [
        ("chat", "max_completion_tokens"),
        ("responses", "max_output_tokens"),
        ("messages", "max_tokens"),
    ] {
        for use_legacy_max_tokens in [false, true] {
            let field = if dialect == "chat" && use_legacy_max_tokens {
                "max_tokens"
            } else {
                field
            };
            for endpoint_override in [false, true] {
                for turn_override in [false, true] {
                    let extra = |enabled: bool, value: u32| {
                        enabled.then(|| [(field.to_string(), json!(value))].into_iter().collect())
                    };
                    let endpoint = registry
                        .prepare(
                            &RegistryId::new(dialect).unwrap(),
                            RawEndpointConfig {
                                use_legacy_max_tokens,
                                extra: extra(endpoint_override, 77),
                                ..RawEndpointConfig::default()
                            },
                        )
                        .unwrap();
                    let mut turns = [Turn {
                        lowered: Some(Default::default()),
                        max_tokens: Some(1),
                        extra_body: extra(turn_override, 88),
                        ..Turn::default()
                    }];
                    let envelope = endpoint
                        .format_program_envelope(&PreparedRequest::new(
                            "m",
                            &turns,
                            None,
                            None,
                            CreditPhase::Profiling,
                            None,
                            None,
                            None,
                        ))
                        .unwrap()
                        .unwrap();
                    for value in [0, 9, 10, 1024, u32::MAX] {
                        turns[0].max_tokens = Some(value);
                        let request = PreparedRequest::new(
                            "m",
                            &turns,
                            None,
                            None,
                            CreditPhase::Profiling,
                            None,
                            None,
                            None,
                        );
                        let expected = endpoint
                            .format_payload(&request)
                            .unwrap()
                            .materialize_standalone()
                            .unwrap();
                        let actual = emit_program(
                            &envelope,
                            &store,
                            &Overrides::new(),
                            &mut invocation,
                            &RequestBindings {
                                output_token_limit: Some(value),
                            },
                            JsonEmitter::default(),
                        )
                        .unwrap();
                        assert_eq!(
                            actual, expected,
                            "{dialect}, use_legacy_max_tokens={use_legacy_max_tokens}, endpoint_override={endpoint_override}, turn_override={turn_override}, cap={value}"
                        );
                    }
                }
            }
        }
    }
}

/// Messages requires `max_tokens`, so it declares a default output cap and an
/// uncapped turn's envelope compiles that default as the plain u32 literal a
/// compiled request reserves as its numeric output slot. An extra-owned cap
/// keeps its own literal. Dialects without a required cap declare no default.
#[test]
fn messages_declares_the_default_cap_its_envelope_compiles() {
    use aiperf_core::segment_store::body_plan::{BodyPlan, FieldValue};
    let registry = EndpointRegistry::builtin().unwrap();
    for (dialect, default) in [
        ("messages", Some(1024)),
        ("chat", None),
        ("responses", None),
        ("completions", None),
    ] {
        let endpoint = registry
            .prepare(
                &RegistryId::new(dialect).unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        assert_eq!(endpoint.default_output_token_limit(), default, "{dialect}");
    }
    for (extra_owned, expected) in [(false, 1024), (true, 77)] {
        let endpoint = registry
            .prepare(
                &RegistryId::new("messages").unwrap(),
                RawEndpointConfig {
                    extra: extra_owned.then(|| {
                        [("max_tokens".to_string(), json!(77))]
                            .into_iter()
                            .collect()
                    }),
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let turns = [Turn {
            lowered: Some(Default::default()),
            max_tokens: None,
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "m",
            &turns,
            None,
            None,
            CreditPhase::Warmup,
            None,
            None,
            None,
        );
        let envelope = endpoint.format_program_envelope(&request).unwrap().unwrap();
        let BodyPlan::Fields(fields) = &envelope else {
            panic!("messages envelope must be a field plan");
        };
        let value = fields
            .fields()
            .iter()
            .find(|(name, _)| name.as_ref() == "max_tokens")
            .map(|(_, value)| value);
        assert!(
            matches!(value, Some(FieldValue::Literal(_))),
            "extra_owned={extra_owned}: {value:?}"
        );
        assert_eq!(
            envelope.literal_field("max_tokens"),
            Some(&json!(expected)),
            "extra_owned={extra_owned}"
        );
        let body: serde_json::Value = serde_json::from_slice(
            &endpoint
                .format_payload(&request)
                .unwrap()
                .materialize_standalone()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(body["max_tokens"], expected, "extra_owned={extra_owned}");
    }
}

#[test]
fn non_message_dialects_do_not_claim_a_reserved_message_envelope() {
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint = registry
        .prepare(
            &RegistryId::new("raw").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let turns = [Turn::default()];
    let request = PreparedRequest::new(
        "model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    assert!(
        endpoint
            .format_program_envelope(&request)
            .unwrap()
            .is_none()
    );
}
