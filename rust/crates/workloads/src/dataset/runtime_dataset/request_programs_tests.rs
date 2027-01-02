// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact authored export and request-table ownership witnesses.

use super::*;
use crate::dataset::model::{Conversation, SessionId, Turn};
use crate::dataset::request::ConversationSession;
use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::segment_store::LayeredSegmentBuilder;

#[test]
fn identical_envelopes_retain_distinct_extra_output_provenance() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let payload = serde_json::json!({"messages":[], "max_completion_tokens":3});
    let envelope = Arc::new(
        BodyPlan::from_object_reserving(payload.as_object().unwrap(), &["messages"]).unwrap(),
    );
    let store = LayeredSegmentBuilder::new().freeze().unwrap();
    let mut specs = SpecCompiler::default();
    let policy = specs.bind(endpoint.as_ref(), "model");
    let (unowned, _) = specs
        .intern(
            Arc::clone(&envelope),
            "messages",
            OutputLimitBinding::new(endpoint.as_ref(), Some(19), None),
            &store,
            policy,
        )
        .unwrap();
    let extras =
        serde_json::Map::from_iter([("max_completion_tokens".into(), serde_json::json!(3))]);
    let (owned, _) = specs
        .intern(
            Arc::clone(&envelope),
            "messages",
            OutputLimitBinding::new(endpoint.as_ref(), Some(19), Some(&extras)),
            &store,
            policy,
        )
        .unwrap();
    let (deduped, _) = specs
        .intern(
            Arc::clone(&envelope),
            "messages",
            OutputLimitBinding::new(endpoint.as_ref(), Some(19), Some(&extras)),
            &store,
            policy,
        )
        .unwrap();
    assert_ne!(unowned, owned);
    assert_eq!(owned, deduped);
    let programs = RequestPrograms {
        arena: Arc::new(ProgramArena::default()),
        profile: Vec::new(),
        warmup: Vec::new(),
        requests: Vec::new(),
        specs: specs.envelopes,
        policies: specs.policies,
        recorded_results: Vec::new(),
    };
    assert!(
        !programs.has_fixed_extra_output_limit(RequestPlan::Envelope { spec: unowned }, &envelope)
    );
    assert!(
        programs.has_fixed_extra_output_limit(RequestPlan::Envelope { spec: owned }, &envelope)
    );
    let mut changed = envelope.as_ref().clone();
    changed.set_literal("max_completion_tokens", serde_json::json!(5));
    assert!(
        !programs.has_fixed_extra_output_limit(RequestPlan::Envelope { spec: owned }, &changed)
    );
}

#[test]
fn identity_interning_preserves_dispatch_and_empty_request_warnings() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tracing_subscriber::prelude::*;

    struct Warnings(Arc<AtomicUsize>);
    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Warnings {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if *event.metadata().level() <= tracing::Level::WARN {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let expected =
        serde_json::json!({"model":"model", "messages":[{"role":"user","content":"actual"}]});
    let envelope =
        BodyPlan::from_object_reserving(expected.as_object().unwrap(), &["messages"]).unwrap();
    let store = LayeredSegmentBuilder::new().freeze().unwrap();
    let mut specs = SpecCompiler::default();
    let policy = specs.bind(endpoint.as_ref(), "model");
    let warnings = Arc::new(AtomicUsize::new(0));
    let subscriber = tracing::Dispatch::new(
        tracing_subscriber::registry().with(Warnings(Arc::clone(&warnings))),
    );
    let (id, _) = tracing::dispatcher::with_default(&subscriber, || {
        // Re-register callsites against this test's dispatcher: the global
        // callsite interest cache is process-wide, and another test's
        // subscriber may have disabled these callsites first (parallel-run
        // interleaving). Same idiom as core::clock::real_clock tests.
        tracing::callsite::rebuild_interest_cache();
        specs.intern(
            Arc::new(envelope),
            "messages",
            OutputLimitBinding::default(),
            &store,
            policy,
        )
    })
    .unwrap();
    assert_eq!(warnings.load(Ordering::Relaxed), 0);
    let mut dispatched = specs.envelopes[id.0 as usize].envelope.as_ref().clone();
    dispatched
        .fill_reserved(
            "messages",
            smallvec::smallvec![Bytes::from_static(br#"{"role":"user","content":"actual"}"#)],
        )
        .unwrap();
    let actual: serde_json::Value = serde_json::from_slice(
        &JsonBodyMaterializer::materialize(&dispatched, &store, &Overrides::new()).unwrap(),
    )
    .unwrap();
    assert_eq!(actual, expected);

    let mut empty = specs.envelopes[id.0 as usize].envelope.as_ref().clone();
    tracing::dispatcher::with_default(&subscriber, || {
        // See above: rebuild so the WARN callsite is live for this dispatcher.
        tracing::callsite::rebuild_interest_cache();
        empty.fill_reserved("messages", SmallVec::new())
    })
    .unwrap();
    assert_eq!(warnings.load(Ordering::Relaxed), 1);
}

fn effective_images(
    request: &crate::dataset::request::MaterializedRequest,
    endpoint: &dyn PreparedEndpoint,
) -> Option<u32> {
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
fn message_views_reuse_exact_bytes_and_intern_transformed_bytes() {
    let original = Bytes::from_static(br#"{"role":"user","content":"unchanged"}"#);
    let mut builder = LayeredSegmentBuilder::new();
    let handle = builder.intern_message("user", &original, [1]).unwrap();
    let second = Bytes::from_static(br#"{"role":"assistant","content":"second"}"#);
    let second_handle = builder.intern_message("assistant", &second, [2]).unwrap();
    let handles = [handle, second_handle];
    let frozen = Arc::new(builder.freeze().unwrap());
    let source = ByteView::new(frozen.as_ref(), handle).unwrap();
    let second_source = ByteView::new(frozen.as_ref(), second_handle).unwrap();
    let mut store = LayeredSegmentBuilder::over(frozen).unwrap();
    let equal_copy = original.to_vec();
    for (preferred, wire, expected) in [
        (0, equal_copy.as_slice(), source),
        (1, second.as_ref(), second_source),
        (0, second.as_ref(), second_source),
        (usize::MAX, equal_copy.as_slice(), source),
    ] {
        assert_eq!(
            intern_message_wire(&mut store, &handles, preferred, wire).unwrap(),
            expected
        );
    }
    assert_eq!(store.len(), 2);

    let changed = br#"{"role":"user","content":"folded system + unchanged"}"#;
    let transformed = intern_message_wire(&mut store, &handles, 0, changed).unwrap();
    assert_ne!(transformed, source);
    assert_eq!(store.bytes(transformed).unwrap(), changed);
    assert_eq!(store.len(), 3);
    assert_eq!(
        intern_message_wire(&mut store, &handles, 0, changed).unwrap(),
        transformed
    );
    assert_eq!(store.len(), 3);
}

#[test]
fn resident_programs_share_composed_messages_with_byte_exact_bodies() {
    use crate::dataset::request::EndpointRequestMaterializer;
    use aiperf_core::endpoints::{ShapeLowerer, TurnMessageLowerer};

    for omit_authored in [false, true] {
        for dialect in ["chat", "messages", "responses"] {
            let endpoint = EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &RegistryId::new(dialect).unwrap(),
                    RawEndpointConfig::default(),
                )
                .unwrap();
            let lowerer = ShapeLowerer::for_descriptor_id(dialect).unwrap();
            for mode in [
                ConversationContextMode::DeltasWithResponses,
                ConversationContextMode::DeltasWithoutResponses,
                ConversationContextMode::MessageArrayWithResponses,
                ConversationContextMode::MessageArrayWithoutResponses,
            ] {
                let mut store = LayeredSegmentBuilder::new();
                let mut conversation = Conversation::new("shared-message");
                for (index, text) in [
                    "quotes: \\\"; unicode: 雪; newline:\n",
                    "distinct second prompt",
                ]
                .into_iter()
                .enumerate()
                {
                    let lowered = lowerer
                        .lower_turn(&aiperf_core::endpoints::models::Turn {
                            raw_messages: Some(vec![serde_json::json!({
                                "role": "user", "content": text
                            })]),
                            ..Default::default()
                        })
                        .unwrap();
                    let mut turn = Turn {
                        // Snapshot diffing needs individual parsed messages, not an opaque lowered turn.
                        body_is_lowered: mode
                            != ConversationContextMode::MessageArrayWithoutResponses,
                        input_tokens: Some(1),
                        max_tokens: Some(17),
                        ..Turn::default()
                    };
                    if matches!(
                        mode,
                        ConversationContextMode::MessageArrayWithResponses
                            | ConversationContextMode::MessageArrayWithoutResponses
                    ) && let Some(previous) = conversation.turns.last()
                    {
                        turn.body.extend_from_slice(&previous.body);
                    }
                    for wire in &lowered {
                        turn.body.push(
                            store
                                .intern_message("user", wire, [index as u32 + 1])
                                .unwrap(),
                        );
                    }
                    conversation.turns.push(turn);
                }
                assert_ne!(conversation.turns[0].body, conversation.turns[1].body);
                let original_len = store.len();
                let mut dataset = Dataset::new(
                    vec![conversation],
                    Arc::new(store.freeze().unwrap()),
                    Arc::new(ProgramArena::default()),
                    "sequential",
                    mode,
                )
                .unwrap();
                let reference = dataset.clone();
                if omit_authored {
                    dataset = dataset.without_authored_input_programs();
                }
                dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
                assert_eq!(
                    dataset
                        .request_programs
                        .as_ref()
                        .unwrap()
                        .requests
                        .iter()
                        .flatten()
                        .all(Option::is_none),
                    omit_authored,
                );
                assert_eq!(dataset.segments().len(), original_len, "{dialect} {mode:?}");
                let mut actual =
                    ConversationSession::new(Arc::new(dataset), SessionId::from("shared-message"))
                        .unwrap();
                let mut expected = ConversationSession::new(
                    Arc::new(reference),
                    SessionId::from("shared-message"),
                )
                .unwrap();
                for index in 0..2 {
                    actual.advance_to(index).unwrap();
                    expected.advance_to(index).unwrap();
                    assert_eq!(
                        actual
                            .materialize_authored_input_prepared(endpoint.as_ref(), "model")
                            .unwrap()
                            .to_wire()
                            .unwrap(),
                        expected
                            .materialize_authored_input_prepared(endpoint.as_ref(), "model")
                            .unwrap()
                            .to_wire()
                            .unwrap(),
                    );
                    for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
                        if index != 0 && phase == CreditPhase::Warmup {
                            continue;
                        }
                        let materialize = |session: &ConversationSession| {
                            session
                                .materialize_prepared(
                                    &EndpointRequestMaterializer,
                                    endpoint.as_ref(),
                                    "model",
                                    phase,
                                    &Overrides::new(),
                                    None,
                                )
                                .unwrap()
                        };
                        let left = materialize(&actual);
                        let right = materialize(&expected);
                        assert!(matches!(
                            &left.body,
                            aiperf_core::segment_store::body_plan::RequestBody::Views(_)
                        ));
                        assert_eq!(
                            left.body.to_wire().unwrap(),
                            right.body.to_wire().unwrap(),
                            "{dialect} {mode:?} {phase:?} turn={index}"
                        );
                        assert_eq!(left.input_tokens, right.input_tokens);
                        // The boundary must survive the cached
                        // program path, not only a direct `format_payload`.
                        // The uncached reference formats the whole history at
                        // dispatch; the cached path must record the same
                        // boundary on the per-turn compiled request.
                        assert_eq!(
                            left.current_turn_boundary, right.current_turn_boundary,
                            "cached boundary must match the uncached reference: \
                             {dialect} {mode:?} {phase:?} turn={index}"
                        );
                        if dialect == "responses" {
                            assert!(
                                left.current_turn_boundary.is_some(),
                                "cached Responses dispatch must carry the recorded \
                                 current-turn boundary: {mode:?} {phase:?} turn={index}"
                            );
                        }
                    }
                    if index == 0 && actual.should_capture_response() {
                        let mut reply = aiperf_core::endpoints::models::Turn {
                            raw_messages: Some(vec![
                                serde_json::json!({"role":"assistant","content":"reply"}),
                            ]),
                            ..Default::default()
                        };
                        reply.lowered = Some(
                            ShapeLowerer::for_descriptor_id(dialect)
                                .unwrap()
                                .lower_turn(&reply)
                                .unwrap(),
                        );
                        actual.capture_response(reply.clone(), 1, Some(0)).unwrap();
                        expected.capture_response(reply, 1, Some(0)).unwrap();
                    }
                }
            }
        }
    }
}

/// A captured reply is every output item of the live response, so a
/// reasoning or tool-calling model splices two or more wires per turn. The
/// cached program's current-turn boundary is a tail count, so it must not drift
/// with the number of spliced wires: it must equal the uncached reference and
/// the materialized bodies must stay byte-identical.
#[test]
fn multi_item_replies_keep_cached_current_turn_boundary_parity() {
    use crate::dataset::request::EndpointRequestMaterializer;

    let dialect = "responses";
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new(dialect).unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    // Reply shapes a live Responses stream can capture. `lowered` is built from
    // the raw items directly, as the live-delta history path does, so a
    // reasoning item survives into the splice instead of being filtered as a
    // replay-unsafe output item.
    let reply_shapes: [(&str, Vec<serde_json::Value>); 3] = [
        (
            "single-message",
            vec![serde_json::json!({"role":"assistant","content":"reply"})],
        ),
        (
            "reasoning+message",
            vec![
                serde_json::json!({
                    "type":"reasoning",
                    "summary":[{"type":"summary_text","text":"think"}],
                }),
                serde_json::json!({"role":"assistant","content":"reply"}),
            ],
        ),
        (
            "tool-call",
            vec![
                serde_json::json!({"role":"assistant","content":"calling"}),
                serde_json::json!({
                    "type":"function_call",
                    "call_id":"call_1",
                    "name":"bash",
                    "arguments":"{}",
                }),
            ],
        ),
    ];

    let mut rows = 0usize;
    let mut mismatches = Vec::new();
    for (reply_name, raw_reply) in reply_shapes {
        for prompts in [false, true] {
            for mode in [
                ConversationContextMode::DeltasWithoutResponses,
                ConversationContextMode::MessageArrayWithoutResponses,
            ] {
                // A snapshot-format extension can add several authored items
                // after the last reply (a tool result followed by the next user
                // prompt). Only the tool-call reply emits `call_1`, so the
                // multi-message extension is exercised against that shape.
                for multi_message in [false, true] {
                    if multi_message && reply_name != "tool-call" {
                        continue;
                    }
                    let mut store = LayeredSegmentBuilder::new();
                    let mut conversation = Conversation::new("multi-item-reply");
                    if prompts {
                        conversation.system =
                            Some(store.intern_text("system", "HOSTSYS", 1).unwrap());
                        conversation.user_context =
                            Some(store.intern_text("user", "CTX", 1).unwrap());
                    }
                    for (index, text) in ["first prompt", "second prompt", "third prompt"]
                        .into_iter()
                        .enumerate()
                    {
                        let mut raw = Vec::new();
                        if prompts && index == 0 {
                            raw.push(serde_json::json!({"role":"system","content":"AUTHSYS"}));
                        }
                        if multi_message && index == 1 {
                            raw.push(serde_json::json!({
                                "type":"function_call_output",
                                "call_id":"call_1",
                                "output":"ok",
                            }));
                        }
                        raw.push(serde_json::json!({"role":"user","content":text}));
                        let lowered = raw
                            .iter()
                            .map(|message| Bytes::from(serde_json::to_vec(message).unwrap()))
                            .collect::<Vec<_>>();
                        let mut turn = Turn {
                            // Snapshot diffing needs individual parsed messages, not an opaque lowered turn.
                            body_is_lowered: mode
                                != ConversationContextMode::MessageArrayWithoutResponses,
                            input_tokens: Some(1),
                            max_tokens: Some(17),
                            ..Turn::default()
                        };
                        if matches!(
                            mode,
                            ConversationContextMode::MessageArrayWithResponses
                                | ConversationContextMode::MessageArrayWithoutResponses
                        ) && let Some(previous) = conversation.turns.last()
                        {
                            turn.body.extend_from_slice(&previous.body);
                        }
                        for (position, wire) in lowered.iter().enumerate() {
                            let role = raw[position.min(raw.len() - 1)]["role"]
                                .as_str()
                                .unwrap_or("tool")
                                .to_owned();
                            turn.body.push(
                                store
                                    .intern_message(role, wire, [index as u32 + 1])
                                    .unwrap(),
                            );
                        }
                        conversation.turns.push(turn);
                    }
                    let mut dataset = Dataset::new(
                        vec![conversation],
                        Arc::new(store.freeze().unwrap()),
                        Arc::new(ProgramArena::default()),
                        "sequential",
                        mode,
                    )
                    .unwrap();
                    let reference = dataset.clone();
                    dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
                    let mut actual = ConversationSession::new(
                        Arc::new(dataset),
                        SessionId::from("multi-item-reply"),
                    )
                    .unwrap();
                    let mut expected = ConversationSession::new(
                        Arc::new(reference),
                        SessionId::from("multi-item-reply"),
                    )
                    .unwrap();
                    for index in 0..3 {
                        actual.advance_to(index).unwrap();
                        expected.advance_to(index).unwrap();
                        let materialize = |session: &ConversationSession| {
                            session
                                .materialize_prepared(
                                    &EndpointRequestMaterializer,
                                    endpoint.as_ref(),
                                    "model",
                                    CreditPhase::Profiling,
                                    &Overrides::new(),
                                    None,
                                )
                                .unwrap()
                        };
                        let left = materialize(&actual);
                        let right = materialize(&expected);
                        let left_wire = left.body.to_wire().unwrap();
                        let right_wire = right.body.to_wire().unwrap();
                        rows += 1;
                        if left.current_turn_boundary != right.current_turn_boundary
                            || left_wire != right_wire
                        {
                            mismatches.push(format!(
                                "reply={reply_name} prompts={prompts} mode={mode:?} turn={index} \
                             cached={:?} uncached={:?} cached_body={} uncached_body={}",
                                left.current_turn_boundary,
                                right.current_turn_boundary,
                                String::from_utf8_lossy(&left_wire),
                                String::from_utf8_lossy(&right_wire),
                            ));
                        }
                        if multi_message && index == 1 {
                            // The extension after the last reply carries
                            // two authored items (tool result + user prompt). The
                            // current-turn tail must retain both, not only the last
                            // piece.
                            assert_eq!(
                                left.current_turn_boundary
                                    .as_ref()
                                    .map(|boundary| boundary.tail),
                                Some(2),
                                "multi-message extension tail: {mode:?} cached turn={index}"
                            );
                            assert_eq!(
                                right
                                    .current_turn_boundary
                                    .as_ref()
                                    .map(|boundary| boundary.tail),
                                Some(2),
                                "multi-message extension tail: {mode:?} uncached turn={index}"
                            );
                        }
                        if actual.should_capture_response() {
                            let mut reply = aiperf_core::endpoints::models::Turn {
                                raw_messages: Some(raw_reply.clone()),
                                ..aiperf_core::endpoints::models::Turn::default()
                            };
                            reply.lowered = Some(
                                raw_reply
                                    .iter()
                                    .map(|message| {
                                        Bytes::from(serde_json::to_vec(message).unwrap())
                                    })
                                    .collect(),
                            );
                            actual.capture_response(reply.clone(), 1, Some(0)).unwrap();
                            expected.capture_response(reply, 1, Some(0)).unwrap();
                        }
                    }
                }
            }
        }
    }
    assert!(
        rows >= 24,
        "expected the full reply/mode/prompt matrix, got {rows} rows"
    );
    assert!(
        mismatches.is_empty(),
        "{} cached/uncached boundary mismatches:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

#[test]
fn recorded_results_keep_program_and_structural_reply_paths_byte_identical() {
    use crate::dataset::request::EndpointRequestMaterializer;
    use aiperf_core::endpoints::{ShapeLowerer, TurnMessageLowerer};
    use aiperf_core::segment_store::body_plan::RequestBody;

    for dialect in ["chat", "messages", "responses"] {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new(dialect).unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        for mode in [
            ConversationContextMode::DeltasWithResponses,
            ConversationContextMode::DeltasWithoutResponses,
            ConversationContextMode::MessageArrayWithResponses,
            ConversationContextMode::MessageArrayWithoutResponses,
        ] {
            for reply_variant in 0..4 {
                let mut store = LayeredSegmentBuilder::new();
                let mut conversation = Conversation::new("recorded-results");
                let first = serde_json::json!([
                    {"role":"user","content":"question"},
                    {"role":"assistant","content":null,"tool_calls":[{
                        "id":"call", "type":"function", "function":{"name":"tool","arguments":"{}"}
                    }]},
                    {"role":"tool","tool_call_id":"call","content":"result"}
                ]);
                let next = serde_json::json!({"role":"user","content":"continue"});
                let second = if matches!(
                    mode,
                    ConversationContextMode::MessageArrayWithResponses
                        | ConversationContextMode::MessageArrayWithoutResponses
                ) {
                    let mut messages = first.as_array().unwrap().clone();
                    messages.push(next);
                    serde_json::Value::Array(messages)
                } else {
                    serde_json::json!([next])
                };
                for (index, messages) in [first, second].into_iter().enumerate() {
                    conversation.turns.push(Turn {
                        raw_messages: Some(
                            store
                                .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                                .unwrap(),
                        ),
                        input_tokens: Some(index as u64 + 1),
                        ..Turn::default()
                    });
                }
                let mut dataset = Dataset::new(
                    vec![conversation],
                    Arc::new(store.freeze().unwrap()),
                    Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                    "sequential",
                    mode,
                )
                .unwrap();
                let reference = dataset.clone();
                dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
                let programs = dataset.request_programs.as_ref().unwrap();
                assert!(programs.warmup(0, 0).is_some(), "{dialect} {mode:?}");
                for index in 0..2 {
                    assert!(
                        matches!(
                            programs.profile(0, index).unwrap().plan,
                            RequestPlan::Program { .. }
                        ),
                        "{dialect} {mode:?}"
                    );
                }
                let mut actual = ConversationSession::new(
                    Arc::new(dataset),
                    SessionId::from("recorded-results"),
                )
                .unwrap();
                let mut expected = ConversationSession::new(
                    Arc::new(reference),
                    SessionId::from("recorded-results"),
                )
                .unwrap();
                let materialize = |session: &ConversationSession, phase| {
                    session.materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        "model",
                        phase,
                        &Overrides::new(),
                        None,
                    )
                };
                actual.advance_to(0).unwrap();
                expected.advance_to(0).unwrap();
                for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
                    let left = materialize(&actual, phase).unwrap();
                    let right = materialize(&expected, phase).unwrap();
                    assert!(matches!(&left.body, RequestBody::Views(_)));
                    assert_eq!(
                        left.body.to_wire().unwrap(),
                        right.body.to_wire().unwrap(),
                        "{dialect} {mode:?} {phase:?}"
                    );
                    assert_eq!(left.input_tokens, right.input_tokens);
                }
                if actual.should_capture_response() {
                    let mut reply = aiperf_core::endpoints::models::Turn {
                        raw_messages: Some(vec![serde_json::json!({
                            "role":"assistant","content":"reply", "tool_calls":[{
                                "id":"call", "type":"function", "function":{"name":"tool","arguments":"{}"}
                            }]
                        })]),
                        ..Default::default()
                    };
                    if reply_variant != 1 {
                        reply.lowered = Some(
                            ShapeLowerer::for_descriptor_id(dialect)
                                .unwrap()
                                .lower_turn(&reply)
                                .unwrap(),
                        );
                    }
                    if reply_variant == 3 {
                        reply.extra_body = Some(serde_json::Map::from_iter([(
                            "reply_extra".into(),
                            serde_json::json!(true),
                        )]));
                    }
                    let images = (reply_variant != 2).then_some(0);
                    actual.capture_response(reply.clone(), 2, images).unwrap();
                    expected.capture_response(reply, 2, images).unwrap();
                }
                actual.advance_to(1).unwrap();
                expected.advance_to(1).unwrap();
                let left = materialize(&actual, CreditPhase::Profiling).unwrap();
                let right = materialize(&expected, CreditPhase::Profiling).unwrap();
                assert_eq!(
                    left.body.to_wire().unwrap(),
                    right.body.to_wire().unwrap(),
                    "{dialect} {mode:?} reply={reply_variant}"
                );
                assert_eq!(left.input_tokens, right.input_tokens);
                assert_eq!(
                    effective_images(&left, endpoint.as_ref()),
                    effective_images(&right, endpoint.as_ref())
                );
            }
        }
    }
}

#[test]
fn complete_envelope_identity_preserves_metadata_representation() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("completions").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let mut specs = SpecCompiler::default();
    let policy = specs.bind(endpoint.as_ref(), "model");
    let store = LayeredSegmentBuilder::new().freeze().unwrap();
    let literal = Arc::new(BodyPlan::new().literal("model", serde_json::json!("model")));
    let opaque = Arc::new(BodyPlan::new().wire_field("model", Bytes::from_static(b"\"model\"")));
    let wire = JsonBodyMaterializer::materialize(&literal, &store, &Overrides::new()).unwrap();
    assert_eq!(
        wire,
        JsonBodyMaterializer::materialize(&opaque, &store, &Overrides::new()).unwrap()
    );
    let first = specs
        .intern_body(
            Arc::clone(&literal),
            wire.clone(),
            policy,
            endpoint.as_ref(),
            None,
        )
        .unwrap();
    let second = specs
        .intern_body(opaque, wire.clone(), policy, endpoint.as_ref(), None)
        .unwrap();
    let third = specs
        .intern_body(
            Arc::new(BodyPlan::Prebuilt(wire.clone())),
            wire.clone(),
            policy,
            endpoint.as_ref(),
            None,
        )
        .unwrap();
    assert_ne!(first, second);
    assert_ne!(first, third);
    assert_ne!(second, third);
    assert_eq!(
        specs
            .intern_body(literal, wire, policy, endpoint.as_ref(), None)
            .unwrap(),
        first
    );
    assert_eq!(specs.envelopes.len(), 3);
}

#[test]
fn nim_flattened_wire_keeps_typed_image_evidence_in_both_orders() {
    use crate::dataset::model::{ContentGroup, MediaKind};
    use crate::dataset::request::EndpointRequestMaterializer;
    const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAeklEQVR4nO3PUQkAIBTAwBfFKEYzuiH8OITBAtzmrP11wwUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWPHYB+9kA0+ZJiP0AAAAASUVORK5CYII=";
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("nim_embeddings").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    for image in [PNG, "https://example.test/image.png"] {
        for reversed in [false, true] {
            let mut store = LayeredSegmentBuilder::new();
            let text = store
                .intern_text("user", Bytes::from_static(b"alpha"), 1)
                .unwrap();
            let flat = store
                .intern_text("user", Bytes::from(format!("alpha {image}")), 1)
                .unwrap();
            let image_handle = store
                .intern_media(MediaKind::Image, Bytes::from(image.to_owned()))
                .unwrap();
            let group = |kind, handle| ContentGroup {
                kind,
                name: "".into(),
                handles: smallvec::smallvec![handle],
                uuids: smallvec::smallvec![],
                intentional_empty: false,
            };
            let mut paired = Conversation::new("paired");
            paired.turns.push(Turn {
                content: smallvec::smallvec![
                    group(MediaKind::Text, text),
                    group(MediaKind::Image, image_handle)
                ],
                input_tokens: Some(1),
                ..Turn::default()
            });
            let mut literal = Conversation::new("literal");
            literal.turns.push(Turn {
                content: smallvec::smallvec![group(MediaKind::Text, flat)],
                input_tokens: Some(1),
                ..Turn::default()
            });
            let conversations = if reversed {
                vec![literal, paired]
            } else {
                vec![paired, literal]
            };
            let mut dataset = Dataset::new(
                conversations,
                Arc::new(store.freeze().unwrap()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                ConversationContextMode::MessageArrayWithResponses,
            )
            .unwrap();
            let reference = Arc::new(dataset.clone());
            dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
            assert_eq!(dataset.request_programs.as_ref().unwrap().specs.len(), 2);
            let dataset = Arc::new(dataset);
            let mut wires = Vec::new();
            for (id, expected) in [("paired", 1), ("literal", 0)] {
                for source in [&dataset, &reference] {
                    let mut session =
                        ConversationSession::new(Arc::clone(source), SessionId::from(id)).unwrap();
                    session.advance_to(0).unwrap();
                    let materialized = session
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "model",
                            CreditPhase::Profiling,
                            &Overrides::new(),
                            None,
                        )
                        .unwrap();
                    assert_eq!(materialized.image_count, Some(expected));
                    wires.push(materialized.body.to_wire().unwrap());
                    let mut overrides = Overrides::new();
                    overrides.insert("input", serde_json::json!(["replacement"]));
                    let replaced = session
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "model",
                            CreditPhase::Profiling,
                            &overrides,
                            None,
                        )
                        .unwrap();
                    assert_eq!(replaced.image_count, None);
                }
            }
            assert!(wires.windows(2).all(|pair| pair[0] == pair[1]));
            let payload: serde_json::Value = serde_json::from_slice(&wires[0]).unwrap();
            assert_eq!(
                payload["input"],
                serde_json::json!([format!("alpha {image}")])
            );
        }
    }
}

#[test]
fn complete_envelopes_share_specs_and_retire_per_turn_body_plan_owners() {
    use crate::dataset::model::{ContentGroup, MediaKind};
    use crate::dataset::request::EndpointRequestMaterializer;

    for dialect in ["completions", "embeddings"] {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new(dialect).unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let text = store
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"same input"),
                u32::try_from(vec![1, 2].len()).unwrap(),
            )
            .unwrap();
        let mut conversation = Conversation::new("envelope-owner");
        for _ in 0..64 {
            conversation.turns.push(Turn {
                content: smallvec::smallvec![ContentGroup {
                    kind: MediaKind::Text,
                    name: "".into(),
                    handles: smallvec::smallvec![text],
                    uuids: smallvec::smallvec![],
                    intentional_empty: false,
                }],
                input_tokens: Some(2),
                max_tokens: Some(7),
                ..Turn::default()
            });
        }
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        let reference = dataset.clone();
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let programs = dataset.request_programs.as_ref().unwrap();
        assert!(
            dataset
                .memory_footprint()
                .components
                .iter()
                .all(|row| !row.name.starts_with("dataset.body_plan")),
            "{dialect}"
        );
        assert_eq!(programs.specs.len(), 1, "{dialect}");
        assert_eq!(Arc::strong_count(&programs.specs[0].envelope), 1);
        for index in 0..64 {
            let entry = programs.profile(0, index).unwrap();
            assert_eq!(
                entry.plan,
                RequestPlan::Envelope {
                    spec: RequestSpecId(0)
                }
            );
            assert!(programs.matches(entry.plan, endpoint.as_ref(), "model"));
            assert!(!programs.matches(entry.plan, endpoint.as_ref(), "other"));
            assert_eq!(
                programs.requests[0][index].as_ref().unwrap().plan,
                entry.plan
            );
        }
        let mut actual =
            ConversationSession::new(Arc::new(dataset), SessionId::from("envelope-owner")).unwrap();
        let mut expected =
            ConversationSession::new(Arc::new(reference), SessionId::from("envelope-owner"))
                .unwrap();
        for index in 0..64 {
            actual.advance_to(index).unwrap();
            expected.advance_to(index).unwrap();
            for overridden in [false, true] {
                let mut overrides = Overrides::new();
                if overridden {
                    overrides.insert("model", serde_json::json!("override-model"));
                }
                let materialize = |session: &ConversationSession| {
                    session
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "model",
                            CreditPhase::Profiling,
                            &overrides,
                            None,
                        )
                        .unwrap()
                };
                let before = materialize(&expected);
                let after = materialize(&actual);
                assert_eq!(
                    before.body.to_wire().unwrap(),
                    after.body.to_wire().unwrap()
                );
                assert_eq!(before.model, after.model);
                assert_eq!(before.max_tokens, after.max_tokens);
                assert_eq!(before.streaming, after.streaming);
                assert_eq!(before.input_tokens, after.input_tokens);
                assert_eq!(
                    effective_images(&before, endpoint.as_ref()),
                    effective_images(&after, endpoint.as_ref())
                );
            }
            assert_eq!(
                expected
                    .materialize_authored_input_prepared(endpoint.as_ref(), "model")
                    .unwrap()
                    .to_wire()
                    .unwrap(),
                actual
                    .materialize_authored_input_prepared(endpoint.as_ref(), "model")
                    .unwrap()
                    .to_wire()
                    .unwrap()
            );
        }
    }
}

#[test]
fn archive_restore_rebuilds_request_programs_with_identical_dispatch_and_exports() {
    use crate::dataset::request::EndpointRequestMaterializer;
    use crate::dataset::snapshot::PreparedDatasetSnapshot;

    for dialect in ["chat", "responses", "messages"] {
        for mode in [
            ConversationContextMode::DeltasWithResponses,
            ConversationContextMode::DeltasWithoutResponses,
            ConversationContextMode::MessageArrayWithResponses,
            ConversationContextMode::MessageArrayWithoutResponses,
        ] {
            let endpoint = EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &RegistryId::new(dialect).unwrap(),
                    RawEndpointConfig::default(),
                )
                .unwrap();
            let mut store = LayeredSegmentBuilder::new();
            let mut conversation = Conversation::new("archive-programs");
            let mut snapshot = Vec::new();
            for index in 0..3 {
                let message = serde_json::json!({
                    "role": "user", "content": format!("turn {index}: λ\\\""),
                });
                snapshot.push(message.clone());
                let messages = match mode {
                    ConversationContextMode::MessageArrayWithResponses
                    | ConversationContextMode::MessageArrayWithoutResponses => snapshot.clone(),
                    _ => vec![message],
                };
                conversation.turns.push(Turn {
                    raw_messages: Some(
                        store
                            .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                            .unwrap(),
                    ),
                    input_tokens: Some(index + 1),
                    max_tokens: Some(index as u32 + 2),
                    ..Turn::default()
                });
            }
            let mut dataset = Dataset::new(
                vec![conversation],
                Arc::new(store.freeze().unwrap()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                mode,
            )
            .unwrap();
            let portable = Arc::clone(dataset.programs());
            let portable_json = serde_json::to_vec(portable.as_ref()).unwrap();
            dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
            assert!(Arc::ptr_eq(dataset.programs(), &portable));
            assert_eq!(
                serde_json::to_vec(dataset.programs().as_ref()).unwrap(),
                portable_json
            );
            let original_arena = Arc::clone(&dataset.request_programs.as_ref().unwrap().arena);
            assert!(!Arc::ptr_eq(&portable, &original_arena));
            let archive = PreparedDatasetSnapshot::from_dataset(&dataset)
                .unwrap()
                .encode()
                .unwrap();
            let mut restored = PreparedDatasetSnapshot::decode(&archive)
                .unwrap()
                .restore()
                .unwrap();
            assert!(restored.request_programs.is_none());
            assert_eq!(
                serde_json::to_vec(restored.programs().as_ref()).unwrap(),
                portable_json
            );
            let restored_portable = Arc::clone(restored.programs());
            restored.lower_programs(endpoint.as_ref(), "model").unwrap();
            assert!(Arc::ptr_eq(restored.programs(), &restored_portable));
            let programs = restored.request_programs.as_ref().unwrap();
            assert!(
                programs
                    .arena
                    .ids()
                    .all(|id| { id.layer() < restored.segments().snapshot_layout().next_layer }),
                "program-only publication must advance the paired content frontier"
            );
            assert!(!Arc::ptr_eq(restored.programs(), &programs.arena));
            assert!(!Arc::ptr_eq(&original_arena, &programs.arena));
            assert_eq!(programs.arena.item_count(), original_arena.item_count());
            assert!(programs.profile[0].iter().all(Option::is_some));
            assert!(programs.warmup(0, 0).is_some());

            let other = EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &RegistryId::new(if dialect == "chat" {
                        "responses"
                    } else {
                        "chat"
                    })
                    .unwrap(),
                    RawEndpointConfig::default(),
                )
                .unwrap();
            let mut rebound = restored.clone();
            rebound.lower_programs(other.as_ref(), "model").unwrap();
            assert!(Arc::ptr_eq(rebound.programs(), &restored_portable));
            assert_eq!(
                serde_json::to_vec(rebound.programs().as_ref()).unwrap(),
                portable_json
            );
            let independent = PreparedDatasetSnapshot::decode(&archive)
                .unwrap()
                .restore()
                .unwrap();
            assert!(independent.request_programs.is_none());
            let mut rebound =
                ConversationSession::new(Arc::new(rebound), SessionId::from("archive-programs"))
                    .unwrap();
            let mut independent = ConversationSession::new(
                Arc::new(independent),
                SessionId::from("archive-programs"),
            )
            .unwrap();
            for index in 0..3 {
                rebound.advance_to(index).unwrap();
                independent.advance_to(index).unwrap();
                let hits = crate::dataset::request::CACHE_HITS.get();
                let actual = rebound
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        other.as_ref(),
                        "model",
                        CreditPhase::Profiling,
                        &Overrides::new(),
                        None,
                    )
                    .unwrap();
                assert_eq!(crate::dataset::request::CACHE_HITS.get(), hits + 1);
                let expected = independent
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        other.as_ref(),
                        "model",
                        CreditPhase::Profiling,
                        &Overrides::new(),
                        None,
                    )
                    .unwrap();
                assert_eq!(
                    actual.body.to_wire().unwrap(),
                    expected.body.to_wire().unwrap()
                );
                assert_eq!(actual.input_tokens, expected.input_tokens);
                assert_eq!(
                    effective_images(&actual, other.as_ref()),
                    effective_images(&expected, other.as_ref())
                );
                if rebound.should_capture_response() {
                    let mut reply = aiperf_core::endpoints::models::Turn {
                        raw_messages: Some(vec![
                            serde_json::json!({"role":"assistant","content":format!("rebound reply {index}")}),
                        ]),
                        ..Default::default()
                    };
                    reply.lowered = Some(
                        aiperf_core::endpoints::TurnMessageLowerer::lower_turn(
                            &aiperf_core::endpoints::ShapeLowerer::for_program_policy(
                                other.message_program_policy().unwrap(),
                            ),
                            &reply,
                        )
                        .unwrap(),
                    );
                    rebound.capture_response(reply.clone(), 1, Some(0)).unwrap();
                    independent.capture_response(reply, 1, Some(0)).unwrap();
                }
            }
            let dataset = Arc::new(dataset);
            let restored = Arc::new(restored);
            for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
                let mut expected = ConversationSession::new(
                    Arc::clone(&dataset),
                    SessionId::from("archive-programs"),
                )
                .unwrap();
                let mut actual = ConversationSession::new(
                    Arc::clone(&restored),
                    SessionId::from("archive-programs"),
                )
                .unwrap();
                let turns = if phase == CreditPhase::Warmup { 1 } else { 3 };
                for index in 0..turns {
                    expected.advance_to(index).unwrap();
                    actual.advance_to(index).unwrap();
                    let materialize = |session: &mut ConversationSession| {
                        session
                            .materialize_prepared(
                                &EndpointRequestMaterializer,
                                endpoint.as_ref(),
                                "model",
                                phase,
                                &Overrides::new(),
                                None,
                            )
                            .unwrap()
                    };
                    let before = materialize(&mut expected);
                    let after = materialize(&mut actual);
                    assert_eq!(
                        before.body.to_wire().unwrap(),
                        after.body.to_wire().unwrap()
                    );
                    assert_eq!(before.input_tokens, after.input_tokens);
                    assert_eq!(
                        effective_images(&before, endpoint.as_ref()),
                        effective_images(&after, endpoint.as_ref())
                    );
                    assert_eq!(
                        expected
                            .materialize_authored_input_prepared(endpoint.as_ref(), "model")
                            .unwrap()
                            .to_wire()
                            .unwrap(),
                        actual
                            .materialize_authored_input_prepared(endpoint.as_ref(), "model")
                            .unwrap()
                            .to_wire()
                            .unwrap(),
                        "{dialect} {mode:?} turn {index}"
                    );
                    let reply = aiperf_core::endpoints::models::Turn {
                        role: Some("assistant".into()),
                        raw_messages: Some(vec![serde_json::json!({
                            "role": "assistant", "content": format!("reply {index}"),
                        })]),
                        ..Default::default()
                    };
                    if expected.should_capture_response() {
                        expected
                            .capture_response(reply.clone(), 1, Some(0))
                            .unwrap();
                        actual.capture_response(reply, 1, Some(0)).unwrap();
                    }
                }
            }
        }
    }
}

#[test]
fn authored_snapshots_share_prefixes_and_specs_without_reading_original_rows() {
    for dialect in ["chat", "responses", "messages"] {
        let registry = EndpointRegistry::builtin().unwrap();
        let endpoint = registry
            .prepare(
                &RegistryId::new(dialect).unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("authored");
        let mut messages = Vec::new();
        for index in 0..64 {
            messages.push(serde_json::json!({"role":"user","content":format!("message {index}")}));
            let raw = store
                .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                .unwrap();
            conversation.turns.push(Turn {
                raw_messages: Some(raw),
                input_tokens: Some(index + 1),
                max_tokens: Some(index as u32 + 1),
                ..Turn::default()
            });
        }
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        let reference = dataset.clone();
        let context = CompileContext::new(&dataset).unwrap();
        dataset
            .compile_request_programs(endpoint.as_ref(), "model", context, None)
            .unwrap();
        let compiled = dataset.request_programs.as_ref().unwrap();
        assert_eq!(compiled.specs.len(), 1, "{dialect}");
        assert_eq!(compiled.arena.item_count(), 64, "{dialect}");
        assert!(compiled.requests[0].iter().all(|entry| matches!(
            entry.as_ref().unwrap().plan,
            RequestPlan::Program {
                spec: RequestSpecId(0),
                ..
            }
        )));
        // Make resolving the authored JSON impossible; only prepared programs
        // can now produce the export. The store still pins compiled wire views.
        for turn in Arc::make_mut(&mut dataset.conversations)
            .iter_mut()
            .flat_map(|conversation| &mut conversation.turns)
        {
            turn.raw_messages = None;
        }
        let mut actual =
            ConversationSession::new(Arc::new(dataset), SessionId::from("authored")).unwrap();
        let mut expected =
            ConversationSession::new(Arc::new(reference), SessionId::from("authored")).unwrap();
        for index in 0..64 {
            actual.advance_to(index).unwrap();
            expected.advance_to(index).unwrap();
            assert_eq!(
                actual
                    .materialize_authored_input_prepared(endpoint.as_ref(), "model")
                    .unwrap()
                    .to_wire()
                    .unwrap(),
                expected
                    .materialize_authored_input_prepared(endpoint.as_ref(), "model")
                    .unwrap()
                    .to_wire()
                    .unwrap(),
                "{dialect} turn {index}"
            );
        }
    }
}

#[test]
fn compiled_dispatch_retains_pinned_body_after_dataset_and_session_retire() {
    use crate::dataset::request::EndpointRequestMaterializer;
    use aiperf_core::segment_store::body_plan::RequestBody;

    for dialect in ["chat", "responses", "messages"] {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new(dialect).unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let wire = Bytes::from(
            serde_json::to_vec(
                &serde_json::json!([{"role":"user", "content":"static".repeat(1024)}]),
            )
            .unwrap(),
        );
        let raw = store.intern_raw(wire).unwrap();
        let mut conversation = Conversation::new("pinned");
        conversation.turns.push(Turn {
            raw_messages: Some(raw),
            input_tokens: Some(17),
            max_tokens: Some(5),
            ..Turn::default()
        });
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        let reference = Arc::new(dataset.clone());
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let dataset = Arc::new(dataset);
        let mut retained = Vec::new();
        for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
            let mut session =
                ConversationSession::new(dataset.clone(), SessionId::from("pinned")).unwrap();
            session.advance_to(0).unwrap();
            let actual = session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "model",
                    phase,
                    &Overrides::new(),
                    None,
                )
                .unwrap();
            let mut expected =
                ConversationSession::new(reference.clone(), SessionId::from("pinned")).unwrap();
            expected.advance_to(0).unwrap();
            let expected = expected
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "model",
                    phase,
                    &Overrides::new(),
                    None,
                )
                .unwrap();
            assert!(
                matches!(actual.body, RequestBody::Views(_)),
                "{dialect} {phase:?} must not flatten the compiled program"
            );
            retained.push((actual.body, expected.body.to_wire().unwrap()));
        }
        drop(dataset);
        drop(reference);
        for (body, expected) in retained {
            assert_eq!(body.to_wire().unwrap(), expected, "{dialect}");
        }
    }
}

#[test]
fn authored_raw_body_uses_its_explicit_plan_arm() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let mut store = LayeredSegmentBuilder::new();
    let bytes = Bytes::from_static(b"{ \"prompt\" : \"raw\\nbody\", \"model\" : \"authored\" }");
    let handle = store.intern_raw(bytes.clone()).unwrap();
    let mut conversation = Conversation::new("raw");
    conversation.turns.push(Turn {
        body: smallvec::smallvec![handle],
        ..Turn::default()
    });
    let mut dataset = Dataset::new(
        vec![conversation],
        Arc::new(store.freeze().unwrap()),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        ConversationContextMode::DeltasWithResponses,
    )
    .unwrap();
    let context = CompileContext::new(&dataset).unwrap();
    dataset
        .compile_request_programs(endpoint.as_ref(), "model", context, None)
        .unwrap();
    assert_eq!(
        dataset.request_programs.as_ref().unwrap().requests[0][0]
            .as_ref()
            .unwrap()
            .plan,
        RequestPlan::RawBody(handle)
    );
    let mut session = ConversationSession::new(Arc::new(dataset), SessionId::from("raw")).unwrap();
    session.advance_to(0).unwrap();
    assert_eq!(
        session
            .materialize_authored_input_prepared(endpoint.as_ref(), "model")
            .unwrap()
            .to_wire()
            .unwrap(),
        bytes
    );
}

#[test]
fn raw_dispatch_tables_preserve_bytes_and_overrides_without_authored_body_handles() {
    use crate::dataset::request::EndpointRequestMaterializer;

    for dialect in ["chat", "vllm_generate"] {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new(dialect).unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("raw-dispatch");
        let wires = [
            Bytes::from_static(b"{ \"prompt\" : \"first\\nbody\", \"model\" : \"authored\" }"),
            Bytes::from_static(b"{\"prompt\":\"second\", \"extra\" : [ 1, 2 ]}\n"),
        ];
        let mut handles = Vec::new();
        for wire in &wires {
            let handle = store.intern_raw(wire.clone()).unwrap();
            handles.push(handle);
            conversation.turns.push(Turn {
                body: smallvec::smallvec![handle],
                input_tokens: Some(3),
                ..Turn::default()
            });
        }
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithResponses,
        )
        .unwrap();
        let reference = Arc::new(dataset.clone());
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let programs = dataset.request_programs.as_ref().unwrap();
        for (index, handle) in handles.into_iter().enumerate() {
            assert_eq!(
                programs.profile(0, index).unwrap().plan,
                RequestPlan::RawBody(handle)
            );
        }
        assert_eq!(
            programs.warmup(0, 0).unwrap().plan,
            programs.profile(0, 0).unwrap().plan
        );
        assert!(programs.specs.is_empty());
        for turn in &mut Arc::make_mut(&mut dataset.conversations)[0].turns {
            turn.body.clear();
        }
        let dataset = Arc::new(dataset);
        for (phase, index, model) in [
            (CreditPhase::Warmup, 0, "model"),
            (CreditPhase::Profiling, 0, "model"),
            (CreditPhase::Profiling, 1, "model"),
            (CreditPhase::Profiling, 1, "another-model"),
        ] {
            for overrides in [Overrides::new(), {
                let mut overrides = Overrides::new();
                overrides.insert("seed", serde_json::json!(42));
                overrides
            }] {
                let mut actual =
                    ConversationSession::new(dataset.clone(), SessionId::from("raw-dispatch"))
                        .unwrap();
                let mut expected =
                    ConversationSession::new(reference.clone(), SessionId::from("raw-dispatch"))
                        .unwrap();
                for turn in 0..=index {
                    actual.advance_to(turn).unwrap();
                    expected.advance_to(turn).unwrap();
                }
                let actual = actual
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        model,
                        phase,
                        &overrides,
                        None,
                    )
                    .unwrap();
                let expected = expected
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        model,
                        phase,
                        &overrides,
                        None,
                    )
                    .unwrap();
                assert_eq!(
                    actual.body.to_wire().unwrap(),
                    expected.body.to_wire().unwrap(),
                    "{dialect} {phase:?} {index}"
                );
                assert_eq!(actual.input_tokens, expected.input_tokens);
                assert_eq!(actual.model, expected.model);
                if overrides.is_empty() {
                    assert_eq!(actual.body.to_wire().unwrap(), wires[index]);
                }
            }
        }
    }
}

#[test]
fn profile_warmup_and_authored_requests_share_one_arena_and_envelope_owner() {
    for dialect in ["chat", "responses", "messages"] {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new(dialect).unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let portable_wire = store
            .intern_raw(Bytes::from_static(
                br#"{"role":"user","content":"portable-prefix"}"#,
            ))
            .unwrap();
        let mut portable_builder = ProgramBuilder::new();
        let portable_root = portable_builder
            .node(
                None,
                &[PromptItem::Seg(
                    ByteView::new(&store, portable_wire).unwrap(),
                )],
                0,
                0,
                &store,
            )
            .unwrap();
        let portable = portable_builder.finish();
        let portable_json = serde_json::to_vec(portable.as_ref()).unwrap();
        let mut conversation = Conversation::new("shared");
        for (content, cap) in [("first", 5), ("second", 50)] {
            let handle = store
                .intern_raw(Bytes::from(
                    serde_json::to_vec(&serde_json::json!([{"role":"user","content":content}]))
                        .unwrap(),
                ))
                .unwrap();
            conversation.turns.push(Turn {
                raw_messages: Some(handle),
                input_tokens: Some(1),
                max_tokens: Some(cap),
                ..Turn::default()
            });
        }
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::clone(&portable),
            "sequential",
            ConversationContextMode::DeltasWithResponses,
        )
        .unwrap();
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        assert!(Arc::ptr_eq(dataset.programs(), &portable));
        assert_eq!(
            serde_json::to_vec(dataset.programs().as_ref()).unwrap(),
            portable_json
        );
        assert!(dataset.programs().node(portable_root).is_ok());
        let authored = dataset.request_programs.as_ref().unwrap();
        assert!(
            aiperf_core::host_probe::memory_footprint::MemoryFootprintSource::memory_footprint(
                &dataset
            )
            .components
            .iter()
            .all(|row| !row.name.starts_with("dataset.body_plan"))
        );
        assert!(
            dataset
                .memory_footprint()
                .components
                .iter()
                .all(|row| !row.name.starts_with("dataset.warmup_plans"))
        );
        assert!(!Arc::ptr_eq(dataset.programs(), &authored.arena));
        assert_eq!(authored.specs.len(), 1);
        assert_eq!(Arc::strong_count(&authored.specs[0].envelope), 1);
        let entries = [
            authored.profile(0, 0).unwrap(),
            authored.profile(0, 1).unwrap(),
            authored.warmup(0, 0).unwrap(),
        ];
        for entry in entries {
            let RequestPlan::Program { program, spec } = entry.plan else {
                panic!("expected program")
            };
            assert_eq!(spec, RequestSpecId(0));
            assert!(authored.arena.node(program).is_ok());
        }
        assert_eq!(authored.arena.item_count(), portable.item_count() + 3);
        let footprint = dataset.memory_footprint();
        assert!(footprint.untracked_owners.is_empty());
        assert!(!footprint.overflowed);
        for name in [
            "dataset.request_spec.owner",
            "dataset.authored_programs.owner",
            "dataset.request_programs.arena_owner",
        ] {
            let rows = footprint
                .components
                .iter()
                .filter(|row| row.name == name)
                .collect::<Vec<_>>();
            assert_eq!(rows.len(), 1, "{dialect} {name}");
            assert_eq!(rows[0].elements, 1, "{dialect} {name}");
        }
        // Portable and endpoint-bound arenas are distinct allocations with a
        // shared immutable prefix. Inventory both owners in one tracker so that
        // the common authored layers are charged exactly once.
        let mut arena_tracker = aiperf_core::host_probe::memory_footprint::MemoryTracker::default();
        for (name, arena) in [
            ("dataset.authored_programs.owner", dataset.programs()),
            ("dataset.request_programs.arena_owner", &authored.arena),
        ] {
            if arena_tracker.enter_shared(arena) {
                arena_tracker.inline_value(name, arena.as_ref());
                arena.record_memory(&mut arena_tracker);
            }
        }
        let arena_footprint = arena_tracker.finish();
        assert!(!arena_footprint.components.is_empty());
        assert!(arena_footprint.untracked_owners.is_empty());
        assert!(!arena_footprint.overflowed);
        let arena_rows = footprint
            .components
            .iter()
            .filter(|row| {
                arena_footprint
                    .components
                    .iter()
                    .any(|expected| expected.name == row.name)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            arena_rows,
            arena_footprint.components.iter().collect::<Vec<_>>(),
            "{dialect} arena components must be inventoried exactly once"
        );
        let turns = footprint
            .components
            .iter()
            .find(|row| row.name == "dataset.request_programs.profile_turns")
            .unwrap();
        assert_eq!(turns.elements, 2);
        assert_eq!(
            turns.element_bytes,
            size_of::<Option<ProgramRequest>>() as u64
        );
        assert!(
            !footprint
                .components
                .iter()
                .any(|row| row.name == "dataset.body_plan.owner")
        );
    }
}

#[test]
fn failed_rebinding_preserves_published_store_and_both_program_owners() {
    use crate::dataset::request::EndpointRequestMaterializer;

    struct MissingEndpoint;
    impl super::super::TurnEndpointLookup for MissingEndpoint {
        fn endpoint_for(&self, _: Option<&str>) -> Option<&dyn PreparedEndpoint> {
            None
        }
    }

    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let mut store = LayeredSegmentBuilder::new();
    let messages = store
        .intern_raw(Bytes::from_static(
            br#"[{"role":"user","content":"unchanged"}]"#,
        ))
        .unwrap();
    let mut conversation = Conversation::new("failed-rebinding");
    conversation.turns.push(Turn {
        raw_messages: Some(messages),
        input_tokens: Some(1),
        ..Turn::default()
    });
    let mut dataset = Dataset::new(
        vec![conversation],
        Arc::new(store.freeze().unwrap()),
        Arc::new(ProgramArena::default()),
        "sequential",
        ConversationContextMode::DeltasWithResponses,
    )
    .unwrap();
    dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
    let portable = Arc::clone(dataset.programs());
    let segments = Arc::clone(dataset.segments());
    let compiled = Arc::clone(dataset.request_programs.as_ref().unwrap());
    let roots = Arc::clone(&dataset.context_roots);
    let error = dataset
        .lower_programs(&MissingEndpoint, "model")
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("default endpoint is unavailable")
    );
    assert!(Arc::ptr_eq(dataset.programs(), &portable));
    assert!(Arc::ptr_eq(dataset.segments(), &segments));
    assert!(Arc::ptr_eq(
        dataset.request_programs.as_ref().unwrap(),
        &compiled
    ));
    assert!(!Arc::ptr_eq(dataset.programs(), &compiled.arena));
    assert!(Arc::ptr_eq(&dataset.context_roots, &roots));
    let mut rebound = dataset.clone();
    rebound.lower_programs(endpoint.as_ref(), "model").unwrap();
    assert!(!Arc::ptr_eq(&rebound.context_roots, &roots));
    assert!(Arc::ptr_eq(&dataset.context_roots, &roots));
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("failed-rebinding")).unwrap();
    session.advance_to(0).unwrap();
    let hits = crate::dataset::request::CACHE_HITS.get();
    let request = session
        .materialize_prepared(
            &EndpointRequestMaterializer,
            endpoint.as_ref(),
            "model",
            CreditPhase::Profiling,
            &Overrides::new(),
            None,
        )
        .unwrap();
    assert_eq!(crate::dataset::request::CACHE_HITS.get(), hits + 1);
    let body: serde_json::Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
    assert_eq!(
        body["messages"],
        serde_json::json!([{"role":"user","content":"unchanged"}])
    );
}

/// Lowering compiles in place, so the rollback contract is carried by the
/// restore in `Dataset::lower_programs` rather than by a discarded clone.
/// This witness forces the failure *after* the earlier preparation passes have
/// already published a replacement segment store, which is the point where a
/// missing restore is observable, and it pins that lowering takes no `Dataset`
/// clone (the clone copies the whole session index, one entry per
/// conversation).
#[test]
fn failed_later_pass_restores_store_programs_and_roots_without_cloning() {
    use std::cell::Cell;

    use crate::dataset::runtime_dataset::{dataset_clone_count, reset_dataset_clone_count};

    /// Resolve the default endpoint for the first preparation probe only, so
    /// lowering walks through the bound, static, and warmup passes and then
    /// fails in the request pass.
    struct FirstProbeOnly<'a> {
        endpoint: &'a dyn PreparedEndpoint,
        default_probes: Cell<usize>,
    }

    impl super::super::TurnEndpointLookup for FirstProbeOnly<'_> {
        fn endpoint_for(&self, name: Option<&str>) -> Option<&dyn PreparedEndpoint> {
            if name.is_some() {
                return None;
            }
            let probe = self.default_probes.get();
            self.default_probes.set(probe + 1);
            (probe == 0).then_some(self.endpoint)
        }
    }

    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let mut store = LayeredSegmentBuilder::new();
    let messages = store
        .intern_raw(Bytes::from_static(
            br#"[{"role":"user","content":"rollback witness"}]"#,
        ))
        .unwrap();
    let mut conversation = Conversation::new("in-place-rollback");
    conversation.turns.push(Turn {
        raw_messages: Some(messages),
        input_tokens: Some(1),
        ..Turn::default()
    });
    let mut dataset = Dataset::new(
        vec![conversation],
        Arc::new(store.freeze().unwrap()),
        Arc::new(ProgramArena::default()),
        "sequential",
        ConversationContextMode::DeltasWithResponses,
    )
    .unwrap();
    dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
    let segments = Arc::clone(dataset.segments());
    let compiled = Arc::clone(dataset.request_programs.as_ref().unwrap());
    let roots = Arc::clone(&dataset.context_roots);

    reset_dataset_clone_count();
    let error = dataset
        .lower_programs(
            &FirstProbeOnly {
                endpoint: endpoint.as_ref(),
                default_probes: Cell::new(0),
            },
            "model",
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("default endpoint is unavailable"),
        "unexpected error: {error}"
    );
    assert_eq!(
        dataset_clone_count(),
        0,
        "lowering must not clone the dataset; the clone copies the session index"
    );
    assert!(
        Arc::ptr_eq(dataset.segments(), &segments),
        "a failed lowering must restore the published segment store"
    );
    assert!(
        Arc::ptr_eq(dataset.request_programs.as_ref().unwrap(), &compiled),
        "a failed lowering must restore the published request-program owner"
    );
    assert!(
        Arc::ptr_eq(&dataset.context_roots, &roots),
        "a failed lowering must restore the published context roots"
    );

    // Control: the same dataset does publish different owners when lowering
    // succeeds, so the equality above is a restore and not a no-op pass.
    let mut rebound = dataset.clone();
    rebound.lower_programs(endpoint.as_ref(), "model").unwrap();
    assert!(!Arc::ptr_eq(rebound.segments(), &segments));
    assert!(!Arc::ptr_eq(&rebound.context_roots, &roots));
}

#[test]
fn authored_binding_rejects_other_models_and_envelope_policies() {
    let registry = EndpointRegistry::builtin().unwrap();
    let id = RegistryId::new("chat").unwrap();
    let endpoint = registry.prepare(&id, RawEndpointConfig::default()).unwrap();
    let mut store = LayeredSegmentBuilder::new();
    let handle = store
        .intern_raw(Bytes::from_static(
            br#"[{"role":"user","content":"hello"}]"#,
        ))
        .unwrap();
    let mut conversation = Conversation::new("binding");
    conversation.turns.push(Turn {
        raw_messages: Some(handle),
        input_tokens: Some(1),
        ..Turn::default()
    });
    let mut dataset = Dataset::new(
        vec![conversation],
        Arc::new(store.freeze().unwrap()),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        ConversationContextMode::DeltasWithResponses,
    )
    .unwrap();
    let context = CompileContext::new(&dataset).unwrap();
    dataset
        .compile_request_programs(endpoint.as_ref(), "model", context, None)
        .unwrap();
    let programs = dataset.request_programs.as_ref().unwrap();
    let plan = programs.requests[0][0].as_ref().unwrap().plan;
    assert!(programs.matches(plan, endpoint.as_ref(), "model"));
    assert!(!programs.matches(plan, endpoint.as_ref(), "other"));
    assert!(!programs.matches(
        RequestPlan::Program {
            program: ProgramId::EMPTY,
            spec: RequestSpecId(u32::MAX)
        },
        endpoint.as_ref(),
        "model",
    ));
    assert!(programs.matches(RequestPlan::RawBody(handle), endpoint.as_ref(), "other"));
    let mut specs = SpecCompiler::default();
    let policy = specs.bind(endpoint.as_ref(), "model");
    assert_eq!(specs.bind(endpoint.as_ref(), "model"), policy);
    let envelope = programs.envelope(RequestSpecId(0)).unwrap();
    let (original, _) = specs
        .intern(
            Arc::clone(envelope),
            "messages",
            OutputLimitBinding::default(),
            dataset.segments.as_ref(),
            policy,
        )
        .unwrap();
    for config in [
        RawEndpointConfig {
            streaming: true,
            ..RawEndpointConfig::default()
        },
        RawEndpointConfig {
            use_legacy_max_tokens: true,
            ..RawEndpointConfig::default()
        },
        RawEndpointConfig {
            use_server_token_count: true,
            ..RawEndpointConfig::default()
        },
        RawEndpointConfig {
            streaming: true,
            use_server_token_count: true,
            per_chunk_usage: true,
            ..RawEndpointConfig::default()
        },
        RawEndpointConfig {
            extra: Some(serde_json::Map::from_iter([(
                "temperature".into(),
                serde_json::json!(0.5),
            )])),
            ..RawEndpointConfig::default()
        },
    ] {
        let changed = registry.prepare(&id, config).unwrap();
        assert!(!programs.matches(plan, changed.as_ref(), "model"));
        let changed_policy = specs.bind(changed.as_ref(), "model");
        assert_ne!(changed_policy, policy);
        // Even byte-identical envelopes must keep the policy that authorized
        // their compilation. Numeric slots remain interned within that policy.
        let (changed_spec, _) = specs
            .intern(
                Arc::clone(envelope),
                "messages",
                OutputLimitBinding::default(),
                dataset.segments.as_ref(),
                changed_policy,
            )
            .unwrap();
        assert_ne!(original, changed_spec);
        let tables = RequestPrograms {
            arena: Arc::clone(&programs.arena),
            profile: Vec::new(),
            warmup: Vec::new(),
            requests: Vec::new(),
            recorded_results: Vec::new(),
            specs: std::mem::take(&mut specs.envelopes),
            policies: std::mem::take(&mut specs.policies),
        };
        let changed_plan = RequestPlan::Program {
            program: ProgramId::EMPTY,
            spec: changed_spec,
        };
        assert!(tables.matches(changed_plan, changed.as_ref(), "model"));
        assert!(!tables.matches(changed_plan, endpoint.as_ref(), "model"));
        assert!(tables.matches(plan, endpoint.as_ref(), "model"));
        assert!(!tables.matches(plan, changed.as_ref(), "model"));
        specs.envelopes = tables.specs;
        specs.policies = tables.policies;
    }
}

#[test]
fn authored_overrides_compile_for_their_own_endpoint_binding() {
    struct Endpoints<'a> {
        default: &'a dyn PreparedEndpoint,
        streaming: &'a dyn PreparedEndpoint,
        responses: &'a dyn PreparedEndpoint,
    }
    impl super::super::TurnEndpointLookup for Endpoints<'_> {
        fn endpoint_for(&self, name: Option<&str>) -> Option<&dyn PreparedEndpoint> {
            match name {
                None => Some(self.default),
                Some("streaming") => Some(self.streaming),
                Some("responses") => Some(self.responses),
                _ => None,
            }
        }
    }
    let registry = EndpointRegistry::builtin().unwrap();
    let chat = registry
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let streaming = registry
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig {
                streaming: true,
                extra: Some(serde_json::Map::from_iter([(
                    "temperature".into(),
                    serde_json::json!(0.5),
                )])),
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let responses = registry
        .prepare(
            &RegistryId::new("responses").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let endpoints = Endpoints {
        default: chat.as_ref(),
        streaming: streaming.as_ref(),
        responses: responses.as_ref(),
    };
    let mut store = LayeredSegmentBuilder::new();
    let handle = store
        .intern_raw(Bytes::from_static(
            br#"[{"role":"user","content":"bound"}]"#,
        ))
        .unwrap();
    let mut conversation = Conversation::new("bound");
    for name in [
        None,
        Some("streaming"),
        Some("responses"),
        Some("unresolved"),
    ] {
        conversation.turns.push(Turn {
            raw_messages: Some(handle),
            endpoint: name.map(str::to_owned),
            input_tokens: Some(1),
            ..Turn::default()
        });
    }
    let mut dataset = Dataset::new(
        vec![conversation],
        Arc::new(store.freeze().unwrap()),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        ConversationContextMode::MessageArrayWithResponses,
    )
    .unwrap();
    let reference = Arc::new(dataset.clone());
    let portable = Arc::clone(dataset.programs());
    dataset.lower_programs(&endpoints, "model").unwrap();
    let programs = dataset.request_programs.as_ref().unwrap();
    assert!(Arc::ptr_eq(dataset.programs(), &portable));
    assert_eq!(programs.policies.len(), 3);
    assert!(!Arc::ptr_eq(dataset.programs(), &programs.arena));
    for (index, endpoint) in [chat.as_ref(), streaming.as_ref(), responses.as_ref()]
        .into_iter()
        .enumerate()
    {
        assert!(programs.matches_authored(0, index, endpoint, "model"));
        assert!(!programs.matches_authored(0, index, endpoint, "other"));
        if index != 0 {
            assert!(!programs.matches_authored(0, index, chat.as_ref(), "model"));
        }
    }
    assert!(programs.requests[0][3].is_none());
    for turn in &mut Arc::make_mut(&mut dataset.conversations)[0].turns[..3] {
        turn.raw_messages = None;
    }
    let mut actual = ConversationSession::new(Arc::new(dataset), SessionId::from("bound")).unwrap();
    let mut expected = ConversationSession::new(reference, SessionId::from("bound")).unwrap();
    for (index, endpoint) in [chat.as_ref(), streaming.as_ref(), responses.as_ref()]
        .into_iter()
        .enumerate()
    {
        actual.advance_to(index).unwrap();
        expected.advance_to(index).unwrap();
        assert_eq!(
            actual
                .materialize_authored_input_prepared(endpoint, "model")
                .unwrap()
                .to_wire()
                .unwrap(),
            expected
                .materialize_authored_input_prepared(endpoint, "model")
                .unwrap()
                .to_wire()
                .unwrap(),
        );
    }
}

#[test]
fn independent_token_requests_use_programs_without_hiding_delta_errors() {
    use crate::dataset::request::EndpointRequestMaterializer;

    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("vllm_generate").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    for mode in [
        ConversationContextMode::MessageArrayWithResponses,
        ConversationContextMode::DeltasWithResponses,
    ] {
        let mut store = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("tokens");
        for index in 0..2 {
            let handle = store.intern_token_ids([index, 7, u32::MAX]).unwrap();
            conversation.turns.push(Turn {
                body: Turn::dispatch_body(None, Some(handle), &[]),
                input_tokens: Some(3),
                max_tokens: Some(index + 2),
                ..Turn::default()
            });
        }
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            mode,
        )
        .unwrap()
        .with_token_context_policy(aiperf_core::endpoints::TokenContextPolicy::Independent);
        let reference = dataset.clone();
        let portable = Arc::clone(dataset.programs());
        dataset = dataset.without_authored_input_programs();
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        assert!(Arc::ptr_eq(dataset.programs(), &portable));
        assert!(
            aiperf_core::host_probe::memory_footprint::MemoryFootprintSource::memory_footprint(
                &dataset
            )
            .components
            .iter()
            .all(|row| !row.name.starts_with("dataset.body_plan"))
        );
        let programs = dataset.request_programs.as_ref().unwrap();
        assert!(programs.requests.iter().flatten().all(Option::is_none));
        assert!(programs.warmup(0, 0).is_some());
        assert!(programs.profile(0, 0).is_some());
        assert_eq!(
            programs.profile(0, 1).is_some(),
            mode == ConversationContextMode::MessageArrayWithResponses
        );
        assert!(programs.arena.ids().any(|id| {
            programs
                .arena
                .own_items(id)
                .unwrap()
                .iter()
                .any(|item| matches!(item, PromptItem::TokenIds(_)))
        }));
        assert!(!Arc::ptr_eq(dataset.programs(), &programs.arena));
        let mut actual =
            ConversationSession::new(Arc::new(dataset), SessionId::from("tokens")).unwrap();
        let mut expected =
            ConversationSession::new(Arc::new(reference), SessionId::from("tokens")).unwrap();
        for index in 0..2 {
            actual.advance_to(index).unwrap();
            expected.advance_to(index).unwrap();
            assert_eq!(
                actual
                    .materialize_authored_input_prepared(endpoint.as_ref(), "model")
                    .unwrap()
                    .to_wire()
                    .unwrap(),
                expected
                    .materialize_authored_input_prepared(endpoint.as_ref(), "model")
                    .unwrap()
                    .to_wire()
                    .unwrap(),
            );
            for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
                if phase == CreditPhase::Warmup && index != 0 {
                    continue;
                }
                let left = actual.materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "model",
                    phase,
                    &Overrides::new(),
                    None,
                );
                let right = expected.materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "model",
                    phase,
                    &Overrides::new(),
                    None,
                );
                match (left, right) {
                    (Ok(left), Ok(right)) => {
                        assert_eq!(
                            left.body.to_wire().unwrap(),
                            right.body.to_wire().unwrap(),
                            "{mode:?} {index} {phase:?}"
                        );
                        assert_eq!(left.input_tokens, right.input_tokens);
                        assert_eq!(
                            effective_images(&left, endpoint.as_ref()),
                            effective_images(&right, endpoint.as_ref()),
                            "{mode:?} {index} {phase:?}"
                        );
                        assert_eq!(left.raw_token_ids, right.raw_token_ids);
                        assert_eq!(left.model, right.model);
                        assert_eq!(left.max_tokens, right.max_tokens);
                        assert_eq!(left.streaming, right.streaming);
                    }
                    (Err(left), Err(right)) => assert_eq!(left.to_string(), right.to_string()),
                    (left, right) => {
                        panic!("{mode:?} {index} {phase:?}: prepared={left:?} reference={right:?}")
                    }
                }
            }
        }
    }
}

#[test]
fn sglang_authored_tokens_keep_backend_validation_and_ignore_history() {
    for dialect in ["sglang_generate", "sglang_runtime_v1_generate"] {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new(dialect).unwrap(),
                RawEndpointConfig {
                    streaming: true,
                    extra: Some(serde_json::Map::from_iter([(
                        "stream_output_mode".into(),
                        serde_json::json!("incremental"),
                    )])),
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("authored-tokens");
        for ids in [vec![1, 7], vec![2, 8], vec![u32::MAX]] {
            let tokens = ids.len() as u64;
            let handle = store.intern_token_ids(ids).unwrap();
            conversation.turns.push(Turn {
                body: Turn::dispatch_body(None, Some(handle), &[]),
                input_tokens: Some(tokens),
                max_tokens: Some(4),
                ..Turn::default()
            });
        }
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap()
        .with_token_context_policy(aiperf_core::endpoints::TokenContextPolicy::CumulativeCaptured);
        let reference = Arc::new(dataset.clone());
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let programs = dataset.request_programs.as_ref().unwrap();
        assert!(programs.requests[0][0].is_some());
        assert!(programs.requests[0][1].is_some());
        assert_eq!(
            programs.requests[0][2].is_some(),
            dialect == "sglang_generate"
        );
        // Retain only the int32-invalid row so its original backend error is
        // still exercised. Valid exports must read their compiled programs.
        for turn in &mut Arc::make_mut(&mut dataset.conversations)[0].turns[..2] {
            turn.body.clear();
        }
        let mut actual =
            ConversationSession::new(Arc::new(dataset), SessionId::from("authored-tokens"))
                .unwrap();
        let mut expected =
            ConversationSession::new(reference, SessionId::from("authored-tokens")).unwrap();
        for index in 0..3 {
            actual.advance_to(index).unwrap();
            expected.advance_to(index).unwrap();
            match (
                actual.materialize_authored_input_prepared(endpoint.as_ref(), "model"),
                expected.materialize_authored_input_prepared(endpoint.as_ref(), "model"),
            ) {
                (Ok(left), Ok(right)) => {
                    assert_eq!(left.to_wire().unwrap(), right.to_wire().unwrap())
                }
                (Err(left), Err(right)) => assert_eq!(left.to_string(), right.to_string()),
                (left, right) => panic!("{dialect} {index}: prepared={left:?} reference={right:?}"),
            }
            if index < 2 {
                let reply = aiperf_core::endpoints::models::Turn {
                    raw_token_ids: Some(vec![9]),
                    ..Default::default()
                };
                actual.capture_response(reply.clone(), 1, Some(0)).unwrap();
                expected.capture_response(reply, 1, Some(0)).unwrap();
            }
        }
    }
}

#[test]
fn cumulative_token_programs_preserve_inherited_cap_provenance() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("sglang_generate").unwrap(),
            RawEndpointConfig {
                streaming: true,
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let mut store = LayeredSegmentBuilder::new();
    let extra = store
        .intern_raw(serde_json::to_vec(&serde_json::json!({"max_completion_tokens":3})).unwrap())
        .unwrap();
    let mut conversation = Conversation::new("cumulative-extra");
    for index in 0..4_u32 {
        let tokens = store.intern_token_ids([index + 1, 8]).unwrap();
        conversation.turns.push(Turn {
            body: Turn::dispatch_body(None, Some(tokens), &[]),
            input_tokens: Some(2),
            max_tokens: match index {
                0 => Some(19),
                2 => Some(7),
                _ => None,
            },
            extra_body: (index == 0).then_some(extra),
            ..Turn::default()
        });
    }
    let mut dataset = Dataset::new(
        vec![conversation],
        Arc::new(store.freeze().unwrap()),
        Arc::new(ProgramArena::default()),
        "sequential",
        ConversationContextMode::DeltasWithoutResponses,
    )
    .unwrap()
    .with_token_context_policy(aiperf_core::endpoints::TokenContextPolicy::CumulativeCaptured);
    let mut invalid = dataset.conversations().to_vec();
    invalid[0].turns[2].reset_context = true;
    assert!(
        Dataset::new(
            invalid,
            dataset.segments().clone(),
            dataset.programs().clone(),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .is_err(),
        "token-only reset must retain its raw_messages validation"
    );
    dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
    let programs = dataset.request_programs.as_ref().unwrap();
    for (index, limit) in [19, 19, 7, 7].into_iter().enumerate() {
        let request = programs.profile(0, index).unwrap();
        assert_eq!(request.bindings.output_token_limit, Some(limit));
        let RequestPlan::Program { spec, .. } = request.plan else {
            panic!("expected program");
        };
        let envelope = programs.envelope(spec).unwrap();
        assert_eq!(
            envelope
                .literal_field("max_completion_tokens")
                .and_then(serde_json::Value::as_u64),
            Some(3)
        );
        assert!(!programs.has_fixed_extra_output_limit(request.plan, envelope));
    }
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("cumulative-extra")).unwrap();
    session.seek_to(0).unwrap();
    let request = session.materialize_prepared(
        &crate::dataset::request::EndpointRequestMaterializer,
        endpoint.as_ref(),
        "model",
        CreditPhase::Profiling,
        &Overrides::new(),
        std::num::NonZeroU32::new(1),
    );
    assert!(
        matches!(&request, Err(DatasetError::Validation(message)) if message == "request has no surviving prepared numeric output slot"),
        "an unrelated extra field must not authorize a missing generation slot: {:?}",
        request.map(|request| serde_json::from_slice::<serde_json::Value>(
            &request.body.to_wire().unwrap()
        )
        .unwrap())
    );
}

#[test]
fn cumulative_token_programs_preserve_captured_ids_and_envelope_inheritance() {
    use crate::dataset::request::EndpointRequestMaterializer;
    for dialect in ["sglang_generate", "sglang_runtime_v1_generate"] {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new(dialect).unwrap(),
                RawEndpointConfig {
                    streaming: true,
                    extra: Some(serde_json::Map::from_iter([(
                        "stream_output_mode".into(),
                        serde_json::json!("incremental"),
                    )])),
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("cumulative");
        for index in 0..4_u32 {
            let handle = store.intern_token_ids([index + 1, 8]).unwrap();
            let extra = store
                .intern_raw(Bytes::from(
                    serde_json::to_vec(&serde_json::json!({
                        "sampling_params": {"temperature": f64::from(index) / 10.0}
                    }))
                    .unwrap(),
                ))
                .unwrap();
            conversation.turns.push(Turn {
                body: Turn::dispatch_body(None, Some(handle), &[]),
                input_tokens: Some(2),
                max_tokens: (index % 2 == 0).then_some(index + 5),
                extra_body: Some(extra),
                ..Turn::default()
            });
        }
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap()
        .with_token_context_policy(aiperf_core::endpoints::TokenContextPolicy::CumulativeCaptured);
        let reference = dataset.clone();
        dataset = dataset.without_authored_input_programs();
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let programs = dataset.request_programs.as_ref().unwrap();
        assert!(programs.requests.iter().flatten().all(Option::is_none));
        assert!(programs.warmup(0, 0).is_some());
        for index in 0..4 {
            let request = programs.profile(0, index).unwrap();
            assert_eq!(request.reply_first, 0);
            assert_eq!(request.reply_count, index);
        }
        assert!(
            aiperf_core::host_probe::memory_footprint::MemoryFootprintSource::memory_footprint(
                &dataset
            )
            .components
            .iter()
            .all(|row| !row.name.starts_with("dataset.body_plan"))
        );
        // Each dispatch must hit its compiled program, independently of the
        // response-independent accounting already lowered into the dataset.
        let mut actual =
            ConversationSession::new(Arc::new(dataset), SessionId::from("cumulative")).unwrap();
        let mut expected =
            ConversationSession::new(Arc::new(reference), SessionId::from("cumulative")).unwrap();
        for index in 0..4 {
            actual.advance_to(index).unwrap();
            expected.advance_to(index).unwrap();
            for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
                if phase == CreditPhase::Warmup && index != 0 {
                    continue;
                }
                for overrides in [Overrides::new(), {
                    let mut overrides = Overrides::new();
                    overrides.insert("sampling_params", serde_json::json!({"temperature":0.9}));
                    overrides
                }] {
                    let hits = crate::dataset::request::CACHE_HITS.get();
                    let left = actual
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "model",
                            phase,
                            &overrides,
                            None,
                        )
                        .unwrap();
                    assert_eq!(crate::dataset::request::CACHE_HITS.get(), hits + 1);
                    let right = expected
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "model",
                            phase,
                            &overrides,
                            None,
                        )
                        .unwrap();
                    assert_eq!(
                        left.body.to_wire().unwrap(),
                        right.body.to_wire().unwrap(),
                        "{dialect} {index} {phase:?}"
                    );
                    assert_eq!(left.input_tokens, right.input_tokens);
                    assert_eq!(
                        effective_images(&left, endpoint.as_ref()),
                        effective_images(&right, endpoint.as_ref())
                    );
                    assert_eq!(left.raw_token_ids, right.raw_token_ids);
                    assert_eq!(left.max_tokens, right.max_tokens);
                }
            }
            let reply = aiperf_core::endpoints::models::Turn {
                raw_token_ids: Some(vec![90 + index as u32]),
                // SGLang's formatter uses validated IDs, not this optional wire.
                raw_token_ids_wire: Some(Bytes::from_static(b"[999]")),
                ..Default::default()
            };
            actual.capture_response(reply.clone(), 1, Some(0)).unwrap();
            expected.capture_response(reply, 1, Some(0)).unwrap();
        }
    }
}

#[test]
fn cumulative_token_reply_admission_preserves_metadata_and_range_errors() {
    use crate::dataset::request::EndpointRequestMaterializer;
    use aiperf_core::endpoints::models::Turn as EndpointTurn;
    for dialect in ["sglang_generate", "sglang_runtime_v1_generate"] {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new(dialect).unwrap(),
                RawEndpointConfig {
                    streaming: true,
                    extra: Some(serde_json::Map::from_iter([(
                        "stream_output_mode".into(),
                        serde_json::json!("incremental"),
                    )])),
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        for reply in [
            EndpointTurn {
                raw_token_ids: Some(vec![9]),
                max_tokens: Some(17),
                ..Default::default()
            },
            EndpointTurn {
                raw_token_ids: Some(vec![9]),
                extra_body: Some(serde_json::Map::from_iter([(
                    "sampling_params".into(),
                    serde_json::json!({"temperature":0.7}),
                )])),
                ..Default::default()
            },
            EndpointTurn {
                raw_token_ids: Some(vec![u32::MAX]),
                ..Default::default()
            },
            EndpointTurn {
                raw_token_ids: Some(Vec::new()),
                ..Default::default()
            },
        ] {
            let mut store = LayeredSegmentBuilder::new();
            let mut conversation = Conversation::new("reply-admission");
            for id in [1, 2] {
                let handle = store.intern_token_ids([id]).unwrap();
                conversation.turns.push(Turn {
                    body: Turn::dispatch_body(None, Some(handle), &[]),
                    input_tokens: Some(1),
                    ..Turn::default()
                });
            }
            let mut dataset = Dataset::new(
                vec![conversation],
                Arc::new(store.freeze().unwrap()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .unwrap()
            .with_token_context_policy(
                aiperf_core::endpoints::TokenContextPolicy::CumulativeCaptured,
            );
            let reference = dataset.clone();
            dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
            assert!(
                dataset
                    .request_programs
                    .as_ref()
                    .unwrap()
                    .profile(0, 1)
                    .is_some()
            );
            let mut actual =
                ConversationSession::new(Arc::new(dataset), SessionId::from("reply-admission"))
                    .unwrap();
            let mut expected =
                ConversationSession::new(Arc::new(reference), SessionId::from("reply-admission"))
                    .unwrap();
            for session in [&mut actual, &mut expected] {
                session.advance_to(0).unwrap();
                session.capture_response(reply.clone(), 1, Some(0)).unwrap();
                session.advance_to(1).unwrap();
            }
            let left = actual.materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            );
            let right = expected.materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            );
            match (left, right) {
                (Ok(left), Ok(right)) => {
                    assert_eq!(
                        left.body.to_wire().unwrap(),
                        right.body.to_wire().unwrap(),
                        "{dialect} {reply:?}"
                    );
                    assert_eq!(left.input_tokens, right.input_tokens);
                }
                (Err(left), Err(right)) => assert_eq!(left.to_string(), right.to_string()),
                (left, right) => {
                    panic!("{dialect} {reply:?}: prepared={left:?} reference={right:?}")
                }
            }
        }
    }
}

/// One text-composed turn, matching the composed corpora that dominate resident
/// lowering: text media with no raw message wire or lowered body handles.
fn text_turn(store: &mut LayeredSegmentBuilder, text: &str) -> Turn {
    use crate::dataset::model::{ContentGroup, MediaKind};
    let handle = store.intern_text("user", text.as_bytes(), 3).unwrap();
    Turn {
        content: smallvec::smallvec![ContentGroup {
            kind: MediaKind::Text,
            name: "".into(),
            handles: smallvec::smallvec![handle],
            uuids: smallvec::smallvec![],
            intentional_empty: false,
        }],
        input_tokens: Some(3),
        max_tokens: Some(8),
        ..Turn::default()
    }
}

/// Four single-turn conversations and one three-turn conversation, all delta
/// mode with no system or user-context prompt.
fn shared_body_fixture() -> Dataset {
    let mut store = LayeredSegmentBuilder::new();
    let mut conversations = Vec::new();
    for index in 0..4 {
        let mut conversation = Conversation::new(format!("single-{index}"));
        conversation
            .turns
            .push(text_turn(&mut store, &format!("single prompt {index}")));
        conversations.push(conversation);
    }
    let mut multi = Conversation::new("multi");
    for turn in 0..3 {
        multi
            .turns
            .push(text_turn(&mut store, &format!("multi prompt {turn}")));
    }
    conversations.push(multi);
    Dataset::new(
        conversations,
        Arc::new(store.freeze().unwrap()),
        Arc::new(ProgramArena::default()),
        "sequential",
        ConversationContextMode::DeltasWithoutResponses,
    )
    .unwrap()
}

fn fold_fnv(digest: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        *digest ^= u64::from(*byte);
        *digest = (*digest).wrapping_mul(0x0000_0100_0000_01b3);
    }
}

/// Fold every authored projection body into one order-preserving digest.
fn authored_projection_digest(dataset: &Dataset) -> u64 {
    let programs = dataset
        .request_programs
        .as_deref()
        .expect("lowered dataset");
    let store = dataset.segments().as_ref();
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
    for (position, conversation) in dataset.conversations().iter().enumerate() {
        for turn in 0..conversation.turns.len() {
            let body = programs
                .materialize(position, turn, store, &mut ProgramCursor::default())
                .unwrap()
                .unwrap_or_default();
            fold_fnv(&mut digest, &(position as u64).to_le_bytes());
            fold_fnv(&mut digest, &(turn as u64).to_le_bytes());
            fold_fnv(&mut digest, &(body.len() as u64).to_le_bytes());
            fold_fnv(&mut digest, &body);
        }
    }
    digest
}

/// Pinned FNV-1a digest of the authored projection for
/// [`shared_body_fixture`], independently checked against forced rebuilds.
const PINNED_AUTHORED_PROJECTION_DIGEST: u64 = 5_185_641_808_437_304_011;

/// Static snapshots publish the authored projection without another body
/// compilation, preserving the exact bytes produced by a forced request rebuild.
#[test]
fn a_static_snapshot_handoff_matches_the_rebuilt_authored_projection() {
    for dialect in ["chat", "responses", "messages"] {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new(dialect).unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("static-snapshot-handoff");
        let mut messages = Vec::new();
        for index in 0..3 {
            messages.push(serde_json::json!({
                "role": "user", "content": format!("snapshot message {index}"),
            }));
            conversation.turns.push(Turn {
                raw_messages: Some(
                    store
                        .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                        .unwrap(),
                ),
                input_tokens: Some(index + 1),
                max_tokens: Some(index as u32 + 1),
                ..Turn::default()
            });
        }
        // Static mode, authored export enabled by Dataset::new, and raw message
        // rows without lowered content make every turn eligible for the handoff.
        let fixture = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::new(ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        assert!(fixture.metadata.needs_authored_input_programs);

        let mut projections = Vec::new();
        for force_rebuild in [false, true] {
            let mut dataset = fixture.clone();
            let mut context = CompileContext::new(&dataset).unwrap();
            dataset
                .compile_snapshot_programs(endpoint.as_ref(), "model", &mut context, None, None)
                .unwrap();
            assert!(context.profile[0].iter().all(Option::is_some), "{dialect}");
            if force_rebuild {
                // Keep the same snapshot lowering but discard its authored
                // publication, forcing the request pass to compile every turn.
                context.requests[0].fill(None);
            }
            super::super::BODY_COMPILATIONS.with(|count| count.set(0));
            dataset
                .compile_request_programs(endpoint.as_ref(), "model", context, None)
                .unwrap();
            assert_eq!(
                super::super::BODY_COMPILATIONS.with(std::cell::Cell::get),
                if force_rebuild { 3 } else { 0 },
                "{dialect}: request-pass body compilations, force_rebuild={force_rebuild}"
            );
            let programs = dataset.request_programs.as_ref().unwrap();
            let bodies: Vec<Bytes> = (0..3)
                .map(|turn| {
                    programs
                        .materialize(
                            0,
                            turn,
                            dataset.segments().as_ref(),
                            &mut ProgramCursor::default(),
                        )
                        .unwrap()
                        .expect("authored snapshot projection")
                })
                .collect();
            projections.push(bodies);
        }
        // Compare the emitted bodies themselves, not arena IDs or a digest:
        // envelopes, output-limit bindings, and every message byte must agree.
        assert_eq!(projections[0], projections[1], "{dialect}");
    }
}

/// The delta pass compiles each authored turn once; the request pass
/// reuses that body without calling `compile_body_program` again.
/// The seven-turn fixture plus five warmup bodies totals 12 compilations.
#[test]
fn delta_pass_shares_its_compiled_body_with_the_authored_projection() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let mut dataset = shared_body_fixture();
    super::super::BODY_COMPILATIONS.with(|count| count.set(0));
    dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
    let compilations = super::super::BODY_COMPILATIONS.with(std::cell::Cell::get);
    // Seven authored turns compile once in the delta pass; each of the five
    // conversations compiles its first turn once for warmup.
    assert_eq!(compilations, 7 + 5, "delta + warmup body compilations");
}

/// The shared authored projection is byte-identical to a projection
/// independently rebuilt by the request pass.
#[test]
fn shared_authored_projection_is_byte_identical_to_a_rebuilt_projection() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let fixture = shared_body_fixture();

    let mut shared = fixture.clone();
    shared.lower_programs(endpoint.as_ref(), "model").unwrap();

    // Run both passes, discarding the delta pass's authored pre-fill so
    // the request pass independently recompiles every authored projection.
    let mut rebuilt = fixture;
    let mut context = CompileContext::new(&rebuilt).unwrap();
    rebuilt
        .compile_bound_programs(endpoint.as_ref(), "model", &mut context, None)
        .unwrap();
    rebuilt
        .compile_static_envelopes(endpoint.as_ref(), "model", &mut context)
        .unwrap();
    rebuilt
        .compile_warmup_programs(endpoint.as_ref(), "model", &mut context, None)
        .unwrap();
    for turns in &mut context.requests {
        turns.fill(None);
    }
    rebuilt
        .compile_request_programs(endpoint.as_ref(), "model", context, None)
        .unwrap();

    let shared_digest = authored_projection_digest(&shared);
    let rebuilt_digest = authored_projection_digest(&rebuilt);
    assert_eq!(
        shared_digest, rebuilt_digest,
        "shared authored projection must match the rebuilt projection byte for byte"
    );
    assert_eq!(
        shared_digest, PINNED_AUTHORED_PROJECTION_DIGEST,
        "pinned authored projection digest"
    );

    // Sharing relocates one compilation; it must not remove any structure the
    // per-request dispatch path reads. `profile` is the dispatch program,
    // `warmup` is consulted by `program_replies_match` on the profiling path,
    // and the authored projection is read through `matches_authored`. Every
    // one stays populated and readable for every turn.
    let shared_programs = shared.request_programs.as_deref().expect("lowered");
    for (position, conversation) in shared.conversations().iter().enumerate() {
        for turn in 0..conversation.turns.len() {
            assert!(
                shared_programs.profile(position, turn).is_some(),
                "dispatch profile for conversation {position} turn {turn}"
            );
            assert!(
                shared_programs.matches_authored(position, turn, endpoint.as_ref(), "model"),
                "authored projection for conversation {position} turn {turn}"
            );
        }
        assert!(
            shared_programs.warmup(position, 0).is_some(),
            "warmup program for conversation {position}"
        );
    }
}

/// Structural digest of the published program arena and content store.
///
/// Covers every node's identity, prefix, totals, own accounting and own items,
/// plus the content-store length, so two lowerings that publish the same
/// programs and the same interned content cannot collide by accident.
fn published_program_digest(dataset: &Dataset) -> u64 {
    use std::hash::{Hash, Hasher};
    let store = dataset.segments.as_ref();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    dataset.programs.ids().count().hash(&mut hasher);
    for id in dataset.programs.ids() {
        id.hash(&mut hasher);
        let node = dataset.programs.node(id).expect("published node");
        node.prefix.hash(&mut hasher);
        node.counts.hash(&mut hasher);
        dataset
            .programs
            .own_counts(id, store)
            .expect("own counts")
            .hash(&mut hasher);
        dataset
            .programs
            .own_items(id)
            .expect("own items")
            .hash(&mut hasher);
    }
    store.len().hash(&mut hasher);
    hasher.finish()
}

/// The warmup fan-out publishes exactly what the serial loop published.
///
/// Forces both paths over the same fixture through the test-only gate override
/// and compares the whole program arena and content store, so a fan-out that
/// reordered interning, changed node identity, or lost cross-conversation
/// dedup fails here rather than only in a whole-load measurement.
#[test]
fn warmup_fan_out_publishes_the_serial_programs() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let fixture = shared_body_fixture();

    let mut serial = fixture.clone();
    super::super::WARMUP_PARALLEL_OVERRIDE.with(|forced| forced.set(Some(false)));
    serial.lower_programs(endpoint.as_ref(), "model").unwrap();
    let serial_digest = published_program_digest(&serial);

    let mut parallel = fixture;
    super::super::WARMUP_PARALLEL_OVERRIDE.with(|forced| forced.set(Some(true)));
    parallel.lower_programs(endpoint.as_ref(), "model").unwrap();
    super::super::WARMUP_PARALLEL_OVERRIDE.with(|forced| forced.set(None));
    let parallel_digest = published_program_digest(&parallel);

    assert_eq!(
        serial_digest, parallel_digest,
        "the warmup fan-out must publish the serial pass's programs byte for byte"
    );
}

/// Request compilation reuses the extra-body object decoded by
/// `resolve_turn_for_preparation`, including its output-limit override.
/// The decode counter requires exactly one decode per compiled turn.
#[test]
fn request_compilation_decodes_each_turn_extra_body_once() {
    use crate::dataset::model::{ContentGroup, MediaKind};

    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let mut store = LayeredSegmentBuilder::new();
    let text = store
        .intern_text(String::from("user"), Bytes::from_static(b"hello"), 1)
        .unwrap();
    let extra = store
        .intern_raw(Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "hash_ids": [1, 2, 3],
                "block_size": 16,
                "max_completion_tokens": 13,
            }))
            .unwrap(),
        ))
        .unwrap();
    // Adjacent raw-object decodes must not be charged to extra_body.
    let headers = store
        .intern_raw(Bytes::from_static(br#"{"X-Test":"header"}"#))
        .unwrap();
    let parameters = store
        .intern_raw(Bytes::from_static(br#"{"route":"fixture"}"#))
        .unwrap();
    let mut conversation = Conversation::new("extra-body");
    conversation.turns.push(Turn {
        content: smallvec::smallvec![ContentGroup {
            kind: MediaKind::Text,
            name: "".into(),
            handles: smallvec::smallvec![text],
            uuids: smallvec::smallvec![],
            intentional_empty: false,
        }],
        extra_body: Some(extra),
        extra_headers: Some(headers),
        request_parameters: Some(parameters),
        input_tokens: Some(1),
        max_tokens: Some(7),
        ..Turn::default()
    });
    let mut dataset = Dataset::new(
        vec![conversation],
        Arc::new(store.freeze().unwrap()),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        ConversationContextMode::MessageArrayWithResponses,
    )
    .unwrap();
    let context = CompileContext::new(&dataset).unwrap();
    crate::dataset::request::RAW_EXTRA_BODY_DECODES.with(|count| count.set(0));
    dataset
        .compile_request_programs(endpoint.as_ref(), "model", context, None)
        .unwrap();
    let decodes = crate::dataset::request::RAW_EXTRA_BODY_DECODES.with(std::cell::Cell::get);
    assert_eq!(
        decodes, 1,
        "a turn's extra_body must be decoded once per compiled turn"
    );
    // This pass must preserve the authored override as a literal, distinct
    // from the turn's dynamic limit. Passing None to OutputLimitBinding loses
    // the extra_output_fields bit even though hash_ids still survives.
    let compiled = dataset.request_programs.as_ref().unwrap();
    assert_eq!(compiled.specs.len(), 1);
    let spec = &compiled.specs[0];
    assert_eq!(spec.extra_output_fields, [false, true, false]);
    assert_eq!(
        spec.envelope.literal_field("max_completion_tokens"),
        Some(&serde_json::json!(13))
    );
    assert_eq!(
        compiled.requests[0][0]
            .as_ref()
            .unwrap()
            .bindings
            .output_token_limit,
        Some(7)
    );
    assert_eq!(
        spec.envelope.literal_field("hash_ids"),
        Some(&serde_json::json!([1, 2, 3]))
    );
}

/// `SpecCompiler::bind` dedupes on the same identity `BindingPolicy::matches`
/// revalidates at dispatch: dialect, model, the four config flags, and `extra`.
#[test]
fn binding_policy_dedupes_on_endpoint_identity_and_model() {
    let registry = EndpointRegistry::builtin().unwrap();
    let plain = registry
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let streaming = registry
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig {
                streaming: true,
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let completions = registry
        .prepare(
            &RegistryId::new("completions").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let chat_policy = BindingPolicy::new(plain.as_ref(), "model");
    let completion_policy = BindingPolicy::new(completions.as_ref(), "model");
    assert_eq!(chat_policy.flags, completion_policy.flags);
    assert_eq!(chat_policy.extra, completion_policy.extra);
    assert_ne!(chat_policy.dialect, completion_policy.dialect);
    let mut specs = SpecCompiler::default();
    let plain_index = specs.bind(plain.as_ref(), "model");
    assert_eq!(specs.bind(plain.as_ref(), "model"), plain_index);
    assert_ne!(specs.bind(plain.as_ref(), "other-model"), plain_index);
    assert_ne!(specs.bind(streaming.as_ref(), "model"), plain_index);
    let completions_index = specs.bind(completions.as_ref(), "model");
    assert_ne!(
        completions_index, plain_index,
        "dialect alone changes identity"
    );
    assert_eq!(specs.bind(completions.as_ref(), "model"), completions_index);
    assert_eq!(specs.policies.len(), 4);
}
