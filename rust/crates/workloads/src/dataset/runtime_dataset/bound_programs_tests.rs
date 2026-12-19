// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bound profiling and warmup parity after authored message retirement.

use std::sync::Arc;

use aiperf_core::endpoints::models::Turn as EndpointTurn;
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpoint, RawEndpointConfig};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use bytes::Bytes;

use super::super::{Dataset, TurnEndpointLookup};
use crate::dataset::model::{Conversation, ConversationContextMode, SessionId, Turn};
use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};

struct Endpoints<'a> {
    default: &'a dyn PreparedEndpoint,
    streaming: &'a dyn PreparedEndpoint,
    responses: &'a dyn PreparedEndpoint,
}

impl TurnEndpointLookup for Endpoints<'_> {
    fn endpoint_for(&self, name: Option<&str>) -> Option<&dyn PreparedEndpoint> {
        match name {
            None => Some(self.default),
            Some("streaming") => Some(self.streaming),
            Some("responses") => Some(self.responses),
            _ => None,
        }
    }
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

/// Build one four-turn conversation whose turns bind the given endpoints.
fn bound_dataset(mode: ConversationContextMode, names: &[Option<&str>]) -> Dataset {
    let mut store = LayeredSegmentBuilder::new();
    let mut conversation = Conversation::new("bound");
    let mut messages = Vec::new();
    for (index, name) in names.iter().enumerate() {
        if matches!(
            mode,
            ConversationContextMode::DeltasWithResponses
                | ConversationContextMode::DeltasWithoutResponses
        ) {
            messages.clear();
        }
        messages.push(serde_json::json!({"role":"user","content":format!("turn {index}")}));
        let raw = store
            .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
            .unwrap();
        conversation.turns.push(Turn {
            endpoint: name.map(str::to_owned),
            raw_messages: Some(raw),
            input_tokens: Some(messages.len() as u64),
            max_tokens: Some(index as u32 + 1),
            ..Turn::default()
        });
    }
    Dataset::new(
        vec![conversation],
        Arc::new(store.freeze().unwrap()),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        mode,
    )
    .unwrap()
}

fn builtin_endpoints() -> (
    Box<dyn PreparedEndpoint>,
    Box<dyn PreparedEndpoint>,
    Box<dyn PreparedEndpoint>,
) {
    let registry = EndpointRegistry::builtin().unwrap();
    let prepare = |name: &str, streaming: bool| {
        registry
            .prepare(
                &RegistryId::new(name).unwrap(),
                RawEndpointConfig {
                    streaming,
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap()
    };
    (
        prepare("chat", false),
        prepare("chat", true),
        prepare("responses", false),
    )
}

#[test]
fn mixed_bound_programs_preserve_dispatch_and_warmup_in_every_context_mode() {
    let (chat, streaming, responses) = builtin_endpoints();
    let endpoints = Endpoints {
        default: chat.as_ref(),
        streaming: streaming.as_ref(),
        responses: responses.as_ref(),
    };
    let names = [
        Some("responses"),
        None,
        Some("streaming"),
        Some("responses"),
    ];
    for mode in [
        ConversationContextMode::DeltasWithResponses,
        ConversationContextMode::DeltasWithoutResponses,
        ConversationContextMode::MessageArrayWithResponses,
        ConversationContextMode::MessageArrayWithoutResponses,
    ] {
        let mut dataset = bound_dataset(mode, &names);
        let portable = Arc::clone(dataset.programs());
        dataset.lower_programs(&endpoints, "model").unwrap();
        let programs = dataset.request_programs.as_ref().unwrap();
        assert!(Arc::ptr_eq(dataset.programs(), &portable));
        for (index, name) in names.into_iter().enumerate() {
            let request = programs.profile(0, index).unwrap();
            let endpoint = endpoints.endpoint_for(name).unwrap();
            assert!(
                programs.matches(request.plan, endpoint, "model"),
                "{mode:?} {index}"
            );
            if name.is_some() {
                assert!(!programs.matches(request.plan, chat.as_ref(), "model"));
            }
        }
        assert!(programs.matches(
            programs.warmup(0, 0).unwrap().plan,
            responses.as_ref(),
            "model"
        ));
        assert!(!Arc::ptr_eq(dataset.programs(), &programs.arena));
    }
}

/// A dialect-shaped captured reply is spliced verbatim, so it may only be
/// replayed under the representation that produced it. Modes that
/// capture replies therefore materialize within one representation at a time;
/// modes that never capture keep the fully mixed endpoint sequence. The
/// cross-representation refusal is covered by `reply_lineage`.
#[test]
fn bound_programs_materialize_captured_replies_within_one_representation() {
    let (chat, streaming, responses) = builtin_endpoints();
    let endpoints = Endpoints {
        default: chat.as_ref(),
        streaming: streaming.as_ref(),
        responses: responses.as_ref(),
    };
    let mixed = [
        Some("responses"),
        None,
        Some("streaming"),
        Some("responses"),
    ];
    // `None` and `Some("streaming")` both format Chat, so this sequence switches
    // prepared endpoints without changing the reply's representation.
    let chat_switch = [None, Some("streaming"), None, Some("streaming")];
    let responses_all = [Some("responses"); 4];
    for mode in [
        ConversationContextMode::DeltasWithResponses,
        ConversationContextMode::DeltasWithoutResponses,
        ConversationContextMode::MessageArrayWithResponses,
        ConversationContextMode::MessageArrayWithoutResponses,
    ] {
        let captures = matches!(
            mode,
            ConversationContextMode::DeltasWithoutResponses
                | ConversationContextMode::MessageArrayWithoutResponses
        );
        let sequences: &[[Option<&str>; 4]] = if captures {
            &[chat_switch, responses_all]
        } else {
            &[mixed]
        };
        for names in sequences {
            let mut dataset = bound_dataset(mode, names);
            let reference = Arc::new(dataset.clone());
            dataset.lower_programs(&endpoints, "model").unwrap();
            for turn in &mut Arc::make_mut(&mut dataset.conversations)[0].turns {
                turn.raw_messages = None;
            }
            let mut actual =
                ConversationSession::new(Arc::new(dataset), SessionId::from("bound")).unwrap();
            let mut expected =
                ConversationSession::new(reference, SessionId::from("bound")).unwrap();
            for (index, name) in names.iter().enumerate() {
                actual.advance_to(index).unwrap();
                expected.advance_to(index).unwrap();
                let endpoint = endpoints.endpoint_for(*name).unwrap();
                for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
                    if phase == CreditPhase::Warmup && index != 0 {
                        continue;
                    }
                    let hits = crate::dataset::request::CACHE_HITS.get();
                    let left = actual
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint,
                            "model",
                            phase,
                            &Overrides::new(),
                            None,
                        )
                        .unwrap();
                    assert_eq!(crate::dataset::request::CACHE_HITS.get(), hits + 1);
                    let right = expected
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint,
                            "model",
                            phase,
                            &Overrides::new(),
                            None,
                        )
                        .unwrap();
                    assert_eq!(
                        left.body.to_wire().unwrap(),
                        right.body.to_wire().unwrap(),
                        "{mode:?} {name:?} {index} {phase:?}"
                    );
                    assert_eq!(
                        left.input_tokens, right.input_tokens,
                        "{mode:?} {name:?} {index} {phase:?}"
                    );
                    assert_eq!(
                        effective_images(&left, endpoint),
                        effective_images(&right, endpoint),
                        "{mode:?} {name:?} {index} {phase:?}"
                    );
                    assert_eq!(left.model, right.model);
                    assert_eq!(left.max_tokens, right.max_tokens);
                }
                if actual.should_capture_response() {
                    let reply = EndpointTurn {
                        lowered: Some(smallvec::smallvec![Bytes::from_static(
                            br#"{"role":"assistant","content":"reply"}"#
                        )]),
                        ..EndpointTurn::default()
                    };
                    actual.capture_response(reply.clone(), 3, Some(0)).unwrap();
                    expected.capture_response(reply, 3, Some(0)).unwrap();
                }
            }
        }
    }
}

/// Warmup programs exist only for a run that has a warmup phase to read them.
///
/// `request.rs` selects `programs.warmup(..)` solely for
/// `CreditPhase::Warmup`, so a run with no warmup phase can never observe the
/// variant. Lowering with `has_warmup_phase = false` must therefore leave the
/// warmup table empty while still publishing every profiling program.
#[test]
fn warmup_programs_are_compiled_only_when_the_plan_has_a_warmup_phase() {
    let (chat, streaming, responses) = builtin_endpoints();
    let endpoints = Endpoints {
        default: chat.as_ref(),
        streaming: streaming.as_ref(),
        responses: responses.as_ref(),
    };
    let names = [None, None, None, None];

    let mut with_warmup = bound_dataset(ConversationContextMode::DeltasWithoutResponses, &names);
    with_warmup
        .lower_programs_with_timing(&endpoints, "model", None, true)
        .unwrap();
    let programs = with_warmup.request_programs.as_ref().unwrap();
    assert!(
        programs.warmup(0, 0).is_some(),
        "a warmup phase must get its first-turn variant"
    );

    let mut without_warmup = bound_dataset(ConversationContextMode::DeltasWithoutResponses, &names);
    without_warmup
        .lower_programs_with_timing(&endpoints, "model", None, false)
        .unwrap();
    let programs = without_warmup.request_programs.as_ref().unwrap();
    assert!(
        programs.warmup(0, 0).is_none(),
        "a run with no warmup phase must not pay for a variant nothing can read"
    );
    for index in 0..names.len() {
        assert!(
            programs.profile(0, index).is_some(),
            "the profiling program at turn {index} must still be published"
        );
    }
}

/// Skipping the warmup pass must not change a single dispatched or authored
/// byte of the profiling phase.
///
/// This is the equivalence proof for the fast path: the same dataset lowered
/// with and without warmup compilation must produce byte-identical profiling
/// bodies and byte-identical authored `inputs.json` bodies for every turn in
/// every context mode. A change that let the skip reach the delta or request
/// pass fails here.
#[test]
fn skipping_warmup_programs_preserves_every_profiling_and_authored_body() {
    use aiperf_core::segment_store::program::ProgramCursor;

    let (chat, streaming, responses) = builtin_endpoints();
    let endpoints = Endpoints {
        default: chat.as_ref(),
        streaming: streaming.as_ref(),
        responses: responses.as_ref(),
    };
    let names = [None, None, None, None];
    for mode in [
        ConversationContextMode::DeltasWithResponses,
        ConversationContextMode::DeltasWithoutResponses,
        ConversationContextMode::MessageArrayWithResponses,
        ConversationContextMode::MessageArrayWithoutResponses,
    ] {
        let mut with_warmup = bound_dataset(mode, &names);
        with_warmup
            .lower_programs_with_timing(&endpoints, "model", None, true)
            .unwrap();
        let mut without_warmup = bound_dataset(mode, &names);
        without_warmup
            .lower_programs_with_timing(&endpoints, "model", None, false)
            .unwrap();

        // Authored export bodies (the `inputs.json` projection).
        let with_store = Arc::clone(with_warmup.segments());
        let without_store = Arc::clone(without_warmup.segments());
        let with_programs = with_warmup.request_programs.as_ref().unwrap();
        let without_programs = without_warmup.request_programs.as_ref().unwrap();
        let mut with_cursor = ProgramCursor::default();
        let mut without_cursor = ProgramCursor::default();
        for index in 0..names.len() {
            let left = with_programs
                .materialize(0, index, with_store.as_ref(), &mut with_cursor)
                .unwrap();
            let right = without_programs
                .materialize(0, index, without_store.as_ref(), &mut without_cursor)
                .unwrap();
            assert_eq!(
                left, right,
                "{mode:?} turn {index}: authored export body changed"
            );
        }

        // Dispatched profiling bodies.
        let mut with_session =
            ConversationSession::new(Arc::new(with_warmup), SessionId::from("bound")).unwrap();
        let mut without_session =
            ConversationSession::new(Arc::new(without_warmup), SessionId::from("bound")).unwrap();
        for (index, name) in names.iter().enumerate() {
            with_session.advance_to(index).unwrap();
            without_session.advance_to(index).unwrap();
            let endpoint = endpoints.endpoint_for(*name).unwrap();
            let left = with_session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint,
                    "model",
                    CreditPhase::Profiling,
                    &Overrides::new(),
                    None,
                )
                .unwrap();
            let right = without_session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint,
                    "model",
                    CreditPhase::Profiling,
                    &Overrides::new(),
                    None,
                )
                .unwrap();
            assert_eq!(
                left.body.to_wire().unwrap(),
                right.body.to_wire().unwrap(),
                "{mode:?} turn {index}: dispatched profiling body changed"
            );
            assert_eq!(left.input_tokens, right.input_tokens);
            assert_eq!(left.model, right.model);
            assert_eq!(left.max_tokens, right.max_tokens);
            // The `*WithoutResponses` modes merge a live reply between turns,
            // so a later turn cannot materialize without one. Feed both
            // sessions the same reply and keep comparing.
            if with_session.should_capture_response() {
                let reply = EndpointTurn {
                    lowered: Some(smallvec::smallvec![Bytes::from_static(
                        br#"{"role":"assistant","content":"reply"}"#
                    )]),
                    ..EndpointTurn::default()
                };
                with_session
                    .capture_response(reply.clone(), 3, Some(0))
                    .unwrap();
                without_session.capture_response(reply, 3, Some(0)).unwrap();
            }
        }
    }
}
