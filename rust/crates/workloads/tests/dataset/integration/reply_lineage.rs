// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Captured replies follow authored context windows, not endpoint representations.

use std::sync::Arc;

use aiperf_core::endpoints::models::Turn as EndpointTurn;
use aiperf_core::endpoints::{
    EndpointRegistry, MessageRepresentation, PreparedEndpoint, RawEndpointConfig,
};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_workloads::dataset::model::{Conversation, ConversationContextMode, SessionId, Turn};
use aiperf_workloads::dataset::request::{
    ConversationSession, EndpointRequestMaterializer, ReplyProvenance,
};
use aiperf_workloads::dataset::{Dataset, TurnEndpointLookup};
use bytes::Bytes;
use serde_json::{Value, json};

struct Endpoints {
    chat: Box<dyn PreparedEndpoint>,
    responses: Box<dyn PreparedEndpoint>,
    messages: Box<dyn PreparedEndpoint>,
}

impl Endpoints {
    fn new() -> Self {
        let registry = EndpointRegistry::builtin().unwrap();
        let prepare = |name| {
            registry
                .prepare(
                    &RegistryId::new(name).unwrap(),
                    RawEndpointConfig::default(),
                )
                .unwrap()
        };
        Self {
            chat: prepare("chat"),
            responses: prepare("responses"),
            messages: prepare("messages"),
        }
    }

    /// Select a prepared endpoint by dialect name. The default endpoint is
    /// Chat, so [`TurnEndpointLookup::endpoint_for`] reaches it through `None`.
    fn by_name(&self, name: &str) -> &dyn PreparedEndpoint {
        match name {
            "chat" => self.chat.as_ref(),
            "responses" => self.responses.as_ref(),
            "messages" => self.messages.as_ref(),
            other => panic!("unknown dialect {other}"),
        }
    }
}

impl TurnEndpointLookup for Endpoints {
    fn endpoint_for(&self, name: Option<&str>) -> Option<&dyn PreparedEndpoint> {
        match name {
            None => Some(self.chat.as_ref()),
            Some("responses") => Some(self.responses.as_ref()),
            Some("messages") => Some(self.messages.as_ref()),
            _ => None,
        }
    }
}

fn switching_dataset(
    mode: ConversationContextMode,
    with_system: bool,
    reset_at: Option<usize>,
    overrides: &[(usize, &str)],
) -> Dataset {
    let mut store = LayeredSegmentBuilder::new();
    let mut conversation = Conversation::new("switching");
    if with_system {
        conversation.system = Some(store.intern_text("system", b"policy", 2).unwrap());
    }
    let mut snapshot = Vec::new();
    for index in 0..3 {
        let message = json!({"role": "user", "content": format!("turn {index}")});
        snapshot.push(message.clone());
        let (messages, tokens) = if mode == ConversationContextMode::MessageArrayWithoutResponses {
            (snapshot.clone(), [10, 30, 60][index])
        } else {
            (vec![message], [10, 20, 30][index])
        };
        conversation.turns.push(Turn {
            raw_messages: Some(
                store
                    .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                    .unwrap(),
            ),
            input_tokens: Some(tokens),
            endpoint: overrides
                .iter()
                .find_map(|(turn, name)| (*turn == index).then(|| (*name).to_owned())),
            reset_context: reset_at == Some(index),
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

fn assert_switching_replies(mode: ConversationContextMode) {
    let endpoints = Endpoints::new();
    // Without host context these dialects can hash-cons the same root wires.
    for with_system in [true, false] {
        let mut dataset = switching_dataset(mode, with_system, None, &[(1, "responses")]);
        let reference = dataset.clone();
        dataset.lower_programs(&endpoints, "model").unwrap();
        let mut actual =
            ConversationSession::new(Arc::new(dataset), SessionId::from("switching")).unwrap();
        let mut expected =
            ConversationSession::new(Arc::new(reference), SessionId::from("switching")).unwrap();
        let mut messages = Vec::new();
        for index in 0..3 {
            actual.advance_to(index).unwrap();
            expected.advance_to(index).unwrap();
            messages.push(json!({"role": "user", "content": format!("turn {index}")}));
            let endpoint = endpoints
                .endpoint_for((index == 1).then_some("responses"))
                .unwrap();
            let materialize = |session: &ConversationSession| {
                session
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint,
                        "model",
                        CreditPhase::Profiling,
                        &Overrides::new(),
                        None,
                    )
                    .unwrap()
            };
            let request = materialize(&actual);
            let reference = materialize(&expected);
            let tokens = [10, 37, 78][index] + if with_system { 2 } else { 0 };
            assert_eq!(request.input_tokens, Some(tokens), "{mode:?} turn {index}");
            assert_eq!(request.input_tokens, reference.input_tokens);
            let wire = request.body.to_wire().unwrap();
            assert_eq!(wire, reference.body.to_wire().unwrap());
            let body: Value = serde_json::from_slice(&wire).unwrap();
            if index == 1 {
                assert_eq!(body["input"], json!(messages));
                assert_eq!(
                    body.get("instructions"),
                    with_system.then(|| json!("policy")).as_ref()
                );
                assert!(body.get("messages").is_none());
            } else {
                let mut chat_messages = messages.clone();
                if with_system {
                    chat_messages.insert(0, json!({"role": "system", "content": "policy"}));
                }
                assert_eq!(body["messages"], json!(chat_messages));
                assert!(body.get("input").is_none());
            }
            if index < 2 {
                // Custom resolvers retain semantic replies for destination-dialect formatting.
                let message = json!({"role": "assistant", "content": format!("reply {index}")});
                let reply = EndpointTurn {
                    raw_messages: Some(vec![message.clone()]),
                    ..EndpointTurn::default()
                };
                let tokens = [7, 11][index];
                actual
                    .capture_response_in(reply.clone(), tokens, Some(0), ReplyProvenance::Neutral)
                    .unwrap();
                expected
                    .capture_response_in(reply, tokens, Some(0), ReplyProvenance::Neutral)
                    .unwrap();
                messages.push(message);
            }
        }
    }
}

#[test]
fn delta_replies_survive_compiled_endpoint_switches() {
    assert_switching_replies(ConversationContextMode::DeltasWithoutResponses);
}

#[test]
fn snapshot_replies_survive_compiled_endpoint_switches() {
    assert_switching_replies(ConversationContextMode::MessageArrayWithoutResponses);
}

#[test]
fn authored_reset_with_endpoint_override_owns_the_new_window() {
    let endpoints = Endpoints::new();
    // The reset and a non-Chat override land on the same turn, so the new
    // authored window adopts that representation and keeps it on switch-back.
    // (Responses across an authored reset is refused separately.)
    let mut dataset = switching_dataset(
        ConversationContextMode::DeltasWithoutResponses,
        true,
        Some(1),
        &[(1, "messages")],
    );
    dataset.lower_programs(&endpoints, "model").unwrap();
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("switching")).unwrap();
    for index in 0..3 {
        session.advance_to(index).unwrap();
        let endpoint = endpoints
            .endpoint_for((index == 1).then_some("messages"))
            .unwrap();
        let request = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint,
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();
        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        match index {
            0 => {
                assert_eq!(request.input_tokens, Some(12));
                assert_eq!(
                    body["messages"],
                    json!([
                        {"role": "system", "content": "policy"},
                        {"role": "user", "content": "turn 0"},
                    ])
                );
            }
            1 => {
                // The authored reset discards turn 0 and its reply.
                assert_eq!(request.input_tokens, Some(22));
                let messages = body["messages"].as_array().unwrap();
                assert!(
                    messages.contains(&json!({"role": "user", "content": "turn 1"})),
                    "{body}"
                );
                assert!(
                    !messages.iter().any(|message| {
                        message.to_string().contains("turn 0")
                            || message.to_string().contains("reply 0")
                    }),
                    "reset must discard the earlier window: {body}"
                );
            }
            2 => {
                assert_eq!(request.input_tokens, Some(63));
                assert_eq!(
                    body["messages"],
                    json!([
                        {"role": "system", "content": "policy"},
                        {"role": "user", "content": "turn 1"},
                        {"role": "assistant", "content": "reply 1"},
                        {"role": "user", "content": "turn 2"},
                    ])
                );
            }
            _ => unreachable!(),
        }
        if index < 2 {
            session
                .capture_response_in(
                    EndpointTurn {
                        raw_messages: Some(vec![
                            json!({"role": "assistant", "content": format!("reply {index}")}),
                        ]),
                        ..EndpointTurn::default()
                    },
                    [7, 11][index],
                    Some(0),
                    ReplyProvenance::Neutral,
                )
                .unwrap();
        }
    }
}

#[test]
fn responses_after_an_authored_reset_is_refused() {
    let endpoints = Endpoints::new();
    // Server-side previous_response_id chaining can retain discarded history,
    // so an authored reset cannot dispatch Responses at any turn in the window.
    let mut dataset = switching_dataset(
        ConversationContextMode::DeltasWithoutResponses,
        true,
        Some(1),
        &[(1, "responses")],
    );
    dataset.lower_programs(&endpoints, "model").unwrap();
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("switching")).unwrap();
    session.advance_to(0).unwrap();
    session
        .capture_response_in(
            EndpointTurn {
                raw_messages: Some(vec![json!({"role": "assistant", "content": "reply 0"})]),
                ..EndpointTurn::default()
            },
            7,
            Some(0),
            ReplyProvenance::Neutral,
        )
        .unwrap();
    session.advance_to(1).unwrap();
    let error = session
        .materialize_prepared(
            &EndpointRequestMaterializer,
            endpoints.responses.as_ref(),
            "model",
            CreditPhase::Profiling,
            &Overrides::new(),
            None,
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Responses reset_context replay is unsupported"),
        "expected the typed reset refusal, got: {error}"
    );
}

#[test]
fn same_representation_tool_reply_stays_supported() {
    let endpoints = Endpoints::new();
    let mut dataset = switching_dataset(
        ConversationContextMode::DeltasWithoutResponses,
        true,
        None,
        &[(1, "responses"), (2, "responses")],
    );
    dataset.lower_programs(&endpoints, "model").unwrap();
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("switching")).unwrap();
    session.advance_to(0).unwrap();
    session
        .capture_response_in(
            EndpointTurn {
                raw_messages: Some(vec![json!({"role": "assistant", "content": "reply 0"})]),
                ..EndpointTurn::default()
            },
            7,
            Some(0),
            ReplyProvenance::Neutral,
        )
        .unwrap();
    session.advance_to(1).unwrap();
    let call = json!({
        "type": "function_call",
        "call_id": "call-1",
        "name": "lookup",
        "arguments": "{}",
    });
    session
        .capture_response_in(
            EndpointTurn {
                raw_messages: Some(vec![call.clone()]),
                ..EndpointTurn::default()
            },
            11,
            Some(0),
            ReplyProvenance::Representation(MessageRepresentation::Responses),
        )
        .unwrap();
    session.advance_to(2).unwrap();
    let request = session
        .materialize_prepared(
            &EndpointRequestMaterializer,
            endpoints.responses.as_ref(),
            "model",
            CreditPhase::Profiling,
            &Overrides::new(),
            None,
        )
        .unwrap();
    let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
    assert_eq!(request.input_tokens, Some(80));
    assert!(
        body["input"].as_array().unwrap().contains(&call),
        "same-representation tool reply must splice verbatim: {body}"
    );

    // Provenance and the raw item survive a pinned snapshot and the live
    // session's lifetime.
    let pinned = session.pin_context().unwrap();
    drop(session);
    let replay = pinned
        .materialize_prepared(
            &EndpointRequestMaterializer,
            endpoints.responses.as_ref(),
            "model",
            CreditPhase::Profiling,
            &Overrides::new(),
            None,
        )
        .unwrap();
    let replay_body: Value = serde_json::from_slice(&replay.body.to_wire().unwrap()).unwrap();
    assert_eq!(replay.input_tokens, Some(80));
    assert!(
        replay_body["input"].as_array().unwrap().contains(&call),
        "pinned same-representation reply must replay verbatim: {replay_body}"
    );
}

/// Every dialect-shaped reply is owned by the representation that produced it.
/// Replaying it under the same representation succeeds; replaying it under any
/// other representation fails closed and the error names both, so a future
/// change cannot silently splice incompatible items.
#[test]
fn dialect_replies_fail_closed_across_the_representation_matrix() {
    let endpoints = Endpoints::new();
    let dialects = [
        ("chat", MessageRepresentation::Chat),
        ("responses", MessageRepresentation::Responses),
        ("messages", MessageRepresentation::Messages),
    ];
    for (captured_name, captured) in dialects {
        for (destination_name, destination) in dialects {
            let mut dataset = switching_dataset(
                ConversationContextMode::DeltasWithoutResponses,
                false,
                None,
                &[],
            );
            dataset.lower_programs(&endpoints, "model").unwrap();
            let mut session =
                ConversationSession::new(Arc::new(dataset), SessionId::from("switching")).unwrap();
            session.advance_to(0).unwrap();
            // Materializing under the producing endpoint is what attributes a
            // dialect-shaped reply to its representation.
            session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoints.by_name(captured_name),
                    "model",
                    CreditPhase::Profiling,
                    &Overrides::new(),
                    None,
                )
                .unwrap();
            session
                .capture_response(
                    EndpointTurn {
                        raw_messages: Some(vec![
                            json!({"role": "assistant", "content": "reply 0"}),
                        ]),
                        ..EndpointTurn::default()
                    },
                    7,
                    Some(0),
                )
                .unwrap();
            session.advance_to(1).unwrap();
            let result = session.materialize_prepared(
                &EndpointRequestMaterializer,
                endpoints.by_name(destination_name),
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            );
            if captured == destination {
                result.unwrap_or_else(|error| {
                    panic!("{captured_name} -> {destination_name} must replay: {error}")
                });
            } else {
                let error = result
                    .expect_err(&format!(
                        "{captured_name} -> {destination_name} must fail closed"
                    ))
                    .to_string();
                // Pin the whole diagnostic: it must name the producing
                // representation, the destination, and the refusal.
                let expected = format!(
                    "captured reply after turn 0 was produced as {captured:?} and cannot be \
                     replayed under Some({destination:?}); cross-representation structured \
                     replies are unsupported"
                );
                assert!(
                    error.contains(&expected),
                    "{captured_name} -> {destination_name}: {error}"
                );
            }
        }
    }
}

#[test]
fn reset_discards_incompatible_reply_before_admission() {
    let endpoints = Endpoints::new();
    // Turn 2 returns to Chat under an authored reset, so the incompatible
    // Responses tool reply captured after turn 1 is discarded, not replayed.
    let mut dataset = switching_dataset(
        ConversationContextMode::DeltasWithoutResponses,
        true,
        Some(2),
        &[(1, "responses")],
    );
    dataset.lower_programs(&endpoints, "model").unwrap();
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("switching")).unwrap();
    session.advance_to(0).unwrap();
    session
        .capture_response_in(
            EndpointTurn {
                raw_messages: Some(vec![json!({"role": "assistant", "content": "reply 0"})]),
                ..EndpointTurn::default()
            },
            7,
            Some(0),
            ReplyProvenance::Neutral,
        )
        .unwrap();
    session.advance_to(1).unwrap();
    session
        .capture_response_in(
            EndpointTurn {
                raw_messages: Some(vec![json!({
                    "type": "function_call",
                    "call_id": "call-1",
                    "name": "lookup",
                    "arguments": "{}",
                })]),
                ..EndpointTurn::default()
            },
            11,
            Some(0),
            ReplyProvenance::Representation(MessageRepresentation::Responses),
        )
        .unwrap();
    let pinned = session.pin_context().unwrap();
    session.advance_to(2).unwrap();
    let request = session
        .materialize_prepared(
            &EndpointRequestMaterializer,
            endpoints.chat.as_ref(),
            "model",
            CreditPhase::Profiling,
            &Overrides::new(),
            None,
        )
        .unwrap();
    let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
    assert_eq!(request.input_tokens, Some(32));
    assert!(
        !body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .any(|message| message.get("type").is_some()),
        "reset must discard the incompatible reply: {body}"
    );
    // The pin keeps the provenance it captured after the live session reset:
    // replaying it under Chat still fails closed. (Responses replay is refused
    // separately because the conversation now contains an authored reset.)
    let error = pinned
        .materialize_prepared(
            &EndpointRequestMaterializer,
            endpoints.chat.as_ref(),
            "model",
            CreditPhase::Profiling,
            &Overrides::new(),
            None,
        )
        .unwrap_err();
    assert!(
        error.to_string().contains("cannot be replayed under"),
        "pinned provenance must survive the reset: {error}"
    );
    let error = pinned
        .materialize_prepared(
            &EndpointRequestMaterializer,
            endpoints.responses.as_ref(),
            "model",
            CreditPhase::Profiling,
            &Overrides::new(),
            None,
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Responses reset_context replay is unsupported"),
        "reset refusal still owns the pinned Responses replay: {error}"
    );
}

#[test]
fn pinned_chat_and_responses_requests_replay_after_later_capture() {
    let endpoints = Endpoints::new();
    let mut dataset = switching_dataset(
        ConversationContextMode::DeltasWithoutResponses,
        true,
        None,
        &[(1, "responses")],
    );
    dataset.lower_programs(&endpoints, "model").unwrap();
    let mut live =
        ConversationSession::new(Arc::new(dataset), SessionId::from("switching")).unwrap();
    let materialize = |session: &ConversationSession, endpoint: &dyn PreparedEndpoint| {
        session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint,
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap()
    };

    live.advance_to(0).unwrap();
    let chat_pin = live.pin_context().unwrap();
    let chat_request = materialize(&live, endpoints.chat.as_ref());
    assert_eq!(chat_request.input_tokens, Some(12));

    let reply = EndpointTurn {
        raw_messages: Some(vec![json!({"role":"assistant","content":"reply 0"})]),
        ..EndpointTurn::default()
    };
    live.capture_response_in(reply, 7, Some(0), ReplyProvenance::Neutral)
        .unwrap();

    live.advance_to(1).unwrap();
    let responses_pin = live.pin_context().unwrap();
    let responses_request = materialize(&live, endpoints.responses.as_ref());
    assert_eq!(responses_request.input_tokens, Some(39));

    let reply = EndpointTurn {
        raw_messages: Some(vec![json!({"role":"assistant","content":"reply 1"})]),
        ..EndpointTurn::default()
    };
    live.capture_response_in(reply, 11, Some(0), ReplyProvenance::Neutral)
        .unwrap();
    live.advance_to(2).unwrap();
    materialize(&live, endpoints.chat.as_ref());

    // Pins keep the bindings they captured, independent of later capture or
    // the live session's lifetime.
    drop(live);
    let replay = chat_pin
        .materialize_prepared(
            &EndpointRequestMaterializer,
            endpoints.chat.as_ref(),
            "model",
            CreditPhase::Profiling,
            &Overrides::new(),
            None,
        )
        .unwrap();
    assert_eq!(
        replay.body.to_wire().unwrap(),
        chat_request.body.to_wire().unwrap()
    );
    assert_eq!(replay.input_tokens, Some(12));
    let replay = responses_pin
        .materialize_prepared(
            &EndpointRequestMaterializer,
            endpoints.responses.as_ref(),
            "model",
            CreditPhase::Profiling,
            &Overrides::new(),
            None,
        )
        .unwrap();
    assert_eq!(
        replay.body.to_wire().unwrap(),
        responses_request.body.to_wire().unwrap()
    );
    assert_eq!(replay.input_tokens, Some(39));
}

#[test]
fn hash_consed_reset_windows_drop_old_replies_and_keep_compiled_dispatch() {
    use aiperf_core::endpoints::{ShapeLowerer, TurnMessageLowerer};
    use aiperf_core::segment_store::body_plan::RequestBody;

    let endpoints = Endpoints::new();
    let mut store = LayeredSegmentBuilder::new();
    let messages = json!([{"role": "user", "content": "same"}]);
    let raw = store
        .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
        .unwrap();
    let mut conversation = Conversation::new("reset");
    for index in 0..3 {
        conversation.turns.push(Turn {
            raw_messages: Some(raw),
            input_tokens: Some(10),
            reset_context: index == 1,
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
    .unwrap();
    dataset
        .lower_programs(endpoints.chat.as_ref(), "model")
        .unwrap();
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("reset")).unwrap();
    let lowerer = ShapeLowerer::for_descriptor_id("chat").unwrap();
    for index in 0..3 {
        session.advance_to(index).unwrap();
        let request = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoints.chat.as_ref(),
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();
        assert!(matches!(&request.body, RequestBody::Views(_)));
        assert_eq!(request.input_tokens, Some(if index == 2 { 25 } else { 10 }));
        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert_eq!(
            body["messages"],
            if index == 2 {
                json!([
                    {"role": "user", "content": "same"},
                    {"role": "assistant", "content": "new reply"},
                    {"role": "user", "content": "same"}
                ])
            } else {
                messages.clone()
            }
        );
        if index < 2 {
            let mut reply = EndpointTurn {
                raw_messages: Some(vec![json!({
                    "role": "assistant",
                    "content": if index == 0 { "discarded reply" } else { "new reply" }
                })]),
                ..EndpointTurn::default()
            };
            reply.lowered = Some(lowerer.lower_turn(&reply).unwrap());
            session.capture_response(reply, 5, Some(0)).unwrap();
        }
    }
}
