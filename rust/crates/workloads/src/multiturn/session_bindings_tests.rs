// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lazy native scalar ownership and invocation-only phase/output bindings.

use super::*;
use crate::dataset::model::{Conversation, ConversationContextMode, Turn};
use crate::dataset::program_bindings::{
    MessagePatchScope, MessageTextPatch, MessageTextTarget, MessageWindow, SessionTextValue,
    TextEdge, session_value_key,
};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
use std::num::NonZeroU32;
use std::sync::Arc;

fn source(scope: MessagePatchScope, legacy: bool) -> NativeDatasetConversationSource {
    let mut store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let before = store
        .intern_raw(serde_json::to_vec("[rid:").unwrap())
        .unwrap();
    let after = store
        .intern_raw(serde_json::to_vec("]\n\n").unwrap())
        .unwrap();
    let mut conversation = Conversation::new("canonical");
    let mut prefix = None;
    let mut patch = None;
    let mut window = None;
    for content in ["first", "next"] {
        let fragment = store
            .intern_raw(
                serde_json::to_vec(&serde_json::json!([
                    {"role":"user","content":content}
                ]))
                .unwrap(),
            )
            .unwrap();
        let root = programs
            .node(prefix, &[PromptItem::Transcript(fragment)], 1, 0, &store)
            .unwrap();
        if patch.is_none() {
            patch = Some(MessageTextPatch {
                target: MessageTextTarget {
                    node: root,
                    item: 0,
                    message: 0,
                },
                edge: TextEdge::Prefix,
                before: Some(before),
                after: Some(after),
                value: Some(SessionTextValue {
                    key: session_value_key(0).unwrap(),
                    width: 12,
                }),
                scope,
            });
        }
        let window = *window.get_or_insert(MessageWindow {
            root,
            first_turn: 0,
        });
        conversation.turns.push(Turn {
            message_program: Some(root),
            message_window: Some(window),
            message_patch: patch,
            input_tokens: Some(programs.arena().node(root).unwrap().counts.tokens),
            max_tokens: Some(19),
            ..Turn::default()
        });
        prefix = Some(root);
    }
    let published = store.freeze_with_programs(&mut programs).unwrap();
    let mut single = Conversation::new("single");
    single.turns.push(conversation.turns[0].clone());
    let mut dataset = crate::dataset::Dataset::new(
        vec![conversation, single],
        published.store,
        published.programs,
        "sequential",
        ConversationContextMode::DeltasWithResponses,
    )
    .unwrap();
    let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap();
    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            aiperf_core::endpoints::RawEndpointConfig {
                use_legacy_max_tokens: legacy,
                ..Default::default()
            },
        )
        .unwrap();
    dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    NativeDatasetConversationSource::sequential_with_prepared_endpoint(
        crate::dataset::ResidentDatasetView::full(Arc::new(dataset)),
        "model",
        19,
        std::rc::Rc::new(table),
        aiperf_core::model::exchange::credit::PreparedEndpointReference { key, endpoint_id },
    )
    .unwrap()
}

fn body(turn: &TurnToSend) -> serde_json::Value {
    let request = turn.request_body.as_ref().unwrap();
    assert!(matches!(request, RequestBody::Views(_)));
    serde_json::from_slice(&request.to_wire().unwrap()).unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn native_realizations_bind_lazily_and_select_phase_and_cap_before_emission() {
    for scope in [MessagePatchScope::All, MessagePatchScope::WarmupOnly] {
        for legacy in [false, true] {
            let source = source(scope, legacy);
            let a = source
                .session("canonical", Some("realization-a".into()))
                .unwrap();
            let b = source
                .session("canonical", Some("realization-b".into()))
                .unwrap();
            let key = session_value_key(0).unwrap();
            assert!(!a.has_walking_state());
            assert_eq!(
                a.bind_session_value(session_value_key(1).unwrap(), b"not used")
                    .unwrap(),
                SessionValueBinding::Unused
            );
            assert!(a.bind_session_value(key, b"012345ABCDEf").is_err());
            assert!(!a.has_walking_state());
            assert_eq!(
                a.bind_session_value(key, b"012345abcdef").unwrap(),
                SessionValueBinding::Bound
            );
            assert_eq!(
                b.bind_session_value(key, b"fedcba543210").unwrap(),
                SessionValueBinding::Bound
            );
            assert!(!a.has_walking_state());
            let warmup = TurnBuildOptions {
                phase: aiperf_core::model::exchange::credit::CreditPhase::Warmup,
                output_token_limit: NonZeroU32::new(1),
                ..Default::default()
            };
            let first = a.build_first_turn(None, warmup).unwrap();
            assert_eq!(first.turn_index, 0);
            assert_eq!(first.num_turns, 2);
            assert!(!first.is_final_turn());
            assert_eq!(first.max_output_tokens, 1);
            // The applied override is recorded, marking a priming request.
            assert_eq!(first.output_token_limit_override, NonZeroU32::new(1));
            assert!(first.asks_for_one_token());
            let field = if legacy {
                "max_tokens"
            } else {
                "max_completion_tokens"
            };
            assert_eq!(body(&first)[field], 1);
            assert_eq!(
                body(&first)["messages"][0]["content"],
                "[rid:012345abcdef]\n\nfirst"
            );
            assert!(a.has_walking_state());
            assert_eq!(
                a.bind_session_value(key, b"012345abcdef").unwrap(),
                SessionValueBinding::Bound
            );
            assert!(a.bind_session_value(key, b"aaaaaaaaaaaa").is_err());
            let reply = a
                .backend
                .prepare_reply_capture(aiperf_core::model::exchange::credit::TurnResponse {
                    text: "not replay input".into(),
                    assistant_message: None,
                    assistant_raw_messages: None,
                    output_token_ids: None,
                    client_completion_tokens: None,
                    completion_tokens: Some(1),
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                })
                .await
                .unwrap();
            let warm_next = a.build_next_turn(&first, reply, warmup).unwrap();
            assert_eq!(warm_next.max_output_tokens, 1);
            assert_eq!(body(&warm_next)[field], 1);
            assert_eq!(body(&warm_next)["messages"][1]["content"], "next");
            let profile = a.build_turn_at(1, None, Default::default()).unwrap();
            let other = b.build_turn_at(1, None, Default::default()).unwrap();
            assert_eq!(profile.max_output_tokens, 19);
            assert_eq!(body(&profile)[field], 19);
            assert_eq!(profile.x_correlation_id, "realization-a");
            assert_eq!(other.x_correlation_id, "realization-b");
            assert_eq!(profile.conversation_id, "canonical");
            let expected_a = if scope == MessagePatchScope::All {
                "[rid:012345abcdef]\n\nfirst"
            } else {
                "first"
            };
            let expected_b = if scope == MessagePatchScope::All {
                "[rid:fedcba543210]\n\nfirst"
            } else {
                "first"
            };
            assert_eq!(body(&profile)["messages"][0]["content"], expected_a);
            assert_eq!(body(&other)["messages"][0]["content"], expected_b);
            let fresh_source = self::source(scope, legacy);
            let fresh = fresh_source
                .session("canonical", Some("realization-a".into()))
                .unwrap();
            fresh.bind_session_value(key, b"012345abcdef").unwrap();
            assert!(!fresh.has_walking_state());
            let resumed = fresh.build_turn_at(1, None, Default::default()).unwrap();
            assert_eq!(body(&resumed), body(&profile));
            assert_eq!(resumed.x_correlation_id, profile.x_correlation_id);
            let retained = first.request_body.clone().unwrap();
            drop((
                first,
                warm_next,
                profile,
                other,
                resumed,
                fresh,
                fresh_source,
                a,
                b,
                source,
            ));
            let retained: serde_json::Value =
                serde_json::from_slice(&retained.to_wire().unwrap()).unwrap();
            assert_eq!(
                retained["messages"][0]["content"],
                "[rid:012345abcdef]\n\nfirst"
            );
        }
    }
}

#[test]
fn single_turn_source_input_exports_use_unpatched_authored_roots() {
    let source = source(MessagePatchScope::All, false);
    let exports = source.build_input_payloads().unwrap().unwrap();
    let single = exports
        .iter()
        .find(|session| session.session_id == "single")
        .unwrap();
    assert_eq!(single.payloads.len(), 1);
    let body: serde_json::Value = serde_json::from_slice(&single.payloads[0]).unwrap();
    assert_eq!(body["messages"][0]["content"], "first");
    assert_eq!(body["max_completion_tokens"], 19);
}

#[test]
fn late_scalar_failure_does_not_poison_native_pending_values() {
    let source = source(MessagePatchScope::WarmupOnly, false);
    let session = source.session("canonical", Some("late".into())).unwrap();
    session.build_turn_at(1, None, Default::default()).unwrap();
    for _ in 0..2 {
        assert!(
            session
                .bind_session_value(session_value_key(0).unwrap(), b"012345abcdef")
                .is_err()
        );
    }
    assert!(
        session
            .build_turn_at(
                1,
                None,
                TurnBuildOptions {
                    phase: aiperf_core::model::exchange::credit::CreditPhase::Warmup,
                    ..Default::default()
                }
            )
            .is_err()
    );
}

#[test]
fn identity_only_credits_refuse_untransported_bindings_without_walking() {
    let source = source(MessagePatchScope::All, false).with_deferred_turn_bodies(true);
    let session = source
        .session("canonical", Some("deferred".into()))
        .unwrap();
    let warmup = session
        .build_first_turn(
            None,
            TurnBuildOptions {
                phase: aiperf_core::model::exchange::credit::CreditPhase::Warmup,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(warmup.deferred_body);
    assert_eq!(
        warmup.credit_phase,
        aiperf_core::model::exchange::credit::CreditPhase::Warmup
    );
    assert!(!session.has_walking_state());
    assert!(
        session
            .build_first_turn(
                None,
                TurnBuildOptions {
                    output_token_limit: NonZeroU32::new(1),
                    ..Default::default()
                }
            )
            .is_err()
    );
    assert!(!session.has_walking_state());
    session
        .bind_session_value(session_value_key(0).unwrap(), b"012345abcdef")
        .unwrap();
    assert!(
        session
            .build_deferred_turn(0, None, Default::default())
            .is_err()
    );
    assert!(!session.has_walking_state());
    assert!(session.build_turn_at(1, None, Default::default()).is_ok());
}
