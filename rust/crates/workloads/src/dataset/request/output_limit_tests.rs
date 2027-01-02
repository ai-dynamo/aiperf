// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Invocation-only output limits bind the actual numeric slot, not scheduling hints.

use super::*;
use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem, RequestPlan};

fn source(max_tokens: Option<u32>, extra_body: Option<Map<String, Value>>) -> Dataset {
    let mut store = LayeredSegmentBuilder::new();
    let extra_body = extra_body.map(|extra| {
        store
            .intern_raw(serde_json::to_vec(&extra).unwrap())
            .unwrap()
    });
    let mut builder = ProgramBuilder::new();
    let mut conversation = Conversation::new("canonical");
    let mut prefix = None;
    let mut window = None;
    for text in ["first", "next"] {
        let handle = store
            .intern_raw(
                serde_json::to_vec(&serde_json::json!([
                    {"role":"user","content":text}
                ]))
                .unwrap(),
            )
            .unwrap();
        let root = builder
            .node(prefix, &[PromptItem::Transcript(handle)], 1, 0, &store)
            .unwrap();
        let window = *window.get_or_insert(crate::dataset::program_bindings::MessageWindow {
            root,
            first_turn: 0,
        });
        conversation.turns.push(Turn {
            message_program: Some(root),
            message_window: Some(window),
            input_tokens: Some(builder.arena().node(root).unwrap().counts.tokens),
            max_tokens,
            extra_body,
            ..Turn::default()
        });
        prefix = Some(root);
    }
    let published = store.freeze_with_programs(&mut builder).unwrap();
    Dataset::new(
        vec![conversation],
        published.store,
        published.programs,
        "sequential",
        ConversationContextMode::DeltasWithResponses,
    )
    .unwrap()
}

fn assert_extra_owned_cap_survives_invocation_limit(cap: u32) {
    for legacy in [false, true] {
        let field = if legacy {
            "max_tokens"
        } else {
            "max_completion_tokens"
        };
        for per_turn in [false, true] {
            for marked in [false, true] {
                let extra = Map::from_iter([(field.to_owned(), serde_json::json!(cap))]);
                let endpoint = EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &RegistryId::new("chat").unwrap(),
                        RawEndpointConfig {
                            use_legacy_max_tokens: legacy,
                            extra: (!per_turn).then_some(extra.clone()),
                            ..RawEndpointConfig::default()
                        },
                    )
                    .unwrap();
                let mut dataset = source(Some(19), per_turn.then_some(extra));
                dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
                let dataset = Arc::new(dataset);
                let mut session =
                    ConversationSession::new(Arc::clone(&dataset), SessionId::from("canonical"))
                        .unwrap();
                session.seek_to(1).unwrap();
                if marked {
                    session.bind_cache_bust(Some(
                        aiperf_core::model::exchange::cache_bust::CacheBustMarker {
                            target:
                                aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix,
                            text: "[rid:3af359325ea9]\n\n".into(),
                        },
                    ));
                }
                for (phase, limit) in [
                    (CreditPhase::Warmup, NonZeroU32::new(1)),
                    (CreditPhase::Profiling, None),
                    (CreditPhase::Warmup, NonZeroU32::new(1)),
                ] {
                    let request = session
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "model",
                            phase,
                            &Overrides::new(),
                            limit,
                        )
                        .unwrap();
                    let body: Value =
                        serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                    assert_eq!(
                        body[field], cap,
                        "legacy={legacy}, per_turn={per_turn}, marked={marked}, phase={phase:?}"
                    );
                    assert_eq!(request.max_tokens, Some(cap));
                    assert_eq!(body["messages"].as_array().unwrap().len(), 2);
                    let authored = session
                        .materialize_authored_input_prepared(endpoint.as_ref(), "model")
                        .unwrap();
                    let authored: Value =
                        serde_json::from_slice(&authored.to_wire().unwrap()).unwrap();
                    assert_eq!(authored[field], cap);
                    assert_eq!(dataset.conversations()[0].turns[1].max_tokens, Some(19));
                }
            }
        }
    }
}

#[test]
fn prepared_output_fields_follow_the_selected_dialect() {
    for (id, legacy, expected) in [
        ("chat", false, Some("max_completion_tokens")),
        ("chat", true, Some("max_tokens")),
        ("responses", false, Some("max_output_tokens")),
        ("messages", false, Some("max_tokens")),
        ("completions", false, Some("max_tokens")),
        ("kserve_chat", false, Some("max_completion_tokens")),
        ("kserve_chat", true, Some("max_tokens")),
        ("kserve_completions", false, Some("max_tokens")),
        ("chat_embeddings", false, Some("max_completion_tokens")),
        ("sglang_generate", false, None),
    ] {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new(id).unwrap(),
                RawEndpointConfig {
                    streaming: id == "sglang_generate",
                    use_legacy_max_tokens: legacy,
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        assert_eq!(
            endpoint.output_token_field(),
            expected,
            "{id}, legacy={legacy}"
        );
    }
}

#[test]
fn extra_owned_different_cap_survives_invocation_limit() {
    assert_extra_owned_cap_survives_invocation_limit(3);
}

#[test]
fn extra_owned_equal_cap_survives_invocation_limit() {
    assert_extra_owned_cap_survives_invocation_limit(19);
}

#[test]
fn extra_owned_caps_bind_across_declared_message_dialects() {
    for (id, field) in [
        ("responses", "max_output_tokens"),
        ("messages", "max_tokens"),
        ("kserve_chat", "max_completion_tokens"),
    ] {
        for cap in [3, 19] {
            for per_turn in [false, true] {
                let extra = Map::from_iter([(field.into(), serde_json::json!(cap))]);
                let endpoint = EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &RegistryId::new(id).unwrap(),
                        RawEndpointConfig {
                            extra: (!per_turn).then_some(extra.clone()),
                            ..RawEndpointConfig::default()
                        },
                    )
                    .unwrap();
                let mut store = LayeredSegmentBuilder::new();
                let messages = store
                    .intern_raw(
                        serde_json::to_vec(&serde_json::json!([
                            {"role":"user","content":"first"}, {"role":"user","content":"next"},
                        ]))
                        .unwrap(),
                    )
                    .unwrap();
                let extra_body = per_turn.then(|| {
                    store
                        .intern_raw(serde_json::to_vec(&extra).unwrap())
                        .unwrap()
                });
                let mut conversation = Conversation::new("canonical");
                conversation.turns.push(Turn {
                    raw_messages: Some(messages),
                    input_tokens: Some(2),
                    max_tokens: Some(19),
                    extra_body,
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
                dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
                let mut session =
                    ConversationSession::new(Arc::new(dataset), SessionId::from("canonical"))
                        .unwrap();
                session.seek_to(0).unwrap();
                for (phase, limit) in [
                    (CreditPhase::Warmup, NonZeroU32::new(1)),
                    (CreditPhase::Profiling, None),
                ] {
                    let request = session
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "model",
                            phase,
                            &Overrides::new(),
                            limit,
                        )
                        .unwrap();
                    let body: Value =
                        serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                    assert_eq!(
                        body[field], cap,
                        "{id}, cap={cap}, per_turn={per_turn}, phase={phase:?}"
                    );
                    assert_eq!(request.max_tokens, Some(cap));
                }
            }
        }
    }
}

#[test]
fn per_turn_extra_caps_override_endpoint_caps_without_typed_limits() {
    for typed_cap in [None, Some(19)] {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig {
                    extra: Some(Map::from_iter([(
                        "max_completion_tokens".into(),
                        serde_json::json!(19),
                    )])),
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut dataset = source(
            typed_cap,
            Some(Map::from_iter([(
                "max_completion_tokens".into(),
                serde_json::json!(3),
            )])),
        );
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let mut session =
            ConversationSession::new(Arc::new(dataset), SessionId::from("canonical")).unwrap();
        session.seek_to(1).unwrap();
        for conflict in [None, Some(3), Some(5)] {
            let mut overrides = Overrides::new();
            overrides.insert("temperature", serde_json::json!(0.5));
            if let Some(cap) = conflict {
                overrides.insert("max_completion_tokens", serde_json::json!(cap));
            }
            let request = session.materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "model",
                CreditPhase::Warmup,
                &overrides,
                NonZeroU32::new(1),
            );
            if conflict.is_some() {
                assert!(request.is_err());
            } else {
                let request = request.unwrap();
                let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                assert_eq!(body["max_completion_tokens"], 3);
                assert_eq!(body["temperature"], 0.5);
                assert_eq!(request.max_tokens, Some(3));
            }
        }
    }
}

#[test]
fn unrelated_cap_alias_does_not_authorize_a_missing_active_slot() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let mut dataset = source(
        None,
        Some(Map::from_iter([(
            "max_tokens".into(),
            serde_json::json!(3),
        )])),
    );
    dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("canonical")).unwrap();
    session.seek_to(0).unwrap();
    let request = session.materialize_prepared(
        &EndpointRequestMaterializer,
        endpoint.as_ref(),
        "model",
        CreditPhase::Warmup,
        &Overrides::new(),
        NonZeroU32::new(1),
    );
    assert!(
        matches!(&request, Err(DatasetError::Validation(message)) if message == "request has no surviving prepared numeric output slot"),
        "an inactive Chat alias must not authorize a missing active generation slot"
    );
}

#[test]
fn mixed_cap_fields_keep_wire_precedence_in_effective_metadata() {
    for legacy in [false, true] {
        let typed_field = if legacy {
            "max_tokens"
        } else {
            "max_completion_tokens"
        };
        let extra_field = if legacy {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig {
                    use_legacy_max_tokens: legacy,
                    extra: Some(Map::from_iter([(extra_field.into(), serde_json::json!(3))])),
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut dataset = source(Some(19), None);
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let mut session =
            ConversationSession::new(Arc::new(dataset), SessionId::from("canonical")).unwrap();
        session.seek_to(1).unwrap();
        for limit in [NonZeroU32::new(1), None] {
            let request = session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "model",
                    CreditPhase::Warmup,
                    &Overrides::new(),
                    limit,
                )
                .unwrap();
            let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
            let typed = limit.map_or(19, NonZeroU32::get);
            assert_eq!(body[typed_field], typed);
            assert_eq!(body[extra_field], 3);
            assert_eq!(request.max_tokens, Some(if legacy { 3 } else { typed }));
        }
    }
}

#[test]
fn numeric_limit_binds_wire_and_metadata_without_changing_authored_state() {
    for legacy in [false, true] {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig {
                    use_legacy_max_tokens: legacy,
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut dataset = source(Some(19), None);
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let dataset = Arc::new(dataset);
        let mut session =
            ConversationSession::new(Arc::clone(&dataset), SessionId::from("canonical")).unwrap();
        session.seek_to(1).unwrap();
        let programs = session.view.request_programs().unwrap();
        let RequestPlan::Program { spec, .. } =
            programs.profile(session.resident_position, 1).unwrap().plan
        else {
            panic!("expected program")
        };
        let envelope = Arc::clone(programs.envelope(spec).unwrap());
        let field = if legacy {
            "max_tokens"
        } else {
            "max_completion_tokens"
        };
        for (phase, limit, expected) in [
            (CreditPhase::Warmup, NonZeroU32::new(1), 1),
            (CreditPhase::Warmup, None, 19),
            (CreditPhase::Profiling, None, 19),
            (CreditPhase::Warmup, NonZeroU32::new(1), 1),
        ] {
            let request = session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "model",
                    phase,
                    &Overrides::new(),
                    limit,
                )
                .unwrap();
            assert!(matches!(request.body, RequestBody::Views(_)));
            assert_eq!(request.max_tokens, Some(expected));
            let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
            assert_eq!(body[field], expected);
            assert_eq!(body["messages"].as_array().unwrap().len(), 2);
            assert_eq!(request.input_tokens, Some(2));
            let authored = session
                .materialize_authored_input_prepared(endpoint.as_ref(), "model")
                .unwrap();
            let authored: Value = serde_json::from_slice(&authored.to_wire().unwrap()).unwrap();
            assert_eq!(authored[field], 19);
            assert_eq!(dataset.conversations()[0].turns[1].max_tokens, Some(19));
            assert!(Arc::ptr_eq(&envelope, programs.envelope(spec).unwrap()));
        }
    }
}

#[test]
fn ordinary_marker_preserves_prepared_numeric_slots_and_unmarked_exports() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let mut dataset = source(Some(19), None);
    dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("canonical")).unwrap();
    session.seek_to(1).unwrap();
    let marker = aiperf_core::model::exchange::cache_bust::CacheBustMarker {
        target: aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix,
        text: "[rid:3af359325ea9]\n\n".into(),
    };
    session.bind_cache_bust(Some(marker.clone()));
    let request = session
        .materialize_prepared(
            &EndpointRequestMaterializer,
            endpoint.as_ref(),
            "model",
            CreditPhase::Profiling,
            &Overrides::new(),
            NonZeroU32::new(1),
        )
        .unwrap();
    let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
    assert_eq!(body["max_completion_tokens"], 1);
    assert_eq!(request.max_tokens, Some(1));
    assert_eq!(
        body["messages"],
        serde_json::json!([
            {"role":"user","content":format!("{}first", marker.text)},
            {"role":"user","content":"next"}
        ])
    );
    let authored = session
        .materialize_authored_input_prepared(endpoint.as_ref(), "model")
        .unwrap();
    let authored: Value = serde_json::from_slice(&authored.to_wire().unwrap()).unwrap();
    assert_eq!(authored["max_completion_tokens"], 19);
    assert_eq!(authored["messages"][0]["content"], "first");
}

#[test]
fn marked_source_snapshots_keep_the_complete_selected_window() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    for mode in [
        ConversationContextMode::DeltasWithResponses,
        ConversationContextMode::MessageArrayWithResponses,
    ] {
        let authored = source(Some(19), None);
        let mut dataset = Dataset::new(
            authored.conversations().to_vec(),
            authored.segments().clone(),
            authored.programs().clone(),
            "sequential",
            mode,
        )
        .unwrap();
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let mut session =
            ConversationSession::new(Arc::new(dataset), SessionId::from("canonical")).unwrap();
        session.seek_to(1).unwrap();
        let marker = aiperf_core::model::exchange::cache_bust::CacheBustMarker {
            target: aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnSuffix,
            text: "\n\n[rid:3af359325ea9]".into(),
        };
        session.bind_cache_bust(Some(marker.clone()));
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
        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert_eq!(
            body["messages"],
            serde_json::json!([
                {"role":"user","content":format!("first{}", marker.text)},
                {"role":"user","content":"next"}
            ]),
            "{mode:?}"
        );
    }
}

#[test]
fn marked_non_extending_source_roots_use_only_the_current_complete_request() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let mut store = LayeredSegmentBuilder::new();
    let mut builder = ProgramBuilder::new();
    let mut conversation = Conversation::new("branched-window");
    let mut window: Option<crate::dataset::program_bindings::MessageWindow> = None;
    for text in ["root", "discarded", "selected"] {
        let handle = store
            .intern_raw(
                serde_json::to_vec(&serde_json::json!([
                    {"role":"user","content":text}
                ]))
                .unwrap(),
            )
            .unwrap();
        let root = builder
            .node(
                window.map(|window| window.root),
                &[PromptItem::Transcript(handle)],
                1,
                0,
                &store,
            )
            .unwrap();
        let window = *window.get_or_insert(crate::dataset::program_bindings::MessageWindow {
            root,
            first_turn: 0,
        });
        conversation.turns.push(Turn {
            message_program: Some(root),
            message_window: Some(window),
            input_tokens: Some(builder.arena().node(root).unwrap().counts.tokens),
            max_tokens: Some(19),
            ..Default::default()
        });
    }
    let published = store.freeze_with_programs(&mut builder).unwrap();
    for mode in [
        ConversationContextMode::DeltasWithResponses,
        ConversationContextMode::MessageArrayWithResponses,
    ] {
        let mut dataset = Dataset::new(
            vec![conversation.clone()],
            published.store.clone(),
            published.programs.clone(),
            "sequential",
            mode,
        )
        .unwrap();
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let mut session =
            ConversationSession::new(Arc::new(dataset), SessionId::from("branched-window"))
                .unwrap();
        session.seek_to(2).unwrap();
        session.bind_cache_bust(Some(
            aiperf_core::model::exchange::cache_bust::CacheBustMarker {
                target: aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix,
                text: "[rid:3af359325ea9]\n\n".into(),
            },
        ));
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
        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        assert_eq!(
            body["messages"],
            serde_json::json!([
                {"role":"user","content":"[rid:3af359325ea9]\n\nroot"},
                {"role":"user","content":"selected"}
            ]),
            "{mode:?}"
        );
    }
}

/// A turn that authors no cap sends none, but an invocation limit (the agentic
/// one-token primer) still caps it through the dialect's active generation
/// field, as the oracle's `max_tokens_override` does. The shared envelope and
/// the authored turn stay uncapped.
#[test]
fn numeric_limit_caps_a_turn_that_authored_no_limit() {
    for legacy in [false, true] {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig {
                    use_legacy_max_tokens: legacy,
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let (field, other) = if legacy {
            ("max_tokens", "max_completion_tokens")
        } else {
            ("max_completion_tokens", "max_tokens")
        };
        let mut dataset = source(None, None);
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let dataset = Arc::new(dataset);
        let mut session =
            ConversationSession::new(Arc::clone(&dataset), SessionId::from("canonical")).unwrap();
        session.seek_to(1).unwrap();
        for (phase, limit) in [
            (CreditPhase::Warmup, NonZeroU32::new(1)),
            (CreditPhase::Profiling, None),
            (CreditPhase::Warmup, NonZeroU32::new(1)),
            (CreditPhase::Warmup, None),
        ] {
            let request = session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "model",
                    phase,
                    &Overrides::new(),
                    limit,
                )
                .unwrap();
            let expected = limit.map(NonZeroU32::get);
            assert_eq!(request.max_tokens, expected, "{phase:?} {limit:?}");
            let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
            assert_eq!(
                body.get(field).and_then(Value::as_u64),
                expected.map(u64::from),
                "{phase:?} {limit:?}: {body}"
            );
            assert!(body.get(other).is_none(), "{body}");
            assert!(body.get("max_output_tokens").is_none(), "{body}");
            assert_eq!(body["messages"].as_array().unwrap().len(), 2);
        }
        let authored = session
            .materialize_authored_input_prepared(endpoint.as_ref(), "model")
            .unwrap();
        let authored: Value = serde_json::from_slice(&authored.to_wire().unwrap()).unwrap();
        assert!(authored.get(field).is_none(), "{authored}");
        assert_eq!(dataset.conversations()[0].turns[1].max_tokens, None);
    }
}

#[test]
fn numeric_limit_rejects_unprepared_and_overridden_slots() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    for (max_tokens, lower, conflict) in [
        (None, false, false),
        (None, true, true),
        (Some(19), false, false),
        (Some(19), true, true),
    ] {
        let mut dataset = source(max_tokens, None);
        if lower {
            dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        }
        let mut session =
            ConversationSession::new(Arc::new(dataset), SessionId::from("canonical")).unwrap();
        session.seek_to(0).unwrap();
        let mut overrides = Overrides::new();
        if conflict {
            overrides.insert("max_completion_tokens", serde_json::json!(3));
        }
        assert!(
            session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "model",
                    CreditPhase::Warmup,
                    &overrides,
                    NonZeroU32::new(1),
                )
                .is_err()
        );
    }
}

#[test]
fn source_authored_export_without_retained_binding_fails_instead_of_emitting_empty_prompt() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let mut dataset = source(Some(19), None).without_authored_input_programs();
    dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("canonical")).unwrap();
    session.seek_to(0).unwrap();
    assert!(
        session
            .materialize_authored_input_prepared(endpoint.as_ref(), "model")
            .is_err()
    );
}

/// One recorded-array turn, lowered for `endpoint`, positioned to dispatch.
fn lowered_raw_turn(
    endpoint: &dyn PreparedEndpoint,
    max_tokens: Option<u32>,
) -> ConversationSession {
    let mut store = LayeredSegmentBuilder::new();
    let messages = store
        .intern_raw(
            serde_json::to_vec(&serde_json::json!([
                {"role":"user","content":"first"}, {"role":"user","content":"next"},
            ]))
            .unwrap(),
        )
        .unwrap();
    let mut conversation = Conversation::new("canonical");
    conversation.turns.push(Turn {
        raw_messages: Some(messages),
        input_tokens: Some(2),
        max_tokens,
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
    dataset.lower_programs(endpoint, "model").unwrap();
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("canonical")).unwrap();
    session.seek_to(0).unwrap();
    session
}

/// Messages requires `max_tokens` and defaults an uncapped turn to 1024, as
/// the oracle does. That default occupies the numeric output slot, so the
/// agentic one-token primer binds 1 (the oracle's `max_tokens_override`),
/// profiling keeps 1024, an authored cap is honoured, and a conflicting
/// dispatch override is still refused.
#[test]
fn messages_default_cap_yields_to_the_primer_limit() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("messages").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    for (authored, profiling_cap) in [(None, 1024), (Some(19), 19)] {
        let mut session = lowered_raw_turn(endpoint.as_ref(), authored);
        for marked in [false, true] {
            if marked {
                session.bind_cache_bust(Some(aiperf_core::model::exchange::cache_bust::CacheBustMarker {
                    target: aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix,
                    text: "[rid:3af359325ea9]\n\n".into(),
                }));
            }
            for (phase, limit, expected) in [
                (CreditPhase::Warmup, NonZeroU32::new(1), 1),
                (CreditPhase::Profiling, None, profiling_cap),
                (CreditPhase::Warmup, NonZeroU32::new(1), 1),
            ] {
                let request = session
                    .materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        "model",
                        phase,
                        &Overrides::new(),
                        limit,
                    )
                    .unwrap();
                let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                let context = format!("authored={authored:?} marked={marked} {phase:?}: {body}");
                assert_eq!(body["max_tokens"], expected, "{context}");
                assert_eq!(request.max_tokens, Some(expected), "{context}");
                assert!(body.get("max_completion_tokens").is_none(), "{context}");
            }
        }
        let mut overrides = Overrides::new();
        overrides.insert("max_tokens", serde_json::json!(3));
        assert!(
            session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "model",
                    CreditPhase::Warmup,
                    &overrides,
                    NonZeroU32::new(1),
                )
                .is_err(),
            "authored={authored:?}: a conflicting override must fail closed"
        );
    }
}

/// Responses sends no default `max_output_tokens`, so an uncapped primer adds
/// the field through the uncapped fallback and profiling stays uncapped.
#[test]
fn responses_uncapped_turn_takes_the_primer_limit() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("responses").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let session = lowered_raw_turn(endpoint.as_ref(), None);
    for (phase, limit) in [
        (CreditPhase::Warmup, NonZeroU32::new(1)),
        (CreditPhase::Profiling, None),
    ] {
        let request = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "model",
                phase,
                &Overrides::new(),
                limit,
            )
            .unwrap();
        let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
        let expected = limit.map(NonZeroU32::get);
        assert_eq!(
            body.get("max_output_tokens").and_then(Value::as_u64),
            expected.map(u64::from),
            "{phase:?}: {body}"
        );
        assert_eq!(request.max_tokens, expected);
    }
}
