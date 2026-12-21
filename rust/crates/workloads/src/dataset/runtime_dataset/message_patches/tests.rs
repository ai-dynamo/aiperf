// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Recorded scalar bindings across snapshot, window selection, and body ownership.

use std::sync::Arc;

use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::body_plan::RequestBody;
use aiperf_core::segment_store::program::{ProgramBuilder, ProgramCursor, PromptItem};
use bytes::Bytes;
use serde_json::{Value, json};

use crate::dataset::model::{Conversation, ConversationContextMode, SessionId, Turn};
use crate::dataset::program_bindings::{
    MessagePatchScope, MessageTextPatch, MessageTextTarget, MessageWindow, SessionTextValue,
    TextEdge, session_value_key,
};
use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};
use crate::dataset::runtime_dataset::Dataset;
use crate::dataset::snapshot::PreparedDatasetSnapshot;

fn source(edge: TextEdge, scope: MessagePatchScope, dynamic: bool) -> Dataset {
    let mut store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let before = store
        .intern_raw(serde_json::to_vec("[rid:\"\\\n").unwrap())
        .unwrap();
    let after = store
        .intern_raw(serde_json::to_vec("]\n\n").unwrap())
        .unwrap();
    let mut conversation = Conversation::new("canonical");
    let mut previous = None;
    let mut patch = None;
    let mut window = None;
    for (index, content) in ["first 🦀\n\"quoted\"", "recorded", ""]
        .into_iter()
        .enumerate()
    {
        let fragment = store
            .intern_raw(
                serde_json::to_vec(&json!([{
                    "role": if index == 1 { "assistant" } else { "user" }, "content": content
                }]))
                .unwrap(),
            )
            .unwrap();
        let root = programs
            .node(
                if index == 1 { previous } else { None },
                &[PromptItem::Transcript(fragment)],
                1,
                0,
                &store,
            )
            .unwrap();
        if index != 1 {
            window = Some(MessageWindow {
                root,
                first_turn: index,
            });
            patch = Some(MessageTextPatch {
                target: MessageTextTarget {
                    node: root,
                    item: 0,
                    message: 0,
                },
                edge,
                before: Some(before),
                after: Some(after),
                value: dynamic.then(|| SessionTextValue {
                    key: session_value_key(0).unwrap(),
                    width: 12,
                }),
                scope,
            });
        }
        conversation.turns.push(Turn {
            message_program: Some(root),
            message_window: window,
            message_patch: patch,
            input_tokens: Some(programs.arena().node(root).unwrap().counts.tokens),
            max_tokens: Some(19),
            ..Turn::default()
        });
        previous = Some(root);
    }
    let published = store.freeze_with_programs(&mut programs).unwrap();
    Dataset::new(
        vec![conversation],
        published.store,
        published.programs,
        "sequential",
        ConversationContextMode::DeltasWithResponses,
    )
    .unwrap()
}

fn contents(body: &[u8]) -> Vec<String> {
    let body: Value = serde_json::from_slice(body).unwrap();
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| message["content"].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn scalar_programs_preserve_phase_windows_authored_exports_and_body_lifetimes() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    for edge in [TextEdge::Prefix, TextEdge::Suffix] {
        for scope in [MessagePatchScope::All, MessagePatchScope::WarmupOnly] {
            for dynamic in [false, true] {
                let source = source(edge, scope, dynamic);
                let archive = PreparedDatasetSnapshot::from_dataset(&source)
                    .unwrap()
                    .encode()
                    .unwrap();
                drop(source);
                let mut dataset = PreparedDatasetSnapshot::decode(&archive)
                    .unwrap()
                    .restore()
                    .unwrap();
                dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
                let dataset = Arc::new(dataset);
                let mut bodies = Vec::new();
                for value in [b"012345abcdef", b"fedcba543210"] {
                    let mut session = ConversationSession::new(
                        Arc::clone(&dataset),
                        SessionId::from("canonical"),
                    )
                    .unwrap();
                    assert!(!session.should_capture_response());
                    if dynamic {
                        session
                            .bind_session_value(
                                session_value_key(0).unwrap(),
                                Bytes::copy_from_slice(value),
                            )
                            .unwrap();
                    }
                    for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
                        for index in [2, 1, 0] {
                            session.seek_to(index).unwrap();
                            if dynamic {
                                session
                                    .bind_session_value(
                                        session_value_key(0).unwrap(),
                                        Bytes::copy_from_slice(value),
                                    )
                                    .unwrap();
                                assert!(
                                    session
                                        .bind_session_value(
                                            session_value_key(0).unwrap(),
                                            Bytes::from_static(b"aaaaaaaaaaaa")
                                        )
                                        .is_err()
                                );
                            }
                            let request = session
                                .materialize_prepared(
                                    &EndpointRequestMaterializer,
                                    endpoint.as_ref(),
                                    "model",
                                    phase,
                                    &Overrides::new(),
                                    None,
                                )
                                .unwrap();
                            assert!(matches!(request.body, RequestBody::Views(_)));
                            assert_eq!(request.input_tokens, Some(if index == 1 { 2 } else { 1 }));
                            let original = if index == 2 {
                                ""
                            } else {
                                "first 🦀\n\"quoted\""
                            };
                            let insertion = format!(
                                "[rid:\"\\\n{}]\n\n",
                                if dynamic {
                                    std::str::from_utf8(value).unwrap()
                                } else {
                                    ""
                                }
                            );
                            let patched =
                                scope == MessagePatchScope::All || phase == CreditPhase::Warmup;
                            let expected = if !patched {
                                original.to_owned()
                            } else if edge == TextEdge::Prefix {
                                format!("{insertion}{original}")
                            } else {
                                format!("{original}{insertion}")
                            };
                            let body_contents = contents(&request.body.to_wire().unwrap());
                            assert_eq!(body_contents[0], expected);
                            if index == 1 {
                                assert_eq!(body_contents[1], "recorded");
                            }
                            let programs = dataset.request_programs.as_ref().unwrap();
                            let authored = programs
                                .materialize(
                                    0,
                                    index,
                                    dataset.segments().as_ref(),
                                    &mut ProgramCursor::default(),
                                )
                                .unwrap()
                                .unwrap();
                            assert_eq!(contents(&authored)[0], original);
                            bodies.push(request.body);
                        }
                    }
                }
                drop(dataset);
                for body in bodies {
                    assert!(serde_json::from_slice::<Value>(&body.to_wire().unwrap()).is_ok());
                }
            }
        }
    }
}

fn parts_source(
    content: Value,
    target: usize,
    edge: TextEdge,
    scope: MessagePatchScope,
    layout: Option<(&str, &str, bool)>,
) -> Dataset {
    let mut store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let mut messages = vec![
        json!({"role":"system","content":"system"}),
        json!({"role":"user","content":"user"}),
    ];
    messages[target]["content"] = content;
    let fragment = store
        .intern_raw(serde_json::to_vec(&messages).unwrap())
        .unwrap();
    let root = programs
        .node(None, &[PromptItem::Transcript(fragment)], 5, 0, &store)
        .unwrap();
    let patch = layout.map(|(before, after, dynamic)| MessageTextPatch {
        target: MessageTextTarget {
            node: root,
            item: 0,
            message: target as u32,
        },
        edge,
        before: Some(
            store
                .intern_raw(serde_json::to_vec(before).unwrap())
                .unwrap(),
        ),
        after: Some(
            store
                .intern_raw(serde_json::to_vec(after).unwrap())
                .unwrap(),
        ),
        value: dynamic.then(|| SessionTextValue {
            key: session_value_key(0).unwrap(),
            width: 12,
        }),
        scope,
    });
    let mut conversation = Conversation::new("canonical");
    conversation.turns.push(Turn {
        message_program: Some(root),
        message_window: Some(MessageWindow {
            root,
            first_turn: 0,
        }),
        message_patch: patch,
        input_tokens: Some(5),
        max_tokens: Some(19),
        ..Turn::default()
    });
    let published = store.freeze_with_programs(&mut programs).unwrap();
    Dataset::new(
        vec![conversation],
        published.store,
        published.programs,
        "sequential",
        ConversationContextMode::DeltasWithResponses,
    )
    .unwrap()
}

#[test]
fn parts_programs_preserve_media_and_insert_separate_edge_markers_for_all_layouts() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let layouts = [
        ("none", 1, TextEdge::Prefix, MessagePatchScope::All, None),
        (
            "system_prefix",
            0,
            TextEdge::Prefix,
            MessagePatchScope::All,
            Some(("[rid:", "]\n\n", true)),
        ),
        (
            "system_suffix",
            0,
            TextEdge::Suffix,
            MessagePatchScope::All,
            Some(("\n\n[rid:", "]", true)),
        ),
        (
            "first_turn_prefix",
            1,
            TextEdge::Prefix,
            MessagePatchScope::All,
            Some(("[rid:", "]\n\n", true)),
        ),
        (
            "first_turn_suffix",
            1,
            TextEdge::Suffix,
            MessagePatchScope::All,
            Some(("\n\n[rid:", "]", true)),
        ),
        (
            "warmup_isolation_system",
            0,
            TextEdge::Prefix,
            MessagePatchScope::WarmupOnly,
            Some(("[warmup]\n\n", "", false)),
        ),
        (
            "warmup_isolation_first_turn",
            1,
            TextEdge::Prefix,
            MessagePatchScope::WarmupOnly,
            Some(("[warmup]\n\n", "", false)),
        ),
    ];
    let image = json!({"type":"image_url","image_url":{"url":"https://example.invalid/fixture.png?x=\\\"🦀","detail":"high","text":"nested decoy [rid:000000000000]"}});
    for parts in [
        json!([]),
        json!([image.clone()]),
        json!([{"type":"text","text":"opening user 🦀\\\"\n[rid:000000000000]"}, image.clone()]),
        json!([image.clone(), {"type":"text","text":"first direct text"}, {"type":"text","text":"second direct text","extra":{"text":"nested decoy"}}]),
    ] {
        for (name, target, edge, scope, layout) in layouts {
            let source = parts_source(parts.clone(), target, edge, scope, layout);
            let original = source.conversations()[0].turns[0].message_program.unwrap();
            let archive = PreparedDatasetSnapshot::from_dataset(&source)
                .unwrap()
                .encode()
                .unwrap();
            drop(source);
            let mut dataset = PreparedDatasetSnapshot::decode(&archive)
                .unwrap()
                .restore()
                .unwrap();
            dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
            let dataset = Arc::new(dataset);
            let mut bodies = Vec::new();
            for hex in [b"012345abcdef", b"fedcba543210"] {
                let mut session =
                    ConversationSession::new(Arc::clone(&dataset), SessionId::from("canonical"))
                        .unwrap();
                if layout.is_some_and(|(_, _, dynamic)| dynamic) {
                    session
                        .bind_session_value(
                            session_value_key(0).unwrap(),
                            Bytes::copy_from_slice(hex),
                        )
                        .unwrap();
                }
                for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
                    session.seek_to(0).unwrap();
                    let request = session
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "model",
                            phase,
                            &Overrides::new(),
                            None,
                        )
                        .unwrap();
                    assert!(matches!(request.body, RequestBody::Views(_)), "{name}");
                    assert_eq!(request.input_tokens, Some(5));
                    let wire = request.body.to_wire().unwrap();
                    let body: Value = serde_json::from_slice(&wire).unwrap();
                    let mut expected = parts.as_array().unwrap().clone();
                    if let Some((_, _, dynamic)) = layout
                        && (scope == MessagePatchScope::All || phase == CreditPhase::Warmup)
                    {
                        let marker = if dynamic {
                            format!("[rid:{}]", std::str::from_utf8(hex).unwrap())
                        } else {
                            "[warmup]".to_owned()
                        };
                        let part = json!({"type":"text","text":marker});
                        if edge == TextEdge::Prefix {
                            expected.insert(0, part);
                        } else {
                            expected.push(part);
                        }
                    }
                    assert_eq!(
                        body["messages"][target]["content"],
                        json!(expected),
                        "{name} {phase:?}"
                    );
                    assert_eq!(
                        body["messages"][1 - target]["content"],
                        if target == 0 { "user" } else { "system" }
                    );
                    // The complete serialized original parts remain contiguous,
                    // including image URL, escaping, lookalikes and nested fields.
                    let encoded = serde_json::to_vec(&parts).unwrap();
                    let original_parts = &encoded[1..encoded.len() - 1];
                    assert!(
                        original_parts.is_empty()
                            || wire
                                .windows(original_parts.len())
                                .any(|window| window == original_parts)
                    );
                    bodies.push(request.body);
                }
            }
            let authored = dataset
                .request_programs
                .as_ref()
                .unwrap()
                .materialize(
                    0,
                    0,
                    dataset.segments().as_ref(),
                    &mut ProgramCursor::default(),
                )
                .unwrap()
                .unwrap();
            let authored: Value = serde_json::from_slice(&authored).unwrap();
            assert_eq!(authored["messages"][target]["content"], parts);
            assert_eq!(
                dataset.conversations()[0].turns[0].message_program,
                Some(original)
            );
            drop(dataset);
            for body in bodies {
                assert!(serde_json::from_slice::<Value>(&body.to_wire().unwrap()).is_ok());
            }
        }
    }
}

#[test]
fn parts_marker_literals_are_trimmed_before_json_escaping() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    for dynamic in [false, true] {
        for edge in [TextEdge::Prefix, TextEdge::Suffix] {
            let mut dataset = parts_source(
                json!([]),
                1,
                edge,
                MessagePatchScope::All,
                Some((" \n[rid:\"\\\n", "]\n\t ", dynamic)),
            );
            dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
            let mut session =
                ConversationSession::new(Arc::new(dataset), SessionId::from("canonical")).unwrap();
            if dynamic {
                session
                    .bind_session_value(
                        session_value_key(0).unwrap(),
                        Bytes::from_static(b"012345abcdef"),
                    )
                    .unwrap();
            }
            session.seek_to(0).unwrap();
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
            assert!(matches!(request.body, RequestBody::Views(_)));
            let body: Value = serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
            let marker = format!("[rid:\"\\\n{}]", if dynamic { "012345abcdef" } else { "" });
            assert_eq!(
                body["messages"][1]["content"],
                json!([{"type":"text","text":marker}])
            );
        }
    }
}

#[test]
fn parts_session_values_are_required_before_views_emission() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let mut dataset = parts_source(
        json!([{"type":"image_url","image_url":{"url":"https://example.invalid/fixture.png"}}]),
        1,
        TextEdge::Prefix,
        MessagePatchScope::All,
        Some(("[rid:", "]\n\n", true)),
    );
    dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("canonical")).unwrap();
    session.seek_to(0).unwrap();
    let error = session
        .materialize_prepared(
            &EndpointRequestMaterializer,
            endpoint.as_ref(),
            "model",
            CreditPhase::Profiling,
            &Overrides::new(),
            None,
        )
        .err()
        .unwrap();
    assert!(matches!(
        error,
        crate::dataset::error::DatasetError::Validation(ref message)
            if message == "missing live tool-call replacement"
    ));
}

#[test]
fn parts_carriers_reject_nonstring_nonarray_content_during_dataset_validation() {
    for content in [Value::Null, json!(17), json!({"text":"decoy"})] {
        let source = parts_source(
            json!([]),
            1,
            TextEdge::Prefix,
            MessagePatchScope::All,
            Some(("[rid:", "]\n\n", true)),
        );
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let fragment = store
            .intern_raw(serde_json::to_vec(&json!([{"role":"user","content":content}])).unwrap())
            .unwrap();
        let root = programs
            .node(None, &[PromptItem::Transcript(fragment)], 1, 0, &store)
            .unwrap();
        let mut conversation = source.conversations()[0].clone();
        let patch = conversation.turns[0].message_patch.as_mut().unwrap();
        patch.target = MessageTextTarget {
            node: root,
            item: 0,
            message: 0,
        };
        patch.before = None;
        patch.after = None;
        conversation.turns[0].message_program = Some(root);
        conversation.turns[0].message_window = Some(MessageWindow {
            root,
            first_turn: 0,
        });
        conversation.turns[0].input_tokens = Some(1);
        let published = store.freeze_with_programs(&mut programs).unwrap();
        let error = Dataset::new(
            vec![conversation],
            published.store,
            published.programs,
            "sequential",
            ConversationContextMode::DeltasWithResponses,
        )
        .err()
        .unwrap();
        assert!(
            error
                .to_string()
                .contains("string content or a parts array")
        );
    }
}

#[test]
fn intrinsic_layouts_reject_unreachable_missing_and_duplicate_carriers() {
    for change in 0..3 {
        let original = source(TextEdge::Prefix, MessagePatchScope::All, true);
        let mut conversations = original.conversations().to_vec();
        let turns = &mut conversations[0].turns;
        match change {
            0 => turns[0].message_patch = turns[2].message_patch,
            1 => turns[1].message_patch = None,
            _ => {
                let mut patch = turns[1].message_patch.unwrap();
                patch.target.node = turns[1].message_program.unwrap();
                turns[1].message_patch = Some(patch);
            }
        }
        assert!(
            Dataset::new(
                conversations,
                Arc::clone(original.segments()),
                Arc::clone(original.programs()),
                "sequential",
                ConversationContextMode::DeltasWithResponses
            )
            .is_err()
        );
    }
}

#[test]
fn scalar_bindings_fail_closed_when_missing_invalid_undeclared_or_late() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let mut dataset = source(TextEdge::Prefix, MessagePatchScope::All, true);
    dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
    let mut session =
        ConversationSession::new(Arc::new(dataset), SessionId::from("canonical")).unwrap();
    assert!(
        session
            .bind_session_value(
                session_value_key(1).unwrap(),
                Bytes::from_static(b"012345abcdef")
            )
            .is_err()
    );
    for value in [b"012345abcde\"".as_slice(), b"012345ABCDEf", b"abc"] {
        assert!(
            session
                .bind_session_value(session_value_key(0).unwrap(), Bytes::copy_from_slice(value))
                .is_err()
        );
    }
    session.seek_to(1).unwrap();
    assert!(
        session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .is_err()
    );
    assert!(
        session
            .bind_session_value(
                session_value_key(0).unwrap(),
                Bytes::from_static(b"012345abcdef")
            )
            .is_err()
    );
}
