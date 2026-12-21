// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint-owned compilation preserves actual bytes and dispatch-dependent templates.

use aiperf_core::endpoints::models::{Media, Turn};
use aiperf_core::endpoints::registry::{PreparedBodyCompilation, RetainedInputAudio};
use aiperf_core::endpoints::{
    EndpointRegistry, PreparedRequest, RawEndpointConfig, ShapeLowerer, TurnMessageLowerer,
};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::segment_store::body_plan::{BodyPlan, FieldValue};
use bytes::Bytes;
use serde_json::{Value, json};

#[test]
fn nim_embeddings_compilation_preserves_flat_image_evidence() {
    // Real 64x64 PNG retained from the native media fixture.
    const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAeklEQVR4nO3PUQkAIBTAwBfFKEYzuiH8OITBAtzmrP11wwUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWPHYB+9kA0+ZJiP0AAAAASUVORK5CYII=";
    const URL: &str = "https://example.test/image.png";
    let text_uri = format!("example {PNG}");
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint = registry
        .prepare(
            &RegistryId::new("nim_embeddings").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    for (texts, images, expected) in [
        (vec![], vec![PNG, PNG], 2),
        (vec!["alpha", "beta"], vec![PNG, PNG], 2),
        (vec![], vec![URL, URL], 2),
        (vec!["alpha", "beta"], vec![PNG, URL], 2),
        (vec![text_uri.as_str(), PNG], vec![], 0),
        (vec!["ordinary text", "text data:image/png"], vec![], 0),
        (
            vec![
                "data:image/png;base64,",
                "prose data:image/png;base64,QQ== trailing",
            ],
            vec![],
            0,
        ),
    ] {
        let turns = [Turn {
            texts: vec![Media::new(
                texts.into_iter().map(str::to_owned).collect::<Vec<_>>(),
            )],
            images: vec![Media::new(
                images.into_iter().map(str::to_owned).collect::<Vec<_>>(),
            )],
            ..Turn::default()
        }];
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
        let body: Value = serde_json::from_slice(
            &endpoint
                .format_payload(&request)
                .unwrap()
                .materialize_standalone()
                .unwrap(),
        )
        .unwrap();
        let extracted = endpoint.extract_payload_inputs(&body);
        assert!(
            !extracted.owns_image_count,
            "flattened wire alone is ambiguous"
        );
        assert_eq!(json!(extracted.texts), body["input"]);
        assert_eq!(
            endpoint
                .compile_body_program(&request)
                .unwrap()
                .image_count(endpoint.as_ref()),
            Some(expected)
        );
    }
    for body in [
        json!({}),
        json!({"input":"text"}),
        json!({"input":["data:image/png;base64,QQ==", 1]}),
    ] {
        assert!(!endpoint.extract_payload_inputs(&body).owns_image_count);
    }
    let turns = [Turn {
        texts: vec![Media::new(vec!["one text".into()])],
        images: vec![Media::new(vec![
            "data:image/png;base64,QQ==".into(),
            "data:image/png;base64,Qg==".into(),
        ])],
        ..Turn::default()
    }];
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
            .format_payload(&request)
            .unwrap_err()
            .to_string()
            .contains("same length")
    );
}

#[test]
fn nim_embeddings_input_extras_invalidate_typed_image_evidence() {
    let registry = EndpointRegistry::builtin().unwrap();
    for replacement in [
        json!({"input":["replacement"]}),
        json!({"input":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.test/image.png"}}]}]}),
    ] {
        for endpoint_override in [false, true] {
            let endpoint = registry
                .prepare(
                    &RegistryId::new("nim_embeddings").unwrap(),
                    RawEndpointConfig {
                        extra: endpoint_override.then(|| replacement.as_object().unwrap().clone()),
                        ..RawEndpointConfig::default()
                    },
                )
                .unwrap();
            let turns = [Turn {
                images: vec![Media::new(vec!["https://example.test/image.png".into()])],
                extra_body: (!endpoint_override).then(|| replacement.as_object().unwrap().clone()),
                ..Turn::default()
            }];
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
            let compiled = endpoint.compile_body_program(&request).unwrap();
            assert_eq!(compiled.image_count(endpoint.as_ref()), None);
            let PreparedBodyCompilation::Envelope { body, .. } = compiled else {
                panic!("NIM envelope")
            };
            let value: Value =
                serde_json::from_slice(&body.materialize_standalone().unwrap()).unwrap();
            assert_eq!(value["input"], replacement["input"]);
        }
    }
}

#[test]
fn responses_audio_evidence_belongs_to_exact_compiled_reserved_wires() {
    use aiperf_core::endpoints::registry::RetainedInputAudio;
    let registry = EndpointRegistry::builtin().unwrap();
    let clip =
        |data: &str| json!({"type":"input_audio","input_audio":{"data":data,"format":"wav"}});
    let ordinary = |kind: &str, data: Option<&str>| {
        let mut parts = vec![json!({"type":kind,"text":"kept"})];
        if let Some(data) = data {
            parts.push(clip(data));
        }
        json!({"role":"user","content":parts})
    };
    let dropped = json!({"type":"reasoning","content":[clip("not-decoded-dropped-B")]});
    for (items, expected) in [
        (
            vec![ordinary("input_text", Some("QQ=="))],
            RetainedInputAudio::Single("QQ==".into()),
        ),
        (
            vec![ordinary("text", Some("QQ=="))],
            RetainedInputAudio::Single("QQ==".into()),
        ),
        (
            vec![dropped.clone(), ordinary("input_text", None)],
            RetainedInputAudio::Absent,
        ),
        (
            vec![dropped.clone(), ordinary("input_text", Some("QQ=="))],
            RetainedInputAudio::Single("QQ==".into()),
        ),
        (
            vec![ordinary("input_text", Some("QQ==")), dropped.clone()],
            RetainedInputAudio::Single("QQ==".into()),
        ),
        (
            vec![
                ordinary("input_text", Some("QQ==")),
                ordinary("input_text", Some("Qg==")),
            ],
            RetainedInputAudio::Multiple,
        ),
        (
            vec![
                json!({"role":"user","content":[clip("QQ=="),{"type":"unknown_media","data":"extra"}]}),
            ],
            RetainedInputAudio::Unknown,
        ),
        (vec![dropped], RetainedInputAudio::Absent),
        (
            vec![
                ordinary("input_text", Some("QQ==")),
                json!({"role":"assistant","content":"answer"}),
                ordinary("input_text", None),
            ],
            RetainedInputAudio::Unknown,
        ),
        (
            vec![
                ordinary("text", Some("QQ==")),
                json!({"role":"assistant","content":"answer"}),
                ordinary("text", None),
            ],
            RetainedInputAudio::Unknown,
        ),
        (
            vec![
                json!({"role":"system","content":"context"}),
                ordinary("input_text", Some("QQ==")),
            ],
            RetainedInputAudio::Unknown,
        ),
        (
            vec![json!({"role":"assistant","content":[clip("QQ==")]})],
            RetainedInputAudio::Unknown,
        ),
        (
            vec![json!({"role":"system","content":[clip("QQ==")]})],
            RetainedInputAudio::Unknown,
        ),
    ] {
        for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
            for streaming in [false, true] {
                let endpoint = registry
                    .prepare(
                        &RegistryId::new("responses").unwrap(),
                        RawEndpointConfig {
                            streaming,
                            ..RawEndpointConfig::default()
                        },
                    )
                    .unwrap();
                let turns = [Turn {
                    raw_messages: Some(items.clone()),
                    max_tokens: Some(7),
                    extra_body: Some(
                        serde_json::from_value(
                            json!({"messages":[ordinary("text", Some("decoy-never-input"))]}),
                        )
                        .unwrap(),
                    ),
                    ..Turn::default()
                }];
                let request =
                    PreparedRequest::new("m", &turns, None, None, phase, None, None, None);
                let original = endpoint
                    .format_payload(&request)
                    .unwrap()
                    .materialize_standalone()
                    .unwrap();
                let PreparedBodyCompilation::Messages {
                    mut envelope,
                    field,
                    wires,
                    bindings,
                    audio,
                    ..
                } = endpoint.compile_body_program(&request).unwrap()
                else {
                    panic!("Responses must compile its input wires");
                };
                assert_eq!(audio, expected, "only retained input, never decoy messages");
                assert!(
                    wires.iter().all(
                        |wire| !String::from_utf8_lossy(wire).contains("not-decoded-dropped-B")
                    )
                );
                let BodyPlan::Fields(fields) = &envelope else {
                    panic!("reserved fields required");
                };
                let name = fields.fields()[field].0.to_string();
                assert_eq!(name, "input");
                envelope.fill_reserved(&name, wires).unwrap();
                envelope.bind_request(&bindings).unwrap();
                assert_eq!(
                    envelope.materialize_standalone().unwrap(),
                    original,
                    "the observed compiled wires are the serialized body"
                );
            }
        }
    }
}

#[test]
fn responses_cold_dual_vocabulary_does_not_change_text_extraction() {
    use aiperf_core::endpoints::registry::RetainedInputAudio;
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("responses").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    for (kind, expected_texts) in [
        ("text", Vec::<String>::new()),
        ("input_text", vec!["kept".to_owned()]),
    ] {
        let turns = [Turn {
            raw_messages: Some(vec![
                json!({"role":"user","content":[{"type":kind,"text":"kept"},{"type":"input_audio","input_audio":{"data":"QQ==","format":"wav"}}]}),
            ]),
            ..Turn::default()
        }];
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
        let body: Value = serde_json::from_slice(
            &endpoint
                .format_payload(&request)
                .unwrap()
                .materialize_standalone()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(endpoint.extract_payload_inputs(&body).texts, expected_texts);
        let PreparedBodyCompilation::Messages { audio, .. } =
            endpoint.compile_body_program(&request).unwrap()
        else {
            panic!("compiled");
        };
        assert_eq!(audio, RetainedInputAudio::Single("QQ==".into()));
        assert_eq!(endpoint.extract_payload_inputs(&body).texts, expected_texts);
    }
}

#[test]
fn message_compilation_preserves_host_context_metadata_and_exact_bytes() {
    let registry = EndpointRegistry::builtin().unwrap();
    for dialect in ["chat", "kserve_chat", "responses", "messages"] {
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
                let turns = [Turn {
                    lowered: Some(
                        [Bytes::from_static(
                            br#"{"role":"user","content":"question"}"#,
                        )]
                        .into_iter()
                        .collect(),
                    ),
                    role: Some("user".into()),
                    model: Some("turn-model".into()),
                    max_tokens: Some(17),
                    raw_tools: Some(vec![json!({"name":"lookup"})]),
                    extra_body: Some(serde_json::from_value(json!({"seed":42})).unwrap()),
                    ..Turn::default()
                }];
                let request = PreparedRequest::new(
                    "primary-model",
                    &turns,
                    Some("host-system".into()),
                    Some("host-user-context"),
                    phase,
                    None,
                    None,
                    Some("conversation"),
                );
                let expected = endpoint
                    .format_payload(&request)
                    .unwrap()
                    .materialize_standalone()
                    .unwrap();
                let compiled = endpoint.compile_body_program(&request).unwrap();
                assert_eq!(compiled.image_count(endpoint.as_ref()), Some(0));
                let policy = endpoint.message_program_policy().unwrap();
                let is_chat = matches!(dialect, "chat" | "kserve_chat");
                assert_eq!(policy.folds_host_system(), is_chat);
                assert_eq!(policy.supports_live_rows(), dialect != "messages");
                assert_eq!(policy.patches_live_results(), is_chat);
                assert!(endpoint.splices_lowered_wires());
                let PreparedBodyCompilation::Messages {
                    mut envelope,
                    field,
                    wires,
                    bindings,
                    ..
                } = compiled
                else {
                    panic!("{dialect} must compile its actual message array");
                };
                assert!(!wires.is_empty());
                assert_eq!(bindings.output_token_limit, Some(17));
                let BodyPlan::Fields(fields) = &envelope else {
                    panic!("message envelope must retain its ordered fields");
                };
                let (name, value) = &fields.fields()[field];
                assert!(matches!(value, FieldValue::Reserved));
                let name = name.to_string();
                envelope.fill_reserved(&name, wires).unwrap();
                envelope.bind_request(&bindings).unwrap();
                assert_eq!(
                    envelope.materialize_standalone().unwrap(),
                    expected,
                    "{dialect}, streaming={streaming}, phase={phase:?}"
                );
            }
        }
    }
}

#[test]
fn kserve_chat_descriptor_lowering_preserves_authored_and_reply_content() {
    let registry = EndpointRegistry::builtin().unwrap();
    for streaming in [false, true] {
        let endpoint = registry
            .prepare(
                &RegistryId::new("kserve_chat").unwrap(),
                RawEndpointConfig {
                    streaming,
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let lowerer = ShapeLowerer::for_descriptor_id(endpoint.descriptor().id).unwrap();
        let authored = [
            Turn {
                texts: vec![Media::new(vec![
                    "question \"quoted\" \\ path\nnext é".into(),
                ])],
                ..Turn::default()
            },
            Turn {
                raw_messages: Some(vec![json!({"role":"assistant","content":"live answer"})]),
                ..Turn::default()
            },
            Turn {
                texts: vec![Media::new(vec!["follow up".into()])],
                max_tokens: Some(17),
                ..Turn::default()
            },
        ];
        let mut lowered = authored.clone();
        for turn in &mut lowered {
            turn.lowered = Some(lowerer.lower_turn(turn).unwrap());
            turn.texts.clear();
            turn.raw_messages = None;
        }
        for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
            let authored_request = PreparedRequest::new(
                "model",
                &authored,
                Some("host system".into()),
                Some("user context"),
                phase,
                None,
                None,
                None,
            );
            let expected = endpoint
                .format_payload(&authored_request)
                .unwrap()
                .materialize_standalone()
                .unwrap();
            let request = PreparedRequest::new(
                "model",
                &lowered,
                Some("host system".into()),
                Some("user context"),
                phase,
                None,
                None,
                None,
            );
            let actual = endpoint
                .format_payload(&request)
                .unwrap()
                .materialize_standalone()
                .unwrap();
            assert_eq!(actual, expected, "streaming={streaming}, phase={phase:?}");
            let body: Value = serde_json::from_slice(&actual).unwrap();
            assert_eq!(
                body["messages"],
                json!([
                    {"role":"system","content":"host system"},
                    {"role":"user","content":"user context"},
                    {"role":"user","content":"question \"quoted\" \\ path\nnext é"},
                    {"role":"assistant","content":"live answer"},
                    {"role":"user","content":"follow up"}
                ])
            );
            let PreparedBodyCompilation::Messages {
                mut envelope,
                field,
                wires,
                bindings,
                ..
            } = endpoint.compile_body_program(&request).unwrap()
            else {
                panic!("KServe Chat must compile its lowered message wires");
            };
            let BodyPlan::Fields(fields) = &envelope else {
                panic!("KServe Chat must retain its field envelope");
            };
            let name = fields.fields()[field].0.to_string();
            envelope.fill_reserved(&name, wires).unwrap();
            envelope.bind_request(&bindings).unwrap();
            assert_eq!(envelope.materialize_standalone().unwrap(), expected);
        }
    }
}

#[test]
fn complete_envelopes_keep_the_original_body_plan_representation() {
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint = registry
        .prepare(
            &RegistryId::new("embeddings").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let turns = [Turn {
        texts: vec![Media {
            name: "text".into(),
            contents: vec!["embed me".into()],
            uuids: Vec::new(),
        }],
        ..Turn::default()
    }];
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
    let expected = endpoint.format_payload(&request).unwrap();
    let PreparedBodyCompilation::Envelope { body: actual, .. } =
        endpoint.compile_body_program(&request).unwrap()
    else {
        panic!("embeddings have no independent message-array program");
    };
    assert_eq!(actual, expected);
}

#[test]
fn template_compilation_does_not_evaluate_missing_dispatch_inputs() {
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint = registry
        .prepare(
            &RegistryId::new("template").unwrap(),
            RawEndpointConfig {
                template: Some(r#"{"id":{{ request_info.x_request_id | tojson }}}"#.into()),
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let request = PreparedRequest::new(
        "model",
        &[],
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    assert!(matches!(
        endpoint.compile_body_program(&request).unwrap(),
        PreparedBodyCompilation::Dispatch
    ));
    assert!(endpoint.format_payload(&request).is_err());
}

#[test]
fn templates_keep_full_history_phase_identity_and_extra_precedence_at_dispatch() {
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint = registry
        .prepare(
            &RegistryId::new("template").unwrap(),
            RawEndpointConfig {
                template: Some(
                    r#"{"turns":{{ turns | tojson }},"request":{{ request_info | tojson }},"winner":"template"}"#
                        .into(),
                ),
                extra: Some(serde_json::from_value(json!({"winner":"endpoint"})).unwrap()),
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let turns = [
        Turn {
            role: Some("user".into()),
            ..Turn::default()
        },
        Turn {
            role: Some("assistant".into()),
            ..Turn::default()
        },
        Turn {
            role: Some("user".into()),
            model: Some("turn-model".into()),
            max_tokens: Some(23),
            extra_body: Some(serde_json::from_value(json!({"winner":"turn"})).unwrap()),
            ..Turn::default()
        },
    ];
    for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
        for (request_id, correlation_id) in [
            (None, None),
            (Some("request-a"), Some("session-a")),
            (Some("request-b"), Some("session-b")),
        ] {
            let request = PreparedRequest::new(
                "primary-model",
                &turns,
                Some("host-system".into()),
                Some("host-context"),
                phase,
                request_id,
                correlation_id,
                Some("conversation-a"),
            );
            assert!(matches!(
                endpoint.compile_body_program(&request).unwrap(),
                PreparedBodyCompilation::Dispatch
            ));
            let body = endpoint
                .format_payload(&request)
                .unwrap()
                .materialize_standalone()
                .unwrap();
            let payload: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(payload["turns"], serde_json::to_value(&turns).unwrap());
            assert_eq!(payload["request"]["turns"], payload["turns"]);
            assert_eq!(payload["request"]["credit_phase"], json!(phase));
            assert_eq!(payload["request"]["x_request_id"], json!(request_id));
            assert_eq!(
                payload["request"]["x_correlation_id"],
                json!(correlation_id)
            );
            assert_eq!(payload["request"]["conversation_id"], "conversation-a");
            assert_eq!(payload["request"]["system_message"], "host-system");
            assert_eq!(payload["request"]["user_context_message"], "host-context");
            assert_eq!(payload["winner"], "turn");
        }
    }
}

#[test]
fn raw_compilation_does_not_invent_a_fixed_envelope() {
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint = registry
        .prepare(
            &RegistryId::new("raw").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let request = PreparedRequest::new(
        "model",
        &[],
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    assert!(matches!(
        endpoint.compile_body_program(&request).unwrap(),
        PreparedBodyCompilation::Dispatch
    ));
}

#[test]
fn invalid_message_requests_keep_the_endpoint_error() {
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint = registry
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let request = PreparedRequest::new(
        "model",
        &[],
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    assert_eq!(
        endpoint.compile_body_program(&request).unwrap_err(),
        endpoint.format_payload(&request).unwrap_err()
    );
}

/// The direct wire compiler must produce exactly the array the whole-body plan
/// carries.
///
/// `compile_body_program` keeps the envelope it already built and asks the
/// dialect for the message array directly, so it does not run
/// `format_payload` and read the array back out of the plan. That is only
/// equivalent if the direct answer is the same bytes for every shape that
/// changes how the array is assembled: host-context placement, the profiling
/// system merge, tools, the generation cap, pre-lowered wires, media, and the
/// warmup separator.
#[test]
fn direct_program_wires_match_the_whole_body_plan() {
    const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAeklEQVR4nO3PUQkAIBTAwBfFKEYzuiH8OITBAtzmrP11wwUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWPHYB+9kA0+ZJiP0AAAAASUVORK5CYII=";
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint = registry
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let plain = Turn {
        texts: vec![Media::new(vec!["first prompt".into()])],
        ..Turn::default()
    };
    let reply = Turn {
        role: Some("assistant".into()),
        texts: vec![Media::new(vec!["first answer".into()])],
        ..Turn::default()
    };
    let follow_up = Turn {
        texts: vec![Media::new(vec!["second prompt".into()])],
        ..Turn::default()
    };
    let leading_system = Turn {
        role: Some("system".into()),
        texts: vec![Media::new(vec!["authored system".into()])],
        ..Turn::default()
    };
    let lowered = Turn {
        lowered: Some(
            [
                Bytes::from_static(br#"{"role":"user","content":"lowered prompt"}"#),
                Bytes::from_static(br#"{"role":"assistant","content":"lowered answer"}"#),
            ]
            .into_iter()
            .collect(),
        ),
        ..Turn::default()
    };
    let tools = Turn {
        texts: vec![Media::new(vec!["use a tool".into()])],
        raw_tools: Some(vec![json!({"type":"function","function":{"name":"f"}})]),
        ..Turn::default()
    };
    let capped = Turn {
        texts: vec![Media::new(vec!["capped".into()])],
        max_tokens: Some(64),
        ..Turn::default()
    };
    let with_image = Turn {
        texts: vec![Media::new(vec!["look".into()])],
        images: vec![Media::new(vec![PNG.into()])],
        ..Turn::default()
    };
    // A case row is (label, turns, host system, user context, credit phase).
    type CaseRow<'a> = (
        &'a str,
        Vec<Turn>,
        Option<&'a str>,
        Option<&'a str>,
        CreditPhase,
    );
    let cases: [CaseRow<'_>; 9] = [
        (
            "plain",
            vec![plain.clone()],
            None,
            None,
            CreditPhase::Profiling,
        ),
        (
            "history",
            vec![plain.clone(), reply.clone(), follow_up.clone()],
            None,
            None,
            CreditPhase::Profiling,
        ),
        (
            "host system",
            vec![plain.clone(), reply.clone()],
            Some("host system"),
            None,
            CreditPhase::Profiling,
        ),
        (
            "merged system",
            vec![leading_system.clone(), follow_up.clone()],
            Some("host system"),
            None,
            CreditPhase::Profiling,
        ),
        (
            "user context",
            vec![plain.clone()],
            None,
            Some("user context"),
            CreditPhase::Profiling,
        ),
        (
            "lowered",
            vec![lowered.clone(), follow_up.clone()],
            Some("host system"),
            None,
            CreditPhase::Profiling,
        ),
        (
            "tools",
            vec![tools.clone()],
            None,
            None,
            CreditPhase::Profiling,
        ),
        (
            "capped",
            vec![capped.clone()],
            None,
            None,
            CreditPhase::Profiling,
        ),
        (
            "warmup merge",
            vec![leading_system.clone(), follow_up.clone()],
            Some("host system"),
            None,
            CreditPhase::Warmup,
        ),
    ];
    for (label, turns, system, user_context, phase) in cases {
        let request = PreparedRequest::new(
            "model",
            &turns,
            system.map(Into::into),
            user_context,
            phase,
            None,
            None,
            Some("session"),
        );
        let direct = endpoint
            .format_program_wires(&request)
            .unwrap()
            .unwrap_or_else(|| panic!("{label}: chat must compile its wires directly"));
        let mut whole_body = endpoint.format_payload(&request).unwrap();
        let planned = whole_body.take_wire_array("messages").unwrap();
        assert_eq!(direct.wires, planned, "{label}: wire array diverged");
        assert_eq!(
            direct.current_turn_boundary, None,
            "{label}: chat carries no turn boundary"
        );
        let PreparedBodyCompilation::Messages {
            wires,
            images,
            audio,
            current_turn_boundary,
            ..
        } = endpoint.compile_body_program(&request).unwrap()
        else {
            panic!("{label}: chat must compile independent messages");
        };
        assert_eq!(wires, planned, "{label}: compiled wires diverged");
        assert_eq!(current_turn_boundary, None, "{label}: boundary diverged");
        assert_eq!(images, Some(0), "{label}: image evidence diverged");
        assert_eq!(audio, RetainedInputAudio::Absent, "{label}: audio diverged");
    }
    // A turn that carries an image part must not report a zero image count.
    let request = PreparedRequest::new(
        "model",
        std::slice::from_ref(&with_image),
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let PreparedBodyCompilation::Messages { images, .. } =
        endpoint.compile_body_program(&request).unwrap()
    else {
        panic!("chat must compile independent messages");
    };
    assert_eq!(images, Some(1), "image evidence must count the part");
}

#[test]
fn messages_compiled_envelope_matches_live_hoisted_system_bodies() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("messages").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let typed = |text: &str| Turn {
        role: Some("system".into()),
        texts: vec![Media::new(vec![text.into()])],
        ..Turn::default()
    };
    let user = |text: &str| Turn {
        texts: vec![Media::new(vec![text.into()])],
        ..Turn::default()
    };
    let raw = Turn {
        raw_messages: Some(vec![
            json!({"role":"system","content":[{"type":"text","text":"raw system","vendor_extension":{"kept":true}}]}),
            json!({"role":"user","content":"question"}),
        ]),
        ..Turn::default()
    };
    let lowered = Turn {
        lowered: Some(
            [
                Bytes::from_static(
                    br#"{"role":"system","content":[{"type":"text","text":"lowered system","cache_control":{"type":"ephemeral"}}]}"#,
                ),
                Bytes::from_static(br#"{"role":"user","content":"question"}"#),
            ]
            .into_iter()
            .collect(),
        ),
        ..Turn::default()
    };
    let cases = [
        ("typed", vec![typed("typed system"), user("question")]),
        ("raw", vec![raw]),
        ("lowered", vec![lowered]),
    ];
    for (label, turns) in cases {
        for user_context in [None, Some("ctx")] {
            for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
                let request = PreparedRequest::new(
                    "model",
                    &turns,
                    Some("host system".into()),
                    user_context,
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
                let PreparedBodyCompilation::Messages {
                    mut envelope,
                    field,
                    wires,
                    bindings,
                    ..
                } = endpoint.compile_body_program(&request).unwrap()
                else {
                    panic!("Messages must compile its actual message array");
                };
                let BodyPlan::Fields(fields) = &envelope else {
                    panic!("Messages must retain its field envelope");
                };
                let name = fields.fields()[field].0.to_string();
                envelope.fill_reserved(&name, wires).unwrap();
                envelope.bind_request(&bindings).unwrap();
                assert_eq!(
                    envelope.materialize_standalone().unwrap(),
                    expected,
                    "{label}, user_context={user_context:?}, phase={phase:?}"
                );
            }
        }
    }
}
