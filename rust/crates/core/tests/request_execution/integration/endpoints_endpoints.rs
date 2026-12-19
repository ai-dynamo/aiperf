// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::endpoints::models::{Media, ModelEndpoint, RequestInfo, Turn};
use aiperf_core::endpoints::{
    ChatEmbeddingsEndpoint, ChatEndpoint, CompletionsEndpoint, EmbeddingsEndpoint, Endpoint,
    EndpointConfig, EndpointRegistry, EndpointType, ImageEditEndpoint, ImageRetrievalEndpoint,
    MessagesEndpoint, RawEndpointConfig, RealtimeEndpoint, RequestContentType, ResponsesEndpoint,
    VideoGenerationEndpoint,
};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint_models::RequestRecord;
use aiperf_core::model::exchange::endpoint_models::ResponseData;
use aiperf_core::model::exchange::endpoint_models::ServerResponse;
use bytes::Bytes;
use serde_json::{Map, Value, json};

trait ValidateLegacyConfig {
    fn validate(self) -> Result<EndpointConfig, Box<dyn std::error::Error>>;
}

impl ValidateLegacyConfig for EndpointConfig {
    fn validate(self) -> Result<EndpointConfig, Box<dyn std::error::Error>> {
        Ok(EndpointRegistry::builtin()?.validate_legacy_config(self)?)
    }
}

fn plan_body(plan: aiperf_core::segment_store::BodyPlan) -> Value {
    serde_json::from_slice(&plan.materialize_standalone().unwrap()).unwrap()
}

/// The dispatched bytes rather than a re-parse: field *order* survives only here.
fn plan_wire(plan: aiperf_core::segment_store::BodyPlan) -> String {
    String::from_utf8(plan.materialize_standalone().unwrap().to_vec()).unwrap()
}

/// The message field's reserved slot must hold the ordinal position its payload
/// key was inserted at. A slot that drifted to the end would still be valid JSON
/// carrying every message, so every value-level assertion in this file would
/// still pass — only the bytes catch it.
#[test]
fn chat_and_responses_message_fields_lead_the_dispatched_body() {
    assert_eq!(
        plan_wire(
            ChatEndpoint
                .format_payload(&request(EndpointType::Chat, vec![text_turn("hi")]))
                .unwrap()
        ),
        r#"{"messages":[{"role":"user","content":"hi"}],"model":"model-a","stream":false}"#
    );
    assert_eq!(
        plan_wire(
            ResponsesEndpoint
                .format_payload(&request(EndpointType::Responses, vec![text_turn("hi")]))
                .unwrap()
        ),
        r#"{"input":[{"role":"user","content":"hi","type":"message"}],"model":"model-a","stream":false}"#
    );
}

#[test]
fn empty_raw_message_delta_is_a_noop_for_chat_and_responses() {
    let turn = Turn {
        raw_messages: Some(Vec::new()),
        texts: vec![Media::new(vec!["must not synthesize".into()])],
        ..Turn::default()
    };

    let chat = plan_body(
        ChatEndpoint
            .format_payload(&request(EndpointType::Chat, vec![turn.clone()]))
            .unwrap(),
    );
    assert_eq!(chat["messages"], json!([]));

    let responses = plan_body(
        ResponsesEndpoint
            .format_payload(&request(EndpointType::Responses, vec![turn]))
            .unwrap(),
    );
    assert_eq!(responses["input"], json!([]));
}

fn cfg(endpoint_type: EndpointType) -> EndpointConfig {
    EndpointConfig {
        endpoint_type,
        urls: vec!["http://localhost:8000".to_string()],
        ..EndpointConfig::default()
    }
    .validate()
    .unwrap()
}

fn request(endpoint_type: EndpointType, turns: Vec<Turn>) -> RequestInfo {
    RequestInfo {
        model_endpoint: ModelEndpoint {
            primary_model_name: "model-a".to_string(),
            endpoint: cfg(endpoint_type),
        },
        turns,
        system_message: None,
        user_context_message: None,
        credit_phase: CreditPhase::Profiling,
        x_request_id: None,
        x_correlation_id: None,
        conversation_id: None,
    }
}

fn text_turn(text: &str) -> Turn {
    Turn {
        texts: vec![Media::new(vec![text.to_string()])],
        ..Turn::default()
    }
}

#[test]
fn metadata_and_config_validation_cover_registry_rules() {
    assert!(VideoGenerationEndpoint.descriptor().requires_polling);
    assert!(ImageEditEndpoint.descriptor().requires_form_data);
    assert!(!ImageRetrievalEndpoint.descriptor().tokenizes_input);
    assert_eq!(EndpointConfig::default().polling_interval_seconds, 0.1);

    let mut embeddings = cfg(EndpointType::Embeddings);
    embeddings.streaming = true;
    assert!(!embeddings.validate().unwrap().streaming);

    assert_eq!(
        EndpointConfig {
            endpoint_type: EndpointType::ImageEdit,
            urls: vec!["http://h".into()],
            ..EndpointConfig::default()
        }
        .validate()
        .unwrap()
        .request_content_type,
        Some(RequestContentType::MultipartFormData)
    );
    assert!(
        EndpointConfig {
            endpoint_type: EndpointType::ImageEdit,
            urls: vec!["http://h".into()],
            request_content_type: Some(RequestContentType::ApplicationJson),
            ..EndpointConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        EndpointConfig {
            polling_interval_seconds: 0.000_9,
            ..EndpointConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        EndpointConfig {
            urls: vec![" http://h".into()],
            ..EndpointConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        EndpointConfig {
            urls: vec!["ftp://h".into()],
            ..EndpointConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        EndpointConfig {
            urls: vec!["http://:8000".into()],
            ..EndpointConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        EndpointConfig {
            urls: vec!["http://h".into()],
            wait_for_model_interval: 1.0,
            wait_for_model_interval_set: true,
            ..EndpointConfig::default()
        }
        .validate()
        .is_err()
    );
    assert_eq!(
        EndpointConfig {
            urls: vec!["http://h".into()],
            template: Some("{{ body }}".into()),
            ..EndpointConfig::default()
        }
        .validate()
        .unwrap()
        .endpoint_type,
        EndpointType::Template
    );
    assert!(
        EndpointConfig {
            endpoint_type: EndpointType::Template,
            urls: vec!["http://h".into()],
            extra: Some(Map::from_iter([(
                "payload_template".into(),
                json!(r#"{"text":{{ text|tojson }}}"#),
            )])),
            ..EndpointConfig::default()
        }
        .validate()
        .is_ok()
    );
}

#[test]
fn system_message_capability_is_limited_to_upstream_supported_endpoints() {
    assert!(ChatEndpoint.descriptor().consumes_system_message());
    assert!(ResponsesEndpoint.descriptor().consumes_system_message());
    assert!(MessagesEndpoint.descriptor().consumes_system_message());
    assert!(
        ChatEmbeddingsEndpoint
            .descriptor()
            .consumes_system_message()
    );
    assert!(!RealtimeEndpoint.descriptor().consumes_system_message());
    assert!(!CompletionsEndpoint.descriptor().consumes_system_message());
}

#[test]
fn chat_formatting_merges_and_preserves_usage_override() {
    let mut req = request(
        EndpointType::Chat,
        vec![Turn {
            max_tokens: Some(8),
            raw_tools: Some(vec![json!({"type":"function","function":{"name":"f"}})]),
            texts: vec![Media::new(vec!["hi".to_string()])],
            extra_body: Some(Map::from_iter([("temperature".to_string(), json!(0.1))])),
            ..Turn::default()
        }],
    );
    req.system_message = Some("sys".to_string());
    req.user_context_message = Some("ctx".to_string());
    req.model_endpoint.endpoint.streaming = true;
    req.model_endpoint.endpoint.use_server_token_count = true;
    req.model_endpoint.endpoint.extra = Some(Map::from_iter([
        ("temperature".to_string(), json!(1.0)),
        (
            "stream_options".to_string(),
            json!({"include_usage": false, "x": 1}),
        ),
    ]));

    let body = plan_body(ChatEndpoint.format_payload(&req).unwrap());
    assert_eq!(
        body["messages"][0],
        json!({"role":"system","content":"sys"})
    );
    assert_eq!(body["messages"][1], json!({"role":"user","content":"ctx"}));
    assert_eq!(body["messages"][2], json!({"role":"user","content":"hi"}));
    assert_eq!(body["max_completion_tokens"], json!(8));
    assert_eq!(body["temperature"], json!(0.1));
    assert_eq!(
        body["stream_options"],
        json!({"include_usage": false, "x": 1})
    );
}

#[test]
fn chat_merges_verbatim_prompt_into_authored_system_without_restacking() {
    for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
        let authored = vec![
            json!({"role":"system","content":"authored system"}),
            json!({"role":"user","content":"hi"}),
        ];
        let mut req = request(
            EndpointType::Chat,
            vec![Turn {
                raw_messages: Some(authored.clone()),
                ..Turn::default()
            }],
        );
        req.system_message = Some("verbatim system".into());
        req.credit_phase = phase;

        let first = plan_body(ChatEndpoint.format_payload(&req).unwrap());
        let second = plan_body(ChatEndpoint.format_payload(&req).unwrap());

        assert_eq!(first, second);
        // The oracle merges with `SYSTEM_PROMPT_JOIN_SEP` in every phase.
        let expected = "verbatim system\n\nauthored system";
        assert_eq!(
            first["messages"],
            json!([
                {"role":"system","content":expected},
                {"role":"user","content":"hi"}
            ])
        );
        assert_eq!(req.turns[0].raw_messages.as_ref().unwrap(), &authored);
    }
}

#[test]
fn chat_leaves_authored_system_unchanged_without_a_verbatim_prompt() {
    let authored = vec![
        json!({"role":"system","content":"authored system"}),
        json!({"role":"user","content":"hi"}),
    ];
    let req = request(
        EndpointType::Chat,
        vec![Turn {
            raw_messages: Some(authored.clone()),
            ..Turn::default()
        }],
    );

    let body = plan_body(ChatEndpoint.format_payload(&req).unwrap());

    assert_eq!(body["messages"], json!(authored));
}

#[test]
fn chat_merges_after_an_empty_leading_message_delta() {
    let mut req = request(
        EndpointType::Chat,
        vec![
            Turn {
                raw_messages: Some(Vec::new()),
                ..Turn::default()
            },
            Turn {
                lowered: Some(
                    [
                        Bytes::from_static(br#"{"role":"system","content":"authored system"}"#),
                        Bytes::from_static(br#"{"role":"user","content":"hi"}"#),
                    ]
                    .into_iter()
                    .collect(),
                ),
                ..Turn::default()
            },
        ],
    );
    req.system_message = Some("verbatim system".into());

    let body = plan_body(ChatEndpoint.format_payload(&req).unwrap());

    assert_eq!(
        body["messages"],
        json!([
            {"role":"system","content":"verbatim system\n\nauthored system"},
            {"role":"user","content":"hi"}
        ])
    );
}

#[test]
fn chat_prepends_verbatim_prompt_to_list_shaped_system_content() {
    let mut req = request(
        EndpointType::Chat,
        vec![Turn {
            raw_messages: Some(vec![
                json!({
                    "role":"system",
                    "content":[
                        {"type":"text","text":"authored"},
                        {"type":"image_url","image_url":{"url":"https://example/image.png"}}
                    ]
                }),
                json!({"role":"user","content":"hi"}),
            ]),
            ..Turn::default()
        }],
    );
    req.system_message = Some("verbatim system".into());

    let body = plan_body(ChatEndpoint.format_payload(&req).unwrap());

    assert_eq!(
        body["messages"][0]["content"],
        json!([
            {"type":"text","text":"verbatim system\n\n"},
            {"type":"text","text":"authored"},
            {"type":"image_url","image_url":{"url":"https://example/image.png"}}
        ])
    );
}

#[test]
fn chat_embeddings_carries_the_verbatim_prompt_as_a_system_message() {
    let mut req = request(
        EndpointType::ChatEmbeddings,
        vec![text_turn("embedding input")],
    );
    req.system_message = Some("verbatim system".into());

    let body = plan_body(ChatEmbeddingsEndpoint.format_payload(&req).unwrap());

    assert_eq!(
        body["messages"],
        json!([
            {"role":"system","content":"verbatim system"},
            {"role":"user","content":"embedding input"}
        ])
    );
}

#[test]
fn chat_embeddings_merges_verbatim_prompt_with_the_join_separator_in_every_phase() {
    // ChatEmbeddingsEndpoint delegates to the Chat formatter, so it inherits
    // the oracle's phase-independent `SYSTEM_PROMPT_JOIN_SEP` merge.
    for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
        let mut req = request(
            EndpointType::ChatEmbeddings,
            vec![Turn {
                raw_messages: Some(vec![
                    json!({"role":"system","content":"authored system"}),
                    json!({"role":"user","content":"embedding input"}),
                ]),
                ..Turn::default()
            }],
        );
        req.system_message = Some("verbatim system".into());
        req.credit_phase = phase;

        let expected = "verbatim system\n\nauthored system";
        let body = plan_body(ChatEmbeddingsEndpoint.format_payload(&req).unwrap());
        assert_eq!(
            body["messages"],
            json!([
                {"role":"system","content":expected},
                {"role":"user","content":"embedding input"}
            ])
        );
    }
}

#[test]
fn chat_formatting_passes_through_image_uuids_including_cache_only_references() {
    let req = request(
        EndpointType::Chat,
        vec![Turn {
            texts: vec![Media::new(vec!["describe".to_string()])],
            images: vec![Media {
                name: String::new(),
                // Second slot is a cache-only reference: empty content, real uuid.
                contents: vec!["http://h/img.png".to_string(), String::new()],
                uuids: vec!["uuid-a".to_string(), "uuid-b".to_string()],
            }],
            ..Turn::default()
        }],
    );
    let body = plan_body(ChatEndpoint.format_payload(&req).unwrap());
    let content = body["messages"][0]["content"].as_array().unwrap();
    assert_eq!(content[0], json!({"type":"text","text":"describe"}));
    assert_eq!(
        content[1],
        json!({"type":"image_url","image_url":{"url":"http://h/img.png"},"uuid":"uuid-a"})
    );
    // The empty-content slot is NOT dropped (unlike the no-uuid path), because
    // its uuid is a cache-only reference the server must still see.
    assert_eq!(
        content[2],
        json!({"type":"image_url","image_url":{"url":""},"uuid":"uuid-b"})
    );
}

#[test]
fn chat_formatting_drops_empty_images_without_uuids() {
    let req = request(
        EndpointType::Chat,
        vec![Turn {
            texts: vec![Media::new(vec!["describe".to_string()])],
            images: vec![Media::new(vec![
                "http://h/img.png".to_string(),
                String::new(),
            ])],
            ..Turn::default()
        }],
    );
    let body = plan_body(ChatEndpoint.format_payload(&req).unwrap());
    let content = body["messages"][0]["content"].as_array().unwrap();
    // No uuids: the empty second image is skipped, matching the pre-existing
    // generic (non-chat-specific) empty-content behavior.
    assert_eq!(content.len(), 2);
    assert_eq!(
        content[1],
        json!({"type":"image_url","image_url":{"url":"http://h/img.png"}})
    );
}

#[test]
fn responses_formatting_rejects_video_and_filters_replay_unsafe() {
    let req = request(
        EndpointType::Responses,
        vec![Turn {
            raw_messages: Some(vec![
                json!({"type":"reasoning","summary":[]}),
                json!({"type":"message","role":"assistant","content":"ok"}),
            ]),
            ..Turn::default()
        }],
    );
    let body = plan_body(ResponsesEndpoint.format_payload(&req).unwrap());
    assert_eq!(body["input"].as_array().unwrap().len(), 1);
    assert_eq!(body["input"][0]["type"], json!("message"));

    let err = ResponsesEndpoint
        .format_payload(&request(
            EndpointType::Responses,
            vec![Turn {
                videos: vec![Media::new(vec!["file://v".to_string()])],
                ..Turn::default()
            }],
        ))
        .unwrap_err();
    assert!(err.to_string().contains("does not support video"));
}

#[test]
fn completions_and_embeddings_formatting() {
    let mut req = request(EndpointType::Completions, vec![text_turn("p")]);
    req.credit_phase = CreditPhase::Warmup;
    req.turns[0].max_tokens = Some(4);
    let body = plan_body(CompletionsEndpoint.format_payload(&req).unwrap());
    // No Rust-only warmup preamble: warmup prompts go out verbatim (oracle parity).
    assert_eq!(body["prompt"], json!("p"));
    assert_eq!(body["max_tokens"], json!(4));

    let mut req = request(EndpointType::Embeddings, vec![text_turn("embed")]);
    req.turns[0].max_tokens = Some(9);
    let body = plan_body(EmbeddingsEndpoint.format_payload(&req).unwrap());
    assert_eq!(body["input"], json!(["embed"]));
    assert!(body.get("max_tokens").is_none());
}

#[test]
fn body_plan_materializes_byte_identical_to_hand_built_objects() {
    let mut req = request(
        EndpointType::Chat,
        vec![Turn {
            max_tokens: Some(8),
            texts: vec![Media::new(vec!["hi".to_string()])],
            extra_body: Some(Map::from_iter([("temperature".to_string(), json!(0.1))])),
            ..Turn::default()
        }],
    );
    req.model_endpoint.endpoint.streaming = true;
    req.model_endpoint.endpoint.use_server_token_count = true;
    req.model_endpoint.endpoint.extra = Some(Map::from_iter([(
        "stream_options".to_string(),
        json!({"include_usage": false, "x": 1}),
    )]));
    let bytes = ChatEndpoint
        .format_payload(&req)
        .unwrap()
        .materialize_standalone()
        .unwrap();
    let expected = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "model": "model-a",
        "stream": true,
        "max_completion_tokens": 8,
        "stream_options": {"include_usage": false, "x": 1},
        "temperature": 0.1
    });
    assert_eq!(
        &bytes[..],
        serde_json::to_vec(&expected).unwrap().as_slice()
    );

    let mut req = request(EndpointType::Completions, vec![text_turn("p")]);
    req.turns[0].max_tokens = Some(4);
    let bytes = CompletionsEndpoint
        .format_payload(&req)
        .unwrap()
        .materialize_standalone()
        .unwrap();
    let expected = json!({
        "prompt": "p",
        "model": "model-a",
        "stream": false,
        "max_tokens": 4
    });
    assert_eq!(
        &bytes[..],
        serde_json::to_vec(&expected).unwrap().as_slice()
    );

    let req = request(EndpointType::Embeddings, vec![text_turn("embed")]);
    let bytes = EmbeddingsEndpoint
        .format_payload(&req)
        .unwrap()
        .materialize_standalone()
        .unwrap();
    let expected = json!({"model": "model-a", "input": ["embed"]});
    assert_eq!(
        &bytes[..],
        serde_json::to_vec(&expected).unwrap().as_slice()
    );

    let mut req = request(EndpointType::Responses, vec![text_turn("q")]);
    req.system_message = Some("sys".to_string());
    let bytes = ResponsesEndpoint
        .format_payload(&req)
        .unwrap()
        .materialize_standalone()
        .unwrap();
    let expected = json!({
        "input": [{"role": "user", "content": "q", "type": "message"}],
        "model": "model-a",
        "stream": false,
        "instructions": "sys"
    });
    assert_eq!(
        &bytes[..],
        serde_json::to_vec(&expected).unwrap().as_slice()
    );
}

#[test]
fn chat_parse_precedence_usage_and_assistant_reassembly() {
    let parsed = ChatEndpoint.parse_response(&ServerResponse::from_json(7, json!({"object":"chat.completion.chunk","choices":[{"delta":{"content":"hello","tool_calls":[{"function":{"name":"fn","arguments":"{}"}}]}}]}))).unwrap().unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::ToolCall {
            tool_call_text: "fn{}".to_string(),
            content: Some("hello".to_string())
        })
    );

    let parsed = ChatEndpoint.parse_response(&ServerResponse::from_json(8, json!({"object":"chat.completion.chunk","choices":[{"delta":{}}],"usage":{"completion_tokens":3}}))).unwrap().unwrap();
    assert!(parsed.data.is_none());
    assert_eq!(parsed.usage.unwrap()["completion_tokens"], json!(3));
    assert!(
        ChatEndpoint
            .parse_response(&ServerResponse::from_json(9, json!({"object":"error"})))
            .unwrap()
            .is_none()
    );

    let record = RequestRecord {
        responses: vec![
            ServerResponse::from_json(
                1,
                json!({"object":"chat.completion.chunk","choices":[{"delta":{"content":"A","tool_calls":[{"function":{"name":"first","arguments":"{\"a"}}]}}]}),
            ),
            ServerResponse::from_json(
                2,
                json!({"object":"chat.completion.chunk","choices":[{"delta":{"tool_calls":[{"function":{"name":"second","arguments":"\":1}"}}]}}]}),
            ),
            ServerResponse::from_json(
                3,
                json!({"object":"chat.completion.chunk","choices":[{"delta":{"function_call":{"name":"leg","arguments":"acy"}}}]}),
            ),
        ],
    };
    let turn = ChatEndpoint.build_assistant_turn(&record).unwrap().unwrap();
    let message = &turn.raw_messages.unwrap()[0];
    assert_eq!(message["content"], json!("A"));
    assert_eq!(message["tool_calls"].as_array().unwrap().len(), 2);
    assert_eq!(
        message["tool_calls"][0]["function"]["name"],
        json!("firstleg")
    );
    assert_eq!(
        message["tool_calls"][1]["function"]["name"],
        json!("second")
    );
}

/// A streamed reasoning reply splits thinking and answer across chunks. The
/// oracle decides once per reply (`base_endpoint.py::_build_assistant_turn_from_parsed`
/// at a56e9873: `"".join(answer_texts) or "".join(reasoning_texts)`), so the
/// replayed assistant turn carries the answer only. Folding both channels into
/// one arrival-ordered accumulator replays "THINKANSWER" into the next turn.
#[test]
fn chat_assistant_turn_replays_answer_not_glued_reasoning() {
    let record = RequestRecord {
        responses: vec![
            ServerResponse::from_json(
                1,
                json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"THINK"}}]}),
            ),
            ServerResponse::from_json(
                2,
                json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"ANSWER"}}]}),
            ),
        ],
    };
    let turn = ChatEndpoint.build_assistant_turn(&record).unwrap().unwrap();
    assert_eq!(turn.texts[0].contents, vec!["ANSWER".to_string()]);

    // A reasoning-only reply still replays its thinking as the fallback, so a
    // FORK child inherits a non-empty parent context.
    let record = RequestRecord {
        responses: vec![ServerResponse::from_json(
            1,
            json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"THINK"}}]}),
        )],
    };
    let turn = ChatEndpoint.build_assistant_turn(&record).unwrap().unwrap();
    assert_eq!(turn.texts[0].contents, vec!["THINK".to_string()]);
}

#[test]
fn responses_parse_event_map_full_precedence_and_replay_union() {
    let parsed = ResponsesEndpoint
        .parse_response(&ServerResponse::from_json(
            1,
            json!({"type":"response.function_call_arguments.delta","delta":"{\"x\""}),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::ToolCall {
            tool_call_text: "{\"x\"".to_string(),
            content: None
        })
    );

    let parsed = ResponsesEndpoint
        .parse_response(&ServerResponse::from_json(
            2,
            json!({"object":"response","output":[
        {"type":"message","content":[{"type":"output_text","text":"msg"}]},
        {"type":"reasoning","summary":[{"type":"summary_text","text":"why"}]},
        {"type":"function_call","name":"fn","arguments":"{}"}
    ],"usage":{"output_tokens":5}}),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Reasoning {
            content: Some("msg".to_string()),
            reasoning: "why".to_string()
        })
    );

    let record = RequestRecord {
        responses: vec![
            ServerResponse::from_json(
                1,
                json!({"type":"response.completed","response":{"output":[{"id":"a","type":"message","content":[]}]}}),
            ),
            ServerResponse::from_json(
                2,
                json!({"type":"response.output_item.done","item":{"id":"a","type":"message","content":[{"text":"dupe"}]}}),
            ),
            ServerResponse::from_json(
                3,
                json!({"type":"response.output_item.done","item":{"call_id":"b","type":"function_call","name":"f","arguments":"{}"}}),
            ),
        ],
    };
    let raw = ResponsesEndpoint
        .build_assistant_turn(&record)
        .unwrap()
        .unwrap()
        .raw_messages
        .unwrap();
    assert_eq!(raw.len(), 2);
    assert_eq!(raw[0]["id"], json!("a"));
    assert_eq!(raw[1]["call_id"], json!("b"));
}

/// A non-streaming Responses output ordered [reasoning, message]
/// must chain the assistant MESSAGE into the next turn's history (the oracle's
/// turn 2 sends [user, assistant, user]) — not the reasoning item, which the
/// replay filter drops at lowering — and must leave an assistant boundary so
/// store:true `previous_response_id` chaining does not fail closed with
/// MissingAssistantItem.
#[test]
fn responses_reasoning_first_turn_chains_its_message_for_continuation() {
    let record = RequestRecord {
        responses: vec![ServerResponse::from_json(
            1,
            json!({"object":"response","id":"resp_1","output":[
                {"type":"reasoning","summary":[{"type":"summary_text","text":"think"}]},
                {"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}
            ]}),
        )],
    };
    let turn = ResponsesEndpoint
        .build_assistant_turn(&record)
        .unwrap()
        .unwrap();
    let message = aiperf_core::request_execution::reduce::assistant_message(&turn).unwrap();
    assert_eq!(
        message["type"],
        json!("message"),
        "the replay-safe message item, not the reasoning envelope"
    );

    // The render filter must keep the selected message when the turn is
    // replayed into the next request's input.
    let req = request(
        EndpointType::Responses,
        vec![Turn {
            raw_messages: Some(vec![
                json!({"type":"message","role":"user","content":[{"type":"input_text","text":"one"}]}),
                message.clone(),
                json!({"type":"message","role":"user","content":[{"type":"input_text","text":"two"}]}),
            ]),
            ..Turn::default()
        }],
    );
    let plan = ResponsesEndpoint.format_payload(&req).unwrap();
    // The authored row is a single turn, so its items start at index zero and
    // every one of them belongs to the current turn.
    let current_turn_boundary = plan.current_turn_boundary().cloned();
    assert_eq!(
        current_turn_boundary,
        Some(aiperf_core::model::exchange::endpoint::CurrentTurnBoundary::new(3)),
        "the authored single-turn row records its current-turn boundary"
    );
    let body = plan_body(plan);
    assert_eq!(
        body["input"].as_array().unwrap().len(),
        3,
        "user, assistant, user — the assistant turn survives: {body}"
    );

    // The oracle renders `build_messages([turns[-1]])` for a chained
    // request, so the WHOLE authored current row survives — including the
    // authored assistant item, which the server's previous live response is
    // not interchangeable with. Draining to the last assistant-shaped element
    // would keep only the trailing user item.
    let continued = aiperf_core::transport_http_wire::responses::with_previous_response_id(
        &serde_json::to_vec(&body).unwrap(),
        "resp_1",
        false,
        current_turn_boundary.as_ref(),
    )
    .unwrap();
    let continued: Value = serde_json::from_slice(&continued.body).unwrap();
    assert_eq!(continued["previous_response_id"], json!("resp_1"));
    assert_eq!(
        continued["input"].as_array().unwrap().len(),
        3,
        "the whole authored current row survives chaining: {continued}"
    );
}

/// vLLM serving a gpt-oss reasoning model returns a non-streaming reasoning
/// item with an empty `summary` and the reasoning carried as `content[]`
/// `reasoning_text` parts (ai-dynamo/aiperf#1477). The non-streaming arm must
/// retain those parts in `ResponseData::Reasoning.reasoning` — the same field
/// the streaming `response.reasoning_text.delta` arm fills — instead of
/// dropping them.
#[test]
fn responses_nonstreaming_retains_reasoning_text_content_parts() {
    // Reasoning followed by the visible message: reasoning is retained
    // alongside the answer text.
    let parsed = ResponsesEndpoint
        .parse_response(&ServerResponse::from_json(
            1,
            json!({"object":"response","output":[
                {"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"think"}]},
                {"type":"message","content":[{"type":"output_text","text":"answer"}]}
            ],"usage":{"output_tokens":9}}),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Reasoning {
            content: Some("answer".to_string()),
            reasoning: "think".to_string()
        })
    );

    // All-reasoning at the output cap (no message item): the response is
    // still content-bearing, so the record survives rather than collapsing
    // to a contentless one.
    let parsed = ResponsesEndpoint
        .parse_response(&ServerResponse::from_json(
            2,
            json!({"object":"response","output":[
                {"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"only reasoning"}]}
            ],"usage":{"output_tokens":4}}),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Reasoning {
            content: None,
            reasoning: "only reasoning".to_string()
        })
    );
}

/// Full reasoning and its summary describe the same tokens. When both are
/// present, retain only the full reasoning rather than counting it twice.
#[test]
fn responses_nonstreaming_reasoning_prefers_content_over_summary() {
    let parsed = ResponsesEndpoint
        .parse_response(&ServerResponse::from_json(
            1,
            json!({"object":"response","output":[
                {"type":"reasoning",
                 "summary":[{"type":"summary_text","text":"sum"}],
                 "content":[{"type":"reasoning_text","text":"raw"}]}
            ],"usage":{"output_tokens":4}}),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Reasoning {
            content: None,
            reasoning: "raw".to_string()
        })
    );
}

#[test]
fn responses_nonstreaming_reasoning_falls_back_per_item() {
    let parsed = ResponsesEndpoint
        .parse_response(&ServerResponse::from_json(
            1,
            json!({"object":"response","output":[
                {"type":"reasoning",
                 "summary":[{"type":"summary_text","text":"sum"}],
                 "content":[]},
                {"type":"reasoning",
                 "summary":[{"type":"summary_text","text":"ignored"}],
                 "content":[{"type":"reasoning_text","text":"raw"}]}
            ],"usage":{"output_tokens":4}}),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Reasoning {
            content: None,
            reasoning: "sumraw".to_string()
        })
    );
}

#[test]
fn responses_nonstreaming_reasoning_falls_back_without_non_empty_content_strings() {
    let parsed = ResponsesEndpoint
        .parse_response(&ServerResponse::from_json(
            1,
            json!({"object":"response","output":[
                {"type":"reasoning",
                 "summary":[{"type":"summary_text","text":"fallback"}],
                 "content":[
                     {"type":"reasoning_text","text":""},
                     {"type":"reasoning_text","text":17},
                     {"type":"reasoning_text","text":null},
                     {"type":"output_text","text":"not reasoning"}
                 ]}
            ],"usage":{"output_tokens":4}}),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Reasoning {
            content: None,
            reasoning: "fallback".to_string()
        })
    );
}

#[test]
fn responses_extract_response_data_dedups_streamed_output_text() {
    // A part that streamed via deltas: its terminal `done` must not
    // re-contribute the full text (that would double-count output tokens),
    // but must still surface an empty-text ParsedResponse at the `done`
    // timestamp so content-timing metrics see the same event count.
    let record = RequestRecord {
        responses: vec![
            ServerResponse::from_json(
                1,
                json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"Hel"}),
            ),
            ServerResponse::from_json(
                2,
                json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"lo"}),
            ),
            ServerResponse::from_json(
                3,
                json!({"type":"response.output_text.done","output_index":0,"content_index":0,"text":"Hello"}),
            ),
            // A sibling part that never streamed deltas: its `done` is the
            // sole carrier and must still contribute its full text.
            ServerResponse::from_json(
                4,
                json!({"type":"response.output_text.done","output_index":1,"content_index":0,"text":"World"}),
            ),
        ],
    };
    let parsed = ResponsesEndpoint.extract_response_data(&record).unwrap();
    assert_eq!(parsed.len(), 4);
    assert_eq!(
        parsed[0].data,
        Some(ResponseData::Text {
            text: "Hel".to_string()
        })
    );
    assert_eq!(
        parsed[1].data,
        Some(ResponseData::Text {
            text: "lo".to_string()
        })
    );
    // Deduped: empty text, not "Hello" again.
    assert_eq!(
        parsed[2].data,
        Some(ResponseData::Text {
            text: String::new()
        })
    );
    assert_eq!(parsed[2].perf_ns, 3);
    // Sole carrier: full text preserved.
    assert_eq!(
        parsed[3].data,
        Some(ResponseData::Text {
            text: "World".to_string()
        })
    );
}

#[test]
fn completions_and_embeddings_parse_policies() {
    let parsed = CompletionsEndpoint
        .parse_response(&ServerResponse::from_json(
            1,
            json!({"object":"text_completion","choices":[{"text":"done"}]}),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Text {
            text: "done".to_string()
        })
    );
    assert!(
        CompletionsEndpoint
            .parse_response(&ServerResponse::from_json(
                1,
                json!({"object":"proxy_error"})
            ))
            .unwrap()
            .is_none()
    );

    let parsed = EmbeddingsEndpoint
        .parse_response(&ServerResponse::from_json(
            1,
            json!({"data":[{"object":"embedding","embedding":[1.0,2.0]}]}),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Embeddings {
            embeddings: vec![vec![1.0, 2.0].into()]
        })
    );
    assert!(
        EmbeddingsEndpoint
            .parse_response(&ServerResponse::from_json(
                1,
                json!({"data":[{"object":"not_embedding"}]})
            ))
            .unwrap_err()
            .to_string()
            .contains("invalid list")
    );
}

#[test]
fn prepared_embeddings_bindings_preserve_degenerate_vectors() {
    let registry = EndpointRegistry::builtin().unwrap();
    for (id, body, expected) in [
        (
            "embeddings",
            json!({"data": [{"object": "embedding", "embedding": []}]}),
            vec![vec![]],
        ),
        (
            "chat_embeddings",
            json!({"data": [
                {"object": "embedding", "embedding": []},
                {"object": "other", "embedding": [2.0]},
            ]}),
            vec![vec![], vec![2.0]],
        ),
    ] {
        let endpoint = registry
            .prepare(
                &aiperf_core::registry::EndpointId::new(id).unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let parsed = endpoint
            .parse_response(&ServerResponse::from_json(1, body))
            .unwrap()
            .unwrap();
        assert_eq!(
            parsed.data,
            Some(ResponseData::Embeddings {
                embeddings: expected.into_iter().map(Into::into).collect(),
            }),
            "prepared {id} binding changed the parsed vector shape"
        );
    }
}

#[test]
fn payload_extraction_covers_items_tools_flat_and_pretokenized() {
    let payload = json!({
        "messages": [
            {"role":"user","content":[{"type":"text","text":"hi"},{"type":"image_url","image_url":{"url":"u"}}]},
            {"role":"assistant","content":"ok","tool_calls":[{"function":{"name":"fn","arguments":"{}"}}]}
        ],
        "tools": [{"type":"function","function":{"name":"tool","description":"desc","parameters":{"b":1,"a":2}}}],
        "input": ["should-not-double-count"]
    });
    let extracted = ChatEndpoint.extract_payload_inputs(&payload);
    assert_eq!(extracted.image_count, 1);
    assert_eq!(extracted.messages.as_ref().unwrap().len(), 2);
    // Replayed assistant `tool_calls` ride inside the rendered `messages` array,
    // so the chat template tokenizes them on the `texts` ISL path; routing them to
    // `tool_texts` as well would double-count them (see `walk_item_tool_calls`).
    assert!(extracted.texts.contains(&"fn".to_string()));
    assert!(extracted.texts.contains(&"{}".to_string()));
    assert!(!extracted.tool_texts.contains(&"fn".to_string()));
    // The `tools` schema is not part of any rendered message, so it is the tool
    // ledger's own content.
    assert!(
        extracted
            .tool_texts
            .contains(&"{\"b\":1,\"a\":2}".to_string())
    );
    assert!(
        !extracted
            .texts
            .contains(&"should-not-double-count".to_string())
    );

    assert_eq!(
        ChatEndpoint
            .extract_payload_inputs(&json!({"input": [[1,2,3], [4]]}))
            .pretokenised_token_count,
        4
    );
    assert_eq!(
        ChatEndpoint
            .extract_payload_inputs(&json!({"query":"q","passages":["p",{"text":"p2"}]}))
            .texts,
        vec!["q", "p", "p2"]
    );
}

#[test]
fn responses_extraction_counts_assistant_output_text_parts() {
    // Replayed multi-turn Responses payloads carry assistant history
    // as `output_text` parts; omitting them undercounts ISL exactly as the
    // oracle documents for its own PART_TYPES map.
    let payload = json!({
        "input": [
            {"type":"message","role":"user","content":[{"type":"input_text","text":"question"}]},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]},
            {"type":"message","role":"user","content":[{"type":"input_text","text":"followup"}]}
        ]
    });
    let extracted = ResponsesEndpoint.extract_payload_inputs(&payload);
    assert_eq!(
        extracted.texts,
        vec!["question", "answer", "followup"],
        "assistant output_text parts join the tokenisable text list"
    );
    assert_eq!(
        extracted.messages.unwrap(),
        vec![
            json!({"role":"user","content":"question"}),
            json!({"role":"assistant","content":"answer"}),
            json!({"role":"user","content":"followup"}),
        ],
        "assistant turns render into the templated messages"
    );
}

#[test]
fn responses_extraction_prepends_instructions() {
    let payload = json!({
        "instructions": [{"text":"sys"}],
        "input": [{"type":"message","role":"user","content":[{"type":"input_text","text":"hi"},{"type":"input_audio","input_audio":{}}]}]
    });
    let extracted = ResponsesEndpoint.extract_payload_inputs(&payload);
    assert_eq!(extracted.texts[0], "sys");
    assert_eq!(extracted.audio_count, 1);
    assert_eq!(
        extracted.messages.unwrap()[0],
        json!({"role":"system","content":"sys"})
    );
}
