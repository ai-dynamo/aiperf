// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Messages endpoint wire and behavior contracts.

use aiperf_core::endpoints::models::{Media, ModelEndpoint, RequestInfo, Turn};
use aiperf_core::endpoints::{
    Endpoint, EndpointConfig, EndpointRegistry, EndpointType, MessagesEndpoint, Modality,
    PreparedRequest, RawEndpointConfig,
};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint_models::RequestRecord;
use aiperf_core::model::exchange::endpoint_models::ResponseData;
use aiperf_core::model::exchange::endpoint_models::ServerResponse;
use aiperf_core::registry::registry_id::RegistryId;
use bytes::Bytes;
use serde_json::{Map, Value, json};

fn plan_body(plan: aiperf_core::segment_store::BodyPlan) -> Value {
    serde_json::from_slice(&plan.materialize_standalone().unwrap()).unwrap()
}

fn config(streaming: bool) -> EndpointConfig {
    EndpointRegistry::builtin()
        .unwrap()
        .validate_legacy_config(EndpointConfig {
            endpoint_type: EndpointType::Messages,
            urls: vec!["http://localhost:8000".into()],
            streaming,
            ..EndpointConfig::default()
        })
        .unwrap()
}

fn request(turns: Vec<Turn>, streaming: bool) -> RequestInfo {
    RequestInfo {
        model_endpoint: ModelEndpoint {
            primary_model_name: "test-model".into(),
            endpoint: config(streaming),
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
        texts: vec![Media::new(vec![text.into()])],
        ..Turn::default()
    }
}

fn response(perf_ns: u64, value: Value) -> ServerResponse {
    ServerResponse::from_json(perf_ns, value)
}

#[test]
fn simple_non_streaming_request_is_byte_exact() {
    let mut turn = text_turn("Hello!");
    turn.model = Some("claude-sonnet-4-20250514".into());
    let body = MessagesEndpoint
        .format_payload(&request(vec![turn], false))
        .unwrap()
        .materialize_standalone()
        .unwrap();
    assert_eq!(
        &body[..],
        br#"{"model":"claude-sonnet-4-20250514","messages":[{"role":"user","content":"Hello!"}],"max_tokens":1024}"#
            as &[u8]
    );
}

#[test]
fn extra_numeric_values_use_orjson_equivalent_wire_spelling() {
    let mut turn = text_turn("numbers");
    turn.extra_body = Some(Map::from_iter([(
        "values".into(),
        json!([0.2, 1e-7, 1e20, -0.0, 1.2345678901234567]),
    )]));
    let body = MessagesEndpoint
        .format_payload(&request(vec![turn], false))
        .unwrap()
        .materialize_standalone()
        .unwrap();
    assert_eq!(
        &body[..],
        br#"{"model":"test-model","messages":[{"role":"user","content":"numbers"}],"max_tokens":1024,"values":[0.2,1e-7,1e+20,-0.0,1.2345678901234567]}"#
            as &[u8]
    );
}

#[test]
fn authored_empty_raw_messages_is_a_noop_delta() {
    let mut turn = text_turn("must be rendered");
    turn.role = Some(String::new());
    turn.model = Some(String::new());
    turn.raw_messages = Some(Vec::new());
    let body = plan_body(
        MessagesEndpoint
            .format_payload(&request(vec![turn], false))
            .unwrap(),
    );
    assert_eq!(body["model"], "test-model");
    assert_eq!(body["messages"], json!([]));
}

#[test]
fn full_request_merge_order_and_omitted_false_stream_are_byte_exact() {
    let mut first = text_turn("first");
    first.raw_system = Some(vec![json!({
        "type":"text",
        "text":"system",
        "cache_control":{"type":"ephemeral"}
    })]);
    first.raw_tools = Some(vec![json!({
        "name":"lookup",
        "description":"look up",
        "input_schema":{"type":"object","properties":{"q":{"type":"string"}}}
    })]);
    let mut last = text_turn("second");
    last.model = Some("claude".into());
    last.max_tokens = Some(12);
    last.extra_body = Some(Map::from_iter([
        ("temperature".into(), json!(0.2)),
        ("top_k".into(), json!(7)),
    ]));
    let mut request = request(vec![first, last], false);
    request.user_context_message = Some("ctx".into());
    request.system_message = Some("custom system".into());
    request.model_endpoint.endpoint.extra = Some(Map::from_iter([
        ("temperature".into(), json!(0.8)),
        ("top_p".into(), json!(0.9)),
    ]));
    let bytes = MessagesEndpoint
        .format_payload(&request)
        .unwrap()
        .materialize_standalone()
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(body.get("stream").is_none());
    assert_eq!(body["temperature"], json!(0.2));
    assert_eq!(body["system"][1]["cache_control"]["type"], "ephemeral");
    assert_eq!(
        &bytes[..],
        br#"{"model":"claude","messages":[{"role":"user","content":"ctx"},{"role":"user","content":"first"},{"role":"user","content":"second"}],"max_tokens":12,"system":[{"type":"text","text":"custom system"},{"type":"text","text":"system","cache_control":{"type":"ephemeral"}}],"tools":[{"name":"lookup","description":"look up","input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}],"temperature":0.2,"top_p":0.9,"top_k":7}"#
            as &[u8]
    );
}

#[test]
fn conversation_system_prompt_leads_raw_system_without_losing_authored_blocks() {
    let authored_system = vec![
        json!({
            "type":"text",
            "text":"authored",
            "cache_control":{"type":"ephemeral"},
            "vendor_extension":{"retained":true}
        }),
        json!({"type":"text","text":"second"}),
    ];
    let mut turn = text_turn("hi");
    turn.raw_system = Some(authored_system.clone());
    let mut request = request(vec![turn], false);
    request.system_message = Some("verbatim system".into());

    let first = plan_body(MessagesEndpoint.format_payload(&request).unwrap());
    let second = plan_body(MessagesEndpoint.format_payload(&request).unwrap());

    assert_eq!(first, second);
    assert_eq!(
        first["system"],
        json!([
            {"type":"text","text":"verbatim system"},
            authored_system[0],
            authored_system[1]
        ])
    );
    assert_eq!(
        request.turns[0].raw_system.as_ref().unwrap(),
        &authored_system
    );
}

#[test]
fn raw_and_conversation_system_fallback_shapes_are_preserved() {
    let authored_system = vec![json!({
        "type":"text",
        "text":"authored",
        "cache_control":{"type":"ephemeral"}
    })];
    let mut raw_turn = text_turn("hi");
    raw_turn.raw_system = Some(authored_system.clone());

    let raw_only = plan_body(
        MessagesEndpoint
            .format_payload(&request(vec![raw_turn], false))
            .unwrap(),
    );
    assert_eq!(raw_only["system"], json!(authored_system));

    let mut conversation_only = request(vec![text_turn("hi")], false);
    conversation_only.system_message = Some("verbatim system".into());
    let conversation_only = plan_body(MessagesEndpoint.format_payload(&conversation_only).unwrap());
    assert_eq!(conversation_only["system"], "verbatim system");
}

#[test]
fn user_context_does_not_mask_authored_leading_system_hoisting() {
    let typed = |text| Turn {
        role: Some("system".into()),
        ..text_turn(text)
    };
    let raw = Turn {
        raw_messages: Some(vec![
            json!({"role":"system","content":"raw one"}),
            json!({"role":"system","content":[{"type":"text","text":"raw two","vendor_extension":{"kept":true}}]}),
            json!({"role":"user","content":"question"}),
        ]),
        ..Turn::default()
    };
    let lowered = Turn {
        lowered: Some(
            [
                Bytes::from_static(br#"{"role":"system","content":"lowered one"}"#),
                Bytes::from_static(
                    br#"{"role":"system","content":[{"type":"text","text":"lowered two","cache_control":{"type":"ephemeral"}}]}"#,
                ),
                Bytes::from_static(br#"{"role":"user","content":"question"}"#),
            ]
            .into_iter()
            .collect(),
        ),
        ..Turn::default()
    };
    let cases = [
        (
            "typed",
            vec![
                typed("typed one"),
                typed("typed two"),
                text_turn("question"),
            ],
            vec![
                json!({"type":"text","text":"typed one"}),
                json!({"type":"text","text":"typed two"}),
            ],
        ),
        (
            "raw",
            vec![raw],
            vec![
                json!({"type":"text","text":"raw one"}),
                json!({"type":"text","text":"raw two","vendor_extension":{"kept":true}}),
            ],
        ),
        (
            "lowered",
            vec![lowered],
            vec![
                json!({"type":"text","text":"lowered one"}),
                json!({"type":"text","text":"lowered two","cache_control":{"type":"ephemeral"}}),
            ],
        ),
    ];
    for (label, turns, hoisted) in cases {
        for host in [None, Some("host system")] {
            let mut request = request(turns.clone(), false);
            request.user_context_message = Some("ctx".into());
            request.system_message = host.map(str::to_owned);
            let body = plan_body(MessagesEndpoint.format_payload(&request).unwrap());
            let expected_system = host
                .into_iter()
                .map(|text| json!({"type":"text","text":text}))
                .chain(hoisted.iter().cloned())
                .collect::<Vec<_>>();
            assert_eq!(body["system"], json!(expected_system), "{label}: {host:?}");
            assert_eq!(
                body["messages"],
                json!([
                    {"role":"user","content":"ctx"},
                    {"role":"user","content":"question"}
                ]),
                "{label}: {host:?}"
            );
        }
    }

    let without_context = plan_body(
        MessagesEndpoint
            .format_payload(&request(
                vec![typed("leading"), text_turn("question")],
                false,
            ))
            .unwrap(),
    );
    assert_eq!(
        without_context["system"],
        json!([{"type":"text","text":"leading"}])
    );
    assert_eq!(
        without_context["messages"],
        json!([{"role":"user","content":"question"}])
    );

    let mut later_system = request(
        vec![
            typed("leading"),
            text_turn("question"),
            typed("later stays in messages"),
        ],
        false,
    );
    later_system.user_context_message = Some("ctx".into());
    let later_system = plan_body(MessagesEndpoint.format_payload(&later_system).unwrap());
    assert_eq!(
        later_system["system"],
        json!([{"type":"text","text":"leading"}])
    );
    assert_eq!(
        later_system["messages"],
        json!([
            {"role":"user","content":"ctx"},
            {"role":"user","content":"question"},
            {"role":"system","content":"later stays in messages"}
        ])
    );
}

#[test]
fn streaming_and_headers_match_messages_wire_contract() {
    let mut request = request(vec![text_turn("hi")], true);
    request.model_endpoint.endpoint.headers =
        aiperf_core::model::exchange::headers::HeaderList::from([
            ("anthropic-version", "custom-version"),
            ("anthropic-beta", "thinking"),
        ]);
    request.model_endpoint.endpoint.api_key = Some("sk-ant-test".into());
    let headers = MessagesEndpoint
        .format_headers(&request.model_endpoint.endpoint)
        .unwrap();
    assert_eq!(headers["x-api-key"], "sk-ant-test");
    assert_eq!(headers["anthropic-version"], "custom-version");
    assert_eq!(headers["content-type"], "application/json");
    assert!(!headers.contains_key("Authorization"));
    let debug = format!("{:?}", request.model_endpoint.endpoint);
    assert!(!debug.contains("sk-ant-test"));
    assert!(!debug.contains("thinking"));
    let serialized = serde_json::to_string(&request.model_endpoint.endpoint).unwrap();
    assert!(!serialized.contains("sk-ant-test"));
    assert!(!serialized.contains("anthropic-beta"));
    let body = plan_body(MessagesEndpoint.format_payload(&request).unwrap());
    assert_eq!(body["stream"], true);

    let mut empty_key = config(false);
    empty_key.api_key = Some(String::new());
    assert!(
        !MessagesEndpoint
            .format_headers(&empty_key)
            .unwrap()
            .contains_key("x-api-key")
    );
}

#[test]
fn image_shapes_and_unsupported_media_match_contract() {
    let mut turn = Turn {
        texts: vec![Media::new(vec!["describe".into()])],
        images: vec![Media::new(vec![
            "https://example/cat.jpg".into(),
            "data:image/png;base64,QUJD".into(),
            "data:;base64,REVG".into(),
        ])],
        ..Turn::default()
    };
    let body = plan_body(
        MessagesEndpoint
            .format_payload(&request(vec![turn.clone()], false))
            .unwrap(),
    );
    assert_eq!(
        body["messages"][0]["content"][1],
        json!({"type":"image","source":{"type":"url","url":"https://example/cat.jpg"}})
    );
    assert_eq!(
        body["messages"][0]["content"][2],
        json!({"type":"image","source":{"type":"base64","media_type":"image/png","data":"QUJD"}})
    );
    assert_eq!(
        body["messages"][0]["content"][3]["source"]["media_type"],
        "image/png"
    );
    turn.audios = vec![Media::new(vec!["wav,AA==".into()])];
    assert!(
        MessagesEndpoint
            .format_payload(&request(vec![turn.clone()], false))
            .unwrap_err()
            .to_string()
            .contains("does not support audio")
    );
    turn.audios.clear();
    turn.videos = vec![Media::new(vec!["https://example/video.mp4".into()])];
    assert!(
        MessagesEndpoint
            .format_payload(&request(vec![turn], false))
            .unwrap_err()
            .to_string()
            .contains("does not support video")
    );
}

#[test]
fn non_streaming_parse_uses_reasoning_text_tool_precedence() {
    let parsed = MessagesEndpoint
        .parse_response(&response(
            7,
            json!({
                "type":"message",
                "content":[
                    {"type":"thinking","thinking":"why"},
                    {"type":"text","text":"answer"},
                    {"type":"tool_use","name":"calc","input":{"a":1}}
                ],
                "usage":{"input_tokens":10,"output_tokens":4}
            }),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::Reasoning {
            content: Some("answer".into()),
            reasoning: "why".into(),
        })
    );
    assert_eq!(parsed.usage.unwrap()["input_tokens"], 10);

    let parsed = MessagesEndpoint
        .parse_response(&response(
            8,
            json!({
                "type":"message",
                "content":[
                    {"type":"text","text":"calling"},
                    {"type":"tool_use","name":"calc","input":{"a":1}}
                ]
            }),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(
        parsed.data,
        Some(ResponseData::ToolCall {
            tool_call_text: "calc{\"a\":1}".into(),
            content: Some("calling".into()),
        })
    );

    let parsed = MessagesEndpoint
        .parse_response(&response(
            9,
            json!({
                "type":"message",
                "content":[{"type":"text","text":"answer"}],
                "usage":{}
            }),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(parsed.usage, Some(json!({})));
}

#[test]
fn streaming_event_map_includes_text_reasoning_tool_and_usage() {
    let cases = [
        (
            json!({"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}),
            Some(ResponseData::Text { text: "hi".into() }),
        ),
        (
            json!({"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"why"}}),
            Some(ResponseData::Reasoning {
                content: None,
                reasoning: "why".into(),
            }),
        ),
        (
            json!({"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{\"q\":"}}),
            Some(ResponseData::ToolCall {
                tool_call_text: "{\"q\":".into(),
                content: None,
            }),
        ),
    ];
    for (index, (event, expected)) in cases.into_iter().enumerate() {
        let parsed = MessagesEndpoint
            .parse_response(&response(index as u64 + 1, event))
            .unwrap()
            .unwrap();
        assert_eq!(parsed.data, expected);
    }
    for event in [
        json!({"type":"ping"}),
        json!({"type":"content_block_start"}),
        json!({"type":"content_block_stop"}),
        json!({"type":"content_block_delta","delta":{"type":"signature_delta","signature":"sig"}}),
        json!({"type":"message_stop"}),
        // No error/type/message fields: exercises the "<missing>" logging fallback.
        json!({"type":"error"}),
        json!({"type":"error","error":{"type":"overloaded_error","message":"try again"}}),
        // Unknown event/delta types are dropped, not treated as errors.
        json!({"type":"some_future_event"}),
        json!({"type":"content_block_delta","delta":{"type":"some_future_delta"}}),
    ] {
        assert!(
            MessagesEndpoint
                .parse_response(&response(1, event))
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn docs_split_streaming_usage_is_folded_into_final_usage() {
    let record = RequestRecord {
        responses: vec![
            response(
                1,
                json!({"type":"message_start","message":{"usage":{"input_tokens":25,"cache_read_input_tokens":7,"output_tokens":1}}}),
            ),
            response(
                2,
                json!({"type":"message_delta","usage":{"output_tokens":15}}),
            ),
        ],
    };
    let parsed = MessagesEndpoint.extract_response_data(&record).unwrap();
    let final_usage = parsed.last().unwrap().usage.as_ref().unwrap();
    assert_eq!(
        serde_json::to_vec(final_usage).unwrap(),
        br#"{"output_tokens":15,"input_tokens":25,"cache_read_input_tokens":7}"#
    );
}

#[test]
fn non_string_type_field_is_treated_as_unknown_event_not_an_error() {
    // Python's parse_response dispatches on any
    // non-null `type` value; a non-string value never equals any EventType
    // member, falls through to `case _:`, and returns None. A missing
    // `type` field also returns None. Both shapes must behave the same way
    // in Rust: no panic, no error, no parsed response.
    for value in [json!({"type": 7}), json!({"type": null}), json!({})] {
        let parsed = MessagesEndpoint
            .parse_response(&response(1, value))
            .unwrap();
        assert_eq!(parsed, None);
    }
}

#[test]
fn payload_extraction_covers_system_tools_history_and_anthropic_images() {
    let payload = json!({
        "system":[{"type":"text","text":"first"},"second"],
        "messages":[
            {"role":"user","content":[{"type":"text","text":"ask"},{"type":"image","source":{"type":"url","url":"u"}},{"type":"image_url"}]},
            {"role":"assistant","content":[{"type":"tool_use","name":"calc","input":{"b":2,"a":1}}]},
            {"role":"user","content":[{"type":"tool_result","content":[{"type":"text","text":"done"}]}]}
        ],
        "tools":[{"name":"calc","description":"calculate","input_schema":{"type":"object","properties":{"x":{"type":"number"}}}}]
    });
    let extracted = MessagesEndpoint.extract_payload_inputs(&payload);
    let schema = "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"number\"}}}";
    let tools = [
        "calc",
        "calculate",
        schema,
        "calc",
        "{\"b\":2,\"a\":1}",
        "done",
    ];
    assert_eq!(extracted.tool_texts, tools);
    assert_eq!(
        extracted.texts,
        ["first", "second", "ask"]
            .into_iter()
            .chain(tools)
            .collect::<Vec<_>>()
    );
    assert_eq!(extracted.image_count, 1);
    assert_eq!(
        extracted.messages,
        Some(vec![
            json!({"role":"system","content":"firstsecond"}),
            json!({"role":"user","content":"ask"}),
            json!({"role":"assistant","content":""}),
            json!({"role":"user","content":""}),
        ])
    );
}

#[test]
fn tool_result_images_match_between_full_and_compiled_extraction() {
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint = registry
        .prepare(
            &RegistryId::new("messages").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let image = || json!({"type":"image","source":{"type":"url","url":"https://example.invalid/image.png"}});
    for (parent_type, nested, direct, expected) in [
        ("tool_result", vec![image()], vec![], 1),
        ("TOOL_RESULT", vec![image(), image()], vec![image()], 3),
        ("TOOL-RESULT", vec![image()], vec![], 1),
        (
            "tool-result",
            vec![
                json!({"type":"Image"}),
                json!({"type":"image_url"}),
                json!({"type":"input_image"}),
                json!({"type":"audio"}),
                json!({"type":"video"}),
                json!({"type":"text","text":"done","nested":{"type":"image"}}),
            ],
            vec![json!({"type":"audio"}), json!({"type":"video"})],
            0,
        ),
    ] {
        let mut content = vec![json!({
            "type":parent_type,
            "tool_use_id":"tool-1",
            "content":nested,
        })];
        content.extend(direct);
        let turns = [Turn {
            raw_messages: Some(vec![json!({"role":"user","content":content})]),
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "test-model",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let body = plan_body(endpoint.format_payload(&request).unwrap());
        let extracted = MessagesEndpoint.extract_payload_inputs(&body);
        assert_eq!(extracted.image_count, expected, "{parent_type}: {body}");
        assert_eq!(extracted.audio_count, 0, "{parent_type}: {body}");
        assert_eq!(extracted.video_count, 0, "{parent_type}: {body}");
        assert_eq!(
            endpoint
                .compile_body_program(&request)
                .unwrap()
                .image_count(endpoint.as_ref()),
            extracted.owns_image_count.then_some(extracted.image_count),
            "compiled Messages media must agree with full extraction: {body}"
        );
    }
}

#[test]
fn system_extraction_preserves_admission_order_and_bare_entries() {
    for (system, bare, normalized) in [
        (json!(" first "), vec![" first "], Some(" first ")),
        (
            json!(["first", "", null, 7, {"type":"TEXT","text":" second ","cache_control":{"type":"ephemeral"}},
                {"type":"image","text":"skip"}, {"type":"text","text":""}, {"text":"skip"}, {"type":"text","text":7}]),
            vec!["first", " second "],
            Some("first second "),
        ),
        (json!(""), vec![], None),
        (json!(null), vec![], None),
        (json!([]), vec![], None),
        (json!({"text":"skip"}), vec![], None),
    ] {
        let payload = json!({"system":system,"messages":[{"role":"user","content":"ask"}]});
        let before = payload.clone();
        let extracted = MessagesEndpoint.extract_payload_inputs(&payload);
        assert_eq!(extracted.texts, [bare.clone(), vec!["ask"]].concat());
        assert!(extracted.tool_texts.is_empty());
        let mut expected = vec![];
        if let Some(content) = normalized {
            expected.push(json!({"role":"system","content":content}));
        }
        expected.push(json!({"role":"user","content":"ask"}));
        assert_eq!(extracted.messages, Some(expected));
        assert_eq!(payload, before);
        for messages in [None, Some(json!([])), Some(json!(["not a message"]))] {
            let mut payload = json!({"system":system});
            if let Some(messages) = messages {
                payload["messages"] = messages;
            }
            let extracted = MessagesEndpoint.extract_payload_inputs(&payload);
            assert_eq!(extracted.texts, bare);
            assert!(extracted.messages.is_none());
            assert!(extracted.tool_texts.is_empty());
        }
    }
    let absent = MessagesEndpoint
        .extract_payload_inputs(&json!({"messages":[{"role":"user","content":"ask"}]}));
    assert_eq!(absent.texts, ["ask"]);
    assert_eq!(
        absent.messages,
        Some(vec![json!({"role":"user","content":"ask"})])
    );
}

#[test]
fn assistant_replay_reassembles_thinking_signature_text_tool_and_unknown_fields() {
    let record = RequestRecord {
        responses: vec![
            response(
                1,
                json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}),
            ),
            response(
                2,
                json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"think"}}),
            ),
            response(
                3,
                json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig"}}),
            ),
            response(
                4,
                json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"answer"}}),
            ),
            response(
                5,
                json!({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"t1","name":"Bash","input":{},"caller":{"type":"direct"}}}),
            ),
            response(
                6,
                json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"command\":"}}),
            ),
            response(
                7,
                json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\"ls\"}"}}),
            ),
        ],
    };
    let turn = MessagesEndpoint
        .build_assistant_turn(&record)
        .unwrap()
        .unwrap();
    let content = turn.raw_messages.unwrap().remove(0)["content"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(
        content[0],
        json!({"type":"thinking","thinking":"think","signature":"sig"})
    );
    assert_eq!(content[1], json!({"type":"text","text":"answer"}));
    assert_eq!(content[2]["input"], json!({"command":"ls"}));
    assert_eq!(content[2]["caller"], json!({"type":"direct"}));
}

#[test]
fn scalar_indices_reassemble_streamed_thinking_and_tool_calls() {
    for index in [
        json!(2.5),
        json!("slot"),
        json!(true),
        json!(1.0),
        json!(u64::MAX),
    ] {
        let record = RequestRecord {
            responses: vec![
                response(
                    1,
                    json!({"type":"content_block_start","index":index,"content_block":{"type":"thinking","thinking":"","signature":""}}),
                ),
                response(
                    2,
                    json!({"type":"content_block_delta","index":index,"delta":{"type":"thinking_delta","thinking":"thought"}}),
                ),
                response(
                    3,
                    json!({"type":"content_block_delta","index":index,"delta":{"type":"signature_delta","signature":"sig"}}),
                ),
                response(
                    4,
                    json!({"type":"content_block_start","index":index,"content_block":{"type":"tool_use","id":"t1","name":"Bash"}}),
                ),
                response(
                    5,
                    json!({"type":"content_block_delta","index":index,"delta":{"type":"input_json_delta","partial_json":"{\"command\":\"ls\"}"}}),
                ),
            ],
        };
        let turn = MessagesEndpoint
            .build_assistant_turn(&record)
            .unwrap()
            .unwrap();
        let raw_messages = turn.raw_messages.unwrap();
        let content = raw_messages[0]["content"].as_array().unwrap();
        assert_eq!(
            content[0],
            json!({"type":"thinking","thinking":"thought","signature":"sig"}),
            "index: {index}"
        );
        assert_eq!(
            content[1]["input"],
            json!({"command":"ls"}),
            "index: {index}"
        );
    }
}

#[test]
fn scalar_indices_keep_python_sorted_replay_order() {
    let record = RequestRecord {
        responses: vec![
            response(
                1,
                json!({"type":"content_block_start","index":"z","content_block":{"type":"tool_use","name":"first"}}),
            ),
            response(
                2,
                json!({"type":"content_block_delta","index":"z","delta":{"type":"input_json_delta","partial_json":"{\"order\":1}"}}),
            ),
            response(
                3,
                json!({"type":"content_block_start","index":"a","content_block":{"type":"tool_use","name":"second"}}),
            ),
            response(
                4,
                json!({"type":"content_block_delta","index":"a","delta":{"type":"input_json_delta","partial_json":"{\"order\":2}"}}),
            ),
        ],
    };
    let turn = MessagesEndpoint
        .build_assistant_turn(&record)
        .unwrap()
        .unwrap();
    let raw_messages = turn.raw_messages.unwrap();
    let content = raw_messages[0]["content"].as_array().unwrap();
    assert_eq!(content[0]["name"], "second");
    assert_eq!(content[0]["input"], json!({"order":2}));
    assert_eq!(content[1]["name"], "first");
    assert_eq!(content[1]["input"], json!({"order":1}));
}

#[test]
fn absent_null_and_unhashable_indices_do_not_attach_deltas() {
    for index in [json!(null), json!([]), json!({"unexpected":"shape"})] {
        let record = RequestRecord {
            responses: vec![
                response(
                    1,
                    json!({"type":"content_block_start","index":index,"content_block":{"type":"tool_use","id":"t1","name":"Bash"}}),
                ),
                response(
                    2,
                    json!({"type":"content_block_delta","index":index,"delta":{"type":"input_json_delta","partial_json":"{\"command\":\"ls\"}"}}),
                ),
            ],
        };
        let turn = MessagesEndpoint
            .build_assistant_turn(&record)
            .unwrap()
            .unwrap();
        assert_eq!(
            turn.raw_messages.unwrap()[0]["content"][0]["input"],
            json!({}),
            "index: {index}"
        );
    }
}

#[test]
fn boolean_and_integral_float_indices_share_python_numeric_keys() {
    let record = RequestRecord {
        responses: vec![
            response(
                1,
                json!({"type":"content_block_start","index":true,"content_block":{"type":"tool_use","id":"t1","name":"Bash"}}),
            ),
            response(
                2,
                json!({"type":"content_block_delta","index":1.0,"delta":{"type":"input_json_delta","partial_json":"{\"ok\":true}"}}),
            ),
        ],
    };
    let turn = MessagesEndpoint
        .build_assistant_turn(&record)
        .unwrap()
        .unwrap();
    assert_eq!(
        turn.raw_messages.unwrap()[0]["content"][0]["input"],
        json!({"ok":true})
    );
}

#[test]
fn text_only_replay_falls_back_to_plain_turn_and_metadata_is_registered() {
    let record = RequestRecord {
        responses: vec![response(
            1,
            json!({"type":"message","content":[{"type":"text","text":"hello"}]}),
        )],
    };
    let turn = MessagesEndpoint
        .build_assistant_turn(&record)
        .unwrap()
        .unwrap();
    assert!(turn.raw_messages.is_none());
    assert_eq!(turn.texts[0].contents, ["hello"]);
    let metadata = MessagesEndpoint.descriptor();
    assert_eq!(metadata.endpoint_path, Some("/v1/messages"));
    assert!(metadata.supports_streaming);
    assert!(metadata.input_modalities.contains(&Modality::Image));
    assert!(!metadata.input_modalities.contains(&Modality::Audio));
}
