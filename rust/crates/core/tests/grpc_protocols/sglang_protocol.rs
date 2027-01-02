// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire fixtures are ground truth from the upstream proto: regenerate all of
//! them with `gen_sglang_runtime_v1_fixtures.py` against a checkout whose
//! proto digest equals [`UPSTREAM_PROTO_SHA256`].

use aiperf_core::grpc_protocols::GrpcMethodCardinality;
use aiperf_core::grpc_protocols::sglang::{
    DisaggregatedParams, GENERATE_METHOD, GenerateRequest, GenerateResponse, GuidedDecoding,
    HEALTH_CHECK_METHOD, HealthCheckRequest, HealthCheckResponse, KvHintAction, KvHintsEnvelope,
    SamplingParams, TEXT_GENERATE_METHOD, TextGenerateRequest, TextGenerateResponse,
    UPSTREAM_PROTO_SHA256, guided_decoding,
};
use prost::Message;
use prost_types::{Struct, Value, value};

fn field_numbers(bytes: &[u8]) -> Vec<u32> {
    let mut numbers = Vec::new();
    let mut offset = 0;
    while offset < bytes.len() {
        let (key, consumed) = decode_varint(&bytes[offset..]);
        offset += consumed;
        numbers.push((key >> 3) as u32);
        match key & 7 {
            0 => offset += decode_varint(&bytes[offset..]).1,
            1 => offset += 8,
            2 => {
                let (length, consumed) = decode_varint(&bytes[offset..]);
                offset += consumed + length as usize;
            }
            5 => offset += 4,
            wire_type => panic!("unsupported protobuf wire type {wire_type}"),
        }
    }
    numbers
}

fn decode_varint(bytes: &[u8]) -> (u64, usize) {
    let mut value = 0;
    for (index, byte) in bytes.iter().copied().enumerate() {
        value |= u64::from(byte & 0x7f) << (index * 7);
        if byte & 0x80 == 0 {
            return (value, index + 1);
        }
    }
    panic!("truncated protobuf varint")
}

#[test]
fn rpc_descriptors_pin_sglang_paths_and_cardinality() {
    assert_eq!(
        GENERATE_METHOD.path(),
        "/sglang.runtime.v1.SglangService/Generate"
    );
    assert_eq!(
        GENERATE_METHOD.cardinality(),
        GrpcMethodCardinality::ServerStreaming
    );
    assert_eq!(
        TEXT_GENERATE_METHOD.path(),
        "/sglang.runtime.v1.SglangService/TextGenerate"
    );
    assert_eq!(
        TEXT_GENERATE_METHOD.cardinality(),
        GrpcMethodCardinality::ServerStreaming
    );
    assert_eq!(
        HEALTH_CHECK_METHOD.path(),
        "/sglang.runtime.v1.SglangService/HealthCheck"
    );
    assert_eq!(
        HEALTH_CHECK_METHOD.cardinality(),
        GrpcMethodCardinality::Unary
    );
}

#[test]
fn generation_messages_match_fixed_protobuf_fixtures() {
    const REQUEST_FIXTURE: &[u8] = &[
        0x0a, 0x02, 0x07, 0x08, 0x18, 0x01, 0x3a, 0x05, b'r', b'e', b'q', b'-', b'1',
    ];
    const RESPONSE_FIXTURE: &[u8] = &[0x0a, 0x02, 0x09, 0x0a, 0x18, 0x01];

    let request = GenerateRequest::decode(REQUEST_FIXTURE).expect("fixed GenerateRequest fixture");
    assert_eq!(request.input_ids, [7, 8]);
    assert_eq!(request.stream, Some(true));
    assert_eq!(request.rid.as_deref(), Some("req-1"));
    assert_eq!(request.encode_to_vec(), REQUEST_FIXTURE);

    let response =
        GenerateResponse::decode(RESPONSE_FIXTURE).expect("fixed GenerateResponse fixture");
    assert_eq!(response.output_ids, [9, 10]);
    assert!(response.finished);
    assert_eq!(response.encode_to_vec(), RESPONSE_FIXTURE);
}

#[test]
fn text_and_health_messages_match_fixed_protobuf_fixtures() {
    const TEXT_REQUEST_FIXTURE: &[u8] = &[
        0x0a, 0x02, b'h', b'i', 0x18, 0x01, 0x42, 0x05, b'r', b'e', b'q', b'-', b'2',
    ];
    const TEXT_RESPONSE_FIXTURE: &[u8] = &[0x0a, 0x02, b'o', b'k', 0x18, 0x01];
    const HEALTH_RESPONSE_FIXTURE: &[u8] = &[0x08, 0x01];

    let request = TextGenerateRequest::decode(TEXT_REQUEST_FIXTURE)
        .expect("fixed TextGenerateRequest fixture");
    assert_eq!(request.text, "hi");
    assert_eq!(request.stream, Some(true));
    assert_eq!(request.rid.as_deref(), Some("req-2"));
    assert_eq!(request.encode_to_vec(), TEXT_REQUEST_FIXTURE);

    let response = TextGenerateResponse::decode(TEXT_RESPONSE_FIXTURE)
        .expect("fixed TextGenerateResponse fixture");
    assert_eq!(response.text, "ok");
    assert!(response.finished);
    assert_eq!(response.encode_to_vec(), TEXT_RESPONSE_FIXTURE);

    assert_eq!(HealthCheckRequest {}.encode_to_vec(), Vec::<u8>::new());
    let health = HealthCheckResponse::decode(HEALTH_RESPONSE_FIXTURE)
        .expect("fixed HealthCheckResponse fixture");
    assert!(health.healthy);
    assert_eq!(health.encode_to_vec(), HEALTH_RESPONSE_FIXTURE);
}

#[test]
fn generation_extensions_match_upstream_protoc_bytes() {
    // Bytes produced by `protoc` bindings generated from upstream
    // `proto/sglang/runtime/v1/sglang.proto` (sgl-project/sglang main, digest
    // 3e7a78c9d2327530ea22369b2c6159886f720a9887d41a4f2983aebe7f257d2f).
    const GENERATE_REQUEST_EXTENSIONS: &[u8] = &[
        0x0a, 0x02, 0x07, 0x08, 0x18, 0x01, 0x3a, 0x05, b'r', b'e', b'q', b'-', b'1', 0x8a, 0x01,
        0x27, 0x0a, 0x01, b'1', 0x12, 0x05, b'm', b's', b'g', b'-', b'1', 0x1a, 0x1b, 0x0a, 0x05,
        b'a', b'c', b't', b'-', b'1', 0x12, 0x03, b'p', b'i', b'n', 0x1a, 0x01, b'2', 0x22, 0x0a,
        0x0a, 0x08, 0x0a, 0x01, b'k', 0x12, 0x03, 0x1a, 0x01, b'v', 0x90, 0x01, 0x01, 0x9a, 0x01,
        0x03, b'i', b'm', b'g', 0xa2, 0x01, 0x03, b'v', b'i', b'd', 0xaa, 0x01, 0x03, b'a', b'u',
        b'd',
    ];
    const TEXT_GENERATE_REQUEST_EXTENSIONS: &[u8] = &[
        0x0a, 0x02, b'h', b'i', 0x18, 0x01, b'B', 0x05, b'r', b'e', b'q', b'-', b'2', 0x92, 0x01,
        0x27, 0x0a, 0x01, b'1', 0x12, 0x05, b'm', b's', b'g', b'-', b'1', 0x1a, 0x1b, 0x0a, 0x05,
        b'a', b'c', b't', b'-', b'1', 0x12, 0x03, b'p', b'i', b'n', 0x1a, 0x01, b'2', 0x22, 0x0a,
        0x0a, 0x08, 0x0a, 0x01, b'k', 0x12, 0x03, 0x1a, 0x01, b'v',
    ];
    const GENERATE_RESPONSE_EXTENSIONS: &[u8] =
        &[0x0a, 0x01, 0x09, 0x18, 0x01, 0x22, 0x02, b'o', b'k'];
    const KV_HINTS_ENVELOPE: &[u8] = &[
        0x0a, 0x01, b'1', 0x12, 0x05, b'm', b's', b'g', b'-', b'1', 0x1a, 0x1b, 0x0a, 0x05, b'a',
        b'c', b't', b'-', b'1', 0x12, 0x03, b'p', b'i', b'n', 0x1a, 0x01, b'2', 0x22, 0x0a, 0x0a,
        0x08, 0x0a, 0x01, b'k', 0x12, 0x03, 0x1a, 0x01, b'v',
    ];

    let kv_hints = KvHintsEnvelope {
        protocol_version: "1".into(),
        message_id: "msg-1".into(),
        actions: vec![KvHintAction {
            action_id: "act-1".into(),
            action_type: "pin".into(),
            action_version: "2".into(),
            payload: Some(Struct {
                fields: std::collections::BTreeMap::from([(
                    "k".to_string(),
                    Value {
                        kind: Some(value::Kind::StringValue("v".into())),
                    },
                )]),
            }),
        }],
    };

    let request = GenerateRequest {
        input_ids: vec![7, 8],
        stream: Some(true),
        rid: Some("req-1".into()),
        kv_hints: Some(kv_hints.clone()),
        return_text: Some(true),
        image_data: vec!["img".into()],
        video_data: vec!["vid".into()],
        audio_data: vec!["aud".into()],
        ..GenerateRequest::default()
    };
    assert_eq!(request.encode_to_vec(), GENERATE_REQUEST_EXTENSIONS);
    assert_eq!(
        GenerateRequest::decode(GENERATE_REQUEST_EXTENSIONS).expect("upstream GenerateRequest"),
        request
    );

    let text_request = TextGenerateRequest {
        text: "hi".into(),
        stream: Some(true),
        rid: Some("req-2".into()),
        kv_hints: Some(kv_hints.clone()),
        ..TextGenerateRequest::default()
    };
    assert_eq!(
        text_request.encode_to_vec(),
        TEXT_GENERATE_REQUEST_EXTENSIONS
    );
    assert_eq!(
        TextGenerateRequest::decode(TEXT_GENERATE_REQUEST_EXTENSIONS)
            .expect("upstream TextGenerateRequest"),
        text_request
    );

    let response = GenerateResponse {
        output_ids: vec![9],
        finished: true,
        text: Some("ok".into()),
        ..GenerateResponse::default()
    };
    assert_eq!(response.encode_to_vec(), GENERATE_RESPONSE_EXTENSIONS);
    assert_eq!(
        GenerateResponse::decode(GENERATE_RESPONSE_EXTENSIONS).expect("upstream GenerateResponse"),
        response
    );

    assert_eq!(kv_hints.encode_to_vec(), KV_HINTS_ENVELOPE);
    assert_eq!(
        KvHintsEnvelope::decode(KV_HINTS_ENVELOPE).expect("upstream KVHintsEnvelope"),
        kv_hints
    );
}

#[test]
fn authored_dto_field_numbers_match_the_pinned_schema() {
    let kv_hints = KvHintsEnvelope {
        protocol_version: "v1".into(),
        message_id: "message".into(),
        actions: Vec::new(),
    };
    let sampling = SamplingParams {
        temperature: Some(1.0),
        top_p: Some(1.0),
        top_k: Some(1),
        min_p: Some(1.0),
        frequency_penalty: Some(1.0),
        presence_penalty: Some(1.0),
        repetition_penalty: Some(1.0),
        max_new_tokens: Some(1),
        min_new_tokens: Some(1),
        stop: vec!["stop".into()],
        stop_token_ids: vec![1],
        ignore_eos: Some(true),
        n: Some(1),
        json_schema: Some("{}".into()),
        regex: Some(".*".into()),
        seed: Some(1),
        guided_decoding: Some(GuidedDecoding {
            constraint: Some(guided_decoding::Constraint::Regex(".*".into())),
        }),
    };
    assert_eq!(
        field_numbers(&sampling.encode_to_vec()),
        (1..=17).collect::<Vec<_>>()
    );

    let request = GenerateRequest {
        input_ids: vec![1],
        sampling_params: Some(sampling.clone()),
        stream: Some(true),
        return_logprob: Some(true),
        top_logprobs_num: Some(1),
        logprob_start_len: Some(1),
        rid: Some("rid".into()),
        lora_path: Some("lora".into()),
        routing_key: Some("route".into()),
        routed_dp_rank: Some(1),
        trace_headers: std::collections::HashMap::from([("traceparent".into(), "00-abc".into())]),
        session_id: Some("session".into()),
        disaggregated_params: Some(DisaggregatedParams {
            bootstrap_host: "host".into(),
            bootstrap_port: 1,
            bootstrap_room: 1,
        }),
        priority: Some(1),
        require_reasoning: Some(true),
        max_thinking_tokens: Some(1),
        kv_hints: Some(kv_hints.clone()),
        return_text: Some(true),
        image_data: vec!["image".into()],
        video_data: vec!["video".into()],
        audio_data: vec!["audio".into()],
    };
    assert_eq!(
        field_numbers(&request.encode_to_vec()),
        (1..=21).collect::<Vec<_>>()
    );

    let text = TextGenerateRequest {
        text: "prompt".into(),
        sampling_params: Some(sampling),
        stream: Some(true),
        return_logprob: Some(true),
        top_logprobs_num: Some(1),
        logprob_start_len: Some(1),
        return_text_in_logprobs: Some(true),
        rid: Some("rid".into()),
        lora_path: Some("lora".into()),
        routing_key: Some("route".into()),
        routed_dp_rank: Some(1),
        trace_headers: std::collections::HashMap::from([("traceparent".into(), "00-abc".into())]),
        session_id: Some("session".into()),
        disaggregated_params: Some(DisaggregatedParams {
            bootstrap_host: "host".into(),
            bootstrap_port: 1,
            bootstrap_room: 1,
        }),
        priority: Some(1),
        require_reasoning: Some(true),
        max_thinking_tokens: Some(1),
        kv_hints: Some(kv_hints.clone()),
    };
    assert_eq!(
        field_numbers(&text.encode_to_vec()),
        (1..=18).collect::<Vec<_>>()
    );

    let envelope = KvHintsEnvelope {
        protocol_version: "v1".into(),
        message_id: "message".into(),
        actions: vec![KvHintAction {
            action_id: "action".into(),
            action_type: "pin".into(),
            action_version: "1".into(),
            payload: Some(Struct::default()),
        }],
    };
    assert_eq!(
        field_numbers(&envelope.encode_to_vec()),
        (1..=3).collect::<Vec<_>>()
    );
    assert_eq!(
        field_numbers(&envelope.actions[0].encode_to_vec()),
        (1..=4).collect::<Vec<_>>()
    );
}

#[test]
fn pinned_digest_agrees_across_crate_runner_and_generator() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for rel in [
        "tools/run-sglang-runtime-v1-official.sh",
        "tools/gen_sglang_runtime_v1_fixtures.py",
    ] {
        let text = std::fs::read_to_string(root.join(rel))
            .unwrap_or_else(|error| panic!("read {rel}: {error}"));
        assert!(
            text.lines()
                .any(|line| line.contains('=') && line.contains(UPSTREAM_PROTO_SHA256)),
            "{rel} must pin the runtime.v1 proto digest {UPSTREAM_PROTO_SHA256} in an assignment"
        );
    }
}
