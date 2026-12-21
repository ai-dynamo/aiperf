// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang runtime.v1 endpoint-to-protobuf replay contracts.

use std::collections::BTreeMap;

use aiperf_core::endpoints::models::{Media, Turn};
use aiperf_core::endpoints::{
    EndpointRegistry, PreparedEndpoint, PreparedGrpcOperation, PreparedRequest, RawCapturePolicy,
    RawEndpointConfig,
};
use aiperf_core::grpc_protocols::sglang::{
    GenerateRequest, GenerateResponse, SamplingParams, TextGenerateRequest, TextGenerateResponse,
};
use aiperf_core::grpc_protocols::{GrpcResponseFrame, GrpcStatusFacts, GrpcTransportEnd};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::EndpointId;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use bytes::Bytes;
use prost::Message;
use serde_json::{Map, json};
use uuid::Uuid;

fn prepared_endpoint(id: &str, temperature: f64) -> Box<dyn PreparedEndpoint> {
    EndpointRegistry::builtin()
        .expect("built-in endpoint registry")
        .prepare(
            &EndpointId::new(id).expect("valid endpoint id"),
            RawEndpointConfig {
                streaming: true,
                extra: Some(Map::from_iter([
                    ("stream_output_mode".into(), json!("cumulative")),
                    (
                        "sampling_params".into(),
                        json!({"temperature": temperature, "max_new_tokens": 999}),
                    ),
                ])),
                ..RawEndpointConfig::default()
            },
        )
        .expect("SGLang endpoint prepares")
}

fn operation(
    endpoint: &dyn PreparedEndpoint,
    turns: &[Turn],
    system: Option<&str>,
    context: Option<&str>,
    request_id: Uuid,
) -> PreparedGrpcOperation {
    let request = PreparedRequest::new(
        "unused-model",
        turns,
        system.map(Into::into),
        context,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint
        .format_payload(&request)
        .expect("SGLang request formats");
    endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            request_id,
            RawCapturePolicy::Disabled,
        )
        .expect("SGLang endpoint lowers its protobuf operation")
}

fn decoded_generate_request(operation: &PreparedGrpcOperation) -> GenerateRequest {
    GenerateRequest::decode(operation.request().messages()[0].clone())
        .expect("Generate protobuf decodes")
}

fn decoded_text_generate_request(operation: &PreparedGrpcOperation) -> TextGenerateRequest {
    TextGenerateRequest::decode(operation.request().messages()[0].clone())
        .expect("TextGenerate protobuf decodes")
}

fn captured_turn<M: Message>(
    operation: PreparedGrpcOperation,
    responses: impl IntoIterator<Item = M>,
) -> Turn {
    let (_, _, _, mut sequence) = operation.into_parts();
    for response in responses {
        sequence
            .decode(&GrpcResponseFrame::new(
                0,
                Bytes::from(response.encode_to_vec()),
            ))
            .expect("SGLang stream response decodes");
    }
    sequence
        .finish(GrpcTransportEnd {
            status: GrpcStatusFacts {
                code: 0,
                message: String::new(),
                details: Bytes::new(),
                http_status: 200,
            },
            response_metadata: BTreeMap::new(),
            trailers: BTreeMap::new(),
        })
        .expect("SGLang stream completes")
        .assistant_turn
        .expect("finished SGLang output is captured")
}

// Catches loss of captured token output during the second request and either
// endpoint/turn sampling_params overriding the typed per-turn max_tokens.
#[test]
fn generate_two_turn_replay_encodes_exact_first_and_second_protobuf_requests() {
    let endpoint = prepared_endpoint("sglang_runtime_v1_generate", 0.25);
    let first_id = Uuid::from_u128(1);
    let first = Turn {
        role: Some("user".into()),
        raw_token_ids: Some(vec![101, 102]),
        max_tokens: Some(3),
        extra_body: Some(
            json!({"sampling_params": {"top_k": 7, "max_new_tokens": 111}})
                .as_object()
                .expect("object")
                .clone(),
        ),
        ..Turn::default()
    };

    let first_operation = operation(
        endpoint.as_ref(),
        std::slice::from_ref(&first),
        None,
        None,
        first_id,
    );
    let first_request = decoded_generate_request(&first_operation);
    assert_eq!(
        first_request,
        GenerateRequest {
            input_ids: vec![101, 102],
            sampling_params: Some(SamplingParams {
                temperature: Some(0.25),
                top_k: Some(7),
                max_new_tokens: Some(3),
                ..SamplingParams::default()
            }),
            stream: Some(true),
            rid: Some(first_id.to_string()),
            ..GenerateRequest::default()
        }
    );

    let captured = captured_turn(
        first_operation,
        [
            GenerateResponse {
                output_ids: vec![201],
                finished: false,
                ..GenerateResponse::default()
            },
            GenerateResponse {
                output_ids: vec![201, 202],
                finished: true,
                ..GenerateResponse::default()
            },
        ],
    );
    let second = Turn {
        role: Some("user".into()),
        raw_token_ids: Some(vec![103]),
        max_tokens: Some(5),
        extra_body: Some(
            json!({"sampling_params": {"top_p": 0.8, "max_new_tokens": 222}})
                .as_object()
                .expect("object")
                .clone(),
        ),
        ..Turn::default()
    };
    let replay = [first, captured, second];

    let second_id = Uuid::from_u128(2);
    let second_operation = operation(endpoint.as_ref(), &replay, None, None, second_id);
    let second_request = decoded_generate_request(&second_operation);
    assert_eq!(
        second_request,
        GenerateRequest {
            input_ids: vec![101, 102, 201, 202, 103],
            sampling_params: Some(SamplingParams {
                temperature: Some(0.25),
                top_p: Some(0.8),
                max_new_tokens: Some(5),
                ..SamplingParams::default()
            }),
            stream: Some(true),
            rid: Some(second_id.to_string()),
            ..GenerateRequest::default()
        }
    );
}

// Catches loss of system/user context or captured assistant text during the
// second request and loss of typed max_tokens precedence on either request.
#[test]
fn text_generate_two_turn_replay_encodes_exact_first_and_second_protobuf_requests() {
    let endpoint = prepared_endpoint("sglang_runtime_v1_text_generate", 0.5);
    let first_id = Uuid::from_u128(3);
    let first = Turn {
        role: Some("user".into()),
        texts: vec![Media::new(vec!["question one".into()])],
        max_tokens: Some(4),
        extra_body: Some(
            json!({"sampling_params": {"top_k": 8, "max_new_tokens": 111}})
                .as_object()
                .expect("object")
                .clone(),
        ),
        ..Turn::default()
    };

    let first_operation = operation(
        endpoint.as_ref(),
        std::slice::from_ref(&first),
        Some("system policy"),
        Some("retrieved context"),
        first_id,
    );
    let first_request = decoded_text_generate_request(&first_operation);
    assert_eq!(
        first_request,
        TextGenerateRequest {
            text: "system policy\nretrieved context\nquestion one".into(),
            sampling_params: Some(SamplingParams {
                temperature: Some(0.5),
                top_k: Some(8),
                max_new_tokens: Some(4),
                ..SamplingParams::default()
            }),
            stream: Some(true),
            rid: Some(first_id.to_string()),
            ..TextGenerateRequest::default()
        }
    );

    let captured = captured_turn(
        first_operation,
        [
            TextGenerateResponse {
                text: "assistant".into(),
                finished: false,
                ..TextGenerateResponse::default()
            },
            TextGenerateResponse {
                text: "assistant answer".into(),
                finished: true,
                ..TextGenerateResponse::default()
            },
        ],
    );
    let second = Turn {
        role: Some("user".into()),
        texts: vec![Media::new(vec!["question two".into()])],
        max_tokens: Some(6),
        extra_body: Some(
            json!({"sampling_params": {"top_p": 0.7, "max_new_tokens": 222}})
                .as_object()
                .expect("object")
                .clone(),
        ),
        ..Turn::default()
    };
    let replay = [first, captured, second];

    let second_id = Uuid::from_u128(4);
    let second_operation = operation(
        endpoint.as_ref(),
        &replay,
        Some("system policy"),
        Some("retrieved context"),
        second_id,
    );
    let second_request = decoded_text_generate_request(&second_operation);
    assert_eq!(
        second_request,
        TextGenerateRequest {
            text: "system policy\nretrieved context\nquestion one\nassistant answer\nquestion two"
                .into(),
            sampling_params: Some(SamplingParams {
                temperature: Some(0.5),
                top_p: Some(0.7),
                max_new_tokens: Some(6),
                ..SamplingParams::default()
            }),
            stream: Some(true),
            rid: Some(second_id.to_string()),
            ..TextGenerateRequest::default()
        }
    );
}
