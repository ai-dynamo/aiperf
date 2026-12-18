// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire-identity pins for the native gRPC request-construction path.
//!
//! Each test builds one whole request (`format_payload` then
//! `prepare_grpc_operation`) and asserts the decoded provider protobuf, so a
//! change that only removes construction work cannot silently alter what the
//! server receives.

use aiperf_core::endpoints::models::{Media, Turn};
use aiperf_core::endpoints::{
    EndpointRegistry, PreparedEndpoint, PreparedRequest, RawCapturePolicy, RawEndpointConfig,
};
use aiperf_core::grpc_protocols::sglang::{GenerateRequest, TextGenerateRequest};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::EndpointId;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use prost::Message;
use serde_json::{Map, json};
use uuid::Uuid;

const REQUEST_ID: Uuid = Uuid::from_u128(0x2468);

fn endpoint(id: &str) -> Box<dyn PreparedEndpoint> {
    EndpointRegistry::builtin()
        .expect("built-in endpoints register")
        .prepare(
            &EndpointId::new(id).expect("valid endpoint ID"),
            RawEndpointConfig {
                streaming: true,
                extra: Some(Map::from_iter([
                    ("stream_output_mode".into(), json!("cumulative")),
                    (
                        "sampling_params".into(),
                        json!({"temperature": 0.25, "max_new_tokens": 8}),
                    ),
                ])),
                ..RawEndpointConfig::default()
            },
        )
        .expect("SGLang runtime.v1 endpoint prepares")
}

fn request_bytes(endpoint: &dyn PreparedEndpoint, turns: &[Turn], system: Option<&str>) -> Vec<u8> {
    let request = PreparedRequest::new(
        "configured-model",
        turns,
        system.map(Into::into),
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).expect("body plan");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("operation prepares");
    operation.request().messages()[0].to_vec()
}

/// The token-native `Generate` request carries the authored token IDs, the
/// streaming flag, and the effective sampling parameters unchanged.
#[test]
fn sglang_generate_request_bytes_are_pinned() {
    let endpoint = endpoint("sglang_runtime_v1_generate");
    let turns = [Turn {
        raw_token_ids: Some(vec![101, 102, 103]),
        max_tokens: Some(8),
        ..Turn::default()
    }];
    let wire = GenerateRequest::decode(request_bytes(endpoint.as_ref(), &turns, None).as_slice())
        .expect("Generate protobuf decodes");
    assert_eq!(wire.input_ids, vec![101, 102, 103]);
    assert_eq!(wire.stream, Some(true));
    assert_eq!(wire.rid, Some(REQUEST_ID.to_string()));
    let sampling = wire.sampling_params.expect("sampling params");
    assert_eq!(sampling.max_new_tokens, Some(8));
    assert_eq!(sampling.temperature, Some(0.25));
}

/// The text `Generate` request joins the system prompt and the turn text with
/// one newline and carries the same effective sampling parameters.
#[test]
fn sglang_text_generate_request_bytes_are_pinned() {
    let endpoint = endpoint("sglang_runtime_v1_text_generate");
    let turns = [Turn {
        texts: vec![Media::new(vec!["hello".to_owned()])],
        max_tokens: Some(8),
        ..Turn::default()
    }];
    let wire = TextGenerateRequest::decode(
        request_bytes(endpoint.as_ref(), &turns, Some("Be concise.")).as_slice(),
    )
    .expect("TextGenerate protobuf decodes");
    assert_eq!(wire.text, "Be concise.\nhello");
    assert_eq!(wire.stream, Some(true));
    assert_eq!(wire.rid, Some(REQUEST_ID.to_string()));
    assert_eq!(
        wire.sampling_params
            .expect("sampling params")
            .max_new_tokens,
        Some(8)
    );
}
