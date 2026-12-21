// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang runtime.v1 gRPC capture projection tests.
//!
//! The response projection is built lazily, so the capture-enabled path is the
//! only one that constructs it. These tests pin the exact canonical bytes it
//! produces and prove the wire request is unaffected by the capture policy.

use aiperf_core::endpoints::models::Turn;
use aiperf_core::endpoints::{
    EndpointRegistry, PreparedEndpoint, PreparedRequest, RawCapturePolicy, RawEndpointConfig,
};
use aiperf_core::grpc_protocols::GrpcResponseFrame;
use aiperf_core::grpc_protocols::sglang::{GenerateRequest, GenerateResponse};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::EndpointId;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use bytes::Bytes;
use prost::Message;
use serde_json::{Map, Value, json};
use uuid::Uuid;

const REQUEST_ID: Uuid = Uuid::from_u128(0x5678);

fn endpoint() -> Box<dyn PreparedEndpoint> {
    EndpointRegistry::builtin()
        .expect("built-in endpoints register")
        .prepare(
            &EndpointId::new("sglang_runtime_v1_generate").expect("valid endpoint ID"),
            RawEndpointConfig {
                urls: vec!["grpc://127.0.0.1:30000".to_owned()],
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

fn request<'a>(turns: &'a [Turn]) -> PreparedRequest<'a> {
    PreparedRequest::new(
        "configured-model",
        turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    )
}

fn response() -> GrpcResponseFrame {
    let mut meta_info = std::collections::HashMap::new();
    meta_info.insert("completion_tokens".to_owned(), "2".to_owned());
    meta_info.insert("finish_reason".to_owned(), "stop".to_owned());
    GrpcResponseFrame::new(
        17,
        Bytes::from(
            GenerateResponse {
                output_ids: vec![11, 12],
                meta_info,
                finished: false,
                text: None,
            }
            .encode_to_vec(),
        ),
    )
}

fn turns() -> Vec<Turn> {
    // `sglang_runtime_v1_generate` is the token-native dialect: it accepts raw
    // token IDs only.
    vec![Turn {
        role: Some("user".into()),
        raw_token_ids: Some(vec![101, 102, 103]),
        max_tokens: Some(8),
        ..Turn::default()
    }]
}

/// The capture-enabled projection is exactly the canonical response JSON, and
/// enabling capture does not change the encoded request.
#[test]
fn capture_enabled_projects_the_canonical_response_and_leaves_the_wire_request_alone() {
    let endpoint = endpoint();
    let turns = turns();
    let request = request(&turns);
    let body = endpoint.format_payload(&request).expect("body placeholder");

    let captured = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Enabled,
        )
        .expect("SGLang operation");
    let captured_request = GenerateRequest::decode(captured.request().messages()[0].clone())
        .expect("Generate protobuf decodes");

    let (_, _, _, mut sequence) = captured.into_parts();
    let decoded = sequence.decode(&response()).expect("response decodes");
    let projection =
        serde_json::from_slice::<Value>(decoded.projection.expect("response projection").as_ref())
            .expect("canonical response projection");
    assert_eq!(
        projection,
        json!({
            "output_ids": [11, 12],
            "meta_info": {"completion_tokens": "2", "finish_reason": "stop"},
            "finished": false,
        })
    );

    let uncaptured = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("SGLang operation");
    let uncaptured_request = GenerateRequest::decode(uncaptured.request().messages()[0].clone())
        .expect("Generate protobuf decodes");
    assert_eq!(
        captured_request, uncaptured_request,
        "the capture policy must not change the encoded request"
    );
}

/// With capture disabled the projection is absent, so the lazy builder must
/// never run.
#[test]
fn capture_disabled_produces_no_projection() {
    let endpoint = endpoint();
    let turns = turns();
    let request = request(&turns);
    let body = endpoint.format_payload(&request).expect("body placeholder");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("SGLang operation");
    let (_, _, request_projection, mut sequence) = operation.into_parts();
    assert!(request_projection.is_none());
    let decoded = sequence.decode(&response()).expect("response decodes");
    assert!(decoded.projection.is_none());
}
