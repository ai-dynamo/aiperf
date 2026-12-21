// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! KServe gRPC lowering preserves the final resolved request body.

use aiperf_core::endpoints::PreparedGrpcOperation;
use aiperf_core::endpoints::models::{EndpointError, Media, Turn};
use aiperf_core::endpoints::{
    EndpointRegistry, PreparedRequest, RawCapturePolicy, RawEndpointConfig,
};
use aiperf_core::grpc_protocols::kserve::ModelInferRequest;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::EndpointId;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use prost::Message;
use serde_json::{Map, json};
use uuid::Uuid;

const REQUEST_ID: Uuid = Uuid::from_u128(1);

fn operation_with_overrides(
    overrides: Map<String, serde_json::Value>,
) -> Result<PreparedGrpcOperation, EndpointError> {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &EndpointId::new("kserve_v2_infer").unwrap(),
            RawEndpointConfig {
                urls: vec!["grpc://127.0.0.1:50051".to_string()],
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let turns = [Turn {
        texts: vec![Media::new(vec!["original prompt".to_owned()])],
        max_tokens: Some(7),
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).unwrap();
    endpoint.prepare_grpc_operation(
        &request,
        &body,
        &LayeredSegmentStore::default(),
        &Overrides::from_map(overrides),
        REQUEST_ID,
        RawCapturePolicy::Disabled,
    )
}

#[test]
fn grpc_operation_uses_overridden_materialized_body_and_only_projects_json_for_capture() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &EndpointId::new("kserve_v2_infer").unwrap(),
            RawEndpointConfig {
                urls: vec!["grpc://127.0.0.1:50051".to_string()],
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let turns = [Turn {
        texts: vec![Media::new(vec!["original prompt".to_owned()])],
        max_tokens: Some(7),
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).unwrap();
    let overrides = Overrides::from_map(Map::from_iter([
        (
            "parameters".to_string(),
            json!({"temperature": 0.25, "overridden": true}),
        ),
        (
            "inputs".to_string(),
            json!([{
                "name": "text_input",
                "datatype": "BYTES",
                "shape": [1],
                "data": ["overridden prompt"],
            }]),
        ),
        (
            "outputs".to_string(),
            json!([{ "name": "overridden_output", "parameters": {"binary_data": true} }]),
        ),
    ]));
    let store = LayeredSegmentStore::default();

    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &store,
            &overrides,
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .unwrap();
    assert!(operation.request_projection().is_none());
    let protobuf = ModelInferRequest::decode(operation.request().messages()[0].clone()).unwrap();
    assert_eq!(protobuf.model_name, "configured-model");
    assert_eq!(protobuf.id, REQUEST_ID.to_string());
    assert_eq!(protobuf.inputs.len(), 1);
    assert_eq!(protobuf.inputs[0].name, "text_input");
    assert_eq!(
        protobuf.inputs[0].contents.as_ref().unwrap().bytes_contents,
        vec![b"overridden prompt".to_vec()]
    );
    assert_eq!(protobuf.outputs[0].name, "overridden_output");
    assert_eq!(protobuf.parameters.len(), 2);
    assert_eq!(operation.extracted().texts, ["overridden prompt"]);

    let captured = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &store,
            &overrides,
            REQUEST_ID,
            RawCapturePolicy::Enabled,
        )
        .unwrap();
    assert!(captured.request_projection().is_some());
}

#[test]
fn grpc_lowering_rejects_unknown_top_level_and_nested_fields() {
    for overrides in [
        Map::from_iter([("unexpected".to_string(), json!(true))]),
        Map::from_iter([(
            "inputs".to_string(),
            json!([{
                "name": "text_input", "datatype": "BYTES", "shape": [1],
                "data": ["prompt"], "unexpected": true,
            }]),
        )]),
        Map::from_iter([(
            "outputs".to_string(),
            json!([{ "name": "output", "unexpected": true }]),
        )]),
    ] {
        let error = operation_with_overrides(overrides).unwrap_err();
        assert!(
            matches!(error, EndpointError::InvalidRequest(ref message) if message.contains("unknown field")),
            "expected an unknown-field error, got {error:?}"
        );
    }
}

#[test]
fn grpc_lowering_rejects_unknown_dtype_and_coerced_tensor_values() {
    for input in [
        json!({"name": "text_input", "datatype": "CUSTOM", "shape": [1], "data": ["prompt"]}),
        json!({"name": "number", "datatype": "INT32", "shape": [1], "data": [false]}),
        json!({"name": "number", "datatype": "INT32", "shape": [1], "data": ["7"]}),
        json!({"name": "flag", "datatype": "BOOL", "shape": [1], "data": [1]}),
        json!({"name": "bytes", "datatype": "BYTES", "shape": [1], "data": [false]}),
        json!({"name": "missing", "datatype": "BYTES", "shape": [1], "data": null}),
        json!({"name": "i8", "datatype": "INT8", "shape": [1], "data": [128]}),
        json!({"name": "i16", "datatype": "INT16", "shape": [1], "data": [32768]}),
        json!({"name": "u8", "datatype": "UINT8", "shape": [1], "data": [256]}),
        json!({"name": "u16", "datatype": "UINT16", "shape": [1], "data": [65536]}),
        json!({"name": "u32", "datatype": "UINT32", "shape": [1], "data": [4294967296_u64]}),
    ] {
        let error =
            operation_with_overrides(Map::from_iter([("inputs".to_string(), json!([input]))]))
                .unwrap_err();
        assert!(matches!(error, EndpointError::InvalidRequest(_)));
    }
}

#[test]
fn grpc_lowering_accepts_every_typed_kserve_request_field() {
    let operation = operation_with_overrides(Map::from_iter([
        (
            "parameters".to_string(),
            json!({"boolean": true, "integer": 7, "float": 0.25, "string": "value"}),
        ),
        (
            "inputs".to_string(),
            json!([
                {"name": "bytes", "datatype": "BYTES", "shape": [1], "data": ["hello"], "parameters": {"binary_data_size": 5}},
                {"name": "i8", "datatype": "INT8", "shape": [1], "data": [-128]},
                {"name": "i16", "datatype": "INT16", "shape": [1], "data": [-32768]},
                {"name": "i32", "datatype": "INT32", "shape": [1], "data": [-2147483648_i64]},
                {"name": "i64", "datatype": "INT64", "shape": [1], "data": [-9223372036854775808_i64]},
                {"name": "u8", "datatype": "UINT8", "shape": [1], "data": [255]},
                {"name": "u16", "datatype": "UINT16", "shape": [1], "data": [65535]},
                {"name": "u32", "datatype": "UINT32", "shape": [1], "data": [4294967295_u64]},
                {"name": "u64", "datatype": "UINT64", "shape": [1], "data": [18446744073709551615_u64]},
                {"name": "f32", "datatype": "FP32", "shape": [1], "data": [1.5]},
                {"name": "f64", "datatype": "FP64", "shape": [1], "data": [2.5]},
                {"name": "bool", "datatype": "BOOL", "shape": [2], "data": [false, true]},
            ]),
        ),
        (
            "outputs".to_string(),
            json!([{ "name": "requested", "parameters": {"binary_data": true} }]),
        ),
    ]))
    .unwrap();
    let request = ModelInferRequest::decode(operation.request().messages()[0].clone()).unwrap();
    assert_eq!(request.parameters.len(), 4);
    assert_eq!(request.inputs.len(), 12);
    assert_eq!(request.inputs[0].parameters.len(), 1);
    assert_eq!(
        request.inputs[1].contents.as_ref().unwrap().int_contents,
        [-128]
    );
    assert_eq!(
        request.inputs[2].contents.as_ref().unwrap().int_contents,
        [-32768]
    );
    assert_eq!(
        request.inputs[6].contents.as_ref().unwrap().uint_contents,
        [65_535]
    );
    assert_eq!(
        request.inputs[8].contents.as_ref().unwrap().uint64_contents,
        [u64::MAX]
    );
    assert_eq!(
        request.inputs[11].contents.as_ref().unwrap().bool_contents,
        [false, true]
    );
    assert_eq!(request.outputs[0].name, "requested");
    assert_eq!(request.outputs[0].parameters.len(), 1);
}
