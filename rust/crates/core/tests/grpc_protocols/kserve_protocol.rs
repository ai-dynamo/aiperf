// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::grpc_protocols::GrpcMethodCardinality;
use aiperf_core::grpc_protocols::kserve::{
    MODEL_INFER_METHOD, MODEL_READY_METHOD, MODEL_STREAM_INFER_METHOD, ModelInferRequest,
    ModelReadyRequest, ModelReadyResponse, ModelStreamInferResponse,
};
use prost::Message;

#[test]
fn model_ready_dtos_are_owned_by_the_kserve_protocol_crate() {
    const REQUEST_FIXTURE: &[u8] = &[0x0a, 0x05, b'm', b'o', b'd', b'e', b'l', 0x12, 0x01, b'1'];
    const RESPONSE_FIXTURE: &[u8] = &[0x08, 0x01];

    let request =
        ModelReadyRequest::decode(REQUEST_FIXTURE).expect("fixed ModelReadyRequest fixture");
    let response =
        ModelReadyResponse::decode(RESPONSE_FIXTURE).expect("fixed ModelReadyResponse fixture");

    assert_eq!(request.name, "model");
    assert_eq!(request.version, "1");
    assert_eq!(request.encode_to_vec(), REQUEST_FIXTURE);
    assert!(response.ready);
    assert_eq!(response.encode_to_vec(), RESPONSE_FIXTURE);
}

#[test]
fn rpc_descriptors_pin_kserve_paths_and_cardinality() {
    assert_eq!(
        MODEL_INFER_METHOD.path(),
        "/inference.GRPCInferenceService/ModelInfer"
    );
    assert_eq!(
        MODEL_INFER_METHOD.cardinality(),
        GrpcMethodCardinality::Unary
    );

    assert_eq!(
        MODEL_STREAM_INFER_METHOD.path(),
        "/inference.GRPCInferenceService/ModelStreamInfer"
    );
    assert_eq!(
        MODEL_STREAM_INFER_METHOD.cardinality(),
        GrpcMethodCardinality::ServerStreaming
    );

    assert_eq!(
        MODEL_READY_METHOD.path(),
        "/inference.GRPCInferenceService/ModelReady"
    );
    assert_eq!(
        MODEL_READY_METHOD.cardinality(),
        GrpcMethodCardinality::Unary
    );
}

#[test]
fn model_infer_request_matches_fixed_protobuf_fixture() {
    // Hand-derived from the pinned field tags: model_name=1, model_version=2,
    // id=3, inputs=5, and outputs=6. The nested input pins its name=1,
    // datatype=2, packed shape=3, contents=5, and bytes_contents=8 tags.
    const FIXTURE: &[u8] = &[
        0x0a, 0x05, b'l', b'l', b'a', b'm', b'a', 0x12, 0x01, b'1', 0x1a, 0x05, b'r', b'e', b'q',
        b'-', b'7', 0x2a, 0x1b, 0x0a, 0x06, b'p', b'r', b'o', b'm', b'p', b't', 0x12, 0x05, b'B',
        b'Y', b'T', b'E', b'S', 0x1a, 0x01, 0x01, 0x2a, 0x07, 0x42, 0x05, b'h', b'e', b'l', b'l',
        b'o', 0x32, 0x08, 0x0a, 0x06, b'o', b'u', b't', b'p', b'u', b't',
    ];

    let request = ModelInferRequest::decode(FIXTURE).expect("fixed ModelInferRequest fixture");

    assert_eq!(request.model_name, "llama");
    assert_eq!(request.model_version, "1");
    assert_eq!(request.id, "req-7");
    assert_eq!(request.inputs.len(), 1);
    assert_eq!(request.inputs[0].name, "prompt");
    assert_eq!(request.inputs[0].datatype, "BYTES");
    assert_eq!(request.inputs[0].shape, [1]);
    assert_eq!(
        request.inputs[0]
            .contents
            .as_ref()
            .expect("fixture has typed contents")
            .bytes_contents,
        [b"hello".to_vec()]
    );
    assert_eq!(request.outputs.len(), 1);
    assert_eq!(request.outputs[0].name, "output");
    assert_eq!(request.encode_to_vec(), FIXTURE);
}

#[test]
fn model_stream_infer_response_matches_fixed_protobuf_fixture() {
    // infer_response=2 wraps ModelInferResponse model_name=1, id=3, and
    // raw_output_contents=6. Default-valued fields are absent on the wire.
    const FIXTURE: &[u8] = &[
        0x0a, 0x01, b'e', 0x12, 0x0a, 0x0a, 0x01, b'm', 0x1a, 0x01, b'r', 0x32, 0x02, b'o', b'k',
    ];

    let response =
        ModelStreamInferResponse::decode(FIXTURE).expect("fixed ModelStreamInferResponse fixture");

    assert_eq!(response.error_message, "e");
    let infer_response = response
        .infer_response
        .as_ref()
        .expect("fixture has an inference response");
    assert_eq!(infer_response.model_name, "m");
    assert_eq!(infer_response.id, "r");
    assert_eq!(infer_response.raw_output_contents, [b"ok".to_vec()]);
    assert_eq!(response.encode_to_vec(), FIXTURE);
}
