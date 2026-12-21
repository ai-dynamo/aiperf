// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cell::Cell;
use std::collections::BTreeMap;
use std::rc::Rc;

use aiperf_core::endpoints::models::{EndpointResult, ExtractedPayload};
use aiperf_core::endpoints::{
    GrpcFrameDecode, GrpcFrameOutcome, GrpcResponseSequence, GrpcSequenceCommit,
    PreparedGrpcOperation, RawCapturePolicy,
};
use aiperf_core::grpc_protocols::{
    GrpcApplicationRequest, GrpcMethodCardinality, GrpcMethodDescriptor, GrpcResponseFrame,
    GrpcStatusFacts, GrpcTransportEnd,
};
use aiperf_core::model::exchange::endpoint_models::ParsedResponse;
use aiperf_core::model::exchange::endpoint_models::ResponseData;
use bytes::Bytes;

const METHOD: GrpcMethodDescriptor =
    GrpcMethodDescriptor::new("/test.Endpoint/Infer", GrpcMethodCardinality::Unary);

struct WorkerLocalSequence {
    decoded: Rc<Cell<usize>>,
    capture: RawCapturePolicy,
}

impl GrpcResponseSequence for WorkerLocalSequence {
    fn decode(&mut self, frame: &GrpcResponseFrame) -> EndpointResult<GrpcFrameDecode> {
        self.decoded.set(self.decoded.get() + 1);
        Ok(GrpcFrameDecode {
            projection: self
                .capture
                .is_enabled()
                .then(|| Bytes::from_static(br#"{"text":"hello"}"#)),
            outcome: GrpcFrameOutcome::Semantic(Box::new(ParsedResponse {
                perf_ns: 0,
                data: Some(ResponseData::Text {
                    text: String::from_utf8(frame.payload().to_vec()).unwrap(),
                }),
                ..ParsedResponse::default()
            })),
        })
    }

    fn finish(self: Box<Self>, _end: GrpcTransportEnd) -> EndpointResult<GrpcSequenceCommit> {
        Ok(GrpcSequenceCommit::default())
    }
}

#[test]
fn operation_atomically_owns_request_inputs_projection_and_worker_local_decoder() {
    let request = GrpcApplicationRequest::new(&METHOD, [Bytes::from_static(b"request")]).unwrap();
    let decoded = Rc::new(Cell::new(0));
    let operation = PreparedGrpcOperation::new(
        request.clone(),
        ExtractedPayload {
            texts: vec!["prompt".to_owned()],
            ..ExtractedPayload::default()
        },
        Some(Bytes::from_static(br#"{"prompt":"prompt"}"#)),
        Box::new(WorkerLocalSequence {
            decoded: Rc::clone(&decoded),
            capture: RawCapturePolicy::Enabled,
        }),
    );

    assert_eq!(operation.request(), &request);
    assert_eq!(operation.extracted().texts, ["prompt"]);
    assert_eq!(
        operation.request_projection(),
        Some(&Bytes::from_static(br#"{"prompt":"prompt"}"#))
    );

    let (_, _, _, mut sequence) = operation.into_parts();
    let decoded_frame = sequence
        .decode(&GrpcResponseFrame::new(42, Bytes::from_static(b"hello")))
        .unwrap();
    assert_eq!(decoded.get(), 1);
    assert_eq!(
        decoded_frame.projection,
        Some(Bytes::from_static(br#"{"text":"hello"}"#))
    );
    let GrpcFrameOutcome::Semantic(response) = decoded_frame.outcome else {
        panic!("expected semantic frame")
    };
    assert_eq!(response.perf_ns, 0, "runtime remains timestamp authority");
    assert_eq!(
        response.data,
        Some(ResponseData::Text {
            text: "hello".to_owned()
        })
    );
    let commit = sequence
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
        .unwrap();
    assert_eq!(commit.assistant_turn, None);
}

#[test]
fn raw_capture_policy_is_an_explicit_endpoint_owned_decision() {
    assert!(!RawCapturePolicy::Disabled.is_enabled());
    assert!(RawCapturePolicy::Enabled.is_enabled());
    assert_eq!(RawCapturePolicy::from(false), RawCapturePolicy::Disabled);
    assert_eq!(RawCapturePolicy::from(true), RawCapturePolicy::Enabled);
}
