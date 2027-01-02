// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use aiperf_core::grpc_protocols::{
    GrpcApplicationRequest, GrpcHealthCheckRequest, GrpcHealthCheckResponse,
    GrpcHealthServingStatus, GrpcMethodCardinality, GrpcMethodDescriptor, GrpcResponseFrame,
    GrpcStatusFacts, GrpcTransportEnd, GrpcWireEvent,
};
use bytes::Bytes;
use prost::Message;

#[test]
fn standard_health_messages_match_the_grpc_health_v1_wire_contract() {
    const REQUEST_FIXTURE: &[u8] = &[
        0x0a, 0x1b, b'v', b'l', b'l', b'm', b'.', b'g', b'r', b'p', b'c', b'.', b'e', b'n', b'g',
        b'i', b'n', b'e', b'.', b'V', b'l', b'l', b'm', b'E', b'n', b'g', b'i', b'n', b'e',
    ];
    let request = GrpcHealthCheckRequest::decode(REQUEST_FIXTURE).expect("health request fixture");
    assert_eq!(request.service, "vllm.grpc.engine.VllmEngine");
    assert_eq!(request.encode_to_vec(), REQUEST_FIXTURE);

    for (status, fixture, expected) in [
        (0, &[][..], GrpcHealthServingStatus::Unknown),
        (1, &[0x08, 0x01][..], GrpcHealthServingStatus::Serving),
        (2, &[0x08, 0x02][..], GrpcHealthServingStatus::NotServing),
        (
            3,
            &[0x08, 0x03][..],
            GrpcHealthServingStatus::ServiceUnknown,
        ),
    ] {
        let response = GrpcHealthCheckResponse::decode(fixture).expect("health response fixture");
        assert_eq!(response.status, status);
        assert_eq!(GrpcHealthServingStatus::try_from(status), Ok(expected));
        assert_eq!(response.encode_to_vec(), fixture);
    }
}

#[test]
fn request_cardinality_and_wire_events_are_provider_neutral() {
    let unary = GrpcMethodDescriptor::new("/example.Inference/Unary", GrpcMethodCardinality::Unary);
    let request = GrpcApplicationRequest::new(&unary, [Bytes::from_static(b"request")]).unwrap();
    assert_eq!(request.messages().len(), 1);

    let frame = GrpcResponseFrame::new(42, Bytes::from_static(b"response"));
    assert_eq!(frame.perf_ns(), 42);
    assert_eq!(frame.wire_size(), 8);
    assert!(matches!(
        GrpcWireEvent::Frame(frame),
        GrpcWireEvent::Frame(_)
    ));
}

#[test]
fn request_cardinality_rejects_empty_and_invalid_message_sequences() {
    let unary = GrpcMethodDescriptor::new("/example.Inference/Unary", GrpcMethodCardinality::Unary);
    assert!(GrpcApplicationRequest::new(&unary, []).is_err());
    assert!(
        GrpcApplicationRequest::new(
            &unary,
            [Bytes::from_static(b"one"), Bytes::from_static(b"two")],
        )
        .is_err()
    );

    let bidi = GrpcMethodDescriptor::new(
        "/example.Inference/Bidi",
        GrpcMethodCardinality::BidirectionalStreaming,
    );
    assert!(GrpcApplicationRequest::new(&bidi, []).is_err());
    assert!(
        GrpcApplicationRequest::new(
            &bidi,
            [Bytes::from_static(b"one"), Bytes::from_static(b"two")],
        )
        .is_ok()
    );
}

#[test]
fn terminal_event_preserves_native_status_facts_with_http_mapping() {
    let event = GrpcWireEvent::End(GrpcTransportEnd {
        status: GrpcStatusFacts {
            code: 14,
            message: "backend unavailable".to_owned(),
            details: Bytes::from_static(b"\x00\xffnative-status-details"),
            http_status: 503,
        },
        response_metadata: BTreeMap::new(),
        trailers: BTreeMap::new(),
    });

    let GrpcWireEvent::End(end) = event else {
        panic!("expected terminal event")
    };
    assert_eq!(end.status.code, 14);
    assert_eq!(end.status.message, "backend unavailable");
    assert_eq!(
        end.status.details,
        Bytes::from_static(b"\x00\xffnative-status-details")
    );
    assert_eq!(end.status.http_status, 503);
}
