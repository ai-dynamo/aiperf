// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::grpc_protocols::{
    GrpcApplicationRequest, GrpcMethodCardinality, GrpcMethodDescriptor,
};
use aiperf_engine::grpc_wire::GrpcRequestRecord;
use bytes::Bytes;

const BIDI_METHOD: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/test.Service/Stream",
    GrpcMethodCardinality::BidirectionalStreaming,
);

#[test]
fn started_record_snapshots_ordered_request_bytes_and_totals() {
    let config = Bytes::from_static(b"cfg");
    let first_chunk = Bytes::from_static(b"audio");
    let second_chunk = Bytes::from_static(b"more");
    let request = GrpcApplicationRequest::new(
        &BIDI_METHOD,
        [config.clone(), first_chunk.clone(), second_chunk.clone()],
    )
    .expect("finite bidirectional request");

    let record = GrpcRequestRecord::started(41, &request);

    assert_eq!(record.start_ns, 41);
    assert_eq!(record.request_body, config);
    assert_eq!(
        record.request_messages,
        vec![config, first_chunk, second_chunk]
    );
    assert_eq!(record.trace.request_chunks_count, 3);
    assert_eq!(record.trace.request_bytes_total, 12);
}
