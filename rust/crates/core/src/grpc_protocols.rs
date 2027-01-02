// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider-neutral byte-native gRPC request and response contracts, plus the
//! checked-in per-provider protocol DTOs behind one cargo feature each
//! (`grpc-kserve`, `grpc-riva`, `grpc-sglang`, `grpc-vllm`). The contracts are always on.

#![deny(missing_docs)]

#[cfg(feature = "grpc-kserve")]
pub mod kserve;
#[cfg(feature = "grpc-riva")]
pub mod riva;
#[cfg(feature = "grpc-sglang")]
pub mod sglang;
#[cfg(feature = "grpc-vllm")]
pub mod vllm;

use std::collections::BTreeMap;
use std::fmt;

use bytes::Bytes;
use smallvec::SmallVec;

/// The request/response cardinality declared by an RPC method.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GrpcMethodCardinality {
    /// One request message and one response message.
    Unary,
    /// One request message and a server response stream.
    ServerStreaming,
    /// A finite request stream and one response message.
    ClientStreaming,
    /// Finite request and response streams.
    BidirectionalStreaming,
}

impl GrpcMethodCardinality {
    const fn requires_one_request_message(self) -> bool {
        matches!(self, Self::Unary | Self::ServerStreaming)
    }
}

/// Stable provider-owned descriptor for an RPC method.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GrpcMethodDescriptor {
    path: &'static str,
    cardinality: GrpcMethodCardinality,
}

impl GrpcMethodDescriptor {
    /// Construct a descriptor from its fully-qualified RPC path and cardinality.
    pub const fn new(path: &'static str, cardinality: GrpcMethodCardinality) -> Self {
        Self { path, cardinality }
    }

    /// Return the fully-qualified RPC path.
    pub const fn path(self) -> &'static str {
        self.path
    }

    /// Return the RPC cardinality.
    pub const fn cardinality(self) -> GrpcMethodCardinality {
        self.cardinality
    }
}

/// Standard gRPC health-service unary readiness RPC.
pub const GRPC_HEALTH_CHECK_METHOD: GrpcMethodDescriptor =
    GrpcMethodDescriptor::new("/grpc.health.v1.Health/Check", GrpcMethodCardinality::Unary);

/// Standard gRPC health-service check request.
#[derive(Clone, PartialEq, ::prost::Message)]
pub struct GrpcHealthCheckRequest {
    /// Fully-qualified service name to probe, or empty for overall server health.
    #[prost(string, tag = "1")]
    pub service: String,
}

/// Standard gRPC health-service check response.
#[derive(Clone, Copy, PartialEq, ::prost::Message)]
pub struct GrpcHealthCheckResponse {
    /// Health status encoded as [`GrpcHealthServingStatus`].
    #[prost(enumeration = "GrpcHealthServingStatus", tag = "1")]
    pub status: i32,
}

/// Values defined by `grpc.health.v1.HealthCheckResponse.ServingStatus`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ::prost::Enumeration)]
#[repr(i32)]
pub enum GrpcHealthServingStatus {
    /// Health is unknown.
    Unknown = 0,
    /// The requested service is ready to serve.
    Serving = 1,
    /// The requested service is known but not ready to serve.
    NotServing = 2,
    /// The requested service is not registered.
    ServiceUnknown = 3,
}

/// Invalid outbound message count for an RPC method.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GrpcRequestShapeError {
    method: &'static str,
    cardinality: GrpcMethodCardinality,
    message_count: usize,
}

impl fmt::Display for GrpcRequestShapeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "gRPC method {:?} with {:?} cardinality cannot send {} request messages",
            self.method, self.cardinality, self.message_count
        )
    }
}

impl std::error::Error for GrpcRequestShapeError {}

/// An owned application request ready for the generic gRPC wire transport.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GrpcApplicationRequest {
    method: GrpcMethodDescriptor,
    messages: SmallVec<[Bytes; 1]>,
}

impl GrpcApplicationRequest {
    /// Validate and retain the ordered protobuf messages for one RPC dispatch.
    pub fn new(
        method: &GrpcMethodDescriptor,
        messages: impl IntoIterator<Item = Bytes>,
    ) -> Result<Self, GrpcRequestShapeError> {
        let messages = messages.into_iter().collect::<SmallVec<[Bytes; 1]>>();
        let message_count = messages.len();
        let is_valid = if method.cardinality.requires_one_request_message() {
            message_count == 1
        } else {
            message_count > 0
        };
        if !is_valid {
            return Err(GrpcRequestShapeError {
                method: method.path,
                cardinality: method.cardinality,
                message_count,
            });
        }
        Ok(Self {
            method: *method,
            messages,
        })
    }

    /// One protobuf message for one RPC dispatch. A single message satisfies
    /// every cardinality (unary requires exactly one, streaming at least one),
    /// so this constructor cannot fail.
    pub fn single(method: &GrpcMethodDescriptor, message: Bytes) -> Self {
        Self {
            method: *method,
            messages: SmallVec::from_buf([message]),
        }
    }

    /// Return the selected RPC method descriptor.
    pub const fn method(&self) -> GrpcMethodDescriptor {
        self.method
    }

    /// Return the ordered, unframed protobuf request messages.
    pub fn messages(&self) -> &[Bytes] {
        &self.messages
    }
}

/// A timestamped unframed protobuf response message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GrpcResponseFrame {
    perf_ns: u64,
    payload: Bytes,
    wire_size: usize,
}

impl GrpcResponseFrame {
    /// Construct a frame whose size is derived from its unframed payload.
    pub fn new(perf_ns: u64, payload: Bytes) -> Self {
        let wire_size = payload.len();
        Self {
            perf_ns,
            payload,
            wire_size,
        }
    }

    /// Return the injected-clock receive timestamp.
    pub const fn perf_ns(&self) -> u64 {
        self.perf_ns
    }

    /// Borrow the unframed protobuf payload.
    pub fn payload(&self) -> &Bytes {
        &self.payload
    }

    /// Return the unframed protobuf payload size.
    pub const fn wire_size(&self) -> usize {
        self.wire_size
    }
}

/// Terminal gRPC status facts emitted after a dispatch stream ends.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GrpcTransportEnd {
    /// Native gRPC status facts and their HTTP-equivalent mapping.
    pub status: GrpcStatusFacts,
    /// Initial response metadata in deterministic key order.
    pub response_metadata: BTreeMap<String, String>,
    /// Trailing response metadata in deterministic key order.
    pub trailers: BTreeMap<String, String>,
}

/// Provider-neutral native gRPC status facts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GrpcStatusFacts {
    /// Numeric native gRPC status code.
    pub code: i32,
    /// Native gRPC status message.
    pub message: String,
    /// Opaque native gRPC status detail bytes.
    pub details: Bytes,
    /// HTTP-equivalent status used by shared metrics and reporting.
    pub http_status: u16,
}

/// One event from a worker-local gRPC wire stream.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GrpcWireEvent {
    /// An application response frame received from the server.
    Frame(GrpcResponseFrame),
    /// The sole terminal event for an opened dispatch stream.
    End(GrpcTransportEnd),
}
