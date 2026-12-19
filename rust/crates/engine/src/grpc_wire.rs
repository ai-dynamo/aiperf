// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider-neutral gRPC wire transport.
//!
//! The transport accepts byte-native [`aiperf_core::grpc_protocols::GrpcApplicationRequest`]
//! values and yields unframed response bytes as
//! [`aiperf_core::grpc_protocols::GrpcWireEvent`] values. Endpoint crates own
//! provider-specific protobuf encoding and response decoding. Every transport
//! timer is driven by [`aiperf_core::clock::Clock`].
//!
//! Nothing here depends on `crate::runtime` or provider protocol DTOs.

pub mod models;

mod raw_codec;

pub mod transport;

pub use models::{
    GrpcClientConfig, GrpcErrorDetails, GrpcErrorKind, GrpcRequestConfig, GrpcRequestRecord,
    GrpcTraceData,
};

pub use transport::{GrpcTransport, GrpcTransportError, grpc_status_to_http};
