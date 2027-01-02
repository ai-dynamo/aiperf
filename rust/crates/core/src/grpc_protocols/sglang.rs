// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Checked-in SGLang runtime.v1 gRPC protocol DTOs and method descriptors.
//!
//! The message fields and RPC paths are pinned to the upstream
//! [`proto/sglang/runtime/v1/sglang.proto`] on `sgl-project/sglang` `main`.
//! The current pin resolves to revision
//! `b45a36531c3673048aeaf35322c3df7f18edd038` with the digest in
//! [`UPSTREAM_PROTO_SHA256`]; the digest, not the moving `main` ref, is the
//! protocol contract. Only the generation and health-check messages used by
//! AIPerf are checked in.
//!
//! [`proto/sglang/runtime/v1/sglang.proto`]: https://github.com/sgl-project/sglang/blob/b45a36531c3673048aeaf35322c3df7f18edd038/proto/sglang/runtime/v1/sglang.proto

#![deny(missing_docs)]

use crate::grpc_protocols::{GrpcMethodCardinality, GrpcMethodDescriptor};

/// SHA-256 of the upstream `proto/sglang/runtime/v1/sglang.proto` this module
/// mirrors. This digest is the pinned protocol contract; bump it together with
/// the DTOs and the wire fixtures in `tests/sglang_protocol.rs` (regenerate with
/// `gen_sglang_runtime_v1_fixtures.py`).
pub const UPSTREAM_PROTO_SHA256: &str =
    "3e7a78c9d2327530ea22369b2c6159886f720a9887d41a4f2983aebe7f257d2f";

/// Checked-in SGLang runtime.v1 protobuf message definitions.
pub mod proto;

pub use proto::*;

/// SGLang runtime.v1 token-ID generation RPC.
pub const GENERATE_METHOD: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/sglang.runtime.v1.SglangService/Generate",
    GrpcMethodCardinality::ServerStreaming,
);

/// SGLang runtime.v1 text generation RPC.
pub const TEXT_GENERATE_METHOD: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/sglang.runtime.v1.SglangService/TextGenerate",
    GrpcMethodCardinality::ServerStreaming,
);

/// SGLang runtime.v1 health-check RPC.
pub const HEALTH_CHECK_METHOD: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/sglang.runtime.v1.SglangService/HealthCheck",
    GrpcMethodCardinality::Unary,
);
