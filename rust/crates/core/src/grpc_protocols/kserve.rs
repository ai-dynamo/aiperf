// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Checked-in KServe OIP v2 gRPC protocol DTOs and method descriptors.
//!
//! The common readiness and inference message fields are pinned to KServe's
//! [`specification/protocol/open_inference_grpc.proto`] at revision
//! `eeb043e2c95c1dd35f8b9185f5dadf44c7f10c9f` (SHA-256
//! `0f715460d60b014a23e06ac8e768cfa3d8336221cdb66bd7aeeab6dc27620b0f`).
//! [`ModelStreamInferResponse`] is the Triton streaming extension pinned to
//! [`protobuf/grpc_service.proto`] at revision
//! `011b7ac57bbb5b87bfdd0a67e8cd6434d491e1d4` (SHA-256
//! `4442c210a45a14024232cb2b671c3016a818eac2468b9676b8fffc72404d89b5`).
//! Triton declares that extension bidirectional; AIPerf's KServe binding uses
//! the narrower one-request, server-streaming profile described below.
//!
//! [`specification/protocol/open_inference_grpc.proto`]: https://github.com/kserve/open-inference-protocol/blob/eeb043e2c95c1dd35f8b9185f5dadf44c7f10c9f/specification/protocol/open_inference_grpc.proto
//! [`protobuf/grpc_service.proto`]: https://github.com/triton-inference-server/common/blob/011b7ac57bbb5b87bfdd0a67e8cd6434d491e1d4/protobuf/grpc_service.proto

#![deny(missing_docs)]

use crate::grpc_protocols::{GrpcMethodCardinality, GrpcMethodDescriptor};

/// Checked-in KServe OIP v2 and Triton streaming protobuf message definitions.
pub mod proto;

pub use proto::*;

/// KServe OIP v2 unary model-inference RPC.
pub const MODEL_INFER_METHOD: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/inference.GRPCInferenceService/ModelInfer",
    GrpcMethodCardinality::Unary,
);

/// KServe-compatible one-request, server-streaming model-inference RPC.
///
/// The response envelope follows Triton's `ModelStreamInfer` extension, while
/// the AIPerf binding intentionally sends exactly one [`ModelInferRequest`].
pub const MODEL_STREAM_INFER_METHOD: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/inference.GRPCInferenceService/ModelStreamInfer",
    GrpcMethodCardinality::ServerStreaming,
);

/// KServe OIP v2 unary model-readiness RPC.
pub const MODEL_READY_METHOD: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/inference.GRPCInferenceService/ModelReady",
    GrpcMethodCardinality::Unary,
);
