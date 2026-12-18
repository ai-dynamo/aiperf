// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Rust vLLM frontend protobuf DTOs and method descriptors.
//!
//! This module owns the native vLLM `Inference` and `Control` schema used by
//! the pinned Rust frontend. It deliberately exposes no SMG protocol surface.

#![deny(missing_docs)]

use crate::grpc_protocols::{GrpcMethodCardinality, GrpcMethodDescriptor};

/// Generated native Rust vLLM protobuf DTOs.
#[allow(missing_docs)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/vllm.rs"));
}

pub use generated::*;

/// Native vLLM `FileDescriptorSet` generated from the checked-in proto sources.
///
/// `proto/vllm/upstream.toml` records the immutable upstream revision and SHA-256
/// pins for both complete source files and this generated descriptor set.
pub static VLLM_FILE_DESCRIPTOR_SET: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vllm_descriptor.bin"));

/// Native vLLM server-streaming generation RPC.
pub const GENERATE_METHOD: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/vllm.Inference/GenerateStream",
    GrpcMethodCardinality::ServerStreaming,
);

/// Native vLLM unary model-information RPC.
pub const GET_MODEL_INFO_METHOD: GrpcMethodDescriptor =
    GrpcMethodDescriptor::new("/vllm.Control/GetModelInfo", GrpcMethodCardinality::Unary);

/// Native vLLM unary server-information RPC.
pub const GET_SERVER_INFO_METHOD: GrpcMethodDescriptor =
    GrpcMethodDescriptor::new("/vllm.Control/GetServerInfo", GrpcMethodCardinality::Unary);

/// Native vLLM unary request-abort RPC.
pub const ABORT_METHOD: GrpcMethodDescriptor =
    GrpcMethodDescriptor::new("/vllm.Control/Abort", GrpcMethodCardinality::Unary);
