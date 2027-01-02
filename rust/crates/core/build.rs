// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Builds the protobuf bindings of the enabled gRPC dialect features without
//! host `protoc`. Only `grpc-vllm` generates code; the KServe, Riva and SGLang
//! DTOs are checked in. Host code generation dependencies are enabled only by
//! `grpc-vllm`. It also stamps the compilation target for the tokenizer
//! dependency-source proofs.
//!
//! The native Rust vLLM frontend bindings:
//! `protox` replaces a host `protoc` so the emitted `FileDescriptorSet` is
//! deterministic under the pinned compiler; `proto/vllm/upstream.toml`
//! pins its SHA-256 and `grpc_protocols::vllm` exposes it as `VLLM_FILE_DESCRIPTOR_SET`.

#[cfg(feature = "grpc-vllm")]
use prost::Message;
#[cfg(feature = "grpc-vllm")]
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=build.rs");
    // `tokenizers`: bind dependency-source proof queries to the target Cargo
    // actually compiled (`AIPERF_TOKENIZERS_TARGET`).
    let target = std::env::var("TARGET")?;
    println!("cargo:rustc-env=AIPERF_TOKENIZERS_TARGET={target}");
    println!("cargo:rerun-if-env-changed=TARGET");
    #[cfg(feature = "grpc-vllm")]
    build_vllm()?;
    Ok(())
}

#[cfg(feature = "grpc-vllm")]
fn build_vllm() -> Result<(), Box<dyn std::error::Error>> {
    let proto_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?)
        .join("proto")
        .join("vllm");
    let protos = [
        proto_dir.join("control.proto"),
        proto_dir.join("inference.proto"),
    ];

    for proto in &protos {
        println!("cargo:rerun-if-changed={}", proto.display());
    }

    let file_descriptor_set = protox::compile(&protos, [&proto_dir])?;
    let descriptor_path = PathBuf::from(std::env::var("OUT_DIR")?).join("vllm_descriptor.bin");
    std::fs::write(&descriptor_path, file_descriptor_set.encode_to_vec())?;

    prost_build::Config::new().compile_fds(file_descriptor_set)?;

    Ok(())
}
