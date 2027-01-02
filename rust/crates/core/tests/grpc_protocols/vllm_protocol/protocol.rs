// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::grpc_protocols::GrpcMethodCardinality;
use aiperf_core::grpc_protocols::vllm::{
    ABORT_METHOD, GENERATE_METHOD, GET_MODEL_INFO_METHOD, GET_SERVER_INFO_METHOD,
    VLLM_FILE_DESCRIPTOR_SET,
};
use prost::Message;

#[test]
fn rpc_descriptors_pin_native_vllm_paths_and_cardinality() {
    for (descriptor, path, cardinality) in [
        (
            GENERATE_METHOD,
            "/vllm.Inference/GenerateStream",
            GrpcMethodCardinality::ServerStreaming,
        ),
        (
            GET_MODEL_INFO_METHOD,
            "/vllm.Control/GetModelInfo",
            GrpcMethodCardinality::Unary,
        ),
        (
            GET_SERVER_INFO_METHOD,
            "/vllm.Control/GetServerInfo",
            GrpcMethodCardinality::Unary,
        ),
        (
            ABORT_METHOD,
            "/vllm.Control/Abort",
            GrpcMethodCardinality::Unary,
        ),
    ] {
        assert_eq!(descriptor.path(), path);
        assert_eq!(descriptor.cardinality(), cardinality);
        assert!(!descriptor.path().starts_with("/vllm.grpc.engine."));
    }
}

#[test]
fn native_descriptor_contains_no_smg_service_paths() {
    let descriptors = prost_types::FileDescriptorSet::decode(VLLM_FILE_DESCRIPTOR_SET)
        .expect("native vLLM descriptor must decode");
    let paths = descriptors
        .file
        .iter()
        .flat_map(|file| {
            file.service.iter().flat_map(move |service| {
                service.method.iter().map(move |method| {
                    format!(
                        "/{}.{}/{}",
                        file.package.as_deref().expect("service package"),
                        service.name.as_deref().expect("service name"),
                        method.name.as_deref().expect("method name"),
                    )
                })
            })
        })
        .collect::<Vec<_>>();

    for path in [
        "/vllm.Inference/GenerateStream",
        "/vllm.Control/GetModelInfo",
        "/vllm.Control/GetServerInfo",
        "/vllm.Control/Abort",
    ] {
        assert!(paths.contains(&path.to_owned()), "missing {path}");
    }
    assert!(paths.iter().all(|path| !path.contains("vllm.grpc.engine")));
    assert!(paths.iter().all(|path| !path.contains("smg.grpc")));
}
