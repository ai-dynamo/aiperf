// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The gRPC transport and its endpoint dialects in the stock registry.
//!
//! gRPC is one transport over the same factory seam as HTTP, behind the `grpc`
//! Cargo feature. The Riva and KServe *dialects* are transport-neutral request
//! formatting and stay registered regardless, failing closed at transport
//! selection when `grpc` is compiled out — so the dialect assertions here hold
//! in every build.

use aiperf_core::model::exchange::catalog::ClockKind;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_engine::runtime::extensions::{
    AIPerfRegistry, AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory,
};

fn stock_registry() -> AIPerfRegistry {
    BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock registry composes")
}

#[test]
fn grpc_transport_is_registered_with_its_catalog_facts() {
    let registry = stock_registry();
    let descriptor = registry
        .transport_descriptors()
        .into_iter()
        .find(|descriptor| descriptor.id == "grpc")
        .expect("`grpc` transport registered in a default-feature build");
    assert_eq!(descriptor.clock, ClockKind::Real);
    assert_eq!(
        descriptor.url_schemes,
        &["grpc", "grpcs"],
        "gRPC accepts exactly the grpc/grpcs schemes"
    );
    assert!(
        descriptor.features.contains(&"h2"),
        "gRPC must declare HTTP/2, got {:?}",
        descriptor.features
    );
}

#[test]
fn kserve_and_riva_dialects_are_registered() {
    let registry = stock_registry();
    let endpoints = registry.endpoints();
    for id in [
        "kserve_v2_infer",
        "kserve_v2_embeddings",
        "kserve_chat",
        "riva_asr",
        "riva_tts",
    ] {
        let endpoint_id = EndpointId::new(id).expect("well-formed endpoint id");
        assert!(
            endpoints.canonical_id(&endpoint_id).is_ok(),
            "endpoint dialect {id:?} must stay registered"
        );
    }
}
