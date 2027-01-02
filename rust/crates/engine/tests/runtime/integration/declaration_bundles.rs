// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration coverage for stateless runtime declaration bundles.

use aiperf_engine::runtime::extensions::declaration::WorkloadFactoryBindings;
use aiperf_engine::runtime::extensions::{
    AIPerfRegistry, BuiltinOnlineWorkloads, BuiltinTransports,
};
use aiperf_workloads::scheduling::extensions::BuiltinActuators;

#[test]
fn stateless_bundles_register_exact_native_inventory() {
    let mut registry = AIPerfRegistry::empty_or_base();
    BuiltinActuators::apply(registry.actuators_mut()).expect("register actuator bundle");
    BuiltinTransports::apply(&mut registry).expect("register transport bundle");

    assert_eq!(
        registry.actuators().names().collect::<Vec<_>>(),
        [
            "concurrency",
            "prefill_concurrency",
            "request_rate",
            "users"
        ]
    );

    // The SageMaker Runtime overlay is an unconditional
    // registration: it is the HTTP transport under a different id, reachable
    // only by explicit selection (`url_schemes` is empty), so no feature gate.
    let mut expected_transports = vec!["dry_run", "http", "sagemaker"];
    #[cfg(feature = "grpc")]
    expected_transports.push("grpc");
    #[cfg(feature = "websocket")]
    expected_transports.push("websocket");
    expected_transports.sort_unstable();
    assert_eq!(
        registry
            .transport_descriptors()
            .into_iter()
            .map(|descriptor| descriptor.id)
            .collect::<Vec<_>>(),
        expected_transports
    );
}

#[test]
fn online_workload_bundle_registers_exact_native_inventory() {
    let mut registry = AIPerfRegistry::empty_or_base();
    BuiltinOnlineWorkloads::apply(&mut registry, &WorkloadFactoryBindings::default())
        .expect("register online workload bundle");

    assert_eq!(
        registry
            .workload_descriptors()
            .into_iter()
            .map(|descriptor| descriptor.id)
            .collect::<Vec<_>>(),
        ["graph", "scheduled"]
    );
}

#[cfg(feature = "streaming")]
#[test]
fn streaming_workload_bundle_registers_shadow_replay_only() {
    let mut registry = AIPerfRegistry::empty_or_base();
    aiperf_engine::runtime::extensions::BuiltinStreamingWorkloads::apply(
        &mut registry,
        &WorkloadFactoryBindings::default(),
    )
    .expect("register streaming workload bundle");

    assert_eq!(
        registry
            .workload_descriptors()
            .into_iter()
            .map(|descriptor| descriptor.id)
            .collect::<Vec<_>>(),
        ["shadow_replay"]
    );
}

#[cfg(feature = "otel")]
#[test]
fn otel_live_bundle_registers_its_live_service_only() {
    let mut registry = AIPerfRegistry::empty_or_base();
    aiperf_results::export::otel::BuiltinOtelLiveServices::apply(&mut registry)
        .expect("register OTLP live-service bundle");

    assert_eq!(
        registry.otel_live_service_ids().collect::<Vec<_>>(),
        ["otel_live"]
    );
}
