// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The HTTP transport is registered by the stock application registry.
//!
//! HTTP is the mandatory base transport: the side channels (server metrics, GPU
//! telemetry, dataset fetch, control plane) all depend on it, so there is no
//! feature that removes it. These tests pin its registered identity and the
//! catalog facts a run's transport selection resolves against.

use aiperf_core::model::exchange::catalog::ClockKind;
use aiperf_core::model::exchange::catalog::TransportDescriptor;
use aiperf_engine::runtime::extensions::{AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory};

/// Descriptor for one registered transport id, or `None` when unregistered.
fn transport(id: &str) -> Option<&'static TransportDescriptor> {
    let registry = BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock registry composes");
    registry
        .transport_descriptors()
        .into_iter()
        .find(|descriptor| descriptor.id == id)
}

#[test]
fn http_transport_is_registered() {
    assert!(
        transport("http").is_some(),
        "the stock registry must register the `http` transport"
    );
}

#[test]
fn http_transport_declares_its_catalog_facts() {
    let descriptor = transport("http").expect("`http` transport registered");
    assert_eq!(
        descriptor.clock,
        ClockKind::Real,
        "HTTP runs against a real clock"
    );
    assert_eq!(
        descriptor.url_schemes,
        &["http", "https"],
        "HTTP accepts exactly the http/https schemes"
    );
    for feature in ["h1", "h2c", "tls", "uds"] {
        assert!(
            descriptor.features.contains(&feature),
            "`http` transport must declare the {feature:?} capability, got {:?}",
            descriptor.features
        );
    }
}
