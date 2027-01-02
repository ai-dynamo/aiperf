// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The WebSocket transport in the stock registry.
//!
//! WebSocket is behind the `websocket` Cargo feature, which the CLI's default
//! set turns on; the e2e build therefore always links it. Config parsing stays
//! available without the feature so a feature-off build fails closed at
//! registry selection rather than silently falling back to HTTP.

use aiperf_core::model::exchange::catalog::ClockKind;
use aiperf_engine::runtime::extensions::{AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory};

#[test]
fn websocket_transport_is_registered_with_its_catalog_facts() {
    let registry = BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock registry composes");
    let descriptor = registry
        .transport_descriptors()
        .into_iter()
        .find(|descriptor| descriptor.id == "websocket")
        .expect("`websocket` transport registered in a default-feature build");
    assert_eq!(descriptor.clock, ClockKind::Real);
    assert_eq!(
        descriptor.url_schemes,
        &["ws", "wss"],
        "WebSocket accepts exactly the ws/wss schemes"
    );
    assert!(
        descriptor.features.contains(&"persistent_connections"),
        "the WebSocket transport must declare persistent connections, got {:?}",
        descriptor.features
    );
}
