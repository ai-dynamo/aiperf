// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Safe profile-view construction must not expose unchecked index invariants.

use super::*;
use aiperf_core::endpoints::RawEndpointConfig;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::registry::EndpointId;

fn profile(id: &str) -> ValidatedEndpointProfileV2 {
    ValidatedEndpointProfileV2 {
        profile_id: id.into(),
        endpoint_id: EndpointId::new("chat").unwrap(),
        config: RawEndpointConfig::default(),
        connection_reuse: ConnectionReuseStrategy::Pooled,
        client: Default::default(),
        session_header: None,
    }
}

#[test]
fn out_of_range_profile_index_is_an_error_including_default_lookup() {
    let profiles = [profile("default")];
    let indexes = BTreeMap::from([("default".into(), usize::MAX)]);
    let endpoints = aiperf_core::endpoints::EndpointRegistryBuilder::new().freeze();
    let view = EndpointProfileSet::new(&profiles, &indexes, &endpoints);
    assert!(view.endpoint_profile("default").is_err());
    assert!(view.default_endpoint_profile().is_err());
}

#[test]
fn mismatched_profile_identity_is_an_error() {
    let profiles = [profile("other")];
    let indexes = BTreeMap::from([("default".into(), 0)]);
    let endpoints = aiperf_core::endpoints::EndpointRegistryBuilder::new().freeze();
    let view = EndpointProfileSet::new(&profiles, &indexes, &endpoints);
    assert!(view.endpoint_profile("default").is_err());
    assert!(view.default_endpoint_profile().is_err());
}

#[test]
fn valid_profiles_preserve_order_and_borrow_exact_supplied_storage() {
    let profiles = [profile("other"), profile("default")];
    let indexes = BTreeMap::from([("default".into(), 1), ("other".into(), 0)]);
    let endpoints = aiperf_core::endpoints::EndpointRegistryBuilder::new().freeze();
    let view = EndpointProfileSet::new(&profiles, &indexes, &endpoints);
    assert!(std::ptr::eq(
        view.default_endpoint_profile().unwrap(),
        &profiles[1]
    ));
    assert!(std::ptr::eq(
        view.endpoint_profile("other").unwrap(),
        &profiles[0]
    ));
    assert!(std::ptr::eq(view.endpoint_registry(), &endpoints));
    assert_eq!(
        view.endpoint_profiles()
            .map(|(id, _)| id)
            .collect::<Vec<_>>(),
        ["other", "default"]
    );
    assert!(
        view.endpoint_profile("missing")
            .unwrap_err()
            .to_string()
            .contains("not defined")
    );
}

#[test]
fn empty_profile_view_rejects_missing_default() {
    let profiles = [];
    let indexes = BTreeMap::new();
    let endpoints = aiperf_core::endpoints::EndpointRegistryBuilder::new().freeze();
    let view = EndpointProfileSet::new(&profiles, &indexes, &endpoints);
    assert!(view.default_endpoint_profile().is_err());
    assert_eq!(view.endpoint_profiles().len(), 0);
}
