// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact comparison of API-canonicalized resource quantities, without rounding.

use std::collections::BTreeMap;

use aiperf_core::kubernetes_contracts::quantity::nanounits;
use k8s_openapi::{
    api::core::v1::ResourceRequirements, apimachinery::pkg::api::resource::Quantity,
};

pub(crate) fn resources_match(
    expected: &Option<ResourceRequirements>,
    actual: &Option<ResourceRequirements>,
) -> bool {
    match (expected, actual) {
        (None, None) => true,
        (Some(expected), Some(actual)) => {
            expected.claims == actual.claims
                && quantity_map_matches(&expected.requests, &actual.requests)
                && quantity_map_matches(&expected.limits, &actual.limits)
        }
        _ => false,
    }
}

fn quantity_map_matches(
    expected: &Option<BTreeMap<String, Quantity>>,
    actual: &Option<BTreeMap<String, Quantity>>,
) -> bool {
    let empty = BTreeMap::new();
    let expected = expected.as_ref().unwrap_or(&empty);
    let actual = actual.as_ref().unwrap_or(&empty);
    expected.len() == actual.len()
        && expected.iter().all(|(key, value)| {
            actual
                .get(key)
                .is_some_and(|other| match (nanounits(&value.0), nanounits(&other.0)) {
                    (Some(expected), Some(actual)) => expected == actual,
                    _ => false,
                })
        })
}
