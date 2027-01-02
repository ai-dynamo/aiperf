// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct-owner integration coverage for replay lifecycle contracts.

use std::collections::BTreeMap;

use aiperf_workloads::graph::replay::ReplayRunIdentity;

#[test]
fn replay_identity_is_available_from_its_direct_owner() {
    let identity = ReplayRunIdentity::for_checkpoint(
        "run-1",
        "root-digest",
        "manifest-digest",
        BTreeMap::new(),
        BTreeMap::new(),
        "cache-namespace",
    );

    assert_eq!(identity.label(), "run-1");
}
