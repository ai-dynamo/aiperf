// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_workloads::graph::recorded_agent::CanonicalReplayFixture;

#[test]
fn canonical_fixture_is_owned_by_recorded_agent_crate() {
    let fixture = CanonicalReplayFixture::load().unwrap();
    assert!(!fixture.manifest.tasks.is_empty());
}
