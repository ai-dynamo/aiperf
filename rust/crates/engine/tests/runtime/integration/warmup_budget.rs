// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Coverage for `aiperf_workloads::agentx::trajectory_source::total_warmup_requests`:
//! the additive per-lane warmup budget rule (mandatory primers plus an
//! optional per-lane quota) and its fallback when the primer vector cannot
//! be attributed one-to-one to the live lanes.

use aiperf_workloads::agentx::trajectory_source::total_warmup_requests;

#[test]
fn the_per_lane_budget_is_additive_to_mandatory_primers() {
    let primers_by_lane = [1, 1, 0];
    let total = total_warmup_requests(&primers_by_lane, 3, Some(4));
    assert_eq!(total, 14);
}

#[test]
fn an_unauthored_budget_leaves_the_primer_count_alone() {
    let primers_by_lane = [1, 1, 0];
    let total = total_warmup_requests(&primers_by_lane, 3, None);
    assert_eq!(total, 2);
}

#[test]
fn a_primer_count_mismatch_drops_the_additive_form() {
    let primers_by_lane = [1, 1];
    let total = total_warmup_requests(&primers_by_lane, 3, Some(4));
    assert_eq!(total, 12);
}

#[test]
fn multi_node_primers_accumulate_before_the_quota_is_added() {
    let primers_by_lane = [3, 2, 0, 1];
    let total = total_warmup_requests(&primers_by_lane, 4, Some(2));
    assert_eq!(total, 6 + 8);
}
