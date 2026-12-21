// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public graph error compatibility regressions.

use aiperf_workloads::graph::conditional::ConditionalError;
use aiperf_workloads::graph::scheduler::StartAnchorError;

#[test]
fn public_tuple_errors_support_external_construction_and_field_access() {
    let conditional = ConditionalError("conditional".to_owned());
    assert_eq!(conditional.0, "conditional");

    let start_anchor = StartAnchorError("start anchor".to_owned());
    assert_eq!(start_anchor.0, "start anchor");
}
