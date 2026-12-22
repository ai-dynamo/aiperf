// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct-owner integration coverage for tool-dispatch contracts.

use aiperf_workloads::graph::tools::ToolDispatchRequest;

#[test]
fn tool_dispatch_request_is_available_from_its_direct_owner() {
    let request = ToolDispatchRequest::new("call-1", "pwd");

    assert_eq!(request.call_id, "call-1");
    assert_eq!(request.command, "pwd");
}
