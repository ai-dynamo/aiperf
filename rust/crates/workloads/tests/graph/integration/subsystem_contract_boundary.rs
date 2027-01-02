// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_workloads::graph::supplement::TraceBackendIdentity;

#[test]
fn trace_backend_identity_rejects_unknown_artifact_labels() {
    assert!(TraceBackendIdentity::parse("local").is_ok());
    assert!(TraceBackendIdentity::parse("docker:sha256:abc").is_ok());
    assert!(TraceBackendIdentity::parse("unknown").is_err());
}
