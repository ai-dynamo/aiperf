// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Value-limited resource settings exposed by the operator's producer process.

use serde::{Deserialize, Serialize};

/// One role's effective CPU and memory quantity strings.
#[derive(Clone, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Requests {
    /// Kubernetes CPU quantity.
    pub cpu: String,
    /// Kubernetes memory quantity.
    pub memory: String,
}

/// Resource defaults used to render the three regular workload containers.
#[derive(Clone, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct RoleResources {
    /// Native controller settings.
    pub controller: Requests,
    /// Results sidecar settings.
    pub results_sidecar: Requests,
    /// Native worker-group settings.
    pub worker_group: Requests,
}

/// Versioned payload inside the operator's `workload_resources` health probe result.
#[derive(Clone, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct OperatorResourceProbe {
    /// Wire contract version; consumers require one.
    pub schema_version: u32,
    /// False when values cannot safely be represented as diagnostic quantities.
    pub available: bool,
    /// Effective values, absent rather than guessed when unavailable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resources: Option<RoleResources>,
}
