// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "support/channel_source.rs"]
mod channel_source;
#[path = "support/fake_apiserver.rs"]
mod fake_apiserver;
#[path = "support/logs.rs"]
mod logs;
#[path = "support/sim.rs"]
mod sim;

#[path = "integration/adversarial_reconcile.rs"]
mod adversarial_reconcile;
#[path = "integration/engine_cycle.rs"]
mod engine_cycle;
#[path = "integration/engine_topology.rs"]
mod engine_topology;
#[path = "integration/namespace_claim.rs"]
mod namespace_claim;
#[path = "integration/reconcile_cycle.rs"]
mod reconcile_cycle;
#[path = "integration/status_subresource_binding.rs"]
mod status_subresource_binding;

#[cfg(unix)]
#[path = "integration/native_role_lifecycle.rs"]
mod native_role_lifecycle;
