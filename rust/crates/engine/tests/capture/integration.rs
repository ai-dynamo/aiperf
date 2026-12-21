// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites for the owning package.

#[path = "integration/accuracy_extension.rs"]
mod accuracy_extension;

#[path = "integration/control_hook_uds.rs"]
mod control_hook_uds;

#[path = "integration/network_latency_targets.rs"]
mod network_latency_targets;

#[cfg(feature = "test-util")]
#[path = "integration/server_metrics_native.rs"]
mod server_metrics_native;

#[path = "integration/shard_artifacts.rs"]
mod shard_artifacts;
