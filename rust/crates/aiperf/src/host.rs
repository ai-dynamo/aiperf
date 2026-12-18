// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The stock plugin-registry composition below the native command host.
//!
//! The `cli-host` layer. [`accuracy_native::NativeAIPerfRegistryFactory`] is the one registry
//! both the `aiperf` parent and its `--execute-v2` child build: the stock
//! in-tree registry plus the registrations the runtime cannot make itself
//! because their owners sit above it — the native-first `static_accuracy`
//! workload ([`accuracy_native`]), the live `agent` workload with the Docker
//! environment source bound ([`agent_native`]), and, by feature, the
//! distributed hooks and the declaration-retention
//! fixture.

pub mod accuracy_native;
pub mod agent_native;
mod extensions;
