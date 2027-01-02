// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The workload bundles this crate declares into with
//! `aiperf_engine::register_workload!`. Each public bundle has a private
//! selector, so only this crate can declare into it.

use std::any::TypeId;

use aiperf_engine::runtime::extensions::AIPerfRegistry;
use aiperf_engine::runtime::extensions::declaration::{
    WorkloadFactoryBindings, apply_workload_bundle,
};

/// The native-first `static_accuracy` workload.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NativeStaticAccuracyWorkloads;

/// Private selector for [`NativeStaticAccuracyWorkloads`].
struct NativeStaticAccuracyWorkloadsBundle;

impl NativeStaticAccuracyWorkloads {
    /// Register every workload declared into this bundle, atomically.
    pub(crate) fn apply(
        registry: &mut AIPerfRegistry,
        bindings: &WorkloadFactoryBindings,
    ) -> anyhow::Result<()> {
        apply_workload_bundle::<NativeStaticAccuracyWorkloadsBundle>(registry, bindings)
    }
}

/// The bundle selector the `static_accuracy` declaration names.
pub(crate) fn native_static_accuracy_workloads_bundle_type_id() -> TypeId {
    TypeId::of::<NativeStaticAccuracyWorkloadsBundle>()
}

/// The live `agent` workload with the Docker environment source bound.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NativeAgentWorkloads;

/// Private selector for [`NativeAgentWorkloads`].
struct NativeAgentWorkloadsBundle;

impl NativeAgentWorkloads {
    /// Register every workload declared into this bundle, atomically.
    pub(crate) fn apply(
        registry: &mut AIPerfRegistry,
        bindings: &WorkloadFactoryBindings,
    ) -> anyhow::Result<()> {
        apply_workload_bundle::<NativeAgentWorkloadsBundle>(registry, bindings)
    }
}

/// The bundle selector the `agent` declaration names.
pub(crate) fn native_agent_workloads_bundle_type_id() -> TypeId {
    TypeId::of::<NativeAgentWorkloadsBundle>()
}
