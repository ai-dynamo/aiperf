// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The distributed-hooks bundle this crate declares into with
//! `crate::register_distributed_hooks!`. The public bundle has a
//! private selector, so only this crate can declare into it.

use std::any::TypeId;

use crate::runtime::extensions::AIPerfRegistry;
use crate::runtime::extensions::declaration::apply_distributed_hooks_bundle;

/// The process-local distributed execution hooks.
#[derive(Clone, Copy, Debug, Default)]
pub struct DistributedHooksBundle;

/// Private selector for [`DistributedHooksBundle`].
struct DistributedHooksBundleSelector;

impl DistributedHooksBundle {
    /// Register every hook declared into this bundle, atomically.
    pub fn apply(registry: &mut AIPerfRegistry) -> anyhow::Result<()> {
        apply_distributed_hooks_bundle::<DistributedHooksBundleSelector>(registry)
    }
}

/// The bundle selector the distributed-hooks declaration names.
pub(crate) fn distributed_hooks_bundle_type_id() -> TypeId {
    TypeId::of::<DistributedHooksBundleSelector>()
}
