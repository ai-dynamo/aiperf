// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kernel-local declaration composition.
//!
//! The built-in actuators register through `crate::register_actuator!`
//! under [`BuiltinActuatorsMarker`]; the composed `AIPerfRegistry` applies
//! [`BuiltinActuators`].

pub mod declaration;

/// Package handle applying every actuator declared in this crate.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinActuators;

/// Private marker selecting this crate's actuator registrations.
pub(crate) struct BuiltinActuatorsMarker;

impl BuiltinActuators {
    /// Apply this crate's actuator registrations to `registry`.
    pub fn apply(
        registry: &mut crate::scheduling::actuator::ActuatorRegistry,
    ) -> anyhow::Result<()> {
        declaration::apply_actuator_bundle::<BuiltinActuatorsMarker>(registry)
    }
}
