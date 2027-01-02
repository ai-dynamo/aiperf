// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Declaration records, validation and application for the kernel's built-in
//! adaptive actuators, plus the origin and identity helpers every registry
//! category shares.

use std::any::TypeId;
use std::collections::BTreeMap;

use crate::adaptive::{
    ACTUATOR_REGISTRATIONS, ActuatorFactory, ActuatorRegistration, ActuatorRegistrySink,
};
use aiperf_core::registry::registry_id::RegistryId;
use anyhow::{Result, anyhow};
use std::sync::Arc;

use crate::scheduling::actuator::ActuatorRegistry;
use crate::scheduling::transactional::commit_on_clone;

/// Stable source location for a statically linked declaration.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct DeclarationOrigin {
    pub package: &'static str,
    pub version: &'static str,
    pub module: &'static str,
    pub line: u32,
    pub column: u32,
    pub implementation: &'static str,
}
pub fn apply_actuator_bundle<M: 'static>(registry: &mut ActuatorRegistry) -> Result<()> {
    apply_actuator_declarations(registry, TypeId::of::<M>(), &ACTUATOR_REGISTRATIONS)
}
pub fn apply_actuator_declarations(
    registry: &mut ActuatorRegistry,
    bundle_type_id: TypeId,
    registrations: &[ActuatorRegistration],
) -> Result<()> {
    let mut declarations = registrations
        .iter()
        .filter(|registration| (registration.bundle_type_id)() == bundle_type_id)
        .collect::<Vec<_>>();
    declarations.sort_by_key(|registration| (canonical_id(registration.id), registration.origin));
    validate_actuator_declarations(&declarations)?;

    commit_on_clone(registry, |staged| {
        for registration in declarations {
            (registration.register)(staged)?;
        }
        Ok(())
    })
}
pub fn register_declared_actuator(
    registry: &mut dyn ActuatorRegistrySink,
    declared_id: &str,
    factory: Arc<dyn ActuatorFactory + Send + Sync>,
) -> Result<()> {
    let declared = registry_id(declared_id, "actuator declaration")?;
    let actual = registry_id(factory.id(), "actuator factory")?;
    if declared != actual {
        return Err(anyhow!(
            "declared actuator ID {declared_id:?} does not match constructed actuator ID {:?}",
            factory.id()
        ));
    }
    registry.register_actuator(factory)
}
fn validate_actuator_declarations(declarations: &[&ActuatorRegistration]) -> Result<()> {
    // The actuator record carries `aiperf-adaptive`'s origin; the shared
    // validator reads this module's. The two are field-identical, so the
    // conversion is the boundary rather than a second validator.
    validate_declarations(
        declarations.iter().map(|registration| {
            let origin = registration.origin;
            (
                registration.id,
                DeclarationOrigin {
                    package: origin.package,
                    version: origin.version,
                    module: origin.module,
                    line: origin.line,
                    column: origin.column,
                    implementation: origin.implementation,
                },
            )
        }),
        "actuator",
    )
}
pub fn validate_declarations(
    declarations: impl Iterator<Item = (&'static str, DeclarationOrigin)>,
    category: &str,
) -> Result<()> {
    let mut ids = BTreeMap::new();
    for (id, origin) in declarations {
        let canonical = registry_id(id, category)?;
        if let Some(existing) = ids.insert(canonical.clone(), origin) {
            return Err(anyhow!(
                "duplicate {category} declaration {:?}: {} {}:{}:{} ({}) and {} {}:{}:{} ({})",
                canonical.as_str(),
                existing.package,
                existing.module,
                existing.line,
                existing.column,
                existing.implementation,
                origin.package,
                origin.module,
                origin.line,
                origin.column,
                origin.implementation,
            ));
        }
    }
    Ok(())
}
pub fn registry_id(id: &str, category: &str) -> Result<RegistryId> {
    RegistryId::new(id)
        .map_err(|error| anyhow!("invalid {category} declaration ID {id:?}: {error}"))
}
pub fn canonical_id(id: &str) -> String {
    aiperf_core::registry::registry_id::normalize_ident(id)
}
