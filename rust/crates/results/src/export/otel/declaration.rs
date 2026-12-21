// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Link-time declarations for OTLP live-service factories.

use std::any::TypeId;
use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Result, anyhow};
use linkme::distributed_slice;

use crate::export::otel::OtelLiveServiceFactory;

/// Destination for an OTLP live-service declaration.
///
/// The runtime-owned aggregate implements this trait, preserving the dependency
/// direction from this capability crate to its composition host.
pub trait OtelLiveServiceRegistrySink {
    /// Register a factory after its declaration identity has been checked.
    fn register_declared_otel_live_service(
        &mut self,
        declared_id: &str,
        factory: Arc<dyn OtelLiveServiceFactory>,
    ) -> Result<()>;
}

/// Stable source location for one OTLP declaration.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct OtelLiveServiceDeclarationOrigin {
    /// Package containing the declaration.
    pub package: &'static str,
    /// Package version containing the declaration.
    pub version: &'static str,
    /// Module containing the declaration.
    pub module: &'static str,
    /// Declaration source line.
    pub line: u32,
    /// Declaration source column.
    pub column: u32,
    /// Concrete factory type.
    pub implementation: &'static str,
}

/// Link-time declaration for one OTLP live-service factory.
pub struct OtelLiveServiceRegistration {
    /// Private package-bundle marker selected by application composition.
    pub bundle_type_id: fn() -> TypeId,
    /// Declaration source for deterministic diagnostics.
    pub origin: OtelLiveServiceDeclarationOrigin,
    /// Stable declared factory identity.
    pub id: &'static str,
    /// Construct and register the factory.
    pub register: fn(&mut dyn OtelLiveServiceRegistrySink) -> Result<()>,
}

/// Static OTLP live-service declarations linked into this executable.
#[distributed_slice]
pub static OTEL_LIVE_SERVICE_REGISTRATIONS: [OtelLiveServiceRegistration];

/// Register one [`OtelLiveServiceRegistration`] literal into
/// [`OTEL_LIVE_SERVICE_REGISTRATIONS`].
///
/// The registering crate depends on `aiperf-core` and `linkme` directly.
#[macro_export]
macro_rules! register_otel_live_service {
    ($value:expr $(,)?) => {
        ::aiperf_core::register! {
            slice: $crate::export::otel::OTEL_LIVE_SERVICE_REGISTRATIONS,
            ty: $crate::export::otel::OtelLiveServiceRegistration,
            value: $value
        }
    };
}

/// Apply declarations selected by one explicit package bundle.
pub fn apply_otel_live_service_bundle<M: 'static, R>(registry: &mut R) -> Result<()>
where
    R: OtelLiveServiceRegistrySink + Clone,
{
    apply_otel_live_service_declarations(
        registry,
        TypeId::of::<M>(),
        &OTEL_LIVE_SERVICE_REGISTRATIONS,
    )
}

/// Apply an injected declaration table selected by a private bundle marker.
pub fn apply_otel_live_service_declarations<R>(
    registry: &mut R,
    bundle_type_id: TypeId,
    registrations: &[OtelLiveServiceRegistration],
) -> Result<()>
where
    R: OtelLiveServiceRegistrySink + Clone,
{
    let mut declarations = registrations
        .iter()
        .filter(|registration| (registration.bundle_type_id)() == bundle_type_id)
        .collect::<Vec<_>>();
    declarations.sort_by_key(|registration| {
        (
            aiperf_core::registry::registry_id::normalize_ident(registration.id),
            registration.origin,
        )
    });
    validate_declarations(&declarations)?;

    let mut staged = registry.clone();
    for declaration in declarations {
        (declaration.register)(&mut staged)?;
    }
    *registry = staged;
    Ok(())
}

fn validate_declarations(declarations: &[&OtelLiveServiceRegistration]) -> Result<()> {
    let mut ids = BTreeMap::new();
    for declaration in declarations {
        let id = aiperf_core::registry::registry_id::RegistryId::new(declaration.id).map_err(
            |error| {
                anyhow!(
                    "invalid OTLP live-service declaration ID {:?}: {error}",
                    declaration.id
                )
            },
        )?;
        if let Some(existing) = ids.insert(id.clone(), declaration.origin) {
            return Err(anyhow!(
                "duplicate OTLP live-service declaration {:?}: {} {}:{}:{} ({}) and {} {}:{}:{} ({})",
                id.as_str(),
                existing.package,
                existing.module,
                existing.line,
                existing.column,
                existing.implementation,
                declaration.origin.package,
                declaration.origin.module,
                declaration.origin.line,
                declaration.origin.column,
                declaration.origin.implementation,
            ));
        }
    }
    Ok(())
}
