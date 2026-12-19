// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Link-time declarations for adaptive control-variable actuator factories.
//!
//! The slice and its record type live here because this crate owns both halves
//! of the seam they name: the factory trait ([`ActuatorFactory`]) and the sink
//! trait ([`ActuatorRegistrySink`]) the record registers into. The application
//! registry that implements the sink is in a crate that depends on this one,
//! so it is reached through the trait rather than named.
//!
//! Linked declarations are inert until an application selects one of the
//! explicit bundle handles.

use std::any::TypeId;
use std::sync::Arc;

use anyhow::Result;
use linkme::distributed_slice;

use crate::adaptive::actuator::ActuatorFactory;

/// Stable source location for a statically linked actuator declaration.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct DeclarationOrigin {
    /// Package that declared the factory.
    pub package: &'static str,
    /// Package version that declared the factory.
    pub version: &'static str,
    /// Module containing the declaration.
    pub module: &'static str,
    /// Source line of the declaration.
    pub line: u32,
    /// Source column of the declaration.
    pub column: u32,
    /// Concrete implementation named by the declaration.
    pub implementation: &'static str,
}

/// Destination for a typed actuator declaration.
///
/// The application-owned actuator registry implements this boundary without
/// forcing this crate to depend on it.
pub trait ActuatorRegistrySink {
    /// Register one actuator factory whose declarative identity has already
    /// been checked against the constructed factory's own id.
    fn register_actuator(&mut self, factory: Arc<dyn ActuatorFactory + Send + Sync>) -> Result<()>;
}

/// Link-time declaration for one adaptive actuator factory.
pub struct ActuatorRegistration {
    /// Private package-bundle marker selected by the application.
    pub bundle_type_id: fn() -> TypeId,
    /// Declaration source used for deterministic ordering and diagnostics.
    pub origin: DeclarationOrigin,
    /// Stable declared actuator identifier.
    pub id: &'static str,
    /// Register the declared actuator through the sink.
    pub register: fn(&mut dyn ActuatorRegistrySink) -> Result<()>,
}

/// Link-time declarations for adaptive actuator factories.
#[distributed_slice]
pub static ACTUATOR_REGISTRATIONS: [ActuatorRegistration];

/// Register one [`ActuatorRegistration`] literal into [`ACTUATOR_REGISTRATIONS`].
///
/// The registering crate depends on `aiperf-core` and `linkme` directly.
#[macro_export]
macro_rules! register_actuator {
    ($value:expr $(,)?) => {
        ::aiperf_core::register! {
            slice: $crate::adaptive::ACTUATOR_REGISTRATIONS,
            ty: $crate::adaptive::ActuatorRegistration,
            value: $value
        }
    };
}
