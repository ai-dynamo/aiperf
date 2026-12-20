// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native endpoint declaration records and package composition handles.

use std::any::TypeId;

use linkme::distributed_slice;

use crate::endpoints::{
    EndpointDescriptor, EndpointRegistryBuilder, EndpointRegistryError, EndpointType,
};

/// Stable source identity used only to make declaration diagnostics deterministic.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct DeclarationOrigin {
    /// Module containing the declaration.
    pub module: &'static str,
    /// Declaring implementation type.
    pub implementation: &'static str,
}

/// Explicit authorities available while endpoint registrations are applied.
#[derive(Clone, Copy, Debug, Default)]
pub struct EndpointFactoryBindings;

/// A declaration-owned descriptor made available to adapter implementations.
pub trait EndpointDescriptorProvider {
    /// Return the descriptor emitted by this implementation's declaration.
    fn endpoint_descriptor(&self) -> &'static EndpointDescriptor;
}

/// One statically linked endpoint declaration.
pub struct EndpointRegistration {
    /// Private package marker selecting this record.
    pub bundle_type_id: fn() -> TypeId,
    /// Stable declaration identity for deterministic ordering and diagnostics.
    pub origin: DeclarationOrigin,
    /// Capability metadata declared with the implementation.
    pub descriptor: &'static EndpointDescriptor,
    /// Closed protocol-v1 identity, if this declaration owns one.
    pub v1_type: Option<EndpointType>,
    /// Typed factory construction deferred until static validation completes.
    pub register: fn(
        &mut EndpointRegistryBuilder,
        &EndpointFactoryBindings,
    ) -> Result<(), EndpointRegistryError>,
}

#[distributed_slice]
/// Endpoint records linked into this package.
pub static ENDPOINT_REGISTRATIONS: [EndpointRegistration];

/// Register one [`EndpointRegistration`] literal into [`ENDPOINT_REGISTRATIONS`].
///
/// The registering crate depends on `aiperf-core` and `linkme` directly. The
/// literal's `descriptor` names a `static` [`EndpointDescriptor`] that the
/// implementation's `descriptor()` and [`EndpointDescriptorProvider`] return.
#[macro_export]
macro_rules! register_endpoint {
    ($value:expr $(,)?) => {
        $crate::register! {
            slice: $crate::endpoints::ENDPOINT_REGISTRATIONS,
            ty: $crate::endpoints::EndpointRegistration,
            value: $value
        }
    };
}

/// Apply all registrations selected by one package-private bundle marker.
pub fn apply_endpoint_bundle<M: 'static>(
    builder: &mut EndpointRegistryBuilder,
    bindings: &EndpointFactoryBindings,
) -> Result<(), EndpointRegistryError> {
    let bundle_type_id = TypeId::of::<M>();
    let registrations = ENDPOINT_REGISTRATIONS
        .iter()
        .filter(|registration| (registration.bundle_type_id)() == bundle_type_id)
        .collect::<Vec<_>>();
    builder.apply_declarations(&registrations, bindings)
}
