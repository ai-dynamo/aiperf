// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live-registry projection for the workload-owned neutral option validator.

use aiperf_core::endpoints::EndpointRegistry;
use aiperf_core::model::exchange::catalog::TransportDescriptor;
use aiperf_core::registry::registry_option::{
    CategoryLocalDeferral, CategoryLocalRule, RegistryCapabilityProjection, RegistryConstraintSet,
};
use aiperf_workloads::dataset::SamplerRegistry;
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::planning::RegistryValidationView;

use crate::runtime::extensions::AIPerfRegistry;

#[cfg(test)]
use aiperf_workloads::planning::{
    RegistryOptionInventory, canonical_option, registry_rule,
    transport_option_capability_projection,
};

/// Pure validator bound to the exact live registry composition.
pub(crate) type RegistryOptionValidator<'a> =
    aiperf_workloads::planning::RegistryOptionValidator<'a, AIPerfRegistry>;

impl RegistryValidationView for AIPerfRegistry {
    fn dataset_formats(&self) -> &LoaderRegistry {
        AIPerfRegistry::dataset_formats(self)
    }

    fn samplers(&self) -> &SamplerRegistry {
        AIPerfRegistry::samplers(self)
    }

    fn endpoints(&self) -> &EndpointRegistry {
        AIPerfRegistry::endpoints(self)
    }

    fn transport_descriptors(&self) -> Vec<&'static TransportDescriptor> {
        AIPerfRegistry::transport_descriptors(self)
    }

    fn exporter_ids(&self) -> Vec<&str> {
        self.exporters().names().collect()
    }

    fn workload_ids(&self) -> Vec<&str> {
        self.workload_descriptors()
            .into_iter()
            .map(|descriptor| descriptor.id)
            .collect()
    }

    fn option_constraint_sets(&self) -> &[RegistryConstraintSet] {
        AIPerfRegistry::option_constraint_sets(self)
    }

    fn option_capability_projections(&self) -> &[RegistryCapabilityProjection] {
        AIPerfRegistry::option_capability_projections(self)
    }

    fn option_deferrals(&self) -> &[CategoryLocalDeferral] {
        AIPerfRegistry::option_deferrals(self)
    }

    fn category_local_rules(&self) -> &[CategoryLocalRule] {
        AIPerfRegistry::category_local_rules(self)
    }
}

#[cfg(test)]
use aiperf_core::registry::registry_option::{
    Capability, CapabilityRequirement, RegistryComponentId, RegistrySubject,
};
#[cfg(test)]
use std::collections::BTreeSet;

#[cfg(test)]
mod tests;
