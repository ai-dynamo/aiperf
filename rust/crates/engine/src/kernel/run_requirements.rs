// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Type-erased validated component configs and the requirements a workload
//! places on its transport and authored resources.

use std::{any::Any, collections::BTreeSet, fmt::Debug};

/// Config-specific requirements computed by a workload factory.
///
/// This gates config-level transport policy (e.g. the isolated endpoint-control
/// HTTP client) and authored resource presence. It is **not** a compatibility
/// predicate: no field admits or rejects a transport×workload combination.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkloadRequirements {
    /// Required transport feature IDs for config-level transport gating (e.g.
    /// `endpoint_control_http`). Empty for built-in workloads.
    pub transport_features: BTreeSet<String>,
    /// Required/optional/forbidden authored resource blocks.
    pub resources: ResourceRequirementsV2,
}

/// Presence rule for one workload-scoped resource block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResourceRequirementV2 {
    /// The selected workload cannot prepare without this resource.
    Required,
    /// The resource may be present or omitted.
    Optional,
    /// Presence would create inert or unsafe configuration and is rejected.
    Forbidden,
}

/// Closed presence matrix returned by every workload factory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResourceRequirementsV2 {
    /// Model-selection policy.
    pub models: ResourceRequirementV2,
    /// Endpoint profiles.
    pub endpoints: ResourceRequirementV2,
    /// Native metric policy.
    pub metrics: ResourceRequirementV2,
    /// Generic artifact policy.
    pub artifacts: ResourceRequirementV2,
    /// Sidecar resources.
    pub sidecars: ResourceRequirementV2,
    /// Native streaming dataset resources.
    pub dataset_streams: ResourceRequirementV2,
}

impl ResourceRequirementsV2 {
    /// Resource matrix shared by inference workloads in protocol v2.
    ///
    /// Streams stay forbidden here: a finite inference workload that received a
    /// stream resource would silently ignore it.
    #[must_use]
    pub const fn inference() -> Self {
        Self {
            models: crate::kernel::run_requirements::ResourceRequirementV2::Required,
            endpoints: crate::kernel::run_requirements::ResourceRequirementV2::Required,
            metrics: crate::kernel::run_requirements::ResourceRequirementV2::Optional,
            artifacts: crate::kernel::run_requirements::ResourceRequirementV2::Optional,
            sidecars: crate::kernel::run_requirements::ResourceRequirementV2::Optional,
            dataset_streams: crate::kernel::run_requirements::ResourceRequirementV2::Forbidden,
        }
    }

    /// Resource matrix for a native streaming shadow-replay workload.
    #[must_use]
    pub const fn shadow_replay() -> Self {
        Self {
            models: crate::kernel::run_requirements::ResourceRequirementV2::Required,
            endpoints: crate::kernel::run_requirements::ResourceRequirementV2::Required,
            metrics: crate::kernel::run_requirements::ResourceRequirementV2::Optional,
            artifacts: crate::kernel::run_requirements::ResourceRequirementV2::Optional,
            sidecars: crate::kernel::run_requirements::ResourceRequirementV2::Optional,
            dataset_streams: crate::kernel::run_requirements::ResourceRequirementV2::Required,
        }
    }

    pub fn entries(self) -> [(RunResourceV2, ResourceRequirementV2); 6] {
        [
            (
                crate::kernel::run_requirements::RunResourceV2::Models,
                self.models,
            ),
            (
                crate::kernel::run_requirements::RunResourceV2::Endpoints,
                self.endpoints,
            ),
            (
                crate::kernel::run_requirements::RunResourceV2::Metrics,
                self.metrics,
            ),
            (
                crate::kernel::run_requirements::RunResourceV2::Artifacts,
                self.artifacts,
            ),
            (
                crate::kernel::run_requirements::RunResourceV2::Sidecars,
                self.sidecars,
            ),
            (
                crate::kernel::run_requirements::RunResourceV2::DatasetStreams,
                self.dataset_streams,
            ),
        ]
    }
}

impl Default for ResourceRequirementsV2 {
    fn default() -> Self {
        Self::inference()
    }
}

/// Type-erased, strictly validated transport configuration.
pub trait ValidatedTransportConfig: Debug + Send + Sync {
    /// Return the concrete startup-only value for a registered pair factory.
    fn as_any(&self) -> &dyn Any;

    /// Consume the erased startup value for a pair that owns its preparation.
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync>;
}

/// Type-erased, strictly validated workload configuration.
pub trait ValidatedWorkloadConfig: Debug + Send + Sync {
    /// Return the concrete startup-only value for a registered pair factory.
    fn as_any(&self) -> &dyn Any;

    /// Consume the erased startup value for a pair that owns its preparation.
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync>;
}

/// Resource fields whose presence is workload-classified.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum RunResourceV2 {
    /// Model-selection policy.
    Models,
    /// Endpoint profiles.
    Endpoints,
    /// Native metrics policy.
    Metrics,
    /// Generic artifact policy.
    Artifacts,
    /// Sidecar resources.
    Sidecars,
    /// Native streaming dataset resources.
    DatasetStreams,
}

impl RunResourceV2 {
    /// Stable authored field name.
    #[must_use]
    pub const fn field_name(self) -> &'static str {
        match self {
            Self::Models => "models",
            Self::Endpoints => "endpoints",
            Self::Metrics => "metrics",
            Self::Artifacts => "artifacts",
            Self::Sidecars => "sidecars",
            Self::DatasetStreams => "dataset_streams",
        }
    }
}

impl<T> ValidatedTransportConfig for T
where
    T: Any + Debug + Send + Sync,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync> {
        self
    }
}

impl<T> ValidatedWorkloadConfig for T
where
    T: Any + Debug + Send + Sync,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync> {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::{ValidatedTransportConfig, ValidatedWorkloadConfig};

    #[derive(Debug, PartialEq)]
    struct Config(u32);

    #[test]
    fn validated_transport_config_retains_its_concrete_value() {
        let config: Box<dyn ValidatedTransportConfig> = Box::new(Config(7));
        assert_eq!(
            config.as_ref().as_any().downcast_ref::<Config>(),
            Some(&Config(7))
        );
        assert_eq!(*config.into_any().downcast::<Config>().unwrap(), Config(7));
    }

    #[test]
    fn validated_workload_config_retains_its_concrete_value() {
        let config: Box<dyn ValidatedWorkloadConfig> = Box::new(Config(11));
        assert_eq!(
            config.as_ref().as_any().downcast_ref::<Config>(),
            Some(&Config(11))
        );
        assert_eq!(*config.into_any().downcast::<Config>().unwrap(), Config(11));
    }
}
