// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Passive original Compose image observations and exact payload byte identities.
//! These records contain no image bytes, runtime handles or admission authority.
//! Parsing cannot prove service coverage, image export or Fresh import success.

pub mod inventory;

use std::{collections::BTreeSet, fmt};

use serde::{Deserialize, Deserializer, Serialize};

pub use inventory::ComposeImageInputInventory;

use crate::execution::contracts::execution::DockerImageSelection;
use crate::model::wire::agent_stage::AgentStageTask;
use crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity;
use crate::model::wire::image::{is_sha256_digest, is_sha256_hex};

const SCHEMA: &str = "aiperf.eval.compose-image-handoff/4";

/// Original source role for one Compose image context. This preserves a source
/// that has no service image instead of inventing one during handoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComposeImageSourceRole {
    /// An authored service has an image/build source context.
    Service,
    /// Compose delegates this service to a provider without an image/build source.
    ProviderBacked,
    /// A Compose image-type volume supplies this source context.
    ImageVolume,
}

/// Why the original provider could not establish its selected configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComposeImageConfigurationUnobserved {
    /// The actual daemon API is too old to report the needed selection evidence.
    DaemonApiTooOld,
    /// Several configurations were exported without evidence selecting one child.
    MultipleConfigurationsWithoutSelectionEvidence,
}

/// Descriptive image-configuration provenance, never Fresh reuse authority.
/// Unobserved is not malformed or known-wrong data and never refuses ordinary
/// authored startup. Exact reuse additionally requires original/provider proof.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum ComposeImageConfiguration {
    /// Actual configuration bytes established for the original image value,
    /// not an opaque selector digest or proof of instantiated runtime facts.
    Known {
        /// Byte identity authenticated independently against the original export.
        identity: ArtifactCaptureFileIdentity,
    },
    /// The original child is unestablished; preserve full archive/index evidence.
    Unobserved {
        /// Actual observation limitation, not permission to ignore bad evidence.
        reason: ComposeImageConfigurationUnobserved,
    },
}

impl ComposeImageConfiguration {
    /// Passive optional observation, not an image-import or exact-reuse admission.
    pub fn observed_identity(&self) -> Option<&ArtifactCaptureFileIdentity> {
        match self {
            Self::Known { identity } => Some(identity),
            Self::Unobserved { .. } => None,
        }
    }
}

/// Actual acquired image context, independent of any instantiated selection.
/// This records build/pull/cache-selected DATA, not acquisition event history.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComposeImageAcquisitionContext {
    /// Actual opaque local handle, never substituted for a config/manifest digest.
    pub image_id: String,
    /// Original effective requested platform, if any; explicit empty stays distinct.
    pub requested_platform: Option<String>,
    /// Actual observed server maximum API version, not negotiated-field support.
    pub daemon_api_version: Option<String>,
}

/// One actual image export, not registry publication or a daemon capability.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComposeImagePayloadDescriptor {
    /// Original actual acquisition context; repository/tag remains per service.
    pub acquisition: ComposeImageAcquisitionContext,
    /// Original selected-image facts only when genuinely observed. An acquired
    /// but uninstantiated image need not have a selected child or native workdir.
    /// Absence never authorizes a new probe or a fabricated default directory.
    pub selection: Option<DockerImageSelection>,
    /// Known configuration bytes or an explicit original selection-evidence gap.
    pub configuration: ComposeImageConfiguration,
    /// Exact complete OCI index bytes, when the actual export has an OCI index.
    /// All actually exported configurations remain in the complete archive; this
    /// does not claim that absent/unacquired platform blobs were fetched.
    pub index: Option<ArtifactCaptureFileIdentity>,
    /// Complete original image archive, retained outside this description.
    pub archive: ArtifactCaptureFileIdentity,
}

/// Image selection for one genuinely observed Compose instance, including exited ones.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComposeImageInstanceBinding {
    /// Original provider observation ordinal within this service, not a scale
    /// request, container ID, live handle or permission to create an instance.
    pub instance: u64,
    /// Index of this instance's actual image in the handoff's payload descriptions.
    pub payload: u64,
}

/// Original image coverage for one service in the actual selected Compose context.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComposeServiceImageBinding {
    /// Original service identity, not a container lookup name. Shape validation
    /// does not impose an additional service-name or task-string length cap.
    pub service: String,
    /// Original source role, including provider-backed and image-volume contexts
    /// whose image observations remain absent or incomplete.
    pub source_role: ComposeImageSourceRole,
    /// Original resolved selector when recorded. Absence does not authorize a
    /// later tag lookup or imply that an image was built or acquired.
    pub source_reference: Option<String>,
    /// Set of actual image selections, including builds, pulls and daemon-local
    /// cache hits, not acquisition events. A zero-instance or dormant service may
    /// have an image without having an instantiated service.
    pub acquired_payloads: Vec<u64>,
    /// Every genuinely observed instance, including accepted exited services.
    /// Different replicas may select different images; no equality is inferred.
    pub instances: Vec<ComposeImageInstanceBinding>,
}

/// Sealed descriptive correspondence, never original custody or Fresh admission.
///
/// The original provider owns context/profile/scale/sample selection and must
/// supply independent expected coverage. Empty instance lists do not prove an
/// error or authorize activating a dormant service. Images describe neither
/// writable layers/volumes nor process state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ComposeImageHandoffDescriptor {
    schema: String,
    /// Original source/member facts; standalone receipt absence stays explicit.
    pub source: AgentStageTask,
    /// Original source/topology custody digest, not the new verifier's network
    /// projection or a runtime token. The owner joins it to retained source.
    pub topology_sha256: String,
    /// Exact original inventory observation sealed with this description. It
    /// preserves provider-backed and image-volume source roles without inventing
    /// service images. A new verifier authenticates against this value, never a
    /// fresh cache lookup.
    pub inventory: ComposeImageInputInventory,
    /// Original image payload identities; bytes and held readers are not serialized.
    pub payloads: Vec<ComposeImagePayloadDescriptor>,
    /// Coverage of the actual original Compose context, not just authored YAML keys.
    pub services: Vec<ComposeServiceImageBinding>,
}

impl ComposeImageHandoffDescriptor {
    /// Record original observations after shape checks only. This does not
    /// validate a provider observation, payload bytes or effective service coverage.
    #[cfg(any(test, feature = "test-util"))]
    pub fn new(
        source: AgentStageTask,
        topology_sha256: String,
        inventory: ComposeImageInputInventory,
        payloads: Vec<ComposeImagePayloadDescriptor>,
        services: Vec<ComposeServiceImageBinding>,
    ) -> Result<Self, ComposeImageHandoffError> {
        let descriptor = Self {
            schema: SCHEMA.into(),
            source,
            topology_sha256,
            inventory,
            payloads,
            services,
        };
        descriptor.validate()?;
        Ok(descriptor)
    }

    /// Check descriptive shape without inferring complete coverage, portable
    /// image equivalence, native execution, provider support or live authority.
    pub fn validate(&self) -> Result<(), ComposeImageHandoffError> {
        if self.schema != SCHEMA {
            return Err(ComposeImageHandoffError::Schema);
        }
        if !is_sha256_hex(&self.topology_sha256) {
            return Err(ComposeImageHandoffError::Topology);
        }
        if self.inventory.project.is_empty() || self.inventory.project.contains('\0') {
            return Err(ComposeImageHandoffError::Inventory);
        }
        let mut inventory_instances = BTreeSet::new();
        let mut inventory_services = BTreeSet::new();
        for service in &self.inventory.services {
            let context = &service.context;
            if context.service.is_empty()
                || context
                    .source_reference
                    .as_ref()
                    .is_some_and(|value| value.is_empty() || value.contains('\0'))
                || context
                    .requested_platform
                    .as_ref()
                    .is_some_and(|value| value.contains('\0'))
                || !inventory_services.insert(context.service.as_str())
            {
                return Err(ComposeImageHandoffError::Inventory);
            }
            let mut acquired = BTreeSet::new();
            for acquisition in &service.acquired {
                if !is_sha256_digest(&acquisition.image_id)
                    || acquisition
                        .requested_platform
                        .as_ref()
                        .is_some_and(|value| value.contains('\0'))
                    || acquisition
                        .daemon_api_version
                        .as_ref()
                        .is_some_and(|version| {
                            version.is_empty() || version.chars().any(char::is_control)
                        })
                    || !acquired.insert(acquisition.image_id.as_str())
                {
                    return Err(ComposeImageHandoffError::Inventory);
                }
            }
            for instance in &service.instances {
                if instance.service != context.service
                    || !is_sha256_hex(&instance.container_id)
                    || !is_sha256_digest(&instance.image_id)
                    || instance.state.is_empty()
                    || !acquired.contains(instance.image_id.as_str())
                    || !inventory_instances.insert(instance.container_id.as_str())
                {
                    return Err(ComposeImageHandoffError::Inventory);
                }
            }
        }
        for instance in &self.inventory.unbound_instances {
            if !is_sha256_hex(&instance.container_id)
                || !is_sha256_digest(&instance.image_id)
                || instance.state.is_empty()
                || !inventory_instances.insert(instance.container_id.as_str())
            {
                return Err(ComposeImageHandoffError::Inventory);
            }
        }
        for payload in &self.payloads {
            let acquisition = &payload.acquisition;
            if !is_sha256_digest(&acquisition.image_id)
                || acquisition
                    .requested_platform
                    .as_ref()
                    .is_some_and(|value| value.contains('\0'))
                || acquisition
                    .daemon_api_version
                    .as_ref()
                    .is_some_and(|version| {
                        version.is_empty() || version.chars().any(char::is_control)
                    })
            {
                return Err(ComposeImageHandoffError::ImageObservation);
            }
            if let Some(selection) = &payload.selection {
                selection
                    .validate()
                    .map_err(|_| ComposeImageHandoffError::ImageObservation)?;
                if selection.image_id() != acquisition.image_id
                    || acquisition.requested_platform.as_deref()
                        != Some(selection.platform_argument())
                {
                    return Err(ComposeImageHandoffError::ImageObservation);
                }
            }
            if payload.archive.length == 0
                || payload
                    .configuration
                    .observed_identity()
                    .is_some_and(|identity| identity.length == 0)
                || payload
                    .index
                    .as_ref()
                    .is_some_and(|identity| identity.length == 0)
            {
                return Err(ComposeImageHandoffError::PayloadIdentity);
            }
        }
        let valid_payload =
            |index: u64| usize::try_from(index).is_ok_and(|index| index < self.payloads.len());
        let mut inventory = std::collections::BTreeMap::new();
        for service in &self.inventory.services {
            if inventory
                .insert(service.context.service.as_str(), service)
                .is_some()
            {
                return Err(ComposeImageHandoffError::Inventory);
            }
        }
        let mut services = BTreeSet::new();
        for service in &self.services {
            if !services.insert(&service.service) {
                return Err(ComposeImageHandoffError::DuplicateService);
            }
            let inventory_service = inventory
                .remove(service.service.as_str())
                .ok_or(ComposeImageHandoffError::Inventory)?;
            if service.source_role != inventory_service.context.role
                || service.source_reference != inventory_service.context.source_reference
            {
                return Err(ComposeImageHandoffError::Inventory);
            }
            let mut acquired = BTreeSet::new();
            for index in &service.acquired_payloads {
                if !valid_payload(*index) {
                    return Err(ComposeImageHandoffError::PayloadReference);
                }
                if !acquired.insert(*index) {
                    return Err(ComposeImageHandoffError::DuplicateAcquisition);
                }
            }
            let mut instances = BTreeSet::new();
            for instance in &service.instances {
                if !instances.insert(instance.instance) {
                    return Err(ComposeImageHandoffError::DuplicateInstance);
                }
                if !valid_payload(instance.payload) {
                    return Err(ComposeImageHandoffError::PayloadReference);
                }
                if !acquired.contains(&instance.payload) {
                    return Err(ComposeImageHandoffError::UnobservedAcquisition);
                }
            }
        }
        if !inventory.is_empty() {
            return Err(ComposeImageHandoffError::Inventory);
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDescriptor {
    schema: String,
    source: AgentStageTask,
    topology_sha256: String,
    inventory: ComposeImageInputInventory,
    payloads: Vec<ComposeImagePayloadDescriptor>,
    services: Vec<ComposeServiceImageBinding>,
}

impl<'de> Deserialize<'de> for ComposeImageHandoffDescriptor {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawDescriptor::deserialize(deserializer)?;
        let descriptor = Self {
            schema: raw.schema,
            source: raw.source,
            topology_sha256: raw.topology_sha256,
            inventory: raw.inventory,
            payloads: raw.payloads,
            services: raw.services,
        };
        descriptor.validate().map_err(serde::de::Error::custom)?;
        Ok(descriptor)
    }
}

/// Invalid descriptive shape; diagnostics contain no private service or image values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComposeImageHandoffError {
    /// Unsupported descriptor schema.
    Schema,
    /// Original topology digest is not a SHA-256 identity.
    Topology,
    /// Original inventory is structurally incomplete.
    Inventory,
    /// Selected image observation is malformed.
    ImageObservation,
    /// An observed configuration/index or required archive identity is empty.
    PayloadIdentity,
    /// A service appears more than once.
    DuplicateService,
    /// A payload index does not identify an original image description.
    PayloadReference,
    /// One service repeats the same acquired payload entry.
    DuplicateAcquisition,
    /// A service repeats an original observed instance ordinal.
    DuplicateInstance,
    /// An instance refers to an image not recorded as acquired for that service.
    UnobservedAcquisition,
}

impl fmt::Display for ComposeImageHandoffError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Schema => "unsupported Compose image handoff schema",
            Self::Topology => "invalid original Compose topology identity",
            Self::Inventory => "invalid original Compose image inventory",
            Self::ImageObservation => "invalid original Compose image observation",
            Self::PayloadIdentity => "empty original Compose image byte identity",
            Self::DuplicateService => "duplicate original Compose service coverage",
            Self::PayloadReference => "unknown original Compose image payload reference",
            Self::DuplicateAcquisition => "duplicate original Compose image acquisition",
            Self::DuplicateInstance => "duplicate original Compose instance coverage",
            Self::UnobservedAcquisition => "Compose instance lacks its image acquisition",
        })
    }
}

impl std::error::Error for ComposeImageHandoffError {}

#[cfg(test)]
mod tests;
