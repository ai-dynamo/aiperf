// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Provider capability contracts for native evaluation trials.

use std::collections::BTreeSet;
use std::fmt::{self, Display, Formatter};

use url::Url;

/// A capability that a selected evaluation provider must guarantee.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProviderCapability {
    /// Branches receive a copy-on-write workspace.
    OverlayWorkspace,
    /// Egress policy can be restricted by the provider.
    NetworkIsolation,
    /// Sequential task steps can retain their explicitly declared workspace state.
    PersistentWorkspace,
    /// The task base workspace is immutable while an agent runs.
    ReadOnlyBaseWorkspace,
    /// Declared artifacts can be copied into a verifier-only staging area.
    ArtifactStaging,
    /// Agent credentials are excluded from verifier execution.
    SecretIsolation,
    /// The provider terminates task descendants at the trial boundary.
    DescendantTermination,
    /// The provider enforces the trial's declared resource limits.
    ResourceLimits,
    /// The provider prevents an adapter from reaching Rust-owned model endpoints.
    ModelEndpointIsolation,
}

/// One host-and-port authority held exclusively by the host model runtime.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ModelEndpointAuthority(String);

impl ModelEndpointAuthority {
    /// Parses an absolute benchmark model endpoint into its network authority.
    pub fn parse(endpoint: impl AsRef<str>) -> Result<Self, ProviderError> {
        let endpoint = endpoint.as_ref();
        let url = Url::parse(endpoint)
            .map_err(|_| ProviderError::InvalidModelEndpointAuthority(endpoint.to_owned()))?;
        let host = url
            .host_str()
            .ok_or_else(|| ProviderError::InvalidModelEndpointAuthority(endpoint.to_owned()))?;
        let port = url
            .port_or_known_default()
            .ok_or_else(|| ProviderError::InvalidModelEndpointAuthority(endpoint.to_owned()))?;
        Ok(Self(format!("{}:{port}", host.to_ascii_lowercase())))
    }

    /// Borrows the canonical host-and-port authority.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Evidence that an adapter cannot bypass host-owned model dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelEndpointIsolationProof {
    /// The adapter has no egress path at all.
    NoAdapterEgress,
    /// The provider mediates adapter traffic and blocks each listed authority.
    Mediated {
        /// Every endpoint authority the mediation layer denies to the adapter.
        denied_authorities: BTreeSet<ModelEndpointAuthority>,
    },
}

impl ModelEndpointIsolationProof {
    /// Reports whether this proof covers every resolved model endpoint authority.
    pub fn covers(&self, authorities: &BTreeSet<ModelEndpointAuthority>) -> bool {
        match self {
            Self::NoAdapterEgress => true,
            Self::Mediated { denied_authorities } => authorities.is_subset(denied_authorities),
        }
    }
}

/// Named provider capabilities resolved before trial start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderProfile {
    name: String,
    capabilities: Vec<ProviderCapability>,
    model_endpoint_isolation: Option<ModelEndpointIsolationProof>,
}

impl ProviderProfile {
    /// Borrows the capabilities the provider explicitly guarantees.
    pub fn capabilities(&self) -> &[ProviderCapability] {
        &self.capabilities
    }

    /// Borrows the stable provider identity used for preflight diagnostics.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Creates a provider profile with a nonempty stable name.
    pub fn new(
        name: impl Into<String>,
        capabilities: Vec<ProviderCapability>,
    ) -> Result<Self, ProviderError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(ProviderError::EmptyName);
        }
        let mut declared = BTreeSet::new();
        for capability in &capabilities {
            if !declared.insert(*capability) {
                return Err(ProviderError::DuplicateCapability(*capability));
            }
        }
        Ok(Self {
            name,
            capabilities,
            model_endpoint_isolation: None,
        })
    }

    /// Attaches a typed proof for the declared model-endpoint-isolation capability.
    pub fn with_model_endpoint_isolation(
        mut self,
        proof: ModelEndpointIsolationProof,
    ) -> Result<Self, ProviderError> {
        self.require(&[ProviderCapability::ModelEndpointIsolation])?;
        self.model_endpoint_isolation = Some(proof);
        Ok(self)
    }

    /// Borrows the model-endpoint isolation proof, if the provider supplied one.
    pub fn model_endpoint_isolation(&self) -> Option<&ModelEndpointIsolationProof> {
        self.model_endpoint_isolation.as_ref()
    }

    /// Refuses a NativeGraph exact profile unless its typed proof covers each endpoint.
    pub fn require_model_endpoint_isolation(
        &self,
        authorities: &BTreeSet<ModelEndpointAuthority>,
    ) -> Result<(), ProviderError> {
        if !self
            .capabilities
            .contains(&ProviderCapability::ModelEndpointIsolation)
        {
            return Err(ProviderError::MissingModelEndpointIsolationProof);
        }
        let Some(proof) = self.model_endpoint_isolation() else {
            return Err(ProviderError::MissingModelEndpointIsolationProof);
        };
        if proof.covers(authorities) {
            return Ok(());
        }
        let missing = match proof {
            ModelEndpointIsolationProof::NoAdapterEgress => BTreeSet::new(),
            ModelEndpointIsolationProof::Mediated { denied_authorities } => authorities
                .difference(denied_authorities)
                .cloned()
                .collect(),
        };
        Err(ProviderError::ModelEndpointAuthoritiesNotDenied(missing))
    }

    /// Refuses missing capabilities before a trial may be started.
    pub fn require(&self, required: &[ProviderCapability]) -> Result<(), ProviderError> {
        required
            .iter()
            .find(|capability| !self.capabilities.contains(capability))
            .map_or(Ok(()), |capability| {
                Err(ProviderError::MissingCapability(*capability))
            })
    }

    /// Negotiates every required capability and reports the complete shortfall.
    ///
    /// Unlike [`Self::require`], which reports one missing capability, this
    /// deduplicates the request and names every capability that is missing, so a
    /// preflight can surface the whole gap at once.
    pub fn require_all(&self, required: &[ProviderCapability]) -> Result<(), ProviderError> {
        let mut considered = BTreeSet::new();
        let missing: Vec<_> = required
            .iter()
            .copied()
            .filter(|capability| {
                considered.insert(*capability) && !self.capabilities.contains(capability)
            })
            .collect();

        if missing.is_empty() {
            Ok(())
        } else {
            Err(ProviderError::MissingCapabilities(missing))
        }
    }
}

/// Provider capability preflight failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProviderError {
    /// Provider identity was empty.
    EmptyName,
    /// Provider declared the same capability more than once.
    DuplicateCapability(ProviderCapability),
    /// Provider cannot satisfy an authored trial requirement.
    MissingCapability(ProviderCapability),
    /// Provider cannot satisfy one or more distinct trial requirements.
    MissingCapabilities(Vec<ProviderCapability>),
    /// A model endpoint URL or proof authority did not name one valid
    /// host-and-port authority.
    ///
    /// The payload is the raw input, and the `Display` impl below echoes it
    /// verbatim, unredacted. It is currently unreachable with operator
    /// content: the one production path that constructs this variant discards
    /// the payload before it can be rendered. `ModelEndpointAuthority::parse`
    /// constructs it, and its only remaining production caller is
    /// `adapter_supervision.rs` `ExactProfileAuthority::new` (which propagates
    /// the error via `?`; its caller, `NativeGraphAdapterResolution::resolve`,
    /// maps it to `UnsupportedEnforcement`). If a future caller surfaces this
    /// variant's `Display` to an operator, redact the payload at construction
    /// with the shared redaction primitive
    /// (`aiperf_core::model::exchange::redact::redact_url`, a dependency this crate does not
    /// currently carry) first.
    InvalidModelEndpointAuthority(String),
    /// The provider never declared model-endpoint isolation, or declared it
    /// without the mandatory typed proof.
    MissingModelEndpointIsolationProof,
    /// The mediation proof leaves one or more resolved model endpoint authorities reachable.
    ModelEndpointAuthoritiesNotDenied(BTreeSet<ModelEndpointAuthority>),
}

impl Display for ProviderError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => formatter.write_str("provider name must not be empty"),
            Self::DuplicateCapability(capability) => {
                write!(
                    formatter,
                    "provider declared duplicate capability {capability:?}"
                )
            }
            Self::MissingCapability(capability) => {
                write!(formatter, "provider missing capability {capability:?}")
            }
            Self::MissingCapabilities(capabilities) => {
                write!(formatter, "provider missing capabilities {capabilities:?}")
            }
            Self::InvalidModelEndpointAuthority(authority) => {
                // Raw-endpoint echo; see the variant's doc for why this is
                // currently unreachable and what to do if that changes.
                write!(formatter, "invalid model endpoint authority {authority:?}")
            }
            Self::MissingModelEndpointIsolationProof => {
                formatter.write_str("provider missing model endpoint isolation proof")
            }
            Self::ModelEndpointAuthoritiesNotDenied(authorities) => {
                let authorities = authorities
                    .iter()
                    .map(ModelEndpointAuthority::as_str)
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(
                    formatter,
                    "provider model endpoint isolation does not deny {authorities}"
                )
            }
        }
    }
}

impl std::error::Error for ProviderError {}
