// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Kubernetes mechanism beneath the shared eval task runtime.
//!
//! Clients are authenticated and selected by application composition. This crate
//! neither selects ambient credentials nor invokes kubectl, publishes images,
//! retries authored effects, interprets helper frames, or invents command outcomes.
//! Qualified resource custody and cleanup are separate from execution evidence.
//!
//! The Kubernetes client (`kube`, `k8s-openapi`) and every effect that uses it
//! exist only with the `kubernetes` feature. Without it, image metadata
//! verification still works, and each client-backed entry point refuses with
//! [`KubernetesTaskError::FeatureDisabled`]; none returns an empty result.

#[cfg(feature = "kubernetes")]
mod custody;
#[cfg(feature = "kubernetes")]
mod dind;
#[cfg(not(feature = "kubernetes"))]
mod disabled;
#[cfg(feature = "kubernetes")]
pub mod evidence;
mod image;
#[cfg(feature = "kubernetes")]
mod mechanism;
#[cfg(feature = "kubernetes")]
mod pod;
#[cfg(feature = "kubernetes")]
mod quantity;
#[cfg(feature = "kubernetes")]
pub mod quota;
#[cfg(feature = "kubernetes")]
mod transport;

#[cfg(all(test, feature = "kubernetes"))]
use aiperf_core::clock::test_util::frozen_clock;
#[cfg(all(test, feature = "kubernetes"))]
use aiperf_core::clock::test_util::paused_clock;
#[cfg(all(test, feature = "kubernetes"))]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests;

#[cfg(not(feature = "kubernetes"))]
pub use disabled::KubernetesTaskMechanismSource;
pub use image::KubernetesPreparedImage;
#[cfg(feature = "kubernetes")]
pub use mechanism::{KubernetesRunCustody, KubernetesTaskMechanism, KubernetesTaskMechanismSource};

/// Validate GKE accelerator policy before image preparation or client effects.
///
/// Uses the same lowering as Pod admission. Only positive GPU counts select a
/// type; Docker's different warn/ignore policy is not applied by this function.
/// `uses_compose` must describe this phase's actual resolved definition.
#[cfg(feature = "kubernetes")]
pub fn validate_accelerators(
    request: &aiperf_core::model::agent::accelerator::AcceleratorRequest,
    uses_compose: bool,
) -> Result<(), KubernetesTaskError> {
    let profile = if uses_compose {
        pod::PodProfile::HarborDind { storage_mb: None }
    } else {
        pod::PodProfile::Ordinary
    };
    pod::lower_accelerators(request, &profile, &mut Default::default()).map(|_| ())
}

/// Validate GKE accelerator policy before image preparation or client effects.
///
/// This build omits the `kubernetes` feature, so the Pod lowering that owns the
/// policy is absent: every request is refused rather than reported as valid.
#[cfg(not(feature = "kubernetes"))]
pub fn validate_accelerators(
    _request: &aiperf_core::model::agent::accelerator::AcceleratorRequest,
    _uses_compose: bool,
) -> Result<(), KubernetesTaskError> {
    Err(KubernetesTaskError::FeatureDisabled)
}

/// Helper init CPU request/limit, included in the scheduler's max(init, task).
pub const HELPER_INIT_CPU_MILLIS: u32 = 100;
/// Helper init memory request/limit, included in the scheduler's max(init, task).
pub const HELPER_INIT_MEMORY_BYTES: u64 = 16 * 1024 * 1024;

use thiserror::Error;

/// A provider failure is an observation, never a command exit or cleanup proof.
#[derive(Debug, Error)]
pub enum KubernetesTaskError {
    /// Unsupported or inconsistent immutable preparation.
    #[error("Kubernetes task admission refused: {0}")]
    Admission(String),
    /// A definite no-create API refusal; retry policy uses only its numeric code.
    #[error("Kubernetes task create was refused by API admission")]
    DefiniteCreateRejection {
        /// Structured HTTP rejection code, never response text.
        code: u16,
    },
    /// A same-name object does not match the registered create intent.
    #[error("Kubernetes task ownership mismatch")]
    Ownership,
    /// Exact container generation or registry image observation changed.
    #[error("Kubernetes task container generation or image identity changed")]
    Generation,
    /// An API operation failed; diagnostics do not include response bodies.
    #[error("Kubernetes task API operation {operation} failed (HTTP {code:?})")]
    Api {
        /// Operation attempted, never user-controlled response text.
        operation: &'static str,
        /// HTTP status when the API supplied one.
        code: Option<u16>,
    },
    /// A transport ended without a Kubernetes terminal status.
    #[error("Kubernetes helper stream ended without terminal status")]
    MissingStatus,
    /// A transport could not be opened or joined.
    #[error("Kubernetes helper transport failed")]
    Transport,
    /// This build omits the Kubernetes client; no API effect was attempted.
    #[error(
        "Kubernetes task provider is unavailable: aiperf-eval was built without its `kubernetes` feature"
    )]
    FeatureDisabled,
}

#[cfg(feature = "kubernetes")]
fn api_error(operation: &'static str, error: kube::Error) -> KubernetesTaskError {
    let code = match error {
        kube::Error::Api(response) => Some(response.code),
        _ => None,
    };
    KubernetesTaskError::Api { operation, code }
}

#[cfg(all(any(test, feature = "test-util"), feature = "kubernetes"))]
#[doc(hidden)]
pub mod integration_support;
