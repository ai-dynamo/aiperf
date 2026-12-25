// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded external-observation identity for externally driven trials.
//!
//! This module carries only the immutable session identity and the sealed
//! terminal receipt that gate the external Driver terminal lifecycle's grading
//! admission.

use std::fmt::{self, Display, Formatter};

use crate::model::core::identity::append_identity_field;

use crate::model::core::TrialId;
use aiperf_core::digest::artifact_digest::ArtifactDigest;

use crate::model::wire::package::{NativeGraphPackagePlan, NativeGraphProfile};

/// Immutable authority for one externally driven capture session.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExternalCaptureSession {
    package_identity: ArtifactDigest,
    source_identity: ArtifactDigest,
    task_identity: ArtifactDigest,
    environment_identity: ArtifactDigest,
    trial_definition_digest: ArtifactDigest,
    trial_id: TrialId,
    identity_digest: ArtifactDigest,
}

impl ExternalCaptureSession {
    /// Derives the original capture identity only for an externally driven resolved trial.
    pub fn from_resolved_trial(
        trial: &crate::execution::contracts::resolved_trial::ResolvedTrial,
    ) -> Option<Self> {
        let package = trial.imported().package.native_graph();
        package
            .filter(|package| package.profile() == NativeGraphProfile::ExternallyDriven)
            .and_then(|package| {
                CapturePolicy::from_package(package).ok().map(|policy| {
                    ExternalCaptureSession::new(
                        policy.package_identity().clone(),
                        trial.imported().report.source_digest.clone(),
                        trial.imported().task.digest.clone(),
                        trial.trial().environment.clone(),
                        trial.trial_definition_digest().clone(),
                        trial.trial_id().clone(),
                    )
                })
            })
    }

    pub(crate) fn new(
        package_identity: ArtifactDigest,
        source_identity: ArtifactDigest,
        task_identity: ArtifactDigest,
        environment_identity: ArtifactDigest,
        trial_definition_digest: ArtifactDigest,
        trial_id: TrialId,
    ) -> Self {
        let mut material = Vec::new();
        append_identity_field(
            &mut material,
            "domain",
            b"aiperf-native-graph-external-capture-session-v1",
        );
        append_identity_field(
            &mut material,
            "package",
            package_identity.as_str().as_bytes(),
        );
        append_identity_field(&mut material, "source", source_identity.as_str().as_bytes());
        append_identity_field(&mut material, "task", task_identity.as_str().as_bytes());
        append_identity_field(
            &mut material,
            "environment",
            environment_identity.as_str().as_bytes(),
        );
        append_identity_field(
            &mut material,
            "trial_definition",
            trial_definition_digest.as_str().as_bytes(),
        );
        append_identity_field(&mut material, "trial", trial_id.as_str().as_bytes());
        Self {
            package_identity,
            source_identity,
            task_identity,
            environment_identity,
            trial_definition_digest,
            trial_id,
            identity_digest: ArtifactDigest::from_bytes(&material),
        }
    }

    pub fn identity_digest(&self) -> &ArtifactDigest {
        &self.identity_digest
    }
}

/// Opaque, bounded terminal acknowledgement supplied by one external driver session.
///
/// The receipt retains only a domain-separated digest. Its constructor accepts canonical terminal
/// bytes at the private protocol boundary and never preserves them in the evaluation contract.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExternalTerminalReceipt {
    session: ExternalCaptureSession,
    identity_digest: ArtifactDigest,
}

impl ExternalTerminalReceipt {
    /// Maximum canonical terminal payload bytes accepted before the payload is discarded.
    pub const MAX_CANONICAL_BYTES: usize = 64 * 1024;

    /// Seals a bounded canonical terminal payload without retaining its contents.
    pub(crate) fn from_canonical_terminal_bytes(
        session: ExternalCaptureSession,
        bytes: &[u8],
    ) -> Result<Self, CaptureError> {
        if bytes.len() > Self::MAX_CANONICAL_BYTES {
            return Err(CaptureError::TerminalReceiptLimitExceeded {
                limit: Self::MAX_CANONICAL_BYTES,
            });
        }
        let mut material = Vec::new();
        append_identity_field(
            &mut material,
            "domain",
            b"aiperf-native-graph-external-terminal-receipt-v1",
        );
        append_identity_field(
            &mut material,
            "capture-session",
            session.identity_digest().as_str().as_bytes(),
        );
        append_identity_field(&mut material, "canonical-terminal", bytes);
        Ok(Self {
            session,
            identity_digest: ArtifactDigest::from_bytes(&material),
        })
    }

    /// Returns the opaque identity of the discarded canonical terminal receipt.
    pub fn identity_digest(&self) -> &ArtifactDigest {
        &self.identity_digest
    }

    /// Original immutable capture identity; grants no process or grading authority.
    pub fn session(&self) -> &ExternalCaptureSession {
        &self.session
    }
}

/// Immutable capture authority derived solely from an imported external package plan.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapturePolicy {
    package_identity: ArtifactDigest,
}

impl CapturePolicy {
    /// Derives external-capture authority from an immutable externally driven package plan.
    pub fn from_package(package: &NativeGraphPackagePlan) -> Result<Self, CaptureError> {
        if package.profile() != NativeGraphProfile::ExternallyDriven {
            return Err(CaptureError::RequiresExternallyDrivenProfile);
        }
        let mut material = Vec::new();
        append_identity_field(
            &mut material,
            "domain",
            b"aiperf-native-graph-external-capture-policy-v1",
        );
        package.append_identity_material(&mut material);
        Ok(Self {
            package_identity: ArtifactDigest::from_bytes(&material),
        })
    }

    /// Returns the immutable package identity bound to this authority.
    pub fn package_identity(&self) -> &ArtifactDigest {
        &self.package_identity
    }
}

/// Failed external-capture policy or bounded observation admission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CaptureError {
    /// External observation is available only to the externally driven profile.
    RequiresExternallyDrivenProfile,
    /// A terminal receipt exceeded its fixed public admission bound.
    TerminalReceiptLimitExceeded {
        /// Maximum allowed canonical terminal receipt bytes.
        limit: usize,
    },
}

impl Display for CaptureError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::RequiresExternallyDrivenProfile => {
                formatter.write_str("external capture requires the externally_driven profile")
            }
            Self::TerminalReceiptLimitExceeded { limit } => {
                write!(
                    formatter,
                    "external terminal receipt limit {limit} exceeded"
                )
            }
        }
    }
}

impl std::error::Error for CaptureError {}
