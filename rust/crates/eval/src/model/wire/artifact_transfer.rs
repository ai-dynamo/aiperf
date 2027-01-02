// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Descriptive private artifact-transfer observations, never replay or grading authority.

/// Private trial-control observation, never an artifact replay authority.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum ArtifactTransferIssue {
    /// A final-view lookup could not be admitted without controller-host authority.
    Unavailable {
        /// Zero-based original declaration position; no target bytes are exposed.
        ordinal: usize,
        /// The precise authority boundary that fenced verification.
        cause: ArtifactTransferCause,
    },
    /// Mechanism-owned paths or their ancestor metadata were deliberately excluded.
    Omitted {
        /// Zero-based original declaration position.
        ordinal: usize,
        /// No pathname or task-controlled bytes enter the evidence label.
        cause: ArtifactTransferCause,
    },
    /// Harbor-tolerated cleanup failures observed before a successful extraction.
    CleanupTolerated {
        /// Zero-based original declaration position.
        ordinal: usize,
        /// Number of observed cleanup errors, without sensitive diagnostics.
        errors: u64,
        /// Observed EBUSY errors that preserved mountpoint entries.
        mountpoints: u64,
    },
}

/// Bounded cause labels for private transfer evidence, not missing-file claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactTransferCause {
    /// Existence or type would require looking outside the owned private data tree.
    HostAuthorityBoundary,
    /// A task-side alias or mutation would reach protected control authority.
    TaskControlBoundary,
    /// Exact admitted helper/control subtrees or their ancestor metadata.
    MechanismOwnedPaths,
    /// A sealed declaration that omits verifier-visible service provenance.
    DeclarationProvenanceUnavailable,
    /// A failed collection that does not record its selected download kind.
    CollectionKindProvenanceUnavailable,
    /// A capture that does not retain original member timestamp fields.
    TimestampProvenanceUnavailable,
    /// The manifest side effect required authority outside the owned host tree.
    ManifestHostAuthorityBoundary,
    /// Harbor-tolerated failure to write the host manifest after collection.
    ManifestWriteFailed,
}

impl<'de> serde::Deserialize<'de> for ArtifactTransferCause {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let label = <String as serde::Deserialize>::deserialize(deserializer)?;
        match label.as_str() {
            "host_authority_boundary" => Ok(Self::HostAuthorityBoundary),
            "task_control_boundary" => Ok(Self::TaskControlBoundary),
            "mechanism_owned_paths" => Ok(Self::MechanismOwnedPaths),
            "declaration_provenance_unavailable" => Ok(Self::DeclarationProvenanceUnavailable),
            "collection_kind_provenance_unavailable" => {
                Ok(Self::CollectionKindProvenanceUnavailable)
            }
            "timestamp_provenance_unavailable" => Ok(Self::TimestampProvenanceUnavailable),
            "manifest_host_authority_boundary" => Ok(Self::ManifestHostAuthorityBoundary),
            "manifest_write_failed" => Ok(Self::ManifestWriteFailed),
            _ => Err(serde::de::Error::custom(
                "unknown original artifact-transfer cause",
            )),
        }
    }
}
