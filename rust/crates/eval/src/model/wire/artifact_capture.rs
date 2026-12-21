// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Descriptive capture-file identities; provenance and integrity admission stay with original custody.

use serde::{Deserialize, Serialize};

/// Expected identity persisted by the ORIGINAL agent-stage record before release.
/// Contains no host paths or runtime state and cannot establish its own provenance.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactCaptureSeal {
    /// Capture format version; original reload validates support.
    pub version: u32,
    /// Original declaration count, including unsuccessful declarations.
    pub artifacts: u64,
    /// Total original member count.
    pub members: u64,
    /// Original descriptor file identity.
    pub descriptor: ArtifactCaptureFileIdentity,
    /// Original payload file identity.
    pub payloads: ArtifactCaptureFileIdentity,
    /// Original member-name file identity.
    pub names: ArtifactCaptureFileIdentity,
}

impl ArtifactCaptureSeal {
    /// Includes unavailable/refused/skipped declarations, not just successful ones.
    pub fn artifact_count(&self) -> u64 {
        self.artifacts
    }
    /// Total captured member count, including directories and hardlink references.
    #[cfg(any(test, feature = "test-util"))]
    pub fn member_count(&self) -> u64 {
        self.members
    }
}

/// Length and SHA-256 of one original private capture file; not evidence of provenance.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactCaptureFileIdentity {
    /// Exact original file byte length.
    pub length: u64,
    /// Original SHA-256 digest bytes.
    pub sha256: [u8; 32],
}
