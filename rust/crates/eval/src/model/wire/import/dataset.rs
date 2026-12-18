// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Executable Harbor dataset locks and deterministic ordered subset identity.
//! Acquisition of the locked members stays in `aiperf-eval-execution`.
//!
//! Temporary model-tier host pending the planned `eval-model` fold.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

use aiperf_core::digest::artifact_digest::ArtifactDigest;

use super::{HarborDatasetMetadataLockV1, HarborImportError};

const SCHEMA: &str = "harbor-dataset-lock-v1";

/// Content identities calculated from an acquired member, not publisher attestations.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarborDatasetMemberV1 {
    /// Original zero-based registry ordinal.
    pub ordinal: u32,
    /// Original registry member name.
    pub name: String,
    /// Harbor-compatible calculated task SHA-256, distinct from AIPerf BLAKE3.
    pub harbor_sha256: String,
    /// Complete raw source-tree BLAKE3 identity.
    pub source_digest: ArtifactDigest,
    /// Normalized executable-package BLAKE3 identity.
    pub normalized_package_digest: ArtifactDigest,
}

/// A strict ordered executable lock; reopening never resolves a mutable registry reference.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarborDatasetLockV1 {
    schema: String,
    metadata: HarborDatasetMetadataLockV1,
    members: Vec<HarborDatasetMemberV1>,
    digest_sha256: String,
}

/// Retained-content budgets for complete release acquisition, independent of NativeGraph limits.
#[derive(Clone, Copy, Debug)]
pub struct HarborDatasetSourceLimits {
    /// Maximum sum of retained file payload bytes.
    pub bytes: u64,
    /// Maximum sum of retained file/directory entries.
    pub entries: usize,
}

impl HarborDatasetLockV1 {
    /// Assembles and seals an executable lock from acquired member identities.
    pub fn from_acquired_members(
        metadata: HarborDatasetMetadataLockV1,
        members: Vec<HarborDatasetMemberV1>,
    ) -> Result<Self, HarborImportError> {
        let mut lock = Self {
            schema: SCHEMA.to_owned(),
            metadata,
            members,
            digest_sha256: String::new(),
        };
        lock.validate()?;
        lock.digest_sha256 = lock.compute_digest()?;
        Ok(lock)
    }

    /// Decodes and checks a strict lock entirely offline. The lock carries no fixed
    /// byte ceiling: its size derives from members admitted under the author's
    /// `HarborDatasetSourceLimits` budget, and bounded reads of this artifact belong
    /// to the caller's IO seam, so a large-but-valid lock is never re-refused here.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, HarborImportError> {
        let lock: Self =
            serde_json::from_slice(bytes).map_err(|_| invalid("executable lock JSON"))?;
        lock.validate()?;
        if lock.digest_sha256 != lock.compute_digest()? {
            return Err(invalid("executable lock digest mismatch"));
        }
        Ok(lock)
    }

    /// Encodes a validated executable lock for no-clobber publication.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>, HarborImportError> {
        self.validate()?;
        if self.digest_sha256 != self.compute_digest()? {
            return Err(invalid("executable lock digest mismatch"));
        }
        serde_json::to_vec_pretty(self).map_err(|_| invalid("executable lock JSON"))
    }

    /// Exact immutable registry metadata, including original ordered commit/path membership.
    pub fn metadata(&self) -> &HarborDatasetMetadataLockV1 {
        &self.metadata
    }
    /// Acquired members in registry order.
    pub fn members(&self) -> &[HarborDatasetMemberV1] {
        &self.members
    }
    /// Domain-separated lock identity, including all acquired content identities.
    pub fn digest_sha256(&self) -> &str {
        &self.digest_sha256
    }

    /// Selects exact names, then optionally samples by lock-seeded hash ranking.
    /// Selected output always preserves upstream order; caller order never relabels a plan.
    pub fn select(
        &self,
        names: &[String],
        sample: Option<usize>,
    ) -> Result<HarborDatasetSelection, HarborImportError> {
        self.to_json_bytes()?;
        let requested = names.iter().map(String::as_str).collect::<HashSet<_>>();
        let available = self
            .members
            .iter()
            .map(|member| member.name.as_str())
            .collect::<HashSet<_>>();
        if !requested.is_subset(&available) {
            return Err(invalid("unknown dataset task"));
        }
        let ordinals = self
            .members
            .iter()
            .filter(|member| names.is_empty() || requested.contains(member.name.as_str()))
            .map(|member| member.ordinal)
            .collect::<Vec<_>>();
        self.selection_from_ordinals(ordinals, sample)
    }

    /// Selects an exact upstream-ordered subset of the named members. The ordinals
    /// are the lock's existing identities, never caller-renamed task identifiers.
    /// This retains a partial duplicate-name selection across publication/rebind.
    pub fn select_ordinals(
        &self,
        names: &[String],
        ordinals: &[u32],
        sample: Option<usize>,
    ) -> Result<HarborDatasetSelection, HarborImportError> {
        let available = self.select(names, None)?;
        if ordinals.is_empty()
            || ordinals.windows(2).any(|pair| pair[0] >= pair[1])
            || ordinals
                .iter()
                .any(|ordinal| available.ordinals.binary_search(ordinal).is_err())
        {
            return Err(invalid(
                "selected ordinals must be a nonempty ordered subset of the named lock members",
            ));
        }
        self.selection_from_ordinals(ordinals.to_vec(), sample)
    }

    fn selection_from_ordinals(
        &self,
        mut ordinals: Vec<u32>,
        sample: Option<usize>,
    ) -> Result<HarborDatasetSelection, HarborImportError> {
        if let Some(count) = sample {
            if count == 0 || count > ordinals.len() {
                return Err(invalid("dataset sample count"));
            }
            ordinals.sort_by_cached_key(|ordinal| {
                let mut hash = Sha256::new();
                hash.update(b"aiperf:harbor-dataset-sample-v1\0");
                hash.update(self.digest_sha256.as_bytes());
                hash.update(ordinal.to_be_bytes());
                (hash.finalize().to_vec(), *ordinal)
            });
            ordinals.truncate(count);
            ordinals.sort_unstable();
        }
        let mut hash = Sha256::new();
        hash.update(b"aiperf:harbor-dataset-selection-v1\0");
        hash.update(self.digest_sha256.as_bytes());
        hash.update((ordinals.len() as u64).to_be_bytes());
        for ordinal in &ordinals {
            hash.update(ordinal.to_be_bytes());
        }
        Ok(HarborDatasetSelection {
            ordinals,
            digest_sha256: format!("{:x}", hash.finalize()),
        })
    }

    fn validate(&self) -> Result<(), HarborImportError> {
        self.metadata
            .to_json_bytes()
            .map_err(|_| invalid("executable lock metadata"))?;
        if self.schema != SCHEMA || self.members.len() != self.metadata.members().len() {
            return Err(invalid("executable lock schema/membership"));
        }
        for (index, (member, metadata)) in
            self.members.iter().zip(self.metadata.members()).enumerate()
        {
            if member.ordinal as usize != index
                || member.ordinal != metadata.ordinal()
                || member.name != metadata.name()
            {
                return Err(invalid("executable member ordinal/name mismatch"));
            }
            if !is_sha256(&member.harbor_sha256) {
                return Err(invalid("Harbor SHA-256"));
            }
        }
        Ok(())
    }

    fn compute_digest(&self) -> Result<String, HarborImportError> {
        let mut hash = Sha256::new();
        hash.update(b"aiperf:harbor-dataset-lock-v1\0");
        hash.update(self.metadata.digest_sha256().as_bytes());
        let members =
            serde_json::to_vec(&self.members).map_err(|_| invalid("executable member JSON"))?;
        hash.update((members.len() as u64).to_be_bytes());
        hash.update(members);
        Ok(format!("{:x}", hash.finalize()))
    }
}

/// An immutable selected ordered subset, distinct from the full lock identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct HarborDatasetSelection {
    ordinals: Vec<u32>,
    digest_sha256: String,
}
impl HarborDatasetSelection {
    /// Selected original registry ordinals in upstream order.
    pub fn ordinals(&self) -> &[u32] {
        &self.ordinals
    }
    /// Selection identity for plan/report comparison; different selections are not comparable.
    pub fn digest_sha256(&self) -> &str {
        &self.digest_sha256
    }
}

fn is_sha256(value: &str) -> bool {
    crate::model::wire::image::is_sha256_hex(value)
}
fn invalid(reason: &str) -> HarborImportError {
    HarborImportError::InvalidPackage(reason.to_owned())
}
