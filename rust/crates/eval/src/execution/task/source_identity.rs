// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original dataset-member identity, available before task materialization.

use crate::execution::task::harbor::HarborTaskBindError;
use crate::model::wire::import::{HarborDatasetLockV1, HarborDatasetSelection};
use crate::source::import::ImportedTask;
use aiperf_core::digest::artifact_digest::ArtifactDigest;

/// Source identities established by the dataset adapter before task binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskSourceIdentity {
    /// Original logical member name, separate from execution storage coordinates.
    pub name: String,
    /// Actual ordinal in the retained lock.
    pub ordinal: u32,
    /// Dataset release name, empty for a standalone package.
    pub dataset_name: String,
    /// Exact retained lock SHA-256, empty for a standalone package.
    pub lock_sha256: String,
    /// Exact retained selection SHA-256, empty for a standalone package.
    pub selection_sha256: String,
    /// Original member Harbor identity, empty for a standalone package.
    pub harbor_sha256: String,
    /// Original acquired source identity.
    pub source_digest: ArtifactDigest,
    /// Normalized imported package identity.
    pub normalized_package_digest: ArtifactDigest,
}

impl TaskSourceIdentity {
    /// Copies the exact original source metadata retained by a materialized task.
    pub fn from_manifest(manifest: &crate::execution::task::harbor::TaskManifest) -> Self {
        Self {
            name: manifest.name.clone(),
            ordinal: manifest.ordinal,
            dataset_name: manifest.dataset_name.clone(),
            lock_sha256: manifest.lock_sha256.clone(),
            selection_sha256: manifest.selection_sha256.clone(),
            harbor_sha256: manifest.harbor_sha256.clone(),
            source_digest: manifest.source_digest.clone(),
            normalized_package_digest: manifest.normalized_package_digest.clone(),
        }
    }

    /// Compares the retained member facts without copying their owned labels.
    pub fn matches_manifest(
        &self,
        manifest: &crate::execution::task::harbor::TaskManifest,
    ) -> bool {
        self.name == manifest.name
            && self.ordinal == manifest.ordinal
            && self.dataset_name == manifest.dataset_name
            && self.lock_sha256 == manifest.lock_sha256
            && self.selection_sha256 == manifest.selection_sha256
            && self.harbor_sha256 == manifest.harbor_sha256
            && self.source_digest == manifest.source_digest
            && self.normalized_package_digest == manifest.normalized_package_digest
    }

    /// Checks the acquired identity against both the original report and immutable package.
    pub fn matches_imported(&self, imported: &ImportedTask) -> bool {
        self.source_digest == imported.report.source_digest
            && self.normalized_package_digest == imported.report.normalized_digest
            && self.source_digest == imported.package.source_digest()
            && self.normalized_package_digest == imported.package.identity_digest()
    }
    /// Selects the actual V1 lock member without materializing its source.
    pub fn from_v1(
        lock: &HarborDatasetLockV1,
        selection: &HarborDatasetSelection,
        ordinal: u32,
    ) -> Result<Self, HarborTaskBindError> {
        let member = lock
            .members()
            .get(ordinal as usize)
            .ok_or(HarborTaskBindError::UnknownMember(ordinal))?;
        let name = member.name.clone();
        let unsupported = |reason: &str| HarborTaskBindError::Unsupported {
            name: name.clone(),
            reason: reason.to_owned(),
        };
        if !selection.ordinals().contains(&ordinal) {
            return Err(unsupported("the member is not in the selection"));
        }
        Ok(TaskSourceIdentity {
            name,
            ordinal,
            dataset_name: lock.metadata().name().to_owned(),
            lock_sha256: lock.digest_sha256().to_owned(),
            selection_sha256: selection.digest_sha256().to_owned(),
            harbor_sha256: member.harbor_sha256.clone(),
            source_digest: member.source_digest.clone(),
            normalized_package_digest: member.normalized_package_digest.clone(),
        })
    }

    /// Selects the actual acquired V2 ordinal without materializing its source.
    pub fn from_v2(
        lock: &crate::model::wire::dataset::DatasetLockV2,
        ordinal: u32,
    ) -> Result<Self, HarborTaskBindError> {
        let member = lock
            .member(ordinal)
            .ok_or(HarborTaskBindError::UnknownMember(ordinal))?;
        Ok(TaskSourceIdentity {
            name: member.name.clone(),
            ordinal,
            dataset_name: lock.release().name().to_owned(),
            lock_sha256: lock.digest_sha256().to_owned(),
            selection_sha256: lock.selection().digest_sha256().to_owned(),
            harbor_sha256: member.harbor_sha256.clone(),
            source_digest: member.source_digest.clone(),
            normalized_package_digest: member.normalized_package_digest.clone(),
        })
    }

    /// Retains standalone package identity without imposing execution-path name rules.
    pub fn from_package(imported: &ImportedTask, name: &str) -> Self {
        TaskSourceIdentity {
            name: name.to_owned(),
            ordinal: 0,
            dataset_name: String::new(),
            lock_sha256: String::new(),
            selection_sha256: String::new(),
            harbor_sha256: String::new(),
            source_digest: imported.report.source_digest.clone(),
            normalized_package_digest: imported.report.normalized_digest.clone(),
        }
    }
}
