// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin access to actual retained-source acquisition and binding owners.

use std::collections::BTreeMap;
use std::path::Path;

use aiperf_eval::capture::run_config::EvalRunConfig;
use aiperf_eval::execution::task::{harbor::BoundHarborTask, source_identity::TaskSourceIdentity};
use aiperf_eval::model::wire::dataset::DatasetLockV2;
use aiperf_eval::model::wire::package::KeylessExternalDriverEndpoint;
use aiperf_eval::source::AcquisitionProgress;
use aiperf_eval::source::import::ImportedTask;
use anyhow::Result;

use super::super::shortcut_sources::{AcquiredHarborMembers, AcquiredTaskInput};

/// Original acquired context, consumed unchanged by the actual binding tail.
pub struct AcquiredMembers(AcquiredHarborMembers);

/// Borrowed observations of one actual acquired member.
pub struct AcquiredMemberView<'a> {
    /// The actual imported task, not a reconstructed projection.
    pub imported: &'a ImportedTask,
    /// The actual retained source identity.
    pub source: &'a TaskSourceIdentity,
}

impl AcquiredMembers {
    /// Supply a caller-owned V2 input context to the actual binder.
    pub fn from_v2(
        lock: DatasetLockV2,
        lock_bytes: Vec<u8>,
        members: Vec<(ImportedTask, TaskSourceIdentity)>,
        files: BTreeMap<String, Vec<u8>>,
    ) -> Self {
        Self(AcquiredHarborMembers::V2 {
            lock,
            lock_bytes,
            members: members
                .into_iter()
                .map(|(imported, source)| AcquiredTaskInput { imported, source })
                .collect(),
            files,
        })
    }

    /// Borrow the actual V2 result and its original member values.
    pub fn v2_parts(&self) -> Option<(&DatasetLockV2, Vec<AcquiredMemberView<'_>>)> {
        match &self.0 {
            AcquiredHarborMembers::V2 { lock, members, .. } => Some((
                lock,
                members
                    .iter()
                    .map(|member| AcquiredMemberView {
                        imported: &member.imported,
                        source: &member.source,
                    })
                    .collect(),
            )),
            AcquiredHarborMembers::V1 { .. } => None,
        }
    }
}

/// Acquire through the actual recorded-cache and source authority owner.
pub fn acquire_harbor_members(
    config: &EvalRunConfig,
    base: &Path,
    progress: Option<&dyn AcquisitionProgress>,
) -> Result<AcquiredMembers> {
    super::acquire_harbor_members(config, base, progress).map(AcquiredMembers)
}

/// Consume the exact acquired context through the actual ordinary binding tail.
pub fn bind_harbor_acquired(
    config: &EvalRunConfig,
    base: &Path,
    acquired: AcquiredMembers,
    keyless: Option<&KeylessExternalDriverEndpoint>,
) -> Result<Vec<BoundHarborTask>> {
    super::bind_harbor_acquired(config, base, acquired.0, keyless)
}

/// Run the actual combined acquisition and binding owner.
pub fn bind_harbor_members(
    config: &EvalRunConfig,
    base: &Path,
    keyless: Option<&KeylessExternalDriverEndpoint>,
    progress: Option<&dyn AcquisitionProgress>,
) -> Result<Vec<BoundHarborTask>> {
    super::bind_harbor_members(config, base, keyless, progress)
}

/// Bind the caller's actual selected members for a fresh run.
pub fn bind_suite_members(
    config: &EvalRunConfig,
    acquired: Option<AcquiredMembers>,
    progress: Option<&dyn AcquisitionProgress>,
) -> Result<(Vec<String>, BTreeMap<String, BoundHarborTask>)> {
    super::bind_suite_members(config, acquired.map(|acquired| acquired.0), progress)
}

/// Bind the caller's actual selected members using the recorded resume posture.
pub fn bind_suite_members_for_resume(
    config: &EvalRunConfig,
    acquired: Option<AcquiredMembers>,
    progress: Option<&dyn AcquisitionProgress>,
) -> Result<(Vec<String>, BTreeMap<String, BoundHarborTask>)> {
    super::bind_suite_members_for_resume(config, acquired.map(|acquired| acquired.0), progress)
}
