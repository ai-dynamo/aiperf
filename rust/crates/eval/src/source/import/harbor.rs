// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Harbor-compatible importer that preserves source bytes before normalization.

use std::path::Path;

use crate::model::core::identity::append_identity_field;
use crate::model::wire::import::HarborImportError;

use crate::model::core::{EvalTaskRef, ImportDisposition, ImportReport};
use crate::model::wire::plan::CanonicalPackagePlan;
use aiperf_core::digest::artifact_digest::ArtifactDigest;

use super::{HarborSource, HarborTaskPackage, SourceAcquirer, normalize};

/// Native normalized representation of one imported task package.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedTask {
    /// Immutable normalized task reference.
    pub task: EvalTaskRef,
    /// Immutable import provenance report.
    pub report: ImportReport,
    /// Strict executable package material retained for native execution.
    pub package: HarborTaskPackage,
}

/// Imports Harbor-compatible source packages through a caller-owned acquirer.
pub struct HarborImporter<'a> {
    acquirer: &'a dyn SourceAcquirer,
}

impl<'a> HarborImporter<'a> {
    /// Creates an importer backed by an injected source acquirer.
    pub fn new(acquirer: &'a dyn SourceAcquirer) -> Self {
        Self { acquirer }
    }

    /// Preserves source bytes and normalizes only supported package semantics.
    pub fn import(&self, source: &HarborSource) -> Result<ImportedTask, HarborImportError> {
        let acquired = self.acquirer.acquire_artifact(source)?;
        Self::import_acquired(source, acquired, None)
    }

    /// Normalizes an already retained snapshot without reacquiring caller-controlled bytes.
    /// `default_task_name` supplies the source producer's directory-name context,
    /// used only when the authored manifest has no `[task]` section.
    pub fn import_acquired(
        source: &HarborSource,
        acquired: super::AcquiredSource,
        default_task_name: Option<&str>,
    ) -> Result<ImportedTask, HarborImportError> {
        Self::import_acquired_with_name(Some(source), acquired, default_task_name)
    }

    /// Normalizes retained source using explicit original task-name context, without an origin.
    pub fn import_named_acquired(
        acquired: super::AcquiredSource,
        task_name: &str,
    ) -> Result<ImportedTask, HarborImportError> {
        Self::import_acquired_with_name(None, acquired, Some(task_name))
    }

    fn import_acquired_with_name(
        source: Option<&HarborSource>,
        acquired: super::AcquiredSource,
        default_task_name: Option<&str>,
    ) -> Result<ImportedTask, HarborImportError> {
        let source_digest = acquired.source_digest();
        if has_unsupported_semantics(acquired.primary_bytes()) {
            return Err(HarborImportError::Unsupported(ImportReport {
                source_digest,
                normalized_digest: ArtifactDigest::from_bytes(&[]),
                disposition: ImportDisposition::Unsupported,
            }));
        }
        let (draft, executable_view) =
            if acquired.is_tree() && acquired.primary_path() == "task.toml" {
                let source_name = default_task_name.or_else(|| match source {
                    Some(HarborSource::Local(_)) => acquired.local_root_name(),
                    Some(HarborSource::PinnedGit { package_path, .. }) => Path::new(package_path)
                        .parent()
                        .and_then(Path::file_name)
                        .and_then(|name| name.to_str()),
                    Some(HarborSource::Registry(_)) | None => None,
                });
                normalize::normalize_standard_directory(&acquired, source_name)?
            } else {
                normalize::normalize(&acquired)?
            };
        let plan_digest = CanonicalPackagePlan::new(
            draft.id(),
            draft.agent_command(),
            draft.verifier_command(),
            draft.execution_plan(),
            draft.native_graph(),
        )
        .digest();
        let executable_source_digest = acquired.executable_source_digest(&executable_view)?;
        let package_digest = package_identity(&plan_digest, &executable_source_digest);
        let task = EvalTaskRef::new(draft.id().to_owned(), package_digest.clone())
            .map_err(|error| HarborImportError::InvalidPackage(error.to_string()))?;
        let package = draft.into_package(acquired, package_digest.clone());
        let has_unenforced_requests = package
            .provenance()
            .is_some_and(|provenance| provenance.advisory_environment.has_unenforced_requests());
        let report = ImportReport {
            source_digest,
            normalized_digest: package_digest,
            disposition: if has_unenforced_requests {
                ImportDisposition::LossyNormalized
            } else {
                ImportDisposition::LosslessNormalized
            },
        };
        Ok(ImportedTask {
            task,
            report,
            package,
        })
    }
}

fn package_identity(
    plan_digest: &ArtifactDigest,
    executable_source_digest: &ArtifactDigest,
) -> ArtifactDigest {
    let mut material = Vec::new();
    append_identity_field(
        &mut material,
        "package-identity.domain",
        b"aiperf-eval-package-v2",
    );
    append_identity_field(
        &mut material,
        "package-identity.plan-digest",
        plan_digest.as_str().as_bytes(),
    );
    append_identity_field(
        &mut material,
        "package-identity.executable-source-digest",
        executable_source_digest.as_str().as_bytes(),
    );
    ArtifactDigest::from_bytes(&material)
}

fn has_unsupported_semantics(bytes: &[u8]) -> bool {
    serde_json::from_slice::<serde_json::Value>(bytes)
        .ok()
        .and_then(|value| value.get("unsupported_semantics").cloned())
        .is_some()
}
