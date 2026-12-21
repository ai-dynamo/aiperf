// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Held source archive staging and descriptive reload, never Driver recovery authority.

use super::{RetainedSourceInput, TerminalInputManifest, archive::InputArchive};
use crate::model::wire::import::HarborDatasetSourceLimits;
use crate::runs::run_plan::terminal::TerminalPlanV1;
use crate::source::import::{AcquiredSource, HarborImporter, ImportedTask};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use anyhow::{Context, Result, bail};
use std::fs::File;

pub(super) const SOURCE_ARCHIVE_FILE: &str = "source.tar";

pub(super) struct SourceFile {
    archive: InputArchive,
    source_digest: ArtifactDigest,
    normalized_digest: ArtifactDigest,
}

impl SourceFile {
    pub(super) fn capture(imported: &ImportedTask) -> Result<(Self, RetainedSourceInput)> {
        let source_digest = imported.package.source_digest();
        let normalized_digest = imported.package.identity_digest();
        if imported.report.source_digest != source_digest
            || imported.report.normalized_digest != normalized_digest
        {
            bail!("retained source differs from its original import");
        }
        let archive = InputArchive::capture(|file| {
            imported
                .package
                .retained_source()
                .write_retained_archive(file)?;
            Ok(())
        })?;
        let identity = RetainedSourceInput {
            archive: archive.identity().clone(),
            task_name: imported.package.id().to_owned(),
        };
        Ok((
            Self {
                archive,
                source_digest,
                normalized_digest,
            },
            identity,
        ))
    }

    pub(super) fn check_plan(&self, plan: &TerminalPlanV1) -> Result<()> {
        if self.source_digest != plan.fields().source.source_digest
            || self.normalized_digest != plan.fields().source.normalized_package_digest
        {
            bail!("retained source differs from the original terminal plan");
        }
        Ok(())
    }

    pub(super) fn publish(&self, directory: &File, identity: &RetainedSourceInput) -> Result<()> {
        if self.archive.identity() != &identity.archive {
            bail!("retained source archive identity changed");
        }
        self.archive.publish(directory, SOURCE_ARCHIVE_FILE)
    }
}

pub(super) fn reload(
    plan: &TerminalPlanV1,
    manifest: &TerminalInputManifest,
    file: Option<File>,
    limits: HarborDatasetSourceLimits,
) -> Result<Option<ImportedTask>> {
    let Some(identity) = &manifest.inputs.retained_source else {
        return Ok(None);
    };
    let file = file.context("required retained source archive missing")?;
    let source = AcquiredSource::read_retained_archive(
        file,
        crate::runs::run_plan::ownership::MAX_PLAN_BYTES,
        limits,
    )?;
    let imported = HarborImporter::import_named_acquired(source, &identity.task_name)?;
    if imported.package.id() != identity.task_name
        || imported.report.source_digest != plan.fields().source.source_digest
        || imported.report.normalized_digest != plan.fields().source.normalized_package_digest
    {
        bail!("retained source normalization differs from the original terminal plan");
    }
    Ok(Some(imported))
}
