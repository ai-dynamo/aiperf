// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original close-before-verification correspondence; no live settlement or retry authority.

use super::*;
use crate::model::wire::agent_stage::{AgentStageRecord, ClosedAgentStageRecord};
#[cfg(unix)]
use sha2::{Digest as _, Sha256};

/// Original closed-stage data and authenticated capture retained under existing trial custody.
/// This is not a `FrozenTrial`, provider cleanup capability or permission to rerun an Agent.
pub struct TerminalClosedStageReadback {
    // Retain the validated trial inode across a later explicit pass admission.
    // This file descriptor is not provider cleanup or original runtime authority.
    #[cfg(unix)]
    pub(super) directory: std::fs::File,
    /// Independently reconstructed original protected association.
    pub association: TerminalAssociationV1,
    /// Original stage matched to the selected source, execution and closure hash.
    pub stage: AgentStageRecord,
    /// Original explicit-close checkpoint; not a new provider observation.
    pub checkpoint: ClosedAgentStageRecord,
    /// Original authenticated captures, still untrusted task-authored payloads.
    pub artifacts: Vec<crate::runs::trial::CollectedArtifact>,
    /// Original descriptive prepared-image row, never current inspection or preparation.
    pub prepared_image_entry: Option<ImageLedgerEntry>,
    /// Unrecorded capture provenance is not silently promoted by a matching checkpoint.
    pub has_unrecorded_capture_provenance: bool,
}

/// Reads original closure and capture without a final result, private resolution or provider effects.
/// A missing closure stays absent; corrupt or foreign present evidence refuses.
pub fn read_terminal_agent_closure(
    context: TerminalAssociationReadContext<'_>,
    owner: &DirectRunOwner,
    max_bytes: u64,
) -> Result<Option<TerminalClosedStageReadback>> {
    let (original, association_sha256) = read_original_terminal_association(owner, None)?;
    read_closed_from_record(context, owner, max_bytes, original, association_sha256)
}

/// Uses exact original archived association bytes and their recorded runtime disclosures.
/// Independently retained authoring/source are required; no current private values are resolved.
pub fn read_retained_terminal_agent_closure(
    config: &EvalRunConfig,
    imported: &ImportedTask,
    source: &TaskSourceIdentity,
    owner: &DirectRunOwner,
    max_bytes: u64,
) -> Result<Option<TerminalClosedStageReadback>> {
    let plan = owner.plan_bytes()?;
    let archive = crate::runs::run_plan::terminal_inputs::read_terminal_input_archive(
        owner.directory()?,
        &plan,
    )?
    .context("original terminal input archive is unrecorded")?;
    let (original, association_sha256) =
        read_original_terminal_association(owner, Some(&archive.association_digest))?;
    let mechanism = original.core.runtime.mechanism().clone();
    let implementation_package_version = original
        .core
        .runtime
        .implementation_package_version()
        .to_owned();
    let context = TerminalAssociationReadContext {
        config,
        imported,
        source,
        mechanism: &mechanism,
        has_opaque_environment: original.has_opaque_environment,
        implementation_package_version: &implementation_package_version,
        nonce: original.core.nonce,
    };
    read_closed_from_record(context, owner, max_bytes, original, association_sha256)
}

fn read_closed_from_record(
    context: TerminalAssociationReadContext<'_>,
    owner: &DirectRunOwner,
    max_bytes: u64,
    original: TerminalRunAssociation,
    association_sha256: [u8; 32],
) -> Result<Option<TerminalClosedStageReadback>> {
    let imported = context.imported;
    let source = context.source;
    let (association, images) = validate_terminal_association_record(context, owner, original)?;
    #[cfg(not(unix))]
    {
        let _ = (
            imported,
            source,
            association,
            images,
            max_bytes,
            association_sha256,
        );
        bail!("descriptor-relative original closed-stage readback is unavailable");
    }
    #[cfg(unix)]
    {
        let directory = owner.open_trial_directory(&association.trial_key)?;
        let Some(bytes) =
            control::read_optional_control_bytes_at(&directory, "agent-closed.json", max_bytes)?
        else {
            return Ok(None);
        };
        let checkpoint: ClosedAgentStageRecord = serde_json::from_slice(&bytes)
            .map_err(|_| anyhow::anyhow!("invalid original closed Agent-stage record"))?;
        let stage_bytes =
            control::read_optional_control_bytes_at(&directory, "agent-stage.json", max_bytes)?
                .context("original closed Agent stage has no original stage binding")?;
        if checkpoint.association_sha256 != association_sha256
            || checkpoint.stage_sha256 != <[u8; 32]>::from(Sha256::digest(&stage_bytes))
        {
            bail!("original closed Agent stage differs from original control bytes");
        }
        let stage: AgentStageRecord = serde_json::from_slice(&stage_bytes)
            .map_err(|_| anyhow::anyhow!("invalid original agent-stage binding"))?;
        stage::validate_stage_binding(&stage, &association, source)?;
        let policy = association.policy.fields();
        if checkpoint.verification_authority != policy.verification_authority
            || checkpoint.verifier_network != policy.verifier_network
            || stage.image_id.as_deref() != Some(checkpoint.agent.image.as_str())
        {
            bail!(
                "original closed Agent stage differs from original images or verification policy"
            );
        }
        if let Some(images) = &images {
            let entry = images.entry();
            if stage
                .image_id
                .as_ref()
                .is_some_and(|image| image != &entry.image_id)
                || stage
                    .selected_verifier_image_id
                    .as_ref()
                    .is_some_and(|image| {
                        entry
                            .verifier
                            .as_ref()
                            .is_none_or(|verifier| image != &verifier.image_id)
                    })
            {
                bail!("original closed Agent stage differs from retained prepared selection");
            }
        }
        let artifacts =
            crate::runs::trial::reload_raw_artifacts_at(&directory, &stage.artifact_capture)?;
        let expected = crate::execution::task::selection::effective_declared_artifacts(
            imported
                .package
                .execution_plan()
                .steps()
                .first()
                .context("original terminal step is unavailable")?
                .artifacts(),
        );
        let has_unrecorded_capture_provenance =
            crate::runs::trial::validate_captured_declarations(&artifacts, &expected)?;
        Ok(Some(TerminalClosedStageReadback {
            directory,
            association,
            stage,
            checkpoint,
            artifacts,
            prepared_image_entry: images.map(|images| images.entry().clone()),
            has_unrecorded_capture_provenance,
        }))
    }
}
