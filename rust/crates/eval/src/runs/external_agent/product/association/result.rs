// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original whole-result correspondence; readback never recreates live execution authority.

#[cfg(all(test, unix))]
mod tests;

use super::*;
use crate::execution::contracts::terminal_result::TerminalTrialRecord;
#[cfg(unix)]
use crate::execution::contracts::{
    capture_evidence::ExternalCaptureSession,
    terminal_result::{TerminalArtifactRecord, TerminalSandboxRecord},
};
use crate::model::wire::agent_stage::AgentStageRecord;
#[cfg(unix)]
use crate::model::wire::policy::{DisclosedNetwork, PhaseNetwork, TrialNetworks};
#[cfg(unix)]
use crate::model::wire::trial::record::{PatchApply, VerifyRecord};
use serde::Serialize;
#[cfg(unix)]
use std::io::Read;

/// Qualifications of retained facts, never a claim of provider or runtime re-observation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TerminalReadbackQualification {
    /// Original prepared selection independently matched its retained source and row identity.
    pub has_recorded_prepared_selection: bool,
    /// Actual private capture bytes matched the original stage/final expected seal.
    pub capture_bytes_match_original_seal: bool,
    /// Original collection kind or authored service presence was not recorded.
    pub has_unrecorded_capture_provenance: bool,
    /// A missing clock remains unrecorded.
    pub has_unrecorded_clock: bool,
    /// Original command exit is unknown, never inferred from cleanup text.
    pub has_unrecorded_completion: bool,
}

/// Correlated original reporting facts only; no Driver, frozen input or settlement capability.
pub struct TerminalResultReadback {
    association: TerminalAssociationV1,
    stage: Option<AgentStageRecord>,
    record: TerminalTrialRecord,
    qualification: TerminalReadbackQualification,
    prepared_image_entry: Option<crate::runs::trial::images::ledger::ImageLedgerEntry>,
    run_label: std::path::PathBuf,
}
impl TerminalResultReadback {
    /// Original descriptive association after independent reconstruction.
    pub fn association(&self) -> &TerminalAssociationV1 {
        &self.association
    }
    /// Original stage, with absence preserved.
    pub fn stage(&self) -> Option<&AgentStageRecord> {
        self.stage.as_ref()
    }
    /// Complete original result, not a derived report projection.
    pub fn record(&self) -> &TerminalTrialRecord {
        &self.record
    }
    /// Explicitly unrecorded or independently checked evidence axes.
    pub fn qualification(&self) -> &TerminalReadbackQualification {
        &self.qualification
    }
    /// Independently matched original descriptive ledger row, never fresh image inspection.
    pub fn prepared_image_entry(
        &self,
    ) -> Option<&crate::runs::trial::images::ledger::ImageLedgerEntry> {
        self.prepared_image_entry.as_ref()
    }
    /// Re-emits only the original command fact. None is unknown disposition, never rerun permission.
    pub fn into_original_result(self) -> Option<TerminalExecutionResult> {
        let disposition = self.record.completion.as_ref()?.disposition;
        Some(TerminalExecutionResult {
            disposition,
            summary: crate::runs::trial::EvalRunSummary {
                run_dir: self.run_label,
                stop: None,
                counters: None,
                ledger: None,
                external_wall_time_ns: self.record.external_wall_time_ns,
                records_written: 0,
                session_retire_errors: 0,
                reward: self.record.reward,
                verification: Some(self.record.verification),
                external: None,
                external_terminal: self.record.external_terminal,
                external_capture: Some(crate::runs::trial::ExternalCapture::new()),
                completion: self.record.completion.clone(),
            },
        })
    }
}

/// Reads original stage, raw result and captured bytes beneath ONE held trial directory.
/// No mutable source, host ledger, private value, provider or materialization is consulted.
/// The caller supplies its original protected-metadata budget, without a new task/payload cap.
pub fn read_terminal_result(
    context: TerminalAssociationReadContext<'_>,
    owner: &DirectRunOwner,
    max_bytes: u64,
) -> Result<TerminalResultReadback> {
    read_terminal_result_from_record(
        context,
        owner,
        max_bytes,
        read_original_terminal_association(owner, None)?.0,
    )
}

/// Reads original reporting facts using the recorded nonce, mechanism, package version and
/// private-input qualification, never the current provider or host environment. The caller
/// supplies original configuration/import/source from independently verified retained inputs.
/// Required archival completeness is checked before any original result can be returned.
pub fn read_retained_terminal_result(
    config: &EvalRunConfig,
    imported: &crate::source::import::ImportedTask,
    source: &TaskSourceIdentity,
    owner: &DirectRunOwner,
    max_bytes: u64,
) -> Result<TerminalResultReadback> {
    let plan = owner.plan_bytes()?;
    let archive = crate::runs::run_plan::terminal_inputs::read_terminal_input_archive(
        owner.directory()?,
        &plan,
    )?
    .context("original terminal input archive is unrecorded")?;
    let (original, _) =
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
        implementation_package_version: &implementation_package_version,
        nonce: original.core.nonce,
        has_opaque_environment: original.has_opaque_environment,
    };
    read_terminal_result_from_record(context, owner, max_bytes, original)
}

fn read_terminal_result_from_record(
    context: TerminalAssociationReadContext<'_>,
    owner: &DirectRunOwner,
    max_bytes: u64,
    original: TerminalRunAssociation,
) -> Result<TerminalResultReadback> {
    #[cfg(not(unix))]
    {
        let _ = (context, owner, max_bytes, original);
        bail!("descriptor-relative terminal result readback is unavailable");
    }
    #[cfg(unix)]
    {
        let source = context.source;
        let imported = context.imported;
        let (association, images) = validate_terminal_association_record(context, owner, original)?;
        let directory = owner.open_trial_directory(&association.trial_key)?;
        let stage = super::stage::read_stage_at(&directory, &association, source, max_bytes)?;
        let file =
            aiperf_core::fsio::artifact_file::open_regular_file_at(&directory, "trial.json")?;
        let bytes = super::control::read_control_bytes(file, max_bytes)?;
        let record: TerminalTrialRecord = serde_json::from_slice(&bytes)
            .map_err(|_| anyhow::anyhow!("invalid original terminal result"))?;
        record.validate()?;
        if record.task_id != association.trial_key.repetition.task_id
            || record.repetition_index != association.trial_key.repetition.repetition_index
            || record.trial_index != association.trial_key.trial_index
        {
            bail!("original terminal result differs from held trial coordinates");
        }
        let policy = association.policy.fields();
        let network = |value| match value {
            DisclosedNetwork::Public => PhaseNetwork::Public,
            DisclosedNetwork::NoNetwork => PhaseNetwork::NoNetwork,
        };
        let expected = TerminalSandboxRecord::new(
            policy.requested_verify,
            policy.requested_verifier_egress,
            TrialNetworks {
                agent: network(policy.agent_network),
                verifier: network(policy.verifier_network),
            },
        );
        if record.sandbox != expected
            || record
                .verification_authority
                .is_some_and(|value| value != policy.verification_authority)
        {
            bail!("original terminal result differs from original verification policy");
        }
        if let VerifyRecord::Verified { apply, .. } = record.verification {
            use crate::model::core::verification::VerificationAuthority;
            let matching = match policy.verification_authority {
                VerificationAuthority::DeclaredArtifacts => apply == PatchApply::Artifacts,
                VerificationAuthority::LiveEnvironment => apply == PatchApply::InPlace,
                VerificationAuthority::FrozenPatch => matches!(
                    apply,
                    PatchApply::Empty
                        | PatchApply::Index
                        | PatchApply::ThreeWay
                        | PatchApply::Reject
                        | PatchApply::Fuzz
                ),
            };
            if !matching {
                bail!("original terminal verification apply differs from original policy");
            }
        }
        if let Some(stage) = &stage {
            if stage.image_id != record.image_id
                || stage.selected_verifier_image_id != record.selected_verifier_image_id
                || record.artifact_capture.as_ref() != Some(&stage.artifact_capture)
            {
                bail!("original terminal result differs from original stage observations");
            }
        } else if record.artifact_capture.is_some() {
            bail!("original terminal capture has no retained original stage");
        }
        if let (Some(selected), Some(observed)) = (
            &record.selected_verifier_image_id,
            &record.verifier_image_id,
        ) && selected != observed
        {
            bail!("original verifier observation differs from its selection");
        }
        if let Some(images) = &images {
            let entry = images.entry();
            if record
                .image_id
                .as_ref()
                .is_some_and(|image| image != &entry.image_id)
                || record
                    .selected_verifier_image_id
                    .as_ref()
                    .is_some_and(|image| {
                        entry
                            .verifier
                            .as_ref()
                            .is_none_or(|verifier| image != &verifier.image_id)
                    })
                || record.verifier_image_id.as_ref().is_some_and(|image| {
                    entry
                        .verifier
                        .as_ref()
                        .is_none_or(|verifier| image != &verifier.image_id)
                })
            {
                bail!("original image observations differ from retained prepared selection");
            }
        }
        if let Some(terminal) = &record.external_terminal {
            let trial = association.validate_for(imported)?;
            let session = ExternalCaptureSession::from_resolved_trial(&trial)
                .context("original terminal capture session is unavailable")?;
            if terminal.capture_session_digest() != session.identity_digest()
                || record
                    .image_id
                    .as_ref()
                    .is_some_and(|image| image != &terminal.identity().image)
            {
                bail!("original terminal reporting facts differ from original session or image");
            }
        } else if matches!(
            record.verification,
            VerifyRecord::Verified { .. } | VerifyRecord::NoReward { .. }
        ) {
            bail!("original verified terminal result has no original terminal reporting facts");
        }
        let captured = record
            .artifact_capture
            .as_ref()
            .map(|seal| crate::runs::trial::reload_raw_artifacts_at(&directory, seal))
            .transpose()?;
        let expected = crate::execution::task::selection::effective_declared_artifacts(
            imported
                .package
                .execution_plan()
                .steps()
                .first()
                .context("original terminal step is unavailable")?
                .artifacts(),
        );
        let mut unknown_provenance = false;
        if let Some(captured) = &captured {
            let collected = !captured.is_empty();
            if collected
                || matches!(
                    record.verification,
                    VerifyRecord::Verified { .. } | VerifyRecord::NoReward { .. }
                )
            {
                unknown_provenance |=
                    crate::runs::trial::validate_captured_declarations(captured, &expected)?;
            }
            if record.artifacts.len() != captured.len() {
                bail!("original artifact annotation count differs from original capture");
            }
            for (entry, artifact) in record.artifacts.iter().zip(captured) {
                validate_annotation(entry, artifact)?;
            }
            for issue in &record.artifact_transfer {
                use crate::model::wire::artifact_transfer::ArtifactTransferIssue;
                let ordinal = match issue {
                    ArtifactTransferIssue::Unavailable { ordinal, .. }
                    | ArtifactTransferIssue::Omitted { ordinal, .. }
                    | ArtifactTransferIssue::CleanupTolerated { ordinal, .. } => *ordinal,
                };
                if ordinal >= captured.len() {
                    bail!("original transfer observation refers to no captured declaration");
                }
            }
        } else if matches!(
            record.verification,
            VerifyRecord::Verified { .. } | VerifyRecord::NoReward { .. }
        ) {
            bail!("original verified terminal result has no retained capture bytes");
        }
        if let Some(patch) = &record.patch {
            let file =
                aiperf_core::fsio::artifact_file::open_regular_file_at(&directory, "patch.diff")?;
            use sha2::{Digest, Sha256};
            if file.metadata()?.len() != patch.bytes {
                bail!("original retained patch length differs from original descriptor");
            }
            let mut input = file.take(patch.bytes.saturating_add(1));
            let mut digest = Sha256::new();
            let mut buffer = [0_u8; 8192];
            let mut length = 0_u64;
            loop {
                let count = input.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                digest.update(&buffer[..count]);
                length = length.saturating_add(count as u64);
            }
            if length != patch.bytes || format!("{:x}", digest.finalize()) != patch.sha256 {
                bail!("original retained patch differs from original descriptor");
            }
        }
        let qualification = TerminalReadbackQualification {
            has_recorded_prepared_selection: images.is_some(),
            capture_bytes_match_original_seal: captured.is_some(),
            has_unrecorded_capture_provenance: unknown_provenance,
            has_unrecorded_clock: record.clock.is_none(),
            has_unrecorded_completion: record.completion.is_none(),
        };
        Ok(TerminalResultReadback {
            association,
            stage,
            record,
            qualification,
            prepared_image_entry: images.map(|images| images.entry().clone()),
            run_label: owner.root_label().to_owned(),
        })
    }
}

#[cfg(unix)]
fn validate_annotation(
    entry: &TerminalArtifactRecord,
    artifact: &crate::runs::trial::CollectedArtifact,
) -> Result<()> {
    let relative = artifact.destination();
    let expected_destination = if relative.is_empty() {
        "artifacts".to_owned()
    } else {
        format!("artifacts/{relative}")
    };
    let (source, destination, status) = match entry {
        TerminalArtifactRecord::Captured(entry) => {
            let (Some(presence), Some(kind)) = (
                artifact.declaration.service_presence(),
                artifact.selected_kind(),
            ) else {
                bail!("original annotation invents unavailable capture provenance");
            };
            if entry.kind
                != if kind.is_directory() {
                    "directory"
                } else {
                    "file"
                }
            {
                bail!("original annotation kind differs from original capture");
            }
            if entry.service.as_deref() != presence.then(|| artifact.declaration.service()) {
                bail!("original annotation service differs from original capture");
            }
            let expected = if kind.is_directory() {
                artifact.declaration.exclude()
            } else {
                &[]
            };
            if entry.exclude.as_deref() != Some(expected) {
                bail!("original annotation exclusion differs from original capture");
            }
            (&entry.source, &entry.destination, &entry.status)
        }
        TerminalArtifactRecord::ProvenanceUnavailable(entry) => {
            let cause = if artifact.declaration.service_presence().is_none() {
                Some("declaration_provenance_unavailable")
            } else if artifact.selected_kind().is_none() {
                Some("collection_kind_provenance_unavailable")
            } else {
                None
            };
            if cause != Some(entry.cause.as_str()) {
                bail!("original annotation missing provenance differs from original capture");
            }
            (&entry.source, &entry.destination, &entry.status)
        }
    };
    if source != artifact.declaration.source()
        || destination != &expected_destination
        || (status != artifact.outcome.label()
            && !(status == "failed"
                && matches!(
                    artifact.outcome,
                    crate::runs::trial::ArtifactOutcome::Collected { .. }
                )))
    {
        bail!("original annotation differs from original captured declaration");
    }
    Ok(())
}
