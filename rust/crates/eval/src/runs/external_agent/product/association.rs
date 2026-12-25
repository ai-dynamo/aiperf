// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Protected initial terminal association, retaining original source/image inputs and owner custody.

pub mod closure;
#[cfg(unix)]
mod control;
pub mod execution;
pub mod result;
pub mod stage;

use super::*;
use crate::execution::contracts::terminal_identity::{
    association::TerminalAssociationV1, namespace::TerminalRunNonce,
};
use crate::execution::task::source_identity::TaskSourceIdentity;
use crate::runs::run_plan::ownership::DirectRunOwner;
use crate::runs::trial::images::{ledger::ImageLedgerEntry, select_prepared_image_entry};
use serde::{Deserialize, Serialize};

const ASSOCIATION_SCHEMA: &str = "aiperf.eval.direct-terminal-association/1";

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceIdentityWire {
    name: String,
    ordinal: u32,
    dataset_name: String,
    lock_sha256: String,
    selection_sha256: String,
    harbor_sha256: String,
    source_digest: ArtifactDigest,
    normalized_package_digest: ArtifactDigest,
}
impl From<&TaskSourceIdentity> for SourceIdentityWire {
    fn from(source: &TaskSourceIdentity) -> Self {
        Self {
            name: source.name.clone(),
            ordinal: source.ordinal,
            dataset_name: source.dataset_name.clone(),
            lock_sha256: source.lock_sha256.clone(),
            selection_sha256: source.selection_sha256.clone(),
            harbor_sha256: source.harbor_sha256.clone(),
            source_digest: source.source_digest.clone(),
            normalized_package_digest: source.normalized_package_digest.clone(),
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TerminalRunAssociation {
    schema: String,
    plan_digest: ArtifactDigest,
    core: TerminalAssociationV1,
    source: SourceIdentityWire,
    // Explicit null is retained; absence is not a complete protected publication.
    #[serde(deserialize_with = "Option::deserialize")]
    image_ledger_entry: Option<ImageLedgerEntry>,
    has_opaque_environment: bool,
}

/// Original terminal command result paired with its durably published disposition.
/// The summary is descriptive and grants no interrupted-run or grading authority.
#[derive(Debug)]
pub struct TerminalExecutionResult {
    /// Original actual result observations.
    pub summary: crate::runs::trial::EvalRunSummary,
    /// Original post-cleanup command disposition, not a new cancellation observation.
    pub disposition: crate::execution::contracts::terminal_result::TerminalCommandDisposition,
}

/// Move-only initial preparation paired with validated durable association and original plan custody.
/// This grants no provider qualification, live settlement, verifier or interrupted-Agent rerun authority.
pub struct AssociatedTerminalRun<'a> {
    prepared: PreparedTerminalRun,
    owner: &'a DirectRunOwner,
    association: TerminalAssociationV1,
}
impl AssociatedTerminalRun<'_> {
    /// Borrows the original one-time preparation; readback never recreates it.
    pub fn prepared(&self) -> &PreparedTerminalRun {
        &self.prepared
    }
    /// Original exclusive owner retained through the association handoff.
    pub fn owner(&self) -> &DirectRunOwner {
        self.owner
    }
    /// Validated descriptive correlation, not a process capability.
    pub fn association(&self) -> &TerminalAssociationV1 {
        &self.association
    }
}

/// Independently retained descriptive inputs for protected readback, never sealed preparation.
pub struct TerminalAssociationReadContext<'a> {
    /// Original validated execution configuration; no serializer or environment lookup is used.
    pub config: &'a EvalRunConfig,
    /// Original immutable source snapshot, never a mutable configured-path reacquisition.
    pub imported: &'a ImportedTask,
    /// Actual acquired member identity from the source owner.
    pub source: &'a TaskSourceIdentity,
    /// Original effect-free selected mechanism facts, not provider qualification.
    pub mechanism: &'a TaskMechanismFacts,
    /// Original observed environment-resolution qualification, without private values or hashes.
    pub has_opaque_environment: bool,
    /// Original implementation disclosure, not the reader's package version.
    pub implementation_package_version: &'a str,
    /// Independently issued original nonsecret run entropy.
    pub nonce: TerminalRunNonce,
}

/// Recomputes strict protected correlation from independently retained descriptive inputs only.
/// The returned data cannot recreate a sealed Driver or authorize an interrupted Agent rerun.
pub fn read_terminal_association(
    context: TerminalAssociationReadContext<'_>,
    owner: &DirectRunOwner,
) -> Result<TerminalAssociationV1> {
    read_terminal_association_with_images(context, owner).map(|(association, _)| association)
}

fn read_terminal_association_with_images(
    context: TerminalAssociationReadContext<'_>,
    owner: &DirectRunOwner,
) -> Result<(
    TerminalAssociationV1,
    Option<crate::runs::trial::images::SelectedPreparedImages>,
)> {
    validate_terminal_association_record(
        context,
        owner,
        read_original_terminal_association(owner, None)?.0,
    )
}

fn read_original_terminal_association(
    owner: &DirectRunOwner,
    expected: Option<&ArtifactDigest>,
) -> Result<(TerminalRunAssociation, [u8; 32])> {
    use sha2::Digest as _;
    let bytes = owner.read_terminal_association_bytes()?;
    if expected.is_some_and(|expected| expected != &ArtifactDigest::from_bytes(&bytes)) {
        bail!("original terminal association bytes differ from the verified input archive");
    }
    let record = serde_json::from_slice(&bytes)
        .map_err(|_| anyhow::anyhow!("invalid protected terminal association"))?;
    Ok((record, sha2::Sha256::digest(&bytes).into()))
}

fn validate_terminal_association_record(
    context: TerminalAssociationReadContext<'_>,
    owner: &DirectRunOwner,
    record: TerminalRunAssociation,
) -> Result<(
    TerminalAssociationV1,
    Option<crate::runs::trial::images::SelectedPreparedImages>,
)> {
    if record.schema != ASSOCIATION_SCHEMA
        || record.core.nonce != context.nonce
        || record.source != SourceIdentityWire::from(context.source)
        || record.core.runtime.mechanism() != context.mechanism
        || record.core.runtime.implementation_package_version()
            != context.implementation_package_version
        || record.has_opaque_environment != context.has_opaque_environment
    {
        bail!("terminal association differs from its original owned inputs");
    }
    let verifier =
        crate::execution::task::selection::separate_verifier_metadata(&context.imported.package)?;
    let prepared_images = record
        .image_ledger_entry
        .map(|entry| select_prepared_image_entry(context.source.clone(), verifier, entry, None))
        .transpose()?;
    let task = TerminalTaskInputs {
        imported: context.imported.clone(),
        source: context.source.clone(),
        prepared_images,
    };
    let description = description::resolve_description(description::DescriptionInputs {
        config: context.config,
        task: &task,
        mechanism: context.mechanism.clone(),
        namespace: context.nonce.namespace(),
        has_opaque_environment: context.has_opaque_environment,
        implementation_package_version: context.implementation_package_version,
    })?;
    let (_, plan_digest) = super::plan::read_and_validate_plan(
        context.config,
        context.source,
        &description.policy,
        &description.runtime,
        &description.trial,
        owner,
    )?;
    if record.plan_digest != plan_digest {
        bail!("terminal association differs from its original held plan bytes");
    }
    let reconstructed = record.core.validate_for(context.imported)?;
    if description.policy != record.core.policy
        || description.runtime != record.core.runtime
        || description.trial != reconstructed
    {
        bail!("terminal association descriptive identities do not reconstruct");
    }
    Ok((record.core, task.prepared_images))
}

impl PreparedTerminalRun {
    fn association_envelope(
        &self,
        nonce: TerminalRunNonce,
        owner: &DirectRunOwner,
    ) -> Result<TerminalRunAssociation> {
        let (_, plan_digest) = super::plan::read_and_validate_plan(
            &self.config,
            &self.source,
            &self.policy,
            &self.runtime,
            &self.trial,
            owner,
        )?;
        Ok(TerminalRunAssociation {
            schema: ASSOCIATION_SCHEMA.into(),
            plan_digest,
            core: TerminalAssociationV1::from_resolved(
                nonce,
                self.policy.clone(),
                self.runtime.clone(),
                &self.trial,
            )?,
            source: SourceIdentityWire::from(&self.source),
            image_ledger_entry: self
                .prepared_images
                .as_ref()
                .map(|images| images.entry().clone()),
            has_opaque_environment: self.private_environment.has_opaque_inputs(),
        })
    }

    /// Strictly reads original bytes against the retained original preparation and import.
    /// It recomputes descriptive kernels only, never private lookups or sealed preparation.
    /// Independent process-loss recovery still requires independently retained original source inputs.
    pub fn validate_terminal_association(
        &self,
        nonce: TerminalRunNonce,
        owner: &DirectRunOwner,
    ) -> Result<TerminalAssociationV1> {
        let core = read_terminal_association(
            TerminalAssociationReadContext {
                config: &self.config,
                imported: self.trial.imported(),
                source: &self.source,
                mechanism: self.runtime.mechanism(),
                has_opaque_environment: self.private_environment.has_opaque_inputs(),
                implementation_package_version: self.runtime.implementation_package_version(),
                nonce,
            },
            owner,
        )?;
        let expected = TerminalAssociationV1::from_resolved(
            nonce,
            self.policy.clone(),
            self.runtime.clone(),
            &self.trial,
        )?;
        if core != expected {
            bail!("terminal association differs from its original preparation");
        }
        Ok(core)
    }

    /// Publishes one complete protected envelope and validates its actual original-byte readback.
    /// Continuation retains this preparation and borrowed owner only after file and directory sync.
    pub fn publish_terminal_association<'a>(
        self,
        nonce: TerminalRunNonce,
        owner: &'a DirectRunOwner,
    ) -> Result<AssociatedTerminalRun<'a>> {
        let envelope = self.association_envelope(nonce, owner)?;
        owner.persist_terminal_association_bytes(&serde_json::to_vec(&envelope)?)?;
        let association = self.validate_terminal_association(nonce, owner)?;
        Ok(AssociatedTerminalRun {
            prepared: self,
            owner,
            association,
        })
    }
}
