// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Held original-stage correspondence, not final completion or live capture authority.

#[cfg(unix)]
use super::control::read_optional_control_bytes_at;
use super::*;
use crate::model::wire::agent_stage::AgentStageRecord;
#[cfg(unix)]
use std::fs::File;

/// Reads the original stage against independently retained plan/association/source inputs.
/// An unrecorded stage remains absent. This never creates a trial, reopens a source,
/// resolves private values or reconstructs a Driver. Images and capture bytes still require
/// independent final-result correlation and original capture-integrity validation.
/// `max_bytes` is the caller's original protected-metadata budget, not a new task/payload limit.
pub fn read_terminal_agent_stage(
    context: TerminalAssociationReadContext<'_>,
    owner: &DirectRunOwner,
    max_bytes: u64,
) -> Result<(TerminalAssociationV1, Option<AgentStageRecord>)> {
    let source = context.source;
    let association = read_terminal_association(context, owner)?;
    #[cfg(not(unix))]
    {
        let _ = (source, association, max_bytes);
        bail!("descriptor-relative original stage readback is unavailable");
    }
    #[cfg(unix)]
    {
        let directory = owner.open_trial_directory(&association.trial_key)?;
        let stage = read_stage_at(&directory, &association, source, max_bytes)?;
        Ok((association, stage))
    }
}

#[cfg(unix)]
pub(super) fn read_stage_at(
    directory: &File,
    association: &TerminalAssociationV1,
    source: &TaskSourceIdentity,
    max_bytes: u64,
) -> Result<Option<AgentStageRecord>> {
    let Some(bytes) = read_optional_control_bytes_at(directory, "agent-stage.json", max_bytes)?
    else {
        return Ok(None);
    };
    let stage: AgentStageRecord = serde_json::from_slice(&bytes)
        .map_err(|_| anyhow::anyhow!("invalid original agent-stage binding"))?;
    validate_stage_binding(&stage, association, source)?;
    Ok(Some(stage))
}

/// Correlates original stage data without filesystem or execution effects.
#[cfg(unix)]
pub(super) fn validate_stage_binding(
    stage: &AgentStageRecord,
    association: &TerminalAssociationV1,
    source: &TaskSourceIdentity,
) -> Result<()> {
    if !stage.execution.is_valid()
        || stage.execution != association.execution
        || stage.task.name != source.name
        || stage.task.ordinal != source.ordinal
        || stage.task.source_digest != source.source_digest.as_str()
        || stage.task.normalized_package_digest != source.normalized_package_digest.as_str()
        || stage.task.harbor_sha256 != source.harbor_sha256
        || stage.task.lock_sha256 != source.lock_sha256
        || stage.task.selection_sha256 != source.selection_sha256
    {
        bail!("original agent-stage binding differs from retained execution or source");
    }
    Ok(())
}
