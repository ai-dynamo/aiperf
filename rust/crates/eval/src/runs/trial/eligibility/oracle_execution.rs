// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Genuine full-vector Oracle composition under original held output custody.

#[cfg(test)]
pub(crate) mod tests;

use std::fs::File;
use std::path::Path;

use crate::model::wire::task::runtime::TrialKeyExecution;
use crate::model::wire::trial::record::reference_solution::ReferenceSolutionRecord;
use crate::runs::trial::{OracleRun, TrialServices, run_oracle_attempt};

use super::oracle_publication::OraclePublications;
use super::oracle_record::original_records;
use super::program_evidence::ProgramEvidenceFiles;
use super::{EligibilityCancellation, EligibilityInput, EligibilityKey, EligibilityTask};

#[allow(clippy::too_many_arguments)]
pub(super) async fn run(
    input: &EligibilityInput<'_>,
    selection_index: usize,
    task_id: String,
    key: &EligibilityKey,
    services: &TrialServices<'_>,
    cancellation: &EligibilityCancellation<'_>,
    directory: &File,
    directory_label: &Path,
    files: &mut ProgramEvidenceFiles,
) -> anyhow::Result<EligibilityTask> {
    let prepared = input
        .task
        .prepared_program()
        .ok_or_else(|| anyhow::anyhow!("original program bindings unavailable"))?;
    let trial = super::program_bundle::trial(input.task.manifest.ordinal);
    let execution = trial.execution_identity(0);
    anyhow::ensure!(
        services
            .execution
            .is_none_or(|original| original == &execution),
        "original Oracle execution identity differs"
    );
    let mut scoped = services.clone();
    if scoped.execution.is_none() {
        scoped.execution = Some(&execution);
    }
    let member = aiperf_core::fsio::artifact_file::create_private_directory_at(
        directory,
        &format!("member-{}", input.task.manifest.ordinal),
    )?;
    let plan = input
        .task
        .imported()
        .ok_or_else(|| anyhow::anyhow!("original Oracle source unavailable"))?
        .package
        .live_execution_plan()?;
    let plan_digest = crate::execution::task::timing::program::execution_plan_sha256(&plan);
    let mut publications = OraclePublications::create(
        &member,
        &directory_label.join(format!("member-{}", input.task.manifest.ordinal)),
        trial.clone(),
        &plan_digest,
        prepared.bindings(),
        &scoped,
        Some(cancellation.latch()),
    )?;
    let context = publications.program_context(&input.plans)?;
    let run = run_oracle_attempt(
        input.task,
        input.plans[0],
        &scoped,
        Some(cancellation.latch()),
        Some(context),
    )
    .await;
    publish_run(
        input,
        selection_index,
        task_id,
        key,
        cancellation,
        &publications,
        &run,
        files,
    )
}

#[allow(clippy::too_many_arguments)]
fn publish_run(
    input: &EligibilityInput<'_>,
    selection_index: usize,
    task_id: String,
    key: &EligibilityKey,
    cancellation: &EligibilityCancellation<'_>,
    publications: &OraclePublications<'_>,
    run: &OracleRun,
    files: &mut ProgramEvidenceFiles,
) -> anyhow::Result<EligibilityTask> {
    let (disposition, _) = publications.publish_returned_observations(run)?;
    let (parent, parent_reference, was_cancelled) =
        publications.publish_parent(run, cancellation.latch())?;
    let (_, records) = original_records(run)?;
    let observations = publications.describe_returned_observations(run)?;
    let is_complete = matches!(run, OracleRun::Program { result: Ok(_), .. })
        && !was_cancelled
        && !observations.iter().any(|record| {
            super::oracle_record::has_selection_failure(
                &record.verification,
                record.reference_solution,
                &record.secondary_stage_failures,
                &record.teardown_errors,
            )
        });
    publications.finish_journal(is_complete)?;
    let reference = publications.pack(
        key,
        selection_index,
        run,
        &parent_reference,
        was_cancelled,
        files,
    )?;
    // A run-level source can fire during synchronous evidence IO. Observe that
    // actual source again; an earlier qualified parent cannot admit a later row.
    anyhow::ensure!(
        cancellation.latch().source().is_some() == was_cancelled,
        "original Oracle cancellation changed during parent publication"
    );
    let last = records.last();
    Ok(EligibilityTask {
        task: task_id,
        ordinal: input.task.manifest.ordinal,
        image_id: last.and_then(|record| record.image_id.clone()),
        solve: last.and_then(|record| match record.reference_solution {
            Some(ReferenceSolutionRecord::Terminated { termination }) => Some(termination),
            _ => None,
        }),
        program: Some(reference),
        verdict: super::program_bundle::verdict(
            was_cancelled,
            &disposition,
            &observations,
            &parent,
        ),
        known_issue: None,
    })
}
