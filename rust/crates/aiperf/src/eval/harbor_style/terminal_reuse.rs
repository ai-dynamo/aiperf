// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The two retained package-terminal routes: early original-result re-emission
//! and a new verifier pass over retained evidence.
//!
//! Both classify the run directory under **exclusive plan custody** before they
//! read anything authoritative: [`terminal_owner`] acquires the run owner and
//! reads the recorded plan through the descriptor it holds, and the same owner
//! then governs input reads, closure validation, provider preparation, the
//! admission receipt and execution. A root replaced at the same pathname is
//! therefore never adopted.
//!
//! Re-emission ([`try_reemit`]) stays a **parent-side surface** route: it
//! publishes the recorded command's own completion, and its document carries
//! `original_result_reuse`, which the terminal's single-trial slot does not
//! admit. The verifier pass ([`regrade_retained_pass`]) runs in the
//! `--execute-eval-v2` child, which supplies its own held owner and cancellation
//! source and renders the pass document from the terminal's
//! `retained_verification_pass` slot.

use super::{
    EvalRunConfig, ResolvedShortcut, ShortcutFlags, terminal_request::TerminalRequestSource,
};
use aiperf_eval::capture::run_config::DatasetConfig;
use aiperf_eval::execution::task::source_identity::TaskSourceIdentity;
use aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock;
use aiperf_eval::model::wire::import::HarborDatasetSourceLimits;
use aiperf_eval::runs::run_plan::{
    classification::{PlanArtifactKind, classify_plan},
    ownership::DirectRunOwner,
    terminal::TerminalPlanV1,
    terminal_inputs::read_terminal_retained_context_with_limits,
};
use aiperf_eval::source::import::ImportedTask;
use anyhow::{Context, Result, bail, ensure};
use std::path::Path;

fn original_config(bytes: &[u8]) -> Result<EvalRunConfig> {
    serde_yaml::from_slice(bytes)
        .map_err(|_| anyhow::anyhow!("invalid original terminal authoring"))
}

fn original_limits(bytes: &[u8]) -> Result<HarborDatasetSourceLimits> {
    let config = original_config(bytes)?;
    match config.dataset {
        DatasetConfig::Harbor {
            max_source_bytes,
            max_source_entries,
            ..
        } => Ok(HarborDatasetSourceLimits {
            bytes: max_source_bytes,
            entries: max_source_entries,
        }),
        DatasetConfig::Local { .. } | DatasetConfig::Git { .. } => Ok(HarborDatasetSourceLimits {
            bytes: u64::MAX,
            entries: usize::MAX,
        }),
        _ => bail!("original terminal source kind is unavailable"),
    }
}

fn original_source(
    config: &EvalRunConfig,
    bytes: Option<&[u8]>,
    imported: &ImportedTask,
    ordinal: u32,
) -> Result<TaskSourceIdentity> {
    match &config.dataset {
        DatasetConfig::Harbor {
            tasks,
            selected_ordinals,
            ..
        } => {
            let lock = ExecutableDatasetLock::from_json_bytes(
                bytes.context("original executable lock is unrecorded")?,
            )?;
            match &lock {
                ExecutableDatasetLock::V1(lock) => {
                    let selection = match selected_ordinals {
                        Some(ordinals) => lock.select_ordinals(tasks, ordinals, None)?,
                        None => lock.select(tasks, None)?,
                    };
                    ensure!(
                        selection.ordinals() == [ordinal],
                        "original terminal selection is not its recorded singleton"
                    );
                    Ok(TaskSourceIdentity::from_v1(lock, &selection, ordinal)?)
                }
                ExecutableDatasetLock::V2(acquired) => {
                    lock.selection_identity_for(tasks)?;
                    ensure!(
                        acquired.selection().ordinals() == [ordinal],
                        "original terminal acquired selection is not its recorded singleton"
                    );
                    Ok(TaskSourceIdentity::from_v2(acquired, ordinal)?)
                }
            }
        }
        DatasetConfig::Local { .. } | DatasetConfig::Git { .. } => {
            ensure!(
                bytes.is_none(),
                "standalone original terminal source has a foreign executable lock"
            );
            Ok(TaskSourceIdentity::from_package(
                imported,
                imported.task.id.as_str(),
            ))
        }
        _ => bail!("original terminal source kind is unavailable"),
    }
}

fn match_shortcut(
    flags: &ShortcutFlags,
    request: &TerminalRequestSource,
    config: &EvalRunConfig,
    lock: Option<&[u8]>,
    authoring: &[u8],
) -> Result<()> {
    ensure!(
        flags.is_package_external(),
        "named terminal Agent selection changed; original execution was not retried"
    );
    ensure!(
        request.matches_shortcut(flags)?,
        "named terminal request sources differ from the recorded originals"
    );
    ensure!(
        flags.export.is_none(),
        "direct terminal export is not implemented; original execution was not retried"
    );
    let lock_json = lock.context("original shortcut executable lock is unrecorded")?;
    let lock = ExecutableDatasetLock::from_json_bytes(lock_json)?;
    match &lock {
        ExecutableDatasetLock::V2(input_lock) if flags.dataset_lock.is_some() => {
            ensure!(
                request.matches_lock_selection(flags)?,
                "original input-lock selection request is different or unrecorded"
            );
            // The recorded request binds filters; disclose fallback identity
            // without applying those filters again to the narrowed lock.
            super::warn_root_filter_fallback(input_lock.release());
        }
        _ => super::validate_persisted_v2_selection(flags, &lock)?,
    }
    let dataset = super::persisted_dataset_from_lock(flags, lock, lock_json.to_vec(), config)?;
    let DatasetConfig::Harbor { fetch, .. } = &config.dataset else {
        bail!("original shortcut has no Harbor authoring");
    };
    let ledger = config
        .sandbox
        .as_ref()
        .and_then(|sandbox| sandbox.image_ledger.as_deref())
        .context("original shortcut cache selector is unrecorded")?;
    let original_cache = ledger
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .context("original shortcut cache selector is invalid")?;
    let cache = flags
        .cache_dir
        .as_deref()
        .map(std::path::absolute)
        .transpose()?;
    let ResolvedShortcut::Native { yaml, .. } = super::synthesize_with_environment(
        flags,
        &dataset,
        cache.as_deref().unwrap_or(original_cache),
        Some(*fetch),
        // Reproduce the recorded offline image posture exactly; the
        // byte-equal authoring guard below admits only the original record.
        config
            .sandbox
            .as_ref()
            .and_then(|sandbox| sandbox.offline_images),
        ShortcutFlags::apply_authored_environment,
    )?
    else {
        bail!("named terminal request has a different Agent route");
    };
    ensure!(
        yaml.as_bytes() == authoring,
        "named terminal request differs from its original authoring"
    );
    Ok(())
}

/// Classifies under exclusive plan custody before either retained terminal consumer proceeds.
///
/// Custody precedes the first authoritative retained read: the owner is
/// acquired, and the plan is read through the descriptor it holds, before
/// anything classifies or consumes the run. Callers that must carry that same
/// owner into execution — the `--execute-eval-v2` child's retained routes —
/// take the owner from here rather than re-acquiring it.
pub(in crate::eval) fn terminal_owner(root: &Path) -> Result<Option<(DirectRunOwner, Vec<u8>)>> {
    let owner = DirectRunOwner::acquire(root)?;
    let bytes = owner.plan_bytes()?;
    // The classifier sees only bytes; this caller holds the path, so it names
    // the run directory a batched `eval resume runs/*` refusal belongs to.
    let kind = classify_plan(&bytes).with_context(|| root.display().to_string())?;
    if kind != PlanArtifactKind::Terminal {
        let missing = |error: &anyhow::Error| {
            error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|source| source.kind() == std::io::ErrorKind::NotFound)
        };
        match owner.read_terminal_association_bytes() {
            Ok(_) => bail!(
                "ordinary plan conflicts with protected terminal evidence; execution was not retried"
            ),
            Err(error) if missing(&error) => {}
            Err(error) => return Err(error),
        }
        match aiperf_core::fsio::artifact_file::open_regular_file_at(
            owner.directory()?,
            aiperf_eval::runs::run_plan::terminal_inputs::TERMINAL_INPUT_MANIFEST_FILE,
        ) {
            Ok(_) => bail!(
                "ordinary plan conflicts with original terminal archival evidence; execution was not retried"
            ),
            Err(error) if missing(&error) => {}
            Err(error) => return Err(error),
        }
        return Ok(None);
    }
    Ok(Some((owner, bytes)))
}

fn retained_inputs(
    owner: &DirectRunOwner,
    bytes: &[u8],
    requested: Option<&ShortcutFlags>,
) -> Result<(
    EvalRunConfig,
    ImportedTask,
    TaskSourceIdentity,
    TerminalRequestSource,
)> {
    let plan = TerminalPlanV1::from_slice(bytes)?;
    let retained =
        read_terminal_retained_context_with_limits(owner.directory()?, bytes, original_limits)?
            .context("original terminal input archive is unrecorded; execution was not retried")?;
    let request =
        TerminalRequestSource::from_slice(retained.request_source_json.as_deref().context(
            "original terminal request source is unrecorded; execution was not retried",
        )?)?;
    let mut config = original_config(&retained.config_yaml)?;
    request.apply_original_literals(&mut config);
    config.validate_terminal_product()?;
    if let Some(flags) = requested {
        match_shortcut(
            flags,
            &request,
            &config,
            retained.dataset_lock_json.as_deref(),
            &retained.config_yaml,
        )?;
    }
    let imported = retained
        .source
        .context("original terminal package is unrecorded; execution was not retried")?;
    let source = original_source(
        &config,
        retained.dataset_lock_json.as_deref(),
        &imported,
        plan.fields().source.ordinal,
    )?;
    Ok((config, imported, source, request))
}

/// One retained verifier pass's result: the document the route publishes and
/// the facts the terminal's outcome needs.
///
/// The document is returned rather than emitted because the pass runs in
/// the `--execute-eval-v2` child: public output rendering is the parent's
/// surface concern, and the child carries the document in the terminal's
/// `retained_verification_pass` slot instead of writing it to stdout itself.
pub(in crate::eval) struct RetainedVerificationPass {
    /// The pass's own output document, exactly as the route publishes it.
    pub(in crate::eval) document: serde_json::Value,
    /// The public disposition of the pass.
    pub(in crate::eval) exit_code: i32,
    /// The fresh nonzero logical verifier generation this pass ran.
    pub(in crate::eval) generation: u32,
    /// Whether the pass closed its resources.
    pub(in crate::eval) has_closed_resources: bool,
}

/// Runs one new verifier pass over retained evidence, under the caller's held
/// owner.
///
/// The caller supplies the owner because custody precedes the first
/// authoritative retained read and one held owner governs input reads, closure
/// validation, preparation, receipt, acknowledgement and execution: the child
/// acquires it once, advertises its receipt from it and carries it here, so no
/// step re-opens the pathname and no replacement can be adopted.
///
/// `cancellation` is the caller's own cancellation source. The pass observes it
/// cooperatively and the future runs to completion, so a signal that arrives
/// mid-pass still drains settlement, reaper cleanup and raw capture rather than
/// dropping the pass mid-flight.
///
/// # Errors
///
/// Refuses missing or foreign original evidence, a provider that differs from
/// the recorded runtime, an unrecorded Agent closure and any execution failure,
/// all before or instead of publishing a pass.
pub(in crate::eval) fn regrade_retained_pass(
    owner: &DirectRunOwner,
    bytes: &[u8],
    cancellation: &aiperf_core::clock::cancellation::RunCancellation,
    create_provider: impl FnOnce(&EvalRunConfig) -> Result<aiperf_eval::runs::trial::LocalProvider>,
) -> Result<RetainedVerificationPass> {
    use aiperf_eval::model::wire::trial::record::VerifyRecord;
    let (mut config, imported, source, request) = retained_inputs(owner, bytes, None)?;
    // Refuse missing/foreign original evidence before new dotenv or provider reads.
    aiperf_eval::runs::external_agent::product::association::closure::read_retained_terminal_agent_closure(
        &config, &imported, &source, owner, u64::MAX,
    )?.context("original closed Agent-stage evidence is unrecorded")?;
    request.load_verifier_inputs(&mut config)?;
    let provider = create_provider(&config)?;
    let completion = super::super::run::block_on_terminal(&provider, |clock| {
        aiperf_eval::runs::external_agent::product::association::execution::regrade_retained(
            &config,
            &imported,
            &source,
            owner,
            &provider,
            clock,
            cancellation,
        )
    })??;
    let exit_code = if completion.interrupted {
        130
    } else if !completion.has_closed_resources()
        || matches!(
            completion.verification,
            VerifyRecord::Failed(_) | VerifyRecord::NotRun {}
        )
    {
        3
    } else {
        0
    };
    let generation = completion.pass.generation.get();
    let has_closed_resources = completion.has_closed_resources();
    let document = serde_json::json!({
        "verification_pass": completion,
        "private_inputs": "fresh_verifier_inputs",
        "effective_private_input_equality": "unestablished",
        "agent_execution": "not_performed",
        "grading_inputs": "original_authenticated_declared_artifacts",
    });
    Ok(RetainedVerificationPass {
        document,
        exit_code,
        generation,
        has_closed_resources,
    })
}

/// Re-emits only a verified original command disposition, without private input reads.
pub(in crate::eval) fn try_reemit(
    root: &Path,
    requested: Option<&ShortcutFlags>,
) -> Result<Option<i32>> {
    let Some((owner, bytes)) = terminal_owner(root)? else {
        return Ok(None);
    };
    if let Some(flags) = requested {
        ensure!(
            !flags.prepare_only,
            "existing terminal job is immutable; prepare-only requires a fresh job name"
        );
    }
    let (config, imported, source, _) = retained_inputs(&owner, &bytes, requested)?;
    let readback =
        aiperf_eval::runs::external_agent::product::association::result::read_retained_terminal_result(
            &config,
            &imported,
            &source,
            &owner,
            u64::MAX,
        )?;
    let (environment, runtime, images) = super::super::run::terminal_summary_fields(
        &imported.package,
        &readback.association().policy,
        &readback.association().runtime,
        readback.prepared_image_entry(),
    )?;
    let qualification = serde_json::to_value(readback.qualification())?;
    let original = readback
        .into_original_result()
        .context("original terminal command completion is unrecorded; execution was not retried")?;
    let mut document =
        super::super::run::external_summary_document(&original.summary, environment)?;
    document["terminal_runtime"] = runtime;
    document["prepared_image_observations"] = images;
    if let Some(wall) = original.summary.external_wall_time_ns {
        document["external_wall_time_ns"] = wall.into();
    }
    document["original_result_reuse"] = serde_json::json!({
        "status":"original_completion", "private_inputs":"not_read_or_evaluated",
        "effective_private_input_equality":"unestablished", "acquisition":"not_performed",
        "provider_observation":"not_performed", "qualification":qualification,
    });
    Ok(Some(super::super::run::finish_terminal_summary(
        original, document,
    )?))
}
