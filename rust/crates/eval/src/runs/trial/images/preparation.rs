// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Image preparation with one immutable Agent observation per program transaction.

use super::*;

/// Builds and records one task's unmodified image for its decided `platform`.
pub async fn prepare_task_image(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    platform: &TaskPlatform,
    agent: Option<&ImageLedgerEntry>,
) -> Result<PreparedTaskImage, ImagePreparationError> {
    if task.original_step().ordinal() > 0 && agent.is_none() {
        return Err(failed("build")(
            "the original Agent preparation did not complete".into(),
        ));
    }
    let runtime = svc.image_runtime.as_deref().ok_or_else(|| {
        failed("build")("Docker image preparation is unavailable on this worker".into())
    })?;
    let (mut entry, mut available_kib) = if let Some(agent) = agent {
        if agent.lock_sha256 != task.manifest.lock_sha256
            || agent.normalized_package_digest != task.manifest.normalized_package_digest.as_str()
        {
            return Err(failed("build")(
                "Agent preparation belongs to another package".into(),
            ));
        }
        agent
            .prepared_image()
            .map_err(|error| failed("inspect")(error.to_string()))?
            .verify_on(runtime, (&platform.daemon.0, &platform.daemon.1))
            .map_err(preparation_failure)?;
        let storage = runtime
            .image_storage(IMAGE_INSPECTION_TIMEOUT, false)
            .map_err(preparation_failure)?;
        (agent.clone(), storage.available_bytes / 1024)
    } else {
        let built_image_id = {
            let _docker_op = crate::runs::trial::acquire_docker_op(svc).await;
            build_task_image_for(
                runtime,
                task,
                &task_image_tag(task),
                platform.emulation.as_ref(),
            )
        }
        .map_err(preparation_failure)
        .map_err(naming_missing_emulation(platform.emulation.as_ref()))?;
        let identity = runtime
            .inspect_local_image(&built_image_id, IMAGE_INSPECTION_TIMEOUT)
            .map_err(|error| failed("inspect")(error.to_string()))?;
        // Record the emulation the daemon applies to the image it actually has
        // (an override included), not merely the platform that was requested.
        let emulation = ImageEmulation::between(
            (identity.os(), identity.architecture()),
            (platform.daemon.0.as_str(), platform.daemon.1.as_str()),
        )
        .map_err(failed("inspect"))?;
        let built = runtime
            .inspect_image_facts(&built_image_id, IMAGE_INSPECTION_TIMEOUT)
            .map_err(|error| failed("inspect")(error.to_string()))?;

        let facts = in_environment(task, svc, &built_image_id)
            .await
            .map_err(failed("facts"))
            // The image now exists, so the observed emulation, not the request, names
            // the remedy (an override can differ from the decision).
            .map_err(naming_missing_emulation(emulation.as_ref()))?;

        let uv = uv_record(facts.uv);
        let manifest = &task.manifest;
        let entry = ImageLedgerEntry {
            agent_workdir: None,
            authored_step_ordinal: None,
            schema: IMAGE_LEDGER_SCHEMA.to_owned(),
            task: manifest.name.clone(),
            ordinal: manifest.ordinal,
            lock_sha256: manifest.lock_sha256.clone(),
            normalized_package_digest: manifest.normalized_package_digest.as_str().to_owned(),
            image_id: built_image_id.clone(),
            built_image_id,
            os: identity.os().to_owned(),
            architecture: identity.architecture().to_owned(),
            uv,
            built_size_bytes: built.size_bytes(),
            size_bytes: built.size_bytes(),
            emulation,
            verifier: None,
        };
        (entry, facts.available_kib)
    };
    let built_image_id = entry.image_id.clone();
    let mut verifier = None;
    if let Some(binding) = &task.verifier {
        let prepared = {
            let _docker_op = crate::runs::trial::acquire_docker_op(svc).await;
            crate::execution::task::image::prepare_verifier_image(runtime, task, &built_image_id)
        }
        .map_err(preparation_failure)?
        .ok_or_else(|| failed("build")("Separate verifier image is absent".into()))?;
        let image_id = prepared.image_id;
        let identity = runtime
            .inspect_local_image(&image_id, IMAGE_INSPECTION_TIMEOUT)
            .map_err(|error| failed("inspect")(error.to_string()))?;
        // These inspection facts remain the daemon's unqualified cache view.
        // Only the separately qualified observation can label selected execution.
        let emulation = match &prepared.image_selection {
            Some(selection) => Ok(ImageEmulation::selected(
                selection,
                (platform.daemon.0.as_str(), platform.daemon.1.as_str()),
            )
            .unwrap_or(Some(ImageEmulation::Unrecorded))),
            None => ImageEmulation::between(
                (identity.os(), identity.architecture()),
                (platform.daemon.0.as_str(), platform.daemon.1.as_str()),
            ),
        }
        .map_err(failed("inspect"))?;
        let built = runtime
            .inspect_image_facts(&image_id, IMAGE_INSPECTION_TIMEOUT)
            .map_err(|error| failed("inspect")(error.to_string()))?;
        if let Some(emulation) = &emulation {
            tracing::warn!(task = %task.manifest.name,
                emulation = %emulation.label(), disclosure = %emulation.disclosure(),
                "independent verifier image platform disclosure");
        }
        let facts = in_verifier_environment(
            task,
            svc,
            &image_id,
            &prepared.workdir,
            prepared.image_selection.as_ref(),
        )
        .await
        .map_err(failed("facts"))
        .map_err(naming_missing_emulation(emulation.as_ref()))?;
        available_kib = available_kib.min(facts.available_kib);
        verifier = Some(ledger::VerifierImageLedgerEntry {
            image_selection: prepared.image_selection.clone(),
            compose_cache_observation: prepared.compose_cache_observation,
            source_digest: binding.source_digest.clone(),
            workdir: prepared.workdir,
            built_image_id: image_id.clone(),
            image_id,
            os: identity.os().to_owned(),
            architecture: identity.architecture().to_owned(),
            uv: uv_record(facts.uv),
            built_size_bytes: built.size_bytes(),
            size_bytes: built.size_bytes(),
            emulation,
        });
    }
    bind_entry_to_step(&mut entry, task, runtime)?;
    entry.verifier = verifier;
    Ok(PreparedTaskImage {
        entry,
        available_kib,
        base_images: pool::base_images(task, runtime),
    })
}

/// Binds real prepared/reverified observations to the selected original ordinal.
pub(super) fn bind_entry_to_step(
    entry: &mut ImageLedgerEntry,
    task: &BoundHarborTask,
    runtime: &dyn crate::execution::contracts::execution::DockerRuntime,
) -> Result<(), ImagePreparationError> {
    entry.task = task.manifest.name.clone();
    entry.ordinal = task.manifest.ordinal;
    entry.authored_step_ordinal =
        crate::execution::task::selection::prepared_image_step_ordinal(task);
    if entry.authored_step_ordinal.is_some() {
        entry.schema = ledger::PROGRAM_IMAGE_LEDGER_SCHEMA.into();
        if entry.agent_workdir.is_none() {
            entry.agent_workdir = Some(if task.image_workdir_pending {
                crate::execution::task::image::workdir::inspect(runtime, &entry.image_id)
                    .map_err(preparation_failure)?
            } else {
                task.manifest.workdir.clone()
            });
        }
    }
    Ok(())
}

fn preparation_failure(error: EvalExecutionError) -> ImagePreparationError {
    // The classified build failure carries bounded redacted provider evidence
    // that `Display` deliberately omits. Extract it before converting to the
    // content-free reason so the eager image pool can persist it privately;
    // discarding it here would lose that evidence.
    let diagnostic =
        crate::runs::trial::provision_diagnostic::classified_task_private_diagnostic(&error);
    let mut failure = failed("build")(error.to_string());
    failure.diagnostic = diagnostic;
    if let EvalExecutionError::RegistryRateLimited {
        retry_after_seconds,
    } = error
    {
        failure.is_registry_rate_limited = true;
        failure.retry_after_seconds = retry_after_seconds;
    }
    failure
}

fn uv_record(uv: Option<(String, Option<String>)>) -> UvRecord {
    match uv {
        Some((path, version)) => UvRecord {
            is_proven: version
                .as_deref()
                .is_some_and(|version| PROVEN_UV_VERSIONS.contains(&version)),
            version,
            path: Some(path),
        },
        None => UvRecord {
            version: None,
            path: None,
            is_proven: true,
        },
    }
}

/// Probe the verifier's own baseline and eligible captured root startup contents.
/// Private bundled build contexts are never uploaded into the running image.
async fn in_verifier_environment(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    image_id: &str,
    workdir: &str,
    selection: Option<&crate::execution::contracts::execution::DockerImageSelection>,
) -> Result<facts::ImageFactsReport, String> {
    let environment = task
        .verifier_readiness()
        .ok_or("independent verifier environment is absent")?;
    let mut spec = crate::runs::trial::environment_spec(task, image_id, PREPARATION_NETWORK);
    spec.workdir = workdir.to_owned();
    if let Some(selection) = selection {
        selection
            .validate()
            .map_err(|_| "invalid verifier image selection")?;
        if selection.image_id() != image_id {
            return Err("verifier selection image differs".into());
        }
        spec.image_platform = Some(selection.platform_argument().to_owned());
    }
    spec.user = environment.user().map(str::to_owned);
    spec.environment = environment
        .env()
        .iter()
        .filter_map(|(name, value)| {
            value
                .literal()
                .map(|value| (name.clone(), value.to_owned()))
        })
        .collect();
    spec.accelerators = environment.accelerators.clone();
    spec.cpus = environment
        .resources()
        .and_then(|resources| resources.cpus());
    spec.memory_bytes = environment
        .resources()
        .and_then(|resources| resources.memory_mb())
        .map(|mb| mb.saturating_mul(1024 * 1024));
    let key = crate::execution::task::harbor::VerifyStage::enter();
    let source_install = task
        .verifier
        .as_ref()
        .and_then(|verifier| verifier.prebuilt_environment_install(&key, image_id));
    let opened = crate::runs::trial::open_task(
        svc,
        &spec,
        TaskRole::Verifier,
        None,
        source_install.as_ref(),
    )
    .await
    .map_err(|error| error.to_string())?;
    let result = match opened
        .task
        .retain_diagnostic_redactions(task.output_redactions(true))
    {
        Ok(()) => run_facts(&opened.task, svc).await,
        Err(error) => Err(error.to_string()),
    };
    opened
        .guard
        .close()
        .await
        .map_err(|error| error.to_string())?;
    result
}

/// Runs the facts probe against a fresh no-network container from `image_id`,
/// then closes its exact guard (a failed close is logged; the worker reaper
/// retains custody).
async fn in_environment(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    image_id: &str,
) -> Result<facts::ImageFactsReport, String> {
    let mut spec = crate::runs::trial::environment_spec(task, image_id, PREPARATION_NETWORK);
    spec.accelerators = task
        .agent_readiness()
        .map(|environment| environment.accelerators.clone())
        .unwrap_or_default();
    // This probe opens the root prepared image, not a private verifier image.
    let source_install = task.root_prebuilt_environment_install(image_id);
    if task.image_workdir_pending {
        let runtime = svc
            .image_runtime
            .as_deref()
            .ok_or_else(|| "Docker image inspection is unavailable on this worker".to_owned())?;
        spec.workdir = crate::execution::task::image::workdir::inspect(runtime, image_id)
            .map_err(|error| error.to_string())?;
    }
    let opened = crate::runs::trial::open_task(
        svc,
        &spec,
        TaskRole::Verifier,
        None,
        source_install.as_ref(),
    )
    .await
    .map_err(|error| error.to_string())?;
    let result = match opened
        .task
        .retain_diagnostic_redactions(task.output_redactions(false))
    {
        Ok(()) => run_facts(&opened.task, svc).await,
        Err(error) => Err(error.to_string()),
    };
    if let Err(error) = opened.guard.close().await {
        tracing::warn!(%error,"preparation task close failed");
    }
    result
}

async fn run_facts(
    task: &TaskRuntime,
    svc: &TrialServices<'_>,
) -> Result<facts::ImageFactsReport, String> {
    let deadline = Deadline::from_timeout(svc.clock.clone(), PROBE_TIMEOUT);
    let context = task
        .resolve_user("0", &deadline)
        .await
        .map_err(|e| e.to_string())?;
    let output = crate::runs::trial::commands::harness_exec_bounded(
        task,
        &context,
        facts::FACTS_SCRIPT,
        svc.clock,
        PROBE_TIMEOUT,
    )
    .await?;
    if output.exit_code() != 0 {
        return Err(format!(
            "the image facts probe exited {}",
            output.exit_code()
        ));
    }
    facts::parse_facts(&String::from_utf8_lossy(output.stdout()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The eager image pool is a real consumer of this adapter. Without the
    /// carrier, `error.to_string()` keeps only the content-free reason and the
    /// classified build evidence is dropped here, so no private artifact could
    /// ever hold it.
    #[test]
    fn the_eager_image_consumer_carries_the_classified_build_diagnostic() {
        let error = crate::execution::task_image::classify_docker_build_failure(
            EvalExecutionError::ProcessFailure(
                "Dockerfile line 7 failed\nAuthorization: Bearer PRIVATE-CANARY".into(),
            ),
        );
        let failure = preparation_failure(error);
        let diagnostic = failure
            .diagnostic
            .as_ref()
            .expect("the classified diagnostic crosses the adapter");
        assert!(diagnostic.as_str().contains("Dockerfile line 7 failed"));
        // Entering through the production classifier proves its redaction is
        // observable here; the carrier itself deliberately does not redact.
        assert!(!diagnostic.as_str().contains("PRIVATE-CANARY"));
        // The public surfaces stay content-free.
        assert!(!failure.reason.contains("Dockerfile line 7 failed"));
        assert!(!failure.to_string().contains("Dockerfile line 7 failed"));
        assert!(!format!("{failure:?}").contains("Dockerfile line 7 failed"));
        assert!(!format!("{failure:?}").contains("PRIVATE-CANARY"));
        // The outcome carries the same evidence in-process but never serializes
        // it, and exposes no file name until the private write lands.
        let outcome = TaskImageOutcome::Failed {
            task: "alpha".into(),
            stage: failure.stage.into(),
            reason: failure.reason,
            diagnostic_file: None,
            diagnostic: failure.diagnostic,
        };
        let json = serde_json::to_string(&outcome).expect("serialize the outcome");
        assert!(!json.contains("Dockerfile line 7 failed"), "{json}");
        assert!(!json.contains("PRIVATE-CANARY"), "{json}");
        assert!(!json.contains("diagnostic_file"), "{json}");
        assert!(!format!("{outcome:?}").contains("Dockerfile line 7 failed"));
    }

    #[test]
    fn an_unclassified_failure_carries_no_diagnostic() {
        let failure = preparation_failure(EvalExecutionError::ProcessFailure("raw".into()));
        assert!(failure.diagnostic.is_none());
        assert!(failure.reason.contains("raw"), "{}", failure.reason);
    }
}
