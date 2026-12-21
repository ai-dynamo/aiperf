// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A Harbor trial's run-directory records, shared by the single-trial
//! drivers and the suite worker: the plan's dataset block and sandbox
//! fidelity labels, the `trial.json` lifecycle
//! fields, and the Sensitive patch and verifier evidence.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::execution::task::harbor::BoundHarborTask;
use crate::execution::task::image::{PreparedImage, TaskImage};
use aiperf_core::fsio::artifact_file::write_create_new;

use crate::model::wire::policy::TrialNetworks;
use crate::runs::trial::TrialRecord;
use crate::runs::trial::run_config::{DatasetConfig, EvalRunConfig, SandboxConfig};

/// The plan's dataset block for a Harbor run: the lock and member
/// identities, the agent's definition digest (a native preset's, or an
/// external agent's argv digest), the image ledger digest (when the member
/// runs a prepared ledger image) and the fidelity labels that enter
/// comparability.
pub fn harbor_plan_dataset(
    lock: &Path,
    task: &BoundHarborTask,
    sandbox: &SandboxConfig,
    networks: TrialNetworks,
    agent_definition_digest: &str,
    image_ledger_sha256: Option<&str>,
) -> Value {
    let manifest = &task.manifest;
    let mut plan = serde_json::json!({
        "kind": "harbor",
        "lock": lock,
        "lock_sha256": manifest.lock_sha256,
        "selection_sha256": manifest.selection_sha256,
        "task": manifest.name,
        "ordinal": manifest.ordinal,
        "harbor_sha256": manifest.harbor_sha256,
        "source_digest": manifest.source_digest.as_str(),
        "normalized_package_digest": manifest.normalized_package_digest.as_str(),
        "agent_definition_digest": agent_definition_digest,
        "image_ledger_sha256": image_ledger_sha256,
        "sandbox": sandbox_labels(sandbox, networks),
    });
    record_image_disclosures(&mut plan, task, sandbox);
    plan
}

/// Records agent and verifier state independently. An omitted native/root
/// selection keeps its bytes; a qualified unknown verifier records UNRECORDED.
/// A lazily built image carries the suite-start daemon observation bound to
/// the task (the eager pool's ledger row carries it for prepared images).
fn record_image_disclosures(plan: &mut Value, task: &BoundHarborTask, sandbox: &SandboxConfig) {
    let emulation = match &task.image {
        TaskImage::Prepared(PreparedImage { emulation, .. }) => emulation.clone(),
        TaskImage::Build => task.plan_image_emulation().cloned(),
        TaskImage::Registry(_) => None,
    };
    if let Some(emulation) = emulation {
        plan["sandbox"]["emulation"] = serde_json::json!(emulation);
    }
    if let Some(emulation) = crate::execution::task::image::verifier_emulation(task, sandbox) {
        plan["sandbox"]["verifier_emulation"] = serde_json::json!(emulation);
    }
    if let Some(observation) = task
        .verifier
        .as_ref()
        .and_then(|verifier| verifier.image.as_ref())
        .and_then(|image| image.compose_cache_observation)
    {
        plan["sandbox"]["verifier_compose_cache_observation"] = serde_json::json!(observation);
    }
}

/// Source/package identities for a bound task, without inventing a Harbor lock.
///
/// # Panics
///
/// Panics unless `dataset` is a bound-package dataset (Local, Git or Harbor).
/// Its in-crate callers, `run_task` and `run_external_task`, return an error
/// for Instruction and Openlab datasets before planning.
#[expect(
    clippy::unreachable,
    reason = "precondition: callers pass a Local, Git or Harbor dataset; run_task and run_external_task refuse Instruction and Openlab first"
)]
pub fn task_plan_dataset(
    dataset: &DatasetConfig,
    task: &BoundHarborTask,
    sandbox: &SandboxConfig,
    networks: TrialNetworks,
    agent_definition_digest: &str,
    image_ledger_sha256: Option<&str>,
) -> Value {
    if let DatasetConfig::Harbor {
        lock, visibility, ..
    } = dataset
    {
        let mut plan = harbor_plan_dataset(
            lock,
            task,
            sandbox,
            networks,
            agent_definition_digest,
            image_ledger_sha256,
        );
        if *visibility == crate::runs::trial::run_config::DatasetVisibility::Public {
            plan["visibility"] = serde_json::json!(visibility);
        }
        return plan;
    }
    let source = match dataset {
        DatasetConfig::Local { path } => serde_json::json!({ "kind": "local", "path": path }),
        DatasetConfig::Git {
            repository,
            revision,
            path,
        } => serde_json::json!({
            "kind": "git", "repository": repository, "revision": revision, "path": path,
        }),
        _ => unreachable!("run_task and run_external_task refuse Instruction and Openlab datasets"),
    };
    let mut source = source;
    source["task"] = Value::from(task.manifest.name.clone());
    source["source_digest"] = Value::from(task.manifest.source_digest.as_str());
    source["normalized_package_digest"] =
        Value::from(task.manifest.normalized_package_digest.as_str());
    source["agent_definition_digest"] = Value::from(agent_definition_digest);
    source["sandbox"] = sandbox_labels(sandbox, networks);
    source["sandbox"]["image_override"] = sandbox.image.clone().map_or(Value::Null, Value::from);
    source["sandbox"]["workdir"] = Value::from(task.manifest.workdir.clone());
    source["sandbox"]["backend"] = Value::from(match sandbox.backend {
        crate::runs::trial::run_config::SandboxBackend::Kubernetes => "kubernetes",
        _ => "docker",
    });
    source["sandbox"]["image_provenance"] = Value::from(if sandbox.image.is_some() {
        "operator_override_unproven"
    } else {
        "built_unproven"
    });
    record_image_disclosures(&mut source, task, sandbox);
    source
}

/// The fidelity labels every Harbor trial carries: the verify mode, the
/// verifier egress (with whether its claim is enforced), the phases' actual
/// container networks (Harbor's policy names).
pub fn sandbox_labels(sandbox: &SandboxConfig, networks: TrialNetworks) -> Value {
    serde_json::json!({
        "verify": sandbox.verify.label(),
        "verifier_egress": sandbox.verifier_egress.label(),
        "verifier_network": networks.verifier.label(),
        "egress_assertion": match sandbox.verifier_egress {
            crate::model::wire::policy::VerifierEgress::OfflinePrewarmed => "operator_asserted_unverified",
            _ => "enforced",
        },
        "agent_network": networks.agent.label(),
    })
}

/// New-schema task execution identity; a plan that omits it is not inferred.
pub fn task_runtime_plan(
    config: &EvalRunConfig,
    budgets: &crate::model::wire::budget::ResolvedBudgets,
) -> Option<Value> {
    if config.schema != crate::runs::trial::run_config::EVAL_SCHEMA_V2_ID {
        return None;
    }
    let (backend, startup) = match config.sandbox.as_ref().map(|sandbox| sandbox.backend) {
        Some(crate::runs::trial::run_config::SandboxBackend::Kubernetes) => (
            "kubernetes",
            crate::model::wire::task::runtime::TaskStartupDisclosure::kubernetes(),
        ),
        _ => (
            "docker",
            crate::model::wire::task::runtime::TaskStartupDisclosure::docker(),
        ),
    };
    Some(serde_json::json!({
        "backend": backend,
        "helper_protocol_version": crate::model::wire::task::protocol::VERSION,
        "budgets": budgets,
        "startup": startup,
    }))
}

/// The Harbor trial's `trial.json` fields beside the agent outcome.
pub fn harbor_trial_fields(
    sandbox: &SandboxConfig,
    networks: TrialNetworks,
    record: &TrialRecord,
    leaked_environments: u64,
) -> serde_json::Result<serde_json::Map<String, Value>> {
    let mut fields = serde_json::Map::new();
    if let Some(termination) = &record.reference_solution {
        fields.insert(
            "reference_solution".to_owned(),
            serde_json::to_value(termination)?,
        );
    }
    if let Some(failure) = &record.agent_failure {
        fields.insert("agent_failure".to_owned(), serde_json::to_value(failure)?);
    }
    if !record.secondary_stage_failures.is_empty() {
        fields.insert(
            "secondary_stage_failures".to_owned(),
            serde_json::to_value(&record.secondary_stage_failures)?,
        );
    }
    if let Some(setup) = &record.external_terminal {
        fields.insert("external_terminal".to_owned(), serde_json::to_value(setup)?);
    }

    if let Some(setup) = &record.provider_setup {
        fields.insert(
            "provider_setup".to_owned(),
            serde_json::to_value(setup).unwrap_or(Value::Null),
        );
    }
    if !record.artifact_transfer.is_empty() {
        fields.insert(
            "artifact_transfer".into(),
            serde_json::to_value(&record.artifact_transfer).unwrap_or(Value::Null),
        );
    }
    let mut labels = sandbox_labels(sandbox, networks);
    // The provision-time observation of the image's daemon relation, under the
    // same field name the plan's dataset block records it.
    if let Some(emulation) = &record.image_emulation {
        labels["emulation"] = serde_json::json!(emulation);
    }
    fields.insert("sandbox".to_owned(), labels);
    fields.insert(
        "image_id".to_owned(),
        record.image_id.clone().map_or(Value::Null, Value::String),
    );
    if let Some(image) = &record.selected_verifier_image_id {
        fields.insert(
            "selected_verifier_image_id".into(),
            Value::from(image.clone()),
        );
    }
    if let Some(image) = &record.verifier_image_id {
        fields.insert("verifier_image_id".into(), Value::from(image.clone()));
    }
    if let Some(authority) = record.verification_authority {
        fields.insert(
            "verification_authority".into(),
            Value::from(authority.label()),
        );
    }
    if let Some(commit) = &record.base_commit {
        fields.insert("base_commit".into(), Value::from(commit.clone()));
    }
    if let Some(tree) = &record.base_tree {
        fields.insert("base_tree".into(), Value::from(tree.clone()));
    }
    if let Some(patch) = &record.patch {
        fields.insert(
            "patch".into(),
            serde_json::json!({
                "path": "patch.diff",
                "bytes": patch.bytes.len(),
                "sha256": patch.sha256,
            }),
        );
    }
    fields.insert(
        "verification".to_owned(),
        serde_json::to_value(&record.verification).unwrap_or(Value::Null),
    );
    fields.insert(
        "reward".to_owned(),
        record.reward().map_or(Value::Null, Value::from),
    );
    fields.insert(
        "teardown_errors".to_owned(),
        Value::from(record.teardown_errors.clone()),
    );
    fields.insert(
        "leaked_environments".to_owned(),
        Value::from(leaked_environments),
    );
    Ok(fields)
}

/// Internal composition layout, never a serialized option or a user-facing knob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HarborArtifactLayout {
    /// Original trial: patch/artifacts at root, transcripts under verifier/.
    Trial,
    /// Verification generation: transcripts at root, verifier-authored files only.
    VerificationGeneration,
}

/// Writes Sensitive evidence through the one private artifact owner.
/// Verification generations cannot create a new Agent capture or original tree.
pub fn write_harbor_trial_artifacts(
    directory: &Path,
    record: &TrialRecord,
    layout: HarborArtifactLayout,
) -> Result<Vec<Value>> {
    if layout == HarborArtifactLayout::Trial
        && let Some(patch) = &record.patch
    {
        write_create_new(&directory.join("patch.diff"), &patch.bytes)?;
    }
    if let Some((stdout, stderr)) = &record.verifier_output {
        let verifier = match layout {
            HarborArtifactLayout::Trial => {
                let verifier = directory.join("verifier");
                fs::create_dir(&verifier)
                    .with_context(|| format!("creating {}", verifier.display()))?;
                verifier
            }
            HarborArtifactLayout::VerificationGeneration => directory.to_owned(),
        };
        write_create_new(&verifier.join("stdout.txt"), stdout)?;
        write_create_new(&verifier.join("stderr.txt"), stderr)?;
    }
    let mut annotations = if layout == HarborArtifactLayout::Trial {
        crate::runs::trial::artifact::tree::write_declared_artifacts(directory, &record.artifacts)?
    } else {
        Vec::new()
    };
    if let Some(artifact) = &record.verifier_artifact {
        crate::runs::trial::artifact::tree::write_verifier_artifact(directory, artifact)?;
        if layout == HarborArtifactLayout::VerificationGeneration {
            annotations.push(serde_json::json!({
                "kind": "verifier_files", "manifest": "verifier-files.json", "trust": "untrusted",
            }));
        }
    }
    Ok(annotations)
}

/// Writes private Harbor evidence beneath held custody without reopening the descriptive label.
pub fn write_harbor_trial_artifacts_at(
    directory: &std::fs::File,
    label: &Path,
    record: &TrialRecord,
    layout: HarborArtifactLayout,
) -> Result<Vec<Value>> {
    #[cfg(not(unix))]
    {
        let _ = (directory, label, record, layout);
        anyhow::bail!("descriptor-relative Harbor output is unavailable");
    }
    #[cfg(unix)]
    {
        if layout == HarborArtifactLayout::Trial
            && let Some(patch) = &record.patch
        {
            aiperf_core::fsio::artifact_file::write_create_new_at(
                directory,
                "patch.diff",
                &patch.bytes,
            )?;
        }
        if let Some((stdout, stderr)) = &record.verifier_output {
            let verifier = match layout {
                HarborArtifactLayout::Trial => {
                    aiperf_core::fsio::artifact_file::create_private_directory_at(
                        directory, "verifier",
                    )?
                }
                HarborArtifactLayout::VerificationGeneration => directory.try_clone()?,
            };
            aiperf_core::fsio::artifact_file::write_create_new_at(&verifier, "stdout.txt", stdout)?;
            aiperf_core::fsio::artifact_file::write_create_new_at(&verifier, "stderr.txt", stderr)?;
        }
        let mut annotations = if layout == HarborArtifactLayout::Trial {
            crate::runs::trial::artifact::tree::write_declared_artifacts_at(
                directory,
                label,
                &record.artifacts,
            )?
        } else {
            Vec::new()
        };
        if let Some(artifact) = &record.verifier_artifact {
            crate::runs::trial::artifact::tree::write_verifier_artifact_at(
                directory, label, artifact,
            )?;
            if layout == HarborArtifactLayout::VerificationGeneration {
                annotations.push(serde_json::json!({
                "kind": "verifier_files", "manifest": "verifier-files.json", "trust": "untrusted",
            }));
            }
        }
        Ok(annotations)
    }
}
