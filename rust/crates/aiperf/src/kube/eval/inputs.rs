// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit input publication. Ordinary eval submit never enters this module.

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

use aiperf_eval::capture::run_config::{DatasetConfig, EvalRunConfig, SandboxBackend};
use aiperf_eval::execution::task::harbor::BoundHarborTask;
use aiperf_eval::execution::task::image::registry::{
    PreparedRegistryImages, attach_registry_images,
};
use aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock;
use aiperf_eval::model::wire::import::HarborDatasetSourceLimits;
use aiperf_eval::model::wire::input::EvalInput;
use aiperf_eval::source::import::NativeSourceAcquirer;
use aiperf_eval::source::inputs::oci::InputArtifactMetadata;
use aiperf_eval::source::inputs::{CaptureRequest, CaptureSources, capture, write_archive};
use anyhow::{Context as _, Result, ensure};
use clap::{Args, Subcommand};
use sha2::{Digest as _, Sha256};

#[derive(Args)]
pub(super) struct Inputs {
    #[command(subcommand)]
    command: InputCommand,
}

#[derive(Subcommand)]
enum InputCommand {
    /// Explicitly authorize complete input corpus/config publication to one OCI repository.
    Publish(Publish),
}

#[derive(Args)]
struct Publish {
    /// Exact eval authoring document; credential values are never resolved or captured.
    #[arg(long)]
    config: PathBuf,
    /// Original executable Harbor lock: full V1 release or immutable V2 acquired selection.
    #[arg(long)]
    lock: PathBuf,
    /// Strict verified registry-backed task image metadata.
    #[arg(long)]
    prepared_images: PathBuf,
    /// Registry host/repository without tag, digest, userinfo, or scheme.
    #[arg(long)]
    repository: String,
    /// Explicit Docker auths/imagePullSecret JSON file; no ambient credential discovery.
    #[arg(long)]
    registry_credentials: Option<PathBuf>,
    /// Explicit credential-bearing token-service origin (repeatable).
    #[arg(long, requires = "registry_credentials")]
    token_origin: Vec<String>,
    /// Explicit additional PEM CA roots; TLS verification is never disabled.
    #[arg(long)]
    registry_ca: Option<PathBuf>,
    /// Show selected scope and immutable identities without uploading or reading credentials.
    #[arg(long)]
    dry_run: bool,
}

struct PreparedPublication {
    args: Publish,
    registry: String,
    archive: std::fs::File,
    receipt: aiperf_eval::source::inputs::ArchiveReceipt,
    format: aiperf_eval::source::inputs::InputFormat,
    reference: EvalInput,
    scope: serde_json::Value,
}

fn validate_selected_image_bindings(
    tasks: &[BoundHarborTask],
    metadata: &PreparedRegistryImages,
) -> Result<()> {
    let mut bindings = tasks
        .iter()
        .cloned()
        .map(BoundHarborTask::into_program_bindings)
        .collect::<std::result::Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    attach_registry_images(&mut bindings, metadata)?;
    Ok(())
}

fn prepare(args: Publish) -> Result<PreparedPublication> {
    aiperf_eval::model::wire::image::validate_repository(&args.repository)?;
    let (registry, _) = args
        .repository
        .split_once('/')
        .context("input repository requires an explicit registry host")?;
    let registry = registry.to_owned();
    let config_bytes = super::read_bounded(&args.config, 4 << 20)?;
    let config: EvalRunConfig = serde_yaml::from_slice(&config_bytes)
        .map_err(|_| anyhow::anyhow!("invalid strict eval authoring document for publication"))?;
    config
        .validate()
        .map_err(|_| anyhow::anyhow!("invalid eval authoring semantics for publication"))?;
    ensure!(
        config
            .sandbox
            .as_ref()
            .is_some_and(|sandbox| sandbox.backend == SandboxBackend::Kubernetes),
        "detached input publication requires explicit Kubernetes task placement"
    );
    let DatasetConfig::Harbor {
        repositories,
        max_source_bytes,
        max_source_entries,
        tasks: names,
        selected_ordinals,
        fetch,
        ..
    } = &config.dataset
    else {
        anyhow::bail!(
            "detached eval input publication requires a complete executable Harbor dataset lock"
        );
    };
    let source_limits = HarborDatasetSourceLimits {
        bytes: *max_source_bytes,
        entries: *max_source_entries,
    };
    let base = args
        .config
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    let repositories: HashMap<String, String> = repositories
        .iter()
        .map(|(url, path)| {
            std::path::absolute(base.join(path))
                .map(|path| (url.clone(), path.to_string_lossy().into_owned()))
        })
        .collect::<std::io::Result<_>>()?;
    let lock = super::read_bounded(&args.lock, u64::MAX)?;
    let executable_lock = ExecutableDatasetLock::from_json_bytes(&lock)?;
    let selection = match &executable_lock {
        ExecutableDatasetLock::V1(lock) => Some(match selected_ordinals {
            Some(ordinals) => lock.select_ordinals(names, ordinals, None)?,
            None => lock.select(names, None)?,
        }),
        ExecutableDatasetLock::V2(lock) => {
            executable_lock.selection_identity_for(names)?;
            ensure!(
                selected_ordinals
                    .as_ref()
                    .is_none_or(|ordinals| ordinals.as_slice() == lock.selection().ordinals()),
                "V2 configured ordinals differ from immutable acquired selection"
            );
            None
        }
    };
    let mappings = repositories
        .iter()
        .map(|(url, path)| format!("{url}={path}"))
        .collect::<Vec<_>>();
    let images = super::read_bounded(&args.prepared_images, u64::MAX)?;
    let metadata = PreparedRegistryImages::from_slice(&images)?;
    let sandbox = config
        .sandbox
        .as_ref()
        .context("input sandbox is required")?;
    let overlay_paths = sandbox
        .extra_docker_compose
        .iter()
        .map(|path| base.join(path))
        .collect::<Vec<_>>();
    let overlays =
        aiperf_eval::source::inputs::capture_compose_overlays(&overlay_paths, source_limits)?;
    let inputs = match &executable_lock {
        ExecutableDatasetLock::V1(metadata) => {
            let repositories =
                aiperf_eval::source::acquire_repositories(metadata.metadata(), &mappings, *fetch)?;
            capture(CaptureRequest {
                config: &config_bytes,
                lock: &lock,
                prepared_images: &images,
                compose_overlays: &overlays,
                source_limits,
                sources: CaptureSources::FullRelease {
                    repositories: &repositories.mappings,
                    acquirer: &NativeSourceAcquirer,
                },
            })?
        }
        #[cfg(not(unix))]
        ExecutableDatasetLock::V2(_) => anyhow::bail!(
            "V2 eval input publication requires Unix (Linux or macOS) no-follow source custody"
        ),
        #[cfg(unix)]
        ExecutableDatasetLock::V2(selected) => {
            use aiperf_eval::model::wire::dataset::DatasetTaskSource;

            let overrides = aiperf_eval::source::repository_mappings(
                &mappings,
                selected
                    .release()
                    .members()
                    .iter()
                    .filter_map(|member| match &member.source {
                        DatasetTaskSource::Git { url, .. } => Some(url.as_str()),
                        _ => None,
                    }),
            )?;
            let mut options = aiperf_eval::source::cache::CacheOptions::from_env()?;
            options.offline = !*fetch;
            options.allow_full_tree = true;
            let hub = crate::eval::hub::client_for(selected.release(), options.offline)?;
            let prepared = aiperf_eval::source::selected::reacquire(
                &hub,
                selected,
                &options,
                source_limits,
                &overrides,
                None,
            )?;
            let sources = prepared
                .lock
                .acquired()
                .iter()
                .zip(&prepared.sources)
                .map(|(member, source)| (member.ordinal, source))
                .collect();
            let files = selected
                .release()
                .files()
                .iter()
                .map(|file| {
                    prepared
                        .files
                        .get(&file.path)
                        .map(|bytes| (file, bytes.as_slice()))
                        .context("captured dataset file missing")
                })
                .collect::<Result<Vec<_>>>()?;
            capture(CaptureRequest {
                config: &config_bytes,
                lock: &lock,
                prepared_images: &images,
                compose_overlays: &overlays,
                source_limits,
                sources: CaptureSources::AcquiredSelection {
                    sources: &sources,
                    files: &files,
                },
            })?
        }
    };
    // Validate selected task/image source bindings through the same foreground
    // owners before disclosing the full corpus. Whole-lock capture came first.
    let acquired = inputs.reacquire(source_limits)?;
    let ordinals = match (&executable_lock, &selection) {
        (ExecutableDatasetLock::V1(_), Some(selection)) => selection.ordinals(),
        (ExecutableDatasetLock::V2(lock), None) => lock.selection().ordinals(),
        _ => anyhow::bail!("input selection schema mismatch"),
    };
    let tasks = ordinals
        .iter()
        .map(|ordinal| {
            let task = acquired
                .get(ordinal)
                .context("input source ordinal missing")?;
            let identity = match (&executable_lock, &selection) {
                (ExecutableDatasetLock::V1(lock), Some(selection)) => {
                    aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_v1(
                        lock, selection, *ordinal,
                    )?
                }
                (ExecutableDatasetLock::V2(lock), None) => {
                    aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_v2(
                        lock, *ordinal,
                    )?
                }
                _ => anyhow::bail!("input selection schema mismatch"),
            };
            let source = aiperf_eval::execution::task::harbor::OriginalHarborTask::materialize(
                task.clone(),
            )?;
            let mut task = source.bind_step(identity, 0, None)?;
            task.configure_compose(sandbox, overlays.clone())?;
            Ok(task)
        })
        .collect::<Result<Vec<_>>>()?;
    validate_selected_image_bindings(&tasks, &metadata)?;
    let mut archive = tempfile::tempfile().context("create private input publication staging")?;
    let receipt = write_archive(&inputs, &mut archive)?;
    let manifest = InputArtifactMetadata::from_archive(inputs.format(), &receipt)?;
    let reference = EvalInput {
        repository: args.repository.clone(),
        manifest_digest: manifest.manifest_digest(),
        input_manifest_sha256: receipt.input_manifest_sha256.clone(),
        max_compressed_bytes: receipt.compressed_bytes,
        max_expanded_bytes: receipt.expanded_bytes,
        max_entries: receipt.entries,
    };
    reference.validate()?;
    let scope = serde_json::json!({"configSha256": format!("{:x}", Sha256::digest(&config_bytes)),
    "preparedImagesSha256": format!("{:x}", Sha256::digest(&images)),
    "lockSha256": inputs.lock().digest_sha256(), "sourceCount": inputs.manifest().sources().len(),
    "selectedTaskCount": tasks.len(), "composeOverlayCount": overlays.len(), "archive": receipt, "input": reference,
    "datasetFileCount": inputs.dataset_files().len(),
    "scope": match inputs.format() {
        aiperf_eval::source::inputs::InputFormat::V1 => "complete original authoring, ordered extra Compose overlays, full executable lock, prepared image metadata and every original ordinal source tree",
        aiperf_eval::source::inputs::InputFormat::V2 => "complete original authoring, ordered extra Compose overlays, original V2 executable lock and full resolved release/metrics, prepared image metadata, every acquired original ordinal source tree and all dataset files",
    }});
    Ok(PreparedPublication {
        args,
        registry,
        archive,
        receipt,
        format: inputs.format(),
        reference,
        scope,
    })
}

pub(super) async fn run(args: Inputs) -> Result<i32> {
    let InputCommand::Publish(args) = args.command;
    // Hub acquisition owns blocking HTTP runtimes, even for offline reads.
    // Construct, use and drop them outside the asynchronous control runtime.
    let PreparedPublication {
        args,
        registry,
        mut archive,
        receipt,
        format,
        reference,
        scope,
    } = tokio::task::spawn_blocking(move || prepare(args))
        .await
        .map_err(|error| {
            // Panic payloads can contain source/config secrets; retain the kind,
            // not the payload or its error chain.
            let kind = if error.is_cancelled() {
                "cancelled"
            } else {
                "panicked"
            };
            anyhow::anyhow!("eval input preparation task {kind}")
        })??;
    if args.dry_run {
        super::emit(&scope)?;
        return Ok(0);
    }
    // The command and --repository are the explicit publication authorization.
    // Print the exact selection/scope before the first external registry effect.
    aiperf_core::terminal::output::emit_err(&format!(
        "Publishing immutable eval inputs: {}\n",
        serde_json::to_string(&scope)?
    ))?;
    let credentials = args
        .registry_credentials
        .as_deref()
        .map(|path| {
            let origins = args
                .token_origin
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>();
            aiperf_eval::oci::RegistryCredentials::from_file(
                path,
                &format!("https://{registry}"),
                &origins,
            )
        })
        .transpose()?;
    let roots = args
        .registry_ca
        .as_deref()
        .map(|path| super::read_bounded(path, 1 << 20))
        .transpose()?;
    let published = aiperf_eval::source::inputs::registry::publish(
        &reference,
        format,
        &receipt,
        &mut archive,
        credentials,
        roots.as_deref(),
        Duration::from_secs(60),
    )
    .await?;
    super::emit(
        &serde_json::json!({"published": true, "input": published.reference,
        "archive": published.archive, "config": published.config, "payload": published.payload,
        "preparedImagesSha256": scope["preparedImagesSha256"], "policySha256": scope["configSha256"]}),
    )?;
    Ok(0)
}
