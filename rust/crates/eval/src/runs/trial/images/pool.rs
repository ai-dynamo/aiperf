// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Independently owned image workers with a single deterministic ledger writer.
//!
//! Docker work is blocking; workers own current-thread executors and Rc services.
//! Batch admission accounts for the entire in-flight estimated peak. This is a
//! capacity heuristic, not a quota or physical footprint: co-tenants and unusual
//! unpack/repack peaks can still exhaust the store. No image is pruned here.

use super::*;
use crate::execution::contracts::execution::DockerRuntime;
use crate::runs::trial::{HarborWorker, LocalProvider};
use aiperf_core::clock::Clock;
use futures::FutureExt;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::rc::Rc;
use std::time::Duration;

mod provenance;
pub(super) use provenance::base_images;
pub use provenance::{
    BaseImageProvenance, ImageSizeEstimate, ImageSizeHint, ImagesPreflight, SharingAwareSizeHint,
};
/// Timing-free access to image-pool admission policy for integration companions.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub struct PoolPolicyProbe;

#[cfg(any(test, feature = "test-util"))]
impl PoolPolicyProbe {
    /// Classify the original storage failure without a daemon operation.
    pub fn storage_error(error: EvalExecutionError) -> ImagesPoolError {
        storage_error(error)
    }

    /// Evaluate the selected ledger and supplied runtime's read-only preflight.
    pub fn preflight_on(
        tasks: &[BoundHarborTask],
        options: &ImagesOptions,
        ledger: &ImageLedger,
        runtime: &dyn DockerRuntime,
    ) -> Result<ImagesPreflight, ImagesPoolError> {
        preflight_on(tasks, options, ledger, runtime)
    }

    /// Exercise the original immutable provenance receipt writer at its filesystem boundary.
    pub fn write_receipt(
        path: &Path,
        entry: &ImageLedgerEntry,
        bases: &[BaseImageProvenance],
    ) -> Result<(), ImagesPoolError> {
        provenance::write_receipt(path, entry, bases)
    }

    /// Observe the actual non-overlapping image-tag batches.
    pub fn ordered_batches<'a>(
        tasks: &[BoundHarborTask],
        pending: &'a [usize],
        concurrency: usize,
    ) -> Vec<&'a [usize]> {
        ordered_batches(tasks, pending, concurrency)
    }
}

/// Progress snapshot emitted by the ledger owner, never by a worker.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ImagesProgressEvent {
    /// Selected task count.
    pub total: usize,
    /// Admitted preparations whose outcomes the owner has not yet consumed.
    pub active: usize,
    /// Newly prepared images durably appended; migrated reuse stays in `reused`.
    pub prepared: usize,
    /// Daemon-reverified ledger images.
    pub reused: usize,
    /// Terminal preparation failures (retriable 429s are not terminal).
    pub failed: usize,
    /// Latest measured daemon free bytes.
    pub available_bytes: Option<u64>,
    /// Estimated reservation for the current batch.
    pub in_flight_bytes: u64,
    /// Shared registry backoff seconds; no new worker is admitted during it.
    pub registry_backoff_seconds: Option<u64>,
    /// Both capacity estimates and their limitations when sharing-aware admission warns.
    pub capacity_warning: Option<String>,
}

/// Host-only image progress observer; callbacks must return promptly.
pub trait ImagesProgress: Send + Sync {
    /// Observes admission or a durable outcome on the single owner thread.
    fn update(&self, event: &ImagesProgressEvent);
}

/// Fail-closed pool admission or worker error.
#[derive(Debug, thiserror::Error)]
pub enum ImagesPoolError {
    /// Options would not admit any valid preparation.
    #[error("image concurrency, size estimate and registry trials must be nonzero")]
    InvalidOptions,
    /// No silent emulation of pinned x86_64 images.
    #[error(
        "E-ARCH: amd64-pinned Harbor task images need a Linux amd64 Docker daemon, or a Linux arm64 daemon that runs them under recorded emulation; this daemon is {os}/{architecture}; no silent emulation is supported"
    )]
    Architecture {
        /// Daemon OS.
        os: String,
        /// Daemon architecture.
        architecture: String,
    },
    /// Docker server did not answer the bounded platform query.
    #[error("E-DOCKER: Docker is required and the daemon did not answer: {0}")]
    Docker(String),
    /// The daemon's filesystem could not be proven.
    #[error(
        "E-PREFLIGHT-UNKNOWN: daemon image storage could not be measured ({0}); start/select a supported Docker daemon and allow the digest-pinned Alpine helper pull, then retry"
    )]
    Storage(String),
    /// The daemon cannot see trial material staged on this host, so every
    /// trial would refuse after its image was prepared.
    #[error("E-MATERIAL: {0}")]
    Material(String),
    /// Capacity estimate exceeds measured space.
    #[error(
        "E-DISK: image storage has {available} bytes free (watermark {watermark}); after draining admitted workers, {remaining} selected images are not durably ready; {requirement_kind} requires {required} bytes; no-sharing estimate for {estimate_scope}: {strict_required} bytes. Estimates are not physical usage or quotas. Free daemon storage or reduce dataset.tasks in the eval configuration; upstream base footprint is unchanged. No daemon-wide prune is performed"
    )]
    Disk {
        /// Observed bytes.
        available: u64,
        /// Watermark bytes.
        watermark: u64,
        /// Unprepared members.
        remaining: usize,
        /// Estimated requirement.
        required: u64,
        /// No-sharing estimate including engineering scratch.
        strict_required: u64,
        /// Distinguishes selected-set sizing from a per-worker launch reserve.
        requirement_kind: &'static str,
        /// Names the scope of the no-sharing estimate, not a fit prediction.
        estimate_scope: &'static str,
    },
    /// Offline preparation never builds a missing prepared image.
    #[error(
        "E-OFFLINE: {missing} prepared images are not cached and verified; run the selected tasks online first"
    )]
    Offline {
        /// Number of missing or invalid prepared images.
        missing: usize,
    },
    /// Registry retry budget exhausted; successful rows remain reusable.
    #[error(
        "Docker registry rate limit (HTTP 429): shared image-pool backoff exhausted or Retry-After exceeds its wait budget; docker login or a mirror/pull-through cache raises the limit; reduce dataset.tasks in the eval configuration and resume the cache-shared ledger"
    )]
    RegistryRateLimited,
    /// Storage helper pull hit a registry rate limit before worker admission.
    #[error(
        "Docker registry rate limit (HTTP 429) during the image-storage helper pull; retry later, docker login, or configure a mirror/pull-through cache"
    )]
    RegistryPreflightRateLimited,
    /// Operator shutdown stopped preparation: no new worker launched, in-flight
    /// bounded Docker waits were cancelled, admitted workers drained and their
    /// run-labelled containers swept. Settled ledger rows remain reusable.
    #[error(
        "E-STOP: image preparation cancelled by operator shutdown; admitted workers drained and swept their run-labelled containers; completed ledger rows remain reusable, rerun to resume"
    )]
    Shutdown,
    /// Ledger I/O or strict decoding failure.
    #[error(transparent)]
    Ledger(#[from] ImageLedgerError),
    /// Worker setup, cleanup receipt or executor failure.
    #[error("image worker failed: {0}")]
    Worker(String),
    /// Settled outcomes survive a later admission/refusal error.
    #[error("{cause}")]
    Partial {
        /// The terminal refusal, without losing its typed classification.
        cause: Box<ImagesPoolError>,
        /// Prepared/reused/failed task outcomes already observed by the owner.
        outcomes: Vec<TaskImageOutcome>,
    },
}

/// The shared platform decision's refusal is the pool's `E-ARCH` admission
/// error, so the eager and lazy postures refuse identically.
impl From<crate::execution::task::image::UnsupportedDaemonPlatform> for ImagesPoolError {
    fn from(error: crate::execution::task::image::UnsupportedDaemonPlatform) -> Self {
        Self::Architecture {
            os: error.os,
            architecture: error.architecture,
        }
    }
}

impl ImagesPoolError {
    /// The refusal classification behind any retained partial outcomes.
    pub fn cause(&self) -> &Self {
        match self {
            Self::Partial { cause, .. } => cause.cause(),
            other => other,
        }
    }

    /// Settled task outcomes when a later refusal interrupted preparation.
    pub fn partial_outcomes(&self) -> &[TaskImageOutcome] {
        match self {
            Self::Partial { outcomes, .. } => outcomes,
            _ => &[],
        }
    }
}

fn settled_error(
    mut error: ImagesPoolError,
    outcomes: &[Option<TaskImageOutcome>],
    event: &ImagesProgressEvent,
) -> ImagesPoolError {
    if let ImagesPoolError::Disk { remaining, .. } = &mut error {
        *remaining = event.total.saturating_sub(event.prepared + event.reused);
    }
    if outcomes
        .iter()
        .flatten()
        .any(|outcome| matches!(outcome, TaskImageOutcome::Failed { .. }))
    {
        ImagesPoolError::Partial {
            cause: Box::new(error),
            outcomes: outcomes.iter().flatten().cloned().collect(),
        }
    } else {
        error
    }
}

fn validate(_tasks: &[BoundHarborTask], options: &ImagesOptions) -> Result<(), ImagesPoolError> {
    if options.concurrency == 0
        || options.estimated_image_bytes == 0
        || options.registry_attempts == 0
    {
        return Err(ImagesPoolError::InvalidOptions);
    }
    Ok(())
}

fn storage_error(error: EvalExecutionError) -> ImagesPoolError {
    match error {
        EvalExecutionError::RegistryRateLimited { .. } => {
            ImagesPoolError::RegistryPreflightRateLimited
        }
        EvalExecutionError::Cancelled => ImagesPoolError::Shutdown,
        other => ImagesPoolError::Storage(other.to_string()),
    }
}

/// Maps a material-visibility probe refusal: operator shutdown stays E-STOP,
/// and every other failure keeps the probe's concrete cause in the E-MATERIAL
/// line rather than a flattened boundary label.
fn material_error(error: EvalExecutionError) -> ImagesPoolError {
    match error {
        EvalExecutionError::Cancelled => ImagesPoolError::Shutdown,
        other => ImagesPoolError::Material(other.to_string()),
    }
}

fn emit(options: &ImagesOptions, event: &ImagesProgressEvent) {
    if let Some(observer) = &options.progress {
        observer.update(event);
    }
}

fn scratch_per_worker(estimates: &[ImageSizeEstimate], options: &ImagesOptions) -> u64 {
    options.scratch_bytes.unwrap_or_else(|| {
        estimates
            .iter()
            .map(|item| item.logical_base_bytes)
            .max()
            .unwrap_or(0)
    })
}

fn requirement(estimates: &[ImageSizeEstimate], options: &ImagesOptions) -> u64 {
    estimates
        .iter()
        .fold(options.min_free_bytes, |sum, item| {
            // Daemon-resident base bytes are shared with the build: they are
            // not a new allocation. Wrapper allowances and scratch
            // still count in full.
            sum.saturating_add(item.bytes.saturating_sub(item.resident_base_bytes))
        })
        .saturating_add(
            scratch_per_worker(estimates, options)
                .saturating_mul(estimates.len().min(options.concurrency) as u64),
        )
}

fn admission_requirement(estimates: &[ImageSizeEstimate], options: &ImagesOptions) -> u64 {
    let packages: BTreeSet<_> = estimates
        .iter()
        .map(|item| item.package_digest.clone())
        .collect();
    if let Some(hint) = &options.sharing_aware_hint
        && !packages.is_empty()
        && hint.packages == packages
        && hint.logical_image_bytes_hint != 0
        && !hint.kind.trim().is_empty()
    {
        let overhead = estimates.iter().fold(0u64, |sum, item| {
            sum.saturating_add(item.bytes.saturating_sub(item.logical_base_bytes))
        });
        return options
            .min_free_bytes
            .saturating_add(hint.logical_image_bytes_hint)
            .saturating_add(overhead);
    }
    if estimates
        .iter()
        .any(|item| item.basis == "uncalibrated_fallback")
    {
        // A cold no-sharing heuristic is a warning, not evidence that
        // shared layers cannot fit. Actual-space launch checks remain mandatory.
        options.min_free_bytes
    } else {
        requirement(estimates, options)
    }
}

fn check_estimates(
    available: u64,
    required: u64,
    strict_required: u64,
    remaining: usize,
    min_free_bytes: u64,
) -> Result<(), ImagesPoolError> {
    if available < required {
        return Err(ImagesPoolError::Disk {
            available,
            watermark: min_free_bytes,
            remaining,
            required,
            strict_required,
            requirement_kind: "selected-set capacity evidence or actual watermark",
            estimate_scope: "selected unprepared set",
        });
    }
    Ok(())
}

/// A ledger row is reused only when its image still verifies on this daemon
/// with exactly its recorded emulation, so a stale label is rebuilt, never
/// carried into a plan. The label records the image the task actually runs.
/// A built image always matches the decided platform (its identity binding
/// refuses any other), but an image override is resolved as is and can
/// differ; such a row is reused under its truthful label instead of being
/// re-prepared and re-appended every run.
fn reusable(
    entry: &ImageLedgerEntry,
    platform: &TaskPlatform,
    runtime: &dyn DockerRuntime,
    task: &BoundHarborTask,
) -> bool {
    let daemon = (platform.daemon.0.as_str(), platform.daemon.1.as_str());
    entry.matches_verifier(task)
        && (task.image_workdir_pending
            || entry
                .agent_workdir
                .as_ref()
                .is_none_or(|workdir| workdir == &task.manifest.workdir))
        && entry.prepared_image().is_ok_and(|image| {
            image.verify_on(runtime, daemon).is_ok()
                && entry.verifier.iter().all(|verifier| {
                    verifier
                        .prepared_image(image.entry_sha256.clone())
                        .verify(runtime)
                        .is_ok()
                })
        })
}

fn preflight_on(
    tasks: &[BoundHarborTask],
    options: &ImagesOptions,
    ledger: &ImageLedger,
    runtime: &dyn DockerRuntime,
) -> Result<ImagesPreflight, ImagesPoolError> {
    validate(tasks, options)?;
    if !crate::execution::task::selection::has_complete_image_binding_order(
        &tasks.iter().collect::<Vec<_>>(),
    ) {
        return Err(ImagesPoolError::Worker(
            "image preparation requires complete original ordinal bindings".into(),
        ));
    }
    let (os, architecture) = runtime.build_platform().map_err(|error| match error {
        // A cancelled platform probe is an operator shutdown, never a daemon
        // failure.
        EvalExecutionError::Cancelled => ImagesPoolError::Shutdown,
        other => ImagesPoolError::Docker(other.to_string()),
    })?;
    let platforms = tasks
        .iter()
        .map(|task| TaskPlatform::effective(task, &os, &architecture, runtime))
        .collect::<Result<Vec<_>, _>>()?;
    let program_matches = ledger.matching_program_bindings(&tasks.iter().collect::<Vec<_>>());
    let unprepared: Vec<_> = tasks
        .iter()
        .zip(&platforms)
        .enumerate()
        .filter(|(index, (task, platform))| {
            !ledger
                .selected_entry_for(
                    &task.manifest.lock_sha256,
                    &task.manifest.normalized_package_digest,
                    crate::execution::task::selection::prepared_image_step_ordinal(task),
                )
                .is_some_and(|entry| {
                    program_matches[*index] && reusable(entry, platform, runtime, task)
                })
        })
        .map(|(_, (task, _))| task)
        .collect();
    if options.offline && !unprepared.is_empty() {
        return Err(ImagesPoolError::Offline {
            missing: unprepared.len(),
        });
    }
    let estimates: Vec<_> = unprepared
        .into_iter()
        .map(|task| provenance::estimate(task, options, runtime))
        .collect();
    if estimates.is_empty() {
        // Full reuse skips the storage accounting, but the material
        // visibility probe below runs its pinned helper with --pull=never:
        // the storage probe's helper-acquire step runs first so a pruned
        // helper is re-staged (a bounded pull online; a clear offline
        // refusal without any pull attempt when offline) instead of failing
        // the reuse spuriously. The measurement is discarded — no allocation
        // decision rides on it.
        runtime
            .image_storage(Duration::from_secs(120), !options.offline)
            .map_err(storage_error)?;
        // The cheap nonce probe still runs (one cached-helper `docker run`):
        // a DOCKER_HOST or TMPDIR change since the ledger rows were written
        // would otherwise be discovered per-trial, after model spend.
        runtime
            .material_visibility(Duration::from_secs(60))
            .map_err(material_error)?;
        return Ok(ImagesPreflight {
            storage: None,
            estimates,
            required_bytes: 0,
            strict_required_bytes: 0,
            capacity_warning: None,
            capacity_label: "verified reuse only; the storage probe ran only to stage its pinned helper image; no allocation needed",
            platforms,
            program_matches,
        });
    }
    let storage = runtime
        .image_storage(Duration::from_secs(120), !options.offline)
        .map_err(storage_error)?;
    // Before the first build: a daemon that cannot see trial material would
    // otherwise refuse every trial only after its image was prepared.
    runtime
        .material_visibility(Duration::from_secs(60))
        .map_err(material_error)?;
    // Compute the admission and no-sharing requirements once: the disk check
    // and the returned preflight both consume the same two values, so neither
    // is recomputed, and `admission_requirement` builds its package-digest set
    // only once per preflight.
    let required_bytes = admission_requirement(&estimates, options);
    let strict_required_bytes = requirement(&estimates, options);
    if !estimates.is_empty() {
        check_estimates(
            storage.available_bytes,
            required_bytes,
            strict_required_bytes,
            estimates.len(),
            options.min_free_bytes,
        )?;
    }
    let capacity_warning = (storage.available_bytes < strict_required_bytes).then(|| format!("WARN: image storage has {} bytes free; admission threshold={required_bytes} bytes, no-sharing estimate={strict_required_bytes} bytes; proceeding with actual-space launch checks; any calibrated hint is selection-bound, and an uncalibrated no-sharing overrun is not evidence of non-fit. This is not measured layer-sharing credit or an all-images-fit guarantee", storage.available_bytes));
    Ok(ImagesPreflight {
        required_bytes,
        strict_required_bytes,
        capacity_warning,
        estimates,
        storage: Some(storage),
        capacity_label: "admission threshold uses exact-set calibration or known local/caller sizes when available; absent complete sizing evidence only the actual watermark gates preflight. No-sharing estimate counts daemon-resident bases only as wrapper allowances (their bytes are shared, never new allocation) plus watermark and worker scratch; scratch is independently checked per launch. Neither is a physical bound, reservation or quota; co-tenancy unreserved",
        platforms,
        program_matches,
    })
}

/// Resolve unauthored task directories through the selected image provider,
/// after image attachment and before eligibility identities or plans are built.
pub async fn resolve_task_workdirs(
    tasks: &mut [BoundHarborTask],
    provider: &LocalProvider,
    clock: Rc<dyn aiperf_core::clock::Clock>,
) -> Result<(), ImagesPoolError> {
    if !tasks.iter().any(|task| {
        task.image_workdir_pending
            || task
                .verifier
                .as_ref()
                .is_some_and(|verifier| verifier.image.is_none())
    }) {
        return Ok(());
    }
    let needs_runtime = tasks.iter().any(|task| {
        (task.image_workdir_pending
            || task
                .verifier
                .as_ref()
                .is_some_and(|verifier| verifier.image.is_none()))
            && !matches!(
                task.image,
                crate::execution::task::image::TaskImage::Registry(_)
            )
    });
    let worker = if needs_runtime {
        Some(
            HarborWorker::open_on(provider, &clock, None)
                .map_err(|error| ImagesPoolError::Worker(error.to_string()))?,
        )
    } else {
        None
    };
    let result = {
        let services = worker.as_ref().map(|worker| worker.services(&clock));
        let runtime = services
            .as_ref()
            .and_then(|services| services.image_runtime.as_deref());
        tasks.iter_mut().try_for_each(|task| {
            crate::execution::task::image::workdir::resolve(task, runtime)
                .map_err(|error| ImagesPoolError::Material(error.to_string()))
        })
    };
    if let Some(worker) = worker {
        worker.close().await;
        let cleanup = worker.cleanup_errors().join("; ");
        if !cleanup.is_empty() {
            let primary = result
                .as_ref()
                .err()
                .map(|error| format!("{error}; "))
                .unwrap_or_default();
            return Err(ImagesPoolError::Worker(format!(
                "{primary}cleanup: {cleanup}"
            )));
        }
    }
    result
}

/// Read-only ledger/daemon preflight before a caller creates a job directory.
/// May pull only the small digest-pinned probe helper; never builds a task image.
pub async fn preflight_images(
    tasks: &[BoundHarborTask],
    options: &ImagesOptions,
    ledger_path: &Path,
    provider: &LocalProvider,
) -> Result<ImagesPreflight, ImagesPoolError> {
    let ledger = ImageLedger::read(ledger_path, true)?;
    let clock = options.clock();
    let worker = HarborWorker::open_on(provider, &clock, options.cancellation.clone())
        .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
    let services = worker.services(&clock);
    let result = match services.image_runtime.as_deref() {
        Some(runtime) => preflight_on(tasks, options, &ledger, runtime),
        None => Err(ImagesPoolError::Worker(
            "Docker image preparation is unavailable for this task provider".into(),
        )),
    };
    worker.close().await;
    let cleanup = worker.cleanup_errors().join("; ");
    if !cleanup.is_empty() {
        let primary = result
            .as_ref()
            .err()
            .map(|error| format!("{error}; "))
            .unwrap_or_default();
        return Err(ImagesPoolError::Worker(format!(
            "{primary}cleanup: {cleanup}"
        )));
    }
    result
}

/// Eager selected-set preparation on independent workers. The caller owns the
/// exclusive cache ledger lock; successful rows retain serial selection order.
pub async fn prepare_images(
    tasks: &[BoundHarborTask],
    options: &ImagesOptions,
    ledger: &mut ImageLedgerWriter,
    provider: &LocalProvider,
) -> Result<Vec<TaskImageOutcome>, ImagesPoolError> {
    let clock = options.clock();
    let probe = HarborWorker::open_on(provider, &clock, options.cancellation.clone())
        .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
    let services = probe.services(&clock);
    let result = match services.image_runtime.as_deref() {
        Some(runtime) => prepare_on(tasks, options, ledger, provider, runtime, &clock).await,
        None => Err(ImagesPoolError::Worker(
            "Docker image preparation is unavailable for this task provider".into(),
        )),
    };
    probe.close().await;
    let cleanup = probe.cleanup_errors().join("; ");
    if !cleanup.is_empty() {
        let primary = result
            .as_ref()
            .err()
            .map(|error| format!("{error}; "))
            .unwrap_or_default();
        return Err(ImagesPoolError::Worker(format!(
            "{primary}cleanup: {cleanup}"
        )));
    }
    result
}

type WorkerOutcome = Result<Result<PreparedTaskImage, ImagePreparationError>, ImagesPoolError>;

struct BatchResults {
    outcomes: Vec<(usize, WorkerOutcome)>,
    admission_error: Option<ImagesPoolError>,
}

// `platforms` is indexed like `tasks`; all parameters are required and a
// builder struct would add more complexity than it removes.
#[allow(clippy::too_many_arguments)]
fn prepare_batch(
    tasks: &[BoundHarborTask],
    platforms: &[TaskPlatform],
    batch: &[usize],
    estimates: &[ImageSizeEstimate],
    options: &ImagesOptions,
    provider: &LocalProvider,
    runtime: &dyn DockerRuntime,
    event: &mut ImagesProgressEvent,
    agents: &BTreeMap<(String, String), ImageLedgerEntry>,
) -> BatchResults {
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut admission_error = None;
        let scratch = scratch_per_worker(estimates, options);
        for (&index, estimate) in batch.iter().zip(estimates) {
            // Stop-launch: an operator shutdown admits no further workers;
            // already-admitted workers below still drain and sweep.
            if options.is_cancelled() {
                admission_error = Some(ImagesPoolError::Shutdown);
                break;
            }
            let required = options
                .min_free_bytes
                .saturating_add(scratch.saturating_mul(handles.len() as u64 + 1));
            let storage = match runtime.image_storage(Duration::from_secs(120), !options.offline) {
                Ok(storage) => storage,
                Err(error) => {
                    admission_error = Some(storage_error(error));
                    break;
                }
            };
            event.available_bytes = Some(storage.available_bytes);
            if storage.available_bytes < required {
                admission_error = Some(ImagesPoolError::Disk {
                    available: storage.available_bytes,
                    watermark: options.min_free_bytes,
                    remaining: event
                        .total
                        .saturating_sub(event.prepared + event.reused + event.failed),
                    required,
                    strict_required: requirement(estimates, options),
                    requirement_kind: "worker-launch watermark plus in-flight scratch",
                    estimate_scope: "current admission batch (including admitted workers)",
                });
                break;
            }
            event.active += 1;
            event.in_flight_bytes = event
                .in_flight_bytes
                .saturating_add(estimate.bytes.saturating_add(scratch));
            emit(options, event);
            handles.push((
                index,
                scope.spawn(move || {
                    let executor = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
                    executor.block_on(tokio::task::LocalSet::new().run_until(async {
                        let clock = options.clock();
                        let worker =
                            HarborWorker::open_on(provider, &clock, options.cancellation.clone())
                                .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
                        let services = worker.services(&clock);
                        let prepared = std::panic::AssertUnwindSafe(prepare_task_image(
                            &tasks[index],
                            &services,
                            &platforms[index],
                            crate::execution::task::selection::prepared_image_step_ordinal(
                                &tasks[index],
                            )
                            .and_then(|_| agents.get(&agent_key(&tasks[index]))),
                        ))
                        .catch_unwind()
                        .await;
                        drop(services);
                        worker.close().await;
                        let cleanup = worker.cleanup_errors().join("; ");
                        if !cleanup.is_empty() {
                            let primary = match &prepared {
                                Err(_) => "preparation panicked; ".to_owned(),
                                Ok(result) => result
                                    .as_ref()
                                    .err()
                                    .map(|error| format!("{error}; "))
                                    .unwrap_or_default(),
                            };
                            return Err(ImagesPoolError::Worker(format!(
                                "{primary}cleanup: {cleanup}"
                            )));
                        }
                        prepared.map_err(|_| {
                            ImagesPoolError::Worker(
                                "preparation panicked; worker cleanup drained".into(),
                            )
                        })
                    }))
                }),
            ));
        }
        // Always join admitted workers, including when a later admission refuses.
        let outcomes = handles
            .into_iter()
            .map(|(index, handle)| {
                (
                    index,
                    handle
                        .join()
                        .map_err(|_| ImagesPoolError::Worker("preparation thread panicked".into()))
                        .and_then(|result| result),
                )
            })
            .collect();
        BatchResults {
            outcomes,
            admission_error,
        }
    })
}

fn flush_ready(
    ready: &mut Vec<(usize, PreparedTaskImage)>,
    options: &ImagesOptions,
    ledger: &mut ImageLedgerWriter,
    outcomes: &mut [Option<TaskImageOutcome>],
    event: &mut ImagesProgressEvent,
) -> Result<(), ImagesPoolError> {
    ready.sort_by_key(|(index, _)| *index);
    for (index, prepared) in ready.drain(..) {
        if let Some(path) = &options.receipt_ledger_path {
            provenance::write_receipt(path, &prepared.entry, &prepared.base_images)?;
        }
        let outcome = TaskImageOutcome::Prepared {
            task: prepared.entry.task.clone(),
            image_id: prepared.entry.image_id.clone(),
            uv_version: prepared.entry.uv.version.clone(),
            uv_is_proven: prepared.entry.uv_is_proven(),
        };
        ledger.append(prepared.entry)?;
        outcomes[index] = Some(outcome);
        event.prepared += 1;
        emit(options, event);
    }
    Ok(())
}

/// Converts one settled preparation failure into its outcome, persisting the
/// classified build evidence privately beside the ledger when one is present.
///
/// The eager image pool is the real consumer of the classified build failure:
/// without this write the diagnostic the producer retained would have no
/// artifact behind it. Only the leaf name enters the public outcome; the
/// evidence content stays in the private file (and in `TaskPrivateDiagnostic`,
/// which masks `Debug` and is never serialized).
fn failed_outcome(
    task: &BoundHarborTask,
    error: ImagePreparationError,
    ledger_path: Option<&Path>,
) -> TaskImageOutcome {
    let diagnostic_file = match (ledger_path, &error.diagnostic) {
        (Some(path), Some(diagnostic)) => {
            match provenance::write_failure_diagnostic(path, task, diagnostic) {
                Ok(leaf) => Some(leaf),
                Err(write_error) => {
                    tracing::warn!(
                        %write_error,
                        task = %task.manifest.name,
                        "could not persist the private image-preparation diagnostic"
                    );
                    None
                }
            }
        }
        _ => None,
    };
    TaskImageOutcome::Failed {
        task: task.manifest.name.clone(),
        stage: error.stage.into(),
        reason: error.reason,
        diagnostic_file,
        diagnostic: error.diagnostic,
    }
}

fn ordered_batches<'a>(
    tasks: &[BoundHarborTask],
    pending: &'a [usize],
    concurrency: usize,
) -> Vec<&'a [usize]> {
    let mut batches = Vec::new();
    let mut start = 0;
    while start < pending.len() {
        let mut tags = BTreeSet::new();
        let end = pending[start..]
            .iter()
            .take(concurrency)
            .take_while(|&&index| {
                tags.insert(&tasks[index].manifest.normalized_package_digest.bare_hex()[..16])
            })
            .count()
            + start;
        batches.push(&pending[start..end]);
        start = end;
    }
    batches
}

fn agent_key(task: &BoundHarborTask) -> (String, String) {
    (
        task.manifest.lock_sha256.clone(),
        task.manifest.normalized_package_digest.as_str().to_owned(),
    )
}

async fn prepare_on(
    tasks: &[BoundHarborTask],
    options: &ImagesOptions,
    ledger: &mut ImageLedgerWriter,
    provider: &LocalProvider,
    runtime: &dyn DockerRuntime,
    clock: &Rc<dyn Clock>,
) -> Result<Vec<TaskImageOutcome>, ImagesPoolError> {
    let preflight = preflight_on(tasks, options, ledger.ledger(), runtime)?;
    let mut batch_options = options.clone();
    batch_options.scratch_bytes = Some(scratch_per_worker(&preflight.estimates, options));
    let options = &batch_options;
    let mut outcomes: Vec<Option<TaskImageOutcome>> = vec![None; tasks.len()];
    let mut pending = Vec::new();
    let mut event = ImagesProgressEvent {
        total: tasks.len(),
        active: 0,
        prepared: 0,
        reused: 0,
        failed: 0,
        available_bytes: preflight
            .storage
            .as_ref()
            .map(|storage| storage.available_bytes),
        in_flight_bytes: 0,
        registry_backoff_seconds: None,
        capacity_warning: preflight.capacity_warning.clone(),
    };
    if let Some(warning) = &event.capacity_warning {
        tracing::warn!(%warning, "image capacity is estimated, not guaranteed");
    }
    let platforms = &preflight.platforms;
    let emulated_images = platforms
        .iter()
        .filter(|platform| matches!(platform.emulation, Some(ImageEmulation::Amd64OnArm64)))
        .count();
    if emulated_images > 0 {
        let (os, architecture) = &platforms[0].daemon;
        tracing::warn!(
            emulated_images,
            daemon = %format!("{os}/{architecture}"),
            "linux/amd64 task images build for linux/amd64 and run under this Docker daemon's emulation (Rosetta or QEMU), as Harbor runs them on Apple silicon; recorded as emulation=amd64_on_arm64; timing is not comparable with native linux/amd64 runs"
        );
    }
    let cross_platform: Vec<_> = platforms
        .iter()
        .filter_map(|platform| match &platform.emulation {
            Some(emulation @ ImageEmulation::CrossPlatform { .. }) => Some(emulation.label()),
            _ => None,
        })
        .collect();
    if !cross_platform.is_empty() {
        let labels: std::collections::BTreeSet<_> = cross_platform.iter().collect();
        tracing::warn!(
            cross_platform_images = cross_platform.len(),
            ?labels,
            "image overrides of another platform run however this Docker daemon can run them (binfmt emulation or a native compatibility mode), recorded under these emulation labels; timing is not comparable with native runs"
        );
    }
    // Reuse verification at preflight is an observation, not a lasting lease:
    // reverify here before deciding to omit the task from preparation.
    let mut agents = BTreeMap::new();
    let mut historical_reused = Vec::new();
    for (index, task) in tasks.iter().enumerate() {
        if let Some(entry) = ledger.ledger().selected_entry_for(
            &task.manifest.lock_sha256,
            &task.manifest.normalized_package_digest,
            crate::execution::task::selection::prepared_image_step_ordinal(task),
        ) && preflight.program_matches[index]
            && reusable(entry, &platforms[index], runtime, task)
        {
            agents
                .entry(agent_key(task))
                .or_insert_with(|| entry.clone());
            outcomes[index] = Some(TaskImageOutcome::Reused {
                task: task.manifest.name.clone(),
                image_id: entry.image_id.clone(),
                uv_version: entry.uv.version.clone(),
                uv_is_proven: entry.uv_is_proven(),
            });
            if entry.authored_step_ordinal.is_none()
                && crate::execution::task::selection::prepared_image_step_ordinal(task).is_some()
            {
                historical_reused.push((index, entry.clone()));
            }
            event.reused += 1;
            emit(options, &event);
        } else {
            pending.push(index);
        }
    }
    if options.offline && !pending.is_empty() {
        return Err(ImagesPoolError::Offline {
            missing: pending.len(),
        });
    }
    let migrating = pending
        .iter()
        .map(|index| agent_key(&tasks[*index]))
        .collect::<BTreeSet<_>>();
    for (index, mut entry) in historical_reused {
        let task = &tasks[index];
        let key = agent_key(task);
        if migrating.contains(&key) {
            // Once a later preparation emits explicit rows, the package-wide
            // fallback is invalid. Retain the earlier actual reverified observations too.
            crate::runs::trial::images::preparation::bind_entry_to_step(&mut entry, task, runtime)
                .map_err(|error| ImagesPoolError::Worker(error.reason))?;
            agents.insert(key, entry.clone());
            ledger.append(entry)?;
        }
    }
    emit(options, &event);
    let mut waited = Duration::ZERO;
    for batch in ordered_batches(tasks, &pending, options.concurrency) {
        let mut retry = batch.to_vec();
        let mut ready = Vec::new();
        for round in 0..options.registry_attempts {
            let estimates: Vec<_> = retry
                .iter()
                .map(|&index| provenance::estimate(&tasks[index], options, runtime))
                .collect();
            event.registry_backoff_seconds = None;
            let batch_result = prepare_batch(
                tasks, platforms, &retry, &estimates, options, provider, runtime, &mut event,
                &agents,
            );
            let mut next = Vec::new();
            let mut retry_after = 0;
            let mut worker_error = batch_result.admission_error;
            for ((index, result), estimate) in batch_result.outcomes.into_iter().zip(&estimates) {
                if options.is_cancelled() {
                    // Cancellation is not a task outcome: members interrupted
                    // by shutdown stay unsettled (their in-flight results —
                    // cancellation artifacts, genuine failures or even late
                    // successes — are not recorded), completed ledger rows
                    // stand, and the next run re-prepares the remainder.
                    worker_error.get_or_insert(ImagesPoolError::Shutdown);
                } else {
                    match result {
                        Err(error) => {
                            worker_error.get_or_insert(error);
                        }
                        Ok(Ok(prepared)) => {
                            agents
                                .entry(agent_key(&tasks[index]))
                                .or_insert_with(|| prepared.entry.clone());
                            ready.push((index, prepared));
                        }
                        Ok(Err(error)) if error.is_registry_rate_limited => {
                            next.push(index);
                            retry_after = retry_after.max(
                                error
                                    .retry_after_seconds
                                    .unwrap_or(4u64.saturating_mul(1u64 << round.min(10))),
                            );
                        }
                        Ok(Err(error)) => {
                            outcomes[index] = Some(failed_outcome(
                                &tasks[index],
                                error,
                                options.receipt_ledger_path.as_deref(),
                            ));
                            event.failed += 1;
                        }
                    }
                }
                event.active -= 1;
                event.in_flight_bytes = event.in_flight_bytes.saturating_sub(
                    estimate
                        .bytes
                        .saturating_add(scratch_per_worker(&estimates, options)),
                );
                emit(options, &event);
            }
            if let Some(error) = worker_error {
                flush_ready(&mut ready, options, ledger, &mut outcomes, &mut event)?;
                return Err(settled_error(error, &outcomes, &event));
            }
            let delay = Duration::from_secs(retry_after);
            let exhausted = !next.is_empty()
                && (round + 1 == options.registry_attempts
                    || waited.saturating_add(delay) > options.registry_wait_budget);
            if next.is_empty() || exhausted {
                flush_ready(&mut ready, options, ledger, &mut outcomes, &mut event)?;
                if exhausted {
                    for index in next {
                        outcomes[index] = Some(TaskImageOutcome::Failed {
                            task: tasks[index].manifest.name.clone(),
                            stage: "registry".into(),
                            reason: ImagesPoolError::RegistryRateLimited.to_string(),
                            diagnostic_file: None,
                            diagnostic: None,
                        });
                    }
                    return Err(settled_error(
                        ImagesPoolError::RegistryRateLimited,
                        &outcomes,
                        &event,
                    ));
                }
                break;
            }
            waited = waited.saturating_add(delay);
            // Global owner-controlled backoff: all admitted workers have drained,
            // successes are buffered for serial append order; no worker can hammer.
            event.registry_backoff_seconds = Some(retry_after);
            emit(options, &event);
            // Sliced so operator shutdown is observed within a second instead
            // of waiting out the whole backoff.
            let mut remaining = delay;
            while remaining > Duration::ZERO && !options.is_cancelled() {
                let slice = remaining.min(Duration::from_secs(1));
                clock
                    .clone()
                    .sleep(i64::try_from(slice.as_nanos()).unwrap_or(i64::MAX))
                    .await;
                remaining = remaining.saturating_sub(slice);
            }
            retry = next;
        }
    }
    if event.prepared > 0
        && outcomes.iter().all(|outcome| {
            matches!(
                outcome,
                Some(TaskImageOutcome::Prepared { .. } | TaskImageOutcome::Reused { .. })
            )
        })
        && ledger
            .ledger()
            .matching_program_bindings(&tasks.iter().collect::<Vec<_>>())
            .iter()
            .any(|matched| !matched)
    {
        return Err(ImagesPoolError::Worker(
            "successful preparation has incomplete original image coverage".into(),
        ));
    }
    outcomes
        .into_iter()
        .map(|outcome| {
            outcome.ok_or_else(|| ImagesPoolError::Worker("missing task outcome".into()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classified(diagnostic: &str) -> ImagePreparationError {
        let error = crate::execution::task_image::classify_docker_build_failure(
            EvalExecutionError::ProcessFailure(diagnostic.into()),
        );
        let diagnostic =
            crate::runs::trial::provision_diagnostic::classified_task_private_diagnostic(&error);
        ImagePreparationError {
            stage: "build",
            reason: error.to_string(),
            is_registry_rate_limited: false,
            retry_after_seconds: None,
            diagnostic,
        }
    }

    /// The settling consumer must persist the classified build evidence and
    /// keep every public surface content-free. Inspecting only the producer's
    /// typed error would miss this loss.
    #[test]
    fn a_settled_build_failure_persists_its_evidence_and_keeps_public_surfaces_masked() {
        let task = crate::runs::trial::images::gate_tests::task("alpha");
        let directory = tempfile::tempdir().unwrap();
        let ledger = directory.path().join("images.jsonl");
        let outcome = failed_outcome(
            &task,
            classified("Dockerfile line 7 failed\nAuthorization: Bearer PRIVATE-CANARY"),
            Some(&ledger),
        );
        let TaskImageOutcome::Failed {
            task: name,
            stage,
            reason,
            diagnostic_file,
            diagnostic,
        } = outcome
        else {
            panic!("a failure must produce a failed outcome");
        };
        assert_eq!(name, "alpha");
        assert_eq!(stage, "build");
        assert!(!reason.contains("Dockerfile line 7 failed"), "{reason}");
        let leaf = diagnostic_file.expect("the private evidence file landed");
        let path = directory.path().join(&leaf);
        let content = std::fs::read_to_string(&path).unwrap();
        assert!(content.contains("Dockerfile line 7 failed"), "{content}");
        assert!(!content.contains("PRIVATE-CANARY"), "{content}");
        assert!(
            diagnostic
                .expect("carried in-process")
                .as_str()
                .contains("Dockerfile line 7 failed")
        );
        // The public JSON carries only the leaf name.
        let json = serde_json::to_string(&TaskImageOutcome::Failed {
            task: name,
            stage,
            reason,
            diagnostic_file: Some(leaf),
            diagnostic: None,
        })
        .unwrap();
        assert!(json.contains("diagnostic_file"), "{json}");
        assert!(!json.contains("Dockerfile line 7 failed"), "{json}");
        assert!(!json.contains("PRIVATE-CANARY"), "{json}");
    }
}
