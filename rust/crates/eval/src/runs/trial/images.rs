// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Task image preparation for Harbor datasets (`aiperf eval images`).
//!
//! Build the member's `environment/` context, pin its unmodified image ID,
//! observe uv and free space in a no-network container, and durably append
//! the strict ledger. Trials re-verify the exact content-addressed image.
//!
//! Production preparation uses independently owned workers in [`pool`] and
//! one serial-ordered ledger writer. Daemon storage admission preserves the
//! watermark and in-flight scratch checks, labels logical estimates honestly,
//! and never prunes daemon-wide storage.

mod facts;
mod preparation;
#[cfg(test)]
mod program_tests;
pub use preparation::prepare_task_image;
pub mod ledger;
pub mod pool;
pub mod publish;
pub mod registry_client;

// Internal aliases of the run config for this module's `crate::runs::trial::images::` paths;
// consumers import `crate::capture` directly.
pub(crate) use crate::capture::run_config;
#[cfg(test)]
pub(crate) use aiperf_core::digest::artifact_digest::ArtifactDigest;

use std::time::Duration;

use crate::execution::task::harbor::BoundHarborTask;
use crate::execution::task::image::{
    ImageEmulation, TaskImage, TaskPlatform, build_task_image_for, task_image_tag,
};
use crate::execution::{Deadline, task_runtime::TaskRuntime};
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::task::runtime::TaskRole;
use crate::runs::trial::TrialServices;
use crate::runs::trial::images::run_config::SandboxConfig;
use ledger::{
    IMAGE_LEDGER_SCHEMA, ImageLedger, ImageLedgerEntry, ImageLedgerError, ImageLedgerWriter,
    UvRecord,
};

/// The uv versions recorded as reviewed (the uv version check):
/// 0.7.13, the version the plan's source review of the verifier dependency
/// install covered. Verifier installs run with no interception proxy and no
/// trust-store override, so the flag gates no TLS property: it is a
/// provenance signal. A member whose
/// image installs another uv version is flagged before eligibility runs, so
/// its verifier's dependency install can be checked before its verdicts are
/// relied on.
pub const PROVEN_UV_VERSIONS: &[&str] = &["0.7.13"];
/// The network every preparation container gets.
const PREPARATION_NETWORK: &str = "none";
/// The bound on one image inspection.
const IMAGE_INSPECTION_TIMEOUT: Duration = Duration::from_secs(30);
/// The bound on one probe run.
const PROBE_TIMEOUT: Duration = Duration::from_secs(900);

/// Why `eval run` (or `eval eligibility`) refuses a task's image.
#[derive(Debug, thiserror::Error)]
pub enum ImageAttachError {
    /// The ledger has no line for the task.
    #[error(
        "task {task:?} has no image in the image ledger; Harbor tasks can run \
         `aiperf eval images` with this configuration first"
    )]
    Missing {
        /// The task.
        task: String,
    },
    /// A selected corpus mixes Docker-local and registry-backed identity classes.
    #[error("selected task images mix Docker-local and registry-backed bindings")]
    MixedBinding,
    /// An independent verifier has missing, extra or mismatched source-bound metadata.
    #[error("task {task:?} verifier images do not exactly match its prepared metadata")]
    VerifierBinding {
        /// Selected task, without private image/config bytes.
        task: String,
    },
    /// The effective record does not belong to the actual selected member.
    #[error("task {task:?} image ledger does not match its original member identity")]
    SourceBinding {
        /// Original selected member name.
        task: String,
    },
    /// A Docker ledger cannot prove the Open Lab descriptor's registry pin.
    #[error(
        "task {task:?} cannot use a Docker image ledger with an Open Lab descriptor pin; remove sandbox.image_ledger and use `aiperf eval run` with the exact descriptor pin directly (online resolution or a confirmed daemon-local hit is required)"
    )]
    OpenLabImagePin {
        /// Selected Open Lab task.
        task: String,
    },
    /// A decoded row fails the existing owning ledger semantics.
    #[error("invalid retained image ledger entry")]
    InvalidEntry,
    /// The ledger could not be read.
    #[error(transparent)]
    Ledger(#[from] ImageLedgerError),
    /// An entry digest could not be computed.
    #[error("image ledger entry digest: {0}")]
    Digest(#[from] serde_json::Error),
}

/// Binds tasks to the optional sandbox image ledger.
pub fn attach_ledger_images<'a>(
    tasks: impl IntoIterator<Item = &'a mut BoundHarborTask>,
    sandbox: &SandboxConfig,
) -> Result<(), ImageAttachError> {
    let Some(path) = &sandbox.image_ledger else {
        return Ok(());
    };
    let tasks: Vec<_> = tasks.into_iter().collect();
    if let Some(task) = tasks.iter().find(|task| task.openlab_image_pin().is_some()) {
        return Err(ImageAttachError::OpenLabImagePin {
            task: task.manifest.name.clone(),
        });
    }
    let ledger = ImageLedger::read(path, false)?;
    attach_prepared_images(tasks, &ledger)
}

/// Binds every task to its entry in `ledger`.
pub fn attach_prepared_images<'a>(
    tasks: impl IntoIterator<Item = &'a mut BoundHarborTask>,
    ledger: &ImageLedger,
) -> Result<(), ImageAttachError> {
    let tasks: Vec<_> = tasks.into_iter().collect();
    if !crate::execution::task::selection::has_complete_image_binding_order(
        &tasks.iter().map(|task| &**task).collect::<Vec<_>>(),
    ) {
        return Err(ImageAttachError::InvalidEntry);
    }
    if let Some(task) = tasks.iter().find(|task| task.openlab_image_pin().is_some()) {
        return Err(ImageAttachError::OpenLabImagePin {
            task: task.manifest.name.clone(),
        });
    }
    let prepared = tasks
        .iter()
        .map(|task| {
            select_prepared_images(
                crate::execution::task::source_identity::TaskSourceIdentity::from_manifest(
                    &task.manifest,
                ),
                task.verifier
                    .as_ref()
                    .map(crate::execution::task::selection::SeparateVerifierMetadata::from_bound),
                ledger,
                crate::execution::task::selection::prepared_image_step_ordinal(task),
            )
        })
        .collect::<Result<Vec<_>, ImageAttachError>>()?;
    if let Some(index) = ledger
        .matching_program_bindings(&tasks.iter().map(|task| &**task).collect::<Vec<_>>())
        .iter()
        .position(|matched| !matched)
    {
        return Err(ImageAttachError::VerifierBinding {
            task: tasks[index].manifest.name.clone(),
        });
    }
    for (task, images) in tasks.iter().zip(&prepared) {
        images.validate_for(task)?;
    }
    for (task, images) in tasks.into_iter().zip(prepared) {
        images.install_validated(task);
    }
    Ok(())
}

/// Move-only selection of one original ledger entry and both image bindings.
/// It performs no image inspection and retains no filesystem lookup for installation.
pub struct SelectedPreparedImages {
    source: crate::execution::task::source_identity::TaskSourceIdentity,
    verifier_metadata: Option<crate::execution::task::selection::SeparateVerifierMetadata>,
    authored_step_ordinal: Option<usize>,
    entry: ImageLedgerEntry,
    agent: crate::execution::task::image::PreparedImage,
    verifier: Option<crate::execution::task::image::PreparedVerifierImage>,
}

impl SelectedPreparedImages {
    /// Exact loaded entry; later host ledger replacement cannot change this selection.
    pub fn entry(&self) -> &ImageLedgerEntry {
        &self.entry
    }
    /// Existing plain hexadecimal SHA-256 entry domain, not an artifact BLAKE3 digest.
    pub fn entry_sha256(&self) -> &str {
        &self.agent.entry_sha256
    }
    /// Retained original member identity, not digest-derived execution storage names.
    pub fn source(&self) -> &crate::execution::task::source_identity::TaskSourceIdentity {
        &self.source
    }
    /// Rechecks all retained source and verifier inputs without mutating the task.
    pub fn validate_for(&self, task: &BoundHarborTask) -> Result<(), ImageAttachError> {
        if task.openlab_image_pin().is_some() {
            return Err(ImageAttachError::OpenLabImagePin {
                task: task.manifest.name.clone(),
            });
        }
        let source = crate::execution::task::source_identity::TaskSourceIdentity::from_manifest(
            &task.manifest,
        );
        if !task.image_workdir_pending
            && self
                .entry
                .agent_workdir
                .as_ref()
                .is_some_and(|workdir| workdir != &task.manifest.workdir)
        {
            return Err(ImageAttachError::SourceBinding {
                task: source.name.clone(),
            });
        }
        let verifier = task
            .verifier
            .as_ref()
            .map(crate::execution::task::selection::SeparateVerifierMetadata::from_bound);
        self.validate_inputs(
            &source,
            verifier.as_ref(),
            crate::execution::task::selection::prepared_image_step_ordinal(task),
        )
    }

    /// Rechecks retained original inputs without materializing a task or rereading the ledger.
    pub fn validate_inputs(
        &self,
        source: &crate::execution::task::source_identity::TaskSourceIdentity,
        verifier: Option<&crate::execution::task::selection::SeparateVerifierMetadata>,
        authored_step_ordinal: Option<usize>,
    ) -> Result<(), ImageAttachError> {
        if &self.source != source || self.authored_step_ordinal != authored_step_ordinal {
            return Err(ImageAttachError::SourceBinding {
                task: source.name.clone(),
            });
        }
        if self.verifier_metadata.as_ref() != verifier {
            return Err(ImageAttachError::VerifierBinding {
                task: source.name.clone(),
            });
        }
        Ok(())
    }
    /// Installs a consumed selection only after exact source/verifier revalidation.
    pub fn install(self, task: &mut BoundHarborTask) -> Result<(), ImageAttachError> {
        self.validate_for(task)?;
        self.install_validated(task);
        Ok(())
    }
    fn install_validated(self, task: &mut BoundHarborTask) {
        let Self {
            agent,
            verifier,
            entry,
            ..
        } = self;
        if task.image_workdir_pending
            && let Some(workdir) = entry.agent_workdir
        {
            task.manifest.workdir = workdir;
            task.image_workdir_pending = false;
        }
        task.image = TaskImage::Prepared(agent);
        if let (Some(binding), Some(image)) = (task.verifier.as_mut(), verifier) {
            binding.workdir = Some(image.workdir.clone());
            binding.registry_image = None;
            binding.image = Some(image);
        }
    }
}

/// Selects the original effective ledger entry and prepared pair before any task effects.
pub fn select_prepared_images(
    source: crate::execution::task::source_identity::TaskSourceIdentity,
    verifier_metadata: Option<crate::execution::task::selection::SeparateVerifierMetadata>,
    ledger: &ImageLedger,
    authored_step_ordinal: Option<usize>,
) -> Result<SelectedPreparedImages, ImageAttachError> {
    let entry = ledger
        .selected_entry_for(
            &source.lock_sha256,
            &source.normalized_package_digest,
            authored_step_ordinal,
        )
        .ok_or_else(|| ImageAttachError::Missing {
            task: source.name.clone(),
        })?;
    select_prepared_image_entry(
        source,
        verifier_metadata,
        entry.clone(),
        authored_step_ordinal,
    )
}

/// Validates and retains an original decoded row without reopening its host ledger.
pub fn select_prepared_image_entry(
    source: crate::execution::task::source_identity::TaskSourceIdentity,
    verifier_metadata: Option<crate::execution::task::selection::SeparateVerifierMetadata>,
    entry: ImageLedgerEntry,
    authored_step_ordinal: Option<usize>,
) -> Result<SelectedPreparedImages, ImageAttachError> {
    ledger::validate_entry(&entry).map_err(|_| ImageAttachError::InvalidEntry)?;
    if entry.lock_sha256 != source.lock_sha256
        || entry.normalized_package_digest != source.normalized_package_digest.as_str()
        || entry
            .authored_step_ordinal
            .is_some_and(|ordinal| ordinal != authored_step_ordinal.unwrap_or(0))
    {
        return Err(ImageAttachError::SourceBinding {
            task: source.name.clone(),
        });
    }
    // The ledger is package-keyed: repeated exact members share its effective row.
    // Its descriptive member labels do not replace the selected source identity.
    if !entry.matches_verifier_metadata(verifier_metadata.as_ref()) {
        return Err(ImageAttachError::VerifierBinding {
            task: source.name.clone(),
        });
    }
    let agent = entry.prepared_image()?;
    let verifier = entry
        .verifier
        .as_ref()
        .map(|image| image.prepared_image(agent.entry_sha256.clone()));
    Ok(SelectedPreparedImages {
        source,
        verifier_metadata,
        authored_step_ordinal,
        entry,
        agent,
        verifier,
    })
}

/// Digests all prepared images in task order; rejects mixed prepared/build images.
pub fn attached_ledger_digest(
    tasks: &[&BoundHarborTask],
) -> Result<Option<String>, ImageAttachError> {
    let tasks: Vec<&BoundHarborTask> = tasks
        .iter()
        .flat_map(|task| {
            task.prepared_program().map_or_else(
                || vec![*task],
                |program| program.bindings().iter().collect(),
            )
        })
        .collect();
    let mut digests = Vec::with_capacity(tasks.len());
    for task in &tasks {
        if let Some(verifier) = &task.verifier {
            let matches = match (&task.image, &verifier.image, &verifier.registry_image) {
                (TaskImage::Build, None, None) => true,
                (TaskImage::Build, Some(image), None) => {
                    image.entry_sha256.is_empty() && image.source_digest == verifier.source_digest
                }
                (TaskImage::Prepared(agent), Some(image), None) => {
                    agent.entry_sha256 == image.entry_sha256
                        && image.source_digest == verifier.source_digest
                }
                (TaskImage::Registry(agent), None, Some(image)) => {
                    agent.entry_sha256 == image.entry_sha256
                }
                _ => false,
            };
            if !matches {
                return Err(ImageAttachError::VerifierBinding {
                    task: task.manifest.name.clone(),
                });
            }
        }
        match &task.image {
            TaskImage::Prepared(prepared) => digests.push(prepared.entry_sha256.as_str()),
            TaskImage::Registry(prepared) => digests.push(prepared.entry_sha256.as_str()),
            TaskImage::Build => {}
        }
    }
    if tasks
        .iter()
        .any(|task| matches!(task.image, TaskImage::Prepared(_)))
        && tasks
            .iter()
            .any(|task| matches!(task.image, TaskImage::Registry(_)))
    {
        return Err(ImageAttachError::MixedBinding);
    }
    match digests.len() {
        0 => Ok(None),
        len if len == tasks.len() => Ok(Some(ledger::ledger_digest(digests))),
        _ => Err(ImageAttachError::Missing {
            task: tasks
                .iter()
                .find(|task| matches!(task.image, TaskImage::Build))
                .map(|task| task.manifest.name.clone())
                .unwrap_or_default(),
        }),
    }
}

/// One task's preparation failure.
#[derive(Debug, thiserror::Error)]
#[error("{stage}: {reason}")]
pub struct ImagePreparationError {
    /// The failing stage (`build`, `inspect`, `facts`).
    pub stage: &'static str,
    /// A bounded diagnostic.
    pub reason: String,
    /// Whether the provider classified a registry HTTP 429.
    pub is_registry_rate_limited: bool,
    /// Registry-provided Retry-After seconds, when the Docker CLI exposed them.
    pub retry_after_seconds: Option<u64>,
    /// The classified build failure's bounded redacted provider evidence.
    ///
    /// The eager image pool is a real consumer of this adapter, not the trial
    /// provisioning path: without this carrier the diagnostic the producer
    /// retained would be dropped here, leaving the operator the content-free
    /// `reason` and no private evidence anywhere. `TaskPrivateDiagnostic` masks
    /// `Debug`/`Display`, so the error's public surfaces stay content-free.
    pub diagnostic: Option<crate::runs::trial::provision_diagnostic::TaskPrivateDiagnostic>,
}

fn failed(stage: &'static str) -> impl Fn(String) -> ImagePreparationError {
    move |reason| ImagePreparationError {
        stage,
        reason,
        is_registry_rate_limited: false,
        retry_after_seconds: None,
        diagnostic: None,
    }
}

/// Qualifies an execution-format failure with a known platform remedy, or an
/// explicit UNRECORDED state without asserting that an emulation handler is missing.
fn naming_missing_emulation(
    emulation: Option<&ImageEmulation>,
) -> impl Fn(ImagePreparationError) -> ImagePreparationError + '_ {
    move |mut error| {
        if let Some(emulation) = emulation
            && error.reason.contains("exec format error")
        {
            error.reason = format!("{}; {}", error.reason, emulation.remedy());
        }
        error
    }
}

/// One task's prepared image and the free space observed in its container.
pub struct PreparedTaskImage {
    /// The ledger line to append.
    pub entry: ImageLedgerEntry,
    /// Free KiB on the daemon's image storage, as the task container saw it.
    pub available_kib: u64,
    /// Local base references observed after building (not input attestation).
    pub base_images: Vec<pool::BaseImageProvenance>,
}

/// `aiperf eval images` options.
#[derive(Clone)]
pub struct ImagesOptions {
    /// Reuse verified prepared images only; never build or pull, including the probe helper.
    pub offline: bool,
    /// Free-space watermark on the daemon's image storage.
    pub min_free_bytes: u64,
    /// Independently owned preparation workers; must be nonzero.
    pub concurrency: usize,
    /// Fallback logical-size heuristic, not a physical bound or disk quota.
    pub estimated_image_bytes: u64,
    /// Optional per-task logical base-size hints (bytes), from a recorded census.
    pub image_size_hints: std::collections::BTreeMap<String, pool::ImageSizeHint>,
    /// Optional calibrated logical-union estimate, bound to the exact unprepared
    /// package-digest set. Compressed bytes are not accepted as logical capacity.
    pub sharing_aware_hint: Option<pool::SharingAwareSizeHint>,
    /// Logical wrapper allowance per new image (not measured physical usage).
    pub wrapper_bytes: u64,
    /// Maximum total preparation executions for a registry-rate-limited member.
    pub registry_attempts: u32,
    /// Total global backoff budget; a longer Retry-After refuses rather than retrying early.
    pub registry_wait_budget: Duration,
    /// Bounded wait for another command's single cache-ledger writer.
    pub ledger_wait: Duration,
    /// Explicit transient allowance per worker; None uses the maximum selected
    /// unprepared logical base size (engineering policy, not a measured peak).
    pub scratch_bytes: Option<u64>,
    /// Optional observer, called by the single ledger owner only.
    pub progress: Option<std::sync::Arc<dyn pool::ImagesProgress>>,
    /// Ledger path whose immutable per-entry provenance receipts the owner writes.
    pub receipt_ledger_path: Option<std::path::PathBuf>,
    /// Operator-shutdown source shared with the owner, every worker and each
    /// bounded Docker pump. `None` (the programmatic default) runs to
    /// completion; the CLI installs one from SIGINT/SIGTERM ownership.
    pub cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    /// Clock construction for the owner and each worker thread; `None` uses
    /// the real clock. `Rc` clocks are not `Send`, so each thread builds its
    /// own through this factory. A virtual factory drives the owner's backoff
    /// schedule deterministically in tests; provider pumps refuse virtual
    /// clocks, so virtual factories pair with the fake runtime only.
    pub clock_factory: Option<
        std::sync::Arc<dyn Fn() -> std::rc::Rc<dyn aiperf_core::clock::Clock> + Send + Sync>,
    >,
}

impl ImagesOptions {
    /// Whether operator shutdown has been requested.
    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancellation
            .as_ref()
            .is_some_and(|cancel| cancel.is_cancelled())
    }

    /// Builds the calling thread's clock through the injected factory, or the
    /// real clock when no factory is installed.
    pub(crate) fn clock(&self) -> std::rc::Rc<dyn aiperf_core::clock::Clock> {
        match &self.clock_factory {
            Some(factory) => factory(),
            None => aiperf_core::clock::RealClock::new(),
        }
    }
}

impl std::fmt::Debug for ImagesOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ImagesOptions")
            .field("offline", &self.offline)
            .field("min_free_bytes", &self.min_free_bytes)
            .field("concurrency", &self.concurrency)
            .field("estimated_image_bytes", &self.estimated_image_bytes)
            .field("image_size_hints", &self.image_size_hints)
            .field("sharing_aware_hint", &self.sharing_aware_hint)
            .field("wrapper_bytes", &self.wrapper_bytes)
            .field("registry_attempts", &self.registry_attempts)
            .field("registry_wait_budget", &self.registry_wait_budget)
            .field("ledger_wait", &self.ledger_wait)
            .field("scratch_bytes", &self.scratch_bytes)
            .field("has_progress", &self.progress.is_some())
            .field("receipt_ledger_path", &self.receipt_ledger_path)
            .field("has_cancellation", &self.cancellation.is_some())
            .field("has_clock_factory", &self.clock_factory.is_some())
            .finish()
    }
}

impl Default for ImagesOptions {
    fn default() -> Self {
        Self {
            offline: false,
            min_free_bytes: 20 * 1024 * 1024 * 1024,
            concurrency: 4,
            estimated_image_bytes: 7 * 1024 * 1024 * 1024,
            image_size_hints: Default::default(),
            sharing_aware_hint: None,
            wrapper_bytes: 64_000_000,
            registry_attempts: 3,
            registry_wait_budget: Duration::from_secs(120),
            ledger_wait: Duration::from_secs(60),
            scratch_bytes: None,
            progress: None,
            receipt_ledger_path: None,
            cancellation: None,
            clock_factory: None,
        }
    }
}

/// One task's outcome in an `eval images` run.
#[derive(Clone, Debug, serde::Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum TaskImageOutcome {
    /// A ledger line was appended.
    Prepared {
        /// The task.
        task: String,
        /// The image trials will run.
        image_id: String,
        /// The uv version found, when one was.
        uv_version: Option<String>,
        /// Whether that uv version is a proven one.
        uv_is_proven: bool,
    },
    /// The ledger's existing line still verifies; nothing was rebuilt.
    Reused {
        /// The task.
        task: String,
        /// The ledger image.
        image_id: String,
        /// The uv version the ledger line records, when it found one.
        uv_version: Option<String>,
        /// Whether that uv version is a proven one.
        uv_is_proven: bool,
    },
    /// Preparation failed; no ledger line was written.
    Failed {
        /// The task.
        task: String,
        /// The failing stage.
        stage: String,
        /// Why.
        reason: String,
        /// The leaf name of the private no-follow artifact holding this
        /// failure's bounded redacted provider evidence, written beside the
        /// ledger when one landed. Only the name is public; the content never
        /// is.
        #[serde(skip_serializing_if = "Option::is_none")]
        diagnostic_file: Option<String>,
        /// The bounded redacted provider evidence itself, for the private
        /// artifact write only. `TaskPrivateDiagnostic` masks `Debug` and the
        /// field is never serialized.
        #[serde(skip)]
        diagnostic: Option<crate::runs::trial::provision_diagnostic::TaskPrivateDiagnostic>,
    },
    /// Not attempted: the disk watermark stopped the run first.
    Skipped {
        /// The task.
        task: String,
    },
}

/// `aiperf eval images`: prepares every task's image (in task order) into
/// the ledger at `ledger_path` on local services over `provider` (the
/// Docker daemon outside the CLI fake e2e), then drains the shared worker's
/// guard/reaper cleanup. Image-specific preparation owners retain their own leases.
pub async fn images_command(
    tasks: &[BoundHarborTask],
    options: ImagesOptions,
    ledger_path: &std::path::Path,
    provider: &crate::runs::trial::LocalProvider,
) -> anyhow::Result<Vec<TaskImageOutcome>> {
    let mut options = options;
    options.receipt_ledger_path = Some(ledger_path.to_owned());
    let clock = options.clock();
    let end = clock
        .now_ns()
        .saturating_add(i64::try_from(options.ledger_wait.as_nanos()).unwrap_or(i64::MAX));
    let mut ledger = loop {
        if options.is_cancelled() {
            // Operator shutdown wins over the ledger wait: the caller maps
            // this to E-STOP and exit 3, never a daemon error or a full wait.
            return Err(pool::ImagesPoolError::Shutdown.into());
        }
        match ImageLedgerWriter::open(ledger_path) {
            Err(ImageLedgerError::Busy { .. }) if clock.now_ns() < end => {
                clock.clone().sleep(100_000_000).await
            }
            result => break result?,
        }
    };
    Ok(pool::prepare_images(tasks, &options, &mut ledger, provider).await?)
}

#[cfg(test)]
use aiperf_test_support::scratch;

#[cfg(test)]
mod gate_tests {
    use std::collections::BTreeMap;

    use super::ledger::entry_digest;
    use super::*;
    use crate::execution::task::harbor::TaskManifest;
    use crate::runs::trial::images::ArtifactDigest;

    pub(super) fn task(name: &str) -> BoundHarborTask {
        let root = crate::runs::trial::images::scratch::tempdir();
        let digest = ArtifactDigest::from_bytes(name.as_bytes());
        BoundHarborTask::synthetic(
            TaskManifest {
                name: name.to_owned(),
                ordinal: 0,
                dataset_name: "d".to_owned(),
                lock_sha256: "lock".to_owned(),
                selection_sha256: "2".repeat(64),
                harbor_sha256: "3".repeat(64),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
                workdir: "/testbed".to_owned(),
                user: None,
                verifier_user: None,
                environment: BTreeMap::new(),
                verifier_environment: BTreeMap::new(),
                resources: None,
                agent_timeout: None,
                verifier_timeout: None,
                agent_network: crate::model::wire::policy::PhaseNetwork::NoNetwork,
                verifier_network: crate::model::wire::policy::PhaseNetwork::NoNetwork,
            },
            "x",
            root,
        )
    }

    fn entry(task: &BoundHarborTask) -> ImageLedgerEntry {
        ImageLedgerEntry {
            agent_workdir: None,
            authored_step_ordinal: None,
            schema: IMAGE_LEDGER_SCHEMA.to_owned(),
            task: task.manifest.name.clone(),
            ordinal: 0,
            lock_sha256: task.manifest.lock_sha256.clone(),
            normalized_package_digest: task.manifest.normalized_package_digest.as_str().to_owned(),
            built_image_id: format!("sha256:{}", "b".repeat(64)),
            image_id: format!("sha256:{}", "b".repeat(64)),
            os: "linux".to_owned(),
            architecture: "amd64".to_owned(),
            uv: UvRecord {
                version: None,
                path: None,
                is_proven: true,
            },
            built_size_bytes: 1,
            size_bytes: 1,
            emulation: None,
            verifier: None,
        }
    }

    fn ledger_of(entries: &[ImageLedgerEntry]) -> (tempfile::TempDir, ImageLedger) {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("images.jsonl");
        let mut writer = ImageLedgerWriter::open(&path).unwrap();
        for entry in entries {
            writer.append(entry.clone()).unwrap();
        }
        let ledger = ImageLedger::read(&path, false).unwrap();
        (root, ledger)
    }

    fn verifier_task(private_definition: bool) -> BoundHarborTask {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("tests")).unwrap();
        let verifier = if private_definition {
            "[verifier.environment]\ndocker_image = 'checker:source'\n"
        } else {
            "[verifier]\nenvironment_mode = 'separate'\n"
        };
        std::fs::write(
            root.path().join("task.toml"),
            format!(
                "schema_version = '1.0'\n[environment]\ndocker_image = 'agent:source'\n{verifier}"
            ),
        )
        .unwrap();
        std::fs::write(root.path().join("instruction.md"), "Fix it.").unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
        let imported = crate::source::import::HarborImporter::new(
            &crate::source::import::NativeSourceAcquirer,
        )
        .import(
            &crate::source::import::HarborSource::local(root.path().to_string_lossy().into_owned())
                .unwrap(),
        )
        .unwrap();
        BoundHarborTask::bind_package(&imported, "checker-fixture", None).unwrap()
    }

    #[test]
    fn openlab_pin_refuses_ledger_attachment_without_installing_a_stale_image() {
        let mut task = task("openlab-pinned");
        task.set_openlab_image_pin(format!(
            "registry.example/openlab@sha256:{}",
            "a".repeat(64)
        ));
        let (_root, ledger) = ledger_of(&[entry(&task)]);
        assert!(matches!(
            attach_prepared_images([&mut task], &ledger),
            Err(ImageAttachError::OpenLabImagePin { .. })
        ));
        assert!(matches!(task.image, TaskImage::Build));
        let (_empty_root, empty) = ledger_of(&[]);
        let error = attach_prepared_images([&mut task], &empty).unwrap_err();
        assert!(matches!(error, ImageAttachError::OpenLabImagePin { .. }));
        assert!(error.to_string().contains("aiperf eval run"));
        assert!(!error.to_string().contains("eval images"));
        assert!(!error.to_string().contains("prepared registry manifest"));
    }

    #[test]
    fn openlab_pin_refuses_before_absent_or_torn_ledger_read() {
        let root = tempfile::tempdir().unwrap();
        let absent = root.path().join("absent.jsonl");
        let torn = root.path().join("torn.jsonl");
        std::fs::write(&torn, b"not a valid ledger\n").unwrap();
        for path in [absent, torn] {
            let mut task = task("openlab-pinned");
            task.set_openlab_image_pin(format!(
                "registry.example/openlab@sha256:{}",
                "a".repeat(64)
            ));
            let sandbox: run_config::SandboxConfig =
                serde_json::from_value(serde_json::json!({"image_ledger": path})).unwrap();
            let error = attach_ledger_images([&mut task], &sandbox).unwrap_err();
            assert!(matches!(error, ImageAttachError::OpenLabImagePin { .. }));
            assert!(error.to_string().contains("aiperf eval run"));
            assert!(!error.to_string().contains("eval images"));
            assert!(!error.to_string().contains("prepared registry manifest"));
        }
    }

    #[test]
    fn separate_verifier_ledger_attachment_is_complete_atomic_and_digest_bound() {
        for private_definition in [false, true] {
            let mut agent_only = task("agent-only");
            let mut checker = verifier_task(private_definition);
            let mut checker_entry = entry(&checker);
            let (_root, incomplete) = ledger_of(&[entry(&agent_only), checker_entry.clone()]);
            assert!(matches!(
                attach_prepared_images([&mut agent_only, &mut checker], &incomplete),
                Err(ImageAttachError::VerifierBinding { .. })
            ));
            assert!(matches!(agent_only.image, TaskImage::Build));
            assert!(matches!(checker.image, TaskImage::Build));
            let binding = checker.verifier.as_ref().unwrap();
            checker_entry.verifier = Some(ledger::VerifierImageLedgerEntry {
                image_selection: None,
                compose_cache_observation: None,
                workdir: "/".into(),
                source_digest: binding.source_digest.clone(),
                built_image_id: format!("sha256:{}", "c".repeat(64)),
                image_id: format!("sha256:{}", "c".repeat(64)),
                os: "linux".into(),
                architecture: "arm64".into(),
                uv: UvRecord {
                    version: Some("unreviewed".into()),
                    path: Some("/uv".into()),
                    is_proven: false,
                },
                built_size_bytes: 2,
                size_bytes: 2,
                emulation: ImageEmulation::between(("linux", "arm64"), ("linux", "amd64")).unwrap(),
            });
            let mut stale = checker_entry.clone();
            stale.verifier.as_mut().unwrap().source_digest =
                ArtifactDigest::from_bytes(b"different-context");
            let (_stale_root, stale_ledger) = ledger_of(&[entry(&agent_only), stale]);
            assert!(matches!(
                attach_prepared_images([&mut agent_only, &mut checker], &stale_ledger),
                Err(ImageAttachError::VerifierBinding { .. })
            ));
            assert!(matches!(agent_only.image, TaskImage::Build));
            assert!(checker.verifier.as_ref().unwrap().image.is_none());
            let (root, complete) = ledger_of(&[entry(&agent_only), checker_entry.clone()]);
            let source = crate::execution::task::source_identity::TaskSourceIdentity::from_manifest(
                &checker.manifest,
            );
            let metadata = crate::execution::task::selection::separate_verifier_metadata(
                &checker.imported().unwrap().package,
            )
            .unwrap();
            let selected =
                select_prepared_images(source.clone(), metadata.clone(), &complete, None).unwrap();
            assert_eq!(selected.entry(), &checker_entry);
            let from_row = select_prepared_image_entry(
                source.clone(),
                metadata.clone(),
                checker_entry.clone(),
                None,
            )
            .unwrap();
            assert_eq!(from_row.entry_sha256(), selected.entry_sha256());
            let mut corrupt = checker_entry.clone();
            corrupt.image_id = format!("sha256:{}", "d".repeat(64));
            assert!(matches!(
                select_prepared_image_entry(source.clone(), metadata.clone(), corrupt, None),
                Err(ImageAttachError::InvalidEntry)
            ));
            let mut foreign = checker_entry.clone();
            foreign.lock_sha256.push_str("-foreign");
            assert!(matches!(
                select_prepared_image_entry(source.clone(), metadata.clone(), foreign, None),
                Err(ImageAttachError::SourceBinding { .. })
            ));

            assert_eq!(
                selected.entry_sha256(),
                entry_digest(&checker_entry).unwrap()
            );
            assert_eq!(selected.entry_sha256().len(), 64);
            assert!(
                selected
                    .entry_sha256()
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            );
            // The original loaded selection survives replacement of the source ledger file.
            std::fs::write(
                root.path().join("images.jsonl"),
                b"replacement is not a ledger",
            )
            .unwrap();
            assert!(ImageLedger::read(&root.path().join("images.jsonl"), false).is_err());
            let mut changed_source = source.clone();
            changed_source.ordinal += 1;
            assert!(matches!(
                select_prepared_images(changed_source, metadata.clone(), &complete, None)
                    .unwrap()
                    .validate_for(&checker),
                Err(ImageAttachError::SourceBinding { .. })
            ));
            let mut changed_source = source.clone();
            changed_source.name.push_str("-foreign");
            assert!(matches!(
                select_prepared_images(changed_source, metadata.clone(), &complete, None)
                    .unwrap()
                    .validate_for(&checker),
                Err(ImageAttachError::SourceBinding { .. })
            ));
            // Exact retained source/metadata is revalidated before any installation mutation.
            checker.manifest.ordinal += 1;
            assert!(matches!(
                selected.validate_for(&checker),
                Err(ImageAttachError::SourceBinding { .. })
            ));
            assert!(matches!(checker.image, TaskImage::Build));
            checker.manifest.ordinal -= 1;
            let original_directory = checker.verifier.as_ref().unwrap().workdir.clone();
            checker.verifier.as_mut().unwrap().workdir = Some("/foreign".into());
            assert!(matches!(
                selected.validate_for(&checker),
                Err(ImageAttachError::VerifierBinding { .. })
            ));
            assert!(checker.verifier.as_ref().unwrap().image.is_none());
            checker.verifier.as_mut().unwrap().workdir = original_directory;
            checker.set_image_override(Some("operator:must-not-replace-ledger".into()));
            selected.install(&mut checker).unwrap();
            assert!(
                matches!(&checker.image, TaskImage::Prepared(image) if image.image_id == checker_entry.image_id)
            );
            // Restore the uninstalled verifier directory before the ordinary corpus attachment.
            checker.verifier.as_mut().unwrap().workdir = metadata.as_ref().unwrap().workdir.clone();

            attach_prepared_images([&mut agent_only, &mut checker], &complete).unwrap();
            let TaskImage::Prepared(agent) = &checker.image else {
                panic!("agent binding");
            };
            let verifier = checker.verifier.as_ref().unwrap().image.as_ref().unwrap();
            assert_ne!(agent.image_id, verifier.image_id);
            assert_eq!(agent.entry_sha256, verifier.entry_sha256);
            assert!(verifier.emulation.is_some());
            assert!(!verifier.uv_is_proven);
            assert!(
                attached_ledger_digest(&[&agent_only, &checker])
                    .unwrap()
                    .is_some()
            );
            checker.verifier.as_mut().unwrap().image = None;
            assert!(matches!(
                attached_ledger_digest(&[&checker]),
                Err(ImageAttachError::VerifierBinding { .. })
            ));
        }
    }

    #[test]
    fn missing_ledger_images_are_refused_and_build_images_need_no_digest() {
        let mut a = task("a");
        let mut b = task("b");
        let (_root, partial) = ledger_of(&[entry(&a)]);
        let error = attach_prepared_images([&mut a, &mut b], &partial).unwrap_err();
        assert!(matches!(error, ImageAttachError::Missing { ref task } if task == "b"));
        assert_eq!(attached_ledger_digest(&[&task("c")]).unwrap(), None);
    }

    /// Attached images pass the gate, and the digest is the ledger
    /// digest over the members' entries in order.
    #[test]
    fn attached_images_pass_and_bind_the_ledger_digest() {
        let mut a = task("a");
        let mut b = task("b");
        let entries = [entry(&a), entry(&b)];
        let (_root, ledger) = ledger_of(&entries);
        attach_prepared_images([&mut a, &mut b], &ledger).unwrap();
        let TaskImage::Prepared(prepared) = &a.image else {
            panic!("attached");
        };
        assert_eq!(prepared.image_id, entries[0].image_id);
        let digest = attached_ledger_digest(&[&a, &b]).unwrap().unwrap();
        let expected = ledger::ledger_digest(
            entries
                .iter()
                .map(|entry| entry_digest(entry).unwrap())
                .collect::<Vec<_>>()
                .iter()
                .map(String::as_str),
        );
        assert_eq!(digest, expected);
        assert_ne!(
            digest,
            attached_ledger_digest(&[&b, &a]).unwrap().unwrap(),
            "member order is part of the digest"
        );
        // Mixed prepared and built images are refused, not half-digested.
        let built = task("c");
        assert!(matches!(
            attached_ledger_digest(&[&a, &built]),
            Err(ImageAttachError::Missing { .. })
        ));
    }

    #[test]
    fn repeated_exact_members_share_the_effective_package_keyed_image() {
        let mut a = task("a");
        let mut b = task("b");
        b.manifest.name = a.manifest.name.clone();
        b.manifest.ordinal = 2;
        b.manifest.source_digest = a.manifest.source_digest.clone();
        b.manifest.normalized_package_digest = a.manifest.normalized_package_digest.clone();
        let mut last = entry(&b);
        last.ordinal = 2;
        let entries = [entry(&a), last];
        let (_root, ledger) = ledger_of(&entries);
        attach_prepared_images([&mut a, &mut b], &ledger).unwrap();
        let TaskImage::Prepared(prepared) = &a.image else {
            panic!("attached");
        };
        assert_eq!(prepared.image_id, entries[1].image_id);
        let TaskImage::Prepared(other) = &b.image else {
            panic!("repeated member attachment");
        };
        assert_eq!(prepared.entry_sha256, other.entry_sha256);
        assert_eq!(prepared.entry_sha256, entry_digest(&entries[1]).unwrap());
        let digest = attached_ledger_digest(&[&a, &b]).unwrap().unwrap();
        let expected = ledger::ledger_digest(
            entries
                .iter()
                .map(|_| entry_digest(&entries[1]).unwrap())
                .collect::<Vec<_>>()
                .iter()
                .map(String::as_str),
        );
        assert_eq!(digest, expected);
        assert_eq!(
            digest,
            attached_ledger_digest(&[&b, &a]).unwrap().unwrap(),
            "repeated identical images retain the same image-only corpus digest"
        );
        // Mixed prepared and built images are refused, not half-digested.
        let built = task("c");
        assert!(matches!(
            attached_ledger_digest(&[&a, &built]),
            Err(ImageAttachError::Missing { .. })
        ));
    }

    #[test]
    fn exec_format_errors_under_emulation_name_the_missing_emulation() {
        let emulated = naming_missing_emulation(Some(&ImageEmulation::Amd64OnArm64));
        let error = emulated(failed("build")(
            "exec /bin/sh: exec format error".to_owned(),
        ));
        assert!(
            error.reason.contains("qemu-user-static"),
            "{}",
            error.reason
        );
        assert_eq!(error.stage, "build");
        // Docker's own failure to run a cross-platform image keeps its error
        // and names the handler that would run it.
        let cross = ImageEmulation::between(("linux", "riscv64"), ("linux", "amd64"))
            .unwrap()
            .unwrap();
        let error = naming_missing_emulation(Some(&cross))(failed("facts")(
            "exec /bin/sh: exec format error".to_owned(),
        ));
        assert!(
            error.reason.starts_with("exec /bin/sh: exec format error; this linux/amd64 Docker daemon cannot execute linux/riscv64 binaries; register a binfmt handler for riscv64"),
            "{}",
            error.reason
        );
        // A native image, or any other failure, keeps its diagnostic.
        for (emulation, reason) in [
            (None, "exec /bin/sh: exec format error"),
            (
                Some(&ImageEmulation::Amd64OnArm64),
                "no space left on device",
            ),
        ] {
            let error = naming_missing_emulation(emulation)(failed("facts")(reason.to_owned()));
            assert_eq!(error.reason, reason);
        }
    }
}
