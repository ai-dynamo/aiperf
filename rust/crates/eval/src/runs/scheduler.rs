// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The eval suite scheduler: `aiperf eval run`
//! over a Harbor suite, `eval resume` and `eval regrade`.
//!
//! A suite is every (task, endpoint profile, repetition) **trial** of an
//! `aiperf.eval/1` document, in the interleaved order
//! `(repetition, shuffled(task; seed), endpoint profile)`. One scheduler
//! thread admits **trials** — executions of the trial lifecycle — to a
//! [`worker::WorkerPool`] of `current_thread` + `LocalSet` threads, each
//! trial on its own request plane and environments. Admission passes the
//! [`aiperf_workloads::agent::admission::AdmissionBreaker`], the
//! [`capacity::ResourceCapacityLedger`] and the per-profile model permits.
//!
//! The run directory:
//!
//! ```text
//! DIR/plan.json            Protected  the materialized plan; its digest binds the journal
//! DIR/journal.jsonl        Protected  the suite journal ([`journal`]), fsynced per record
//! DIR/journal.<n>.jsonl    Protected  regrade generation n (never edits an earlier one)
//! DIR/results.jsonl        Protected  one aiperf.eval.result/1 row per trial, from the journal
//! DIR/records/<p>.jsonl    Protected  journaled trials' standard records, journal order
//! DIR/trials/<p>/<t>/rep-<n>/trial-<m>/   Sensitive
//!     trajectory.jsonl blobs/ blobs.idx records.jsonl patch.diff trial.json
//!     raw.jsonl (only with `capture.raw`: the client raw-capture lane)
//!     verify-<g>/{verification.json, stdout.txt, stderr.txt, blobs/, blobs.idx}
//! ```
//!
//! Resume replays the journal: finished keys are skipped; a started trial
//! with a persisted frozen patch reruns Verify only (fresh verification);
//! anything else in flight becomes the repetition's next trial; the containers
//! of the crashed run are swept by the run label first. Retries cover
//! infrastructure failures and transient provider failures; a verifier
//! fault on a frozen patch reruns Verify only. Regrade re-verifies every
//! final trial's frozen patch through the same verify-only path into a new
//! journal generation.
//!
//! Exact resource cleanup is a close-time custody contract: an execution
//! whose environment close failed keeps its capacity reservation charged
//! until release is proven. A pass that drains with cleanup pending closes
//! only after the closing run-label sweep confirms release and every pending
//! execution holds its journaled terminal; otherwise the run fails honestly
//! and unclosed. On a resumed pass, a provider without its own custody
//! ledger (Docker CLI, fake) reconstructs that pending custody from the
//! journaled records' teardown evidence; a Task source's custody ledger is
//! the sole authority for its own executions.

pub mod admission;
pub mod assembly;
pub mod capacity;
pub mod frame_channel;
pub mod live;
mod node_records;
pub mod observe;
pub mod observe_trial;
pub mod observe_v2;
pub mod plan;
mod profile_abort;
pub mod progress;
// The suite's admission loop and journal replay.
pub mod driver;
pub mod services;
pub mod step_program;
pub mod trial_worker;
pub mod worker;

#[cfg(test)]
mod tests;

#[cfg(all(test, unix))]
use aiperf_core::clock::test_util::frozen_clock;

#[cfg(test)]
use aiperf_core::clock::test_util::fixture_clock;

// Internal alias of the run config for this crate's `crate::runs::scheduler::` paths;
// consumers import `crate::capture` directly.
pub(crate) use crate::capture::run_config;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;

use crate::model::report::classification::TrialClassification;
use aiperf_core::clock::Clock;
use aiperf_workloads::agent::admission::{AdmissionBreaker, AdmissionPolicy, AdmissionProbe};
use aiperf_workloads::agent::api::environment::EnvLabel;
use serde::Serialize;

use self::assembly::{FinalOutcome, assemble_records, final_outcomes, write_results};
use self::capacity::{CapacityError, ResourceCapacityLedger, ResourceLimits, TrialResources};
use self::driver::{
    Admission, DriveOutcome, EvalRunHooks, Replay, drive, initial_work, undecided_retry,
};
use self::plan::{EvalRunPlanDocument, PlannedTask, repetition_order};
use self::trial_worker::{DriverSelection, EvalRunContext, HarborWorkerFactory, ProviderSelection};
use self::worker::{TrialMode, TrialWork, WorkerPool};
use crate::execution::task::harbor::BoundHarborTask;
use crate::model::wire::journal::EvalJournalEvent;
use crate::model::wire::journal::JOURNAL_SCHEMA;
use crate::model::wire::policy::VerifyMode;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use crate::runs::journal;
use crate::runs::journal::EvalJournal;
use crate::runs::journal::EvalJournalRecord;
use crate::runs::journal::JournalError;
use crate::runs::scheduler::run_config::{EvalRunConfig, PoolSize, RunConfig};

/// The bound on reading `plan.json` back.
pub(crate) const MAX_PLAN_BYTES: u64 = 64 * 1024 * 1024;
/// The default per-trial CPU request when a task declares none.
const DEFAULT_TRIAL_CPU_MILLIS: u64 = 1000;
/// The default per-trial memory request when a task declares none (the
/// plan's 4 GiB per trial).
const DEFAULT_TRIAL_MEMORY_BYTES: u64 = 4 << 30;
/// The trials pool's hard ceiling.
const MAX_AUTO_TRIALS: usize = 24;

/// Why an eval run could not plan, run, resume or regrade.
#[derive(Debug, thiserror::Error)]
pub enum EvalRunError {
    /// Unsupported terminal evidence cannot be retried as native suite work.
    #[error(transparent)]
    UnsupportedTerminal(#[from] trial_worker::UnsupportedEvalRunTerminal),
    /// The plan or the bound dataset is unusable.
    #[error("{0}")]
    Plan(String),
    /// The plan's routing header names a schema/kind this build does not read.
    ///
    /// A distinct arm rather than a [`Self::Plan`] string so a read-only
    /// projection can echo this diagnostic — the classifier names only the
    /// bounded, debug-escaped routing tags and no payload.
    #[error(transparent)]
    PlanRouting(#[from] crate::runs::run_plan::classification::PlanClassificationError),
    /// The plan's own configuration failed `config.validate()`.
    ///
    /// A distinct arm rather than a [`Self::Plan`] string because this is the
    /// one plan refusal whose text can name a task, endpoint or model: a
    /// read-only projection (`eval status`, `eval view`) keeps its tag-less
    /// sentence for this arm, while every other plan fault — this release's
    /// fixed artifact-shape sentences and the plan's own I/O error — carries no
    /// such value and is echoed.
    #[error("{0}")]
    PlanConfig(String),
    /// The run directory could not be created, read or written.
    #[error("{0}")]
    Io(String),
    /// This platform or filesystem cannot provide the atomic no-replace
    /// publication a fresh run root requires.
    ///
    /// A distinct arm rather than an [`Self::Io`] string so a caller can
    /// classify the refusal as an unsupported capability instead of a
    /// preparation fault, and so the classification cannot drift from the
    /// refusal's text.
    #[error("{0}")]
    UnsupportedRootPublication(String),
    /// The journal could not be created, read or appended.
    #[error(transparent)]
    Journal(#[from] JournalError),
    /// A worker failed.
    #[error("eval run worker: {0}")]
    Worker(String),
    /// A task can never be admitted by the host's capacity.
    #[error(transparent)]
    Capacity(#[from] CapacityError),
    /// Resume or regrade found a plan whose digest differs from the
    /// journal's: the run directory, the lock or the build changed.
    #[error(
        "plan key mismatch: the journal was written for plan {journal}, but the run directory's \
         plan, re-bound to the dataset and this build, is {current}; refusing to mix runs"
    )]
    PlanMismatch {
        /// The journal's plan digest.
        journal: String,
        /// The recomputed plan digest.
        current: String,
    },
    /// Another process holds the run directory (a live run, resume or
    /// regrade): one process per run directory.
    #[error(
        "another aiperf process holds the run directory {0}; a run directory takes one \
         `eval run`, `eval resume` or `eval regrade` at a time"
    )]
    Busy(PathBuf),
    /// A test-injected crash.
    #[error("injected crash")]
    InjectedCrash,
}

/// A pass's exclusive hold on its run directory, released on drop.
///
/// A second process resuming a live run (or running `eval regrade` on it)
/// would sweep the live process's labelled containers and interleave journal
/// appends (duplicate sequence numbers the journal reader refuses as
/// corrupt), destroying the run's resumability. Every pass holds the same private
/// run-root anchor, even before a plan exists. When a real plan is present its
/// descriptor is also locked, preserving exclusion with plan-file-only writers.
/// No plan is fabricated for locking. The empty anchor stays in place; it is
/// not a stale-lock sentinel and must not be unlinked while a pass holds it.
#[derive(Debug)]
pub struct RunDirLock {
    anchor: std::fs::File,
    plan: Option<std::fs::File>,
    root: PathBuf,
    #[cfg(unix)]
    directory: std::fs::File,
}

impl Drop for RunDirLock {
    fn drop(&mut self) {
        // Close-on-exec does not prevent a concurrent fork from retaining this
        // open file description until exec. Closing our fd alone can therefore
        // leave a completed pass's lock held by an unrelated child. Unlock the
        // shared description at the ownership boundary instead.
        if let Some(plan) = &self.plan
            && let Err(error) = plan.unlock()
        {
            tracing::warn!(lock = "plan", %error, "failed to release run-directory lock; closing its descriptor");
        }
        if let Err(error) = self.anchor.unlock() {
            tracing::warn!(lock = "anchor", %error, "failed to release run-directory lock; closing its descriptor");
        }
    }
}

impl RunDirLock {
    /// Absolute existing run directory this guard exclusively holds.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Takes the exclusive hold on `run_dir`; a second holder fails fast with
    /// [`EvalRunError::Busy`].
    pub fn acquire(run_dir: &Path) -> Result<Self, EvalRunError> {
        let root = std::path::absolute(run_dir)
            .map_err(|error| EvalRunError::Io(format!("resolving run directory: {error}")))?;
        #[cfg(unix)]
        let directory = aiperf_core::fsio::artifact_file::open_run_directory(&root)
            .map_err(|error| EvalRunError::Io(format!("opening run directory: {error}")))?;
        let anchor_path = root.join(aiperf_core::fsio::artifact_file::RUN_LOCK_NAME);
        #[cfg(unix)]
        let anchor = Self::open_anchor_at(&directory, &anchor_path)?;
        #[cfg(not(unix))]
        let anchor = Self::open_anchor(&root, &anchor_path)?;
        Self::lock_descriptor(&anchor, run_dir, &anchor_path)?;
        // Construct the owner before any further failure: Drop explicitly
        // unlocks the acquired anchor even if another fork retained its fd.
        let mut guard = Self {
            anchor,
            plan: None,
            root,
            #[cfg(unix)]
            directory,
        };
        let path = guard.root.join("plan.json");
        #[cfg(unix)]
        let plan =
            aiperf_core::fsio::artifact_file::open_regular_file_at(&guard.directory, "plan.json")
                .map_err(|error| match error.downcast::<std::io::Error>() {
                    Ok(error) => error,
                    Err(error) => std::io::Error::other(error),
                });
        #[cfg(not(unix))]
        let plan = aiperf_core::fsio::artifact_file::open_no_follow(&path);
        match plan {
            Ok(plan) => {
                Self::lock_descriptor(&plan, run_dir, &path)?;
                guard.plan = Some(plan);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(EvalRunError::Io(format!("{}: {error}", path.display()))),
        }
        Ok(guard)
    }

    /// Takes the exclusive hold on a run directory the caller already holds.
    ///
    /// The lock derives from the descriptor the caller verified, never from a
    /// fresh pathname lookup: a location replaced between the caller's identity
    /// check and this acquisition would otherwise take the lock on the
    /// successor's `plan.json` while the caller's own custody still names the
    /// original. `label` is the caller's descriptive path for diagnostics and
    /// for the provider's own run identity; it is never re-opened here.
    ///
    /// # Errors
    ///
    /// [`EvalRunError::Busy`] when another holder owns the root, and
    /// [`EvalRunError::Io`] when the held descriptor's anchor or plan cannot be
    /// opened or locked.
    #[cfg(unix)]
    pub fn acquire_held(directory: &std::fs::File, label: &Path) -> Result<Self, EvalRunError> {
        let root = std::path::absolute(label)
            .map_err(|error| EvalRunError::Io(format!("resolving run directory: {error}")))?;
        let directory = directory.try_clone().map_err(|error| {
            EvalRunError::Io(format!("retaining run directory custody: {error}"))
        })?;
        let anchor_path = root.join(aiperf_core::fsio::artifact_file::RUN_LOCK_NAME);
        let anchor = Self::open_anchor_at(&directory, &anchor_path)?;
        Self::lock_descriptor(&anchor, &root, &anchor_path)?;
        let mut guard = Self {
            anchor,
            plan: None,
            root,
            directory,
        };
        let path = guard.root.join("plan.json");
        let plan =
            aiperf_core::fsio::artifact_file::open_regular_file_at(&guard.directory, "plan.json")
                .map_err(|error| match error.downcast::<std::io::Error>() {
                    Ok(error) => error,
                    Err(error) => std::io::Error::other(error),
                });
        match plan {
            Ok(plan) => {
                Self::lock_descriptor(&plan, &guard.root, &path)?;
                guard.plan = Some(plan);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(EvalRunError::Io(format!("{}: {error}", path.display()))),
        }
        Ok(guard)
    }

    #[cfg(not(unix))]
    fn open_anchor(root: &Path, path: &Path) -> Result<std::fs::File, EvalRunError> {
        match std::fs::symlink_metadata(path) {
            Ok(metadata) if !metadata.is_file() => {
                return Err(EvalRunError::Io(
                    "run lock anchor is not a regular file".into(),
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(EvalRunError::Io(format!("{}: {error}", path.display()))),
        }
        let mut options = std::fs::OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK);
        }
        let file = options
            .open(path)
            .map_err(|error| EvalRunError::Io(format!("{}: {error}", path.display())))?;
        let metadata = file
            .metadata()
            .map_err(|error| EvalRunError::Io(error.to_string()))?;
        if !metadata.is_file() || metadata.len() != 0 {
            return Err(EvalRunError::Io(
                "run lock anchor is not an empty regular file".into(),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            // SAFETY: geteuid has no pointer arguments or side effects.
            let uid = unsafe { libc::geteuid() };
            if metadata.uid() != uid || metadata.nlink() != 1 || metadata.mode() & 0o777 != 0o600 {
                return Err(EvalRunError::Io(
                    "run lock anchor is not private owned state".into(),
                ));
            }
        }
        file.sync_all()
            .map_err(|error| EvalRunError::Io(error.to_string()))?;
        #[cfg(unix)]
        std::fs::File::open(root)
            .and_then(|directory| directory.sync_all())
            .map_err(|error| EvalRunError::Io(error.to_string()))?;
        #[cfg(not(unix))]
        let _ = root;
        Ok(file)
    }

    #[cfg(unix)]
    fn open_anchor_at(
        directory: &std::fs::File,
        path: &Path,
    ) -> Result<std::fs::File, EvalRunError> {
        use std::os::fd::{AsRawFd, FromRawFd};
        let mut stat = std::mem::MaybeUninit::uninit();
        // SAFETY: a fixed single leaf under retained custody; stat initializes only on success.
        let observed = unsafe {
            libc::fstatat(
                directory.as_raw_fd(),
                aiperf_core::fsio::artifact_file::RUN_LOCK_NAME_C.as_ptr(),
                stat.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if observed == 0 {
            // SAFETY: successful fstatat initialized this value without following a link.
            if unsafe { stat.assume_init() }.st_mode & libc::S_IFMT != libc::S_IFREG {
                return Err(EvalRunError::Io(
                    "run lock anchor is not a regular file".into(),
                ));
            }
        } else {
            let error = std::io::Error::last_os_error();
            if error.kind() != std::io::ErrorKind::NotFound {
                return Err(EvalRunError::Io(format!("{}: {error}", path.display())));
            }
        }
        // SAFETY: fixed checked leaf, original no-follow/nonblocking read-write create flags.
        let descriptor = unsafe {
            libc::openat(
                directory.as_raw_fd(),
                aiperf_core::fsio::artifact_file::RUN_LOCK_NAME_C.as_ptr(),
                libc::O_CREAT
                    | libc::O_RDWR
                    | libc::O_CLOEXEC
                    | libc::O_NOFOLLOW
                    | libc::O_NONBLOCK,
                0o600,
            )
        };
        if descriptor < 0 {
            return Err(EvalRunError::Io(format!(
                "{}: {}",
                path.display(),
                std::io::Error::last_os_error()
            )));
        }
        // SAFETY: successful openat returned a new owned descriptor.
        let file = unsafe { std::fs::File::from_raw_fd(descriptor) };
        let metadata = file
            .metadata()
            .map_err(|error| EvalRunError::Io(error.to_string()))?;
        if !metadata.is_file() || metadata.len() != 0 {
            return Err(EvalRunError::Io(
                "run lock anchor is not an empty regular file".into(),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            // SAFETY: geteuid has no pointer arguments or side effects.
            let uid = unsafe { libc::geteuid() };
            if metadata.uid() != uid || metadata.nlink() != 1 || metadata.mode() & 0o777 != 0o600 {
                return Err(EvalRunError::Io(
                    "run lock anchor is not private owned state".into(),
                ));
            }
        }
        file.sync_all()
            .map_err(|error| EvalRunError::Io(error.to_string()))?;
        #[cfg(unix)]
        directory
            .sync_all()
            .map_err(|error| EvalRunError::Io(error.to_string()))?;
        Ok(file)
    }

    fn lock_descriptor(
        file: &std::fs::File,
        run_dir: &Path,
        path: &Path,
    ) -> Result<(), EvalRunError> {
        match file.try_lock() {
            Ok(()) => Ok(()),
            Err(std::fs::TryLockError::WouldBlock) => Err(EvalRunError::Busy(run_dir.to_owned())),
            Err(std::fs::TryLockError::Error(error)) => Err(EvalRunError::Io(format!(
                "locking {}: {error}",
                path.display()
            ))),
        }
    }
    /// Borrows retained directory authority; root() remains its original descriptive label.
    pub fn directory(&self) -> Result<&std::fs::File, EvalRunError> {
        #[cfg(unix)]
        {
            Ok(&self.directory)
        }
        #[cfg(not(unix))]
        {
            Err(EvalRunError::Io(
                "descriptor-relative suite directory is unavailable".into(),
            ))
        }
    }

    /// Read and strictly validate the recorded plan through the held descriptor.
    ///
    /// The plan is read through the descriptor this pass already holds, never by
    /// re-opening the pathname, so a root replaced at the same path cannot
    /// substitute its plan for the one this pass is continuing. An absent plan
    /// is a plan refusal: a retained pass continues a run that published one.
    ///
    /// # Errors
    ///
    /// [`EvalRunError::Plan`] when no plan was recorded or the recorded bytes are
    /// not a scheduled eval run plan, [`EvalRunError::PlanRouting`] when the
    /// routing header names a schema/kind this build does not read,
    /// [`EvalRunError::PlanConfig`] when the routed plan's configuration is
    /// invalid, and [`EvalRunError::Io`] when the held descriptor cannot be
    /// read.
    pub fn read_plan(&self) -> Result<EvalRunPlanDocument, EvalRunError> {
        let Some(plan) = &self.plan else {
            return Err(EvalRunError::Plan(
                "plan.json is not a valid eval run plan".to_owned(),
            ));
        };
        use std::io::{Read as _, Seek as _};
        let io = |error: std::io::Error| EvalRunError::Io(error.to_string());
        let mut file = plan.try_clone().map_err(io)?;
        file.seek(std::io::SeekFrom::Start(0)).map_err(io)?;
        let mut bytes = Vec::new();
        file.take(MAX_PLAN_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(io)?;
        if bytes.len() as u64 > MAX_PLAN_BYTES {
            return Err(EvalRunError::Plan("plan.json exceeds its bound".to_owned()));
        }
        validate_plan_bytes(&bytes)
    }
}

/// The host's capacity, from which `auto` pools and resource limits are sized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostCapacity {
    /// CPU capacity in millicores, including fractional admitted cores.
    pub cpu_millis: u64,
    /// Physical or admitted memory in bytes.
    pub memory_bytes: u64,
    /// Optional externally admitted bound on concurrent trial reservations.
    pub max_trial_slots: Option<usize>,
}

impl HostCapacity {
    /// The running host's cores and physical memory (Linux `MemTotal`, macOS
    /// `hw.memsize`); an unreadable size falls back to one trial's budget.
    pub fn detect() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        let memory_bytes = physical_memory_bytes().unwrap_or(DEFAULT_TRIAL_MEMORY_BYTES);
        Self {
            cpu_millis: u64::try_from(cores)
                .unwrap_or(u64::MAX)
                .saturating_mul(1000),
            memory_bytes,
            max_trial_slots: None,
        }
    }

    /// Exact weighted capacities for the resolved trial pool.
    pub fn resource_limits(&self, trial_slots: usize) -> Result<ResourceLimits, CapacityError> {
        ResourceLimits::new(
            self.cap_trial_slots(trial_slots),
            self.cpu_millis,
            self.memory_bytes,
        )
    }

    fn cap_trial_slots(&self, trial_slots: usize) -> usize {
        self.max_trial_slots
            .map_or(trial_slots, |maximum| trial_slots.min(maximum))
    }
}

#[cfg(not(target_os = "macos"))]
fn physical_memory_bytes() -> Option<u64> {
    aiperf_core::host_probe::host_memory::host_meminfo_field_bytes("MemTotal")
}

#[cfg(target_os = "macos")]
fn physical_memory_bytes() -> Option<u64> {
    let mut bytes = 0_u64;
    let mut length = std::mem::size_of::<u64>();
    // SAFETY: `hw.memsize` is a 64-bit integer; the out-pointer and length
    // describe the live `bytes`, and no new value is written.
    let status = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut bytes).cast(),
            &raw mut length,
            std::ptr::null_mut(),
            0,
        )
    };
    (status == 0 && length == std::mem::size_of::<u64>() && bytes > 0).then_some(bytes)
}

/// The resolved pool sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ResolvedPools {
    /// Concurrent trials (worker threads).
    pub trials: usize,
    /// Concurrent verifications.
    pub verifiers: usize,
    /// Concurrent image builds and environment opens.
    pub docker_ops: usize,
}

/// Sizes the pools: `trials: auto` is
/// `min(⌊0.75·cores⌋, 24, ⌊memory / 4 GiB⌋)`, at least 1; `verifiers: auto`
/// equals the resolved trials pool.
pub fn resolve_pools(run: &RunConfig, host: HostCapacity) -> ResolvedPools {
    let trials = host.cap_trial_slots(match run.concurrency.trials {
        PoolSize::Fixed(size) => size as usize,
        PoolSize::Auto => usize::try_from(host.cpu_millis.saturating_mul(3) / 4000)
            .unwrap_or(usize::MAX)
            .min(MAX_AUTO_TRIALS)
            .min(
                usize::try_from(host.memory_bytes / DEFAULT_TRIAL_MEMORY_BYTES)
                    .unwrap_or(usize::MAX),
            )
            .max(1),
    });
    let verifiers = match run.concurrency.verifiers {
        PoolSize::Fixed(size) => size as usize,
        PoolSize::Auto => trials,
    };
    ResolvedPools {
        trials,
        verifiers,
        docker_ops: run.concurrency.docker_ops as usize,
    }
}

/// Which constraint sized an `auto` pool, for the suite-start log line:
/// resolved pool sizes are otherwise never reported, leaving an operator
/// unable to see what the scheduler is working with.
fn pool_binding(configured: PoolSize, resolved: usize, host: HostCapacity) -> &'static str {
    match configured {
        PoolSize::Fixed(size) if resolved < size as usize => "admitted trial capacity",
        PoolSize::Fixed(_) => "configured",
        PoolSize::Auto => {
            let cpu =
                usize::try_from(host.cpu_millis.saturating_mul(3) / 4000).unwrap_or(usize::MAX);
            let memory = usize::try_from(host.memory_bytes / DEFAULT_TRIAL_MEMORY_BYTES)
                .unwrap_or(usize::MAX);
            let uncapped = cpu.min(memory).clamp(1, MAX_AUTO_TRIALS);
            if resolved < uncapped {
                "admitted trial capacity"
            } else if resolved <= 1 && cpu.min(memory) == 0 {
                "floor of 1"
            } else if cpu <= memory && cpu <= MAX_AUTO_TRIALS {
                "host cpu"
            } else if memory <= MAX_AUTO_TRIALS {
                "host memory"
            } else {
                "trials ceiling"
            }
        }
    }
}

/// Sweeps every container still carrying a run label (the orphan backstop
/// at resume and at close).
pub type Sweeper = Box<dyn Fn(EnvLabel) -> Pin<Box<dyn Future<Output = Result<usize, String>>>>>;

/// What an eval run runs on (worker-local pieces are built per worker).
pub struct EvalRunServices {
    /// Host-only opt-in for metadata-only native playback artifacts.
    /// This does not select trajectory payload retention or change authoring config.
    pub capture_playback: bool,
    /// Optional host-opened native completion artifact, never selected by a task.
    pub node_records: Option<aiperf_results::records::record_lane::EvalNodeRecordArtifact>,
    /// The container provider every worker builds.
    pub provider: ProviderSelection,
    /// How every worker runs agent sessions.
    pub driver: DriverSelection,
    /// The breaker's environment probes.
    pub probes: Vec<AdmissionProbe>,
    /// The breaker's policy.
    pub breaker: AdmissionPolicy,
    /// The host's capacity.
    pub host: HostCapacity,
    /// The run-label sweep, when the provider supports it.
    pub sweeper: Option<Sweeper>,
    /// The scheduler thread's real clock (journal times, the breaker window).
    pub clock: Rc<dyn Clock>,
    /// Fresh-root ownership and durable admission retained by a native controller.
    pub admission: Option<Arc<admission::EvalRunAdmission>>,
    /// Trusted engine-wide suspension observations; no serialized or task-owned state.
    pub budget_pauses: Option<Arc<dyn aiperf_core::clock::budget::BudgetPauseSource>>,
    /// Explicit model credential authority; absent only for host-environment runs.
    pub endpoint_secrets: Option<Arc<dyn crate::capture::endpoint_profile::EndpointSecretProvider>>,
    /// Crash injection (tests).
    pub hooks: EvalRunHooks,
    /// Optional presentation-only observer of durable journal events.
    pub progress: Option<Arc<dyn progress::EvalRunProgress>>,
    /// Optional presentation-only observer of live, non-durable activity.
    pub live: Option<Arc<dyn live::EvalRunLive>>,
}

/// The eval run's terminal counts (`results.jsonl` aggregated).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct EvalRunCounts {
    /// Planned repetitions.
    pub repetitions: usize,
    /// Scored trials.
    pub scored: usize,
    /// Scored trials that passed.
    pub passed: usize,
    /// Excluded trials.
    pub excluded: usize,
    /// Unscored trials.
    pub unscored: usize,
    /// Trials whose final execution failed on infrastructure.
    pub infrastructure_failed: usize,
    /// Trials whose final execution broke a harness invariant.
    pub harness_fault: usize,
    /// Trials never run (an aborted profile).
    pub not_run: usize,
}

/// An eval run pass's terminal.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EvalRunOutcome {
    /// The run directory.
    pub run_dir: PathBuf,
    /// The journal generation this pass wrote (0 for run/resume).
    pub generation: u32,
    /// Whether every trial reached a non-infrastructure terminal.
    pub complete: bool,
    /// The aggregated counts.
    pub counts: EvalRunCounts,
    /// SHA-256 of `results.jsonl`.
    pub results_sha256: String,
    /// Recorded per-task networks and unenforced requests; an omitted map
    /// remains unrecorded on resume/regrade rather than rewriting the plan.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub environment: Option<BTreeMap<String, plan::EnvironmentDisclosure>>,
}

/// Builds a suite's materialized plan. `config` carries absolute dataset
/// paths; `tasks` are the bound members in `dataset.tasks` order (their
/// manifests carry the lock and selection digests).
///
/// A member whose workdir is not authored plans with the workdir deferred:
/// the plan claims no directory for it, and each trial observes the exact
/// provisioned image's configured `WORKDIR` at environment start (Harbor's
/// container-start rule), recording the observation in the trial's
/// evidence. Only a Compose topology cannot defer — its images build inside
/// the admitted task open — so its unauthored workdir must still be resolved
/// before planning.
pub fn plan_document(
    mut config: EvalRunConfig,
    tasks: &[&BoundHarborTask],
) -> Result<EvalRunPlanDocument, EvalRunError> {
    if tasks
        .iter()
        .any(|task| task.image_workdir_pending && !task.has_deferred_image_workdir())
    {
        return Err(EvalRunError::Plan(
            "resolve Compose topology image-default workdirs before planning a suite".to_owned(),
        ));
    }
    // Resolve authored temperature zero before deriving any identities, and
    // persist that same configuration. Do not normalize in decoding or the
    // shared hash functions: a stored plan must rebind its original bytes.
    if let Some(temperature) = config
        .agent
        .sampling
        .as_mut()
        .and_then(|sampling| sampling.temperature.as_mut())
        && *temperature == 0.0
    {
        *temperature = 0.0;
    }
    if config.agent.kind == crate::runs::scheduler::run_config::AgentKind::Native {
        config.run.get_or_insert_with(Default::default);
    }
    let first = tasks
        .first()
        .ok_or_else(|| EvalRunError::Plan("a suite binds at least one member".to_owned()))?;
    let lock_sha256 = first.manifest.lock_sha256.as_str();
    let selection_sha256 = first.manifest.selection_sha256.as_str();
    let agent_definition_digest = agent_definition_digest(&config, first)?;
    let agent_definition_digest = agent_definition_digest.as_str();
    let aiperf = env!("CARGO_PKG_VERSION");
    // The image gate (claim 4) and the ledger identity the key binds.

    let image_ledger_sha256 = crate::runs::trial::images::attached_ledger_digest(tasks)
        .map_err(|error| EvalRunError::Plan(error.to_string()))?;
    let comparability_key = plan::comparability_key(
        &config,
        lock_sha256,
        selection_sha256,
        agent_definition_digest,
        image_ledger_sha256.as_deref(),
        aiperf,
    )
    .map_err(|error| EvalRunError::Plan(error.to_string()))?;
    let planned_tasks: Vec<_> = tasks
        .iter()
        .map(|task| PlannedTask::from_manifest(&task.manifest))
        .collect();
    let task_paths = PlannedTask::paths(&planned_tasks);
    if task_paths.len() != planned_tasks.len() {
        return Err(EvalRunError::Plan(
            "suite members repeat a lock ordinal".to_owned(),
        ));
    }
    let environment = tasks
        .iter()
        .map(|task| {
            plan::EnvironmentDisclosure::from_config(task, &config)
                .map(|label| (task_paths[&task.manifest.ordinal].clone(), label))
                .map_err(EvalRunError::Plan)
        })
        .collect::<Result<BTreeMap<_, _>, _>>()?;
    if environment.len() != tasks.len() {
        return Err(EvalRunError::Plan(
            "task execution ids are not distinct; the environment disclosure would collapse"
                .to_owned(),
        ));
    }
    let comparability_key = plan::bind_runtime_key(&config, comparability_key, Some(&environment))
        .map_err(EvalRunError::Plan)?;
    let token_source = (config.agent.kind == crate::runs::scheduler::run_config::AgentKind::Native)
        .then(|| aiperf_engine::phase::agent::plane::TrialRequestPlane::TOKEN_SOURCE.to_owned());
    let timing_comparability_key =
        plan::timing_comparability_key(&comparability_key, token_source.as_deref());
    let mut key = [0u8; 32];
    {
        use rand::TryRngCore as _;
        rand::rngs::OsRng.try_fill_bytes(&mut key).map_err(|_| {
            EvalRunError::Plan("the OS RNG could not mint the report hash key".to_owned())
        })?;
    }
    let eligibility_task_timing = crate::execution::task::timing::reference_task_timing(
        config.agent.limits.wall_time_seconds,
        config.run.as_ref().and_then(|run| run.timeout_multipliers),
        tasks,
    )
    .map_err(|error| EvalRunError::Plan(error.to_string()))?;
    let eligibility_program_timing = crate::execution::task::timing::reference_program_timing(
        config.agent.limits.wall_time_seconds,
        config.run.as_ref().and_then(|run| run.timeout_multipliers),
        tasks,
    )
    .map_err(|error| EvalRunError::Plan(error.to_string()))?;
    Ok(EvalRunPlanDocument {
        schema: config.schema.clone(),
        kind: crate::runs::run_plan::classification::SCHEDULED_PLAN_KIND.to_owned(),
        config,
        lock_sha256: lock_sha256.to_owned(),
        selection_sha256: selection_sha256.to_owned(),
        tasks: planned_tasks,
        agent_definition_digest: agent_definition_digest.to_owned(),
        aiperf: aiperf.to_owned(),
        image_ledger_sha256,
        verifier_version: Some(crate::runs::trial::eligibility::VERIFIER_VERSION.to_owned()),
        eligibility_task_timing: Some(eligibility_task_timing),
        eligibility_program_timing,
        comparability_key,
        // The native plane records actual provenance; an external agent's
        // model calls never pass through AIPerf, so missing is deliberately
        // unrecorded, never an inferred default.
        token_source,
        timing_comparability_key,
        report_hash_key: aiperf_core::digest::lower_hex(&key),
        environment: Some(environment),
    })
}

/// Reads an eval run directory's `plan.json` (bounded, no-follow, strict).
pub fn read_plan(run_dir: &Path) -> Result<EvalRunPlanDocument, EvalRunError> {
    let bytes = trial_worker::read_bounded(&run_dir.join("plan.json"), MAX_PLAN_BYTES)
        .map_err(EvalRunError::Io)?;
    validate_plan_bytes(&bytes)
}

/// Strictly validate one already-read `plan.json` document.
///
/// Shared by the pathname reader above and [`RunDirLock::read_plan`], so a
/// retained pass that reads through the descriptor it holds applies exactly the
/// same rules as a caller that reads the path.
fn validate_plan_bytes(bytes: &[u8]) -> Result<EvalRunPlanDocument, EvalRunError> {
    const NOT_SCHEDULED: &str = "plan.json is not an aiperf.eval/1 or /2 scheduled eval run plan \
                                 (only scheduled suite runs are supported)";
    // Route first: a plan.json that is not JSON, has the wrong shape, or names
    // a schema this release does not route gets the classifier's diagnostic
    // (which names what it found) rather than a tag-less strict-decode refusal.
    // The strict decode below stays the authority for a routed scheduled plan.
    match crate::runs::run_plan::classification::classify_plan(bytes) {
        Ok(crate::runs::run_plan::classification::PlanArtifactKind::Scheduled) => {}
        Ok(_) => return Err(EvalRunError::Plan(NOT_SCHEDULED.to_owned())),
        Err(error) => return Err(EvalRunError::PlanRouting(error)),
    }
    let plan: EvalRunPlanDocument = serde_json::from_slice(bytes)
        .map_err(|_| EvalRunError::Plan("plan.json is not a valid eval run plan".to_owned()))?;
    if !plan.is_scheduled_plan() {
        return Err(EvalRunError::Plan(NOT_SCHEDULED.to_owned()));
    }
    plan.config
        .validate()
        .map_err(|error| EvalRunError::PlanConfig(format!("plan.json: {error}")))?;
    Ok(plan)
}

/// The exact bytes of the frozen `plan.json`, read through retained
/// run-directory custody.
///
/// Descriptor-relative, no-follow and bounded by `MAX_PLAN_BYTES`, and never a
/// reopened pathname: a caller that holds the run directory's own descriptor
/// reads the plan the root it holds actually contains, so a successor installed
/// at the same path cannot substitute its plan for this one.
///
/// # Errors
///
/// [`EvalRunError::Io`] when the entry is missing, is not a regular file, or
/// exceeds its bound.
#[cfg(unix)]
pub fn read_plan_bytes_beneath(directory: &std::fs::File) -> Result<Vec<u8>, EvalRunError> {
    use std::io::Read as _;
    let file = aiperf_core::fsio::artifact_file::open_regular_file_at(directory, "plan.json")
        .map_err(|error| EvalRunError::Io(format!("plan.json: {error}")))?;
    let mut bytes = Vec::new();
    file.take(MAX_PLAN_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| EvalRunError::Io(format!("plan.json: {error}")))?;
    if bytes.len() as u64 > MAX_PLAN_BYTES {
        return Err(EvalRunError::Io("plan.json exceeds its bound".to_owned()));
    }
    Ok(bytes)
}

/// The digest of a strictly validated suite plan's exact bytes.
///
/// The same reader [`read_plan`] applies, so a caller that read the bytes through
/// its own custody handle reaches the identity the pathname reader would, and
/// comparing it against an advertised digest is a check on the bytes rather than
/// on the value the producer claimed.
///
/// # Errors
///
/// [`EvalRunError::Plan`] when the bytes are not a scheduled eval run plan this
/// release reads, [`EvalRunError::PlanRouting`] when the routing header names a
/// schema/kind this build does not route, and [`EvalRunError::PlanConfig`] when
/// the routed plan's configuration is invalid.
pub fn eval_run_plan_digest(bytes: &[u8]) -> Result<String, EvalRunError> {
    validate_plan_bytes(bytes)?
        .digest()
        .map_err(|error| EvalRunError::Plan(error.to_string()))
}

/// The run label of a plan: every container the run creates carries it.
fn run_label(plan_digest: &str) -> Result<EnvLabel, EvalRunError> {
    EnvLabel::new(format!("eval-{}", &plan_digest[..24]))
        .map_err(|error| EvalRunError::Plan(error.to_string()))
}

/// Re-binding check: the bound members must be exactly the planned ones, and
/// every member's networks must resolve under the plan's sandbox, so a suite
/// refuses before it creates anything rather than failing mid-run.
fn check_bound_tasks(
    plan: &EvalRunPlanDocument,
    tasks: &BTreeMap<String, BoundHarborTask>,
) -> Result<(), EvalRunError> {
    if tasks.len() != plan.tasks.len() {
        return Err(EvalRunError::Plan(
            "the bound dataset does not match the plan's members".to_owned(),
        ));
    }
    let sandbox = plan.config.sandbox.as_ref().ok_or_else(|| {
        EvalRunError::Plan("the plan's Harbor suite has no sandbox section".to_owned())
    })?;
    for task in tasks.values() {
        crate::execution::task::policy::attempt_networks(task, sandbox)
            .map_err(EvalRunError::Plan)?;
    }
    let task_paths = PlannedTask::paths(&plan.tasks);
    if task_paths.len() != plan.tasks.len() {
        return Err(EvalRunError::Plan(
            "suite members repeat a lock ordinal".to_owned(),
        ));
    }
    for planned in &plan.tasks {
        let bound = tasks
            .get(&task_paths[&planned.ordinal])
            .ok_or_else(|| EvalRunError::Plan(format!("member {:?} is not bound", planned.name)))?;
        if PlannedTask::from_manifest(&bound.manifest) != *planned
            || bound.manifest.lock_sha256 != plan.lock_sha256
            || bound.manifest.selection_sha256 != plan.selection_sha256
        {
            return Err(EvalRunError::Plan(format!(
                "member {:?} no longer matches the plan's lock, selection or package identity",
                planned.name
            )));
        }
    }
    let ordered = plan
        .tasks
        .iter()
        .map(|task| &tasks[&task_paths[&task.ordinal]])
        .collect::<Vec<_>>();
    let actual_program_timing = crate::execution::task::timing::reference_program_timing(
        plan.config.agent.limits.wall_time_seconds,
        plan.config
            .run
            .as_ref()
            .and_then(|run| run.timeout_multipliers),
        &ordered,
    )
    .map_err(|error| EvalRunError::Plan(error.to_string()))?;
    if plan.eligibility_program_timing != actual_program_timing {
        return Err(EvalRunError::Plan(
            "reference program timing differs from original prepared bindings".to_owned(),
        ));
    }
    if let Some(recorded) = &plan.eligibility_task_timing {
        let actual = crate::execution::task::timing::reference_task_timing(
            plan.config.agent.limits.wall_time_seconds,
            plan.config
                .run
                .as_ref()
                .and_then(|run| run.timeout_multipliers),
            &ordered,
        )
        .map_err(|error| EvalRunError::Plan(error.to_string()))?;
        if *recorded != actual {
            return Err(EvalRunError::Plan(
                "bound reference timing differs from the recorded plan".to_owned(),
            ));
        }
    }
    if plan.config.schema == crate::runs::scheduler::run_config::EVAL_SCHEMA_V2_ID
        && plan.environment.is_none()
    {
        return Err(EvalRunError::Plan(
            "new-schema suite has no runtime disclosure".to_owned(),
        ));
    }
    if let Some(environment) = &plan.environment {
        if environment.len() != plan.tasks.len() {
            return Err(EvalRunError::Plan(
                "environment disclosure does not cover the planned tasks".to_owned(),
            ));
        }
        for (execution_id, task) in tasks {
            let current = plan::EnvironmentDisclosure::from_config(task, &plan.config)
                .map_err(EvalRunError::Plan)?;
            if environment.get(execution_id) != Some(&current) {
                return Err(EvalRunError::Plan(
                    "environment disclosure no longer matches the bound tasks".to_owned(),
                ));
            }
        }
    }
    // The re-attached images must be the planned ones: a resumed or
    // regraded run never mixes images under one comparability key.
    let ordered: Vec<&BoundHarborTask> = plan
        .tasks
        .iter()
        .filter_map(|planned| tasks.get(&task_paths[&planned.ordinal]))
        .collect();

    let image_ledger_sha256 = crate::runs::trial::images::attached_ledger_digest(&ordered)
        .map_err(|error| EvalRunError::Plan(error.to_string()))?;
    if image_ledger_sha256 != plan.image_ledger_sha256 {
        return Err(EvalRunError::Plan(
            "the image ledger's images no longer match the plan's; re-run with the planned \
             ledger or start a new run"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Authored shortcut inputs published before a new eval run starts requests.
pub struct EvalRunArtifacts {
    /// Strict authoring document, with paths relative to the new run directory.
    pub config_yaml: Vec<u8>,
    /// Complete digest-verified executable Harbor dataset lock.
    pub dataset_lock_json: Vec<u8>,
    /// Opaque application-owned request-source bytes, retained privately when supplied.
    pub request_source_json: Option<Vec<u8>>,
    /// Non-scored endpoint readiness evidence, when a probe ran.
    pub preflight: Option<crate::runs::preflight::PreflightReport>,
    /// Optional complete reference verdicts bound to this plan's image policy.
    pub eligibility: Option<crate::runs::trial::eligibility::EligibilityDocument>,
}

impl EvalRunArtifacts {
    fn validate(
        &self,
        run_dir: &Path,
        plan: &EvalRunPlanDocument,
        bound_tasks: &BTreeMap<String, BoundHarborTask>,
    ) -> Result<(), EvalRunError> {
        let invalid =
            || EvalRunError::Plan("shortcut inputs do not match the suite plan".to_owned());
        let root = std::path::absolute(run_dir).map_err(|_| invalid())?;
        if aiperf_core::fsio::path::first_symlink_component(&root).is_some() {
            return Err(EvalRunError::Plan(
                "shortcut output ancestors must not be symlinks".to_owned(),
            ));
        }
        let mut config: EvalRunConfig =
            serde_yaml::from_slice(&self.config_yaml).map_err(|_| invalid())?;
        config.validate().map_err(|_| invalid())?;
        let crate::runs::scheduler::run_config::DatasetConfig::Harbor {
            lock,
            repositories,
            tasks,
            selected_ordinals,
            ..
        } = &mut config.dataset
        else {
            return Err(invalid());
        };
        if *lock != Path::new("dataset.lock.json") {
            return Err(invalid());
        }
        let names = tasks.clone();
        let requested_ordinals = selected_ordinals.clone();
        *lock = std::path::absolute(run_dir.join(&*lock)).map_err(|_| invalid())?;
        for path in repositories.values_mut() {
            *path = std::path::absolute(run_dir.join(&*path)).map_err(|_| invalid())?;
        }
        if let Some(ledger) = config
            .sandbox
            .as_mut()
            .and_then(|sandbox| sandbox.image_ledger.as_mut())
        {
            *ledger = std::path::absolute(run_dir.join(&*ledger)).map_err(|_| invalid())?;
        }
        use crate::model::wire::executable_dataset::ExecutableDatasetLock;
        let lock = ExecutableDatasetLock::from_json_bytes(&self.dataset_lock_json)
            .map_err(|_| invalid())?;
        let selection_sha256 = match &lock {
            ExecutableDatasetLock::V1(lock) => match requested_ordinals.as_deref() {
                Some(ordinals) => lock.select_ordinals(&names, ordinals, None),
                None => lock.select(&names, None),
            }
            .map_err(|_| invalid())?
            .digest_sha256()
            .to_owned(),
            ExecutableDatasetLock::V2(acquired) => {
                if plan
                    .tasks
                    .iter()
                    .map(|task| (task.name.as_str(), task.ordinal))
                    .ne(acquired
                        .acquired()
                        .iter()
                        .map(|member| (member.name.as_str(), member.ordinal)))
                    || requested_ordinals.as_ref().is_some_and(|ordinals| {
                        ordinals
                            .iter()
                            .copied()
                            .ne(acquired.acquired().iter().map(|member| member.ordinal))
                    })
                {
                    return Err(invalid());
                }
                lock.selection_identity_for(&names).map_err(|_| invalid())?
            }
        };
        if lock.digest_sha256() != plan.lock_sha256
            || selection_sha256 != plan.selection_sha256
            || serde_json::to_value(&config).map_err(|_| invalid())?
                != serde_json::to_value(&plan.config).map_err(|_| invalid())?
        {
            return Err(invalid());
        }
        if let Some(document) = &self.eligibility {
            let sandbox = config.sandbox.as_ref().ok_or_else(invalid)?;
            let task_paths = PlannedTask::paths(&plan.tasks);
            let ordered = plan
                .tasks
                .iter()
                .map(|task| {
                    bound_tasks
                        .get(&task_paths[&task.ordinal])
                        .ok_or_else(invalid)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut expected = crate::runs::trial::eligibility::EligibilityKey::for_tasks(
                sandbox,
                config.agent.limits.wall_time_seconds,
                config.run.as_ref().and_then(|run| run.timeout_multipliers),
                &ordered,
            )
            .map_err(|_| invalid())?;
            if expected.program_timing != plan.eligibility_program_timing {
                return Err(invalid());
            }
            if plan.eligibility_task_timing.is_some() {
                if expected.task_timing != plan.eligibility_task_timing {
                    return Err(invalid());
                }
            } else {
                expected.task_timing = None;
            }
            if document.schema != crate::runs::trial::eligibility::ELIGIBILITY_SCHEMA
                || !document.complete
                || !document.pending.is_empty()
                || document.key != expected
                || document.key_sha256 != expected.digest().map_err(|_| invalid())?
                || document
                    .tasks
                    .iter()
                    .map(|task| (&task.task, task.ordinal))
                    .collect::<Vec<_>>()
                    != plan
                        .tasks
                        .iter()
                        .map(|task| (&task_paths[&task.ordinal], task.ordinal))
                        .collect::<Vec<_>>()
            {
                return Err(invalid());
            }
        }
        Ok(())
    }
}

/// Runs a new suite into the fresh `run_dir` (it must not exist).
pub async fn run_eval_run(
    run_dir: &Path,
    plan: EvalRunPlanDocument,
    tasks: BTreeMap<String, BoundHarborTask>,
    services: EvalRunServices,
) -> Result<EvalRunOutcome, EvalRunError> {
    run_new_eval_run(run_dir, plan, tasks, services, None).await
}

/// Runs a fresh Harbor suite, publishing its authored inputs before requests.
pub async fn run_eval_run_with_artifacts(
    run_dir: &Path,
    plan: EvalRunPlanDocument,
    tasks: BTreeMap<String, BoundHarborTask>,
    services: EvalRunServices,
    artifacts: EvalRunArtifacts,
) -> Result<EvalRunOutcome, EvalRunError> {
    run_new_eval_run(run_dir, plan, tasks, services, Some(artifacts)).await
}

/// Observe the daemon relation of every member whose image builds per trial
/// and bind the label into the plan's per-task environment disclosure before
/// the plan digest is taken: a lazy run writes no ledger row, so without this
/// observation the plan (and the report's `environment:` caveat) would claim
/// nothing about an emulated image while the eager path records it. The label
/// is also bound onto the member so a resume's re-derived disclosure matches
/// the record. Best-effort: a daemon that cannot be observed at suite start
/// leaves the label unbound — provision observes the exact image into the
/// trial's own evidence, and an unsupported daemon still refuses an
/// amd64-pinned build there (E-ARCH), exactly as without this observation.
fn observe_lazy_image_emulation(
    plan: &mut EvalRunPlanDocument,
    tasks: &mut BTreeMap<String, BoundHarborTask>,
    services: &EvalRunServices,
) {
    let Some(environment) = &mut plan.environment else {
        return;
    };
    let lazy: Vec<String> = tasks
        .iter()
        .filter(|(_, task)| {
            task.topology().is_none()
                && matches!(task.image, crate::execution::task::image::TaskImage::Build)
        })
        .map(|(id, _)| id.clone())
        .collect();
    if lazy.is_empty() {
        return;
    }
    let Some(runtime) = services.provider.image_runtime(&services.clock) else {
        return;
    };
    let (os, architecture) = match runtime.build_platform() {
        Ok(daemon) => daemon,
        Err(error) => {
            tracing::warn!(
                %error,
                "the daemon platform probe failed; lazy image emulation is unrecorded in the \
                 plan and observed per trial instead"
            );
            return;
        }
    };
    for id in lazy {
        let Some(task) = tasks.get_mut(&id) else {
            continue;
        };
        let observed = match crate::execution::task::image::TaskPlatform::effective(
            task,
            &os,
            &architecture,
            runtime.as_ref(),
        ) {
            Ok(platform) => platform.emulation,
            Err(error) => {
                // An unsupported daemon refuses the build at provision
                // (E-ARCH); no truthful label exists to record here.
                tracing::warn!(
                    %error,
                    "the task image's daemon relation is unrecorded in the plan"
                );
                continue;
            }
        };
        task.set_plan_image_emulation(observed.clone());
        if let Some(disclosure) = environment.get_mut(&id) {
            disclosure.emulation = observed;
        }
    }
}

/// Re-bind the plan's recorded lazy-image labels onto the re-bound members so
/// the resume/regrade re-derivation of the environment disclosure matches the
/// record: the label is a run observation with no ledger to re-derive it from,
/// trusted under the journal's plan-digest binding exactly as the eager path
/// trusts its attached ledger rows.
fn bind_recorded_lazy_image_emulation(
    plan: &EvalRunPlanDocument,
    tasks: &mut BTreeMap<String, BoundHarborTask>,
) {
    let Some(environment) = &plan.environment else {
        return;
    };
    for (id, task) in tasks.iter_mut() {
        if !matches!(task.image, crate::execution::task::image::TaskImage::Build) {
            continue;
        }
        if let Some(emulation) = environment
            .get(id)
            .and_then(|label| label.emulation.clone())
        {
            task.set_plan_image_emulation(Some(emulation));
        }
    }
}

async fn run_new_eval_run(
    run_dir: &Path,
    plan: EvalRunPlanDocument,
    tasks: BTreeMap<String, BoundHarborTask>,
    services: EvalRunServices,
    artifacts: Option<EvalRunArtifacts>,
) -> Result<EvalRunOutcome, EvalRunError> {
    let admitted = admit_fresh_eval_run(run_dir, plan, tasks, &services, artifacts)?;
    run_admitted_fresh_eval_run(admitted, services).await
}

/// A fresh suite whose plan is frozen and whose run root is admitted, with no
/// journal record and no trial work admitted yet.
///
/// The eval process boundary requires preparation and
/// execution to be separable: the child advertises the frozen plan digest and
/// the admitted root before the parent acknowledges, and only then opens the
/// journal and admits trial work. `run_new_eval_run` composes the two phases
/// back to back for the in-process path.
pub struct AdmittedFreshEvalRun {
    run_dir: PathBuf,
    cleanup_deferred: Vec<PathBuf>,
    plan: EvalRunPlanDocument,
    digest: String,
    tasks: BTreeMap<String, BoundHarborTask>,
}

impl AdmittedFreshEvalRun {
    /// Observed staging names whose cleanup was deferred. Unix always reports
    /// this condition; an empty list means no deferred cleanup was reported,
    /// not proof that a name is absent after return. These observations are not
    /// artifacts, identity leases, or authorization to delete a later occupant.
    /// Convenience execution and child-wire channels do not propagate this
    /// per-call receipt: inspect it before consuming this owner, retain an
    /// `EvalRunAdmission`, or use the supplemental notice/manual inspection.
    #[must_use]
    pub fn cleanup_deferred(&self) -> &[PathBuf] {
        &self.cleanup_deferred
    }

    /// The canonical admitted run root.
    #[must_use]
    pub fn run_dir(&self) -> &Path {
        &self.run_dir
    }

    /// The frozen plan, every digest-affecting preparation already applied.
    #[must_use]
    pub fn plan(&self) -> &EvalRunPlanDocument {
        &self.plan
    }

    /// The plan's authoritative digest: the same value `plan.json` carries and
    /// the journal's opening record binds.
    #[must_use]
    pub fn digest(&self) -> &str {
        &self.digest
    }
}

/// Publish one fresh run root with an atomic no-replace install.
///
/// The root is created and pinned inside a held owner-private staging directory
/// on the destination's own filesystem and only then installed at its final
/// name, and only if that name is absent. Exclusive `create_dir` followed by an
/// identity comparison is not a substitute: a pathname substitution between the
/// create and the open makes both observations name the successor. A platform
/// or filesystem without the primitive is refused, never weakened.
///
/// # Errors
///
/// [`EvalRunError::UnsupportedRootPublication`] when the primitive is
/// unavailable, and [`EvalRunError::Io`] when the destination is taken or the
/// filesystem operation fails.
fn publish_private_root(root: &Path) -> Result<RootPublication, EvalRunError> {
    use aiperf_core::fsio::staged_dir::PublishError;
    use aiperf_core::fsio::staged_dir::StagedDirectory;
    let classify = |error: PublishError| match error {
        PublishError::UnsupportedPlatform | PublishError::UnsupportedFilesystem(_) => {
            EvalRunError::UnsupportedRootPublication(error.to_string())
        }
        PublishError::DestinationExists(path) => EvalRunError::Io(format!(
            "eval run output directory {} must not already exist",
            path.display()
        )),
        other => EvalRunError::Io(format!("publishing {}: {other}", root.display())),
    };
    let mut staged = StagedDirectory::stage_for(root).map_err(classify)?;
    let published = staged.install().map_err(|error| {
        #[cfg(unix)]
        tracing::warn!(
            staging_cleanup = "deferred",
            "Eval root installation failed; private staging may remain even before an installation rename. Inspect manually; no retained-path identity or integrity is guaranteed"
        );
        classify(error)
    })?;
    let cleanup_deferred = match published.staging_cleanup {
        aiperf_core::fsio::staged_dir::StagingCleanup::Deferred { observed_path } => {
            vec![observed_path]
        }
        aiperf_core::fsio::staged_dir::StagingCleanup::HandleDeleteRequested => Vec::new(),
    };
    if !cleanup_deferred.is_empty() {
        tracing::warn!(
            staging_cleanup = "deferred",
            "Eval root installation verified; staging may remain; inspect manually. No retained-path identity or integrity is guaranteed"
        );
    }
    Ok(RootPublication {
        directory: published.directory,
        cleanup_deferred,
    })
}

struct RootPublication {
    directory: std::fs::File,
    cleanup_deferred: Vec<PathBuf>,
}

/// Freeze a fresh suite's plan and exclusively admit its run root.
///
/// Every digest-affecting preparation runs here, before the digest is taken
/// (including the lazy-image emulation observation that mutates the plan's
/// per-task environment disclosure), and the root is created, pinned and
/// populated with the immutable plan under that custody. No journal is opened
/// and no trial is admitted: an admitted-but-unexecuted root is not a
/// completed run, and nothing here fabricates a journal close.
///
/// # Root publication
///
/// The root is published by `publish_private_root` (or, when an admission
/// owner is supplied, by `admission::EvalRunAdmission::create_eval_run_root`, which
/// uses the same primitive): it is created and pinned inside a held
/// owner-private staging directory on the destination's own filesystem and only
/// then installed at its final name with an atomic no-replace rename, and only
/// if that name is absent. Exclusive `create_dir` followed by a no-follow open
/// and a device/inode comparison would **not** be sufficient — a substitution
/// between those two operations makes both observations name the successor — so
/// the staging namespace plus the atomic install is the fence.
///
/// A platform or filesystem that cannot provide the primitive is **refused**
/// with [`EvalRunError::UnsupportedRootPublication`] rather than admitted with a
/// weaker guarantee. See `aiperf_core::fsio::staged_dir` for the supported targets and
/// the exact semantics.
///
/// # Errors
///
/// [`EvalRunError`] when the plan cannot be frozen or the root cannot be
/// atomically published.
pub fn admit_fresh_eval_run(
    run_dir: &Path,
    mut plan: EvalRunPlanDocument,
    mut tasks: BTreeMap<String, BoundHarborTask>,
    services: &EvalRunServices,
    artifacts: Option<EvalRunArtifacts>,
) -> Result<AdmittedFreshEvalRun, EvalRunError> {
    check_bound_tasks(&plan, &tasks)?;
    if let Some(artifacts) = &artifacts {
        artifacts.validate(run_dir, &plan, &tasks)?;
    }
    observe_lazy_image_emulation(&mut plan, &mut tasks, services);
    let digest = plan
        .digest()
        .map_err(|error| EvalRunError::Plan(error.to_string()))?;
    if let Some(parent) = run_dir
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|error| EvalRunError::Io(format!("creating {}: {error}", parent.display())))?;
    }
    let cleanup_deferred = if let Some(admission) = &services.admission {
        admission.create_eval_run_root(run_dir)?;
        admission.cleanup_deferred()?.ok_or_else(|| {
            EvalRunError::Io("fresh root publication receipt is unavailable".into())
        })?
    } else {
        // The same atomic no-replace publication the admission owner uses, so
        // no fresh-root path in this crate can fall back to an exclusive
        // `create_dir` whose create-to-open window a pathname substitution can
        // win.
        publish_private_root(run_dir)?.cleanup_deferred
    };
    crate::model::wire::log_target::notify_run_dir_created(run_dir);
    let run_dir = run_dir
        .canonicalize()
        .map_err(|error| EvalRunError::Io(error.to_string()))?;
    std::fs::create_dir(run_dir.join("records"))
        .and_then(|()| std::fs::create_dir(run_dir.join("trials")))
        .map_err(|error| EvalRunError::Io(error.to_string()))?;
    aiperf_core::fsio::artifact_file::write_create_new(
        &run_dir.join("plan.json"),
        &serde_json::to_vec_pretty(&plan).map_err(|error| EvalRunError::Plan(error.to_string()))?,
    )
    .map_err(|error| EvalRunError::Io(format!("{error:#}")))?;
    // The stored config is unconditional: a run directory must be
    // self-describing for replay binding. The shortcut path publishes its
    // authored document (validated against the plan above); the config path
    // stores the plan's normalized config, round-trip-checked so the stored
    // document always normalizes to the plan's config exactly.
    let config_yaml = match &artifacts {
        Some(artifacts) => artifacts.config_yaml.clone(),
        None => {
            let yaml = serde_yaml::to_string(&plan.config)
                .map_err(|error| EvalRunError::Plan(error.to_string()))?;
            let reparsed: EvalRunConfig = serde_yaml::from_str(&yaml)
                .map_err(|error| EvalRunError::Plan(error.to_string()))?;
            if serde_json::to_value(&reparsed)
                .map_err(|error| EvalRunError::Plan(error.to_string()))?
                != serde_json::to_value(&plan.config)
                    .map_err(|error| EvalRunError::Plan(error.to_string()))?
            {
                return Err(EvalRunError::Plan(
                    "the normalized config does not survive YAML round-trip".to_owned(),
                ));
            }
            yaml.into_bytes()
        }
    };
    aiperf_core::fsio::artifact_file::write_create_new(&run_dir.join("eval.yaml"), &config_yaml)
        .map_err(|error| EvalRunError::Io(format!("{error:#}")))?;
    // The executable lock is stored for lock-carrying dataset kinds; on the
    // config path it is copied from the plan's absolute lock path after its
    // digest is verified against the plan.
    let lock_json = match &artifacts {
        Some(artifacts) => Some(artifacts.dataset_lock_json.clone()),
        None => harbor_lock_json(&plan)?,
    };
    if let Some(lock_json) = lock_json {
        aiperf_core::fsio::artifact_file::write_create_new(
            &run_dir.join("dataset.lock.json"),
            &lock_json,
        )
        .map_err(|error| EvalRunError::Io(format!("{error:#}")))?;
    }
    if let Some(artifacts) = artifacts {
        if let Some(request_source_json) = artifacts.request_source_json {
            aiperf_core::fsio::artifact_file::write_create_new(
                &run_dir.join("request-source.json"),
                &request_source_json,
            )
            .map_err(|error| EvalRunError::Io(format!("{error:#}")))?;
        }
        if let Some(preflight) = artifacts.preflight {
            preflight
                .write(&run_dir)
                .map_err(|error| EvalRunError::Io(format!("{error:#}")))?;
        }
        if let Some(eligibility) = artifacts.eligibility {
            let bytes = serde_json::to_vec_pretty(&eligibility)
                .map_err(|_| EvalRunError::Plan("invalid eligibility artifact".to_owned()))?;
            #[cfg(unix)]
            {
                let directory = aiperf_core::fsio::artifact_file::open_run_directory(&run_dir)
                    .map_err(|error| EvalRunError::Io(format!("{error:#}")))?;
                eligibility
                    .copy_program_evidence_at(&directory)
                    .map_err(|error| EvalRunError::Io(format!("{error:#}")))?;
                aiperf_core::fsio::artifact_file::write_create_new_at(
                    &directory,
                    "eligibility.json",
                    &bytes,
                )
                .map_err(|error| EvalRunError::Io(format!("{error:#}")))?;
            }
            #[cfg(not(unix))]
            {
                if eligibility.tasks.iter().any(|task| task.program.is_some()) {
                    return Err(EvalRunError::Plan(
                        "original program evidence requires available directory custody".into(),
                    ));
                }
                aiperf_core::fsio::artifact_file::write_create_new(
                    &run_dir.join("eligibility.json"),
                    &bytes,
                )
                .map_err(|error| EvalRunError::Io(format!("{error:#}")))?;
            }
        }
    }
    Ok(AdmittedFreshEvalRun {
        run_dir,
        cleanup_deferred,
        plan,
        digest,
        tasks,
    })
}

/// Run an already-admitted fresh suite: take the run lock, open the journal and
/// admit trial work.
///
/// This is the post-acknowledgement half of a fresh suite. It performs no
/// digest-affecting preparation and no root admission — both belong to
/// [`admit_fresh_eval_run`] — so the plan it executes is exactly the frozen plan
/// whose digest was advertised.
///
/// # Errors
///
/// [`EvalRunError`] when the lock, the journal or the suite pass fails.
pub async fn run_admitted_fresh_eval_run(
    admitted: AdmittedFreshEvalRun,
    services: EvalRunServices,
) -> Result<EvalRunOutcome, EvalRunError> {
    let AdmittedFreshEvalRun {
        run_dir,
        cleanup_deferred: _,
        plan,
        digest,
        tasks,
    } = admitted;
    // The lock derives from the root this pass already holds, never from a fresh
    // pathname lookup. `admission.directory()` verifies the held root against
    // the location and hands back the descriptor, so a successor installed at
    // the pathname is refused *before* the lock and before any effectful
    // provider initialization, rather than after them.
    #[cfg(unix)]
    let _lock = match &services.admission {
        Some(admission) => RunDirLock::acquire_held(&admission.directory()?, &run_dir)?,
        None => RunDirLock::acquire(&run_dir)?,
    };
    #[cfg(not(unix))]
    let _lock = RunDirLock::acquire(&run_dir)?;
    initialize_task_source(&_lock, &services).await?;
    if let Some(admission) = &services.admission {
        admission.opening()?;
    }
    let journal = EvalJournal::create(
        &run_dir.join("journal.jsonl"),
        services.clock.clone(),
        opened(&plan, &digest, 0),
    )?;
    if let Some(admission) = &services.admission {
        admission.admitted()?;
    }
    if services.hooks.crash_after_record == Some(0) {
        return Err(EvalRunError::InjectedCrash);
    }
    let current = journal::read_journal(journal.path())?;
    execute(
        &run_dir,
        &_lock,
        &plan,
        &digest,
        tasks,
        services,
        journal,
        Vec::new(),
        current,
        Pass::Run,
    )
    .await
}

/// Establish or recover provider custody only after exclusive run-root ownership.
async fn initialize_task_source(
    owner: &RunDirLock,
    services: &EvalRunServices,
) -> Result<(), EvalRunError> {
    if let Some(source) = services.provider.task_source() {
        source
            .initialize_run(owner.directory()?, owner.root(), &services.clock)
            .await
            .map_err(|error| {
                EvalRunError::Worker(format!("task provider run initialization: {error}"))
            })?;
    }
    Ok(())
}

/// The bound on re-reading one journaled verification record for its
/// teardown evidence at pass start.
const MAX_VERIFICATION_RECORD_BYTES: u64 = 16 * 1024 * 1024;

/// Reconstructs custody-pending executions from the journal's own evidence
/// for providers without a custody ledger (the host Docker CLI, the fake).
/// Two evidence classes hold an execution's capacity until a run-label sweep
/// in this pass proves release:
///
/// - MARKED TERMINALS: a journaled `TrialFinished` whose verification
///   record carries teardown uncertainty. The record path is a validated
///   run-relative path (`RunRelativePath` refuses absolute and `.`/`..`
///   segments on journal deserialize) and the read is bounded and no-follow.
///   Marked evidence is never forgotten: any generation's marked record
///   keeps the execution pending until a completed sweep.
/// - UNMATCHED STARTS (only when the caller says the provider holds real
///   external custody): a journaled `TrialStarted` whose execution never
///   journaled a finish — the prior process stopped with the execution's
///   custody unresolved. Verify-only reruns reuse the trial key, so starts
///   and finishes are folded in journal order and only the LATEST unmatched
///   start of a key counts. The caller sets this for the host Docker CLI
///   (real cross-process custody) and for the in-memory fake only when the
///   harness configures a sweep — the sweep is what models a sweep-capable
///   provider's custody at all, and a sweep-less fake keeps ephemeral
///   test-provider semantics. It is never set for Task sources, whose
///   custody ledger is the sole external authority and is reconciled by
///   `initialize_run` before this pass.
fn journaled_cleanup_pending(
    run_dir: &Path,
    history: &[Vec<EvalJournalRecord>],
    current: &[EvalJournalRecord],
    include_unmatched_starts: bool,
) -> BTreeSet<TrialKey> {
    let mut pending = BTreeSet::new();
    let mut open: BTreeSet<TrialKey> = BTreeSet::new();
    for record in history.iter().flatten().chain(current.iter()) {
        match &record.event {
            EvalJournalEvent::TrialStarted { key, .. } => {
                open.insert(key.clone());
            }
            EvalJournalEvent::TrialFinished {
                key, record: path, ..
            } => {
                open.remove(key);
                // The trial-directory placeholder carries no cleanup claim.
                if path != &key.directory() && !verification_record_proves_clean(run_dir, key, path)
                {
                    pending.insert(key.clone());
                }
            }
            _ => {}
        }
    }
    if include_unmatched_starts {
        pending.extend(open);
    }
    pending
}

/// Whether the journal-only custody evidence of `provider` gates this pass,
/// following the source's own custody contract rather than the selected
/// provider variant.
///
/// A source that reconstructs external custody from the journal (the host
/// Docker CLI source injected as a `Task`) keeps marked
/// terminals and unmatched starts gated until a completed sweep in this pass
/// proves release; it does not matter whether a sweeper is configured, because
/// an unproven release must fail the close gate rather than be forgotten. A
/// ledger-owning source reconciled its custody in `initialize_run`. The
/// in-memory fake holds no custody across processes, so unmatched starts gate
/// only when its configured sweep can release them.
fn journal_pending_for_pass(
    provider: &ProviderSelection,
    sweeper_configured: bool,
    run_dir: &Path,
    history: &[Vec<EvalJournalRecord>],
    current: &[EvalJournalRecord],
) -> BTreeSet<TrialKey> {
    if provider.reconstructs_journal_custody() {
        return journaled_cleanup_pending(run_dir, history, current, true);
    }
    // Compiled out with the fake provider: the sweep setting only models
    // custody for the ephemeral test provider.
    #[cfg(any(test, feature = "fake-container-runtime"))]
    if matches!(provider, ProviderSelection::Fake(_)) {
        return journaled_cleanup_pending(run_dir, history, current, sweeper_configured);
    }
    let _ = sweeper_configured;
    BTreeSet::new()
}

/// Whether the journaled verification record at `path` positively proves the
/// execution's exact cleanup: the document must be a well-formed
/// `aiperf.eval.trial/1` verification record bound to THIS execution (key
/// and verify generation matching the journaled path's `verify-<n>` layout)
/// with an explicit empty `teardown_errors` array. Anything else — a
/// missing, unreadable or corrupt file, a foreign or malformed document, a
/// record written before the field existed — fails CLOSED: custody unknown
/// is custody unconfirmed, and a lost or corrupt record cannot erase the
/// cleanup obligation.
fn verification_record_proves_clean(
    run_dir: &Path,
    key: &TrialKey,
    path: &crate::model::wire::trial::identity::RunRelativePath,
) -> bool {
    let Ok(bytes) =
        trial_worker::read_bounded(&run_dir.join(path.as_str()), MAX_VERIFICATION_RECORD_BYTES)
    else {
        return false;
    };
    let Ok(document) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    // The document's claimed verify generation must reconstruct exactly the
    // journaled record path (<trial dir>/verify-<generation>/verification.json).
    let expected_path = document
        .get("generation")
        .and_then(serde_json::Value::as_u64)
        .and_then(|generation| {
            key.directory()
                .join(format!("verify-{generation}").as_str())
                .and_then(|dir| dir.join(trial_worker::VERIFICATION_RECORD))
                .ok()
        });
    document.get("schema").and_then(serde_json::Value::as_str)
        == Some(crate::model::core::TRIAL_SCHEMA)
        && document.get("key").cloned() == serde_json::to_value(key).ok()
        && expected_path.as_ref() == Some(path)
        && document
            .get("teardown_errors")
            .and_then(serde_json::Value::as_array)
            .is_some_and(Vec::is_empty)
}

/// Whether the trial's last finished execution still owes a retry whose
/// decision never ran: a quarantined trial's `initial_work` evaluation is
/// skipped, so a crash between the journaled terminal and its journaled
/// retry would otherwise be silently dropped at close. Decided by the same
/// pure rule and dispositions `initial_work`/`undecided_retry` apply:
/// `driver::retry_after` on the replayed state, the pass's full-retry
/// authority (a regrade owes verify-only retries only), and the accepted
/// profile-abort disposal of full reruns.
fn undecided_retry_owed(
    replay: &Replay,
    trial: &driver::RepetitionScheduleState,
    run_dir: &Path,
    verify: VerifyMode,
    max_attempts: u32,
    is_full_retry_allowed: bool,
) -> bool {
    let Some(finished) = &trial.last_finished else {
        return false;
    };
    // Mirrors driver::has_retained_artifacts: the crash-recovery reread of
    // the persisted trial document for the verify-only retry decision. The
    // pass preflight already refused unsupported terminal evidence, and a
    // document that cannot be read claims no retained inputs.
    let retained_artifacts =
        trial_worker::read_trial_document(&run_dir.join(finished.key.directory().as_str()))
            .map(|document| {
                document.verification_authority
                    == Some(
                        crate::model::core::verification::VerificationAuthority::DeclaredArtifacts,
                    )
                    && document.has_replayable_inputs(verify)
            })
            .unwrap_or(false);
    let Some((_, verify_only)) = driver::retry_after(
        finished,
        trial.finished_executions,
        max_attempts,
        verify,
        retained_artifacts,
    ) else {
        return false;
    };
    (verify_only || is_full_retry_allowed)
        && (verify_only
            || !replay
                .aborted
                .contains_key(&finished.key.repetition.endpoint_profile_id))
}

/// Whether this regrade pass owed the trial a verify-only execution when its
/// work was computed — mirroring `regrade_work`'s exact conditions (a final
/// outcome with a replayable frozen patch). The documented skip (no
/// replayable retained inputs) owes nothing: the recorded terminal stands
/// and a confirmed custody release may close.
fn regrade_owes_trial(
    finals: &BTreeMap<RepetitionKey, FinalOutcome>,
    run_dir: &Path,
    verify: VerifyMode,
    trial: &RepetitionKey,
    is_program_replay: bool,
) -> bool {
    let Some(final_outcome) = finals.get(trial) else {
        return false;
    };
    if is_program_replay {
        return true;
    }
    trial_worker::read_trial_document(&run_dir.join(final_outcome.key.directory().as_str()))
        .map(|document| {
            document.has_replayable_inputs(verify) || document.has_artifact_regrade_inputs()
        })
        .unwrap_or(false)
        || (final_outcome.frozen_patch && verify == VerifyMode::Fresh)
}

/// Selects policy from actual retained source bindings, without new ingress.
fn program_recovery_policies(
    tasks: &BTreeMap<String, BoundHarborTask>,
    verify: VerifyMode,
) -> Result<BTreeMap<String, driver::ProgramRecoveryPolicy>, EvalRunError> {
    let programs = tasks
        .iter()
        .filter_map(
            |(id, task)| match driver::ProgramRecoveryPolicy::from_task(task, verify) {
                Ok(Some(policy)) => Some(Ok((id.clone(), policy))),
                Ok(None) => None,
                Err(error) => Some(Err(error)),
            },
        )
        .collect::<Result<BTreeMap<_, _>, EvalRunError>>()?;
    Ok(programs)
}

/// Map recovered custody only through the protected plan and exact journaled
/// execution starts. Unknown identities cannot be charged to guessed capacity.
fn quarantined_execution_keys(
    provider: &ProviderSelection,
    order: &[RepetitionKey],
    replay: &Replay,
    history: &[Vec<EvalJournalRecord>],
    current: &[EvalJournalRecord],
    owner: Option<&RunDirLock>,
    programs: &BTreeMap<String, driver::ProgramRecoveryPolicy>,
) -> Result<BTreeSet<TrialKey>, EvalRunError> {
    let Some(source) = provider.task_source() else {
        return Ok(BTreeSet::new());
    };
    let invalid = || {
        EvalRunError::Worker(
            "provider custody execution does not match the protected plan and journal".into(),
        )
    };
    let planned: BTreeSet<_> = order.iter().collect();
    let mut requested: BTreeMap<TrialKey, BTreeSet<u32>> = BTreeMap::new();
    for identity in source.quarantined_executions() {
        if !identity.is_valid() {
            return Err(invalid());
        }
        let key = TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: identity.profile,
                task_id: identity.task,
                repetition_index: identity.repetition_index,
            },
            trial_index: identity.trial,
        };
        if !planned.contains(&key.repetition) {
            return Err(invalid());
        }
        requested
            .entry(key)
            .or_default()
            .insert(identity.generation);
    }
    if requested.is_empty() {
        return Ok(BTreeSet::new());
    }
    let mut candidates: BTreeMap<(TrialKey, u32), BTreeMap<u32, bool>> = BTreeMap::new();
    let mut required = BTreeMap::new();
    for (key, generations) in &requested {
        let Some(policy) = programs.get(&key.repetition.task_id) else {
            continue;
        };
        if !generations.iter().any(|generation| *generation > 0) {
            continue;
        }
        let owner = owner.ok_or_else(invalid)?;
        let trial =
            trial_worker::TrialDirectory::open_from_owner(owner, key).map_err(|_| invalid())?;
        let steps = replay.steps.get(key).ok_or_else(invalid)?;
        if !step_program::recovery::original_scope_complete(&trial, policy, steps)
            .map_err(|_| invalid())?
        {
            return Err(invalid());
        }
        required.insert(key.clone(), steps.sealed.len());
        for generation in generations
            .iter()
            .copied()
            .filter(|generation| *generation > 0)
        {
            let placement = step_program::recovery::program_custody_placement(
                &trial, generation, policy, steps,
            )
            .map_err(|_| invalid())?;
            candidates
                .entry((key.clone(), placement.ordinal))
                .or_default()
                .insert(generation, placement.requires_regrade);
        }
    }
    let mut admitted: BTreeMap<TrialKey, BTreeSet<u32>> = BTreeMap::new();
    let mut started = BTreeSet::new();
    let mut active = BTreeMap::new();
    let mut is_regrade = false;
    let mut prefix = Replay::default();
    for row in history.iter().flatten().chain(current.iter()) {
        let affected = match &row.event {
            EvalJournalEvent::Opened { generation, .. } => {
                active.clear();
                is_regrade = *generation > 0;
                None
            }
            EvalJournalEvent::TrialStarted { key, verify_only } => {
                if requested.contains_key(key) {
                    started.insert(key.clone());
                    if !*verify_only {
                        admitted.entry(key.clone()).or_default().insert(0);
                    }
                    let complete = required.get(key).is_some_and(|count| {
                        prefix
                            .steps
                            .get(key)
                            .is_some_and(|steps| !steps.poisoned && steps.sealed.len() == *count)
                    });
                    active.insert(key.clone(), *verify_only && complete);
                }
                Some(key)
            }
            EvalJournalEvent::StepClosed { closure } => Some(&closure.step.attempt),
            EvalJournalEvent::TrialFinished { key, .. } => {
                active.remove(key);
                None
            }
            _ => None,
        };
        prefix.apply(std::slice::from_ref(row));
        let Some(key) = affected.filter(|key| active.get(*key) == Some(&true)) else {
            continue;
        };
        let Some(steps) = prefix.steps.get(key).filter(|steps| !steps.poisoned) else {
            return Err(invalid());
        };
        let ordinal = u32::try_from(steps.pass_covered.len()).map_err(|_| invalid())?;
        let Some(pending) = candidates.get_mut(&(key.clone(), ordinal)) else {
            continue;
        };
        let lower = prefix.next_verify_generation(key).ok_or_else(invalid)?;
        pending.retain(|generation, requires_regrade| {
            if *generation >= lower && (!*requires_regrade || is_regrade) {
                admitted.entry(key.clone()).or_default().insert(*generation);
                false
            } else {
                true
            }
        });
    }
    for (key, generations) in &requested {
        if programs.contains_key(&key.repetition.task_id) {
            if !generations.iter().all(|generation| {
                admitted
                    .get(key)
                    .is_some_and(|allowed| allowed.contains(generation))
            }) {
                return Err(invalid());
            }
        } else {
            // Ordinary nonprogram scopes: exactly one generation, a journaled
            // start, and a generation within the replayed verify-start count.
            if generations.len() > 1
                || !started.contains(key)
                || generations.iter().any(|generation| {
                    *generation > replay.verify_starts.get(key).copied().unwrap_or(0)
                })
            {
                return Err(invalid());
            }
        }
    }
    Ok(requested.into_keys().collect())
}

/// Reads the plan's Harbor dataset lock for unconditional publication,
/// verifying its parsed digest against the plan's declared lock digest.
///
/// Lock-free dataset kinds (openlab, local, Git, instruction) carry no
/// executable lock: their comparability binds through other plan identities,
/// so no `dataset.lock.json` is published for them.
fn harbor_lock_json(plan: &EvalRunPlanDocument) -> Result<Option<Vec<u8>>, EvalRunError> {
    let crate::runs::scheduler::run_config::DatasetConfig::Harbor { lock, .. } =
        &plan.config.dataset
    else {
        return Ok(None);
    };
    let bytes = trial_worker::read_bounded(lock, u64::MAX).map_err(EvalRunError::Io)?;
    let parsed =
        crate::model::wire::executable_dataset::ExecutableDatasetLock::from_json_bytes(&bytes)
            .map_err(|error| {
                EvalRunError::Plan(format!("the plan's dataset lock is invalid: {error}"))
            })?;
    if parsed.digest_sha256() != plan.lock_sha256 {
        return Err(EvalRunError::Plan(
            "the plan's dataset lock no longer matches the plan's lock digest".to_owned(),
        ));
    }
    Ok(Some(bytes))
}

/// Rejects journal-known terminal records before provider or journal mutation.
fn preflight_suite_trials(
    run_dir: &Path,
    digest: &str,
    paths: &[PathBuf],
) -> Result<(), EvalRunError> {
    let mut trials = BTreeSet::new();
    for (generation, path) in paths.iter().enumerate() {
        let (records, _) = journal::read_records(path)?;
        let generation = u32::try_from(generation)
            .map_err(|_| EvalRunError::Plan("too many journal generations".into()))?;
        check_opened(&records, digest, generation)?;
        for record in records {
            match record.event {
                EvalJournalEvent::TrialStarted { key, .. }
                | EvalJournalEvent::AgentStageSealed { key, .. }
                | EvalJournalEvent::TrialFinished { key, .. }
                | EvalJournalEvent::TrialRetry { key, .. } => {
                    trials.insert(key);
                }
                _ => {}
            }
        }
    }
    for key in trials {
        match trial_worker::read_trial_document(&run_dir.join(key.directory().as_str())) {
            Err(trial_worker::TrialWorkerError::UnsupportedTerminal(error)) => {
                return Err(error.into());
            }
            Ok(_) | Err(trial_worker::TrialWorkerError::Other(_)) => {}
        }
    }
    Ok(())
}

/// Resumes the suite held by `owner` after a crash or interruption.
///
/// The caller supplies the run-directory owner because custody must be held
/// **before** the first authoritative read and across whatever boundary the
/// caller owns: an engine child acquires it, advertises its receipt from it and
/// holds it through its acknowledgement before execution starts. Acquiring it
/// here would both reverse that ordering and conflict with the caller's own
/// exclusive hold on `plan.json`.
pub async fn resume_eval_run(
    owner: &RunDirLock,
    mut tasks: BTreeMap<String, BoundHarborTask>,
    services: EvalRunServices,
) -> Result<EvalRunOutcome, EvalRunError> {
    let run_dir = owner
        .root()
        .canonicalize()
        .map_err(|error| EvalRunError::Io(format!("{}: {error}", owner.root().display())))?;
    let plan = owner.read_plan()?;
    bind_recorded_lazy_image_emulation(&plan, &mut tasks);
    let digest = bound_digest(&plan, &tasks)?;
    let generations = journal_paths(&run_dir)?;
    preflight_suite_trials(&run_dir, &digest, &generations)?;
    initialize_task_source(owner, &services).await?;
    if generations.len() > 1 {
        return Err(EvalRunError::Plan(
            "the run has regrade generations; continue it with `aiperf eval regrade`".to_owned(),
        ));
    }
    let (journal, records) = EvalJournal::reopen(&generations[0], services.clock.clone())?;
    check_opened(&records, &digest, 0)?;
    let replay = replay_of(&records);
    if replay.closed.is_some() {
        let (order, _) = trial_keys(&plan)?;
        let programs = program_recovery_policies(
            &tasks,
            plan.config
                .sandbox
                .as_ref()
                .ok_or_else(|| {
                    EvalRunError::Plan("original sandbox policy is unavailable".to_owned())
                })?
                .verify,
        )?;
        if !quarantined_execution_keys(
            &services.provider,
            &order,
            &replay,
            &[],
            &records,
            Some(owner),
            &programs,
        )?
        .is_empty()
        {
            return Err(EvalRunError::Worker(
                "closed run retains execution custody pending exact cleanup".into(),
            ));
        }
        let profiles = plan
            .config
            .endpoint_profiles
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        assembly::assemble_records(owner, &profiles, std::slice::from_ref(&records))
            .map_err(EvalRunError::Io)?;
        if let Some(observer) = &services.progress {
            let (order, _) = trial_keys(&plan)?;
            let pools = resolve_pools(&plan.config.run_or_default(), services.host);
            observer.replay(&order, pools.trials, &[], &records);
        }
        return outcome_of(&run_dir, &plan, &[records], 0);
    }
    execute(
        &run_dir,
        owner,
        &plan,
        &digest,
        tasks,
        services,
        journal,
        Vec::new(),
        records,
        Pass::Run,
    )
    .await
}

/// Regrades the closed suite held by `owner`: re-verifies every trial's final
/// frozen patch (fresh verification, the verify-only retry path) into a new
/// journal generation; an unclosed regrade generation is continued.
///
/// The caller supplies the run-directory owner for the same reason
/// [`resume_eval_run`] does: custody is held before the first authoritative read
/// and across the caller's own boundary, and acquiring it here would conflict
/// with the caller's exclusive hold on `plan.json`.
pub async fn regrade_eval_run(
    owner: &RunDirLock,
    mut tasks: BTreeMap<String, BoundHarborTask>,
    services: EvalRunServices,
) -> Result<EvalRunOutcome, EvalRunError> {
    let run_dir = owner
        .root()
        .canonicalize()
        .map_err(|error| EvalRunError::Io(format!("{}: {error}", owner.root().display())))?;
    let plan = owner.read_plan()?;
    bind_recorded_lazy_image_emulation(&plan, &mut tasks);
    let digest = bound_digest(&plan, &tasks)?;
    let paths = journal_paths(&run_dir)?;
    preflight_suite_trials(&run_dir, &digest, &paths)?;
    initialize_task_source(owner, &services).await?;
    let mut history = Vec::with_capacity(paths.len());
    for (generation, path) in paths.iter().enumerate() {
        let records = journal::read_journal(path)?;
        check_opened(&records, &digest, generation as u32)?;
        history.push(records);
    }
    let latest_closed = replay_of(history.last().map_or(&[][..], Vec::as_slice))
        .closed
        .is_some();
    if paths.len() == 1 && !latest_closed {
        return Err(EvalRunError::Plan(
            "the run is not closed; finish it with `aiperf eval resume` before `aiperf eval regrade`"
                .to_owned(),
        ));
    }
    let (journal, current) = if latest_closed {
        let generation = u32::try_from(paths.len()).unwrap_or(u32::MAX);
        let journal = EvalJournal::create(
            &run_dir.join(format!("journal.{generation}.jsonl")),
            services.clock.clone(),
            opened(&plan, &digest, generation),
        )?;
        if services.hooks.crash_after_record == Some(0) {
            return Err(EvalRunError::InjectedCrash);
        }
        let records = journal::read_journal(journal.path())?;
        (journal, records)
    } else {
        let (journal, records) =
            EvalJournal::reopen(&paths[paths.len() - 1], services.clock.clone())?;
        history.pop();
        (journal, records)
    };
    execute(
        &run_dir,
        owner,
        &plan,
        &digest,
        tasks,
        services,
        journal,
        history,
        current,
        Pass::Regrade,
    )
    .await
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Run,
    Regrade,
}

fn opened(plan: &EvalRunPlanDocument, digest: &str, generation: u32) -> EvalJournalEvent {
    EvalJournalEvent::Opened {
        schema: JOURNAL_SCHEMA.to_owned(),
        generation,
        plan_digest: digest.to_owned(),
        comparability_key: plan.comparability_key.clone(),
        aiperf: env!("CARGO_PKG_VERSION").to_owned(),
    }
}

/// The plan digest after re-binding: the members must match and this
/// build's preset digest, version and comparability key must equal the
/// plan's (a key this build would mint differently — another key version —
/// is a different plan).
fn bound_digest(
    plan: &EvalRunPlanDocument,
    tasks: &BTreeMap<String, BoundHarborTask>,
) -> Result<String, EvalRunError> {
    check_bound_tasks(plan, tasks)?;
    let mut current = plan.clone();
    current.aiperf = env!("CARGO_PKG_VERSION").to_owned();
    if let Some(task) = tasks.values().next() {
        current.agent_definition_digest = agent_definition_digest(&plan.config, task)?;
    }
    current.comparability_key = plan::comparability_key(
        &plan.config,
        &plan.lock_sha256,
        &plan.selection_sha256,
        &current.agent_definition_digest,
        // `check_bound_tasks` proved the re-attached images match this.
        plan.image_ledger_sha256.as_deref(),
        &current.aiperf,
    )
    .map_err(|error| EvalRunError::Plan(error.to_string()))?;
    current.comparability_key = plan::bind_runtime_key(
        &plan.config,
        current.comparability_key,
        plan.environment.as_ref(),
    )
    .map_err(EvalRunError::Plan)?;
    current
        .digest()
        .map_err(|error| EvalRunError::Plan(error.to_string()))
}

/// The agent preset's definition digest under `config` (the plan binds it,
/// so a build whose preset changed cannot resume the run). A provider agent
/// has no native preset: its comparability identity is the provider command
/// argv (the endpoint is the A/B variable and stays out), the same digest
/// the single-trial external path binds.
fn agent_definition_digest(
    config: &EvalRunConfig,
    task: &BoundHarborTask,
) -> Result<String, EvalRunError> {
    if config.agent.kind == crate::runs::scheduler::run_config::AgentKind::External {
        return crate::runs::external_agent::run::provider_definition_digest(config)
            .map_err(|error| EvalRunError::Plan(format!("{error:#}")));
    }
    let mut spec =
        crate::runs::run_plan::resolve_agent_spec(config, &task.inputs.instruction, None)
            .map_err(|error| EvalRunError::Plan(format!("{error:#}")))?;
    if let Some(controls) = task.openlab_controls {
        controls
            .apply(std::sync::Arc::make_mut(&mut spec))
            .map_err(|error| EvalRunError::Plan(format!("{error:#}")))?;
    }
    Ok(spec.definition_digest.as_str().to_owned())
}

/// Validate a journal generation's opening record against its suite plan.
/// Resume, regrade, and retained-evidence readers share this binding.
pub fn check_opened(
    records: &[EvalJournalRecord],
    digest: &str,
    generation: u32,
) -> Result<(), EvalRunError> {
    match records.first().map(|record| &record.event) {
        Some(EvalJournalEvent::Opened {
            plan_digest,
            generation: found,
            ..
        }) if *found == generation => {
            if plan_digest != digest {
                return Err(EvalRunError::PlanMismatch {
                    journal: plan_digest.clone(),
                    current: digest.to_owned(),
                });
            }
            Ok(())
        }
        Some(EvalJournalEvent::Opened {
            generation: found, ..
        }) => Err(EvalRunError::Plan(format!(
            "journal generation {generation} opens as generation {found}"
        ))),
        _ => Err(EvalRunError::Plan(format!(
            "journal generation {generation} does not begin with its opened record"
        ))),
    }
}

/// The run directory's contiguous, regular journal generations, oldest first.
/// Missing generations must not hide retained newer grading evidence.
pub fn journal_paths(run_dir: &Path) -> Result<Vec<PathBuf>, EvalRunError> {
    let io = |path: PathBuf, source| JournalError::Io { path, source };
    let entries = std::fs::read_dir(run_dir).map_err(|source| io(run_dir.to_owned(), source))?;
    let mut generations = BTreeMap::new();
    for entry in entries {
        let entry = entry.map_err(|source| io(run_dir.to_owned(), source))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let generation = if name == "journal.jsonl" {
            0
        } else if let Some(number) = name
            .strip_prefix("journal.")
            .and_then(|name| name.strip_suffix(".jsonl"))
        {
            let digits = number
                .strip_prefix('+')
                .or_else(|| number.strip_prefix('-'))
                .unwrap_or(number);
            if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
                continue;
            }
            number
                .parse::<u32>()
                .ok()
                .filter(|generation| *generation > 0 && generation.to_string() == number)
                .ok_or_else(|| EvalRunError::Plan("noncanonical journal generation name".into()))?
        } else {
            continue;
        };
        let path = entry.path();
        if !entry
            .file_type()
            .map_err(|source| io(path.clone(), source))?
            .is_file()
        {
            return Err(EvalRunError::Plan(
                "suite journal is not a regular file".into(),
            ));
        }
        generations.insert(generation, path);
    }
    if generations.is_empty() {
        return Err(io(
            run_dir.join("journal.jsonl"),
            std::io::Error::new(std::io::ErrorKind::NotFound, "no suite journal"),
        )
        .into());
    }
    generations
        .into_iter()
        .enumerate()
        .map(|(expected, (generation, path))| {
            if generation as usize != expected {
                return Err(EvalRunError::Plan(format!(
                    "suite journal history is missing generation {expected}"
                )));
            }
            Ok(path)
        })
        .collect()
}

fn replay_of(records: &[EvalJournalRecord]) -> Replay {
    let mut replay = Replay::default();
    replay.apply(records);
    replay
}

/// Observe the original plan-derived repetition ordering in external composition proofs.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub fn trial_keys_for_probe(
    plan: &EvalRunPlanDocument,
) -> Result<(Vec<RepetitionKey>, Vec<String>), EvalRunError> {
    trial_keys(plan)
}

fn trial_keys(
    plan: &EvalRunPlanDocument,
) -> Result<(Vec<RepetitionKey>, Vec<String>), EvalRunError> {
    let run = plan.config.run_or_default();
    let tasks: Vec<_> = plan
        .tasks
        .iter()
        .map(|task| (task.ordinal, task.name.clone()))
        .collect();
    let profiles: Vec<String> = plan.config.endpoint_profiles.keys().cloned().collect();
    Ok((
        repetition_order(&tasks, &profiles, run.repetitions, run.seed)
            .map_err(EvalRunError::Plan)?,
        profiles,
    ))
}

fn trial_resources(task: &BoundHarborTask) -> TrialResources {
    // Sequential phases reserve their dimension-wise peak, with defaults
    // resolved independently rather than inherited from the other environment.
    let reserve =
        |resources: Option<crate::model::wire::plan::ContainerResources>| TrialResources {
            cpu_millis: resources
                .and_then(|resources| resources.cpus())
                .map_or(DEFAULT_TRIAL_CPU_MILLIS, |cpus| {
                    cpus.reservation_millicores().unwrap_or(u64::MAX)
                }),
            memory_bytes: resources
                .and_then(|resources| resources.memory_mb())
                .map_or(DEFAULT_TRIAL_MEMORY_BYTES, |memory_mb| {
                    memory_mb.saturating_mul(1024 * 1024)
                }),
        };
    let agent = reserve(task.manifest.resources);
    let Some(verifier) = task.verifier.as_ref() else {
        return agent;
    };
    let verifier = reserve(verifier.resources);
    TrialResources {
        cpu_millis: agent.cpu_millis.max(verifier.cpu_millis),
        memory_bytes: agent.memory_bytes.max(verifier.memory_bytes),
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute(
    run_dir: &Path,
    owner: &RunDirLock,
    plan: &EvalRunPlanDocument,
    digest: &str,
    tasks: BTreeMap<String, BoundHarborTask>,
    services: EvalRunServices,
    journal: EvalJournal,
    history: Vec<Vec<EvalJournalRecord>>,
    current: Vec<EvalJournalRecord>,
    pass: Pass,
) -> Result<EvalRunOutcome, EvalRunError> {
    let started_ns = services.clock.now_ns();
    let generation = match current.first().map(|record| &record.event) {
        Some(EvalJournalEvent::Opened { generation, .. }) => *generation,
        _ => u32::try_from(history.len()).unwrap_or(u32::MAX),
    };
    let (order, profiles) = trial_keys(plan)?;
    let mut identity_lanes = BTreeMap::new();
    for (position, key) in order.iter().enumerate() {
        let position = u32::try_from(position).map_err(|_| {
            EvalRunError::Plan("frozen eval plan order exceeds the identity lane space".to_owned())
        })?;
        identity_lanes.insert(key.clone(), position);
    }
    let run = plan.config.run_or_default();
    let pools = resolve_pools(&run, services.host);
    if let Some(observer) = &services.progress {
        observer.replay(&order, pools.trials, &history, &current);
    }
    let mut journal = progress::ObservedJournal::new(journal, services.progress.clone());
    let limits = services.host.resource_limits(pools.trials)?;
    let mut resources = BTreeMap::new();
    let paths = PlannedTask::paths(&plan.tasks);
    for task in tasks.values() {
        let request = trial_resources(task);
        // No admission refusal — a task bigger than the host is
        // scheduled alone under a clamped reservation and the oversubscription
        // is disclosed, never scored. The clamp is scheduling backpressure
        // only: the declared CPU count still passes to `docker create`
        // unclamped and the daemon refuses a count above the host's (an
        // environment-open infrastructure failure per trial, as in pinned
        // Harbor's docker environment); over-host memory is accepted and the
        // task runs.
        let (reservation, oversubscribed) =
            ResourceCapacityLedger::reservation_for(&limits, &request);
        if let Some(oversubscribed) = oversubscribed {
            tracing::warn!(
                task = task.manifest.name.as_str(),
                cpu = oversubscribed.cpu,
                memory = oversubscribed.memory,
                requested_cpu_millis = request.cpu_millis,
                requested_memory_bytes = request.memory_bytes,
                "task's declared resources exceed the host's capacity; scheduling \
                 it with a clamped reservation (a scheduling estimate, not an \
                 enforced quota)"
            );
        }
        resources.insert(paths[&task.manifest.ordinal].clone(), reservation);
    }
    let verify = plan
        .config
        .sandbox
        .as_ref()
        .map_or(VerifyMode::Authored, |sandbox| sandbox.verify);
    let profile_permits = plan
        .config
        .endpoint_profiles
        .iter()
        .map(|(id, profile)| {
            (
                id.clone(),
                profile
                    .concurrency
                    .map_or(usize::MAX, |limit| limit as usize),
            )
        })
        .collect();
    let label = run_label(digest)?;
    let is_fresh = history.is_empty() && current.len() == 1;
    // A provider without its own custody ledger keeps its custody evidence
    // only in the journal: finished executions whose records carry teardown
    // uncertainty, plus, for a provider that owns real external containers,
    // unmatched starts. Reconstruct it before the sweep so a failed sweep
    // leaves the quarantine charged.
    let mut journal_pending = journal_pending_for_pass(
        &services.provider,
        services.sweeper.is_some(),
        run_dir,
        &history,
        &current,
    );
    if let Some(sweeper) = &services.sweeper
        && !is_fresh
    {
        // A resumed or continued pass: containers of the interrupted process
        // carry this label; remove them before anything new starts. Only a
        // completed sweep — an authoritative empty-or-removed listing —
        // releases the journal-marked custody; a failed sweep confirms
        // nothing and the quarantine stands.
        match sweeper(label.clone()).await {
            Ok(removed) => {
                journal_pending.clear();
                if removed > 0 {
                    tracing::info!(removed, "swept the interrupted run's containers")
                }
            }
            Err(error) => {
                tracing::warn!(%error, "the resume sweep failed; containers may remain labelled")
            }
        }
    }
    let breaker = AdmissionBreaker::new(services.clock.clone(), services.breaker, services.probes)
        .map_err(|error| EvalRunError::Plan(error.to_string()))?
        // The suite's probes are liveness checks that cannot observe the
        // failure modes that trip the breaker (see services.rs): a passing
        // probe round grants one canary admission, never a full resume.
        .with_verification_permits(1);
    let mut replay = Replay::default();
    for records in &history {
        replay.absorb_history(records);
    }
    replay.apply(&current);
    let programs = program_recovery_policies(&tasks, verify)?;
    let mut quarantined = quarantined_execution_keys(
        &services.provider,
        &order,
        &replay,
        &history,
        &current,
        Some(owner),
        &programs,
    )?;
    // Journal-reconstructed custody joins the provider's quarantine: the
    // executions' reservations stay charged and their trials dispatch no new
    // work until a sweep in this pass has confirmed release (above).
    quarantined.append(&mut journal_pending);
    let admission = Admission {
        run_dir,
        owner: Some(owner),
        order: &order,
        max_attempts: run.retry.max_trials,
        verify,
        limits,
        resources: &resources,
        programs: &programs,
        quarantined: &quarantined,
        profile_permits,
        breaker: &breaker,
        live: services.live.as_deref(),
        hooks: &services.hooks,
        is_full_retry_allowed: pass == Pass::Run,
    };
    let queue = match pass {
        Pass::Run => initial_work(&admission, &mut replay, &mut journal)?,
        Pass::Regrade => regrade_work(&admission, &history, &replay, &mut journal)?,
    };
    // Workers beyond the resource ledger's possible admissions cannot run.
    // Size storage from actual schedulable work, never a hostile pool ceiling.
    let cpu_slots = resources
        .values()
        .map(|request| services.host.cpu_millis / request.cpu_millis.max(1))
        .max()
        .unwrap_or(1);
    let memory_slots = resources
        .values()
        .map(|request| services.host.memory_bytes / request.memory_bytes.max(1))
        .max()
        .unwrap_or(1);
    let resource_slots = usize::try_from(cpu_slots.min(memory_slots))
        .unwrap_or(usize::MAX)
        .max(1);
    let workers = pools.trials.min(queue.len().max(1)).min(resource_slots);
    // The suite-start line goes to the run log only, matching the CLI's
    // FILE_ONLY milestone rule.
    tracing::info!(
        target: aiperf_core::config::logging::FILE_ONLY_TARGET,
        pass = match pass {
            Pass::Run => "run",
            Pass::Regrade => "regrade",
        },
        // `order` is the planned coordinate list (`Vec<RepetitionKey>`), so its
        // length is the requested *repetition* population, not a trial count.
        repetitions = order.len(),
        queued = queue.len(),
        trial_pool = pools.trials,
        trials_bound_by = pool_binding(run.concurrency.trials, pools.trials, services.host),
        verifiers = pools.verifiers,
        verifiers_bound_by = match run.concurrency.verifiers {
            PoolSize::Fixed(_) => "configured",
            PoolSize::Auto => "trials pool",
        },
        docker_ops = pools.docker_ops,
        workers,
        "eval suite starting",
    );
    // Created before the pool: the independent writer must outlive worker
    // settlement and synchronous joins, including unwinding/dropped futures.
    let (mut node_records, record_sender) = match services.node_records {
        Some(artifact) => {
            let capacity =
                std::num::NonZeroUsize::new(workers).unwrap_or(std::num::NonZeroUsize::MIN);
            let (lane, sender) = node_records::NodeRecordLane::start(artifact, capacity)
                .map_err(EvalRunError::Io)?;
            (Some(lane), Some(sender))
        }
        None => (None, None),
    };
    let context = Arc::new(EvalRunContext {
        #[cfg(test)]
        disable_final_program_verification: services
            .hooks
            .disable_final_program_verification
            .clone(),
        #[cfg(test)]
        cancel_final_program_publication: services.hooks.cancel_final_program_publication.clone(),
        #[cfg(test)]
        fail_provider_publication: services.hooks.fail_provider_publication.clone(),
        #[cfg(test)]
        fail_provider_observation: services.hooks.fail_provider_observation.clone(),
        playback_plan_digest: services.capture_playback.then(|| digest.to_owned()),
        node_records: record_sender,
        run_dir: run_dir.to_owned(),
        plan_digest: digest.to_owned(),
        #[cfg(unix)]
        run_custody: owner
            .directory()?
            .try_clone()
            .map_err(|error| EvalRunError::Io(format!("sharing run-directory custody: {error}")))?,
        config: plan.config.clone(),
        identity_lanes,
        identity_mint: aiperf_core::dispatch::identity::IdentityMint::shared(),
        tasks,
        label: label.as_str().to_owned(),
        docker_ops: tokio::sync::Semaphore::new(pools.docker_ops.min(workers)),
        verifiers: tokio::sync::Semaphore::new(pools.verifiers.min(workers)),
        provider: services.provider,
        driver: services.driver,
        budget_pauses: services.budget_pauses.clone(),
        endpoint_secrets: services.endpoint_secrets.clone(),
        live: services.live.clone(),
        fail_records_write: services.hooks.fail_records_write.clone(),
        fail_raw_write: services.hooks.fail_raw_write.clone(),
        fail_raw_directory_sync: services.hooks.fail_raw_directory_sync.clone(),
        fail_playback_write: services.hooks.fail_playback_write.clone(),
        fail_playback_directory_sync: services.hooks.fail_playback_directory_sync.clone(),
        fail_verification_write: services.hooks.fail_verification_write.clone(),
        swap_trial_pathname: services.hooks.swap_trial_pathname.clone(),
    });
    let mut pool = WorkerPool::spawn(workers, Arc::new(HarborWorkerFactory(context)))
        .map_err(|error| EvalRunError::Worker(error.to_string()))?;
    let driven = match node_records.as_mut() {
        Some(lane) => {
            let execution = drive(&admission, &mut replay, &mut journal, &mut pool, queue);
            tokio::pin!(execution);
            tokio::select! {
                biased;
                terminal = lane.terminal() => Err(EvalRunError::Io(terminal.err().unwrap_or_else(|| {
                    "node-record writer ended before suite scheduling".to_owned()
                }))),
                driven = &mut execution => driven,
            }
        }
        None => drive(&admission, &mut replay, &mut journal, &mut pool, queue).await,
    };
    // A crash (injected or real) stops here: the run directory stays as the
    // interrupted process left it.
    // Shutting the pool down lets in-flight executions finish their own
    // files; none of them is journaled, which is the crash shape resume
    // handles (an unjournaled trial directory).
    pool.shutdown();
    // Pool shutdown drops the last worker/factory sender. Drain and finish the
    // writer before derived results or a successful Closed record can publish.
    let record_result = node_records.take().map_or(Ok(()), |lane| lane.finish());
    let drive_outcome = match (driven, record_result) {
        (Err(primary), Err(records)) => {
            return Err(EvalRunError::Io(format!(
                "{primary}; node records: {records}"
            )));
        }
        (Err(primary), Ok(())) => return Err(primary),
        (Ok(_), Err(records)) => return Err(EvalRunError::Io(records)),
        (Ok(outcome), Ok(())) => outcome,
    };
    let cleanup_pending = match drive_outcome {
        DriveOutcome::Finished => None,
        DriveOutcome::CleanupPending(pending) => Some(pending),
    };
    // The closing run-label sweep is the run scope's custody reconciliation.
    // When the drive drained with cleanup pending, only a completed sweep —
    // an authoritative label listing whose every listed resource was removed
    // — confirms release and lets the pass close. A failed or unavailable
    // sweep confirms nothing: the journal stays unclosed and the custody
    // evidence stands for the resumed pass.
    let mut custody_confirmed = cleanup_pending.is_none();
    if let Some(sweeper) = &services.sweeper {
        match sweeper(label).await {
            Ok(removed) => {
                custody_confirmed = true;
                if removed > 0 {
                    tracing::info!(
                        removed,
                        "the closing run-label sweep removed leftover labelled resources"
                    );
                }
            }
            Err(error) => {
                tracing::warn!(%error, "the closing run-label sweep failed; containers may remain labelled");
            }
        }
    }
    if let Some(pending) = cleanup_pending {
        if !custody_confirmed {
            return Err(EvalRunError::Worker(format!(
                "{} execution(s) retain capacity pending exact resource cleanup; \
                 reconcile provider custody before resuming this run",
                pending.len(),
            )));
        }
        // Custody is confirmed released, but custody alone does not settle an
        // execution: the pass may close only when every pending execution's
        // trial is settled under THIS pass's obligations. Verify-only reruns
        // reuse the trial key, so an earlier generation's terminal is not proof.
        // Eligibility mirrors the scheduler's own pure rules and dispositions:
        // a retry an accepted profile abort disposed of is not owed (the
        // admission drop refuses only full reruns), a regrade's documented
        // skip (no replayable retained inputs) owes nothing, and anything
        // else unfinished stays the next pass's decision — never a silent
        // close.
        let finals = match pass {
            Pass::Regrade => final_outcomes(&history),
            Pass::Run => BTreeMap::new(),
        };
        let unresolved = pending
            .iter()
            .filter(|key| {
                let Some(trial) = replay.trials.get(&key.repetition) else {
                    // Unreachable for any journal this suite wrote: every
                    // pending key names a journaled execution whose start the
                    // replay noted into `trials` — an unmatched start carries
                    // its own `TrialStarted`; a marked terminal's finish
                    // follows its start in the same generation (a torn tail
                    // truncates only the LAST line, so it cannot orphan a
                    // finish); a Task-custody key is rejected unless its
                    // exact start is journaled (`quarantined_execution_keys`).
                    // A missing trial means journal corruption this path never
                    // validated: fail closed rather than settle an execution
                    // the journal cannot account for.
                    return true;
                };
                // (1) The trial's latest execution is still in flight: the
                // journal validator itself refuses Closed over an active
                // trial. An unmatched start whose trial never progressed
                // lands here too — its start is the latest.
                if trial.in_flight.is_some() {
                    return true;
                }
                // (2) A journaled retry the quarantine hid from admission is
                // still owed unless an accepted profile abort disposed it
                // (the abort drop refuses only full reruns).
                if let Some(work) = &trial.pending
                    && !(work.mode == TrialMode::Full
                        && replay
                            .aborted
                            .contains_key(&key.repetition.endpoint_profile_id))
                {
                    return true;
                }
                if trial.last_finished.is_some() {
                    // (3) A crash between a retryable terminal and its
                    // journaled retry decision leaves that decision to
                    // initial_work — which never ran for a quarantined trial.
                    // Evaluate the same pure rule on the trial's latest
                    // finish, whichever execution it was.
                    if undecided_retry_owed(
                        &replay,
                        trial,
                        run_dir,
                        verify,
                        run.retry.max_trials,
                        pass == Pass::Run,
                    ) {
                        return true;
                    }
                    // Settled: custody is confirmed and the trial's latest
                    // finish — whichever execution it was — stands with no
                    // retry owed. The pending key may BE that finish (a grade
                    // established before cleanup failed is accepted evidence
                    // and stands) or an earlier execution a later finish in
                    // this generation superseded: a crash-orphaned unmatched
                    // start whole-rerun at the next ordinal, or a retryable
                    // terminal whose earned retry then finished (`retry_after`
                    // admits infrastructure failures while the trial's budget
                    // lasts). A scored finish earns no rerun and a
                    // verify-only rerun reuses the trial key, so neither
                    // produces a differing finish.
                    return false;
                }
                // (4) No finish in this pass's replay: the terminal is
                // from a regrade's earlier generation or, under a
                // run, impossible — an unmatched start would still be in
                // flight — so a run fails closed; a regrade settles the trial
                // by its recorded terminal exactly when the pass owed it no
                // re-verification (the documented skip: no replayable
                // retained inputs).
                match pass {
                    Pass::Run => true,
                    Pass::Regrade => regrade_owes_trial(
                        &finals,
                        run_dir,
                        verify,
                        &key.repetition,
                        programs.contains_key(&key.repetition.task_id)
                            && replay
                                .steps
                                .get(key)
                                .is_some_and(|steps| !steps.sealed.is_empty()),
                    ),
                }
            })
            .count();
        if unresolved > 0 {
            return Err(EvalRunError::Worker(format!(
                "exact cleanup is confirmed, but {unresolved} execution(s) lack a settled \
                 terminal in this pass or still owe an eligible retry; repeat the pass to \
                 finish them"
            )));
        }
        tracing::info!(
            reconciled = pending.len(),
            "the closing run-label sweep confirmed exact cleanup; the journaled terminals stand"
        );
    }
    // Close: the derived artifacts first, then the Closed record.
    let mut generations = history;
    generations.push(journal::read_journal(journal.path())?);
    let outcome = outcome_of(run_dir, plan, &generations, generation)?;
    assemble_records(owner, &profiles, &generations).map_err(EvalRunError::Io)?;
    journal.append(EvalJournalEvent::Closed {
        complete: outcome.complete,
    })?;
    let elapsed = std::time::Duration::from_nanos(
        u64::try_from(services.clock.now_ns().saturating_sub(started_ns)).unwrap_or(0),
    );
    // Suite completion trails the caller's end-of-run summary, so it goes to
    // the run log only (matching the CLI's FILE_ONLY milestone rule).
    tracing::info!(
        target: aiperf_core::config::logging::FILE_ONLY_TARGET,
        pass = match pass {
            Pass::Run => "run",
            Pass::Regrade => "regrade",
        },
        trials = outcome.counts.repetitions,
        scored = outcome.counts.scored,
        passed = outcome.counts.passed,
        excluded = outcome.counts.excluded,
        unscored = outcome.counts.unscored,
        infrastructure_failed = outcome.counts.infrastructure_failed,
        harness_fault = outcome.counts.harness_fault,
        not_run = outcome.counts.not_run,
        complete = outcome.complete,
        elapsed = ?elapsed,
        "eval run finished",
    );
    Ok(outcome)
}

/// A regrade's work: Verify only on every repetition's final trial that holds a
/// frozen patch. A continued generation follows the journal exactly as a
/// resumed run does: an execution in flight at the crash reruns Verify
/// only, a journaled retry runs, a retry the crash left undecided is
/// decided (verify-only retries only) and journaled, and a trial finished
/// with no retry due is done.
///
/// A final trial that retains no replayable input is never regraded: its
/// recorded terminal stands and a confirmed custody release may close.
fn regrade_work(
    admission: &Admission<'_>,
    history: &[Vec<EvalJournalRecord>],
    replay: &Replay,
    journal: &mut progress::ObservedJournal,
) -> Result<VecDeque<TrialWork>, EvalRunError> {
    let finals = final_outcomes(history);
    let mut queue = VecDeque::new();
    for trial in admission.order {
        if admission
            .quarantined
            .iter()
            .any(|key| &key.repetition == trial)
        {
            continue;
        }
        let Some(final_outcome) = finals.get(trial) else {
            continue;
        };
        let program_replay = admission.programs.contains_key(&trial.task_id)
            && replay
                .steps
                .get(&final_outcome.key)
                .is_some_and(|steps| !steps.sealed.is_empty());
        let replayable = program_replay
            || match trial_worker::read_trial_document(
                &admission
                    .run_dir
                    .join(final_outcome.key.directory().as_str()),
            ) {
                Ok(document) => {
                    document.has_replayable_inputs(admission.verify)
                        || document.has_artifact_regrade_inputs()
                }
                Err(trial_worker::TrialWorkerError::UnsupportedTerminal(error)) => {
                    return Err(error.into());
                }
                Err(_) => false,
            };
        // Journal-proven recorded Fresh patches still reach worker validation:
        // missing/corrupt baseline evidence is a recorded refusal, not a silent skip.
        let replayable =
            replayable || (final_outcome.frozen_patch && admission.verify == VerifyMode::Fresh);
        if !replayable {
            continue;
        }
        let state = replay.trials.get(trial).cloned().unwrap_or_default();
        if state.in_flight.is_none() {
            if let Some(work) = state.pending {
                queue.push_back(work);
                continue;
            }
            if state.last_finished.is_some() {
                if let Some(work) = undecided_retry(admission, replay, journal, &state)? {
                    queue.push_back(work);
                }
                continue;
            }
        }
        queue.push_back(TrialWork {
            key: final_outcome.key.clone(),
            mode: TrialMode::VerifyOnly {
                verify_generation: replay
                    .next_verify_generation(&final_outcome.key)
                    .ok_or_else(|| {
                        EvalRunError::Plan("verification generation space is exhausted".to_owned())
                    })?,
            },
        });
    }
    Ok(queue)
}

/// The outcome of the journal generations: `results.jsonl` (rewritten) and
/// the counts.
fn outcome_of(
    run_dir: &Path,
    plan: &EvalRunPlanDocument,
    generations: &[Vec<EvalJournalRecord>],
    generation: u32,
) -> Result<EvalRunOutcome, EvalRunError> {
    let (order, _) = trial_keys(plan)?;
    let outcomes = final_outcomes(generations);
    let results_sha256 = write_results(run_dir, &order, &outcomes, plan.environment.as_ref())
        .map_err(EvalRunError::Io)?;
    let mut counts = EvalRunCounts {
        repetitions: order.len(),
        ..EvalRunCounts::default()
    };
    for trial in &order {
        match outcomes
            .get(trial)
            .map(|outcome: &FinalOutcome| outcome.classification)
        {
            Some(TrialClassification::Scored { passed, .. }) => {
                counts.scored += 1;
                counts.passed += usize::from(passed);
            }
            Some(TrialClassification::Excluded { .. }) => counts.excluded += 1,
            Some(TrialClassification::Unscored { .. }) => counts.unscored += 1,
            Some(TrialClassification::InfrastructureFailed { .. }) => {
                counts.infrastructure_failed += 1;
            }
            Some(TrialClassification::HarnessFault { .. }) => counts.harness_fault += 1,
            None => counts.not_run += 1,
        }
    }
    let retire_errors: u64 = generations
        .iter()
        .flatten()
        .filter_map(|record| match &record.event {
            EvalJournalEvent::TrialFinished {
                session_retire_errors,
                ..
            } => Some(*session_retire_errors),
            _ => None,
        })
        .sum();
    Ok(EvalRunOutcome {
        run_dir: run_dir.to_owned(),
        generation,
        complete: counts.infrastructure_failed == 0
            && counts.not_run == 0
            && counts.harness_fault == 0
            && retire_errors == 0,
        counts,
        results_sha256,
        environment: plan.environment.clone(),
    })
}

#[cfg(test)]
mod custody_tests {
    //! The journal-custody reconstruction contract, proven against
    //! hand-written journal records and verification documents (no provider):
    //! which evidence holds an execution's capacity, and what shape of record
    //! proves a clean teardown.
    use super::*;

    fn key(profile: &str, task: &str, trial: u32) -> TrialKey {
        TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: profile.to_owned(),
                task_id: task.to_owned(),
                repetition_index: 0,
            },
            trial_index: trial,
        }
    }

    fn started(seq: u64, key: &TrialKey, verify_only: bool) -> EvalJournalRecord {
        EvalJournalRecord {
            seq,
            at_ns: 0,
            event: EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only,
            },
        }
    }

    fn record_path(
        key: &TrialKey,
        generation: u32,
    ) -> crate::model::wire::trial::identity::RunRelativePath {
        key.directory()
            .join(format!("verify-{generation}").as_str())
            .and_then(|dir| dir.join(trial_worker::VERIFICATION_RECORD))
            .expect("the layout is valid")
    }

    fn finished(
        seq: u64,
        key: &TrialKey,
        path: &crate::model::wire::trial::identity::RunRelativePath,
    ) -> EvalJournalRecord {
        EvalJournalRecord {
            seq,
            at_ns: 0,
            event: EvalJournalEvent::TrialFinished {
                key: key.clone(),
                classification: TrialClassification::Scored {
                    passed: true,
                    authority: crate::model::report::vocabulary::Authority::AiperfVerified,
                },
                reward: Some(1.0),
                record: path.clone(),
                trajectory_sha256: None,
                stop: None,
                frozen_patch: true,
                session_retire_errors: 0,
            },
        }
    }

    /// Writes (or, with `contents: None`, leaves absent) the verification
    /// record for `key`/`generation` under `run_dir`.
    fn write_record(
        run_dir: &Path,
        key: &TrialKey,
        generation: u32,
        contents: Option<serde_json::Value>,
    ) -> crate::model::wire::trial::identity::RunRelativePath {
        let path = record_path(key, generation);
        if let Some(contents) = contents {
            let absolute = run_dir.join(path.as_str());
            std::fs::create_dir_all(absolute.parent().expect("parent")).unwrap();
            std::fs::write(absolute, serde_json::to_vec(&contents).unwrap()).unwrap();
        }
        path
    }

    fn record_json(
        key: &TrialKey,
        generation: u32,
        teardown_errors: serde_json::Value,
    ) -> serde_json::Value {
        serde_json::json!({
            "schema": crate::model::core::TRIAL_SCHEMA,
            "key": serde_json::to_value(key).expect("key serializes"),
            "generation": generation,
            "teardown_errors": teardown_errors,
        })
    }

    #[test]
    fn reconstruction_binds_marked_evidence_and_never_forgets_it() {
        let run_dir = tempfile::tempdir().expect("tempdir");
        let clean = key("p", "clean", 0);
        let marked = key("p", "marked", 0);
        let placeholder = key("p", "placeholder", 0);
        let corrupt = key("p", "corrupt", 0);
        let wrong_generation = key("p", "wrong-generation", 0);
        let wrong_key = key("p", "wrong-key", 0);
        let unmatched = key("p", "unmatched", 0);
        let reverified = key("p", "reverified", 0);
        // Clean, bound record: schema + key + generation-path + empty
        // teardown_errors.
        let clean_path = write_record(
            run_dir.path(),
            &clean,
            0,
            Some(record_json(&clean, 0, serde_json::json!([]))),
        );
        // Marked record: non-empty teardown evidence.
        let marked_path = write_record(
            run_dir.path(),
            &marked,
            0,
            Some(record_json(
                &marked,
                0,
                serde_json::json!(["close timed out"]),
            )),
        );
        // Corrupt record: unreadable as JSON.
        let corrupt_path = record_path(&corrupt, 0);
        let absolute = run_dir.path().join(corrupt_path.as_str());
        std::fs::create_dir_all(absolute.parent().unwrap()).unwrap();
        std::fs::write(absolute, b"not json").unwrap();
        // Well-formed record whose claimed generation does not match the
        // journaled path's verify-<n> layout.
        let wrong_generation_path = write_record(
            run_dir.path(),
            &wrong_generation,
            1,
            Some(record_json(&wrong_generation, 0, serde_json::json!([]))),
        );
        // Well-formed record bound to a DIFFERENT execution key.
        let wrong_key_path = write_record(
            run_dir.path(),
            &wrong_key,
            0,
            Some(record_json(
                &key("p", "someone-else", 0),
                0,
                serde_json::json!([]),
            )),
        );
        // A marked generation-0 record is not erased by a clean re-verify
        // record in a later generation: evidence unions across generations.
        let reverified_gen0 = write_record(
            run_dir.path(),
            &reverified,
            0,
            Some(record_json(
                &reverified,
                0,
                serde_json::json!(["close timed out"]),
            )),
        );
        let reverified_gen1 = write_record(
            run_dir.path(),
            &reverified,
            1,
            Some(record_json(&reverified, 1, serde_json::json!([]))),
        );
        let current = vec![
            started(0, &clean, false),
            finished(1, &clean, &clean_path),
            started(2, &marked, false),
            finished(3, &marked, &marked_path),
            started(4, &placeholder, false),
            finished(5, &placeholder, &placeholder.directory()),
            started(6, &corrupt, false),
            finished(7, &corrupt, &corrupt_path),
            started(8, &wrong_generation, false),
            finished(9, &wrong_generation, &wrong_generation_path),
            started(10, &wrong_key, false),
            finished(11, &wrong_key, &wrong_key_path),
            started(12, &unmatched, true),
        ];
        let history = vec![vec![
            started(0, &reverified, false),
            finished(1, &reverified, &reverified_gen0),
        ]];
        let mut current_with_reverify = current.clone();
        current_with_reverify.push(started(13, &reverified, true));
        current_with_reverify.push(finished(14, &reverified, &reverified_gen1));
        for records in [&current, &current_with_reverify] {
            let pending = journaled_cleanup_pending(run_dir.path(), &history, records, false);
            assert!(
                pending.contains(&marked),
                "teardown-marked terminal is custody-pending"
            );
            assert!(
                pending.contains(&corrupt),
                "a corrupt record cannot prove clean custody"
            );
            assert!(
                pending.contains(&wrong_generation),
                "a record whose generation does not match its path proves nothing"
            );
            assert!(
                pending.contains(&wrong_key),
                "a record bound to another execution proves nothing"
            );
            assert!(
                pending.contains(&reverified),
                "a clean re-verification never erases the marked original"
            );
            assert!(
                !pending.contains(&clean),
                "a bound clean record proves release"
            );
            assert!(
                !pending.contains(&placeholder),
                "the trial-directory placeholder makes no cleanup claim"
            );
            assert!(
                !pending.contains(&unmatched),
                "unmatched starts are the caller's provider-semantics decision"
            );
        }
        let pending = journaled_cleanup_pending(run_dir.path(), &history, &current, true);
        assert!(
            pending.contains(&unmatched),
            "external-custody providers quarantine the latest unmatched start"
        );
        // A finished execution is no longer unmatched, even when its record
        // is clean.
        assert!(!pending.contains(&clean));
    }

    #[test]
    fn a_missing_record_file_cannot_prove_clean_custody() {
        let run_dir = tempfile::tempdir().expect("tempdir");
        let lost = key("p", "lost", 0);
        let path = write_record(run_dir.path(), &lost, 0, None);
        let records = vec![started(0, &lost, false), finished(1, &lost, &path)];
        let pending = journaled_cleanup_pending(run_dir.path(), &[], &records, false);
        assert!(
            pending.contains(&lost),
            "a record that was never written cannot erase the obligation"
        );
    }

    /// A Docker source injected as a `Task` is still a journal-reconstructing
    /// provider: even with no sweeper configured, an unmatched start must gate
    /// the pass. A ledger-owning source carries no journal-only custody.
    #[test]
    fn a_docker_task_source_still_reconstructs_journal_custody() {
        use crate::execution::task_runtime::{TaskMechanism, TaskMechanismSource};
        use std::sync::Arc;

        /// A source whose custody lives in its own ledger: the injected
        /// Kubernetes-like contract with the default hooks.
        #[derive(Debug)]
        struct LedgerSource;
        impl TaskMechanismSource for LedgerSource {
            fn build(
                &self,
                _worker_id: &str,
                _clock: &std::rc::Rc<dyn aiperf_core::clock::Clock>,
            ) -> Result<
                std::rc::Rc<dyn TaskMechanism>,
                crate::model::wire::task::runtime::TaskRuntimeError,
            > {
                Err(crate::model::wire::task::runtime::TaskRuntimeError::Unsupported)
            }
        }

        let run_dir = tempfile::tempdir().expect("tempdir");
        let unmatched = key("p", "unmatched", 0);
        let current = vec![started(0, &unmatched, true)];

        let docker: Arc<dyn TaskMechanismSource> =
            Arc::new(crate::docker::task_mechanism::DockerTaskMechanismSource::new());
        let docker_provider = ProviderSelection::Task(docker);
        assert!(docker_provider.reconstructs_journal_custody());
        let pending =
            journal_pending_for_pass(&docker_provider, false, run_dir.path(), &[], &current);
        assert!(
            pending.contains(&unmatched),
            "a Docker Task source keeps the unmatched start quarantined even without a configured sweeper"
        );

        let ledger_provider = ProviderSelection::Task(Arc::new(LedgerSource));
        assert!(!ledger_provider.reconstructs_journal_custody());
        assert!(
            journal_pending_for_pass(&ledger_provider, true, run_dir.path(), &[], &current)
                .is_empty(),
            "a ledger-owning source keeps no journal-only custody"
        );
    }
}
