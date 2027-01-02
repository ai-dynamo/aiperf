// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval replay` source binding: an eval run directory admitted as a
//! replay source only when fully bound.
//!
//! Binding proves, before any trial is read for replay:
//!
//! 1. **Integrity** — `plan.json` parses and digests; `eval.yaml` (always
//!    required) re-validates as an [`EvalRunConfig`] and
//!    normalizes to the plan's config exactly; and the dataset's lock
//!    identities bind against the plan. Harbor's stored `dataset.lock.json`
//!    parses offline, its digest matches `plan.lock_sha256`, and the
//!    selection's digest matches `plan.selection_sha256`; an Open Lab run's
//!    retained overlay is re-acquired and its recomputed suite and selection
//!    digests must match the same plan fields. Kinds without a replayable
//!    environment refuse at restoration.
//! 2. **Journal-sealed membership** — a trial is a replay candidate only
//!    when the journal proves its trajectory settled: an `AgentStageSealed`
//!    record, or a `TrialFinished` carrying `trajectory_sha256`. An
//!    agent-complete trial whose verification never settled replays
//!    labelled `verify_incomplete`; later verify-only generations supersede
//!    earlier rows for the same key and never duplicate.
//! 3. **Per-trial admission** — the sealed digest must match the bytes of
//!    `trajectory.jsonl`, the trajectory must close with a terminal record on
//!    the root session, carry no redacted payloads (`env_sourced_redacted`,
//!    elided blobs), and hold at least one model call; the trial's
//!    persisted `image_id` is the executed tool image (never a
//!    re-resolution of the config).
//! 4. **Restoration acquisition** — the planned task retains identities, not
//!    the effective environment, so the task package is re-acquired
//!    digest-verified: Harbor members through `dataset.lock.json` (mapped
//!    local repositories only — replay never fetches over the network; an
//!    unmapped repository refuses the trial), Open Lab tasks through the
//!    retained overlay. Every restored manifest is verified against the
//!    plan's identities. The restored workspace is the recorded trial's
//!    own: the live trial provisions the task image with no staged host
//!    tree, so restoration is image-native and an overlay's workspace asset
//!    remains lock-bound provenance, never a replay-side mount.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::BlobRef;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use sha2::{Digest, Sha256};

use crate::capture::run_config::{DatasetConfig, EvalRunConfig};
use crate::execution::task::harbor::BoundHarborTask;
use crate::model::wire::executable_dataset::ExecutableDatasetLock;
use crate::model::wire::import::{HarborDatasetLockV1, HarborDatasetSelection};
use crate::model::wire::journal::EvalJournalEvent;
use crate::model::wire::policy::PhaseNetwork;
use crate::model::wire::trial::identity::TrialKey;
use crate::runs::journal::read_journal;
use crate::runs::scheduler::plan::{EvalRunPlanDocument, PlannedTask, repetition_order};
use crate::runs::scheduler::{journal_paths, read_plan, trial_worker};
use crate::source::import::{HarborSource, SourceAcquirer as _};

/// The bound on one trajectory log read at admission.
const MAX_TRAJECTORY_LOG_BYTES: u64 = 1 << 30;

/// The per-command deadline the live run resolves when the stored config
/// declares no `agent.limits.command_timeout_seconds`: the agent presets'
/// declared default, one minute in nanoseconds. Restoration never invents a
/// quieter deadline — a stored config value or the task family's immutable
/// ceiling always takes precedence over this fallback.
const PRESET_DEFAULT_COMMAND_TIMEOUT_NS: u64 = 60_000_000_000;

/// A configuration-only binding request.
#[derive(Clone, Debug, Default)]
pub struct BindEvalRunRequest {
    /// The eval run directory (`plan.json`, `journal.jsonl`, `eval.yaml`).
    pub run_dir: PathBuf,
    /// Restrict replay to these trial identities
    /// (`<profile>/<task>/rep-<n>/trial-<m>`); absent selects every eligible
    /// trial in source order.
    pub trial_filter: Option<BTreeSet<String>>,
    /// Explicit tool-image retarget (`--image`); recorded and executed
    /// identities are both recorded in the binding.
    pub image_override: Option<String>,
    /// Locked-URL repository mappings resolved by the composition layer (the
    /// fetch cache), used before the stored config's mappings per locked URL;
    /// a stored mapping without an override is retained. Replay never fetches
    /// over the network itself.
    pub repository_overrides: Option<BTreeMap<String, PathBuf>>,
}

/// One trial admitted to replay with its restored environment.
#[derive(Clone, Debug)]
pub struct BoundEvalTrial {
    /// The trial.
    pub key: TrialKey,
    /// Run-relative trial directory (`trials/<p>/<t>/rep-<n>/trial-<m>`).
    pub run_relative_dir: String,
    /// Sealed lowercase hex SHA-256 of `trajectory.jsonl`.
    pub trajectory_sha256: String,
    /// The trial's persisted task image identity.
    pub recorded_image: String,
    /// The image the replay executes: the recorded identity, or the explicit
    /// `--image` retarget.
    pub executed_image: String,
    /// The agent completed but verification never settled.
    pub verify_incomplete: bool,
    /// The restored task environment.
    pub environment: RestoredTaskEnvironment,
}

/// The task environment restored from the digest-verified task package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestoredTaskEnvironment {
    /// Absolute in-container working directory.
    pub workdir: String,
    /// Container user agent commands run as, when the task declares one.
    pub user: Option<String>,
    /// Literal public environment bindings set on every agent command.
    pub environment: BTreeMap<String, String>,
    /// CPU bound, preserving authored fractional quantities.
    pub cpus: Option<aiperf_core::host_probe::cpu::CpuLimit>,
    /// Memory bound in MiB, when authored.
    pub memory_mb: Option<u64>,
    /// The task's authored, fully resolved agent-phase network.
    pub network: PhaseNetwork,
    /// Staged workspace source tree; absent for image-native workspaces. The
    /// live trial provisions the task's image with no staged host tree
    /// (`crate::runs::trial::environment_spec`), so eval-run restoration is
    /// always image-native today.
    pub workspace_source: Option<PathBuf>,
    /// Shell interpreter the task's commands run through.
    pub interpreter: Vec<String>,
    /// The recorded run's resolved per-command deadline: the stored config's
    /// `agent.limits.command_timeout_seconds` (the agent presets' declared
    /// default when undeclared), narrowed by the task family's immutable
    /// ceiling. Never a silent replay-side default.
    pub command_timeout_ns: u64,
}

/// Serializing a bound trial's restored environment failed: the restored
/// environment failed the eval-restored-Docker validation, or the validated
/// environment did not serialize.
#[derive(Debug, thiserror::Error)]
pub enum EnvironmentJsonError {
    /// The restored environment failed validation.
    #[error("restoring trial {trial}: {source}")]
    Restore {
        /// The trial whose restored environment failed validation.
        trial: String,
        /// The validation failure.
        source: aiperf_workloads::graph::tools::TraceEnvironmentError,
    },
    /// The validated environment did not serialize.
    #[error("serializing the restored environment: {0}")]
    Serialize(#[from] serde_json::Error),
}

impl BoundEvalTrial {
    /// Serialize this trial's restored environment into the graph recipe
    /// form the runtime consumes (`ResolvedTraceEnvironment` serialization),
    /// validated at serialization time.
    pub fn environment_json(&self) -> Result<serde_json::Value, EnvironmentJsonError> {
        let environment = &self.environment;
        let resources = (environment.cpus.is_some() || environment.memory_mb.is_some()).then_some(
            aiperf_workloads::graph::tools::RestoredResources {
                cpus: environment.cpus,
                memory_mb: environment.memory_mb,
            },
        );
        let workspace = match &environment.workspace_source {
            // The runtime stages the tree; the serialized mount is the
            // placeholder the staging replaces.
            Some(_) => aiperf_workloads::graph::tools::WorkspaceSpec {
                files: Vec::new(),
                workdir: environment.workdir.clone(),
                interpreter: environment.interpreter.clone(),
                mount_workspace: true,
                command_timeout_ns: environment.command_timeout_ns,
            },
            None => aiperf_workloads::graph::tools::WorkspaceSpec::image_native(
                &environment.workdir,
                environment.interpreter.clone(),
                environment.command_timeout_ns,
            ),
        };
        let resolved =
            aiperf_workloads::graph::tools::ResolvedTraceEnvironment::eval_restored_docker(
                &self.executed_image,
                workspace,
                aiperf_workloads::graph::tools::ContainerLifecycleBounds::default(),
                aiperf_workloads::graph::tools::EnvironmentRestoration {
                    user: environment.user.clone(),
                    environment: environment.environment.clone(),
                    resources,
                    network: match environment.network {
                        PhaseNetwork::Public => {
                            aiperf_workloads::graph::tools::RestoredNetwork::Public
                        }
                        PhaseNetwork::NoNetwork => {
                            aiperf_workloads::graph::tools::RestoredNetwork::Disabled
                        }
                    },
                },
            )
            .map_err(|source| EnvironmentJsonError::Restore {
                trial: self.key.to_string(),
                source,
            })?;
        serde_json::to_value(&resolved).map_err(EnvironmentJsonError::from)
    }
}

/// A candidate the binding excluded, with its typed reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalReplayExclusion {
    /// The excluded trial.
    pub key: TrialKey,
    /// Why it cannot replay.
    pub reason: EvalReplayExclusionReason,
}

/// Typed per-trial exclusion causes (never run-fatal).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvalReplayExclusionReason {
    /// The journal never sealed the trial's trajectory (the run was
    /// interrupted mid-agent, or the agent stage never settled).
    Unsealed,
    /// The trajectory failed admission: a digest mismatch, a torn or
    /// unterminated record stream, a redacted payload, or no model calls.
    TrajectoryRefused(&'static str),
    /// The trial's record carries no persisted image identity.
    MissingImageIdentity,
    /// The trial delegated to child sessions; v1 replays root-only
    /// trajectories.
    SubagentSessionsUnsupported,
    /// The task package could not be re-acquired digest-verified (a locked
    /// repository is unmapped, the source changed, or the kind carries no
    /// environment).
    RestorationUnavailable(String),
}

/// A fully bound eval run replay source.
#[derive(Clone, Debug)]
pub struct BoundEvalReplay {
    /// The canonical run directory.
    pub run_dir: PathBuf,
    /// The validated suite plan.
    pub plan: EvalRunPlanDocument,
    /// The plan's digest.
    pub plan_digest: String,
    /// Admitted trials in source order.
    pub trials: Vec<BoundEvalTrial>,
    /// Excluded candidates with typed reasons.
    pub exclusions: Vec<EvalReplayExclusion>,
}

/// Run-fatal binding failures (integrity and acquisition, never per-trial).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum EvalReplayBindError {
    /// The run directory or a required member is unreadable.
    #[error("replay source {path}: {reason}")]
    Io {
        /// The failing path.
        path: PathBuf,
        /// The failure.
        reason: String,
    },
    /// `plan.json` is missing, malformed, or undigestible.
    #[error("replay source plan: {0}")]
    Plan(String),
    /// `eval.yaml` is missing, malformed, or fails validation.
    #[error("replay source config: {0}")]
    Config(String),
    /// The stored config does not normalize to the plan's config.
    #[error("replay source config no longer matches the plan")]
    ConfigMismatch,
    /// `dataset.lock.json` is required by the plan's dataset kind but absent.
    #[error("replay source is missing its dataset lock")]
    MissingLock,
    /// The stored lock fails offline validation or its digests diverge from
    /// the plan.
    #[error("replay source lock: {0}")]
    LockMismatch(String),
    /// A journal generation is corrupt.
    #[error("replay source journal: {0}")]
    Journal(String),
    /// A journal event names a trial that never started.
    #[error("replay source journal membership is inconsistent")]
    MembershipMismatch,
    /// The run's dataset kind carries no replayable environment.
    #[error(
        "replay source dataset kind {0} carries no task environment; use profile's request-only families"
    )]
    UnsupportedDatasetKind(&'static str),
    /// A filtered trial identity does not parse.
    #[error("invalid trial identity {0:?} (expected <profile>/<task>/rep-<n>/trial-<m>)")]
    InvalidTrialFilter(String),
}

/// Bind an eval run directory for replay.
pub fn bind_eval_run(request: &BindEvalRunRequest) -> Result<BoundEvalReplay, EvalReplayBindError> {
    let io = |path: &Path| {
        let path = path.to_path_buf();
        move |error: std::io::Error| EvalReplayBindError::Io {
            path,
            reason: error.to_string(),
        }
    };
    let run_dir = request
        .run_dir
        .canonicalize()
        .map_err(io(&request.run_dir))?;
    let plan = read_plan(&run_dir).map_err(|error| EvalReplayBindError::Plan(error.to_string()))?;
    let plan_digest = plan
        .digest()
        .map_err(|error| EvalReplayBindError::Plan(error.to_string()))?;
    let stored_config = read_stored_config(&run_dir)?;
    validate_config_against_plan(&plan, &stored_config)?;
    let lock = validate_lock(&run_dir, &plan)?;

    let generations = journal_paths(&run_dir).map_err(|error| {
        EvalReplayBindError::Journal(match error {
            crate::runs::scheduler::EvalRunError::Plan(message) => message,
            other => other.to_string(),
        })
    })?;
    let mut membership = TrialMembership::default();
    for generation in &generations {
        let records = read_journal(generation)
            .map_err(|error| EvalReplayBindError::Journal(error.to_string()))?;
        // Cross-file integrity: the journal's opened plan digest must name
        // the plan.json actually read — a journal from another plan is a
        // corrupt or mixed run directory, never a replay source.
        for record in &records {
            if let EvalJournalEvent::Opened {
                plan_digest: opened_digest,
                ..
            } = &record.event
                && *opened_digest != plan_digest
            {
                return Err(EvalReplayBindError::Journal(
                    "journal opened plan digest does not match plan.json".to_owned(),
                ));
            }
        }
        membership.fold(&records)?;
    }

    // An unknown `--trial` identity refuses before any candidate is
    // admitted: restoration re-acquisition and the bounded trajectory reads
    // run only for a filter that names recorded trials.
    if let Some(filter) = &request.trial_filter {
        let selected: BTreeSet<String> = membership.keys().map(ToString::to_string).collect();
        if let Some(unknown) = filter.difference(&selected).next() {
            return Err(EvalReplayBindError::InvalidTrialFilter(unknown.clone()));
        }
    }

    let selection = selection_order(&plan, &membership)?;
    let mut restored = Restoration::acquire(
        &plan,
        &stored_config,
        lock.as_ref(),
        request.repository_overrides.as_ref(),
    )?;
    let mut trials = Vec::new();
    let mut exclusions = Vec::new();
    for (key, state) in selection {
        if let Some(filter) = &request.trial_filter
            && !filter.contains(&key.to_string())
        {
            continue;
        }
        match admit_trial(&run_dir, &key, &state, &mut restored, request) {
            Ok(trial) => trials.push(trial),
            Err(reason) => exclusions.push(EvalReplayExclusion { key, reason }),
        }
    }
    Ok(BoundEvalReplay {
        run_dir,
        plan,
        plan_digest,
        trials,
        exclusions,
    })
}

/// Reads and re-validates the unconditional stored config, absolutizing the
/// dataset paths exactly as publication does (`EvalRunArtifacts::validate`):
/// the shortcut path writes run-relative references, while the plan's config
/// stores absolute paths.
///
/// The composition layer (`aiperf eval replay`) resolves its repository
/// overrides against this same validated, absolutized view — never against a
/// raw re-parse of `eval.yaml`, which would skip validation and resolve
/// relative repository paths against the process working directory.
pub fn read_stored_config(run_dir: &Path) -> Result<EvalRunConfig, EvalReplayBindError> {
    let path = run_dir.join("eval.yaml");
    let bytes = trial_worker::read_bounded(&path, 4 * 1024 * 1024)
        .map_err(|reason| EvalReplayBindError::Config(reason.to_string()))?;
    let mut config: EvalRunConfig = serde_yaml::from_slice(&bytes)
        .map_err(|error| EvalReplayBindError::Config(error.to_string()))?;
    config
        .validate()
        .map_err(|error| EvalReplayBindError::Config(error.to_string()))?;
    let absolutize = |path: &mut PathBuf| {
        if path.is_relative() {
            *path = run_dir.join(&path);
        }
    };
    match &mut config.dataset {
        DatasetConfig::Harbor {
            lock, repositories, ..
        } => {
            absolutize(lock);
            for path in repositories.values_mut() {
                absolutize(path);
            }
        }
        DatasetConfig::Openlab { overlay, .. } => absolutize(overlay),
        DatasetConfig::Local { path } => absolutize(path),
        DatasetConfig::Git { .. } | DatasetConfig::Instruction { .. } => {}
    }
    if let Some(ledger) = config
        .sandbox
        .as_mut()
        .and_then(|sandbox| sandbox.image_ledger.as_mut())
    {
        absolutize(ledger);
    }
    Ok(config)
}

/// The publication integrity check: the stored config normalizes to the plan.
fn validate_config_against_plan(
    plan: &EvalRunPlanDocument,
    config: &EvalRunConfig,
) -> Result<(), EvalReplayBindError> {
    let stored = serde_json::to_value(config)
        .map_err(|error| EvalReplayBindError::Config(error.to_string()))?;
    let planned = serde_json::to_value(&plan.config)
        .map_err(|error| EvalReplayBindError::Plan(error.to_string()))?;
    if stored != planned {
        return Err(EvalReplayBindError::ConfigMismatch);
    }
    Ok(())
}

/// Lock-carrying kinds must publish a digest-matching lock: Harbor against
/// the stored `dataset.lock.json`, Open Lab against the retained overlay's
/// recomputed suite and selection identities. Kinds without a replayable
/// environment carry no lock and refuse at restoration.
fn validate_lock(
    run_dir: &Path,
    plan: &EvalRunPlanDocument,
) -> Result<Option<ExecutableDatasetLock>, EvalReplayBindError> {
    match &plan.config.dataset {
        DatasetConfig::Harbor { .. } => {}
        DatasetConfig::Openlab { overlay, tasks } => {
            // The plan's lock and selection identities for an Open Lab run
            // are the identities `crate::execution::task::openlab::bind` computed
            // over the retained overlay at run time; recomputing them from the
            // same retained tree is the run's cross-file integrity proof. The
            // construction must stay identical to the live binding's
            // `TaskSourceIdentity`.
            let acquired = crate::execution::openlab::AcquiredOpenLabSuiteV1::from_root(overlay)
                .map_err(|error| {
                    EvalReplayBindError::LockMismatch(format!(
                        "the retained overlay failed offline validation: {error}"
                    ))
                })?;
            let overlay_identity = format!(
                "{:x}",
                Sha256::digest(acquired.source_digest().as_str().as_bytes())
            );
            if overlay_identity != plan.lock_sha256 {
                return Err(EvalReplayBindError::LockMismatch(
                    "the retained overlay's digest diverges from the plan".to_owned(),
                ));
            }
            let selection_identity = format!(
                "{:x}",
                Sha256::digest(
                    serde_json::to_vec(&("aiperf.openlab.selection/1", &overlay_identity, tasks))
                        .map_err(|error| EvalReplayBindError::Plan(error.to_string()))?,
                )
            );
            if selection_identity != plan.selection_sha256 {
                return Err(EvalReplayBindError::LockMismatch(
                    "the retained overlay's selection digest diverges from the plan".to_owned(),
                ));
            }
            return Ok(None);
        }
        DatasetConfig::Instruction { .. }
        | DatasetConfig::Local { .. }
        | DatasetConfig::Git { .. } => return Ok(None),
    }
    let path = run_dir.join("dataset.lock.json");
    let bytes = trial_worker::read_bounded(&path, u64::MAX)
        .map_err(|_| EvalReplayBindError::MissingLock)?;
    let lock = ExecutableDatasetLock::from_json_bytes(&bytes)
        .map_err(|error| EvalReplayBindError::LockMismatch(error.to_string()))?;
    if lock.digest_sha256() != plan.lock_sha256 {
        return Err(EvalReplayBindError::LockMismatch(
            "the stored lock's digest diverges from the plan".to_owned(),
        ));
    }
    let selection = match &lock {
        ExecutableDatasetLock::V1(lock) => {
            let DatasetConfig::Harbor {
                tasks: names,
                selected_ordinals,
                ..
            } = &plan.config.dataset
            else {
                return Err(EvalReplayBindError::LockMismatch(
                    "expected Harbor selection".into(),
                ));
            };
            let selection = match selected_ordinals {
                Some(ordinals) => lock.select_ordinals(names, ordinals, None),
                None => lock.select(names, None),
            }
            .map_err(|error| EvalReplayBindError::LockMismatch(error.to_string()))?;
            let mut planned_ordinals = plan
                .tasks
                .iter()
                .map(|task| task.ordinal)
                .collect::<Vec<_>>();
            planned_ordinals.sort_unstable();
            if planned_ordinals.as_slice() != selection.ordinals()
                || plan.tasks.iter().any(|task| {
                    lock.members()
                        .get(task.ordinal as usize)
                        .is_none_or(|member| member.name != task.name)
                })
            {
                return Err(EvalReplayBindError::LockMismatch(
                    "planned members diverge from the exact selection".into(),
                ));
            }
            selection.digest_sha256().to_owned()
        }
        ExecutableDatasetLock::V2(lock) => {
            if plan.tasks.len() != lock.acquired().len()
                || plan
                    .tasks
                    .iter()
                    .zip(lock.acquired())
                    .any(|(task, member)| {
                        task.ordinal != member.ordinal || task.name != member.name
                    })
            {
                return Err(EvalReplayBindError::LockMismatch(
                    "planned members diverge from the exact acquired selection".into(),
                ));
            }
            lock.selection().digest_sha256().to_owned()
        }
    };
    if selection != plan.selection_sha256 {
        return Err(EvalReplayBindError::LockMismatch(
            "the stored lock's selection digest diverges from the plan".to_owned(),
        ));
    }
    Ok(Some(lock))
}

/// Per-key fold across journal generations.
#[derive(Clone, Default)]
struct TrialFold {
    seal: Option<String>,
    finished: bool,
    verify_pending: bool,
}

/// Journal-sealed trial membership.
#[derive(Default)]
struct TrialMembership {
    order: Vec<TrialKey>,
    states: BTreeMap<TrialKey, TrialFold>,
}

impl TrialMembership {
    fn keys(&self) -> impl Iterator<Item = &TrialKey> {
        self.states.keys()
    }

    fn fold(
        &mut self,
        records: &[crate::runs::journal::EvalJournalRecord],
    ) -> Result<(), EvalReplayBindError> {
        for record in records {
            match &record.event {
                EvalJournalEvent::Opened { .. } | EvalJournalEvent::Closed { .. } => {}
                EvalJournalEvent::TrialStarted { key, verify_only } => {
                    let state = self.states.entry(key.clone()).or_insert_with(|| {
                        self.order.push(key.clone());
                        TrialFold::default()
                    });
                    if *verify_only {
                        state.verify_pending = true;
                    } else {
                        // A fresh full execution supersedes an interrupted
                        // earlier start for the same key.
                        *state = TrialFold::default();
                    }
                }
                EvalJournalEvent::AgentStageSealed {
                    key,
                    trajectory_sha256,
                } => {
                    let state = self
                        .states
                        .get_mut(key)
                        .ok_or(EvalReplayBindError::MembershipMismatch)?;
                    state.seal = Some(trajectory_sha256.clone());
                }
                EvalJournalEvent::TrialFinished {
                    key,
                    trajectory_sha256,
                    ..
                } => {
                    let state = self
                        .states
                        .get_mut(key)
                        .ok_or(EvalReplayBindError::MembershipMismatch)?;
                    state.finished = true;
                    state.verify_pending = false;
                    if let Some(digest) = trajectory_sha256 {
                        state.seal = Some(digest.clone());
                    }
                }
                EvalJournalEvent::StepAgentRecorded { step, .. } => {
                    if !self.states.contains_key(&step.attempt) {
                        return Err(EvalReplayBindError::MembershipMismatch);
                    }
                }
                EvalJournalEvent::StepSealed { seal } => {
                    if !self.states.contains_key(&seal.step.attempt) {
                        return Err(EvalReplayBindError::MembershipMismatch);
                    }
                }
                EvalJournalEvent::StepClosed { closure } => {
                    if !self.states.contains_key(&closure.step.attempt) {
                        return Err(EvalReplayBindError::MembershipMismatch);
                    }
                }
                EvalJournalEvent::TrialRetry { .. } | EvalJournalEvent::ProfileAborted { .. } => {}
            }
        }
        Ok(())
    }
}

/// Candidates in source order: the seeded repetition order, then trial ordinal.
///
/// A journaled trial whose repetition the plan does not name is a journal
/// membership mismatch — the journal and plan belong to different runs — and
/// refuses before any trial read.
fn selection_order(
    plan: &EvalRunPlanDocument,
    membership: &TrialMembership,
) -> Result<Vec<(TrialKey, TrialFold)>, EvalReplayBindError> {
    let run = plan.config.run_or_default();
    let tasks: Vec<_> = plan
        .tasks
        .iter()
        .map(|task| (task.ordinal, task.name.clone()))
        .collect();
    let profiles: Vec<String> = plan.config.endpoint_profiles.keys().cloned().collect();
    let order = repetition_order(&tasks, &profiles, run.repetitions, run.seed)
        .map_err(EvalReplayBindError::Plan)?;
    let rank: BTreeMap<_, usize> = order
        .iter()
        .enumerate()
        .map(|(rank, trial)| (trial.clone(), rank))
        .collect();
    let mut candidates = Vec::with_capacity(membership.states.len());
    for (key, state) in &membership.states {
        let Some(trial_rank) = rank.get(&key.repetition).copied() else {
            return Err(EvalReplayBindError::MembershipMismatch);
        };
        candidates.push((trial_rank, key.clone(), state.clone()));
    }
    candidates.sort_by(|(left_rank, left, _), (right_rank, right, _)| {
        left_rank
            .cmp(right_rank)
            .then(left.trial_index.cmp(&right.trial_index))
            // Distinct keys never reach the tiebreak; it keeps the order
            // total without a per-comparison allocation.
            .then_with(|| left.cmp(right))
    });
    Ok(candidates
        .into_iter()
        .map(|(_, key, state)| (key, state))
        .collect())
}

/// Admits one candidate, or records its typed exclusion reason.
fn admit_trial(
    run_dir: &Path,
    key: &TrialKey,
    state: &TrialFold,
    restored: &mut Restoration,
    request: &BindEvalRunRequest,
) -> Result<BoundEvalTrial, EvalReplayExclusionReason> {
    let Some(seal) = &state.seal else {
        return Err(EvalReplayExclusionReason::Unsealed);
    };
    let run_relative_dir = key.directory().as_str().to_owned();
    let trial_dir = run_dir.join(&run_relative_dir);
    let trajectory = scan_trajectory(&trial_dir.join("trajectory.jsonl"), seal)?;
    let document = trial_worker::read_trial_document(&trial_dir)
        .map_err(|_| EvalReplayExclusionReason::TrajectoryRefused("trial_record_unreadable"))?;
    let recorded_image = document
        .image_id
        .clone()
        .ok_or(EvalReplayExclusionReason::MissingImageIdentity)?;
    if trajectory.has_child_sessions {
        return Err(EvalReplayExclusionReason::SubagentSessionsUnsupported);
    }
    let mut environment = restored
        .environment_for(&key.repetition)
        .map_err(EvalReplayExclusionReason::RestorationUnavailable)?;
    if environment.workdir.is_empty() {
        let workdir = document.effective_workdir.as_deref().filter(|workdir| workdir.starts_with('/')
        && !workdir.contains('\0') && !workdir.split('/').any(|part| part == "." || part == ".."))
        .ok_or_else(|| EvalReplayExclusionReason::RestorationUnavailable("the recorded image-default workdir is unavailable; replay never resolves today's image selector".to_owned()))?;
        environment.workdir = workdir.to_owned();
    }
    let executed_image = request
        .image_override
        .clone()
        .unwrap_or_else(|| recorded_image.clone());
    Ok(BoundEvalTrial {
        key: key.clone(),
        run_relative_dir,
        trajectory_sha256: seal.clone(),
        recorded_image,
        executed_image,
        verify_incomplete: !state.finished || state.verify_pending,
        environment,
    })
}

/// Structural trajectory admission facts.
struct TrajectoryScan {
    has_child_sessions: bool,
}

/// Reads, digest-verifies and structurally admits one sealed trajectory.
fn scan_trajectory(path: &Path, seal: &str) -> Result<TrajectoryScan, EvalReplayExclusionReason> {
    let bytes = trial_worker::read_bounded(path, MAX_TRAJECTORY_LOG_BYTES)
        .map_err(|_| EvalReplayExclusionReason::TrajectoryRefused("unreadable"))?;
    let digest = format!("{:x}", Sha256::digest(&bytes));
    if digest != seal {
        return Err(EvalReplayExclusionReason::TrajectoryRefused(
            "seal_digest_mismatch",
        ));
    }
    let mut model_calls = 0_u64;
    let mut terminal = false;
    let mut has_child_sessions = false;
    for (expected_seq, line) in bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .enumerate()
    {
        if terminal {
            return Err(EvalReplayExclusionReason::TrajectoryRefused(
                "trailing_record_after_stop",
            ));
        }
        let record: TrajectoryRecord = serde_json::from_slice(line)
            .map_err(|_| EvalReplayExclusionReason::TrajectoryRefused("noncanonical_record"))?;
        if record.seq != expected_seq as u64 {
            return Err(EvalReplayExclusionReason::TrajectoryRefused("sequence_gap"));
        }
        if record.persistence.is_some() {
            return Err(EvalReplayExclusionReason::TrajectoryRefused(
                "env_sourced_redacted",
            ));
        }
        // A redacted export's elided payloads can never reconstruct the
        // recorded conversation; refuse through the record's one blob walk.
        if record
            .blobs()
            .iter()
            .any(|blob| matches!(blob.reference(), BlobRef::Elided { .. }))
        {
            return Err(EvalReplayExclusionReason::TrajectoryRefused("elided_blob"));
        }
        match &record.event {
            TrajectoryEvent::ModelCallPlanned(_) => model_calls += 1,
            TrajectoryEvent::ChildStarted(_) => has_child_sessions = true,
            TrajectoryEvent::Stopped(_) if record.path == AgentPath::root() => terminal = true,
            _ => {}
        }
    }
    if model_calls == 0 {
        return Err(EvalReplayExclusionReason::TrajectoryRefused(
            "no_model_calls",
        ));
    }
    if !terminal {
        return Err(EvalReplayExclusionReason::TrajectoryRefused("unterminated"));
    }
    Ok(TrajectoryScan { has_child_sessions })
}

/// Digest-verified task-package restoration, one acquisition per task.
enum Restoration {
    Harbor(Box<HarborRestoration>),
    Hub(Box<HubRestoration>),
    Openlab {
        tasks: BTreeMap<String, BoundHarborTask>,
        /// The stored config's declared per-command deadline (ns), when set.
        command_timeout_ns: Option<u64>,
    },
}

/// The Harbor restoration payload: boxed so the enum stays small beside the
/// Openlab arm.
struct HarborRestoration {
    lock: HarborDatasetLockV1,
    selection: HarborDatasetSelection,
    repositories: BTreeMap<String, PathBuf>,
    planned: BTreeMap<String, PlannedTask>,
    restored: BTreeMap<u32, RestoredTaskEnvironment>,
    /// The stored config's declared per-command deadline (ns), when set.
    command_timeout_ns: Option<u64>,
}

struct HubRestoration {
    lock: crate::model::wire::dataset::DatasetLockV2,
    repositories: BTreeMap<String, PathBuf>,
    planned: BTreeMap<String, PlannedTask>,
    restored: BTreeMap<u32, RestoredTaskEnvironment>,
    limits: crate::model::wire::import::HarborDatasetSourceLimits,
    command_timeout_ns: Option<u64>,
}

impl Restoration {
    fn acquire(
        plan: &EvalRunPlanDocument,
        config: &EvalRunConfig,
        lock: Option<&ExecutableDatasetLock>,
        repository_overrides: Option<&BTreeMap<String, PathBuf>>,
    ) -> Result<Self, EvalReplayBindError> {
        let paths = PlannedTask::paths(&plan.tasks);
        if paths.len() != plan.tasks.len() {
            return Err(EvalReplayBindError::Plan(
                "plan repeats an original member ordinal".into(),
            ));
        }
        let planned: BTreeMap<String, PlannedTask> = plan
            .tasks
            .iter()
            .map(|task| (paths[&task.ordinal].clone(), task.clone()))
            .collect();
        // The recorded run's declared per-command deadline, converted exactly
        // as the live run's spec resolution converts it; the task family's
        // immutable ceiling narrows it at restoration.
        let command_timeout_ns = config
            .agent
            .limits
            .command_timeout_seconds
            .map(|seconds| ((seconds * 1e9) as u64).max(1));
        match &config.dataset {
            DatasetConfig::Harbor {
                repositories,
                tasks: names,
                selected_ordinals,
                max_source_bytes,
                max_source_entries,
                ..
            } => {
                let lock = lock.ok_or(EvalReplayBindError::MissingLock)?.clone();
                // Overrides resolve ahead of the stored mappings per locked
                // URL; a stored mapping without an override is retained.
                let repositories = match repository_overrides {
                    Some(overrides) => {
                        let mut merged = repositories.clone();
                        merged.extend(
                            overrides
                                .iter()
                                .map(|(url, path)| (url.clone(), path.clone())),
                        );
                        merged
                    }
                    None => repositories.clone(),
                };
                let lock = match lock {
                    ExecutableDatasetLock::V1(lock) => lock,
                    ExecutableDatasetLock::V2(lock) => {
                        return Ok(Self::Hub(Box::new(HubRestoration {
                            lock,
                            repositories,
                            planned,
                            restored: BTreeMap::new(),
                            limits: crate::model::wire::import::HarborDatasetSourceLimits {
                                bytes: *max_source_bytes,
                                entries: *max_source_entries,
                            },
                            command_timeout_ns,
                        })));
                    }
                };
                let selection = match selected_ordinals {
                    Some(ordinals) => lock.select_ordinals(names, ordinals, None),
                    None => lock.select(names, None),
                }
                .map_err(|error| EvalReplayBindError::LockMismatch(error.to_string()))?;
                Ok(Self::Harbor(Box::new(HarborRestoration {
                    lock,
                    selection,
                    repositories,
                    planned,
                    restored: BTreeMap::new(),
                    command_timeout_ns,
                })))
            }
            DatasetConfig::Openlab { .. } => {
                let bound = crate::execution::task::openlab::bind(config, Path::new("/"))
                    .map_err(|error| EvalReplayBindError::Plan(error.to_string()))?;
                let mut tasks = BTreeMap::new();
                for task in bound.tasks {
                    let id = paths.get(&task.manifest.ordinal).ok_or_else(|| {
                        EvalReplayBindError::Plan(
                            "bound Open Lab ordinal is not in the plan".into(),
                        )
                    })?;
                    let planned_task = planned.get(id).ok_or_else(|| {
                        EvalReplayBindError::Plan(format!(
                            "bound openlab task {:?} is not in the plan",
                            task.manifest.name
                        ))
                    })?;
                    verify_restored_identity(planned_task, &task)
                        .map_err(EvalReplayBindError::Plan)?;
                    tasks.insert(id.clone(), task);
                }
                Ok(Self::Openlab {
                    tasks,
                    command_timeout_ns,
                })
            }
            DatasetConfig::Instruction { .. } => {
                Err(EvalReplayBindError::UnsupportedDatasetKind("instruction"))
            }
            DatasetConfig::Local { .. } | DatasetConfig::Git { .. } => Err(
                EvalReplayBindError::UnsupportedDatasetKind("single-task (local/git)"),
            ),
        }
    }

    fn environment_for(
        &mut self,
        trial: &crate::model::wire::trial::identity::RepetitionKey,
    ) -> Result<RestoredTaskEnvironment, String> {
        let task_id = &trial.task_id;
        match self {
            Self::Harbor(harbor) => {
                let HarborRestoration {
                    lock,
                    selection,
                    repositories,
                    planned,
                    restored,
                    command_timeout_ns,
                } = harbor.as_mut();
                let planned_task = planned
                    .get(task_id)
                    .ok_or_else(|| format!("task {task_id:?} is not in the plan"))?;
                let ordinal = planned_task.ordinal;
                if let Some(environment) = restored.get(&ordinal) {
                    return Ok(environment.clone());
                }
                let member = lock
                    .members()
                    .iter()
                    .find(|member| member.ordinal == ordinal && member.name == planned_task.name)
                    .ok_or_else(|| format!("task {task_id:?} is not in the dataset lock"))?;
                let registry_member = lock
                    .metadata()
                    .members()
                    .iter()
                    .find(|registry| registry.ordinal() == member.ordinal)
                    .ok_or_else(|| {
                        format!("task {task_id:?} is not in the lock's registry metadata")
                    })?;
                let repository = repositories.get(registry_member.git_url()).ok_or_else(|| {
                    format!(
                        "locked repository for task {task_id:?} is not mapped; replay never fetches"
                    )
                })?;
                let source = HarborSource::pinned_git(
                    repository.to_string_lossy(),
                    registry_member.git_commit_id(),
                    format!("{}/task.toml", registry_member.path()),
                )
                .map_err(|error| error.to_string())?;
                let acquirer = crate::source::import::NativeSourceAcquirer;
                let acquired = acquirer
                    .acquire_artifact(&source)
                    .map_err(|error| error.to_string())?;
                // The subset re-acquisition must prove what the lock's whole
                // reacquire proves: the member's content identities still
                // match the lock.
                let harbor_sha256 = acquired
                    .harbor_sha256()
                    .map_err(|error| error.to_string())?;
                if harbor_sha256 != member.harbor_sha256 {
                    return Err(format!(
                        "re-acquired task {task_id:?} diverges from the dataset lock"
                    ));
                }
                let default_task_name = registry_member.default_task_name();
                let imported = crate::source::import::HarborImporter::import_acquired(
                    &source,
                    acquired,
                    Some(&default_task_name),
                )
                .map_err(|error| error.to_string())?;
                if imported.report.source_digest != member.source_digest
                    || imported.report.normalized_digest != member.normalized_package_digest
                {
                    return Err(format!(
                        "re-acquired task {task_id:?} diverges from the dataset lock"
                    ));
                }
                let task = BoundHarborTask::bind(&imported, lock, selection, member.ordinal)
                    .map_err(|error| error.to_string())?;
                verify_restored_identity(planned_task, &task)?;
                let environment = harbor_environment(&task, None, *command_timeout_ns);
                restored.insert(ordinal, environment.clone());
                Ok(environment)
            }
            Self::Hub(hub) => {
                let planned = hub
                    .planned
                    .get(task_id)
                    .ok_or_else(|| format!("task {task_id:?} is not in the plan"))?;
                let ordinal = planned.ordinal;
                if let Some(environment) = hub.restored.get(&ordinal) {
                    return Ok(environment.clone());
                }
                let task = restore_hub_member(
                    &hub.lock,
                    &hub.repositories,
                    hub.limits,
                    &planned.name,
                    ordinal,
                )?;
                verify_restored_identity(planned, &task)?;
                let environment = harbor_environment(&task, None, hub.command_timeout_ns);
                hub.restored.insert(ordinal, environment.clone());
                Ok(environment)
            }
            Self::Openlab {
                tasks,
                command_timeout_ns,
            } => {
                let task = tasks
                    .get(task_id)
                    .ok_or_else(|| format!("task {task_id:?} is not bound"))?;
                // The recorded trial ran image-native: the live Open Lab
                // binding stages no workspace tree, so replay restores none.
                Ok(harbor_environment(task, None, *command_timeout_ns))
            }
        }
    }
}

/// Reopens one acquired Hub member without mutable lookup or network access.
fn restore_hub_member(
    lock: &crate::model::wire::dataset::DatasetLockV2,
    repositories: &BTreeMap<String, PathBuf>,
    limits: crate::model::wire::import::HarborDatasetSourceLimits,
    task_id: &str,
    ordinal: u32,
) -> Result<BoundHarborTask, String> {
    #[cfg(not(unix))]
    {
        let _ = (lock, repositories, limits, task_id, ordinal);
        Err("Hub source restoration requires Unix source custody".to_owned())
    }
    #[cfg(unix)]
    {
        let receipt = lock
            .acquired()
            .iter()
            .find(|member| member.name == task_id && member.ordinal == ordinal)
            .ok_or_else(|| format!("task {task_id:?} is not acquired in the dataset lock"))?;
        let selection = lock
            .release()
            .select_ordinals(&[receipt.ordinal], None)
            .map_err(|error| error.to_string())?;
        let mut configuration = crate::source::hub::config::HubConfig::anonymous()
            .map_err(|error| error.to_string())?;
        if let crate::model::wire::dataset::DatasetProvenance::Package { service, .. } =
            lock.release().provenance()
        {
            configuration.packages = crate::source::hub::config::Service::new(
                service,
                configuration.packages.publishable_key.clone(),
            )
            .map_err(|error| error.to_string())?;
        }
        let hub =
            crate::source::hub::HubClient::new(configuration).map_err(|error| error.to_string())?;
        let mut options =
            crate::source::cache::CacheOptions::from_env().map_err(|error| error.to_string())?;
        options.offline = true;
        options.allow_full_tree = true;
        let overrides = repositories
            .iter()
            .map(|(url, path)| {
                path.to_str()
                    .map(|path| (url.clone(), path.to_owned()))
                    .ok_or_else(|| "repository override path is not UTF-8".to_owned())
            })
            .collect::<Result<std::collections::HashMap<_, _>, _>>()?;
        let selected_lock = crate::model::wire::dataset::DatasetLockV2::new(
            lock.release().clone(),
            selection,
            vec![receipt.clone()],
        )
        .map_err(|error| error.to_string())?;
        let prepared = crate::source::selected::reacquire(
            &hub,
            &selected_lock,
            &options,
            limits,
            &overrides,
            None,
        )
        .map_err(|error| {
            format!("re-acquired task {task_id:?} diverges from the dataset lock: {error}")
        })?;
        if prepared.lock.member(receipt.ordinal) != Some(receipt) {
            return Err(format!(
                "re-acquired task {task_id:?} diverges from the dataset lock"
            ));
        }
        let imported = prepared
            .tasks
            .first()
            .ok_or_else(|| "acquired task is missing".to_owned())?;
        BoundHarborTask::bind_v2(imported, lock, receipt.ordinal).map_err(|error| error.to_string())
    }
}

/// Verifies a restored manifest against the plan's member identities.
fn verify_restored_identity(planned: &PlannedTask, task: &BoundHarborTask) -> Result<(), String> {
    if task.manifest.ordinal != planned.ordinal
        || task.manifest.name != planned.name
        || task.manifest.harbor_sha256 != planned.harbor_sha256
        || task.manifest.source_digest.as_str() != planned.source_digest
        || task.manifest.normalized_package_digest.as_str() != planned.normalized_package_digest
    {
        return Err(format!(
            "restored task {:?} no longer matches the plan's identities",
            planned.name
        ));
    }
    Ok(())
}

/// Projects a bound task's authored environment for replay restoration.
///
/// The per-command deadline is the recorded run's resolved value: the stored
/// config's declared deadline (the agent presets' declared default when the
/// config declares none), narrowed by the task family's immutable ceiling
/// exactly as the live run's `OpenlabControls::apply` narrows the resolved
/// spec limit.
fn harbor_environment(
    task: &BoundHarborTask,
    workspace_source: Option<PathBuf>,
    configured_command_timeout_ns: Option<u64>,
) -> RestoredTaskEnvironment {
    let manifest = &task.manifest;
    RestoredTaskEnvironment {
        workdir: manifest.workdir.clone(),
        user: manifest.user.clone(),
        environment: manifest.environment.clone(),
        cpus: manifest.resources.as_ref().and_then(|r| r.cpus()),
        memory_mb: manifest.resources.as_ref().and_then(|r| r.memory_mb()),
        network: manifest.agent_network,
        workspace_source,
        // Live agent execution runs commands through `/bin/sh -lc` (the
        // guarded Docker exec recipe in `aiperf-eval-docker`'s
        // `docker_command_timeout` refuses any other interpreter), so
        // restoration pins exactly that interpreter; replaying through a
        // different shell would diverge from the recorded run and fail on
        // images without bash.
        interpreter: vec!["/bin/sh".to_owned(), "-lc".to_owned()],
        command_timeout_ns: match (configured_command_timeout_ns, task.openlab_controls) {
            (Some(configured), Some(controls)) => configured.min(controls.command_timeout_ns),
            (Some(configured), None) => configured,
            (None, Some(controls)) => controls
                .command_timeout_ns
                .min(PRESET_DEFAULT_COMMAND_TIMEOUT_NS),
            (None, None) => PRESET_DEFAULT_COMMAND_TIMEOUT_NS,
        },
    }
}

#[cfg(test)]
mod tests;
