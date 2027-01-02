// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The suite's trial worker: one execution of one [`TrialKey`] through
//! the trial lifecycle ([`crate::runs::trial::`]) on worker-local services, and
//! the `aiperf.eval.trial/1` records it persists.
//!
//! **Durability order.** A full execution writes, in this
//! order: the trajectory (by the session runner), `records.jsonl` from the
//! finished request plane, `raw.jsonl` when `capture.raw` is enabled (the
//! client raw-capture lane, published atomically; a fault there is labelled
//! `partial` on the trial document and never fails the trial),
//! `patch.diff` when frozen, and `trial.json` (the
//! agent-stage record) — all create-new, no-follow, fsynced — **before**
//! Verify runs; then the verification under `verify-0/`. The scheduler
//! journals `TrialFinished` only after the worker reports, so a trial
//! the journal calls finished always has its records on disk, and a crash
//! during Verify leaves `trial.json` + `patch.diff`, from which resume
//! reruns Verify only. A verify-only execution (retry, resume, regrade)
//! writes `verify-<n>/` beside the original.
//!
//! **Classification.** The worker maps the lifecycle's [`VerifyRecord`]
//! through the shared [`classify_execution`] kernel. A
//! verification that produced a reward (a verified run, or the 0 a patch the
//! verifier never saw scores) is sealed as a single-blob store in its
//! `verify-<n>/` directory, so `VerificationOutcome::Verified` carries a
//! resolvable [`BlobRef`].

mod outcome;
mod provider_archive;

use self::outcome::NativeOutcomeAxes;
use crate::model::core::TRIAL_SCHEMA;
use crate::model::core::outcome::{TrialComparability, TrialFidelity, TrialScoreState};
use std::collections::BTreeMap;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use crate::model::report::classification::TrialClassification;
#[cfg(test)]
use crate::model::report::vocabulary::Authority;
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::dispatch::identity::{IdentityMint, IdentityScope, absolute_lane};
use aiperf_core::endpoints::profile_validation::PreparedEndpointProfile;
#[cfg(test)]
use aiperf_core::model::agent::limits::AgentCounters;
#[cfg(test)]
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::stop::AgentStopReason;
#[cfg(test)]
use aiperf_core::model::agent::stop::ChildFault;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::agent::trajectory::BlobRef;
#[cfg(test)]
use aiperf_core::model::agent::trajectory::TrajectoryRef;
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
#[cfg(not(unix))]
use aiperf_engine::kernel::agent::trajectory::seal_single_blob_store;
use aiperf_results::playback::bundle::{
    PlaybackArtifactFailure, PlaybackOutcomeAxes, VerifierDetail,
};
use aiperf_results::records::writers::OutputsWallClock;
use aiperf_workloads::agent::api::environment::EnvLabel;
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use aiperf_workloads::agent::cancel::SessionCancel;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use {
    aiperf_engine::phase::agent::plane::TrialRequestPlane,
    aiperf_engine::phase::agent::session_runner::AgentSessionRequest,
    aiperf_engine::phase::agent::session_runner::AgentSessionRunner,
    aiperf_engine::phase::agent::session_runner::AgentTask,
};
use {
    aiperf_engine::phase::agent::playback::NativePlaybackCapture,
    aiperf_engine::phase::agent::playback::capture_native_playback,
};

use super::worker::{
    EvalRunWorker, EvalRunWorkerFactory, TrialMode, TrialReport, TrialWork, WorkerEvents,
};
use crate::execution::task::harbor::BoundHarborTask;
use crate::execution::task::policy::attempt_networks;
use crate::execution::task_runtime::TaskMechanismSource;
use crate::model::wire::policy::VerifyMode;
use crate::model::wire::task::runtime::TrialKeyExecution;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::RunRelativePath;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::record::OrdinaryAgentFailure;
use crate::model::wire::trial::record::OrdinaryAgentFailureKind;
use crate::model::wire::trial::record::StageFailure;
use crate::model::wire::trial::record::VerifyRecord;
use crate::model::wire::trial::record::agent::AgentOutcomeDocument;
use crate::model::wire::trial::record::classification::{
    classify_execution, classify_program_execution,
};
use crate::model::wire::trial::stage::TrialStage;
use crate::runs::scheduler::run_config::{EvalRunConfig, SandboxConfig};
use crate::runs::trial::{
    AgentStage, FrozenPatch, TrialPlan, TrialRecord, TrialServices, VerifyOnlyInputs,
    run_agent_stage, run_verify_only, run_verify_stage,
};
use aiperf_core::fsio::artifact_file::open_no_follow;

/// The agent-stage record's file name.
pub const TRIAL_RECORD: &str = "trial.json";
/// The verification record's file name inside `verify-<n>/`.
pub const VERIFICATION_RECORD: &str = "verification.json";
/// The bound on reading a `trial.json` back.
pub(crate) const MAX_TRIAL_RECORD_BYTES: u64 = 1024 * 1024;
/// The bound on one standard record row read back during assembly.
pub(crate) const MAX_RECORD_ROW_BYTES: usize = 16 * 1024 * 1024;

/// An external provider agent's terminal in the trial document. Its model
/// calls never pass through AIPerf, so there is no trajectory, record count
/// or token source; only the terminal and the retained transcript path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalAgentDocument {
    /// How the installed CLI's one exec ended.
    pub termination: crate::model::wire::external_agent::ExternalTermination,
    /// The command's merged output size before truncation.
    pub output_bytes: u64,
    /// The retained transcript path under the trial (`agent/stdout.txt`),
    /// or `"empty"` when the command produced no output.
    pub output: String,
}

/// The frozen patch's persisted identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PatchDocument {
    /// The patch file, relative to the trial directory.
    pub path: String,
    /// Its size.
    pub bytes: u64,
    /// Its lowercase hex SHA-256.
    pub sha256: String,
    /// Whether the patch exceeded the 4 MiB anomaly horizon. A
    /// loud label only: the patch was frozen and verified like any other
    /// (Harbor has no patch cap). Defaults to false when absent.
    #[serde(default)]
    pub oversized: bool,
}

/// `trial.json`: the agent-stage record, written before Verify (Sensitive).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrialDocument {
    /// Selected grading inputs; absence does not imply live-state custody.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification_authority: Option<crate::model::core::verification::VerificationAuthority>,
    /// Always [`TRIAL_SCHEMA`].
    pub schema: String,
    /// The trial.
    pub key: TrialKey,
    /// The pinned task image both containers ran.
    pub image_id: Option<String>,
    /// The emulation the daemon ran the provisioned task image under, observed
    /// at provision; absent for a native relation and on documents written
    /// before the observation was recorded. The plan's environment disclosure
    /// carries the suite-start observation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_emulation: Option<crate::execution::task::image::ImageEmulation>,
    /// The task work tree's HEAD commit at provision (provenance).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_commit: Option<String>,
    /// The provisioned work tree's Git tree ID the frozen patch is relative
    /// to. Absent on a document written before the provision-time
    /// baseline, whose patch is relative to `base_commit` and is never
    /// re-verified under the baseline apply semantics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_tree: Option<String>,
    /// The agent outcome, when the agent ran.
    pub agent: Option<AgentOutcomeDocument>,
    /// The external provider agent's terminal and retained transcript path,
    /// present exactly when the trial ran an installed third-party CLI
    /// (`agent.provider`). Its `model_metrics` and counters stay absent
    /// (never zeros): the CLI's model calls never pass through AIPerf.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_agent: Option<ExternalAgentDocument>,
    /// Recorded provider installation, including failures before agent execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_setup: Option<crate::execution::environment::provider_setup::ProviderSetupRecord>,
    /// The frozen patch, when the freeze ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch: Option<PatchDocument>,
    /// Recorded native metrics provenance. Artifacts without it, or scripted
    /// artifacts, are unrecorded, never silently assigned a token source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_source: Option<String>,
    /// The run clock's identity and UTC anchor, captured once per
    /// worker clock incarnation at worker open. Absent on documents written
    /// before clock persistence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clock: Option<crate::model::wire::trial::clock::TrialClock>,
    /// The native client raw-capture lane's label: present exactly
    /// when `capture.raw` was enabled for the trial, and binding the
    /// published `raw.jsonl`'s digest, row count and status. A `partial`
    /// status never voids the score (the lane sits off the request route).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_capture: Option<crate::capture::raw_capture::ClientCaptureLabel>,
    /// The task's exact bound workdir; an image-default replay restores this
    /// recorded directory, never a later resolved default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_workdir: Option<String>,
    /// The independent verifier image pinned before the agent stage sealed:
    /// a verify-only retry's authority pin (a later rebind resolving another
    /// verifier image refuses). Absent for inherited shared verification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_verifier_image_id: Option<String>,
    /// The verifier image the grader actually opened; absent until a fresh
    /// verifier ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_image_id: Option<String>,
    /// Original agent-stage capture identity, including valid empty captures.
    /// A verify-only retry authenticates the private bytes against this seal;
    /// absence is unrecorded or uncaptured, never proof of an empty capture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<crate::model::wire::artifact_capture::ArtifactCaptureSeal>,
}

impl TrialDocument {
    /// Whether an explicit regrade can replay the original declared artifacts.
    /// This does not make shared-state transient retries independently replayable.
    pub(crate) fn has_artifact_regrade_inputs(&self) -> bool {
        self.image_id.is_some()
            && self.verification_authority
                == Some(crate::model::core::verification::VerificationAuthority::LiveEnvironment)
            && self.patch.is_none()
            && self.artifacts.is_some()
    }

    /// Whether retained inputs can be independently verified. The worker still
    /// validates every retained payload and pin before executing the verifier.
    pub(crate) fn has_replayable_inputs(&self, verify: VerifyMode) -> bool {
        use crate::model::core::verification::VerificationAuthority;
        if self.image_id.is_none() {
            return false;
        }
        match self.verification_authority {
            Some(VerificationAuthority::LiveEnvironment) => false,
            Some(VerificationAuthority::DeclaredArtifacts) => {
                self.selected_verifier_image_id.is_some()
                    && self.patch.is_none()
                    && self.artifacts.is_some()
            }
            Some(VerificationAuthority::FrozenPatch) | None => {
                verify == VerifyMode::Fresh && self.patch.is_some() && self.base_tree.is_some()
            }
        }
    }
}

/// The workdir the trial's evidence records. An authored or operator
/// workdir is already bound in the manifest. An unauthored one was deferred
/// past planning (Harbor's container-start rule): the provision observed it
/// from the exact pinned image and the record carries that observation, so
/// the document reuses it. The image ID is immutable, so re-inspecting it at
/// record time can never refine the value — only lose it when the daemon
/// answers too slowly. Re-observation remains only as the fallback for a
/// record that pinned an image without retaining the observation, so an
/// image-default replay still restores the directory the trial actually
/// used. Absent when a deferred trial failed before pinning an image, or
/// when the pinned image can no longer be inspected.
fn document_workdir(
    task: &BoundHarborTask,
    record: Option<&TrialRecord>,
    image_runtime: Option<&dyn crate::execution::contracts::execution::DockerRuntime>,
) -> Option<String> {
    if !task.image_workdir_pending {
        return Some(task.manifest.workdir.clone());
    }
    let record = record?;
    if let Some(workdir) = &record.effective_workdir {
        return Some(workdir.clone());
    }
    let image_id = record.image_id.as_deref()?;
    match crate::execution::task::image::workdir::resolve_deferred(task, image_runtime, image_id) {
        Ok(workdir) => Some(workdir),
        Err(error) => {
            tracing::warn!(
                task = task.manifest.name.as_str(),
                %error,
                "the trial's deferred image workdir could not be re-observed for its record"
            );
            None
        }
    }
}

/// `verify-<n>/verification.json`: one execution's terminal record.
#[derive(Clone, Debug, Serialize)]
pub struct VerificationDocument<'a> {
    /// Independent optional playback artifact outcome, never score authority.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub playback: Option<&'static str>,
    /// Actual grading inputs; no implicit authority for records without them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verification_authority: Option<crate::model::core::verification::VerificationAuthority>,
    /// Always [`TRIAL_SCHEMA`].
    pub schema: &'static str,
    /// The trial.
    pub key: &'a TrialKey,
    /// The verification generation (`0` for the full execution).
    pub generation: u32,
    /// The lifecycle's verification terminal.
    pub verification: &'a VerifyRecord,
    /// Separately sealed strategy result; the final verifier stays unchanged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub program: Option<&'a crate::model::wire::step::result::ProgramAggregate>,
    /// Actual ordinary Agent failure, independent of the original verifier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_failure: Option<&'a crate::model::wire::trial::record::OrdinaryAgentFailure>,
    /// The sealed verifier report, when a reward was produced.
    pub report: Option<BlobRef>,
    /// The execution's classification.
    pub classification: TrialClassification,
    /// The reward, when scored.
    pub reward: Option<f64>,
    /// The fidelity labels (verify mode and egress).
    pub sandbox: serde_json::Value,
    /// Environment-close and independent run-label sweep uncertainty.
    pub teardown_errors: &'a [String],
    /// Private verifier-output annotations, not original agent-capture authority.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<serde_json::Value>,
    /// Private transfer failures, never original captured-input authority.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_transfer:
        Option<&'a [crate::model::wire::artifact_transfer::ArtifactTransferIssue]>,
    /// The fixed leaf name of the trial-private provisioning diagnostic
    /// beside this record, present only when a classified provisioning failure
    /// retained bounded redacted provider evidence AND its write succeeded.
    /// The document links the artifact by name; the task-private content
    /// (provider stderr, possibly task-authored) never enters this JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provision_diagnostic: Option<&'static str>,
}

/// The container provider each worker builds.
pub enum ProviderSelection {
    /// An explicit task mechanism source, constructed locally on each worker.
    /// The host Docker CLI (production) is the `DockerTaskMechanismSource`
    /// injected here by `services::docker_services`.
    Task(Arc<dyn TaskMechanismSource>),
    /// The in-memory fault-matrix provider.
    #[cfg(any(test, feature = "fake-container-runtime"))]
    Fake(Arc<crate::runs::trial::fake::FakeContainerState>),
}

impl ProviderSelection {
    /// The injected task mechanism source, when this provider has one. The
    /// in-memory fault-matrix provider owns no source, so it holds no run
    /// initialization to establish and no quarantined executions to recover.
    pub(crate) fn task_source(&self) -> Option<&Arc<dyn TaskMechanismSource>> {
        match self {
            ProviderSelection::Task(source) => Some(source),
            #[cfg(any(test, feature = "fake-container-runtime"))]
            ProviderSelection::Fake(_) => None,
        }
    }

    /// The Docker image runtime for observing lazily built members at suite
    /// start, when this provider prepares Docker images at all.
    pub(crate) fn image_runtime(
        &self,
        clock: &Rc<dyn Clock>,
    ) -> Option<Rc<dyn crate::execution::contracts::execution::DockerRuntime>> {
        match self {
            ProviderSelection::Task(source) => source.image_runtime(clock, None, None),
            #[cfg(any(test, feature = "fake-container-runtime"))]
            ProviderSelection::Fake(state) => {
                crate::runs::trial::LocalProvider::Fake(state.clone()).image_runtime(clock)
            }
        }
    }

    /// Whether this provider journals per-(generation, role) custody below the
    /// trial root, so superseded generations are deleted by exact ID.
    pub(crate) fn binds_trial_custody_directory(&self) -> bool {
        match self {
            ProviderSelection::Task(source) => source.binds_trial_custody_directory(),
            #[cfg(any(test, feature = "fake-container-runtime"))]
            ProviderSelection::Fake(_) => false,
        }
    }

    /// Whether this provider reconstructs external custody from the run
    /// journal rather than a source-owned ledger.
    pub(crate) fn reconstructs_journal_custody(&self) -> bool {
        match self {
            ProviderSelection::Task(source) => source.reconstructs_journal_custody(),
            #[cfg(any(test, feature = "fake-container-runtime"))]
            ProviderSelection::Fake(_) => false,
        }
    }
}

/// How each worker runs a trial's agent session.
pub enum DriverSelection {
    /// The trial's own request plane over its endpoint profile
    /// (production): `TrialRequestPlane` + `AgentSessionRunner`.
    Endpoint,
    /// An installed third-party CLI (`agent.provider: claude-code|codex|pi`):
    /// one terminal exec in the task container, its model route the
    /// provider's own environment (production).
    External,
    /// Caller-owned execution through the actual worker lifecycle, without a request plane.
    #[cfg(any(test, feature = "test-util"))]
    Injected(Arc<dyn SessionFactoryForProbe>),
}

/// Opens caller-owned execution at the actual worker's session boundary.
#[cfg(any(test, feature = "test-util"))]
pub trait SessionFactoryForProbe: Send + Sync {
    /// Binds one execution to the selected trial and task.
    fn open(&self, key: &TrialKey, task: &BoundHarborTask) -> Box<dyn SessionExecutionForProbe>;
}

/// Injected execution retaining the worker's real dispatcher and cancellation lifetime.
#[cfg(any(test, feature = "test-util"))]
pub trait SessionExecutionForProbe {
    /// Runs caller-authored operations with the current worker's dispatch authority.
    fn run<'a>(
        &'a mut self,
        dispatcher: Rc<dyn ToolDispatcher>,
        cancel: &'a SessionCancel,
    ) -> futures::future::LocalBoxFuture<'a, AgentOutcome>;

    /// Consumes the execution and returns its retained record rows for actual publication.
    fn finish(self: Box<Self>) -> Vec<Vec<u8>>;
}

/// Run-scoped services shared by every worker (`Send + Sync`).
pub struct EvalRunContext {
    /// Test-only final-step verification selection over the actual driver.
    #[cfg(test)]
    pub(crate) disable_final_program_verification: Option<TrialKey>,
    /// Test-only shutdown at the actual final closed-Agent publication boundary.
    #[cfg(test)]
    pub(crate) cancel_final_program_publication: Option<TrialKey>,
    /// Test-only failure of actual provider archive publication.
    #[cfg(test)]
    pub(crate) fail_provider_publication: Option<TrialKey>,
    /// Test-only failure of the independent provider settlement observation.
    #[cfg(test)]
    pub(crate) fail_provider_observation: Option<TrialKey>,
    /// Original journal-bound plan digest, present only for host-selected playback.
    pub(crate) playback_plan_digest: Option<String>,
    /// Host completion sender; each worker creates its own local sink handle.
    pub(crate) node_records: Option<super::node_records::NodeRecordSender>,
    /// The absolute run directory.
    pub run_dir: PathBuf,
    /// Original journal-bound source-plan identity.
    pub plan_digest: String,
    /// Original held run-root custody, never reopened from the descriptive label.
    #[cfg(unix)]
    pub run_custody: std::fs::File,
    /// The validated configuration.
    pub config: EvalRunConfig,
    /// Frozen-plan repetition positions used by every request-plane scope.
    pub identity_lanes: BTreeMap<RepetitionKey, u32>,
    /// Run-wide duplicate custody, cloned into each worker-local scope wrapper.
    pub identity_mint: IdentityMint,
    /// Bound members by canonical execution ID, validated against the immutable plan.
    pub tasks: BTreeMap<String, BoundHarborTask>,
    /// The run label every container carries (the resume sweep's key).
    pub label: String,
    /// The `docker_ops` pool.
    pub docker_ops: tokio::sync::Semaphore,
    /// The `verifiers` pool.
    pub verifiers: tokio::sync::Semaphore,
    /// The container provider.
    pub provider: ProviderSelection,
    /// The agent driver.
    pub driver: DriverSelection,
    /// Supervisor-confirmed engine suspension, shared without sharing worker clocks.
    pub budget_pauses: Option<Arc<dyn aiperf_core::clock::budget::BudgetPauseSource>>,
    /// Model credentials admitted for every endpoint destination, never task secrets.
    pub endpoint_secrets: Option<Arc<dyn crate::capture::endpoint_profile::EndpointSecretProvider>>,
    /// Live presentation of stages, budgets, and model calls.
    pub live: Option<Arc<dyn super::live::EvalRunLive>>,
    /// Test-only fault injection: this trial's `records.jsonl` write fails
    /// ([`super::driver::EvalRunHooks::fail_records_write`]).
    pub fail_records_write: Option<TrialKey>,
    /// Test-only fault injection: this trial's `raw.jsonl` publish fails
    /// ([`super::driver::EvalRunHooks::fail_raw_write`]). Unlike a records
    /// fault, a raw-capture fault never voids the trial: the label says
    /// `partial(write_failed)` and the score stands.
    pub fail_raw_write: Option<TrialKey>,
    /// Fail the directory sync after the raw artifact was published (tests).
    pub fail_raw_directory_sync: Option<TrialKey>,
    /// Fail optional playback after its ledger write (tests).
    pub fail_playback_write: Option<TrialKey>,
    /// Fail optional playback directory sync after writing selected bytes (tests).
    pub fail_playback_directory_sync: Option<TrialKey>,
    /// Test-only fault injection: this trial's verification-generation
    /// record write fails ([`super::driver::EvalRunHooks::fail_verification_write`]).
    pub fail_verification_write: Option<TrialKey>,
    /// Fault control for publication beneath original held trial custody.
    pub swap_trial_pathname: Option<TrialKey>,
}

/// Compute one request plane's absolute lane from its frozen plan and retry/step
/// coordinates, refusing unknown members, invalid ordinals and overflow.
fn trial_identity_lane(
    plan_position: Option<u32>,
    key: &TrialKey,
    plane_count: usize,
    plane_ordinal: usize,
) -> Result<u64, String> {
    let plane_count = u32::try_from(plane_count)
        .map_err(|_| format!("trial {key} has too many request planes"))?;
    let plane_ordinal = u32::try_from(plane_ordinal)
        .map_err(|_| format!("trial {key} request-plane ordinal exceeds u32"))?;
    if plane_count == 0 || plane_ordinal >= plane_count {
        return Err(format!(
            "trial {key} request-plane ordinal {plane_ordinal} is outside {plane_count} planes"
        ));
    }
    let plan_position =
        plan_position.ok_or_else(|| format!("trial {key} is absent from the frozen plan order"))?;
    let local_lane = key
        .trial_index
        .checked_mul(plane_count)
        .and_then(|base| base.checked_add(plane_ordinal))
        .ok_or_else(|| format!("trial {key} request-plane lane overflows u32"))?;
    Ok(absolute_lane(plan_position, local_lane))
}

impl EvalRunContext {
    pub(crate) fn task_for(
        &self,
        trial: &crate::model::wire::trial::identity::RepetitionKey,
    ) -> Option<&BoundHarborTask> {
        self.tasks.get(&trial.task_id)
    }

    /// Resolve one request plane's stable coordinates. The frozen repetition
    /// position is independent of worker assignment; full retries use their
    /// persisted trial ordinal, and each authored step is another plane in the
    /// same trial. Verify-only recovery opens no request plane at all.
    pub(crate) fn trial_identity_scope(
        &self,
        key: &TrialKey,
        plane_count: usize,
        plane_ordinal: usize,
    ) -> Result<IdentityScope, String> {
        let lane = trial_identity_lane(
            self.identity_lanes.get(&key.repetition).copied(),
            key,
            plane_count,
            plane_ordinal,
        )?;
        let mint = self
            .identity_mint
            .shared_handle()
            .ok_or_else(|| format!("trial {key} requires shared run identity custody"))?;
        Ok(IdentityScope {
            seed: self.config.run_or_default().seed,
            phase: "eval".to_owned(),
            lane,
            mint: Rc::new(std::cell::RefCell::new(mint)),
        })
    }
}

/// Builds [`HarborWorker`]s on their threads.
pub struct HarborWorkerFactory(pub Arc<EvalRunContext>);

impl EvalRunWorkerFactory for HarborWorkerFactory {
    fn build(&self, index: usize) -> Result<Box<dyn EvalRunWorker>, String> {
        HarborWorker::new(self.0.clone(), index)
            .map(|worker| Box::new(worker) as Box<dyn EvalRunWorker>)
    }
}

/// One worker thread's trial executor.
pub struct HarborWorker {
    pub(crate) ctx: Arc<EvalRunContext>,
    clock: Rc<dyn Clock>,
    allowance_clock: Rc<dyn Clock>,
    /// The worker clock's identity, captured once at construction (each
    /// worker builds its own `RealClock`, so this is the per-incarnation
    /// capture) and persisted on every trial the worker closes.
    trial_clock: crate::model::wire::trial::clock::TrialClock,
    inner: crate::runs::trial::HarborWorker,
    profiles: BTreeMap<String, PreparedEndpointProfile>,
}

fn worker_allowance_clock(
    real: &Rc<dyn Clock>,
    pauses: Option<&Arc<dyn aiperf_core::clock::budget::BudgetPauseSource>>,
) -> Rc<dyn Clock> {
    match pauses {
        Some(pauses) => aiperf_core::clock::budget::BudgetClock::new(real.clone(), pauses.clone()),
        None => real.clone(),
    }
}

/// Resolve the installed provider's complete environment override for a
/// detached controller.
///
/// The real model credential comes from the admitted controller authority and
/// is carried only in the protected secret environment. The task's authored
/// registration is orthogonal to model routing (harbor-upstream `c3cc0d2`), so
/// exactly its registration carriers and resolved MCP header variables merge
/// into the wholesale replacement — never any other provider value.
fn external_provider_override(
    config: &EvalRunConfig,
    secrets: &dyn crate::capture::endpoint_profile::EndpointSecretProvider,
    task: &BoundHarborTask,
) -> Result<crate::runs::trial::ProviderEnvironmentOverride, String> {
    use crate::execution::environment::provider_registration::{
        MCP_HEADER_VARIABLE_PREFIX, is_registration_carrier,
    };
    let (mut environment, mut secret_environment) =
        crate::runs::external_agent::run::resolve_provider_environment_from_authority(
            config, secrets,
        )
        .map_err(|error| format!("{error:#}"))?;
    environment.insert(
        crate::runs::external_agent::provider::INSTRUCTION_VARIABLE.to_owned(),
        task.inputs.instruction.clone(),
    );
    environment.extend(
        task.inputs
            .provider_environment()
            .iter()
            .filter(|(key, _)| is_registration_carrier(key))
            .map(|(key, value)| (key.clone(), value.clone())),
    );
    secret_environment.extend(
        task.inputs
            .provider_secret_environment()
            .iter()
            .filter(|(key, _)| key.starts_with(MCP_HEADER_VARIABLE_PREFIX))
            .map(|(key, value)| (key.clone(), value.clone())),
    );
    Ok(crate::runs::trial::ProviderEnvironmentOverride {
        environment,
        secret_environment,
        // The task's resolved MCP credential provenance rides with the
        // wholesale replacement so masking and diagnostic scrubbing retain
        // exactly Harbor's `MCPHeaderEnv.secrets` set.
        control_secrets: task.inputs.provider_control_secrets().to_vec(),
    })
}

impl HarborWorker {
    fn new(ctx: Arc<EvalRunContext>, index: usize) -> Result<Self, String> {
        let clock: Rc<dyn Clock> = RealClock::new();
        let allowance_clock = worker_allowance_clock(&clock, ctx.budget_pauses.as_ref());
        let trial_clock = crate::runs::run_plan::capture_trial_clock(&clock);
        let provider = match &ctx.provider {
            ProviderSelection::Task(source) => {
                crate::runs::trial::LocalProvider::Task(source.clone())
            }
            #[cfg(any(test, feature = "fake-container-runtime"))]
            ProviderSelection::Fake(state) => {
                crate::runs::trial::LocalProvider::Fake(state.clone())
            }
        };
        let label = EnvLabel::new(ctx.label.clone()).map_err(|error| error.to_string())?;
        let inner = crate::runs::trial::HarborWorker::open_with_context(
            &provider,
            &clock,
            None,
            label,
            &format!("w{index}"),
        )
        .map_err(|error| error.to_string())?;
        let mut profiles = BTreeMap::new();
        if matches!(ctx.driver, DriverSelection::Endpoint) {
            for (id, profile) in &ctx.config.endpoint_profiles {
                let prepared = match ctx.endpoint_secrets.as_deref() {
                    Some(secrets) => {
                        crate::capture::endpoint_profile::prepare_endpoint_profile_with_secrets(
                            profile, secrets,
                        )
                    }
                    None => crate::capture::endpoint_profile::prepare_endpoint_profile(profile),
                };
                profiles.insert(
                    id.clone(),
                    prepared.map_err(|error| format!("endpoint profile {id}: {error:#}"))?,
                );
            }
        }
        Ok(Self {
            ctx,
            clock,
            allowance_clock,
            trial_clock,
            inner,
            profiles,
        })
    }

    pub(super) fn services<'a>(
        &'a self,
        budgets: &'a crate::model::wire::budget::ResolvedBudgets,
    ) -> TrialServices<'a> {
        let mut services = self.inner.services(&self.clock);
        services.allowance_clock = &self.allowance_clock;
        services.docker_ops = Some(&self.ctx.docker_ops);
        services.verifiers = Some(&self.ctx.verifiers);
        services.budgets = (self.ctx.config.schema
            == crate::runs::scheduler::run_config::EVAL_SCHEMA_V2_ID)
            .then_some(budgets);
        services
    }

    /// Tell the live observer `key` entered `stage`.
    pub(crate) fn stage(&self, key: &TrialKey, stage: TrialStage) {
        if let Some(live) = &self.ctx.live {
            live.stage(key, stage);
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: a validated Harbor suite has a sandbox"
    )]
    pub(crate) fn sandbox(&self) -> &SandboxConfig {
        self.ctx
            .config
            .sandbox
            .as_ref()
            .expect("a validated Harbor suite has a sandbox")
    }

    async fn full(
        &self,
        key: &TrialKey,
        events: &WorkerEvents,
    ) -> Result<Option<TrialReport>, TrialWorkerError> {
        let task = self
            .ctx
            .task_for(&key.repetition)
            .ok_or_else(|| format!("unknown task {}", key.repetition.task_id))?;
        let relative = key.directory();
        let trial = TrialDirectory::create(&self.ctx, key)?;
        // An authored multi-step program drives the per-step lifecycle
        // through the composition; each step's seal, witness and closure are
        // durable before the next step's effects.
        if task
            .imported()
            .is_some_and(|imported| imported.package.execution_plan().has_explicit_steps)
        {
            return super::step_program::run(self, key, task, &trial, &relative, events).await;
        }
        let trial_dir = trial.path();
        let sandbox = self.sandbox();
        let agent_budget = crate::execution::task::timing::agent_allowance(
            &self.ctx.config,
            task.manifest.agent_timeout,
        )
        .map_err(|error| format!("{error:#}"))?;
        let plan = TrialPlan {
            verify: sandbox.verify,
            agent_budget,
            networks: attempt_networks(task, sandbox)?,
        };
        let budgets = self
            .ctx
            .config
            .resolve_topology_budgets(
                task.advisory_environment
                    .startup_timeout
                    .map(|time| time.as_secs_f64()),
                task.topology().map(|request| &request.topology),
            )
            .map_err(|error| error.to_string())?;
        let execution = key.execution_identity(0);
        let mut svc = self.services(&budgets);
        svc.execution = Some(&execution);
        // The Docker CLI source has no source-owned custody recorder and
        // says so through the hook: bind its trial root for per-generation/
        // role journals and predecessor cleanup. Ledger-owning sources retain
        // their existing authority; the in-memory fake remains ephemeral.
        if self.ctx.provider.binds_trial_custody_directory() {
            svc.custody_directory = Some(trial_dir.to_path_buf());
        }
        svc.native_task_prompt =
            self.ctx.config.agent.kind == crate::runs::scheduler::run_config::AgentKind::Native;
        // The trial's one raw-capture decision: `capture.raw`
        // opens the request plane's raw lane and selects the `raw.jsonl`
        // publish below.
        let raw_capture = self.ctx.config.capture_raw_enabled();
        #[cfg(unix)]
        let output_custody = Some(trial.custody());
        #[cfg(not(unix))]
        let output_custody = None;
        self.stage(key, TrialStage::Provision);
        let mut session = tokio::select! {
            biased;
            _ = events.cancellation().cancelled() => return Ok(None),
            session = self.open_session(key, task, agent_budget, raw_capture, output_custody, None, 1, 0) => session?,
        };
        // Snapshot the provider layer: a borrowed override would tie the
        // services lifetime to `session`, which `finish` moves below.
        let provider_override = session.provider_environment_override().cloned();
        svc.provider_environment_override = provider_override.as_ref();
        svc.persistence_secrets = session.persistence_secrets();
        // Keep session deadlines isolated from worker shutdown. Forward an
        // operator stop explicitly below without changing its sealed source.
        let cancel = SessionCancel::eval();
        let abort = cancel.abort.clone();
        let has_agent_callback = std::cell::Cell::new(false);
        let settled_agent = std::cell::RefCell::new(None);
        let playback = self.ctx.playback_plan_digest.as_ref().map(|_| {
            let unavailable: Result<NativePlaybackCapture, PlaybackArtifactFailure> =
                Err(PlaybackArtifactFailure::CaptureUnavailable);
            Rc::new(std::cell::RefCell::new(Some(unavailable)))
        });
        let fidelity = match &session {
            Session::Endpoint(_) => TrialFidelity::NativeControlled,
            _ => TrialFidelity::Unspecified,
        };
        let mut selected_capture = playback
            .as_ref()
            .filter(|_| fidelity == TrialFidelity::NativeControlled)
            .map(|_| capture_native_playback(self.clock.now_ns()));
        if let Some(state) = playback.clone() {
            svc.verifier_terminal = Some(Rc::new(move |observation| {
                if let Some(Ok(capture)) = &mut *state.borrow_mut() {
                    capture.verifier_completed(
                        observation.at_ns,
                        VerifierDetail {
                            verifier_id: "task_verifier".to_owned(),
                            score_name: None,
                            score_value: None,
                            score_version: None,
                            evidence_digests: Vec::new(),
                        },
                    );
                }
            }));
        }
        #[cfg(unix)]
        let custody_root = Some(trial.custody());
        #[cfg(not(unix))]
        let custody_root = None;
        let stage = {
            let execution = run_agent_stage(
                task,
                plan,
                &svc,
                custody_root,
                Some(events.cancellation()),
                None,
                &mut session,
                async |dispatcher,
                       wall_ns,
                       native_deadline,
                       prepared_instruction,
                       _terminal,
                       runtime,
                       session: &mut Session| {
                    has_agent_callback.set(true);
                    // A provisioned environment, not AgentStageEnded, resolves
                    // the admission breaker's original canary evidence.
                    events.environment_opened(key).await;
                    self.stage(key, TrialStage::Agent);
                    let (metadata, receipt) = match selected_capture.take() {
                        Some((metadata, receipt)) => (Some(metadata), Some(receipt)),
                        None => (None, None),
                    };
                    let outcome = session
                        .run(
                            svc.allowance_clock.clone(),
                            dispatcher,
                            wall_ns,
                            native_deadline,
                            prepared_instruction,
                            trial_dir,
                            cancel,
                            metadata,
                            runtime,
                        )
                        .await;
                    if let (Some(receipt), Ok(outcome)) = (receipt, &outcome) {
                        let capture = receipt.close(outcome.trajectory.as_ref()).await;
                        if let Some(state) = &playback {
                            *state.borrow_mut() = Some(capture);
                        }
                    }
                    if outcome
                        .as_ref()
                        .is_ok_and(|outcome| outcome.stop.needs_verification())
                    {
                        self.stage(key, TrialStage::Freeze);
                    }
                    *settled_agent.borrow_mut() = outcome.as_ref().ok().cloned();
                    session.agent_phase(outcome)
                },
                async |session: &mut Session, quiesced| {
                    session.capture_quiesced(&quiesced, output_custody).await
                },
                crate::runs::trial::StepVerificationSelection::Enabled,
            );
            tokio::pin!(execution);
            tokio::select! {
                biased;
                _ = events.cancellation().cancelled() => {
                    if has_agent_callback.get() {
                        // Callback completion does not retire its original roots.
                        // Retain this execution through real post-quiescence cleanup
                        // even when cancellation arrives after the CLI has settled.
                        abort.fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
                        Some(execution.await)
                    } else {
                        // No callback began or created an Invocation. The original
                        // provisioning guard retains physical cleanup custody.
                        None
                    }
                },
                stage = &mut execution => Some(stage),
            }
        };
        let agent_record = stage.as_ref().map(|stage| match stage {
            AgentStage::Terminal(record) => record.as_ref(),
            AgentStage::Frozen(frozen) => frozen.record(),
        });
        if agent_record.is_some_and(|record| record.external_terminal.is_some()) {
            return Err(UnsupportedEvalRunTerminal.into());
        }
        // Persist original capture bytes and their expected integrity binding
        // before session release, the original document, and the agent-ended event.
        let artifacts = agent_record
            .map(|record| {
                crate::runs::trial::persist_raw_artifacts(trial_dir, &record.artifacts)
                    .map_err(|error| error.to_string())
            })
            .transpose()?;
        // Verify must not retain or inherit the task's provider grant layer.
        svc.provider_environment_override = None;
        let finished = session.finish(raw_capture).await?;
        // Durable before Verify: records, the patch, then the agent record.
        write_lines(
            &trial_dir.join("records.jsonl"),
            &finished.rows,
            self.ctx.fail_records_write.as_ref() == Some(key),
            false,
        )
        .map_err(|error| error.message)?;
        // The external provider agent's retained transcript, beside the
        // trial (the full, already-redacted exec output — each stream
        // bounded at MAX_DOCKER_COMMAND_OUTPUT_BYTES by the raw exec).
        let external = finished
            .external
            .map(|terminal| {
                let path = if terminal.output.is_empty() {
                    None
                } else {
                    let agent_dir = trial_dir.join("agent");
                    std::fs::create_dir(&agent_dir)
                        .map_err(|error| format!("creating {}: {error}", agent_dir.display()))?;
                    let path = agent_dir.join("stdout.txt");
                    write_file(&path, &terminal.output)?;
                    Some("agent/stdout.txt".to_owned())
                };
                Ok::<_, String>((terminal.termination, terminal.output_bytes, path))
            })
            .transpose()?;
        // Raw publication is atomic and off the request route. Pre-publish
        // faults claim no complete artifact; a directory-sync failure after
        // publish retains the file facts but never claims durability. Both
        // faults keep the score.
        let settled_agent = settled_agent.into_inner();
        let agent = agent_record
            .and_then(|record| record.agent.as_ref())
            .or(settled_agent.as_ref());
        let client_capture = finished.raw_rows.as_ref().map(|raw_rows| {
            crate::capture::raw_capture::ClientCaptureLabel::from_raw(match raw_rows {
                crate::capture::raw_capture::SerializedRawCapture::Rows(rows, skipped) => {
                    let label = crate::capture::raw_capture::RawArtifactLabel::published_rows(
                        crate::capture::raw_capture::raw_rows_digest(rows),
                        rows,
                        *skipped,
                    );
                    match write_lines(
                        &trial_dir.join(crate::capture::raw_capture::RAW_RECORDS_FILE),
                        rows,
                        self.ctx.fail_raw_write.as_ref() == Some(key),
                        self.ctx.fail_raw_directory_sync.as_ref() == Some(key),
                    ) {
                        Ok(()) => label,
                        Err(error) => {
                            tracing::warn!(
                                trial = %key,
                                error = %error.message,
                                is_published = error.is_published,
                                "raw capture artifact publication or directory sync failed; score kept"
                            );
                            if error.is_published {
                                label.directory_sync_failed()
                            } else {
                                crate::capture::raw_capture::RawArtifactLabel::write_failed()
                            }
                        }
                    }
                }
                crate::capture::raw_capture::SerializedRawCapture::Faulted(error) => {
                    tracing::warn!(trial = %key, %error, "raw capture serialization failed; score kept");
                    crate::capture::raw_capture::RawArtifactLabel::write_failed()
                }
            }).reconcile(
                &finished.records,
                agent,
                trial_dir,
                plan.networks.agent.into(),
            )
        });
        // Reconciliation consumes only counts, UUIDs and usage; release retained
        // exchanges before Verify, preserving finish-time capture's memory scope.
        drop(finished.records);
        if let Some(AgentStage::Frozen(frozen)) = &stage
            && let Some(patch) = frozen.patch()
        {
            write_file(&trial_dir.join("patch.diff"), &patch.bytes)?;
        }
        let document = TrialDocument {
            verification_authority: agent_record.and_then(|record| record.verification_authority),
            schema: TRIAL_SCHEMA.to_owned(),
            key: key.clone(),
            image_id: agent_record.and_then(|record| record.image_id.clone()),
            image_emulation: agent_record.and_then(|record| record.image_emulation.clone()),
            effective_workdir: document_workdir(task, agent_record, svc.image_runtime.as_deref()),
            selected_verifier_image_id: agent_record
                .and_then(|record| record.selected_verifier_image_id.clone()),
            verifier_image_id: agent_record.and_then(|record| record.verifier_image_id.clone()),
            artifacts,
            base_commit: agent_record.and_then(|record| record.base_commit.clone()),
            base_tree: agent_record.and_then(|record| record.base_tree.clone()),
            agent: agent.map(AgentOutcomeDocument::from_outcome),
            provider_setup: agent_record.and_then(|record| record.provider_setup.clone()),
            external_agent: external.map(|(termination, output_bytes, path)| {
                ExternalAgentDocument {
                    termination,
                    output_bytes,
                    output: path.unwrap_or_else(|| "empty".to_owned()),
                }
            }),
            patch: agent_record
                .and_then(|record| record.patch.as_ref())
                .map(|patch| PatchDocument {
                    oversized: patch.bytes.len() as u64 > crate::runs::trial::PATCH_ANOMALY_BYTES,
                    path: "patch.diff".to_owned(),
                    bytes: patch.bytes.len() as u64,
                    sha256: patch.sha256.clone(),
                }),
            client_capture,
            token_source: finished.token_source,
            clock: Some(self.trial_clock),
        };
        write_file(
            &trial_dir.join(TRIAL_RECORD),
            &serde_json::to_vec_pretty(&document).map_err(|error| error.to_string())?,
        )?;
        // The retained-artifact retry verdict rides the report: the document
        // is in hand here, so the scheduler never re-reads it.
        let retained_artifacts = document.verification_authority
            == Some(crate::model::core::verification::VerificationAuthority::DeclaredArtifacts)
            && document.has_replayable_inputs(sandbox.verify);
        if events.cancellation().source().is_some() {
            return Ok(None);
        }
        // The agent-stage seal: the trial's evidence (records, any patch,
        // the sealed trajectory) is durable above, so the journal can prove
        // the trial settled even if verification never runs. The digest is
        // extracted before `stage` moves into the verify handoff.
        let trajectory_sha256 = document
            .agent
            .as_ref()
            .and_then(|agent| agent.trajectory.as_ref())
            .map(|trajectory| trajectory.sha256.clone());
        let Some(mut stage) = stage else {
            return Ok(None);
        };
        if let AgentStage::Frozen(frozen) = &mut stage {
            // write_file syncs the original document; sync its directory entry
            // before rebinding the still-owned task environment's inputs.
            super::assembly::sync_directory(trial_dir)
                .map_err(|error| format!("syncing original trial binding: {error}"))?;
            let expected = document
                .artifacts
                .as_ref()
                .ok_or("the original artifact capture seal is missing")?;
            frozen
                .bind_captured_artifacts(trial_dir, expected)
                .map_err(|error| format!("binding original captured artifacts: {error}"))?;
        }
        let has_frozen_patch = document.patch.is_some();
        events.agent_stage_ended(key, trajectory_sha256).await;
        let record = match stage {
            AgentStage::Terminal(record) => *record,
            // Retain the same original verifier through real cleanup; shutdown
            // fences admission and publication, not ownership of started effects.
            AgentStage::Frozen(frozen) => {
                self.stage(key, TrialStage::Verify);
                run_verify_stage(
                    task,
                    plan,
                    &svc,
                    Some(events.cancellation()),
                    *frozen,
                    async |_| Ok(()),
                )
                .await
            }
        };
        if events.cancellation().source().is_some() {
            return Ok(None);
        }
        let agent = record.agent.clone();
        let published = self
            .finish_execution(
                key,
                &relative,
                &trial,
                0,
                None,
                agent.as_ref(),
                &record,
                has_frozen_patch,
                retained_artifacts,
                finished.session_retire_errors,
                playback.and_then(|state| state.borrow_mut().take()),
                fidelity,
                None,
            )
            .await;
        match published {
            Ok(report) => Ok(Some(report)),
            Err(TrialWorkerError::UnsupportedTerminal(error)) => Err(error.into()),
            Err(TrialWorkerError::Other(message)) => {
                if events.cancellation().source().is_some() {
                    return Ok(None);
                }
                tracing::warn!(trial = %key, error = %message, "suite trial evidence publication failed");
                // The trial document and its replayable inputs were
                // persisted and synced before verification ran, so the
                // terminal report carries that retained truth: the
                // scheduler's retry decision then matches its crash-recovery
                // reread (a verify-only retry) instead of rerunning the agent.
                Ok(Some(TrialReport::publication_failure(
                    key,
                    has_frozen_patch,
                    retained_artifacts,
                    agent.as_ref().map(|outcome| outcome.stop),
                    !record.teardown_errors.is_empty(),
                )))
            }
        }
    }

    async fn verify_only(
        &self,
        key: &TrialKey,
        generation: u32,
        events: &WorkerEvents,
    ) -> Result<Option<TrialReport>, TrialWorkerError> {
        if events.cancellation().source().is_some() {
            return Ok(None);
        }
        let task = self
            .ctx
            .task_for(&key.repetition)
            .ok_or_else(|| format!("unknown task {}", key.repetition.task_id))?;
        let relative = key.directory();
        let trial = TrialDirectory::open(&self.ctx, key)?;
        let trial_dir = trial.path();
        let document = read_trial_document(trial_dir)?;
        let artifact_regrade = document.has_artifact_regrade_inputs();
        let replayable = document.has_replayable_inputs(self.sandbox().verify);
        if !replayable && !artifact_regrade {
            return Err("the trial holds no independently replayable verification inputs".into());
        }
        // The retained-artifact retry verdict rides the report: the document
        // is in hand here, so the scheduler never re-reads it.
        let retained_artifacts = replayable
            && document.verification_authority
                == Some(crate::model::core::verification::VerificationAuthority::DeclaredArtifacts);
        let image_id = document
            .image_id
            .as_deref()
            .ok_or("missing pinned task image")?;
        let expected_authority = if task.verifier.is_some() {
            crate::model::core::verification::VerificationAuthority::DeclaredArtifacts
        } else {
            crate::model::core::verification::VerificationAuthority::FrozenPatch
        };
        if (document
            .verification_authority
            .is_some_and(|authority| authority != expected_authority)
            && !(artifact_regrade && task.verifier.is_none()))
            || (task.verifier.is_some() && document.verification_authority.is_none())
        {
            return Err("retained grading authority differs from the bound task".into());
        }
        // The read stays bounded at the artifact family's 64 MiB
        // payload envelope (a hostile or corrupt artifact never OOMs the
        // host); a legitimately frozen patch larger than the 4 MiB anomaly
        // horizon reads and re-verifies like any other.
        let patch = document
            .patch
            .as_ref()
            .map(|patch| {
                let bytes = read_bounded(
                    &trial_dir.join(&patch.path),
                    aiperf_core::model::agent::trajectory::MAX_BLOB_PAYLOAD_BYTES,
                )?;
                let sha256 = format!("{:x}", Sha256::digest(&bytes));
                if sha256 != patch.sha256 || bytes.len() as u64 != patch.bytes {
                    return Err("the frozen patch no longer matches its recorded digest".to_owned());
                }
                Ok(FrozenPatch {
                    bytes,
                    sha256,
                    base_tree: document
                        .base_tree
                        .clone()
                        .ok_or("missing Git baseline tree")?,
                })
            })
            .transpose()?;
        let networks = attempt_networks(task, self.sandbox())?;
        let budgets = self
            .ctx
            .config
            .resolve_topology_budgets(
                task.advisory_environment
                    .startup_timeout
                    .map(|time| time.as_secs_f64()),
                task.topology().map(|request| &request.topology),
            )
            .map_err(|error| error.to_string())?;
        let (generation, verify) = VerifyDirectory::reserve(&trial, generation)?;
        let execution = key.execution_identity(generation);
        let mut svc = self.services(&budgets);
        svc.execution = Some(&execution);
        // Same default-Docker custody binding as the full trial: the
        // trial root is the owned anchor (the binder creates its `custody/`
        // child), and the execution's generation keeps this verify-only
        // rerun's journal disjoint from the original execution's.
        if self.ctx.provider.binds_trial_custody_directory() {
            svc.custody_directory = Some(trial_dir.to_path_buf());
        }
        self.stage(key, TrialStage::Verify);
        // Only the original record authenticates capture provenance. Neither a
        // new seal over today's files nor a missing capture may stand in for it.
        let artifacts = match &document.artifacts {
            Some(seal) => {
                let artifacts = crate::runs::trial::reload_raw_artifacts(trial_dir, seal)
                    .map_err(|error| format!("restoring original artifact capture: {error}"))?;
                if artifacts
                    .iter()
                    .any(|artifact| artifact.declaration.service_presence().is_none())
                {
                    return Err(
                        "exact artifact manifest regeneration is unavailable: original service provenance was not recorded"
                            .into(),
                    );
                }
                if artifacts
                    .iter()
                    .map(|artifact| &artifact.declaration)
                    .ne(task.inputs.declared_artifacts().iter())
                {
                    return Err("retained artifact declarations differ from the bound task".into());
                }
                artifacts
            }
            None if task.verifier.is_none()
                && patch.is_some()
                && matches!(
                    document.verification_authority,
                    Some(crate::model::core::verification::VerificationAuthority::FrozenPatch)
                        | None
                ) =>
            {
                // Patch-only records retain their original grading
                // route. This is not an empty declared-artifact capture and
                // cannot authorize independent artifact verification.
                Vec::new()
            }
            None => return Err("the original artifact capture seal is missing".into()),
        };
        let record = run_verify_only(
            task,
            &svc,
            image_id,
            networks.verifier,
            Some(events.cancellation()),
            VerifyOnlyInputs {
                #[cfg(unix)]
                custody_root: Some(verify.custody()),
                #[cfg(not(unix))]
                custody_root: None,
                patch,
                // Ordinary implicit-singleton replay keeps its original route.
                fresh_replay: None,
                artifacts,
                expected_verifier_image_id: document.selected_verifier_image_id.clone(),
            },
        )
        .await;
        if events.cancellation().source().is_some() {
            return Ok(None);
        }
        let agent = document
            .agent
            .as_ref()
            .map(AgentOutcomeDocument::to_outcome);
        let published = self
            .finish_execution(
                key,
                &relative,
                &trial,
                generation,
                None,
                agent.as_ref(),
                &record,
                record.patch.is_some(),
                retained_artifacts,
                0,
                self.ctx
                    .playback_plan_digest
                    .as_ref()
                    .map(|_| Err(PlaybackArtifactFailure::CaptureUnavailable)),
                TrialFidelity::Unspecified,
                Some(RecoveryPublication {
                    directory: verify,
                    kind: None,
                }),
            )
            .await;
        match published {
            Ok(report) => Ok(Some(report)),
            Err(TrialWorkerError::UnsupportedTerminal(error)) => Err(error.into()),
            Err(TrialWorkerError::Other(message)) => {
                tracing::warn!(trial = %key, error = %message, "suite trial evidence publication failed");
                // The trial document was read and validated above, so its
                // replayable inputs are on disk: the terminal report carries
                // that retained truth and the scheduler can retry verify-only
                // again rather than rerunning the agent.
                Ok(Some(TrialReport::publication_failure(
                    key,
                    document.patch.is_some(),
                    retained_artifacts,
                    agent.as_ref().map(|outcome| outcome.stop),
                    !record.teardown_errors.is_empty(),
                )))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn open_session(
        &self,
        key: &TrialKey,
        task: &BoundHarborTask,
        agent_budget: Option<std::time::Duration>,
        raw_capture: bool,
        output_custody: Option<&std::fs::File>,
        persistence_scope: Option<aiperf_core::model::exchange::redact::PersistenceSecrets>,
        plane_count: usize,
        plane_ordinal: usize,
    ) -> Result<Session, String> {
        match &self.ctx.driver {
            DriverSelection::Endpoint => {
                let profile = self
                    .profiles
                    .get(&key.repetition.endpoint_profile_id)
                    .ok_or_else(|| {
                        format!(
                            "unknown endpoint profile {}",
                            key.repetition.endpoint_profile_id
                        )
                    })?;
                let uses_codex_instructions = profile.profile.endpoint_id.as_str() == "responses"
                    && aiperf_core::endpoints::ResponsesEndpoint::uses_codex_instructions(
                        &profile.profile.config.urls,
                    );
                let values = aiperf_core::model::exchange::redact::SecretValues::new(
                    task.output_redactions(false)
                        .iter()
                        .chain(task.inputs.provider_control_secrets())
                        .map(|value| value.exposed().to_owned()),
                );
                let persistence_secrets = match persistence_scope {
                    Some(scope) => {
                        scope
                            .extend(&values)
                            .map_err(|_| "persistence provenance unavailable".to_owned())?;
                        scope
                    }
                    None => aiperf_core::model::exchange::redact::PersistenceSecrets::new(values),
                };
                let records = self.ctx.node_records.as_ref().map(|sender| {
                    Rc::new(sender.clone())
                        as Rc<dyn aiperf_results::records::writers::CompletedRecordSink>
                });
                let identity_scope =
                    self.ctx
                        .trial_identity_scope(key, plane_count, plane_ordinal)?;
                let mut plane = TrialRequestPlane::open(
                    profile,
                    self.clock.clone(),
                    raw_capture,
                    records,
                    identity_scope,
                )
                .map_err(|error| format!("opening the trial request plane: {error:#}"))?;
                plane.set_codex_instructions(uses_codex_instructions);
                let mut runner = plane.session_runner(Rc::new(
                    TrajectoryStore::new().with_persistence_secrets(persistence_secrets.clone()),
                ));
                if let Some(custody) = output_custody {
                    runner = runner.with_output_custody(custody.try_clone().map_err(|error| {
                        format!("sharing original trajectory custody: {error}")
                    })?);
                }
                // Span tap: the live surface's span observer, when
                // it drives one (the eval observatory adapter via the CLI
                // fan-out). The tap is a content-safe metadata projection;
                // agent behavior is unchanged (byte-identical trajectory
                // proof in aiperf-agent's observe integration suite).
                if let Some(live) = &self.ctx.live
                    && let Some(observer) = live.span_observer(key)
                {
                    runner = runner.with_record_observer(observer);
                }
                let ordinary_failure = Rc::new(std::cell::Cell::new(None));
                let observed_failure = ordinary_failure.clone();
                let live = self.ctx.live.clone();
                let observed_key = key.clone();
                runner = runner.with_call_observer(Rc::new(move |path, outcome| {
                    if path.is_root() {
                        observed_failure.set(observed_native_failure(outcome));
                    }
                    if let Some(live) = &live {
                        live.model_call(
                            &observed_key,
                            super::live::ModelCallObservation::of(outcome),
                        );
                    }
                }));
                let mut spec = crate::runs::run_plan::resolve_agent_spec_for_trial(
                    &self.ctx.config,
                    &task.inputs.instruction,
                    agent_budget,
                    crate::runs::run_plan::ModelRetrySeedCoordinate {
                        repetition_index: key.repetition.repetition_index,
                        trial_index: key.trial_index,
                    },
                )
                .map_err(|error| format!("{error:#}"))?;
                if let Some(controls) = task.openlab_controls {
                    controls.apply(Arc::make_mut(&mut spec)).map_err(|error| {
                        format!("applying the immutable Open Lab ceilings: {error:#}")
                    })?;
                }
                if let Some(live) = &self.ctx.live {
                    live.budget(
                        key,
                        super::live::TrialBudgetObservation {
                            model_calls: Some(spec.limits.model_calls.get()),
                            wall_time: agent_budget,
                        },
                    );
                }
                let agent_task = AgentTask {
                    task_id: task.manifest.name.clone(),
                    instruction: task.inputs.instruction.clone(),
                    endpoint: plane.endpoint().clone(),
                };
                Ok(Session::Endpoint(Box::new(EndpointSession {
                    plane,
                    runner,
                    ordinary_failure,
                    persistence_secrets,
                    spec,
                    task: agent_task,
                })))
            }
            #[cfg(any(test, feature = "test-util"))]
            DriverSelection::Injected(factory) => Ok(Session::Injected(factory.open(key, task))),
            DriverSelection::External => {
                // A detached controller has no host process environment that
                // carries the model credential, so the installed provider's
                // real credential is resolved through the admitted controller
                // authority and shipped exactly as Harbor ships it: into the
                // task container's secret environment. That map reaches the
                // pod only through the framed helper stdin overlay the runtime
                // applies to Agent-purpose commands; it is never rendered into
                // the Pod spec, argv, annotations or startup environment. The
                // direct (Harbor-shaped) provider means the installed CLI dials
                // the endpoint itself, as it does on every other provider.
                let provider_override = match self.ctx.endpoint_secrets.as_deref() {
                    Some(secrets) => {
                        Some(external_provider_override(&self.ctx.config, secrets, task)?)
                    }
                    None => None,
                };
                let invocation =
                    crate::runs::external_agent::run::resolve_provider_invocation(&self.ctx.config)
                        .map_err(|error| format!("{error:#}"))?;
                Ok(Session::External(Box::new(ExternalSession {
                    invocation: Some(invocation),
                    prepared_invocation: None,
                    runtime: None,
                    #[cfg(test)]
                    fail_provider_publication: self.ctx.fail_provider_publication.as_ref()
                        == Some(key),
                    #[cfg(test)]
                    fail_provider_observation: self.ctx.fail_provider_observation.as_ref()
                        == Some(key),
                    clock: self.clock.clone(),
                    terminal: std::cell::RefCell::new(None),
                    provider_override,
                })))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_playback(
        &self,
        key: &TrialKey,
        generation: u32,
        verify: &VerifyDirectory,
        classification: TrialClassification,
        reward: Option<f64>,
        record: &TrialRecord,
        session_retire_errors: u64,
        agent: Option<&AgentOutcome>,
        has_report: bool,
        fidelity: TrialFidelity,
        selected: Result<NativePlaybackCapture, PlaybackArtifactFailure>,
    ) -> Result<(), PlaybackArtifactFailure> {
        let mut capture = selected?;
        if !record.teardown_errors.is_empty() || session_retire_errors != 0 {
            return Err(PlaybackArtifactFailure::CaptureFailed);
        }
        let axes = NativeOutcomeAxes::from_settlement(
            agent.ok_or(PlaybackArtifactFailure::CaptureFailed)?,
            &record.verification,
            classification,
            reward,
            has_report,
            fidelity,
        );
        if axes.fidelity != TrialFidelity::NativeControlled {
            return Err(PlaybackArtifactFailure::CaptureUnavailable);
        }
        if let TrialScoreState::Verified { reward } = axes.score {
            capture.score_selected(
                self.clock.now_ns(),
                VerifierDetail {
                    verifier_id: "task_verifier".to_owned(),
                    score_name: Some("reward".to_owned()),
                    score_value: Some(reward),
                    score_version: None,
                    evidence_digests: Vec::new(),
                },
            );
        }
        let result_state = axes.execution_label();
        let integrity_state = axes.integrity_label();
        let comparability = axes.comparability == TrialComparability::Scored;
        let capture = capture.finalize(
            self.clock.now_ns(),
            PlaybackOutcomeAxes {
                result_state: result_state.to_owned(),
                integrity_state: integrity_state.to_owned(),
                comparability,
            },
            "native_trial_settled",
        )?;
        let plan = self
            .ctx
            .playback_plan_digest
            .as_ref()
            .ok_or(PlaybackArtifactFailure::CaptureUnavailable)?;
        let identity = serde_json::to_vec(&("native_playback_trial/1", plan, &key.repetition))
            .map_err(|_| PlaybackArtifactFailure::CaptureFailed)?;
        let source_definition_digest = format!("{:x}", Sha256::digest(identity));
        let trial_id = format!("native-{source_definition_digest}-{}", key.trial_index);
        let bundle_id = format!("{trial_id}-{generation}");
        let files = aiperf_results::playback::write::encode_bundle(
            &aiperf_results::playback::write::BundleContent {
                bundle_id: &bundle_id,
                execution_id: &trial_id,
                source_definition_digest: &source_definition_digest,
                source_kind: aiperf_engine::phase::agent::playback::NATIVE_AGENT_SOURCE_KIND,
                result_state,
                integrity_state,
                comparability,
                redaction_policy: "aiperf.playback.v1",
                events: capture.events(),
                artifacts: &[],
            },
        )
        .map_err(|error| {
            if let aiperf_results::playback::write::WriteError::InvalidBundle(error) = error {
                tracing::warn!(
                    trial = %key,
                    bundle = %bundle_id,
                    %error,
                    "playback bundle failed reader validation"
                );
            }
            PlaybackArtifactFailure::CaptureFailed
        })?;
        #[cfg(unix)]
        {
            use aiperf_core::fsio::artifact_file::write_create_new_at;
            use aiperf_core::fsio::staged_dir::StagedDirectory;
            // Atomic visible publication. Every file is written into a private
            // staging directory inside the held generation custody, and the
            // finished directory is installed at `playback` only if that name
            // is absent, by one no-replace rename. A failure before the
            // install leaves no visible `playback/` entry (never a
            // manifest-less prefix); a failure after it leaves a complete
            // bundle. The pathname is never reopened.
            let mut staged = StagedDirectory::stage_in_directory(
                verify.custody(),
                std::ffi::OsStr::new("playback"),
            )
            .map_err(|_| PlaybackArtifactFailure::PublicationFailed)?;
            for (name, bytes) in files {
                write_create_new_at(staged.held(), name, &bytes)
                    .map_err(|_| PlaybackArtifactFailure::PublicationFailed)?;
                if name == aiperf_results::playback::bundle::LEDGER_FILE
                    && self.ctx.fail_playback_write.as_ref() == Some(key)
                {
                    return Err(PlaybackArtifactFailure::PublicationFailed);
                }
            }
            staged
                .held()
                .sync_all()
                .map_err(|_| PlaybackArtifactFailure::PublicationFailed)?;
            // `install` syncs the receiving generation directory (a clone of
            // `verify.custody()`) before returning, so the installed entry is
            // durable here; a second sync of the same directory adds nothing.
            let _published = staged
                .install()
                .map_err(|_| PlaybackArtifactFailure::PublicationFailed)?;
            if self.ctx.fail_playback_directory_sync.as_ref() == Some(key) {
                return Err(PlaybackArtifactFailure::PublicationFailed);
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (verify.path(), files);
            Err(PlaybackArtifactFailure::PublicationFailed)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn finish_execution(
        &self,
        key: &TrialKey,
        relative: &RunRelativePath,
        trial: &TrialDirectory,
        generation: u32,
        program: Option<&crate::model::wire::step::result::ProgramAggregate>,
        agent: Option<&AgentOutcome>,
        record: &TrialRecord,
        has_frozen_patch: bool,
        retained_artifacts: bool,
        session_retire_errors: u64,
        playback: Option<Result<NativePlaybackCapture, PlaybackArtifactFailure>>,
        fidelity: TrialFidelity,
        recovery_publication: Option<RecoveryPublication>,
    ) -> Result<TrialReport, TrialWorkerError> {
        if record.external_terminal.is_some() {
            return Err(UnsupportedEvalRunTerminal.into());
        }
        // Test-only replacement control (EvalRunHooks::swap_trial_pathname):
        // the trial pathname is redirected after custody was held; every
        // publication write must land beneath the held directory regardless,
        // and the guard restores the pathname on drop.
        let _swap_guard = if self.ctx.swap_trial_pathname.as_ref() == Some(key) {
            Some(PathnameSwapGuard::swap(trial.path())?)
        } else {
            None
        };
        let verify_name =
            crate::model::wire::verification_pass::generation_directory_name(generation);
        let replay_kind = recovery_publication
            .as_ref()
            .and_then(|publication| publication.kind);
        let verify = match recovery_publication {
            Some(publication) => publication.directory,
            None => VerifyDirectory::create(trial, &verify_name)?,
        };
        let verify_dir = verify.path();
        // Evidence publishes beneath the held generation descriptor, never
        // through the trial pathname.
        #[cfg(unix)]
        let artifacts = crate::runs::trial::write_harbor_trial_artifacts_at(
            verify.custody(),
            verify_dir,
            record,
            crate::runs::trial::HarborArtifactLayout::VerificationGeneration,
        )
        .map_err(|error| error.to_string())?;
        #[cfg(not(unix))]
        let artifacts = crate::runs::trial::write_harbor_trial_artifacts(
            verify_dir,
            record,
            crate::runs::trial::HarborArtifactLayout::VerificationGeneration,
        )
        .map_err(|error| error.to_string())?;
        let report = if let Some(program) = program {
            program.validate()?;
            let payload = serde_json::to_vec(program).map_err(|error| error.to_string())?;
            #[cfg(unix)]
            let report = aiperf_engine::kernel::agent::trajectory::seal_single_blob_store_at(
                verify.custody(),
                &payload,
            )
            .ok();
            #[cfg(not(unix))]
            let report = seal_single_blob_store(verify_dir, &payload).ok();
            if program.diagnostic_reward.is_some() && report.is_none() {
                return Err("sealing the original program diagnostic report failed".into());
            }
            report
        } else {
            match record.verification {
                VerifyRecord::Verified { .. }
                | VerifyRecord::PatchTooLarge { .. }
                | VerifyRecord::PatchApplyFailed {} => {
                    #[cfg(unix)]
                    {
                        serde_json::to_vec(&record.verification)
                            .ok()
                            .and_then(|payload| {
                                aiperf_engine::kernel::agent::trajectory::seal_single_blob_store_at(
                                    verify.custody(),
                                    &payload,
                                )
                                .ok()
                            })
                    }
                    #[cfg(not(unix))]
                    {
                        serde_json::to_vec(&record.verification)
                            .ok()
                            .and_then(|payload| seal_single_blob_store(verify_dir, &payload).ok())
                    }
                }
                VerifyRecord::NotRun {}
                | VerifyRecord::NoReward { .. }
                | VerifyRecord::Failed(_) => None,
            }
        };
        let (classification, reward) = match program {
            Some(program) => {
                classify_program_execution(agent, &record.verification, program, report)
            }
            None => classify_execution(agent, &record.verification, report),
        };
        let task = self
            .ctx
            .task_for(&key.repetition)
            .ok_or_else(|| format!("unknown task {}", key.repetition.task_id))?;
        let networks = attempt_networks(task, self.sandbox())?;
        let playback = playback.map(|selected| {
            match self.publish_playback(
                key,
                generation,
                &verify,
                classification,
                reward,
                record,
                session_retire_errors,
                agent,
                report.is_some(),
                fidelity,
                selected,
            ) {
                Ok(()) => "written",
                Err(PlaybackArtifactFailure::CaptureUnavailable) => "capture_unavailable",
                Err(PlaybackArtifactFailure::CaptureFailed) => "capture_failed",
                Err(PlaybackArtifactFailure::PublicationFailed) => "publication_failed",
            }
        });
        // The task-private provisioning diagnostic (bounded, redacted at the
        // provider seam) persists only as a create-new file beside this
        // record; the document links it by its fixed leaf name and never
        // carries the content.
        let provision_diagnostic =
            publish_provision_diagnostic(verify_dir, key.repetition.task_id.as_str(), record);
        let mut sandbox = crate::runs::trial::sandbox_labels(self.sandbox(), networks);
        if let Some(kind) = replay_kind {
            sandbox["program_replay"] = serde_json::Value::String(kind.to_owned());
        }
        let document = VerificationDocument {
            playback,
            verification_authority: record.verification_authority,
            schema: TRIAL_SCHEMA,
            key,
            generation,
            verification: &record.verification,
            program,
            agent_failure: record.agent_failure.as_ref(),
            report,
            classification,
            reward,
            sandbox,
            teardown_errors: &record.teardown_errors,
            artifacts,
            artifact_transfer: (!record.artifact_transfer.is_empty())
                .then_some(record.artifact_transfer.as_slice()),
            provision_diagnostic,
        };
        let payload = serde_json::to_vec_pretty(&document).map_err(|error| error.to_string())?;
        // Test-only fault injection: this trial's verification-generation
        // record write fails as a full filesystem's would
        // ([`super::driver::EvalRunHooks::fail_verification_write`]).
        if self.ctx.fail_verification_write.as_ref() == Some(key) {
            return Err(format!("{VERIFICATION_RECORD}: injected write fault").into());
        }
        #[cfg(unix)]
        {
            aiperf_core::fsio::artifact_file::write_create_new_at(
                verify.custody(),
                VERIFICATION_RECORD,
                &payload,
            )
            .map_err(|error| format!("{VERIFICATION_RECORD}: {error:#}"))?;
            // The create-new record entry is durable with its directory.
            verify
                .custody()
                .sync_all()
                .map_err(|error| format!("syncing {verify_name}: {error}"))?;
        }
        #[cfg(not(unix))]
        write_file(&verify_dir.join(VERIFICATION_RECORD), &payload)?;
        let record_path = relative
            .join(&verify_name)
            .and_then(|path| path.join(VERIFICATION_RECORD))
            .map_err(|error| error.to_string())?;
        Ok(TrialReport {
            key: key.clone(),
            classification,
            reward,
            record: record_path,
            trajectory_sha256: agent
                .and_then(|outcome| outcome.trajectory.as_ref())
                .map(|reference| reference.sha256.clone())
                .filter(|sha256| !sha256.is_empty()),
            has_frozen_patch,
            retained_artifacts,
            stop: agent.map(|outcome| outcome.stop),
            model_calls: agent.map_or(0, |outcome| outcome.counters.model_calls),
            session_retire_errors,
            cleanup_pending: !record.teardown_errors.is_empty(),
        })
    }
}

#[async_trait(?Send)]
impl EvalRunWorker for HarborWorker {
    async fn execute(&self, work: &TrialWork, events: &WorkerEvents) -> Option<TrialReport> {
        tracing::info!(
            target: aiperf_core::config::logging::FILE_ONLY_TARGET,
            trial = %work.key,
            "trial starting"
        );
        let result = match work.mode {
            TrialMode::Full => self.full(&work.key, events).await,
            TrialMode::VerifyOnly { verify_generation } => {
                if self
                    .ctx
                    .task_for(&work.key.repetition)
                    .and_then(|task| task.imported())
                    .is_some_and(|imported| imported.package.execution_plan().has_explicit_steps)
                {
                    super::step_program::recovery::run(self, &work.key, verify_generation, events)
                        .await
                } else {
                    self.verify_only(&work.key, verify_generation, events).await
                }
            }
        };
        let report = match result {
            Err(TrialWorkerError::UnsupportedTerminal(error)) => {
                events.refused(error).await;
                None
            }
            Ok(report) => report,
            Err(TrialWorkerError::Other(error)) => {
                tracing::warn!(trial = %work.key, %error, "suite trial evidence publication failed");
                if events.cancellation().source().is_some() {
                    None
                } else {
                    Some(TrialReport::outside_lifecycle(&work.key))
                }
            }
        };
        match &report {
            Some(report) => tracing::info!(
                target: aiperf_core::config::logging::FILE_ONLY_TARGET,
                trial = %work.key,
                classification = ?report.classification,
                reward = ?report.reward,
                "trial finished"
            ),
            None => tracing::info!(
                target: aiperf_core::config::logging::FILE_ONLY_TARGET,
                trial = %work.key,
                "trial ended without a report (cancelled)"
            ),
        }
        report
    }

    async fn shutdown(&self) {
        self.inner.close().await;
    }
}

/// One trial's agent session.
pub(crate) enum Session {
    Endpoint(Box<EndpointSession>),
    External(Box<ExternalSession>),
    #[cfg(any(test, feature = "test-util"))]
    Injected(Box<dyn SessionExecutionForProbe>),
}

/// An external provider agent's session: the installed CLI's invocation and
/// the worker clock. The provider's environment normally rides the task's
/// agent environment spec.
pub(crate) struct ExternalSession {
    provider_override: Option<crate::runs::trial::ProviderEnvironmentOverride>,
    /// Unbound original ingress preparation; consumed once without an await.
    invocation: Option<crate::runs::external_agent::provider::invocation::InvocationTemplate>,
    /// Actual invocation/root owner, installed before the first bootstrap await
    /// and retained through the same Session's post-quiescence settlement.
    prepared_invocation:
        Option<crate::runs::external_agent::provider::invocation::ProviderInvocation>,
    /// The same original window, retained before bootstrap for capture provenance.
    runtime: Option<Rc<crate::execution::task_runtime::TaskRuntime>>,
    #[cfg(test)]
    fail_provider_publication: bool,
    #[cfg(test)]
    #[cfg_attr(not(unix), allow(dead_code))]
    fail_provider_observation: bool,
    /// The worker clock, for the terminal exec's wall budget.
    clock: Rc<dyn Clock>,
    /// The terminal and retained output, captured when the exec settles.
    terminal: std::cell::RefCell<Option<ExternalTerminal>>,
}

/// One external provider terminal exec's settled result: how it ended, the
/// pre-truncation output size and the retained (bounded, redacted) output.
pub(super) struct ExternalTerminal {
    ordinary_failure: Option<OrdinaryAgentFailure>,
    pub(super) termination: crate::model::wire::external_agent::ExternalTermination,
    pub(super) output_bytes: u64,
    pub(super) output: bytes::Bytes,
}

/// One endpoint-backed session retained by the original trial owner.
pub(crate) struct EndpointSession {
    plane: TrialRequestPlane,
    runner: AgentSessionRunner,
    ordinary_failure: Rc<std::cell::Cell<Option<OrdinaryAgentFailureKind>>>,
    persistence_secrets: aiperf_core::model::exchange::redact::PersistenceSecrets,
    spec: Arc<aiperf_core::model::agent::spec::AgentSpec>,
    task: AgentTask,
}

/// A finished session's standard record rows and retirement faults.
pub(crate) struct FinishedSession {
    pub(super) rows: Vec<Vec<u8>>,
    /// Finalized records retained only through raw publication/reconciliation.
    records: Vec<aiperf_core::model::metrics::captured::CapturedRecord>,
    pub(super) session_retire_errors: u64,
    pub(super) token_source: Option<String>,
    /// The `raw.jsonl` serialization outcome (Some exactly when the trial
    /// ran with `capture.raw` enabled): the serialized rows (response headers
    /// already redacted by the eval-side pass) and the count of records whose
    /// row was skipped for a missing or empty payload, or a serialization
    /// fault, which publishes nothing. Published atomically in `full`, before
    /// Verify; either way the label — never the trial's score — carries a
    /// fault.
    pub(super) raw_rows: Option<crate::capture::raw_capture::SerializedRawCapture>,
    /// The external provider agent's terminal and retained output (Some
    /// exactly when the trial ran an installed CLI). The output is
    /// persisted under `agent/stdout.txt` by the caller.
    pub(super) external: Option<ExternalTerminal>,
}

/// Always collect the independent boundary, retaining an earlier primary failure.
pub(super) async fn capture_boundaries(
    primary: Result<(), StageFailure>,
    secondary: impl std::future::Future<Output = Result<(), StageFailure>>,
) -> Result<(), StageFailure> {
    match (primary, secondary.await) {
        (Err(mut primary), Err(secondary)) => {
            primary.reason.push_str("; secondary capture boundary: ");
            primary.reason.push_str(&secondary.reason);
            Err(primary)
        }
        (primary, secondary) => primary.and(secondary),
    }
}

/// Producer observations only: completed content filters and local limits never
/// enter this channel, nor do transport/authentication/custody failures.
fn observed_native_failure(
    outcome: &aiperf_engine::kernel::agent::model::ModelCallOutcome,
) -> Option<OrdinaryAgentFailureKind> {
    use aiperf_engine::kernel::agent::model::ModelCallOutcome;
    match outcome {
        ModelCallOutcome::ContextOverflow => Some(OrdinaryAgentFailureKind::ContextOverflow),
        ModelCallOutcome::Failed {
            class: aiperf_core::model::agent::stop::ProviderFailureClass::Refused,
        } => Some(OrdinaryAgentFailureKind::Refusal),
        _ => None,
    }
}

impl Session {
    /// Retains the original producer's ordinary exception independently of the
    /// native terminal. A later hard settlement fault always dominates it.
    pub(super) fn agent_phase(
        &self,
        outcome: Result<
            AgentOutcome,
            crate::runs::external_agent::provider::invocation::ProviderRunFailure,
        >,
    ) -> crate::runs::trial::AgentPhaseOutcome {
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(failure) => return failure.into_agent_phase(),
        };
        let failure = match self {
            Self::Endpoint(session) => session.ordinary_failure.get().and_then(|kind| {
                let matches_stop = matches!(
                    (kind, outcome.stop),
                    (
                        OrdinaryAgentFailureKind::ContextOverflow,
                        AgentStopReason::ContextOverflow
                    ) | (
                        OrdinaryAgentFailureKind::Refusal,
                        AgentStopReason::ProviderFailed {
                            class: aiperf_core::model::agent::stop::ProviderFailureClass::Refused,
                        }
                    )
                );
                matches_stop.then(|| OrdinaryAgentFailure {
                    kind,
                    failure: StageFailure {
                        stage: TrialStage::Agent,
                        reason: "native root model call returned an ordinary agent exception"
                            .to_owned(),
                        admission: None,
                    },
                })
            }),
            Self::External(session) => session
                .terminal
                .borrow()
                .as_ref()
                .and_then(|terminal| terminal.ordinary_failure.clone()),
            #[cfg(any(test, feature = "test-util"))]
            Self::Injected(_) => None,
        };
        match failure {
            Some(failure) => crate::runs::trial::AgentPhaseOutcome::OrdinaryFailure {
                failure,
                outcome: Some(Box::new(outcome)),
            },
            None => crate::runs::trial::AgentPhaseOutcome::Session(Box::new(outcome)),
        }
    }

    pub(super) async fn capture_quiesced(
        &mut self,
        quiesced: &crate::runs::trial::QuiescedAgentCapture<'_>,
        output: Option<&std::fs::File>,
    ) -> Result<(), StageFailure> {
        match self {
            Self::External(session) => provider_archive::settle(session, quiesced, output).await,
            _ => Ok(()),
        }
    }

    pub(super) fn persistence_secrets(
        &self,
    ) -> Option<aiperf_core::model::exchange::redact::PersistenceSecrets> {
        match self {
            Self::Endpoint(session) => Some(session.persistence_secrets.clone()),
            _ => None,
        }
    }

    pub(super) fn provider_environment_override(
        &self,
    ) -> Option<&crate::runs::trial::ProviderEnvironmentOverride> {
        match self {
            Self::External(session) => session.provider_override.as_ref(),
            _ => None,
        }
    }
    // Each argument is an independent per-trial runtime input (injected
    // clocks, dispatcher authority, wall/deadline bounds, prepared
    // instruction, artifact directory, cancellation) with no existing
    // context type that legitimately bundles them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn run(
        &mut self,
        allowance_clock: Rc<dyn Clock>,
        dispatcher: Rc<dyn ToolDispatcher>,
        _wall_ns: Option<u64>,
        native_deadline: Option<aiperf_core::clock::ClockDeadline>,
        prepared_instruction: Option<String>,
        trial_dir: &Path,
        cancel: SessionCancel,
        trajectory_metadata: Option<
            Box<dyn aiperf_workloads::agent::trajectory::TrajectoryMetadataConsumer>,
        >,
        runtime: Rc<crate::execution::task_runtime::TaskRuntime>,
    ) -> Result<AgentOutcome, crate::runs::external_agent::provider::invocation::ProviderRunFailure>
    {
        Ok(match self {
            Self::Endpoint(session) => {
                let mut spec = session.spec.clone();
                let prepared_task;
                let task = if let Some(instruction) = prepared_instruction {
                    spec = match crate::runs::run_plan::with_prepared_instruction(
                        &spec,
                        Some(&instruction),
                    ) {
                        Ok(spec) => spec,
                        Err(_) => {
                            return Ok(AgentOutcome {
                                stop: AgentStopReason::HarnessFault {
                                    code:
                                        aiperf_core::model::agent::stop::HarnessFaultCode::UnexpectedRefusal,
                                },
                                counters: Default::default(),
                                ledger: Default::default(),
                                trajectory: None,
                                submit_call: None,
                                child_fault: None,
                            });
                        }
                    };
                    prepared_task = AgentTask {
                        instruction,
                        ..session.task.clone()
                    };
                    &prepared_task
                } else {
                    &session.task
                };
                session
                    .runner
                    .run(
                        AgentSessionRequest {
                            trajectory_metadata,
                            spec,
                            task,
                            tools: Some(dispatcher),
                            cancel,
                            allowance: Some(match native_deadline {
                                Some(deadline) => {
                                    aiperf_workloads::agent::allowance::SessionAllowance::under(
                                        deadline,
                                    )
                                }
                                None => {
                                    aiperf_workloads::agent::allowance::SessionAllowance::start(
                                        allowance_clock,
                                    )
                                }
                            }),
                        },
                        trial_dir,
                    )
                    .await
                    .into_outcome_without_admission()
            }
            Self::External(session) => {
                if let Some(invocation) = session.invocation.take() {
                    session.runtime = Some(runtime.clone());
                    session.prepared_invocation = Some(invocation.bind(runtime));
                }
                let ran = match session.prepared_invocation.as_mut() {
                    Some(invocation) => invocation.run(&session.clock, &cancel.abort).await,
                    None => Err(
                        crate::runs::external_agent::provider::invocation::ProviderRunFailure::Runtime(
                            crate::model::wire::task::runtime::TaskRuntimeError::Admission,
                        ),
                    ),
                };
                let ran = ran?;
                session.terminal.replace(Some(ExternalTerminal {
                    ordinary_failure: ran.ordinary_failure(),
                    termination: ran.termination,
                    output_bytes: ran.output_bytes,
                    output: ran.output,
                }));
                ran.outcome
            }
            #[cfg(any(test, feature = "test-util"))]
            Self::Injected(session) => session.run(dispatcher, &cancel).await,
        })
    }

    pub(crate) async fn finish(self, raw_capture: bool) -> Result<FinishedSession, String> {
        match self {
            Self::Endpoint(session) => {
                let mut finished =
                    session.plane.finish("eval").await.map_err(|error| {
                        format!("finalizing the trial request plane: {error:#}")
                    })?;
                // The producer's actual UUID/session/call associations,
                // registered at queueing and at issuance (before settlement).
                // A scope fault degrades to no map: the generation read then
                // fails closed and every unproven row is withheld.
                let native_calls = session.persistence_secrets.model_records().ok();
                crate::capture::raw_capture::protect_native_persistence(
                    &mut finished.records,
                    &session.persistence_secrets,
                    native_calls.as_ref(),
                );
                let mut rows = Vec::with_capacity(finished.records.len());
                for record in &finished.records {
                    let mut row = Vec::new();
                    aiperf_results::records::writers::write_suite_record_jsonl_row(
                        &mut row,
                        record,
                        &finished.metrics_config,
                        false,
                        &OutputsWallClock::Virtual,
                    )
                    .map_err(|error| format!("serializing a record row: {error:#}"))?;
                    while row.last() == Some(&b'\n') {
                        row.pop();
                    }
                    rows.push(row);
                }
                // Serialize the raw rows AFTER the standard rows: the raw
                // lane's eval-side response-header redaction pass mutates the
                // records in place, and the standard row projection never
                // reads response headers (`include_trace: false`), so the
                // order keeps `records.jsonl` byte-identical either way. A
                // serialization fault is captured, not propagated: the raw
                // artifact sits off the request route, so the trial keeps
                // its score and the label says `partial(write_failed)`.
                let raw_rows = raw_capture.then(|| {
                    crate::capture::raw_capture::serialize_raw_rows_for_publish(&finished.records)
                });
                Ok(FinishedSession {
                    rows,
                    records: finished.records,
                    session_retire_errors: finished.report.session_retire_errors,
                    token_source: Some(TrialRequestPlane::TOKEN_SOURCE.to_owned()),
                    raw_rows,
                    external: None,
                })
            }
            Self::External(session) => {
                // The verifier runs on the task's authored network.
                Ok(FinishedSession {
                    rows: Vec::new(),
                    records: Vec::new(),
                    session_retire_errors: 0,
                    token_source: None,
                    raw_rows: None,
                    external: session.terminal.into_inner(),
                })
            }
            #[cfg(any(test, feature = "test-util"))]
            Self::Injected(session) => Ok(FinishedSession {
                rows: session.finish(),
                records: Vec::new(),
                session_retire_errors: 0,
                token_source: None,
                // Injected execution has no request plane. Preserve empty raw
                // publication through the actual artifact and fault boundaries.
                raw_rows: raw_capture.then(|| {
                    crate::capture::raw_capture::SerializedRawCapture::Rows(Vec::new(), 0)
                }),
                external: None,
            }),
        }
    }
}

/// Creates the trial directory (its parents as needed; the trial
/// directory itself create-new, so no execution reuses another's) and
/// returns it absolute for the no-follow trajectory writer.
fn create_trial_directory(run_dir: &Path, relative: &RunRelativePath) -> Result<PathBuf, String> {
    let dir = run_dir.join(relative.as_str());
    if let Some(parent) = dir.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("creating {}: {error}", parent.display()))?;
    }
    std::fs::create_dir(&dir)
        .map_err(|error| format!("creating {}: {error}", relative.as_str()))?;
    dir.canonicalize()
        .map_err(|error| format!("resolving {}: {error}", relative.as_str()))
}

/// An existing trial directory, absolute and verified to be a real
/// directory (never a symlink).
fn canonical_trial_directory(
    run_dir: &Path,
    relative: &RunRelativePath,
) -> Result<PathBuf, String> {
    let dir = run_dir.join(relative.as_str());
    let metadata = std::fs::symlink_metadata(&dir)
        .map_err(|error| format!("{}: {error}", relative.as_str()))?;
    if !metadata.is_dir() {
        return Err(format!("{} is not a directory", relative.as_str()));
    }
    dir.canonicalize()
        .map_err(|error| format!("resolving {}: {error}", relative.as_str()))
}

/// Terminal-driver facts cannot enter the current native suite trial schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsupportedEvalRunTerminal;

/// One trial directory: its absolute label for the trial's existing
/// pathname consumers plus, on Unix, custody walked descriptor-relative from
/// the run root's original held descriptor — never a reopened pathname.
pub(crate) struct TrialDirectory {
    /// The trial this directory belongs to (set at custody, never
    /// inferred from a path).
    key: TrialKey,
    /// The trial directory's absolute label (not custody).
    path: PathBuf,
    /// Held trial-directory custody beneath the original run root.
    #[cfg(unix)]
    custody: std::fs::File,
}

impl TrialDirectory {
    /// Opens original trial custody directly from the pass's retained run owner.
    pub(crate) fn open_from_owner(
        owner: &super::RunDirLock,
        key: &TrialKey,
    ) -> Result<Self, String> {
        let relative = key.directory();
        #[cfg(unix)]
        let path = owner.root().join(relative.as_str());
        #[cfg(unix)]
        let custody = hold_directory_custody(
            owner.directory().map_err(|error| error.to_string())?,
            &relative,
        )?;
        #[cfg(not(unix))]
        let path = canonical_trial_directory(owner.root(), &relative)?;
        Ok(Self {
            key: key.clone(),
            path,
            #[cfg(unix)]
            custody,
        })
    }

    /// Creates the trial's directory (pathname creation of the label is
    /// unchanged) and holds its custody beneath the run root.
    pub(crate) fn create(ctx: &EvalRunContext, key: &TrialKey) -> Result<Self, String> {
        let relative = key.directory();
        let path = create_trial_directory(&ctx.run_dir, &relative)?;
        Self::hold(ctx, key, &relative, path)
    }

    /// Holds custody of an existing trial directory beneath the run root;
    /// the canonical label is unchanged.
    pub(crate) fn open(ctx: &EvalRunContext, key: &TrialKey) -> Result<Self, String> {
        let relative = key.directory();
        let path = canonical_trial_directory(&ctx.run_dir, &relative)?;
        Self::hold(ctx, key, &relative, path)
    }

    #[cfg(unix)]
    fn hold(
        ctx: &EvalRunContext,
        key: &TrialKey,
        relative: &RunRelativePath,
        path: PathBuf,
    ) -> Result<Self, String> {
        let custody = hold_directory_custody(&ctx.run_custody, relative)?;
        Ok(Self {
            key: key.clone(),
            path,
            custody,
        })
    }

    #[cfg(not(unix))]
    fn hold(
        _ctx: &EvalRunContext,
        key: &TrialKey,
        _relative: &RunRelativePath,
        path: PathBuf,
    ) -> Result<Self, String> {
        Ok(Self {
            key: key.clone(),
            path,
        })
    }

    /// The trial this held directory belongs to.
    pub(crate) fn key(&self) -> &TrialKey {
        &self.key
    }

    /// The trial directory's absolute label (not custody).
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// The held trial-directory custody.
    #[cfg(unix)]
    pub(crate) fn custody(&self) -> &std::fs::File {
        &self.custody
    }

    /// Test-only custody over an existing trial directory beneath a held
    /// run root, without the suite context.
    #[cfg(all(test, unix))]
    #[expect(
        clippy::expect_used,
        reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
    )]
    pub(crate) fn hold_for_test(
        key: &TrialKey,
        run_dir: &Path,
        run_custody: &std::fs::File,
    ) -> Self {
        let relative = key.directory();
        Self {
            key: key.clone(),
            path: run_dir.join(relative.as_str()),
            custody: hold_directory_custody(run_custody, &relative).expect("trial custody"),
        }
    }
}

/// Holds one run-relative directory's custody beneath the original held run
/// root, opening every component no-follow and descriptor-relative.
#[cfg(unix)]
fn hold_directory_custody(
    run_custody: &std::fs::File,
    relative: &RunRelativePath,
) -> Result<std::fs::File, String> {
    let mut custody = run_custody
        .try_clone()
        .map_err(|error| format!("holding run-directory custody: {error}"))?;
    for segment in relative.as_str().split('/') {
        custody = aiperf_core::fsio::artifact_file::open_directory_at(&custody, segment)
            .map_err(|error| format!("holding {}: {error}", relative.as_str()))?;
    }
    Ok(custody)
}

/// An actual reserved recovery publication, not a reconstructed generation label.
pub(crate) struct RecoveryPublication {
    pub(crate) directory: VerifyDirectory,
    pub(crate) kind: Option<&'static str>,
}

/// One verification generation directory beneath held trial custody: its
/// absolute label plus, on Unix, the descriptor every evidence write uses.
/// Publication never reopens the pathname after the descriptor-relative
/// creation.
pub(crate) struct VerifyDirectory {
    /// The generation directory's absolute label (not custody).
    path: PathBuf,
    /// Held generation-directory custody.
    #[cfg(unix)]
    custody: std::fs::File,
}

impl VerifyDirectory {
    /// Opens an original generation beneath retained trial custody without creation.
    pub(crate) fn open(trial: &TrialDirectory, generation: u32) -> Result<Self, String> {
        let name = crate::model::wire::verification_pass::generation_directory_name(generation);
        let path = trial.path().join(&name);
        #[cfg(unix)]
        let custody = aiperf_core::fsio::artifact_file::open_directory_at(trial.custody(), &name)
            .map_err(|error| format!("opening original {name}: {error}"))?;
        #[cfg(not(unix))]
        if !std::fs::symlink_metadata(&path)
            .map_err(|error| error.to_string())?
            .is_dir()
        {
            return Err(format!("original {name} is not a directory"));
        }
        Ok(Self {
            path,
            #[cfg(unix)]
            custody,
        })
    }

    /// Reserves a fresh generation before verifier effects; existing entries stay immutable.
    pub(crate) fn reserve(trial: &TrialDirectory, start: u32) -> Result<(u32, Self), String> {
        let mut generation = start.max(1);
        loop {
            let name = crate::model::wire::verification_pass::generation_directory_name(generation);
            let path = trial.path().join(&name);
            let result = (|| -> anyhow::Result<Self> {
                #[cfg(unix)]
                let custody = aiperf_core::fsio::artifact_file::create_private_directory_at(
                    trial.custody(),
                    &name,
                )?;
                #[cfg(not(unix))]
                std::fs::create_dir(&path)?;
                Ok(Self {
                    path,
                    #[cfg(unix)]
                    custody,
                })
            })();
            match result {
                Ok(directory) => return Ok((generation, directory)),
                Err(error)
                    if error
                        .downcast_ref::<std::io::Error>()
                        .is_some_and(|error| error.kind() == std::io::ErrorKind::AlreadyExists) =>
                {
                    // A symlink or non-directory collision is not an interrupted pass.
                    Self::open(trial, generation)?;
                    generation = generation
                        .checked_add(1)
                        .ok_or("verification generation space is exhausted")?;
                }
                Err(error) => return Err(format!("reserving {name}: {error}")),
            }
        }
    }

    /// Exclusively creates the generation beneath the held trial custody
    /// (the helper syncs the held parent); hosts without descriptor custody
    /// keep pathname creation and claim no descriptor-relative guarantee.
    pub(crate) fn create(trial: &TrialDirectory, name: &str) -> Result<Self, String> {
        let path = trial.path().join(name);
        #[cfg(unix)]
        let custody =
            aiperf_core::fsio::artifact_file::create_private_directory_at(trial.custody(), name)
                .map_err(|error| format!("creating {name}: {error}"))?;
        #[cfg(not(unix))]
        std::fs::create_dir(&path).map_err(|error| format!("creating {name}: {error}"))?;
        Ok(Self {
            path,
            #[cfg(unix)]
            custody,
        })
    }

    /// The generation directory's absolute label (not custody).
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// The held generation-directory custody.
    #[cfg(unix)]
    pub(crate) fn custody(&self) -> &std::fs::File {
        &self.custody
    }
}

/// Test-only pathname replacement control: restores a swapped-aside trial
/// pathname on drop. The replacement is empty when every publication write
/// went to held custody; a leaked write fails the restore and the run.
struct PathnameSwapGuard {
    held: PathBuf,
    original: PathBuf,
}

impl PathnameSwapGuard {
    /// Moves the trial pathname aside and leaves an empty replacement.
    fn swap(original: &Path) -> Result<Self, String> {
        let held = original.with_file_name("held-trial");
        std::fs::rename(original, &held)
            .and_then(|()| std::fs::create_dir(original))
            .map_err(|error| format!("swapping {}: {error}", original.display()))?;
        Ok(Self {
            held,
            original: original.to_path_buf(),
        })
    }
}

impl Drop for PathnameSwapGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir(&self.original);
        let _ = std::fs::rename(&self.held, &self.original);
    }
}

impl std::fmt::Display for UnsupportedEvalRunTerminal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("external terminal suite records are unsupported")
    }
}

impl std::error::Error for UnsupportedEvalRunTerminal {}

/// A suite trial boundary refusal or ordinary evidence/publication failure.
#[derive(Debug, thiserror::Error)]
pub enum TrialWorkerError {
    /// Unsupported execution cannot become a storage retry or native execution.
    #[error(transparent)]
    UnsupportedTerminal(#[from] UnsupportedEvalRunTerminal),
    /// Existing ordinary evidence/publication failure semantics.
    #[error("{0}")]
    Other(String),
}
impl From<String> for TrialWorkerError {
    fn from(message: String) -> Self {
        Self::Other(message)
    }
}
impl From<&str> for TrialWorkerError {
    fn from(message: &str) -> Self {
        Self::Other(message.to_owned())
    }
}

/// Strict suite trial shape admission, shared by execution and protected readers.
pub fn decode_trial_document(bytes: &[u8]) -> Result<TrialDocument, TrialWorkerError> {
    let value: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|error| format!("{TRIAL_RECORD}: {error}"))?;
    if value.get("external_terminal").is_some() {
        return Err(UnsupportedEvalRunTerminal.into());
    }
    let document: TrialDocument =
        serde_json::from_slice(bytes).map_err(|error| format!("{TRIAL_RECORD}: {error}"))?;
    if document.schema != TRIAL_SCHEMA {
        return Err(format!("{TRIAL_RECORD} is not {TRIAL_SCHEMA}").into());
    }
    if document
        .patch
        .as_ref()
        .is_some_and(|patch| patch.path != "patch.diff")
    {
        return Err(format!("{TRIAL_RECORD} names an unexpected patch path").into());
    }
    Ok(document)
}

/// Reads and strictly parses a trial's `trial.json`.
pub fn read_trial_document(trial_dir: &Path) -> Result<TrialDocument, TrialWorkerError> {
    let bytes = read_bounded(&trial_dir.join(TRIAL_RECORD), MAX_TRIAL_RECORD_BYTES)?;
    decode_trial_document(&bytes)
}

/// A bounded no-follow read of one regular file.
pub fn read_bounded(path: &Path, max: u64) -> Result<Vec<u8>, String> {
    aiperf_core::fsio::artifact_file::read_no_follow_bounded(path, max).map_err(|error| match error
    {
        aiperf_core::fsio::artifact_file::BoundedReadError::TooLarge { .. } => {
            format!("{} exceeds its bound", path.display())
        }
        aiperf_core::fsio::artifact_file::BoundedReadError::SizeChanged => {
            format!("{} changed size while being read", path.display())
        }
        aiperf_core::fsio::artifact_file::BoundedReadError::Open(error)
        | aiperf_core::fsio::artifact_file::BoundedReadError::Metadata(error)
        | aiperf_core::fsio::artifact_file::BoundedReadError::Read(error) => {
            format!("{}: {error}", path.display())
        }
    })
}

/// Visits one `records.jsonl` line by line, bounding each line.
pub(crate) fn for_each_line(
    path: &Path,
    visit: impl FnMut(&[u8]) -> Result<(), String>,
) -> Result<(), String> {
    let file = open_no_follow(path).map_err(|error| format!("{}: {error}", path.display()))?;
    for_each_line_file(file, path, visit)
}

/// Visits bounded rows from the original opened file, without reopening its label.
pub(crate) fn for_each_line_file(
    file: std::fs::File,
    path: &Path,
    mut visit: impl FnMut(&[u8]) -> Result<(), String>,
) -> Result<(), String> {
    let mut reader = std::io::BufReader::new(file);
    let mut line = Vec::new();
    loop {
        line.clear();
        let read = (&mut reader)
            .take(MAX_RECORD_ROW_BYTES as u64 + 1)
            .read_until(b'\n', &mut line)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        if read == 0 {
            return Ok(());
        }
        if line.last() != Some(&b'\n') {
            return Err(format!(
                "{}: a line exceeds its bound or is torn",
                path.display()
            ));
        }
        line.pop();
        visit(&line)?;
    }
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    aiperf_core::fsio::artifact_file::write_create_new(path, bytes)
        .map_err(|error| format!("{error:#}"))
}

/// Persists the trial's task-private provisioning diagnostic (when the
/// record carries one) beside the execution's verification record, returning
/// the fixed leaf name for the verification document's link ONLY when the
/// evidence actually landed. A write fault warns and links nothing: the
/// record never claims persisted evidence that is not there, and the
/// trial's outcome is unchanged.
fn publish_provision_diagnostic(
    verify_dir: &Path,
    task_id: &str,
    record: &TrialRecord,
) -> Option<&'static str> {
    match crate::runs::trial::provision_diagnostic::persist_provision_diagnostic(
        verify_dir,
        record
            .provision_diagnostic
            .as_ref()
            .map(crate::runs::trial::provision_diagnostic::TaskPrivateDiagnostic::as_str),
    ) {
        Ok(link) => link,
        Err(error) => {
            tracing::warn!(
                task = task_id,
                %error,
                "the trial's provisioning diagnostic could not be persisted"
            );
            None
        }
    }
}

/// Publish framed records or raw rows atomically. A write fault leaves no
/// target; a directory-sync fault retains complete bytes and publication-stage
/// evidence. Callers choose whether that fault fails the trial or its label.
/// `is_fault_injected` fails the write after its first row; the separate
/// `is_sync_fault_injected` hook fails directory sync only after publication.
fn write_lines(
    path: &Path,
    rows: &[Vec<u8>],
    is_fault_injected: bool,
    is_sync_fault_injected: bool,
) -> Result<(), super::assembly::FilePublicationError> {
    super::assembly::create_file_atomically(
        path,
        |file| {
            let mut writer = std::io::BufWriter::new(file);
            for row in rows {
                writer.write_all(row)?;
                writer.write_all(b"\n")?;
                if is_fault_injected {
                    break;
                }
            }
            writer.flush()?;
            if is_fault_injected {
                return Err(std::io::ErrorKind::StorageFull.into());
            }
            Ok(())
        },
        |parent| {
            if is_sync_fault_injected {
                Err(std::io::ErrorKind::Other.into())
            } else {
                super::assembly::sync_directory(parent)
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::wire::trial::record::{PatchApply, StageFailure};
    use aiperf_core::model::agent::stop::InfrastructureCause;

    fn lane_key(trial_index: u32) -> TrialKey {
        TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "profile".to_owned(),
                task_id: "task".to_owned(),
                repetition_index: 0,
            },
            trial_index,
        }
    }

    #[test]
    fn singleton_trial_uses_its_frozen_plan_lane() {
        let key = lane_key(0);
        assert_eq!(
            trial_identity_lane(Some(7), &key, 1, 0).unwrap(),
            absolute_lane(7, 0)
        );
    }

    #[test]
    fn retry_and_step_lanes_are_injective_and_match_the_formula() {
        let mut lanes = std::collections::BTreeSet::new();
        for trial_index in 0..=2 {
            let key = lane_key(trial_index);
            for plane_ordinal in 0..4 {
                let expected_local = trial_index * 4 + plane_ordinal;
                let lane = trial_identity_lane(Some(3), &key, 4, plane_ordinal as usize).unwrap();
                assert_eq!(lane, absolute_lane(3, expected_local));
                assert!(lanes.insert(lane));
            }
        }
        assert_eq!(lanes.len(), 12);
    }

    #[test]
    fn trial_identity_lane_refuses_missing_members_and_invalid_ordinals() {
        let key = lane_key(0);
        let missing = trial_identity_lane(None, &key, 1, 0).unwrap_err();
        assert!(missing.contains("absent from the frozen plan order"));
        for (plane_count, plane_ordinal, expected) in [
            (0, 0, "outside 0 planes"),
            (1, 1, "outside 1 planes"),
            (usize::MAX, 0, "too many request planes"),
            (1, usize::MAX, "ordinal exceeds u32"),
        ] {
            let error = trial_identity_lane(Some(0), &key, plane_count, plane_ordinal).unwrap_err();
            assert!(error.contains(expected), "{error}");
        }
    }

    #[test]
    fn trial_identity_lane_refuses_checked_arithmetic_overflow() {
        let key = lane_key(u32::MAX);
        let error = trial_identity_lane(Some(0), &key, 2, 0).unwrap_err();
        assert!(
            error.contains("request-plane lane overflows u32"),
            "{error}"
        );
    }

    #[test]
    fn provision_diagnostic_publishes_a_real_file_and_links_it_only_on_success() {
        use crate::model::report::vocabulary::CauseCode;
        use crate::model::wire::execution_error::{ClassifiedTrialFailure, EvalExecutionError};

        let diagnostic_error = || {
            EvalExecutionError::ClassifiedTrial(
                ClassifiedTrialFailure::new(
                    CauseCode::EnvironmentBuildFailed,
                    "Docker task environment build failed",
                )
                .with_task_private_diagnostic("bounded redacted evidence"),
            )
        };

        // Success: the create-new write lands and the document link is the
        // fixed leaf name.
        let directory = tempfile::tempdir().unwrap();
        let mut record = TrialRecord::failed_for_tests();
        record.provision_diagnostic =
            crate::runs::trial::provision_diagnostic::classified_task_private_diagnostic(
                &diagnostic_error(),
            );
        let link = publish_provision_diagnostic(directory.path(), "task", &record);
        assert_eq!(
            link,
            Some(crate::runs::trial::provision_diagnostic::PROVISION_DIAGNOSTIC_FILE)
        );
        let written = std::fs::read(
            directory
                .path()
                .join(crate::runs::trial::provision_diagnostic::PROVISION_DIAGNOSTIC_FILE),
        )
        .unwrap();
        assert_eq!(written, b"bounded redacted evidence");

        // A write fault (the leaf already exists; create-new refuses) links
        // nothing and leaves the prior evidence untouched.
        let link = publish_provision_diagnostic(directory.path(), "task", &record);
        assert_eq!(link, None);
        let written = std::fs::read(
            directory
                .path()
                .join(crate::runs::trial::provision_diagnostic::PROVISION_DIAGNOSTIC_FILE),
        )
        .unwrap();
        assert_eq!(written, b"bounded redacted evidence");

        // No diagnostic: no file, no link.
        let empty = tempfile::tempdir().unwrap();
        let record = TrialRecord::failed_for_tests();
        assert_eq!(
            publish_provision_diagnostic(empty.path(), "task", &record),
            None
        );
        assert!(
            !empty
                .path()
                .join(crate::runs::trial::provision_diagnostic::PROVISION_DIAGNOSTIC_FILE)
                .exists()
        );
    }

    #[test]
    fn measured_artifact_reads_accept_large_files_and_keep_explicit_bounds() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("large.json");
        let bytes = vec![b' '; 16 * 1024 * 1024 + 1];
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(read_bounded(&path, u64::MAX).unwrap(), bytes);
        assert!(read_bounded(&path, 16 * 1024 * 1024).is_err());
        assert!(read_bounded(root.path(), u64::MAX).is_err());
        #[cfg(unix)]
        {
            let link = root.path().join("link.json");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            assert!(read_bounded(&link, u64::MAX).is_err());
        }
    }

    #[test]
    fn workers_share_only_pause_observations_not_measurement_clocks() {
        use aiperf_core::clock::SimClock;
        use aiperf_core::clock::budget::BudgetPauseSource;
        use std::sync::atomic::{AtomicI64, Ordering};

        struct Pauses(AtomicI64);
        impl BudgetPauseSource for Pauses {
            fn excluded_ns(&self) -> i64 {
                self.0.load(Ordering::Acquire)
            }
        }
        let first = Rc::new(SimClock::new());
        let second = Rc::new(SimClock::new());
        let first_real: Rc<dyn Clock> = first.clone();
        let second_real: Rc<dyn Clock> = second.clone();
        let pauses = Arc::new(Pauses(AtomicI64::new(0)));
        let source: Arc<dyn BudgetPauseSource> = pauses.clone();
        assert!(Rc::ptr_eq(
            &worker_allowance_clock(&first_real, None),
            &first_real
        ));
        let first_budget = worker_allowance_clock(&first_real, Some(&source));
        let second_budget = worker_allowance_clock(&second_real, Some(&source));
        first.advance_to(110);
        second.advance_to(120);
        pauses.0.store(100, Ordering::Release);
        assert_eq!(first_real.now_ns(), 110);
        assert_eq!(second_real.now_ns(), 120);
        assert_eq!(first_budget.now_ns(), 10);
        assert_eq!(second_budget.now_ns(), 20);
    }

    #[test]
    fn artifact_replay_needs_a_pin_not_a_git_patch_and_live_state_cannot_replay() {
        use crate::model::core::verification::VerificationAuthority;
        let mut document: TrialDocument = serde_json::from_value(serde_json::json!({
            "schema": TRIAL_SCHEMA,
            "key": {
                "repetition": {"endpoint_profile_id": "test", "task_id": "task", "repetition_index": 0},
                "trial_index": 0
            },
            "image_id": "sha256:agent"
        }))
        .unwrap();
        assert!(!document.has_replayable_inputs(VerifyMode::Authored));
        document.verification_authority = Some(VerificationAuthority::LiveEnvironment);
        assert!(!document.has_replayable_inputs(VerifyMode::Authored));
        document.verification_authority = Some(VerificationAuthority::DeclaredArtifacts);
        assert!(!document.has_replayable_inputs(VerifyMode::Authored));
        document.selected_verifier_image_id = Some("sha256:verifier".into());
        assert!(!document.has_replayable_inputs(VerifyMode::Authored));
        let dir = tempfile::tempdir().unwrap();
        document.artifacts =
            Some(crate::runs::trial::persist_raw_artifacts(dir.path(), &[]).unwrap());
        assert!(document.has_replayable_inputs(VerifyMode::Authored));
        assert!(document.patch.is_none());
        assert!(document.base_tree.is_none());
        document.verification_authority = Some(VerificationAuthority::LiveEnvironment);
        assert!(!document.has_replayable_inputs(VerifyMode::Fresh));
        assert!(document.has_artifact_regrade_inputs());
        document.artifacts = None;
        assert!(!document.has_artifact_regrade_inputs());
    }

    /// A bounded-observation stub runtime: records every image WORKDIR
    /// inspect and answers or fails with the configured result.
    struct InspectRuntime {
        result: Result<&'static str, &'static str>,
        inspected: std::cell::RefCell<Vec<String>>,
    }

    impl crate::execution::contracts::execution::DockerRuntime for InspectRuntime {
        fn capabilities(&self) -> crate::model::wire::plan::ProviderCapabilities {
            crate::model::wire::plan::ProviderCapabilities::none().with_docker()
        }
        fn build(
            &self,
            _: &crate::execution::contracts::execution::DockerBuildRequest,
        ) -> Result<(), crate::model::wire::execution_error::EvalExecutionError> {
            panic!("the record-time observation never builds")
        }
        fn create(
            &self,
            _: &crate::execution::contracts::execution::DockerCreateRequest,
        ) -> Result<(), crate::model::wire::execution_error::EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn start(
            &self,
            _: &crate::execution::contracts::execution::DockerStartRequest,
        ) -> Result<(), crate::model::wire::execution_error::EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn exec(
            &self,
            _: &crate::execution::contracts::execution::DockerExecRequest,
        ) -> Result<(), crate::model::wire::execution_error::EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn copy(
            &self,
            _: &crate::execution::contracts::DockerCopyRequest,
        ) -> Result<(), crate::model::wire::execution_error::EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn remove(
            &self,
            _: &crate::execution::contracts::DockerRemoveRequest,
        ) -> Result<(), crate::model::wire::execution_error::EvalExecutionError> {
            panic!("unexpected test case")
        }
        fn image_workdir_bounded(
            &self,
            image: &str,
            _: std::time::Duration,
        ) -> Result<String, crate::model::wire::execution_error::EvalExecutionError> {
            self.inspected.borrow_mut().push(image.to_owned());
            self.result.map(str::to_owned).map_err(|reason| {
                crate::model::wire::execution_error::EvalExecutionError::ProcessFailure(
                    reason.to_owned(),
                )
            })
        }
    }

    fn workdir_task(workdir: &str, pending: bool) -> BoundHarborTask {
        let root = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir(root.path().join("environment")).expect("environment");
        std::fs::create_dir(root.path().join("tests")).expect("tests");
        let digest = aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(
            b"workdir-record-fixture",
        );
        let mut task = BoundHarborTask::synthetic(
            crate::execution::task::harbor::TaskManifest {
                name: "workdir-record".to_owned(),
                ordinal: 0,
                dataset_name: "dataset".to_owned(),
                lock_sha256: "1".repeat(64),
                selection_sha256: "2".repeat(64),
                harbor_sha256: "3".repeat(64),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
                workdir: workdir.to_owned(),
                user: None,
                verifier_user: None,
                environment: BTreeMap::new(),
                verifier_environment: BTreeMap::new(),
                resources: None,
                agent_network: crate::model::wire::policy::PhaseNetwork::NoNetwork,
                verifier_network: crate::model::wire::policy::PhaseNetwork::NoNetwork,
                agent_timeout: None,
                verifier_timeout: None,
            },
            "fix it",
            root,
        );
        task.image_workdir_pending = pending;
        task
    }

    fn pinned_record(effective_workdir: Option<&str>) -> TrialRecord {
        let mut record = TrialRecord::failed_for_tests();
        record.image_id = Some(format!("sha256:{}", "b".repeat(64)));
        record.effective_workdir = effective_workdir.map(str::to_owned);
        record
    }

    #[test]
    fn authored_workdir_is_recorded_without_inspection() {
        let task = workdir_task("/authored", false);
        let runtime = InspectRuntime {
            result: Ok("/image"),
            inspected: std::cell::RefCell::new(Vec::new()),
        };
        let record = pinned_record(Some("/observed"));
        assert_eq!(
            document_workdir(&task, Some(&record), Some(&runtime)).as_deref(),
            Some("/authored")
        );
        assert!(runtime.inspected.borrow().is_empty());
    }

    #[test]
    fn deferred_workdir_reuses_the_provision_observation_without_reinspection() {
        let task = workdir_task("", true);
        let runtime = InspectRuntime {
            result: Ok("/reinspected"),
            inspected: std::cell::RefCell::new(Vec::new()),
        };
        let record = pinned_record(Some("/observed-at-provision"));
        // The pinned image ID is immutable: the document reuses the
        // provision's observation and never spends a second daemon inspection.
        assert_eq!(
            document_workdir(&task, Some(&record), Some(&runtime)).as_deref(),
            Some("/observed-at-provision")
        );
        assert!(runtime.inspected.borrow().is_empty());
    }

    #[test]
    fn deferred_workdir_reobserves_only_when_the_record_lacks_the_observation() {
        let task = workdir_task("", true);
        let runtime = InspectRuntime {
            result: Ok("/fallback"),
            inspected: std::cell::RefCell::new(Vec::new()),
        };
        let record = pinned_record(None);
        let image_id = record.image_id.clone().expect("pinned");
        assert_eq!(
            document_workdir(&task, Some(&record), Some(&runtime)).as_deref(),
            Some("/fallback")
        );
        assert_eq!(*runtime.inspected.borrow(), vec![image_id]);
    }

    #[test]
    fn deferred_workdir_records_absent_when_reobservation_fails() {
        let task = workdir_task("", true);
        let runtime = InspectRuntime {
            result: Err("Docker image WORKDIR inspection timed out"),
            inspected: std::cell::RefCell::new(Vec::new()),
        };
        let record = pinned_record(None);
        assert_eq!(document_workdir(&task, Some(&record), Some(&runtime)), None);
    }

    #[test]
    fn deferred_workdir_without_a_record_is_absent_without_inspection() {
        let task = workdir_task("", true);
        let runtime = InspectRuntime {
            result: Ok("/image"),
            inspected: std::cell::RefCell::new(Vec::new()),
        };
        assert_eq!(document_workdir(&task, None, Some(&runtime)), None);
        assert!(runtime.inspected.borrow().is_empty());
    }

    #[test]
    fn raw_publication_fault_distinguishes_complete_bytes_from_a_collision() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("raw.jsonl");
        let rows = vec![br#"{"payload":{"model":"m"}}"#.to_vec()];
        let error = write_lines(&path, &rows, false, true).unwrap_err();
        assert!(error.is_published);
        assert_eq!(
            std::fs::read(&path).unwrap(),
            [rows[0].as_slice(), b"\n"].concat()
        );
        let label = crate::capture::raw_capture::RawArtifactLabel::published(
            crate::capture::raw_capture::raw_rows_digest(&rows),
            1,
            0,
        )
        .directory_sync_failed();
        assert_eq!(label.rows, 1);
        assert_eq!(
            label.status,
            crate::capture::raw_capture::RawArtifactStatus::Partial
        );
        assert_eq!(
            label.partial_reasons,
            vec![crate::capture::raw_capture::RawPartialReason::DirectorySyncFailed]
        );
        let error = write_lines(&path, &[b"foreign".to_vec()], false, false).unwrap_err();
        assert!(!error.is_published);
        assert_eq!(
            std::fs::read(&path).unwrap(),
            [rows[0].as_slice(), b"\n"].concat()
        );
        assert!(std::fs::read_dir(dir.path()).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".aiperf-")
        }));
    }

    fn verified(reward: f64) -> VerifyRecord {
        VerifyRecord::Verified {
            metrics: BTreeMap::from([("reward".to_owned(), reward)]),
            exit_status: 0,
            apply: PatchApply::Index,
            reward_digest: "d".to_owned(),
            is_reward_json: true,
        }
    }

    fn submitted() -> AgentOutcome {
        AgentOutcome {
            stop: AgentStopReason::Submitted,
            ledger: AgentTimeLedger::default(),
            counters: AgentCounters::default(),
            trajectory: None,
            submit_call: None,
            child_fault: None,
        }
    }

    const REPORT: BlobRef = BlobRef::Stored {
        blob_seq: 0,
        len: 10,
    };

    #[test]
    fn verified_rewards_score_and_unscored_terminals_carry_their_class() {
        let agent = submitted();
        assert_eq!(
            classify_execution(Some(&agent), &verified(1.0), Some(REPORT)),
            (
                TrialClassification::Scored {
                    passed: true,
                    authority: Authority::AiperfVerified
                },
                Some(1.0)
            )
        );
        assert_eq!(
            classify_execution(Some(&agent), &verified(0.0), Some(REPORT)).1,
            Some(0.0)
        );
        for zero in [
            VerifyRecord::PatchTooLarge { bytes: 9 },
            VerifyRecord::PatchApplyFailed {},
        ] {
            assert_eq!(
                classify_execution(Some(&agent), &zero, Some(REPORT)),
                (
                    TrialClassification::Scored {
                        passed: false,
                        authority: Authority::AiperfVerified
                    },
                    Some(0.0)
                )
            );
        }
        // No scalar reward: excluded, never a 0 — including Harbor's valid
        // multi-key and empty reward documents, whose complete metrics still
        // feed the dataset-metrics reducers off this exclusion.
        for metrics in [
            BTreeMap::from([("other".to_owned(), 1.0)]),
            BTreeMap::from([("accuracy".to_owned(), 0.5), ("fluency".to_owned(), 1.0)]),
            BTreeMap::new(),
        ] {
            let no_scalar = VerifyRecord::Verified {
                metrics,
                exit_status: 0,
                apply: PatchApply::Index,
                reward_digest: "d".to_owned(),
                is_reward_json: true,
            };
            assert!(
                matches!(
                    classify_execution(Some(&agent), &no_scalar, Some(REPORT)),
                    (
                        TrialClassification::Excluded {
                            reason:
                                crate::model::report::classification::ExclusionReason::InvalidVerifier
                        },
                        None
                    )
                ),
                "a non-scalar reward document is excluded natively, never zeroed"
            );
        }
        // A reward the worker could not seal is an evidence-storage fault.
        assert!(matches!(
            classify_execution(Some(&agent), &verified(1.0), None),
            (
                TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::TrajectoryStorage,
                    ..
                },
                None
            )
        ));
    }

    #[test]
    fn no_reward_is_terminal_null_without_overriding_agent_faults() {
        use crate::model::report::classification::ExclusionReason;
        use crate::model::wire::trial::record::NoRewardCause;
        for cause in [
            NoRewardCause::VerifierTimeout,
            NoRewardCause::RewardAbsent,
            NoRewardCause::RewardInvalid,
        ] {
            let verification = VerifyRecord::NoReward {
                cause,
                exit_status: None,
            };
            let mut agent = submitted();
            assert_eq!(
                classify_execution(Some(&agent), &verification, None),
                (
                    TrialClassification::Excluded {
                        reason: ExclusionReason::InvalidVerifier
                    },
                    None
                )
            );
            agent.stop = AgentStopReason::SandboxLost;
            assert!(matches!(
                classify_execution(Some(&agent), &verification, None),
                (
                    TrialClassification::InfrastructureFailed {
                        cause: InfrastructureCause::ContainerLost,
                        ..
                    },
                    None
                )
            ));
        }
    }

    #[test]
    fn admission_classification_uses_only_the_cleanup_gated_typed_cause() {
        use crate::model::report::classification::{AdmissionFailure, ExclusionReason};
        for (cause, reason) in [
            (
                AdmissionFailure::Exhausted,
                ExclusionReason::AdmissionExhausted,
            ),
            (AdmissionFailure::Refused, ExclusionReason::AdmissionRefused),
        ] {
            for stage in [TrialStage::Provision, TrialStage::Verify] {
                let failure = VerifyRecord::Failed(StageFailure {
                    stage,
                    reason: "arbitrary diagnostic".into(),
                    admission: Some(cause),
                });
                assert_eq!(
                    classify_execution(None, &failure, None),
                    (TrialClassification::Excluded { reason }, None)
                );
            }
        }
        let diagnostic_only = VerifyRecord::Failed(StageFailure {
            stage: TrialStage::Provision,
            reason: "admission exhausted; quota forbidden".into(),
            admission: None,
        });
        assert!(matches!(
            classify_execution(None, &diagnostic_only, None).0,
            TrialClassification::InfrastructureFailed { .. }
        ));
    }

    #[test]
    fn stage_failures_classify_as_infrastructure() {
        let failed = |stage| {
            VerifyRecord::Failed(StageFailure {
                stage,
                reason: "x".to_owned(),
                admission: None,
            })
        };
        assert!(matches!(
            classify_execution(None, &failed(TrialStage::Provision), None).0,
            TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::EnvironmentOpen,
                ..
            }
        ));
        let agent = submitted();
        // A freeze-stage failure proves no container loss; a verify-stage
        // failure keeps the existing container-lost classification.
        assert!(matches!(
            classify_execution(Some(&agent), &failed(TrialStage::Freeze), None).0,
            TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::FreezeFailed,
                ..
            }
        ));
        assert!(matches!(
            classify_execution(Some(&agent), &failed(TrialStage::Verify), None).0,
            TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::ContainerLost,
                ..
            }
        ));
    }

    #[test]
    fn the_agent_outcome_document_round_trips() {
        let outcome = AgentOutcome {
            trajectory: Some(TrajectoryRef {
                sha256: "a".repeat(64),
                records: 7,
            }),
            ..submitted()
        };
        let document = AgentOutcomeDocument::from_outcome(&outcome);
        let reparsed: AgentOutcomeDocument =
            serde_json::from_slice(&serde_json::to_vec(&document).unwrap()).unwrap();
        assert_eq!(reparsed.to_outcome(), outcome);
    }

    /// The worker seam: a delegated child's infrastructure death
    /// reaches `classify_execution` through the outcome, so a verified
    /// submission with a faulted subtree classifies as the fault — never
    /// scored — and the fault survives the trial.json persistence
    /// round-trip that a verify-only retry classifies from.
    #[test]
    fn a_child_fault_reaches_classification_through_the_persisted_outcome() {
        let faulted = AgentOutcome {
            child_fault: Some(ChildFault::ProviderFailed {
                class: aiperf_core::model::agent::stop::ProviderFailureClass::Unavailable,
            }),
            ..submitted()
        };
        // Death vs finish on identical stops and verification: the faulted
        // subtree excludes; the clean subtree scores.
        assert_eq!(
            classify_execution(Some(&faulted), &verified(1.0), Some(REPORT)),
            (
                TrialClassification::Excluded {
                    reason:
                        crate::model::report::classification::ExclusionReason::InvalidMeasurement,
                },
                None
            ),
        );
        assert!(matches!(
            classify_execution(Some(&submitted()), &verified(1.0), Some(REPORT)),
            (TrialClassification::Scored { passed: true, .. }, Some(1.0))
        ));
        // The persisted document carries the fault...
        let document = AgentOutcomeDocument::from_outcome(&faulted);
        let bytes = serde_json::to_vec(&document).unwrap();
        assert!(
            std::str::from_utf8(&bytes).unwrap().contains("child_fault"),
            "a faulted outcome persists its fault"
        );
        let reparsed: AgentOutcomeDocument = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(reparsed.to_outcome(), faulted);
        // ...and a fault-free outcome's document is byte-identical to the
        // shape without the member (absent, never null).
        let clean = serde_json::to_vec(&AgentOutcomeDocument::from_outcome(&submitted())).unwrap();
        assert!(
            !std::str::from_utf8(&clean).unwrap().contains("child_fault"),
            "a clean outcome's document has no child_fault member"
        );
        let without_fault: AgentOutcomeDocument =
            serde_json::from_slice(&clean).expect("a document without child_fault reads back");
        assert_eq!(without_fault.child_fault, None);
    }

    /// The persisted clock member is additive: a document without the
    /// member reads back with `clock: None` (verify-only retries keep
    /// working), and a clock-carrying document round-trips.
    #[test]
    fn the_attempt_document_clock_member_is_additive() {
        let key = TrialKey {
            repetition: crate::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: "echo".to_owned(),
                task_id: "task".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 500)
            .expect("valid anchor");
        let document = TrialDocument {
            verification_authority: None,
            schema: TRIAL_SCHEMA.to_owned(),
            key,
            image_id: None,
            image_emulation: None,
            base_commit: None,
            base_tree: None,
            agent: None,
            external_agent: None,
            provider_setup: None,
            patch: None,
            token_source: None,
            client_capture: None,
            clock: Some(crate::model::wire::trial::clock::TrialClock {
                domain: crate::model::wire::trial::clock::TrialClockDomain::Real,
                utc_anchor: Some(anchor),
            }),
            effective_workdir: None,
            selected_verifier_image_id: None,
            verifier_image_id: None,
            artifacts: None,
        };
        let bytes = serde_json::to_vec_pretty(&document).expect("serializes");
        let reparsed: TrialDocument = serde_json::from_slice(&bytes).expect("round-trips");
        assert_eq!(reparsed, document);

        // The same document without the member reads back with clock: None.
        let mut value: serde_json::Value = serde_json::from_slice(&bytes).expect("parses");
        value.as_object_mut().expect("object").remove("clock");
        let without_clock: TrialDocument =
            serde_json::from_value(value).expect("a document without clock reads back");
        assert_eq!(without_clock.clock, None);
    }

    #[test]
    fn parent_program_presence_never_falls_back_to_final_verifier() {
        let key = TrialKey {
            repetition: crate::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: "p".into(),
                task_id: "t".into(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        let mut program = crate::model::wire::step::result::ProgramAggregate {
            schema: "aiperf.eval.program-aggregate/1".into(),
            trial: key,
            plan_digest: "p".repeat(64),
            strategy: "mean".into(),
            required_steps: 2,
            settled: true,
            steps: Vec::new(),
            reward: None,
            diagnostic_reward: None,
        };
        let agent = submitted();
        assert_eq!(
            classify_program_execution(Some(&agent), &verified(3.0), &program, Some(REPORT)).1,
            None
        );
        program.reward = Some(
            crate::model::wire::verifier::RewardDocument::new(BTreeMap::from([(
                "reward".into(),
                2.0,
            )]))
            .unwrap(),
        );
        let no_reward = VerifyRecord::NoReward {
            cause: crate::model::wire::trial::record::NoRewardCause::RewardAbsent,
            exit_status: Some(0),
        };
        let original = verified(3.0);
        assert_eq!(
            classify_program_execution(Some(&agent), &no_reward, &program, Some(REPORT)),
            classify_execution(Some(&agent), &no_reward, Some(REPORT)),
            "a prior aggregate never turns a later verifier exception into a score"
        );
        assert_eq!(
            classify_program_execution(Some(&agent), &original, &program, Some(REPORT)).1,
            Some(2.0)
        );
        assert_eq!(
            original,
            verified(3.0),
            "parent selection never mutates constituent provenance"
        );
        assert_eq!(
            classify_program_execution(Some(&agent), &original, &program, None).1,
            None,
            "a raw aggregate without a sealed report is never a scored reward"
        );
        for stop in [
            AgentStopReason::Limit {
                limit: aiperf_core::model::agent::limits::AgentLimitKind::ModelCalls,
            },
            AgentStopReason::ProviderFailed {
                class: aiperf_core::model::agent::stop::ProviderFailureClass::Refused,
            },
        ] {
            let mut budget_or_refusal = agent.clone();
            budget_or_refusal.stop = stop;
            assert_eq!(
                classify_program_execution(
                    Some(&budget_or_refusal),
                    &original,
                    &program,
                    Some(REPORT)
                )
                .1,
                Some(2.0),
                "a valid independent grade remains eligible after an ordinary Agent stop"
            );
        }
        program.settled = false;
        program.diagnostic_reward = program.reward.take();
        assert_eq!(
            classify_program_execution(Some(&agent), &original, &program, Some(REPORT)).1,
            None,
            "publication failure cannot launder a final verified step into parent success"
        );
        for cause in [
            crate::model::wire::trial::record::NoRewardCause::VerifierTimeout,
            crate::model::wire::trial::record::NoRewardCause::RewardAbsent,
            crate::model::wire::trial::record::NoRewardCause::RewardInvalid,
        ] {
            let original = VerifyRecord::NoReward {
                cause,
                exit_status: Some(9),
            };
            let result =
                classify_program_execution(Some(&agent), &original, &program, Some(REPORT));
            assert_eq!(
                result,
                classify_execution(Some(&agent), &original, Some(REPORT))
            );
            assert_eq!(result.1, None);
            assert_eq!(
                original,
                VerifyRecord::NoReward {
                    cause,
                    exit_status: Some(9)
                }
            );
        }
        let original = VerifyRecord::Failed(StageFailure {
            stage: TrialStage::Verify,
            reason: "original verifier failure".into(),
            admission: None,
        });
        assert_eq!(
            classify_program_execution(Some(&agent), &original, &program, Some(REPORT)),
            classify_execution(Some(&agent), &original, Some(REPORT)),
        );
    }

    /// Held trial custody is descriptor-relative: a verify generation
    /// created through it lands beneath the ORIGINAL trial directory even
    /// after the trial pathname is replaced, and never in the replacement.
    #[cfg(unix)]
    #[test]
    fn held_trial_custody_survives_pathname_replacement() {
        let root = tempfile::tempdir().unwrap();
        let run = aiperf_core::fsio::artifact_file::open_run_directory(root.path())
            .expect("run-directory custody");
        let key = TrialKey {
            repetition: crate::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: "profile".to_owned(),
                task_id: "task".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        let relative = key.directory();
        std::fs::create_dir_all(root.path().join(relative.as_str())).expect("trial directory");
        let custody = hold_directory_custody(&run, &relative).expect("trial custody");
        let moved = root.path().join("moved-away");
        std::fs::rename(root.path().join(relative.as_str()), &moved).expect("pathname replacement");
        let verify =
            aiperf_core::fsio::artifact_file::create_private_directory_at(&custody, "verify-0")
                .expect("descriptor-relative creation");
        verify.sync_all().expect("verify directory sync");
        assert!(
            moved.join("verify-0").is_dir(),
            "creation landed beneath the original held directory"
        );
        assert!(
            !root.path().join(relative.as_str()).exists(),
            "the vacated pathname gained nothing"
        );
        // A second hold follows the live pathname and no longer finds the
        // original directory.
        assert!(hold_directory_custody(&run, &relative).is_err());
    }

    /// The finish_execution publication chain — generation creation, sealed
    /// report and record writes — runs beneath held custody end to end: a
    /// replaced trial pathname gains nothing and the original directory
    /// holds the complete generation.
    #[cfg(unix)]
    #[test]
    fn verify_publication_beneath_held_custody_survives_pathname_replacement() {
        use aiperf_workloads::agent::blobs::{BlobResolver, FileBlobResolver};
        let root = tempfile::tempdir().unwrap();
        let run = aiperf_core::fsio::artifact_file::open_run_directory(root.path())
            .expect("run-directory custody");
        let key = TrialKey {
            repetition: crate::model::wire::trial::identity::RepetitionKey {
                endpoint_profile_id: "profile".to_owned(),
                task_id: "task".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        let relative = key.directory();
        let path = root.path().join(relative.as_str());
        std::fs::create_dir_all(&path).expect("trial directory");
        let trial = TrialDirectory {
            key: key.clone(),
            path: path.clone(),
            custody: hold_directory_custody(&run, &relative).expect("trial custody"),
        };
        let verify = VerifyDirectory::create(&trial, "verify-0").expect("generation creation");
        // Replace the pathname after custody is held.
        let moved = root.path().join("moved-away");
        std::fs::rename(&path, &moved).expect("pathname replacement");
        std::fs::create_dir(&path).expect("empty replacement");
        let payload = br#"{"kind":"verified","metrics":{"reward":1.0}}"#;
        let sealed = aiperf_engine::kernel::agent::trajectory::seal_single_blob_store_at(
            verify.custody(),
            payload,
        )
        .expect("sealed report beneath custody");
        aiperf_core::fsio::artifact_file::write_create_new_at(
            verify.custody(),
            "verification.json",
            payload,
        )
        .expect("record beneath custody");
        verify.custody().sync_all().expect("directory sync");
        let held_verify = moved.join("verify-0");
        assert!(held_verify.join("verification.json").is_file());
        assert!(held_verify.join("blobs.idx").is_file());
        let resolver = FileBlobResolver::open(&held_verify).expect("sealed store resolves");
        assert_eq!(resolver.resolve(&sealed).unwrap().as_ref(), payload);
        assert!(
            std::fs::read_dir(&path).unwrap().next().is_none(),
            "the replacement gained nothing"
        );
    }

    /// The detached-controller `DriverSelection::External` credential step:
    /// with `endpoint_secrets` set, the installed provider's real credential
    /// is resolved from the admitted controller authority into the override's
    /// protected secret environment, never the public provider environment.
    #[test]
    fn external_provider_override_carries_the_controller_authority_credential() {
        use crate::capture::endpoint_profile::EndpointSecretProvider;
        use crate::model::wire::execution_error::EvalExecutionError;
        use aiperf_workloads::agent::api::environment::SecretValue;

        const CANARY: &str = "controller-authority-canary";
        const CONTAINER_VAR: &str = "ANTHROPIC_API_KEY";

        struct Authority;
        impl EndpointSecretProvider for Authority {
            fn resolve_for_endpoints(
                &self,
                _name: &aiperf_workloads::agent::api::environment::EnvName,
                _destinations: &[String],
            ) -> std::result::Result<SecretValue, EvalExecutionError> {
                Ok(SecretValue::new(CANARY))
            }
        }

        let config: EvalRunConfig = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": {
                "kind": "harbor", "lock": "l.json",
                "repositories": { "https://e.invalid/t.git": "/srv/t" },
                "max_source_bytes": 1048576, "max_source_entries": 100,
                "tasks": ["t"]
            },
            "endpoint_profiles": {
                "p": { "type": "messages",
                       "urls": ["https://model.example/v1"],
                       "model": "org/model", "streaming": true,
                       "api_key_env": "ControllerAuthorityUnitKey" }
            },
            "agent": { "kind": "external", "provider": "claude-code",
                       "limits": { "wall_time_seconds": 240.0 } },
            "sandbox": { "verifier_egress": "none" }
        }))
        .unwrap();
        config.validate().unwrap();

        let provider = external_provider_override(&config, &Authority, &credential_task()).unwrap();
        assert_eq!(
            provider.secret_environment[CONTAINER_VAR].exposed(),
            CANARY,
            "the authority credential reaches the protected secret environment"
        );
        assert!(
            !provider
                .environment
                .values()
                .any(|value| value.contains(CANARY)),
            "the credential never enters the public provider environment"
        );
        assert_eq!(
            provider.environment[crate::runs::external_agent::provider::INSTRUCTION_VARIABLE],
            "write answer.txt 42",
            "the task instruction rides the public provider environment"
        );
    }

    /// The session→services→spec handoff: the External session's resolved
    /// provider override is what the worker binds onto `TrialServices`
    /// (`svc.provider_environment_override = provider_override.as_ref()`), and
    /// that value is exactly what the Agent environment spec consumes. The
    /// credential lands only in the protected secret environment.
    #[test]
    fn external_session_provider_override_reaches_the_agent_environment_spec() {
        use aiperf_workloads::agent::api::environment::SecretValue;

        const CANARY: &str = "session-handoff-canary";
        const CONTAINER_VAR: &str = "ANTHROPIC_API_KEY";

        let mut environment = std::collections::BTreeMap::new();
        environment.insert(
            crate::runs::external_agent::provider::INSTRUCTION_VARIABLE.to_owned(),
            "write answer.txt 42".to_owned(),
        );
        let mut secret_environment = std::collections::BTreeMap::new();
        secret_environment.insert(CONTAINER_VAR.to_owned(), SecretValue::new(CANARY));
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
            std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let session = Session::External(Box::new(ExternalSession {
            provider_override: Some(crate::runs::trial::ProviderEnvironmentOverride {
                environment,
                secret_environment,
                control_secrets: Vec::new(),
            }),
            invocation: None,
            prepared_invocation: None,
            runtime: None,
            #[cfg(test)]
            fail_provider_publication: false,
            #[cfg(test)]
            fail_provider_observation: false,
            clock,
            terminal: std::cell::RefCell::new(None),
        }));

        // The worker's exact handoff: the session's override is what the
        // services carry.
        let provider_override = session.provider_environment_override().cloned();
        let bound = provider_override.as_ref();

        let task = credential_task();
        let spec =
            crate::runs::trial::agent_environment_spec(&task, "fixture-image", "public", bound);
        assert_eq!(
            spec.secret_environment[CONTAINER_VAR].exposed(),
            CANARY,
            "the session's credential reaches the Agent command's protected environment"
        );
        assert!(
            !spec
                .environment
                .values()
                .any(|value| value.contains(CANARY)),
            "the credential never enters the public environment"
        );
        assert_eq!(
            spec.environment[crate::runs::external_agent::provider::INSTRUCTION_VARIABLE],
            "write answer.txt 42",
            "the session's public provider environment reaches the spec"
        );
    }

    /// A minimal bound task for the credential-override test.
    fn credential_task() -> BoundHarborTask {
        use crate::execution::task::harbor::TaskManifest;
        use crate::model::wire::policy::PhaseNetwork;
        use aiperf_core::digest::artifact_digest::ArtifactDigest;

        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("environment")).unwrap();
        std::fs::create_dir(root.path().join("tests")).unwrap();
        std::fs::write(
            root.path().join("environment/fake-image.json"),
            br#"{"task":"t","files":{}}"#,
        )
        .unwrap();
        std::fs::write(root.path().join("tests/test.sh"), "#!/bin/sh\n").unwrap();
        let digest = ArtifactDigest::from_bytes(b"controller-authority-credential");
        BoundHarborTask::synthetic(
            TaskManifest {
                name: "t".into(),
                ordinal: 0,
                dataset_name: "fixture".into(),
                lock_sha256: "1".repeat(64),
                selection_sha256: "2".repeat(64),
                harbor_sha256: "3".repeat(64),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
                workdir: "/testbed".into(),
                user: None,
                verifier_user: None,
                environment: BTreeMap::new(),
                verifier_environment: BTreeMap::new(),
                resources: None,
                agent_network: PhaseNetwork::Public,
                verifier_network: PhaseNetwork::NoNetwork,
                agent_timeout: None,
                verifier_timeout: None,
            },
            "write answer.txt 42",
            root,
        )
    }
}
