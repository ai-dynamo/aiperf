// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One native trial engine: provision → Agent → quiesce → freeze → verify → close.
//!
//! Task effects use the shared factory/runtime on Docker and Kubernetes. Image
//! build/inspection remains an optional independent Docker service. Baseline,
//! freeze and apply scripts retain the same Git semantics on both transports;
//! patches and rewards use raw bounded transfers, never diagnostic stdout.
//! Fresh and authored in-place verification share the verifier and reward parser.
//! The guard/reaper is the sole cleanup owner; frozen state retains the exact
//! task generation and immutable pre-Agent phase contexts.
//!
//! Schema /1 preserves the early Agent deadline (installed setup has its own
//! allowance). Schema /2 activates once only after setup and baseline readiness;
//! provisioning, Harness work and verifier execution have independent bounds.

#[cfg(test)]
use aiperf_core::clock::test_util::frozen_clock;
#[cfg(test)]
use aiperf_core::clock::test_util::paused_clock;

// `crate::runs::prepared_oracle_program` is compiled once for this crate and
// names its trial items as `crate::runs::trial::...`; the eligibility, reporting
// reader and trial suites share that one module. Its scratch directories come
// from `aiperf_test_support::scratch`.

mod archive_normalize;
mod artifact;
pub mod commands;
pub mod eligibility;
#[cfg(any(test, feature = "fake-container-runtime"))]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "panic-lint ratchet: fake container runtime for tests and the opt-in fake-container-runtime feature, which clippy does not treat as test code"
)]
pub mod fake;
pub mod fresh_replay;
use crate::model::wire::artifact_capture::ArtifactCaptureSeal;
use crate::model::wire::artifact_transfer::{ArtifactTransferCause, ArtifactTransferIssue};
use crate::model::wire::fresh_replay::StepInputSeal;
use crate::model::wire::step::identity::StepKey;
pub use artifact::capture::{
    persist_raw_artifacts, persist_raw_artifacts_at, reload_raw_artifacts, reload_raw_artifacts_at,
    validate_captured_declarations,
};
pub use artifact::payload::{ArtifactKind, ArtifactMember, ArtifactMtime, ArtifactPayload};
pub use artifact::spool::ArtifactReader;
pub use artifact::tree::{write_declared_artifacts, write_declared_artifacts_at};
mod harbor_run;
mod healthcheck;
pub mod images;
mod native_task_prompt;
pub mod provision_diagnostic;
mod reference_solution;
#[cfg(test)]
mod shared_tests;
pub mod step_program;
pub mod step_witness;
mod summary;
mod transfers;
mod worker;

pub use harbor_run::{
    HarborArtifactLayout, harbor_plan_dataset, harbor_trial_fields, sandbox_labels,
    task_plan_dataset, task_runtime_plan, write_harbor_trial_artifacts,
    write_harbor_trial_artifacts_at,
};
pub use step_program::{
    LifecycleStepDriver, StepArtifactFreeze, StepDriveFactory, StepFreeze, StepProgramDriver,
    StepProgramError, StepProgramOutcome, StepVerificationOutcome, StepVerificationPublisher,
    StepVerificationSelection, StepWorkKind, execute_step_program,
};
pub use summary::{EvalRunSummary, ExternalCapture};
pub use worker::{HarborWorker, LocalProvider};

// Internal aliases of the run config and capture plane for this crate's
// `crate::runs::trial::` paths; consumers import `crate::capture` directly.
pub(crate) use crate::capture::run_config;
#[cfg(test)]
pub(crate) use aiperf_core::digest::artifact_digest::ArtifactDigest;

use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::rc::Rc;
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::clock::ClockDeadline;
#[cfg(test)]
use aiperf_core::model::agent::tool::ToolCall;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::api::environment::{
    AgentEnvironmentGuard, EnvLabel, EnvironmentOpenContext, EnvironmentReaper,
    ResolvedEnvironmentSpec,
};
#[cfg(test)]
use aiperf_workloads::agent::api::tool::ToolCallContext;
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use sha2::{Digest as _, Sha256};

use crate::docker::{
    validated_verifier_exit_status, verifier_command, verifier_script_permissions_command,
};
use crate::execution::contracts::execution::DockerRuntime;
#[cfg(test)]
use crate::execution::task::harbor::TaskManifest;
use crate::execution::task::harbor::{
    AgentEndpoint, BoundHarborTask, KEYLESS_BASE_URL_VARIABLE, VerifyStage,
};
use crate::execution::task::image::{
    ProvisionedTaskImage, TaskImage, build_task_image_observed, task_image_tag,
};
use crate::execution::task::policy::verification_authority;
#[cfg(test)]
use crate::execution::task::policy::{attempt_networks, phase_networks};
use crate::execution::{
    Deadline,
    task_runtime::{
        EvalTaskFactory, OpenTaskBudget, TaskAdmissionEvidence, TaskAdmissionRequest,
        TaskQuiescence, TaskRuntime, TaskWindowOwner,
    },
};
use crate::model::core::verification::VerificationAuthority;
use crate::model::report::classification::AdmissionFailure;
use crate::model::wire::execution_error::{EvalExecutionError, EvalExecutionPhase};
use crate::model::wire::plan::ArtifactSpec;
use crate::model::wire::policy::PhaseNetwork;
use crate::model::wire::policy::TrialNetworks;
#[cfg(test)]
use crate::model::wire::policy::VerifierEgress;
use crate::model::wire::policy::VerifyMode;
use crate::model::wire::task::protocol::CommandPurpose;
#[cfg(test)]
use crate::model::wire::task::protocol::MemberKind;
use crate::model::wire::task::runtime::{
    OwnedTaskIdentity, TaskCommandContext, TaskRole, TaskRuntimeError,
};
use crate::model::wire::task::topology::ComposeNetworkPolicy;
#[cfg(test)]
use crate::model::wire::task::topology::HarborComposeTopology;
use crate::model::wire::trial::record::NoRewardCause;
use crate::model::wire::trial::record::OrdinaryAgentFailure;
use crate::model::wire::trial::record::OrdinaryAgentFailureKind;
use crate::model::wire::trial::record::PatchApply;
use crate::model::wire::trial::record::StageFailure;
use crate::model::wire::trial::record::VerifyRecord;
use crate::model::wire::trial::record::reference_solution::ReferenceSolutionRecord;
use crate::model::wire::trial::stage::TrialStage;
use crate::runs::trial::commands::{command, harness_exec_bounded};
#[cfg(test)]
use crate::runs::trial::run_config::SandboxConfig;

/// The frozen-patch anomaly horizon: a patch larger than this is
/// frozen and verified like any other (Harbor has no patch cap — the
/// verifier grades the tree), but is labelled loud: a warn log plus
/// the suite worker's `PatchDocument::oversized` label in
/// `trial.json`. 4 MiB is the anomaly horizon; it labels,
/// never gates. A bound firing on a legitimate run is a bug.
pub const PATCH_ANOMALY_BYTES: u64 = 4 * 1024 * 1024;
/// The runner's wall stop lands this far before the dispatcher's terminal
/// Agent budget, so the session ends on its own wall limit rather than on
/// the dispatcher's budget refusal.
const WALL_STOP_GUARD: Duration = Duration::from_secs(2);
/// Bound on each harness command (base read, freeze, patch copy, apply).
const HARNESS_COMMAND_TIMEOUT: Duration = Duration::from_secs(300);
/// Where the freeze writes the patch inside the agent container.
const FREEZE_DIRECTORY: &str = "/tmp/aiperf-freeze";
/// Where the fresh verifier receives the patch.
const VERIFY_PATCH_PATH: &str = "/tmp/aiperf-trial.patch";
/// Where the oracle stage installs the task's `solution/` (Harbor's
/// `EnvironmentPaths.solution_dir`).
const ORACLE_SOLUTION_DIR: &str = "/solution";
/// The oracle's solution script, run by the agent's sandbox `bash` tool as
/// the task user in the workdir. Its output goes to a file outside the
/// workdir (never into the frozen patch, never into a record): it can carry
/// the reference solution. Prefers `bash -c <path>`, mirroring
/// `verifier_command`'s ENOEXEC contract: executing the script as a command
/// honors a valid shebang (and its options) through `execve`, while an
/// ENOEXEC script — pinned-corpus `solve.sh` files carry the canary comment
/// on line 1, so the `#!/bin/bash` on line 2 is dead — falls back to bash
/// interpretation instead of the invoking `/bin/sh` (dash on the swebench
/// images), which rejects `set -euo pipefail` with exit 2. A plain
/// `bash <path>` would instead force Bash source interpretation, breaking
/// valid non-bash shebangs and dropping shebang options. Minimal sh-only
/// images retain POSIX execution. Both paths must be plain, shell-safe
/// strings (no whitespace, quotes or `$`): `script` is re-parsed inside
/// `bash -c` and `log` interpolates bare; the call site passes fixed
/// literals.
fn oracle_solve_command(script: &str, log: &str) -> String {
    format!(
        "if command -v bash >/dev/null 2>&1; then DEBIAN_FRONTEND=noninteractive bash -c \"{script}\" > {log} 2>&1; else DEBIAN_FRONTEND=noninteractive {script} > {log} 2>&1; fi"
    )
}

/// Resolved per-trial inputs.
#[derive(Clone, Copy, Debug)]
pub struct TrialPlan {
    /// How the frozen patch is verified.
    pub verify: VerifyMode,
    /// The configured wall limit, else the task's `[agent].timeout_sec`.
    /// Absence means no authored Agent wall deadline.
    pub agent_budget: Option<Duration>,
    /// The phases' container networks ([`crate::execution::task::policy::attempt_networks`]).
    pub networks: TrialNetworks,
}

/// Provider-neutral phase policy; mechanisms own concrete network attachment.
const fn network_lease(network: PhaseNetwork) -> &'static str {
    match network {
        PhaseNetwork::Public => "unrestricted",
        PhaseNetwork::NoNetwork => "none",
    }
}

/// Complete trial-local replacement of the installed-provider layer. Task
/// literal environment stays independent; no bind-time model secret survives.
#[derive(Clone)]
pub struct ProviderEnvironmentOverride {
    /// Public provider configuration and instruction.
    pub environment: BTreeMap<String, String>,
    /// The provider's protected credential environment: on a detached
    /// controller the endpoint's real model credential, resolved from the
    /// admitted model Secret snapshot. It reaches the container only as the
    /// framed helper stdin overlay, never the Pod spec.
    pub secret_environment:
        BTreeMap<String, aiperf_workloads::agent::api::environment::SecretValue>,
    /// Resolved MCP credential provenance (Harbor's `MCPHeaderEnv.secrets`)
    /// carried with the wholesale replacement; consumers seed live masking
    /// and diagnostic scrubbing from exactly this set, never from carrier-name
    /// inference.
    pub control_secrets: Vec<aiperf_workloads::agent::api::environment::SecretValue>,
}

/// Passive observation of the original verifier command's confirmed exit.
/// This grants no reward, grading, cleanup or trial identity authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifierTerminalObservation {
    /// Original measurement-clock instant, not an allowance-clock timestamp.
    pub at_ns: i64,
    /// Exit status validated by the actual command owner.
    pub exit_status: i32,
}

/// The services one trial runs on (worker-local).
#[derive(Clone)]
pub struct TrialServices<'a> {
    /// Passive worker-local command-exit observation. Must return promptly;
    /// observer panic is isolated from grading and resource custody.
    pub verifier_terminal: Option<Rc<dyn Fn(VerifierTerminalObservation)>>,
    /// Native model agent consumes root MCP metadata and task-local skills.
    /// Installed/custom agents own their own registration and keep this false.
    pub native_task_prompt: bool,
    /// Runtime provider layer replacing both bind-time provider maps in full.
    pub provider_environment_override: Option<&'a ProviderEnvironmentOverride>,
    /// Trial-local persistence provenance; never a model/client credential source.
    pub persistence_secrets: Option<aiperf_core::model::exchange::redact::PersistenceSecrets>,
    /// Optional Docker image builder/inspector, never used for task operations.
    pub image_runtime: Option<Rc<dyn DockerRuntime>>,
    /// Original held Compose image DATA. The final Fresh consumer authenticates
    /// these bytes under original worker custody; no lookup, pull or build fills
    /// a missing value, and no ordinary workload admission depends on it.
    pub compose_image_payloads: Option<crate::execution::compose::images::ComposeImagePayloads>,
    /// The one shared task factory, over a worker-local effect mechanism.
    pub factory: &'a EvalTaskFactory,
    /// Exact caller-owned logical execution; physical task ids never stand in
    /// for this durable trial/repetition/verification identity.
    pub execution: Option<&'a crate::model::wire::task::runtime::TrialExecutionContext>,
    /// The trial's already-owned root directory; per-(generation, role)
    /// resource-custody journals are bound below its `custody/gen-<g>/<role>`
    /// children for compositions whose factory has no custody recorder of its
    /// own (the default Docker worker). `None` — including the task-ledger
    /// path, which records custody through its mechanism source — binds no
    /// recorder.
    pub custody_directory: Option<std::path::PathBuf>,
    /// Effective per-task allowances; None retains schema /1 current_v1.
    pub budgets: Option<&'a crate::model::wire::budget::ResolvedBudgets>,
    /// The worker's environment reaper (the dropped-guard backstop).
    pub reaper: &'a Rc<EnvironmentReaper>,
    /// Real measurements, transport bounds and resource lifecycle time.
    pub clock: &'a Rc<dyn Clock>,
    /// Worker-local native phase clock; it may exclude confirmed engine suspension.
    pub allowance_clock: &'a Rc<dyn Clock>,
    /// The run label every created container carries.
    pub label: &'a EnvLabel,
    /// The suite's `docker_ops` pool: bounds concurrent image
    /// builds and environment opens across the worker pool. `None` for the
    /// single-trial run.
    pub docker_ops: Option<&'a tokio::sync::Semaphore>,
    /// The suite's `verifiers` pool: bounds concurrent
    /// verifications across the worker pool. `None` for the single-trial
    /// run.
    pub verifiers: Option<&'a tokio::sync::Semaphore>,
}

/// The frozen workspace patch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrozenPatch {
    /// The `git diff --cached --binary <base_tree>` bytes (empty for no
    /// change).
    pub bytes: Vec<u8>,
    /// Lowercase hex SHA-256 of `bytes`.
    pub sha256: String,
    /// The provisioned baseline tree the patch is relative to; fresh
    /// verification applies it onto exactly this tree.
    pub base_tree: String,
}

/// Everything one trial produced.
#[derive(Clone, Debug)]
pub struct TrialRecord {
    /// Grading inputs selected before agent work; absent for failed admission.
    pub verification_authority: Option<VerificationAuthority>,
    /// The pinned task image ID both containers ran.
    pub image_id: Option<String>,
    /// The workdir the agent environment ran with, observed once at provision
    /// from the exact pinned image (an authored workdir binds the manifest
    /// value instead). Carried so the trial's durable record reuses this
    /// observation: the pinned image ID is immutable, so re-inspecting it at
    /// record time can never refine the value, only lose it to an inspection
    /// timeout. Absent when the trial failed before the observation ran,
    /// and on verify-only reruns, which provision no agent environment.
    pub effective_workdir: Option<String>,
    /// The emulation the daemon ran the provisioned task image under, observed
    /// after its acquisition ([`provision_task_image`]); `None` runs natively.
    /// The plan's environment disclosure records the suite-start observation
    /// (a prepared image's ledger row); this is the trial's own evidence.
    pub image_emulation: Option<crate::execution::task::image::ImageEmulation>,
    /// Actual independent verifier image, absent when verification inherits the agent image.
    pub verifier_image_id: Option<String>,
    /// Validated immutable verifier selection sealed before agent work; not evidence it executed.
    pub selected_verifier_image_id: Option<String>,
    /// The task work tree's HEAD commit at provision (provenance).
    pub base_commit: Option<String>,
    /// The provisioned work tree's Git tree ID: the baseline the freeze
    /// diffed against (`ProvisionedBaseline`).
    pub base_tree: Option<String>,
    /// The agent session's outcome, when the agent stage ran.
    pub agent: Option<AgentOutcome>,
    /// Actual reference-work observation, never a fabricated Agent session.
    /// Absent before reference selection or on an Agent route.
    pub reference_solution: Option<ReferenceSolutionRecord>,
    /// Original producer-classified ordinary Agent failure, independent of grading.
    pub agent_failure: Option<OrdinaryAgentFailure>,
    /// Validated terminal reporting facts; never live process or grading authority.
    pub external_terminal: Option<crate::model::wire::external_agent::ExternalTerminalRecord>,
    /// The frozen patch, when the freeze ran.
    pub patch: Option<FrozenPatch>,
    /// Qualified original baseline DATA, separate from Di/Bi and live custody.
    pub fresh_replay: Option<fresh_replay::FreshReplayInput>,
    /// The verification terminal.
    pub verification: VerifyRecord,
    /// Actual later stage failures retained alongside the original primary failure.
    /// These observations grant no admission or physical-cleanup authority.
    pub secondary_stage_failures: Vec<StageFailure>,
    /// The verifier's bounded, redacted stdout and stderr.
    pub verifier_output: Option<(Vec<u8>, Vec<u8>)>,
    /// Diagnostic verifier files, never agent inputs or regrade authority.
    pub verifier_artifact: Option<CollectedArtifact>,
    /// Errors from guarded task close or caller-owned capture release. An error
    /// does not prove exact-generation cleanup; optional suite-provider sweeps
    /// run outside this trial.
    pub teardown_errors: Vec<String>,
    /// Original declared captures from any agent route, retained as untrusted evidence.
    pub artifacts: Vec<CollectedArtifact>,
    /// Private transfer observations, separate from sealed original captures.
    /// These observations never authorize replay or enter public results.
    pub artifact_transfer: Vec<ArtifactTransferIssue>,
    /// Installed-provider setup evidence; absent for native/custom agents.
    pub provider_setup: Option<crate::execution::environment::provider_setup::ProviderSetupRecord>,
    /// A classified provisioning failure's bounded redacted provider
    /// diagnostic, task-private and in-memory only: the suite persists it as
    /// the fixed-leaf file beside `verify-<n>/verification.json` and links it
    /// by name; it never enters the stage-failure reason, the shared log, or
    /// any serialized record. The protected carrier keeps the content out of
    /// this record's derived `Debug`.
    pub provision_diagnostic: Option<provision_diagnostic::TaskPrivateDiagnostic>,
}

impl TrialRecord {
    /// A stage-failed terminal record (no agent outcome, no patch).
    pub fn failed(stage: TrialStage, reason: impl Into<String>) -> Self {
        Self {
            verification_authority: None,
            provider_setup: None,
            image_id: None,
            effective_workdir: None,
            image_emulation: None,
            verifier_image_id: None,
            selected_verifier_image_id: None,
            base_commit: None,
            base_tree: None,
            agent: None,
            agent_failure: None,
            reference_solution: None,
            external_terminal: None,
            patch: None,
            fresh_replay: None,
            verification: VerifyRecord::Failed(StageFailure {
                stage,
                reason: reason.into(),
                admission: None,
            }),
            verifier_output: None,
            verifier_artifact: None,
            secondary_stage_failures: Vec::new(),
            teardown_errors: Vec::new(),
            artifacts: Vec::new(),
            artifact_transfer: Vec::new(),
            provision_diagnostic: None,
        }
    }

    /// A stage-failed terminal record from a typed execution error, retaining
    /// the error's task-private provisioning diagnostic (when its classified
    /// failure carries one) for trial-private artifact persistence while the
    /// public reason stays the content-free `Display`.
    pub fn failed_from_error(stage: TrialStage, error: &EvalExecutionError) -> Self {
        let mut record = Self::failed(stage, error.to_string());
        record.provision_diagnostic =
            provision_diagnostic::classified_task_private_diagnostic(error);
        record
    }

    fn retain_later_failure(&mut self, failure: StageFailure) {
        if matches!(self.verification, VerifyRecord::Failed(_)) {
            self.secondary_stage_failures.push(failure);
        } else {
            self.verification = VerifyRecord::Failed(failure);
        }
    }

    /// A provision-failed record for unit tests outside this crate (test
    /// builds and the `test-support` feature only).
    #[cfg(any(test, feature = "test-util"))]
    pub fn failed_for_tests() -> Self {
        Self::failed(TrialStage::Provision, "test")
    }

    /// The scalar reward under the verification record's original semantics.
    pub fn reward(&self) -> Option<f64> {
        self.verification.reward()
    }
}

/// The result of a trial's Provision → Agent → Freeze stages.
///
/// Both payloads are boxed to keep the worker's stage handoff and async future
/// bounded to pointer-sized variants, rather than embedding large evidence and
/// custody records on its stack. Allocation occurs only at stage boundaries.
pub enum AgentStage {
    /// The trial ended before verification: a provision failure, a stop
    /// that needs no verification, or a freeze failure.
    Terminal(Box<TrialRecord>),
    /// The workspace is frozen; verification remains.
    Frozen(Box<FrozenTrial>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AgentCompletion {
    Freeze,
    CollectTerminal,
    CloseTerminal,
}

// The original guard and proof stay lower-owned while the same application
// receiver archives and retires, including on terminal/cancelled Agent returns.
enum PendingAgentStage {
    Terminal(Box<TrialRecord>),
    Quiesced {
        opened: Box<OpenedTrial>,
        quiescence: Box<TaskQuiescence>,
        completion: AgentCompletion,
    },
}

/// Read-only original observations after proven Agent quiescence, before capture
/// collection or freeze. This view grants no runtime or continuation authority.
pub struct QuiescedAgentCapture<'a> {
    record: &'a TrialRecord,
    quiescence: &'a TaskQuiescence,
    verification: StepVerificationSelection,
}

/// The completed-step settlement disposition, minted only by an actual
/// Shared grade, an actual Separate snapshot grade, or an explicit
/// clean-disabled skip — never by a failure record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SettledDisposition {
    /// The step's original state was graded.
    Graded,
    /// The step closed cleanly with verification explicitly disabled.
    DisabledClean,
}

/// A step closed cleanly without any verifier effects by explicit disabled
/// selection, retaining the exact original custody. This is neither durable
/// step closure nor a grade.
pub struct DisabledCleanStep {
    frozen: FrozenTrial,
}

/// Original output custody and per-ordinal selections for an Oracle program.
/// Each publication port must durably retain its actual evidence; this context
/// supplies no runtime, Harness or reconstructed continuation authority.
pub struct OracleProgramContext<'a> {
    /// Exact key-bound plan for every actual retained prepared binding.
    pub plans: &'a [TrialPlan],
    /// Original held capture directory for every authored ordinal.
    pub step_directories: &'a [std::fs::File],
    /// Original trial identity selected by the output owner.
    pub trial: &'a crate::model::wire::trial::identity::TrialKey,
    /// Digest of the complete selected program and timing/policy inputs.
    pub plan_digest: &'a str,
    /// Descriptor of the ordered selected verification definitions.
    pub verifier: aiperf_core::digest::artifact_digest::ArtifactDigest,
    /// Actual durable capture-seal owner.
    pub freeze: &'a mut dyn StepArtifactFreeze,
    /// Actual durable verification-witness owner.
    pub publisher: &'a mut dyn StepVerificationPublisher,
    /// Actual durable step closure owner.
    pub sink: &'a mut dyn crate::model::wire::step::identity::StepClosureSink,
    /// Original predecessor and final-Separate Agent-close publication owner.
    pub lifecycle: &'a mut dyn OracleProgramPublication,
}

/// Publishes genuine Oracle lifecycle observations under original output custody.
#[async_trait::async_trait(?Send)]
pub trait OracleProgramPublication {
    /// Retains the completed predecessor before any successor preparation.
    async fn publish_completed(
        &mut self,
        successor: &crate::model::wire::plan::BenchmarkStepPlan,
        record: &TrialRecord,
        original: &crate::execution::task::harbor::OriginalHarborStep,
        identity: &OwnedTaskIdentity,
    ) -> Result<(), StageFailure>;

    /// Durably records actual original Agent closure before final fresh grading.
    async fn agent_closed(
        &mut self,
        step: &crate::model::wire::plan::BenchmarkStepPlan,
        closed: ClosedAgentForFreshVerify<'_>,
    ) -> Result<(), FreshVerifyPublicationError>;
}

impl FrozenTrial {
    /// Close one program step cleanly without any verifier effects, minting
    /// the typed clean-disabled boundary over the retained original custody.
    /// Only an explicit disabled selection (the driver selects it before any
    /// verifier effect) with an ordinarily completed agent stage and live
    /// original custody mints it: the record keeps `NotRun` and an absent
    /// reward, never a fabricated zero, and no verifier staging, provider,
    /// open or command effects run. A step whose agent stage did not
    /// complete ordinarily closes original custody and returns the settled
    /// record instead — a retained failure without a verifier result stops
    /// the program (pinned Harbor c3cc0d2e).
    pub async fn skip_disabled_step(self) -> Result<DisabledCleanStep, Box<TrialRecord>> {
        // Session policy stops (including a settled content-filter refusal)
        // are not exception provenance. Only the separate observed-failure fact
        // distinguishes an ordinary exception from a clean returned session.
        let clean_agent = self.terminal_evidence.is_some()
            || self
                .record
                .agent
                .as_ref()
                .is_some_and(|outcome| outcome.stop.needs_verification());
        if self.resource.verification_selection != StepVerificationSelection::Disabled
            || !clean_agent
            || self.record.agent_failure.is_some()
            || matches!(self.record.verification, VerifyRecord::Failed { .. })
        {
            return Err(Box::new(self.close_unverified().await));
        }
        Ok(DisabledCleanStep { frozen: self })
    }
}

impl AgentCompletion {
    fn observe_cancellation(
        &mut self,
        record: &mut TrialRecord,
        cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
    ) {
        if cancellation.is_some_and(|latch| latch.source().is_some()) {
            *self = Self::CloseTerminal;
            if !matches!(record.verification, VerifyRecord::Failed(_)) {
                record.verification = VerifyRecord::NotRun {};
            }
        }
    }

    fn retain_cleanup_failure(self, record: &mut TrialRecord, failure: StageFailure) {
        if self == Self::CloseTerminal && matches!(record.verification, VerifyRecord::NotRun { .. })
        {
            record.secondary_stage_failures.push(failure);
        } else {
            record.retain_later_failure(failure);
        }
    }
}

impl PendingAgentStage {
    async fn finish(
        self,
        task: &BoundHarborTask,
        svc: &TrialServices<'_>,
        cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
    ) -> AgentStage {
        match self {
            Self::Terminal(record) => AgentStage::Terminal(record),
            Self::Quiesced {
                mut opened,
                quiescence,
                mut completion,
            } => {
                completion.observe_cancellation(&mut opened.record, cancellation);
                // Any necessary original application capture precedes this boundary.
                // Retire registered controls left by a dropped preparation owner
                // using this exact runtime/q, never a reconstructed root handle.
                if let Err(error) = opened
                    .task
                    .retire_private_resources(
                        &quiescence,
                        &Deadline::from_timeout(svc.clock.clone(), Duration::from_secs(60)),
                    )
                    .await
                {
                    completion.observe_cancellation(&mut opened.record, cancellation);
                    completion.retain_cleanup_failure(
                        &mut opened.record,
                        StageFailure {
                            stage: TrialStage::Freeze,
                            reason: error.to_string(),
                            admission: None,
                        },
                    );
                    return AgentStage::Terminal(Box::new(opened.close().await));
                }
                if completion == AgentCompletion::Freeze {
                    return freeze_stage(task, svc, *opened, Some(*quiescence), cancellation).await;
                }
                if let Err(error) = opened
                    .task
                    .validate_quiesced_resources(
                        &quiescence,
                        &Deadline::from_timeout(svc.clock.clone(), Duration::from_secs(60)),
                    )
                    .await
                {
                    completion.observe_cancellation(&mut opened.record, cancellation);
                    completion.retain_cleanup_failure(
                        &mut opened.record,
                        StageFailure {
                            stage: TrialStage::Freeze,
                            reason: error.to_string(),
                            admission: None,
                        },
                    );
                } else {
                    completion.observe_cancellation(&mut opened.record, cancellation);
                    if completion == AgentCompletion::CollectTerminal
                        && let Err(error) =
                            collect_agent_artifacts(task, svc, &mut opened, cancellation).await
                    {
                        opened.record.retain_later_failure(StageFailure {
                            stage: TrialStage::Freeze,
                            reason: error.to_string(),
                            admission: None,
                        });
                    }
                }
                if !matches!(opened.record.verification, VerifyRecord::Failed(_)) {
                    opened.record.verification = VerifyRecord::NotRun {};
                }
                AgentStage::Terminal(Box::new(opened.close().await))
            }
        }
    }

    async fn capture_and_finish<S>(
        self,
        task: &BoundHarborTask,
        svc: &TrialServices<'_>,
        cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
        state: &mut S,
        capture: impl AsyncFnOnce(&mut S, QuiescedAgentCapture<'_>) -> Result<(), StageFailure>,
    ) -> AgentStage {
        match self {
            Self::Terminal(record) => AgentStage::Terminal(record),
            Self::Quiesced {
                mut opened,
                quiescence,
                mut completion,
            } => {
                completion.observe_cancellation(&mut opened.record, cancellation);
                if let Err(error) = opened
                    .task
                    .validate_quiescence(
                        &quiescence,
                        &Deadline::from_timeout(svc.clock.clone(), Duration::from_secs(60)),
                    )
                    .await
                {
                    completion.observe_cancellation(&mut opened.record, cancellation);
                    completion.retain_cleanup_failure(
                        &mut opened.record,
                        StageFailure {
                            stage: TrialStage::Freeze,
                            reason: error.to_string(),
                            admission: None,
                        },
                    );
                    return AgentStage::Terminal(Box::new(opened.close().await));
                }
                completion.observe_cancellation(&mut opened.record, cancellation);
                let observations = QuiescedAgentCapture {
                    record: &opened.record,
                    quiescence: &quiescence,
                    verification: opened.resource.verification_selection,
                };
                if let Err(failure) = capture(state, observations).await {
                    completion.retain_cleanup_failure(&mut opened.record, failure);
                    return AgentStage::Terminal(Box::new(opened.close().await));
                }
                Self::Quiesced {
                    opened,
                    quiescence,
                    completion,
                }
                .finish(task, svc, cancellation)
                .await
            }
        }
    }
}

impl QuiescedAgentCapture<'_> {
    /// Actual retained observations, including an absent callback outcome.
    pub fn record(&self) -> &TrialRecord {
        self.record
    }

    /// Original physical generation whose Agent command window is quiescent.
    pub fn identity(&self) -> &OwnedTaskIdentity {
        self.quiescence.identity()
    }

    /// Verification selection retained by the original resource owner.
    pub fn verification_selection(&self) -> StepVerificationSelection {
        self.verification
    }
}

impl DisabledCleanStep {
    /// The original completed step's observations; its verification stayed
    /// `NotRun` and its reward is absent, never a fabricated zero.
    pub fn record(&self) -> &TrialRecord {
        &self.frozen.record
    }

    /// Finish without continuation through the original cleanup owner.
    pub async fn close(self) -> TrialRecord {
        VerifiedSharedStep {
            frozen: self.frozen,
            settled: SettledDisposition::DisabledClean,
        }
        .close()
        .await
    }

    /// Admit the successor over this cleanly disabled step's retained custody
    /// (the same admission as a graded predecessor; pinned Harbor c3cc0d2e:
    /// a globally disabled
    /// verifier produces no result and no exception, and the program
    /// continues). The minted disposition is the only admission authority.
    #[allow(clippy::too_many_arguments)]
    pub async fn run_successor<F: StepDriveFactory>(
        self,
        task: &BoundHarborTask,
        plan: TrialPlan,
        verification: StepVerificationSelection,
        svc: &TrialServices<'_>,
        cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
        step: &crate::model::wire::plan::BenchmarkStepPlan,
        factory: &mut F,
    ) -> SharedStepOutcome {
        VerifiedSharedStep {
            frozen: self.frozen,
            settled: SettledDisposition::DisabledClean,
        }
        .run_successor(task, plan, verification, svc, cancellation, step, factory)
        .await
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_agent_stage_pending(
    task: &BoundHarborTask,
    plan: TrialPlan,
    svc: &TrialServices<'_>,
    custody_root: Option<&std::fs::File>,
    cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
    external: Option<ExternalDriverRequest>,
    work: StepWorkKind,
    agent: impl AsyncFnOnce(
        Rc<dyn ToolDispatcher>,
        Option<u64>,
        Option<ClockDeadline>,
        Option<String>,
        Option<crate::execution::task_runtime::PreparedExternalDriverCommand>,
        Rc<TaskRuntime>,
    ) -> AgentPhaseOutcome,
    verification: StepVerificationSelection,
    is_program: bool,
) -> PendingAgentStage {
    let task_name = task.manifest.name.as_str();
    tracing::debug!(task = task_name, stage = ?TrialStage::Provision, "trial stage started");
    tracing::info!(
        target: aiperf_core::config::logging::FILE_ONLY_TARGET,
        task = task_name,
        "provisioning the task image and agent environment"
    );
    let provision_started_ns = svc.clock.now_ns();
    let opened = match provision_stage(
        task,
        plan,
        verification,
        svc,
        custody_root,
        match (work, external.as_ref()) {
            (StepWorkKind::ReferenceSolution, None) => ProvisionPurpose::ReferenceSolution,
            (StepWorkKind::Agent, Some(request)) => ProvisionPurpose::Terminal(request),
            (StepWorkKind::Agent, None) => ProvisionPurpose::Agent,
            (StepWorkKind::ReferenceSolution, Some(_)) => {
                return PendingAgentStage::Terminal(Box::new(TrialRecord::failed(
                    TrialStage::Oracle,
                    "reference solution cannot consume a terminal Driver capability",
                )));
            }
        },
        is_program.then_some(ProgramCapture { cancellation }),
    )
    .await
    {
        Ok(opened) => {
            tracing::debug!(
                task = task_name,
                stage = ?TrialStage::Provision,
                elapsed = ?Duration::from_nanos(
                    u64::try_from(svc.clock.now_ns().saturating_sub(provision_started_ns))
                        .unwrap_or(0)
                ),
                "trial stage finished"
            );
            opened
        }
        Err(record) => {
            tracing::warn!(
                task = task_name,
                stage = ?TrialStage::Provision,
                elapsed = ?Duration::from_nanos(
                    u64::try_from(svc.clock.now_ns().saturating_sub(provision_started_ns))
                        .unwrap_or(0)
                ),
                verification = ?record.verification,
                "trial stage failed"
            );
            return PendingAgentStage::Terminal(record);
        }
    };

    tracing::debug!(task = task_name, stage = ?TrialStage::Agent, "trial stage started");
    let agent_started_ns = svc.clock.now_ns();
    // Keep the post-provision stage out of this future's inline state: nesting
    // both large stage futures also multiplies stack temporaries in their callers.
    let stage = Box::pin(execute_opened_agent_stage(
        task,
        svc,
        cancellation,
        external,
        opened,
        work,
        agent,
    ))
    .await;
    let agent_elapsed = Duration::from_nanos(
        u64::try_from(svc.clock.now_ns().saturating_sub(agent_started_ns)).unwrap_or(0),
    );
    // Agent execution and quiescence failures retain their terminal stage;
    // log once here. Collection and freeze follow the receiver boundary.
    if let PendingAgentStage::Terminal(record) = &stage
        && let VerifyRecord::Failed(failure) = &record.verification
    {
        tracing::warn!(
            task = task_name,
            stage = ?failure.stage,
            reason = %failure.reason,
            "trial stage failed"
        );
    }
    tracing::debug!(
        task = task_name,
        stage = ?TrialStage::Agent,
        elapsed = ?agent_elapsed,
        "trial stage finished"
    );
    stage
}

async fn quiesce_agent_for_capture(
    svc: &TrialServices<'_>,
    opened: &OpenedTrial,
) -> Result<TaskQuiescence, TaskRuntimeError> {
    opened
        .task
        .quiesce_agent(&Deadline::from_timeout(
            svc.clock.clone(),
            Duration::from_secs(60),
        ))
        .await
}

async fn collect_agent_artifacts(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    opened: &mut OpenedTrial,
    cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
) -> Result<(), TaskRuntimeError> {
    if !task.inputs.declared_artifacts().is_empty() {
        opened.record.artifacts = collect_declared_artifacts(
            &opened.task,
            &opened.contexts.harness,
            svc,
            task.inputs.declared_artifacts(),
            cancellation,
            opened.record.verification_authority == Some(VerificationAuthority::LiveEnvironment),
        )
        .await?;
    }
    Ok(())
}

/// Borrowed original inputs after successful explicit Agent closure, before fresh verification.
/// This view cannot recreate a Driver, runtime, settlement or frozen trial.
pub struct ClosedAgentForFreshVerify<'a> {
    record: &'a TrialRecord,
    identity: &'a OwnedTaskIdentity,
    execution: Option<&'a crate::model::wire::task::runtime::TrialExecutionContext>,
    authority: VerificationAuthority,
    network: PhaseNetwork,
}

impl ClosedAgentForFreshVerify<'_> {
    /// Original frozen observations, not a reconstructed trial.
    pub fn record(&self) -> &TrialRecord {
        self.record
    }
    /// Exact original physical Agent generation whose explicit close succeeded.
    pub fn identity(&self) -> &OwnedTaskIdentity {
        self.identity
    }
    /// Original logical execution when supplied by the owning caller.
    pub fn execution(&self) -> Option<&crate::model::wire::task::runtime::TrialExecutionContext> {
        self.execution
    }
    /// Selected independent grading-input kind; never live-environment authority.
    pub fn authority(&self) -> VerificationAuthority {
        self.authority
    }
    /// Effective original fresh-verifier network.
    pub fn network(&self) -> PhaseNetwork {
        self.network
    }
}

/// Required pre-verification publication failed; diagnostics never carry private storage paths.
#[derive(Debug)]
pub struct FreshVerifyPublicationError;

impl std::fmt::Display for FreshVerifyPublicationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("original Agent closure publication failed")
    }
}
impl std::error::Error for FreshVerifyPublicationError {}

/// A trial whose patch is frozen and whose verification has not run. It
/// still owns the agent environment, which the in-place verifier uses and
/// which `run_verify_stage` closes; dropping it unverified hands the
/// environment to the reaper (the guard's backstop).
pub struct FrozenTrial {
    resource: RetainedTrialResource,
    record: TrialRecord,
    // Original validated evidence remains private through freeze and verification.
    terminal_evidence: Option<ExternalTerminalCompletion>,
    task: Rc<TaskRuntime>,
    identity: OwnedTaskIdentity,
    contexts: PhaseContexts,
    quiescence: TaskQuiescence,
    // Original held step directory, retained only by successful seal binding.
    // Resource journals use this namespace, never an inferred execution generation.
    verifier_custody: Option<std::fs::File>,
    diagnostic_values: aiperf_core::model::exchange::redact::SecretValues,
}

impl FrozenTrial {
    /// The trial so far: image, base commit, agent outcome and patch.
    pub fn record(&self) -> &TrialRecord {
        &self.record
    }

    /// Reload the original sealed capture after its outer control record is durable.
    /// The frozen declarations and their order remain the task-input binding.
    pub fn bind_captured_artifacts(
        &mut self,
        trial_dir: &std::path::Path,
        expected: &ArtifactCaptureSeal,
    ) -> std::io::Result<()> {
        self.bind_captured_values(reload_raw_artifacts(trial_dir, expected)?)
    }

    /// Rebinds the original sealed capture through held trial-directory custody.
    pub fn bind_captured_artifacts_at(
        &mut self,
        trial_dir: &std::fs::File,
        expected: &ArtifactCaptureSeal,
    ) -> std::io::Result<()> {
        let custody = trial_dir.try_clone()?;
        self.bind_captured_values(reload_raw_artifacts_at(trial_dir, expected)?)?;
        self.verifier_custody = Some(custody);
        Ok(())
    }

    async fn bind_fresh_step_inputs_at(
        &mut self,
        task: &BoundHarborTask,
        svc: &TrialServices<'_>,
        cancellation: Option<&CancelLatch>,
        key: &StepKey,
        directory: &std::fs::File,
        expected: &StepInputSeal,
    ) -> Result<(), String> {
        let cancelled = || cancellation.is_some_and(|latch| latch.source().is_some());
        if cancelled() {
            return Err("qualified replay binding cancelled".into());
        }
        if !self.resource.original_step.is_bound_to(task)
            || self.task.identity() != self.identity
            || task.verifier.is_some()
            || self.record.verification_authority != Some(VerificationAuthority::FrozenPatch)
        {
            return Err("qualified replay requires original FrozenPatch source custody".into());
        }
        self.task
            .validate_quiesced_resources(
                &self.quiescence,
                &Deadline::from_timeout(svc.clock.clone(), Duration::from_secs(60)),
            )
            .await
            .map_err(|error| error.to_string())?;
        if cancelled() {
            return Err("qualified replay binding cancelled".into());
        }
        let patch = self
            .record
            .patch
            .as_ref()
            .ok_or("original window delta missing")?;
        let captured = self
            .resource
            .baseline_capture
            .as_ref()
            .ok_or("original window baseline custody missing")?
            .input_for(&self.task, task, patch)
            .map_err(|error| error.to_string())?;
        captured
            .check_record(&self.record)
            .map_err(|error| error.to_string())?;
        if self
            .record
            .fresh_replay
            .as_ref()
            .is_none_or(|data| !captured.same_input(data))
        {
            return Err("qualified replay differs from original window capture".into());
        }
        let custody = directory
            .try_clone()
            .map_err(|_| "retaining original replay input custody")?;
        let input = directory
            .try_clone()
            .map_err(|_| "retaining replay reader custody")?;
        let expected = expected.clone();
        let bound = task.clone();
        let key = key.clone();
        let patch = patch.clone();
        let image_id = self
            .record
            .image_id
            .clone()
            .ok_or("original replay image missing")?;
        let workdir = self
            .record
            .effective_workdir
            .clone()
            .ok_or("original replay scope missing")?;
        let commit = self
            .record
            .base_commit
            .clone()
            .ok_or("original baseline HEAD missing")?;
        let binding = artifact::io::run(svc.reaper, move || {
            let replay_seal = expected
                .fresh_replay
                .as_ref()
                .ok_or("qualified replay seal missing")?;
            let replay = fresh_replay::reload_fresh_replay_at_inner(
                &input,
                replay_seal,
                fresh_replay::FreshReplayAdmission {
                    step: &key,
                    task: &bound,
                    image_id: &image_id,
                    effective_workdir: &workdir,
                    base_commit: &commit,
                    patch: &patch,
                },
            )
            .map_err(|error| error.to_string())?;
            let artifacts = reload_raw_artifacts_at(&input, &expected.artifacts)
                .map_err(|error| error.to_string())?;
            Ok((replay, artifacts))
        });
        let (replay, artifacts) = if let Some(latch) = cancellation {
            tokio::select! {
                biased;
                result = binding => result,
                _ = latch.token().cancelled() => return Err("qualified replay binding cancelled".into()),
            }
        } else {
            binding.await
        }?;
        if cancelled() {
            return Err("qualified replay binding cancelled".into());
        }
        if !captured.same_input(&replay) {
            return Err("sealed replay differs from original window capture".into());
        }
        self.bind_captured_values(artifacts)
            .map_err(|error| error.to_string())?;
        self.record.fresh_replay = Some(replay);
        self.verifier_custody = Some(custody);
        Ok(())
    }

    fn bind_captured_values(&mut self, artifacts: Vec<CollectedArtifact>) -> std::io::Result<()> {
        if artifacts.len() != self.record.artifacts.len()
            || artifacts
                .iter()
                .zip(&self.record.artifacts)
                .any(|(captured, frozen)| captured.declaration != frozen.declaration)
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "sealed artifact declarations differ from the frozen task inputs",
            ));
        }
        self.record.artifacts = artifacts;
        Ok(())
    }

    /// The patch consumed by explicit Fresh comparison; absent for Harbor grading.
    pub fn patch(&self) -> Option<&FrozenPatch> {
        self.record.patch.as_ref()
    }

    /// Closes the agent environment and returns the record without verifying:
    /// no verifier runs on any network. The verification stays `NotRun`.
    pub async fn close_unverified(mut self) -> TrialRecord {
        self.resource.close(&mut self.record).await;
        self.record
    }
}

/// A completed program step retaining original Agent physical and quiescence
/// custody. This is neither durable step closure nor permission to admit a
/// successor.
pub struct VerifiedSharedStep {
    frozen: FrozenTrial,
    /// The privately minted settlement the successor admission validates.
    settled: SettledDisposition,
}

impl VerifiedSharedStep {
    /// The original completed step's observations and grade.
    pub fn record(&self) -> &TrialRecord {
        &self.frozen.record
    }

    /// Finish without continuation through the original cleanup owner.
    pub async fn close(mut self) -> TrialRecord {
        self.frozen.resource.close(&mut self.frozen.record).await;
        self.frozen.record
    }
}

impl FrozenTrial {
    /// Grade original Shared live state without consuming its window boundary.
    /// Failure closes original custody; successful grading alone is not durable closure.
    pub async fn verify_shared_step(
        self,
        task: &BoundHarborTask,
        svc: &TrialServices<'_>,
        cancellation: Option<&CancelLatch>,
    ) -> Result<VerifiedSharedStep, Box<TrialRecord>> {
        let FrozenTrial {
            mut resource,
            mut record,
            terminal_evidence,
            task: agent_task,
            identity,
            contexts,
            quiescence,
            verifier_custody,
            diagnostic_values,
        } = self;
        if !resource.original_step.is_bound_to(task)
            || agent_task.identity() != identity
            || task.verifier.is_some()
            || record.verification_authority != Some(VerificationAuthority::LiveEnvironment)
        {
            record.verification = stage_failed(
                TrialStage::Verify,
                "retained Shared verification requires original live source selection",
            );
            resource.close(&mut record).await;
            return Err(Box::new(record));
        }
        let key = VerifyStage::enter();
        let verifier_timeout =
            crate::execution::task::timing::verifier_allowance(task.verifier_timeout());
        if verifier_timeout.is_zero() {
            record.verification = stage_failed(
                TrialStage::Verify,
                EvalExecutionError::Timeout {
                    phase: EvalExecutionPhase::Verifier,
                    timeout: verifier_timeout,
                }
                .to_string(),
            );
            resource.close(&mut record).await;
            return Err(Box::new(record));
        }
        // The program executor retains this future after operator shutdown so
        // its original cleanup owner can settle. Match singleton verification:
        // stop waiting for the verifier, then close that same original resource
        // instead of leaving its command parked behind the cancellation latch.
        let verification = {
            let verification = verify_live_window(
                task,
                svc,
                &key,
                &agent_task,
                &contexts,
                verifier_timeout,
                cancellation,
                &mut record,
            );
            tokio::pin!(verification);
            let cancelled = async {
                if let Some(latch) = cancellation {
                    latch.cancelled().await;
                } else {
                    std::future::pending::<()>().await;
                }
            };
            tokio::select! {
                biased;
                _ = cancelled => None,
                result = verification => Some(result),
            }
        };
        match verification {
            Some(Ok(())) => {}
            Some(Err(error)) => {
                record.verification = stage_failed(TrialStage::Verify, error.to_string());
                resource.close(&mut record).await;
                return Err(Box::new(record));
            }
            None => {
                record.verification = VerifyRecord::NotRun {};
                resource.close(&mut record).await;
                return Err(Box::new(record));
            }
        }
        if !matches!(record.verification, VerifyRecord::Verified { .. }) {
            resource.close(&mut record).await;
            return Err(Box::new(record));
        }
        Ok(VerifiedSharedStep {
            frozen: FrozenTrial {
                resource,
                record,
                terminal_evidence,
                task: agent_task,
                identity,
                contexts,
                quiescence,
                verifier_custody,
                diagnostic_values,
            },
            settled: SettledDisposition::Graded,
        })
    }

    /// Grade one program step's frozen snapshot in the step's independent
    /// verifier environment (authored Separate mode), retaining the original
    /// agent custody for continuation: unlike the singleton close-then-verify
    /// order, a non-final step's main environment is not stopped (pinned
    /// Harbor c3cc0d2e). The original sealed capture
    /// is rebound through the held trial-directory custody before grading,
    /// never from a later workspace. The final Separate step is not driven
    /// here: it closes through the original `run_verify_stage` so the
    /// original Agent is proven closed before fresh verifier effects.
    #[allow(clippy::too_many_arguments)]
    pub async fn verify_separate_step(
        mut self,
        task: &BoundHarborTask,
        svc: &TrialServices<'_>,
        cancellation: Option<&CancelLatch>,
        trial_dir: &std::fs::File,
        expected: &ArtifactCaptureSeal,
        verifier_network: PhaseNetwork,
    ) -> Result<VerifiedSharedStep, Box<TrialRecord>> {
        // Rebind the original sealed capture through the held custody before
        // any grading.
        if let Err(error) = self.bind_captured_artifacts_at(trial_dir, expected) {
            self.record.verification = stage_failed(TrialStage::Verify, error.to_string());
            self.resource.close(&mut self.record).await;
            return Err(Box::new(self.record));
        }
        let FrozenTrial {
            mut resource,
            mut record,
            terminal_evidence,
            task: agent_task,
            identity,
            contexts,
            quiescence,
            verifier_custody,
            diagnostic_values,
        } = self;
        if !resource.original_step.is_bound_to(task)
            || agent_task.identity() != identity
            || record.verification_authority != Some(VerificationAuthority::DeclaredArtifacts)
        {
            record.verification = stage_failed(
                TrialStage::Verify,
                "retained Separate verification requires the original declared-artifacts selection",
            );
            resource.close(&mut record).await;
            return Err(Box::new(record));
        }
        let key = VerifyStage::enter();
        let verifier_timeout =
            crate::execution::task::timing::verifier_allowance(task.verifier_timeout());
        if verifier_timeout.is_zero() {
            record.verification = stage_failed(
                TrialStage::Verify,
                EvalExecutionError::Timeout {
                    phase: EvalExecutionPhase::Verifier,
                    timeout: verifier_timeout,
                }
                .to_string(),
            );
            resource.close(&mut record).await;
            return Err(Box::new(record));
        }
        if let Err(error) = validated_verifier_image(task, svc) {
            let failed = TrialRecord::failed(TrialStage::Verify, error);
            record.verification = failed.verification;
            resource.close(&mut record).await;
            return Err(Box::new(record));
        }
        let Some(image_id) = record
            .verifier_image_id
            .clone()
            .or_else(|| record.image_id.clone())
        else {
            record.verification = stage_failed(
                TrialStage::Verify,
                "no pinned image identity for the separate verifier",
            );
            resource.close(&mut record).await;
            return Err(Box::new(record));
        };
        let patch = record.patch.clone();
        // The verifier kernel owns its one reservation and new runtime;
        // the original Agent custody stays live for continuation.
        fresh_verify(
            task,
            svc,
            &key,
            FreshVerify {
                released: None,
                image_id: &image_id,
                network: verifier_network,
                custody_root: Some(trial_dir),
                compose_image_payloads: None,
                cancellation,
            },
            patch.as_ref(),
            &mut record,
        )
        .await;
        if !matches!(record.verification, VerifyRecord::Verified { .. }) {
            // A typed grading failure or uncertain verifier close closes the
            // original custody and returns the actual settled record.
            resource.close(&mut record).await;
            return Err(Box::new(record));
        }
        Ok(VerifiedSharedStep {
            frozen: FrozenTrial {
                resource,
                record,
                terminal_evidence,
                task: agent_task,
                identity,
                contexts,
                quiescence,
                verifier_custody,
                diagnostic_values,
            },
            settled: SettledDisposition::Graded,
        })
    }

    /// Grade qualified FrozenPatch data in an independent verifier while retaining
    /// the SAME original Agent/window/quiescence for intermediate continuation.
    /// Final Fresh uses original close/publication/cancellation ordering instead.
    #[allow(clippy::too_many_arguments)]
    pub async fn verify_fresh_step(
        mut self,
        task: &BoundHarborTask,
        svc: &TrialServices<'_>,
        cancellation: Option<&CancelLatch>,
        original_key: &StepKey,
        trial_dir: &std::fs::File,
        expected: &StepInputSeal,
        verifier_network: PhaseNetwork,
    ) -> Result<VerifiedSharedStep, Box<TrialRecord>> {
        // Rebind the original sealed capture through the held custody before
        // any grading.
        if let Err(error) = self
            .bind_fresh_step_inputs_at(task, svc, cancellation, original_key, trial_dir, expected)
            .await
        {
            self.record.verification = stage_failed(TrialStage::Verify, error.to_string());
            self.resource.close(&mut self.record).await;
            return Err(Box::new(self.record));
        }
        let FrozenTrial {
            mut resource,
            mut record,
            terminal_evidence,
            task: agent_task,
            identity,
            contexts,
            quiescence,
            verifier_custody,
            diagnostic_values,
        } = self;
        if !resource.original_step.is_bound_to(task)
            || agent_task.identity() != identity
            || record.verification_authority != Some(VerificationAuthority::FrozenPatch)
        {
            record.verification = stage_failed(
                TrialStage::Verify,
                "retained Fresh verification requires the original FrozenPatch selection",
            );
            resource.close(&mut record).await;
            return Err(Box::new(record));
        }
        let key = VerifyStage::enter();
        let verifier_timeout =
            crate::execution::task::timing::verifier_allowance(task.verifier_timeout());
        if verifier_timeout.is_zero() {
            record.verification = stage_failed(
                TrialStage::Verify,
                EvalExecutionError::Timeout {
                    phase: EvalExecutionPhase::Verifier,
                    timeout: verifier_timeout,
                }
                .to_string(),
            );
            resource.close(&mut record).await;
            return Err(Box::new(record));
        }
        if let Err(error) = validated_verifier_image(task, svc) {
            let failed = TrialRecord::failed(TrialStage::Verify, error);
            record.verification = failed.verification;
            resource.close(&mut record).await;
            return Err(Box::new(record));
        }
        let Some(image_id) = record
            .verifier_image_id
            .clone()
            .or_else(|| record.image_id.clone())
        else {
            record.verification = stage_failed(
                TrialStage::Verify,
                "no pinned image identity for the Fresh verifier",
            );
            resource.close(&mut record).await;
            return Err(Box::new(record));
        };
        let verification_services = TrialServices {
            persistence_secrets: Some(
                aiperf_core::model::exchange::redact::PersistenceSecrets::new(
                    diagnostic_values.clone(),
                ),
            ),
            ..svc.clone()
        };
        let svc = &verification_services;
        let released = std::cell::Cell::new(false);
        let patch = record.patch.clone();
        // The verifier kernel owns its one reservation and new runtime;
        // the original Agent custody stays live for continuation.
        fresh_verify(
            task,
            svc,
            &key,
            FreshVerify {
                released: Some(&released),
                image_id: &image_id,
                network: verifier_network,
                custody_root: Some(trial_dir),
                compose_image_payloads: None,
                cancellation,
            },
            patch.as_ref(),
            &mut record,
        )
        .await;
        if !matches!(record.verification, VerifyRecord::Verified { .. })
            || !released.get()
            || cancellation.is_some_and(|latch| latch.source().is_some())
        {
            // A typed grading failure or uncertain verifier close closes the
            // original custody and returns the actual settled record.
            resource.close(&mut record).await;
            return Err(Box::new(record));
        }
        Ok(VerifiedSharedStep {
            frozen: FrozenTrial {
                resource,
                record,
                terminal_evidence,
                task: agent_task,
                identity,
                contexts,
                quiescence,
                verifier_custody,
                diagnostic_values,
            },
            settled: SettledDisposition::Graded,
        })
    }
}

/// Completed predecessor observations and the independently settled successor handoff.
/// This value does not add another suite trial or grant recovery authority.
pub struct SharedStepOutcome {
    /// The original grade and captures, unchanged by later transition failures.
    pub completed: TrialRecord,
    /// Next Agent-stage handoff, or transition/finalization failure with cleanup.
    pub successor: Result<AgentStage, Box<TrialRecord>>,
}

impl VerifiedSharedStep {
    async fn stop_successor(mut self, mut failure: TrialRecord) -> SharedStepOutcome {
        self.frozen.resource.close(&mut failure).await;
        SharedStepOutcome {
            completed: self.frozen.record,
            successor: Err(Box::new(failure)),
        }
    }

    /// Publish the completed Shared step before preparing or executing its successor.
    /// Preparation must bind the supplied fresh scope to every session/listener/writer.
    /// Its guards own abandoned preparation; finish retires that session, not the
    /// original physical capture namespace. No whole-trial outer bound is supplied
    /// or invented here. Durable program admission remains an application gate.
    #[allow(clippy::too_many_arguments)]
    pub fn run_successor<F: StepDriveFactory>(
        self,
        task: &BoundHarborTask,
        plan: TrialPlan,
        verification: StepVerificationSelection,
        svc: &TrialServices<'_>,
        cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
        step: &crate::model::wire::plan::BenchmarkStepPlan,
        factory: &mut F,
    ) -> impl std::future::Future<Output = SharedStepOutcome> {
        // Heap-own the original continuation before callers embed its state in
        // a worker's nested poll frame. Resource/window/latch custody is unchanged.
        Box::pin(async move {
            let cancelled = || cancellation.is_some_and(|latch| latch.source().is_some());
            if !self.frozen.resource.original_step.is_followed_by(task)
                || self.frozen.task.identity() != self.frozen.identity
                || !match self.settled {
                    SettledDisposition::Graded => matches!(
                        self.frozen.record.verification,
                        VerifyRecord::Verified { .. }
                    ),
                    SettledDisposition::DisabledClean => {
                        matches!(self.frozen.record.verification, VerifyRecord::NotRun { .. })
                    }
                }
                || plan.networks.agent != self.frozen.resource.agent_network
            {
                return self
                    .stop_successor(TrialRecord::failed(
                        TrialStage::Provision,
                        "successor differs from original source selection or physical admission",
                    ))
                    .await;
            }
            if cancelled() {
                return self
                    .stop_successor(TrialRecord::failed(
                        TrialStage::Agent,
                        "successor cancelled before preparation",
                    ))
                    .await;
            }
            // An explicit disabled selection skips every verifier-only
            // admission for the successor; the agent's normal security admission
            // is unchanged.
            let (successor_authority, selected_verifier_image_id) = if verification
                == StepVerificationSelection::Disabled
            {
                (None, None)
            } else {
                let authority = match verification_authority(task.verifier.is_some(), plan.verify) {
                    Ok(authority) => authority,
                    Err(error) => {
                        return self
                            .stop_successor(TrialRecord::failed(TrialStage::Provision, error))
                            .await;
                    }
                };
                if authority == VerificationAuthority::LiveEnvironment
                    && plan.networks.agent != plan.networks.verifier
                {
                    return self
                    .stop_successor(TrialRecord::failed(
                        TrialStage::Provision,
                        "successor verification policy was not admitted on the original resource",
                    ))
                    .await;
                }
                let image = match validated_verifier_image(task, svc) {
                    Ok(image) => image,
                    Err(error) => {
                        return self
                            .stop_successor(TrialRecord::failed(TrialStage::Provision, error))
                            .await;
                    }
                };
                (Some(authority), image)
            };
            if let Err(failure) = factory
                .publish_completed(
                    step,
                    &self.frozen.record,
                    &self.frozen.resource.original_step,
                    &self.frozen.identity,
                )
                .await
            {
                let mut record = TrialRecord::failed(failure.stage, String::new());
                record.verification = VerifyRecord::Failed(failure);
                return self.stop_successor(record).await;
            }
            if cancelled() {
                return self
                    .stop_successor(TrialRecord::failed(
                        TrialStage::Agent,
                        "successor cancelled after completed-step publication",
                    ))
                    .await;
            }
            // Pinned Harbor c3cc0d2e: reset the Shared
            // verifier directories only when the preceding step actually ran a
            // Shared (live-environment) verifier in this agent workspace —
            // never after a Separate or unverified step.
            let predecessor_ran_shared = self.frozen.record.verification_authority
                == Some(VerificationAuthority::LiveEnvironment);
            for (directory, chmod) in [("/logs/verifier", true), ("/tests", false)] {
                if !predecessor_ran_shared {
                    break;
                }
                let reset = command(
                    &self.frozen.contexts.harness,
                    CommandPurpose::Verifier,
                    commands::empty_directory_argv(directory, chmod),
                );
                let result =
                    commands::run(&self.frozen.task, reset, svc.clock, HARNESS_COMMAND_TIMEOUT)
                        .await;
                match result {
                    Ok(output) if output.exit_code() == 0 => {}
                    _ => {
                        return self
                            .stop_successor(TrialRecord::failed(
                                TrialStage::Provision,
                                "clearing prior Shared verifier state failed",
                            ))
                            .await;
                    }
                }
            }
            let values = self.frozen.diagnostic_values.clone();
            let values = values.union(&aiperf_core::model::exchange::redact::SecretValues::new(
                task.output_redactions(false)
                    .iter()
                    .chain(task.inputs.provider_control_secrets())
                    .map(|value| value.exposed().to_owned()),
            ));
            let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::new(values);
            if cancelled() {
                return self
                    .stop_successor(TrialRecord::failed(
                        TrialStage::Agent,
                        "successor cancelled before session preparation",
                    ))
                    .await;
            }
            let (mut agent, provider, abort, external) =
                match factory.prepare_agent(step, scope.clone()).await {
                    Ok(prepared) => prepared,
                    Err(failure) => {
                        let mut record = TrialRecord::failed(failure.stage, String::new());
                        record.verification = VerifyRecord::Failed(failure);
                        return self.stop_successor(record).await;
                    }
                };
            let step_svc = TrialServices {
                persistence_secrets: Some(scope),
                provider_environment_override: provider.as_ref(),
                ..svc.clone()
            };
            let image_id = self.frozen.resource.image_id.clone();
            let mut next_record = TrialRecord {
                verification_authority: successor_authority,
                provider_setup: None,
                image_id: Some(image_id.clone()),
                // The successor's windows admit this step's own directory below
                // (`inputs.cwd`): its authored/operator workdir. A still-deferred
                // successor preserves the retained-directory OBSERVATION on its
                // record — the same pinned image's default the predecessor
                // observed; this is record provenance, not runtime cwd
                // inheritance. Never record the predecessor's directory for a
                // successor that binds its own.
                effective_workdir: if task.image_workdir_pending {
                    self.frozen.record.effective_workdir.clone()
                } else {
                    Some(task.manifest.workdir.clone())
                },
                image_emulation: self.frozen.record.image_emulation.clone(),
                verifier_image_id: None,
                selected_verifier_image_id,
                base_commit: None,
                base_tree: None,
                agent: None,
                agent_failure: None,
                reference_solution: None,
                external_terminal: None,
                patch: None,
                fresh_replay: None,
                verification: VerifyRecord::NotRun {},
                verifier_output: None,
                verifier_artifact: None,
                secondary_stage_failures: Vec::new(),
                teardown_errors: Vec::new(),
                artifacts: Vec::new(),
                artifact_transfer: Vec::new(),
                provision_diagnostic: None,
            };
            let start_budget = || {
                plan.agent_budget.map(|budget| {
                    Deadline::from_phase_timeout(
                        svc.allowance_clock.clone(),
                        EvalExecutionPhase::Agent,
                        budget,
                    )
                })
            };
            let budget = start_budget();
            let spec = agent_environment_spec(
                task,
                &image_id,
                &self.frozen.resource.network_lease,
                provider.as_ref(),
            );
            // A successor shares the original provisioned image, so an authored
            // workdir override or the exact image's WORKDIR resolves the window
            // cwd exactly as the initial opening's deferred resolution does;
            // rebinding alone would carry the unresolved empty manifest value.
            let successor_workdir = crate::execution::task::image::workdir::resolve_deferred(
                task,
                svc.image_runtime.as_deref(),
                &image_id,
            )
            .map_err(|error| error.to_string());
            let successor_workdir = match successor_workdir {
                Ok(workdir) => workdir,
                Err(error) => {
                    return self
                        .stop_successor(TrialRecord::failed(TrialStage::Provision, error))
                        .await;
                }
            };
            let inputs = crate::execution::task_runtime::TaskWindowInputs {
                user: spec.user,
                cwd: Some(successor_workdir),
                environment: spec.environment,
                agent_secret_environment: spec.secret_environment,
                control_redactions: provider_control_redactions(task, provider.as_ref()),
            };
            let FrozenTrial {
                mut resource,
                record: completed,
                task: original,
                quiescence,
                ..
            } = self.frozen;
            // Construct window admission on the heap too; boxing only the outer
            // continuation would still leave this nested state machine inline.
            let preparing_window = Box::pin(async {
                if cancelled() {
                    return Err("successor cancelled before window admission".to_owned());
                }
                let windows = resource
                    .windows
                    .as_mut()
                    .ok_or("original window custody unavailable")?;
                let runtime = windows
                    .advance(
                        quiescence,
                        inputs,
                        &Deadline::from_timeout(svc.clock.clone(), HARNESS_COMMAND_TIMEOUT),
                    )
                    .await
                    .map_err(|error| error.to_string())?;
                let contexts = phase_contexts(&runtime, task, &step_svc, TaskRole::Agent).await?;
                healthcheck::run(
                    &runtime,
                    svc.clock,
                    task.agent_readiness(),
                    task.readiness_environment_values(false),
                )
                .await?;
                if cancelled() {
                    return Err("successor cancelled before Agent readiness".to_owned());
                }
                resource.baseline_capture = None;
                if successor_authority == Some(VerificationAuthority::FrozenPatch) {
                    let captured = fresh_replay::capture(
                        task,
                        runtime.clone(),
                        &contexts.harness,
                        &step_svc,
                        cancellation,
                    )
                    .await?;
                    let snapshot = captured
                        .snapshot_for(&runtime, task)
                        .map_err(|error| error.to_string())?;
                    next_record.base_commit = Some(snapshot.commit.clone());
                    next_record.base_tree = Some(snapshot.tree.clone());
                    next_record.image_id = Some(runtime.identity().image);
                    next_record.effective_workdir = Some(contexts.harness.cwd.clone());
                    resource.baseline_capture = Some(captured);
                }
                resource.original_step = task.original_step();
                resource.verification_selection = verification;
                let dispatcher: Rc<dyn ToolDispatcher> = Rc::new(
                    crate::execution::environment::task_dispatcher::TaskToolDispatcher::new(
                        runtime.clone(),
                        svc.clock.clone(),
                        10_000,
                    ),
                );
                Ok::<_, String>((runtime, contexts, dispatcher))
            });
            #[cfg(test)]
            eprintln!(
                "Original successor window heap future bytes {}",
                std::mem::size_of_val(preparing_window.as_ref().get_ref())
            );
            let prepare_window = preparing_window.await;
            drop(original);
            let (runtime, contexts, dispatcher) = match prepare_window {
                Ok(prepared) => prepared,
                Err(error) => {
                    next_record.verification = stage_failed(TrialStage::Provision, error);
                    resource.close(&mut next_record).await;
                    let mut stage = AgentStage::Terminal(Box::new(next_record));
                    let failure = factory.finish_agent(step, agent, &mut stage).await.err();
                    let mut record = match stage {
                        AgentStage::Terminal(record) => record,
                        AgentStage::Frozen(frozen) => Box::new(frozen.close_unverified().await),
                    };
                    if let Some(failure) = failure {
                        record.retain_later_failure(failure);
                    }
                    return SharedStepOutcome {
                        completed,
                        successor: Err(record),
                    };
                }
            };
            let base_tree = next_record.base_tree.clone();
            let opened = OpenedTrial {
                resource,
                record: next_record,
                terminal_evidence: None,
                base_tree,
                budget,
                agent_allowance: plan.agent_budget,
                is_agent_allowance_started: false,
                task: runtime,
                contexts,
                dispatcher,
            };
            let work = factory.work_kind(step);
            let pending = {
                // Keep the composed executor off the caller's nested poll stack.
                let mut execution = Box::pin(execute_opened_agent_stage(
                    task,
                    &step_svc,
                    cancellation,
                    external,
                    opened,
                    work,
                    async |dispatcher, wall, deadline, instruction, terminal, runtime| {
                        factory
                            .run_agent(
                                step,
                                &mut agent,
                                dispatcher,
                                wall,
                                deadline,
                                instruction,
                                terminal,
                                runtime,
                            )
                            .await
                    },
                ));
                let stop = async {
                    match cancellation {
                        Some(latch) => latch.cancelled().await,
                        None => std::future::pending::<()>().await,
                    }
                };
                tokio::select! {
                    biased;
                    () = stop => {
                        abort.fire(cancellation.and_then(|latch| latch.source())
                            .unwrap_or(aiperf_core::model::agent::cancel::CancelSource::Parent));
                        execution.await
                    }
                    stage = &mut execution => stage,
                }
            };
            let mut stage = pending
                .capture_and_finish(
                    task,
                    &step_svc,
                    cancellation,
                    factory,
                    async |factory, capture| {
                        factory
                            .capture_quiesced(step, Some(&mut agent), capture)
                            .await
                    },
                )
                .await;
            let was_cancelled = cancelled();
            let failure = factory.finish_agent(step, agent, &mut stage).await.err();
            if failure.is_some() || cancelled() {
                let mut record = match stage {
                    AgentStage::Terminal(record) => record,
                    AgentStage::Frozen(frozen) => Box::new(frozen.close_unverified().await),
                };
                if let Some(failure) = failure {
                    if was_cancelled {
                        AgentCompletion::CloseTerminal.retain_cleanup_failure(&mut record, failure);
                    } else {
                        record.retain_later_failure(failure);
                    }
                } else if !matches!(record.verification, VerifyRecord::Failed(_)) {
                    record.verification = VerifyRecord::NotRun {};
                }
                return SharedStepOutcome {
                    completed,
                    successor: Err(record),
                };
            }
            SharedStepOutcome {
                completed,
                successor: Ok(stage),
            }
        })
    }
}

/// Consumed worker-local preparation and exact immutable trial; not launch authority.
pub struct ExternalDriverRequest {
    prepared: crate::execution::contracts::external_driver::PreparedExternalDriverCapability,
    trial: crate::execution::contracts::resolved_trial::ResolvedTrial,
}

impl ExternalDriverRequest {
    /// Retains exact sealed preparation without starting provider or command effects.
    pub fn new(
        prepared: crate::execution::contracts::external_driver::PreparedExternalDriverCapability,
        trial: crate::execution::contracts::resolved_trial::ResolvedTrial,
    ) -> Result<Self, crate::execution::contracts::external_driver::ExternalDriverError> {
        prepared.validate_for(trial.package(), &trial)?;
        Ok(Self { prepared, trial })
    }
}

/// Live terminal completion offered to the lifecycle; no Clone or serialization authority.
pub struct ExternalTerminalCompletion {
    /// Original protocol receipt, never a candidate score.
    pub receipt: crate::execution::contracts::capture_evidence::ExternalTerminalReceipt,
    /// Original move-only command disposition evidence.
    pub settlement: crate::execution::task_runtime::CommandSettlementEvidence,
}

/// Explicit Agent callback result; Session also covers existing ordinary command agents.
pub enum AgentPhaseOutcome {
    /// Original live terminal evidence, never a serialized reporting snapshot.
    Terminal(Box<ExternalTerminalCompletion>),
    /// Existing native or ordinary-command session outcome, preserved verbatim.
    Session(Box<AgentOutcome>),
    /// An original producer-classified ordinary exception. The healthy runtime
    /// still freezes and verifies; no native outcome is invented when absent.
    OrdinaryFailure {
        /// Original typed failure, never inferred from a stop or diagnostic.
        failure: OrdinaryAgentFailure,
        /// A genuinely returned session outcome, if one exists.
        outcome: Option<Box<AgentOutcome>>,
    },
    /// A shared-runtime failure, not proof of Agent wall expiry.
    RuntimeFailure(TaskRuntimeError),
    /// Execution timeout/cleanup hierarchy retained without a fabricated native outcome.
    ExecutionFailure(Box<crate::model::wire::execution_error::EvalExecutionError>),
    /// A Driver protocol failure, never verifier or scoring authority.
    DriverFailure(crate::execution::contracts::external_driver::ExternalDriverError),
}

/// Runs one trial of `task` to its terminal: `run_agent_stage` then, for
/// a frozen workspace, `run_verify_stage`. `agent` runs the session with
/// the environment's tool dispatcher, wall limit, native deadline, optional
/// task-derived instruction, terminal opener and original activated task runtime.
/// The runtime is for trusted Agent-purpose invocation, not the model tool API.
/// The lifecycle owns everything around it; the native
/// caller applies derived material to its model prompt and retained task evidence.
/// This convenience path neither persists nor binds an original capture seal.
/// Product callers requiring durable grading inputs must compose the two stages,
/// publish the original seal/control record, and bind the frozen capture first.
pub async fn run_trial(
    task: &BoundHarborTask,
    plan: TrialPlan,
    svc: &TrialServices<'_>,
    agent: impl AsyncFnOnce(
        Rc<dyn ToolDispatcher>,
        Option<u64>,
        Option<ClockDeadline>,
        Option<String>,
        Option<crate::execution::task_runtime::PreparedExternalDriverCommand>,
        Rc<TaskRuntime>,
    ) -> AgentPhaseOutcome,
) -> TrialRecord {
    match run_agent_stage(
        task,
        plan,
        svc,
        None,
        None,
        None,
        &mut (),
        async |dispatcher, wall, deadline, instruction, terminal, runtime, _state| {
            agent(dispatcher, wall, deadline, instruction, terminal, runtime).await
        },
        async |_, _| Ok(()),
        StepVerificationSelection::Enabled,
    )
    .await
    {
        AgentStage::Terminal(record) => *record,
        AgentStage::Frozen(frozen) => {
            run_verify_stage(task, plan, svc, None, *frozen, async |_| Ok(())).await
        }
    }
}

/// Provision → Agent → Freeze. A caller that must persist the agent's
/// evidence before verification (the suite worker: records, patch and the
/// agent outcome, so a crash during Verify reruns only Verify) calls this,
/// persists, then calls `run_verify_stage`.
///
/// `custody_root` borrows the original held output directory for Agent resource
/// journaling without reopening its pathname; the actual execution identity stays
/// in `svc`. Callers without held custody retain the existing pathname entrance.
/// `cancellation` denies freeze after operator shutdown without changing the
/// actual agent outcome or its sealed trajectory. `state` is the caller's
/// original application session: Agent receives it after the six runtime inputs,
/// then `capture` borrows that same state after original quiescence and before
/// collection/freeze. The read-only capture view grants no cleanup authority.
#[allow(clippy::too_many_arguments)]
pub async fn run_agent_stage<S>(
    task: &BoundHarborTask,
    plan: TrialPlan,
    svc: &TrialServices<'_>,
    custody_root: Option<&std::fs::File>,
    cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
    external: Option<ExternalDriverRequest>,
    state: &mut S,
    agent: impl AsyncFnOnce(
        Rc<dyn ToolDispatcher>,
        Option<u64>,
        Option<ClockDeadline>,
        Option<String>,
        Option<crate::execution::task_runtime::PreparedExternalDriverCommand>,
        Rc<TaskRuntime>,
        &mut S,
    ) -> AgentPhaseOutcome,
    capture: impl AsyncFnOnce(&mut S, QuiescedAgentCapture<'_>) -> Result<(), StageFailure>,
    verification: StepVerificationSelection,
) -> AgentStage {
    let pending = run_agent_stage_pending(
        task,
        plan,
        svc,
        custody_root,
        cancellation,
        external,
        StepWorkKind::Agent,
        async |dispatcher, wall, deadline, instruction, terminal, runtime| {
            agent(
                dispatcher,
                wall,
                deadline,
                instruction,
                terminal,
                runtime,
                &mut *state,
            )
            .await
        },
        verification,
        false,
    )
    .await;
    pending
        .capture_and_finish(task, svc, cancellation, state, capture)
        .await
}

/// Pinned Harbor `MultiStepTrial._prepare_step`: upload the step's authored
/// `steps/<name>/workdir/` overlay into
/// the environment workdir, run its `setup.sh` when present, then run the
/// step's readiness healthcheck — all inside the step's agent-phase context,
/// before the agent starts. A failure aborts the program before the step's
/// agent phase, exactly as Harbor records the step exception and skips its
/// agent and verifier.
async fn prepare_authored_step(
    task: &BoundHarborTask,
    opened: &OpenedTrial,
    svc: &TrialServices<'_>,
) -> Result<(), String> {
    let step = task.imported().and_then(|imported| {
        imported
            .package
            .execution_plan()
            .steps()
            .get(task.step_ordinal())
            .cloned()
    });
    let healthcheck = step.as_ref().and_then(|step| step.healthcheck().cloned());
    let overlay = task.step_workdir();
    if overlay.is_none() && healthcheck.is_none() {
        return Ok(());
    }
    let step_name = step
        .as_ref()
        .map(|step| step.name().to_owned())
        .unwrap_or_default();
    let context = opened
        .task
        .command_context()
        .map_err(|error| error.to_string())?
        .clone();
    if let Some(source) = overlay {
        let workdir = context.cwd.clone();
        transfers::install_directory(&opened.task, &context, svc.clock, source, &workdir)
            .await
            .map_err(|error| format!("step '{step_name}' workdir upload failed: {error}"))?;
        if source.join("setup.sh").is_file() {
            let script = format!("{}/setup.sh", workdir.trim_end_matches('/'));
            let output = commands::run(
                &opened.task,
                commands::command(
                    &context,
                    crate::model::wire::task::protocol::CommandPurpose::Harness,
                    vec!["bash".to_owned(), script],
                ),
                svc.clock,
                HARNESS_COMMAND_TIMEOUT,
            )
            .await
            .map_err(|error| error.to_string())?;
            if output.exit_code() != 0 {
                return Err(format!(
                    "step '{step_name}' setup.sh exited with code {}",
                    output.exit_code()
                ));
            }
        }
    }
    if let Some(plan) = healthcheck {
        healthcheck::run_step(&opened.task, svc.clock, &plan, &context).await?;
    }
    Ok(())
}

async fn execute_opened_agent_stage(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
    external: Option<ExternalDriverRequest>,
    mut opened: OpenedTrial,
    work: StepWorkKind,
    agent: impl AsyncFnOnce(
        Rc<dyn ToolDispatcher>,
        Option<u64>,
        Option<ClockDeadline>,
        Option<String>,
        Option<crate::execution::task_runtime::PreparedExternalDriverCommand>,
        Rc<TaskRuntime>,
    ) -> AgentPhaseOutcome,
) -> PendingAgentStage {
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        opened.record.verification = stage_failed(
            TrialStage::Agent,
            "Agent execution cancelled before preparation",
        );
        return finish_agent_stage(svc, opened, cancellation, AgentCompletion::CloseTerminal).await;
    }
    if work == StepWorkKind::ReferenceSolution && external.is_some() {
        opened.record.verification = stage_failed(
            TrialStage::Oracle,
            "reference solution cannot consume a terminal Driver capability",
        );
        return finish_agent_stage(svc, opened, cancellation, AgentCompletion::CloseTerminal).await;
    }
    let task_name = task.manifest.name.as_str();
    let is_external = external.is_some();
    let has_native_material = work == StepWorkKind::Agent
        && svc.native_task_prompt
        && (!task.inputs.mcp_servers().is_empty()
            || task
                .inputs
                .skills_dir()
                .is_some_and(|directory| !directory.is_empty()));
    let mut preparation_expired = false;
    let prepared_instruction = if has_native_material {
        opened.start_agent_allowance(svc);
        let preparation = {
            let preparation = native_task_prompt::prepare(
                &opened.task,
                svc.clock.clone(),
                &task.inputs.instruction,
                task.inputs.mcp_servers(),
                task.inputs.skills_dir(),
                opened.budget.as_ref(),
            );
            tokio::pin!(preparation);
            let stop = async {
                match cancellation {
                    Some(latch) => latch.cancelled().await,
                    None => std::future::pending::<()>().await,
                }
            };
            tokio::select! {
                biased;
                () = stop => None,
                result = &mut preparation => Some(result),
            }
        };
        match preparation {
            None => {
                opened.record.verification = stage_failed(
                    TrialStage::Agent,
                    "native preparation cancelled before Agent execution",
                );
                return finish_agent_stage(
                    svc,
                    opened,
                    cancellation,
                    AgentCompletion::CloseTerminal,
                )
                .await;
            }
            Some(Ok(instruction)) => instruction,
            Some(Err(native_task_prompt::PreparationError::AllowanceExpired)) => {
                preparation_expired = true;
                None
            }
            Some(Err(error)) => {
                opened.record.verification = stage_failed(TrialStage::Agent, error.to_string());
                return finish_agent_stage(
                    svc,
                    opened,
                    cancellation,
                    AgentCompletion::CloseTerminal,
                )
                .await;
            }
        }
    } else {
        None
    };
    // Pinned Harbor `_prepare_step` runs the step's workdir overlay, setup
    // script, and readiness check before the agent phase begins; the shared
    // runtime admits command/transfer work in the pre-Agent readiness window.
    if let Err(error) = prepare_authored_step(task, &opened, svc).await {
        opened.record.verification = stage_failed(TrialStage::Provision, error);
        return finish_agent_stage(svc, opened, cancellation, AgentCompletion::CloseTerminal).await;
    }
    if work == StepWorkKind::ReferenceSolution {
        let key = VerifyStage::enter();
        let Some(solution) = task
            .private
            .solution(&key)
            .filter(|solution| solution.join("solve.sh").is_file())
        else {
            opened.record.reference_solution = Some(ReferenceSolutionRecord::MissingSolution {});
            opened.record.verification = stage_failed(
                TrialStage::Oracle,
                "the selected reference solution has no solve.sh",
            );
            return finish_agent_stage(svc, opened, cancellation, AgentCompletion::CloseTerminal)
                .await;
        };
        if let Err(error) = reference_solution::stage_solution(svc, &mut opened, solution).await {
            opened.record.verification = stage_failed(TrialStage::Oracle, error);
            return finish_agent_stage(svc, opened, cancellation, AgentCompletion::CloseTerminal)
                .await;
        }
        if cancellation.is_some_and(|latch| latch.source().is_some()) {
            opened.record.verification = stage_failed(
                TrialStage::Oracle,
                "reference solution cancelled before activation",
            );
            return finish_agent_stage(svc, opened, cancellation, AgentCompletion::CloseTerminal)
                .await;
        }
    }
    let is_active = if preparation_expired {
        false
    } else {
        match opened.activate(svc) {
            Ok(is_active) => is_active,
            Err(error) => {
                opened.record.verification = stage_failed(TrialStage::Agent, error);
                return finish_agent_stage(
                    svc,
                    opened,
                    cancellation,
                    AgentCompletion::CloseTerminal,
                )
                .await;
            }
        }
    };
    if is_external && !is_active {
        opened.record.verification = VerifyRecord::NotRun {};
        return PendingAgentStage::Terminal(Box::new(opened.close().await));
    }
    let terminal_opener = match external {
        Some(request) => match opened.task.prepare_external_driver(
            request.prepared,
            &request.trial,
            &opened.resource.admission,
        ) {
            Ok(opener) => Some(opener),
            Err(error) => {
                opened.record.verification = stage_failed(TrialStage::Agent, error.to_string());
                return finish_agent_stage(
                    svc,
                    opened,
                    cancellation,
                    AgentCompletion::CloseTerminal,
                )
                .await;
            }
        },
        None => None,
    };
    let terminal_binding = match terminal_opener.as_ref() {
        Some(opener) => match crate::execution::contracts::capture_evidence::ExternalCaptureSession::from_resolved_trial(opener.trial()) {
            Some(session) => Some((opener.deadline().clone(), session)),
            None => {
                opened.record.verification = stage_failed(TrialStage::Agent, "terminal capture session was not admitted");
                return finish_agent_stage(svc, opened, cancellation, AgentCompletion::CloseTerminal).await;
            }
        },
        None => None,
    };
    if !is_active {
        if work == StepWorkKind::ReferenceSolution {
            opened.record.reference_solution = Some(ReferenceSolutionRecord::AllowanceExpired {});
            return finish_agent_stage(svc, opened, cancellation, AgentCompletion::Freeze).await;
        }
        // The original host allowance expired without a returned Agent session
        // (Harbor c3cc0d2e). Retain that independent exception;
        // enabled verification still grades the actual untouched state.
        opened.record.agent_failure = Some(OrdinaryAgentFailure {
            kind: OrdinaryAgentFailureKind::Timeout,
            failure: StageFailure {
                stage: TrialStage::Agent,
                reason: "original Agent allowance expired before the session started".into(),
                admission: None,
            },
        });
        return finish_agent_stage(svc, opened, cancellation, AgentCompletion::Freeze).await;
    }
    if work == StepWorkKind::ReferenceSolution {
        let timeout = match opened.budget.as_ref().map(Deadline::remaining).transpose() {
            Ok(timeout) => timeout,
            Err(_) => {
                opened.record.reference_solution =
                    Some(ReferenceSolutionRecord::AllowanceExpired {});
                return finish_agent_stage(svc, opened, cancellation, AgentCompletion::Freeze)
                    .await;
            }
        };
        let termination =
            match reference_solution::execute_solution(&mut opened, cancellation, timeout).await {
                Ok(termination) => termination,
                Err(reason) => {
                    opened.record.verification = stage_failed(TrialStage::Oracle, reason);
                    return finish_agent_stage(
                        svc,
                        opened,
                        cancellation,
                        AgentCompletion::CloseTerminal,
                    )
                    .await;
                }
            };
        opened.record.reference_solution =
            Some(ReferenceSolutionRecord::Terminated { termination });
        let completion = if matches!(
            termination,
            ToolTermination::Exited { .. }
                | ToolTermination::TimedOut { .. }
                | ToolTermination::Interrupted
        ) {
            // A genuine pre-start deadline may return Interrupted. Preserve it;
            // original q still must prove settlement, and the actual cancellation
            // latch independently denies grading when shutdown caused the stop.
            AgentCompletion::Freeze
        } else {
            opened.record.verification = stage_failed(
                TrialStage::Oracle,
                "reference solution did not reach a terminal command disposition",
            );
            AgentCompletion::CloseTerminal
        };
        return finish_agent_stage(svc, opened, cancellation, completion).await;
    }
    let outcome = {
        // Agent: the session's wall stop lands before the terminal budget.
        let Some(dispatcher) = opened.dispatcher() else {
            opened.record.verification = stage_failed(
                TrialStage::Agent,
                "the agent environment exposes no tool dispatcher",
            );
            return finish_agent_stage(svc, opened, cancellation, AgentCompletion::CloseTerminal)
                .await;
        };
        let wall_ns = opened.budget.as_ref().map(|budget| {
            budget
                .remaining()
                .ok()
                .and_then(|remaining| remaining.checked_sub(WALL_STOP_GUARD))
                .map_or(1, |wall| {
                    u64::try_from(wall.as_nanos()).unwrap_or(u64::MAX).max(1)
                })
        });
        // Native commands are never capped short of the wall:
        // observation waits are nonfatal and bounded by the dispatcher, and the
        // freeze's command settlement quiesces anything still running before the
        // diff. The external terminal launcher keeps its own contract: its
        // request is capped COMMAND_TERMINATION_RESERVE before the wall so a
        // long command ends in a proven exit-124 with the container kept.
        tracing::debug!(
            task = task_name,
            wall = ?wall_ns.map(std::time::Duration::from_nanos),
            "agent environment ready; running the agent"
        );
        let native_stop = opened.budget.as_ref().map(|budget| {
            let phase = budget.clock_deadline();
            ClockDeadline::from_started(
                phase.clock().clone(),
                phase.started_ns(),
                phase
                    .timeout_ns()
                    .saturating_sub(WALL_STOP_GUARD.as_nanos().min(u64::MAX as u128) as u64),
            )
        });
        match agent(
            dispatcher,
            wall_ns,
            native_stop,
            prepared_instruction,
            terminal_opener,
            opened.task.clone(),
        )
        .await
        {
            AgentPhaseOutcome::OrdinaryFailure { .. } if is_external => {
                opened.record.verification = stage_failed(
                    TrialStage::Agent,
                    "terminal lifecycle requires original live terminal settlement",
                );
                return finish_agent_stage(
                    svc,
                    opened,
                    cancellation,
                    AgentCompletion::CloseTerminal,
                )
                .await;
            }
            AgentPhaseOutcome::OrdinaryFailure {
                mut failure,
                outcome,
            } => {
                if failure.validate().is_err()
                    || outcome
                        .as_ref()
                        .is_some_and(|outcome| !outcome.stop.needs_verification())
                {
                    opened.record.agent = outcome.map(|outcome| *outcome);
                    opened.record.verification = stage_failed(
                        TrialStage::Agent,
                        "ordinary Agent failure carried invalid stage or hard-stop provenance",
                    );
                    return finish_agent_stage(
                        svc,
                        opened,
                        cancellation,
                        AgentCompletion::CloseTerminal,
                    )
                    .await;
                }
                let values = match svc
                    .persistence_secrets
                    .as_ref()
                    .map(|scope| scope.snapshot())
                    .transpose()
                {
                    Ok(values) => values.unwrap_or_default(),
                    Err(_) => {
                        opened.record.verification = stage_failed(
                            TrialStage::Agent,
                            "ordinary Agent diagnostic provenance unavailable",
                        );
                        return finish_agent_stage(
                            svc,
                            opened,
                            cancellation,
                            AgentCompletion::CloseTerminal,
                        )
                        .await;
                    }
                };
                let values =
                    values.union(&aiperf_core::model::exchange::redact::SecretValues::new(
                        task.output_redactions(false)
                            .iter()
                            .chain(
                                provider_control_redactions(
                                    task,
                                    svc.provider_environment_override,
                                )
                                .iter(),
                            )
                            .map(|value| value.exposed().to_owned()),
                    ));
                failure.failure.reason =
                    values.redact_text(&aiperf_core::model::exchange::redact::redact_diagnostic(
                        &failure.failure.reason,
                    ));
                if let Some((boundary, _)) = failure.failure.reason.char_indices().nth(4096) {
                    failure.failure.reason.truncate(boundary);
                }
                opened.record.agent_failure = Some(failure);
                opened.record.agent = outcome.map(|outcome| *outcome);
                return finish_agent_stage(svc, opened, cancellation, AgentCompletion::Freeze)
                    .await;
            }
            AgentPhaseOutcome::Session(_) if is_external => {
                opened.record.verification = stage_failed(
                    TrialStage::Agent,
                    "terminal lifecycle requires live terminal completion, not an ordinary session outcome",
                );
                return finish_agent_stage(
                    svc,
                    opened,
                    cancellation,
                    AgentCompletion::CloseTerminal,
                )
                .await;
            }
            AgentPhaseOutcome::Session(outcome) => *outcome,
            AgentPhaseOutcome::Terminal(completion) => {
                if !is_external {
                    opened.record.verification = stage_failed(
                        TrialStage::Agent,
                        "terminal completion requires explicit terminal lifecycle admission",
                    );
                    return finish_agent_stage(
                        svc,
                        opened,
                        cancellation,
                        AgentCompletion::CloseTerminal,
                    )
                    .await;
                }
                match admit_terminal_completion(&opened, terminal_binding.as_ref(), *completion)
                    .await
                {
                    Ok((completion, facts)) => {
                        opened.record.external_terminal = Some(facts);
                        opened.terminal_evidence = Some(completion);
                        return finish_agent_stage(
                            svc,
                            opened,
                            cancellation,
                            AgentCompletion::Freeze,
                        )
                        .await;
                    }
                    Err(error) => {
                        opened.record.verification =
                            stage_failed(TrialStage::Agent, error.to_string());
                        return finish_agent_stage(
                            svc,
                            opened,
                            cancellation,
                            AgentCompletion::CloseTerminal,
                        )
                        .await;
                    }
                }
            }
            AgentPhaseOutcome::ExecutionFailure(error) => {
                opened.record.verification = stage_failed(TrialStage::Agent, error.to_string());
                return finish_agent_stage(
                    svc,
                    opened,
                    cancellation,
                    AgentCompletion::CloseTerminal,
                )
                .await;
            }
            AgentPhaseOutcome::RuntimeFailure(error) => {
                opened.record.verification = stage_failed(TrialStage::Agent, error.to_string());
                return finish_agent_stage(
                    svc,
                    opened,
                    cancellation,
                    AgentCompletion::CloseTerminal,
                )
                .await;
            }
            AgentPhaseOutcome::DriverFailure(error) => {
                opened.record.verification = stage_failed(TrialStage::Agent, error.to_string());
                return finish_agent_stage(
                    svc,
                    opened,
                    cancellation,
                    AgentCompletion::CloseTerminal,
                )
                .await;
            }
        }
    };
    tracing::info!(
        target: aiperf_core::config::logging::FILE_ONLY_TARGET,
        task = task_name,
        stop = ?outcome.stop,
        "agent finished"
    );
    let completion = if outcome.stop.needs_verification() {
        AgentCompletion::Freeze
    } else {
        AgentCompletion::CollectTerminal
    };
    opened.record.agent = Some(outcome);
    finish_agent_stage(svc, opened, cancellation, completion).await
}

async fn admit_terminal_completion(
    opened: &OpenedTrial,
    binding: Option<&(
        Deadline,
        crate::execution::contracts::capture_evidence::ExternalCaptureSession,
    )>,
    completion: ExternalTerminalCompletion,
) -> Result<
    (
        ExternalTerminalCompletion,
        crate::model::wire::external_agent::ExternalTerminalRecord,
    ),
    crate::model::wire::execution_error::EvalExecutionError,
> {
    use crate::model::wire::execution_error::EvalExecutionError;
    let Some((driver_deadline, expected_session)) = binding else {
        return Err(EvalExecutionError::InvalidRecipe(
            "terminal lifecycle binding",
        ));
    };
    let ExternalTerminalCompletion {
        receipt,
        settlement,
    } = completion;
    if receipt.session() != expected_session {
        return Err(EvalExecutionError::InvalidRecipe(
            "external Driver capture session identity",
        ));
    }
    // This consumes and revalidates the original current protocol command before
    // quiescence or Harness work can replace its active command generation.
    let settlement = opened
        .task
        .validate_agent_protocol_settlement(settlement)
        .await
        .map_err(|_| EvalExecutionError::InvalidRecipe("external Driver command settlement"))?;
    driver_deadline.remaining()?;
    if let Some(agent_allowance) = &opened.budget {
        agent_allowance.remaining()?;
    }
    let facts = crate::model::wire::external_agent::ExternalTerminalRecord::new(
        expected_session.identity_digest().clone(),
        receipt.identity_digest().clone(),
        settlement.identity().clone(),
        settlement.command_id().to_owned(),
        settlement.state(),
    )
    .map_err(|_| EvalExecutionError::InvalidRecipe("external Driver terminal reporting shape"))?;
    Ok((
        ExternalTerminalCompletion {
            receipt,
            settlement,
        },
        facts,
    ))
}

fn finish_agent_stage<'a, 'svc: 'a>(
    svc: &'a TrialServices<'svc>,
    mut opened: OpenedTrial,
    cancellation: Option<&'a aiperf_workloads::agent::api::cancel::CancelLatch>,
    mut completion: AgentCompletion,
) -> impl std::future::Future<Output = PendingAgentStage> + 'a {
    // Heap-own the original completion state at this factory: the generic Agent
    // stage has many exits that otherwise embed this cleanup state machine.
    let pending = async move {
        // Cancellation and hard outcomes deny grading, not original authorized
        // archival/retirement after actual command settlement and quiescence.
        completion.observe_cancellation(&mut opened.record, cancellation);
        match quiesce_agent_for_capture(svc, &opened).await {
            Ok(quiescence) => PendingAgentStage::Quiesced {
                opened: Box::new(opened),
                quiescence: Box::new(quiescence),
                completion,
            },
            Err(error) => {
                completion.observe_cancellation(&mut opened.record, cancellation);
                completion.retain_cleanup_failure(
                    &mut opened.record,
                    StageFailure {
                        stage: TrialStage::Freeze,
                        reason: error.to_string(),
                        admission: None,
                    },
                );
                PendingAgentStage::Terminal(Box::new(opened.close().await))
            }
        }
    };
    #[cfg(test)]
    eprintln!(
        "Original Agent completion future bytes {}",
        std::mem::size_of_val(&pending)
    );
    Box::pin(pending)
}

/// Original physical close/window custody and immutable image admission.
struct RetainedTrialResource {
    original_step: crate::execution::task::harbor::OriginalHarborStep,
    // The actual admission selection for this original step, never inferred
    // from an absent verifier result or descriptive record.
    verification_selection: StepVerificationSelection,
    image_id: String,
    network_lease: String,
    agent_network: PhaseNetwork,
    agent_guard: Option<AgentEnvironmentGuard>,
    admission: TaskAdmissionEvidence,
    windows: Option<TaskWindowOwner>,
    baseline_capture: Option<fresh_replay::WindowBaseline>,
}

impl RetainedTrialResource {
    async fn close(&mut self, record: &mut TrialRecord) -> bool {
        drop(self.windows.take());
        drop(self.baseline_capture.take());
        close_guard(&mut self.agent_guard, record).await
    }
}

struct OpenedTrial {
    resource: RetainedTrialResource,
    record: TrialRecord,
    // Original validated evidence remains private through freeze and verification.
    terminal_evidence: Option<ExternalTerminalCompletion>,
    /// This Agent window's baseline for explicit Fresh patch comparison.
    base_tree: Option<String>,
    budget: Option<Deadline>,
    agent_allowance: Option<Duration>,
    is_agent_allowance_started: bool,
    task: Rc<TaskRuntime>,
    contexts: PhaseContexts,
    dispatcher: Rc<dyn ToolDispatcher>,
}

impl OpenedTrial {
    /// Native prompt discovery belongs to the same Agent allowance as the model
    /// loop. Retain its original start rather than resetting after discovery.
    fn start_agent_allowance(&mut self, svc: &TrialServices<'_>) {
        if self.is_agent_allowance_started {
            return;
        }
        self.is_agent_allowance_started = true;
        if is_ready_v2(svc) {
            self.budget = self.agent_allowance.map(|allowance| {
                Deadline::from_phase_timeout(
                    svc.allowance_clock.clone(),
                    EvalExecutionPhase::Agent,
                    allowance,
                )
            });
        }
    }

    /// False is an expired finite allowance, before any Agent model effect.
    fn activate(&mut self, svc: &TrialServices<'_>) -> Result<bool, String> {
        self.start_agent_allowance(svc);
        if self
            .budget
            .as_ref()
            .is_some_and(|budget| budget.remaining().is_err())
        {
            return Ok(false);
        }
        self.task
            .activate_agent(self.budget.as_ref().map(Deadline::clock_deadline))
            .map(|()| true)
            .map_err(|e| e.to_string())
    }

    fn dispatcher(&self) -> Option<Rc<dyn ToolDispatcher>> {
        Some(self.dispatcher.clone())
    }

    /// Closes the agent environment and returns the record.
    async fn close(mut self) -> TrialRecord {
        self.resource.close(&mut self.record).await;
        self.record
    }
}

struct ProgramCapture<'a> {
    cancellation: Option<&'a CancelLatch>,
}

enum ProvisionPurpose<'a> {
    Agent,
    Terminal(&'a ExternalDriverRequest),
    ReferenceSolution,
}

/// A deterministic, effect-free provision refusal.
///
/// [`AdmissionFailure::Refused`] requires exact cleanup or proof of no create.
/// Every caller precedes `provision_task_image`, the first effect in
/// [`provision_stage`], satisfying the no-create requirement. Without the
/// admission cause, the wire-record classifier and reporting reader map this
/// failure to `NotRunReason::EnvironmentOpen`, making a permanent authored
/// refusal retryable up to `run.retry.max_trials`.
fn refused_provision(reason: impl Into<String>) -> Box<TrialRecord> {
    let mut record = TrialRecord::failed(TrialStage::Provision, reason);
    if let VerifyRecord::Failed(failure) = &mut record.verification {
        failure.admission = Some(AdmissionFailure::Refused);
    }
    Box::new(record)
}

/// Provision: the task image (built and pinned, or the prepared ledger
/// image re-verified), the Agent budget's start, the agent environment and
/// the provisioned baseline.
#[allow(clippy::too_many_arguments)]
async fn provision_stage(
    task: &BoundHarborTask,
    plan: TrialPlan,
    verification: StepVerificationSelection,
    svc: &TrialServices<'_>,
    custody_root: Option<&std::fs::File>,
    purpose: ProvisionPurpose<'_>,
    program: Option<ProgramCapture<'_>>,
) -> Result<OpenedTrial, Box<TrialRecord>> {
    let terminal_admission = match purpose {
        ProvisionPurpose::Terminal(request) => {
            task.validate_terminal_binding(&request.trial, &request.prepared, svc.factory)
                .map_err(|_| "terminal effective task binding was refused")
                .and_then(|()| {
                    if svc.native_task_prompt
                        || plan.networks.agent != PhaseNetwork::Public
                        || plan.verify == VerifyMode::InPlace
                    {
                        return Err("terminal effective lifecycle profile was refused");
                    }
                    let (public, private) = match svc.provider_environment_override {
                        Some(provider) => (&provider.environment, &provider.secret_environment),
                        None => (
                            task.inputs.provider_environment(),
                            task.inputs.provider_secret_environment(),
                        ),
                    };
                    if public.keys().chain(private.keys()).any(|name| {
                        crate::execution::task::binding::is_keyless_model_environment(name)
                    }) {
                        return Err("terminal effective provider environment was refused");
                    }
                    Ok(())
                })
        }
        ProvisionPurpose::Agent
            if task
                .imported()
                .is_some_and(|imported| imported.package.native_graph().is_some()) =>
        {
            Err("terminal task metadata requires explicit terminal lifecycle admission")
        }
        ProvisionPurpose::ReferenceSolution => match task
            .imported()
            .filter(|imported| imported.package.native_graph().is_some())
        {
            Some(imported) => crate::execution::task::binding::validate_terminal_package_shape(
                imported,
            )
            .map_err(|_| "terminal reference solution package shape was refused")
            .and_then(|()| {
                if !crate::execution::task::source_identity::TaskSourceIdentity::from_manifest(
                    &task.manifest,
                )
                .matches_imported(imported)
                    || !matches!(task.inputs.endpoint(), AgentEndpoint::CommandOnly)
                {
                    return Err("terminal reference solution requires preparation-only binding");
                }
                Ok(())
            }),
            None => Ok(()),
        },
        ProvisionPurpose::Agent => Ok(()),
    };
    if let Err(reason) = terminal_admission {
        return Err(refused_provision(reason));
    }
    if svc.native_task_prompt
        && let Err(error) = native_task_prompt::check_mcp_prompt_support(task.inputs.mcp_servers())
    {
        return Err(refused_provision(error));
    }
    // An explicit disabled selection skips every verifier-only admission
    // (grading-input authority, topology/network and image checks) while the
    // agent's normal security admission and the declared-artifact freeze
    // still run.
    let disabled = verification == StepVerificationSelection::Disabled;
    let authority = if disabled {
        None
    } else {
        Some(
            verification_authority(task.verifier.is_some(), plan.verify)
                .map_err(refused_provision)?,
        )
    };
    if !disabled
        && task.topology().is_some()
        && authority == Some(VerificationAuthority::FrozenPatch)
    {
        return Err(refused_provision(
            "fresh Compose verification requires exact service-image handoff; no task effects were started",
        ));
    }
    if !disabled
        && authority == Some(VerificationAuthority::LiveEnvironment)
        && plan.networks.agent != plan.networks.verifier
    {
        return Err(refused_provision(
            "shared verification requires the authored verifier network in the retained environment",
        ));
    }
    let provisioned = provision_task_image(task, svc).await.map_err(|error| {
        Box::new(TrialRecord::failed_from_error(
            TrialStage::Provision,
            &error,
        ))
    })?;
    // The observed emulation is the trial's own evidence of the platform
    // relation it ran under; a lazily built image's label is otherwise only
    // the plan's suite-start observation.
    let mut image_id = provisioned.image_id;
    // Harbor's container-start workdir rule (the
    // authored workdir wins, else `pwd` in the started environment, floored at
    // `/`), deferred past planning for lazy image preparation: an unauthored
    // workdir is observed from the exact provisioned image now — its
    // configured WORKDIR — and applied to the environment below without
    // binding it into the shared task or the plan.
    let effective_workdir = match crate::execution::task::image::workdir::resolve_deferred(
        task,
        svc.image_runtime.as_deref(),
        &image_id,
    ) {
        Ok(workdir) => workdir,
        Err(error) => {
            return Err(Box::new(TrialRecord::failed_from_error(
                TrialStage::Provision,
                &error,
            )));
        }
    };
    let selected_verifier_image_id = if disabled {
        None
    } else {
        validated_verifier_image(task, svc)
            .map_err(|error| Box::new(TrialRecord::failed(TrialStage::Provision, error)))?
    };
    let mut record = TrialRecord {
        verification_authority: authority,
        provider_setup: None,
        // The pin becomes the trial's own fact only once its environment
        // exists: a failed open leaves the record's image absent instead of
        // inventing the pin for a run that never started.
        image_id: None,
        // The workdir observed from the exact pinned image above (or the
        // authored manifest value): the record carries it so the trial's
        // durable document never re-inspects the immutable image.
        effective_workdir: Some(effective_workdir.clone()),
        image_emulation: provisioned.emulation.clone(),
        verifier_image_id: None,
        selected_verifier_image_id,
        base_commit: None,
        base_tree: None,
        agent: None,
        agent_failure: None,
        reference_solution: None,
        external_terminal: None,
        patch: None,
        fresh_replay: None,
        verification: VerifyRecord::NotRun {},
        verifier_output: None,
        verifier_artifact: None,
        secondary_stage_failures: Vec::new(),
        teardown_errors: Vec::new(),
        artifacts: Vec::new(),
        artifact_transfer: Vec::new(),
        provision_diagnostic: None,
    };
    // Schema /1 starts before open; ready_v2 activates only after setup/baseline.
    let start_budget = || {
        plan.agent_budget.map(|budget| {
            Deadline::from_phase_timeout(
                svc.allowance_clock.clone(),
                EvalExecutionPhase::Agent,
                budget,
            )
        })
    };
    let mut budget = start_budget();
    let agent_network = network_lease(plan.networks.agent).to_owned();
    // An immediately expired Agent phase still follows environment/setup;
    // it cannot turn into a provisioning admission failure under current_v1.
    let early_budget = (!is_ready_v2(svc)
        && task.inputs.provider_setup().is_none()
        && !plan.agent_budget.is_some_and(|budget| budget.is_zero()))
    .then_some(budget.as_ref())
    .flatten();
    let control_redactions = provider_control_redactions(task, svc.provider_environment_override);
    let mut spec = agent_environment_spec(
        task,
        &image_id,
        &agent_network,
        svc.provider_environment_override,
    );
    // The deferred image-default workdir (or the unchanged authored one)
    // applies to the container create and every command window.
    spec.workdir = effective_workdir;
    let source_install = task.root_prebuilt_environment_install(&image_id);
    let opened = open_task_topology(
        svc,
        &spec,
        TaskRole::Agent,
        early_budget,
        task.topology(),
        Some(&control_redactions),
        source_install.as_ref(),
        custody_root,
    )
    .await;
    let opened = match opened {
        Ok(opened) => opened,
        Err(error) => {
            task_open_failed(&mut record, TrialStage::Provision, error);
            return Err(Box::new(record));
        }
    };
    let mut agent_guard = Some(opened.guard);
    let runtime = opened.task;
    let admission = opened.admission;
    let windows = opened.windows;
    let identity = admission.identity();
    if task.topology().is_some() {
        image_id = identity.image.clone();
    }
    record.image_id = Some(image_id.clone());
    let contexts = match phase_contexts(&runtime, task, svc, TaskRole::Agent).await {
        Ok(contexts) => contexts,
        Err(error) => {
            record.verification = stage_failed(TrialStage::Provision, error);
            close_guard(&mut agent_guard, &mut record).await;
            return Err(Box::new(record));
        }
    };
    // The factory installed retained prebuilt source before exposing this
    // context; readiness observes the actual instance without a second copy.
    if let Err(error) = healthcheck::run(
        &runtime,
        svc.clock,
        task.agent_readiness(),
        task.readiness_environment_values(false),
    )
    .await
    {
        record.verification = stage_failed(TrialStage::Provision, error);
        close_guard(&mut agent_guard, &mut record).await;
        return Err(Box::new(record));
    }
    if let Some((provider, version, mcp_adapter)) = task.inputs.provider_setup() {
        let mut setup = crate::execution::environment::provider_setup::setup_task(
            crate::execution::environment::provider_setup::TaskSetupTarget {
                task: &runtime,
                clock: svc.clock.clone(),
                network: &agent_network,
                timeout: task.provider_setup_timeout(),
            },
            provider,
            version,
            mcp_adapter,
        )
        .await;
        let failure = setup.failure.clone();
        // Version/path decisions have completed. Sanitize only their retained
        // metadata; setup's stdout/stderr were protected before tail clipping.
        let secrets = aiperf_core::model::exchange::redact::SecretValues::new(
            task.output_redactions(false)
                .iter()
                .chain(control_redactions.iter())
                .map(|value| value.exposed().to_owned()),
        );
        for version in [&mut setup.requested_version, &mut setup.installed_version]
            .into_iter()
            .flatten()
        {
            *version = secrets.redact_text(version);
        }
        for command in &mut setup.commands {
            for arg in &mut command.argv {
                *arg = secrets.redact_text(arg);
            }
        }
        record.provider_setup = Some(setup);
        if let Some(reason) = failure {
            record.verification = stage_failed(TrialStage::Provision, reason);
            close_guard(&mut agent_guard, &mut record).await;
            return Err(Box::new(record));
        }
        budget = start_budget();
    }
    let mut baseline_capture = None;
    let base_tree = if authority == Some(VerificationAuthority::FrozenPatch) {
        let baseline = if let Some(program) = program {
            match fresh_replay::capture(
                task,
                runtime.clone(),
                &contexts.harness,
                svc,
                program.cancellation,
            )
            .await
            {
                Ok(captured) => {
                    let baseline = captured
                        .snapshot_for(&runtime, task)
                        .map(|snapshot| ProvisionedBaseline {
                            commit: snapshot.commit.clone(),
                            tree: snapshot.tree.clone(),
                        })
                        .map_err(|error| error.to_string());
                    record.image_id = Some(runtime.identity().image);
                    record.effective_workdir = Some(contexts.harness.cwd.clone());
                    baseline_capture = Some(captured);
                    baseline
                }
                Err(error) => Err(error),
            }
        } else {
            read_baseline(&runtime, &contexts.harness, svc).await
        };
        match baseline {
            Ok(baseline) => {
                record.base_commit = Some(baseline.commit);
                record.base_tree = Some(baseline.tree.clone());
                Some(baseline.tree)
            }
            Err(error) => {
                record.verification = stage_failed(TrialStage::Provision, error);
                close_guard(&mut agent_guard, &mut record).await;
                return Err(Box::new(record));
            }
        }
    } else {
        None
    };
    let dispatcher = Rc::new(
        crate::execution::environment::task_dispatcher::TaskToolDispatcher::new(
            runtime.clone(),
            svc.clock.clone(),
            10_000,
        ),
    );
    Ok(OpenedTrial {
        resource: RetainedTrialResource {
            original_step: task.original_step(),
            verification_selection: verification,
            image_id,
            network_lease: agent_network,
            agent_network: plan.networks.agent,
            agent_guard,
            admission,
            windows: Some(windows),
            baseline_capture,
        },
        record,
        terminal_evidence: None,
        base_tree,
        budget,
        agent_allowance: plan.agent_budget,
        is_agent_allowance_started: false,
        task: runtime,
        contexts,
        dispatcher,
    })
}

struct PhaseContexts {
    harness: TaskCommandContext,
    verifier: TaskCommandContext,
}

async fn phase_contexts(
    runtime: &TaskRuntime,
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    role: TaskRole,
) -> Result<PhaseContexts, String> {
    let deadline = Deadline::from_timeout(svc.clock.clone(), HARNESS_COMMAND_TIMEOUT);
    runtime
        .retain_diagnostic_redactions(task.output_redactions(role == TaskRole::Verifier))
        .map_err(|error| error.to_string())?;
    // Fresh verification retains credential protection without receiving the
    // Agent's provider delivery environment.
    runtime
        .retain_diagnostic_redactions(&provider_control_redactions(
            task,
            svc.provider_environment_override,
        ))
        .map_err(|error| error.to_string())?;
    if let Some(scope) = &svc.persistence_secrets {
        if role == TaskRole::Agent {
            runtime
                .bind_persistence_secrets(scope.clone())
                .map_err(|error| error.to_string())?;
        } else {
            // Fresh Verifier may inherit Agent files/credential echoes, but
            // cannot add its private values into the closed Agent history.
            runtime
                .retain_diagnostic_provenance(
                    &scope
                        .snapshot()
                        .map_err(|_| "persistence provenance unavailable".to_owned())?,
                )
                .map_err(|error| error.to_string())?;
        }
    }
    if role == TaskRole::Agent {
        runtime
            .set_agent_environment(task.agent_environment_values().clone())
            .map_err(|error| error.to_string())?;
    }
    let harness = runtime
        .resolve_user("0", &deadline)
        .await
        .map_err(|e| e.to_string())?;
    if task.verifier.is_some() && role == TaskRole::Agent {
        // Independent verifier identity/environment belongs only to its own
        // admitted instance, never a user lookup or delivery map in the Agent.
        return Ok(PhaseContexts {
            harness,
            verifier: runtime
                .command_context()
                .map_err(|error| error.to_string())?
                .clone(),
        });
    }
    let mut verifier = match task.manifest.verifier_user.as_deref() {
        Some(user) => runtime
            .resolve_user(user, &deadline)
            .await
            .map_err(|e| e.to_string())?,
        None => runtime
            .command_context()
            .map_err(|e| e.to_string())?
            .clone(),
    };
    verifier
        .environment
        .extend(task.manifest.verifier_environment.clone());
    runtime
        .set_verifier_environment(task.verifier_environment_values().clone())
        .map_err(|error| error.to_string())?;
    Ok(PhaseContexts { harness, verifier })
}

fn is_ready_v2(svc: &TrialServices<'_>) -> bool {
    svc.budgets
        .is_some_and(|b| b.policy == crate::model::wire::budget::BudgetPolicy::ReadyV2)
}

/// Open a guarded exact task through the shared factory, with per-role provision bounds.
pub async fn open_task(
    svc: &TrialServices<'_>,
    spec: &ResolvedEnvironmentSpec,
    role: TaskRole,
    legacy_agent_budget: Option<&Deadline>,
    source_install: Option<&crate::execution::task_runtime::TaskSourceInstall>,
) -> Result<crate::execution::task_runtime::OpenedTask, TaskRuntimeError> {
    open_task_topology(
        svc,
        spec,
        role,
        legacy_agent_budget,
        None,
        None,
        source_install,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn open_task_topology(
    svc: &TrialServices<'_>,
    spec: &ResolvedEnvironmentSpec,
    role: TaskRole,
    legacy_agent_budget: Option<&Deadline>,
    topology: Option<&crate::execution::task_runtime::TaskTopologyRequest>,
    control_redactions: Option<&[aiperf_workloads::agent::api::environment::SecretValue]>,
    source_install: Option<&crate::execution::task_runtime::TaskSourceInstall>,
    custody_root: Option<&std::fs::File>,
) -> Result<crate::execution::task_runtime::OpenedTask, TaskRuntimeError> {
    let seconds = svc.budgets.and_then(|b| match role {
        TaskRole::Agent => b.agent_provision_seconds,
        TaskRole::Verifier => b.verifier_provision_seconds,
    });
    let duration = seconds
        .map(Duration::try_from_secs_f64)
        .transpose()
        .map_err(|_| TaskRuntimeError::Admission)?
        .unwrap_or(Duration::from_secs(120));
    // The physical task id names this open's `aiperf-task-<label>-<id>`
    // resources and keys custody's delete-by-id of superseded generations, so
    // each open takes an independent OS-random incarnation, minted before any
    // custody directory exists. The logical execution identity stays derived.
    let id = aiperf_core::rng::os_entropy::hex::<16>().map_err(|_| TaskRuntimeError::Admission)?;
    // Bind this open's resource custody when the trial carries an execution
    // identity and an owned custody directory: the journal proves restart /
    // recreate transitions and lets close delete superseded predecessor
    // generations by ID instead of releasing capacity over unaccounted
    // resources. Per-(execution-generation, role) directories keep verify-only
    // reruns and the agent/verifier opens of one trial disjoint.
    let custody_factory;
    let factory = match bind_trial_custody(svc, role, custody_root)? {
        Some(recorder) => {
            custody_factory = svc.factory.clone().with_resource_custody(recorder);
            &custody_factory
        }
        None => svc.factory,
    };
    let mut prepared = factory.admit(TaskAdmissionRequest {
        topology,
        source_install,
        spec,
        label: svc.label,
        task_id: &id,
        role,
        execution: svc.execution,
    })?;
    if let Some(control_redactions) = control_redactions {
        // Admission still validates and delivers the original private map.
        // Delivery classification is not sensitivity provenance: public MCP
        // header carriers must not become live-output replacement needles.
        prepared.inputs.control_redactions = control_redactions.to_vec();
    }
    let _permit = acquire_docker_op(svc).await;
    let budget = if is_ready_v2(svc) {
        let admission = svc
            .budgets
            .and_then(|b| b.admission_wait_seconds)
            .ok_or(TaskRuntimeError::Admission)?;
        let admission =
            Duration::try_from_secs_f64(admission).map_err(|_| TaskRuntimeError::Admission)?;
        OpenTaskBudget::ReadyV2 {
            admission_wait: Deadline::from_timeout(svc.clock.clone(), admission),
            provision_timeout: duration,
        }
    } else {
        let duration = match legacy_agent_budget {
            Some(agent) => duration.min(agent.remaining().map_err(|_| TaskRuntimeError::Deadline)?),
            None => duration,
        };
        OpenTaskBudget::CurrentV1(Deadline::from_timeout(svc.clock.clone(), duration))
    };
    factory
        .open_task(&prepared, open_context(svc), budget)
        .await
}

/// This open's custody recorder when the trial carries an execution
/// identity and an owned custody directory: the append-only journal proves
/// restart/recreate transitions and lets close delete superseded predecessor
/// generations by ID rather than releasing capacity over unaccounted
/// resources. The journal is created descriptor-relative, private,
/// create-new and no-follow below `custody/gen-<generation>/<role>` under the
/// trial's already-owned root. The shared `custody/` and `gen-<generation>`
/// parents are opened when a sibling role or a prior open of this trial
/// already created them; the `<role>` leaf stays exclusive, so a reused
/// (generation, role) journal fails the open closed instead of overwriting
/// another open's accounting. Program verifiers use the original held per-step
/// directory, so independent resources keep disjoint journals without changing
/// their logical execution generation. A custody-journal failure fails the open
/// closed.
#[cfg(unix)]
fn bind_trial_custody(
    svc: &TrialServices<'_>,
    role: TaskRole,
    custody_root: Option<&std::fs::File>,
) -> Result<
    Option<crate::execution::task_custody::recording::TaskResourceCustodyRecorder>,
    TaskRuntimeError,
> {
    use aiperf_core::fsio::artifact_file::create_private_directory_at;
    use aiperf_core::fsio::artifact_file::open_directory_at;
    use aiperf_core::fsio::artifact_file::open_directory_no_follow;
    let Some(execution) = svc.execution else {
        return Ok(None);
    };
    let root = match custody_root {
        Some(root) => root.try_clone().map_err(|_| TaskRuntimeError::Uncertain)?,
        None => match svc.custody_directory.as_deref() {
            Some(root) => {
                open_directory_no_follow(root).map_err(|_| TaskRuntimeError::Uncertain)?
            }
            None => return Ok(None),
        },
    };
    // Shared parents are open-or-create: the agent and verifier opens of one
    // trial share `custody/gen-<generation>`, and either may arrive first.
    // A non-directory or symlink entry fails closed (no-follow open, then an
    // exclusive create that refuses the existing entry).
    let open_or_create =
        |directory: &std::fs::File, name: &str| match open_directory_at(directory, name) {
            Ok(opened) => Ok(opened),
            Err(_) => create_private_directory_at(directory, name)
                .map_err(|_| TaskRuntimeError::Uncertain),
        };
    let role_leaf = match role {
        TaskRole::Agent => "agent",
        TaskRole::Verifier => "verifier",
    };
    let custody = open_or_create(&root, "custody")?;
    let generation = open_or_create(&custody, &format!("gen-{}", execution.generation))?;
    // Exclusive: one journal per (generation, role); reuse fails the open.
    let role_directory = create_private_directory_at(&generation, role_leaf)
        .map_err(|_| TaskRuntimeError::Uncertain)?;
    crate::execution::task_custody::recording::TaskResourceCustodyRecorder::create_new(
        &role_directory,
        (*execution).clone(),
        role,
    )
    .map(Some)
    .map_err(|_| TaskRuntimeError::Uncertain)
}

/// Non-Unix hosts cannot establish the custody journal contract
/// (task_custody.rs fails closed there), so the default composition binds no
/// recorder and keeps its pre-existing close semantics: recreate transitions
/// are unjournaled and superseded generations are not deleted by ID at close.
/// This is a deliberate Unix-only contract, not a silent degradation of the
/// journaled path; the task-ledger provider is unaffected (it records custody
/// through its mechanism source and never sets a custody directory).
#[cfg(not(unix))]
fn bind_trial_custody(
    svc: &TrialServices<'_>,
    _role: TaskRole,
    _custody_root: Option<&std::fs::File>,
) -> Result<
    Option<crate::execution::task_custody::recording::TaskResourceCustodyRecorder>,
    TaskRuntimeError,
> {
    let _ = svc;
    Ok(None)
}

/// Freeze only after the shared command barrier has settled every admitted
/// Agent command. Quiescence preserves the exact task generation; guard/reaper
/// close remains the sole resource-deletion owner.
async fn freeze_stage(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    opened: OpenedTrial,
    quiescence: Option<TaskQuiescence>,
    cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
) -> AgentStage {
    let task_name = task.manifest.name.as_str();
    tracing::debug!(task = task_name, stage = ?TrialStage::Freeze, "trial stage started");
    let started_ns = svc.clock.now_ns();
    let stage = freeze_stage_inner(task, svc, opened, quiescence, cancellation).await;
    tracing::debug!(
        task = task_name,
        stage = ?TrialStage::Freeze,
        elapsed =
            ?Duration::from_nanos(u64::try_from(svc.clock.now_ns().saturating_sub(started_ns)).unwrap_or(0)),
        "trial stage finished"
    );
    stage
}

async fn freeze_stage_inner(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    mut opened: OpenedTrial,
    quiescence: Option<TaskQuiescence>,
    cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
) -> AgentStage {
    let quiescence = match quiescence {
        Some(quiescence) => quiescence,
        None => match quiesce_agent_for_capture(svc, &opened).await {
            Ok(quiescence) => quiescence,
            Err(error) => {
                opened.record.verification = stage_failed(TrialStage::Freeze, error.to_string());
                return AgentStage::Terminal(Box::new(opened.close().await));
            }
        },
    };
    if let Err(error) = opened
        .task
        .validate_quiesced_resources(
            &quiescence,
            &Deadline::from_timeout(svc.clock.clone(), Duration::from_secs(60)),
        )
        .await
    {
        opened.record.verification = stage_failed(TrialStage::Freeze, error.to_string());
        return AgentStage::Terminal(Box::new(opened.close().await));
    }
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        opened.record.verification = VerifyRecord::NotRun {};
        return AgentStage::Terminal(Box::new(opened.close().await));
    }
    if let Err(error) = collect_agent_artifacts(task, svc, &mut opened, cancellation).await {
        opened.record.verification = stage_failed(TrialStage::Freeze, error.to_string());
        return AgentStage::Terminal(Box::new(opened.close().await));
    }
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        opened.record.verification = VerifyRecord::NotRun {};
        return AgentStage::Terminal(Box::new(opened.close().await));
    }
    // A followed recreate may advance generation/image while the immutable
    // task, backend, site, resource and container selection must remain pinned.
    let adopted = opened.task.identity();
    let admitted = opened.resource.admission.identity();
    if adopted.task_id != admitted.task_id
        || adopted.backend != admitted.backend
        || adopted.site != admitted.site
        || adopted.resource != admitted.resource
        || adopted.container != admitted.container
    {
        opened.record.verification =
            stage_failed(TrialStage::Freeze, "task identity changed before freeze");
        return AgentStage::Terminal(Box::new(opened.close().await));
    }
    if let Some(base_tree) = &opened.base_tree {
        match freeze(&opened.task, &opened.contexts.harness, svc, base_tree).await {
            Ok(Frozen::Patch(patch)) => opened.record.patch = Some(patch),
            Err(error) => {
                opened.record.verification = stage_failed(TrialStage::Freeze, error);
                return AgentStage::Terminal(Box::new(opened.close().await));
            }
        }
    }
    if let Some(captured) = opened.resource.baseline_capture.as_ref() {
        let input = opened
            .record
            .patch
            .as_ref()
            .ok_or_else(|| "original window delta missing".to_owned())
            .and_then(|patch| {
                captured
                    .input_for(&opened.task, task, patch)
                    .map_err(|error| error.to_string())
            });
        match input {
            Ok(input) => opened.record.fresh_replay = Some(input),
            Err(error) => {
                opened.record.verification = stage_failed(TrialStage::Freeze, error);
                return AgentStage::Terminal(Box::new(opened.close().await));
            }
        }
    }
    // Retain full diagnostic values, never producer identities or reopened Agent history.
    let diagnostic_values = match svc
        .persistence_secrets
        .as_ref()
        .map(|scope| scope.snapshot())
        .transpose()
    {
        Ok(values) => values.unwrap_or_default(),
        Err(_) => {
            opened.record.verification =
                stage_failed(TrialStage::Freeze, "persistence provenance unavailable");
            return AgentStage::Terminal(Box::new(opened.close().await));
        }
    };
    let diagnostic_values =
        diagnostic_values.union(&aiperf_core::model::exchange::redact::SecretValues::new(
            task.output_redactions(false)
                .iter()
                .chain(provider_control_redactions(task, svc.provider_environment_override).iter())
                .map(|value| value.exposed().to_owned()),
        ));
    let OpenedTrial {
        resource,
        record,
        terminal_evidence,
        task,
        contexts,
        ..
    } = opened;
    // The barrier identity is the quiescence-minted one: it reflects every
    // restart/recreate transition legitimately followed up to the freeze. The
    // admission identity is the original pin and must not be re-demanded here.
    let identity = quiescence.identity().clone();
    AgentStage::Frozen(Box::new(FrozenTrial {
        resource,
        record,
        terminal_evidence,
        task,
        identity,
        contexts,
        quiescence,
        verifier_custody: None,
        diagnostic_values,
    }))
}

fn validated_verifier_image(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
) -> Result<Option<String>, String> {
    let Some(verifier) = task.verifier.as_ref() else {
        return Ok(None);
    };
    if verifier.image.is_some() && verifier.registry_image.is_some() {
        return Err("separate verifier has conflicting local and registry identities".into());
    }
    if let Some(image) = verifier.image.as_ref() {
        if image.source_digest != verifier.source_digest
            || verifier.workdir.as_deref() != Some(image.workdir.as_str())
        {
            return Err(
                "separate verifier source or workdir differs from its prepared identity".into(),
            );
        }
        let runtime = svc
            .image_runtime
            .as_deref()
            .ok_or("Docker verifier identity inspection unavailable")?;
        image.verify(runtime).map_err(|error| error.to_string())?;
    } else if let Some(image) = verifier.registry_image.as_ref() {
        crate::model::wire::image::verify_registry_metadata(
            &image.identity,
            image.manifest_json.as_bytes(),
            image.config_json.as_bytes(),
        )
        .map_err(|error| error.to_string())?;
    } else {
        return Err("separate verifier image was not pinned before the trial".into());
    }
    task.verifier_image_reference()
        .map(Some)
        .ok_or_else(|| "separate verifier immutable identity unavailable".into())
}

/// Resolve the task image before opening any task: build and pin `environment/`
/// through the shared daemon-platform decision ([`TaskImage::Build`]), re-verify
/// a Docker ledger image against the daemon ([`TaskImage::Prepared`]), or
/// validate pinned platform manifest/config bytes and return the registry
/// digest reference ([`TaskImage::Registry`]). The returned evidence carries
/// the image ID and the emulation label the trial runs under.
pub async fn provision_task_image(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
) -> Result<ProvisionedTaskImage, EvalExecutionError> {
    if task
        .environment_build_timeout()
        .is_some_and(|timeout| timeout.is_zero())
    {
        return Err(EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::CollectionHook,
            timeout: Duration::ZERO,
        });
    }
    if task.openlab_image_pin().is_some() && matches!(&task.image, TaskImage::Prepared(_)) {
        return Err(EvalExecutionError::InvalidRecipe(
            "Open Lab descriptor-pinned tasks cannot execute an unproven Docker ledger image",
        ));
    }
    if let Some(topology) = task.topology() {
        // This is an explicit pre-create source request, not a claimed main
        // image identity. The factory replaces it with observed service image bytes.
        return Ok(ProvisionedTaskImage {
            image_id: format!("topology-source:{}", topology.topology.custody_digest()),
            emulation: None,
        });
    }
    if let TaskImage::Registry(prepared) = &task.image {
        crate::model::wire::image::verify_registry_metadata(
            &prepared.identity,
            prepared.manifest_json.as_bytes(),
            prepared.config_json.as_bytes(),
        )
        .map_err(|e| EvalExecutionError::InvalidWorkspace(e.to_string()))?;
        return Ok(ProvisionedTaskImage {
            image_id: prepared.identity.image_reference(),
            emulation: None,
        });
    }
    let runtime = svc.image_runtime.as_deref().ok_or_else(|| {
        EvalExecutionError::InvalidWorkspace(
            "Docker image preparation is unavailable for this task provider".into(),
        )
    })?;
    let _docker_op = acquire_docker_op(svc).await;
    match &task.image {
        TaskImage::Build => build_task_image_observed(runtime, task, &task_image_tag(task)),
        TaskImage::Prepared(prepared) => {
            prepared.verify(runtime)?;
            Ok(ProvisionedTaskImage {
                image_id: prepared.image_id.clone(),
                emulation: prepared.emulation.clone(),
            })
        }
        TaskImage::Registry(_) => Err(EvalExecutionError::InvalidWorkspace(
            "a registry task image is pulled, not provisioned through Docker".into(),
        )),
    }
}

/// One oracle trial (eligibility): the task's reference solution in place
/// of an agent.
#[derive(Debug)]
pub enum OracleRun {
    /// Actual authored program result, preserving the final verifier separately
    /// from the parent aggregate. Errors retain their genuine failing record.
    Program {
        /// Shared lifecycle/composition outcome, not a singleton-per-step loop.
        result: Result<StepProgramOutcome, StepProgramError>,
        /// Actual published predecessors retained for later-failure diagnostics.
        /// Empty on success, where `result.steps` owns the complete records.
        completed_prefix: Vec<TrialRecord>,
    },
    /// The package has no `solution/solve.sh`; nothing ran.
    NoSolution,
    /// The oracle ran to a terminal record.
    Ran {
        /// The trial record (image, base, patch, verification).
        record: Box<TrialRecord>,
        /// How `solve.sh` terminated, when it ran.
        solve: Option<ToolTermination>,
    },
}

/// Runs `task`'s `solution/solve.sh` once (k = 1) through the trial
/// lifecycle: Provision as for an agent; the solution directory installed
/// at `/solution` (as root, Harbor's `chmod +x`) and `solve.sh` run through
/// the environment's non-catalogued terminal launcher (`bash_terminal`,
/// never the model's nonfatal observation path) as the task user in the
/// workdir, bounded by the Agent budget less the termination reserve, so a
/// timed-out `solve.sh` ends in a proven exit-124 with the container kept;
/// then the same Freeze and Verify an agent trial takes.
/// A non-zero or timed-out `solve.sh` is still frozen and verified, as
/// Harbor's oracle trial is: the verifier decides eligibility.
///
/// Authored programs require `program`'s original output custody and exact
/// per-ordinal plans. They consume the retained prepared bindings through the
/// same `LifecycleStepDriver` and `execute_step_program`; no singleton loop or
/// root binding reconstruction is admitted. `plan` is used only by the ordinary
/// singleton route, whose absent reference-work fields and noncancelled result bytes stay unchanged.
/// The one outer `cancellation` latch reaches both routes' original terminal,
/// quiescence, freeze and verifier admission; cancellation never drops cleanup.
pub async fn run_oracle_attempt(
    task: &BoundHarborTask,
    plan: TrialPlan,
    svc: &TrialServices<'_>,
    cancellation: Option<&CancelLatch>,
    program: Option<OracleProgramContext<'_>>,
) -> OracleRun {
    if let Some(program) = program {
        let execution = reference_solution::run_program(task, svc, cancellation, program);
        #[cfg(test)]
        eprintln!(
            "Oracle program phase future bytes {}",
            std::mem::size_of_val(&execution)
        );
        return Box::pin(execution).await;
    }
    // The program route must not inherit the singleton lifecycle's poll frame.
    Box::pin(run_singleton_oracle_attempt(task, plan, svc, cancellation)).await
}

async fn run_singleton_oracle_attempt(
    task: &BoundHarborTask,
    plan: TrialPlan,
    svc: &TrialServices<'_>,
    cancellation: Option<&CancelLatch>,
) -> OracleRun {
    if task
        .imported()
        .is_some_and(|imported| imported.package.execution_plan().steps().len() > 1)
    {
        return OracleRun::Ran {
            record: Box::new(TrialRecord::failed(
                TrialStage::Oracle,
                "Oracle program requires original prepared bindings and durable output custody",
            )),
            solve: None,
        };
    }
    let key = VerifyStage::enter();
    let Some(solution) = task
        .private
        .solution(&key)
        .filter(|solution| solution.join("solve.sh").is_file())
    else {
        return OracleRun::NoSolution;
    };
    let provisioning = provision_stage(
        task,
        plan,
        StepVerificationSelection::Enabled,
        svc,
        None,
        ProvisionPurpose::ReferenceSolution,
        None,
    );
    #[cfg(test)]
    eprintln!(
        "Oracle provision phase future bytes {}",
        std::mem::size_of_val(&provisioning)
    );
    let mut opened = match Box::pin(provisioning).await {
        Ok(opened) => opened,
        Err(record) => {
            return OracleRun::Ran {
                record,
                solve: None,
            };
        }
    };
    let solve = if cancellation.is_some_and(|latch| latch.source().is_some()) {
        None
    } else {
        if let Err(reason) = prepare_authored_step(task, &opened, svc).await {
            opened.record.verification = stage_failed(TrialStage::Provision, reason);
            let stage =
                finish_agent_stage(svc, opened, cancellation, AgentCompletion::CloseTerminal)
                    .await
                    .finish(task, svc, cancellation)
                    .await;
            let record = match stage {
                AgentStage::Terminal(record) => record,
                AgentStage::Frozen(frozen) => Box::new(frozen.close_unverified().await),
            };
            return OracleRun::Ran {
                record,
                solve: None,
            };
        }
        match reference_solution::run_solution(svc, &mut opened, solution, cancellation).await {
            Ok(solve) => solve,
            Err(reason) => {
                opened.record.verification = stage_failed(TrialStage::Oracle, reason);
                let record = if cancellation.is_some_and(|latch| latch.source().is_some()) {
                    let stage = finish_agent_stage(
                        svc,
                        opened,
                        cancellation,
                        AgentCompletion::CloseTerminal,
                    )
                    .await
                    .finish(task, svc, cancellation)
                    .await;
                    match stage {
                        AgentStage::Terminal(record) => record,
                        AgentStage::Frozen(frozen) => Box::new(frozen.close_unverified().await),
                    }
                } else {
                    Box::new(opened.close().await)
                };
                return OracleRun::Ran {
                    record,
                    solve: None,
                };
            }
        }
    };
    let freezing = freeze_stage(task, svc, opened, None, cancellation);
    #[cfg(test)]
    eprintln!(
        "Oracle freeze phase future bytes {}",
        std::mem::size_of_val(&freezing)
    );
    let record = match Box::pin(freezing).await {
        AgentStage::Terminal(record) => *record,
        AgentStage::Frozen(frozen) => {
            let verification =
                run_verify_stage(task, plan, svc, cancellation, *frozen, async |_| Ok(()));
            #[cfg(test)]
            eprintln!(
                "Oracle verify phase future bytes {}",
                std::mem::size_of_val(&verification)
            );
            Box::pin(verification).await
        }
    };
    OracleRun::Ran {
        record: Box::new(record),
        solve,
    }
}

/// Verify a frozen trial: in place in the agent container, or fresh in a
/// new container from the same image (the agent container is released
/// first). Every environment is closed before return.
///
/// A fresh verifier on a public authored network owns its lease; an
/// operator-narrowed no-network verifier keeps `--network none`. In-place
/// verification runs in the agent container.
pub async fn run_verify_stage(
    task: &BoundHarborTask,
    plan: TrialPlan,
    svc: &TrialServices<'_>,
    cancellation: Option<&CancelLatch>,
    frozen: FrozenTrial,
    on_agent_closed: impl for<'a> AsyncFnOnce(
        ClosedAgentForFreshVerify<'a>,
    ) -> Result<(), FreshVerifyPublicationError>,
) -> TrialRecord {
    let task_name = task.manifest.name.as_str();
    let verify_started_ns = svc.clock.now_ns();
    let record =
        run_verify_stage_inner(task, plan, svc, cancellation, frozen, on_agent_closed).await;
    // The verify stage's failure (or a freeze/teardown failure it records)
    // surfaces here with its stage and cause; the verify duration is the
    // trial's closing timing.
    if let VerifyRecord::Failed(failure) = &record.verification {
        tracing::warn!(
            task = task_name,
            stage = ?failure.stage,
            reason = %failure.reason,
            "trial stage failed"
        );
    }
    tracing::debug!(
        task = task_name,
        stage = ?TrialStage::Verify,
        elapsed = ?Duration::from_nanos(
            u64::try_from(svc.clock.now_ns().saturating_sub(verify_started_ns)).unwrap_or(0)
        ),
        "trial stage finished"
    );
    record
}

async fn authenticate_original_compose_image_payloads(
    payloads: Option<crate::execution::compose::images::ComposeImagePayloads>,
    reaper: &Rc<EnvironmentReaper>,
) -> Result<
    Option<crate::execution::compose::images::AuthenticatedComposeImagePayloads>,
    FreshVerifyPublicationError,
> {
    let Some(payloads) = payloads else {
        return Ok(None);
    };
    artifact::io::run(reaper, move || {
        payloads
            .authenticate(|| artifact::io::checkpoint().map_err(io::Error::other))
            .map_err(|_| "original Compose image payload authentication failed".to_owned())
    })
    .await
    .map(Some)
    .map_err(|_| FreshVerifyPublicationError)
}

async fn run_verify_stage_inner(
    task: &BoundHarborTask,
    plan: TrialPlan,
    svc: &TrialServices<'_>,
    cancellation: Option<&CancelLatch>,
    frozen: FrozenTrial,
    on_agent_closed: impl for<'a> AsyncFnOnce(
        ClosedAgentForFreshVerify<'a>,
    ) -> Result<(), FreshVerifyPublicationError>,
) -> TrialRecord {
    let FrozenTrial {
        resource,
        mut record,
        terminal_evidence: _terminal_evidence,
        task: agent_task,
        identity,
        contexts,
        quiescence,
        verifier_custody,
        diagnostic_values,
    } = frozen;
    if !resource.original_step.is_bound_to(task) {
        let mut resource = resource;
        record.verification =
            stage_failed(TrialStage::Verify, "frozen task source selection changed");
        resource.close(&mut record).await;
        return record;
    }
    let verification_services = TrialServices {
        persistence_secrets: Some(
            aiperf_core::model::exchange::redact::PersistenceSecrets::new(diagnostic_values),
        ),
        ..svc.clone()
    };
    let svc = &verification_services;
    let RetainedTrialResource {
        image_id,
        mut agent_guard,
        windows,
        ..
    } = resource;
    // This entry point finishes a singleton trial; it never admits a successor.
    drop(windows);
    drop(quiescence);
    if agent_task.identity() != identity {
        record.verification = stage_failed(TrialStage::Verify, "frozen task identity changed");
        close_guard(&mut agent_guard, &mut record).await;
        return record;
    }
    if task.verifier.is_some() {
        if plan.verify == VerifyMode::InPlace {
            record.verification = stage_failed(
                TrialStage::Verify,
                "authored separate verifier requires fresh verification",
            );
            close_guard(&mut agent_guard, &mut record).await;
            return record;
        }
        if record
            .artifacts
            .iter()
            .any(|artifact| matches!(artifact.outcome, ArtifactOutcome::Unsupported))
        {
            record.verification = stage_failed(
                TrialStage::Verify,
                "separate verifier artifact shape is unsupported by the canonical transfer boundary",
            );
            close_guard(&mut agent_guard, &mut record).await;
            return record;
        }
    }
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        close_guard(&mut agent_guard, &mut record).await;
        return record;
    }
    let key = VerifyStage::enter();
    let verifier_timeout =
        crate::execution::task::timing::verifier_allowance(task.verifier_timeout());
    if verifier_timeout.is_zero() {
        record.verification = stage_failed(
            TrialStage::Verify,
            EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::Verifier,
                timeout: verifier_timeout,
            }
            .to_string(),
        );
        close_guard(&mut agent_guard, &mut record).await;
        return record;
    }
    let task_name = task.manifest.name.as_str();
    tracing::debug!(task = task_name, timeout = ?verifier_timeout, "running the verifier");
    match record.verification_authority {
        Some(VerificationAuthority::LiveEnvironment) => {
            if let Err(error) = verify_live_window(
                task,
                svc,
                &key,
                &agent_task,
                &contexts,
                verifier_timeout,
                cancellation,
                &mut record,
            )
            .await
            {
                record.verification = stage_failed(TrialStage::Verify, error.to_string());
                close_guard(&mut agent_guard, &mut record).await;
                return record;
            }
            close_guard(&mut agent_guard, &mut record).await;
        }
        Some(
            authority @ (VerificationAuthority::FrozenPatch
            | VerificationAuthority::DeclaredArtifacts),
        ) => {
            // The resource envelope is max(agent, verifier), not their sum.
            // An absent guard or uncertain close cannot establish original closure.
            if agent_guard.is_none() || !close_guard(&mut agent_guard, &mut record).await {
                record.verification = stage_failed(
                    TrialStage::Teardown,
                    "agent cleanup is uncertain; fresh verification remains fenced",
                );
                return record;
            }
            let compose_image_payloads = match authenticate_original_compose_image_payloads(
                svc.compose_image_payloads.clone(),
                svc.reaper,
            )
            .await
            {
                Ok(payloads) => payloads,
                Err(error) => {
                    record.verification = stage_failed(TrialStage::Freeze, error.to_string());
                    return record;
                }
            };
            if on_agent_closed(ClosedAgentForFreshVerify {
                record: &record,
                identity: &identity,
                execution: svc.execution,
                authority,
                network: plan.networks.verifier,
            })
            .await
            .is_err()
            {
                record.verification =
                    stage_failed(TrialStage::Freeze, FreshVerifyPublicationError.to_string());
                return record;
            }
            // Successful original close/publication stay successful. Shutdown
            // fences only the still-unstarted verifier, leaving the real state ungraded.
            if cancellation.is_some_and(|latch| latch.source().is_some()) {
                return record;
            }
            let patch = record.patch.clone();
            fresh_verify(
                task,
                svc,
                &key,
                FreshVerify {
                    released: None,
                    image_id: &image_id,
                    network: plan.networks.verifier,
                    custody_root: verifier_custody.as_ref(),
                    compose_image_payloads,
                    cancellation,
                },
                patch.as_ref(),
                &mut record,
            )
            .await;
        }
        None => {
            record.verification = stage_failed(TrialStage::Verify, "missing grading authority");
            close_guard(&mut agent_guard, &mut record).await;
        }
    }
    tracing::info!(
        target: aiperf_core::config::logging::FILE_ONLY_TARGET,
        task = task_name,
        reward = ?record.reward(),
        "verification finished"
    );
    record
}

#[allow(clippy::too_many_arguments)]
async fn verify_live_window(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    key: &VerifyStage,
    agent_task: &TaskRuntime,
    contexts: &PhaseContexts,
    verifier_timeout: Duration,
    cancellation: Option<&CancelLatch>,
    record: &mut TrialRecord,
) -> Result<(), TaskRuntimeError> {
    agent_task.retain_diagnostic_redactions(task.output_redactions(true))?;
    // `attempt_networks` admitted in-place verification only with
    // the verifier network equal to the agent container's.
    let outcome = {
        let _verifier = acquire_verifier(svc).await;
        if cancellation.is_some_and(|latch| latch.source().is_some()) {
            return Ok(());
        }
        run_verifier(
            svc,
            task,
            key,
            agent_task,
            contexts,
            PatchApply::InPlace,
            verifier_timeout,
        )
        .await
    };
    apply_verifier_outcome(record, outcome);
    Ok(())
}

/// Retained authoritative inputs for verification without another agent run.
pub struct VerifyOnlyInputs<'a> {
    /// Original reserved verification directory; no pathname is reopened when held.
    /// Callers without descriptor custody retain the existing pathname entrance.
    pub custody_root: Option<&'a std::fs::File>,
    /// Frozen root workspace change; never substituted for a separate verifier artifact bundle.
    pub patch: Option<FrozenPatch>,
    /// Distinct qualified baseline DATA admitted from the original sealed inputs.
    pub fresh_replay: Option<fresh_replay::FreshReplayInput>,
    /// Exact artifact bytes and collection outcomes retained by the original trial.
    pub artifacts: Vec<CollectedArtifact>,
    /// Original independent verifier image; absence is valid only for inherited shared verification.
    pub expected_verifier_image_id: Option<String>,
}

/// Re-verifies a frozen patch in a fresh container from the trial's pinned
/// image: the suite's verify-only retry, a resume's rerun of an interrupted
/// Verify, and `eval regrade`. The agent never reruns.
///
/// The task image is re-provisioned first (a build-cache hit when the image
/// is still present; a later process, or a daemon that dropped the image,
/// rebuilds it; a prepared ledger image is re-verified instead) and must
/// resolve to exactly `image_id`, the image the
/// original trial pinned, so the verifier runs on the same bytes the
/// agent saw. A rebuild that yields another image fails the Verify stage on
/// infrastructure rather than scoring the patch against a different tree.
/// The returned record carries the image and patch but no agent outcome
/// (the caller holds the original trial's). The verifier runs on
/// `verifier_network`, the trial's resolved verifier network
/// ([`crate::execution::task::policy::attempt_networks`]).
pub async fn run_verify_only(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    image_id: &str,
    verifier_network: PhaseNetwork,
    cancellation: Option<&CancelLatch>,
    inputs: VerifyOnlyInputs<'_>,
) -> TrialRecord {
    let task_name = task.manifest.name.as_str();
    let verify_started_ns = svc.clock.now_ns();
    let record =
        run_verify_only_inner(task, svc, image_id, verifier_network, cancellation, inputs).await;
    if let VerifyRecord::Failed(failure) = &record.verification {
        tracing::warn!(
            task = task_name,
            stage = ?failure.stage,
            reason = %failure.reason,
            "trial stage failed"
        );
    }
    tracing::debug!(
        task = task_name,
        stage = ?TrialStage::Verify,
        elapsed = ?Duration::from_nanos(
            u64::try_from(svc.clock.now_ns().saturating_sub(verify_started_ns)).unwrap_or(0)
        ),
        "trial stage finished"
    );
    record
}

async fn run_verify_only_inner(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    image_id: &str,
    verifier_network: PhaseNetwork,
    cancellation: Option<&CancelLatch>,
    inputs: VerifyOnlyInputs<'_>,
) -> TrialRecord {
    let VerifyOnlyInputs {
        custody_root,
        patch,
        fresh_replay,
        artifacts,
        expected_verifier_image_id,
    } = inputs;
    let mut record = TrialRecord {
        verification_authority: Some(if task.verifier.is_some() || patch.is_none() {
            VerificationAuthority::DeclaredArtifacts
        } else {
            VerificationAuthority::FrozenPatch
        }),
        provider_setup: None,
        image_id: Some(image_id.to_owned()),
        // A verify-only rerun provisions no agent environment; the original
        // trial's document already carries the observed workdir.
        effective_workdir: fresh_replay
            .as_ref()
            .map(|input| input.effective_workdir().to_owned()),
        image_emulation: None,
        verifier_image_id: None,
        selected_verifier_image_id: expected_verifier_image_id.clone(),
        base_commit: fresh_replay
            .as_ref()
            .map(|input| input.base_commit().to_owned()),
        base_tree: patch.as_ref().map(|patch| patch.base_tree.clone()),
        agent: None,
        agent_failure: None,
        reference_solution: None,
        external_terminal: None,
        patch: patch.clone(),
        fresh_replay,
        verification: VerifyRecord::NotRun {},
        verifier_output: None,
        verifier_artifact: None,
        secondary_stage_failures: Vec::new(),
        teardown_errors: Vec::new(),
        artifacts,
        artifact_transfer: Vec::new(),
        // Set only when a re-provision below fails with a classified
        // diagnostic (a verify-only rerun of a Build task re-provisions the
        // task image to prove the pinned identity).
        provision_diagnostic: None,
    };
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        return record;
    }
    if task
        .verifier_timeout()
        .is_some_and(|timeout| timeout.is_zero())
    {
        record.verification = stage_failed(
            TrialStage::Verify,
            EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::Verifier,
                timeout: Duration::ZERO,
            }
            .to_string(),
        );
        return record;
    }
    if !admit_fresh_replay(task, svc, cancellation, &mut record).await {
        return record;
    }
    match provision_task_image(task, svc).await {
        Ok(rebuilt) if rebuilt.image_id == image_id => {
            // The re-provision re-observes the pinned image's daemon relation:
            // the verification's own evidence carries what it ran under.
            record.image_emulation = rebuilt.emulation;
        }
        Ok(rebuilt) => {
            record.verification = stage_failed(
                TrialStage::Verify,
                format!(
                    "the re-provisioned task image {} is not the trial's pinned image \
                     {image_id}; the frozen patch is not verified against another tree",
                    rebuilt.image_id
                ),
            );
            return record;
        }
        Err(error) => {
            // A failed re-provision keeps its task-private bounded redacted
            // diagnostic for the trial-private artifact, exactly like the
            // agent-stage provision path.
            record.provision_diagnostic =
                provision_diagnostic::classified_task_private_diagnostic(&error);
            record.verification = stage_failed(TrialStage::Verify, error.to_string());
            return record;
        }
    }
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        return record;
    }
    let prepared_verifier = task.verifier_image_reference();
    if prepared_verifier.as_deref() != expected_verifier_image_id.as_deref() {
        record.verification = stage_failed(
            TrialStage::Verify,
            "retained verifier image differs from the prepared immutable verifier image",
        );
        return record;
    }
    let key = VerifyStage::enter();
    fresh_verify(
        task,
        svc,
        &key,
        FreshVerify {
            released: None,
            image_id,
            network: verifier_network,
            // A verify-only rerun runs no agent; the frozen patch re-verifies
            // on the authored verifier network.
            custody_root,
            compose_image_payloads: None,
            cancellation,
        },
        patch.as_ref(),
        &mut record,
    )
    .await;
    record
}

// Shared DATA admission before image or independent-verifier effects. This
// does not mint live window, cleanup or original Agent continuation authority.
async fn admit_fresh_replay(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    cancellation: Option<&CancelLatch>,
    record: &mut TrialRecord,
) -> bool {
    if let Some(replay) = record.fresh_replay.clone() {
        if record.verification_authority != Some(VerificationAuthority::FrozenPatch) {
            record.verification =
                stage_failed(TrialStage::Verify, "qualified replay authority differs");
            return false;
        }
        let validation = replay.validate_for(task, record, svc);
        let valid = if let Some(latch) = cancellation {
            tokio::select! {
                biased;
                result = validation => result,
                _ = latch.token().cancelled() => return false,
            }
        } else {
            validation.await
        };
        if valid.is_err() {
            record.verification = stage_failed(
                TrialStage::Verify,
                "qualified replay input integrity failed",
            );
            return false;
        }
        if cancellation.is_some_and(|latch| latch.source().is_some()) {
            return false;
        }
    }
    true
}

/// The fresh verifier container's inputs.
struct FreshVerify<'a> {
    /// The trial's pinned task image.
    image_id: &'a str,
    /// The verifier network.
    network: PhaseNetwork,
    /// Original held step namespace for this independent resource's journal.
    custody_root: Option<&'a std::fs::File>,
    /// Complete original held image DATA authenticated before publication. This
    /// remains optional until the specific Compose Fresh import owner exists.
    compose_image_payloads:
        Option<crate::execution::compose::images::AuthenticatedComposeImagePayloads>,
    /// Original caller shutdown; it never replaces execution or cleanup authority.
    cancellation: Option<&'a CancelLatch>,
    /// Private same-call witness set only by actual independent guard closure.
    released: Option<&'a std::cell::Cell<bool>>,
}

async fn close_fresh_guard(
    guard: &mut Option<AgentEnvironmentGuard>,
    record: &mut TrialRecord,
    released: Option<&std::cell::Cell<bool>>,
) -> bool {
    let had_guard = guard.is_some();
    let closed = close_guard(guard, record).await;
    if let Some(released) = released {
        released.set(had_guard && closed);
    }
    closed
}

/// Fresh verification: a new container from the pinned image on the
/// verifier network, the patch applied with the fallback ladder, then the
/// verifier.
async fn fresh_verify(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    key: &VerifyStage,
    container: FreshVerify<'_>,
    patch: Option<&FrozenPatch>,
    record: &mut TrialRecord,
) {
    let cancelled = || {
        container
            .cancellation
            .is_some_and(|latch| latch.source().is_some())
    };
    if cancelled() {
        return;
    }
    if !admit_fresh_replay(task, svc, container.cancellation, record).await {
        return;
    }
    if task.verifier.is_none() && task.topology().is_some() {
        if container.compose_image_payloads.is_some() {
            record.verification = stage_failed(
                TrialStage::Verify,
                "exact Compose image import consumer is unavailable",
            );
        } else {
            record.verification = stage_failed(
                TrialStage::Verify,
                "fresh Compose verification requires exact service-image handoff",
            );
        }
        return;
    }
    let mut verifier_topology = match task.verifier_topology(key) {
        Ok(topology) => topology,
        Err(error) => {
            record.verification = stage_failed(TrialStage::Verify, error.to_string());
            return;
        }
    };
    if let Some(request) = verifier_topology.as_mut() {
        request.topology.network = match container.network {
            PhaseNetwork::Public => ComposeNetworkPolicy::Public,
            PhaseNetwork::NoNetwork => ComposeNetworkPolicy::NoNetwork,
        };
    }
    let verifier_timeout =
        crate::execution::task::timing::verifier_allowance(task.verifier_timeout());
    let network = network_lease(container.network).to_owned();
    let _verifier = acquire_verifier(svc).await;
    if cancelled() {
        return;
    }
    let mut spec = match verifier_environment_spec(task, container.image_id, &network) {
        Ok(spec) => spec,
        Err(error) => {
            record.verification = stage_failed(TrialStage::Verify, error);
            return;
        }
    };
    // A shared verifier runs the task's tests in the trial's effective
    // workdir; when planning deferred an unauthored one, observe it from the
    // same pinned image again (Harbor's container-start rule). An authored
    // separate verifier keeps its own pinned directory.
    if task.image_workdir_pending && task.verifier.is_none() {
        spec.workdir = match crate::execution::task::image::workdir::resolve_deferred(
            task,
            svc.image_runtime.as_deref(),
            container.image_id,
        ) {
            Ok(workdir) => workdir,
            Err(error) => {
                record.verification = stage_failed(TrialStage::Verify, error.to_string());
                return;
            }
        };
    }
    if let Err(error) = validated_verifier_image(task, svc) {
        record.verification = stage_failed(TrialStage::Verify, error);
        return;
    }
    // Only the source owner can classify a captured original root tree as
    // startup data. Bundled verifier definitions never upload loose tests.
    let source_install = match task.verifier.as_ref() {
        Some(verifier) => verifier.prebuilt_environment_install(key, &spec.image),
        None => task.root_prebuilt_environment_install(&spec.image),
    };
    if cancelled() {
        return;
    }
    let opened = match open_task_topology(
        svc,
        &spec,
        TaskRole::Verifier,
        None,
        verifier_topology.as_ref(),
        Some(task.output_redactions(true)),
        source_install.as_ref(),
        container.custody_root,
    )
    .await
    {
        Ok(opened) => opened,
        Err(error) => {
            task_open_failed(record, TrialStage::Verify, error);
            return;
        }
    };
    let mut verify_guard = Some(opened.guard);
    let runtime = opened.task;
    if cancelled() {
        close_fresh_guard(&mut verify_guard, record, container.released).await;
        return;
    }
    if task.verifier.is_some() {
        record.verifier_image_id = Some(spec.image.clone());
    }
    if cancelled() {
        close_fresh_guard(&mut verify_guard, record, container.released).await;
        return;
    }
    let contexts = match phase_contexts(&runtime, task, svc, TaskRole::Verifier).await {
        Ok(contexts) => contexts,
        Err(error) => {
            record.verification = stage_failed(TrialStage::Verify, error);
            close_fresh_guard(&mut verify_guard, record, container.released).await;
            return;
        }
    };
    if cancelled() {
        close_fresh_guard(&mut verify_guard, record, container.released).await;
        return;
    }
    if let Err(error) = healthcheck::run(
        &runtime,
        svc.clock,
        task.verifier_readiness(),
        task.readiness_environment_values(true),
    )
    .await
    {
        record.verification = stage_failed(TrialStage::Verify, error);
        close_fresh_guard(&mut verify_guard, record, container.released).await;
        return;
    }
    if cancelled() {
        close_fresh_guard(&mut verify_guard, record, container.released).await;
        return;
    }
    if record.verification_authority == Some(VerificationAuthority::DeclaredArtifacts) {
        if let Err(error) = prepare_verifier_directory(svc, &runtime, &contexts).await {
            record.verification = stage_failed(TrialStage::Verify, error);
            close_fresh_guard(&mut verify_guard, record, container.released).await;
            return;
        }
        if cancelled() {
            close_fresh_guard(&mut verify_guard, record, container.released).await;
            return;
        }
        let declarations = task.inputs.declared_artifacts();
        let mut has_unrecorded_provenance = false;
        for (ordinal, captured) in record.artifacts.iter().enumerate() {
            if captured.declaration.service_presence().is_none() {
                record
                    .artifact_transfer
                    .push(ArtifactTransferIssue::Unavailable {
                        ordinal,
                        cause: ArtifactTransferCause::DeclarationProvenanceUnavailable,
                    });
                has_unrecorded_provenance = true;
            }
        }
        if has_unrecorded_provenance {
            record.verification = stage_failed(
                TrialStage::Verify,
                "exact artifact manifest regeneration is unavailable: original service provenance was not recorded",
            );
            close_fresh_guard(&mut verify_guard, record, container.released).await;
            return;
        }
        if declarations.len() != record.artifacts.len()
            || declarations
                .iter()
                .zip(&record.artifacts)
                .any(|(declaration, captured)| declaration != &captured.declaration)
        {
            record.verification = stage_failed(
                TrialStage::Verify,
                "captured artifact declarations differ from task inputs",
            );
            close_fresh_guard(&mut verify_guard, record, container.released).await;
            return;
        }
        let collected = record.artifacts.clone();
        let projected = match artifact::io::run(svc.reaper, move || {
            artifact::projection::prepare_verifier_artifacts(&collected)
        })
        .await
        {
            Ok(projected) => projected,
            Err(error) => {
                record.verification = stage_failed(TrialStage::Verify, error);
                close_fresh_guard(&mut verify_guard, record, container.released).await;
                return;
            }
        };
        for (index, application) in projected.applications.iter().enumerate() {
            if *application == artifact::projection::HostApplication::FailedPrefix {
                tracing::warn!(
                    index,
                    "artifact host projection retained a prefix after a file/directory conflict"
                );
            }
        }
        let is_lookup_blocked = projected
            .issues
            .iter()
            .any(|issue| matches!(issue, ArtifactTransferIssue::Unavailable { .. }));
        record.artifact_transfer.extend(projected.issues);
        if is_lookup_blocked {
            record.verification = stage_failed(
                TrialStage::Verify,
                "exact artifact final-view regeneration is unavailable; see private artifact_transfer evidence",
            );
            close_fresh_guard(&mut verify_guard, record, container.released).await;
            return;
        }
        if cancelled() {
            close_fresh_guard(&mut verify_guard, record, container.released).await;
            return;
        }
        for upload in &projected.uploads {
            if cancelled() {
                close_fresh_guard(&mut verify_guard, record, container.released).await;
                return;
            }
            match artifact::projection::restore_verifier_artifact(
                &runtime,
                &contexts.harness,
                svc.clock,
                upload,
            )
            .await
            {
                Ok(observations) => record.artifact_transfer.extend(observations),
                Err(error) => {
                    if matches!(
                        error,
                        artifact::projection::ArtifactRestoreError::ControlBoundary
                    ) {
                        record
                            .artifact_transfer
                            .push(ArtifactTransferIssue::Unavailable {
                                ordinal: upload.ordinal,
                                cause: ArtifactTransferCause::TaskControlBoundary,
                            });
                    }
                    record.verification = stage_failed(TrialStage::Verify, error.to_string());
                    close_fresh_guard(&mut verify_guard, record, container.released).await;
                    return;
                }
            }
        }
        if cancelled() {
            close_fresh_guard(&mut verify_guard, record, container.released).await;
            return;
        }
        let outcome = run_verifier(
            svc,
            task,
            key,
            &runtime,
            &contexts,
            PatchApply::Artifacts,
            verifier_timeout,
        )
        .await;
        apply_verifier_outcome(record, outcome);
        close_fresh_guard(&mut verify_guard, record, container.released).await;
        return;
    }
    let Some(patch) = patch else {
        record.verification = stage_failed(TrialStage::Verify, "fresh comparison requires a patch");
        close_fresh_guard(&mut verify_guard, record, container.released).await;
        return;
    };
    if let Some(replay) = record.fresh_replay.clone() {
        if let Err(error) = replay
            .restore(&runtime, &contexts.harness, svc, container.cancellation)
            .await
        {
            record.verification = stage_failed(TrialStage::Verify, error);
            close_fresh_guard(&mut verify_guard, record, container.released).await;
            return;
        }
        if cancelled() {
            close_fresh_guard(&mut verify_guard, record, container.released).await;
            return;
        }
    }
    let application = apply_patch(&runtime, &contexts.harness, svc, patch).await;
    if cancelled() {
        match application {
            Ok(None) => record.secondary_stage_failures.push(StageFailure {
                stage: TrialStage::Verify,
                reason: "patch application failed; cancellation fenced reward publication".into(),
                admission: None,
            }),
            Err(error) => record.verification = stage_failed(TrialStage::Verify, error),
            Ok(Some(_)) => {}
        }
        close_fresh_guard(&mut verify_guard, record, container.released).await;
        return;
    }
    match application {
        Ok(Some(apply)) => {
            let outcome =
                run_verifier(svc, task, key, &runtime, &contexts, apply, verifier_timeout).await;
            apply_verifier_outcome(record, outcome);
        }
        Ok(None) => record.verification = VerifyRecord::PatchApplyFailed {},
        Err(error) => record.verification = stage_failed(TrialStage::Verify, error),
    }
    close_fresh_guard(&mut verify_guard, record, container.released).await;
}

/// Holds one of the suite's `docker_ops` permits across a
/// provisioning operation, when the caller bounds them.
pub(crate) async fn acquire_docker_op<'a>(
    svc: &TrialServices<'a>,
) -> Option<tokio::sync::SemaphorePermit<'a>> {
    Some(acquire_bound(svc.docker_ops?, "docker_ops").await)
}

/// Holds one of the suite's `verifiers` permits across a verification.
async fn acquire_verifier<'a>(svc: &TrialServices<'a>) -> Option<tokio::sync::SemaphorePermit<'a>> {
    Some(acquire_bound(svc.verifiers?, "verifiers").await)
}

/// A permit of a suite pool. The suite owns its semaphores for the whole run
/// and never closes them, so a closed pool is a defect; proceeding without
/// the permit would silently lift the bound the pool exists to enforce, so
/// this fails closed (the suite worker reports a panicked trial as an
/// infrastructure failure).
#[expect(
    clippy::panic,
    reason = "fails closed by design: a closed pool would otherwise silently lift the bound it enforces; the suite worker reports the panicked trial as an infrastructure failure"
)]
async fn acquire_bound<'a>(
    gate: &'a tokio::sync::Semaphore,
    pool: &'static str,
) -> tokio::sync::SemaphorePermit<'a> {
    match gate.acquire().await {
        Ok(permit) => permit,
        Err(_) => panic!("the suite's {pool} pool closed while a trial needed it"),
    }
}

fn stage_failed(stage: TrialStage, reason: impl Into<String>) -> VerifyRecord {
    VerifyRecord::Failed(StageFailure {
        stage,
        reason: reason.into(),
        admission: None,
    })
}

/// Translate only cleanup-gated runtime causes into the bounded report contract.
fn task_open_failed(record: &mut TrialRecord, stage: TrialStage, error: TaskRuntimeError) {
    // Every variant is named explicitly. A `_ => None` wildcard here routes any
    // new `TaskRuntimeError` variant into the retryable infrastructure bucket
    // without a decision, which is how a deterministic Compose-topology refusal
    // came to be reported as a harness fault. Adding a variant must force a
    // classification decision at compile time.
    let admission = match error {
        TaskRuntimeError::AdmissionExhausted => Some(AdmissionFailure::Exhausted),
        // Deterministic, permanent refusals of the authored configuration. The
        // `Refused` contract permits them on "proof of no create" OR "exact
        // cleanup" (`report/classification.rs`), and both hold here.
        // `UnsupportedTopology` is raised by `EvalTaskFactory::admit`
        // (`lifecycle.rs`) before `create_observed`, so
        // no task custody exists. Its post-create re-check (`lifecycle.rs`)
        // is cleanup-gated: a failed `guard.close()` substitutes `Uncertain`
        // (`lifecycle.rs`), and `close` itself requires observed absence
        // plus successful custody accounting (`lifecycle.rs`), so
        // reaching this function with the original cause implies exact cleanup.
        // `Unsupported` covers the remaining deterministic unsupported modes.
        TaskRuntimeError::PermanentCreateRejection
        | TaskRuntimeError::Unsupported
        | TaskRuntimeError::UnsupportedTopology => Some(AdmissionFailure::Refused),
        // Transient, uncertain, post-open-operation, or otherwise unproven
        // causes. None establishes a clean admission terminal, so no public
        // admission cause is published.
        TaskRuntimeError::Admission
        | TaskRuntimeError::Phase
        | TaskRuntimeError::AlreadyActivated
        | TaskRuntimeError::Busy
        | TaskRuntimeError::Identity
        | TaskRuntimeError::Deadline
        | TaskRuntimeError::NotStartedDeadline
        | TaskRuntimeError::DefiniteCreateRejection
        | TaskRuntimeError::CreateThrottled
        | TaskRuntimeError::ProvisionExpired
        | TaskRuntimeError::Transport
        | TaskRuntimeError::Missing
        | TaskRuntimeError::Refused
        | TaskRuntimeError::Protocol
        | TaskRuntimeError::Uncertain
        | TaskRuntimeError::UncertainStorage(_)
        | TaskRuntimeError::Closed => None,
    };
    if error.is_uncertain() {
        record
            .teardown_errors
            .push("task open cleanup remains uncertain".into());
    }
    record.verification = VerifyRecord::Failed(StageFailure {
        stage,
        reason: error.to_string(),
        admission,
    });
}

/// The environment-open context of one trial's services: its reaper, clock
/// and run label.
pub fn open_context<'a>(svc: &'a TrialServices<'_>) -> EnvironmentOpenContext<'a> {
    EnvironmentOpenContext {
        reaper: svc.reaper,
        clock: svc.clock,
        label: svc.label,
        // Eval hands the trial budget to the environment through the
        // factory's inherent `open_*` methods (they return more than the
        // trait's guard), never through the context.
        agent_deadline: None,
    }
}

async fn close_guard(guard: &mut Option<AgentEnvironmentGuard>, record: &mut TrialRecord) -> bool {
    if let Some(guard) = guard.take()
        && let Err(error) = guard.close().await
    {
        tracing::warn!(%error, "trial environment close uncertain; exact cleanup is still required");
        record.teardown_errors.push(error.to_string());
        return false;
    }
    true
}

// These maps are populated only by the provider/grant producers, which own
// the reserved MCP carrier namespace. Excluding that delivery namespace is not
// a secrecy inference: actual MCP credential provenance is supplied separately.
// Every other provider/grant credential keeps its always-on protection.
fn provider_control_redactions(
    task: &BoundHarborTask,
    provider_override: Option<&ProviderEnvironmentOverride>,
) -> Vec<aiperf_workloads::agent::api::environment::SecretValue> {
    let (delivery, control_secrets) = match provider_override {
        Some(provider) => (
            &provider.secret_environment,
            provider.control_secrets.as_slice(),
        ),
        None => (
            task.inputs.provider_secret_environment(),
            task.inputs.provider_control_secrets(),
        ),
    };
    let mut values: Vec<_> = delivery
        .iter()
        .filter(|(key, _)| !key.starts_with("AIPERF_MCP_AUTH_"))
        .map(|(_, value)| value.clone())
        .chain(control_secrets.iter().cloned())
        .collect();
    values.sort_by(|left, right| left.exposed().cmp(right.exposed()));
    values.dedup_by(|left, right| left.exposed() == right.exposed());
    values
}

/// The Agent command's container environment: the task's authored environment
/// plus either the runtime provider override (a complete replacement) or the
/// task's bind-time provider maps. The override carries `OPENAI_BASE_URL` for a
/// keyless external agent ([`AgentEndpoint::KeylessUrl`]) and the external
/// provider's public and secret additions (its base URL, model, credential); a
/// native agent's model calls go through the trial's request plane on the host
/// instead. Exposed so the scheduler can prove the session→services→spec
/// credential handoff end to end.
pub fn agent_environment_spec(
    task: &BoundHarborTask,
    image_id: &str,
    network: &str,
    provider_override: Option<&ProviderEnvironmentOverride>,
) -> ResolvedEnvironmentSpec {
    let mut spec = environment_spec(task, image_id, network);
    // Authored task values are bound to their phase after open; only provider
    // credentials belong in the always-protected command observation set.
    if let AgentEndpoint::KeylessUrl { base_url } = task.inputs.endpoint() {
        spec.environment
            .insert(KEYLESS_BASE_URL_VARIABLE.to_owned(), base_url.clone());
    }
    match provider_override {
        Some(provider) => {
            spec.environment.extend(provider.environment.clone());
            spec.secret_environment
                .extend(provider.secret_environment.clone());
        }
        None => {
            spec.environment
                .extend(task.inputs.provider_environment().clone());
            spec.secret_environment
                .extend(task.inputs.provider_secret_environment().clone());
        }
    }
    spec
}

/// Resolve a fresh verifier's independent image, directory, environment and limits.
pub fn verifier_environment_spec(
    task: &BoundHarborTask,
    agent_image: &str,
    network: &str,
) -> Result<ResolvedEnvironmentSpec, String> {
    let mut spec = environment_spec(task, agent_image, network);
    spec.accelerators = task
        .verifier_readiness()
        .map(|environment| environment.accelerators.clone())
        .unwrap_or_default();
    // The phase map is complete, including when verification reuses the
    // agent image; never inherit agent-only overrides or provider additions.
    spec.environment = task.manifest.verifier_environment.clone();
    spec.user = task.manifest.verifier_user.clone();
    if let Some(verifier) = &task.verifier {
        spec.image = task
            .verifier_image_reference()
            .ok_or("separate verifier image was not pinned before the trial")?;
        if let Some(selection) = verifier
            .image
            .as_ref()
            .and_then(|image| image.image_selection.as_ref())
        {
            selection
                .validate()
                .map_err(|_| "separate verifier selection is invalid")?;
            if selection.image_id() != spec.image {
                return Err("separate verifier selection image differs".into());
            }
            spec.image_platform = Some(selection.platform_argument().to_owned());
        }
        spec.workdir = verifier
            .workdir
            .clone()
            .ok_or("separate verifier workdir was not resolved before planning")?;
        spec.cpus = verifier.resources.and_then(|resources| resources.cpus());
        spec.memory_bytes = verifier
            .resources
            .and_then(|resources| resources.memory_mb())
            .map(|mb| mb.saturating_mul(1024 * 1024));
    }
    Ok(spec)
}

/// The task's container spec on `network`: the pinned image, its workdir,
/// literal environment and user, and the authored resource limits.
pub fn environment_spec(
    task: &BoundHarborTask,
    image_id: &str,
    network: &str,
) -> ResolvedEnvironmentSpec {
    let manifest = &task.manifest;
    ResolvedEnvironmentSpec {
        image_platform: None,
        accelerators: task
            .agent_readiness()
            .map(|environment| environment.accelerators.clone())
            .unwrap_or_default(),
        image: image_id.to_owned(),
        workdir: manifest.workdir.clone(),
        environment: manifest.environment.clone(),
        secret_environment: BTreeMap::new(),
        network_lease: network.to_owned(),
        user: manifest.user.clone(),
        // The task's authored resource policy applies to every
        // container of its trial (agent, verifier, verify-only rerun).
        cpus: manifest.resources.and_then(|resources| resources.cpus()),
        memory_bytes: manifest
            .resources
            .and_then(|resources| resources.memory_mb())
            .map(|memory_mb| memory_mb.saturating_mul(1024 * 1024)),
        workspace: None,
    }
}

/// Git as root over a tree another user may own: `safe.directory` is scoped
/// to this one invocation.
const GIT: &str = "git -c safe.directory='*'";

/// The provisioned work tree's snapshot, taken before the agent runs.
///
/// `tree` is the Git tree of the whole provisioned work tree as `git add -A`
/// stages it: the tracked files plus every untracked, non-ignored file the
/// image itself left there (SWE-bench images can carry `build/` artifacts).
/// The freeze diffs against it, so only the agent's change is frozen. It is
/// written through a private index (a copy of the real one, or none when the
/// image has none, so tracked-path semantics and stat data match the freeze's
/// and the fresh verifier's own `git add -A`) and a private
/// object directory under the Git directory ([`BASELINE_DIRECTORY`]), with
/// the repository's object store as an alternate: the agent-visible index,
/// refs, history and object store are untouched, and no root-owned object
/// directory can block a non-root agent's own Git writes.
struct ProvisionedBaseline {
    /// `HEAD` at provision (provenance; the diff base is `tree`).
    commit: String,
    /// The provisioned work tree's Git tree ID.
    tree: String,
}

/// The baseline's private object directory, under the task repository's Git
/// directory (Git ignores unknown entries there, and an agent's `/tmp`
/// cleanup or `git gc` cannot remove it).
const BASELINE_DIRECTORY: &str = "aiperf-baseline";

/// A shell fragment that sets `$baseline_objects` to the absolute path of the
/// baseline's private object directory.
fn baseline_objects_shell() -> String {
    format!(
        "baseline_objects=\"$(cd \"$({GIT} rev-parse --git-dir)\" && pwd)/{BASELINE_DIRECTORY}/objects\""
    )
}

/// The provision-time snapshot script; prints `<HEAD> <tree>`.
fn baseline_script() -> String {
    format!(
        "set -e; head=$({GIT} rev-parse --verify HEAD); \
         objects=\"$(cd \"$({GIT} rev-parse --git-path objects)\" && pwd)\"; \
         index=$({GIT} rev-parse --git-path index); {objects_dir}; \
         baseline=\"${{baseline_objects%/objects}}\"; rm -rf \"$baseline\"; \
         mkdir -m 0700 \"$baseline\" \"$baseline_objects\"; \
         trap 'rm -f \"$baseline/index\" \"$baseline/index.lock\"' EXIT; \
         if [ -f \"$index\" ]; then cp \"$index\" \"$baseline/index\"; fi; \
         export GIT_INDEX_FILE=\"$baseline/index\" GIT_OBJECT_DIRECTORY=\"$baseline_objects\" \
         GIT_ALTERNATE_OBJECT_DIRECTORIES=\"$objects\"; \
         {GIT} add -A; tree=$({GIT} write-tree); echo \"$head $tree\"",
        objects_dir = baseline_objects_shell(),
    )
}

async fn read_baseline(
    runtime: &TaskRuntime,
    context: &TaskCommandContext,
    svc: &TrialServices<'_>,
) -> Result<ProvisionedBaseline, String> {
    let output = harness_exec_bounded(
        runtime,
        context,
        &baseline_script(),
        svc.clock,
        HARNESS_COMMAND_TIMEOUT,
    )
    .await
    .map_err(|error| format!("reading the provisioned baseline: {error}"))?;
    let stdout = String::from_utf8_lossy(output.stdout());
    let mut ids = stdout.split_whitespace();
    match (ids.next(), ids.next(), ids.next()) {
        (Some(commit), Some(tree), None)
            if output.exit_code() == 0 && is_object_id(commit) && is_object_id(tree) =>
        {
            Ok(ProvisionedBaseline {
                commit: commit.to_owned(),
                tree: tree.to_owned(),
            })
        }
        _ => {
            tracing::warn!(
                exit_code = output.exit_code(),
                stderr_tail = %stderr_tail(output.stderr()),
                "reading the provisioned baseline failed"
            );
            Err(
                "the task workdir is not a Git work tree with a HEAD commit whose provisioned \
                 state can be snapshotted; the freeze needs one"
                    .to_owned(),
            )
        }
    }
}

/// The last bytes of a harness command's (already redacted) stderr, for the
/// operator's log.
pub(crate) fn stderr_tail(stderr: &[u8]) -> String {
    const TAIL: usize = 512;
    let start = stderr.len().saturating_sub(TAIL);
    String::from_utf8_lossy(&stderr[start..]).trim().to_owned()
}

/// A full lowercase Git object ID (SHA-1 or SHA-256). Every ID interpolated
/// into a harness script passes this first.
pub(crate) fn is_object_id(value: &str) -> bool {
    matches!(value.len(), 40 | 64)
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// One declared artifact's collection outcome for any Agent implementation.
/// Bytes remain untrusted Sensitive evidence, separate from curated reports.
/// Verifier handoff requires the original trial's explicit capture binding.
#[derive(Clone, Debug)]
pub struct CollectedArtifact {
    /// The complete normalized declaration; collection never projects away metadata.
    pub declaration: ArtifactSpec,
    /// Selected copy kind, including the oracle's probe-exception fallback.
    /// None records unavailable provenance, not a successful probe.
    pub collection_kind: Option<ArtifactKind>,
    /// What the collection produced.
    pub outcome: ArtifactOutcome,
}

/// The collection outcome of one declared artifact.
#[derive(Clone, Debug)]
pub enum ArtifactOutcome {
    /// A validated source tree and its file/link-target bytes in manifest order.
    Collected {
        /// Private payload spool and byte-exact disk-backed name/link inventory.
        payload: std::sync::Arc<ArtifactPayload>,
    },
    /// A completed identity-bound export positively observed the selected path absent.
    Missing,
    /// No source observation can be recovered from this retained diagnostic outcome.
    Unavailable,
    /// The helper explicitly refused the export; no partial bytes are kept.
    Refused,
    /// A service for which no runtime has been admitted.
    Unsupported,
    /// A different source already claimed an equal or ancestor/descendant target.
    Collision,
}

impl ArtifactOutcome {
    /// The outcome's recorded label.
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Collected { .. } => "ok",
            Self::Missing | Self::Unavailable | Self::Refused | Self::Unsupported => "failed",
            Self::Collision => "skipped",
        }
    }
}

impl CollectedArtifact {
    /// Shared host-relative placement: explicit destination or the complete source path.
    pub fn destination(&self) -> String {
        artifact_destination(&self.declaration)
    }

    /// Available selected route, without inventing a probe result for old failures.
    pub fn selected_kind(&self) -> Option<ArtifactKind> {
        self.collection_kind.or_else(|| match &self.outcome {
            ArtifactOutcome::Collected { payload } => {
                Some(ArtifactKind::from_directory(payload.is_directory()))
            }
            ArtifactOutcome::Collision => {
                Some(artifact::payload::suffix_kind(self.declaration.source()))
            }
            _ => None,
        })
    }

    /// Diagnostic type projection. Exact manifest regeneration additionally
    /// requires selected_kind; failures without it cannot gain replay authority.
    pub fn is_directory(&self) -> bool {
        self.selected_kind()
            .unwrap_or_else(|| artifact::payload::suffix_kind(self.declaration.source()))
            .is_directory()
    }
}

fn artifact_destination(artifact: &ArtifactSpec) -> String {
    let target = artifact.host_target();
    if target == Path::new(".") {
        // The lower owner's root target has an empty internal tree address.
        String::new()
    } else {
        target.to_string_lossy().into_owned()
    }
}

/// Collect declarations in order, claiming host destinations before export.
/// Optional live-state diagnostics are best-effort; independent grading inputs
/// still require collection custody. Neither path fabricates partial payloads.
async fn collect_declared_artifacts(
    runtime: &TaskRuntime,
    context: &TaskCommandContext,
    svc: &TrialServices<'_>,
    declared: &[ArtifactSpec],
    cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
    is_diagnostic: bool,
) -> Result<Vec<CollectedArtifact>, TaskRuntimeError> {
    let mut collected = Vec::with_capacity(declared.len());
    let mut claimed: Vec<(String, String)> = Vec::new();
    for declaration in declared {
        let destination = artifact_destination(declaration);
        let collision = claimed.iter().any(|(target, source)| {
            source != declaration.source()
                && (Path::new(target).starts_with(&destination)
                    || Path::new(&destination).starts_with(target))
        });
        let mut collection_kind = None;
        let outcome = if collision {
            collection_kind = Some(artifact::payload::suffix_kind(declaration.source()));
            tracing::warn!("artifact destination collision: keeping the earlier source");
            ArtifactOutcome::Collision
        } else {
            claimed.push((destination, declaration.source().to_owned()));
            if declaration.service() != "main" {
                // Never misroute a sidecar declaration to the main service. The
                // retained-project service mechanism must supply its actual target.
                tracing::warn!("artifact collection failed: owning service route is unavailable");
                ArtifactOutcome::Unsupported
            } else {
                match transfers::export_artifact_spool(
                    runtime,
                    context,
                    svc.clock,
                    declaration,
                    cancellation,
                )
                .await
                {
                    Ok(payload) => {
                        collection_kind =
                            Some(ArtifactKind::from_directory(payload.is_directory()));
                        ArtifactOutcome::Collected {
                            payload: std::sync::Arc::new(payload),
                        }
                    }
                    Err(failure) => {
                        collection_kind = failure.kind();
                        match failure {
                            transfers::ArtifactCollectionFailure::TerminalFailure { .. } => {
                                ArtifactOutcome::Unavailable
                            }
                            transfers::ArtifactCollectionFailure::Runtime {
                                error: TaskRuntimeError::Refused,
                                ..
                            } => ArtifactOutcome::Refused,
                            // An unproven remote disposition is never a
                            // best-effort absence: mid-frame transport loss
                            // and incomplete frames are ambiguous, so the
                            // trial must not grade over them.
                            transfers::ArtifactCollectionFailure::Runtime { error, .. }
                                if is_diagnostic
                                    && !error.is_uncertain()
                                    && error != TaskRuntimeError::Protocol =>
                            {
                                tracing::warn!(%error, "optional agent artifact collection unavailable");
                                ArtifactOutcome::Unavailable
                            }
                            transfers::ArtifactCollectionFailure::Runtime { error, .. } => {
                                return Err(error);
                            }
                        }
                    }
                }
            }
        };
        collected.push(CollectedArtifact {
            declaration: declaration.clone(),
            collection_kind,
            outcome,
        });
    }
    Ok(collected)
}

enum Frozen {
    Patch(FrozenPatch),
}

/// Stage `git diff --cached --binary <base_tree>` into a task file after
/// `git add -A`, measure it there, then read bounded raw bytes through the
/// shared helper export. Its validated receipt binds the selected regular file
/// to the exact task generation; redacted command diagnostics never carry the
/// patch bytes. The baseline tree uses its private object directory
/// (`ProvisionedBaseline`).
async fn freeze(
    runtime: &TaskRuntime,
    context: &TaskCommandContext,
    svc: &TrialServices<'_>,
    base_tree: &str,
) -> Result<Frozen, String> {
    if !is_object_id(base_tree) {
        return Err("the provisioned baseline is not a Git object ID".to_owned());
    }
    let patch_path = format!("{FREEZE_DIRECTORY}/patch.diff");
    let output = harness_exec_bounded(
        runtime,
        context,
        &freeze_script(base_tree, FREEZE_DIRECTORY),
        svc.clock,
        HARNESS_COMMAND_TIMEOUT,
    )
    .await
    .map_err(|error| format!("freezing the workspace: {error}"))?;
    if output.exit_code() != 0 {
        // The stderr can name task paths, so it reaches the operator's log,
        // never the recorded stage reason.
        tracing::warn!(
            exit_code = output.exit_code(),
            stderr_tail = %stderr_tail(output.stderr()),
            "freezing the workspace failed"
        );
        return Err(format!(
            "freezing the workspace exited {}",
            output.exit_code()
        ));
    }
    let bytes: u64 = String::from_utf8_lossy(output.stdout())
        .trim()
        .parse()
        .map_err(|_| "the freeze did not report the patch size".to_owned())?;
    // No size gate — Harbor has no patch cap and a cap firing on a
    // legitimate run is a bug. An over-horizon patch is labelled loud and
    // verified like any other. The read stays bounded at the artifact
    // family's 64 MiB payload envelope against malformed transfer inventory or payload;
    // a breach fails the Freeze stage as infrastructure, never a score.
    if bytes > PATCH_ANOMALY_BYTES {
        tracing::warn!(
            bytes,
            horizon = PATCH_ANOMALY_BYTES,
            "frozen patch exceeds the anomaly horizon; it is verified like any other"
        );
    }
    let patch = transfers::export_file(
        runtime,
        svc.clock,
        &patch_path,
        aiperf_core::model::agent::trajectory::MAX_BLOB_PAYLOAD_BYTES,
    )
    .await
    .map_err(|error| error.to_string())?;
    if patch.len() as u64 != bytes {
        return Err("the frozen patch changed size between measurement and read".to_owned());
    }
    let sha256 = format!("{:x}", Sha256::digest(&patch));
    Ok(Frozen::Patch(FrozenPatch {
        bytes: patch,
        sha256,
        base_tree: base_tree.to_owned(),
    }))
}

/// The freeze script: stages the work tree and writes its diff against the
/// baseline tree to `<freeze_directory>/patch.diff`; prints the patch size.
/// `base_tree` must already be a validated object ID.
fn freeze_script(base_tree: &str, freeze_directory: &str) -> String {
    format!(
        "set -e; rm -rf {freeze_directory}; mkdir -m 0700 {freeze_directory}; {objects_dir}; \
         {GIT} add -A; GIT_ALTERNATE_OBJECT_DIRECTORIES=\"$baseline_objects\" \
         {GIT} diff --cached --binary {base_tree} > {freeze_directory}/patch.diff; \
         wc -c < {freeze_directory}/patch.diff",
        objects_dir = baseline_objects_shell(),
    )
}

/// Copies the patch into a fresh verifier container and applies it onto the
/// provisioned baseline with each fallback in turn. The container's work tree
/// is staged first and must reproduce the trial's baseline tree (the same
/// pinned image provisions the same tree); each fallback restarts from that
/// tree, so the image's own untracked files survive every rung. `Ok(None)` is
/// "no strategy applied"; `Err` is an infrastructure failure, including a
/// verifier tree that is not the baseline.
async fn apply_patch(
    runtime: &TaskRuntime,
    context: &TaskCommandContext,
    svc: &TrialServices<'_>,
    patch: &FrozenPatch,
) -> Result<Option<PatchApply>, String> {
    if !is_object_id(&patch.base_tree) {
        return Err("the frozen patch's baseline is not a Git object ID".into());
    }
    let path = if patch.bytes.is_empty() {
        None
    } else {
        transfers::install_file(
            runtime,
            context,
            svc.clock,
            VERIFY_PATCH_PATH,
            patch.bytes.clone(),
        )
        .await?;
        Some(VERIFY_PATCH_PATH)
    };
    run_apply_script(runtime, context, svc, &patch.base_tree, path).await
}

/// Runs the [`apply_script`] for `patch_path` (none for an empty patch) in
/// the fresh verifier container and reads its `aiperf-apply:<outcome>`
/// marker. `base_tree` must already be a validated object ID.
async fn run_apply_script(
    runtime: &TaskRuntime,
    context: &TaskCommandContext,
    svc: &TrialServices<'_>,
    base_tree: &str,
    patch_path: Option<&str>,
) -> Result<Option<PatchApply>, String> {
    let output = harness_exec_bounded(
        runtime,
        context,
        &apply_script(base_tree, patch_path),
        svc.clock,
        HARNESS_COMMAND_TIMEOUT,
    )
    .await
    .map_err(|error| format!("applying the patch: {error}"))?;
    let stdout = String::from_utf8_lossy(output.stdout());
    let marker = stdout
        .lines()
        .rev()
        .find_map(|line| line.trim().strip_prefix("aiperf-apply:"));
    match marker {
        Some("empty") => Ok(Some(PatchApply::Empty)),
        Some("index") => Ok(Some(PatchApply::Index)),
        Some("3way") => Ok(Some(PatchApply::ThreeWay)),
        Some("reject") => Ok(Some(PatchApply::Reject)),
        Some("fuzz") => Ok(Some(PatchApply::Fuzz)),
        Some("failed") => Ok(None),
        Some(other) if other.starts_with("baseline:") => {
            // Container output: only a well-formed object ID is recorded.
            let provisioned = &other["baseline:".len()..];
            let provisioned = if is_object_id(provisioned) {
                provisioned
            } else {
                "(unreadable)"
            };
            Err(format!(
                "the verifier container's provisioned work tree {provisioned} is not the \
                 trial's baseline tree {base_tree}; the frozen patch is not verified against \
                 another tree"
            ))
        }
        _ => Err("the patch apply step reported no outcome".to_owned()),
    }
}

/// Exact apply commands, shared with isolated fresh-baseline rung witnesses.
fn apply_rungs() -> [String; 4] {
    [
        format!("{GIT} apply --index \"$p\""),
        format!("{GIT} apply --index --3way \"$p\""),
        format!("{GIT} apply --index --reject \"$p\""),
        format!("patch --batch --fuzz=5 -p1 -i \"$p\" && {GIT} add -A"),
    ]
}

/// The fresh-verify apply ladder: stage the provisioned work tree and require
/// it to be `base_tree`, then `git apply --index`, `--3way`, `--reject` and
/// `patch --batch`, each later rung restarting from `base_tree`. With no
/// `patch_path` (an empty patch) only the baseline check runs. Prints one
/// `aiperf-apply:<outcome>` marker. `base_tree` must already be a validated
/// object ID.
fn apply_script(base_tree: &str, patch_path: Option<&str>) -> String {
    let check = format!(
        "provisioned=$({GIT} add -A && {GIT} write-tree) || provisioned=unreadable; \
         if [ \"$provisioned\" != {base_tree} ]; then echo \"aiperf-apply:baseline:$provisioned\"; "
    );
    let Some(patch_path) = patch_path else {
        return format!("{check}else echo aiperf-apply:empty; fi");
    };
    let reset = format!("{GIT} read-tree --reset -u {base_tree} && {GIT} clean -fdq");
    let [index, three_way, reject, fuzz] = apply_rungs();
    format!(
        "p={patch_path}; {check}\
         elif {index}; then echo aiperf-apply:index; \
         elif {reset} && {three_way}; then echo aiperf-apply:3way; \
         elif {reset} && {reject}; then echo aiperf-apply:reject; \
         elif {reset} && {fuzz}; then echo aiperf-apply:fuzz; \
         else echo aiperf-apply:failed; fi"
    )
}

enum VerifierError {
    NoReward(NoRewardCause),
    Infrastructure(String),
}

impl From<String> for VerifierError {
    fn from(reason: String) -> Self {
        Self::Infrastructure(reason)
    }
}

impl From<commands::CommandError> for VerifierError {
    fn from(error: commands::CommandError) -> Self {
        match error {
            commands::CommandError::Deadline(_) => Self::NoReward(NoRewardCause::VerifierTimeout),
            commands::CommandError::Runtime(reason) => Self::Infrastructure(reason),
        }
    }
}

fn reward_export_error(
    error: crate::model::wire::task::runtime::TaskRuntimeError,
) -> VerifierError {
    use crate::model::wire::task::runtime::TaskRuntimeError;
    match error {
        TaskRuntimeError::Refused => VerifierError::NoReward(NoRewardCause::RewardInvalid),
        other => VerifierError::Infrastructure(other.to_string()),
    }
}

struct VerifierOutcome {
    result: Result<
        (
            crate::model::wire::verifier::RewardDocument,
            String,
            bool,
            i32,
        ),
        VerifierError,
    >,
    apply: PatchApply,
    output: Option<(Vec<u8>, Vec<u8>)>,
    exit_status: Option<i32>,
    artifact: Option<CollectedArtifact>,
}

fn apply_verifier_outcome(record: &mut TrialRecord, outcome: VerifierOutcome) {
    record.verifier_output = outcome.output;
    record.verifier_artifact = outcome.artifact;
    record.verification = match outcome.result {
        Ok((reward, reward_digest, is_reward_json, exit_status)) => VerifyRecord::Verified {
            metrics: reward.metrics,
            exit_status,
            apply: outcome.apply,
            reward_digest,
            is_reward_json,
        },
        Err(VerifierError::NoReward(cause)) => VerifyRecord::NoReward {
            cause,
            exit_status: outcome.exit_status,
        },
        Err(VerifierError::Infrastructure(reason)) => stage_failed(TrialStage::Verify, reason),
    };
}

async fn prepare_verifier_directory(
    svc: &TrialServices<'_>,
    runtime: &TaskRuntime,
    contexts: &PhaseContexts,
) -> Result<(), String> {
    let prepare = command(
        &contexts.harness,
        CommandPurpose::Verifier,
        commands::empty_directory_argv("/logs/verifier", true),
    );
    if commands::run(runtime, prepare, svc.clock, HARNESS_COMMAND_TIMEOUT)
        .await?
        .exit_code()
        != 0
    {
        return Err("preparing the verifier failed".to_owned());
    }
    Ok(())
}

/// Installs `tests/` at `/tests` and runs `test.sh` through the landed
/// verifier command, then reads the reward strictly.
async fn run_verifier(
    svc: &TrialServices<'_>,
    task: &BoundHarborTask,
    key: &VerifyStage,
    runtime: &TaskRuntime,
    contexts: &PhaseContexts,
    apply: PatchApply,
    timeout: Duration,
) -> VerifierOutcome {
    let mut output = None;
    let mut script_exit_status = None;
    let timed_out = || VerifierError::NoReward(NoRewardCause::VerifierTimeout);
    let result = async {
        let legacy_deadline = (!is_ready_v2(svc)).then(|| {
            Deadline::from_phase_timeout(
                svc.allowance_clock.clone(),
                EvalExecutionPhase::Verifier,
                timeout,
            )
        });
        let purpose = CommandPurpose::Verifier;
        // Separate verification already cleared reward output before artifact
        // upload. Preserve those restored bytes; tests merge afterward, as in Harbor.
        if apply != PatchApply::Artifacts {
            prepare_verifier_directory(svc, runtime, contexts).await?;
        }
        if !task
            .verifier
            .as_ref()
            .is_some_and(|verifier| verifier.source.bundles_tests())
        {
            for tests in task.private.tests(key) {
                transfers::install_directory(
                    runtime,
                    &contexts.harness,
                    svc.clock,
                    tests,
                    "/tests",
                )
                .await?;
            }
        }
        let remove_rewards = command(
            &contexts.harness,
            purpose,
            vec![
                "/bin/sh".into(),
                "-c".into(),
                "rm -f -- /logs/verifier/reward.json /logs/verifier/reward.txt".into(),
            ],
        );
        if commands::run(runtime, remove_rewards, svc.clock, HARNESS_COMMAND_TIMEOUT)
            .await
            .map_err(String::from)?
            .exit_code()
            != 0
        {
            return Err(VerifierError::Infrastructure(
                "removing prior verifier rewards failed".to_owned(),
            ));
        }
        let chmod = command(
            &contexts.harness,
            purpose,
            verifier_script_permissions_command().into_iter().collect(),
        );
        // Harbor continues after a completed chmod failure: an already-executable
        // bundled script can live on read-only storage. Runtime uncertainty still fails.
        commands::run(runtime, chmod, svc.clock, HARNESS_COMMAND_TIMEOUT)
            .await
            .map_err(String::from)?;
        // Execution starts after baseline/apply/test staging; it is never Agent time.
        let deadline = legacy_deadline.unwrap_or_else(|| {
            Deadline::from_phase_timeout(
                svc.allowance_clock.clone(),
                EvalExecutionPhase::Verifier,
                timeout,
            )
        });
        let run = command(
            &contexts.verifier,
            purpose,
            verifier_command().into_iter().collect(),
        );
        let ran = match commands::run_verifier(runtime, run, svc.clock, &deadline).await {
            Ok(ran) => ran,
            Err(commands::CommandError::Deadline(partial)) => {
                // The proven deadline keeps the settled verifier's redacted
                // partial output as timeout evidence; no reward is read after it.
                output = partial.map(|tail| *tail);
                return Err(timed_out());
            }
            Err(error @ commands::CommandError::Runtime(_)) => return Err(error.into()),
        };
        output = Some((ran.stdout().to_vec(), ran.stderr().to_vec()));
        let exit_status =
            validated_verifier_exit_status(ran.exit_code()).map_err(|e| e.to_string())?;
        script_exit_status = Some(exit_status);
        if let Some(observer) = &svc.verifier_terminal {
            let observation = VerifierTerminalObservation {
                at_ns: svc.clock.now_ns(),
                exit_status,
            };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| observer(observation)))
                .is_err()
            {
                tracing::warn!("optional verifier observation failed");
            }
        }
        deadline.remaining().map_err(|_| timed_out())?;
        let json = transfers::export_optional_file(
            runtime,
            "/logs/verifier/reward.json",
            1024 * 1024,
            &deadline,
        )
        .await
        .map_err(reward_export_error)?;
        let text = if json.is_some() {
            None
        } else {
            transfers::export_optional_file(
                runtime,
                "/logs/verifier/reward.txt",
                1024 * 1024,
                &deadline,
            )
            .await
            .map_err(reward_export_error)?
        };
        let reward =
            crate::model::wire::verifier::RewardDocument::parse(json.as_deref(), text.as_deref())
                .map_err(|error| {
                VerifierError::NoReward(match error {
                    crate::model::wire::verifier::RewardError::Absent => {
                        NoRewardCause::RewardAbsent
                    }
                    _ => NoRewardCause::RewardInvalid,
                })
            })?;
        let bytes = json
            .as_deref()
            .or(text.as_deref())
            .ok_or(VerifierError::NoReward(NoRewardCause::RewardAbsent))?;
        let digest = format!("{:x}", Sha256::digest(bytes));
        deadline.remaining().map_err(|_| timed_out())?;
        Ok((reward, digest, json.is_some(), exit_status))
    }
    .await;
    let declaration = ArtifactSpec::collected_for_service(
        "/logs/verifier".into(),
        None,
        Vec::new(),
        crate::model::wire::plan::ComposeServiceName::main(),
    );
    let collection_kind;
    let artifact_outcome = match transfers::export_artifact_spool(
        runtime,
        &contexts.harness,
        svc.clock,
        &declaration,
        None,
    )
    .await
    {
        Ok(payload) => {
            collection_kind = Some(ArtifactKind::from_directory(payload.is_directory()));
            ArtifactOutcome::Collected {
                payload: std::sync::Arc::new(payload),
            }
        }
        Err(failure) => {
            collection_kind = failure.kind();
            tracing::warn!(%failure, "verifier diagnostic files could not be collected");
            match failure {
                transfers::ArtifactCollectionFailure::Runtime {
                    error: TaskRuntimeError::Refused,
                    ..
                } => ArtifactOutcome::Refused,
                _ => ArtifactOutcome::Unavailable,
            }
        }
    };
    VerifierOutcome {
        result,
        apply,
        output,
        exit_status: script_exit_status,
        artifact: Some(CollectedArtifact {
            declaration,
            collection_kind,
            outcome: artifact_outcome,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An unsupported multi-service (Compose) topology is a deterministic
    /// authored-configuration refusal, never a retryable infrastructure fault.
    ///
    /// `EvalTaskFactory::admit` refuses it before any effect
    /// (`task_runtime/lifecycle.rs`), so no task custody exists and the
    /// trial must classify `excluded/admission_refused`. The refusal carries its
    /// own bounded cause (`TaskRuntimeError::UnsupportedTopology`), which is a
    /// *different* variant from the general `Unsupported`; classifying only the
    /// general variant leaves this path in the infrastructure bucket, where the
    /// suite scheduler re-queues a refusal that can never succeed.
    #[test]
    fn unsupported_topology_task_open_is_an_admission_refusal_not_retryable_infrastructure() {
        use crate::model::report::classification::{ExclusionReason, TrialClassification};
        use crate::model::wire::policy::VerifyMode;
        use crate::model::wire::trial::identity::{RepetitionKey, TrialKey};
        use crate::model::wire::trial::record::classification::classify_execution;

        let mut record = TrialRecord::failed(
            TrialStage::Provision,
            "multi-service (Docker Compose) task topology is not supported by the selected task backend",
        );
        task_open_failed(
            &mut record,
            TrialStage::Provision,
            TaskRuntimeError::UnsupportedTopology,
        );

        let VerifyRecord::Failed(failure) = &record.verification else {
            panic!("a failed open must retain a failed verification record");
        };
        assert_eq!(
            failure.admission,
            Some(AdmissionFailure::Refused),
            "an unsupported topology is a definite permanent admission refusal",
        );

        let (classification, reward) = classify_execution(None, &record.verification, None);
        assert_eq!(
            classification,
            TrialClassification::Excluded {
                reason: ExclusionReason::AdmissionRefused,
            },
            "an unsupported topology must not be reported as infrastructure",
        );
        assert_eq!(reward, None);

        let finished = crate::runs::scheduler::driver::FinishedExecution {
            key: TrialKey {
                repetition: RepetitionKey {
                    endpoint_profile_id: "profile".to_owned(),
                    task_id: "task".to_owned(),
                    repetition_index: 0,
                },
                trial_index: 0,
            },
            classification,
            stop: None,
            frozen_patch: false,
            verify_only: false,
            follows_verify_only_container_loss: false,
        };
        assert!(
            crate::runs::scheduler::driver::retry_after(
                &finished,
                1,
                3,
                VerifyMode::Authored,
                false
            )
            .is_none(),
            "a deterministic refusal must not spend the retry budget",
        );
    }

    /// A deterministic unsupported mode is an admission refusal, never a
    /// retryable infrastructure fault.
    ///
    /// The reachable production path is a Compose topology on the Docker
    /// backend: `EvalTaskFactory::admit` refuses it with
    /// `TaskRuntimeError::Unsupported` before any effect, so the trial must
    /// classify `excluded/admission_refused` and must not be retried.
    /// The eval implementation gap-closure design
    /// classifies deterministic unsupported errors as admission refusals.
    #[test]
    fn unsupported_task_open_is_an_admission_refusal_not_retryable_infrastructure() {
        use crate::model::report::classification::{ExclusionReason, TrialClassification};
        use crate::model::wire::policy::VerifyMode;
        use crate::model::wire::trial::identity::{RepetitionKey, TrialKey};
        use crate::model::wire::trial::record::classification::classify_execution;

        let mut record = TrialRecord::failed(
            TrialStage::Provision,
            "task backend does not support the requested operation",
        );
        task_open_failed(
            &mut record,
            TrialStage::Provision,
            TaskRuntimeError::Unsupported,
        );

        let VerifyRecord::Failed(failure) = &record.verification else {
            panic!("a failed open must retain a failed verification record");
        };
        assert_eq!(
            failure.admission,
            Some(AdmissionFailure::Refused),
            "a deterministic unsupported mode is an admission refusal",
        );

        let (classification, reward) = classify_execution(None, &record.verification, None);
        assert_eq!(
            classification,
            TrialClassification::Excluded {
                reason: ExclusionReason::AdmissionRefused,
            },
            "an unsupported configuration must not be reported as infrastructure",
        );
        assert_eq!(reward, None);

        let finished = crate::runs::scheduler::driver::FinishedExecution {
            key: TrialKey {
                repetition: RepetitionKey {
                    endpoint_profile_id: "profile".to_owned(),
                    task_id: "task".to_owned(),
                    repetition_index: 0,
                },
                trial_index: 0,
            },
            classification,
            stop: None,
            frozen_patch: false,
            verify_only: false,
            follows_verify_only_container_loss: false,
        };
        assert!(
            crate::runs::scheduler::driver::retry_after(
                &finished,
                1,
                3,
                VerifyMode::Authored,
                false
            )
            .is_none(),
            "a deterministic refusal must not spend the retry budget",
        );
    }

    #[test]
    fn agent_stage_handoff_keeps_both_large_payloads_off_the_enum_stack() {
        assert!(std::mem::size_of::<AgentStage>() <= 2 * std::mem::size_of::<usize>());
    }

    /// The default composition — a plain factory with no caller-attached
    /// recorder, exactly the default Docker worker's — binds a
    /// per-(generation, role) custody journal at the trial boundary from
    /// the trial's owned directory: a recreated container's superseded
    /// predecessor generation is journaled and deleted by ID at close, before
    /// the current generation's own release, instead of leaking while the
    /// trial's capacity is released.
    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn default_composition_binds_trial_custody_and_closes_superseded_generations() {
        use crate::execution::task_runtime::test_support::FakeMechanism;
        use crate::model::wire::task::runtime::TrialExecutionContext;
        use aiperf_core::clock::SimClock;
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let state = fake::FakeContainerState::new(fake::FakeScript::default());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
                let mechanism = Rc::new(FakeMechanism::new());
                // The composition under test: the factory itself carries no
                // custody recorder; only the trial boundary's
                // `custody_directory` binding may journal and release.
                let factory = EvalTaskFactory::new(mechanism.clone());
                let trial_root = tempfile::tempdir().unwrap();
                let execution = TrialExecutionContext {
                    profile: "p".into(),
                    task: "a".into(),
                    repetition_index: 0,
                    trial: 0,
                    generation: 0,
                };
                let mut services = worker.services(&clock);
                services.factory = &factory;
                services.execution = Some(&execution);
                services.custody_directory = Some(trial_root.path().to_path_buf());
                let task = BoundHarborTask::synthetic(
                    manifest(PhaseNetwork::Public, PhaseNetwork::NoNetwork),
                    "drive the environment",
                    tempfile::tempdir().unwrap(),
                );
                let spec = agent_environment_spec(&task, "fixture-image", "unrestricted", None);
                let opened = open_task_topology(
                    &services,
                    &spec,
                    TaskRole::Agent,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await
                .unwrap();
                // The default composition bound this open's owned, per-role
                // journal below the trial root.
                let custody_file = trial_root
                    .path()
                    .join("custody/gen-0/agent/task-custody.jsonl");
                assert!(custody_file.is_file());
                opened.task.activate_agent(None).unwrap();
                let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
                let command = opened
                    .task
                    .command(
                        crate::model::wire::task::protocol::CommandPurpose::Agent,
                        vec!["true".into()],
                    )
                    .unwrap();
                opened
                    .task
                    .start(command, &limit)
                    .await
                    .unwrap()
                    .observe(Duration::from_secs(1))
                    .await
                    .unwrap();
                // A renamed-away, still-running predecessor generation is
                // followed and journaled through the bound recorder.
                mechanism.recreate_unretired();
                let command = opened
                    .task
                    .command(
                        crate::model::wire::task::protocol::CommandPurpose::Agent,
                        vec!["true".into()],
                    )
                    .unwrap();
                opened
                    .task
                    .start(command, &limit)
                    .await
                    .unwrap()
                    .observe(Duration::from_secs(1))
                    .await
                    .unwrap();
                let journal = std::fs::read_to_string(&custody_file).unwrap();
                assert!(journal.contains("\"recreated\""), "{journal}");
                opened.task.quiesce_agent(&limit).await.unwrap();
                let crate::execution::task_runtime::OpenedTask {
                    guard,
                    task,
                    admission: _,
                    windows,
                } = opened;
                guard.close().await.unwrap();
                // Exact custody: the superseded predecessor was deleted by ID
                // before the current generation's own release; nothing was
                // abandoned over unaccounted resources.
                let deleted = mechanism.deleted_targets();
                assert_eq!(deleted.len(), 2, "{deleted:?}");
                assert_eq!(deleted[0].generation, "fake-generation-1");
                assert_eq!(deleted[1].generation, "fake-recreation-1");
                drop(task);
                drop(windows);

                // The verifier role of the same generation binds a disjoint
                // journal (the shared parents open-or-create), reusing an
                // existing (generation, role) journal fails closed, and a
                // verify-only rerun's new generation binds its own journal.
                let verifier = bind_trial_custody(&services, TaskRole::Verifier, None)
                    .unwrap()
                    .expect("the verifier role binds its own journal");
                drop(verifier);
                assert!(
                    trial_root
                        .path()
                        .join("custody/gen-0/verifier/task-custody.jsonl")
                        .is_file()
                );
                assert!(
                    bind_trial_custody(&services, TaskRole::Agent, None).is_err(),
                    "a reused (generation, role) journal must fail closed"
                );
                let execution_g1 = TrialExecutionContext {
                    generation: 1,
                    ..execution.clone()
                };
                let mut services_g1 = worker.services(&clock);
                services_g1.factory = &factory;
                services_g1.execution = Some(&execution_g1);
                services_g1.custody_directory = Some(trial_root.path().to_path_buf());
                let rerun = bind_trial_custody(&services_g1, TaskRole::Verifier, None)
                    .unwrap()
                    .expect("a new generation binds a new journal");
                drop(rerun);
                assert!(
                    trial_root
                        .path()
                        .join("custody/gen-1/verifier/task-custody.jsonl")
                        .is_file()
                );
                let held =
                    aiperf_core::fsio::artifact_file::open_directory_no_follow(trial_root.path())
                        .unwrap();
                for ordinal in 0..2 {
                    let name = format!("step-{ordinal}");
                    let step =
                        aiperf_core::fsio::artifact_file::create_private_directory_at(&held, &name)
                            .unwrap();
                    let verifier = bind_trial_custody(&services, TaskRole::Verifier, Some(&step))
                        .unwrap()
                        .expect("the original step owns its independent verifier journal");
                    assert!(
                        trial_root
                            .path()
                            .join(&name)
                            .join("custody/gen-0/verifier/task-custody.jsonl")
                            .is_file()
                    );
                    assert!(
                        bind_trial_custody(&services, TaskRole::Verifier, Some(&step)).is_err()
                    );
                    drop(verifier);
                }
                worker.close().await;
            })
            .await;
    }

    /// Keyed-capture admission is answered by the mechanism that stamped this
    /// task's backend identity, read through the runtime rather than inferred
    /// from a backend string: the injected keyed mechanism admits it, and the
    /// same mechanism with the trait's default does not.
    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn keyed_capture_admission_comes_from_the_injected_mechanism() {
        use crate::execution::task_runtime::test_support::FakeMechanism;
        use crate::model::wire::task::runtime::TrialExecutionContext;
        use aiperf_core::clock::SimClock;
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let state = fake::FakeContainerState::new(fake::FakeScript::default());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
                let trial_root = tempfile::tempdir().unwrap();
                let task = BoundHarborTask::synthetic(
                    manifest(PhaseNetwork::Public, PhaseNetwork::NoNetwork),
                    "drive the environment",
                    tempfile::tempdir().unwrap(),
                );
                let spec = agent_environment_spec(&task, "fixture-image", "unrestricted", None);
                let execution = TrialExecutionContext {
                    profile: "p".into(),
                    task: "a".into(),
                    repetition_index: 0,
                    trial: 0,
                    generation: 0,
                };

                // A mechanism that admits keyed capture, opened through the
                // runtime the trial actually holds.
                let keyed = Rc::new(FakeMechanism::new());
                keyed.set_admits_keyed_capture(true);
                let keyed_factory = EvalTaskFactory::new(keyed);
                let mut services = worker.services(&clock);
                services.factory = &keyed_factory;
                services.execution = Some(&execution);
                services.custody_directory = Some(trial_root.path().to_path_buf());
                let opened = open_task(&services, &spec, TaskRole::Agent, None, None)
                    .await
                    .unwrap();
                assert!(
                    opened.task.admits_keyed_capture(),
                    "the injected keyed mechanism admits keyed capture"
                );
                opened.task.activate_agent(None).unwrap();
                opened.guard.close().await.unwrap();

                // The same injection with the trait's default: refused, because
                // admission is read from the retained mechanism, not a string.
                let plain_factory = EvalTaskFactory::new(Rc::new(FakeMechanism::new()));
                let plain_execution = TrialExecutionContext {
                    generation: 1,
                    ..execution.clone()
                };
                let mut services = worker.services(&clock);
                services.factory = &plain_factory;
                services.execution = Some(&plain_execution);
                services.custody_directory = Some(trial_root.path().to_path_buf());
                let opened = open_task(&services, &spec, TaskRole::Agent, None, None)
                    .await
                    .unwrap();
                assert!(
                    !opened.task.admits_keyed_capture(),
                    "admission is read from the retained mechanism, not a backend string"
                );
                opened.task.activate_agent(None).unwrap();
                opened.guard.close().await.unwrap();
            })
            .await;
    }

    /// Every open mints an independent physical task id: the same logical
    /// execution and role opened twice never shares the id that names its
    /// `aiperf-task-<label>-<id>` resources and keys custody's delete-by-id.
    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn each_open_mints_an_independent_physical_task_id() {
        use crate::execution::task_runtime::test_support::FakeMechanism;
        use aiperf_core::clock::SimClock;
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let state = fake::FakeContainerState::new(fake::FakeScript::default());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
                let task = BoundHarborTask::synthetic(
                    manifest(PhaseNetwork::Public, PhaseNetwork::NoNetwork),
                    "drive the environment",
                    tempfile::tempdir().unwrap(),
                );
                let spec = agent_environment_spec(&task, "fixture-image", "unrestricted", None);
                let factory = EvalTaskFactory::new(Rc::new(FakeMechanism::new()));
                let mut services = worker.services(&clock);
                services.factory = &factory;
                let mut ids = std::collections::BTreeSet::new();
                for _ in 0..2 {
                    let opened = open_task(&services, &spec, TaskRole::Agent, None, None)
                        .await
                        .unwrap();
                    let id = opened.task.identity().task_id;
                    assert!(
                        id.len() == 32
                            && id
                                .bytes()
                                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
                        "{id:?}"
                    );
                    ids.insert(id);
                    opened.task.activate_agent(None).unwrap();
                    opened.guard.close().await.unwrap();
                }
                assert_eq!(ids.len(), 2);
                worker.close().await;
            })
            .await;
    }

    /// A custody-journal fault under the default binding fails the close
    /// instead of silently releasing: with the journal renamed away, close
    /// reports the recording failure, the live current generation is still
    /// deleted by its retained identity, and the unaccounted predecessor
    /// generation is fenced — never name-resolved, never released over.
    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn default_composition_custody_journal_fault_fails_close_without_releasing() {
        use crate::execution::task_runtime::test_support::FakeMechanism;
        use crate::model::wire::task::runtime::TrialExecutionContext;
        use aiperf_core::clock::SimClock;
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let state = fake::FakeContainerState::new(fake::FakeScript::default());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
                let mechanism = Rc::new(FakeMechanism::new());
                let factory = EvalTaskFactory::new(mechanism.clone());
                let trial_root = tempfile::tempdir().unwrap();
                let execution = TrialExecutionContext {
                    profile: "p".into(),
                    task: "a".into(),
                    repetition_index: 0,
                    trial: 0,
                    generation: 0,
                };
                let mut services = worker.services(&clock);
                services.factory = &factory;
                services.execution = Some(&execution);
                services.custody_directory = Some(trial_root.path().to_path_buf());
                let task = BoundHarborTask::synthetic(
                    manifest(PhaseNetwork::Public, PhaseNetwork::NoNetwork),
                    "drive the environment",
                    tempfile::tempdir().unwrap(),
                );
                let spec = agent_environment_spec(&task, "fixture-image", "unrestricted", None);
                let opened = open_task_topology(
                    &services,
                    &spec,
                    TaskRole::Agent,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await
                .unwrap();
                let custody_file = trial_root
                    .path()
                    .join("custody/gen-0/agent/task-custody.jsonl");
                assert!(custody_file.is_file());
                opened.task.activate_agent(None).unwrap();
                let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
                let command = opened
                    .task
                    .command(
                        crate::model::wire::task::protocol::CommandPurpose::Agent,
                        vec!["true".into()],
                    )
                    .unwrap();
                opened
                    .task
                    .start(command, &limit)
                    .await
                    .unwrap()
                    .observe(Duration::from_secs(1))
                    .await
                    .unwrap();
                // A recreate leaves a live predecessor generation in custody.
                mechanism.recreate_unretired();
                let command = opened
                    .task
                    .command(
                        crate::model::wire::task::protocol::CommandPurpose::Agent,
                        vec!["true".into()],
                    )
                    .unwrap();
                opened
                    .task
                    .start(command, &limit)
                    .await
                    .unwrap()
                    .observe(Duration::from_secs(1))
                    .await
                    .unwrap();
                opened.task.quiesce_agent(&limit).await.unwrap();
                // The journal is lost before close: custody accounting is
                // broken exactly where the predecessor's release would be
                // recorded.
                let held = trial_root
                    .path()
                    .join("custody/gen-0/agent/held-custody.jsonl");
                std::fs::rename(&custody_file, &held).unwrap();
                let crate::execution::task_runtime::OpenedTask {
                    guard,
                    task,
                    admission: _,
                    windows,
                } = opened;
                // The close refuses to claim cleanup it cannot record...
                assert!(guard.close().await.is_err());
                // ...still deletes the live current generation by its retained
                // identity, and fences the unaccounted predecessor rather
                // than releasing over it.
                let deleted = mechanism.deleted_targets();
                assert_eq!(deleted.len(), 1, "{deleted:?}");
                assert_eq!(deleted[0].generation, "fake-recreation-1");
                drop(task);
                drop(windows);
                worker.close().await;
            })
            .await;
    }

    #[test]
    fn stage_labels_are_the_serialized_names() {
        for stage in [
            TrialStage::Provision,
            TrialStage::Agent,
            TrialStage::Oracle,
            TrialStage::Freeze,
            TrialStage::Verify,
            TrialStage::Teardown,
        ] {
            assert_eq!(serde_json::to_value(stage).unwrap(), stage.label());
        }
    }

    #[test]
    fn object_ids_are_full_lowercase_hex() {
        assert!(is_object_id(&"a".repeat(40)));
        assert!(is_object_id(&"0".repeat(64)));
        assert!(!is_object_id(&"A".repeat(40)));
        assert!(!is_object_id("HEAD"));
        assert!(!is_object_id(&"a".repeat(39)));
    }

    #[test]
    fn only_proven_command_deadlines_become_verifier_timeouts() {
        assert!(matches!(
            VerifierError::from(commands::CommandError::Deadline(None)),
            VerifierError::NoReward(NoRewardCause::VerifierTimeout)
        ));
        // Retained timeout evidence never upgrades the authored no-reward cause.
        assert!(matches!(
            VerifierError::from(commands::CommandError::Deadline(Some(Box::new((
                b"partial stdout".to_vec(),
                b"partial stderr".to_vec()
            ))))),
            VerifierError::NoReward(NoRewardCause::VerifierTimeout)
        ));
        let reason = "task command deadline exhausted without proven settlement";
        assert!(matches!(
            VerifierError::from(commands::CommandError::Runtime(reason.into())),
            VerifierError::Infrastructure(retained) if retained == reason
        ));
    }

    #[test]
    fn authored_no_reward_is_distinct_from_infrastructure_failure() {
        for cause in [
            NoRewardCause::VerifierTimeout,
            NoRewardCause::RewardAbsent,
            NoRewardCause::RewardInvalid,
        ] {
            let mut record = TrialRecord::failed(TrialStage::Verify, "before");
            apply_verifier_outcome(
                &mut record,
                VerifierOutcome {
                    result: Err(VerifierError::NoReward(cause)),
                    apply: PatchApply::InPlace,
                    output: None,
                    exit_status: None,
                    artifact: None,
                },
            );
            assert_eq!(
                record.verification,
                VerifyRecord::NoReward {
                    cause,
                    exit_status: None
                }
            );
            assert_eq!(record.reward(), None);
        }
        assert!(matches!(
            reward_export_error(TaskRuntimeError::Refused),
            VerifierError::NoReward(NoRewardCause::RewardInvalid)
        ));
        for error in [
            TaskRuntimeError::Transport,
            TaskRuntimeError::Uncertain,
            TaskRuntimeError::Deadline,
        ] {
            assert!(matches!(
                reward_export_error(error),
                VerifierError::Infrastructure(_)
            ));
        }
    }

    #[test]
    fn unverified_patches_score_zero_and_failures_score_nothing() {
        let mut record = TrialRecord::failed(TrialStage::Verify, "x");
        assert_eq!(record.reward(), None);
        record.verification = VerifyRecord::PatchTooLarge { bytes: 5 };
        assert_eq!(record.reward(), Some(0.0));
        record.verification = VerifyRecord::PatchApplyFailed {};
        assert_eq!(record.reward(), Some(0.0));
        record.verification = VerifyRecord::NotRun {};
        assert_eq!(record.reward(), None);
    }

    pub(super) fn manifest(agent: PhaseNetwork, verifier: PhaseNetwork) -> TaskManifest {
        let digest = crate::runs::trial::ArtifactDigest::from_bytes(b"networks");
        TaskManifest {
            name: "networks".to_owned(),
            ordinal: 0,
            dataset_name: "networks-dataset".to_owned(),
            lock_sha256: "1".repeat(64),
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
            agent_network: agent,
            verifier_network: verifier,
            agent_timeout: None,
            verifier_timeout: None,
        }
    }

    fn sandbox(verify: VerifyMode, verifier_egress: VerifierEgress) -> SandboxConfig {
        SandboxConfig {
            extra_docker_compose: Vec::new(),
            force_build: false,
            verify,
            verifier_egress,
            image_ledger: None,
            image: None,
            workdir: None,
            backend: Default::default(),
            kubernetes: None,
            source_cache: None,
            offline_images: None,
        }
    }

    #[test]
    fn separate_verifier_spec_uses_its_own_image_resources_workdir_and_user() {
        use crate::execution::task::harbor::BoundVerifierEnvironment;
        use crate::execution::task::image::PreparedVerifierImage;
        let mut task = BoundHarborTask::synthetic(
            manifest(PhaseNetwork::NoNetwork, PhaseNetwork::NoNetwork),
            "solve",
            tempfile::tempdir().unwrap(),
        );
        task.manifest
            .environment
            .insert("AGENT_ONLY".into(), "must not leak".into());
        task.manifest
            .verifier_environment
            .insert("GRADER_ONLY".into(), "yes".into());
        task.manifest.verifier_user = Some("1000".into());
        let image_id = format!("sha256:{}", "b".repeat(64));
        let source_digest = ArtifactDigest::from_bytes(b"grader fixture");
        let mut verifier = BoundVerifierEnvironment::new(
            crate::model::wire::plan::ImageSource::prebuilt("grader:one".into()).unwrap(),
            source_digest.clone(),
            None,
            Some("/grader".into()),
            Some(crate::model::wire::plan::ContainerResources {
                cpus: Some(aiperf_core::host_probe::cpu::CpuLimit::try_from(0.5).unwrap()),
                memory_mb: Some(768),
            }),
        );
        verifier.image = Some(PreparedVerifierImage {
            source_digest,
            entry_sha256: String::new(),
            uv_is_proven: false,
            image_id: image_id.clone(),
            image_selection: None,
            compose_cache_observation: None,
            workdir: "/grader".into(),
            emulation: None,
        });
        task.verifier = Some(verifier);
        let spec = verifier_environment_spec(&task, "agent-image", "none").unwrap();
        assert_eq!(spec.image, image_id);
        assert_eq!(spec.workdir, "/grader");
        assert_eq!(spec.user.as_deref(), Some("1000"));
        assert_eq!(spec.cpus.unwrap().as_f64(), 0.5);
        assert_eq!(spec.memory_bytes, Some(768 * 1024 * 1024));
        assert!(!spec.environment.contains_key("AGENT_ONLY"));
        assert_eq!(
            spec.environment.get("GRADER_ONLY").map(String::as_str),
            Some("yes")
        );
        assert_eq!(
            crate::execution::task::timing::verifier_allowance(None),
            Duration::from_secs(600)
        );
        assert_eq!(
            spec.image_platform, None,
            "an unrecorded platform is not invented qualification"
        );
        for platform in ["", "linux/arm64/v8"] {
            let image = task.verifier.as_mut().unwrap().image.as_mut().unwrap();
            image.image_selection = Some(
                crate::execution::contracts::execution::DockerImageSelection::new(
                    image_id.clone(),
                    platform.into(),
                    "/image-native".into(),
                    None,
                    None,
                )
                .unwrap(),
            );
            image.emulation = Some(crate::execution::task::image::ImageEmulation::Unrecorded);
            let spec = verifier_environment_spec(&task, "agent-image", "none").unwrap();
            assert_eq!(spec.image, image_id);
            assert_eq!(spec.image_platform.as_deref(), Some(platform));
            assert_eq!(
                spec.workdir, "/grader",
                "authored command directory remains independent"
            );
        }
    }

    #[test]
    fn command_only_artifacts_are_external_without_injecting_a_model_endpoint() {
        let root = tempfile::tempdir().unwrap();
        let mut task = BoundHarborTask::synthetic(
            manifest(PhaseNetwork::NoNetwork, PhaseNetwork::NoNetwork),
            "Write the result.",
            root,
        );
        assert!(matches!(
            task.inputs.endpoint(),
            AgentEndpoint::RequestPlane
        ));
        task.bind_command_only();
        assert!(matches!(task.inputs.endpoint(), AgentEndpoint::CommandOnly));
        let spec =
            agent_environment_spec(&task, &format!("sha256:{}", "a".repeat(64)), "none", None);
        assert!(!spec.environment.contains_key(KEYLESS_BASE_URL_VARIABLE));
        assert!(!spec.environment.contains_key("OPENAI_API_KEY"));
    }

    #[test]
    fn authored_accelerators_lower_into_agent_and_fresh_verifier_specs() {
        use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
        for separate in [false, true] {
            let root = tempfile::tempdir().unwrap();
            std::fs::create_dir(root.path().join("environment")).unwrap();
            std::fs::create_dir(root.path().join("tests")).unwrap();
            let verifier = if separate {
                "[verifier]\nenvironment_mode = 'separate'\n[verifier.environment.tpu]\ntype = 'v6e'\ntopology = '2x2'\n"
            } else {
                ""
            };
            std::fs::write(root.path().join("task.toml"), format!(
                "[environment]\nworkdir = '/testbed'\ngpus = 2\ngpu_types = ['H100']\n{verifier}"
            )).unwrap();
            std::fs::write(root.path().join("instruction.md"), "accelerator fixture").unwrap();
            std::fs::write(root.path().join("environment/Dockerfile"), "FROM scratch\n").unwrap();
            std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
            let source = HarborSource::local(root.path().to_string_lossy().into_owned()).unwrap();
            let imported = HarborImporter::new(&NativeSourceAcquirer)
                .import(&source)
                .unwrap();
            let mut task = BoundHarborTask::bind_package(&imported, "accelerators", None).unwrap();
            let agent = agent_environment_spec(&task, "image", "unrestricted", None);
            assert_eq!(agent.accelerators.gpu_count(), 2);
            assert_eq!(agent.accelerators.gpu_types.as_ref().unwrap(), &["H100"]);
            assert!(agent.accelerators.tpu.is_none());
            if let Some(verifier) = &mut task.verifier {
                verifier.image = Some(crate::execution::task::image::PreparedVerifierImage {
                    source_digest: verifier.source_digest.clone(),
                    entry_sha256: String::new(),
                    uv_is_proven: false,
                    image_id: format!("sha256:{}", "b".repeat(64)),
                    image_selection: None,
                    compose_cache_observation: None,
                    workdir: "/testbed".into(),
                    emulation: None,
                });
                verifier.workdir = Some("/testbed".into());
            }
            let verifier = verifier_environment_spec(&task, "image", "unrestricted").unwrap();
            if separate {
                assert_eq!(verifier.accelerators.gpu_count(), 0);
                assert_eq!(
                    verifier.accelerators.tpu.as_ref().unwrap().chip_count(),
                    Some(4)
                );
            } else {
                assert_eq!(verifier.accelerators, agent.accelerators);
            }
        }
    }

    #[test]
    fn runtime_provider_override_replaces_both_provider_maps_but_not_task_literals() {
        use aiperf_workloads::agent::api::environment::SecretValue;
        let root = tempfile::tempdir().unwrap();
        let mut manifest = manifest(PhaseNetwork::Public, PhaseNetwork::NoNetwork);
        manifest
            .environment
            .insert("TASK_LITERAL".into(), "preserved".into());
        let mut task = BoundHarborTask::synthetic(manifest, "instruction", root);
        task.inputs.set_provider_environment(
            crate::capture::run_config::ExternalAgentProvider::ClaudeCode,
            None,
            BTreeMap::from([("STALE_PROVIDER_BASE".into(), "original-endpoint".into())]),
            BTreeMap::from([(
                "ANTHROPIC_AUTH_TOKEN".into(),
                SecretValue::new("original-secret"),
            )]),
            Vec::new(),
        );
        let replacement = ProviderEnvironmentOverride {
            environment: BTreeMap::from([(
                "ANTHROPIC_BASE_URL".into(),
                "https://model.example/v1".into(),
            )]),
            secret_environment: BTreeMap::from([(
                "ANTHROPIC_API_KEY".into(),
                SecretValue::new("trial-credential"),
            )]),
            control_secrets: Vec::new(),
        };
        let spec = agent_environment_spec(&task, "image", "public", Some(&replacement));
        assert_eq!(spec.environment["TASK_LITERAL"], "preserved");
        assert_eq!(
            spec.environment["ANTHROPIC_BASE_URL"],
            "https://model.example/v1"
        );
        assert!(!spec.environment.contains_key("STALE_PROVIDER_BASE"));
        assert!(!spec.secret_environment.contains_key("ANTHROPIC_AUTH_TOKEN"));
        assert_eq!(
            spec.secret_environment["ANTHROPIC_API_KEY"].exposed(),
            "trial-credential"
        );
        let bound = agent_environment_spec(&task, "image", "public", None);
        assert_eq!(
            bound.environment["STALE_PROVIDER_BASE"],
            "original-endpoint"
        );
        assert_eq!(
            bound.secret_environment["ANTHROPIC_AUTH_TOKEN"].exposed(),
            "original-secret"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn mcp_control_provenance_preserves_public_version_and_masks_bare_and_grant_credentials()
    {
        use crate::capture::run_config::ExternalAgentProvider;
        use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
        use aiperf_core::clock::SimClock;
        use aiperf_workloads::agent::api::environment::SecretValue;
        tokio::task::LocalSet::new()
            .run_until(async {
                for uses_override in [false, true] {
                    let mut task = BoundHarborTask::synthetic(
                        manifest(PhaseNetwork::Public, PhaseNetwork::NoNetwork),
                        "control provenance",
                        tempfile::tempdir().unwrap(),
                    );
                    let carriers = |credential: &str| {
                        BTreeMap::from([
                            ("AIPERF_MCP_AUTH_0_0".to_owned(), SecretValue::new("1")),
                            (
                                "AIPERF_MCP_AUTH_0_1".to_owned(),
                                SecretValue::new(format!("Bearer {credential}")),
                            ),
                        ])
                    };
                    let mcp_secrets = |credential: &str| {
                        vec![
                            SecretValue::new(credential),
                            SecretValue::new(format!("Bearer {credential}")),
                        ]
                    };
                    let mut original = carriers("sk-original-mcp");
                    original.insert(
                        "ANTHROPIC_API_KEY".into(),
                        SecretValue::new("original-model-canary"),
                    );
                    task.inputs.set_provider_environment(
                        ExternalAgentProvider::ClaudeCode,
                        None,
                        BTreeMap::new(),
                        original,
                        mcp_secrets("sk-original-mcp"),
                    );
                    let mut replacement = carriers("sk-gateway-mcp");
                    replacement.insert(
                        "ANTHROPIC_API_KEY".into(),
                        SecretValue::new("gateway-grant-canary"),
                    );
                    let replacement = ProviderEnvironmentOverride {
                        environment: BTreeMap::new(),
                        secret_environment: replacement,
                        control_secrets: mcp_secrets("sk-gateway-mcp"),
                    };
                    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                    let state = fake::FakeContainerState::new(fake::FakeScript::default());
                    let worker =
                        HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
                    let mechanism = Rc::new(FakeMechanism::new());
                    let factory = EvalTaskFactory::new(mechanism.clone());
                    let mut services = worker.services(&clock);
                    services.factory = &factory;
                    services.provider_environment_override = uses_override.then_some(&replacement);
                    let spec = agent_environment_spec(
                        &task,
                        "fixture-image",
                        "unrestricted",
                        services.provider_environment_override,
                    );
                    assert_eq!(
                        spec.secret_environment["AIPERF_MCP_AUTH_0_0"].exposed(),
                        "1"
                    );
                    let controls =
                        provider_control_redactions(&task, services.provider_environment_override);
                    assert!(!controls.iter().any(|value| value.exposed() == "1"));
                    let opened = open_task_topology(
                        &services,
                        &spec,
                        TaskRole::Agent,
                        None,
                        None,
                        Some(&controls),
                        None,
                        None,
                    )
                    .await
                    .unwrap();
                    let runtime = &opened.task;
                    phase_contexts(runtime, &task, &services, TaskRole::Agent)
                        .await
                        .unwrap();
                    runtime.activate_agent(None).unwrap();
                    let (mcp, model) = if uses_override {
                        ("sk-gateway-mcp", "gateway-grant-canary")
                    } else {
                        ("sk-original-mcp", "original-model-canary")
                    };
                    let bytes = format!("2.1.0 1 {mcp} Bearer {mcp} {model}").into_bytes();
                    mechanism.push_command(FakeCommand {
                        stdout: bytes.clone(),
                        stderr: bytes,
                        ..Default::default()
                    });
                    let request = runtime
                        .command(CommandPurpose::Agent, vec!["probe".into()])
                        .unwrap();
                    let output = commands::run(runtime, request, &clock, Duration::from_secs(2))
                        .await
                        .unwrap();
                    for bytes in [output.stdout(), output.stderr()] {
                        let text = std::str::from_utf8(bytes).unwrap();
                        assert!(
                            text.starts_with("2.1.0 1 "),
                            "public carrier is not a needle: {text}"
                        );
                        assert!(!text.contains(mcp), "bare MCP credential leaked");
                        assert!(!text.contains(model), "model/grant credential leaked");
                    }
                    let requests = mechanism.commands();
                    let delivered = requests.last().unwrap();
                    assert_eq!(delivered.environment["AIPERF_MCP_AUTH_0_0"], "1");
                    assert_eq!(
                        delivered.environment["AIPERF_MCP_AUTH_0_1"],
                        format!("Bearer {mcp}")
                    );
                    assert_eq!(delivered.environment["ANTHROPIC_API_KEY"], model);
                    opened.guard.close().await.unwrap();
                    worker.close().await;
                }
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn verifier_private_values_never_enter_agent_persistence_scope() {
        use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
        use aiperf_core::clock::SimClock;
        tokio::task::LocalSet::new()
            .run_until(async {
                let mut task = BoundHarborTask::synthetic(
                    manifest(PhaseNetwork::Public, PhaseNetwork::NoNetwork),
                    "phase isolation",
                    tempfile::tempdir().unwrap(),
                );
                task.resolve_environment_overrides(
                    &BTreeMap::from([("PASSWORD".into(), "agent-private-value".into())]),
                    &BTreeMap::from([("PASSWORD".into(), "verifier-private-value".into())]),
                    |_| None,
                )
                .unwrap();
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker = HarborWorker::open_on(
                    &LocalProvider::Fake(
                        fake::FakeContainerState::new(fake::FakeScript::default()),
                    ),
                    &clock,
                    None,
                )
                .unwrap();
                let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::default();
                for role in [TaskRole::Agent, TaskRole::Verifier] {
                    let mechanism = Rc::new(FakeMechanism::new());
                    let factory = EvalTaskFactory::new(mechanism.clone());
                    let mut services = worker.services(&clock);
                    services.factory = &factory;
                    services.persistence_secrets = Some(scope.clone());
                    let spec = environment_spec(&task, "fixture-image", "unrestricted");
                    let opened = open_task(&services, &spec, role, None, None).await.unwrap();
                    phase_contexts(&opened.task, &task, &services, role)
                        .await
                        .unwrap();
                    let bytes = b"agent-private-value verifier-private-value";
                    mechanism.push_command(FakeCommand {
                        stdout: bytes.to_vec(),
                        stderr: bytes.to_vec(),
                        ..Default::default()
                    });
                    let request = opened
                        .task
                        .command(CommandPurpose::Harness, vec!["probe".into()])
                        .unwrap();
                    let observed =
                        commands::run(&opened.task, request, &clock, Duration::from_secs(2))
                            .await
                            .unwrap();
                    assert_eq!(
                        observed.stdout(),
                        bytes,
                        "semantic task observations stay original"
                    );
                    let diagnostic = String::from_utf8_lossy(observed.stderr());
                    assert!(!diagnostic.contains("agent-private-value"));
                    assert_eq!(
                        diagnostic.contains("verifier-private-value"),
                        role == TaskRole::Agent,
                        "Verifier-only provenance must not classify Agent observations"
                    );
                    let retained_agent = scope.snapshot().unwrap();
                    assert!(retained_agent.contains_text("agent-private-value"));
                    assert!(
                        !retained_agent.contains_text("verifier-private-value"),
                        "fresh Verifier cannot contaminate finalized Agent persistence"
                    );
                    if role == TaskRole::Agent {
                        opened.task.activate_agent(None).unwrap();
                        let deadline =
                            Deadline::from_timeout(clock.clone(), Duration::from_secs(2));
                        opened.task.quiesce_agent(&deadline).await.unwrap();
                        opened
                            .task
                            .retain_diagnostic_redactions(task.output_redactions(true))
                            .unwrap();
                        assert!(
                            !scope
                                .snapshot()
                                .unwrap()
                                .contains_text("verifier-private-value"),
                            "in-place Verifier cannot extend closed Agent provenance either"
                        );
                    }
                    opened.guard.close().await.unwrap();
                }
                worker.close().await;
            })
            .await;
    }

    #[test]
    fn fresh_verifier_spec_replaces_agent_environment_and_user() {
        for verifier_user in [None, Some("verifier-user")] {
            let root = tempfile::tempdir().unwrap();
            let mut manifest = manifest(PhaseNetwork::Public, PhaseNetwork::NoNetwork);
            manifest.user = Some("agent-user".to_owned());
            manifest.verifier_user = verifier_user.map(str::to_owned);
            manifest.environment = BTreeMap::from([
                ("COMMON".to_owned(), "agent-override".to_owned()),
                ("COLLISION".to_owned(), "agent-value".to_owned()),
                ("AGENT_ONLY".to_owned(), "agent-value".to_owned()),
            ]);
            manifest.verifier_environment = BTreeMap::from([
                ("COMMON".to_owned(), "base-value".to_owned()),
                ("COLLISION".to_owned(), "verifier-override".to_owned()),
                ("VERIFIER_ONLY".to_owned(), "verifier-value".to_owned()),
            ]);
            manifest.resources = Some(crate::model::wire::plan::ContainerResources {
                cpus: Some(aiperf_core::host_probe::cpu::CpuLimit::try_from(2.0).unwrap()),
                memory_mb: Some(512),
            });
            let task = BoundHarborTask::synthetic(manifest, "Write the result.", root);
            let image = format!("sha256:{}", "a".repeat(64));
            let agent = agent_environment_spec(&task, &image, "none", None);
            assert_eq!(agent.environment["COMMON"], "agent-override");
            assert!(agent.environment.contains_key("AGENT_ONLY"));
            assert_eq!(agent.user.as_deref(), Some("agent-user"));
            let mut expected = environment_spec(&task, &image, "none");
            expected.environment = task.manifest.verifier_environment.clone();
            expected.user = verifier_user.map(str::to_owned);
            let verifier = verifier_environment_spec(&task, &image, "none").unwrap();
            assert_eq!(verifier, expected);
            assert_eq!(verifier.environment["COMMON"], "base-value");
            assert_eq!(verifier.environment["COLLISION"], "verifier-override");
            assert!(!verifier.environment.contains_key("AGENT_ONLY"));
            assert_eq!(
                verifier.cpus,
                Some(aiperf_core::host_probe::cpu::CpuLimit::try_from(2.0).unwrap())
            );
            assert_eq!(verifier.memory_bytes, Some(512 * 1024 * 1024));
            assert!(verifier.secret_environment.is_empty());
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn provider_setup_preserves_full_agent_wall_and_neutral_public_policy() {
        use crate::capture::run_config::ExternalAgentProvider;
        use crate::execution::task_runtime::{
            HelperTransport, LocalBoxFuture, PreparedTaskOpen, TaskMechanism,
        };
        use crate::model::wire::task::runtime::{
            DeletionObservation, HelperMode, TargetObservation, TaskRuntimeError,
        };
        use aiperf_core::clock::SimClock;
        use aiperf_core::model::agent::stop::AgentStopReason;
        use std::sync::Arc;

        // Observe the real engine/factory boundary before the fixture's Docker
        // adapter translates the policy to its concrete managed network.
        struct PublicPolicyMechanism(Rc<dyn TaskMechanism>);
        impl TaskMechanism for PublicPolicyMechanism {
            fn admit(
                &self,
                request: TaskAdmissionRequest<'_>,
            ) -> Result<PreparedTaskOpen, TaskRuntimeError> {
                assert_eq!(request.spec.network_lease, "unrestricted");
                self.0.admit(request)
            }
            fn retire_preparation(
                &self,
                retirement: crate::execution::task_runtime::TaskPreparationRetirement,
            ) -> Result<(), TaskRuntimeError> {
                self.0.retire_preparation(retirement)
            }
            fn create<'a>(
                &'a self,
                open: &'a PreparedTaskOpen,
            ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
                self.0.create(open)
            }
            fn inspect<'a>(
                &'a self,
                target: &'a OwnedTaskIdentity,
            ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
                self.0.inspect(target)
            }
            fn path_protections(
                &self,
                target: &OwnedTaskIdentity,
            ) -> Result<crate::model::wire::task::runtime::TaskPathProtections, TaskRuntimeError>
            {
                self.0.path_protections(target)
            }
            fn open_helper_stream<'a>(
                &'a self,
                target: &'a OwnedTaskIdentity,
                mode: HelperMode,
            ) -> LocalBoxFuture<'a, Result<HelperTransport, TaskRuntimeError>> {
                self.0.open_helper_stream(target, mode)
            }
            fn delete<'a>(
                &'a self,
                target: &'a OwnedTaskIdentity,
            ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
                self.0.delete(target)
            }
        }

        struct SetupClock {
            timers: Rc<dyn Clock>,
            state: Arc<fake::FakeContainerState>,
        }
        impl Clock for SetupClock {
            fn now_ns(&self) -> i64 {
                self.state.setup_elapsed_ns()
            }
            fn sleep(
                self: Rc<Self>,
                ns: i64,
            ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
                self.timers.clone().sleep(ns)
            }

            fn drive(
                self: std::rc::Rc<Self>,
                body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
            ) -> aiperf_core::clock::RunOutcome {
                aiperf_core::clock::drive_local(body)
            }
        }

        tokio::task::LocalSet::new()
            .run_until(async {
                for provider in [
                    ExternalAgentProvider::ClaudeCode,
                    ExternalAgentProvider::Codex,
                    ExternalAgentProvider::Pi,
                ] {
                    let root = tempfile::tempdir().unwrap();
                    std::fs::create_dir(root.path().join("environment")).unwrap();
                    std::fs::write(
                        root.path().join("environment/fake-image.json"),
                        br#"{"task":"networks","files":{}}"#,
                    )
                    .unwrap();
                    let mut task = BoundHarborTask::synthetic(
                        manifest(PhaseNetwork::Public, PhaseNetwork::Public),
                        "Inspect the workspace.",
                        root,
                    );
                    task.inputs.set_provider_environment(
                        provider,
                        None,
                        BTreeMap::new(),
                        BTreeMap::new(),
                        Vec::new(),
                    );
                    let state = fake::FakeContainerState::new(fake::FakeScript::default());
                    state.advance_setup_by(Duration::from_secs(300));
                    let clock: Rc<dyn Clock> = Rc::new(SetupClock {
                        timers: Rc::new(SimClock::new()),
                        state: state.clone(),
                    });
                    let runtime: Rc<dyn DockerRuntime> = Rc::new(state.runtime());
                    let factory = EvalTaskFactory::new(Rc::new(PublicPolicyMechanism(
                        state.task_mechanism("setup", clock.clone()),
                    )));
                    let reaper = EnvironmentReaper::new(clock.clone(), 4, 60_000_000_000);
                    let label = EnvLabel::new("setup-budget").unwrap();
                    let services = TrialServices {
                        verifier_terminal: None,
                        native_task_prompt: false,
                        provider_environment_override: None,
                        persistence_secrets: None,
                        image_runtime: Some(runtime),
                        compose_image_payloads: None,
                        budgets: None,
                        factory: &factory,
                        execution: None,
                        custody_directory: None,
                        reaper: &reaper,
                        clock: &clock,
                        allowance_clock: &clock,
                        label: &label,
                        docker_ops: None,
                        verifiers: None,
                    };
                    let plan = TrialPlan {
                        verify: VerifyMode::Fresh,
                        agent_budget: Some(Duration::from_secs(600)),
                        networks: TrialNetworks {
                            agent: PhaseNetwork::Public,
                            verifier: PhaseNetwork::Public,
                        },
                    };
                    let was_called = std::cell::Cell::new(false);
                    let stage = run_agent_stage(
                        &task,
                        plan,
                        &services,
                        None,
                        None,
                        None,
                        &mut (),
                        async |_, wall_ns, _, _, _terminal, _runtime, _state| {
                            crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                                was_called.set(true);
                                assert_eq!(
                                    Some(Duration::from_nanos(wall_ns.unwrap()) + WALL_STOP_GUARD),
                                    plan.agent_budget
                                );
                                AgentOutcome {
                                    stop: AgentStopReason::SandboxLost,
                                    ledger: Default::default(),
                                    counters: Default::default(),
                                    trajectory: None,
                                    submit_call: None,
                                    child_fault: None,
                                }
                            }))
                        },
                        async |_, _| Ok(()),
                        StepVerificationSelection::Enabled,
                    )
                    .await;
                    assert!(
                        was_called.get(),
                        "{provider:?}: setup never reached the agent"
                    );
                    let AgentStage::Terminal(record) = stage else {
                        panic!("an infrastructure stop froze a patch")
                    };
                    let setup = record.provider_setup.unwrap();
                    assert!(setup.failure.is_none(), "{setup:?}");
                    assert_eq!(setup.wall_time_ns, 300_000_000_000);
                    reaper.drain().await;
                    assert_eq!(state.live_containers(), 0);
                }
            })
            .await;
    }

    #[test]
    fn provider_binding_preserves_the_native_request_plane_endpoint() {
        let root = tempfile::tempdir().unwrap();
        let mut task = BoundHarborTask::synthetic(
            manifest(PhaseNetwork::Public, PhaseNetwork::NoNetwork),
            "Write the result.",
            root,
        );
        assert!(matches!(
            task.inputs.endpoint(),
            AgentEndpoint::RequestPlane
        ));
        task.inputs.set_provider_environment(
            crate::capture::run_config::ExternalAgentProvider::ClaudeCode,
            None,
            BTreeMap::from([("ANTHROPIC_MODEL".to_owned(), "claude-model".to_owned())]),
            BTreeMap::new(),
            Vec::new(),
        );
        assert!(matches!(
            task.inputs.endpoint(),
            AgentEndpoint::RequestPlane
        ));
        assert!(!task.inputs.provider_environment().is_empty());
    }

    fn attempt_networks(
        manifest: &TaskManifest,
        topology: Option<&HarborComposeTopology>,
        sandbox: &SandboxConfig,
    ) -> Result<TrialNetworks, String> {
        let root = tempfile::tempdir().unwrap();
        let task = BoundHarborTask::synthetic(manifest.clone(), "network fixture", root);
        phase_networks(
            &manifest.name,
            TrialNetworks {
                agent: manifest.agent_network,
                verifier: manifest.verifier_network,
            },
            topology,
            topology,
            verification_authority(task.verifier.is_some(), sandbox.verify)?,
            sandbox,
        )
    }

    #[test]
    fn authored_shared_network_mismatch_is_refused_before_execution() {
        let manifest = manifest(PhaseNetwork::Public, PhaseNetwork::Public);
        for egress in [VerifierEgress::None, VerifierEgress::OfflinePrewarmed] {
            let error = attempt_networks(&manifest, None, &sandbox(VerifyMode::Authored, egress))
                .unwrap_err();
            assert!(error.contains("authored shared/in_place"));
            assert!(error.contains("verify: fresh"));
        }
    }

    #[test]
    fn authored_separate_verification_keeps_independent_networks() {
        let root = tempfile::tempdir().unwrap();
        let mut task = BoundHarborTask::synthetic(
            manifest(PhaseNetwork::Public, PhaseNetwork::NoNetwork),
            "network fixture",
            root,
        );
        task.verifier = Some(
            crate::execution::task::harbor::BoundVerifierEnvironment::new(
                crate::model::wire::plan::ImageSource::prebuilt("grader:fixture".into()).unwrap(),
                ArtifactDigest::from_bytes(b"grader network fixture"),
                None,
                Some("/work".into()),
                None,
            ),
        );
        assert_eq!(
            super::attempt_networks(&task, &sandbox(VerifyMode::Authored, VerifierEgress::None))
                .unwrap(),
            TrialNetworks {
                agent: PhaseNetwork::Public,
                verifier: PhaseNetwork::NoNetwork,
            }
        );
        assert!(
            super::attempt_networks(&task, &sandbox(VerifyMode::InPlace, VerifierEgress::None))
                .is_err()
        );
    }

    #[test]
    fn authored_egress_runs_each_phase_on_its_authored_network() {
        use PhaseNetwork::{NoNetwork, Public};
        for (agent, verifier) in [
            (Public, Public),
            (NoNetwork, NoNetwork),
            (Public, NoNetwork),
            (NoNetwork, Public),
        ] {
            assert_eq!(
                attempt_networks(
                    &manifest(agent, verifier),
                    None,
                    &sandbox(VerifyMode::Fresh, VerifierEgress::Authored)
                ),
                Ok(TrialNetworks { agent, verifier })
            );
        }
    }

    #[test]
    fn operator_egress_narrows_only_the_verifier() {
        for egress in [VerifierEgress::None, VerifierEgress::OfflinePrewarmed] {
            assert_eq!(
                attempt_networks(
                    &manifest(PhaseNetwork::Public, PhaseNetwork::Public),
                    None,
                    &sandbox(VerifyMode::Fresh, egress)
                ),
                Ok(TrialNetworks {
                    agent: PhaseNetwork::Public,
                    verifier: PhaseNetwork::NoNetwork,
                })
            );
        }
    }

    #[test]
    fn in_place_verification_never_switches_the_agent_containers_network() {
        // Equal networks verify in place.
        assert!(
            attempt_networks(
                &manifest(PhaseNetwork::Public, PhaseNetwork::Public),
                None,
                &sandbox(VerifyMode::InPlace, VerifierEgress::Authored)
            )
            .is_ok()
        );
        assert!(
            attempt_networks(
                &manifest(PhaseNetwork::NoNetwork, PhaseNetwork::Public),
                None,
                &sandbox(VerifyMode::InPlace, VerifierEgress::None)
            )
            .is_ok()
        );
        // A verifier network that differs from the agent container's is
        // refused, whether authored or operator-narrowed.
        for (manifest, egress) in [
            (
                manifest(PhaseNetwork::Public, PhaseNetwork::NoNetwork),
                VerifierEgress::Authored,
            ),
            (
                manifest(PhaseNetwork::NoNetwork, PhaseNetwork::Public),
                VerifierEgress::Authored,
            ),
            (
                manifest(PhaseNetwork::Public, PhaseNetwork::Public),
                VerifierEgress::OfflinePrewarmed,
            ),
        ] {
            let refused = attempt_networks(&manifest, None, &sandbox(VerifyMode::InPlace, egress))
                .expect_err("refused");
            assert!(
                refused.contains("in_place") && refused.contains("verify: fresh"),
                "{refused}"
            );
        }
    }

    /// A minimal retained DinD Compose topology with the given network
    /// posture, for the Kubernetes capability rule.
    fn compose_topology(network: ComposeNetworkPolicy) -> HarborComposeTopology {
        HarborComposeTopology {
            project: crate::model::wire::plan::ComposeProjectPlan {
                definition_path: "environment/docker-compose.yaml".into(),
                services: std::collections::BTreeSet::from([
                    crate::model::wire::plan::ComposeServiceName::main(),
                ]),
                build_timeout: Duration::from_secs(600),
                startup_timeout: Some(Duration::from_secs(120)),
            },
            compose_file: Some(b"services:\n  main:\n    build: .\n".to_vec()),
            extra_overlays: vec![],
            main_source: crate::model::wire::task::topology::ComposeMainSource::Build,
            storage_mb: None,
            environment_archive_digest: crate::runs::trial::ArtifactDigest::from_bytes(
                b"environment",
            ),
            writable_mount_targets: vec![],
            network,
        }
    }

    #[test]
    fn kubernetes_network_capabilities_are_checked_before_execution() {
        // Direct mode (no Compose topology): pinned Harbor's direct GKE
        // advertises no disable_internet, so only public/public runs.
        for verify in [VerifyMode::Fresh, VerifyMode::InPlace] {
            for (agent, verifier) in [
                (PhaseNetwork::Public, PhaseNetwork::Public),
                (PhaseNetwork::Public, PhaseNetwork::NoNetwork),
                (PhaseNetwork::NoNetwork, PhaseNetwork::Public),
                (PhaseNetwork::NoNetwork, PhaseNetwork::NoNetwork),
            ] {
                let mut sandbox = sandbox(verify, VerifierEgress::Authored);
                sandbox.backend = crate::runs::trial::run_config::SandboxBackend::Kubernetes;
                assert_eq!(
                    attempt_networks(&manifest(agent, verifier), None, &sandbox).is_ok(),
                    agent == PhaseNetwork::Public && verifier == PhaseNetwork::Public
                );
            }
            for egress in [VerifierEgress::None, VerifierEgress::OfflinePrewarmed] {
                let mut sandbox = sandbox(verify, egress);
                sandbox.backend = crate::runs::trial::run_config::SandboxBackend::Kubernetes;
                assert!(
                    attempt_networks(
                        &manifest(PhaseNetwork::Public, PhaseNetwork::Public),
                        None,
                        &sandbox
                    )
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn own_compose_verifier_network_is_independent_and_can_be_explicitly_narrowed() {
        for authored_network in ["public", "no-network"] {
            let root = tempfile::tempdir().unwrap();
            std::fs::create_dir(root.path().join("environment")).unwrap();
            std::fs::create_dir(root.path().join("tests")).unwrap();
            std::fs::write(root.path().join("task.toml"), format!(
                "schema_version = '1.0'\n[environment]\nworkdir = '/agent'\n[verifier.environment]\nnetwork_mode = '{authored_network}'\nworkdir = '/checker'\n"
            )).unwrap();
            std::fs::write(root.path().join("instruction.md"), "solve").unwrap();
            std::fs::write(root.path().join("environment/Dockerfile"), "FROM agent\n").unwrap();
            std::fs::write(
                root.path().join("tests/docker-compose.yaml"),
                "services:\n  main:\n    build: .\n",
            )
            .unwrap();
            let imported = crate::source::import::HarborImporter::new(
                &crate::source::import::NativeSourceAcquirer,
            )
            .import(
                &crate::source::import::HarborSource::local(root.path().to_string_lossy()).unwrap(),
            )
            .unwrap();
            let task = BoundHarborTask::bind_package(&imported, "own-compose", None).unwrap();
            assert!(task.topology().is_none());
            assert!(task.verifier_uses_compose());
            for egress in [
                VerifierEgress::Authored,
                VerifierEgress::None,
                VerifierEgress::OfflinePrewarmed,
            ] {
                let mut sandbox = sandbox(VerifyMode::Authored, egress);
                sandbox.backend = crate::runs::trial::run_config::SandboxBackend::Kubernetes;
                let resolved = super::attempt_networks(&task, &sandbox).unwrap();
                assert_eq!(resolved.agent, PhaseNetwork::Public);
                assert_eq!(
                    resolved.verifier,
                    if egress == VerifierEgress::Authored && authored_network == "public" {
                        PhaseNetwork::Public
                    } else {
                        PhaseNetwork::NoNetwork
                    }
                );
            }
        }
    }

    #[test]
    fn kubernetes_dind_compose_enforces_the_authored_no_network_baseline() {
        // The DinD Compose profile stages the pinned main-only
        // `network_mode: none` overlay, so the authored no-network baseline
        // runs (pinned Harbor's GKE compose advertises disable_internet).
        let no_network = compose_topology(ComposeNetworkPolicy::NoNetwork);
        let mut sandbox = sandbox(VerifyMode::InPlace, VerifierEgress::Authored);
        sandbox.backend = crate::runs::trial::run_config::SandboxBackend::Kubernetes;
        assert_eq!(
            attempt_networks(
                &manifest(PhaseNetwork::NoNetwork, PhaseNetwork::NoNetwork),
                Some(&no_network),
                &sandbox
            ),
            Ok(TrialNetworks {
                agent: PhaseNetwork::NoNetwork,
                verifier: PhaseNetwork::NoNetwork,
            })
        );
        // A public topology enforces no isolation: a no-network phase is
        // refused rather than silently run on the public network.
        let public = compose_topology(ComposeNetworkPolicy::Public);
        let refused = attempt_networks(
            &manifest(PhaseNetwork::NoNetwork, PhaseNetwork::NoNetwork),
            Some(&public),
            &sandbox,
        )
        .expect_err("a public topology cannot honor a no-network phase");
        assert!(refused.contains("main-service overlay"), "{refused}");
        // The overlay cuts only the main service's network; a public phase on
        // a no-network topology would be silently narrowed, so it is refused.
        let refused = attempt_networks(
            &manifest(PhaseNetwork::Public, PhaseNetwork::Public),
            Some(&no_network),
            &sandbox,
        )
        .expect_err("a no-network topology cannot honor a public phase");
        assert!(refused.contains("main-service overlay"), "{refused}");
        // An operator-narrowed verifier on a public compose topology has no
        // no-network overlay to enforce it and is refused.
        for egress in [VerifierEgress::None, VerifierEgress::OfflinePrewarmed] {
            let mut sandbox = self::sandbox(VerifyMode::Fresh, egress);
            sandbox.backend = crate::runs::trial::run_config::SandboxBackend::Kubernetes;
            let refused = attempt_networks(
                &manifest(PhaseNetwork::Public, PhaseNetwork::Public),
                Some(&public),
                &sandbox,
            )
            .expect_err("a public topology cannot honor a narrowed no-network verifier");
            assert!(refused.contains("main-service overlay"), "{refused}");
        }
    }

    #[test]
    fn phase_networks_emit_provider_neutral_policies() {
        assert_eq!(network_lease(PhaseNetwork::NoNetwork), "none");
        assert_eq!(network_lease(PhaseNetwork::Public), "unrestricted");
    }

    /// The harness scripts run against a real Git repository with the host's
    /// `sh`, `git` and `patch`: a provisioned work tree carrying
    /// untracked image artifacts, as SWE-bench images can.
    mod harness_scripts {
        use super::*;
        use std::path::PathBuf;
        use std::process::Command;

        /// A command isolated from the host's Git configuration.
        fn command(program: &str, cwd: &Path) -> Command {
            let mut command = Command::new(program);
            command
                .current_dir(cwd)
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .env_remove("GIT_DIR")
                .env_remove("GIT_INDEX_FILE")
                .env_remove("GIT_OBJECT_DIRECTORY")
                .env_remove("GIT_ALTERNATE_OBJECT_DIRECTORIES")
                .env_remove("GIT_WORK_TREE")
                .env_remove("GIT_COMMON_DIR");
            command
        }

        fn sh(cwd: &Path, script: &str) -> (i32, String) {
            let output = command("sh", cwd).args(["-c", script]).output().unwrap();
            (
                output.status.code().unwrap_or(-1),
                String::from_utf8_lossy(&output.stdout).into_owned(),
            )
        }

        fn git(cwd: &Path, args: &[&str]) -> String {
            let output = command("git", cwd).args(args).output().unwrap();
            assert!(output.status.success(), "git {args:?}: {output:?}");
            String::from_utf8_lossy(&output.stdout).into_owned()
        }

        fn write(root: &Path, path: &str, bytes: &[u8]) {
            let path = root.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, bytes).unwrap();
        }

        /// Commit the staged fixture state without auto-maintenance.
        ///
        /// `git commit` spawns `git maintenance run --auto --detach`. Git
        /// 2.54 made the geometric strategy the default for `--auto` (2.55
        /// keeps it), and it repacks once two or more loose objects sit in the
        /// `17/` shard. The provisioned root tree (`1758c968…`) always does, so
        /// a commit hashing to `17…` (about one in 256 wall-clock timestamps)
        /// repacked the agent store in the background while a test was
        /// sampling it. The fixture must be quiescent before the baseline
        /// runs; only the fixture's own commit opts out, so harness scripts
        /// still run under default Git config.
        fn fixture_commit(repo: &Path, message: &str) {
            git(
                repo,
                &[
                    "-c",
                    "maintenance.auto=false",
                    "-c",
                    "user.name=f",
                    "-c",
                    "user.email=f@f",
                    "commit",
                    "-qm",
                    message,
                ],
            );
        }

        const APP: &[u8] = b"l1\nl2\nl3\nl4\nl5\nl6\nl7\n";

        /// The image's provisioned work tree: one commit plus untracked,
        /// non-ignored build artifacts (one binary) and an ignored file.
        fn provisioned(root: &Path, name: &str) -> PathBuf {
            let repo = root.join(name);
            std::fs::create_dir(&repo).unwrap();
            git(&repo, &["init", "-q", "--object-format=sha1"]);
            write(&repo, "app.py", APP);
            write(&repo, ".gitignore", b"*.log\n");
            git(&repo, &["add", "-A"]);
            fixture_commit(&repo, "base");
            write(&repo, "build/lib/app.py", APP);
            write(&repo, "build/lib/_native.bin", b"\x00\x01\x02\xff");
            write(&repo, "run.log", b"ignored\n");
            repo
        }

        fn object_files(repo: &Path) -> Vec<String> {
            git(repo, &["count-objects", "-v"])
                .lines()
                .filter(|line| line.starts_with("count:") || line.starts_with("in-pack:"))
                .map(str::to_owned)
                .collect()
        }

        fn baseline(repo: &Path) -> (String, String) {
            let (code, stdout) = sh(repo, &baseline_script());
            assert_eq!(code, 0, "{stdout}");
            let ids: Vec<&str> = stdout.split_whitespace().collect();
            assert!(
                ids.len() == 2 && ids.iter().all(|id| is_object_id(id)),
                "{stdout}"
            );
            (ids[0].to_owned(), ids[1].to_owned())
        }

        fn freeze_in(repo: &Path, tree: &str) -> String {
            let freeze_directory = repo.parent().unwrap().join(format!(
                "freeze-{}",
                repo.file_name().unwrap().to_string_lossy()
            ));
            let (code, stdout) = sh(
                repo,
                &freeze_script(tree, freeze_directory.to_str().unwrap()),
            );
            assert_eq!(code, 0, "{stdout}");
            let patch = std::fs::read_to_string(freeze_directory.join("patch.diff")).unwrap();
            assert_eq!(stdout.trim(), patch.len().to_string());
            patch
        }

        fn patch_paths(patch: &str) -> Vec<&str> {
            patch
                .lines()
                .filter_map(|line| line.strip_prefix("diff --git a/"))
                .filter_map(|rest| rest.split_once(" b/").map(|(path, _)| path))
                .collect()
        }

        fn apply_in(repo: &Path, tree: &str, patch: &str) -> String {
            let patch_path = repo.parent().unwrap().join("trial.patch");
            std::fs::write(&patch_path, patch).unwrap();
            let script = if patch.is_empty() {
                apply_script(tree, None)
            } else {
                apply_script(tree, Some(patch_path.to_str().unwrap()))
            };
            let output = command("sh", repo).args(["-c", &script]).output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{stdout}\n{stderr}");
            let marker = stdout
                .lines()
                .rev()
                .find_map(|line| line.trim().strip_prefix("aiperf-apply:"))
                .unwrap_or_else(|| panic!("no apply marker: {stdout}\n{stderr}"));
            if marker == "failed" {
                eprintln!("apply ladder failed:\nstdout={stdout}\nstderr={stderr}");
            }
            marker.to_owned()
        }

        #[test]
        fn the_baseline_is_the_provisioned_tree_and_leaves_the_agent_git_state_untouched() {
            let root = tempfile::tempdir().unwrap();
            let repo = provisioned(root.path(), "agent");
            let index = std::fs::read(repo.join(".git/index")).unwrap();
            let status = git(&repo, &["status", "--porcelain", "--untracked-files=all"]);
            let objects = object_files(&repo);
            let refs = git(&repo, &["for-each-ref"]);
            let head = git(&repo, &["rev-parse", "HEAD"]);
            let (commit, tree) = baseline(&repo);
            assert_eq!(git(&repo, &["for-each-ref"]), refs);
            assert_eq!(git(&repo, &["rev-parse", "HEAD"]), head);
            assert_eq!(commit, head.trim());
            assert_ne!(tree, git(&repo, &["rev-parse", "HEAD^{tree}"]).trim());
            // The agent sees exactly the provisioned Git state: refs, HEAD,
            // index bytes, status and object counts unchanged; the snapshot
            // lives in its private object directory.
            assert_eq!(std::fs::read(repo.join(".git/index")).unwrap(), index);
            assert_eq!(
                git(&repo, &["status", "--porcelain", "--untracked-files=all"]),
                status
            );
            assert!(status.contains("?? build/lib/app.py"), "{status}");
            assert_eq!(object_files(&repo), objects);
            assert!(repo.join(".git/aiperf-baseline/objects").is_dir());
            assert!(!repo.join(".git/aiperf-baseline/index").exists());
            // Re-snapshotting the same tree is deterministic.
            assert_eq!(baseline(&repo).1, tree);
        }

        #[test]
        fn the_freeze_holds_only_the_agents_change() {
            let root = tempfile::tempdir().unwrap();
            let repo = provisioned(root.path(), "agent");
            let (_, tree) = baseline(&repo);
            // No change: an empty patch, the image's artifacts are baseline.
            assert_eq!(freeze_in(&repo, &tree), "");
            // A tracked edit, an artifact edit and a new file: exactly those,
            // the artifact edit as a modification of the provisioned file.
            write(&repo, "app.py", b"l1\nl2\nX\nl4\nl5\nl6\nl7\n");
            write(&repo, "build/lib/app.py", b"rebuilt\n");
            write(&repo, "helper.py", b"VALUE = 42\n");
            write(&repo, "more.log", b"ignored\n");
            let patch = freeze_in(&repo, &tree);
            assert_eq!(
                patch_paths(&patch),
                ["app.py", "build/lib/app.py", "helper.py"],
                "{patch}"
            );
            assert_eq!(patch.matches("new file mode").count(), 1, "{patch}");
            assert!(!patch.contains("_native.bin"), "{patch}");
        }

        #[test]
        fn apply_script_preserves_exact_production_bytes_and_reset_composition() {
            // This is the pre-extraction composition verbatim. Do not execute
            // its destructive reset on the host: full reset integration remains
            // unverified here when the host's Git safety guard prohibits it.
            for base_tree in ["a".repeat(40), "b".repeat(64)] {
                let check = format!(
                    "provisioned=$({GIT} add -A && {GIT} write-tree) || provisioned=unreadable; \
                     if [ \"$provisioned\" != {base_tree} ]; then echo \"aiperf-apply:baseline:$provisioned\"; "
                );
                assert_eq!(
                    apply_script(&base_tree, None),
                    format!("{check}else echo aiperf-apply:empty; fi")
                );
                for patch_path in ["/tmp/trial.patch", "'/tmp/patch with spaces'"] {
                    let reset =
                        format!("{GIT} read-tree --reset -u {base_tree} && {GIT} clean -fdq");
                    let reference = format!(
                        "p={patch_path}; {check}\
                         elif {GIT} apply --index \"$p\"; then echo aiperf-apply:index; \
                         elif {reset} && {GIT} apply --index --3way \"$p\"; then echo aiperf-apply:3way; \
                         elif {reset} && {GIT} apply --index --reject \"$p\"; then echo aiperf-apply:reject; \
                         elif {reset} && patch --batch --fuzz=5 -p1 -i \"$p\" && {GIT} add -A; then echo aiperf-apply:fuzz; \
                         else echo aiperf-apply:failed; fi"
                    );
                    let actual = apply_script(&base_tree, Some(patch_path));
                    assert_eq!(actual, reference);
                    assert_eq!(actual.matches(&reset).count(), 3);
                    let [index, three_way, reject, fuzz] = apply_rungs();
                    assert!(actual.contains(&format!("elif {index}; then")));
                    for rung in [three_way, reject, fuzz] {
                        assert!(actual.contains(&format!("elif {reset} && {rung}; then")));
                    }
                }
            }
        }

        #[test]
        fn fresh_baseline_apply_rungs_keep_the_artifacts_without_host_resets() {
            let root = tempfile::tempdir().unwrap();
            let agent = provisioned(root.path(), "agent");
            let (_, tree) = baseline(&agent);
            write(&agent, "app.py", b"l1\nl2\nX\nl4\nl5\nl6\nl7\n");
            write(&agent, "build/lib/app.py", b"rebuilt\n");
            let patch = freeze_in(&agent, &tree);

            // `git apply --index` onto the staged provisioned tree.
            let fresh = provisioned(root.path(), "fresh");
            assert_eq!(apply_in(&fresh, &tree, &patch), "index");
            assert_eq!(
                std::fs::read(fresh.join("build/lib/app.py")).unwrap(),
                b"rebuilt\n"
            );
            assert_eq!(
                std::fs::read(fresh.join("build/lib/_native.bin")).unwrap(),
                b"\x00\x01\x02\xff"
            );

            // Exercise each exact production command against an independently
            // staged baseline, rather than executing host-forbidden reset/clean
            // commands between rungs or pretending those resets succeeded.
            // Reset composition is pinned separately above, not integration-
            // executed here. Only the fuzz rung can apply this drifted context.
            let fuzzy = "--- a/app.py\n+++ b/app.py\n@@ -1,7 +1,7 @@\n l1\n DRIFT\n-l3\n+Y\n l4\n l5\n l6\n l7\n";
            let patch_path = root.path().join("fuzzy.patch");
            std::fs::write(&patch_path, fuzzy).unwrap();
            for (index, rung) in apply_rungs().into_iter().enumerate() {
                let fixture = provisioned(root.path(), &format!("rung-{index}"));
                git(&fixture, &["add", "-A"]);
                assert_eq!(git(&fixture, &["write-tree"]).trim(), tree);
                let script = format!("p={}; {rung}", patch_path.display());
                let output = command("sh", &fixture)
                    .args(["-c", &script])
                    .output()
                    .unwrap();
                assert_eq!(
                    output.status.success(),
                    index == 3,
                    "rung {index}: stdout={} stderr={}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                assert_eq!(
                    std::fs::read(fixture.join("app.py")).unwrap(),
                    if index == 3 {
                        &b"l1\nl2\nY\nl4\nl5\nl6\nl7\n"[..]
                    } else {
                        APP
                    }
                );
                assert_eq!(
                    std::fs::read(fixture.join("build/lib/app.py")).unwrap(),
                    APP
                );
                assert_eq!(
                    std::fs::read(fixture.join("build/lib/_native.bin")).unwrap(),
                    b"\x00\x01\x02\xff"
                );
                assert_eq!(
                    std::fs::read(fixture.join("run.log")).unwrap(),
                    b"ignored\n"
                );
            }
        }

        #[test]
        fn a_verifier_tree_that_is_not_the_baseline_is_reported_not_applied() {
            let root = tempfile::tempdir().unwrap();
            let agent = provisioned(root.path(), "agent");
            let (_, tree) = baseline(&agent);
            write(&agent, "app.py", b"changed\n");
            let patch = freeze_in(&agent, &tree);
            let drifted = provisioned(root.path(), "drifted");
            write(&drifted, "build/lib/extra.py", b"drift\n");
            let marker = apply_in(&drifted, &tree, &patch);
            let provisioned_tree = marker.strip_prefix("baseline:").unwrap();
            assert!(is_object_id(provisioned_tree), "{marker}");
            assert_ne!(provisioned_tree, tree);
            assert_eq!(std::fs::read(drifted.join("app.py")).unwrap(), APP);
        }

        #[test]
        fn an_empty_patch_still_requires_the_baseline_tree() {
            let root = tempfile::tempdir().unwrap();
            let agent = provisioned(root.path(), "agent");
            let (_, tree) = baseline(&agent);
            assert_eq!(freeze_in(&agent, &tree), "");
            let fresh = provisioned(root.path(), "fresh");
            assert_eq!(apply_in(&fresh, &tree, ""), "empty");
            let drifted = provisioned(root.path(), "drifted");
            write(&drifted, "build/lib/extra.py", b"drift\n");
            assert!(apply_in(&drifted, &tree, "").starts_with("baseline:"));
        }

        #[test]
        fn an_image_without_an_index_snapshots_what_the_freeze_and_verifier_stage() {
            let root = tempfile::tempdir().unwrap();
            let agent = provisioned(root.path(), "agent");
            // A tracked file the ignore rules match, then no index at all: the
            // freeze and the verifier stage from an empty index, so the
            // baseline must too.
            write(&agent, "keep.log", b"kept\n");
            git(&agent, &["add", "-f", "keep.log"]);
            fixture_commit(&agent, "keep");
            std::fs::remove_file(agent.join(".git/index")).unwrap();
            let (_, tree) = baseline(&agent);
            assert_eq!(freeze_in(&agent, &tree), "", "a no-op freezes nothing");
        }

        #[test]
        fn a_freeze_without_its_baseline_objects_fails() {
            let root = tempfile::tempdir().unwrap();
            let agent = provisioned(root.path(), "agent");
            let (_, tree) = baseline(&agent);
            std::fs::remove_dir_all(agent.join(".git/aiperf-baseline")).unwrap();
            let freeze_directory = root.path().join("freeze-gone");
            let (code, _) = sh(
                &agent,
                &freeze_script(&tree, freeze_directory.to_str().unwrap()),
            );
            assert_ne!(
                code, 0,
                "the baseline tree is unreadable, so the freeze fails"
            );
        }
    }

    #[test]
    fn oracle_solve_preserves_valid_shebangs_and_covers_enoexec() {
        // Behavior, not spelling: ENOEXEC fallback, a live non-bash shebang,
        // shebang options, and the POSIX fallback arm.
        let run = |script_body: &str| {
            // Plain, shell-safe paths only (the command's path contract).
            let dir = tempfile::Builder::new()
                .prefix("aiperf-oracle-test-")
                .tempdir_in("/tmp")
                .unwrap();
            let script = dir.path().join("solve.sh");
            std::fs::write(&script, script_body).unwrap();
            // The oracle installs solve.sh executable; execve needs +x to
            // reach a valid shebang or fail ENOEXEC (not EACCES).
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
            let log = dir.path().join("oracle.log");
            let command = oracle_solve_command(script.to_str().unwrap(), log.to_str().unwrap());
            let status = std::process::Command::new("/bin/sh")
                .arg("-c")
                .arg(&command)
                .status()
                .unwrap();
            (
                status.code().unwrap(),
                std::fs::read_to_string(&log).unwrap(),
            )
        };
        // Canary on line 1 kills the line-2 shebang (ENOEXEC); bash covers it.
        let (code, log) = run("# canary\n#!/bin/bash\nset -euo pipefail\necho patched\n");
        assert_eq!((code, log.trim()), (0, "patched"), "ENOEXEC bash fallback");
        // A valid non-bash shebang must stay in charge (`#!/bin/cat` prints
        // the script; a forced Bash interpretation would fail the line).
        let (code, log) = run("#!/bin/cat\nshebang-honored\n");
        assert_eq!(code, 0, "valid shebang honored");
        assert!(
            log.starts_with("#!/bin/cat"),
            "cat printed the script itself: {log}"
        );
        // Shebang options survive too: -e must stop at the failing command.
        let (code, log) = run("#!/bin/bash -e\nfalse\necho continued\n");
        assert_ne!(code, 0, "shebang -e option preserved");
        assert!(log.trim().is_empty(), "execution stopped at `false`");
        // The sh-only fallback arm stays a plain POSIX path exec.
        let command = oracle_solve_command("/solution/solve.sh", "/tmp/aiperf-oracle.log");
        assert!(command.contains(
            "else DEBIAN_FRONTEND=noninteractive /solution/solve.sh > /tmp/aiperf-oracle.log 2>&1"
        ));
        assert!(command.ends_with("; fi"));
    }
}
