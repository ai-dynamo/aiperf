// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared authored multi-step program composition inside one trial.
//!
//! The composition runs the full ordered program only: recovery
//! admission (verify-only, verify-from-seal, fail) is decided at the owning
//! suite seam before this is called, and no mid-program resume authority
//! exists. The whole program's strategy and executability are validated
//! before the first step's effects.
//!
//! [`LifecycleStepDriver`] is the real driver binding: the initial step runs
//! via the original Agent-stage kernel's private continuation, each successor
//! via `VerifiedSharedStep::run_successor`
//! (its caller publish hook persists the completed predecessor's records
//! before preparation), grading via `FrozenTrial::verify_shared_step`, and
//! finalization via `VerifiedSharedStep::close` /
//! `FrozenTrial::close_unverified`. The driver holds every carrier between
//! calls and settles a held carrier through the original owner on every exit
//! path; nothing is reconstructed from records. Receiver-anchored async
//! callbacks come from the caller's [`StepDriveFactory`]. Actual admitted
//! authority and original bindings select live state, declared artifacts or
//! qualified per-window baseline reconstruction. Final independent grading
//! preserves original Agent-close/publication/cancellation ordering. Explicit
//! disabled selection retains a clean-disabled
//! carrier without manufacturing a grade or admitting unused verifier authority.
//! Suite wiring, durable capture publication and provider proof remain separate
//! admission gates, not consequences of these lower carriers' existence.
//!
//! Each step journals its original seal after its freeze and before its
//! verification, and its closure — carrying the real durable witness
//! reference returned by the publisher, never a constructed path — before
//! the next step's effects begin. The parent reward is the canonical
//! strategy selection over the retained per-step rewards, present or absent,
//! never a fabricated zero. No step resets an applicable outer deadline or
//! adds an implicit total cap. Explicit Fresh comparison reconstructs actual
//! per-window Git state; it is not Harbor Shared equivalence or provider proof.
//! This module admits nothing by itself: program admission stays gated at
//! the suite/binder seam on the composition's proofs, including the pinned
//! Harbor parity gates.

use std::collections::VecDeque;
use std::rc::Rc;

use crate::model::core::verification::VerificationAuthority;
#[cfg(test)]
use crate::model::wire::artifact_capture::ArtifactCaptureSeal;
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::fresh_replay::StepInputSeal;
use crate::model::wire::plan::{BenchmarkExecutionPlan, BenchmarkStepPlan};
use crate::model::wire::step::identity::{
    StepClosure, StepClosureRecord, StepClosureSink, StepKey, StepPublicationError, StepSealRecord,
};
use crate::model::wire::trial::identity::RunRelativePath;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::record::StageFailure;
use crate::model::wire::trial::record::VerifyRecord;
use crate::model::wire::trial::stage::TrialStage;
use crate::model::wire::verifier::{RewardDocument, VerifierMode};
use aiperf_core::digest::artifact_digest::ArtifactDigest;

use crate::runs::trial::{
    AgentPhaseOutcome, AgentStage, BoundHarborTask, DisabledCleanStep, ExternalDriverRequest,
    FrozenTrial, ProviderEnvironmentOverride, TrialPlan, TrialRecord, TrialServices,
    VerifiedSharedStep, run_agent_stage_pending, run_verify_stage,
};

/// Drives one authored step program's steps over the real async trial
/// lifecycle. The implementation holds every runtime carrier (frozen
/// trial, graded Shared step, window owner) internally between calls and
/// settles any held carrier through the original owner on demand; the
/// composition never reconstructs custody from records.
#[async_trait::async_trait(?Send)]
pub trait StepProgramDriver {
    /// Validates the whole program against the bound source before any step
    /// effects: binding coverage, original-plan ordinal order, the
    /// succession chain within the same retained import and member, and that
    /// the supplied plan IS the retained import's admitted live projection
    /// (including authorized overlays). The default admits; the production
    /// driver implements the full check. Runtime identity is additionally
    /// enforced per step by the lifecycle's own admission guards
    /// (`is_bound_to` / `is_followed_by`).
    fn admit_program(&self, plan: &BenchmarkExecutionPlan) -> Result<(), EvalExecutionError> {
        let _ = plan;
        Ok(())
    }

    /// Runs one step's Provision → Agent → Freeze over its admitted window:
    /// the initial step via the original Agent-stage kernel, a successor via
    /// `VerifiedSharedStep::run_successor` with the caller's publication
    /// hook persisting the completed predecessor's records first. Returns
    /// the step's retained record with its disposition; a stage failure
    /// surfaces as the record's `VerifyRecord::Failed`, never as a thrown
    /// driver error.
    async fn freeze_step(&mut self, step: &BenchmarkStepPlan) -> StepFreeze;

    /// Grades by actual admitted authority and original binding after the whole
    /// input seal is acknowledged. The key is the executor's original key, never
    /// an expected identity reconstructed from a descriptor. Ordinary verifier
    /// failure closes custody through the original owner and stays on the record.
    async fn verify_step(
        &mut self,
        step: &BenchmarkStepPlan,
        key: &StepKey,
        seal: &StepInputSeal,
    ) -> StepVerificationOutcome;

    /// Closes the last executed step's retained custody through the original
    /// cleanup owner (`VerifiedSharedStep::close`) after its closure is durable,
    /// including an authored reward-gate stop, retaining its teardown facts.
    async fn close_final_step(&mut self) -> TrialRecord;

    /// Settles a still-held carrier through the original cleanup owner after
    /// an early exit (a publication or freeze-port failure), returning the
    /// retained record with its teardown facts. Cleanup uncertainty rides
    /// the record, never a silent drop.
    async fn settle_uncontinued_step(&mut self) -> TrialRecord;
}

/// One step's retained post-freeze disposition from the real lifecycle.
pub enum StepFreeze {
    /// The step froze; verification remains.
    Frozen(TrialRecord),
    /// The step ended before verification: a provision/freeze failure the
    /// record retains, or a stop that needs no verification. Never treat a
    /// terminal record as a frozen one.
    Terminal(TrialRecord),
}

/// One step's retained verification outcome, produced by the real lifecycle
/// carrier — never reconstructed from a serialized record.
pub struct StepVerificationOutcome {
    /// The step's retained record (diagnostics and evidence only).
    pub record: TrialRecord,
    /// Whether the implementation still holds the original graded live
    /// custody a successor step may be admitted from. The composition only
    /// continues the program when this is true; the authority itself never
    /// leaves the driver.
    pub successor_admissible: bool,
    /// The original lifecycle produced a clean explicitly Disabled boundary.
    /// This skips reward gates, never inferred from an absent verifier reward.
    pub is_clean_disabled: bool,
}

/// Persists one frozen step's original capture under held trial custody
/// and returns its real seal.
#[async_trait::async_trait(?Send)]
pub trait StepArtifactFreeze {
    /// Persists the frozen step's capture, returning the original seal.
    async fn freeze_step_artifacts(
        &mut self,
        step: &StepKey,
        record: &TrialRecord,
    ) -> Result<StepInputSeal, EvalExecutionError>;
}

/// Publishes one step's original verification witness beneath the held
/// generation custody, returning the real durable run-relative reference.
#[async_trait::async_trait(?Send)]
pub trait StepVerificationPublisher {
    /// Persists the step's verification witness durably; the returned
    /// reference is the only evidence the step's closure may name.
    async fn publish_witness(
        &mut self,
        step: &StepKey,
        record: &TrialRecord,
    ) -> Result<RunRelativePath, StepPublicationError>;
}

/// A step program stop, carrying the exact step identity, lifecycle stage
/// and the settled retained record when the stop is scoped to one step.
#[derive(Debug)]
pub enum StepProgramError {
    /// The identified step failed at the named lifecycle stage on the
    /// fail-closed channel; the sequence stops and no later step runs.
    Step {
        /// The step whose failure stopped the program.
        step: Box<StepKey>,
        /// The lifecycle stage that failed.
        stage: TrialStage,
        /// The content-free failure reason from the retained record.
        reason: String,
        /// The retained record with its diagnostics and teardown facts.
        record: Box<TrialRecord>,
    },
    /// The identified step's seal, witness or closure did not become
    /// durable; the held carrier was settled through the original owner
    /// before this error was produced.
    Publication {
        /// The step whose record never became durable.
        step: Box<StepKey>,
        /// The publication failure.
        error: StepPublicationError,
        /// The settled carrier's retained record.
        record: Box<TrialRecord>,
    },
    /// The program's strategy or executability refused before any step
    /// effects, or the completed program's reward selection refused.
    Selection(EvalExecutionError),
}

impl std::fmt::Display for StepProgramError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Step {
                step,
                stage,
                reason,
                ..
            } => write!(
                formatter,
                "benchmark step {} ordinal {} failed at {}: {reason}",
                step.attempt,
                step.ordinal,
                stage.label()
            ),
            Self::Publication { step, error, .. } => write!(
                formatter,
                "step {} ordinal {} record not durable: {error}",
                step.attempt, step.ordinal
            ),
            Self::Selection(error) => {
                write!(formatter, "benchmark reward selection refused: {error}")
            }
        }
    }
}

impl std::error::Error for StepProgramError {}

/// The retained outcome of one authored step program inside one trial.
#[derive(Debug)]
pub struct StepProgramOutcome {
    /// Every executed step's retained record in authored order: the
    /// attempted prefix only, never placeholders for unexecuted steps.
    pub steps: Vec<TrialRecord>,
    /// The selected program reward, present or absent (never a fabricated
    /// zero); a retained prefix does not imply success, comparability or
    /// eligibility.
    pub reward: Option<RewardDocument>,
    /// The recorded selected verifier identity.
    pub verifier: ArtifactDigest,
}

/// Executes every authored step of one trial in authored order, sealing
/// and closing each step durably before the next step's effects begin.
///
/// `plan_digest` is the owning journal generation's immutable plan digest
/// and `verifier` the selected verifier identity recorded per step. The
/// caller admits the trial (recovery decisions stay at the suite seam) and
/// implements the driver, freeze, publisher and sink ports over its held
/// custody. An ordinary agent failure retained by the lifecycle never stops
/// the program by itself; following the pinned Harbor oracle (c3cc0d2e), the
/// program stops when a step closes without a verifier result after a
/// retained failure, and the lifecycle's custody rules make an ungraded step
/// non-continuable today. Hard stage failures
/// and non-durable publications stop fail-closed with the exact step
/// identity, and every such exit settles the held carrier through the
/// original owner first.
#[allow(clippy::too_many_arguments)]
pub async fn execute_step_program(
    plan: &BenchmarkExecutionPlan,
    trial: &TrialKey,
    plan_digest: &str,
    verifier: ArtifactDigest,
    driver: &mut dyn StepProgramDriver,
    freeze: &mut dyn StepArtifactFreeze,
    publisher: &mut dyn StepVerificationPublisher,
    sink: &mut dyn StepClosureSink,
) -> Result<StepProgramOutcome, StepProgramError> {
    // Validate the whole program before the first step's effects.
    let strategy = plan
        .multi_step_reward_strategy()
        .ok_or(EvalExecutionError::InvalidRecipe(
            "multi-step reward strategy",
        ))
        .map_err(StepProgramError::Selection)?;
    if !plan.has_explicit_steps || plan.steps().is_empty() {
        return Err(StepProgramError::Selection(
            EvalExecutionError::InvalidRecipe("benchmark steps"),
        ));
    }
    driver
        .admit_program(plan)
        .map_err(StepProgramError::Selection)?;

    let mut records = Vec::with_capacity(plan.steps().len());
    let mut rewards: Vec<Option<RewardDocument>> = Vec::with_capacity(plan.steps().len());
    for (ordinal, step) in plan.steps().iter().enumerate() {
        let ordinal = ordinal as u32;
        let key = StepKey {
            attempt: trial.clone(),
            plan_digest: plan_digest.to_owned(),
            ordinal,
        };

        let frozen = match driver.freeze_step(step).await {
            StepFreeze::Frozen(record) => record,
            StepFreeze::Terminal(record) => {
                if let VerifyRecord::Failed(failure) = &record.verification {
                    return Err(StepProgramError::Step {
                        step: Box::new(key),
                        stage: failure.stage,
                        reason: failure.reason.clone(),
                        record: Box::new(record),
                    });
                }
                // A terminal stop that needs no verification is not a
                // failure: the original record is retained as the step's
                // outcome and the program closes with the prefix; nothing
                // was frozen, so nothing is sealed, witnessed or closed
                // (recovery reads the absence).
                rewards.push(None);
                records.push(record);
                break;
            }
        };
        let input_seal = match freeze.freeze_step_artifacts(&key, &frozen).await {
            Ok(seal) => seal,
            Err(error) => {
                let record = driver.settle_uncontinued_step().await;
                return Err(StepProgramError::Step {
                    step: Box::new(key),
                    stage: TrialStage::Freeze,
                    reason: error.to_string(),
                    record: Box::new(record),
                });
            }
        };
        if let Err(error) = sink
            .publish_seal(StepSealRecord::new(
                key.clone(),
                step.name().to_owned(),
                input_seal.clone(),
                verifier.clone(),
            ))
            .await
        {
            let record = driver.settle_uncontinued_step().await;
            return Err(StepProgramError::Publication {
                step: Box::new(key),
                error,
                record: Box::new(record),
            });
        }

        let outcome = driver.verify_step(step, &key, &input_seal).await;
        // Typed disposition from the original carrier's retained record
        // (never a generic all-failures-are-ordinary collapse): a lifecycle
        // stage failure is hard and stops the program fail-closed with the
        // step identity — custody is already closed by the carrier owner and
        // no witness or closure is journaled, so recovery reads the seal
        // without a closure.
        if let VerifyRecord::Failed(failure) = &outcome.record.verification {
            return Err(StepProgramError::Step {
                step: Box::new(key),
                stage: failure.stage,
                reason: failure.reason.clone(),
                record: Box::new(outcome.record),
            });
        }
        let verified_metrics = match &outcome.record.verification {
            VerifyRecord::Verified { metrics, .. } => Some(metrics.clone()),
            // Ordinary verifier failures (authored no-reward, absent or
            // invalid reward) and unverified stops record no verifier result:
            // absent, never a fabricated zero (pinned Harbor c3cc0d2e raises
            // on invalid or missing reward files and retains the exception
            // with no result).
            _ => None,
        };
        let reward = match verified_metrics {
            Some(metrics) => match RewardDocument::new(metrics) {
                Ok(document) => Some(document),
                // The retained metrics were validated when parsed; a failure
                // here is a contract violation — settle the held graded
                // carrier before returning.
                Err(error) => {
                    let record = driver.settle_uncontinued_step().await;
                    return Err(StepProgramError::Step {
                        step: Box::new(key),
                        stage: TrialStage::Verify,
                        reason: error.to_string(),
                        record: Box::new(record),
                    });
                }
            },
            None => None,
        };

        let witness = match publisher.publish_witness(&key, &outcome.record).await {
            Ok(path) => path,
            Err(error) => {
                let record = driver.settle_uncontinued_step().await;
                return Err(StepProgramError::Publication {
                    step: Box::new(key),
                    error,
                    record: Box::new(record),
                });
            }
        };
        if let Err(error) = sink
            .publish_closure(StepClosureRecord::new(
                key.clone(),
                witness,
                reward
                    .as_ref()
                    .and_then(|reward| reward.metrics.get("reward").copied()),
                StepClosure::Closed {},
            ))
            .await
        {
            let record = driver.settle_uncontinued_step().await;
            return Err(StepProgramError::Publication {
                step: Box::new(key),
                error,
                record: Box::new(record),
            });
        }

        // An authored threshold stop is a settled prefix, not a failure.
        // Check only after the original witness's closure is durable, then
        // close that same graded carrier rather than admitting a successor.
        // Harbor does not apply thresholds when verification is explicitly
        // disabled. Missing/invalid/no reward on an enabled route still gates.
        let is_gated = !outcome.is_clean_disabled
            && step
                .min_reward()
                .and_then(|gate| gate.failure(reward.as_ref().map(|reward| &reward.metrics)))
                .is_some();
        let admissible = outcome.successor_admissible;
        rewards.push(reward);
        let is_final = ordinal as usize + 1 == plan.steps().len();
        if is_final || is_gated {
            records.push(driver.close_final_step().await);
        } else {
            records.push(outcome.record);
        }
        if is_gated || (!admissible && !is_final) {
            break;
        }
    }

    let reward = strategy
        .select(&rewards.iter().map(Option::as_ref).collect::<Vec<_>>())
        .map_err(StepProgramError::Selection)?;
    Ok(StepProgramOutcome {
        steps: records,
        reward,
        verifier,
    })
}

/// Carrier custody held by [`LifecycleStepDriver`] between step calls.
enum DriverCarrier {
    /// Frozen, awaiting its grading.
    Frozen(Box<FrozenTrial>),
    /// Graded and retained for successor admission or the final close.
    Graded(VerifiedSharedStep),
    /// Closed cleanly with verification explicitly disabled, retained for
    /// successor admission or the final close.
    Disabled(DisabledCleanStep),
}

/// The step's explicit verification enablement selection (run
/// configuration), orthogonal to the authored verification mode and to
/// `task.verifier.is_none()` (which selects Shared): a disabled selection
/// mints no grade and skips every verifier staging, provider, open and
/// command effect while the agent's normal security admission and the
/// declared-artifact freeze still run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepVerificationSelection {
    /// The step's verifier runs as authored.
    Enabled,
    /// Verification is explicitly disabled for this step.
    Disabled,
}

/// Work admitted before the original window's activation. This selection grants
/// no Harness, source, runtime or solution authority to the application callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepWorkKind {
    /// Run the application's genuine Agent callback.
    Agent,
    /// Stage the selected private solution under the original Harness owner,
    /// then execute its genuine terminal privately after activation.
    ReferenceSolution,
}

/// Worker-local callbacks consumed sequentially by the original lifecycle.
/// Each future borrows this receiver only for its call, so preparation, running
/// and finishing can share borrowed session state on stable Rust without
/// simultaneously lending four mutable callbacks or imposing `Send`.
#[allow(async_fn_in_trait, clippy::too_many_arguments)]
pub trait StepDriveFactory {
    /// The agent-phase state built during successor preparation.
    type Agent;

    /// The actual work envelope, selected before provisioning or activation.
    fn work_kind(&mut self, _step: &BenchmarkStepPlan) -> StepWorkKind {
        StepWorkKind::Agent
    }

    /// The step's effective trial plan, including authorized overlays.
    fn step_plan(&mut self, step: &BenchmarkStepPlan) -> TrialPlan;

    /// The step's explicit verification enablement selection.
    fn verification_selection(&mut self, step: &BenchmarkStepPlan) -> StepVerificationSelection;

    /// Opens the selected step's original capture directory from held custody.
    /// The initial Agent resource journal borrows it before any initial effects;
    /// Separate verification later borrows its own selected step directory.
    /// This must walk the original trial descriptor, never reopen its path.
    fn step_custody(&mut self, step: &BenchmarkStepPlan) -> Result<std::fs::File, StageFailure>;

    /// Runs the initial step inside the original Agent-stage envelope. The final
    /// argument is its original activated runtime for trusted Agent commands.
    async fn run_initial(
        &mut self,
        step: &BenchmarkStepPlan,
        dispatcher: Rc<dyn aiperf_workloads::agent::api::tool::ToolDispatcher>,
        wall: Option<u64>,
        deadline: Option<aiperf_core::clock::ClockDeadline>,
        instruction: Option<String>,
        terminal: Option<crate::execution::task_runtime::PreparedExternalDriverCommand>,
        runtime: Rc<crate::execution::task_runtime::TaskRuntime>,
    ) -> AgentPhaseOutcome;

    /// Finalizes the retained initial application session on every initial stage
    /// return, including terminal paths without quiescence. Archive authority must
    /// still come from the actual earlier quiesced callback, never a terminal DTO.
    async fn finish_initial(
        &mut self,
        step: &BenchmarkStepPlan,
        stage: &mut AgentStage,
    ) -> Result<(), StageFailure>;

    /// Publishes the completed predecessor before any successor preparation.
    async fn publish_completed(
        &mut self,
        step: &BenchmarkStepPlan,
        record: &TrialRecord,
        original: &crate::execution::task::harbor::OriginalHarborStep,
        identity: &crate::runs::trial::OwnedTaskIdentity,
    ) -> Result<(), StageFailure>;

    /// Prepares the successor with its fresh persistence scope.
    async fn prepare_agent(
        &mut self,
        step: &BenchmarkStepPlan,
        scope: aiperf_core::model::exchange::redact::PersistenceSecrets,
    ) -> Result<
        (
            Self::Agent,
            Option<ProviderEnvironmentOverride>,
            aiperf_workloads::agent::api::cancel::CancelLatch,
            Option<ExternalDriverRequest>,
        ),
        StageFailure,
    >;

    /// Runs the prepared successor inside the original Agent-stage envelope,
    /// using that window's original activated runtime for trusted Agent commands.
    async fn run_agent(
        &mut self,
        step: &BenchmarkStepPlan,
        agent: &mut Self::Agent,
        dispatcher: Rc<dyn aiperf_workloads::agent::api::tool::ToolDispatcher>,
        wall: Option<u64>,
        deadline: Option<aiperf_core::clock::ClockDeadline>,
        instruction: Option<String>,
        terminal: Option<crate::execution::task_runtime::PreparedExternalDriverCommand>,
        runtime: Rc<crate::execution::task_runtime::TaskRuntime>,
    ) -> AgentPhaseOutcome;

    /// Retires the prepared session, not the original physical capture namespace.
    async fn finish_agent(
        &mut self,
        step: &BenchmarkStepPlan,
        agent: Self::Agent,
        stage: &mut AgentStage,
    ) -> Result<(), StageFailure>;

    /// Checks original Agent capture after proven quiescence and before declared
    /// collection or freeze. `agent` borrows the original prepared successor; the
    /// initial session stays factory-owned. The view cannot yield runtime authority.
    async fn capture_quiesced(
        &mut self,
        step: &BenchmarkStepPlan,
        agent: Option<&mut Self::Agent>,
        capture: crate::runs::trial::QuiescedAgentCapture<'_>,
    ) -> Result<(), StageFailure>;

    /// Checks the original capture phase after the durable freeze seal and before
    /// verifier effects. `selection` is retained original admission, not a new
    /// selection. Disabled steps still check Agent capture but must not install
    /// unused verifier policy. Typed phase observations stay with their owner;
    /// failure stops verification and explicitly closes original custody.
    async fn prepare_verification(
        &mut self,
        step: &BenchmarkStepPlan,
        selection: StepVerificationSelection,
        record: &TrialRecord,
    ) -> Result<(), StageFailure>;

    /// Publishes the final Separate step's original Agent-close receipt.
    async fn agent_closed(
        &mut self,
        step: &BenchmarkStepPlan,
        closed: crate::runs::trial::ClosedAgentForFreshVerify<'_>,
    ) -> Result<(), crate::runs::trial::FreshVerifyPublicationError>;
}

/// The production step-program driver over the real trial lifecycle
/// carriers. The admission wiring constructs it with the trial's bound
/// step sequence (one original binding per authored step, in ordinal order),
/// the trial services, and the per-step closure factory. The initial step
/// runs the original Agent-stage kernel's private continuation; each successor via
/// `VerifiedSharedStep::run_successor`; grading via
/// `FrozenTrial::verify_shared_step`; finalization and early-exit
/// settlement via `VerifiedSharedStep::close` /
/// `FrozenTrial::close_unverified`, so every exit settles the held carrier
/// through the original owner.
pub struct LifecycleStepDriver<'a, F: StepDriveFactory> {
    svc: &'a TrialServices<'a>,
    cancellation: Option<&'a aiperf_workloads::agent::api::cancel::CancelLatch>,
    external: Option<ExternalDriverRequest>,
    bindings: VecDeque<BoundHarborTask>,
    current: Option<BoundHarborTask>,
    carrier: Option<DriverCarrier>,
    /// The most recently settled terminal record, retained so an early exit
    /// after the carrier closed still returns the real record (never a
    /// synthesized failure).
    settled: Option<TrialRecord>,
    factory: F,
}

impl<'a, F: StepDriveFactory> LifecycleStepDriver<'a, F> {
    /// A driver over the trial's bound step sequence and services.
    pub fn new(
        svc: &'a TrialServices<'a>,
        cancellation: Option<&'a aiperf_workloads::agent::api::cancel::CancelLatch>,
        external: Option<ExternalDriverRequest>,
        bindings: VecDeque<BoundHarborTask>,
        factory: F,
    ) -> Self {
        Self {
            svc,
            cancellation,
            external,
            bindings,
            current: None,
            carrier: None,
            settled: None,
            factory,
        }
    }

    async fn missing_binding_failure(&mut self) -> TrialRecord {
        // Binding coverage is preflighted by `admit_program`; if it still
        // fails here, settle any held carrier through the original owner
        // before reporting so no custody is dropped.
        let mut record = TrialRecord::failed(
            TrialStage::Provision,
            "no original step binding for the admitted step",
        );
        if self.carrier.is_some() {
            let settled = self.settle_held(TrialStage::Teardown, "unreachable").await;
            record.teardown_errors.extend(settled.teardown_errors);
            record
                .secondary_stage_failures
                .extend(settled.secondary_stage_failures);
        }
        record
    }

    async fn settle_held(&mut self, stage: TrialStage, empty_reason: &str) -> TrialRecord {
        match self.carrier.take() {
            Some(DriverCarrier::Graded(verified)) => {
                let record = verified.close().await;
                self.settled = Some(record.clone());
                record
            }
            Some(DriverCarrier::Disabled(disabled)) => {
                let record = disabled.close().await;
                self.settled = Some(record.clone());
                record
            }
            Some(DriverCarrier::Frozen(frozen)) => {
                let record = frozen.close_unverified().await;
                self.settled = Some(record.clone());
                record
            }
            // No live carrier: return the real settled terminal record when
            // one exists — never a synthesized no-custody failure.
            None => match self.settled.take() {
                Some(record) => record,
                None => TrialRecord::failed(stage, empty_reason),
            },
        }
    }
}

/// Checks the original dense chain before projecting its full live plan once.
pub(super) fn admit_program_bindings(
    bindings: &VecDeque<BoundHarborTask>,
    plan: &BenchmarkExecutionPlan,
    original_plan: impl FnOnce(&BoundHarborTask) -> Option<BenchmarkExecutionPlan>,
) -> Result<(), EvalExecutionError> {
    if bindings.len() != plan.steps().len() {
        return Err(EvalExecutionError::InvalidRecipe("step binding coverage"));
    }
    // Bind the actual plan, not names or counts alone: each binding must
    // carry its original-plan ordinal position and the chain must follow
    // within the same retained import and member.
    let mut previous: Option<&BoundHarborTask> = None;
    for (ordinal, binding) in bindings.iter().enumerate() {
        let original = binding.original_step();
        if original.ordinal() != ordinal {
            return Err(EvalExecutionError::InvalidRecipe(
                "step binding ordinal order",
            ));
        }
        if let Some(previous) = previous
            && !previous.original_step().is_followed_by(binding)
        {
            return Err(EvalExecutionError::InvalidRecipe("step binding sequence"));
        }
        previous = Some(binding);
    }

    // The complete chain above proves every binding shares the same original
    // import/member. Project and compare its full live plan once, not once per
    // ordinal; each projection clones the entire authored program.
    match bindings.front().and_then(original_plan) {
        Some(admitted) if &admitted == plan => Ok(()),
        _ => Err(EvalExecutionError::InvalidRecipe(
            "step binding plan identity",
        )),
    }
}

#[async_trait::async_trait(?Send)]
impl<F: StepDriveFactory> StepProgramDriver for LifecycleStepDriver<'_, F> {
    fn admit_program(&self, plan: &BenchmarkExecutionPlan) -> Result<(), EvalExecutionError> {
        admit_program_bindings(&self.bindings, plan, |binding| {
            binding
                .imported()
                .and_then(|imported| imported.package.live_execution_plan().ok())
        })
    }

    async fn freeze_step(&mut self, step: &BenchmarkStepPlan) -> StepFreeze {
        let Some(binding) = self.bindings.pop_front() else {
            return StepFreeze::Terminal(self.missing_binding_failure().await);
        };
        match self.carrier.take() {
            None => {
                let pending = match self.factory.step_custody(step) {
                    Err(failure) => {
                        let mut record = TrialRecord::failed(failure.stage, failure.reason.clone());
                        record.verification = VerifyRecord::Failed(failure);
                        crate::runs::trial::PendingAgentStage::Terminal(Box::new(record))
                    }
                    Ok(custody) => {
                        let plan = self.factory.step_plan(step);
                        let verification = self.factory.verification_selection(step);
                        let work = self.factory.work_kind(step);
                        run_agent_stage_pending(
                            &binding,
                            plan,
                            self.svc,
                            Some(&custody),
                            self.cancellation,
                            self.external.take(),
                            work,
                            async |dispatcher, wall, deadline, instruction, terminal, runtime| {
                                self.factory
                                    .run_initial(
                                        step,
                                        dispatcher,
                                        wall,
                                        deadline,
                                        instruction,
                                        terminal,
                                        runtime,
                                    )
                                    .await
                            },
                            verification,
                            true,
                        )
                        .await
                    }
                };
                let mut stage = pending
                    .capture_and_finish(
                        &binding,
                        self.svc,
                        self.cancellation,
                        &mut self.factory,
                        async |factory, capture| {
                            factory.capture_quiesced(step, None, capture).await
                        },
                    )
                    .await;
                let was_cancelled = self
                    .cancellation
                    .is_some_and(|latch| latch.source().is_some());
                let failure = self.factory.finish_initial(step, &mut stage).await.err();
                if failure.is_some()
                    || self
                        .cancellation
                        .is_some_and(|latch| latch.source().is_some())
                {
                    let mut record = match stage {
                        AgentStage::Terminal(record) => record,
                        AgentStage::Frozen(frozen) => Box::new(frozen.close_unverified().await),
                    };
                    if let Some(failure) = failure {
                        if was_cancelled {
                            crate::runs::trial::AgentCompletion::CloseTerminal
                                .retain_cleanup_failure(&mut record, failure);
                        } else {
                            record.retain_later_failure(failure);
                        }
                    } else if !matches!(record.verification, VerifyRecord::Failed(_)) {
                        record.verification = VerifyRecord::NotRun {};
                    }
                    stage = AgentStage::Terminal(record);
                }
                self.current = Some(binding);
                match stage {
                    AgentStage::Terminal(record) => {
                        self.settled = Some((*record).clone());
                        StepFreeze::Terminal(*record)
                    }
                    AgentStage::Frozen(frozen) => {
                        let record = frozen.record().clone();
                        self.carrier = Some(DriverCarrier::Frozen(frozen));
                        StepFreeze::Frozen(record)
                    }
                }
            }
            Some(DriverCarrier::Disabled(disabled)) => {
                let outcome = disabled
                    .run_successor(
                        &binding,
                        self.factory.step_plan(step),
                        self.factory.verification_selection(step),
                        self.svc,
                        self.cancellation,
                        step,
                        &mut self.factory,
                    )
                    .await;
                self.current = Some(binding);
                match outcome.successor {
                    Ok(AgentStage::Frozen(frozen)) => {
                        let record = frozen.record().clone();
                        self.carrier = Some(DriverCarrier::Frozen(frozen));
                        StepFreeze::Frozen(record)
                    }
                    Ok(AgentStage::Terminal(record)) => StepFreeze::Terminal(*record),
                    Err(record) => StepFreeze::Terminal(*record),
                }
            }
            Some(DriverCarrier::Graded(graded)) => {
                let outcome = graded
                    .run_successor(
                        &binding,
                        self.factory.step_plan(step),
                        self.factory.verification_selection(step),
                        self.svc,
                        self.cancellation,
                        step,
                        &mut self.factory,
                    )
                    .await;
                self.current = Some(binding);
                match outcome.successor {
                    Ok(AgentStage::Frozen(frozen)) => {
                        let record = frozen.record().clone();
                        self.carrier = Some(DriverCarrier::Frozen(frozen));
                        StepFreeze::Frozen(record)
                    }
                    Ok(AgentStage::Terminal(record)) => StepFreeze::Terminal(*record),
                    Err(record) => StepFreeze::Terminal(*record),
                }
            }
            Some(DriverCarrier::Frozen(frozen)) => {
                // Program contract violation: a frozen step was never
                // verified. Settle its custody through the original owner.
                let mut record = frozen.close_unverified().await;
                record.verification = VerifyRecord::Failed(StageFailure {
                    stage: TrialStage::Verify,
                    reason: "successor driven before the step's verification".to_owned(),
                    admission: None,
                });
                StepFreeze::Terminal(record)
            }
        }
    }

    async fn verify_step(
        &mut self,
        step: &BenchmarkStepPlan,
        key: &StepKey,
        seal: &StepInputSeal,
    ) -> StepVerificationOutcome {
        let mut frozen = match self.carrier.take() {
            Some(DriverCarrier::Frozen(frozen)) => frozen,
            // A graded carrier was already verified: close it through the
            // original owner rather than dropping the custody.
            Some(DriverCarrier::Graded(verified)) => {
                let mut record = verified.close().await;
                self.settled = Some(record.clone());
                record.verification = VerifyRecord::Failed(StageFailure {
                    stage: TrialStage::Verify,
                    reason: "step verified twice".to_owned(),
                    admission: None,
                });
                return StepVerificationOutcome {
                    is_clean_disabled: false,
                    record,
                    successor_admissible: false,
                };
            }
            Some(DriverCarrier::Disabled(disabled)) => {
                let mut record = disabled.close().await;
                self.settled = Some(record.clone());
                record.verification = VerifyRecord::Failed(StageFailure {
                    stage: TrialStage::Verify,
                    reason: "step verified twice".to_owned(),
                    admission: None,
                });
                return StepVerificationOutcome {
                    is_clean_disabled: false,
                    record,
                    successor_admissible: false,
                };
            }
            None => {
                return StepVerificationOutcome {
                    is_clean_disabled: false,
                    record: TrialRecord::failed(
                        TrialStage::Verify,
                        "no frozen step custody to verify",
                    ),
                    successor_admissible: false,
                };
            }
        };
        if self
            .cancellation
            .is_some_and(|latch| latch.source().is_some())
        {
            let record = frozen.close_unverified().await;
            self.settled = Some(record.clone());
            return StepVerificationOutcome {
                is_clean_disabled: false,
                record,
                successor_admissible: false,
            };
        }
        let Some(task) = self.current.as_ref() else {
            let mut record = frozen.close_unverified().await;
            record.verification = VerifyRecord::Failed(StageFailure {
                stage: TrialStage::Verify,
                reason: "step binding unavailable for verification".to_owned(),
                admission: None,
            });
            return StepVerificationOutcome {
                is_clean_disabled: false,
                record,
                successor_admissible: false,
            };
        };
        if task.original_step().ordinal() != key.ordinal as usize {
            let mut record = frozen.close_unverified().await;
            record.verification = VerifyRecord::Failed(StageFailure {
                stage: TrialStage::Verify,
                reason: "original verification key and source step differ".into(),
                admission: None,
            });
            return StepVerificationOutcome {
                is_clean_disabled: false,
                record,
                successor_admissible: false,
            };
        }
        let selection = frozen.resource.verification_selection;
        let authority = frozen.record().verification_authority;
        if selection == StepVerificationSelection::Enabled {
            let admitted = frozen.resource.original_step.is_bound_to(task)
                && matches!(
                    (authority, task.verifier.is_some(), step.verifier().mode()),
                    (
                        Some(VerificationAuthority::LiveEnvironment),
                        false,
                        VerifierMode::Shared
                    ) | (
                        Some(VerificationAuthority::DeclaredArtifacts),
                        true,
                        VerifierMode::Separate
                    ) | (
                        Some(VerificationAuthority::FrozenPatch),
                        false,
                        VerifierMode::Shared
                    )
                );
            let replay_selected = authority == Some(VerificationAuthority::FrozenPatch);
            if !admitted
                || replay_selected != seal.fresh_replay.is_some()
                || replay_selected != frozen.record().fresh_replay.is_some()
            {
                let mut record = frozen.close_unverified().await;
                record.verification = VerifyRecord::Failed(StageFailure {
                    stage: TrialStage::Verify,
                    reason:
                        "admitted verification authority, original binding and sealed inputs differ"
                            .into(),
                    admission: None,
                });
                self.settled = Some(record.clone());
                return StepVerificationOutcome {
                    is_clean_disabled: false,
                    record,
                    successor_admissible: false,
                };
            }
        }
        if let Err(failure) = self
            .factory
            .prepare_verification(step, selection, frozen.record())
            .await
        {
            let mut record = frozen.close_unverified().await;
            record.verification = VerifyRecord::Failed(failure);
            self.settled = Some(record.clone());
            return StepVerificationOutcome {
                is_clean_disabled: false,
                record,
                successor_admissible: false,
            };
        }
        // A shutdown during the real preparation callback cannot admit grading
        // or mint a clean-disabled successor. Settle the original frozen owner.
        if self
            .cancellation
            .is_some_and(|latch| latch.source().is_some())
        {
            let record = frozen.close_unverified().await;
            self.settled = Some(record.clone());
            return StepVerificationOutcome {
                is_clean_disabled: false,
                record,
                successor_admissible: false,
            };
        }
        // An explicit disabled selection skips every verifier effect and
        // mints the typed clean-disabled boundary over the retained custody;
        // a step whose agent stage did not complete ordinarily never mints
        // it and stops the program (pinned Harbor c3cc0d2e).
        if selection == StepVerificationSelection::Disabled {
            return match frozen.skip_disabled_step().await {
                Ok(disabled) => {
                    let record = disabled.record().clone();
                    self.carrier = Some(DriverCarrier::Disabled(disabled));
                    StepVerificationOutcome {
                        is_clean_disabled: true,
                        record,
                        successor_admissible: true,
                    }
                }
                Err(record) => {
                    let record = *record;
                    self.settled = Some(record.clone());
                    StepVerificationOutcome {
                        is_clean_disabled: false,
                        record,
                        successor_admissible: false,
                    }
                }
            };
        }
        // Actual admitted authority plus the original binding selects the kernel.
        // Final independent grading always uses original close -> durable caller
        // publication -> cancellation fence, never the retained-Agent entrance.
        let plan = self.factory.step_plan(step);
        let result = match authority {
            Some(VerificationAuthority::LiveEnvironment) => {
                frozen
                    .verify_shared_step(task, self.svc, self.cancellation)
                    .await
            }
            Some(VerificationAuthority::DeclaredArtifacts | VerificationAuthority::FrozenPatch) => {
                let directory = match self.factory.step_custody(step) {
                    Ok(directory) => directory,
                    Err(failure) => {
                        let mut record = frozen.close_unverified().await;
                        record.verification = VerifyRecord::Failed(failure);
                        self.settled = Some(record.clone());
                        return StepVerificationOutcome {
                            is_clean_disabled: false,
                            record,
                            successor_admissible: false,
                        };
                    }
                };
                if self.bindings.is_empty() {
                    let binding = if authority == Some(VerificationAuthority::FrozenPatch) {
                        frozen
                            .bind_fresh_step_inputs_at(
                                task,
                                self.svc,
                                self.cancellation,
                                key,
                                &directory,
                                seal,
                            )
                            .await
                    } else {
                        frozen
                            .bind_captured_artifacts_at(&directory, &seal.artifacts)
                            .map_err(|error| error.to_string())
                    };
                    if let Err(error) = binding {
                        let mut record = frozen.close_unverified().await;
                        record.verification = VerifyRecord::Failed(StageFailure {
                            stage: TrialStage::Verify,
                            reason: error.to_string(),
                            admission: None,
                        });
                        self.settled = Some(record.clone());
                        return StepVerificationOutcome {
                            is_clean_disabled: false,
                            record,
                            successor_admissible: false,
                        };
                    }
                    let record = run_verify_stage(
                        task,
                        plan,
                        self.svc,
                        self.cancellation,
                        *frozen,
                        async |closed| self.factory.agent_closed(step, closed).await,
                    )
                    .await;
                    self.settled = Some(record.clone());
                    return StepVerificationOutcome {
                        is_clean_disabled: false,
                        record,
                        successor_admissible: false,
                    };
                }
                if authority == Some(VerificationAuthority::FrozenPatch) {
                    frozen
                        .verify_fresh_step(
                            task,
                            self.svc,
                            self.cancellation,
                            key,
                            &directory,
                            seal,
                            plan.networks.verifier,
                        )
                        .await
                } else {
                    frozen
                        .verify_separate_step(
                            task,
                            self.svc,
                            self.cancellation,
                            &directory,
                            &seal.artifacts,
                            plan.networks.verifier,
                        )
                        .await
                }
            }
            None => {
                let mut record = frozen.close_unverified().await;
                record.verification = VerifyRecord::Failed(StageFailure {
                    stage: TrialStage::Verify,
                    reason: "original grading authority missing".into(),
                    admission: None,
                });
                Err(Box::new(record))
            }
        };
        match result {
            Ok(verified) => {
                let record = verified.record().clone();
                self.carrier = Some(DriverCarrier::Graded(verified));
                StepVerificationOutcome {
                    is_clean_disabled: false,
                    record,
                    successor_admissible: true,
                }
            }
            Err(record) => {
                let record = *record;
                self.settled = Some(record.clone());
                StepVerificationOutcome {
                    is_clean_disabled: false,
                    record,
                    successor_admissible: false,
                }
            }
        }
    }

    async fn close_final_step(&mut self) -> TrialRecord {
        self.settle_held(TrialStage::Teardown, "no retained step custody to close")
            .await
    }

    async fn settle_uncontinued_step(&mut self) -> TrialRecord {
        self.settle_held(TrialStage::Teardown, "no retained step custody to settle")
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, VecDeque};
    use std::rc::Rc;

    use crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity;
    use crate::model::wire::plan::NetworkPolicy;
    use crate::model::wire::plan::{
        EnvBinding, EnvironmentPlan, ImageSource, MultiStepRewardStrategy, PhasePlan,
        StepMinReward, VerifierPlan,
    };
    use crate::model::wire::trial::identity::RepetitionKey;
    use crate::model::wire::trial::record::{NoRewardCause, PatchApply, StageFailure};
    use crate::model::wire::verifier::VerifierMode;

    use super::*;

    #[tokio::test(flavor = "current_thread")]
    async fn runs_steps_in_authored_order_with_durable_closure_gating() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut driver = RecordingDriver::new(
            events.clone(),
            VecDeque::from([
                (verified(&[("score", 1.0)]), true),
                (verified(&[("score", 3.0)]), true),
            ]),
        );
        let mut freeze = RecordingFreeze::new(events.clone());
        let mut publisher = RecordingPublisher::new(events.clone());
        let mut sink = RecordingSink::new(events.clone());

        let outcome = execute_step_program(
            &plan(Some(MultiStepRewardStrategy::Mean), &["one", "two"]),
            &trial(),
            "plan-digest",
            ArtifactDigest::from_bytes(b"verifier"),
            &mut driver,
            &mut freeze,
            &mut publisher,
            &mut sink,
        )
        .await
        .unwrap();

        assert_eq!(outcome.reward, Some(reward([("score", 2.0)])));
        assert_eq!(outcome.steps.len(), 2);
        assert_eq!(
            events.borrow().as_slice(),
            [
                "freeze(one)",
                "seal-artifacts(0)",
                "seal(0)",
                "verify(one)",
                "witness(0)",
                "closure(0)",
                "freeze(two)",
                "seal-artifacts(1)",
                "seal(1)",
                "verify(two)",
                "witness(1)",
                "closure(1)",
                "close-final",
            ]
            .map(String::from)
        );
        assert_eq!(sink.closures.len(), 2);
        assert_eq!(
            sink.closures[0].record.as_str(),
            "trials/profile/task/rep-0/trial-0/verify-7/verification.json"
        );
        // The `score`-keyed steps have no primary `reward` metric; the
        // closure scalar stays explicitly unrecorded.
        assert_eq!(sink.closures[0].reward, None);
        assert_eq!(sink.seals.len(), 2);
        assert_eq!(sink.seals[0].step.ordinal, 0);
        assert_eq!(sink.seals[0].step.plan_digest, "plan-digest");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn unmet_reward_gate_closes_original_carrier_after_durable_closure() {
        for gate in [
            StepMinReward::reward(1.0).unwrap(),
            StepMinReward::metrics(BTreeMap::from([("reward".to_owned(), 1.0)])).unwrap(),
            StepMinReward::metrics(BTreeMap::from([("missing".to_owned(), 0.0)])).unwrap(),
        ] {
            let control = drive_reward_gate(gate, verified(&[("reward", 0.0)]), true, false).await;
            let outcome = control.result.unwrap();
            assert_eq!(outcome.steps.len(), 1);
            assert_eq!(outcome.reward, Some(reward([("reward", 0.0)])));
            assert_eq!(control.closures.len(), 1);
            assert_eq!(
                control.events,
                [
                    "freeze(one)",
                    "seal-artifacts(0)",
                    "seal(0)",
                    "verify(one)",
                    "witness(0)",
                    "closure(0)",
                    "close-final",
                ]
                .map(String::from)
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn absent_enabled_reward_does_not_imply_clean_disabled_gate_bypass() {
        let control = drive_reward_gate(
            StepMinReward::reward(1.0).unwrap(),
            VerifyRecord::NotRun {},
            true,
            false,
        )
        .await;
        let outcome = control.result.unwrap();
        assert_eq!(outcome.steps.len(), 1);
        assert!(outcome.reward.is_none());
        assert_eq!(control.closures.len(), 1);
        assert_eq!(
            control.events.last().map(String::as_str),
            Some("close-final")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn empty_and_met_reward_gates_preserve_successor_admission() {
        for gate in [
            StepMinReward::metrics(BTreeMap::new()).unwrap(),
            StepMinReward::reward(0.0).unwrap(),
        ] {
            let control = drive_reward_gate(gate, verified(&[("reward", 0.0)]), true, false).await;
            let outcome = control.result.unwrap();
            assert_eq!(outcome.steps.len(), 2);
            assert_eq!(outcome.reward, Some(reward([("reward", 0.5)])));
            assert_eq!(control.closures.len(), 2);
            let first_close = control
                .events
                .iter()
                .position(|event| event == "closure(0)")
                .unwrap();
            let successor = control
                .events
                .iter()
                .position(|event| event == "freeze(two)")
                .unwrap();
            assert!(first_close < successor);
            assert_eq!(
                control.events.last().map(String::as_str),
                Some("close-final")
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn empty_reward_gate_never_masks_a_hard_verifier_failure() {
        let control = drive_reward_gate(
            StepMinReward::metrics(BTreeMap::new()).unwrap(),
            VerifyRecord::Failed(StageFailure {
                stage: TrialStage::Verify,
                reason: "original verifier failed".to_owned(),
                admission: None,
            }),
            false,
            false,
        )
        .await;
        assert!(matches!(
            control.result,
            Err(StepProgramError::Step {
                stage: TrialStage::Verify,
                ..
            })
        ));
        assert!(control.closures.is_empty());
        assert_eq!(
            control.events.last().map(String::as_str),
            Some("verify(one)")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn reward_gate_cannot_replace_a_missing_durable_closure() {
        let control = drive_reward_gate(
            StepMinReward::reward(1.0).unwrap(),
            verified(&[("reward", 0.0)]),
            true,
            true,
        )
        .await;
        assert!(matches!(
            control.result,
            Err(StepProgramError::Publication { .. })
        ));
        assert!(control.closures.is_empty());
        assert_eq!(control.events.last().map(String::as_str), Some("settle"));
        assert!(
            !control
                .events
                .iter()
                .any(|event| event == "close-final" || event == "freeze(two)")
        );
    }

    struct GateControl {
        result: Result<StepProgramOutcome, StepProgramError>,
        events: Vec<String>,
        closures: Vec<StepClosureRecord>,
    }

    // These controls exercise shared composition ports, not provider or product proof.
    async fn drive_reward_gate(
        gate: StepMinReward,
        first: VerifyRecord,
        admissible: bool,
        fail_closure: bool,
    ) -> GateControl {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut driver = RecordingDriver::new(
            events.clone(),
            VecDeque::from([(first, admissible), (verified(&[("reward", 1.0)]), true)]),
        );
        let mut freeze = RecordingFreeze::new(events.clone());
        let mut publisher = RecordingPublisher::new(events.clone());
        let mut sink = RecordingSink::new(events.clone());
        sink.fail_closure_at = fail_closure.then_some(0);
        let mut plan = plan(Some(MultiStepRewardStrategy::Mean), &["one", "two"]);
        plan.steps[0] = plan.steps[0]
            .clone()
            .with_step_inputs(Some(gate), None, false);
        let result = execute_step_program(
            &plan,
            &trial(),
            "plan-digest",
            ArtifactDigest::from_bytes(b"verifier"),
            &mut driver,
            &mut freeze,
            &mut publisher,
            &mut sink,
        )
        .await;
        assert!(
            driver.held.is_none(),
            "the original carrier must be settled"
        );
        let recorded_events = events.borrow().clone();
        GateControl {
            result,
            events: recorded_events,
            closures: sink.closures,
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn missing_strategy_is_refused_before_any_step_effects() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut driver = RecordingDriver::new(events.clone(), VecDeque::new());
        let mut freeze = RecordingFreeze::new(events.clone());
        let mut publisher = RecordingPublisher::new(events.clone());
        let mut sink = RecordingSink::new(events.clone());

        let result = execute_step_program(
            &plan(None, &["one"]),
            &trial(),
            "plan-digest",
            ArtifactDigest::from_bytes(b"verifier"),
            &mut driver,
            &mut freeze,
            &mut publisher,
            &mut sink,
        )
        .await;

        assert!(matches!(
            result,
            Err(StepProgramError::Selection(
                EvalExecutionError::InvalidRecipe("multi-step reward strategy")
            ))
        ));
        assert!(events.borrow().is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn hard_freeze_failure_stops_fail_closed_with_step_identity_and_stage() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut driver = RecordingDriver::new(events.clone(), VecDeque::new());
        driver.fail_freeze_at = Some(TrialStage::Agent);
        let mut freeze = RecordingFreeze::new(events.clone());
        let mut publisher = RecordingPublisher::new(events.clone());
        let mut sink = RecordingSink::new(events.clone());

        let result = execute_step_program(
            &plan(Some(MultiStepRewardStrategy::Mean), &["one", "two"]),
            &trial(),
            "plan-digest",
            ArtifactDigest::from_bytes(b"verifier"),
            &mut driver,
            &mut freeze,
            &mut publisher,
            &mut sink,
        )
        .await;

        let Err(StepProgramError::Step {
            step,
            stage,
            reason,
            ..
        }) = result
        else {
            panic!("expected a step failure");
        };
        assert_eq!(step.ordinal, 0);
        assert_eq!(step.plan_digest, "plan-digest");
        assert_eq!(stage, TrialStage::Agent);
        assert_eq!(reason, "agent failed");
        assert_eq!(
            events.borrow().as_slice(),
            ["freeze(one)"].map(String::from)
        );
        assert!(sink.closures.is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn hard_verify_failure_is_fail_closed_without_a_closure_record() {
        // A lifecycle stage failure on the verify channel is hard: the step
        // keeps its durable seal, no closure is journaled (recovery reads
        // seal-without-closure), and the program stops with the typed stage.
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut driver = RecordingDriver::new(
            events.clone(),
            VecDeque::from([(
                VerifyRecord::Failed(StageFailure {
                    stage: TrialStage::Verify,
                    reason: "verifier custody lost".to_owned(),
                    admission: None,
                }),
                false,
            )]),
        );
        let mut freeze = RecordingFreeze::new(events.clone());
        let mut publisher = RecordingPublisher::new(events.clone());
        let mut sink = RecordingSink::new(events.clone());

        let result = execute_step_program(
            &plan(Some(MultiStepRewardStrategy::Mean), &["one", "two"]),
            &trial(),
            "plan-digest",
            ArtifactDigest::from_bytes(b"verifier"),
            &mut driver,
            &mut freeze,
            &mut publisher,
            &mut sink,
        )
        .await;

        let Err(StepProgramError::Step { step, stage, .. }) = result else {
            panic!("expected a hard step failure");
        };
        assert_eq!((step.ordinal, stage), (0, TrialStage::Verify));
        assert_eq!(
            events.borrow().as_slice(),
            ["freeze(one)", "seal-artifacts(0)", "seal(0)", "verify(one)"].map(String::from)
        );
        assert_eq!(sink.seals.len(), 1);
        assert!(sink.closures.is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn ordinary_verifier_failure_stops_with_the_graded_prefix() {
        // Pinned Harbor c3cc0d2e raises on absent/invalid rewards and on
        // timeout: an ordinary verifier failure retains the exception with NO
        // verifier result, so the sequence stops and the mean selects the
        // graded prefix only.
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut driver = RecordingDriver::new(
            events.clone(),
            VecDeque::from([
                (verified(&[("reward", 2.0)]), true),
                (
                    VerifyRecord::NoReward {
                        cause: NoRewardCause::RewardAbsent,
                        exit_status: Some(0),
                    },
                    false,
                ),
            ]),
        );
        let mut freeze = RecordingFreeze::new(events.clone());
        let mut publisher = RecordingPublisher::new(events.clone());
        let mut sink = RecordingSink::new(events.clone());

        let outcome = execute_step_program(
            &plan(
                Some(MultiStepRewardStrategy::Mean),
                &["one", "two", "three"],
            ),
            &trial(),
            "plan-digest",
            ArtifactDigest::from_bytes(b"verifier"),
            &mut driver,
            &mut freeze,
            &mut publisher,
            &mut sink,
        )
        .await
        .unwrap();

        assert_eq!(outcome.reward, Some(reward([("reward", 2.0)])));
        assert_eq!(outcome.steps.len(), 2);
        assert!(!events.borrow().contains(&"freeze(three)".to_owned()));
        assert_eq!(sink.closures.len(), 2);
        assert_eq!(sink.closures[1].reward, None);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn empty_verified_result_counts_in_the_mean_denominator() {
        // Pinned Harbor c3cc0d2e: a present verifier result with no metrics
        // counts in the denominator and contributes no keys.
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut driver = RecordingDriver::new(
            events.clone(),
            VecDeque::from([(verified(&[("reward", 2.0)]), true), (verified(&[]), true)]),
        );
        let mut freeze = RecordingFreeze::new(events.clone());
        let mut publisher = RecordingPublisher::new(events.clone());
        let mut sink = RecordingSink::new(events.clone());

        let outcome = execute_step_program(
            &plan(Some(MultiStepRewardStrategy::Mean), &["one", "two"]),
            &trial(),
            "plan-digest",
            ArtifactDigest::from_bytes(b"verifier"),
            &mut driver,
            &mut freeze,
            &mut publisher,
            &mut sink,
        )
        .await
        .unwrap();

        assert_eq!(outcome.reward, Some(reward([("reward", 1.0)])));
        assert_eq!(outcome.steps.len(), 2);
        assert!(events.borrow().contains(&"close-final".to_owned()));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn non_durable_closure_settles_custody_and_blocks_successor() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut driver = RecordingDriver::new(
            events.clone(),
            VecDeque::from([(verified(&[("reward", 1.0)]), true)]),
        );
        let mut freeze = RecordingFreeze::new(events.clone());
        let mut publisher = RecordingPublisher::new(events.clone());
        let mut sink = RecordingSink::new(events.clone());
        sink.fail_closure_at = Some(0);

        let result = execute_step_program(
            &plan(Some(MultiStepRewardStrategy::Mean), &["one", "two"]),
            &trial(),
            "plan-digest",
            ArtifactDigest::from_bytes(b"verifier"),
            &mut driver,
            &mut freeze,
            &mut publisher,
            &mut sink,
        )
        .await;

        let Err(StepProgramError::Publication { step, error, .. }) = result else {
            panic!("expected a publication failure");
        };
        assert_eq!(step.ordinal, 0);
        assert_eq!(error, StepPublicationError::NotDurable);
        let events = events.borrow();
        assert!(events.contains(&"settle".to_owned()));
        assert!(!events.contains(&"freeze(two)".to_owned()));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn separate_mode_steps_drive_the_same_ports() {
        // The composition is mode-agnostic: the driver's snapshot entrance
        // owns Separate verification. The suite-side binding is open work.
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut driver = RecordingDriver::new(
            events.clone(),
            VecDeque::from([(verified(&[("reward", 1.0)]), true)]),
        );
        let mut freeze = RecordingFreeze::new(events.clone());
        let mut publisher = RecordingPublisher::new(events.clone());
        let mut sink = RecordingSink::new(events.clone());

        let outcome = execute_step_program(
            &plan_with_mode(
                Some(MultiStepRewardStrategy::Final),
                &["one"],
                VerifierMode::Separate,
            ),
            &trial(),
            "plan-digest",
            ArtifactDigest::from_bytes(b"verifier"),
            &mut driver,
            &mut freeze,
            &mut publisher,
            &mut sink,
        )
        .await
        .unwrap();

        assert_eq!(outcome.reward, Some(reward([("reward", 1.0)])));
        assert_eq!(outcome.steps.len(), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn final_strategy_with_an_ungraded_last_step_is_absent() {
        // Discriminating case: [Verified 2, NoReward]
        // selects Mean Some(2) but Final None — the last step has no result.
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut driver = RecordingDriver::new(
            events.clone(),
            VecDeque::from([
                (verified(&[("reward", 2.0)]), true),
                (
                    VerifyRecord::NoReward {
                        cause: NoRewardCause::RewardAbsent,
                        exit_status: Some(0),
                    },
                    false,
                ),
            ]),
        );
        let mut freeze = RecordingFreeze::new(events.clone());
        let mut publisher = RecordingPublisher::new(events.clone());
        let mut sink = RecordingSink::new(events.clone());

        let outcome = execute_step_program(
            &plan(Some(MultiStepRewardStrategy::Final), &["one", "two"]),
            &trial(),
            "plan-digest",
            ArtifactDigest::from_bytes(b"verifier"),
            &mut driver,
            &mut freeze,
            &mut publisher,
            &mut sink,
        )
        .await
        .unwrap();

        assert_eq!(outcome.reward, None);
        assert_eq!(outcome.steps.len(), 2);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn terminal_stop_without_verification_retains_the_prefix() {
        // A stop that needs no verification is not a failure: the record is
        // retained, nothing is sealed or closed for it, and the program
        // closes with the graded prefix.
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut driver = RecordingDriver::new(
            events.clone(),
            VecDeque::from([(verified(&[("reward", 2.0)]), true)]),
        );
        driver.terminal_at = Some("two");
        let mut freeze = RecordingFreeze::new(events.clone());
        let mut publisher = RecordingPublisher::new(events.clone());
        let mut sink = RecordingSink::new(events.clone());

        let outcome = execute_step_program(
            &plan(
                Some(MultiStepRewardStrategy::Mean),
                &["one", "two", "three"],
            ),
            &trial(),
            "plan-digest",
            ArtifactDigest::from_bytes(b"verifier"),
            &mut driver,
            &mut freeze,
            &mut publisher,
            &mut sink,
        )
        .await
        .unwrap();

        assert_eq!(outcome.reward, Some(reward([("reward", 2.0)])));
        assert_eq!(outcome.steps.len(), 2);
        assert!(!events.borrow().contains(&"freeze(three)".to_owned()));
        assert!(!events.borrow().contains(&"seal(1)".to_owned()));
        assert!(!events.borrow().contains(&"verify(two)".to_owned()));
        assert_eq!(sink.closures.len(), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn disabled_verification_continues_with_absent_reward() {
        // Pinned Harbor c3cc0d2e: a globally disabled verifier produces no
        // result and no exception, and error-free steps continue; the parent
        // selection excludes the ungraded step and never fabricates a zero.
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut driver = RecordingDriver::new(
            events.clone(),
            VecDeque::from([
                (VerifyRecord::NotRun {}, true),
                (verified(&[("reward", 4.0)]), true),
            ]),
        );
        let mut freeze = RecordingFreeze::new(events.clone());
        let mut publisher = RecordingPublisher::new(events.clone());
        let mut sink = RecordingSink::new(events.clone());

        let outcome = execute_step_program(
            &plan(Some(MultiStepRewardStrategy::Mean), &["one", "two"]),
            &trial(),
            "plan-digest",
            ArtifactDigest::from_bytes(b"verifier"),
            &mut driver,
            &mut freeze,
            &mut publisher,
            &mut sink,
        )
        .await
        .unwrap();

        assert_eq!(outcome.reward, Some(reward([("reward", 4.0)])));
        assert_eq!(outcome.steps.len(), 2);
        assert_eq!(sink.closures[0].reward, None);
        assert!(events.borrow().contains(&"close-final".to_owned()));
    }

    fn verified(entries: &[(&'static str, f64)]) -> VerifyRecord {
        VerifyRecord::Verified {
            metrics: entries
                .iter()
                .map(|(name, value)| ((*name).to_owned(), *value))
                .collect(),
            exit_status: 0,
            apply: PatchApply::InPlace,
            reward_digest: "blake3:test".to_owned(),
            is_reward_json: true,
        }
    }

    struct RecordingDriver {
        events: Rc<RefCell<Vec<String>>>,
        verifications: VecDeque<(VerifyRecord, bool)>,
        /// The carrier-analog: the record currently held live (frozen or
        /// graded and continuable).
        held: Option<TrialRecord>,
        /// The most recently settled record, returned when no live carrier
        /// remains (mirrors the production driver's retention).
        settled: Option<TrialRecord>,
        fail_freeze_at: Option<TrialStage>,
        terminal_at: Option<&'static str>,
    }

    impl RecordingDriver {
        fn new(
            events: Rc<RefCell<Vec<String>>>,
            verifications: VecDeque<(VerifyRecord, bool)>,
        ) -> Self {
            Self {
                events,
                verifications,
                held: None,
                settled: None,
                fail_freeze_at: None,
                terminal_at: None,
            }
        }
    }

    #[async_trait::async_trait(?Send)]
    impl StepProgramDriver for RecordingDriver {
        async fn freeze_step(&mut self, step: &BenchmarkStepPlan) -> StepFreeze {
            self.events
                .borrow_mut()
                .push(format!("freeze({})", step.name()));
            if let Some(stage) = self.fail_freeze_at {
                let mut record = TrialRecord::failed_for_tests();
                record.verification = VerifyRecord::Failed(StageFailure {
                    stage,
                    reason: "agent failed".to_owned(),
                    admission: None,
                });
                return StepFreeze::Terminal(record);
            }
            if self.terminal_at == Some(step.name()) {
                return StepFreeze::Terminal(TrialRecord {
                    verification: VerifyRecord::NotRun {},
                    ..TrialRecord::failed_for_tests()
                });
            }
            let record = TrialRecord {
                verification: VerifyRecord::NotRun {},
                ..TrialRecord::failed_for_tests()
            };
            self.held = Some(record.clone());
            StepFreeze::Frozen(record)
        }

        async fn verify_step(
            &mut self,
            step: &BenchmarkStepPlan,
            _key: &StepKey,
            _seal: &StepInputSeal,
        ) -> StepVerificationOutcome {
            self.events
                .borrow_mut()
                .push(format!("verify({})", step.name()));
            let (verification, admissible) = self
                .verifications
                .pop_front()
                .expect("one verification outcome per driven step");
            let record = TrialRecord {
                verification,
                ..TrialRecord::failed_for_tests()
            };
            if admissible {
                self.held = Some(record.clone());
            } else {
                self.held = None;
                self.settled = Some(record.clone());
            }
            StepVerificationOutcome {
                is_clean_disabled: false,
                record,
                successor_admissible: admissible,
            }
        }

        async fn close_final_step(&mut self) -> TrialRecord {
            self.events.borrow_mut().push("close-final".to_owned());
            match self.held.take() {
                Some(record) => {
                    self.settled = Some(record.clone());
                    record
                }
                // No live carrier: return the real settled record (the
                // production driver's behavior), never a synthetic one.
                None => self
                    .settled
                    .take()
                    .expect("close_final_step requires a held or settled record"),
            }
        }

        async fn settle_uncontinued_step(&mut self) -> TrialRecord {
            self.events.borrow_mut().push("settle".to_owned());
            match self.held.take() {
                Some(record) => {
                    self.settled = Some(record.clone());
                    record
                }
                None => self
                    .settled
                    .take()
                    .unwrap_or_else(TrialRecord::failed_for_tests),
            }
        }
    }

    struct RecordingFreeze {
        events: Rc<RefCell<Vec<String>>>,
    }

    impl RecordingFreeze {
        fn new(events: Rc<RefCell<Vec<String>>>) -> Self {
            Self { events }
        }
    }

    #[async_trait::async_trait(?Send)]
    impl StepArtifactFreeze for RecordingFreeze {
        async fn freeze_step_artifacts(
            &mut self,
            step: &StepKey,
            _: &TrialRecord,
        ) -> Result<StepInputSeal, EvalExecutionError> {
            self.events
                .borrow_mut()
                .push(format!("seal-artifacts({})", step.ordinal));
            Ok(StepInputSeal {
                artifacts: fake_seal(),
                fresh_replay: None,
            })
        }
    }

    struct RecordingPublisher {
        events: Rc<RefCell<Vec<String>>>,
    }

    impl RecordingPublisher {
        fn new(events: Rc<RefCell<Vec<String>>>) -> Self {
            Self { events }
        }
    }

    #[async_trait::async_trait(?Send)]
    impl StepVerificationPublisher for RecordingPublisher {
        async fn publish_witness(
            &mut self,
            step: &StepKey,
            _: &TrialRecord,
        ) -> Result<RunRelativePath, StepPublicationError> {
            self.events
                .borrow_mut()
                .push(format!("witness({})", step.ordinal));
            Ok(if step.ordinal == 0 {
                step.attempt
                    .directory()
                    .join("verify-7")
                    .and_then(|directory| directory.join("verification.json"))
                    .unwrap()
            } else {
                RunRelativePath::new(format!("witness/{}", step.ordinal)).unwrap()
            })
        }
    }

    struct RecordingSink {
        events: Rc<RefCell<Vec<String>>>,
        fail_closure_at: Option<u32>,
        seals: Vec<StepSealRecord>,
        closures: Vec<StepClosureRecord>,
    }

    impl RecordingSink {
        fn new(events: Rc<RefCell<Vec<String>>>) -> Self {
            Self {
                events,
                fail_closure_at: None,
                seals: Vec::new(),
                closures: Vec::new(),
            }
        }
    }

    #[async_trait::async_trait(?Send)]
    impl StepClosureSink for RecordingSink {
        async fn publish_seal(&mut self, seal: StepSealRecord) -> Result<(), StepPublicationError> {
            self.events
                .borrow_mut()
                .push(format!("seal({})", seal.step.ordinal));
            self.seals.push(seal);
            Ok(())
        }

        async fn publish_closure(
            &mut self,
            closure: StepClosureRecord,
        ) -> Result<(), StepPublicationError> {
            self.events
                .borrow_mut()
                .push(format!("closure({})", closure.step.ordinal));
            if self.fail_closure_at == Some(closure.step.ordinal) {
                return Err(StepPublicationError::NotDurable);
            }
            self.closures.push(closure);
            Ok(())
        }
    }

    fn fake_seal() -> ArtifactCaptureSeal {
        let identity = || ArtifactCaptureFileIdentity {
            length: 0,
            sha256: [0; 32],
        };
        ArtifactCaptureSeal {
            version: 1,
            artifacts: 0,
            members: 0,
            descriptor: identity(),
            payloads: identity(),
            names: identity(),
        }
    }

    fn trial() -> TrialKey {
        TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "profile".to_owned(),
                task_id: "task".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        }
    }

    fn plan(strategy: Option<MultiStepRewardStrategy>, names: &[&str]) -> BenchmarkExecutionPlan {
        plan_with_mode(strategy, names, VerifierMode::Shared)
    }

    fn plan_with_mode(
        strategy: Option<MultiStepRewardStrategy>,
        names: &[&str],
        mode: VerifierMode,
    ) -> BenchmarkExecutionPlan {
        let environment = environment();
        let agent = phase();
        let verifier = verifier(&environment, mode);
        BenchmarkExecutionPlan {
            environment,
            agent: agent.clone(),
            verifier: verifier.clone(),
            artifacts: Vec::new(),
            compose: None,
            steps: names
                .iter()
                .map(|name| {
                    BenchmarkStepPlan::new(
                        (*name).to_owned(),
                        format!("{name} instruction."),
                        "tests".to_owned(),
                        agent.clone(),
                        verifier.clone(),
                        Vec::new(),
                    )
                })
                .collect(),
            has_explicit_steps: true,
            multi_step_reward_strategy: strategy,
        }
    }

    fn environment() -> EnvironmentPlan {
        EnvironmentPlan {
            accelerators: Default::default(),
            image_source: ImageSource::task_dockerfile(ArtifactDigest::from_bytes(b"Dockerfile")),
            resources: None,
            mcp_servers: Vec::new(),
            skills_dir: None,
            workdir: None,
            user: None,
            env: BTreeMap::<String, EnvBinding>::new(),
            network: NetworkPolicy::public(),
            healthcheck: None,
        }
    }

    fn phase() -> PhasePlan {
        PhasePlan {
            user: None,
            env: BTreeMap::new(),
            network: NetworkPolicy::public(),
            timeout: None,
        }
    }

    fn verifier(environment: &EnvironmentPlan, mode: VerifierMode) -> VerifierPlan {
        VerifierPlan {
            phase: phase(),
            mode,
            environment: environment.clone(),
            storage_mb: None,
            definition: None,
        }
    }

    fn reward(entries: impl IntoIterator<Item = (&'static str, f64)>) -> RewardDocument {
        RewardDocument::new(
            entries
                .into_iter()
                .map(|(name, value)| (name.to_owned(), value))
                .collect(),
        )
        .unwrap()
    }
}
