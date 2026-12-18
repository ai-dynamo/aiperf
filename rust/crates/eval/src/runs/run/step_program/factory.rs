// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Session callbacks consumed by the original shared trial lifecycle.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use crate::capture::run_config::EvalRunConfig;
use crate::execution::task::harbor::{BoundHarborTask, OriginalHarborStep};
use crate::execution::task_runtime::{PreparedExternalDriverCommand, TaskRuntime};
use crate::model::wire::plan::BenchmarkStepPlan;
use crate::model::wire::task::runtime::OwnedTaskIdentity;
use crate::model::wire::trial::record::StageFailure;
use crate::model::wire::trial::stage::TrialStage;
use crate::runs::trial::{
    AgentPhaseOutcome, AgentStage, ClosedAgentForFreshVerify, ExternalDriverRequest,
    FreshVerifyPublicationError, ProviderEnvironmentOverride, QuiescedAgentCapture,
    StepDriveFactory, StepVerificationSelection, TrialPlan, TrialRecord,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::ClockDeadline;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::exchange::redact::PersistenceSecrets;
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use aiperf_workloads::agent::cancel::SessionCancel;
use {
    aiperf_engine::phase::agent::plane::TrialRequestPlane,
    aiperf_engine::phase::agent::session_runner::AgentSessionRequest,
    aiperf_engine::phase::agent::session_runner::AgentSessionRunner,
    aiperf_engine::phase::agent::session_runner::AgentTask,
};

use super::{ProgramFiles, ProgramObservations};

pub(super) struct NativeSession {
    runner: AgentSessionRunner,
    spec: Arc<AgentSpec>,
    task: AgentTask,
    cancel: SessionCancel,
    directory: Rc<super::Directory>,
}

pub(super) struct NativeFactory<'a> {
    pub(super) config: &'a EvalRunConfig,
    pub(super) cancellation: &'a aiperf_core::clock::cancellation::RunCancellation,
    pub(super) plane: &'a TrialRequestPlane,
    pub(super) bindings: &'a [BoundHarborTask],
    pub(super) step_ordinals: std::collections::BTreeMap<*const BenchmarkStepPlan, usize>,
    pub(super) plans: &'a [TrialPlan],
    pub(super) files: &'a ProgramFiles,
    pub(super) observations: &'a RefCell<ProgramObservations>,
    pub(super) clock: Rc<dyn Clock>,
    pub(super) cancel: SessionCancel,
    pub(super) has_callback_begun: &'a Cell<bool>,
    pub(super) settled_agent: &'a RefCell<Option<AgentOutcome>>,
    pub(super) scopes: &'a RefCell<Vec<PersistenceSecrets>>,
    pub(super) scope_registry: &'a std::sync::Mutex<Vec<PersistenceSecrets>>,
    pub(super) initial_runner: Option<AgentSessionRunner>,
}

impl NativeFactory<'_> {
    #[expect(
        clippy::expect_used,
        reason = "invariant: the original shared driver passes its admitted plan's own step references, which the index was built from"
    )]
    fn ordinal(&self, step: &BenchmarkStepPlan) -> usize {
        // Indexed once from the admitted plan's own stable references. The
        // original driver passes those same references, never name lookalikes.
        self.step_ordinals
            .get(&std::ptr::from_ref(step))
            .copied()
            .expect("the original shared driver passes its admitted plan's own step")
    }

    fn session(
        &self,
        ordinal: usize,
        runner: AgentSessionRunner,
    ) -> Result<NativeSession, StageFailure> {
        if self.cancellation.is_cancelled() {
            return Err(super::agent_failure(
                "original program interrupted before Session preparation",
            ));
        }
        let directories = self
            .files
            .prepare_step(ordinal)
            .map_err(super::agent_failure)?;
        let binding = &self.bindings[ordinal];
        let spec = crate::runs::run_plan::resolve_agent_spec(
            self.config,
            &binding.inputs.instruction,
            self.plans[ordinal].agent_budget,
        )
        .map_err(super::agent_failure)?;
        #[cfg(unix)]
        let runner = runner.with_output_custody(
            directories
                .session
                .custody
                .try_clone()
                .map_err(super::agent_failure)?,
        );
        Ok(NativeSession {
            runner,
            spec,
            task: AgentTask {
                task_id: binding.manifest.name.clone(),
                instruction: binding.inputs.instruction.clone(),
                endpoint: self.plane.endpoint().clone(),
            },
            // A local wall budget may fire this Session's abort without
            // poisoning a genuinely graded successor. Program/operator aborts
            // still propagate down the original parent cancellation scope.
            cancel: self.cancel.child(),
            directory: directories.session,
        })
    }

    async fn invoke(
        &self,
        session: &NativeSession,
        dispatcher: Rc<dyn ToolDispatcher>,
        deadline: Option<ClockDeadline>,
        instruction: Option<String>,
    ) -> AgentPhaseOutcome {
        // Callback entry transfers monotonic custody, including an instruction
        // error. Session return never releases the original post-Agent owner.
        self.has_callback_begun.set(true);
        let spec = match crate::runs::run_plan::with_prepared_instruction(
            &session.spec,
            instruction.as_deref(),
        ) {
            Ok(spec) => spec,
            Err(_) => {
                return AgentPhaseOutcome::Session(Box::new(AgentOutcome {
                    stop: aiperf_core::model::agent::stop::AgentStopReason::HarnessFault {
                        code: aiperf_core::model::agent::stop::HarnessFaultCode::UnexpectedRefusal,
                    },
                    counters: Default::default(),
                    ledger: Default::default(),
                    trajectory: None,
                    submit_call: None,
                    child_fault: None,
                }));
            }
        };
        let mut task = session.task.clone();
        if let Some(instruction) = instruction {
            task.instruction = instruction;
        }
        let outcome = session
            .runner
            .run(
                AgentSessionRequest {
                    trajectory_metadata: None,
                    spec,
                    task: &task,
                    tools: Some(dispatcher),
                    cancel: session.cancel.clone(),
                    allowance: Some(match deadline {
                        Some(deadline) => {
                            aiperf_workloads::agent::allowance::SessionAllowance::under(deadline)
                        }
                        None => aiperf_workloads::agent::allowance::SessionAllowance::start(
                            self.clock.clone(),
                        ),
                    }),
                },
                &session.directory.path,
            )
            .await
            .into_outcome_without_admission();
        *self.settled_agent.borrow_mut() = Some(outcome.clone());
        AgentPhaseOutcome::Session(Box::new(outcome))
    }
}

impl StepDriveFactory for NativeFactory<'_> {
    type Agent = NativeSession;

    fn step_plan(&mut self, step: &BenchmarkStepPlan) -> TrialPlan {
        self.plans[self.ordinal(step)]
    }

    fn verification_selection(&mut self, _step: &BenchmarkStepPlan) -> StepVerificationSelection {
        StepVerificationSelection::Enabled
    }

    fn step_custody(&mut self, step: &BenchmarkStepPlan) -> Result<std::fs::File, StageFailure> {
        self.files
            .prepare_step(self.ordinal(step))
            .and_then(|directories| directories.evidence.clone_custody())
            .map_err(|error| StageFailure {
                stage: TrialStage::Freeze,
                reason: error.to_string(),
                admission: None,
            })
    }

    async fn run_initial(
        &mut self,
        step: &BenchmarkStepPlan,
        dispatcher: Rc<dyn ToolDispatcher>,
        _wall: Option<u64>,
        deadline: Option<ClockDeadline>,
        instruction: Option<String>,
        _terminal: Option<PreparedExternalDriverCommand>,
        _runtime: Rc<TaskRuntime>,
    ) -> AgentPhaseOutcome {
        // The shared lifecycle has entered this actual callback even if native
        // session preparation fails before runner.run can begin.
        self.has_callback_begun.set(true);
        let Some(runner) = self.initial_runner.take() else {
            return AgentPhaseOutcome::ExecutionFailure(Box::new(
                crate::model::wire::execution_error::EvalExecutionError::InvalidRecipe(
                    "original native Session owner unavailable",
                ),
            ));
        };
        let session = match self.session(self.ordinal(step), runner) {
            Ok(session) => session,
            Err(failure) => {
                return AgentPhaseOutcome::ExecutionFailure(Box::new(
                    crate::model::wire::execution_error::EvalExecutionError::ArtifactCollection(
                        failure.reason,
                    ),
                ));
            }
        };
        self.invoke(&session, dispatcher, deadline, instruction)
            .await
    }

    async fn finish_initial(
        &mut self,
        _step: &BenchmarkStepPlan,
        _stage: &mut AgentStage,
    ) -> Result<(), StageFailure> {
        // runner.run awaited the original trajectory close ACK. An unused
        // initial runner never opened a Session and grants no capture authority.
        self.initial_runner.take();
        Ok(())
    }

    async fn publish_completed(
        &mut self,
        _step: &BenchmarkStepPlan,
        record: &TrialRecord,
        original: &OriginalHarborStep,
        _identity: &OwnedTaskIdentity,
    ) -> Result<(), StageFailure> {
        // The original publisher and journal sink have already persisted this
        // exact predecessor before lower successor preparation reaches here.
        self.observations
            .borrow()
            .require_closed(original.ordinal(), &record.verification)
    }

    async fn prepare_agent(
        &mut self,
        step: &BenchmarkStepPlan,
        scope: PersistenceSecrets,
    ) -> Result<
        (
            NativeSession,
            Option<ProviderEnvironmentOverride>,
            CancelLatch,
            Option<ExternalDriverRequest>,
        ),
        StageFailure,
    > {
        if self.cancellation.is_cancelled() {
            return Err(super::agent_failure(
                "original program interrupted before successor preparation",
            ));
        }
        self.scopes.borrow_mut().push(scope.clone());
        self.scope_registry
            .lock()
            .map_err(|_| StageFailure {
                stage: TrialStage::Agent,
                reason: "persistence scope registry unavailable".into(),
                admission: None,
            })?
            .push(scope.clone());
        let runner = self.plane.session_runner(Rc::new(
            TrajectoryStore::new().with_persistence_secrets(scope),
        ));
        let session = self.session(self.ordinal(step), runner)?;
        let abort = session.cancel.abort.clone();
        Ok((session, None, abort, None))
    }

    async fn run_agent(
        &mut self,
        _step: &BenchmarkStepPlan,
        agent: &mut NativeSession,
        dispatcher: Rc<dyn ToolDispatcher>,
        _wall: Option<u64>,
        deadline: Option<ClockDeadline>,
        instruction: Option<String>,
        _terminal: Option<PreparedExternalDriverCommand>,
        _runtime: Rc<TaskRuntime>,
    ) -> AgentPhaseOutcome {
        self.invoke(agent, dispatcher, deadline, instruction).await
    }

    async fn finish_agent(
        &mut self,
        _step: &BenchmarkStepPlan,
        _agent: NativeSession,
        _stage: &mut AgentStage,
    ) -> Result<(), StageFailure> {
        // Each invoked runner has already awaited its own original close ACK;
        // physical task and quiescence custody remain with the lower driver.
        Ok(())
    }

    async fn capture_quiesced(
        &mut self,
        _step: &BenchmarkStepPlan,
        _agent: Option<&mut NativeSession>,
        _capture: QuiescedAgentCapture<'_>,
    ) -> Result<(), StageFailure> {
        // Native model Sessions have no private external SDK archive owner.
        // Their actual trajectory writer closes inside runner.run; this view
        // cannot mint an archive, a writer receipt or runtime authority.
        Ok(())
    }

    async fn prepare_verification(
        &mut self,
        _step: &BenchmarkStepPlan,
        _selection: StepVerificationSelection,
        _record: &TrialRecord,
    ) -> Result<(), StageFailure> {
        // This direct native route owns no task-network sidecar phase guard.
        // The lower lifecycle retains all original verifier admission effects.
        Ok(())
    }

    async fn agent_closed(
        &mut self,
        _step: &BenchmarkStepPlan,
        _closed: ClosedAgentForFreshVerify<'_>,
    ) -> Result<(), FreshVerifyPublicationError> {
        // Final Separate physical close is proven by the original lower owner;
        // no native external-process retirement receipt is required or invented.
        Ok(())
    }
}
