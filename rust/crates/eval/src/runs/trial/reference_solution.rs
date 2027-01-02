// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reference-solution work under the original preactivation trial owner.

use std::path::Path;
use std::time::Duration;

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::rc::Rc;

use crate::execution::task::harbor::{BoundHarborTask, OriginalHarborStep};
use crate::execution::task_runtime::PreparedExternalDriverCommand;
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::plan::BenchmarkStepPlan;
use crate::model::wire::step::identity::{StepKey, StepPublicationError};
use crate::model::wire::trial::identity::RunRelativePath;
use crate::model::wire::trial::record::reference_solution::ReferenceSolutionRecord;
use aiperf_core::clock::ClockDeadline;
use aiperf_core::model::exchange::redact::PersistenceSecrets;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::api::tool::ToolDispatcher;

use super::{
    AgentPhaseOutcome, AgentStage, ClosedAgentForFreshVerify, ExternalDriverRequest,
    FreshVerifyPublicationError, LifecycleStepDriver, OracleProgramContext,
    OracleProgramPublication, OracleRun, OwnedTaskIdentity, ProviderEnvironmentOverride,
    StageFailure, StepDriveFactory, StepProgramError, StepVerificationPublisher,
    StepVerificationSelection, StepWorkKind, TrialPlan, TrialRecord, TrialStage,
    execute_step_program,
};

use aiperf_core::model::agent::tool::ToolCall;
use aiperf_workloads::agent::api::tool::ToolCallContext;

use super::{
    CommandPurpose, HARNESS_COMMAND_TIMEOUT, ORACLE_SOLUTION_DIR, OpenedTrial, ToolTermination,
    TrialServices, command, commands, harness_exec_bounded, oracle_solve_command, transfers,
};

/// Installs `solution` at [`ORACLE_SOLUTION_DIR`] and runs `solve.sh`
/// through the environment's non-catalogued terminal launcher
/// (`bash_terminal`). Cancellation before dispatch leaves the termination absent.
pub(super) async fn run_solution(
    svc: &TrialServices<'_>,
    opened: &mut OpenedTrial,
    solution: &Path,
    cancellation: Option<&CancelLatch>,
) -> Result<Option<ToolTermination>, String> {
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        return Ok(None);
    }
    stage_solution(svc, opened, solution).await?;
    if cancellation.is_some_and(|latch| latch.source().is_some()) {
        return Ok(None);
    }
    if !opened.activate(svc)? {
        return Ok(Some(ToolTermination::TimedOut { after_ns: 0 }));
    }
    let timeout = opened
        .budget
        .as_ref()
        .map(|budget| {
            let remaining = budget.remaining().map_err(|error| error.to_string())?;
            crate::execution::environment::sandbox_commands::terminal_command_window(remaining)
                .ok_or_else(|| "the Agent budget left no time for the solution".to_owned())
        })
        .transpose()?;
    match execute_solution(opened, cancellation, timeout).await? {
        // Preserve actual operator cancellation without inventing a command
        // disposition before dispatch. An uncancelled refusal keeps its old error.
        ToolTermination::Interrupted
            if cancellation.is_none_or(|latch| latch.source().is_none()) =>
        {
            Err("the Agent budget left no time for the solution".to_owned())
        }
        termination => Ok(Some(termination)),
    }
}

pub(super) async fn stage_solution(
    svc: &TrialServices<'_>,
    opened: &mut OpenedTrial,
    solution: &Path,
) -> Result<(), String> {
    let clear = harness_exec_bounded(
        &opened.task,
        &opened.contexts.harness,
        &format!("rm -rf {ORACLE_SOLUTION_DIR}"),
        svc.clock,
        HARNESS_COMMAND_TIMEOUT,
    )
    .await?;
    if clear.exit_code() != 0 {
        return Err("preparing the solution directory failed".into());
    }
    transfers::install_directory(
        &opened.task,
        &opened.contexts.harness,
        svc.clock,
        solution,
        ORACLE_SOLUTION_DIR,
    )
    .await?;
    // Oracle staging is Harness work and cannot spend ready_v2 Agent time.
    let chmod = command(
        &opened.contexts.harness,
        CommandPurpose::Harness,
        vec![
            "/bin/sh".into(),
            "-c".into(),
            format!(
                "chmod -R a+rX {ORACLE_SOLUTION_DIR} && chmod a+x {ORACLE_SOLUTION_DIR}/solve.sh"
            ),
        ],
    );
    let chmod = commands::run(&opened.task, chmod, svc.clock, HARNESS_COMMAND_TIMEOUT).await?;
    if chmod.exit_code() != 0 {
        return Err("preparing the solution script failed".into());
    }
    Ok(())
}

pub(super) async fn execute_solution(
    opened: &mut OpenedTrial,
    cancellation: Option<&aiperf_workloads::agent::api::cancel::CancelLatch>,
    timeout: Option<Duration>,
) -> Result<ToolTermination, String> {
    let dispatcher = opened
        .dispatcher()
        .ok_or("the agent environment exposes no tool dispatcher")?;
    // Both routes use this one genuine terminal dispatcher. The program passes
    // its actual remaining allowance: TaskRuntime owns absolute execution bounds
    // and independent termination/retirement, so no separate wall-stop reserve or
    // minimum execution window may exclude an authored short solution. The
    // ordinary singleton caller retains its existing reserved-timeout policy.
    let call = ToolCall {
        call_id: aiperf_core::model::exchange::wire::ToolCallId::new("oracle-solve")
            .map_err(|error| error.to_string())?,
        name: crate::execution::environment::sandbox_commands::TERMINAL_BASH_TOOL.to_owned(),
        args: bytes::Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "command": oracle_solve_command("/solution/solve.sh", "/tmp/aiperf-oracle.log")
            }))
            .map_err(|error| error.to_string())?,
        ),
    };
    let stop = aiperf_workloads::agent::api::cancel::CancelLatch::new();
    let outcome = dispatcher
        .dispatch(
            &call,
            &ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop: cancellation.unwrap_or(&stop),
                timeout_ns: timeout
                    .map(|timeout| u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX)),
            },
        )
        .await;
    // Every returned terminal observation belongs in the shared record, including
    // interruption/refusal. The kernel decides grading versus original q/cleanup;
    // a diagnostic string must not erase a genuine dispatcher disposition.
    Ok(outcome.termination)
}

pub(super) async fn run_program(
    task: &BoundHarborTask,
    svc: &TrialServices<'_>,
    cancellation: Option<&CancelLatch>,
    program: OracleProgramContext<'_>,
) -> OracleRun {
    let refuse = |reason| OracleRun::Program {
        result: Err(StepProgramError::Selection(
            EvalExecutionError::InvalidRecipe(reason),
        )),
        completed_prefix: Vec::new(),
    };
    let Some(imported) = task.imported() else {
        return refuse("Oracle program requires its original imported plan");
    };
    let plan = match imported.package.live_execution_plan() {
        Ok(plan) => plan,
        Err(_) => return refuse("Oracle program original plan is not executable"),
    };
    let bindings = match task.prepared_program() {
        Some(prepared) => prepared.bindings(),
        // A one-step preparation retains this original selected binding directly;
        // do not fabricate a program envelope or rebind it from the package root.
        None if plan.steps().len() == 1 => std::slice::from_ref(task),
        None => return refuse("Oracle program requires retained prepared bindings"),
    };
    if program.plans.len() != bindings.len()
        || program.step_directories.len() != bindings.len()
        || plan.steps().len() != bindings.len()
    {
        return refuse("Oracle program plan and held directory coverage");
    }
    let mut observed = Vec::new();
    let factory = ReferenceFactory {
        plans: program.plans,
        directories: program.step_directories,
        publication: program.lifecycle,
        steps: plan.steps(),
        ordinals: plan
            .steps()
            .iter()
            .enumerate()
            .map(|(ordinal, step)| (std::ptr::from_ref(step), ordinal))
            .collect(),
    };
    let mut driver = LifecycleStepDriver::new(
        svc,
        cancellation,
        None,
        VecDeque::from(bindings.to_vec()),
        factory,
    );
    let result = {
        let mut publisher = ReferenceWitness {
            publisher: program.publisher,
            observed: &mut observed,
        };
        execute_step_program(
            &plan,
            program.trial,
            program.plan_digest,
            program.verifier,
            &mut driver,
            program.freeze,
            &mut publisher,
            program.sink,
        )
        .await
    };
    drop(driver);
    // Reaching a later ordinal requires each earlier original closure's ACK.
    // Exclude the current failing ordinal even if its witness was durable: its
    // closure or cleanup may have failed. These snapshots are diagnostics only.
    let completed_prefix = match &result {
        Err(StepProgramError::Step { step, .. } | StepProgramError::Publication { step, .. }) => {
            observed.into_iter().take(step.ordinal as usize).collect()
        }
        Err(StepProgramError::Selection(_)) => observed,
        Ok(_) => Vec::new(),
    };
    OracleRun::Program {
        completed_prefix,
        result,
    }
}

// No Agent session exists on this route. The shared kernel owns reference
// staging, activation and terminal dispatch; these callbacks own only actual
// output custody, publication and the original lifecycle's capture checks.
struct ReferenceFactory<'a> {
    plans: &'a [TrialPlan],
    directories: &'a [File],
    publication: &'a mut dyn OracleProgramPublication,
    steps: &'a [BenchmarkStepPlan],
    ordinals: HashMap<*const BenchmarkStepPlan, usize>,
}

impl ReferenceFactory<'_> {
    #[expect(
        clippy::expect_used,
        reason = "invariant: the shared executor lends steps from the original admitted plan the index was built from"
    )]
    fn ordinal(&self, step: &BenchmarkStepPlan) -> usize {
        // This private factory and execute_step_program borrow the same admitted
        // original plan, whose complete binding/plan/directory coverage is checked
        // before construction. The once-built address index never keys on names
        // or changes on queries; retaining the slice keeps every key's owner live.
        let ordinal = *self
            .ordinals
            .get(&std::ptr::from_ref(step))
            .expect("the shared executor lends a step from its original admitted plan");
        debug_assert!(std::ptr::eq(&self.steps[ordinal], step));
        ordinal
    }
}

impl StepDriveFactory for ReferenceFactory<'_> {
    type Agent = ();

    fn work_kind(&mut self, _step: &BenchmarkStepPlan) -> StepWorkKind {
        StepWorkKind::ReferenceSolution
    }

    fn step_plan(&mut self, step: &BenchmarkStepPlan) -> TrialPlan {
        self.plans[self.ordinal(step)]
    }

    fn verification_selection(&mut self, _step: &BenchmarkStepPlan) -> StepVerificationSelection {
        StepVerificationSelection::Enabled
    }

    fn step_custody(&mut self, step: &BenchmarkStepPlan) -> Result<File, StageFailure> {
        self.directories[self.ordinal(step)]
            .try_clone()
            .map_err(|_| StageFailure {
                stage: TrialStage::Freeze,
                reason: "original Oracle step capture custody unavailable".into(),
                admission: None,
            })
    }

    async fn run_initial(
        &mut self,
        _: &BenchmarkStepPlan,
        _dispatcher: Rc<dyn ToolDispatcher>,
        _wall: Option<u64>,
        _deadline: Option<ClockDeadline>,
        _: Option<String>,
        _: Option<PreparedExternalDriverCommand>,
        _runtime: Rc<crate::execution::task_runtime::TaskRuntime>,
    ) -> AgentPhaseOutcome {
        AgentPhaseOutcome::ExecutionFailure(Box::new(EvalExecutionError::InvalidRecipe(
            "reference work cannot call an Agent adapter",
        )))
    }

    async fn finish_initial(
        &mut self,
        _step: &BenchmarkStepPlan,
        _stage: &mut AgentStage,
    ) -> Result<(), StageFailure> {
        Ok(())
    }

    async fn publish_completed(
        &mut self,
        step: &BenchmarkStepPlan,
        record: &TrialRecord,
        original: &OriginalHarborStep,
        identity: &OwnedTaskIdentity,
    ) -> Result<(), StageFailure> {
        self.publication
            .publish_completed(step, record, original, identity)
            .await
    }

    async fn prepare_agent(
        &mut self,
        _: &BenchmarkStepPlan,
        _scope: PersistenceSecrets,
    ) -> Result<
        (
            Self::Agent,
            Option<ProviderEnvironmentOverride>,
            CancelLatch,
            Option<ExternalDriverRequest>,
        ),
        StageFailure,
    > {
        Ok(((), None, CancelLatch::new(), None))
    }

    async fn run_agent(
        &mut self,
        _: &BenchmarkStepPlan,
        _agent: &mut Self::Agent,
        _dispatcher: Rc<dyn ToolDispatcher>,
        _: Option<u64>,
        _: Option<ClockDeadline>,
        _: Option<String>,
        _: Option<PreparedExternalDriverCommand>,
        _runtime: Rc<crate::execution::task_runtime::TaskRuntime>,
    ) -> AgentPhaseOutcome {
        AgentPhaseOutcome::ExecutionFailure(Box::new(EvalExecutionError::InvalidRecipe(
            "reference work cannot call an Agent adapter",
        )))
    }

    async fn finish_agent(
        &mut self,
        _step: &BenchmarkStepPlan,
        _agent: Self::Agent,
        _stage: &mut AgentStage,
    ) -> Result<(), StageFailure> {
        Ok(())
    }

    async fn capture_quiesced(
        &mut self,
        _step: &BenchmarkStepPlan,
        _agent: Option<&mut Self::Agent>,
        capture: crate::runs::trial::QuiescedAgentCapture<'_>,
    ) -> Result<(), StageFailure> {
        if capture.record().agent.is_some() || capture.record().agent_failure.is_some() {
            return Err(StageFailure {
                stage: TrialStage::Oracle,
                reason: "reference work unexpectedly retained an Agent session".into(),
                admission: None,
            });
        }
        Ok(())
    }

    async fn prepare_verification(
        &mut self,
        _step: &BenchmarkStepPlan,
        _selection: StepVerificationSelection,
        record: &TrialRecord,
    ) -> Result<(), StageFailure> {
        if record.agent.is_some()
            || !matches!(
                record.reference_solution,
                Some(
                    ReferenceSolutionRecord::AllowanceExpired {}
                        | ReferenceSolutionRecord::Terminated {
                            termination: ToolTermination::Exited { .. }
                                | ToolTermination::TimedOut { .. }
                                | ToolTermination::Interrupted
                        }
                )
            )
        {
            return Err(StageFailure {
                stage: TrialStage::Oracle,
                reason: "reference verification lacks an original terminal disposition".into(),
                admission: None,
            });
        }
        Ok(())
    }

    async fn agent_closed(
        &mut self,
        step: &BenchmarkStepPlan,
        closed: ClosedAgentForFreshVerify<'_>,
    ) -> Result<(), FreshVerifyPublicationError> {
        self.publication.agent_closed(step, closed).await
    }
}

// Observe real witness ACKs without granting closure or runtime authority.
struct ReferenceWitness<'a> {
    publisher: &'a mut dyn StepVerificationPublisher,
    observed: &'a mut Vec<TrialRecord>,
}

#[async_trait::async_trait(?Send)]
impl StepVerificationPublisher for ReferenceWitness<'_> {
    async fn publish_witness(
        &mut self,
        step: &StepKey,
        record: &TrialRecord,
    ) -> Result<RunRelativePath, StepPublicationError> {
        let reference = self.publisher.publish_witness(step, record).await?;
        self.observed.push(record.clone());
        Ok(reference)
    }
}
