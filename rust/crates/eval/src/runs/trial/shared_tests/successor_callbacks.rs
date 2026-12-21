// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adapts the existing focused successor assertions to the receiver API.

use super::*;
use crate::execution::task::harbor::OriginalHarborStep;
use crate::execution::task_runtime::PreparedExternalDriverCommand;
use crate::model::wire::plan::BenchmarkStepPlan;
use aiperf_core::model::exchange::redact::PersistenceSecrets;

pub(super) fn successor_callbacks<A>(
    publish: impl for<'a> AsyncFnOnce(
        &'a TrialRecord,
        &'a OriginalHarborStep,
        &'a OwnedTaskIdentity,
    ) -> Result<(), StageFailure>,
    prepare: impl AsyncFnOnce(
        PersistenceSecrets,
    ) -> Result<
        (
            A,
            Option<ProviderEnvironmentOverride>,
            CancelLatch,
            Option<ExternalDriverRequest>,
        ),
        StageFailure,
    >,
    run: impl for<'a> AsyncFnOnce(
        &'a mut A,
        Rc<dyn ToolDispatcher>,
        Option<u64>,
        Option<ClockDeadline>,
        Option<String>,
        Option<PreparedExternalDriverCommand>,
        Rc<crate::execution::task_runtime::TaskRuntime>,
    ) -> AgentPhaseOutcome,
    finish: impl for<'a> AsyncFnOnce(A, &'a mut AgentStage) -> Result<(), StageFailure>,
) -> impl StepDriveFactory<Agent = A> {
    SuccessorCallbacks {
        publish: Some(publish),
        prepare: Some(prepare),
        run: Some(run),
        finish: Some(finish),
        agent: std::marker::PhantomData,
    }
}

struct SuccessorCallbacks<A, P, Q, R, S> {
    publish: Option<P>,
    prepare: Option<Q>,
    run: Option<R>,
    finish: Option<S>,
    agent: std::marker::PhantomData<fn() -> A>,
}

impl<A, P, Q, R, S> StepDriveFactory for SuccessorCallbacks<A, P, Q, R, S>
where
    P: for<'a> AsyncFnOnce(
        &'a TrialRecord,
        &'a OriginalHarborStep,
        &'a OwnedTaskIdentity,
    ) -> Result<(), StageFailure>,
    Q: AsyncFnOnce(
        PersistenceSecrets,
    ) -> Result<
        (
            A,
            Option<ProviderEnvironmentOverride>,
            CancelLatch,
            Option<ExternalDriverRequest>,
        ),
        StageFailure,
    >,
    R: for<'a> AsyncFnOnce(
        &'a mut A,
        Rc<dyn ToolDispatcher>,
        Option<u64>,
        Option<ClockDeadline>,
        Option<String>,
        Option<PreparedExternalDriverCommand>,
        Rc<crate::execution::task_runtime::TaskRuntime>,
    ) -> AgentPhaseOutcome,
    S: for<'a> AsyncFnOnce(A, &'a mut AgentStage) -> Result<(), StageFailure>,
{
    type Agent = A;

    fn step_plan(&mut self, _: &BenchmarkStepPlan) -> TrialPlan {
        plan(VerifyMode::Authored)
    }

    fn verification_selection(&mut self, _: &BenchmarkStepPlan) -> StepVerificationSelection {
        StepVerificationSelection::Enabled
    }

    fn step_custody(&mut self, _: &BenchmarkStepPlan) -> Result<std::fs::File, StageFailure> {
        panic!("focused successor test does not drive sealed verification")
    }

    async fn run_initial(
        &mut self,
        _: &BenchmarkStepPlan,
        _: Rc<dyn ToolDispatcher>,
        _: Option<u64>,
        _: Option<ClockDeadline>,
        _: Option<String>,
        _: Option<PreparedExternalDriverCommand>,
        _: Rc<crate::execution::task_runtime::TaskRuntime>,
    ) -> AgentPhaseOutcome {
        panic!("focused successor test cannot run an initial step")
    }

    async fn finish_initial(
        &mut self,
        _: &BenchmarkStepPlan,
        _: &mut AgentStage,
    ) -> Result<(), StageFailure> {
        panic!("focused successor test cannot finalize an initial session")
    }

    async fn publish_completed(
        &mut self,
        _: &BenchmarkStepPlan,
        record: &TrialRecord,
        original: &OriginalHarborStep,
        identity: &OwnedTaskIdentity,
    ) -> Result<(), StageFailure> {
        self.publish.take().unwrap()(record, original, identity).await
    }

    async fn prepare_agent(
        &mut self,
        _: &BenchmarkStepPlan,
        scope: PersistenceSecrets,
    ) -> Result<
        (
            A,
            Option<ProviderEnvironmentOverride>,
            CancelLatch,
            Option<ExternalDriverRequest>,
        ),
        StageFailure,
    > {
        self.prepare.take().unwrap()(scope).await
    }

    async fn run_agent(
        &mut self,
        _: &BenchmarkStepPlan,
        agent: &mut A,
        dispatcher: Rc<dyn ToolDispatcher>,
        wall: Option<u64>,
        deadline: Option<ClockDeadline>,
        instruction: Option<String>,
        terminal: Option<PreparedExternalDriverCommand>,
        runtime: Rc<crate::execution::task_runtime::TaskRuntime>,
    ) -> AgentPhaseOutcome {
        self.run.take().unwrap()(
            agent,
            dispatcher,
            wall,
            deadline,
            instruction,
            terminal,
            runtime,
        )
        .await
    }

    async fn finish_agent(
        &mut self,
        _: &BenchmarkStepPlan,
        agent: A,
        stage: &mut AgentStage,
    ) -> Result<(), StageFailure> {
        self.finish.take().unwrap()(agent, stage).await
    }

    async fn capture_quiesced(
        &mut self,
        _: &BenchmarkStepPlan,
        agent: Option<&mut Self::Agent>,
        capture: crate::runs::trial::QuiescedAgentCapture<'_>,
    ) -> Result<(), StageFailure> {
        assert!(agent.is_some());
        // These focused native successor fixtures have no listener owner.
        assert!(capture.record().artifacts.is_empty());
        assert_eq!(
            capture.verification_selection(),
            StepVerificationSelection::Enabled
        );
        Ok(())
    }

    async fn prepare_verification(
        &mut self,
        _: &BenchmarkStepPlan,
        _: StepVerificationSelection,
        _: &TrialRecord,
    ) -> Result<(), StageFailure> {
        panic!("focused successor test does not drive sealed verification")
    }

    async fn agent_closed(
        &mut self,
        _: &BenchmarkStepPlan,
        _: ClosedAgentForFreshVerify<'_>,
    ) -> Result<(), FreshVerifyPublicationError> {
        panic!("focused successor test does not drive final verification")
    }
}
