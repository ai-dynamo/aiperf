// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Concrete trace-program drivers and lifecycle guards.

use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use async_trait::async_trait;

use crate::graph::driver::{
    TraceDriverCapabilities, TraceDriverContext, TraceDriverError, TraceIdentity,
    TraceStageDirective, TraceStageResult, WorkerIdentity,
};
use crate::graph::supplement::TraceTerminalSupplement;
use aiperf_core::clock::Clock;
use aiperf_core::model::graph::driver::TraceDriverSpec;
use aiperf_core::model::graph::model::GraphTraceProgram;

use crate::graph::tools;
use crate::graph::tools::agent;

#[cfg(test)]
use crate::graph::driver::TraceAgentInvocationContext;
#[cfg(test)]
use aiperf_core::model::graph::model::{GraphRecord, GraphTracePlan, TraceRecord};

const LIFECYCLE_LEASE_CLOSE_TIMEOUT_NS: i64 = 10_000_000_000;

/// Lifecycle driver for one trace program, including optional multi-stage control.
#[async_trait(?Send)]
pub trait TraceProgramDriver {
    /// Open resources that must remain owned for the complete trace program.
    async fn open(
        &mut self,
        _program: &GraphTraceProgram,
        _context: &TraceDriverContext<'_>,
    ) -> Result<(), TraceDriverError> {
        Ok(())
    }

    /// Roll back resources retained by an [`Self::open`] future that placement
    /// cancelled before it returned.
    ///
    /// Implementations that provision external state during open must make this
    /// idempotently release that partial state. Drivers with only stack-owned
    /// opening guards retain the default no-op implementation.
    async fn abort_open(&mut self) -> Result<(), TraceDriverError> {
        Ok(())
    }

    /// Borrow the trace-local tool dispatcher after [`Self::open`].
    fn tool_dispatcher(&self) -> Option<Rc<dyn tools::ToolDispatcher>> {
        None
    }

    /// Return the maximum number of stages this driver may emit for one trace.
    ///
    /// Drivers that retain their single-plan execution return `None` and
    /// continue through [`Self::run`]. A driver that emits stages must provide a
    /// finite bound so placement can enforce it independently.
    fn stage_bound(&self) -> Option<std::num::NonZeroU32> {
        None
    }

    /// Return the validated terminal channels whose completed values placement
    /// must freeze before this driver observes a stage.
    fn terminal_output_channels(&self) -> &[String] {
        &[]
    }

    /// Select the next complete graph stage after any prior observation.
    async fn next_stage(
        &mut self,
        _context: &TraceDriverContext<'_>,
    ) -> Result<Option<TraceStageDirective>, TraceDriverError> {
        Ok(None)
    }

    /// Observe immutable results of the most recently executed stage.
    async fn observe_stage(&mut self, _result: TraceStageResult) -> Result<(), TraceDriverError> {
        Ok(())
    }

    /// Release resources after the profiling graph reaches its terminal path.
    async fn close(&mut self) -> Result<(), TraceDriverError> {
        Ok(())
    }

    /// Run one program and return bounded terminal facts to placement.
    async fn run(
        &mut self,
        program: &GraphTraceProgram,
        context: &TraceDriverContext<'_>,
    ) -> Result<TraceTerminalSupplement, TraceDriverError>;
}

/// Frozen factory for worker-local trace-program drivers.
pub trait TraceProgramDriverFactory: Send + Sync {
    /// Validate the selected mode before environment or worker provisioning.
    fn capabilities(
        &self,
        spec: &TraceDriverSpec,
    ) -> Result<TraceDriverCapabilities, TraceDriverError>;

    /// Create one fresh, non-shared driver for an admitted trace.
    fn create(
        &self,
        worker: WorkerIdentity,
        _trace: &TraceIdentity,
        spec: &TraceDriverSpec,
    ) -> Result<Box<dyn TraceProgramDriver>, TraceDriverError>;
}

/// Stock factory for strict recorded replay.
#[derive(Clone)]
pub struct RecordedReplayTraceProgramDriverFactory {
    agent_loop: Arc<RecordedReplayAgentLoopFactories>,
}

impl RecordedReplayTraceProgramDriverFactory {
    /// Compose the production recorded driver without an agent-selected live turn.
    pub fn recorded_only() -> Self {
        Self {
            agent_loop: Arc::new(RecordedReplayAgentLoopFactories::default()),
        }
    }
}

/// Frozen factories required to compose one recorded agent loop per trace.
pub struct RecordedReplayAgentLoopFactories {
    coordinator: Arc<dyn agent::AgentTurnCoordinatorFactory>,
    response_store: Arc<dyn agent::AgentResponseStoreFactory>,
    trajectory_sink: Arc<dyn agent::AgentTrajectorySinkFactory>,
    invocation_lease: Arc<dyn agent::InvocationLeaseFactoryFactory>,
    lifecycle_lease: Arc<dyn agent::AgentInvocationLeaseFactoryFactory>,
    tool_dispatcher: Arc<dyn tools::ToolDispatcherFactory>,
    tool_decoder: Arc<dyn tools::AgentToolCallDecoderFactory>,
    observation_formatter: Arc<dyn tools::AgentObservationFormatterFactory>,
}

impl Default for RecordedReplayAgentLoopFactories {
    fn default() -> Self {
        Self {
            coordinator: Arc::new(agent::RecordedOnlyAgentTurnCoordinatorFactory),
            response_store: Arc::new(agent::InMemoryAgentResponseStoreFactory),
            trajectory_sink: Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
            invocation_lease: Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
            lifecycle_lease: Arc::new(agent::InMemoryAgentInvocationLeaseFactoryFactory),
            tool_dispatcher: Arc::new(tools::NativeToolDispatcherFactory::default()),
            tool_decoder: Arc::new(tools::RecordedOnlyToolCallDecoderFactory),
            observation_formatter: Arc::new(tools::RecordedOnlyObservationFormatterFactory),
        }
    }
}

impl RecordedReplayAgentLoopFactories {
    /// Freeze every worker-local agent-loop factory used by recorded replay.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        coordinator: Arc<dyn agent::AgentTurnCoordinatorFactory>,
        response_store: Arc<dyn agent::AgentResponseStoreFactory>,
        trajectory_sink: Arc<dyn agent::AgentTrajectorySinkFactory>,
        invocation_lease: Arc<dyn agent::InvocationLeaseFactoryFactory>,
        lifecycle_lease: Arc<dyn agent::AgentInvocationLeaseFactoryFactory>,
        tool_dispatcher: Arc<dyn tools::ToolDispatcherFactory>,
        tool_decoder: Arc<dyn tools::AgentToolCallDecoderFactory>,
        observation_formatter: Arc<dyn tools::AgentObservationFormatterFactory>,
    ) -> Self {
        Self {
            coordinator,
            response_store,
            trajectory_sink,
            invocation_lease,
            lifecycle_lease,
            tool_dispatcher,
            tool_decoder,
            observation_formatter,
        }
    }
}

impl RecordedReplayTraceProgramDriverFactory {
    /// Replace the frozen worker-local agent-loop composition before application setup.
    pub fn with_agent_loop_factories(
        mut self,
        agent_loop: RecordedReplayAgentLoopFactories,
    ) -> Self {
        self.agent_loop = Arc::new(agent_loop);
        self
    }
}

/// Factory for the static graph driver family.
#[derive(Clone, Copy, Debug, Default)]
pub struct StaticGraphTraceProgramDriverFactory;

impl TraceProgramDriverFactory for StaticGraphTraceProgramDriverFactory {
    fn capabilities(
        &self,
        spec: &TraceDriverSpec,
    ) -> Result<TraceDriverCapabilities, TraceDriverError> {
        match spec.kind.as_str() {
            "static_graph" => {
                let capabilities = TraceDriverCapabilities::default();
                capabilities.validate(spec, &spec.kind)?;
                Ok(capabilities)
            }
            _ => Err(TraceDriverError::new(format!(
                "static graph factory cannot create trace driver {:?}",
                spec.kind
            ))),
        }
    }

    fn create(
        &self,
        worker: WorkerIdentity,
        _trace: &TraceIdentity,
        spec: &TraceDriverSpec,
    ) -> Result<Box<dyn TraceProgramDriver>, TraceDriverError> {
        match spec.kind.as_str() {
            "static_graph" => {
                self.capabilities(spec)?;
                Ok(Box::new(StaticGraphTraceProgramDriver { worker }))
            }
            _ => Err(TraceDriverError::new(format!(
                "static graph factory cannot create trace driver {:?}",
                spec.kind
            ))),
        }
    }
}

/// Bounded terminal driver for the static graph family.
struct StaticGraphTraceProgramDriver {
    worker: WorkerIdentity,
}

#[async_trait(?Send)]
impl TraceProgramDriver for StaticGraphTraceProgramDriver {
    async fn run(
        &mut self,
        program: &GraphTraceProgram,
        context: &TraceDriverContext<'_>,
    ) -> Result<TraceTerminalSupplement, TraceDriverError> {
        if !program.driver.is_static_graph() {
            return Err(TraceDriverError::new(
                "static graph driver received another program",
            ));
        }
        Ok(TraceTerminalSupplement::new(
            context.trace.run_id.clone(),
            context.trace.trajectory_id.clone(),
            context.trace.trace_id.clone(),
            self.worker.worker_id,
            "static_graph",
        ))
    }
}

impl TraceProgramDriverFactory for RecordedReplayTraceProgramDriverFactory {
    fn capabilities(
        &self,
        spec: &TraceDriverSpec,
    ) -> Result<TraceDriverCapabilities, TraceDriverError> {
        if spec.kind != "recorded_replay" {
            return Err(TraceDriverError::new(format!(
                "recorded replay factory cannot create trace driver {:?}",
                spec.kind
            )));
        }
        if !spec.data.is_empty() {
            return Err(TraceDriverError::new(
                "trace driver \"recorded_replay\" does not accept driver-specific data",
            ));
        }
        let capabilities = TraceDriverCapabilities {
            has_live_turns: false,
            ..TraceDriverCapabilities::default()
        };
        capabilities.validate(spec, &spec.kind)?;
        Ok(capabilities)
    }

    fn create(
        &self,
        worker: WorkerIdentity,
        trace: &TraceIdentity,
        spec: &TraceDriverSpec,
    ) -> Result<Box<dyn TraceProgramDriver>, TraceDriverError> {
        self.capabilities(spec)?;
        Ok(Box::new(RecordedReplayTraceProgramDriver {
            worker,
            trace: trace.clone(),
            agent_loop: self.agent_loop.clone(),
            opening_session: None,
            session: None,
        }))
    }
}

/// Bounded recorded-replay terminal driver used until placement owns execution.
struct RecordedReplayTraceProgramDriver {
    worker: WorkerIdentity,
    trace: TraceIdentity,
    agent_loop: Arc<RecordedReplayAgentLoopFactories>,
    opening_session: Option<RecordedReplayTraceSession>,
    session: Option<RecordedReplayTraceSession>,
}

struct RecordedReplayTraceSession {
    dispatcher: Rc<dyn tools::ToolDispatcher>,
    lifecycle_lease: LifecycleLeaseGuard,
    clock: Rc<dyn Clock>,
}

/// Ensures the opened lifecycle lease receives cancellation-safe cleanup.
pub struct LifecycleLeaseGuard {
    lease: Box<dyn agent::AgentInvocationLease>,
    close_state: LifecycleLeaseCloseState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LifecycleLeaseCloseState {
    Open,
    Closing,
    Finished,
}

impl LifecycleLeaseGuard {
    /// Adopt an opened lease as this guard's cleanup responsibility.
    pub fn new(lease: Box<dyn agent::AgentInvocationLease>) -> Self {
        Self {
            lease,
            close_state: LifecycleLeaseCloseState::Open,
        }
    }

    /// Borrow the guarded lease immutably.
    pub fn lease(&self) -> &dyn agent::AgentInvocationLease {
        self.lease.as_ref()
    }

    /// Close the lease and disarm the drop fence.
    pub async fn close(&mut self) -> Result<(), agent::AgentLoopError> {
        self.close_state = LifecycleLeaseCloseState::Closing;
        let result = self.lease.close().await;
        self.close_state = LifecycleLeaseCloseState::Finished;
        result
    }
}

impl Drop for LifecycleLeaseGuard {
    fn drop(&mut self) {
        if self.close_state != LifecycleLeaseCloseState::Finished {
            self.lease.close_on_drop();
        }
    }
}

/// Holds ownership while asynchronous lifecycle provisioning can still be cancelled.
pub struct LifecycleOpeningGuard {
    opening: Box<dyn agent::AgentInvocationLeaseOpening>,
    has_transferred_lease: bool,
}

impl LifecycleOpeningGuard {
    /// Adopt an opening operation as this guard's cancellation responsibility.
    pub fn new(opening: Box<dyn agent::AgentInvocationLeaseOpening>) -> Self {
        Self {
            opening,
            has_transferred_lease: false,
        }
    }

    /// Finish provisioning and transfer the opened lease to the caller.
    pub async fn open(
        &mut self,
    ) -> Result<Box<dyn agent::AgentInvocationLease>, agent::AgentLoopError> {
        let lease = self.opening.open().await?;
        self.has_transferred_lease = true;
        Ok(lease)
    }
}

impl Drop for LifecycleOpeningGuard {
    fn drop(&mut self) {
        if !self.has_transferred_lease {
            self.opening.cancel_on_drop();
        }
    }
}

impl RecordedReplayTraceProgramDriver {
    async fn close_opening_session(&mut self) -> Result<(), TraceDriverError> {
        let Some(session) = self.opening_session.as_mut() else {
            return Ok(());
        };
        Self::close_session(&self.trace, session).await?;
        self.opening_session.take();
        Ok(())
    }

    async fn close_session(
        trace: &TraceIdentity,
        session: &mut RecordedReplayTraceSession,
    ) -> Result<(), TraceDriverError> {
        let close_dispatcher = session.dispatcher.close_trace(trace).await;
        let close_lease = {
            let close = session.lifecycle_lease.close();
            tokio::pin!(close);
            let timeout = session
                .clock
                .clone()
                .sleep(LIFECYCLE_LEASE_CLOSE_TIMEOUT_NS);
            tokio::pin!(timeout);
            tokio::select! {
                biased;
                result = &mut close => result,
                () = &mut timeout => Err(agent::AgentLoopError::new(
                    "recorded replay lifecycle teardown timed out after 10 seconds",
                )),
            }
        };
        match (close_dispatcher, close_lease) {
            (Err(error), _) => Err(TraceDriverError::new(error.to_string())),
            (Ok(()), Err(error)) => Err(TraceDriverError::new(error.to_string())),
            (Ok(()), Ok(())) => Ok(()),
        }
    }
}

#[async_trait(?Send)]
impl TraceProgramDriver for RecordedReplayTraceProgramDriver {
    async fn open(
        &mut self,
        program: &GraphTraceProgram,
        context: &TraceDriverContext<'_>,
    ) -> Result<(), TraceDriverError> {
        if self.opening_session.is_some() || self.session.is_some() {
            return Err(TraceDriverError::new(
                "recorded replay trace session is already opening or open",
            ));
        }
        if program.driver.kind != "recorded_replay" || self.trace != *context.trace {
            return Err(TraceDriverError::new(
                "recorded replay driver received another program",
            ));
        }
        let invocation = agent::AgentInvocationIdentity {
            run_id: self.trace.run_id.clone(),
            trajectory_id: self.trace.trajectory_id.clone(),
            invocation_id: format!("{}::root", self.trace.trace_id),
            parent_invocation_id: None,
        };
        let environment = program
            .environment
            .as_ref()
            .map(tools::ResolvedTraceEnvironment::from_spec)
            .transpose()
            .map_err(|error| TraceDriverError::tool_environment(error.to_string()))?;
        let execution = context.execution.as_ref().ok_or_else(|| {
            TraceDriverError::new("recorded replay trace-open requires worker execution context")
        })?;
        let dispatcher = self
            .agent_loop
            .tool_dispatcher
            .create(&self.trace.trace_id)
            .map_err(|error| TraceDriverError::tool_environment(error.to_string()))?;
        let factory = self
            .agent_loop
            .lifecycle_lease
            .create(&self.trace.trace_id, dispatcher.clone())
            .map_err(|error| TraceDriverError::new(error.to_string()))?;
        let mut opening = LifecycleOpeningGuard::new(
            factory
                .begin_open(
                    &agent::AgentInvocationRequest {
                        identity: invocation,
                        environment: agent::AgentInvocationEnvironment::Isolated,
                        workspace: agent::AgentInvocationWorkspace::Root,
                    },
                    None,
                )
                .map_err(|error| TraceDriverError::new(error.to_string()))?,
        );
        let lease = opening
            .open()
            .await
            .map_err(|error| TraceDriverError::new(error.to_string()))?;
        self.opening_session = Some(RecordedReplayTraceSession {
            dispatcher,
            lifecycle_lease: LifecycleLeaseGuard::new(lease),
            clock: execution.clock.clone(),
        });
        let opened = {
            let session = self.opening_session.as_ref().ok_or_else(|| {
                TraceDriverError::new("recorded replay trace lost its opening session")
            })?;
            session
                .dispatcher
                .open_trace(tools::TraceOpenContext {
                    trace: &self.trace,
                    environment: environment.as_ref(),
                    workspace: environment
                        .as_ref()
                        .map(|environment| &environment.workspace),
                    clock: execution.clock,
                    segments: execution.segments,
                    invocation: execution.invocation,
                })
                .await
        };
        let opened = opened.map_err(|error| TraceDriverError::tool_environment(error.to_string()));
        if let Err(error) = opened {
            let _ = self.close_opening_session().await;
            return Err(error);
        }
        self.session = self.opening_session.take();
        Ok(())
    }

    async fn abort_open(&mut self) -> Result<(), TraceDriverError> {
        self.close_opening_session().await
    }

    fn tool_dispatcher(&self) -> Option<Rc<dyn tools::ToolDispatcher>> {
        self.session
            .as_ref()
            .map(|session| session.lifecycle_lease.lease().dispatcher())
    }

    async fn close(&mut self) -> Result<(), TraceDriverError> {
        let Some(session) = self.session.as_mut() else {
            return Ok(());
        };
        Self::close_session(&self.trace, session).await?;
        self.session.take();
        Ok(())
    }

    async fn run(
        &mut self,
        program: &GraphTraceProgram,
        context: &TraceDriverContext<'_>,
    ) -> Result<TraceTerminalSupplement, TraceDriverError> {
        if program.driver.kind != "recorded_replay" {
            return Err(TraceDriverError::new(
                "recorded replay driver received another program",
            ));
        }
        if self.trace != *context.trace {
            return Err(TraceDriverError::new(
                "recorded replay driver cannot run a different trace invocation",
            ));
        }
        let invocation = agent::AgentInvocationIdentity {
            run_id: self.trace.run_id.clone(),
            trajectory_id: self.trace.trajectory_id.clone(),
            invocation_id: format!("{}::root", self.trace.trace_id),
            parent_invocation_id: None,
        };
        let coordinator_spec = agent::AgentTurnCoordinatorSpec {
            kind: "recorded_only".into(),
            data: BTreeMap::new(),
        };
        let mut coordinator = self
            .agent_loop
            .coordinator
            .create(&invocation, &coordinator_spec)
            .map_err(|error| TraceDriverError::new(error.to_string()))?;
        let mut response_store = self
            .agent_loop
            .response_store
            .create(&self.trace.trace_id)
            .map_err(|error| TraceDriverError::new(error.to_string()))?;
        let mut trajectory_sink = self
            .agent_loop
            .trajectory_sink
            .create(
                &self.trace.run_id,
                &self.trace.trajectory_id,
                &invocation.invocation_id,
            )
            .map_err(|error| TraceDriverError::new(error.to_string()))?;
        let invocation_lease = self
            .agent_loop
            .invocation_lease
            .create(&self.trace.trace_id)
            .map_err(|error| TraceDriverError::new(error.to_string()))?;
        let tool_dispatcher = self
            .agent_loop
            .tool_dispatcher
            .create(&self.trace.trace_id)
            .map_err(|error| TraceDriverError::new(error.to_string()))?;
        let lifecycle_lease_factory = self
            .agent_loop
            .lifecycle_lease
            .create(&self.trace.trace_id, tool_dispatcher)
            .map_err(|error| TraceDriverError::new(error.to_string()))?;
        let lifecycle_request = agent::AgentInvocationRequest {
            identity: invocation.clone(),
            environment: agent::AgentInvocationEnvironment::Isolated,
            workspace: agent::AgentInvocationWorkspace::Root,
        };
        let lifecycle_opening = lifecycle_lease_factory
            .begin_open(&lifecycle_request, None)
            .map_err(|error| TraceDriverError::new(error.to_string()))?;
        let mut lifecycle_opening = LifecycleOpeningGuard::new(lifecycle_opening);
        let lifecycle_lease = lifecycle_opening
            .open()
            .await
            .map_err(|error| TraceDriverError::new(error.to_string()))?;
        let mut lifecycle_lease = LifecycleLeaseGuard::new(lifecycle_lease);
        let tool_decoder = match self.agent_loop.tool_decoder.create(&self.trace.trace_id) {
            Ok(decoder) => decoder,
            Err(error) => {
                let _ = lifecycle_lease.close().await;
                return Err(TraceDriverError::new(error.to_string()));
            }
        };
        let observation_formatter = match self
            .agent_loop
            .observation_formatter
            .create(&self.trace.trace_id)
        {
            Ok(formatter) => formatter,
            Err(error) => {
                let _ = lifecycle_lease.close().await;
                return Err(TraceDriverError::new(error.to_string()));
            }
        };
        let trajectory = coordinator
            .run(
                response_store.as_mut(),
                trajectory_sink.as_mut(),
                invocation_lease.as_ref(),
                lifecycle_lease.lease(),
                tool_decoder.as_ref(),
                observation_formatter.as_ref(),
            )
            .await;
        let close_result = lifecycle_lease.close().await;
        let trajectory = trajectory.map_err(|error| TraceDriverError::new(error.to_string()))?;
        close_result.map_err(|error| TraceDriverError::new(error.to_string()))?;
        if trajectory.run_id != self.trace.run_id
            || trajectory.trajectory_id != self.trace.trajectory_id
            || trajectory.invocation_id != invocation.invocation_id
        {
            return Err(TraceDriverError::new(
                "recorded replay trajectory sink returned mismatched identities",
            ));
        }
        Ok(TraceTerminalSupplement::new(
            context.trace.run_id.clone(),
            context.trace.trajectory_id.clone(),
            context.trace.trace_id.clone(),
            self.worker.worker_id,
            "recorded_replay",
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use bytes::Bytes;

    use super::*;

    struct CountingCoordinatorFactory {
        calls: Arc<AtomicUsize>,
        identities: Arc<Mutex<Vec<String>>>,
    }

    impl agent::AgentTurnCoordinatorFactory for CountingCoordinatorFactory {
        fn create(
            &self,
            invocation: &agent::AgentInvocationIdentity,
            spec: &agent::AgentTurnCoordinatorSpec,
        ) -> Result<Box<dyn agent::AgentTurnCoordinator>, agent::AgentLoopError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.identities
                .lock()
                .expect("test factory identity log is available")
                .push(invocation.invocation_id.clone());
            crate::graph::tools::test_support::StaticAgentTurnCoordinatorFactory::default()
                .create(invocation, spec)
        }
    }

    struct CountingResponseStoreFactory {
        calls: Arc<AtomicUsize>,
        identities: Arc<Mutex<Vec<String>>>,
    }

    impl agent::AgentResponseStoreFactory for CountingResponseStoreFactory {
        fn create(
            &self,
            trace_id: &str,
        ) -> Result<Box<dyn agent::AgentResponseStore>, agent::AgentResponseStoreError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.identities
                .lock()
                .expect("test factory identity log is available")
                .push(trace_id.into());
            agent::InMemoryAgentResponseStoreFactory.create(trace_id)
        }
    }

    struct CountingTrajectorySinkFactory {
        calls: Arc<AtomicUsize>,
        identities: Arc<Mutex<Vec<String>>>,
    }

    impl agent::AgentTrajectorySinkFactory for CountingTrajectorySinkFactory {
        fn create(
            &self,
            run_id: &str,
            trajectory_id: &str,
            invocation_id: &str,
        ) -> Result<Box<dyn agent::AgentTrajectorySink>, agent::AgentTrajectoryError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.identities
                .lock()
                .expect("test factory identity log is available")
                .push(format!("{run_id}/{trajectory_id}/{invocation_id}"));
            agent::InMemoryAgentTrajectorySinkFactory.create(run_id, trajectory_id, invocation_id)
        }
    }

    struct CountingLeaseFactoryFactory {
        calls: Arc<AtomicUsize>,
        identities: Arc<Mutex<Vec<String>>>,
    }

    impl agent::InvocationLeaseFactoryFactory for CountingLeaseFactoryFactory {
        fn create(
            &self,
            trace_id: &str,
        ) -> Result<Box<dyn agent::InvocationLeaseFactory>, agent::AgentLoopError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.identities
                .lock()
                .expect("test factory identity log is available")
                .push(trace_id.into());
            agent::InMemoryInvocationLeaseFactoryFactory.create(trace_id)
        }
    }

    struct CountingToolDispatcherFactory {
        calls: Arc<AtomicUsize>,
        identities: Arc<Mutex<Vec<String>>>,
    }

    impl tools::ToolDispatcherFactory for CountingToolDispatcherFactory {
        fn create(
            &self,
            trace_id: &str,
        ) -> Result<Rc<dyn tools::ToolDispatcher>, tools::ToolDispatchError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.identities
                .lock()
                .expect("test factory identity log is available")
                .push(trace_id.into());
            crate::graph::tools::test_support::InMemoryToolDispatcherFactory.create(trace_id)
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct OwnedTraceOpenContext {
        environment: Option<tools::ResolvedTraceEnvironment>,
        workspace: Option<tools::WorkspaceSpec>,
        run_label: String,
        clock_ns: i64,
        segment_count: usize,
    }

    struct RecordingOpenContextDispatcher {
        contexts: Arc<Mutex<Vec<OwnedTraceOpenContext>>>,
    }

    #[async_trait(?Send)]
    impl tools::ToolDispatcher for RecordingOpenContextDispatcher {
        async fn open_trace(
            &self,
            context: tools::TraceOpenContext<'_>,
        ) -> Result<(), tools::ToolDispatchError> {
            self.contexts
                .lock()
                .expect("test open-context log is available")
                .push(OwnedTraceOpenContext {
                    environment: context.environment.cloned(),
                    workspace: context.workspace.cloned(),
                    run_label: context.invocation.cleanup_label().to_owned(),
                    clock_ns: context.clock.now_ns(),
                    segment_count: context.segments.len(),
                });
            Ok(())
        }

        async fn dispatch(
            &self,
            request: tools::ToolDispatchRequest,
            _context: &tools::ToolDispatchContext,
        ) -> Result<tools::ToolDispatchResult, tools::ToolDispatchError> {
            Ok(tools::ToolDispatchResult::completed(
                request.call_id,
                0,
                Bytes::new(),
            ))
        }

        async fn close_trace(
            &self,
            _trace: &TraceIdentity,
        ) -> Result<(), tools::ToolDispatchError> {
            Ok(())
        }
    }

    struct RecordingOpenContextDispatcherFactory {
        contexts: Arc<Mutex<Vec<OwnedTraceOpenContext>>>,
    }

    impl tools::ToolDispatcherFactory for RecordingOpenContextDispatcherFactory {
        fn create(
            &self,
            _trace_id: &str,
        ) -> Result<Rc<dyn tools::ToolDispatcher>, tools::ToolDispatchError> {
            Ok(Rc::new(RecordingOpenContextDispatcher {
                contexts: self.contexts.clone(),
            }))
        }
    }

    #[derive(Clone, Copy)]
    enum OpeningDispatcherBehavior {
        Error,
        Pending,
    }

    struct OpeningDispatcherFactory {
        events: Arc<Mutex<Vec<&'static str>>>,
        behavior: OpeningDispatcherBehavior,
    }

    impl tools::ToolDispatcherFactory for OpeningDispatcherFactory {
        fn create(
            &self,
            _trace_id: &str,
        ) -> Result<Rc<dyn tools::ToolDispatcher>, tools::ToolDispatchError> {
            Ok(Rc::new(OpeningDispatcher {
                events: self.events.clone(),
                behavior: self.behavior,
            }))
        }
    }

    struct OpeningDispatcher {
        events: Arc<Mutex<Vec<&'static str>>>,
        behavior: OpeningDispatcherBehavior,
    }

    #[async_trait(?Send)]
    impl tools::ToolDispatcher for OpeningDispatcher {
        async fn open_trace(
            &self,
            _context: tools::TraceOpenContext<'_>,
        ) -> Result<(), tools::ToolDispatchError> {
            self.events
                .lock()
                .expect("opening-dispatcher event log is available")
                .push("dispatcher:open");
            match self.behavior {
                OpeningDispatcherBehavior::Error => {
                    Err(tools::ToolDispatchError::new("dispatcher open failed"))
                }
                OpeningDispatcherBehavior::Pending => std::future::pending().await,
            }
        }

        async fn dispatch(
            &self,
            _request: tools::ToolDispatchRequest,
            _context: &tools::ToolDispatchContext,
        ) -> Result<tools::ToolDispatchResult, tools::ToolDispatchError> {
            Err(tools::ToolDispatchError::new(
                "opening dispatcher must not execute tools",
            ))
        }

        async fn close_trace(
            &self,
            _trace: &TraceIdentity,
        ) -> Result<(), tools::ToolDispatchError> {
            self.events
                .lock()
                .expect("opening-dispatcher event log is available")
                .push("dispatcher:close");
            Ok(())
        }
    }

    struct CountingToolDecoderFactory {
        calls: Arc<AtomicUsize>,
        identities: Arc<Mutex<Vec<String>>>,
    }

    impl tools::AgentToolCallDecoderFactory for CountingToolDecoderFactory {
        fn create(
            &self,
            trace_id: &str,
        ) -> Result<Box<dyn tools::AgentToolCallDecoder>, tools::ToolDispatchError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.identities
                .lock()
                .expect("test factory identity log is available")
                .push(trace_id.into());
            crate::graph::tools::test_support::InMemoryAgentToolCallDecoderFactory.create(trace_id)
        }
    }

    struct CountingObservationFormatterFactory {
        calls: Arc<AtomicUsize>,
        identities: Arc<Mutex<Vec<String>>>,
    }

    impl tools::AgentObservationFormatterFactory for CountingObservationFormatterFactory {
        fn create(
            &self,
            trace_id: &str,
        ) -> Result<Box<dyn tools::AgentObservationFormatter>, tools::ToolDispatchError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.identities
                .lock()
                .expect("test factory identity log is available")
                .push(trace_id.into());
            crate::graph::tools::test_support::InMemoryAgentObservationFormatterFactory
                .create(trace_id)
        }
    }

    #[derive(Default)]
    struct LifecycleCounts {
        created: AtomicUsize,
        opened: AtomicUsize,
        closed: AtomicUsize,
        requests: Mutex<Vec<agent::AgentInvocationRequest>>,
    }

    struct RecordingLifecycleLeaseFactoryFactory(Arc<LifecycleCounts>);

    impl agent::AgentInvocationLeaseFactoryFactory for RecordingLifecycleLeaseFactoryFactory {
        fn create(
            &self,
            _trace_id: &str,
            _root_dispatcher: Rc<dyn tools::ToolDispatcher>,
        ) -> Result<Box<dyn agent::AgentInvocationLeaseFactory>, agent::AgentLoopError> {
            self.0.created.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(RecordingLifecycleLeaseFactory(self.0.clone())))
        }
    }

    struct RecordingLifecycleLeaseFactory(Arc<LifecycleCounts>);

    impl agent::AgentInvocationLeaseFactory for RecordingLifecycleLeaseFactory {
        fn begin_open(
            &self,
            request: &agent::AgentInvocationRequest,
            _parent: Option<&dyn agent::AgentInvocationLease>,
        ) -> Result<Box<dyn agent::AgentInvocationLeaseOpening>, agent::AgentLoopError> {
            self.0.opened.fetch_add(1, Ordering::SeqCst);
            self.0
                .requests
                .lock()
                .expect("test lifecycle request log is available")
                .push(request.clone());
            Ok(Box::new(RecordingLifecycleOpening(Some(Box::new(
                RecordingLifecycleLease(self.0.clone()),
            )))))
        }
    }

    struct RecordingLifecycleOpening(Option<Box<dyn agent::AgentInvocationLease>>);

    #[async_trait(?Send)]
    impl agent::AgentInvocationLeaseOpening for RecordingLifecycleOpening {
        async fn open(
            &mut self,
        ) -> Result<Box<dyn agent::AgentInvocationLease>, agent::AgentLoopError> {
            self.0.take().ok_or_else(|| {
                agent::AgentLoopError::new("test lifecycle opening was already consumed")
            })
        }

        fn cancel_on_drop(&mut self) {
            if let Some(mut lease) = self.0.take() {
                lease.close_on_drop();
            }
        }
    }

    struct RecordingLifecycleLease(Arc<LifecycleCounts>);

    #[async_trait(?Send)]
    impl agent::AgentInvocationLease for RecordingLifecycleLease {
        fn dispatcher(&self) -> Rc<dyn tools::ToolDispatcher> {
            Rc::new(
                crate::graph::tools::test_support::InMemoryToolDispatcher::from_results([
                    tools::ToolDispatchResult::completed("call-1", 0, Bytes::from_static(b"ok")),
                ]),
            )
        }

        fn close_on_drop(&mut self) {
            self.0.closed.fetch_add(1, Ordering::SeqCst);
        }

        async fn close(&mut self) -> Result<(), agent::AgentLoopError> {
            self.close_on_drop();
            Ok(())
        }
    }

    struct SingleToolDecoderFactory;

    impl tools::AgentToolCallDecoderFactory for SingleToolDecoderFactory {
        fn create(
            &self,
            _trace_id: &str,
        ) -> Result<Box<dyn tools::AgentToolCallDecoder>, tools::ToolDispatchError> {
            Ok(Box::new(
                crate::graph::tools::test_support::InMemoryAgentToolCallDecoder::from_call_batches(
                    [vec![tools::AgentToolCall {
                        call_id: "call-1".into(),
                        command: "echo test".into(),
                    }]],
                ),
            ))
        }
    }

    struct FailingToolDecoderFactory;

    impl tools::AgentToolCallDecoderFactory for FailingToolDecoderFactory {
        fn create(
            &self,
            _trace_id: &str,
        ) -> Result<Box<dyn tools::AgentToolCallDecoder>, tools::ToolDispatchError> {
            Err(tools::ToolDispatchError::new("decoder factory failed"))
        }
    }

    struct FailingObservationFormatterFactory;

    impl tools::AgentObservationFormatterFactory for FailingObservationFormatterFactory {
        fn create(
            &self,
            _trace_id: &str,
        ) -> Result<Box<dyn tools::AgentObservationFormatter>, tools::ToolDispatchError> {
            Err(tools::ToolDispatchError::new("formatter factory failed"))
        }
    }

    struct BlockingCoordinatorFactory;

    impl agent::AgentTurnCoordinatorFactory for BlockingCoordinatorFactory {
        fn create(
            &self,
            _invocation: &agent::AgentInvocationIdentity,
            _spec: &agent::AgentTurnCoordinatorSpec,
        ) -> Result<Box<dyn agent::AgentTurnCoordinator>, agent::AgentLoopError> {
            Ok(Box::new(BlockingCoordinator))
        }
    }

    struct BlockingCoordinator;

    #[async_trait(?Send)]
    impl agent::AgentTurnCoordinator for BlockingCoordinator {
        async fn run(
            &mut self,
            _response_store: &mut dyn agent::AgentResponseStore,
            _trajectory: &mut dyn agent::AgentTrajectorySink,
            _leases: &dyn agent::InvocationLeaseFactory,
            _invocation_lease: &dyn agent::AgentInvocationLease,
            _decoder: &dyn tools::AgentToolCallDecoder,
            _formatter: &dyn tools::AgentObservationFormatter,
        ) -> Result<agent::AgentTrajectory, agent::AgentLoopError> {
            std::future::pending().await
        }
    }

    struct SuspendingLifecycleLeaseFactoryFactory(Arc<LifecycleCounts>);

    impl agent::AgentInvocationLeaseFactoryFactory for SuspendingLifecycleLeaseFactoryFactory {
        fn create(
            &self,
            _trace_id: &str,
            _root_dispatcher: Rc<dyn tools::ToolDispatcher>,
        ) -> Result<Box<dyn agent::AgentInvocationLeaseFactory>, agent::AgentLoopError> {
            self.0.created.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(SuspendingLifecycleLeaseFactory(self.0.clone())))
        }
    }

    struct SuspendingLifecycleLeaseFactory(Arc<LifecycleCounts>);

    impl agent::AgentInvocationLeaseFactory for SuspendingLifecycleLeaseFactory {
        fn begin_open(
            &self,
            _request: &agent::AgentInvocationRequest,
            _parent: Option<&dyn agent::AgentInvocationLease>,
        ) -> Result<Box<dyn agent::AgentInvocationLeaseOpening>, agent::AgentLoopError> {
            self.0.opened.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(SuspendingLifecycleOpening(self.0.clone())))
        }
    }

    struct SuspendingLifecycleOpening(Arc<LifecycleCounts>);

    #[async_trait(?Send)]
    impl agent::AgentInvocationLeaseOpening for SuspendingLifecycleOpening {
        async fn open(
            &mut self,
        ) -> Result<Box<dyn agent::AgentInvocationLease>, agent::AgentLoopError> {
            std::future::pending().await
        }

        fn cancel_on_drop(&mut self) {
            self.0.closed.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct FailingCloseLease(Arc<LifecycleCounts>);

    #[async_trait(?Send)]
    impl agent::AgentInvocationLease for FailingCloseLease {
        fn dispatcher(&self) -> Rc<dyn tools::ToolDispatcher> {
            Rc::new(crate::graph::tools::test_support::InMemoryToolDispatcher::default())
        }

        fn close_on_drop(&mut self) {
            self.0.closed.fetch_add(1, Ordering::SeqCst);
        }

        async fn close(&mut self) -> Result<(), agent::AgentLoopError> {
            self.0.closed.fetch_add(1, Ordering::SeqCst);
            Err(agent::AgentLoopError::new("close failed"))
        }
    }

    fn recorded_program(trace_id: &str) -> GraphTraceProgram {
        let mut program = GraphTraceProgram::static_graph(GraphTracePlan {
            graph: GraphRecord::default(),
            trace: TraceRecord {
                id: trace_id.into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        });
        program.driver = TraceDriverSpec::recorded_replay();
        program
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stock_recorded_driver_refuses_live_turns_and_fake_decoding() {
        let factories = RecordedReplayAgentLoopFactories::default();
        let identity = agent::AgentInvocationIdentity {
            run_id: "run-stock".into(),
            trajectory_id: "trajectory-stock".into(),
            invocation_id: "trace-stock::root".into(),
            parent_invocation_id: None,
        };
        let spec = agent::AgentTurnCoordinatorSpec {
            kind: "recorded_only".into(),
            data: BTreeMap::new(),
        };
        let mut coordinator = factories
            .coordinator
            .create(&identity, &spec)
            .expect("stock coordinator accepts only the recorded-only selection");
        assert!(coordinator.next_live_turn().await.is_err());
        assert!(
            factories
                .coordinator
                .create(
                    &identity,
                    &agent::AgentTurnCoordinatorSpec {
                        kind: "static".into(),
                        data: BTreeMap::new(),
                    },
                )
                .err()
                .is_some()
        );
        let decoder = factories.tool_decoder.create("trace-stock").unwrap();
        assert!(
            decoder
                .decode(&Bytes::from_static(b"live tool call"))
                .is_err()
        );
        let formatter = factories
            .observation_formatter
            .create("trace-stock")
            .unwrap();
        assert!(formatter.format(&[], &[]).is_err());
        let capabilities = RecordedReplayTraceProgramDriverFactory::recorded_only()
            .capabilities(&TraceDriverSpec::recorded_replay())
            .unwrap();
        assert!(!capabilities.has_live_turns);
        assert!(!capabilities.has_response_reuse);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recorded_driver_opens_tools_with_the_program_environment_and_workspace() {
        let contexts = Arc::new(Mutex::new(Vec::new()));
        let lifecycle = Arc::new(LifecycleCounts::default());
        let factory = RecordedReplayTraceProgramDriverFactory::recorded_only()
            .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
                Arc::new(
                    crate::graph::tools::test_support::StaticAgentTurnCoordinatorFactory::default(),
                ),
                Arc::new(agent::InMemoryAgentResponseStoreFactory),
                Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
                Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
                Arc::new(RecordingLifecycleLeaseFactoryFactory(lifecycle)),
                Arc::new(RecordingOpenContextDispatcherFactory {
                    contexts: contexts.clone(),
                }),
                Arc::new(crate::graph::tools::test_support::InMemoryAgentToolCallDecoderFactory),
                Arc::new(
                    crate::graph::tools::test_support::InMemoryAgentObservationFormatterFactory,
                ),
            ));
        let trace = TraceIdentity {
            run_id: "run-environment".into(),
            trajectory_id: "trajectory-environment".into(),
            trace_id: "trace-environment".into(),
        };
        let workspace = tools::WorkspaceSpec::image_native(
            "/testbed",
            vec!["bash".into(), "-c".into()],
            60_000_000_000,
        );
        let environment = tools::ResolvedTraceEnvironment {
            kind: tools::EnvironmentRecipe::SweBench,
            backend: tools::ToolExecutionBackend::Docker,
            image: "swebench/task:latest".into(),
            platform: None,
            workspace: workspace.clone(),
            lifecycle: tools::ContainerLifecycleBounds::default(),
            user: None,
            environment: std::collections::BTreeMap::new(),
            resources: None,
            network: tools::RestoredNetwork::Disabled,
        };
        let mut program = recorded_program(&trace.trace_id);
        program.environment = Some(environment.to_spec().expect("environment serializes"));
        let mut driver = factory
            .create(WorkerIdentity { worker_id: 0 }, &trace, &program.driver)
            .expect("recorded replay driver is created");

        let clock: Rc<dyn aiperf_core::clock::Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let segments = aiperf_core::segment_store::LayeredSegmentStore::default();
        let replay_label = "persisted-environment-run";
        let invocation = TraceAgentInvocationContext::from_replay_label(replay_label, &trace, 0);
        driver
            .open(
                &program,
                &TraceDriverContext::for_execution(&trace, &clock, &segments, &invocation),
            )
            .await
            .expect("trace environment opens");
        driver.close().await.expect("trace environment closes");

        assert_eq!(
            contexts
                .lock()
                .expect("test open-context log is available")
                .as_slice(),
            [OwnedTraceOpenContext {
                environment: Some(environment),
                workspace: Some(workspace),
                run_label: "persisted-environment-run".into(),
                clock_ns: 0,
                segment_count: 0,
            }]
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stock_recorded_dispatcher_rejects_a_workspace_other_than_the_resolved_recipe() {
        let factories = RecordedReplayAgentLoopFactories::default();
        let dispatcher = factories
            .tool_dispatcher
            .create("trace-stock-environment")
            .expect("stock dispatcher is registered");
        let trace = TraceIdentity {
            run_id: "run-stock-environment".into(),
            trajectory_id: "trajectory-stock-environment".into(),
            trace_id: "trace-stock-environment".into(),
        };
        let environment = tools::ResolvedTraceEnvironment {
            kind: tools::EnvironmentRecipe::SweBench,
            backend: tools::ToolExecutionBackend::Docker,
            image: "swebench/task:latest".into(),
            platform: None,
            workspace: tools::WorkspaceSpec::image_native(
                "/testbed",
                vec!["bash".into(), "-c".into()],
                60_000_000_000,
            ),
            lifecycle: tools::ContainerLifecycleBounds::default(),
            user: None,
            environment: std::collections::BTreeMap::new(),
            resources: None,
            network: tools::RestoredNetwork::Disabled,
        };
        let wrong_workspace = tools::WorkspaceSpec::image_native(
            "/workspace",
            vec!["bash".into(), "-lc".into()],
            30_000_000_000,
        );
        let clock: Rc<dyn aiperf_core::clock::Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let segments = aiperf_core::segment_store::LayeredSegmentStore::default();
        let replay_label = "persisted-stock-environment-run";
        let invocation = TraceAgentInvocationContext::from_replay_label(replay_label, &trace, 0);

        let error = dispatcher
            .open_trace(tools::TraceOpenContext {
                trace: &trace,
                environment: Some(&environment),
                workspace: Some(&wrong_workspace),
                clock: &clock,
                segments: &segments,
                invocation: &invocation,
            })
            .await
            .expect_err("stock composition must not substitute another workspace");

        assert!(error.to_string().contains("does not match"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recorded_replay_driver_composes_fresh_agent_loop_factories_per_trace() {
        let coordinator = Arc::new(AtomicUsize::new(0));
        let response_store = Arc::new(AtomicUsize::new(0));
        let trajectory_sink = Arc::new(AtomicUsize::new(0));
        let invocation_lease = Arc::new(AtomicUsize::new(0));
        let tool_dispatcher = Arc::new(AtomicUsize::new(0));
        let tool_decoder = Arc::new(AtomicUsize::new(0));
        let observation_formatter = Arc::new(AtomicUsize::new(0));
        let lifecycle_lease = Arc::new(LifecycleCounts::default());
        let coordinator_identities = Arc::new(Mutex::new(Vec::new()));
        let response_store_identities = Arc::new(Mutex::new(Vec::new()));
        let trajectory_sink_identities = Arc::new(Mutex::new(Vec::new()));
        let invocation_lease_identities = Arc::new(Mutex::new(Vec::new()));
        let tool_dispatcher_identities = Arc::new(Mutex::new(Vec::new()));
        let tool_decoder_identities = Arc::new(Mutex::new(Vec::new()));
        let observation_formatter_identities = Arc::new(Mutex::new(Vec::new()));
        let factory = RecordedReplayTraceProgramDriverFactory::recorded_only()
            .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
                Arc::new(CountingCoordinatorFactory {
                    calls: coordinator.clone(),
                    identities: coordinator_identities.clone(),
                }),
                Arc::new(CountingResponseStoreFactory {
                    calls: response_store.clone(),
                    identities: response_store_identities.clone(),
                }),
                Arc::new(CountingTrajectorySinkFactory {
                    calls: trajectory_sink.clone(),
                    identities: trajectory_sink_identities.clone(),
                }),
                Arc::new(CountingLeaseFactoryFactory {
                    calls: invocation_lease.clone(),
                    identities: invocation_lease_identities.clone(),
                }),
                Arc::new(RecordingLifecycleLeaseFactoryFactory(
                    lifecycle_lease.clone(),
                )),
                Arc::new(CountingToolDispatcherFactory {
                    calls: tool_dispatcher.clone(),
                    identities: tool_dispatcher_identities.clone(),
                }),
                Arc::new(CountingToolDecoderFactory {
                    calls: tool_decoder.clone(),
                    identities: tool_decoder_identities.clone(),
                }),
                Arc::new(CountingObservationFormatterFactory {
                    calls: observation_formatter.clone(),
                    identities: observation_formatter_identities.clone(),
                }),
            ));
        let traces = [
            TraceIdentity {
                run_id: "run-a".into(),
                trajectory_id: "trajectory-a".into(),
                trace_id: "trace-a".into(),
            },
            TraceIdentity {
                run_id: "run-b".into(),
                trajectory_id: "trajectory-b".into(),
                trace_id: "trace-b".into(),
            },
        ];
        let mut supplements = Vec::new();
        for trace in &traces {
            let program = recorded_program(&trace.trace_id);
            let mut driver = factory
                .create(WorkerIdentity { worker_id: 0 }, trace, &program.driver)
                .expect("recorded replay driver is created");
            supplements.push(
                driver
                    .run(&program, &TraceDriverContext::metadata_only(trace))
                    .await
                    .expect("recorded replay runs its frozen agent loop"),
            );
        }

        for calls in [
            &coordinator,
            &response_store,
            &trajectory_sink,
            &invocation_lease,
            &tool_dispatcher,
            &tool_decoder,
            &observation_formatter,
        ] {
            assert_eq!(calls.load(Ordering::SeqCst), 2);
        }
        assert_eq!(lifecycle_lease.created.load(Ordering::SeqCst), 2);
        assert_eq!(lifecycle_lease.opened.load(Ordering::SeqCst), 2);
        assert_eq!(lifecycle_lease.closed.load(Ordering::SeqCst), 2);
        for identities in [
            &coordinator_identities,
            &response_store_identities,
            &trajectory_sink_identities,
            &invocation_lease_identities,
            &tool_dispatcher_identities,
            &tool_decoder_identities,
            &observation_formatter_identities,
        ] {
            let identities = identities
                .lock()
                .expect("test factory identity log is available");
            assert_eq!(identities.len(), 2);
            assert_ne!(identities[0], identities[1]);
        }
        let lifecycle_requests = lifecycle_lease
            .requests
            .lock()
            .expect("test lifecycle request log is available");
        assert_eq!(lifecycle_requests.len(), 2);
        assert_ne!(
            lifecycle_requests[0].identity.invocation_id,
            lifecycle_requests[1].identity.invocation_id
        );
        assert_ne!(supplements[0].trace_id, supplements[1].trace_id);
        assert_ne!(supplements[0].trajectory_id, supplements[1].trajectory_id);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recorded_replay_driver_opens_and_closes_one_isolated_lifecycle_lease() {
        let lifecycle = Arc::new(LifecycleCounts::default());
        let factory = RecordedReplayTraceProgramDriverFactory::recorded_only()
            .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
                Arc::new(
                    crate::graph::tools::test_support::StaticAgentTurnCoordinatorFactory::new([
                        crate::graph::tools::test_support::AgentTurn::new(
                            crate::graph::tools::test_support::ResponseSelection::Inline {
                                source: agent::AgentResponseSource::Recorded,
                                wire: Bytes::from_static(b"selected response"),
                            },
                            false,
                        ),
                    ]),
                ),
                Arc::new(agent::InMemoryAgentResponseStoreFactory),
                Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
                Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
                Arc::new(RecordingLifecycleLeaseFactoryFactory(lifecycle.clone())),
                Arc::new(crate::graph::tools::test_support::InMemoryToolDispatcherFactory),
                Arc::new(SingleToolDecoderFactory),
                Arc::new(
                    crate::graph::tools::test_support::InMemoryAgentObservationFormatterFactory,
                ),
            ));
        let trace = TraceIdentity {
            run_id: "run-lease".into(),
            trajectory_id: "trajectory-lease".into(),
            trace_id: "trace-lease".into(),
        };
        let program = recorded_program(&trace.trace_id);
        let mut driver = factory
            .create(WorkerIdentity { worker_id: 0 }, &trace, &program.driver)
            .expect("recorded replay driver is created");

        driver
            .run(&program, &TraceDriverContext::metadata_only(&trace))
            .await
            .expect("lifecycle-owned dispatcher executes the selected tool call");

        assert_eq!(lifecycle.created.load(Ordering::SeqCst), 1);
        assert_eq!(lifecycle.opened.load(Ordering::SeqCst), 1);
        assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
        assert_eq!(
            lifecycle
                .requests
                .lock()
                .expect("test lifecycle request log is available")
                .as_slice(),
            [agent::AgentInvocationRequest {
                identity: agent::AgentInvocationIdentity {
                    run_id: "run-lease".into(),
                    trajectory_id: "trajectory-lease".into(),
                    invocation_id: "trace-lease::root".into(),
                    parent_invocation_id: None,
                },
                environment: agent::AgentInvocationEnvironment::Isolated,
                workspace: agent::AgentInvocationWorkspace::Root,
            }]
        );
    }

    struct CloseCustodyDispatcher {
        mode: std::cell::Cell<u8>,
        calls: std::cell::Cell<usize>,
    }

    #[async_trait(?Send)]
    impl tools::ToolDispatcher for CloseCustodyDispatcher {
        async fn open_trace(
            &self,
            _context: tools::TraceOpenContext<'_>,
        ) -> Result<(), tools::ToolDispatchError> {
            Ok(())
        }

        async fn dispatch(
            &self,
            _request: tools::ToolDispatchRequest,
            _context: &tools::ToolDispatchContext,
        ) -> Result<tools::ToolDispatchResult, tools::ToolDispatchError> {
            Err(tools::ToolDispatchError::new(
                "custody test executes no commands",
            ))
        }

        async fn close_trace(
            &self,
            _trace: &TraceIdentity,
        ) -> Result<(), tools::ToolDispatchError> {
            self.calls.set(self.calls.get() + 1);
            match self.mode.get() {
                0 => Err(tools::ToolDispatchError::new("exact-ID absence unproven")),
                1 => std::future::pending().await,
                _ => Ok(()),
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recorded_replay_retains_failed_and_cancelled_close_custody() {
        for is_opening in [false, true] {
            for is_cancelled in [false, true] {
                let dispatcher = Rc::new(CloseCustodyDispatcher {
                    mode: std::cell::Cell::new(u8::from(is_cancelled)),
                    calls: std::cell::Cell::new(0),
                });
                let trace = TraceIdentity {
                    run_id: "custody".into(),
                    trajectory_id: "custody".into(),
                    trace_id: "custody".into(),
                };
                let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
                let session = RecordedReplayTraceSession {
                    dispatcher: dispatcher.clone(),
                    lifecycle_lease: LifecycleLeaseGuard::new(Box::new(RecordingLifecycleLease(
                        Arc::new(LifecycleCounts::default()),
                    ))),
                    clock: clock.clone(),
                };
                let mut driver = RecordedReplayTraceProgramDriver {
                    worker: WorkerIdentity { worker_id: 0 },
                    trace: trace.clone(),
                    agent_loop: RecordedReplayTraceProgramDriverFactory::recorded_only().agent_loop,
                    opening_session: None,
                    session: None,
                };
                if is_opening {
                    driver.opening_session = Some(session);
                } else {
                    driver.session = Some(session);
                }
                {
                    let mut closing = Box::pin(async {
                        if is_opening {
                            driver.abort_open().await
                        } else {
                            driver.close().await
                        }
                    });
                    if is_cancelled {
                        assert!(futures::poll!(closing.as_mut()).is_pending());
                    } else {
                        assert!(closing.await.is_err());
                    }
                }
                assert_eq!(dispatcher.calls.get(), 1);
                assert!(driver.opening_session.is_some() || driver.session.is_some());
                let program = recorded_program(&trace.trace_id);
                let segments = aiperf_core::segment_store::LayeredSegmentStore::default();
                let invocation =
                    TraceAgentInvocationContext::from_replay_label("custody", &trace, 0);
                let context =
                    TraceDriverContext::for_execution(&trace, &clock, &segments, &invocation);
                assert!(
                    driver
                        .open(&program, &context)
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains("already opening or open")
                );
                dispatcher.mode.set(2);
                if is_opening {
                    driver.abort_open().await.unwrap();
                } else {
                    driver.close().await.unwrap();
                }
                assert_eq!(
                    dispatcher.calls.get(),
                    2,
                    "same owner must receive the retry"
                );
                assert!(driver.opening_session.is_none() && driver.session.is_none());
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recorded_replay_session_stays_open_until_placement_closes_it() {
        // Guards the session lifetime: `open` must leave the environment live
        // for placement's warmup/profile dispatch, not close it as soon as the
        // trace is admitted.
        let lifecycle = Arc::new(LifecycleCounts::default());
        let factory = RecordedReplayTraceProgramDriverFactory::recorded_only()
            .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
                Arc::new(
                    crate::graph::tools::test_support::StaticAgentTurnCoordinatorFactory::default(),
                ),
                Arc::new(agent::InMemoryAgentResponseStoreFactory),
                Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
                Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
                Arc::new(RecordingLifecycleLeaseFactoryFactory(lifecycle.clone())),
                Arc::new(crate::graph::tools::test_support::InMemoryToolDispatcherFactory),
                Arc::new(crate::graph::tools::test_support::InMemoryAgentToolCallDecoderFactory),
                Arc::new(
                    crate::graph::tools::test_support::InMemoryAgentObservationFormatterFactory,
                ),
            ));
        let trace = TraceIdentity {
            run_id: "run".into(),
            trajectory_id: "trajectory".into(),
            trace_id: "trace".into(),
        };
        let program = recorded_program(&trace.trace_id);
        let mut driver = factory
            .create(WorkerIdentity { worker_id: 0 }, &trace, &program.driver)
            .unwrap();
        let clock: Rc<dyn aiperf_core::clock::Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let segments = aiperf_core::segment_store::LayeredSegmentStore::default();
        let replay_label = "recorded-replay-session";
        let invocation = TraceAgentInvocationContext::from_replay_label(replay_label, &trace, 0);

        driver
            .open(
                &program,
                &TraceDriverContext::for_execution(&trace, &clock, &segments, &invocation),
            )
            .await
            .unwrap();
        assert!(driver.tool_dispatcher().is_some());
        assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 0);
        driver.close().await.unwrap();
        assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recorded_replay_open_error_closes_its_provisional_dispatcher_once() {
        let lifecycle = Arc::new(LifecycleCounts::default());
        let events = Arc::new(Mutex::new(Vec::new()));
        let factory = RecordedReplayTraceProgramDriverFactory::recorded_only()
            .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
                Arc::new(
                    crate::graph::tools::test_support::StaticAgentTurnCoordinatorFactory::default(),
                ),
                Arc::new(agent::InMemoryAgentResponseStoreFactory),
                Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
                Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
                Arc::new(RecordingLifecycleLeaseFactoryFactory(lifecycle.clone())),
                Arc::new(OpeningDispatcherFactory {
                    events: events.clone(),
                    behavior: OpeningDispatcherBehavior::Error,
                }),
                Arc::new(crate::graph::tools::test_support::InMemoryAgentToolCallDecoderFactory),
                Arc::new(
                    crate::graph::tools::test_support::InMemoryAgentObservationFormatterFactory,
                ),
            ));
        let trace = TraceIdentity {
            run_id: "run-opening-error".into(),
            trajectory_id: "trajectory-opening-error".into(),
            trace_id: "trace-opening-error".into(),
        };
        let program = recorded_program(&trace.trace_id);
        let mut driver = factory
            .create(WorkerIdentity { worker_id: 0 }, &trace, &program.driver)
            .expect("recorded replay driver is created");
        let clock: Rc<dyn aiperf_core::clock::Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let segments = aiperf_core::segment_store::LayeredSegmentStore::default();
        let replay_label = "recorded-opening-error";
        let invocation = TraceAgentInvocationContext::from_replay_label(replay_label, &trace, 0);

        let error = driver
            .open(
                &program,
                &TraceDriverContext::for_execution(&trace, &clock, &segments, &invocation),
            )
            .await
            .expect_err("dispatcher open error rejects the provisional session");

        assert!(error.to_string().contains("dispatcher open failed"));
        assert_eq!(
            events
                .lock()
                .expect("opening-dispatcher event log is available")
                .as_slice(),
            ["dispatcher:open", "dispatcher:close"]
        );
        assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
        driver
            .abort_open()
            .await
            .expect("a failed open has no second rollback");
        assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recorded_replay_aborts_a_pending_provisional_dispatcher_once() {
        let lifecycle = Arc::new(LifecycleCounts::default());
        let events = Arc::new(Mutex::new(Vec::new()));
        let factory = RecordedReplayTraceProgramDriverFactory::recorded_only()
            .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
                Arc::new(
                    crate::graph::tools::test_support::StaticAgentTurnCoordinatorFactory::default(),
                ),
                Arc::new(agent::InMemoryAgentResponseStoreFactory),
                Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
                Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
                Arc::new(RecordingLifecycleLeaseFactoryFactory(lifecycle.clone())),
                Arc::new(OpeningDispatcherFactory {
                    events: events.clone(),
                    behavior: OpeningDispatcherBehavior::Pending,
                }),
                Arc::new(crate::graph::tools::test_support::InMemoryAgentToolCallDecoderFactory),
                Arc::new(
                    crate::graph::tools::test_support::InMemoryAgentObservationFormatterFactory,
                ),
            ));
        let trace = TraceIdentity {
            run_id: "run-opening-pending".into(),
            trajectory_id: "trajectory-opening-pending".into(),
            trace_id: "trace-opening-pending".into(),
        };
        let program = recorded_program(&trace.trace_id);
        let mut driver = factory
            .create(WorkerIdentity { worker_id: 0 }, &trace, &program.driver)
            .expect("recorded replay driver is created");
        let clock: Rc<dyn aiperf_core::clock::Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let segments = aiperf_core::segment_store::LayeredSegmentStore::default();
        let replay_label = "recorded-opening-pending";
        let invocation = TraceAgentInvocationContext::from_replay_label(replay_label, &trace, 0);
        let (abort, registration) = futures::future::AbortHandle::new_pair();
        let context = TraceDriverContext::for_execution(&trace, &clock, &segments, &invocation);

        {
            let open =
                futures::future::Abortable::new(driver.open(&program, &context), registration);
            tokio::pin!(open);
            futures::future::poll_fn(|task| {
                assert!(open.as_mut().poll(task).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            abort.abort();
            assert!(matches!(
                futures::future::poll_fn(|task| open.as_mut().poll(task)).await,
                Err(futures::future::Aborted)
            ));
        }

        driver
            .abort_open()
            .await
            .expect("pending open rolls its provisional session back");
        assert_eq!(
            events
                .lock()
                .expect("opening-dispatcher event log is available")
                .as_slice(),
            ["dispatcher:open", "dispatcher:close"]
        );
        assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
        driver
            .abort_open()
            .await
            .expect("rollback is idempotent after cancellation");
        assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recorded_replay_closes_lifecycle_lease_when_decoder_factory_fails() {
        let lifecycle = Arc::new(LifecycleCounts::default());
        let factory = RecordedReplayTraceProgramDriverFactory::recorded_only()
            .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
                Arc::new(
                    crate::graph::tools::test_support::StaticAgentTurnCoordinatorFactory::default(),
                ),
                Arc::new(agent::InMemoryAgentResponseStoreFactory),
                Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
                Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
                Arc::new(RecordingLifecycleLeaseFactoryFactory(lifecycle.clone())),
                Arc::new(crate::graph::tools::test_support::InMemoryToolDispatcherFactory),
                Arc::new(FailingToolDecoderFactory),
                Arc::new(
                    crate::graph::tools::test_support::InMemoryAgentObservationFormatterFactory,
                ),
            ));
        let trace = TraceIdentity {
            run_id: "run-decoder-error".into(),
            trajectory_id: "trajectory-decoder-error".into(),
            trace_id: "trace-decoder-error".into(),
        };
        let program = recorded_program(&trace.trace_id);
        let mut driver = factory
            .create(WorkerIdentity { worker_id: 0 }, &trace, &program.driver)
            .expect("recorded replay driver is created");

        let error = driver
            .run(&program, &TraceDriverContext::metadata_only(&trace))
            .await
            .expect_err("decoder factory failure rejects the trace");

        assert!(error.to_string().contains("decoder factory failed"));
        assert_eq!(lifecycle.opened.load(Ordering::SeqCst), 1);
        assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recorded_replay_closes_lifecycle_lease_when_formatter_factory_fails() {
        let lifecycle = Arc::new(LifecycleCounts::default());
        let factory = RecordedReplayTraceProgramDriverFactory::recorded_only()
            .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
                Arc::new(
                    crate::graph::tools::test_support::StaticAgentTurnCoordinatorFactory::default(),
                ),
                Arc::new(agent::InMemoryAgentResponseStoreFactory),
                Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
                Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
                Arc::new(RecordingLifecycleLeaseFactoryFactory(lifecycle.clone())),
                Arc::new(crate::graph::tools::test_support::InMemoryToolDispatcherFactory),
                Arc::new(crate::graph::tools::test_support::InMemoryAgentToolCallDecoderFactory),
                Arc::new(FailingObservationFormatterFactory),
            ));
        let trace = TraceIdentity {
            run_id: "run-formatter-error".into(),
            trajectory_id: "trajectory-formatter-error".into(),
            trace_id: "trace-formatter-error".into(),
        };
        let program = recorded_program(&trace.trace_id);
        let mut driver = factory
            .create(WorkerIdentity { worker_id: 0 }, &trace, &program.driver)
            .expect("recorded replay driver is created");

        let error = driver
            .run(&program, &TraceDriverContext::metadata_only(&trace))
            .await
            .expect_err("formatter factory failure rejects the trace");

        assert!(error.to_string().contains("formatter factory failed"));
        assert_eq!(lifecycle.opened.load(Ordering::SeqCst), 1);
        assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recorded_replay_drop_fences_lifecycle_lease_while_coordinator_awaits() {
        let lifecycle = Arc::new(LifecycleCounts::default());
        let factory = RecordedReplayTraceProgramDriverFactory::recorded_only()
            .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
                Arc::new(BlockingCoordinatorFactory),
                Arc::new(agent::InMemoryAgentResponseStoreFactory),
                Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
                Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
                Arc::new(RecordingLifecycleLeaseFactoryFactory(lifecycle.clone())),
                Arc::new(crate::graph::tools::test_support::InMemoryToolDispatcherFactory),
                Arc::new(crate::graph::tools::test_support::InMemoryAgentToolCallDecoderFactory),
                Arc::new(
                    crate::graph::tools::test_support::InMemoryAgentObservationFormatterFactory,
                ),
            ));
        let trace = TraceIdentity {
            run_id: "run-cancel".into(),
            trajectory_id: "trajectory-cancel".into(),
            trace_id: "trace-cancel".into(),
        };
        let program = recorded_program(&trace.trace_id);
        let mut driver = factory
            .create(WorkerIdentity { worker_id: 0 }, &trace, &program.driver)
            .expect("recorded replay driver is created");
        tokio::task::LocalSet::new()
            .run_until(async move {
                let task = tokio::task::spawn_local(async move {
                    driver
                        .run(&program, &TraceDriverContext::metadata_only(&trace))
                        .await
                });

                tokio::task::yield_now().await;
                task.abort();
                assert!(task.await.expect_err("task is cancelled").is_cancelled());
                assert_eq!(lifecycle.opened.load(Ordering::SeqCst), 1);
                assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn recorded_replay_drop_fences_suspending_lifecycle_opening() {
        let lifecycle = Arc::new(LifecycleCounts::default());
        let factory = RecordedReplayTraceProgramDriverFactory::recorded_only()
            .with_agent_loop_factories(RecordedReplayAgentLoopFactories::new(
                Arc::new(
                    crate::graph::tools::test_support::StaticAgentTurnCoordinatorFactory::default(),
                ),
                Arc::new(agent::InMemoryAgentResponseStoreFactory),
                Arc::new(agent::InMemoryAgentTrajectorySinkFactory),
                Arc::new(agent::InMemoryInvocationLeaseFactoryFactory),
                Arc::new(SuspendingLifecycleLeaseFactoryFactory(lifecycle.clone())),
                Arc::new(crate::graph::tools::test_support::InMemoryToolDispatcherFactory),
                Arc::new(crate::graph::tools::test_support::InMemoryAgentToolCallDecoderFactory),
                Arc::new(
                    crate::graph::tools::test_support::InMemoryAgentObservationFormatterFactory,
                ),
            ));
        let trace = TraceIdentity {
            run_id: "run-opening-cancel".into(),
            trajectory_id: "trajectory-opening-cancel".into(),
            trace_id: "trace-opening-cancel".into(),
        };
        let program = recorded_program(&trace.trace_id);
        let mut driver = factory
            .create(WorkerIdentity { worker_id: 0 }, &trace, &program.driver)
            .expect("recorded replay driver is created");
        tokio::task::LocalSet::new()
            .run_until(async move {
                let task = tokio::task::spawn_local(async move {
                    driver
                        .run(&program, &TraceDriverContext::metadata_only(&trace))
                        .await
                });
                tokio::task::yield_now().await;
                task.abort();
                assert!(task.await.expect_err("task is cancelled").is_cancelled());
                assert_eq!(lifecycle.opened.load(Ordering::SeqCst), 1);
                assert_eq!(lifecycle.closed.load(Ordering::SeqCst), 1);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn lifecycle_close_attempt_error_does_not_repeat_drop_fence() {
        let counts = Arc::new(LifecycleCounts::default());
        let mut guard = LifecycleLeaseGuard::new(Box::new(FailingCloseLease(counts.clone())));
        let primary = TraceDriverError::new("decoder factory failed");
        let _ = guard.close().await;
        let returned = primary;
        drop(guard);

        assert_eq!(returned.to_string(), "decoder factory failed");
        assert_eq!(counts.closed.load(Ordering::SeqCst), 1);
    }
}
