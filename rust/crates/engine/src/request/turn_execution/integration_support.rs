// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Timing-free access to private worker ownership for integration proofs.

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::model::exchange::credit::CreditIdentity;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use aiperf_workloads::multiturn::CreditMaterializer;

use anyhow::{Context, Result, anyhow};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use {
    aiperf_core::request_execution::dispatch::MeasuredContext,
    aiperf_core::request_execution::dispatch::PreparedGrpcDispatch,
    aiperf_core::request_execution::dispatch::ReportDemand,
    aiperf_core::request_execution::dispatch::RequestExecutor,
    aiperf_core::request_execution::dispatch::RequestReportDelivery,
};

use {
    crate::request::turn_execution::ExecutionSinkBuilder,
    crate::request::turn_execution::MaterializedSessionGuard,
    crate::request::turn_execution::PreparedCreditDispatch,
    crate::request::turn_execution::ReportTicket,
    crate::request::turn_execution::ThreadPerCoreExecutor,
    crate::request::turn_execution::WorkerEvent, crate::request::turn_execution::WorkerMessage,
    crate::request::turn_execution::WorkerReports, crate::request::turn_execution::WorkerSink,
};

/// Builds the production placement, including its co-located one-worker branch.
pub fn build_native_for_probe<B: ExecutionSinkBuilder>(
    builder: B,
    workers: usize,
    coordinator_clock: Rc<dyn Clock>,
    anchor: RealClockAnchor,
    worker_labels: Option<std::sync::Arc<[std::sync::Arc<str>]>>,
) -> Result<Rc<dyn RequestExecutor>> {
    super::build_native(builder, workers, coordinator_clock, anchor, worker_labels)
}

/// Owns real worker threads while exposing their production executor boundary.
pub struct ThreadPerCoreProbe<B: ExecutionSinkBuilder> {
    executor: Rc<ThreadPerCoreExecutor<B>>,
}

/// Retains the actual accepted credit lease through recovery and final report sealing.
pub struct CreditLeaseProbe(std::sync::Arc<super::CreditLease>);

impl CreditLeaseProbe {
    /// Claim recovery on the retained original lease with the caller's ownership policy.
    pub fn claim_recovery(&self, include_owned: bool) -> bool {
        self.0.claim_recovery(include_owned)
    }
}

impl<B: ExecutionSinkBuilder> ThreadPerCoreProbe<B> {
    /// Build the actual placement with every native constructor input supplied.
    pub fn new(
        builder: B,
        workers: usize,
        coordinator_clock: Rc<dyn Clock>,
        anchor: RealClockAnchor,
        worker_labels: Option<std::sync::Arc<[std::sync::Arc<str>]>>,
    ) -> Result<Self> {
        Ok(Self {
            executor: Rc::new(ThreadPerCoreExecutor::new(
                builder,
                workers,
                coordinator_clock,
                anchor,
                worker_labels,
            )?),
        })
    }

    /// Returns the same executor used for request, report and credit operations.
    pub fn executor(&self) -> Rc<dyn RequestExecutor> {
        self.executor.clone()
    }

    /// Retain the original accepted credit lease without changing its registry ownership.
    pub fn credit_lease(&self, uuid: Uuid) -> Option<CreditLeaseProbe> {
        self.executor
            .credit_registries
            .iter()
            .find_map(|registry| registry.borrow().get(&uuid).cloned())
            .map(CreditLeaseProbe)
    }

    /// Closes the actual centralized routing binding and returns its former worker.
    pub fn close_routed_session(&self, session: &str) -> Result<Option<usize>> {
        self.executor.centralized_router.close_session(session)
    }

    /// Reads worker-local credit counts in worker-index order.
    pub fn inflight_counts(&self) -> Vec<usize> {
        self.executor
            .inflight
            .iter()
            .map(|load| load.inflight.get())
            .collect()
    }

    /// Reads the placement-wide cancellation latch independently of phase cancellation.
    pub fn is_placement_cancelled(&self) -> bool {
        self.executor
            .credit_cancellation
            .cancelled
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Observes retained credit tasks and abandoned leases through a worker command.
    pub async fn credit_task_stats(&self, worker: usize) -> Result<(usize, usize)> {
        let sender = self
            .executor
            .senders
            .borrow()
            .as_ref()
            .and_then(|senders| senders.get(worker))
            .cloned()
            .context("worker is unavailable for credit task inspection")?;
        let (reply, wait) = oneshot::channel();
        sender
            .send(WorkerMessage::CreditTaskStats { reply })
            .map_err(|_| anyhow!("worker stopped before credit task inspection"))?;
        wait.await.context("worker dropped credit task inspection")
    }
}

/// Original worker command channel sender.
#[derive(Clone)]
pub struct WorkerCommandSenderProbe(mpsc::UnboundedSender<super::WorkerMessage>);

/// Original worker command channel receiver.
pub struct WorkerCommandReceiverProbe(mpsc::UnboundedReceiver<super::WorkerMessage>);

/// Original worker message, retaining its command and report ownership until dropped.
pub struct WorkerMessageProbe(super::WorkerMessage);

/// Identity of an actual worker message without exposing its private payload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkerMessageKind {
    /// Session-close command.
    CloseSession,
    /// Ordinary prepared command.
    Command,
    /// Cancellable typed gRPC command.
    CancellableGrpc,
    /// Another production control message.
    Other,
}

/// Create the actual unbounded worker command channel production uses.
pub fn worker_command_channel_for_probe() -> (WorkerCommandSenderProbe, WorkerCommandReceiverProbe)
{
    let (sender, receiver) = mpsc::unbounded_channel();
    (
        WorkerCommandSenderProbe(sender),
        WorkerCommandReceiverProbe(receiver),
    )
}

impl WorkerCommandSenderProbe {
    /// Send the caller-owned pause gate through the original worker command channel.
    pub async fn pause_worker(
        &self,
        entered: std::sync::mpsc::SyncSender<()>,
        release: oneshot::Receiver<()>,
    ) -> Result<()> {
        self.0
            .send(super::WorkerMessage::PauseWorker { entered, release })
            .map_err(|_| anyhow!("worker command channel closed"))
    }

    /// Send the supplied session-close command through the actual worker channel.
    pub async fn close_session(&self, session: String) -> Result<()> {
        self.0
            .send(super::WorkerMessage::CloseSession(session))
            .map_err(|_| anyhow!("worker command channel closed"))
    }
}

impl WorkerCommandReceiverProbe {
    /// Receive the original message and retain all of its private ownership.
    pub async fn recv(&mut self) -> Option<WorkerMessageProbe> {
        self.0.recv().await.map(WorkerMessageProbe)
    }

    /// Try to receive the original message without waiting.
    pub fn try_recv(
        &mut self,
    ) -> std::result::Result<WorkerMessageProbe, mpsc::error::TryRecvError> {
        self.0.try_recv().map(WorkerMessageProbe)
    }
}

impl WorkerMessageProbe {
    /// Inspect the actual message variant without consuming its payload.
    pub fn kind(&self) -> WorkerMessageKind {
        match self.0 {
            super::WorkerMessage::CloseSession(_) => WorkerMessageKind::CloseSession,
            super::WorkerMessage::Command(_) => WorkerMessageKind::Command,
            super::WorkerMessage::CancellableGrpc(_) => WorkerMessageKind::CancellableGrpc,
            _ => WorkerMessageKind::Other,
        }
    }

    /// Borrow the ordinary command's actual cancellation token.
    pub fn command_cancellation(&self) -> Option<CancellationToken> {
        match &self.0 {
            super::WorkerMessage::Command(command) => Some(command.cancellation.token()),
            _ => None,
        }
    }
}

impl<B: ExecutionSinkBuilder> ThreadPerCoreProbe<B> {
    /// Clone the current actual command senders, preserving their worker order.
    pub fn command_senders(&self) -> Option<Vec<WorkerCommandSenderProbe>> {
        self.executor.senders.borrow().as_ref().map(|senders| {
            senders
                .iter()
                .cloned()
                .map(WorkerCommandSenderProbe)
                .collect()
        })
    }

    /// Replace the actual command senders with caller-owned channel handles.
    pub fn replace_command_senders(&self, senders: Option<Vec<WorkerCommandSenderProbe>>) {
        *self.executor.senders.borrow_mut() =
            senders.map(|senders| senders.into_iter().map(|sender| sender.0).collect());
    }

    /// Count the original per-worker report registries.
    pub fn report_registry_count(&self) -> usize {
        self.executor.report_registries.len()
    }

    /// Inspect actual report-lease membership in worker order.
    pub fn report_registry_membership(&self, uuid: Uuid) -> Vec<bool> {
        self.executor
            .report_registries
            .iter()
            .map(|registry| registry.borrow().leases.contains_key(&uuid))
            .collect()
    }

    /// Reconcile the named worker's actual retained report obligations.
    pub fn recover_worker_reports(&self, worker: usize) {
        self.executor.recover_worker_reports(worker);
    }
}

/// Retains the actual accepted-report registry independently of an operation future.
#[derive(Default)]
pub struct WorkerReportsProbe(Rc<WorkerReports>);

impl WorkerReportsProbe {
    /// Configures the registry's real delivery and acknowledgment channel.
    pub fn configure(&self, sender: mpsc::UnboundedSender<RequestReportDelivery>) -> Result<()> {
        self.0.configure(std::sync::Arc::new(sender))
    }

    /// Accepts one real report obligation before the worker operation is polled.
    pub fn accept(&self, uuid: Uuid, demand: ReportDemand) -> Result<ReportTicketProbe> {
        self.0.accept(uuid, demand).map(ReportTicketProbe)
    }
}

/// Owns the production report ticket, including its unfinished-drop behavior.
pub struct ReportTicketProbe(ReportTicket);

/// Owns the actual worker-to-coordinator event sender.
pub struct WorkerEventSenderProbe(mpsc::UnboundedSender<WorkerEvent>);

/// Owns the actual worker-to-coordinator event receiver and its drop boundary.
pub struct WorkerEventReceiverProbe(mpsc::UnboundedReceiver<WorkerEvent>);

impl WorkerEventReceiverProbe {
    /// Reads the number of real queued worker events without consuming them.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Reads whether the real worker event queue is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Creates the production unbounded worker event channel.
pub fn worker_event_channel_for_probe() -> (WorkerEventSenderProbe, WorkerEventReceiverProbe) {
    let (sender, receiver) = mpsc::unbounded_channel();
    (
        WorkerEventSenderProbe(sender),
        WorkerEventReceiverProbe(receiver),
    )
}

/// Retains a genuine typed operation and its uncommitted materializer session guard.
pub struct MaterializedGrpcCommandProbe {
    prepared: (PreparedCreditDispatch, Option<MaterializedSessionGuard>),
}

impl MaterializedGrpcCommandProbe {
    /// Attaches the same resident-session guard used by worker materialization.
    pub fn new(
        dispatch: PreparedGrpcDispatch,
        materializer: Rc<dyn CreditMaterializer>,
        identity: CreditIdentity,
        request_id: Uuid,
    ) -> Self {
        Self {
            prepared: (
                PreparedCreditDispatch::Grpc(Box::new(dispatch)),
                Some(MaterializedSessionGuard::new(
                    materializer,
                    identity,
                    request_id,
                )),
            ),
        }
    }

    /// Returns the actual prepared-command future, retaining its native report ticket.
    #[allow(clippy::too_many_arguments)]
    pub fn run<S: WorkerSink + 'static>(
        self,
        sink: Rc<S>,
        observer: Rc<NativeMetricsObserver>,
        uuid: Uuid,
        context: MeasuredContext,
        events: WorkerEventSenderProbe,
        wants_responses: bool,
        cancellation: CancellationToken,
        origin_ns: i64,
        ticket: ReportTicketProbe,
    ) -> Pin<Box<dyn Future<Output = ()>>> {
        Box::pin(super::report_lifecycle::run_prepared_command(
            sink,
            observer,
            Ok(self.prepared),
            uuid,
            context,
            events.0,
            wants_responses,
            false,
            cancellation,
            origin_ns,
            ticket.0,
        ))
    }
}

/// Retains the actual terminal-processing result after its physical join.
pub struct TerminalProcessingOutcomeProbe(
    aiperf_workloads::scheduling::scheduled::TerminalProcessingOutcome,
);

impl TerminalProcessingOutcomeProbe {
    /// Borrows the original ordinary processor/export error without replacing it.
    pub fn ordinary_error(&self) -> Option<&anyhow::Error> {
        self.0.ordinary_error.as_ref()
    }

    /// Extracts the original ordinary processor/export error without replacing it.
    pub fn into_ordinary_error(self) -> Option<anyhow::Error> {
        self.0.ordinary_error
    }
}

/// Joins the runtime's actual terminal processors and retains their complete result.
pub async fn finalize_terminal_processing_for_probe(
    runtime: &aiperf_workloads::scheduling::scheduled::ScheduledRuntime,
) -> TerminalProcessingOutcomeProbe {
    TerminalProcessingOutcomeProbe(runtime.finalize_terminal_processing().await)
}

/// Owns the original all-exit streaming cleanup guard, including its drop behavior.
#[cfg(feature = "streaming")]
pub struct StreamingSessionRunGuardProbe(
    crate::request::streaming_session_lifecycle::StreamingSessionRunGuard,
);

#[cfg(feature = "streaming")]
impl StreamingSessionRunGuardProbe {
    /// Binds the supplied lifecycle owner and actual physical-task scheduler.
    pub fn new(
        owner: Rc<crate::request::streaming_session_lifecycle::StreamingSessionLifecycle>,
        scheduler: Rc<aiperf_workloads::timing::scheduler::ClockTaskScheduler>,
    ) -> Self {
        Self(
            crate::request::streaming_session_lifecycle::StreamingSessionRunGuard::new(
                owner, scheduler,
            ),
        )
    }

    /// Runs the original pipeline and its all-exit physical cleanup boundary.
    pub async fn run(
        &mut self,
        pipeline: crate::request::streaming_pipeline::StreamingPipeline,
        phase: crate::request::streaming_pipeline::StreamingPhaseContext,
    ) -> std::result::Result<
        crate::request::streaming_pipeline::StreamingRunOutcome,
        crate::request::streaming_pipeline::StreamingPipelineError,
    > {
        self.0.run(pipeline, phase).await
    }

    /// Joins the original scheduler and releases the original session owner.
    pub async fn finish(&mut self, has_failed: bool) {
        self.0.finish(has_failed).await;
    }
}

/// Wraps a supplied terminal submitter in the actual session-close owner.
#[cfg(feature = "streaming")]
pub fn session_terminal_submitter_for_probe(
    inner: Box<dyn aiperf_workloads::streaming::action::StreamingActionSubmitter>,
    owner: Rc<crate::request::streaming_session_lifecycle::StreamingSessionLifecycle>,
) -> Box<dyn aiperf_workloads::streaming::action::StreamingActionSubmitter> {
    Box::new(crate::request::streaming_session_lifecycle::SessionTerminalSubmitter { inner, owner })
}

/// Reads the same canonical identity used by native request-session affinity.
#[cfg(feature = "streaming")]
pub fn streaming_session_identity_for_probe(bytes: &[u8; 32]) -> String {
    crate::request::streaming_action_binding::hex_identity(bytes)
}

/// Installs an observer on the original pipeline's actual drain transition.
#[cfg(feature = "streaming")]
pub fn with_streaming_drain_observer_for_probe(
    pipeline: crate::request::streaming_pipeline::StreamingPipeline,
    observer: Rc<dyn Fn(crate::request::streaming_pipeline::DrainReason)>,
) -> crate::request::streaming_pipeline::StreamingPipeline {
    pipeline.with_drain_observer(observer)
}

/// Retains read-only session retirement state after its guard moves into a task.
pub struct SessionRetirementProbe {
    state: Rc<aiperf_workloads::scheduling::session::SessionState>,
}

impl SessionRetirementProbe {
    /// Retains the same state owned by the supplied guard.
    pub fn new(guard: &aiperf_workloads::scheduling::session::SessionGuard) -> Self {
        Self {
            state: guard.state.clone(),
        }
    }

    /// Reads the number of accepted turns.
    pub fn issued(&self) -> u32 {
        self.state.issued.get()
    }

    /// Reads the authored number of turns.
    pub fn planned(&self) -> u32 {
        self.state.planned.get().get()
    }

    /// Reads whether the last side completed retirement.
    pub fn is_retired(&self) -> bool {
        self.state.retired.get()
    }

    /// Reads the retirement cause recorded by close or its drop backstop.
    pub fn end(&self) -> Option<aiperf_workloads::timing::phase::SessionEnd> {
        self.state.end.get()
    }
}
