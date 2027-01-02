// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Neutral graph worker events, report identity, and observed placement.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::distributed::{ModuloWorkerGroupPartition, WorkerGroupPartition};
use aiperf_core::model::exchange::dispatch::{ObservedRequestScalars, ReplayTerminalStatus};
use aiperf_core::model::graph::model::GraphTraceProgram;
use aiperf_core::model::metrics::Phase;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::request_execution::dispatch::{OperationControlFacts, OperationSettlement};
use async_trait::async_trait;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::graph::errors::TraceError;
use crate::graph::execution::{TraceCompletion, TracePlacement, WorkerMemoryCensusEntry};
use crate::graph::sink::GraphNodeIssueObservation;
use crate::graph::supplement::TraceTerminalSupplement;

/// One graph request's original operation terminal and observation authority.
#[derive(Clone, Copy, Debug)]
pub struct GraphNodeFinished {
    /// Native request identity, retained across operation and report delivery.
    pub uuid: Uuid,
    /// Outer measurement phase, not the trace-local warmup subphase.
    pub phase: Phase,
    /// Original request-start provenance on the absolute injected-clock timeline.
    pub request_started_ns: i64,
    /// Effective admission/start for latency on that same absolute timeline.
    pub latency_started_ns: i64,
    /// Run origin used to lift native scalar timestamps exactly once.
    pub run_origin_ns: i64,
    /// Observed operation terminal, never report-processing completion time.
    pub settlement: OperationSettlement,
    /// Producer classification frozen before diagnostic redaction.
    pub control: OperationControlFacts,
    /// Authoritative pre-reconciliation scalar copy, without a metric record.
    /// Absent when observation reconciliation cannot establish scalar authority.
    pub observations: Option<ObservedRequestScalars>,
    /// Whether the operation returned a response-carrying dispatch result.
    pub has_response: bool,
}

impl GraphNodeFinished {
    pub fn observed_first_token(&self) -> Option<bool> {
        self.observations
            .map(|facts| facts.first_token_ns.is_some())
    }

    pub fn is_cancelled(&self) -> bool {
        self.settlement.terminal == ReplayTerminalStatus::Canceled
    }

    pub fn is_errored(&self) -> bool {
        !matches!(
            self.settlement.terminal,
            ReplayTerminalStatus::Completed | ReplayTerminalStatus::Canceled
        )
    }

    pub fn is_warmup_overflow(&self) -> bool {
        self.phase == Phase::Warmup
            && self.has_response
            && self.settlement.terminal == ReplayTerminalStatus::Failed
            && self.control.context_overflow
    }
}

/// Internal issue-to-request association, scoped by the phase event channel,
/// execution-instance identity and node id. Never serialized as a public field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphNodeIssueAssociation {
    /// Worker owning the issue-policy ordinal and the materialized request.
    pub worker_id: usize,
    /// Original accepted issue observation, without a second Clock sample.
    pub observation: GraphNodeIssueObservation,
}

/// Worker-to-coordinator facts emitted by a graph execution placement.
#[allow(clippy::large_enum_variant)]
pub enum GraphExecutionEvent {
    /// One accepted graph node was issued on the wire by a worker.
    NodeIssued {
        /// Shared execution-instance identity.
        trace_id: Arc<str>,
        /// Node spelling within this execution instance.
        node_id: String,
        /// Native observation; absent for offline issuers without this Clock.
        issue: Option<GraphNodeIssueAssociation>,
    },
    /// Bounded successful profiling facts emitted before the trace terminal.
    TraceSupplement {
        /// The completed trace's replay measurements in local completion order.
        supplement: TraceTerminalSupplement,
    },
    /// One node crossed its first meaningful token edge.
    FirstToken {
        /// Unique root execution-instance identity.
        trace_id: String,
        /// Native request identity, by which duplicate edges are rejected.
        uuid: Uuid,
    },
    /// One node reached its original operation terminal, independently of counts.
    NodeFinished {
        /// Unique root execution-instance identity.
        trace_id: String,
        /// Static graph node whose execution capacity is returned once.
        node_id: Option<String>,
        /// Original issue association retained independently of report arrival.
        issue: Option<GraphNodeIssueAssociation>,
        /// Count-free operation control and authoritative scalar observations.
        finished: GraphNodeFinished,
    },
    /// One node's reporting obligations produced a complete native record.
    Record {
        /// Unique root execution-instance identity used by phase accounting.
        trace_id: String,
        /// Complete native metric record for the terminal node request.
        record: Box<CapturedRecord>,
        /// Static graph node id (e.g. `"n_1"`) this terminal record belongs to.
        ///
        /// Node identity for lane return accounting; absent when the backend
        /// cannot participate in warmup handoff.
        node_id: Option<String>,
        /// Original issue linked to this record's existing request UUID.
        issue: Option<GraphNodeIssueAssociation>,
        /// Content-free ordinary HTTP provider origin retained for protected eval evidence.
        provider_origin: Option<aiperf_core::request_execution::dispatch::ProviderDispatchOrigin>,
    },
    /// One root trace finished execution; ordinary reporting may still be pending.
    TraceFinished {
        /// Unique execution-instance identity retained through the report fence.
        trace_id: String,
        /// Static request count reserved at root admission.
        node_count: usize,
        /// Whether native operation terminals are mandatory.
        requires_node_records: bool,
        /// Original execution result, independent of report processing.
        result: Result<TraceCompletion, TraceError>,
    },
    /// A report/evidence failure, never another inference return or provider error.
    ReportFailure {
        /// Unique execution-instance identity.
        trace_id: String,
        /// Content-free report failure stage and bounded diagnostic.
        error: String,
    },
    /// One admitted root trace finalized its reports and required evidence.
    TraceComplete {
        /// Unique execution-instance identity.
        trace_id: String,
        /// Static request count reserved at root admission.
        node_count: usize,
        /// Whether missing per-node records are an infrastructure failure.
        requires_node_records: bool,
        /// Explicit successful completion, cancellation, or failure classification.
        result: Result<TraceCompletion, TraceError>,
    },
    /// Per-trace DAG branch outcome tally, emitted once after the trace's
    /// result is known when the plan carried lineage-stamped branch nodes.
    /// Phase accounting sums these into the run-level `branch_stats` block
    /// (oracle `BranchStats`).
    BranchTally {
        /// Unique root execution-instance identity.
        trace_id: String,
        /// DAG child sessions (agent_depth ≥ 1) dispatched by this trace.
        children_spawned: u64,
        /// Dispatched child sessions whose terminal turn drained successfully,
        /// whatever an earlier turn's outcome (oracle `on_child_leaf_reached`).
        children_completed: u64,
        /// Dispatched child sessions whose terminal turn drained with an error
        /// (oracle `on_child_errored`, which fires only on `is_final_turn`). An
        /// error on an earlier turn alone is not counted.
        children_errored: u64,
        /// Child sessions that reached their spawn point but whose remaining
        /// turns were cut off by a stop condition (the sending cutoff or a
        /// request budget). A child rolled back before its turn-0 dispatch is
        /// counted here and is absent from `children_spawned`, matching the
        /// oracle's `_rollback_failed_first_turn` arithmetic. A child whose
        /// spawn point was never reached, or one cut off by an abort or a
        /// cancellation, is not counted.
        children_truncated: u64,
        /// Child sessions whose turn-0 dispatch carried a positive recorded
        /// start offset (the authored turn-0 timestamp) and was actually
        /// scheduled. An authored firing delay is not a recorded offset, so
        /// DAG JSONL `delay=` never counts. Counted once the session reaches
        /// its spawn point, matching the oracle; a delayed child that was never
        /// spawned is not counted.
        children_delayed: u64,
        /// Parent join turns released without firing because a stop condition
        /// ended the run. A join waits on a descendant session's completion
        /// channel; it is released when it reached readiness or when every
        /// prerequisite session is terminal, including a child stopped by the
        /// cutoff. Each released join turn counts once, so a parent that joins
        /// across several rounds is counted per round.
        joins_suppressed: u64,
        /// Parent join turns that actually blocked on an incomplete input.
        parents_suspended: u64,
        /// Parent join turns that actually dispatched after their inputs released.
        parents_resumed: u64,
        /// Request-free orchestrator instances whose entry gate dispatched
        /// after its entry think-time.
        graphs_admitted: u64,
        /// Gated orchestrator instances whose terminal no-branch gate dispatched.
        graphs_completed_to_end: u64,
    },
    /// Phase-owner ordering fence; placements never emit it. Enqueued after
    /// the phase workload resolves, it sits behind every event that workload
    /// emitted on this FIFO lane, so its acknowledgement proves accounting
    /// ingested them all.
    IngestionFence {
        /// Acknowledged once every earlier event on the lane is ingested.
        ingested: tokio::sync::oneshot::Sender<()>,
    },
}

/// Object-safe worker-event delivery seam.
///
/// Implementations deliver ordered terminal facts to phase accounting.
pub trait GraphExecutionEventSink: Send + Sync {
    /// Deliver one ordered execution event or fail the run if delivery closed.
    fn emit(&self, event: GraphExecutionEvent) -> Result<(), TraceError>;
}

/// Channel-backed execution-event sink used by native placement. Unbounded:
/// a worker must never block or fail on delivering an ordered terminal fact
/// to the phase-local coordinator, however far the drain task falls behind.
pub struct ChannelRunnerGraphExecutionEventSink {
    sender: mpsc::UnboundedSender<GraphExecutionEvent>,
}

impl ChannelRunnerGraphExecutionEventSink {
    /// Bind the worker side to one phase-local coordinator receiver.
    pub fn new(sender: mpsc::UnboundedSender<GraphExecutionEvent>) -> Self {
        Self { sender }
    }
}

impl GraphExecutionEventSink for ChannelRunnerGraphExecutionEventSink {
    fn emit(&self, event: GraphExecutionEvent) -> Result<(), TraceError> {
        self.sender
            .send(event)
            .map_err(|_| TraceError::Other("graph execution event receiver closed".into()))
    }
}

/// Report-only admissions shared by placements within one phase.
/// Published session numbers are phase-local; phase_index distinguishes phases.
#[derive(Clone)]
pub struct GraphReportSessionSequence {
    next: Rc<Cell<u64>>,
    stride: u64,
}

impl GraphReportSessionSequence {
    /// Start a fresh report space with worker-group-disjoint residues.
    pub fn new(partition: Option<ModuloWorkerGroupPartition>) -> Self {
        let (start, stride) = match partition.filter(|group| group.worker_group_count() > 1) {
            Some(group) => (
                u64::from(group.worker_group_id()),
                u64::from(group.worker_group_count()),
            ),
            None => (0, 1),
        };
        Self {
            next: Rc::new(Cell::new(start)),
            stride,
        }
    }

    fn take(&self) -> Result<u64, TraceError> {
        let ordinal = self.next.get();
        let next = ordinal.checked_add(self.stride).ok_or_else(|| {
            TraceError::Other("graph report session ordinal exhausted u64".into())
        })?;
        self.next.set(next);
        Ok(ordinal)
    }
}

/// Coordinator-side wrapper that observes every placement terminal.
///
/// This wrapper observes both placement rejection and worker terminals.
pub struct ObservedRunnerGraphPlacement {
    delegate: Rc<dyn TracePlacement>,
    events: Arc<dyn GraphExecutionEventSink>,
    requires_node_records: bool,
    report_sessions: Option<GraphReportSessionSequence>,
    pending_traces: RefCell<HashMap<String, Rc<ObservedTraceFinalization>>>,
}

struct ObservedTraceFinalization {
    execution: RefCell<Option<Result<TraceCompletion, TraceError>>>,
    result: RefCell<Option<crate::graph::execution::TraceFinalization>>,
    changed: tokio::sync::Notify,
    task: RefCell<Option<tokio::task::JoinHandle<()>>>,
}

impl ObservedTraceFinalization {
    fn finish(&self, result: crate::graph::execution::TraceFinalization) {
        *self.result.borrow_mut() = Some(result);
        self.changed.notify_waiters();
    }

    async fn wait(&self) -> crate::graph::execution::TraceFinalization {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if let Some(result) = self.result.borrow().clone() {
                return result;
            }
            changed.await;
        }
    }
}

struct ObservedTraceTaskGuard(Rc<ObservedTraceFinalization>);

impl Drop for ObservedTraceTaskGuard {
    fn drop(&mut self) {
        if self.0.result.borrow().is_none() {
            let error =
                TraceError::Other("graph event owner ended before evidence finalization".into());
            let execution = self
                .0
                .execution
                .borrow()
                .clone()
                .unwrap_or_else(|| Err(error.clone()));
            self.0
                .finish(crate::graph::execution::TraceFinalization::unacknowledged(
                    execution, error,
                ));
        }
    }
}

impl ObservedRunnerGraphPlacement {
    /// Decorate one placement without changing its dispatch/control semantics.
    pub fn new(
        delegate: Rc<dyn TracePlacement>,
        events: Arc<dyn GraphExecutionEventSink>,
        requires_node_records: bool,
        report_sessions: Option<GraphReportSessionSequence>,
    ) -> Self {
        Self {
            delegate,
            events,
            requires_node_records,
            report_sessions,
            pending_traces: RefCell::new(HashMap::new()),
        }
    }

    /// Enqueue an ingestion fence behind every event already emitted on this
    /// placement's ordered event lane.
    pub(crate) fn ingestion_fence(&self) -> Result<tokio::sync::oneshot::Receiver<()>, TraceError> {
        let (ingested, acknowledged) = tokio::sync::oneshot::channel();
        self.events
            .emit(GraphExecutionEvent::IngestionFence { ingested })?;
        Ok(acknowledged)
    }

    /// Abort stuck execution owners without interrupting settled report tails.
    pub fn force_complete(&self) {
        for finalization in self.pending_traces.borrow().values() {
            if finalization.execution.borrow().is_none()
                && let Some(task) = finalization.task.borrow().as_ref()
            {
                // The task guard records unacknowledged finalization. Do not
                // fabricate a TraceComplete or certify the missing terminal as
                // drained; finish_trace_reports still joins the retained task.
                task.abort();
            }
        }
    }
}

#[async_trait(?Send)]
impl TracePlacement for ObservedRunnerGraphPlacement {
    async fn execute_trace(
        &self,
        mut program: GraphTraceProgram,
        cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        if program.report_session_num.is_none()
            && let Some(sequence) = &self.report_sessions
        {
            // Autonomous attempts consume their phase's report ordinal even on
            // rejection. Controller credits already carry the global-within-phase
            // logical ordinal; worker/group arrival order must not replace it.
            program.report_session_num = Some(sequence.take()?);
        }
        let trace_id = program.profiling.trace.id.clone();
        let node_count = program.profiling.graph.llm_node_count();
        if self.pending_traces.borrow().contains_key(&trace_id) {
            return Err(TraceError::Other(format!(
                "graph trace {trace_id:?} still has pending evidence"
            )));
        }
        let finalization = Rc::new(ObservedTraceFinalization {
            execution: RefCell::new(None),
            result: RefCell::new(None),
            changed: tokio::sync::Notify::new(),
            task: RefCell::new(None),
        });
        self.pending_traces
            .borrow_mut()
            .insert(trace_id.clone(), finalization.clone());
        let delegate = self.delegate.clone();
        let events = self.events.clone();
        let requires_node_records = self.requires_node_records;
        let owned_finalization = finalization.clone();
        let guard = ObservedTraceTaskGuard(owned_finalization.clone());
        let (execution, wait) = tokio::sync::oneshot::channel();
        let task = tokio::task::spawn_local(async move {
            use futures::FutureExt;
            let _guard = guard;
            // Cancellation requests go to the actual placement. This retained
            // owner must still receive its original execution result; dropping
            // a waiter is not authority to invent a cancellation terminal.
            let result =
                std::panic::AssertUnwindSafe(delegate.execute_trace(program, cancellation))
                    .catch_unwind()
                    .await
                    .unwrap_or_else(|_| {
                        Err(TraceError::Other(
                            "graph placement execution panicked".into(),
                        ))
                    });
            *owned_finalization.execution.borrow_mut() = Some(result.clone());
            let control = events.emit(GraphExecutionEvent::TraceFinished {
                trace_id: trace_id.clone(),
                node_count,
                requires_node_records,
                result: result.clone(),
            });
            let _ = execution.send(result.clone());
            // This existing graph event owner tracks the delegated native task;
            // losing a workload waiter cannot skip causal terminal publication.
            let mut finalized = std::panic::AssertUnwindSafe(
                delegate.finish_trace_reports(&trace_id, result.clone()),
            )
            .catch_unwind()
            .await
            .unwrap_or_else(|_| {
                crate::graph::execution::TraceFinalization::unacknowledged(
                    result.clone(),
                    TraceError::Other("graph placement finalization panicked".into()),
                )
            });
            let mut report_failure = TraceError::finalization_failures(
                finalized
                    .reporting
                    .as_ref()
                    .err()
                    .cloned()
                    .into_iter()
                    .chain(control.err()),
            );
            if let Some(error) = &report_failure {
                let _ = events.emit(GraphExecutionEvent::ReportFailure {
                    trace_id: trace_id.clone(),
                    error: error.to_string(),
                });
            }
            let terminal = match result {
                Err(primary) => Err(primary),
                Ok(_) => finalized.execution.clone(),
            };
            if let Err(error) = events.emit(GraphExecutionEvent::TraceComplete {
                trace_id,
                node_count,
                requires_node_records,
                result: terminal.clone(),
            }) {
                report_failure.get_or_insert(error);
            }
            finalized.execution = terminal;
            if let Some(error) = report_failure {
                finalized.reporting = Err(error);
            }
            owned_finalization.finish(finalized);
        });
        *finalization.task.borrow_mut() = Some(task);
        wait.await
            .map_err(|_| TraceError::Other("graph event owner lost execution delivery".into()))?
    }

    async fn finish_trace_reports(
        &self,
        trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        let finalization = self.pending_traces.borrow().get(trace_id).cloned();
        let Some(finalization) = finalization else {
            return crate::graph::execution::TraceFinalization::unacknowledged(
                execution,
                TraceError::Other(format!(
                    "graph trace {trace_id:?} has no evidence registration"
                )),
            );
        };
        let mut result = finalization.wait().await;
        // Poll in place: dropping a waiter must not detach the sole join handle.
        let joined = std::future::poll_fn(|cx| {
            use std::future::Future;
            match finalization.task.borrow_mut().as_mut() {
                Some(task) => std::pin::Pin::new(task).poll(cx).map(Some),
                None => std::task::Poll::Ready(None),
            }
        })
        .await;
        if let Some(joined) = joined {
            finalization.task.borrow_mut().take();
            if joined.is_err() {
                let error = TraceError::Other("graph event task did not finalize".into());
                result.reporting = Err(error.clone());
                result.retirement = Err(error);
            }
        }
        self.pending_traces.borrow_mut().remove(trace_id);
        result
    }

    fn cancel_inflight(&self) -> Result<(), TraceError> {
        self.delegate.cancel_inflight()
    }

    fn truncate_inflight(&self) -> Result<(), TraceError> {
        // The sending cutoff reaches the worker through this decorator. Without
        // this forward the trait's no-op default runs and the latch never
        // reaches `GraphWorkerBackend::truncate_inflight`, so a trace parked on
        // an edge/firing delay idles through the grace period instead of
        // truncating (graph arm).
        self.delegate.truncate_inflight()
    }

    fn set_prefill_limit(&self, limit: usize) -> Result<(), TraceError> {
        self.delegate.set_prefill_limit(limit)
    }

    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.delegate.record_memory(tracker);
    }

    async fn memory_census(
        &self,
        clock: Rc<dyn Clock>,
        budget_ns: i64,
    ) -> Vec<WorkerMemoryCensusEntry> {
        self.delegate.memory_census(clock, budget_ns).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_report_admission_sequence_clones_share_exhaustion_without_wrapping() {
        let sequence = GraphReportSessionSequence::new(None);
        assert_eq!(sequence.take().unwrap(), 0);
        assert_eq!(sequence.clone().take().unwrap(), 1);
        sequence.next.set(u64::MAX);
        assert!(sequence.take().is_err());
        assert!(sequence.clone().take().is_err());
        assert_eq!(sequence.next.get(), u64::MAX);
    }
}
