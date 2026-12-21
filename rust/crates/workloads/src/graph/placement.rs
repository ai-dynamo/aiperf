// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-trace placement seam and the single-reactor inline placement.
//!
//! [`TracePlacementFactory`] builds one worker-local backend per placement
//! worker. [`LocalTracePlacement`] runs every trace inline on the caller's
//! reactor. Worker pools that fan traces across OS threads live in the engine
//! and reach this crate's router-backed load accounting only through
//! [`feedback::PlacementFeedback`]; they share the owned-task finalization
//! bookkeeping ([`OwnedTraceFinalization`], [`TraceFinalizationGuard`]) and
//! the cancellation rejection ([`cancelled_trace`]) defined here.

pub mod feedback;

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::error::Error;
use std::fmt::{self, Display};
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::rc::Rc;
use std::sync::Arc;

use async_trait::async_trait;
use futures::FutureExt;
use tokio::sync::oneshot;

use crate::graph::errors::TraceError;
use crate::graph::execution::{TraceCompletion, TraceFinalization, TracePlacement};
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::graph::model::GraphTraceProgram;

/// Successfully prepared per-phase placement width, not productive OS threads.
/// All eagerly prepared phase placements in one group must have the same width.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct PreparedGraphAllocation(std::num::NonZeroU32);

impl PreparedGraphAllocation {
    /// Bind a concrete ready roster length to a positive portable count.
    pub fn new(width: usize) -> anyhow::Result<Self> {
        let width = u32::try_from(width)
            .map_err(|_| anyhow::anyhow!("prepared graph placement width exceeds u32"))?;
        let width = std::num::NonZeroU32::new(width)
            .ok_or_else(|| anyhow::anyhow!("prepared graph placement width must be positive"))?;
        Ok(Self(width))
    }

    /// Positive prepared width on the coordinated terminal wire.
    pub fn width(self) -> u32 {
        self.0.get()
    }
}

/// Builds one worker-local backend after entering its owning OS thread.
///
/// Factory state must be shareable, but the returned backend deliberately need
/// not be `Send` or `Sync`: it never leaves that worker's `LocalSet`.
pub trait TracePlacementFactory: Send + Sync {
    /// Construct the backend owned by `worker_id`.
    ///
    /// `clock` overrides the backend's time source. Thread-per-core workers pass
    /// `None` and let the factory build a `RealClock` bound to each worker's own
    /// reactor (the `!Send` clock cannot cross the thread boundary, so it is
    /// reconstructed from a `Send` anchor). The single-reactor inline placement
    /// passes `Some(injected_clock)` — the run's `SimClock` under a virtual run —
    /// so its `Clock::sleep`s are virtual-time events the idle-pump can advance
    /// rather than Tokio timer sleeps (timers remain disabled on the virtual pump).
    fn create_backend(
        &self,
        worker_id: usize,
        clock: Option<Rc<dyn aiperf_core::clock::Clock>>,
    ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError>;
}

/// The classified error for a trace rejected because its placement was
/// cancelled before the trace started.
pub fn cancelled_trace(trace_id: &str) -> TraceError {
    TraceError::Cancelled(format!(
        "graph trace {trace_id:?} was rejected after placement cancellation"
    ))
}

/// Single-reactor whole-trace placement: every trace runs inline on the
/// caller's current-thread reactor, spawning no worker OS threads.
///
/// The thread-per-core placement is the online default because it fans traces
/// across cores for throughput, but it is fundamentally incompatible with a
/// virtual [`aiperf_core::clock::SimClock`]: each worker thread owns its own reactor,
/// and the coordinator's `drive_sim` idle-pump can only advance the sleepers of
/// the *one* reactor it drives. Under sim, work placed on worker threads simply
/// never has its virtual-time arrivals advanced, so the replay stalls after the
/// first root node. This placement collapses all per-trace execution onto the
/// coordinator's single reactor — the same reactor `drive_sim` drives — so every
/// node's `Clock::sleep` is a schedulable virtual-time event. The coordinator
/// still `spawn_local`s each `execute_trace`, so independent traces overlap
/// concurrently on that one reactor exactly as they would across worker threads.
///
/// One backend is built eagerly on the current thread (it is `!Send`, so it can
/// never leave this reactor) and shared by every concurrent trace, matching how
/// a thread-per-core worker's single backend serves all traces routed to it.
pub struct LocalTracePlacement {
    backend: Rc<dyn TracePlacement>,
    reports: RefCell<HashMap<String, Rc<OwnedTraceFinalization>>>,
}

impl LocalTracePlacement {
    /// Build the current-thread backend from `factory` (worker slot `0`) over the
    /// injected `clock` — the run's single reactor clock, so a virtual `SimClock`
    /// drives the backend's sleeps in virtual time.
    pub fn new(
        factory: Arc<dyn TracePlacementFactory>,
        clock: Rc<dyn aiperf_core::clock::Clock>,
    ) -> Result<Self, GraphPlacementError> {
        Ok(Self {
            backend: factory.create_backend(0, Some(clock))?,
            reports: RefCell::new(HashMap::new()),
        })
    }
}

#[async_trait(?Send)]
impl TracePlacement for LocalTracePlacement {
    async fn execute_trace(
        &self,
        plan: GraphTraceProgram,
        cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        let trace_id = plan.profiling.trace.id.clone();
        if self.reports.borrow().contains_key(&trace_id) {
            return Err(TraceError::Other(format!(
                "graph trace {trace_id:?} already owns local finalization"
            )));
        }
        let reports = Rc::new(OwnedTraceFinalization::default());
        self.reports
            .borrow_mut()
            .insert(trace_id.clone(), reports.clone());
        let backend = self.backend.clone();
        let owned_reports = reports.clone();
        let guard = TraceFinalizationGuard(owned_reports.clone());
        let (execution, wait) = oneshot::channel();
        let task = tokio::task::spawn_local(async move {
            let _guard = guard;
            let result = AssertUnwindSafe(backend.execute_trace(plan, cancellation))
                .catch_unwind()
                .await
                .unwrap_or_else(|_| Err(TraceError::Other("graph execution task panicked".into())));
            owned_reports.record_execution(result.clone());
            let _ = execution.send(result.clone());
            // The original owned task drives this even when delivery succeeded
            // and its execution waiter is subsequently dropped or force-aborted.
            let finalized =
                AssertUnwindSafe(backend.finish_trace_reports(&trace_id, result.clone()))
                    .catch_unwind()
                    .await
                    .unwrap_or_else(|_| {
                        TraceFinalization::unacknowledged(
                            result,
                            TraceError::Other("graph report/evidence finalization panicked".into()),
                        )
                    });
            owned_reports.finish(finalized);
        });
        *reports.task.borrow_mut() = Some(task);
        wait.await
            .map_err(|_| TraceError::Other("local graph task lost execution delivery".into()))?
    }

    async fn finish_trace_reports(
        &self,
        trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        let reports = self.reports.borrow().get(trace_id).cloned();
        let Some(reports) = reports else {
            return TraceFinalization::unacknowledged(
                execution,
                TraceError::Other(format!(
                    "graph trace {trace_id:?} has no local finalization registration"
                )),
            );
        };
        let mut finalized = reports.wait().await;
        let joined = reports.join_task().await;
        finalized.retirement = TraceError::finalization_failures(
            finalized.retirement.err().into_iter().chain(joined.err()),
        )
        .map_or(Ok(()), Err);
        self.reports.borrow_mut().remove(trace_id);
        finalized
    }

    fn cancel_inflight(&self) -> Result<(), TraceError> {
        self.backend.cancel_inflight()
    }

    fn truncate_inflight(&self) -> Result<(), TraceError> {
        self.backend.truncate_inflight()
    }

    fn set_prefill_limit(&self, limit: usize) -> Result<(), TraceError> {
        self.backend.set_prefill_limit(limit)
    }

    fn record_memory(&self, tracker: &mut MemoryTracker) {
        // The single-reactor placement's retained state is its one inline
        // backend; delegate so the default `memory_census` walk sees the real
        // worker-scope structures instead of this wrapper's handle.
        self.backend.record_memory(tracker);
    }
}

/// Owned-task custody of one trace's execution, report finalization and task
/// retirement.
///
/// The task that executes a trace always drives its finalization and records
/// each outcome here; a later report barrier only waits on it, so a dropped or
/// aborted waiter never loses finalization.
#[derive(Default)]
pub struct OwnedTraceFinalization {
    execution: RefCell<Option<Result<TraceCompletion, TraceError>>>,
    result: RefCell<Option<TraceFinalization>>,
    joined: RefCell<Option<Result<(), TraceError>>>,
    task_id: Cell<Option<tokio::task::Id>>,
    changed: tokio::sync::Notify,
    task: RefCell<Option<tokio::task::JoinHandle<()>>>,
}

impl OwnedTraceFinalization {
    /// Record the trace's execution outcome before finalization starts.
    pub fn record_execution(&self, execution: Result<TraceCompletion, TraceError>) {
        *self.execution.borrow_mut() = Some(execution);
    }

    /// Record the owning task's identity so a failed join can be matched back
    /// to this trace.
    pub fn set_task_id(&self, id: tokio::task::Id) {
        self.task_id.set(Some(id));
    }

    /// The owning task's identity, once recorded.
    pub fn task_id(&self) -> Option<tokio::task::Id> {
        self.task_id.get()
    }

    /// Publish the finished report/evidence finalization and wake waiters.
    pub fn finish(&self, result: crate::graph::execution::TraceFinalization) {
        *self.result.borrow_mut() = Some(result);
        self.changed.notify_waiters();
    }

    /// Publish the owning task's retirement and wake waiters.
    pub fn acknowledge_join(&self, result: Result<(), TraceError>) {
        *self.joined.borrow_mut() = Some(result);
        self.changed.notify_waiters();
    }

    /// Wait for the owning task's retirement, joining the locally held task
    /// handle when no retirement has been acknowledged yet.
    pub async fn join_task(&self) -> Result<(), TraceError> {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if let Some(result) = self.joined.borrow().clone() {
                return result;
            }
            let next = std::future::poll_fn(|cx| {
                let mut task = self.task.borrow_mut();
                match task.as_mut() {
                    Some(task) => std::pin::Pin::new(task).poll(cx),
                    None => std::task::Poll::Pending,
                }
            });
            tokio::pin!(next);
            let result = tokio::select! {
                biased;
                result = &mut next => result.map_err(|_| TraceError::Other("graph finalization task failed before join acknowledgement".into())),
                () = &mut changed => continue,
            };
            self.task.borrow_mut().take();
            self.acknowledge_join(result.clone());
            return result;
        }
    }

    /// Wait for the published report/evidence finalization.
    pub async fn wait(&self) -> crate::graph::execution::TraceFinalization {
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

/// Publishes an unacknowledged finalization and a failed retirement if the
/// owning task ends (returns early, panics or is aborted) before it finished
/// finalization, so waiters never hang on a vanished task.
pub struct TraceFinalizationGuard(pub Rc<OwnedTraceFinalization>);

impl Drop for TraceFinalizationGuard {
    fn drop(&mut self) {
        if self.0.result.borrow().is_none() {
            let error = TraceError::Other(
                "owned graph task ended before report/evidence finalization".into(),
            );
            let execution = self
                .0
                .execution
                .borrow()
                .clone()
                .unwrap_or_else(|| Err(error.clone()));
            self.0
                .finish(TraceFinalization::unacknowledged(execution, error.clone()));
            self.0.acknowledge_join(Err(error));
        }
    }
}

/// Worker construction or placement setup failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphPlacementError(pub String);

impl Display for GraphPlacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for GraphPlacementError {}
