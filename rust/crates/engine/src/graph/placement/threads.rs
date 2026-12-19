// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native thread-per-core whole-trace placement.
//!
//! The pool assigns complete traces to OS threads through the graph crate's
//! router-backed load accounting
//! ([`aiperf_workloads::graph::placement::feedback::PlacementFeedback`]), which applies
//! `aiperf-routing`'s Python-parity least-loaded selection. Each worker owns a
//! current-thread Tokio runtime, a `LocalSet`, and its backend, preserving the
//! graph executor's lock-free thread-per-core execution model.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::rc::Rc;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use aiperf_core::clock::Clock;
use aiperf_core::clock::timeout_at;
use aiperf_core::host_probe::memory_footprint::MemoryFootprint;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::graph::model::GraphTraceProgram;
use aiperf_workloads::graph::errors::TraceError;
use aiperf_workloads::graph::execution::{
    TraceCancellation, TraceCompletion, TraceFinalization, TracePlacement, WorkerMemoryCensusEntry,
};
use aiperf_workloads::graph::placement::feedback::{PlacementFeedback, trace_router_feedback};
use aiperf_workloads::graph::placement::{
    GraphPlacementError, OwnedTraceFinalization, TraceFinalizationGuard, TracePlacementFactory,
    cancelled_trace,
};
use async_trait::async_trait;
use futures::FutureExt;
use tokio::sync::{mpsc, oneshot};
use tokio::task::{JoinSet, LocalSet};

/// Bounded virtual stack for nested graph execution futures.
/// Pages become resident only as the worker actually uses them.
const GRAPH_WORKER_STACK_BYTES: usize = 16 * 1024 * 1024;

/// Total blocking acknowledgement budget for one control fanout. This bounds
/// all workers together, but does not make the synchronous caller nonblocking.
const CONTROL_ACK_TIMEOUT: Duration = Duration::from_secs(30);

/// Native thread-per-core whole-trace placement backend.
pub struct ThreadPerCoreTracePlacement {
    senders: Vec<mpsc::UnboundedSender<WorkerCommand>>,
    controls: Vec<mpsc::UnboundedSender<WorkerControl>>,
    /// Owns worker selection. Placement decides *where* a trace runs only
    /// through this router-backed feedback, so graph traces load-balance and
    /// tie-break by the same Python-parity rules individual credits do.
    feedback: Box<dyn PlacementFeedback + Send>,
    /// Preserve execution placement until the same trace's report barrier returns.
    report_targets: RefCell<HashMap<String, usize>>,
    cancelled: Cell<bool>,
    threads: RefCell<Vec<JoinHandle<()>>>,
    /// Total acknowledgement budget for one synchronous control fanout;
    /// see [`CONTROL_ACK_TIMEOUT`]. This is not an async deadline: the caller
    /// still blocks while acknowledgements are pending.
    control_ack_timeout: Duration,
}

impl ThreadPerCoreTracePlacement {
    /// Start `worker_count` current-thread runtimes and build one backend each.
    ///
    /// Each worker's whole-trace command queue is unbounded: the number of
    /// in-flight traces is already bounded by the run's concurrency, and a
    /// bounded queue would park the producer and distort measurement.
    pub fn new(
        worker_count: usize,
        factory: Arc<dyn TracePlacementFactory>,
    ) -> Result<Self, GraphPlacementError> {
        if worker_count == 0 {
            return Err(GraphPlacementError(
                "graph placement requires at least one worker".into(),
            ));
        }

        let mut senders = Vec::with_capacity(worker_count);
        let mut controls = Vec::with_capacity(worker_count);
        let mut threads = Vec::with_capacity(worker_count);
        for worker_id in 0..worker_count {
            let (command_tx, command_rx) = mpsc::unbounded_channel();
            let (control_tx, control_rx) = mpsc::unbounded_channel();
            let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
            let worker_factory = factory.clone();
            let thread = match std::thread::Builder::new()
                .name(format!("aiperf-graph-{worker_id}"))
                .stack_size(GRAPH_WORKER_STACK_BYTES)
                .spawn(move || {
                    worker_thread(worker_id, worker_factory, command_rx, control_rx, ready_tx)
                }) {
                Ok(thread) => thread,
                Err(error) => {
                    stop_workers(senders, controls, threads);
                    return Err(GraphPlacementError(format!(
                        "failed to spawn graph worker {worker_id}: {error}"
                    )));
                }
            };
            senders.push(command_tx);
            controls.push(control_tx);
            threads.push(thread);

            match ready_rx.recv() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    stop_workers(senders, controls, threads);
                    return Err(GraphPlacementError(error));
                }
                Err(error) => {
                    stop_workers(senders, controls, threads);
                    return Err(GraphPlacementError(format!(
                        "graph worker {worker_id} exited during startup: {error}"
                    )));
                }
            }
        }

        let feedback = match trace_router_feedback(worker_count) {
            Ok(feedback) => feedback,
            Err(error) => {
                stop_workers(senders, controls, threads);
                return Err(error);
            }
        };
        Ok(Self {
            senders,
            controls,
            feedback,
            report_targets: RefCell::new(HashMap::new()),
            cancelled: Cell::new(false),
            threads: RefCell::new(threads),
            control_ack_timeout: CONTROL_ACK_TIMEOUT,
        })
    }

    /// Shorten the control-acknowledgement bound for a test.
    #[cfg(test)]
    fn with_control_ack_timeout(mut self, timeout: Duration) -> Self {
        self.control_ack_timeout = timeout;
        self
    }

    /// Number of native placement workers.
    pub fn worker_count(&self) -> usize {
        self.senders.len()
    }
}

#[async_trait(?Send)]
impl TracePlacement for ThreadPerCoreTracePlacement {
    async fn execute_trace(
        &self,
        plan: GraphTraceProgram,
        cancellation: Option<TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        if self.cancelled.get()
            || cancellation
                .as_ref()
                .is_some_and(TraceCancellation::is_cancelled)
        {
            return Err(cancelled_trace(&plan.profiling.trace.id));
        }
        // Routing borrows the router synchronously and returns a reservation;
        // the borrow must not span the awaits below. The reservation releases
        // on drop, so a worker's router-side load stays equal to its true
        // count of in-flight traces on every exit -- including this future
        // being cancelled while parked on `result_rx`, which no manual settle
        // call site could have covered.
        let reservation = self.feedback.reserve(&plan.profiling.trace.id)?;
        let worker_id = reservation.worker_index();
        let trace_id = plan.profiling.trace.id.clone();
        if self.report_targets.borrow().contains_key(&trace_id) {
            return Err(TraceError::Other(format!(
                "graph trace {trace_id:?} still owns a report placement"
            )));
        }
        self.report_targets
            .borrow_mut()
            .insert(trace_id.clone(), worker_id);
        let (result_tx, result_rx) = oneshot::channel();
        // Registration and enqueue have no cancellation point between them.
        // A recovery finish command follows this execute on the same queue.
        if self.senders[worker_id]
            .send(WorkerCommand::Execute {
                plan: Box::new(plan),
                cancellation,
                result: result_tx,
            })
            .is_err()
        {
            self.report_targets.borrow_mut().remove(&trace_id);
            self.lose_worker(worker_id);
            return Err(TraceError::Other(format!(
                "graph placement worker {worker_id} is not available"
            )));
        }
        result_rx.await.map_err(|_| {
            // The worker dropped this trace's result sender without replying.
            // That is NOT worker loss on its own: `worker_loop` deliberately
            // tolerates a panicked trace task (its `join_next` `JoinError` is
            // swallowed) and keeps serving later traces on the same thread,
            // so deregistering here would silently drain a live core.
            //
            // `worker_loop` owns its command receiver by value and drops it
            // only when the loop breaks or the thread unwinds, so a closed
            // command channel is the one signal that the loop itself is gone.
            // If the thread is merely mid-teardown and the channel has not
            // closed yet, the next send to this worker fails and takes the
            // send-failure path above, which does report the loss.
            if self.senders[worker_id].is_closed() {
                self.lose_worker(worker_id);
            }
            TraceError::Other(format!(
                "graph placement worker {worker_id} exited before returning its trace"
            ))
        })?
    }

    async fn finish_trace_reports(
        &self,
        trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> TraceFinalization {
        let worker_id = self.report_targets.borrow().get(trace_id).copied();
        let Some(worker_id) = worker_id else {
            return TraceFinalization::unacknowledged(
                execution,
                TraceError::Other(format!(
                    "graph trace {trace_id:?} has no registered report placement"
                )),
            );
        };
        let (result, wait) = oneshot::channel();
        if self.senders[worker_id]
            .send(WorkerCommand::FinishTraceReports {
                trace_id: trace_id.to_owned(),
                execution: execution.clone(),
                result,
            })
            .is_err()
        {
            return TraceFinalization::unacknowledged(
                execution,
                TraceError::Other(format!(
                    "graph worker {worker_id} closed before report finalization"
                )),
            );
        }
        let mut finalized = match wait.await {
            Ok(finalized) => finalized,
            Err(_) => {
                return TraceFinalization::unacknowledged(
                    execution,
                    TraceError::Other(format!(
                        "graph worker {worker_id} lost trace report finalization"
                    )),
                );
            }
        };
        // Receipt acceptance does not revise the already acknowledged owner join.
        let released = self.controls[worker_id]
            .send(WorkerControl::ReleaseTraceReports {
                trace_id: trace_id.to_owned(),
            })
            .map_err(|_| {
                TraceError::Other(format!(
                    "graph worker {worker_id} lost report acceptance acknowledgement"
                ))
            });
        finalized.reporting = TraceError::finalization_failures(
            finalized.reporting.err().into_iter().chain(released.err()),
        )
        .map_or(Ok(()), Err);
        self.report_targets.borrow_mut().remove(trace_id);
        finalized
    }

    fn cancel_inflight(&self) -> Result<(), TraceError> {
        self.cancelled.set(true);
        self.broadcast_control(|_worker_id, ack| WorkerControl::CancelInflight { ack })
    }

    fn truncate_inflight(&self) -> Result<(), TraceError> {
        // The sending cutoff is not a cancellation: worker-local traces latch
        // truncation and still drain their admitted requests. Broadcast to every
        // worker because the cutoff is run-wide, not per-trace.
        self.broadcast_control(|_worker_id, ack| WorkerControl::TruncateInflight { ack })
    }

    fn set_prefill_limit(&self, limit: usize) -> Result<(), TraceError> {
        if limit == 0 {
            return Err(TraceError::Other(
                "graph prefill limit must be positive".into(),
            ));
        }
        let shards = shard_global_limit(limit, self.worker_count());
        self.broadcast_control(|worker_id, ack| WorkerControl::SetPrefillLimit {
            limit: shards[worker_id],
            ack,
        })?;
        // A worker whose prefill shard is exhausted keeps its in-flight
        // traces but must not be selected for another one; the router's
        // dispatchability flag excludes it from least-loaded candidates
        // without removing it or disturbing its load accounting.
        for (worker_id, shard) in shards.iter().enumerate() {
            self.feedback.set_dispatchable(worker_id, *shard > 0);
        }
        Ok(())
    }

    fn record_memory(&self, tracker: &mut MemoryTracker) {
        // The pool's retained state lives on its worker threads and is covered
        // by `memory_census`; the coordinator-side handles are not
        // instrumented beyond this label.
        tracker.unknown("graph.placement.thread_per_core_pool_handles");
    }

    async fn memory_census(
        &self,
        clock: Rc<dyn Clock>,
        budget_ns: i64,
    ) -> Vec<WorkerMemoryCensusEntry> {
        // Fan one census request to every worker; each worker walks its own
        // thread-local state between commands and answers on a oneshot. A
        // shared clock deadline bounds the combined wait: a worker that
        // cannot answer in budget is reported unavailable, never silently
        // dropped and never allowed to fail the run.
        let mut pending = Vec::with_capacity(self.controls.len());
        for (worker_id, sender) in self.controls.iter().enumerate() {
            let (ack_tx, ack_rx) = oneshot::channel();
            match sender.send(WorkerControl::MemorySnapshot { ack: ack_tx }) {
                Ok(()) => pending.push((worker_id, Some(ack_rx))),
                Err(_) => pending.push((worker_id, None)),
            }
        }
        let deadline_ns = clock.now_ns().saturating_add(budget_ns);
        let mut entries = Vec::with_capacity(pending.len());
        for (worker_id, ack) in pending {
            let result = match ack {
                Some(ack) => match timeout_at(&clock, deadline_ns, ack).await {
                    // No timeout, channel delivered: the worker's own answer.
                    Ok(Ok(payload)) => payload,
                    Ok(Err(_closed)) => Err(format!(
                        "graph placement worker {worker_id} exited before answering its memory census"
                    )),
                    Err(_) => Err(format!(
                        "graph placement worker {worker_id} exceeded its memory census budget"
                    )),
                },
                None => Err(format!(
                    "graph placement worker {worker_id} is unavailable for memory census"
                )),
            };
            entries.push(WorkerMemoryCensusEntry {
                worker_id: format!("worker_{worker_id}"),
                result,
            });
        }
        entries
    }
}

impl ThreadPerCoreTracePlacement {
    /// Drop a worker that can no longer run traces from routing, reclaiming
    /// every reservation it still owned.
    fn lose_worker(&self, worker_id: usize) {
        if let Some(loss) = self.feedback.worker_lost(worker_id)
            && loss.anomalous
        {
            tracing::warn!(
                worker_id,
                orphaned_traces = loss.orphaned_traces,
                "graph placement worker was lost with in-flight traces"
            );
        }
    }

    fn broadcast_control(
        &self,
        control: impl Fn(usize, std::sync::mpsc::SyncSender<Result<(), String>>) -> WorkerControl,
    ) -> Result<(), TraceError> {
        // This synchronous API has no injected Clock. Bound its blocking wait
        // with one monotonic budget, not one budget per worker. A future async
        // acknowledgement lifecycle must also update the phase/actuator callers;
        // the in-file precedent for that design is `memory_census` below, which
        // waits on the injected clock through `timeout_at`.
        let started = Instant::now();
        let mut errors = Vec::new();
        let mut pending = Vec::with_capacity(self.controls.len());
        for (worker_id, sender) in self.controls.iter().enumerate() {
            let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
            if sender.send(control(worker_id, ack_tx)).is_err() {
                errors.push(format!(
                    "graph placement worker {worker_id} is unavailable for control updates"
                ));
                continue;
            }
            pending.push((worker_id, ack_rx));
        }
        // Every worker has received its update before any acknowledgement wait.
        // recv_timeout(0) still accepts an already queued reply after the shared
        // budget expires, preserving rejection/disconnection diagnostics too.
        for (worker_id, ack_rx) in pending {
            let remaining = self.control_ack_timeout.saturating_sub(started.elapsed());
            match ack_rx.recv_timeout(remaining) {
                Ok(Ok(())) => {}
                Ok(Err(error)) => errors.push(format!(
                    "graph placement worker {worker_id} rejected its control update: {error}"
                )),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => errors.push(format!(
                    // Report the budget this worker actually had, not the full
                    // shared timeout: once an earlier worker consumes the
                    // budget, the rest are polled with `remaining == 0` and
                    // must not be blamed for the one that stalled.
                    "graph placement worker {worker_id} did not acknowledge its control update \
                     within {:?}",
                    remaining
                )),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => errors.push(format!(
                    "graph placement worker {worker_id} exited before acknowledging its control update"
                )),
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(TraceError::Other(format!(
                "graph placement control fanout failed: {}",
                errors.join("; ")
            )))
        }
    }
}

fn shard_global_limit(limit: usize, worker_count: usize) -> Vec<usize> {
    let quotient = limit / worker_count;
    let remainder = limit % worker_count;
    (0..worker_count)
        .map(|worker_id| quotient + usize::from(worker_id < remainder))
        .collect()
}

impl Drop for ThreadPerCoreTracePlacement {
    fn drop(&mut self) {
        self.senders.clear();
        self.controls.clear();
        for thread in self.threads.get_mut().drain(..) {
            let _ = thread.join();
        }
    }
}

enum WorkerCommand {
    Execute {
        plan: Box<GraphTraceProgram>,
        cancellation: Option<TraceCancellation>,
        result: oneshot::Sender<Result<TraceCompletion, TraceError>>,
    },
    // The same queue orders finalization after accepted execution registration.
    FinishTraceReports {
        trace_id: String,
        execution: Result<TraceCompletion, TraceError>,
        result: oneshot::Sender<TraceFinalization>,
    },
}

enum WorkerControl {
    ReleaseTraceReports {
        trace_id: String,
    },
    CancelInflight {
        ack: std::sync::mpsc::SyncSender<Result<(), String>>,
    },
    TruncateInflight {
        ack: std::sync::mpsc::SyncSender<Result<(), String>>,
    },
    SetPrefillLimit {
        limit: usize,
        ack: std::sync::mpsc::SyncSender<Result<(), String>>,
    },
    /// One worker-scope retained-memory census; the worker walks its own
    /// thread-local state and answers with the finished footprint. Unlike the
    /// synchronous control acks above, the caller awaits this answer under a
    /// clock-bounded budget and reports a late worker as unavailable.
    MemorySnapshot {
        ack: oneshot::Sender<Result<MemoryFootprint, String>>,
    },
}

fn worker_thread(
    worker_id: usize,
    factory: Arc<dyn TracePlacementFactory>,
    commands: mpsc::UnboundedReceiver<WorkerCommand>,
    controls: mpsc::UnboundedReceiver<WorkerControl>,
    ready: std::sync::mpsc::SyncSender<Result<(), String>>,
) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let _ = ready.send(Err(format!(
                "failed to create graph worker {worker_id} runtime: {error}"
            )));
            return;
        }
    };
    let local = LocalSet::new();
    // Keep the worker orchestration future off the stack: command dispatch,
    // per-trace execution, and finalization all contribute to its state size.
    runtime.block_on(local.run_until(Box::pin(async move {
        let backend = match factory.create_backend(worker_id, None) {
            Ok(backend) => backend,
            Err(error) => {
                let _ = ready.send(Err(format!(
                    "failed to initialize graph worker {worker_id}: {error}"
                )));
                return;
            }
        };
        if ready.send(Ok(())).is_err() {
            return;
        }

        worker_loop(backend, commands, controls).await;
    })));
}

async fn worker_loop(
    backend: Rc<dyn TracePlacement>,
    mut commands: mpsc::UnboundedReceiver<WorkerCommand>,
    mut controls: mpsc::UnboundedReceiver<WorkerControl>,
) {
    let mut active: JoinSet<Option<Rc<OwnedTraceFinalization>>> = JoinSet::new();
    let reports = Rc::new(RefCell::new(
        HashMap::<String, Rc<OwnedTraceFinalization>>::new(),
    ));
    let mut cancelled = false;
    loop {
        tokio::select! {
            biased;
            control = controls.recv() => match control {
                Some(WorkerControl::ReleaseTraceReports { trace_id }) => {
                    reports.borrow_mut().remove(&trace_id);
                }
                Some(WorkerControl::CancelInflight { ack }) => {
                    cancelled = true;
                    let result = backend.cancel_inflight().map_err(|error| error.to_string());
                    let _ = ack.send(result);
                }
                Some(WorkerControl::TruncateInflight { ack }) => {
                    let result = backend
                        .truncate_inflight()
                        .map_err(|error| error.to_string());
                    let _ = ack.send(result);
                }
                Some(WorkerControl::SetPrefillLimit { limit, ack }) => {
                    let result = backend
                        .set_prefill_limit(limit)
                        .map_err(|error| error.to_string());
                    let _ = ack.send(result);
                }
                Some(WorkerControl::MemorySnapshot { ack }) => {
                    // The census runs between commands on the worker's own
                    // reactor, never inside a trace task, so the tracker never
                    // races or leaves this thread.
                    let mut tracker = MemoryTracker::default();
                    backend.record_memory(&mut tracker);
                    let _ = ack.send(Ok(tracker.finish()));
                }
                None => break,
            },
            command = commands.recv() => match command {
                Some(WorkerCommand::FinishTraceReports { trace_id, execution, result }) => {
                    let completion = reports.borrow().get(&trace_id).cloned();
                    if let Some(completion) = completion {
                        active.spawn_local(async move {
                            let mut finalized = completion.wait().await;
                            let joined = completion.join_task().await;
                            finalized.retirement = TraceError::finalization_failures(
                                finalized.retirement.err().into_iter().chain(joined.err())
                            ).map_or(Ok(()), Err);
                            // A send is not caller acceptance; retain the cache
                            // until ReleaseTraceReports acknowledges receipt.
                            let _ = result.send(finalized);
                            None
                        });
                    } else {
                        let finalized = TraceFinalization::unacknowledged(execution,
                            TraceError::Other(format!("graph trace {trace_id:?} has no owned worker finalization")));
                        let _ = result.send(finalized);
                    }
                }
                Some(WorkerCommand::Execute { plan, result, .. }) if cancelled => {
                    reject_trace(plan.profiling.trace.id, result, &reports);
                }
                Some(WorkerCommand::Execute { plan, cancellation, result }) => {
                    if cancellation.as_ref().is_some_and(TraceCancellation::is_cancelled) {
                        reject_trace(plan.profiling.trace.id, result, &reports);
                        continue;
                    }
                    let trace_id = plan.profiling.trace.id.clone();
                    if reports.borrow().contains_key(&trace_id) {
                        let _ = result.send(Err(TraceError::Other(format!("graph trace {trace_id:?} already owns worker finalization"))));
                        continue;
                    }
                    let completion = Rc::new(OwnedTraceFinalization::default());
                    reports.borrow_mut().insert(trace_id.clone(), completion.clone());
                    let guard = TraceFinalizationGuard(completion.clone());
                    let backend = backend.clone();
                    let owner = completion.clone();
                    let task = active.spawn_local(async move {
                        let _guard = guard;
                        let execution = AssertUnwindSafe(backend.execute_trace(*plan, cancellation))
                            .catch_unwind().await
                            .unwrap_or_else(|_| Err(TraceError::Other("graph execution task panicked".into())));
                        completion.record_execution(execution.clone());
                        let _ = result.send(execution.clone());
                        // Always drive finalization in the original owned task.
                        // A later FinishTraceReports command only waits for it.
                        let finalized = AssertUnwindSafe(backend.finish_trace_reports(&trace_id, execution.clone()))
                            .catch_unwind().await
                            .unwrap_or_else(|_| TraceFinalization::unacknowledged(execution,
                                TraceError::Other("graph report/evidence finalization panicked".into())));
                        completion.finish(finalized);
                        Some(completion)
                    });
                    owner.set_task_id(task.id());
                }
                None => break,
            },
            completed = active.join_next(), if !active.is_empty() => {
                acknowledge_worker_join(completed, &reports);
            }
        }
    }
    while let Some(completed) = active.join_next().await {
        acknowledge_worker_join(Some(completed), &reports);
    }
}

fn acknowledge_worker_join(
    completed: Option<Result<Option<Rc<OwnedTraceFinalization>>, tokio::task::JoinError>>,
    reports: &RefCell<HashMap<String, Rc<OwnedTraceFinalization>>>,
) {
    match completed {
        Some(Ok(Some(completion))) => completion.acknowledge_join(Ok(())),
        Some(Err(error)) => {
            let completion = reports
                .borrow()
                .values()
                .find(|completion| completion.task_id() == Some(error.id()))
                .cloned();
            if let Some(completion) = completion {
                completion.acknowledge_join(Err(TraceError::Other(
                    "graph worker task failed before retirement acknowledgement".into(),
                )));
            }
        }
        _ => {}
    }
}

fn reject_trace(
    trace_id: String,
    result: oneshot::Sender<Result<TraceCompletion, TraceError>>,
    reports: &RefCell<HashMap<String, Rc<OwnedTraceFinalization>>>,
) {
    let execution = Err(cancelled_trace(&trace_id));
    let completion = Rc::new(OwnedTraceFinalization::default());
    completion.record_execution(execution.clone());
    completion.finish(TraceFinalization::reportless(execution.clone()));
    completion.acknowledge_join(Ok(()));
    reports.borrow_mut().insert(trace_id, completion);
    let _ = result.send(execution);
}

fn stop_workers(
    senders: Vec<mpsc::UnboundedSender<WorkerCommand>>,
    controls: Vec<mpsc::UnboundedSender<WorkerControl>>,
    threads: Vec<JoinHandle<()>>,
) {
    drop(senders);
    drop(controls);
    for thread in threads {
        let _ = thread.join();
    }
}

#[cfg(test)]
mod report_tests;

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use tokio::sync::Notify;

    use super::*;
    use aiperf_core::model::graph::model::{GraphRecord, GraphTracePlan, TraceRecord};

    struct RecordingFactory {
        placements: Arc<Mutex<Vec<(usize, String)>>>,
        prefill_limits: Arc<Mutex<Vec<(usize, usize)>>>,
    }

    impl TracePlacementFactory for RecordingFactory {
        fn create_backend(
            &self,
            worker_id: usize,
            _clock: Option<Rc<dyn aiperf_core::clock::Clock>>,
        ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
            Ok(Rc::new(RecordingWorker {
                worker_id,
                placements: self.placements.clone(),
                prefill_limits: self.prefill_limits.clone(),
            }))
        }
    }

    struct RecordingWorker {
        worker_id: usize,
        placements: Arc<Mutex<Vec<(usize, String)>>>,
        prefill_limits: Arc<Mutex<Vec<(usize, usize)>>>,
    }

    /// Holds every trace in flight until the test releases it, so placement
    /// decisions are made against real, non-zero worker load.
    struct ParkingFactory {
        placements: Arc<Mutex<Vec<(usize, String)>>>,
        entered: Arc<tokio::sync::Semaphore>,
        release: Arc<tokio::sync::Semaphore>,
    }

    impl TracePlacementFactory for ParkingFactory {
        fn create_backend(
            &self,
            worker_id: usize,
            _clock: Option<Rc<dyn aiperf_core::clock::Clock>>,
        ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
            Ok(Rc::new(ParkingWorker {
                worker_id,
                placements: self.placements.clone(),
                entered: self.entered.clone(),
                release: self.release.clone(),
            }))
        }
    }

    struct ParkingWorker {
        worker_id: usize,
        placements: Arc<Mutex<Vec<(usize, String)>>>,
        entered: Arc<tokio::sync::Semaphore>,
        release: Arc<tokio::sync::Semaphore>,
    }

    #[async_trait(?Send)]
    impl TracePlacement for ParkingWorker {
        async fn execute_trace(
            &self,
            plan: GraphTraceProgram,
            cancellation: Option<TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            self.placements
                .lock()
                .unwrap()
                .push((self.worker_id, plan.profiling.trace.id));
            self.entered.add_permits(1);
            self.release
                .acquire()
                .await
                .expect("the test never closes the release semaphore")
                .forget();
            Ok(TraceCompletion::Exhausted)
        }
        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> TraceFinalization {
            TraceFinalization::reportless(execution)
        }
    }

    /// Panics on the trace named `boom` and serves every other trace
    /// normally, so a test can prove one panicked trace does not cost the
    /// placement its worker.
    struct PanickingFactory {
        served: Arc<Mutex<Vec<String>>>,
    }

    impl TracePlacementFactory for PanickingFactory {
        fn create_backend(
            &self,
            _worker_id: usize,
            _clock: Option<Rc<dyn aiperf_core::clock::Clock>>,
        ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
            Ok(Rc::new(PanickingWorker {
                served: self.served.clone(),
            }))
        }
    }

    struct PanickingWorker {
        served: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait(?Send)]
    impl TracePlacement for PanickingWorker {
        async fn execute_trace(
            &self,
            plan: GraphTraceProgram,
            cancellation: Option<TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            assert_ne!(
                plan.profiling.trace.id, "boom",
                "intentional trace panic under test"
            );
            self.served.lock().unwrap().push(plan.profiling.trace.id);
            Ok(TraceCompletion::Exhausted)
        }
        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> TraceFinalization {
            TraceFinalization::reportless(execution)
        }
    }

    struct FanoutFactory {
        cancellations: Arc<Mutex<Vec<usize>>>,
        truncations: Arc<Mutex<Vec<usize>>>,
        failing_worker: usize,
    }

    impl TracePlacementFactory for FanoutFactory {
        fn create_backend(
            &self,
            worker_id: usize,
            _clock: Option<Rc<dyn aiperf_core::clock::Clock>>,
        ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
            Ok(Rc::new(FanoutWorker {
                worker_id,
                cancellations: self.cancellations.clone(),
                truncations: self.truncations.clone(),
                failing_worker: self.failing_worker,
            }))
        }
    }

    struct FanoutWorker {
        worker_id: usize,
        cancellations: Arc<Mutex<Vec<usize>>>,
        truncations: Arc<Mutex<Vec<usize>>>,
        failing_worker: usize,
    }

    #[async_trait(?Send)]
    impl TracePlacement for FanoutWorker {
        async fn execute_trace(
            &self,
            _plan: GraphTraceProgram,
            cancellation: Option<TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            Ok(TraceCompletion::Exhausted)
        }
        fn cancel_inflight(&self) -> Result<(), TraceError> {
            self.cancellations.lock().unwrap().push(self.worker_id);
            if self.worker_id == self.failing_worker {
                Err(TraceError::Other(format!(
                    "intentional worker {} cancellation failure",
                    self.worker_id
                )))
            } else {
                Ok(())
            }
        }
        fn truncate_inflight(&self) -> Result<(), TraceError> {
            self.truncations.lock().unwrap().push(self.worker_id);
            Ok(())
        }
        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> TraceFinalization {
            TraceFinalization::reportless(execution)
        }
    }

    #[derive(Default)]
    struct CancellableWorkerState {
        started: AtomicBool,
        cancelled: AtomicBool,
        terminal_cleanups: AtomicUsize,
        wake: Notify,
    }

    struct CancellableFactory {
        state: Arc<CancellableWorkerState>,
    }

    impl TracePlacementFactory for CancellableFactory {
        fn create_backend(
            &self,
            _worker_id: usize,
            _clock: Option<Rc<dyn aiperf_core::clock::Clock>>,
        ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
            Ok(Rc::new(CancellableWorker {
                state: self.state.clone(),
            }))
        }
    }

    struct CancellableWorker {
        state: Arc<CancellableWorkerState>,
    }

    #[async_trait(?Send)]
    impl TracePlacement for CancellableWorker {
        async fn execute_trace(
            &self,
            _plan: GraphTraceProgram,
            cancellation: Option<TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            self.state.started.store(true, Ordering::SeqCst);
            self.state.wake.notify_waiters();
            loop {
                let notified = self.state.wake.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if self.state.cancelled.load(Ordering::SeqCst) {
                    self.state.terminal_cleanups.fetch_add(1, Ordering::SeqCst);
                    return Err(TraceError::Cancelled(
                        "worker completed graceful terminal cancellation".into(),
                    ));
                }
                notified.await;
            }
        }
        fn cancel_inflight(&self) -> Result<(), TraceError> {
            self.state.cancelled.store(true, Ordering::SeqCst);
            self.state.wake.notify_waiters();
            Ok(())
        }
        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> TraceFinalization {
            TraceFinalization::reportless(execution)
        }
    }

    struct QueueCancellationWorker {
        cancellations: Rc<Cell<usize>>,
    }

    #[async_trait(?Send)]
    impl TracePlacement for QueueCancellationWorker {
        async fn execute_trace(
            &self,
            _plan: GraphTraceProgram,
            cancellation: Option<TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            panic!("a command arriving after cancellation must never execute")
        }
        fn cancel_inflight(&self) -> Result<(), TraceError> {
            self.cancellations.set(self.cancellations.get() + 1);
            Ok(())
        }
        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> TraceFinalization {
            TraceFinalization::reportless(execution)
        }
    }

    #[async_trait(?Send)]
    impl TracePlacement for RecordingWorker {
        async fn execute_trace(
            &self,
            plan: GraphTraceProgram,
            cancellation: Option<TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            let completion = if plan.profiling.trace.id == "completed-by-node" {
                TraceCompletion::completed_by_node()
            } else {
                TraceCompletion::Exhausted
            };
            self.placements
                .lock()
                .unwrap()
                .push((self.worker_id, plan.profiling.trace.id));
            Ok(completion)
        }
        fn set_prefill_limit(&self, limit: usize) -> Result<(), TraceError> {
            self.prefill_limits
                .lock()
                .unwrap()
                .push((self.worker_id, limit));
            Ok(())
        }
        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> TraceFinalization {
            TraceFinalization::reportless(execution)
        }
    }

    fn plan(id: &str) -> GraphTraceProgram {
        GraphTraceProgram::static_graph(GraphTracePlan {
            graph: GraphRecord::default(),
            trace: TraceRecord {
                id: id.into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        })
    }

    /// Traces that complete before the next one is placed leave every worker
    /// tied at zero load, so the router's fairness tie-breaks
    /// (`virtual_sent_credits`, then oldest `last_sent_at`) decide, producing
    /// an even rotation across the workers.
    #[test]
    fn sequential_traces_rotate_across_tied_workers() {
        let placements = Arc::new(Mutex::new(Vec::new()));
        let factory = Arc::new(RecordingFactory {
            placements: placements.clone(),
            prefill_limits: Arc::new(Mutex::new(Vec::new())),
        });
        let backend = ThreadPerCoreTracePlacement::new(2, factory).unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(LocalSet::new().run_until(async {
            for id in ["a", "b", "c", "d"] {
                backend.execute_trace(plan(id), None).await.unwrap();
            }
        }));
        drop(backend);

        assert_eq!(
            *placements.lock().unwrap(),
            vec![
                (0, "a".into()),
                (1, "b".into()),
                (0, "c".into()),
                (1, "d".into())
            ]
        );
    }

    #[test]
    fn thread_per_core_placement_returns_the_worker_completion_outcome() {
        let factory = Arc::new(RecordingFactory {
            placements: Arc::new(Mutex::new(Vec::new())),
            prefill_limits: Arc::new(Mutex::new(Vec::new())),
        });
        let backend = ThreadPerCoreTracePlacement::new(1, factory).unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let completion =
            runtime
                .block_on(LocalSet::new().run_until(async {
                    backend.execute_trace(plan("completed-by-node"), None).await
                }))
                .unwrap();
        drop(backend);

        assert_eq!(completion, TraceCompletion::completed_by_node());
    }

    #[test]
    fn global_prefill_limit_shards_exactly_and_routes_only_to_positive_workers() {
        let placements = Arc::new(Mutex::new(Vec::new()));
        let prefill_limits = Arc::new(Mutex::new(Vec::new()));
        let factory = Arc::new(RecordingFactory {
            placements: placements.clone(),
            prefill_limits: prefill_limits.clone(),
        });
        let backend = ThreadPerCoreTracePlacement::new(3, factory).unwrap();
        backend.set_prefill_limit(2).unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(LocalSet::new().run_until(async {
            for id in ["a", "b", "c", "d"] {
                backend.execute_trace(plan(id), None).await.unwrap();
            }
            backend.set_prefill_limit(1).unwrap();
            backend.execute_trace(plan("e"), None).await.unwrap();
            backend.execute_trace(plan("f"), None).await.unwrap();
        }));
        drop(backend);

        let mut observed = prefill_limits.lock().unwrap().clone();
        observed.sort_unstable();
        assert_eq!(
            observed,
            vec![(0, 1), (0, 1), (1, 0), (1, 1), (2, 0), (2, 0)]
        );
        assert_eq!(
            *placements.lock().unwrap(),
            vec![
                (0, "a".into()),
                (1, "b".into()),
                (0, "c".into()),
                (1, "d".into()),
                (0, "e".into()),
                (0, "f".into()),
            ]
        );
    }

    /// A worker that is still running a trace is skipped in favor of an idle
    /// one.
    #[test]
    fn in_flight_traces_push_placement_onto_idle_workers() {
        let placements = Arc::new(Mutex::new(Vec::new()));
        let entered = Arc::new(tokio::sync::Semaphore::new(0));
        let release = Arc::new(tokio::sync::Semaphore::new(0));
        let backend = Rc::new(
            ThreadPerCoreTracePlacement::new(
                3,
                Arc::new(ParkingFactory {
                    placements: placements.clone(),
                    entered: entered.clone(),
                    release: release.clone(),
                }),
            )
            .unwrap(),
        );
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(LocalSet::new().run_until(async {
            let mut tasks = Vec::new();
            for id in ["a", "b", "c"] {
                let placing = backend.clone();
                // Worker selection happens synchronously before the first
                // await inside `execute_trace`, so one yield per spawn fixes
                // the routing order while every earlier trace is still in
                // flight and still counted as its worker's load.
                tasks.push(tokio::task::spawn_local(async move {
                    placing.execute_trace(plan(id), None).await
                }));
                tokio::task::yield_now().await;
            }
            entered.acquire_many(3).await.unwrap().forget();

            let mut observed = placements.lock().unwrap().clone();
            observed.sort();
            assert_eq!(
                observed,
                vec![
                    (0, "a".to_owned()),
                    (1, "b".to_owned()),
                    (2, "c".to_owned())
                ],
                "each placement must pick a worker with no trace in flight"
            );

            release.add_permits(3);
            for task in tasks {
                task.await.unwrap().unwrap();
            }
        }));
        drop(backend);
    }

    /// A trace panic returns a classified execution error while `worker_loop`
    /// keeps serving. Placement must settle that trace's reservation without
    /// deregistering the still-live OS thread.
    #[test]
    fn a_panicked_trace_does_not_deregister_its_still_serving_worker() {
        let served = Arc::new(Mutex::new(Vec::new()));
        let backend = ThreadPerCoreTracePlacement::new(
            1,
            Arc::new(PanickingFactory {
                served: served.clone(),
            }),
        )
        .unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(LocalSet::new().run_until(async {
            // Silence the panic hook for the intentional panic below so the
            // test's own output stays readable.
            let previous_hook = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            let error = backend.execute_trace(plan("boom"), None).await.unwrap_err();
            std::panic::set_hook(previous_hook);
            assert!(
                matches!(&error, TraceError::Other(message) if message == "graph execution task panicked"),
                "unexpected error: {error}"
            );

            assert!(
                backend.feedback.is_registered(0),
                "a panicked trace must not cost the placement its live worker"
            );
            assert_eq!(
                backend.feedback.active_reservations(0),
                0,
                "the panicked trace's reservation must still be settled"
            );

            // The same worker keeps serving, which is the resilience
            // `worker_loop` already provides and routing must not undo.
            backend.execute_trace(plan("after-panic"), None).await.unwrap();
        }));
        drop(backend);

        assert_eq!(*served.lock().unwrap(), vec!["after-panic".to_owned()]);
    }

    /// A cancelled placement must not leave its reservation counted: aborting
    /// a parked `execute_trace` must not leave that worker permanently one
    /// trace heavier and skew every later least-loaded decision.
    #[test]
    fn a_cancelled_placement_releases_its_reservation() {
        let release = Arc::new(tokio::sync::Semaphore::new(0));
        let backend = Rc::new(
            ThreadPerCoreTracePlacement::new(
                2,
                Arc::new(ParkingFactory {
                    placements: Arc::new(Mutex::new(Vec::new())),
                    entered: Arc::new(tokio::sync::Semaphore::new(0)),
                    release: release.clone(),
                }),
            )
            .unwrap(),
        );
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(LocalSet::new().run_until(async {
            let parked = {
                let backend = backend.clone();
                tokio::task::spawn_local(async move {
                    backend.execute_trace(plan("parked"), None).await
                })
            };
            // Let the placement route and park on its worker's reply. Bounded
            // so a regression fails the assertion below instead of hanging.
            let mut budget = 1_000;
            while backend.feedback.active_reservations(0) + backend.feedback.active_reservations(1)
                == 0
                && budget > 0
            {
                budget -= 1;
                tokio::task::yield_now().await;
            }
            assert!(budget > 0, "the placement never reserved a worker");

            parked.abort();
            let _ = parked.await;

            // Release the parked worker BEFORE asserting: a failing assertion
            // unwinds through `drop(backend)`, which joins the worker threads,
            // and a still-parked worker would turn a clean failure into a
            // hang.
            release.add_permits(1);

            assert_eq!(
                backend.feedback.active_reservations(0) + backend.feedback.active_reservations(1),
                0,
                "a cancelled placement must not leave a phantom reservation"
            );
        }));
    }

    #[test]
    fn public_placement_rejects_a_zero_global_prefill_limit() {
        let prefill_limits = Arc::new(Mutex::new(Vec::new()));
        let backend = ThreadPerCoreTracePlacement::new(
            2,
            Arc::new(RecordingFactory {
                placements: Arc::new(Mutex::new(Vec::new())),
                prefill_limits: prefill_limits.clone(),
            }),
        )
        .unwrap();

        let error = backend.set_prefill_limit(0).unwrap_err();
        drop(backend);

        assert_eq!(
            error,
            TraceError::Other("graph prefill limit must be positive".into())
        );
        assert!(prefill_limits.lock().unwrap().is_empty());
    }

    #[test]
    fn cancellation_fanout_reaches_all_workers_after_one_rejects_it() {
        let cancellations = Arc::new(Mutex::new(Vec::new()));
        let backend = ThreadPerCoreTracePlacement::new(
            3,
            Arc::new(FanoutFactory {
                cancellations: cancellations.clone(),
                truncations: Arc::new(Mutex::new(Vec::new())),
                failing_worker: 0,
            }),
        )
        .unwrap();

        let error = backend.cancel_inflight().unwrap_err().to_string();
        drop(backend);

        let mut observed = cancellations.lock().unwrap().clone();
        observed.sort_unstable();
        assert_eq!(observed, vec![0, 1, 2]);
        assert!(error.contains("worker 0") && error.contains("intentional"));
    }

    #[test]
    fn truncation_fanout_reaches_every_worker() {
        // The sending cutoff is run-wide: `stop_issuing` reaches the placement,
        // which must forward `TruncateInflight` to every worker's backend. A
        // per-worker miss leaves that worker's traces parked until the grace
        // period aborts them.
        let truncations = Arc::new(Mutex::new(Vec::new()));
        let backend = ThreadPerCoreTracePlacement::new(
            3,
            Arc::new(FanoutFactory {
                cancellations: Arc::new(Mutex::new(Vec::new())),
                truncations: truncations.clone(),
                failing_worker: usize::MAX,
            }),
        )
        .unwrap();

        backend.truncate_inflight().unwrap();
        drop(backend);

        let mut observed = truncations.lock().unwrap().clone();
        observed.sort_unstable();
        assert_eq!(observed, vec![0, 1, 2]);
    }

    #[test]
    fn active_trace_reaches_terminal_cleanup_after_graceful_cancellation() {
        let state = Arc::new(CancellableWorkerState::default());
        let backend = Rc::new(
            ThreadPerCoreTracePlacement::new(
                1,
                Arc::new(CancellableFactory {
                    state: state.clone(),
                }),
            )
            .unwrap(),
        );
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let backend_for_run = backend.clone();
        let state_for_run = state.clone();
        let error = runtime.block_on(LocalSet::new().run_until(async move {
            let executing = backend_for_run.clone();
            let task = tokio::task::spawn_local(async move {
                executing.execute_trace(plan("active"), None).await
            });
            while !state_for_run.started.load(Ordering::SeqCst) {
                tokio::task::yield_now().await;
            }
            backend_for_run.cancel_inflight().unwrap();
            task.await.unwrap().unwrap_err()
        }));
        drop(backend);

        assert!(matches!(error, TraceError::Cancelled(_)));
        assert_eq!(state.terminal_cleanups.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn worker_rejects_commands_arriving_after_cancellation_is_latched() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(LocalSet::new().run_until(async {
            let cancellations = Rc::new(Cell::new(0));
            let backend: Rc<dyn TracePlacement> = Rc::new(QueueCancellationWorker {
                cancellations: cancellations.clone(),
            });
            let (command_tx, command_rx) = mpsc::unbounded_channel();
            let (control_tx, control_rx) = mpsc::unbounded_channel();
            let worker = tokio::task::spawn_local(worker_loop(backend, command_rx, control_rx));

            let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
            control_tx
                .send(WorkerControl::CancelInflight { ack: ack_tx })
                .unwrap();
            loop {
                match ack_rx.try_recv() {
                    Ok(result) => {
                        result.unwrap();
                        break;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        tokio::task::yield_now().await;
                    }
                    Err(error) => panic!("cancellation acknowledgment failed: {error}"),
                }
            }

            let (result_tx, result_rx) = oneshot::channel();
            command_tx
                .send(WorkerCommand::Execute {
                    plan: Box::new(plan("late")),
                    cancellation: None,
                    result: result_tx,
                })
                .unwrap();
            let error = result_rx.await.unwrap().unwrap_err();
            assert!(matches!(error, TraceError::Cancelled(_)));
            assert_eq!(cancellations.get(), 1);

            drop(command_tx);
            drop(control_tx);
            worker.await.unwrap();
        }));
    }

    #[test]
    fn worker_drains_execute_already_queued_when_cancellation_arrives() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(LocalSet::new().run_until(async {
            let cancellations = Rc::new(Cell::new(0));
            let backend: Rc<dyn TracePlacement> = Rc::new(QueueCancellationWorker {
                cancellations: cancellations.clone(),
            });
            let (command_tx, command_rx) = mpsc::unbounded_channel();
            let (control_tx, control_rx) = mpsc::unbounded_channel();
            let (result_tx, result_rx) = oneshot::channel();
            command_tx
                .send(WorkerCommand::Execute {
                    plan: Box::new(plan("queued")),
                    cancellation: None,
                    result: result_tx,
                })
                .unwrap();
            let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
            control_tx
                .send(WorkerControl::CancelInflight { ack: ack_tx })
                .unwrap();

            let worker = tokio::task::spawn_local(worker_loop(backend, command_rx, control_rx));
            let error = result_rx.await.unwrap().unwrap_err();
            assert!(matches!(error, TraceError::Cancelled(_)));
            assert!(ack_rx.recv().unwrap().is_ok());
            assert_eq!(cancellations.get(), 1);

            drop(command_tx);
            drop(control_tx);
            worker.await.unwrap();
        }));
    }

    #[test]
    fn named_cancel_latched_while_execute_is_queued_never_starts_or_overcancels() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(LocalSet::new().run_until(async {
            let placements = Arc::new(Mutex::new(Vec::new()));
            let backend: Rc<dyn TracePlacement> = Rc::new(RecordingWorker {
                worker_id: 0,
                placements: placements.clone(),
                prefill_limits: Arc::new(Mutex::new(Vec::new())),
            });
            let (command_tx, command_rx) = mpsc::unbounded_channel();
            let (control_tx, control_rx) = mpsc::unbounded_channel();
            let cancellation = TraceCancellation::default();
            let (result_tx, result_rx) = oneshot::channel();
            command_tx
                .send(WorkerCommand::Execute {
                    plan: Box::new(plan("named-queued")),
                    cancellation: Some(cancellation.clone()),
                    result: result_tx,
                })
                .unwrap();
            cancellation.cancel();
            let worker = tokio::task::spawn_local(worker_loop(backend, command_rx, control_rx));
            assert!(matches!(
                result_rx.await.unwrap(),
                Err(TraceError::Cancelled(_))
            ));
            assert!(placements.lock().unwrap().is_empty());

            let (result_tx, result_rx) = oneshot::channel();
            command_tx
                .send(WorkerCommand::Execute {
                    plan: Box::new(plan("unrelated")),
                    cancellation: None,
                    result: result_tx,
                })
                .unwrap();
            assert!(result_rx.await.unwrap().is_ok());
            assert_eq!(*placements.lock().unwrap(), vec![(0, "unrelated".into())]);
            drop(command_tx);
            drop(control_tx);
            worker.await.unwrap();
        }));
    }

    #[test]
    fn placement_rejects_zero_workers() {
        let placements = Arc::new(Mutex::new(Vec::new()));
        let factory = Arc::new(RecordingFactory {
            placements,
            prefill_limits: Arc::new(Mutex::new(Vec::new())),
        });
        let error = ThreadPerCoreTracePlacement::new(0, factory)
            .err()
            .expect("zero workers must fail closed");
        assert_eq!(
            error,
            GraphPlacementError("graph placement requires at least one worker".into())
        );
    }

    fn control_only_placement(
        count: usize,
    ) -> (
        ThreadPerCoreTracePlacement,
        Vec<mpsc::UnboundedReceiver<WorkerControl>>,
    ) {
        let (controls, receivers) = (0..count).map(|_| mpsc::unbounded_channel()).unzip();
        (
            ThreadPerCoreTracePlacement {
                senders: Vec::new(),
                controls,
                feedback: trace_router_feedback(count).unwrap(),
                report_targets: RefCell::new(HashMap::new()),
                cancelled: Cell::new(false),
                threads: RefCell::new(Vec::new()),
                control_ack_timeout: Duration::ZERO,
            },
            receivers,
        )
    }

    #[test]
    fn control_fanout_sends_every_update_before_waiting_for_any_ack() {
        let (backend, _receivers) = control_only_placement(3);
        let acknowledgements = RefCell::new(Vec::new());
        backend
            .broadcast_control(|worker_id, ack| {
                acknowledgements.borrow_mut().push(ack.clone());
                // No worker can acknowledge until the final update is built.
                // A send/wait/send loop times out the first two workers here.
                if worker_id == 2 {
                    for ack in acknowledgements.borrow_mut().drain(..) {
                        ack.send(Ok(())).unwrap();
                    }
                }
                WorkerControl::CancelInflight { ack }
            })
            .unwrap();
    }

    #[test]
    fn exhausted_control_budget_reports_every_silent_worker() {
        let (backend, mut receivers) = control_only_placement(3);
        // The zero budget exercises expiry without real-time sleeps. The
        // synchronous std channel wait is not driven by an injected SimClock;
        // this does not assert a nonzero wall-time latency bound.
        let error = backend.cancel_inflight().unwrap_err().to_string();
        for (worker_id, receiver) in receivers.iter_mut().enumerate() {
            assert!(matches!(
                receiver.try_recv(),
                Ok(WorkerControl::CancelInflight { .. })
            ));
            assert!(
                error.contains(&format!(
                    "worker {worker_id} did not acknowledge its control update"
                )),
                "{error}"
            );
        }
    }

    /// A worker whose cancellation never returns, standing in for a worker that
    /// has stopped servicing its control channel.
    struct StallingWorker {
        release: Arc<Mutex<std::sync::mpsc::Receiver<()>>>,
    }

    #[async_trait(?Send)]
    impl TracePlacement for StallingWorker {
        async fn execute_trace(
            &self,
            _plan: GraphTraceProgram,
            _cancellation: Option<TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            Ok(TraceCompletion::Exhausted)
        }
        fn cancel_inflight(&self) -> Result<(), TraceError> {
            // Blocks without sleeping until the test releases it, so the
            // fanout's bound — not the test — is what ends the wait.
            let _ = self.release.lock().unwrap().recv();
            Ok(())
        }
        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> TraceFinalization {
            TraceFinalization::reportless(execution)
        }
    }

    struct StallingFactory {
        release: Arc<Mutex<std::sync::mpsc::Receiver<()>>>,
    }

    impl TracePlacementFactory for StallingFactory {
        fn create_backend(
            &self,
            _worker_id: usize,
            _clock: Option<Rc<dyn aiperf_core::clock::Clock>>,
        ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
            Ok(Rc::new(StallingWorker {
                release: self.release.clone(),
            }))
        }
    }

    /// Releases the stalling worker when dropped, including while unwinding
    /// from a failed assertion. Declared after `backend` so it drops first: the
    /// `placement` `Drop` joins the worker, and a still-live sender would leave
    /// the worker blocked in `recv()` and turn a test failure into a CI timeout.
    struct ReleaseWorkerOnDrop(std::sync::mpsc::Sender<()>);

    impl Drop for ReleaseWorkerOnDrop {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }

    /// A worker that never acknowledges must not pin the control fanout: the
    /// phase runner reaches this from its async path at grace expiry, and an
    /// unbounded wait there leaves the phase `Running` forever with its
    /// completion counters frozen instead of falling back to
    /// `release_stuck_slots`.
    #[test]
    fn a_worker_that_never_acknowledges_cannot_pin_the_control_fanout() {
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let backend = ThreadPerCoreTracePlacement::new(
            1,
            Arc::new(StallingFactory {
                release: Arc::new(Mutex::new(release_rx)),
            }),
        )
        .unwrap()
        .with_control_ack_timeout(Duration::from_millis(50));
        let release = ReleaseWorkerOnDrop(release_tx);

        let error = backend
            .cancel_inflight()
            .expect_err("an unacknowledged control update must be reported");
        assert!(
            error.to_string().contains("did not acknowledge"),
            "unexpected error: {error}"
        );

        // Let the worker's cancellation return so the placement can join it.
        // The guard also does this on panic, so a reworded assertion fails
        // fast with a message instead of hanging the join.
        drop(release);
        drop(backend);
    }
}
