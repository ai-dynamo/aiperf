// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The worker-group credit lane, as `crate::runtime`'s execution driver sees it.
//!
//! [`aiperf_workloads::scheduling::credit_work`] owns the seam
//! ([`CreditWorkSource`]) and the
//! driver that executes controller-issued credits; it cannot name anything in
//! this crate, because the dependency runs the other way. This module is the
//! implementation of that seam over this crate's credit lane: it translates wire
//! frames into the runtime's vocabulary in one direction, and stamps this worker
//! group's router identity and clock tick onto driver events in the other.
//! The transport splits and sequences them while serializing actual submission.
//!
//! # Where the sequence and the identity come from
//!
//! Neither is the driver's to choose. This adapter stamps the embedded
//! [`WorkerId`] from this group's own id. The transport owns per-direction wire
//! sequences after eager splitting, under the same exclusive submission borrow;
//! callbacks cannot allocate a sequence before waiting for another callback.
//!
//! # Flow control
//!
//! [`super::velo`]'s module docs are explicit that the lane's bounded
//! channel does not throttle the remote sender. The controller-side bound is
//! [`ControllerCreditIssuer`](super::issuer::ControllerCreditIssuer)'s
//! per-phase in-flight concurrency cap, which is what limits how many credits
//! can be outstanding at this group at all. This adapter adds no second bound,
//! and deliberately does not drop: a dropped credit command is work the
//! controller believes is in flight and will only reclaim by liveness timeout.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use anyhow::{Result, anyhow};
use tokio::sync::Mutex;

use aiperf_core::clock::Clock;
use aiperf_workloads::routing::events::{CreditHeartbeatEvent, CreditReturnEvent, WorkerLossEvent};
use aiperf_workloads::routing::ids::{Tick, WorkerId};
use aiperf_workloads::scheduling::credit_work::{
    ControllerCredit, ControllerWorkCommand, CreditWorkSource, WorkerCreditEvent,
};

use super::protocol::{
    AdaptiveRequestSample, AdaptiveWindowReport, ControllerCreditCommand, WorkerGroupCreditEvent,
    worker_group_worker_id,
};
use super::transport::{WorkerGroupCommandStream, WorkerGroupEventSink};

mod lease_inventory;
use lease_inventory::{CancelDisposition, LeaseInventory, LeaseInventoryError, ReceivedGrant};
mod report_failure;
use report_failure::ReportFailure;
#[cfg(test)]
mod liveness_tests;

/// One worker group's credit lane, adapted to the runtime's execution seam.
///
/// Generic over the two halves rather than tied to Velo, exactly as
/// [`ControllerCreditIssuer`](super::issuer::ControllerCreditIssuer) is
/// generic over the controller-side traits: one implementation is then exercised
/// over both the in-process wire codec and real TCP Velo.
pub struct CreditLaneWorkSource<C: WorkerGroupCommandStream, E: WorkerGroupEventSink> {
    worker_group_id: u32,
    /// [`worker_group_worker_id`] for `worker_group_id`, computed once here
    /// rather than per event: [`Self::event`] runs on every `Return`,
    /// `Heartbeat`, `FirstToken`, and `AdaptiveWindow` this group reports, and
    /// `worker_group_id` never changes for this source's lifetime.
    worker: WorkerId,
    worker_slots: u32,
    clock: Rc<dyn Clock>,
    /// Two independent async mutexes, never one and never a `RefCell`: the
    /// driver's receive loop holds `commands` across its await for the whole
    /// time a completed request's terminal callback holds `events`. A `RefCell`
    /// borrow held across an await is exactly the shape that turns a second
    /// caller into a runtime failure; an async mutex makes the exclusion part
    /// of the type. The bounded report queue permits coalescing work already
    /// waiting on submission; it never waits for more work to make a batch.
    /// Queue/receipt overhead remains subject to the normal-workload fidelity gate.
    commands: Mutex<C>,
    events: Rc<Mutex<EventReports<E>>>,
    /// Last real dispatchability, retained through phase/sidecar finalization.
    /// `None` prevents a liveness report from preceding registration.
    dispatchable: Rc<Cell<Option<bool>>>,
    /// Owns the periodic producer, which captures only outbound state, never
    /// this source. Dropping the run's source cancels even a blocked send.
    liveness: Option<tokio::task::JoinHandle<()>>,
    pending: tokio::sync::mpsc::Sender<PendingReport>,
    #[cfg(test)]
    report_accepted: tokio::sync::Notify,
    /// Replaceable liveness never consumes a lossless report's queue slot.
    heartbeat: Rc<RefCell<Option<WorkerGroupCreditEvent>>>,
    /// A callback's lost report fails the command loop even if the callback can only log.
    report_failure: Rc<ReportFailure>,
    /// The leased-credit inventory: grants stock it, draws feed the driver,
    /// terminal reports free its slots. Single-threaded (`?Send`), driven only
    /// from the driver's `recv` and the terminal callbacks' `report`.
    inventory: RefCell<LeaseInventory>,
    inventory_changed: tokio::sync::Notify,
    lease_phases: std::collections::BTreeMap<u32, super::lease::LeasePhaseAdmission>,
    lease_phase_count: Option<u32>,
    /// Bounded only in an admitted mixed phase, never on the default path.
    deferred_ordinary: RefCell<std::collections::VecDeque<super::protocol::CreditDispatch>>,
    deferred_ordinary_bytes: Cell<usize>,
    ordinary_only: Cell<bool>,
}

impl<C: WorkerGroupCommandStream, E: WorkerGroupEventSink> Drop for CreditLaneWorkSource<C, E> {
    fn drop(&mut self) {
        if let Some(liveness) = self.liveness.take() {
            liveness.abort();
        }
    }
}

const REPORT_BATCH_ITEMS: usize = 64;

#[derive(Debug)]
struct PendingReport {
    event: WorkerGroupCreditEvent,
    completed: tokio::sync::oneshot::Sender<Result<(), super::transport::CreditTransportError>>,
}

struct EventReports<E> {
    sink: E,
    receiver: tokio::sync::mpsc::Receiver<PendingReport>,
}

impl<E: WorkerGroupEventSink> EventReports<E> {
    async fn flush_ready(
        &mut self,
        heartbeat: &RefCell<Option<WorkerGroupCreditEvent>>,
    ) -> Result<()> {
        let mut events = Vec::new();
        let mut completed = Vec::new();
        for _ in 0..REPORT_BATCH_ITEMS {
            let Ok(report) = self.receiver.try_recv() else {
                break;
            };
            events.push(report.event);
            completed.push(report.completed);
        }
        if let Some(latest) = heartbeat.take() {
            events.push(latest);
        }
        if events.is_empty() {
            return Ok(());
        }
        let result = self.sink.send_batch(&events).await;
        for sender in completed {
            let _ = sender.send(result.clone());
        }
        result.map_err(|error| anyhow!("credit event lane: {error}"))
    }
}

impl<C: WorkerGroupCommandStream, E: WorkerGroupEventSink> CreditLaneWorkSource<C, E> {
    /// Adapt one worker group's split credit lane.
    pub fn new(
        worker_group_id: u32,
        worker_slots: u32,
        clock: Rc<dyn Clock>,
        commands: C,
        events: E,
    ) -> Self {
        let (pending, receiver) = tokio::sync::mpsc::channel(REPORT_BATCH_ITEMS);
        Self {
            worker_group_id,
            worker: worker_group_worker_id(worker_group_id),
            worker_slots,
            clock,
            commands: Mutex::new(commands),
            events: Rc::new(Mutex::new(EventReports {
                sink: events,
                receiver,
            })),
            dispatchable: Rc::new(Cell::new(None)),
            liveness: None,
            pending,
            #[cfg(test)]
            report_accepted: tokio::sync::Notify::new(),
            heartbeat: Rc::new(RefCell::new(None)),
            report_failure: Rc::new(ReportFailure::default()),
            inventory: RefCell::new(LeaseInventory::new(worker_group_id)),
            inventory_changed: tokio::sync::Notify::new(),
            lease_phases: std::collections::BTreeMap::new(),
            lease_phase_count: None,
            deferred_ordinary: RefCell::new(std::collections::VecDeque::new()),
            deferred_ordinary_bytes: Cell::new(0),
            ordinary_only: Cell::new(false),
        }
    }

    /// Keep the registered process live across workload and sidecar lifetimes.
    ///
    /// This producer does not receive commands, change readiness, acknowledge a
    /// Ping, or vote in a metrics gate. It repeats only the last real
    /// dispatchability over the existing serialized event lane. The injected
    /// clock and the run-owned abort handle make loss and cleanup observable.
    pub fn with_run_liveness(mut self, interval_ns: i64) -> Self
    where
        E: 'static,
    {
        if let Some(previous) = self.liveness.take() {
            previous.abort();
        }
        if interval_ns <= 0 {
            return self;
        }
        let clock = self.clock.clone();
        let events = self.events.clone();
        let dispatchable = self.dispatchable.clone();
        let failure = self.report_failure.clone();
        let heartbeat = self.heartbeat.clone();
        let worker = self.worker.clone();
        self.liveness = Some(tokio::task::spawn_local(async move {
            loop {
                // `Clock::sleep` takes its `Rc<Self>` receiver by value; clone
                // the handle so `now_ns` below can still use it (E0382).
                clock.clone().sleep(interval_ns).await;
                if failure.check().is_err() {
                    return;
                }
                let mut events = events.lock().await;
                let submission = failure.pending();
                if let Err(error) = events.flush_ready(&heartbeat).await {
                    tracing::debug!(%error, "run-lifetime credit report flush failed");
                    return;
                }
                // Read after acquiring submission ownership: a queued phase
                // transition must not be followed by stale readiness.
                let Some(dispatchable) = dispatchable.get() else {
                    submission.complete();
                    continue;
                };
                let event = WorkerGroupCreditEvent::Dispatchable {
                    worker: worker.clone(),
                    dispatchable,
                    at: Tick(clock.now_ns().max(0) as u64),
                };
                if let Err(error) = events.sink.send(&event).await {
                    tracing::debug!(%error, "run-lifetime credit liveness submission failed");
                    return;
                }
                submission.complete();
            }
        }));
        self
    }

    /// Configure sparse lease resources before erasing the concrete source.
    /// `phase_count` comes from the independently frozen authored peer plan.
    /// Merely configuring resources does not activate any phase or accept Grants.
    #[cfg(any(test, feature = "test-util"))]
    pub fn with_lease_phases(
        mut self,
        phase_count: u32,
        admissions: Vec<super::lease::LeasePhaseAdmission>,
    ) -> Result<Self> {
        anyhow::ensure!(
            phase_count > 0 && self.lease_phase_count.is_none(),
            "lease phases require one fresh authored configuration"
        );
        let mut phases = std::collections::BTreeMap::new();
        for admission in admissions {
            admission.validate()?;
            anyhow::ensure!(
                admission.phase < phase_count,
                "lease phase exceeds authored phase inventory"
            );
            anyhow::ensure!(
                phases.insert(admission.phase, admission).is_none(),
                "duplicate admitted lease phase"
            );
        }
        anyhow::ensure!(
            self.inventory.borrow().is_pristine(),
            "lease configuration follows phase activation"
        );
        self.lease_phases = phases;
        self.lease_phase_count = Some(phase_count);
        Ok(self)
    }

    /// Open a locally admitted phase gate. Grants cannot select these bounds.
    /// Call only after admission bound the actual transport resources on both
    /// peers; no default constructor authorizes lease traffic.
    pub fn begin_lease_phase(&self, admission: super::lease::LeasePhaseAdmission) -> Result<()> {
        anyhow::ensure!(
            self.deferred_ordinary.borrow().is_empty(),
            "deferred ordinary authority crosses phase gate"
        );
        self.inventory.borrow_mut().begin_phase(admission)?;
        self.ordinary_only.set(false);
        self.inventory_changed.notify_one();
        Ok(())
    }

    fn next_work_ready(&self) -> bool {
        let inventory = self.inventory.borrow();
        let ordinal = inventory.next_dispatch_ordinal(self.now());
        let deferred_first = self
            .deferred_ordinary
            .borrow()
            .front()
            .is_some_and(|record| ordinal.is_none_or(|next| record.dispatch_ordinal < next));
        deferred_first || inventory.can_draw(self.now())
    }

    fn take_next_work(&self) -> Option<super::protocol::CreditDispatch> {
        let ordinal = self.inventory.borrow().next_dispatch_ordinal(self.now());
        let deferred_first = self
            .deferred_ordinary
            .borrow()
            .front()
            .is_some_and(|record| ordinal.is_none_or(|next| record.dispatch_ordinal < next));
        if deferred_first {
            let record = self.deferred_ordinary.borrow_mut().pop_front()?;
            self.deferred_ordinary_bytes.set(
                self.deferred_ordinary_bytes.get() - super::lease::retained_entry_bytes(&record),
            );
            Some(record)
        } else {
            self.inventory.borrow_mut().draw(self.now())
        }
    }

    fn defer_ordinary(&self, record: super::protocol::CreditDispatch) -> Result<()> {
        let admitted = self
            .inventory
            .borrow()
            .active_admission()
            .ok_or_else(|| anyhow!("ordinary deferral has no independent admission"))?;
        let (max_items, max_bytes) = admitted.deferred_ordinary_limits()?;
        let next_bytes = self
            .deferred_ordinary_bytes
            .get()
            .checked_add(super::lease::retained_entry_bytes(&record))
            .ok_or_else(|| anyhow!("deferred ordinary retention overflow"))?;
        let retained_items = self
            .deferred_ordinary
            .borrow()
            .len()
            .checked_add(self.inventory.borrow().undrawn(self.now()))
            .and_then(|count| count.checked_add(1));
        anyhow::ensure!(
            retained_items.is_some_and(|count| count <= max_items) && next_bytes <= max_bytes,
            "ordinary fallback exceeds independently admitted mixed retention"
        );
        self.deferred_ordinary.borrow_mut().push_back(record);
        self.deferred_ordinary_bytes.set(next_bytes);
        Ok(())
    }

    fn cancel_deferred(
        &self,
        credits: &[aiperf_workloads::routing::ids::CreditId],
    ) -> Vec<aiperf_workloads::routing::ids::CreditId> {
        let mut cancelled = Vec::new();
        self.deferred_ordinary.borrow_mut().retain(|record| {
            if credits.is_empty() || credits.contains(&record.credit) {
                cancelled.push(record.credit);
                self.deferred_ordinary_bytes.set(
                    self.deferred_ordinary_bytes.get() - super::lease::retained_entry_bytes(record),
                );
                false
            } else {
                true
            }
        });
        cancelled
    }

    /// This worker group's clock as a router tick, the same derivation
    /// `ControllerCreditRouter` uses on the other side.
    fn now(&self) -> Tick {
        Tick(self.clock.now_ns().max(0) as u64)
    }

    /// Stamp identity/tick only. Wire sequences belong to the transport after
    /// eager splitting and remain serialized through the actual submission.
    fn event(&self, event: WorkerCreditEvent) -> WorkerGroupCreditEvent {
        let worker = self.worker.clone();
        let at = self.now();
        match event {
            WorkerCreditEvent::Connected { worker_slots } => WorkerGroupCreditEvent::Connected {
                worker,
                worker_slots,
                at,
            },
            WorkerCreditEvent::Dispatchable(dispatchable) => WorkerGroupCreditEvent::Dispatchable {
                worker,
                dispatchable,
                at,
            },
            WorkerCreditEvent::FirstToken { credit, at } => {
                WorkerGroupCreditEvent::FirstToken(CreditHeartbeatEvent { worker, credit, at })
            }
            WorkerCreditEvent::Heartbeat(credit) => {
                WorkerGroupCreditEvent::Heartbeat(CreditHeartbeatEvent { worker, credit, at })
            }
            WorkerCreditEvent::Return {
                credit,
                kind,
                context_overflow,
                completion_error,
                end_conversation_on_truncation,
            } => WorkerGroupCreditEvent::Return(CreditReturnEvent {
                worker,
                credit,
                kind,
                at,
                context_overflow,
                completion_error,
                end_conversation_on_truncation,
            }),
            WorkerCreditEvent::Pong { ping_at } => WorkerGroupCreditEvent::Pong {
                worker,
                ping_at,
                at,
            },
            // Carries no `at`: the pin's `TimePing` is a pure round-trip probe
            // whose only timestamps are the worker's own send instant and the
            // sequence that matches the reply. The liveness refresh it also
            // causes is taken from the router's own clock on arrival.
            WorkerCreditEvent::TimePing {
                sequence,
                sent_at_ns,
            } => WorkerGroupCreditEvent::TimePing {
                worker,
                sequence,
                sent_at_ns,
            },
            WorkerCreditEvent::WorkerLost => {
                WorkerGroupCreditEvent::WorkerLost(WorkerLossEvent { worker, at })
            }
            WorkerCreditEvent::GraphWindowFlushed { phase } => {
                WorkerGroupCreditEvent::GraphWindowFlushed { worker, phase, at }
            }
            WorkerCreditEvent::GraphPhaseReady { phase } => {
                WorkerGroupCreditEvent::GraphPhaseReady { worker, phase, at }
            }
            WorkerCreditEvent::GraphPrefillApplied {
                phase,
                generation,
                limit,
            } => WorkerGroupCreditEvent::GraphPrefillApplied {
                worker,
                phase,
                generation,
                limit,
                at,
            },
            WorkerCreditEvent::GraphLoopSlicePassed { phase, lane } => {
                WorkerGroupCreditEvent::GraphLoopSlicePassed {
                    worker,
                    phase,
                    lane,
                    at,
                }
            }
            WorkerCreditEvent::NodeRefused { credit, reason } => {
                WorkerGroupCreditEvent::NodeRefused {
                    worker,
                    credit,
                    reason,
                    at,
                }
            }
            WorkerCreditEvent::GraphWarmupCompleted { phase, successful } => {
                WorkerGroupCreditEvent::GraphWarmupCompleted {
                    worker,
                    phase,
                    successful,
                    at,
                }
            }
            WorkerCreditEvent::AdaptiveWindow { phase, stats } => {
                WorkerGroupCreditEvent::AdaptiveWindow(Box::new(AdaptiveWindowReport {
                    worker,
                    phase,
                    successful_requests: stats
                        .successful_requests
                        .iter()
                        .map(|sample| AdaptiveRequestSample {
                            request_latency_ns: sample.request_latency_ns,
                            ttft_ns: sample.ttft_ns,
                            inter_token_latency_ns: sample.inter_token_latency_ns,
                            // A count that does not fit `u32` cannot be a real
                            // completion-token count; dropping it to absent is
                            // what the sampler itself does for a usage field it
                            // cannot represent, and absent is the honest answer
                            // rather than a saturated one that would skew
                            // goodput.
                            output_sequence_length: sample
                                .output_sequence_length
                                .and_then(|value| u32::try_from(value).ok()),
                        })
                        .collect(),
                    // Same clamp discipline: a count beyond `u32` is not a real
                    // window, but saturating is safe here because these are
                    // monotone failure tallies — over-reporting a saturated
                    // error count can only make the controller more
                    // conservative, never less.
                    errors: u32::try_from(stats.errors).unwrap_or(u32::MAX),
                    cancelled: u32::try_from(stats.cancelled).unwrap_or(u32::MAX),
                    start_ns: stats.start_ns,
                    end_ns: stats.end_ns,
                }))
            }
        }
    }
}

/// Translate one inbound wire command into the runtime's vocabulary.
///
/// `Shutdown`'s reason is dropped deliberately: every reason means the same
/// thing to an executing group — stop taking credits and drain what it holds.
/// The distinction is the controller's own accounting.
#[expect(
    clippy::unreachable,
    reason = "invariant: recv intercepts Grant and Revoke before translation"
)]
fn to_work_command(command: ControllerCreditCommand) -> ControllerWorkCommand {
    match command {
        ControllerCreditCommand::FlushGraphWindow { phase } => {
            ControllerWorkCommand::FlushGraphWindow { phase }
        }
        ControllerCreditCommand::BeginGraphPhase { phase } => {
            ControllerWorkCommand::BeginGraphPhase { phase }
        }
        ControllerCreditCommand::FinishGraphLoop { phase } => {
            ControllerWorkCommand::FinishGraphLoop { phase }
        }
        ControllerCreditCommand::GraphPrefillTarget {
            phase,
            generation,
            limit,
        } => ControllerWorkCommand::GraphPrefillTarget {
            phase,
            generation,
            limit,
        },
        ControllerCreditCommand::Credit(dispatch) => {
            ControllerWorkCommand::Credit(Box::new(ControllerCredit {
                execution_phase: dispatch.execution_phase,
                profiling: dispatch.profiling,
                cache_bust: dispatch.cache_bust,
                credit: dispatch.credit,
                x_correlation_id: dispatch.x_correlation_id,
                conversation_index: dispatch.conversation_index,
                turn_index: dispatch.turn_index,
                is_final_turn: dispatch.is_final_turn,
                dispatch_ordinal: dispatch.dispatch_ordinal,
                phase_credit_index: dispatch.phase_credit_index,
                dispatched_utc_ns: dispatch.dispatched_utc_ns,
                agentic: dispatch.agentic,
                graph_loop: dispatch.graph_loop,
            }))
        }
        ControllerCreditCommand::Cancel { credits, .. } => {
            ControllerWorkCommand::Cancel { credits }
        }
        ControllerCreditCommand::Ping { at } => ControllerWorkCommand::Ping { at },
        ControllerCreditCommand::TimePong {
            sequence,
            sent_at_ns,
        } => ControllerWorkCommand::TimePong {
            sequence,
            sent_at_ns,
        },
        ControllerCreditCommand::AdaptiveSustain { phase } => {
            ControllerWorkCommand::AdaptiveSustain { phase }
        }
        ControllerCreditCommand::PhaseComplete { phase } => {
            ControllerWorkCommand::PhaseComplete { phase }
        }
        ControllerCreditCommand::Shutdown { .. } => ControllerWorkCommand::Shutdown,
        // Leased-credit management is intercepted in `recv` (inventory stock
        // and fenced attestations), never translated to runtime work here.
        ControllerCreditCommand::Grant { .. } | ControllerCreditCommand::Revoke { .. } => {
            unreachable!("grant/revoke are intercepted in recv before translation")
        }
    }
}

#[async_trait::async_trait(?Send)]
impl<C: WorkerGroupCommandStream, E: WorkerGroupEventSink> CreditWorkSource
    for CreditLaneWorkSource<C, E>
{
    fn enter_phase(&self, phase: u32) -> Result<()> {
        let Some(phase_count) = self.lease_phase_count else {
            return Ok(());
        };
        anyhow::ensure!(
            phase < phase_count,
            "phase gate exceeds independently admitted inventory"
        );
        match self.lease_phases.get(&phase).copied() {
            Some(admission) => self.begin_lease_phase(admission),
            None => {
                anyhow::ensure!(
                    self.deferred_ordinary.borrow().is_empty(),
                    "deferred ordinary authority crosses phase gate"
                );
                self.inventory.borrow_mut().disable_phase(phase)?;
                self.ordinary_only.set(false);
                Ok(())
            }
        }
    }

    async fn recv(&self) -> Result<Option<ControllerWorkCommand>> {
        self.report_failure.check()?;
        loop {
            // Held across the await on purpose: `recv` is called from exactly one
            // place (the driver's loop), and the outbound half a terminal callback
            // uses is a different mutex.
            let mut commands = self.commands.lock().await;
            let received = tokio::select! {
                biased;
                () = self.report_failure.wait() => {
                    return Err(anyhow!("lossless credit report failed or was cancelled; run cannot continue"));
                }
                // Ready wire commands (especially Cancel/Revoke) precede a
                // local draw. A pending receive is cancellation-safe by the
                // command-stream contract used by this select.
                received = commands.recv() => received,
                () = self.inventory_changed.notified() => continue,
                () = std::future::ready(()), if self.next_work_ready() => {
                    let record = self.take_next_work()
                        .ok_or_else(|| anyhow!("admitted pending work disappeared"))?;
                    return Ok(Some(to_work_command(ControllerCreditCommand::Credit(Box::new(record)))));
                }
            };
            drop(commands);
            self.report_failure.check()?;
            match received {
                Ok(Some(frame)) => {
                    frame.validate()?;
                    // Defence in depth over the transport's own check: a command
                    // addressed to another group must never become work here.
                    if frame.worker_group_id != self.worker_group_id {
                        return Err(anyhow!(
                            "credit command addressed to worker group {} arrived at worker group {}",
                            frame.worker_group_id,
                            self.worker_group_id
                        ));
                    }
                    match frame.command {
                        ControllerCreditCommand::Credit(record) => {
                            if self.inventory.borrow().active_admission().is_some() {
                                self.ordinary_only.set(true);
                                if self
                                    .inventory
                                    .borrow()
                                    .next_dispatch_ordinal(self.now())
                                    .is_some()
                                    || !self.deferred_ordinary.borrow().is_empty()
                                {
                                    self.defer_ordinary(*record)?;
                                    if let Some(record) = self.take_next_work() {
                                        return Ok(Some(to_work_command(
                                            ControllerCreditCommand::Credit(Box::new(record)),
                                        )));
                                    }
                                    continue;
                                }
                            }
                            return Ok(Some(to_work_command(ControllerCreditCommand::Credit(
                                record,
                            ))));
                        }
                        ControllerCreditCommand::Grant {
                            lease,
                            phase,
                            expires_in_ns,
                            concurrency_cap,
                            prefill_budget,
                            max_retained_bytes,
                            records,
                        } => {
                            anyhow::ensure!(
                                !self.ordinary_only.get(),
                                "Grant after ordinary fallback requires a fresh independent phase"
                            );
                            self.inventory.borrow_mut().grant(
                                ReceivedGrant {
                                    lease,
                                    phase,
                                    expires_in_ns,
                                    concurrency_cap: concurrency_cap as usize,
                                    prefill_budget: prefill_budget.map(|v| v as usize),
                                    max_retained_bytes: usize::try_from(max_retained_bytes)
                                        .map_err(|_| {
                                            anyhow!("lease retention exceeds local address space")
                                        })?,
                                    records,
                                },
                                self.now(),
                            )?;
                            // The newly granted credits are now drawable.
                            continue;
                        }
                        ControllerCreditCommand::Cancel { credits, .. } => {
                            let all = credits.is_empty();
                            let cancelled = self.cancel_deferred(&credits);
                            for credit in &cancelled {
                                self.report_wire(self.event(WorkerCreditEvent::Return {
                                    credit: *credit,
                                    kind: aiperf_workloads::routing::events::CreditReturnKind::Cancelled,
                                    context_overflow: false,
                                    end_conversation_on_truncation: false,
                                    completion_error:
                                        aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                                }))
                                .await?;
                            }
                            let targets = if all {
                                self.inventory.borrow().credits()
                            } else {
                                credits
                                    .iter()
                                    .filter(|credit| !cancelled.contains(credit))
                                    .copied()
                                    .collect()
                            };
                            let mut executing = Vec::new();
                            for credit in targets {
                                let lease = self.inventory.borrow().lease_of(credit);
                                match lease {
                                    Some(lease) => {
                                        let disposition =
                                            self.inventory.borrow_mut().cancel(lease, credit)?;
                                        match disposition {
                                            CancelDisposition::DroppedUndrawn => {
                                                // The worker's exact non-execution proof is a
                                                // terminal Cancelled report, never a guessed death.
                                                self.report_wire(self.event(WorkerCreditEvent::Return {
                                                    credit,
                                                    kind: aiperf_workloads::routing::events::CreditReturnKind::Cancelled,
                                                    context_overflow: false,
                                                    completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                                                    end_conversation_on_truncation: false,
                                                })).await?;
                                            }
                                            CancelDisposition::FencedDrawn => {
                                                executing.push(credit)
                                            }
                                        }
                                    }
                                    None => executing.push(credit),
                                }
                            }
                            if all {
                                return Ok(Some(ControllerWorkCommand::Cancel {
                                    credits: Vec::new(),
                                }));
                            }
                            if !executing.is_empty() {
                                return Ok(Some(ControllerWorkCommand::Cancel {
                                    credits: executing,
                                }));
                            }
                            continue;
                        }
                        ControllerCreditCommand::Revoke { lease, phase } => {
                            self.inventory.borrow().validate_fence(lease, phase)?;
                            let undrawn = self.inventory.borrow_mut().revoke(lease)?;
                            // The fenced attestation is the only reclaim
                            // authority the issuer accepts. It is a wire-level
                            // event the runtime never produces, so it bypasses
                            // the runtime-event stamping path.
                            self.report_wire(WorkerGroupCreditEvent::RevokeAttestation {
                                worker: self.worker.clone(),
                                lease,
                                phase,
                                undrawn,
                                at: self.now(),
                            })
                            .await?;
                            continue;
                        }
                        ControllerCreditCommand::Shutdown { .. } => {
                            let mut cancelled = self.cancel_deferred(&[]);
                            let credits = self.inventory.borrow().credits();
                            for credit in credits {
                                let lease = self
                                    .inventory
                                    .borrow()
                                    .lease_of(credit)
                                    .ok_or_else(|| anyhow!("shutdown stock disappeared"))?;
                                let disposition = self.inventory.borrow_mut().cancel(lease, credit);
                                match disposition {
                                    Ok(CancelDisposition::DroppedUndrawn) => cancelled.push(credit),
                                    Ok(CancelDisposition::FencedDrawn)
                                    | Err(LeaseInventoryError::DuplicateCancel) => {}
                                    Err(error) => return Err(error.into()),
                                }
                            }
                            for credit in cancelled {
                                self.report_wire(self.event(WorkerCreditEvent::Return {
                                    credit,
                                    kind: aiperf_workloads::routing::events::CreditReturnKind::Cancelled,
                                    context_overflow: false,
                                    end_conversation_on_truncation: false,
                                    completion_error:
                                        aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                                }))
                                .await?;
                            }
                            return Ok(Some(ControllerWorkCommand::Shutdown));
                        }
                        ControllerCreditCommand::PhaseComplete { phase } => {
                            anyhow::ensure!(
                                self.deferred_ordinary.borrow().is_empty()
                                    && self.inventory.borrow().credits().is_empty(),
                                "phase boundary crossed unresolved held authority"
                            );
                            return Ok(Some(ControllerWorkCommand::PhaseComplete { phase }));
                        }
                        other => return Ok(Some(to_work_command(other))),
                    }
                }
                Ok(None) => return Ok(None),
                Err(error) => return Err(anyhow!("credit command lane: {error}")),
            }
        }
    }

    async fn report(&self, event: WorkerCreditEvent) -> Result<()> {
        self.report_failure.check()?;
        // A leased credit's terminal report frees its outstanding slot before
        // the wire send: the work is done, so the local slot is free. Ordinary
        // credits were never in the inventory (UnknownCredit is the ordinary
        // path, not an error); a real accounting fault still fails.
        let reconciled = match &event {
            WorkerCreditEvent::Return { credit, .. } => self.inventory.borrow_mut().settle(*credit),
            WorkerCreditEvent::FirstToken { credit, .. } => {
                self.inventory.borrow_mut().note_first_token(*credit)
            }
            _ => Ok(()),
        };
        match reconciled {
            Ok(()) => self.inventory_changed.notify_one(),
            Err(LeaseInventoryError::UnknownCredit) => {}
            Err(error) => return Err(anyhow!("lease inventory report: {error}")),
        }
        let is_connected = matches!(event, WorkerCreditEvent::Connected { .. });
        if let WorkerCreditEvent::Dispatchable(dispatchable) = &event {
            self.dispatchable.set(Some(*dispatchable));
        }
        let event = self.event(event);
        self.report_wire(event).await?;
        if is_connected && self.dispatchable.get().is_none() {
            self.dispatchable.set(Some(false));
        }
        Ok(())
    }

    fn worker_slots(&self) -> u32 {
        self.worker_slots
    }
}

impl<C: WorkerGroupCommandStream, E: WorkerGroupEventSink> CreditLaneWorkSource<C, E> {
    /// Queue an already-stamped wire event for lossless submission. The
    /// runtime's lifecycle/terminal reports go through [`Self::report`] (which
    /// stamps identity/tick); wire-only reports the runtime never produces
    /// (the lease attestation) come through here directly.
    async fn report_wire(&self, event: WorkerGroupCreditEvent) -> Result<()> {
        if matches!(event, WorkerGroupCreditEvent::Heartbeat(_)) {
            self.heartbeat.replace(Some(event));
            // No task/receipt is queued behind an in-progress submission just
            // to repeat liveness. Its owner or the next tick flushes the latest.
            if let Ok(mut events) = self.events.try_lock() {
                events.flush_ready(&self.heartbeat).await?;
            }
            return Ok(());
        }
        let submission = self.report_failure.pending();
        let (completed, receipt) = tokio::sync::oneshot::channel();
        let report = PendingReport { event, completed };
        // Waiting for queue capacity must also be able to drain abandoned
        // reporters' queued work: cancellation cannot strand a full queue with
        // no active pump. No extra wait is introduced to collect a batch.
        loop {
            tokio::select! {
                biased;
                permit = self.pending.reserve() => {
                    permit.map_err(|_| anyhow!("credit report queue closed"))?.send(report);
                    #[cfg(test)]
                    self.report_accepted.notify_one();
                    break;
                }
                mut events = self.events.lock() => { events.flush_ready(&self.heartbeat).await?; }
            }
        }
        self.events
            .lock()
            .await
            .flush_ready(&self.heartbeat)
            .await?;
        receipt
            .await
            .map_err(|_| anyhow!("credit report submission was interrupted"))?
            .map_err(|error| anyhow!("credit event lane: {error}"))?;
        submission.complete();
        Ok(())
    }
}

/// The producer's chunk size and the wire's hard ceiling live in different
/// crates and neither can see the other; this bridge is the only place that
/// sees both. If the producer's chunk ever grew past the decoder's bound,
/// every adaptive report from a busy group would be refused at the
/// controller and the phase would silently stop receiving feedback. A
/// module-scope `const` block (not one hidden inside `#[cfg(test)]`), so a
/// violation is a compile error on every build, not only a test run.
const _: () = assert!(
    aiperf_workloads::scheduling::credit_work::ADAPTIVE_WINDOW_REPORT_CHUNK
        <= super::protocol::MAX_ADAPTIVE_WINDOW_SAMPLES
);

#[cfg(test)]
mod tests {
    use crate::distributed::testing::StampedClock;
    use aiperf_workloads::routing::events::CreditReturnKind;
    use aiperf_workloads::routing::ids::{CorrelationId, CreditId};

    use super::*;
    use crate::distributed::credit::protocol::{
        ControllerCreditFrame, CreditDispatch, ShutdownReason, WorkerGroupCreditFrame,
    };
    use crate::distributed::credit::transport::{
        CreditTransportError, LoopbackCreditTransport, LoopbackWorkerGroupCredits,
    };
    use crate::distributed::credit::velo::VeloWorkerGroupCreditClient;

    fn dispatch_frame(worker_group_id: u32, sequence: u64) -> ControllerCreditCommand {
        ControllerCreditCommand::Credit(Box::new(CreditDispatch {
            execution_phase: 0,
            profiling: true,
            cache_bust: None,
            credit: CreditId(sequence),
            x_correlation_id: CorrelationId::from(format!("session-{worker_group_id}")),
            parent_correlation_id: None,
            conversation_index: 9,
            turn_index: 0,
            is_final_turn: true,
            has_forks: false,
            dispatch_ordinal: 1_234,
            phase_credit_index: 7,
            dispatched_at: Tick(1),
            dispatched_utc_ns: None,
            agentic: None,
            graph_loop: None,
        }))
    }

    fn source(
        worker_group_id: u32,
        end: LoopbackWorkerGroupCredits,
    ) -> CreditLaneWorkSource<
        crate::distributed::credit::transport::LoopbackWorkerGroupCommands,
        crate::distributed::credit::transport::LoopbackWorkerGroupEvents,
    > {
        let (commands, events) = end.split();
        CreditLaneWorkSource::new(worker_group_id, 4, StampedClock::new(), commands, events)
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn resolved_marker_crosses_real_loopback_credit_into_runtime_work() {
        use crate::distributed::credit::transport::CreditCommandSink;
        let (controller, mut ends) = LoopbackCreditTransport::pair(1);
        let (mut sink, _events) = controller.split();
        let source = source(0, ends.remove(0));
        let marker = aiperf_core::model::exchange::cache_bust::CacheBustMarker {
            target: aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix,
            text: "[rid:012345abcdef]\n\n".into(),
        };
        let mut command = dispatch_frame(0, 7);
        let ControllerCreditCommand::Credit(dispatch) = &mut command else {
            panic!("unexpected test case")
        };
        dispatch.cache_bust = Some(marker.clone());
        sink.send(&crate::distributed::credit::protocol::RoutedCreditCommand::new(0, command))
            .await
            .unwrap();
        let ControllerWorkCommand::Credit(credit) = source.recv().await.unwrap().unwrap() else {
            panic!("not a credit")
        };
        assert_eq!(credit.cache_bust, Some(marker));
    }

    /// The adapter's whole job in one pass: a wire credit becomes runtime work
    /// with every identity field preserved, and a runtime event becomes a frame
    /// stamped with this group's identity, a live tick, and a dense sequence.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn wire_frames_and_runtime_events_translate_in_both_directions() {
        let (controller, mut ends) = LoopbackCreditTransport::pair(1);
        let (mut sink, mut controller_events) = controller.split();
        let source = source(0, ends.remove(0));

        use crate::distributed::credit::transport::CreditCommandSink;
        use crate::distributed::credit::transport::CreditEventSource;
        sink.send(
            &crate::distributed::credit::protocol::RoutedCreditCommand::new(
                0,
                dispatch_frame(0, 7),
            ),
        )
        .await
        .expect("ships a credit");

        let work = source.recv().await.expect("lane").expect("a command");
        let ControllerWorkCommand::Credit(credit) = work else {
            panic!("expected a credit, got {work:?}");
        };
        assert_eq!(
            *credit.as_ref(),
            ControllerCredit {
                execution_phase: 0,
                profiling: true,
                cache_bust: None,
                credit: CreditId(7),
                x_correlation_id: CorrelationId::from("session-0"),
                conversation_index: 9,
                turn_index: 0,
                is_final_turn: true,
                dispatch_ordinal: 1_234,
                phase_credit_index: 7,
                dispatched_utc_ns: None,
                agentic: None,
                graph_loop: None,
            }
        );

        source
            .report(WorkerCreditEvent::Connected { worker_slots: 4 })
            .await
            .expect("reports");
        source
            .report(WorkerCreditEvent::Return {
                credit: CreditId(7),
                kind: CreditReturnKind::Normal,
                context_overflow: false,
                completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                end_conversation_on_truncation: false,
            })
            .await
            .expect("reports");

        let connected = controller_events
            .recv()
            .await
            .expect("lane")
            .expect("a frame");
        assert_eq!(connected.sequence, 0);
        // `validate` (run by the decoder) already required the embedded router
        // identity to be this group's, so a decoded frame proves the stamp.
        assert!(matches!(
            connected.event,
            WorkerGroupCreditEvent::Connected {
                worker_slots: 4,
                ..
            }
        ));
        let returned = controller_events
            .recv()
            .await
            .expect("lane")
            .expect("a frame");
        assert_eq!(returned.sequence, 1, "event sequence must be dense");
        let WorkerGroupCreditEvent::Return(event) = returned.event else {
            panic!("expected a return");
        };
        assert_eq!(event.credit, CreditId(7));
        assert_eq!(event.kind, CreditReturnKind::Normal);
        assert_eq!(event.at, Tick(17), "the event must carry the injected tick");
    }

    /// A window the driver produces survives translation with its absent fields
    /// still absent and its counts intact — the two properties the controller's
    /// merged statistics depend on.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn an_adaptive_window_reaches_the_wire_with_its_measurements_intact() {
        use aiperf_workloads::adaptive::window::{RequestSample, WindowStats};

        use crate::distributed::credit::transport::CreditEventSource;

        let (controller, mut ends) = LoopbackCreditTransport::pair(1);
        let (_sink, mut controller_events) = controller.split();
        let source = source(0, ends.remove(0));
        source
            .report(WorkerCreditEvent::AdaptiveWindow {
                phase: 3,
                stats: Box::new(WindowStats {
                    successful_requests: vec![
                        RequestSample {
                            request_latency_ns: 900,
                            ttft_ns: Some(300),
                            inter_token_latency_ns: Some(7.5),
                            output_sequence_length: Some(12),
                        },
                        RequestSample {
                            request_latency_ns: 1_100,
                            ttft_ns: None,
                            inter_token_latency_ns: None,
                            output_sequence_length: None,
                        },
                    ],
                    errors: 4,
                    cancelled: 1,
                    elapsed_sec: 1.0,
                    start_ns: 10,
                    end_ns: 1_000_000_010,
                }),
            })
            .await
            .expect("reports");

        let frame = controller_events
            .recv()
            .await
            .expect("lane")
            .expect("a frame");
        let WorkerGroupCreditEvent::AdaptiveWindow(report) = frame.event else {
            panic!("expected an adaptive window");
        };
        assert_eq!(report.phase, 3);
        assert_eq!(report.errors, 4);
        assert_eq!(report.cancelled, 1);
        assert_eq!(report.successful_requests.len(), 2);
        assert_eq!(report.successful_requests[0].ttft_ns, Some(300));
        assert_eq!(
            report.successful_requests[0].inter_token_latency_ns,
            Some(7.5)
        );
        assert_eq!(
            report.successful_requests[0].output_sequence_length,
            Some(12)
        );
        assert_eq!(report.successful_requests[1].ttft_ns, None);
        assert_eq!(report.successful_requests[1].output_sequence_length, None);
    }

    /// The driver's liveness and local-loss events reach the wire under this
    /// group's identity and its own clock, and the router accepts them:
    /// `Heartbeat` refreshes liveness without settling anything, `WorkerLost`
    /// is recorded as degraded local capacity without reclaiming the group.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn heartbeat_and_worker_loss_reach_the_router_as_liveness_and_local_loss() {
        use crate::distributed::credit::router::{
            ControllerCreditRouter, CreditEventOutcome, CreditRouterError,
        };

        use crate::distributed::credit::transport::CreditEventSource;

        let (controller, mut ends) = LoopbackCreditTransport::pair(1);
        let (_sink, mut controller_events) = controller.split();
        let source = source(0, ends.remove(0));
        let clock = StampedClock::new();

        source
            .report(WorkerCreditEvent::Heartbeat(CreditId(3)))
            .await
            .expect("reports");
        source
            .report(WorkerCreditEvent::WorkerLost)
            .await
            .expect("reports");

        let mut router = ControllerCreditRouter::new(1, clock);
        // Unregistered until the group's lane is announced; both events must
        // then be accepted for what they are.
        let heartbeat = controller_events
            .recv()
            .await
            .expect("lane")
            .expect("a frame");
        assert!(matches!(
            router.apply_event(&heartbeat),
            Err(CreditRouterError::Unregistered(_))
        ));
        router
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                0,
                WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(0),
                    worker_slots: 2,
                    at: Tick(1),
                },
            ))
            .expect("registers");
        assert!(matches!(
            router.apply_event(&heartbeat),
            Ok(CreditEventOutcome::Liveness)
        ));

        let lost = controller_events
            .recv()
            .await
            .expect("lane")
            .expect("a frame");
        let WorkerGroupCreditEvent::WorkerLost(event) = &lost.event else {
            panic!("expected a worker-loss event, got {:?}", lost.event);
        };
        assert_eq!(event.worker, worker_group_worker_id(0));
        assert_eq!(event.at, Tick(17), "the event must carry the injected tick");
        assert!(matches!(
            router.apply_event(&lost),
            Ok(CreditEventOutcome::LocalWorkerLost)
        ));
        assert_eq!(
            router.registered_worker_groups(),
            1,
            "a local worker loss must not retire the group"
        );
    }

    /// A shutdown of any reason stops the driver; the reason is the
    /// controller's own accounting and does not change what a group does.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn every_shutdown_reason_becomes_the_same_stop() {
        for reason in [
            ShutdownReason::RunComplete,
            ShutdownReason::Cancelled,
            ShutdownReason::ControllerFailure,
        ] {
            assert_eq!(
                to_work_command(ControllerCreditCommand::Shutdown { reason }),
                ControllerWorkCommand::Shutdown
            );
        }
    }

    /// A command that reached this group's lane but names another group is
    /// refused rather than executed, independently of the transport's own check.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn a_command_naming_another_group_is_refused_by_the_adapter() {
        struct MisaddressedStream;

        #[async_trait::async_trait(?Send)]
        impl WorkerGroupCommandStream for MisaddressedStream {
            async fn recv(
                &mut self,
            ) -> Result<
                Option<crate::distributed::credit::protocol::ControllerCreditFrame>,
                CreditTransportError,
            > {
                Ok(Some(
                    crate::distributed::credit::protocol::ControllerCreditFrame::new(
                        4,
                        0,
                        dispatch_frame(4, 1),
                    ),
                ))
            }
        }

        struct DiscardSink;

        #[async_trait::async_trait(?Send)]
        impl WorkerGroupEventSink for DiscardSink {
            async fn send(
                &mut self,
                _event: &WorkerGroupCreditEvent,
            ) -> Result<(), CreditTransportError> {
                Ok(())
            }
        }

        let source =
            CreditLaneWorkSource::new(0, 1, StampedClock::new(), MisaddressedStream, DiscardSink);
        let error = source.recv().await.expect_err("must be refused");
        assert!(error.to_string().contains("addressed to worker group 4"));
    }

    struct AwaitingCommands(Rc<tokio::sync::Notify>);

    #[async_trait::async_trait(?Send)]
    impl WorkerGroupCommandStream for AwaitingCommands {
        async fn recv(
            &mut self,
        ) -> Result<
            Option<crate::distributed::credit::protocol::ControllerCreditFrame>,
            CreditTransportError,
        > {
            self.0.notify_one();
            std::future::pending().await
        }
    }

    struct FailingReports;

    #[async_trait::async_trait(?Send)]
    impl WorkerGroupEventSink for FailingReports {
        async fn send(&mut self, _: &WorkerGroupCreditEvent) -> Result<(), CreditTransportError> {
            Err(CreditTransportError::Io("scripted report failure".into()))
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_failed_lossless_report_wakes_and_fails_the_blocked_command_reader() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let entered = Rc::new(tokio::sync::Notify::new());
                let source = Rc::new(CreditLaneWorkSource::new(
                    0,
                    1,
                    StampedClock::new(),
                    AwaitingCommands(entered.clone()),
                    FailingReports,
                ));
                let reader = source.clone();
                let receive = tokio::task::spawn_local(async move { reader.recv().await });
                entered.notified().await;
                assert!(
                    source
                        .report(WorkerCreditEvent::Return {
                            credit: CreditId(9),
                            kind: CreditReturnKind::Normal,
                            context_overflow: false,
                            end_conversation_on_truncation: false,
                            completion_error:
                                aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                        })
                        .await
                        .is_err()
                );
                let failure = crate::distributed::testing::paused_timeout(
                    std::time::Duration::from_secs(5),
                    receive,
                )
                .await
                .unwrap()
                .unwrap()
                .unwrap_err();
                assert!(failure.to_string().contains("lossless credit report"));
                assert!(
                    source
                        .report(WorkerCreditEvent::GraphWindowFlushed { phase: 0 })
                        .await
                        .is_err()
                );
            })
            .await;
    }

    #[tokio::test(start_paused = true)]
    async fn a_cancelled_accepted_lossless_report_cannot_leave_a_live_command_loop() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (_controller, mut ends) = LoopbackCreditTransport::pair(1);
                let (commands, _events) = ends.remove(0).split();
                let batches = Rc::new(std::cell::RefCell::new(Vec::new()));
                let source = Rc::new(CreditLaneWorkSource::new(
                    0,
                    1,
                    StampedClock::new(),
                    commands,
                    BatchSpy(batches),
                ));
                let held = source.events.lock().await;
                let reporter = source.clone();
                let report = tokio::task::spawn_local(async move {
                    reporter
                        .report(WorkerCreditEvent::GraphWindowFlushed { phase: 0 })
                        .await
                });
                crate::distributed::testing::paused_timeout(
                    std::time::Duration::from_secs(5),
                    source.report_accepted.notified(),
                )
                .await
                .unwrap();
                assert_eq!(source.pending.capacity(), REPORT_BATCH_ITEMS - 1);
                report.abort();
                assert!(report.await.unwrap_err().is_cancelled());
                drop(held);
                assert!(
                    source
                        .recv()
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains("was cancelled")
                );
            })
            .await;
    }

    #[tokio::test(start_paused = true)]
    async fn a_failed_replaceable_heartbeat_does_not_latch_lossless_failure() {
        let entered = Rc::new(tokio::sync::Notify::new());
        let source = CreditLaneWorkSource::new(
            0,
            1,
            StampedClock::new(),
            AwaitingCommands(entered),
            FailingReports,
        );
        assert!(
            source
                .report(WorkerCreditEvent::Heartbeat(CreditId(1)))
                .await
                .is_err()
        );
        source.report_failure.check().unwrap();
    }

    struct BatchSpy(Rc<std::cell::RefCell<Vec<Vec<WorkerGroupCreditEvent>>>>);

    #[async_trait::async_trait(?Send)]
    impl WorkerGroupEventSink for BatchSpy {
        async fn send(
            &mut self,
            event: &WorkerGroupCreditEvent,
        ) -> Result<(), CreditTransportError> {
            self.send_batch(std::slice::from_ref(event)).await
        }
        async fn send_batch(
            &mut self,
            events: &[WorkerGroupCreditEvent],
        ) -> Result<(), CreditTransportError> {
            self.0.borrow_mut().push(events.to_vec());
            Ok(())
        }
    }

    #[tokio::test(start_paused = true)]
    async fn already_queued_reports_coalesce_in_admission_order_without_a_timer() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (_controller, mut ends) = LoopbackCreditTransport::pair(1);
                let (commands, _events) = ends.remove(0).split();
                let batches = Rc::new(std::cell::RefCell::new(Vec::new()));
                let source = Rc::new(CreditLaneWorkSource::new(
                    0,
                    1,
                    StampedClock::new(),
                    commands,
                    BatchSpy(batches.clone()),
                ));
                let held = source.events.lock().await;
                let mut reports = tokio::task::JoinSet::new();
                for phase in 0..3_u32 {
                    let worker = source.clone();
                    reports.spawn_local(async move {
                        worker
                            .report(WorkerCreditEvent::GraphWindowFlushed { phase })
                            .await
                    });
                    crate::distributed::testing::paused_timeout(
                        std::time::Duration::from_secs(5),
                        source.report_accepted.notified(),
                    )
                    .await
                    .unwrap();
                    assert_eq!(
                        source.pending.capacity(),
                        REPORT_BATCH_ITEMS - phase as usize - 1
                    );
                }
                drop(held);
                while let Some(report) = reports.join_next().await {
                    report.unwrap().unwrap();
                }
                let batches = batches.borrow();
                assert_eq!(batches.len(), 1);
                assert_eq!(batches[0].len(), 3);
                for (phase, event) in batches[0].iter().enumerate() {
                    assert!(matches!(event,
                        WorkerGroupCreditEvent::GraphWindowFlushed { phase: actual, .. }
                            if *actual == phase as u32
                    ));
                }
            })
            .await;
    }

    #[tokio::test(start_paused = true)]
    async fn heartbeats_wait_in_one_replaceable_slot_without_taking_report_capacity() {
        let (_controller, mut ends) = LoopbackCreditTransport::pair(1);
        let (commands, _events) = ends.remove(0).split();
        let batches = Rc::new(std::cell::RefCell::new(Vec::new()));
        let source = CreditLaneWorkSource::new(
            0,
            1,
            StampedClock::new(),
            commands,
            BatchSpy(batches.clone()),
        );
        let held = source.events.lock().await;
        for index in 0..100_000 {
            source
                .report(WorkerCreditEvent::Heartbeat(CreditId(index)))
                .await
                .unwrap();
        }
        assert_eq!(source.pending.capacity(), REPORT_BATCH_ITEMS);
        assert!(matches!(source.heartbeat.borrow().as_ref(),
            Some(WorkerGroupCreditEvent::Heartbeat(event)) if event.credit == CreditId(99_999)
        ));
        assert!(batches.borrow().is_empty());
        drop(held);
        source
            .report(WorkerCreditEvent::GraphWindowFlushed { phase: 1 })
            .await
            .unwrap();
        assert!(source.heartbeat.borrow().is_none());
        let batches = batches.borrow();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].len(), 2);
        assert!(matches!(
            batches[0][0],
            WorkerGroupCreditEvent::GraphWindowFlushed { .. }
        ));
        assert!(matches!(
            batches[0][1],
            WorkerGroupCreditEvent::Heartbeat(_)
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn a_full_queue_of_abandoned_receipts_cannot_strand_later_submission() {
        let (_controller, mut ends) = LoopbackCreditTransport::pair(1);
        let (commands, _events) = ends.remove(0).split();
        let batches = Rc::new(std::cell::RefCell::new(Vec::new()));
        let source = CreditLaneWorkSource::new(
            0,
            1,
            StampedClock::new(),
            commands,
            BatchSpy(batches.clone()),
        );
        for phase in 0..REPORT_BATCH_ITEMS {
            let (completed, abandoned) = tokio::sync::oneshot::channel();
            drop(abandoned);
            source
                .pending
                .send(PendingReport {
                    event: WorkerGroupCreditEvent::GraphWindowFlushed {
                        worker: worker_group_worker_id(0),
                        phase: phase as u32,
                        at: Tick(0),
                    },
                    completed,
                })
                .await
                .unwrap();
        }
        crate::distributed::testing::paused_timeout(
            std::time::Duration::from_secs(5),
            source.report(WorkerCreditEvent::GraphWindowFlushed { phase: 99 }),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            batches.borrow().iter().map(Vec::len).sum::<usize>(),
            REPORT_BATCH_ITEMS + 1
        );
    }

    fn test_lease_admission(
        cap: u32,
        prefill: Option<u32>,
    ) -> super::super::lease::LeasePhaseAdmission {
        super::super::lease::LeasePhaseAdmission {
            phase: 0,
            epoch: 0,
            expires_in_ns: None,
            concurrency_cap: cap,
            prefill_budget: prefill,
            max_retained_items: 1024,
            max_retained_bytes: 1 << 20,
            eager_budget: crate::distributed::credit::protocol::eager::EagerBudget::new(0, 0, 1)
                .unwrap(),
            max_grant_items: 1024,
        }
    }

    #[derive(Clone, Default)]
    struct LeaseReports(Rc<RefCell<Vec<WorkerGroupCreditEvent>>>);

    #[async_trait::async_trait(?Send)]
    impl WorkerGroupEventSink for LeaseReports {
        async fn send(
            &mut self,
            event: &WorkerGroupCreditEvent,
        ) -> Result<(), CreditTransportError> {
            self.0.borrow_mut().push(event.clone());
            Ok(())
        }
    }

    fn lease_record(credit: u64) -> CreditDispatch {
        CreditDispatch {
            execution_phase: 0,
            profiling: true,
            cache_bust: None,
            credit: CreditId(credit),
            x_correlation_id: CorrelationId::from(format!("session-{credit}")),
            parent_correlation_id: None,
            conversation_index: credit,
            turn_index: 0,
            is_final_turn: true,
            has_forks: false,
            dispatch_ordinal: credit,
            phase_credit_index: credit,
            dispatched_at: Tick(0),
            dispatched_utc_ns: None,
            agentic: None,
            graph_loop: None,
        }
    }

    fn lease_frame(
        cap: u32,
        prefill: Option<u32>,
        ids: std::ops::Range<u64>,
    ) -> ControllerCreditFrame {
        let frame = ControllerCreditFrame::new(
            0,
            0,
            ControllerCreditCommand::Grant {
                lease: super::super::lease::LeaseId {
                    epoch: 0,
                    member: 0,
                    ordinal: 0,
                },
                phase: 0,
                expires_in_ns: None,
                concurrency_cap: cap,
                prefill_budget: prefill,
                max_retained_bytes: 1 << 20,
                records: ids.map(lease_record).collect(),
            },
        );
        // Exercise actual wire producer/decoder, not only a constructed enum.
        super::super::protocol::decode_controller_frame(&frame.encode().unwrap()).unwrap()
    }

    /// A scripted command stream: yields each frame once, then stays empty.
    struct ScriptedCommands(std::cell::RefCell<std::collections::VecDeque<ControllerCreditFrame>>);

    #[async_trait::async_trait(?Send)]
    impl WorkerGroupCommandStream for ScriptedCommands {
        async fn recv(&mut self) -> Result<Option<ControllerCreditFrame>, CreditTransportError> {
            let frame = self.0.borrow_mut().pop_front();
            match frame {
                Some(frame) => Ok(Some(frame)),
                None => std::future::pending().await,
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn grant_execution_phase_mismatch_is_rejected_before_inventory_changes() {
        let valid = lease_frame(2, None, 0..1);
        let mut mismatched = valid.clone();
        let ControllerCreditCommand::Grant { records, .. } = &mut mismatched.command else {
            panic!("unexpected test case")
        };
        records[0].execution_phase = 1;
        let source = CreditLaneWorkSource::new(
            0,
            1,
            StampedClock::new(),
            ScriptedCommands(RefCell::new(vec![mismatched, valid].into())),
            LeaseReports::default(),
        );
        source
            .begin_lease_phase(test_lease_admission(2, None))
            .unwrap();
        let Err(error) = source.recv().await else {
            panic!("mismatched Grant refused");
        };
        let error = error.to_string();
        assert!(
            error.contains("invalid grant identity or bounds"),
            "{error}"
        );
        assert!(source.inventory.borrow().credits().is_empty());
        // The valid frame uses the same lease ordinal and credit. Acceptance
        // proves the failed validation neither stocked nor consumed authority.
        let ControllerWorkCommand::Credit(credit) = source.recv().await.unwrap().unwrap() else {
            panic!("expected valid credit");
        };
        assert_eq!(credit.credit, CreditId(0));
        assert_eq!(credit.execution_phase, 0);
    }

    /// A granted lease stocks the inventory and its credits draw without a
    /// wire round trip; a fenced revoke answers with exactly the undrawn set.
    #[tokio::test(start_paused = true)]
    async fn a_lease_grant_stocks_and_draws_and_a_revoke_fences() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let lease = crate::distributed::credit::lease::LeaseId {
                    epoch: 0,
                    member: 0,
                    ordinal: 0,
                };
                let record = |credit: u64| CreditDispatch {
                    execution_phase: 0,
                    profiling: true,
                    cache_bust: None,
                    credit: CreditId(credit),
                    x_correlation_id: CorrelationId::from(format!("session-{credit}")),
                    parent_correlation_id: None,
                    conversation_index: credit,
                    turn_index: 0,
                    is_final_turn: true,
                    has_forks: false,
                    dispatch_ordinal: credit,
                    phase_credit_index: credit,
                    dispatched_at: Tick(0),
                    dispatched_utc_ns: None,
                    agentic: None,
                    graph_loop: None,
                };
                let grant = ControllerCreditFrame::new(
                    0,
                    0,
                    ControllerCreditCommand::Grant {
                        lease,
                        phase: 0,
                        expires_in_ns: None,
                        concurrency_cap: 2,
                        prefill_budget: None,
                        max_retained_bytes: 1 << 20,
                        records: vec![record(0), record(1)],
                    },
                );
                let source = CreditLaneWorkSource::new(
                    0,
                    1,
                    StampedClock::new(),
                    ScriptedCommands(std::cell::RefCell::new(vec![grant].into())),
                    LeaseReports::default(),
                );
                source
                    .begin_lease_phase(test_lease_admission(2, None))
                    .unwrap();
                // The Grant is intercepted and stocks the inventory; each recv
                // draws the next credit in grant order.
                let first = source.recv().await.unwrap().expect("first credit");
                let ControllerWorkCommand::Credit(first) = first else {
                    panic!("expected a credit");
                };
                assert_eq!(first.credit, CreditId(0));
                let second = source.recv().await.unwrap().expect("second credit");
                let ControllerWorkCommand::Credit(second) = second else {
                    panic!("expected a credit");
                };
                assert_eq!(second.credit, CreditId(1));
                use futures::FutureExt;
                assert!(
                    source.recv().now_or_never().is_none(),
                    "all stock is drawn; wait for progress or commands"
                );
            })
            .await;
    }

    #[tokio::test(start_paused = true)]
    async fn sparse_admissions_activate_only_at_the_independent_phase_hook() {
        let source = CreditLaneWorkSource::new(
            0,
            1,
            StampedClock::new(),
            ScriptedCommands(RefCell::new(vec![lease_frame(2, None, 0..2)].into())),
            LeaseReports::default(),
        )
        .with_lease_phases(3, vec![test_lease_admission(2, None)])
        .unwrap();
        assert!(
            source.inventory.borrow().is_pristine(),
            "configuration is not activation"
        );
        source.enter_phase(0).unwrap();
        source.recv().await.unwrap().unwrap();
        source.recv().await.unwrap().unwrap();
        assert!(
            source.enter_phase(1).is_err(),
            "undrained authority cannot cross phases"
        );
        for credit in [CreditId(0), CreditId(1)] {
            source
                .report(WorkerCreditEvent::Return {
                    credit,
                    kind: CreditReturnKind::Normal,
                    context_overflow: false,
                    completion_error:
                        aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                    end_conversation_on_truncation: false,
                })
                .await
                .unwrap();
        }
        source.enter_phase(1).unwrap();
        let mut delayed = lease_frame(2, None, 2..3);
        if let ControllerCreditCommand::Grant { lease, .. } = &mut delayed.command {
            lease.ordinal = 1;
        }
        source
            .commands
            .lock()
            .await
            .0
            .borrow_mut()
            .push_back(delayed);
        assert!(
            source.recv().await.is_err(),
            "next ordinary phase cannot reactivate prior eligibility"
        );
        assert!(source.enter_phase(3).is_err());
    }

    #[test]
    fn phase_configuration_rejects_duplicate_and_out_of_range_resources() {
        let source = || {
            CreditLaneWorkSource::new(
                0,
                1,
                StampedClock::new(),
                ScriptedCommands(RefCell::new(Vec::new().into())),
                LeaseReports::default(),
            )
        };
        assert!(source().with_lease_phases(0, Vec::new()).is_err());
        let admitted = test_lease_admission(2, None);
        assert!(
            source()
                .with_lease_phases(1, vec![admitted, admitted])
                .is_err()
        );
        assert!(
            source()
                .with_lease_phases(
                    1,
                    vec![super::super::lease::LeasePhaseAdmission {
                        phase: 1,
                        ..admitted
                    }]
                )
                .is_err()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn an_unadmitted_wire_grant_cannot_activate_inventory() {
        let source = CreditLaneWorkSource::new(
            0,
            1,
            StampedClock::new(),
            ScriptedCommands(RefCell::new(vec![lease_frame(2, None, 0..2)].into())),
            LeaseReports::default(),
        );
        assert!(
            source
                .recv()
                .await
                .unwrap_err()
                .to_string()
                .contains("admitted active phase")
        );
        assert_eq!(source.inventory.borrow().counts(Tick(0)).undrawn, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_queued_cancel_removes_undrawn_stock_before_the_next_draw() {
        use futures::FutureExt;
        let reports = LeaseReports::default();
        let source = CreditLaneWorkSource::new(
            0,
            1,
            StampedClock::new(),
            ScriptedCommands(RefCell::new(vec![lease_frame(1, None, 0..2)].into())),
            reports.clone(),
        );
        source
            .begin_lease_phase(test_lease_admission(1, None))
            .unwrap();
        assert!(matches!(
            source.recv().await.unwrap(),
            Some(ControllerWorkCommand::Credit(_))
        ));
        source
            .commands
            .lock()
            .await
            .0
            .borrow_mut()
            .push_back(ControllerCreditFrame::new(
                0,
                1,
                ControllerCreditCommand::Cancel {
                    credits: vec![CreditId(1)],
                    at: Tick(1),
                },
            ));
        // Free A before servicing the already queued Cancel B: draw-first
        // would incorrectly start B here.
        source
            .report(WorkerCreditEvent::Return {
                credit: CreditId(0),
                kind: CreditReturnKind::Normal,
                context_overflow: false,
                completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                end_conversation_on_truncation: false,
            })
            .await
            .unwrap();
        assert!(source.recv().now_or_never().is_none());
        assert!(reports.0.borrow().iter().any(|event| matches!(event,
            WorkerGroupCreditEvent::Return(event) if event.credit == CreditId(1) && event.kind == CreditReturnKind::Cancelled)));
        assert_eq!(source.inventory.borrow().counts(source.now()).undrawn, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_runtime_first_token_releases_prefill_before_its_wire_report() {
        let source = CreditLaneWorkSource::new(
            0,
            1,
            StampedClock::new(),
            ScriptedCommands(RefCell::new(vec![lease_frame(2, Some(1), 0..2)].into())),
            LeaseReports::default(),
        );
        source
            .begin_lease_phase(test_lease_admission(2, Some(1)))
            .unwrap();
        source.recv().await.unwrap().unwrap();
        source
            .report(WorkerCreditEvent::FirstToken {
                credit: CreditId(0),
                at: Tick(1),
            })
            .await
            .unwrap();
        let Some(ControllerWorkCommand::Credit(next)) = source.recv().await.unwrap() else {
            panic!("next credit");
        };
        assert_eq!(next.credit, CreditId(1));
        assert_eq!(
            source.inventory.borrow().counts(source.now()).outstanding,
            2,
            "one worker thread is not a request concurrency limit"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn ordinary_fallback_preserves_stock_order_and_rejects_later_grants() {
        let source = CreditLaneWorkSource::new(
            0,
            1,
            StampedClock::new(),
            ScriptedCommands(RefCell::new(
                vec![
                    lease_frame(3, None, 0..2),
                    ControllerCreditFrame::new(
                        0,
                        1,
                        ControllerCreditCommand::Credit(Box::new(lease_record(2))),
                    ),
                ]
                .into(),
            )),
            LeaseReports::default(),
        );
        source
            .begin_lease_phase(test_lease_admission(3, None))
            .unwrap();
        let mut order = Vec::new();
        for _ in 0..3 {
            let Some(ControllerWorkCommand::Credit(record)) = source.recv().await.unwrap() else {
                panic!("credit");
            };
            order.push(record.credit);
        }
        assert_eq!(order, vec![CreditId(0), CreditId(1), CreditId(2)]);
        assert_eq!(source.deferred_ordinary_bytes.get(), 0);
        let mut late = lease_frame(3, None, 3..4);
        if let ControllerCreditCommand::Grant { lease, .. } = &mut late.command {
            lease.ordinal = 1;
        }
        source.commands.lock().await.0.borrow_mut().push_back(late);
        assert!(
            source
                .recv()
                .await
                .unwrap_err()
                .to_string()
                .contains("Grant after ordinary fallback")
        );
    }

    #[tokio::test(start_paused = true)]
    async fn cancel_at_local_cap_reconciles_stock_and_deferred_ordinary_exactly_once() {
        use futures::FutureExt;
        let reports = LeaseReports::default();
        let source = CreditLaneWorkSource::new(
            0,
            1,
            StampedClock::new(),
            ScriptedCommands(RefCell::new(vec![lease_frame(1, None, 0..2)].into())),
            reports.clone(),
        );
        source
            .begin_lease_phase(test_lease_admission(1, None))
            .unwrap();
        source.recv().await.unwrap().unwrap();
        {
            let commands = source.commands.lock().await;
            commands.0.borrow_mut().extend([
                ControllerCreditFrame::new(
                    0,
                    1,
                    ControllerCreditCommand::Credit(Box::new(lease_record(2))),
                ),
                ControllerCreditFrame::new(
                    0,
                    2,
                    ControllerCreditCommand::Cancel {
                        credits: vec![CreditId(1), CreditId(2)],
                        at: Tick(1),
                    },
                ),
            ]);
        }
        assert!(
            source.recv().now_or_never().is_none(),
            "queued cancel progresses even at local draw cap"
        );
        let mut cancelled = reports
            .0
            .borrow()
            .iter()
            .filter_map(|event| match event {
                WorkerGroupCreditEvent::Return(event)
                    if event.kind == CreditReturnKind::Cancelled =>
                {
                    Some(event.credit)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        cancelled.sort();
        assert_eq!(cancelled, vec![CreditId(1), CreditId(2)]);
        assert_eq!(source.deferred_ordinary_bytes.get(), 0);
        assert!(source.deferred_ordinary.borrow().is_empty());
        assert_eq!(
            source.inventory.borrow().counts(source.now()).outstanding,
            1
        );
    }

    #[tokio::test(start_paused = true)]
    async fn shutdown_reconciles_held_stock_and_deferred_ordinary_but_not_drawn_work() {
        let reports = LeaseReports::default();
        let source = CreditLaneWorkSource::new(
            0,
            1,
            StampedClock::new(),
            ScriptedCommands(RefCell::new(vec![lease_frame(1, None, 0..2)].into())),
            reports.clone(),
        );
        source
            .begin_lease_phase(test_lease_admission(1, None))
            .unwrap();
        source.recv().await.unwrap().unwrap();
        {
            let commands = source.commands.lock().await;
            commands.0.borrow_mut().extend([
                ControllerCreditFrame::new(
                    0,
                    1,
                    ControllerCreditCommand::Credit(Box::new(lease_record(2))),
                ),
                ControllerCreditFrame::new(
                    0,
                    2,
                    ControllerCreditCommand::Shutdown {
                        reason: ShutdownReason::ControllerFailure,
                    },
                ),
            ]);
        }
        assert!(matches!(
            source.recv().await.unwrap(),
            Some(ControllerWorkCommand::Shutdown)
        ));
        let cancelled = reports
            .0
            .borrow()
            .iter()
            .filter(|event| {
                matches!(event,
            WorkerGroupCreditEvent::Return(event) if event.kind == CreditReturnKind::Cancelled)
            })
            .count();
        assert_eq!(cancelled, 2);
        assert_eq!(
            source.inventory.borrow().counts(source.now()).outstanding,
            1
        );
        assert_eq!(source.deferred_ordinary_bytes.get(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn mixed_retention_charges_large_eager_identity_and_next_phase_resets_latch() {
        use futures::FutureExt;
        let source = CreditLaneWorkSource::new(
            0,
            1,
            StampedClock::new(),
            ScriptedCommands(RefCell::new(vec![lease_frame(1, None, 0..2)].into())),
            LeaseReports::default(),
        );
        let mut admitted = test_lease_admission(1, None);
        admitted.max_retained_items = 2;
        admitted.max_grant_items = 2;
        admitted.eager_budget =
            crate::distributed::credit::protocol::eager::EagerBudget::with_ceiling(512, 0, 0, 1)
                .unwrap();
        source.begin_lease_phase(admitted).unwrap();
        source.recv().await.unwrap().unwrap();
        let mut fat = lease_record(2);
        fat.x_correlation_id = CorrelationId::from("x".repeat(380));
        let command = ControllerCreditCommand::Credit(Box::new(fat.clone()));
        crate::distributed::credit::protocol::eager::split_controller_command(
            &command,
            admitted.eager_budget,
        )
        .unwrap();
        source
            .commands
            .lock()
            .await
            .0
            .borrow_mut()
            .push_back(ControllerCreditFrame::new(0, 1, command));
        assert!(source.recv().now_or_never().is_none());
        let (items, bytes) = admitted.deferred_ordinary_limits().unwrap();
        assert!(
            source.deferred_ordinary.borrow().len()
                + source.inventory.borrow().undrawn(source.now())
                <= items
        );
        assert_eq!(
            source.deferred_ordinary_bytes.get(),
            super::super::lease::retained_entry_bytes(&fat)
        );
        assert!(source.deferred_ordinary_bytes.get() <= bytes);
        source
            .report(WorkerCreditEvent::Return {
                credit: CreditId(0),
                kind: CreditReturnKind::Normal,
                context_overflow: false,
                completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                end_conversation_on_truncation: false,
            })
            .await
            .unwrap();
        source.recv().await.unwrap().unwrap();
        source
            .report(WorkerCreditEvent::Return {
                credit: CreditId(1),
                kind: CreditReturnKind::Normal,
                context_overflow: false,
                completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                end_conversation_on_truncation: false,
            })
            .await
            .unwrap();
        source.recv().await.unwrap().unwrap();
        assert!(source.ordinary_only.get());
        assert_eq!(source.deferred_ordinary_bytes.get(), 0);
        admitted.phase = 1;
        source.begin_lease_phase(admitted).unwrap();
        assert!(!source.ordinary_only.get());
        let mut fresh = lease_frame(1, None, 3..4);
        if let ControllerCreditCommand::Grant {
            lease,
            phase,
            records,
            ..
        } = &mut fresh.command
        {
            lease.ordinal = 1;
            *phase = admitted.phase;
            for record in records {
                record.execution_phase = admitted.phase;
            }
        }
        let fresh =
            super::super::protocol::decode_controller_frame(&fresh.encode().unwrap()).unwrap();
        source.commands.lock().await.0.borrow_mut().push_back(fresh);
        let Some(ControllerWorkCommand::Credit(record)) = source.recv().await.unwrap() else {
            panic!("fresh phase credit");
        };
        assert_eq!(record.credit, CreditId(3));
        assert_eq!(record.execution_phase, admitted.phase);
    }

    #[tokio::test(start_paused = true)]
    async fn a_wire_revoke_attests_exact_undrawn_stock_and_retains_drawn_work() {
        use futures::FutureExt;
        let reports = LeaseReports::default();
        let source = CreditLaneWorkSource::new(
            0,
            1,
            StampedClock::new(),
            ScriptedCommands(RefCell::new(vec![lease_frame(1, None, 0..3)].into())),
            reports.clone(),
        );
        source
            .begin_lease_phase(test_lease_admission(1, None))
            .unwrap();
        source.recv().await.unwrap().unwrap();
        source
            .commands
            .lock()
            .await
            .0
            .borrow_mut()
            .push_back(ControllerCreditFrame::new(
                0,
                1,
                ControllerCreditCommand::Revoke {
                    lease: super::super::lease::LeaseId {
                        epoch: 0,
                        member: 0,
                        ordinal: 0,
                    },
                    phase: 0,
                },
            ));
        assert!(source.recv().now_or_never().is_none());
        let events = reports.0.borrow();
        let proof = events
            .iter()
            .find_map(|event| {
                if let WorkerGroupCreditEvent::RevokeAttestation { undrawn, .. } = event {
                    Some(undrawn)
                } else {
                    None
                }
            })
            .unwrap();
        assert_eq!(*proof, vec![CreditId(1), CreditId(2)]);
        let counts = source.inventory.borrow().counts(source.now());
        assert_eq!(counts.undrawn, 0);
        assert_eq!(counts.outstanding, 1);
    }

    /// The `?Send` Velo lane really does split into two halves that satisfy the
    /// adapter's bounds. A compile-time assertion: nothing else in this crate
    /// pins that, and the whole seam depends on it.
    #[allow(dead_code)]
    fn velo_lane_satisfies_the_adapter_bounds(client: VeloWorkerGroupCreditClient) {
        let (commands, events) = client.split();
        let _source: CreditLaneWorkSource<_, _> =
            CreditLaneWorkSource::new(0, 1, StampedClock::new(), commands, *events);
    }
}
