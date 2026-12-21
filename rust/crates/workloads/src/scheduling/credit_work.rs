// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Executing **controller-issued** credits: the worker-group half of
//! controller-owned routing.
//!
//! Under `DispatchMode::Centralized` a *local* run drives itself — one issuer
//! loop samples the dataset, paces arrivals, and routes each turn across its own
//! worker threads (`aiperf_engine::phase::centralized`). Under **controller-owned** routing
//! the run's single issuer lives in the controller process instead
//! (`aiperf_engine::distributed::credit::issuer`), and a worker group
//! executes only what it is handed. This module is what a worker group runs in
//! that mode.
//!
//! # The seam, and why it lives here
//!
//! The engine's `distributed` module depends on its `runtime` module, never the
//! reverse, so the Velo credit lane cannot be handed to runtime code as a
//! concrete type. This module therefore owns the trait
//! ([`crate::scheduling::credit_work::CreditWorkSource`]) and the vocabulary it
//! speaks ([`crate::scheduling::credit_work::ControllerWorkCommand`], [`crate::scheduling::credit_work::WorkerCreditEvent`]);
//! `aiperf_engine::distributed` implements it over its own transport. That is the
//! same direction, and the same `#[async_trait(?Send)]` boxed shape, that
//! the engine's `DistributedExecutionHooks` already uses for
//! artifact/record shipping.
//!
//! The vocabulary is expressed in `crate::routing` identifiers
//! ([`crate::routing::ids::CreditId`], [`crate::routing::ids::CorrelationId`], [`crate::routing::ids::Tick`], [`crate::routing::events::CreditReturnKind`]) rather than
//! runtime-local twins, because that module is the lowest-level owner of credit
//! identity and both the engine's `runtime` and `distributed` modules already
//! depend on it. Only the *envelope* is restated here; the wire frames
//! (`CreditDispatch`/`WorkerGroupCreditEvent`) stay in `aiperf_engine::distributed`
//! where the protocol and its framing live.
//!
//! # Why this is a [`Workload`](crate::scheduling::scheduled::Workload), not a second pipeline
//!
//! Everything a scheduled phase produces — capture identities and the dispatch
//! ordinal they fix, the per-record artifact lanes, accuracy capture, the live
//! fan-out, terminal record processors, and the in-process
//! `CentralizedRouterAdapter` placement across the group's own worker threads —
//! hangs off [`crate::scheduling::scheduled::ScheduledRuntime`] and the phase plan, *below*
//! the workload seam. A phase's [`Workload`](crate::scheduling::scheduled::Workload) is only
//! "what decides to issue the next turn, and when". Controller-owned routing
//! changes exactly that and nothing else, so `ControllerCreditWorkload` is a
//! `Workload` and the rest of the pipeline is reused unchanged rather than
//! reimplemented thinner.
//!
//! # Turn 0 versus continuations
//!
//! A root credit names a `conversation_index`; the worker group draws that
//! absolute corpus position through
//! [`ConversationSource::next_at_position`](crate::multiturn::ConversationSource::next_at_position)
//! (unpartitioned in this mode — the controller owns selection, so a residue
//! filter here would hide positions it can legitimately name).
//!
//! A continuation cannot be drawn that way: its prompt splices the live model
//! reply only the executing worker has seen. The controller's router is sticky,
//! so turn `n+1` of a session is placed on the group that ran turn `n`; that
//! group builds the continuation in its own terminal callback (exactly as
//! [`crate::scheduling::request_rate`] does) and **parks** it, and the controller's next
//! credit for that session releases it. A credit naming a turn this group has no
//! parked continuation for is returned `Failed` rather than guessed at.
//!
//! # Phases
//!
//! The credit lane is one per worker-group *process* and lives for the whole
//! execution, but a run has several phases and each phase owns its own plan:
//! its own metrics phase, record processors, phase identity, and artifact
//! attribution. So there is one `ControllerCreditWorkload` per phase over one
//! shared lane, and a phase's workload ends when the controller announces that
//! phase's boundary ([`crate::scheduling::credit_work::ControllerWorkCommand::PhaseComplete`]). Without that
//! signal phase 0's workload would keep draining the lane and attribute every
//! later phase's credits to itself.
//!
//! The boundary travels on the credit lane rather than the separate phaser
//! plane precisely because it must be *ordered with respect to the credits it
//! terminates*. The controller emits it only after the phase has fully drained,
//! so on a per-destination ordered lane a worker group cannot see it before the
//! last credit that belongs in front of it.
//!
//! # Ordinals
//!
//! See [`crate::scheduling::credit_work::ControllerOrdinalLedger`]: under controller-owned issuance the
//! run-global dispatch ordinal is the controller's, not a residue formula of
//! this group's own. One ledger is shared by every phase's workload, because
//! `flat_local` is the *capture's* begin order across the whole pipeline, not a
//! per-phase counter.

use std::cell::Cell;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use anyhow::Result;
use anyhow::anyhow;
use async_trait::async_trait;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use crate::adaptive::SharedWindowSampler;
use crate::adaptive::window::WindowStats;
use crate::adaptive::window::{TumblingWindowSampler, WindowSampler};
use crate::multiturn::ConversationSource;
use crate::routing::events::CreditReturnKind;
use crate::routing::ids::{CorrelationId, CreditId, Tick};
use crate::timing::scheduler::LocalTaskScheduler;
use aiperf_core::clock::Clock;
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::clock::offset::BaselineRttProbe;
use aiperf_core::clock::offset::ClockOffsetConfig;
use aiperf_core::clock::offset::ClockOffsetTracker;
use aiperf_core::clock::offset::ClockProbeConfig;
use aiperf_core::clock::offset::ProbeStep;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::distributed::{ModuloWorkerGroupPartition, WorkerGroupPartition};
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use uuid::Uuid;

use crate::scheduling::scheduled::{ScheduledRuntime, Workload};
use aiperf_core::model::distributed::issuance::IssuanceAuthority;

/// One controller-issued credit, as an executing worker group needs it.
///
/// Identity only, never a compiled request body — the group builds the body from
/// its own dataset. Mirrors `aiperf_distributed`'s `CreditDispatch` minus the
/// fields only the controller's router consumes (`parent_correlation_id`,
/// `has_forks`, `dispatched_at`), which no execution decision here reads.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ControllerCredit {
    /// Zero-based phase in the executed program, independent of authored origin.
    pub execution_phase: u32,
    /// Expected materialization role, validated before creating or resuming work.
    pub profiling: bool,
    /// Controller-resolved marker consumed unchanged by worker materialization.
    pub cache_bust: Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker>,
    /// Controller-assigned credit identity, unique for the run. Echoed back on
    /// every lifecycle event so the controller can settle it.
    pub credit: CreditId,
    /// Routing key this credit was placed under; the session identity the
    /// executing turn carries.
    pub x_correlation_id: CorrelationId,
    /// Absolute corpus position of the conversation to execute.
    pub conversation_index: u64,
    /// Zero-based turn within that conversation.
    pub turn_index: u32,
    /// Whether this is the conversation's final turn.
    pub is_final_turn: bool,
    /// Dense run-global dispatch ordinal stamped by the controller's single
    /// issuer. Recorded through [`crate::scheduling::credit_work::ControllerOrdinalLedger`].
    pub dispatch_ordinal: u64,
    /// Actual zero-based credit index within the configured phase, independent
    /// of prior phases and their authored budgets.
    pub phase_credit_index: u64,
    /// The controller's routing instant on its own wall clock (nanoseconds
    /// since the Unix epoch), when the controller has a UTC anchor for the run.
    ///
    /// This is the cross-host clock-offset sample source: paired with this
    /// group's wall-clock receipt instant it estimates the skew between the two
    /// hosts, and mapped back through that estimate it names the controller's
    /// issue tick in this group's timeline for export. It is never read by a
    /// scheduling, placement, or pacing decision.
    pub dispatched_utc_ns: Option<i64>,
    /// The agentic replay node this credit names, when the controller's
    /// agentic driver issued it. Present exactly on agentic phases: an agentic
    /// credit is one node of one realized tree instance, never a whole trace
    /// and never a corpus-position draw, and every consumer refuses the kind it
    /// does not execute. See [`agentic`].
    pub agentic: Option<Box<agentic::AgenticTurnIdentity>>,
    /// The graph engine's loop lane instance this whole-trace graph credit
    /// names, when the controller drives the AgentPerf v2 loop. Present exactly
    /// on a graph loop phase; every other consumer refuses it. See
    /// [`graph_loop`].
    pub graph_loop: Option<graph_loop::GraphLoopInstance>,
}

/// One controller → worker-group command.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ControllerWorkCommand {
    /// Execute one credit. The only command that creates work.
    Credit(Box<ControllerCredit>),
    /// Cancel specific in-flight credits, or every credit this group holds when
    /// `credits` is empty.
    Cancel {
        /// Credits to cancel; empty means all.
        credits: Vec<CreditId>,
    },
    /// Liveness probe, answered with [`WorkerCreditEvent::Pong`].
    Ping {
        /// Controller tick to echo back.
        at: Tick,
    },
    /// Echo of one of this group's [`WorkerCreditEvent::TimePing`] frames.
    ///
    /// The baseline-RTT probe's reply. The controller echoes the sequence and
    /// the send instant verbatim and contributes no clock of its own, so the
    /// round trip is measured entirely on this group's clock and is immune to the
    /// cross-host skew it feeds. Matched on `sequence` alone, exactly as the
    /// pin's `handle_pong` does: a reply to a probe that already timed out must
    /// never be credited to the probe now in flight.
    TimePong {
        /// Probe sequence number, echoed from the ping.
        sequence: u64,
        /// This group's send instant, echoed from the ping.
        sent_at_ns: i64,
    },
    /// The named phase's controller-owned adaptive controller entered
    /// `sustain`, so this group must stop counting requests that were already
    /// in flight when the command arrived.
    ///
    /// Carries no instant deliberately: the cutoff is applied against *this*
    /// group's clock, which is the only clock its sampler's request start
    /// timestamps belong to. See the wire variant's documentation
    /// (`aiperf_engine::distributed`'s `ControllerCreditCommand::AdaptiveSustain`) for
    /// why the cutoff is pushed down here rather than applied at the controller.
    AdaptiveSustain {
        /// Zero-based executed (lowered) phase ordinal whose controller entered sustain.
        phase: u32,
    },
    /// The issuer finished issuing this executed phase's credits. Earlier
    /// credits retain terminal ownership until their actual returns are drained.
    ///
    /// Terminal for the `ControllerCreditWorkload` whose own phase index it
    /// names. The lane itself stays open — the next phase's workload keeps
    /// draining it.
    PhaseComplete {
        /// Zero-based ordinal of the phase that finished in the executed
        /// (lowered) program, including a synthesized warmup phase. Both
        /// processes index the same lowered list, so the ordinal needs no name
        /// table.
        phase: u32,
    },
    /// Start the named autonomous graph warmup directive, not a credit budget.
    BeginGraphPhase {
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
    },
    /// Flush this phase's graph measurements before controller finalization.
    FlushGraphWindow {
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
    },
    /// Apply a worker-group-local graph-node prefill cap.
    GraphPrefillTarget {
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
        /// Monotonic target revision within the run.
        generation: u64,
        /// Positive worker-local node slot limit.
        limit: u32,
    },
    /// Every lane of the graph engine's loop passed its slice: stop issuing
    /// every in-flight trace's pending nodes and children and wait only for
    /// requests already on the wire (single-process `finish_loop`). Ordered on
    /// the lane after every credit of the phase.
    FinishGraphLoop {
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
    },
    /// Stop accepting credits and drain. Terminal for this lane.
    Shutdown,
}

/// One worker-group → controller lifecycle or credit event.
///
/// Carries no `worker`/`at` fields: the implementation of [`crate::scheduling::credit_work::CreditWorkSource`]
/// owns this group's router identity and its clock, so a driver cannot report an
/// event in another group's name or on a timeline the transport does not share.
///
/// Not [`Eq`]: [`Self::AdaptiveWindow`] carries floating-point measurements.
#[derive(Clone, Debug, PartialEq)]
pub enum WorkerCreditEvent {
    /// This group refused a controller-routed agentic replay node it could not
    /// rebuild exactly. A run-integrity fault: the controller fails the whole
    /// run with `reason` as its cause rather than continue with the node
    /// missing. The node's own terminal (`Failed`) follows separately.
    NodeRefused {
        /// The refused credit.
        credit: CreditId,
        /// Why, bounded to [`agentic::MAX_NODE_REFUSAL_REASON_BYTES`].
        reason: String,
    },
    /// The graph warmup directive finalized its records and handoff frontier.
    GraphWarmupCompleted {
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
        /// Whether finalization produced a complete, usable frontier.
        successful: bool,
    },
    /// This graph phase initialized its control lane. Repeated during directives as liveness.
    GraphPhaseReady {
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
    },
    /// The phase's final graph samples were reported before this acknowledgement.
    GraphWindowFlushed {
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
    },
    /// A graph placement acknowledged its worker-local node target.
    GraphPrefillApplied {
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
        /// Target revision applied to the placement.
        generation: u64,
        /// Actual worker-local node slot limit.
        limit: u32,
    },
    /// A non-cancelled node recorded past its loop lane's slice returned on
    /// this group: the lane passed its slice. Reported once per lane instance;
    /// the controller retires the lane on the first report.
    GraphLoopSlicePassed {
        /// Zero-based executed (lowered) phase ordinal.
        phase: u32,
        /// The loop lane that passed its slice.
        lane: u32,
    },
    /// This group's lane is up and it is ready to be registered.
    Connected {
        /// Local worker threads credits will execute on.
        worker_slots: u32,
    },
    /// This group entered or left the dispatchable set.
    Dispatchable(bool),
    /// The credit's first response token arrived. Does not settle it.
    FirstToken {
        /// Credit whose first token was observed.
        credit: CreditId,
        /// Observation tick, retained unchanged while transport capacity is full.
        at: Tick,
    },
    /// In-flight liveness for one credit. Does not settle it.
    Heartbeat(CreditId),
    /// The credit reached a terminal state. The only event that settles it.
    Return {
        /// The settled credit.
        credit: CreditId,
        /// How it terminated.
        kind: CreditReturnKind,
        /// The executed response was classified as a context-length overflow.
        context_overflow: bool,
        /// The executed response's completion-error evidence.
        completion_error: crate::routing::events::CompletionEvidence,
        /// Whether truncation policy ends this successful non-final conversation.
        end_conversation_on_truncation: bool,
    },
    /// Answer to [`ControllerWorkCommand::Ping`].
    Pong {
        /// The tick echoed from the ping.
        ping_at: Tick,
    },
    /// Worker-initiated round-trip probe, answered with
    /// [`ControllerWorkCommand::TimePong`].
    ///
    /// Sent only when this group has a UTC anchor, i.e. when the cross-host
    /// correction is actually active. The measured round trip is halved into the
    /// one-way transit estimate the correction subtracts from the min-filtered
    /// offset, so a run that never probes keeps the pin's documented raw-offset
    /// fallback rather than claiming a transit it never measured.
    TimePing {
        /// Probe sequence number, monotonic across the probe's whole lifetime.
        sequence: u64,
        /// This group's own clock when the ping was sent, echoed back by the
        /// controller so the reply is self-describing.
        sent_at_ns: i64,
    },
    /// This group lost one of its own local execution worker threads.
    ///
    /// Not a claim that the group is gone: the group keeps its registration,
    /// its sticky bindings, and everything it holds, and local recovery has
    /// already re-terminated whatever the lost thread owned. It is a report of
    /// degraded local capacity that the controller would otherwise have no way
    /// to see — its liveness sweep can only observe a whole silent process,
    /// never a thread lost inside one that is still speaking.
    ///
    /// Carries no worker index: the wire event names the reporting worker
    /// *group*, which is the granularity the controller's router places at, and
    /// a group-local thread index would mean nothing on the other side.
    WorkerLost,
    /// One bounded slice of this group's adaptive assessment window, for a
    /// controller-owned phase whose authored `adaptive_scale` the controller's
    /// issuer drives.
    ///
    /// Produced only by a phase that authors `adaptive_scale`; every other run
    /// never builds the sampler that fills it and pays nothing for this variant
    /// beyond the enum's size.
    AdaptiveWindow {
        /// Zero-based executed (lowered) phase ordinal this window belongs to. The lane is
        /// one per worker-group process for the whole run, so a report in
        /// flight across a phase boundary must be attributable to the phase
        /// that produced it rather than folded into the next one.
        phase: u32,
        /// The tumbling window this group closed, on this group's own clock.
        stats: Box<WindowStats>,
    },
}

/// A worker group's end of the controller credit lane.
///
/// `&self` throughout with interior mutability in the implementation, because
/// the driver's receive loop and its per-turn terminal callbacks hold the same
/// handle concurrently. An implementation must therefore keep the inbound and
/// outbound halves independently borrowable: [`Self::recv`] is parked for the
/// whole time a [`Self::report`] from a completion callback runs.
///
/// `?Send` because the real implementation is built on a single-threaded Velo
/// instance whose futures are `!Send`, and because everything else on a worker
/// group's execution reactor is worker-local by the same thread-per-core rule.
#[async_trait(?Send)]
pub trait CreditWorkSource {
    /// Enter an executing phase before reporting readiness or receiving work.
    ///
    /// Sources with admitted phase resources select them by this index; commands
    /// cannot authorize their own phase resources. Ordinary sources need no
    /// additional activation. This does not replace the controller's phase gate.
    fn enter_phase(&self, _phase: u32) -> Result<()> {
        Ok(())
    }

    /// Next command, or `None` once the lane is closed.
    ///
    /// Called from exactly one place (the driver's loop). A per-frame protocol
    /// fault is an `Err` that does not close the lane; the driver surfaces it
    /// and stops, because it cannot know what work it just lost.
    async fn recv(&self) -> Result<Option<ControllerWorkCommand>>;

    /// Report one lifecycle or terminal event to the controller.
    async fn report(&self, event: WorkerCreditEvent) -> Result<()>;

    /// Local worker threads this group executes credits on, reported in
    /// [`WorkerCreditEvent::Connected`].
    fn worker_slots(&self) -> u32;
}

/// The controller's dispatch ordinals, in this group's own issue order.
///
/// # Why an [`IssuanceAuthority`] cannot simply compute it
///
/// [`DistributedAutonomousIssuer`](aiperf_core::model::distributed::issuance::DistributedAutonomousIssuer)
/// derives a turn's global ordinal from a *static residue* — worker group `k`'s
/// `m`-th turn of a phase is `base + m*count + k` — which is dense only because
/// the controller pre-partitions the corpus by that same residue. Controller-owned
/// routing replaces that with dynamic least-loaded placement: which group runs a
/// given conversation is not a function of anything this group knows. The dense
/// `0..total` tiling `merge_records_in_global_order` depends on is then supplied
/// by the controller's single issuer, which stamps
/// [`ControllerCredit::dispatch_ordinal`], and the group's only job is to stamp
/// what it was given.
///
/// # How the index lines up
///
/// The engine's `RunCapture::begin` runs before
/// [`Self::push`]'s ledger entry is ever read, but NOT always synchronously
/// on the driver's own loop: on the credit-dispatch path (`send_credit`)
/// `begin` runs synchronously before any `.await`; on the ordinary
/// `dispatch_turn` path it runs inside the task
/// `crate::scheduling::scheduled::ScheduledRuntime::issue_turn_internal`
/// spawns, so it is FIFO-ordered
/// relative to this driver's issue order rather than literally synchronous
/// with it. Both orders are dense in issue order either way — the local
/// scheduler polls spawned tasks in spawn order — so both the retained path
/// (`patch_joined_ingest`, indexed by the identity's position) and the
/// exact-fold path (`fold_streaming`, indexed by `assign_fold_ordinal`) still
/// see that same dense index as `flat_local`. So [`Self::push`] immediately
/// before `issue_turn` — and [`Self::rollback`] if the runtime refused it, which
/// happens before `begin` — keeps ledger index and `flat_local` equal by
/// construction.
///
/// Phase credit indices are retained separately, keyed by configured phase and
/// the worker runtime's local credit id. Retained, folded, and live capture all
/// read those indices independently of global ordinals and completion order.
#[derive(Debug, Default)]
pub struct ControllerOrdinalLedger {
    ordinals: RefCell<Vec<(usize, u32)>>,
    phase_ordinals: RefCell<HashMap<u32, Vec<usize>>>,
}

impl ControllerOrdinalLedger {
    /// A ledger with no recorded issuance.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record both controller indices for the turn about to be issued.
    /// Each phase's vector is addressed by the executing runtime's local credit id.
    pub fn push(&self, phase_index: u32, dispatch_ordinal: u64, phase_credit_index: u64) {
        self.ordinals.borrow_mut().push((
            usize::try_from(dispatch_ordinal).unwrap_or(usize::MAX),
            phase_index,
        ));
        self.phase_ordinals
            .borrow_mut()
            .entry(phase_index)
            .or_default()
            .push(usize::try_from(phase_credit_index).unwrap_or(usize::MAX));
    }

    /// Undo the most recent [`Self::push`] for a turn the runtime refused.
    ///
    /// A refused turn never reaches `begin`, so leaving its ordinal in place
    /// would shift every later turn's ordinal by one.
    #[expect(
        clippy::expect_used,
        reason = "invariant: every global ordinal is appended with a matching phase ledger entry"
    )]
    pub fn rollback(&self) {
        if let Some((_, phase_index)) = self.ordinals.borrow_mut().pop() {
            self.phase_ordinals
                .borrow_mut()
                .get_mut(&phase_index)
                .expect("recorded global ordinal has a phase ledger")
                .pop();
        }
    }

    /// Number of ordinals recorded so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ordinals.borrow().len()
    }

    /// Whether nothing has been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ordinals.borrow().is_empty()
    }

    /// The ordinal recorded at `index`, if any.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<usize> {
        self.ordinals.borrow().get(index).map(|(global, _)| *global)
    }

    /// The controller's actual phase credit index for a worker-local credit.
    #[must_use]
    pub fn phase_credit_index(&self, phase_index: u32, local_credit: usize) -> Option<usize> {
        self.phase_ordinals
            .borrow()
            .get(&phase_index)
            .and_then(|ordinals| ordinals.get(local_credit))
            .copied()
    }
}

/// Stamps each record with the controller's dispatch ordinal for that turn.
///
/// Reports the identity partition, because under controller-owned routing this
/// group owns no residue class of the corpus at all — the ordinal it stamps is
/// already run-global, so there is nothing left for a partition to stride.
#[derive(Debug)]
pub struct ControllerIssuedOrdinals {
    ledger: Rc<ControllerOrdinalLedger>,
    partition: ModuloWorkerGroupPartition,
}

impl ControllerIssuedOrdinals {
    /// Build an authority reading `ledger`.
    #[must_use]
    pub fn new(ledger: Rc<ControllerOrdinalLedger>) -> Self {
        Self {
            ledger,
            partition: ModuloWorkerGroupPartition::direct(),
        }
    }
}

impl IssuanceAuthority for ControllerIssuedOrdinals {
    fn global_ordinal(
        &self,
        flat_local: usize,
        _phase_ordinal_base: usize,
        _within_phase_local: usize,
        _phase_index: Option<usize>,
    ) -> usize {
        // A turn with no recorded ordinal cannot have come from this driver
        // (every issued credit pushes first) -- reaching this arm means the
        // push-before-issue invariant this ledger exists to enforce was
        // violated somewhere upstream. `IssuanceAuthority::global_ordinal` is
        // infallible by trait contract, so this cannot return an error; it
        // falls back to the local index, which keeps the record dense within
        // this group rather than colliding every such record on one slot. But
        // under controller-owned issuance a local index can collide with a
        // REAL controller ordinal whenever the controller's span starts near
        // zero (a colliding value corrupts `merge_records_in_global_order`'s
        // tiling precondition, the exact property this ledger protects) -- so
        // this is loud rather than silent: it should never fire in a working
        // driver, and if it does, that is a bug worth surfacing immediately,
        // not a value worth trusting quietly.
        self.ledger.get(flat_local).unwrap_or_else(|| {
            tracing::error!(
                component = "credit_work",
                flat_local,
                "controller ordinal ledger has no entry for this record -- the \
                 push-before-issue invariant was violated; falling back to the \
                 local index, which may collide with a real controller ordinal"
            );
            flat_local
        })
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: the driver records every accepted credit before issuance and capture supplies its configured phase"
    )]
    fn phase_local_ordinal(&self, phase_index: Option<usize>, within_phase_local: usize) -> usize {
        // The driver records every accepted credit before issuance, and capture
        // supplies its configured phase identity. Missing metadata is an internal
        // invariant violation: deriving a number from authored budgets is unsafe.
        phase_index
            .and_then(|phase| u32::try_from(phase).ok())
            .and_then(|phase| self.ledger.phase_credit_index(phase, within_phase_local))
            .expect("controller capture requires recorded configured-phase credit metadata")
    }

    fn partition(&self) -> &dyn WorkerGroupPartition {
        &self.partition
    }
}

/// Why the driver's loop ended.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CreditConsumerStop {
    /// The controller announced this workload's own phase boundary. The lane
    /// stays open for the next phase's workload.
    PhaseComplete,
    /// The controller sent `Shutdown`.
    Shutdown,
    /// The lane closed without a `Shutdown`.
    LaneClosed,
    /// The lane failed mid-phase. Everything this driver had in flight was
    /// still drained before the error propagated, but the credits it holds
    /// cannot be settled with a controller it can no longer reach.
    TransportFailed,
}

/// What one run of [`ControllerCreditWorkload`] executed.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CreditConsumerOutcome {
    /// Credits admitted and issued as real turns.
    pub executed: u64,
    /// Credits refused before issuance (no parked continuation, a source error,
    /// or the runtime declining the turn). Each was returned `Failed`.
    pub rejected: u64,
    /// Cancel commands observed.
    pub cancelled: u64,
}

pub mod agentic;
pub mod graph_loop;
pub mod signals;

/// One credit this group is currently executing.
struct InFlightCredit {
    /// Session the credit's turn belongs to, for diagnostics.
    session: String,
    /// Per-credit teardown latch, carried with the turn to whoever owns it.
    cancellation: Rc<CreditCancellation>,
}

/// Per-credit teardown latch for one admitted turn on the ordinary dispatch
/// path.
///
/// Owns the native cancellation token handed to
/// [`ScheduledRuntime::issue_turn_with_hooks_and_cancellation`]: `cancel` fires
/// it, and the dispatch task reads it directly, so no bridge task converts
/// anything.
struct CreditCancellation {
    token: CancellationToken,
}

impl CreditCancellation {
    fn new() -> Self {
        Self {
            token: CancellationToken::new(),
        }
    }

    /// Request teardown. Idempotent: a second `Cancel` naming the same credit
    /// must not wake a dispatch that already unwound, and cancelling an
    /// already-cancelled token is a no-op.
    fn cancel(&self) {
        self.token.cancel();
    }

    /// The token the issued turn's dispatch task observes.
    fn token(&self) -> CancellationToken {
        self.token.clone()
    }
}

/// Shared state the driver's loop and its per-turn callbacks both touch.
struct ConsumerState {
    /// Continuations built at a terminal and awaiting the controller's credit
    /// for that session's next turn, keyed by `x_correlation_id`.
    parked: RefCell<HashMap<String, TurnToSend>>,
    /// Credits this group currently holds. Ordered so a cancellation sweep and
    /// the heartbeat tick both walk them deterministically.
    in_flight: RefCell<signals::CreditSignals<InFlightCredit>>,
    signal_ready: Notify,
    executed: Cell<u64>,
    rejected: Cell<u64>,
    cancelled: Cell<u64>,
    /// Agentic node refusals awaiting submission ahead of other controls.
    refusals: RefCell<std::collections::VecDeque<WorkerCreditEvent>>,
}

impl ConsumerState {
    fn new() -> Self {
        Self {
            parked: RefCell::new(HashMap::new()),
            in_flight: RefCell::new(signals::CreditSignals::default()),
            signal_ready: Notify::new(),
            refusals: RefCell::new(std::collections::VecDeque::new()),
            executed: Cell::new(0),
            rejected: Cell::new(0),
            cancelled: Cell::new(0),
        }
    }
}

/// Samples after which this group closes its adaptive window early rather than
/// holding the rest of the assessment period.
///
/// A window's sample count is `throughput * period`, which nothing in the
/// authored configuration bounds: a fast endpoint under a large concurrency cap
/// can complete far more requests in one second than a single frame should
/// carry. Closing early keeps every frame small *without* discarding or
/// subsampling anything — the controller sums whatever arrives inside its own
/// assessment period, so N small exact reports and one large exact report fold
/// to the same window.
///
/// Deliberately below `aiperf_engine::distributed`'s `MAX_ADAPTIVE_WINDOW_SAMPLES`, the
/// wire's own hard ceiling, so the two are not the same number by coincidence:
/// this one is a throughput/latency choice the producer owns, that one is a
/// safety bound the decoder enforces against any producer. The bridge crate,
/// which is the only one that sees both, asserts the ordering.
pub const ADAPTIVE_WINDOW_REPORT_CHUNK: usize = 8_192;

/// A [`WindowSampler`] that counts what it has accumulated and wakes the
/// driver's loop once a reportable chunk exists.
///
/// The driver cannot ask a `dyn WindowSampler` how full it is, and adding that
/// question to the trait would put a producer-framing concern into the shared
/// adaptive vocabulary. Counting here instead keeps the trait untouched and
/// costs one `Cell` increment per completed turn.
///
/// The count is of *every* ingested return, not just the successful ones, so it
/// is conservative: it can close a window slightly early, never late.
struct ChunkedWindowSampler {
    inner: TumblingWindowSampler,
    pending: Rc<Cell<usize>>,
    full: Rc<Notify>,
}

impl ChunkedWindowSampler {
    fn count_one(&self) {
        let pending = self.pending.get().saturating_add(1);
        self.pending.set(pending);
        if pending >= ADAPTIVE_WINDOW_REPORT_CHUNK {
            self.full.notify_one();
        }
    }
}

impl WindowSampler for ChunkedWindowSampler {
    fn on_sample(
        &mut self,
        request_started_ns: i64,
        status: ReplayTerminalStatus,
        sample: Option<crate::adaptive::RequestSample>,
    ) {
        self.inner.on_sample(request_started_ns, status, sample);
        self.count_one();
    }

    fn on_record(&mut self, record: &aiperf_core::model::metrics::RecordIngest) {
        self.inner.on_record(record);
        self.count_one();
    }

    fn on_arrival(&mut self, uuid: Uuid, at_ns: i64) {
        self.inner.on_arrival(uuid, at_ns);
    }

    fn on_admit(&mut self, uuid: Uuid, at_ns: i64) {
        self.inner.on_admit(uuid, at_ns);
    }

    fn on_token(&mut self, uuid: Uuid, at_ns: i64) {
        self.inner.on_token(uuid, at_ns);
    }

    fn on_usage(
        &mut self,
        uuid: Uuid,
        usage: aiperf_core::model::exchange::dispatch::ObservedUsage,
    ) {
        self.inner.on_usage(uuid, usage);
    }

    fn on_terminal(&mut self, uuid: Uuid, status: ReplayTerminalStatus, at_ns: i64) {
        self.inner.on_terminal(uuid, status, at_ns);
        self.count_one();
    }

    fn ignore_records_started_before(&mut self, at_ns: i64) {
        self.inner.ignore_records_started_before(at_ns);
    }

    fn take(&mut self, end_ns: i64) -> WindowStats {
        self.pending.set(0);
        self.inner.take(end_ns)
    }
}

/// The driver's half of a controller-owned adaptive phase's window reporting.
///
/// Holds the sampler the phase's record processor feeds, the period the
/// controller assesses on, and the deadline of the window currently open.
pub struct AdaptiveWindowFeed {
    sampler: SharedWindowSampler,
    /// Fired by [`ChunkedWindowSampler`] when the open window has reached
    /// [`ADAPTIVE_WINDOW_REPORT_CHUNK`].
    ///
    /// A stored permit with nobody waiting only causes one extra, smaller
    /// report, which is harmless: the controller folds reports by arrival
    /// inside its own period, so more of them changes no statistic.
    full: Rc<Notify>,
    /// The authored `assessment_period_seconds`, in nanoseconds. Matching the
    /// controller's own cadence is what makes one controller assessment see
    /// roughly one window from each group rather than a partial one.
    period_ns: i64,
    /// Absolute clock deadline of the window currently open. Lane traffic
    /// cannot postpone reports from the groups whose measurements the
    /// controller needs.
    next_report_ns: Cell<i64>,
}

impl AdaptiveWindowFeed {
    /// Wait until this group's open window is due, either because its period
    /// elapsed or because it filled.
    pub async fn wait_until_due(&self, clock: &Rc<dyn Clock>) {
        let remaining = self.next_report_ns.get().saturating_sub(clock.now_ns());
        if remaining <= 0 {
            return;
        }
        let sleep = clock.clone().sleep(remaining);
        tokio::select! {
            () = sleep => {}
            () = self.full.notified() => {}
        }
    }

    /// Close the open window at `now_ns` and open the next one.
    pub fn take(&self, now_ns: i64) -> WindowStats {
        self.next_report_ns
            .set(now_ns.saturating_add(self.period_ns));
        self.sampler.borrow_mut().take(now_ns)
    }

    /// Stop counting requests that were already in flight at `at_ns`.
    pub fn ignore_records_started_before(&self, at_ns: i64) {
        self.sampler
            .borrow_mut()
            .ignore_records_started_before(at_ns);
    }
}

/// Build the sampler a controller-owned adaptive phase's record processor feeds,
/// together with the driver-side feed that reports it.
///
/// Returned as a pair because the two halves are wired into different places:
/// the sampler goes to the phase's record processor (the same
/// `AdaptiveSamplerRecordProcessor` the local online path uses, over the same
/// `RecordIngest`s), and the feed goes to the credit driver, which owns the
/// reporting cadence.
pub fn adaptive_window_feed(
    window_start_ns: i64,
    period_ns: i64,
) -> Result<(SharedWindowSampler, AdaptiveWindowFeed)> {
    if period_ns <= 0 {
        return Err(anyhow!(
            "a controller-owned adaptive phase needs a positive assessment period, got {period_ns} \
             ns"
        ));
    }
    let pending = Rc::new(Cell::new(0usize));
    let full = Rc::new(Notify::new());
    let sampler: SharedWindowSampler = Rc::new(RefCell::new(Box::new(ChunkedWindowSampler {
        inner: TumblingWindowSampler::new(window_start_ns),
        pending,
        full: full.clone(),
    })));
    let feed = AdaptiveWindowFeed {
        sampler: sampler.clone(),
        full,
        period_ns,
        next_report_ns: Cell::new(window_start_ns.saturating_add(period_ns)),
    };
    Ok((sampler, feed))
}

/// Map a controller wall-clock instant into this member's monotonic timeline.
///
/// `correction_ns` is the estimated `worker_utc − controller_utc` offset, so
/// adding it lands on the worker's wall clock and the anchor then projects that
/// onto the monotonic timeline every other exported timestamp of the record
/// already lives in.
///
/// Returns `None` on overflow rather than saturating: a wrapped instant would
/// silently move one record's admit stamp by centuries.
fn controller_instant_in_member_frame(
    anchor: UtcMonotonicAnchor,
    controller_utc_ns: i64,
    correction_ns: i64,
) -> Option<i64> {
    controller_utc_ns
        .checked_add(correction_ns)?
        .checked_sub(anchor.utc_ns)?
        .checked_add(anchor.monotonic_ns)
}

/// Executes controller-issued credits as real turns on this worker group.
///
/// See the module documentation for the seam, the turn-0/continuation split, and
/// the ordinal contract.
pub struct ControllerCreditWorkload {
    source: Rc<dyn CreditWorkSource>,
    conversations: Rc<RefCell<Box<dyn ConversationSource>>>,
    ordinals: Rc<ControllerOrdinalLedger>,
    clock: Rc<dyn Clock>,
    state: Rc<ConsumerState>,
    outcome: RefCell<CreditConsumerOutcome>,
    stopped: Cell<Option<CreditConsumerStop>>,
    /// This phase's dispatchability-withdrawal report completed successfully.
    /// An unfinished attempt is retried rather than silently abandoned.
    dispatchability_withdrawn: Cell<bool>,
    /// Zero-based ordinal of the phase this instance drives in the executed
    /// (lowered) program, including a synthesized warmup phase. One instance
    /// per phase: the lane is shared for the whole execution, but a phase's
    /// records, ordinal base, identity, and record processors belong to that
    /// phase's plan alone, so the workload that feeds them must end at its own
    /// boundary.
    phase_index: u32,
    /// Free-running period, in nanoseconds on the injected clock, at which this
    /// driver proves it is alive. See [`DEFAULT_HEARTBEAT_INTERVAL_NS`].
    heartbeat_interval_ns: i64,
    /// Local worker losses already reported, against the placement's monotonic
    /// count, so each lost thread is reported exactly once.
    reported_worker_losses: Cell<u64>,
    /// Adaptive window reporting for this phase, present only when the phase
    /// authors `adaptive_scale` under controller-owned routing. `None` for
    /// every other phase, which therefore builds no sampler, spawns no extra
    /// timer, and sends no extra frame.
    adaptive: Option<AdaptiveWindowFeed>,
    /// This group's UTC pairing for its own monotonic timeline, when it has one.
    ///
    /// Present only on a real clock that calibrated an anchor; a virtual clock
    /// has no wall clock, so it stays absent and no correction is ever applied
    /// — the pin's own gate, because correcting a same-clock measurement would
    /// inject transit noise rather than remove skew.
    utc_anchor: Option<UtcMonotonicAnchor>,
    /// Cross-host clock-offset estimate, fed by the controller's issue instant
    /// on every credit this group executes.
    ///
    /// Read only when building the exported admit stamp; scheduling, pacing,
    /// and adaptive window sampling keep this group's raw clock.
    clock_offset: RefCell<ClockOffsetTracker>,
    /// Credit-lane round-trip probe that measures the one-way transit the
    /// correction subtracts from the min-filtered offset.
    ///
    /// Present under exactly the same gate as the correction itself — a real
    /// clock that calibrated a UTC anchor. A virtual clock, or a real one that
    /// failed to anchor, never sends a probe frame at all, so every
    /// single-clock-domain run keeps its byte-identical credit traffic.
    baseline_probe: Option<RefCell<BaselineRttProbe>>,
    /// Present on a phase that executes controller-scheduled agentic replay
    /// nodes. Such a phase executes only agentic credits and every other phase
    /// refuses them, so a credit can never be silently reinterpreted as the
    /// other kind.
    agentic: Option<agentic::AgenticCreditMode>,
}

#[derive(Clone, Copy)]
enum ScheduledReport {
    Credit(signals::SignalKey),
    Control,
    DispatchabilityWithdrawal,
    Adaptive,
    WorkerLoss,
    Heartbeat,
}

#[derive(Default)]
struct ScheduledReports {
    driver: signals::ReportDriver<ScheduledReport>,
    // Every queued Pong must remain charged to its producer's outstanding
    // operation until exact peer + ping_at completion, including this queue.
    controls: std::collections::VecDeque<WorkerCreditEvent>,
    adaptive: Option<signals::AdaptiveReportCursor>,
    heartbeat: Option<WorkerCreditEvent>,
    next_class: u8,
}

impl ScheduledReports {
    fn start_next(
        &mut self,
        source: &Rc<dyn CreditWorkSource>,
        state: &ConsumerState,
        runtime: &ScheduledRuntime,
        reported_losses: u64,
    ) -> Result<()> {
        if self.driver.is_pending() {
            return Ok(());
        }
        for offset in 0..5 {
            let class = (self.next_class + offset) % 5;
            let next = match class {
                0 => self.controls.pop_front().map(|event| {
                    let key = if matches!(&event, WorkerCreditEvent::Dispatchable(false)) {
                        ScheduledReport::DispatchabilityWithdrawal
                    } else {
                        ScheduledReport::Control
                    };
                    (key, event)
                }),
                1 => state
                    .in_flight
                    .borrow()
                    .next()
                    .map(|(key, event)| (ScheduledReport::Credit(key), event)),
                2 => {
                    let next = self
                        .adaptive
                        .as_mut()
                        .and_then(signals::AdaptiveReportCursor::next);
                    if next.is_none() {
                        self.adaptive = None;
                    }
                    next.map(|event| (ScheduledReport::Adaptive, event))
                }
                3 if reported_losses < runtime.local_worker_losses() => {
                    Some((ScheduledReport::WorkerLoss, WorkerCreditEvent::WorkerLost))
                }
                4 => self
                    .heartbeat
                    .take()
                    .map(|event| (ScheduledReport::Heartbeat, event)),
                _ => None,
            };
            if let Some((key, event)) = next {
                self.next_class = (class + 1) % 5;
                self.driver.start(key, source.clone(), event)?;
                break;
            }
        }
        Ok(())
    }

    fn is_empty(&self) -> bool {
        !self.driver.is_pending()
            && self.controls.is_empty()
            && self.adaptive.is_none()
            && self.heartbeat.is_none()
    }
}

/// Free-running group liveness period, independent of credit traffic.
///
/// Matches the Python component-service heartbeat's five-second cadence. A
/// healthy idle group must keep its registration even when a low-rate phase
/// leaves it without credits for longer than the controller's silence timeout.
pub const DEFAULT_HEARTBEAT_INTERVAL_NS: i64 = 5_000_000_000;

/// Floor for an environment-derived heartbeat period, so a deliberately tiny
/// liveness timeout cannot turn the lane into a heartbeat flood.
const MIN_HEARTBEAT_INTERVAL_NS: i64 = 100_000_000;

/// The liveness period this worker-group process should use.
///
/// A worker group is launched as a child of the controller and inherits its
/// environment, so the controller's own
/// `AIPERF_DISTRIBUTED_CREDIT_LIVENESS_TIMEOUT_SECS` — the single knob that
/// sets how long silence is tolerated — is normally visible here, and the
/// period is sized as a quarter of it (four chances to be heard inside one
/// timeout), never longer than [`DEFAULT_HEARTBEAT_INTERVAL_NS`] and never
/// shorter than `MIN_HEARTBEAT_INTERVAL_NS`.
///
/// A launcher that does not propagate the environment simply gets the default,
/// which is correct for the shipped 600 s timeout. `0` means the controller
/// installs no liveness policy at all, so there is no consumer for the signal
/// and the tick is switched off.
#[must_use]
pub fn heartbeat_interval_ns_from_env() -> i64 {
    let Some(secs) = std::env::var("AIPERF_DISTRIBUTED_CREDIT_LIVENESS_TIMEOUT_SECS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
    else {
        return DEFAULT_HEARTBEAT_INTERVAL_NS;
    };
    if secs == 0 {
        return 0;
    }
    // The `min` bounds this well inside `i64` before the cast.
    let quarter =
        (secs.saturating_mul(1_000_000_000) / 4).min(DEFAULT_HEARTBEAT_INTERVAL_NS as u64);
    (quarter as i64).max(MIN_HEARTBEAT_INTERVAL_NS)
}

/// Release worker-local walker and identity state for a conversation that has
/// ended. The controller owns admission; the worker still owns this state.
///
/// A conversation ends on truncation, on its final turn, or on a non-final turn
/// whose continuation will not run. Retiring only the truncation case left every
/// ordinarily completed session in the source's identity map, so memory grew
/// with finished sessions instead of live concurrency.
fn retire_ended_conversation(
    conversations: &Rc<RefCell<Box<dyn ConversationSource>>>,
    session: &str,
) {
    conversations.borrow().retire_conversation_identity(session);
}

impl ControllerCreditWorkload {
    /// Build the driver over one credit lane and this group's conversation
    /// source, for the phase at `phase_index`.
    ///
    /// `conversations` must address absolute corpus positions over the **whole**
    /// corpus: the controller names absolute conversation indices, and a source
    /// filtered to a residue class cannot honour the ones outside it. For
    /// `NativeDatasetConversationSource` that is the identity partition
    /// (`worker_group 0 of 1`) plus `position_addressed` — stride 1 from offset
    /// 0 — because its position addressing is derived from an ownership stride
    /// and a `None` partition degrades to its own draw cursor.
    pub fn new(
        source: Rc<dyn CreditWorkSource>,
        conversations: Box<dyn ConversationSource>,
        ordinals: Rc<ControllerOrdinalLedger>,
        clock: Rc<dyn Clock>,
        phase_index: u32,
    ) -> Result<Self> {
        if !conversations.is_position_addressed() {
            return Err(anyhow!(
                "controller-owned routing needs a position-addressed conversation source: the \
                 controller names absolute conversation indices this source cannot address"
            ));
        }
        // Pair this group's monotonic timeline with the wall clock once, so a
        // controller-stamped issue instant can be compared with this group's
        // own reading. A virtual clock has no wall clock and a real one may
        // fail to calibrate; either leaves the anchor absent and the correction
        // off, which is the honest state rather than a guessed pairing — but a
        // real clock that failed is worth a diagnostic, because the exported
        // stamp then silently reverts to the pre-correction drifted value.
        let utc_anchor = match clock.capture_utc_anchor(None, 1_000_000_000) {
            Ok(anchor) => Some(anchor),
            Err(error) => {
                if !clock.is_virtual() {
                    tracing::warn!(
                        component = "credit_work",
                        "cross-host clock-offset correction disabled: this worker group \
                         could not anchor its clock to UTC ({error}); exported \
                         credit_issued_ns will be the local admission tick"
                    );
                }
                None
            }
        };
        // One tuning value for both halves: the probe's round-trip plausibility
        // bound is the tracker's own `max_rtt_ns`, so binding it once keeps that
        // single-owner claim literal rather than depending on two call sites
        // agreeing by both hardcoding the default.
        let offset_config = ClockOffsetConfig::default();
        Ok(Self {
            source,
            conversations: Rc::new(RefCell::new(conversations)),
            ordinals,
            utc_anchor,
            clock_offset: RefCell::new(ClockOffsetTracker::new(offset_config)),
            // The probe exists only where the correction can: no anchor means no
            // cross-host estimate to refine, so no probe frame is ever sent.
            //
            // Its sequence range is disjoint per phase. This workload is built
            // fresh for each phase while the credit lane lives for the whole run,
            // so a reply delayed past its timeout *and* past a phase boundary
            // would otherwise be free to collide with the next phase's first
            // sequence and be credited to it. Phase `n` owns
            // `[n << 32, (n + 1) << 32)`, which no realistic number of probes
            // inside one phase can exhaust.
            baseline_probe: utc_anchor.map(|_| {
                RefCell::new(BaselineRttProbe::new_starting_at(
                    offset_config,
                    ClockProbeConfig::default(),
                    u64::from(phase_index) << 32,
                ))
            }),
            clock,
            state: Rc::new(ConsumerState::new()),
            outcome: RefCell::new(CreditConsumerOutcome::default()),
            stopped: Cell::new(None),
            dispatchability_withdrawn: Cell::new(false),
            phase_index,
            heartbeat_interval_ns: heartbeat_interval_ns_from_env(),
            reported_worker_losses: Cell::new(0),
            adaptive: None,
            agentic: None,
        })
    }

    /// Record one credit's cross-host offset sample and return the instant to
    /// export as `credit_issued_ns`.
    ///
    /// `dispatched_utc_ns` is the controller's routing instant on its own wall
    /// clock. Paired with this group's wall-clock reading it yields one
    /// `worker_receive − controller_issue` sample, whose min-filtered estimate
    /// converts the controller instant into this group's timeline:
    /// `worker_time = controller_time + correction`.
    ///
    /// The correction is applied from the first admitted sample instead of
    /// waiting for [`ClockOffsetTracker::is_calibrated`]: the min filter is
    /// monotone, so an early sample is an upper bound on the skew rather than a
    /// wrong one, and the clamp below bounds its error to this credit's own
    /// receipt. The credit-lane round-trip probe feeds
    /// [`ClockOffsetTracker::apply_baseline_rtt`] when a round completes, so
    /// `correction_ns` also removes the measured one-way transit instead of
    /// keeping the raw min-filtered offset.
    ///
    /// `None` whenever the correction cannot honestly be applied: no controller
    /// UTC instant on the wire, no anchor on this side, or no sample admitted
    /// yet. The caller then exports the local issue stamp exactly as before.
    fn admit_override_ns(&self, dispatched_utc_ns: Option<i64>) -> Option<i64> {
        let controller_utc_ns = dispatched_utc_ns?;
        let anchor = self.utc_anchor?;
        let received_monotonic_ns = self.clock.now_ns();
        let received_utc_ns = anchor.utc_ns_at(received_monotonic_ns).ok()?;
        let correction_ns = {
            let mut tracker = self.clock_offset.borrow_mut();
            tracker.observe(controller_utc_ns, received_utc_ns);
            tracker.correction_ns()?
        };
        let corrected =
            controller_instant_in_member_frame(anchor, controller_utc_ns, correction_ns)?;
        // A sample rejected as a low outlier leaves the previous window minimum
        // in place, and that minimum can exceed this credit's own
        // `recv − ctrl`. The corrected instant would then land after the
        // worker's actual receipt, which cannot be true: the controller issued
        // the credit before this group received it. The low-outlier gate assumes
        // a low sample means a broken clock, but every sample on this lane
        // carries lane dequeue and backlog time, so a low sample is the most
        // accurate one — clamp to the receipt rather than trusting the stale
        // correction.
        Some(corrected.min(received_monotonic_ns))
    }

    /// The instant the round-trip probe must be woken at, if any.
    ///
    /// `None` when this group runs no probe (no UTC anchor) or when the probe has
    /// nothing scheduled, which is what a disabled re-measurement interval
    /// produces after the first round.
    fn probe_deadline_ns(&self) -> Option<i64> {
        self.baseline_probe.as_ref()?.borrow().deadline_ns()
    }

    /// Apply one probe step, queueing the frame it wants sent.
    ///
    /// A completed round is applied to the tracker here rather than per probe:
    /// applying a partial minimum mid-round would let one slow probe under load
    /// step every exported timestamp for the rest of the round.
    fn drive_probe(&self, step: ProbeStep, reports: &mut ScheduledReports) {
        match step {
            ProbeStep::Send {
                sequence,
                sent_at_ns,
            } => reports.controls.push_back(WorkerCreditEvent::TimePing {
                sequence,
                sent_at_ns,
            }),
            ProbeStep::RoundComplete(rtts) => {
                let outcome = self.clock_offset.borrow_mut().apply_baseline_rtt(&rtts);
                let tracker = self.clock_offset.borrow();
                match outcome {
                    aiperf_core::clock::offset::BaselineRttOutcome::Measured => {
                        tracing::info!(
                            component = "credit_work",
                            probes = rtts.len(),
                            baseline_rtt_ns = tracker.baseline_rtt_ns(),
                            estimated_one_way_ns = tracker.estimated_one_way_ns(),
                            "measured a credit-lane baseline round trip; the exported \
                             credit_issued_ns now subtracts the estimated one-way transit"
                        );
                    }
                    aiperf_core::clock::offset::BaselineRttOutcome::NoSample => {
                        tracing::debug!(
                            component = "credit_work",
                            probes = rtts.len(),
                            "no plausible round trip in this probe round; the previous \
                             baseline stands"
                        );
                    }
                }
            }
            ProbeStep::RoundEmpty => tracing::warn!(
                component = "credit_work",
                "every round-trip probe in this round timed out or was implausible; the \
                 previous baseline stands, and without one the exported credit_issued_ns \
                 keeps the raw min-filtered offset"
            ),
            ProbeStep::Idle => {}
        }
    }

    /// Execute controller-scheduled agentic replay nodes on this phase, and
    /// only those: a scheduled credit is refused, as every non-agentic phase
    /// refuses an agentic node.
    #[must_use]
    pub fn with_agentic_replay(mut self, mode: agentic::AgenticCreditMode) -> Self {
        self.agentic = Some(mode);
        self
    }

    /// Report this phase's adaptive assessment windows to the controller.
    ///
    /// Only a phase that authors `adaptive_scale` calls this; without it the
    /// driver never opens a window, never arms the reporting deadline, and its
    /// lane carries exactly the traffic it carried before.
    #[must_use]
    pub fn with_adaptive_window(mut self, feed: AdaptiveWindowFeed) -> Self {
        self.adaptive = Some(feed);
        self
    }

    /// Override the periodic liveness interval, for a caller whose controller runs a
    /// tighter liveness timeout than the shipped default.
    ///
    /// A non-positive interval disables the periodic tick entirely, leaving
    /// liveness to the credit lifecycle events alone.
    #[must_use]
    pub fn with_heartbeat_interval_ns(mut self, interval_ns: i64) -> Self {
        self.heartbeat_interval_ns = interval_ns;
        self
    }

    /// What this driver executed. Meaningful after [`Workload::execute`] returns.
    #[must_use]
    pub fn outcome(&self) -> CreditConsumerOutcome {
        self.outcome.borrow().clone()
    }

    /// Why the loop ended, or `None` if it has not.
    #[must_use]
    pub fn stop_reason(&self) -> Option<CreditConsumerStop> {
        self.stopped.get()
    }

    fn validate_credit_phase(
        &self,
        credit: &ControllerCredit,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<()> {
        anyhow::ensure!(
            credit.execution_phase == self.phase_index,
            "controller credit execution phase {} does not match active phase {}",
            credit.execution_phase,
            self.phase_index
        );
        let profiling = phase == aiperf_core::model::exchange::credit::CreditPhase::Profiling;
        anyhow::ensure!(
            credit.profiling == profiling,
            "controller credit profiling role {} does not match active phase role {}",
            credit.profiling,
            profiling
        );
        Ok(())
    }

    /// Materialize the turn a credit names, or explain why it cannot be.
    fn turn_for(
        &self,
        credit: &ControllerCredit,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend> {
        self.validate_credit_phase(credit, phase)?;
        // A graph loop lane instance is one whole graph trace; a scheduled
        // phase would run some other request under its identity.
        if let Some(instance) = &credit.graph_loop {
            anyhow::bail!(
                "a scheduled credit workload cannot execute the graph loop lane {} instance",
                instance.lane
            );
        }
        match (self.agentic, credit.agentic.as_deref()) {
            (Some(mode), Some(identity)) => {
                // Trusted, debug-only test opt-in: skew the expected body
                // digest so this worker group refuses every node exactly as it
                // would on a real tokenizer or corpus mismatch. It drives the
                // end-to-end proof that the refusal cause becomes the run's
                // failure; never a runtime policy, absent from release builds.
                #[cfg(debug_assertions)]
                if std::env::var_os("AIPERF_TEST_AGENTIC_NODE_DIGEST_SKEW").is_some() {
                    tracing::warn!("trusted test agentic node digest skew applied");
                    let mut skewed = identity.clone();
                    skewed.body_digest[0] ^= 0xff;
                    return agentic::rebuild_agentic_turn(
                        self.conversations.borrow().as_ref(),
                        &skewed,
                        mode,
                        phase,
                        self.phase_index,
                    );
                }
                return agentic::rebuild_agentic_turn(
                    self.conversations.borrow().as_ref(),
                    identity,
                    mode,
                    phase,
                    self.phase_index,
                );
            }
            (Some(_), None) => {
                return Err(anyhow!(
                    "this agentic replay phase executes only agentic node credits; refusing a \
                     scheduled credit for conversation_index {}",
                    credit.conversation_index
                ));
            }
            (None, Some(identity)) => {
                return Err(anyhow!(
                    "this phase does not execute agentic replay; refusing the agentic node credit \
                     for template {} turn {}",
                    identity.template_id,
                    identity.turn_index
                ));
            }
            (None, None) => {}
        }
        if credit.turn_index == 0 {
            // `conversation_index` arrives over the controller wire: the
            // controller's own sampler drew it, and this group resolves it as
            // a plain sampleable position. Refuse an index past this worker
            // group's own resolved corpus size rather than trust a corrupted
            // or hostile value.
            let capacity = self.conversations.borrow().conversations().len() as u64;
            anyhow::ensure!(
                credit.conversation_index < capacity,
                "controller credit named conversation_index {} past this worker group's \
                 resolved corpus capacity of {capacity}",
                credit.conversation_index
            );
            let session = self.conversations.borrow_mut().next_at_position(
                credit.conversation_index,
                Some(credit.x_correlation_id.as_str().to_owned()),
                credit.dispatch_ordinal,
            )?;
            let mut turn = session.build_first_turn(
                None,
                aiperf_core::dispatch::turn::TurnBuildOptions {
                    phase,
                    cache_bust: aiperf_core::dispatch::turn::CacheBustBinding::Resolved(
                        credit.cache_bust.as_ref(),
                    ),
                    ..Default::default()
                },
            )?;
            turn.cache_bust = credit.cache_bust.clone();
            return Ok(turn);
        }
        // A continuation's prompt splices the live model reply, so it exists
        // only where the previous turn ran. The controller's sticky router
        // guarantees that is this group; a miss means the binding and the
        // execution disagree, which is a fault, not a slow path.
        let mut turn = self
            .state
            .parked
            .borrow_mut()
            .remove(credit.x_correlation_id.as_str())
            .ok_or_else(|| {
                anyhow!(
                    "no parked continuation for session {} turn {}: this worker group never ran \
                     its predecessor",
                    credit.x_correlation_id.as_str(),
                    credit.turn_index
                )
            })?;
        if turn.credit_phase != phase || turn.cache_bust != credit.cache_bust {
            let backend = Rc::clone(&turn.session.backend);
            backend.reformat_current_turn(
                &mut turn,
                aiperf_core::dispatch::turn::TurnBuildOptions {
                    phase,
                    cache_bust: aiperf_core::dispatch::turn::CacheBustBinding::Resolved(
                        credit.cache_bust.as_ref(),
                    ),
                    ..Default::default()
                },
            )?;
        }
        turn.cache_bust = credit.cache_bust.clone();
        Ok(turn)
    }

    /// Issue one credit as a real turn, wiring its lifecycle back to the lane.
    ///
    /// Returns `true` when the turn was admitted. A refused turn retains its
    /// terminal signal for the command driver's lossless submission path.
    async fn execute_credit(
        &self,
        runtime: &Rc<ScheduledRuntime>,
        credit: ControllerCredit,
    ) -> Result<bool> {
        // A mismatched phase is a control-lane fault, not a failed request to
        // materialize. Fail before enrollment or dataset/cursor mutation.
        self.validate_credit_phase(&credit, runtime.credit_phase())?;
        anyhow::ensure!(
            !self.state.in_flight.borrow().contains(credit.credit),
            "controller reused an unsettled credit identity"
        );
        // One offset sample per credit, taken as early as this driver can see
        // it — before any request work, so the sample is not inflated by
        // payload-build latency. It still follows the lane's dequeue; the min
        // filter bounds that residue in the same direction as transit. The
        // resulting override names the controller's issue tick in this group's
        // timeline for the exported admit stamp; nothing else in this function
        // reads it.
        let admit_override_ns = self.admit_override_ns(credit.dispatched_utc_ns);
        let turn = match self.turn_for(&credit, runtime.credit_phase()) {
            Ok(turn) => turn,
            // An agentic node this worker group cannot rebuild exactly is a
            // run-integrity fault, not a lost request. Report the cause to the
            // controller, which fails the whole run with it, and settle the
            // node Failed; never let the run complete with it silently missing.
            Err(error) if credit.agentic.is_some() || self.agentic.is_some() => {
                tracing::error!(
                    component = "credit_work",
                    credit = credit.credit.0,
                    "refusing a controller-routed agentic replay node: {error:#}"
                );
                self.state.rejected.set(self.state.rejected.get() + 1);
                self.state
                    .refusals
                    .borrow_mut()
                    .push_back(WorkerCreditEvent::NodeRefused {
                        credit: credit.credit,
                        reason: agentic::bounded_refusal_reason(&format!("{error:#}")),
                    });
                self.state
                    .in_flight
                    .borrow_mut()
                    .terminal(credit.credit, CreditReturnKind::Failed);
                self.state.signal_ready.notify_one();
                return Ok(false);
            }
            Err(error) => {
                tracing::warn!(
                    component = "credit_work",
                    credit = credit.credit.0,
                    session = credit.x_correlation_id.as_str(),
                    turn_index = credit.turn_index,
                    "refusing a controller credit this worker group cannot materialize: {error:#}"
                );
                self.state.rejected.set(self.state.rejected.get() + 1);
                self.state
                    .in_flight
                    .borrow_mut()
                    .terminal(credit.credit, CreditReturnKind::Failed);
                self.state.signal_ready.notify_one();
                return Ok(false);
            }
        };

        let credit_id = credit.credit;
        let session = credit.x_correlation_id.as_str().to_owned();
        // Every credit carries its own teardown latch: on either placement the
        // token rides with the turn to whoever owns the request (the awaited
        // dispatch task, or the worker a routed credit landed on), so a
        // `Cancel` naming a subset tears down exactly those requests.
        let cancellation = Rc::new(CreditCancellation::new());
        self.state.in_flight.borrow_mut().insert(
            credit_id,
            InFlightCredit {
                session: session.clone(),
                cancellation: cancellation.clone(),
            },
        )?;

        let first_token_state = self.state.clone();
        let first_token_clock = self.clock.clone();
        let conversations = self.conversations.clone();
        // The completion closure moves both; keep a handle for the
        // issuance-refusal path, which also ends the conversation.
        let refusal_conversations = conversations.clone();
        let refusal_session = session.clone();
        let state = self.state.clone();
        let credit_phase = runtime.credit_phase();
        let runtime_for_completion = runtime.clone();
        // An agentic node is self-contained: the controller's driver names the
        // next node explicitly, so nothing is parked for a continuation.
        let parks_continuation = credit.agentic.is_none();

        // The ordinal is recorded before issuance because `RunCapture::begin`
        // runs synchronously inside `issue_turn`; see `ControllerOrdinalLedger`.
        self.ordinals.push(
            self.phase_index,
            credit.dispatch_ordinal,
            credit.phase_credit_index,
        );
        let issued = runtime.issue_turn_with_hooks_and_cancellation_and_admit(
            turn,
            self.clock.now_ns(),
            None,
            Box::new(move |_ttft_ns| {
                first_token_state
                    .in_flight
                    .borrow_mut()
                    .first_token(credit_id, Tick(first_token_clock.now_ns().max(0) as u64));
                first_token_state.signal_ready.notify_one();
            }),
            Box::new(move |issued_credit, outcome| {
                Box::pin(async move {
                    let kind = match outcome.terminal {
                        ReplayTerminalStatus::Completed => CreditReturnKind::Normal,
                        ReplayTerminalStatus::Canceled => CreditReturnKind::Cancelled,
                        ReplayTerminalStatus::Failed | ReplayTerminalStatus::Rejected => {
                            CreditReturnKind::Failed
                        }
                    };
                    let context_overflow = outcome.is_context_overflow();
                    let completion_error = match outcome.completion_error {
                        aiperf_core::model::exchange::measure::observe::CompletionError::Unknown => {
                            crate::routing::events::CompletionEvidence::Unknown
                        }
                        aiperf_core::model::exchange::measure::observe::CompletionError::Absent => {
                            crate::routing::events::CompletionEvidence::Absent
                        }
                        aiperf_core::model::exchange::measure::observe::CompletionError::Present => {
                            crate::routing::events::CompletionEvidence::Present
                        }
                    };
                    let end_conversation_on_truncation =
                        crate::multiturn::ends_conversation_on_truncation(
                            conversations.borrow().end_conversation_on_truncation(),
                            issued_credit,
                            outcome,
                        );
                    // Park the continuation for every terminal short of one that
                    // ends the conversation. A failed, cancelled, or rejected
                    // turn has no model reply to splice, but the session still
                    // continues: `next_turn_by_id` materializes the next turn
                    // from the authored dataset content alone, and every Python
                    // strategy accepts the next turn after a non-normal return
                    // (fixed schedule and request rate ignore the error outright,
                    // user-centric rate does the same). Only a truncation-ended
                    // conversation has nothing left to continue.
                    let mut continuation_parked = false;
                    if parks_continuation
                        && !issued_credit.is_final_turn()
                        && !end_conversation_on_truncation
                    {
                        let capture = conversations
                            .borrow()
                            .prepare_reply_capture(issued_credit, outcome.to_turn_response());
                        match capture.await.and_then(|response| {
                            conversations.borrow().next_turn_by_id(
                                issued_credit,
                                response,
                                aiperf_core::dispatch::turn::TurnBuildOptions {
                                    phase: credit_phase,
                                    ..Default::default()
                                },
                            )
                        }) {
                            Ok(Some(next)) => {
                                state.parked.borrow_mut().insert(session.clone(), next);
                                continuation_parked = true;
                            }
                            Ok(None) => {}
                            Err(error) => tracing::warn!(
                                component = "credit_work",
                                session = %session,
                                "continuation materialization failed: {error:#}"
                            ),
                        }
                    }
                    if end_conversation_on_truncation
                        || issued_credit.is_final_turn()
                        || !continuation_parked
                    {
                        retire_ended_conversation(&conversations, &session);
                    }
                    if end_conversation_on_truncation {
                        runtime_for_completion.close_session(&session);
                    }
                    state.in_flight.borrow_mut().terminal_with_detail(
                        credit_id,
                        kind,
                        crate::routing::events::ReturnDetail {
                            context_overflow,
                            completion_error,
                            end_conversation_on_truncation,
                        },
                    );
                    state.signal_ready.notify_one();
                })
            }),
            Some(cancellation.token()),
            admit_override_ns,
        );

        if !issued {
            // Refused before `begin`, so the ordinal it claimed must come back
            // out or every later turn's ordinal shifts.
            self.ordinals.rollback();
            // No continuation can run for a turn that was never issued, so the
            // conversation's worker-local state is dead here.
            retire_ended_conversation(&refusal_conversations, &refusal_session);
            self.state.rejected.set(self.state.rejected.get() + 1);
            self.state
                .in_flight
                .borrow_mut()
                .terminal(credit_id, CreditReturnKind::Failed);
            self.state.signal_ready.notify_one();
            return Ok(false);
        }
        self.state.executed.set(self.state.executed.get() + 1);
        Ok(true)
    }
}

#[async_trait(?Send)]
impl Workload for ControllerCreditWorkload {
    fn name(&self) -> &'static str {
        "controller_credit"
    }

    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> Result<()> {
        // The placement's lost-worker count is monotonic for the whole run, not
        // per phase, but a `ControllerCreditWorkload` is built fresh per phase.
        // Baseline against whatever the placement had already lost before this
        // phase started, so a loss reported by an earlier phase's workload is
        // never reported again here.
        self.reported_worker_losses
            .set(runtime.local_worker_losses());

        // A transport failure must NOT skip the drain below. Propagating it
        // straight out would leave the controller believing this group is still
        // dispatchable while the requests it already issued are abandoned
        // mid-flight — the controller's liveness sweep would eventually reclaim
        // the group, but the local requests would have been dropped rather than
        // finished, and their records lost. So the failure is captured, the
        // group leaves the dispatchable set and drains exactly as it would on a
        // clean stop, and only then does the error propagate.
        let outcome = self.drain_lane(&runtime).await;
        let (stop, failure) = match outcome {
            Ok(stop) => (stop, None),
            Err(error) => (CreditConsumerStop::TransportFailed, Some(error)),
        };

        // Error returns bypass the orderly report queue. Announce withdrawal
        // directly unless the queued withdrawal already reached the controller;
        // the original lane error remains the phase's real failure cause.
        if let Some(error) = failure.as_ref()
            && !self.dispatchability_withdrawn.get()
        {
            match self
                .source
                .report(WorkerCreditEvent::Dispatchable(false))
                .await
            {
                Ok(()) => self.dispatchability_withdrawn.set(true),
                Err(withdrawal_error) => tracing::warn!(
                    component = "credit_work",
                    error = %format_args!("{error:#}"),
                    withdrawal_error = %format_args!("{withdrawal_error:#}"),
                    "credit lane failed and its dispatchability withdrawal could not be reported"
                ),
            }
        }

        // Local cleanup still completes after a lane failure. The failed phase
        // remains an error rather than fabricated parity.
        runtime.scheduler().wait_idle().await;

        self.stopped.set(Some(stop));
        *self.outcome.borrow_mut() = CreditConsumerOutcome {
            executed: self.state.executed.get(),
            rejected: self.state.rejected.get(),
            cancelled: self.state.cancelled.get(),
        };
        match failure {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

impl ControllerCreditWorkload {
    /// Tear down the in-flight requests a [`ControllerWorkCommand::Cancel`]
    /// names.
    ///
    /// No terminal is reported from here. A genuinely torn-down request still
    /// settles through the *same* completion hook every other credit uses, with
    /// [`ReplayTerminalStatus::Canceled`], which
    /// [`Self::execute_credit`] already maps to
    /// [`CreditReturnKind::Cancelled`] — so the controller sees exactly one
    /// return per credit and this path adds no second terminal producer to race
    /// the real one.
    ///
    /// # Exact on every placement
    ///
    /// Each credit carries its own [`CreditCancellation`], and the turn's token
    /// travels with it — into the awaited dispatch task on the ordinary path,
    /// and with the routed credit to the worker that owns it under credit
    /// dispatch — so only the named credits are torn down and every other
    /// in-flight request is untouched. Phase-wide cancellation
    /// (`ScheduledRuntime::cancel_outstanding_credits`) stays reserved for a
    /// phase's grace escalation, and the transport-wide latch for run-wide
    /// teardown.
    fn apply_cancel(&self, credits: &[CreditId]) {
        let named: std::collections::BTreeSet<CreditId> = credits.iter().copied().collect();
        let (targets, uncovered): (Vec<CreditId>, Vec<CreditId>) = {
            let in_flight = self.state.in_flight.borrow();
            let targets = in_flight
                .active_keys()
                .copied()
                .filter(|credit| named.is_empty() || named.contains(credit))
                .collect();
            let uncovered = in_flight
                .active_keys()
                .copied()
                .filter(|credit| !named.is_empty() && !named.contains(credit))
                .collect();
            (targets, uncovered)
        };

        if targets.is_empty() {
            tracing::debug!(
                component = "credit_work",
                named = credits.len(),
                "cancel named no credit this worker group currently holds"
            );
            return;
        }

        let in_flight = self.state.in_flight.borrow();
        let mut fired = 0usize;
        for credit in &targets {
            if let Some(entry) = in_flight.get(credit) {
                entry.cancellation.cancel();
                fired += 1;
                tracing::debug!(
                    component = "credit_work",
                    credit = credit.0,
                    session = %entry.session,
                    "cancelling an in-flight request the controller named"
                );
            }
        }
        tracing::info!(
            component = "credit_work",
            cancelled = fired,
            still_running = uncovered.len(),
            "tearing down the in-flight requests this cancel named; each still returns a \
             cancelled terminal"
        );
    }

    /// Compare monotonic physical-worker loss counts without retaining events
    /// or spawning reporters. Each successful driver submission advances the
    /// reported count once; full capacity keeps that obligation pending.
    fn has_unreported_worker_losses(&self, runtime: &Rc<ScheduledRuntime>) -> bool {
        self.reported_worker_losses.get() < runtime.local_worker_losses()
    }

    /// Prove group liveness even with no credit in flight.
    ///
    /// An idle group repeats its dispatchability announcement rather than
    /// inventing a credit identity. The router refreshes group liveness on
    /// both forms. One retained report bounds traffic independently of concurrency.
    /// A failed send is non-terminal: the next tick retries the liveness proof.
    fn retain_heartbeat(&self, reports: &mut ScheduledReports) {
        reports.heartbeat = Some(self.state.in_flight.borrow().keys().next().copied().map_or(
            WorkerCreditEvent::Dispatchable(true),
            WorkerCreditEvent::Heartbeat,
        ));
    }

    /// Retain one closed adaptive window for the single report driver.
    ///
    /// Split across as many frames as it takes to keep each one inside
    /// [`ADAPTIVE_WINDOW_REPORT_CHUNK`]. The split is not a sampling decision:
    /// every sample travels, the counts are carried once on the first chunk,
    /// and every chunk repeats the same window boundary, so the controller's
    /// fold reconstructs the window exactly. A window can exceed the chunk even
    /// though the sampler wakes the loop at it, because completions keep
    /// landing between that wake-up and the loop actually reaching this call.
    ///
    /// Unlike a liveness heartbeat, assessment samples cannot be discarded.
    /// A failed submission fails the phase rather than silently losing a window.
    fn retain_adaptive_window(&self, reports: &mut ScheduledReports) {
        if reports.adaptive.is_none()
            && let Some(feed) = &self.adaptive
        {
            reports.adaptive = Some(signals::AdaptiveReportCursor::new(
                self.phase_index,
                feed.take(self.clock.now_ns()),
            ));
        }
    }

    /// Apply commands until this phase ends, the lane closes, or the lane
    /// fails.
    ///
    /// The liveness tick uses an absolute injected-clock deadline: neither
    /// inbound commands nor outgoing reports postpone it. Idle groups prove
    /// liveness on the same cadence as busy groups.
    async fn drain_lane(&self, runtime: &Rc<ScheduledRuntime>) -> Result<CreditConsumerStop> {
        self.source.enter_phase(self.phase_index)?;
        enum Input {
            Command(Option<ControllerWorkCommand>),
            Submitted(ScheduledReport, Result<()>),
            Heartbeat,
            Window,
            Probe,
        }
        let mut reports = ScheduledReports::default();
        if self.phase_index == 0 {
            reports.controls.push_back(WorkerCreditEvent::Connected {
                worker_slots: self.source.worker_slots(),
            });
        }
        // The pin launches its probe fire-and-forget alongside the readiness
        // handshake, deliberately off the readiness path. Natively the first
        // ping is queued ahead of the dispatchability announcement instead:
        // the queue is ordered and non-blocking, so this costs the handshake
        // nothing while still measuring the lane before credits are on it.
        if let Some(probe) = &self.baseline_probe {
            let step = probe.borrow_mut().start(self.clock.now_ns());
            self.drive_probe(step, &mut reports);
        }
        reports
            .controls
            .push_back(WorkerCreditEvent::Dispatchable(true));
        let mut report_turn = true;
        let mut stop = None;
        let mut leaving = false;
        let mut final_window_taken = false;
        let mut next_heartbeat_ns = self
            .clock
            .now_ns()
            .saturating_add(self.heartbeat_interval_ns);
        loop {
            if stop.is_some() && !leaving {
                reports
                    .controls
                    .push_back(WorkerCreditEvent::Dispatchable(false));
                reports.heartbeat = None;
                leaving = true;
            }
            reports.start_next(
                &self.source,
                &self.state,
                runtime,
                self.reported_worker_losses.get(),
            )?;
            if stop.is_some()
                && self.state.in_flight.borrow().is_empty()
                && reports.is_empty()
                && !self.has_unreported_worker_losses(runtime)
            {
                if !final_window_taken {
                    self.retain_adaptive_window(&mut reports);
                    final_window_taken = true;
                    continue;
                }
                if let Some(reason) = stop {
                    return Ok(reason);
                }
            }
            // Once no work remains at a phase boundary, leave the next phase's
            // commands in the lane while final reports finish submitting.
            let receive_enabled = stop.is_none() || !self.state.in_flight.borrow().is_empty();
            let window_enabled = stop.is_none() && reports.adaptive.is_none();
            let report = async {
                let (key, result) = std::future::poll_fn(|cx| reports.driver.poll(cx)).await;
                Ok::<Input, anyhow::Error>(Input::Submitted(key, result))
            };
            let receive = async {
                if receive_enabled {
                    self.source.recv().await
                } else {
                    std::future::pending::<Result<Option<ControllerWorkCommand>>>().await
                }
            };
            let next = async {
                if report_turn {
                    tokio::select! {
                        biased;
                        submitted = report => submitted,
                        command = receive => command.map(Input::Command),
                    }
                } else {
                    tokio::select! {
                        biased;
                        command = receive => command.map(Input::Command),
                        submitted = report => submitted,
                    }
                }
            };
            // Absolute deadlines survive every command/report iteration.
            // A delayed tick coalesces rather than creating a catch-up burst.
            let heartbeat = async {
                if self.heartbeat_interval_ns > 0 && stop.is_none() {
                    self.clock
                        .clone()
                        .sleep(next_heartbeat_ns.saturating_sub(self.clock.now_ns()).max(0))
                        .await;
                } else {
                    std::future::pending::<()>().await;
                }
            };
            let window_due = async {
                match &self.adaptive {
                    Some(feed) if window_enabled => feed.wait_until_due(&self.clock).await,
                    _ => std::future::pending::<()>().await,
                }
            };
            // Absolute, like the heartbeat: a probe's timeout and the next
            // round's start are both deadlines on the injected clock, so neither
            // inbound commands nor outgoing reports postpone them.
            let probe_due = async {
                match self.probe_deadline_ns() {
                    Some(at) if stop.is_none() => {
                        self.clock
                            .clone()
                            .sleep(at.saturating_sub(self.clock.now_ns()).max(0))
                            .await;
                    }
                    _ => std::future::pending::<()>().await,
                }
            };
            let input = tokio::select! {
                biased;
                () = heartbeat => Input::Heartbeat,
                () = window_due => Input::Window,
                () = probe_due => Input::Probe,
                input = next => input?,
                () = self.state.signal_ready.notified() => continue,
            };
            let command = match input {
                Input::Submitted(key, result) => {
                    if matches!(key, ScheduledReport::Heartbeat) {
                        if let Err(error) = result {
                            tracing::debug!(
                                component = "credit_work",
                                error = %format_args!("{error:#}"),
                                "heartbeat report failed"
                            );
                        }
                    } else {
                        result?;
                        if matches!(key, ScheduledReport::DispatchabilityWithdrawal) {
                            self.dispatchability_withdrawn.set(true);
                        }
                        match key {
                            ScheduledReport::Credit(key) => {
                                self.state.in_flight.borrow_mut().submitted(key)?
                            }
                            ScheduledReport::WorkerLoss => self
                                .reported_worker_losses
                                .set(self.reported_worker_losses.get().saturating_add(1)),
                            _ => {}
                        }
                    }
                    report_turn = false;
                    continue;
                }
                Input::Heartbeat => {
                    self.retain_heartbeat(&mut reports);
                    next_heartbeat_ns = self
                        .clock
                        .now_ns()
                        .saturating_add(self.heartbeat_interval_ns);
                    continue;
                }
                Input::Window => {
                    self.retain_adaptive_window(&mut reports);
                    continue;
                }
                Input::Probe => {
                    if let Some(probe) = &self.baseline_probe {
                        let step = probe.borrow_mut().on_deadline(self.clock.now_ns());
                        self.drive_probe(step, &mut reports);
                    }
                    continue;
                }
                Input::Command(command) => {
                    report_turn = true;
                    command
                }
            };
            match command {
                None => {
                    anyhow::ensure!(
                        self.state.in_flight.borrow().is_empty(),
                        "credit lane closed with retained unsettled signals"
                    );
                    stop = Some(CreditConsumerStop::LaneClosed);
                }
                Some(ControllerWorkCommand::Shutdown) => {
                    stop = Some(CreditConsumerStop::Shutdown);
                }
                Some(ControllerWorkCommand::PhaseComplete { phase }) => {
                    if phase < self.phase_index {
                        // A boundary for a phase this workload already
                        // succeeded. It cannot be acted on and it is not a
                        // fault: the lane is shared, so a late-built workload
                        // can legitimately observe one.
                        tracing::debug!(
                            component = "credit_work",
                            phase,
                            current = self.phase_index,
                            "ignoring a phase boundary older than this workload's own phase"
                        );
                        continue;
                    }
                    if phase > self.phase_index {
                        // The boundary for this phase was never delivered, so
                        // this workload has been consuming a later phase's
                        // credits. This is a real fault, not a clean stop: the
                        // mis-attributed records are already written, and the
                        // boundary for `phase` is now CONSUMED -- if this
                        // returned `Ok` here, the next phase's workload would
                        // wait forever for a signal that will never arrive
                        // again, turning one lost boundary into a run-wide
                        // hang at the collect deadline with no diagnostic.
                        // Returning `Err` instead routes through `execute`'s
                        // existing drain-then-propagate path (the same one
                        // a transport failure takes), so this fails
                        // the run loudly instead of silently.
                        return Err(anyhow!(
                            "received a phase boundary ahead of this workload's own phase \
                             ({phase} > {current}) -- the boundary for this phase was lost, its \
                             records may include a later phase's credits, and the next phase's \
                             workload would otherwise wait forever for a boundary that was just \
                             consumed",
                            current = self.phase_index,
                        ));
                    }
                    stop = Some(CreditConsumerStop::PhaseComplete);
                }
                Some(ControllerWorkCommand::Ping { at }) => {
                    reports
                        .controls
                        .push_back(WorkerCreditEvent::Pong { ping_at: at });
                }
                Some(ControllerWorkCommand::TimePong {
                    sequence,
                    sent_at_ns: _,
                }) => {
                    // The echoed send instant is the same value this group
                    // recorded when it sent the ping, so the round trip is
                    // measured against that recorded instant — the wire copy is
                    // carried so the reply is self-describing, not because it is
                    // authoritative.
                    if let Some(probe) = &self.baseline_probe {
                        let step = probe.borrow_mut().on_pong(sequence, self.clock.now_ns());
                        self.drive_probe(step, &mut reports);
                    }
                }
                Some(ControllerWorkCommand::AdaptiveSustain { phase }) => {
                    // Scoped to this workload's own phase: the lane is shared
                    // for the run, so a cutoff meant for a phase that is over
                    // must not silently blank the next phase's first window.
                    if phase == self.phase_index
                        && let Some(feed) = &self.adaptive
                    {
                        feed.ignore_records_started_before(self.clock.now_ns());
                    }
                }
                Some(ControllerWorkCommand::Cancel { credits }) => {
                    self.state.cancelled.set(self.state.cancelled.get() + 1);
                    self.apply_cancel(&credits);
                }
                Some(ControllerWorkCommand::Credit(credit)) => {
                    anyhow::ensure!(
                        stop.is_none(),
                        "credit arrived after the phase stop boundary"
                    );
                    self.execute_credit(runtime, *credit).await?;
                    // A refusal goes out ahead of every other control so the
                    // controller fails the run with its cause promptly.
                    while let Some(refusal) = self.state.refusals.borrow_mut().pop_front() {
                        reports.controls.push_front(refusal);
                    }
                }
                Some(
                    ControllerWorkCommand::BeginGraphPhase { .. }
                    | ControllerWorkCommand::FlushGraphWindow { .. }
                    | ControllerWorkCommand::GraphPrefillTarget { .. }
                    | ControllerWorkCommand::FinishGraphLoop { .. },
                ) => {
                    return Err(anyhow!(
                        "a graph directive cannot execute on a scheduled credit workload"
                    ));
                }
            }
        }
    }
}

#[cfg(any(test, feature = "test-util"))]
impl ControllerCreditWorkload {
    /// Query the actual in-flight credit membership.
    pub fn contains_credit_for_probe(&self, credit: CreditId) -> bool {
        self.state.in_flight.borrow().contains(credit)
    }

    /// Query whether the actual in-flight map retains an entry.
    pub fn has_credit_entry_for_probe(&self, credit: CreditId) -> bool {
        self.state.in_flight.borrow().get(&credit).is_some()
    }

    /// Query whether the actual in-flight map is empty.
    pub fn in_flight_is_empty_for_probe(&self) -> bool {
        self.state.in_flight.borrow().is_empty()
    }

    /// Deliver a first-token observation to the actual in-flight owner.
    pub fn first_token_for_probe(&self, credit: CreditId, at: Tick) {
        self.state.in_flight.borrow_mut().first_token(credit, at);
    }

    /// Wake the actual retained-signal consumer.
    pub fn signal_ready_for_probe(&self) {
        self.state.signal_ready.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::clock::ClockAnchorError;
    use aiperf_core::clock::RunOutcome;
    use aiperf_core::clock::SimClock;
    use std::collections::VecDeque;
    use std::future::Future;
    use std::pin::Pin;
    use tokio::sync::Notify;

    const MODEL: &str = "fixture-model";

    /// A virtual clock that additionally reports a fixed UTC pairing.
    ///
    /// `SimClock` has no wall clock, so it refuses to anchor and the correction
    /// can never activate under it. This wrapper keeps its exact virtual
    /// timeline — every `now_ns` reading is the scripted virtual instant — while
    /// answering `capture_utc_anchor` with a fixed pairing, which is what a
    /// real clock does in production.
    struct AnchoredSimClock {
        inner: Rc<SimClock>,
        anchor: UtcMonotonicAnchor,
    }

    impl AnchoredSimClock {
        fn new(utc_ns: i64, monotonic_ns: i64) -> Rc<Self> {
            Rc::new(Self {
                inner: Rc::new(SimClock::new()),
                anchor: UtcMonotonicAnchor::new(utc_ns, monotonic_ns, 0).expect("valid anchor"),
            })
        }
    }

    impl Clock for AnchoredSimClock {
        fn now_ns(&self) -> i64 {
            self.inner.now_ns()
        }

        fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            self.inner.clone().sleep(duration_ns)
        }

        fn is_virtual(&self) -> bool {
            true
        }

        fn capture_utc_anchor(
            &self,
            _authored_utc_epoch_ns: Option<i64>,
            _max_uncertainty_ns: i64,
        ) -> Result<UtcMonotonicAnchor, ClockAnchorError> {
            Ok(self.anchor)
        }

        fn drive(self: Rc<Self>, _body: Pin<Box<dyn Future<Output = ()> + '_>>) -> RunOutcome {
            // These tests read the clock directly and never drive it.
            panic!("the anchored test clock is never used as a driver")
        }
    }

    /// A workload over one conversation, on the supplied clock.
    async fn workload_on(clock: Rc<dyn Clock>) -> ControllerCreditWorkload {
        let source =
            crate::scheduling::test_util::position_addressed_multi_turn_source(1, 1, MODEL).await;
        ControllerCreditWorkload::new(
            ScriptedController::new(0, 1, 0),
            source,
            Rc::new(ControllerOrdinalLedger::new()),
            clock,
            0,
        )
        .expect("a position-addressed source is accepted")
    }

    #[test]
    fn a_controller_instant_lands_on_the_member_timeline_through_the_correction() {
        // The member's timeline started at monotonic 1_000 and its wall clock
        // read 5_000_000_000_000 at that instant.
        let anchor = UtcMonotonicAnchor::new(5_000_000_000_000, 1_000, 0).expect("valid anchor");
        // The controller issued at 5_000_000_100_000 on ITS wall clock, and this
        // member's clock reads 250ns ahead of the controller's: the corrected
        // instant is that much later on the member's wall clock, then projected
        // onto its monotonic timeline.
        let admit =
            controller_instant_in_member_frame(anchor, 5_000_000_100_000, 250).expect("in range");
        assert_eq!(admit, 1_000 + 100_000 + 250);
        // A zero correction is the identity mapping of the controller instant.
        assert_eq!(
            controller_instant_in_member_frame(anchor, 5_000_000_100_000, 0),
            Some(1_000 + 100_000)
        );
        // A negative correction (this member's clock behind the controller's)
        // moves the instant earlier, never clamped.
        assert_eq!(
            controller_instant_in_member_frame(anchor, 5_000_000_100_000, -400),
            Some(1_000 + 100_000 - 400)
        );
    }

    #[test]
    fn an_overflowing_controller_instant_is_absent_rather_than_saturated() {
        let anchor = UtcMonotonicAnchor::new(1, 0, 0).expect("valid anchor");
        assert_eq!(
            controller_instant_in_member_frame(anchor, i64::MAX, 1),
            None
        );
        assert_eq!(
            controller_instant_in_member_frame(anchor, i64::MIN, -1),
            None
        );
    }

    #[test]
    fn the_workload_corrects_an_anchored_controller_instant_into_its_own_timeline() {
        local(async {
            // The member's timeline starts at monotonic 0 and its wall clock
            // reads 1_000_000 there.
            let clock = AnchoredSimClock::new(1_000_000, 0);
            let workload = workload_on(clock.clone()).await;

            // First credit: the controller stamped it 500ns before this member
            // received it, so the single admitted sample is 500 and the
            // corrected instant is exactly the receipt instant.
            assert_eq!(clock.now_ns(), 0);
            assert_eq!(workload.admit_override_ns(Some(999_500)), Some(0));

            // Second credit, received 100ns later with a 900ns transit: the
            // min filter keeps the earlier 500ns sample, so the corrected
            // instant is 400ns EARLIER than this receipt — the surviving
            // one-way transit, retained rather than subtracted.
            clock.inner.advance_to(100);
            assert_eq!(clock.now_ns(), 100);
            assert_eq!(workload.admit_override_ns(Some(999_200)), Some(-300));
        });
    }

    #[test]
    fn a_rejected_low_sample_clamps_the_corrected_instant_to_the_receipt() {
        local(async {
            let clock = AnchoredSimClock::new(1_000_000, 0);
            let workload = workload_on(clock.clone()).await;

            // Seed the window with five 10ms-transit samples so the low-outlier
            // gate arms at the default `min_samples` and its 1ms floor.
            for step in 0..5i64 {
                let monotonic = step * 1_000;
                clock.inner.advance_to(monotonic);
                let received_utc = 1_000_000 + monotonic;
                workload.admit_override_ns(Some(received_utc - 10_000_000));
            }

            // A credit whose real one-way transit is 500ns sits far below the
            // window median, so `observe` rejects it and keeps the stale 10ms
            // correction. Unclamped, the exported instant would land 9.99ms
            // AFTER this worker actually received the credit.
            clock.inner.advance_to(10_000);
            let received_utc = 1_010_000;
            let corrected = workload
                .admit_override_ns(Some(received_utc - 500))
                .expect("anchored on both ends");
            assert_eq!(
                corrected, 10_000,
                "the corrected instant is clamped to this credit's own receipt"
            );
        });
    }

    #[test]
    fn no_correction_without_the_controller_instant() {
        local(async {
            let clock = AnchoredSimClock::new(1_000_000, 0);
            let workload = workload_on(clock).await;
            // The controller had no UTC anchor for the run.
            assert_eq!(workload.admit_override_ns(None), None);
        });
    }

    #[test]
    fn no_correction_without_this_members_own_anchor() {
        local(async {
            // A virtual clock has no wall clock, so the workload cannot anchor
            // and must export the local stamp even when the controller did
            // supply one.
            let workload = workload_on(Rc::new(SimClock::new())).await;
            assert_eq!(workload.admit_override_ns(Some(999_500)), None);
            // The same gate keeps the probe off the lane entirely: an
            // unanchored run sends no probe frame at all.
            assert!(
                workload.baseline_probe.is_none(),
                "an unanchored workload must not probe the credit lane"
            );
        });
    }

    /// The probe half reaches the export: a completed round sets the one-way
    /// transit that `correction_ns` subtracts, so the exported stamp stops
    /// carrying the min-filtered one-way delay.
    #[test]
    fn a_completed_probe_round_sets_the_one_way_transit_the_correction_subtracts() {
        local(async {
            let clock = AnchoredSimClock::new(1_000_000, 0);
            let workload = workload_on(clock.clone()).await;
            let probe = workload
                .baseline_probe
                .as_ref()
                .expect("an anchored clock runs the probe");
            let mut reports = ScheduledReports::default();

            // One admitted offset sample of 1_000ns, so the raw min-filtered
            // estimate is 1_000 before any probe lands. The anchor pairs wall
            // clock 1_000_000 with monotonic 0, so a controller instant of
            // 999_000 maps to monotonic 0 through that raw estimate.
            assert_eq!(workload.admit_override_ns(Some(999_000)), Some(0));
            assert_eq!(workload.clock_offset.borrow().correction_ns(), Some(1_000));

            // Start the round and check the state machine asks for a frame.
            let step = probe.borrow_mut().start(clock.now_ns());
            let mut sequence = probe
                .borrow()
                .sequence_in_flight()
                .expect("starting a round puts a probe in flight");
            assert!(matches!(&step, ProbeStep::Send { .. }));
            workload.drive_probe(step, &mut reports);
            assert_eq!(
                reports.controls.len(),
                1,
                "a send step queues exactly one TimePing"
            );
            assert!(matches!(
                reports.controls.front(),
                Some(WorkerCreditEvent::TimePing { sequence: 0, .. })
            ));

            // Five plausible 400ns round trips close the round.
            let mut now = clock.now_ns();
            let mut completed = None;
            for _ in 0..5 {
                now += 400;
                clock.inner.advance_to(now);
                match probe.borrow_mut().on_pong(sequence, clock.now_ns()) {
                    ProbeStep::Send { sequence: next, .. } => sequence = next,
                    ProbeStep::RoundComplete(rtts) => {
                        completed = Some(rtts);
                        break;
                    }
                    other => panic!("unexpected probe step: {other:?}"),
                }
            }
            let rtts = completed.expect("five round trips close the round");
            assert_eq!(rtts, vec![400; 5]);
            workload.drive_probe(ProbeStep::RoundComplete(rtts), &mut reports);

            // The correction is now the raw offset minus half the round trip.
            let tracker = workload.clock_offset.borrow();
            assert_eq!(tracker.baseline_rtt_ns(), Some(400));
            assert_eq!(tracker.estimated_one_way_ns(), Some(200));
            assert_eq!(tracker.estimated_clock_skew_ns(), Some(800));
            assert_eq!(tracker.correction_ns(), Some(800));
            drop(tracker);

            // And the exported stamp moves with it: the same controller instant
            // now maps through the corrected value rather than the raw sample,
            // so it lands 800ns earlier than the receipt instant.
            assert_eq!(workload.admit_override_ns(Some(999_000)), Some(-200));
        });
    }

    #[test]
    fn the_corrected_instant_is_exported_while_the_local_stamp_is_retained() {
        local(async {
            let clock = AnchoredSimClock::new(1_000_000, 0);
            let workload = workload_on(clock.clone()).await;
            workload.admit_override_ns(Some(999_500));
            clock.inner.advance_to(100);
            let corrected = workload
                .admit_override_ns(Some(999_200))
                .expect("both ends are anchored");

            // What the runtime hands to capture: the local issuance stamp stays
            // the scheduling/pacing/adaptive reading, and the exported admit
            // stamp is the corrected controller instant.
            let mut credit = aiperf_core::model::exchange::credit::IssuedCredit::new(
                0,
                clock.now_ns(),
                Uuid::nil(),
                "conversation".to_owned(),
                "session".to_owned(),
                "correlation".to_owned(),
                0,
                1,
                0,
                None,
                1,
                None,
                None,
                0,
                None,
                None,
                aiperf_core::model::exchange::credit::TurnAccounting::Session,
            );
            credit.admit_override_ns = Some(corrected);
            assert_eq!(credit.issued_ns, 100, "the local stamp is unchanged");
            assert_eq!(credit.admit_ns(), -300, "the export carries the correction");
            assert_ne!(credit.admit_ns(), credit.issued_ns);
        });
    }

    /// A stand-in controller on the far side of the seam.
    ///
    /// It is a *scripted issuer*, not a fake lane: it hands out real
    /// [`ControllerCredit`]s, observes the real terminal events the driver
    /// reports, and releases a session's next turn only after that session's
    /// previous turn came back `Normal` — the same release rule
    /// `ControllerCreditIssuer` applies. Ordinals are offset by a base no local
    /// derivation could produce, so a record stamped locally cannot pass.
    struct ScriptedController {
        pending: RefCell<VecDeque<ControllerWorkCommand>>,
        events: RefCell<Vec<WorkerCreditEvent>>,
        phase_entries: RefCell<Vec<u32>>,
        /// Issue order, for the ordinal each credit was stamped with.
        issued: RefCell<Vec<(CreditId, String, u32, u64)>>,
        turns_per_conversation: u32,
        next_credit: Cell<u64>,
        outstanding: Cell<u64>,
        ordinal_base: u64,
        wake: Notify,
        reported: Notify,
        receive_error: Cell<bool>,
        fail_report_at: Cell<Option<usize>>,
        report_attempts: Cell<usize>,
        withdrawal_attempts: Cell<usize>,
        block_withdrawal: Cell<bool>,
        fail_receive_after_withdrawal: Cell<bool>,
        withdrawal_started: Notify,
    }

    impl ScriptedController {
        /// Issue root credits for `conversations`, then follow each session to
        /// `turns_per_conversation`.
        fn new(conversations: u64, turns_per_conversation: u32, ordinal_base: u64) -> Rc<Self> {
            let controller = Rc::new(Self {
                pending: RefCell::new(VecDeque::new()),
                events: RefCell::new(Vec::new()),
                phase_entries: RefCell::new(Vec::new()),
                issued: RefCell::new(Vec::new()),
                turns_per_conversation,
                next_credit: Cell::new(0),
                outstanding: Cell::new(0),
                ordinal_base,
                wake: Notify::new(),
                reported: Notify::new(),
                receive_error: Cell::new(false),
                fail_report_at: Cell::new(None),
                report_attempts: Cell::new(0),
                withdrawal_attempts: Cell::new(0),
                block_withdrawal: Cell::new(false),
                fail_receive_after_withdrawal: Cell::new(false),
                withdrawal_started: Notify::new(),
            });
            for index in 0..conversations {
                controller.issue(format!("session-{index}"), index, 0);
            }
            controller
        }

        fn issue(&self, session: String, conversation_index: u64, turn_index: u32) {
            let credit = CreditId(self.next_credit.get());
            self.next_credit.set(credit.0 + 1);
            let dispatch_ordinal = {
                let mut issued = self.issued.borrow_mut();
                let ordinal = self.ordinal_base + issued.len() as u64;
                issued.push((credit, session.clone(), turn_index, conversation_index));
                ordinal
            };
            self.outstanding.set(self.outstanding.get() + 1);
            self.enqueue(ControllerWorkCommand::Credit(Box::new(ControllerCredit {
                execution_phase: self.phase_entries.borrow().last().copied().unwrap_or(0),
                profiling: true,
                cache_bust: None,
                credit,
                x_correlation_id: CorrelationId::from(session),
                conversation_index,
                turn_index,
                is_final_turn: turn_index + 1 >= self.turns_per_conversation,
                dispatch_ordinal,
                phase_credit_index: credit.0,
                dispatched_utc_ns: None,
                agentic: None,
                graph_loop: None,
            })));
        }

        fn enqueue(&self, command: ControllerWorkCommand) {
            self.pending.borrow_mut().push_back(command);
            self.wake.notify_one();
        }
    }

    #[async_trait(?Send)]
    impl CreditWorkSource for ScriptedController {
        fn enter_phase(&self, phase: u32) -> Result<()> {
            assert!(self.events.borrow().is_empty());
            self.phase_entries.borrow_mut().push(phase);
            for command in self.pending.borrow_mut().iter_mut() {
                if let ControllerWorkCommand::Credit(credit) = command {
                    credit.execution_phase = phase;
                }
            }
            Ok(())
        }

        async fn recv(&self) -> Result<Option<ControllerWorkCommand>> {
            assert!(!self.phase_entries.borrow().is_empty());
            if self.receive_error.replace(false) {
                return Err(anyhow!("injected credit receive failure"));
            }
            loop {
                if let Some(command) = self.pending.borrow_mut().pop_front() {
                    return Ok(Some(command));
                }
                if self.fail_receive_after_withdrawal.replace(false) {
                    self.withdrawal_started.notified().await;
                    return Err(anyhow!("injected receive failure during withdrawal"));
                }
                self.wake.notified().await;
            }
        }

        async fn report(&self, event: WorkerCreditEvent) -> Result<()> {
            let attempt = self.report_attempts.get() + 1;
            self.report_attempts.set(attempt);
            if self.fail_report_at.get() == Some(attempt) {
                self.fail_report_at.set(None);
                return Err(anyhow!("injected credit report failure"));
            }
            if matches!(&event, WorkerCreditEvent::Dispatchable(false)) {
                self.withdrawal_attempts
                    .set(self.withdrawal_attempts.get() + 1);
                if self.block_withdrawal.replace(false) {
                    self.withdrawal_started.notify_one();
                    std::future::pending::<()>().await;
                }
            }
            if let WorkerCreditEvent::Return {
                credit,
                end_conversation_on_truncation,
                ..
            } = &event
            {
                let settled = self
                    .issued
                    .borrow()
                    .iter()
                    .find(|(id, _, _, _)| id == credit)
                    .map(|(_, session, turn, conversation)| {
                        (session.clone(), *turn, *conversation)
                    });
                // Same release rule as the real issuer: a settled turn releases
                // its session's next turn unless the terminal ended the
                // conversation. The terminal kind does not gate it — a worker
                // parks a continuation after any terminal that leaves the
                // session open, so a failed turn still continues.
                if let Some((session, turn_index, conversation_index)) = settled
                    && !end_conversation_on_truncation
                    && turn_index + 1 < self.turns_per_conversation
                {
                    self.issue(session, conversation_index, turn_index + 1);
                }
                self.outstanding
                    .set(self.outstanding.get().saturating_sub(1));
                if self.outstanding.get() == 0 {
                    self.enqueue(ControllerWorkCommand::Shutdown);
                }
            }
            self.events.borrow_mut().push(event);
            self.reported.notify_one();
            Ok(())
        }

        fn worker_slots(&self) -> u32 {
            1
        }
    }

    fn local<F: std::future::Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(tokio::task::LocalSet::new().run_until(future))
    }

    struct TruncatedDispatcher;

    #[async_trait(?Send)]
    impl crate::scheduling::scheduled::TurnDispatcher for TruncatedDispatcher {
        async fn dispatch_turn(
            &self,
            turn: TurnToSend,
            observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
            _on_first_token: &dyn Fn(i64),
        ) -> Result<aiperf_core::model::exchange::measure::TurnDispatchOutcome> {
            observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
            Ok(aiperf_core::model::exchange::measure::TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                start_ns: 0,
                end_ns: 0,
                last_content_ns: None,
                terminal: ReplayTerminalStatus::Completed,
                response_text: "captured assistant".to_owned(),
                model_response: aiperf_core::model::exchange::measure::ModelResponseMetadata {
                    truncated: true,
                    ..Default::default()
                },
                chat_capture: None,
                prompt_tokens: None,
                completion_tokens: Some(2),
                http: Default::default(),
            })
        }
    }

    /// A dispatcher whose first turn fails and whose later turns complete.
    ///
    /// Matches the Python callback handler's contract: a worker reports the
    /// failed turn, and the session's next turn is still executable.
    struct FailsFirstTurnDispatcher;

    #[async_trait(?Send)]
    impl crate::scheduling::scheduled::TurnDispatcher for FailsFirstTurnDispatcher {
        async fn dispatch_turn(
            &self,
            turn: TurnToSend,
            observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
            _on_first_token: &dyn Fn(i64),
        ) -> Result<aiperf_core::model::exchange::measure::TurnDispatchOutcome> {
            let terminal = if turn.turn_index == 0 {
                ReplayTerminalStatus::Failed
            } else {
                ReplayTerminalStatus::Completed
            };
            observer.on_terminal(turn.uuid, terminal);
            Ok(aiperf_core::model::exchange::measure::TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                start_ns: 0,
                end_ns: 0,
                last_content_ns: None,
                terminal,
                response_text: "captured assistant".to_owned(),
                model_response:
                    aiperf_core::model::exchange::measure::ModelResponseMetadata::default(),
                chat_capture: None,
                prompt_tokens: None,
                completion_tokens: Some(2),
                http: Default::default(),
            })
        }
    }

    /// A failed turn does not end its session on the worker side.
    ///
    /// The controller's fixed-schedule cursor continues after a non-normal
    /// return (matching Python), so the worker must have parked the
    /// continuation the next credit names; otherwise the second credit is
    /// refused with "no parked continuation" and the run sends only the first
    /// turn.
    #[test]
    fn a_failed_turn_parks_the_continuation_its_next_credit_names() {
        local(async {
            let controller = ScriptedController::new(1, 2, 0);
            let workload = ControllerCreditWorkload::new(
                controller.clone(),
                crate::scheduling::test_util::position_addressed_multi_turn_source(1, 2, MODEL)
                    .await,
                Rc::new(ControllerOrdinalLedger::new()),
                Rc::new(SimClock::new()),
                0,
            )
            .unwrap();
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                Rc::new(SimClock::new()),
                0,
                Rc::new(FailsFirstTurnDispatcher),
                crate::timing::StopConfig::default(),
                true,
                crate::timing::cancellation::Phase::Profiling,
            );

            workload.execute(runtime).await.unwrap();

            let issued: Vec<u32> = controller
                .issued
                .borrow()
                .iter()
                .map(|(_, _, turn, _)| *turn)
                .collect();
            assert_eq!(
                issued,
                vec![0, 1],
                "the failed turn's session still sends its next turn"
            );
            let kinds: Vec<CreditReturnKind> = controller
                .events
                .borrow()
                .iter()
                .filter_map(|event| match event {
                    WorkerCreditEvent::Return { kind, .. } => Some(*kind),
                    _ => None,
                })
                .collect();
            assert_eq!(
                kinds,
                vec![CreditReturnKind::Failed, CreditReturnKind::Normal],
                "the failure is reported and the continuation still runs"
            );
            let first_failure_is_a_refusal = controller
                .events
                .borrow()
                .iter()
                .find_map(|event| match event {
                    WorkerCreditEvent::Return {
                        kind,
                        completion_error,
                        ..
                    } => Some(crate::routing::events::is_refusal_before_issue(
                        *kind,
                        *completion_error,
                    )),
                    _ => None,
                })
                .expect("the failed turn returns");
            assert!(
                !first_failure_is_a_refusal,
                "an executed failure carries completion evidence, or the controller would \
                 end the session it just continued"
            );
        });
    }

    #[test]
    fn replayed_boundaries_catch_up_fresh_incarnations_and_are_safe_for_advanced_processes() {
        local(async {
            for first_phase in [0, 1] {
                let controller = ScriptedController::new(0, 1, 0);
                let ledger = Rc::new(ControllerOrdinalLedger::new());
                for phase in first_phase..=1 {
                    controller.events.borrow_mut().clear();
                    if phase == 1 {
                        // A prefix replay may repeat a boundary delivered to an
                        // already-advanced incarnation, including a concurrent
                        // live broadcast. These must not end phase 1 early.
                        controller.enqueue(ControllerWorkCommand::PhaseComplete { phase: 0 });
                        controller.enqueue(ControllerWorkCommand::PhaseComplete { phase: 0 });
                        controller.issue("rejoined-session".into(), 0, 0);
                    }
                    controller.enqueue(ControllerWorkCommand::PhaseComplete { phase });
                    let clock = Rc::new(SimClock::new());
                    let workload = ControllerCreditWorkload::new(
                        controller.clone(),
                        crate::scheduling::test_util::position_addressed_multi_turn_source(
                            1, 1, MODEL,
                        )
                        .await,
                        ledger.clone(),
                        clock.clone(),
                        phase,
                    )
                    .unwrap();
                    let runtime = crate::scheduling::test_util::scheduled_runtime(
                        clock,
                        0,
                        Rc::new(TruncatedDispatcher),
                        crate::timing::StopConfig::default(),
                        true,
                        crate::timing::cancellation::Phase::Profiling,
                    );
                    workload.execute(runtime).await.unwrap();
                    assert_eq!(
                        workload.stopped.get(),
                        Some(CreditConsumerStop::PhaseComplete)
                    );
                    if phase == 1 {
                        assert!(
                            controller
                                .events
                                .borrow()
                                .iter()
                                .any(|event| matches!(event, WorkerCreditEvent::Return { .. })),
                            "the recovered phase executes its actual credit, not a stale boundary"
                        );
                    }
                }
                assert_eq!(
                    *controller.phase_entries.borrow(),
                    if first_phase == 0 {
                        vec![0, 1]
                    } else {
                        vec![1]
                    }
                );
            }
        });
    }

    #[test]
    fn credit_lane_errors_withdraw_dispatchability_once_and_preserve_cause() {
        #[derive(Clone, Copy, Debug)]
        enum Failure {
            Receive,
            Report,
            PhaseAhead,
            GraphDirective,
        }

        local(async {
            for failure in [
                Failure::Receive,
                Failure::Report,
                Failure::PhaseAhead,
                Failure::GraphDirective,
            ] {
                let controller = ScriptedController::new(0, 1, 0);
                let expected_cause = match failure {
                    Failure::Receive => {
                        controller.receive_error.set(true);
                        "injected credit receive failure"
                    }
                    Failure::Report => {
                        controller.fail_report_at.set(Some(2));
                        "injected credit report failure"
                    }
                    Failure::PhaseAhead => {
                        controller.enqueue(ControllerWorkCommand::PhaseComplete { phase: 1 });
                        "phase boundary ahead"
                    }
                    Failure::GraphDirective => {
                        controller.enqueue(ControllerWorkCommand::BeginGraphPhase { phase: 0 });
                        "a graph directive cannot execute"
                    }
                };
                let workload = ControllerCreditWorkload::new(
                    controller.clone(),
                    crate::scheduling::test_util::position_addressed_multi_turn_source(1, 2, MODEL)
                        .await,
                    Rc::new(ControllerOrdinalLedger::new()),
                    Rc::new(SimClock::new()),
                    0,
                )
                .unwrap();
                let runtime = crate::scheduling::test_util::scheduled_runtime(
                    Rc::new(SimClock::new()),
                    0,
                    Rc::new(TruncatedDispatcher),
                    crate::timing::StopConfig::default(),
                    true,
                    crate::timing::cancellation::Phase::Profiling,
                );

                let error = workload.execute(runtime).await.unwrap_err();
                assert!(
                    error.to_string().contains(expected_cause),
                    "{failure:?}: {error:#}"
                );
                assert_eq!(
                    workload.stopped.get(),
                    Some(CreditConsumerStop::TransportFailed),
                    "{failure:?}"
                );
                let withdrawals = controller
                    .events
                    .borrow()
                    .iter()
                    .filter(|event| matches!(event, WorkerCreditEvent::Dispatchable(false)))
                    .count();
                assert_eq!(withdrawals, 1, "{failure:?}");
            }
        });
    }

    #[test]
    fn an_unfinished_withdrawal_is_retried_after_a_receive_error() {
        local(async {
            let controller = ScriptedController::new(0, 1, 0);
            controller.enqueue(ControllerWorkCommand::Shutdown);
            controller.block_withdrawal.set(true);
            controller.fail_receive_after_withdrawal.set(true);
            let workload = ControllerCreditWorkload::new(
                controller.clone(),
                crate::scheduling::test_util::position_addressed_multi_turn_source(1, 2, MODEL)
                    .await,
                Rc::new(ControllerOrdinalLedger::new()),
                Rc::new(SimClock::new()),
                0,
            )
            .unwrap();
            // Retain one active credit so receive stays enabled while the stop
            // boundary drains. Its pending signal gives the withdrawal and the
            // injected receive fault the same polling window.
            workload
                .state
                .in_flight
                .borrow_mut()
                .insert(
                    CreditId(77),
                    InFlightCredit {
                        session: "withdrawal-race".into(),
                        cancellation: Rc::new(CreditCancellation::new()),
                    },
                )
                .unwrap();
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                Rc::new(SimClock::new()),
                0,
                Rc::new(TruncatedDispatcher),
                crate::timing::StopConfig::default(),
                true,
                crate::timing::cancellation::Phase::Profiling,
            );

            let error = workload.execute(runtime).await.unwrap_err();
            assert!(error.to_string().contains("during withdrawal"));
            assert!(workload.dispatchability_withdrawn.get());
            assert_eq!(controller.withdrawal_attempts.get(), 2);
            assert_eq!(
                controller
                    .events
                    .borrow()
                    .iter()
                    .filter(|event| matches!(event, WorkerCreditEvent::Dispatchable(false)))
                    .count(),
                1,
                "the direct retry delivers the withdrawal the dropped send could not finish"
            );
        });
    }

    #[test]
    fn routed_truncation_completion_releases_runtime_session_maps() {
        local(async {
            let controller = ScriptedController::new(1, 2, 0);
            let workload = ControllerCreditWorkload::new(
                controller.clone(),
                crate::scheduling::test_util::position_addressed_multi_turn_source_with_policy(
                    1, 2, MODEL, true,
                )
                .await,
                Rc::new(ControllerOrdinalLedger::new()),
                Rc::new(SimClock::new()),
                0,
            )
            .unwrap();
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                Rc::new(SimClock::new()),
                0,
                Rc::new(TruncatedDispatcher),
                crate::timing::StopConfig::default(),
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            runtime.configure_ancillary(
                None,
                Some(Box::new(
                    crate::scheduling::ancillary::RunUrlCursor::new(2, 0).unwrap(),
                )),
            );

            workload.execute(runtime.clone()).await.unwrap();

            assert_eq!(runtime.active_session_count(), 0);
            assert_eq!(runtime.active_url_index_count(), 0);
            assert_eq!(
                controller.issued.borrow().len(),
                1,
                "ending the conversation on truncation releases no next turn"
            );
            assert!(controller.events.borrow().iter().any(|event| matches!(
                event,
                WorkerCreditEvent::Return {
                    end_conversation_on_truncation: true,
                    ..
                }
            )));
        });
    }

    /// An agentic phase rebuilds a node byte for byte from its
    /// identity and stamps the controller's minted identities; every phase
    /// refuses the credit kind it does not execute, and a rebuild that
    /// diverges from the controller's observed build is refused.
    #[test]
    fn agentic_nodes_rebuild_exactly_and_kinds_never_cross() {
        local(async {
            use aiperf_core::model::exchange::credit::CreditPhase;
            let scheduled = ControllerCreditWorkload::new(
                ScriptedController::new(0, 2, 0),
                crate::scheduling::test_util::position_addressed_multi_turn_source(1, 2, MODEL)
                    .await,
                Rc::new(ControllerOrdinalLedger::new()),
                Rc::new(aiperf_core::clock::SimClock::new()),
                0,
            )
            .unwrap();
            let agentic_workload = ControllerCreditWorkload::new(
                ScriptedController::new(0, 2, 0),
                crate::scheduling::test_util::position_addressed_multi_turn_source(1, 2, MODEL)
                    .await,
                Rc::new(ControllerOrdinalLedger::new()),
                Rc::new(aiperf_core::clock::SimClock::new()),
                0,
            )
            .unwrap()
            .with_agentic_replay(agentic::AgenticCreditMode {
                output_token_limit: None,
            });
            let scheduled_credit = ControllerCredit {
                execution_phase: 0,
                profiling: true,
                cache_bust: None,
                credit: CreditId(0),
                x_correlation_id: CorrelationId::from("node-session"),
                conversation_index: 0,
                turn_index: 0,
                is_final_turn: false,
                dispatch_ordinal: 0,
                phase_credit_index: 0,
                dispatched_utc_ns: None,
                agentic: None,
                graph_loop: None,
            };
            let reference = scheduled
                .turn_for(&scheduled_credit, CreditPhase::Profiling)
                .unwrap();
            let node = agentic::AgenticTurnIdentity {
                request_uuid: Uuid::from_u128(7),
                template_id: reference.conversation_id.clone(),
                session_id: "node-session".into(),
                request_correlation_id: "node-request".into(),
                turn_index: 0,
                num_turns: reference.num_turns as u32,
                max_output_tokens: reference.max_output_tokens as u64,
                input_length: reference.input_length as u64,
                session_values: Vec::new(),
                agent_depth: 2,
                is_spawn: true,
                parent_correlation_id: Some("parent-session".into()),
                root_correlation_id: Some("root-instance".into()),
                cache_bust_marker: None,
                cache_bust_target: None,
                phase_index: 0,
                body_digest: agentic::turn_body_digest(&reference).unwrap(),
                outside_slice: false,
                slice_lane: Some(1),
                output_token_limit_override: None,
            };
            let agentic_credit = ControllerCredit {
                agentic: Some(Box::new(node.clone())),
                ..scheduled_credit.clone()
            };

            let rebuilt = agentic_workload
                .turn_for(&agentic_credit, CreditPhase::Profiling)
                .unwrap();
            let wire = |turn: &TurnToSend| {
                turn.request_body
                    .as_ref()
                    .unwrap()
                    .to_wire()
                    .unwrap()
                    .to_vec()
            };
            assert_eq!(wire(&rebuilt), wire(&reference), "byte-identical body");
            assert_eq!(rebuilt.uuid, Uuid::from_u128(7));
            assert_eq!(rebuilt.x_correlation_id, "node-session");
            assert_eq!(rebuilt.request_correlation_id, "node-request");
            assert_eq!(rebuilt.agent_depth, 2);
            assert!(rebuilt.is_spawn);
            assert_eq!(
                rebuilt.parent_correlation_id.as_deref(),
                Some("parent-session")
            );
            assert_eq!(
                rebuilt.root_correlation_id.as_deref(),
                Some("root-instance")
            );
            // The controller's loop-slice marks reach the worker group's turn,
            // and from it the record's issued credit.
            assert!(!rebuilt.outside_slice);
            assert_eq!(rebuilt.slice_lane, Some(1));
            assert!(!rebuilt.asks_for_one_token());

            let crossed = scheduled
                .turn_for(&agentic_credit, CreditPhase::Profiling)
                .unwrap_err();
            assert!(
                crossed
                    .to_string()
                    .contains("does not execute agentic replay"),
                "{crossed}"
            );
            let crossed = agentic_workload
                .turn_for(&scheduled_credit, CreditPhase::Profiling)
                .unwrap_err();
            assert!(
                crossed
                    .to_string()
                    .contains("executes only agentic node credits"),
                "{crossed}"
            );

            let diverged = ControllerCredit {
                // A fresh session: a member's session walks forward, so the
                // divergence must not be masked by re-reading turn 0 of the
                // session the first rebuild already advanced.
                agentic: Some(Box::new(agentic::AgenticTurnIdentity {
                    session_id: "diverged-session".into(),
                    input_length: node.input_length + 1,
                    ..node.clone()
                })),
                ..scheduled_credit.clone()
            };
            let diverged = agentic_workload
                .turn_for(&diverged, CreditPhase::Profiling)
                .unwrap_err();
            assert!(diverged.to_string().contains("diverged"), "{diverged}");

            // Same authored lengths, different content: only the body digest
            // can tell, and it must refuse.
            let different_content = ControllerCredit {
                agentic: Some(Box::new(agentic::AgenticTurnIdentity {
                    session_id: "different-content-session".into(),
                    body_digest: [0; 32],
                    ..node.clone()
                })),
                ..scheduled_credit.clone()
            };
            let refused = agentic_workload
                .turn_for(&different_content, CreditPhase::Profiling)
                .unwrap_err();
            assert!(
                refused
                    .to_string()
                    .contains("different request body content"),
                "{refused}"
            );

            // A node issued in another lowered phase is refused.
            let other_phase = ControllerCredit {
                agentic: Some(Box::new(agentic::AgenticTurnIdentity {
                    session_id: "other-phase-session".into(),
                    phase_index: 1,
                    ..node.clone()
                })),
                ..scheduled_credit.clone()
            };
            let refused = agentic_workload
                .turn_for(&other_phase, CreditPhase::Profiling)
                .unwrap_err();
            assert!(refused.to_string().contains("another phase"), "{refused}");

            // The same session rebuilds again at the same turn: nodes never
            // depend on a session cached by an earlier node.
            agentic_workload
                .turn_for(&agentic_credit, CreditPhase::Profiling)
                .expect("a repeated node rebuilds from a fresh session");
        });
    }

    #[test]
    fn routed_truncation_retires_the_worker_conversation_identity() {
        local(async {
            use aiperf_core::model::exchange::credit::CreditPhase;

            let workload = ControllerCreditWorkload::new(
                ScriptedController::new(0, 2, 0),
                crate::scheduling::test_util::position_addressed_multi_turn_source(1, 2, MODEL)
                    .await,
                Rc::new(ControllerOrdinalLedger::new()),
                Rc::new(SimClock::new()),
                0,
            )
            .unwrap();
            let credit = ControllerCredit {
                execution_phase: 0,
                profiling: true,
                cache_bust: None,
                credit: CreditId(0),
                x_correlation_id: CorrelationId::from("truncated-worker-session"),
                conversation_index: 0,
                turn_index: 0,
                is_final_turn: false,
                dispatch_ordinal: 0,
                phase_credit_index: 0,
                dispatched_utc_ns: None,
                agentic: None,
                graph_loop: None,
            };
            let root = workload.turn_for(&credit, CreditPhase::Profiling).unwrap();
            let response = || aiperf_core::model::exchange::credit::TurnResponse {
                text: "captured assistant".into(),
                assistant_message: None,
                assistant_raw_messages: None,
                output_token_ids: None,
                completion_tokens: Some(2),
                client_completion_tokens: Some(2),
                terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            };

            let prepared = root
                .session
                .backend
                .prepare_reply_capture(response())
                .await
                .unwrap();
            assert!(
                workload
                    .conversations
                    .borrow_mut()
                    .next_turn(&root, prepared, Default::default())
                    .unwrap()
                    .is_some(),
                "the live session must build a continuation"
            );
            assert!(
                workload.turn_for(&credit, CreditPhase::Profiling).is_err(),
                "the advanced session cannot be reused as a fresh root"
            );

            retire_ended_conversation(&workload.conversations, credit.x_correlation_id.as_str());
            let rebuilt = workload
                .turn_for(&credit, CreditPhase::Profiling)
                .expect("retirement permits a fresh identity and walker");
            assert_ne!(rebuilt.uuid, root.uuid);
        });
    }

    #[test]
    fn execution_phase_and_role_are_validated_before_root_or_parked_materialization() {
        local(async {
            use aiperf_core::model::exchange::credit::CreditPhase;
            for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
                let source =
                    crate::scheduling::test_util::position_addressed_multi_turn_source(1, 2, MODEL)
                        .await;
                let workload = ControllerCreditWorkload::new(
                    ScriptedController::new(0, 2, 0),
                    source,
                    Rc::new(ControllerOrdinalLedger::new()),
                    Rc::new(aiperf_core::clock::SimClock::new()),
                    7,
                )
                .unwrap();
                let mut credit = ControllerCredit {
                    execution_phase: 8,
                    profiling: phase == CreditPhase::Profiling,
                    cache_bust: None,
                    credit: CreditId(1),
                    x_correlation_id: CorrelationId::from("phase-guard"),
                    conversation_index: u64::MAX,
                    turn_index: 0,
                    is_final_turn: false,
                    dispatch_ordinal: 0,
                    phase_credit_index: 0,
                    dispatched_utc_ns: None,
                    agentic: None,
                    graph_loop: None,
                };
                let error = workload
                    .turn_for(&credit, phase)
                    .expect_err("invalid attribution refused")
                    .to_string();
                assert!(error.contains("execution phase 8"), "{error}");
                credit.execution_phase = 7;
                credit.profiling = !credit.profiling;
                let error = workload
                    .turn_for(&credit, phase)
                    .expect_err("invalid attribution refused")
                    .to_string();
                assert!(error.contains("profiling role"), "{error}");
                credit.profiling = phase == CreditPhase::Profiling;
                credit.conversation_index = 0;
                let root = workload.turn_for(&credit, phase).unwrap();
                workload
                    .state
                    .parked
                    .borrow_mut()
                    .insert("phase-guard".into(), root);
                credit.turn_index = 1;
                credit.execution_phase = 8;
                assert!(workload.turn_for(&credit, phase).is_err());
                assert!(
                    workload.state.parked.borrow().contains_key("phase-guard"),
                    "invalid phase must not consume parked state"
                );
                credit.execution_phase = 7;
                credit.profiling = !credit.profiling;
                assert!(workload.turn_for(&credit, phase).is_err());
                assert!(
                    workload.state.parked.borrow().contains_key("phase-guard"),
                    "invalid role must not consume parked state"
                );
            }
        });
    }

    #[test]
    fn resolved_markers_reformat_eager_root_and_parked_bodies() {
        local(async {
            use aiperf_core::dispatch::turn::{CacheBustBinding, TurnBuildOptions};
            use aiperf_core::model::exchange::credit::CreditPhase;

            let source =
                crate::scheduling::test_util::position_addressed_multi_turn_source(1, 2, MODEL)
                    .await;
            let workload = ControllerCreditWorkload::new(
                ScriptedController::new(0, 2, 0),
                source,
                Rc::new(ControllerOrdinalLedger::new()),
                Rc::new(aiperf_core::clock::SimClock::new()),
                0,
            )
            .unwrap();
            let marker = aiperf_core::model::exchange::cache_bust::CacheBustMarker {
                target: aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix,
                text: "[rid:012345abcdef]\n\n".into(),
            };
            let credit = ControllerCredit {
                execution_phase: 0,
                profiling: false,
                cache_bust: Some(marker.clone()),
                credit: CreditId(0),
                x_correlation_id: CorrelationId::from("eager-marked-session"),
                conversation_index: 0,
                turn_index: 0,
                is_final_turn: false,
                dispatch_ordinal: 0,
                phase_credit_index: 0,
                dispatched_utc_ns: None,
                agentic: None,
                graph_loop: None,
            };
            let body = |turn: &TurnToSend| {
                String::from_utf8(
                    turn.request_body
                        .as_ref()
                        .unwrap()
                        .to_wire()
                        .unwrap()
                        .to_vec(),
                )
                .unwrap()
            };
            let root = workload.turn_for(&credit, CreditPhase::Warmup).unwrap();
            assert!(!root.deferred_body);
            assert!(body(&root).contains("[rid:012345abcdef]"));
            assert!(body(&root).contains("conversation 0 turn 0"));
            let response = root
                .session
                .backend
                .prepare_reply_capture(aiperf_core::model::exchange::credit::TurnResponse {
                    text: "captured assistant".into(),
                    assistant_message: None,
                    assistant_raw_messages: None,
                    output_token_ids: None,
                    completion_tokens: Some(2),
                    client_completion_tokens: Some(2),
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                })
                .await
                .unwrap();
            let parked = workload
                .conversations
                .borrow_mut()
                .next_turn(
                    &root,
                    response,
                    TurnBuildOptions {
                        phase: CreditPhase::Warmup,
                        cache_bust: CacheBustBinding::Resolved(Some(&marker)),
                        ..Default::default()
                    },
                )
                .unwrap()
                .unwrap();
            assert!(body(&parked).contains("captured assistant"));
            let changed = aiperf_core::model::exchange::cache_bust::CacheBustMarker {
                target: marker.target,
                text: "[rid:fedcba543210]\n\n".into(),
            };
            for (phase, expected) in [
                (CreditPhase::Warmup, Some(marker.clone())),
                (CreditPhase::Warmup, Some(changed.clone())),
                (CreditPhase::Warmup, None),
                (CreditPhase::Profiling, Some(marker.clone())),
                (CreditPhase::Profiling, Some(changed)),
                (CreditPhase::Profiling, None),
            ] {
                workload
                    .state
                    .parked
                    .borrow_mut()
                    .insert(credit.x_correlation_id.as_str().into(), parked.clone());
                let next = ControllerCredit {
                    execution_phase: 0,
                    profiling: phase == CreditPhase::Profiling,
                    cache_bust: expected.clone(),
                    turn_index: 1,
                    ..credit.clone()
                };
                let turn = workload.turn_for(&next, phase).unwrap();
                assert_eq!(turn.cache_bust, expected);
                assert_eq!(turn.credit_phase, phase);
                assert_eq!(turn.uuid, parked.uuid);
                assert_eq!(turn.turn_index, parked.turn_index);
                assert_eq!(turn.x_correlation_id, parked.x_correlation_id);
                let actual = body(&turn);
                assert!(actual.contains("captured assistant"));
                assert!(actual.contains("conversation 0 turn 1"));
                assert_eq!(
                    actual.matches("[rid:").count(),
                    usize::from(expected.is_some())
                );
                if let Some(expected) = expected {
                    assert!(actual.contains(expected.text.trim()));
                }
                if phase == parked.credit_phase && turn.cache_bust == parked.cache_bust {
                    assert_eq!(actual, body(&parked));
                }
            }
        });
    }

    #[test]
    fn resolved_markers_reach_root_and_parked_continuation_deferred_identity() {
        local(async {
            let source =
                crate::scheduling::test_util::position_addressed_multi_turn_source(1, 2, MODEL)
                    .await;
            assert!(source.cache_bust_phase().is_none());
            let workload = ControllerCreditWorkload::new(
                ScriptedController::new(0, 2, 0),
                source,
                Rc::new(ControllerOrdinalLedger::new()),
                Rc::new(aiperf_core::clock::SimClock::new()),
                0,
            )
            .unwrap();
            let marker = aiperf_core::model::exchange::cache_bust::CacheBustMarker {
                target: aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix,
                text: "[rid:012345abcdef]\n\n".into(),
            };
            let credit = ControllerCredit {
                execution_phase: 0,
                profiling: true,
                cache_bust: Some(marker.clone()),
                credit: CreditId(0),
                x_correlation_id: CorrelationId::from("marked-session"),
                conversation_index: 0,
                turn_index: 0,
                is_final_turn: false,
                dispatch_ordinal: 0,
                phase_credit_index: 0,
                dispatched_utc_ns: None,
                agentic: None,
                graph_loop: None,
            };
            let mut root = workload
                .turn_for(
                    &credit,
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
            assert_eq!(root.cache_bust, Some(marker.clone()));
            assert!(std::sync::Arc::ptr_eq(
                &credit.cache_bust.as_ref().unwrap().text,
                &root.cache_bust.as_ref().unwrap().text
            ));
            root.deferred_body = true;
            root.request_body = None;
            let prepared = aiperf_core::request_execution::dispatch::PreparedTurn::from_turn(
                root.clone(),
                MODEL,
            );
            let deferred = prepared.deferred.unwrap();
            assert_eq!(deferred.cache_bust, Some(marker.clone()));
            assert!(std::sync::Arc::ptr_eq(
                &credit.cache_bust.as_ref().unwrap().text,
                &deferred.cache_bust.as_ref().unwrap().text
            ));
            for expected in [Some(marker.clone()), None] {
                let mut parked = root.clone();
                parked.turn_index = 1;
                parked.cache_bust =
                    Some(aiperf_core::model::exchange::cache_bust::CacheBustMarker {
                        target: marker.target,
                        text: "poisoned-local-marker".into(),
                    });
                workload
                    .state
                    .parked
                    .borrow_mut()
                    .insert("marked-session".into(), parked);
                let next = ControllerCredit {
                    execution_phase: 0,
                    profiling: true,
                    cache_bust: expected.clone(),
                    turn_index: 1,
                    ..credit.clone()
                };
                let turn = workload
                    .turn_for(
                        &next,
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    )
                    .unwrap();
                assert_eq!(turn.cache_bust, expected);
                let prepared =
                    aiperf_core::request_execution::dispatch::PreparedTurn::from_turn(turn, MODEL);
                let deferred = prepared.deferred.unwrap();
                assert_eq!(deferred.cache_bust, expected);
                if let Some(expected) = expected.as_ref() {
                    assert!(std::sync::Arc::ptr_eq(
                        &expected.text,
                        &deferred.cache_bust.as_ref().unwrap().text
                    ));
                }
            }
        });
    }

    #[test]
    fn a_source_that_cannot_address_positions_is_refused_at_construction() {
        local(async {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let source =
                crate::scheduling::test_util::synthetic_prepared_source(1, 4, 2, None, MODEL).await;
            assert!(!source.is_position_addressed());
            let controller = ScriptedController::new(0, 1, 0);
            let error = match ControllerCreditWorkload::new(
                controller,
                source,
                Rc::new(ControllerOrdinalLedger::new()),
                clock,
                0,
            ) {
                Ok(_) => panic!("a source the controller cannot address must be refused"),
                Err(error) => error,
            };
            assert!(error.to_string().contains("position-addressed"));
        });
    }

    #[test]
    fn the_ordinal_ledger_rolls_back_a_turn_that_was_never_begun() {
        let ledger = Rc::new(ControllerOrdinalLedger::new());
        let authority = ControllerIssuedOrdinals::new(ledger.clone());
        ledger.push(0, 70, 0);
        ledger.push(0, 80, 3);
        // The runtime refused this one, so neither index may remain recorded.
        ledger.push(0, 90, 5);
        ledger.rollback();
        ledger.push(1, 91, 0);
        assert_eq!(authority.phase_local_ordinal(Some(0), 0), 0);
        assert_eq!(authority.phase_local_ordinal(Some(0), 1), 3);
        assert_eq!(ledger.phase_credit_index(0, 2), None);
        assert_eq!(authority.phase_local_ordinal(Some(1), 0), 0);
        assert_eq!(ledger.len(), 3);
        // `flat_local` is `begin` push order; the phase base and the phase-local
        // index are irrelevant under controller-owned issuance.
        assert_eq!(authority.global_ordinal(0, 1_000, 7, None), 70);
        assert_eq!(authority.global_ordinal(1, 1_000, 7, None), 80);
        assert_eq!(authority.global_ordinal(2, 1_000, 7, None), 91);
        // A turn this driver never issued falls back to its local index rather
        // than colliding every such record on one slot.
        assert_eq!(authority.global_ordinal(3, 1_000, 7, None), 3);
        assert_eq!(authority.partition().worker_group_count(), 1);
    }
}
