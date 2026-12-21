// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared runtime for request-rate, user-centric, and fixed-schedule workloads.
//!
//! The runtime is the small policy-neutral bridge from a [`Workload`] schedule
//! generator to a pluggable [`TurnDispatcher`]. It owns the clock-backed task
//! scheduler, stop/counter state, measurement observer, and detailed schedule
//! trace. Strategy modules decide only when to call
//! [`issue_turn`](ScheduledRuntime::issue_turn) and what continuation to
//! schedule when the dispatch completes. Its synchronous counter mutation and
//! asynchronous return callback preserve credit ordering. Ancillary
//! cancellation and URL issuance remain session-pinned.

mod observe;
mod placement;
pub mod tree_owner;

use aiperf_core::model::exchange::measure::{TurnDispatchOutcome, TurnResponseObserver};

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::num::NonZeroU32;
use std::pin::Pin;
use std::rc::Rc;

use crate::adaptive::SlotPool;
use crate::scheduling::admission::{AgentTurnContext, AllowanceAdmission};
use crate::timing::{CancellationPolicy, Phase, StopChecker, StopConfig, UrlSelector};
use aiperf_core::clock::Clock;
use aiperf_core::dispatch::collector::TraceSimulationReport;
use aiperf_core::dispatch::observer::CollectorObserver;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::metrics::{AccumulatorSummary, ModelEndpoint};
use aiperf_core::request_execution::credit::{CreditCancellation, CreditResponses};
use aiperf_core::request_execution::dispatch::CreditReportOrigin;
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use rustc_hash::FxHashMap;
use serde::Serialize;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::multiturn::{ConversationSource, CreditCounter};
use crate::scheduling::ledger_facts::{
    CancellationScope, DispositionOrigin, LedgerFact, LedgerSink, RecordDisposition,
};
#[cfg(feature = "streaming")]
use crate::streaming::reliability::StreamingTerminalInvariant;
use crate::timing::phase::{RetireError, RetireOutcome, SessionEnd, SessionRetirement};
use crate::timing::scheduler::{ClockTaskScheduler, LocalTaskScheduler};
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::exchange::credit::TurnIssueRefusal;
use {
    aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata,
    aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata,
};

use crate::scheduling::session::SessionGuard;
use placement::{AwaitedPlacement, CreditPlacement, ResponseRelay, TurnPlacement};

/// Boxed `!Send` completion future returned by a workload callback.
///
/// The future may borrow the settled credit and outcome it was handed, so its
/// lifetime is tied to the callback's arguments rather than to `'static`.
pub type CompletionTask<'a> = Pin<Box<dyn Future<Output = ()> + 'a>>;

/// Completion callback installed for one issued turn.
///
/// The settled [`IssuedCredit`] and [`TurnDispatchOutcome`] are lent to the
/// callback, not handed over: the runtime keeps ownership so the detached
/// terminal record processors can borrow the same values after the workload's
/// credit return has run, without deep-cloning the reply text and capture.
/// A callback that must retain them past its own return clones explicitly.
pub type CompletionHandler = Box<
    dyn for<'a> FnOnce(&'a IssuedCredit, &'a TurnDispatchOutcome) -> CompletionTask<'a> + 'static,
>;

/// First-token callback installed for one issued turn.
///
/// Admission policies use this edge to release prefill capacity while the
/// request continues decoding. The terminal callback remains responsible for
/// the no-token fallback.
pub type FirstTokenHandler = Box<dyn Fn(i64) + 'static>;

/// Convert an authored trace timestamp (milliseconds) to integer nanoseconds,
/// for computing the fixed-schedule replay send offset.
///
/// `turn.timestamp_ms` is the raw trace value, not rebased by
/// `FixedSchedule::schedule_zero_ms` or the run's `start_ns`: the resulting
/// `schedule_offset_ns` therefore differs from Python's schedule-zero-relative
/// offset by that constant. This is intentional and harmless -- the injected
/// `replay_sched_lag_*` family anchors every offset to the run's minimum
/// before deriving percentiles (`accumulator.rs`'s `inject_replay_sched_lag`),
/// which cancels any constant shift shared by every request in the run.
///
/// Mirrors `fixed_schedule::milliseconds_to_ns` but returns `None` rather than
/// `Result` on an out-of-range value: an unreachable trace timestamp here
/// means the offset is best left absent rather than failing an in-flight
/// issuance the schedule validation pass already accepted.
pub fn schedule_timestamp_ns(timestamp_ms: f64) -> Option<i64> {
    if !timestamp_ms.is_finite() {
        return None;
    }
    let nanoseconds = timestamp_ms * 1_000_000.0;
    if nanoseconds < i64::MIN as f64 || nanoseconds >= i64::MAX as f64 {
        return None;
    }
    Some(nanoseconds.round_ties_even() as i64)
}

/// Optional external admission gate layered above ordinary stop conditions.
/// Adaptive-scale implements this seam so a terminal controller immediately
/// blocks root and continuation issuance while in-flight dispatches drain.
pub trait IssuanceGate {
    /// Whether another turn may be issued.
    fn can_issue(&self) -> bool;
}

/// Retain the genuine dispatch result after its response has settled.
pub async fn retain_settled_dispatch<T>(
    dispatch: impl std::future::Future<Output = Result<T>>,
    uuid: Uuid,
    observer: &dyn RequestObserver,
    cancellation: CancellationToken,
) -> Result<Option<T>> {
    tokio::pin!(dispatch);
    tokio::select! {
        biased;
        result = &mut dispatch => result.map(Some),
        () = cancellation.cancelled() => {
            if observer.is_response_settled(uuid) {
                dispatch.await.map(Some)
            } else {
                Ok(None)
            }
        },
    }
}

/// Run the actual response-settled cancellation boundary for an external native proof.
#[cfg(any(test, feature = "test-util"))]
pub async fn retain_settled_dispatch_for_probe<T>(
    dispatch: impl std::future::Future<Output = Result<T>>,
    uuid: Uuid,
    observer: &dyn RequestObserver,
    cancellation: CancellationToken,
) -> Result<Option<T>> {
    retain_settled_dispatch(dispatch, uuid, observer, cancellation).await
}

/// Retains the actual issuer-side credit return reader and phase attachments.
#[cfg(any(test, feature = "test-util"))]
pub struct CreditReturnDemuxProbe(Rc<CreditReturnDemux>);

#[cfg(any(test, feature = "test-util"))]
impl CreditReturnDemuxProbe {
    /// Construct the actual demultiplexer over the supplied dispatcher.
    pub fn new(dispatcher: Rc<dyn TurnDispatcher>) -> Self {
        Self(CreditReturnDemux::new(dispatcher))
    }

    /// Attach the supplied actual phase runtime.
    pub fn attach(&self, runtime: Rc<ScheduledRuntime>) {
        self.0.attach(runtime);
    }

    /// Detach the supplied actual phase runtime.
    pub fn detach(&self, runtime: &Rc<ScheduledRuntime>) {
        self.0.detach(runtime);
    }
}

#[cfg(any(test, feature = "test-util"))]
impl ScheduledRuntime {
    /// Enable the original runtime's credit-dispatch path.
    pub fn enable_credit_dispatch_for_probe(&self) -> Result<()> {
        self.enable_credit_dispatch()
    }

    /// Cancel the original runtime's outstanding credits.
    pub fn cancel_outstanding_credits_for_probe(&self) {
        self.cancel_outstanding_credits();
    }
}

/// Transport/backend seam consumed by scheduled multi-turn workloads.
///
/// The current online implementation adapts `TransportSink`, which remains a
/// normal `RequestSink<Request>`. An offline engine or another endpoint
/// dialect implements this trait once; request-rate, user-centric, and
/// fixed-schedule policy stays unchanged.
#[async_trait(?Send)]
pub trait TurnDispatcher {
    /// Await this dispatcher's stable report cohort after execution processing.
    /// Alternate dispatchers with no independent report owner have no tail.
    async fn finish_reports(&self) -> Result<()> {
        Ok(())
    }

    /// Release backend-owned state after a session's last in-flight turn settles.
    /// Backends without session state keep the no-op default.
    fn close_session(&self, _session_id: &str) {}

    /// The phase itself cancelled this admitted turn (grace expiry, run
    /// cancellation). Like the oracle's phase-cancelled credit
    /// it produces no record, so a backend
    /// that retains per-request measurement drops it here. A workload's own
    /// per-request cancellation never reaches this hook: it settles as a
    /// recorded cancelled request. Backends retaining nothing keep the no-op.
    fn discard_turn(&self, _turn_uuid: Uuid) {}

    /// Link an admitted physical retry to its previous request, without wire headers.
    fn record_retry_link(&self, _uuid: Uuid, _retry_of: Uuid) {}

    /// Whether this backend can emit endpoint-normalized frames before terminal.
    fn supports_response_streaming(&self) -> bool {
        false
    }

    /// Whether this backend reports the captured client HTTP start through the
    /// `_with_start` dispatch methods before sending. A workload that anchors
    /// dispatch edges to that boundary must keep its issue-time scheduling when
    /// this is false.
    fn supports_transport_start(&self) -> bool {
        false
    }

    /// Resolve report dimensions using the same backend selection that dispatch
    /// will apply. Alternate backends may omit dimensions explicitly.
    fn inference_dimensions(&self, _turn: &TurnToSend) -> ModelEndpoint {
        ModelEndpoint::default()
    }

    /// Dispatch one fully materialized turn. `on_first_token` receives the
    /// backend's TTFT delta in nanoseconds exactly once when a token arrives.
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome>;

    /// Dispatch one turn while reporting the captured client HTTP start before
    /// the request is sent. Backends that cannot observe it keep the no-start
    /// default.
    async fn dispatch_turn_with_start(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        _on_transport_start: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        self.dispatch_turn(turn, observer, on_first_token).await
    }

    /// Dispatch while retaining any endpoint-owned cancellation operation
    /// through cleanup. `None` means cancellation won before response settlement.
    /// Once post-response accounting begins, retain the real dispatch outcome.
    async fn dispatch_turn_cancellable(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<Option<TurnDispatchOutcome>> {
        let uuid = turn.uuid;
        let dispatch = self.dispatch_turn(turn, observer, on_first_token);
        retain_settled_dispatch(dispatch, uuid, observer, cancellation).await
    }

    /// Cancellable dispatch with the captured client HTTP-start observation.
    async fn dispatch_turn_cancellable_with_start(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        _on_transport_start: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<Option<TurnDispatchOutcome>> {
        self.dispatch_turn_cancellable(turn, observer, on_first_token, cancellation)
            .await
    }

    /// Dispatch while emitting live endpoint-normalized response frames.
    ///
    /// Terminal-only backends inherit a fail-closed default instead of
    /// silently buffering a requested stream.
    async fn dispatch_turn_streaming(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _responses: &dyn TurnResponseObserver,
    ) -> Result<TurnDispatchOutcome> {
        Err(anyhow!(
            "selected turn dispatcher does not support true response streaming"
        ))
    }

    /// Cancellation-aware streaming dispatch. Terminal-only implementations
    /// inherit the same cancellation behavior as ordinary dispatch.
    async fn dispatch_turn_streaming_cancellable(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        responses: &dyn TurnResponseObserver,
        cancellation: CancellationToken,
    ) -> Result<Option<TurnDispatchOutcome>> {
        let uuid = turn.uuid;
        let dispatch = self.dispatch_turn_streaming(turn, observer, on_first_token, responses);
        retain_settled_dispatch(dispatch, uuid, observer, cancellation).await
    }

    /// Streaming dispatch with the captured client HTTP-start observation.
    async fn dispatch_turn_streaming_with_start(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        responses: &dyn TurnResponseObserver,
        _on_transport_start: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        self.dispatch_turn_streaming(turn, observer, on_first_token, responses)
            .await
    }

    /// Cancellable streaming dispatch with the captured client HTTP-start
    /// observation.
    async fn dispatch_turn_streaming_cancellable_with_start(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        responses: &dyn TurnResponseObserver,
        _on_transport_start: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<Option<TurnDispatchOutcome>> {
        self.dispatch_turn_streaming_cancellable(
            turn,
            observer,
            on_first_token,
            responses,
            cancellation,
        )
        .await
    }

    /// This dispatcher's issuer-side seam of the centralized credit protocol
    /// (`--dispatch centralized`), or `None` for a dispatcher that only
    /// resolves one future per request.
    fn credit_transport(&self) -> Option<&dyn TurnCreditTransport> {
        None
    }

    /// Worker-scope retained-memory census at the run's admission/final idle
    /// points. The scheduled engine runs every worker on one reactor, so this
    /// is one synchronous walk of dispatcher-retained worker state, never a
    /// hot-path scan. Implementations label shared, root-owned structures
    /// (the resident dataset, compiled programs) instead of re-claiming them,
    /// so worker scopes never double-count the root census's bytes. The
    /// default declares no worker-local census targets: an empty result means
    /// "no declared census targets", never proof of zero actual workers or of
    /// complete worker coverage — coverage lists the `WorkerStatics` class
    /// absent unless a worker actually answered.
    fn worker_memory_census(
        &self,
    ) -> Vec<crate::scheduling::memory_inventory::MemoryWorkerCensusEntry> {
        Vec::new()
    }
}

/// An accepted execution failure retains its original operation timeline.
#[derive(Debug)]
pub struct OperationDispatchFailure {
    pub message: String,
    pub start_ns: i64,
    pub end_ns: i64,
    pub terminal: ReplayTerminalStatus,
    pub context_overflow: bool,
}

impl std::fmt::Display for OperationDispatchFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

/// Whether a settled turn reaches the terminal record processors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TerminalRecording {
    /// An ordinary terminal outcome: recorded.
    Recorded,
    /// Cancelled by the phase itself (grace expiry, run cancel): the oracle
    /// returns such a credit without a record.
    Discarded,
}

/// How one turn is being settled: what the ledger records, who decided it, and
/// the witness that disarms exactly once at the final recording decision.
///
/// Grouped so settlement takes one description instead of three positional
/// arguments that always travel together.
struct Settlement<'a> {
    recording: TerminalRecording,
    origin: DispositionOrigin,
    unsettled: &'a mut UnsettledTurn,
}

/// Discard an admitted turn if its owning task never reaches a final recording
/// decision. Construct before spawning so cancellation before first poll is
/// covered too.
///
/// A discarded disposition disarms the witness before its completion callback.
/// A recorded disposition is emitted only after that callback finishes and its
/// record processing has an independent owner, so an earlier abort truthfully
/// becomes a dropped, discarded settlement instead of claiming a public record
/// that was never handed off.
struct UnsettledTurn {
    runtime: Rc<ScheduledRuntime>,
    turn_uuid: Uuid,
    /// Private-ledger origin recorded when settlement never completes.
    dropped_origin: DispositionOrigin,
    /// Genuine terminal once settlement has an outcome, including when its
    /// completion callback is later aborted.
    terminal: Option<ReplayTerminalStatus>,
    /// The turn's one final disposition has been recorded and its capture
    /// cleanup or record-processing ownership has been settled.
    is_disposed: bool,
    is_settled: bool,
}

impl UnsettledTurn {
    fn new(
        runtime: Rc<ScheduledRuntime>,
        turn_uuid: Uuid,
        dropped_origin: DispositionOrigin,
    ) -> Self {
        Self {
            runtime,
            turn_uuid,
            dropped_origin,
            terminal: None,
            is_disposed: false,
            is_settled: false,
        }
    }

    /// Settlement reached its final disposition; a later drop must neither
    /// contradict it nor repeat capture cleanup.
    fn mark_disposed(&mut self) {
        self.is_disposed = true;
    }

    fn mark_settled(&mut self) {
        // Borrow the whole witness: a direct field assignment lets the async
        // closure capture only that field and drop this guard before spawning.
        self.is_settled = true;
    }
}

impl Drop for UnsettledTurn {
    fn drop(&mut self) {
        if self.is_settled || self.is_disposed {
            return;
        }
        // No final disposition was reached, so no record processor owns this
        // turn. Record the omission before releasing the capture's side tables.
        self.runtime.record_disposition(
            self.turn_uuid,
            TerminalRecording::Discarded,
            self.dropped_origin,
            self.terminal,
        );
        self.runtime.dispatcher.discard_turn(self.turn_uuid);
    }
}

/// Releases one credit processor's final-drain obligation even if its task
/// unwinds. The task is detached, so no per-request `JoinHandle` is retained.
struct CreditRecordProcessingCompletion(Rc<ScheduledRuntime>);

impl Drop for CreditRecordProcessingCompletion {
    fn drop(&mut self) {
        let active = self.0.credit_record_processing_active.get();
        debug_assert!(active > 0);
        self.0.credit_record_processing_active.set(active - 1);
        if active == 1 {
            self.0.credit_record_processing_idle.notify_waiters();
        }
    }
}

/// The issuer-side seam of the centralized credit protocol.
///
/// After Python's `StickyCreditRouter::send_credit`: the issuer routes one
/// credit and returns to scheduling; the worker that owns it reports back out
/// of band. The turn's own capabilities — per-turn cancellation and live
/// response observation — travel with the credit to that worker.
#[async_trait(?Send)]
pub trait TurnCreditTransport {
    /// Route one credit and return immediately. Failing here means no worker
    /// took the credit, so the caller — not this transport — settles it.
    fn send_credit(
        &self,
        turn: TurnToSend,
        cancellation: CreditCancellation,
        responses: CreditResponses,
    ) -> Result<()>;

    /// Receive the next out-of-band worker report, or `None` once no worker
    /// can report again.
    ///
    /// The stream is shared by every phase of the run and has exactly one
    /// reader, the run's `CreditReturnDemux`; a second concurrent caller
    /// would receive reports for credits it never routed.
    ///
    /// This issuer-side seam has no typed transport-fault channel. EOF settles
    /// outstanding attached-phase credits, but the final report-seal owner is
    /// solely responsible for distinguishing a lost transport from clean EOF.
    async fn next_credit_report(&self) -> Option<TurnCreditReport>;

    /// Ask every worker to abandon the credits it holds; each is still
    /// returned with a cancelled terminal.
    fn cancel_credits(&self);

    /// Execution workers the backing placement has lost unexpectedly, counted
    /// monotonically for the whole run.
    fn local_worker_losses(&self) -> u64;
}

/// One worker's out-of-band report about a credit the issuer routed to it.
///
/// The transport-neutral projection of
/// [`WorkerCreditReport`](aiperf_core::request_execution::dispatch::WorkerCreditReport), after
/// Python's `WorkerToRouterMessage`. Reports for every outstanding credit are
/// interleaved on one stream, so each carries the request `uuid`; per-credit
/// ordering is preserved, so `FirstToken` always precedes `CreditReturn`.
pub struct TurnCreditReport {
    /// Request this report belongs to.
    pub uuid: Uuid,
    /// What the worker observed.
    pub kind: TurnCreditReportKind,
    /// Whether a worker delivered this report or local recovery synthesized it.
    pub origin: CreditReportOrigin,
}

/// The kinds of report a worker sends back about a credit.
pub enum TurnCreditReportKind {
    /// First token observed, in nanoseconds since dispatch start.
    FirstToken(i64),
    /// The credit is returned with its terminal result. Always last for a uuid.
    CreditReturn(Box<Result<TurnDispatchOutcome>>),
    /// The worker cancelled the credit before a terminal transport result.
    Cancelled,
    /// Fatal execution delivery failure, not an inference/provider terminal.
    ExecutionDeliveryFailed(aiperf_core::request_execution::dispatch::RequestReportError),
}

/// The run's single reader of a dispatcher's credit-return stream.
///
/// A dispatcher's [`TurnCreditTransport`] carries one interleaved return
/// stream for the whole run, and phases overlap on it under a seamless
/// handoff, so the stream has exactly one reader. Each report is routed to the
/// attached phase whose outstanding set holds its uuid. A phase attaches
/// before it routes its first credit and detaches only after its drain barrier
/// has settled every credit it routed, so every legitimate report finds its
/// owner. Reports route in stream order; terminal callbacks enter the counted
/// ready queue independently so one yielding callback cannot block the reader.
/// The reader runs while at least one phase is attached and stops when the last
/// detaches or the demux is dropped; it holds the demux weakly. A reader that finished on
/// its own (its stream ended, or a report handler panicked) is restarted by
/// the next attach. When the stream ends, every phase attached at that moment
/// settles its outstanding credits locally and latches a fatal error, since no
/// worker can return them.
pub struct CreditReturnDemux {
    dispatcher: Rc<dyn TurnDispatcher>,
    /// Attached phases in attach order; at most the phases that overlap.
    phases: RefCell<Vec<Rc<ScheduledRuntime>>>,
    reader: RefCell<Option<tokio::task::JoinHandle<()>>>,
}

impl CreditReturnDemux {
    /// A demux over `dispatcher`'s credit-return stream, with no reader until
    /// the first phase attaches.
    pub fn new(dispatcher: Rc<dyn TurnDispatcher>) -> Rc<Self> {
        Rc::new(Self {
            dispatcher,
            phases: RefCell::new(Vec::new()),
            reader: RefCell::new(None),
        })
    }

    /// Route reports for `runtime`'s credits to it, starting the run's reader
    /// when none is running, including one that has finished (its stream
    /// ended, or a report handler panicked). Call before `runtime` routes its
    /// first credit.
    pub fn attach(self: &Rc<Self>, runtime: Rc<ScheduledRuntime>) {
        {
            let mut phases = self.phases.borrow_mut();
            if phases.iter().any(|phase| Rc::ptr_eq(phase, &runtime)) {
                return;
            }
            phases.push(runtime);
        }
        let mut reader = self.reader.borrow_mut();
        if reader
            .as_ref()
            .is_none_or(tokio::task::JoinHandle::is_finished)
        {
            *reader = Some(tokio::task::spawn_local(Self::read(
                Rc::downgrade(self),
                self.dispatcher.clone(),
            )));
        }
    }

    /// Stop routing to `runtime`. Call only after its drain barrier, when it
    /// owns no outstanding credit. Stops the reader once no phase is attached.
    pub fn detach(&self, runtime: &Rc<ScheduledRuntime>) {
        let is_empty = {
            let mut phases = self.phases.borrow_mut();
            phases.retain(|phase| !Rc::ptr_eq(phase, runtime));
            phases.is_empty()
        };
        if is_empty && let Some(reader) = self.reader.borrow_mut().take() {
            reader.abort();
        }
    }

    /// The attached phase that routed `uuid`, cloned out so no borrow of the
    /// phase list is held while its report is handled.
    fn owner_of(&self, uuid: Uuid) -> Option<Rc<ScheduledRuntime>> {
        let phases = self.phases.borrow();
        let mut owners = phases.iter().filter(|phase| phase.owns_credit(uuid));
        let owner = owners.next().cloned();
        debug_assert!(
            owners.next().is_none(),
            "credit {uuid} is outstanding in two attached phases"
        );
        owner
    }

    /// The reader loop. Holds the demux weakly, so dropping the demux is what
    /// ends the run's routing, not this task.
    async fn read(demux: std::rc::Weak<Self>, dispatcher: Rc<dyn TurnDispatcher>) {
        let Some(transport) = dispatcher.credit_transport() else {
            return;
        };
        while let Some(report) = transport.next_credit_report().await {
            let Some(demux_ref) = demux.upgrade() else {
                return;
            };
            let owner = demux_ref.owner_of(report.uuid);
            drop(demux_ref);
            let Some(owner) = owner else {
                // Owned by no attached phase: a duplicate report, or one for a
                // credit already settled by the routing-failure path. Neither
                // should happen; dropping it is the only safe response. A late
                // first token is benign, a terminal report is not.
                if matches!(report.kind, TurnCreditReportKind::FirstToken(_)) {
                    tracing::debug!(uuid = %report.uuid, "first token for no attached phase");
                } else {
                    tracing::warn!(uuid = %report.uuid, "terminal credit report for no attached phase");
                }
                continue;
            };
            owner.handle_credit_report(report);
        }
        // End of stream: no worker can report again. Every credit an attached
        // phase still holds would otherwise keep its drain enrolment forever
        // and park that phase's `wait_idle` barrier, so each phase settles
        // them locally and fails closed instead of exiting silently.
        let Some(demux_ref) = demux.upgrade() else {
            return;
        };
        let phases = demux_ref.phases.borrow().clone();
        drop(demux_ref);
        for phase in phases {
            phase.close_credit_reports();
        }
    }
}

impl Drop for CreditReturnDemux {
    fn drop(&mut self) {
        if let Some(reader) = self.reader.get_mut().take() {
            reader.abort();
        }
    }
}

// `TurnRecordProcessor` is boundary-owned — it only names `IssuedCredit` and
// `TurnDispatchOutcome`, both in `aiperf_core::model::exchange` — so crates below
// `aiperf-engine` (e.g. `aiperf-workloads`) can implement it without
// depending on this crate. This re-export keeps the
// `crate::scheduling::scheduled::TurnRecordProcessor` path resolving unchanged.
use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;

/// Synchronous per-turn lifecycle seam for phase/accounting policy.
///
/// Issuance is observed before the dispatch task is spawned, preserving the
/// freeze-before-return protocol even when a workload finishes scheduling
/// before that task receives its first poll. Calls are synchronous and issuer-local.
/// Credit placement handles first tokens inline in the return reader and terminal
/// calls in independent settlement tasks, preserving per-credit report order.
/// Implementations must not block or await.
pub trait TurnLifecycleObserver {
    /// Observe one accepted turn before asynchronous backend dispatch begins.
    /// Return `false` to reject a stale scheduled turn before dispatch.
    fn on_issue(&self, turn: &TurnToSend) -> bool;

    /// Whether this observer's actual phase has stopped admitting root work.
    /// Arbitrary non-phase refusal observers leave this false.
    fn has_phase_ended(&self) -> bool {
        false
    }

    /// Query the actual phase's child stop policy without admitting a turn.
    /// Non-phase observers add no phase-lifecycle restriction.
    fn can_send_child_turn(&self) -> bool {
        true
    }

    /// The workload ended issuance ([`ScheduledRuntime::finish_issuance`]):
    /// nothing more will be sent, and requests already in flight should be
    /// drained without a grace deadline. Non-phase observers ignore it.
    fn on_issuance_finished(&self) {}

    /// Observe the first meaningful token for an active request.
    fn on_first_token(&self, uuid: Uuid);

    /// Observe terminal dispatch, including synthesized failure outcomes.
    fn on_terminal(&self, credit: &IssuedCredit, outcome: &TurnDispatchOutcome);

    /// Observe a session opened through [`ScheduledRuntime::open_session`].
    ///
    /// The phase tracker brackets the session as branch work so phase
    /// completion waits for its retirement. The default is a no-op for
    /// runtimes with no phase observer (eval trials).
    fn on_session_opened(&self) {}

    /// Observe a root session admitted without a wire by its workload.
    /// This event is statistical only; it grants no admission or resource credit.
    fn on_root_session_started(&self, _session_id: &str) {}

    /// Observe a root conversation that ends before its authored final turn
    /// because one of its turns was truncated at the output-token cap.
    ///
    /// `skipped_turns` counts the authored turns the conversation will never
    /// send. The default is a no-op for runtimes with no phase observer.
    fn on_conversation_ended_on_truncation(&self, _skipped_turns: u64) {}

    /// Admit one independently owned tree without manufacturing a request.
    fn on_tree_owner_admitted(
        &self,
        _remaining_root_turns: u64,
    ) -> Result<(), crate::timing::phase::PhaseProgressError> {
        Ok(())
    }

    /// Retire a tree after every member and pending dispatch has settled.
    fn on_tree_owner_retired(
        &self,
        _retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        Ok(RetireOutcome::default())
    }

    /// Acquire root owner liveness without changing its owed wire turns.
    fn on_owner_session_opened(&self) -> Result<(), crate::timing::phase::PhaseProgressError> {
        Ok(())
    }

    /// Mirror an additional physical reservation for retry or recovery work
    /// before admission.
    fn on_retry_reserved(&self) -> Result<(), crate::timing::phase::PhaseProgressError> {
        Ok(())
    }

    /// Roll back a physical auxiliary try that was refused before dispatch.
    fn on_retry_released(&self) -> Result<(), crate::timing::phase::PhaseProgressError> {
        Ok(())
    }

    /// Retire a root owner whose physical returns do not close the session.
    fn on_owner_session_retired(
        &self,
        retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        self.on_session_retired(retirement)
    }

    /// Retire one session opened through [`ScheduledRuntime::open_session`].
    ///
    /// Runs exactly once per session, on whichever side is last (explicit
    /// close, last settlement, or the abort-path drop). The default is a no-op
    /// for runtimes with no phase observer.
    fn on_session_retired(
        &self,
        _retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        Ok(RetireOutcome::default())
    }
}

/// One turn's expected and observed timing, all offsets relative to run start.
///
/// The two identity columns are capture-gated: a phase whose consumers key the
/// rows by [`Self::uuid`] and turn index alone (every production pipeline —
/// the `issued_times` projection and the schedule fidelity analysis) disables
/// them with `with_timing_record_identities(false)`. They are copied out of
/// the turn, one pair per issued turn, and the rows are retained for the whole
/// run, so leaving them on costs two heap copies per request that grow with
/// run length and are never read. `None` means "not captured", never "empty".
#[derive(Clone, Debug, Serialize)]
pub struct TurnTimingRecord {
    /// Request UUID shared with the aggregate collector.
    pub uuid: Uuid,
    /// Template id; `None` when per-turn identities were not captured.
    pub conversation_id: Option<String>,
    /// Runtime session id; `None` when per-turn identities were not captured.
    pub x_correlation_id: Option<String>,
    /// Simulated user id for user-centric runs; absent for fixed schedule.
    pub user_id: Option<u64>,
    /// Zero-based turn index.
    pub turn_index: usize,
    /// Number of turns planned for this runtime session.
    pub num_turns: usize,
    /// Ideal scheduler target relative to run start; may be negative for trace
    /// timestamps before a manually selected zero.
    pub scheduled_offset_ns: i64,
    /// Actual issuer time relative to run start.
    pub issued_offset_ns: i64,
    /// Backend dispatch start relative to run start.
    pub dispatch_start_offset_ns: Option<i64>,
    /// First output token time relative to run start.
    pub first_token_offset_ns: Option<i64>,
    /// Backend-reported TTFT delta.
    pub ttft_ns: Option<i64>,
    /// Terminal time relative to run start.
    pub terminal_offset_ns: Option<i64>,
    /// Terminal status, once known.
    pub terminal_status: Option<ReplayTerminalStatus>,
}

/// Aggregate schedule fidelity derived from [`TurnTimingRecord`] entries.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ScheduleTimingAnalysis {
    /// Number of issued turns.
    pub issued_turns: usize,
    /// Number of turns observed before their scheduler target. This should be 0.
    pub early_turns: usize,
    /// Mean non-negative issue lateness in milliseconds.
    pub mean_issue_lateness_ms: f64,
    /// Maximum issue lateness in milliseconds.
    pub max_issue_lateness_ms: f64,
    /// Mean backend TTFT in milliseconds over turns with a first token.
    pub mean_ttft_ms: Option<f64>,
    /// Maximum backend TTFT in milliseconds over turns with a first token.
    pub max_ttft_ms: Option<f64>,
}

/// Adaptive user-pool snapshot included in user-centric reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct UserControlSnapshot {
    /// Current requested user target.
    pub target_value: usize,
    /// Users currently present in the pool.
    pub actual_value: usize,
    /// Alias of `actual_value`, matching the adaptive-control vocabulary.
    pub active_users: usize,
    /// Excess users draining after a scale-down.
    pub retiring_users: usize,
    /// Retired users force-cancelled by control policy.
    pub cancelled: usize,
}

/// Complete result of a scheduled workload: aggregate inference metrics plus
/// schedule-level evidence used to verify timing policy.
#[derive(Debug, Serialize)]
pub struct ScheduledRunReport {
    /// Workload strategy name.
    pub strategy: String,
    /// Standard AIPerf request/throughput/latency report.
    pub performance: TraceSimulationReport,
    /// Native typed distributions, sweeps, and derived metrics.
    pub native_metrics: AccumulatorSummary,
    /// Derived schedule fidelity statistics.
    pub schedule_timing: ScheduleTimingAnalysis,
    /// Per-turn expected and observed timing.
    pub turns: Vec<TurnTimingRecord>,
    /// User-pool control state for user-centric runs.
    pub user_control: Option<UserControlSnapshot>,
    /// Workload branch counters frozen after phase work has drained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_stats: Option<aiperf_core::model::report::report_output::BranchStats>,
    /// Session retirement faults; nonzero marks the run's session accounting
    /// incomplete. A drop/backstop-path fault is counted here because no
    /// caller can receive it; a close-path fault is counted once and also
    /// returned to the closer.
    pub session_retire_errors: u64,
}

struct TimingRecorder {
    records: Vec<TurnTimingRecord>,
    capture_records: bool,
    capture_identities: bool,
    issued_turns: usize,
    early_turns: usize,
    lateness_sum_ns: i128,
    max_lateness_ns: i64,
    ttft_sum_ns: i128,
    max_ttft_ns: i64,
    ttft_count: usize,
}

impl Default for TimingRecorder {
    fn default() -> Self {
        Self {
            records: Vec::new(),
            capture_records: true,
            capture_identities: true,
            issued_turns: 0,
            early_turns: 0,
            lateness_sum_ns: 0,
            max_lateness_ns: 0,
            ttft_sum_ns: 0,
            max_ttft_ns: 0,
            ttft_count: 0,
        }
    }
}

impl TimingRecorder {
    fn begin(
        &mut self,
        turn: &TurnToSend,
        user_id: Option<u64>,
        start_ns: i64,
        scheduled_ns: i64,
        issued_ns: i64,
    ) -> usize {
        let index = self.issued_turns;
        self.issued_turns += 1;
        let scheduled_offset_ns = scheduled_ns.saturating_sub(start_ns);
        let issued_offset_ns = issued_ns.saturating_sub(start_ns);
        let raw_lateness = issued_offset_ns - scheduled_offset_ns;
        if raw_lateness < 0 {
            self.early_turns += 1;
        }
        let lateness = raw_lateness.max(0);
        self.lateness_sum_ns += i128::from(lateness);
        self.max_lateness_ns = self.max_lateness_ns.max(lateness);
        if self.capture_records {
            let (conversation_id, x_correlation_id) = if self.capture_identities {
                (
                    Some(turn.conversation_id.clone()),
                    Some(turn.x_correlation_id.clone()),
                )
            } else {
                (None, None)
            };
            self.records.push(TurnTimingRecord {
                uuid: turn.uuid,
                conversation_id,
                x_correlation_id,
                user_id,
                turn_index: turn.turn_index,
                num_turns: turn.num_turns,
                scheduled_offset_ns,
                issued_offset_ns,
                dispatch_start_offset_ns: None,
                first_token_offset_ns: None,
                ttft_ns: None,
                terminal_offset_ns: None,
                terminal_status: None,
            });
        }
        index
    }

    fn first_token(&mut self, index: usize, at_ns: i64, start_ns: i64, ttft_ns: i64) {
        let ttft_ns = ttft_ns.max(0);
        if self.capture_records {
            if let Some(record) = self.records.get_mut(index)
                && record.first_token_offset_ns.is_none()
            {
                self.ttft_sum_ns += i128::from(ttft_ns);
                self.max_ttft_ns = self.max_ttft_ns.max(ttft_ns);
                self.ttft_count += 1;
                record.first_token_offset_ns = Some(at_ns.saturating_sub(start_ns));
                record.ttft_ns = Some(ttft_ns);
            }
        } else {
            self.ttft_sum_ns += i128::from(ttft_ns);
            self.max_ttft_ns = self.max_ttft_ns.max(ttft_ns);
            self.ttft_count += 1;
        }
    }

    fn terminal(&mut self, index: usize, outcome: &TurnDispatchOutcome, start_ns: i64) {
        if let Some(record) = self.records.get_mut(index) {
            record.dispatch_start_offset_ns = Some(outcome.start_ns.saturating_sub(start_ns));
            record.terminal_offset_ns = Some(outcome.end_ns.saturating_sub(start_ns));
            record.terminal_status = Some(outcome.terminal);
        }
    }

    fn analysis(&self) -> ScheduleTimingAnalysis {
        if self.issued_turns == 0 {
            return ScheduleTimingAnalysis::default();
        }
        ScheduleTimingAnalysis {
            issued_turns: self.issued_turns,
            early_turns: self.early_turns,
            mean_issue_lateness_ms: self.lateness_sum_ns as f64
                / self.issued_turns as f64
                / 1_000_000.0,
            max_issue_lateness_ms: self.max_lateness_ns as f64 / 1_000_000.0,
            mean_ttft_ms: (self.ttft_count > 0)
                .then_some(self.ttft_sum_ns as f64 / self.ttft_count as f64 / 1_000_000.0),
            max_ttft_ms: (self.ttft_count > 0).then_some(self.max_ttft_ns as f64 / 1_000_000.0),
        }
    }
}

/// Shared facilities injected into a [`Workload`].
/// Workload-installed captured client HTTP-start observer.
pub type TransportStartObserver = Rc<dyn Fn(Uuid, i64)>;

/// Shared slot holding the workload's optional start observer.
type TransportStartObserverSlot = Rc<RefCell<Option<TransportStartObserver>>>;

pub struct ScheduledRuntime {
    identity_scope: RefCell<aiperf_core::dispatch::identity::IdentityScope>,
    identity_started: Cell<bool>,
    next_owner_identity: Cell<u64>,
    child_identity_counters: RefCell<FxHashMap<String, u64>>,
    identity_basis: Cell<crate::multiturn::IdentityBasis>,
    clock: Rc<dyn Clock>,
    start_ns: i64,
    phase_start_ns: Cell<i64>,
    scheduler: Rc<ClockTaskScheduler>,
    dispatcher: Rc<dyn TurnDispatcher>,
    collector: Rc<CollectorObserver>,
    /// Measurement sink fed this phase's own issue-time dimensions and
    /// terminal response facts ([`RequestObserver::register_metadata`],
    /// [`RequestObserver::record_response`]). Injected by the engine, which
    /// also owns its finalization; it is normally a delegate of `observer`.
    measurement: Rc<dyn RequestObserver>,
    observer: Rc<dyn RequestObserver>,
    /// Per-turn captured client HTTP-start observation.
    ///
    /// The workload installs one callback; the dispatch placement reports each
    /// captured start to it through [`Self::report_transport_start`]. Kept as a
    /// shared cell so the setter and the report path see the same slot.
    transport_start_observer: TransportStartObserverSlot,
    recorder: Rc<RefCell<TimingRecorder>>,
    stop: StopConfig,
    stop_checker: StopChecker,
    counter: RefCell<CreditCounter>,
    /// Monotonic allocator for external session ordinals.
    ///
    /// A dedicated counter, not the lifetime map's `len()`: the map can then
    /// hold only ACTIVE sessions without changing any ordinal, and removing an
    /// entry never reuses or reorders an ordinal.
    next_session_number: Cell<u64>,
    /// Ordinal of each session with at least one turn still in flight.
    ///
    /// Removed on the session's final turn, so this map is bounded by
    /// concurrency rather than by run length.
    active_session_numbers: RefCell<FxHashMap<String, u64>>,
    /// Root owner identities suppress physical-final map cleanup until retirement.
    owner_sessions: RefCell<rustc_hash::FxHashSet<String>>,
    tree_owners: RefCell<FxHashMap<Uuid, std::rc::Weak<tree_owner::TreeOwnerState>>>,
    tree_member_owners: RefCell<FxHashMap<String, Uuid>>,
    /// Ordinal reported for the most recent admitted issuance.
    ///
    /// Fixed size, and the only way an out-of-crate test can observe the
    /// externally supplied streaming ordinal, which is deliberately never
    /// inserted into `active_session_numbers`.
    last_session_number: Cell<Option<u64>>,
    stop_reached: Notify,
    enforce_stop: bool,
    /// Workload-declared end of issuance ([`ScheduledRuntime::finish_issuance`]).
    is_issuance_finished: Cell<bool>,
    needs_agent_request_reservation: Cell<bool>,
    issuance_gate: Option<Rc<dyn IssuanceGate>>,
    credit_latency_enabled: Cell<bool>,
    cancellation_policy: RefCell<Option<Box<dyn CancellationPolicy>>>,
    policy_phase: Phase,
    url_selector: RefCell<Option<Box<dyn UrlSelector>>>,
    session_url_indices: RefCell<FxHashMap<String, u32>>,
    /// Terminal record processors, snapshotted as one shared list.
    ///
    /// Every recorded turn hands the list to its processor task, so a plain
    /// `Vec` clone here would allocate once per request. The list is fixed
    /// before traffic starts, so a shared `Rc` makes that handoff a refcount
    /// bump instead.
    record_processors: RefCell<Rc<Vec<Rc<dyn TurnRecordProcessor>>>>,
    turn_lifecycle_observer: RefCell<Option<Rc<dyn TurnLifecycleObserver>>>,
    record_processor_tasks: RefCell<Vec<tokio::task::JoinHandle<()>>>,
    /// Credit processors detached without per-request handle retention. The
    /// final drain waits on this counter instead of a run-length handle vector.
    credit_record_processing_active: Cell<usize>,
    credit_record_processing_idle: Notify,
    record_processor_errors: RefCell<Vec<String>>,
    parallel_report_reduction: Cell<bool>,
    /// How admitted turns reach the backend: one awaited future per request,
    /// or credits routed through the dispatcher's credit transport.
    placement: RefCell<Rc<dyn TurnPlacement>>,
    local_measurement_discarded: Cell<bool>,
    outstanding_credits: RefCell<FxHashMap<Uuid, OutstandingCredit>>,
    /// Phase-wide credit cancellation has fired: a credit routed afterwards is
    /// cancelled at issue, as the outstanding ones were.
    are_credits_cancelled: Cell<bool>,
    /// Explicit run cancellation, distinct from phase grace or execution failure.
    is_run_cancelled: Cell<bool>,
    /// The run's credit report stream ended while this phase was attached: no
    /// worker can report again, so a credit routed afterwards could never be
    /// returned and is refused at placement instead.
    are_credit_reports_closed: Cell<bool>,
    /// First fatal error recorded by a fire-and-forget workload continuation
    /// ([`Self::record_fatal_error`]). Continuation callbacks run as spawned
    /// scheduler tasks with no error channel, so a fatal cause is parked here
    /// and surfaced by the phase driver after in-flight work drains.
    fatal_error: RefCell<Option<anyhow::Error>>,
    /// Session retirement faults. Nonzero marks the run's session accounting
    /// incomplete (`ScheduledRunReport::session_retire_errors`). On the
    /// drop/backstop paths this counter is the only signal; a close-path
    /// fault is counted once and also returned to the closer.
    session_retire_errors: Cell<u64>,
    /// Private disposition-ledger sink and this runtime's phase index.
    /// `None` for every ordinary run: no fact is ever constructed.
    capture_ledger: RefCell<Option<(usize, Rc<dyn LedgerSink>)>>,
}

/// Everything the issuer must keep for a credit a worker now owns.
///
/// The ordinary path parks all of this inside one spawned future per request.
/// Credit dispatch cannot: it returns to the scheduling loop the moment the
/// credit is routed, so the continuation lives here until the worker returns
/// the credit and [`ScheduledRuntime::settle_turn`] runs it.
struct OutstandingCredit {
    credit: IssuedCredit,
    record_index: usize,
    /// Shared rather than owned so the return loop can clone it out and drop the
    /// map borrow before calling it — the handler releases a prefill slot, which
    /// re-enters the runtime.
    on_first_token: Rc<dyn Fn(i64)>,
    on_complete: CompletionHandler,
    /// The issuer half of the credit's live response stream, drained before
    /// settlement.
    relay: ResponseRelay,
    /// The workload's per-turn cancellation, kept issuer-side to tell a
    /// workload-cancelled return (recorded) from a phase-wide one (discarded).
    cancellation: CreditCancellation,
    /// The token the worker observes for this credit alone: a child of the
    /// workload's per-turn token, or a fresh one. Phase-wide cancellation
    /// cancels it, so it reaches only this phase's credits.
    routed_cancellation: CancellationToken,
    /// Phase cancellation is distinct from the workload's per-turn token.
    phase_cancelled: bool,
    /// Keeps this credit inside the scheduler's drain accounting for as long as
    /// a worker holds it. Without it the phase's `wait_idle` barrier would see
    /// an idle scheduler with requests still on the wire.
    _enrolment: crate::timing::scheduler::ExternalTask,
}

/// Result of joining every terminal record processor for one runtime.
///
/// A checked invariant is a contradiction in the runtime's own accounting and
/// aborts before report construction. An ordinary processor or export fault is
/// not: it degrades the run's derived-sink status and leaves the report intact.
#[derive(Default)]
pub struct TerminalProcessingOutcome {
    /// First checked accounting/authority invariant, when one was latched.
    #[cfg(feature = "streaming")]
    pub invariant: Option<StreamingTerminalInvariant>,
    /// Aggregated ordinary processor/export failure, when any occurred.
    pub ordinary_error: Option<anyhow::Error>,
    /// Whether a derived export could not be completed for this run.
    pub export_incomplete: bool,
}

impl TerminalProcessingOutcome {
    /// Merge one runtime's outcome into a run-level outcome.
    ///
    /// The first invariant and the first ordinary error win; `export_incomplete`
    /// is the union.
    pub fn absorb(&mut self, other: Self) {
        #[cfg(feature = "streaming")]
        if self.invariant.is_none() {
            self.invariant = other.invariant;
        }
        if self.ordinary_error.is_none() {
            self.ordinary_error = other.ordinary_error;
        }
        self.export_incomplete |= other.export_incomplete;
    }

    /// Whether a checked invariant was surfaced.
    pub fn has_checked_invariant(&self) -> bool {
        #[cfg(feature = "streaming")]
        {
            self.invariant.is_some()
        }
        #[cfg(not(feature = "streaming"))]
        {
            false
        }
    }
}

impl ScheduledRuntime {
    /// Build a runtime. `start_ns` is captured after workload setup so `t=0`
    /// excludes dataset parsing and virtual-history seeding.
    ///
    /// The caller composes the observer graph: `observer` receives every
    /// request event, `measurement` the runtime's issue-time dimensions and
    /// terminal response facts, and `collector` (normally a delegate of
    /// `observer`) is owned separately so final report construction never
    /// depends on observer downcasting. `issuance_gate` optionally admits
    /// each issuance externally.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        clock: Rc<dyn Clock>,
        start_ns: i64,
        dispatcher: Rc<dyn TurnDispatcher>,
        stop: StopConfig,
        enforce_stop: bool,
        collector: Rc<CollectorObserver>,
        measurement: Rc<dyn RequestObserver>,
        observer: Rc<dyn RequestObserver>,
        issuance_gate: Option<Rc<dyn IssuanceGate>>,
        phase: Phase,
    ) -> Rc<Self> {
        // The workload installs one callback; the dispatch placement reports
        // the captured client HTTP start to it directly. The
        // observer topology is unchanged.
        let transport_start_observer: TransportStartObserverSlot = Rc::new(RefCell::new(None));
        Rc::new(Self {
            // Direct construction explicitly declares local custody; phase
            // composition may replace it with an explicit RunWide scope before traffic.
            identity_scope: RefCell::new(
                aiperf_core::dispatch::identity::IdentityScope::local_declared(match phase {
                    Phase::Warmup => "Warmup",
                    Phase::Profiling => "Profiling",
                }),
            ),
            identity_started: Cell::new(false),
            next_owner_identity: Cell::new(0),
            child_identity_counters: RefCell::new(FxHashMap::default()),
            identity_basis: Cell::new(crate::multiturn::IdentityBasis::LocalDeclared),
            scheduler: Rc::new(ClockTaskScheduler::new(clock.clone())),
            clock,
            start_ns,
            phase_start_ns: Cell::new(start_ns),
            dispatcher,
            collector,
            measurement,
            observer,
            transport_start_observer,
            recorder: Rc::new(RefCell::new(TimingRecorder::default())),
            stop_checker: StopChecker::new(&stop),
            stop,
            counter: RefCell::new(CreditCounter::default()),
            next_session_number: Cell::new(0),
            active_session_numbers: RefCell::new(FxHashMap::default()),
            owner_sessions: RefCell::new(rustc_hash::FxHashSet::default()),
            tree_owners: RefCell::new(FxHashMap::default()),
            tree_member_owners: RefCell::new(FxHashMap::default()),
            last_session_number: Cell::new(None),
            stop_reached: Notify::new(),
            enforce_stop,
            is_issuance_finished: Cell::new(false),
            needs_agent_request_reservation: Cell::new(false),
            issuance_gate,
            credit_latency_enabled: Cell::new(true),
            cancellation_policy: RefCell::new(None),
            policy_phase: phase,
            url_selector: RefCell::new(None),
            session_url_indices: RefCell::new(FxHashMap::default()),
            record_processors: RefCell::new(Rc::new(Vec::new())),
            turn_lifecycle_observer: RefCell::new(None),
            record_processor_tasks: RefCell::new(Vec::new()),
            credit_record_processing_active: Cell::new(0),
            credit_record_processing_idle: Notify::new(),
            record_processor_errors: RefCell::new(Vec::new()),
            parallel_report_reduction: Cell::new(false),
            placement: RefCell::new(Rc::new(AwaitedPlacement)),
            local_measurement_discarded: Cell::new(false),
            outstanding_credits: RefCell::new(FxHashMap::default()),
            are_credits_cancelled: Cell::new(false),
            is_run_cancelled: Cell::new(false),
            are_credit_reports_closed: Cell::new(false),
            fatal_error: RefCell::new(None),
            session_retire_errors: Cell::new(0),
            capture_ledger: RefCell::new(None),
        })
    }

    /// Install the composition's resolved run/phase/lane scope before traffic.
    /// A late or invalid configuration is an error that the phase builder must
    /// propagate as a run refusal, never a warning or identity downgrade.
    pub fn configure_identity_scope(
        &self,
        scope: aiperf_core::dispatch::identity::IdentityScope,
    ) -> Result<()> {
        anyhow::ensure!(
            !self.identity_started.get() && self.counter.borrow().requests_sent() == 0,
            "identity scope must be configured before any session or request"
        );
        anyhow::ensure!(
            !scope.phase.is_empty(),
            "identity phase scope must not be empty"
        );
        *self.identity_scope.borrow_mut() = scope;
        self.identity_basis
            .set(crate::multiturn::IdentityBasis::RunWide);
        Ok(())
    }

    /// Current explicit identity custody (direct local scope or composed run).
    pub fn identity_basis(&self) -> crate::multiturn::IdentityBasis {
        self.identity_basis.get()
    }

    /// The run's shared mint, also used by action-attempt producers.
    pub fn identity_mint(&self) -> Rc<RefCell<aiperf_core::dispatch::identity::IdentityMint>> {
        self.identity_scope.borrow().mint.clone()
    }

    /// Feed this phase's own collector/native-metrics observers the issue-time
    /// facts. Skipped when nothing reads them (see
    /// [`Self::feeds_local_measurement`]).
    fn register_local_measurement(
        &self,
        turn: &TurnToSend,
        record_index: usize,
        session_num: u64,
        issued_ns: i64,
    ) {
        let schedule_offset_ns = turn
            .timestamp_ms
            .and_then(schedule_timestamp_ns)
            .map(|scheduled_ns| issued_ns.saturating_sub(scheduled_ns));
        let retains_record_dimensions = self.measurement.retains_record_dimensions();
        self.measurement.register_metadata(
            turn.uuid,
            RequestMetricMetadata {
                request_index: Some(record_index),
                client_input_tokens: Some(turn.input_tokens),
                session_num: Some(session_num),
                turn_index: u32::try_from(turn.turn_index).unwrap_or(u32::MAX),
                conversation_id: retains_record_dimensions.then(|| turn.conversation_id.clone()),
                correlation_id: Some(if retains_record_dimensions {
                    turn.request_correlation_id.clone()
                } else {
                    String::new()
                }),
                audio_duration_s: turn.audio_duration_seconds,
                has_credit_timestamp: self.credit_latency_enabled.get(),
                dimensions: self.dispatcher.inference_dimensions(turn),
                requested_output_tokens_authored: turn.max_output_tokens_authored,
                schedule_offset_ns,
                source_kind: turn.source_kind.clone(),
                replay_source: turn.replay_source.clone(),
                ..RequestMetricMetadata::default()
            },
        );
        self.observer.on_arrival(
            turn.uuid,
            issued_ns - self.start_ns,
            turn.input_length,
            turn.max_output_tokens,
        );
    }

    /// Reserve planned root turns only for native agent session admission.
    /// Dataset workloads retain the request-count stop check's wire-cap policy.
    pub fn set_agent_request_reservation(&self, needs_reservation: bool) {
        self.needs_agent_request_reservation.set(needs_reservation);
    }

    /// Whether this phase's own collector and native-metrics observers are read
    /// by anyone.
    ///
    /// Under `workers > 1` the authoritative report is built from the DRAINED
    /// WORKER records, and the pipeline reads only this runtime's timing
    /// recorder off the phase report (`execute_scheduled_pipeline`'s
    /// `issued_times`) -- the compatibility and native-metric planes are
    /// computed per request and then thrown away. On a single issuer that waste
    /// lands entirely on the one thread that bounds the run: ~6% of it, measured.
    fn feeds_local_measurement(&self) -> bool {
        !self.placement.borrow().routes_credits() && !self.local_measurement_discarded.get()
    }

    /// Skip this runtime's compatibility and native-metrics planes when an
    /// owning pipeline collects the authoritative report elsewhere.
    pub fn set_local_measurement_discarded(&self, discarded: bool) {
        self.local_measurement_discarded.set(discarded);
    }

    /// Route issued turns as credits instead of resolving one dispatch future
    /// per request (`--dispatch centralized`).
    ///
    /// Rejected unless the injected dispatcher can actually return credits, so
    /// a mis-wired pipeline fails at setup instead of silently running the
    /// ordinary path under a mode that promises otherwise.
    pub fn enable_credit_dispatch(&self) -> Result<()> {
        if self.dispatcher.credit_transport().is_none() {
            return Err(anyhow!(
                "credit dispatch was requested but the selected turn dispatcher does not \
                 support it"
            ));
        }
        *self.placement.borrow_mut() = Rc::new(CreditPlacement);
        Ok(())
    }

    /// Whether `uuid` names a credit this phase routed and has not yet settled.
    fn owns_credit(&self, uuid: Uuid) -> bool {
        self.outstanding_credits.borrow().contains_key(&uuid)
    }

    /// Apply one worker report to the outstanding credit it names.
    ///
    /// The run's single [`CreditReturnDemux`] reader routes reports and handles
    /// first tokens synchronously in stream order. Every terminal settlement
    /// enters its own counted task, so a response relay or callback awaiting
    /// child admission cannot park the reader behind one request.
    fn handle_credit_report(self: &Rc<Self>, report: TurnCreditReport) {
        let _handling =
            crate::scheduling::credit_timeline::ReportHandlingSpan::start(&self.clock, report.uuid);
        match report.kind {
            TurnCreditReportKind::FirstToken(ttft_ns) => {
                let Some(record_index) = self
                    .outstanding_credits
                    .borrow()
                    .get(&report.uuid)
                    .map(|outstanding| outstanding.record_index)
                else {
                    return;
                };
                self.recorder.borrow_mut().first_token(
                    record_index,
                    self.clock.now_ns(),
                    self.start_ns,
                    ttft_ns,
                );
                if let Some(observer) = self.turn_lifecycle_observer.borrow().as_ref() {
                    observer.on_first_token(report.uuid);
                }
                // Cloned out (one `Rc` bump) so the map borrow ends before
                // the callback runs: releasing a prefill slot re-enters the
                // runtime and would otherwise hit a live borrow.
                let on_first_token = self
                    .outstanding_credits
                    .borrow()
                    .get(&report.uuid)
                    .map(|outstanding| outstanding.on_first_token.clone());
                if let Some(on_first_token) = on_first_token {
                    on_first_token(ttft_ns);
                }
            }
            TurnCreditReportKind::CreditReturn(result) => {
                let Some(outstanding) = self.outstanding_credits.borrow_mut().remove(&report.uuid)
                else {
                    // A credit returned twice, or one already settled by the
                    // routing-failure path. Neither should happen; dropping
                    // it is still the only safe response.
                    tracing::debug!(uuid = %report.uuid, "credit returned with no outstanding entry");
                    return;
                };
                let outcome = self.credit_outcome(&outstanding.credit, *result);
                // gRPC returns its measured cancellation after bounded Abort
                // cleanup. Keep that evidence, but exclude a phase-abandoned
                // request from record processing just like a Cancelled report.
                let recording = if outstanding.phase_cancelled
                    && outcome.terminal == ReplayTerminalStatus::Canceled
                {
                    TerminalRecording::Discarded
                } else {
                    TerminalRecording::Recorded
                };
                let origin = match report.origin {
                    CreditReportOrigin::Worker => DispositionOrigin::ReturnedCredit,
                    CreditReportOrigin::SyntheticRecovery => DispositionOrigin::SyntheticRecovery,
                };
                self.queue_returned(outstanding, outcome, recording, origin);
            }
            TurnCreditReportKind::ExecutionDeliveryFailed(error) => {
                self.record_processor_errors.borrow_mut().push(format!(
                    "request {} execution delivery failed: {error}",
                    report.uuid,
                ));
                self.record_cancellation_intent(CancellationScope::ExecutionDeliveryFailure);
                self.cancel_outstanding_credits();
                let outstanding = self.outstanding_credits.borrow_mut().remove(&report.uuid);
                if let Some(outstanding) = outstanding {
                    let outcome = placement::cancelled_outcome(
                        self,
                        report.uuid,
                        outstanding.credit.issued_ns,
                    );
                    self.queue_returned(
                        outstanding,
                        outcome,
                        TerminalRecording::Discarded,
                        DispositionOrigin::ExecutionDeliveryFailure,
                    );
                }
            }
            TurnCreditReportKind::Cancelled => {
                let Some(outstanding) = self.outstanding_credits.borrow_mut().remove(&report.uuid)
                else {
                    tracing::debug!(uuid = %report.uuid, "cancelled credit returned with no outstanding entry");
                    return;
                };
                // The workload's own per-turn cancellation settles like the
                // awaited path's cancelled dispatch: recorded. Anything else
                // is phase-wide credit cancellation (grace expiry, run
                // cancel): like the ordinary path's dropped dispatch future
                // -- and the oracle, which returns such a credit without a
                // record -- it settles
                // accounting but never reaches the record processors.
                let recording =
                    if !outstanding.phase_cancelled && outstanding.cancellation.is_cancelled() {
                        TerminalRecording::Recorded
                    } else {
                        TerminalRecording::Discarded
                    };
                let outcome = placement::cancelled_outcome(
                    self,
                    outstanding.credit.turn_uuid,
                    outstanding.credit.issued_ns,
                );
                self.queue_returned(
                    outstanding,
                    outcome,
                    recording,
                    DispositionOrigin::CancelledReturn,
                );
            }
        }
    }

    /// Queue terminal settlement without parking the run's sole return reader.
    /// The task owns the phase enrolment and callback's tree hold before first
    /// poll; a yielding callback cannot block another buffered credit return.
    fn queue_returned(
        self: &Rc<Self>,
        mut outstanding: OutstandingCredit,
        outcome: TurnDispatchOutcome,
        recording: TerminalRecording,
        origin: DispositionOrigin,
    ) {
        let relay = std::mem::replace(&mut outstanding.relay, ResponseRelay::none());
        let mut unsettled = UnsettledTurn::new(
            self.clone(),
            outstanding.credit.turn_uuid,
            DispositionOrigin::DroppedCreditSettlement,
        );
        let runtime = self.clone();
        self.scheduler.execute_async(Box::pin(async move {
            let outcome = if let Some(drained) = relay.into_pending() {
                match drained.await.unwrap_or_else(|_| {
                    Err(anyhow!("credit response relay stopped before terminal"))
                }) {
                    Ok(()) => outcome,
                    Err(error) => runtime.credit_outcome(&outstanding.credit, Err(error)),
                }
            } else {
                outcome
            };
            runtime
                .settle_outstanding(outstanding, outcome, recording, origin, &mut unsettled)
                .await;
            unsettled.mark_settled();
        }));
    }

    /// Run one returned credit's terminal accounting.
    async fn settle_outstanding(
        self: &Rc<Self>,
        outstanding: OutstandingCredit,
        outcome: TurnDispatchOutcome,
        recording: TerminalRecording,
        origin: DispositionOrigin,
        unsettled: &mut UnsettledTurn,
    ) {
        let OutstandingCredit {
            credit,
            record_index,
            on_complete,
            _enrolment,
            ..
        } = outstanding;
        self.settle_turn_with(
            credit,
            record_index,
            outcome,
            on_complete,
            Settlement {
                recording,
                origin,
                unsettled,
            },
        )
        .await;
        drop(_enrolment);
    }

    /// Abandon every credit this phase routed that a worker still holds, and
    /// any it routes from now on.
    ///
    /// Grace escalation's counterpart to `cancel_all` for the ordinary path:
    /// there is no local future to drop, so the request is cancelled at the
    /// worker and settles through the normal return. Only this phase's
    /// credits are cancelled, through each credit's own routed token: the
    /// dispatcher's credit transport is shared by every phase of the run, and
    /// a seamless successor's credits are in flight beside this phase's.
    /// Run-wide teardown cancels the transport itself.
    pub fn cancel_outstanding_credits(&self) {
        self.are_credits_cancelled.set(true);
        for outstanding in self.outstanding_credits.borrow_mut().values_mut() {
            outstanding.phase_cancelled = true;
            outstanding.routed_cancellation.cancel();
        }
    }

    /// The run's credit report stream ended while this phase was attached.
    ///
    /// No worker can report again, so every credit this phase still holds is
    /// settled here, discarded with the execution-delivery-failure origin, and
    /// the phase latches a fatal error naming how many were stranded. A credit
    /// routed afterwards is refused at placement. Idempotent.
    fn close_credit_reports(self: &Rc<Self>) {
        self.are_credit_reports_closed.set(true);
        let mut stranded: Vec<OutstandingCredit> = self
            .outstanding_credits
            .borrow_mut()
            .drain()
            .map(|(_, outstanding)| outstanding)
            .collect();
        if stranded.is_empty() {
            return;
        }
        // Issue order, so settlement order never depends on map iteration.
        stranded.sort_unstable_by_key(|outstanding| outstanding.record_index);
        tracing::warn!(
            outstanding = stranded.len(),
            "credit report stream ended with credits still outstanding"
        );
        self.record_fatal_error(anyhow!(
            "credit report stream ended with {} outstanding credit(s); no worker can return them",
            stranded.len()
        ));
        self.record_cancellation_intent(CancellationScope::ExecutionDeliveryFailure);
        self.are_credits_cancelled.set(true);
        for mut outstanding in stranded {
            outstanding.phase_cancelled = true;
            outstanding.routed_cancellation.cancel();
            // No worker will finish the response stream, so its frames are
            // not awaited: the discarded turn has no record to feed.
            self.queue_local_settlement(
                outstanding,
                |runtime, credit| {
                    placement::cancelled_outcome(runtime, credit.turn_uuid, credit.issued_ns)
                },
                TerminalRecording::Discarded,
                DispositionOrigin::ExecutionDeliveryFailure,
            );
        }
    }

    /// Queue settlement of a credit no worker can return, already removed from
    /// the outstanding map, without awaiting its response relay.
    ///
    /// The task carries an [`UnsettledTurn`] witness from before it is spawned:
    /// if `cancel_all` abandons it before the final recording decision, dropping
    /// the task releases the credit's drain enrolment and still records the
    /// turn's one disposition (`dropped_credit_settlement`) and discard.
    fn queue_local_settlement(
        self: &Rc<Self>,
        outstanding: OutstandingCredit,
        outcome: impl FnOnce(&Rc<Self>, &IssuedCredit) -> TurnDispatchOutcome + 'static,
        recording: TerminalRecording,
        origin: DispositionOrigin,
    ) {
        let mut unsettled = UnsettledTurn::new(
            self.clone(),
            outstanding.credit.turn_uuid,
            DispositionOrigin::DroppedCreditSettlement,
        );
        let runtime = self.clone();
        self.scheduler.execute_async(Box::pin(async move {
            let outcome = outcome(&runtime, &outstanding.credit);
            runtime
                .settle_outstanding(outstanding, outcome, recording, origin, &mut unsettled)
                .await;
            unsettled.mark_settled();
        }));
    }

    /// Whether the run's credit report stream ended while this phase was
    /// attached; see [`Self::close_credit_reports`].
    fn are_credit_reports_closed(&self) -> bool {
        self.are_credit_reports_closed.get()
    }

    /// Local execution worker threads this phase's placement has lost
    /// unexpectedly so far.
    ///
    /// Monotonic for the whole run: a caller that reports losses upward should
    /// remember how many it has already reported rather than expecting this to
    /// reset.
    #[must_use]
    pub fn local_worker_losses(&self) -> u64 {
        self.dispatcher
            .credit_transport()
            .map_or(0, TurnCreditTransport::local_worker_losses)
    }

    /// Whether this phase routes turns as credits.
    pub fn uses_credit_dispatch(&self) -> bool {
        self.placement.borrow().routes_credits()
    }

    /// Normalize a returned credit's result into the terminal outcome the rest
    /// of the runtime consumes, mirroring the ordinary path's failure shape.
    fn credit_outcome(
        &self,
        credit: &IssuedCredit,
        result: Result<TurnDispatchOutcome>,
    ) -> TurnDispatchOutcome {
        match result {
            Ok(outcome) => outcome,
            Err(error) => {
                tracing::warn!(
                    uuid = %credit.turn_uuid,
                    error = %error,
                    "scheduled turn dispatch failed"
                );
                placement::failed_outcome(self, credit.turn_uuid, credit.issued_ns, error)
            }
        }
    }

    /// Terminal accounting shared by the ordinary dispatch future and the
    /// credit-return loop: lifecycle observer, timing record, authoritative
    /// response facts, session cleanup, the workload's completion callback, and
    /// finally the detached record processors.
    async fn settle_turn(
        self: &Rc<Self>,
        credit: IssuedCredit,
        record_index: usize,
        outcome: TurnDispatchOutcome,
        on_complete: CompletionHandler,
        origin: DispositionOrigin,
        unsettled: &mut UnsettledTurn,
    ) {
        self.settle_turn_with(
            credit,
            record_index,
            outcome,
            on_complete,
            Settlement {
                recording: TerminalRecording::Recorded,
                origin,
                unsettled,
            },
        )
        .await;
    }

    /// [`Self::settle_turn`] with an explicit [`TerminalRecording`]: a turn the
    /// phase cancelled settles its accounting without a record.
    ///
    /// A discarded disposition is final before the completion callback. A
    /// recorded disposition becomes final only after that callback and the
    /// detached record-processing handoff; an earlier abort leaves `unsettled`
    /// armed so its drop records the dropped settlement and discards the turn.
    async fn settle_turn_with(
        self: &Rc<Self>,
        credit: IssuedCredit,
        record_index: usize,
        outcome: TurnDispatchOutcome,
        on_complete: CompletionHandler,
        settlement: Settlement<'_>,
    ) {
        let Settlement {
            recording,
            origin,
            unsettled,
        } = settlement;
        let turn_uuid = credit.turn_uuid;
        unsettled.terminal = Some(outcome.terminal);
        let is_discarded = recording == TerminalRecording::Discarded;
        if is_discarded {
            // Custody before the discard releases the capture's per-turn tables.
            self.record_disposition(turn_uuid, recording, origin, Some(outcome.terminal));
            self.dispatcher.discard_turn(turn_uuid);
            unsettled.mark_disposed();
        }
        if let Some(observer) = self.turn_lifecycle_observer.borrow().as_ref() {
            observer.on_terminal(&credit, &outcome);
        }
        self.recorder
            .borrow_mut()
            .terminal(record_index, &outcome, self.start_ns);
        if self.feeds_local_measurement() {
            self.measurement.record_response(
                turn_uuid,
                NativeResponseMetadata {
                    start_ns: Some(outcome.start_ns),
                    end_ns: Some(outcome.end_ns),
                    last_content_ns: outcome.last_content_ns,
                    prompt_tokens: outcome.prompt_tokens,
                    completion_tokens: outcome.completion_tokens,
                    http: outcome.http,
                    // Rich report traces remain with the owning READY path.
                    trace_data: None,
                    // Observation belongs to the producer; a later absence cannot erase it.
                    cancellation_ns: None,
                },
            );
        }
        // IssuedCredit finality is numeric; it carries no backend owner flag.
        // Agent-owned maps survive physical finality until guard retirement.
        if credit.is_final_turn()
            && !self
                .owner_sessions
                .borrow()
                .contains(&credit.x_correlation_id)
        {
            // Both maps are keyed by the runtime session id and both become
            // dead the moment the session's last turn settles. A streaming
            // identity was never inserted, so this is a no-op for it.
            let session_id = &credit.x_correlation_id;
            self.session_url_indices.borrow_mut().remove(session_id);
            self.active_session_numbers.borrow_mut().remove(session_id);
        }
        // The workload callback borrows the settled values; the runtime keeps
        // ownership so the record processors below reuse them in place.
        on_complete(&credit, &outcome).await;
        if !is_discarded {
            // The callback can be aborted, so it is not yet honest to claim a
            // recorded turn. Once it returns, hand processing to a task that
            // `ClockTaskScheduler::cancel_all` cannot abort, then mark the
            // witness disposed without an intervening await.
            self.record_disposition(turn_uuid, recording, origin, Some(outcome.terminal));
            if !self.record_processors.borrow().is_empty() {
                if self.placement.borrow().routes_credits() {
                    self.spawn_credit_record_processing(credit, outcome, turn_uuid);
                } else {
                    self.spawn_record_processing(credit, outcome, turn_uuid);
                }
            }
            unsettled.mark_disposed();
        }
    }

    /// Configure post-drain parallel reduction of independent report planes.
    pub fn set_parallel_report_reduction(&self, enabled: bool) {
        self.parallel_report_reduction.set(enabled);
    }

    /// Configure retention of export-only per-turn timing rows.
    pub fn set_timing_record_capture(&self, enabled: bool) {
        self.recorder.borrow_mut().capture_records = enabled;
    }

    /// Configure whether retained per-turn timing rows carry the conversation
    /// and session identities.
    ///
    /// Off is the production setting: the rows are read for `uuid` and
    /// `issued_offset_ns` only, and the identities are two heap copies per
    /// issued turn retained for the whole run.
    pub fn set_timing_record_identities(&self, enabled: bool) {
        self.recorder.borrow_mut().capture_identities = enabled;
    }

    /// Attach a terminal record processor before workload execution begins.
    pub fn add_record_processor(&self, processor: Rc<dyn TurnRecordProcessor>) {
        // Setup-only mutation: no turn has taken a snapshot yet, so the list is
        // uniquely owned here and `make_mut` never copies it.
        let mut processors = self.record_processors.borrow_mut();
        Rc::make_mut(&mut processors).push(processor);
    }

    /// Enrol this runtime in a private disposition ledger before issuance.
    ///
    /// Refused once attached or after any credit was accepted, so every
    /// accepted UUID of an attested phase has its `accepted` row.
    pub fn attach_capture_ledger(
        &self,
        phase_index: usize,
        phase_id: &str,
        phase_kind: &'static str,
        producer: Rc<dyn LedgerSink>,
    ) -> Result<()> {
        let mut ledger = self.capture_ledger.borrow_mut();
        if ledger.is_some() || self.counter.borrow().requests_sent() != 0 {
            return Err(anyhow!(
                "the private disposition ledger must attach once, before issuance"
            ));
        }
        producer.observe(LedgerFact::PhaseAttached {
            phase_index,
            phase_id: phase_id.to_owned(),
            phase_kind,
        });
        *ledger = Some((phase_index, producer));
        Ok(())
    }

    /// Release this runtime's ledger producer after its drain barrier.
    pub fn release_capture_ledger(&self) {
        self.capture_ledger.borrow_mut().take();
    }

    /// Whether the run owner explicitly cancelled this runtime's work.
    pub fn is_run_cancelled(&self) -> bool {
        self.is_run_cancelled.get()
    }

    /// Record an actual cancellation initiator before it cancels phase work.
    pub fn record_cancellation_intent(&self, scope: CancellationScope) {
        if scope == CancellationScope::Run {
            self.is_run_cancelled.set(true);
        }
        if let Some((phase_index, producer)) = self.capture_ledger.borrow().as_ref() {
            producer.observe(LedgerFact::CancellationIntent {
                phase_index: *phase_index,
                scope,
            });
        }
    }

    fn record_disposition(
        &self,
        uuid: Uuid,
        recording: TerminalRecording,
        origin: DispositionOrigin,
        terminal: Option<ReplayTerminalStatus>,
    ) {
        if let Some((phase_index, producer)) = self.capture_ledger.borrow().as_ref() {
            producer.observe(LedgerFact::Disposition {
                phase_index: *phase_index,
                uuid,
                disposition: match recording {
                    TerminalRecording::Recorded => RecordDisposition::Recorded,
                    TerminalRecording::Discarded => RecordDisposition::Discarded,
                },
                origin,
                terminal,
            });
        }
    }

    /// Attach one synchronous lifecycle observer before workload execution.
    pub fn set_turn_lifecycle_observer(&self, observer: Rc<dyn TurnLifecycleObserver>) {
        *self.turn_lifecycle_observer.borrow_mut() = Some(observer);
    }

    /// Report a workload's real gated-root start after physical tree admission.
    pub fn record_root_session_start(&self, session_id: &str) {
        if let Some(observer) = self.turn_lifecycle_observer.borrow().as_ref() {
            observer.on_root_session_started(session_id);
        }
    }

    fn spawn_record_processing(
        self: &Rc<Self>,
        credit: IssuedCredit,
        outcome: TurnDispatchOutcome,
        request_id: Uuid,
    ) {
        // A shared snapshot, not a copy: the list is fixed before traffic, so
        // this handoff is a refcount bump per request.
        let processors = self.record_processors.borrow().clone();
        if processors.is_empty() {
            return;
        }
        let runtime = self.clone();
        let task = tokio::task::spawn_local(async move {
            runtime
                .run_record_processing(processors, credit, outcome, request_id)
                .await;
        });
        self.record_processor_tasks.borrow_mut().push(task);
    }

    /// Detach credit processing without retaining its `JoinHandle`. The
    /// completion guard keeps finalization exact through errors and unwinding.
    fn spawn_credit_record_processing(
        self: &Rc<Self>,
        credit: IssuedCredit,
        outcome: TurnDispatchOutcome,
        request_id: Uuid,
    ) {
        let processors = self.record_processors.borrow().clone();
        if processors.is_empty() {
            return;
        }
        self.credit_record_processing_active
            .set(self.credit_record_processing_active.get() + 1);
        let runtime = self.clone();
        let completion = CreditRecordProcessingCompletion(runtime.clone());
        let task = tokio::task::spawn_local(async move {
            let _completion = completion;
            runtime
                .run_record_processing(processors, credit, outcome, request_id)
                .await;
        });
        // Tokio detaches a local task when its handle drops.
        drop(task);
    }

    async fn run_record_processing(
        &self,
        processors: Rc<Vec<Rc<dyn TurnRecordProcessor>>>,
        credit: IssuedCredit,
        outcome: TurnDispatchOutcome,
        request_id: Uuid,
    ) {
        for processor in processors.iter() {
            if let Err(error) = processor.process(&credit, &outcome).await {
                self.record_processor_errors.borrow_mut().push(format!(
                    "request {request_id} correlation {:?}: {error:#}",
                    credit.request_correlation_id
                ));
            }
        }
    }

    /// Join every terminal record processor for this runtime.
    ///
    /// Reaps detached tasks CONTINUOUSLY: a task that a still-settling request
    /// spawns during an await would be missed by a single drain.
    pub async fn finalize_terminal_processing(&self) -> TerminalProcessingOutcome {
        loop {
            let tasks = self
                .record_processor_tasks
                .borrow_mut()
                .drain(..)
                .collect::<Vec<_>>();
            if tasks.is_empty() {
                break;
            }
            for task in tasks {
                if let Err(error) = task.await {
                    self.record_processor_errors
                        .borrow_mut()
                        .push(format!("terminal record processor task failed: {error}"));
                }
            }
        }
        loop {
            let idle = self.credit_record_processing_idle.notified();
            tokio::pin!(idle);
            idle.as_mut().enable();
            if self.credit_record_processing_active.get() == 0 {
                break;
            }
            idle.await;
        }
        if let Err(error) = self.dispatcher.finish_reports().await {
            self.record_processor_errors
                .borrow_mut()
                .push(format!("scheduled report barrier failed: {error:#}"));
        }
        TerminalProcessingOutcome {
            #[cfg(feature = "streaming")]
            invariant: None,
            ordinary_error: self.record_processor_error(),
            export_incomplete: false,
        }
    }

    pub fn record_processor_error(&self) -> Option<anyhow::Error> {
        let errors = self.record_processor_errors.borrow();
        (!errors.is_empty()).then(|| {
            anyhow!(
                "{} terminal record processor error(s): {}",
                errors.len(),
                errors.join("; ")
            )
        })
    }

    /// Install ancillary issuance policies before a workload begins.
    ///
    /// URL selection advances only for turn zero. Its result is stored in the
    /// runtime's session map and copied to every continuation's effective
    /// transport index; the issued credit's `url_index` always reflects that
    /// pinned index, including for continuations.
    pub fn configure_ancillary(
        &self,
        cancellation_policy: Option<Box<dyn CancellationPolicy>>,
        url_selector: Option<Box<dyn UrlSelector>>,
    ) {
        *self.cancellation_policy.borrow_mut() = cancellation_policy;
        *self.url_selector.borrow_mut() = url_selector;
        self.session_url_indices.borrow_mut().clear();
    }

    /// Active phase for each request body, independent of a retained session.
    pub fn credit_phase(&self) -> aiperf_core::model::exchange::credit::CreditPhase {
        match self.policy_phase {
            Phase::Warmup => aiperf_core::model::exchange::credit::CreditPhase::Warmup,
            Phase::Profiling => aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        }
    }

    /// Injected clock.
    pub fn clock(&self) -> Rc<dyn Clock> {
        self.clock.clone()
    }

    /// Run start on the injected clock timeline.
    pub fn start_ns(&self) -> i64 {
        self.start_ns
    }

    /// Actual boundary for the current phase on the injected clock timeline.
    pub fn phase_start_ns(&self) -> i64 {
        self.phase_start_ns.get()
    }

    /// Set the actual boundary for phase-local pacing.
    pub fn set_phase_start_ns(&self, phase_start_ns: i64) {
        self.phase_start_ns.set(phase_start_ns);
    }

    /// Current clock time.
    pub fn now_ns(&self) -> i64 {
        self.clock.now_ns()
    }

    /// Install the workload's per-turn captured HTTP-start observer.
    ///
    /// The callback receives the request uuid and the exact clock value the
    /// transport exports as `start_perf_ns`. Delivery is queued through the
    /// worker report relay and may be dropped under channel pressure; the
    /// workload keeps its admission-anchor fallback. The callback must not
    /// block.
    pub fn set_transport_start_observer(&self, observer: TransportStartObserver) {
        *self.transport_start_observer.borrow_mut() = Some(observer);
    }

    /// Report the captured client HTTP start for `uuid` to the workload's
    /// installed observer, if any. Synchronous; must not block.
    pub fn report_transport_start(&self, uuid: Uuid, start_ns: i64) {
        let observer = self.transport_start_observer.borrow().clone();
        if let Some(observer) = observer {
            observer(uuid, start_ns);
        }
    }

    /// Whether the dispatcher reports the captured client HTTP start.
    ///
    /// The centralized credit-dispatch path sends turns through the credit
    /// transport without the placement callback, so it cannot report a start
    /// and must keep issue-time scheduling.
    pub fn supports_transport_start(&self) -> bool {
        !self.uses_credit_dispatch() && self.dispatcher.supports_transport_start()
    }

    /// Shared local-task scheduler.
    pub fn scheduler(&self) -> Rc<ClockTaskScheduler> {
        self.scheduler.clone()
    }

    /// Record a fatal workload error from a fire-and-forget continuation task.
    ///
    /// Continuation callbacks are spawned `LocalTask`s (`Output = ()`), so they
    /// cannot return an error. A workload whose continuation contract is the run
    /// plan — the oracle raises the same failures out of its credit-return
    /// callback into the phase's fatal-error sink — records the cause here
    /// instead. Pending issuance is cancelled immediately (in-flight work still
    /// drains), and the phase driver surfaces the error after the drain. The
    /// first recorded error wins: it is the root cause any later failure
    /// cascades from.
    pub fn record_fatal_error(&self, error: anyhow::Error) {
        {
            let mut slot = self.fatal_error.borrow_mut();
            if slot.is_none() {
                *slot = Some(error);
            }
        }
        self.scheduler.cancel_pending();
    }

    /// True once a fatal workload error has been recorded. Continuations must
    /// check this before scheduling further turns: `cancel_pending` clears only
    /// the work pending at record time, so without a latch check a healthy
    /// conversation whose in-flight turn settles afterwards would keep issuing
    /// its remaining chain.
    pub fn has_fatal_error(&self) -> bool {
        self.fatal_error.borrow().is_some()
    }

    /// Take the recorded fatal error, if any, so the phase driver can fail the
    /// phase with it after the scheduler drains.
    pub fn take_fatal_error(&self) -> Option<anyhow::Error> {
        self.fatal_error.borrow_mut().take()
    }

    /// Select whether credit-relative metrics are present for this workload.
    pub fn set_credit_latency_enabled(&self, enabled: bool) {
        self.credit_latency_enabled.set(enabled);
    }

    /// End this phase's issuance from the workload (oracle loop
    /// `finish_loop` + `signal_sending_complete`): every later root,
    /// continuation and DAG child turn is refused as a stop condition, while
    /// turns already in flight finish normally. The installed phase owner is
    /// told once, so it can close sending and drain the in-flight requests
    /// without a grace deadline. Idempotent.
    pub fn finish_issuance(&self) {
        if self.is_issuance_finished.replace(true) {
            return;
        }
        self.stop_reached.notify_waiters();
        let observer = self.turn_lifecycle_observer.borrow().clone();
        if let Some(observer) = observer {
            observer.on_issuance_finished();
        }
    }

    /// Whether the workload ended issuance through [`Self::finish_issuance`].
    pub fn is_issuance_finished(&self) -> bool {
        self.is_issuance_finished.get()
    }

    /// True if policy permits another continuation or first turn.
    ///
    /// Policy-only callers keep root-session semantics; the issue path checks
    /// each turn against its own accounting class via [`Self::refusal`].
    pub fn can_issue(&self, new_session: bool) -> bool {
        self.refusal(new_session, TurnAccounting::Session).is_none()
    }

    #[cfg(any(test, feature = "test-util"))]
    pub fn admission_state(&self) -> crate::timing::RunState {
        self.counter
            .borrow()
            .run_state(self.phase_start_ns(), false)
    }

    /// The installed phase owner's stop, independent of a watcher observing
    /// and forwarding its notification to a client cancellation latch.
    pub fn has_phase_ended(&self) -> bool {
        self.turn_lifecycle_observer
            .borrow()
            .as_ref()
            .is_some_and(|observer| observer.has_phase_ended())
    }

    /// Whether the child-specific stop authorities still allow work. A transient
    /// external admission gate is not a terminal child-stop condition.
    pub fn can_send_child_turn(&self) -> bool {
        if self.is_issuance_finished.get() {
            return false;
        }
        let local_allows = !self.enforce_stop
            || self.stop_checker.can_send_dag_child_turn(
                &self
                    .counter
                    .borrow()
                    .run_state(self.phase_start_ns(), false),
                self.clock.now_ns(),
            );
        local_allows
            && self
                .turn_lifecycle_observer
                .borrow()
                .as_ref()
                .is_none_or(|observer| observer.can_send_child_turn())
    }

    /// Why policy refuses another turn of the given accounting class, if it
    /// does.
    ///
    /// The installed [`IssuanceGate`] is consulted first, then the stop
    /// checker, so a refusal names the first rejecting authority. This is the
    /// naming half of [`Self::can_issue`]: the issue path returns the variant,
    /// while policy-only callers keep the boolean. The stop check routes on
    /// `accounting`, mirroring the Python issuer (pinned ai-dynamo/aiperf @ 30e1005d6):
    /// a DAG child is admitted through the child gate —
    /// which skips the conditions that do not apply to children, such as the
    /// session cap — a session start through `can_start_new_session`, and any
    /// other root turn through `can_send_any`.
    pub fn refusal(
        &self,
        new_session: bool,
        accounting: TurnAccounting,
    ) -> Option<TurnIssueRefusal> {
        if self
            .issuance_gate
            .as_ref()
            .is_some_and(|gate| !gate.can_issue())
        {
            return Some(TurnIssueRefusal::IssuanceGate);
        }
        if self.is_issuance_finished.get() {
            return Some(TurnIssueRefusal::StopCondition);
        }
        if !self.enforce_stop {
            return None;
        }
        let state = self
            .counter
            .borrow()
            .run_state(self.phase_start_ns(), false);
        let allowed = match accounting {
            TurnAccounting::DagChild => self
                .stop_checker
                .can_send_dag_child_turn(&state, self.clock.now_ns()),
            TurnAccounting::Session if new_session => {
                let can_start = self
                    .stop_checker
                    .can_start_new_session(&state, self.clock.now_ns());
                // Agent roots preserve the native planned-turn reservation.
                // Continuations, DAG children, and dataset roots keep wire-cap
                // semantics; retirement releases this existing root-turn plan.
                let has_request_capacity = !self.needs_agent_request_reservation.get()
                    || self.stop.total_expected_requests.is_none_or(|budget| {
                        let owed = state
                            .total_session_turns
                            .saturating_sub(state.root_requests_sent);
                        owed < budget.saturating_sub(state.requests_sent)
                    });
                can_start && has_request_capacity
            }
            TurnAccounting::Session | TurnAccounting::OwnedRoot => {
                self.stop_checker.can_send_any(&state, self.clock.now_ns())
            }
        };
        if allowed {
            None
        } else {
            Some(TurnIssueRefusal::StopCondition)
        }
    }

    /// Issue `turn` without awaiting backend completion.
    ///
    /// Counter mutation and arrival stamping happen synchronously before the
    /// dispatch task is spawned, preserving the single-loop atomicity contract.
    /// Returns `false` when issuance policy — a stop condition, an installed
    /// issuance gate, or the lifecycle observer — rejects the turn; otherwise
    /// the callback runs exactly once after terminal dispatch, including
    /// failures.
    pub fn issue_turn(
        self: &Rc<Self>,
        turn: TurnToSend,
        scheduled_ns: i64,
        user_id: Option<u64>,
        on_complete: CompletionHandler,
    ) -> bool {
        self.issue_turn_with_hooks_and_cancellation(
            turn,
            scheduled_ns,
            user_id,
            Box::new(|_ttft_ns| {}),
            on_complete,
            None,
        )
    }

    /// Whether the injected backend supports true incremental response frames.
    pub fn supports_response_streaming(&self) -> bool {
        self.dispatcher.supports_response_streaming()
    }

    /// Issue `turn` with both first-token and terminal lifecycle callbacks.
    ///
    /// `on_first_token` runs synchronously on the local dispatch task when the
    /// backend reports its first meaningful token. `on_complete` still runs
    /// exactly once for every admitted turn, including dispatch failures. This
    /// split lets a workload release a per-request prefill guard at TTFT and
    /// retain terminal as the no-token cleanup path without coupling the
    /// policy-neutral runtime to a concrete slot implementation.
    #[allow(clippy::too_many_arguments)]
    pub fn issue_turn_with_hooks(
        self: &Rc<Self>,
        turn: TurnToSend,
        scheduled_ns: i64,
        user_id: Option<u64>,
        on_first_token: FirstTokenHandler,
        on_complete: CompletionHandler,
    ) -> bool {
        self.issue_turn_with_hooks_and_cancellation(
            turn,
            scheduled_ns,
            user_id,
            on_first_token,
            on_complete,
            None,
        )
    }

    /// Issue one turn with first-token, terminal, and external cancellation hooks.
    #[allow(clippy::too_many_arguments)]
    pub fn issue_turn_with_hooks_and_cancellation(
        self: &Rc<Self>,
        turn: TurnToSend,
        scheduled_ns: i64,
        user_id: Option<u64>,
        on_first_token: FirstTokenHandler,
        on_complete: CompletionHandler,
        cancellation: Option<CancellationToken>,
    ) -> bool {
        self.issue_turn_with_hooks_and_cancellation_and_admit(
            turn,
            scheduled_ns,
            user_id,
            on_first_token,
            on_complete,
            cancellation,
            None,
        )
    }

    /// Issue one turn, naming the instant to export as `credit_issued_ns`.
    ///
    /// `admit_override_ns` exists for one caller: a worker group executing
    /// controller-issued credits in a distributed run, where the controller is
    /// the rate limiter and the exported credit-issued stamp must name the
    /// controller's issue tick mapped into this group's timeline through the
    /// estimated cross-host clock offset. Everything the runtime measures
    /// locally — arrival, scheduling lateness, adaptive window sampling — keeps
    /// the clock reading taken here; only the exported admit stamp moves.
    /// `None` on every single-clock-domain path, where the two coincide.
    #[allow(clippy::too_many_arguments)]
    pub fn issue_turn_with_hooks_and_cancellation_and_admit(
        self: &Rc<Self>,
        turn: TurnToSend,
        scheduled_ns: i64,
        user_id: Option<u64>,
        on_first_token: FirstTokenHandler,
        on_complete: CompletionHandler,
        cancellation: Option<CancellationToken>,
        admit_override_ns: Option<i64>,
    ) -> bool {
        self.issue_turn_internal(
            turn,
            scheduled_ns,
            user_id,
            on_first_token,
            on_complete,
            cancellation,
            None,
            None,
            admit_override_ns,
        )
        .is_ok()
    }

    /// Whether this phase has issued its final credit: the request-count cap
    /// or the session plan is exhausted (Python's `is_final_credit`). Unlike
    /// [`Self::can_issue`] it ignores the duration bound and cancellation,
    /// which end issuance without a final credit.
    pub fn is_sending_complete(&self) -> bool {
        self.counter.borrow().is_sending_complete(&self.stop)
    }

    /// Sessions with at least one turn still in flight.
    #[doc(hidden)]
    pub fn active_session_count(&self) -> usize {
        self.active_session_numbers.borrow().len()
    }

    /// Sessions still pinned to a selected endpoint index.
    #[doc(hidden)]
    pub fn active_url_index_count(&self) -> usize {
        self.session_url_indices.borrow().len()
    }

    /// Ordinal reported for the most recent admitted issuance.
    #[doc(hidden)]
    pub fn last_session_number(&self) -> Option<u64> {
        self.last_session_number.get()
    }

    /// Issue `turn` without awaiting backend completion, naming the refusal.
    ///
    /// Every refusal arm notifies `stop_reached`; the variant names the
    /// rejecting authority so an awaitable caller can distinguish a transient
    /// gate refusal from a terminal stop or a lifecycle rejection.
    #[allow(clippy::too_many_arguments)]
    fn issue_turn_internal(
        self: &Rc<Self>,
        turn: TurnToSend,
        scheduled_ns: i64,
        user_id: Option<u64>,
        on_first_token: FirstTokenHandler,
        on_complete: CompletionHandler,
        cancellation: Option<CancellationToken>,
        responses: Option<Rc<dyn TurnResponseObserver>>,
        allowance_admission: Option<AllowanceAdmission>,
        admit_override_ns: Option<i64>,
    ) -> Result<(), TurnIssueRefusal> {
        self.issue_turn_internal_with_owner(
            turn,
            scheduled_ns,
            user_id,
            on_first_token,
            on_complete,
            cancellation,
            responses,
            allowance_admission,
            None,
            admit_override_ns,
        )
        .map(|_| ())
    }

    #[allow(clippy::too_many_arguments)]
    fn issue_turn_internal_with_owner(
        self: &Rc<Self>,
        mut turn: TurnToSend,
        scheduled_ns: i64,
        user_id: Option<u64>,
        on_first_token: FirstTokenHandler,
        on_complete: CompletionHandler,
        cancellation: Option<CancellationToken>,
        responses: Option<Rc<dyn TurnResponseObserver>>,
        allowance_admission: Option<AllowanceAdmission>,
        owner: Option<&tree_owner::TreeOwnerState>,
        admit_override_ns: Option<i64>,
    ) -> Result<tree_owner::TreeTurnAdmission, TurnIssueRefusal> {
        if turn.accounting == TurnAccounting::OwnedRoot && owner.is_none() {
            return Err(TurnIssueRefusal::LifecycleRejected);
        }
        let new_session = owner.is_none() && turn.turn_index == 0;
        if let Some(refusal) = self.refusal(new_session, turn.accounting) {
            self.stop_reached.notify_waiters();
            return Err(refusal);
        }

        let first_route = owner.map_or(new_session, |_| {
            !self
                .active_session_numbers
                .borrow()
                .contains_key(&turn.x_correlation_id)
        });
        #[expect(
            clippy::expect_used,
            reason = "invariant: endpoint selector indices are validated to fit u32"
        )]
        let issued_url_index = if first_route && turn.url_index.is_none() {
            self.url_selector.borrow_mut().as_mut().map(|selector| {
                u32::try_from(selector.next_index())
                    .expect("validated endpoint selector index must fit u32")
            })
        } else {
            None
        };
        if let Some(index) = issued_url_index {
            self.session_url_indices
                .borrow_mut()
                .insert(turn.x_correlation_id.clone(), index);
        }
        if turn.url_index.is_none() {
            turn.url_index = issued_url_index.or_else(|| {
                self.session_url_indices
                    .borrow()
                    .get(&turn.x_correlation_id)
                    .copied()
            });
        }

        let turn_lifecycle_observer = self.turn_lifecycle_observer.borrow().clone();
        if let Some(observer) = &turn_lifecycle_observer
            && !observer.on_issue(&turn)
        {
            if first_route {
                // The URL selector's sequence is fixed by the insert order
                // above (moving the insert after `on_issue` would change the
                // selector's sequence under refusals), so a refused turn 0
                // hands back the endpoint index its session pinned here.
                self.session_url_indices
                    .borrow_mut()
                    .remove(&turn.x_correlation_id);
            }
            self.stop_reached.notify_waiters();
            return Err(TurnIssueRefusal::LifecycleRejected);
        }

        // DAG children account through the sibling arm (see
        // `CreditCounter::increment_sent_dag_child` for why this is a caller
        // side dispatch: an in-function check measurably regresses the
        // dataset hot path this counters call sits on).
        let (credit_id, final_credit) = match turn.accounting {
            TurnAccounting::DagChild => self
                .counter
                .borrow_mut()
                .increment_sent_dag_child(&self.stop),
            TurnAccounting::Session => self.counter.borrow_mut().increment_sent(&turn, &self.stop),
            TurnAccounting::OwnedRoot => {
                let counted = self
                    .counter
                    .borrow_mut()
                    .increment_sent_owned_root(&self.stop);
                counted.map_err(|error| {
                    self.record_fatal_error(anyhow!(error));
                    TurnIssueRefusal::LifecycleRejected
                })?
            }
        };
        // The oracle draws only after the turn has passed every admission gate
        // and joined the sent sequence. Rejected turns therefore cannot shift
        // later cancellation decisions; warmup still returns before drawing.
        if turn.cancel_after_ns.is_none() {
            turn.cancel_after_ns = self
                .cancellation_policy
                .borrow_mut()
                .as_mut()
                .and_then(|policy| policy.next_cancel_delay_ns(self.policy_phase));
        }
        let issued_ns = self.clock.now_ns();
        let session_num = {
            let mut sessions = self.active_session_numbers.borrow_mut();
            if let Some(session_num) = sessions.get(&turn.x_correlation_id) {
                *session_num
            } else {
                let session_num = self.next_session_number.get();
                // Pins instead of panicking at `u64::MAX` sessions, which no
                // real run reaches.
                self.next_session_number.set(session_num.saturating_add(1));
                sessions.insert(turn.x_correlation_id.clone(), session_num);
                session_num
            }
        };
        self.last_session_number.set(Some(session_num));
        let record_index = self.recorder.borrow_mut().begin(
            &turn,
            user_id,
            self.start_ns,
            scheduled_ns,
            issued_ns,
        );
        if self.feeds_local_measurement() {
            self.register_local_measurement(&turn, record_index, session_num, issued_ns);
        }
        let mut credit = turn.to_issued_credit(credit_id, issued_ns, turn.url_index);
        if let Some((phase_index, producer)) = self.capture_ledger.borrow().as_ref() {
            producer.observe(LedgerFact::Accepted {
                phase_index: *phase_index,
                credit_id,
                uuid: credit.turn_uuid,
                issued_clock_ns: issued_ns,
                issuer_origin_clock_ns: self.start_ns,
            });
        }
        credit.admit_override_ns = admit_override_ns;
        for processor in self.record_processors.borrow().iter() {
            processor.on_issue(&credit);
        }

        let placement = self.placement.borrow().clone();
        placement.place(
            self,
            placement::PlacedTurn {
                turn,
                credit,
                record_index,
                issued_ns,
                on_first_token,
                on_complete,
                cancellation,
                responses,
                turn_lifecycle_observer,
                allowance_admission,
            },
        );

        if final_credit {
            self.stop_reached.notify_waiters();
        }
        Ok(tree_owner::TreeTurnAdmission {
            is_final_credit: final_credit,
        })
    }

    /// Open a request-plane session planning `planned_turns` turns.
    ///
    /// The returned [`SessionGuard`] owns the session's identity: every turn
    /// issued through [`Self::issue_turn_and_wait`] is stamped with the guard's
    /// session id and the turn's position, so a caller cannot supply identities
    /// the guard owns. Opening reports `TurnLifecycleObserver::on_session_opened`
    /// — under a phase, the dispatch tracker brackets the session as branch
    /// work so phase completion waits for its retirement.
    pub fn open_session(
        self: &Rc<Self>,
        planned_turns: NonZeroU32,
    ) -> std::result::Result<SessionGuard, crate::scheduling::session::SessionIdentityError> {
        let (id, identity) = self.mint_owner_session(None)?;
        let state = crate::scheduling::session::SessionState::new(
            id.to_string(),
            planned_turns,
            self.scheduler.abort_epoch(),
        );
        *state.identity.borrow_mut() = Some(identity);
        let observer = self.turn_lifecycle_observer.borrow().clone();
        if let Some(observer) = observer.as_ref() {
            observer.on_session_opened();
        }
        Ok(SessionGuard {
            runtime: Rc::downgrade(self),
            state,
        })
    }

    /// Open a delegated child session planning `planned_turns` turns.
    ///
    /// Every turn the child issues through [`Self::issue_turn_and_wait`] is
    /// stamped `TurnAccounting::DagChild` with `lineage`, so it is admitted
    /// through the DAG-child gate, bumps only the wire-request counter, and
    /// its final turn closes no session (the child inherits its parent's
    /// session slot, oracle `30e1005d6`). Unlike
    /// [`Self::open_session`] it opens no phase branch-work bracket and its
    /// retirement retires nothing from the root counters: the child runs
    /// inside a parent session's tool call, so the parent's bracket already
    /// covers it, and its turns were never counted as session turns. Its
    /// retirement still releases the runtime's per-session maps and the
    /// transport session.
    pub fn open_child_session(
        self: &Rc<Self>,
        planned_turns: NonZeroU32,
        lineage: crate::scheduling::session::SessionLineage,
    ) -> std::result::Result<SessionGuard, crate::scheduling::session::SessionIdentityError> {
        let (id, identity) = self.mint_owner_session(Some(&lineage))?;
        let state = crate::scheduling::session::SessionState::with_lineage(
            id.to_string(),
            planned_turns,
            Some(lineage),
            self.scheduler.abort_epoch(),
        );
        *state.identity.borrow_mut() = Some(identity);
        Ok(SessionGuard {
            runtime: Rc::downgrade(self),
            state,
        })
    }

    fn mint_owner_session(
        &self,
        lineage: Option<&crate::scheduling::session::SessionLineage>,
    ) -> std::result::Result<
        (Uuid, crate::scheduling::session::OwnerSessionIdentity),
        crate::scheduling::session::SessionIdentityError,
    > {
        use crate::scheduling::session::{OwnerSessionIdentity, SessionIdentityError};
        use aiperf_core::dispatch::identity::IdentityKind;
        let identity = match lineage {
            None => OwnerSessionIdentity {
                template: "agent-root".into(),
                generation: self.next_owner_identity.get(),
                occurrence: 0,
            },
            Some(lineage) => {
                // Length-frame parent/root identities even inside the template
                // member: arbitrary preset correlation strings cannot alias.
                let template = format!(
                    "agent-child:{}:{}:{}:{}",
                    lineage.parent_correlation_id.len(),
                    lineage.parent_correlation_id,
                    lineage.root_correlation_id.len(),
                    lineage.root_correlation_id
                );
                let generation = self
                    .child_identity_counters
                    .borrow()
                    .get(&lineage.parent_correlation_id)
                    .copied()
                    .unwrap_or(0);
                OwnerSessionIdentity {
                    template,
                    generation,
                    occurrence: u64::from(lineage.agent_depth),
                }
            }
        };
        let next = identity
            .generation
            .checked_add(1)
            .ok_or(SessionIdentityError::CounterOverflow)?;
        let scope = self.identity_scope.borrow();
        let id = scope.mint.borrow_mut().mint(
            IdentityKind::Session,
            scope.coordinate(
                &identity.template,
                identity.generation,
                identity.occurrence,
                0,
                0,
            ),
        )?;
        drop(scope);
        match lineage {
            None => self.next_owner_identity.set(next),
            Some(lineage) => {
                self.child_identity_counters
                    .borrow_mut()
                    .insert(lineage.parent_correlation_id.clone(), next);
            }
        }
        self.identity_started.set(true);
        Ok((id, identity))
    }

    fn mint_owner_request(
        &self,
        state: &crate::scheduling::session::SessionState,
    ) -> std::result::Result<Uuid, crate::scheduling::session::SessionIdentityError> {
        use crate::scheduling::session::SessionIdentityError;
        use aiperf_core::dispatch::identity::IdentityKind;
        let identity = state.identity.borrow();
        let identity = identity
            .as_ref()
            .ok_or_else(|| SessionIdentityError::Unconfigured(state.id.clone()))?;
        let attempt = state.identity_attempt.get();
        let next = attempt
            .checked_add(1)
            .ok_or(SessionIdentityError::CounterOverflow)?;
        let scope = self.identity_scope.borrow();
        let id = scope.mint.borrow_mut().mint(
            IdentityKind::Request,
            scope.coordinate(
                &identity.template,
                identity.generation,
                identity.occurrence,
                u64::from(state.issued.get()),
                attempt,
            ),
        )?;
        state.identity_attempt.set(next);
        self.identity_started.set(true);
        Ok(id)
    }

    /// Issue one authored turn of `guard`'s session and await its settlement.
    ///
    /// One awaitable issue over the existing issue path: the terminal
    /// completion callback only fulfils the oneshot this awaits, so the HTTP
    /// request, the record and the session state settle together. A refusal is
    /// [`TurnWaitError::Refused`](crate::scheduling::session::TurnWaitError::Refused); a
    /// dropped completion sender is
    /// [`TurnWaitError::Aborted`](crate::scheduling::session::TurnWaitError::Aborted) when
    /// the scheduler's abort epoch moved since issue (the grace-escalation
    /// `cancel_all`) and
    /// [`TurnWaitError::SettlementLost`](crate::scheduling::session::TurnWaitError::SettlementLost)
    /// otherwise — the epoch comparison makes
    /// the result independent of which task the scheduler polls first.
    ///
    /// `cancel` is the turn's one cancellation input: it goes straight to
    /// [`TurnDispatcher::dispatch_turn_cancellable`], with no bridge task.
    pub async fn issue_turn_and_wait(
        self: &Rc<Self>,
        guard: &SessionGuard,
        turn: crate::multiturn::AuthoredTurn,
        cancel: &CancellationToken,
        on_first_token: FirstTokenHandler,
    ) -> Result<(IssuedCredit, TurnDispatchOutcome), crate::scheduling::session::TurnWaitError>
    {
        self.issue_agent_turn_and_wait(
            guard,
            turn,
            cancel,
            on_first_token,
            AgentTurnContext::default(),
            false,
        )
        .await
    }

    /// Issue one native agent wire try. Retries extend the physical plan
    /// eagerly; additional recovery work extends it on exhaustion, including
    /// a normal continuation after sub-calls consumed the authored slots.
    /// Owner liveness holds the conversation without adding owed turns.
    pub async fn issue_agent_turn_and_wait(
        self: &Rc<Self>,
        guard: &SessionGuard,
        turn: crate::multiturn::AuthoredTurn,
        cancel: &CancellationToken,
        on_first_token: FirstTokenHandler,
        context: AgentTurnContext,
        is_agent: bool,
    ) -> Result<(IssuedCredit, TurnDispatchOutcome), crate::scheduling::session::TurnWaitError>
    {
        let AgentTurnContext {
            retry_of,
            allowance_admission,
            persistence_binding,
        } = context;
        let state = &guard.state;
        // Fail closed BEFORE any issuance bookkeeping when the bound scope has
        // no producer registration for this logical call: a request issued
        // without it could never be proven, so nothing may be issued. No state
        // has been touched yet, so there is nothing to roll back.
        if let Some((scope, call_index)) = &persistence_binding
            && !matches!(scope.model_privacy(&state.id, *call_index), Ok(Some(_)))
        {
            tracing::warn!(
                "persistence producer registration missing before issuance; \
                 the attempt's provenance is fail-closed"
            );
            return Err(crate::scheduling::session::TurnWaitError::SettlementLost);
        }
        // Claim before owner acquisition or turn reservations. Failure creates
        // no guard/credit and cannot retire another session during cleanup.
        let request_uuid = self.mint_owner_request(state).map_err(|error| {
            self.record_fatal_error(anyhow::anyhow!(error));
            crate::scheduling::session::TurnWaitError::SettlementLost
        })?;
        let previous_plan = state.planned.get();
        let observer = self.turn_lifecycle_observer.borrow().clone();
        if is_agent && state.issued.get() == 0 {
            // Map lifetime belongs to every agent guard, including DAG children;
            // phase and counter owner leases below belong only to roots.
            self.owner_sessions.borrow_mut().insert(state.id.clone());
        }
        if is_agent && state.lineage.is_none() && !state.has_owner_lease.get() {
            self.counter
                .borrow_mut()
                .open_owner_session()
                .map_err(|error| {
                    tracing::warn!(%error, "agent owner acquisition failed");
                    crate::scheduling::session::TurnWaitError::Refused(
                        TurnIssueRefusal::LifecycleRejected,
                    )
                })?;
            if let Some(observer) = observer.as_ref()
                && let Err(error) = observer.on_owner_session_opened()
            {
                self.counter
                    .borrow_mut()
                    .close_owner_session()
                    .map_err(|rollback| {
                        tracing::warn!(%rollback, "agent owner acquisition rollback failed");
                        crate::scheduling::session::TurnWaitError::SettlementLost
                    })?;
                tracing::debug!(%error, "phase refused agent owner acquisition");
                return Err(crate::scheduling::session::TurnWaitError::Refused(
                    TurnIssueRefusal::LifecycleRejected,
                ));
            }
            state.has_owner_lease.set(true);
        }
        let mut has_reserved_root_turn = false;
        // A retry pads eagerly; other agent tries pad on physical exhaustion,
        // including a normal continuation after recovery consumed the slots.
        // Both reuse the per-issue reservation with refund on refusal. The
        // runner's logical `model_calls` budget and session fold are unchanged.
        let beyond_plan = state.issued.get() >= state.planned.get().get();
        if is_agent && (retry_of.is_some() || beyond_plan) {
            let Some(planned) = state
                .planned
                .get()
                .get()
                .checked_add(1)
                .and_then(NonZeroU32::new)
            else {
                return Err(crate::scheduling::session::TurnWaitError::Refused(
                    TurnIssueRefusal::LifecycleRejected,
                ));
            };
            if state.issued.get() > 0 && state.lineage.is_none() {
                // A root auxiliary try adds a physical request beyond the
                // turn-zero reservation. Extend before the SessionCount
                // admission check; refusal below rolls the unissued
                // reservation back.
                self.counter
                    .borrow_mut()
                    .reserve_session_turn()
                    .map_err(|error| {
                        tracing::warn!(%error, "agent auxiliary turn reservation failed");
                        crate::scheduling::session::TurnWaitError::Refused(
                            TurnIssueRefusal::LifecycleRejected,
                        )
                    })?;
                if let Some(observer) = observer.as_ref()
                    && let Err(error) = observer.on_retry_reserved()
                {
                    self.counter
                        .borrow_mut()
                        .release_session_turn()
                        .map_err(|rollback| {
                            tracing::warn!(%rollback, "agent auxiliary turn reservation rollback failed");
                            crate::scheduling::session::TurnWaitError::SettlementLost
                        })?;
                    tracing::debug!(%error, "phase refused auxiliary turn reservation");
                    return Err(crate::scheduling::session::TurnWaitError::Refused(
                        TurnIssueRefusal::LifecycleRejected,
                    ));
                }
                has_reserved_root_turn = true;
            }
            state.planned.set(planned);
        }
        let turn_index = state.issued.get() as usize;
        let planned_turns = state.planned.get().get() as usize;
        // The physical plan is logical calls plus admitted auxiliary tries
        // (retries and recovery sub-calls), padded at issue above. Owner
        // finality is separate; issuing past this plan is a caller error.
        debug_assert!(
            turn_index < planned_turns,
            "session {} issued turn {turn_index} beyond its {planned_turns} planned turns",
            state.id,
        );
        let mut turn = crate::multiturn::authored_turn(
            crate::multiturn::AuthoredTurnStamp {
                session_id: state.id.clone(),
                correlation_id: state.id.clone(),
                turn_index,
                planned_turns,
                is_owner_managed: is_agent,
            },
            turn,
            self.credit_phase(),
            request_uuid,
        );
        // A delegated child's turns carry its lineage and DAG-child
        // accounting; a root session keeps the authored root defaults.
        if let Some(lineage) = &state.lineage {
            turn.accounting = TurnAccounting::DagChild;
            turn.agent_depth = lineage.agent_depth;
            turn.parent_correlation_id = Some(lineage.parent_correlation_id.clone());
            turn.root_correlation_id = Some(lineage.root_correlation_id.clone());
        }
        let turn_uuid = turn.uuid;
        let (settlement, wait) = tokio::sync::oneshot::channel();
        let in_flight = crate::scheduling::session::InFlightTurn::new(self, state);
        let issued_abort_epoch = self.scheduler.abort_epoch();
        let issued = self.issue_turn_internal(
            turn,
            self.clock.now_ns(),
            None,
            on_first_token,
            Box::new(move |credit, outcome| {
                // This is the one callback that hands the settled pair to
                // another task, so it must own them: the runtime lends the
                // values and keeps them for the record processors.
                let credit = credit.clone();
                let outcome = outcome.clone();
                Box::pin(async move {
                    // The session task awaits settlement; a dropped receiver
                    // means it was aborted, and the lease drop retires below.
                    let _ = settlement.send((credit, outcome));
                    // The in-flight lease releases only after the settlement
                    // send above, so a closing guard observes this turn
                    // settled before it can retire.
                    drop(in_flight);
                })
            }),
            Some(cancel.clone()),
            None,
            allowance_admission,
            None,
        );
        if let Err(refusal) = issued {
            state.planned.set(previous_plan);
            if has_reserved_root_turn {
                let worker = self.counter.borrow_mut().release_session_turn();
                let phase = observer
                    .as_ref()
                    .map_or(Ok(()), |observer| observer.on_retry_released());
                if worker.is_err() || phase.is_err() {
                    tracing::warn!(worker = ?worker, phase = ?phase, "agent auxiliary turn reservation rollback failed");
                    return Err(crate::scheduling::session::TurnWaitError::SettlementLost);
                }
            }
            return Err(crate::scheduling::session::TurnWaitError::Refused(refusal));
        }
        // Issuance succeeded and is accounted as such before the binding below:
        // the retry link and the issued counter describe the wire request that
        // now exists, whatever its provenance outcome.
        if let Some(previous) = retry_of {
            self.dispatcher.record_retry_link(turn_uuid, previous);
        }
        state.issued.set(state.issued.get() + 1);
        // Bind this request's record UUID to its registered logical call NOW,
        // before settlement: an aborted, failed, or retried request still
        // leaves a captured row, and that row must stay proven. A refused turn
        // was never issued and is never bound. The registration was validated
        // before issue, so a residual conflict (a reassigned UUID) is a
        // provenance invariant violation: cancel the issued turn, drain its
        // settlement so the in-flight lease retires, and fail the call closed.
        if let Some((scope, call_index)) = persistence_binding
            && scope
                .register_model_record(turn_uuid, &state.id, call_index)
                .is_err()
        {
            tracing::warn!(
                "persistence producer identity conflict for an issued request; \
                 the attempt's provenance is fail-closed"
            );
            cancel.cancel();
            let _ = wait.await;
            return Err(crate::scheduling::session::TurnWaitError::SettlementLost);
        }
        wait.await.map_err(|_| {
            if self.scheduler.abort_epoch() != issued_abort_epoch {
                crate::scheduling::session::TurnWaitError::Aborted
            } else {
                crate::scheduling::session::TurnWaitError::SettlementLost
            }
        })
    }

    /// A read-only view of the stop signal. Pin and `enable()` the returned
    /// `Notified` BEFORE the `can_issue` check it guards, so a `stop_reached`
    /// notification landing between the check and the await is not lost.
    pub fn stop_notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.stop_reached.notified()
    }

    /// Retire one opened session at every owner of per-session state.
    ///
    /// Runs at most once per session (the shared state's retirement latch), on
    /// whichever side is last. The runtime maps release at retirement on every
    /// end: the removes are idempotent, so the earlier release points (a
    /// turn-0 refusal handing back its `session_url_indices` entry at issue, a
    /// full-length session's final turn removing both maps at settlement) cost
    /// nothing, and an aborted or faulted final turn — which settles neither
    /// way — is covered here. A retirement that completes the configured
    /// sending bounds notifies `stop_reached`, so a `SessionCount` phase whose
    /// last session closes early finishes instead of hanging.
    pub fn retire_session_state(
        &self,
        state: &crate::scheduling::session::SessionState,
        end: SessionEnd,
    ) -> Result<RetireOutcome, RetireError> {
        let planned = u64::from(state.planned.get().get());
        let issued = u64::from(state.issued.get());
        self.active_session_numbers.borrow_mut().remove(&state.id);
        self.session_url_indices.borrow_mut().remove(&state.id);
        self.owner_sessions.borrow_mut().remove(&state.id);
        self.child_identity_counters.borrow_mut().remove(&state.id);
        if issued > 0 {
            // A cancelled/aborted final dispatch can drop its HTTP future before
            // the ordinary final-turn release arm. Retire transport state for
            // every issued guard; already-released sessions make this a no-op.
            // Cleanup precedes fallible accounting, so faults cannot leak it.
            self.dispatcher.close_session(&state.id);
        }
        if state.lineage.is_some() {
            // A delegated child's turns were DAG-child turns: they added no
            // session turns to the issuer's counter and opened no phase
            // bracket, so there is nothing to retire there.
            return Ok(RetireOutcome::default());
        }
        let has_owner_lease = state.has_owner_lease.replace(false);
        let counter_result = {
            let mut counter = self.counter.borrow_mut();
            let closed = if has_owner_lease {
                counter
                    .close_owner_session()
                    .map_err(|_| RetireError::OwnerSessionUnderflow)
            } else {
                Ok(())
            };
            let retired = counter.retire_session(planned, issued, &self.stop);
            closed.and(retired).map(|mut outcome| {
                if has_owner_lease {
                    let snapshot = counter.run_state(self.start_ns, false);
                    outcome.is_sending_complete |= self
                        .stop
                        .total_expected_requests
                        .is_some_and(|expected| snapshot.requests_sent >= expected)
                        || self.stop.expected_num_sessions.is_some_and(|expected| {
                            snapshot.sent_sessions >= expected
                                && snapshot.root_requests_sent >= snapshot.total_session_turns
                                && snapshot.open_owner_sessions == 0
                        });
                }
                outcome
            })
        };
        let observer = self.turn_lifecycle_observer.borrow().clone();
        let observer_result = match observer.as_ref() {
            Some(observer) => {
                let retirement = SessionRetirement {
                    session_id: &state.id,
                    planned,
                    issued,
                    end,
                };
                if has_owner_lease {
                    observer.on_owner_session_retired(&retirement)
                } else {
                    observer.on_session_retired(&retirement)
                }
                .map(Some)
            }
            None => Ok(None),
        };
        // Both sides always run: on a fault the phase's bracket still closes
        // (finish_branch_work) instead of leaving the phase hung on pending
        // branch work, and the error reaches the caller either way.
        let mut outcome = counter_result?;
        if let Some(observer_outcome) = observer_result? {
            outcome.is_sending_complete |= observer_outcome.is_sending_complete;
        }
        if outcome.is_sending_complete {
            self.stop_reached.notify_waiters();
        }
        Ok(outcome)
    }

    /// Release a retired session's runtime identity maps, sticky routing, and transport state.
    pub(crate) fn close_session(&self, session_id: &str) {
        // The authored final turn never routes, so generic settlement cannot
        // release these entries. Keep them bounded by live concurrency.
        self.active_session_numbers.borrow_mut().remove(session_id);
        self.session_url_indices.borrow_mut().remove(session_id);
        self.dispatcher.close_session(session_id);
    }

    /// End a root conversation early after a turn was truncated at the
    /// output-token cap.
    ///
    /// Releases the conversation's unsent turns from the session-turn
    /// reservation (so a session-count run whose last conversation ends early
    /// still completes), attributes the early end to truncation, and mirrors it
    /// into the phase observer. The truncated turn itself stays measured.
    pub fn end_conversation_on_truncation(
        &self,
        session_id: &str,
        skipped_turns: u64,
    ) -> Result<RetireOutcome, RetireError> {
        let outcome = self
            .counter
            .borrow_mut()
            .end_session_early(skipped_turns, &self.stop)?;
        // The authored final turn never routes, so release both identity maps,
        // the sticky binding, and transport state here rather than leaving
        // least-loaded pinned.
        self.close_session(session_id);
        if let Some(observer) = self.turn_lifecycle_observer.borrow().as_ref() {
            observer.on_conversation_ended_on_truncation(skipped_turns);
        }
        if outcome.is_sending_complete {
            self.stop_reached.notify_waiters();
        }
        Ok(outcome)
    }

    /// Count a session retirement fault, so the run report marks its session
    /// accounting incomplete. On the drop/backstop paths this counter is the
    /// only signal; a close-path fault is also returned to the closer.
    pub fn record_session_retire_error(&self, error: RetireError) {
        self.session_retire_errors
            .set(self.session_retire_errors.get() + 1);
        tracing::warn!(error = %error, "session retirement fault");
    }

    /// Session retirement faults recorded on any path (0 in a healthy run).
    pub fn session_retire_errors(&self) -> u64 {
        self.session_retire_errors.get()
    }

    /// Wait until `target_ns`, returning `false` if a stop condition becomes
    /// active first. The duration bound itself is included even when no other
    /// issuance occurs to send a notification.
    pub async fn wait_until_or_stop(&self, target_ns: i64) -> bool {
        self.wait_until_or_stop_before(target_ns, None).await
    }

    /// Wait until `target_ns`, refusing it when `deadline_ns` arrives first.
    ///
    /// Streaming relative replay establishes its duration origin at the first
    /// emitted action, after source preparation, rather than at run bootstrap.
    /// Other workloads leave `deadline_ns` absent and use their configured
    /// runtime duration unchanged.
    pub async fn wait_until_or_stop_before(
        &self,
        target_ns: i64,
        deadline_ns: Option<i64>,
    ) -> bool {
        loop {
            let stop_event = self.stop_reached.notified();
            if !self.can_issue(false) {
                return false;
            }
            let mut effective_target = target_ns;
            if let Some(deadline_ns) = deadline_ns {
                effective_target = effective_target.min(deadline_ns);
            }
            if self.enforce_stop
                && let Some(duration_ns) = self.stop.expected_duration_ns
            {
                // Match refusal's current-phase deadline, not the shared transport origin.
                effective_target =
                    effective_target.min(self.phase_start_ns().saturating_add(duration_ns));
            }
            let wait_ns = effective_target.saturating_sub(self.clock.now_ns());
            if wait_ns <= 0 {
                return self.can_issue(false)
                    && self.clock.now_ns() >= target_ns
                    && deadline_ns.is_none_or(|deadline_ns| self.clock.now_ns() < deadline_ns);
            }
            // Arm the absolute target, not a duration measured from the read
            // above: the work between that read and the arm (descriptor
            // checkout, reactor registration) would otherwise be added to every
            // wake. The loop still re-checks, so a backend without a native
            // absolute timer keeps the same guarantee.
            let sleep = self.clock.clone().sleep_until(effective_target);
            tokio::pin!(sleep);
            tokio::pin!(stop_event);
            tokio::select! {
                _ = &mut sleep => {
                    if self.clock.now_ns() < target_ns && !self.can_issue(false) {
                        return false;
                    }
                    return self.can_issue(false)
                        && self.clock.now_ns() >= target_ns
                        && deadline_ns.is_none_or(|deadline_ns| self.clock.now_ns() < deadline_ns);
                }
                _ = &mut stop_event => {
                    if !self.can_issue(false) {
                        return false;
                    }
                }
            }
        }
    }

    /// Total planned turns across admitted sessions (the CreditCounter's
    /// reservation total). Test/diagnostic surface for the session lifecycle.
    #[doc(hidden)]
    pub fn total_session_turns(&self) -> u64 {
        self.counter
            .borrow()
            .run_state(self.start_ns, false)
            .total_session_turns
    }

    /// Freeze the collector and detailed timing trace into a report.
    ///
    /// The report's `native_metrics` is empty: the runtime owns no metric
    /// accumulator. A caller that injected one finalizes it through
    /// [`Self::finish_at_with`].
    pub fn finish(
        &self,
        strategy: impl Into<String>,
        user_control: Option<UserControlSnapshot>,
    ) -> ScheduledRunReport {
        self.finish_at(self.clock.now_ns(), strategy, user_control)
    }

    /// Freeze the collector at a previously captured absolute clock boundary.
    ///
    /// A virtual-time backend can capture this after its last live event, exit
    /// the Tokio `LocalSet`, and perform the aggregate/report reduction later
    /// without changing the run's effective wall time or terminal fallbacks.
    /// The report's `native_metrics` is empty, as for [`Self::finish`].
    pub fn finish_at(
        &self,
        end_ns: i64,
        strategy: impl Into<String>,
        user_control: Option<UserControlSnapshot>,
    ) -> ScheduledRunReport {
        self.finish_at_with(end_ns, strategy, user_control, AccumulatorSummary::new)
    }

    /// [`Self::finish_at`], with the caller's native-metrics reduction.
    ///
    /// `native_metrics` is the caller's already-drained finalizer for its
    /// injected measurement observer. It runs alongside the collector
    /// reduction on the rayon pool when parallel report reduction is enabled,
    /// and inline otherwise.
    pub fn finish_at_with(
        &self,
        end_ns: i64,
        strategy: impl Into<String>,
        user_control: Option<UserControlSnapshot>,
        native_metrics: impl FnOnce() -> AccumulatorSummary + Send,
    ) -> ScheduledRunReport {
        let wall_ms = end_ns.saturating_sub(self.start_ns) as f64 / 1_000_000.0;
        let (turns, schedule_timing) = {
            let mut recorder = self.recorder.borrow_mut();
            let analysis = recorder.analysis();
            (std::mem::take(&mut recorder.records), analysis)
        };
        let collector = self.collector.take();
        let (performance, native_metrics) = if self.parallel_report_reduction.get() {
            rayon::join(
                || collector.finish().with_wall_time_ms(wall_ms),
                native_metrics,
            )
        } else {
            (
                collector.finish().with_wall_time_ms(wall_ms),
                native_metrics(),
            )
        };
        ScheduledRunReport {
            strategy: strategy.into(),
            performance,
            native_metrics,
            schedule_timing,
            turns,
            user_control,
            branch_stats: None,
            session_retire_errors: self.session_retire_errors.get(),
        }
    }
}

/// Schedule-generating workload seam shared across online and offline backends.
#[async_trait(?Send)]
pub trait Workload {
    /// Stable strategy label used in reports.
    fn name(&self) -> &'static str;

    /// Bind phase-owned sessions before the phase starts issuing work.
    /// Repeated setup must not consume additional source draws.
    async fn setup(&self) -> Result<()> {
        Ok(())
    }

    /// Mark a dataset-sized full pass for setup-time sampler realignment.
    fn set_full_pass(&mut self, _phase_draw_base: u64) {}

    /// Select the session lifecycle reported by the phase, not its stop budgets.
    fn session_stats_contract(&self) -> crate::timing::phase::SessionStatsContract {
        crate::timing::phase::SessionStatsContract::OwnerLifecycle
    }

    /// Generate and drain all scheduled work through `runtime`.
    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> Result<()>;

    /// Seal source production before a successor can enter setup.
    /// Reporting is synchronous; successor setup owns any peer rendezvous.
    fn sending_sealed(&self) -> Result<()> {
        Ok(())
    }

    /// Settle strategy-owned pending work after the runner cancels dispatch
    /// timers at the sending boundary. The execute future may already be gone;
    /// in-flight credit callbacks remain eligible until phase drain finishes.
    fn on_sending_complete(&self) {}

    /// Retire strategy-owned state after every accepted callback has drained,
    /// before final counters are sampled. This must not depend on execute's tail.
    fn on_phase_complete(&self) {}

    /// Optional final user-control snapshot.
    fn user_control_snapshot(&self) -> Option<UserControlSnapshot> {
        None
    }

    /// Optional workload branch counters, sampled after phase work drains.
    fn branch_stats_snapshot(
        &self,
    ) -> Option<aiperf_core::model::report::report_output::BranchStats> {
        None
    }

    /// Whether issuance has a credit timestamp distinct from a fixed authored
    /// schedule. Disabling this omits credit-to-start/effective latency metrics.
    fn has_credit_timestamps(&self) -> bool {
        true
    }
}

/// One-pass, single-turn dataset workload over the ordinary scheduled runtime.
///
/// This is not accuracy-specific: it is the dataset equivalent of the synthetic
/// closed-loop path. The supplied [`ConversationSource`] owns sampling and
/// endpoint materialization; this workload owns only bounded issuance.
pub struct SingleTurnDatasetWorkload {
    conversations: Rc<RefCell<Box<dyn ConversationSource>>>,
    request_count: usize,
    slots: Rc<SlotPool>,
    full_pass: Option<u64>,
}

impl SingleTurnDatasetWorkload {
    /// Validate a non-empty single-turn source and concurrency limit.
    pub fn new(conversations: Box<dyn ConversationSource>, concurrency: usize) -> Result<Self> {
        if concurrency == 0 {
            return Err(anyhow!("dataset concurrency must be greater than zero"));
        }
        let request_count = conversations.conversations().len();
        if request_count == 0 {
            return Err(anyhow!("single-turn dataset has no conversations"));
        }
        for conversation in conversations.conversations() {
            if conversation.turns.len() != 1 {
                return Err(anyhow!(
                    "single-turn dataset conversation {:?} has {} turns",
                    conversation.conversation_id,
                    conversation.turns.len()
                ));
            }
        }
        Ok(Self {
            conversations: Rc::new(RefCell::new(conversations)),
            request_count,
            slots: Rc::new(SlotPool::new(concurrency)),
            full_pass: None,
        })
    }

    /// Session admission pool used by optional normal-pipeline actuators.
    pub fn session_slots(&self) -> Rc<SlotPool> {
        self.slots.clone()
    }
}

#[async_trait(?Send)]
impl Workload for SingleTurnDatasetWorkload {
    fn name(&self) -> &'static str {
        "single_turn_dataset"
    }

    async fn setup(&self) -> Result<()> {
        if let Some(base) = self.full_pass {
            self.conversations.borrow_mut().start_full_pass(base)?;
        }
        Ok(())
    }

    fn set_full_pass(&mut self, phase_draw_base: u64) {
        self.full_pass = Some(phase_draw_base);
    }

    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> Result<()> {
        for _ in 0..self.request_count {
            let guard = self.slots.acquire().await;
            let session = self.conversations.borrow_mut().next(None)?;
            let turn = session.build_first_turn(
                Some(1),
                aiperf_core::dispatch::turn::TurnBuildOptions {
                    phase: runtime.credit_phase(),
                    ..Default::default()
                },
            )?;
            let issued = runtime.issue_turn(
                turn,
                runtime.now_ns(),
                None,
                Box::new(move |_credit, _outcome| {
                    Box::pin(async move {
                        drop(guard);
                    })
                }),
            );
            if !issued {
                break;
            }
        }
        Ok(())
    }
}

/// Ancillary policies injected into the scheduled issuer.
pub struct ScheduledAncillaryPolicies {
    /// Per-turn post-send cancellation decisions.
    pub cancellation_policy: Option<Box<dyn CancellationPolicy>>,
    /// Turn-0 endpoint selector; continuation pinning is owned by the runtime.
    pub url_selector: Option<Box<dyn UrlSelector>>,
    /// Phase passed to cancellation policy (warmup disables cancellation).
    pub phase: Phase,
}

impl Default for ScheduledAncillaryPolicies {
    fn default() -> Self {
        Self {
            cancellation_policy: None,
            url_selector: None,
            phase: Phase::Profiling,
        }
    }
}

#[cfg(test)]
mod tests;

impl IssuanceGate for crate::adaptive::AdaptiveScale {
    fn can_issue(&self) -> bool {
        !self.should_stop_sending()
    }
}
