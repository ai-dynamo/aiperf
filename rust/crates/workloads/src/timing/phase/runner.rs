// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clock-native single-phase execution driver.
//!
//! The ordering in [`ClockPhaseRunner`] is: configure → setup →
//! start → progress → ramps → issuance → sending timeout/freeze → return grace
//! → cancel → drain → force completion. Transport, workload, scheduler, and
//! ramp ownership stay behind [`PhaseExecution`], so the same driver works with
//! real HTTP, an HTTP mock, or an in-process simulated sink.

use std::cell::{Cell, RefCell};
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::model::report::oracle_log::phase::PhaseEventWaitStarted;
use aiperf_core::model::report::oracle_log::phase::PhaseEventWaitTimedOut;
use aiperf_core::model::report::oracle_log::phase::PhaseWait;
use aiperf_core::model::report::oracle_log::phase::PhaseWaitEvent;
use anyhow::Result;
use tokio::sync::Notify;
use tokio::task::JoinHandle;

use super::config::DISABLED_PROGRESS_INTERVAL_NS;
use crate::timing::{PhaseKind, RunState, SharedRunState, StopChecker};

use super::{
    PhaseBranchStats, PhaseCompletionReason, PhaseConfig, PhaseConfigError, PhaseLifecycle,
    PhaseLifecycleError, PhaseObserver, PhaseProgress, PhaseProgressError, PhaseReturn,
    PhaseReturnOutcome, PhaseSend, PhaseSendOutcome, PhaseStats, RetireError, RetireOutcome,
    SessionRetirement,
};

/// Boxed `!Send` future used by phase extension traits.
pub type LocalPhaseFuture<T> = Pin<Box<dyn Future<Output = T> + 'static>>;

type SharedAbortHandler = Rc<RefCell<Option<Rc<dyn Fn(super::RunAbort)>>>>;

/// Optional phase-owned actuator/ramp lifecycle.
pub trait ScheduledPhaseController {
    /// Start actuators before phase issuance begins.
    fn start(&self) -> Result<()>;

    /// Stop and join actuators at sending handoff.
    fn stop(&self) -> LocalPhaseFuture<Result<()>>;

    /// Resolve when controller policy independently requires issuance to stop.
    ///
    /// Ramps never resolve this future. Adaptive controllers use it to wake a
    /// workload that may otherwise be sleeping until a distant arrival time.
    fn wait_until_stop(&self) -> LocalPhaseFuture<()> {
        Box::pin(std::future::pending())
    }
}

/// Error returned by an injected phase execution strategy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseExecutionError {
    message: String,
}

impl PhaseExecutionError {
    /// Create an execution error with user-facing context.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// The execution error message.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl Display for PhaseExecutionError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for PhaseExecutionError {}

/// Slots recovered after cancelled requests failed to return.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReleasedStuckSlots {
    /// Session slots recovered.
    pub session: u64,
    /// Prefill slots recovered.
    pub prefill: u64,
}

struct CancellationSignal {
    cancelled: Cell<bool>,
    forced: Cell<bool>,
    notify: Notify,
    force_notify: Notify,
}

impl CancellationSignal {
    fn new() -> Self {
        Self {
            cancelled: Cell::new(false),
            forced: Cell::new(false),
            notify: Notify::new(),
            force_notify: Notify::new(),
        }
    }

    fn cancel(&self) {
        if !self.cancelled.replace(true) {
            self.notify.notify_waiters();
        }
    }

    fn force(&self) {
        self.cancel();
        if !self.forced.replace(true) {
            self.force_notify.notify_waiters();
        }
    }

    async fn wait_for_force(&self) {
        loop {
            let notified = self.force_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.forced.get() {
                return;
            }
            notified.await;
        }
    }

    async fn wait(&self) {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.cancelled.get() {
                return;
            }
            notified.await;
        }
    }
}

/// Local-loop context shared with one phase execution strategy.
///
/// Issuers mutate progress synchronously and dispatch asynchronously; lifecycle
/// transitions remain runner-owned.
#[derive(Clone)]
pub struct PhaseContext {
    clock: Rc<dyn Clock>,
    lifecycle: Rc<RefCell<PhaseLifecycle>>,
    progress: PhaseProgress,
    stop_checker: Arc<StopChecker>,
    cancellation: Rc<CancellationSignal>,
    /// Profiling-only abort latch for `--failed-request-threshold`.
    failed_request_abort: Option<Rc<FailedRequestAbort>>,
    /// Whole-run typed abort, shared with `RunnerInner` so `abort_reason()`
    /// retains threshold and progress-stall failures after cancellation.
    run_abort_reason: Rc<RefCell<Option<super::RunAbort>>>,
    abort_handler: SharedAbortHandler,
    /// Cross-thread mirror of [`Self::run_state`], republished synchronously at
    /// every progress or lifecycle mutation. A backend that dispatches on
    /// another OS thread (the graph thread-per-core placement) reads its stop
    /// conditions against this snapshot; the `!Send` progress and lifecycle
    /// state itself never leaves the coordinator thread.
    run_state_mirror: SharedRunState,
}

/// Soft-cancel the phase when profiling `errors/total` exceeds a ratio.
struct FailedRequestAbort {
    threshold: f64,
    grace_floor: u64,
    triggered: Cell<bool>,
}

impl PhaseContext {
    #[allow(clippy::too_many_arguments)]
    fn new(
        clock: Rc<dyn Clock>,
        lifecycle: Rc<RefCell<PhaseLifecycle>>,
        progress: PhaseProgress,
        stop_checker: Arc<StopChecker>,
        cancellation: Rc<CancellationSignal>,
        failed_request_abort: Option<Rc<FailedRequestAbort>>,
        run_abort_reason: Rc<RefCell<Option<super::RunAbort>>>,
        abort_handler: SharedAbortHandler,
        run_state_mirror: SharedRunState,
    ) -> Self {
        let context = Self {
            clock,
            lifecycle,
            progress,
            stop_checker,
            cancellation,
            failed_request_abort,
            run_abort_reason,
            abort_handler,
            run_state_mirror,
        };
        // Publish before any reader can observe the default snapshot: an
        // all-zero `started_at_ns` would read as an already-elapsed duration.
        context.publish_run_state();
        context
    }

    fn run_state(&self) -> RunState {
        let lifecycle = self.lifecycle.borrow().snapshot();
        let counters = self.progress.snapshot();
        RunState {
            requests_sent: counters.requests_sent,
            root_requests_sent: counters.root_requests_sent,
            sent_sessions: counters.sent_sessions,
            total_session_turns: counters.total_session_turns,
            open_owner_sessions: counters.open_owner_sessions,
            cancelled: lifecycle.was_cancelled,
            sending_complete: matches!(
                lifecycle.state,
                super::PhaseState::SendingComplete | super::PhaseState::Complete
            ),
            started_at_ns: lifecycle
                .started_at_ns
                .unwrap_or_else(|| self.clock.now_ns()),
        }
    }

    /// Publish phase-level changes to the atomic cross-thread mirror. Graph
    /// workers use their shared atomic wire budget between these transitions.
    fn publish_run_state(&self) {
        self.run_state_mirror.publish(self.run_state());
    }

    /// Actual lifecycle epoch, established after asynchronous phase setup.
    pub fn started_at_ns(&self) -> Option<i64> {
        self.lifecycle.borrow().snapshot().started_at_ns
    }

    /// Absolute clock instant of this phase's sending deadline, if one is
    /// authored and the phase has started.
    ///
    /// The deadline is the phase duration (never the return grace period). A
    /// fixed-schedule replay uses it to release recorded join holds at the
    /// sending cutoff, matching the oracle's `expire_replay_deadlines`.
    pub fn sending_deadline_ns(&self) -> Option<i64> {
        let remaining = self.lifecycle.borrow().time_left_ns(false)?;
        Some(self.clock.now_ns().saturating_add(remaining))
    }

    /// Injected clock used by every phase timer and execution strategy.
    pub fn clock(&self) -> Rc<dyn Clock> {
        self.clock.clone()
    }

    /// Clone the progress handle for direct observer/callback wiring.
    pub fn progress(&self) -> PhaseProgress {
        self.progress.clone()
    }

    /// Whether any additional root or continuation request may be issued.
    pub fn can_send_any(&self) -> bool {
        self.stop_checker
            .can_send_any(&self.run_state(), self.clock.now_ns())
    }

    /// Whether a new root session may be admitted.
    pub fn can_start_new_session(&self) -> bool {
        self.stop_checker
            .can_start_new_session(&self.run_state(), self.clock.now_ns())
    }

    /// Whether one reactively dispatched DAG child turn may be issued: only the
    /// conditions that apply to DAG children (cancellation, request count,
    /// duration), never session admission or the sending-complete latch.
    /// Mirrors Python's `can_send_child_turn` alias of `can_send_dag_child_turn` (pinned ai-dynamo/aiperf @ 30e1005d6).
    pub fn can_send_dag_child_turn(&self) -> bool {
        self.stop_checker
            .can_send_dag_child_turn(&self.run_state(), self.clock.now_ns())
    }

    /// Admit one tree independently of its first original request position.
    pub fn admit_tree_owner(&self, remaining_root_turns: u64) -> Result<(), PhaseProgressError> {
        if !self.can_start_new_session() {
            return Err(PhaseProgressError::TreeAdmissionClosed);
        }
        let outcome = self.progress.admit_tree_owner(remaining_root_turns);
        self.publish_run_state();
        outcome
    }

    /// Retire an admitted tree, including a tree with no root wire requests.
    pub fn retire_tree_owner(
        &self,
        retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        let outcome = self.progress.retire_tree_owner(retirement);
        self.publish_run_state();
        outcome
    }

    /// Hold an owner-managed root independently of its owed turns.
    pub fn open_owner_session(&self) -> Result<(), PhaseProgressError> {
        let outcome = self.progress.open_owner_session();
        self.publish_run_state();
        outcome
    }

    /// Reserve one physical retry before the phase admission check.
    pub fn reserve_session_turn(&self) -> Result<(), PhaseProgressError> {
        let outcome = self.progress.reserve_session_turn();
        self.publish_run_state();
        outcome
    }

    /// Roll back a retry refused before dispatch and republish admission state.
    pub fn release_session_turn(&self) -> Result<(), PhaseProgressError> {
        let outcome = self.progress.release_session_turn();
        self.publish_run_state();
        outcome
    }

    /// Retire an owner-managed root, including a full-plan terminal.
    pub fn retire_owner_session(
        &self,
        retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        let outcome = self.progress.retire_owner_session(retirement);
        self.publish_run_state();
        outcome
    }

    /// Atomically record one issued request.
    pub fn record_sent(&self, sent: PhaseSend) -> Result<PhaseSendOutcome, PhaseProgressError> {
        let outcome = self.progress.record_sent(sent);
        self.publish_run_state();
        outcome
    }

    /// Record one accepted wire request with its benchmark eligibility.
    pub fn record_sent_with_eligibility(
        &self,
        sent: PhaseSend,
        is_benchmark: bool,
    ) -> Result<PhaseSendOutcome, PhaseProgressError> {
        let outcome = self
            .progress
            .record_sent_with_eligibility(sent, is_benchmark);
        self.publish_run_state();
        outcome
    }

    /// Atomically record one admitted request batch before stop evaluation.
    pub fn record_sent_batch(
        &self,
        sent: &[PhaseSend],
    ) -> Result<Vec<PhaseSendOutcome>, PhaseProgressError> {
        let outcome = self.progress.record_sent_batch(sent);
        self.publish_run_state();
        outcome
    }

    /// Record an admitted graph node, even after its root source closed while
    /// the trace's branch-work lease still permits reactive children.
    pub fn record_graph_node_sent(
        &self,
        sent: PhaseSend,
    ) -> Result<PhaseSendOutcome, PhaseProgressError> {
        let outcome = self.progress.record_graph_node_sent(sent);
        if outcome.as_ref().is_ok_and(|sent| sent.is_final_request) {
            self.publish_run_state();
        }
        outcome
    }

    /// Record one issued DAG-child request and republish the run state when
    /// the increment completes sending. Unlike the root paths, the child arm
    /// never refuses after a freeze, mirroring Python's counter (pinned ai-dynamo/aiperf @ 30e1005d6).
    pub fn record_dag_child_sent(&self) -> PhaseSendOutcome {
        let outcome = self.progress.record_dag_child_sent();
        if outcome.is_final_request {
            self.publish_run_state();
        }
        outcome
    }

    /// Record one child wire request with its benchmark eligibility.
    pub fn record_dag_child_sent_with_eligibility(&self, is_benchmark: bool) -> PhaseSendOutcome {
        let outcome = self
            .progress
            .record_dag_child_sent_with_eligibility(is_benchmark);
        if outcome.is_final_request {
            self.publish_run_state();
        }
        outcome
    }

    /// Atomically record one terminal request.
    pub fn record_returned(&self, returned: PhaseReturn) -> PhaseReturnOutcome {
        let outcome = self.progress.record_returned(returned);
        if self.maybe_abort_on_failed_request_threshold() {
            self.publish_run_state();
        }
        outcome
    }

    fn abort_run(&self, abort: super::RunAbort) {
        if self.run_abort_reason.borrow().is_some() {
            return;
        }
        *self.run_abort_reason.borrow_mut() = Some(abort.clone());
        self.lifecycle.borrow_mut().cancel();
        self.cancellation.cancel();
        self.publish_run_state();
        let handler = self.abort_handler.borrow().clone();
        if let Some(handler) = handler {
            handler(abort);
        }
    }

    fn maybe_abort_on_failed_request_threshold(&self) -> bool {
        let Some(gate) = &self.failed_request_abort else {
            return false;
        };
        if gate.triggered.get() || self.cancellation.cancelled.get() {
            return false;
        }
        let counters = self.progress.snapshot();
        // Python counts returned records: successes plus errors, INCLUDING
        // post-send policy cancellation errors. Only task/phase cancellations
        // without a returned record are excluded from this denominator.
        let total = counters.requests_completed;
        if total < gate.grace_floor {
            return false;
        }
        let errors = counters.request_errors;
        let rate = errors as f64 / total as f64;
        if rate <= gate.threshold {
            return false;
        }
        if gate.triggered.replace(true) {
            return false;
        }
        tracing::warn!(
            errors,
            total,
            rate,
            threshold = gate.threshold,
            grace_floor = gate.grace_floor,
            "--failed-request-threshold exceeded; cancelling profiling phase"
        );
        let reason = format!(
            "{errors}/{total} profiling requests failed ({:.1}%), exceeding the --failed-request-threshold limit of {:.1}%. Check inference server logs.",
            rate * 100.0,
            gate.threshold * 100.0
        );
        self.abort_run(super::RunAbort {
            reason: super::RunAbortReason::FailedRequestThreshold,
            detail: reason,
        });
        true
    }

    /// Close one session whose terminal turn no wire return identifies,
    /// without synthesizing another wire return.
    pub fn record_session_terminal(&self, cancelled: bool) {
        self.progress.record_session_terminal(cancelled);
    }

    /// Retire one request-plane session's unissued turns, record its terminal,
    /// and republish the run state when the retirement completes sending.
    pub fn retire_session(
        &self,
        retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        let outcome = self.progress.retire_session(retirement)?;
        self.publish_run_state();
        Ok(outcome)
    }

    /// Record a first-token prefill release.
    pub fn record_first_token(&self) {
        self.progress.record_first_token();
    }

    /// Mark natural issuer exhaustion when no configured count bound fired.
    pub fn mark_all_sent(&self) {
        self.progress.mark_sending_complete();
        self.publish_run_state();
    }

    /// Workload-declared end of issuance: close sending and drain in-flight
    /// requests with no grace deadline ([`PhaseProgress::finish_issuance`]).
    pub fn finish_issuance(&self) {
        self.progress.finish_issuance();
        self.publish_run_state();
    }

    /// Workload-declared end of graph issuance: close root admissions and
    /// drain in-flight requests with no grace deadline
    /// ([`PhaseProgress::finish_graph_issuance`]).
    pub fn finish_graph_issuance(&self) {
        self.progress.finish_graph_issuance();
        self.publish_run_state();
    }

    /// Close graph root admissions without freezing active reactive children.
    pub fn close_graph_admissions(&self) {
        self.progress.close_graph_admissions();
        self.publish_run_state();
    }

    /// Register branch work that must drain before phase completion.
    pub fn begin_branch_work(&self) {
        self.progress.begin_branch_work();
    }

    /// Finish one unit of branch work and re-evaluate completion.
    pub fn finish_branch_work(&self) -> Result<bool, PhaseProgressError> {
        let result = self.progress.finish_branch_work();
        if self.progress.all_sent() {
            self.publish_run_state();
        }
        result
    }

    /// Whether external cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.cancellation.cancelled.get()
    }

    /// Wait for external cancellation.
    pub fn wait_cancelled(&self) -> LocalPhaseFuture<()> {
        let cancellation = self.cancellation.clone();
        Box::pin(async move { cancellation.wait().await })
    }
}

/// Workload/backend adapter driven by [`PhaseRunner`].
///
/// The default lifecycle hooks are no-ops. Implementations own their scheduler,
/// dispatch tasks, shared slot pools, and ramp handles; the runner owns their
/// ordering and deadlines. Methods are deliberately `!Send` and object-safe.
pub trait PhaseExecution {
    /// Apply this phase's caps to shared long-lived execution state.
    fn configure(&self, _config: &PhaseConfig) -> Result<(), PhaseExecutionError> {
        Ok(())
    }

    /// Perform asynchronous workload setup before the lifecycle starts.
    fn setup(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        Box::pin(async { Ok(()) })
    }

    /// Start phase ramps before the first request can be issued.
    fn start_ramps(&self) -> Result<(), PhaseExecutionError> {
        Ok(())
    }

    /// Execute the issuance strategy until its sending plan is exhausted.
    fn execute(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>>;

    /// Publish phase-boundary state after root production and pending work stop.
    /// A failed execution never publishes a successful sending handoff.
    fn sending_sealed(&self) -> Result<(), PhaseExecutionError> {
        Ok(())
    }

    /// Synchronously prevent the issuance loop from starting more work.
    fn stop_issuing(&self) {}

    /// Cancel deferred turns that have not begun dispatch.
    fn cancel_pending(&self) {}

    /// Ask every in-flight backend dispatch to cancel.
    fn cancel_inflight(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        Box::pin(async { Ok(()) })
    }

    /// Recover admission slots held by requests that will never return.
    fn release_stuck_slots(&self) -> ReleasedStuckSlots {
        ReleasedStuckSlots::default()
    }

    /// Stop and join every phase-owned ramp task.
    fn stop_ramps(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        Box::pin(async { Ok(()) })
    }

    /// Finalize phase-owned reports after every return has drained.
    /// `phase_succeeded` is false for `Failed`, including ramp-shutdown failure,
    /// so external success barriers must abort instead of acknowledging.
    ///
    /// This is intentionally separate from [`stop_ramps`](Self::stop_ramps): a
    /// seamless phase stops actuators at sending handoff but finalizes metrics
    /// only when its background return wait reaches COMPLETE.
    fn finalize(
        &self,
        _phase_succeeded: bool,
    ) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        Box::pin(async { Ok(()) })
    }

    /// Optional dataflow counters included with the terminal observation.
    fn branch_stats(&self) -> Option<PhaseBranchStats> {
        None
    }
}

/// Factory seam creating fresh execution state for each phase.
pub trait PhaseExecutionFactory {
    /// Create one phase execution adapter over the runner-owned context.
    fn create(&self, config: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution>;

    /// Cancel in-flight work shared across every active phase.
    ///
    /// The orchestrator invokes this before signalling individual runners.
    fn cancel_all(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        Box::pin(async { Ok(()) })
    }
}

/// Concrete execution adapter that immediately exhausts an empty plan.
pub struct NoopPhaseExecution;

impl PhaseExecution for NoopPhaseExecution {
    fn execute(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        Box::pin(async { Ok(()) })
    }
}

/// Factory for [`NoopPhaseExecution`], useful for lifecycle-only consumers.
#[derive(Default)]
pub struct NoopPhaseExecutionFactory;

impl PhaseExecutionFactory for NoopPhaseExecutionFactory {
    fn create(&self, _config: &PhaseConfig, _context: PhaseContext) -> Rc<dyn PhaseExecution> {
        Rc::new(NoopPhaseExecution)
    }
}

/// Object-safe single-phase driver seam.
pub trait PhaseRunner {
    /// Copy the phase configuration.
    fn config(&self) -> PhaseConfig;

    /// Run through sending, returning early only for seamless non-final phases.
    fn run(&self, is_final_phase: bool) -> LocalPhaseFuture<Result<PhaseStats, PhaseRunError>>;

    /// Wait for terminal phase completion after a seamless handoff.
    fn wait_complete(&self) -> LocalPhaseFuture<Result<PhaseStats, PhaseRunError>>;

    /// Request external cancellation without blocking the local loop.
    fn cancel(&self);

    /// Cancel and bypass the return-drain budget without skipping finalization.
    fn force_cancel(&self);

    /// Whether terminal finalization has completed.
    fn is_complete(&self) -> bool;

    /// Latest published credit snapshot, absent until profiling progress starts.
    fn progress_snapshot(&self) -> Option<PhaseStats> {
        None
    }

    /// Let a multi-phase owner judge retained snapshots on one shared cadence.
    fn delegate_progress_stall(&self) {}

    /// Install the whole-run cancellation notification, invoked at gate trip time.
    fn set_abort_handler(&self, _handler: Rc<dyn Fn(super::RunAbort)>) {}

    /// Latch a whole-run abort and cancel this runner.
    fn abort_run(&self, _abort: super::RunAbort) {
        self.cancel();
    }

    /// Whole-run abort reason detected by this phase (e.g.
    /// `--failed-request-threshold` exceeded), distinct from an ordinary
    /// phase-local or external SIGINT/SIGTERM cancellation. `None` unless
    /// this phase's run-abort condition tripped.
    fn abort_reason(&self) -> Option<super::RunAbort> {
        None
    }
}

/// The oracle's warmup progress heartbeat throttle:
/// during warmup the progress loop
/// emits one throttled INFO log line per
/// `AIPERF_SERVICE_WARMUP_PROGRESS_LOG_INTERVAL` so headless runs remain
/// observable when no interactive UI consumes progress messages. Armed only
/// for warmup phases with a positive interval; the first line lands one
/// interval after arming, matching the oracle's `next_warmup_log_at`.
struct WarmupHeartbeat {
    interval_ns: i64,
    next_at_ns: i64,
}

impl WarmupHeartbeat {
    fn new(kind: super::PhaseKind, interval_ns: i64, now_ns: i64) -> Option<Self> {
        (kind == super::PhaseKind::Warmup && interval_ns > 0).then(|| Self {
            interval_ns,
            next_at_ns: now_ns + interval_ns,
        })
    }

    /// Return the oracle's heartbeat line once the interval has elapsed, then
    /// re-arm one interval out from the emission instant, matching the
    /// oracle's `next_warmup_log_at = now + warmup_log_interval`.
    fn poll(&mut self, stats: &PhaseStats, now_ns: i64) -> Option<String> {
        if now_ns < self.next_at_ns {
            return None;
        }
        self.next_at_ns = now_ns + self.interval_ns;
        Some(format_warmup_progress(stats, now_ns))
    }
}

/// Format one warmup heartbeat exactly as the oracle's
/// `_format_warmup_progress`: the
/// returned target is `final_requests_sent or total_expected_requests` under
/// Python truthiness (a zero `final_requests_sent` falls through and a zero
/// target is omitted), and elapsed seconds run from the phase start to the
/// return end or `now_ns`.
fn format_warmup_progress(stats: &PhaseStats, now_ns: i64) -> String {
    let returned = stats.requests_completed + stats.requests_cancelled;
    let target = stats
        .final_requests_sent
        .filter(|&value| value != 0)
        .or(stats.total_expected_requests)
        .filter(|&value| value != 0);
    let returned_desc = match target {
        Some(target) => format!(
            "returned={}/{}",
            super::abort::grouped(returned),
            super::abort::grouped(target)
        ),
        None => format!("returned={}", super::abort::grouped(returned)),
    };
    let elapsed = match stats.start_ns {
        Some(start_ns) => {
            (stats.requests_end_ns.unwrap_or(now_ns) - start_ns) as f64
                / crate::timing::NANOS_PER_SECOND
        }
        None => 0.0,
    };
    format!(
        "Phase {} progress | {} | sent={} | in_flight={} | errors={} | elapsed={:.1}s",
        stats.kind.as_str(),
        returned_desc,
        super::abort::grouped(stats.requests_sent),
        super::abort::grouped(stats.in_flight_requests),
        super::abort::grouped(stats.request_errors),
        elapsed,
    )
}

struct RunnerInner {
    config: PhaseConfig,
    clock: Rc<dyn Clock>,
    lifecycle: Rc<RefCell<PhaseLifecycle>>,
    progress: PhaseProgress,
    /// The context handed to this runner's execution strategy. Retained so
    /// runner-owned lifecycle transitions republish the same cross-thread
    /// [`RunState`] mirror the execution strategy's progress updates do.
    context: PhaseContext,
    execution: Rc<dyn PhaseExecution>,
    observer: Rc<dyn PhaseObserver>,
    cancellation: Rc<CancellationSignal>,
    /// Shared with every [`PhaseContext`] handed to this runner's execution
    /// strategy; latched by a threshold or progress-stall abort and read back
    /// by [`PhaseRunner::abort_reason`] after the phase completes.
    run_abort_reason: Rc<RefCell<Option<super::RunAbort>>>,
    abort_handler: SharedAbortHandler,
    run_started: Cell<bool>,
    is_shard_diagnostics: Cell<bool>,
    progress_stopped: Cell<bool>,
    progress_stop: Notify,
    progress_task: RefCell<Option<JoinHandle<()>>>,
    progress_snapshot: RefCell<Option<PhaseStats>>,
    /// Warmup heartbeat log cadence resolved from
    /// `AIPERF_SERVICE_WARMUP_PROGRESS_LOG_INTERVAL` at construction; zero
    /// disables the heartbeat. Only consulted for warmup phases.
    warmup_log_interval_ns: i64,
    stall_config: super::ProgressStallConfig,
    is_stall_delegated: Cell<bool>,
    stall_task: RefCell<Option<JoinHandle<()>>>,
    return_task: RefCell<Option<JoinHandle<()>>>,
    completion: RefCell<Option<Result<PhaseStats, PhaseRunError>>>,
    completion_notify: Notify,
}

/// Default clock-driven implementation of [`PhaseRunner`].
#[derive(Clone)]
pub struct ClockPhaseRunner {
    inner: Rc<RunnerInner>,
}

impl ClockPhaseRunner {
    /// Validate `config` and construct a runner with fresh per-phase state.
    pub fn new(
        config: PhaseConfig,
        clock: Rc<dyn Clock>,
        observer: Rc<dyn PhaseObserver>,
        execution_factory: Rc<dyn PhaseExecutionFactory>,
    ) -> Result<Self, PhaseRunError> {
        Self::new_with_run_state_mirror(
            config,
            clock,
            observer,
            execution_factory,
            RunState::default().into_shared(),
        )
    }

    /// Construct a runner that republishes into an externally owned
    /// [`SharedRunState`] mirror.
    ///
    /// The graph runtime builds its worker-thread backends before the phase
    /// runners exist, so it creates the mirror up front and hands the same
    /// `Arc` to both sides.
    pub fn new_with_run_state_mirror(
        mut config: PhaseConfig,
        clock: Rc<dyn Clock>,
        observer: Rc<dyn PhaseObserver>,
        execution_factory: Rc<dyn PhaseExecutionFactory>,
        run_state_mirror: SharedRunState,
    ) -> Result<Self, PhaseRunError> {
        // The oracle's public `AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT` override
        // supersedes the constructed default; only
        // a non-default explicitly built field (the test-only
        // `with_runtime_intervals` seam) wins over the env, and an invalid
        // env value fails the phase's construction naming the variable rather
        // than silently keeping the default.
        if config.cancel_drain_timeout_ns == super::config::DEFAULT_CANCEL_DRAIN_TIMEOUT_NS
            && let Some(ns) =
                super::config::cancel_drain_timeout_override_ns().map_err(|error| {
                    PhaseRunError::InvalidConfig(
                        super::config::PhaseConfigError::InvalidCancelDrainTimeoutEnv(error),
                    )
                })?
        {
            config.cancel_drain_timeout_ns = ns;
        }
        let stall_config = super::progress_stall_config().map_err(|error| {
            PhaseRunError::InvalidConfig(super::PhaseConfigError::InvalidProgressStallEnv(error))
        })?;
        // The oracle's public `AIPERF_SERVICE_WARMUP_PROGRESS_LOG_INTERVAL`
        // override supersedes the 30s default; an
        // invalid env value fails the phase's construction naming the
        // variable rather than silently keeping the default.
        let warmup_log_interval_ns = super::config::warmup_progress_log_interval_override_ns()
            .map_err(|error| {
                PhaseRunError::InvalidConfig(super::PhaseConfigError::InvalidWarmupLogIntervalEnv(
                    error,
                ))
            })?
            .unwrap_or(super::config::DEFAULT_WARMUP_PROGRESS_LOG_INTERVAL_NS);
        config.validate().map_err(PhaseRunError::InvalidConfig)?;
        let lifecycle = Rc::new(RefCell::new(PhaseLifecycle::new(clock.clone(), &config)));
        let live_counters = observer
            .wants_live_counters()
            .then(|| Arc::new(super::PhaseLiveCounters::default()));
        if let Some(live_counters) = &live_counters {
            observer.on_live_counters(config.phase_index, live_counters.clone());
        }
        let progress = PhaseProgress::with_live_mirror(config.stop, live_counters);
        let stop_checker = Arc::new(StopChecker::new(&config.stop));
        let cancellation = Rc::new(CancellationSignal::new());
        let failed_request_abort = match (config.kind, config.failed_request_threshold) {
            (super::PhaseKind::Profiling, Some(threshold))
                if threshold.is_finite() && threshold >= 0.0 =>
            {
                Some(Rc::new(FailedRequestAbort {
                    threshold,
                    grace_floor: config.concurrency.unwrap_or(1).max(10) as u64,
                    triggered: Cell::new(false),
                }))
            }
            _ => None,
        };
        let run_abort_reason: Rc<RefCell<Option<super::RunAbort>>> = Rc::new(RefCell::new(None));
        let abort_handler = Rc::new(RefCell::new(None));
        let context = PhaseContext::new(
            clock.clone(),
            lifecycle.clone(),
            progress.clone(),
            stop_checker,
            cancellation.clone(),
            failed_request_abort,
            run_abort_reason.clone(),
            abort_handler.clone(),
            run_state_mirror,
        );
        let execution = execution_factory.create(&config, context.clone());
        Ok(Self {
            inner: Rc::new(RunnerInner {
                config,
                clock,
                lifecycle,
                progress,
                context,
                execution,
                observer,
                cancellation,
                run_abort_reason,
                abort_handler,
                warmup_log_interval_ns,
                stall_config,
                is_stall_delegated: Cell::new(false),
                progress_snapshot: RefCell::new(None),
                stall_task: RefCell::new(None),
                run_started: Cell::new(false),
                is_shard_diagnostics: Cell::new(false),
                progress_stopped: Cell::new(false),
                progress_stop: Notify::new(),
                progress_task: RefCell::new(None),
                return_task: RefCell::new(None),
                completion: RefCell::new(None),
                completion_notify: Notify::new(),
            }),
        })
    }

    /// Delegate user-visible no-completion warnings to an aggregate coordinator.
    ///
    /// Shard completion remains observable at DEBUG. Execution failures and
    /// other warnings are unaffected. Progress-stall judging also belongs to
    /// the aggregate owner. Select this before starting the runner;
    /// the coordinator must call [`Self::warn_if_no_request_completed`] on its
    /// terminal aggregate snapshot.
    pub fn with_shard_diagnostics(self) -> Self {
        self.inner.is_shard_diagnostics.set(true);
        self
    }

    /// Clone the runner-owned context for direct callback integration.
    pub fn context(&self) -> PhaseContext {
        self.inner.context.clone()
    }

    fn stats(&self) -> PhaseStats {
        PhaseStats::snapshot(
            &self.inner.config,
            &self.inner.lifecycle.borrow(),
            &self.inner.progress,
        )
    }

    async fn run_entry(self, is_final_phase: bool) -> Result<PhaseStats, PhaseRunError> {
        if self.inner.run_started.replace(true) {
            return Err(PhaseRunError::AlreadyRun(self.inner.config.id.clone()));
        }

        match self.run_inner(is_final_phase).await {
            Ok(RunDisposition::Complete(stats)) => {
                self.store_completion(Ok(stats.clone()));
                Ok(stats)
            }
            Ok(RunDisposition::SeamlessHandoff(stats)) => Ok(stats),
            Ok(RunDisposition::AbortRun { reason, stats }) => {
                // The same reason is retained in `run_abort_reason` and read
                // back through `PhaseRunner::abort_reason` by the
                // orchestrator; this phase still completes normally so its
                // partial stats are folded into the run like any other
                // cancelled phase.
                tracing::debug!(
                    reason = %reason,
                    phase_id = %self.inner.config.id,
                    "phase completed under a whole-run abort"
                );
                self.store_completion(Ok(stats.clone()));
                Ok(stats)
            }
            Err(error) => {
                self.finalize_failure().await;
                self.store_completion(Err(error.clone()));
                Err(error)
            }
        }
    }

    async fn run_inner(&self, is_final_phase: bool) -> Result<RunDisposition, PhaseRunError> {
        self.inner
            .execution
            .configure(&self.inner.config)
            .map_err(PhaseRunError::Execution)?;
        self.inner
            .execution
            .setup()
            .await
            .map_err(PhaseRunError::Execution)?;

        self.inner.lifecycle.borrow_mut().start()?;
        self.inner.context.publish_run_state();
        self.inner
            .observer
            .on_phase_start(&self.inner.config, self.stats());
        self.start_progress_loop();
        self.start_stall_loop();

        let sending_outcome = if self.inner.cancellation.cancelled.get() {
            self.finish_sending(false);
            WaitOutcome::Cancelled
        } else {
            self.inner
                .execution
                .start_ramps()
                .map_err(PhaseRunError::Execution)?;
            self.execute_until_sending_complete().await?
        };
        self.inner
            .execution
            .sending_sealed()
            .map_err(PhaseRunError::Execution)?;

        if sending_outcome == WaitOutcome::Cancelled {
            self.inner
                .execution
                .cancel_inflight()
                .await
                .map_err(PhaseRunError::Execution)?;
            self.inner
                .execution
                .stop_ramps()
                .await
                .map_err(PhaseRunError::Execution)?;
            let stats = self
                .complete_phase(PhaseCompletionReason::Cancelled)
                .await?;
            if let Some(reason) = self.inner.run_abort_reason.borrow().clone() {
                return Ok(RunDisposition::AbortRun { reason, stats });
            }
            return Ok(RunDisposition::Complete(stats));
        }

        if self.inner.config.seamless
            && !is_final_phase
            && self.inner.config.kind != PhaseKind::Warmup
        {
            // Resolve actuator failure before a detached return can complete
            // the lifecycle and make success-only finalization irreversible.
            self.inner
                .execution
                .stop_ramps()
                .await
                .map_err(PhaseRunError::Execution)?;
            let runner = self.clone();
            let task = tokio::task::spawn_local(async move {
                let result = runner.finish_returning().await;
                if result.is_err() {
                    runner.finalize_failure().await;
                }
                runner.store_completion(result);
            });
            *self.inner.return_task.borrow_mut() = Some(task);
            Ok(RunDisposition::SeamlessHandoff(self.stats()))
        } else {
            // A failed ramp shutdown must reach finalization as a phase failure,
            // before any success-only sidecar acknowledgement can be emitted.
            self.inner
                .execution
                .stop_ramps()
                .await
                .map_err(PhaseRunError::Execution)?;
            let stats = self.finish_returning().await?;
            Ok(RunDisposition::Complete(stats))
        }
    }

    async fn execute_until_sending_complete(&self) -> Result<WaitOutcome, PhaseRunError> {
        let error = Rc::new(RefCell::new(None));
        let execution = self.inner.execution.clone();
        let progress = self.inner.progress.clone();
        let error_for_task = error.clone();
        let mut task = tokio::task::spawn_local(async move {
            if let Err(execution_error) = execution.execute().await {
                *error_for_task.borrow_mut() = Some(execution_error);
            }
            progress.mark_sending_complete();
        });

        let (timeout, timeout_s) = {
            let lifecycle = self.inner.lifecycle.borrow();
            (
                lifecycle.time_left_ns(false),
                lifecycle.time_left_seconds(false),
            )
        };
        let event = self.wait_event(PhaseWait::Sending);
        self.log_event_wait(event, timeout_s);
        let outcome = self.wait_for_sent(timeout).await;
        if outcome == WaitOutcome::TimedOut {
            self.log_event_timeout(event, timeout_s);
        }
        if outcome != WaitOutcome::Event {
            self.inner.execution.stop_issuing();
        }
        let abort_requested = !task.is_finished();
        if abort_requested {
            task.abort();
        }
        let task_error = match (&mut task).await {
            Ok(()) => None,
            Err(error) if abort_requested && error.is_cancelled() => None,
            Err(error) => Some(PhaseExecutionError::new(if error.is_panic() {
                "phase execution task panicked"
            } else {
                "phase execution task was unexpectedly cancelled"
            })),
        };

        self.finish_sending(outcome == WaitOutcome::TimedOut);
        if let Some(error) = task_error {
            return Err(PhaseRunError::Execution(error));
        }
        if let Some(error) = error.borrow_mut().take() {
            return Err(PhaseRunError::Execution(error));
        }
        Ok(outcome)
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: the runner preserves lifecycle transition order"
    )]
    fn finish_sending(&self, timed_out: bool) {
        if !self.inner.lifecycle.borrow().is_sending_complete() {
            self.inner
                .lifecycle
                .borrow_mut()
                .mark_sending_complete(timed_out)
                .expect("runner preserves lifecycle transition order");
        }
        self.inner.progress.freeze_sent_counts();
        self.inner.execution.cancel_pending();
        self.inner.progress.signal_all_sent();
        self.inner.context.publish_run_state();
        let stats = self.stats();
        self.inner.observer.on_progress(stats.clone());
        self.inner.observer.on_sending_complete(stats);
    }

    async fn finish_returning(&self) -> Result<PhaseStats, PhaseRunError> {
        if self.inner.lifecycle.borrow().is_complete() {
            return Ok(self.stats());
        }
        let wait = if self.inner.progress.check_all_returned_or_cancelled() {
            WaitOutcome::Event
        } else {
            // A workload that ended issuance itself drains what it already
            // sent; nothing after it is measured, so no grace deadline cuts
            // those requests short (oracle loop: `timeout = None`).
            let (timeout, timeout_s) = if self.inner.progress.is_return_drain_unbounded() {
                (None, None)
            } else {
                let lifecycle = self.inner.lifecycle.borrow();
                (
                    lifecycle.time_left_ns(true),
                    lifecycle.time_left_seconds(true),
                )
            };
            let event = self.wait_event(PhaseWait::CreditsReturned);
            self.log_event_wait(event, timeout_s);
            let outcome = self.wait_for_returned(timeout, true).await;
            if outcome == WaitOutcome::TimedOut {
                self.inner
                    .lifecycle
                    .borrow_mut()
                    .mark_grace_deadline_elapsed();
                self.log_event_timeout(event, timeout_s);
            }
            outcome
        };

        let mut cancellation_error = None;
        let reason = match wait {
            WaitOutcome::Event => PhaseCompletionReason::Completed,
            WaitOutcome::TimedOut | WaitOutcome::Cancelled => {
                if let Err(error) = self.inner.execution.cancel_inflight().await {
                    cancellation_error = Some(error);
                }
                let drained = tokio::select! {
                    biased;
                    _ = self.inner.cancellation.wait_for_force() => false,
                    outcome = self.wait_for_returned(Some(self.inner.config.cancel_drain_timeout_ns), false) => outcome == WaitOutcome::Event,
                };
                if drained {
                    if wait == WaitOutcome::TimedOut {
                        PhaseCompletionReason::GraceTimeout
                    } else {
                        PhaseCompletionReason::Cancelled
                    }
                } else {
                    self.inner
                        .lifecycle
                        .borrow_mut()
                        .mark_cancel_drain_timeout();
                    let released = self.inner.execution.release_stuck_slots();
                    self.inner
                        .progress
                        .record_stuck_slots_released(released.session, released.prefill);
                    self.inner.progress.force_all_returned();
                    PhaseCompletionReason::ForceCompleted
                }
            }
        };

        let stats = self.complete_phase(reason).await?;
        if let Some(error) = cancellation_error {
            return Err(PhaseRunError::Execution(error));
        }
        Ok(stats)
    }

    // Trusted single-phase test opt-in: hold return-finalization open after
    // cancellation is latched, even if transport returns have already settled.
    // Real force_active() must arrive before this phase may complete. Shards
    // do not contend for the coordinator's create-new gate markers.
    #[cfg(feature = "test-util")]
    async fn hold_cancel_drain_for_test(&self) -> Result<(), PhaseRunError> {
        if self.inner.is_shard_diagnostics.get() {
            return Ok(());
        }
        let Some(path) = aiperf_core::env::read_raw_os("AIPERF_TEST_CANCEL_DRAIN_GATE") else {
            return Ok(());
        };
        let path = std::path::PathBuf::from(path);
        let failure = || {
            PhaseRunError::Execution(PhaseExecutionError::new(
                "trusted cancellation drain gate failed",
            ))
        };
        aiperf_core::fsio::artifact_file::write_create_new(&path, b"pending")
            .map_err(|_| failure())?;
        tokio::select! {
            biased;
            _ = self.inner.cancellation.wait_for_force() => {}
            _ = self.inner.clock.clone().sleep(30_000_000_000) => return Err(failure()),
        }
        aiperf_core::fsio::artifact_file::write_create_new(
            &path.with_extension("forced"),
            b"observed",
        )
        .map_err(|_| failure())?;
        Ok(())
    }

    async fn complete_phase(
        &self,
        reason: PhaseCompletionReason,
    ) -> Result<PhaseStats, PhaseRunError> {
        let needs_completion = !self.inner.lifecycle.borrow().is_complete();
        if needs_completion {
            // Sending cancellation completes directly here; return-drain
            // cancellation reaches the same boundary. Hold before either can
            // mark the phase complete, with no lifecycle borrow across await.
            #[cfg(feature = "test-util")]
            if self.inner.cancellation.cancelled.get() {
                self.hold_cancel_drain_for_test().await?;
            }
            self.inner.lifecycle.borrow_mut().mark_complete(reason)?;
            self.inner.progress.freeze_completed_counts();
        }
        if reason == PhaseCompletionReason::Cancelled {
            self.inner.progress.force_all_returned();
        }
        self.inner.context.publish_run_state();
        let finalize_result = self
            .inner
            .execution
            .finalize(!matches!(reason, PhaseCompletionReason::Failed))
            .await;
        let stats = self.stats();
        self.diagnose_completion(&stats, reason);
        self.inner.observer.on_progress(stats.clone());
        self.inner
            .observer
            .on_phase_complete(stats.clone(), self.inner.execution.branch_stats());
        self.stop_progress_loop().await;
        finalize_result.map_err(PhaseRunError::Execution)?;
        Ok(stats)
    }

    fn diagnose_completion(&self, stats: &PhaseStats, reason: PhaseCompletionReason) {
        if self.inner.is_shard_diagnostics.get() {
            tracing::debug!(
                phase_id = %stats.phase_id,
                requests_sent = stats.final_requests_sent.unwrap_or(stats.requests_sent),
                requests_completed = stats.final_requests_completed.unwrap_or(stats.requests_completed),
                completion_reason = ?reason,
                "shard phase completed; aggregate coordinator owns no-completion diagnostics"
            );
        } else {
            Self::warn_if_no_request_completed(stats, reason);
        }
    }

    /// Warn when a deadline-terminated aggregate phase issued work but completed
    /// none of it, leaving no retained records or metrics.
    ///
    /// A sharded coordinator calls this once with its terminal aggregate counts
    /// and completion reason, never with an individual shard's empty snapshot.
    /// Non-deadline endings, zero issued work, and any completion do not warn.
    pub fn warn_if_no_request_completed(stats: &PhaseStats, reason: PhaseCompletionReason) {
        if !matches!(
            reason,
            PhaseCompletionReason::GraceTimeout | PhaseCompletionReason::ForceCompleted
        ) {
            return;
        }
        let sent = stats.final_requests_sent.unwrap_or(stats.requests_sent);
        let completed = stats
            .final_requests_completed
            .unwrap_or(stats.requests_completed);
        if sent == 0 || completed > 0 {
            return;
        }
        let elapsed_ns = stats
            .start_ns
            .zip(stats.requests_end_ns)
            .map(|(start, end)| end.saturating_sub(start));
        tracing::warn!(
            phase_id = %stats.phase_id,
            kind = ?stats.kind,
            requests_sent = sent,
            requests_cancelled = stats
                .final_requests_cancelled
                .unwrap_or(stats.requests_cancelled),
            expected_duration_ns = ?stats.expected_duration_ns,
            elapsed_ns = ?elapsed_ns,
            "phase deadline elapsed before any request completed; every request \
             was cancelled in flight, so no records were retained and metrics \
             will be empty. Raise the phase duration above the observed \
             per-request latency, or lower the request size"
        );
    }

    async fn finalize_failure(&self) {
        self.inner.execution.stop_issuing();
        self.inner.execution.cancel_pending();
        let _ = self.inner.execution.cancel_inflight().await;
        let _ = self.inner.execution.stop_ramps().await;

        let lifecycle_needs_start = !self.inner.lifecycle.borrow().is_started();
        if lifecycle_needs_start && self.inner.lifecycle.borrow_mut().start().is_ok() {
            self.inner.context.publish_run_state();
            self.inner
                .observer
                .on_phase_start(&self.inner.config, self.stats());
        }
        if !self.inner.lifecycle.borrow().is_sending_complete() {
            self.finish_sending(false);
        }
        if !self.inner.lifecycle.borrow().is_complete() {
            self.inner.progress.force_all_returned();
            let _ = self.complete_phase(PhaseCompletionReason::Failed).await;
        }
        self.stop_progress_loop().await;
    }

    /// This phase's named lifecycle wait, as the oracle runner names it.
    fn wait_event(&self, wait: PhaseWait) -> PhaseWaitEvent {
        PhaseWaitEvent {
            phase_kind: self.inner.config.kind.as_str(),
            wait,
        }
    }

    /// The oracle runner's bounded event-wait notice
    /// (`_wait_for_event_with_timeout`): logged for a positive deadline,
    /// nothing for an unbounded or already elapsed one. Shards demote it to
    /// DEBUG; the aggregate owns the user-visible line.
    fn log_event_wait(&self, event: PhaseWaitEvent, timeout_s: Option<f64>) {
        let Some(timeout_s) = timeout_s.filter(|timeout| *timeout > 0.0) else {
            return;
        };
        aiperf_core::oracle_log!(
            PhaseEventWaitStarted { event, timeout_s },
            demoted = self.inner.is_shard_diagnostics.get()
        );
    }

    /// The oracle runner's elapsed-deadline notice for a bounded event wait.
    fn log_event_timeout(&self, event: PhaseWaitEvent, timeout_s: Option<f64>) {
        let Some(timeout_s) = timeout_s else {
            return;
        };
        aiperf_core::oracle_log!(
            PhaseEventWaitTimedOut { event, timeout_s },
            demoted = self.inner.is_shard_diagnostics.get()
        );
    }

    async fn wait_for_sent(&self, timeout_ns: Option<i64>) -> WaitOutcome {
        if self.inner.progress.all_sent() {
            return WaitOutcome::Event;
        }
        if self.inner.cancellation.cancelled.get() {
            return WaitOutcome::Cancelled;
        }
        let sent = self.inner.progress.wait_all_sent();
        let cancelled = self.inner.cancellation.wait();
        tokio::pin!(sent);
        tokio::pin!(cancelled);
        // A workload that already ended issuance (`finish_graph_issuance`) has
        // no sending deadline: the remaining all-sent wait is the admitted
        // branch work draining, and the unbounded return drain preserves its
        // requests, so a duration expiry must not flag a timeout.
        let timeout_ns = timeout_ns.filter(|_| !self.inner.progress.is_return_drain_unbounded());
        match timeout_ns {
            Some(timeout) if timeout <= 0 => WaitOutcome::TimedOut,
            Some(timeout) => {
                let sleep = self.inner.clock.clone().sleep(timeout);
                tokio::pin!(sleep);
                let outcome = tokio::select! {
                    biased;
                    _ = &mut cancelled => WaitOutcome::Cancelled,
                    _ = &mut sent => WaitOutcome::Event,
                    _ = &mut sleep => WaitOutcome::TimedOut,
                };
                if outcome == WaitOutcome::TimedOut
                    && self.inner.progress.is_return_drain_unbounded()
                {
                    // The workload ended issuance while the deadline was
                    // pending; keep waiting for its branch work.
                    tokio::select! {
                        biased;
                        _ = &mut cancelled => WaitOutcome::Cancelled,
                        _ = &mut sent => WaitOutcome::Event,
                    }
                } else {
                    outcome
                }
            }
            None => {
                tokio::select! {
                    biased;
                    _ = &mut cancelled => WaitOutcome::Cancelled,
                    _ = &mut sent => WaitOutcome::Event,
                }
            }
        }
    }

    async fn wait_for_returned(
        &self,
        timeout_ns: Option<i64>,
        observe_cancellation: bool,
    ) -> WaitOutcome {
        if self.inner.progress.all_returned() {
            return WaitOutcome::Event;
        }
        if observe_cancellation && self.inner.cancellation.cancelled.get() {
            return WaitOutcome::Cancelled;
        }
        let returned = self.inner.progress.wait_all_returned();
        tokio::pin!(returned);
        match timeout_ns {
            Some(timeout) if timeout <= 0 => WaitOutcome::TimedOut,
            Some(timeout) => {
                let sleep = self.inner.clock.clone().sleep(timeout);
                tokio::pin!(sleep);
                if observe_cancellation {
                    let cancelled = self.inner.cancellation.wait();
                    tokio::pin!(cancelled);
                    tokio::select! {
                        biased;
                        _ = &mut cancelled => WaitOutcome::Cancelled,
                        _ = &mut returned => WaitOutcome::Event,
                        _ = &mut sleep => WaitOutcome::TimedOut,
                    }
                } else {
                    tokio::select! {
                        biased;
                        _ = &mut returned => WaitOutcome::Event,
                        _ = &mut sleep => WaitOutcome::TimedOut,
                    }
                }
            }
            None if observe_cancellation => {
                let cancelled = self.inner.cancellation.wait();
                tokio::pin!(cancelled);
                tokio::select! {
                    biased;
                    _ = &mut cancelled => WaitOutcome::Cancelled,
                    _ = &mut returned => WaitOutcome::Event,
                }
            }
            None => {
                returned.await;
                WaitOutcome::Event
            }
        }
    }

    /// Start the periodic progress task. Warmup phases with a positive
    /// `warmup_log_interval_ns` also emit a throttled INFO heartbeat from
    /// this loop (see [`WarmupHeartbeat`]).
    fn start_progress_loop(&self) {
        self.inner.progress_stopped.set(false);
        let runner = self.clone();
        let task = tokio::task::spawn_local(async move {
            let mut heartbeat = WarmupHeartbeat::new(
                runner.inner.config.kind,
                runner.inner.warmup_log_interval_ns,
                runner.inner.clock.now_ns(),
            );
            loop {
                if runner.inner.progress_stopped.get() {
                    return;
                }
                let stats = runner.stats();
                *runner.inner.progress_snapshot.borrow_mut() = Some(stats.clone());
                runner.inner.observer.on_progress(stats.clone());
                if let Some(line) = heartbeat
                    .as_mut()
                    .and_then(|heartbeat| heartbeat.poll(&stats, runner.inner.clock.now_ns()))
                {
                    tracing::info!("{line}");
                }
                let stopped = runner.inner.progress_stop.notified();
                tokio::pin!(stopped);
                if runner.inner.config.progress_interval_ns == DISABLED_PROGRESS_INTERVAL_NS {
                    // Periodic progress is disabled: emit the opening snapshot and
                    // then wait only for the terminal stop, scheduling NO
                    // intermediate clock event. Used by the offline `execute_pass`
                    // single engine, which cannot stop at a finite clock deadline
                    // — a periodic progress sleep would be exactly such a deadline.
                    stopped.await;
                    if runner.inner.progress_stopped.get() {
                        return;
                    }
                    continue;
                }
                let sleep = runner
                    .inner
                    .clock
                    .clone()
                    .sleep(runner.inner.config.progress_interval_ns);
                tokio::pin!(sleep);
                tokio::select! {
                    _ = &mut stopped => {
                        if runner.inner.progress_stopped.get() {
                            return;
                        }
                    }
                    _ = &mut sleep => {}
                }
            }
        });
        *self.inner.progress_task.borrow_mut() = Some(task);
    }

    fn start_stall_loop(&self) {
        if self.inner.clock.is_virtual()
            || self.inner.is_shard_diagnostics.get()
            || self.inner.is_stall_delegated.get()
            || self.inner.config.kind != super::PhaseKind::Profiling
            || self.inner.stall_config.timeout_ns == 0
        {
            return;
        }
        let runner = self.clone();
        let task = tokio::task::spawn_local(async move {
            let mut watchdog = super::ProgressStallWatchdog::new(runner.inner.stall_config);
            loop {
                runner
                    .inner
                    .clock
                    .clone()
                    .sleep(runner.inner.stall_config.check_interval_ns)
                    .await;
                if runner.is_complete() || runner.inner.cancellation.cancelled.get() {
                    return;
                }
                let snapshots = runner.progress_snapshot().into_iter().collect::<Vec<_>>();
                let stream_progress = [super::StreamProgressSample {
                    source_id: 0,
                    chunks_received: aiperf_core::model::exchange::measure::STREAM_PROGRESS
                        .received(),
                }];
                if let Some(abort) =
                    watchdog.check(runner.inner.clock.now_ns(), &snapshots, &stream_progress)
                {
                    runner.abort_run(abort);
                    return;
                }
            }
        });
        *self.inner.stall_task.borrow_mut() = Some(task);
    }

    async fn stop_progress_loop(&self) {
        *self.inner.progress_snapshot.borrow_mut() = Some(self.stats());
        let stall_task = self.inner.stall_task.borrow_mut().take();
        if let Some(task) = &stall_task {
            task.abort();
        }
        if !self.inner.progress_stopped.replace(true) {
            self.inner.progress_stop.notify_waiters();
        }
        let progress_task = self.inner.progress_task.borrow_mut().take();
        // Both tasks retain this runner and its execution. A stop notification
        // alone cannot make terminal completion a placement-teardown boundary.
        if let Some(task) = progress_task {
            let _ = task.await;
        }
        if let Some(task) = stall_task {
            let _ = task.await;
        }
    }

    fn store_completion(&self, result: Result<PhaseStats, PhaseRunError>) {
        let mut completion = self.inner.completion.borrow_mut();
        if completion.is_none() {
            *completion = Some(result);
            self.inner.completion_notify.notify_waiters();
        }
    }

    async fn wait_for_completion(&self) -> Result<PhaseStats, PhaseRunError> {
        loop {
            let notified = self.inner.completion_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(result) = self.inner.completion.borrow().clone() {
                return result;
            }
            notified.await;
        }
    }
}

impl PhaseRunner for ClockPhaseRunner {
    fn config(&self) -> PhaseConfig {
        self.inner.config.clone()
    }

    fn run(&self, is_final_phase: bool) -> LocalPhaseFuture<Result<PhaseStats, PhaseRunError>> {
        let runner = self.clone();
        Box::pin(async move { runner.run_entry(is_final_phase).await })
    }

    fn wait_complete(&self) -> LocalPhaseFuture<Result<PhaseStats, PhaseRunError>> {
        let runner = self.clone();
        Box::pin(async move { runner.wait_for_completion().await })
    }

    fn cancel(&self) {
        self.inner.lifecycle.borrow_mut().cancel();
        self.inner.context.publish_run_state();
        self.inner.execution.stop_issuing();
        self.inner.execution.cancel_pending();
        self.inner.cancellation.cancel();
    }

    fn force_cancel(&self) {
        self.cancel();
        self.inner.cancellation.force();
    }

    fn is_complete(&self) -> bool {
        self.inner.lifecycle.borrow().is_complete()
    }

    fn progress_snapshot(&self) -> Option<PhaseStats> {
        self.inner.progress_snapshot.borrow().clone()
    }

    fn delegate_progress_stall(&self) {
        self.inner.is_stall_delegated.set(true);
    }

    fn set_abort_handler(&self, handler: Rc<dyn Fn(super::RunAbort)>) {
        *self.inner.abort_handler.borrow_mut() = Some(handler);
    }

    fn abort_run(&self, abort: super::RunAbort) {
        self.inner.context.abort_run(abort);
        self.cancel();
    }

    fn abort_reason(&self) -> Option<super::RunAbort> {
        self.inner.run_abort_reason.borrow().clone()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitOutcome {
    Event,
    TimedOut,
    Cancelled,
}

enum RunDisposition {
    Complete(PhaseStats),
    SeamlessHandoff(PhaseStats),
    /// The phase detected a condition (e.g. `--failed-request-threshold`)
    /// that must abort the entire run, not just this phase. `stats` still
    /// carries this phase's completed (cancelled) snapshot.
    AbortRun {
        reason: super::RunAbort,
        stats: PhaseStats,
    },
}

/// Error returned by a phase runner or orchestrator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PhaseRunError {
    /// Local phase configuration was invalid.
    InvalidConfig(PhaseConfigError),
    /// A lifecycle transition invariant was violated.
    Lifecycle(PhaseLifecycleError),
    /// The injected execution strategy failed.
    Execution(PhaseExecutionError),
    /// The same runner was started more than once.
    AlreadyRun(String),
}

impl Display for PhaseRunError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(error) => write!(f, "invalid phase configuration: {error}"),
            Self::Lifecycle(error) => write!(f, "invalid phase lifecycle transition: {error}"),
            Self::Execution(error) => write!(f, "phase execution failed: {error}"),
            Self::AlreadyRun(id) => write!(f, "phase {id:?} was already run"),
        }
    }
}

impl Error for PhaseRunError {}

impl From<PhaseLifecycleError> for PhaseRunError {
    fn from(value: PhaseLifecycleError) -> Self {
        Self::Lifecycle(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::StopConfig;
    use crate::timing::phase::{
        ClockPhaseOrchestrator, ClockPhaseRunnerFactory, NoopPhaseObserver, PhaseKind,
        PhaseOrchestrator,
    };
    use aiperf_core::clock::SimClock;
    use std::sync::Mutex;
    use tracing::{Event, Level, Metadata, Subscriber, span};

    #[derive(Clone, Default)]
    struct EventCapture(Arc<Mutex<Vec<(Level, String)>>>);

    impl Subscriber for EventCapture {
        fn enabled(&self, _: &Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }
        fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
        fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
        fn enter(&self, _: &span::Id) {}
        fn exit(&self, _: &span::Id) {}
        fn event(&self, event: &Event<'_>) {
            struct Message(String);
            impl tracing::field::Visit for Message {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    if field.name() == "message" {
                        self.0 = format!("{value:?}");
                    }
                }
            }
            let mut message = Message(String::new());
            event.record(&mut message);
            self.0
                .lock()
                .unwrap()
                .push((*event.metadata().level(), message.0));
        }
    }

    fn runner() -> ClockPhaseRunner {
        ClockPhaseRunner::new(
            PhaseConfig::new("profiling", PhaseKind::Profiling, StopConfig::default()),
            Rc::new(SimClock::new()),
            Rc::new(NoopPhaseObserver),
            Rc::new(NoopPhaseExecutionFactory),
        )
        .unwrap()
    }

    struct SealExecution {
        context: PhaseContext,
        events: Rc<RefCell<Vec<&'static str>>>,
        fail: bool,
        panics: bool,
        cancel_setup: bool,
    }

    impl PhaseExecution for SealExecution {
        fn setup(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
            self.events.borrow_mut().push("setup");
            if self.cancel_setup {
                self.context.cancellation.cancel();
            }
            Box::pin(async { Ok(()) })
        }

        fn execute(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
            self.events.borrow_mut().push("execute");
            let fail = self.fail;
            let panics = self.panics;
            Box::pin(async move {
                assert!(!panics, "injected execution panic");
                if fail {
                    Err(PhaseExecutionError::new("injected execution failure"))
                } else {
                    Ok(())
                }
            })
        }

        fn cancel_pending(&self) {
            self.events.borrow_mut().push("cancel_pending");
        }

        fn sending_sealed(&self) -> Result<(), PhaseExecutionError> {
            self.events.borrow_mut().push("seal");
            Ok(())
        }

        fn finalize(
            &self,
            _phase_succeeded: bool,
        ) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
            self.events.borrow_mut().push("finalize");
            Box::pin(async { Ok(()) })
        }
    }

    struct SealFactory {
        events: Rc<RefCell<Vec<&'static str>>>,
        fail: bool,
        panics: bool,
        cancel_setup: bool,
    }

    impl PhaseExecutionFactory for SealFactory {
        fn create(&self, _: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution> {
            Rc::new(SealExecution {
                context,
                events: self.events.clone(),
                fail: self.fail,
                panics: self.panics,
                cancel_setup: self.cancel_setup,
            })
        }
    }

    async fn seal_events(fail: bool, cancel_setup: bool) -> Vec<&'static str> {
        let events = Rc::new(RefCell::new(Vec::new()));
        let factory = Rc::new(SealFactory {
            events: events.clone(),
            fail,
            panics: false,
            cancel_setup,
        });
        tokio::task::LocalSet::new()
            .run_until(async move {
                let runner = ClockPhaseRunner::new(
                    PhaseConfig::new("seal", PhaseKind::Profiling, StopConfig::default())
                        .with_seamless(true),
                    Rc::new(SimClock::new()),
                    Rc::new(NoopPhaseObserver),
                    factory,
                )
                .unwrap();
                assert_eq!(runner.run(false).await.is_err(), fail);
                assert_eq!(runner.wait_complete().await.is_err(), fail);
            })
            .await;
        events.borrow().clone()
    }

    #[tokio::test]
    async fn sending_sealed_follows_pending_cancellation_before_seamless_finalize() {
        let events = seal_events(false, false).await;
        let cancelled = events
            .iter()
            .position(|event| *event == "cancel_pending")
            .unwrap();
        let sealed = events.iter().position(|event| *event == "seal").unwrap();
        let finalized = events
            .iter()
            .position(|event| *event == "finalize")
            .unwrap();
        assert!(cancelled < sealed && sealed < finalized, "{events:?}");
        assert_eq!(events.iter().filter(|event| **event == "seal").count(), 1);
    }

    #[tokio::test]
    async fn sending_sealed_is_not_published_after_execution_failure() {
        let events = seal_events(true, false).await;
        assert!(events.contains(&"execute"));
        assert!(events.contains(&"finalize"));
        assert!(!events.contains(&"seal"), "{events:?}");
    }

    #[tokio::test]
    async fn sending_sealed_is_not_published_after_execution_panic() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let captured = events.clone();
        tokio::task::LocalSet::new()
            .run_until(async move {
                let clock = Rc::new(SimClock::new());
                let runner = ClockPhaseRunner::new(
                    PhaseConfig::new(
                        "panic",
                        PhaseKind::Profiling,
                        StopConfig {
                            expected_duration_ns: Some(1_000_000_000),
                            ..StopConfig::default()
                        },
                    )
                    .with_seamless(true),
                    clock.clone(),
                    Rc::new(NoopPhaseObserver),
                    Rc::new(SealFactory {
                        events,
                        fail: false,
                        panics: true,
                        cancel_setup: false,
                    }),
                )
                .unwrap();
                let operation = tokio::task::spawn_local(runner.run(false));
                for _ in 0..10 {
                    tokio::task::yield_now().await;
                }
                clock.advance_to(1_000_000_000);
                for _ in 0..10 {
                    tokio::task::yield_now().await;
                }
                assert!(operation.is_finished(), "panic did not bound the run");
                let error = operation.await.unwrap().unwrap_err();
                assert!(error.to_string().contains("phase execution task panicked"));
                assert!(runner.wait_complete().await.is_err());
            })
            .await;
        let events = captured.borrow();
        assert!(events.contains(&"execute"));
        assert!(events.contains(&"finalize"));
        assert!(!events.contains(&"seal"), "{events:?}");
    }

    #[tokio::test]
    async fn sending_sealed_runs_when_setup_cancellation_skips_execution() {
        let events = seal_events(false, true).await;
        assert!(!events.contains(&"execute"));
        assert!(events.contains(&"seal"));
        assert!(events.contains(&"finalize"));
    }

    /// Sends one request, ends issuance (by `finish_issuance` or the ordinary
    /// all-sent mark), and returns that request at `return_ns` from a task
    /// that outlives the aborted execute.
    struct FinishIssuanceExecution {
        context: PhaseContext,
        is_workload_finish: bool,
        is_graph_finish: bool,
        return_ns: i64,
    }

    impl PhaseExecution for FinishIssuanceExecution {
        fn execute(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
            let context = self.context.clone();
            let is_workload_finish = self.is_workload_finish;
            let is_graph_finish = self.is_graph_finish;
            let return_ns = self.return_ns;
            Box::pin(async move {
                if is_graph_finish {
                    context.begin_branch_work();
                }
                context
                    .record_sent(PhaseSend::single_turn_session())
                    .map_err(|error| PhaseExecutionError::new(error.to_string()))?;
                let returner = context.clone();
                tokio::task::spawn_local(async move {
                    returner.clock().sleep(return_ns).await;
                    if is_graph_finish {
                        returner
                            .finish_branch_work()
                            .expect("branch work lease was open");
                    }
                    returner.record_returned(PhaseReturn {
                        completes_session: true,
                        ..PhaseReturn::default()
                    });
                });
                if is_graph_finish {
                    context.finish_graph_issuance();
                } else if is_workload_finish {
                    context.finish_issuance();
                } else {
                    context.mark_all_sent();
                }
                std::future::pending::<()>().await;
                Ok(())
            })
        }
    }

    struct FinishIssuanceFactory {
        is_workload_finish: bool,
        is_graph_finish: bool,
        return_ns: i64,
    }

    impl PhaseExecutionFactory for FinishIssuanceFactory {
        fn create(&self, _: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution> {
            Rc::new(FinishIssuanceExecution {
                context,
                is_workload_finish: self.is_workload_finish,
                is_graph_finish: self.is_graph_finish,
                return_ns: self.return_ns,
            })
        }
    }

    /// Run one phase with a 1 s duration and 1 s grace whose only request
    /// returns at 5 s, driving the virtual clock in 1 s steps.
    async fn finish_stats(is_workload_finish: bool, is_graph_finish: bool) -> PhaseStats {
        tokio::task::LocalSet::new()
            .run_until(async move {
                let clock = Rc::new(SimClock::new());
                let runner = ClockPhaseRunner::new(
                    PhaseConfig::new(
                        "loop",
                        PhaseKind::Profiling,
                        StopConfig {
                            expected_duration_ns: Some(1_000_000_000),
                            ..StopConfig::default()
                        },
                    )
                    .with_grace_period(crate::timing::phase::GracePeriod::Finite(1_000_000_000))
                    .with_runtime_intervals(60_000_000_000, 1_000_000_000),
                    clock.clone(),
                    Rc::new(NoopPhaseObserver),
                    Rc::new(FinishIssuanceFactory {
                        is_workload_finish,
                        is_graph_finish,
                        return_ns: 5_000_000_000,
                    }),
                )
                .unwrap();
                let operation = tokio::task::spawn_local(runner.run(true));
                for step in 1..=10 {
                    for _ in 0..20 {
                        tokio::task::yield_now().await;
                    }
                    if operation.is_finished() {
                        break;
                    }
                    clock.advance_to(step * 1_000_000_000);
                }
                operation.await.unwrap().unwrap()
            })
            .await
    }

    #[tokio::test]
    async fn finished_issuance_drains_in_flight_requests_without_grace() {
        let stats = finish_stats(true, false).await;
        assert_eq!(
            stats.completion_reason,
            Some(PhaseCompletionReason::Completed)
        );
        assert!(!stats.grace_period_timeout_triggered);
        assert_eq!((stats.requests_completed, stats.requests_cancelled), (1, 0));

        // Control: an ordinary all-sent mark keeps the duration + grace
        // deadline and cuts the same late request short.
        let control = finish_stats(false, false).await;
        assert!(control.grace_period_timeout_triggered);
        assert_ne!(
            control.completion_reason,
            Some(PhaseCompletionReason::Completed)
        );
    }

    /// Accepted safety difference: an external return that never arrives (a
    /// dispatcher or peer that goes silent after the request was sent) cannot
    /// hang a native phase. Past the duration+grace deadline the runner cancels
    /// in-flight work and waits one bounded `cancel_drain_timeout`, then force
    /// completes with the stuck slots released and the drain timeout labelled
    /// on the stats, so the partial evidence stays honest and reported. The
    /// Python oracle's ordinary return wait has no such bound and can hang.
    #[tokio::test]
    async fn an_external_return_that_never_arrives_is_bounded_by_the_cancel_drain_timeout() {
        let stats = tokio::task::LocalSet::new()
            .run_until(async move {
                let clock = Rc::new(SimClock::new());
                let runner = ClockPhaseRunner::new(
                    PhaseConfig::new(
                        "loop",
                        PhaseKind::Profiling,
                        StopConfig {
                            expected_duration_ns: Some(1_000_000_000),
                            ..StopConfig::default()
                        },
                    )
                    .with_grace_period(crate::timing::phase::GracePeriod::Finite(1_000_000_000))
                    .with_runtime_intervals(60_000_000_000, 1_000_000_000),
                    clock.clone(),
                    Rc::new(NoopPhaseObserver),
                    Rc::new(FinishIssuanceFactory {
                        is_workload_finish: false,
                        is_graph_finish: false,
                        // Far beyond duration + grace + the default 10 s drain.
                        return_ns: 100_000_000_000_000,
                    }),
                )
                .unwrap();
                let operation = tokio::task::spawn_local(runner.run(true));
                for step in 1..=40 {
                    for _ in 0..20 {
                        tokio::task::yield_now().await;
                    }
                    if operation.is_finished() {
                        break;
                    }
                    clock.advance_to(step * 1_000_000_000);
                }
                assert!(
                    operation.is_finished(),
                    "a request that never returns must not hold the phase past \
                     duration + grace + cancel_drain_timeout"
                );
                operation.await.unwrap().unwrap()
            })
            .await;
        assert_eq!(
            stats.completion_reason,
            Some(PhaseCompletionReason::ForceCompleted),
            "{stats:?}"
        );
        assert!(stats.grace_period_timeout_triggered);
        assert!(stats.cancel_drain_timeout_triggered);
        assert!(stats.forced_completion);
    }

    /// A graph workload that ends issuance while its admitted branch work
    /// is still pending must not flag the sending wait as timed out when the
    /// duration elapses: the unbounded return drain preserves the request.
    #[tokio::test]
    async fn finished_graph_issuance_does_not_time_out_the_sending_wait() {
        let stats = finish_stats(false, true).await;
        assert!(!stats.timeout_triggered, "{stats:?}");
        assert!(!stats.grace_period_timeout_triggered);
        assert_eq!(
            stats.completion_reason,
            Some(PhaseCompletionReason::Completed)
        );
        assert_eq!((stats.requests_completed, stats.requests_cancelled), (1, 0));
    }

    struct PausedWallClock(Rc<SimClock>);
    impl Clock for PausedWallClock {
        fn now_ns(&self) -> i64 {
            self.0.now_ns()
        }
        fn sleep(self: Rc<Self>, ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            self.0.clone().sleep(ns)
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    struct StallExecution {
        context: PhaseContext,
        moving: bool,
    }
    impl PhaseExecution for StallExecution {
        fn execute(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
            let context = self.context.clone();
            let moving = self.moving;
            Box::pin(async move {
                context
                    .record_sent(PhaseSend::single_turn_session())
                    .map_err(|error| PhaseExecutionError::new(error.to_string()))?;
                if !moving {
                    context.wait_cancelled().await;
                    return Ok(());
                }
                loop {
                    context.clock().sleep(1_000_000_000).await;
                    if context.is_cancelled() {
                        return Ok(());
                    }
                    context.record_returned(PhaseReturn {
                        completes_session: true,
                        ..PhaseReturn::default()
                    });
                    context
                        .record_sent(PhaseSend::single_turn_session())
                        .map_err(|error| PhaseExecutionError::new(error.to_string()))?;
                }
            })
        }
        fn cancel_inflight(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
            let context = self.context.clone();
            Box::pin(async move {
                if context.progress().snapshot().in_flight_requests() > 0 {
                    context.record_returned(PhaseReturn {
                        completes_session: true,
                        cancelled: true,
                        ..PhaseReturn::default()
                    });
                }
                Ok(())
            })
        }
    }
    #[derive(Default)]
    struct StallFactory {
        contexts: RefCell<Vec<PhaseContext>>,
    }
    impl PhaseExecutionFactory for StallFactory {
        fn create(&self, config: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution> {
            self.contexts.borrow_mut().push(context.clone());
            Rc::new(StallExecution {
                context,
                moving: config.phase_index > 0,
            })
        }
    }

    #[test]
    fn stalled_seamless_predecessor_cancels_moving_successor_on_paused_clock() {
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let settings = [
            ("AIPERF_RECORD_PROGRESS_STALL_TIMEOUT", "5"),
            ("AIPERF_RECORD_PROGRESS_STALL_CHECK_INTERVAL", "1"),
        ];
        let _restore = crate::timing::TimingEnvRestore::capture(&settings.map(|(name, _)| name));
        for (name, value) in settings {
            unsafe {
                std::env::set_var(name, value);
            }
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async {
            let paused = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = Rc::new(PausedWallClock(paused.clone()));
            let execution = Rc::new(StallFactory::default());
            let observer = Rc::new(NoopPhaseObserver);
            let configs = vec![
                PhaseConfig::new(
                    "predecessor",
                    PhaseKind::Profiling,
                    StopConfig {
                        total_expected_requests: Some(1),
                        ..StopConfig::default()
                    },
                )
                .with_phase_index(0)
                .with_seamless(true),
                PhaseConfig::new("successor", PhaseKind::Profiling, StopConfig::default())
                    .with_phase_index(1),
            ];
            let orchestrator = ClockPhaseOrchestrator::new(
                configs,
                Rc::new(ClockPhaseRunnerFactory::new(
                    clock,
                    observer.clone(),
                    execution.clone(),
                )),
                observer,
            )
            .unwrap();
            let operation = tokio::task::spawn_local(orchestrator.run_all());
            for second in 0..=32 {
                paused.advance_to(second * 1_000_000_000);
                for _ in 0..5 {
                    tokio::task::yield_now().await;
                }
                if operation.is_finished() {
                    break;
                }
            }
            assert!(operation.is_finished(), "watchdog did not bound the run");
            let stats = operation.await.unwrap().unwrap();
            assert_eq!(
                orchestrator.abort_reason().unwrap().reason,
                super::super::RunAbortReason::ProgressStall
            );
            assert_eq!(stats.len(), 2);
            assert!(stats[1].requests_completed > 0);
            assert!(
                execution
                    .contexts
                    .borrow()
                    .iter()
                    .all(PhaseContext::is_cancelled)
            );
            assert!(stats.iter().all(|stats| stats.was_cancelled));
        });
    }

    #[test]
    fn virtual_clock_never_schedules_stall_even_with_periodic_progress() {
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let runner = runner();
        runner.start_stall_loop();
        assert!(runner.inner.stall_task.borrow().is_none());
    }

    #[test]
    fn progress_stall_warning_waits_for_full_interval_and_matches_oracle() {
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let capture = EventCapture::default();
        tracing::subscriber::with_default(capture.clone(), || {
            let runner = runner();
            runner.inner.lifecycle.borrow_mut().start().unwrap();
            let mut stats = runner.stats();
            stats.requests_sent = 1_234;
            stats.in_flight_requests = 1_234;
            let mut gate = super::super::ProgressStallWatchdog::new(
                super::super::ProgressStallConfig::default(),
            );
            assert!(gate.check(0, &[stats.clone()], &[]).is_none());
            assert!(gate.check(29_000_000_000, &[stats.clone()], &[]).is_none());
            assert!(capture.0.lock().unwrap().is_empty());
            assert!(gate.check(30_000_000_000, &[stats], &[]).is_none());
            let events = capture.0.lock().unwrap();
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].0, Level::WARN);
            assert_eq!(
                events[0].1,
                "1,234 request(s) in flight in phase 0 with no completion or streamed response data for 30s (0 completed so far). Failing at 600s (AIPERF_RECORD_PROGRESS_STALL_TIMEOUT=0 to wait indefinitely)."
            );
        });
    }

    #[test]
    fn shard_diagnostics_defer_empty_warning_but_aggregate_warning_survives() {
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let capture = EventCapture::default();
        tracing::subscriber::with_default(capture.clone(), || {
            let runner = runner().with_shard_diagnostics();
            let mut stats = runner.stats();
            stats.final_requests_sent = Some(4);
            stats.final_requests_completed = Some(0);
            stats.final_requests_cancelled = Some(4);
            let reason = PhaseCompletionReason::GraceTimeout;
            runner.diagnose_completion(&stats, reason);
            assert_eq!(capture.0.lock().unwrap().len(), 1);
            assert_eq!(capture.0.lock().unwrap()[0].0, Level::DEBUG);

            // One empty shard is not evidence of an empty aggregate.
            let mut aggregate = stats.clone();
            aggregate.final_requests_sent = Some(8);
            aggregate.final_requests_completed = Some(4);
            ClockPhaseRunner::warn_if_no_request_completed(&aggregate, reason);
            assert_eq!(capture.0.lock().unwrap().len(), 1);

            // Truly empty aggregate retains the actionable warning at both
            // deadline escalation endings, even if live counters were stale.
            stats.requests_completed = 99;
            for reason in [reason, PhaseCompletionReason::ForceCompleted] {
                ClockPhaseRunner::warn_if_no_request_completed(&stats, reason);
            }
            let events = capture.0.lock().unwrap();
            assert_eq!(events.len(), 3);
            assert!(
                events[1..]
                    .iter()
                    .all(|(level, message)| *level == Level::WARN
                        && message.contains("before any request completed"))
            );
            drop(events);

            for reason in [
                PhaseCompletionReason::Completed,
                PhaseCompletionReason::Cancelled,
                PhaseCompletionReason::Failed,
            ] {
                ClockPhaseRunner::warn_if_no_request_completed(&stats, reason);
            }
            stats.final_requests_sent = Some(0);
            ClockPhaseRunner::warn_if_no_request_completed(&stats, reason);
            assert_eq!(capture.0.lock().unwrap().len(), 3);
        });
    }

    #[test]
    fn shard_diagnostics_preserve_failed_request_threshold_warning() {
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let capture = EventCapture::default();
        tracing::subscriber::with_default(capture.clone(), || {
            let runner = ClockPhaseRunner::new(
                PhaseConfig::new("profiling", PhaseKind::Profiling, StopConfig::default())
                    .with_failed_request_threshold(Some(0.1)),
                Rc::new(SimClock::new()),
                Rc::new(NoopPhaseObserver),
                Rc::new(NoopPhaseExecutionFactory),
            )
            .unwrap()
            .with_shard_diagnostics();
            let context = runner.context();
            for _ in 0..10 {
                context
                    .record_sent(PhaseSend::single_turn_session())
                    .unwrap();
                context.record_returned(PhaseReturn {
                    completes_session: true,
                    errored: true,
                    ..PhaseReturn::default()
                });
            }
            assert!(runner.abort_reason().is_some());
            let events = capture.0.lock().unwrap();
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].0, Level::WARN);
            assert!(events[0].1.contains("--failed-request-threshold exceeded"));
        });
    }

    #[test]
    fn shard_diagnostics_initialization_is_debug_without_changing_results() {
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let capture = EventCapture::default();
        tracing::subscriber::with_default(capture.clone(), || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            let mut results = Vec::new();
            for is_shard in [false, true] {
                let observer = Rc::new(NoopPhaseObserver);
                let mut factory = ClockPhaseRunnerFactory::new(
                    Rc::new(SimClock::new()),
                    observer.clone(),
                    Rc::new(NoopPhaseExecutionFactory),
                );
                if is_shard {
                    factory = factory.with_shard_diagnostics();
                }
                let mut orchestrator = ClockPhaseOrchestrator::new(
                    vec![PhaseConfig::new(
                        "profiling",
                        PhaseKind::Profiling,
                        StopConfig::default(),
                    )],
                    Rc::new(factory),
                    observer,
                )
                .unwrap();
                if is_shard {
                    orchestrator = orchestrator.with_shard_diagnostics();
                }
                results.push(
                    tokio::task::LocalSet::new()
                        .block_on(&runtime, orchestrator.run_all())
                        .unwrap(),
                );
            }
            assert_eq!(results[0], results[1]);
            let events = capture.0.lock().unwrap();
            let initialized: Vec<_> = events
                .iter()
                .filter(|(_, message)| message.starts_with("Initialized"))
                .collect();
            assert_eq!(initialized.len(), 2);
            assert_eq!(initialized[0].0, Level::INFO);
            assert_eq!(initialized[1].0, Level::DEBUG);
        });
    }

    #[test]
    fn cancel_drain_timeout_env_override_is_validated_at_construction() {
        use crate::timing::phase::CANCEL_DRAIN_TIMEOUT_ENV;
        if crate::timing::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(cancel_drain_timeout_env_override_is_validated_at_construction)
            ),
            &[(CANCEL_DRAIN_TIMEOUT_ENV, None)],
        ) {
            return;
        }
        unsafe { std::env::set_var(CANCEL_DRAIN_TIMEOUT_ENV, "60") };
        // A valid override constructs (the default-field phase takes it).
        let _runner = runner();
        unsafe { std::env::set_var(CANCEL_DRAIN_TIMEOUT_ENV, "bogus") };
        let error = ClockPhaseRunner::new(
            PhaseConfig::new("profiling", PhaseKind::Profiling, StopConfig::default()),
            Rc::new(SimClock::new()),
            Rc::new(NoopPhaseObserver),
            Rc::new(NoopPhaseExecutionFactory),
        )
        .err()
        .expect("an invalid override must fail runner construction");
        assert!(
            error.to_string().contains(CANCEL_DRAIN_TIMEOUT_ENV),
            "the rejection names the variable: {error}"
        );
        unsafe { std::env::remove_var(CANCEL_DRAIN_TIMEOUT_ENV) };
    }

    #[test]
    fn warmup_heartbeat_waits_for_full_interval_and_matches_oracle() {
        let mut heartbeat =
            WarmupHeartbeat::new(PhaseKind::Warmup, 30_000_000_000, 0).expect("armed for warmup");
        let mut stats = runner().stats();
        // The heartbeat only arms for warmup phases; the oracle's line
        // interpolates the warmup `CreditPhase` value.
        stats.kind = PhaseKind::Warmup;
        stats.start_ns = Some(0);
        stats.requests_sent = 1_500;
        stats.requests_completed = 1_200;
        stats.requests_cancelled = 34;
        stats.in_flight_requests = 266;
        stats.request_errors = 2;
        stats.total_expected_requests = Some(5_000);
        // Nothing before the first full interval elapses.
        assert!(heartbeat.poll(&stats, 29_999_999_999).is_none());
        // The oracle's `_format_warmup_progress` line at the interval
        // boundary.
        assert_eq!(
            heartbeat.poll(&stats, 30_000_000_000).as_deref(),
            Some(
                "Phase warmup progress | returned=1,234/5,000 | sent=1,500 | in_flight=266 | errors=2 | elapsed=30.0s"
            )
        );
        // Re-armed one interval out from the emission instant.
        assert!(heartbeat.poll(&stats, 30_000_000_000).is_none());
        assert_eq!(
            heartbeat.poll(&stats, 60_000_000_000).as_deref(),
            Some(
                "Phase warmup progress | returned=1,234/5,000 | sent=1,500 | in_flight=266 | errors=2 | elapsed=60.0s"
            )
        );
        // A completed phase reports elapsed to the return end, not now.
        stats.requests_end_ns = Some(45_000_000_000);
        assert_eq!(
            heartbeat.poll(&stats, 90_000_000_000).as_deref(),
            Some(
                "Phase warmup progress | returned=1,234/5,000 | sent=1,500 | in_flight=266 | errors=2 | elapsed=45.0s"
            )
        );
    }

    #[test]
    fn warmup_heartbeat_target_uses_python_truthiness() {
        let mut heartbeat =
            WarmupHeartbeat::new(PhaseKind::Warmup, 30_000_000_000, 0).expect("armed for warmup");
        let mut stats = runner().stats();
        stats.kind = PhaseKind::Warmup;
        stats.start_ns = Some(0);
        stats.requests_sent = 1_500;
        stats.requests_completed = 1_234;
        stats.in_flight_requests = 266;
        // `final_requests_sent or total_expected_requests` under Python
        // truthiness: a zero frozen count falls through to the expectation.
        stats.final_requests_sent = Some(0);
        stats.total_expected_requests = Some(5_000);
        assert_eq!(
            heartbeat.poll(&stats, 30_000_000_000).as_deref(),
            Some(
                "Phase warmup progress | returned=1,234/5,000 | sent=1,500 | in_flight=266 | errors=0 | elapsed=30.0s"
            )
        );
        // A zero or absent target is omitted entirely.
        stats.final_requests_sent = Some(0);
        stats.total_expected_requests = None;
        assert_eq!(
            heartbeat.poll(&stats, 60_000_000_000).as_deref(),
            Some(
                "Phase warmup progress | returned=1,234 | sent=1,500 | in_flight=266 | errors=0 | elapsed=60.0s"
            )
        );
    }

    #[test]
    fn warmup_heartbeat_arms_only_for_warmup_with_positive_interval() {
        assert!(WarmupHeartbeat::new(PhaseKind::Warmup, 0, 0).is_none());
        assert!(WarmupHeartbeat::new(PhaseKind::Profiling, 30_000_000_000, 0).is_none());
    }

    /// Drive the real progress loop on a virtual clock under a capturing
    /// subscriber and return every emitted tracing record. Holds the env
    /// guard because runner construction reads the process-global timing env
    /// (readers must hold it, not only writers).
    fn drive_progress_loop(kind: PhaseKind, seconds: i64) -> Vec<(Level, String)> {
        let _guard = crate::timing::TIMING_ENV_TEST_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let capture = EventCapture::default();
        tracing::subscriber::with_default(capture.clone(), || {
            let clock = Rc::new(SimClock::new());
            let runner = ClockPhaseRunner::new(
                PhaseConfig::new("phase", kind, StopConfig::default()),
                clock.clone(),
                Rc::new(NoopPhaseObserver),
                Rc::new(NoopPhaseExecutionFactory),
            )
            .unwrap();
            runner.inner.lifecycle.borrow_mut().start().unwrap();
            let body_clock = clock.clone();
            let outcome = clock.clone().drive(Box::pin(async move {
                runner.start_progress_loop();
                body_clock.sleep(seconds * 1_000_000_000).await;
            }));
            assert!(!outcome.deadlocked);
        });
        let events = capture.0.lock().unwrap();
        events.clone()
    }

    #[test]
    fn progress_loop_emits_warmup_heartbeat_at_each_interval() {
        let events = drive_progress_loop(PhaseKind::Warmup, 65);
        let heartbeats: Vec<_> = events
            .iter()
            .filter(|(level, message)| {
                *level == Level::INFO && message.starts_with("Phase warmup progress")
            })
            .collect();
        assert_eq!(
            heartbeats.len(),
            2,
            "first emission at 30s, recurrence at 60s: {events:?}"
        );
        assert_eq!(
            heartbeats[0].1,
            "Phase warmup progress | returned=0 | sent=0 | in_flight=0 | errors=0 | elapsed=30.0s"
        );
        assert_eq!(
            heartbeats[1].1,
            "Phase warmup progress | returned=0 | sent=0 | in_flight=0 | errors=0 | elapsed=60.0s"
        );
    }

    #[test]
    fn progress_loop_heartbeat_stays_silent_for_profiling() {
        let events = drive_progress_loop(PhaseKind::Profiling, 65);
        assert!(
            events.iter().all(|(level, _)| *level != Level::INFO),
            "profiling never arms the heartbeat: {events:?}"
        );
    }

    #[test]
    fn progress_loop_heartbeat_zero_interval_disables() {
        use crate::timing::phase::WARMUP_PROGRESS_LOG_INTERVAL_ENV;
        if crate::timing::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(progress_loop_heartbeat_zero_interval_disables)
            ),
            &[(WARMUP_PROGRESS_LOG_INTERVAL_ENV, Some("0"))],
        ) {
            return;
        }
        let events = drive_progress_loop(PhaseKind::Warmup, 65);
        assert!(
            events.iter().all(|(level, _)| *level != Level::INFO),
            "authored zero disables the heartbeat: {events:?}"
        );
    }

    #[test]
    fn warmup_log_interval_env_override_lands_at_construction() {
        use crate::timing::phase::WARMUP_PROGRESS_LOG_INTERVAL_ENV;
        // Process-isolated: the environment mutations below must never be
        // visible to unguarded runner constructions in sibling tests (the env
        // mutex protects writers, not readers). The invalid-value rejection is
        // covered by the resolver test in `phase::config`.
        if crate::timing::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(warmup_log_interval_env_override_lands_at_construction)
            ),
            &[(WARMUP_PROGRESS_LOG_INTERVAL_ENV, None)],
        ) {
            return;
        }
        assert_eq!(runner().inner.warmup_log_interval_ns, 30_000_000_000);
        unsafe { std::env::set_var(WARMUP_PROGRESS_LOG_INTERVAL_ENV, "5") };
        assert_eq!(runner().inner.warmup_log_interval_ns, 5_000_000_000);
        unsafe { std::env::set_var(WARMUP_PROGRESS_LOG_INTERVAL_ENV, "0") };
        assert_eq!(runner().inner.warmup_log_interval_ns, 0);
    }
}
