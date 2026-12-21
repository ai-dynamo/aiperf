// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lock-free-by-serialization phase progress and one-shot notifications.
//!
//! Mutations are
//! synchronous on one local executor; only event waits are async.

use std::cell::{Cell, RefCell, RefMut};
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::ops::{Deref, DerefMut};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use tokio::sync::Notify;

use crate::timing::StopConfig;

/// Facts needed when one wire request is issued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseSend {
    /// Whether this wire belongs to the root conversation rather than a DAG child.
    pub is_root: bool,
    /// Whether this is turn zero of a newly admitted root session.
    pub starts_session: bool,
    /// Planned root turns for a newly admitted session; ignored otherwise.
    pub planned_session_turns: u64,
}

impl PhaseSend {
    /// Construct a single-turn root session.
    pub fn single_turn_session() -> Self {
        Self {
            is_root: true,
            starts_session: true,
            planned_session_turns: 1,
        }
    }

    /// Construct a continuation in an existing root session.
    pub fn root_continuation() -> Self {
        Self {
            is_root: true,
            starts_session: false,
            planned_session_turns: 0,
        }
    }

    /// Construct a DAG-child wire that inherits its root's session.
    pub fn dag_child() -> Self {
        Self {
            is_root: false,
            starts_session: false,
            planned_session_turns: 0,
        }
    }
}

/// Result of atomically recording one issued request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseSendOutcome {
    /// Zero-based identifier within this phase.
    pub request_index: u64,
    /// Whether configured request/session bounds make this the final send.
    pub is_final_request: bool,
}

/// Facts needed when one wire request reaches terminal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseReturn {
    /// Whether the returned root turn closes its session.
    pub completes_session: bool,
    /// Whether transport classified the request as cancelled.
    pub cancelled: bool,
    /// Whether a non-cancelled return carried an error.
    pub errored: bool,
    /// Whether terminal must release prefill because TTFT never arrived.
    pub releases_prefill: bool,
}

/// Result of atomically recording one terminal request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseReturnOutcome {
    /// Counters advanced but other requests or branch work remain.
    Pending,
    /// Every frozen sent request is accounted for and branch work is drained.
    AllReturned,
    /// Completion counts were already frozen; the late callback was ignored.
    LateIgnored,
}

/// How a request-plane session ended, for retirement accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionEnd {
    /// The session's runner stop was not a cancellation.
    Finished,
    /// A phase end, an operator, or a parent cancellation closed the session.
    Cancelled,
    /// The guard-drop backstop: the session task was aborted (grace
    /// escalation) or unwound without an explicit close.
    Aborted,
}

/// Facts a session retirement reports to every owner of per-session state.
///
/// `issued` counts the turns the issuer accepted (`TurnLifecycleObserver::
/// on_issue` returned true), so `planned - issued` is the number of reserved
/// turns the retirement releases.
#[derive(Clone, Copy, Debug)]
pub struct SessionRetirement<'a> {
    /// Runtime session id (the `x_correlation_id`).
    pub session_id: &'a str,
    /// Turns the session planned at admission.
    pub planned: u64,
    /// Turns the issuer accepted before the session ended.
    pub issued: u64,
    /// How the session ended.
    pub end: SessionEnd,
}

/// What one session retirement changed at a count owner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RetireOutcome {
    /// Whether the retirement satisfied the configured sending bounds, so a
    /// `SessionCount` phase whose last session closes early completes instead
    /// of hanging.
    pub is_sending_complete: bool,
}

/// Invalid retirement input or a lifecycle contradiction at retirement time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetireError {
    /// The retirement asks to release more turns than remain reserved.
    Underflow {
        /// Turns the session planned at admission.
        planned: u64,
        /// Turns the issuer accepted.
        issued: u64,
        /// Turns still reserved at the owner when the retirement ran.
        remaining: u64,
    },
    /// A truncation end asked to release more turns than remain reserved.
    TruncationReleaseUnderflow {
        /// Turns the truncated conversation never sent.
        skipped: u64,
        /// Turns still reserved at the owner when the release ran.
        remaining: u64,
    },
    /// Retirement tried to finish branch work when none was pending.
    BranchWorkUnderflow,
    /// Retirement tried to close a root owner that was not held.
    OwnerSessionUnderflow,
    /// The phase's completed counts were already frozen (the drain had forced
    /// completion), so the retirement could not be counted.
    AfterCompletion,
}

impl Display for RetireError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Underflow {
                planned,
                issued,
                remaining,
            } => write!(
                f,
                "retiring {planned} planned / {issued} issued turns releases more turns than the {remaining} reserved"
            ),
            Self::TruncationReleaseUnderflow { skipped, remaining } => write!(
                f,
                "truncation end releases {skipped} skipped turns but only {remaining} remain reserved"
            ),
            Self::BranchWorkUnderflow => {
                write!(f, "retirement finished branch work when none was pending")
            }
            Self::OwnerSessionUnderflow => f.write_str("retirement closed an unheld root owner"),
            Self::AfterCompletion => {
                write!(
                    f,
                    "cannot retire a session after the phase counts are frozen"
                )
            }
        }
    }
}

impl Error for RetireError {}

/// Which session lifecycle the phase publishes, independently of admission budgets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SessionStatsContract {
    /// Publish the workload's existing session/owner lifecycle.
    #[default]
    OwnerLifecycle,
    /// Publish root-credit starts and final-root returns, not tree-slot retirement.
    RootCredits,
}

/// Mutable and frozen session statistics for one explicitly selected contract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionStatsCounters {
    /// Root sessions started under the selected contract.
    pub sent: u64,
    /// Non-cancelled terminal root returns, including errors.
    pub completed: u64,
    /// Cancelled terminal root returns.
    pub cancelled: u64,
    /// Started sessions when sending froze.
    pub final_sent: Option<u64>,
    /// Completed sessions when phase completion froze.
    pub final_completed: Option<u64>,
    /// Cancelled sessions when phase completion froze.
    pub final_cancelled: Option<u64>,
}

impl SessionStatsCounters {
    /// Started sessions without a semantic terminal return in this phase.
    pub fn in_flight(&self) -> u64 {
        self.sent.saturating_sub(self.completed + self.cancelled)
    }
}

/// Snapshot of mutable and frozen phase counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseProgressCounters {
    /// Total wire requests issued, including DAG children.
    pub requests_sent: u64,
    /// Benchmark admissions excluding prewarm; wire progress remains unchanged.
    pub benchmark_requests_sent: u64,
    /// Root wire requests issued.
    pub root_requests_sent: u64,
    /// Non-cancelled returned requests, successful or errored.
    pub requests_completed: u64,
    /// Cancelled returned requests.
    pub requests_cancelled: u64,
    /// Non-cancelled requests that returned an error.
    pub request_errors: u64,
    /// Root sessions admitted.
    pub sent_sessions: u64,
    /// Root sessions completed.
    pub completed_sessions: u64,
    /// Optional root-credit statistics, separate from physical owner budgets.
    pub root_credit_sessions: Option<SessionStatsCounters>,
    /// Root sessions cancelled.
    pub cancelled_sessions: u64,
    /// Planned turns across admitted root sessions.
    pub total_session_turns: u64,
    /// Root conversations held open by their owners, distinct from owed turns.
    pub open_owner_sessions: u64,
    /// Prefill slots released by TTFT or terminal fallback.
    pub prefills_released: u64,
    /// Frozen sent count after issuance closes.
    pub final_requests_sent: Option<u64>,
    /// Frozen completed count after phase completion.
    pub final_requests_completed: Option<u64>,
    /// Frozen cancelled count after phase completion.
    pub final_requests_cancelled: Option<u64>,
    /// Frozen error count after phase completion.
    pub final_request_errors: Option<u64>,
    /// Frozen admitted-session count after issuance closes.
    pub final_sent_sessions: Option<u64>,
    /// Frozen completed-session count after phase completion.
    pub final_completed_sessions: Option<u64>,
    /// Frozen cancelled-session count after phase completion.
    pub final_cancelled_sessions: Option<u64>,
    /// Branch/fan-out work that must drain before completion.
    pub pending_branch_work: u64,
    /// Session slots explicitly released by force-completion cleanup.
    pub stuck_session_slots_released: u64,
    /// Prefill slots explicitly released by force-completion cleanup.
    pub stuck_prefill_slots_released: u64,
    /// Root conversations ended early because a turn was truncated at the
    /// output-token cap.
    pub sessions_ended_on_truncation: u64,
    /// Turns never sent because their conversation ended early on a truncated
    /// turn.
    pub turns_skipped_on_truncation: u64,
    /// Request budget already attributed to earlier truncations that no send
    /// has consumed yet, so overlapping truncations cannot over-attribute.
    pub truncation_reserved_requests: u64,
}

impl PhaseProgressCounters {
    /// The workload-selected session statistics; admission fields stay unchanged.
    pub fn session_stats(&self) -> SessionStatsCounters {
        self.root_credit_sessions.unwrap_or(SessionStatsCounters {
            sent: self.sent_sessions,
            completed: self.completed_sessions,
            cancelled: self.cancelled_sessions,
            final_sent: self.final_sent_sessions,
            final_completed: self.final_completed_sessions,
            final_cancelled: self.final_cancelled_sessions,
        })
    }

    /// Issued requests not yet returned or cancelled.
    pub fn in_flight_requests(&self) -> u64 {
        self.requests_sent
            .saturating_sub(self.requests_completed + self.requests_cancelled)
    }

    /// Requests that have not released their prefill slot.
    pub fn in_flight_prefills(&self) -> u64 {
        self.requests_sent.saturating_sub(self.prefills_released)
    }
}

/// A cross-thread mirror of one phase's request and session counters, so a
/// coordinator can read every shard's progress at one instant instead of
/// merging per-shard snapshots taken at different times.
///
/// The owning phase executor is the only writer: every counter mutation
/// republishes the mirror with `Release` stores (a plain store, no
/// read-modify-write, so the hot path stays contention-free). Readers use
/// [`Self::load_issued`] and [`Self::load_terminal`] with `Acquire`; see
/// [`PhaseLiveCountersSnapshot::read_consistent`] for the cross-shard read
/// order that keeps in-flight counts from ever exceeding the true value.
#[derive(Debug, Default)]
pub struct PhaseLiveCounters {
    benchmark_requests_sent: AtomicU64,
    requests_sent: AtomicU64,
    sent_sessions: AtomicU64,
    requests_completed: AtomicU64,
    requests_cancelled: AtomicU64,
    request_errors: AtomicU64,
    completed_sessions: AtomicU64,
    cancelled_sessions: AtomicU64,
}

/// One instant's view of a [`PhaseLiveCounters`] mirror (or a sum of several).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseLiveCountersSnapshot {
    /// Requests issued.
    pub requests_sent: u64,
    /// Root sessions admitted.
    pub sent_sessions: u64,
    /// Non-cancelled returned requests (successful or errored).
    pub requests_completed: u64,
    /// Cancelled returned requests.
    pub requests_cancelled: u64,
    /// Non-cancelled requests that returned an error.
    pub request_errors: u64,
    /// Root sessions completed.
    pub completed_sessions: u64,
    /// Root sessions cancelled.
    pub cancelled_sessions: u64,
}

impl PhaseLiveCounters {
    fn publish(&self, counters: &PhaseProgressCounters) {
        let sessions = counters.session_stats();
        // Terminal counters first, issued counters last: a reader that
        // observes a new issue also observes every earlier terminal.
        self.requests_completed
            .store(counters.requests_completed, Ordering::Release);
        self.requests_cancelled
            .store(counters.requests_cancelled, Ordering::Release);
        self.request_errors
            .store(counters.request_errors, Ordering::Release);
        self.completed_sessions
            .store(sessions.completed, Ordering::Release);
        self.cancelled_sessions
            .store(sessions.cancelled, Ordering::Release);
        self.benchmark_requests_sent
            .store(counters.benchmark_requests_sent, Ordering::Release);
        self.requests_sent
            .store(counters.requests_sent, Ordering::Release);
        self.sent_sessions.store(sessions.sent, Ordering::Release);
    }

    /// Benchmark admissions, excluding prewarm, independent of wire progress.
    pub fn load_benchmark_issued(&self) -> u64 {
        self.benchmark_requests_sent.load(Ordering::Acquire)
    }

    /// The issued counters (`requests_sent`, `sent_sessions`).
    pub fn load_issued(&self) -> (u64, u64) {
        (
            self.requests_sent.load(Ordering::Acquire),
            self.sent_sessions.load(Ordering::Acquire),
        )
    }

    /// The terminal counters, read after every issued counter of a
    /// consistent read.
    pub fn load_terminal(&self) -> PhaseLiveCountersSnapshot {
        PhaseLiveCountersSnapshot {
            requests_sent: 0,
            sent_sessions: 0,
            requests_completed: self.requests_completed.load(Ordering::Acquire),
            requests_cancelled: self.requests_cancelled.load(Ordering::Acquire),
            request_errors: self.request_errors.load(Ordering::Acquire),
            completed_sessions: self.completed_sessions.load(Ordering::Acquire),
            cancelled_sessions: self.cancelled_sessions.load(Ordering::Acquire),
        }
    }

    /// This one mirror at one instant: issued counters, then terminal ones,
    /// clamped like [`PhaseLiveCountersSnapshot::read_consistent`].
    pub fn load_consistent(&self) -> PhaseLiveCountersSnapshot {
        let issued = self.load_issued();
        self.load_terminal().with_issued(issued)
    }
}

impl PhaseLiveCountersSnapshot {
    /// Read several executors' mirrors as one instant: every issued counter
    /// first, then every terminal counter. Terminal counters only grow, so
    /// each `issued - terminal` difference is at most the true in-flight
    /// count at the moment the issued reads finished — a request that
    /// migrates its concurrency slot to another executor between the reads
    /// can never be counted in flight twice. Returns one snapshot per mirror.
    pub fn read_consistent<'a>(
        mirrors: impl IntoIterator<Item = &'a PhaseLiveCounters> + Clone,
    ) -> Vec<Self> {
        let issued: Vec<(u64, u64)> = mirrors
            .clone()
            .into_iter()
            .map(|m| m.load_issued())
            .collect();
        mirrors
            .into_iter()
            .zip(issued)
            .map(|(mirror, issued)| mirror.load_terminal().with_issued(issued))
            .collect()
    }

    /// Combine a terminal read with the issued `(requests_sent,
    /// sent_sessions)` read before it. A terminal is always preceded by its
    /// issue on the writer, so the issued counts are clamped to at least the
    /// (later) terminal counts.
    fn with_issued(mut self, (requests_sent, sent_sessions): (u64, u64)) -> Self {
        self.requests_sent = requests_sent.max(
            self.requests_completed
                .saturating_add(self.requests_cancelled),
        );
        self.sent_sessions = sent_sessions.max(
            self.completed_sessions
                .saturating_add(self.cancelled_sessions),
        );
        self
    }

    /// Issued requests not yet returned or cancelled.
    pub fn in_flight_requests(&self) -> u64 {
        self.requests_sent.saturating_sub(
            self.requests_completed
                .saturating_add(self.requests_cancelled),
        )
    }
}

/// Mutable access to the counters that republishes the live mirror, if
/// any, when the borrow ends.
struct CountersGuard<'a> {
    counters: RefMut<'a, PhaseProgressCounters>,
    live: Option<&'a PhaseLiveCounters>,
}

impl Deref for CountersGuard<'_> {
    type Target = PhaseProgressCounters;
    fn deref(&self) -> &Self::Target {
        &self.counters
    }
}

impl DerefMut for CountersGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.counters
    }
}

impl Drop for CountersGuard<'_> {
    fn drop(&mut self) {
        if let Some(live) = self.live {
            live.publish(&self.counters);
        }
    }
}

struct PhaseProgressInner {
    stop: StopConfig,
    live: Option<Arc<PhaseLiveCounters>>,
    counters: RefCell<PhaseProgressCounters>,
    admissions_closed: Cell<bool>,
    is_return_drain_unbounded: Cell<bool>,
    sent_frozen: Cell<bool>,
    completed_frozen: Cell<bool>,
    all_sent: Cell<bool>,
    all_returned: Cell<bool>,
    sent_notify: Notify,
    returned_notify: Notify,
}

/// Cloneable local-loop progress handle shared by issuer and return callbacks.
#[derive(Clone)]
pub struct PhaseProgress {
    inner: Rc<PhaseProgressInner>,
}

impl PhaseProgress {
    /// Create zeroed progress for the configured stop bounds.
    pub fn new(stop: StopConfig) -> Self {
        Self::with_live_mirror(stop, None)
    }

    /// Create zeroed progress that republishes its counters into `live`
    /// after every mutation.
    pub fn with_live_mirror(stop: StopConfig, live: Option<Arc<PhaseLiveCounters>>) -> Self {
        Self {
            inner: Rc::new(PhaseProgressInner {
                stop,
                live,
                counters: RefCell::new(PhaseProgressCounters::default()),
                admissions_closed: Cell::new(false),
                is_return_drain_unbounded: Cell::new(false),
                sent_frozen: Cell::new(false),
                completed_frozen: Cell::new(false),
                all_sent: Cell::new(false),
                all_returned: Cell::new(false),
                sent_notify: Notify::new(),
                returned_notify: Notify::new(),
            }),
        }
    }

    /// Select reporting before any admission or wire event. Physical stop and
    /// owner counters are never changed by this selection.
    pub fn configure_session_stats(&self, contract: SessionStatsContract) {
        let mut counters = self.counters_mut();
        assert!(
            counters.requests_sent == 0 && counters.sent_sessions == 0,
            "session statistics contract must precede phase admission"
        );
        if contract == SessionStatsContract::RootCredits {
            counters
                .root_credit_sessions
                .get_or_insert_with(Default::default);
        }
    }

    /// Record an actual root start or an explicitly admitted gated root.
    /// The event owner deduplicates starts by phase-local root identity.
    pub fn record_root_session_start(&self) {
        if self.inner.sent_frozen.get() || self.inner.completed_frozen.get() {
            return;
        }
        if let Some(sessions) = self.counters_mut().root_credit_sessions.as_mut() {
            sessions.sent = sessions.sent.saturating_add(1);
        }
    }

    /// Record a final root credit return without retiring its physical tree.
    pub fn record_root_session_return(&self, cancelled: bool) {
        if self.inner.completed_frozen.get() {
            return;
        }
        if let Some(sessions) = self.counters_mut().root_credit_sessions.as_mut() {
            if cancelled {
                sessions.cancelled = sessions.cancelled.saturating_add(1);
            } else {
                sessions.completed = sessions.completed.saturating_add(1);
            }
        }
    }

    /// Reserve one additional root wire try; failure leaves the total unchanged.
    pub fn reserve_session_turn(&self) -> Result<(), PhaseProgressError> {
        if self.inner.sent_frozen.get() || self.inner.completed_frozen.get() {
            return Err(PhaseProgressError::SentAfterFreeze);
        }
        let mut counters = self.counters_mut();
        counters.total_session_turns = counters
            .total_session_turns
            .checked_add(1)
            .ok_or(PhaseProgressError::SessionTurnOverflow)?;
        Ok(())
    }

    /// Roll back a root try that was not admitted.
    pub fn release_session_turn(&self) -> Result<(), PhaseProgressError> {
        let mut counters = self.counters_mut();
        counters.total_session_turns = counters
            .total_session_turns
            .checked_sub(1)
            .ok_or(PhaseProgressError::SessionTurnUnderflow)?;
        Ok(())
    }

    /// Account for a root conversation that ends before its authored final turn
    /// because one turn was truncated at the output-token cap.
    ///
    /// The unsent turns leave the session-turn reservation so the session-target
    /// predicate stays satisfiable, and the early end is attributed to
    /// truncation. Mirrors the oracle's `CreditCounter.end_session_early`
    /// (`credit_counter.py`): attribution is skipped
    /// once sending is frozen, and under a request cap the attributed turns are
    /// capped at the remaining budget net of budget earlier truncations already
    /// reserved. Failure leaves every counter unchanged.
    pub fn end_session_early(&self, skipped_turns: u64) -> Result<(), PhaseProgressError> {
        let mut counters = self.counters_mut();
        let turns = counters
            .total_session_turns
            .checked_sub(skipped_turns)
            .ok_or(PhaseProgressError::SessionTurnUnderflow)?;
        counters.total_session_turns = turns;
        let attributable_turns = match self.inner.stop.total_expected_requests {
            None => skipped_turns,
            Some(cap) => skipped_turns.min(
                cap.saturating_sub(counters.requests_sent)
                    .saturating_sub(counters.truncation_reserved_requests),
            ),
        };
        if !self.inner.sent_frozen.get() && attributable_turns > 0 {
            counters.sessions_ended_on_truncation =
                counters.sessions_ended_on_truncation.saturating_add(1);
            counters.turns_skipped_on_truncation = counters
                .turns_skipped_on_truncation
                .saturating_add(attributable_turns);
            if self.inner.stop.total_expected_requests.is_some() {
                counters.truncation_reserved_requests = counters
                    .truncation_reserved_requests
                    .saturating_add(attributable_turns);
            }
        }
        Ok(())
    }

    /// Admit one tree without manufacturing a wire request or turn-zero index.
    /// Zero remaining root turns is valid; the owner still counts as one session.
    pub fn admit_tree_owner(&self, remaining_root_turns: u64) -> Result<(), PhaseProgressError> {
        if self.inner.sent_frozen.get()
            || self.inner.completed_frozen.get()
            || self.inner.admissions_closed.get()
        {
            return Err(PhaseProgressError::TreeAdmissionClosed);
        }
        let mut counters = self.counters_mut();
        if self
            .inner
            .stop
            .expected_num_sessions
            .is_some_and(|limit| counters.sent_sessions >= limit)
            || self
                .inner
                .stop
                .total_expected_requests
                .is_some_and(|limit| counters.requests_sent >= limit)
        {
            return Err(PhaseProgressError::TreeAdmissionClosed);
        }
        let sessions = counters
            .sent_sessions
            .checked_add(1)
            .ok_or(PhaseProgressError::SessionCountOverflow)?;
        let turns = counters
            .total_session_turns
            .checked_add(remaining_root_turns)
            .ok_or(PhaseProgressError::SessionTurnOverflow)?;
        let owners = counters
            .open_owner_sessions
            .checked_add(1)
            .ok_or(PhaseProgressError::OwnerSessionOverflow)?;
        counters.sent_sessions = sessions;
        counters.total_session_turns = turns;
        counters.open_owner_sessions = owners;
        Ok(())
    }

    /// Undo a tree admission before any of its requests or terminal are published.
    /// The caller owns the admission and must not roll back an issued owner.
    pub fn rollback_tree_owner(&self, remaining_root_turns: u64) -> Result<(), PhaseProgressError> {
        if self.inner.sent_frozen.get() || self.inner.completed_frozen.get() {
            return Err(PhaseProgressError::SentAfterFreeze);
        }
        let mut counters = self.counters_mut();
        let sessions = counters
            .sent_sessions
            .checked_sub(1)
            .ok_or(PhaseProgressError::SessionCountUnderflow)?;
        let turns = counters
            .total_session_turns
            .checked_sub(remaining_root_turns)
            .ok_or(PhaseProgressError::SessionTurnUnderflow)?;
        let owners = counters
            .open_owner_sessions
            .checked_sub(1)
            .ok_or(PhaseProgressError::OwnerSessionUnderflow)?;
        counters.sent_sessions = sessions;
        counters.total_session_turns = turns;
        counters.open_owner_sessions = owners;
        Ok(())
    }

    /// Hold a root conversation live independently of its owed wire turns.
    pub fn open_owner_session(&self) -> Result<(), PhaseProgressError> {
        if self.inner.sent_frozen.get() || self.inner.completed_frozen.get() {
            return Err(PhaseProgressError::SentAfterFreeze);
        }
        let mut counters = self.counters_mut();
        counters.open_owner_sessions = counters
            .open_owner_sessions
            .checked_add(1)
            .ok_or(PhaseProgressError::OwnerSessionOverflow)?;
        Ok(())
    }

    /// Close one live owner; failure leaves the count unchanged.
    pub fn close_owner_session(&self) -> Result<(), PhaseProgressError> {
        let mut counters = self.counters_mut();
        counters.open_owner_sessions = counters
            .open_owner_sessions
            .checked_sub(1)
            .ok_or(PhaseProgressError::OwnerSessionUnderflow)?;
        Ok(())
    }

    fn counters_mut(&self) -> CountersGuard<'_> {
        CountersGuard {
            counters: self.inner.counters.borrow_mut(),
            live: self.inner.live.as_deref(),
        }
    }

    /// Apply one admission's counter updates and evaluate the stop bounds.
    ///
    /// Shared by the scalar and batch admission paths so a change to either the
    /// counters or the bound predicates cannot land in only one of them. Takes
    /// an iterator rather than a slice so the scalar path still allocates
    /// nothing. Returns the first request index and whether this admission
    /// completes the phase.
    fn admit_sent<'a>(
        &self,
        sent: impl IntoIterator<Item = &'a PhaseSend>,
        is_benchmark: bool,
    ) -> (u64, bool) {
        let mut counters = self.counters_mut();
        let first_request_index = counters.requests_sent;
        for sent in sent {
            counters.requests_sent = counters.requests_sent.saturating_add(1);
            // A real send consumes one request of any budget an earlier
            // truncation reserved, so a later truncation cannot re-attribute it.
            if counters.truncation_reserved_requests > 0 {
                counters.truncation_reserved_requests -= 1;
            }
            if is_benchmark {
                counters.benchmark_requests_sent =
                    counters.benchmark_requests_sent.saturating_add(1);
            }
            if sent.is_root {
                counters.root_requests_sent = counters.root_requests_sent.saturating_add(1);
            }
            if sent.starts_session {
                counters.sent_sessions = counters.sent_sessions.saturating_add(1);
                counters.total_session_turns = counters
                    .total_session_turns
                    .saturating_add(sent.planned_session_turns);
            }
        }
        let request_bound = self
            .inner
            .stop
            .total_expected_requests
            .is_some_and(|expected| counters.requests_sent >= expected);
        let session_bound = self
            .inner
            .stop
            .expected_num_sessions
            .is_some_and(|expected| {
                counters.sent_sessions >= expected
                    && counters.root_requests_sent >= counters.total_session_turns
                    && counters.open_owner_sessions == 0
            });
        (first_request_index, request_bound || session_bound)
    }

    /// Atomically record one issued request.
    ///
    /// When this crosses the configured request/session bound, sent counts are
    /// frozen before the all-sent event is published.
    pub fn record_sent(&self, sent: PhaseSend) -> Result<PhaseSendOutcome, PhaseProgressError> {
        self.record_sent_with_eligibility(sent, true)
    }

    /// Record an accepted wire send and its benchmark eligibility in one publication.
    ///
    /// This is the per-wire-request admission path, so it computes the single
    /// outcome directly instead of routing through `Self::record_sent_batch_inner`,
    /// which would heap-allocate a one-element outcome `Vec` per issued request.
    /// The counters and bounds come from `Self::admit_sent`, the same helper
    /// the batch form uses, so the two cannot drift.
    pub fn record_sent_with_eligibility(
        &self,
        sent: PhaseSend,
        is_benchmark: bool,
    ) -> Result<PhaseSendOutcome, PhaseProgressError> {
        if self.inner.sent_frozen.get() {
            return Err(PhaseProgressError::SentAfterFreeze);
        }
        if sent.starts_session && (!sent.is_root || sent.planned_session_turns == 0) {
            return Err(PhaseProgressError::InvalidSessionStart);
        }

        let (request_index, is_final_request) =
            self.admit_sent(std::iter::once(&sent), is_benchmark);

        if is_final_request {
            self.mark_sending_complete();
        }
        Ok(PhaseSendOutcome {
            request_index,
            is_final_request,
        })
    }

    /// Record one issued graph node without allocating a batch or freezing
    /// while admitted traces still have reactive branch work.
    /// Record one issued graph node without allocating a batch or freezing
    /// while admitted traces still have reactive branch work.
    ///
    /// Only the request bound is evaluated here. A graph trace's session
    /// declares one planned turn (`PhaseSend::single_turn_session`) while it
    /// issues many nodes, so the session bound would be satisfied by the trace's
    /// *first* issue and freeze sending while the trace still had nodes to
    /// dispatch. A session-bounded graph phase closes sending through
    /// [`Self::close_graph_admissions`] once its source drains, which is the
    /// point at which no further trace can be admitted.
    pub fn record_graph_node_sent(
        &self,
        sent: PhaseSend,
    ) -> Result<PhaseSendOutcome, PhaseProgressError> {
        if self.inner.sent_frozen.get() || self.inner.completed_frozen.get() {
            return Err(PhaseProgressError::SentAfterFreeze);
        }
        if sent.starts_session && (!sent.is_root || sent.planned_session_turns == 0) {
            return Err(PhaseProgressError::InvalidSessionStart);
        }
        let (request_index, request_bound) = {
            let mut counters = self.counters_mut();
            let request_index = counters.requests_sent;
            counters.requests_sent = counters.requests_sent.saturating_add(1);
            counters.benchmark_requests_sent = counters.benchmark_requests_sent.saturating_add(1);
            // A real send consumes one request of any budget an earlier
            // truncation reserved, exactly as `admit_sent` does.
            if counters.truncation_reserved_requests > 0 {
                counters.truncation_reserved_requests -= 1;
            }
            if sent.is_root {
                counters.root_requests_sent = counters.root_requests_sent.saturating_add(1);
            }
            if sent.starts_session {
                counters.sent_sessions = counters.sent_sessions.saturating_add(1);
                counters.total_session_turns = counters
                    .total_session_turns
                    .saturating_add(sent.planned_session_turns);
            }
            let request_bound = self
                .inner
                .stop
                .total_expected_requests
                .is_some_and(|expected| counters.requests_sent >= expected);
            (request_index, request_bound)
        };
        if request_bound {
            self.mark_sending_complete();
        }
        Ok(PhaseSendOutcome {
            request_index,
            is_final_request: request_bound,
        })
    }

    /// Record one issued DAG-child request.
    ///
    /// Mirrors Python's child arm: the wire-request counter always advances —
    /// the counter never refuses a child — even after sent counts froze. A
    /// child that crosses the request-count cap is the oracle's
    /// `is_final_credit` for a child increment, so it freezes the sent counts
    /// again and publishes all-sent; the re-snapshot includes the child, just
    /// as the oracle's unguarded `freeze_sent_counts` does. A child that does
    /// not cross the cap leaves the frozen `final_requests_sent` at its earlier
    /// snapshot while `requests_sent` grows with the drain's children. The
    /// session target cannot be satisfied by a child because the child moves no
    /// session counter.
    ///
    /// The record is always [`PhaseSend::dag_child()`]: the child inherits its
    /// parent's session slot, so no session counters move here.
    pub fn record_dag_child_sent(&self) -> PhaseSendOutcome {
        self.record_dag_child_sent_with_eligibility(true)
    }

    /// Record a child wire send with its benchmark eligibility, even after freeze.
    pub fn record_dag_child_sent_with_eligibility(&self, is_benchmark: bool) -> PhaseSendOutcome {
        let (request_index, request_bound) = {
            let mut counters = self.counters_mut();
            let request_index = counters.requests_sent;
            counters.requests_sent = counters.requests_sent.saturating_add(1);
            if is_benchmark {
                counters.benchmark_requests_sent =
                    counters.benchmark_requests_sent.saturating_add(1);
            }
            let request_bound = self
                .inner
                .stop
                .total_expected_requests
                .is_some_and(|expected| counters.requests_sent >= expected);
            (request_index, request_bound)
        };
        if request_bound {
            self.mark_sending_complete();
        }
        PhaseSendOutcome {
            request_index,
            is_final_request: request_bound,
        }
    }

    /// Atomically record one admitted batch before evaluating stop bounds.
    ///
    /// For a caller that admits a whole session's turns at once, the batch is
    /// counted in one step. The graph runtime counts per issued wire request through
    /// [`record_graph_node_sent`](Self::record_graph_node_sent) instead — a
    /// trace's planned node count is not the number of requests a bounded phase
    /// will make. Empty batches are accepted as a no-op.
    pub fn record_sent_batch(
        &self,
        sent: &[PhaseSend],
    ) -> Result<Vec<PhaseSendOutcome>, PhaseProgressError> {
        self.record_sent_batch_inner(sent, true)
    }

    fn record_sent_batch_inner(
        &self,
        sent: &[PhaseSend],
        is_benchmark: bool,
    ) -> Result<Vec<PhaseSendOutcome>, PhaseProgressError> {
        if sent.is_empty() {
            return Ok(Vec::new());
        }
        if self.inner.sent_frozen.get() {
            return Err(PhaseProgressError::SentAfterFreeze);
        }
        if sent
            .iter()
            .any(|sent| sent.starts_session && (!sent.is_root || sent.planned_session_turns == 0))
        {
            return Err(PhaseProgressError::InvalidSessionStart);
        }

        let (first_request_index, is_final_request) = self.admit_sent(sent.iter(), is_benchmark);

        if is_final_request {
            self.mark_sending_complete();
        }
        Ok((0..sent.len())
            .map(|offset| PhaseSendOutcome {
                request_index: first_request_index.saturating_add(offset as u64),
                is_final_request: is_final_request && offset + 1 == sent.len(),
            })
            .collect())
    }

    /// The workload ended issuance itself (oracle loop `finish_loop` +
    /// `signal_sending_complete`): close sending now and let the runner wait
    /// for the in-flight requests without a grace deadline.
    pub fn finish_issuance(&self) {
        self.inner.is_return_drain_unbounded.set(true);
        self.mark_sending_complete();
    }

    /// Graph twin of [`Self::finish_issuance`]: close root admissions as
    /// [`Self::close_graph_admissions`] does, so traces already admitted
    /// settle their in-progress sends instead of tripping the sent freeze, and
    /// drain the in-flight requests without a grace deadline.
    pub fn finish_graph_issuance(&self) {
        self.inner.is_return_drain_unbounded.set(true);
        self.close_graph_admissions();
    }

    /// Whether [`Self::finish_issuance`] or [`Self::finish_graph_issuance`]
    /// lifted the return-drain deadline.
    pub fn is_return_drain_unbounded(&self) -> bool {
        self.inner.is_return_drain_unbounded.get()
    }

    /// Close new graph-root admissions, but let already-admitted traces issue
    /// children until their branch-work leases drain. Once no branch work is
    /// pending, freeze the sent count and publish all-sent.
    pub fn close_graph_admissions(&self) {
        self.inner.admissions_closed.set(true);
        if self.inner.counters.borrow().pending_branch_work == 0 {
            self.mark_sending_complete();
        }
    }

    /// Freeze sent counters without publishing the all-sent event.
    ///
    /// The runner uses this split operation so it can preserve the required
    /// lifecycle → freeze → cancel-pending → signal ordering on timeout.
    ///
    /// Every call re-snapshots the current counters, exactly as the oracle's
    /// `freeze_sent_counts` assigns unconditionally. DAG children keep
    /// dispatching after the strategy loop's freeze (the oracle opts
    /// `LifecycleStopCondition` out of child gating), and a child that crosses
    /// the request cap calls this again so `final_requests_sent` includes it.
    pub fn freeze_sent_counts(&self) {
        self.inner.sent_frozen.set(true);
        let mut counters = self.counters_mut();
        counters.final_requests_sent = Some(counters.requests_sent);
        counters.final_sent_sessions = Some(counters.sent_sessions);
        if let Some(sessions) = counters.root_credit_sessions.as_mut() {
            sessions.final_sent = Some(sessions.sent);
        }
    }

    /// Publish the all-sent event after sent counts have been frozen.
    pub fn signal_all_sent(&self) {
        debug_assert!(self.inner.sent_frozen.get());
        if !self.inner.all_sent.replace(true) {
            self.inner.sent_notify.notify_waiters();
        }
        self.maybe_signal_all_returned();
    }

    /// Freeze sent counters, then publish the all-sent one-shot event.
    pub fn mark_sending_complete(&self) {
        self.freeze_sent_counts();
        self.signal_all_sent();
    }

    /// Atomically record one terminal callback.
    pub fn record_returned(&self, returned: PhaseReturn) -> PhaseReturnOutcome {
        if self.inner.completed_frozen.get() {
            return PhaseReturnOutcome::LateIgnored;
        }
        {
            let mut counters = self.counters_mut();
            if returned.cancelled {
                counters.requests_cancelled += 1;
                if returned.completes_session {
                    counters.cancelled_sessions += 1;
                }
            } else {
                counters.requests_completed += 1;
                if returned.completes_session {
                    counters.completed_sessions += 1;
                }
                if returned.errored {
                    counters.request_errors += 1;
                }
            }
            if returned.releases_prefill {
                counters.prefills_released += 1;
            }
        }
        if self.maybe_signal_all_returned() {
            PhaseReturnOutcome::AllReturned
        } else {
            PhaseReturnOutcome::Pending
        }
    }

    /// Close a session once its terminal turn is known out of band: a graph
    /// session whose last possible reactive node is known (node returns cannot
    /// identify that terminal turn before the trace drains), or a retired
    /// request-plane session ([`Self::retire_session`]).
    pub fn record_session_terminal(&self, cancelled: bool) {
        if self.inner.completed_frozen.get() {
            return;
        }
        let mut counters = self.counters_mut();
        if cancelled {
            counters.cancelled_sessions = counters.cancelled_sessions.saturating_add(1);
        } else {
            counters.completed_sessions = counters.completed_sessions.saturating_add(1);
        }
    }

    /// Retire one request-plane session's unissued turns and record its
    /// terminal.
    ///
    /// The retirement rule (the request-plane session lifecycle on the
    /// scheduled runtime): `issued == 0` (a turn-0 refusal, or no turn issued)
    /// is a no-op because nothing was added; `issued == planned` is a no-op
    /// because the final turn's return already counted the session; only
    /// `0 < issued < planned` releases the `planned - issued` unsent turns
    /// from `total_session_turns` and records the session terminal once —
    /// `Finished` counts `completed_sessions`, `Cancelled` and `Aborted` count
    /// `cancelled_sessions`. Request and session bounds are then re-evaluated
    /// exactly as [`Self::record_sent_batch`] does, so a `SessionCount` phase
    /// whose last session closes early observes sending complete.
    pub fn retire_session(
        &self,
        retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        self.retire_session_inner(retirement, false)
    }

    /// Retire an owner-managed root whose physical final return never counts
    /// its session terminal. The caller's guard ensures exactly-once retirement.
    pub fn retire_owner_session(
        &self,
        retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        self.retire_session_inner(retirement, true)
    }

    /// Settle an explicitly admitted tree after its root and child work drains.
    ///
    /// Unlike first-wire admission, zero issued root requests still count one
    /// terminal and release the full reservation. After a forced completed freeze,
    /// cleanup releases liveness without changing the frozen terminal counts.
    pub fn retire_tree_owner(
        &self,
        retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        {
            let mut counters = self.counters_mut();
            if retirement.issued > retirement.planned
                || retirement.planned - retirement.issued > counters.total_session_turns
            {
                return Err(RetireError::Underflow {
                    planned: retirement.planned,
                    issued: retirement.issued,
                    remaining: counters.total_session_turns,
                });
            }
            let owners = counters
                .open_owner_sessions
                .checked_sub(1)
                .ok_or(RetireError::OwnerSessionUnderflow)?;
            counters.total_session_turns -= retirement.planned - retirement.issued;
            counters.open_owner_sessions = owners;
        }
        self.record_session_terminal(retirement.end != SessionEnd::Finished);
        let is_sending_complete = {
            let counters = self.inner.counters.borrow();
            self.inner
                .stop
                .total_expected_requests
                .is_some_and(|limit| counters.requests_sent >= limit)
                || self.inner.stop.expected_num_sessions.is_some_and(|limit| {
                    counters.sent_sessions >= limit
                        && counters.root_requests_sent >= counters.total_session_turns
                        && counters.open_owner_sessions == 0
                })
        };
        if is_sending_complete {
            self.mark_sending_complete();
        }
        Ok(RetireOutcome {
            is_sending_complete,
        })
    }

    fn retire_session_inner(
        &self,
        retirement: &SessionRetirement<'_>,
        is_owner_managed: bool,
    ) -> Result<RetireOutcome, RetireError> {
        let remaining_now = self.inner.counters.borrow().total_session_turns;
        if retirement.issued > retirement.planned {
            return Err(RetireError::Underflow {
                planned: retirement.planned,
                issued: retirement.issued,
                remaining: remaining_now,
            });
        }
        let unsent = retirement.planned - retirement.issued;
        if !is_owner_managed && (retirement.issued == 0 || unsent == 0) {
            return Ok(RetireOutcome::default());
        }
        if self.inner.completed_frozen.get() {
            return Err(RetireError::AfterCompletion);
        }
        {
            let mut counters = self.counters_mut();
            let release = if retirement.issued == 0 { 0 } else { unsent };
            if release > counters.total_session_turns {
                return Err(RetireError::Underflow {
                    planned: retirement.planned,
                    issued: retirement.issued,
                    remaining: counters.total_session_turns,
                });
            }
            if is_owner_managed {
                counters.open_owner_sessions = counters
                    .open_owner_sessions
                    .checked_sub(1)
                    .ok_or(RetireError::OwnerSessionUnderflow)?;
            }
            counters.total_session_turns -= release;
        }
        if retirement.issued > 0 {
            self.record_session_terminal(retirement.end != SessionEnd::Finished);
        }
        let is_sending_complete = {
            let counters = self.inner.counters.borrow();
            let request_bound = self
                .inner
                .stop
                .total_expected_requests
                .is_some_and(|expected| counters.requests_sent >= expected);
            let session_bound = self
                .inner
                .stop
                .expected_num_sessions
                .is_some_and(|expected| {
                    counters.sent_sessions >= expected
                        && counters.root_requests_sent >= counters.total_session_turns
                        && counters.open_owner_sessions == 0
                });
            request_bound || session_bound
        };
        if is_sending_complete {
            self.mark_sending_complete();
        }
        Ok(RetireOutcome {
            is_sending_complete,
        })
    }

    /// Record the first-token release for one request.
    pub fn record_first_token(&self) {
        if !self.inner.completed_frozen.get() {
            self.counters_mut().prefills_released += 1;
        }
    }

    /// Add branch work that must finish before all-returned can be signalled.
    pub fn begin_branch_work(&self) {
        let mut counters = self.counters_mut();
        counters.pending_branch_work = counters.pending_branch_work.saturating_add(1);
    }

    /// Finish one unit of branch work and re-evaluate phase completion.
    pub fn finish_branch_work(&self) -> Result<bool, PhaseProgressError> {
        {
            let mut counters = self.counters_mut();
            if counters.pending_branch_work == 0 {
                return Err(PhaseProgressError::BranchWorkUnderflow);
            }
            counters.pending_branch_work -= 1;
        }
        if self.inner.admissions_closed.get()
            && self.inner.counters.borrow().pending_branch_work == 0
        {
            self.mark_sending_complete();
        }
        Ok(self.maybe_signal_all_returned())
    }

    /// True when every frozen send is accounted for and branch work is empty.
    pub fn check_all_returned_or_cancelled(&self) -> bool {
        let counters = self.inner.counters.borrow();
        counters.final_requests_sent.is_some_and(|sent| {
            counters.requests_completed + counters.requests_cancelled >= sent
                && counters.pending_branch_work == 0
                && counters.open_owner_sessions == 0
        })
    }

    fn maybe_signal_all_returned(&self) -> bool {
        if self.check_all_returned_or_cancelled() {
            if !self.inner.all_returned.replace(true) {
                self.inner.returned_notify.notify_waiters();
            }
            true
        } else {
            false
        }
    }

    /// Force the all-returned event without falsifying completion counters.
    pub fn force_all_returned(&self) {
        if !self.inner.all_returned.replace(true) {
            self.inner.returned_notify.notify_waiters();
        }
    }

    /// Record slots recovered because cancelled work never returned.
    pub fn record_stuck_slots_released(&self, session: u64, prefill: u64) {
        let mut counters = self.counters_mut();
        counters.stuck_session_slots_released = counters
            .stuck_session_slots_released
            .saturating_add(session);
        counters.stuck_prefill_slots_released = counters
            .stuck_prefill_slots_released
            .saturating_add(prefill);
    }

    /// Freeze terminal counters so late callbacks cannot alter final stats.
    pub fn freeze_completed_counts(&self) {
        if self.inner.completed_frozen.replace(true) {
            return;
        }
        let mut counters = self.counters_mut();
        counters.final_requests_completed = Some(counters.requests_completed);
        counters.final_requests_cancelled = Some(counters.requests_cancelled);
        counters.final_request_errors = Some(counters.request_errors);
        counters.final_completed_sessions = Some(counters.completed_sessions);
        counters.final_cancelled_sessions = Some(counters.cancelled_sessions);
        if let Some(sessions) = counters.root_credit_sessions.as_mut() {
            sessions.final_completed = Some(sessions.completed);
            sessions.final_cancelled = Some(sessions.cancelled);
        }
    }

    /// Wait until sent counts have been frozen and issuance has closed.
    pub async fn wait_all_sent(&self) {
        wait_flag(&self.inner.all_sent, &self.inner.sent_notify).await;
    }

    /// Wait until returns are complete or the runner forces the event.
    pub async fn wait_all_returned(&self) {
        wait_flag(&self.inner.all_returned, &self.inner.returned_notify).await;
    }

    /// Whether issuance has closed.
    pub fn all_sent(&self) -> bool {
        self.inner.all_sent.get()
    }

    /// Whether return handling has been signalled complete.
    pub fn all_returned(&self) -> bool {
        self.inner.all_returned.get()
    }

    /// Copy current and frozen counters.
    pub fn snapshot(&self) -> PhaseProgressCounters {
        *self.inner.counters.borrow()
    }
}

async fn wait_flag(flag: &Cell<bool>, notify: &Notify) {
    loop {
        let notified = notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if flag.get() {
            return;
        }
        notified.await;
    }
}

/// Invalid phase progress mutation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseProgressError {
    /// An issuer attempted to send after sent counts were frozen.
    SentAfterFreeze,
    /// Session-start metadata was inconsistent or had zero planned turns.
    InvalidSessionStart,
    /// Branch completion was recorded without matching pending work.
    BranchWorkUnderflow,
    /// An additional reserved root turn cannot fit the counter.
    SessionTurnOverflow,
    /// A rollback has no matching reserved root turn.
    SessionTurnUnderflow,
    /// An additional live root owner cannot fit the counter.
    OwnerSessionOverflow,
    /// A root owner close has no matching live owner.
    OwnerSessionUnderflow,
    /// A new explicitly owned tree would exceed an admission bound.
    TreeAdmissionClosed,
    /// A request counter cannot represent another owned-root request.
    RequestCountOverflow,
    /// A started-session counter cannot represent another admitted owner.
    SessionCountOverflow,
    /// An admission rollback has no matching started session.
    SessionCountUnderflow,
}

impl Display for PhaseProgressError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SentAfterFreeze => write!(f, "cannot record a send after sending complete"),
            Self::InvalidSessionStart => write!(
                f,
                "a new session must be a root request with at least one planned turn"
            ),
            Self::BranchWorkUnderflow => {
                write!(f, "cannot finish branch work when none is pending")
            }
            Self::SessionTurnOverflow => f.write_str("session turn reservation overflow"),
            Self::SessionTurnUnderflow => f.write_str("session turn reservation underflow"),
            Self::OwnerSessionOverflow => f.write_str("live session owner counter overflow"),
            Self::OwnerSessionUnderflow => f.write_str("live session owner counter underflow"),
            Self::TreeAdmissionClosed => f.write_str("tree owner admissions are closed"),
            Self::RequestCountOverflow => f.write_str("request counter overflow"),
            Self::SessionCountOverflow => f.write_str("started session counter overflow"),
            Self::SessionCountUnderflow => f.write_str("started session counter underflow"),
        }
    }
}

impl Error for PhaseProgressError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_admission_overflow_is_atomic_for_every_reserved_counter() {
        for counters in [
            PhaseProgressCounters {
                sent_sessions: u64::MAX,
                ..Default::default()
            },
            PhaseProgressCounters {
                total_session_turns: u64::MAX,
                ..Default::default()
            },
            PhaseProgressCounters {
                open_owner_sessions: u64::MAX,
                ..Default::default()
            },
        ] {
            let progress = PhaseProgress::new(StopConfig::default());
            *progress.inner.counters.borrow_mut() = counters;
            assert!(progress.admit_tree_owner(1).is_err());
            assert_eq!(progress.snapshot(), counters);
        }
    }

    #[test]
    fn tree_admission_rollback_underflow_is_atomic() {
        for counters in [
            PhaseProgressCounters {
                total_session_turns: 1,
                open_owner_sessions: 1,
                ..Default::default()
            },
            PhaseProgressCounters {
                sent_sessions: 1,
                open_owner_sessions: 1,
                ..Default::default()
            },
            PhaseProgressCounters {
                sent_sessions: 1,
                total_session_turns: 1,
                ..Default::default()
            },
        ] {
            let progress = PhaseProgress::new(StopConfig::default());
            *progress.inner.counters.borrow_mut() = counters;
            assert!(progress.rollback_tree_owner(1).is_err());
            assert_eq!(progress.snapshot(), counters);
        }
    }

    #[test]
    fn graph_node_and_batch_sends_publish_benchmark_admissions() {
        let mirror = Arc::new(PhaseLiveCounters::default());
        let progress = PhaseProgress::with_live_mirror(StopConfig::default(), Some(mirror.clone()));
        progress
            .record_graph_node_sent(PhaseSend::single_turn_session())
            .unwrap();
        progress
            .record_graph_node_sent(PhaseSend::dag_child())
            .unwrap();
        assert_eq!(progress.snapshot().benchmark_requests_sent, 2);
        assert_eq!(mirror.load_benchmark_issued(), 2);
        progress
            .record_sent_batch(&[PhaseSend::single_turn_session(), PhaseSend::dag_child()])
            .unwrap();
        assert_eq!(progress.snapshot().benchmark_requests_sent, 4);
        assert_eq!(mirror.load_benchmark_issued(), 4);
        assert_eq!(mirror.load_consistent().requests_sent, 4);
        assert_eq!(mirror.load_consistent().in_flight_requests(), 4);
    }

    #[test]
    fn owner_liveness_keeps_phase_open_without_a_phantom_turn() {
        let progress = PhaseProgress::new(StopConfig {
            expected_num_sessions: Some(1),
            ..StopConfig::default()
        });
        progress.open_owner_session().unwrap();
        let sent = progress
            .record_sent(PhaseSend::single_turn_session())
            .unwrap();
        assert!(!sent.is_final_request);
        assert!(!progress.all_sent());
        assert_eq!(progress.snapshot().total_session_turns, 1);
        assert_eq!(progress.snapshot().open_owner_sessions, 1);
        progress.record_returned(PhaseReturn::default());
        progress.reserve_session_turn().unwrap();
        assert_eq!(progress.snapshot().total_session_turns, 2);
        progress.release_session_turn().unwrap();
        assert_eq!(progress.snapshot().total_session_turns, 1);
        progress.close_owner_session().unwrap();
        assert_eq!(progress.snapshot().open_owner_sessions, 0);
    }

    #[test]
    fn end_session_early_releases_unsent_turns_and_counts_the_truncation() {
        let progress = PhaseProgress::new(StopConfig::default());
        progress
            .record_sent(PhaseSend {
                is_root: true,
                starts_session: true,
                planned_session_turns: 4,
            })
            .unwrap();
        assert_eq!(progress.snapshot().total_session_turns, 4);

        progress.end_session_early(2).unwrap();
        let counters = progress.snapshot();
        assert_eq!(counters.total_session_turns, 2);
        assert_eq!(counters.sessions_ended_on_truncation, 1);
        assert_eq!(counters.turns_skipped_on_truncation, 2);

        // Releasing more than remains is a fault, never a wraparound.
        assert_eq!(
            progress.end_session_early(3),
            Err(PhaseProgressError::SessionTurnUnderflow)
        );
        assert_eq!(progress.snapshot().turns_skipped_on_truncation, 2);
    }

    #[test]
    fn end_session_early_caps_attributed_turns_at_the_remaining_request_budget() {
        // One of three budgeted requests is sent, so only two of the four
        // unsent turns are attributable; all four still leave the reservation.
        let progress = PhaseProgress::new(StopConfig {
            total_expected_requests: Some(3),
            ..StopConfig::default()
        });
        progress
            .record_sent(PhaseSend {
                is_root: true,
                starts_session: true,
                planned_session_turns: 5,
            })
            .unwrap();
        progress.end_session_early(4).unwrap();
        let counters = progress.snapshot();
        assert_eq!(counters.total_session_turns, 1);
        assert_eq!(counters.sessions_ended_on_truncation, 1);
        assert_eq!(counters.turns_skipped_on_truncation, 2);

        // A second truncation before the next send sees the budget already
        // reserved and attributes nothing more.
        progress.end_session_early(1).unwrap();
        assert_eq!(progress.snapshot().turns_skipped_on_truncation, 2);
    }

    #[test]
    fn owner_retirement_counts_full_plan_terminal_once() {
        let progress = PhaseProgress::new(StopConfig {
            expected_num_sessions: Some(1),
            ..StopConfig::default()
        });
        progress.open_owner_session().unwrap();
        progress
            .record_sent(PhaseSend::single_turn_session())
            .unwrap();
        progress.record_returned(PhaseReturn::default());
        assert!(!progress.all_sent());
        let outcome = progress
            .retire_owner_session(&retirement(1, 1, SessionEnd::Finished))
            .unwrap();
        assert!(outcome.is_sending_complete);
        assert!(progress.all_sent());
        assert!(progress.all_returned());
        assert_eq!(progress.snapshot().completed_sessions, 1);
        assert_eq!(progress.snapshot().total_session_turns, 1);
        assert_eq!(progress.snapshot().open_owner_sessions, 0);
        assert_eq!(
            progress.retire_owner_session(&retirement(1, 1, SessionEnd::Finished)),
            Err(RetireError::OwnerSessionUnderflow)
        );
        assert_eq!(progress.snapshot().completed_sessions, 1);
    }

    #[test]
    fn refused_owner_retires_without_a_session_terminal_or_reservation() {
        let progress = PhaseProgress::new(StopConfig::default());
        progress.open_owner_session().unwrap();
        progress
            .retire_owner_session(&retirement(3, 0, SessionEnd::Cancelled))
            .unwrap();
        assert_eq!(progress.snapshot(), PhaseProgressCounters::default());
    }

    #[test]
    fn owner_retirement_after_completed_freeze_is_unchanged() {
        let progress = PhaseProgress::new(StopConfig::default());
        progress.open_owner_session().unwrap();
        progress
            .record_sent(PhaseSend::single_turn_session())
            .unwrap();
        progress.mark_sending_complete();
        progress.freeze_completed_counts();
        let before = progress.snapshot();
        assert_eq!(
            progress.retire_owner_session(&retirement(1, 1, SessionEnd::Aborted)),
            Err(RetireError::AfterCompletion)
        );
        assert_eq!(progress.snapshot(), before);
    }

    #[test]
    fn owner_and_retry_reservations_reject_frozen_phase() {
        let progress = PhaseProgress::new(StopConfig::default());
        progress.mark_sending_complete();
        assert_eq!(
            progress.open_owner_session(),
            Err(PhaseProgressError::SentAfterFreeze)
        );
        assert_eq!(
            progress.reserve_session_turn(),
            Err(PhaseProgressError::SentAfterFreeze)
        );
        assert_eq!(progress.snapshot().open_owner_sessions, 0);
        assert_eq!(progress.snapshot().total_session_turns, 0);
    }

    #[test]
    fn owner_and_retry_reservation_arithmetic_is_checked() {
        let progress = PhaseProgress::new(StopConfig::default());
        assert_eq!(
            progress.release_session_turn(),
            Err(PhaseProgressError::SessionTurnUnderflow)
        );
        assert_eq!(
            progress.close_owner_session(),
            Err(PhaseProgressError::OwnerSessionUnderflow)
        );
        progress.inner.counters.borrow_mut().total_session_turns = u64::MAX;
        progress.inner.counters.borrow_mut().open_owner_sessions = u64::MAX;
        assert_eq!(
            progress.reserve_session_turn(),
            Err(PhaseProgressError::SessionTurnOverflow)
        );
        assert_eq!(
            progress.open_owner_session(),
            Err(PhaseProgressError::OwnerSessionOverflow)
        );
        assert_eq!(progress.snapshot().total_session_turns, u64::MAX);
        assert_eq!(progress.snapshot().open_owner_sessions, u64::MAX);
    }

    #[test]
    fn final_send_freezes_before_return_completion_check() {
        let progress = PhaseProgress::new(StopConfig {
            total_expected_requests: Some(1),
            ..StopConfig::default()
        });
        let returned = progress.record_returned(PhaseReturn {
            completes_session: true,
            ..PhaseReturn::default()
        });
        assert_eq!(returned, PhaseReturnOutcome::Pending);

        let sent = progress
            .record_sent(PhaseSend::single_turn_session())
            .unwrap();
        assert!(sent.is_final_request);
        assert!(progress.all_sent());
        assert!(progress.all_returned());
        assert_eq!(progress.snapshot().final_requests_sent, Some(1));
    }

    #[test]
    fn branch_work_conjunct_defers_return_completion() {
        let progress = PhaseProgress::new(StopConfig {
            total_expected_requests: Some(1),
            ..StopConfig::default()
        });
        progress.begin_branch_work();
        progress
            .record_sent(PhaseSend::single_turn_session())
            .unwrap();
        assert_eq!(
            progress.record_returned(PhaseReturn {
                completes_session: true,
                ..PhaseReturn::default()
            }),
            PhaseReturnOutcome::Pending
        );
        assert!(!progress.all_returned());
        assert!(progress.finish_branch_work().unwrap());
        assert!(progress.all_returned());
    }

    #[test]
    fn graph_nodes_can_issue_after_source_closes_while_trace_work_is_live() {
        let progress = PhaseProgress::new(StopConfig {
            total_expected_requests: Some(3),
            ..StopConfig::default()
        });
        progress.begin_branch_work();
        progress.close_graph_admissions();
        assert!(!progress.all_sent());

        progress
            .record_graph_node_sent(PhaseSend::single_turn_session())
            .unwrap();
        progress
            .record_graph_node_sent(PhaseSend::dag_child())
            .unwrap();
        assert_eq!(progress.snapshot().final_requests_sent, None);
        for _ in 0..2 {
            assert_eq!(
                progress.record_returned(PhaseReturn::default()),
                PhaseReturnOutcome::Pending
            );
        }
        progress.record_session_terminal(false);
        assert!(!progress.all_returned());
        assert!(progress.finish_branch_work().unwrap());
        assert!(progress.all_sent());
        assert!(progress.all_returned());
        assert_eq!(progress.snapshot().final_requests_sent, Some(2));
        assert_eq!(progress.snapshot().final_sent_sessions, Some(1));
        assert_eq!(progress.snapshot().completed_sessions, 1);
        assert_eq!(
            progress.record_graph_node_sent(PhaseSend::dag_child()),
            Err(PhaseProgressError::SentAfterFreeze)
        );
    }

    /// A graph workload ending issuance itself (the AgentPerf v2 loop finish)
    /// lifts the return-drain deadline but, unlike `finish_issuance`, does not
    /// freeze sends at once: a trace still dispatching records its send, and
    /// sending completes when the admitted branch work drains.
    #[test]
    fn graph_issuance_finish_drains_unbounded_and_settles_live_sends() {
        let progress = PhaseProgress::new(StopConfig::default());
        progress.begin_branch_work();
        progress.finish_graph_issuance();
        assert!(progress.is_return_drain_unbounded());
        assert!(!progress.all_sent());
        progress
            .record_graph_node_sent(PhaseSend::single_turn_session())
            .unwrap();
        assert!(!progress.finish_branch_work().unwrap());
        assert!(progress.all_sent());
        assert_eq!(progress.snapshot().final_requests_sent, Some(1));
        assert_eq!(
            progress.record_graph_node_sent(PhaseSend::dag_child()),
            Err(PhaseProgressError::SentAfterFreeze)
        );
    }

    #[test]
    fn cancelled_graph_trace_drains_branch_work_before_freezing_sent_count() {
        let progress = PhaseProgress::new(StopConfig {
            total_expected_requests: Some(3),
            ..StopConfig::default()
        });
        progress.begin_branch_work();
        progress
            .record_graph_node_sent(PhaseSend::single_turn_session())
            .unwrap();
        progress.close_graph_admissions();
        assert!(!progress.all_sent());
        assert_eq!(
            progress.record_returned(PhaseReturn {
                cancelled: true,
                ..PhaseReturn::default()
            }),
            PhaseReturnOutcome::Pending
        );
        progress.record_session_terminal(true);
        assert!(progress.finish_branch_work().unwrap());
        assert_eq!(progress.snapshot().final_requests_sent, Some(1));
        assert_eq!(progress.snapshot().requests_cancelled, 1);
        assert_eq!(progress.snapshot().cancelled_sessions, 1);
        assert!(progress.all_returned());
        assert_eq!(
            progress.record_graph_node_sent(PhaseSend::dag_child()),
            Err(PhaseProgressError::SentAfterFreeze)
        );
    }

    #[test]
    fn request_cap_counts_children_but_session_cap_uses_root_turns() {
        let progress = PhaseProgress::new(StopConfig {
            total_expected_requests: Some(4),
            expected_num_sessions: Some(1),
            expected_duration_ns: None,
        });
        let first = PhaseSend {
            is_root: true,
            starts_session: true,
            planned_session_turns: 2,
        };
        assert!(!progress.record_sent(first).unwrap().is_final_request);
        assert!(
            !progress
                .record_sent(PhaseSend::dag_child())
                .unwrap()
                .is_final_request
        );
        assert!(
            progress
                .record_sent(PhaseSend::root_continuation())
                .unwrap()
                .is_final_request
        );
        let snapshot = progress.snapshot();
        assert_eq!(snapshot.requests_sent, 3);
        assert_eq!(snapshot.root_requests_sent, 2);
        assert_eq!(snapshot.final_requests_sent, Some(3));
    }

    #[test]
    fn dag_child_sent_never_refuses_and_moves_only_the_wire_counter() {
        // Python oracle: the counter has no frozen check — a child
        // dispatched while the DAG drains after sending-complete still bumps
        // `_requests_sent`, and the frozen `_final_requests_sent` keeps its
        // snapshot (pinned ai-dynamo/aiperf @ 30e1005d6).
        let progress = PhaseProgress::new(StopConfig {
            expected_num_sessions: Some(1),
            ..StopConfig::default()
        });
        progress
            .record_sent(PhaseSend::single_turn_session())
            .unwrap();
        // The session target froze the sent counts...
        assert!(progress.all_sent());
        assert_eq!(progress.snapshot().final_requests_sent, Some(1));
        // ...but a DAG child dispatched during the drain is still counted.
        let outcome = progress.record_dag_child_sent();
        assert!(!outcome.is_final_request);
        let snapshot = progress.snapshot();
        assert_eq!(snapshot.requests_sent, 2);
        assert_eq!(snapshot.root_requests_sent, 1);
        assert_eq!(snapshot.sent_sessions, 1);
        assert_eq!(snapshot.total_session_turns, 1);
        assert_eq!(snapshot.final_requests_sent, Some(1));
    }

    #[test]
    fn dag_child_sent_marks_sending_complete_at_the_request_cap() {
        // The request-count cap is a global wire cap a child honors: the
        // child increment that crosses it freezes and publishes all-sent.
        let progress = PhaseProgress::new(StopConfig {
            total_expected_requests: Some(2),
            ..StopConfig::default()
        });
        progress
            .record_sent(PhaseSend::single_turn_session())
            .unwrap();
        let outcome = progress.record_dag_child_sent();
        assert!(outcome.is_final_request);
        assert!(progress.all_sent());
        assert_eq!(progress.snapshot().final_requests_sent, Some(2));
    }

    #[test]
    fn a_child_crossing_the_request_cap_re_snapshots_the_frozen_sent_counts() {
        // The session target freezes sending at the root, but the drain's
        // children still count. The child that crosses the wire-request cap is
        // the oracle's `is_final_credit`, whose freeze re-snapshots the sent
        // counts to include it.
        let progress = PhaseProgress::new(StopConfig {
            total_expected_requests: Some(3),
            expected_num_sessions: Some(1),
            expected_duration_ns: None,
        });
        progress
            .record_sent(PhaseSend::single_turn_session())
            .unwrap();
        assert!(progress.all_sent());
        assert_eq!(progress.snapshot().final_requests_sent, Some(1));
        assert!(!progress.record_dag_child_sent().is_final_request);
        assert_eq!(
            progress.snapshot().final_requests_sent,
            Some(1),
            "a child below the cap does not re-freeze"
        );
        let outcome = progress.record_dag_child_sent();
        assert!(outcome.is_final_request);
        let snapshot = progress.snapshot();
        assert_eq!(snapshot.requests_sent, 3);
        assert_eq!(snapshot.final_requests_sent, Some(3));
    }

    #[test]
    fn graph_admission_batch_freezes_only_after_every_child_is_counted() {
        let progress = PhaseProgress::new(StopConfig {
            expected_num_sessions: Some(1),
            ..StopConfig::default()
        });
        let outcomes = progress
            .record_sent_batch(&[
                PhaseSend::single_turn_session(),
                PhaseSend::dag_child(),
                PhaseSend::dag_child(),
            ])
            .unwrap();

        assert_eq!(outcomes.len(), 3);
        assert!(!outcomes[0].is_final_request);
        assert!(!outcomes[1].is_final_request);
        assert!(outcomes[2].is_final_request);
        let snapshot = progress.snapshot();
        assert_eq!(snapshot.requests_sent, 3);
        assert_eq!(snapshot.root_requests_sent, 1);
        assert_eq!(snapshot.sent_sessions, 1);
        assert_eq!(snapshot.final_requests_sent, Some(3));
        assert_eq!(
            progress.record_sent(PhaseSend::dag_child()),
            Err(PhaseProgressError::SentAfterFreeze)
        );
    }

    #[test]
    fn frozen_completion_ignores_late_returns() {
        let progress = PhaseProgress::new(StopConfig::default());
        progress
            .record_sent(PhaseSend::single_turn_session())
            .unwrap();
        progress.mark_sending_complete();
        progress.freeze_completed_counts();
        assert_eq!(
            progress.record_returned(PhaseReturn::default()),
            PhaseReturnOutcome::LateIgnored
        );
        let snapshot = progress.snapshot();
        assert_eq!(snapshot.requests_completed, 0);
        assert_eq!(snapshot.final_requests_completed, Some(0));
    }

    #[test]
    fn finish_branch_work_without_begin_underflows() {
        let progress = PhaseProgress::new(StopConfig::default());
        assert_eq!(
            progress.finish_branch_work(),
            Err(PhaseProgressError::BranchWorkUnderflow)
        );
    }

    fn multi_turn_session(turns: u64) -> PhaseSend {
        PhaseSend {
            is_root: true,
            starts_session: true,
            planned_session_turns: turns,
        }
    }

    fn retirement(planned: u64, issued: u64, end: SessionEnd) -> SessionRetirement<'static> {
        SessionRetirement {
            session_id: "session",
            planned,
            issued,
            end,
        }
    }

    #[test]
    fn retire_turn_zero_refusal_is_a_noop() {
        let progress = PhaseProgress::new(StopConfig::default());
        // A second live session keeps real reservations the refused session's
        // retirement must not touch.
        progress.record_sent(multi_turn_session(2)).unwrap();
        let before = progress.snapshot();
        let outcome = progress
            .retire_session(&retirement(3, 0, SessionEnd::Finished))
            .unwrap();
        assert_eq!(outcome, RetireOutcome::default());
        assert_eq!(progress.snapshot(), before);
    }

    #[test]
    fn retire_full_length_session_is_a_noop() {
        let progress = PhaseProgress::new(StopConfig::default());
        progress.record_sent(multi_turn_session(2)).unwrap();
        progress
            .record_sent(PhaseSend::root_continuation())
            .unwrap();
        let before = progress.snapshot();
        let outcome = progress
            .retire_session(&retirement(2, 2, SessionEnd::Finished))
            .unwrap();
        assert_eq!(outcome, RetireOutcome::default());
        assert_eq!(progress.snapshot(), before);
    }

    #[test]
    fn retire_early_close_releases_reserved_turns_and_counts_the_terminal() {
        let progress = PhaseProgress::new(StopConfig {
            expected_num_sessions: Some(1),
            ..StopConfig::default()
        });
        progress.record_sent(multi_turn_session(3)).unwrap();
        progress
            .record_sent(PhaseSend::root_continuation())
            .unwrap();
        assert!(!progress.all_sent());

        let outcome = progress
            .retire_session(&retirement(3, 2, SessionEnd::Finished))
            .unwrap();
        assert!(outcome.is_sending_complete);
        assert!(progress.all_sent());
        let snapshot = progress.snapshot();
        assert_eq!(snapshot.total_session_turns, 2);
        assert_eq!(snapshot.completed_sessions, 1);
        assert_eq!(snapshot.cancelled_sessions, 0);
        assert_eq!(snapshot.final_sent_sessions, Some(1));
    }

    #[test]
    fn retire_cancelled_session_counts_cancelled() {
        let progress = PhaseProgress::new(StopConfig::default());
        progress.record_sent(multi_turn_session(3)).unwrap();
        let outcome = progress
            .retire_session(&retirement(3, 1, SessionEnd::Cancelled))
            .unwrap();
        assert!(!outcome.is_sending_complete);
        let snapshot = progress.snapshot();
        assert_eq!(snapshot.total_session_turns, 1);
        assert_eq!(snapshot.completed_sessions, 0);
        assert_eq!(snapshot.cancelled_sessions, 1);
    }

    #[test]
    fn retire_aborted_session_counts_cancelled() {
        let progress = PhaseProgress::new(StopConfig::default());
        progress.record_sent(multi_turn_session(2)).unwrap();
        progress
            .retire_session(&retirement(2, 1, SessionEnd::Aborted))
            .unwrap();
        assert_eq!(progress.snapshot().cancelled_sessions, 1);
    }

    #[test]
    fn retire_more_than_reserved_underflows() {
        let progress = PhaseProgress::new(StopConfig::default());
        progress.record_sent(multi_turn_session(2)).unwrap();
        assert_eq!(
            progress.retire_session(&retirement(4, 1, SessionEnd::Finished)),
            Err(RetireError::Underflow {
                planned: 4,
                issued: 1,
                remaining: 2,
            })
        );
        assert_eq!(
            progress.retire_session(&retirement(1, 2, SessionEnd::Finished)),
            Err(RetireError::Underflow {
                planned: 1,
                issued: 2,
                remaining: 2,
            })
        );
        assert_eq!(progress.snapshot().total_session_turns, 2);
    }

    #[test]
    fn retire_after_completion_freeze_is_an_error() {
        let progress = PhaseProgress::new(StopConfig::default());
        progress.record_sent(multi_turn_session(2)).unwrap();
        progress.mark_sending_complete();
        progress.freeze_completed_counts();
        assert_eq!(
            progress.retire_session(&retirement(2, 1, SessionEnd::Cancelled)),
            Err(RetireError::AfterCompletion)
        );
        assert_eq!(progress.snapshot().total_session_turns, 2);
    }

    #[test]
    fn retire_releases_the_request_count_reservation() {
        // Retirement releases the unsent root-plan tail used by agent-scoped
        // request-count admission. This test checks counter release and bound
        // completion; scheduled-runtime integration checks admission reopening.
        let progress = PhaseProgress::new(StopConfig {
            total_expected_requests: Some(3),
            ..StopConfig::default()
        });
        progress.record_sent(multi_turn_session(4)).unwrap();
        progress
            .record_sent(PhaseSend::root_continuation())
            .unwrap();
        assert!(!progress.all_sent());
        let outcome = progress
            .retire_session(&retirement(4, 2, SessionEnd::Finished))
            .unwrap();
        assert!(!outcome.is_sending_complete);
        assert!(!progress.all_sent());
        assert!(progress.record_sent(multi_turn_session(2)).is_ok());
        assert!(progress.all_sent());
    }

    #[test]
    fn live_mirror_tracks_every_counter_mutation() {
        let live = Arc::new(PhaseLiveCounters::default());
        let progress = PhaseProgress::with_live_mirror(StopConfig::default(), Some(live.clone()));
        progress
            .record_sent(PhaseSend::single_turn_session())
            .unwrap();
        progress
            .record_sent(PhaseSend::single_turn_session())
            .unwrap();
        assert_eq!(live.load_issued().0, 2);
        progress.record_returned(PhaseReturn {
            completes_session: true,
            cancelled: false,
            errored: true,
            releases_prefill: false,
        });
        let snapshot = PhaseLiveCountersSnapshot::read_consistent([live.as_ref()])[0];
        assert_eq!(snapshot.requests_sent, 2);
        assert_eq!(snapshot.requests_completed, 1);
        assert_eq!(snapshot.request_errors, 1);
        assert_eq!(snapshot.in_flight_requests(), 1);
        assert_eq!(
            snapshot.requests_completed,
            progress.snapshot().requests_completed
        );
    }
}
