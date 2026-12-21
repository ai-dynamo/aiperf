// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-plane session lifecycle on the scheduled runtime.
//!
//! A session opened with [`ScheduledRuntime::open_session`] issues its turns
//! through [`ScheduledRuntime::issue_turn_and_wait`], which awaits settlement:
//! the caller never drops the future voluntarily, so the request, the record
//! and the session state settle together. The session retires exactly once, on
//! whichever side is last — an explicit [`SessionGuard::close`], the
//! settlement of the last in-flight turn, or the drop of the last
//! `InFlightTurn` when a grace-escalation `cancel_all` aborts its dispatch
//! task — and retirement reaches every owner of per-session state (the
//! runtime's session maps, the issuer's credit counter, the transport through
//! `TurnDispatcher::close_session`, and the phase through
//! [`TurnLifecycleObserver::on_session_retired`]).
//!
//! [`TurnLifecycleObserver::on_session_retired`]: crate::scheduling::scheduled::TurnLifecycleObserver::on_session_retired
//!
//! The module is deliberately generic: the request plane does not know
//! whether its caller is an agent runner or another session-bearing workload.

use std::cell::Cell;
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::num::NonZeroU32;
use std::rc::{Rc, Weak};

use crate::timing::phase::{RetireError, RetireOutcome, SessionEnd};
use aiperf_core::model::exchange::credit::TurnIssueRefusal;
use tokio::sync::Notify;

use crate::scheduling::scheduled::ScheduledRuntime;

/// Why an awaitable turn issue did not settle. Only
/// [`ScheduledRuntime::issue_turn_and_wait`] returns it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnWaitError {
    /// Issuance policy refused the turn before dispatch; nothing was issued.
    /// The variant is the refusing authority (`issue_turn`'s `false`, named).
    Refused(TurnIssueRefusal),
    /// The dispatch task's completion sender was dropped and the scheduler's
    /// abort epoch moved since issue: the grace-escalation `cancel_all`
    /// aborted the dispatch task. Decided by the epoch comparison, not by
    /// which task the scheduler polled first.
    Aborted,
    /// Request-plane settlement integrity could not be confirmed: the sender
    /// was dropped without an abort, or an unissued reservation rollback failed.
    /// Neither case is a normal teardown or a provider failure.
    SettlementLost,
}

impl Display for TurnWaitError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(refusal) => write!(formatter, "turn issue refused: {refusal}"),
            Self::Aborted => {
                write!(
                    formatter,
                    "turn settlement aborted by the scheduler's cancel_all"
                )
            }
            Self::SettlementLost => {
                write!(
                    formatter,
                    "turn settlement integrity lost: completion or reservation could not be confirmed"
                )
            }
        }
    }
}

impl Error for TurnWaitError {}

/// The DAG lineage of a delegated child session, stamped onto every turn the
/// session issues.
///
/// A session opened with [`ScheduledRuntime::open_child_session`] is a DAG
/// child of an open parent session: its turns carry
/// `TurnAccounting::DagChild` (the child inherits the parent's session slot,
/// so issuance bumps the wire-request counter only and its final turn closes
/// no session, oracle `30e1005d6`) and these lineage fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionLineage {
    /// The parent session's id (its turns' `x_correlation_id`).
    pub parent_correlation_id: String,
    /// The delegation root's session id.
    pub root_correlation_id: String,
    /// The child's delegation depth (one past its parent's; the root is 0).
    pub agent_depth: u32,
}

/// Failure to claim an owner session before any guard or cleanup is created.
#[derive(Debug, thiserror::Error)]
pub enum SessionIdentityError {
    /// A second producer claimed an identity already present in this run.
    #[error(transparent)]
    Duplicate(#[from] aiperf_core::dispatch::identity::DuplicateCoordinate),
    /// A session or attempt counter cannot advance without wrapping.
    #[error("session identity counter exhausted")]
    CounterOverflow,
    /// A manually constructed session was used without an issuer-owned binding.
    #[error("session {0} has no issuer-owned identity binding")]
    Unconfigured(String),
}

#[derive(Clone, Debug)]
pub(crate) struct OwnerSessionIdentity {
    pub template: String,
    pub generation: u64,
    pub occurrence: u64,
}

/// Shared state of one opened session and its issuer-owned identity binding.
/// Guard and in-flight leases retain it through retirement.
pub struct SessionState {
    pub(crate) identity: std::cell::RefCell<Option<OwnerSessionIdentity>>,
    pub(crate) identity_attempt: Cell<u64>,
    /// Runtime session id (the `x_correlation_id` every issued turn carries).
    pub id: String,
    /// Turns the session plans to issue.
    pub planned: Cell<NonZeroU32>,
    /// `Some` for a delegated child session (DAG-child accounting and
    /// lineage); `None` for a root session.
    pub lineage: Option<SessionLineage>,
    /// Turns the issuer accepted (the lifecycle observer's `on_issue`
    /// returned true). Read by retirement as `issued`.
    pub issued: Cell<u32>,
    /// Root owner acquired before agent issuance, released at guard retirement.
    pub has_owner_lease: Cell<bool>,
    /// Issued turns whose dispatch task still holds its [`InFlightTurn`].
    pub in_flight: Cell<u32>,
    /// Retirement latch: retirement runs exactly once.
    pub retired: Cell<bool>,
    /// The end the guard's close (or its drop backstop) recorded; the last
    /// side to finish retires with it.
    pub end: Cell<Option<SessionEnd>>,
    /// The scheduler's abort epoch at open, for backstop log severity.
    pub open_abort_epoch: u64,
    /// The retirement's result, stored so a close awaiting an in-flight tail
    /// returns the retirement's own outcome, not a synthesized one.
    pub retire_result: Cell<Option<Result<RetireOutcome, RetireError>>>,
    /// Fired when retirement completes.
    pub retired_notify: Notify,
}

impl SessionState {
    /// A root session's state.
    pub fn new(id: String, planned: NonZeroU32, open_abort_epoch: u64) -> Rc<Self> {
        Self::with_lineage(id, planned, None, open_abort_epoch)
    }

    /// A session's state with its lineage (`Some` for a delegated child).
    pub fn with_lineage(
        id: String,
        planned: NonZeroU32,
        lineage: Option<SessionLineage>,
        open_abort_epoch: u64,
    ) -> Rc<Self> {
        Rc::new(Self {
            identity: std::cell::RefCell::new(None),
            identity_attempt: Cell::new(0),
            id,
            planned: Cell::new(planned),
            lineage,
            issued: Cell::new(0),
            has_owner_lease: Cell::new(false),
            in_flight: Cell::new(0),
            retired: Cell::new(false),
            end: Cell::new(None),
            open_abort_epoch,
            retire_result: Cell::new(None),
            retired_notify: Notify::new(),
        })
    }
}

/// Retire the session exactly once, storing the result and waking a waiting
/// close. A retirement fault is counted in the run's `session_retire_errors`
/// and logged; on the drop/backstop paths that counter is the only signal,
/// while a close-path fault is also returned to `SessionGuard::close`'s
/// caller.
pub fn retire_on_last_side(
    runtime: &Weak<ScheduledRuntime>,
    state: &Rc<SessionState>,
    end: SessionEnd,
) {
    if state.retired.replace(true) {
        return;
    }
    let result = match runtime.upgrade() {
        Some(runtime) => {
            let result = runtime.retire_session_state(state, end);
            if let Err(error) = &result {
                runtime.record_session_retire_error(*error);
            }
            result
        }
        None => {
            // The runtime is gone, so its counters and observer are too:
            // nothing remains to retire. Reachable only when a guard or an
            // in-flight lease outlives its runtime.
            tracing::debug!(
                session = %state.id,
                "session retired after its runtime dropped"
            );
            Ok(RetireOutcome::default())
        }
    };
    state.retire_result.set(Some(result));
    state.retired_notify.notify_waiters();
}

/// A session opened on the scheduled runtime.
///
/// Dropping the guard without [`close`](Self::close) is the retirement
/// backstop: it records [`SessionEnd::Aborted`] and retires on the same
/// last-side rule, logging at `debug!` when the scheduler's abort epoch moved
/// since open (grace escalation, the expected path) and at `warn!` otherwise
/// (an unwind).
pub struct SessionGuard {
    pub runtime: Weak<ScheduledRuntime>,
    pub state: Rc<SessionState>,
}

impl SessionGuard {
    /// The runtime session id (the `x_correlation_id` every issued turn
    /// carries).
    pub fn id(&self) -> &str {
        &self.state.id
    }

    /// Turns this session plans to issue.
    pub fn planned(&self) -> NonZeroU32 {
        self.state.planned.get()
    }

    /// Turns issued so far (accepted by the lifecycle observer).
    pub fn issued(&self) -> u32 {
        self.state.issued.get()
    }

    /// Close the session with `end` and retire it.
    ///
    /// `issue_turn_and_wait` always awaits settlement, so at close nothing is
    /// in flight and retirement runs inline. If a turn is still in flight (an
    /// abort raced the close), retirement runs on the last `InFlightTurn`
    /// drop and close awaits it.
    #[expect(
        clippy::expect_used,
        reason = "invariant: a retired session stores its retirement result before signalling"
    )]
    pub async fn close(self, end: SessionEnd) -> Result<RetireOutcome, RetireError> {
        self.state.end.set(Some(end));
        if self.state.in_flight.get() == 0 {
            retire_on_last_side(&self.runtime, &self.state, end);
        }
        // Await the in-flight tail's retirement, if any. The Notified is
        // enabled before the flag check so a retirement landing between the
        // check and the park cannot be missed.
        let notified = self.state.retired_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if !self.state.retired.get() {
            notified.await;
        }
        self.state
            .retire_result
            .get()
            .expect("a retired session stored its retirement result")
    }
}

impl Drop for SessionGuard {
    fn drop(&mut self) {
        if self.state.retired.get() || self.state.end.get().is_some() {
            return;
        }
        let abort_epoch_moved = self.runtime.upgrade().is_some_and(|runtime| {
            runtime.scheduler().abort_epoch() != self.state.open_abort_epoch
        });
        if abort_epoch_moved {
            tracing::debug!(
                session = %self.state.id,
                "session guard dropped by grace escalation; recording Aborted"
            );
        } else {
            tracing::warn!(
                session = %self.state.id,
                "session guard dropped without close; recording Aborted"
            );
        }
        self.state.end.set(Some(SessionEnd::Aborted));
        if self.state.in_flight.get() == 0 {
            retire_on_last_side(&self.runtime, &self.state, SessionEnd::Aborted);
        }
    }
}

/// One issued turn's in-flight lease on its session. The lease lives in the
/// turn's dispatch task (inside its completion callback), so the drop runs
/// inside the dispatch task's own poll — including when a grace-escalation
/// `cancel_all` aborts that task, where this drop is what retires the session.
pub struct InFlightTurn {
    runtime: Weak<ScheduledRuntime>,
    state: Rc<SessionState>,
}

impl InFlightTurn {
    pub fn new(runtime: &Rc<ScheduledRuntime>, state: &Rc<SessionState>) -> Self {
        state.in_flight.set(state.in_flight.get() + 1);
        Self {
            runtime: Rc::downgrade(runtime),
            state: state.clone(),
        }
    }
}

impl Drop for InFlightTurn {
    fn drop(&mut self) {
        let remaining = self.state.in_flight.get().saturating_sub(1);
        self.state.in_flight.set(remaining);
        if remaining == 0
            && !self.state.retired.get()
            && let Some(end) = self.state.end.get()
        {
            retire_on_last_side(&self.runtime, &self.state, end);
        }
    }
}
