// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transition-validated phase lifecycle over an injected clock.
//!
//! Every timestamp and deadline comes from the same
//! [`Clock`](aiperf_core::clock::Clock).

use std::error::Error;
use std::fmt::{Display, Formatter};
use std::rc::Rc;

use aiperf_core::clock::Clock;
use serde::{Deserialize, Serialize};

use super::{GracePeriod, PhaseConfig};

/// Validated phase lifecycle state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseState {
    /// The phase has not started.
    #[default]
    Created,
    /// Issuance and progress reporting have started.
    Started,
    /// No additional requests may be issued.
    SendingComplete,
    /// Return handling and finalization are complete.
    Complete,
}

/// Why a phase reached [`PhaseState::Complete`].
///
/// Distinct reasons prevent reports from mislabeling user cancellation as a
/// grace timeout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseCompletionReason {
    /// Every issued request returned within the configured window.
    Completed,
    /// The return grace deadline elapsed, then cancellation drained cleanly.
    GraceTimeout,
    /// An external cancellation stopped the phase.
    Cancelled,
    /// Cancellation drain also timed out and cleanup forced completion.
    ForceCompleted,
    /// Execution failed and local lifecycle finalization ran.
    Failed,
}

/// Read-only lifecycle snapshot passed into stats construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseLifecycleSnapshot {
    /// Current validated state.
    pub state: PhaseState,
    /// Clock timestamp at phase start.
    pub started_at_ns: Option<i64>,
    /// Clock timestamp when issuance closed.
    pub sending_complete_at_ns: Option<i64>,
    /// Clock timestamp when return handling completed.
    pub complete_at_ns: Option<i64>,
    /// Sending ended because its duration deadline elapsed.
    pub timeout_triggered: bool,
    /// The grace deadline elapsed before all requests returned.
    pub grace_period_timeout_triggered: bool,
    /// The bounded cancellation-drain deadline elapsed.
    pub cancel_drain_timeout_triggered: bool,
    /// The stuck-request backstop forced completion.
    pub forced_completion: bool,
    /// Cancellation was requested at any lifecycle state.
    pub was_cancelled: bool,
    /// Terminal reason once complete.
    pub completion_reason: Option<PhaseCompletionReason>,
    /// Monotonic count of transitions observed for this phase identity.
    ///
    /// Zero for the first transition (`start`); each subsequent transition
    /// increases it by one. Mirrors `PhaseStateV2.revision` on the wire.
    pub revision: u64,
}

/// Explicit CREATED → STARTED → SENDING_COMPLETE → COMPLETE state machine.
pub struct PhaseLifecycle {
    clock: Rc<dyn Clock>,
    expected_duration_ns: Option<i64>,
    grace_period: GracePeriod,
    snapshot: PhaseLifecycleSnapshot,
    /// Revision to assign to the next successful transition.
    next_revision: u64,
}

/// Seconds left of a phase deadline after `elapsed_ns`, in the oracle's float
/// arithmetic (`time_left_in_seconds`):
/// `duration_sec + grace_sec - elapsed_ns / 1e9`, floored at zero, so a
/// logged deadline spells the oracle's `repr` digits. `None` under an
/// unbounded grace period when the grace is included.
pub fn oracle_seconds_left(
    expected_duration_ns: i64,
    grace_period: GracePeriod,
    include_grace_period: bool,
    elapsed_ns: i64,
) -> Option<f64> {
    const NANOS_PER_SECOND: f64 = 1_000_000_000.0;
    let grace = if include_grace_period {
        match grace_period {
            GracePeriod::Disabled => 0,
            GracePeriod::Finite(grace) => grace,
            GracePeriod::Infinite => return None,
        }
    } else {
        0
    };
    Some(
        (expected_duration_ns as f64 / NANOS_PER_SECOND + grace as f64 / NANOS_PER_SECOND
            - elapsed_ns as f64 / NANOS_PER_SECOND)
            .max(0.0),
    )
}

impl PhaseLifecycle {
    pub fn new(clock: Rc<dyn Clock>, config: &PhaseConfig) -> Self {
        Self {
            clock,
            expected_duration_ns: config.stop.expected_duration_ns,
            grace_period: config.grace_period,
            snapshot: PhaseLifecycleSnapshot {
                state: PhaseState::Created,
                started_at_ns: None,
                sending_complete_at_ns: None,
                complete_at_ns: None,
                timeout_triggered: false,
                grace_period_timeout_triggered: false,
                cancel_drain_timeout_triggered: false,
                forced_completion: false,
                was_cancelled: false,
                completion_reason: None,
                revision: 0,
            },
            next_revision: 0,
        }
    }

    /// Assign the next revision to the snapshot, post-incrementing the
    /// counter so the emitted observation carries the pre-increment value.
    fn advance_revision(&mut self) {
        self.snapshot.revision = self.next_revision;
        self.next_revision += 1;
    }

    /// Transition CREATED → STARTED and stamp the injected clock.
    pub fn start(&mut self) -> Result<(), PhaseLifecycleError> {
        if self.snapshot.state != PhaseState::Created {
            return Err(PhaseLifecycleError::AlreadyStarted(self.snapshot.state));
        }
        self.snapshot.state = PhaseState::Started;
        self.snapshot.started_at_ns = Some(self.clock.now_ns());
        self.advance_revision();
        Ok(())
    }

    /// Transition STARTED → SENDING_COMPLETE.
    pub fn mark_sending_complete(
        &mut self,
        timeout_triggered: bool,
    ) -> Result<(), PhaseLifecycleError> {
        match self.snapshot.state {
            PhaseState::Created => return Err(PhaseLifecycleError::NotStarted),
            PhaseState::SendingComplete | PhaseState::Complete => {
                return Err(PhaseLifecycleError::SendingAlreadyComplete(
                    self.snapshot.state,
                ));
            }
            PhaseState::Started => {}
        }
        self.snapshot.state = PhaseState::SendingComplete;
        self.snapshot.sending_complete_at_ns = Some(self.clock.now_ns());
        self.snapshot.timeout_triggered |= timeout_triggered;
        self.advance_revision();
        Ok(())
    }

    /// Transition SENDING_COMPLETE → COMPLETE with an unambiguous reason.
    pub fn mark_complete(
        &mut self,
        reason: PhaseCompletionReason,
    ) -> Result<(), PhaseLifecycleError> {
        if self.snapshot.state != PhaseState::SendingComplete {
            return match self.snapshot.state {
                PhaseState::Complete => Err(PhaseLifecycleError::AlreadyComplete),
                state => Err(PhaseLifecycleError::SendingNotComplete(state)),
            };
        }
        self.snapshot.state = PhaseState::Complete;
        self.snapshot.complete_at_ns = Some(self.clock.now_ns());
        self.snapshot.grace_period_timeout_triggered |=
            reason == PhaseCompletionReason::GraceTimeout;
        self.snapshot.forced_completion |= reason == PhaseCompletionReason::ForceCompleted;
        self.snapshot.completion_reason = Some(reason);
        self.advance_revision();
        Ok(())
    }

    /// Record that the actual return wait elapsed its grace deadline. A later
    /// external cancellation must not erase this observation during cleanup.
    ///
    /// Only the grace flag is set: `timeout_triggered` reports the sending
    /// duration timeout, which count-limited sending never reaches even when
    /// its return wait later expires.
    pub fn mark_grace_deadline_elapsed(&mut self) {
        self.snapshot.grace_period_timeout_triggered = true;
        self.advance_revision();
    }

    /// Does not change lifecycle state.
    pub fn cancel(&mut self) {
        self.snapshot.was_cancelled = true;
    }

    pub fn mark_cancel_drain_timeout(&mut self) {
        self.snapshot.cancel_drain_timeout_triggered = true;
    }

    /// Remaining clock nanoseconds before the sending or return deadline.
    ///
    /// `None` means no deadline: either no phase duration was configured, the
    /// lifecycle has not started, or return handling uses infinite grace.
    pub fn time_left_ns(&self, include_grace_period: bool) -> Option<i64> {
        let duration = self.expected_duration_ns?;
        let started = self.snapshot.started_at_ns?;
        let allowance = if include_grace_period {
            match self.grace_period {
                GracePeriod::Disabled => duration,
                GracePeriod::Finite(grace) => duration.saturating_add(grace),
                GracePeriod::Infinite => return None,
            }
        } else {
            duration
        };
        Some(
            allowance
                .saturating_sub(self.clock.now_ns().saturating_sub(started))
                .max(0),
        )
    }

    /// [`Self::time_left_ns`] in float seconds, computed with the oracle's
    /// arithmetic ([`oracle_seconds_left`]) so a logged deadline spells the
    /// same `repr` digits.
    pub fn time_left_seconds(&self, include_grace_period: bool) -> Option<f64> {
        let started = self.snapshot.started_at_ns?;
        oracle_seconds_left(
            self.expected_duration_ns?,
            self.grace_period,
            include_grace_period,
            self.clock.now_ns().saturating_sub(started),
        )
    }

    /// Current immutable lifecycle fields.
    pub fn snapshot(&self) -> PhaseLifecycleSnapshot {
        self.snapshot
    }

    /// True after the STARTED transition.
    pub fn is_started(&self) -> bool {
        self.snapshot.state != PhaseState::Created
    }

    /// True after issuance has closed.
    pub fn is_sending_complete(&self) -> bool {
        matches!(
            self.snapshot.state,
            PhaseState::SendingComplete | PhaseState::Complete
        )
    }

    /// True after terminal finalization.
    pub fn is_complete(&self) -> bool {
        self.snapshot.state == PhaseState::Complete
    }
}

/// Invalid lifecycle transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseLifecycleError {
    /// `start` was called outside CREATED.
    AlreadyStarted(PhaseState),
    /// Sending completion was requested before start.
    NotStarted,
    /// Sending completion was requested more than once.
    SendingAlreadyComplete(PhaseState),
    /// Final completion was requested before sending completion.
    SendingNotComplete(PhaseState),
    /// Final completion was requested more than once.
    AlreadyComplete,
}

impl Display for PhaseLifecycleError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyStarted(state) => {
                write!(f, "phase already started from state {state:?}")
            }
            Self::NotStarted => write!(f, "phase not started; call start first"),
            Self::SendingAlreadyComplete(state) => {
                write!(f, "phase sending already complete in state {state:?}")
            }
            Self::SendingNotComplete(state) => write!(
                f,
                "phase has not completed sending; current state is {state:?}"
            ),
            Self::AlreadyComplete => write!(f, "phase already complete"),
        }
    }
}

impl Error for PhaseLifecycleError {}

#[cfg(test)]
mod tests {
    use aiperf_core::clock::SimClock;

    use super::*;
    use crate::timing::{PhaseKind, StopConfig};

    fn lifecycle(
        duration_ns: Option<i64>,
        grace_period: GracePeriod,
    ) -> (Rc<SimClock>, PhaseLifecycle) {
        let clock = Rc::new(SimClock::new());
        let config = PhaseConfig::new(
            "profiling",
            PhaseKind::Profiling,
            StopConfig {
                expected_duration_ns: duration_ns,
                ..StopConfig::default()
            },
        )
        .with_grace_period(grace_period);
        let clock_dyn: Rc<dyn Clock> = clock.clone();
        (clock, PhaseLifecycle::new(clock_dyn, &config))
    }

    #[test]
    fn full_lifecycle_uses_one_clock_timeline() {
        let (clock, mut lifecycle) = lifecycle(Some(100), GracePeriod::Finite(20));
        lifecycle.start().unwrap();
        clock.advance_to(40);
        lifecycle.mark_sending_complete(false).unwrap();
        clock.advance_to(75);
        lifecycle
            .mark_complete(PhaseCompletionReason::Completed)
            .unwrap();

        let snapshot = lifecycle.snapshot();
        assert_eq!(snapshot.state, PhaseState::Complete);
        assert_eq!(snapshot.started_at_ns, Some(0));
        assert_eq!(snapshot.sending_complete_at_ns, Some(40));
        assert_eq!(snapshot.complete_at_ns, Some(75));
    }

    #[test]
    fn invalid_transition_guards_enforce_lifecycle_ordering() {
        let (_, mut lifecycle) = lifecycle(None, GracePeriod::Disabled);
        assert_eq!(
            lifecycle.mark_sending_complete(false),
            Err(PhaseLifecycleError::NotStarted)
        );
        assert_eq!(
            lifecycle.mark_complete(PhaseCompletionReason::Completed),
            Err(PhaseLifecycleError::SendingNotComplete(PhaseState::Created))
        );
        lifecycle.start().unwrap();
        assert_eq!(
            lifecycle.start(),
            Err(PhaseLifecycleError::AlreadyStarted(PhaseState::Started))
        );
        lifecycle.mark_sending_complete(false).unwrap();
        assert_eq!(
            lifecycle.mark_sending_complete(false),
            Err(PhaseLifecycleError::SendingAlreadyComplete(
                PhaseState::SendingComplete
            ))
        );
        lifecycle
            .mark_complete(PhaseCompletionReason::Completed)
            .unwrap();
        assert_eq!(
            lifecycle.mark_complete(PhaseCompletionReason::Completed),
            Err(PhaseLifecycleError::AlreadyComplete)
        );
    }

    #[test]
    fn cancellation_is_orthogonal_and_reason_is_not_overloaded() {
        let (_, mut lifecycle) = lifecycle(None, GracePeriod::Disabled);
        lifecycle.cancel();
        lifecycle.start().unwrap();
        lifecycle.mark_sending_complete(false).unwrap();
        lifecycle
            .mark_complete(PhaseCompletionReason::Cancelled)
            .unwrap();

        let snapshot = lifecycle.snapshot();
        assert!(snapshot.was_cancelled);
        assert!(!snapshot.grace_period_timeout_triggered);
        assert_eq!(
            snapshot.completion_reason,
            Some(PhaseCompletionReason::Cancelled)
        );
    }

    #[test]
    fn forced_completion_distinguishes_external_cancellation_from_deadline_expiry() {
        let (_, mut external) = lifecycle(Some(100), GracePeriod::Finite(20));
        external.start().unwrap();
        external.mark_sending_complete(false).unwrap();
        external.cancel();
        external
            .mark_complete(PhaseCompletionReason::ForceCompleted)
            .unwrap();
        let external = external.snapshot();
        assert!(external.was_cancelled);
        assert!(external.forced_completion);
        assert!(
            !external.grace_period_timeout_triggered,
            "forcing an external cancellation's drain is not a grace deadline"
        );

        let (_, mut deadline) = lifecycle(Some(100), GracePeriod::Finite(20));
        deadline.start().unwrap();
        deadline.mark_sending_complete(true).unwrap();
        deadline.mark_grace_deadline_elapsed();
        deadline
            .mark_complete(PhaseCompletionReason::ForceCompleted)
            .unwrap();
        let deadline = deadline.snapshot();
        assert!(!deadline.was_cancelled);
        assert!(deadline.timeout_triggered);
        assert!(deadline.forced_completion);
        assert!(
            deadline.grace_period_timeout_triggered,
            "forcing the drain after a real return deadline remains a grace timeout"
        );

        let (_, mut deadline_and_cancel) = lifecycle(Some(100), GracePeriod::Finite(20));
        deadline_and_cancel.start().unwrap();
        deadline_and_cancel.mark_sending_complete(true).unwrap();
        deadline_and_cancel.mark_grace_deadline_elapsed();
        deadline_and_cancel.cancel();
        deadline_and_cancel
            .mark_complete(PhaseCompletionReason::ForceCompleted)
            .unwrap();
        let snapshot = deadline_and_cancel.snapshot();
        assert!(snapshot.timeout_triggered);
        assert!(snapshot.was_cancelled);
        assert!(
            snapshot.grace_period_timeout_triggered,
            "external cancellation during drain must not erase an elapsed return deadline"
        );
    }

    #[test]
    fn duration_stop_then_cancel_before_return_deadline_does_not_invent_grace_expiry() {
        for grace in [GracePeriod::Finite(1_000), GracePeriod::Infinite] {
            let (clock, mut lifecycle) = lifecycle(Some(100), grace);
            lifecycle.start().unwrap();
            clock.advance_to(100);
            lifecycle.mark_sending_complete(true).unwrap();
            clock.advance_to(110);
            lifecycle.cancel();
            clock.advance_to(115);
            assert_eq!(
                lifecycle.time_left_ns(true),
                match grace {
                    GracePeriod::Finite(_) => Some(985),
                    GracePeriod::Infinite => None,
                    GracePeriod::Disabled => panic!("unexpected test case"),
                }
            );
            lifecycle.mark_cancel_drain_timeout();
            lifecycle
                .mark_complete(PhaseCompletionReason::ForceCompleted)
                .unwrap();
            let snapshot = lifecycle.snapshot();
            assert!(snapshot.timeout_triggered);
            assert!(snapshot.was_cancelled);
            assert!(snapshot.cancel_drain_timeout_triggered);
            assert!(snapshot.forced_completion);
            assert!(!snapshot.grace_period_timeout_triggered, "{grace:?}");
            assert_eq!(snapshot.complete_at_ns, Some(115));
        }
    }

    #[test]
    fn return_deadline_after_count_limited_sending_sets_only_the_grace_flag() {
        let (_, mut lifecycle) = lifecycle(Some(100), GracePeriod::Finite(20));
        lifecycle.start().unwrap();
        lifecycle.mark_sending_complete(false).unwrap();
        lifecycle.mark_grace_deadline_elapsed();
        lifecycle
            .mark_complete(PhaseCompletionReason::ForceCompleted)
            .unwrap();
        let snapshot = lifecycle.snapshot();
        assert!(
            !snapshot.timeout_triggered,
            "count-limited sending never hit its duration timeout"
        );
        assert!(snapshot.grace_period_timeout_triggered);
        assert!(snapshot.forced_completion);
    }

    #[test]
    fn time_left_includes_finite_grace_and_clamps_at_zero() {
        let (clock, mut lifecycle) = lifecycle(Some(100), GracePeriod::Finite(25));
        assert_eq!(lifecycle.time_left_ns(false), None);
        lifecycle.start().unwrap();
        assert_eq!(lifecycle.time_left_ns(false), Some(100));
        assert_eq!(lifecycle.time_left_ns(true), Some(125));
        clock.advance_to(80);
        assert_eq!(lifecycle.time_left_ns(false), Some(20));
        assert_eq!(lifecycle.time_left_ns(true), Some(45));
        clock.advance_to(200);
        assert_eq!(lifecycle.time_left_ns(false), Some(0));
        assert_eq!(lifecycle.time_left_ns(true), Some(0));
    }

    #[test]
    fn time_left_seconds_spells_the_oracle_float_arithmetic() {
        // Expected spellings probed from CPython: `repr(3.0 + 0 - 0.000226518)`
        // and `repr(3.0 + 2.0 - 3.002533684)`.
        let (clock, mut lifecycle) =
            lifecycle(Some(3_000_000_000), GracePeriod::Finite(2_000_000_000));
        assert_eq!(lifecycle.time_left_seconds(false), None);
        lifecycle.start().unwrap();
        clock.advance_to(226_518);
        let sending = lifecycle.time_left_seconds(false).unwrap();
        assert_eq!(
            aiperf_core::cpython_compat::repr::float_str(sending),
            "2.999773482"
        );
        clock.advance_to(3_002_533_684);
        let returns = lifecycle.time_left_seconds(true).unwrap();
        assert_eq!(
            aiperf_core::cpython_compat::repr::float_str(returns),
            "1.9974663160000001"
        );
        clock.advance_to(9_000_000_000);
        assert_eq!(lifecycle.time_left_seconds(true), Some(0.0));
        let (_, mut infinite) = lifecycle_with_infinite_grace();
        infinite.start().unwrap();
        assert_eq!(infinite.time_left_seconds(true), None);
    }

    fn lifecycle_with_infinite_grace() -> (Rc<SimClock>, PhaseLifecycle) {
        lifecycle(Some(100), GracePeriod::Infinite)
    }

    #[test]
    fn revision_starts_at_zero_and_increases_per_observation() {
        let (_, mut lifecycle) = lifecycle(None, GracePeriod::Disabled);

        lifecycle.start().unwrap();
        assert_eq!(lifecycle.snapshot().revision, 0);

        lifecycle.mark_sending_complete(false).unwrap();
        assert_eq!(lifecycle.snapshot().revision, 1);

        lifecycle
            .mark_complete(PhaseCompletionReason::Completed)
            .unwrap();
        assert_eq!(lifecycle.snapshot().revision, 2);
    }

    #[test]
    fn missing_duration_and_infinite_warmup_grace_have_no_deadline() {
        let (_, mut no_duration) = lifecycle(None, GracePeriod::Finite(25));
        no_duration.start().unwrap();
        assert_eq!(no_duration.time_left_ns(false), None);
        assert_eq!(no_duration.time_left_ns(true), None);

        let (_, mut infinite) = lifecycle(Some(100), GracePeriod::Infinite);
        infinite.start().unwrap();
        assert_eq!(infinite.time_left_ns(false), Some(100));
        assert_eq!(infinite.time_left_ns(true), None);
    }
}
