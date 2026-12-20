// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure controller authority transitions; Lease loss pauses, never proves death.

use crate::kube::deployment::contracts::deployment::EvalBootstrap;

/// Exact live control identity required before an engine may act or write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthorityIdentity {
    /// Exact AIPerfEval UID.
    pub eval_uid: String,
    /// Accepted immutable semantic spec.
    pub spec_sha256: String,
    /// Immutable administrator allocation identity.
    pub slot_sha256: String,
    /// Operator-owned writer epoch.
    pub writer_epoch: u64,
    /// Exact role Pod UID, also bound into the Lease holder.
    pub pod_uid: String,
    /// Accepted explicit resume request, separate from writer epochs.
    pub resume_epoch: u64,
}

impl AuthorityIdentity {
    /// Constructs the expected binding from a validated bootstrap and downward Pod identity.
    pub fn from_bootstrap(
        bootstrap: &EvalBootstrap,
        pod_uid: String,
    ) -> Result<Self, AuthorityError> {
        bootstrap.validate().map_err(|_| AuthorityError::Binding)?;
        if !crate::kube::deployment::contracts::is_uid(&pod_uid) {
            return Err(AuthorityError::Binding);
        }
        Ok(Self {
            eval_uid: bootstrap.eval.uid.clone(),
            spec_sha256: bootstrap.spec_sha256.clone(),
            slot_sha256: bootstrap.spec.runtime.slot.sha256.clone(),
            writer_epoch: bootstrap.writer_epoch,
            pod_uid,
            resume_epoch: bootstrap.resume_epoch,
        })
    }
}

/// A renewal plus complete live CR/slot/claim revalidation, on the supervisor's clock.
#[derive(Clone, Debug)]
pub struct AuthorityObservation {
    /// Exact live identity; mismatch permanently revokes this process incarnation.
    pub identity: AuthorityIdentity,
    /// Last locally safe monotonic instant from a confirmed renewal response.
    /// Every API call is bounded; a timeout is Unavailable, never extrapolated
    /// authority from an attempted renewal. Bound this by the request-start
    /// safety horizon too, so response latency cannot extend a server Lease.
    pub valid_until_ns: i64,
    /// Validated sticky cancellation request.
    pub cancel: bool,
    /// Validated CR deletion request; it drains rather than directly deleting role Pods.
    pub deleting: bool,
}

/// Observed local engine process state, not a claim about remote task Pods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineState {
    /// No execution process has been created.
    NotStarted,
    /// The engine can schedule effects.
    Running,
    /// Stop was requested but kernel stop acknowledgement has not been observed.
    StopRequested,
    /// The exact local engine has been observed stopped by the kernel.
    Stopped,
    /// Exact engine exit was observed and retained.
    Exited,
}

/// Frozen conservative allowance interval for one proposed engine continuation.
/// A failed persistence gate must retry these exact values, not credit its wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PauseInterval {
    /// Per-incarnation sequence; never wraps or silently reuses a receipt name.
    pub sequence: u64,
    /// Real monotonic kernel-stop observation; never serialized as UTC.
    pub stopped_at_ns: i64,
    /// Lower-bound stopped duration ending at the first resume proposal.
    pub excluded_ns: i64,
}

/// Ordered local actions; none attests WriterFenced or ResourcesReleased.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineAction {
    /// Start only after confirmed renewal and full identity validation.
    Start,
    /// Request whole-engine stop, including every worker thread.
    Pause,
    /// Resume after stop acknowledgement and renewed same-holder authority.
    Resume {
        /// Observed stopped interval excluded from native phase allowances only.
        /// A conservative lower bound: time before stop acknowledgement is not
        /// excluded, even when the kernel stopped the child one poll earlier.
        excluded_pause_ns: i64,
    },
    /// Deliver cooperative cancellation under current writer authority.
    Cancel,
    /// No engine ever started; the deployment's no-execution path must establish release.
    CancelBeforeStart,
    /// Permanently revoke local effects, kill and reap; never resume to drain under a new owner.
    Kill,
}

/// Content-free control failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AuthorityError {
    /// Bootstrap or live identity was invalid.
    #[error("invalid detached eval authority binding")]
    Binding,
    /// An authenticated observation proves that this writer no longer owns authority.
    #[error("detached eval authority was revoked")]
    Revoked,
    /// No timely confirmed renewal is available; keep custody and pause effects.
    #[error("detached eval authority is temporarily unavailable")]
    Unavailable,
    /// The injected monotonic clock regressed.
    #[error("detached eval authority clock regressed")]
    Clock,
}

/// Deterministic same-writer authority policy for the controller supervisor.
pub struct AuthorityGuard {
    expected: AuthorityIdentity,
    last_now_ns: Option<i64>,
    stopped_at_ns: Option<i64>,
    pending_resume: Option<PauseInterval>,
    next_sequence: Option<u64>,
    is_revoked: bool,
    is_cancel_delivered: bool,
    is_cancelled_before_start: bool,
}

impl AuthorityGuard {
    /// Starts without effect authority. A valid observation is required to create an engine.
    pub fn new(expected: AuthorityIdentity) -> Self {
        Self {
            expected,
            last_now_ns: None,
            stopped_at_ns: None,
            pending_resume: None,
            next_sequence: Some(1),
            is_revoked: false,
            is_cancel_delivered: false,
            is_cancelled_before_start: false,
        }
    }

    /// Exact pending interval, retained across unavailable or ambiguous resume gates.
    pub fn pending_resume(&self) -> Option<PauseInterval> {
        self.pending_resume
    }

    /// Commit only after publishing the allowance offset and continuing the engine.
    /// A proposal alone never consumes the interval or its sequence.
    pub fn acknowledge_resume(&mut self, interval: PauseInterval) -> Result<(), AuthorityError> {
        if self.pending_resume != Some(interval) {
            return Err(AuthorityError::Binding);
        }
        self.pending_resume = None;
        self.stopped_at_ns = None;
        self.next_sequence = interval.sequence.checked_add(1);
        Ok(())
    }

    /// Reconciles one bounded control observation with the exact observed local process state.
    pub fn reconcile(
        &mut self,
        now_ns: i64,
        state: EngineState,
        observation: Result<AuthorityObservation, AuthorityError>,
    ) -> Vec<EngineAction> {
        if self.last_now_ns.is_some_and(|previous| now_ns < previous) {
            self.is_revoked = true;
        }
        self.last_now_ns = Some(now_ns);
        if state == EngineState::Exited || self.is_cancelled_before_start {
            return Vec::new();
        }
        if state == EngineState::Stopped && self.stopped_at_ns.is_none() {
            self.stopped_at_ns = Some(now_ns);
        }
        let observation = match observation {
            Ok(observed) if observed.identity != self.expected => {
                self.is_revoked = true;
                None
            }
            Err(AuthorityError::Binding | AuthorityError::Revoked | AuthorityError::Clock) => {
                self.is_revoked = true;
                None
            }
            Ok(observed) if now_ns < observed.valid_until_ns => Some(observed),
            Ok(_) | Err(AuthorityError::Unavailable) => None,
        };
        if self.is_revoked {
            return vec![EngineAction::Kill];
        }
        let Some(observed) = observation else {
            return if state == EngineState::Running {
                vec![EngineAction::Pause]
            } else {
                Vec::new()
            };
        };
        if state == EngineState::NotStarted {
            if observed.cancel || observed.deleting {
                self.is_cancelled_before_start = true;
                return vec![EngineAction::CancelBeforeStart];
            }
            return vec![EngineAction::Start];
        }
        if state == EngineState::StopRequested {
            // SIGSTOP success is not stop acknowledgement. Never SIGCONT a process
            // that might only receive the old stop after the new continue signal.
            return Vec::new();
        }
        if state == EngineState::Stopped {
            if self.pending_resume.is_none() {
                let Some(sequence) = self.next_sequence else {
                    self.is_revoked = true;
                    return vec![EngineAction::Kill];
                };
                let stopped_at_ns = self.stopped_at_ns.unwrap_or(now_ns);
                self.pending_resume = Some(PauseInterval {
                    sequence,
                    stopped_at_ns,
                    excluded_ns: now_ns.saturating_sub(stopped_at_ns),
                });
            }
            return vec![EngineAction::Resume {
                excluded_pause_ns: self
                    .pending_resume
                    .map_or(0, |interval| interval.excluded_ns),
            }];
        }
        // A stopped engine may fail its awaited resume gate. Do not mark cancel
        // delivered in the same action batch: only a freshly authorized running
        // observation can deliver it and start its operational drain allowance.
        if (observed.cancel || observed.deleting) && !self.is_cancel_delivered {
            self.is_cancel_delivered = true;
            return vec![EngineAction::Cancel];
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> AuthorityIdentity {
        AuthorityIdentity {
            eval_uid: "eval-uid".into(),
            spec_sha256: "a".repeat(64),
            slot_sha256: "b".repeat(64),
            writer_epoch: 1,
            pod_uid: "controller-uid".into(),
            resume_epoch: 0,
        }
    }

    fn live(until: i64) -> Result<AuthorityObservation, AuthorityError> {
        Ok(AuthorityObservation {
            identity: identity(),
            valid_until_ns: until,
            cancel: false,
            deleting: false,
        })
    }

    #[test]
    fn no_engine_starts_without_confirmed_current_authority() {
        let mut guard = AuthorityGuard::new(identity());
        assert!(
            guard
                .reconcile(0, EngineState::NotStarted, Err(AuthorityError::Unavailable))
                .is_empty()
        );
        assert!(
            guard
                .reconcile(1, EngineState::NotStarted, live(1))
                .is_empty()
        );
        assert_eq!(
            guard.reconcile(2, EngineState::NotStarted, live(100)),
            [EngineAction::Start]
        );
    }

    #[test]
    fn outage_pauses_whole_engine_and_resumes_only_after_acknowledgement() {
        let mut guard = AuthorityGuard::new(identity());
        assert_eq!(
            guard.reconcile(10, EngineState::Running, Err(AuthorityError::Unavailable)),
            [EngineAction::Pause]
        );
        assert!(
            guard
                .reconcile(11, EngineState::StopRequested, live(100))
                .is_empty()
        );
        assert!(
            guard
                .reconcile(12, EngineState::Stopped, Err(AuthorityError::Unavailable))
                .is_empty()
        );
        assert_eq!(
            guard.reconcile(50, EngineState::Stopped, live(100)),
            [EngineAction::Resume {
                excluded_pause_ns: 38
            }]
        );
        assert!(
            guard
                .reconcile(51, EngineState::Running, live(100))
                .is_empty()
        );
    }

    #[test]
    fn identity_or_epoch_mismatch_never_resumes_a_paused_writer() {
        for alter in [0, 1, 2, 3, 4, 5] {
            let mut guard = AuthorityGuard::new(identity());
            guard.reconcile(0, EngineState::Stopped, Err(AuthorityError::Unavailable));
            let mut observed = live(100).unwrap();
            match alter {
                0 => observed.identity.eval_uid = "other".into(),
                1 => observed.identity.spec_sha256 = "c".repeat(64),
                2 => observed.identity.slot_sha256 = "d".repeat(64),
                3 => observed.identity.writer_epoch += 1,
                4 => observed.identity.pod_uid = "replacement-pod".into(),
                _ => observed.identity.resume_epoch += 1,
            }
            assert_eq!(
                guard.reconcile(1, EngineState::Stopped, Ok(observed)),
                [EngineAction::Kill]
            );
            assert_eq!(
                guard.reconcile(2, EngineState::Stopped, live(100)),
                [EngineAction::Kill]
            );
        }
    }

    #[test]
    fn cancellation_is_delivered_once_and_only_after_authorized_resume() {
        let mut guard = AuthorityGuard::new(identity());
        guard.reconcile(0, EngineState::Stopped, Err(AuthorityError::Unavailable));
        let mut observed = live(100).unwrap();
        observed.cancel = true;
        assert_eq!(
            guard.reconcile(10, EngineState::Stopped, Ok(observed.clone())),
            [EngineAction::Resume {
                excluded_pause_ns: 10
            }]
        );
        let interval = guard.pending_resume().unwrap();
        // A failed gate does not consume the interval or cancellation request.
        assert_eq!(
            guard.reconcile(20, EngineState::Stopped, Ok(observed.clone())),
            [EngineAction::Resume {
                excluded_pause_ns: 10
            }]
        );
        assert_eq!(guard.pending_resume(), Some(interval));
        guard.acknowledge_resume(interval).unwrap();
        assert_eq!(
            guard.reconcile(21, EngineState::Running, Ok(observed.clone())),
            [EngineAction::Cancel]
        );
        assert!(
            guard
                .reconcile(22, EngineState::Running, Ok(observed))
                .is_empty()
        );
    }

    #[test]
    fn resume_proposal_keeps_one_interval_until_actual_continuation() {
        let mut guard = AuthorityGuard::new(identity());
        guard.reconcile(10, EngineState::Stopped, Err(AuthorityError::Unavailable));
        guard.reconcile(20, EngineState::Stopped, live(100));
        let first = guard.pending_resume().unwrap();
        assert_eq!(
            first,
            PauseInterval {
                sequence: 1,
                stopped_at_ns: 10,
                excluded_ns: 10
            }
        );
        guard.reconcile(30, EngineState::Stopped, Err(AuthorityError::Unavailable));
        guard.reconcile(40, EngineState::Stopped, live(100));
        assert_eq!(guard.pending_resume(), Some(first));
        guard.acknowledge_resume(first).unwrap();
        assert!(guard.acknowledge_resume(first).is_err());
        guard.reconcile(50, EngineState::Stopped, Err(AuthorityError::Unavailable));
        guard.reconcile(60, EngineState::Stopped, live(100));
        assert_eq!(
            guard.pending_resume(),
            Some(PauseInterval {
                sequence: 2,
                stopped_at_ns: 50,
                excluded_ns: 10,
            })
        );
    }

    #[test]
    fn final_sequence_is_usable_but_a_later_interval_cannot_wrap() {
        let mut guard = AuthorityGuard::new(identity());
        guard.next_sequence = Some(u64::MAX);
        guard.reconcile(10, EngineState::Stopped, live(100));
        let final_interval = guard.pending_resume().unwrap();
        assert_eq!(final_interval.sequence, u64::MAX);
        guard.acknowledge_resume(final_interval).unwrap();
        assert_eq!(
            guard.reconcile(20, EngineState::Stopped, live(100)),
            [EngineAction::Kill]
        );
    }

    #[test]
    fn cancelled_before_start_never_launches_or_fabricates_a_task_result() {
        let mut guard = AuthorityGuard::new(identity());
        let mut observed = live(100).unwrap();
        observed.deleting = true;
        assert_eq!(
            guard.reconcile(1, EngineState::NotStarted, Ok(observed)),
            [EngineAction::CancelBeforeStart]
        );
        assert!(
            guard
                .reconcile(2, EngineState::NotStarted, live(100))
                .is_empty()
        );
    }

    #[test]
    fn expired_observation_is_a_pause_not_fencing_or_an_exit() {
        let mut guard = AuthorityGuard::new(identity());
        assert_eq!(
            guard.reconcile(100, EngineState::Running, live(100)),
            [EngineAction::Pause]
        );
        assert!(
            guard
                .reconcile(101, EngineState::Stopped, live(100))
                .is_empty()
        );
        assert_eq!(
            guard.reconcile(102, EngineState::Stopped, live(200)),
            [EngineAction::Resume {
                excluded_pause_ns: 1
            }]
        );
    }
}
