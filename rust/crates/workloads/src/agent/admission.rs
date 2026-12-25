// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The trial admission breaker.
//!
//! [`AdmissionBreaker`] gates only the **admission of new trials** (new
//! sessions): the eval suite scheduler awaits [`AdmissionBreaker::admitted`]
//! before a trial's Provision stage, and `aiperf profile`'s agent workload
//! before it takes a session slot. It never refuses a continuation of a live
//! trial — it is not an issuance gate, and it holds no reference to one —
//! so live trials always finish.
//!
//! After `failure_threshold` infrastructure failures inside `window_ns` on the
//! injected clock, the breaker trips and pauses admission. A paused breaker
//! probes the environment through injected probe closures (so this crate gains
//! no Docker or HTTP dependency): a failed probe keeps admission paused.
//! What a passing probe round means depends on
//! [`AdmissionBreaker::with_verification_permits`]. Callers that find the
//! breaker paused wait; they never exit.
//!
//! By default a passing round of every probe resumes admission and clears the
//! failure window. That mode is for callers that guard a probe-blind failure
//! mode with their own consecutive-failure bound (the agent workload's
//! consecutive environment-open threshold).
//!
//! With verification permits configured a passing probe round never resumes
//! admission by itself: a liveness probe cannot observe the failure mode that
//! tripped the breaker (a Docker daemon answering `version` while every task
//! image build fails), so treating it as recovery burns the queue into
//! false infrastructure failures. Instead the round grants that many
//! half-open *canary* admissions ([`AdmissionBreaker::try_admit`]), and the
//! canaries' own outcomes decide:
//!
//! - a canary that demonstrably opened its environment
//!   ([`AdmissionBreaker::record_environment_opened`]) closes the breaker,
//!   clears the failure window, and resets the verification escalation;
//! - any fresh infrastructure or provider failure — the canary's own or a
//!   straggler's — re-opens the breaker and doubles the next probe interval
//!   (up to `MAX_VERIFICATION_BACKOFF_SHIFT` doublings);
//! - a canary that ends without environment evidence either way
//!   ([`AdmissionBreaker::record_canary_neutral`]: excluded before
//!   provisioning, or a harness fault) refunds its permit so verification
//!   continues with the next admission.
//!
//! Each passing probe round is a new verification round, and a re-open ends
//! the round: success and neutral resolutions carry the round's
//! [`VerificationToken`], and a stale round's token is void — a canary whose
//! round was ended by fresher failure evidence can neither close the breaker
//! nor refund a newer round's permit. Only trials admitted as canaries of
//! the live round can close a tripped breaker: a success recorded for an
//! trial admitted before the trip is concurrent evidence from before the
//! outage and must not erase it.
//!
//! The endpoint probe is a bare connect: it passes against a rate-limiting
//! endpoint, so while the last recorded provider failure was
//! `rate_limit_exhausted` every probe round — pass or fail — escalates the
//! doubling probe interval (up to `MAX_RATE_LIMIT_BACKOFF_SHIFT`
//! doublings) instead of resuming into the same storm. A passing connect
//! probe says nothing about the rate limit, so probe success alone never
//! resets the pacing: the reset trigger is a successful admitted trial
//! ([`AdmissionBreaker::record_attempt_success`]) or a non-rate-limit
//! failure.
//!
//! Worker-local: the breaker is `Rc`-shared on the one thread that admits.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use tokio::sync::Notify;

/// One environment probe: resolves `true` when the probed dependency (the
/// container provider, an endpoint) is healthy.
pub type AdmissionProbe = Box<dyn Fn() -> Pin<Box<dyn Future<Output = bool>>>>;

/// The breaker's fixed policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionPolicy {
    /// Infrastructure failures inside the window that trip the breaker.
    pub failure_threshold: u32,
    /// The sliding failure window on the injected clock, in nanoseconds.
    pub window_ns: u64,
    /// The pause between probe rounds while tripped, in nanoseconds (`0`
    /// probes again at once; the probes themselves then pace the loop).
    pub probe_interval_ns: u64,
}

impl Default for AdmissionPolicy {
    /// The plan's policy: 5 failures in 60 s trips; probe every 10 s.
    fn default() -> Self {
        Self {
            failure_threshold: 5,
            window_ns: 60_000_000_000,
            probe_interval_ns: 10_000_000_000,
        }
    }
}

/// A policy the breaker cannot enforce.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AdmissionPolicyError {
    /// A zero threshold would trip on no failure at all.
    #[error("the admission breaker's failure threshold must be positive")]
    ZeroThreshold,
    /// A zero window would never hold a failure.
    #[error("the admission breaker's failure window must be positive")]
    ZeroWindow,
}

/// The cap on the rate-limit probe backoff: the probe interval doubles per
/// probe round while the last recorded provider failure was rate-limit, up
/// to this many doublings of the configured interval.
const MAX_RATE_LIMIT_BACKOFF_SHIFT: u32 = 4;

/// The cap on the verification probe backoff: each failed canary
/// verification doubles the next probe interval, up to this many doublings
/// of the configured interval. Only a canary's environment open resets it.
const MAX_VERIFICATION_BACKOFF_SHIFT: u32 = 4;

/// The breaker's admission state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BreakerState {
    /// Admitting.
    Closed,
    /// Tripped: no admission; probe rounds pace recovery.
    Open,
    /// Half-open: a passing probe round granted
    /// `verification_permits` canary admissions and their outcomes
    /// decide; admission pauses again once every permit is outstanding.
    Verifying,
}

/// The synchronous admission verdict for one new trial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionVerdict {
    /// The breaker is closed: admit.
    Admitted,
    /// The breaker is half-open: this admission consumed one verification
    /// permit, making the trial a canary of the carried verification round.
    /// The caller resolves the canary with exactly one signal carrying the
    /// token: [`AdmissionBreaker::record_environment_opened`] once the
    /// trial demonstrably opened its environment,
    /// [`AdmissionBreaker::record_canary_neutral`] when it ends without
    /// environment evidence either way, or a failure record
    /// ([`AdmissionBreaker::record_infrastructure_failure`] /
    /// [`AdmissionBreaker::record_provider_failure`]) when it fails. A token
    /// from a round that has since re-opened is stale: its success or
    /// neutral resolution is void and changes nothing.
    Canary(VerificationToken),
    /// Admission is paused: wait on [`AdmissionBreaker::admitted`].
    Paused,
}

/// One half-open verification round. Incremented when a passing probe round
/// enters `BreakerState::Verifying` and when fresh failure evidence
/// re-opens a round, so a canary admitted by an earlier round can never
/// resolve into a newer one: after a round re-opens, only the NEXT round's
/// canary may close the breaker. The success exit — a live canary's
/// environment open closing the breaker — does not bump the counter; the
/// closed state rejects every later token on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerificationToken(u64);

/// Pauses new-trial admission after a burst of infrastructure failures and
/// resumes it once every injected probe passes — or, with verification
/// permits configured, once a canary trial proves the environment opens.
pub struct AdmissionBreaker {
    clock: Rc<dyn Clock>,
    policy: AdmissionPolicy,
    probes: Vec<AdmissionProbe>,
    failures: RefCell<VecDeque<i64>>,
    state: Cell<BreakerState>,
    /// Canary admissions a passing probe round grants while tripped; `0`
    /// resumes admission on a passing round directly. Set with
    /// [`Self::with_verification_permits`].
    verification_permits: u32,
    /// Verification permits currently consumed by in-flight canaries.
    canaries_outstanding: Cell<u32>,
    /// The live verification round (0 until the first round begins; keeps
    /// its value across a successful close). Bumped when a passing probe
    /// round enters [`BreakerState::Verifying`] and when fresh failure
    /// evidence re-opens one, voiding every token an earlier round issued.
    verification_round: Cell<u64>,
    /// Doublings applied to the probe interval after consecutive failed
    /// canary verifications; a canary's environment open resets it.
    verification_escalation: Cell<u32>,
    /// The current probe round's wake deadline on the injected clock (0 = no
    /// round in progress). A probing waiter cancelled mid-sleep (its future
    /// dropped by a racing select) resumes the same deadline instead of
    /// restarting the interval, so event-driven re-entry cannot postpone an
    /// escalated round indefinitely.
    probe_round_deadline: Cell<i64>,
    is_probing: Cell<bool>,
    /// Whether the most recently recorded failure was the provider's rate
    /// limit: a bare connect probe passes against a rate-limiting endpoint,
    /// so such trips pace their probe rounds with a doubling backoff that
    /// only a successful admitted trial (or a non-rate-limit failure)
    /// resets — never a passing probe.
    last_rate_limited: Cell<bool>,
    /// Doublings applied to the probe interval while the last recorded
    /// provider failure was rate-limit.
    rate_limit_backoff: Cell<u32>,
    changed: Notify,
    trips: Cell<u64>,
    resumes: Cell<u64>,
}

impl AdmissionBreaker {
    /// Creates a closed (admitting) breaker.
    ///
    /// # Errors
    ///
    /// [`AdmissionPolicyError`] for a zero threshold or window.
    pub fn new(
        clock: Rc<dyn Clock>,
        policy: AdmissionPolicy,
        probes: Vec<AdmissionProbe>,
    ) -> Result<Self, AdmissionPolicyError> {
        if policy.failure_threshold == 0 {
            return Err(AdmissionPolicyError::ZeroThreshold);
        }
        if policy.window_ns == 0 {
            return Err(AdmissionPolicyError::ZeroWindow);
        }
        Ok(Self {
            clock,
            policy,
            probes,
            failures: RefCell::new(VecDeque::new()),
            state: Cell::new(BreakerState::Closed),
            verification_permits: 0,
            canaries_outstanding: Cell::new(0),
            verification_round: Cell::new(0),
            verification_escalation: Cell::new(0),
            probe_round_deadline: Cell::new(0),
            is_probing: Cell::new(false),
            last_rate_limited: Cell::new(false),
            rate_limit_backoff: Cell::new(0),
            changed: Notify::new(),
            trips: Cell::new(0),
            resumes: Cell::new(0),
        })
    }

    /// Configures half-open recovery: while tripped, a passing probe round
    /// grants `permits` canary admissions instead of resuming admission, and
    /// the canaries' own environment-open outcomes decide recovery (see the
    /// module documentation). `0` restores the default probe-pass resume.
    ///
    /// Callers enabling this must gate admission with [`Self::try_admit`] and
    /// resolve every canary with exactly one of
    /// [`Self::record_environment_opened`], [`Self::record_canary_neutral`],
    /// or a failure record.
    pub fn with_verification_permits(mut self, permits: u32) -> Self {
        self.verification_permits = permits;
        self
    }

    /// Records one infrastructure failure at the clock's current time.
    /// Returns `true` when this failure paused admission: it tripped a closed
    /// breaker, or it re-opened a half-open one — fresh failure evidence
    /// during verification means the passing probes did not observe a
    /// recovered environment. Failures recorded while open are kept in the
    /// window but cannot trip it again.
    pub fn record_infrastructure_failure(&self) -> bool {
        self.last_rate_limited.set(false);
        self.rate_limit_backoff.set(0);
        self.record_failure()
    }

    /// Records one transient provider failure at the clock's current time.
    /// Same trip semantics as [`Self::record_infrastructure_failure`]; a
    /// `rate_limit_exhausted` class additionally arms the doubling probe
    /// backoff, since a connect probe cannot see a rate limit.
    pub fn record_provider_failure(&self, class: ProviderFailureClass) -> bool {
        let rate_limited = class == ProviderFailureClass::RateLimitExhausted;
        self.last_rate_limited.set(rate_limited);
        if !rate_limited {
            self.rate_limit_backoff.set(0);
        }
        self.record_failure()
    }

    /// Records that an admitted trial succeeded against the provider: the
    /// only reset for rate-limit pacing. A passing connect probe cannot see
    /// a 429, so probe success alone never clears the doubling interval —
    /// only the provider actually serving a trial does.
    pub fn record_attempt_success(&self) {
        self.last_rate_limited.set(false);
        self.rate_limit_backoff.set(0);
    }

    fn record_failure(&self) -> bool {
        let now = self.clock.now_ns();
        let horizon = now.saturating_sub(i64::try_from(self.policy.window_ns).unwrap_or(i64::MAX));
        let mut failures = self.failures.borrow_mut();
        failures.push_back(now);
        while failures.front().is_some_and(|at| *at <= horizon) {
            failures.pop_front();
        }
        let count = u32::try_from(failures.len()).unwrap_or(u32::MAX);
        drop(failures);
        match self.state.get() {
            BreakerState::Open => false,
            BreakerState::Verifying => {
                // Fresh failure evidence during verification: the passing
                // probes did not observe a recovered environment. Re-open and
                // double the next probe round's interval (capped); only a
                // canary's environment open resets the escalation. Leaving the
                // round voids its outstanding canaries' tokens: their late
                // success or neutral outcomes must not close or refund a
                // newer round.
                self.state.set(BreakerState::Open);
                self.canaries_outstanding.set(0);
                self.verification_round
                    .set(self.verification_round.get().saturating_add(1));
                self.verification_escalation.set(
                    self.verification_escalation
                        .get()
                        .saturating_add(1)
                        .min(MAX_VERIFICATION_BACKOFF_SHIFT),
                );
                self.trips.set(self.trips.get().saturating_add(1));
                self.changed.notify_waiters();
                true
            }
            BreakerState::Closed => {
                if count < self.policy.failure_threshold {
                    return false;
                }
                self.state.set(BreakerState::Open);
                self.trips.set(self.trips.get().saturating_add(1));
                true
            }
        }
    }

    /// Whether new-trial admission is paused. A half-open breaker with a
    /// verification permit still free is not paused: it admits one canary.
    pub fn is_paused(&self) -> bool {
        match self.state.get() {
            BreakerState::Closed => false,
            BreakerState::Open => true,
            BreakerState::Verifying => self.canaries_outstanding.get() >= self.verification_permits,
        }
    }

    /// Admits one new trial now, or reports admission paused. With
    /// verification permits configured and the breaker half-open, a free
    /// permit is consumed and the trial becomes a canary whose outcome the
    /// caller must report back with the carried token (see
    /// [`AdmissionVerdict::Canary`]). Callers that never run canary mode can
    /// ignore this and gate on [`Self::is_paused`] plus [`Self::admitted`].
    pub fn try_admit(&self) -> AdmissionVerdict {
        match self.state.get() {
            BreakerState::Closed => AdmissionVerdict::Admitted,
            BreakerState::Verifying
                if self.canaries_outstanding.get() < self.verification_permits =>
            {
                self.canaries_outstanding
                    .set(self.canaries_outstanding.get() + 1);
                AdmissionVerdict::Canary(VerificationToken(self.verification_round.get()))
            }
            _ => AdmissionVerdict::Paused,
        }
    }

    /// Records that a trial admitted as a canary demonstrably opened its
    /// environment: the only recovery evidence a liveness probe cannot fake.
    /// Closes the breaker, clears the failure window, and resets the
    /// verification escalation — but only when the token's round is still
    /// live (the breaker is half-open in that same round). A token whose
    /// round re-opened on fresher failure evidence is stale: its success is
    /// void and changes nothing. Call only for trials [`Self::try_admit`]
    /// returned [`AdmissionVerdict::Canary`] for; a success recorded for a
    /// pre-trip trial is concurrent evidence from before the outage and
    /// must never close a tripped breaker. Returns `true` exactly when the
    /// open closed the breaker (a live-round token), so the caller can report
    /// the actual resumption; a stale or inapplicable token returns `false`.
    pub fn record_environment_opened(&self, token: VerificationToken) -> bool {
        if self.state.get() != BreakerState::Verifying
            || token != VerificationToken(self.verification_round.get())
        {
            return false;
        }
        self.failures.borrow_mut().clear();
        self.state.set(BreakerState::Closed);
        self.canaries_outstanding.set(0);
        self.verification_escalation.set(0);
        self.probe_round_deadline.set(0);
        self.resumes.set(self.resumes.get().saturating_add(1));
        self.changed.notify_waiters();
        true
    }

    /// Records that a canary ended without environment evidence either way
    /// (excluded before provisioning, or a harness fault): refunds its
    /// verification permit so verification continues with the next
    /// admission. Only a live-round token refunds; a stale token changes
    /// nothing. Never closes or re-opens the breaker.
    pub fn record_canary_neutral(&self, token: VerificationToken) {
        if self.state.get() != BreakerState::Verifying
            || token != VerificationToken(self.verification_round.get())
        {
            return;
        }
        self.canaries_outstanding
            .set(self.canaries_outstanding.get().saturating_sub(1));
        self.changed.notify_waiters();
    }

    /// How many times the breaker has tripped.
    pub fn trips(&self) -> u64 {
        self.trips.get()
    }

    /// How many times admission resumed: a passing probe round (no
    /// verification permits) or a canary's environment open.
    pub fn resumes(&self) -> u64 {
        self.resumes.get()
    }

    /// Resolves once new-trial admission is allowed: at once while closed;
    /// while paused, after a probe round in which every probe passed. With
    /// verification permits configured, a passing probe round only opens the
    /// half-open state: admission is allowed for the canary permits it
    /// grants, and full resumption waits on a canary's environment open.
    /// Exactly one waiter probes at a time; the others wait for its verdict.
    /// The future is cancel-safe: dropping a probing waiter releases the
    /// probe role to the next waiter.
    pub async fn admitted(&self) {
        loop {
            if !self.is_paused() {
                return;
            }
            if self.is_probing.get() || self.state.get() == BreakerState::Verifying {
                // Another waiter probes, or every verification permit is
                // outstanding and the canaries' outcomes pace recovery:
                // either way a state change is the wake-up.
                let notified = self.changed.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if self.is_paused()
                    && (self.is_probing.get() || self.state.get() == BreakerState::Verifying)
                {
                    notified.await;
                }
                continue;
            }
            let _probing = ProbingRole::claim(self);
            let base = self.policy.probe_interval_ns;
            if base > 0 {
                // Rate-limit trips pace their probes: a connect probe passes
                // against a 429ing endpoint, so each round doubles the
                // interval (capped) until a real admitted trial succeeds or
                // a non-rate-limit failure resets it. Trips being verified by
                // canaries pace the same way on failed verifications: a
                // liveness probe passes against a daemon whose builds still
                // never succeed. Callers still wait; they never exit.
                let shift = if self.last_rate_limited.get() {
                    self.rate_limit_backoff.get()
                } else {
                    self.verification_escalation.get()
                };
                let interval = base.saturating_mul(1u64 << shift);
                // The round's deadline survives a cancelled waiter: a caller
                // that drops the probing future (a racing select) and
                // re-enters resumes the same deadline instead of restarting
                // the interval.
                let interval_ns = i64::try_from(interval).unwrap_or(i64::MAX);
                let deadline = match self.probe_round_deadline.get() {
                    0 => {
                        let deadline = self.clock.now_ns().saturating_add(interval_ns);
                        self.probe_round_deadline.set(deadline);
                        deadline
                    }
                    deadline => deadline,
                };
                let remaining = deadline.saturating_sub(self.clock.now_ns());
                if remaining > 0 {
                    self.clock.clone().sleep(remaining).await;
                }
                // The round's pacing is satisfied; a fresh round starts a
                // fresh deadline.
                self.probe_round_deadline.set(0);
            }
            let mut is_healthy = true;
            for probe in &self.probes {
                if !probe().await {
                    is_healthy = false;
                    break;
                }
            }
            if self.last_rate_limited.get() {
                // A passing connect probe is not evidence the rate limit
                // lifted, so every rate-limit-classified round escalates —
                // pass or fail. The pacing outlives the resume below and is
                // reset only by `record_attempt_success` or a non-rate-limit
                // failure.
                self.rate_limit_backoff.set(
                    self.rate_limit_backoff
                        .get()
                        .saturating_add(1)
                        .min(MAX_RATE_LIMIT_BACKOFF_SHIFT),
                );
            }
            // A late canary success may have closed the breaker mid-round;
            // the prober never overwrites a state it does not own.
            if is_healthy && self.state.get() == BreakerState::Open {
                if self.verification_permits > 0 {
                    // The probe pass is not recovery evidence: grant canary
                    // admissions and let their environment-open outcomes
                    // decide. The failure window stays until then. A new
                    // round begins, voiding every earlier round's tokens.
                    self.state.set(BreakerState::Verifying);
                    self.canaries_outstanding.set(0);
                    self.verification_round
                        .set(self.verification_round.get().saturating_add(1));
                } else {
                    self.failures.borrow_mut().clear();
                    self.state.set(BreakerState::Closed);
                    self.resumes.set(self.resumes.get().saturating_add(1));
                }
            }
        }
    }
}

/// The probe role, released (and every waiter woken) on drop, so a cancelled
/// probing waiter never strands the others.
struct ProbingRole<'a>(&'a AdmissionBreaker);

impl<'a> ProbingRole<'a> {
    fn claim(breaker: &'a AdmissionBreaker) -> Self {
        breaker.is_probing.set(true);
        Self(breaker)
    }
}

impl Drop for ProbingRole<'_> {
    fn drop(&mut self) {
        self.0.is_probing.set(false);
        self.0.changed.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::clock::SimClock;

    fn breaker_with(
        clock: Rc<SimClock>,
        probe_results: Rc<RefCell<VecDeque<bool>>>,
    ) -> AdmissionBreaker {
        let probe: AdmissionProbe = Box::new(move || {
            let results = probe_results.clone();
            Box::pin(async move { results.borrow_mut().pop_front().unwrap_or(false) })
        });
        AdmissionBreaker::new(
            clock,
            AdmissionPolicy {
                failure_threshold: 5,
                window_ns: 60_000_000_000,
                probe_interval_ns: 0,
            },
            vec![probe],
        )
        .expect("valid policy")
    }

    /// A canary-mode breaker: threshold 5, 60 s window, 10 ns probe interval,
    /// one verification permit. The probe reads `probe_results` (default
    /// unhealthy when drained).
    fn canary_breaker_with(
        clock: Rc<SimClock>,
        probe_results: Rc<RefCell<VecDeque<bool>>>,
    ) -> AdmissionBreaker {
        let probe: AdmissionProbe = {
            let results = probe_results.clone();
            Box::new(move || {
                let results = results.clone();
                Box::pin(async move { results.borrow_mut().pop_front().unwrap_or(false) })
            })
        };
        AdmissionBreaker::new(
            clock,
            AdmissionPolicy {
                failure_threshold: 5,
                window_ns: 60_000_000_000,
                probe_interval_ns: 10,
            },
            vec![probe],
        )
        .expect("valid policy")
        .with_verification_permits(1)
    }

    fn trip(breaker: &AdmissionBreaker) {
        for _ in 0..5 {
            breaker.record_infrastructure_failure();
        }
        assert!(breaker.is_paused(), "five failures trip the breaker");
    }

    #[test]
    fn zero_threshold_or_window_is_refused() {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        for (policy, expected) in [
            (
                AdmissionPolicy {
                    failure_threshold: 0,
                    ..AdmissionPolicy::default()
                },
                AdmissionPolicyError::ZeroThreshold,
            ),
            (
                AdmissionPolicy {
                    window_ns: 0,
                    ..AdmissionPolicy::default()
                },
                AdmissionPolicyError::ZeroWindow,
            ),
        ] {
            assert_eq!(
                AdmissionBreaker::new(clock.clone(), policy, Vec::new()).err(),
                Some(expected)
            );
        }
    }

    #[test]
    fn five_failures_inside_the_window_trip_and_older_ones_expire() {
        let clock = Rc::new(SimClock::new());
        let breaker = breaker_with(clock.clone(), Rc::default());
        for _ in 0..4 {
            assert!(!breaker.record_infrastructure_failure());
        }
        // The window slides: the four failures at t=0 expire at t=60 s.
        clock.advance_to(60_000_000_000);
        assert!(!breaker.record_infrastructure_failure());
        assert!(
            !breaker.is_paused(),
            "only one failure is inside the window"
        );
        for _ in 0..3 {
            assert!(!breaker.record_infrastructure_failure());
        }
        assert!(breaker.record_infrastructure_failure(), "the fifth trips");
        assert!(breaker.is_paused());
        assert_eq!(breaker.trips(), 1);
        assert!(
            !breaker.record_infrastructure_failure(),
            "a paused breaker never trips again"
        );
        assert_eq!(breaker.trips(), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_failed_probe_keeps_admission_paused_and_a_passing_probe_resumes_it() {
        let clock = Rc::new(SimClock::new());
        let results = Rc::new(RefCell::new(VecDeque::from([false, false, true])));
        let breaker = breaker_with(clock, results.clone());
        assert!(
            futures::poll!(Box::pin(breaker.admitted())).is_ready(),
            "a closed breaker admits at once"
        );
        for _ in 0..5 {
            breaker.record_infrastructure_failure();
        }
        assert!(breaker.is_paused());
        breaker.admitted().await;
        assert!(
            results.borrow().is_empty(),
            "two failed rounds, then a pass"
        );
        assert!(!breaker.is_paused());
        assert_eq!(breaker.resumes(), 1);
        // A resumed breaker starts a fresh window.
        for _ in 0..4 {
            assert!(!breaker.record_infrastructure_failure());
        }
        assert!(!breaker.is_paused());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn waiters_share_one_probe_round_and_a_cancelled_prober_releases_the_role() {
        let clock = Rc::new(SimClock::new());
        let gate = Rc::new(Notify::new());
        let probes_run = Rc::new(Cell::new(0_u32));
        let probe: AdmissionProbe = {
            let gate = gate.clone();
            let probes_run = probes_run.clone();
            Box::new(move || {
                let gate = gate.clone();
                let probes_run = probes_run.clone();
                Box::pin(async move {
                    probes_run.set(probes_run.get() + 1);
                    gate.notified().await;
                    true
                })
            })
        };
        let breaker = AdmissionBreaker::new(
            clock,
            AdmissionPolicy {
                probe_interval_ns: 0,
                ..AdmissionPolicy::default()
            },
            vec![probe],
        )
        .expect("valid policy");
        for _ in 0..5 {
            breaker.record_infrastructure_failure();
        }
        // A prober that is dropped mid-probe releases the role.
        {
            let mut first = Box::pin(breaker.admitted());
            assert!(futures::poll!(first.as_mut()).is_pending());
            assert_eq!(probes_run.get(), 1);
        }
        let mut second = Box::pin(breaker.admitted());
        let mut third = Box::pin(breaker.admitted());
        assert!(futures::poll!(second.as_mut()).is_pending());
        assert!(futures::poll!(third.as_mut()).is_pending());
        assert_eq!(
            probes_run.get(),
            2,
            "the second waiter probes, the third waits"
        );
        gate.notify_waiters();
        second.await;
        third.await;
        assert!(!breaker.is_paused());
        assert_eq!(probes_run.get(), 2, "one passing round admits every waiter");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn rate_limit_pacing_escalates_across_passing_probes_until_an_attempt_succeeds() {
        let clock = Rc::new(SimClock::new());
        let results = Rc::new(RefCell::new(VecDeque::from([
            false, false, true, true, true,
        ])));
        let probe: AdmissionProbe = {
            let results = results.clone();
            Box::new(move || {
                let results = results.clone();
                Box::pin(async move { results.borrow_mut().pop_front().unwrap_or(false) })
            })
        };
        let breaker = AdmissionBreaker::new(
            clock.clone(),
            AdmissionPolicy {
                failure_threshold: 5,
                window_ns: 60_000_000_000,
                probe_interval_ns: 10,
            },
            vec![probe],
        )
        .expect("valid policy");
        for _ in 0..5 {
            assert!(
                !breaker.record_provider_failure(ProviderFailureClass::RateLimitExhausted)
                    || breaker.is_paused()
            );
        }
        assert!(breaker.is_paused());
        let mut admitted = Box::pin(breaker.admitted());
        // Round 1 parks at the base interval.
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(9);
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(10);
        // Round 1 fails: the next round doubles the interval (10 -> 20).
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(29);
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(30);
        // Round 2 fails: 20 -> 40, so the next round ends at t=70.
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(69);
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(70);
        // Round 3 passes: admission resumes (callers wait, never exit), but a
        // connect probe cannot see a 429 — the pacing is not reset and the
        // next round escalates to 80.
        assert!(futures::poll!(admitted.as_mut()).is_ready());
        assert!(!breaker.is_paused());
        assert_eq!(breaker.resumes(), 1);
        for _ in 0..5 {
            breaker.record_provider_failure(ProviderFailureClass::RateLimitExhausted);
        }
        assert!(breaker.is_paused());
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(149);
        assert!(
            futures::poll!(admitted.as_mut()).is_pending(),
            "the escalated interval survived the TCP-healthy probe"
        );
        clock.advance_to(150);
        assert!(futures::poll!(admitted.as_mut()).is_ready());
        assert_eq!(breaker.resumes(), 2);
        // A successful admitted trial is the reset trigger: the next
        // rate-limit trip starts from the base interval again.
        breaker.record_attempt_success();
        for _ in 0..5 {
            breaker.record_provider_failure(ProviderFailureClass::RateLimitExhausted);
        }
        assert!(breaker.is_paused());
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(159);
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(160);
        assert!(
            futures::poll!(admitted.as_mut()).is_ready(),
            "after a successful attempt the pacing restarts at the base interval"
        );
        assert_eq!(breaker.resumes(), 3);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn non_rate_limit_failures_never_escalate_the_probe_interval() {
        let clock = Rc::new(SimClock::new());
        let results = Rc::new(RefCell::new(VecDeque::from([false, true, true])));
        let probe: AdmissionProbe = {
            let results = results.clone();
            Box::new(move || {
                let results = results.clone();
                Box::pin(async move { results.borrow_mut().pop_front().unwrap_or(false) })
            })
        };
        let breaker = AdmissionBreaker::new(
            clock.clone(),
            AdmissionPolicy {
                failure_threshold: 5,
                window_ns: 60_000_000_000,
                probe_interval_ns: 10,
            },
            vec![probe],
        )
        .expect("valid policy");
        for _ in 0..5 {
            breaker.record_provider_failure(ProviderFailureClass::Unavailable);
        }
        assert!(breaker.is_paused());
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(10);
        // The failed round does not escalate: the next round ends at t=20.
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(20);
        assert!(futures::poll!(admitted.as_mut()).is_ready());
        assert!(!breaker.is_paused());
        for _ in 0..5 {
            breaker.record_infrastructure_failure();
        }
        assert!(breaker.is_paused());
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(30);
        assert!(futures::poll!(admitted.as_mut()).is_ready());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_passing_probe_grants_one_canary_and_its_environment_open_closes_the_breaker() {
        let clock = Rc::new(SimClock::new());
        let results = Rc::new(RefCell::new(VecDeque::from([true])));
        let breaker = canary_breaker_with(clock.clone(), results.clone());
        assert_eq!(breaker.try_admit(), AdmissionVerdict::Admitted);
        trip(&breaker);
        assert_eq!(breaker.try_admit(), AdmissionVerdict::Paused);
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(9);
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(10);
        assert!(
            futures::poll!(admitted.as_mut()).is_ready(),
            "the passing probe round opens the half-open state"
        );
        drop(admitted);
        assert!(results.borrow().is_empty(), "exactly one probe round ran");
        assert!(!breaker.is_paused(), "a free verification permit admits");
        let token = match breaker.try_admit() {
            AdmissionVerdict::Canary(token) => token,
            other => panic!("a free permit admits a canary, got {other:?}"),
        };
        assert_eq!(
            breaker.try_admit(),
            AdmissionVerdict::Paused,
            "the single permit is consumed"
        );
        assert!(breaker.is_paused());
        assert_eq!(breaker.resumes(), 0, "the probe pass alone never resumed");
        breaker.record_environment_opened(token);
        assert!(!breaker.is_paused());
        assert_eq!(breaker.try_admit(), AdmissionVerdict::Admitted);
        assert_eq!(breaker.resumes(), 1);
        // The window cleared on the proven open: four fresh failures do not
        // trip.
        for _ in 0..4 {
            assert!(!breaker.record_infrastructure_failure());
        }
        assert!(!breaker.is_paused());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_failed_canary_reopens_and_escalates_the_probe_round() {
        let clock = Rc::new(SimClock::new());
        let results = Rc::new(RefCell::new(VecDeque::from([true, true, true])));
        let breaker = canary_breaker_with(clock.clone(), results);
        trip(&breaker);
        // Round 1 probes at the base interval and grants the canary.
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(10);
        assert!(futures::poll!(admitted.as_mut()).is_ready());
        drop(admitted);
        assert!(matches!(breaker.try_admit(), AdmissionVerdict::Canary(_)));
        assert!(
            breaker.record_infrastructure_failure(),
            "the failed canary re-opens the breaker"
        );
        assert!(breaker.is_paused());
        assert_eq!(breaker.try_admit(), AdmissionVerdict::Paused);
        // Round 2 doubles the interval: the probe passes at t=30, not t=20.
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(29);
        assert!(
            futures::poll!(admitted.as_mut()).is_pending(),
            "the failed verification doubled the probe interval"
        );
        clock.advance_to(30);
        assert!(futures::poll!(admitted.as_mut()).is_ready());
        drop(admitted);
        assert!(matches!(breaker.try_admit(), AdmissionVerdict::Canary(_)));
        assert!(breaker.record_infrastructure_failure());
        // Round 3 doubles again: t=70, not t=50.
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(69);
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(70);
        assert!(futures::poll!(admitted.as_mut()).is_ready());
        assert_eq!(breaker.trips(), 3, "the trip and both re-opens count");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_neutral_canary_refunds_its_permit_without_closing_or_reopening() {
        let clock = Rc::new(SimClock::new());
        let results = Rc::new(RefCell::new(VecDeque::from([true])));
        let breaker = canary_breaker_with(clock.clone(), results);
        trip(&breaker);
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(10);
        assert!(futures::poll!(admitted.as_mut()).is_ready());
        drop(admitted);
        let token = match breaker.try_admit() {
            AdmissionVerdict::Canary(token) => token,
            other => panic!("a free permit admits a canary, got {other:?}"),
        };
        assert!(breaker.is_paused());
        breaker.record_canary_neutral(token);
        assert!(
            !breaker.is_paused(),
            "the refunded permit admits the next canary"
        );
        let token = match breaker.try_admit() {
            AdmissionVerdict::Canary(token) => token,
            other => panic!("the refund re-grants the permit, got {other:?}"),
        };
        assert_eq!(breaker.resumes(), 0, "no close and no resume happened");
        assert_eq!(breaker.trips(), 1, "no re-open happened");
        breaker.record_environment_opened(token);
        assert_eq!(breaker.resumes(), 1);
        assert_eq!(breaker.try_admit(), AdmissionVerdict::Admitted);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_canary_success_after_its_round_reopened_is_void() {
        let clock = Rc::new(SimClock::new());
        let results = Rc::new(RefCell::new(VecDeque::from([true, true, true])));
        let breaker = canary_breaker_with(clock.clone(), results);
        trip(&breaker);
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(10);
        assert!(futures::poll!(admitted.as_mut()).is_ready());
        drop(admitted);
        let stale = match breaker.try_admit() {
            AdmissionVerdict::Canary(token) => token,
            other => panic!("a free permit admits a canary, got {other:?}"),
        };
        // A fresher failure ends the round while the canary is still in
        // flight: its late success must not close the breaker it no longer
        // belongs to.
        assert!(breaker.record_infrastructure_failure());
        assert!(breaker.is_paused());
        breaker.record_environment_opened(stale);
        assert!(
            breaker.is_paused(),
            "a stale round's success never closes the re-opened breaker"
        );
        assert_eq!(breaker.resumes(), 0);
        // The stale token cannot refund the next round's permit either.
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(30);
        assert!(futures::poll!(admitted.as_mut()).is_ready());
        drop(admitted);
        let live = match breaker.try_admit() {
            AdmissionVerdict::Canary(token) => token,
            other => panic!("the new round grants its canary, got {other:?}"),
        };
        assert!(breaker.is_paused());
        breaker.record_canary_neutral(stale);
        assert!(
            breaker.is_paused(),
            "a stale round's neutral outcome cannot refund the live round"
        );
        // The live round's own canary closes and resets the escalation: the
        // next trip probes at the base interval.
        breaker.record_environment_opened(live);
        assert!(!breaker.is_paused());
        assert_eq!(breaker.resumes(), 1);
        trip(&breaker);
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(39);
        assert!(
            futures::poll!(admitted.as_mut()).is_pending(),
            "no stale escalation survives a proven recovery"
        );
        clock.advance_to(40);
        assert!(futures::poll!(admitted.as_mut()).is_ready());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_pre_trip_attempt_success_never_closes_a_tripped_breaker() {
        let clock = Rc::new(SimClock::new());
        let results = Rc::new(RefCell::new(VecDeque::from([true])));
        let breaker = canary_breaker_with(clock.clone(), results);
        trip(&breaker);
        // A trial admitted before the trip scores during the pause:
        // concurrent evidence from before the outage, never a recovery.
        breaker.record_attempt_success();
        assert!(breaker.is_paused());
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(10);
        assert!(futures::poll!(admitted.as_mut()).is_ready());
        drop(admitted);
        assert!(matches!(breaker.try_admit(), AdmissionVerdict::Canary(_)));
        // Another stale success while the canary is in flight still does not
        // close the verification.
        breaker.record_attempt_success();
        assert!(breaker.is_paused());
        assert_eq!(breaker.try_admit(), AdmissionVerdict::Paused);
        assert_eq!(breaker.resumes(), 0);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_waiter_parked_on_an_exhausted_verification_wakes_on_the_canary_outcome() {
        let clock = Rc::new(SimClock::new());
        let results = Rc::new(RefCell::new(VecDeque::from([true, true])));
        let breaker = canary_breaker_with(clock.clone(), results);
        trip(&breaker);
        let mut admitted = Box::pin(breaker.admitted());
        assert!(futures::poll!(admitted.as_mut()).is_pending());
        clock.advance_to(10);
        assert!(futures::poll!(admitted.as_mut()).is_ready());
        drop(admitted);
        let token = match breaker.try_admit() {
            AdmissionVerdict::Canary(token) => token,
            other => panic!("a free permit admits a canary, got {other:?}"),
        };
        let mut waiter = Box::pin(breaker.admitted());
        assert!(
            futures::poll!(waiter.as_mut()).is_pending(),
            "the exhausted verification parks the waiter without probing"
        );
        // A neutral canary frees its permit: the waiter wakes at once.
        breaker.record_canary_neutral(token);
        assert!(futures::poll!(waiter.as_mut()).is_ready());
        let token = match breaker.try_admit() {
            AdmissionVerdict::Canary(token) => token,
            other => panic!("the refund re-grants the permit, got {other:?}"),
        };
        // A failed canary re-opens: the waiter stays parked through the
        // escalated probe round and wakes when it passes.
        let mut waiter = Box::pin(breaker.admitted());
        assert!(futures::poll!(waiter.as_mut()).is_pending());
        assert!(breaker.record_infrastructure_failure());
        assert!(futures::poll!(waiter.as_mut()).is_pending());
        clock.advance_to(29);
        assert!(futures::poll!(waiter.as_mut()).is_pending());
        clock.advance_to(30);
        assert!(futures::poll!(waiter.as_mut()).is_ready());
        match breaker.try_admit() {
            AdmissionVerdict::Canary(new_token) => {
                assert_ne!(new_token, token, "the new round issues a fresh token")
            }
            other => panic!("the passing round grants its canary, got {other:?}"),
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_cancelled_prober_resumes_the_same_probe_deadline() {
        let clock = Rc::new(SimClock::new());
        let results = Rc::new(RefCell::new(VecDeque::from([true])));
        let breaker = canary_breaker_with(clock.clone(), results.clone());
        trip(&breaker);
        {
            let mut first = Box::pin(breaker.admitted());
            assert!(futures::poll!(first.as_mut()).is_pending());
            clock.advance_to(5);
            assert!(futures::poll!(first.as_mut()).is_pending());
            // Dropped mid-sleep (a racing select): the role is released.
        }
        // A later waiter resumes the round's deadline (t=10) instead of
        // restarting the interval (which would probe at t=15).
        let mut second = Box::pin(breaker.admitted());
        assert!(futures::poll!(second.as_mut()).is_pending());
        clock.advance_to(9);
        assert!(futures::poll!(second.as_mut()).is_pending());
        clock.advance_to(10);
        assert!(futures::poll!(second.as_mut()).is_ready());
        assert!(
            results.borrow().is_empty(),
            "the probe ran once, at the original deadline"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn without_verification_permits_a_passing_probe_round_resumes_directly() {
        let clock = Rc::new(SimClock::new());
        let results = Rc::new(RefCell::new(VecDeque::from([true])));
        let breaker = breaker_with(clock, results);
        assert_eq!(breaker.try_admit(), AdmissionVerdict::Admitted);
        for _ in 0..5 {
            breaker.record_infrastructure_failure();
        }
        assert_eq!(breaker.try_admit(), AdmissionVerdict::Paused);
        breaker.admitted().await;
        assert_eq!(
            breaker.try_admit(),
            AdmissionVerdict::Admitted,
            "without verification permits, admission resumes on the passing probe"
        );
        assert_eq!(breaker.resumes(), 1);
    }
}
