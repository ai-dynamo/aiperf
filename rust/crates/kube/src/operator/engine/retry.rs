// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! kopf's per-request retry loop, shared by
//! the engine's apiserver writes: the CR patch path ([`crate::operator::engine::reconcile`])
//! and the event poster ([`crate::operator::engine::events`]). kopf has ONE such loop — every
//! `api.patch`/`api.post` goes through it — so the port keeps one spelling
//! of it here rather than one per call site.
//!
//! A retryable failure (connection errors and timeouts, 403 Forbidden, 429
//! Too Many Requests, 5xx) sleeps the next
//! [`REQUEST_BACKOFFS`] delay and re-issues the SAME request; the ninth
//! failure, or any other rejection, escalates the error to the caller.
//! For the patch path the caller is the cycle, whose
//! per-object error throttle still owns the escalated failure — the retry
//! absorbs transient blips in place instead of re-running the handler.
//!
//! One documented deviation: on a 429 kopf overrides the configured backoff
//! with the server-requested delay — the `Retry-After` header or the Status
//! details' `retryAfterSeconds`, only when it exceeds the
//! configured backoff, since AIPerf leaves `enforce_retry_after` at its
//! False default). Neither reaches the engine: kube's error path parses the
//! body into `ErrorResponse{status,message,reason,code}`, dropping both the
//! response headers and the Status details, so the standard backoff always
//! applies.

use std::convert::Infallible;
use std::future::Future;
use std::time::Duration;

use tracing::warn;

use crate::operator::engine::clock::EngineClock;
use crate::operator::engine::error::EngineError;

/// `settings.networking.error_backoffs`: the sleeps
/// between the attempts of one API request — nine attempts, eight sleeps,
/// ~53 s in all. AIPerf never overrides it — the operator sets only
/// `posting.level`.
pub const REQUEST_BACKOFFS: [Duration; 8] = [
    Duration::from_secs(1),
    Duration::from_secs(1),
    Duration::from_secs(2),
    Duration::from_secs(3),
    Duration::from_secs(5),
    Duration::from_secs(8),
    Duration::from_secs(13),
    Duration::from_secs(21),
];

/// kopf's retryable classes: `ClientConnectionError` and
/// `TimeoutError` (both surface here as [`EngineError::Transport`]), 403
/// Forbidden (RBAC mid-propagation during upgrades), 429 Too Many Requests,
/// and 5xx apiserver errors. Every other rejection — 400/401/404/409/422 —
/// is permanent and fails on the first attempt.
#[must_use]
pub fn is_retryable(error: &EngineError) -> bool {
    match error {
        EngineError::Transport(_) => true,
        EngineError::Api(rejection) => {
            rejection.code == 403 || rejection.code == 429 || (500..600).contains(&rejection.code)
        }
        EngineError::CredentialProvider(_)
        | EngineError::Shutdown
        | EngineError::StateDecode(_) => false,
    }
}

/// The sleep before the next attempt, or `None` when the failure is final:
/// a permanent rejection, or a retryable one that has spent the last of
/// [`REQUEST_BACKOFFS`] ("the last or the only attempt").
/// `failures` counts the attempts already made (0 after the first).
#[must_use]
pub fn next_backoff(failures: usize, error: &EngineError) -> Option<Duration> {
    if !is_retryable(error) {
        return None;
    }
    REQUEST_BACKOFFS.get(failures).copied()
}

/// Run one request through kopf's retry loop: on a
/// retryable failure, sleep the next backoff on the injected clock and
/// re-issue the same request; on the ninth failure or a permanent
/// rejection, return the error. `what` names the request for the
/// per-attempt log lines (kopf logs `METHOD URL`).
#[cfg(any(test, feature = "test-util"))]
pub async fn with_backoffs<T, Fut>(
    clock: &EngineClock,
    what: &str,
    attempt: impl FnMut() -> Fut,
) -> Result<T, EngineError>
where
    Fut: Future<Output = Result<T, EngineError>>,
{
    with_backoffs_if(clock, what, attempt, |_| true).await
}

/// Apply the shared request budget only when the operation permits replay.
/// A generated-name POST cannot replay an ambiguous transport/decode failure;
/// its caller can still admit explicit API rejections through this guard.
pub(crate) async fn with_backoffs_if<T, Fut>(
    clock: &EngineClock,
    what: &str,
    attempt: impl FnMut() -> Fut,
    can_retry: impl Fn(&EngineError) -> bool,
) -> Result<T, EngineError>
where
    Fut: Future<Output = Result<T, EngineError>>,
{
    // Admission is unconditional here: the withdrawal type is uninhabited, so a
    // successful request always carries its value.
    match with_request_policy(clock, what, || Ok::<(), Infallible>(()), attempt, can_retry).await? {
        Ok(value) => Ok(value),
        Err(never) => match never {},
    }
}

/// Revalidate authority immediately before every attempt, including after a
/// backoff. `Ok(None)` withdraws a not-yet-issued request, not one in flight.
pub(crate) async fn with_backoffs_while<T, Fut>(
    clock: &EngineClock,
    what: &str,
    mut admitted: impl FnMut() -> bool,
    attempt: impl FnMut() -> Fut,
) -> Result<Option<T>, EngineError>
where
    Fut: Future<Output = Result<T, EngineError>>,
{
    let admission = move || if admitted() { Ok(()) } else { Err(()) };
    Ok(
        with_request_policy(clock, what, admission, attempt, |_| true)
            .await?
            .ok(),
    )
}

/// The shared retry loop. `admitted` runs before every attempt; its error `W`
/// withdraws the request and is returned as `Ok(Err(W))`. Callers that never
/// withdraw use an uninhabited `W`.
async fn with_request_policy<T, W, Fut>(
    clock: &EngineClock,
    what: &str,
    mut admitted: impl FnMut() -> Result<(), W>,
    mut attempt: impl FnMut() -> Fut,
    can_retry: impl Fn(&EngineError) -> bool,
) -> Result<Result<T, W>, EngineError>
where
    Fut: Future<Output = Result<T, EngineError>>,
{
    let mut failures = 0_usize;
    loop {
        if let Err(withdrawn) = admitted() {
            return Ok(Err(withdrawn));
        }
        match attempt().await {
            Ok(value) => return Ok(Ok(value)),
            Err(error) => {
                let backoff = if can_retry(&error) {
                    next_backoff(failures, &error)
                } else {
                    None
                };
                failures += 1;
                match backoff {
                    Some(backoff) => {
                        warn!(
                            %error,
                            %what,
                            attempt = failures,
                            delay_secs = backoff.as_secs(),
                            "request failed; will retry"
                        );
                        clock.sleep(backoff).await;
                    }
                    None => return Err(error),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;
    use std::rc::Rc;

    use super::*;
    use crate::operator::engine::error::ApiRejection;

    fn rejection(code: u16) -> EngineError {
        EngineError::Api(ApiRejection {
            code,
            reason: "scripted".to_owned(),
        })
    }

    /// kopf's retryable set: transport, 403, 429, 5xx —
    /// and nothing else.
    #[test]
    fn the_retryable_set_matches_kopf() {
        assert!(is_retryable(&EngineError::Transport("reset".to_owned())));
        for code in [403, 429, 500, 502, 503, 599] {
            assert!(is_retryable(&rejection(code)), "{code} is retryable");
        }
        for code in [400, 401, 404, 409, 422] {
            assert!(!is_retryable(&rejection(code)), "{code} is permanent");
        }
        assert!(!is_retryable(&EngineError::Shutdown));
    }

    /// The backoff sequence is kopf's `error_backoffs` verbatim: eight
    /// sleeps between nine attempts, then final.
    #[test]
    fn the_backoff_sequence_matches_kopf() {
        let error = rejection(503);
        let expected = [1_u64, 1, 2, 3, 5, 8, 13, 21];
        for (failures, secs) in expected.iter().enumerate() {
            assert_eq!(
                next_backoff(failures, &error),
                Some(Duration::from_secs(*secs)),
                "backoff after {} failures",
                failures + 1
            );
        }
        assert_eq!(next_backoff(8, &error), None, "the ninth failure is final");
        assert_eq!(next_backoff(0, &rejection(400)), None, "permanent is final");
    }

    /// A scripted request: fails with the queued errors, then succeeds.
    struct Scripted {
        attempts: RefCell<usize>,
        failures: RefCell<VecDeque<EngineError>>,
    }

    impl Scripted {
        fn call(&self) -> impl Future<Output = Result<&'static str, EngineError>> + '_ {
            *self.attempts.borrow_mut() += 1;
            let outcome = match self.failures.borrow_mut().pop_front() {
                Some(error) => Err(error),
                None => Ok("patched"),
            };
            async move { outcome }
        }
    }

    /// Let a spawned request loop observe the latest clock advance.
    async fn settle() {
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
    }

    /// A transient rejection is retried through kopf's backoffs until the
    /// request lands: attempts at t=0, t=1s, t=2s for two
    /// scripted 403s.
    #[tokio::test(flavor = "current_thread")]
    async fn a_transient_failure_is_retried_through_kopfs_backoffs_until_it_lands() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
                let scripted = Rc::new(Scripted {
                    attempts: RefCell::new(0),
                    failures: RefCell::new(VecDeque::from([rejection(403), rejection(403)])),
                });
                let request = {
                    let scripted = scripted.clone();
                    tokio::task::spawn_local(async move {
                        with_backoffs(&clock, "PATCH n/b", || scripted.call()).await
                    })
                };
                settle().await;
                assert_eq!(*scripted.attempts.borrow(), 1);
                // The first backoff is 1 s: nothing before it elapses.
                sim.advance_to(999_999_999);
                settle().await;
                assert_eq!(*scripted.attempts.borrow(), 1);
                // Attempt 2 at t=1s (fails, 1 s backoff), attempt 3 at t=2s
                // lands.
                sim.advance_to(1_000_000_000);
                settle().await;
                assert_eq!(*scripted.attempts.borrow(), 2);
                sim.advance_to(2_000_000_000);
                settle().await;
                assert_eq!(*scripted.attempts.borrow(), 3);
                assert_eq!(request.await.expect("request task").ok(), Some("patched"));
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn authority_loss_during_backoff_prevents_the_next_attempt() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
                let scripted = Rc::new(Scripted {
                    attempts: RefCell::new(0),
                    failures: RefCell::new(VecDeque::from([rejection(403)])),
                });
                let admitted = Rc::new(Cell::new(true));
                let request = {
                    let scripted = scripted.clone();
                    let admitted = admitted.clone();
                    tokio::task::spawn_local(async move {
                        with_backoffs_while(
                            &clock,
                            "PATCH n/b",
                            || admitted.get(),
                            || scripted.call(),
                        )
                        .await
                    })
                };
                settle().await;
                assert_eq!(*scripted.attempts.borrow(), 1);
                admitted.set(false);
                sim.advance_to(1_000_000_000);
                settle().await;
                assert_eq!(request.await.expect("request task").ok(), Some(None));
                assert_eq!(*scripted.attempts.borrow(), 1);
            })
            .await;
    }

    /// A permanent rejection (404) is NOT retried — kopf retries only
    /// connection errors, timeouts, 403, 429, and 5xx.
    #[tokio::test(flavor = "current_thread")]
    async fn a_permanent_rejection_fails_on_the_first_attempt() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
                let scripted = Rc::new(Scripted {
                    attempts: RefCell::new(0),
                    failures: RefCell::new(VecDeque::from([rejection(404)])),
                });
                let request = {
                    let scripted = scripted.clone();
                    tokio::task::spawn_local(async move {
                        with_backoffs(&clock, "PATCH n/b", || scripted.call()).await
                    })
                };
                settle().await;
                assert_eq!(*scripted.attempts.borrow(), 1);
                // Well past the whole backoff sequence: still one attempt.
                sim.advance_to(100_000_000_000);
                settle().await;
                assert_eq!(*scripted.attempts.borrow(), 1);
                let Err(EngineError::Api(outcome)) = request.await.expect("request task") else {
                    panic!("the 404 escalated");
                };
                assert_eq!(outcome.code, 404);
            })
            .await;
    }

    /// A retryable failure that never clears escalates after the ninth
    /// attempt (1 initial + 8 backoffs: 1, 1, 2, 3, 5, 8, 13, 21), carrying
    /// the last attempt's error.
    #[tokio::test(flavor = "current_thread")]
    async fn a_retryable_failure_escalates_after_nine_attempts() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
                let scripted = Rc::new(Scripted {
                    attempts: RefCell::new(0),
                    failures: RefCell::new((0..9).map(|_| rejection(503)).collect::<VecDeque<_>>()),
                });
                let request = {
                    let scripted = scripted.clone();
                    tokio::task::spawn_local(async move {
                        with_backoffs(&clock, "PATCH n/b", || scripted.call()).await
                    })
                };
                settle().await;
                assert_eq!(*scripted.attempts.borrow(), 1);
                // Attempts land at the cumulative backoff instants.
                for (elapsed_s, expected) in [
                    (1, 2),
                    (2, 3),
                    (4, 4),
                    (7, 5),
                    (12, 6),
                    (20, 7),
                    (33, 8),
                    (54, 9),
                ] {
                    sim.advance_to(elapsed_s * 1_000_000_000);
                    settle().await;
                    assert_eq!(
                        *scripted.attempts.borrow(),
                        expected,
                        "attempt count at t={elapsed_s}s"
                    );
                }
                // Exhausted: no tenth attempt, however much time passes.
                sim.advance_to(1_000_000_000_000);
                settle().await;
                assert_eq!(*scripted.attempts.borrow(), 9);
                let Err(EngineError::Api(outcome)) = request.await.expect("request task") else {
                    panic!("the exhausted failure escalated");
                };
                assert_eq!(outcome.code, 503);
            })
            .await;
    }
}
