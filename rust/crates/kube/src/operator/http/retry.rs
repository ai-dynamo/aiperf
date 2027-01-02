// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exponential backoff with jitter for transient failures.
//!
//! The port of `retry_with_backoff` in the Python AIPerf operator,
//! narrowed to what the HTTP surfaces need: the retryable error class is a
//! caller-supplied predicate instead of Python's fixed exception tuple, the
//! sleep routes through the injected [`Clock`], and the ±20% jitter is an
//! injected source so tests can pin the delays.
//!
//! Python semantics preserved exactly:
//!
//! - the first call is not delayed; `max_retries` *retries* follow the first
//!   failure (`max_retries + 1` attempts total);
//! - only errors the predicate accepts are retried — anything else propagates
//!   immediately, without sleeping;
//! - the delay is jittered per attempt (`delay * uniform(0.8, 1.2)`), slept,
//!   and only then grown (`delay = min(delay * multiplier, max_delay)`);
//! - the final attempt's error propagates unchanged.

use std::future::Future;
use std::rc::Rc;

use aiperf_core::clock::Clock;

/// The retry tunables — `retry_with_backoff`'s Python keyword arguments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Backoff {
    /// Maximum number of retry attempts after the first failure.
    pub max_retries: u32,
    /// Seconds to wait before the first retry.
    pub initial_delay: f64,
    /// Maximum backoff cap in seconds.
    pub max_delay: f64,
    /// Multiplier applied to the delay after each retry.
    pub backoff_multiplier: f64,
}

impl Default for Backoff {
    /// The Python keyword defaults (`max_retries=3, initial_delay=2.0,
    /// max_delay=30.0, backoff_multiplier=2.0`).
    fn default() -> Self {
        Self {
            max_retries: 3,
            initial_delay: 2.0,
            max_delay: 30.0,
            backoff_multiplier: 2.0,
        }
    }
}

/// The default jitter source: `uniform(0.8, 1.2)` from the thread-local
/// entropy pool, matching Python's unseeded `random.uniform`.
///
/// The jitter is deliberately not seeded: the Python operator's global
/// `random` is unseeded in production too, so no fixture may pin the exact
/// delay — tests inject a constant factor instead.
pub fn entropy_jitter() -> impl FnMut() -> f64 {
    use rand::Rng as _;
    move || rand::rng().random_range(0.8..1.2)
}

/// Retry `operation` with exponential backoff and jitter.
///
/// `is_retryable` plays the role of Python's fixed
/// `except (TimeoutError, ApiException, aiohttp.ClientError, ConnectionError,
/// OSError)` tuple: an error it rejects propagates immediately. The debug log
/// line keeps the Python shape (`"<description> attempt N/M failed, retrying
/// in Xs"`).
///
/// # Errors
///
/// Returns the final attempt's error once `policy.max_retries` retries are
/// exhausted, or the first non-retryable error.
pub async fn retry_with_backoff<T, E, F, Fut, R, J>(
    clock: &Rc<dyn Clock>,
    mut operation: F,
    policy: Backoff,
    description: &str,
    is_retryable: R,
    mut jitter: J,
) -> Result<T, E>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, E>>,
    R: Fn(&E) -> bool,
    J: FnMut() -> f64,
{
    let mut delay = policy.initial_delay;
    // The final attempt (`attempt == max_retries`) always returns.
    let mut next_attempt = 0;
    loop {
        let attempt = next_attempt;
        next_attempt += 1;
        match operation().await {
            Ok(value) => return Ok(value),
            Err(error) => {
                if !is_retryable(&error) || attempt >= policy.max_retries {
                    return Err(error);
                }
                let jittered_delay = delay * jitter();
                tracing::debug!(
                    "{description} attempt {}/{} failed, retrying in {jittered_delay:.1}s",
                    attempt + 1,
                    policy.max_retries + 1,
                );
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let sleep_ns = (jittered_delay * 1e9).min(i64::MAX as f64).max(0.0) as i64;
                clock.clone().sleep(sleep_ns).await;
                delay = (delay * policy.backoff_multiplier).min(policy.max_delay);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// A clock that records its sleeps instead of waiting, so the delay
    /// sequence is asserted exactly without a time driver.
    struct RecordingClock {
        sleeps: std::cell::RefCell<Vec<i64>>,
    }

    impl Clock for RecordingClock {
        fn now_ns(&self) -> i64 {
            0
        }

        fn sleep(self: Rc<Self>, duration_ns: i64) -> std::pin::Pin<Box<dyn Future<Output = ()>>> {
            self.sleeps.borrow_mut().push(duration_ns);
            Box::pin(std::future::ready(()))
        }

        fn is_virtual(&self) -> bool {
            true
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    fn recording_clock() -> Rc<RecordingClock> {
        Rc::new(RecordingClock {
            sleeps: std::cell::RefCell::new(Vec::new()),
        })
    }

    fn policy(max_retries: u32, initial_delay: f64) -> Backoff {
        Backoff {
            max_retries,
            initial_delay,
            ..Backoff::default()
        }
    }

    #[tokio::test]
    async fn success_on_first_attempt_never_sleeps() {
        let clock = recording_clock();
        let result: Result<i64, &str> = retry_with_backoff(
            &(clock.clone() as Rc<dyn Clock>),
            || async { Ok(7) },
            policy(3, 0.5),
            "op",
            |_| true,
            || 1.0,
        )
        .await;
        assert_eq!(result, Ok(7));
        assert!(clock.sleeps.borrow().is_empty());
    }

    #[tokio::test]
    async fn retries_then_succeeds_with_python_delay_sequence() {
        let clock = recording_clock();
        let attempts = Cell::new(0_u32);
        let result: Result<(), &str> = retry_with_backoff(
            &(clock.clone() as Rc<dyn Clock>),
            || async {
                attempts.set(attempts.get() + 1);
                if attempts.get() < 3 {
                    Err("boom")
                } else {
                    Ok(())
                }
            },
            policy(3, 0.5),
            "GET http://x/api/progress",
            |_| true,
            || 1.0, // pinned jitter: delay as computed
        )
        .await;
        assert!(result.is_ok());
        assert_eq!(attempts.get(), 3);
        // delay sleeps at 0.5 then 1.0 (grown *after* the sleep).
        assert_eq!(
            *clock.sleeps.borrow(),
            vec![500_000_000_i64, 1_000_000_000_i64]
        );
    }

    #[tokio::test]
    async fn exhausts_and_returns_the_final_error() {
        let clock = recording_clock();
        let result: Result<(), u32> = retry_with_backoff(
            &(clock.clone() as Rc<dyn Clock>),
            || async { Err(1_u32) },
            policy(2, 1.0),
            "op",
            |_| true,
            || 1.0,
        )
        .await;
        assert_eq!(result, Err(1));
        // 3 attempts total: sleeps after attempts 1 and 2 only.
        assert_eq!(
            *clock.sleeps.borrow(),
            vec![1_000_000_000_i64, 2_000_000_000_i64]
        );
    }

    #[tokio::test]
    async fn non_retryable_error_propagates_immediately() {
        let clock = recording_clock();
        let attempts = Cell::new(0_u32);
        let result: Result<(), u32> = retry_with_backoff(
            &(clock.clone() as Rc<dyn Clock>),
            || async {
                attempts.set(attempts.get() + 1);
                Err(attempts.get())
            },
            policy(5, 1.0),
            "op",
            |error| *error != 2, // the second failure is not retryable
            || 1.0,
        )
        .await;
        assert_eq!(result, Err(2));
        assert_eq!(attempts.get(), 2);
        assert_eq!(*clock.sleeps.borrow(), vec![1_000_000_000_i64]);
    }

    #[tokio::test]
    async fn delay_is_capped_at_max_delay() {
        let clock = recording_clock();
        let _: Result<(), u32> = retry_with_backoff(
            &(clock.clone() as Rc<dyn Clock>),
            || async { Err(0_u32) },
            Backoff {
                max_retries: 4,
                initial_delay: 10.0,
                max_delay: 15.0,
                backoff_multiplier: 2.0,
            },
            "op",
            |_| true,
            || 1.0,
        )
        .await;
        // 10, 15 (capped from 20), 15, 15.
        assert_eq!(
            *clock.sleeps.borrow(),
            vec![
                10_000_000_000_i64,
                15_000_000_000_i64,
                15_000_000_000_i64,
                15_000_000_000_i64,
            ]
        );
    }

    #[tokio::test]
    async fn jitter_scales_the_slept_delay() {
        let clock = recording_clock();
        let _: Result<(), u32> = retry_with_backoff(
            &(clock.clone() as Rc<dyn Clock>),
            || async { Err(0_u32) },
            policy(1, 1.0),
            "op",
            |_| true,
            || 0.8, // uniform(0.8, 1.2) lower bound
        )
        .await;
        assert_eq!(*clock.sleeps.borrow(), vec![800_000_000_i64]);
    }
}
