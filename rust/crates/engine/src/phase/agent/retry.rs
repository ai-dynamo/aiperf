// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cancellation-aware retries of physical requests within one logical model call.
//!
//! Every enabled policy has a finite physical-trial bound in addition to wall
//! and cancellation. Profile defaults to one try; eval resolves its explicit
//! retry policy. Backoff is seeded and bounded to 4–15 seconds; Retry-After is a
//! lower bound, never clamped to the backoff ceiling.

use std::cell::Cell;
use std::rc::Rc;
use std::time::UNIX_EPOCH;

use crate::kernel::agent::model::ModelCallOutcome;
use aiperf_core::clock::ClockDeadline;
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::measure::DispatchFailure;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;

use crate::phase::agent::client::ScheduledModelClient;
use aiperf_workloads::multiturn::AuthoredTurn;
use aiperf_workloads::scheduling::session::TurnWaitError;

const MIN_BACKOFF_NS: i64 = 4_000_000_000;
const MAX_BACKOFF_NS: i64 = 15_000_000_000;

type RetrySettlement = (IssuedCredit, TurnDispatchOutcome, Option<i64>);

pub(super) enum RetryWaitError {
    Turn(TurnWaitError),
    Cancelled { source: CancelSource },
}

impl RetryWaitError {
    pub(super) fn into_outcome(self) -> ModelCallOutcome {
        match self {
            Self::Turn(TurnWaitError::Refused(reason)) => ModelCallOutcome::Refused { reason },
            Self::Turn(TurnWaitError::Aborted) => ModelCallOutcome::Aborted,
            Self::Turn(TurnWaitError::SettlementLost) => ModelCallOutcome::SettlementLost,
            Self::Cancelled { source } => ModelCallOutcome::Cancelled { source },
        }
    }
}

fn wait_fits_wall(wait_ns: i64, deadline: Option<&ClockDeadline>) -> bool {
    deadline.is_none_or(|deadline| {
        deadline
            .remaining_ns()
            .is_some_and(|remaining| wait_ns >= 0 && (wait_ns as u64) < remaining)
    })
}

fn transient(failure: DispatchFailure, has_content: bool) -> bool {
    match failure {
        DispatchFailure::Transport {
            kind: ErrorKind::Http,
            status: Some(429 | 500..=599),
        } => true,
        DispatchFailure::Transport {
            kind:
                ErrorKind::Connect | ErrorKind::Other | ErrorKind::Timeout | ErrorKind::SendTimeout,
            status: None | Some(200..=299),
        } => !has_content,
        // A clean end-of-stream before the provider's terminal lifecycle
        // event with no observed output is the same physical event as a
        // pre-content 2xx transport failure: nothing billable was observed,
        // and the partial stream never became a message, so no tool effect
        // can replay. Once any paid-prefix evidence exists — a timing witness,
        // canonical captured output (text/reasoning/tool fragment), or
        // positive provider-reported output usage — the measurement-honesty
        // principle holds: never retried. Frame-level lifecycle and decoding
        // violations (`MalformedStream`) are deterministic and stay
        // non-transient either way.
        DispatchFailure::StreamTruncated => !has_content,
        _ => false,
    }
}

/// Paid-prefix evidence for the retry gate: a first-token or content timing
/// witness, canonical output captured per frame (text, reasoning, or a
/// tool-call fragment — latched before finalization, so it survives the
/// truncation that discards the message), or positive provider-reported
/// output usage (billed generation can be real even when nothing canonical
/// was emitted, e.g. hidden reasoning). The usage witness is the capture's
/// sticky per-frame latch: the last-wins usage fold and the u32 metric
/// narrowing can erase a positive report from the settled outcome, never
/// from the latch. Usage of zero and absent usage are not evidence: a
/// start-only stream may still retry.
fn observed_content(
    first_token_ns: Option<i64>,
    last_content_ns: Option<i64>,
    completion_tokens: Option<u64>,
    capture: &aiperf_core::model::exchange::measure::ChatCapture,
) -> bool {
    first_token_ns.is_some()
        || last_content_ns.is_some()
        || capture.canonical_output_observed
        || capture.positive_output_usage_observed
        || completion_tokens.is_some_and(|tokens| tokens > 0)
}

/// The backoff wait for one physical retry: an exponential base (4 s, 8 s,
/// then the 15 s ceiling) plus a seeded uniform jitter a full base wide —
/// `[base, 2·base]` before the ceiling clamp. The derivation is pure in
/// `(seed, retry)`: `seed` is the logical call's seed (the session's policy
/// seed mixed with the call index), and the policy seed itself carries the
/// trial identity, so concurrent trials of one task draw independent
/// waits instead of re-issuing in lockstep on a shared 429. At the ceiling
/// the spread collapses to exactly `MAX_BACKOFF_NS` (the base is already
/// clamped), the documented 4–15 s bound.
fn backoff_ns(retry: u32, seed: u64) -> i64 {
    let base = MIN_BACKOFF_NS
        .saturating_mul(1_i64.checked_shl(retry.min(2)).unwrap_or(i64::MAX))
        .min(MAX_BACKOFF_NS);
    let ceiling = base.saturating_mul(2).min(MAX_BACKOFF_NS);
    let jitter = aiperf_core::rng::derive_seed_parts(&[
        b"agent.retry.backoff\0",
        &seed.to_be_bytes(),
        &retry.to_be_bytes(),
    ]);
    base + (jitter % (ceiling - base + 1) as u64) as i64
}

fn retry_after_ns(value: &str, now_ns: i64, anchor: Option<UtcMonotonicAnchor>) -> Option<i64> {
    let value = value.trim();
    if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) {
        return value.parse::<i64>().ok()?.checked_mul(1_000_000_000);
    }
    let date = httpdate::parse_http_date(value).ok()?;
    let date_ns = i64::try_from(date.duration_since(UNIX_EPOCH).ok()?.as_nanos()).ok()?;
    let anchor = anchor?;
    let utc_now = anchor
        .utc_ns
        .checked_add(now_ns.checked_sub(anchor.monotonic_ns)?)?
        .checked_sub(anchor.uncertainty_ns)?;
    Some(date_ns.checked_sub(utc_now)?.max(0))
}

impl ScheduledModelClient<'_> {
    fn retry_cancel_source(&self) -> Option<CancelSource> {
        self.abort.source().or_else(|| {
            self.stop.source().map(|source| {
                if source == CancelSource::Parent {
                    CancelSource::PhaseEnd
                } else {
                    source
                }
            })
        })
    }

    pub(super) async fn issue_with_retry(
        &self,
        make_turn: impl Fn() -> AuthoredTurn,
        call_index: u32,
    ) -> Result<RetrySettlement, RetryWaitError> {
        let policy = self.retry_policy.get();
        let clock = self.runtime.clock();
        let mut seed = None;
        let mut anchor = None;
        let mut previous = None;
        let mut last_failure: Option<RetrySettlement> = None;
        let mut retry = 0_u32;
        loop {
            if let Some(source) = self.retry_cancel_source() {
                return Err(RetryWaitError::Cancelled { source });
            }
            if self
                .retry_deadline
                .borrow()
                .as_ref()
                .is_some_and(|deadline| deadline.remaining_ns().is_none())
            {
                return Err(RetryWaitError::Cancelled {
                    source: CancelSource::WallTime,
                });
            }
            let first_token = Rc::new(Cell::new(None));
            let handler = first_token.clone();
            self.allowance_admitted_ns.set(None);
            let allowance_admission = self.allowance_clock.borrow().as_ref().map(|clock| {
                aiperf_workloads::scheduling::admission::AllowanceAdmission {
                    clock: clock.clone(),
                    stamp: self.allowance_admitted_ns.clone(),
                }
            });
            let issued = self
                .runtime
                .issue_agent_turn_and_wait(
                    self.guard,
                    make_turn(),
                    self.abort.token(),
                    Box::new(move |ttft_ns| handler.set(Some(ttft_ns))),
                    aiperf_workloads::scheduling::admission::AgentTurnContext {
                        retry_of: previous,
                        allowance_admission,
                        persistence_binding: self
                            .persistence
                            .clone()
                            .map(|scope| (scope, call_index)),
                    },
                    true,
                )
                .await;
            let (credit, outcome) = match issued {
                Ok(settled) => settled,
                Err(error @ TurnWaitError::Refused(_)) => {
                    if let Some(source) = self.retry_cancel_source() {
                        return Err(RetryWaitError::Cancelled { source });
                    }
                    if self.runtime.has_phase_ended() {
                        return Err(RetryWaitError::Cancelled {
                            source: CancelSource::PhaseEnd,
                        });
                    }
                    // This logical call may already have issued a request. Do not
                    // turn a paid call into the runner's turn-zero NotStarted refusal.
                    return last_failure.ok_or(RetryWaitError::Turn(error));
                }
                Err(error) => return Err(RetryWaitError::Turn(error)),
            };
            // Every issued request's UUID — including this trial, which a
            // later retry may supersede — was bound to this logical call's
            // registered producer identity at issuance (before settlement), so
            // a pre-cut row stays proven even when a later cut lands before
            // settlement and an aborted trial stays proven too.
            let Some(capture) = outcome.chat_capture.as_ref() else {
                return Ok((credit, outcome, first_token.get()));
            };
            let Some(failure) = capture.failure else {
                return Ok((credit, outcome, first_token.get()));
            };
            if retry >= policy.max_attempts.get() - 1
                || !transient(
                    failure,
                    observed_content(
                        first_token.get(),
                        outcome.last_content_ns,
                        outcome.completion_tokens,
                        capture,
                    ),
                )
            {
                return Ok((credit, outcome, first_token.get()));
            }
            let seed = *seed.get_or_insert_with(|| {
                aiperf_core::rng::derive_seed_parts(&[
                    b"agent.retry.call\0",
                    &policy.seed.to_be_bytes(),
                    &call_index.to_be_bytes(),
                ])
            });
            let mut wait = backoff_ns(retry, seed);
            let retry_anchor = if capture.retry_after.is_some() {
                *anchor.get_or_insert_with(|| clock.capture_utc_anchor(None, 1_000_000_000).ok())
            } else {
                None
            };
            let now = clock.now_ns();
            if let Some(value) = capture.retry_after.as_deref() {
                let Some(required) = retry_after_ns(value, now, retry_anchor) else {
                    // Refuse the retry, retaining the original failure and record.
                    return Ok((credit, outcome, first_token.get()));
                };
                wait = wait.max(required);
            }
            if now.checked_add(wait).is_none()
                || !wait_fits_wall(wait, self.retry_deadline.borrow().as_ref())
            {
                return Ok((credit, outcome, first_token.get()));
            }
            tokio::select! {
                biased;
                () = self.abort.cancelled() => return Err(RetryWaitError::Cancelled {
                    source: self.abort.source().unwrap_or(CancelSource::PhaseEnd),
                }),
                () = self.stop.cancelled() => return Err(RetryWaitError::Cancelled {
                    source: self.retry_cancel_source().unwrap_or(CancelSource::PhaseEnd),
                }),
                () = clock.clone().sleep(wait) => {},
            }
            previous = Some(credit.turn_uuid);
            last_failure = Some((credit, outcome, first_token.get()));
            retry = retry.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_witnesses_wall_equality_and_anchor_uncertainty_are_conservative() {
        let empty_capture = aiperf_core::model::exchange::measure::ChatCapture::default();
        for (first, last, expected) in [
            (None, None, false),
            (Some(0), None, true),
            (None, Some(0), true),
            (Some(0), Some(0), true),
        ] {
            assert_eq!(
                observed_content(first, last, None, &empty_capture),
                expected
            );
        }
        // Canonical captured output is paid-prefix evidence on its own.
        let captured_output = aiperf_core::model::exchange::measure::ChatCapture {
            canonical_output_observed: true,
            ..Default::default()
        };
        assert!(observed_content(None, None, None, &captured_output));
        // The sticky usage latch is paid-prefix evidence on its own: it
        // survives the metric fold/narrowing that can erase the settled
        // outcome's usage.
        let usage_observed = aiperf_core::model::exchange::measure::ChatCapture {
            positive_output_usage_observed: true,
            ..Default::default()
        };
        assert!(observed_content(None, None, None, &usage_observed));
        // Positive provider-reported output usage blocks retry even with no
        // canonical content or timing witness; zero or absent usage may retry.
        assert!(observed_content(None, None, Some(5), &empty_capture));
        assert!(!observed_content(None, None, Some(0), &empty_capture));
        assert!(!observed_content(None, None, None, &empty_capture));
        let deadline = ClockDeadline::start(Rc::new(aiperf_core::clock::SimClock::new()), 100);
        assert!(wait_fits_wall(99, Some(&deadline)));
        assert!(!wait_fits_wall(100, Some(&deadline)));
        assert!(!wait_fits_wall(101, Some(&deadline)));
        assert!(wait_fits_wall(i64::MAX, None));
        let date = httpdate::parse_http_date("Sun, 06 Nov 1994 08:49:37 GMT").unwrap();
        let utc_ns = i64::try_from(date.duration_since(UNIX_EPOCH).unwrap().as_nanos()).unwrap();
        let anchor = UtcMonotonicAnchor::new(utc_ns, 100, 2_000_000_000).unwrap();
        assert_eq!(
            retry_after_ns("Sun, 06 Nov 1994 08:49:47 GMT", 100, Some(anchor)),
            Some(12_000_000_000)
        );
    }

    #[test]
    fn retry_fit_retains_the_phase_clock_after_confirmed_suspension() {
        use aiperf_core::clock::SimClock;
        use aiperf_core::clock::budget::BudgetClock;
        use aiperf_core::clock::budget::BudgetPauseSource;
        use std::sync::{
            Arc,
            atomic::{AtomicI64, Ordering},
        };

        struct Pauses(AtomicI64);
        impl BudgetPauseSource for Pauses {
            fn excluded_ns(&self) -> i64 {
                self.0.load(Ordering::Acquire)
            }
        }
        let real = Rc::new(SimClock::new());
        let pauses = Arc::new(Pauses(AtomicI64::new(0)));
        let budget = BudgetClock::new(real.clone(), pauses.clone());
        let deadline = ClockDeadline::start(budget, 100);
        real.advance_to(90);
        pauses.0.store(80, Ordering::Release);
        assert!(wait_fits_wall(80, Some(&deadline)));
        assert!(!wait_fits_wall(90, Some(&deadline)));
        real.advance_to(180);
        assert!(!wait_fits_wall(0, Some(&deadline)));
    }

    #[test]
    fn transient_status_and_transport_matrix() {
        for status in [429, 500, 502, 503, 599] {
            assert!(transient(
                DispatchFailure::Transport {
                    kind: ErrorKind::Http,
                    status: Some(status)
                },
                false
            ));
        }
        for status in [400, 401, 403, 404, 408, 422, 499, 600] {
            assert!(!transient(
                DispatchFailure::Transport {
                    kind: ErrorKind::Http,
                    status: Some(status)
                },
                false
            ));
        }
        for kind in [
            ErrorKind::Connect,
            ErrorKind::Other,
            ErrorKind::Timeout,
            ErrorKind::SendTimeout,
        ] {
            for status in [None, Some(200), Some(204), Some(299)] {
                assert!(transient(
                    DispatchFailure::Transport { kind, status },
                    false
                ));
                assert!(!transient(
                    DispatchFailure::Transport { kind, status },
                    true
                ));
            }
            for status in [401, 403, 429, 500] {
                assert!(!transient(
                    DispatchFailure::Transport {
                        kind,
                        status: Some(status)
                    },
                    false
                ));
            }
        }
        for failure in [
            DispatchFailure::ContextOverflow,
            DispatchFailure::MalformedStream,
            DispatchFailure::TooManyToolCalls,
        ] {
            assert!(!transient(failure, false));
        }
        // A frame-level violation is never transient, with or without content.
        for has_content in [false, true] {
            assert!(!transient(DispatchFailure::MalformedStream, has_content));
        }
        // A clean-EOF truncation retries only before any content witness.
        assert!(transient(DispatchFailure::StreamTruncated, false));
        assert!(!transient(DispatchFailure::StreamTruncated, true));
    }

    #[test]
    fn exponential_jitter_has_explicit_bounds() {
        for retry in 0..100 {
            let minimum = [4_000_000_000, 8_000_000_000, MAX_BACKOFF_NS][retry.min(2) as usize];
            for seed in [0, 1, 987654321, u64::MAX] {
                let wait = backoff_ns(retry, seed);
                let ceiling = minimum.saturating_mul(2).min(MAX_BACKOFF_NS);
                assert!((minimum..=ceiling).contains(&wait));
            }
        }
    }

    #[test]
    fn backoff_jitter_is_deterministic_and_spreads_across_attempt_seeds() {
        // The trial identity reaches `seed` through the policy derivation
        // (eval-run-plan's `ModelRetrySeedCoordinate`; the profile plan's session
        // ordinal): identical inputs stay deterministic, and distinct trial
        // identities spread the wait across the full-base jitter window so
        // concurrent trials of one task do not re-issue in lockstep.
        // Below the clamped base (retries 0 and 1) the jitter window is a
        // full base wide and seeds spread across it.
        for retry in 0..2_u32 {
            assert_eq!(
                backoff_ns(retry, 42),
                backoff_ns(retry, 42),
                "identical inputs stay deterministic"
            );
            let distinct: std::collections::BTreeSet<i64> = (0..16_u64)
                .map(|attempt_seed| backoff_ns(retry, attempt_seed))
                .collect();
            assert!(
                distinct.len() > 1,
                "retry {retry}: distinct attempt seeds must spread the jitter"
            );
        }
        // The ceiling collapse is deliberate: at the clamped base every seed
        // waits exactly MAX_BACKOFF_NS.
        for seed in [0_u64, 1, 42, u64::MAX] {
            assert_eq!(backoff_ns(2, seed), MAX_BACKOFF_NS);
        }
    }

    #[test]
    fn retry_after_numeric_http_dates_and_refusals() {
        let date = httpdate::parse_http_date("Sun, 06 Nov 1994 08:49:37 GMT").unwrap();
        let utc_ns = i64::try_from(date.duration_since(UNIX_EPOCH).unwrap().as_nanos()).unwrap();
        let anchor = UtcMonotonicAnchor::new(utc_ns, 100, 0).unwrap();
        assert_eq!(retry_after_ns("12", 100, None), Some(12_000_000_000));
        assert_eq!(retry_after_ns("0", 100, None), Some(0));
        for date in [
            "Sun, 06 Nov 1994 08:49:47 GMT",
            "Sunday, 06-Nov-94 08:49:47 GMT",
            "Sun Nov  6 08:49:47 1994",
        ] {
            assert_eq!(
                retry_after_ns(date, 100, Some(anchor)),
                Some(10_000_000_000)
            );
        }
        assert_eq!(
            retry_after_ns("Sun, 06 Nov 1994 08:49:37 GMT", 101, Some(anchor)),
            Some(0)
        );
        for value in ["", "tomorrow", "-1", "1.5", "18446744073709551615", "1, 2"] {
            assert_eq!(retry_after_ns(value, 100, Some(anchor)), None);
        }
        assert_eq!(
            retry_after_ns("Sun, 06 Nov 1994 08:49:47 GMT", 100, None),
            None
        );
    }
}
