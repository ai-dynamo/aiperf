// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transient results-fetch retry gating and fetch backoff math.
//!
//! Ports `_completion_retry.maybe_raise_for_transient_fetch_failure` (the
//! `CompletedBeforeMonitor` → `ResultsFetchFailed` race fix) and
//! `_completion_retry._claim_age_seconds`, plus the pure arithmetic of the
//! progress-aware fetch loop (`_completion_fetch._update_progress_streak`
//! and its delay progression). The Python original raises
//! `kopf.TemporaryError`; here the gate returns a [`TransientFetchRetry`]
//! directive and the engine lane converts it into a requeue. All wall-clock
//! reads are parameters.

use aiperf_core::kubernetes_contracts::vocabulary::annotations;
use chrono::{DateTime, Utc};
use serde_json::Value;

use crate::operator::handlers::reconcile::claims::MAX_FUTURE_SKEW_SECONDS;
use crate::operator::handlers::reconcile::results_flags::ResultFlags;
use crate::operator::handlers::reconcile::timestamp;
use aiperf_core::cpython_compat::repr::value_is_truthy;

/// Consecutive no-growth fetch attempts before the progress-aware retry loop
/// gives up (`_completion_fetch._NO_PROGRESS_STAGNATION_LIMIT`).
#[cfg(any(test, feature = "test-util"))]
pub const NO_PROGRESS_STAGNATION_LIMIT: u32 = 5;

/// A transient fetch failure young enough to retry: the completion claim is
/// still inside its budget, so the CR must stay non-terminal and the
/// orphan-claim recovery path re-runs completion on the next monitor tick.
#[derive(Clone, Debug, PartialEq)]
pub struct TransientFetchRetry {
    /// The exact message the Python `kopf.TemporaryError` carries.
    pub message: String,
    /// The retry delay (`AIPERF_RESULTS_TRANSIENT_FETCH_RETRY_DELAY_SEC`,
    /// default 5).
    pub delay_seconds: f64,
}

/// The retry-gate settings, which travel together from the operator's
/// `RESULTS` environment group.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransientFetchRetrySettings {
    /// Wall-clock budget measured from the claim timestamp
    /// (`AIPERF_RESULTS_TRANSIENT_FETCH_RETRY_BUDGET_SEC`, default 60; 0
    /// disables the gate).
    pub budget_seconds: f64,
    /// Delay handed to the retry
    /// (`AIPERF_RESULTS_TRANSIENT_FETCH_RETRY_DELAY_SEC`, default 5).
    pub delay_seconds: f64,
}

/// Seconds since the completion claim was stamped, from the CR body or a
/// process-latched timestamp.
///
/// Mirrors `_completion_retry._claim_age_seconds`: the body annotation is
/// consulted first and the fallback (the timestamp this process latched when
/// it won the claim during the same tick, which a read-only snapshot cannot
/// show) is used only when the annotation is absent or falsy. Returns `None`
/// when neither source yields a parsable timestamp — including a truthy
/// non-string annotation, whose Python parse failure must NOT fall through
/// to the latch — so the caller takes the fail-fast path rather than
/// retrying forever on a malformed claim.
#[must_use]
pub fn claim_age_seconds(
    body: &Value,
    fallback_timestamp: Option<&str>,
    now: DateTime<Utc>,
) -> Option<f64> {
    let annotation = body
        .get("metadata")
        .and_then(Value::as_object)
        .and_then(|m| m.get("annotations"))
        .and_then(Value::as_object)
        .and_then(|a| a.get(annotations::COMPLETION_CLAIMED));
    let claim_ts = match annotation {
        Some(value) if value_is_truthy(value) => value.as_str(),
        _ => fallback_timestamp,
    };
    let claim_ts = claim_ts.filter(|ts| !ts.is_empty())?;
    let claimed_at = timestamp::parse_timestamp(claim_ts)?;
    Some(timestamp::elapsed_seconds(now, claimed_at))
}

/// Return a retry directive when the fetch failure looks transient.
///
/// Mirrors `_completion_retry.maybe_raise_for_transient_fetch_failure`. All
/// four gate signals must hold:
///
/// 1. Key export files are still missing and the fetch looks transient:
///    either `flags.has_error` or partial progress (metrics and/or non-key
///    artifacts) without the authoritative exports. `has_partial_progress`
///    is `bool(result.metrics) or bool(result.downloaded)` at the call site.
/// 2. `settings.budget_seconds > 0`
///    (`AIPERF_RESULTS_TRANSIENT_FETCH_RETRY_BUDGET_SEC`; 0 disables).
/// 3. A parsable claim timestamp (`claim_age` is `Some`).
/// 4. Claim age below the budget and no more than `MAX_FUTURE_SKEW_SECONDS`
///    in the future.
///
/// Callers MUST evaluate this BEFORE writing terminal status; otherwise the
/// retry observes an already-`Failed` CR and short-circuits.
#[must_use]
pub fn transient_fetch_retry(
    namespace: &str,
    job_id: &str,
    error: &str,
    flags: &ResultFlags,
    has_partial_progress: bool,
    settings: TransientFetchRetrySettings,
    claim_age: Option<f64>,
) -> Option<TransientFetchRetry> {
    if flags.has_files || (!flags.has_error && !has_partial_progress) {
        return None;
    }
    if settings.budget_seconds <= 0.0 {
        return None;
    }
    let age = claim_age?;
    if !(-MAX_FUTURE_SKEW_SECONDS..settings.budget_seconds).contains(&age) {
        return None;
    }
    let detail = if error.is_empty() { "no detail" } else { error };
    Some(TransientFetchRetry {
        message: format!(
            "transient results fetch failure for {namespace}/{job_id} (claim age {age:.1}s of \
             {:.0}s budget): {detail}; retrying via orphan-claim recovery on next monitor tick",
            settings.budget_seconds
        ),
        delay_seconds: settings.delay_seconds,
    })
}

/// The outcome of one progress observation in the fetch retry loop.
///
/// Mirrors `_completion_fetch._update_progress_streak`; the Python original
/// raises the last fetch exception on stall, which the caller of this port
/// does on [`StreakUpdate::Stalled`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreakUpdate {
    /// On-disk bytes grew; the no-progress streak resets to zero.
    Progress,
    /// No growth; the streak advanced to the carried count.
    Stagnating(u32),
    /// The streak reached the stagnation limit; give up.
    Stalled,
}

/// Advance the no-progress streak for one fetch attempt.
///
/// Progress is defined as `bytes_now > last_bytes`: a file that grows counts
/// as progress; a file that shrinks or disappears does not. Reaching
/// `stagnation_limit` consecutive no-growth attempts stalls the loop.
#[must_use]
pub fn update_progress_streak(
    bytes_now: u64,
    last_bytes: u64,
    streak: u32,
    stagnation_limit: u32,
) -> StreakUpdate {
    if bytes_now > last_bytes {
        return StreakUpdate::Progress;
    }
    let streak = streak.saturating_add(1);
    if streak >= stagnation_limit {
        StreakUpdate::Stalled
    } else {
        StreakUpdate::Stagnating(streak)
    }
}

/// The next fetch backoff delay: `min(delay * multiplier, max_delay)`.
#[must_use]
pub fn next_backoff_delay(
    delay_seconds: f64,
    backoff_multiplier: f64,
    max_delay_seconds: f64,
) -> f64 {
    (delay_seconds * backoff_multiplier).min(max_delay_seconds)
}

/// The uniform-jitter window for one fetch sleep.
///
/// The Python loop sleeps `delay * random.uniform(0.8, 1.2)`; returning the
/// bounds keeps the random draw (and its RNG) with the engine lane while the
/// arithmetic stays deterministic here.
#[must_use]
#[cfg(any(test, feature = "test-util"))]
pub fn jitter_bounds(delay_seconds: f64) -> (f64, f64) {
    (delay_seconds * 0.8, delay_seconds * 1.2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn at(secs: i64, micros: u32) -> DateTime<Utc> {
        DateTime::from_timestamp(secs, micros * 1_000).expect("in range")
    }

    fn flags(has_files: bool, has_error: bool) -> ResultFlags {
        ResultFlags {
            has_metrics: false,
            has_files,
            has_error,
            success: false,
            benchmark_failure: None,
        }
    }

    #[test]
    fn claim_age_seconds_prefers_the_body_annotation() {
        let claimed = timestamp::format_timestamp(at(1_000, 0));
        let body = json!({"metadata": {"annotations": {annotations::COMPLETION_CLAIMED: claimed}}});
        let fallback = timestamp::format_timestamp(at(500, 0));
        let age = claim_age_seconds(&body, Some(&fallback), at(1_012, 340_000));
        assert_eq!(age, Some(12.34));
    }

    #[test]
    fn claim_age_seconds_uses_the_latch_only_for_a_falsy_annotation() {
        let fallback = timestamp::format_timestamp(at(500, 0));
        let now = at(510, 0);
        // Absent annotation.
        assert_eq!(
            claim_age_seconds(&json!({"metadata": {}}), Some(&fallback), now),
            Some(10.0)
        );
        // Empty-string annotation is falsy and falls through to the latch.
        let body = json!({"metadata": {"annotations": {annotations::COMPLETION_CLAIMED: ""}}});
        assert_eq!(claim_age_seconds(&body, Some(&fallback), now), Some(10.0));
        // A truthy non-string annotation fails parsing WITHOUT consulting the latch.
        let body = json!({"metadata": {"annotations": {annotations::COMPLETION_CLAIMED: 5}}});
        assert_eq!(claim_age_seconds(&body, Some(&fallback), now), None);
        // Unparsable, empty, and missing inputs all yield None.
        let body = json!({"metadata": {"annotations": {annotations::COMPLETION_CLAIMED: "x"}}});
        assert_eq!(claim_age_seconds(&body, Some(&fallback), now), None);
        assert_eq!(claim_age_seconds(&json!({}), Some(""), now), None);
        assert_eq!(claim_age_seconds(&json!({}), None, now), None);
    }

    #[test]
    fn transient_fetch_retry_gate_matrix() {
        const SETTINGS: TransientFetchRetrySettings = TransientFetchRetrySettings {
            budget_seconds: 60.0,
            delay_seconds: 5.0,
        };
        let error_flags = flags(false, true);
        // Key files present: never transient.
        assert_eq!(
            transient_fetch_retry(
                "ns",
                "job",
                "boom",
                &flags(true, true),
                true,
                SETTINGS,
                Some(1.0)
            ),
            None
        );
        // No error and no partial progress: hard failure, no retry.
        assert_eq!(
            transient_fetch_retry(
                "ns",
                "job",
                "",
                &flags(false, false),
                false,
                SETTINGS,
                Some(1.0)
            ),
            None
        );
        // Budget disabled.
        let disabled = TransientFetchRetrySettings {
            budget_seconds: 0.0,
            ..SETTINGS
        };
        assert_eq!(
            transient_fetch_retry(
                "ns",
                "job",
                "boom",
                &error_flags,
                false,
                disabled,
                Some(1.0)
            ),
            None
        );
        // No parsable claim timestamp.
        assert_eq!(
            transient_fetch_retry("ns", "job", "boom", &error_flags, false, SETTINGS, None),
            None
        );
        // Claim age at the budget boundary is no longer transient.
        assert_eq!(
            transient_fetch_retry(
                "ns",
                "job",
                "boom",
                &error_flags,
                false,
                SETTINGS,
                Some(60.0)
            ),
            None
        );
        // The future-skew boundary remains transient, but a farther-future
        // claim must fall through to the terminal fetch-failure path.
        assert!(
            transient_fetch_retry(
                "ns",
                "job",
                "boom",
                &error_flags,
                false,
                SETTINGS,
                Some(-60.0)
            )
            .is_some()
        );
        assert_eq!(
            transient_fetch_retry(
                "ns",
                "job",
                "boom",
                &error_flags,
                false,
                SETTINGS,
                Some(-61.0)
            ),
            None
        );
        // Partial progress without an error still qualifies.
        assert!(
            transient_fetch_retry(
                "ns",
                "job",
                "",
                &flags(false, false),
                true,
                SETTINGS,
                Some(1.0)
            )
            .is_some()
        );
    }

    #[test]
    fn transient_fetch_retry_message_is_exact() {
        const SETTINGS: TransientFetchRetrySettings = TransientFetchRetrySettings {
            budget_seconds: 60.0,
            delay_seconds: 5.0,
        };
        let retry = transient_fetch_retry(
            "ns",
            "job",
            "connection refused",
            &flags(false, true),
            false,
            SETTINGS,
            Some(12.34),
        )
        .expect("retry due");
        assert_eq!(
            retry.message,
            "transient results fetch failure for ns/job (claim age 12.3s of 60s budget): \
             connection refused; retrying via orphan-claim recovery on next monitor tick"
        );
        assert_eq!(retry.delay_seconds, 5.0);

        let retry = transient_fetch_retry(
            "ns",
            "job",
            "",
            &flags(false, true),
            false,
            SETTINGS,
            Some(0.0),
        )
        .expect("retry due");
        assert_eq!(
            retry.message,
            "transient results fetch failure for ns/job (claim age 0.0s of 60s budget): \
             no detail; retrying via orphan-claim recovery on next monitor tick"
        );
    }

    #[test]
    fn progress_streak_resets_advances_and_stalls() {
        // Growth resets the streak.
        assert_eq!(
            update_progress_streak(11, 10, 3, NO_PROGRESS_STAGNATION_LIMIT),
            StreakUpdate::Progress
        );
        // No growth (equal or shrinking) advances it.
        assert_eq!(
            update_progress_streak(10, 10, 0, NO_PROGRESS_STAGNATION_LIMIT),
            StreakUpdate::Stagnating(1)
        );
        assert_eq!(
            update_progress_streak(9, 10, 3, NO_PROGRESS_STAGNATION_LIMIT),
            StreakUpdate::Stagnating(4)
        );
        // The fifth consecutive no-progress attempt stalls.
        assert_eq!(
            update_progress_streak(10, 10, 4, NO_PROGRESS_STAGNATION_LIMIT),
            StreakUpdate::Stalled
        );
    }

    #[test]
    fn backoff_delay_grows_to_the_cap() {
        assert_eq!(next_backoff_delay(2.0, 2.0, 30.0), 4.0);
        assert_eq!(next_backoff_delay(20.0, 2.0, 30.0), 30.0);
        assert_eq!(jitter_bounds(2.0), (1.6, 2.4));
    }
}
