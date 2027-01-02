// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clock-native load-generation timing plane.
//!
//! Time is injected as integer nanoseconds or read through
//! [`aiperf_core::clock::Clock`]. No policy reads wall time directly, so the same code
//! drives online and virtual execution.
//!
//! The seam is eleven trait families, each with at least one concrete impl:
//! - [`arrival`] — first-arrival target and re-anchor policy ([`FirstArrival`] / [`WhenBehind`]),
//! - [`cancellation`] — per-request disconnect decisions ([`CancellationPolicy`]),
//! - `intervals` — inter-arrival distribution (`IntervalGenerator`),
//! - [`phase`] — lifecycle, progress, execution, and multi-phase orchestration,
//! - [`ramping`] — clock-driven value ramps ([`RampStrategy`] / [`RampDriver`]),
//! - [`rate_series`] — rate-ramp progression series driving the ramp loop,
//! - [`scheduler`] — phase-local task scheduler (`LocalTaskScheduler`),
//! - `slots` — concurrency admission (`SlotPool`, debt-drain-capable),
//! - [`stop`] — run-termination bounds ([`StopCondition`] / [`StopChecker`]),
//! - [`url_selection`] — endpoint selection ([`UrlSelector`]),
//! - [`user_centric`] — per-user session schedule math ([`plan_user_centric`]).

use aiperf_core::env::parse_oracle_float;

pub mod arrival;
pub mod cancellation;
pub mod phase;
pub mod ramping;
pub mod rate_series;
pub mod replay_idle;
pub mod scheduler;
pub mod stop;
pub mod url_selection;
pub mod user_centric;

pub use arrival::{FirstArrival, WhenBehind, next_arrival_target};
pub use cancellation::{BernoulliFixedDelay, CancellationPolicy, CancellationPolicyError, Phase};
pub use phase::{
    CANCEL_DRAIN_TIMEOUT_ENV, ClockPhaseOrchestrator, ClockPhaseRunner, ClockPhaseRunnerFactory,
    CompletionStall, CompletionStallConfig, CompletionStallWatchdog, ConsolePhaseObserver,
    DEFAULT_CANCEL_DRAIN_TIMEOUT_NS, DISABLED_PROGRESS_INTERVAL_NS, GracePeriod, LocalPhaseFuture,
    NoopPhaseExecution, NoopPhaseExecutionFactory, NoopPhaseObserver, PhaseArrival,
    PhaseBranchStats, PhaseCompletionReason, PhaseConfig, PhaseConfigError, PhaseContext,
    PhaseEvent, PhaseEventKind, PhaseExecution, PhaseExecutionError, PhaseExecutionFactory,
    PhaseKind, PhaseLifecycle, PhaseLifecycleError, PhaseLifecycleSnapshot, PhaseLiveCounters,
    PhaseLiveCountersSnapshot, PhaseObserver, PhaseOrchestrator, PhaseOrchestratorError,
    PhaseProgress, PhaseProgressCounters, PhaseProgressError, PhaseReturn, PhaseReturnOutcome,
    PhaseRunError, PhaseRunner, PhaseRunnerFactory, PhaseSend, PhaseSendOutcome, PhaseState,
    PhaseStats, ProgressStallConfig, ProgressStallSnapshot, ProgressStallWatchdog,
    RecordingPhaseObserver, ReleasedStuckSlots, RetireError, RetireOutcome, RunAbort,
    RunAbortReason, ScheduledPhaseController, SessionEnd, SessionRetirement, StreamProgressSample,
    cancel_drain_timeout_override_ns, oracle_seconds_left,
};
pub use phase::{drive_phases, drive_phases_with_cancellation};
pub use ramping::{
    ExponentialRamp, LinearRamp, PoissonRamp, RampConfigError, RampCurve, RampDriver, RampHandle,
    RampStrategy, RampTaskError, RamperConfig, ramp_strategy,
};
pub use stop::{RunState, SharedRunState, StopChecker, StopCondition, StopConfig};
pub use url_selection::{RoundRobinUrlSelector, UrlSelectionError, UrlSelector};
pub use user_centric::{InitialUser, UserCentricPlan, plan_user_centric};

/// Wall-clock period between rate-ramp target recomputations.
///
/// Owned here because `timing::rate_series` drives the ramp loop on it and
/// `timing` cannot depend on `ancillary`, which imports four timing types.
pub const RATE_RAMP_UPDATE_INTERVAL_NS: u64 =
    (DEFAULT_RATE_RAMP_UPDATE_INTERVAL_SECONDS * 1_000_000_000.0) as u64;

/// The oracle's public rate-ramp update-interval override
/// (0.01..=10 seconds, default 0.1), consumed by the rate-ramp and
/// rate-series loops. The native
/// [`RATE_RAMP_UPDATE_INTERVAL_NS`] default matches the oracle's 100ms.
///
/// @env type: f64
/// @env default: const
/// @env description: Update interval in seconds for continuous rate ramping (0.01..=10; default 0.1s = 100ms; Python AIPerf `_TimingSettings.RATE_RAMP_UPDATE_INTERVAL`). Validated at every entry point's startup (profile/config-validate/config-expand/controller/worker-group) regardless of consumption, matching Python AIPerf's `Environment` initialization — except SLURM worker ranks, which skip startup validation; consumed at the rate-series driver spawn seam and the ramp start/cadence wiring. At `config validate` the env check runs before the config file is opened, so an invalid value surfaces before a missing-file error (Python AIPerf reports the missing file first). `config expand` bounded-reads its document first and then runs the same checks, so on a missing file plus an invalid override the two commands report different first errors; both exit 1. Python AIPerf's third read — the high-resolution-pacer threshold in its request-rate timing strategy — is not applicable natively: the native real clock paces sleeps on ns-precision timerfd by default, so no threshold consumer exists.
pub const RATE_RAMP_UPDATE_INTERVAL_ENV: &str = "AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL";
const DEFAULT_RATE_RAMP_UPDATE_INTERVAL_SECONDS: f64 = 0.1;

/// Opt-in switch for the connect-failure admission backoff.
///
/// The pinned oracle has no such backoff, so the default native behavior
/// matches it. Setting this variable to `1` or case-insensitive `true` (no
/// trimming) enables the backoff; any other value, including a non-Unicode
/// value, leaves it disabled. Read per workload construction.
///
/// @env type: bool
/// @env default: const
/// @env description: Opt-in admission backoff after a failed terminal whose transport metadata category is HTTP `connect_error`, WebSocket `connect`, or gRPC `grpc_connect`. Disabled by default because Python AIPerf has no connect-failure issuance backoff and paces the authored rate through repeated connect failures. When enabled, each ordinary request-rate issuer paces new sessions and continuations for 250ms, 500ms, 1s, 2s, 4s, then a 5s ceiling measured from the latest connect-failure completion; a completed request resets the streak, and other error categories neither start nor reset it. While engaged the authored request rate can be under-delivered. Truthy spellings are exactly `1` or case-insensitive `true` with no trimming (`yes`/`on`/whitespace-padded values do NOT count); invalid or non-Unicode values keep it disabled. Fixed-schedule, user-centric, Agent, graph, and distributed-controller issuers are unaffected.
pub const CONNECT_FAILURE_BACKOFF_ENV: &str = "AIPERF_TIMING_CONNECT_FAILURE_BACKOFF";
const DEFAULT_CONNECT_FAILURE_BACKOFF: bool = false;

/// Whether `AIPERF_TIMING_CONNECT_FAILURE_BACKOFF` opts into the backoff.
///
/// Default off: `1` or case-insensitive `true` enables it, and every other
/// value (or a non-Unicode value) leaves the oracle-matching disabled path.
pub fn connect_failure_backoff_enabled() -> bool {
    match aiperf_core::env::read_raw(CONNECT_FAILURE_BACKOFF_ENV) {
        Ok(raw) => connect_failure_backoff_setting(raw.as_deref()),
        Err(_) => DEFAULT_CONNECT_FAILURE_BACKOFF,
    }
}

/// The accepted spellings for [`CONNECT_FAILURE_BACKOFF_ENV`]: exactly `1` or
/// case-insensitive `true`, with no trimming.
fn connect_failure_backoff_setting(raw: Option<&str>) -> bool {
    raw.map_or(DEFAULT_CONNECT_FAILURE_BACKOFF, |value| {
        value == "1" || value.eq_ignore_ascii_case("true")
    })
}

/// Resolve the oracle's rate-ramp update-interval override to clock
/// nanoseconds: `None` when unset (callers keep
/// [`RATE_RAMP_UPDATE_INTERVAL_NS`], the 100ms default matching the oracle);
/// a set `AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL` must be a finite number in
/// the oracle's 0.01..=10 second range, hard-erroring with the variable named
/// otherwise.
pub fn rate_ramp_update_interval_override_ns() -> Result<Option<u64>, TimingEnvError> {
    let raw = aiperf_core::env::read_raw(RATE_RAMP_UPDATE_INTERVAL_ENV).map_err(|error| {
        TimingEnvError::unreadable(
            RATE_RAMP_UPDATE_INTERVAL_ENV,
            error.message(),
            "a finite number in 0.01..=10 seconds",
        )
    })?;
    parse_timing_seconds_override(
        RATE_RAMP_UPDATE_INTERVAL_ENV,
        raw.as_deref(),
        0.01,
        10.0,
        "a finite number in 0.01..=10 seconds",
    )
}

/// Nanoseconds per second, as `f64`, for seconds↔nanoseconds conversions across
/// the timing plane. Single definition so every module rounds against the same
/// constant.
pub(crate) const NANOS_PER_SECOND: f64 = 1_000_000_000.0;

/// A public timing-plane environment override was rejected: the value was not
/// a finite number within the variable's documented range. The error always
/// names the variable exactly once; invalid values are never silently ignored.
///
/// The payload is boxed so embedding this error by value in a caller's error
/// enum stays pointer-sized (clippy's `result_large_err` budget on chains
/// like `CreditRouterError` → `CreditTransportError` → `RetireFailure`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimingEnvError(Box<TimingEnvRejection>);

/// The owned payload of a [`TimingEnvError`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct TimingEnvRejection {
    var: &'static str,
    message: String,
}

impl TimingEnvError {
    /// Build the rejection for `var` carrying `raw`, which must satisfy
    /// `requirement`.
    pub fn rejected(var: &'static str, raw: impl Into<String>, requirement: &'static str) -> Self {
        Self(Box::new(TimingEnvRejection {
            var,
            message: format!("rejected value {:?}; expected {}", raw.into(), requirement),
        }))
    }

    /// Build the read failure for `var`: the environment holds a value that
    /// is not valid Unicode. `detail` comes from [`aiperf_core::env::EnvError::message`]
    /// — never the wrapped error's full `Display`, which already names the
    /// variable and would print it twice — and the accepted-range hint is
    /// retained so the read failure reads like the parse rejection (the same
    /// shape `request_rate.rs`'s non-Unicode catchup error uses).
    pub fn unreadable(
        var: &'static str,
        detail: impl Into<String>,
        requirement: &'static str,
    ) -> Self {
        Self(Box::new(TimingEnvRejection {
            var,
            message: format!("rejected: {}; expected {}", detail.into(), requirement),
        }))
    }
}

impl std::fmt::Display for TimingEnvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let rejection = &*self.0;
        write!(f, "{} {}", rejection.var, rejection.message)
    }
}

impl std::error::Error for TimingEnvError {}

/// Validate every public timing-plane environment override at startup,
/// matching the oracle, whose settings model parses every documented variable
/// at `Environment` initialization regardless of consumption: an invalid value
/// must fail the command even when no ramp, series, or drain wait runs. Values
/// stay lazy — this resolves and discards them; consumers resolve again at
/// their own seams.
pub fn validate_timing_env() -> Result<(), TimingEnvError> {
    phase::cancel_drain_timeout_override_ns()?;
    phase::progress_stall_config()?;
    phase::completion_stall_config()?;
    phase::record_checkpoint_interval_ns()?;
    phase::warmup_progress_log_interval_override_ns()?;
    rate_ramp_update_interval_override_ns()?;
    Ok(())
}

/// Parse a seconds-valued timing override from its raw text: `None` (unset)
/// resolves to `None` so the caller's default stands; a present value must
/// parse as a finite `f64` within `min_seconds..=max_seconds` and rounds once
/// at the seconds→nanoseconds conversion. Everything else is a
/// [`TimingEnvError`] naming `var`.
pub(crate) fn parse_timing_seconds_override(
    var: &'static str,
    raw: Option<&str>,
    min_seconds: f64,
    max_seconds: f64,
    requirement: &'static str,
) -> Result<Option<u64>, TimingEnvError> {
    let Some(raw) = raw else { return Ok(None) };
    let rejected = || TimingEnvError::rejected(var, raw, requirement);
    let seconds = parse_oracle_float(raw).ok_or_else(rejected)?;
    if !seconds.is_finite() || !(min_seconds..=max_seconds).contains(&seconds) {
        return Err(rejected());
    }
    Ok(Some((seconds * NANOS_PER_SECOND).round() as u64))
}

/// Process isolation for tests that mutate timing environment variables.
#[cfg(test)]
use aiperf_test_support::isolation;

/// Serializes cooperating tests, not arbitrary environment readers.
#[cfg(test)]
pub(crate) static TIMING_ENV_TEST_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Restores values inside an isolated process or cooperating test scope.
#[cfg(test)]
pub(crate) struct TimingEnvRestore(Vec<(&'static str, Option<std::ffi::OsString>)>);

#[cfg(test)]
impl TimingEnvRestore {
    pub(crate) fn capture(names: &[&'static str]) -> Self {
        Self(
            names
                .iter()
                .map(|&name| (name, std::env::var_os(name)))
                .collect(),
        )
    }
}

#[cfg(test)]
impl Drop for TimingEnvRestore {
    fn drop(&mut self) {
        for (name, value) in &self.0 {
            unsafe {
                match value {
                    Some(value) => std::env::set_var(name, value),
                    None => std::env::remove_var(name),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VAR: &str = "AIPERF_TIMING_TEST_SECONDS";
    const REQ: &str = "a finite number in 1..=300 seconds";

    #[test]
    fn unset_override_keeps_no_value() {
        assert_eq!(
            parse_timing_seconds_override(VAR, None, 1.0, 300.0, REQ),
            Ok(None)
        );
    }

    #[test]
    fn override_rounds_once_at_the_seconds_conversion() {
        assert_eq!(
            parse_timing_seconds_override(VAR, Some("60"), 1.0, 300.0, REQ),
            Ok(Some(60_000_000_000))
        );
        assert_eq!(
            parse_timing_seconds_override(VAR, Some(" 1.5 "), 1.0, 300.0, REQ),
            Ok(Some(1_500_000_000))
        );
        assert_eq!(
            parse_timing_seconds_override(VAR, Some("0.0000000015"), 0.0, 300.0, REQ),
            Ok(Some(2))
        );
    }

    #[test]
    fn override_accepts_the_documented_bounds_inclusively() {
        assert_eq!(
            parse_timing_seconds_override(VAR, Some("1"), 1.0, 300.0, REQ).unwrap(),
            Some(1_000_000_000)
        );
        assert_eq!(
            parse_timing_seconds_override(VAR, Some("300"), 1.0, 300.0, REQ).unwrap(),
            Some(300_000_000_000)
        );
        assert_eq!(
            parse_timing_seconds_override(VAR, Some("0.01"), 0.01, 10.0, REQ).unwrap(),
            Some(10_000_000)
        );
        assert_eq!(
            parse_timing_seconds_override(VAR, Some("10"), 0.01, 10.0, REQ).unwrap(),
            Some(10_000_000_000)
        );
    }

    #[test]
    fn invalid_overrides_hard_error_naming_the_variable() {
        for raw in [
            "abc", "", "nan", "NaN", "inf", "-inf", "0.5", "301", "1e400",
        ] {
            let error = parse_timing_seconds_override(VAR, Some(raw), 1.0, 300.0, REQ)
                .expect_err("{raw:?} must be rejected");
            let message = error.to_string();
            assert!(
                message.contains(VAR) && message.contains("1..=300"),
                "rejection must name the variable and the accepted range: {message}"
            );
        }
    }

    /// The oracle's string→float acceptance set, probed live against the Python
    /// oracle (pydantic v2 `float_parsing`): whitespace trimming,
    /// trailing/leading-dot, exponent, sign, and single-underscore forms all
    /// parse; the range check then decides (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[test]
    fn override_accepts_the_oracles_float_spellings() {
        for (raw, expected_ns) in [
            ("1_0", 10_000_000_000),
            ("0.0_1", 10_000_000),
            (" 10 ", 10_000_000_000),
            ("\t10\n", 10_000_000_000),
            ("10.", 10_000_000_000),
            (".5", 500_000_000),
            ("1e1", 10_000_000_000),
            ("1E1", 10_000_000_000),
            ("+10", 10_000_000_000),
            ("1_0.5", 10_500_000_000),
            ("1_.5", 1_500_000_000),
            ("1._5", 1_500_000_000),
            ("+_1", 1_000_000_000),
            ("0_1", 1_000_000_000),
            ("00_1", 1_000_000_000),
            ("1_0_0", 100_000_000_000),
            ("1_e1", 10_000_000_000),
            ("1e_1", 10_000_000_000),
        ] {
            assert_eq!(
                parse_timing_seconds_override(VAR, Some(raw), 0.01, 300.0, REQ),
                Ok(Some(expected_ns)),
                "{raw:?} must parse the way the oracle accepts it"
            );
        }
    }

    /// The same probe's rejection set: doubled/leading/trailing underscores,
    /// underscores with surrounding whitespace (the oracle's underscore path
    /// does not trim), non-numbers, and out-of-range or non-finite values.
    #[test]
    fn override_rejects_the_oracles_rejected_spellings() {
        for raw in [
            "1__0", "1__0.5", "_10", "10_", "1.5_", " 1_0", "1_0 ", "0x10", "", "  ", "1,0", "1e",
            "1e400", "nan", "NaN", "+nan", "inf", "-inf", "Infinity", "infinity", "INF",
        ] {
            assert!(
                parse_timing_seconds_override(VAR, Some(raw), 0.01, 300.0, REQ).is_err(),
                "{raw:?} must be rejected the way the oracle rejects it"
            );
        }
    }

    /// Range discipline still applies to accepted spellings: `1e1_0`
    /// (underscores dropped → `1e10`, i.e. 1e10 s) exceeds every knob's
    /// ceiling exactly as the oracle's `le=300`/`le=10` reject it.
    #[test]
    fn accepted_spelling_still_faces_the_range_check() {
        assert!(parse_timing_seconds_override(VAR, Some("1e1_0"), 1.0, 300.0, REQ).is_err());
        assert!(parse_timing_seconds_override(VAR, Some("1_0.5"), 0.01, 10.0, REQ).is_err());
        assert!(parse_timing_seconds_override(VAR, Some("0.0_1"), 1.0, 300.0, REQ).is_err());
    }

    /// The connect-failure backoff is opt-in with exactly two accepted
    /// spellings; every other value keeps the oracle-matching disabled path.
    #[test]
    fn connect_failure_backoff_accepts_only_one_and_true() {
        for raw in [Some("1"), Some("true"), Some("TRUE"), Some("True")] {
            assert!(connect_failure_backoff_setting(raw), "{raw:?} must opt in");
        }
        for raw in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("yes"),
            Some("on"),
            Some(" 1"),
            Some("1 "),
            Some("tru"),
        ] {
            assert!(
                !connect_failure_backoff_setting(raw),
                "{raw:?} must stay disabled"
            );
        }
    }

    /// A non-Unicode value names the variable exactly once: the wrapped
    /// `EnvError` already carries the name, so the timing wrapper must not
    /// repeat it.
    #[cfg(unix)]
    #[test]
    fn non_unicode_value_names_the_variable_once() {
        use std::os::unix::ffi::OsStrExt;
        if crate::timing::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(non_unicode_value_names_the_variable_once)
            ),
            &[(RATE_RAMP_UPDATE_INTERVAL_ENV, None)],
        ) {
            return;
        }
        unsafe {
            std::env::set_var(
                RATE_RAMP_UPDATE_INTERVAL_ENV,
                std::ffi::OsStr::from_bytes(b"\xff\xfe"),
            )
        };
        let error =
            rate_ramp_update_interval_override_ns().expect_err("a non-Unicode value must fail");
        unsafe { std::env::remove_var(RATE_RAMP_UPDATE_INTERVAL_ENV) };
        let message = error.to_string();
        assert_eq!(
            message.matches(RATE_RAMP_UPDATE_INTERVAL_ENV).count(),
            1,
            "the variable is named exactly once: {message}"
        );
        assert!(message.contains("non-Unicode"), "{message}");
        assert!(
            message.contains("0.01..=10"),
            "the accepted-range hint survives the read-failure path: {message}"
        );
    }
}
