// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-phase lifecycle configuration.
//!
//! Workload-specific arrival and dataset
//! knobs remain behind the injected execution strategy rather than becoming a
//! string/enum switch in this policy layer.

use std::error::Error;
use std::fmt::{Display, Formatter};

use serde::{Deserialize, Serialize};

use crate::timing::StopConfig;

/// Default interval between phase-owned progress observations.
pub const DEFAULT_PROGRESS_INTERVAL_NS: i64 = 2_000_000_000;

/// Sentinel `progress_interval_ns` that disables periodic progress observation
/// entirely: the phase emits only its opening and terminal snapshots and
/// schedules no intermediate progress clock event. Required for the offline
/// `execute_pass` single engine, which cannot stop at a finite clock deadline.
pub const DISABLED_PROGRESS_INTERVAL_NS: i64 = i64::MAX;

/// Default bounded wait for cancelled requests to return.
pub const DEFAULT_CANCEL_DRAIN_TIMEOUT_NS: i64 =
    (DEFAULT_CANCEL_DRAIN_TIMEOUT_SECONDS * 1_000_000_000.0) as i64;

/// The oracle's public cancel-drain timeout override
/// (1..=300 seconds, default 10), consumed by the phase runner's drain wait.
/// The native default matches the oracle's.
///
/// @env type: f64
/// @env default: const
/// @env description: Timeout in seconds for waiting for cancelled credits to drain after a phase timeout (1..=300; Python AIPerf `_TimingSettings.CANCEL_DRAIN_TIMEOUT`). Validated at every entry point's startup (profile/config-validate/config-expand/controller/worker-group) regardless of consumption, matching Python AIPerf's `Environment` initialization — except SLURM worker ranks, which skip startup validation; consumed at phase-runner construction, and in distributed runs by the controller's cancel ack/route deadlines (`controller.rs`) and the credit router's cancel-sweep anomaly window (`credit_router.rs`). At `config validate` the env check runs before the config file is opened, so an invalid value surfaces before a missing-file error (Python AIPerf reports the missing file first). `config expand` bounded-reads its document first and then runs the same checks, so on a missing file plus an invalid override the two commands report different first errors; both exit 1.
pub const CANCEL_DRAIN_TIMEOUT_ENV: &str = "AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT";
const DEFAULT_CANCEL_DRAIN_TIMEOUT_SECONDS: f64 = 10.0;

/// Resolve the oracle's cancel-drain timeout override to clock nanoseconds:
/// `None` when unset (callers keep [`DEFAULT_CANCEL_DRAIN_TIMEOUT_NS`], the
/// 10s default matching the oracle); a set
/// `AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT` must be a finite number in the
/// oracle's 1..=300 second range, hard-erroring with the variable named
/// otherwise.
pub fn cancel_drain_timeout_override_ns() -> Result<Option<i64>, crate::timing::TimingEnvError> {
    let raw = aiperf_core::env::read_raw(CANCEL_DRAIN_TIMEOUT_ENV).map_err(|error| {
        crate::timing::TimingEnvError::unreadable(
            CANCEL_DRAIN_TIMEOUT_ENV,
            error.message(),
            "a finite number in 1..=300 seconds",
        )
    })?;
    let ns = crate::timing::parse_timing_seconds_override(
        CANCEL_DRAIN_TIMEOUT_ENV,
        raw.as_deref(),
        1.0,
        300.0,
        "a finite number in 1..=300 seconds",
    )?;
    Ok(ns.map(|ns| ns as i64))
}

/// Default interval between warmup heartbeat log lines, matching the oracle's
/// 30 seconds.
pub const DEFAULT_WARMUP_PROGRESS_LOG_INTERVAL_NS: i64 =
    (DEFAULT_WARMUP_PROGRESS_LOG_INTERVAL_SECONDS * 1_000_000_000.0) as i64;

/// The oracle's public warmup-heartbeat log interval override
/// (0..=100000 seconds, default 30, 0 disables), consumed by the warmup
/// phase runner's progress loop, which emits one throttled INFO heartbeat
/// per interval so headless runs remain observable.
///
/// @env type: f64
/// @env default: const
/// @env description: Interval in seconds between warmup progress heartbeat log messages (0..=100000; 0 disables; Python AIPerf `_ServiceSettings.WARMUP_PROGRESS_LOG_INTERVAL`). Validated at every entry point's startup (profile/config-validate/config-expand/controller/worker-group) regardless of consumption, matching Python AIPerf's `Environment` initialization — except SLURM worker ranks, which skip startup validation; consumed at phase-runner construction by the warmup phase's progress loop, which logs one throttled INFO heartbeat per interval so headless runs remain observable when no interactive UI consumes progress messages. At `config validate` the env check runs before the config file is opened, so an invalid value surfaces before a missing-file error (Python AIPerf reports the missing file first). `config expand` bounded-reads its document first and then runs the same checks, so on a missing file plus an invalid override the two commands report different first errors; both exit 1.
pub const WARMUP_PROGRESS_LOG_INTERVAL_ENV: &str = "AIPERF_SERVICE_WARMUP_PROGRESS_LOG_INTERVAL";
const DEFAULT_WARMUP_PROGRESS_LOG_INTERVAL_SECONDS: f64 = 30.0;

/// Resolve the oracle's warmup-heartbeat log interval override to clock
/// nanoseconds: `None` when unset (callers keep
/// [`DEFAULT_WARMUP_PROGRESS_LOG_INTERVAL_NS`], the 30s default matching the
/// oracle); a set `AIPERF_SERVICE_WARMUP_PROGRESS_LOG_INTERVAL` must be a
/// finite number in the oracle's 0..=100000 second range, hard-erroring with
/// the variable named otherwise. Only authored zero disables the heartbeat.
pub fn warmup_progress_log_interval_override_ns()
-> Result<Option<i64>, crate::timing::TimingEnvError> {
    let raw = aiperf_core::env::read_raw(WARMUP_PROGRESS_LOG_INTERVAL_ENV).map_err(|error| {
        crate::timing::TimingEnvError::unreadable(
            WARMUP_PROGRESS_LOG_INTERVAL_ENV,
            error.message(),
            "a finite number in 0..=100000 seconds",
        )
    })?;
    let ns = crate::timing::parse_timing_seconds_override(
        WARMUP_PROGRESS_LOG_INTERVAL_ENV,
        raw.as_deref(),
        0.0,
        100000.0,
        "a finite number in 0..=100000 seconds",
    )?;
    Ok(ns.map(|ns| {
        // Only authored zero disables the heartbeat; sub-nanosecond positive
        // budgets round up to the smallest representable clock duration.
        if ns == 0
            && raw
                .as_deref()
                .and_then(crate::timing::parse_oracle_float)
                .is_some_and(|seconds| seconds > 0.0)
        {
            1
        } else {
            ns as i64
        }
    }))
}

/// Profiling no-completion timeout override; zero disables the watchdog.
///
/// @env type: f64
/// @env default: const
/// @env description: Seconds during which a profiling phase has requests in flight, none of them complete, and no worker receives streamed response data, after which the run fails instead of waiting indefinitely (0..=86400; 0 disables). Streamed response data counts as progress for the whole process, not per request or per phase: while any worker is still receiving chunks, no phase's stall clock advances, so a long streaming generation is never cut short but a request stuck beside one that keeps streaming is caught once that streaming stops. Judged on monotonic time; excluded from virtual-clock execution. Sharded and distributed scheduled execution judge aggregate phase counters. Distributed graph/DAG runs currently publish no worker-group live snapshots, so the controller watchdog is inactive there; an enabled watchdog emits a one-time coverage warning. Validated at every entry point's startup (profile/config-validate/config-expand/controller/worker-group) regardless of consumption, except SLURM worker ranks. At config validate the env check runs before opening the config file; at config expand the bounded read precedes these checks, so a missing file is reported before an invalid override (both exit 1).
pub const PROGRESS_STALL_TIMEOUT_ENV: &str = "AIPERF_RECORD_PROGRESS_STALL_TIMEOUT";
pub(crate) const DEFAULT_PROGRESS_STALL_TIMEOUT_SECONDS: f64 = 600.0;
/// Independent progress-stall judging cadence override.
///
/// @env type: f64
/// @env default: const
/// @env description: Seconds between profiling progress-stall checks (1..=600), independent of progress publication. Warnings are suppressed until a full check interval has elapsed without completion. Validated at every entry point's startup (profile/config-validate/config-expand/controller/worker-group) regardless of consumption, except SLURM worker ranks. At config validate the env check runs before opening the config file; at config expand the bounded read precedes these checks, so a missing file is reported before an invalid override (both exit 1).
pub const PROGRESS_STALL_CHECK_INTERVAL_ENV: &str = "AIPERF_RECORD_PROGRESS_STALL_CHECK_INTERVAL";
pub(crate) const DEFAULT_PROGRESS_STALL_CHECK_INTERVAL_SECONDS: f64 = 30.0;

/// Resolve one seconds-valued record-plane knob without silently accepting an
/// invalid value. A present value must parse as a finite `f64` within
/// `min..=max`; unset resolves to `default`. A sub-nanosecond positive budget
/// rounds up to the smallest representable clock duration so only an authored
/// zero disables the timed behavior.
fn resolve_record_seconds(
    name: &'static str,
    min: f64,
    max: f64,
    requirement: &'static str,
    default: i64,
) -> Result<i64, crate::timing::TimingEnvError> {
    let raw = aiperf_core::env::read_raw(name).map_err(|error| {
        crate::timing::TimingEnvError::unreadable(name, error.message(), requirement)
    })?;
    let ns =
        crate::timing::parse_timing_seconds_override(name, raw.as_deref(), min, max, requirement)?
            .map_or(default, |ns| ns as i64);
    Ok(
        if ns == 0
            && raw
                .as_deref()
                .and_then(crate::timing::parse_oracle_float)
                .is_some_and(|seconds| seconds > 0.0)
        {
            1
        } else {
            ns
        },
    )
}

/// Resolve and validate both stall knobs without silently accepting invalid values.
pub fn progress_stall_config() -> Result<super::ProgressStallConfig, crate::timing::TimingEnvError>
{
    let defaults = super::ProgressStallConfig::default();
    Ok(super::ProgressStallConfig {
        timeout_ns: resolve_record_seconds(
            PROGRESS_STALL_TIMEOUT_ENV,
            0.0,
            86400.0,
            "a finite number in 0..=86400 seconds",
            defaults.timeout_ns,
        )?,
        check_interval_ns: resolve_record_seconds(
            PROGRESS_STALL_CHECK_INTERVAL_ENV,
            1.0,
            600.0,
            "a finite number in 1..=600 seconds",
            defaults.check_interval_ns,
        )?,
    })
}

/// Completion-stall timeout override; zero disables the watchdog.
///
/// @env type: f64
/// @env default: const
/// @env description: Seconds of ZERO record progress, after all credits are complete, before a Kubernetes distributed run stops waiting and finalizes degraded with the records received so far (0..=86400; 0 disables). The completion barrier needs one record per completed request, so a request that completes without ever emitting a record leaves it permanently short; this bounds that into a loud incomplete-results finalize instead of waiting out the two-hour collect deadline. The timer measures time since the last record arrived, not total elapsed, so legitimately slow aggregation is never cut short. Kubernetes only, matching Python AIPerf's `_is_kubernetes_run` gate. Validated at every entry point's startup (profile/config-validate/config-expand/controller/worker-group) regardless of consumption, except SLURM worker ranks. At config validate the env check runs before opening the config file; at config expand the bounded read precedes these checks, so a missing file is reported before an invalid override (both exit 1).
pub const COMPLETION_STALL_TIMEOUT_ENV: &str = "AIPERF_RECORD_COMPLETION_STALL_TIMEOUT";
pub(crate) const DEFAULT_COMPLETION_STALL_TIMEOUT_SECONDS: f64 = 300.0;
/// Independent completion-stall judging cadence override.
///
/// @env type: f64
/// @env default: const
/// @env description: Seconds between record-progress completion-stall checks after all credits complete (1..=3600). Validated at every entry point's startup (profile/config-validate/config-expand/controller/worker-group) regardless of consumption, except SLURM worker ranks. At config validate the env check runs before opening the config file; at config expand the bounded read precedes these checks, so a missing file is reported before an invalid override (both exit 1).
pub const COMPLETION_STALL_CHECK_INTERVAL_ENV: &str =
    "AIPERF_RECORD_COMPLETION_STALL_CHECK_INTERVAL";
pub(crate) const DEFAULT_COMPLETION_STALL_CHECK_INTERVAL_SECONDS: f64 = 10.0;

/// Resolve and validate the completion-stall knobs.
pub fn completion_stall_config()
-> Result<super::CompletionStallConfig, crate::timing::TimingEnvError> {
    let defaults = super::CompletionStallConfig::default();
    Ok(super::CompletionStallConfig {
        timeout_ns: resolve_record_seconds(
            COMPLETION_STALL_TIMEOUT_ENV,
            0.0,
            86400.0,
            "a finite number in 0..=86400 seconds",
            defaults.timeout_ns,
        )?,
        check_interval_ns: resolve_record_seconds(
            COMPLETION_STALL_CHECK_INTERVAL_ENV,
            1.0,
            3600.0,
            "a finite number in 1..=3600 seconds",
            defaults.check_interval_ns,
        )?,
    })
}

/// Default interval between Kubernetes controller partial-checkpoint writes.
pub const DEFAULT_RECORD_CHECKPOINT_INTERVAL_NS: i64 =
    (DEFAULT_RECORD_CHECKPOINT_INTERVAL_SECONDS * 1_000_000_000.0) as i64;
/// Kubernetes partial-checkpoint cadence; zero disables the producer.
///
/// @env type: f64
/// @env default: const
/// @env description: Seconds between worker partial-chunk, controller-local live request, and compact partial-checkpoint writes during a Kubernetes run (0..=3600; 0 disables). The results sidecar serves checkpoints/<prefix>.jsonl and checkpoints/profile_export_partial.json before the results-ready marker exists. Validated at every entry point's startup (profile/config-validate/config-expand/controller/worker-group) regardless of consumption, except SLURM worker ranks. At config validate the env check runs before opening the config file; at config expand the bounded read precedes these checks, so a missing file is reported before an invalid override (both exit 1).
pub const RECORD_CHECKPOINT_INTERVAL_ENV: &str = "AIPERF_RECORD_CHECKPOINT_INTERVAL";
const DEFAULT_RECORD_CHECKPOINT_INTERVAL_SECONDS: f64 = 30.0;

/// Resolve the partial-checkpoint cadence to injected-clock nanoseconds.
pub fn record_checkpoint_interval_ns() -> Result<i64, crate::timing::TimingEnvError> {
    resolve_record_seconds(
        RECORD_CHECKPOINT_INTERVAL_ENV,
        0.0,
        3600.0,
        "a finite number in 0..=3600 seconds",
        DEFAULT_RECORD_CHECKPOINT_INTERVAL_NS,
    )
}

/// The semantic role of a benchmark phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseKind {
    /// Setup traffic excluded from profiling results and cancellation sampling.
    Warmup,
    /// Measured benchmark traffic.
    Profiling,
}

impl PhaseKind {
    /// The kind's wire name, which is also the oracle's `CreditPhase` value
    /// its log lines interpolate.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Warmup => "warmup",
            Self::Profiling => "profiling",
        }
    }
}

/// Return-wait policy after the sending deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "duration_ns")]
pub enum GracePeriod {
    /// Add no grace beyond the configured phase duration.
    Disabled,
    /// Add this many clock nanoseconds beyond the phase duration.
    Finite(i64),
    /// Wait without a deadline for every in-flight request to return.
    Infinite,
}

/// Authored arrival policy of a request-rate phase.
///
/// Descriptive only: the phase's interval generator is built from the same
/// authored values by its execution, and the aggregate diagnostics owner logs
/// this unsliced policy once per phase.
#[derive(Clone, Debug, PartialEq)]
pub struct PhaseArrival {
    /// Arrival pattern wire name (`concurrency_burst`, `constant`, `poisson`,
    /// or `gamma`).
    pub pattern: &'static str,
    /// Authored request rate in requests per second, absent for a
    /// concurrency burst.
    pub rate: Option<f64>,
    /// Authored gamma smoothness, absent when not authored.
    pub smoothness: Option<f64>,
}

/// Validated policy for one bounded issuance phase.
#[derive(Clone, Debug, PartialEq)]
pub struct PhaseConfig {
    /// Stable phase identifier used by progress and report consumers.
    pub id: String,
    /// Warmup or profiling semantics.
    pub kind: PhaseKind,
    /// Execution position in the resolved phase program.
    pub phase_index: usize,
    /// Original authored position for exports; absent for synthetic warmup.
    pub authored_phase_index: Option<usize>,
    /// Request, session, and duration stop bounds.
    pub stop: StopConfig,
    /// Return-wait policy after sending completes.
    pub grace_period: GracePeriod,
    /// Whether a non-final, non-warmup phase hands off after sending instead of returns.
    /// Warmup always waits for its returns before the next phase begins.
    pub seamless: bool,
    /// Optional shared session-concurrency target for this phase.
    pub concurrency: Option<usize>,
    /// Optional shared prefill-concurrency target for this phase.
    pub prefill_concurrency: Option<usize>,
    /// Abort profiling when `errors/total` exceeds this ratio after
    /// `max(concurrency, 10)` records. Absent disables the check.
    pub failed_request_threshold: Option<f64>,
    /// Clock nanoseconds between progress observations.
    pub progress_interval_ns: i64,
    /// Clock nanoseconds allowed for cancelled requests to drain.
    pub cancel_drain_timeout_ns: i64,
    /// Authored arrival policy of a request-rate phase; absent for
    /// schedule-driven and user-centric phases.
    pub arrival: Option<PhaseArrival>,
}

impl PhaseConfig {
    /// Create a phase with kind-specific defaults.
    ///
    /// Warmup waits indefinitely for returns; profiling has no extra grace.
    pub fn new(id: impl Into<String>, kind: PhaseKind, stop: StopConfig) -> Self {
        Self {
            id: id.into(),
            kind,
            phase_index: 0,
            authored_phase_index: Some(0),
            stop,
            grace_period: match kind {
                PhaseKind::Warmup => GracePeriod::Infinite,
                PhaseKind::Profiling => GracePeriod::Disabled,
            },
            seamless: false,
            concurrency: None,
            prefill_concurrency: None,
            failed_request_threshold: None,
            progress_interval_ns: DEFAULT_PROGRESS_INTERVAL_NS,
            cancel_drain_timeout_ns: DEFAULT_CANCEL_DRAIN_TIMEOUT_NS,
            arrival: None,
        }
    }

    /// Record the authored arrival policy of a request-rate phase.
    pub fn with_arrival(mut self, arrival: Option<PhaseArrival>) -> Self {
        self.arrival = arrival;
        self
    }

    /// Set the resolved phase-program position.
    pub fn with_phase_index(mut self, phase_index: usize) -> Self {
        self.phase_index = phase_index;
        self
    }

    /// Set export origin independently of the execution position.
    pub fn with_authored_phase_index(mut self, authored_phase_index: Option<usize>) -> Self {
        self.authored_phase_index = authored_phase_index;
        self
    }

    /// Override the return-wait policy.
    pub fn with_grace_period(mut self, grace_period: GracePeriod) -> Self {
        self.grace_period = grace_period;
        self
    }

    /// Enable or disable seamless handoff for this phase.
    pub fn with_seamless(mut self, seamless: bool) -> Self {
        self.seamless = seamless;
        self
    }

    /// Set session and prefill concurrency targets.
    pub fn with_concurrency(
        mut self,
        concurrency: Option<usize>,
        prefill_concurrency: Option<usize>,
    ) -> Self {
        self.concurrency = concurrency;
        self.prefill_concurrency = prefill_concurrency;
        self
    }

    /// Abort profiling when the failure ratio exceeds `threshold`.
    pub fn with_failed_request_threshold(mut self, threshold: Option<f64>) -> Self {
        self.failed_request_threshold = threshold;
        self
    }

    /// Override progress and cancellation-drain timing.
    pub fn with_runtime_intervals(
        mut self,
        progress_interval_ns: i64,
        cancel_drain_timeout_ns: i64,
    ) -> Self {
        self.progress_interval_ns = progress_interval_ns;
        self.cancel_drain_timeout_ns = cancel_drain_timeout_ns;
        self
    }

    /// Validate every local phase invariant before execution begins.
    pub fn validate(&self) -> Result<(), PhaseConfigError> {
        if self.id.trim().is_empty() {
            return Err(PhaseConfigError::EmptyId);
        }
        if self
            .stop
            .expected_duration_ns
            .is_some_and(|value| value <= 0)
        {
            return Err(PhaseConfigError::InvalidDuration(
                self.stop.expected_duration_ns.unwrap_or_default(),
            ));
        }
        if let GracePeriod::Finite(value) = self.grace_period
            && value < 0
        {
            return Err(PhaseConfigError::InvalidGrace(value));
        }
        if self.concurrency == Some(0) {
            return Err(PhaseConfigError::InvalidConcurrency);
        }
        if self.prefill_concurrency == Some(0) {
            return Err(PhaseConfigError::InvalidPrefillConcurrency);
        }
        if self.progress_interval_ns <= 0 {
            return Err(PhaseConfigError::InvalidProgressInterval(
                self.progress_interval_ns,
            ));
        }
        if self.cancel_drain_timeout_ns < 0 {
            return Err(PhaseConfigError::InvalidCancelDrainTimeout(
                self.cancel_drain_timeout_ns,
            ));
        }
        Ok(())
    }
}

/// Invalid phase configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PhaseConfigError {
    /// The stable identifier was empty or whitespace-only.
    EmptyId,
    /// The configured duration was not positive.
    InvalidDuration(i64),
    /// A finite grace duration was negative.
    InvalidGrace(i64),
    /// Session concurrency was zero.
    InvalidConcurrency,
    /// Prefill concurrency was zero.
    InvalidPrefillConcurrency,
    /// The progress interval was not positive.
    InvalidProgressInterval(i64),
    /// The cancellation-drain timeout was negative.
    InvalidCancelDrainTimeout(i64),
    /// The `AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT` override was present but not
    /// a finite number of seconds in the oracle's 1..=300 range; the error
    /// names the variable.
    InvalidCancelDrainTimeoutEnv(crate::timing::TimingEnvError),
    /// A profiling-stall environment knob was invalid.
    InvalidProgressStallEnv(crate::timing::TimingEnvError),
    /// The `AIPERF_SERVICE_WARMUP_PROGRESS_LOG_INTERVAL` override was present
    /// but not a finite number of seconds in the oracle's 0..=100000 range;
    /// the error names the variable.
    InvalidWarmupLogIntervalEnv(crate::timing::TimingEnvError),
}

impl Display for PhaseConfigError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyId => write!(f, "phase id cannot be empty"),
            Self::InvalidDuration(value) => {
                write!(f, "phase duration must be positive, got {value}ns")
            }
            Self::InvalidGrace(value) => {
                write!(f, "phase grace period cannot be negative, got {value}ns")
            }
            Self::InvalidConcurrency => write!(f, "phase concurrency must be positive"),
            Self::InvalidPrefillConcurrency => {
                write!(f, "phase prefill concurrency must be positive")
            }
            Self::InvalidProgressInterval(value) => {
                write!(f, "phase progress interval must be positive, got {value}ns")
            }
            Self::InvalidCancelDrainTimeout(value) => write!(
                f,
                "phase cancellation-drain timeout cannot be negative, got {value}ns"
            ),
            Self::InvalidCancelDrainTimeoutEnv(error)
            | Self::InvalidProgressStallEnv(error)
            | Self::InvalidWarmupLogIntervalEnv(error) => {
                write!(f, "{error}")
            }
        }
    }
}

impl Error for PhaseConfigError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_stall_env_accepts_oracle_bounds_and_rejects_invalid_values() {
        if crate::timing::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(progress_stall_env_accepts_oracle_bounds_and_rejects_invalid_values)
            ),
            &[
                (PROGRESS_STALL_TIMEOUT_ENV, None),
                (PROGRESS_STALL_CHECK_INTERVAL_ENV, None),
            ],
        ) {
            return;
        }
        let names = [
            PROGRESS_STALL_TIMEOUT_ENV,
            PROGRESS_STALL_CHECK_INTERVAL_ENV,
        ];
        let _restore = crate::timing::TimingEnvRestore::capture(&names);
        for name in names {
            unsafe {
                std::env::remove_var(name);
            }
        }
        for (name, valid, invalid) in [
            (
                PROGRESS_STALL_TIMEOUT_ENV,
                ["0", "600.0", "86400"],
                ["-1", "86400.1", "NaN", "inf", "1e400", "bogus"],
            ),
            (
                PROGRESS_STALL_CHECK_INTERVAL_ENV,
                ["1", "30.0", "600"],
                ["0", "600.1", "NaN", "inf", "1e400", "bogus"],
            ),
        ] {
            for value in valid {
                unsafe {
                    std::env::set_var(name, value);
                }
                assert!(progress_stall_config().is_ok(), "{name}={value}");
            }
            for value in invalid {
                unsafe {
                    std::env::set_var(name, value);
                }
                let error = progress_stall_config().unwrap_err();
                assert!(error.to_string().contains(name), "{error}");
            }
            unsafe {
                std::env::remove_var(name);
            }
        }
        assert_eq!(
            progress_stall_config().unwrap(),
            super::super::ProgressStallConfig::default()
        );
        unsafe {
            std::env::set_var(PROGRESS_STALL_TIMEOUT_ENV, "1e-20");
        }
        assert_eq!(progress_stall_config().unwrap().timeout_ns, 1);
        unsafe {
            std::env::remove_var(PROGRESS_STALL_TIMEOUT_ENV);
        }
    }

    #[test]
    fn completion_stall_env_accepts_oracle_bounds_and_rejects_invalid_values() {
        if crate::timing::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(completion_stall_env_accepts_oracle_bounds_and_rejects_invalid_values)
            ),
            &[
                (COMPLETION_STALL_TIMEOUT_ENV, None),
                (COMPLETION_STALL_CHECK_INTERVAL_ENV, None),
            ],
        ) {
            return;
        }
        let names = [
            COMPLETION_STALL_TIMEOUT_ENV,
            COMPLETION_STALL_CHECK_INTERVAL_ENV,
        ];
        let _restore = crate::timing::TimingEnvRestore::capture(&names);
        for name in names {
            unsafe {
                std::env::remove_var(name);
            }
        }
        for (name, valid, invalid) in [
            (
                COMPLETION_STALL_TIMEOUT_ENV,
                ["0", "300.0", "86400"],
                ["-1", "-0.5", "86400.1", "NaN", "inf", "1e400", "bogus"],
            ),
            (
                COMPLETION_STALL_CHECK_INTERVAL_ENV,
                ["1", "10.0", "3600"],
                ["0", "0.5", "-1", "3600.1", "NaN", "inf", "bogus"],
            ),
        ] {
            for value in valid {
                unsafe {
                    std::env::set_var(name, value);
                }
                assert!(completion_stall_config().is_ok(), "{name}={value}");
            }
            for value in invalid {
                unsafe {
                    std::env::set_var(name, value);
                }
                let error = completion_stall_config().unwrap_err();
                assert!(error.to_string().contains(name), "{error}");
            }
            unsafe {
                std::env::remove_var(name);
            }
        }
        assert_eq!(
            completion_stall_config().unwrap(),
            super::super::CompletionStallConfig::default()
        );
        unsafe {
            std::env::set_var(COMPLETION_STALL_TIMEOUT_ENV, "1e-20");
        }
        assert_eq!(completion_stall_config().unwrap().timeout_ns, 1);
        unsafe {
            std::env::remove_var(COMPLETION_STALL_TIMEOUT_ENV);
        }
    }

    #[test]
    fn record_checkpoint_interval_env_accepts_oracle_bounds_and_rejects_invalid_values() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(
                    record_checkpoint_interval_env_accepts_oracle_bounds_and_rejects_invalid_values
                )
            ),
            &[(RECORD_CHECKPOINT_INTERVAL_ENV, None)],
        ) {
            return;
        }
        assert_eq!(
            record_checkpoint_interval_ns().unwrap(),
            DEFAULT_RECORD_CHECKPOINT_INTERVAL_NS
        );
        for (value, expected_ns) in [
            ("0", 0),
            ("0.0", 0),
            ("30.0", 30_000_000_000),
            ("3600", 3_600_000_000_000),
            ("1e-20", 1),
        ] {
            unsafe {
                std::env::set_var(RECORD_CHECKPOINT_INTERVAL_ENV, value);
            }
            assert_eq!(
                record_checkpoint_interval_ns().unwrap(),
                expected_ns,
                "{RECORD_CHECKPOINT_INTERVAL_ENV}={value}"
            );
        }
        for value in ["-1", "3600.1", "NaN", "inf", "1e400", "bogus"] {
            unsafe {
                std::env::set_var(RECORD_CHECKPOINT_INTERVAL_ENV, value);
            }
            let error = record_checkpoint_interval_ns().unwrap_err();
            assert!(
                error.to_string().contains(RECORD_CHECKPOINT_INTERVAL_ENV),
                "{error}"
            );
        }
    }

    #[test]
    fn warmup_progress_log_interval_env_accepts_oracle_bounds_and_rejects_invalid_values() {
        // Process-isolated: the invalid values below must never be visible to
        // unguarded runner constructions in sibling tests (the env mutex
        // protects writers, not readers).
        if crate::timing::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(
                    warmup_progress_log_interval_env_accepts_oracle_bounds_and_rejects_invalid_values
                )
            ),
            &[(WARMUP_PROGRESS_LOG_INTERVAL_ENV, None)],
        ) {
            return;
        }
        assert_eq!(warmup_progress_log_interval_override_ns().unwrap(), None);
        for (value, expected_ns) in [
            ("0", 0),
            ("0.0", 0),
            ("30.0", 30_000_000_000),
            ("100000", 100_000_000_000_000),
        ] {
            unsafe {
                std::env::set_var(WARMUP_PROGRESS_LOG_INTERVAL_ENV, value);
            }
            assert_eq!(
                warmup_progress_log_interval_override_ns().unwrap(),
                Some(expected_ns),
                "{WARMUP_PROGRESS_LOG_INTERVAL_ENV}={value}"
            );
        }
        for value in ["-1", "100000.1", "NaN", "inf", "bogus"] {
            unsafe {
                std::env::set_var(WARMUP_PROGRESS_LOG_INTERVAL_ENV, value);
            }
            let error = warmup_progress_log_interval_override_ns().unwrap_err();
            assert!(
                error.to_string().contains(WARMUP_PROGRESS_LOG_INTERVAL_ENV),
                "{error}"
            );
        }
        // A sub-nanosecond positive budget rounds up rather than silently
        // disabling the heartbeat; only authored zero disables it.
        unsafe {
            std::env::set_var(WARMUP_PROGRESS_LOG_INTERVAL_ENV, "1e-20");
        }
        assert_eq!(warmup_progress_log_interval_override_ns().unwrap(), Some(1));
    }

    #[test]
    fn kind_defaults_preserve_warmup_drain_policy() {
        let warmup = PhaseConfig::new("warmup", PhaseKind::Warmup, StopConfig::default());
        let profiling = PhaseConfig::new("profiling", PhaseKind::Profiling, StopConfig::default());

        assert_eq!(warmup.grace_period, GracePeriod::Infinite);
        assert_eq!(profiling.grace_period, GracePeriod::Disabled);
    }

    #[test]
    fn resolved_phase_index_defaults_and_can_be_set() {
        let config = PhaseConfig::new("profiling", PhaseKind::Profiling, StopConfig::default());
        assert_eq!(config.phase_index, 0);
        assert_eq!(config.authored_phase_index, Some(0));
        let inserted = config
            .clone()
            .with_phase_index(1)
            .with_authored_phase_index(Some(0));
        assert_eq!(inserted.phase_index, 1);
        assert_eq!(inserted.authored_phase_index, Some(0));
        let synthetic = config.with_authored_phase_index(None).with_phase_index(3);
        assert_eq!(synthetic.phase_index, 3);
        assert_eq!(synthetic.authored_phase_index, None);
    }

    #[test]
    fn invalid_time_and_concurrency_values_are_rejected() {
        let config = PhaseConfig::new(
            "profiling",
            PhaseKind::Profiling,
            StopConfig {
                expected_duration_ns: Some(0),
                ..StopConfig::default()
            },
        );
        assert_eq!(config.validate(), Err(PhaseConfigError::InvalidDuration(0)));

        let config = PhaseConfig::new("profiling", PhaseKind::Profiling, StopConfig::default())
            .with_concurrency(Some(0), None);
        assert_eq!(config.validate(), Err(PhaseConfigError::InvalidConcurrency));
    }
}
