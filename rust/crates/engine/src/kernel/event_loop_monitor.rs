// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Event-loop health monitoring.
//!
//! A reactor that is blocked by synchronous work delays every task on it, and
//! the benchmark's own timing with it. The monitor sleeps for a known interval
//! on the injected [`Clock`] and compares the elapsed clock time with the
//! interval; when the overshoot exceeds the warning threshold it warns that the
//! loop is taking too long to run. Settings follow the oracle's
//! `AIPERF_SERVICE_EVENT_LOOP_HEALTH_*` controls.

use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::env::{BoolValueRedaction, EnvError, parse_oracle_float, read_raw};

/// `AIPERF_SERVICE_EVENT_LOOP_HEALTH_ENABLED`.
///
/// @env type: bool (Pydantic's twelve case-insensitive spellings)
/// @env default: const
/// @env description: Enable event-loop health monitoring in the controller process and on the worker-group control reactor. When enabled each periodically measures its own scheduling lag and warns when it exceeds the threshold. A malformed value fails controller and worker-group startup.
pub const EVENT_LOOP_HEALTH_ENABLED_ENV: &str = "AIPERF_SERVICE_EVENT_LOOP_HEALTH_ENABLED";
const DEFAULT_EVENT_LOOP_HEALTH_ENABLED: bool = true;

/// `AIPERF_SERVICE_EVENT_LOOP_HEALTH_INTERVAL`.
///
/// @env type: f64 (0.05..=10)
/// @env default: const
/// @env description: Seconds between event-loop health checks. The monitor sleeps for this duration and measures the actual elapsed time. A malformed or out-of-range value fails controller and worker-group startup.
pub const EVENT_LOOP_HEALTH_INTERVAL_ENV: &str = "AIPERF_SERVICE_EVENT_LOOP_HEALTH_INTERVAL";
const DEFAULT_EVENT_LOOP_HEALTH_INTERVAL_SECONDS: f64 = 0.25;

/// `AIPERF_SERVICE_EVENT_LOOP_HEALTH_WARN_THRESHOLD_MS`.
///
/// @env type: f64 (> 1 and <= 10000)
/// @env default: const
/// @env description: Milliseconds by which a health-check sleep may overshoot its interval before a warning is logged. A malformed or out-of-range value fails controller and worker-group startup.
pub const EVENT_LOOP_HEALTH_WARN_THRESHOLD_MS_ENV: &str =
    "AIPERF_SERVICE_EVENT_LOOP_HEALTH_WARN_THRESHOLD_MS";
const DEFAULT_EVENT_LOOP_HEALTH_WARN_THRESHOLD_MS: f64 = 25.0;

const NANOS_PER_SECOND: f64 = 1_000_000_000.0;
const NANOS_PER_MILLI: f64 = 1_000_000.0;

/// Validated event-loop health settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EventLoopHealthSettings {
    /// Whether the monitor runs.
    pub enabled: bool,
    /// Sleep interval, in nanoseconds.
    pub interval_ns: i64,
    /// Overshoot, in nanoseconds, above which a warning is logged.
    pub warn_threshold_ns: i64,
}

impl Default for EventLoopHealthSettings {
    fn default() -> Self {
        Self {
            enabled: DEFAULT_EVENT_LOOP_HEALTH_ENABLED,
            interval_ns: (DEFAULT_EVENT_LOOP_HEALTH_INTERVAL_SECONDS * NANOS_PER_SECOND).round()
                as i64,
            warn_threshold_ns: (DEFAULT_EVENT_LOOP_HEALTH_WARN_THRESHOLD_MS * NANOS_PER_MILLI)
                .round() as i64,
        }
    }
}

fn read_float(
    var: &'static str,
    default: f64,
    valid: impl Fn(f64) -> bool,
    expected: &'static str,
) -> Result<f64, EnvError> {
    let Some(raw) = read_raw(var)? else {
        return Ok(default);
    };
    parse_oracle_float(&raw)
        .filter(|value| value.is_finite() && valid(*value))
        .ok_or_else(|| EnvError::new(var, format!("must be {expected}")))
}

impl EventLoopHealthSettings {
    /// Read the settings from this process's environment.
    ///
    /// # Errors
    ///
    /// An [`EnvError`] naming the first malformed or out-of-range variable.
    pub fn from_env() -> Result<Self, EnvError> {
        let enabled = match read_raw(EVENT_LOOP_HEALTH_ENABLED_ENV)? {
            None => DEFAULT_EVENT_LOOP_HEALTH_ENABLED,
            Some(raw) => aiperf_core::env::parse_python_bool(
                EVENT_LOOP_HEALTH_ENABLED_ENV,
                &raw,
                BoolValueRedaction::Expose,
            )?,
        };
        let interval = read_float(
            EVENT_LOOP_HEALTH_INTERVAL_ENV,
            DEFAULT_EVENT_LOOP_HEALTH_INTERVAL_SECONDS,
            |value| (0.05..=10.0).contains(&value),
            "a number of seconds in 0.05..=10",
        )?;
        let threshold_ms = read_float(
            EVENT_LOOP_HEALTH_WARN_THRESHOLD_MS_ENV,
            DEFAULT_EVENT_LOOP_HEALTH_WARN_THRESHOLD_MS,
            |value| value > 1.0 && value <= 10_000.0,
            "a number of milliseconds greater than 1 and at most 10000",
        )?;
        Ok(Self {
            enabled,
            interval_ns: (interval * NANOS_PER_SECOND).round() as i64,
            warn_threshold_ns: (threshold_ms * NANOS_PER_MILLI).round() as i64,
        })
    }
}

/// Validate the event-loop health environment at role startup, whether or not
/// a monitor later runs, so a bad override never waits for a lagging loop.
///
/// # Errors
///
/// An [`EnvError`] naming the offending variable.
pub fn validate_event_loop_health_env() -> Result<(), EnvError> {
    EventLoopHealthSettings::from_env().map(|_| ())
}

/// How far a sleep overshot its interval, in nanoseconds (never negative).
#[must_use]
pub fn overshoot_ns(interval_ns: i64, elapsed_ns: i64) -> i64 {
    elapsed_ns.saturating_sub(interval_ns).max(0)
}

/// Run the monitor until the task is dropped or aborted.
pub async fn run_event_loop_monitor(
    clock: Rc<dyn Clock>,
    settings: EventLoopHealthSettings,
    label: &'static str,
) {
    loop {
        let started_ns = clock.now_ns();
        Rc::clone(&clock).sleep(settings.interval_ns).await;
        let overshoot = overshoot_ns(
            settings.interval_ns,
            clock.now_ns().saturating_sub(started_ns),
        );
        if overshoot > settings.warn_threshold_ns {
            tracing::warn!(
                event_loop = label,
                overshoot_ms = overshoot as f64 / NANOS_PER_MILLI,
                "event loop is taking too long to run"
            );
        }
    }
}

/// Start the monitor on the current `LocalSet` when the environment enables
/// it. An invalid environment disables monitoring with a warning: startup
/// validation ([`validate_event_loop_health_env`]) is where it fails closed.
pub fn spawn(label: &'static str) -> Option<tokio::task::JoinHandle<()>> {
    let settings = match EventLoopHealthSettings::from_env() {
        Ok(settings) => settings,
        Err(error) => {
            tracing::warn!(%error, "event-loop health monitoring is disabled");
            return None;
        }
    };
    if !settings.enabled {
        return None;
    }
    let clock: Rc<dyn Clock> = aiperf_core::clock::real_clock::RealClock::new();
    Some(tokio::task::spawn_local(run_event_loop_monitor(
        clock, settings, label,
    )))
}

/// A lag monitor running on its own thread, for a process whose primary loop is
/// not a `LocalSet` reactor (the distributed controller: a blocking supervisor
/// loop plus an API runtime).
///
/// The monitor sleeps on its own current-thread runtime, so an overshoot
/// measures how long the process failed to schedule a ready task: CPU
/// saturation or throttling of the pod, the condition the oracle's monitor
/// reports. Dropping the guard stops the monitor and joins its thread, so the
/// role's own shutdown never leaves it running.
pub struct ThreadedEventLoopMonitor {
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for ThreadedEventLoopMonitor {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Start the threaded monitor when the environment enables it. An invalid
/// environment disables monitoring with a warning; role startup validation
/// ([`validate_event_loop_health_env`]) is where it fails closed.
pub fn spawn_thread(label: &'static str) -> Option<ThreadedEventLoopMonitor> {
    match EventLoopHealthSettings::from_env() {
        Ok(settings) => spawn_thread_with(settings, label),
        Err(error) => {
            tracing::warn!(%error, "event-loop health monitoring is disabled");
            None
        }
    }
}

/// [`spawn_thread`] with explicit settings; `None` when disabled or when the
/// thread cannot be started (monitoring is best-effort and never fails a role).
pub fn spawn_thread_with(
    settings: EventLoopHealthSettings,
    label: &'static str,
) -> Option<ThreadedEventLoopMonitor> {
    if !settings.enabled {
        return None;
    }
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let thread = std::thread::Builder::new()
        .name(format!("aiperf-{label}-loop-monitor"))
        .spawn(move || {
            let runtime = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    tracing::warn!(%error, "event-loop health monitor runtime unavailable");
                    return;
                }
            };
            let local = tokio::task::LocalSet::new();
            local.block_on(&runtime, async move {
                let clock: Rc<dyn Clock> = aiperf_core::clock::real_clock::RealClock::new();
                tokio::select! {
                    () = run_event_loop_monitor(clock, settings, label) => {}
                    _ = stopped => {}
                }
            });
        });
    match thread {
        Ok(thread) => Some(ThreadedEventLoopMonitor {
            stop: Some(stop),
            thread: Some(thread),
        }),
        Err(error) => {
            tracing::warn!(%error, "event-loop health monitor thread could not start");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_disabled_monitor_starts_no_thread() {
        let settings = EventLoopHealthSettings {
            enabled: false,
            ..EventLoopHealthSettings::default()
        };
        assert!(spawn_thread_with(settings, "test").is_none());
    }

    /// The controller's startup shape: the monitor starts when enabled and its
    /// guard stops and joins it, so the role's shutdown never strands the thread.
    #[test]
    fn an_enabled_monitor_starts_and_stops_with_its_guard() {
        let monitor = spawn_thread_with(EventLoopHealthSettings::default(), "test")
            .expect("an enabled monitor starts");
        assert!(
            monitor
                .thread
                .as_ref()
                .is_some_and(|thread| !thread.is_finished())
        );
        drop(monitor);
    }

    #[test]
    fn overshoot_is_the_excess_over_the_interval_and_never_negative() {
        assert_eq!(overshoot_ns(250, 300), 50);
        assert_eq!(overshoot_ns(250, 250), 0);
        assert_eq!(overshoot_ns(250, 100), 0);
    }
}
