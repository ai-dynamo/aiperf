// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process-wide OS timer-resolution request for the real clock.
//!
//! Windows floors every timer wait at the OS timer-interrupt period, 15.625 ms
//! by default. AIPerf's scheduler issues credits at sub-15 ms intervals above
//! 60 QPS, so without a bump constant-rate and Poisson pacing clump at that
//! boundary and their interval CV blows past the test thresholds.
//!
//! This is the native equivalent of the oracle's
//! `_request_high_resolution_timer_on_windows`
//! (its `bootstrap` module), which every real Python process
//! entrypoint calls. Every native role re-enters the one `aiperf` binary, so a
//! single call from `main` covers the same entrypoints.

/// Outcome of a platform timer-resolution request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimerResolution {
    /// The platform has no timer-resolution knob; nothing was requested.
    NotApplicable,
    /// The platform accepted the 1 ms request.
    Granted,
    /// The platform rejected the request with this code.
    Rejected(u32),
}

/// Request a 1 ms OS timer resolution for this process.
///
/// Call once per process before any timed work starts. Windows 10 2004+ scopes
/// the request per process, so it does not affect other applications' power
/// use. Matching the oracle, the request is deliberately never released with
/// `timeEndPeriod`: it must hold for the whole run, and Windows restores the
/// default when the process exits.
///
/// A rejection is reported and otherwise ignored — the run still proceeds, it
/// may just pace more coarsely than 1 ms.
pub fn request_high_resolution_timer() -> TimerResolution {
    let outcome = request_timer_period(1);
    if let TimerResolution::Rejected(code) = outcome {
        tracing::warn!(
            code,
            "the platform rejected the 1 ms timer-resolution request; high-QPS pacing may be coarser than 1 ms"
        );
    }
    outcome
}

#[cfg(windows)]
#[link(name = "winmm")]
unsafe extern "system" {
    /// Requests a minimum timer resolution of `uperiod` milliseconds for this
    /// process. Returns `TIMERR_NOERROR` (0) on success, or `TIMERR_NOCANDO`
    /// when `uperiod` is out of range.
    fn timeBeginPeriod(uperiod: u32) -> u32;
}

#[cfg(windows)]
fn request_timer_period(period_ms: u32) -> TimerResolution {
    // `TIMERR_NOERROR` is 0. `timeBeginPeriod` reports failure through its
    // return code without raising, so the code must be checked — a silent
    // non-zero would leave operators debugging unexplained timing noise.
    // SAFETY: scalar-in/scalar-out winmm call; no pointers, no invariants.
    match unsafe { timeBeginPeriod(period_ms) } {
        0 => TimerResolution::Granted,
        code => TimerResolution::Rejected(code),
    }
}

#[cfg(not(windows))]
fn request_timer_period(_period_ms: u32) -> TimerResolution {
    TimerResolution::NotApplicable
}

#[cfg(test)]
mod tests {
    use super::{TimerResolution, request_high_resolution_timer};

    // The Windows tests below mutate one process-global value, which
    // the workspace conventions normally isolate with
    // `aiperf_test_support::isolation::ran_in_child`. That helper is
    // unavailable here: `aiperf-test-support` carries an optional dependency on
    // this crate, so dev-depending on it would close a dev cycle, which the
    // workspace edge rules reject. Isolation is
    // unnecessary for this particular mutation: `timeBeginPeriod(1)` is
    // idempotent and monotone (1 ms is the finest requestable period), the
    // request is never released even in production, and Windows 10 2004+ scopes
    // it per process. The only effect on a co-resident test is finer timer
    // granularity — the state every real run is in — which cannot change a
    // `SimClock` test's outcome.

    /// The request is a process-wide, idempotent syscall: repeating it must
    /// neither fail nor change the reported outcome.
    #[test]
    fn requesting_the_high_resolution_timer_is_idempotent() {
        let first = request_high_resolution_timer();
        let second = request_high_resolution_timer();
        assert_eq!(first, second);
    }

    #[cfg(windows)]
    #[test]
    fn windows_grants_the_one_millisecond_period() {
        assert_eq!(request_high_resolution_timer(), TimerResolution::Granted);
    }

    #[cfg(not(windows))]
    #[test]
    fn non_windows_platforms_have_no_timer_resolution_knob() {
        assert_eq!(
            request_high_resolution_timer(),
            TimerResolution::NotApplicable
        );
    }
}
