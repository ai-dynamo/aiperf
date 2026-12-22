// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operating-system clock boundary proofs.

use aiperf_core::clock::Clock;
use aiperf_core::clock::ClockAnchorError;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::real_clock::RealClockAnchor;
use aiperf_core::clock::real_clock::sleep_ns;
use std::time::Instant;

#[cfg(all(target_os = "linux", feature = "test-util"))]
use std::time::Duration;

#[cfg(all(target_os = "linux", feature = "test-util"))]
use aiperf_core::clock::real_clock::test_support as timerfd_probe;
#[cfg(all(target_os = "linux", feature = "test-util"))]
use std::{
    future::Future,
    os::fd::{FromRawFd, OwnedFd},
    pin::Pin,
};

#[cfg(all(target_os = "linux", feature = "test-util"))]
async fn poll_pending(future: &mut Pin<Box<dyn Future<Output = ()>>>) {
    std::future::poll_fn(|cx| {
        assert!(future.as_mut().poll(cx).is_pending());
        std::task::Poll::Ready(())
    })
    .await;
}

#[cfg(all(target_os = "linux", feature = "test-util"))]
#[tokio::test]
async fn real_clock_reuses_expired_timer_without_early_readiness() {
    let clock = RealClock::new();
    clock.clone().sleep(1).await;
    let fd = timerfd_probe::census(&clock).idle[0];
    let mut next = clock.clone().sleep(60_000_000_000);
    poll_pending(&mut next).await;
    assert!(timerfd_probe::census(&clock).idle.is_empty());
    drop(next);
    assert_eq!(timerfd_probe::census(&clock).idle[0], fd);
}

#[cfg(all(target_os = "linux", feature = "test-util"))]
#[tokio::test]
#[ignore = "remote serial real-clock pooled deadline proof"]
async fn real_clock_reused_positive_waits_preserve_monotonic_lower_bound() {
    let clock = RealClock::new();
    clock.clone().sleep(1).await;
    let fd = timerfd_probe::census(&clock).idle[0];
    for duration_ns in [200_000_i64, 5_000_000] {
        let started = Instant::now();
        clock.clone().sleep(duration_ns).await;
        assert!(started.elapsed().as_nanos() >= duration_ns as u128);
        let cache = timerfd_probe::census(&clock);
        assert_eq!(cache.created, 1);
        assert_eq!(cache.idle.len(), 1);
        assert_eq!(cache.idle[0], fd);
    }
}

/// The interval the armed registration's expiry instant must lie in, or `None`
/// once the registration has already expired.
///
/// `timerfd_gettime` is sampled between two monotonic reads, so an unexpired
/// registration's true expiry is bracketed by `before + remaining` and
/// `after + remaining` no matter how long the sample takes — preemption widens
/// the interval instead of moving the estimate. An expired one-shot reports zero
/// remaining time rather than a negative duration locating the past expiry, so
/// it cannot bracket anything and is reported as unusable.
#[cfg(all(target_os = "linux", feature = "test-util"))]
fn expiry_interval_ns(lease: &timerfd_probe::TimerFdProbeLease) -> Option<(i64, i64)> {
    let before = timerfd_probe::monotonic_now_ns().unwrap();
    let remaining = lease.remaining_ns().unwrap();
    let after = timerfd_probe::monotonic_now_ns().unwrap();
    (remaining > 0).then(|| {
        (
            before.saturating_add(remaining),
            after.saturating_add(remaining),
        )
    })
}

/// Arm `lease` at `offset_ns` from now, after `latency`, and return the deadline
/// with the interval its expiry must lie in.
///
/// Retries a bounded number of times so a sample taken after the registration
/// expired is discarded rather than trusted.
#[cfg(all(target_os = "linux", feature = "test-util"))]
fn sample_absolute(
    lease: &timerfd_probe::TimerFdProbeLease,
    offset_ns: i64,
    latency: Duration,
) -> (i64, i64, i64) {
    for _ in 0..8 {
        let deadline = timerfd_probe::monotonic_now_ns().unwrap() + offset_ns;
        std::thread::sleep(latency);
        lease.arm_absolute(deadline).unwrap();
        if let Some((lo, hi)) = expiry_interval_ns(lease) {
            return (deadline, lo, hi);
        }
    }
    panic!("no unexpired absolute sample in 8 attempts");
}

/// The relative-arm counterpart of [`sample_absolute`].
#[cfg(all(target_os = "linux", feature = "test-util"))]
fn sample_relative(
    lease: &timerfd_probe::TimerFdProbeLease,
    duration_ns: i64,
    latency: Duration,
) -> (i64, i64, i64) {
    for _ in 0..8 {
        let deadline = timerfd_probe::monotonic_now_ns().unwrap() + duration_ns;
        std::thread::sleep(latency);
        lease.arm_relative(duration_ns).unwrap();
        if let Some((lo, hi)) = expiry_interval_ns(lease) {
            return (deadline, lo, hi);
        }
    }
    panic!("no unexpired relative sample in 8 attempts");
}

#[cfg(all(target_os = "linux", feature = "test-util"))]
#[tokio::test]
#[ignore = "real-clock bounds require make test-core-clock-serial"]
async fn absolute_timerfd_arm_pins_the_deadline_across_arm_latency() {
    const DEADLINE_OFFSET_NS: i64 = 500_000_000;
    const ARM_LATENCY: Duration = Duration::from_millis(20);
    // The two arms are separated by 20 ms of pre-arm latency, so any bound in
    // (0, 20 ms) distinguishes them; 1 ms absorbs the read bracket.
    const SLACK_NS: i64 = 1_000_000;

    let clock = RealClock::new();
    let lease = timerfd_probe::lease(clock.clone()).unwrap();

    // Control: an already-expired registration reports no remaining time, which
    // is why the samplers retry rather than trusting a zero.
    lease
        .arm_absolute(timerfd_probe::monotonic_now_ns().unwrap() - 1)
        .unwrap();
    std::thread::sleep(Duration::from_millis(1));
    assert!(
        expiry_interval_ns(&lease).is_none(),
        "an expired registration reported a usable interval"
    );

    // A duration computed before the arm starts counting when the timer is
    // armed, so the pre-arm work lands on the wake. An absolute deadline is
    // pinned when it is armed, so the same work does not.
    let (absolute_deadline, absolute_lo, absolute_hi) =
        sample_absolute(&lease, DEADLINE_OFFSET_NS, ARM_LATENCY);
    let (relative_deadline, relative_lo, relative_hi) =
        sample_relative(&lease, DEADLINE_OFFSET_NS, ARM_LATENCY);

    // `timerfd_gettime` reports time-until-expiry for both arm kinds, so the
    // discriminating quantity is the expiry instant each arm resolves to.
    // Containment is exact for the absolute arm, and the relative arm is
    // asserted on the interval's upper endpoint: `relative_hi` is never below
    // the true expiry, so preemption can only widen the interval and never turn
    // a correct implementation into a failure.
    assert!(
        absolute_deadline >= absolute_lo - SLACK_NS && absolute_deadline <= absolute_hi + SLACK_NS,
        "absolute arm did not pin the deadline: expiry interval [{absolute_lo}, {absolute_hi}]ns vs deadline {absolute_deadline}ns"
    );
    assert!(
        relative_hi >= relative_deadline + ARM_LATENCY.as_nanos() as i64 - SLACK_NS,
        "relative arm did not inherit the pre-arm latency: expiry interval [{relative_lo}, {relative_hi}]ns vs deadline {relative_deadline}ns"
    );
}

/// A deadline already in the past resolves without arming a timer.
#[cfg(all(target_os = "linux", feature = "test-util"))]
#[tokio::test]
async fn sleep_until_a_past_deadline_returns_without_arming() {
    let clock = RealClock::new();
    clock.clone().sleep_until(clock.now_ns() - 1).await;
    clock.clone().sleep_until(i64::MIN).await;
    assert!(timerfd_probe::census(&clock).runtime_id.is_none());
}

/// `sleep_until` wakes at or after its absolute deadline.
#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "real-clock bounds require make test-core-clock-serial"]
async fn sleep_until_wakes_at_or_after_its_absolute_deadline() {
    let clock = RealClock::new();
    let deadline_ns = clock.now_ns() + 5_000_000;
    clock.clone().sleep_until(deadline_ns).await;
    assert!(
        clock.now_ns() >= deadline_ns,
        "woke at {}ns for deadline {deadline_ns}ns",
        clock.now_ns()
    );
}

#[cfg(all(target_os = "linux", feature = "test-util"))]
#[tokio::test]
async fn cancelled_real_clock_wait_disarms_before_reuse() {
    let clock = RealClock::new();
    let mut first = clock.clone().sleep(60_000_000_000);
    poll_pending(&mut first).await;
    drop(first);
    let fd = timerfd_probe::census(&clock).idle[0];
    let mut spec = libc::itimerspec {
        it_interval: libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        },
        it_value: libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        },
    };
    assert_eq!(unsafe { libc::timerfd_gettime(fd, &mut spec) }, 0);
    assert_eq!((spec.it_value.tv_sec, spec.it_value.tv_nsec), (0, 0));
    let mut second = clock.clone().sleep(60_000_000_000);
    poll_pending(&mut second).await;
    drop(second);
    assert_eq!(timerfd_probe::census(&clock).idle[0], fd);
}

#[cfg(all(target_os = "linux", feature = "test-util"))]
#[tokio::test]
async fn real_clock_idle_cache_is_bounded_and_active_descriptors_are_distinct() {
    let clock = RealClock::new();
    let max_idle = timerfd_probe::census(&clock).max_idle;
    let leases = (0..max_idle + 7)
        .map(|_| timerfd_probe::lease(clock.clone()).unwrap())
        .collect::<Vec<_>>();
    let descriptors = leases
        .iter()
        .map(|lease| lease.raw_fd().unwrap())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(descriptors.len(), max_idle + 7);
    assert!(timerfd_probe::census(&clock).idle.is_empty());
    drop(leases);
    assert_eq!(timerfd_probe::census(&clock).idle.len(), max_idle);
}

#[cfg(all(target_os = "linux", feature = "test-util"))]
#[tokio::test]
async fn real_clock_retires_failed_timer_and_nonpositive_waits_do_not_allocate() {
    let clock = RealClock::new();
    clock.clone().sleep(0).await;
    clock.clone().sleep(-1).await;
    assert!(timerfd_probe::census(&clock).runtime_id.is_none());
    // A valid non-timer descriptor makes timerfd_settime fail without
    // closing or corrupting any descriptor owned by another task.
    let raw = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
    assert!(raw >= 0);
    let owned = unsafe { OwnedFd::from_raw_fd(raw) };
    timerfd_probe::seed_idle(&clock, owned).unwrap();
    clock.clone().sleep(1).await;
    assert!(timerfd_probe::census(&clock).idle.is_empty());
    clock.clone().sleep(1).await;
    assert_eq!(timerfd_probe::census(&clock).idle.len(), 1);
}

#[cfg(all(target_os = "linux", feature = "test-util"))]
#[test]
fn real_clock_discards_idle_registrations_when_runtime_changes() {
    let clock = RealClock::new();
    let (first_id, late_return) = {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            clock.clone().sleep(1).await;
            let late_return = timerfd_probe::lease(clock.clone()).unwrap();
            clock.clone().sleep(1).await;
            (tokio::runtime::Handle::current().id(), late_return)
        })
    };
    assert_eq!(timerfd_probe::census(&clock).runtime_id, Some(first_id));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let second_id = tokio::runtime::Handle::current().id();
        assert_ne!(first_id, second_id);
        clock.clone().sleep(1).await;
        assert_eq!(timerfd_probe::census(&clock).runtime_id, Some(second_id));
        assert_eq!(timerfd_probe::census(&clock).idle.len(), 1);
        drop(late_return);
        assert_eq!(timerfd_probe::census(&clock).idle.len(), 1);
    });
}

#[cfg(all(target_os = "linux", feature = "test-util"))]
#[tokio::test]
#[ignore = "remote-only timerfd reuse cost experiment"]
async fn real_clock_c6000_timerfd_reuse_cpu_smoke() {
    let iterations = 6_000;
    let started = Instant::now();
    for _ in 0..iterations {
        let mut future: Pin<Box<dyn Future<Output = ()>>> = Box::pin(sleep_ns(600_000_000_000));
        poll_pending(&mut future).await;
        drop(future);
    }
    let standalone_ns = started.elapsed().as_nanos();
    let clock = RealClock::new();
    let started = Instant::now();
    for _ in 0..iterations {
        let mut future = clock.clone().sleep(600_000_000_000);
        poll_pending(&mut future).await;
        drop(future);
    }
    let pooled_ns = started.elapsed().as_nanos();
    let cache = timerfd_probe::census(&clock);
    assert_eq!(cache.created, 1);
    assert_eq!(cache.idle.len(), 1);
    println!(
        "TIMERFD_REUSE_CPU_SMOKE iterations={iterations} standalone_ns={standalone_ns} pooled_ns={pooled_ns} pooled_fd_creations={} idle_fds={}",
        cache.created,
        cache.idle.len()
    );
}

/// A non-trivial sleep waits at least the requested duration (timing
/// semantics preserved by both the timerfd fast path and any fallback).
#[tokio::test]
#[ignore = "real-clock bounds require make test-core-clock-serial"]
async fn sleep_ns_waits_at_least_requested() {
    let want_ns = 5_000_000; // 5 ms
    let start = Instant::now();
    sleep_ns(want_ns).await;
    assert!(
        start.elapsed().as_nanos() as i64 >= want_ns,
        "slept less than requested"
    );
}

/// Zero / negative durations return promptly without arming a timer.
#[tokio::test]
#[ignore = "real-clock bounds require make test-core-clock-serial"]
async fn sleep_ns_zero_returns_fast() {
    let start = Instant::now();
    sleep_ns(0).await;
    sleep_ns(-1).await;
    assert!(start.elapsed() < std::time::Duration::from_millis(50));
}

#[test]
#[ignore = "real-clock bounds require make test-core-clock-serial"]
fn clocks_from_one_anchor_share_a_timeline() {
    let anchor = RealClockAnchor::now();
    let first = RealClock::from_anchor(anchor);
    std::thread::sleep(std::time::Duration::from_millis(1));
    let second = RealClock::from_anchor(anchor);

    assert!(first.now_ns() >= 1_000_000);
    assert!(second.now_ns() >= 1_000_000);
    assert!(first.now_ns().abs_diff(second.now_ns()) < 5_000_000);
}

/// The finest advance that still proves a high-resolution source.
///
/// Comfortably below the coarsest documented `GetTickCount64()` tick (10 ms)
/// and far above the step of any real high-resolution clock
/// (`QueryPerformanceCounter` ~100 ns, `clock_gettime` tens of ns), so the
/// assertion cannot be satisfied by a coarse source and cannot be missed by a
/// fine one.
const HIGH_RESOLUTION_LIMIT_NS: i64 = 1_000_000;

/// The finest non-zero advance across a monotonic reading sequence, or `None`
/// when it never advances.
fn finest_advance(reads: &[i64]) -> Option<i64> {
    reads
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .filter(|advance| *advance > 0)
        .min()
}

/// Whether a reading sequence advances in at least one step finer than
/// `limit_ns`.
fn advances_finer_than(reads: &[i64], limit_ns: i64) -> bool {
    finest_advance(reads).is_some_and(|finest| finest < limit_ns)
}

/// The run clock advances in steps finer than a Windows `GetTickCount64()`
/// tick.
///
/// The oracle selects a platform-conditional event-loop policy at startup
/// (`src/aiperf/cli.py:20` -> `src/aiperf/common/event_loop.py:64-94` at
/// oracle revision `ea6756d1`) for two Windows-only reasons: pyzmq's async
/// sockets need `add_reader`/`add_writer`, and before Python 3.13
/// `time.monotonic()` is `GetTickCount64()`, so the stock loop's clock
/// advances in whole ticks, fires timers up to a tick early, and reads elapsed
/// times in whole ticks (`event_loop.py:29-44`).
/// The native clock carries no such quantization and needs no policy switch:
/// `RealClock::now_ns` is `std::time::Instant::elapsed()`, which is
/// `QueryPerformanceCounter` on Windows, `CLOCK_MONOTONIC` on Linux and the
/// platform's monotonic `Instant` source on macOS.
///
/// This pins that property so a tick-granularity source fails here instead of
/// silently coarsening every measurement. The threshold is
/// [`HIGH_RESOLUTION_LIMIT_NS`] rather than the nominal 15.625 ms tick, because
/// `GetTickCount64()` is documented at 10-16 ms: a 15 ms advance must not pass.
/// `resolution_predicate_rejects_tick_quantized_and_frozen_sources` pins that
/// rejection deterministically. The per-read monotonicity assertion is a
/// backstop, not the pin's mechanism: a wall-clock source is also fine-grained
/// on these platforms, so only a tick counter trips the resolution assertion.
/// It is not a load-sensitive timing bound — contention can only widen
/// observed advances, never make a fine clock look coarse — so it belongs in
/// the ordinary parallel harness, and the Windows CI leg runs it beside the
/// serial-free `aiperf` suites.
#[test]
fn real_clock_advances_finer_than_a_windows_monotonic_tick() {
    const SAMPLES: usize = 100_000;

    let clock = RealClock::new();
    let mut reads = Vec::with_capacity(SAMPLES);
    let mut previous = clock.now_ns();
    reads.push(previous);
    for _ in 1..SAMPLES {
        let current = clock.now_ns();
        assert!(
            current >= previous,
            "monotonic reading regressed: {previous} -> {current}"
        );
        reads.push(current);
        previous = current;
    }

    let finest = finest_advance(&reads).unwrap_or_else(|| {
        panic!("the run clock never advanced over {SAMPLES} reads");
    });
    assert!(
        advances_finer_than(&reads, HIGH_RESOLUTION_LIMIT_NS),
        "the run clock never advanced by less than {HIGH_RESOLUTION_LIMIT_NS} ns \
         (finest observed advance: {finest} ns over {SAMPLES} reads)"
    );
}

/// The resolution predicate rejects exactly the coarse sources it claims to:
/// a frozen clock and every tick-quantized source in the documented
/// `GetTickCount64()` range, while accepting a fine one.
#[test]
fn resolution_predicate_rejects_tick_quantized_and_frozen_sources() {
    let fine: Vec<i64> = (0..1_000).map(|i| i * 100).collect();
    assert!(advances_finer_than(&fine, HIGH_RESOLUTION_LIMIT_NS));

    let frozen = vec![0_i64; 1_000];
    assert_eq!(finest_advance(&frozen), None);
    assert!(!advances_finer_than(&frozen, HIGH_RESOLUTION_LIMIT_NS));

    for tick_ns in [10_000_000_i64, 15_000_000, 15_625_000, 16_000_000] {
        let quantized: Vec<i64> = (0..1_000).map(|i| i * tick_ns).collect();
        assert!(
            !advances_finer_than(&quantized, HIGH_RESOLUTION_LIMIT_NS),
            "a {tick_ns} ns tick source must be rejected"
        );
    }
}

/// The anchored monotonic instant lies inside a bracket the caller can
/// observe, and the UTC side is a plausible post-2023 wall instant.
#[test]
fn real_anchor_pairs_utc_with_a_bracketed_monotonic_instant() {
    let clock = RealClock::new();
    let before = clock.now_ns();
    let anchor = clock
        .capture_utc_anchor(None, 1_000_000_000)
        .expect("a generous uncertainty budget admits a real anchor");
    let after = clock.now_ns();

    assert!(anchor.monotonic_ns >= before && anchor.monotonic_ns <= after);
    assert!(anchor.uncertainty_ns >= 0);
    assert!(anchor.utc_ns > 1_700_000_000_000_000_000);
}

/// A real clock reads its own UTC and refuses a conflicting authored epoch
/// rather than silently discarding it.
#[test]
fn real_clock_rejects_an_authored_epoch() {
    let clock = RealClock::new();
    assert_eq!(
        clock.capture_utc_anchor(Some(1), 1_000_000),
        Err(ClockAnchorError::AuthoredEpochUnsupported)
    );
}

/// The opt-in `aiperf_timing_anchor` observation reports the actual captured
/// anchor (not an estimate), gated to that DEBUG target only.
#[test]
fn capture_utc_anchor_reports_the_actual_anchor_on_the_opt_in_target() {
    // Tracing's callsite interest cache is process-wide; unrelated test
    // subscribers must not suppress this opt-in observation.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::capture_utc_anchor_reports_the_actual_anchor_on_the_opt_in_target"
        ),
        &[],
    ) {
        return;
    }
    #[derive(Clone, Default)]
    struct Capture(std::sync::Arc<std::sync::Mutex<Vec<(String, String)>>>);
    impl tracing::field::Visit for Capture {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            self.0
                .lock()
                .unwrap()
                .push((field.name().to_owned(), format!("{value:?}")));
        }
    }
    impl tracing::Subscriber for Capture {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == "aiperf_timing_anchor"
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            event.record(&mut self.clone());
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    let captured = Capture::default();
    let clock = RealClock::new();
    let anchor = tracing::subscriber::with_default(captured.clone(), || {
        // Register callsites against this dispatcher's opt-in DEBUG target.
        tracing::callsite::rebuild_interest_cache();
        clock
            .capture_utc_anchor(None, 1_000_000_000)
            .expect("a generous uncertainty budget admits a real anchor")
    });
    let fields: std::collections::BTreeMap<_, _> =
        captured.0.lock().unwrap().iter().cloned().collect();
    // The event reports exactly the values of the returned anchor.
    assert_eq!(
        fields.get("utc_ns").and_then(|v| v.parse::<i64>().ok()),
        Some(anchor.utc_ns),
        "{fields:?}"
    );
    assert_eq!(
        fields
            .get("monotonic_ns")
            .and_then(|v| v.parse::<i64>().ok()),
        Some(anchor.monotonic_ns),
        "{fields:?}"
    );
    assert_eq!(
        fields
            .get("uncertainty_ns")
            .and_then(|v| v.parse::<i64>().ok()),
        Some(anchor.uncertainty_ns),
        "{fields:?}"
    );
    assert_eq!(
        fields.get("process_id").and_then(|v| v.parse::<u32>().ok()),
        Some(std::process::id()),
        "{fields:?}"
    );
}

/// A negative budget is rejected before the wall-clock read, identically to
/// the virtual default body.
#[test]
fn negative_max_uncertainty_is_rejected() {
    let clock = RealClock::new();
    assert_eq!(
        clock.capture_utc_anchor(None, -1),
        Err(ClockAnchorError::InvalidUncertainty(-1))
    );
}
