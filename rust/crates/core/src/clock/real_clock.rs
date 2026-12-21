// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Real wall-clock time with ns-precision timers.
//!
//! The **live** [`Clock`] backend. `now_ns` is a monotonic reading; `sleep` on
//! Linux arms a `timerfd` (CLOCK_MONOTONIC) and awaits it via tokio's IO reactor
//! ([`tokio::io::unix::AsyncFd`]) — real nanosecond-resolution async sleeps, not
//! `tokio::time`'s 1 ms wheel. Non-Linux falls back to `tokio::time` (coarser).
//!
//! Real timers jitter, so this backend is **not** deterministic — it is for
//! high-throughput live execution; use [`SimClock`](crate::clock::sim_clock) for
//! reproducible runs.

use crate::clock::{Clock, ClockAnchorError, UtcMonotonicAnchor};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
#[cfg(target_os = "linux")]
use std::{
    cell::RefCell,
    os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd},
};
#[cfg(target_os = "linux")]
use tokio::{io::unix::AsyncFd, runtime::Id};

const UTC_ANCHOR_SAMPLES: usize = 32;
#[cfg(target_os = "linux")]
const MAX_IDLE_TIMERFDS: usize = 64;

#[cfg(target_os = "linux")]
#[derive(Default)]
struct TimerFdCache {
    runtime_id: Option<Id>,
    idle: Vec<AsyncFd<OwnedFd>>,
    #[cfg(feature = "test-util")]
    created: usize,
}

#[cfg(target_os = "linux")]
struct TimerFdLease {
    clock: Rc<RealClock>,
    runtime_id: Id,
    fd: Option<AsyncFd<OwnedFd>>,
    armed: bool,
    reusable: bool,
}

#[cfg(target_os = "linux")]
impl TimerFdLease {
    async fn sleep(&mut self, duration_ns: i64) -> std::io::Result<()> {
        let result = async {
            let fd = self
                .fd
                .as_ref()
                .ok_or_else(|| std::io::Error::other("timerfd lease was returned"))?;
            arm_timerfd(fd.get_ref().as_raw_fd(), duration_ns)?;
            self.armed = true;
            wait_timerfd(fd).await?;
            self.armed = false;
            Ok(())
        }
        .await;
        if result.is_err() {
            self.reusable = false;
        }
        result
    }

    /// Arm this lease at an absolute `CLOCK_MONOTONIC` deadline and await it.
    ///
    /// A deadline already in the past fires immediately, exactly as an expired
    /// absolute timer does.
    async fn sleep_until(&mut self, deadline_abs_ns: i64) -> std::io::Result<()> {
        let result = async {
            let fd = self
                .fd
                .as_ref()
                .ok_or_else(|| std::io::Error::other("timerfd lease was returned"))?;
            arm_timerfd_absolute(fd.get_ref().as_raw_fd(), deadline_abs_ns)?;
            self.armed = true;
            wait_timerfd(fd).await?;
            self.armed = false;
            Ok(())
        }
        .await;
        if result.is_err() {
            self.reusable = false;
        }
        result
    }
}

#[cfg(target_os = "linux")]
impl Drop for TimerFdLease {
    fn drop(&mut self) {
        let Some(fd) = self.fd.take() else {
            return;
        };
        if !self.reusable || (self.armed && arm_timerfd(fd.get_ref().as_raw_fd(), 0).is_err()) {
            return;
        }
        let mut cache = self.clock.timerfds.borrow_mut();
        if cache.runtime_id == Some(self.runtime_id) && cache.idle.len() < MAX_IDLE_TIMERFDS {
            cache.idle.push(fd);
        }
    }
}

/// Copyable monotonic origin shared by cooperating real-clock runtimes.
///
/// Thread-per-core and remote-executor adapters construct one [`RealClock`] per
/// reactor. Giving every instance the same anchor keeps scheduler, transport,
/// and observer timestamps on one nanosecond timeline without sharing a clock
/// object or placing synchronization on the hot path.
#[derive(Clone, Copy, Debug)]
pub struct RealClockAnchor {
    start: Instant,
}

impl RealClockAnchor {
    /// Capture a fresh monotonic origin.
    pub fn now() -> Self {
        Self {
            start: Instant::now(),
        }
    }

    /// Nanoseconds elapsed on this timeline since the anchor was captured.
    ///
    /// The allocation-free `now_ns` reader for callers that hold a copyable
    /// [`RealClockAnchor`] (it is `Copy`/`Send`) rather than an `Rc<RealClock>`.
    /// Same monotonic reading as [`RealClock::now_ns`], so both sit on one
    /// timeline — the entry point for `Send` contexts (e.g. a multi-threaded
    /// server) that cannot hold the `!Send` `Rc<RealClock>` across an await.
    pub fn now_ns(&self) -> i64 {
        self.start.elapsed().as_nanos() as i64
    }

    /// The monotonic instant this anchor was captured at.
    ///
    /// Two anchors are directly comparable on the one process-wide monotonic
    /// timeline, so a caller can assert ordering — for example that an
    /// execution anchor was captured after a preparation probe finished —
    /// without mapping anything to wall-clock time. This is not serialized and
    /// is not part of any wire contract.
    pub fn instant(&self) -> Instant {
        self.start
    }
}

/// The process-wide monotonic origin, captured on first use.
///
/// `aiperf`'s entry point calls this before any dispatch so the anchor is the
/// earliest reading the process can take. Everything recorded afterwards
/// ([`process_elapsed_ns`]) is then an offset from process start rather than
/// from whichever subsystem happened to read a clock first, which is what lets
/// preparation and execution be placed on one wall-clock line.
///
/// Not serialized and not a wire contract: it is a local monotonic origin.
pub fn process_anchor() -> RealClockAnchor {
    static PROCESS: OnceLock<RealClockAnchor> = OnceLock::new();
    *PROCESS.get_or_init(RealClockAnchor::now)
}

/// Nanoseconds since the process-wide origin ([`process_anchor`]).
pub fn process_elapsed_ns() -> i64 {
    process_anchor().now_ns()
}

/// Monotonic wall clock with ns-precision `timerfd` sleeps.
///
/// Linux reuses at most 64 idle registrations within this clock and one Tokio
/// runtime. Active waits own distinct descriptors; cancellation disarms before
/// caching, and a runtime change discards registrations from the old IO driver.
pub struct RealClock {
    start: Instant,
    #[cfg(target_os = "linux")]
    timerfds: RefCell<TimerFdCache>,
}

impl RealClock {
    /// Construct a real clock with a fresh monotonic origin.
    pub fn new() -> Rc<Self> {
        Self::from_anchor(RealClockAnchor::now())
    }

    /// Construct a reactor-local clock on an existing shared timeline.
    pub fn from_anchor(anchor: RealClockAnchor) -> Rc<Self> {
        Rc::new(RealClock {
            start: anchor.start,
            #[cfg(target_os = "linux")]
            timerfds: RefCell::new(TimerFdCache::default()),
        })
    }

    #[cfg(target_os = "linux")]
    fn timerfd_lease(self: Rc<Self>) -> std::io::Result<TimerFdLease> {
        let runtime_id = tokio::runtime::Handle::current().id();
        let (cached, retired) = {
            let mut cache = self.timerfds.borrow_mut();
            let retired = if cache.runtime_id != Some(runtime_id) {
                // AsyncFd registrations belong to their original IO driver.
                cache.runtime_id = Some(runtime_id);
                std::mem::take(&mut cache.idle)
            } else {
                Vec::new()
            };
            (cache.idle.pop(), retired)
        };
        // Deregistration can drop stored wakers; release the cache borrow first.
        drop(retired);
        let fd = match cached {
            Some(fd) => fd,
            None => {
                let fd = register_timerfd(create_timerfd()?)?;
                #[cfg(feature = "test-util")]
                {
                    self.timerfds.borrow_mut().created += 1;
                }
                fd
            }
        };
        Ok(TimerFdLease {
            clock: self,
            runtime_id,
            fd: Some(fd),
            armed: false,
            reusable: true,
        })
    }

    #[cfg(target_os = "linux")]
    async fn sleep_reusing_timerfd(self: Rc<Self>, duration_ns: i64) {
        if duration_ns <= 0 {
            tokio::task::yield_now().await;
            return;
        }
        let started = Instant::now();
        let result = match self.timerfd_lease() {
            Ok(mut lease) => lease.sleep(duration_ns).await,
            Err(error) => Err(error),
        };
        if result.is_err() {
            sleep_remaining_ns(duration_ns, started).await;
        }
    }

    /// Arm the absolute deadline on a `CLOCK_MONOTONIC` `timerfd` and await it.
    ///
    /// The deadline is pinned in the kernel, so descriptor checkout and reactor
    /// registration cost cannot be added to the wake. A relative arm counts
    /// from the instant the timer is armed rather than from the instant the
    /// deadline was read, so that cost lands on every wake.
    #[cfg(target_os = "linux")]
    async fn sleep_until_reusing_timerfd(self: Rc<Self>, deadline_ns: i64) {
        let remaining_ns = deadline_ns.saturating_sub(self.now_ns());
        if remaining_ns <= 0 {
            tokio::task::yield_now().await;
            return;
        }
        let started = Instant::now();
        // `Instant` is `CLOCK_MONOTONIC` on Linux, so this clock's timeline and
        // the kernel's absolute monotonic reading differ by one constant
        // offset. Reading the kernel clock after the timeline reading keeps the
        // derived absolute deadline at or after the true one: the arm can be
        // late by the bracket between the two reads, never early.
        let absolute_ns = match monotonic_ns() {
            Ok(monotonic_now_ns) => monotonic_now_ns.saturating_add(remaining_ns),
            Err(_) => {
                sleep_remaining_ns(remaining_ns, started).await;
                return;
            }
        };
        let result = match self.timerfd_lease() {
            Ok(mut lease) => lease.sleep_until(absolute_ns).await,
            Err(error) => Err(error),
        };
        if result.is_err() {
            sleep_remaining_ns(remaining_ns, started).await;
        }
    }
}

impl Clock for RealClock {
    fn now_ns(&self) -> i64 {
        self.start.elapsed().as_nanos() as i64
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        #[cfg(target_os = "linux")]
        {
            Box::pin(self.sleep_reusing_timerfd(duration_ns))
        }
        #[cfg(not(target_os = "linux"))]
        {
            Box::pin(sleep_ns(duration_ns))
        }
    }

    /// Linux arms the absolute deadline itself; every other target keeps the
    /// derived-duration default body.
    #[cfg(target_os = "linux")]
    fn sleep_until(self: Rc<Self>, deadline_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        Box::pin(self.sleep_until_reusing_timerfd(deadline_ns))
    }

    /// Calibrate the run's UTC pairing from the tightest of 32 read brackets.
    ///
    /// Brackets each wall-clock read between two monotonic reads, retaining the
    /// first tightest bracket so preemption outliers do not shift the pairing.
    /// The wall instant is paired with that bracket's midpoint and the
    /// half-bracket becomes the anchor's uncertainty. `now_ns` here is an
    /// offset from this clock's shared [`RealClockAnchor`], so the anchored
    /// instant sits on the same timeline as every scheduler and measurement
    /// timestamp in the run.
    fn capture_utc_anchor(
        &self,
        authored_utc_epoch_ns: Option<i64>,
        max_uncertainty_ns: i64,
    ) -> Result<UtcMonotonicAnchor, ClockAnchorError> {
        if max_uncertainty_ns < 0 {
            return Err(ClockAnchorError::InvalidUncertainty(max_uncertainty_ns));
        }
        // Fail closed rather than ignore: silently discarding an authored epoch
        // would make the run's UTC labels differ from what the user wrote.
        if authored_utc_epoch_ns.is_some() {
            return Err(ClockAnchorError::AuthoredEpochUnsupported);
        }

        let anchor = calibrate_utc_anchor(max_uncertainty_ns, || {
            let first_ns = self.now_ns();
            let wall = SystemTime::now();
            let second_ns = self.now_ns();
            (first_ns, wall, second_ns)
        })?;
        // Observe the actual calibration only for opt-in timing proofs; normal
        // captures add no clock or process-id reads.
        if tracing::enabled!(target: "aiperf_timing_anchor", tracing::Level::DEBUG) {
            tracing::debug!(
                target: "aiperf_timing_anchor",
                utc_ns = anchor.utc_ns,
                monotonic_ns = anchor.monotonic_ns,
                uncertainty_ns = anchor.uncertainty_ns,
                process_id = std::process::id(),
                "captured the run's UTC/monotonic anchor"
            );
        }
        Ok(anchor)
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> crate::clock::RunOutcome {
        crate::clock::drive_local(body)
    }
}

fn calibrate_utc_anchor(
    max_uncertainty_ns: i64,
    mut sample: impl FnMut() -> (i64, SystemTime, i64),
) -> Result<UtcMonotonicAnchor, ClockAnchorError> {
    let mut best = sample();
    for _ in 1..UTC_ANCHOR_SAMPLES {
        let candidate = sample();
        // Compare in i128 so even an overflowing or regressed bracket is
        // selected by its mathematical width before validating the winner.
        if i128::from(candidate.2) - i128::from(candidate.0)
            < i128::from(best.2) - i128::from(best.0)
        {
            best = candidate;
        }
    }
    let (first_ns, wall, second_ns) = best;
    let wall = wall
        .duration_since(UNIX_EPOCH)
        .map_err(|_| ClockAnchorError::BeforeUnixEpoch(0))?;

    if second_ns < first_ns {
        return Err(ClockAnchorError::MonotonicRegression {
            first_ns,
            second_ns,
        });
    }
    let nanos = wall.as_nanos();
    let utc_ns = i64::try_from(nanos).map_err(|_| ClockAnchorError::EpochOutOfRange(nanos))?;

    let bracket_ns = second_ns
        .checked_sub(first_ns)
        .ok_or(ClockAnchorError::AnchorArithmeticOverflow)?;
    let uncertainty_ns = bracket_ns / 2;
    if uncertainty_ns > max_uncertainty_ns {
        return Err(ClockAnchorError::UncertaintyExceeded {
            observed_ns: uncertainty_ns,
            max_ns: max_uncertainty_ns,
        });
    }
    let monotonic_ns = first_ns
        .checked_add(uncertainty_ns)
        .ok_or(ClockAnchorError::AnchorArithmeticOverflow)?;

    UtcMonotonicAnchor::new(utc_ns, monotonic_ns, uncertainty_ns)
}

/// Sleep for `duration_ns` on this platform's most precise timer — a
/// `CLOCK_MONOTONIC` `timerfd` awaited through tokio's IO reactor on Linux, or
/// `tokio::time` elsewhere. This standalone path uses the same nanosecond
/// primitive as [`RealClock::sleep`] but owns its descriptor per call instead
/// of using the reactor-local clock's idle cache. It is a `Send` future so `Send`-bound
/// callers (a multi-threaded server whose tasks cannot hold the `!Send`
/// `Rc<RealClock>`) get the same nanosecond-resolution sleep without the coarse
/// `tokio::time` 1 ms wheel. Non-positive durations resolve after a single yield.
#[cfg(target_os = "linux")]
pub async fn sleep_ns(duration_ns: i64) {
    if duration_ns <= 0 {
        tokio::task::yield_now().await;
        return;
    }

    // Fast path: ns-precision `timerfd`. On any syscall failure (e.g. fd
    // pressure — EMFILE/ENFILE from `timerfd_create`, or reactor registration
    // failure) degrade gracefully to `tokio::time` instead of aborting the run.
    let started = Instant::now();
    if timerfd_sleep_ns(duration_ns).await.is_ok() {
        return;
    }

    sleep_remaining_ns(duration_ns, started).await;
}

#[cfg(target_os = "linux")]
async fn sleep_remaining_ns(duration_ns: i64, started: Instant) {
    // Fallback: sleep for whatever time remains of the requested duration.
    let elapsed_ns = started.elapsed().as_nanos();
    let remaining_ns = (duration_ns as u128).saturating_sub(elapsed_ns);
    if remaining_ns > 0 {
        tokio::time::sleep(std::time::Duration::from_nanos(remaining_ns as u64)).await;
    } else {
        tokio::task::yield_now().await;
    }
}

/// Arm a one-shot monotonic `timerfd` for `duration_ns` and await its
/// expiration via tokio's IO reactor. Returns `Err` (without panicking) on any
/// syscall failure so the caller can fall back to a coarser sleep.
#[cfg(target_os = "linux")]
async fn timerfd_sleep_ns(duration_ns: i64) -> std::io::Result<()> {
    let owned = create_timerfd()?;
    arm_timerfd(owned.as_raw_fd(), duration_ns)?;
    let afd = register_timerfd(owned)?;
    wait_timerfd(&afd).await
}

#[cfg(target_os = "linux")]
fn register_timerfd(fd: OwnedFd) -> std::io::Result<AsyncFd<OwnedFd>> {
    // SAFETY: `fd` owns a valid timerfd. `AsyncFd` takes that ownership and
    // keeps the same descriptor open for its entire registration lifetime.
    unsafe { AsyncFd::register(fd) }.map_err(|error| error.into_parts().1)
}

#[cfg(target_os = "linux")]
fn create_timerfd() -> std::io::Result<OwnedFd> {
    let fd = unsafe {
        libc::timerfd_create(
            libc::CLOCK_MONOTONIC,
            libc::TFD_NONBLOCK | libc::TFD_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // Take ownership immediately so the fd is closed on any early return.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

#[cfg(target_os = "linux")]
fn arm_timerfd(fd: RawFd, duration_ns: i64) -> std::io::Result<()> {
    const NANOS_PER_SEC: i64 = 1_000_000_000;
    let spec = libc::itimerspec {
        it_interval: libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        },
        it_value: libc::timespec {
            tv_sec: (duration_ns / NANOS_PER_SEC) as libc::time_t,
            tv_nsec: (duration_ns % NANOS_PER_SEC) as libc::c_long,
        },
    };
    if unsafe { libc::timerfd_settime(fd, 0, &spec, std::ptr::null_mut()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// The kernel's absolute `CLOCK_MONOTONIC` reading in nanoseconds.
///
/// [`RealClock::now_ns`] counts from a per-anchor origin on the same clock, so
/// the two readings differ by one constant offset. Callers convert a timeline
/// deadline to an absolute one by adding a remaining duration to this reading.
#[cfg(target_os = "linux")]
// `time_t` and `c_long` are `i64` on 64-bit Linux but narrower on some Unix
// targets, so the widening conversions are only "useless" on some platforms.
#[allow(clippy::useless_conversion)]
fn monotonic_ns() -> std::io::Result<i64> {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `now` is a valid, writable `timespec` out-parameter.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(i64::from(now.tv_sec)
        .saturating_mul(1_000_000_000)
        .saturating_add(i64::from(now.tv_nsec)))
}

/// Arm a one-shot monotonic `timerfd` at an absolute `CLOCK_MONOTONIC`
/// nanosecond deadline (`TFD_TIMER_ABSTIME`).
///
/// The deadline is pinned when the timer is armed, so the caller's work between
/// reading the clock and reaching this call is not added to the wake. A
/// deadline already in the past fires immediately.
#[cfg(target_os = "linux")]
fn arm_timerfd_absolute(fd: RawFd, deadline_abs_ns: i64) -> std::io::Result<()> {
    const NANOS_PER_SEC: i64 = 1_000_000_000;
    let deadline_abs_ns = deadline_abs_ns.max(0);
    let tv_sec = (deadline_abs_ns / NANOS_PER_SEC) as libc::time_t;
    let mut tv_nsec = (deadline_abs_ns % NANOS_PER_SEC) as libc::c_long;
    // `it_value == {0, 0}` disarms the timer instead of arming it, so an exact
    // second boundary must still name a nonzero instant.
    if tv_sec == 0 && tv_nsec == 0 {
        tv_nsec = 1;
    }
    let spec = libc::itimerspec {
        it_interval: libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        },
        it_value: libc::timespec { tv_sec, tv_nsec },
    };
    if unsafe { libc::timerfd_settime(fd, libc::TFD_TIMER_ABSTIME, &spec, std::ptr::null_mut()) }
        != 0
    {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Nanoseconds remaining until `fd` expires, from `timerfd_gettime`.
///
/// Only the opt-in timing probes read a registration back; no product path does.
#[cfg(all(target_os = "linux", feature = "test-util"))]
// `time_t` and `c_long` are `i64` on 64-bit Linux but narrower on some Unix
// targets, so the widening conversions are only "useless" on some platforms.
#[allow(clippy::useless_conversion)]
fn timerfd_remaining_ns(fd: RawFd) -> std::io::Result<i64> {
    const NANOS_PER_SEC: i64 = 1_000_000_000;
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
    // SAFETY: `spec` is a valid, writable `itimerspec` out-parameter.
    if unsafe { libc::timerfd_gettime(fd, &mut spec) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(i64::from(spec.it_value.tv_sec)
        .saturating_mul(NANOS_PER_SEC)
        .saturating_add(i64::from(spec.it_value.tv_nsec)))
}

#[cfg(target_os = "linux")]
async fn wait_timerfd(afd: &AsyncFd<OwnedFd>) -> std::io::Result<()> {
    loop {
        let mut guard = afd.readable().await?;
        let raw = afd.get_ref().as_raw_fd();
        match guard.try_io(|_| {
            let mut buf = [0u8; 8];
            let n = unsafe { libc::read(raw, buf.as_mut_ptr() as *mut libc::c_void, 8) };
            if n < 0 {
                // Surface the real errno; `try_io` maps EWOULDBLOCK/EAGAIN back
                // to `WouldBlock` (a spurious wakeup → retry) and any other
                // error to `Err` below (→ fallback), so a genuine read failure
                // is never mistaken for timer expiration.
                Err(std::io::Error::last_os_error())
            } else {
                Ok(())
            }
        }) {
            Ok(Ok(())) => {
                // A consumed one-shot cannot become readable again until it
                // is rearmed. Do not carry its cached readiness into reuse.
                guard.clear_ready();
                return Ok(());
            }
            Ok(Err(e)) => return Err(e), // genuine read error → fall back
            Err(_would_block) => continue, // stale readiness: retry the new deadline
        }
    }
}

/// Non-Linux fallback for [`sleep_ns`]: `tokio::time` (coarser than a `timerfd`).
#[cfg(not(target_os = "linux"))]
pub async fn sleep_ns(duration_ns: i64) {
    if duration_ns <= 0 {
        tokio::task::yield_now().await;
    } else {
        tokio::time::sleep(std::time::Duration::from_nanos(duration_ns as u64)).await;
    }
}

/// Linux timer-registration probes for integration and benchmark evidence.
#[cfg(all(target_os = "linux", feature = "test-util"))]
#[doc(hidden)]
pub mod test_support {
    use super::*;

    /// A read-only snapshot of this clock's reactor-local timer cache.
    pub struct TimerFdCensus {
        /// Runtime owning the current idle registrations.
        pub runtime_id: Option<Id>,
        /// Raw identities of idle descriptors, without transferring ownership.
        pub idle: Vec<RawFd>,
        /// Number of registrations created by this clock.
        pub created: usize,
        /// Maximum number of idle registrations retained by the cache.
        pub max_idle: usize,
    }

    /// An owned active registration that follows the production return path.
    pub struct TimerFdProbeLease(TimerFdLease);

    impl TimerFdProbeLease {
        /// Inspect the active descriptor without taking or closing it.
        pub fn raw_fd(&self) -> Option<RawFd> {
            self.0.fd.as_ref().map(|fd| fd.get_ref().as_raw_fd())
        }

        /// Arm this registration at an absolute `CLOCK_MONOTONIC` deadline
        /// through the production absolute-arm path.
        ///
        /// Bypasses the lease's `armed` bookkeeping, so the descriptor can be
        /// cached still armed. That is sound: checkout always re-arms, which
        /// resets the expiration counter, and `wait_timerfd` retries a stale
        /// readiness rather than completing on it.
        pub fn arm_absolute(&self, deadline_abs_ns: i64) -> std::io::Result<()> {
            let fd = self
                .raw_fd()
                .ok_or_else(|| std::io::Error::other("timerfd lease was returned"))?;
            arm_timerfd_absolute(fd, deadline_abs_ns)
        }

        /// Arm this registration for a relative duration through the production
        /// relative-arm path, so a probe can show the two differ.
        pub fn arm_relative(&self, duration_ns: i64) -> std::io::Result<()> {
            let fd = self
                .raw_fd()
                .ok_or_else(|| std::io::Error::other("timerfd lease was returned"))?;
            arm_timerfd(fd, duration_ns)
        }

        /// Nanoseconds remaining until this registration expires.
        pub fn remaining_ns(&self) -> std::io::Result<i64> {
            let fd = self
                .raw_fd()
                .ok_or_else(|| std::io::Error::other("timerfd lease was returned"))?;
            timerfd_remaining_ns(fd)
        }
    }

    /// Observe idle ownership and allocation counts without changing the cache.
    pub fn census(clock: &RealClock) -> TimerFdCensus {
        let cache = clock.timerfds.borrow();
        TimerFdCensus {
            runtime_id: cache.runtime_id,
            idle: cache
                .idle
                .iter()
                .map(|fd| fd.get_ref().as_raw_fd())
                .collect(),
            created: cache.created,
            max_idle: MAX_IDLE_TIMERFDS,
        }
    }

    /// Hold a production registration independently of a sleep future.
    pub fn lease(clock: Rc<RealClock>) -> std::io::Result<TimerFdProbeLease> {
        clock.timerfd_lease().map(TimerFdProbeLease)
    }

    /// The kernel's absolute `CLOCK_MONOTONIC` reading in nanoseconds.
    pub fn monotonic_now_ns() -> std::io::Result<i64> {
        super::monotonic_ns()
    }

    /// Transfer a test-owned descriptor into the current runtime's idle cache.
    pub fn seed_idle(clock: &RealClock, fd: OwnedFd) -> std::io::Result<()> {
        let fd = register_timerfd(fd)?;
        let mut cache = clock.timerfds.borrow_mut();
        cache.runtime_id = Some(tokio::runtime::Handle::current().id());
        cache.idle.push(fd);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scripted_anchor(
        samples: [(i64, u64, i64); UTC_ANCHOR_SAMPLES],
        budget: i64,
    ) -> Result<UtcMonotonicAnchor, ClockAnchorError> {
        let mut samples = samples.into_iter();
        let result = calibrate_utc_anchor(budget, || {
            let (first, wall, second) = samples.next().expect("exactly 32 samples");
            (
                first,
                UNIX_EPOCH + std::time::Duration::from_nanos(wall),
                second,
            )
        });
        assert!(samples.next().is_none());
        result
    }

    #[test]
    fn utc_anchor_selects_the_tightest_sample() {
        let mut samples = [(100, 1_000, 200); UTC_ANCHOR_SAMPLES];
        samples[17] = (300, 2_000, 305);
        assert_eq!(
            scripted_anchor(samples, 100),
            UtcMonotonicAnchor::new(2_000, 302, 2)
        );
    }

    #[test]
    fn utc_anchor_keeps_the_first_tightest_sample_on_ties() {
        let mut samples = [(100, 1_000, 200); UTC_ANCHOR_SAMPLES];
        samples[3] = (300, 2_000, 304);
        samples[19] = (500, 3_000, 504);
        assert_eq!(
            scripted_anchor(samples, 100),
            UtcMonotonicAnchor::new(2_000, 302, 2)
        );
    }

    #[test]
    fn utc_anchor_wide_outliers_do_not_exceed_the_budget() {
        let mut samples = [(100, 1_000, 10_100); UTC_ANCHOR_SAMPLES];
        samples[31] = (20_000, 2_000, 20_002);
        assert_eq!(
            scripted_anchor(samples, 1),
            UtcMonotonicAnchor::new(2_000, 20_001, 1)
        );
    }

    #[test]
    fn utc_anchor_rejects_selected_regression_and_overflow() {
        let mut samples = [(100, 1_000, 200); UTC_ANCHOR_SAMPLES];
        samples[31] = (300, 2_000, 299);
        assert_eq!(
            scripted_anchor(samples, 100),
            Err(ClockAnchorError::MonotonicRegression {
                first_ns: 300,
                second_ns: 299,
            })
        );
        assert_eq!(
            scripted_anchor([(i64::MIN, 1_000, i64::MAX); UTC_ANCHOR_SAMPLES], i64::MAX),
            Err(ClockAnchorError::AnchorArithmeticOverflow)
        );
    }

    #[test]
    fn utc_anchor_ignores_an_overflowing_outlier() {
        let mut samples = [(i64::MIN, 1_000, i64::MAX); UTC_ANCHOR_SAMPLES];
        samples[31] = (100, 2_000, 102);
        assert_eq!(
            scripted_anchor(samples, 1),
            UtcMonotonicAnchor::new(2_000, 101, 1)
        );
    }

    #[test]
    fn utc_anchor_rejects_a_tightest_sample_over_budget() {
        assert_eq!(
            scripted_anchor([(100, 1_000, 106); UTC_ANCHOR_SAMPLES], 2),
            Err(ClockAnchorError::UncertaintyExceeded {
                observed_ns: 3,
                max_ns: 2,
            })
        );
    }
}
