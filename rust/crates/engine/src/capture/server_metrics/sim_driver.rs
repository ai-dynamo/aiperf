// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Virtual-clock driver for server-metrics sidecar tests.
//!
//! [`drive`] runs a body on a current-thread `LocalSet` over a [`SimClock`]. It
//! advances virtual time event by event whenever the body parks without a
//! wake, and waits for physical wakes (SQLite writes on `spawn_blocking`
//! threads) without advancing virtual time. Mirrors the driving discipline in
//! `tests/runtime/integration/timing_phase_runner.rs`.
//!
//! The pump itself never reads wall-clock time. A separate watchdog thread
//! armed by [`drive`] owns hang detection: a deadlock in which the pump parks
//! waiting for a wake that never comes fails the test with a "suspected
//! deadlock" panic instead of parking forever, under every invocation (plain
//! `cargo test` included), not only under a runner with its own timeout. A
//! hang inside a synchronous `poll` on the pump thread itself (a blocked lock
//! or write) is outside the watchdog's reach; only an outer runner bounds it.
//!
//! Test-only source: the engine unit tests declare it as a `#[cfg(test)]`
//! module and the engine integration suite attaches the same file by path, so
//! it is never compiled into the library.

use std::future::Future;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, JoinHandle, Thread};
use std::time::Duration;

use aiperf_core::clock::SimClock;

/// Defensive hang watchdog for one driven body, not a latency bound.
///
/// Real wall-clock time, deliberately not the virtual clock: the watchdog
/// never advances virtual time and never decides what the pump does next. It
/// only turns a body that can make no further progress (no wake, no pending
/// virtual timer) into a bounded failure. The bound is generous because the
/// driven bodies wait on fsync-bound SQLite writes and synchronous JSONL
/// writes that can queue behind a concurrent build's writeback on a shared runner; a slow disk must
/// not fail a healthy run, and a real hang still fails, only later.
pub const DRIVE_HANG_WATCHDOG: Duration = Duration::from_secs(300);

/// Drive `body` to completion over `clock` under [`DRIVE_HANG_WATCHDOG`].
pub fn drive<T>(clock: Rc<SimClock>, body: impl Future<Output = T>) -> T {
    drive_with_hang_watchdog(clock, body, DRIVE_HANG_WATCHDOG)
}

/// Drive `body` to completion over `clock`, failing with a "suspected
/// deadlock" panic if it has not completed after `watchdog` of wall time.
///
/// `watchdog` is a hang guard only; tests that prove the guard fires pass a
/// short one, every other caller uses [`drive`].
pub fn drive_with_hang_watchdog<T>(
    clock: Rc<SimClock>,
    body: impl Future<Output = T>,
    watchdog: Duration,
) -> T {
    let expired = Arc::new(AtomicBool::new(false));
    let _armed = HangWatchdog::arm(watchdog, expired.clone(), thread::current());
    pump_virtual_time(&clock, body, &expired, watchdog)
}

struct FlagWaker {
    flag: Arc<AtomicBool>,
    pump: Thread,
}

impl Wake for FlagWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.flag.store(true, Ordering::SeqCst);
        self.pump.unpark();
    }
}

/// The virtual-time pump. It reads no wall clock: `expired` is set only by
/// the [`HangWatchdog`] thread, and `watchdog` is used only in the failure
/// message.
fn pump_virtual_time<T>(
    clock: &SimClock,
    body: impl Future<Output = T>,
    expired: &AtomicBool,
    watchdog: Duration,
) -> T {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");
    let guard = runtime.enter();
    let local = tokio::task::LocalSet::new();
    let mut future = Box::pin(local.run_until(body));
    let flag = Arc::new(AtomicBool::new(true));
    let waker = Waker::from(Arc::new(FlagWaker {
        flag: flag.clone(),
        pump: thread::current(),
    }));
    let mut context = Context::from_waker(&waker);
    let completed = 'pump: loop {
        // Also catches a livelock that keeps waking or advancing virtual time
        // without ever completing.
        if expired.load(Ordering::SeqCst) {
            break 'pump None;
        }
        flag.store(false, Ordering::SeqCst);
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => break 'pump Some(output),
            Poll::Pending if flag.load(Ordering::SeqCst) => continue,
            Poll::Pending => match clock.next_event_time() {
                Some(at_ns) => clock.advance_to(at_ns),
                None => {
                    // SQLite writes complete on real blocking threads, without
                    // a virtual timer. Wait for their wake instead of treating
                    // a CPU-dependent number of polls as a deadlock. An early
                    // unpark retains its token, and the flag loop handles
                    // spurious returns without polling the future. The
                    // watchdog thread unparks this thread when it expires.
                    while !flag.load(Ordering::SeqCst) {
                        if expired.load(Ordering::SeqCst) {
                            break 'pump None;
                        }
                        thread::park();
                    }
                }
            },
        }
    };
    if let Some(output) = completed {
        return output;
    }
    let (now_ns, next_event_ns) = (clock.now_ns(), clock.next_event_time());
    // Dropping a runtime waits for blocking tasks that already started, so a
    // stuck `spawn_blocking` task would keep the test hung and this failure
    // would never surface. Release the body and the runtime without waiting;
    // any stuck blocking thread is detached and ends with the test process.
    drop(future);
    drop(local);
    drop(guard);
    runtime.shutdown_background();
    suspected_deadlock(now_ns, next_event_ns, watchdog)
}

/// Fail the drive once the hang watchdog has expired.
#[cold]
fn suspected_deadlock(now_ns: i64, next_event_ns: Option<i64>, watchdog: Duration) -> ! {
    panic!(
        "suspected deadlock: the server-metrics sim driver's body did not complete within \
         the {watchdog:?} hang watchdog (a hang guard, not a latency bound); virtual time \
         {now_ns} ns, next virtual event {next_event_ns:?}",
    )
}

/// A watchdog thread that, after `bound`, marks the drive expired and unparks
/// the pump. Dropping it (on completion or unwind) disarms it immediately.
struct HangWatchdog {
    disarm: Option<mpsc::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl HangWatchdog {
    fn arm(bound: Duration, expired: Arc<AtomicBool>, pump: Thread) -> Self {
        let (disarm, disarmed) = mpsc::channel::<()>();
        let thread = thread::Builder::new()
            .name("server-metrics-sim-hang-watchdog".to_string())
            .spawn(move || {
                if let Err(mpsc::RecvTimeoutError::Timeout) = disarmed.recv_timeout(bound) {
                    expired.store(true, Ordering::SeqCst);
                    pump.unpark();
                }
            })
            .expect("spawn the sim driver hang watchdog");
        Self {
            disarm: Some(disarm),
            thread: Some(thread),
        }
    }
}

impl Drop for HangWatchdog {
    fn drop(&mut self) {
        // Disconnecting the channel wakes the watchdog at once.
        drop(self.disarm.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
