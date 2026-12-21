// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Async task runtime for the dataflow executor, on **tokio**.
//!
//! The dataflow is genuinely async: nodes are `spawn_local` tasks on a tokio
//! `current_thread` runtime + `LocalSet`. Each trace runs single-threaded, so
//! its state stays `Rc`/`RefCell` with no locks on the hot path; futures are
//! `!Send`, and parallelism comes from running many traces across threads.
//!
//! Time is **not** `tokio::time` — that timer wheel is 1 ms-granular and would
//! destroy the µs/ns firing gates. Instead virtual time is the ns-exact
//! [`SimClock`], advanced by an idle-pump: [`drive_sim`] polls the `LocalSet` to quiescence (draining all
//! same-instant work), then fast-forwards the clock to the next scheduled event
//! (waking heap-ordered sleepers), and repeats — the offline-DES driver loop,
//! with tokio owning task scheduling.
//!
//! This puts one obligation on every body run under virtual time: a task that
//! cannot proceed must park on the [`Clock`], never spin on `yield_now`. A yield
//! self-wakes, so the pump sees ready work and re-polls the same instant instead
//! of advancing — and a retry loop waiting on a timer it never lets mature
//! wedges virtual time outright. The driver bounds that with
//! [`SimDriveError::ClockStarved`] rather than hanging, but the fix belongs in
//! the body: park on the clock (racing whatever notification you expect).

use crate::clock::Clock;
use crate::clock::park::{SimPollProgress, Starved, poll_until_parked};
use crate::clock::sim_clock::SimClock;
use std::cell::Cell;
use std::future::Future;
use std::pin::{Pin, pin};
use std::rc::Rc;
use std::task::Poll;
use tokio::sync::Notify;
use tokio::task::LocalSet;

/// Shared handle threaded into task futures: spawn, clock access, sleeping.
///
/// Clock-agnostic: `Rc<dyn Clock>` is either the virtual [`SimClock`] or the
/// real [`RealClock`](crate::clock::real_clock::RealClock), so the executor is
/// identical in both modes.
#[derive(Clone)]
pub struct Handle {
    clock: Rc<dyn Clock>,
    inflight: Rc<Cell<usize>>,
    done: Rc<Notify>,
    completed: Rc<Cell<u64>>,
}

struct InflightTask {
    inflight: Rc<Cell<usize>>,
    done: Rc<Notify>,
    completed: Rc<Cell<u64>>,
}

impl Drop for InflightTask {
    fn drop(&mut self) {
        let remaining = self.inflight.get() - 1;
        self.inflight.set(remaining);
        // A retired task is finished work: this counter is the pump's witness
        // that a same-instant burst is progressing rather than spinning.
        self.completed.set(self.completed.get() + 1);
        if remaining == 0 {
            self.done.notify_waiters();
        }
    }
}

impl Handle {
    /// Create a handle bound to `clock`. Each trace gets its own handle (with
    /// its own in-flight counter), so many traces can share one worker's runtime
    /// and clock — the basis of the thread-per-core parallel engine.
    pub fn new(clock: Rc<dyn Clock>) -> Self {
        Handle {
            clock,
            inflight: Rc::new(Cell::new(0)),
            done: Rc::new(Notify::new()),
            completed: Rc::new(Cell::new(0)),
        }
    }

    /// Current time in nanoseconds (virtual for sim, monotonic for real).
    pub fn now_ns(&self) -> i64 {
        self.clock.now_ns()
    }

    /// Monotonic count of tasks that have retired (finished or panicked).
    ///
    /// The virtual-time pump reads this as its completed-work witness: it is
    /// what separates a long same-instant chain of finishing tasks from a body
    /// that only wakes itself, and therefore what keeps a healthy run from
    /// being refused as starved.
    pub fn completed_work(&self) -> Rc<Cell<u64>> {
        self.completed.clone()
    }

    /// Spawn a task onto the tokio `LocalSet`. An in-flight counter tracks
    /// liveness so [`drive_sim`] knows when the whole trace has drained.
    pub fn spawn<F>(&self, fut: F)
    where
        F: Future<Output = ()> + 'static,
    {
        self.inflight.set(self.inflight.get() + 1);
        let task = InflightTask {
            inflight: self.inflight.clone(),
            done: self.done.clone(),
            completed: self.completed.clone(),
        };
        tokio::task::spawn_local(async move {
            let _task = task;
            fut.await;
        });
    }

    /// Await until the actual in-flight count is zero, not just a notification.
    pub async fn wait_idle(&self) {
        loop {
            let notified = self.done.notified();
            tokio::pin!(notified);
            // Register before checking the predicate so the final retirement
            // wakes every waiter, including one not yet parked at `.await`.
            notified.as_mut().enable();
            if self.inflight.get() == 0 {
                return;
            }
            // Another wave may start before this waiter observes a wakeup.
            notified.await;
        }
    }

    /// Sleep for `duration_ns` of this clock's time. Non-positive durations
    /// yield once to the runtime instead of parking.
    pub fn sleep_ns(&self, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        self.clock.clone().sleep(duration_ns)
    }

    /// A future that resolves at the absolute `deadline_ns` on this handle's
    /// clock. A deadline at or before `now_ns` resolves after a single task
    /// yield.
    pub fn sleep_until(&self, deadline_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        self.clock.clone().sleep_until(deadline_ns)
    }
}

/// The result of driving a graph to quiescence.
///
/// Boundary-owned: defined in `crate::clock` because the clock driver
/// returns it.
use crate::clock::RunOutcome;

/// Deterministic virtual-time pump failure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SimDriveError {
    /// The body kept waking itself at one instant without ever parking on the
    /// clock or completing any work, so virtual time could not advance. A body
    /// that finishes work — even a long zero-delay chain — never trips this;
    /// a `yield_now` retry loop waiting on work that only a clock event can
    /// deliver does.
    #[error(
        "virtual clock starved at {at_ns}ns: the run kept self-waking at one instant \
         without parking on the clock, so no timer could mature"
    )]
    ClockStarved {
        /// Virtual time the body never advanced past.
        at_ns: i64,
    },
}

impl From<Starved> for SimDriveError {
    fn from(Starved { at_ns }: Starved) -> Self {
        Self::ClockStarved { at_ns }
    }
}

/// Run `body` on a single-threaded tokio runtime + `LocalSet`, advancing the
/// ns-exact [`SimClock`] between same-instant rounds (the offline-DES idle-pump).
/// Returns once `body` resolves (the trace drained), or once the `LocalSet` is
/// idle with no clock event left to advance (deadlock).
///
/// This is the **virtual-time** driver. The real/wall clock drives via tokio's
/// reactor instead — see [`drive_real`].
#[expect(
    clippy::panic,
    reason = "runtime construction failure is unrecoverable for the virtual-time driver"
)]
pub fn drive_sim<F>(clock: Rc<SimClock>, make_body: impl FnOnce(Handle) -> F) -> RunOutcome
where
    F: Future<Output = ()>,
{
    match drive_sim_inner(clock, make_body) {
        Ok(outcome) => outcome,
        Err(error) => panic!("{error}"),
    }
}

#[expect(
    clippy::expect_used,
    reason = "runtime construction failure is unrecoverable for the virtual-time driver"
)]
fn drive_sim_inner<F>(
    clock: Rc<SimClock>,
    make_body: impl FnOnce(Handle) -> F,
) -> Result<RunOutcome, SimDriveError>
where
    F: Future<Output = ()>,
{
    let rt = tokio::runtime::Builder::new_current_thread()
        // Sockets register but never become ready: nothing turns the reactor; race the Clock.
        .enable_io()
        .build()
        .expect("create simulated runtime and IO driver (requires available file descriptors)");
    let _guard = rt.enter();
    let handle = Handle::new(clock.clone());
    let completed = handle.completed_work();
    let local = LocalSet::new();
    let body = make_body(handle);
    let fut = local.run_until(body);
    let mut fut = pin!(fut);

    let mut progress = SimPollProgress::with_work(&clock, completed);
    loop {
        match poll_until_parked(&clock, &mut progress, fut.as_mut())? {
            Poll::Ready(()) => return Ok(RunOutcome { deadlocked: false }),
            Poll::Pending => match clock.next_event_time() {
                Some(at_ns) => clock.advance_to(at_ns),
                None => return Ok(RunOutcome { deadlocked: true }),
            },
        }
    }
}

/// Drive `body` on a single-threaded tokio runtime + `LocalSet` using **real**
/// time (the reactor drives `timerfd`/IO wakeups). For the live
/// [`RealClock`](crate::clock::real_clock::RealClock) backend. `enable_all`
/// turns on the IO + time drivers.
/// `clock` should be the same [`RealClock`](crate::clock::real_clock::RealClock)
/// instance any external state the body closes over was built with --
/// `RealClock` anchors its epoch at construction, so a second,
/// independently-constructed clock desyncs from it by however long elapsed
/// between the two constructions. Pass `RealClock::new()` directly if
/// the body owns no other clock-derived state.
#[expect(
    clippy::expect_used,
    reason = "a runtime-construction failure at process bootstrap is unrecoverable for the driver; drive_real is a production path (workload graph runs), so this is a retained production bootstrap panic"
)]
pub fn drive_real<F>(clock: Rc<dyn Clock>, make_body: impl FnOnce(Handle) -> F) -> RunOutcome
where
    F: Future<Output = ()>,
{
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current_thread runtime");
    let local = LocalSet::new();
    let handle = Handle::new(clock);
    local.block_on(&rt, make_body(handle));
    RunOutcome { deadlocked: false }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::park::MAX_NO_PROGRESS_STEPS;
    use std::cell::RefCell;
    use std::task::{Context, Waker};

    fn local_test(future: impl Future<Output = ()>) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        LocalSet::new().block_on(&runtime, future);
    }

    #[test]
    fn wait_idle_does_not_accept_a_previous_wave_notification() {
        local_test(async {
            let handle = Handle::new(Rc::new(SimClock::new()));
            let (retired, retirement) = tokio::sync::oneshot::channel();
            handle.spawn(async move {
                retired.send(()).unwrap();
            });
            retirement.await.unwrap();
            assert_eq!(handle.inflight.get(), 0);
            // No idle waiter consumed the first wave's old notify_one permit.
            let (admitted, admission) = tokio::sync::oneshot::channel();
            let (release, held) = tokio::sync::oneshot::channel();
            handle.spawn(async move {
                admitted.send(()).unwrap();
                held.await.unwrap();
            });
            admission.await.unwrap();
            assert_eq!(handle.inflight.get(), 1);
            let mut wait = Box::pin(handle.wait_idle());
            let mut cx = Context::from_waker(Waker::noop());
            assert!(wait.as_mut().poll(&mut cx).is_pending());
            release.send(()).unwrap();
            wait.await;
            assert_eq!(handle.inflight.get(), 0);
        });
    }

    #[test]
    fn wait_idle_rechecks_the_count_after_every_notification() {
        local_test(async {
            let handle = Handle::new(Rc::new(SimClock::new()));
            let (release, held) = tokio::sync::oneshot::channel();
            let (retired, retirement) = tokio::sync::oneshot::channel();
            handle.spawn(async move {
                held.await.unwrap();
                retired.send(()).unwrap();
            });
            let mut wait = Box::pin(handle.wait_idle());
            let mut cx = Context::from_waker(Waker::noop());
            assert!(wait.as_mut().poll(&mut cx).is_pending());
            // A stale/spurious wake is not physical retirement evidence.
            handle.done.notify_one();
            assert!(wait.as_mut().poll(&mut cx).is_pending());
            assert_eq!(handle.inflight.get(), 1);
            release.send(()).unwrap();
            retirement.await.unwrap();
            assert!(wait.as_mut().poll(&mut cx).is_ready());
            assert_eq!(handle.inflight.get(), 0);
        });
    }

    #[test]
    fn wait_idle_wakes_all_registered_waiters_and_is_ready_at_zero() {
        local_test(async {
            let handle = Handle::new(Rc::new(SimClock::new()));
            let mut cx = Context::from_waker(Waker::noop());
            assert!(
                Box::pin(handle.wait_idle())
                    .as_mut()
                    .poll(&mut cx)
                    .is_ready()
            );
            let (release, held) = tokio::sync::oneshot::channel();
            let (retired, retirement) = tokio::sync::oneshot::channel();
            handle.spawn(async move {
                held.await.unwrap();
                retired.send(()).unwrap();
            });
            let mut first = Box::pin(handle.wait_idle());
            let mut second = Box::pin(handle.wait_idle());
            assert!(first.as_mut().poll(&mut cx).is_pending());
            assert!(second.as_mut().poll(&mut cx).is_pending());
            release.send(()).unwrap();
            retirement.await.unwrap();
            assert_eq!(handle.inflight.get(), 0);
            assert!(first.as_mut().poll(&mut cx).is_ready());
            assert!(second.as_mut().poll(&mut cx).is_ready());
        });
    }

    #[test]
    fn a_self_waking_retry_loop_trips_the_clock_starvation_watchdog() {
        // A body that yields forever while an unmatured sleeper is parked is the
        // shape that hangs silently without the watchdog: the yield self-wakes, so the pump
        // re-polls the same instant and never advances to the parked deadline.
        let clock = Rc::new(SimClock::new());
        let error = drive_sim_inner(clock.clone(), move |handle: Handle| async move {
            handle.spawn(async move {
                clock.clone().sleep(1_000_000).await;
            });
            loop {
                tokio::task::yield_now().await;
            }
        })
        .expect_err("a self-waking retry loop must be reported, not hang");
        assert_eq!(error, SimDriveError::ClockStarved { at_ns: 0 });
    }

    #[test]
    fn a_parking_retry_loop_lets_virtual_time_advance() {
        // The same loop is fine when the retry parks on the clock: each round
        // registers a sleeper, so the pump advances and the guard never trips.
        let clock = Rc::new(SimClock::new());
        let ticks = Rc::new(Cell::new(0_u32));
        let (clock2, ticks2) = (clock.clone(), ticks.clone());
        let outcome = drive_sim(clock, move |_handle| async move {
            while ticks2.get() < 3 {
                clock2.clone().sleep(1_000).await;
                ticks2.set(ticks2.get() + 1);
            }
        });
        assert!(!outcome.deadlocked);
        assert_eq!(ticks.get(), 3);
    }

    #[test]
    fn a_long_zero_delay_chain_of_completed_tasks_is_not_starvation() {
        // A healthy run may do an unbounded amount of work at one virtual
        // instant: here every poll spawns a task that retires at once and
        // yields back to the body. Nothing about the clock changes, but the run
        // is making progress, so the same-instant burst must not be refused
        // after a fixed number of polls.
        let clock = Rc::new(SimClock::new());
        let completed = Rc::new(Cell::new(0_u32));
        let (clock2, completed2) = (clock.clone(), completed.clone());
        let polls = MAX_NO_PROGRESS_STEPS + 1;
        let outcome = drive_sim(clock2, move |handle: Handle| async move {
            for _ in 0..polls {
                handle.spawn(async {});
                tokio::task::yield_now().await;
                completed2.set(completed2.get() + 1);
            }
        });
        assert!(!outcome.deadlocked);
        assert_eq!(completed.get(), polls);
        assert_eq!(
            clock.now_ns(),
            0,
            "every continuation is zero-delay: no timer matured"
        );
    }

    #[test]
    fn tasks_run_in_spawn_order_same_instant() {
        let clock = Rc::new(SimClock::new());
        let log = Rc::new(RefCell::new(Vec::<u32>::new()));
        let log2 = log.clone();
        let outcome = drive_sim(clock, move |handle| async move {
            for i in 0..3u32 {
                let log = log2.clone();
                handle.spawn(async move {
                    log.borrow_mut().push(i);
                });
            }
            handle.wait_idle().await;
        });
        assert!(!outcome.deadlocked);
        assert_eq!(*log.borrow(), vec![0, 1, 2]);
    }

    #[test]
    fn panicking_task_releases_idle_accounting() {
        let clock = Rc::new(SimClock::new());
        let outcome = drive_sim(clock, move |handle| async move {
            handle.spawn(async {
                panic!("test task panic");
            });
            handle.wait_idle().await;
        });
        assert!(
            !outcome.deadlocked,
            "a panicking task must release wait_idle"
        );
    }

    #[test]
    fn sleep_orders_wakes_by_virtual_time() {
        let clock = Rc::new(SimClock::new());
        let log = Rc::new(RefCell::new(Vec::<u32>::new()));
        let log2 = log.clone();
        drive_sim(clock, move |handle| async move {
            {
                let (h, log) = (handle.clone(), log2.clone());
                handle.spawn(async move {
                    h.sleep_ns(200).await;
                    log.borrow_mut().push(200);
                });
            }
            {
                let (h, log) = (handle.clone(), log2.clone());
                handle.spawn(async move {
                    h.sleep_ns(100).await;
                    log.borrow_mut().push(100);
                });
            }
            handle.wait_idle().await;
        });
        assert_eq!(*log.borrow(), vec![100, 200]);
    }
}
