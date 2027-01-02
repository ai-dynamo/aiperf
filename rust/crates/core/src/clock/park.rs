// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The park primitive: poll virtually clocked work at the current instant
//! until it parks, without advancing time.
//!
//! Whoever holds time authority (a host stepping a [`SimClock`]) calls
//! [`poll_until_parked`] after each clock advance. It returns once no wake
//! occurred during the last poll and no timer already due at the current
//! instant remains, so every timer effect and zero-delay continuation at that
//! instant has drained. Due timers are released through
//! [`SimClock::fire_due`] in `(deadline, sequence)` order. It never advances
//! the clock or turns an IO reactor.
//!
//! Every body run under virtual time must park on the clock when it cannot
//! proceed, never spin on `yield_now`: a yield self-wakes, so the same instant
//! is re-polled instead of advancing, and a retry loop waiting on a timer it
//! never lets mature would wedge virtual time. The burst is therefore charged
//! by progress, not by poll count: a poll is refused only after
//! [`MAX_NO_PROGRESS_STEPS`] consecutive same-instant polls that observed no
//! progress at all — no virtual time, no armed timer, and no completed work
//! unit reported by the driver. A zero-delay chain that retires tasks, and any
//! body that arms timers, keeps making progress and is never refused.

use crate::clock::sim_clock::SimClock;
use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, Wake, Waker};

/// Maximum consecutive same-instant polls that may observe no progress at all
/// before a self-waking body is refused.
///
/// This is not a budget on same-instant work: a poll that advances virtual
/// time, arms a timer, or completes a reported unit of work clears the count,
/// so a run doing work is bounded by its work rather than by this constant.
pub(crate) const MAX_NO_PROGRESS_STEPS: u32 = 100_000;

/// Polled work kept waking itself at one instant without ever parking on the
/// clock or completing any work, so virtual time could not advance.
///
/// A `yield_now` retry loop waiting on work that only a clock event can
/// deliver spins like this; the fix belongs in the body (park on the clock,
/// racing whatever notification it expects).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "virtual clock starved at {at_ns}ns: the run kept self-waking at one instant \
     without parking on the clock, so no timer could mature"
)]
pub struct Starved {
    /// Virtual time the body never advanced past.
    pub at_ns: i64,
}

/// Persistent waker and progress accounting for a virtually clocked body.
/// Keep this state across parks; each true park ends a self-waking burst.
///
/// Progress is observed rather than assumed. A same-instant poll is charged
/// only when virtual time, the count of timers ever armed, and the driver's
/// completed-work witness are all unchanged since the previous poll, so a
/// zero-delay chain that finishes tasks — or any body that arms a timer — is
/// never charged no matter how many polls it takes. What remains charged is
/// the one shape that is genuinely stuck: a body that keeps re-polling itself
/// while nothing in the run moves.
pub struct SimPollProgress {
    no_progress_polls: u32,
    clock_mark: (i64, u64),
    work: Rc<Cell<u64>>,
    work_mark: u64,
    flag: Arc<AtomicBool>,
    waker: Waker,
}

impl SimPollProgress {
    /// Start accounting at the clock's current instant and registration count.
    ///
    /// No completed-work witness is supplied, so only virtual time and armed
    /// timers count as progress. A driver that owns task lifecycle should pass
    /// its completion counter through [`Self::with_work`].
    pub fn new(clock: &SimClock) -> Self {
        Self::with_work(clock, Rc::new(Cell::new(0)))
    }

    /// Start accounting with a monotonic witness of completed work units.
    ///
    /// The counter must only increase, and must advance whenever the run
    /// finishes a unit of work it owns — a retired task, a processed effect.
    /// That witness is what distinguishes a long zero-delay chain, which
    /// completes work at every step, from a body spinning on itself.
    pub fn with_work(clock: &SimClock, work: Rc<Cell<u64>>) -> Self {
        let flag = Arc::new(AtomicBool::new(true));
        let waker = Waker::from(Arc::new(FlagWaker(flag.clone())));
        Self {
            no_progress_polls: 0,
            clock_mark: (clock.now_ns(), clock.scheduled_count()),
            work_mark: work.get(),
            work,
            flag,
            waker,
        }
    }
}

/// Poll ready work to quiescence without advancing the clock or driving IO.
///
/// Pass a `LocalSet::run_until` future to include local tasks. `Pending` means
/// no wake occurred during the last poll; a body that keeps self-waking while
/// the run makes no progress is refused as [`Starved`]. The caller retains
/// time authority.
pub fn poll_until_parked<F: Future>(
    clock: &SimClock,
    progress: &mut SimPollProgress,
    mut future: Pin<&mut F>,
) -> Result<Poll<F::Output>, Starved> {
    // One waker serves every poll across host steps: sleepers may keep it until
    // a later host step wakes them.
    let mut cx = Context::from_waker(&progress.waker);
    loop {
        progress.flag.store(false, Ordering::SeqCst);
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(output) => return Ok(Poll::Ready(output)),
            Poll::Pending => {
                // External events can legitimately trigger many polls at one
                // instant. Only an uninterrupted self-waking burst can starve
                // it, so a poll that truly parks is never charged.
                if !progress.flag.load(Ordering::SeqCst) {
                    // Parked: release timers already due at this instant (an
                    // already-due sleep under `SimClock::ordering_due_sleeps`)
                    // in `(deadline, sequence)` order. Their wakes continue the
                    // burst and are charged like any same-instant re-poll, so
                    // a zero-delay sleep loop still starves.
                    if !(clock.fire_due() && progress.flag.load(Ordering::SeqCst)) {
                        progress.no_progress_polls = 0;
                        return Ok(Poll::Pending);
                    }
                }
                // A wake during this poll (yield_now, sibling wake, or the
                // drain-complete Notify) means more same-instant work is ready:
                // re-poll without advancing virtual time. Charge the re-poll
                // only if nothing about the run moved — no clock step, no newly
                // armed timer, and no completed work unit.
                let clock_mark = (clock.now_ns(), clock.scheduled_count());
                let work_mark = progress.work.get();
                if clock_mark == progress.clock_mark && work_mark == progress.work_mark {
                    progress.no_progress_polls += 1;
                    if progress.no_progress_polls >= MAX_NO_PROGRESS_STEPS {
                        progress.no_progress_polls = 0;
                        return Err(Starved {
                            at_ns: clock_mark.0,
                        });
                    }
                } else {
                    progress.clock_mark = clock_mark;
                    progress.work_mark = work_mark;
                    progress.no_progress_polls = 0;
                }
            }
        }
    }
}

struct FlagWaker(Arc<AtomicBool>);
impl Wake for FlagWaker {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[cfg(test)]
#[path = "park_tests.rs"]
mod park_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::pin::pin;

    #[test]
    fn external_polls_that_park_do_not_exhaust_the_self_wake_budget() {
        let clock = SimClock::new_at(42);
        let mut progress = SimPollProgress::new(&clock);
        let mut body = pin!(std::future::pending::<()>());
        for _ in 0..=MAX_NO_PROGRESS_STEPS {
            assert!(
                poll_until_parked(&clock, &mut progress, body.as_mut())
                    .unwrap()
                    .is_pending()
            );
        }
        assert_eq!(clock.now_ns(), 42);
    }

    #[test]
    fn a_park_that_ends_a_burst_at_the_budget_is_not_starvation() {
        let clock = SimClock::new_at(42);
        let mut progress = SimPollProgress::new(&clock);
        let mut self_wakes = MAX_NO_PROGRESS_STEPS - 1;
        let body = std::future::poll_fn::<(), _>(|cx| {
            if self_wakes > 0 {
                self_wakes -= 1;
                cx.waker().wake_by_ref();
            }
            Poll::Pending
        });
        assert!(
            poll_until_parked(&clock, &mut progress, pin!(body))
                .unwrap()
                .is_pending()
        );
    }
}
