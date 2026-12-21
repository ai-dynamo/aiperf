// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Integer-nanosecond discrete-event clock.
//!
//! Events are ordered by `(at_ns, seq_no)`, making same-time wakes deterministic
//! in registration order. A sleep takes its sequence when it is armed (created),
//! not when an executor first polls it, so timer order never depends on poll
//! order.
//!
//! A sleep whose deadline is already due when armed is a plain yield by default.
//! A time authority that parks its work at each instant (the hosted reactor)
//! builds its clock with [`SimClock::ordering_due_sleeps`]: an
//! already-due sleep is then armed at its effective deadline `max(deadline,
//! now)` with its own registration sequence, and resolves only when
//! [`SimClock::fire_due`] wakes the due timers in `(effective deadline,
//! registration sequence)` order, never in executor order.

use crate::clock::Clock;
use std::cell::{Cell, RefCell};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

/// Virtual-time clock advanced by the runtime driver pump.
///
/// The heap orders armed timers by `(at_ns, seq_no)`; `Reverse` makes the
/// max-heap yield the earliest deadline and registration sequence first. The
/// waker of each armed timer lives in a side slab keyed by `seq_no`, so a
/// re-poll replaces it in O(1) without touching the heap. An armed timer that
/// has not been polled yet has no waker; it still holds its place in the order
/// and resolves on its first poll once it has fired.
pub struct SimClock {
    now_ns: Cell<i64>,
    seq: Cell<u64>,
    heap: RefCell<BinaryHeap<Reverse<(i64, u64)>>>,
    wakers: RefCell<HashMap<u64, Option<Waker>>>,
    /// Future timers armed since construction; the progress witness behind
    /// [`Self::scheduled_count`]. An already-due sleep takes a registration
    /// sequence but is not counted: it is a same-instant yield, not progress.
    armed: Cell<u64>,
    /// Whether an already-due sleep is sequenced through the heap and released
    /// by [`Self::fire_due`] instead of yielding.
    orders_due_sleeps: bool,
}

impl Default for SimClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SimClock {
    /// Create a virtual clock at zero.
    pub fn new() -> Self {
        Self::new_at(0)
    }

    /// Create an empty clock at an explicit origin, including signed instants.
    /// This does not register, fire, or cross any timer.
    pub fn new_at(origin_ns: i64) -> Self {
        SimClock {
            now_ns: Cell::new(origin_ns),
            seq: Cell::new(0),
            heap: RefCell::new(BinaryHeap::new()),
            wakers: RefCell::new(HashMap::new()),
            armed: Cell::new(0),
            orders_due_sleeps: false,
        }
    }

    /// Sequence already-due sleeps like any other timer.
    ///
    /// An already-due sleep is armed at `now` with its registration sequence
    /// and parks until [`Self::fire_due`] releases it, so equal effective
    /// deadlines resolve in arming order rather than executor task order. Only
    /// a driver that calls `fire_due` whenever its work parks (for example
    /// through [`crate::clock::park::poll_until_parked`]) may enable this; under
    /// any other driver such a sleep would never resolve.
    #[must_use]
    pub fn ordering_due_sleeps(mut self) -> Self {
        self.orders_due_sleeps = true;
        self
    }

    /// Current virtual time in nanoseconds.
    pub fn now_ns(&self) -> i64 {
        self.now_ns.get()
    }

    /// Register `waker` to fire when virtual time reaches `at_ns`.
    ///
    /// Equal deadlines wake in registration order.
    pub fn schedule(&self, at_ns: i64, waker: Waker) {
        self.register(at_ns, Some(waker));
    }

    /// Take the next registration sequence and arm a timer at `at_ns`.
    fn register(&self, at_ns: i64, waker: Option<Waker>) -> u64 {
        self.armed.set(self.armed.get() + 1);
        self.register_sequenced(at_ns, waker)
    }

    /// Arm a timer at `at_ns` under the next registration sequence, without
    /// counting it as an armed future timer.
    fn register_sequenced(&self, at_ns: i64, waker: Option<Waker>) -> u64 {
        let seq_no = self.seq.get();
        self.seq.set(seq_no + 1);
        self.heap.borrow_mut().push(Reverse((at_ns, seq_no)));
        self.wakers.borrow_mut().insert(seq_no, waker);
        seq_no
    }

    /// Whether registration `seq_no` is still armed (neither fired nor cancelled).
    fn is_armed(&self, seq_no: u64) -> bool {
        self.wakers.borrow().contains_key(&seq_no)
    }

    /// Release every timer already due at `now` in `(deadline, sequence)`
    /// order, without moving time. Returns whether any timer was released.
    ///
    /// A driver whose work parked calls this before treating the instant as
    /// settled: an already-due sleep armed under [`Self::ordering_due_sleeps`]
    /// waits here, so same-instant timers resolve in arming order.
    pub fn fire_due(&self) -> bool {
        let is_due = self
            .heap
            .borrow()
            .peek()
            .is_some_and(|&Reverse((at_ns, _))| at_ns <= self.now_ns.get());
        if is_due {
            self.drain_due(self.now_ns.get());
        }
        is_due
    }

    fn cancel(&self, seq_no: u64) {
        // Cancel by registration identity, not deadline: equal-time neighbors
        // retain their original ordering and wake exactly once. A timer that
        // already fired has left both the heap and the slab.
        if self.wakers.borrow_mut().remove(&seq_no).is_some() {
            self.heap
                .borrow_mut()
                .retain(|Reverse((_, armed))| *armed != seq_no);
        }
    }

    /// Point an armed timer at the latest poll's waker. The waker is not part
    /// of the ordering key, so the heap is untouched.
    fn update_waker(&self, seq_no: u64, waker: &Waker) {
        if let Some(slot) = self.wakers.borrow_mut().get_mut(&seq_no)
            && !slot
                .as_ref()
                .is_some_and(|current| current.will_wake(waker))
        {
            *slot = Some(waker.clone());
        }
    }

    /// The deadline to fast-forward to — `max(earliest parked deadline, now)`, so
    /// an already-due top sleeper yields `now` rather than a past time — or
    /// `None` when idle.
    ///
    /// The driver pump reads this to know how far to fast-forward.
    pub fn next_event_time(&self) -> Option<i64> {
        let heap = self.heap.borrow();
        heap.peek().map(|&Reverse((at_ns, _))| {
            if at_ns > self.now_ns.get() {
                at_ns
            } else {
                self.now_ns.get()
            }
        })
    }

    /// Advance virtual time to `ns` (time does not move when `ns <= now`), waking
    /// every sleeper whose deadline is `<= ns` in `(deadline, seq_no)` heap order.
    ///
    /// Under [`Self::ordering_due_sleeps`] this only moves time: the crossed
    /// timers stay armed until [`Self::fire_due`] releases them once the work
    /// has parked. A timer whose task has not polled it yet (armed before the
    /// advance, polled after) then still resolves in `(deadline, seq_no)`
    /// order, instead of resolving on whichever first poll comes first.
    pub fn advance_to(&self, ns: i64) {
        if self.orders_due_sleeps {
            if ns > self.now_ns.get() {
                self.now_ns.set(ns);
            }
            return;
        }
        if ns <= self.now_ns.get() {
            // Still drain any already-due sleepers (deadline <= now) so a
            // zero-advance tick makes progress.
            self.drain_due(self.now_ns.get());
            return;
        }
        self.now_ns.set(ns);
        self.drain_due(ns);
    }

    fn drain_due(&self, ns: i64) {
        // Collect crossed wakers under the borrow, then wake outside it so a
        // wake that re-schedules cannot re-borrow the heap mid-iteration.
        // An armed timer that was never polled has no waker; it leaves the
        // order here and resolves on its first poll, since its registration
        // is not armed.
        let mut fired: Vec<Waker> = Vec::new();
        {
            let mut heap = self.heap.borrow_mut();
            let mut wakers = self.wakers.borrow_mut();
            while let Some(&Reverse((at_ns, seq_no))) = heap.peek() {
                if at_ns > ns {
                    break;
                }
                heap.pop();
                if let Some(Some(waker)) = wakers.remove(&seq_no) {
                    fired.push(waker);
                }
            }
        }
        for waker in fired {
            waker.wake();
        }
    }

    /// True when at least one sleeper is parked.
    pub fn has_sleepers(&self) -> bool {
        !self.heap.borrow().is_empty()
    }

    /// Total future timers armed since construction.
    ///
    /// Monotonic and never reset, so the driver pump can use it as a progress
    /// signal: a body that arms a timer bumps this even when virtual time does
    /// not move. A sleep counts when it is armed, so one created and dropped
    /// without a poll counts too. A body that only self-wakes (`yield_now`, or
    /// a sleep already due when armed, including a non-positive
    /// [`Clock::sleep`]) leaves both this and [`now_ns`](Self::now_ns)
    /// unchanged, even when [`Self::ordering_due_sleeps`] sequences that sleep.
    pub fn scheduled_count(&self) -> u64 {
        self.armed.get()
    }
}

impl Clock for SimClock {
    fn now_ns(&self) -> i64 {
        self.now_ns.get()
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        if duration_ns <= 0 {
            let now = self.now_ns.get();
            self.sleep_until(now)
        } else {
            // A signed origin can sit near either end of the timeline; a
            // duration past the end parks at the last representable instant.
            let deadline = self.now_ns.get().saturating_add(duration_ns);
            self.sleep_until(deadline)
        }
    }

    /// Arm the absolute deadline directly: converting through a duration
    /// saturates, and so moves the deadline, for spans wider than `i64`.
    fn sleep_until(self: Rc<Self>, deadline_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        let now = self.now_ns.get();
        if deadline_ns <= now && self.orders_due_sleeps {
            // Already due: arm at the effective deadline `max(deadline, now)`
            // with this arming's sequence. `fire_due` releases it in that
            // order, never in the order executor tasks first poll it.
            let registration = self.register_sequenced(now, None);
            Box::pin(SimSleep::Until {
                clock: self,
                registration,
            })
        } else if deadline_ns <= now {
            Box::pin(SimSleep::Yield { yielded: false })
        } else {
            // Registration-at-arm: the sequence is taken here, so equal-deadline
            // timers fire in arming order whichever task polls them first.
            let registration = self.register(deadline_ns, None);
            Box::pin(SimSleep::Until {
                clock: self,
                registration,
            })
        }
    }

    fn is_virtual(&self) -> bool {
        true
    }

    fn drive(
        self: Rc<Self>,
        body: Pin<Box<dyn Future<Output = ()> + '_>>,
    ) -> crate::clock::RunOutcome {
        // The idle-pump advances virtual time to each next event, so the body's
        // `Clock::sleep`s resolve instantly in wall time. `body` is already built
        // against this clock; the driver's own `Handle` clock is unused.
        crate::clock::driver::drive_sim(self, move |_handle| body)
    }
}

/// Sleep future parked on the ns-exact virtual clock (woken by `advance_to`).
enum SimSleep {
    Yield {
        yielded: bool,
    },
    /// Armed under `registration`; resolves once that timer has fired.
    Until {
        clock: Rc<SimClock>,
        registration: u64,
    },
}

impl Drop for SimSleep {
    fn drop(&mut self) {
        if let Self::Until {
            clock,
            registration,
            ..
        } = self
        {
            clock.cancel(*registration);
        }
    }
}

impl Future for SimSleep {
    type Output = ();
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        match self.get_mut() {
            SimSleep::Yield { yielded } => {
                if *yielded {
                    Poll::Ready(())
                } else {
                    *yielded = true;
                    cx.waker().wake_by_ref();
                    Poll::Pending
                }
            }
            SimSleep::Until {
                clock,
                registration,
            } => {
                // Fired: `advance_to` crossed its deadline, or `fire_due`
                // released it. A future timer leaves the slab exactly when time
                // reaches its deadline, so this is that deadline check.
                if !clock.is_armed(*registration) {
                    Poll::Ready(())
                } else {
                    // The latest poll's context owns the wakeup. Replace the waker
                    // in place to retain deadline order and registration identity.
                    clock.update_waker(*registration, cx.waker());
                    Poll::Pending
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;
    use std::sync::{Arc, Mutex};
    use std::task::Wake;

    struct RecordingWaker {
        label: u64,
        log: Arc<Mutex<Vec<u64>>>,
    }
    impl Wake for RecordingWaker {
        fn wake(self: Arc<Self>) {
            self.log.lock().unwrap().push(self.label);
        }
    }
    fn waker(label: u64, log: &Arc<Mutex<Vec<u64>>>) -> Waker {
        Waker::from(Arc::new(RecordingWaker {
            label,
            log: log.clone(),
        }))
    }

    #[test]
    fn advances_and_wakes_in_deadline_then_seq_order() {
        let clock = Rc::new(SimClock::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        // Schedule out of order; same deadline for 10/11 must wake in seq order.
        clock.schedule(200, waker(2, &log));
        clock.schedule(100, waker(10, &log));
        clock.schedule(100, waker(11, &log));

        assert_eq!(clock.next_event_time(), Some(100));
        clock.advance_to(100);
        assert_eq!(*log.lock().unwrap(), vec![10, 11]);
        assert_eq!(clock.now_ns(), 100);

        assert_eq!(clock.next_event_time(), Some(200));
        clock.advance_to(200);
        assert_eq!(*log.lock().unwrap(), vec![10, 11, 2]);
        assert!(!clock.has_sleepers());
    }

    #[test]
    fn pending_sleep_wakes_the_latest_waker_without_reregistering() {
        let clock = Rc::new(SimClock::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let first = waker(1, &log);
        let latest = waker(2, &log);
        let mut first_context = Context::from_waker(&first);
        let mut latest_context = Context::from_waker(&latest);
        let mut sleep = clock.clone().sleep_until(10);

        assert!(sleep.as_mut().poll(&mut first_context).is_pending());
        assert!(sleep.as_mut().poll(&mut latest_context).is_pending());
        assert_eq!(clock.scheduled_count(), 1);

        clock.advance_to(10);
        assert_eq!(*log.lock().unwrap(), vec![2]);
        assert!(sleep.as_mut().poll(&mut latest_context).is_ready());
    }

    #[test]
    fn timer_order_independent_of_first_poll() {
        let clock = Rc::new(SimClock::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let first_waker = waker(1, &log);
        let second_waker = waker(2, &log);
        let mut first_context = Context::from_waker(&first_waker);
        let mut second_context = Context::from_waker(&second_waker);
        // Arm `first` before `second` at the same deadline, then poll in the
        // opposite order: the arming order decides the wake order.
        let mut first = clock.clone().sleep_until(50);
        let mut second = clock.clone().sleep_until(50);
        assert_eq!(clock.scheduled_count(), 2, "sleeps count when armed");
        assert_eq!(clock.next_event_time(), Some(50));
        assert!(second.as_mut().poll(&mut second_context).is_pending());
        assert!(first.as_mut().poll(&mut first_context).is_pending());

        clock.advance_to(50);
        assert_eq!(*log.lock().unwrap(), vec![1, 2]);
        assert!(first.as_mut().poll(&mut first_context).is_ready());
        assert!(second.as_mut().poll(&mut second_context).is_ready());
    }

    #[test]
    fn unpolled_due_timer_resolves_on_first_poll() {
        let clock = Rc::new(SimClock::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let wake = waker(1, &log);
        let mut context = Context::from_waker(&wake);
        let mut sleep = clock.clone().sleep(20);
        clock.advance_to(20);
        assert!(!clock.has_sleepers());
        assert!(log.lock().unwrap().is_empty(), "no waker to fire");
        assert!(sleep.as_mut().poll(&mut context).is_ready());
    }

    #[test]
    fn signed_origins_arm_exact_deadlines_at_both_ends_of_the_timeline() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let wake = waker(1, &log);
        let mut context = Context::from_waker(&wake);

        let low = Rc::new(SimClock::new_at(-10));
        let mut until_end = low.clone().sleep_until(i64::MAX);
        assert!(until_end.as_mut().poll(&mut context).is_pending());
        assert_eq!(low.next_event_time(), Some(i64::MAX));

        let high = Rc::new(SimClock::new_at(i64::MAX - 5));
        let mut past_end = high.clone().sleep(10);
        assert!(past_end.as_mut().poll(&mut context).is_pending());
        assert_eq!(high.next_event_time(), Some(i64::MAX));
        high.advance_to(i64::MAX);
        assert!(past_end.as_mut().poll(&mut context).is_ready());
    }

    #[test]
    fn dropping_sleep_removes_only_its_registration() {
        let clock = Rc::new(SimClock::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let wake = waker(1, &log);
        let mut context = Context::from_waker(&wake);
        let mut cancelled = clock.clone().sleep(90);
        let mut retained = clock.clone().sleep(90);
        assert!(cancelled.as_mut().poll(&mut context).is_pending());
        assert!(retained.as_mut().poll(&mut context).is_pending());
        assert_eq!(clock.scheduled_count(), 2);
        drop(cancelled);
        assert_eq!(clock.next_event_time(), Some(90));
        drop(retained);
        assert_eq!(clock.next_event_time(), None);
        assert!(!clock.has_sleepers());
        assert_eq!(clock.now_ns(), 0);
        assert_eq!(
            clock.scheduled_count(),
            2,
            "progress counter remains monotonic"
        );
        clock.advance_to(90);
        assert!(log.lock().unwrap().is_empty());
    }

    #[test]
    fn already_due_sleeps_resolve_in_arming_order_not_poll_order() {
        let clock = Rc::new(SimClock::new_at(50).ordering_due_sleeps());
        let log = Arc::new(Mutex::new(Vec::new()));
        let first_waker = waker(1, &log);
        let second_waker = waker(2, &log);
        let mut first_context = Context::from_waker(&first_waker);
        let mut second_context = Context::from_waker(&second_waker);
        // Both are due when armed: one at `now`, one in the past. The past one
        // ranks at its arming instant, so arming order alone decides.
        let mut first = clock.clone().sleep_until(50);
        let mut second = clock.clone().sleep_until(10);
        assert_eq!(clock.scheduled_count(), 0, "a due sleep is not progress");
        // Poll in the opposite order: neither resolves on its own poll.
        assert!(second.as_mut().poll(&mut second_context).is_pending());
        assert!(first.as_mut().poll(&mut first_context).is_pending());
        assert!(second.as_mut().poll(&mut second_context).is_pending());
        assert!(
            log.lock().unwrap().is_empty(),
            "no self-wake bypasses the order"
        );
        assert_eq!(clock.next_event_time(), Some(50));

        assert!(clock.fire_due());
        assert_eq!(*log.lock().unwrap(), vec![1, 2]);
        assert!(first.as_mut().poll(&mut first_context).is_ready());
        assert!(second.as_mut().poll(&mut second_context).is_ready());
        assert!(!clock.fire_due());
        assert!(!clock.has_sleepers());
        assert_eq!(clock.now_ns(), 50, "releasing due timers never moves time");
    }

    #[test]
    fn a_dropped_due_sleep_releases_only_its_registration() {
        let clock = Rc::new(SimClock::new_at(5).ordering_due_sleeps());
        let log = Arc::new(Mutex::new(Vec::new()));
        let wake = waker(1, &log);
        let mut context = Context::from_waker(&wake);
        let dropped = clock.clone().sleep(0);
        let mut retained = clock.clone().sleep(-3);
        assert!(retained.as_mut().poll(&mut context).is_pending());
        drop(dropped);
        assert!(clock.fire_due());
        assert_eq!(*log.lock().unwrap(), vec![1]);
        assert!(retained.as_mut().poll(&mut context).is_ready());
    }

    #[test]
    fn an_ordering_clock_releases_crossed_timers_only_through_fire_due() {
        let clock = Rc::new(SimClock::new().ordering_due_sleeps());
        let log = Arc::new(Mutex::new(Vec::new()));
        let first_waker = waker(1, &log);
        let second_waker = waker(2, &log);
        let mut first_context = Context::from_waker(&first_waker);
        let mut second_context = Context::from_waker(&second_waker);
        // Armed before the advance, first polled after it, in reverse order.
        let mut first = clock.clone().sleep_until(30);
        let mut second = clock.clone().sleep_until(30);
        clock.advance_to(30);
        assert_eq!(clock.now_ns(), 30);
        assert!(second.as_mut().poll(&mut second_context).is_pending());
        assert!(first.as_mut().poll(&mut first_context).is_pending());
        assert!(
            log.lock().unwrap().is_empty(),
            "advancing alone wakes nothing"
        );
        assert_eq!(clock.next_event_time(), Some(30));

        assert!(clock.fire_due());
        assert_eq!(*log.lock().unwrap(), vec![1, 2]);
        assert!(first.as_mut().poll(&mut first_context).is_ready());
        assert!(second.as_mut().poll(&mut second_context).is_ready());
        assert_eq!(clock.next_event_time(), None);
    }

    #[test]
    fn a_default_clock_still_yields_an_already_due_sleep() {
        let clock = Rc::new(SimClock::new_at(5));
        let log = Arc::new(Mutex::new(Vec::new()));
        let wake = waker(1, &log);
        let mut context = Context::from_waker(&wake);
        let mut sleep = clock.clone().sleep_until(5);
        assert!(sleep.as_mut().poll(&mut context).is_pending());
        assert_eq!(*log.lock().unwrap(), vec![1], "one self-wake");
        assert!(sleep.as_mut().poll(&mut context).is_ready());
        assert!(!clock.has_sleepers());
        assert!(!clock.fire_due());
    }

    #[test]
    fn advance_is_monotonic() {
        let clock = SimClock::new();
        clock.advance_to(500);
        clock.advance_to(300); // ignored
        assert_eq!(clock.now_ns(), 500);
    }
}
