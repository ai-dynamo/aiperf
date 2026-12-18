// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase-wide request-idle enforcement with worker-local pending replay timers.
//!
//! Only activity and deadline summaries cross reactors. Pending futures, clocks,
//! request identities and mutable timer maps remain local to each worker.

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use tokio::sync::Notify;
use uuid::Uuid;

const TRANSITION: u64 = 1 << 63;
const NO_DEADLINE: i64 = i64::MAX;

struct WorkerDeadline {
    revision: AtomicU64,
    earliest_ns: AtomicI64,
    applied_shift_ns: AtomicI64,
}

impl WorkerDeadline {
    fn snapshot(&self) -> (i64, i64) {
        loop {
            let before = self.revision.load(Ordering::SeqCst);
            if before & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let earliest = self.earliest_ns.load(Ordering::SeqCst);
            let shift = self.applied_shift_ns.load(Ordering::SeqCst);
            if self.revision.load(Ordering::SeqCst) == before {
                return (earliest, shift);
            }
        }
    }
}

/// The actual phase origin, rather than the time a backend was prepared.
pub enum PhaseIdleOrigin {
    /// Explicit origin for a standalone Clock-driven executor.
    Fixed(i64),
    /// Phase-runner publication shared with native graph admission.
    Tracked(crate::timing::stop::SharedRunState),
}

impl PhaseIdleOrigin {
    fn start_ns(&self) -> i64 {
        match self {
            Self::Fixed(start) => *start,
            Self::Tracked(state) => state.snapshot().started_at_ns,
        }
    }
}

/// One phase's request activity and uniform pending-timer shift, shared by workers.
/// The transition bit serializes activity-epoch edges, terminal publication and
/// watchdog publication; neither UUID tracking nor token callbacks take a shared lock.
pub struct PhaseIdleWatchdog {
    cap_ns: i64,
    origin: PhaseIdleOrigin,
    activity: AtomicU64,
    latest_terminal_ns: AtomicI64,
    idle_since_ns: AtomicI64,
    has_idle_start: AtomicBool,
    is_expired: AtomicBool,
    total_shift_ns: AtomicI64,
    workers: Vec<WorkerDeadline>,
    changed: Notify,
}

impl PhaseIdleWatchdog {
    /// Allocate a fixed worker roster at the phase boundary.
    pub fn new(cap_ns: i64, worker_count: usize, origin: PhaseIdleOrigin) -> Arc<Self> {
        Arc::new(Self {
            cap_ns: cap_ns.max(0),
            origin,
            activity: AtomicU64::new(0),
            latest_terminal_ns: AtomicI64::new(i64::MIN),
            idle_since_ns: AtomicI64::new(0),
            has_idle_start: AtomicBool::new(false),
            is_expired: AtomicBool::new(false),
            total_shift_ns: AtomicI64::new(0),
            changed: Notify::new(),
            workers: (0..worker_count.max(1))
                .map(|_| WorkerDeadline {
                    revision: AtomicU64::new(0),
                    earliest_ns: AtomicI64::new(NO_DEADLINE),
                    applied_shift_ns: AtomicI64::new(0),
                })
                .collect(),
        })
    }

    /// Open a worker-local timer registry; a worker id must belong to this roster.
    pub fn worker(self: &Arc<Self>, worker_id: usize) -> Option<Rc<PhaseReplayTimers>> {
        self.workers.get(worker_id)?;
        Some(Rc::new(PhaseReplayTimers {
            phase: self.clone(),
            worker_id,
            next_id: Cell::new(0),
            applied_shift_ns: Cell::new(self.total_shift_ns.load(Ordering::SeqCst)),
            pending: RefCell::new(BTreeMap::new()),
        }))
    }

    /// Observe one actual request arrival (call once per worker-local UUID).
    pub fn on_arrival(&self) {
        loop {
            let state = self.activity.load(Ordering::SeqCst);
            if state == TRANSITION {
                std::hint::spin_loop();
                continue;
            }
            let next = if state == 0 { TRANSITION } else { state + 1 };
            if self
                .activity
                .compare_exchange(state, next, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                continue;
            }
            if state == 0 {
                self.latest_terminal_ns.store(i64::MIN, Ordering::SeqCst);
                self.has_idle_start.store(false, Ordering::SeqCst);
                self.is_expired.store(false, Ordering::SeqCst);
                self.activity.store(1, Ordering::SeqCst);
                self.changed.notify_waiters();
            }
            return;
        }
    }

    /// Observe one terminal at its absolute Clock instant for an arrived request.
    pub fn on_terminal(&self, at_ns: i64) {
        loop {
            let state = self.activity.load(Ordering::SeqCst);
            if state == TRANSITION {
                std::hint::spin_loop();
                continue;
            }
            if state == 0 {
                return;
            }
            if self
                .activity
                .compare_exchange(state, TRANSITION, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                continue;
            }
            // Publish the maximum before releasing activity. A delayed earlier
            // terminal can be the last callback, and a new epoch must not race
            // either this update or the final idle-start publication.
            let latest = self.latest_terminal_ns.load(Ordering::SeqCst).max(at_ns);
            self.latest_terminal_ns.store(latest, Ordering::SeqCst);
            if state == 1 {
                self.idle_since_ns.store(latest, Ordering::SeqCst);
                self.has_idle_start.store(true, Ordering::SeqCst);
            }
            self.activity.store(state - 1, Ordering::SeqCst);
            if state == 1 {
                self.changed.notify_waiters();
            }
            return;
        }
    }

    fn idle_start_ns(&self) -> i64 {
        if self.has_idle_start.load(Ordering::SeqCst) {
            self.idle_since_ns.load(Ordering::SeqCst)
        } else {
            self.origin.start_ns()
        }
    }

    /// Remaining Clock deadline while the whole phase is actually idle.
    pub fn deadline_ns(&self) -> Option<i64> {
        (self.activity.load(Ordering::SeqCst) == 0 && !self.is_expired.load(Ordering::SeqCst))
            .then(|| self.idle_start_ns().saturating_add(self.cap_ns))
    }

    /// Apply one uniform shift only after a complete request-idle interval.
    pub fn fire_if_due(&self, now_ns: i64) {
        if self.is_expired.load(Ordering::SeqCst)
            || now_ns < self.idle_start_ns().saturating_add(self.cap_ns)
        {
            return;
        }
        if self
            .activity
            .compare_exchange(0, TRANSITION, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return;
        }
        if self.is_expired.load(Ordering::SeqCst)
            || now_ns < self.idle_start_ns().saturating_add(self.cap_ns)
        {
            self.activity.store(0, Ordering::SeqCst);
            return;
        }
        let total_shift = self.total_shift_ns.load(Ordering::SeqCst);
        let earliest = self
            .workers
            .iter()
            .filter_map(|worker| {
                let (deadline, applied_shift) = worker.snapshot();
                (deadline != NO_DEADLINE).then(|| {
                    deadline
                        .saturating_sub(total_shift.saturating_sub(applied_shift))
                        .max(now_ns)
                })
            })
            .min();
        if let Some(earliest) = earliest {
            self.total_shift_ns.store(
                total_shift.saturating_add(earliest.saturating_sub(now_ns)),
                Ordering::SeqCst,
            );
            self.is_expired.store(true, Ordering::SeqCst);
        }
        self.activity.store(0, Ordering::SeqCst);
        self.changed.notify_waiters();
    }

    /// Register a notification before reading activity/deadlines to avoid lost wakes.
    pub fn notification(&self) -> tokio::sync::futures::Notified<'_> {
        self.changed.notified()
    }
}

/// Worker-local idempotent request activity attached beside the metric observer.
pub struct PhaseIdleRequestObserver {
    phase: Arc<PhaseIdleWatchdog>,
    clock: Rc<dyn Clock>,
    run_origin_ns: i64,
    arrived: RefCell<HashSet<Uuid>>,
}

impl PhaseIdleRequestObserver {
    /// Bind request activity to the injected Clock and explicit RUN origin.
    ///
    /// Timestamped terminals are RUN-relative, not phase-relative. The Clock is
    /// retained for untimestamped terminals and abandonment during Drop only.
    pub fn new(phase: Arc<PhaseIdleWatchdog>, clock: Rc<dyn Clock>, run_origin_ns: i64) -> Self {
        Self {
            phase,
            clock,
            run_origin_ns,
            arrived: RefCell::new(HashSet::new()),
        }
    }
}

impl RequestObserver for PhaseIdleRequestObserver {
    fn on_arrival(&self, uuid: Uuid, _: i64, _: usize, _: usize) {
        if self.arrived.borrow_mut().insert(uuid) {
            self.phase.on_arrival();
        }
    }
    fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
    fn on_token(&self, _: Uuid, _: i64) {}
    fn on_terminal(&self, uuid: Uuid, _: ReplayTerminalStatus) {
        if self.arrived.borrow_mut().remove(&uuid) {
            self.phase.on_terminal(self.clock.now_ns());
        }
    }
    fn on_terminal_at(&self, uuid: Uuid, _: ReplayTerminalStatus, at_ns: i64) {
        if self.arrived.borrow_mut().remove(&uuid) {
            self.phase
                .on_terminal(self.run_origin_ns.saturating_add(at_ns));
        }
    }
}

impl Drop for PhaseIdleRequestObserver {
    fn drop(&mut self) {
        for _ in self.arrived.get_mut().drain() {
            self.phase.on_terminal(self.clock.now_ns());
        }
    }
}

/// Mutable pending replay targets on one reactor. No map or Clock crosses threads.
pub struct PhaseReplayTimers {
    phase: Arc<PhaseIdleWatchdog>,
    worker_id: usize,
    next_id: Cell<u64>,
    applied_shift_ns: Cell<i64>,
    pending: RefCell<BTreeMap<u64, Rc<Cell<i64>>>>,
}

impl PhaseReplayTimers {
    /// The phase-wide activity/watchdog shared by these pending waits.
    pub fn phase(&self) -> &Arc<PhaseIdleWatchdog> {
        &self.phase
    }

    /// Apply published shifts before reading or adding worker-local deadlines.
    pub fn synchronize(&self, now_ns: i64) {
        let shift = self.phase.total_shift_ns.load(Ordering::SeqCst);
        let delta = shift.saturating_sub(self.applied_shift_ns.get());
        if delta > 0 {
            for target in self.pending.borrow().values() {
                target.set(target.get().saturating_sub(delta).max(now_ns));
            }
            self.applied_shift_ns.set(shift);
        }
        self.publish();
    }

    /// Publish this worker's current earliest deadline as a consistent atomic pair.
    pub fn publish(&self) {
        let worker = &self.phase.workers[self.worker_id];
        let earliest = self
            .pending
            .borrow()
            .values()
            .map(|target| target.get())
            .min()
            .unwrap_or(NO_DEADLINE);
        worker.revision.fetch_add(1, Ordering::SeqCst);
        worker.earliest_ns.store(earliest, Ordering::SeqCst);
        worker
            .applied_shift_ns
            .store(self.applied_shift_ns.get(), Ordering::SeqCst);
        worker.revision.fetch_add(1, Ordering::SeqCst);
    }

    /// Register a Clock-backed wait; dropping the registration removes its deadline.
    pub fn register(self: &Rc<Self>, target_ns: i64, now_ns: i64) -> PendingReplayTimer {
        self.synchronize(now_ns);
        let id = self.next_id.get();
        self.next_id.set(id.wrapping_add(1));
        let target = Rc::new(Cell::new(target_ns));
        self.pending.borrow_mut().insert(id, target.clone());
        self.publish();
        PendingReplayTimer {
            timers: self.clone(),
            id,
            target,
        }
    }
}

/// RAII membership in a worker's pending-timer registry.
pub struct PendingReplayTimer {
    timers: Rc<PhaseReplayTimers>,
    id: u64,
    /// Local target cell shared with tree-local retargeting.
    pub target: Rc<Cell<i64>>,
}

impl Drop for PendingReplayTimer {
    fn drop(&mut self) {
        self.timers.pending.borrow_mut().remove(&self.id);
        self.timers.publish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::clock::SimClock;

    #[test]
    fn phase_origin_is_published_after_backend_preparation() {
        let state = crate::timing::stop::RunState::default().into_shared();
        let phase = PhaseIdleWatchdog::new(10, 1, PhaseIdleOrigin::Tracked(state.clone()));
        state.publish(crate::timing::stop::RunState {
            started_at_ns: 100,
            ..Default::default()
        });
        let timers = phase.worker(0).unwrap();
        let pending = timers.register(120, 100);
        assert_eq!(phase.deadline_ns(), Some(110));
        phase.fire_if_due(100);
        timers.synchronize(100);
        assert_eq!(pending.target.get(), 120);
        phase.fire_if_due(110);
        timers.synchronize(110);
        assert_eq!(pending.target.get(), 110);
    }

    #[test]
    fn cancelled_pending_wait_does_not_bind_the_phase_earliest_deadline() {
        let phase = PhaseIdleWatchdog::new(10, 2, PhaseIdleOrigin::Fixed(0));
        let a = phase.worker(0).unwrap();
        let b = phase.worker(1).unwrap();
        let cancelled = a.register(15, 0);
        let remaining = b.register(100, 0);
        drop(cancelled);
        phase.fire_if_due(10);
        b.synchronize(10);
        assert_eq!(remaining.target.get(), 10);
    }

    #[test]
    fn request_observer_deduplicates_terminals_and_invalidates_idle_budget() {
        let phase = PhaseIdleWatchdog::new(10, 1, PhaseIdleOrigin::Fixed(0));
        let clock = Rc::new(SimClock::new());
        let observer = PhaseIdleRequestObserver::new(phase.clone(), clock.clone(), 0);
        let id = Uuid::from_u128(1);
        observer.on_arrival(id, 0, 0, 0);
        observer.on_arrival(id, 0, 0, 0);
        assert!(phase.deadline_ns().is_none());
        clock.advance_to(15);
        observer.on_terminal(id, ReplayTerminalStatus::Completed);
        assert_eq!(phase.deadline_ns(), Some(25));
        observer.on_terminal(id, ReplayTerminalStatus::Completed);
        assert_eq!(phase.deadline_ns(), Some(25));
    }

    #[test]
    fn timestamped_terminal_uses_run_origin_not_phase_or_reporting_time() {
        let phase = PhaseIdleWatchdog::new(10, 1, PhaseIdleOrigin::Fixed(1_200));
        let clock = Rc::new(SimClock::new());
        let observer = PhaseIdleRequestObserver::new(phase.clone(), clock.clone(), 1_000);
        let timers = phase.worker(0).unwrap();
        let pending = timers.register(9_000, 1_200);
        let uuid = Uuid::from_u128(1);
        observer.on_arrival(uuid, 200, 0, 0);
        clock.advance_to(5_000);
        observer.on_terminal_at(uuid, ReplayTerminalStatus::Completed, 250);
        assert_eq!(phase.deadline_ns(), Some(1_260));
        phase.fire_if_due(5_000);
        timers.synchronize(5_000);
        assert_eq!(pending.target.get(), 5_000);
    }

    #[test]
    fn timestamped_terminal_is_idempotent_for_every_terminal_status() {
        for status in [
            ReplayTerminalStatus::Completed,
            ReplayTerminalStatus::Failed,
            ReplayTerminalStatus::Rejected,
            ReplayTerminalStatus::Canceled,
        ] {
            let phase = PhaseIdleWatchdog::new(10, 1, PhaseIdleOrigin::Fixed(1_200));
            let clock = Rc::new(SimClock::new());
            let observer = PhaseIdleRequestObserver::new(phase.clone(), clock.clone(), 1_000);
            let uuid = Uuid::from_u128(1);
            observer.on_terminal_at(uuid, status, 900);
            assert_eq!(phase.deadline_ns(), Some(1_210));
            observer.on_arrival(uuid, 200, 0, 0);
            observer.on_arrival(uuid, 200, 0, 0);
            assert_eq!(phase.deadline_ns(), None);
            observer.on_terminal_at(uuid, status, 250);
            assert_eq!(phase.deadline_ns(), Some(1_260));
            clock.advance_to(5_000);
            observer.on_terminal_at(uuid, status, 900);
            observer.on_terminal(uuid, status);
            drop(observer);
            assert_eq!(phase.deadline_ns(), Some(1_260));
        }
    }

    #[test]
    fn active_epoch_uses_latest_observed_terminal_despite_callback_order() {
        let phase = PhaseIdleWatchdog::new(10, 2, PhaseIdleOrigin::Fixed(1_200));
        let clock = Rc::new(SimClock::new());
        let first = PhaseIdleRequestObserver::new(phase.clone(), clock.clone(), 1_000);
        let second = PhaseIdleRequestObserver::new(phase.clone(), clock.clone(), 1_000);
        let first_id = Uuid::from_u128(1);
        let second_id = Uuid::from_u128(2);
        first.on_arrival(first_id, 200, 0, 0);
        second.on_arrival(second_id, 200, 0, 0);
        clock.advance_to(5_000);
        first.on_terminal_at(first_id, ReplayTerminalStatus::Completed, 280);
        assert_eq!(phase.deadline_ns(), None);
        second.on_terminal_at(second_id, ReplayTerminalStatus::Failed, 250);
        assert_eq!(phase.deadline_ns(), Some(1_290));
        first.on_terminal_at(first_id, ReplayTerminalStatus::Completed, 900);
        assert_eq!(phase.deadline_ns(), Some(1_290));
    }

    #[test]
    fn arrivals_during_an_active_epoch_keep_its_latest_terminal() {
        let phase = PhaseIdleWatchdog::new(10, 1, PhaseIdleOrigin::Fixed(0));
        phase.on_arrival();
        phase.on_arrival();
        phase.on_terminal(80);
        phase.on_arrival();
        phase.on_terminal(40);
        assert_eq!(phase.deadline_ns(), None);
        phase.on_terminal(20);
        assert_eq!(phase.deadline_ns(), Some(90));
        phase.on_arrival();
        assert_eq!(phase.deadline_ns(), None);
        phase.on_terminal(15);
        assert_eq!(
            phase.deadline_ns(),
            Some(25),
            "a new epoch resets its maximum"
        );
    }

    #[test]
    fn concurrent_terminal_publication_preserves_the_epoch_maximum() {
        let phase = PhaseIdleWatchdog::new(10, 8, PhaseIdleOrigin::Fixed(0));
        let ready = Arc::new(std::sync::Barrier::new(8));
        for _ in 0..8 {
            phase.on_arrival();
        }
        std::thread::scope(|scope| {
            for at_ns in [80, 20, 50, 70, 10, 60, 30, 40] {
                let phase = phase.clone();
                let ready = ready.clone();
                scope.spawn(move || {
                    ready.wait();
                    phase.on_terminal(at_ns);
                });
            }
        });
        assert_eq!(phase.deadline_ns(), Some(90));
        phase.on_terminal(900);
        assert_eq!(phase.deadline_ns(), Some(90));
    }

    #[test]
    fn drop_abandons_only_remaining_requests_at_current_clock_time() {
        let phase = PhaseIdleWatchdog::new(10, 2, PhaseIdleOrigin::Fixed(1_200));
        let clock = Rc::new(SimClock::new());
        let abandoned = PhaseIdleRequestObserver::new(phase.clone(), clock.clone(), 1_000);
        let remaining = PhaseIdleRequestObserver::new(phase.clone(), clock.clone(), 1_000);
        abandoned.on_arrival(Uuid::from_u128(1), 200, 0, 0);
        let completed = Uuid::from_u128(2);
        abandoned.on_arrival(completed, 200, 0, 0);
        abandoned.on_terminal_at(completed, ReplayTerminalStatus::Completed, 250);
        let remaining_id = Uuid::from_u128(3);
        remaining.on_arrival(remaining_id, 200, 0, 0);
        clock.advance_to(5_000);
        drop(abandoned);
        assert_eq!(phase.deadline_ns(), None);
        remaining.on_terminal_at(remaining_id, ReplayTerminalStatus::Canceled, 280);
        assert_eq!(phase.deadline_ns(), Some(5_010));
        clock.advance_to(6_000);
        drop(remaining);
        assert_eq!(phase.deadline_ns(), Some(5_010));
    }

    #[test]
    fn timestamped_terminal_conversion_saturates_at_clock_limits() {
        for (origin, at_ns, expected) in
            [(i64::MAX - 5, 10, i64::MAX), (i64::MIN + 5, -10, i64::MIN)]
        {
            let phase = PhaseIdleWatchdog::new(0, 1, PhaseIdleOrigin::Fixed(0));
            let observer =
                PhaseIdleRequestObserver::new(phase.clone(), Rc::new(SimClock::new()), origin);
            let uuid = Uuid::from_u128(1);
            observer.on_arrival(uuid, 0, 0, 0);
            observer.on_terminal_at(uuid, ReplayTerminalStatus::Completed, at_ns);
            assert_eq!(phase.deadline_ns(), Some(expected));
        }
    }

    #[test]
    fn each_worker_applies_the_same_phase_shift_without_losing_spacing() {
        let phase = PhaseIdleWatchdog::new(10, 2, PhaseIdleOrigin::Fixed(0));
        let a = phase.worker(0).unwrap();
        let b = phase.worker(1).unwrap();
        let first = a.register(20, 0);
        let second = b.register(25, 0);
        phase.fire_if_due(10);
        a.synchronize(10);
        b.synchronize(10);
        assert_eq!((first.target.get(), second.target.get()), (10, 15));
        phase.fire_if_due(11);
        b.synchronize(11);
        assert_eq!(
            second.target.get(),
            15,
            "the consumed idle interval cannot collapse the next gap again"
        );
    }
}
