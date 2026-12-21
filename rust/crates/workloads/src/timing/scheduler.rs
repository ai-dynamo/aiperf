// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clock-backed local-task scheduling for timing workloads.
//!
//! Absolute, relative, and immediate tasks stay `!Send` on the caller's
//! `LocalSet`; the injected [`Clock`] supports real and deterministic execution.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::pin::Pin;
use std::rc::{Rc, Weak};

use aiperf_core::clock::Clock;
use tokio::sync::Notify;
use tokio::task::AbortHandle;

/// Boxed `!Send` future accepted by [`LocalTaskScheduler`].
pub type LocalTask = Pin<Box<dyn Future<Output = ()> + 'static>>;

/// Scheduler seam shared by clock-driven workload strategies.
pub trait LocalTaskScheduler {
    /// Execute `task` on the local executor as soon as it can be polled.
    fn execute_async(&self, task: LocalTask);

    /// Execute `task` at absolute `target_ns` on the injected clock timeline.
    /// A target at or before `now` executes immediately after one task yield.
    fn schedule_at_ns(&self, target_ns: i64, task: LocalTask);

    /// Execute `task` after `delay_ns` on the injected clock timeline.
    /// A non-positive delay executes immediately after one task yield.
    fn schedule_later(&self, delay_ns: i64, task: LocalTask);

    /// Cancel delayed tasks that have not started yet. Already-running tasks
    /// are allowed to drain so HTTP dispatch is never abandoned mid-response.
    fn cancel_pending(&self);

    /// Cancel every delayed or running task tracked by this scheduler.
    ///
    /// Phase grace escalation uses this after asking the backend to cancel its
    /// in-flight requests. Dropping a running dispatch future is the local-loop
    /// backstop when a backend does not produce a terminal callback.
    fn cancel_all(&self);

    /// Execute `task` at absolute `target_ns`, tagged with logical groups
    /// (e.g. a replay runtime-tree root and the system replay group) that
    /// [`Self::cap_pending_delay_for_group`] can later advance. Behaves exactly
    /// like [`Self::schedule_at_ns`] otherwise.
    fn schedule_grouped_at_ns(&self, target_ns: i64, group_ids: &[String], task: LocalTask);

    /// Uniformly advance one group's pending (not-yet-fired) timers so the
    /// earliest is at most `max_delay_ns` away from now, preserving their relative
    /// order and spacing. Returns the number of nanoseconds shifted, or `0`
    /// if no pending timer in the group needed advancing. Only timers
    /// scheduled via [`Self::schedule_grouped_at_ns`] with a matching
    /// `group_id` are affected; ungrouped timers and other groups are untouched.
    fn cap_pending_delay_for_group(&self, group_id: &str, max_delay_ns: i64) -> i64;

    /// Number of timers in `group_id` still waiting to fire. Activated tasks
    /// are excluded even while their callbacks remain in the activation yield.
    fn pending_count_for_group(&self, group_id: &str) -> usize;

    /// Number of delayed or running tasks currently tracked by the scheduler.
    fn task_count(&self) -> usize;

    /// Resolve once every tracked task has drained.
    fn wait_idle(&self) -> LocalTask;

    /// Enrol one unit of work that this scheduler does not drive, so
    /// [`Self::task_count`] and [`Self::wait_idle`] still account for it.
    ///
    /// A pushed request (`--dispatch centralized`) is owned end to end by a
    /// worker thread and reported back out of band, so no local future
    /// represents it. Without this handle the phase's drain barrier would see
    /// an idle scheduler while requests were still in flight and finalize the
    /// phase early. The returned handle releases the slot on drop, matching the
    /// guard a spawned task carries. [`Self::cancel_all`] cannot abort one —
    /// the work is on another thread — so the owner must cancel it at the
    /// source and let the resulting terminal drop the handle.
    fn begin_external_task(&self) -> ExternalTask;
}

/// Scheduler-drain enrolment for work driven outside the local executor.
///
/// Released on drop; see [`LocalTaskScheduler::begin_external_task`].
pub struct ExternalTask {
    state: Rc<SchedulerState>,
}

impl Drop for ExternalTask {
    fn drop(&mut self) {
        self.state.finish_task();
    }
}

/// A tracked delayed task awaiting its `target_ns`, keyed by pending id in
/// [`SchedulerState::pending`] so [`ClockTaskScheduler::cap_pending_delay_for_group`]
/// can retarget it in place.
struct PendingTimer {
    target_ns: i64,
    /// Clock instant at which the timer was armed. A timer armed at or after
    /// its target ranks at its arming instant, so initially elapsed timers keep
    /// registration order regardless of when the driver task first observes them.
    armed_at_ns: i64,
    group_ids: Option<Rc<[String]>>,
    activation: Option<QueuedTask>,
}

struct QueuedTask {
    task: LocalTask,
    observer: Option<Rc<ObserverToken>>,
    /// Drain accounting for a counted timer. It rides on the queued activation
    /// rather than inside a wrapper future, so registering a timer costs one
    /// heap object (the caller's task) instead of two.
    count_guard: Option<TaskCountGuard>,
}

/// Independent cancellation for an uncounted observer timer or callback.
///
/// Dropping a handle detaches it; only [`Self::abort`] cancels its work.
#[derive(Clone)]
pub struct ObserverTaskHandle {
    token: Rc<ObserverToken>,
}

impl ObserverTaskHandle {
    /// Cancel queued or running observer work. Repeated calls are harmless.
    pub fn abort(&self) {
        self.token.is_cancelled.set(true);
        let running = self.token.running.borrow_mut().take();
        if let Some(state) = self.token.state.upgrade() {
            state.remove_pending(self.token.pending_id.get());
        }
        if let Some(running) = running {
            running.abort();
        }
    }

    /// Whether the observer's user future has been dropped or completed.
    pub fn is_finished(&self) -> bool {
        self.token.is_finished.get()
    }
}

struct ObserverToken {
    state: Weak<SchedulerState>,
    pending_id: Cell<u64>,
    is_cancelled: Cell<bool>,
    is_finished: Cell<bool>,
    running: RefCell<Option<AbortHandle>>,
}

struct ObserverPayload {
    task: Option<LocalTask>,
    token: Rc<ObserverToken>,
}

struct ObserverFinishGuard(Rc<ObserverToken>);

impl Drop for ObserverFinishGuard {
    fn drop(&mut self) {
        self.0.is_finished.set(true);
        let running = self.0.running.borrow_mut().take();
        drop(running);
    }
}

impl Drop for ObserverPayload {
    fn drop(&mut self) {
        // A destructor may inspect or abort its handle. Finish only after the
        // user future is gone, including unwinding, without a token-slot borrow.
        let _finished = ObserverFinishGuard(self.token.clone());
        drop(self.task.take());
    }
}

/// Shared callback invoked when a grouped timer finishes without being cancelled.
pub type GroupTaskObserver = Rc<dyn Fn(&str)>;

struct SchedulerState {
    clock: Rc<dyn Clock>,
    tasks: Cell<usize>,
    running: Cell<usize>,
    running_groups: RefCell<BTreeMap<String, usize>>,
    drain_observer: RefCell<Option<Rc<dyn Fn()>>>,
    group_task_observer: RefCell<Option<GroupTaskObserver>>,
    idle: Notify,
    cancel_epoch: Cell<u64>,
    timers_changed: Notify,
    timer_driver_running: Cell<bool>,
    deadlines: RefCell<BTreeSet<(i64, u64)>>,
    abort_epoch: Cell<u64>,
    all_cancelled: Notify,
    pending: RefCell<BTreeMap<u64, PendingTimer>>,
    groups: RefCell<BTreeMap<String, BTreeSet<(i64, u64)>>>,
    next_pending_id: Cell<u64>,
    /// Scratch id buffer for `ClockTaskScheduler::cap_pending_delay_for_group`,
    /// which must snapshot a group's members before retargeting them. The cap
    /// pass runs once per group per watchdog tick, so a fresh `Vec` per call is
    /// pure churn on a hot path.
    selected: RefCell<Vec<u64>>,
}

struct PendingTimerGuard {
    state: Rc<SchedulerState>,
    pending_id: u64,
}

impl Drop for PendingTimerGuard {
    fn drop(&mut self) {
        self.state.remove_pending(self.pending_id);
    }
}

struct GroupTaskCompletion {
    task: Option<LocalTask>,
    state: Rc<SchedulerState>,
    group_ids: Option<Rc<[String]>>,
    callback_executed: Option<Rc<Cell<bool>>>,
    abort_epoch: u64,
    completed: bool,
    polling: bool,
}

impl Future for GroupTaskCompletion {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<()> {
        let this = self.get_mut();
        this.polling = true;
        let result = match this.task.as_mut() {
            Some(task) => task.as_mut().poll(cx),
            None => std::task::Poll::Ready(()),
        };
        this.polling = false;
        if result.is_ready() {
            this.completed = true;
        }
        result
    }
}

impl Drop for GroupTaskCompletion {
    fn drop(&mut self) {
        // Returning Ready from the activation guard is not completion: a
        // cancel-epoch change may have skipped the grouped callback entirely.
        // Notify only for a callback that actually entered and then returned or
        // unwound. Executor abandonment without either outcome is not completion.
        let completed = self
            .callback_executed
            .as_ref()
            .is_some_and(|executed| executed.get())
            && (self.completed || (self.polling && std::thread::panicking()));
        // During unwinding the inner spawn scope is still pending. Drop it
        // explicitly before notifying so its running-group and drain guards
        // release first on every terminal path, not only normal return.
        drop(self.task.take());
        if completed && self.state.abort_epoch.get() == self.abort_epoch {
            self.state
                .notify_group_task_done(self.group_ids.as_deref().unwrap_or(&[]));
        }
    }
}

struct TimerDriverGuard {
    state: Rc<SchedulerState>,
    is_armed: bool,
}

impl Drop for TimerDriverGuard {
    fn drop(&mut self) {
        if self.is_armed {
            self.state.timer_driver_running.set(false);
            self.state
                .cancel_epoch
                .set(self.state.cancel_epoch.get().wrapping_add(1));
            self.state.clear_pending();
        }
    }
}

struct TaskCountGuard {
    state: Rc<SchedulerState>,
}

impl Drop for TaskCountGuard {
    fn drop(&mut self) {
        self.state.finish_task();
    }
}

struct RunningTaskGuard {
    state: Rc<SchedulerState>,
}

impl Drop for RunningTaskGuard {
    #[expect(
        clippy::expect_used,
        reason = "invariant: each guard owns exactly one running-task activation"
    )]
    fn drop(&mut self) {
        // Each guard owns exactly one activation, including before first poll.
        let remaining = self
            .state
            .running
            .get()
            .checked_sub(1)
            .expect("running scheduler guard owns an active slot");
        self.state.running.set(remaining);
        if remaining == 0 {
            let observer = self.state.drain_observer.borrow().clone();
            if let Some(observer) = observer {
                observer();
            }
        }
    }
}

struct RunningGroupGuard {
    state: Rc<SchedulerState>,
    group_ids: Rc<[String]>,
    abort_epoch: u64,
    finished: Cell<bool>,
}

impl RunningGroupGuard {
    fn new(state: Rc<SchedulerState>, group_ids: Option<Rc<[String]>>) -> Option<Self> {
        let group_ids = group_ids.filter(|groups| !groups.is_empty());
        let group_ids = group_ids?;
        let abort_epoch = state.abort_epoch.get();
        {
            let mut running = state.running_groups.borrow_mut();
            for (index, group_id) in group_ids.iter().enumerate() {
                if group_ids[..index].contains(group_id) {
                    continue;
                }
                *running.entry(group_id.clone()).or_insert(0) += 1;
            }
        }
        Some(Self {
            state,
            group_ids,
            abort_epoch,
            finished: Cell::new(false),
        })
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: a running group guard owns one active slot in each of its groups"
    )]
    fn finish(&self) {
        if self.finished.replace(true) || self.state.abort_epoch.get() != self.abort_epoch {
            return;
        }
        let mut running = self.state.running_groups.borrow_mut();
        for (index, group_id) in self.group_ids.iter().enumerate() {
            if self.group_ids[..index].contains(group_id) {
                continue;
            }
            let Some(count) = running.get_mut(group_id) else {
                continue;
            };
            *count = count
                .checked_sub(1)
                .expect("running group guard owns an active group slot");
            if *count == 0 {
                running.remove(group_id);
            }
        }
    }
}

impl Drop for RunningGroupGuard {
    fn drop(&mut self) {
        // `cancel_all` clears the ledger synchronously. An old activation must
        // not decrement a same-named group created in the next abort epoch.
        self.finish();
    }
}

struct TaskCompletionGuard {
    running: Option<RunningTaskGuard>,
    groups: Option<RunningGroupGuard>,
}

impl Drop for TaskCompletionGuard {
    fn drop(&mut self) {
        // For grouped work, GroupTaskCompletion wraps this entire spawn scope.
        // Exclude the task and publish its drain transition before that wrapper
        // notifies the group observer from its own Drop implementation.
        if let Some(groups) = &self.groups {
            groups.finish();
        }
        drop(self.running.take());
    }
}

impl SchedulerState {
    fn clear_pending(&self) {
        let pending = std::mem::take(&mut *self.pending.borrow_mut());
        self.groups.borrow_mut().clear();
        self.deadlines.borrow_mut().clear();
        self.timers_changed.notify_one();
        drop(pending);
    }

    fn remove_pending(&self, pending_id: u64) {
        let Some(entry) = self.pending.borrow_mut().remove(&pending_id) else {
            return;
        };
        self.deadlines
            .borrow_mut()
            .remove(&(entry.target_ns, pending_id));
        {
            let mut groups = self.groups.borrow_mut();
            for group_id in entry.group_ids.as_deref().unwrap_or(&[]).iter() {
                if let Some(members) = groups.get_mut(group_id) {
                    members.remove(&(entry.target_ns, pending_id));
                    if members.is_empty() {
                        groups.remove(group_id);
                    }
                }
            }
        }
        self.timers_changed.notify_one();
        // User futures may own scheduler handles; drop outside index borrows.
        drop(entry);
    }

    fn start_task(&self) {
        self.tasks.set(self.tasks.get() + 1);
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: every finish_task pairs with an earlier start_task"
    )]
    fn finish_task(&self) {
        let remaining = self
            .tasks
            .get()
            .checked_sub(1)
            .expect("scheduler task count cannot underflow");
        self.tasks.set(remaining);
        if remaining == 0 {
            self.idle.notify_waiters();
        }
    }

    fn notify_group_task_done(&self, group_ids: &[String]) {
        if group_ids.is_empty() {
            return;
        }
        let observer = self.group_task_observer.borrow().clone();
        let Some(observer) = observer else {
            return;
        };
        for (index, group_id) in group_ids.iter().enumerate() {
            if !group_ids[..index].contains(group_id) {
                observer(group_id);
            }
        }
    }
}

/// [`Clock`]-backed implementation of [`LocalTaskScheduler`].
///
/// Delayed tasks capture a cancellation generation. Cancelling advances that
/// generation and wakes parked tasks without interrupting in-flight transport.
#[derive(Clone)]
pub struct ClockTaskScheduler {
    state: Rc<SchedulerState>,
}

impl ClockTaskScheduler {
    /// Create a scheduler over `clock`. It must be used from a Tokio `LocalSet`.
    pub fn new(clock: Rc<dyn Clock>) -> Self {
        Self {
            state: Rc::new(SchedulerState {
                clock,
                tasks: Cell::new(0),
                running: Cell::new(0),
                running_groups: RefCell::new(BTreeMap::new()),
                drain_observer: RefCell::new(None),
                group_task_observer: RefCell::new(None),
                idle: Notify::new(),
                cancel_epoch: Cell::new(0),
                timers_changed: Notify::new(),
                timer_driver_running: Cell::new(false),
                deadlines: RefCell::new(BTreeSet::new()),
                abort_epoch: Cell::new(0),
                all_cancelled: Notify::new(),
                pending: RefCell::new(BTreeMap::new()),
                groups: RefCell::new(BTreeMap::new()),
                next_pending_id: Cell::new(0),
                selected: RefCell::new(Vec::new()),
            }),
        }
    }

    /// Observe the actual delayed-timer ledger without driving or waiting for work.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn pending_timer_count_for_probe(&self) -> usize {
        self.state.pending.borrow().len()
    }

    /// The scheduler's abort epoch: bumped by every [`LocalTaskScheduler::
    /// cancel_all`], so a component that issued work before a grace escalation
    /// can distinguish "dropped by the abort" from "dropped by a fault".
    pub fn abort_epoch(&self) -> u64 {
        self.state.abort_epoch.get()
    }

    /// Schedule a cancellation-owned observer timer without extending work drain.
    ///
    /// The timer shares pending/all cancellation epochs with ordinary work but
    /// does not contribute to `task_count` or `wait_idle`. Its owner must cancel
    /// pending observers when the observed phase ends. The returned handle also
    /// lets an owner retire an invalidated observer before its deadline.
    pub fn schedule_observer_at_ns(&self, target_ns: i64, task: LocalTask) -> ObserverTaskHandle {
        let token = Rc::new(ObserverToken {
            state: Rc::downgrade(&self.state),
            pending_id: Cell::new(0),
            is_cancelled: Cell::new(false),
            is_finished: Cell::new(false),
            running: RefCell::new(None),
        });
        let payload = ObserverPayload {
            task: Some(task),
            token: token.clone(),
        };
        let task = Box::pin(async move {
            let mut payload = payload;
            if let Some(task) = payload.task.as_mut() {
                task.await;
            }
        });
        let id = self.register_timer(
            target_ns,
            Vec::new(),
            QueuedTask {
                task,
                observer: Some(token.clone()),
                count_guard: None,
            },
        );
        token.pending_id.set(id);
        ObserverTaskHandle { token }
    }

    /// Replace the callback invoked when all activated ordinary work drains.
    /// Queued-before-first-poll callbacks count; future timers, observers and
    /// external-task enrolments do not. Fires only on a one-to-zero transition,
    /// independently of phase-drain accounting. The callback may reenter this scheduler.
    pub fn set_drain_observer(&self, observer: Option<Rc<dyn Fn()>>) {
        let previous = self.state.drain_observer.replace(observer);
        drop(previous);
    }

    /// Count activated, unfinished tasks owned by `group_id`. Activation is
    /// counted before the task's first poll, including its initial yield.
    pub fn running_count_for_group(&self, group_id: &str) -> usize {
        self.state
            .running_groups
            .borrow()
            .get(group_id)
            .copied()
            .unwrap_or(0)
    }

    /// Observe each grouped timer when its callback finishes by returning or unwinding.
    /// Cancelled tasks and unfinished futures dropped by the executor do not
    /// notify. A task carrying several distinct groups notifies each group
    /// once, after all of its user-visible effects have completed and after its
    /// running-group and drain guards have released.
    pub fn set_group_task_observer(&self, observer: Option<GroupTaskObserver>) {
        let previous = self.state.group_task_observer.replace(observer);
        drop(previous);
    }

    fn spawn_tracked(&self, task: LocalTask) {
        self.spawn_task(task, true, true, None, None);
    }

    fn spawn_task(
        &self,
        task: impl Future<Output = ()> + 'static,
        is_counted: bool,
        is_work: bool,
        group_ids: Option<Rc<[String]>>,
        callback_executed: Option<Rc<Cell<bool>>>,
    ) -> AbortHandle {
        if is_counted {
            self.state.start_task();
        }
        let state = self.state.clone();
        let task_count = is_counted.then(|| TaskCountGuard {
            state: state.clone(),
        });
        let running_guard = is_work.then(|| {
            state.running.set(state.running.get() + 1);
            RunningTaskGuard {
                state: state.clone(),
            }
        });
        let running_groups = RunningGroupGuard::new(state.clone(), group_ids.clone());
        let completion_guard = TaskCompletionGuard {
            running: running_guard,
            groups: running_groups,
        };
        let abort_epoch = state.abort_epoch.get();
        let task_state = state.clone();
        let task: LocalTask = Box::pin(async move {
            let _completion_guard = completion_guard;
            let _task_count = task_count;
            let cancelled = task_state.all_cancelled.notified();
            tokio::pin!(cancelled);
            cancelled.as_mut().enable();
            if task_state.abort_epoch.get() == abort_epoch {
                tokio::pin!(task);
                tokio::select! {
                    biased;
                    // Teardown can make another task ready (a dropped relay
                    // sender, for example). It must not resume after abort.
                    _ = &mut cancelled => {}
                    _ = &mut task => {}
                }
            }
        });
        match group_ids {
            Some(group_ids) => tokio::task::spawn_local(GroupTaskCompletion {
                task: Some(task),
                state,
                group_ids: Some(group_ids),
                callback_executed,
                abort_epoch,
                completed: false,
                polling: false,
            }),
            None => tokio::task::spawn_local(task),
        }
        .abort_handle()
    }

    fn spawn_delayed(&self, target_ns: i64, group_ids: Vec<String>, task: LocalTask) {
        self.state.start_task();
        self.register_timer(
            target_ns,
            group_ids,
            QueuedTask {
                task,
                observer: None,
                count_guard: Some(TaskCountGuard {
                    state: self.state.clone(),
                }),
            },
        );
    }

    fn register_timer(
        &self,
        target_ns: i64,
        group_ids: Vec<String>,
        activation: QueuedTask,
    ) -> u64 {
        let state = &self.state;
        let pending_id = state.next_pending_id.get();
        state.next_pending_id.set(pending_id + 1);
        {
            let mut groups = state.groups.borrow_mut();
            for group_id in group_ids.iter() {
                // Probe before `entry`: the group is normally already present
                // (its id is stable across a trace's turns), and `entry` would
                // clone the key just to drop it. Only the absent case allocates.
                if let Some(members) = groups.get_mut(group_id) {
                    members.insert((target_ns, pending_id));
                } else {
                    groups
                        .entry(group_id.clone())
                        .or_default()
                        .insert((target_ns, pending_id));
                }
            }
        }
        let group_ids: Option<Rc<[String]>> = if group_ids.is_empty() {
            None
        } else {
            Some(group_ids.into())
        };
        state.pending.borrow_mut().insert(
            pending_id,
            PendingTimer {
                target_ns,
                armed_at_ns: state.clock.now_ns(),
                group_ids,
                activation: Some(activation),
            },
        );
        state.deadlines.borrow_mut().insert((target_ns, pending_id));
        state.timers_changed.notify_one();
        if !state.timer_driver_running.replace(true) {
            let scheduler = self.clone();
            // Own queued payload cleanup even if the LocalSet drops this task
            // before its first poll. Infrastructure is not an abort-epoch task.
            let guard = TimerDriverGuard {
                state: state.clone(),
                is_armed: true,
            };
            tokio::task::spawn_local(async move { scheduler.drive_timers(guard).await });
        }
        pending_id
    }

    async fn drive_timers(self, mut guard: TimerDriverGuard) {
        let mut sleeper: Option<(i64, LocalTask)> = None;
        // The due ledger is drained on every iteration of this loop, so it
        // keeps its capacity across iterations rather than allocating a fresh
        // `Vec` for each dispatch batch.
        let mut due: Vec<(i64, u64)> = Vec::new();
        loop {
            let changed = self.state.timers_changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let next = self.state.deadlines.borrow().first().copied();
            let Some((target_ns, _)) = next else {
                self.state.timer_driver_running.set(false);
                guard.is_armed = false;
                return;
            };
            let wait_ns = target_ns.saturating_sub(self.state.clock.now_ns());
            if wait_ns > 0 {
                if sleeper
                    .as_ref()
                    .is_none_or(|(deadline, _)| *deadline != target_ns)
                {
                    sleeper = Some((target_ns, self.state.clock.clone().sleep_until(target_ns)));
                }
                if let Some((_, sleep)) = sleeper.as_mut() {
                    tokio::select! {
                        _ = sleep => { sleeper = None; }
                        _ = &mut changed => {}
                    }
                }
                continue;
            }
            sleeper = None;
            let now = self.state.clock.now_ns();
            due.clear();
            {
                let pending = self.state.pending.borrow();
                let mut deadlines = self.state.deadlines.borrow_mut();
                while deadlines.first().is_some_and(|&(target, _)| target <= now) {
                    if let Some((target, id)) = deadlines.pop_first()
                        && let Some(entry) = pending.get(&id)
                    {
                        due.push((target.max(entry.armed_at_ns), id));
                    }
                }
            }
            // Initially elapsed timers tie at their arming instant; already
            // parked timers retain deadline order even across a clock jump.
            due.sort_unstable();
            for &(_, id) in &due {
                let Some((activation, group_ids)) = self
                    .state
                    .pending
                    .borrow_mut()
                    .get_mut(&id)
                    .map(|entry| (entry.activation.take(), entry.group_ids.clone()))
                else {
                    continue;
                };
                let Some(QueuedTask {
                    task,
                    observer,
                    count_guard,
                }) = activation
                else {
                    continue;
                };
                let state = self.state.clone();
                let epoch = state.cancel_epoch.get();
                let pending_guard = PendingTimerGuard {
                    state: state.clone(),
                    pending_id: id,
                };
                let observer_for_task = observer.clone();
                let callback_executed = group_ids.as_ref().map(|_| Rc::new(Cell::new(false)));
                let executed_in_callback = callback_executed.clone();
                let running = self.spawn_task(
                    async move {
                        let _count_guard = count_guard;
                        tokio::task::yield_now().await;
                        drop(pending_guard);
                        if state.cancel_epoch.get() == epoch
                            && observer_for_task
                                .as_ref()
                                .is_none_or(|token| !token.is_cancelled.get())
                        {
                            if let Some(executed) = executed_in_callback {
                                executed.set(true);
                            }
                            task.await;
                        }
                    },
                    false,
                    observer.is_none(),
                    group_ids,
                    callback_executed,
                );
                if let Some(observer) = observer {
                    *observer.running.borrow_mut() = Some(running);
                    if observer.is_cancelled.get() {
                        let running = observer.running.borrow_mut().take();
                        if let Some(running) = running {
                            running.abort();
                        }
                    }
                }
            }
        }
    }
}

impl LocalTaskScheduler for ClockTaskScheduler {
    fn execute_async(&self, task: LocalTask) {
        self.spawn_tracked(task);
    }

    fn schedule_at_ns(&self, target_ns: i64, task: LocalTask) {
        self.spawn_delayed(target_ns, Vec::new(), task);
    }

    fn schedule_later(&self, delay_ns: i64, task: LocalTask) {
        let target = self.state.clock.now_ns().saturating_add(delay_ns);
        self.spawn_delayed(target, Vec::new(), task);
    }

    fn schedule_grouped_at_ns(&self, target_ns: i64, group_ids: &[String], task: LocalTask) {
        self.spawn_delayed(target_ns, group_ids.to_vec(), task);
    }

    fn cancel_pending(&self) {
        self.state
            .cancel_epoch
            .set(self.state.cancel_epoch.get().wrapping_add(1));
        self.state.clear_pending();
    }

    fn cancel_all(&self) {
        self.state
            .cancel_epoch
            .set(self.state.cancel_epoch.get().wrapping_add(1));
        self.state
            .abort_epoch
            .set(self.state.abort_epoch.get().wrapping_add(1));
        self.state.all_cancelled.notify_waiters();
        // Publish both generations and clear running ownership before user
        // destructors can inspect the scheduler or schedule replacement work.
        self.state.running_groups.borrow_mut().clear();
        self.state.clear_pending();
    }

    fn cap_pending_delay_for_group(&self, group_id: &str, max_delay_ns: i64) -> i64 {
        let now = self.state.clock.now_ns();
        let mut groups = self.state.groups.borrow_mut();
        let Some(members) = groups.get(group_id) else {
            return 0;
        };
        let Some(&(earliest, _)) = members.first() else {
            return 0;
        };
        let shift_ns = earliest - now - max_delay_ns;
        if shift_ns <= 0 {
            return 0;
        }
        let mut selected = self.state.selected.borrow_mut();
        selected.clear();
        selected.extend(members.iter().map(|(_, id)| *id));
        let mut pending = self.state.pending.borrow_mut();
        let mut deadlines = self.state.deadlines.borrow_mut();
        for &id in selected.iter() {
            let Some(entry) = pending.get_mut(&id) else {
                continue;
            };
            let target_ns = (entry.target_ns - shift_ns).max(now);
            for group_id in entry.group_ids.as_deref().unwrap_or(&[]).iter() {
                if let Some(members) = groups.get_mut(group_id) {
                    members.remove(&(entry.target_ns, id));
                    members.insert((target_ns, id));
                }
            }
            // Activated timers remain group members through their yield, but
            // must never be activated a second time after a cap.
            if entry.activation.is_some() {
                deadlines.remove(&(entry.target_ns, id));
                deadlines.insert((target_ns, id));
            }
            entry.target_ns = target_ns;
        }
        drop(deadlines);
        drop(pending);
        drop(selected);
        drop(groups);
        self.state.timers_changed.notify_one();
        shift_ns
    }

    fn pending_count_for_group(&self, group_id: &str) -> usize {
        let groups = self.state.groups.borrow();
        let Some(members) = groups.get(group_id) else {
            return 0;
        };
        let pending = self.state.pending.borrow();
        members
            .iter()
            .filter(|(_, id)| {
                pending
                    .get(id)
                    .is_some_and(|entry| entry.activation.is_some())
            })
            .count()
    }

    fn task_count(&self) -> usize {
        self.state.tasks.get()
    }

    fn wait_idle(&self) -> LocalTask {
        let state = self.state.clone();
        Box::pin(async move {
            loop {
                let idle = state.idle.notified();
                if state.tasks.get() == 0 {
                    return;
                }
                idle.await;
            }
        })
    }

    fn begin_external_task(&self) -> ExternalTask {
        self.state.start_task();
        ExternalTask {
            state: self.state.clone(),
        }
    }
}

#[cfg(test)]
#[path = "scheduler/drain_tests.rs"]
mod drain_tests;

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::drive_sim;

    use super::*;

    #[test]
    fn cancellation_wins_when_peer_teardown_also_readies_a_task() {
        let clock = Rc::new(SimClock::new());
        let task_clock = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            for _ in 0..32 {
                let scheduler = ClockTaskScheduler::new(task_clock.clone());
                let (relay_tx, relay_rx) = tokio::sync::oneshot::channel::<()>();
                scheduler.execute_async(Box::pin(async move {
                    std::future::pending::<()>().await;
                    drop(relay_tx);
                }));
                let resumed = Rc::new(Cell::new(false));
                let observed = resumed.clone();
                scheduler.execute_async(Box::pin(async move {
                    let _ = relay_rx.await;
                    observed.set(true);
                }));
                let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
                scheduler.execute_async(Box::pin(async move {
                    let _ = ready_tx.send(());
                }));
                ready_rx.await.unwrap();
                assert!(!resumed.get());
                scheduler.cancel_all();
                scheduler.wait_idle().await;
                assert!(
                    !resumed.get(),
                    "peer teardown must not win against cancellation"
                );
                assert_eq!(scheduler.task_count(), 0);
            }
        });
        assert!(!outcome.deadlocked);
    }

    #[test]
    fn initially_elapsed_timers_keep_registration_order() {
        let clock = Rc::new(SimClock::new());
        clock.advance_to(100);
        let body_clock = clock.clone();
        let log = Rc::new(RefCell::new(Vec::new()));
        let observed = log.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let first = observed.clone();
            let cancel = scheduler.clone();
            scheduler.schedule_at_ns(
                100,
                Box::pin(async move {
                    first.borrow_mut().push("first");
                    cancel.cancel_pending();
                }),
            );
            scheduler.schedule_at_ns(
                50,
                Box::pin(async move {
                    observed.borrow_mut().push("second");
                }),
            );
            scheduler.wait_idle().await;
        });
        assert!(!outcome.deadlocked);
        assert_eq!(*log.borrow(), vec!["first"]);
    }

    #[test]
    fn observer_self_abort_and_destructor_reentry_finish_once() {
        struct AbortOnDrop(ObserverTaskHandle, Rc<Cell<usize>>);
        impl Drop for AbortOnDrop {
            fn drop(&mut self) {
                assert!(!self.0.is_finished());
                self.0.abort();
                self.1.set(self.1.get() + 1);
            }
        }
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let drops = Rc::new(Cell::new(0));
        let observed = drops.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let slot: Rc<RefCell<Option<ObserverTaskHandle>>> = Rc::new(RefCell::new(None));
            let task_slot = slot.clone();
            let handle = scheduler.schedule_observer_at_ns(
                0,
                Box::pin(async move {
                    let handle = task_slot.borrow_mut().take().unwrap();
                    let _drop = AbortOnDrop(handle.clone(), observed);
                    handle.abort();
                    assert!(!handle.is_finished());
                    std::future::pending::<()>().await;
                }),
            );
            *slot.borrow_mut() = Some(handle.clone());
            for _ in 0..16 {
                tokio::task::yield_now().await;
            }
            assert!(handle.is_finished());
            assert!(scheduler.state.pending.borrow().is_empty());
        });
        assert!(!outcome.deadlocked);
        assert_eq!(drops.get(), 1);
    }

    #[test]
    fn parked_timers_crossed_by_clock_jump_keep_deadline_order() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let log = Rc::new(RefCell::new(Vec::new()));
        let observed = log.clone();
        let outcome = drive_sim(clock.clone(), move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock.clone());
            let late_log = observed.clone();
            let cancel = scheduler.clone();
            scheduler.schedule_at_ns(
                100,
                Box::pin(async move {
                    late_log.borrow_mut().push("late");
                    cancel.cancel_pending();
                }),
            );
            scheduler.schedule_at_ns(
                50,
                Box::pin(async move {
                    observed.borrow_mut().push("early");
                }),
            );
            scheduler.execute_async(Box::pin(async move {
                body_clock.clone().sleep(1).await;
                body_clock.advance_to(100);
            }));
            scheduler.wait_idle().await;
        });
        assert!(!outcome.deadlocked);
        assert_eq!(*log.borrow(), vec!["early", "late"]);
        assert_eq!(clock.now_ns(), 100);
    }

    #[test]
    fn observer_handles_detach_clone_abort_and_report_payload_completion() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let fired = Rc::new(Cell::new(0));
        let observed = fired.clone();
        let outcome = drive_sim(clock.clone(), move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let cancelled = scheduler.schedule_observer_at_ns(
                100,
                Box::pin(async {
                    panic!("cancelled observer entered");
                }),
            );
            let cloned = cancelled.clone();
            assert!(!cancelled.is_finished());
            cloned.abort();
            assert!(cancelled.is_finished());
            cancelled.abort();
            assert!(scheduler.state.pending.borrow().is_empty());
            drop(scheduler.schedule_observer_at_ns(
                20,
                Box::pin(async move {
                    observed.set(observed.get() + 1);
                }),
            ));
            scheduler.schedule_at_ns(40, Box::pin(async {}));
            scheduler.wait_idle().await;
        });
        assert!(!outcome.deadlocked);
        assert_eq!(fired.get(), 1);
        assert_eq!(clock.now_ns(), 40);
    }

    #[test]
    fn pending_cancel_keeps_entered_observer_but_handle_abort_finishes_it() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let outcome = drive_sim(clock.clone(), move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let entered = Rc::new(Notify::new());
            let entry = entered.clone();
            let handle = scheduler.schedule_observer_at_ns(
                0,
                Box::pin(async move {
                    entry.notify_one();
                    std::future::pending::<()>().await;
                }),
            );
            entered.notified().await;
            scheduler.cancel_pending();
            assert!(!handle.is_finished());
            handle.abort();
            assert!(
                !handle.is_finished(),
                "abort request is not completed destruction"
            );
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            assert!(handle.is_finished());
            assert!(scheduler.state.pending.borrow().is_empty());
        });
        assert!(!outcome.deadlocked);
        assert_eq!(clock.now_ns(), 0);
    }

    #[test]
    fn ordinary_and_observer_ties_share_registration_order() {
        for observer_first in [false, true] {
            let clock = Rc::new(SimClock::new());
            let body_clock = clock.clone();
            let log = Rc::new(RefCell::new(Vec::new()));
            let observed = log.clone();
            let outcome = drive_sim(clock, move |_| async move {
                let scheduler = ClockTaskScheduler::new(body_clock);
                let ordinary = {
                    let log = observed.clone();
                    Box::pin(async move {
                        log.borrow_mut().push("ordinary");
                    }) as LocalTask
                };
                let observer = {
                    let log = observed.clone();
                    let scheduler = scheduler.clone();
                    Box::pin(async move {
                        log.borrow_mut().push("observer");
                        scheduler.cancel_pending();
                    }) as LocalTask
                };
                if observer_first {
                    scheduler.schedule_observer_at_ns(0, observer);
                    scheduler.schedule_at_ns(0, ordinary);
                } else {
                    scheduler.schedule_at_ns(0, ordinary);
                    scheduler.schedule_observer_at_ns(0, observer);
                }
                scheduler.wait_idle().await;
            });
            assert!(!outcome.deadlocked);
            let expected = if observer_first {
                vec!["observer"]
            } else {
                vec!["ordinary", "observer"]
            };
            assert_eq!(*log.borrow(), expected, "observer_first={observer_first}");
        }
    }

    #[test]
    fn queued_payloads_drop_when_local_set_exits_before_driver_poll() {
        struct DropProbe(Rc<Cell<usize>>);
        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let local = tokio::task::LocalSet::new();
        let drops = Rc::new(Cell::new(0));
        let weak = runtime.block_on(local.run_until(async {
            let scheduler = ClockTaskScheduler::new(Rc::new(SimClock::new()));
            let weak = Rc::downgrade(&scheduler.state);
            let probe = DropProbe(drops.clone());
            scheduler.schedule_at_ns(
                100,
                Box::pin(async move {
                    drop(probe);
                }),
            );
            assert_eq!(scheduler.task_count(), 1);
            weak
        }));
        drop(local);
        assert_eq!(drops.get(), 1);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn cancelling_queued_payload_can_reenter_scheduling() {
        struct RescheduleOnDrop(ClockTaskScheduler, Rc<Cell<usize>>);
        impl Drop for RescheduleOnDrop {
            fn drop(&mut self) {
                let mark = || {
                    let fired = self.1.clone();
                    Box::pin(async move {
                        fired.set(fired.get() + 1);
                    }) as LocalTask
                };
                self.0.execute_async(mark());
                self.0.schedule_observer_at_ns(20, mark());
                self.0.schedule_at_ns(40, mark());
            }
        }
        for cancel_all in [false, true] {
            let clock = Rc::new(SimClock::new());
            let body_clock = clock.clone();
            let fired = Rc::new(Cell::new(0));
            let observed = fired.clone();
            let outcome = drive_sim(clock.clone(), move |_| async move {
                let scheduler = ClockTaskScheduler::new(body_clock);
                let probe = RescheduleOnDrop(scheduler.clone(), observed);
                scheduler.schedule_at_ns(
                    100,
                    Box::pin(async move {
                        drop(probe);
                    }),
                );
                if cancel_all {
                    scheduler.cancel_all();
                } else {
                    scheduler.cancel_pending();
                }
                assert_eq!(scheduler.task_count(), 2);
                scheduler.wait_idle().await;
                assert!(scheduler.state.pending.borrow().is_empty());
                assert!(scheduler.state.deadlines.borrow().is_empty());
            });
            assert!(!outcome.deadlocked);
            assert_eq!(fired.get(), 3, "cancel_all={cancel_all}");
            assert_eq!(clock.now_ns(), 40);
        }
    }

    #[test]
    fn cancel_all_then_immediate_registration_reuses_live_driver() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let fired = Rc::new(RefCell::new(Vec::new()));
        let observed = fired.clone();
        let outcome = drive_sim(clock.clone(), move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let old = observed.clone();
            scheduler.schedule_at_ns(
                100,
                Box::pin(async move {
                    old.borrow_mut().push("old");
                }),
            );
            scheduler.cancel_all();
            scheduler.schedule_at_ns(
                20,
                Box::pin(async move {
                    observed.borrow_mut().push("new");
                }),
            );
            scheduler.wait_idle().await;
            assert!(scheduler.state.pending.borrow().is_empty());
        });
        assert!(!outcome.deadlocked);
        assert_eq!(*fired.borrow(), vec!["new"]);
        assert_eq!(clock.now_ns(), 20);
    }

    #[test]
    fn activated_timer_keeps_group_cap_and_cancellation_custody() {
        for cancel in [false, true] {
            let clock = Rc::new(SimClock::new());
            let body_clock = clock.clone();
            let fired = Rc::new(RefCell::new(Vec::new()));
            let observed = fired.clone();
            let outcome = drive_sim(clock.clone(), move |_| async move {
                let scheduler = ClockTaskScheduler::new(body_clock.clone());
                for (label, target) in [("due", 0), ("later", 100)] {
                    let fired = observed.clone();
                    let task_clock = body_clock.clone();
                    scheduler.schedule_grouped_at_ns(
                        target,
                        &["root".into()],
                        Box::pin(async move {
                            fired.borrow_mut().push((label, task_clock.now_ns()));
                        }),
                    );
                }
                // This ready task follows the driver but precedes its delayed
                // callbacks, exposing the activated-before-entry boundary.
                let inspect = scheduler.clone();
                scheduler.execute_async(Box::pin(async move {
                    assert!(inspect.state.pending.borrow()[&0].activation.is_none());
                    assert_eq!(inspect.cap_pending_delay_for_group("root", 0), 0);
                    assert_eq!(inspect.state.deadlines.borrow().len(), 1);
                    if cancel {
                        inspect.cancel_pending();
                    }
                }));
                scheduler.wait_idle().await;
                assert!(scheduler.state.pending.borrow().is_empty());
                assert!(scheduler.state.groups.borrow().is_empty());
            });
            assert!(!outcome.deadlocked);
            if cancel {
                assert!(fired.borrow().is_empty());
                assert_eq!(clock.now_ns(), 0);
            } else {
                assert_eq!(*fired.borrow(), vec![("due", 0), ("later", 100)]);
            }
        }
    }

    #[test]
    fn delayed_user_future_drops_once_across_scheduler_terminal_paths() {
        #[derive(Clone, Copy, Debug)]
        enum Finish {
            AbortBeforePoll,
            Elapsed,
            Retargeted,
            CancelPending,
            CancelRunning,
            Panicked,
        }
        struct DropProbe(Rc<Cell<usize>>);
        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }
        for finish in [
            Finish::AbortBeforePoll,
            Finish::Elapsed,
            Finish::Retargeted,
            Finish::CancelPending,
            Finish::CancelRunning,
            Finish::Panicked,
        ] {
            let clock = Rc::new(SimClock::new());
            let body_clock = clock.clone();
            let drops = Rc::new(Cell::new(0));
            let probe = DropProbe(drops.clone());
            let entered = Rc::new(Cell::new(false));
            let task_entered = entered.clone();
            let outcome = drive_sim(clock.clone(), move |_| async move {
                let scheduler = ClockTaskScheduler::new(body_clock);
                let task: LocalTask = Box::pin(async move {
                    let _probe = probe;
                    task_entered.set(true);
                    match finish {
                        Finish::CancelRunning => std::future::pending::<()>().await,
                        Finish::Panicked => panic!("deliberate delayed user task panic"),
                        _ => {}
                    }
                });
                if matches!(finish, Finish::AbortBeforePoll) {
                    scheduler.schedule_observer_at_ns(100, task).abort();
                } else {
                    let target = if matches!(finish, Finish::CancelRunning) {
                        0
                    } else {
                        100
                    };
                    scheduler.schedule_grouped_at_ns(target, &["root".into()], task);
                    match finish {
                        Finish::Retargeted => {
                            assert_eq!(scheduler.cap_pending_delay_for_group("root", 40), 60)
                        }
                        Finish::CancelPending => scheduler.cancel_pending(),
                        Finish::CancelRunning => {
                            for _ in 0..8 {
                                tokio::task::yield_now().await;
                            }
                            assert_eq!(scheduler.task_count(), 1);
                            scheduler.cancel_all();
                        }
                        _ => {}
                    }
                }
                scheduler.wait_idle().await;
                // Observer aborts do not enroll in wait_idle; poll their drop too.
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                assert_eq!(scheduler.task_count(), 0, "{finish:?}");
                assert!(scheduler.state.pending.borrow().is_empty(), "{finish:?}");
                assert!(scheduler.state.groups.borrow().is_empty(), "{finish:?}");
            });
            assert!(!outcome.deadlocked, "{finish:?}");
            assert_eq!(drops.get(), 1, "{finish:?}");
            assert_eq!(
                entered.get(),
                !matches!(finish, Finish::AbortBeforePoll | Finish::CancelPending),
                "{finish:?}"
            );
            let expected_ns = match finish {
                Finish::Elapsed | Finish::Panicked => 100,
                Finish::Retargeted => 40,
                _ => 0,
            };
            assert_eq!(clock.now_ns(), expected_ns, "{finish:?}");
        }
    }

    #[test]
    fn observer_abort_after_activation_prevents_callback_entry() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let fired = Rc::new(Cell::new(false));
        let observed = fired.clone();
        let outcome = drive_sim(clock.clone(), move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let handle = scheduler.schedule_observer_at_ns(
                0,
                Box::pin(async move {
                    observed.set(true);
                }),
            );
            scheduler.schedule_at_ns(100, Box::pin(async {}));
            let inspect = scheduler.clone();
            scheduler.execute_async(Box::pin(async move {
                assert!(inspect.state.pending.borrow()[&0].activation.is_none());
                handle.abort();
            }));
            scheduler.wait_idle().await;
            assert!(scheduler.state.pending.borrow().is_empty());
        });
        assert!(!outcome.deadlocked);
        assert!(!fired.get());
        assert_eq!(clock.now_ns(), 100);
    }

    #[test]
    fn observer_timers_do_not_hold_idle_and_share_cancellation_epochs() {
        let clock = Rc::new(SimClock::new());
        let clock_for_body = clock.clone();
        let fired = Rc::new(Cell::new(0));
        let observed = fired.clone();
        let outcome = drive_sim(clock, move |_handle| async move {
            let scheduler = ClockTaskScheduler::new(clock_for_body.clone());
            for cancel_all in [false, true] {
                let deadline = clock_for_body.now_ns() + 100;
                let fired = observed.clone();
                scheduler.schedule_observer_at_ns(
                    deadline,
                    Box::pin(async move {
                        fired.set(fired.get() + 1);
                    }),
                );
                assert_eq!(scheduler.task_count(), 0);
                scheduler.wait_idle().await;
                assert!(clock_for_body.now_ns() < deadline);
                if cancel_all {
                    scheduler.cancel_all();
                } else {
                    scheduler.cancel_pending();
                }
                clock_for_body.clone().sleep(200).await;
                assert_eq!(observed.get(), 0);
            }
            assert!(scheduler.state.pending.borrow().is_empty());
        });
        assert!(!outcome.deadlocked);
        assert_eq!(fired.get(), 0);
    }

    #[test]
    fn aborted_observers_retire_pending_sleeps_without_cancelling_other_work() {
        let clock = Rc::new(SimClock::new());
        let clock_for_body = clock.clone();
        let stale = Rc::new(Cell::new(0));
        let stale_for_body = stale.clone();
        let live = Rc::new(Cell::new(None));
        let live_for_body = live.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(clock_for_body.clone());
            for poll_first in [false, true] {
                let handles = (0..6_000)
                    .map(|_| {
                        let stale = stale_for_body.clone();
                        scheduler.schedule_observer_at_ns(
                            300_000_000_000,
                            Box::pin(async move { stale.set(stale.get() + 1) }),
                        )
                    })
                    .collect::<Vec<_>>();
                if poll_first {
                    tokio::task::yield_now().await;
                }
                for handle in handles {
                    handle.abort();
                }
                // Drain ready cancellation work without advancing simulated time.
                for _ in 0..200 {
                    tokio::task::yield_now().await;
                }
                assert!(scheduler.state.pending.borrow().is_empty());
                assert_eq!(scheduler.task_count(), 0);
                assert_eq!(clock_for_body.now_ns(), 0);
            }
            let clock_for_live = clock_for_body.clone();
            scheduler.schedule_observer_at_ns(
                300_000_000_000,
                Box::pin(async move { live_for_body.set(Some(clock_for_live.now_ns())) }),
            );
            scheduler.schedule_at_ns(360_000_000_000, Box::pin(async {}));
            scheduler.wait_idle().await;
            assert!(scheduler.state.pending.borrow().is_empty());
        });
        assert!(!outcome.deadlocked);
        assert_eq!(stale.get(), 0);
        assert_eq!(live.get(), Some(300_000_000_000));
    }

    #[test]
    fn observer_timer_fires_while_measured_work_is_pending() {
        let clock = Rc::new(SimClock::new());
        let clock_for_body = clock.clone();
        let fired = Rc::new(Cell::new(false));
        let observed = fired.clone();
        let outcome = drive_sim(clock, move |_handle| async move {
            let scheduler = ClockTaskScheduler::new(clock_for_body.clone());
            scheduler.schedule_observer_at_ns(
                100,
                Box::pin(async move {
                    observed.set(true);
                }),
            );
            scheduler.schedule_at_ns(200, Box::pin(async {}));
            assert_eq!(scheduler.task_count(), 1);
            scheduler.wait_idle().await;
            assert_eq!(clock_for_body.now_ns(), 200);
        });
        assert!(!outcome.deadlocked);
        assert!(fired.get());
    }

    #[test]
    fn absolute_relative_and_immediate_tasks_share_the_clock() {
        let clock = Rc::new(SimClock::new());
        let log = Rc::new(RefCell::new(Vec::new()));
        let observed = log.clone();
        let clock_for_body = clock.clone();

        let outcome = drive_sim(clock.clone(), move |_handle| async move {
            let clock_dyn: Rc<dyn Clock> = clock_for_body.clone();
            let scheduler = ClockTaskScheduler::new(clock_dyn);

            let log_now = observed.clone();
            scheduler.execute_async(Box::pin(async move {
                log_now.borrow_mut().push(("now", 0));
            }));

            let log_abs = observed.clone();
            let c_abs = clock_for_body.clone();
            scheduler.schedule_at_ns(
                200,
                Box::pin(async move {
                    log_abs.borrow_mut().push(("absolute", c_abs.now_ns()));
                }),
            );

            let log_rel = observed.clone();
            let c_rel = clock_for_body.clone();
            scheduler.schedule_later(
                100,
                Box::pin(async move {
                    log_rel.borrow_mut().push(("relative", c_rel.now_ns()));
                }),
            );
            scheduler.wait_idle().await;
        });

        assert!(!outcome.deadlocked);
        assert_eq!(
            *log.borrow(),
            vec![("now", 0), ("relative", 100), ("absolute", 200)]
        );
    }

    #[test]
    fn cancelling_pending_does_not_cancel_running_work() {
        let clock = Rc::new(SimClock::new());
        let log = Rc::new(RefCell::new(Vec::new()));
        let observed = log.clone();
        let clock_for_body = clock.clone();

        drive_sim(clock.clone(), move |_handle| async move {
            let scheduler = ClockTaskScheduler::new(clock_for_body.clone());
            let running_log = observed.clone();
            scheduler.execute_async(Box::pin(async move {
                running_log.borrow_mut().push("running");
            }));
            let pending_log = observed.clone();
            scheduler.schedule_at_ns(
                100,
                Box::pin(async move {
                    pending_log.borrow_mut().push("pending");
                }),
            );
            scheduler.cancel_pending();
            scheduler.wait_idle().await;
        });

        assert_eq!(*log.borrow(), vec!["running"]);
        assert_eq!(
            clock.now_ns(),
            0,
            "cancelled timer must not advance SimClock"
        );
    }

    #[test]
    fn cancelling_all_drops_running_work_without_advancing_virtual_time() {
        let clock = Rc::new(SimClock::new());
        let log = Rc::new(RefCell::new(Vec::new()));
        let observed = log.clone();
        let clock_for_body = clock.clone();

        drive_sim(clock.clone(), move |_handle| async move {
            let scheduler = ClockTaskScheduler::new(clock_for_body.clone());
            let running_log = observed.clone();
            let task_clock = clock_for_body.clone();
            scheduler.execute_async(Box::pin(async move {
                running_log.borrow_mut().push("started");
                task_clock.sleep(100).await;
                running_log.borrow_mut().push("finished");
            }));
            tokio::task::yield_now().await;
            scheduler.cancel_all();
            scheduler.wait_idle().await;
        });

        assert_eq!(*log.borrow(), vec!["started"]);
        assert_eq!(clock.now_ns(), 0);
    }

    #[test]
    fn cap_pending_delay_for_group_advances_only_the_matching_group() {
        let clock = Rc::new(SimClock::new());
        let log = Rc::new(RefCell::new(Vec::new()));
        let observed = log.clone();
        let clock_for_body = clock.clone();

        let outcome = drive_sim(clock.clone(), move |_handle| async move {
            let scheduler = ClockTaskScheduler::new(clock_for_body.clone());
            let mark = |label: &'static str, log: Rc<RefCell<Vec<&'static str>>>| {
                Box::pin(async move { log.borrow_mut().push(label) }) as LocalTask
            };
            scheduler.schedule_grouped_at_ns(
                10_000_000_000,
                &["root-a".to_string()],
                mark("a", observed.clone()),
            );
            scheduler.schedule_grouped_at_ns(
                20_000_000_000,
                &["root-b".to_string()],
                mark("b", observed.clone()),
            );

            let shifted = scheduler.cap_pending_delay_for_group("root-a", 0);
            assert_eq!(shifted, 10_000_000_000);

            scheduler.wait_idle().await;
        });

        assert!(!outcome.deadlocked);
        assert_eq!(*log.borrow(), vec!["a", "b"]);
    }

    #[test]
    fn cap_pending_delay_for_group_advances_a_shared_timer_once() {
        let clock = Rc::new(SimClock::new());
        let fired_at = Rc::new(RefCell::new(None));
        let observed = fired_at.clone();
        let clock_for_body = clock.clone();
        let clock_for_task = clock.clone();

        let outcome = drive_sim(clock.clone(), move |_handle| async move {
            let scheduler = ClockTaskScheduler::new(clock_for_body);
            scheduler.schedule_grouped_at_ns(
                10_000_000_000,
                &["root-a".to_string(), "system".to_string()],
                Box::pin(async move {
                    observed.replace(Some(clock_for_task.now_ns()));
                }),
            );
            tokio::task::yield_now().await;
            assert_eq!(
                scheduler.cap_pending_delay_for_group("system", 0),
                10_000_000_000
            );
            scheduler.wait_idle().await;
        });

        assert!(!outcome.deadlocked);
        assert_eq!(*fired_at.borrow(), Some(0));
    }

    #[test]
    fn deadline_index_tracks_overlapping_group_shifts() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let outcome = drive_sim(clock, move |_handle| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            for (root, target) in [("a", 100), ("a", 150), ("b", 200)] {
                scheduler.schedule_grouped_at_ns(
                    target,
                    &[root.to_owned(), "system".to_owned(), root.to_owned()],
                    Box::pin(async {}),
                );
            }
            assert_eq!(scheduler.cap_pending_delay_for_group("a", 50), 50);
            assert_eq!(scheduler.cap_pending_delay_for_group("system", 25), 25);
            assert_eq!(scheduler.cap_pending_delay_for_group("b", 10), 165);
            let mut expected: BTreeMap<String, BTreeSet<(i64, u64)>> = BTreeMap::new();
            for (id, timer) in scheduler.state.pending.borrow().iter() {
                for group in timer.group_ids.as_deref().unwrap_or(&[]).iter() {
                    expected
                        .entry(group.clone())
                        .or_default()
                        .insert((timer.target_ns, *id));
                }
            }
            assert_eq!(*scheduler.state.groups.borrow(), expected);
            scheduler.wait_idle().await;
            assert!(scheduler.state.groups.borrow().is_empty());
        });
        assert!(!outcome.deadlocked);
    }

    #[test]
    fn grouped_membership_drains_and_cancels_without_stale_ids() {
        for cancel in [false, true] {
            let clock = Rc::new(SimClock::new());
            let body_clock = clock.clone();
            let outcome = drive_sim(clock, move |_handle| async move {
                let scheduler = ClockTaskScheduler::new(body_clock);
                for _ in 0..2 {
                    scheduler.schedule_grouped_at_ns(
                        100,
                        &["root".to_owned(), "root".to_owned(), "system".to_owned()],
                        Box::pin(async {}),
                    );
                }
                assert_eq!(scheduler.state.groups.borrow()["root"].len(), 2);
                if cancel {
                    scheduler.cancel_pending();
                }
                scheduler.wait_idle().await;
                assert!(scheduler.state.pending.borrow().is_empty());
                assert!(scheduler.state.groups.borrow().is_empty());
                assert_eq!(scheduler.cap_pending_delay_for_group("root", 0), 0);
            });
            assert!(!outcome.deadlocked);
        }
    }

    #[test]
    fn consecutive_group_caps_keep_relative_deadlines_and_cancellation() {
        for cancel in [false, true] {
            let clock = Rc::new(SimClock::new());
            let clock_for_body = clock.clone();
            let fired = Rc::new(RefCell::new(Vec::new()));
            let observed = fired.clone();
            let outcome = drive_sim(clock.clone(), move |_handle| async move {
                let scheduler = ClockTaskScheduler::new(clock_for_body.clone());
                for (group, target) in [("selected", 50), ("selected", 70), ("other", 100)] {
                    let fired = observed.clone();
                    let task_clock = clock_for_body.clone();
                    scheduler.schedule_grouped_at_ns(
                        target,
                        &[group.to_owned(), "system".to_owned()],
                        Box::pin(async move { fired.borrow_mut().push(task_clock.now_ns()) }),
                    );
                }
                tokio::task::yield_now().await;
                tokio::task::yield_now().await;
                assert_eq!(scheduler.cap_pending_delay_for_group("selected", 20), 30);
                assert_eq!(scheduler.cap_pending_delay_for_group("selected", 10), 10);
                if cancel {
                    scheduler.cancel_pending();
                }
                scheduler.wait_idle().await;
            });
            assert!(!outcome.deadlocked);
            if cancel {
                assert!(fired.borrow().is_empty());
                assert_eq!(clock.now_ns(), 0);
            } else {
                assert_eq!(*fired.borrow(), vec![10, 30, 100]);
            }
        }
    }

    #[test]
    fn group_cap_does_not_rearm_unrelated_timers_at_c6000() {
        const TIMERS: usize = 6_000;

        struct CountingClock {
            inner: Rc<SimClock>,
            sleeps: Cell<usize>,
            parked: Notify,
        }

        impl Clock for CountingClock {
            fn now_ns(&self) -> i64 {
                self.inner.now_ns()
            }

            fn sleep(self: Rc<Self>, duration_ns: i64) -> LocalTask {
                let sleeps = self.sleeps.get() + 1;
                self.sleeps.set(sleeps);
                if sleeps == 1 {
                    self.parked.notify_one();
                }
                self.inner.clone().sleep(duration_ns)
            }

            fn drive(
                self: std::rc::Rc<Self>,
                body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
            ) -> aiperf_core::clock::RunOutcome {
                aiperf_core::clock::drive_local(body)
            }
        }

        let clock = Rc::new(SimClock::new());
        let counting = Rc::new(CountingClock {
            inner: clock.clone(),
            sleeps: Cell::new(0),
            parked: Notify::new(),
        });
        let clock_for_body = clock.clone();
        let outcome = drive_sim(clock, move |_handle| async move {
            let scheduler = ClockTaskScheduler::new(counting.clone());
            let fired = Rc::new(Notify::new());
            let selected_fired = fired.clone();
            scheduler.schedule_grouped_at_ns(
                1_000_000_000,
                &["selected".to_owned(), "system".to_owned()],
                Box::pin(async move { selected_fired.notify_one() }),
            );
            for _ in 1..TIMERS {
                scheduler.schedule_grouped_at_ns(
                    2_000_000_000,
                    &["unrelated".to_owned(), "system".to_owned()],
                    Box::pin(async {}),
                );
            }

            counting.parked.notified().await;
            assert_eq!(counting.sleeps.get(), 1);
            assert_eq!(clock_for_body.now_ns(), 0);
            assert_eq!(
                scheduler.cap_pending_delay_for_group("unrelated", 1_500_000_000),
                500_000_000
            );
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert_eq!(
                counting.sleeps.get(),
                1,
                "unchanged nearest deadline reuses its sleep"
            );
            assert_eq!(
                scheduler.cap_pending_delay_for_group("selected", 0),
                1_000_000_000
            );
            fired.notified().await;
            tokio::task::yield_now().await;
            assert_eq!(clock_for_body.now_ns(), 0);
            assert_eq!(
                counting.sleeps.get(),
                2,
                "retargeting the nearest group arms only the new nearest wait"
            );
            scheduler.wait_idle().await;
            assert_eq!(clock_for_body.now_ns(), 1_500_000_000);
        });
        assert!(!outcome.deadlocked);
    }

    #[test]
    fn group_cap_preserves_unrelated_deadlines() {
        let clock = Rc::new(SimClock::new());
        let fired_at: Rc<RefCell<Vec<(&'static str, i64)>>> = Rc::new(RefCell::new(Vec::new()));
        let log = fired_at.clone();
        let clock_for_body = clock.clone();
        let clock_for_task = clock.clone();

        let outcome = drive_sim(clock.clone(), move |_handle| async move {
            let scheduler = ClockTaskScheduler::new(clock_for_body.clone());
            // "root-b" fires at 20s; "root-a" is capped to 0 (now).
            let log_a = log.clone();
            let clk_a = clock_for_task.clone();
            scheduler.schedule_grouped_at_ns(
                10_000_000_000,
                &["root-a".to_string()],
                Box::pin(async move { log_a.borrow_mut().push(("a", clk_a.now_ns())) }),
            );
            let log_b = log.clone();
            let clk_b = clock_for_task.clone();
            scheduler.schedule_grouped_at_ns(
                20_000_000_000,
                &["root-b".to_string()],
                Box::pin(async move { log_b.borrow_mut().push(("b", clk_b.now_ns())) }),
            );

            // Give both tasks a chance to park in their wait loops before we cap.
            tokio::task::yield_now().await;
            tokio::task::yield_now().await;

            let shifted = scheduler.cap_pending_delay_for_group("root-a", 0);
            assert_eq!(shifted, 10_000_000_000, "root-a shifted by 10s");

            scheduler.wait_idle().await;
        });

        assert!(!outcome.deadlocked);
        let events = fired_at.borrow();
        assert_eq!(events.len(), 2);
        let (label_a, time_a) = events[0];
        let (label_b, time_b) = events[1];
        assert_eq!(label_a, "a", "root-a fires first");
        assert_eq!(label_b, "b", "root-b fires second");
        // root-a was capped to now (0ns), root-b must fire at its original 20s target.
        assert_eq!(time_a, 0, "root-a fires at t=0 after cap");
        assert_eq!(
            time_b, 20_000_000_000,
            "root-b must retain its deadline after another group's cap; expected t=20s, got t={time_b}"
        );
    }

    #[test]
    fn delayed_timer_counts_once_from_registration_through_completion() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let entered = Rc::new(Notify::new());
            let entry = entered.clone();
            let release = Rc::new(Notify::new());
            let gate = release.clone();
            scheduler.schedule_at_ns(
                10,
                Box::pin(async move {
                    entry.notify_one();
                    gate.notified().await;
                }),
            );
            assert_eq!(
                scheduler.task_count(),
                1,
                "registration enrols exactly one drain unit"
            );
            entered.notified().await;
            assert_eq!(
                scheduler.task_count(),
                1,
                "activation reuses the registration's enrolment instead of adding one"
            );
            release.notify_one();
            scheduler.wait_idle().await;
            assert_eq!(scheduler.task_count(), 0);
        });
        assert!(!outcome.deadlocked);
    }

    #[test]
    fn consecutive_caps_of_different_groups_do_not_share_snapshot_ids() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let clock_for_task = clock.clone();
        let fired = Rc::new(RefCell::new(Vec::new()));
        let observed = fired.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            for (group, target) in [("a", 100), ("a", 200), ("b", 300)] {
                let fired = observed.clone();
                let task_clock = clock_for_task.clone();
                scheduler.schedule_grouped_at_ns(
                    target,
                    &[group.to_owned()],
                    Box::pin(async move { fired.borrow_mut().push(task_clock.now_ns()) }),
                );
            }
            // The cap snapshots one group's members into a reused scratch
            // buffer. A second pass over the same group must resnapshot it (no
            // stale ids, no double shift), and an unrelated group keeps its own
            // deadline.
            assert_eq!(scheduler.cap_pending_delay_for_group("a", 50), 50);
            assert_eq!(scheduler.cap_pending_delay_for_group("a", 50), 0);
            assert_eq!(scheduler.cap_pending_delay_for_group("b", 250), 50);
            scheduler.wait_idle().await;
        });
        assert!(!outcome.deadlocked);
        assert_eq!(*fired.borrow(), vec![50, 150, 250]);
    }

    #[test]
    fn drain_observer_runs_after_group_exclusion_and_before_group_observer() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let observed = Rc::new(RefCell::new(Vec::new()));
        let events = observed.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let drain_scheduler = scheduler.clone();
            let drain_events = events.clone();
            scheduler.set_drain_observer(Some(Rc::new(move || {
                drain_events.borrow_mut().push((
                    "drain",
                    drain_scheduler.state.running.get(),
                    drain_scheduler.running_count_for_group("root"),
                ));
            })));
            let group_scheduler = scheduler.clone();
            scheduler.set_group_task_observer(Some(Rc::new(move |_| {
                events.borrow_mut().push((
                    "group",
                    group_scheduler.state.running.get(),
                    group_scheduler.running_count_for_group("root"),
                ));
            })));
            scheduler.schedule_grouped_at_ns(0, &["root".to_owned()], Box::pin(async {}));
            scheduler.wait_idle().await;
        });
        assert!(!outcome.deadlocked);
        assert_eq!(
            observed.borrow().as_slice(),
            &[("drain", 0, 0), ("group", 0, 0)]
        );
    }

    #[test]
    fn running_group_count_covers_activation_and_excludes_finished_tasks() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let observed = Rc::new(RefCell::new(Vec::new()));
        let seen = observed.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let observer_state = scheduler.clone();
            scheduler.set_group_task_observer(Some(Rc::new(move |group_id| {
                seen.borrow_mut().push((
                    group_id.to_owned(),
                    observer_state.running_count_for_group(group_id),
                ));
            })));
            scheduler.schedule_grouped_at_ns(
                0,
                &["root-a".to_owned(), "root-a".to_owned()],
                Box::pin(async {}),
            );
            scheduler.schedule_grouped_at_ns(0, &["root-b".to_owned()], Box::pin(async {}));
            let inspect = scheduler.clone();
            scheduler.execute_async(Box::pin(async move {
                // This control runs after timer activation but before either
                // delayed user future's first poll.
                assert_eq!(inspect.running_count_for_group("root-a"), 1);
                assert_eq!(inspect.running_count_for_group("root-b"), 1);
                assert_eq!(inspect.running_count_for_group("ungrouped"), 0);
            }));
            scheduler.wait_idle().await;
            assert_eq!(scheduler.running_count_for_group("root-a"), 0);
            assert_eq!(scheduler.running_count_for_group("root-b"), 0);
        });
        assert!(!outcome.deadlocked);
        assert_eq!(observed.borrow().len(), 2);
        assert!(observed.borrow().contains(&("root-a".to_owned(), 0)));
        assert!(observed.borrow().contains(&("root-b".to_owned(), 0)));
    }

    #[test]
    fn running_group_count_includes_started_unfinished_task() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let entered = Rc::new(Notify::new());
            let entered_task = entered.clone();
            let release = Rc::new(Notify::new());
            let release_task = release.clone();
            scheduler.schedule_grouped_at_ns(
                0,
                &["root-a".to_owned()],
                Box::pin(async move {
                    entered_task.notify_one();
                    release_task.notified().await;
                }),
            );
            scheduler.execute_async(Box::pin(async {}));
            entered.notified().await;
            assert_eq!(scheduler.running_count_for_group("root-a"), 1);
            assert_eq!(scheduler.running_count_for_group("root-b"), 0);
            release.notify_one();
            scheduler.wait_idle().await;
            assert_eq!(scheduler.running_count_for_group("root-a"), 0);
        });
        assert!(!outcome.deadlocked);
    }

    #[test]
    fn cancelled_activation_clears_running_group_without_observer_callback() {
        for cancel_all in [false, true] {
            let clock = Rc::new(SimClock::new());
            let body_clock = clock.clone();
            let observed = Rc::new(Cell::new(0));
            let seen = observed.clone();
            let outcome = drive_sim(clock, move |_| async move {
                let scheduler = ClockTaskScheduler::new(body_clock);
                scheduler.set_group_task_observer(Some(Rc::new(move |_| {
                    seen.set(seen.get() + 1);
                })));
                scheduler.schedule_grouped_at_ns(
                    0,
                    &["root".to_owned()],
                    Box::pin(async {
                        panic!("cancelled activation must not enter its user future");
                    }),
                );
                let inspect = scheduler.clone();
                scheduler.execute_async(Box::pin(async move {
                    assert_eq!(inspect.running_count_for_group("root"), 1);
                    if cancel_all {
                        inspect.cancel_all();
                        assert_eq!(
                            inspect.running_count_for_group("root"),
                            0,
                            "abort clears ownership before cancelled tasks unwind"
                        );
                    } else {
                        inspect.cancel_pending();
                    }
                }));
                scheduler.wait_idle().await;
                assert_eq!(scheduler.running_count_for_group("root"), 0);
            });
            assert!(!outcome.deadlocked, "cancel_all={cancel_all}");
            assert_eq!(observed.get(), 0, "cancel_all={cancel_all}");
        }
    }

    #[test]
    fn cancel_all_started_group_clears_immediately_without_completion_callback() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let observed = Rc::new(Cell::new(0));
        let seen = observed.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            scheduler.set_group_task_observer(Some(Rc::new(move |_| {
                seen.set(seen.get() + 1);
            })));
            let entered = Rc::new(Notify::new());
            let entered_task = entered.clone();
            scheduler.schedule_grouped_at_ns(
                0,
                &["root".to_owned()],
                Box::pin(async move {
                    entered_task.notify_one();
                    std::future::pending::<()>().await;
                }),
            );
            entered.notified().await;
            assert_eq!(scheduler.running_count_for_group("root"), 1);
            scheduler.cancel_all();
            assert_eq!(scheduler.running_count_for_group("root"), 0);
            scheduler.wait_idle().await;
            assert_eq!(scheduler.running_count_for_group("root"), 0);
        });
        assert!(!outcome.deadlocked);
        assert_eq!(observed.get(), 0);
    }

    #[test]
    fn old_abort_epoch_guard_cannot_decrement_replacement_group() {
        let scheduler = ClockTaskScheduler::new(Rc::new(SimClock::new()));
        let old = RunningGroupGuard::new(
            scheduler.state.clone(),
            Some(vec!["root".to_owned()].into()),
        )
        .expect("group guard");
        assert_eq!(scheduler.running_count_for_group("root"), 1);
        scheduler.cancel_all();
        assert_eq!(scheduler.running_count_for_group("root"), 0);
        let replacement = RunningGroupGuard::new(
            scheduler.state.clone(),
            Some(vec!["root".to_owned()].into()),
        )
        .expect("replacement group guard");
        assert_eq!(scheduler.running_count_for_group("root"), 1);
        drop(old);
        assert_eq!(scheduler.running_count_for_group("root"), 1);
        drop(replacement);
        assert_eq!(scheduler.running_count_for_group("root"), 0);
    }

    #[test]
    fn panicking_grouped_future_notifies_group_observer() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let observed = Rc::new(RefCell::new(Vec::new()));
        let seen = observed.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let observer_scheduler = scheduler.clone();
            scheduler.set_group_task_observer(Some(Rc::new(move |_| {
                seen.borrow_mut().push((
                    observer_scheduler.state.running.get(),
                    observer_scheduler.running_count_for_group("root"),
                ));
            })));
            scheduler.schedule_grouped_at_ns(
                0,
                &["root".to_owned()],
                Box::pin(async {
                    panic!("deliberate grouped future panic");
                }),
            );
            scheduler.wait_idle().await;
            assert_eq!(scheduler.running_count_for_group("root"), 0);
        });
        assert!(!outcome.deadlocked);
        assert_eq!(observed.borrow().as_slice(), &[(0, 0)]);
    }

    #[test]
    fn group_task_observer_reports_completed_grouped_timers_only() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let seen = Rc::new(RefCell::new(Vec::new()));
            let observed = seen.clone();
            scheduler.set_group_task_observer(Some(Rc::new(move |group| {
                observed.borrow_mut().push(group.to_owned());
            })));

            let started = Rc::new(Notify::new());
            let entered = started.clone();
            scheduler.schedule_grouped_at_ns(
                0,
                &["root-c".into()],
                Box::pin(async move {
                    entered.notify_one();
                    std::future::pending::<()>().await;
                }),
            );
            started.notified().await;
            scheduler.cancel_all();
            for _ in 0..3 {
                tokio::task::yield_now().await;
            }

            scheduler.schedule_grouped_at_ns(100, &["root-b".into()], Box::pin(async {}));
            scheduler.cancel_pending();
            scheduler.schedule_grouped_at_ns(
                0,
                &["root-a".into(), "root-a".into()],
                Box::pin(async {}),
            );
            scheduler.schedule_at_ns(0, Box::pin(async {}));
            let cancelling = scheduler.clone();
            scheduler.schedule_grouped_at_ns(
                0,
                &["root-d".into()],
                Box::pin(async move {
                    cancelling.cancel_pending();
                }),
            );
            scheduler.wait_idle().await;
            assert_eq!(*seen.borrow(), vec!["root-a", "root-d"]);
        });
        assert!(!outcome.deadlocked);
    }

    #[test]
    fn group_task_observer_reports_panicking_completed_task() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let seen = Rc::new(RefCell::new(Vec::new()));
            let observed = seen.clone();
            scheduler.set_group_task_observer(Some(Rc::new(move |group| {
                observed.borrow_mut().push(group.to_owned());
            })));
            scheduler.schedule_grouped_at_ns(
                0,
                &["root-panic".into()],
                Box::pin(async move { panic!("fixture grouped callback panic") }),
            );
            scheduler.wait_idle().await;
            assert_eq!(*seen.borrow(), vec!["root-panic"]);
        });
        assert!(!outcome.deadlocked);
    }

    #[test]
    fn group_task_observer_ignores_executor_dropped_pending_task() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let local = tokio::task::LocalSet::new();
        let seen = Rc::new(RefCell::new(Vec::new()));
        runtime.block_on(local.run_until(async {
            let scheduler = ClockTaskScheduler::new(Rc::new(SimClock::new()));
            let observed = seen.clone();
            scheduler.set_group_task_observer(Some(Rc::new(move |group| {
                observed.borrow_mut().push(group.to_owned());
            })));
            let entered = Rc::new(Notify::new());
            let started = entered.clone();
            scheduler.schedule_grouped_at_ns(
                0,
                &["root-drop".into()],
                Box::pin(async move {
                    started.notify_one();
                    std::future::pending::<()>().await;
                }),
            );
            entered.notified().await;
        }));
        drop(local);
        assert!(seen.borrow().is_empty());
    }

    #[test]
    fn pending_count_for_group_excludes_running_and_other_groups() {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let started = Rc::new(Notify::new());
            let entered = started.clone();
            let release = Rc::new(Notify::new());
            let released = release.clone();
            scheduler.schedule_grouped_at_ns(
                0,
                &["root-a".into()],
                Box::pin(async move {
                    entered.notify_one();
                    released.notified().await;
                }),
            );
            scheduler.schedule_grouped_at_ns(5_000_000_000, &["root-a".into()], Box::pin(async {}));
            scheduler.schedule_grouped_at_ns(5_000_000_000, &["root-b".into()], Box::pin(async {}));
            assert_eq!(scheduler.pending_count_for_group("root-a"), 2);
            started.notified().await;
            assert_eq!(scheduler.pending_count_for_group("root-a"), 1);
            assert_eq!(scheduler.pending_count_for_group("root-b"), 1);
            assert_eq!(scheduler.pending_count_for_group("missing"), 0);
            release.notify_one();
            scheduler.wait_idle().await;
            assert_eq!(scheduler.pending_count_for_group("root-a"), 0);
        });
        assert!(!outcome.deadlocked);
    }

    #[test]
    fn panicking_task_releases_idle_accounting() {
        let clock = Rc::new(SimClock::new());
        let clock_for_body = clock.clone();

        let outcome = drive_sim(clock, move |_handle| async move {
            let scheduler = ClockTaskScheduler::new(clock_for_body);
            scheduler.execute_async(Box::pin(async move {
                panic!("fixture scheduler task panic");
            }));
            scheduler.wait_idle().await;
            assert_eq!(scheduler.task_count(), 0);
        });

        assert!(!outcome.deadlocked);
    }
}
