// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Activated-work drain differs from pending and phase-drain accounting.

use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;

use super::*;

#[test]
fn drain_observer_waits_for_all_activated_peers() {
    for delayed in [false, true] {
        let clock = Rc::new(SimClock::new());
        let body_clock = clock.clone();
        let outcome = drive_sim(clock, move |_| async move {
            let scheduler = ClockTaskScheduler::new(body_clock);
            let completed = Rc::new(Cell::new(0));
            let observed = Rc::new(RefCell::new(Vec::new()));
            let completions = completed.clone();
            let drains = observed.clone();
            scheduler.set_drain_observer(Some(Rc::new(move || {
                drains.borrow_mut().push(completions.get());
            })));
            for _ in 0..2 {
                let completed = completed.clone();
                let task = Box::pin(async move { completed.set(completed.get() + 1) });
                if delayed {
                    scheduler.schedule_grouped_at_ns(10, &["peers".into()], task);
                } else {
                    scheduler.execute_async(task);
                }
            }
            assert_eq!(scheduler.state.running.get(), if delayed { 0 } else { 2 });
            scheduler.wait_idle().await;
            assert_eq!(observed.borrow().as_slice(), &[2]);
            assert_eq!(scheduler.state.running.get(), 0);
            assert_eq!(scheduler.task_count(), 0);
        });
        assert!(!outcome.deadlocked);
    }
}

#[test]
fn pending_observer_and_external_work_do_not_trigger_callback_drain() {
    let clock = Rc::new(SimClock::new());
    let body_clock = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let scheduler = ClockTaskScheduler::new(body_clock.clone());
        let drains = Rc::new(Cell::new(0));
        let observed = drains.clone();
        scheduler.set_drain_observer(Some(Rc::new(move || observed.set(observed.get() + 1))));
        let external = scheduler.begin_external_task();
        scheduler.schedule_at_ns(
            100,
            Box::pin(async { panic!("pending work must be canceled") }),
        );
        let fired = Rc::new(Cell::new(false));
        let seen = fired.clone();
        let observer =
            scheduler.schedule_observer_at_ns(5, Box::pin(async move { seen.set(true) }));
        body_clock.sleep(6).await;
        assert!(fired.get());
        assert!(observer.is_finished());
        assert_eq!(scheduler.state.running.get(), 0);
        assert_eq!(drains.get(), 0);
        drop(external);
        scheduler.cancel_pending();
        scheduler.wait_idle().await;
        assert_eq!(drains.get(), 0);
        assert_eq!(scheduler.task_count(), 0);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn drain_observer_replacement_and_reentrant_clear_are_safe() {
    let clock = Rc::new(SimClock::new());
    let body_clock = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let scheduler = ClockTaskScheduler::new(body_clock);
        let old_calls = Rc::new(Cell::new(0));
        let old = old_calls.clone();
        scheduler.set_drain_observer(Some(Rc::new(move || old.set(old.get() + 1))));
        scheduler.execute_async(Box::pin(async {}));
        let new_calls = Rc::new(Cell::new(0));
        let new = new_calls.clone();
        let clear = scheduler.clone();
        scheduler.set_drain_observer(Some(Rc::new(move || {
            new.set(new.get() + 1);
            clear.set_drain_observer(None);
        })));
        scheduler.wait_idle().await;
        assert_eq!(old_calls.get(), 0);
        assert_eq!(new_calls.get(), 1);
        scheduler.execute_async(Box::pin(async {}));
        scheduler.wait_idle().await;
        assert_eq!(new_calls.get(), 1);
        assert_eq!(scheduler.state.running.get(), 0);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn cancel_before_first_poll_balances_activation() {
    let clock = Rc::new(SimClock::new());
    let body_clock = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let scheduler = ClockTaskScheduler::new(body_clock);
        let drains = Rc::new(Cell::new(0));
        let observed = drains.clone();
        scheduler.set_drain_observer(Some(Rc::new(move || observed.set(observed.get() + 1))));
        scheduler.execute_async(Box::pin(async {
            panic!("old abort epoch must not execute")
        }));
        assert_eq!(scheduler.state.running.get(), 1);
        scheduler.cancel_all();
        scheduler.wait_idle().await;
        assert_eq!(scheduler.state.running.get(), 0);
        assert_eq!(scheduler.task_count(), 0);
        assert_eq!(drains.get(), 1);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn localset_drop_before_first_poll_balances_both_counts() {
    let clock = Rc::new(SimClock::new());
    let body_clock = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let scheduler = ClockTaskScheduler::new(body_clock);
        let drains = Rc::new(Cell::new(0));
        let observed = drains.clone();
        scheduler.set_drain_observer(Some(Rc::new(move || observed.set(observed.get() + 1))));
        let local = tokio::task::LocalSet::new();
        {
            let _entered = local.enter();
            scheduler.execute_async(Box::pin(async {
                panic!("unpolled future must be dropped")
            }));
        }
        assert_eq!(scheduler.state.running.get(), 1);
        assert_eq!(scheduler.task_count(), 1);
        drop(local);
        assert_eq!(scheduler.state.running.get(), 0);
        assert_eq!(drains.get(), 1);
        assert_eq!(scheduler.task_count(), 0);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn localset_drop_started_grouped_task_is_not_completion() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let local = tokio::task::LocalSet::new();
    let notifications = Rc::new(Cell::new(0));
    let observed = notifications.clone();
    let scheduler = runtime.block_on(local.run_until(async move {
        let scheduler = ClockTaskScheduler::new(Rc::new(SimClock::new()));
        scheduler.set_group_task_observer(Some(Rc::new(move |_| {
            observed.set(observed.get() + 1);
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
        scheduler
    }));
    assert_eq!(scheduler.running_count_for_group("root"), 1);
    drop(local);
    assert_eq!(scheduler.running_count_for_group("root"), 0);
    assert_eq!(notifications.get(), 0);
}

#[test]
fn panic_driven_localset_drop_is_not_grouped_task_failure() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let local = tokio::task::LocalSet::new();
    let notifications = Rc::new(Cell::new(0));
    let observed = notifications.clone();
    let scheduler = runtime.block_on(local.run_until(async move {
        let scheduler = ClockTaskScheduler::new(Rc::new(SimClock::new()));
        scheduler.set_group_task_observer(Some(Rc::new(move |_| {
            observed.set(observed.get() + 1);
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
        scheduler
    }));
    let owner_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // The owner drops its executor while unwinding. The pending grouped
        // future itself never returns or fails.
        let _local = local;
        panic!("deliberate owner panic");
    }));
    assert!(owner_panic.is_err());
    assert_eq!(scheduler.running_count_for_group("root"), 0);
    assert_eq!(notifications.get(), 0);
}
