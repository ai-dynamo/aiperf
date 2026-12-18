// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-clock grouped-timer CPU experiment.

use aiperf_core::clock::Clock;
use aiperf_workloads::timing::scheduler::{ClockTaskScheduler, LocalTask, LocalTaskScheduler};
use std::{cell::Cell, future::poll_fn, rc::Rc};
use tokio::sync::Notify;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown experiment argument");
    }
    grouped_timer_cpu_smoke_at_c6000();
}

fn grouped_timer_cpu_smoke_at_c6000() {
    use aiperf_core::clock::RealClock;

    const TIMERS: usize = 6_000;

    struct ProbeClock {
        inner: Rc<RealClock>,
        sleeps: Cell<usize>,
        polls: Cell<usize>,
        parked: Notify,
    }

    impl Clock for ProbeClock {
        fn now_ns(&self) -> i64 {
            self.inner.now_ns()
        }

        fn sleep(self: Rc<Self>, duration_ns: i64) -> LocalTask {
            self.sleeps.set(self.sleeps.get() + 1);
            let mut sleep = self.inner.clone().sleep(duration_ns);
            Box::pin(poll_fn(move |context| {
                let polls = self.polls.get() + 1;
                self.polls.set(polls);
                if polls == 1 {
                    self.parked.notify_one();
                }
                sleep.as_mut().poll(context)
            }))
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    let clock = Rc::new(ProbeClock {
        inner: RealClock::new(),
        sleeps: Cell::new(0),
        polls: Cell::new(0),
        parked: Notify::new(),
    });
    let body_clock = clock.clone();
    let outcome = clock.drive(Box::pin(async move {
        let scheduler = ClockTaskScheduler::new(body_clock.clone());
        let fired = Rc::new(Cell::new(0));
        let groups: Vec<_> = (0..TIMERS).map(|id| format!("root-{id:05}")).collect();
        let target = body_clock.now_ns() + 600_000_000_000;
        for group in &groups {
            let fired = fired.clone();
            scheduler.schedule_grouped_at_ns(
                target,
                &[group.clone(), "system".to_owned()],
                Box::pin(async move { fired.set(fired.get() + 1) }),
            );
        }
        body_clock.parked.notified().await;
        assert_eq!(body_clock.sleeps.get(), 1);
        let start = std::time::Instant::now();
        for _ in 0..3 {
            for group in &groups {
                assert_eq!(scheduler.cap_pending_delay_for_group(group, i64::MAX / 2), 0);
            }
        }
        let noop_ns = start.elapsed().as_nanos();
        let start = std::time::Instant::now();
        for group in &groups {
            assert!(scheduler.cap_pending_delay_for_group(group, 0) > 0);
        }
        let shift_ns = start.elapsed().as_nanos();
        scheduler.wait_idle().await;
        assert_eq!(fired.get(), TIMERS);
        assert_eq!(scheduler.pending_timer_count_for_probe(), 0);
        assert_eq!(body_clock.sleeps.get(), 1);
        eprintln!(
            "{{\"timers\":{TIMERS},\"noop_caps\":{},\"noop_ns\":{noop_ns},\"shift_caps\":{TIMERS},\"shift_ns\":{shift_ns},\"sleeps\":{},\"sleep_polls\":{},\"fired\":{}}}",
            3 * TIMERS,
            body_clock.sleeps.get(),
            body_clock.polls.get(),
            fired.get(),
        );
    }));
    assert!(!outcome.deadlocked);
}
