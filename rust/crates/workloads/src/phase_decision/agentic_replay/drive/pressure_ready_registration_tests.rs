// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dispatch registration scope; cancellation here is component cleanup only.

use super::*;

fn registration_case(quota: Option<u32>, target_ns: i64, expected_timers: usize) {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let recorder = Rc::new(BarrierRecorder {
            clock: runtime_clock.clone(),
            pending: RefCell::new(std::collections::BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
        });
        let runtime = build_runtime(
            runtime_clock,
            recorder.clone(),
            crate::timing::Phase::Warmup,
        );
        let rows = vec![
            conversation("A", "A", None, &[0.0]),
            conversation("POOL", "POOL", None, &[0.0]),
        ];
        let driver = pressure_driver(&runtime, &rows, &["A"], quota);
        driver.schedule_member(0, 0, target_ns);
        let registered = {
            let book = driver.book().borrow();
            let lane = book.lanes[0].as_ref().unwrap();
            (lane.members[0].pending_dispatch, lane.armed_timers)
        };
        let counted = runtime.scheduler().task_count();
        // No execute future or runner is under test. Stop this component before
        // polling the registered work; this is not a global-abort witness.
        driver.complete_phase();
        runtime.scheduler().cancel_all();
        runtime.scheduler().wait_idle().await;
        driver.close_leases();
        assert_eq!(runtime.scheduler().task_count(), 0);
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(runtime.admission_state().requests_sent, 0);
        assert!(recorder.issued.borrow().is_empty());
        assert_eq!(runtime.session_retire_errors(), 0);
        assert!(!runtime.has_fatal_error());
        assert_eq!(registered, (true, expected_timers));
        assert_eq!(
            counted, 1,
            "both ready and timed work participate in wait_idle"
        );
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn elapsed_quota_dispatch_is_counted_ready_work_not_a_timer() {
    registration_case(Some(1), 0, 0);
}

#[test]
fn future_quota_dispatch_keeps_timer_custody() {
    registration_case(Some(1), 10 * MS, 1);
}

#[test]
fn duration_only_elapsed_dispatch_keeps_timer_custody() {
    registration_case(None, 0, 1);
}
