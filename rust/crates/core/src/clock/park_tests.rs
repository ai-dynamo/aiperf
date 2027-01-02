// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The extracted poll loop parks without taking time authority.

use super::*;
use crate::clock::Clock;
use std::cell::Cell;
use std::pin::pin;
use std::rc::Rc;
use tokio::task::LocalSet;

#[test]
fn follower_poll_parks_without_advancing_and_resumes() {
    let clock = Rc::new(SimClock::new_at(-100));
    let task_clock = clock.clone();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let _guard = runtime.enter();
    let local = LocalSet::new();
    let body = async move {
        task_clock.sleep(10).await;
        7
    };
    let mut body = pin!(body);
    let mut progress = SimPollProgress::new(&clock);
    let fut = local.run_until(body.as_mut());
    assert!(
        poll_until_parked(&clock, &mut progress, pin!(fut))
            .unwrap()
            .is_pending()
    );
    assert_eq!(clock.now_ns(), -100);
    assert_eq!(clock.next_event_time(), Some(-90));
    clock.advance_to(-90);
    let fut = local.run_until(body.as_mut());
    assert_eq!(
        poll_until_parked(&clock, &mut progress, pin!(fut)).unwrap(),
        Poll::Ready(7)
    );
}

#[test]
fn follower_poll_keeps_the_driver_waker_across_parks() {
    let clock = SimClock::new();
    let mut progress = SimPollProgress::new(&clock);
    let mut saved = None::<Waker>;
    let mut polls = 0;
    let future = std::future::poll_fn(|cx| {
        polls += 1;
        match polls {
            1 => {
                saved = Some(cx.waker().clone());
                Poll::Pending
            }
            2 => {
                saved.as_ref().unwrap().wake_by_ref();
                Poll::Pending
            }
            _ => Poll::Ready(()),
        }
    });
    let mut future = pin!(future);
    assert!(
        poll_until_parked(&clock, &mut progress, future.as_mut())
            .unwrap()
            .is_pending()
    );
    assert!(
        poll_until_parked(&clock, &mut progress, future.as_mut())
            .unwrap()
            .is_ready()
    );
}

#[test]
fn follower_poll_retains_starvation_guard() {
    let clock = SimClock::new();
    let mut progress = SimPollProgress::new(&clock);
    let body = async {
        loop {
            tokio::task::yield_now().await;
        }
    };
    let error = poll_until_parked(&clock, &mut progress, pin!(body)).unwrap_err();
    assert_eq!(error, Starved { at_ns: 0 });
}

#[test]
fn follower_poll_accepts_a_long_zero_delay_chain_that_completes_work() {
    // More polls than the no-progress threshold, all at one instant, each
    // finishing a unit of work. This is healthy: the run advances, so the
    // burst must not be refused for its length.
    let clock = SimClock::new();
    let work = Rc::new(Cell::new(0_u64));
    let mut progress = SimPollProgress::with_work(&clock, work.clone());
    let mut remaining = MAX_NO_PROGRESS_STEPS + 1;
    let body = std::future::poll_fn::<u64, _>(|cx| {
        if remaining == 0 {
            return Poll::Ready(work.get());
        }
        remaining -= 1;
        work.set(work.get() + 1);
        cx.waker().wake_by_ref();
        Poll::Pending
    });
    assert_eq!(
        poll_until_parked(&clock, &mut progress, pin!(body)).unwrap(),
        Poll::Ready(u64::from(MAX_NO_PROGRESS_STEPS) + 1)
    );
    assert_eq!(clock.now_ns(), 0, "no timer matured during the chain");
}

#[test]
fn follower_poll_refuses_a_burst_whose_work_witness_never_advances() {
    // The witness exists but nothing ever finishes. A body that spins here is
    // genuinely stuck, so a long burst is still an error rather than a wait.
    let clock = SimClock::new();
    let work = Rc::new(Cell::new(0_u64));
    let mut progress = SimPollProgress::with_work(&clock, work);
    let body = std::future::poll_fn::<(), _>(|cx| {
        cx.waker().wake_by_ref();
        Poll::Pending
    });
    assert_eq!(
        poll_until_parked(&clock, &mut progress, pin!(body)),
        Err(Starved { at_ns: 0 })
    );
}
