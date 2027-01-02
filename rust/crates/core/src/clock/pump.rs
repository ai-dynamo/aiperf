// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The minimal virtual-time idle pump.
//!
//! [`crate::clock::driver::drive_sim`] drives a whole dataflow trace and
//! hands the body a [`crate::clock::Handle`]. This is the same pump
//! without the executor: it drives one bare future to completion under a
//! [`SimClock`], which is what a transport's own tests need. Unlike `drive_sim`,
//! this bare-future test helper omits IO registration: transport tests supply
//! simulated events rather than real sockets. Neither pump turns an IO reactor.

use crate::clock::sim_clock::SimClock;

/// Drive `body` to completion under a virtual [`SimClock`] with an idle pump:
/// poll to quiescence, advance the clock to the next scheduled event, repeat.
///
/// Polling must reach quiescence before each clock advance so same-time wakes
/// run in deterministic registration order.
#[expect(
    clippy::expect_used,
    clippy::panic,
    reason = "runtime construction failure is unrecoverable for this virtual-time test harness; a simulated deadlock is a harness bug with no caller to report to"
)]
pub fn drive_sim_body<T>(
    clock: std::rc::Rc<SimClock>,
    body: impl std::future::Future<Output = T>,
) -> T {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::task::{Context, Poll, Wake, Waker};

    struct FlagWaker(Arc<AtomicBool>);
    impl Wake for FlagWaker {
        fn wake(self: Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current_thread runtime");
    let _guard = runtime.enter();
    let local = tokio::task::LocalSet::new();
    let future = local.run_until(body);
    let mut future = std::pin::pin!(future);
    let flag = Arc::new(AtomicBool::new(true));
    let waker = Waker::from(Arc::new(FlagWaker(flag.clone())));
    let mut context = Context::from_waker(&waker);

    loop {
        flag.store(false, Ordering::SeqCst);
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending if flag.load(Ordering::SeqCst) => continue,
            Poll::Pending => match clock.next_event_time() {
                Some(next) => clock.advance_to(next),
                None => panic!("deadlock: no simulated clock event"),
            },
        }
    }
}
