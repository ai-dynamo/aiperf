// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Virtual clock pump retaining the original physical pool-wake boundary.

/// Drive `body` on the virtual clock exactly as the core sim pump does, and
/// additionally let it wait for a wake from the tokenize pool.
///
/// Off-reactor token counts publish from a pool thread, so a sim body can go
/// quiescent while a count is still running. The core pump would call that a
/// deadlock; here the pump parks for the pool's wake instead. Clock order is
/// unchanged: virtual time still advances only when the body is quiescent and
/// a clock event is due, and a pool wake never advances it. A pending pool
/// count does not hold virtual time back, though: if the body is quiescent while
/// a count is still running and a clock event is scheduled, the pump advances to
/// that event (a timeout can fire before the count publishes). The pump parks
/// for the pool only when no clock event is scheduled. A test that needs time
/// frozen while a count runs must not have a pending timer. The park is bounded
/// only so a genuinely stuck test fails rather than hangs.
pub fn drive_sim_body_with_pool_wakes<T>(
    clock: std::rc::Rc<aiperf_core::clock::SimClock>,
    body: impl std::future::Future<Output = T>,
) -> T {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::task::{Context, Poll, Wake, Waker};
    use std::time::{Duration, Instant};

    const POOL_WAKE_TIMEOUT: Duration = Duration::from_secs(30);

    struct FlagWaker {
        flag: Arc<AtomicBool>,
        pump: std::thread::Thread,
    }
    impl Wake for FlagWaker {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.flag.store(true, Ordering::SeqCst);
            self.pump.unpark();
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
    let waker = Waker::from(Arc::new(FlagWaker {
        flag: flag.clone(),
        pump: std::thread::current(),
    }));
    let mut context = Context::from_waker(&waker);

    loop {
        flag.store(false, Ordering::SeqCst);
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending if flag.load(Ordering::SeqCst) => continue,
            Poll::Pending => match clock.next_event_time() {
                Some(next) => clock.advance_to(next),
                None => {
                    let deadline = Instant::now() + POOL_WAKE_TIMEOUT;
                    while !flag.load(Ordering::SeqCst) {
                        let remaining = deadline.saturating_duration_since(Instant::now());
                        assert!(!remaining.is_zero(), "deadlock: no simulated clock event");
                        std::thread::park_timeout(remaining);
                    }
                }
            },
        }
    }
}
