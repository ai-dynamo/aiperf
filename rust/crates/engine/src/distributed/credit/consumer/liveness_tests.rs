// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The real adapter's producer outlives phase command consumption, not its run.

use super::super::transport::{CreditEventSource, LoopbackCreditTransport};
use super::*;
use aiperf_core::clock::SimClock;

#[tokio::test]
async fn run_liveness_preserves_nondispatchability_through_finalization_and_stops_on_drop() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock = Rc::new(SimClock::new());
            let (controller, mut workers) = LoopbackCreditTransport::pair(1);
            let (_, mut reports) = controller.split();
            let (commands, events) = workers.remove(0).split();
            let source = CreditLaneWorkSource::new(0, 1, clock.clone(), commands, events)
                .with_run_liveness(2_500_000_000);
            tokio::task::yield_now().await;
            clock.advance_to(2_500_000_000);
            tokio::task::yield_now().await;
            use futures::FutureExt;
            assert!(
                reports.recv().now_or_never().is_none(),
                "no pre-registration pulse"
            );
            source
                .report(WorkerCreditEvent::Connected { worker_slots: 1 })
                .await
                .unwrap();
            source
                .report(WorkerCreditEvent::Dispatchable(true))
                .await
                .unwrap();
            source
                .report(WorkerCreditEvent::Dispatchable(false))
                .await
                .unwrap();
            for _ in 0..3 {
                reports.recv().await.unwrap().unwrap();
            }
            // The actual phase consumer has withdrawn and no longer receives or
            // reports. A permitted 20s final scrape spans two 10s silence cutoffs.
            for step in 2..=10 {
                let at = step * 2_500_000_000;
                clock.advance_to(at);
                tokio::task::yield_now().await;
                let frame = reports
                    .recv()
                    .now_or_never()
                    .expect("run pulse ready")
                    .unwrap()
                    .unwrap();
                assert!(matches!(frame.event, WorkerGroupCreditEvent::Dispatchable {
                dispatchable: false, at: Tick(tick), ..
            } if tick == at as u64));
            }
            drop(source);
            tokio::task::yield_now().await;
            assert_eq!(
                clock.next_event_time(),
                None,
                "run drop cancels the owned timer"
            );
            clock.advance_to(100_000_000_000);
            tokio::task::yield_now().await;
            assert!(
                reports
                    .recv()
                    .now_or_never()
                    .is_none_or(|event| event.unwrap().is_none()),
                "no orphan producer after run drop"
            );
        })
        .await;
}

#[tokio::test]
async fn run_liveness_cancels_its_actual_blocked_send_and_keeps_submission_failure_sticky() {
    #[derive(Clone)]
    struct Sink {
        block: Rc<Cell<bool>>,
        fail: Rc<Cell<bool>>,
        active: Rc<Cell<bool>>,
    }
    struct Active(Rc<Cell<bool>>);
    impl Drop for Active {
        fn drop(&mut self) {
            self.0.set(false);
        }
    }
    #[async_trait::async_trait(?Send)]
    impl WorkerGroupEventSink for Sink {
        async fn send(
            &mut self,
            _: &WorkerGroupCreditEvent,
        ) -> Result<(), super::super::transport::CreditTransportError> {
            if self.block.get() {
                self.active.set(true);
                let _active = Active(self.active.clone());
                std::future::pending::<()>().await;
            }
            if self.fail.get() {
                return Err(super::super::transport::CreditTransportError::Io(
                    "live pulse failed".into(),
                ));
            }
            Ok(())
        }
    }
    tokio::task::LocalSet::new()
        .run_until(async {
            for fail in [false, true] {
                let clock = Rc::new(SimClock::new());
                let (_, mut workers) = LoopbackCreditTransport::pair(1);
                let (commands, _) = workers.remove(0).split();
                let sink = Sink {
                    block: Rc::new(Cell::new(false)),
                    fail: Rc::new(Cell::new(false)),
                    active: Rc::new(Cell::new(false)),
                };
                let source = CreditLaneWorkSource::new(0, 1, clock.clone(), commands, sink.clone())
                    .with_run_liveness(1);
                source
                    .report(WorkerCreditEvent::Connected { worker_slots: 1 })
                    .await
                    .unwrap();
                tokio::task::yield_now().await;
                sink.block.set(!fail);
                sink.fail.set(fail);
                clock.advance_to(1);
                tokio::task::yield_now().await;
                if fail {
                    assert!(
                        source.report_failure.check().is_err(),
                        "real live send error stays fatal"
                    );
                    sink.fail.set(false);
                    assert!(
                        source
                            .report(WorkerCreditEvent::Dispatchable(false))
                            .await
                            .is_err()
                    );
                } else {
                    assert!(sink.active.get());
                }
                drop(source);
                tokio::task::yield_now().await;
                assert!(
                    !sink.active.get(),
                    "drop aborts actual low-level send, not an outer receiver"
                );
            }
        })
        .await;
}
