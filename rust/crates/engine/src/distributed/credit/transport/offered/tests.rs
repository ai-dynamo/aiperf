// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use std::cell::Cell;

use aiperf_workloads::routing::ids::{CorrelationId, CreditId, Tick};
use futures::FutureExt;
use tokio::sync::Semaphore;

use super::*;
use crate::distributed::credit::protocol::{
    CreditDispatch, WorkerGroupCreditEvent, worker_group_worker_id,
};

#[derive(Clone)]
struct HeldSink {
    gates: Rc<Vec<Semaphore>>,
    seen: Rc<RefCell<Vec<RoutedCreditCommand>>>,
    calls: Rc<Cell<usize>>,
    fault: Rc<Cell<u8>>,
}

impl HeldSink {
    fn new() -> Self {
        Self {
            gates: Rc::new(vec![Semaphore::new(0), Semaphore::new(0)]),
            seen: Rc::default(),
            calls: Rc::default(),
            fault: Rc::default(),
        }
    }
}

#[async_trait::async_trait(?Send)]
impl CreditCommandSink for HeldSink {
    fn send_cursor(&mut self, command: RoutedCreditCommand) -> CreditSend {
        let state = self.clone();
        Box::pin(async move {
            state.calls.set(state.calls.get() + 1);
            state.gates[command.worker_group_id as usize]
                .acquire()
                .await
                .unwrap()
                .forget();
            match if command.worker_group_id == 0 {
                state.fault.get()
            } else {
                0
            } {
                1 => {
                    return Err(CreditTransportError::Io(
                        "injected admission failure".into(),
                    ));
                }
                2 => panic!("injected submission task panic"),
                _ => {}
            }
            state.seen.borrow_mut().push(command);
            Ok(())
        })
    }
}

struct IdleSource;

#[async_trait::async_trait(?Send)]
impl CreditEventSource for IdleSource {
    fn take_ready_snapshot(&mut self) -> Vec<Result<WorkerGroupCreditFrame, CreditTransportError>> {
        Vec::new()
    }

    async fn recv(&mut self) -> Result<Option<WorkerGroupCreditFrame>, CreditTransportError> {
        std::future::pending().await
    }
}

#[test]
fn snapshots_forward_the_frontier_and_never_clear_submission_failure() {
    struct FailingSnapshot {
        failure: Rc<Failure>,
        calls: Rc<Cell<usize>>,
    }
    #[async_trait::async_trait(?Send)]
    impl CreditEventSource for FailingSnapshot {
        fn take_ready_snapshot(
            &mut self,
        ) -> Vec<Result<WorkerGroupCreditFrame, CreditTransportError>> {
            self.calls.set(self.calls.get() + 1);
            self.failure
                .set(CreditTransportError::Io("sticky pump failure".into()));
            vec![Ok(WorkerGroupCreditFrame::new(
                0,
                0,
                WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(0),
                    worker_slots: 1,
                    at: Tick(0),
                },
            ))]
        }

        async fn recv(&mut self) -> Result<Option<WorkerGroupCreditFrame>, CreditTransportError> {
            panic!("snapshot must not poll recv")
        }
    }
    let failure = Rc::new(Failure::default());
    let calls = Rc::new(Cell::new(0));
    let mut source = OfferedEventSource {
        source: FailingSnapshot {
            failure: failure.clone(),
            calls: calls.clone(),
        },
        failure,
    };
    let first = source.take_ready_snapshot();
    assert_eq!(first.len(), 2);
    assert!(first[0].is_ok());
    assert!(matches!(
        &first[1],
        Err(CreditTransportError::Io(message)) if message == "sticky pump failure"
    ));
    for _ in 0..2 {
        let next = source.take_ready_snapshot();
        assert_eq!(next.len(), 1);
        assert!(matches!(
            &next[0],
            Err(CreditTransportError::Io(message)) if message == "sticky pump failure"
        ));
    }
    assert_eq!(calls.get(), 1, "latched failure precedes further ingress");
}

fn credit(member: u32, id: u64) -> RoutedCreditCommand {
    RoutedCreditCommand::new(
        member,
        ControllerCreditCommand::Credit(Box::new(CreditDispatch {
            execution_phase: 0,
            profiling: true,
            cache_bust: None,
            credit: CreditId(id),
            x_correlation_id: CorrelationId::from("queued"),
            parent_correlation_id: None,
            conversation_index: id,
            turn_index: 0,
            is_final_turn: true,
            has_forks: false,
            dispatch_ordinal: id,
            phase_credit_index: id,
            dispatched_at: Tick(0),
            dispatched_utc_ns: None,
            agentic: None,
            graph_loop: None,
        })),
    )
}

fn ping(member: u32) -> RoutedCreditCommand {
    RoutedCreditCommand::new(member, ControllerCreditCommand::Ping { at: Tick(1) })
}

#[tokio::test(start_paused = true)]
async fn absorbing_retirement_cancels_the_real_pump_without_releasing_inventory_or_latching_late_error()
 {
    use super::super::flow::{Charge, FlowWindow, Inventory};
    use aiperf_core::model::distributed::credit_flow::{
        CreditBatchReceipt, DirectionBudget, FlowDirection, ReceiptStatus, WindowBudget,
    };
    use std::sync::Arc;
    #[derive(Clone)]
    struct WindowSink {
        window: Arc<FlowWindow>,
        dead: u32,
        fail: Rc<Cell<bool>>,
        dropped: Rc<Cell<usize>>,
    }
    struct CountDrop(Rc<Cell<usize>>);
    impl Drop for CountDrop {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }
    impl CreditCommandSink for WindowSink {
        fn send_cursor(&mut self, frame: RoutedCreditCommand) -> CreditSend {
            let state = self.clone();
            Box::pin(async move {
                if frame.worker_group_id == state.dead {
                    let _drop = CountDrop(state.dropped.clone());
                    let _reservation = state
                        .window
                        .clone()
                        .reserve(
                            Inventory::Ordinary,
                            Charge {
                                items: 2,
                                bytes: 100,
                                messages: 1,
                            },
                        )
                        .await?;
                    if state.fail.get() {
                        return Err(CreditTransportError::Io(
                            "late retired-peer send error".into(),
                        ));
                    }
                }
                Ok(())
            })
        }
    }
    for dead in 0..2 {
        tokio::task::LocalSet::new()
            .run_until(async move {
                let capacity = WindowBudget {
                    items: 2,
                    bytes: 100,
                    messages: 1,
                };
                let window = FlowWindow::new(
                    [1; 16],
                    dead,
                    FlowDirection::Commands,
                    DirectionBudget {
                        ordinary: capacity,
                        reserved: capacity,
                        max_message_bytes: 100,
                        max_batch_items: 2,
                    },
                )
                .unwrap();
                let receipt = CreditBatchReceipt {
                    session_id: [1; 16],
                    worker_group_id: dead,
                    direction: FlowDirection::Commands,
                    first_sequence: 0,
                    last_sequence: 1,
                    items: 2,
                    sealed_bytes: 100,
                    body_digest: [2; 32],
                    status: ReceiptStatus::Dequeued,
                };
                window
                    .clone()
                    .reserve(
                        Inventory::Ordinary,
                        Charge {
                            items: 2,
                            bytes: 100,
                            messages: 1,
                        },
                    )
                    .await
                    .unwrap()
                    .submit(receipt, bytes::Bytes::from_static(b"retained batch"))
                    .unwrap();
                let before = window.census();
                let fail = Rc::new(Cell::new(false));
                let dropped = Rc::new(Cell::new(0));
                let (mut sink, mut source) = lane(
                    WindowSink {
                        window: window.clone(),
                        dead,
                        fail: fail.clone(),
                        dropped: dropped.clone(),
                    },
                    IdleSource,
                    2,
                );
                let mut outer = sink.send_cursor(ping(dead));
                assert!(futures::poll!(&mut outer).is_pending());
                tokio::task::yield_now().await;
                assert_eq!(
                    dropped.get(),
                    0,
                    "the actual low-level cursor is parked inside the pump"
                );
                // Merely dropping the outer receiver MUST NOT retire arbitrary work.
                drop(outer);
                assert_eq!(dropped.get(), 0);
                sink.retire_worker_group(dead).unwrap();
                assert_eq!(
                    window.census(),
                    before,
                    "retirement is not an authenticated receipt"
                );
                fail.set(true);
                // A genuine later peer receipt would unblock a still-running send,
                // which would now fail. Retirement must have cancelled its owner.
                window.settle_authenticated(receipt).unwrap();
                tokio::task::yield_now().await;
                assert_eq!(
                    dropped.get(),
                    1,
                    "the pump's actual cursor was cancelled exactly once"
                );
                assert!(source.submission_failure().is_none());
                assert!(source.recv().now_or_never().is_none());
                sink.send(&ping(1 - dead)).await.unwrap();
                assert!(
                    sink.send(&ping(dead)).await.is_err(),
                    "absorbing retirement cannot start a new pump"
                );
                assert!(source.submission_failure().is_none());
            })
            .await;
    }
}

#[tokio::test(start_paused = true)]
async fn retirement_never_erases_an_existing_live_submission_failure() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let raw = HeldSink::new();
            let (mut sink, mut source) = lane(raw.clone(), IdleSource, 2);
            sink.send(&credit(0, 0)).await.unwrap();
            raw.fault.set(1);
            raw.gates[0].add_permits(1);
            assert!(source.recv().await.is_err());
            let before = source.submission_failure().unwrap().to_string();
            sink.retire_worker_group(0).unwrap();
            assert_eq!(source.submission_failure().unwrap().to_string(), before);
            assert!(source.recv().await.is_err());
        })
        .await;
}

/// The producer crosses both application queues and Velo's response-slot ceiling
/// while transport admission is parked. Only one actual send per peer is active.
#[tokio::test(start_paused = true)]
async fn offered_load_exceeds_transport_capacity_without_feedback_or_peer_hol() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let raw = HeldSink::new();
            let (mut sink, _source) = lane(raw.clone(), IdleSource, 2);
            let unpolled = sink.send_cursor(credit(0, u64::MAX));
            assert!(sink.pumps.borrow().iter().all(Option::is_none));
            drop(unpolled);
            for id in 0..70_000 {
                sink.send(&credit(0, id)).await.unwrap();
            }
            assert_eq!(
                raw.calls.get(),
                1,
                "one persistent pump, not one send task per offered credit"
            );
            assert!(raw.seen.borrow().is_empty());
            raw.gates[1].add_permits(2);
            sink.send(&credit(1, 0)).await.unwrap();
            sink.send(&ping(1)).await.unwrap();
            assert_eq!(
                raw.seen.borrow().len(),
                2,
                "another peer progresses while ordinary admission is held"
            );
            let cancel = RoutedCreditCommand::new(
                0,
                ControllerCreditCommand::Cancel {
                    credits: vec![],
                    at: Tick(2),
                },
            );
            let batch = [credit(0, 70_000), cancel.clone()];
            let drain = sink.send_batch(&batch);
            tokio::pin!(drain);
            assert!(futures::poll!(drain.as_mut()).is_pending());
            raw.gates[0].add_permits(70_002);
            crate::distributed::testing::paused_timeout(std::time::Duration::from_secs(10), drain)
                .await
                .unwrap()
                .unwrap();
            let seen = raw.seen.borrow();
            let group: Vec<_> = seen
                .iter()
                .filter(|command| command.worker_group_id == 0)
                .collect();
            assert_eq!(group.len(), 70_002);
            for (id, command) in group[..70_001].iter().enumerate() {
                let ControllerCreditCommand::Credit(frame) = &command.command else {
                    panic!("credit order")
                };
                assert_eq!(frame.dispatch_ordinal, id as u64);
            }
            assert_eq!(group.last().unwrap().command, cancel.command);
        })
        .await;
}

#[tokio::test(start_paused = true)]
async fn admission_failure_and_panic_reach_the_run_without_another_send() {
    for fault in [1, 2] {
        tokio::task::LocalSet::new()
            .run_until(async {
                let raw = HeldSink::new();
                let (mut sink, mut source) = lane(raw.clone(), IdleSource, 2);
                sink.send(&credit(0, 0)).await.unwrap();
                raw.fault.set(fault);
                raw.gates[0].add_permits(1);
                assert!(
                    crate::distributed::testing::paused_timeout(
                        std::time::Duration::from_secs(2),
                        source.recv()
                    )
                    .await
                    .unwrap()
                    .is_err()
                );
                assert!(sink.send(&credit(0, 1)).await.is_err());
                assert!(raw.seen.borrow().is_empty());
            })
            .await;
    }
}

#[tokio::test(start_paused = true)]
async fn sticky_failure_does_not_strand_healthy_peer_shutdown() {
    use crate::distributed::credit::issuer::{ControllerCreditIssuer, CorpusConversationCursor};
    use crate::distributed::credit::protocol::{
        ShutdownReason, WorkerGroupCreditEvent, worker_group_worker_id,
    };
    use crate::distributed::credit::router::ControllerCreditRouter;
    use crate::distributed::credit::transport::ControllerCreditDispatcher;
    for fault in [1, 2] {
        tokio::task::LocalSet::new()
            .run_until(async {
                let raw = HeldSink::new();
                let (mut sink, mut source) = lane(raw.clone(), IdleSource, 2);
                sink.send(&credit(1, 0)).await.unwrap();
                sink.send(&credit(0, 1)).await.unwrap();
                raw.fault.set(fault);
                raw.gates[0].add_permits(1);
                assert!(
                    crate::distributed::testing::paused_timeout(
                        std::time::Duration::from_secs(2),
                        source.recv()
                    )
                    .await
                    .unwrap()
                    .is_err()
                );
                assert!(sink.send(&credit(1, 2)).await.is_err());
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let mut dispatcher = ControllerCreditDispatcher::new(
                    ControllerCreditRouter::new(2, clock.clone()),
                    sink,
                );
                for group in 0..2 {
                    dispatcher
                        .apply_event(&WorkerGroupCreditFrame::new(
                            group,
                            0,
                            WorkerGroupCreditEvent::Connected {
                                worker: worker_group_worker_id(group),
                                worker_slots: 1,
                                at: Tick(0),
                            },
                        ))
                        .unwrap();
                }
                let mut issuer = ControllerCreditIssuer::new(
                    dispatcher,
                    CorpusConversationCursor::uniform(1, 1),
                    clock,
                );
                raw.gates[1].add_permits(2);
                crate::distributed::testing::paused_timeout(
                    std::time::Duration::from_secs(2),
                    issuer.shutdown(&mut source, ShutdownReason::ControllerFailure),
                )
                .await
                .unwrap();
                let seen = raw.seen.borrow();
                assert_eq!(seen.len(), 2);
                assert!(matches!(
                    &seen[0].command,
                    ControllerCreditCommand::Credit(_)
                ));
                assert_eq!(seen[1].worker_group_id, 1);
                assert!(matches!(
                    &seen[1].command,
                    ControllerCreditCommand::Shutdown {
                        reason: ShutdownReason::ControllerFailure
                    }
                ));
                assert!(
                    source.submission_failure().is_some(),
                    "cleanup must never clear the run failure"
                );
            })
            .await;
    }
}

#[tokio::test(start_paused = true)]
async fn cancelled_drain_caller_keeps_fifo_custody_and_teardown_aborts_backlog() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let raw = HeldSink::new();
            let (mut sink, mut source) = lane(raw.clone(), IdleSource, 2);
            sink.send(&credit(0, 0)).await.unwrap();
            let cancel = RoutedCreditCommand::new(
                0,
                ControllerCreditCommand::Cancel {
                    credits: vec![],
                    at: Tick(2),
                },
            );
            assert!(sink.send(&cancel).now_or_never().is_none());
            raw.gates[0].add_permits(3);
            sink.send(&ping(0)).await.unwrap();
            assert_eq!(raw.seen.borrow()[1], cancel);
            sink.send(&credit(0, 1)).await.unwrap();
            let owner = Rc::downgrade(&sink.pumps);
            drop(sink);
            assert!(owner.upgrade().is_none());
            assert!(
                crate::distributed::testing::paused_timeout(
                    std::time::Duration::from_secs(2),
                    source.recv()
                )
                .await
                .unwrap()
                .is_err()
            );
            assert_eq!(
                raw.seen.borrow().len(),
                3,
                "aborted backlog must not claim delivery"
            );
        })
        .await;
}
