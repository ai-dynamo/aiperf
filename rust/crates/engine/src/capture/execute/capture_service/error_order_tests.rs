// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic adversarial READY-observation ordering and lifetime coverage.

use super::*;
use crate::capture::execute::capture::ScheduledReportSlot;
use crate::capture::execute::capture_service::RunCapturePolicy;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::measure::ErrorDetails;
use {aiperf_core::model::metrics::MetricsConfig, aiperf_core::model::metrics::RecordIngest};
use {
    aiperf_core::request_execution::dispatch::CountReceipt,
    aiperf_core::request_execution::dispatch::IngestDemand,
    aiperf_core::request_execution::dispatch::IngestReceipt,
    aiperf_core::request_execution::dispatch::OperationControlFacts,
    aiperf_core::request_execution::dispatch::OperationSettlement,
    aiperf_core::request_execution::dispatch::PayloadReceipt,
    aiperf_core::request_execution::dispatch::ReadyRequestReport,
    aiperf_core::request_execution::dispatch::ReportCompletionReceipt,
    aiperf_core::request_execution::dispatch::ReportDemand,
};

fn capture() -> Rc<RunCapture> {
    Rc::new(RunCapture::from_policy(
        Rc::new(aiperf_core::clock::SimClock::new()),
        0,
        MetricsConfig::default(),
        RunCapturePolicy {
            is_raw_enabled: false,
            needs_live_record: false,
            needs_adaptive_record: false,
            is_exact_fold: true,
            drops_agentic_overflow_records: false,
        },
        Rc::new(aiperf_core::model::distributed::DirectIssuanceAuthority::new()),
        HashMap::new(),
    ))
}

fn slot(capture: &RunCapture, uuid: Uuid) {
    capture.report_slots.borrow_mut().insert(
        uuid,
        ScheduledReportSlot {
            demand: ReportDemand {
                ingest: IngestDemand::Consume,
                raw_exchange: false,
                response_capture: false,
            },
            ready: false,
            execution_delivery_failed: false,
            settlement: None,
            control: None,
            acknowledgement: None,
            receipt: None,
            terminal: None,
        },
    );
}

fn row(cause: &str) -> RecordIngest {
    let mut record = RecordIngest::minimal(1, 10, aiperf_core::model::metrics::Phase::Profiling);
    let mut error = ErrorDetails::other("shared error");
    error.cause = Some(cause.into());
    error.cause_chain = Some(vec![cause.into()]);
    record.error_details = Some(error);
    record
}

fn evidence(uuid: Uuid, row: &RecordIngest) -> ErrorSummaryRecord {
    let (key, entry) = MetricsAccumulator::classify_error_summary_record(row).unwrap();
    ErrorSummaryRecord { uuid, key, entry }
}

// Keep full delivery/ack custody outside the coordinator order lane; deliberately
// do not acknowledge here. The independent reader must not depend on processor
// speed, payload processing, or receipt completion.
struct HeldDestination(mpsc::UnboundedSender<RequestReportDelivery>);
impl RequestReportDestination for HeldDestination {
    fn deliver(&self, delivery: RequestReportDelivery) -> Result<(), RequestReportDelivery> {
        self.0.send(delivery).map_err(|error| error.0)
    }
}

fn delivery(uuid: Uuid, ingest: RecordIngest) -> RequestReportDelivery {
    let (accepted, _) = oneshot::channel();
    RequestReportDelivery {
        uuid,
        accepted,
        result: Ok(ReadyRequestReport {
            uuid,
            ingest: Some(ingest),
            exchange: None,
            response: None,
            settlement: OperationSettlement {
                terminal: ReplayTerminalStatus::Completed,
                at_ns: 10,
            },
            control: OperationControlFacts {
                context_overflow: false,
            },
            receipt: ReportCompletionReceipt {
                uuid,
                counts: CountReceipt::NotRequested,
                ingest: IngestReceipt::Consumed,
                raw_exchange: PayloadReceipt::NotRequested,
                response_capture: PayloadReceipt::NotRequested,
            },
        }),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn queued_ready_is_not_observed_ready_and_detail_only_terminal_first_joins() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let capture = capture();
            let pump = ErrorOrderPump::new(&capture);
            let (send, mut held) = mpsc::unbounded_channel();
            let destination = pump.destination(Arc::new(HeldDestination(send)));
            let a = Uuid::from_u128(1);
            let b = Uuid::from_u128(2);
            slot(&capture, a);
            slot(&capture, b);
            let row_a = row("A");
            let row_b = row("B");
            assert!(!row_a.errored && !row_a.canceled);
            destination.deliver(delivery(b, row_b.clone())).unwrap();
            pump.flush().await.unwrap(); // B READY observed, no terminal yet.
            assert_eq!(pump.ledger.joins.borrow()[&b], None);
            capture.report_slots.borrow_mut().remove(&a);
            pump.terminal(a).unwrap(); // A terminal observed, READY not even admitted.
            assert!(!pump.ledger.joins.borrow().contains_key(&a));
            destination.deliver(delivery(a, row_a.clone())).unwrap();
            // No await: A READY is queued, but the independent reader is unpolled.
            capture.report_slots.borrow_mut().remove(&b);
            pump.terminal(b).unwrap();
            assert_eq!(pump.ledger.joins.borrow()[&b], Some(0));
            pump.close().await.unwrap(); // FIFO drains A before stopping.
            assert_eq!(pump.ledger.joins.borrow()[&a], Some(1));
            assert!(held.try_recv().is_ok() && held.try_recv().is_ok());
            let mut accumulator = MetricsAccumulator::new();
            accumulator.process_record(&row_a); // Deliberately wrong processor order.
            accumulator.process_record(&row_b);
            pump.rebuild(
                &mut accumulator,
                vec![evidence(a, &row_a), evidence(b, &row_b)],
            )
            .unwrap();
            let first = accumulator.error_summary().first().unwrap().1;
            assert_eq!(first.count, 2);
            assert_eq!(first.cause.as_deref(), Some("B"));
            assert_eq!(first.cause_chain, Some(vec!["B".into()]));
            assert!(pump.ledger.joins.borrow().is_empty());
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn successes_allocate_no_order_state_and_discarded_late_ready_cannot_resurrect() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let capture = capture();
            let pump = ErrorOrderPump::new(&capture);
            let (send, _held) = mpsc::unbounded_channel();
            let destination = pump.destination(Arc::new(HeldDestination(send)));
            for index in 0..128 {
                let uuid = Uuid::from_u128(index);
                destination
                    .deliver(delivery(
                        uuid,
                        RecordIngest::minimal(1, 10, aiperf_core::model::metrics::Phase::Profiling),
                    ))
                    .unwrap();
                pump.terminal(uuid).unwrap();
            }
            assert!(matches!(
                pump.receiver.borrow_mut().as_mut().unwrap().try_recv(),
                Err(mpsc::error::TryRecvError::Empty)
            ));
            assert!(pump.ledger.joins.borrow().is_empty());
            let uuid = Uuid::from_u128(999);
            slot(&capture, uuid);
            destination
                .deliver(delivery(uuid, row("discarded")))
                .unwrap();
            capture.discard(uuid);
            pump.discard(uuid);
            pump.flush().await.unwrap();
            assert!(pump.ledger.joins.borrow().is_empty());
            // Also discard an already-observed candidate, then ignore a late notice.
            let uuid = Uuid::from_u128(1000);
            slot(&capture, uuid);
            destination
                .deliver(delivery(uuid, row("discarded")))
                .unwrap();
            pump.flush().await.unwrap();
            assert_eq!(pump.ledger.joins.borrow().len(), 1);
            capture.discard(uuid);
            pump.discard(uuid);
            destination
                .deliver(delivery(uuid, row("discarded")))
                .unwrap();
            pump.close().await.unwrap();
            assert!(pump.ledger.joins.borrow().is_empty());
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_keeps_reader_custody_and_reader_failure_fails_closed() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let capture = capture();
            let pump = ErrorOrderPump::new(&capture);
            {
                let close = pump.close();
                tokio::pin!(close);
                assert!(futures::poll!(close.as_mut()).is_pending());
            }
            assert!(pump.task.borrow().is_some());
            pump.close().await.unwrap();
            assert!(pump.task.borrow().is_none());
            pump.close().await.unwrap();

            let pump = ErrorOrderPump::new(&capture);
            pump.start();
            pump.task.borrow().as_ref().unwrap().abort();
            assert!(pump.flush().await.is_err());
            assert!(pump.close().await.is_err());
            assert!(pump.close().await.is_err());
            let mut accumulator = MetricsAccumulator::new();
            assert!(pump.rebuild(&mut accumulator, Vec::new()).is_err());

            let pump = ErrorOrderPump::new(&capture);
            pump.start();
            let aborted = pump.task.borrow().as_ref().unwrap().abort_handle();
            let sender = pump.sender.clone();
            drop(pump);
            tokio::task::yield_now().await;
            assert!(aborted.is_finished());
            assert!(sender.send(Notice::Ready(Uuid::nil())).is_err());
        })
        .await;
}

#[test]
fn residual_joins_and_invalid_evidence_fail_without_changing_metrics() {
    let ledger = Ledger::default();
    let a = Uuid::from_u128(1);
    let b = Uuid::from_u128(2);
    ledger.ready(a, false).unwrap();
    ledger.ready(b, true).unwrap(); // Residual/no-report terminal.
    ledger.terminal(a).unwrap();
    assert!(ledger.terminal(a).is_err());
    assert!(ledger.ready(a, true).is_err());
    let row_a = row("A");
    let row_b = row("B");
    let mut accumulator = MetricsAccumulator::new();
    accumulator.process_record(&row_a);
    accumulator.process_record(&row_b);
    let before = accumulator.error_summary().clone();
    assert!(
        ledger
            .rebuild(&mut accumulator, vec![evidence(a, &row_a)])
            .is_err()
    );
    assert_eq!(accumulator.error_summary(), &before);
    assert!(
        ledger
            .rebuild(
                &mut accumulator,
                vec![evidence(a, &row_a), evidence(a, &row_a)]
            )
            .is_err()
    );
    assert!(
        ledger
            .rebuild(&mut accumulator, vec![evidence(Uuid::nil(), &row_a)])
            .is_err()
    );
    ledger
        .rebuild(
            &mut accumulator,
            vec![evidence(a, &row_a), evidence(b, &row_b)],
        )
        .unwrap();
    assert_eq!(
        accumulator
            .error_summary()
            .first()
            .unwrap()
            .1
            .cause
            .as_deref(),
        Some("B")
    );
}

#[test]
fn processor_merge_restores_coordinator_error_order_without_reducing_metrics_again() {
    use crate::capture::execute::capture_service::processors::ShardRecords;
    use aiperf_core::model::metrics::MetricsStorageMode;
    for storage_mode in [
        MetricsStorageMode::Exact,
        MetricsStorageMode::Sketch { compression: 100.0 },
    ] {
        let config = MetricsConfig {
            storage_mode,
            ..Default::default()
        };
        let mut merged = ShardRecords::Folded {
            accumulator: Box::new(MetricsAccumulator::with_config(config.clone())),
            errored: Vec::new(),
        };
        let ledger = Ledger::default();
        let a = Uuid::from_u128(1);
        let b = Uuid::from_u128(2);
        let c = Uuid::from_u128(3);
        ledger.ready(b, true).unwrap();
        ledger.ready(c, true).unwrap();
        ledger.ready(a, true).unwrap();
        let mut evidence_rows = Vec::new();
        // Worker order starts with the distinct group, then the wrong shared
        // representative. Coordinator order starts with B, then distinct C.
        for (worker, uuid, cause) in [
            (0, c, "other group"),
            (1, a, "worker zero"),
            (2, b, "worker one"),
        ] {
            let mut record = row(cause);
            record.request_index = Some(worker);
            if uuid == c {
                record.error_details.as_mut().unwrap().message = "distinct group".into();
            }
            evidence_rows.push(evidence(uuid, &record));
            let mut accumulator = MetricsAccumulator::with_config(config.clone());
            accumulator.process_record(&record);
            merged
                .absorb_processors(vec![ShardRecords::Folded {
                    accumulator: Box::new(accumulator),
                    errored: Vec::new(),
                }])
                .unwrap();
        }
        let ShardRecords::Folded {
            accumulator,
            errored,
        } = &mut merged
        else {
            panic!("unexpected test case")
        };
        assert!(
            errored.is_empty(),
            "detail-only rows are not retained terminal errors"
        );
        let before = accumulator.summarize();
        let count = accumulator.ingested_count();
        assert_eq!(
            accumulator.error_summary().first().unwrap().0.2,
            "distinct group"
        );
        assert_eq!(
            accumulator
                .error_summary()
                .get_index(1)
                .unwrap()
                .1
                .cause
                .as_deref(),
            Some("worker zero")
        );
        ledger.rebuild(accumulator, evidence_rows).unwrap();
        assert_eq!(accumulator.summarize(), before);
        assert_eq!(accumulator.ingested_count(), count);
        let groups: Vec<_> = accumulator.error_summary().iter().collect();
        assert_eq!(groups[0].0.2, "shared error");
        assert_eq!(groups[0].1.count, 2);
        assert_eq!(groups[0].1.cause.as_deref(), Some("worker one"));
        assert_eq!(groups[0].1.cause_chain, Some(vec!["worker one".into()]));
        assert_eq!(groups[1].0.2, "distinct group");
        // Same map consumed by compose_sidecars' store-partition producer.
        let wire =
            serde_json::to_string(&accumulator.error_summary().iter().collect::<Vec<_>>()).unwrap();
        assert!(wire.contains("worker one"));
        assert!(!wire.contains("worker zero"));
    }
}

#[test]
fn eligibility_includes_terminal_and_exchange_errors_but_preserves_rejected_delivery_custody() {
    use {
        aiperf_core::request_execution::dispatch::RawRequestExchange,
        aiperf_core::request_execution::dispatch::RequestReportError,
    };
    let capture = capture();
    let pump = ErrorOrderPump::new(&capture);
    let (send, mut held) = mpsc::unbounded_channel();
    let destination = pump.destination(Arc::new(HeldDestination(send)));
    for (index, terminal) in [
        ReplayTerminalStatus::Failed,
        ReplayTerminalStatus::Rejected,
        ReplayTerminalStatus::Canceled,
    ]
    .into_iter()
    .enumerate()
    {
        let uuid = Uuid::from_u128(index as u128 + 1);
        let mut report = delivery(
            uuid,
            RecordIngest::minimal(1, 10, aiperf_core::model::metrics::Phase::Profiling),
        );
        report.result.as_mut().unwrap().settlement.terminal = terminal;
        destination.deliver(report).unwrap();
        assert!(
            matches!(pump.receiver.borrow_mut().as_mut().unwrap().try_recv(), Ok(Notice::Ready(found)) if found == uuid)
        );
        assert_eq!(held.try_recv().unwrap().uuid, uuid);
    }
    let uuid = Uuid::from_u128(10);
    let mut report = delivery(
        uuid,
        RecordIngest::minimal(1, 10, aiperf_core::model::metrics::Phase::Profiling),
    );
    report.result.as_mut().unwrap().exchange = Some(RawRequestExchange {
        request_payload: Default::default(),
        record: aiperf_core::model::exchange::measure::RequestRecord {
            error: Some(ErrorDetails::other("exchange-only")),
            ..Default::default()
        },
    });
    destination.deliver(report).unwrap();
    assert!(
        matches!(pump.receiver.borrow_mut().as_mut().unwrap().try_recv(), Ok(Notice::Ready(found)) if found == uuid)
    );
    held.try_recv().unwrap();
    let mut report = delivery(uuid, row("unused"));
    report.result = Err(RequestReportError::InvalidLifecycle);
    destination.deliver(report).unwrap();
    assert!(matches!(
        pump.receiver.borrow_mut().as_mut().unwrap().try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));
    held.try_recv().unwrap();
    drop(pump.receiver.borrow_mut().take());
    let rejected = destination
        .deliver(delivery(uuid, row("closed")))
        .unwrap_err();
    assert_eq!(rejected.uuid, uuid);
    assert!(matches!(
        held.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));
}

#[tokio::test(flavor = "current_thread")]
async fn duplicate_ready_failure_is_retained_through_barrier_and_seal() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let capture = capture();
            let pump = ErrorOrderPump::new(&capture);
            pump.sender.send(Notice::Ready(Uuid::nil())).unwrap();
            pump.sender.send(Notice::Ready(Uuid::nil())).unwrap();
            assert!(pump.flush().await.is_err());
            assert!(pump.close().await.is_err());
        })
        .await;
}
