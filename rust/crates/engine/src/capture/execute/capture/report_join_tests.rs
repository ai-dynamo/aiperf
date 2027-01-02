// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scheduled operation/READY ordering, demand and original adaptive-time controls.

use super::*;
use aiperf_core::model::exchange::dispatch::ObservedRequestScalars;
use aiperf_core::model::exchange::dispatch::ObservedUsage;
use aiperf_core::model::exchange::measure::observe::CompletionError;
use aiperf_core::model::exchange::measure::observe::ModelResponseMetadata;
use tokio::sync::oneshot;
use {
    aiperf_core::request_execution::dispatch::CountReceipt,
    aiperf_core::request_execution::dispatch::DispatchResult,
    aiperf_core::request_execution::dispatch::IngestReceipt,
    aiperf_core::request_execution::dispatch::OperationControlFacts,
    aiperf_core::request_execution::dispatch::OperationSettlement,
    aiperf_core::request_execution::dispatch::PayloadAbsenceReason,
    aiperf_core::request_execution::dispatch::PayloadReceipt,
    aiperf_core::request_execution::dispatch::RawRequestExchange,
    aiperf_core::request_execution::dispatch::ReadyRequestReport,
    aiperf_core::request_execution::dispatch::ReportResponseCapture,
    aiperf_core::request_execution::dispatch::RequestReportDelivery,
};

#[tokio::test(flavor = "current_thread")]
async fn report_acknowledgement_drop_fails_once_but_explicit_receipt_is_preserved() {
    let (sender, receiver) = oneshot::channel();
    drop(ReportAcknowledgement::new(sender));
    assert_eq!(
        receiver.await.unwrap(),
        Err(RequestReportError::TaskPanicked)
    );

    let (sender, receiver) = oneshot::channel();
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _accepted = ReportAcknowledgement::new(sender);
        panic!("injected in-flight report unwind");
    }));
    assert!(unwind.is_err());
    assert_eq!(
        receiver.await.unwrap(),
        Err(RequestReportError::TaskPanicked)
    );

    let (sender, receiver) = oneshot::channel();
    ReportAcknowledgement::new(sender)
        .send(Err(RequestReportError::InvalidLifecycle))
        .unwrap();
    assert_eq!(
        receiver.await.unwrap(),
        Err(RequestReportError::InvalidLifecycle)
    );

    let receipt = ReportCompletionReceipt {
        uuid: Uuid::from_u128(42),
        counts: CountReceipt::Processed,
        ingest: IngestReceipt::NotRequested,
        raw_exchange: PayloadReceipt::NotRequested,
        response_capture: PayloadReceipt::NotRequested,
    };
    let (sender, receiver) = oneshot::channel();
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ReportAcknowledgement::new(sender)
            .send(Ok(receipt))
            .unwrap();
        panic!("injected unwind after report acceptance");
    }));
    assert!(unwind.is_err());
    assert_eq!(receiver.await.unwrap(), Ok(receipt));
}

fn capture(fold: bool, raw: bool) -> Rc<RunCapture> {
    Rc::new(RunCapture::from_policy(
        Rc::new(aiperf_core::clock::SimClock::new()),
        1_000,
        MetricsConfig::default(),
        RunCapturePolicy {
            is_raw_enabled: raw,
            needs_live_record: true,
            needs_adaptive_record: true,
            is_exact_fold: fold,
            drops_agentic_overflow_records: true,
        },
        Rc::new(aiperf_core::model::distributed::issuance::DirectIssuanceAuthority::new()),
        HashMap::new(),
    ))
}

fn processor(capture: Rc<RunCapture>) -> CapturePhaseProcessor {
    CapturePhaseProcessor {
        capture,
        phase: MetricsPhase::Profiling,
        identity: PhaseIdentity {
            phase_index: 0,
            authored_phase_index: Some(0),
            phase_name: "profiling".into(),
            phase_kind: PhaseKind::Profiling,
            profiling_index: Some(0),
        },
        has_credit_timestamp: true,
        fanout: None,
    }
}

fn outcome(terminal: ReplayTerminalStatus) -> TurnDispatchOutcome {
    TurnDispatchOutcome {
        completion_error: CompletionError::Absent,
        start_ns: 1_180,
        end_ns: 1_280,
        last_content_ns: Some(1_260),
        terminal,
        response_text: "R1C1R2C2".into(),
        model_response: ModelResponseMetadata {
            content: Some("C1C2".into()),
            reasoning: Some("R1R2".into()),
            output_token_ids: Some(vec![3, 7]),
            ..Default::default()
        },
        chat_capture: None,
        prompt_tokens: None,
        completion_tokens: None,
        http: Default::default(),
    }
}

#[test]
fn disposition_payload_counts_ordered_replay_items() {
    let turn = super::tests::dag_turn(0, None, None);
    let phase = processor(capture(true, false));
    let mut disposition = RecordDisposition {
        credit: turn.to_issued_credit(0, 1_010, None),
        outcome: outcome(ReplayTerminalStatus::Completed),
        phase: phase.phase,
        identity: phase.identity,
        has_credit_timestamp: true,
        settlement: None,
        control: None,
        retry_of: None,
    };
    let baseline = disposition.retained_payload_bytes();
    let messages = vec![serde_json::json!({
        "type": "message",
        "role": "assistant",
        "content": "answer"
    })];
    let expected = std::mem::size_of_val(messages.as_slice()) + 37;
    disposition.outcome.model_response.assistant_raw_messages = Some(messages);
    assert_eq!(disposition.retained_payload_bytes(), baseline + expected);
}

fn measured(uuid: Uuid, terminal: ReplayTerminalStatus) -> MeasuredOutcome {
    MeasuredOutcome {
        uuid,
        settlement: OperationSettlement {
            terminal,
            at_ns: 280,
        },
        observations: Some(ObservedRequestScalars {
            credit_issued_ns: 10,
            dispatch_start_ns: Some(180),
            first_token_ns: Some(200),
            last_token_ns: Some(260),
            token_frame_count: 2,
            usage: ObservedUsage {
                completion_tokens: Some(u32::MAX as usize + 17),
                first_content_chunk_tokens: Some(3),
                ..Default::default()
            },
            first_content_chunk_explicit_empty: false,
        }),
        control: OperationControlFacts {
            context_overflow: false,
        },
        result: Ok(DispatchResult {
            outcome: outcome(terminal),
            grpc_commit: None,
            provider_origin: None,
        }),
    }
}

fn ready(capture: &RunCapture, uuid: Uuid, terminal: ReplayTerminalStatus) -> ReadyRequestReport {
    let demand = capture.report_slots.borrow()[&uuid].demand;
    let mut ingest = RecordIngest::minimal(180, 280, MetricsPhase::Profiling);
    ingest.errored = terminal == ReplayTerminalStatus::Failed;
    ingest.canceled = terminal == ReplayTerminalStatus::Canceled;
    ingest.first_token_ns = Some(200);
    ingest.last_content_ns = Some(260);
    let exchange = demand.raw_exchange.then(|| RawRequestExchange {
        request_payload: bytes::Bytes::from_static(b"{}"),
        record: Default::default(),
    });
    let response = demand.response_capture.then(|| ReportResponseCapture {
        flat_response_text: "R1C1R2C2".into(),
        model_response: outcome(terminal).model_response,
    });
    ReadyRequestReport {
        uuid,
        settlement: OperationSettlement {
            terminal,
            at_ns: 280,
        },
        control: OperationControlFacts {
            context_overflow: false,
        },
        ingest: (demand.ingest != IngestDemand::None).then_some(ingest),
        exchange,
        response,
        receipt: ReportCompletionReceipt {
            uuid,
            counts: CountReceipt::Processed,
            ingest: match demand.ingest {
                IngestDemand::None => IngestReceipt::NotRequested,
                IngestDemand::Snapshot => IngestReceipt::Snapshotted,
                IngestDemand::Consume => IngestReceipt::Consumed,
            },
            raw_exchange: if demand.raw_exchange {
                PayloadReceipt::Captured
            } else {
                PayloadReceipt::NotRequested
            },
            response_capture: if demand.response_capture {
                PayloadReceipt::Captured
            } else {
                PayloadReceipt::NotRequested
            },
        },
    }
}

fn delivery(
    ready: ReadyRequestReport,
) -> (
    RequestReportDelivery,
    oneshot::Receiver<Result<ReportCompletionReceipt, RequestReportError>>,
) {
    let (accepted, receiver) = oneshot::channel();
    (
        RequestReportDelivery {
            uuid: ready.uuid,
            result: Ok(ready),
            accepted,
        },
        receiver,
    )
}

#[tokio::test(flavor = "current_thread")]
async fn independent_ready_and_operation_orders_join_once_without_early_capture() {
    for fold in [false, true] {
        for report_first in [false, true] {
            let capture = capture(fold, true);
            let turn = super::tests::dag_turn(0, None, None);
            let credit = turn.to_issued_credit(0, 1_010, None);
            let processor = processor(capture.clone());
            processor.on_issue(&credit);
            capture.begin(&turn);
            let (delivery, mut receipt) =
                delivery(ready(&capture, turn.uuid, ReplayTerminalStatus::Completed));
            if report_first {
                capture.accept_report(delivery).unwrap();
                assert!(futures::poll!(&mut receipt).is_pending());
                let outcome = capture
                    .capture_terminal_dispatch(
                        turn.uuid,
                        Ok(measured(turn.uuid, ReplayTerminalStatus::Completed)),
                    )
                    .unwrap();
                assert_eq!(outcome.response_text, "R1C1R2C2");
                processor.process(&credit, &outcome).await.unwrap();
            } else {
                let outcome = capture
                    .capture_terminal_dispatch(
                        turn.uuid,
                        Ok(measured(turn.uuid, ReplayTerminalStatus::Completed)),
                    )
                    .unwrap();
                assert!(capture.outputs.borrow().is_empty());
                assert!(capture.raw_exchanges.borrow().is_empty());
                assert!(capture.live_records.borrow().is_empty());
                processor.process(&credit, &outcome).await.unwrap();
                assert!(futures::poll!(&mut receipt).is_pending());
                capture.accept_report(delivery).unwrap();
            }
            receipt.await.unwrap().unwrap();
            assert!(capture.report_slots.borrow().is_empty());
            if !fold {
                let outputs = capture.outputs.borrow();
                assert_eq!(
                    outputs[&turn.uuid].response_text.as_deref(),
                    Some("R1C1R2C2")
                );
                assert_eq!(outputs[&turn.uuid].reasoning_text.as_deref(), Some("R1R2"));
                assert_eq!(
                    outputs[&turn.uuid].output_token_ids.as_deref(),
                    Some([3, 7].as_slice())
                );
            }
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn owned_disposition_rejects_conflicting_ready_authority_in_both_orders() {
    for report_first in [false, true] {
        let capture = capture(true, false);
        let turn = super::tests::dag_turn(0, None, None);
        let credit = turn.to_issued_credit(0, 1_010, None);
        let phase = processor(capture.clone());
        phase.on_issue(&credit);
        capture.begin(&turn);
        let (delivery, mut receipt) =
            delivery(ready(&capture, turn.uuid, ReplayTerminalStatus::Completed));
        let disposition = RecordDisposition {
            credit,
            outcome: outcome(ReplayTerminalStatus::Completed),
            phase: phase.phase,
            identity: phase.identity,
            has_credit_timestamp: true,
            settlement: Some(OperationSettlement {
                terminal: ReplayTerminalStatus::Completed,
                at_ns: 999,
            }),
            control: Some(OperationControlFacts {
                context_overflow: false,
            }),
            retry_of: None,
        };
        if report_first {
            capture.accept_report(delivery).unwrap();
            assert!(futures::poll!(&mut receipt).is_pending());
            assert!(capture.accept_disposition(disposition, None).is_err());
            assert!(capture.report_slots.borrow()[&turn.uuid].terminal.is_none());
            capture.discard(turn.uuid);
        } else {
            capture.accept_disposition(disposition, None).unwrap();
            assert!(capture.accept_report(delivery).is_err());
            assert!(receipt.await.unwrap().is_err());
        }
        assert_eq!(capture.accumulator.borrow().ingested_count(), 0);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn owned_issue_keeps_assigned_phase_session_and_global_slot_on_another_capture() {
    for fold in [false, true] {
        let coordinator = capture(fold, false);
        let receiver = capture(fold, false);
        let turn = super::tests::dag_turn(0, None, None);
        let credit = turn.to_issued_credit(7, 1_010, None);
        let phase = processor(coordinator.clone());
        phase.on_issue(&credit);
        receiver.admit(coordinator.issue(&turn));
        let mut disposition = RecordDisposition {
            credit: credit.clone(),
            outcome: outcome(ReplayTerminalStatus::Completed),
            phase: phase.phase,
            identity: phase.identity,
            has_credit_timestamp: true,
            settlement: None,
            control: None,
            retry_of: None,
        };
        disposition.identity.phase_index += 1;
        assert!(receiver.validate_disposition(&disposition).is_err());
        disposition.identity.phase_index -= 1;
        for mismatch in 0..6 {
            disposition.credit = credit.clone();
            match mismatch {
                0 => disposition.credit.id += 1,
                1 => disposition.credit.conversation_id.push_str("-other"),
                2 => disposition.credit.x_correlation_id.push_str("-other"),
                3 => disposition.credit.request_correlation_id.push_str("-other"),
                4 => disposition.credit.turn_index += 1,
                _ => disposition.credit.num_turns += 1,
            }
            assert!(receiver.accept_disposition(disposition, None).is_err());
            assert!(
                receiver.report_slots.borrow()[&turn.uuid]
                    .terminal
                    .is_none()
            );
            disposition = RecordDisposition {
                credit: credit.clone(),
                outcome: outcome(ReplayTerminalStatus::Completed),
                phase: phase.phase,
                identity: processor(coordinator.clone()).identity,
                has_credit_timestamp: true,
                settlement: None,
                control: None,
                retry_of: None,
            };
        }
        receiver.validate_disposition(&disposition).unwrap();
        let (delivery, receipt) =
            delivery(ready(&receiver, turn.uuid, ReplayTerminalStatus::Completed));
        receiver.accept_disposition(disposition, None).unwrap();
        receiver.accept_report(delivery).unwrap();
        receipt.await.unwrap().unwrap();
        if fold {
            assert_eq!(receiver.accumulator.borrow().ingested_count(), 1);
            assert!(receiver.assigned_issues.borrow().is_empty());
        } else {
            let records = receiver
                .finish(
                    &HashMap::new(),
                    vec![(
                        turn.uuid,
                        RecordIngest::minimal(180, 280, MetricsPhase::Profiling),
                    )],
                )
                .unwrap();
            assert_eq!(records[0].ingest.request_index, Some(0));
            assert_eq!(records[0].ingest.global_dispatch_index, Some(0));
            assert_eq!(records[0].ingest.session_num, 7);
            assert_eq!(records[0].ingest.admit_ns, Some(10));
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn processor_admission_requires_assigned_identity_and_restores_absolute_slot_at_merge() {
    let coordinator = capture(true, false);
    let receiver = capture(true, false);
    let turn = super::tests::dag_turn(0, None, None);
    assert!(receiver.admit_processor(coordinator.issue(&turn)).is_err());
    assert!(receiver.report_slots.borrow().is_empty());
    let credit = turn.to_issued_credit(7, 1_010, None);
    let phase = processor(coordinator.clone());
    phase.on_issue(&credit);
    let mut issue = coordinator.issue(&turn);
    issue.assigned.as_mut().unwrap().global_ordinal = Some(19);
    assert_eq!(issue.identity(), (turn.uuid, Some(19)));
    receiver.admit_processor(issue).unwrap();
    assert_eq!(receiver.fold_dispatch_ordinals.borrow()[&turn.uuid], 19);
    let (delivery, receipt) =
        delivery(ready(&receiver, turn.uuid, ReplayTerminalStatus::Completed));
    receiver
        .accept_disposition(
            RecordDisposition {
                credit,
                outcome: outcome(ReplayTerminalStatus::Completed),
                phase: phase.phase,
                identity: phase.identity,
                has_credit_timestamp: true,
                settlement: None,
                control: None,
                retry_of: None,
            },
            None,
        )
        .unwrap();
    receiver.accept_report(delivery).unwrap();
    receipt.await.unwrap().unwrap();
    let accumulator = receiver.accumulator.borrow();
    assert_eq!(accumulator.ingested_count(), 1);
    let store = accumulator.column_store();
    assert_eq!(store.row_count(), 1);
    assert_eq!(store.start_ns()[0], 180.0);
    let mut merged = MetricsAccumulator::new();
    merged.merge_ordinals(&accumulator).unwrap();
    let store = merged.column_store();
    assert_eq!(store.row_count(), 20);
    assert!(store.start_ns()[..19].iter().all(|value| value.is_nan()));
    assert_eq!(store.start_ns()[19], 180.0);
}

#[test]
fn processor_issue_custody_moves_once_and_restores_failed_intake() {
    use aiperf_core::request_execution::credit::CreditIssue;
    use {
        crate::capture::execute::capture_service::processors::ProcessorInput,
        crate::capture::execute::capture_service::processors::ProcessorIssueCustody,
        crate::capture::execute::capture_service::processors::ProcessorSender,
    };
    for closed in [false, true] {
        let coordinator = capture(true, false);
        let turn = super::tests::dag_turn(0, None, None);
        let phase = processor(coordinator.clone());
        phase.on_issue(&turn.to_issued_credit(0, 1_010, None));
        let mut issue = coordinator.issue(&turn);
        issue.assigned.as_mut().unwrap().global_ordinal = Some(19);
        let identity = issue.identity();
        let (sender, mut receiver) = ProcessorSender::test_channel();
        if closed {
            receiver.close();
        }
        let custody = ProcessorIssueCustody::new(issue, vec![sender].into());
        assert!(custody.forward(1).is_err());
        if closed {
            assert!(custody.forward(0).is_err());
            let residual = custody.take_residual().unwrap().unwrap();
            assert_eq!(residual.identity(), identity);
            coordinator.admit_assigned(residual).unwrap();
            assert_eq!(coordinator.fold_dispatch_ordinals.borrow()[&turn.uuid], 19);
            assert!(custody.take_residual().unwrap().is_none());
            assert!(custody.forward(0).is_err());
        } else {
            custody.forward(0).unwrap();
            custody.forward(0).unwrap();
            let ProcessorInput::Issue(issue) = receiver.try_recv().ok().unwrap().input else {
                panic!("issue was not forwarded");
            };
            assert_eq!(issue.identity(), identity);
            assert!(receiver.try_recv().is_err());
            assert!(custody.take_residual().unwrap().is_none());
        }
    }
}

#[test]
fn residual_fallback_stages_artifacts_without_losing_error_or_absolute_metric_slot() {
    let coordinator = capture(true, false);
    coordinator.stage_residual_outputs();
    let turn = super::tests::dag_turn(0, None, None);
    let credit = turn.to_issued_credit(7, 1_010, None);
    let phase = processor(coordinator.clone());
    phase.on_issue(&credit);
    let mut issue = coordinator.issue(&turn);
    issue.assigned.as_mut().unwrap().global_ordinal = Some(19);
    coordinator.admit_assigned(issue).unwrap();
    coordinator.report_slots.borrow_mut().remove(&turn.uuid);
    phase
        .process_ready(&credit, &outcome(ReplayTerminalStatus::Failed))
        .unwrap();
    let artifacts = coordinator.take_residual_outputs();
    assert_eq!(artifacts.len(), 1);
    assert_eq!(artifacts[0].uuid, turn.uuid);
    assert_eq!(artifacts[0].ingest.request_index, Some(19));
    assert_eq!(artifacts[0].ingest.global_dispatch_index, Some(19));
    assert!(artifacts[0].ingest.synthesized_pre_transport);
    assert!(artifacts[0].ingest.worker_id.is_none());
    assert!(coordinator.take_residual_outputs().is_empty());
    let (mut accumulator, errored) = coordinator.take_streamed();
    assert_eq!(accumulator.ingested_count(), 1);
    assert_eq!(accumulator.column_store().row_count(), 20);
    assert_eq!(errored.len(), 1);
    assert_eq!(errored[0].uuid, turn.uuid);

    let mut partition = MetricsAccumulator::new();
    partition
        .process_record_at_ordinal(
            &RecordIngest::minimal(180, 280, MetricsPhase::Profiling),
            23,
            false,
        )
        .unwrap();
    assert_eq!(partition.column_store().row_count(), 1);
    accumulator.merge_ordinals(&partition).unwrap();
    assert_eq!(accumulator.ingested_count(), 2);
    assert_eq!(accumulator.column_store().row_count(), 24);
    assert!(!accumulator.column_store().start_ns()[19].is_nan());
    assert_eq!(accumulator.column_store().start_ns()[23], 180.0);
}

#[tokio::test(flavor = "current_thread")]
async fn paired_processor_joins_real_issue_custody_report_and_retained_transfer() {
    use crate::kernel::output_worker::OutputWorker;
    use aiperf_core::request_execution::credit::CreditIssue;
    use {
        crate::capture::execute::capture_service::processors::ProcessorLiveRecipe,
        crate::capture::execute::capture_service::processors::ProcessorSet,
        crate::capture::execute::capture_service::processors::WorkerCaptureRecipe,
    };
    for (fold, invalid_transfer) in [
        (true, 0),
        (false, 0),
        (false, 1),
        (false, 2),
        (true, 3),
        (false, 3),
        (true, 4),
        (false, 4),
    ] {
        let coordinator = capture(fold, false);
        let turn = super::tests::dag_turn(0, None, None);
        let credit = turn.to_issued_credit(7, 1_010, None);
        let phase = processor(coordinator.clone());
        phase.on_issue(&credit);
        let issue = coordinator.issue(&turn);
        // A separate fixture owner builds a producer report with identical demand;
        // only the original issue crosses into the real processor thread.
        let fixture = capture(fold, false);
        fixture.begin(&turn);
        let mut ready = ready(&fixture, turn.uuid, ReplayTerminalStatus::Completed);
        if fold && invalid_transfer == 0 {
            // The accumulator's root error population includes details even on
            // a successful terminal. No full errored row should be retained.
            ready.ingest.as_mut().unwrap().error_details =
                Some(aiperf_core::model::exchange::measure::ErrorDetails::other(
                    "detail-only processor error",
                ));
        }
        let retained = ready.ingest.clone().unwrap();
        let (report, acknowledgement) = delivery(ready);
        let output = OutputWorker::start_for_clock(true).unwrap();
        let (live_sender, mut live_updates) = tokio::sync::mpsc::unbounded_channel();
        let (forward_sender, forward_receiver) = tokio::sync::mpsc::unbounded_channel();
        drop(forward_receiver);
        let mut owner = ProcessorSet::spawn(vec![(
            "aiperf-paired-test-0-records".into(),
            WorkerCaptureRecipe {
                anchor: RealClockAnchor::now(),
                origin_ns: 1_000,
                metrics_config: MetricsConfig::default(),
                policy: RunCapturePolicy {
                    is_raw_enabled: false,
                    needs_live_record: true,
                    needs_adaptive_record: true,
                    is_exact_fold: fold,
                    drops_agentic_overflow_records: true,
                },
                lane_paths: Default::default(),
                output: output.handle(),
                selected: None,
                profile_contract:
                    aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
                worker_label: Arc::from("processor-test"),
                prefix_cache_lookup: None,
                live: Some(ProcessorLiveRecipe {
                    worker: 0,
                    interval: std::time::Duration::from_secs(30),
                    sender: live_sender,
                    capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
                    presentation_metrics: Some(MetricsConfig::default()),
                }),
                accuracy_associations: None,
                forwarded: (invalid_transfer == 4).then_some((
                    forward_sender,
                    crate::capture::execute::live_fanout::Demand::RETAINED,
                )),
            },
        )])
        .unwrap();
        let custody = owner.issue(issue).unwrap();
        let other_uuid = Uuid::from_u128(99);
        assert!(owner.discard(&custody, other_uuid).is_err());
        let mut other_credit = credit.clone();
        other_credit.turn_uuid = other_uuid;
        assert!(
            owner
                .disposition(
                    &custody,
                    RecordDisposition {
                        credit: other_credit,
                        outcome: outcome(ReplayTerminalStatus::Completed),
                        phase: phase.phase,
                        identity: phase.identity.clone(),
                        has_credit_timestamp: true,
                        settlement: None,
                        control: None,
                        retry_of: None,
                    },
                )
                .is_err()
        );
        // Invalid identities must leave the original issue available to forward.
        custody.forward(0).unwrap();
        assert!(owner.discard(&custody, other_uuid).is_err());
        assert!(custody.take_residual().unwrap().is_none());
        let destination = owner.destinations().remove(0);
        destination.deliver(report).unwrap();
        assert!(owner.pending_payload_bytes(0).0 > 0);
        if invalid_transfer == 3 {
            // FIFO puts the panic after report acceptance but before any
            // disposition: the report can never receive a success receipt.
            owner.panic_for_test(0);
            assert_eq!(
                acknowledgement.await.unwrap(),
                Err(RequestReportError::TaskPanicked)
            );
            assert!(owner.seal().await.is_err());
            assert!(owner.join().is_err());
            assert!(output.shutdown().await.is_err());
            continue;
        }
        assert!(
            owner
                .disposition(
                    &custody,
                    RecordDisposition {
                        credit,
                        outcome: outcome(ReplayTerminalStatus::Completed),
                        phase: phase.phase,
                        identity: phase.identity,
                        has_credit_timestamp: true,
                        settlement: None,
                        control: None,
                        retry_of: Some(Uuid::from_u128(77)),
                    }
                )
                .unwrap()
                .is_none()
        );
        if invalid_transfer == 4 {
            // Required per-record forwarding is part of report acceptance, not
            // an optional presentation update that may disappear on receiver loss.
            assert!(acknowledgement.await.unwrap().is_err());
            let error = owner.seal().await.err().unwrap();
            assert!(format!("{error:#}").contains("coordinator live record forwarding closed"));
            assert!(owner.join().is_err());
            assert!(output.shutdown().await.is_err());
            continue;
        }
        acknowledgement.await.unwrap().unwrap();
        owner.abandon().await.unwrap();
        assert_eq!(owner.pending_payload_bytes(0), (0, 0));
        if !fold {
            let mut records = vec![(turn.uuid, retained)];
            match invalid_transfer {
                1 => records.push(records[0].clone()),
                2 => records[0].0 = Uuid::from_u128(99),
                _ => {}
            }
            destination.transfer_records(records).unwrap();
            assert!(owner.pending_payload_bytes(0).0 > 0);
        }
        owner.abandon().await.unwrap();
        if !fold {
            assert!(owner.pending_payload_bytes(0).0 > 0);
        }
        let result = owner.seal().await;
        if invalid_transfer != 0 {
            let error = result.err().unwrap();
            assert!(error.to_string().contains("unknown or duplicate issue"));
            drop(destination);
            assert!(owner.join().is_err());
            assert!(output.shutdown().await.is_err());
            continue;
        }
        let result = result.unwrap().remove(0);
        if fold {
            assert_eq!(result.summary_errors.len(), 1);
            assert_eq!(result.summary_errors[0].uuid, turn.uuid);
            assert_eq!(
                result.summary_errors[0].key.2,
                "detail-only processor error"
            );
            assert_eq!(result.summary_errors[0].entry.count, 1);
        } else {
            assert!(result.summary_errors.is_empty());
        }
        // The seal reply cannot overtake the processor's final live delta.
        let mut live_count = 0;
        let mut live_ordinals = Vec::new();
        let mut live_metrics = aiperf_results::metrics::MetricsAccumulator::new();
        while let Ok(update) = live_updates.try_recv() {
            let presentation = update.presentation.unwrap();
            live_count += presentation.metrics_delta.ingested_count();
            live_metrics.merge(&presentation.metrics_delta).unwrap();
            live_ordinals.extend(presentation.ordinals.unwrap());
        }
        assert_eq!(live_count, 1);
        assert_eq!(live_ordinals, vec![0]);
        assert!(result.prefix_cache_totals.snapshot().is_ok());
        match result.records {
            crate::capture::execute::capture_service::processors::ShardRecords::Folded {
                accumulator,
                errored,
            } => {
                assert!(fold);
                assert!(errored.is_empty());
                assert_eq!(accumulator.error_summary().len(), 1);
                assert_eq!(accumulator.ingested_count(), 1);
                assert_eq!(live_metrics.summarize(), accumulator.summarize());
            }
            crate::capture::execute::capture_service::processors::ShardRecords::Retained(
                records,
            ) => {
                assert!(!fold);
                assert_eq!(records.len(), 1);
                let mut retained_metrics = aiperf_results::metrics::MetricsAccumulator::new();
                for record in &records {
                    retained_metrics.process_record(&record.ingest);
                }
                assert_eq!(live_metrics.summarize(), retained_metrics.summarize());
                assert_eq!(records[0].uuid, turn.uuid);
                assert_eq!(records[0].ingest.request_index, Some(0));
                assert_eq!(records[0].ingest.session_num, 7);
                assert_eq!(records[0].output.retry_of, Some(Uuid::from_u128(77)));
            }
        }
        drop(destination);
        owner.join().unwrap();
        output.shutdown().await.unwrap();
    }
}

#[derive(Clone, Default)]
struct CompletionRows(Rc<RefCell<Vec<aiperf_results::records::writers::EvalRunRecordRow>>>);

impl aiperf_results::records::writers::CompletedRecordPermit for CompletionRows {
    fn publish(self: Box<Self>, row: aiperf_results::records::writers::CompletionRecord) {
        self.0.borrow_mut().push(row.unwrap());
    }
}

impl aiperf_results::records::writers::CompletedRecordSink for CompletionRows {
    fn reserve(&self) -> aiperf_results::records::writers::RecordReservation<'_> {
        Box::pin(async move {
            Ok(Box::new(self.clone())
                as Box<
                    dyn aiperf_results::records::writers::CompletedRecordPermit,
                >)
        })
    }
}

#[tokio::test(flavor = "current_thread")]
async fn completion_rows_wait_for_both_orders_of_ready_and_terminal_without_consuming_live_ingest()
{
    for report_first in [false, true] {
        let capture = capture(false, false);
        let rows = CompletionRows::default();
        capture.configure_completion_records(Rc::new(rows.clone()));
        let turn = super::tests::dag_turn(0, None, None);
        let credit = turn.to_issued_credit(0, 1_010, None);
        let processor = processor(capture.clone());
        processor.on_issue(&credit);
        assert!(capture.reserve_completion_record(turn.uuid, None).await);
        capture.begin(&turn);
        let (delivery, receipt) =
            delivery(ready(&capture, turn.uuid, ReplayTerminalStatus::Completed));
        if report_first {
            capture.accept_report(delivery).unwrap();
            assert!(rows.0.borrow().is_empty());
            processor
                .process(&credit, &outcome(ReplayTerminalStatus::Completed))
                .await
                .unwrap();
        } else {
            processor
                .process(&credit, &outcome(ReplayTerminalStatus::Completed))
                .await
                .unwrap();
            assert!(rows.0.borrow().is_empty());
            capture.accept_report(delivery).unwrap();
        }
        receipt.await.unwrap().unwrap();
        assert_eq!(rows.0.borrow().len(), 1);
        assert!(capture.live_records.borrow().contains_key(&turn.uuid));
        capture.publish_completed_record(&credit);
        assert_eq!(
            rows.0.borrow().len(),
            1,
            "completion delivery is exactly once"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn original_request_window_and_effective_admission_latency_are_distinct_and_single_feed() {
    let capture = capture(true, false);
    let turn = super::tests::dag_turn(0, None, None);
    let credit = turn.to_issued_credit(0, 1_010, None);
    let capture_processor = processor(capture.clone());
    let sampler: SharedWindowSampler = Rc::new(RefCell::new(Box::new(
        aiperf_workloads::adaptive::TumblingWindowSampler::new(1_000),
    )));
    sampler.borrow_mut().ignore_records_started_before(1_150);
    let adaptive = AdaptiveSamplerRecordProcessor {
        source: capture.clone(),
        sampler: sampler.clone(),
    };
    capture_processor.on_issue(&credit);
    adaptive.on_issue(&credit);
    capture.begin(&turn);
    let outcome = capture
        .capture_terminal_dispatch(
            turn.uuid,
            Ok(measured(turn.uuid, ReplayTerminalStatus::Completed)),
        )
        .unwrap();
    capture_processor.process(&credit, &outcome).await.unwrap();
    adaptive.process(&credit, &outcome).await.unwrap();
    adaptive.process(&credit, &outcome).await.unwrap();
    let window = sampler.borrow_mut().take(1_300);
    assert_eq!(
        window.total(),
        1,
        "window membership uses 1180, not issued/admission 1010"
    );
    assert_eq!(window.successful_requests[0].request_latency_ns, 250);
    assert_eq!(
        window.successful_requests[0].output_sequence_length,
        Some(u32::MAX as usize + 17)
    );
    let (delivery, receipt) = delivery(ready(&capture, turn.uuid, ReplayTerminalStatus::Completed));
    capture.accept_report(delivery).unwrap();
    receipt.await.unwrap().unwrap();
    adaptive.process(&credit, &outcome).await.unwrap();
    assert_eq!(
        sampler.borrow_mut().take(1_400).total(),
        0,
        "late enriched report never feeds another window"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn demanded_missing_ingest_fails_but_proven_payload_absence_is_honored() {
    for missing_ingest in [false, true] {
        let capture = capture(false, true);
        let turn = super::tests::dag_turn(0, None, None);
        let credit = turn.to_issued_credit(0, 1_010, None);
        let processor = processor(capture.clone());
        processor.on_issue(&credit);
        capture.begin(&turn);
        let outcome = capture
            .capture_terminal_dispatch(
                turn.uuid,
                Ok(measured(turn.uuid, ReplayTerminalStatus::Failed)),
            )
            .unwrap();
        processor.process(&credit, &outcome).await.unwrap();
        let mut report = ready(&capture, turn.uuid, ReplayTerminalStatus::Failed);
        report.exchange = None;
        report.response = None;
        report.receipt.raw_exchange =
            PayloadReceipt::ObservedAbsent(PayloadAbsenceReason::PreparationFailedWithoutPayload);
        report.receipt.response_capture =
            PayloadReceipt::ObservedAbsent(PayloadAbsenceReason::NoResponseProduced);
        if missing_ingest {
            report.ingest = None;
        }
        let (delivery, receipt) = delivery(report);
        assert_eq!(capture.accept_report(delivery).is_err(), missing_ingest);
        assert_eq!(receipt.await.unwrap().is_err(), missing_ingest);
        assert!(capture.outputs.borrow().is_empty());
        assert!(capture.raw_exchanges.borrow().is_empty());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn duplicate_ready_revokes_capture_without_staging_another_row() {
    let capture = capture(false, false);
    let turn = super::tests::dag_turn(0, None, None);
    let credit = turn.to_issued_credit(0, 1_010, None);
    processor(capture.clone()).on_issue(&credit);
    capture.begin(&turn);
    let first = ready(&capture, turn.uuid, ReplayTerminalStatus::Completed);
    let duplicate = ready(&capture, turn.uuid, ReplayTerminalStatus::Completed);
    let (first, first_receipt) = delivery(first);
    capture.accept_report(first).unwrap();
    let (duplicate, duplicate_receipt) = delivery(duplicate);
    assert!(capture.accept_report(duplicate).is_err());
    assert_eq!(
        first_receipt.await.unwrap(),
        Err(RequestReportError::InvalidLifecycle)
    );
    assert_eq!(
        duplicate_receipt.await.unwrap(),
        Err(RequestReportError::InvalidLifecycle)
    );
    assert!(capture.live_records.borrow().is_empty());
    assert!(capture.outputs.borrow().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn lost_phase_owner_is_failed_and_reconciled_in_both_ready_orders() {
    for report_first in [false, true] {
        let capture = capture(true, false);
        let turn = super::tests::dag_turn(0, None, None);
        let credit = turn.to_issued_credit(0, 1_010, None);
        processor(capture.clone()).on_issue(&credit);
        capture.begin(&turn);
        let (delivery, receipt) =
            delivery(ready(&capture, turn.uuid, ReplayTerminalStatus::Completed));
        if report_first {
            capture.accept_report(delivery).unwrap();
            assert!(capture.abandon_unjoined_reports().is_err());
        } else {
            assert!(capture.abandon_unjoined_reports().is_err());
            capture.accept_report(delivery).unwrap();
        }
        receipt.await.unwrap().unwrap();
        assert!(capture.report_slots.borrow().is_empty());
        assert!(capture.outputs.borrow().is_empty());
        assert!(capture.live_records.borrow().is_empty());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn outer_execution_error_does_not_claim_nonacceptance_or_fabricate_a_row() {
    let capture = capture(true, false);
    let turn = super::tests::dag_turn(0, None, None);
    let credit = turn.to_issued_credit(0, 1_010, None);
    let processor = processor(capture.clone());
    processor.on_issue(&credit);
    capture.begin(&turn);
    assert!(
        capture
            .capture_terminal_dispatch(turn.uuid, Err(anyhow!("execution delivery failed")))
            .is_err()
    );
    assert!(
        processor
            .process(&credit, &outcome(ReplayTerminalStatus::Failed))
            .await
            .is_err()
    );
    let (delivery, receipt) = delivery(ready(&capture, turn.uuid, ReplayTerminalStatus::Completed));
    capture.accept_report(delivery).unwrap();
    receipt.await.unwrap().unwrap();
    assert!(capture.take_streamed().1.is_empty());
    assert!(capture.live_records.borrow().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn delayed_ready_keeps_its_owning_live_phase_after_the_next_phase_starts() {
    use crate::capture::live_streaming::LiveResultsSink;
    use {
        crate::capture::execute::live_fanout::LiveFanout,
        crate::capture::execute::sharded_live::ShardLiveHandle,
    };
    use {
        aiperf_workloads::timing::PhaseConfig, aiperf_workloads::timing::PhaseLifecycle,
        aiperf_workloads::timing::PhaseObserver, aiperf_workloads::timing::PhaseProgress,
        aiperf_workloads::timing::PhaseStats, aiperf_workloads::timing::StopConfig,
    };

    #[derive(Default)]
    struct ArtifactPhases(RefCell<Vec<Option<usize>>>);
    impl LiveResultsSink for ArtifactPhases {
        fn emit_record(&self, record: &CapturedRecord) {
            self.emit_ingest(&record.ingest);
        }
        fn emit_ingest(&self, ingest: &RecordIngest) {
            self.0.borrow_mut().push(ingest.phase_index);
        }
        fn emit_phase(&self, _: &PhaseStats, _: i64, _: i64) {}
    }

    for fold in [false, true] {
        for (execution_index, authored_index, kind) in [
            (0, Some(0), PhaseKind::Profiling),
            (1, Some(0), PhaseKind::Profiling),
            (0, None, PhaseKind::Warmup),
        ] {
            for report_before_next_phase in [false, true] {
                let capture = capture(fold, false);
                let clock = capture.clock.clone();
                let artifacts = Rc::new(ArtifactPhases::default());
                let (sender, mut updates) = tokio::sync::mpsc::unbounded_channel();
                let handle = ShardLiveHandle::new(
                    0,
                    clock.clone(),
                    std::time::Duration::ZERO,
                    0,
                    sender,
                    aiperf_core::model::metrics::capabilities::Capabilities::all(),
                    None,
                );
                let fanout = Rc::new(LiveFanout::new(
                    Some(artifacts.clone()),
                    None,
                    None,
                    None,
                    Some(handle),
                    None,
                    clock.clone(),
                    0,
                ));
                let phase = |name: &str, index, kind| {
                    let config =
                        PhaseConfig::new(name, kind, StopConfig::default()).with_phase_index(index);
                    let mut lifecycle = PhaseLifecycle::new(clock.clone(), &config);
                    lifecycle.start().unwrap();
                    let stats =
                        PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
                    (config, stats)
                };
                let (first_config, first_stats) = phase("first", execution_index, kind);
                fanout.on_phase_start(&first_config, first_stats);
                let mut processor = processor(capture.clone());
                processor.phase = match kind {
                    PhaseKind::Warmup => MetricsPhase::Warmup,
                    PhaseKind::Profiling => MetricsPhase::Profiling,
                };
                processor.identity.phase_index = execution_index;
                processor.identity.authored_phase_index = authored_index;
                processor.identity.phase_name = "first".into();
                processor.identity.phase_kind = kind;
                processor.identity.profiling_index = (kind == PhaseKind::Profiling).then_some(0);
                processor.fanout = Some(fanout.clone());
                let mut turn = super::tests::dag_turn(0, None, None);
                turn.credit_phase = match kind {
                    PhaseKind::Warmup => aiperf_core::model::exchange::credit::CreditPhase::Warmup,
                    PhaseKind::Profiling => {
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling
                    }
                };
                let credit = turn.to_issued_credit(0, 1_010, None);
                processor.on_issue(&credit);
                capture.begin(&turn);
                let outcome = capture
                    .capture_terminal_dispatch(
                        turn.uuid,
                        Ok(measured(turn.uuid, ReplayTerminalStatus::Completed)),
                    )
                    .unwrap();
                processor.process(&credit, &outcome).await.unwrap();
                let (delivery, receipt) =
                    delivery(ready(&capture, turn.uuid, ReplayTerminalStatus::Completed));
                if report_before_next_phase {
                    capture.accept_report(delivery).unwrap();
                    receipt.await.unwrap().unwrap();
                    let (config, stats) =
                        phase("second", execution_index + 1, PhaseKind::Profiling);
                    fanout.on_phase_start(&config, stats);
                } else {
                    let (config, stats) =
                        phase("second", execution_index + 1, PhaseKind::Profiling);
                    fanout.on_phase_start(&config, stats);
                    capture.accept_report(delivery).unwrap();
                    receipt.await.unwrap().unwrap();
                }
                let mut latest = None;
                while let Ok(update) = updates.try_recv() {
                    latest = Some(update);
                }
                let facts = latest.unwrap().facts;
                assert_eq!(
                    facts
                        .records
                        .get(&execution_index)
                        .map(|counters| counters.success),
                    Some(1)
                );
                assert_eq!(
                    facts
                        .records
                        .get(&(execution_index + 1))
                        .map_or(0, |counters| counters.success),
                    0
                );
                assert_eq!(
                    *artifacts.0.borrow(),
                    vec![authored_index],
                    "same fanout must preserve artifact authored identity"
                );
            }
        }
    }
}

#[test]
fn accepted_error_retains_original_terminal_and_start_with_no_report_sidecar() {
    let capture = capture(false, false);
    let uuid = Uuid::new_v4();
    let mut measured = measured(uuid, ReplayTerminalStatus::Failed);
    measured.result = Err(std::io::Error::other("original operation error").into());
    let error = capture
        .capture_terminal_dispatch(uuid, Ok(measured))
        .unwrap_err();
    let frozen = error
        .downcast_ref::<aiperf_workloads::scheduling::scheduled::OperationDispatchFailure>()
        .unwrap();
    assert_eq!((frozen.start_ns, frozen.end_ns), (1_180, 1_280));
    assert_eq!(frozen.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(error.to_string(), "original operation error");
    assert!(
        error.downcast_ref::<std::io::Error>().is_some(),
        "frozen timing context must preserve typed primary errors"
    );
}
