// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Demand-aware report completion independent of operation delivery.

use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::{ModelResponseMetadata, RequestRecord};
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::request_execution::dispatch::{
    CountReceipt, IngestDemand, IngestReceipt, MeasuredContext, NativeTokenObservation,
    OperationSettlement, PayloadReceipt, PendingRequestReport, RawRequestExchange, ReportPayload,
    ReportResponseCapture, RequestReportError, RequestTokenCounts,
};
use aiperf_core::request_execution::measure::{
    begin_measured_request, complete_request_report, freeze_request_report,
    reconcile_failed_request_report,
};
use aiperf_results::metrics::observer::NativeMetricsObserver;
use std::rc::Rc;
use std::sync::Arc;
use uuid::Uuid;
use {
    aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata,
    aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata,
};
use {
    aiperf_core::request_execution::dispatch::OperationControlPolicy,
    aiperf_core::request_execution::dispatch::ReportDemand,
};
use {
    aiperf_core::request_execution::token_accounting::RecordTokenAccounting,
    aiperf_core::request_execution::token_accounting::RecordTokenCounts,
};

fn setup(
    ingest: IngestDemand,
    raw_exchange: bool,
    response_capture: bool,
) -> (Rc<SimClock>, NativeMetricsObserver, PendingRequestReport) {
    let clock = Rc::new(SimClock::new());
    clock.advance_to(1_000);
    let observer = if ingest == IngestDemand::None {
        NativeMetricsObserver::new_aggregate_only(clock.clone(), 1_000, MetricsConfig::default())
    } else {
        NativeMetricsObserver::new(clock.clone(), 1_000, MetricsConfig::default())
    };
    let policy = OperationControlPolicy {
        context_overflow_substrings: Arc::from(["custom-overflow".to_string()]),
        classify_context_overflow: |message, needles| {
            message.is_some_and(|message| needles.iter().any(|needle| message.contains(needle)))
        },
    };
    let demand = ReportDemand {
        ingest,
        raw_exchange,
        response_capture,
    };
    let uuid = Uuid::from_u128(2817);
    begin_measured_request(
        &observer,
        uuid,
        &MeasuredContext {
            credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            arrival_ns: 17,
            input_length: 1,
            requested_output_length: 2,
            metadata: RequestMetricMetadata {
                use_server_token_count: Some(false),
                ..Default::default()
            },
            report: demand,
            control_policy: policy.clone(),
        },
    );
    let pending = PendingRequestReport::new(uuid, demand, policy);
    (clock, observer, pending)
}

fn settlement() -> OperationSettlement {
    OperationSettlement {
        terminal: ReplayTerminalStatus::Failed,
        at_ns: 50,
    }
}

#[tokio::test]
async fn producer_errors_and_cancellation_observation_survive_real_report_completion() {
    use aiperf_core::model::exchange::measure::ErrorDetails;
    use aiperf_core::model::exchange::measure::RequestRecord;
    use aiperf_core::request_execution::dispatch::RawRequestExchange;
    for ingest in [
        IngestDemand::None,
        IngestDemand::Snapshot,
        IngestDemand::Consume,
    ] {
        for raw in [false, true] {
            for observed in [None, Some(0), Some(1_000), Some(1_015)] {
                for (terminal, error) in [
                    (
                        ReplayTerminalStatus::Failed,
                        Some(ErrorDetails::invalid_inference_result(1)),
                    ),
                    (
                        ReplayTerminalStatus::Failed,
                        Some(ErrorDetails::http(503, "provider diagnostic")),
                    ),
                    (
                        ReplayTerminalStatus::Canceled,
                        Some(ErrorDetails::cancelled("policy cancellation")),
                    ),
                    (ReplayTerminalStatus::Failed, None),
                    (ReplayTerminalStatus::Completed, None),
                ] {
                    let (_, observer, mut pending) = setup(ingest, raw, false);
                    let uuid = pending.uuid;
                    observer.on_admit(uuid, 10, 0);
                    if terminal == ReplayTerminalStatus::Completed {
                        observer.on_token(uuid, 18);
                    }
                    pending.error_details = error.clone();
                    pending.freeze_control(error.as_ref()).unwrap();
                    pending.native_response = Some(NativeResponseMetadata {
                        start_ns: Some(1_010),
                        end_ns: Some(1_020),
                        last_content_ns: (terminal == ReplayTerminalStatus::Completed)
                            .then_some(1_018),
                        cancellation_ns: observed,
                        ..Default::default()
                    });
                    if raw {
                        let mut record = RequestRecord::started(1_010);
                        record.end_ns = Some(1_020);
                        record.error = error.clone();
                        record.cancellation_ns = observed;
                        pending
                            .capture_exchange(RawRequestExchange {
                                request_payload: bytes::Bytes::new(),
                                record,
                            })
                            .unwrap();
                    }
                    let original = OperationSettlement {
                        terminal,
                        at_ns: 20,
                    };
                    freeze_request_report(&observer, &mut pending, original).unwrap();
                    let ready = complete_request_report(&observer, &mut pending)
                        .await
                        .unwrap();
                    assert_eq!(ready.settlement, original);
                    assert_eq!(ready.exchange.is_some(), raw);
                    if let Some(exchange) = ready.exchange {
                        assert_eq!(exchange.record.cancellation_ns, observed);
                        assert_eq!(exchange.record.error, error);
                    }
                    assert_eq!(ready.ingest.is_some(), ingest != IngestDemand::None);
                    let row = match ready.ingest {
                        Some(row) => row,
                        None => {
                            let collection = observer.finish_with_records();
                            assert_eq!(collection.records.len(), 1);
                            collection.records.into_iter().next().unwrap().1
                        }
                    };
                    assert_eq!(row.cancellation_observed_ns, observed.map(|at| at - 1_000));
                    assert_eq!(row.error_details, error);
                    assert_eq!(row.canceled, terminal == ReplayTerminalStatus::Canceled);
                    if terminal == ReplayTerminalStatus::Completed {
                        assert!(
                            aiperf_core::model::metrics::outcome::Outcome::of_record(&row)
                                .is_success()
                        );
                    }
                    if ingest == IngestDemand::Snapshot {
                        let snapshot = observer.snapshot_record(uuid, 0).unwrap();
                        assert_eq!(
                            snapshot.cancellation_observed_ns,
                            row.cancellation_observed_ns
                        );
                        assert_eq!(snapshot.error_details, row.error_details);
                    } else if ingest == IngestDemand::Consume {
                        assert!(observer.snapshot_record(uuid, 0).is_none());
                        assert!(observer.finish_with_records().records.is_empty());
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn deferred_native_facts_apply_once_before_freeze_without_restamping_or_narrowing() {
    use aiperf_core::model::exchange::dispatch::ObservedEndpointMetrics;
    use aiperf_core::model::exchange::dispatch::ObservedLoadReport;
    use aiperf_core::model::exchange::dispatch::ObservedSpecDecodeAcceptance;
    use aiperf_core::model::exchange::dispatch::ObservedTokenKind;
    use aiperf_core::model::exchange::dispatch::ObservedUsage;
    use aiperf_core::request_execution::dispatch::DeferredNativeObservations;
    let (clock, observer, mut pending) = setup(IngestDemand::Consume, false, false);
    let uuid = pending.uuid;
    let usage = ObservedUsage {
        prompt_tokens: Some(usize::MAX - 17),
        completion_tokens: Some(usize::MAX - 19),
        total_tokens: None,
        reasoning_tokens: Some(0),
        first_content_chunk_tokens: Some(7),
        first_content_chunk_usage_seen: false,
        prompt_cache_read_tokens: Some(11),
        prompt_cache_write_tokens: Some(0),
        prompt_cache_miss_tokens: None,
        prompt_audio_tokens: Some(13),
        completion_audio_tokens: Some(0),
        accepted_prediction_tokens: Some(17),
        rejected_prediction_tokens: Some(0),
        tool_use_prompt_tokens: Some(19),
        prompt_audio_seconds: Some(0.0),
        output_token_ids_count: Some(23),
        server_error_input: Some(0),
    };
    let load = ObservedLoadReport {
        raw: "bounded-header".into(),
        cpu_utilization: Some(0.0),
        mem_utilization: None,
        application_utilization: Some(0.25),
        rps_fractional: Some(3.0),
        eps: None,
        named_metrics: [("cost".into(), 0.0)].into(),
        utilization: Default::default(),
    };
    let acceptance = ObservedSpecDecodeAcceptance {
        engine: "fixture".into(),
        mean_acceptance_length: 2.0,
        draft_acceptance_rate: 0.5,
        acceptance_histogram: [(1, 3)].into(),
        num_accepted_draft_tokens: 3,
        num_draft_tokens: 6,
        num_spec_steps: 3,
        num_spec_tokens: Some(2),
        completion_tokens: Some(6),
        per_step_accepted: Some(vec![1, 1, 1]),
        per_step_drafted: Some(vec![2, 2, 2]),
    };
    observer.on_admit(uuid, -23, 0);
    pending.set_prepared_single_choice(true).unwrap();
    pending.arm_native_observations().unwrap();
    let baseline = pending.retained_bytes();
    pending
        .stage_native_observations(DeferredNativeObservations {
            usage,
            tokens: vec![
                NativeTokenObservation::Classified {
                    at_ns: -19,
                    kind: ObservedTokenKind::Reasoning,
                },
                NativeTokenObservation::OutputTokens {
                    at_ns: 3,
                    tokens: 5,
                },
                NativeTokenObservation::EmptyContent { at_ns: 7 },
                NativeTokenObservation::Classified {
                    at_ns: 11,
                    kind: ObservedTokenKind::Mixed,
                },
            ],
            endpoint_metrics: ObservedEndpointMetrics {
                num_images: Some(0),
                video_inference_seconds: Some(1.25),
                video_peak_memory_mb: None,
                tool_call_count: Some(2),
                tool_payload_tokens: Some(0),
            },
            load_report: Some(load.clone()),
            spec_decode_acceptance: Some(acceptance.clone()),
            spec_decode_zero_step: false,
        })
        .unwrap();
    assert!(pending.retained_bytes() > baseline);
    let before = observer.request_scalars(uuid).unwrap();
    assert_eq!(
        before.token_frame_count, 0,
        "staging has no observer side effect"
    );
    assert_eq!(before.usage, ObservedUsage::default());
    pending.freeze_control(None).unwrap();
    pending.native_response = Some(NativeResponseMetadata {
        start_ns: Some(977),
        end_ns: Some(1_050),
        last_content_ns: Some(1_011),
        ..Default::default()
    });
    let original = OperationSettlement {
        terminal: ReplayTerminalStatus::Completed,
        at_ns: 50,
    };
    clock.advance_to(99_000);
    let frozen = freeze_request_report(&observer, &mut pending, original)
        .unwrap()
        .unwrap();
    assert_eq!(frozen.dispatch_start_ns, Some(-23));
    assert_eq!(frozen.first_token_ns, Some(-19));
    assert_eq!(frozen.last_token_ns, Some(11));
    assert_eq!(
        frozen.token_frame_count, 4,
        "ID chunk is one frame; empty content retains its arrival"
    );
    assert_eq!(frozen.usage, usage);
    assert_eq!(pending.retained_bytes(), baseline);
    assert!(!observer.is_response_settled(uuid));
    assert_eq!(
        freeze_request_report(&observer, &mut pending, original).unwrap(),
        Some(frozen)
    );
    let ready = complete_request_report(&observer, &mut pending)
        .await
        .unwrap();
    let row = ready.ingest.unwrap();
    assert_eq!(
        (row.start_ns, row.end_ns, row.last_content_ns),
        (-23, 50, Some(11))
    );
    assert_eq!(
        (
            row.first_token_ns,
            row.second_token_ns,
            row.first_output_token_ns
        ),
        (Some(-19), Some(3), Some(3))
    );
    assert_eq!((row.last_token_ns, row.token_frame_count), (Some(11), 4));
    assert_eq!(row.gaps_ns, vec![22, 4, 4]);
    assert_eq!(
        row.usage.prompt_tokens,
        usage.prompt_tokens.map(|n| n as u64)
    );
    assert_eq!(
        row.usage.completion_tokens,
        usage.completion_tokens.map(|n| n as u64)
    );
    assert_eq!(row.usage.total_tokens, None);
    assert_eq!(row.usage.reasoning_tokens, Some(0));
    assert_eq!(row.usage.prompt_cache_read_tokens, Some(11));
    assert_eq!(row.usage.prompt_cache_write_tokens, Some(0));
    assert_eq!(row.usage.prompt_cache_miss_tokens, None);
    assert_eq!(row.usage.prompt_audio_tokens, Some(13));
    assert_eq!(row.usage.completion_audio_tokens, Some(0));
    assert_eq!(row.usage.accepted_prediction_tokens, Some(17));
    assert_eq!(row.usage.rejected_prediction_tokens, Some(0));
    assert_eq!(row.usage.tool_use_prompt_tokens, Some(19));
    assert_eq!(row.usage.prompt_audio_seconds, Some(0.0));
    assert_eq!(row.tokens.first_content_chunk_tokens, Some(7));
    assert_eq!(row.tokens.output_token_ids_count, Some(23));
    assert_eq!(row.num_images, Some(0));
    assert_eq!(row.video_inference_seconds, Some(1.25));
    assert_eq!(row.video_peak_memory_mb, None);
    assert_eq!(row.tool_call_count, Some(2));
    assert_eq!(row.tool_payload_tokens, Some(0));
    assert_eq!(row.load_report, Some(load));
    assert_eq!(row.spec_decode_acceptance, Some(acceptance));
    assert!(!row.spec_decode_zero_step);
    reconcile_failed_request_report(&observer, &mut pending).unwrap();
    assert!(observer.request_scalars(uuid).is_none());
    assert_eq!(clock.scheduled_count(), 0);
}

#[tokio::test]
async fn failed_report_reconciles_deferred_native_facts_before_original_terminal_once() {
    use aiperf_core::model::exchange::dispatch::ObservedUsage;
    use aiperf_core::request_execution::dispatch::DeferredNativeObservations;
    for terminal in [
        ReplayTerminalStatus::Completed,
        ReplayTerminalStatus::Failed,
        ReplayTerminalStatus::Canceled,
    ] {
        let (_, observer, mut pending) = setup(IngestDemand::Snapshot, false, false);
        let uuid = pending.uuid;
        pending.arm_native_observations().unwrap();
        pending
            .stage_native_observations(DeferredNativeObservations {
                usage: ObservedUsage {
                    prompt_tokens: Some(0),
                    ..Default::default()
                },
                tokens: vec![NativeTokenObservation::OutputTokens {
                    at_ns: 31,
                    tokens: 5,
                }],
                spec_decode_zero_step: true,
                ..Default::default()
            })
            .unwrap();
        pending.native_response = Some(NativeResponseMetadata {
            start_ns: Some(1_023),
            end_ns: Some(1_050),
            ..Default::default()
        });
        pending.freeze_control(None).unwrap();
        let original = OperationSettlement {
            terminal,
            at_ns: 50,
        };
        pending.freeze_settlement(original).unwrap();
        pending.latch_report_error(RequestReportError::DeliveryClosed);
        assert_eq!(
            complete_request_report(&observer, &mut pending)
                .await
                .unwrap_err(),
            RequestReportError::DeliveryClosed
        );
        reconcile_failed_request_report(&observer, &mut pending).unwrap();
        reconcile_failed_request_report(&observer, &mut pending).unwrap();
        let row = observer.snapshot_record(uuid, 0).unwrap();
        assert_eq!(
            (
                row.start_ns,
                row.end_ns,
                row.first_token_ns,
                row.token_frame_count
            ),
            (23, 50, Some(31), 1)
        );
        assert_eq!(row.usage.prompt_tokens, Some(0));
        assert_eq!(row.usage.total_tokens, None);
        assert_eq!(row.tokens.output, Some(5));
        assert!(row.spec_decode_zero_step);
        assert!(row.spec_decode_acceptance.is_none());
        assert!(row.load_report.is_none());
        assert_eq!(row.canceled, terminal == ReplayTerminalStatus::Canceled);
        assert_eq!(row.errored, terminal == ReplayTerminalStatus::Failed);
        assert_eq!(pending.settlement, Some(original));
    }
}

#[tokio::test]
async fn partial_live_error_or_panic_preserves_completed_control_without_scalar_authority() {
    use aiperf_core::request_execution::dispatch::DeferredNativeObservations;
    for panics in [false, true] {
        let (clock, observer, mut pending) = setup(IngestDemand::Snapshot, false, false);
        let uuid = pending.uuid;
        pending.arm_native_observations().unwrap();
        pending.begin_native_observations().unwrap();
        let reduction = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            observer.on_token(uuid, 31);
            if panics {
                panic!("partial live reduction");
            }
            Err::<(), _>(std::io::Error::from(std::io::ErrorKind::InvalidData))
        }));
        assert!(if panics {
            reduction.is_err()
        } else {
            reduction.unwrap().is_err()
        });
        assert!(!pending.can_stage_native_observations());
        pending.native_response = Some(NativeResponseMetadata {
            start_ns: Some(1_023),
            end_ns: Some(1_050),
            ..Default::default()
        });
        pending.freeze_control(None).unwrap();
        let original = OperationSettlement {
            terminal: ReplayTerminalStatus::Completed,
            at_ns: 50,
        };
        clock.advance_to(99_000);
        for _ in 0..2 {
            assert_eq!(
                freeze_request_report(&observer, &mut pending, original).unwrap(),
                None
            );
            assert_eq!(pending.settlement, Some(original));
            assert!(!pending.control.unwrap().context_overflow);
        }
        assert_eq!(
            pending.report_error(),
            Some(&RequestReportError::InvalidLifecycle)
        );
        assert_eq!(
            pending.stage_native_observations(DeferredNativeObservations::default()),
            Err(RequestReportError::InvalidLifecycle)
        );
        assert_eq!(
            complete_request_report(&observer, &mut pending)
                .await
                .unwrap_err(),
            RequestReportError::InvalidLifecycle
        );
        assert!(!pending.can_stage_native_observations());
        reconcile_failed_request_report(&observer, &mut pending).unwrap();
        let row = observer.snapshot_record(uuid, 0).unwrap();
        assert_eq!(
            (
                row.start_ns,
                row.end_ns,
                row.first_token_ns,
                row.token_frame_count
            ),
            (23, 50, Some(31), 1)
        );
        assert!(!row.errored && !row.canceled);
        assert_eq!(clock.scheduled_count(), 0);
    }
}

#[tokio::test]
async fn rejected_unregistered_native_recovery_never_exposes_a_partial_prefix() {
    use aiperf_core::request_execution::dispatch::DeferredNativeObservations;
    for transition in 0..4 {
        let (_, observer, mut pending) = setup(IngestDemand::Snapshot, false, false);
        let uuid = pending.uuid;
        observer.on_token(uuid, 31);
        pending.latch_report_error(RequestReportError::DeliveryClosed);
        let rejected = match transition {
            0 => pending.stage_native_observations(DeferredNativeObservations::default()),
            1 => pending.begin_native_observations(),
            2 => pending.finish_native_observations(),
            _ => Err(pending.reject_native_observations()),
        };
        assert_eq!(rejected, Err(RequestReportError::InvalidLifecycle));
        assert!(!pending.can_stage_native_observations());
        assert_eq!(
            pending.arm_native_observations(),
            Err(RequestReportError::InvalidLifecycle)
        );
        pending.freeze_control(None).unwrap();
        pending.native_response = Some(NativeResponseMetadata {
            start_ns: Some(1_023),
            end_ns: Some(1_050),
            ..Default::default()
        });
        let original = OperationSettlement {
            terminal: ReplayTerminalStatus::Completed,
            at_ns: 50,
        };
        for _ in 0..2 {
            assert_eq!(
                freeze_request_report(&observer, &mut pending, original).unwrap(),
                None
            );
            assert_eq!(pending.settlement, Some(original));
            assert!(!pending.control.unwrap().context_overflow);
            assert_eq!(
                pending.report_error(),
                Some(&RequestReportError::DeliveryClosed)
            );
        }
        assert_eq!(
            complete_request_report(&observer, &mut pending)
                .await
                .unwrap_err(),
            RequestReportError::DeliveryClosed
        );
        assert!(!pending.can_stage_native_observations());
        assert!(pending.native_response.is_none());
        reconcile_failed_request_report(&observer, &mut pending).unwrap();
        reconcile_failed_request_report(&observer, &mut pending).unwrap();
        let row = observer.snapshot_record(uuid, 0).unwrap();
        assert_eq!(
            (
                row.start_ns,
                row.end_ns,
                row.first_token_ns,
                row.token_frame_count
            ),
            (23, 50, Some(31), 1)
        );
        assert!(!row.errored && !row.canceled);
    }
}

#[tokio::test]
async fn explicit_recovery_rejection_withholds_empty_armed_scalar_authority() {
    for prior_error in [false, true] {
        let (_, observer, mut pending) = setup(IngestDemand::Snapshot, false, false);
        let uuid = pending.uuid;
        pending.arm_native_observations().unwrap();
        assert_eq!(observer.request_scalars(uuid).unwrap().token_frame_count, 0);
        if prior_error {
            pending.latch_report_error(RequestReportError::DeliveryClosed);
        }
        let expected = if prior_error {
            RequestReportError::DeliveryClosed
        } else {
            RequestReportError::InvalidLifecycle
        };
        assert_eq!(
            pending.reject_native_observations(),
            RequestReportError::InvalidLifecycle
        );
        assert_eq!(
            pending.reject_native_observations(),
            RequestReportError::InvalidLifecycle
        );
        assert_eq!(pending.report_error(), Some(&expected));
        assert!(!pending.can_stage_native_observations());
        pending.freeze_control(None).unwrap();
        pending.native_response = Some(NativeResponseMetadata {
            start_ns: Some(1_023),
            end_ns: Some(1_050),
            ..Default::default()
        });
        let original = OperationSettlement {
            terminal: ReplayTerminalStatus::Completed,
            at_ns: 50,
        };
        for _ in 0..2 {
            assert_eq!(
                freeze_request_report(&observer, &mut pending, original).unwrap(),
                None
            );
            assert_eq!(pending.settlement, Some(original));
            assert!(!pending.control.unwrap().context_overflow);
        }
        assert_eq!(
            complete_request_report(&observer, &mut pending)
                .await
                .unwrap_err(),
            expected
        );
        reconcile_failed_request_report(&observer, &mut pending).unwrap();
        let row = observer.snapshot_record(uuid, 0).unwrap();
        assert_eq!(
            (
                row.start_ns,
                row.end_ns,
                row.first_token_ns,
                row.token_frame_count
            ),
            (23, 50, None, 0)
        );
        assert!(!row.errored && !row.canceled);
    }
}

#[tokio::test]
async fn rejected_recovery_preserves_already_staged_or_emitted_native_authority() {
    use aiperf_core::request_execution::dispatch::DeferredNativeObservations;
    for live in [false, true] {
        let (_, observer, mut pending) = setup(IngestDemand::Snapshot, false, false);
        let uuid = pending.uuid;
        pending.arm_native_observations().unwrap();
        if live {
            pending.begin_native_observations().unwrap();
            observer.on_output_tokens(uuid, 31, 5);
            pending.finish_native_observations().unwrap();
        } else {
            pending
                .stage_native_observations(DeferredNativeObservations {
                    tokens: vec![NativeTokenObservation::OutputTokens {
                        at_ns: 31,
                        tokens: 5,
                    }],
                    ..Default::default()
                })
                .unwrap();
        }
        assert_eq!(
            pending.stage_native_observations(DeferredNativeObservations::default()),
            Err(RequestReportError::InvalidLifecycle)
        );
        assert_eq!(
            pending.reject_native_observations(),
            RequestReportError::InvalidLifecycle
        );
        pending.freeze_control(None).unwrap();
        let original = OperationSettlement {
            terminal: ReplayTerminalStatus::Completed,
            at_ns: 50,
        };
        for _ in 0..2 {
            let scalars = freeze_request_report(&observer, &mut pending, original)
                .unwrap()
                .unwrap();
            assert_eq!(
                (scalars.first_token_ns, scalars.token_frame_count),
                (Some(31), 1)
            );
        }
        assert_eq!(
            complete_request_report(&observer, &mut pending)
                .await
                .unwrap_err(),
            RequestReportError::InvalidLifecycle
        );
        let row = observer.snapshot_record(uuid, 0).unwrap();
        assert_eq!((row.token_frame_count, row.tokens.output), (1, Some(5)));
        assert!(!row.errored && !row.canceled);
    }
}

#[tokio::test]
async fn rejected_nonfinite_native_facts_do_not_offer_empty_scalar_authority() {
    use aiperf_core::model::exchange::dispatch::ObservedUsage;
    use aiperf_core::request_execution::dispatch::DeferredNativeObservations;
    let (_, observer, mut pending) = setup(IngestDemand::Snapshot, false, false);
    pending.arm_native_observations().unwrap();
    assert_eq!(
        pending.stage_native_observations(DeferredNativeObservations {
            usage: ObservedUsage {
                prompt_audio_seconds: Some(f64::NAN),
                ..Default::default()
            },
            ..Default::default()
        }),
        Err(RequestReportError::InvalidLifecycle)
    );
    pending.freeze_control(None).unwrap();
    let original = OperationSettlement {
        terminal: ReplayTerminalStatus::Completed,
        at_ns: 50,
    };
    assert_eq!(
        freeze_request_report(&observer, &mut pending, original).unwrap(),
        None
    );
    assert_eq!(pending.settlement, Some(original));
    assert_eq!(
        complete_request_report(&observer, &mut pending)
            .await
            .unwrap_err(),
        RequestReportError::InvalidLifecycle
    );
    assert!(!pending.can_stage_native_observations());
}

#[tokio::test]
async fn completed_live_native_trace_is_not_replayed_and_first_report_error_survives_cleanup() {
    let (_, observer, mut pending) = setup(IngestDemand::Snapshot, false, false);
    let uuid = pending.uuid;
    pending.arm_native_observations().unwrap();
    pending.begin_native_observations().unwrap();
    observer.on_output_tokens(uuid, 31, 5);
    pending.finish_native_observations().unwrap();
    pending.freeze_control(None).unwrap();
    let original = OperationSettlement {
        terminal: ReplayTerminalStatus::Completed,
        at_ns: 50,
    };
    assert_eq!(
        freeze_request_report(&observer, &mut pending, original)
            .unwrap()
            .unwrap()
            .token_frame_count,
        1
    );
    let row = complete_request_report(&observer, &mut pending)
        .await
        .unwrap()
        .ingest
        .unwrap();
    assert_eq!((row.token_frame_count, row.tokens.output), (1, Some(5)));

    let (_, observer, mut partial) = setup(IngestDemand::Snapshot, false, false);
    partial.arm_native_observations().unwrap();
    partial.begin_native_observations().unwrap();
    observer.on_token(partial.uuid, 31);
    partial.freeze_control(None).unwrap();
    partial.freeze_settlement(original).unwrap();
    partial.latch_report_error(RequestReportError::DeliveryClosed);
    assert_eq!(
        complete_request_report(&observer, &mut partial)
            .await
            .unwrap_err(),
        RequestReportError::DeliveryClosed
    );
    assert_eq!(
        partial.report_error(),
        Some(&RequestReportError::DeliveryClosed)
    );
    assert!(!partial.can_stage_native_observations());
}

#[tokio::test]
async fn report_uses_original_terminal_and_counts_after_operation_freeze() {
    let (clock, observer, mut pending) = setup(IngestDemand::Consume, false, false);
    pending.freeze_control(None).unwrap();
    let accounting = RecordTokenAccounting::endpoint(
        Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer),
        false,
    );
    pending.counts = RequestTokenCounts::Pending(accounting.prepare(
        clock.as_ref(),
        pending.uuid,
        Some(&ModelResponseMetadata {
            content: Some("hello".into()),
            ..Default::default()
        }),
        None,
    ));
    let observations = freeze_request_report(&observer, &mut pending, settlement())
        .unwrap()
        .unwrap();
    assert_eq!(observations.credit_issued_ns, 17);
    assert!(!observer.is_response_settled(pending.uuid));
    clock.advance_to(99_000);
    let ready = complete_request_report(&observer, &mut pending)
        .await
        .unwrap();
    let ingest = ready.ingest.unwrap();
    assert_eq!(ready.settlement, settlement());
    assert_eq!(ingest.end_ns, 50);
    assert_eq!(ingest.tokens.output, Some(5));
    assert!(ingest.errored);
    assert!(ingest.error_details.is_none());
    assert_eq!(ready.receipt.counts, CountReceipt::Processed);
    assert_eq!(ready.receipt.ingest, IngestReceipt::Consumed);
    assert_eq!(clock.scheduled_count(), 0);
}

#[tokio::test]
async fn aggregate_none_never_requires_a_reclaimed_lookup() {
    let (_, observer, mut pending) = setup(IngestDemand::None, false, false);
    pending.freeze_control(None).unwrap();
    pending.native_response = Some(NativeResponseMetadata {
        start_ns: Some(1_023),
        end_ns: Some(1_050),
        ..Default::default()
    });
    let uuid = pending.uuid;
    freeze_request_report(&observer, &mut pending, settlement()).unwrap();
    let ready = complete_request_report(&observer, &mut pending)
        .await
        .unwrap();
    assert!(observer.request_scalars(uuid).is_none());
    assert!(ready.ingest.is_none());
    assert_eq!(ready.receipt.ingest, IngestReceipt::NotRequested);
    assert_eq!(ready.receipt.raw_exchange, PayloadReceipt::NotRequested);
    assert_eq!(ready.receipt.response_capture, PayloadReceipt::NotRequested);
}

#[tokio::test]
async fn requested_ingest_does_not_accept_a_missing_native_row() {
    let (_, observer, mut pending) = setup(IngestDemand::Consume, false, false);
    pending.freeze_control(None).unwrap();
    freeze_request_report(&observer, &mut pending, settlement()).unwrap();
    observer.on_terminal_at(pending.uuid, settlement().terminal, settlement().at_ns);
    observer.drain_terminal_record(pending.uuid, 0).unwrap();
    assert_eq!(
        complete_request_report(&observer, &mut pending)
            .await
            .unwrap_err(),
        RequestReportError::MissingRequestedIngest
    );
}

#[tokio::test]
async fn missing_requested_payload_fails_without_consuming_the_native_row() {
    for (raw, response, expected) in [
        (true, false, RequestReportError::MissingRequestedExchange),
        (false, true, RequestReportError::MissingRequestedResponse),
    ] {
        let (_, observer, mut pending) = setup(IngestDemand::Consume, raw, response);
        let uuid = pending.uuid;
        pending.freeze_control(None).unwrap();
        freeze_request_report(&observer, &mut pending, settlement()).unwrap();
        assert_eq!(
            complete_request_report(&observer, &mut pending)
                .await
                .unwrap_err(),
            expected
        );
        assert!(observer.drain_terminal_record(uuid, 0).is_some());
    }
}

#[tokio::test]
async fn frozen_overflow_survives_redaction_without_raw_or_chat_capture() {
    let (_, observer, mut pending) = setup(IngestDemand::Snapshot, false, false);
    let error = aiperf_core::model::exchange::measure::ErrorDetails::http(
        400,
        "https://example.test/path?token=custom-overflow",
    );
    pending.freeze_control(Some(&error)).unwrap();
    pending.error_details = Some(error.into_redacted());
    let observations = freeze_request_report(&observer, &mut pending, settlement()).unwrap();
    assert!(observations.is_some());
    let ready = complete_request_report(&observer, &mut pending)
        .await
        .unwrap();
    assert!(ready.control.context_overflow);
    let ingest = ready.ingest.unwrap();
    assert!(ingest.context_overflow);
    assert!(
        !ingest
            .error_details
            .unwrap()
            .message
            .contains("custom-overflow")
    );
}

#[tokio::test]
async fn unresolved_control_is_not_defaulted_to_success_or_false() {
    let (_, observer, mut pending) = setup(IngestDemand::None, false, false);
    assert_eq!(
        freeze_request_report(&observer, &mut pending, settlement()),
        Err(RequestReportError::InvalidLifecycle)
    );
    assert_eq!(
        complete_request_report(&observer, &mut pending)
            .await
            .unwrap_err(),
        RequestReportError::InvalidLifecycle
    );
}

#[tokio::test]
async fn unclassified_completed_operation_keeps_original_native_facts_and_pending_custody() {
    let (clock, observer, mut pending) = setup(IngestDemand::Snapshot, true, false);
    let uuid = pending.uuid;
    observer.on_admit(uuid, 23, 0);
    observer.on_token(uuid, 31);
    pending.native_response = Some(NativeResponseMetadata {
        start_ns: Some(1_023),
        end_ns: Some(1_050),
        ..Default::default()
    });
    pending
        .capture_exchange(RawRequestExchange {
            request_payload: bytes::Bytes::from_static(b"body"),
            record: RequestRecord::started(1_023),
        })
        .unwrap();
    let original = OperationSettlement {
        terminal: ReplayTerminalStatus::Completed,
        ..settlement()
    };
    pending.freeze_settlement(original).unwrap();
    clock.advance_to(99_000);
    assert_eq!(
        complete_request_report(&observer, &mut pending)
            .await
            .unwrap_err(),
        RequestReportError::InvalidLifecycle
    );
    assert!(pending.control.is_none());
    assert_eq!(pending.settlement, Some(original));
    let ReportPayload::Captured(exchange) = pending.exchange() else {
        panic!("original exchange remains captured")
    };
    assert_eq!(exchange.request_payload.as_ref(), b"body");
    reconcile_failed_request_report(&observer, &mut pending).unwrap();
    let row = observer.snapshot_record(uuid, 0).unwrap();
    assert!(!row.errored);
    assert!(!row.canceled);
    assert_eq!(row.start_ns, 23);
    assert_eq!(row.end_ns, 50);
    assert_eq!(row.first_token_ns, Some(31));
    assert_eq!(
        complete_request_report(&observer, &mut pending)
            .await
            .unwrap_err(),
        RequestReportError::InvalidLifecycle
    );
}

#[tokio::test]
async fn failure_reconciliation_after_successful_consume_does_not_restore_or_repeat_native_records()
{
    let (_, observer, mut pending) = setup(IngestDemand::Consume, false, false);
    pending.freeze_control(None).unwrap();
    freeze_request_report(&observer, &mut pending, settlement()).unwrap();
    let ready = complete_request_report(&observer, &mut pending)
        .await
        .unwrap();
    assert!(ready.ingest.is_some());
    reconcile_failed_request_report(&observer, &mut pending).unwrap();
    reconcile_failed_request_report(&observer, &mut pending).unwrap();
    assert!(observer.request_scalars(pending.uuid).is_none());
    assert_eq!(observer.record_counts(), (1, 0));
    assert!(observer.finish_with_records().records.is_empty());
}

#[tokio::test]
async fn required_ready_counts_are_emitted_once_and_best_effort_absence_is_processed() {
    let (clock, observer, mut pending) = setup(IngestDemand::Consume, false, false);
    let accounting = RecordTokenAccounting::endpoint(
        Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer),
        false,
    );
    let counts = accounting
        .prepare(clock.as_ref(), pending.uuid, None, None)
        .resolve_required()
        .await
        .unwrap();
    assert_eq!(counts, RecordTokenCounts::default());
    pending.counts = RequestTokenCounts::Ready(counts);
    pending.freeze_control(None).unwrap();
    freeze_request_report(&observer, &mut pending, settlement()).unwrap();
    let ready = complete_request_report(&observer, &mut pending)
        .await
        .unwrap();
    assert_eq!(ready.receipt.counts, CountReceipt::Processed);
    assert_eq!(clock.scheduled_count(), 0);
}

#[tokio::test]
async fn report_count_failure_does_not_reclassify_the_completed_operation() {
    struct PanickingInput;
    impl aiperf_core::request_execution::token_accounting::InputTokenCounter for PanickingInput {
        fn count_sent_input_tokens(
            &self,
            _: Uuid,
            _: &dyn aiperf_core::request_execution::token_accounting::SentRequestInputs,
            _: usize,
        ) -> Option<usize> {
            panic!("fixture count processing failed");
        }
    }
    let (clock, observer, mut pending) = setup(IngestDemand::Snapshot, false, false);
    let uuid = pending.uuid;
    let accounting = RecordTokenAccounting::new(
        Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer),
        Arc::new(PanickingInput),
    );
    let input = aiperf_core::endpoints::models::ExtractedPayload::default();
    let sent = aiperf_core::request_execution::token_accounting::ReportedSentRequest(&input);
    pending.counts = RequestTokenCounts::Pending(
        accounting.prepare(
            clock.as_ref(),
            uuid,
            None,
            Some((
                aiperf_core::request_execution::token_accounting::SentInput::Extracted(
                    aiperf_core::request_execution::token_accounting::SentRequestInputs::extracted(
                        &sent,
                    )
                    .map(std::borrow::Cow::into_owned),
                ),
                1,
            )),
        ),
    );
    pending.native_response = Some(NativeResponseMetadata {
        start_ns: Some(1_023),
        end_ns: Some(1_050),
        ..Default::default()
    });
    pending.freeze_control(None).unwrap();
    let original = OperationSettlement {
        terminal: ReplayTerminalStatus::Completed,
        ..settlement()
    };
    freeze_request_report(&observer, &mut pending, original).unwrap();
    assert_eq!(
        complete_request_report(&observer, &mut pending)
            .await
            .unwrap_err(),
        RequestReportError::TokenCounts(
            aiperf_core::request_execution::token_accounting::TokenCountProcessingError::Panicked
        )
    );
    let row = observer.snapshot_record(uuid, 0).unwrap();
    assert!(!row.errored);
    assert!(!row.canceled);
    assert_eq!(row.end_ns, 50);
    assert!(row.error_details.is_none());
}

#[tokio::test]
async fn generic_report_completion_cannot_reuse_counts_for_different_capture_text() {
    let (_, observer, mut pending) = setup(IngestDemand::Consume, false, true);
    pending.freeze_control(None).unwrap();
    pending.counts = RequestTokenCounts::Ready(RecordTokenCounts {
        visible: Some(aiperf_core::request_execution::reduce::VisibleTokenCounts {
            output: Some(5),
            reasoning: None,
        }),
        input: None,
    });
    pending
        .capture_response(ReportResponseCapture {
            flat_response_text: "[redacted]".into(),
            model_response: ModelResponseMetadata {
                content: Some("[redacted]".into()),
                client_output_tokens: Some(99),
                ..Default::default()
            },
        })
        .unwrap();
    freeze_request_report(&observer, &mut pending, settlement()).unwrap();
    let ready = complete_request_report(&observer, &mut pending)
        .await
        .unwrap();
    assert_eq!(
        ready.response.unwrap().model_response.client_output_tokens,
        Some(99)
    );
}

#[tokio::test]
async fn owner_proven_prep_and_cancel_absence_satisfies_presence_without_faking_capture() {
    use aiperf_core::request_execution::dispatch::PayloadAbsenceReason;
    for (reason, terminal) in [
        (
            PayloadAbsenceReason::PreparationFailedWithoutPayload,
            ReplayTerminalStatus::Failed,
        ),
        (
            PayloadAbsenceReason::CanceledWithoutPayload,
            ReplayTerminalStatus::Canceled,
        ),
    ] {
        let (_, observer, mut pending) = setup(IngestDemand::Consume, true, true);
        let demand = pending.demand;
        pending.prove_exchange_absent(reason).unwrap();
        pending.prove_response_absent(reason).unwrap();
        assert!(!observer.is_response_settled(pending.uuid));
        pending.freeze_control(None).unwrap();
        freeze_request_report(
            &observer,
            &mut pending,
            OperationSettlement {
                terminal,
                ..settlement()
            },
        )
        .unwrap();
        let ready = complete_request_report(&observer, &mut pending)
            .await
            .unwrap();
        assert!(ready.exchange.is_none());
        assert!(ready.response.is_none());
        assert_eq!(
            ready.receipt.raw_exchange,
            PayloadReceipt::ObservedAbsent(reason)
        );
        assert_eq!(
            ready.receipt.response_capture,
            PayloadReceipt::ObservedAbsent(reason)
        );
        assert_eq!(pending.demand, demand);
    }
}

#[test]
fn payload_absence_is_field_specific_and_cannot_overwrite_captured_authority() {
    use aiperf_core::request_execution::dispatch::PayloadAbsenceReason;
    let (_, _, mut pending) = setup(IngestDemand::None, true, true);
    assert_eq!(
        pending.prove_exchange_absent(PayloadAbsenceReason::NoResponseProduced),
        Err(RequestReportError::InvalidLifecycle)
    );
    assert_eq!(
        pending.prove_response_absent(PayloadAbsenceReason::NoExchangeProduced),
        Err(RequestReportError::InvalidLifecycle)
    );
    pending
        .prove_response_absent(PayloadAbsenceReason::NoResponseProduced)
        .unwrap();
    pending
        .prove_response_absent(PayloadAbsenceReason::NoResponseProduced)
        .unwrap();
    assert_eq!(
        pending.capture_response(ReportResponseCapture {
            flat_response_text: String::new(),
            model_response: Default::default()
        }),
        Err(RequestReportError::InvalidLifecycle)
    );
    pending
        .capture_exchange(RawRequestExchange {
            request_payload: bytes::Bytes::from_static(b"canonical"),
            record: RequestRecord::started(1_023),
        })
        .unwrap();
    assert_eq!(
        pending.prove_exchange_absent(PayloadAbsenceReason::PreparationFailedWithoutPayload),
        Err(RequestReportError::InvalidLifecycle)
    );
    assert_eq!(
        pending.exchange_mut().unwrap().request_payload.as_ref(),
        b"canonical"
    );
}

#[tokio::test]
async fn dropped_open_capture_distinguishes_cancellation_from_ordinary_no_response() {
    use aiperf_core::request_execution::dispatch::PayloadAbsenceReason;
    for (terminal, reason) in [
        (
            ReplayTerminalStatus::Canceled,
            PayloadAbsenceReason::CanceledWithoutPayload,
        ),
        (
            ReplayTerminalStatus::Failed,
            PayloadAbsenceReason::NoResponseProduced,
        ),
    ] {
        let (clock, observer, mut pending) = setup(IngestDemand::Consume, false, true);
        let mut inner = Box::pin(async {
            pending.begin_response_capture().unwrap();
            std::future::pending::<()>().await;
        });
        tokio::select! {
            biased;
            () = &mut inner => unreachable!(),
            () = std::future::ready(()) => {}
        }
        drop(inner);
        assert!(matches!(pending.response(), ReportPayload::Unresolved));
        assert!(!observer.is_response_settled(pending.uuid));
        pending.finalize_open_response_capture(reason).unwrap();
        pending.finalize_open_response_capture(reason).unwrap();
        pending.freeze_control(None).unwrap();
        let original = OperationSettlement {
            terminal,
            ..settlement()
        };
        freeze_request_report(&observer, &mut pending, original).unwrap();
        clock.advance_to(99_000);
        let ready = complete_request_report(&observer, &mut pending)
            .await
            .unwrap();
        assert!(ready.response.is_none());
        assert_eq!(
            ready.receipt.response_capture,
            PayloadReceipt::ObservedAbsent(reason)
        );
        assert_eq!(ready.settlement, original);
        assert_eq!(ready.ingest.unwrap().end_ns, original.at_ns);
        assert_eq!(clock.scheduled_count(), 0);
    }
}

#[tokio::test]
async fn unknown_or_produced_capture_cannot_be_finalized_as_absent() {
    use aiperf_core::request_execution::dispatch::PayloadAbsenceReason;
    for produced in [false, true] {
        let (_, observer, mut pending) = setup(IngestDemand::Snapshot, false, true);
        if produced {
            pending.begin_response_capture().unwrap();
            pending.mark_response_produced().unwrap();
            pending.begin_response_capture().unwrap();
        }
        pending
            .finalize_open_response_capture(PayloadAbsenceReason::CanceledWithoutPayload)
            .unwrap();
        assert!(matches!(pending.response(), ReportPayload::Unresolved));
        assert!(!observer.is_response_settled(pending.uuid));
        pending.freeze_control(None).unwrap();
        freeze_request_report(&observer, &mut pending, settlement()).unwrap();
        assert_eq!(
            complete_request_report(&observer, &mut pending)
                .await
                .unwrap_err(),
            RequestReportError::MissingRequestedResponse
        );
    }
}

#[tokio::test]
async fn conflicting_capture_latches_report_failure_without_changing_completed_authority() {
    use aiperf_core::request_execution::dispatch::PayloadAbsenceReason;
    let (_, observer, mut pending) = setup(IngestDemand::Consume, false, true);
    pending.freeze_control(None).unwrap();
    pending
        .prove_response_absent(PayloadAbsenceReason::NoResponseProduced)
        .unwrap();
    pending.native_response = Some(NativeResponseMetadata {
        start_ns: Some(1_023),
        end_ns: Some(1_050),
        ..Default::default()
    });
    assert_eq!(
        pending.capture_response(ReportResponseCapture {
            flat_response_text: "actual".into(),
            model_response: ModelResponseMetadata {
                content: Some("actual".into()),
                ..Default::default()
            },
        }),
        Err(RequestReportError::InvalidLifecycle)
    );
    let original = OperationSettlement {
        terminal: ReplayTerminalStatus::Completed,
        ..settlement()
    };
    assert!(
        freeze_request_report(&observer, &mut pending, original)
            .unwrap()
            .is_some()
    );
    let execution = aiperf_core::request_execution::dispatch::MeasuredOutcome {
        uuid: pending.uuid,
        settlement: original,
        observations: observer.request_scalars(pending.uuid),
        control: pending.control.unwrap(),
        result: Ok(aiperf_core::request_execution::dispatch::DispatchResult {
            grpc_commit: Some(Box::default()),
            provider_origin: None,
            outcome: aiperf_core::model::exchange::measure::TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
                start_ns: 1_023,
                end_ns: 1_050,
                last_content_ns: None,
                terminal: ReplayTerminalStatus::Completed,
                response_text: "actual".into(),
                model_response: Default::default(),
                chat_capture: None,
                prompt_tokens: None,
                completion_tokens: None,
                http: Default::default(),
            },
        }),
    };
    pending.latch_report_error(RequestReportError::DeliveryClosed);
    assert_eq!(
        pending.report_error(),
        Some(&RequestReportError::InvalidLifecycle)
    );
    assert_eq!(
        complete_request_report(&observer, &mut pending)
            .await
            .unwrap_err(),
        RequestReportError::InvalidLifecycle
    );
    let row = observer.snapshot_record(pending.uuid, 0).unwrap();
    assert!(!row.errored);
    assert!(!row.canceled);
    assert_eq!(row.end_ns, original.at_ns);
    assert_eq!(pending.settlement, Some(original));
    let completed = execution.result.unwrap();
    assert!(completed.grpc_commit.is_some());
    assert_eq!(completed.outcome.terminal, ReplayTerminalStatus::Completed);
    assert_eq!(completed.outcome.response_text, "actual");
    assert!(observer.drain_terminal_record(pending.uuid, 0).is_some());
}

#[test]
fn finalized_or_undemanded_response_capture_is_not_rewritten() {
    use aiperf_core::request_execution::dispatch::PayloadAbsenceReason;
    let (_, _, mut pending) = setup(IngestDemand::None, false, true);
    pending
        .prove_response_absent(PayloadAbsenceReason::PreparationFailedWithoutPayload)
        .unwrap();
    pending
        .finalize_open_response_capture(PayloadAbsenceReason::CanceledWithoutPayload)
        .unwrap();
    assert!(matches!(
        pending.response(),
        ReportPayload::ProvenAbsent(PayloadAbsenceReason::PreparationFailedWithoutPayload)
    ));
    assert!(pending.report_error().is_none());
    let (_, _, mut pending) = setup(IngestDemand::None, false, false);
    pending.begin_response_capture().unwrap();
    pending
        .finalize_open_response_capture(PayloadAbsenceReason::NoResponseProduced)
        .unwrap();
    assert!(matches!(pending.response(), ReportPayload::Unresolved));
    assert!(pending.data_policy.is_none());
}

#[tokio::test]
async fn split_capture_witness_retains_production_when_a_frame_is_not_recorded() {
    use aiperf_core::request_execution::dispatch::PayloadAbsenceReason;
    let (_, observer, mut pending) = setup(IngestDemand::Snapshot, true, true);
    pending
        .capture_exchange(RawRequestExchange {
            request_payload: bytes::Bytes::from_static(b"canonical"),
            record: RequestRecord::started(1_023),
        })
        .unwrap();
    pending.begin_response_capture().unwrap();
    let mut inner = Box::pin(async {
        let (exchange, mut observation, _, _) = pending.capture_parts();
        let exchange = exchange.unwrap();
        observation.mark_produced().unwrap();
        assert!(exchange.record.responses.is_empty());
        std::future::pending::<()>().await;
        // Keep both split borrows alive across the canceled wait.
        observation.mark_produced().unwrap();
        assert!(exchange.record.responses.is_empty());
    });
    tokio::select! {
        biased;
        () = &mut inner => unreachable!(),
        () = std::future::ready(()) => {}
    }
    drop(inner);
    pending
        .finalize_open_response_capture(PayloadAbsenceReason::CanceledWithoutPayload)
        .unwrap();
    assert!(matches!(pending.response(), ReportPayload::Unresolved));
    assert_eq!(
        pending.exchange_mut().unwrap().request_payload.as_ref(),
        b"canonical"
    );
    assert!(!observer.is_response_settled(pending.uuid));
    pending.freeze_control(None).unwrap();
    freeze_request_report(&observer, &mut pending, settlement()).unwrap();
    assert_eq!(
        complete_request_report(&observer, &mut pending)
            .await
            .unwrap_err(),
        RequestReportError::MissingRequestedResponse
    );
}

#[test]
fn split_capture_observation_latches_conflict_without_replacing_first_error() {
    use aiperf_core::request_execution::dispatch::PayloadAbsenceReason;
    let (_, _, mut pending) = setup(IngestDemand::None, false, true);
    pending
        .prove_response_absent(PayloadAbsenceReason::NoResponseProduced)
        .unwrap();
    pending.latch_report_error(RequestReportError::DeliveryClosed);
    {
        let (exchange, mut observation, _, _) = pending.capture_parts();
        assert!(exchange.is_none());
        assert_eq!(
            observation.mark_produced(),
            Err(RequestReportError::InvalidLifecycle)
        );
    }
    assert_eq!(
        pending.report_error(),
        Some(&RequestReportError::DeliveryClosed)
    );
    assert_eq!(
        pending.prove_response_absent(PayloadAbsenceReason::NoResponseProduced),
        Err(RequestReportError::InvalidLifecycle)
    );
}
