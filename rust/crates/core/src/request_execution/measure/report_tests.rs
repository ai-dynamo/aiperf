// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owner-local retained-payload and reconciliation invariants.

use super::*;
use crate::request_execution::dispatch::{OperationControlPolicy, ReportDemand};

fn pending(raw_exchange: bool, response_capture: bool) -> PendingRequestReport {
    PendingRequestReport::new(
        Uuid::from_u128(2817),
        ReportDemand {
            ingest: IngestDemand::None,
            raw_exchange,
            response_capture,
        },
        OperationControlPolicy {
            context_overflow_substrings: std::sync::Arc::from([]),
            classify_context_overflow: |_, _| false,
        },
    )
}

#[derive(Default)]
struct ReconciliationObserver {
    terminals: std::cell::Cell<usize>,
    responses: std::cell::Cell<usize>,
}

impl crate::model::exchange::dispatch::RequestObserver for ReconciliationObserver {
    fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
    fn on_token(&self, _: Uuid, _: i64) {}
    fn on_terminal(&self, _: Uuid, _: crate::model::exchange::dispatch::ReplayTerminalStatus) {
        self.terminals.set(self.terminals.get() + 1);
    }
    fn record_response(
        &self,
        _: Uuid,
        _: crate::model::metrics::observer_metadata::NativeResponseMetadata,
    ) {
        self.responses.set(self.responses.get() + 1);
    }
}

impl ReportObserver for ReconciliationObserver {
    fn request_scalars(
        &self,
        _: Uuid,
    ) -> Option<crate::model::exchange::dispatch::ObservedRequestScalars> {
        None
    }
    fn record_error(&self, _: Uuid, _: crate::model::exchange::measure::ErrorDetails) {}
    fn snapshot_record(&self, _: Uuid, _: u64) -> Option<RecordIngest> {
        None
    }
    fn drain_terminal_record(&self, _: Uuid, _: u64) -> Option<RecordIngest> {
        None
    }
}

#[tokio::test]
async fn private_native_reconciliation_latch_and_payload_release_are_once_only() {
    use crate::model::exchange::dispatch::ReplayTerminalStatus;
    use crate::request_execution::dispatch::DeferredNativeObservations;
    for state in 0..4 {
        let mut report = pending(false, false);
        let observer = ReconciliationObserver::default();
        report.arm_native_observations().unwrap();
        match state {
            0 => report.begin_native_observations().unwrap(),
            1 => {
                report.reject_native_observations();
            }
            2 => {
                assert!(
                    report
                        .stage_native_observations(DeferredNativeObservations {
                            usage: crate::model::exchange::dispatch::ObservedUsage {
                                prompt_audio_seconds: Some(f64::NAN),
                                ..Default::default()
                            },
                            ..Default::default()
                        })
                        .is_err()
                );
            }
            _ => {
                report.begin_native_observations().unwrap();
                report.latch_report_error(RequestReportError::DeliveryClosed);
            }
        }
        report.native_response =
            Some(crate::model::metrics::observer_metadata::NativeResponseMetadata::default());
        report.freeze_control(None).unwrap();
        report
            .freeze_settlement(OperationSettlement {
                terminal: ReplayTerminalStatus::Completed,
                at_ns: 50,
            })
            .unwrap();
        assert!(
            complete_request_report(&observer, &mut report)
                .await
                .is_err()
        );
        assert!(report.native_reconciled);
        assert!(report.native_response.is_none());
        reconcile_failed_request_report(&observer, &mut report).unwrap();
        assert_eq!(observer.terminals.get(), 1);
        assert_eq!(observer.responses.get(), 1);
    }
    let mut report = pending(false, false);
    report.arm_native_observations().unwrap();
    report
        .stage_native_observations(DeferredNativeObservations {
            tokens: vec![NativeTokenObservation::OutputTokens {
                at_ns: 3,
                tokens: 5,
            }],
            ..Default::default()
        })
        .unwrap();
    assert!(report.native_observations_retained_bytes() > 0);
    report.take_native_observations().unwrap().unwrap();
    assert_eq!(report.native_observations_retained_bytes(), 0);
}

#[tokio::test]
async fn raw_off_projection_retains_original_parser_across_inner_drop_without_exposing_debug() {
    use crate::endpoints::openai::chat_json::ChatJsonProjector;
    use {
        crate::request_execution::dispatch::PayloadAbsenceReason,
        crate::request_execution::dispatch::PendingResponseProjection,
    };
    let mut pending = pending(false, true);
    pending.begin_response_capture().unwrap();
    pending.response_projection = Some(PendingResponseProjection::Parsing(Box::new(
        ChatJsonProjector::new(4096),
    )));
    let empty = pending.retained_bytes();
    let mut inner = Box::pin(async {
        let (exchange, mut observation, projection, _) = pending.capture_parts();
        assert!(exchange.is_none());
        observation.mark_produced().unwrap();
        let Some(PendingResponseProjection::Parsing(parser)) = projection else {
            panic!("original parser is retained")
        };
        parser
            .push(br#"{"choices":[{"message":{"content":"original-secret"}}]}"#)
            .unwrap();
        std::future::pending::<()>().await;
        observation.mark_produced().unwrap();
    });
    tokio::select! {
        biased;
        () = &mut inner => unreachable!(),
        () = std::future::ready(()) => {}
    }
    drop(inner);
    assert!(pending.retained_bytes() >= empty + "original-secret".len());
    assert!(!format!("{:?}", pending.response_projection).contains("original-secret"));
    let Some(PendingResponseProjection::Parsing(parser)) = pending.response_projection.take()
    else {
        panic!("same parser survives drop")
    };
    let value = parser.finish().unwrap();
    assert_eq!(value["choices"][0]["message"]["content"], "original-secret");
    let charged = json_payload_bytes(&value);
    pending.response_projection = Some(PendingResponseProjection::Ready(value));
    assert_eq!(
        pending.retained_bytes(),
        std::mem::size_of::<PendingRequestReport>() + charged
    );
    assert!(!format!("{:?}", pending.response_projection).contains("original-secret"));
    pending
        .finalize_open_response_capture(PayloadAbsenceReason::CanceledWithoutPayload)
        .unwrap();
    assert!(matches!(pending.response(), ReportPayload::Unresolved));
    assert!(matches!(pending.exchange(), ReportPayload::Unresolved));
}

#[test]
fn retained_payload_accounts_for_response_and_exact_raw_bytes() {
    let mut pending = pending(true, false);
    let empty = pending.retained_bytes();
    pending
        .capture_exchange(RawRequestExchange {
            request_payload: bytes::Bytes::from(vec![0; 4096]),
            record: RequestRecord::default(),
        })
        .unwrap();
    assert!(pending.retained_bytes() >= empty + 4096);
}

#[test]
fn retained_ingest_payload_counts_owned_strings_and_vectors() {
    let mut ingest = RecordIngest::minimal(0, 1, crate::model::metrics::Phase::Profiling);
    ingest.correlation_id.clear();
    let empty = record_ingest_retained_bytes(&ingest);
    ingest.correlation_id = "turn".into();
    ingest.worker_id = Some("worker".into());
    ingest.conversation_id = Some("session".into());
    ingest.phase_name = Some("phase".into());
    ingest.gaps_ns = vec![1, 2];
    assert_eq!(
        record_ingest_retained_bytes(&ingest),
        empty + 4 + 6 + 7 + 5 + 16
    );
    ingest.phase_kind = Some(std::borrow::Cow::Borrowed("profiling"));
    let borrowed = record_ingest_retained_bytes(&ingest);
    ingest.phase_kind = Some(std::borrow::Cow::Owned("profiling".into()));
    assert_eq!(record_ingest_retained_bytes(&ingest), borrowed + 9);
}

#[test]
fn ordered_replay_items_are_charged_but_dropped_from_report_capture() {
    let messages = vec![serde_json::json!({
        "id": "msg_a",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "answer", "annotations": []}]
    })];
    let expected = std::mem::size_of_val(messages.as_slice()) + json_payload_bytes(&messages[0]);
    let model = ModelResponseMetadata {
        assistant_raw_messages: Some(messages),
        ..ModelResponseMetadata::default()
    };
    assert_eq!(
        model_response_bytes(&model) - model_response_bytes(&ModelResponseMetadata::default()),
        expected
    );

    let mut pending = pending(false, true);
    pending.begin_response_capture().unwrap();
    pending
        .capture_response(ReportResponseCapture {
            flat_response_text: "answer".into(),
            model_response: ModelResponseMetadata {
                assistant_message: Some(serde_json::json!({
                    "role": "assistant",
                    "content": "answer"
                })),
                ..model
            },
        })
        .unwrap();
    let ReportPayload::Captured(response) = pending.response() else {
        panic!("response capture succeeded")
    };
    assert_eq!(response.model_response.assistant_raw_messages, None);
    assert!(response.model_response.assistant_message.is_some());
}
