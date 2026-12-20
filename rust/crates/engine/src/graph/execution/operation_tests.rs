// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure-finalizer failures must not fabricate or erase native scalar authority.

use super::*;
use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::dispatch::ObservedUsage;
use {
    aiperf_core::request_execution::dispatch::DeferredNativeObservations,
    aiperf_core::request_execution::dispatch::NativeTokenObservation,
};

#[derive(Clone, Copy)]
enum FinalizerFailure {
    Error,
    Panic,
}

impl FinalizerFailure {
    fn report_error(self) -> RequestReportError {
        match self {
            Self::Error => RequestReportError::MissingRequestedResponse,
            Self::Panic => RequestReportError::TaskPanicked,
        }
    }
}

struct FailingFinalizer(FinalizerFailure);

#[async_trait(?Send)]
impl Dispatcher for FailingFinalizer {
    fn finalize_dispatch_report(
        &self,
        _report: &mut PendingRequestReport,
        _settlement: OperationSettlement,
    ) -> Result<(), RequestReportError> {
        match self.0 {
            FinalizerFailure::Error => Err(self.0.report_error()),
            FinalizerFailure::Panic => panic!("injected pure-finalizer panic"),
        }
    }

    async fn dispatch_collect(
        &self,
        _turn: PreparedTurn,
        _observer: &dyn RequestObserver,
        _first: &dyn Fn(i64),
        _report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        panic!("this control exercises finalization after the producer ended")
    }

    fn inference_dimensions(&self, _request: &Request) -> ModelEndpoint {
        ModelEndpoint::default()
    }
}

#[derive(Clone, Copy)]
enum ObservationState {
    Armed,
    Staged,
    Emitted,
}

fn freeze_after_finalizer_failure(failure: FinalizerFailure, state: ObservationState) {
    for terminal in [
        ReplayTerminalStatus::Completed,
        ReplayTerminalStatus::Failed,
        ReplayTerminalStatus::Canceled,
    ] {
        let uuid = Uuid::from_u128(73);
        let observer = Rc::new(NativeMetricsObserver::new(
            Rc::new(SimClock::new()),
            0,
            MetricsConfig::default(),
        ));
        observer.on_arrival(uuid, 1, 0, 0);
        observer.on_admit(uuid, 2, 2);
        let mut pending = PendingRequestReport::new(
            uuid,
            ReportDemand {
                ingest: IngestDemand::None,
                raw_exchange: false,
                response_capture: false,
            },
            OperationControlPolicy {
                context_overflow_substrings: Arc::from([]),
                classify_context_overflow:
                    aiperf_workloads::agentx::scenario::is_context_overflow_response,
            },
        );
        pending.arm_native_observations().unwrap();
        let usage = ObservedUsage {
            completion_tokens: Some(2),
            ..ObservedUsage::default()
        };
        match state {
            ObservationState::Armed => {}
            ObservationState::Staged => pending
                .stage_native_observations(DeferredNativeObservations {
                    tokens: vec![NativeTokenObservation::OutputTokens {
                        at_ns: 4,
                        tokens: 2,
                    }],
                    usage,
                    ..DeferredNativeObservations::default()
                })
                .unwrap(),
            ObservationState::Emitted => {
                pending.begin_native_observations().unwrap();
                observer.on_output_tokens(uuid, 4, 2);
                observer.on_usage(uuid, usage);
                pending.finish_native_observations().unwrap();
            }
        }
        pending.freeze_control(None).unwrap();
        let control = pending.control;
        let original = OperationSettlement { terminal, at_ns: 7 };
        pending.freeze_settlement(original).unwrap();
        let mut report = GraphRequestReport::new(observer.clone(), pending);
        let observations = report
            .freeze(
                &FailingFinalizer(failure),
                OperationSettlement {
                    terminal: ReplayTerminalStatus::Failed,
                    at_ns: 999,
                },
            )
            .unwrap();

        assert_eq!(report.pending.uuid, uuid);
        assert_eq!(report.pending.settlement, Some(original));
        assert_eq!(report.pending.control, control);
        assert_eq!(report.pending.report_error(), Some(&failure.report_error()));
        assert!(!report.pending.can_stage_native_observations());
        assert!(!observer.is_response_settled(uuid));
        match state {
            ObservationState::Armed => {
                assert_eq!(observations, None, "unknown is not an empty scalar set");
                assert_eq!(observer.request_scalars(uuid).unwrap().first_token_ns, None);
            }
            ObservationState::Staged | ObservationState::Emitted => {
                let scalars = observations.unwrap();
                assert_eq!(scalars.credit_issued_ns, 1);
                assert_eq!(scalars.dispatch_start_ns, Some(2));
                assert_eq!(scalars.first_token_ns, Some(4));
                assert_eq!(scalars.last_token_ns, Some(4));
                assert_eq!(scalars.token_frame_count, 1);
                assert_eq!(scalars.usage.completion_tokens, Some(2));
                let repeated = report.freeze(&FailingFinalizer(failure), original).unwrap();
                assert_eq!(repeated, Some(scalars), "staged facts emit exactly once");
                assert_eq!(report.pending.report_error(), Some(&failure.report_error()));
            }
        }
    }
}

#[test]
fn finalizer_error_rejects_armed_scalar_authority_without_reclassifying_operation() {
    freeze_after_finalizer_failure(FinalizerFailure::Error, ObservationState::Armed);
}

#[test]
fn finalizer_panic_rejects_armed_scalar_authority_without_reclassifying_operation() {
    freeze_after_finalizer_failure(FinalizerFailure::Panic, ObservationState::Armed);
}

#[test]
fn finalizer_error_preserves_staged_native_facts() {
    freeze_after_finalizer_failure(FinalizerFailure::Error, ObservationState::Staged);
}

#[test]
fn finalizer_panic_preserves_staged_native_facts() {
    freeze_after_finalizer_failure(FinalizerFailure::Panic, ObservationState::Staged);
}

#[test]
fn finalizer_error_preserves_emitted_native_facts() {
    freeze_after_finalizer_failure(FinalizerFailure::Error, ObservationState::Emitted);
}

#[test]
fn finalizer_panic_preserves_emitted_native_facts() {
    freeze_after_finalizer_failure(FinalizerFailure::Panic, ObservationState::Emitted);
}
