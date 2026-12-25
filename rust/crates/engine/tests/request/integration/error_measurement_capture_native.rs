// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original native worker preparation-error measurement boundaries.

use super::capture_fixtures;
use aiperf_core::clock::Clock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_workloads::scheduling::phase_identity::PhaseIdentity;
use aiperf_workloads::scheduling::scheduled::TurnCreditReportKind;
// Only the gRPC cancellable-dispatch test calls the trait method, so the import
// is dead in a default-feature build and would fail the warnings-denied lint.
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::metrics::{ExportContext, MetricsConfig, Phase as MetricsPhase};
use aiperf_core::model::report::metric_tag::MetricTagId;
#[cfg(feature = "grpc")]
use aiperf_results::metrics::observer::NativeMetricsObserver;
#[cfg(feature = "grpc")]
use aiperf_results::records::OutputsWallClock;
#[cfg(feature = "grpc")]
use aiperf_workloads::scheduling::scheduled::TurnDispatcher;
use aiperf_workloads::timing::PhaseKind;
use anyhow::Result;
use capture_fixtures::dag_turn;
use std::{rc::Rc, sync::Arc};
use uuid::Uuid;
use {
    aiperf_engine::capture::execute::capture::CapturePhaseProcessor,
    aiperf_engine::capture::execute::capture::ConfiguredDispatcher,
    aiperf_engine::capture::execute::capture::RunCapture,
    aiperf_engine::capture::execute::capture_service::RunCapturePolicy,
};

struct FailingCreditMaterializer {
    input_tokens: Option<u64>,
    is_grpc: bool,
}

struct UnusedGrpcSequence;

impl aiperf_core::endpoints::GrpcResponseSequence for UnusedGrpcSequence {
    fn decode(
        &mut self,
        _frame: &aiperf_core::grpc_protocols::GrpcResponseFrame,
    ) -> aiperf_core::endpoints::models::EndpointResult<aiperf_core::endpoints::GrpcFrameDecode>
    {
        unreachable!("failure occurs before gRPC submission")
    }

    fn finish(
        self: Box<Self>,
        _end: aiperf_core::grpc_protocols::GrpcTransportEnd,
    ) -> aiperf_core::endpoints::models::EndpointResult<aiperf_core::endpoints::GrpcSequenceCommit>
    {
        unreachable!("failure occurs before gRPC submission")
    }
}

impl aiperf_engine::request::turn_execution::CreditMaterializerFactory
    for FailingCreditMaterializer
{
    fn build_worker(&self) -> Result<Box<dyn aiperf_workloads::multiturn::CreditMaterializer>> {
        Ok(Box::new(Self {
            input_tokens: self.input_tokens,
            is_grpc: self.is_grpc,
        }))
    }
}

impl aiperf_workloads::multiturn::CreditMaterializer for FailingCreditMaterializer {
    fn materialize(
        &self,
        _identity: aiperf_core::model::exchange::credit::CreditIdentity,
        _request_id: Uuid,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend> {
        let mut turn = dag_turn(0, None, None);
        let aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(endpoint) =
            &mut turn.endpoint;
        endpoint.endpoint_id = aiperf_core::registry::EndpointId::new(if self.is_grpc {
            "kserve_v2_infer"
        } else {
            "chat"
        })?;
        turn.input_length = 9;
        turn.input_tokens = self.input_tokens;
        turn.deferred_body = false;
        turn.request_body = Some(aiperf_core::segment_store::body_plan::RequestBody::Wire(
            bytes::Bytes::from_static(b"{}"),
        ));
        if self.is_grpc {
            // Native gRPC rejects query parameters after materialization,
            // before the typed operation can be submitted to the wire.
            turn.request_parameters
                .insert("invalid".into(), "true".into());
        } else {
            turn.request_headers
                .insert("X-Invalid".into(), "invalid\nheader".into());
        }
        Ok(turn)
    }

    fn materialize_grpc(
        &self,
        identity: aiperf_core::model::exchange::credit::CreditIdentity,
        request_id: Uuid,
        _capture: aiperf_core::endpoints::RawCapturePolicy,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<(TurnToSend, aiperf_core::endpoints::PreparedGrpcOperation)> {
        let mut turn = self.materialize(identity, request_id, _phase)?;
        turn.uuid = request_id;
        let application = aiperf_core::grpc_protocols::GrpcApplicationRequest::new(
            &aiperf_core::grpc_protocols::GrpcMethodDescriptor::new(
                "/test.Runtime/Infer",
                aiperf_core::grpc_protocols::GrpcMethodCardinality::Unary,
            ),
            [bytes::Bytes::copy_from_slice(request_id.as_bytes())],
        )?;
        Ok((
            turn,
            aiperf_core::endpoints::PreparedGrpcOperation::new(
                application,
                Default::default(),
                None,
                Box::new(UnusedGrpcSequence),
            ),
        ))
    }
}

struct FailingCreditEndpoint {
    is_grpc: bool,
}

impl aiperf_core::endpoints::PreparedEndpointTableFactory for FailingCreditEndpoint {
    fn prepare_worker(&self) -> Result<aiperf_core::endpoints::PreparedEndpointTable> {
        let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()?.prepare(
            &aiperf_core::registry::EndpointId::new(if self.is_grpc {
                "kserve_v2_infer"
            } else {
                "chat"
            })?,
            aiperf_core::endpoints::RawEndpointConfig {
                urls: vec![
                    if self.is_grpc {
                        "grpc://127.0.0.1:1"
                    } else {
                        "http://127.0.0.1:1"
                    }
                    .into(),
                ],
                ..Default::default()
            },
        )?;
        let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
        table.push(endpoint)?;
        Ok(table)
    }
}

/// Exercise materialization, real HTTP/gRPC worker Err arms and coordinator
/// settlement together: no hand-staged record can hide the worker handoff.
#[tokio::test(flavor = "current_thread")]
async fn worker_error_credit_preserves_materialized_input_measurement() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use aiperf_core::clock::RealClock;
            use aiperf_core::clock::RealClockAnchor;
            use aiperf_core::request_execution::credit::{CreditCancellation, CreditResponses};
            use aiperf_workloads::scheduling::scheduled::TurnCreditTransport;
            use {
                aiperf_engine::request::turn_execution::ExecutionBackendConfig,
                aiperf_engine::request::turn_execution::HttpExecutionFactory,
                aiperf_engine::request::turn_execution::RequestExecutorFactory,
            };
            for (is_grpc, sketch) in [
                (false, false),
                #[cfg(feature = "grpc")]
                (true, false),
                (false, true),
                #[cfg(feature = "grpc")]
                (true, true),
            ] {
                for (issued, measured) in [
                    (None, Some(9)),
                    (Some(4), Some(9)),
                    (Some(4), None),
                    (None, Some(0)),
                ] {
                    let anchor = RealClockAnchor::now();
                    let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
                    let config = MetricsConfig {
                        storage_mode: if sketch {
                            aiperf_core::model::metrics::MetricsStorageMode::Sketch {
                                compression: 100.0,
                            }
                        } else {
                            aiperf_core::model::metrics::MetricsStorageMode::Exact
                        },
                        ..Default::default()
                    };
                    let factory: &dyn RequestExecutorFactory = match is_grpc {
                        #[cfg(feature = "grpc")]
                        true => &aiperf_engine::request::grpc_turn_execution::GrpcExecutionFactory,
                        _ => &HttpExecutionFactory,
                    };
                    let backend = factory
                        .build(ExecutionBackendConfig {
                            workers: 2,
                            coordinator_clock: clock.clone(),
                            real_clock_anchor: anchor,
                            base_urls: vec![
                                if is_grpc {
                                    "grpc://127.0.0.1:1"
                                } else {
                                    "http://127.0.0.1:1"
                                }
                                .into(),
                            ],
                            model: "model".into(),
                            transport: Default::default(),
                            prepared_endpoints: Some(Arc::new(FailingCreditEndpoint { is_grpc })),
                            credit_materializer: Some(Arc::new(FailingCreditMaterializer {
                                input_tokens: measured,
                                is_grpc,
                            })),
                            // Identical labels stabilize attribution, not worker-selection proof.
                            worker_labels: Some(Arc::from([
                                Arc::from("measured-worker"),
                                Arc::from("measured-worker"),
                            ])),
                            virtual_worker_width: None,
                            token_accounting: None,
                            content_server_base: None,
                        })
                        .unwrap();
                    backend.set_run_origin(0).unwrap();
                    let capture = Rc::new(RunCapture::from_policy(
                        clock,
                        0,
                        config,
                        RunCapturePolicy {
                            is_raw_enabled: false,
                            needs_live_record: false,
                            needs_adaptive_record: false,
                            is_exact_fold: !sketch,
                            drops_agentic_overflow_records: false,
                        },
                        aiperf_engine::kernel::distributed_hooks::issuance_authority_from_env(),
                        Default::default(),
                    ));
                    let dispatcher =
                        ConfiguredDispatcher::new(backend.clone(), "model".into(), capture.clone());
                    dispatcher.reports.configure().unwrap();
                    dispatcher.reports.start().unwrap();
                    let mut turn = dag_turn(0, None, None);
                    let aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(endpoint) =
                        &mut turn.endpoint;
                    endpoint.endpoint_id = aiperf_core::registry::EndpointId::new(if is_grpc {
                        "kserve_v2_infer"
                    } else {
                        "chat"
                    })
                    .unwrap();
                    turn.deferred_body = true;
                    turn.input_tokens = issued;
                    let credit = turn.to_issued_credit(0, 0, None);
                    dispatcher
                        .send_credit(turn, CreditCancellation::none(), CreditResponses::none())
                        .unwrap();
                    let report = tokio::time::timeout(
                        std::time::Duration::from_secs(5),
                        dispatcher.next_credit_report(),
                    )
                    .await
                    .unwrap()
                    .unwrap();
                    let TurnCreditReportKind::CreditReturn(result) = report.kind else {
                        panic!("expected failed credit return")
                    };
                    let error = result.unwrap_err();
                    let expected_error = if is_grpc {
                        "gRPC endpoint requests do not support URL query parameters"
                    } else {
                        "invalid request header value"
                    };
                    assert!(format!("{error:#}").contains(expected_error), "{error:#}");
                    let outcome = TurnDispatchOutcome {
                        completion_error:
                            aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                        terminal: ReplayTerminalStatus::Failed,
                        chat_capture: None,
                        start_ns: 0,
                        end_ns: 0,
                        last_content_ns: None,
                        response_text: String::new(),
                        model_response: Default::default(),
                        prompt_tokens: None,
                        completion_tokens: None,
                        http: Default::default(),
                    };
                    let processor = CapturePhaseProcessor {
                        capture: capture.clone(),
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
                    };
                    processor.process(&credit, &outcome).await.unwrap();
                    dispatcher.reports.seal_reports().await.unwrap();
                    let (accumulator, records) = capture.take_streamed();
                    backend.drain_records(1).unwrap();
                    backend.shutdown().await.unwrap();
                    assert_eq!(records.len(), 1);
                    assert_eq!(
                        records[0].ingest.tokens.client_input, measured,
                        "sketch={sketch} issued={issued:?} measured={measured:?}"
                    );
                    assert!(!records[0].ingest.synthesized_pre_transport);
                    assert_eq!(
                        records[0].ingest.worker_id.as_deref(),
                        Some("measured-worker")
                    );
                    let summary =
                        accumulator.export_results(&ExportContext::phase(MetricsPhase::Profiling));
                    assert_eq!(
                        summary.finite_value(MetricTagId::ErrorRequestCount),
                        Some(1.0)
                    );
                    assert_eq!(
                        summary.finite_value(MetricTagId::ErrorInputSequenceLength),
                        measured.map(|n| n as f64)
                    );
                }
            }
        })
        .await;
}

/// The co-located credit host (one worker, the backend's own credit
/// transport) must carry a failed measured dispatch's record across the
/// credit boundary and keep the dispatch error's own message (on the
/// centralized path).
#[tokio::test(flavor = "current_thread")]
async fn colocated_credit_error_preserves_terminal_record_and_message() {
    use aiperf_core::clock::RealClock;
    use aiperf_core::clock::RealClockAnchor;
    use aiperf_core::request_execution::credit::{CreditCancellation, CreditResponses};
    use aiperf_workloads::scheduling::scheduled::TurnCreditTransport;
    use {
        aiperf_engine::request::turn_execution::ExecutionBackendConfig,
        aiperf_engine::request::turn_execution::HttpExecutionFactory,
        aiperf_engine::request::turn_execution::RequestExecutorFactory,
    };

    tokio::task::LocalSet::new()
        .run_until(async {
            for is_grpc in [
                false,
                #[cfg(feature = "grpc")]
                true,
            ] {
                for sketch in [false, true] {
                    for (issued, measured) in [(None, Some(9)), (Some(4), None)] {
                        let anchor = RealClockAnchor::now();
                        let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
                        let config = MetricsConfig {
                            storage_mode: if sketch {
                                aiperf_core::model::metrics::MetricsStorageMode::Sketch {
                                    compression: 100.0,
                                }
                            } else {
                                aiperf_core::model::metrics::MetricsStorageMode::Exact
                            },
                            ..Default::default()
                        };
                        let factory: &dyn RequestExecutorFactory = match is_grpc {
                            #[cfg(feature = "grpc")]
                            true => &aiperf_engine::request::grpc_turn_execution::GrpcExecutionFactory,
                            _ => &HttpExecutionFactory,
                        };
                        let backend = factory
                            .build(ExecutionBackendConfig {
                                workers: 1,
                                coordinator_clock: clock.clone(),
                                real_clock_anchor: anchor,
                                base_urls: vec![
                                    if is_grpc {
                                        "grpc://127.0.0.1:1"
                                    } else {
                                        "http://127.0.0.1:1"
                                    }
                                    .into(),
                                ],
                                model: "model".into(),
                                transport: Default::default(),
                                prepared_endpoints: Some(Arc::new(FailingCreditEndpoint {
                                    is_grpc,
                                })),
                                credit_materializer: is_grpc.then(|| {
                                    Arc::new(FailingCreditMaterializer {
                                        input_tokens: measured,
                                        is_grpc: true,
                                    })
                                        as Arc<dyn aiperf_engine::request::turn_execution::CreditMaterializerFactory>
                                }),
                                worker_labels: Some(vec![Arc::from("colocated-worker")].into()),
                                virtual_worker_width: None,
                                token_accounting: None,
                                content_server_base: None,
                            })
                            .unwrap();
                        backend.set_run_origin(0).unwrap();
                        let capture = Rc::new(RunCapture::from_policy(clock, 0, config, RunCapturePolicy { is_raw_enabled: false, needs_live_record: false, needs_adaptive_record: false, is_exact_fold: !sketch, drops_agentic_overflow_records: false },
aiperf_engine::kernel::distributed_hooks::issuance_authority_from_env(),
Default::default(),));
                        let dispatcher = ConfiguredDispatcher::new(
                            backend.clone(),
                            "model".into(),
                            capture.clone(),
                        );
                        dispatcher.reports.configure().unwrap();
                        dispatcher.reports.start().unwrap();
                        let mut turn = dag_turn(0, None, None);
                        let aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(endpoint) =
                            &mut turn.endpoint;
                        endpoint.endpoint_id = aiperf_core::registry::EndpointId::new(if is_grpc {
                            "kserve_v2_infer"
                        } else {
                            "chat"
                        })
                        .unwrap();
                        let expected_input = if is_grpc {
                            turn.deferred_body = true;
                            turn.input_tokens = issued;
                            measured
                        } else {
                            turn.input_length = 9;
                            turn.input_tokens = measured;
                            turn.request_body =
                                Some(aiperf_core::segment_store::body_plan::RequestBody::Wire(
                                    bytes::Bytes::from_static(b"{}"),
                                ));
                            turn.request_headers
                                .insert("X-Invalid".into(), "invalid\nheader".into());
                            measured
                        };
                        let credit = turn.to_issued_credit(0, 0, None);
                        dispatcher
                            .send_credit(turn, CreditCancellation::none(), CreditResponses::none())
                            .unwrap();
                        let report = tokio::time::timeout(
                            std::time::Duration::from_secs(5),
                            dispatcher.next_credit_report(),
                        )
                        .await
                        .unwrap()
                        .unwrap();
                        let TurnCreditReportKind::CreditReturn(result) = report.kind else {
                            panic!("expected failed credit return")
                        };
                        let error = result.unwrap_err();
                        let expected_error = if is_grpc {
                            "gRPC endpoint requests do not support URL query parameters"
                        } else {
                            "invalid request header value"
                        };
                        // The top-level message is what the failed outcome
                        // reports, so it must be the dispatch's own error.
                        assert!(
                            error
                                .downcast_ref::<aiperf_workloads::scheduling::scheduled::OperationDispatchFailure>()
                                .is_some(),
                            "{error:#}"
                        );
                        assert_ne!(error.to_string(), "measured dispatch failed");
                        assert!(format!("{error:#}").contains(expected_error), "{error:#}");
                        let outcome = TurnDispatchOutcome {
                            completion_error:
                                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                            terminal: ReplayTerminalStatus::Failed,
                            chat_capture: None,
                            start_ns: 0,
                            end_ns: 0,
                            last_content_ns: None,
                            response_text: String::new(),
                            model_response: Default::default(),
                            prompt_tokens: None,
                            completion_tokens: None,
                            http: Default::default(),
                        };
                        CapturePhaseProcessor {
                            capture: capture.clone(),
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
                        .process(&credit, &outcome)
                        .await
                        .unwrap();
                        dispatcher.reports.seal_reports().await.unwrap();
                        let (accumulator, records) = capture.take_streamed();
                        backend.drain_records(1).unwrap();
                        backend.shutdown().await.unwrap();
                        assert_eq!(records.len(), 1);
                        assert_eq!(
                            records[0].ingest.tokens.client_input, expected_input,
                            "grpc={is_grpc} sketch={sketch} issued={issued:?} measured={measured:?}"
                        );
                        assert!(!records[0].ingest.synthesized_pre_transport);
                        let summary = accumulator
                            .export_results(&ExportContext::phase(MetricsPhase::Profiling));
                        assert_eq!(
                            summary.finite_value(MetricTagId::ErrorRequestCount),
                            Some(1.0)
                        );
                    }
                }
            }
        })
        .await;
}

struct NoPreparationResponses;

impl aiperf_core::model::exchange::measure::TurnResponseObserver for NoPreparationResponses {
    fn poll_ready(&self, _: &mut std::task::Context<'_>) -> std::task::Poll<Result<()>> {
        std::task::Poll::Ready(Ok(()))
    }

    fn start_send(
        &self,
        _: aiperf_core::model::exchange::endpoint_models::ParsedResponse,
    ) -> Result<()> {
        panic!("request preparation must fail before a response")
    }
}

#[tokio::test(flavor = "current_thread")]
async fn awaited_http_error_preserves_direct_and_threaded_terminal_records() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use aiperf_core::clock::RealClock;
            use aiperf_core::clock::RealClockAnchor;
            use {aiperf_engine::request::turn_execution::ExecutionBackendConfig, aiperf_engine::request::turn_execution::HttpExecutionFactory, aiperf_engine::request::turn_execution::RequestExecutorFactory};

            for workers in [1, 2] {
                for streaming in [false, true] {
                    for sketch in [false, true] {
                        for input_tokens in [None, Some(0), Some(9)] {
                            let anchor = RealClockAnchor::now();
                            let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
                            let config = MetricsConfig {
                                storage_mode: if sketch {
                                    aiperf_core::model::metrics::MetricsStorageMode::Sketch {
                                        compression: 100.0,
                                    }
                                } else {
                                    aiperf_core::model::metrics::MetricsStorageMode::Exact
                                },
                                ..Default::default()
                            };
                            let backend = HttpExecutionFactory
                                .build(ExecutionBackendConfig {
                                    workers,
                                    coordinator_clock: clock.clone(),
                                    real_clock_anchor: anchor,
                                    base_urls: vec!["http://127.0.0.1:1".into()],
                                    model: "model".into(),
                                    transport: Default::default(),
                                    prepared_endpoints: Some(Arc::new(FailingCreditEndpoint {
                                        is_grpc: false,
                                    })),
                                    credit_materializer: None,
                                    worker_labels: Some(
                                        vec![Arc::from("measured-http-worker"); workers].into(),
                                    ),
                                    virtual_worker_width: None,
                                    token_accounting: None,
                                    content_server_base: None,
                                })
                                .unwrap();
                            backend.set_run_origin(0).unwrap();
                            let capture = Rc::new(RunCapture::from_policy(clock, 0, config, RunCapturePolicy { is_raw_enabled: false, needs_live_record: false, needs_adaptive_record: false, is_exact_fold: !sketch, drops_agentic_overflow_records: false },
aiperf_engine::kernel::distributed_hooks::issuance_authority_from_env(),
Default::default(),));
                            let dispatcher = ConfiguredDispatcher::new(
                                backend.clone(),
                                "model".into(),
                                capture.clone(),
                            );
                            dispatcher.reports.configure().unwrap();
                            dispatcher.reports.start().unwrap();
                            let mut turn = dag_turn(0, None, None);
                            let aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(endpoint) =
                                &mut turn.endpoint;
                            endpoint.endpoint_id = aiperf_core::registry::EndpointId::new("chat").unwrap();
                            turn.input_length = 9;
                            turn.input_tokens = input_tokens;
                            turn.streaming = streaming;
                            turn.request_body =
                                Some(aiperf_core::segment_store::body_plan::RequestBody::Wire(
                                    bytes::Bytes::from_static(b"{}"),
                                ));
                            turn.request_headers
                                .insert("X-Invalid".into(), "invalid\nheader".into());
                            let credit = turn.to_issued_credit(0, 0, None);
                            let mut context = capture.begin(&turn);
                            context.metadata.dimensions = backend.inference_dimensions(&turn);
                            let prepared =
                                aiperf_core::request_execution::PreparedTurn::from_turn(turn, "model");
                            let measured = if streaming {
                                backend
                                    .execute_measured_streaming(
                                        prepared,
                                        context,
                                        &|_| {},
                                        &NoPreparationResponses,
                                    )
                                    .await
                            } else {
                                backend.execute_measured(prepared, context, &|_| {}).await
                            };
                            let error = capture.capture_terminal_dispatch(credit.turn_uuid, measured)
                                .unwrap_err();
                            assert!(
                                format!("{error:#}").contains("invalid request header value"),
                                "{error:#}"
                            );
                            assert!(
                                error
                                    .downcast_ref::<aiperf_workloads::scheduling::scheduled::OperationDispatchFailure>()
                                    .is_some()
                            );
                            let outcome = TurnDispatchOutcome {
                                completion_error:
                                    aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                                terminal: ReplayTerminalStatus::Failed,
                                chat_capture: None,
                                start_ns: 0,
                                end_ns: 0,
                                last_content_ns: None,
                                response_text: String::new(),
                                model_response: Default::default(),
                                prompt_tokens: None,
                                completion_tokens: None,
                                http: Default::default(),
                            };
                            CapturePhaseProcessor {
                                capture: capture.clone(),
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
                            .process(&credit, &outcome)
                            .await
                            .unwrap();
                            dispatcher.reports.seal_reports().await.unwrap();
                            let (fold, records) = capture.take_streamed();
                            assert_eq!(records.len(), 1);
                            assert_eq!(
                                records[0].ingest.tokens.client_input, input_tokens,
                                "workers={workers} streaming={streaming} sketch={sketch}"
                            );
                            assert!(!records[0].ingest.synthesized_pre_transport);
                            assert_eq!(
                                records[0].ingest.worker_id.as_deref(),
                                (workers > 1).then_some("measured-http-worker")
                            );
                            let summary =
                                fold.export_results(&ExportContext::phase(MetricsPhase::Profiling));
                            assert_eq!(
                                summary.finite_value(MetricTagId::ErrorRequestCount),
                                Some(1.0)
                            );
                            assert_eq!(
                                summary.finite_value(MetricTagId::ErrorInputSequenceLength),
                                input_tokens.map(|n| n as f64)
                            );
                            backend.drain_records(1).unwrap();
                            backend.shutdown().await.unwrap();
                        }
                    }
                }
            }
        })
        .await;
}

/// Awaited dispatch must retain worker facts even when materialization
/// changes the issued count and transport preparation returns an error.
#[tokio::test(flavor = "current_thread")]
#[cfg(feature = "grpc")]
async fn awaited_grpc_error_preserves_materialized_input_measurement() {
    use aiperf_core::clock::RealClock;
    use aiperf_core::clock::RealClockAnchor;
    use {
        aiperf_engine::request::turn_execution::ExecutionBackendConfig,
        aiperf_engine::request::turn_execution::RequestExecutorFactory,
    };

    let proof = async {
        // Threaded gRPC needs the byte-native cancellable command; its
        // generic noncancellable collect method refuses materialization.
        for (workers, cancellable) in [(1, false), (1, true), (2, true)] {
            for sketch in [false, true] {
                for (issued, measured) in [
                    (None, Some(9)),
                    (Some(4), Some(9)),
                    (Some(4), None),
                    (None, Some(0)),
                ] {
                    let anchor = RealClockAnchor::now();
                    let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
                    let config = MetricsConfig {
                        storage_mode: if sketch {
                            aiperf_core::model::metrics::MetricsStorageMode::Sketch {
                                compression: 100.0,
                            }
                        } else {
                            aiperf_core::model::metrics::MetricsStorageMode::Exact
                        },
                        ..Default::default()
                    };
                    let backend = aiperf_engine::request::grpc_turn_execution::GrpcExecutionFactory
                        .build(ExecutionBackendConfig {
                            workers,
                            coordinator_clock: clock.clone(),
                            real_clock_anchor: anchor,
                            base_urls: vec!["grpc://127.0.0.1:1".into()],
                            model: "model".into(),
                            transport: Default::default(),
                            prepared_endpoints: Some(Arc::new(FailingCreditEndpoint {
                                is_grpc: true,
                            })),
                            credit_materializer: Some(Arc::new(FailingCreditMaterializer {
                                input_tokens: measured,
                                is_grpc: true,
                            })),
                            worker_labels: Some(vec![Arc::from("measured-worker"); workers].into()),
                            virtual_worker_width: None,
                            token_accounting: None,
                            content_server_base: None,
                        })
                        .unwrap();
                    backend.set_run_origin(0).unwrap();
                    let capture = Rc::new(RunCapture::from_policy(
                        clock.clone(),
                        0,
                        config.clone(),
                        RunCapturePolicy {
                            is_raw_enabled: false,
                            needs_live_record: false,
                            needs_adaptive_record: false,
                            is_exact_fold: !sketch,
                            drops_agentic_overflow_records: false,
                        },
                        aiperf_engine::kernel::distributed_hooks::issuance_authority_from_env(),
                        Default::default(),
                    ));
                    let dispatcher =
                        ConfiguredDispatcher::new(backend.clone(), "model".into(), capture.clone());
                    dispatcher.reports.configure().unwrap();
                    dispatcher.reports.start().unwrap();
                    let mut turn = dag_turn(0, None, None);
                    let aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(endpoint) =
                        &mut turn.endpoint;
                    endpoint.endpoint_id =
                        aiperf_core::registry::EndpointId::new("kserve_v2_infer").unwrap();
                    turn.deferred_body = true;
                    turn.input_tokens = issued;
                    let mut scheduled_turn = turn.clone();
                    scheduled_turn.uuid = Uuid::from_u128(2832);
                    scheduled_turn.turn_index = 0;
                    scheduled_turn.num_turns = 1;
                    let credit = turn.to_issued_credit(0, 0, None);
                    let observer = NativeMetricsObserver::new(clock.clone(), 0, config.clone());
                    let dispatch = async {
                        if cancellable {
                            dispatcher
                                .dispatch_turn_cancellable(
                                    turn,
                                    &observer,
                                    &|_| {},
                                    tokio_util::sync::CancellationToken::new(),
                                )
                                .await
                                .map(|outcome| outcome.unwrap())
                        } else {
                            dispatcher.dispatch_turn(turn, &observer, &|_| {}).await
                        }
                    };
                    let error = tokio::time::timeout(std::time::Duration::from_secs(5), dispatch)
                        .await
                        .unwrap()
                        .unwrap_err();
                    assert!(
                        format!("{error:#}")
                            .contains("gRPC endpoint requests do not support URL query parameters"),
                        "{error:#}"
                    );
                    let outcome = TurnDispatchOutcome {
                        completion_error:
                            aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                        terminal: ReplayTerminalStatus::Failed,
                        chat_capture: None,
                        start_ns: 0,
                        end_ns: 0,
                        last_content_ns: None,
                        response_text: String::new(),
                        model_response: Default::default(),
                        prompt_tokens: None,
                        completion_tokens: None,
                        http: Default::default(),
                    };
                    let processor = CapturePhaseProcessor {
                        capture: capture.clone(),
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
                    };
                    processor.process(&credit, &outcome).await.unwrap();
                    let reports = dispatcher.reports.clone();
                    reports.finish_reports().await.unwrap();
                    let (accumulator, records) = capture.take_streamed();
                    assert_eq!(records.len(), 1);
                    assert_eq!(
                        records[0].ingest.tokens.client_input, measured,
                        "workers={workers} cancellable={cancellable} sketch={sketch} issued={issued:?} measured={measured:?}"
                    );
                    assert!(!records[0].ingest.synthesized_pre_transport);
                    let summary =
                        accumulator.export_results(&ExportContext::phase(MetricsPhase::Profiling));
                    assert_eq!(
                        summary.finite_value(MetricTagId::ErrorRequestCount),
                        Some(1.0)
                    );
                    assert_eq!(
                        summary.finite_value(MetricTagId::ErrorInputSequenceLength),
                        measured.map(|n| n as f64)
                    );
                    if cancellable {
                        // Use real scheduler settlement and canonical artifact
                        // projection in addition to direct error propagation.
                        let runtime =
                            aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
                                clock.clone(),
                                0,
                                Rc::new(dispatcher),
                                aiperf_workloads::timing::StopConfig::default(),
                                false,
                                aiperf_workloads::timing::cancellation::Phase::Profiling,
                            );
                        runtime.add_record_processor(Rc::new(CapturePhaseProcessor {
                            capture: capture.clone(),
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
                        }));
                        let (completed, completion) = tokio::sync::oneshot::channel();
                        // Preserve the dataset turn's deferred identity. An
                        // AuthoredTurn is already issuer-materialized and is
                        // refused by the threaded native gRPC command.
                        assert!(runtime.issue_turn_with_hooks_and_cancellation(
                            scheduled_turn,
                            0,
                            None,
                            Box::new(|_| {}),
                            Box::new(move |credit, outcome| {
                                let credit = credit.clone();
                                let outcome = outcome.clone();
                                Box::pin(async move {
                                    let _ = completed.send((credit, outcome));
                                })
                            }),
                            Some(tokio_util::sync::CancellationToken::new()),
                        ));
                        let (credit, outcome) =
                            tokio::time::timeout(std::time::Duration::from_secs(5), completion)
                                .await
                                .unwrap()
                                .unwrap();
                        assert_eq!(outcome.terminal, ReplayTerminalStatus::Failed);
                        let terminal = aiperf_engine::request::turn_execution::integration_support::finalize_terminal_processing_for_probe(&runtime).await;
                        assert!(terminal.ordinary_error().is_none());
                        let (fold, settled) = capture.take_streamed();
                        assert_eq!(settled.len(), 1);
                        assert_eq!(settled[0].uuid, credit.turn_uuid);
                        assert_eq!(settled[0].ingest.tokens.client_input, measured);
                        assert!(!settled[0].ingest.synthesized_pre_transport);
                        let mut jsonl = Vec::new();
                        aiperf_results::records::writers::write_record_jsonl_row(
                            &mut jsonl,
                            &settled[0],
                            &config,
                            false,
                            &OutputsWallClock::Virtual,
                        )
                        .unwrap();
                        assert_eq!(jsonl.last(), Some(&b'\n'));
                        let row: serde_json::Value = serde_json::from_slice(&jsonl).unwrap();
                        let error_isl = &row["metrics"]
                            [MetricTagId::ErrorInputSequenceLength.as_str()]["value"];
                        assert_eq!(error_isl.as_f64(), measured.map(|n| n as f64));
                        assert!(row["error"].is_object());
                        assert_eq!(
                            fold.export_results(&ExportContext::phase(MetricsPhase::Profiling))
                                .finite_value(MetricTagId::ErrorRequestCount),
                            Some(1.0)
                        );
                        assert_eq!(runtime.active_session_count(), 0);
                    }
                    reports.seal_reports().await.unwrap();
                    backend.drain_records(1).unwrap();
                    backend.shutdown().await.unwrap();
                }
            }
        }
    };
    tokio::task::LocalSet::new().run_until(proof).await;
}
