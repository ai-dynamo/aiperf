// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use aiperf_core::endpoints::models::EndpointResult;
use aiperf_core::model::exchange::credit::CreditIdentity;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;

use aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata;
use anyhow::{Result, bail};
use bytes::Bytes;
use prost::Message;
use tokio::sync::mpsc;
use uuid::Uuid;
use {
    aiperf_core::endpoints::GrpcFrameDecode, aiperf_core::endpoints::GrpcOperationCleanup,
    aiperf_core::endpoints::GrpcResponseSequence, aiperf_core::endpoints::GrpcSequenceCommit,
    aiperf_core::endpoints::PreparedGrpcOperation, aiperf_core::endpoints::RawCapturePolicy,
    aiperf_core::endpoints::vllm_grpc_abort_request,
};
use {
    aiperf_core::grpc_protocols::GrpcApplicationRequest,
    aiperf_core::grpc_protocols::GrpcMethodCardinality,
    aiperf_core::grpc_protocols::GrpcMethodDescriptor,
    aiperf_core::grpc_protocols::GrpcResponseFrame, aiperf_core::grpc_protocols::GrpcTransportEnd,
};

use {
    aiperf_core::grpc_protocols::vllm::ABORT_METHOD,
    aiperf_core::grpc_protocols::vllm::AbortRequest,
};

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::TextResponse;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use {
    aiperf_core::model::exchange::measure::ModelResponseMetadata,
    aiperf_core::model::exchange::measure::TurnDispatchOutcome,
};
use {
    aiperf_core::request_execution::dispatch::DispatchResult,
    aiperf_core::request_execution::dispatch::PreparedEndpointBinding,
    aiperf_core::request_execution::dispatch::Request,
    aiperf_core::request_execution::dispatch::RequestExecutor,
};

use super::*;
use {
    aiperf_core::request_execution::dispatch::PendingRequestReport,
    aiperf_core::request_execution::dispatch::RawRequestExchange,
};

#[derive(Debug)]
struct EmptySequence;

impl GrpcResponseSequence for EmptySequence {
    fn decode(&mut self, _frame: &GrpcResponseFrame) -> EndpointResult<GrpcFrameDecode> {
        unreachable!("the materialization test does not dispatch a response")
    }

    fn finish(self: Box<Self>, _end: GrpcTransportEnd) -> EndpointResult<GrpcSequenceCommit> {
        Ok(GrpcSequenceCommit::default())
    }
}

struct GrpcOnlyMaterializer {
    turn: TurnToSend,
    seen_request_id: Rc<Cell<Option<Uuid>>>,
}

impl CreditMaterializer for GrpcOnlyMaterializer {
    fn materialize(
        &self,
        _identity: CreditIdentity,
        _request_id: Uuid,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend> {
        bail!("ordinary materialization must not run for a gRPC worker")
    }

    fn materialize_grpc(
        &self,
        _identity: CreditIdentity,
        request_id: Uuid,
        _capture: RawCapturePolicy,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<(TurnToSend, PreparedGrpcOperation)> {
        self.seen_request_id.set(Some(request_id));
        let request = GrpcApplicationRequest::new(
            &GrpcMethodDescriptor::new("/test.Runtime/Infer", GrpcMethodCardinality::Unary),
            [Bytes::copy_from_slice(request_id.as_bytes())],
        )?;
        Ok((
            self.turn.clone(),
            PreparedGrpcOperation::new(request, Default::default(), None, Box::new(EmptySequence))
                .with_cleanup_control(GrpcOperationCleanup::new(
                    vllm_grpc_abort_request(request_id),
                    BTreeMap::new(),
                    format!("{request_id}:abort"),
                )),
        ))
    }
}

fn deferred_turn(uuid: Uuid) -> PreparedTurn {
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: "session".to_string(),
        responses_continuation_keys: None,
        request: Request {
            uuid,
            input_length: 1,
            max_output_tokens: 1,
            prompt_text: None,
            body: None,
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: false,
            x_correlation_id: Some("session".to_string()),
            is_final_turn: true,
            response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            image_count: None,
            num_choices: None,
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
            current_turn_boundary: None,
            asks_for_one_token: false,
        },
        model: "model".to_string(),
        endpoint: PreparedEndpointBinding::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: aiperf_core::registry::EndpointId::new("kserve_v2_infer").unwrap(),
        }),
        endpoint_aware: false,
        allows_response_chaining: true,
        data_policy: TurnDataPolicy::ordinary(),
        deferred: Some(CreditIdentity {
            cache_bust: None,
            conversation_id: "conversation".to_string(),
            x_correlation_id: "session".to_string(),
            turn_index: 0,
            num_turns: 1,
        }),
    }
}

fn co_located_context() -> MeasuredContext {
    MeasuredContext {
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        arrival_ns: 0,
        input_length: 3,
        requested_output_length: 2,
        metadata: RequestMetricMetadata::default(),
        report: aiperf_core::request_execution::dispatch::ReportDemand {
            ingest: aiperf_core::request_execution::dispatch::IngestDemand::None,
            raw_exchange: false,
            response_capture: false,
        },
        control_policy: super::tests::control_policy(),
    }
}

struct PhaseCreditMaterializer {
    seen: Rc<Cell<Option<aiperf_core::model::exchange::credit::CreditPhase>>>,
}

impl CreditMaterializer for PhaseCreditMaterializer {
    fn materialize(
        &self,
        _identity: CreditIdentity,
        request_id: Uuid,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend> {
        self.seen.set(Some(phase));
        let mut turn = materialized_turn(request_id);
        turn.credit_phase = phase;
        Ok(turn)
    }

    fn materialize_grpc(
        &self,
        identity: CreditIdentity,
        request_id: Uuid,
        capture: RawCapturePolicy,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<(TurnToSend, PreparedGrpcOperation)> {
        self.seen.set(Some(phase));
        let mut turn = materialized_turn(request_id);
        turn.credit_phase = phase;
        GrpcOnlyMaterializer {
            turn,
            seen_request_id: Rc::new(Cell::new(None)),
        }
        .materialize_grpc(identity, request_id, capture, phase)
    }
}

#[tokio::test(flavor = "current_thread")]
async fn co_located_grpc_materialization_preserves_each_active_phase() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use aiperf_core::model::exchange::credit::CreditPhase;
            for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
                for prepared in [false, true] {
                    let seen = Rc::new(Cell::new(None));
                    let executor = {
                        let sink = LifecycleSink {
                            clock: aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
                            terminal:
                                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                            lifecycle: Arc::new(CoLocatedLifecycle::default()),
                        };
                        let clock = sink.clock.clone();
                        CoLocatedExecutor::new(
                            sink,
                            Some(Box::new(PhaseCreditMaterializer { seen: seen.clone() })),
                            clock,
                        )
                    };
                    let mut reports = super::tests::report_channel(&executor, 0);
                    let mut context = co_located_context();
                    context.credit_phase = phase;
                    let request_id = Uuid::from_u128(0xac71);
                    if prepared {
                        executor
                            .execute_measured(deferred_turn(request_id), context, &|_| {})
                            .await
                            .unwrap();
                    } else {
                        let mut turn = materialized_turn(request_id);
                        turn.credit_phase = phase;
                        executor
                            .execute_turn_measured(turn, "model", context, &|_| {})
                            .await
                            .unwrap();
                    }
                    assert_eq!(seen.get(), Some(phase));
                    let (sealed, ready) = tokio::join!(
                        executor.seal_reports(),
                        super::tests::accept_reports(&mut reports, 1)
                    );
                    sealed.unwrap();
                    assert_eq!(ready.len(), 1);
                    executor.shutdown().await.unwrap();
                }
            }
        })
        .await;
}

#[test]
fn routed_http_and_grpc_materialization_preserve_explicit_active_phase() {
    use aiperf_core::model::exchange::credit::CreditPhase;
    for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
        for grpc in [false, true] {
            let request_id = Uuid::from_u128(0xface);
            let seen = Rc::new(Cell::new(None));
            let materializer = PhaseCreditMaterializer { seen: seen.clone() };
            let (main, _main_rx) = mpsc::unbounded_channel();
            let mut context = co_located_context();
            // Metric phase is deliberately still its default Profiling value:
            // materialization must consume the explicit execution-phase carrier.
            context.credit_phase = phase;
            let command = CreditCommand {
                report_lease: ReportLease::new(request_id, 1, co_located_context().report),
                turn: deferred_turn(request_id),
                context,
                worker: 0,
                events: CreditReportTx { main, worker: 0 },
                lease: Arc::new(CreditLease::accepted()),
                cancellation: PlacementCancellation::new(),
                turn_cancellation: CreditCancellation::none(),
                responses: CreditResponses::none(),
            };
            let prepared = materialize_credit(
                Some(&materializer),
                grpc.then_some(RawCapturePolicy::Disabled),
                command,
                |_| EndpointResolution::Unsupported,
            )
            .unwrap_or_else(|_| panic!("worker materializes the active phase"));
            assert_eq!(seen.get(), Some(phase));
            assert_eq!(prepared.context.credit_phase, phase);
            match prepared.dispatch {
                PreparedCreditDispatch::Turn(turn) => {
                    assert!(!grpc);
                    assert_eq!(turn.request.uuid, request_id);
                }
                PreparedCreditDispatch::Grpc(dispatch) => {
                    assert!(grpc);
                    assert_eq!(dispatch.into_parts().0.request.uuid, request_id);
                }
            }
        }
    }
}

struct DimensionMaterializer {
    turn: TurnToSend,
}

impl CreditMaterializer for DimensionMaterializer {
    fn materialize(
        &self,
        _identity: CreditIdentity,
        _request_id: Uuid,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend> {
        Ok(self.turn.clone())
    }

    fn materialize_grpc(
        &self,
        identity: CreditIdentity,
        request_id: Uuid,
        capture: RawCapturePolicy,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<(TurnToSend, PreparedGrpcOperation)> {
        GrpcOnlyMaterializer {
            turn: self.turn.clone(),
            seen_request_id: Rc::new(Cell::new(None)),
        }
        .materialize_grpc(identity, request_id, capture, phase)
    }
}

struct DimensionSink {
    clock: Rc<dyn Clock>,
    grpc: bool,
    resolves_endpoint: bool,
}

#[async_trait::async_trait(?Send)]
impl WorkerSink for DimensionSink {
    fn set_run_origin(&self, _origin_ns: i64) {}

    fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    fn inference_dimensions(&self, _turn: &TurnToSend) -> ModelEndpoint {
        unreachable!("the worker refresh resolves the final prepared request")
    }

    fn materialized_endpoint_url(&self, turn: &PreparedTurn) -> EndpointResolution {
        if !self.resolves_endpoint {
            return EndpointResolution::Unsupported;
        }
        let index = turn.request.url_index.expect("issuer-selected URL index");
        EndpointResolution::Resolved(if self.grpc {
            format!("grpc://backend-{index}")
        } else {
            format!(
                "http://backend-{index}{}",
                turn.request.endpoint_path.as_deref().unwrap_or("")
            )
        })
    }

    fn supports_response_streaming(&self) -> bool {
        false
    }

    fn grpc_materialization_policy(&self) -> Option<RawCapturePolicy> {
        self.grpc.then_some(RawCapturePolicy::Disabled)
    }
}

#[async_trait::async_trait(?Send)]
impl Dispatcher for DimensionSink {
    fn inference_dimensions(&self, request: &Request) -> ModelEndpoint {
        ModelEndpoint {
            // Like the native raw dispatcher, this is a run-level fallback,
            // not the model resolved by worker materialization.
            model: Some("alpha".to_owned()),
            endpoint_url: self.resolves_endpoint.then(|| {
                let index = request.url_index.expect("issuer-selected URL index");
                if self.grpc {
                    format!("grpc://backend-{index}")
                } else {
                    format!(
                        "http://backend-{index}{}",
                        request.endpoint_path.as_deref().unwrap_or("")
                    )
                }
            }),
        }
    }

    async fn dispatch_collect(
        &self,
        _turn: PreparedTurn,
        _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        unreachable!("dimension regression stops at measurement registration")
    }
}

fn assert_materialized_ingest_dimensions(
    sink: &DimensionSink,
    context: &MeasuredContext,
    uuid: Uuid,
    expected: &ModelEndpoint,
) {
    let observer = NativeMetricsObserver::new(sink.clock.clone(), 0, MetricsConfig::default());
    aiperf_core::request_execution::measure::begin_measured_request(&observer, uuid, context);
    observer.on_terminal_at(uuid, ReplayTerminalStatus::Completed, 1);
    let ingest = observer.snapshot_record(uuid, 0).expect("terminal ingest");
    assert_eq!(&ingest.dimensions, expected);
}

fn check_deferred_dimensions(credit: bool) {
    for grpc in [false, true] {
        for model in [Some("alpha"), Some("beta"), None] {
            for path in [Some("/per-turn"), None] {
                for resolves_endpoint in [false, true] {
                    let uuid = Uuid::from_u128(0xd1ae);
                    let sink = DimensionSink {
                        clock: aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
                        grpc,
                        resolves_endpoint,
                    };
                    let mut turn = materialized_turn(uuid);
                    turn.effective_model = model.map(str::to_owned);
                    turn.endpoint_path = path.map(str::to_owned);
                    // The issuer's URL choice must win over a materializer's
                    // placeholder before endpoint attribution is refreshed.
                    turn.url_index = Some(99);
                    let materializer = Rc::new(DimensionMaterializer { turn });
                    let mut deferred = deferred_turn(uuid);
                    deferred.model = "alpha".to_owned();
                    deferred.request.url_index = Some(7);
                    let mut context = co_located_context();
                    context.metadata.dimensions = ModelEndpoint {
                        // Distinct from PreparedTurn's alpha fallback: None
                        // must preserve prior attribution, not copy the fallback.
                        model: Some(
                            if model.is_none() {
                                "prior-model"
                            } else {
                                "alpha"
                            }
                            .to_owned(),
                        ),
                        endpoint_url: Some("prior-endpoint".to_owned()),
                    };
                    if credit {
                        let (main, _receiver) = mpsc::unbounded_channel();
                        let command = CreditCommand {
                            report_lease: ReportLease::new(uuid, 1, context.report),
                            turn: deferred,
                            context,
                            worker: 0,
                            events: CreditReportTx { main, worker: 0 },
                            lease: Arc::new(CreditLease::accepted()),
                            cancellation: PlacementCancellation::new(),
                            turn_cancellation: CreditCancellation::none(),
                            responses: CreditResponses::none(),
                        };
                        let prepared = materialize_credit(
                            Some(materializer.as_ref()),
                            sink.grpc_materialization_policy(),
                            command,
                            |turn| sink.materialized_endpoint_url(turn),
                        )
                        .unwrap_or_else(|_| panic!("deferred credit materializes"));
                        context = prepared.context;
                    } else {
                        let (_dispatch, _session) = report_lifecycle::materialize_operation(
                            &sink,
                            Some(materializer),
                            deferred,
                            &mut context,
                        )
                        .expect("deferred awaited operation materializes");
                    }
                    let expected = ModelEndpoint {
                        model: Some(model.unwrap_or("prior-model").to_owned()),
                        endpoint_url: Some(if resolves_endpoint {
                            if grpc {
                                "grpc://backend-7".to_owned()
                            } else {
                                format!("http://backend-7{}", path.unwrap_or(""))
                            }
                        } else {
                            "prior-endpoint".to_owned()
                        }),
                    };
                    assert_materialized_ingest_dimensions(&sink, &context, uuid, &expected);
                }
            }
        }
    }
}

fn materialize_dimension_context(
    sink: &impl WorkerSink,
    turn: TurnToSend,
    assigned_index: u32,
    credit: bool,
) -> MeasuredContext {
    let uuid = turn.uuid;
    let materializer = Rc::new(DimensionMaterializer { turn });
    let mut deferred = deferred_turn(uuid);
    deferred.request.url_index = Some(assigned_index);
    let mut context = co_located_context();
    context.metadata.dimensions = ModelEndpoint {
        model: Some("alpha".to_owned()),
        endpoint_url: Some("prior-endpoint".to_owned()),
    };
    if credit {
        let (main, _receiver) = mpsc::unbounded_channel();
        let command = CreditCommand {
            report_lease: ReportLease::new(uuid, 1, context.report),
            turn: deferred,
            context,
            worker: 0,
            events: CreditReportTx { main, worker: 0 },
            lease: Arc::new(CreditLease::accepted()),
            cancellation: PlacementCancellation::new(),
            turn_cancellation: CreditCancellation::none(),
            responses: CreditResponses::none(),
        };
        materialize_credit(
            Some(materializer.as_ref()),
            sink.grpc_materialization_policy(),
            command,
            |turn| sink.materialized_endpoint_url(turn),
        )
        .unwrap_or_else(|_| panic!("deferred dimension credit materializes"))
        .context
    } else {
        let _ = report_lifecycle::materialize_operation(
            sink,
            Some(materializer),
            deferred,
            &mut context,
        )
        .expect("deferred dimension operation materializes");
        context
    }
}

fn dimension_http_sink(clock: Rc<dyn Clock>, sagemaker: bool) -> TransportSink {
    use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
    let mut table = PreparedEndpointTable::new();
    let config = RawEndpointConfig {
        urls: vec![
            "http://authored-0".to_owned(),
            "http://authored-1".to_owned(),
        ],
        sagemaker: sagemaker.then(
            || aiperf_core::model::exchange::endpoint::SageMakerRouting {
                endpoint_name: Some("fixture-endpoint".to_owned()),
                ..Default::default()
            },
        ),
        ..Default::default()
    };
    table
        .push(
            EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
                    config,
                )
                .unwrap(),
        )
        .unwrap();
    TransportSink::new(clock, 0, "http://fallback", "alpha", false)
        .with_prepared_endpoints(Rc::new(table))
}

#[test]
fn deferred_dimensions_real_http_binding_covers_sagemaker_templates_and_failures() {
    for credit in [false, true] {
        for sagemaker in [false, true] {
            for streaming in [false, true] {
                let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
                let sink = dimension_http_sink(clock.clone(), sagemaker);
                let uuid = Uuid::from_u128(0xd1ae);
                let mut turn = materialized_turn(uuid);
                turn.endpoint = aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
                    PreparedEndpointReference {
                        key: EndpointKey::from_index(0),
                        endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
                    },
                );
                turn.effective_model = Some("beta".to_owned());
                turn.streaming = streaming;
                turn.endpoint_path = Some("/v1/models/{model_name}:predict".to_owned());
                turn.url_index = Some(0);
                let suffix = if sagemaker {
                    if streaming {
                        "/endpoints/fixture-endpoint/invocations-response-stream"
                    } else {
                        "/endpoints/fixture-endpoint/invocations"
                    }
                } else {
                    "/v1/models/beta:predict"
                };
                let expected = format!("http://authored-1{suffix}");
                let context = materialize_dimension_context(&sink, turn.clone(), 1, credit);
                assert_eq!(
                    context.metadata.dimensions.endpoint_url.as_deref(),
                    Some(expected.as_str())
                );
                let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
                aiperf_core::request_execution::measure::begin_measured_request(
                    &observer, uuid, &context,
                );
                observer.on_terminal_at(uuid, ReplayTerminalStatus::Completed, 1);
                assert_eq!(
                    observer
                        .snapshot_record(uuid, 0)
                        .unwrap()
                        .dimensions
                        .endpoint_url,
                    Some(expected)
                );

                let context = materialize_dimension_context(&sink, turn.clone(), 99, credit);
                assert_eq!(
                    context.metadata.dimensions.endpoint_url, None,
                    "invalid assigned index clears provisional URL"
                );
                if !sagemaker {
                    turn.endpoint_path = Some("grpc://invalid/target".to_owned());
                    let context = materialize_dimension_context(&sink, turn, 1, credit);
                    assert_eq!(
                        context.metadata.dimensions.endpoint_url, None,
                        "invalid materialized target clears provisional URL"
                    );
                }
            }
        }
    }
}

#[test]
fn deferred_dimensions_native_grpc_uses_only_restored_authority_index() {
    use crate::transports::grpc::sink::{GrpcTransportSink, GrpcTransportSinkConfig};
    let sink = GrpcTransportSink::new(
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
        0,
        &["grpc://grpc-0".to_owned(), "grpc://grpc-1".to_owned()],
        "alpha",
        GrpcTransportSinkConfig::default(),
    )
    .unwrap();
    for credit in [false, true] {
        let mut turn = materialized_turn(Uuid::from_u128(0xd1ae));
        turn.effective_model = Some("beta".to_owned());
        turn.endpoint_path = Some("/ignored/{model_name}".to_owned());
        turn.url_index = Some(0);
        let context = materialize_dimension_context(&sink, turn.clone(), 1, credit);
        assert_eq!(
            context.metadata.dimensions,
            ModelEndpoint {
                model: Some("beta".to_owned()),
                endpoint_url: Some("grpc://grpc-1".to_owned()),
            }
        );
        let context = materialize_dimension_context(&sink, turn, 99, credit);
        assert_eq!(context.metadata.dimensions.endpoint_url, None);
    }
}

#[tokio::test]
async fn deferred_dimensions_http_no_table_is_not_an_authoritative_route() {
    let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
    let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
    let sink = TransportSink::new(clock, 0, "http://fallback", "alpha", false);
    let mut turn = materialized_turn(Uuid::from_u128(0xd1ae));
    turn.effective_model = Some("beta".to_owned());
    turn.endpoint_path = Some("/v1/models/{model_name}:predict".to_owned());
    // Standalone probes do not make the missing prepared table dispatchable.
    let mut report = PendingRequestReport::new(
        turn.uuid,
        aiperf_core::request_execution::dispatch::ReportDemand {
            ingest: aiperf_core::request_execution::dispatch::IngestDemand::None,
            raw_exchange: false,
            response_capture: false,
        },
        aiperf_core::request_execution::dispatch::OperationControlPolicy {
            context_overflow_substrings: Arc::from([]),
            classify_context_overflow: |_, _| false,
        },
    );
    let error = sink
        .dispatch_collect(
            PreparedTurn::from_turn(turn.clone(), "alpha"),
            &observer,
            &|_| {},
            &mut report,
        )
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("without a prepared table"),
        "{error:#}"
    );
    for credit in [false, true] {
        let context = materialize_dimension_context(&sink, turn.clone(), 0, credit);
        assert_eq!(context.metadata.dimensions.endpoint_url, None);
    }
}

#[test]
fn deferred_dimensions_non_deferred_preserves_body_and_attribution() {
    use aiperf_core::segment_store::body_plan::RequestBody;

    const BODY: &[u8] = br#"{"model":"beta","messages":[]}"#;
    for credit in [false, true] {
        let uuid = Uuid::from_u128(0xc01a);
        let sink = DimensionSink {
            clock: aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
            grpc: false,
            resolves_endpoint: false,
        };
        let mut turn = materialized_turn(uuid);
        turn.effective_model = Some("beta".to_owned());
        turn.request_body = Some(RequestBody::wire(Bytes::from_static(BODY)));
        let prepared = PreparedTurn::from_turn(turn, "alpha");
        let mut context = co_located_context();
        context.metadata.dimensions = ModelEndpoint {
            model: Some("beta".to_owned()),
            endpoint_url: Some("resolved-endpoint".to_owned()),
        };
        let expected = context.metadata.dimensions.clone();
        let dispatch = if credit {
            let (main, _receiver) = mpsc::unbounded_channel();
            let command = CreditCommand {
                report_lease: ReportLease::new(uuid, 1, context.report),
                turn: prepared,
                context,
                worker: 0,
                events: CreditReportTx { main, worker: 0 },
                lease: Arc::new(CreditLease::accepted()),
                cancellation: PlacementCancellation::new(),
                turn_cancellation: CreditCancellation::none(),
                responses: CreditResponses::none(),
            };
            let ready = materialize_credit(None, None, command, |_| {
                panic!("non-deferred credits must not refresh dimensions")
            })
            .unwrap_or_else(|_| panic!("non-deferred credit passes through"));
            context = ready.context;
            ready.dispatch
        } else {
            report_lifecycle::materialize_operation(&sink, None, prepared, &mut context)
                .expect("non-deferred operation passes through")
                .0
        };
        let PreparedCreditDispatch::Turn(turn) = dispatch else {
            panic!("HTTP body remains an ordinary prepared turn");
        };
        let Some(RequestBody::Wire(body)) = &turn.request.body else {
            panic!("prepared wire body remains byte-native");
        };
        assert_eq!(body.as_ref(), BODY);
        assert_eq!(body.as_ptr(), BODY.as_ptr());
        assert_eq!(turn.model, "beta");
        assert_materialized_ingest_dimensions(&sink, &context, uuid, &expected);
    }
}

#[test]
fn deferred_dimensions_credit_refreshes_resolved_model_and_endpoint() {
    check_deferred_dimensions(true);
}

#[test]
fn deferred_dimensions_awaited_refreshes_resolved_model_and_endpoint() {
    check_deferred_dimensions(false);
}

#[test]
fn to_issued_credit_carries_dag_identity() {
    let request_id = Uuid::from_u128(0xd4a6);
    let turn = TurnToSend {
        agent_depth: 2,
        parent_correlation_id: Some("parent-session".to_string()),
        root_correlation_id: Some("root-session".to_string()),
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        ..materialized_turn(request_id)
    };
    let credit = turn.to_issued_credit(7, 11, Some(3));
    assert_eq!(credit.agent_depth, 2);
    assert_eq!(
        credit.parent_correlation_id.as_deref(),
        Some("parent-session")
    );
    assert_eq!(credit.root_correlation_id.as_deref(), Some("root-session"));
}

#[test]
fn grpc_credit_materialization_is_worker_local_and_keeps_issuer_uuid() {
    let request_id = Uuid::from_u128(0xfeed);
    let seen_request_id = Rc::new(Cell::new(None));
    let materializer = GrpcOnlyMaterializer {
        turn: materialized_turn(request_id),
        seen_request_id: seen_request_id.clone(),
    };
    let (main, _main_rx) = mpsc::unbounded_channel();
    let command = CreditCommand {
        report_lease: ReportLease::new(request_id, 1, co_located_context().report),
        turn: deferred_turn(request_id),
        context: MeasuredContext {
            credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            arrival_ns: 0,
            input_length: 1,
            requested_output_length: 1,
            metadata: RequestMetricMetadata::default(),
            report: aiperf_core::request_execution::dispatch::ReportDemand {
                ingest: aiperf_core::request_execution::dispatch::IngestDemand::None,
                raw_exchange: false,
                response_capture: false,
            },
            control_policy: super::tests::control_policy(),
        },
        worker: 0,
        events: CreditReportTx { main, worker: 0 },
        lease: Arc::new(CreditLease::accepted()),
        cancellation: PlacementCancellation::new(),
        turn_cancellation: CreditCancellation::none(),
        responses: CreditResponses::none(),
    };

    let prepared = materialize_credit(
        Some(&materializer),
        Some(RawCapturePolicy::Disabled),
        command,
        |_| EndpointResolution::Unsupported,
    )
    .unwrap_or_else(|_| panic!("gRPC worker materializes the operation"));

    assert_eq!(seen_request_id.get(), Some(request_id));
    let PreparedCreditDispatch::Grpc(dispatch) = prepared.dispatch else {
        panic!("gRPC worker must receive the byte-native carrier");
    };
    let (turn, operation) = dispatch.into_parts();
    assert_eq!(turn.request.uuid, request_id);
    assert!(
        turn.request.body.is_none(),
        "byte-native operation remains bodyless through worker materialization"
    );
    let cleanup = operation
        .cleanup_control()
        .expect("the byte-native carrier keeps endpoint-owned Abort control");
    assert_eq!(cleanup.application().method(), ABORT_METHOD);
    assert_eq!(cleanup.request_id(), format!("{request_id}:abort"));
    let abort = AbortRequest::decode(cleanup.application().messages()[0].clone())
        .expect("native Control.Abort request decodes");
    assert_eq!(abort.request_ids, vec![request_id.to_string()]);
    assert_eq!(
        operation.request().messages(),
        &[Bytes::copy_from_slice(request_id.as_bytes())]
    );
}

struct CoLocatedGrpcSink {
    clock: Rc<dyn Clock>,
    seen_operation: Arc<Mutex<Option<Bytes>>>,
}

#[async_trait::async_trait(?Send)]
impl WorkerSink for CoLocatedGrpcSink {
    fn set_run_origin(&self, _origin_ns: i64) {}

    fn supports_response_streaming(&self) -> bool {
        false
    }

    fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    fn inference_dimensions(
        &self,
        _turn: &TurnToSend,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        aiperf_core::model::metrics::ModelEndpoint::default()
    }

    fn grpc_materialization_policy(&self) -> Option<RawCapturePolicy> {
        Some(RawCapturePolicy::Disabled)
    }
}

#[async_trait::async_trait(?Send)]
impl Dispatcher for CoLocatedGrpcSink {
    fn inference_dimensions(
        &self,
        _request: &Request,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        aiperf_core::model::metrics::ModelEndpoint::default()
    }

    fn supports_response_streaming(&self) -> bool {
        false
    }

    async fn dispatch_collect(
        &self,
        _turn: PreparedTurn,
        _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        unreachable!("co-located gRPC must dispatch its prepared operation")
    }

    async fn dispatch_prepared_grpc_collect_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _cancellation: tokio_util::sync::CancellationToken,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let (_turn, operation) = dispatch.into_parts();
        *self.seen_operation.lock().expect("test operation lock") =
            Some(operation.request().messages()[0].clone());
        Ok({
            let request_payload = Bytes::new();
            let record = RequestRecord::default();
            report.freeze_control(record.error.as_ref()).unwrap();
            if report.demand.raw_exchange {
                report
                    .capture_exchange(RawRequestExchange {
                        request_payload,
                        record,
                    })
                    .unwrap();
            }
            DispatchResult {
                grpc_commit: None,
                provider_origin: None,
                outcome: TurnDispatchOutcome {
                    completion_error:
                        aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                    chat_capture: None,
                    start_ns: 0,
                    end_ns: 1,
                    last_content_ns: None,
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                    response_text: String::new(),
                    model_response: ModelResponseMetadata::default(),
                    prompt_tokens: None,
                    completion_tokens: None,
                    http: aiperf_core::model::exchange::measure::RequestTrace::default(),
                },
            }
        })
    }
}

struct CoLocatedGrpcBuilder {
    request_id: Uuid,
    seen_operation: Arc<Mutex<Option<Bytes>>>,
}

impl ExecutionSinkBuilder for CoLocatedGrpcBuilder {
    type Sink = CoLocatedGrpcSink;

    fn label(&self) -> &'static str {
        "co-located-grpc"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, _worker_id: usize) -> Result<Self::Sink> {
        Ok(CoLocatedGrpcSink {
            clock,
            seen_operation: self.seen_operation.clone(),
        })
    }

    fn build_credit_materializer(&self) -> Result<Option<Box<dyn CreditMaterializer>>> {
        Ok(Some(Box::new(GrpcOnlyMaterializer {
            turn: materialized_turn(self.request_id),
            seen_request_id: Rc::new(Cell::new(None)),
        })))
    }
}

#[tokio::test(flavor = "current_thread")]
async fn one_worker_grpc_execution_carries_the_typed_operation_to_the_sink() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let request_id = Uuid::from_u128(0xc0110ca7ed);
            let seen_operation = Arc::new(Mutex::new(None));
            let clock: Rc<dyn Clock> =
                aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
            let executor = build_native(
                CoLocatedGrpcBuilder {
                    request_id,
                    seen_operation: seen_operation.clone(),
                },
                1,
                clock,
                aiperf_core::clock::RealClockAnchor::now(),
                None,
            )
            .expect("one worker builds a co-located executor");
            let mut reports = super::tests::report_channel(executor.as_ref(), 0);

            executor
                .execute_turn_measured(
                    materialized_turn(request_id),
                    "model",
                    MeasuredContext {
                        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                        arrival_ns: 0,
                        input_length: 3,
                        requested_output_length: 2,
                        metadata: RequestMetricMetadata::default(),
                        report: aiperf_core::request_execution::dispatch::ReportDemand {
                            ingest: aiperf_core::request_execution::dispatch::IngestDemand::None,
                            raw_exchange: false,
                            response_capture: false,
                        },
                        control_policy: super::tests::control_policy(),
                    },
                    &|_| {},
                )
                .await
                .expect("co-located execution accepts the byte-native operation");

            assert_eq!(
                seen_operation
                    .lock()
                    .expect("test operation lock")
                    .as_deref(),
                Some(request_id.as_bytes().as_slice()),
                "the operation delivered to the sink retains the endpoint's typed protobuf bytes"
            );

            let (sealed, ready) = tokio::join!(
                executor.seal_reports(),
                super::tests::accept_reports(&mut reports, 1)
            );
            sealed.unwrap();
            assert_eq!(ready.len(), 1);
            executor.shutdown().await.unwrap();
        })
        .await;
}

type PreparedSchedulerMetadata = (Option<u32>, Option<i64>, bool);
type MeasuredRequestDimensions = (usize, usize, bool);

#[derive(Default)]
struct CoLocatedLifecycle {
    completed: Mutex<Vec<aiperf_core::model::exchange::credit::CreditIdentity>>,
    discarded: Mutex<Vec<aiperf_core::model::exchange::credit::CreditIdentity>>,
    discard_attempts: Mutex<Vec<(CreditIdentity, Uuid)>>,
    live_generation: Mutex<Option<Uuid>>,
    generation_override: Mutex<Option<Uuid>>,
    prepared: Mutex<Vec<PreparedSchedulerMetadata>>,
    measured: Mutex<Vec<MeasuredRequestDimensions>>,
}

struct LifecycleMaterializer {
    turn: TurnToSend,
    lifecycle: Arc<CoLocatedLifecycle>,
}

#[async_trait::async_trait(?Send)]
impl CreditMaterializer for LifecycleMaterializer {
    fn materialize(
        &self,
        _identity: CreditIdentity,
        _request_id: Uuid,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend> {
        unreachable!("co-located gRPC only materializes typed operations")
    }

    fn materialize_grpc(
        &self,
        _identity: CreditIdentity,
        request_id: Uuid,
        _capture: RawCapturePolicy,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<(TurnToSend, PreparedGrpcOperation)> {
        *self
            .lifecycle
            .live_generation
            .lock()
            .expect("test lifecycle lock") = Some(request_id);
        let request = GrpcApplicationRequest::new(
            &GrpcMethodDescriptor::new("/test.Runtime/Infer", GrpcMethodCardinality::Unary),
            [Bytes::copy_from_slice(request_id.as_bytes())],
        )?;
        Ok((
            self.turn.clone(),
            PreparedGrpcOperation::new(request, Default::default(), None, Box::new(EmptySequence)),
        ))
    }

    async fn record_completed_response(
        &self,
        identity: &CreditIdentity,
        request_id: Uuid,
        response: aiperf_core::model::exchange::credit::TurnResponse,
        _grpc_commit: Option<Box<aiperf_core::endpoints::GrpcSequenceCommit>>,
    ) -> Result<()> {
        if response.terminal
            == aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Rejected
        {
            bail!("a rejected response must never reach the materializer commit");
        }
        if *self
            .lifecycle
            .live_generation
            .lock()
            .expect("test lifecycle lock")
            == Some(request_id)
        {
            self.lifecycle
                .completed
                .lock()
                .expect("test lifecycle lock")
                .push(identity.clone());
        }
        Ok(())
    }

    fn discard_session(&self, identity: &CreditIdentity, request_id: Uuid) {
        self.lifecycle
            .discard_attempts
            .lock()
            .expect("test lifecycle lock")
            .push((identity.clone(), request_id));
        let mut generation = self
            .lifecycle
            .live_generation
            .lock()
            .expect("test lifecycle lock");
        if *generation == Some(request_id) {
            self.lifecycle
                .discarded
                .lock()
                .expect("test lifecycle lock")
                .push(identity.clone());
            *generation = None;
        }
    }
}

struct LifecycleSink {
    clock: Rc<dyn Clock>,
    terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
    lifecycle: Arc<CoLocatedLifecycle>,
}

#[async_trait::async_trait(?Send)]
impl WorkerSink for LifecycleSink {
    fn set_run_origin(&self, _origin_ns: i64) {}

    fn supports_response_streaming(&self) -> bool {
        false
    }

    fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    fn inference_dimensions(
        &self,
        _turn: &TurnToSend,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        aiperf_core::model::metrics::ModelEndpoint::default()
    }

    fn grpc_materialization_policy(&self) -> Option<RawCapturePolicy> {
        Some(RawCapturePolicy::Disabled)
    }

    fn prepare_measurement<'a>(
        &'a self,
        _turn: &mut PreparedTurn,
        context: &mut MeasuredContext,
    ) -> Result<Option<Box<dyn WorkerOperationGuard + 'a>>> {
        self.lifecycle
            .measured
            .lock()
            .expect("test lifecycle lock")
            .push((
                context.input_length,
                context.requested_output_length,
                context.metadata.requested_output_tokens_authored,
            ));
        Ok(None)
    }
}

#[async_trait::async_trait(?Send)]
impl Dispatcher for LifecycleSink {
    fn inference_dimensions(
        &self,
        _request: &Request,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        aiperf_core::model::metrics::ModelEndpoint::default()
    }

    fn supports_response_streaming(&self) -> bool {
        false
    }

    async fn dispatch_collect(
        &self,
        _turn: PreparedTurn,
        _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        unreachable!("co-located gRPC must dispatch its prepared operation")
    }

    async fn dispatch_prepared_grpc_collect_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _cancellation: tokio_util::sync::CancellationToken,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let (turn, _operation) = dispatch.into_parts();
        self.lifecycle
            .prepared
            .lock()
            .expect("test lifecycle lock")
            .push((
                turn.request.url_index,
                turn.request.cancel_after_ns,
                turn.request.is_final_turn,
            ));
        if let Some(newer) = *self
            .lifecycle
            .generation_override
            .lock()
            .expect("test lifecycle lock")
        {
            *self
                .lifecycle
                .live_generation
                .lock()
                .expect("test lifecycle lock") = Some(newer);
        }
        Ok({
            let request_payload = Bytes::new();
            let record = RequestRecord::default();
            report.freeze_control(record.error.as_ref()).unwrap();
            if report.demand.raw_exchange {
                report
                    .capture_exchange(RawRequestExchange {
                        request_payload,
                        record,
                    })
                    .unwrap();
            }
            DispatchResult {
                grpc_commit: None,
                provider_origin: None,
                outcome: TurnDispatchOutcome {
                    completion_error:
                        aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                    chat_capture: None,
                    start_ns: 0,
                    end_ns: 1,
                    last_content_ns: None,
                    terminal: self.terminal,
                    response_text: "assistant reply".to_string(),
                    model_response: ModelResponseMetadata::default(),
                    prompt_tokens: None,
                    completion_tokens: None,
                    http: aiperf_core::model::exchange::measure::RequestTrace::default(),
                },
            }
        })
    }
}

#[tokio::test(flavor = "current_thread")]
async fn co_located_grpc_commits_completed_sessions_and_preserves_scheduler_metadata() {
    tokio::task::LocalSet::new().run_until(async {
    let request_id = Uuid::from_u128(0x515e);
    let lifecycle = Arc::new(CoLocatedLifecycle::default());
    let source_turn = TurnToSend {
        cancel_after_ns: Some(22),
        url_index: Some(3),
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        ..materialized_turn(request_id)
    };
    let executor: Rc<dyn RequestExecutor> = Rc::new({
        let sink = LifecycleSink {
            clock: aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
            terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            lifecycle: lifecycle.clone(),
        };
        let clock = sink.clock.clone();
        CoLocatedExecutor::new(
            sink,
            Some(Box::new(LifecycleMaterializer {
                turn: TurnToSend {
                    input_length: 17,
                    input_tokens: Some(17),
                    max_output_tokens: 19,
                    max_output_tokens_authored: false,
                    cache_bust_marker: None,
                    cache_bust_target: None,
                    outside_slice: false,
                    slice_lane: None,
                    output_token_limit_override: None,
                    ..materialized_turn(request_id)
                },
                lifecycle: lifecycle.clone(),
            })),
            clock,
        )
    });
            let mut reports = super::tests::report_channel(executor.as_ref(), 0);

    executor
        .execute_turn_measured(source_turn, "model", co_located_context(), &|_| {})
        .await
        .expect("completed typed dispatch");

    assert_eq!(
        lifecycle
            .completed
            .lock()
            .expect("test lifecycle lock")
            .len(),
        1
    );
    assert!(
        lifecycle
            .discarded
            .lock()
            .expect("test lifecycle lock")
            .is_empty()
    );
    assert_eq!(
        lifecycle
            .prepared
            .lock()
            .expect("test lifecycle lock")
            .as_slice(),
        &[(Some(3), Some(22), true)],
        "the materialized operation retains scheduler-selected target and cancellation policy"
    );
    assert_eq!(
        lifecycle
            .measured
            .lock()
            .expect("test lifecycle lock")
            .as_slice(),
        &[(17, 19, false)],
        "measurement uses the authoritative worker-materialized dimensions"
    );

            let (sealed, ready) = tokio::join!(executor.seal_reports(), super::tests::accept_reports(&mut reports, 1));
            sealed.unwrap();
            assert_eq!(ready.len(), 1);
            executor.shutdown().await.unwrap();

    }).await;
}

struct MismatchedUuidMaterializer {
    turn: TurnToSend,
    lifecycle: Arc<CoLocatedLifecycle>,
}

impl CreditMaterializer for MismatchedUuidMaterializer {
    fn materialize(
        &self,
        _identity: CreditIdentity,
        _request_id: Uuid,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend> {
        unreachable!("co-located gRPC only materializes typed operations")
    }

    fn materialize_grpc(
        &self,
        _identity: CreditIdentity,
        _request_id: Uuid,
        _capture: RawCapturePolicy,
        _phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<(TurnToSend, PreparedGrpcOperation)> {
        let request = GrpcApplicationRequest::new(
            &GrpcMethodDescriptor::new("/test.Runtime/Infer", GrpcMethodCardinality::Unary),
            [Bytes::from_static(b"uuid-mismatch")],
        )?;
        Ok((
            self.turn.clone(),
            PreparedGrpcOperation::new(request, Default::default(), None, Box::new(EmptySequence)),
        ))
    }

    fn discard_session(&self, identity: &CreditIdentity, _request_id: Uuid) {
        self.lifecycle
            .discarded
            .lock()
            .expect("test lifecycle lock")
            .push(identity.clone());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn co_located_grpc_discards_session_when_materializer_changes_uuid() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let request_id = Uuid::from_u128(0xbad);
            let lifecycle = Arc::new(CoLocatedLifecycle::default());
            let executor: Rc<dyn RequestExecutor> = Rc::new({
                let sink = LifecycleSink {
                    clock: aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                    lifecycle: lifecycle.clone(),
                };
                let clock = sink.clock.clone();
                CoLocatedExecutor::new(
                    sink,
                    Some(Box::new(MismatchedUuidMaterializer {
                        turn: materialized_turn(Uuid::from_u128(0xbade)),
                        lifecycle: lifecycle.clone(),
                    })),
                    clock,
                )
            });
            let mut reports = super::tests::report_channel(executor.as_ref(), 0);

            let error = executor
                .execute_turn_measured(
                    materialized_turn(request_id),
                    "model",
                    co_located_context(),
                    &|_| {},
                )
                .await
                .unwrap()
                .result
                .expect_err("changed UUID fails closed");
            assert!(error.to_string().contains("authoritative request UUID"));
            assert_eq!(
                lifecycle
                    .discarded
                    .lock()
                    .expect("test lifecycle lock")
                    .len(),
                1
            );

            let (sealed, ready) = tokio::join!(
                executor.seal_reports(),
                super::tests::accept_reports(&mut reports, 1)
            );
            sealed.unwrap();
            assert_eq!(ready.len(), 1);
            executor.shutdown().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn co_located_grpc_commits_non_completed_sessions_with_produced_content() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let request_id = Uuid::from_u128(0xfa11ed);
            let lifecycle = Arc::new(CoLocatedLifecycle::default());
            let executor: Rc<dyn RequestExecutor> = Rc::new({
                let sink = LifecycleSink {
                    clock: aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
                    terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Failed,
                    lifecycle: lifecycle.clone(),
                };
                let clock = sink.clock.clone();
                CoLocatedExecutor::new(
                    sink,
                    Some(Box::new(LifecycleMaterializer {
                        turn: materialized_turn(request_id),
                        lifecycle: lifecycle.clone(),
                    })),
                    clock,
                )
            });
            let mut reports = super::tests::report_channel(executor.as_ref(), 0);

            executor
                .execute_turn_measured(
                    materialized_turn(request_id),
                    "model",
                    co_located_context(),
                    &|_| {},
                )
                .await
                .expect("failed terminal is still a measured dispatch");

            assert_eq!(
                lifecycle
                    .completed
                    .lock()
                    .expect("test lifecycle lock")
                    .len(),
                1,
                "a failed terminal still commits its produced assistant content"
            );
            assert!(
                lifecycle
                    .discarded
                    .lock()
                    .expect("test lifecycle lock")
                    .is_empty(),
                "committing the terminal retains the session for its continuation"
            );

            let (sealed, ready) = tokio::join!(
                executor.seal_reports(),
                super::tests::accept_reports(&mut reports, 1)
            );
            sealed.unwrap();
            assert_eq!(ready.len(), 1);
            executor.shutdown().await.unwrap();
        })
        .await;
}

fn assert_rejected_generation_cleanup(
    lifecycle: &CoLocatedLifecycle,
    rejected_request_id: Uuid,
    newer_request_id: Uuid,
) {
    assert!(
        lifecycle
            .completed
            .lock()
            .expect("test lifecycle lock")
            .is_empty(),
        "a rejected terminal must not commit assistant content"
    );
    let attempts = lifecycle
        .discard_attempts
        .lock()
        .expect("test lifecycle lock");
    assert_eq!(attempts.len(), 1, "the uncommitted guard cleans up once");
    assert_eq!(attempts[0].1, rejected_request_id);
    drop(attempts);
    assert!(
        lifecycle
            .discarded
            .lock()
            .expect("test lifecycle lock")
            .is_empty(),
        "the rejected generation is already stale and must not remove its successor"
    );
    assert_eq!(
        *lifecycle
            .live_generation
            .lock()
            .expect("test lifecycle lock"),
        Some(newer_request_id),
        "generation-checked cleanup preserves the newer live session"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn co_located_rejected_terminal_never_commits_or_overwrites_newer_generation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let request_id = Uuid::from_u128(0x3847);
            let newer_request_id = Uuid::from_u128(0x3848);
            let lifecycle = Arc::new(CoLocatedLifecycle::default());
            *lifecycle
                .generation_override
                .lock()
                .expect("test lifecycle lock") = Some(newer_request_id);
            let executor: Rc<dyn RequestExecutor> = Rc::new({
                let sink = LifecycleSink {
                    clock: aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Rejected,
                    lifecycle: lifecycle.clone(),
                };
                let clock = sink.clock.clone();
                CoLocatedExecutor::new(
                    sink,
                    Some(Box::new(LifecycleMaterializer {
                        turn: materialized_turn(request_id),
                        lifecycle: lifecycle.clone(),
                    })),
                    clock,
                )
            });
            let mut reports = super::tests::report_channel(executor.as_ref(), 0);

            let reply = executor
                .execute_turn_measured(
                    materialized_turn(request_id),
                    "model",
                    co_located_context(),
                    &|_| {},
                )
                .await
                .expect("rejected terminal is still a measured dispatch");
            let outcome = reply
                .result
                .expect("the rejected outcome is not overwritten by a commit error");
            assert_eq!(
                outcome.outcome.terminal,
                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Rejected
            );
            assert_rejected_generation_cleanup(&lifecycle, request_id, newer_request_id);

            let (sealed, ready) = tokio::join!(
                executor.seal_reports(),
                super::tests::accept_reports(&mut reports, 1)
            );
            sealed.unwrap();
            assert_eq!(ready.len(), 1);
            executor.shutdown().await.unwrap();
        })
        .await;
}

/// Minimal worker sink modeling endpoint-owned Abort completion. The ordering
/// assertion below exercises the worker publication boundary, not only direct
/// sink dispatch.
struct AbortObservingWorkerSink {
    clock: Rc<dyn Clock>,
    started: RefCell<Option<tokio::sync::oneshot::Sender<()>>>,
    aborted: RefCell<Option<tokio::sync::oneshot::Sender<()>>>,
}

#[async_trait::async_trait(?Send)]
impl WorkerSink for AbortObservingWorkerSink {
    fn set_run_origin(&self, _origin_ns: i64) {}

    fn supports_response_streaming(&self) -> bool {
        false
    }

    fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    fn inference_dimensions(
        &self,
        _turn: &TurnToSend,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        aiperf_core::model::metrics::ModelEndpoint::default()
    }

    fn grpc_materialization_policy(&self) -> Option<RawCapturePolicy> {
        Some(RawCapturePolicy::Disabled)
    }
}

#[async_trait::async_trait(?Send)]
impl Dispatcher for AbortObservingWorkerSink {
    fn inference_dimensions(
        &self,
        _request: &Request,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        aiperf_core::model::metrics::ModelEndpoint::default()
    }

    fn supports_response_streaming(&self) -> bool {
        false
    }

    async fn dispatch_collect(
        &self,
        _turn: PreparedTurn,
        _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        unreachable!("the test must route a byte-native gRPC dispatch")
    }

    async fn dispatch_prepared_grpc_collect_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
        cancellation: tokio_util::sync::CancellationToken,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let (_, operation) = dispatch.into_parts();
        let cleanup = operation
            .cleanup_control()
            .expect("native vLLM operation retains endpoint-owned Abort control");
        assert_eq!(cleanup.application().method(), ABORT_METHOD);
        self.started
            .borrow_mut()
            .take()
            .expect("one worker dispatch start")
            .send(())
            .expect("test observes started dispatch");
        cancellation.cancelled().await;
        self.aborted
            .borrow_mut()
            .take()
            .expect("one provider Abort")
            .send(())
            .expect("test observes endpoint Abort");
        Ok({
            let request_payload = Bytes::from_static(b"generate-request");
            let record = RequestRecord {
                start_ns: 0,
                end_ns: Some(1),
                status: Some(499),
                responses: vec![Response::Text(TextResponse {
                    perf_ns: 0,
                    text: "partial".to_string(),
                    body: Bytes::from_static(b"partial-frame"),
                    content_type: Some("application/json".to_string()),
                })],
                error: Some(ErrorDetails {
                    kind: ErrorKind::Cancelled,
                    code: Some(499),
                    message: "cancelled after Generate submission".to_string(),
                    cause: None,
                    cause_chain: None,
                    response_observation: None,
                    timeout_deadline: None,
                    report_type_override: None,
                }),
                cleanup_error: Some(ErrorDetails {
                    kind: ErrorKind::Http,
                    code: Some(500),
                    message: "Abort diagnostic".to_string(),
                    cause: None,
                    cause_chain: None,
                    response_observation: None,
                    timeout_deadline: None,
                    report_type_override: None,
                }),
                trace: Some(TraceData {
                    error_timestamp_ns: Some(1),
                    ..TraceData::default()
                }),
                cancellation_ns: Some(1),
                ..RequestRecord::default()
            };
            report.freeze_control(record.error.as_ref()).unwrap();
            if report.demand.raw_exchange {
                report
                    .capture_exchange(RawRequestExchange {
                        request_payload,
                        record,
                    })
                    .unwrap();
            }
            DispatchResult {
                grpc_commit: None,
                provider_origin: None,
                outcome: TurnDispatchOutcome {
                    completion_error:
                        aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                    chat_capture: None,
                    start_ns: 0,
                    end_ns: 1,
                    last_content_ns: None,
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled,
                    response_text: String::new(),
                    model_response: ModelResponseMetadata::default(),
                    prompt_tokens: None,
                    completion_tokens: None,
                    http: aiperf_core::model::exchange::measure::RequestTrace::default(),
                },
            }
        })
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn worker_cancellation_publishes_raw_result_only_after_native_abort() {
    let watchdog: Rc<dyn Clock> = aiperf_core::clock::test_util::paused_clock::PausedClock::new();
    aiperf_core::clock::timeout(&watchdog, 2_000_000_000, async {
        let uuid = Uuid::from_u128(0xabba);
        let (main, mut returns) = mpsc::unbounded_channel();
        let cancellation = PlacementCancellation::new();
        let command = CreditCommand {
            report_lease: ReportLease::new(uuid, 1, {
                let mut context = co_located_context();
                context.report.raw_exchange = true;
                context.report
            }),
            turn: deferred_turn(uuid),
            context: MeasuredContext {
                credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                arrival_ns: 0,
                input_length: 1,
                requested_output_length: 1,
                metadata: RequestMetricMetadata::default(),
                report: aiperf_core::request_execution::dispatch::ReportDemand {
                    ingest: aiperf_core::request_execution::dispatch::IngestDemand::None,
                    raw_exchange: true,
                    response_capture: false,
                },
                control_policy: super::tests::control_policy(),
            },
            worker: 0,
            events: CreditReportTx { main, worker: 0 },
            lease: Arc::new(CreditLease::accepted()),
            cancellation: cancellation.clone(),
            turn_cancellation: CreditCancellation::none(),
            responses: CreditResponses::none(),
        };
        let materializer = GrpcOnlyMaterializer {
            turn: materialized_turn(uuid),
            seen_request_id: Rc::new(Cell::new(None)),
        };
        let command = materialize_credit(
            Some(&materializer),
            Some(RawCapturePolicy::Enabled),
            command,
            |_| EndpointResolution::Unsupported,
        )
        .unwrap_or_else(|_| panic!("worker materializes native vLLM operation"));
        let clock: Rc<dyn Clock> = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
        let observer = Rc::new(NativeMetricsObserver::new(
            clock.clone(),
            0,
            aiperf_core::model::metrics::MetricsConfig::default(),
        ));
        let (started_tx, started) = tokio::sync::oneshot::channel();
        let (aborted_tx, aborted) = tokio::sync::oneshot::channel();
        let sink = Rc::new(AbortObservingWorkerSink {
            clock,
            started: RefCell::new(Some(started_tx)),
            aborted: RefCell::new(Some(aborted_tx)),
        });
        let registry = Rc::new(WorkerReports::default());
        let (sender, mut reports) = mpsc::unbounded_channel();
        registry.configure(Arc::new(sender)).unwrap();
        let ticket = registry.accept(uuid, command.context.report).unwrap();
        let worker = execute_worker_credit(sink, Some(observer), command, None, None, 0, ticket);
        tokio::pin!(worker);
        tokio::select! {
            result = started => result.expect("worker starts native Generate"),
            _ = &mut worker => panic!("worker returned before starting native Generate"),
        }
        cancellation.cancel();
        tokio::pin!(aborted);
        let worker_completed = tokio::select! {
            biased;
            result = &mut aborted => {
                result.expect("native Abort completes");
                false
            }
            _report = returns.recv() => panic!("published terminal before native Abort"),
            _ = &mut worker => {
                aborted.await.expect("native Abort precedes worker completion");
                true
            }
        };
        let (report, ready) = if worker_completed {
            (
                returns.recv().await,
                super::tests::accept_reports(&mut reports, 1).await,
            )
        } else {
            let ((), report, ready) = tokio::join!(
                worker.as_mut(),
                returns.recv(),
                super::tests::accept_reports(&mut reports, 1)
            );
            (report, ready)
        };
        assert!(registry.cohort_done(registry.cohort()));
        let exchange = ready.into_iter().next().unwrap().exchange.unwrap();
        let report = report.expect("cancelled credit report");
        let CreditReportKind::CreditReturn(outcome) = report.report.kind else {
            panic!("cancelled gRPC credit must return measured raw evidence");
        };
        let measured = outcome
            .result
            .expect("cancelled gRPC credit remains measured");
        assert_eq!(
            measured.outcome.terminal,
            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled
        );
        assert_eq!(exchange.record.status, Some(499));
        assert_eq!(exchange.record.responses.len(), 1);
        assert_eq!(
            exchange
                .record
                .cleanup_error
                .as_ref()
                .map(|error| error.message.as_str()),
            Some("Abort diagnostic")
        );
    })
    .await
    .expect("worker cancellation completes after bounded native Abort");
}

#[tokio::test(flavor = "current_thread")]
async fn routed_rejected_terminal_never_commits_or_overwrites_newer_generation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let uuid = Uuid::from_u128(0x3849);
            let newer_request_id = Uuid::from_u128(0x3850);
            let lifecycle = Arc::new(CoLocatedLifecycle::default());
            *lifecycle
                .generation_override
                .lock()
                .expect("test lifecycle lock") = Some(newer_request_id);
            let (main, mut returns) = mpsc::unbounded_channel();
            let command = CreditCommand {
                report_lease: ReportLease::new(uuid, 1, co_located_context().report),
                turn: deferred_turn(uuid),
                context: co_located_context(),
                worker: 0,
                events: CreditReportTx { main, worker: 0 },
                lease: Arc::new(CreditLease::accepted()),
                cancellation: PlacementCancellation::new(),
                turn_cancellation: CreditCancellation::none(),
                responses: CreditResponses::none(),
            };
            let materializer = Rc::new(LifecycleMaterializer {
                turn: materialized_turn(uuid),
                lifecycle: lifecycle.clone(),
            });
            let command = materialize_credit(
                Some(materializer.as_ref()),
                Some(RawCapturePolicy::Disabled),
                command,
                |_| EndpointResolution::Unsupported,
            )
            .unwrap_or_else(|_| panic!("worker materializes the rejected operation"));
            let clock: Rc<dyn Clock> =
                aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
            let observer = Rc::new(NativeMetricsObserver::new(
                clock.clone(),
                0,
                aiperf_core::model::metrics::MetricsConfig::default(),
            ));
            let sink = Rc::new(LifecycleSink {
                clock,
                terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Rejected,
                lifecycle: lifecycle.clone(),
            });
            let registry = Rc::new(WorkerReports::default());
            let (sender, mut reports) = mpsc::unbounded_channel();
            registry.configure(Arc::new(sender)).unwrap();
            let ticket = registry.accept(uuid, command.context.report).unwrap();

            let ((), report, ready) = tokio::join!(
                execute_worker_credit(
                    sink,
                    Some(observer),
                    command,
                    None,
                    Some(materializer),
                    0,
                    ticket,
                ),
                returns.recv(),
                super::tests::accept_reports(&mut reports, 1)
            );

            let report = report.expect("rejected credit report");
            let CreditReportKind::CreditReturn(outcome) = report.report.kind else {
                panic!("rejected credit returns its measured outcome");
            };
            let outcome = outcome
                .result
                .expect("the rejected outcome is not overwritten by a commit error");
            assert_eq!(
                outcome.outcome.terminal,
                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Rejected
            );
            assert_rejected_generation_cleanup(&lifecycle, uuid, newer_request_id);
            assert_eq!(ready.len(), 1);
            assert!(registry.cohort_done(registry.cohort()));
        })
        .await;
}

#[test]
fn terminal_commit_policy_distinguishes_grpc_cancellation_from_http_abort() {
    for is_grpc in [false, true] {
        assert!(!should_commit_terminal(
            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Rejected,
            is_grpc
        ));
        assert!(should_commit_terminal(
            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            is_grpc
        ));
        assert!(should_commit_terminal(
            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Failed,
            is_grpc
        ));
        assert_eq!(
            should_commit_terminal(
                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled,
                is_grpc
            ),
            is_grpc
        );
    }
}
