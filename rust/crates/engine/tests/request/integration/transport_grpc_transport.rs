// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end native Tonic transport tests against an in-process OIP server.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use aiperf_core::clock::RealClock;
use aiperf_core::grpc_protocols::kserve::model_infer_response::InferOutputTensor;
use aiperf_core::grpc_protocols::kserve::{
    InferTensorContents, MODEL_INFER_METHOD, MODEL_STREAM_INFER_METHOD, ModelInferRequest,
    ModelInferResponse, ModelReadyRequest, ModelReadyResponse, ModelStreamInferResponse,
};
use aiperf_core::grpc_protocols::{GrpcApplicationRequest, GrpcWireEvent};
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_engine::grpc_wire::{GrpcClientConfig, GrpcErrorKind, GrpcRequestConfig, GrpcTransport};
use bytes::{Buf, BufMut, Bytes};
use futures::Stream;
use prost::Message;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::body::Body;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::codegen::{Body as HttpBody, BoxFuture, Service, StdError};
use tonic::server::{NamedService, ServerStreamingService, UnaryService};
use tonic::{Code, Request, Response, Status};

#[derive(Clone, Copy, Debug, Default)]
struct RawCodec;

#[derive(Clone, Copy, Debug, Default)]
struct RawEncoder;

#[derive(Clone, Copy, Debug, Default)]
struct RawDecoder;

impl Codec for RawCodec {
    type Encode = Bytes;
    type Decode = Bytes;
    type Encoder = RawEncoder;
    type Decoder = RawDecoder;

    fn encoder(&mut self) -> Self::Encoder {
        RawEncoder
    }

    fn decoder(&mut self) -> Self::Decoder {
        RawDecoder
    }
}

impl Encoder for RawEncoder {
    type Item = Bytes;
    type Error = Status;

    fn encode(&mut self, item: Bytes, destination: &mut EncodeBuf<'_>) -> Result<(), Status> {
        destination.put(item);
        Ok(())
    }
}

impl Decoder for RawDecoder {
    type Item = Bytes;
    type Error = Status;

    fn decode(&mut self, source: &mut DecodeBuf<'_>) -> Result<Option<Bytes>, Status> {
        let remaining = source.remaining();
        Ok(Some(source.copy_to_bytes(remaining)))
    }
}

#[derive(Debug, Default)]
struct ServerState {
    metadata: Mutex<Vec<BTreeMap<String, String>>>,
}

#[derive(Clone, Debug)]
struct MockOipService {
    state: Arc<ServerState>,
}

impl<B> Service<http::Request<B>> for MockOipService
where
    B: HttpBody + Send + 'static,
    B::Error: Into<StdError> + Send + 'static,
{
    type Response = http::Response<Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _context: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        match request.uri().path() {
            "/inference.GRPCInferenceService/ModelInfer" => {
                let method = ModelInferSvc(self.state.clone());
                Box::pin(async move {
                    Ok(tonic::server::Grpc::new(RawCodec)
                        .unary(method, request)
                        .await)
                })
            }
            "/inference.GRPCInferenceService/ModelStreamInfer" => {
                let method = ModelStreamInferSvc(self.state.clone());
                Box::pin(async move {
                    Ok(tonic::server::Grpc::new(RawCodec)
                        .server_streaming(method, request)
                        .await)
                })
            }
            "/inference.GRPCInferenceService/ModelReady" => {
                let method = ModelReadySvc(self.state.clone());
                Box::pin(async move {
                    Ok(tonic::server::Grpc::new(RawCodec)
                        .unary(method, request)
                        .await)
                })
            }
            _ => Box::pin(async move {
                let mut response = http::Response::new(Body::default());
                response
                    .headers_mut()
                    .insert(Status::GRPC_STATUS, (Code::Unimplemented as i32).into());
                response.headers_mut().insert(
                    http::header::CONTENT_TYPE,
                    tonic::metadata::GRPC_CONTENT_TYPE,
                );
                Ok(response)
            }),
        }
    }
}

impl NamedService for MockOipService {
    const NAME: &'static str = "inference.GRPCInferenceService";
}

struct ModelInferSvc(Arc<ServerState>);

impl UnaryService<Bytes> for ModelInferSvc {
    type Response = Bytes;
    type Future = BoxFuture<Response<Self::Response>, Status>;

    fn call(&mut self, request: Request<Bytes>) -> Self::Future {
        let state = self.0.clone();
        Box::pin(async move {
            record_metadata(&state, request.metadata());
            let request = ModelInferRequest::decode(request.into_inner())
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            if request.model_name.as_str() == "rpc-error" {
                return Err(Status::resource_exhausted("capacity exhausted"));
            }
            Ok(Response::new(Bytes::from(
                infer_response("unary", &request).encode_to_vec(),
            )))
        })
    }
}

struct ModelReadySvc(Arc<ServerState>);

impl UnaryService<Bytes> for ModelReadySvc {
    type Response = Bytes;
    type Future = BoxFuture<Response<Self::Response>, Status>;

    fn call(&mut self, request: Request<Bytes>) -> Self::Future {
        let state = self.0.clone();
        Box::pin(async move {
            record_metadata(&state, request.metadata());
            let request = ModelReadyRequest::decode(request.into_inner())
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            Ok(Response::new(Bytes::from(
                ModelReadyResponse {
                    ready: request.name != "not-ready",
                }
                .encode_to_vec(),
            )))
        })
    }
}

struct ModelStreamInferSvc(Arc<ServerState>);

impl ServerStreamingService<Bytes> for ModelStreamInferSvc {
    type Response = Bytes;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<Bytes, Status>> + Send + 'static>>;
    type Future = BoxFuture<Response<Self::ResponseStream>, Status>;

    fn call(&mut self, request: Request<Bytes>) -> Self::Future {
        let state = self.0.clone();
        Box::pin(async move {
            record_metadata(&state, request.metadata());
            let request = ModelInferRequest::decode(request.into_inner())
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            if request.model_name == "slow-stream" {
                let stream = futures::stream::pending();
                return Ok(Response::new(Box::pin(stream) as Self::ResponseStream));
            }
            let mut messages = vec![Ok(stream_response("", &request))];
            if request.model_name == "stream-error" {
                messages.push(Ok(Bytes::from(
                    ModelStreamInferResponse {
                        error_message: "stream backend failed".to_string(),
                        infer_response: None,
                    }
                    .encode_to_vec(),
                )));
            } else {
                messages.push(Ok(stream_response("token", &request)));
            }
            Ok(Response::new(
                Box::pin(futures::stream::iter(messages)) as Self::ResponseStream
            ))
        })
    }
}

/// A real RPC-status terminal traverses the measured sink, not just the byte
/// transport or a request-preparation failure fixture.
#[tokio::test(flavor = "current_thread")]
async fn measured_native_tonic_rpc_failure_preserves_terminal_record() {
    use std::sync::Arc;

    use aiperf_core::clock::RealClockAnchor;
    use aiperf_core::endpoints::models::{Media, Turn};
    use aiperf_core::endpoints::{
        EndpointRegistry, PreparedEndpointTable, PreparedRequest, RawCapturePolicy,
        RawEndpointConfig,
    };
    use aiperf_core::model::exchange::credit::CreditPhase;
    use aiperf_core::model::exchange::credit::PreparedEndpointReference;
    use aiperf_core::model::exchange::credit::TurnDataPolicy;
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
    use aiperf_core::model::exchange::endpoint::Overrides;
    use aiperf_core::model::metrics::{ExportContext, MetricsConfig, MetricsStorageMode, Phase};
    use aiperf_core::model::report::metric_tag::MetricTagId;
    use aiperf_core::request_execution::dispatch::{
        IngestDemand, MeasuredContext, OperationControlPolicy, PreparedEndpointBinding,
        PreparedGrpcDispatch, PreparedTurn, ReportDemand, Request,
    };
    use aiperf_core::segment_store::layered::LayeredSegmentStore;
    use aiperf_engine::request::grpc_turn_execution::GrpcExecutionFactory;
    use aiperf_results::metrics::MetricsAccumulator;
    use tokio_util::sync::CancellationToken;
    use uuid::Uuid;
    use {
        aiperf_core::endpoints::PreparedEndpointTableFactory,
        aiperf_engine::request::turn_execution::ExecutionBackendConfig,
        aiperf_engine::request::turn_execution::ExecutionTransportPolicy,
        aiperf_engine::request::turn_execution::RequestExecutorFactory,
    };

    struct RpcEndpoints(String);
    impl PreparedEndpointTableFactory for RpcEndpoints {
        fn prepare_worker(&self) -> anyhow::Result<PreparedEndpointTable> {
            let endpoint = EndpointRegistry::builtin()?.prepare(
                &aiperf_core::registry::EndpointId::new("kserve_v2_infer")?,
                RawEndpointConfig {
                    urls: vec![self.0.clone()],
                    ..Default::default()
                },
            )?;
            let mut table = PreparedEndpointTable::new();
            table.push(endpoint)?;
            Ok(table)
        }
    }

    let (url, state, shutdown, server) = start_server().await;
    tokio::task::LocalSet::new()
        .run_until(async {
            for sketch in [false, true] {
                for cancellable in [false, true] {
                    let uuid =
                        Uuid::from_u128(283200 + u128::from(sketch) * 2 + u128::from(cancellable));
                    let endpoint_id =
                        aiperf_core::registry::EndpointId::new("kserve_v2_infer").unwrap();
                    let endpoint = EndpointRegistry::builtin()
                        .unwrap()
                        .prepare(
                            &endpoint_id,
                            RawEndpointConfig {
                                urls: vec![url.clone()],
                                ..Default::default()
                            },
                        )
                        .unwrap();
                    let turns = [Turn {
                        texts: vec![Media::new(vec!["prompt".into()])],
                        ..Default::default()
                    }];
                    let authored = PreparedRequest::new(
                        "rpc-error",
                        &turns,
                        None,
                        None,
                        CreditPhase::Profiling,
                        None,
                        Some("measured-rpc"),
                        None,
                    );
                    let body = endpoint.format_payload(&authored).unwrap();
                    let operation = endpoint
                        .prepare_grpc_operation(
                            &authored,
                            &body,
                            &LayeredSegmentStore::default(),
                            &Overrides::new(),
                            uuid,
                            RawCapturePolicy::Enabled,
                        )
                        .unwrap();
                    let mut table = PreparedEndpointTable::new();
                    let key = table.push(endpoint).unwrap();
                    let config = MetricsConfig {
                        storage_mode: if sketch {
                            MetricsStorageMode::Sketch { compression: 100.0 }
                        } else {
                            MetricsStorageMode::Exact
                        },
                        ..Default::default()
                    };
                    let anchor = RealClockAnchor::now();
                    let executor = GrpcExecutionFactory::new()
                        .build(ExecutionBackendConfig {
                            workers: 1,
                            coordinator_clock: RealClock::from_anchor(anchor),
                            real_clock_anchor: anchor,
                            base_urls: vec![url.clone()],
                            model: "rpc-error".into(),
                            transport: ExecutionTransportPolicy {
                                raw_capture: true,
                                ..Default::default()
                            },
                            prepared_endpoints: Some(Arc::new(RpcEndpoints(url.clone()))),
                            credit_materializer: None,
                            worker_labels: None,
                            virtual_worker_width: None,
                            token_accounting: None,
                            content_server_base: None,
                        })
                        .unwrap();
                    let (reports, mut receiver) = tokio::sync::mpsc::unbounded_channel();
                    executor
                        .configure_measurement(config.clone(), 0, reports)
                        .unwrap();
                    let turn = PreparedTurn {
                        parent_correlation_id: None,
                        is_spawn: false,
                        runtime_session_id: "measured-rpc".into(),
                        responses_continuation_keys: None,
                        request: Request {
                            uuid,
                            input_length: 9,
                            max_output_tokens: 1,
                            prompt_text: None,
                            body: Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
                                body.materialize_standalone().unwrap(),
                            )),
                            headers: Default::default(),
                            parameters: Default::default(),
                            endpoint_path: None,
                            streaming: false,
                            x_correlation_id: Some("measured-rpc".into()),
                            is_final_turn: true,
                            response_capture:
                                aiperf_core::model::exchange::transport::ResponseCapture::Auto,
                            cancel_after_ns: None,
                            url_index: None,
                            image_count: None,
                            num_choices: None,
                            recorded_api_time_ns: None,
                            recorded_ttft_ns: None,
                            current_turn_boundary: None,
                            asks_for_one_token: false,
                        },
                        model: "rpc-error".into(),
                        endpoint: PreparedEndpointBinding::Prepared(PreparedEndpointReference {
                            key,
                            endpoint_id,
                        }),
                        data_policy: TurnDataPolicy::ordinary(),
                        deferred: None,
                        endpoint_aware: true,
                        allows_response_chaining: false,
                    };
                    let context = MeasuredContext {
                        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                        arrival_ns: 0,
                        input_length: 9,
                        requested_output_length: 1,
                        metadata:
                            aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata {
                                client_input_tokens: Some(Some(9)),
                                ..Default::default()
                            },
                        report: ReportDemand {
                            ingest: IngestDemand::Consume,
                            raw_exchange: true,
                            response_capture: true,
                        },
                        control_policy: OperationControlPolicy {
                            context_overflow_substrings: std::sync::Arc::from([]),
                            classify_context_overflow:
                                aiperf_workloads::agentx::scenario::is_context_overflow_response,
                        },
                    };
                    let dispatch = PreparedGrpcDispatch::new(turn, operation);
                    let measured = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                        if cancellable {
                            executor
                                .execute_prepared_grpc_measured_cancellable(
                                    dispatch,
                                    context,
                                    &|_| {},
                                    CancellationToken::new(),
                                )
                                .await
                        } else {
                            executor
                                .execute_prepared_grpc_measured(dispatch, context, &|_| {})
                                .await
                        }
                    })
                    .await
                    .unwrap()
                    .unwrap();
                    assert_eq!(
                        measured.result.as_ref().unwrap().outcome.terminal,
                        ReplayTerminalStatus::Failed
                    );
                    assert_eq!(measured.settlement.terminal, ReplayTerminalStatus::Failed);
                    let delivery = receiver.recv().await.expect("independent report delivery");
                    assert_eq!(delivery.uuid, uuid);
                    let ready = delivery.result.unwrap();
                    assert_eq!(ready.settlement, measured.settlement);
                    assert!(
                        executor.drain_records(measured.settlement.at_ns).is_err(),
                        "drain requires final sealing"
                    );
                    let finish = executor.finish_reports();
                    tokio::pin!(finish);
                    assert!(
                        futures::poll!(&mut finish).is_pending(),
                        "report acceptance is independently required"
                    );
                    delivery.accepted.send(Ok(ready.receipt)).unwrap();
                    finish.await.unwrap();
                    let exchange = ready.exchange.expect("actual RPC exchange");
                    assert_eq!(
                        exchange
                            .record
                            .response_headers
                            .get("grpc-status")
                            .map(String::as_str),
                        Some("8")
                    );
                    let mut record = ready
                        .ingest
                        .expect("RPC failure must retain its measured terminal");
                    assert!(record.errored);
                    assert!(!record.synthesized_pre_transport);
                    assert_eq!(record.tokens.client_input, Some(9));
                    assert_eq!(record.error_details, exchange.record.error);
                    assert!(record.error_details.is_some());
                    record.phase = Phase::Profiling;
                    let mut fold = MetricsAccumulator::with_config(config);
                    fold.process_record(&record);
                    let summary = fold.export_results(&ExportContext::phase(Phase::Profiling));
                    assert_eq!(
                        summary.finite_value(MetricTagId::ErrorRequestCount),
                        Some(1.0)
                    );
                    assert_eq!(
                        summary.finite_value(MetricTagId::ErrorInputSequenceLength),
                        Some(9.0)
                    );
                    executor.seal_reports().await.unwrap();
                    assert!(
                        executor
                            .drain_records(measured.settlement.at_ns)
                            .unwrap()
                            .is_empty()
                    );
                }
            }
        })
        .await;
    assert_eq!(
        state.metadata.lock().unwrap().len(),
        4,
        "all witnesses must reach the real RPC service"
    );
    shutdown.send(()).unwrap();
    server.await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn native_tonic_transport_covers_byte_requests_streams_reuse_metadata_and_errors() {
    let (url, state, shutdown, server) = start_server().await;
    let transport = GrpcTransport::new(RealClock::new(), GrpcClientConfig::default(), [url])
        .unwrap()
        .with_user_agent("aiperf-test/1")
        .with_session_header("x-session-id");
    let request = GrpcRequestConfig::new("model")
        .metadata("Authorization", "Bearer secret")
        .request_id("request-1")
        .correlation_id("session-1");
    let unary = dispatch(&transport, &request, application("model", false)).await;
    assert_eq!(unary.status, Some(200));
    assert_eq!(
        ModelInferResponse::decode(unary.frames[0].as_ref())
            .expect("unary response decodes")
            .outputs[0]
            .contents
            .as_ref()
            .expect("output contents")
            .bytes_contents,
        vec![b"unary".to_vec()]
    );
    assert_eq!(unary.trace.trace_type, "grpc");
    assert_eq!(unary.trace.grpc_status_code, Some(0));
    assert!(unary.trace.request_send_end_ns.is_some());
    assert_eq!(transport.pooled_channel_count(), 1);

    let second = dispatch(&transport, &request, application("model", false)).await;
    assert_eq!(second.status, Some(200));
    assert!(second.trace.channel_reused_ns.is_some());
    assert_eq!(transport.pooled_channel_count(), 1);

    {
        let metadata = state.metadata.lock().unwrap();
        assert_eq!(metadata[0]["authorization"], "Bearer secret");
        assert!(metadata[0]["user-agent"].starts_with("aiperf-test/1"));
        assert_eq!(metadata[0]["x-request-id"], "request-1");
        assert_eq!(metadata[0]["x-correlation-id"], "session-1");
        assert_eq!(metadata[0]["x-session-id"], "session-1");
    }

    let streaming = GrpcRequestConfig::new("model").streaming(true);
    let stream = dispatch(&transport, &streaming, application("model", true)).await;
    assert_eq!(stream.status, Some(200));
    assert_eq!(stream.frames.len(), 2);
    assert_eq!(stream.trace.response_chunks_count, 2);

    let stream_error = GrpcRequestConfig::new("stream-error").streaming(true);
    let stream = dispatch(&transport, &stream_error, application("stream-error", true)).await;
    assert_eq!(stream.status, Some(200));
    assert_eq!(stream.frames.len(), 2);
    assert!(stream.error.is_none());
    assert!(stream.trace.response_receive_end_ns.is_some());

    let sticky = GrpcRequestConfig::new("model")
        .reuse(ConnectionReuseStrategy::StickyUserSessions)
        .correlation_id("sticky")
        .final_turn(false);
    let sticky_first = dispatch(&transport, &sticky, application("model", false)).await;
    assert_eq!(sticky_first.status, Some(200));
    assert_eq!(transport.sticky_channel_count(), 1);
    let sticky_final = sticky.clone().final_turn(true);
    let sticky_last = dispatch(&transport, &sticky_final, application("model", false)).await;
    assert_eq!(sticky_last.status, Some(200));
    assert!(sticky_last.trace.channel_reused_ns.is_some());
    assert_eq!(transport.sticky_channel_count(), 0);

    let rpc_error = dispatch(
        &transport,
        &GrpcRequestConfig::new("rpc-error"),
        application("rpc-error", false),
    )
    .await;
    assert_eq!(rpc_error.status, Some(429));
    assert_eq!(rpc_error.trace.grpc_status_code, Some(8));
    assert_eq!(
        rpc_error.trace.response_reason.as_deref(),
        Some("RESOURCE_EXHAUSTED")
    );
    assert_eq!(rpc_error.error.as_ref().unwrap().kind, GrpcErrorKind::Rpc);

    let _ = shutdown.send(());
    server.await.unwrap();
}

struct DispatchedBytes {
    status: Option<u16>,
    error: Option<aiperf_engine::grpc_wire::GrpcErrorDetails>,
    trace: aiperf_engine::grpc_wire::GrpcTraceData,
    frames: Vec<Bytes>,
}

fn application(model: &str, streaming: bool) -> GrpcApplicationRequest {
    let request = ModelInferRequest {
        model_name: model.to_string(),
        id: "request".to_string(),
        ..ModelInferRequest::default()
    };
    GrpcApplicationRequest::new(
        if streaming {
            &MODEL_STREAM_INFER_METHOD
        } else {
            &MODEL_INFER_METHOD
        },
        [Bytes::from(request.encode_to_vec())],
    )
    .expect("valid KServe application request")
}

async fn dispatch(
    transport: &GrpcTransport,
    request: &GrpcRequestConfig,
    application: GrpcApplicationRequest,
) -> DispatchedBytes {
    let mut dispatch = match transport.dispatch_application(request, &application).await {
        Ok(dispatch) => dispatch,
        Err(error) => {
            let record = error.into_record();
            return DispatchedBytes {
                status: record.status,
                error: record.error,
                trace: record.trace,
                frames: Vec::new(),
            };
        }
    };
    let mut frames = Vec::new();
    while let Some(event) = dispatch.next_event().await.expect("wire event") {
        if let GrpcWireEvent::Frame(frame) = event {
            frames.push(frame.payload().clone());
        }
    }
    let record = dispatch.into_record();
    DispatchedBytes {
        status: record.status,
        error: record.error,
        trace: record.trace,
        frames,
    }
}

fn infer_response(text: &str, request: &ModelInferRequest) -> ModelInferResponse {
    ModelInferResponse {
        model_name: request.model_name.clone(),
        id: request.id.clone(),
        outputs: vec![InferOutputTensor {
            name: "text_output".to_string(),
            datatype: "BYTES".to_string(),
            shape: vec![1],
            contents: Some(InferTensorContents {
                bytes_contents: vec![text.as_bytes().to_vec()],
                ..InferTensorContents::default()
            }),
            ..InferOutputTensor::default()
        }],
        ..ModelInferResponse::default()
    }
}

fn stream_response(text: &str, request: &ModelInferRequest) -> Bytes {
    Bytes::from(
        ModelStreamInferResponse {
            error_message: String::new(),
            infer_response: Some(infer_response(text, request)),
        }
        .encode_to_vec(),
    )
}

fn record_metadata(state: &ServerState, metadata: &tonic::metadata::MetadataMap) {
    let values = [
        "authorization",
        "user-agent",
        "x-request-id",
        "x-correlation-id",
        "x-session-id",
        "x-health-token",
    ]
    .into_iter()
    .filter_map(|name| {
        metadata
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(|value| (name.to_string(), value.to_string()))
    })
    .collect();
    state.metadata.lock().unwrap().push(values);
}

async fn start_server() -> (
    String,
    Arc<ServerState>,
    oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let state = Arc::new(ServerState::default());
    let service = MockOipService {
        state: state.clone(),
    };
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    (format!("grpc://{address}"), state, shutdown_tx, server)
}
