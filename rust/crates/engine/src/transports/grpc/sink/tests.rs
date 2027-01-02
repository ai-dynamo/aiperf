// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owner-local unit controls.

use super::*;
use aiperf_core::model::exchange::measure::observe::CompletionError;
use aiperf_core::request_execution::dispatch::ReportPayload;

use {
    aiperf_core::request_execution::dispatch::IngestDemand,
    aiperf_core::request_execution::dispatch::OperationControlPolicy,
    aiperf_core::request_execution::dispatch::ReportDemand,
};

struct TestDispatch {
    execution: DispatchResult,
    report: PendingRequestReport,
}
impl std::fmt::Debug for TestDispatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.execution.fmt(f)
    }
}

impl TestDispatch {
    fn exchange(&self) -> &RawRequestExchange {
        match self.report.exchange() {
            ReportPayload::Captured(exchange) => exchange,
            state => panic!("expected captured test exchange, got {state:?}"),
        }
    }
    fn response(&self) -> &ReportResponseCapture {
        match self.report.response() {
            ReportPayload::Captured(response) => response,
            state => panic!("expected captured test response, got {state:?}"),
        }
    }
}
impl std::ops::Deref for TestDispatch {
    type Target = DispatchResult;
    fn deref(&self) -> &Self::Target {
        &self.execution
    }
}
impl std::ops::DerefMut for TestDispatch {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.execution
    }
}

fn assert_synthesized_error_has_terminal_timing(result: &TestDispatch) {
    let end_ns = result.outcome.end_ns;
    let record = &result.exchange().record;
    assert_eq!(record.end_ns, Some(end_ns));
    let trace = record
        .trace
        .as_ref()
        .expect("synthesized errors retain their terminal trace");
    assert_eq!(trace.response_receive_end_ns, Some(end_ns));
    assert_eq!(trace.error_timestamp_ns, Some(end_ns));
}

fn pending_report(uuid: Uuid, capture_raw: bool) -> PendingRequestReport {
    let mut report = PendingRequestReport::new(
        uuid,
        ReportDemand {
            ingest: IngestDemand::None,
            raw_exchange: capture_raw,
            response_capture: true,
        },
        OperationControlPolicy {
            context_overflow_substrings: Arc::from([]),
            classify_context_overflow:
                aiperf_workloads::agentx::scenario::is_context_overflow_response,
        },
    );
    report.data_policy = Some(aiperf_core::model::exchange::credit::TurnDataPolicy::ordinary());
    report
}

async fn finish_test_report(observer: &dyn RequestObserver, report: &mut PendingRequestReport) {
    let pending = std::mem::replace(&mut report.counts, RequestTokenCounts::NotRequested);
    let counts = match pending {
        RequestTokenCounts::Pending(counts) => Some(counts.resolve().await.unwrap()),
        RequestTokenCounts::Ready(counts) => Some(counts),
        RequestTokenCounts::NotRequested => None,
    };
    if let Some(counts) = counts {
        if let Some(visible) = counts.visible {
            observer.on_visible_output_tokens(report.uuid, visible.output, visible.reasoning);
        }
        if let Some(input) = counts.input {
            observer.on_input_tokens(report.uuid, input);
        }
        report.counts = RequestTokenCounts::Ready(counts);
    }
    if let Some(settlement) = report.settlement {
        observer.on_terminal_at(report.uuid, settlement.terminal, settlement.at_ns);
    }
}

impl GrpcTransportSink {
    async fn dispatch_reported(
        &self,
        dispatch: PreparedGrpcDispatch,
        observer: &dyn RequestObserver,
        first: &dyn Fn(i64),
    ) -> Result<TestDispatch> {
        self.dispatch_reported_cancellable(dispatch, observer, first, None)
            .await
    }
    async fn dispatch_reported_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        observer: &dyn RequestObserver,
        first: &dyn Fn(i64),
        cancellation: Option<CancellationToken>,
    ) -> Result<TestDispatch> {
        let mut report = pending_report(dispatch.turn().request.uuid, self.capture_raw);
        let execution = self
            .dispatch_prepared_collect_cancellable(
                dispatch,
                observer,
                first,
                cancellation,
                &mut report,
            )
            .await?;
        finish_test_report(observer, &mut report).await;
        Ok(TestDispatch { execution, report })
    }
}

use aiperf_core::clock::drive_sim_body;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::reduce::absorb_response_data;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use {crate::grpc_wire::GrpcErrorDetails, crate::grpc_wire::GrpcTransportError};
use {
    aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::PreparedRequest,
    aiperf_core::endpoints::RawEndpointConfig, aiperf_core::endpoints::models::Media,
    aiperf_core::endpoints::models::Turn,
};

// ─── Imports used only by the gRPC dispatch integration test ─────────────
use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context as TaskContext, Poll};

use bytes::{Buf, BufMut, Bytes};
use futures::{Stream, StreamExt};
use prost::Message as ProstMessage;
use tonic::body::Body as TonicBody;
use tonic::codec::{Codec, DecodeBuf, Decoder as TonicDecoder, EncodeBuf, Encoder as TonicEncoder};
use tonic::codegen::{Body as HttpBody, BoxFuture, Service as TonicService, StdError};
use tonic::server::{NamedService, ServerStreamingService, UnaryService};
use tonic::{Request as TonicRequest, Response as TonicResponse, Status};

use aiperf_core::endpoints::PreparedEndpointTable;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnDataPolicy;

use aiperf_core::grpc_protocols::kserve::model_infer_response::InferOutputTensor;
use {
    aiperf_core::grpc_protocols::kserve::InferTensorContents,
    aiperf_core::grpc_protocols::kserve::ModelInferRequest,
    aiperf_core::grpc_protocols::kserve::ModelInferResponse,
    aiperf_core::grpc_protocols::kserve::ModelStreamInferResponse,
};
use {
    aiperf_core::grpc_protocols::sglang::GenerateResponse,
    aiperf_core::grpc_protocols::sglang::TextGenerateRequest,
    aiperf_core::grpc_protocols::sglang::TextGenerateResponse,
};
use {
    aiperf_core::grpc_protocols::vllm::AbortRequest,
    aiperf_core::grpc_protocols::vllm::AbortResponse,
    aiperf_core::grpc_protocols::vllm::FinishInfo,
    aiperf_core::grpc_protocols::vllm::GenerateRequest as VllmGenerateRequest,
    aiperf_core::grpc_protocols::vllm::GenerateResponse as VllmGenerateResponse,
    aiperf_core::grpc_protocols::vllm::PromptInfo,
    aiperf_core::grpc_protocols::vllm::SequenceOutput,
    aiperf_core::grpc_protocols::vllm::finish_info,
};

struct NoopObserver;

impl RequestObserver for NoopObserver {
    fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
    fn on_token(&self, _: Uuid, _: i64) {}
    fn on_terminal(
        &self,
        _: Uuid,
        _: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
    ) {
    }
}

#[derive(Default)]
struct TokenRecordingObserver {
    output_tokens: Cell<u64>,
    admits: Cell<usize>,
    input_callbacks: Cell<usize>,
    usages: std::cell::RefCell<Vec<ObservedUsage>>,
    endpoint_metrics: std::cell::RefCell<Vec<ObservedEndpointMetrics>>,
}

impl RequestObserver for TokenRecordingObserver {
    fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: Uuid, _: i64, _: usize) {
        self.admits.set(self.admits.get() + 1);
    }
    fn on_input_tokens(&self, _: Uuid, _: Option<usize>) {
        self.input_callbacks.set(self.input_callbacks.get() + 1);
    }
    fn on_token(&self, _: Uuid, _: i64) {}
    fn on_output_tokens(&self, _: Uuid, _: i64, tokens: u64) {
        self.output_tokens
            .set(self.output_tokens.get().saturating_add(tokens));
    }
    fn on_usage(&self, _: Uuid, usage: ObservedUsage) {
        self.usages.borrow_mut().push(usage);
    }
    fn on_endpoint_metrics(&self, _: Uuid, metrics: ObservedEndpointMetrics) {
        self.endpoint_metrics.borrow_mut().push(metrics);
    }
    fn on_terminal(
        &self,
        _: Uuid,
        _: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
    ) {
    }
}

/// Materialize the endpoint-owned bytes and response decoder at the same
/// worker-local seam used by production gRPC dispatch.
fn prepared_dispatch(
    table: &PreparedEndpointTable,
    key: EndpointKey,
    mut turn: PreparedTurn,
    capture: RawCapturePolicy,
) -> PreparedGrpcDispatch {
    let endpoint = table.get(key).expect("fixture prepared endpoint");
    let turns = match endpoint.descriptor().id {
        "riva_asr" => vec![Turn {
            audios: vec![Media::new(vec!["AQI=".to_string()])],
            ..Turn::default()
        }],
        "sglang_runtime_v1_generate" => vec![Turn {
            raw_token_ids: Some(vec![1]),
            max_tokens: None,
            ..Turn::default()
        }],
        "sglang_runtime_v1_text_generate" | "kserve_v2_infer" => vec![Turn {
            texts: vec![Media::new(vec!["prompt".to_string()])],
            max_tokens: None,
            ..Turn::default()
        }],
        "vllm_grpc_generate" => vec![Turn {
            texts: vec![Media::new(vec!["prompt".to_string()])],
            max_tokens: Some(8),
            ..Turn::default()
        }],
        endpoint_id => panic!("fixture has no byte-native turn for {endpoint_id}"),
    };
    let request = PreparedRequest::new(
        &turn.model,
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        turn.request.x_correlation_id.as_deref(),
        None,
    );
    let body = endpoint
        .format_payload(&request)
        .expect("fixture endpoint payload");
    turn.request.body = Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
        body.materialize_standalone().expect("fixture body wire"),
    ));
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            turn.request.uuid,
            capture,
        )
        .expect("fixture byte-native gRPC operation");
    PreparedGrpcDispatch::new(turn, operation)
}

#[derive(Clone, Copy)]
struct RawBytesCodec;
#[derive(Clone, Copy)]
struct RawBytesEncoder;
#[derive(Clone, Copy)]
struct RawBytesDecoder;

impl Codec for RawBytesCodec {
    type Encode = Bytes;
    type Decode = Bytes;
    type Encoder = RawBytesEncoder;
    type Decoder = RawBytesDecoder;
    fn encoder(&mut self) -> Self::Encoder {
        RawBytesEncoder
    }
    fn decoder(&mut self) -> Self::Decoder {
        RawBytesDecoder
    }
}

impl TonicEncoder for RawBytesEncoder {
    type Item = Bytes;
    type Error = Status;
    fn encode(&mut self, item: Bytes, dst: &mut EncodeBuf<'_>) -> Result<(), Status> {
        dst.put(item);
        Ok(())
    }
}

impl TonicDecoder for RawBytesDecoder {
    type Item = Bytes;
    type Error = Status;
    fn decode(&mut self, src: &mut DecodeBuf<'_>) -> Result<Option<Bytes>, Status> {
        let n = src.remaining();
        Ok(Some(src.copy_to_bytes(n)))
    }
}

fn build_stream_chunk(text: &str, req: &ModelInferRequest) -> Bytes {
    let infer_response = ModelInferResponse {
        model_name: req.model_name.clone(),
        id: req.id.clone(),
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
    };
    Bytes::from(
        ModelStreamInferResponse {
            error_message: String::new(),
            infer_response: Some(infer_response),
        }
        .encode_to_vec(),
    )
}

/// Streaming service that returns two content-bearing KServe v2 chunks.
struct TwoChunkStreamSvc;

impl ServerStreamingService<Bytes> for TwoChunkStreamSvc {
    type Response = Bytes;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<Bytes, Status>> + Send + 'static>>;
    type Future = BoxFuture<TonicResponse<Self::ResponseStream>, Status>;

    fn call(&mut self, request: TonicRequest<Bytes>) -> Self::Future {
        Box::pin(async move {
            let req = ModelInferRequest::decode(request.into_inner())
                .map_err(|e| Status::invalid_argument(e.to_string()))?;
            let chunk1 = build_stream_chunk("alpha", &req);
            let chunk2 = build_stream_chunk("beta", &req);
            let stream = futures::stream::iter(vec![Ok(chunk1), Ok(chunk2)]);
            Ok(TonicResponse::new(Box::pin(stream) as Self::ResponseStream))
        })
    }
}

#[derive(Clone)]
struct TwoChunkKServeServer;

impl<B> TonicService<http::Request<B>> for TwoChunkKServeServer
where
    B: HttpBody + Send + 'static,
    B::Error: Into<StdError> + Send + 'static,
{
    type Response = http::Response<TonicBody>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut TaskContext<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        Box::pin(async move {
            Ok(tonic::server::Grpc::new(RawBytesCodec)
                .server_streaming(TwoChunkStreamSvc, request)
                .await)
        })
    }
}

impl NamedService for TwoChunkKServeServer {
    const NAME: &'static str = "inference.GRPCInferenceService";
}

/// Streaming service that returns a successfully decoded provider rejection.
struct InBandErrorKServeStreamSvc;

impl ServerStreamingService<Bytes> for InBandErrorKServeStreamSvc {
    type Response = Bytes;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<Bytes, Status>> + Send + 'static>>;
    type Future = BoxFuture<TonicResponse<Self::ResponseStream>, Status>;

    fn call(&mut self, request: TonicRequest<Bytes>) -> Self::Future {
        Box::pin(async move {
            ModelInferRequest::decode(request.into_inner())
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            let chunk = Bytes::from(
                ModelStreamInferResponse {
                    error_message: "server rejected frame".to_string(),
                    infer_response: None,
                }
                .encode_to_vec(),
            );
            let stream = futures::stream::iter(vec![Ok(chunk)]);
            Ok(TonicResponse::new(Box::pin(stream) as Self::ResponseStream))
        })
    }
}

#[derive(Clone)]
struct InBandErrorKServeServer;

impl<B> TonicService<http::Request<B>> for InBandErrorKServeServer
where
    B: HttpBody + Send + 'static,
    B::Error: Into<StdError> + Send + 'static,
{
    type Response = http::Response<TonicBody>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut TaskContext<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        Box::pin(async move {
            Ok(tonic::server::Grpc::new(RawBytesCodec)
                .server_streaming(InBandErrorKServeStreamSvc, request)
                .await)
        })
    }
}

impl NamedService for InBandErrorKServeServer {
    const NAME: &'static str = "inference.GRPCInferenceService";
}

/// Streaming service that emits one valid KServe response before a gRPC
/// status failure. Non-SGLang endpoints preserve that measured partial
/// response while reporting the failed terminal state.
struct PartialErrorKServeStreamSvc;

impl ServerStreamingService<Bytes> for PartialErrorKServeStreamSvc {
    type Response = Bytes;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<Bytes, Status>> + Send + 'static>>;
    type Future = BoxFuture<TonicResponse<Self::ResponseStream>, Status>;

    fn call(&mut self, request: TonicRequest<Bytes>) -> Self::Future {
        Box::pin(async move {
            let req = ModelInferRequest::decode(request.into_inner())
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            let stream = futures::stream::iter(vec![
                Ok(build_stream_chunk("alpha", &req)),
                Err(Status::internal("scripted KServe stream failure")),
            ]);
            Ok(TonicResponse::new(Box::pin(stream) as Self::ResponseStream))
        })
    }
}

#[derive(Clone)]
struct PartialErrorKServeServer;

impl<B> TonicService<http::Request<B>> for PartialErrorKServeServer
where
    B: HttpBody + Send + 'static,
    B::Error: Into<StdError> + Send + 'static,
{
    type Response = http::Response<TonicBody>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut TaskContext<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        Box::pin(async move {
            Ok(tonic::server::Grpc::new(RawBytesCodec)
                .server_streaming(PartialErrorKServeStreamSvc, request)
                .await)
        })
    }
}

impl NamedService for PartialErrorKServeServer {
    const NAME: &'static str = "inference.GRPCInferenceService";
}

#[derive(Clone, Debug)]
enum SglangScriptItem {
    Frame {
        output_ids: Vec<i32>,
        finished: bool,
    },
    StreamError,
    ParkForever,
}

#[derive(Clone)]
struct ScriptedSglangStreamSvc {
    script: Vec<SglangScriptItem>,
}

impl ServerStreamingService<Bytes> for ScriptedSglangStreamSvc {
    type Response = Bytes;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<Bytes, Status>> + Send + 'static>>;
    type Future = BoxFuture<TonicResponse<Self::ResponseStream>, Status>;

    fn call(&mut self, _request: TonicRequest<Bytes>) -> Self::Future {
        let mut responses = Vec::new();
        let mut parks_forever = false;
        for item in self.script.clone() {
            match item {
                SglangScriptItem::Frame {
                    output_ids,
                    finished,
                } => responses.push(Ok(Bytes::from(
                    GenerateResponse {
                        output_ids,
                        meta_info: std::collections::HashMap::new(),
                        finished,
                        text: None,
                    }
                    .encode_to_vec(),
                ))),
                SglangScriptItem::StreamError => {
                    responses.push(Err(Status::internal("scripted SGLang stream failure")));
                }
                SglangScriptItem::ParkForever => parks_forever = true,
            }
        }
        Box::pin(async move {
            let stream: Self::ResponseStream = if parks_forever {
                Box::pin(
                    futures::stream::iter(responses)
                        .chain(futures::stream::pending::<Result<Bytes, Status>>()),
                )
            } else {
                Box::pin(futures::stream::iter(responses))
            };
            Ok(TonicResponse::new(stream))
        })
    }
}

#[derive(Clone)]
struct ScriptedSglangServer {
    script: Vec<SglangScriptItem>,
}

impl<B> TonicService<http::Request<B>> for ScriptedSglangServer
where
    B: HttpBody + Send + 'static,
    B::Error: Into<StdError> + Send + 'static,
{
    type Response = http::Response<TonicBody>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut TaskContext<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        let service = ScriptedSglangStreamSvc {
            script: self.script.clone(),
        };
        Box::pin(async move {
            Ok(tonic::server::Grpc::new(RawBytesCodec)
                .server_streaming(service, request)
                .await)
        })
    }
}

impl NamedService for ScriptedSglangServer {
    const NAME: &'static str = "sglang.runtime.v1.SglangService";
}

#[derive(Clone, Debug)]
enum SglangTextScriptItem {
    Frame { text: String, finished: bool },
    StreamError,
    ParkForever,
}

#[derive(Clone)]
struct ScriptedSglangTextStreamSvc {
    script: Vec<SglangTextScriptItem>,
    expected_text: &'static str,
    path_is_text_generate: bool,
}

impl ServerStreamingService<Bytes> for ScriptedSglangTextStreamSvc {
    type Response = Bytes;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<Bytes, Status>> + Send + 'static>>;
    type Future = BoxFuture<TonicResponse<Self::ResponseStream>, Status>;

    fn call(&mut self, request: TonicRequest<Bytes>) -> Self::Future {
        let request = TextGenerateRequest::decode(request.into_inner());
        let script = self.script.clone();
        let path_is_text_generate = self.path_is_text_generate;
        let expected_text = self.expected_text;
        Box::pin(async move {
            if !path_is_text_generate {
                return Err(Status::unimplemented(
                    "expected the SGLang TextGenerate RPC path",
                ));
            }
            let request = request.map_err(|error| Status::invalid_argument(error.to_string()))?;
            if request.text != expected_text
                || request.stream != Some(true)
                || request.rid.as_deref().is_none_or(str::is_empty)
            {
                return Err(Status::invalid_argument(
                    "unexpected SGLang TextGenerate request",
                ));
            }

            let mut responses = Vec::new();
            let mut parks_forever = false;
            for item in script {
                match item {
                    SglangTextScriptItem::Frame { text, finished } => {
                        responses.push(Ok(Bytes::from(
                            TextGenerateResponse {
                                text,
                                meta_info: std::collections::HashMap::new(),
                                finished,
                            }
                            .encode_to_vec(),
                        )));
                    }
                    SglangTextScriptItem::StreamError => responses.push(Err(Status::internal(
                        "scripted SGLang TextGenerate stream failure",
                    ))),
                    SglangTextScriptItem::ParkForever => parks_forever = true,
                }
            }
            let stream: Self::ResponseStream = if parks_forever {
                Box::pin(
                    futures::stream::iter(responses)
                        .chain(futures::stream::pending::<Result<Bytes, Status>>()),
                )
            } else {
                Box::pin(futures::stream::iter(responses))
            };
            Ok(TonicResponse::new(stream))
        })
    }
}

#[derive(Clone)]
struct ScriptedSglangTextServer {
    script: Vec<SglangTextScriptItem>,
    expected_text: &'static str,
}

impl<B> TonicService<http::Request<B>> for ScriptedSglangTextServer
where
    B: HttpBody + Send + 'static,
    B::Error: Into<StdError> + Send + 'static,
{
    type Response = http::Response<TonicBody>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut TaskContext<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        let path_is_text_generate =
            request.uri().path() == "/sglang.runtime.v1.SglangService/TextGenerate";
        let service = ScriptedSglangTextStreamSvc {
            script: self.script.clone(),
            expected_text: self.expected_text,
            path_is_text_generate,
        };
        Box::pin(async move {
            Ok(tonic::server::Grpc::new(RawBytesCodec)
                .server_streaming(service, request)
                .await)
        })
    }
}

impl NamedService for ScriptedSglangTextServer {
    const NAME: &'static str = "sglang.runtime.v1.SglangService";
}

#[derive(Clone, Debug)]
enum VllmScriptItem {
    Frame(Box<VllmGenerateResponse>),
    MalformedFrame(Bytes),
    StreamError,
    ParkHeaders,
    ParkForever,
}

#[derive(Clone, Debug)]
enum VllmAbortScript {
    Complete,
    Fail(String),
    ParkForever,
}

#[derive(Clone)]
struct ScriptedVllmGenerateSvc {
    script: Vec<VllmScriptItem>,
    request_ids: Arc<std::sync::Mutex<Vec<String>>>,
}

impl ServerStreamingService<Bytes> for ScriptedVllmGenerateSvc {
    type Response = Bytes;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<Bytes, Status>> + Send + 'static>>;
    type Future = BoxFuture<TonicResponse<Self::ResponseStream>, Status>;

    fn call(&mut self, request: TonicRequest<Bytes>) -> Self::Future {
        let request = VllmGenerateRequest::decode(request.into_inner());
        let script = self.script.clone();
        let request_ids = self.request_ids.clone();
        Box::pin(async move {
            let request = request.map_err(|error| Status::invalid_argument(error.to_string()))?;
            if request.request_id.is_empty() {
                return Err(Status::invalid_argument(
                    "native vLLM Generate request requires request_id",
                ));
            }
            request_ids
                .lock()
                .map_err(|_| Status::internal("Generate recorder is poisoned"))?
                .push(request.request_id);
            if script
                .iter()
                .any(|item| matches!(item, VllmScriptItem::ParkHeaders))
            {
                return futures::future::pending().await;
            }
            let mut responses = Vec::new();
            let mut parks_forever = false;
            for item in script {
                match item {
                    VllmScriptItem::Frame(response) => {
                        responses.push(Ok(Bytes::from(response.encode_to_vec())));
                    }
                    VllmScriptItem::MalformedFrame(frame) => responses.push(Ok(frame)),
                    VllmScriptItem::StreamError => {
                        responses.push(Err(Status::internal("scripted native vLLM stream failure")))
                    }
                    VllmScriptItem::ParkHeaders => {
                        panic!("header parking is handled before response stream construction")
                    }
                    VllmScriptItem::ParkForever => parks_forever = true,
                }
            }
            let stream: Self::ResponseStream = if parks_forever {
                Box::pin(
                    futures::stream::iter(responses)
                        .chain(futures::stream::pending::<Result<Bytes, Status>>()),
                )
            } else {
                Box::pin(futures::stream::iter(responses))
            };
            Ok(TonicResponse::new(stream))
        })
    }
}

#[derive(Clone)]
struct ScriptedVllmAbortSvc {
    request_ids: Arc<std::sync::Mutex<Vec<Vec<String>>>>,
    script: VllmAbortScript,
}

impl UnaryService<Bytes> for ScriptedVllmAbortSvc {
    type Response = Bytes;
    type Future = BoxFuture<TonicResponse<Self::Response>, Status>;

    fn call(&mut self, request: TonicRequest<Bytes>) -> Self::Future {
        let request = AbortRequest::decode(request.into_inner());
        let request_ids = self.request_ids.clone();
        let script = self.script.clone();
        Box::pin(async move {
            let request = request.map_err(|error| Status::invalid_argument(error.to_string()))?;
            request_ids
                .lock()
                .map_err(|_| Status::internal("Abort recorder is poisoned"))?
                .push(request.request_ids);
            match script {
                VllmAbortScript::Complete => Ok(TonicResponse::new(Bytes::from(
                    AbortResponse::default().encode_to_vec(),
                ))),
                VllmAbortScript::Fail(message) => Err(Status::internal(message)),
                VllmAbortScript::ParkForever => futures::future::pending().await,
            }
        })
    }
}

#[derive(Clone)]
struct ScriptedVllmServer {
    script: Vec<VllmScriptItem>,
    abort_script: VllmAbortScript,
    generate_request_ids: Arc<std::sync::Mutex<Vec<String>>>,
    abort_request_ids: Arc<std::sync::Mutex<Vec<Vec<String>>>>,
}

impl<B> TonicService<http::Request<B>> for ScriptedVllmServer
where
    B: HttpBody + Send + 'static,
    B::Error: Into<StdError> + Send + 'static,
{
    type Response = http::Response<TonicBody>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut TaskContext<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        if request.uri().path() == "/vllm.Control/Abort" {
            let service = ScriptedVllmAbortSvc {
                request_ids: self.abort_request_ids.clone(),
                script: self.abort_script.clone(),
            };
            Box::pin(async move {
                Ok(tonic::server::Grpc::new(RawBytesCodec)
                    .unary(service, request)
                    .await)
            })
        } else {
            let service = ScriptedVllmGenerateSvc {
                script: self.script.clone(),
                request_ids: self.generate_request_ids.clone(),
            };
            Box::pin(async move {
                Ok(tonic::server::Grpc::new(RawBytesCodec)
                    .server_streaming(service, request)
                    .await)
            })
        }
    }
}

/// Dispatches futures onto the current thread's `LocalSet`.
///
/// tonic's default executor is `TokioExecutor`, i.e. `tokio::spawn`. The
/// virtual driver drives a `LocalSet` by hand and never polls the
/// current-thread runtime's non-local queue, so tonic's `Buffer` worker and
/// h2 connection task would be enqueued and never run -- the channel would
/// hang rather than fail. `Endpoint::executor` boxes those futures as
/// `Send`, but a `Send` future is perfectly legal to spawn onto a
/// `LocalSet`, which is what makes the whole tonic client path drivable
/// here.
#[derive(Clone, Copy)]
struct LocalExec;

impl<F> hyper::rt::Executor<F> for LocalExec
where
    F: std::future::Future + 'static,
{
    fn execute(&self, future: F) {
        tokio::task::spawn_local(async move {
            let _ = future.await;
        });
    }
}

/// Builds channels over duplex pairs, serving each one from a hand-rolled
/// `!Send` h2 connection.
///
/// `tonic::transport::Server` cannot be used: it `tokio::spawn`s each
/// connection under a `Send` bound, so a handler holding `Rc<SimClock>`
/// would not compile. The mock service already implements
/// `tower::Service<http::Request<B>>` at the `tonic::server::Grpc` layer,
/// which is exactly what a raw `hyper::server::conn::http2` connection
/// wants, so nothing about the service changes.
/// A streaming service that parks on the shared virtual clock before its
/// first chunk, so a cancellation deadline can be asserted exactly.
#[derive(Clone)]
struct SlowStreamSvc {
    clock: Rc<aiperf_core::clock::SimClock>,
    delay_ns: i64,
}

impl ServerStreamingService<Bytes> for SlowStreamSvc {
    type Response = Bytes;
    type ResponseStream = Pin<Box<dyn Stream<Item = Result<Bytes, Status>> + Send + 'static>>;
    type Future = Pin<
        Box<dyn std::future::Future<Output = Result<TonicResponse<Self::ResponseStream>, Status>>>,
    >;

    fn call(&mut self, request: TonicRequest<Bytes>) -> Self::Future {
        let clock: Rc<dyn aiperf_core::clock::Clock> = self.clock.clone();
        let delay_ns = self.delay_ns;
        Box::pin(async move {
            let req = ModelInferRequest::decode(request.into_inner())
                .map_err(|e| Status::invalid_argument(e.to_string()))?;
            clock.sleep(delay_ns).await;
            let stream = futures::stream::iter(vec![Ok(build_stream_chunk("late", &req))]);
            Ok(TonicResponse::new(Box::pin(stream) as Self::ResponseStream))
        })
    }
}

#[derive(Clone)]
struct SlowKServeServer {
    clock: Rc<aiperf_core::clock::SimClock>,
    delay_ns: i64,
}

impl<B> TonicService<http::Request<B>> for SlowKServeServer
where
    // The request body must be `Send` for tonic's `Grpc` layer, which
    // `hyper::body::Incoming` is. The service *future* stays `!Send` --
    // tonic bounds only the response stream -- which is what lets the
    // handler park on `Rc<SimClock>`.
    B: HttpBody + Send + 'static,
    B::Error: Into<StdError> + Send,
{
    type Response = http::Response<TonicBody>;
    type Error = Infallible;
    type Future = Pin<Box<dyn std::future::Future<Output = Result<Self::Response, Self::Error>>>>;

    fn poll_ready(&mut self, _: &mut TaskContext<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        let service = SlowStreamSvc {
            clock: self.clock.clone(),
            delay_ns: self.delay_ns,
        };
        Box::pin(async move {
            Ok(tonic::server::Grpc::new(RawBytesCodec)
                .server_streaming(service, request)
                .await)
        })
    }
}

struct DuplexChannelConnector<S> {
    service: S,
}

#[async_trait::async_trait(?Send)]
impl<S, B> crate::grpc_wire::transport::ChannelConnector for DuplexChannelConnector<S>
where
    // Deliberately no `Send` bound on the service: it holds the run's
    // `Rc<SimClock>`, and `LocalExec` drives its `!Send` futures on the
    // current thread. This is exactly what `tonic::transport::Server`
    // cannot do.
    S: TonicService<http::Request<hyper::body::Incoming>, Response = http::Response<B>>
        + Clone
        + 'static,
    S::Error: Into<StdError>,
    B: HttpBody<Data = Bytes> + 'static,
    B::Error: Into<StdError>,
{
    async fn connect(
        &self,
        _endpoint: &tonic::transport::Endpoint,
        target: &crate::grpc_wire::transport::GrpcTarget,
    ) -> Result<tonic::transport::Channel, GrpcTransportError> {
        let (client_io, server_io) = aiperf_core::transport_sdk::dial::DuplexDialer::pair();
        let service = self.service.clone();
        tokio::task::spawn_local(async move {
            let _ = hyper::server::conn::http2::Builder::new(LocalExec)
                .serve_connection(
                    hyper_util::rt::TokioIo::new(server_io),
                    hyper_util::service::TowerToHyperService::new(service),
                )
                .await;
        });
        let dialer = Arc::new(aiperf_core::transport_sdk::dial::DuplexDialer::new(vec![
            client_io,
        ]));
        // Built fresh from the target rather than from the caller's
        // endpoint: that one carries TCP and h2 keepalive tuning, whose
        // timers are real-socket concerns with nothing to keep alive over
        // an in-memory pair, and which would install a Tokio timer the
        // virtual runtime deliberately does not provide.
        let endpoint = tonic::transport::Endpoint::from_shared(target.tonic_uri().to_string())
            .map_err(|error| {
                GrpcTransportError::new(
                    crate::grpc_wire::GrpcErrorKind::InvalidRequest,
                    format!("invalid duplex gRPC target URI: {error}"),
                    400,
                )
            })?;
        endpoint
            .executor(LocalExec)
            .connect_with_connector(crate::grpc_wire::transport::dialer_connector(
                dialer,
                aiperf_core::transport_sdk::dial::DialTarget::default(),
            ))
            .await
            .map_err(|error| {
                GrpcTransportError::new(
                    crate::grpc_wire::GrpcErrorKind::Connect,
                    format!("connect duplex gRPC target: {error}"),
                    503,
                )
            })
    }
}

/// A cancellation deadline fires at exactly its authored instant, and the
/// record carries the cancellation status rather than a response.
///
/// The real-socket integration test could only cover this by racing a
/// 5-second `tokio::time::sleep` against a 20ms `cancel_after_ns`: sound
/// only because the margin is wide, and dependent on host scheduling for
/// its result. Here the handler parks on the same virtual clock the
/// cancellation deadline is measured against, so the outcome is causal.
#[test]
fn cancellation_fires_at_its_deadline_while_the_server_is_still_parked() {
    const CANCEL_AFTER_NS: i64 = 20_000_000;
    // Far beyond the cancellation deadline: the server must still be
    // parked when the deadline fires.
    const SERVER_DELAY_NS: i64 = 5_000_000_000;

    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    let (record, elapsed_ns) = drive_sim_body(sim_clock.clone(), async {
        let url = "grpc://duplex.invalid:50051".to_string();
        let endpoint_id = EndpointId::new("kserve_v2_infer").unwrap();
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &endpoint_id,
                RawEndpointConfig {
                    urls: vec![url.clone()],
                    streaming: true,
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut table = PreparedEndpointTable::new();
        let key = table.push(endpoint).unwrap();
        let table = Rc::new(table);

        let clock: Rc<dyn aiperf_core::clock::Clock> = sim_clock.clone();
        let started_ns = clock.now_ns();
        let sink = GrpcTransportSink::new(
            clock.clone(),
            0,
            &[url],
            "model",
            GrpcTransportSinkConfig::default(),
        )
        .unwrap()
        .with_channel_connector(Rc::new(DuplexChannelConnector {
            service: SlowKServeServer {
                clock: sim_clock.clone(),
                delay_ns: SERVER_DELAY_NS,
            },
        }))
        .with_prepared_endpoints(table.clone())
        .unwrap();

        let mut turn = slow_turn(key, endpoint_id);
        turn.request.cancel_after_ns = Some(CANCEL_AFTER_NS);

        let result = sink
            .dispatch_reported(
                prepared_dispatch(table.as_ref(), key, turn, sink.raw_capture_policy()),
                &NoopObserver,
                &|_| {},
            )
            .await
            .unwrap();
        (result, clock.now_ns() - started_ns)
    });

    assert_eq!(
        record.outcome.terminal,
        ReplayTerminalStatus::Canceled,
        "the deadline must cancel the in-flight RPC"
    );
    assert_eq!(
        elapsed_ns, CANCEL_AFTER_NS,
        "cancellation must fire at exactly its authored deadline, not the server's delay"
    );
}

#[tokio::test]
async fn grpc_endpoint_table_invariants_fail_before_submission_or_abort() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for mismatch in [false, true] {
                let id = EndpointId::new("vllm_grpc_generate").unwrap();
                let endpoint = EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &id,
                        RawEndpointConfig {
                            streaming: true,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let mut table = PreparedEndpointTable::new();
                let key = table.push(endpoint).unwrap();
                let table = Rc::new(table);
                let mut sink = GrpcTransportSink::new(
                    aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
                    0,
                    &["grpc://127.0.0.1:9".into()],
                    "model",
                    GrpcTransportSinkConfig::default(),
                )
                .unwrap();
                if mismatch {
                    sink = sink.with_prepared_endpoints(table.clone()).unwrap();
                }
                let mut turn = slow_turn(key, id);
                if mismatch {
                    let aiperf_core::request_execution::dispatch::PreparedEndpointBinding::Prepared(
                        reference,
                    ) = &mut turn.endpoint;
                    reference.endpoint_id = EndpointId::new("kserve_v2_infer").unwrap();
                }
                let (turn, operation) =
                    prepared_dispatch(table.as_ref(), key, turn, sink.raw_capture_policy())
                        .into_parts();
                assert!(
                    operation.cleanup_control().is_some(),
                    "fixture carries a real abort control"
                );
                let observer = TokenRecordingObserver::default();
                let error = sink
                    .dispatch_reported(
                        PreparedGrpcDispatch::new(turn, operation),
                        &observer,
                        &|_| {},
                    )
                    .await
                    .unwrap_err();
                assert!(error.to_string().contains(if mismatch {
                    "different endpoint"
                } else {
                    "requires a prepared endpoint table"
                }));
                assert_eq!(
                    observer.admits.get(),
                    0,
                    "lookup precedes all wire submission"
                );
                assert_eq!(observer.input_callbacks.get(), 0);
            }
        })
        .await;
}

fn slow_turn(key: EndpointKey, endpoint_id: EndpointId) -> PreparedTurn {
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: "s".to_string(),
        responses_continuation_keys: None,
        request: Request {
            uuid: Uuid::new_v4(),
            input_length: 1,
            max_output_tokens: 4,
            prompt_text: None,
            body: Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
                Bytes::new(),
            )),
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: true,
            x_correlation_id: Some("c".to_string()),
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
        endpoint: aiperf_core::request_execution::dispatch::PreparedEndpointBinding::Prepared(
            PreparedEndpointReference { key, endpoint_id },
        ),
        data_policy: TurnDataPolicy::ordinary(),
        deferred: None,
        endpoint_aware: true,
        allows_response_chaining: true,
    }
}

fn record_without_responses() -> GrpcRequestRecord {
    let mut record = GrpcRequestRecord::started(
        1,
        &aiperf_core::grpc_protocols::GrpcApplicationRequest::new(
            &aiperf_core::grpc_protocols::GrpcMethodDescriptor::new(
                "/test.Runtime/Infer",
                aiperf_core::grpc_protocols::GrpcMethodCardinality::Unary,
            ),
            [Bytes::from_static(b"request")],
        )
        .expect("fixture application request"),
    );
    record.end_ns = Some(2);
    record.status = Some(200);
    record
}

fn captured_projection(perf_ns: i64, body: &'static [u8]) -> Response {
    Response::Text(TextResponse {
        perf_ns,
        text: String::from_utf8_lossy(body).into_owned(),
        body: Bytes::from_static(body),
        content_type: Some("application/json".to_string()),
    })
}

fn dispatch_sglang_script(
    script: Vec<SglangScriptItem>,
    stream_output_mode: &'static str,
) -> TestDispatch {
    dispatch_sglang_script_with_options(script, stream_output_mode, None, false, None, &|_| {})
}

fn dispatch_sglang_script_with_cancel(
    script: Vec<SglangScriptItem>,
    stream_output_mode: &'static str,
    cancel_after_ns: Option<i64>,
) -> TestDispatch {
    dispatch_sglang_script_with_options(
        script,
        stream_output_mode,
        cancel_after_ns,
        false,
        None,
        &|_| {},
    )
}

fn dispatch_sglang_script_with_raw(
    script: Vec<SglangScriptItem>,
    stream_output_mode: &'static str,
    cancel_after_ns: Option<i64>,
) -> TestDispatch {
    dispatch_sglang_script_with_options(
        script,
        stream_output_mode,
        cancel_after_ns,
        true,
        None,
        &|_| {},
    )
}

fn dispatch_sglang_script_with_options(
    script: Vec<SglangScriptItem>,
    stream_output_mode: &'static str,
    cancel_after_ns: Option<i64>,
    capture_raw: bool,
    response_limits: Option<(usize, u64)>,
    on_first_token: &dyn Fn(i64),
) -> TestDispatch {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(sim_clock.clone(), async move {
        let url = "grpc://duplex.invalid:50051".to_string();
        let endpoint_id = EndpointId::new("sglang_runtime_v1_generate").unwrap();
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &endpoint_id,
                RawEndpointConfig {
                    urls: vec![url.clone()],
                    streaming: true,
                    extra: serde_json::json!({
                        "stream_output_mode": stream_output_mode,
                    })
                    .as_object()
                    .cloned(),
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut table = PreparedEndpointTable::new();
        let key = table.push(endpoint).unwrap();
        let table = Rc::new(table);

        let clock: Rc<dyn aiperf_core::clock::Clock> = sim_clock;
        let mut sink = GrpcTransportSink::new(
            clock,
            0,
            std::slice::from_ref(&url),
            "model",
            GrpcTransportSinkConfig {
                capture_raw,
                ..GrpcTransportSinkConfig::default()
            },
        )
        .unwrap();
        if let Some((max_response_frames, max_response_bytes)) = response_limits {
            sink.max_response_frames = max_response_frames;
            sink.max_response_bytes = max_response_bytes;
        }
        let sink = sink
            .with_channel_connector(Rc::new(DuplexChannelConnector {
                service: ScriptedSglangServer { script },
            }))
            .with_prepared_endpoints(table.clone())
            .unwrap();

        let mut turn = slow_turn(key, endpoint_id);
        if capture_raw {
            turn.request.uuid = Uuid::from_u128(0x5a1a_0001);
        }
        turn.request.cancel_after_ns = cancel_after_ns;
        let (turn, operation) =
            prepared_dispatch(table.as_ref(), key, turn, sink.raw_capture_policy()).into_parts();
        assert!(
            operation.cleanup_control().is_none(),
            "SGLang fixture must exercise the no-cleanup operation path"
        );
        sink.dispatch_reported(
            PreparedGrpcDispatch::new(turn, operation),
            &NoopObserver,
            on_first_token,
        )
        .await
        .unwrap()
    })
}

fn dispatch_sglang_text_script(
    script: Vec<SglangTextScriptItem>,
    stream_output_mode: &'static str,
) -> TestDispatch {
    dispatch_sglang_text_script_with_options(script, stream_output_mode, None, false)
}

fn dispatch_sglang_text_script_with_cancel(
    script: Vec<SglangTextScriptItem>,
    stream_output_mode: &'static str,
    cancel_after_ns: Option<i64>,
) -> TestDispatch {
    dispatch_sglang_text_script_with_options(script, stream_output_mode, cancel_after_ns, false)
}

fn dispatch_sglang_text_script_with_raw(
    script: Vec<SglangTextScriptItem>,
    stream_output_mode: &'static str,
    cancel_after_ns: Option<i64>,
) -> TestDispatch {
    dispatch_sglang_text_script_with_options(script, stream_output_mode, cancel_after_ns, true)
}

fn dispatch_sglang_text_script_with_options(
    script: Vec<SglangTextScriptItem>,
    stream_output_mode: &'static str,
    cancel_after_ns: Option<i64>,
    capture_raw: bool,
) -> TestDispatch {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(sim_clock.clone(), async move {
        let url = "grpc://duplex.invalid:50051".to_string();
        let endpoint_id = EndpointId::new("sglang_runtime_v1_text_generate").unwrap();
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &endpoint_id,
                RawEndpointConfig {
                    urls: vec![url.clone()],
                    streaming: true,
                    extra: serde_json::json!({
                        "stream_output_mode": stream_output_mode,
                    })
                    .as_object()
                    .cloned(),
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut table = PreparedEndpointTable::new();
        let key = table.push(endpoint).unwrap();
        let table = Rc::new(table);

        let clock: Rc<dyn aiperf_core::clock::Clock> = sim_clock;
        let sink = GrpcTransportSink::new(
            clock,
            0,
            std::slice::from_ref(&url),
            "model",
            GrpcTransportSinkConfig {
                capture_raw,
                ..GrpcTransportSinkConfig::default()
            },
        )
        .unwrap()
        .with_channel_connector(Rc::new(DuplexChannelConnector {
            service: ScriptedSglangTextServer {
                script,
                expected_text: "prompt",
            },
        }))
        .with_prepared_endpoints(table.clone())
        .unwrap()
        .with_optional_token_accounting(Some(RecordTokenAccounting::endpoint(
            std::sync::Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer),
            false,
        )));

        let mut turn = slow_turn(key, endpoint_id);
        if capture_raw {
            turn.request.uuid = Uuid::from_u128(0x5a1a_0001);
        }
        turn.request.cancel_after_ns = cancel_after_ns;
        sink.dispatch_reported(
            prepared_dispatch(table.as_ref(), key, turn, sink.raw_capture_policy()),
            &NoopObserver,
            &|_| {},
        )
        .await
        .unwrap()
    })
}

fn vllm_prompt_info(prompt_tokens: u32) -> VllmScriptItem {
    VllmScriptItem::Frame(Box::new(VllmGenerateResponse {
        prompt_info: Some(PromptInfo {
            num_prompt_tokens: prompt_tokens,
            ..PromptInfo::default()
        }),
        ..VllmGenerateResponse::default()
    }))
}

fn vllm_output(
    text: &str,
    token_ids: Vec<u32>,
    finish_reason: Option<finish_info::FinishReason>,
) -> VllmScriptItem {
    let num_tokens = u32::try_from(token_ids.len()).expect("fixture token count fits u32");
    VllmScriptItem::Frame(Box::new(VllmGenerateResponse {
        outputs: Some(SequenceOutput {
            index: 0,
            text: text.to_string(),
            num_tokens,
            token_ids,
            finish_info: finish_reason.map(|finish_reason| FinishInfo {
                num_output_tokens: num_tokens,
                finish_reason: finish_reason as i32,
                ..FinishInfo::default()
            }),
            ..SequenceOutput::default()
        }),
        ..VllmGenerateResponse::default()
    }))
}

fn dispatch_vllm_script(
    script: Vec<VllmScriptItem>,
    placement_cancel_after_ns: Option<i64>,
    capture_raw: bool,
) -> (TestDispatch, Vec<Vec<String>>, u64, Uuid) {
    dispatch_vllm_script_with_abort(
        script,
        placement_cancel_after_ns,
        capture_raw,
        VllmAbortScript::Complete,
    )
}

fn dispatch_vllm_observed(
    script: Vec<VllmScriptItem>,
    placement_cancel_after_ns: Option<i64>,
    capture_raw: bool,
) -> (TestDispatch, Vec<Vec<String>>, TokenRecordingObserver, Uuid) {
    let (result, _, aborts, observer, uuid, _) = dispatch_vllm_script_with_policy_observed(
        script,
        placement_cancel_after_ns.map(PlacementCancellation::After),
        capture_raw,
        VllmAbortScript::Complete,
        None,
        None,
        None,
    );
    (result, aborts, observer, uuid)
}

fn dispatch_vllm_script_with_abort(
    script: Vec<VllmScriptItem>,
    placement_cancel_after_ns: Option<i64>,
    capture_raw: bool,
    abort_script: VllmAbortScript,
) -> (TestDispatch, Vec<Vec<String>>, u64, Uuid) {
    let (result, _, aborts, observed_tokens, uuid, _) = dispatch_vllm_script_with_policy(
        script,
        placement_cancel_after_ns.map(PlacementCancellation::After),
        capture_raw,
        abort_script,
        None,
        None,
        None,
    );
    (result, aborts, observed_tokens, uuid)
}

#[derive(Clone, Copy)]
enum PlacementCancellation {
    AlreadyCancelled,
    After(i64),
}

fn dispatch_vllm_script_with_policy(
    script: Vec<VllmScriptItem>,
    placement_cancellation: Option<PlacementCancellation>,
    capture_raw: bool,
    abort_script: VllmAbortScript,
    max_response_frames: Option<usize>,
    max_response_bytes: Option<u64>,
    total_timeout_ns: Option<i64>,
) -> (TestDispatch, Vec<String>, Vec<Vec<String>>, u64, Uuid, i64) {
    let (result, generates, aborts, observer, uuid, elapsed_ns) =
        dispatch_vllm_script_with_policy_observed(
            script,
            placement_cancellation,
            capture_raw,
            abort_script,
            max_response_frames,
            max_response_bytes,
            total_timeout_ns,
        );
    (
        result,
        generates,
        aborts,
        observer.output_tokens.get(),
        uuid,
        elapsed_ns,
    )
}

fn dispatch_vllm_script_with_policy_observed(
    script: Vec<VllmScriptItem>,
    placement_cancellation: Option<PlacementCancellation>,
    capture_raw: bool,
    abort_script: VllmAbortScript,
    max_response_frames: Option<usize>,
    max_response_bytes: Option<u64>,
    total_timeout_ns: Option<i64>,
) -> (
    TestDispatch,
    Vec<String>,
    Vec<Vec<String>>,
    TokenRecordingObserver,
    Uuid,
    i64,
) {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(sim_clock.clone(), async move {
        let url = "grpc://duplex.invalid:50051".to_string();
        let endpoint_id = EndpointId::new("vllm_grpc_generate").unwrap();
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &endpoint_id,
                RawEndpointConfig {
                    urls: vec![url.clone()],
                    streaming: true,
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut table = PreparedEndpointTable::new();
        let key = table.push(endpoint).unwrap();
        let table = Rc::new(table);
        let generate_request_ids = Arc::new(std::sync::Mutex::new(Vec::new()));
        let abort_request_ids = Arc::new(std::sync::Mutex::new(Vec::new()));

        let clock: Rc<dyn aiperf_core::clock::Clock> = sim_clock;
        let client = GrpcClientConfig {
            total_timeout_ns,
            ..GrpcClientConfig::default()
        };
        let mut sink = GrpcTransportSink::new(
            clock.clone(),
            0,
            std::slice::from_ref(&url),
            "model",
            GrpcTransportSinkConfig {
                client,
                capture_raw,
                ..GrpcTransportSinkConfig::default()
            },
        )
        .unwrap();
        if let Some(max_response_frames) = max_response_frames {
            sink.max_response_frames = max_response_frames;
        }
        if let Some(max_response_bytes) = max_response_bytes {
            sink.max_response_bytes = max_response_bytes;
        }
        let sink = sink
            .with_channel_connector(Rc::new(DuplexChannelConnector {
                service: ScriptedVllmServer {
                    script,
                    abort_script,
                    generate_request_ids: generate_request_ids.clone(),
                    abort_request_ids: abort_request_ids.clone(),
                },
            }))
            .with_prepared_endpoints(table.clone())
            .unwrap();

        let uuid = Uuid::from_u128(0x711a_0001);
        let mut turn = slow_turn(key, endpoint_id);
        turn.request.uuid = uuid;
        let cancellation = placement_cancellation.map(|policy| {
            let cancellation = CancellationToken::new();
            match policy {
                PlacementCancellation::AlreadyCancelled => cancellation.cancel(),
                PlacementCancellation::After(delay_ns) => {
                    let trigger = cancellation.clone();
                    let clock = clock.clone();
                    tokio::task::spawn_local(async move {
                        clock.sleep(delay_ns).await;
                        trigger.cancel();
                    });
                }
            }
            cancellation
        });
        let observer = TokenRecordingObserver::default();
        let start_ns = clock.now_ns();
        let result = sink
            .dispatch_reported_cancellable(
                prepared_dispatch(table.as_ref(), key, turn, sink.raw_capture_policy()),
                &observer,
                &|_| {},
                cancellation,
            )
            .await
            .unwrap();
        let elapsed_ns = clock.now_ns().saturating_sub(start_ns);
        let generates = generate_request_ids
            .lock()
            .expect("Generate recorder is not poisoned")
            .clone();
        let aborts = abort_request_ids
            .lock()
            .expect("Abort recorder is not poisoned")
            .clone();
        (result, generates, aborts, observer, uuid, elapsed_ns)
    })
}

#[tokio::test(flavor = "current_thread")]
async fn grpc_operation_and_typed_commit_precede_ordinary_input_count() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for failed in [false, true] {
                let clock: Rc<dyn Clock> = crate::kernel::event_clock::EventClock::new();
                let origin_ns = clock.now_ns();
                let endpoint_id = EndpointId::new("sglang_runtime_v1_text_generate").unwrap();
                let url = "grpc://duplex.invalid:50051".to_owned();
                let endpoint = EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &endpoint_id,
                        RawEndpointConfig {
                            urls: vec![url.clone()],
                            streaming: true,
                            extra: Some(
                                serde_json::json!({"stream_output_mode": "incremental"})
                                    .as_object()
                                    .unwrap()
                                    .clone(),
                            ),
                            ..RawEndpointConfig::default()
                        },
                    )
                    .unwrap();
                let mut table = PreparedEndpointTable::new();
                let key = table.push(endpoint).unwrap();
                let table = Rc::new(table);
                let (accounting, started, release) =
                    crate::kernel::test_util::gated_input_accounting();
                let sink = GrpcTransportSink::new(
                    clock.clone(),
                    origin_ns,
                    &[url],
                    "model",
                    GrpcTransportSinkConfig {
                        capture_raw: true,
                        ..GrpcTransportSinkConfig::default()
                    },
                )
                .unwrap()
                .with_channel_connector(Rc::new(DuplexChannelConnector {
                    service: ScriptedSglangTextServer {
                        script: if failed {
                            vec![
                                SglangTextScriptItem::Frame {
                                    text: "partial".into(),
                                    finished: false,
                                },
                                SglangTextScriptItem::StreamError,
                            ]
                        } else {
                            vec![SglangTextScriptItem::Frame {
                                text: "answer".into(),
                                finished: true,
                            }]
                        },
                        expected_text: "prompt",
                    },
                }))
                .with_prepared_endpoints(table.clone())
                .unwrap()
                .with_optional_token_accounting(Some(accounting));
                let turn = slow_turn(key, endpoint_id);
                let uuid = turn.request.uuid;
                let observer = aiperf_results::metrics::observer::NativeMetricsObserver::new(
                    clock,
                    origin_ns,
                    aiperf_core::model::metrics::MetricsConfig::default(),
                );
                observer.on_arrival(
                    uuid,
                    0,
                    turn.request.input_length,
                    turn.request.max_output_tokens,
                );
                let mut report = pending_report(uuid, true);
                report.demand.ingest = IngestDemand::Snapshot;
                let result = sink
                    .dispatch_prepared_collect(
                        prepared_dispatch(table.as_ref(), key, turn, sink.raw_capture_policy()),
                        &observer,
                        &|_| {},
                        &mut report,
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    result.outcome.terminal,
                    if failed {
                        ReplayTerminalStatus::Failed
                    } else {
                        ReplayTerminalStatus::Completed
                    }
                );
                assert_eq!(
                    result.grpc_commit.is_some(),
                    !failed,
                    "typed continuation is operation-ready only after success"
                );
                assert!(matches!(report.counts, RequestTokenCounts::Pending(_)));
                assert!(
                    matches!(
                        started.try_recv(),
                        Err(std::sync::mpsc::TryRecvError::Empty)
                    ),
                    "ordinary work is not submitted by dispatch"
                );
                let settlement = report.settlement.unwrap();
                aiperf_core::request_execution::measure::freeze_request_report(
                    &observer,
                    &mut report,
                    settlement,
                )
                .unwrap();
                release.send(()).unwrap();
                let ready = aiperf_core::request_execution::measure::complete_request_report(
                    &observer,
                    &mut report,
                )
                .await
                .unwrap();
                assert_eq!(ready.settlement, settlement);
                let ingest = ready.ingest.unwrap();
                assert_eq!(ingest.end_ns, result.outcome.end_ns - origin_ns);
                if !failed {
                    assert_eq!(ingest.tokens.output, Some(6));
                }
                assert!(ready.exchange.is_some());
                assert_eq!(ready.response.is_some(), !failed);
                if failed {
                    assert_eq!(
                        ready.receipt.response_capture,
                        aiperf_core::request_execution::dispatch::PayloadReceipt::ObservedAbsent(
                            PayloadAbsenceReason::NoResponseProduced
                        )
                    );
                }
            }
        })
        .await;
}

#[test]
fn missing_requested_grpc_projection_fails_reporting_without_reclassification() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    aiperf_core::clock::drive_sim_body(clock.clone(), async {
        let uuid = Uuid::from_u128(413);
        let native = aiperf_results::metrics::observer::NativeMetricsObserver::new(
            clock,
            0,
            aiperf_core::model::metrics::MetricsConfig::default(),
        );
        native.on_arrival(uuid, 0, 0, 0);
        let mut report = pending_report(uuid, true);
        let settlement = OperationSettlement {
            terminal: ReplayTerminalStatus::Completed,
            at_ns: 10,
        };
        report.freeze_settlement(settlement).unwrap();
        report.freeze_control(None).unwrap();
        let outcome = TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
            start_ns: 0,
            end_ns: 10,
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: Some(0),
            http: RequestTrace::default(),
        };
        capture_grpc_report(true, &mut report, &outcome, None, RequestRecord::started(0)).unwrap();
        aiperf_core::request_execution::measure::freeze_request_report(
            &native,
            &mut report,
            settlement,
        )
        .unwrap();
        let error =
            aiperf_core::request_execution::measure::complete_request_report(&native, &mut report)
                .await
                .unwrap_err();
        assert_eq!(
            error,
            aiperf_core::request_execution::dispatch::RequestReportError::MissingRequestedExchange
        );
        assert_eq!(report.settlement.unwrap(), settlement);
    });
}

#[test]
fn original_grpc_settlement_precedes_cleanup_and_reporting_exactly_once() {
    type OriginalSettlement = (Uuid, ReplayTerminalStatus, i64, i64, i64);
    struct OperationObserver {
        clock: Rc<dyn Clock>,
        originals: std::cell::RefCell<Vec<OriginalSettlement>>,
        terminals: Cell<usize>,
    }
    impl RequestObserver for OperationObserver {
        fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
        fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
        fn on_token(&self, _: Uuid, _: i64) {}
        fn on_operation_settled(
            &self,
            uuid: Uuid,
            terminal: ReplayTerminalStatus,
            start_ns: i64,
            end_ns: i64,
        ) {
            self.originals.borrow_mut().push((
                uuid,
                terminal,
                start_ns,
                end_ns,
                self.clock.now_ns(),
            ));
        }
        fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {
            self.terminals.set(self.terminals.get() + 1);
        }
    }
    const ORIGIN_NS: i64 = 17;
    const START_NS: i64 = 77;
    const CANCEL_AFTER_NS: i64 = 20_000_000;
    for case in [
        "success",
        "conflict",
        "stream_error",
        "stream_cancel",
        "setup_timeout",
        "setup_cancel",
    ] {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        clock.advance_to(START_NS);
        drive_sim_body(clock.clone(), async {
            let url = "grpc://duplex.invalid:50051".to_owned();
            let endpoint_id = EndpointId::new("vllm_grpc_generate").unwrap();
            let endpoint = EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &endpoint_id,
                    RawEndpointConfig {
                        urls: vec![url.clone()],
                        streaming: true,
                        ..Default::default()
                    },
                )
                .unwrap();
            let mut table = PreparedEndpointTable::new();
            let key = table.push(endpoint).unwrap();
            let table = Rc::new(table);
            let generates = Arc::new(std::sync::Mutex::new(Vec::new()));
            let aborts = Arc::new(std::sync::Mutex::new(Vec::new()));
            let succeeded = matches!(case, "success" | "conflict");
            let script = match case {
                "success" | "conflict" => vec![vllm_output(
                    "answer",
                    vec![41],
                    Some(finish_info::FinishReason::Stop),
                )],
                "stream_error" => vec![VllmScriptItem::StreamError],
                "stream_cancel" => vec![
                    vllm_output("partial", vec![41], None),
                    VllmScriptItem::ParkForever,
                ],
                "setup_timeout" | "setup_cancel" => vec![VllmScriptItem::ParkHeaders],
                _ => panic!("unexpected test case"),
            };
            let sink = GrpcTransportSink::new(
                clock.clone(),
                ORIGIN_NS,
                &[url],
                "model",
                GrpcTransportSinkConfig {
                    capture_raw: true,
                    client: GrpcClientConfig {
                        total_timeout_ns: (case == "setup_timeout").then_some(CANCEL_AFTER_NS),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap()
            .with_channel_connector(Rc::new(DuplexChannelConnector {
                service: ScriptedVllmServer {
                    script,
                    abort_script: VllmAbortScript::ParkForever,
                    generate_request_ids: generates.clone(),
                    abort_request_ids: aborts.clone(),
                },
            }))
            .with_prepared_endpoints(table.clone())
            .unwrap()
            .with_optional_token_accounting(Some(RecordTokenAccounting::endpoint(
                Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer),
                false,
            )));
            let turn = slow_turn(key, endpoint_id);
            let uuid = turn.request.uuid;
            let cancellation = matches!(case, "stream_cancel" | "setup_cancel").then(|| {
                let cancellation = CancellationToken::new();
                let trigger = cancellation.clone();
                let clock = clock.clone();
                tokio::task::spawn_local(async move {
                    clock.sleep(CANCEL_AFTER_NS).await;
                    trigger.cancel();
                });
                cancellation
            });
            let observer = OperationObserver {
                clock: clock.clone(),
                originals: Default::default(),
                terminals: Cell::new(0),
            };
            let mut report = pending_report(uuid, true);
            if case == "conflict" {
                report
                    .freeze_settlement(OperationSettlement {
                        terminal: ReplayTerminalStatus::Failed,
                        at_ns: -1,
                    })
                    .unwrap();
            }
            let result = sink
                .dispatch_prepared_collect_cancellable(
                    prepared_dispatch(&table, key, turn, sink.raw_capture_policy()),
                    &observer,
                    &|_| {},
                    cancellation,
                    &mut report,
                )
                .await
                .unwrap();
            let terminal = if succeeded {
                ReplayTerminalStatus::Completed
            } else if case.ends_with("cancel") {
                ReplayTerminalStatus::Canceled
            } else {
                ReplayTerminalStatus::Failed
            };
            assert_eq!(result.outcome.terminal, terminal, "{case}");
            assert_eq!(result.grpc_commit.is_some(), succeeded, "{case}");
            let original = {
                let originals = observer.originals.borrow();
                assert_eq!(originals.len(), 1, "{case}: exactly one producer witness");
                originals[0]
            };
            assert_eq!(
                original,
                (
                    uuid,
                    terminal,
                    result.outcome.start_ns - ORIGIN_NS,
                    result.outcome.end_ns - ORIGIN_NS,
                    result.outcome.end_ns
                ),
                "{case}"
            );
            assert_eq!(original.2, START_NS - ORIGIN_NS);
            assert_eq!(
                observer.terminals.get(),
                0,
                "original facts do not publish a native terminal"
            );
            assert!(matches!(report.counts, RequestTokenCounts::Pending(_)));
            if succeeded {
                assert!(aborts.lock().unwrap().is_empty());
            } else {
                assert_eq!(
                    *aborts.lock().unwrap(),
                    vec![vec![uuid.to_string()]],
                    "{case}: actual Abort reached server"
                );
                assert!(
                    clock.now_ns() >= original.4 + GRPC_OPERATION_CLEANUP_TIMEOUT_NS,
                    "{case}: producer callback precedes held Abort timeout"
                );
            }
            if case == "conflict" {
                assert_eq!(
                    report.report_error(),
                    Some(&RequestReportError::InvalidLifecycle)
                );
            } else {
                let settlement = report.settlement.unwrap();
                report.freeze_settlement(settlement).unwrap();
                sink.finalize_dispatch_report(&mut report, settlement)
                    .unwrap();
                finish_test_report(&observer, &mut report).await;
                assert_eq!(observer.terminals.get(), 1);
            }
            assert_eq!(
                observer.originals.borrow().len(),
                1,
                "{case}: reconciliation/reporting never republishes original facts"
            );
        });
    }
}

#[test]
fn vllm_success_commits_terminal_text_tokens_and_history_without_abort() {
    let (result, aborts, observer, _) = dispatch_vllm_observed(
        vec![
            vllm_prompt_info(3),
            vllm_output(
                "a haiku",
                vec![41, 42],
                Some(finish_info::FinishReason::Stop),
            ),
        ],
        None,
        true,
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert_eq!(result.outcome.prompt_tokens, Some(3));
    assert_eq!(result.outcome.completion_tokens, Some(2));
    assert_eq!(
        result.outcome.model_response.output_token_ids,
        Some(vec![41, 42])
    );
    assert_eq!(
        result.outcome.model_response.assistant_message,
        Some(serde_json::json!({
            "role": "assistant",
            "content": "a haiku",
        }))
    );
    assert_eq!(
        result.outcome.model_response.assistant_raw_messages, None,
        "the gRPC commit owns continuation replay without a report-only raw copy"
    );
    assert_eq!(observer.output_tokens.get(), 2);
    let usages = observer.usages.borrow();
    assert_eq!(usages.len(), 1);
    assert_eq!(usages[0].prompt_tokens, Some(3));
    assert_eq!(usages[0].completion_tokens, Some(2));
    assert_ne!(usages[0], ObservedUsage::default());
    assert_eq!(observer.endpoint_metrics.borrow().len(), 1);
    assert_eq!(result.exchange().record.responses.len(), 2);
    assert!(
        aborts.is_empty(),
        "completed generation must not issue Abort"
    );
}

#[test]
fn vllm_empty_terminal_response_completes_without_history_or_abort() {
    let (result, aborts, observed_tokens, _) = dispatch_vllm_script(
        vec![
            vllm_prompt_info(3),
            vllm_output("", Vec::new(), Some(finish_info::FinishReason::Stop)),
        ],
        None,
        true,
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert_eq!(result.outcome.prompt_tokens, Some(3));
    assert_eq!(result.outcome.completion_tokens, Some(0));
    assert_eq!(result.outcome.response_text, "");
    assert_eq!(result.outcome.model_response.assistant_message, None);
    assert_eq!(result.outcome.model_response.output_token_ids, None);
    assert_eq!(observed_tokens, 0);
    assert_eq!(result.exchange().record.responses.len(), 2);
    assert!(
        aborts.is_empty(),
        "completed generation must not issue Abort"
    );
}

#[test]
fn vllm_empty_text_frame_with_token_ids_preserves_live_timing_and_content() {
    // This fails when a native token frame with an empty visible-text delta
    // returns before live observation and terminal content accounting.
    let (result, aborts, observed_tokens, _) = dispatch_vllm_script(
        vec![
            vllm_prompt_info(3),
            vllm_output("", vec![41], Some(finish_info::FinishReason::Stop)),
        ],
        None,
        true,
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert_eq!(result.outcome.response_text, "");
    assert_eq!(
        result.outcome.model_response.output_token_ids,
        Some(vec![41])
    );
    assert_eq!(
        observed_tokens, 1,
        "the ID-bearing frame must reach live token observation and TTFT release"
    );
    assert!(
        result.outcome.last_content_ns.is_some(),
        "the ID-bearing frame must advance terminal last-content accounting"
    );
    assert!(aborts.is_empty());
}

#[test]
fn vllm_partial_failure_keeps_token_timing_and_raw_frames_and_partial_replay() {
    let (result, aborts, observer, uuid) = dispatch_vllm_observed(
        vec![
            vllm_prompt_info(3),
            vllm_output("partial", vec![41], None),
            VllmScriptItem::StreamError,
        ],
        None,
        true,
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    // The produced partial reply is retained for continuation replay; the
    // reported usage and endpoint metrics stay gated on a completed terminal.
    assert_eq!(result.outcome.response_text, "partial");
    assert_eq!(result.outcome.prompt_tokens, None);
    assert_eq!(result.outcome.completion_tokens, None);
    assert!(
        matches!(
            result.report.response(),
            ReportPayload::ProvenAbsent(PayloadAbsenceReason::NoResponseProduced)
        ),
        "failed streams retain replay evidence without manufacturing semantic response output"
    );
    assert_eq!(
        result
            .report
            .native_response
            .as_ref()
            .and_then(|response| response.completion_tokens),
        None
    );
    assert_eq!(result.outcome.model_response.assistant_message, None);
    assert_eq!(
        result.outcome.model_response.output_token_ids.as_deref(),
        Some([41].as_slice())
    );
    assert_eq!(
        observer.output_tokens.get(),
        1,
        "partial token timing remains observable"
    );
    assert_eq!(
        observer.usages.borrow().as_slice(),
        &[ObservedUsage::default()],
        "failed partial output emits one provisional usage callback with no terminal usage"
    );
    assert_eq!(
        observer.endpoint_metrics.borrow().as_slice(),
        &[ObservedEndpointMetrics::default()],
        "failed partial output emits one provisional endpoint-metrics callback with no terminal metrics"
    );
    assert_eq!(
        result.exchange().record.responses.len(),
        2,
        "capture-gated raw evidence retains prompt and partial output frames"
    );
    assert_eq!(aborts, vec![vec![uuid.to_string()]]);
    assert!(result.exchange().record.cleanup_error.is_none());

    let (uncaptured, _, _, _) = dispatch_vllm_script(
        vec![
            vllm_prompt_info(3),
            vllm_output("partial", vec![41], None),
            VllmScriptItem::StreamError,
        ],
        None,
        false,
    );
    assert!(
        matches!(uncaptured.report.exchange(), ReportPayload::Unresolved),
        "raw frame projections remain capture-gated on failed streams"
    );
}

#[test]
fn vllm_missing_finish_emits_provisional_default_usage_and_metrics() {
    let (result, aborts, observer, uuid) = dispatch_vllm_observed(
        vec![vllm_prompt_info(3), vllm_output("partial", vec![41], None)],
        None,
        true,
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(result.outcome.response_text, "partial");
    assert_eq!(result.outcome.prompt_tokens, None);
    assert_eq!(result.outcome.completion_tokens, None);
    assert_eq!(observer.output_tokens.get(), 1);
    assert_eq!(
        observer.usages.borrow().as_slice(),
        &[ObservedUsage::default()],
        "missing finish emits one provisional usage callback with no terminal usage"
    );
    assert_eq!(
        observer.endpoint_metrics.borrow().as_slice(),
        &[ObservedEndpointMetrics::default()],
        "missing finish emits one provisional endpoint-metrics callback with no terminal metrics"
    );
    assert_eq!(aborts, vec![vec![uuid.to_string()]]);
}

#[test]
fn vllm_malformed_frame_aborts_before_parked_stream_timeout() {
    const STREAM_TIMEOUT_NS: i64 = 5_000_000_000;

    let (result, generates, aborts, _, uuid, elapsed_ns) = dispatch_vllm_script_with_policy(
        vec![
            VllmScriptItem::MalformedFrame(Bytes::from_static(b"\xff")),
            VllmScriptItem::ParkForever,
        ],
        None,
        true,
        VllmAbortScript::Complete,
        None,
        None,
        Some(STREAM_TIMEOUT_NS),
    );

    assert_eq!(generates, vec![uuid.to_string()]);
    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(result.outcome.completion_error, CompletionError::Present);
    assert_eq!(
        result.report.error_details.as_ref().map(|error| error.kind),
        Some(ErrorKind::Decode)
    );
    assert_eq!(aborts, vec![vec![uuid.to_string()]]);
    assert!(
        elapsed_ns < STREAM_TIMEOUT_NS,
        "the first protobuf decode failure must stop response polling before the parked stream deadline"
    );
    assert_synthesized_error_has_terminal_timing(&result);
    assert_eq!(
        result.outcome.model_response.error_kind.as_deref(),
        Some("grpc_invalid_response")
    );
}

#[test]
fn vllm_cancellation_waits_for_abort_and_preserves_partial_evidence() {
    let (result, aborts, observer, uuid) = dispatch_vllm_observed(
        vec![
            vllm_prompt_info(3),
            vllm_output("partial", vec![41], None),
            VllmScriptItem::ParkForever,
        ],
        Some(20_000_000),
        true,
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Canceled);
    assert_eq!(result.outcome.response_text, "partial");
    assert_eq!(result.outcome.model_response.assistant_message, None);
    assert_eq!(
        result.outcome.model_response.output_token_ids.as_deref(),
        Some([41].as_slice())
    );
    assert_eq!(
        observer.output_tokens.get(),
        1,
        "partial token timing remains observable"
    );
    assert_eq!(
        observer.usages.borrow().as_slice(),
        &[ObservedUsage::default()],
        "cancelled partial output emits one provisional usage callback with no terminal usage"
    );
    assert_eq!(
        observer.endpoint_metrics.borrow().as_slice(),
        &[ObservedEndpointMetrics::default()],
        "cancelled partial output emits one provisional endpoint-metrics callback with no terminal metrics"
    );
    assert_eq!(result.exchange().record.status, Some(499));
    assert!(result.exchange().record.cancellation_ns.is_some());
    assert_eq!(result.exchange().record.responses.len(), 2);
    assert_eq!(aborts, vec![vec![uuid.to_string()]]);
    assert!(result.exchange().record.cleanup_error.is_none());
}

#[test]
fn vllm_pre_send_placement_cancellation_never_submits_or_aborts() {
    let (result, generates, aborts, _, _, _) = dispatch_vllm_script_with_policy(
        vec![vllm_output(
            "unused",
            vec![41],
            Some(finish_info::FinishReason::Stop),
        )],
        Some(PlacementCancellation::AlreadyCancelled),
        false,
        VllmAbortScript::Complete,
        None,
        None,
        None,
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Canceled);
    assert!(
        generates.is_empty(),
        "an already-cancelled placement must not submit GenerateStream"
    );
    assert!(
        aborts.is_empty(),
        "a request the provider never observed must not issue Abort"
    );
}

#[test]
fn vllm_header_wait_placement_cancellation_is_bounded_and_aborts() {
    const CANCEL_AFTER_NS: i64 = 20_000_000;
    const SETUP_TIMEOUT_NS: i64 = 5_000_000_000;

    let (result, generates, aborts, _, uuid, elapsed_ns) = dispatch_vllm_script_with_policy(
        vec![VllmScriptItem::ParkHeaders],
        Some(PlacementCancellation::After(CANCEL_AFTER_NS)),
        false,
        VllmAbortScript::Complete,
        None,
        None,
        Some(SETUP_TIMEOUT_NS),
    );

    assert_eq!(
        generates,
        vec![uuid.to_string()],
        "the test must cancel only after GenerateStream reached the server"
    );
    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Canceled);
    assert_eq!(elapsed_ns, CANCEL_AFTER_NS);
    assert_eq!(aborts, vec![vec![uuid.to_string()]]);
    assert!(matches!(
        result.report.exchange(),
        ReportPayload::Unresolved
    ));
}

#[test]
fn vllm_capture_disabled_rejects_excess_response_frames_and_aborts() {
    let mut script = (0..10)
        .map(|_| vllm_output("", Vec::new(), None))
        .collect::<Vec<_>>();
    script.push(vllm_output(
        "",
        Vec::new(),
        Some(finish_info::FinishReason::Stop),
    ));

    let (result, generates, aborts, _, uuid, _) = dispatch_vllm_script_with_policy(
        script,
        None,
        false,
        VllmAbortScript::Complete,
        Some(10),
        None,
        None,
    );

    assert_eq!(generates, vec![uuid.to_string()]);
    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(aborts, vec![vec![uuid.to_string()]]);
    assert!(matches!(
        result.report.exchange(),
        ReportPayload::Unresolved
    ));
    assert!(
        result
            .outcome
            .model_response
            .error_message
            .as_deref()
            .is_some_and(|message| message.contains("response frame limit"))
    );
}

#[test]
fn vllm_frame_budget_does_not_use_mismatched_outer_turn_metadata() {
    // `prepared_dispatch` lowers max_tokens=8 while `slow_turn` deliberately
    // carries outer max_output_tokens=4. Seven valid frames are below the
    // endpoint-authored limit but exceed an outer-metadata-derived
    // frame ceiling of six.
    let mut script = (0..6)
        .map(|_| vllm_output("", Vec::new(), None))
        .collect::<Vec<_>>();
    script.push(vllm_output(
        "",
        Vec::new(),
        Some(finish_info::FinishReason::Stop),
    ));

    let (result, generates, aborts, _, uuid, _) = dispatch_vllm_script_with_policy(
        script,
        None,
        false,
        VllmAbortScript::Complete,
        None,
        None,
        None,
    );

    assert_eq!(generates, vec![uuid.to_string()]);
    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert!(aborts.is_empty());
}

#[test]
fn vllm_capture_enabled_rejects_cumulative_response_bytes_before_retaining_frame() {
    let first = vllm_output(&"a".repeat(64), Vec::new(), None);
    let terminal = vllm_output(
        &"b".repeat(64),
        Vec::new(),
        Some(finish_info::FinishReason::Stop),
    );
    let frame_len = |item: &VllmScriptItem| match item {
        VllmScriptItem::Frame(response) => response.encoded_len(),
        _ => panic!("byte-bound fixture must contain response frames"),
    };
    let max_response_bytes = frame_len(&first).max(frame_len(&terminal));

    let (result, generates, aborts, _, uuid, _) = dispatch_vllm_script_with_policy(
        vec![first, terminal],
        None,
        true,
        VllmAbortScript::Complete,
        None,
        Some(max_response_bytes as u64),
        None,
    );

    assert_eq!(generates, vec![uuid.to_string()]);
    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(aborts, vec![vec![uuid.to_string()]]);
    assert_eq!(
        result.exchange().record.responses.len(),
        1,
        "the over-budget frame must be refused before capture projection retention"
    );
    assert!(
        result
            .outcome
            .model_response
            .error_message
            .as_deref()
            .is_some_and(|message| message.contains("response byte limit"))
    );
    assert!(result.exchange().record.end_ns.is_some());
    assert_eq!(result.exchange().record.status, Some(502));
    assert_eq!(
        result
            .exchange()
            .record
            .error
            .as_ref()
            .map(|error| error.kind),
        Some(ErrorKind::Decode)
    );
    let trace = result
        .exchange()
        .record
        .trace
        .as_ref()
        .expect("bounded response failure retains a terminal trace");
    assert!(trace.response_receive_end_ns.is_some());
    assert!(trace.error_timestamp_ns.is_some());
}

#[test]
fn vllm_abort_timeout_is_bounded_secondary_cancellation_evidence() {
    let (result, aborts, _, uuid) = dispatch_vllm_script_with_abort(
        vec![
            vllm_output("partial", vec![41], None),
            VllmScriptItem::ParkForever,
        ],
        Some(20_000_000),
        true,
        VllmAbortScript::ParkForever,
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Canceled);
    assert_eq!(aborts, vec![vec![uuid.to_string()]]);
    assert_eq!(
        result
            .exchange()
            .record
            .error
            .as_ref()
            .map(|error| error.kind),
        Some(ErrorKind::Cancelled)
    );
    let cleanup = result
        .exchange()
        .record
        .cleanup_error
        .as_ref()
        .expect("bounded Abort timeout remains secondary record evidence");
    assert_eq!(cleanup.kind, ErrorKind::Timeout);
    assert_eq!(cleanup.code, Some(504));
}

#[test]
fn vllm_abort_failure_is_redacted_without_replacing_primary_failure() {
    let (result, aborts, _, uuid) = dispatch_vllm_script_with_abort(
        vec![
            vllm_output("partial", vec![41], None),
            VllmScriptItem::StreamError,
        ],
        None,
        true,
        VllmAbortScript::Fail("Authorization: Bearer abort-secret".to_string()),
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(aborts, vec![vec![uuid.to_string()]]);
    assert!(
        result.exchange().record.error.is_some(),
        "primary failure is retained"
    );
    let cleanup = result
        .exchange()
        .record
        .cleanup_error
        .as_ref()
        .expect("Abort failure remains secondary record evidence");
    assert_eq!(cleanup.kind, ErrorKind::Http);
    assert!(!cleanup.message.contains("abort-secret"));
    assert!(cleanup.message.contains("<redacted>"));
}

#[test]
fn duplex_cancellation_observation_reaches_genuine_native_report() {
    use aiperf_core::model::metrics::MetricsConfig;
    use aiperf_core::request_execution::dispatch::MeasuredContext;
    use aiperf_results::metrics::observer::NativeMetricsObserver;
    for raw in [false, true] {
        for case in ["success", "pre_cancel", "stream_cancel"] {
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            clock.advance_to(77);
            drive_sim_body(clock.clone(), async {
                let url = "grpc://duplex.invalid:50051".to_owned();
                let endpoint_id = EndpointId::new("vllm_grpc_generate").unwrap();
                let endpoint = EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &endpoint_id,
                        RawEndpointConfig {
                            urls: vec![url.clone()],
                            streaming: true,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let mut table = PreparedEndpointTable::new();
                let key = table.push(endpoint).unwrap();
                let table = Rc::new(table);
                let script = if case == "success" {
                    vec![vllm_output(
                        "answer",
                        vec![41],
                        Some(finish_info::FinishReason::Stop),
                    )]
                } else {
                    vec![
                        vllm_output("partial", vec![41], None),
                        VllmScriptItem::ParkForever,
                    ]
                };
                let sink = GrpcTransportSink::new(
                    clock.clone(),
                    17,
                    &[url],
                    "model",
                    GrpcTransportSinkConfig {
                        capture_raw: raw,
                        ..Default::default()
                    },
                )
                .unwrap()
                .with_channel_connector(Rc::new(DuplexChannelConnector {
                    service: ScriptedVllmServer {
                        script,
                        abort_script: VllmAbortScript::Complete,
                        generate_request_ids: Arc::new(std::sync::Mutex::new(Vec::new())),
                        abort_request_ids: Arc::new(std::sync::Mutex::new(Vec::new())),
                    },
                }))
                .with_prepared_endpoints(table.clone())
                .unwrap();
                let turn = slow_turn(key, endpoint_id);
                let uuid = turn.request.uuid;
                let mut report = pending_report(uuid, raw);
                report.demand.ingest = IngestDemand::Consume;
                report.demand.response_capture = false;
                let context = MeasuredContext {
                    credit_phase: CreditPhase::Profiling,
                    arrival_ns: 60,
                    input_length: turn.request.input_length,
                    requested_output_length: turn.request.max_output_tokens,
                    metadata: Default::default(),
                    report: report.demand,
                    control_policy: OperationControlPolicy {
                        context_overflow_substrings: Arc::from([]),
                        classify_context_overflow:
                            aiperf_workloads::agentx::scenario::is_context_overflow_response,
                    },
                };
                let observer =
                    NativeMetricsObserver::new(clock.clone(), 17, MetricsConfig::default());
                aiperf_core::request_execution::measure::begin_measured_request(
                    &observer, uuid, &context,
                );
                let cancellation = CancellationToken::new();
                if case == "pre_cancel" {
                    cancellation.cancel();
                }
                if case == "stream_cancel" {
                    let trigger = cancellation.clone();
                    let clock = clock.clone();
                    tokio::task::spawn_local(async move {
                        clock.sleep(20_000_000).await;
                        trigger.cancel();
                    });
                }
                let result = sink
                    .dispatch_prepared_collect_cancellable(
                        prepared_dispatch(&table, key, turn, sink.raw_capture_policy()),
                        &observer,
                        &|_| {},
                        Some(cancellation),
                        &mut report,
                    )
                    .await
                    .unwrap();
                let settlement = report.settlement.unwrap();
                let observed = report.native_response.as_ref().unwrap().cancellation_ns;
                if case == "success" {
                    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
                    assert_eq!(observed, None);
                } else {
                    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Canceled);
                    assert_eq!(observed, Some(settlement.at_ns + 17));
                    if case == "pre_cancel" {
                        assert_eq!(observed, Some(77));
                    }
                }
                sink.finalize_dispatch_report(&mut report, settlement)
                    .unwrap();
                aiperf_core::request_execution::measure::freeze_request_report(
                    &observer,
                    &mut report,
                    settlement,
                )
                .unwrap();
                let ready = aiperf_core::request_execution::measure::complete_request_report(
                    &observer,
                    &mut report,
                )
                .await
                .unwrap();
                assert_eq!(ready.settlement, settlement);
                assert_eq!(ready.exchange.is_some(), raw);
                if let Some(exchange) = ready.exchange {
                    assert_eq!(exchange.record.cancellation_ns, observed);
                }
                let ingest = ready.ingest.unwrap();
                assert_eq!(ingest.cancellation_observed_ns, observed.map(|at| at - 17));
                assert_eq!(ingest.canceled, case != "success");
                assert!(!ingest.errored);
                assert!(observer.snapshot_record(uuid, 0).is_none());
                assert!(observer.finish_with_records().records.is_empty());
            });
        }
    }
}

#[tokio::test]
async fn grpc_projection_cancellation_survives_measured_record_drain() {
    use aiperf_core::model::metrics::MetricsConfig;
    use aiperf_core::request_execution::dispatch::MeasuredContext;
    use {
        aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata,
        aiperf_results::metrics::observer::NativeMetricsObserver,
    };
    // Arrival at or after every origin keeps the record inside the oracle's
    // perf-ns timestamp domain; an earlier one is an invalid result.
    const ARRIVAL_NS: i64 = 17;
    for origin in [0, 17] {
        for capture_raw in [false, true] {
            for observed in [None, Some(0), Some(17), Some(40)] {
                for terminal in [
                    ReplayTerminalStatus::Canceled,
                    ReplayTerminalStatus::Completed,
                ] {
                    let mut source = record_without_responses();
                    source.end_ns = Some(100);
                    if terminal == ReplayTerminalStatus::Canceled {
                        mark_external_cancellation(&mut source, 100);
                    }
                    source.cancellation_ns = observed;
                    let record = compatibility_record_from_projections(
                        &source,
                        capture_raw,
                        vec![captured_projection(80, br#"{"text":"partial"}"#)],
                    );
                    assert_eq!(record.cancellation_ns, observed);
                    assert_eq!(record.responses.is_empty(), !capture_raw);
                    let clock = Rc::new(aiperf_core::clock::SimClock::new());
                    clock.advance_to(100);
                    let observer =
                        NativeMetricsObserver::new(clock, origin, MetricsConfig::default());
                    let uuid = Uuid::from_u128(3155);
                    let mut report = pending_report(uuid, capture_raw);
                    report.demand.ingest = IngestDemand::Consume;
                    report.demand.response_capture = false;
                    let context = MeasuredContext {
                        credit_phase: CreditPhase::Profiling,
                        arrival_ns: ARRIVAL_NS - origin,
                        input_length: 0,
                        requested_output_length: 0,
                        metadata: RequestMetricMetadata::default(),
                        report: report.demand,
                        control_policy: OperationControlPolicy {
                            context_overflow_substrings: Arc::from([]),
                            classify_context_overflow:
                                aiperf_workloads::agentx::scenario::is_context_overflow_response,
                        },
                    };
                    aiperf_core::request_execution::measure::begin_measured_request(
                        &observer, uuid, &context,
                    );
                    observer.on_admit(uuid, ARRIVAL_NS - origin, 0);
                    if terminal == ReplayTerminalStatus::Completed {
                        observer.on_token(uuid, 80 - origin);
                    }
                    let error = record.error.clone();
                    report.error_details = error.clone();
                    report.freeze_control(error.as_ref()).unwrap();
                    let outcome = TurnDispatchOutcome {
                        completion_error:
                            aiperf_core::model::exchange::measure::observe::CompletionError::from_record(
                                &record,
                            ),
                        start_ns: ARRIVAL_NS,
                        end_ns: 100,
                        last_content_ns: (terminal == ReplayTerminalStatus::Completed)
                            .then_some(80),
                        terminal,
                        response_text: String::new(),
                        model_response: Default::default(),
                        chat_capture: None,
                        prompt_tokens: None,
                        completion_tokens: None,
                        http: Default::default(),
                    };
                    capture_grpc_report(
                        capture_raw,
                        &mut report,
                        &outcome,
                        Some(Bytes::new()),
                        record,
                    )
                    .unwrap();
                    assert_eq!(
                        report.native_response.as_ref().unwrap().cancellation_ns,
                        observed
                    );
                    let settlement = OperationSettlement {
                        terminal,
                        at_ns: 100 - origin,
                    };
                    aiperf_core::request_execution::measure::freeze_request_report(
                        &observer,
                        &mut report,
                        settlement,
                    )
                    .unwrap();
                    let ready = aiperf_core::request_execution::measure::complete_request_report(
                        &observer,
                        &mut report,
                    )
                    .await
                    .unwrap();
                    assert_eq!(ready.settlement, settlement);
                    assert_eq!(ready.exchange.is_some(), capture_raw);
                    if let Some(exchange) = ready.exchange {
                        assert_eq!(exchange.record.cancellation_ns, observed);
                    }
                    let ingest = ready.ingest.unwrap();
                    assert_eq!(
                        ingest.cancellation_observed_ns,
                        observed.map(|at| at - origin)
                    );
                    assert_eq!(ingest.canceled, terminal == ReplayTerminalStatus::Canceled);
                    assert_eq!(ingest.error_details, error);
                    if terminal == ReplayTerminalStatus::Canceled {
                        assert_eq!(ingest.error_details.as_ref().unwrap().code, Some(499));
                    } else {
                        assert!(ingest.error_details.is_none());
                        assert!(
                            aiperf_core::model::metrics::outcome::Outcome::of_record(&ingest)
                                .is_success()
                        );
                    }
                    assert!(observer.snapshot_record(uuid, 0).is_none());
                    assert!(observer.finish_with_records().records.is_empty());
                }
            }
        }
    }
}

#[test]
fn compatibility_record_skips_captured_projections_when_raw_off() {
    let mut record = record_without_responses();
    record.error = Some(GrpcErrorDetails {
        kind: GrpcErrorKind::Rpc,
        code: 503,
        message: "failed https://user:credential@host.test/v1?opaque=private-value".into(),
        grpc_status_code: Some(14),
    });
    record.cleanup_error = Some(ErrorDetails::other(
        "cleanup https://host.test/abort?opaque=private-cleanup",
    ));
    let off = compatibility_record_from_projections(
        &record,
        false,
        vec![captured_projection(1, br#"{"text":"private-body"}"#)],
    );
    assert!(off.responses.is_empty());
    assert_eq!(off.trailing_wire_only_responses, 0);
    assert!(off.inference_responses().unwrap().is_empty());
    assert!(off.request_headers.is_empty());
    assert!(off.response_headers.is_empty());
    assert!(off.trace.is_none());
    let error = off.error.unwrap();
    assert_eq!(error.code, Some(503));
    assert_eq!(error.kind, ErrorKind::Http);
    assert!(!error.message.contains("credential"));
    assert!(!error.message.contains("private-value"));
    assert!(
        !off.cleanup_error
            .unwrap()
            .message
            .contains("private-cleanup")
    );
}

#[test]
fn compatibility_record_uses_only_captured_projections_when_raw_on() {
    let record = record_without_responses();
    let on = compatibility_record_from_projections(
        &record,
        true,
        vec![
            captured_projection(3, br#"{"text":"first"}"#),
            captured_projection(7, br#"{"text":"second"}"#),
        ],
    );
    assert_eq!(
        on.responses.len(),
        2,
        "raw-on compatibility record retains endpoint-owned projections"
    );
    assert_eq!(on.trailing_wire_only_responses, 0);
    assert_eq!(on.inference_responses().unwrap().len(), 2);
    assert_eq!(on.start_ns, record.start_ns);
    assert_eq!(on.end_ns, record.end_ns);
    assert_eq!(on.status, record.status);
    assert_eq!(on.responses[0].perf_ns(), 3);
    assert_eq!(on.responses[1].perf_ns(), 7);
}

#[test]
fn riva_tts_audio_is_meaningful_without_becoming_model_text() {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &EndpointId::new("riva_tts").unwrap(),
            RawEndpointConfig {
                urls: vec!["grpc://127.0.0.1:50051".to_string()],
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let response = ServerResponse::from_json(1, serde_json::json!({"audio": "AQI="}));
    assert!(meaningful_response(endpoint.as_ref(), &response));

    let parsed = endpoint.parse_response(&response).unwrap().unwrap();
    let data = parsed.data.as_ref().unwrap();
    let mut metadata = ModelResponseMetadata::default();
    assert_eq!(absorb_response_data(data, &mut metadata).as_ref(), "");
    assert_eq!(metadata.content, None);

    let empty = ServerResponse::from_json(2, serde_json::json!({"audio": ""}));
    assert!(!meaningful_response(endpoint.as_ref(), &empty));
}

#[test]
fn decoded_semantic_frame_uses_wire_timestamp() {
    struct TimestampIgnoringSequence;

    impl aiperf_core::endpoints::GrpcResponseSequence for TimestampIgnoringSequence {
        fn decode(
            &mut self,
            _frame: &aiperf_core::grpc_protocols::GrpcResponseFrame,
        ) -> aiperf_core::endpoints::models::EndpointResult<aiperf_core::endpoints::GrpcFrameDecode>
        {
            Ok(aiperf_core::endpoints::GrpcFrameDecode {
                projection: None,
                outcome: aiperf_core::endpoints::GrpcFrameOutcome::Semantic(Box::new(
                    aiperf_core::model::exchange::endpoint_models::ParsedResponse {
                        perf_ns: 0,
                        data: Some(ResponseData::Text {
                            text: "hello".to_string(),
                        }),
                        ..Default::default()
                    },
                )),
            })
        }

        fn finish(
            self: Box<Self>,
            _end: aiperf_core::grpc_protocols::GrpcTransportEnd,
        ) -> aiperf_core::endpoints::models::EndpointResult<
            aiperf_core::endpoints::GrpcSequenceCommit,
        > {
            Ok(aiperf_core::endpoints::GrpcSequenceCommit::default())
        }
    }

    let mut sequence = TimestampIgnoringSequence;
    let frame = aiperf_core::grpc_protocols::GrpcResponseFrame::new(
        42,
        Bytes::from_static(b"provider response"),
    );
    let decoded = decode_grpc_frame(&mut sequence, &frame).expect("frame decodes");
    let aiperf_core::endpoints::GrpcFrameOutcome::Semantic(response) = decoded.outcome else {
        panic!("expected semantic response");
    };
    assert_eq!(response.perf_ns, 42, "wire receive time is authoritative");
}

#[test]
fn grpc_decode_kind_maps_to_decode_not_other() {
    let mut record = GrpcRequestRecord::started(
        1,
        &aiperf_core::grpc_protocols::GrpcApplicationRequest::new(
            &aiperf_core::grpc_protocols::GrpcMethodDescriptor::new(
                "/test.Runtime/Infer",
                aiperf_core::grpc_protocols::GrpcMethodCardinality::Unary,
            ),
            [Bytes::from_static(b"request")],
        )
        .expect("fixture application request"),
    );
    record.end_ns = Some(2);
    record.status = Some(500);
    record.error = Some(GrpcErrorDetails {
        kind: GrpcErrorKind::Decode,
        message: "protobuf decode failed".to_string(),
        code: 500,
        grpc_status_code: None,
    });
    let compat = compatibility_http_record(&record);
    let err = compat.error.expect("expected error details on record");
    assert_eq!(
        err.kind,
        aiperf_core::model::exchange::measure::ErrorKind::Decode,
        "GrpcErrorKind::Decode must map to ErrorKind::Decode, not ErrorKind::Other"
    );
}

#[test]
fn grpc_connect_kind_maps_to_connect_without_reclassifying_other_failures() {
    for (kind, expected) in [
        (GrpcErrorKind::Connect, ErrorKind::Connect),
        (GrpcErrorKind::Other, ErrorKind::Other),
        (GrpcErrorKind::Rpc, ErrorKind::Http),
        (GrpcErrorKind::Stream, ErrorKind::Http),
    ] {
        let error = compatibility_grpc_error(&GrpcErrorDetails {
            kind,
            message: "unavailable".to_string(),
            code: 503,
            grpc_status_code: None,
        });
        assert_eq!(error.kind, expected);
        assert_eq!(error.code, Some(503));
    }
}

#[test]
fn grpc_proxy_refusals_are_not_connect_and_preserve_http_protocol_details() {
    for (kind, code, expected_kind, expected_code, expected_type) in [
        (
            GrpcErrorKind::Http,
            407,
            ErrorKind::Http,
            Some(407),
            "HttpError",
        ),
        (
            GrpcErrorKind::Protocol,
            0,
            ErrorKind::Protocol,
            None,
            "ProtocolError",
        ),
    ] {
        let error = compatibility_grpc_error(&GrpcErrorDetails {
            kind,
            code,
            message: "proxy refused".to_string(),
            grpc_status_code: None,
        });
        assert_eq!(error.kind, expected_kind);
        assert_eq!(error.code, expected_code);
        assert_eq!(error.kind.report_type_name(), expected_type);
        assert_eq!(error.message, "proxy refused");
    }
}

#[test]
fn grpc_send_timeout_keeps_its_own_kind_and_zero_code() {
    let send = compatibility_grpc_error(&GrpcErrorDetails {
        kind: GrpcErrorKind::RequestSendTimeout,
        message: "timed out waiting for gRPC channel to be ready".to_string(),
        code: 0,
        grpc_status_code: None,
    });
    assert_eq!(send.kind, ErrorKind::SendTimeout);
    assert_eq!(send.kind.report_type_name(), "RequestSendTimeout");
    assert_eq!(send.code, Some(0));

    let total = compatibility_grpc_error(&GrpcErrorDetails {
        kind: GrpcErrorKind::RequestTimeout,
        message: "gRPC request exceeded its whole-request timeout".to_string(),
        code: 504,
        grpc_status_code: None,
    });
    assert_eq!(total.kind, ErrorKind::Timeout);
    assert_eq!(total.code, Some(504));
}

#[test]
fn sglang_worker_continuation_uses_sink_commit() {
    use aiperf_core::model::exchange::credit::CreditIdentity;
    use aiperf_core::rng::RngRoot;
    use aiperf_workloads::dataset::loaders::LoaderRegistry;
    use {aiperf_workloads::dataset::DatasetSource, aiperf_workloads::dataset::LoadConfig};
    use {
        aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
        aiperf_workloads::multiturn::PreparedEndpointTableResolver,
        aiperf_workloads::multiturn::WorkerMaterializationRecipe,
        aiperf_workloads::multiturn::prepare_resident_dataset,
    };

    for endpoint_name in [
        "sglang_runtime_v1_generate",
        "sglang_runtime_v1_text_generate",
    ] {
        for mode in ["cumulative", "incremental"] {
            for capture_raw in [false, true] {
                for case in ["success", "empty", "failure"] {
                    // Dataset preparation and pooled reply accounting need a
                    // real executor, not the bare simulated-event pump.
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .unwrap();
                    let local = tokio::task::LocalSet::new();
                    let clock = crate::kernel::event_clock::EventClock::new();
                    runtime.block_on(local.run_until(async move {
                            let url = "grpc://duplex.invalid:50051".to_owned();
                            let endpoint_id = EndpointId::new(endpoint_name).unwrap();
                            let endpoint = EndpointRegistry::builtin()
                                .unwrap()
                                .prepare(
                                    &endpoint_id,
                                    RawEndpointConfig {
                                        urls: vec![url.clone()],
                                        streaming: true,
                                        extra: serde_json::json!({"stream_output_mode":mode})
                                            .as_object()
                                            .cloned(),
                                        ..Default::default()
                                    },
                                )
                                .unwrap();
                            let mut table = PreparedEndpointTable::new();
                            let key = table.push(endpoint).unwrap();
                            let table = Rc::new(table);
                            let resolver = Rc::new(
                                PreparedEndpointTableResolver::single(
                                    table.clone(),
                                    PreparedEndpointReference { key, endpoint_id },
                                )
                                .unwrap(),
                            );
                            let token_native = endpoint_name == "sglang_runtime_v1_generate";
                            let turns = if token_native {
                                serde_json::json!([{"raw_token_ids":[101,102],"output_length":4},{"raw_token_ids":[103],"output_length":4}])
                            } else {
                                serde_json::json!([{"text":"question one","output_length":4},{"text":"question two","output_length":4}])
                            };
                            let tokenizer =
                                Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin());
                            let mut compose = aiperf_workloads::dataset::loaders::compose::ComposeConfig::new(
                                "model",
                                RngRoot::new(Some(1)),
                            );
                            compose.default_context_mode = aiperf_workloads::dataset::model::ConversationContextMode::DeltasWithoutResponses;
                            if !token_native {
                                compose.verbatim_system_prompt = Some("system".into());
                                compose.user_context_prompts = vec!["context".into()];
                            }
                            let dataset = LoaderRegistry::with_core_formats().unwrap().build_dataset(
                                Some("multi_turn"),
                                &LoadConfig::new(DatasetSource::Inline(serde_json::json!([{"session_id":"native-session","turns":turns}]))),
                                &compose, tokenizer.as_ref(),
                            ).await.unwrap();
                            let resident = prepare_resident_dataset(
                                dataset,
                                resolver.as_ref(),
                                "model",
                                &DEFAULT_RESIDENT_DATASET_LOWERER,
                            )
                            .unwrap();
                            let worker = WorkerMaterializationRecipe::from_resident_view(
                                aiperf_workloads::dataset::ResidentDatasetView::full(resident),
                                "model",
                                Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
                                tokenizer,
                                4,
                            )
                            .build(resolver);
                            let mut identity = CreditIdentity {
                                conversation_id: "native-session".into(),
                                x_correlation_id: "native-correlation".into(),
                                turn_index: 0,
                                num_turns: 2,
                                cache_bust: None,
                            };
                            let capture = if capture_raw {
                                RawCapturePolicy::Enabled
                            } else {
                                RawCapturePolicy::Disabled
                            };
                            let request_id = Uuid::from_u128(0x5a1a_1000);
                            let (first, operation) = worker
                                .materialize_grpc(
                                    &identity,
                                    request_id,
                                    capture,
                                    CreditPhase::Profiling,
                                )
                                .unwrap();
                            if !token_native {
                                let request = TextGenerateRequest::decode(
                                    operation.request().messages()[0].clone(),
                                )
                                .unwrap();
                                assert_eq!(request.text, "system\ncontext\nquestion one");
                            }
                            let sink = GrpcTransportSink::new(
                                clock,
                                0,
                                std::slice::from_ref(&url),
                                "model",
                                GrpcTransportSinkConfig {
                                    capture_raw,
                                    ..Default::default()
                                },
                            )
                            .unwrap()
                            .with_prepared_endpoints(table)
                            .unwrap();
                            let sink = if token_native {
                                let script = match case {
                                    "empty" => vec![SglangScriptItem::Frame {
                                        output_ids: vec![],
                                        finished: true,
                                    }],
                                    "failure" => vec![
                                        SglangScriptItem::Frame {
                                            output_ids: vec![201],
                                            finished: false,
                                        },
                                        SglangScriptItem::StreamError,
                                    ],
                                    _ => vec![
                                        SglangScriptItem::Frame {
                                            output_ids: vec![201],
                                            finished: false,
                                        },
                                        SglangScriptItem::Frame {
                                            output_ids: if mode == "cumulative" {
                                                vec![201, 202]
                                            } else {
                                                vec![202]
                                            },
                                            finished: true,
                                        },
                                    ],
                                };
                                sink.with_channel_connector(Rc::new(DuplexChannelConnector {
                                    service: ScriptedSglangServer { script },
                                }))
                            } else {
                                let script = match case {
                                    "empty" => vec![SglangTextScriptItem::Frame {
                                        text: String::new(),
                                        finished: true,
                                    }],
                                    "failure" => vec![
                                        SglangTextScriptItem::Frame {
                                            text: "partial".into(),
                                            finished: false,
                                        },
                                        SglangTextScriptItem::StreamError,
                                    ],
                                    _ => vec![
                                        SglangTextScriptItem::Frame {
                                            text: "assistant ".into(),
                                            finished: false,
                                        },
                                        SglangTextScriptItem::Frame {
                                            text: if mode == "cumulative" {
                                                "assistant answer"
                                            } else {
                                                "answer"
                                            }
                                            .into(),
                                            finished: true,
                                        },
                                    ],
                                };
                                sink.with_channel_connector(Rc::new(DuplexChannelConnector {
                                    service: ScriptedSglangTextServer { script, expected_text: "system\ncontext\nquestion one" },
                                }))
                            };
                            let mut result = sink
                                .dispatch_reported(
                                    PreparedGrpcDispatch::new(
                                        PreparedTurn::from_turn(first, "model"),
                                        operation,
                                    ),
                                    &NoopObserver,
                                    &|_| {},
                                )
                                .await
                                .unwrap();
                            if case == "failure" {
                                assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
                                assert!(result.grpc_commit.is_none());
                                assert!(result.outcome.model_response.error_message.as_deref().is_some_and(|message| message.contains("scripted SGLang")), "scripted stream failure must be reached: {result:?}");
                                worker.discard_session(&identity, request_id);
                                return;
                            }
                            assert_eq!(
                                result.outcome.terminal,
                                ReplayTerminalStatus::Completed,
                                "{endpoint_name}/{mode}/raw={capture_raw}/{case}: {result:?}"
                            );
                            assert_eq!(
                                result
                                    .grpc_commit
                                    .as_ref()
                                    .unwrap()
                                    .assistant_turn
                                    .is_none(),
                                case == "empty"
                            );
                            worker
                                .record_completed_response(
                                    &identity,
                                    request_id,
                                    result.outcome.to_turn_response(),
                                    result.grpc_commit.take(),
                                )
                                .await
                                .unwrap();
                            identity.turn_index = 1;
                            let (_, operation) = worker
                                .materialize_grpc(
                                    &identity,
                                    Uuid::from_u128(0x5a1a_1001),
                                    capture,
                                    CreditPhase::Profiling,
                                )
                                .unwrap();
                            let wire = operation.request().messages()[0].clone();
                            if token_native {
                                let request =
                                    aiperf_core::grpc_protocols::sglang::GenerateRequest::decode(wire)
                                        .unwrap();
                                assert_eq!(
                                    request.input_ids,
                                    if case == "empty" {
                                        vec![101, 102, 103]
                                    } else {
                                        vec![101, 102, 201, 202, 103]
                                    }
                                );
                            } else {
                                let request = TextGenerateRequest::decode(wire).unwrap();
                                assert_eq!(
                                    request.text,
                                    if case == "empty" {
                                        "system\ncontext\nquestion one\nquestion two"
                                    } else {
                                        "system\ncontext\nquestion one\nassistant answer\nquestion two"
                                    }
                                );
                            }
                        }));
                }
            }
        }
    }
}

#[test]
fn sglang_text_worker_continuation_splices_partial_reply_after_failed_stream() {
    use aiperf_core::model::exchange::credit::CreditIdentity;
    use aiperf_core::rng::RngRoot;
    use aiperf_workloads::dataset::loaders::LoaderRegistry;
    use {aiperf_workloads::dataset::DatasetSource, aiperf_workloads::dataset::LoadConfig};
    use {
        aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
        aiperf_workloads::multiturn::PreparedEndpointTableResolver,
        aiperf_workloads::multiturn::WorkerMaterializationRecipe,
        aiperf_workloads::multiturn::prepare_resident_dataset,
    };

    // A stream that produced text and then failed must still splice that text:
    // the oracle stores the built assistant turn for every terminal
    // (`62510dc2b:src/aiperf/workers/worker.py`: `if assistant_turn is not None:
    // session.store_response(assistant_turn)` has no error gate). An in-band
    // abort and a stream that ends without its finished frame are the two real
    // producer shapes that yield no commit.
    for (case, script) in [
        (
            "abort",
            vec![
                SglangTextScriptItem::Frame {
                    text: "partial".into(),
                    finished: false,
                },
                SglangTextScriptItem::StreamError,
            ],
        ),
        (
            "missing_finish",
            vec![SglangTextScriptItem::Frame {
                text: "partial".into(),
                finished: false,
            }],
        ),
    ] {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let local = tokio::task::LocalSet::new();
        let clock = crate::kernel::event_clock::EventClock::new();
        runtime.block_on(local.run_until(async move {
            let url = "grpc://duplex.invalid:50051".to_owned();
            let endpoint_id = EndpointId::new("sglang_runtime_v1_text_generate").unwrap();
            let endpoint = EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &endpoint_id,
                    RawEndpointConfig {
                        urls: vec![url.clone()],
                        streaming: true,
                        extra: serde_json::json!({"stream_output_mode": "incremental"})
                            .as_object()
                            .cloned(),
                        ..Default::default()
                    },
                )
                .unwrap();
            let mut table = PreparedEndpointTable::new();
            let key = table.push(endpoint).unwrap();
            let table = Rc::new(table);
            let resolver = Rc::new(
                PreparedEndpointTableResolver::single(
                    table.clone(),
                    PreparedEndpointReference { key, endpoint_id },
                )
                .unwrap(),
            );
            let tokenizer = Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin());
            let mut compose = aiperf_workloads::dataset::loaders::compose::ComposeConfig::new(
                "model",
                RngRoot::new(Some(1)),
            );
            compose.default_context_mode =
                aiperf_workloads::dataset::model::ConversationContextMode::DeltasWithoutResponses;
            compose.verbatim_system_prompt = Some("system".into());
            compose.user_context_prompts = vec!["context".into()];
            let dataset = LoaderRegistry::with_core_formats()
                .unwrap()
                .build_dataset(
                    Some("multi_turn"),
                    &LoadConfig::new(DatasetSource::Inline(serde_json::json!([{
                        "session_id": "native-session",
                        "turns": [
                            {"text": "question one", "output_length": 4},
                            {"text": "question two", "output_length": 4},
                        ],
                    }]))),
                    &compose,
                    tokenizer.as_ref(),
                )
                .await
                .unwrap();
            let resident = prepare_resident_dataset(
                dataset,
                resolver.as_ref(),
                "model",
                &DEFAULT_RESIDENT_DATASET_LOWERER,
            )
            .unwrap();
            let worker = WorkerMaterializationRecipe::from_resident_view(
                aiperf_workloads::dataset::ResidentDatasetView::full(resident),
                "model",
                Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
                tokenizer,
                4,
            )
            .build(resolver);
            let mut identity = CreditIdentity {
                conversation_id: "native-session".into(),
                x_correlation_id: "native-correlation".into(),
                turn_index: 0,
                num_turns: 2,
                cache_bust: None,
            };
            let request_id = Uuid::from_u128(0x5a1a_2000);
            let (first, operation) = worker
                .materialize_grpc(
                    &identity,
                    request_id,
                    RawCapturePolicy::Disabled,
                    CreditPhase::Profiling,
                )
                .unwrap();
            let sink = GrpcTransportSink::new(
                clock,
                0,
                std::slice::from_ref(&url),
                "model",
                GrpcTransportSinkConfig::default(),
            )
            .unwrap()
            .with_prepared_endpoints(table)
            .unwrap()
            .with_channel_connector(Rc::new(DuplexChannelConnector {
                service: ScriptedSglangTextServer {
                    script,
                    expected_text: "system\ncontext\nquestion one",
                },
            }));
            let mut result = sink
                .dispatch_reported(
                    PreparedGrpcDispatch::new(PreparedTurn::from_turn(first, "model"), operation),
                    &NoopObserver,
                    &|_| {},
                )
                .await
                .unwrap();
            assert_eq!(
                result.outcome.terminal,
                ReplayTerminalStatus::Failed,
                "{case}: {result:?}"
            );
            assert!(result.grpc_commit.is_none(), "{case}");
            // Partial replay is preserved; reported metrics stay gated.
            assert_eq!(result.outcome.response_text, "partial", "{case}");
            assert_eq!(result.outcome.completion_tokens, None, "{case}");
            assert_eq!(result.outcome.prompt_tokens, None, "{case}");
            // The real producer path: the sink outcome becomes the continuation
            // input, exactly as the routed worker does.
            worker
                .record_completed_response(
                    &identity,
                    request_id,
                    result.outcome.to_turn_response(),
                    result.grpc_commit.take(),
                )
                .await
                .unwrap();
            identity.turn_index = 1;
            let (_, operation) = worker
                .materialize_grpc(
                    &identity,
                    Uuid::from_u128(0x5a1a_2001),
                    RawCapturePolicy::Disabled,
                    CreditPhase::Profiling,
                )
                .unwrap();
            let request =
                TextGenerateRequest::decode(operation.request().messages()[0].clone()).unwrap();
            assert_eq!(
                request.text, "system\ncontext\nquestion one\npartial\nquestion two",
                "{case}: the partial reply the failed stream produced must reach the next prompt"
            );
        }));
    }
}

#[test]
fn vllm_worker_continuation_splices_partial_reply_after_failed_stream() {
    use aiperf_core::model::exchange::credit::CreditIdentity;
    use aiperf_core::rng::RngRoot;
    use aiperf_workloads::dataset::loaders::LoaderRegistry;
    use {aiperf_workloads::dataset::DatasetSource, aiperf_workloads::dataset::LoadConfig};
    use {
        aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
        aiperf_workloads::multiturn::PreparedEndpointTableResolver,
        aiperf_workloads::multiturn::WorkerMaterializationRecipe,
        aiperf_workloads::multiturn::prepare_resident_dataset,
    };

    // The native vLLM sequence rejects both an `Aborted` finish and a stream
    // that ends without any finish info (the native vLLM gRPC generate
    // endpoint), so neither commits an assistant turn. The text
    // and token IDs the frames already produced must still reach the next
    // prompt, as the oracle's error-free `store_response` does.
    for (case, script) in [
        (
            "aborted",
            vec![
                vllm_prompt_info(3),
                vllm_output(
                    "partial",
                    vec![41],
                    Some(finish_info::FinishReason::Aborted),
                ),
            ],
        ),
        (
            "missing_finish",
            vec![vllm_prompt_info(3), vllm_output("partial", vec![41], None)],
        ),
    ] {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let local = tokio::task::LocalSet::new();
        let clock = crate::kernel::event_clock::EventClock::new();
        runtime.block_on(local.run_until(async move {
            let url = "grpc://duplex.invalid:50051".to_owned();
            let endpoint_id = EndpointId::new("vllm_grpc_generate").unwrap();
            let endpoint = EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &endpoint_id,
                    RawEndpointConfig {
                        urls: vec![url.clone()],
                        streaming: true,
                        ..Default::default()
                    },
                )
                .unwrap();
            let mut table = PreparedEndpointTable::new();
            let key = table.push(endpoint).unwrap();
            let table = Rc::new(table);
            let resolver = Rc::new(
                PreparedEndpointTableResolver::single(
                    table.clone(),
                    PreparedEndpointReference { key, endpoint_id },
                )
                .unwrap(),
            );
            let tokenizer = Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin());
            let mut compose = aiperf_workloads::dataset::loaders::compose::ComposeConfig::new(
                "model",
                RngRoot::new(Some(1)),
            );
            compose.default_context_mode =
                aiperf_workloads::dataset::model::ConversationContextMode::DeltasWithoutResponses;
            let dataset = LoaderRegistry::with_core_formats()
                .unwrap()
                .build_dataset(
                    Some("multi_turn"),
                    &LoadConfig::new(DatasetSource::Inline(serde_json::json!([{
                        "session_id": "native-session",
                        "turns": [
                            {"raw_token_ids": [11, 12], "output_length": 4},
                            {"raw_token_ids": [13], "output_length": 4},
                        ],
                    }]))),
                    &compose,
                    tokenizer.as_ref(),
                )
                .await
                .unwrap();
            let resident = prepare_resident_dataset(
                dataset,
                resolver.as_ref(),
                "model",
                &DEFAULT_RESIDENT_DATASET_LOWERER,
            )
            .unwrap();
            let worker = WorkerMaterializationRecipe::from_resident_view(
                aiperf_workloads::dataset::ResidentDatasetView::full(resident),
                "model",
                Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
                tokenizer,
                4,
            )
            .build(resolver);
            let mut identity = CreditIdentity {
                conversation_id: "native-session".into(),
                x_correlation_id: "native-correlation".into(),
                turn_index: 0,
                num_turns: 2,
                cache_bust: None,
            };
            let request_id = Uuid::from_u128(0x711a_2000);
            let (first, operation) = worker
                .materialize_grpc(
                    &identity,
                    request_id,
                    RawCapturePolicy::Disabled,
                    CreditPhase::Profiling,
                )
                .unwrap();
            // Non-vacuity guard: the partial token is not in the authored
            // prompt, so finding it later proves the failed stream contributed it.
            let first_request = aiperf_core::grpc_protocols::vllm::GenerateRequest::decode(
                operation.request().messages()[0].clone(),
            )
            .unwrap();
            let first_ids = match first_request.prompt {
                Some(aiperf_core::grpc_protocols::vllm::generate_request::Prompt::TokenIds(
                    token_ids,
                )) => token_ids.ids,
                other => panic!("{case}: expected token-id prompt, got {other:?}"),
            };
            assert!(
                !first_ids.contains(&41),
                "{case}: authored prompt must not already contain the partial token"
            );
            let sink = GrpcTransportSink::new(
                clock,
                0,
                std::slice::from_ref(&url),
                "model",
                GrpcTransportSinkConfig::default(),
            )
            .unwrap()
            .with_prepared_endpoints(table)
            .unwrap()
            .with_channel_connector(Rc::new(DuplexChannelConnector {
                service: ScriptedVllmServer {
                    script,
                    abort_script: VllmAbortScript::Complete,
                    generate_request_ids: Arc::new(std::sync::Mutex::new(Vec::new())),
                    abort_request_ids: Arc::new(std::sync::Mutex::new(Vec::new())),
                },
            }));
            let mut result = sink
                .dispatch_reported(
                    PreparedGrpcDispatch::new(PreparedTurn::from_turn(first, "model"), operation),
                    &NoopObserver,
                    &|_| {},
                )
                .await
                .unwrap();
            assert_eq!(
                result.outcome.terminal,
                ReplayTerminalStatus::Failed,
                "{case}: {result:?}"
            );
            assert!(result.grpc_commit.is_none(), "{case}");
            // Partial replay is preserved; reported metrics stay gated.
            assert_eq!(result.outcome.response_text, "partial", "{case}");
            assert_eq!(
                result.outcome.model_response.output_token_ids.as_deref(),
                Some([41].as_slice()),
                "{case}"
            );
            assert_eq!(result.outcome.completion_tokens, None, "{case}");
            worker
                .record_completed_response(
                    &identity,
                    request_id,
                    result.outcome.to_turn_response(),
                    result.grpc_commit.take(),
                )
                .await
                .unwrap();
            identity.turn_index = 1;
            let (_, operation) = worker
                .materialize_grpc(
                    &identity,
                    Uuid::from_u128(0x711a_2001),
                    RawCapturePolicy::Disabled,
                    CreditPhase::Profiling,
                )
                .unwrap();
            let request = aiperf_core::grpc_protocols::vllm::GenerateRequest::decode(
                operation.request().messages()[0].clone(),
            )
            .unwrap();
            let ids = match request.prompt {
                Some(aiperf_core::grpc_protocols::vllm::generate_request::Prompt::TokenIds(
                    token_ids,
                )) => token_ids.ids,
                other => panic!("{case}: expected token-id prompt, got {other:?}"),
            };
            assert!(
                ids.contains(&41),
                "{case}: the partial token the failed stream produced must reach the next prompt: {ids:?}"
            );
        }));
    }
}

#[test]
fn sglang_text_generate_incremental_frames_reduce_to_one_continuation() {
    let result = dispatch_sglang_text_script(
        vec![
            SglangTextScriptItem::Frame {
                text: "hel".into(),
                finished: false,
            },
            SglangTextScriptItem::Frame {
                text: "lo".into(),
                finished: true,
            },
        ],
        "incremental",
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert_eq!(result.outcome.response_text, "hello");
    assert_eq!(result.outcome.completion_tokens, None);
    assert_eq!(
        result.outcome.to_turn_response().client_completion_tokens,
        None,
    );
    assert_eq!(result.response().model_response.client_output_tokens, None);
    assert_eq!(
        result.outcome.model_response.assistant_message,
        Some(serde_json::json!({
            "role": "assistant",
            "content": "hello",
        }))
    );
    assert_eq!(result.outcome.model_response.output_token_ids, None);
}

#[test]
fn sglang_text_generate_cumulative_frames_reduce_only_the_unseen_suffix() {
    let result = dispatch_sglang_text_script(
        vec![
            SglangTextScriptItem::Frame {
                text: "hel".into(),
                finished: false,
            },
            SglangTextScriptItem::Frame {
                text: "hello".into(),
                finished: true,
            },
        ],
        "cumulative",
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert_eq!(result.outcome.response_text, "hello");
    assert_eq!(result.outcome.completion_tokens, None);
    assert_eq!(
        result.outcome.to_turn_response().client_completion_tokens,
        None,
    );
    assert_eq!(result.response().model_response.client_output_tokens, None);
    assert_eq!(
        result.outcome.model_response.assistant_message,
        Some(serde_json::json!({
            "role": "assistant",
            "content": "hello",
        }))
    );
    assert_eq!(result.outcome.model_response.output_token_ids, None);
}

#[test]
fn sglang_text_generate_empty_terminal_completes_without_continuation() {
    let result = dispatch_sglang_text_script(
        vec![SglangTextScriptItem::Frame {
            text: String::new(),
            finished: true,
        }],
        "incremental",
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert!(result.outcome.response_text.is_empty());
    assert_eq!(result.outcome.model_response.assistant_message, None);
}

#[test]
fn sglang_text_generate_invalid_sequences_fail_without_continuation() {
    let cases = [
        (
            "missing terminal",
            "incremental",
            vec![SglangTextScriptItem::Frame {
                text: "hello".into(),
                finished: false,
            }],
        ),
        (
            "duplicate terminal",
            "incremental",
            vec![
                SglangTextScriptItem::Frame {
                    text: "hello".into(),
                    finished: true,
                },
                SglangTextScriptItem::Frame {
                    text: String::new(),
                    finished: true,
                },
            ],
        ),
        (
            "post-terminal frame",
            "incremental",
            vec![
                SglangTextScriptItem::Frame {
                    text: "hello".into(),
                    finished: true,
                },
                SglangTextScriptItem::Frame {
                    text: "unexpected".into(),
                    finished: false,
                },
            ],
        ),
        (
            "divergent cumulative frame",
            "cumulative",
            vec![
                SglangTextScriptItem::Frame {
                    text: "hello".into(),
                    finished: false,
                },
                SglangTextScriptItem::Frame {
                    text: "help".into(),
                    finished: true,
                },
            ],
        ),
    ];

    for (name, mode, script) in cases {
        let result = dispatch_sglang_text_script(script, mode);
        assert_eq!(
            result.outcome.terminal,
            ReplayTerminalStatus::Failed,
            "{name} must fail closed"
        );
        // Terminal validation still fails the turn, but the text the stream
        // already produced is real continuation content (the oracle stores the
        // assistant turn for every terminal).
        assert_eq!(
            result.outcome.response_text, "hello",
            "{name} must retain the produced text for replay"
        );
        assert_eq!(
            result.outcome.model_response.assistant_message, None,
            "{name} must not become a committed continuation"
        );
        assert_eq!(
            result.outcome.model_response.error_kind.as_deref(),
            Some("grpc_invalid_response"),
            "{name} must retain its validation diagnostic"
        );
    }
}

#[test]
fn sglang_terminal_validation_failure_populates_authoritative_error_evidence() {
    let result = dispatch_sglang_text_script_with_raw(
        vec![SglangTextScriptItem::Frame {
            text: "hello".into(),
            finished: false,
        }],
        "incremental",
        None,
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(result.outcome.completion_error, CompletionError::Present);
    let report_error = result
        .report
        .error_details
        .as_ref()
        .expect("terminal validation must populate report error details");
    assert_eq!(report_error.kind, ErrorKind::Decode);
    assert_eq!(report_error.code, Some(502));
    assert!(!report_error.message.is_empty());
    assert_eq!(
        result.outcome.model_response.error_message.as_deref(),
        Some(report_error.message.as_str()),
        "display and authoritative diagnostics must describe the same failure"
    );
    let record_error = result
        .exchange()
        .record
        .error
        .as_ref()
        .expect("terminal validation must populate the compatibility record error");
    assert_eq!(record_error.kind, ErrorKind::Decode);
    assert_eq!(record_error.code, Some(502));
    assert_eq!(record_error.message, report_error.message);
    assert_synthesized_error_has_terminal_timing(&result);
}

#[test]
fn sglang_text_generate_stream_failure_retains_partial_continuation() {
    let result = dispatch_sglang_text_script(
        vec![
            SglangTextScriptItem::Frame {
                text: "hello".into(),
                finished: true,
            },
            SglangTextScriptItem::StreamError,
        ],
        "incremental",
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    // The oracle stores the built assistant turn for every terminal, so the
    // text the failed stream produced is still continuation input.
    assert_eq!(result.outcome.response_text, "hello");
    assert_eq!(result.outcome.model_response.assistant_message, None);
}

#[test]
fn sglang_text_generate_cancellation_retains_partial_continuation() {
    let result = dispatch_sglang_text_script_with_cancel(
        vec![
            SglangTextScriptItem::Frame {
                text: "hello".into(),
                finished: true,
            },
            SglangTextScriptItem::ParkForever,
        ],
        "incremental",
        Some(20_000_000),
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Canceled);
    assert_eq!(result.outcome.response_text, "hello");
    assert_eq!(result.outcome.model_response.assistant_message, None);
}

#[test]
fn sglang_empty_finished_frame_completes_without_assistant_continuation() {
    let result = dispatch_sglang_script(
        vec![SglangScriptItem::Frame {
            output_ids: Vec::new(),
            finished: true,
        }],
        "incremental",
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert_eq!(result.outcome.model_response.assistant_message, None);
}

#[test]
fn sglang_valid_terminal_stream_yields_assistant_continuation() {
    let result = dispatch_sglang_script(
        vec![
            SglangScriptItem::Frame {
                output_ids: vec![10],
                finished: false,
            },
            SglangScriptItem::Frame {
                output_ids: Vec::new(),
                finished: true,
            },
        ],
        "incremental",
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert_eq!(
        result.outcome.model_response.assistant_message,
        Some(serde_json::json!({
            "role": "assistant",
            "raw_token_ids": [10],
        }))
    );
}

#[test]
fn sglang_response_frame_limit_does_not_depend_on_cleanup_control() {
    let result = dispatch_sglang_script_with_options(
        vec![
            SglangScriptItem::Frame {
                output_ids: vec![10],
                finished: false,
            },
            SglangScriptItem::Frame {
                output_ids: vec![11],
                finished: false,
            },
            SglangScriptItem::Frame {
                output_ids: vec![12],
                finished: true,
            },
            SglangScriptItem::StreamError,
        ],
        "incremental",
        None,
        true,
        Some((1, u64::MAX)),
        &|_| {},
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(
        result.exchange().record.responses.len(),
        1,
        "the over-budget frame and all later frames must be refused before projection retention"
    );
    assert_eq!(
        result
            .exchange()
            .record
            .error
            .as_ref()
            .map(|error| error.kind),
        Some(ErrorKind::Decode)
    );
    assert!(
        result
            .outcome
            .model_response
            .error_message
            .as_deref()
            .is_some_and(|message| message.contains("response frame limit"))
    );
    assert!(result.outcome.response_text.is_empty());
    assert_eq!(result.outcome.model_response.assistant_message, None);
    // The frame before the over-budget one was decoded, so its token IDs are
    // real produced content and stay replayable; reported usage stays gated.
    assert_eq!(
        result.outcome.model_response.output_token_ids.as_deref(),
        Some([10].as_slice())
    );
    assert!(result.grpc_commit.is_none());
}

#[test]
fn sglang_response_byte_limit_does_not_depend_on_cleanup_control() {
    let max_response_bytes = GenerateResponse {
        output_ids: vec![10],
        meta_info: std::collections::HashMap::new(),
        finished: false,
        text: None,
    }
    .encoded_len() as u64;
    let result = dispatch_sglang_script_with_options(
        vec![
            SglangScriptItem::Frame {
                output_ids: vec![10],
                finished: false,
            },
            SglangScriptItem::Frame {
                output_ids: vec![11],
                finished: false,
            },
            SglangScriptItem::Frame {
                output_ids: Vec::new(),
                finished: true,
            },
        ],
        "incremental",
        None,
        true,
        Some((usize::MAX, max_response_bytes)),
        &|_| {},
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(
        result.exchange().record.responses.len(),
        1,
        "the frame that crosses the cumulative byte budget must not be retained"
    );
    assert_eq!(
        result
            .exchange()
            .record
            .error
            .as_ref()
            .map(|error| error.kind),
        Some(ErrorKind::Decode)
    );
    assert!(
        result
            .outcome
            .model_response
            .error_message
            .as_deref()
            .is_some_and(|message| message.contains("response byte limit"))
    );
    assert!(result.outcome.response_text.is_empty());
    assert_eq!(result.outcome.model_response.assistant_message, None);
    // The frame before the over-budget one was decoded, so its token IDs are
    // real produced content and stay replayable; reported usage stays gated.
    assert_eq!(
        result.outcome.model_response.output_token_ids.as_deref(),
        Some([10].as_slice())
    );
    assert!(result.grpc_commit.is_none());
}

#[test]
fn sglang_failed_stream_releases_live_prefill_and_retains_partial_tokens() {
    let first_tokens = Rc::new(std::cell::RefCell::new(Vec::new()));
    let observed = first_tokens.clone();
    let result = dispatch_sglang_script_with_options(
        vec![
            SglangScriptItem::Frame {
                output_ids: vec![10],
                finished: false,
            },
            SglangScriptItem::StreamError,
        ],
        "incremental",
        None,
        false,
        None,
        &move |ttft_ns| observed.borrow_mut().push(ttft_ns),
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(
        first_tokens.borrow().len(),
        1,
        "a decoded token frame must release live first-token admission before terminal validation"
    );
    assert!(result.outcome.response_text.is_empty());
    assert_eq!(result.outcome.model_response.assistant_message, None);
    // Only reported metrics are discarded; the produced token IDs remain
    // replayable continuation content.
    assert_eq!(
        result.outcome.model_response.output_token_ids.as_deref(),
        Some([10].as_slice())
    );
}

#[test]
fn sglang_cumulative_frames_reduce_only_unseen_token_ids() {
    let result = dispatch_sglang_script(
        vec![
            SglangScriptItem::Frame {
                output_ids: vec![10],
                finished: false,
            },
            SglangScriptItem::Frame {
                output_ids: vec![10, 11],
                finished: true,
            },
        ],
        "cumulative",
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert_eq!(
        result.outcome.model_response.output_token_ids,
        Some(vec![10, 11])
    );
}

#[test]
fn sglang_invalid_terminal_sequences_fail_without_assistant_continuation() {
    let cases = [
        (
            "missing terminal",
            "incremental",
            vec![SglangScriptItem::Frame {
                output_ids: vec![10],
                finished: false,
            }],
        ),
        (
            "duplicate terminal",
            "incremental",
            vec![
                SglangScriptItem::Frame {
                    output_ids: vec![10],
                    finished: false,
                },
                SglangScriptItem::Frame {
                    output_ids: Vec::new(),
                    finished: true,
                },
                SglangScriptItem::Frame {
                    output_ids: Vec::new(),
                    finished: true,
                },
            ],
        ),
        (
            "post-terminal frame",
            "incremental",
            vec![
                SglangScriptItem::Frame {
                    output_ids: vec![10],
                    finished: false,
                },
                SglangScriptItem::Frame {
                    output_ids: Vec::new(),
                    finished: true,
                },
                SglangScriptItem::Frame {
                    output_ids: vec![11],
                    finished: false,
                },
            ],
        ),
        (
            "divergent cumulative frame",
            "cumulative",
            vec![
                SglangScriptItem::Frame {
                    output_ids: vec![10, 11],
                    finished: false,
                },
                SglangScriptItem::Frame {
                    output_ids: vec![10, 12],
                    finished: true,
                },
            ],
        ),
    ];

    for (name, mode, script) in cases {
        let result = dispatch_sglang_script(script, mode);
        assert_eq!(
            result.outcome.terminal,
            ReplayTerminalStatus::Failed,
            "{name} must fail closed"
        );
        assert_eq!(
            result.outcome.model_response.assistant_message, None,
            "{name} must not become a committed continuation"
        );
        assert!(
            result.outcome.response_text.is_empty(),
            "{name} must be rejected before response reduction"
        );
        // Frames decoded before the invalid one produced real token IDs; they
        // stay replayable for a token-native continuation.
        let expected_ids: &[u32] = match name {
            "divergent cumulative frame" => &[10, 11],
            _ => &[10],
        };
        assert_eq!(
            result.outcome.model_response.output_token_ids.as_deref(),
            Some(expected_ids),
            "{name} must retain produced token IDs for replay"
        );
        assert_eq!(
            result.outcome.model_response.error_kind.as_deref(),
            Some("grpc_invalid_response"),
            "{name} must retain its terminal-validation diagnostic"
        );
    }
}

#[test]
fn sglang_failed_stream_retains_produced_tokens_for_continuation() {
    let result = dispatch_sglang_script(
        vec![
            SglangScriptItem::Frame {
                output_ids: vec![10],
                finished: false,
            },
            SglangScriptItem::Frame {
                output_ids: Vec::new(),
                finished: true,
            },
            SglangScriptItem::StreamError,
        ],
        "incremental",
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(result.outcome.model_response.assistant_message, None);
    assert!(result.outcome.response_text.is_empty());
    assert_eq!(
        result.outcome.model_response.output_token_ids.as_deref(),
        Some([10].as_slice())
    );
}

#[test]
fn sglang_canceled_stream_retains_produced_tokens_for_continuation() {
    let result = dispatch_sglang_script_with_cancel(
        vec![
            SglangScriptItem::Frame {
                output_ids: vec![10],
                finished: false,
            },
            SglangScriptItem::Frame {
                output_ids: Vec::new(),
                finished: true,
            },
            SglangScriptItem::ParkForever,
        ],
        "incremental",
        Some(20_000_000),
    );

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Canceled);
    assert_eq!(result.outcome.model_response.assistant_message, None);
    assert!(result.outcome.response_text.is_empty());
    assert_eq!(
        result.outcome.model_response.output_token_ids.as_deref(),
        Some([10].as_slice())
    );
}

fn normalize_raw_artifact_timestamps(row: &mut Value) {
    const NORMALIZED: &str = "<timestamp>";
    let metadata = row["metadata"]
        .as_object_mut()
        .expect("raw artifact metadata must be an object");
    for field in [
        "credit_issued_monotonic_ns",
        "request_start_monotonic_ns",
        "first_token_monotonic_ns",
        "request_end_monotonic_ns",
        "cancellation_time_monotonic_ns",
    ] {
        if metadata.contains_key(field) {
            metadata.insert(field.to_string(), Value::String(NORMALIZED.to_string()));
        }
    }
    row["start_perf_ns"] = Value::String(NORMALIZED.to_string());
    // `get_mut`, not indexing: the raw row omits `response_headers`
    // entirely (the oracle's raw writer suppresses them), and an
    // IndexMut lookup would insert a fabricated null key.
    if let Some(response_headers) = row.get_mut("response_headers")
        && let Some(response_headers) = response_headers.as_object_mut()
        && response_headers.contains_key("date")
    {
        response_headers.insert("date".into(), Value::String(NORMALIZED.to_string()));
    }
    for response in row["responses"]
        .as_array_mut()
        .expect("raw artifact responses must be an array")
    {
        response["perf_ns"] = Value::String(NORMALIZED.to_string());
    }
}

fn raw_artifact_projection(name: &'static str, ordinal: u128, result: TestDispatch) -> Value {
    let terminal = result.outcome.terminal;
    let mut ingest = aiperf_core::model::metrics::RecordIngest::minimal(
        result.outcome.start_ns,
        result.outcome.end_ns,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    ingest.errored = terminal == ReplayTerminalStatus::Failed;
    ingest.canceled = terminal == ReplayTerminalStatus::Canceled;

    let output = aiperf_core::model::metrics::captured::CapturedModelOutput::from_parts(
        &result.outcome.response_text,
        None,
    )
    .with_output_token_ids(result.outcome.model_response.output_token_ids.as_deref());
    let exchange = result.exchange();
    let captured = aiperf_core::model::metrics::captured::CapturedRecord {
        uuid: Uuid::from_u128(ordinal),
        x_correlation_id: format!("sglang-golden-{name}"),
        output,
        raw: Some(
            aiperf_core::model::metrics::captured::CapturedHttpExchange {
                request_payload: exchange.request_payload.clone(),
                record: exchange.record.clone(),
            },
        ),
        ingest,
    };
    let mut bytes = Vec::new();
    aiperf_results::records::write_raw_record_jsonl_row(
        &mut bytes,
        &captured,
        aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
        &aiperf_results::records::OutputsWallClock::Virtual,
    )
    .expect("serialize canonical raw artifact row");
    let mut row: Value = serde_json::from_slice(&bytes).expect("decode raw artifact row");
    normalize_raw_artifact_timestamps(&mut row);
    serde_json::json!({
        "name": name,
        "terminal": match terminal {
            ReplayTerminalStatus::Completed => "completed",
            ReplayTerminalStatus::Failed => "failed",
            ReplayTerminalStatus::Canceled => "canceled",
            ReplayTerminalStatus::Rejected => "rejected",
        },
        "artifact": row,
    })
}

/// Environment variable that opts the SGLang raw-artifact golden tests into
/// rewriting their checked-in fixtures; any non-empty value enables the
/// rewrite, and `1` is the documented spelling.
const REGEN_GOLDENS_ENV: &str = "AIPERF_REGEN_GOLDENS";

/// `std::env` is process-global; serialize every read or write of
/// [`REGEN_GOLDENS_ENV`] so the env-mutating helper tests below cannot race
/// the golden tests' flag check.
static REGEN_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Checked-in regeneration path for the SGLang raw-artifact golden fixtures.
/// When [`REGEN_GOLDENS_ENV`] is set and non-empty, write
/// `actual` byte-exact over `fixture_path` and return `true`; otherwise
/// write nothing and return `false`.
///
/// The caller must hold [`REGEN_ENV_LOCK`] so the flag read cannot overlap
/// an env-mutating helper test.
fn maybe_regen_golden(fixture_path: &std::path::Path, actual: &[u8]) -> bool {
    let enabled = std::env::var(REGEN_GOLDENS_ENV).is_ok_and(|value| !value.is_empty());
    if !enabled {
        return false;
    }
    std::fs::write(fixture_path, actual).expect("write regenerated golden fixture");
    eprintln!(
        "regenerated golden fixture {} ({} bytes)",
        fixture_path.display(),
        actual.len()
    );
    true
}

/// Assert the projected SGLang raw-artifact cases byte-equal the checked-in
/// golden fixture. `expected` stays a compile-time `include_bytes!` embed —
/// never a runtime read — so a stale test binary can never silently pass
/// against a fixture that drifted after the binary was built.
///
/// `fixture_relpath` is the fixture's path relative to the crate manifest
/// dir; it feeds only the opt-in rewrite side and plays no part in the
/// comparison. Regenerate both fixtures after an intentional serialization
/// change with:
///
/// ```text
/// AIPERF_REGEN_GOLDENS=1 cargo test -p aiperf-engine --lib sglang_
/// ```
///
/// The assert still runs after a rewrite, comparing `actual` against the
/// stale compile-time embed: with no drift the regen run is green and
/// leaves an empty `git diff` on the fixtures, but on real drift that run
/// FAILS while the rewrite lands on disk — the next `cargo test`
/// recompiles against the new fixture (`include_bytes!` tracks the file)
/// and goes green, proving the written bytes equal the projection.
fn assert_raw_artifact_golden(
    rpc: &'static str,
    cases: Vec<Value>,
    fixture_relpath: &str,
    expected: &[u8],
) {
    let projection = serde_json::json!({
        "schema": "aiperf.sglang-runtime-v1.raw-artifact-golden.v1",
        "rpc": rpc,
        "cases": cases,
    });
    let mut actual = serde_json::to_vec_pretty(&projection)
        .expect("serialize canonical SGLang raw artifact projection");
    actual.push(b'\n');
    {
        let _guard = REGEN_ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        maybe_regen_golden(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture_relpath),
            &actual,
        );
    }
    assert_eq!(
        actual,
        expected,
        "{rpc} raw artifact projection drifted; regenerate the fixture with \
             `{REGEN_GOLDENS_ENV}=1 cargo test -p aiperf-engine --lib sglang_`:\n{}",
        String::from_utf8_lossy(&actual)
    );
}

#[test]
fn sglang_generate_raw_artifacts_match_checked_in_golden() {
    let cases = vec![
        raw_artifact_projection(
            "completed",
            1,
            dispatch_sglang_script_with_raw(
                vec![
                    SglangScriptItem::Frame {
                        output_ids: vec![10],
                        finished: false,
                    },
                    SglangScriptItem::Frame {
                        output_ids: Vec::new(),
                        finished: true,
                    },
                ],
                "incremental",
                None,
            ),
        ),
        raw_artifact_projection(
            "empty-terminal",
            2,
            dispatch_sglang_script_with_raw(
                vec![SglangScriptItem::Frame {
                    output_ids: Vec::new(),
                    finished: true,
                }],
                "incremental",
                None,
            ),
        ),
        raw_artifact_projection(
            "failed",
            3,
            dispatch_sglang_script_with_raw(
                vec![
                    SglangScriptItem::Frame {
                        output_ids: vec![10],
                        finished: false,
                    },
                    SglangScriptItem::StreamError,
                ],
                "incremental",
                None,
            ),
        ),
        raw_artifact_projection(
            "canceled",
            4,
            dispatch_sglang_script_with_raw(
                vec![
                    SglangScriptItem::Frame {
                        output_ids: vec![10],
                        finished: false,
                    },
                    SglangScriptItem::ParkForever,
                ],
                "incremental",
                Some(20_000_000),
            ),
        ),
    ];
    // The fixture path appears twice: `include_bytes!` requires a
    // literal/`concat!` expression, so the regen write target is passed as
    // a separate plain relpath.
    assert_raw_artifact_golden(
        "Generate",
        cases,
        "tests/transports/fixtures/sglang/generate-raw-artifacts.json",
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/transports/fixtures/sglang/generate-raw-artifacts.json"
        )),
    );
}

#[test]
fn sglang_text_generate_raw_artifacts_match_checked_in_golden() {
    let cases = vec![
        raw_artifact_projection(
            "completed",
            11,
            dispatch_sglang_text_script_with_raw(
                vec![
                    SglangTextScriptItem::Frame {
                        text: "hello".into(),
                        finished: false,
                    },
                    SglangTextScriptItem::Frame {
                        text: String::new(),
                        finished: true,
                    },
                ],
                "incremental",
                None,
            ),
        ),
        raw_artifact_projection(
            "empty-terminal",
            12,
            dispatch_sglang_text_script_with_raw(
                vec![SglangTextScriptItem::Frame {
                    text: String::new(),
                    finished: true,
                }],
                "incremental",
                None,
            ),
        ),
        raw_artifact_projection(
            "failed",
            13,
            dispatch_sglang_text_script_with_raw(
                vec![
                    SglangTextScriptItem::Frame {
                        text: "hello".into(),
                        finished: false,
                    },
                    SglangTextScriptItem::StreamError,
                ],
                "incremental",
                None,
            ),
        ),
        raw_artifact_projection(
            "canceled",
            14,
            dispatch_sglang_text_script_with_raw(
                vec![
                    SglangTextScriptItem::Frame {
                        text: "hello".into(),
                        finished: false,
                    },
                    SglangTextScriptItem::ParkForever,
                ],
                "incremental",
                Some(20_000_000),
            ),
        ),
    ];
    assert_raw_artifact_golden(
        "TextGenerate",
        cases,
        "tests/transports/fixtures/sglang/text-generate-raw-artifacts.json",
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/transports/fixtures/sglang/text-generate-raw-artifacts.json"
        )),
    );
}

/// RAII guard holding [`REGEN_ENV_LOCK`] plus the prior value of
/// [`REGEN_GOLDENS_ENV`]: the flag is restored on drop, panic included, so
/// a failing helper test can never leak `AIPERF_REGEN_GOLDENS` into the
/// golden tests (which would then rewrite checked-in fixtures mid-run).
/// Mirrors `EnvVarRestore` in `crate::capture::execute::mlflow_stream`'s tests.
struct RegenEnvRestore {
    previous: Option<std::ffi::OsString>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl RegenEnvRestore {
    fn set(value: Option<&str>) -> Self {
        let lock = REGEN_ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let previous = std::env::var_os(REGEN_GOLDENS_ENV);
        // SAFETY: the lock is held for the whole mutation window; every
        // other reader or writer of REGEN_GOLDENS_ENV (the golden assert
        // path, the sibling env-mutating tests) serializes on it.
        unsafe {
            match value {
                Some(value) => std::env::set_var(REGEN_GOLDENS_ENV, value),
                None => std::env::remove_var(REGEN_GOLDENS_ENV),
            }
        }
        Self {
            previous,
            _lock: lock,
        }
    }
}

impl Drop for RegenEnvRestore {
    fn drop(&mut self) {
        // SAFETY: `_lock` is still held (field drop follows this impl), so
        // the restoration stays inside the serialized window.
        unsafe {
            match self.previous.take() {
                Some(previous) => std::env::set_var(REGEN_GOLDENS_ENV, previous),
                None => std::env::remove_var(REGEN_GOLDENS_ENV),
            }
        }
    }
}

/// Run `f` with [`REGEN_GOLDENS_ENV`] set to `value` (`None` = unset),
/// restoring its prior value afterward even if `f` panics.
fn with_regen_env<T>(value: Option<&str>, f: impl FnOnce() -> T) -> T {
    let _restore = RegenEnvRestore::set(value);
    f()
}

#[test]
fn maybe_regen_golden_writes_nothing_when_flag_unset() {
    with_regen_env(None, || {
        let dir = tempfile::tempdir().expect("create tempdir");
        let fixture = dir.path().join("golden.json");
        assert!(!maybe_regen_golden(&fixture, b"actual\n"));
        assert!(!fixture.exists());
    });
}

#[test]
fn maybe_regen_golden_writes_nothing_when_flag_empty() {
    with_regen_env(Some(""), || {
        let dir = tempfile::tempdir().expect("create tempdir");
        let fixture = dir.path().join("golden.json");
        assert!(!maybe_regen_golden(&fixture, b"actual\n"));
        assert!(!fixture.exists());
    });
}

#[test]
fn maybe_regen_golden_writes_actual_byte_exact_when_flag_set() {
    with_regen_env(Some("1"), || {
        let dir = tempfile::tempdir().expect("create tempdir");
        let fixture = dir.path().join("golden.json");
        let actual: &[u8] = b"{\n  \"pretty\": true\n}\n";
        assert!(maybe_regen_golden(&fixture, actual));
        assert_eq!(
            std::fs::read(&fixture).expect("read regenerated fixture"),
            actual
        );
    });
}

/// `dispatch_collect` sets `last_content_ns` to the timestamp of the last
/// content-bearing gRPC streaming chunk, and that timestamp lies inside the
/// dispatch rather than being an arbitrary non-`None` value.
///
/// Runs entirely on virtual time: the channel is built over
/// `tokio::io::duplex` through the `ChannelConnector` seam, and the whole
/// tonic client path is dispatched onto the driver's `LocalSet` via
/// `Endpoint::executor`. Nothing here touches the OS IO reactor, which the
/// virtual driver never ticks.
#[test]
fn dispatch_collect_sets_last_content_ns_for_grpc_streaming() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    drive_sim_body(sim_clock.clone(), async {
        let url = "grpc://duplex.invalid:50051".to_string();

        let endpoint_id = EndpointId::new("kserve_v2_infer").unwrap();
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &endpoint_id,
                RawEndpointConfig {
                    urls: vec![url.clone()],
                    streaming: true,
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut table = PreparedEndpointTable::new();
        let key = table.push(endpoint).unwrap();
        let table = Rc::new(table);

        let clock: Rc<dyn aiperf_core::clock::Clock> = sim_clock.clone();
        let started_ns = clock.now_ns();
        let sink = GrpcTransportSink::new(
            clock.clone(),
            0,
            &[url],
            "model",
            GrpcTransportSinkConfig::default(),
        )
        .unwrap()
        .with_channel_connector(Rc::new(DuplexChannelConnector {
            service: TwoChunkKServeServer,
        }))
        .with_prepared_endpoints(table.clone())
        .unwrap();

        let turn = PreparedTurn {
            parent_correlation_id: None,
            is_spawn: false,
            runtime_session_id: "s".to_string(),
            responses_continuation_keys: None,
            request: Request {
                uuid: Uuid::new_v4(),
                input_length: 1,
                max_output_tokens: 4,
                prompt_text: None,
                body: Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
                    Bytes::new(),
                )),
                headers: aiperf_core::model::exchange::headers::HeaderList::new(),
                parameters: aiperf_core::model::exchange::query::QueryParams::new(),
                endpoint_path: None,
                streaming: true,
                x_correlation_id: Some("c".to_string()),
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
            endpoint: aiperf_core::request_execution::dispatch::PreparedEndpointBinding::Prepared(
                PreparedEndpointReference { key, endpoint_id },
            ),
            endpoint_aware: true,
            allows_response_chaining: true,
            data_policy: TurnDataPolicy::ordinary(),
            deferred: None,
        };

        let result = sink
            .dispatch_reported(
                prepared_dispatch(table.as_ref(), key, turn, sink.raw_capture_policy()),
                &NoopObserver,
                &|_| {},
            )
            .await
            .unwrap();

        let last_content_ns = result.outcome.last_content_ns.expect(
            "last_content_ns must be Some for a completed gRPC streaming response with \
             content-bearing chunks",
        );
        // With one virtual clock the timestamp is checkable, not just present:
        // it must fall inside the dispatch window rather than being any
        // arbitrary non-None value.
        assert!(
            (started_ns..=clock.now_ns()).contains(&last_content_ns),
            "last_content_ns must lie within the dispatch: {started_ns} <= {last_content_ns} <= {}",
            clock.now_ns()
        );
    });
}

#[test]
fn kserve_response_frame_limit_does_not_depend_on_cleanup_control() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    let result = drive_sim_body(sim_clock.clone(), async move {
        let url = "grpc://duplex.invalid:50051".to_string();
        let endpoint_id = EndpointId::new("kserve_v2_infer").unwrap();
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &endpoint_id,
                RawEndpointConfig {
                    urls: vec![url.clone()],
                    streaming: true,
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut table = PreparedEndpointTable::new();
        let key = table.push(endpoint).unwrap();
        let table = Rc::new(table);
        let clock: Rc<dyn aiperf_core::clock::Clock> = sim_clock;
        let mut sink = GrpcTransportSink::new(
            clock,
            0,
            std::slice::from_ref(&url),
            "model",
            GrpcTransportSinkConfig {
                capture_raw: true,
                ..GrpcTransportSinkConfig::default()
            },
        )
        .unwrap();
        sink.max_response_frames = 1;
        let sink = sink
            .with_channel_connector(Rc::new(DuplexChannelConnector {
                service: TwoChunkKServeServer,
            }))
            .with_prepared_endpoints(table.clone())
            .unwrap();
        let (turn, operation) = prepared_dispatch(
            table.as_ref(),
            key,
            slow_turn(key, endpoint_id),
            sink.raw_capture_policy(),
        )
        .into_parts();
        assert!(
            operation.cleanup_control().is_none(),
            "KServe fixture must exercise the no-cleanup operation path"
        );

        sink.dispatch_reported(
            PreparedGrpcDispatch::new(turn, operation),
            &NoopObserver,
            &|_| {},
        )
        .await
        .unwrap()
    });

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(
        result.exchange().record.responses.len(),
        1,
        "the second KServe frame must be refused before projection retention"
    );
    assert_eq!(
        result
            .exchange()
            .record
            .error
            .as_ref()
            .map(|error| error.kind),
        Some(ErrorKind::Decode)
    );
    assert!(
        result
            .outcome
            .model_response
            .error_message
            .as_deref()
            .is_some_and(|message| message.contains("response frame limit"))
    );
    assert_eq!(result.outcome.response_text, "alpha");
    assert_eq!(
        result.outcome.model_response.content.as_deref(),
        Some("alpha"),
        "the chunk decoded before the over-budget one is real produced content"
    );
    assert!(result.grpc_commit.is_none());
}

#[test]
fn non_terminal_grpc_streams_retain_provisional_response_for_replay() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    let result = drive_sim_body(sim_clock.clone(), async move {
        let url = "grpc://duplex.invalid:50051".to_string();
        let endpoint_id = EndpointId::new("kserve_v2_infer").unwrap();
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &endpoint_id,
                RawEndpointConfig {
                    urls: vec![url.clone()],
                    streaming: true,
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut table = PreparedEndpointTable::new();
        let key = table.push(endpoint).unwrap();
        let table = Rc::new(table);
        let clock: Rc<dyn aiperf_core::clock::Clock> = sim_clock;
        let sink = GrpcTransportSink::new(
            clock,
            0,
            std::slice::from_ref(&url),
            "model",
            GrpcTransportSinkConfig::default(),
        )
        .unwrap()
        .with_channel_connector(Rc::new(DuplexChannelConnector {
            service: PartialErrorKServeServer,
        }))
        .with_prepared_endpoints(table.clone())
        .unwrap();

        sink.dispatch_reported(
            prepared_dispatch(
                table.as_ref(),
                key,
                slow_turn(key, endpoint_id),
                sink.raw_capture_policy(),
            ),
            &NoopObserver,
            &|_| {},
        )
        .await
        .unwrap()
    });

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(result.outcome.response_text, "alpha");
    assert_eq!(
        result.outcome.model_response.content.as_deref(),
        Some("alpha"),
        "the chunk decoded before the stream failure is real produced content"
    );
}

#[test]
fn kserve_in_band_error_preserves_stream_category_in_error_evidence() {
    let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
    let result = drive_sim_body(sim_clock.clone(), async move {
        let url = "grpc://duplex.invalid:50051".to_string();
        let endpoint_id = EndpointId::new("kserve_v2_infer").unwrap();
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &endpoint_id,
                RawEndpointConfig {
                    urls: vec![url.clone()],
                    streaming: true,
                    ..RawEndpointConfig::default()
                },
            )
            .unwrap();
        let mut table = PreparedEndpointTable::new();
        let key = table.push(endpoint).unwrap();
        let table = Rc::new(table);
        let clock: Rc<dyn aiperf_core::clock::Clock> = sim_clock;
        let sink = GrpcTransportSink::new(
            clock,
            0,
            std::slice::from_ref(&url),
            "model",
            GrpcTransportSinkConfig {
                capture_raw: true,
                ..GrpcTransportSinkConfig::default()
            },
        )
        .unwrap()
        .with_channel_connector(Rc::new(DuplexChannelConnector {
            service: InBandErrorKServeServer,
        }))
        .with_prepared_endpoints(table.clone())
        .unwrap();

        sink.dispatch_reported(
            prepared_dispatch(
                table.as_ref(),
                key,
                slow_turn(key, endpoint_id),
                sink.raw_capture_policy(),
            ),
            &NoopObserver,
            &|_| {},
        )
        .await
        .unwrap()
    });

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(result.outcome.completion_error, CompletionError::Present);
    assert_eq!(
        result.outcome.model_response.error_message.as_deref(),
        Some("server rejected frame")
    );
    let report_error = result
        .report
        .error_details
        .as_ref()
        .expect("in-band provider rejection must populate report error details");
    assert_eq!(report_error.kind, ErrorKind::Http);
    assert_eq!(report_error.code, Some(502));
    assert_eq!(report_error.message, "server rejected frame");
    let record_error = result
        .exchange()
        .record
        .error
        .as_ref()
        .expect("in-band provider rejection must populate the compatibility record");
    assert_eq!(record_error.kind, ErrorKind::Http);
    assert_eq!(record_error.code, Some(502));
    assert_eq!(record_error.message, "server rejected frame");
    assert_synthesized_error_has_terminal_timing(&result);
}
