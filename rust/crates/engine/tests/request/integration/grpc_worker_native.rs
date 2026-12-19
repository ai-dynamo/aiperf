// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native worker gRPC cancellation and retained-history replay.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::endpoints::{
    GrpcFrameDecode, GrpcOperationCleanup, GrpcResponseSequence, GrpcSequenceCommit,
    PreparedGrpcOperation, RawCapturePolicy, models::EndpointResult, vllm_grpc_abort_request,
};
use aiperf_core::grpc_protocols::vllm::{ABORT_METHOD, AbortRequest};
use aiperf_core::grpc_protocols::{
    GrpcApplicationRequest, GrpcMethodCardinality, GrpcMethodDescriptor, GrpcResponseFrame,
    GrpcTransportEnd,
};
use aiperf_core::model::exchange::credit::CreditIdentity;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata;
use aiperf_core::request_execution::dispatch::{
    CreditReportKind, DispatchResult, Dispatcher, MeasuredContext, PendingRequestReport,
    PreparedEndpointBinding, PreparedGrpcDispatch, PreparedTurn, RawRequestExchange, Request,
    RequestExecutor, RequestReportDelivery,
};
use aiperf_engine::request::turn_execution::integration_support::build_native_for_probe as build_native;
use aiperf_workloads::multiturn::CreditMaterializer;
use anyhow::{Result, bail};
use bytes::Bytes;
use prost::Message;
use tokio::sync::mpsc;
use uuid::Uuid;
use {
    aiperf_engine::request::turn_execution::ExecutionSinkBuilder,
    aiperf_engine::request::turn_execution::WorkerSink,
};

#[tokio::test(flavor = "current_thread")]
async fn centralized_cancellable_grpc_materializes_on_worker_and_awaits_abort() {
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        let request_id = Uuid::from_u128(0xca11_ab1e);
        let (events_tx, mut events_rx) = mpsc::unbounded_channel();
        let anchor = aiperf_core::clock::RealClockAnchor::now();
        let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
        let executor = build_native(
            RoutedCancellationBuilder {
                request_id,
                events: events_tx,
            },
            2,
            clock.clone(),
            anchor,
            None,
        )
        .expect("two-worker centralized gRPC executor builds");
        let origin_ns = clock.now_ns();
        executor.set_run_origin(origin_ns).expect("run origin");
        let mut reports = report_channel(executor.as_ref(), origin_ns);

        let cancellation = tokio_util::sync::CancellationToken::new();
        let mut context = co_located_context();
        context.report.raw_exchange = true;
        let mut turn = materialized_turn(request_id);
        turn.deferred_body = true;
        let dispatch = executor.execute_turn_measured_cancellable(
            turn,
            "model",
            context,
            &|_| {},
            cancellation.clone(),
        );
        tokio::pin!(dispatch);

        tokio::select! {
            event = events_rx.recv() => {
                assert_eq!(event, Some(RoutedCancellationEvent::Generate(request_id)));
            }
            result = &mut dispatch => panic!("dispatch terminated before Generate: {result:?}"),
        }
        cancellation.cancel();
        tokio::select! {
            biased;
            event = events_rx.recv() => {
                assert_eq!(event, Some(RoutedCancellationEvent::Abort(request_id)));
            }
            result = &mut dispatch => panic!("terminal published before Abort cleanup: {result:?}"),
        }
        let measured = dispatch
            .await
            .expect("typed cancellation returns measured evidence");
        assert_eq!(
            measured.result.unwrap().outcome.terminal,
            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled
        );
        let (sealed, ready) =
            tokio::join!(executor.seal_reports(), accept_reports(&mut reports, 1));
        sealed.unwrap();
        assert_eq!(
            ready
                .into_iter()
                .next()
                .unwrap()
                .exchange
                .unwrap()
                .record
                .status,
            Some(499)
        );
        executor.shutdown().await.unwrap();
    })
    .await
    .expect("centralized typed cancellation reaches terminal after Abort");
}

/// A gRPC worker sink that completes every typed operation and reports its
/// decoded vLLM text prompt, so a test can inspect the history a worker-local
/// materializer actually built.
struct PromptRecordingSink {
    clock: Rc<dyn Clock>,
    prompts: std::sync::mpsc::Sender<(Uuid, String)>,
}

#[async_trait::async_trait(?Send)]
impl WorkerSink for PromptRecordingSink {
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
impl Dispatcher for PromptRecordingSink {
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
        unreachable!("worker-materialized gRPC credits dispatch typed operations")
    }

    async fn dispatch_prepared_grpc_collect_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _cancellation: tokio_util::sync::CancellationToken,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        use aiperf_core::grpc_protocols::vllm::{GenerateRequest, generate_request};
        let (turn, operation) = dispatch.into_parts();
        let uuid = turn.request.uuid;
        let request = GenerateRequest::decode(operation.request().messages()[0].clone())?;
        let Some(generate_request::Prompt::Text(prompt)) = request.prompt else {
            bail!("expected a text prompt");
        };
        self.prompts
            .send((uuid, prompt))
            .map_err(|_| anyhow::anyhow!("prompt observer closed"))?;
        observer.on_admit(uuid, 0, 0);
        observer.on_terminal(
            uuid,
            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
        );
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
                    response_text: format!("reply {}", uuid.as_u128()),
                    model_response: ModelResponseMetadata::default(),
                    prompt_tokens: None,
                    completion_tokens: None,
                    http: aiperf_core::model::exchange::measure::RequestTrace::default(),
                },
            }
        })
    }
}

/// Builds [`PromptRecordingSink`] workers, each with a real
/// [`aiperf_workloads::multiturn::WorkerMaterializer`] over a vLLM gRPC endpoint table.
struct PromptRecordingBuilder {
    recipe: aiperf_workloads::multiturn::WorkerMaterializationRecipe,
    prompts: std::sync::mpsc::Sender<(Uuid, String)>,
}

fn vllm_grpc_table() -> (
    Rc<aiperf_core::endpoints::PreparedEndpointTable>,
    PreparedEndpointReference,
) {
    let endpoint_id = aiperf_core::registry::EndpointId::new("vllm_grpc_generate").unwrap();
    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: true,
                ..Default::default()
            },
        )
        .unwrap();
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    (
        Rc::new(table),
        PreparedEndpointReference { key, endpoint_id },
    )
}

fn vllm_grpc_resolver() -> Rc<aiperf_workloads::multiturn::PreparedEndpointTableResolver> {
    let (table, reference) = vllm_grpc_table();
    Rc::new(
        aiperf_workloads::multiturn::PreparedEndpointTableResolver::single(table, reference)
            .unwrap(),
    )
}

impl ExecutionSinkBuilder for PromptRecordingBuilder {
    type Sink = PromptRecordingSink;

    fn label(&self) -> &'static str {
        "grpc"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, _worker_id: usize) -> Result<PromptRecordingSink> {
        Ok(PromptRecordingSink {
            clock,
            prompts: self.prompts.clone(),
        })
    }

    fn build_credit_materializer(&self) -> Result<Option<Box<dyn CreditMaterializer>>> {
        Ok(Some(Box::new(self.recipe.build(vllm_grpc_resolver()))))
    }
}

fn routed_grpc_turn(
    uuid: Uuid,
    turn_index: usize,
) -> aiperf_core::request_execution::credit::RoutedCredit {
    let mut turn = deferred_turn(uuid);
    turn.runtime_session_id = "runtime-session".into();
    turn.request.x_correlation_id = Some("runtime-session".into());
    turn.request.is_final_turn = turn_index == 1;
    turn.deferred = Some(CreditIdentity {
        cache_bust: None,
        conversation_id: "grpc-session".into(),
        x_correlation_id: "runtime-session".into(),
        turn_index,
        num_turns: 2,
    });
    aiperf_core::request_execution::credit::RoutedCredit {
        turn,
        context: co_located_context(),
        cancellation: aiperf_core::request_execution::credit::CreditCancellation::none(),
        responses: aiperf_core::request_execution::credit::CreditResponses::none(),
    }
}

/// The production truncated-phase shape on the centralized worker path, with
/// no session close at all (ordinary dataset workloads never open a session
/// guard): phase one runs only turn 0 of a two-turn gRPC chain, and the next
/// phase replays the same fixed correlation id. The sticky router sends the
/// replayed turn 0 to the worker still holding the abandoned cursor. It must
/// replace that cursor and build the continuation from the replay's own reply only.
#[tokio::test(flavor = "current_thread")]
async fn centralized_grpc_worker_replays_a_truncated_fixed_id_in_the_next_phase() {
    use aiperf_workloads::dataset::loaders::LoaderRegistry;
    use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
    use aiperf_workloads::dataset::{DatasetSource, LoadConfig};

    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &LoadConfig::new(DatasetSource::Inline(serde_json::json!([{
                "session_id": "grpc-session",
                "turns": [
                    {"text": "first user", "output_length": 4},
                    {"text": "second user", "output_length": 4}
                ]
            }]))),
            &ComposeConfig::new("test-model", aiperf_core::rng::RngRoot::new(Some(1))),
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let resident = aiperf_workloads::multiturn::prepare_resident_dataset(
        dataset,
        vllm_grpc_resolver().as_ref(),
        "test-model",
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    let recipe = aiperf_workloads::multiturn::WorkerMaterializationRecipe::from_resident_view(
        aiperf_workloads::dataset::ResidentDatasetView::full(resident),
        "test-model",
        Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        // The recording sink reports text replies without token ids, so the
        // worker counts them with a real tokenizer when it commits a reply.
        Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
        4,
    );
    let (prompts_tx, prompts) = std::sync::mpsc::channel();
    let executor = build_native(
        PromptRecordingBuilder {
            recipe,
            prompts: prompts_tx,
        },
        2,
        RealClock::new(),
        RealClockAnchor::now(),
        None,
    )
    .unwrap();
    executor.set_run_origin(0).unwrap();
    let mut reports = report_channel(executor.as_ref(), 0);
    let credits = executor
        .clone()
        .credit_transport()
        .expect("centralized placement");

    // Phase one: duration truncation stops the chain after turn 0.
    let run = |uuid, turn_index| run_routed_grpc_turn(credits.as_ref(), &prompts, uuid, turn_index);
    assert_eq!(run(Uuid::from_u128(1), 0).await, "first user");
    // Phase two replays the same fixed id from turn 0, then completes it.
    assert_eq!(run(Uuid::from_u128(2), 0).await, "first user");
    assert_eq!(
        run(Uuid::from_u128(3), 1).await,
        "first user\nreply 2\nsecond user",
        "the continuation carries only the replay's reply"
    );
    drop(credits);
    let (sealed, ready) = tokio::join!(executor.seal_reports(), accept_reports(&mut reports, 3));
    sealed.unwrap();
    assert_eq!(ready.len(), 3);
    executor.shutdown().await.unwrap();
    drop(executor);
}

/// Route one worker-materialized gRPC credit, require a successful return,
/// and answer the prompt the worker built for it.
async fn run_routed_grpc_turn(
    credits: &dyn aiperf_core::request_execution::credit::CreditTransport,
    prompts: &std::sync::mpsc::Receiver<(Uuid, String)>,
    uuid: Uuid,
    turn_index: usize,
) -> String {
    credits
        .send_credit(routed_grpc_turn(uuid, turn_index))
        .unwrap();
    loop {
        let report = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            credits.next_credit_report(),
        )
        .await
        .expect("the credit returns")
        .expect("the placement reports");
        if let CreditReportKind::CreditReturn(outcome) = report.kind {
            assert_eq!(report.uuid, uuid);
            if let Err(error) = &outcome.result {
                panic!("turn {turn_index} ({uuid}) failed: {error:#}");
            }
            break;
        }
    }
    let (seen, prompt) = prompts
        .recv_timeout(std::time::Duration::from_secs(10))
        .unwrap();
    assert_eq!(seen, uuid);
    prompt
}

/// A real loopback gRPC target: these are the protobuf bytes accepted by Tonic,
/// not a recording dispatcher standing in for inference.
#[derive(Clone, serde::Serialize)]
struct CacheCapWireRequest {
    request_id: String,
    prompt: String,
    protobuf: Vec<u8>,
}

#[derive(Clone, Copy, Default)]
struct CacheCapCodec;

impl tonic::codec::Codec for CacheCapCodec {
    type Encode = Bytes;
    type Decode = Bytes;
    type Encoder = Self;
    type Decoder = Self;

    fn encoder(&mut self) -> Self {
        *self
    }
    fn decoder(&mut self) -> Self {
        *self
    }
}

impl tonic::codec::Encoder for CacheCapCodec {
    type Item = Bytes;
    type Error = tonic::Status;

    fn encode(
        &mut self,
        item: Bytes,
        destination: &mut tonic::codec::EncodeBuf<'_>,
    ) -> Result<(), Self::Error> {
        bytes::BufMut::put(destination, item);
        Ok(())
    }
}

impl tonic::codec::Decoder for CacheCapCodec {
    type Item = Bytes;
    type Error = tonic::Status;

    fn decode(
        &mut self,
        source: &mut tonic::codec::DecodeBuf<'_>,
    ) -> Result<Option<Bytes>, Self::Error> {
        let length = bytes::Buf::remaining(source);
        Ok(Some(bytes::Buf::copy_to_bytes(source, length)))
    }
}

#[derive(Clone)]
struct CacheCapInference(Arc<std::sync::Mutex<Vec<CacheCapWireRequest>>>);

impl tonic::server::NamedService for CacheCapInference {
    const NAME: &'static str = "vllm.Inference";
}

impl<B> tonic::codegen::Service<http::Request<B>> for CacheCapInference
where
    B: tonic::codegen::Body + Send + 'static,
    B::Error: Into<tonic::codegen::StdError> + Send + 'static,
{
    type Response = http::Response<tonic::body::Body>;
    type Error = std::convert::Infallible;
    type Future = tonic::codegen::BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(
        &mut self,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), Self::Error>> {
        std::task::Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        assert_eq!(request.uri().path(), "/vllm.Inference/GenerateStream");
        let service = self.clone();
        Box::pin(async move {
            Ok(tonic::server::Grpc::new(CacheCapCodec)
                .server_streaming(service, request)
                .await)
        })
    }
}

impl tonic::server::ServerStreamingService<Bytes> for CacheCapInference {
    type Response = Bytes;
    type ResponseStream =
        std::pin::Pin<Box<dyn futures::Stream<Item = Result<Bytes, tonic::Status>> + Send>>;
    type Future = tonic::codegen::BoxFuture<tonic::Response<Self::ResponseStream>, tonic::Status>;

    fn call(&mut self, request: tonic::Request<Bytes>) -> Self::Future {
        let observed = self.0.clone();
        Box::pin(async move {
            use aiperf_core::grpc_protocols::vllm::{
                FinishInfo, GenerateRequest, GenerateResponse, PromptInfo, SequenceOutput,
                finish_info, generate_request,
            };
            let protobuf = request.into_inner();
            let request = GenerateRequest::decode(protobuf.clone())
                .map_err(|error| tonic::Status::invalid_argument(error.to_string()))?;
            let Some(generate_request::Prompt::Text(prompt)) = request.prompt else {
                return Err(tonic::Status::invalid_argument("expected a text prompt"));
            };
            let reply = if prompt.starts_with("alpha first") {
                "alpha-exact-reply"
            } else if prompt.starts_with("bravo first") {
                "bravo-exact-reply"
            } else {
                assert!(prompt.starts_with("charlie first"), "{prompt}");
                "charlie-exact-reply"
            };
            observed.lock().unwrap().push(CacheCapWireRequest {
                request_id: request.request_id,
                prompt,
                protobuf: protobuf.to_vec(),
            });
            let response = GenerateResponse {
                prompt_info: Some(PromptInfo {
                    num_prompt_tokens: 2,
                    ..Default::default()
                }),
                outputs: Some(SequenceOutput {
                    text: reply.into(),
                    num_tokens: 1,
                    token_ids: vec![101],
                    finish_info: Some(FinishInfo {
                        num_output_tokens: 1,
                        finish_reason: finish_info::FinishReason::Stop as i32,
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
            };
            let stream: Self::ResponseStream = Box::pin(tokio_stream::iter([Ok(Bytes::from(
                response.encode_to_vec(),
            ))]));
            Ok(tonic::Response::new(stream))
        })
    }
}

struct CacheCapNetworkBuilder {
    recipe: aiperf_workloads::multiturn::WorkerMaterializationRecipe,
    url: String,
}

impl ExecutionSinkBuilder for CacheCapNetworkBuilder {
    type Sink = aiperf_engine::transports::grpc::sink::GrpcTransportSink;

    fn label(&self) -> &'static str {
        "grpc"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, _: usize) -> Result<Self::Sink> {
        use aiperf_engine::transports::grpc::sink::{GrpcTransportSink, GrpcTransportSinkConfig};
        let (endpoints, _) = vllm_grpc_table();
        GrpcTransportSink::new(
            clock,
            0,
            std::slice::from_ref(&self.url),
            "test-model",
            GrpcTransportSinkConfig {
                capture_raw: true,
                ..Default::default()
            },
        )?
        .with_prepared_endpoints(endpoints)
    }

    fn build_credit_materializer(&self) -> Result<Option<Box<dyn CreditMaterializer>>> {
        Ok(Some(Box::new(self.recipe.build(vllm_grpc_resolver()))))
    }
}

/// Three unfinished conversations on two workers force per-worker overlap under
/// a real one-entry process setting. Native admission, network inference, reply
/// commit, settlement, and persisted records must preserve distinct histories.
#[tokio::test(flavor = "current_thread")]
async fn native_grpc_soft_cache_cap_preserves_overlapping_live_histories() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::native_grpc_soft_cache_cap_preserves_overlapping_live_histories"
        ),
        &[("AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES", Some("1"))],
    ) {
        return;
    }
    let writer = aiperf_test_support::tracing_capture::CaptureWriter::default();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_target(false)
        .with_writer(writer.clone())
        .finish();
    tracing::subscriber::set_global_default(subscriber).unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        use aiperf_workloads::dataset::loaders::{LoaderRegistry, compose::ComposeConfig};
        use aiperf_workloads::dataset::{DatasetSource, LoadConfig, ResidentDatasetView};
        use aiperf_workloads::multiturn::{WorkerMaterializationRecipe, prepare_resident_dataset, DEFAULT_RESIDENT_DATASET_LOWERER};
        use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
        let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("grpc://{}", listener.local_addr().unwrap());
        let (stop, stopping) = tokio::sync::oneshot::channel();
        let server_observed = observed.clone();
        let server = tokio::spawn(async move {
            tonic::transport::Server::builder().add_service(CacheCapInference(server_observed))
                .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async { let _ = stopping.await; })
                .await.unwrap();
        });
        let dataset = LoaderRegistry::with_core_formats().unwrap().build_dataset(
            Some("multi_turn"),
            &LoadConfig::new(DatasetSource::Inline(serde_json::json!([
                {"session_id":"alpha", "turns":[{"text":"alpha first","output_length":4},{"text":"alpha second","output_length":4}]},
                {"session_id":"bravo", "turns":[{"text":"bravo first","output_length":4},{"text":"bravo second","output_length":4}]},
                {"session_id":"charlie", "turns":[{"text":"charlie first","output_length":4},{"text":"charlie second","output_length":4}]}
            ]))),
            &ComposeConfig::new("test-model", aiperf_core::rng::RngRoot::new(Some(7))),
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        ).await.unwrap();
        let resident = prepare_resident_dataset(dataset, vllm_grpc_resolver().as_ref(), "test-model", &DEFAULT_RESIDENT_DATASET_LOWERER).unwrap();
        let recipe = WorkerMaterializationRecipe::from_resident_view(
            ResidentDatasetView::full(resident), "test-model",
            Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
            Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()), 4,
        );
        let anchor = RealClockAnchor::now();
        let clock: Rc<dyn Clock> = RealClock::from_anchor(anchor);
        let labels: Arc<[Arc<str>]> = Arc::from([Arc::<str>::from("cache-cap-worker-0"), Arc::<str>::from("cache-cap-worker-1")]);
        let executor = build_native(CacheCapNetworkBuilder { recipe, url }, 2, clock.clone(), anchor, Some(labels)).unwrap();
        let origin = clock.now_ns();
        executor.set_run_origin(origin).unwrap();
        let mut reports = report_channel(executor.as_ref(), origin);
        let credits = executor.clone().credit_transport().unwrap();
        // Keep all three roots unfinished before any continuation. Least-loaded
        // routing puts the first two on different workers and must place the
        // third beside one of them, exceeding that worker's one-entry target.
        let sequence = [("alpha",0), ("bravo",0), ("charlie",0), ("alpha",1), ("bravo",1), ("charlie",1)];
        for (index, (session, turn_index)) in sequence.iter().copied().enumerate() {
            let uuid = Uuid::from_u128(0xca00 + index as u128);
            let mut credit = routed_grpc_turn(uuid, turn_index);
            credit.turn.runtime_session_id = session.into();
            credit.turn.request.x_correlation_id = Some(session.into());
            credit.turn.endpoint = PreparedEndpointBinding::Prepared(PreparedEndpointReference {
                key: EndpointKey::from_index(0),
                endpoint_id: aiperf_core::registry::EndpointId::new("vllm_grpc_generate").unwrap(),
            });
            let identity = credit.turn.deferred.as_mut().unwrap();
            identity.conversation_id = session.into();
            identity.x_correlation_id = session.into();
            credit.context.arrival_ns = clock.now_ns();
            credit.context.report.raw_exchange = true;
            credit.context.report.response_capture = true;
            credit.context.report.ingest = aiperf_core::request_execution::dispatch::IngestDemand::Consume;
            credit.context.metadata = RequestMetricMetadata {
                request_index: Some(index), turn_index: turn_index as u32,
                conversation_id: Some(session.into()), correlation_id: Some(session.into()),
                ..Default::default()
            };
            credits.send_credit(credit).unwrap();
            loop {
                let report = credits.next_credit_report().await.unwrap();
                if let CreditReportKind::CreditReturn(outcome) = report.kind {
                    assert_eq!(report.uuid, uuid);
                    assert!(outcome.result.is_ok(), "{session}/{turn_index}: {:?}", outcome.result);
                    break;
                }
            }
            // All non-final replies are committed before any continuation:
            // this is overlap of live conversations, not serial full sessions.
            assert_eq!(observed.lock().unwrap().len(), index + 1);
        }
        drop(credits);
        let (sealed, ready) = tokio::join!(executor.seal_reports(), accept_reports(&mut reports, sequence.len()));
        sealed.unwrap();
        executor.shutdown().await.unwrap();
        assert!(reports.try_recv().is_err(), "no duplicate settlement after sealing");
        assert_eq!(ready.len(), sequence.len());
        let mut rows = Vec::new();
        let mut placements = std::collections::BTreeMap::new();
        for report in &ready {
            assert_eq!(report.settlement.terminal, ReplayTerminalStatus::Completed);
            let index = (report.uuid.as_u128() - 0xca00) as usize;
            let (session, turn_index) = sequence[index];
            let ingest = report.ingest.as_ref().expect("native complete record");
            assert_eq!(ingest.correlation_id, session);
            assert_eq!(ingest.turn_index, turn_index as u32);
            assert_eq!(ingest.conversation_id.as_deref(), Some(session));
            let current_worker = ingest.worker_id.as_ref().expect("actual placement label").to_string();
            assert!(["cache-cap-worker-0", "cache-cap-worker-1"].contains(&current_worker.as_str()));
            let previous = placements.entry(session).or_insert_with(|| current_worker.clone());
            assert_eq!(previous, &current_worker, "a conversation stays on its actual worker");
            let exchange = report.exchange.as_ref().expect("raw producer exchange");
            assert!(exchange.record.error.is_none());
            assert_eq!(exchange.record.status, Some(200));
            rows.push(serde_json::json!({
                "uuid": report.uuid, "record": ingest, "raw_record": format!("{:?}", exchange.record),
                "raw_request": String::from_utf8(exchange.request_payload.to_vec()).unwrap(),
                "terminal": format!("{:?}", report.settlement.terminal),
            }));
        }
        assert_eq!(placements.len(), 3);
        let mut sessions_per_worker = std::collections::BTreeMap::new();
        for worker in placements.values() {
            *sessions_per_worker.entry(worker).or_insert(0_usize) += 1;
        }
        let mut counts = sessions_per_worker.values().copied().collect::<Vec<_>>();
        counts.sort_unstable();
        assert_eq!(counts, vec![1, 2], "native placement must force one worker over target");
        let wire = observed.lock().unwrap().clone();
        assert_eq!(wire.len(), sequence.len());
        for (index, request) in wire.iter().enumerate() {
            let expected_id = Uuid::from_u128(0xca00 + index as u128).to_string();
            assert_eq!(request.request_id, expected_id);
            let decoded = aiperf_core::grpc_protocols::vllm::GenerateRequest::decode(
                request.protobuf.as_slice(),
            ).unwrap();
            assert_eq!(decoded.request_id, expected_id);
            assert_eq!(decoded.prompt, Some(aiperf_core::grpc_protocols::vllm::generate_request::Prompt::Text(request.prompt.clone())));
        }
        assert_eq!(wire[0].prompt, "alpha first");
        assert_eq!(wire[1].prompt, "bravo first");
        assert_eq!(wire[2].prompt, "charlie first");
        assert_eq!(wire[3].prompt, "alpha first\nalpha-exact-reply\nalpha second");
        assert_eq!(wire[4].prompt, "bravo first\nbravo-exact-reply\nbravo second");
        assert_eq!(wire[5].prompt, "charlie first\ncharlie-exact-reply\ncharlie second");
        for (index, session) in ["alpha", "bravo", "charlie"].iter().enumerate() {
            for other in ["alpha", "bravo", "charlie"].iter().filter(|other| *other != session) {
                assert!(!wire[index + 3].prompt.contains(&format!("{other}-exact-reply")));
            }
        }
        let logs = writer.contents();
        assert!(logs.contains("multiturn_session_cache_pinned_overflow"), "{logs}");
        assert!(logs.contains("degraded=true"), "{logs}");
        assert!(logs.contains("soft") || logs.contains("not enforced"), "{logs}");
        let artifact = serde_json::json!({"requests":rows,"wire":wire,"request_count":ready.len(),"completed":ready.iter().filter(|r|r.settlement.terminal==ReplayTerminalStatus::Completed).count(),"failed":ready.iter().filter(|r|r.settlement.terminal!=ReplayTerminalStatus::Completed).count(),"warning":logs});
        let scratch = aiperf_test_support::scratch::tempdir();
        let evidence_dir = std::env::var_os("AIPERF_TEST_EVIDENCE_DIR").map(std::path::PathBuf::from).unwrap_or_else(||scratch.path().to_path_buf());
        let path = evidence_dir.join("native-grpc-soft-cap-records.json");
        aiperf_results::report::io::report::write_finalized_report_json(&artifact, &path).unwrap();
        let persisted: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(persisted["request_count"], sequence.len());
        assert_eq!(persisted["completed"], sequence.len());
        assert_eq!(persisted["failed"], 0);
        let persisted_rows = persisted["requests"].as_array().unwrap();
        assert_eq!(persisted_rows.len(), sequence.len());
        for (index, (session, turn_index)) in sequence.iter().enumerate() {
            let uuid = Uuid::from_u128(0xca00 + index as u128).to_string();
            let matching = persisted_rows.iter().filter(|row| row["uuid"] == uuid).collect::<Vec<_>>();
            assert_eq!(matching.len(), 1, "persisted record identity must be unique");
            let row = matching[0];
            assert_eq!(row["record"]["correlation_id"], *session);
            assert_eq!(row["record"]["turn_index"], *turn_index);
            assert_eq!(row["terminal"], "Completed");
            if *turn_index == 1 {
                let reply = format!("{session}-exact-reply");
                assert!(row["raw_request"].as_str().unwrap().contains(&reply));
            }
        }
        assert_eq!(persisted["wire"][3]["prompt"], "alpha first\nalpha-exact-reply\nalpha second");
        assert_eq!(persisted["wire"][5]["prompt"], "charlie first\ncharlie-exact-reply\ncharlie second");
        stop.send(()).unwrap();
        server.await.unwrap();
    }).await.expect("native soft-cap inference and reports reach terminal");
}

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

fn materialized_turn(uuid: Uuid) -> TurnToSend {
    TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid,
        effective_model: Some("model".to_string()),
        conversation_id: "conversation".to_string(),
        x_correlation_id: "session".to_string(),
        request_correlation_id: "session".to_string(),
        turn_index: 0,
        num_turns: 1,
        input_length: 3,
        input_tokens: Some(3),
        max_output_tokens: 2,
        max_output_tokens_authored: true,
        messages: Vec::new(),
        request_body: None,
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        request_parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        endpoint: TurnEndpoint::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: aiperf_core::registry::EndpointId::new("kserve_v2_infer").unwrap(),
        }),
        streaming: false,
        audio_duration_seconds: None,
        image_count: None,
        num_choices: None,
        timestamp_ms: None,
        delay_ms: None,
        trace_hash_ids: None,
        raw_token_ids: None,
        data_policy: TurnDataPolicy::ordinary(),
        response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        deferred_body: false,
        session: aiperf_core::dispatch::turn::SampledSession {
            conversation_id: "conversation".to_string(),
            x_correlation_id: "session".to_string(),
            backend: Rc::new(aiperf_workloads::multiturn::AuthoredTurnBackend {
                planned_turns: 1,
                is_owner_managed: false,
            }),
        },
        generate: None,
        source_kind: None,
        replay_source: None,
        agent_depth: 0,
        parent_correlation_id: None,
        root_correlation_id: None,
        accounting: TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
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
        control_policy: control_policy(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RoutedCancellationEvent {
    Generate(Uuid),
    Abort(Uuid),
}

struct RoutedCancellationSink {
    clock: Rc<dyn Clock>,
    events: mpsc::UnboundedSender<RoutedCancellationEvent>,
}

#[async_trait::async_trait(?Send)]
impl WorkerSink for RoutedCancellationSink {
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
        Some(RawCapturePolicy::Enabled)
    }
}

#[async_trait::async_trait(?Send)]
impl Dispatcher for RoutedCancellationSink {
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
        unreachable!("centralized cancellable gRPC must retain the typed operation")
    }

    async fn dispatch_prepared_grpc_collect_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
        cancellation: tokio_util::sync::CancellationToken,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let (turn, operation) = dispatch.into_parts();
        let uuid = turn.request.uuid;
        assert_eq!(
            operation.request().messages(),
            &[Bytes::copy_from_slice(uuid.as_bytes())],
            "the worker-local typed Generate operation must reach the sink"
        );
        let cleanup = operation
            .cleanup_control()
            .expect("the typed operation retains endpoint-owned Abort cleanup");
        assert_eq!(cleanup.application().method(), ABORT_METHOD);
        let abort = AbortRequest::decode(cleanup.application().messages()[0].clone())
            .expect("native Control.Abort request decodes");
        assert_eq!(abort.request_ids, vec![uuid.to_string()]);

        observer.on_admit(uuid, 0, 0);
        self.events
            .send(RoutedCancellationEvent::Generate(uuid))
            .expect("coordinator observes Generate submission");
        cancellation.cancelled().await;
        self.events
            .send(RoutedCancellationEvent::Abort(uuid))
            .expect("coordinator observes completed Abort cleanup");
        observer.on_terminal(
            uuid,
            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled,
        );
        Ok({
            let request_payload = Bytes::from_static(b"typed-generate");
            let record = RequestRecord {
                status: Some(499),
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

struct RoutedCancellationBuilder {
    request_id: Uuid,
    events: mpsc::UnboundedSender<RoutedCancellationEvent>,
}

impl ExecutionSinkBuilder for RoutedCancellationBuilder {
    type Sink = RoutedCancellationSink;

    fn label(&self) -> &'static str {
        "routed-cancellation-grpc"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, _worker_id: usize) -> Result<Self::Sink> {
        Ok(RoutedCancellationSink {
            clock,
            events: self.events.clone(),
        })
    }

    fn build_credit_materializer(&self) -> Result<Option<Box<dyn CreditMaterializer>>> {
        Ok(Some(Box::new(GrpcOnlyMaterializer {
            turn: materialized_turn(self.request_id),
            seen_request_id: Rc::new(Cell::new(None)),
        })))
    }
}

fn control_policy() -> aiperf_core::request_execution::dispatch::OperationControlPolicy {
    aiperf_core::request_execution::dispatch::OperationControlPolicy {
        context_overflow_substrings: Arc::from([]),
        classify_context_overflow: aiperf_workloads::agentx::scenario::is_context_overflow_response,
    }
}

fn report_channel(
    executor: &dyn RequestExecutor,
    origin: i64,
) -> mpsc::UnboundedReceiver<RequestReportDelivery> {
    let (sender, receiver) = mpsc::unbounded_channel();
    executor
        .configure_measurement(MetricsConfig::default(), origin, sender)
        .unwrap();
    receiver
}

async fn accept_reports(
    receiver: &mut mpsc::UnboundedReceiver<RequestReportDelivery>,
    expected: usize,
) -> Vec<aiperf_core::request_execution::dispatch::ReadyRequestReport> {
    let mut seen = std::collections::HashSet::new();
    let mut reports = Vec::with_capacity(expected);
    for _ in 0..expected {
        let delivery = receiver
            .recv()
            .await
            .expect("accepted report was delivered");
        assert!(
            seen.insert(delivery.uuid),
            "report UUID was delivered twice"
        );
        let receipt = delivery
            .result
            .as_ref()
            .map(|ready| ready.receipt)
            .map_err(Clone::clone);
        delivery
            .accepted
            .send(receipt)
            .expect("backend retained report acknowledgement");
        reports.push(delivery.result.expect("request report completed"));
    }
    reports
}
