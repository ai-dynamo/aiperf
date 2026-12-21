// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native gRPC control transport and unary lifecycle proofs.

use std::cell::Cell;
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context as TaskContext, Poll};

use aiperf_core::clock::Clock;
use aiperf_core::endpoints::EndpointRegistry;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::grpc_protocols::vllm::{
    GET_MODEL_INFO_METHOD, GET_SERVER_INFO_METHOD, ModelInfo, ServerInfo,
};
use aiperf_core::grpc_protocols::{
    GRPC_HEALTH_CHECK_METHOD, GrpcHealthCheckResponse, GrpcHealthServingStatus,
};
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::transport_http_wire::config::ClientConfig;
use bytes::Bytes;
use prost::Message;
use std::{collections::BTreeMap, rc::Rc};
use {
    aiperf_engine::request::vllm_control::NativeVllmControlPreflightPlan,
    aiperf_engine::request::vllm_control::NativeVllmControlProbeExecutor,
};

const VLLM_GRPC_ENDPOINT_ID: &str = "vllm_grpc_generate";
const PREFLIGHT_CORRELATION_ID: &str = "aiperf-vllm-control-preflight";
use aiperf_core::clock::SimClock;
use aiperf_core::endpoints::RawEndpointConfig;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use bytes::{Buf, BufMut};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::body::Body;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::codegen::{Body as HttpBody, BoxFuture, Service, StdError};
use tonic::server::{NamedService, UnaryService};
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

#[derive(Clone, Copy, Debug)]
enum TestServerBehavior {
    Success,
    ModelRpcError,
    HangServerInfo,
}

#[derive(Debug, Default)]
struct TestServerState {
    requests: Mutex<Vec<(String, BTreeMap<String, String>)>>,
}

#[derive(Clone, Debug)]
struct MockHealthService {
    state: Arc<TestServerState>,
    behavior: TestServerBehavior,
}

#[derive(Clone, Debug)]
struct MockControlService {
    state: Arc<TestServerState>,
    behavior: TestServerBehavior,
}

impl<B> Service<http::Request<B>> for MockHealthService
where
    B: HttpBody + Send + 'static,
    B::Error: Into<StdError> + Send + 'static,
{
    type Response = http::Response<Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(
        &mut self,
        _context: &mut TaskContext<'_>,
    ) -> Poll<std::result::Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        if request.uri().path() == GRPC_HEALTH_CHECK_METHOD.path() {
            let method = TestUnaryService {
                state: self.state.clone(),
                behavior: self.behavior,
                path: GRPC_HEALTH_CHECK_METHOD.path(),
            };
            Box::pin(async move {
                Ok(tonic::server::Grpc::new(RawCodec)
                    .unary(method, request)
                    .await)
            })
        } else {
            Box::pin(async move { Ok(unimplemented_response()) })
        }
    }
}

impl NamedService for MockHealthService {
    const NAME: &'static str = "grpc.health.v1.Health";
}

impl<B> Service<http::Request<B>> for MockControlService
where
    B: HttpBody + Send + 'static,
    B::Error: Into<StdError> + Send + 'static,
{
    type Response = http::Response<Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(
        &mut self,
        _context: &mut TaskContext<'_>,
    ) -> Poll<std::result::Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        let path = match request.uri().path() {
            path if path == GET_MODEL_INFO_METHOD.path() => GET_MODEL_INFO_METHOD.path(),
            path if path == GET_SERVER_INFO_METHOD.path() => GET_SERVER_INFO_METHOD.path(),
            _ => return Box::pin(async move { Ok(unimplemented_response()) }),
        };
        let method = TestUnaryService {
            state: self.state.clone(),
            behavior: self.behavior,
            path,
        };
        Box::pin(async move {
            Ok(tonic::server::Grpc::new(RawCodec)
                .unary(method, request)
                .await)
        })
    }
}

impl NamedService for MockControlService {
    const NAME: &'static str = "vllm.Control";
}

struct TestUnaryService {
    state: Arc<TestServerState>,
    behavior: TestServerBehavior,
    path: &'static str,
}

impl UnaryService<Bytes> for TestUnaryService {
    type Response = Bytes;
    type Future = BoxFuture<Response<Self::Response>, Status>;

    fn call(&mut self, request: Request<Bytes>) -> Self::Future {
        let state = self.state.clone();
        let behavior = self.behavior;
        let path = self.path;
        Box::pin(async move {
            record_test_request(&state, path, request.metadata());
            if matches!(behavior, TestServerBehavior::ModelRpcError)
                && path == GET_MODEL_INFO_METHOD.path()
            {
                return Err(Status::internal("hostile model-status server-secret"));
            }
            if matches!(behavior, TestServerBehavior::HangServerInfo)
                && path == GET_SERVER_INFO_METHOD.path()
            {
                return std::future::pending().await;
            }
            let payload = if path == GRPC_HEALTH_CHECK_METHOD.path() {
                GrpcHealthCheckResponse {
                    status: GrpcHealthServingStatus::Serving as i32,
                }
                .encode_to_vec()
            } else if path == GET_MODEL_INFO_METHOD.path() {
                ModelInfo {
                    served_model_name: "fixture-model".into(),
                    supports_text_input: true,
                    supports_token_ids_input: true,
                    ..ModelInfo::default()
                }
                .encode_to_vec()
            } else {
                ServerInfo::default().encode_to_vec()
            };
            Ok(Response::new(Bytes::from(payload)))
        })
    }
}

fn unimplemented_response() -> http::Response<Body> {
    let mut response = http::Response::new(Body::default());
    response
        .headers_mut()
        .insert(Status::GRPC_STATUS, (Code::Unimplemented as i32).into());
    response.headers_mut().insert(
        http::header::CONTENT_TYPE,
        tonic::metadata::GRPC_CONTENT_TYPE,
    );
    response
}

fn record_test_request(
    state: &TestServerState,
    path: &str,
    metadata: &tonic::metadata::MetadataMap,
) {
    let values = ["authorization", "x-correlation-id", "x-router-session"]
        .into_iter()
        .filter_map(|name| {
            metadata
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(|value| (name.to_owned(), value.to_owned()))
        })
        .collect();
    state
        .requests
        .lock()
        .unwrap()
        .push((path.to_owned(), values));
}

/// Loop-side test clock whose virtual time advances only when the
/// preflight loop sleeps between trials: the retry budget counts
/// trials, never the wall time a loaded host steals from this thread.
#[derive(Default)]
struct AttemptBudgetClock {
    now_ns: Cell<i64>,
}

/// Self-advancing virtual test clock: `sleep` advances `now_ns` eagerly, so
/// no idle pump is ever required and the default `is_virtual() == false` is
/// correct under the trait's documented pump semantics
/// (`aiperf_core::clock`). Deliberately not overridden to
/// `true`: that would claim a pump requirement this clock does not have.
/// Test-scoped only — must not be routed through a driver/pump consumer.
impl Clock for AttemptBudgetClock {
    fn now_ns(&self) -> i64 {
        self.now_ns.get()
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        self.now_ns
            .set(self.now_ns.get().saturating_add(duration_ns.max(0)));
        Box::pin(async {})
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

async fn start_test_server(
    behavior: TestServerBehavior,
) -> (
    String,
    Arc<TestServerState>,
    oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let state = Arc::new(TestServerState::default());
    let health = MockHealthService {
        state: state.clone(),
        behavior,
    };
    let control = MockControlService {
        state: state.clone(),
        behavior,
    };
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(health)
            .add_service(control)
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    (format!("grpc://{address}"), state, shutdown_tx, server)
}

fn test_profile(
    url: String,
    timeout_seconds: f64,
    interval_seconds: f64,
) -> ValidatedEndpointProfileV2 {
    let mut headers = aiperf_core::model::exchange::headers::HeaderList::new();
    headers.insert("authorization".into(), "Bearer auth-secret".into());
    ValidatedEndpointProfileV2 {
        profile_id: "default".into(),
        endpoint_id: EndpointId::new(VLLM_GRPC_ENDPOINT_ID).unwrap(),
        config: RawEndpointConfig {
            urls: vec![url],
            headers,
            streaming: true,
            wait_for_model_timeout: timeout_seconds,
            wait_for_model_interval: interval_seconds,
            wait_for_model_interval_set: true,
            ..RawEndpointConfig::default()
        },
        connection_reuse: ConnectionReuseStrategy::StickyUserSessions,
        client: ClientConfig::default(),
        session_header: Some("x-router-session".into()),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn production_executor_preserves_metadata_unary_end_and_sticky_finalization() {
    let (url, state, shutdown, server) = start_test_server(TestServerBehavior::Success).await;
    let plan = NativeVllmControlPreflightPlan::prepare(
        &[test_profile(url, 30.0, 10.0)],
        &EndpointRegistry::builtin().unwrap(),
        &["fixture-model".into()],
    )
    .unwrap();
    // Executor deadlines park on a SimClock the test never advances, so
    // descheduling cannot turn answered probes into transport timeouts.
    let loop_clock = Rc::new(AttemptBudgetClock::default());
    let executor_clock = Rc::new(SimClock::new());
    let executor = Rc::new(NativeVllmControlProbeExecutor::new(executor_clock));

    plan.wait(loop_clock, executor.clone(), None).await.unwrap();

    {
        let requests = state.requests.lock().unwrap();
        assert_eq!(
            requests
                .iter()
                .map(|(path, _)| path.as_str())
                .collect::<Vec<_>>(),
            [
                GRPC_HEALTH_CHECK_METHOD.path(),
                GRPC_HEALTH_CHECK_METHOD.path(),
                GET_MODEL_INFO_METHOD.path(),
                GET_SERVER_INFO_METHOD.path(),
            ]
        );
        for (_, metadata) in requests.iter() {
            assert_eq!(metadata["authorization"], "Bearer auth-secret");
            assert_eq!(metadata["x-correlation-id"], PREFLIGHT_CORRELATION_ID);
            assert_eq!(metadata["x-router-session"], PREFLIGHT_CORRELATION_ID);
        }
    }
    {
        let transports = executor.transport_sticky_counts_for_probe();
        assert_eq!(transports.len(), 1);
        assert_eq!(transports[0], 0);
    }

    let _ = shutdown.send(());
    server.await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn production_executor_redacts_rpc_status_text() {
    let (url, _state, shutdown, server) =
        start_test_server(TestServerBehavior::ModelRpcError).await;
    // The modeled error arrives whenever the loaded host schedules the
    // server: three virtual trials (30s timeout / 10s interval) with
    // executor deadlines parked on a never-advanced SimClock keep the
    // terminal diagnostic scheduling-independent.
    let plan = NativeVllmControlPreflightPlan::prepare(
        &[test_profile(url, 30.0, 10.0)],
        &EndpointRegistry::builtin().unwrap(),
        &["fixture-model".into()],
    )
    .unwrap();
    let loop_clock = Rc::new(AttemptBudgetClock::default());
    let executor_clock = Rc::new(SimClock::new());
    let executor = Rc::new(NativeVllmControlProbeExecutor::new(executor_clock));

    let diagnostic = plan
        .wait(loop_clock, executor, None)
        .await
        .unwrap_err()
        .to_string();

    assert!(diagnostic.contains("status_code=13"), "{diagnostic}");
    assert!(!diagnostic.contains("hostile"), "{diagnostic}");
    assert!(!diagnostic.contains("server-secret"), "{diagnostic}");
    let _ = shutdown.send(());
    server.await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn production_executor_bounds_a_hung_unary_response() {
    let (url, state, shutdown, server) =
        start_test_server(TestServerBehavior::HangServerInfo).await;
    let plan = NativeVllmControlPreflightPlan::prepare(
        &[test_profile(url, 5.0, 5.0)],
        &EndpointRegistry::builtin().unwrap(),
        &["fixture-model".into()],
    )
    .unwrap();
    let loop_clock = Rc::new(AttemptBudgetClock::default());
    let executor_clock = Rc::new(SimClock::new());
    let executor = Rc::new(NativeVllmControlProbeExecutor::new(executor_clock.clone()));

    let wait = async move { plan.wait(loop_clock, executor, None).await };
    // Fire the hung trial's parked transport deadline only after the
    // server records the GetServerInfo request: the 504 comes from the
    // whole-request deadline exactly as production bounds a hung unary
    // response, with no dependence on wall-clock scheduling.
    let fire_deadline_once_dispatched = async {
        let dispatched = async {
            loop {
                let recorded = state
                    .requests
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|(path, _)| path.as_str() == GET_SERVER_INFO_METHOD.path());
                if recorded {
                    break;
                }
                tokio::task::yield_now().await;
            }
        };
        // Liveness guard: if dispatch never lands, fail loudly instead of
        // false-passing after the guard elapses (the parked deadline would
        // still fire and produce the same RequestTimeout diagnostic).
        tokio::time::timeout(std::time::Duration::from_secs(60), dispatched)
            .await
            .expect("GetServerInfo dispatch must reach the server within the liveness guard");
        executor_clock.advance_to(i64::MAX);
    };
    let (result, ()) = tokio::join!(wait, fire_deadline_once_dispatched);

    let diagnostic = result.unwrap_err().to_string();

    assert!(diagnostic.contains("GetServerInfo"), "{diagnostic}");
    assert!(diagnostic.contains("RequestTimeout"), "{diagnostic}");
    let _ = shutdown.send(());
    server.await.unwrap();
}
