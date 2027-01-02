// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local native WebSocket execution for Responses and Realtime endpoints.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::future::poll_fn;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::task::Poll;

use anyhow::{Context, Result, anyhow, ensure};
use async_trait::async_trait;
use bytes::Bytes;
use futures::{SinkExt, Stream, StreamExt};
use tokio::sync::Semaphore;
use tokio_tungstenite::tungstenite::{Message, protocol::WebSocketConfig};
use url::Url;

use aiperf_core::clock::Clock;
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::endpoints::PreparedEndpoint;
use aiperf_core::model::exchange::dispatch::ObservedTokenKind;
use aiperf_core::model::exchange::dispatch::ObservedTransportRoute;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::dispatch::TransportFallbackReason;
use aiperf_core::model::exchange::dispatch::TransportRoute;
use aiperf_core::model::exchange::endpoint::PreparedWsMessageRole;
use aiperf_core::model::exchange::endpoint::PreparedWsOpcode;
use aiperf_core::model::exchange::endpoint::PreparedWsOperation;
use aiperf_core::model::exchange::endpoint::WebSocketCapabilities;
use aiperf_core::model::exchange::endpoint::WebSocketConnectionModel;
use aiperf_core::model::exchange::endpoint::WebSocketCorrelation;
use aiperf_core::model::exchange::endpoint::WebSocketDialect;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::TextResponse;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::exchange::measure::TurnResponseObserver;
use aiperf_core::model::metrics::ModelEndpoint;
use aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata;
use aiperf_core::segment_store::body_plan::RequestBody;
use aiperf_workloads::multiturn::CreditMaterializer;
use {
    crate::request::native_transport::EndpointProfileSet,
    crate::request::native_transport::NativeTransportExecution,
};
use {
    crate::request::turn_execution::CreditMaterializerFactory,
    crate::request::turn_execution::ExecutionBackendConfig,
    crate::request::turn_execution::ExecutionSinkBuilder,
    crate::request::turn_execution::RequestExecutorFactory,
    crate::request::turn_execution::WorkerSink, crate::request::turn_execution::build_native,
    aiperf_core::endpoints::PreparedEndpointTableFactory,
};
use {
    crate::transport::websocket_wire::connector::ConnectFailure,
    crate::transport::websocket_wire::connector::WebSocket,
    crate::transport::websocket_wire::connector::connect,
};
use {
    crate::transport::websocket_wire::dialect::EventDisposition,
    crate::transport::websocket_wire::dialect::OperationCorrelation,
    crate::transport::websocket_wire::dialect::ResponsesEvent,
    crate::transport::websocket_wire::dialect::TurnOperationState,
    crate::transport::websocket_wire::dialect::classify_realtime_event,
    crate::transport::websocket_wire::dialect::classify_realtime_event_parsed,
    crate::transport::websocket_wire::dialect::classify_responses_event,
    crate::transport::websocket_wire::dialect::classify_responses_event_parsed,
    crate::transport::websocket_wire::dialect::correlate_operation,
    crate::transport::websocket_wire::dialect::count_terminal_tool_calls,
    crate::transport::websocket_wire::dialect::full_history_retry,
    crate::transport::websocket_wire::dialect::terminal_has_output_items,
    crate::transport::websocket_wire::dialect::with_previous_response_id,
};
use {
    crate::transport::websocket_wire::driver::ApplicationQueueLimits,
    crate::transport::websocket_wire::driver::DriverEvent,
    crate::transport::websocket_wire::driver::DriverTiming,
    crate::transport::websocket_wire::driver::FallbackReason,
    crate::transport::websocket_wire::driver::SocketOperationDriver,
    crate::transport::websocket_wire::driver::WsDriverError,
};
use {
    aiperf_core::config::model::transport::WEBSOCKET_WRITER_RESERVE_BYTES,
    aiperf_core::config::model::transport::WebSocketFallback,
    aiperf_core::config::model::transport::WebSocketTransportConfig,
};
use {
    aiperf_core::request_execution::dispatch::DispatchResult,
    aiperf_core::request_execution::dispatch::PreparedEndpointBinding,
    aiperf_core::request_execution::dispatch::PreparedTurn,
    aiperf_core::request_execution::dispatch::RequestExecutor,
};
use {
    aiperf_core::request_execution::dispatch::Dispatcher,
    aiperf_core::request_execution::dispatch::OperationSettlement,
    aiperf_core::request_execution::dispatch::PayloadAbsenceReason,
    aiperf_core::request_execution::dispatch::PendingRequestReport,
    aiperf_core::request_execution::dispatch::RawRequestExchange,
    aiperf_core::request_execution::dispatch::ReportPayload,
    aiperf_core::request_execution::dispatch::ReportResponseCapture,
    aiperf_core::request_execution::dispatch::RequestReportError,
    aiperf_core::request_execution::dispatch::RequestTokenCounts,
};
use {
    aiperf_core::request_execution::token_accounting::DeepJson,
    aiperf_core::request_execution::token_accounting::PendingTokenCounts,
    aiperf_core::request_execution::token_accounting::RecordTokenAccounting,
    aiperf_core::request_execution::token_accounting::SentInput,
};

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod integration_support;

const SOCKET_ROTATION_NS: i64 = 55 * 60 * 1_000_000_000;
const SOCKET_SERVICE_LIMIT_NS: i64 = 60 * 60 * 1_000_000_000;
const CLOSE_HANDSHAKE_NS: i64 = 1_000_000_000;

/// Dial-and-upgrade seam for the worker-local socket pool.
///
/// Production dials TCP (optionally through a proxy, optionally TLS) via
/// [`TcpSocketProvider`]. A deterministic test supplies an in-memory pair
/// instead: the virtual driver never ticks the OS IO reactor, so a registered
/// socket cannot be used under it. Retry, deadlines, affinity gating, and the
/// idle cache all sit above this trait and are shared by both.
#[async_trait(?Send)]
pub trait SocketProvider {
    /// The upgraded socket this provider yields. Bound to exactly what
    /// [`SocketOperationDriver`] requires, so no protocol code changes with
    /// the carrier.
    type Socket: Stream<Item = std::result::Result<Message, tokio_tungstenite::tungstenite::Error>>
        + futures::Sink<Message, Error = tokio_tungstenite::tungstenite::Error>
        + Unpin
        + 'static;

    async fn connect(
        &self,
        url: &Url,
        headers: &aiperf_core::model::exchange::headers::HeaderList,
        client: &aiperf_core::transport_http_wire::config::ClientConfig,
        websocket: WebSocketConfig,
        clock: Rc<dyn Clock>,
        deadline_ns: Option<i64>,
    ) -> std::result::Result<Self::Socket, ConnectFailure>;
}

/// The production provider: the crate's own TCP/TLS/proxy dial and upgrade.
pub struct TcpSocketProvider {
    /// One resolver per sink. The cache lives in the resolver, so a fresh
    /// instance per dial would discard it and make the configured DNS cache
    /// policy ineffective for this transport.
    resolver: aiperf_core::transport_sdk::resolver::CachingDnsResolver,
}

impl TcpSocketProvider {
    fn new() -> Self {
        Self {
            resolver: aiperf_core::transport_sdk::resolver::CachingDnsResolver::default(),
        }
    }
}

#[async_trait(?Send)]
impl SocketProvider for TcpSocketProvider {
    type Socket = WebSocket;

    async fn connect(
        &self,
        url: &Url,
        headers: &aiperf_core::model::exchange::headers::HeaderList,
        client: &aiperf_core::transport_http_wire::config::ClientConfig,
        websocket: WebSocketConfig,
        clock: Rc<dyn Clock>,
        deadline_ns: Option<i64>,
    ) -> std::result::Result<Self::Socket, ConnectFailure> {
        connect(
            url,
            headers,
            client,
            websocket,
            clock,
            deadline_ns,
            &self.resolver,
        )
        .await
    }
}

/// The result of partitioning the idle cache: an optionally reusable socket
/// and every socket that must be closed.
type CachedPartition<S> = (Option<CachedSocket<S>>, Vec<CachedSocket<S>>);

struct CachedSocket<S> {
    affinity_key: Option<String>,
    url: String,
    headers: aiperf_core::model::exchange::headers::HeaderList,
    connected_ns: i64,
    retained_ns: i64,
    socket: S,
}

struct CheckedOutSocket<S> {
    socket: S,
    connected_ns: i64,
    has_affinity_state: bool,
    is_reused: bool,
}

/// Retire a final turn's continuation on every return, including errors and
/// cancellation while awaiting admission. Non-final turns retain live chaining.
struct FinalContinuationCleanup<'a> {
    response_ids: &'a RefCell<BTreeMap<String, ResponsesContinuationHead>>,
    affinity_key: Option<&'a str>,
}

impl Drop for FinalContinuationCleanup<'_> {
    fn drop(&mut self) {
        if let Some(key) = self.affinity_key {
            self.response_ids.borrow_mut().remove(key);
        }
    }
}

struct AffinityGateCleanup<'a> {
    gates: &'a RefCell<BTreeMap<String, Rc<Semaphore>>>,
    affinity_key: &'a str,
    gate: Rc<Semaphore>,
}

impl Drop for AffinityGateCleanup<'_> {
    fn drop(&mut self) {
        let mut gates = self.gates.borrow_mut();
        let is_current = gates
            .get(self.affinity_key)
            .is_some_and(|current| Rc::ptr_eq(current, &self.gate));
        // Map + dispatch local + cleanup guard. Any waiter owns another handle.
        if is_current && Rc::strong_count(&self.gate) == 3 {
            gates.remove(self.affinity_key);
        }
    }
}

/// Native WebSocket execution factory with immutable per-run policy.
#[derive(Clone, Debug)]
pub struct WebSocketExecutionFactory {
    config: WebSocketTransportConfig,
    client: aiperf_core::transport_http_wire::config::ClientConfig,
}

/// Registry execution binding for native WebSocket endpoint dialects.
#[derive(Clone, Debug)]
pub struct WebSocketNativeExecution {
    config: WebSocketTransportConfig,
}

impl WebSocketNativeExecution {
    /// Construct one binding from the validated registered config.
    pub fn new(config: WebSocketTransportConfig) -> Self {
        Self { config }
    }
}

impl NativeTransportExecution for WebSocketNativeExecution {
    fn executor_factory(&self) -> Arc<dyn RequestExecutorFactory> {
        Arc::new(WebSocketExecutionFactory {
            config: self.config.clone(),
            client: aiperf_core::transport_http_wire::config::ClientConfig::default(),
        })
    }

    fn executor_factory_for_endpoint(
        &self,
        profile: Option<&aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2>,
    ) -> Arc<dyn RequestExecutorFactory> {
        Arc::new(WebSocketExecutionFactory {
            config: self.config.clone(),
            client: profile.map_or_else(
                aiperf_core::transport_http_wire::config::ClientConfig::default,
                |profile| profile.client.clone(),
            ),
        })
    }

    fn request_materializer(&self) -> Arc<dyn aiperf_workloads::dataset::RequestMaterializer> {
        Arc::new(aiperf_workloads::dataset::WsRequestMaterializer)
    }

    fn readiness_enabled(&self) -> bool {
        false
    }

    fn build_graph_dispatcher(
        &self,
        _clock: Rc<dyn Clock>,
        _run_origin_ns: i64,
        _urls: &[String],
        _model: &str,
        _token_accounting: Option<RecordTokenAccounting>,
        _transport_policy: crate::request::turn_execution::ExecutionTransportPolicy,
        _content_server_base: Option<std::sync::Arc<str>>,
        _endpoints: Rc<aiperf_core::endpoints::PreparedEndpointTable>,
    ) -> Result<Rc<dyn aiperf_core::request_execution::dispatch::Dispatcher>> {
        anyhow::bail!("websocket transport does not support graph execution")
    }

    fn graph_transport_label(&self) -> &'static str {
        "websocket"
    }

    fn validate_run(&self, run: &BenchmarkRun, context: &EndpointProfileSet<'_>) -> Result<()> {
        ensure!(
            !aiperf_workloads::input::execution_input::has_enabled_telemetry_sidecar_policy(run),
            "websocket execution does not support enabled telemetry sidecar policies"
        );
        ensure!(
            run.cfg
                .artifacts
                .as_ref()
                .is_none_or(|artifacts| !artifacts.trace),
            "websocket execution does not support HTTP trace artifacts"
        );
        for (profile_id, profile) in context.endpoint_profiles() {
            let capabilities = context
                .endpoint_registry()
                .resolve_factory(&profile.endpoint_id)?
                .websocket_capabilities()
                .ok_or_else(|| {
                    anyhow!(
                        "websocket endpoint profile {profile_id:?} selected endpoint {:?} without websocket capabilities",
                        profile.endpoint_id
                    )
                })?;
            ensure!(
                matches!(
                    capabilities.connection_model,
                    WebSocketConnectionModel::TurnSerialized | WebSocketConnectionModel::Duplex
                ),
                "websocket endpoint profile {profile_id:?} selected an unsupported connection model"
            );
            ensure!(
                self.config.fallback == WebSocketFallback::Disabled
                    || capabilities.supports_http_sse_fallback,
                "websocket endpoint profile {profile_id:?} does not register an HTTP/SSE fallback"
            );
            ensure!(
                !profile.config.urls.is_empty(),
                "websocket endpoint profile {profile_id:?} has no URL"
            );
            for url in &profile.config.urls {
                let parsed = Url::parse(url).with_context(|| {
                    format!("parsing websocket endpoint profile {profile_id:?} URL")
                })?;
                ensure!(
                    matches!(parsed.scheme(), "ws" | "wss"),
                    "websocket endpoint profile {profile_id:?} requires ws:// or wss:// URLs, got {:?}",
                    aiperf_core::model::exchange::redact::redact_url(url)
                );
            }
            if profile.client.uds_path.is_some() {
                ensure!(
                    cfg!(unix),
                    "websocket endpoint profile {profile_id:?} configures UDS on an unsupported platform"
                );
                ensure!(
                    !profile.config.urls.iter().any(|url| {
                        Url::parse(url)
                            .is_ok_and(|parsed| parsed.scheme().eq_ignore_ascii_case("wss"))
                    }),
                    "websocket endpoint profile {profile_id:?} configures WSS over unsupported UDS transport"
                );
                ensure!(
                    profile.client.proxy.is_none(),
                    "websocket endpoint profile {profile_id:?} configures a proxy with unsupported UDS transport"
                );
            }
            ensure!(
                profile.config.wait_for_model_timeout <= 0.0,
                "websocket endpoint profile {profile_id:?} enables unsupported readiness retries"
            );
        }
        Ok(())
    }

    fn run_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::from([("transport".to_owned(), "websocket".to_owned())])
    }
}

impl RequestExecutorFactory for WebSocketExecutionFactory {
    fn build(&self, config: ExecutionBackendConfig) -> Result<Rc<dyn RequestExecutor>> {
        ensure!(
            config.prepared_endpoints.is_some(),
            "native websocket execution requires prepared endpoints"
        );
        let workers = config.workers;
        let clock = config.coordinator_clock.clone();
        let anchor = config.real_clock_anchor;
        let labels = config.worker_labels.clone();
        build_native(
            WebSocketSinkBuilder::from_config(&config, self.config.clone(), self.client.clone())?,
            workers,
            clock,
            anchor,
            labels,
        )
    }
}

pub struct WebSocketSinkBuilder {
    base_urls: Vec<String>,
    model: String,
    transport: crate::transports::http::sink::TransportSinkConfig,
    endpoints: Arc<dyn PreparedEndpointTableFactory>,
    config: WebSocketTransportConfig,
    capture_raw: bool,
    token_accounting: Option<RecordTokenAccounting>,
    credit_materializer: Option<Arc<dyn CreditMaterializerFactory>>,
}

impl WebSocketSinkBuilder {
    fn from_config(
        config: &ExecutionBackendConfig,
        websocket: WebSocketTransportConfig,
        client: aiperf_core::transport_http_wire::config::ClientConfig,
    ) -> Result<Self> {
        Ok(Self {
            base_urls: config.base_urls.clone(),
            model: config.model.clone(),
            transport: websocket_http_sink_config(&config.transport, client),
            endpoints: config
                .prepared_endpoints
                .clone()
                .ok_or_else(|| anyhow!("native websocket execution requires prepared endpoints"))?,
            config: websocket,
            capture_raw: config.transport.raw_capture,
            token_accounting: config.token_accounting.clone(),
            credit_materializer: config.credit_materializer.clone(),
        })
    }
}

fn websocket_http_sink_config(
    policy: &crate::request::turn_execution::ExecutionTransportPolicy,
    client: aiperf_core::transport_http_wire::config::ClientConfig,
) -> crate::transports::http::sink::TransportSinkConfig {
    crate::request::turn_execution::http_sink_config_with_client(policy, client)
}

impl ExecutionSinkBuilder for WebSocketSinkBuilder {
    type Sink = WebSocketTransportSink;

    fn label(&self) -> &'static str {
        "websocket"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, _worker_id: usize) -> Result<Self::Sink> {
        WebSocketTransportSink::new(
            clock,
            self.base_urls.clone(),
            self.model.clone(),
            self.transport.clone(),
            self.config.clone(),
            self.endpoints.prepare_worker()?,
            self.capture_raw,
            self.token_accounting.clone(),
        )
    }

    fn build_credit_materializer(&self) -> Result<Option<Box<dyn CreditMaterializer>>> {
        let Some(credit_materializer) = &self.credit_materializer else {
            return Ok(None);
        };
        Ok(Some(credit_materializer.build_worker()?))
    }
}

/// Worker-local pool. A semaphore bounds concurrent operations; a checked-out
/// socket is absent from `idle` and therefore carries exactly one operation.
pub struct WebSocketTransportSink<P: SocketProvider = TcpSocketProvider> {
    clock: Rc<dyn Clock>,
    /// How this sink obtains a socket. Defaults to the production TCP dial;
    /// a deterministic test substitutes an in-memory pair.
    provider: P,
    base_urls: Vec<String>,
    model: String,
    transport: crate::transports::http::sink::TransportSinkConfig,
    config: WebSocketTransportConfig,
    endpoints: Rc<aiperf_core::endpoints::PreparedEndpointTable>,
    idle: RefCell<Vec<CachedSocket<P::Socket>>>,
    affinity_gates: RefCell<BTreeMap<String, Rc<Semaphore>>>,
    slots: Semaphore,
    fallback: Option<crate::transports::http::sink::TransportSink>,
    start_ns: Cell<i64>,
    capture_raw: bool,
    token_accounting: Option<RecordTokenAccounting>,
    max_write_buffer_size: usize,
    /// session affinity key → last completed Responses chain head, stored so
    /// continuation survives socket rotation or quiescence-poisoned checkout.
    last_response_id: RefCell<BTreeMap<String, ResponsesContinuationHead>>,
}

/// Worker-local Responses chain head for one affinity key.
///
/// Mirrors the HTTP sink's `ResponsesContinuation::Head`: the completed
/// response id plus the oracle's per-response
/// `stored_history_has_system_prompt` flag, recorded next to the id on success
/// only because the response being chained onto is the one whose served
/// history the flag describes.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ResponsesContinuationHead {
    /// The completed response id this chain continues; `None` when the
    /// completed response carried no id, so only the prompt is retained.
    response_id: Option<String>,
    /// Whether the served history holds the verbatim system prompt as an
    /// input item. `instructions` is not carried across
    /// `previous_response_id` but stored input items are, so a chained turn
    /// onto such a head must not resend the prompt.
    system_prompt_in_stored_history: bool,
    /// Configured prompt retained for a later authored chain switch.
    system_prompt: Option<Bytes>,
}

impl WebSocketTransportSink<TcpSocketProvider> {
    /// Build a sink dialing real sockets. Every production call site.
    #[allow(clippy::too_many_arguments)]
    fn new(
        clock: Rc<dyn Clock>,
        base_urls: Vec<String>,
        model: String,
        transport: crate::transports::http::sink::TransportSinkConfig,
        config: WebSocketTransportConfig,
        endpoints: aiperf_core::endpoints::PreparedEndpointTable,
        capture_raw: bool,
        token_accounting: Option<RecordTokenAccounting>,
    ) -> Result<Self> {
        // Prime trust during setup, as `HttpTransport` construction does, not
        // inside the first measured `wss` connect: the first native store load
        // is blocking file I/O.
        if transport.client.ssl_verify
            && transport.client.needs_trust_priming
            && transport.client.prepared_tls.is_none()
        {
            aiperf_core::transport_sdk::tls::native_root_cert_store();
        }
        Self::with_provider(
            TcpSocketProvider::new(),
            clock,
            base_urls,
            model,
            transport,
            config,
            endpoints,
            capture_raw,
            token_accounting,
        )
    }
}

impl<P: SocketProvider> WebSocketTransportSink<P> {
    /// Build a sink obtaining sockets through an injected provider.
    #[allow(clippy::too_many_arguments)]
    fn with_provider(
        provider: P,
        clock: Rc<dyn Clock>,
        base_urls: Vec<String>,
        model: String,
        transport: crate::transports::http::sink::TransportSinkConfig,
        config: WebSocketTransportConfig,
        endpoints: aiperf_core::endpoints::PreparedEndpointTable,
        capture_raw: bool,
        token_accounting: Option<RecordTokenAccounting>,
    ) -> Result<Self> {
        ensure!(!base_urls.is_empty(), "websocket execution requires a URL");
        let config = config.validate()?;
        let max_write_buffer_size = config
            .max_queued_bytes
            .checked_add(WEBSOCKET_WRITER_RESERVE_BYTES)
            .ok_or_else(|| anyhow!("websocket writer capacity overflowed after validation"))?;
        ensure!(
            transport.client.max_connections_per_origin > 0,
            "websocket connection limit must be positive"
        );
        let endpoints = Rc::new(endpoints);
        let fallback = if config.fallback == WebSocketFallback::HttpSse {
            let fallback_urls = base_urls
                .iter()
                .map(|url| websocket_fallback_url(url))
                .collect::<Result<Vec<_>>>()?;
            let fallback = crate::transports::http::sink::TransportSink::new_multi_configured(
                clock.clone(),
                0,
                &fallback_urls,
                model.clone(),
                transport.clone(),
            )?
            // The shared prepared table still carries the authored `ws(s)://`
            // URLs; the fallback must resolve its requests against the
            // translated origins instead of mangling the authored scheme
            // into `http://ws://…`.
            .with_prefer_default_base_urls()
            .with_prepared_endpoints(endpoints.clone());
            Some(fallback.with_optional_token_accounting(token_accounting.clone()))
        } else {
            None
        };
        let slot_count = transport.client.max_connections_per_origin;
        Ok(Self {
            provider,
            clock,
            base_urls,
            model,
            transport,
            config,
            max_write_buffer_size,
            endpoints,
            idle: RefCell::new(Vec::with_capacity(slot_count)),
            affinity_gates: RefCell::new(BTreeMap::new()),
            slots: Semaphore::new(slot_count),
            fallback,
            start_ns: Cell::new(0),
            capture_raw,
            token_accounting,
            last_response_id: RefCell::new(BTreeMap::new()),
        })
    }

    fn selected_url(
        &self,
        index: Option<u32>,
        endpoint_path: Option<&str>,
        parameters: &aiperf_core::model::exchange::query::QueryParams,
    ) -> Result<Url> {
        let selected_index = index.unwrap_or(0) as usize;
        let base = self.base_urls.get(selected_index).ok_or_else(|| {
            anyhow!(
                "websocket URL index {selected_index} is outside {} configured URLs",
                self.base_urls.len()
            )
        })?;
        let mut selected = match endpoint_path {
            None => Url::parse(base),
            Some(path) if path.starts_with('/') => {
                let mut selected = Url::parse(base)?;
                let base_path = selected.path().trim_end_matches('/');
                let path = path.replace("{model_name}", &self.model);
                let joined = aiperf_core::transport_http_wire::transport::url::dedup_path_overlap(
                    base_path,
                    path.trim_start_matches('/'),
                );
                selected.set_path(&joined);
                Ok(selected)
            }
            Some(url) if Url::parse(url).is_ok() => Url::parse(url),
            Some(value) => {
                anyhow::bail!(
                    "websocket endpoint target {:?} must be an absolute path or URL",
                    aiperf_core::model::exchange::redact::redact_url(value)
                )
            }
        }
        .with_context(|| {
            format!(
                "parsing websocket endpoint URL for base {:?}",
                aiperf_core::model::exchange::redact::redact_url(base)
            )
        })?;
        ensure!(
            matches!(selected.scheme(), "ws" | "wss"),
            "websocket endpoint URL requires ws:// or wss://, got {:?}",
            aiperf_core::model::exchange::redact::redact_url(selected.as_str())
        );
        // A fragment is client-side only and must never enter the Upgrade
        // request target. Query construction otherwise shares HTTP dispatch's
        // exact duplicate, ordering, override, and escaping behavior.
        selected.set_fragment(None);
        aiperf_core::transport_http_wire::transport::url::merge_query_params(
            &mut selected,
            parameters,
        );
        Ok(selected)
    }

    fn websocket_config(&self) -> WebSocketConfig {
        WebSocketConfig::default()
            .max_message_size(Some(self.config.max_message_bytes))
            .max_frame_size(Some(self.config.max_frame_bytes))
            .write_buffer_size(
                self.config
                    .max_queued_bytes
                    .saturating_sub(1)
                    .min(128 * 1024),
            )
            .max_write_buffer_size(self.max_write_buffer_size)
    }

    fn take_cached(
        &self,
        affinity_key: &str,
        url: &str,
        headers: &aiperf_core::model::exchange::headers::HeaderList,
        now_ns: i64,
        allow_reuse: bool,
    ) -> CachedPartition<P::Socket> {
        let mut idle = self.idle.borrow_mut();
        let keepalive_ns = self.transport.client.keepalive_ns;
        let mut expired = Vec::new();
        let mut index = 0;
        while index < idle.len() {
            let is_expired = now_ns.saturating_sub(idle[index].connected_ns) >= SOCKET_ROTATION_NS
                || keepalive_ns
                    .is_some_and(|limit| now_ns.saturating_sub(idle[index].retained_ns) >= limit);
            if is_expired {
                expired.push(idle.swap_remove(index));
            } else {
                index += 1;
            }
        }
        let cached =
            if !allow_reuse || self.transport.connection_reuse == ConnectionReuseStrategy::Never {
                None
            } else {
                idle.iter()
                    .position(|cached| {
                        cached.affinity_key.as_deref() == Some(affinity_key)
                            && cached.url == url
                            && cached.headers == *headers
                    })
                    .or_else(|| {
                        idle.iter().position(|cached| {
                            cached.affinity_key.is_none()
                                && cached.url == url
                                && cached.headers == *headers
                        })
                    })
                    .map(|index| idle.swap_remove(index))
            };
        if cached.is_none()
            && socket_pool_requires_eviction(idle.len(), self.slots.available_permits())
        {
            let least_recent = idle
                .iter()
                .enumerate()
                .min_by_key(|(_, cached)| cached.retained_ns)
                .map(|(index, _)| index)
                .unwrap_or(0);
            expired.push(idle.swap_remove(least_recent));
        }
        (cached, expired)
    }

    async fn checkout(
        &self,
        affinity_key: &str,
        url: &Url,
        headers: &aiperf_core::model::exchange::headers::HeaderList,
        deadline_ns: Option<i64>,
        allow_reuse: bool,
    ) -> Result<CheckedOutSocket<P::Socket>, ConnectFailure> {
        let now_ns = self.clock.now_ns();
        let (cached, expired) =
            self.take_cached(affinity_key, url.as_str(), headers, now_ns, allow_reuse);
        for cached in expired {
            close_socket(cached.socket, self.clock.clone(), deadline_ns).await;
        }
        if let Some(cached) = cached {
            let has_affinity_state = cached.affinity_key.as_deref() == Some(affinity_key);
            return Ok(CheckedOutSocket {
                socket: cached.socket,
                connected_ns: cached.connected_ns,
                has_affinity_state,
                is_reused: true,
            });
        }
        let socket = self
            .provider
            .connect(
                url,
                headers,
                &self.transport.client,
                self.websocket_config(),
                self.clock.clone(),
                deadline_ns,
            )
            .await?;
        Ok(CheckedOutSocket {
            socket,
            connected_ns: self.clock.now_ns(),
            has_affinity_state: false,
            is_reused: false,
        })
    }

    fn affinity_gate(&self, affinity_key: &str) -> Rc<Semaphore> {
        self.affinity_gates
            .borrow_mut()
            .entry(affinity_key.to_owned())
            .or_insert_with(|| Rc::new(Semaphore::new(1)))
            .clone()
    }

    fn validate_endpoint(
        &self,
        turn: &PreparedTurn,
    ) -> Result<(
        Arc<dyn aiperf_core::endpoints::PreparedEndpoint>,
        WebSocketCapabilities,
    )> {
        let PreparedEndpointBinding::Prepared(reference) = &turn.endpoint;
        let endpoint = self.endpoints.get_shared(reference.key)?;
        ensure!(
            endpoint.descriptor().id == reference.endpoint_id.as_str(),
            "prepared endpoint key {} resolved to {:?}, expected {:?}",
            reference.key.index(),
            endpoint.descriptor().id,
            reference.endpoint_id.as_str()
        );
        let capabilities = endpoint.websocket_capabilities().ok_or_else(|| {
            anyhow!(
                "websocket execution requires registered capabilities, got endpoint {:?}",
                endpoint.descriptor().id
            )
        })?;
        Ok((endpoint, capabilities))
    }

    async fn dispatch_inner(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let _continuation_cleanup = FinalContinuationCleanup {
            response_ids: &self.last_response_id,
            affinity_key: turn
                .request
                .is_final_turn
                .then_some(turn.runtime_session_id.as_str()),
        };
        report.data_policy = Some(turn.data_policy);
        let PreparedEndpointBinding::Prepared(reference) = &turn.endpoint;
        report.prepared_endpoint = Some(reference.clone());
        if !turn.data_policy.retain_raw_exchange() || !turn.data_policy.allow_content_diagnostics()
        {
            let _ = prove_ws_preparation_absence(
                report,
                observer_relative_ns(self.clock.now_ns(), self.start_ns.get()),
            );
            anyhow::bail!(
                "websocket ordinary dispatch does not support restricted transient content"
            );
        }
        report.begin_response_capture()?;
        let (accounting_endpoint, capabilities) = match self.validate_endpoint(&turn) {
            Ok(prepared) => prepared,
            Err(error) => {
                prove_ws_preparation_absence(
                    report,
                    observer_relative_ns(self.clock.now_ns(), self.start_ns.get()),
                )?;
                return Err(error);
            }
        };
        let endpoint = accounting_endpoint.as_ref();
        let effective_correlation = self.config.correlation.unwrap_or(capabilities.correlation);
        if self
            .config
            .correlation
            .is_some_and(|override_| override_ != capabilities.correlation)
        {
            tracing::debug!(
                component = "websocket",
                config = ?self.config.correlation,
                endpoint = ?capabilities.correlation,
                "config correlation override differs from endpoint declaration"
            );
        }
        let prepared_operation = match turn.request.body.as_ref() {
            Some(RequestBody::WebSocket(operation)) => operation.clone(),
            _ => {
                prove_ws_preparation_absence(
                    report,
                    observer_relative_ns(self.clock.now_ns(), self.start_ns.get()),
                )?;
                anyhow::bail!("websocket execution requires a prepared websocket operation");
            }
        };
        if self.capture_raw && report.demand.raw_exchange {
            let request_payload = match prepared_operation.to_artifact_bytes() {
                Ok(payload) => payload,
                Err(error) => {
                    prove_ws_preparation_absence(
                        report,
                        observer_relative_ns(self.clock.now_ns(), self.start_ns.get()),
                    )?;
                    return Err(error.into());
                }
            };
            report.capture_exchange(RawRequestExchange {
                request_payload,
                record: RequestRecord {
                    request_headers: aiperf_core::model::exchange::redact::redact_header_map(
                        turn.request.headers.iter(),
                    ),
                    ..RequestRecord::started(self.clock.now_ns())
                },
            })?;
        }
        report.counts = self
            .token_accounting
            .as_ref()
            .and_then(|accounting| {
                Self::count_operation_input(
                    self.clock.as_ref(),
                    accounting,
                    &turn.request,
                    &prepared_operation,
                    accounting_endpoint.clone(),
                )
            })
            .map_or(
                RequestTokenCounts::NotRequested,
                RequestTokenCounts::Pending,
            );
        let fallback_turn = if self.config.fallback == WebSocketFallback::HttpSse {
            capabilities
                .supports_http_sse_fallback
                .then(|| prepared_operation.http_sse_fallback_body())
                .flatten()
                .map(|body| {
                    let mut fallback = turn.clone();
                    fallback.request.body = Some(RequestBody::wire(body.clone()));
                    fallback
                })
        } else {
            None
        };
        let affinity_key = turn.runtime_session_id.clone();
        let allows_response_chaining = turn.allows_response_chaining;
        let mut request = turn.request;
        let url = match self.selected_url(
            request.url_index,
            request.endpoint_path.as_deref(),
            &request.parameters,
        ) {
            Ok(url) => url,
            Err(error) => {
                prove_ws_before_wire_error(
                    report,
                    observer_relative_ns(self.clock.now_ns(), self.start_ns.get()),
                )?;
                return Err(error);
            }
        };
        // URL-embedded credentials attach to the upgrade from the URL actually
        // selected — raw authored text, so the `:@` marker the url crate
        // discards still derives, and an absolute-URL override
        // derives from its own userinfo, never the base list's. The ws upgrade
        // is outside the HTTP binding seam; with format_headers validate-only,
        // without this derivation the upgrade goes out unauthenticated on
        // credentialed ws URLs. Explicit auth (SigV4) owns credentialing.
        if endpoint.config().as_raw().auth_type.is_none() {
            let auth_source = match request.endpoint_path.as_deref() {
                Some(absolute) if !absolute.starts_with('/') && Url::parse(absolute).is_ok() => {
                    Some(absolute)
                }
                _ => self
                    .base_urls
                    .get(request.url_index.unwrap_or(0) as usize)
                    .map(String::as_str),
            };
            let authorization = match aiperf_core::transport_sdk::url_auth::raw_url_userinfo_basic(
                auth_source.unwrap_or(""),
            ) {
                Ok(authorization) => authorization,
                Err(error) => {
                    prove_ws_before_wire_error(
                        report,
                        observer_relative_ns(self.clock.now_ns(), self.start_ns.get()),
                    )?;
                    return Err(anyhow!(error.message));
                }
            };
            if let Some(authorization) = authorization {
                // Materialization refused an authored Authorization over URL
                // credentials; one still present here means a bypassed seam —
                // fail closed rather than silently prefer one source.
                if request
                    .headers
                    .keys()
                    .any(|name| name.eq_ignore_ascii_case("authorization"))
                {
                    prove_ws_before_wire_error(
                        report,
                        observer_relative_ns(self.clock.now_ns(), self.start_ns.get()),
                    )?;
                    anyhow::bail!(
                        "Cannot combine AUTHORIZATION header with AUTH argument or credentials encoded in URL"
                    );
                }
                request
                    .headers
                    .insert("Authorization".to_string(), authorization);
            }
        }
        let start_ns = self.clock.now_ns();
        report.native_response = Some(NativeResponseMetadata {
            start_ns: Some(start_ns),
            ..NativeResponseMetadata::default()
        });
        let route = ObservedTransportRoute {
            actual_route: TransportRoute::Websocket,
            fallback_reason: None,
        };
        report.transport_route = Some(route);
        observer.on_transport_route(request.uuid, route);
        let deadline_ns = self
            .transport
            .client
            .total_timeout_ns
            .and_then(|timeout_ns| start_ns.checked_add(timeout_ns));
        let mut unretained_record = RequestRecord::started(start_ns);
        unretained_record.request_headers =
            aiperf_core::model::exchange::redact::redact_header_map(request.headers.iter());
        // Detect `generate: false` from the request body — a prewarm performs no
        // inference and must be excluded from every aggregate.
        if let Some(projection) = prepared_operation.input_projection()
            && let Ok(body) = serde_json::from_slice::<serde_json::Value>(projection)
            && body.get("generate") == Some(&serde_json::Value::Bool(false))
        {
            unretained_record.is_prewarm = true;
        }
        if let Some(exchange) = report.exchange_mut() {
            exchange.record = std::mem::take(&mut unretained_record);
        }
        let affinity_gate = self.affinity_gate(&affinity_key);
        let _gate_cleanup = AffinityGateCleanup {
            gates: &self.affinity_gates,
            affinity_key: &affinity_key,
            gate: affinity_gate.clone(),
        };
        let _affinity =
            match acquire_before_deadline(affinity_gate.as_ref(), self.clock.clone(), deadline_ns)
                .await
            {
                Ok(permit) => permit,
                Err(error) => {
                    self.freeze_failed_operation(report)?;
                    self.account_available_operation_input(
                        &request,
                        &prepared_operation,
                        accounting_endpoint.clone(),
                        report,
                    )?;
                    return Err(error);
                }
            };
        let _slot =
            match acquire_before_deadline(&self.slots, self.clock.clone(), deadline_ns).await {
                Ok(permit) => permit,
                Err(error) => {
                    self.freeze_failed_operation(report)?;
                    self.account_available_operation_input(
                        &request,
                        &prepared_operation,
                        accounting_endpoint.clone(),
                        report,
                    )?;
                    return Err(error);
                }
            };
        // Schedule admission — the slot acquisition above is the admit gate,
        // matching the HTTP/gRPC pattern of admitting once the pool slot is
        // held and before the operation reaches the wire.
        observer.on_admit(
            request.uuid,
            observer_relative_ns(self.clock.now_ns(), self.start_ns.get()),
            0,
        );
        if !prepared_operation
            .messages()
            .iter()
            .all(|message| message.opcode() == capabilities.application_opcode)
        {
            prove_ws_before_wire_error(
                report,
                observer_relative_ns(self.clock.now_ns(), self.start_ns.get()),
            )?;
            anyhow::bail!(
                "websocket endpoint {:?} prepared an unregistered application opcode",
                endpoint.descriptor().id
            );
        }
        let operation_id = format!("{}:0", request.uuid);
        let base_correlated = match correlate_operation(
            &prepared_operation,
            capabilities.dialect,
            &operation_id,
            effective_correlation,
        ) {
            Ok(correlated) => correlated,
            Err(error) => {
                return self.failed_dispatch_result(
                    &request,
                    &prepared_operation,
                    take_ws_record(report, &mut unretained_record),
                    accounting_endpoint.clone(),
                    start_ns,
                    AttemptFailure::protocol(error),
                    report,
                );
            }
        };
        let allow_reuse = base_correlated.correlation().supports_reused_socket();
        if capabilities.dialect == WebSocketDialect::Realtime
            && prepared_operation.requires_affinity_state()
            && !allow_reuse
        {
            let failure = anyhow!(
                "Realtime continuation cannot be safely correlated on its affinity-owned socket"
            );
            return self.failed_dispatch_result(
                &request,
                &prepared_operation,
                take_ws_record(report, &mut unretained_record),
                accounting_endpoint.clone(),
                start_ns,
                AttemptFailure::protocol(failure),
                report,
            );
        }
        let checked_out = match self
            .checkout(
                &affinity_key,
                &url,
                &request.headers,
                deadline_ns,
                allow_reuse,
            )
            .await
        {
            Ok(value) => value,
            Err(error)
                if self.config.fallback == WebSocketFallback::HttpSse
                    && fallback_turn.is_some()
                    && error.fallback_reason().is_some() =>
            {
                let reason = error
                    .fallback_reason()
                    .ok_or_else(|| anyhow!("fallback failure lost its stable reason"))?;
                let route = ObservedTransportRoute {
                    actual_route: TransportRoute::HttpSse,
                    fallback_reason: Some(transport_fallback_reason(reason)),
                };
                report.transport_route = Some(route);
                observer.on_transport_route(request.uuid, route);
                tracing::debug!(
                    component = "websocket",
                    fallback_reason = reason.as_str(),
                    error = %error,
                    "using declared HTTP/SSE fallback"
                );
                let fallback = self
                    .fallback
                    .as_ref()
                    .ok_or_else(|| anyhow!("websocket fallback sink was not prepared"))?;
                let turn = fallback_turn
                    .clone()
                    .ok_or_else(|| anyhow!("fallback body was not prepared"))?;
                return dispatch_fallback_before_deadline(
                    fallback,
                    turn,
                    observer,
                    on_first_token,
                    self.clock.clone(),
                    deadline_ns,
                    report,
                )
                .await;
            }
            Err(error) => {
                return self.failed_dispatch_result(
                    &request,
                    &prepared_operation,
                    take_ws_record(report, &mut unretained_record),
                    accounting_endpoint.clone(),
                    start_ns,
                    AttemptFailure::connect(error),
                    report,
                );
            }
        };
        ws_record(report, &mut unretained_record).status = Some(101);
        // Quiescence poisoning under None: inspect a reused socket once. A frame
        // already waiting arrived after the prior terminal and before this
        // response.create, so close the socket and retry fresh.
        let mut socket = checked_out.socket;
        let mut connected_ns = checked_out.connected_ns;
        let mut is_reused = checked_out.is_reused;
        let mut has_affinity_state = checked_out.has_affinity_state;
        // Verbatim contexts retain socket affinity, not server-side live history.
        let continuation = if allows_response_chaining {
            self.last_response_id
                .borrow()
                .get(&affinity_key)
                .filter(|_| has_affinity_state)
                .cloned()
        } else {
            self.last_response_id.borrow_mut().remove(&affinity_key);
            None
        };
        if is_reused && effective_correlation == WebSocketCorrelation::None {
            let poisoned = poll_fn(|context| {
                Poll::Ready(match Pin::new(&mut socket).poll_next(context) {
                    Poll::Ready(frame) => frame,
                    Poll::Pending => None,
                })
            })
            .await;
            if poisoned.is_some() {
                tracing::debug!(
                    component = "websocket",
                    correlation = ?WebSocketCorrelation::None,
                    affinity = %affinity_key,
                    "quiescence poisoned: pooled socket carried a stale frame; closing and retrying fresh"
                );
                close_socket(socket, self.clock.clone(), deadline_ns).await;
                match self
                    .checkout_fresh(&url, &request.headers, deadline_ns)
                    .await
                {
                    Ok((new_socket, ns)) => {
                        socket = new_socket;
                        connected_ns = ns;
                        is_reused = false;
                        has_affinity_state = false;
                    }
                    Err(error) => {
                        return self.failed_dispatch_result(
                            &request,
                            &prepared_operation,
                            take_ws_record(report, &mut unretained_record),
                            accounting_endpoint.clone(),
                            start_ns,
                            AttemptFailure::connect(error),
                            report,
                        );
                    }
                };
            }
        }
        if capabilities.dialect == WebSocketDialect::Realtime
            && prepared_operation.requires_affinity_state()
            && !has_affinity_state
        {
            let result = self.failed_dispatch_result(
                &request,
                &prepared_operation,
                take_ws_record(report, &mut unretained_record),
                accounting_endpoint.clone(),
                start_ns,
                AttemptFailure::protocol(anyhow!(
                    "Realtime continuation lost its affinity-owned socket"
                )),
                report,
            );
            close_socket(socket, self.clock.clone(), deadline_ns).await;
            return result;
        }
        // Whether the served history of this turn's response holds the verbatim
        // system prompt as an input item, recorded beside the continuation
        // head. A chained turn carries the predecessor's value forward; the
        // commit then re-reads the shipped body, because the endpoint (or a
        // compiled per-turn program) may have merged the prompt before the
        // transport saw it.
        let mut system_prompt_in_stored_history = false;
        let correlated = match capabilities.dialect {
            WebSocketDialect::Responses => {
                let automatic = continuation
                    .as_ref()
                    .filter(|_| has_affinity_state)
                    .and_then(|head| Some((head.response_id.as_deref()?, head)));
                let inherited_prompt = continuation
                    .as_ref()
                    .and_then(|head| head.system_prompt.clone());
                // Copy the operation only when an inherited prompt changes its
                // boundary; every other Responses dispatch borrows it.
                let prepared_operation = if let Some(boundary) = prepared_operation
                    .current_turn_boundary()
                    .filter(|boundary| boundary.historical_system_prompt.is_none())
                    && inherited_prompt.is_some()
                {
                    let mut boundary = boundary.clone();
                    boundary.historical_system_prompt = inherited_prompt;
                    std::borrow::Cow::Owned(
                        prepared_operation
                            .as_ref()
                            .clone()
                            .with_current_turn_boundary(boundary),
                    )
                } else {
                    std::borrow::Cow::Borrowed(prepared_operation.as_ref())
                };
                // A live automatic head wins over any authored
                // `previous_response_id`, including null (seed-and-progress).
                // Only a headless turn parses its measured
                // input for an authored id, whose served history is not known
                // to hold the prompt.
                let outgoing = if automatic.is_some() {
                    None
                } else {
                    prepared_operation
                        .messages()
                        .iter()
                        .find(|message| message.role() == PreparedWsMessageRole::MeasuredInput)
                        .and_then(|message| {
                            aiperf_core::transport_http_wire::responses::authored_previous_response_id(
                                message.payload(),
                            )
                        })
                };
                // The chained-onto id and whether its served history holds the
                // system prompt.
                let effective_head = match automatic {
                    Some((id, head)) => Some((id, head.system_prompt_in_stored_history)),
                    None => outgoing.as_deref().map(|id| (id, false)),
                };
                match effective_head {
                    Some((previous_response_id, stored_history_has_system_prompt)) => {
                        let Some(continued) = with_previous_response_id(
                            &prepared_operation,
                            previous_response_id,
                            stored_history_has_system_prompt,
                        ) else {
                            self.freeze_failed_operation(report)?;
                            close_socket(socket, self.clock.clone(), deadline_ns).await;
                            self.account_available_operation_input(
                                &request,
                                &prepared_operation,
                                accounting_endpoint.clone(),
                                report,
                            )?;
                            return Err(anyhow!(
                                "websocket continuation could not be injected into the prepared operation"
                            ));
                        };
                        system_prompt_in_stored_history = continued.system_prompt_in_stored_history;
                        let operation = continued.operation;
                        match correlate_operation(
                            &operation,
                            capabilities.dialect,
                            &operation_id,
                            effective_correlation,
                        ) {
                            Ok(correlated) => correlated,
                            Err(error) => {
                                let result = self.failed_dispatch_result(
                                    &request,
                                    &operation,
                                    take_ws_record(report, &mut unretained_record),
                                    accounting_endpoint.clone(),
                                    start_ns,
                                    AttemptFailure::protocol(error),
                                    report,
                                );
                                close_socket(socket, self.clock.clone(), deadline_ns).await;
                                return result;
                            }
                        }
                    }
                    None => base_correlated,
                }
            }
            WebSocketDialect::Realtime => base_correlated,
        };
        update_ws_request_payload(report, correlated.operation())?;
        // Correlation only rewrites the message envelopes; the input projection
        // that client token counting reads is carried over unchanged. When it is
        // literally the same body, pending accounting already pins these exact
        // input bytes. Replace the owner only when the actual projection changes;
        // neither case extracts or tokenizes before send.
        if let Some(accounting) = self.token_accounting.as_ref()
            && correlated.operation().input_projection() != prepared_operation.input_projection()
        {
            report.counts = Self::count_operation_input(
                self.clock.as_ref(),
                accounting,
                &request,
                correlated.operation(),
                accounting_endpoint.clone(),
            )
            .map_or(
                RequestTokenCounts::NotRequested,
                RequestTokenCounts::Pending,
            );
        }
        let attempt = self
            .run_attempt(
                socket,
                endpoint,
                correlated.operation(),
                correlated.correlation(),
                is_reused,
                &request,
                &mut unretained_record,
                report,
                observer,
                on_first_token,
                responses,
                capabilities.dialect,
                start_ns,
                deadline_ns,
                connected_ns,
            )
            .await;
        // Only the replay arm below actually dispatches an operation other than
        // `correlated`, so only it retains one by value. Copying the prepared
        // operation on the ordinary success path would allocate a fresh message
        // slice for every request to serve a value nothing reads.
        let mut replayed_operation: Option<PreparedWsOperation> = None;
        let completed = match attempt {
            Ok(completed) => completed,
            Err(failure) if capabilities.supports_full_history_replay && failure.can_retry => {
                // The replay sends full local history with no predecessor id,
                // so the response it produces starts a fresh chain: only the
                // body it actually ships decides whether that history holds
                // the prompt.
                system_prompt_in_stored_history = false;
                let replay = self.full_history_replay(
                    &request,
                    &prepared_operation,
                    accounting_endpoint.clone(),
                    report,
                )?;
                let correlated_replay = match correlate_operation(
                    &replay,
                    capabilities.dialect,
                    &format!("{}:1", request.uuid),
                    effective_correlation,
                ) {
                    Ok(correlated) => correlated,
                    Err(error) => {
                        return self.failed_dispatch_result(
                            &request,
                            &replay,
                            take_ws_record(report, &mut unretained_record),
                            accounting_endpoint.clone(),
                            start_ns,
                            AttemptFailure::protocol(error),
                            report,
                        );
                    }
                };
                tracing::debug!(component = "websocket", error = %failure.error, "retrying websocket operation before visible output");
                // Raw capture follows the winning-trial policy: an abandoned
                // replay-safe trial contributes neither receive timing nor
                // application messages to the retried exchange.
                reset_record_for_retry(ws_record(report, &mut unretained_record));
                let (socket, retry_connected_ns) = match self
                    .checkout_fresh(&url, &request.headers, deadline_ns)
                    .await
                {
                    Ok(fresh) => fresh,
                    Err(error)
                        if self.config.fallback == WebSocketFallback::HttpSse
                            && fallback_turn.is_some()
                            && error.fallback_reason().is_some() =>
                    {
                        let reason = error.fallback_reason().ok_or_else(|| {
                            anyhow!("retry fallback failure lost its stable reason")
                        })?;
                        let route = ObservedTransportRoute {
                            actual_route: TransportRoute::HttpSse,
                            fallback_reason: Some(transport_fallback_reason(reason)),
                        };
                        report.transport_route = Some(route);
                        observer.on_transport_route(request.uuid, route);
                        tracing::debug!(
                            component = "websocket",
                            fallback_reason = reason.as_str(),
                            error = %error,
                            "using declared HTTP/SSE fallback after a replay-safe socket failure"
                        );
                        let fallback = self
                            .fallback
                            .as_ref()
                            .ok_or_else(|| anyhow!("websocket fallback sink was not prepared"))?;
                        let turn = fallback_turn
                            .clone()
                            .ok_or_else(|| anyhow!("fallback body was not prepared"))?;
                        return dispatch_fallback_before_deadline(
                            fallback,
                            turn,
                            observer,
                            on_first_token,
                            self.clock.clone(),
                            deadline_ns,
                            report,
                        )
                        .await;
                    }
                    Err(error) => {
                        return self.failed_dispatch_result(
                            &request,
                            correlated_replay.operation(),
                            take_ws_record(report, &mut unretained_record),
                            accounting_endpoint.clone(),
                            start_ns,
                            AttemptFailure::connect(error),
                            report,
                        );
                    }
                };
                ws_record(report, &mut unretained_record).status = Some(101);
                update_ws_request_payload(report, correlated_replay.operation())?;
                if let Some(accounting) = self.token_accounting.as_ref() {
                    report.counts = Self::count_operation_input(
                        self.clock.as_ref(),
                        accounting,
                        &request,
                        correlated_replay.operation(),
                        accounting_endpoint.clone(),
                    )
                    .map_or(
                        RequestTokenCounts::NotRequested,
                        RequestTokenCounts::Pending,
                    );
                }
                let retry_attempt = self
                    .run_attempt(
                        socket,
                        endpoint,
                        correlated_replay.operation(),
                        correlated_replay.correlation(),
                        false,
                        &request,
                        &mut unretained_record,
                        report,
                        observer,
                        on_first_token,
                        responses,
                        capabilities.dialect,
                        start_ns,
                        deadline_ns,
                        retry_connected_ns,
                    )
                    .await;
                let completed = match retry_attempt {
                    Ok(completed) => completed,
                    Err(failure) => {
                        return self.failed_dispatch_result(
                            &request,
                            correlated_replay.operation(),
                            take_ws_record(report, &mut unretained_record),
                            accounting_endpoint.clone(),
                            start_ns,
                            failure,
                            report,
                        );
                    }
                };
                replayed_operation = Some(correlated_replay.operation().clone());
                completed
            }
            Err(failure) => {
                return self.failed_dispatch_result(
                    &request,
                    correlated.operation(),
                    take_ws_record(report, &mut unretained_record),
                    accounting_endpoint.clone(),
                    start_ns,
                    failure,
                    report,
                );
            }
        };
        // The operation that actually reached the wire: the correlated one, or
        // the rebuilt replay when that arm ran.
        let executed_operation = replayed_operation
            .as_ref()
            .unwrap_or_else(|| correlated.operation());
        let end_ns = self.clock.now_ns();
        if capabilities.supports_round_trip_metrics {
            observer
                .on_round_trip_metrics(request.uuid, completed.state.finish(completed.terminal));
        }
        if completed.tool_call_count > 0 || completed.tool_payload_tokens > 0 {
            observer.on_endpoint_metrics(
                request.uuid,
                aiperf_core::model::exchange::dispatch::ObservedEndpointMetrics {
                    tool_call_count: (completed.tool_call_count > 0)
                        .then_some(completed.tool_call_count),
                    tool_payload_tokens: (completed.tool_payload_tokens > 0)
                        .then_some(completed.tool_payload_tokens),
                    ..aiperf_core::model::exchange::dispatch::ObservedEndpointMetrics::default()
                },
            );
        }
        // Server-reported failures (e.g. `response.failed`) are transport
        // successes: the gateway delivered the terminal frame. Record the error
        // on the record but report Completed to the metrics observer so
        // request_count increments and the run does not fail.
        let effective_terminal = if completed.terminal == ReplayTerminalStatus::Failed {
            ws_record(report, &mut unretained_record).error = Some(ErrorDetails {
                kind: ErrorKind::Protocol,
                code: None,
                message: format!(
                    "websocket {:?} operation ended {:?}",
                    capabilities.dialect, completed.terminal
                ),
                cause: None,
                cause_chain: None,
                response_observation: None,
                timeout_deadline: None,
                report_type_override: None,
            });
            ReplayTerminalStatus::Completed
        } else if completed.terminal != ReplayTerminalStatus::Completed {
            ws_record(report, &mut unretained_record).error =
                Some(if completed.terminal == ReplayTerminalStatus::Canceled {
                    ws_record(report, &mut unretained_record).cancellation_ns =
                        cancellation_timestamp(completed.terminal, end_ns);
                    ErrorDetails::cancelled(format!(
                        "websocket {:?} operation ended {:?}",
                        capabilities.dialect, completed.terminal
                    ))
                } else {
                    ErrorDetails {
                        kind: ErrorKind::Protocol,
                        code: None,
                        message: format!(
                            "websocket {:?} operation ended {:?}",
                            capabilities.dialect, completed.terminal
                        ),
                        cause: None,
                        cause_chain: None,
                        response_observation: None,
                        timeout_deadline: None,
                        report_type_override: None,
                    }
                });
            completed.terminal
        } else {
            ReplayTerminalStatus::Completed
        };
        observer.on_response_settled(request.uuid);
        let _ = report.freeze_settlement(OperationSettlement {
            terminal: effective_terminal,
            at_ns: observer_relative_ns(end_ns, self.start_ns.get()),
        });
        let producer_error = ws_record(report, &mut unretained_record).error.clone();
        let _ = report.freeze_control(producer_error.as_ref());
        report.error_details = producer_error.clone();
        let model_response = ModelResponseMetadata {
            content: (!completed.output.is_empty()).then_some(completed.output.clone()),
            response_id: completed.response_id.clone(),
            error_kind: producer_error
                .as_ref()
                .map(|error| websocket_error_kind(error.kind).to_owned()),
            error_message: producer_error.as_ref().map(|error| error.message.clone()),
            ..ModelResponseMetadata::default()
        };
        // Keep the input job owned across cancellation; only attach the actual
        // terminal output here, without submitting ordinary count work.
        if let RequestTokenCounts::Pending(counts) = &mut report.counts
            && let Err(error) = counts.set_response(&model_response)
        {
            report.latch_report_error(RequestReportError::TokenCounts(error));
        }
        let reusable = completed.terminal == ReplayTerminalStatus::Completed
            && completed.state.has_verified_correlation()
            && self.transport.connection_reuse != ConnectionReuseStrategy::Never
            && (capabilities.connection_model == WebSocketConnectionModel::TurnSerialized
                || !request.is_final_turn)
            && completed.socket.is_some();
        if reusable {
            if let Some(socket) = completed.socket {
                self.idle.borrow_mut().push(CachedSocket {
                    affinity_key: (capabilities.has_affinity_state && !request.is_final_turn)
                        .then(|| affinity_key.clone()),
                    url: url.to_string(),
                    headers: request.headers.clone(),
                    connected_ns: completed.connected_ns,
                    retained_ns: end_ns,
                    socket,
                });
            }
        } else if let Some(socket) = completed.socket {
            close_socket(socket, self.clock.clone(), deadline_ns).await;
        }
        if allows_response_chaining
            && completed.terminal == ReplayTerminalStatus::Completed
            && capabilities.dialect == WebSocketDialect::Responses
            && !request.is_final_turn
        {
            // The oracle records this flag from the built payload, not from the
            // lowering step, so a non-chained turn that merged the prompt into
            // an input item records it too. A response without an id is not a
            // chain head, but it retains the configured prompt for an authored
            // later chain.
            system_prompt_in_stored_history |= responses_ships_prompt_as_item(executed_operation);
            self.last_response_id.borrow_mut().insert(
                affinity_key.clone(),
                ResponsesContinuationHead {
                    response_id: completed.response_id.clone(),
                    system_prompt_in_stored_history,
                    system_prompt: executed_operation
                        .current_turn_boundary()
                        .and_then(|boundary| boundary.historical_system_prompt.clone()),
                },
            );
        }
        ws_record(report, &mut unretained_record).end_ns = Some(end_ns);
        ws_record(report, &mut unretained_record).reusable_connection = reusable;
        let record = take_ws_record(report, &mut unretained_record);
        let outcome = TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::from_record(
                    &record,
                ),
            chat_capture: None,
            start_ns,
            end_ns,
            last_content_ns: completed.last_content_ns,
            terminal: effective_terminal,
            response_text: completed.output,
            model_response,
            prompt_tokens: None,
            completion_tokens: None,
            http: RequestTrace {
                duration_ns: end_ns.checked_sub(start_ns),
                data_received_bytes: Some(completed.response_bytes as u64),
                ..RequestTrace::default()
            },
        };
        if let Err(error) = capture_ws_report(
            self.capture_raw,
            report,
            &outcome,
            executed_operation,
            record,
        ) {
            report.latch_report_error(error);
        }
        Ok(DispatchResult {
            grpc_commit: None,
            provider_origin: None,
            outcome,
        })
    }

    fn freeze_failed_operation(&self, report: &mut PendingRequestReport) -> Result<()> {
        if report.settlement.is_none() {
            report.freeze_settlement(OperationSettlement {
                terminal: ReplayTerminalStatus::Failed,
                at_ns: observer_relative_ns(self.clock.now_ns(), self.start_ns.get()),
            })?;
        }
        report.freeze_control(None)?;
        Ok(())
    }

    // Attempted input remains report work even when preparation never reached
    // the socket. Preparing it must not announce a received response.
    fn count_operation_input(
        clock: &dyn Clock,
        accounting: &RecordTokenAccounting,
        request: &aiperf_core::request_execution::dispatch::Request,
        operation: &PreparedWsOperation,
        endpoint: Arc<dyn PreparedEndpoint>,
    ) -> Option<PendingTokenCounts> {
        let input_eligible = operation.input_projection().is_some()
            && (endpoint.descriptor().tokenizes_input
                || endpoint.descriptor().requires_raw_token_ids);
        let input = SentInput::Json {
            body: operation
                .input_projection()
                .cloned()
                .unwrap_or_default()
                .into(),
            endpoint,
            deep: DeepJson::Reject,
        };
        Some(accounting.prepare(
            clock,
            request.uuid,
            None,
            input_eligible.then_some((input, request.input_length)),
        ))
    }

    // Early Err paths keep their original lifecycle/error owner, but still
    // account the available attempted projection before that owner settles it.
    fn account_available_operation_input(
        &self,
        request: &aiperf_core::request_execution::dispatch::Request,
        operation: &PreparedWsOperation,
        endpoint: Arc<dyn PreparedEndpoint>,
        report: &mut PendingRequestReport,
    ) -> Result<()> {
        report.freeze_control(None)?;
        report.prove_response_absent(PayloadAbsenceReason::NoResponseProduced)?;
        if operation.input_projection().is_some()
            && let Some(accounting) = self.token_accounting.as_ref()
        {
            report.counts = Self::count_operation_input(
                self.clock.as_ref(),
                accounting,
                request,
                operation,
                endpoint.clone(),
            )
            .map_or(
                RequestTokenCounts::NotRequested,
                RequestTokenCounts::Pending,
            );
        }
        Ok(())
    }

    /// Rebuild the self-contained retry of a replay-safe failure. When it
    /// cannot be rebuilt, retain attempted input in the report slot without a
    /// received-response witness. The operation owner settles the returned error.
    fn full_history_replay(
        &self,
        request: &aiperf_core::request_execution::dispatch::Request,
        prepared_operation: &PreparedWsOperation,
        endpoint: Arc<dyn PreparedEndpoint>,
        report: &mut PendingRequestReport,
    ) -> Result<PreparedWsOperation> {
        let Some(replay) = full_history_retry(prepared_operation) else {
            self.freeze_failed_operation(report)?;
            self.account_available_operation_input(request, prepared_operation, endpoint, report)?;
            return Err(anyhow!(
                "websocket operation cannot rebuild a self-contained retry"
            ));
        };
        Ok(replay)
    }

    #[allow(clippy::too_many_arguments)]
    fn failed_dispatch_result(
        &self,
        request: &aiperf_core::request_execution::dispatch::Request,
        operation: &PreparedWsOperation,
        mut record: RequestRecord,
        endpoint: Arc<dyn PreparedEndpoint>,
        start_ns: i64,
        failure: AttemptFailure,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let end_ns = self.clock.now_ns();
        let error = failure.into_details();
        let terminal = failure_terminal(error.kind);
        if error.kind == ErrorKind::Cancelled {
            record.cancellation_ns = Some(end_ns);
        }
        record.end_ns = Some(end_ns);
        record.error = Some(error.clone());
        record.reusable_connection = false;
        let _ = report.freeze_settlement(OperationSettlement {
            terminal,
            at_ns: observer_relative_ns(end_ns, self.start_ns.get()),
        });
        let _ = report.freeze_control(record.error.as_ref());
        report.error_details = record.error.clone();
        report.counts = match self.token_accounting.as_ref() {
            Some(accounting) => Self::count_operation_input(
                self.clock.as_ref(),
                accounting,
                request,
                operation,
                endpoint.clone(),
            )
            .map_or(
                RequestTokenCounts::NotRequested,
                RequestTokenCounts::Pending,
            ),
            None => RequestTokenCounts::NotRequested,
        };
        let outcome = TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::from_record(
                    &record,
                ),
            chat_capture: None,
            start_ns,
            end_ns,
            last_content_ns: None,
            terminal,
            response_text: String::new(),
            model_response: ModelResponseMetadata {
                error_kind: Some(websocket_error_kind(error.kind).to_owned()),
                error_message: Some(error.message),
                ..ModelResponseMetadata::default()
            },
            prompt_tokens: None,
            completion_tokens: None,
            http: RequestTrace {
                duration_ns: end_ns.checked_sub(start_ns),
                ..RequestTrace::default()
            },
        };
        if let Err(error) = capture_ws_report(self.capture_raw, report, &outcome, operation, record)
        {
            report.latch_report_error(error);
        }
        Ok(DispatchResult {
            grpc_commit: None,
            provider_origin: None,
            outcome,
        })
    }

    async fn checkout_fresh(
        &self,
        url: &Url,
        headers: &aiperf_core::model::exchange::headers::HeaderList,
        deadline_ns: Option<i64>,
    ) -> std::result::Result<(P::Socket, i64), ConnectFailure> {
        let socket = self
            .provider
            .connect(
                url,
                headers,
                &self.transport.client,
                self.websocket_config(),
                self.clock.clone(),
                deadline_ns,
            )
            .await?;
        Ok((socket, self.clock.now_ns()))
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_attempt(
        &self,
        socket: P::Socket,
        endpoint: &dyn aiperf_core::endpoints::PreparedEndpoint,
        operation: &PreparedWsOperation,
        correlation: &OperationCorrelation,
        is_reused_socket: bool,
        request: &aiperf_core::request_execution::dispatch::Request,
        record: &mut RequestRecord,
        report: &mut PendingRequestReport,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
        dialect: WebSocketDialect,
        start_ns: i64,
        deadline_ns: Option<i64>,
        connected_ns: i64,
    ) -> std::result::Result<CompletedAttempt<P::Socket>, AttemptFailure> {
        let timing = DriverTiming {
            deadline_ns,
            rotation_deadline_ns: connected_ns.saturating_add(SOCKET_SERVICE_LIMIT_NS),
            ping_interval_ns: seconds_to_ns(self.config.ping_interval_seconds)
                .map_err(AttemptFailure::terminal)?,
            stream_idle_timeout_ns: seconds_to_ns(self.config.stream_idle_timeout_seconds)
                .map_err(AttemptFailure::terminal)?,
            cancel_after_ns: request.cancel_after_ns,
        };
        let mut driver = SocketOperationDriver::start(
            socket,
            self.clock.clone(),
            operation,
            ApplicationQueueLimits::new(
                self.config.max_queued_commands,
                self.config.max_queued_bytes,
            )
            .with_max_frame_bytes(self.config.max_frame_bytes),
            timing,
            self.config.max_response_bytes,
        )
        .map_err(|error| AttemptFailure::terminal(error.into()))?;
        let mut state = TurnOperationState::new(correlation, is_reused_socket);
        let mut output = String::new();
        let mut response_id = None;
        let mut response_bytes = 0_usize;
        let mut has_first_token = false;
        let mut last_content_ns: Option<i64> = None;
        let mut terminal = ReplayTerminalStatus::Failed;
        let mut has_terminal = false;
        let mut pending_response = None;
        let mut tool_payload_tokens: usize = 0;
        let mut terminal_tool_count: usize = 0;
        let mut transport_end = None;
        loop {
            if pending_response.is_none() && has_terminal {
                break;
            }
            let event = match next_while_delivering_response(
                &mut driver,
                &mut pending_response,
                responses,
                &state,
            )
            .await
            {
                Ok(Some(event)) => event,
                Ok(None) => continue,
                Err(failure)
                    if has_terminal && failure.ends_only_the_transport_after_terminal() =>
                {
                    // The terminal frame was already read and settled; only a
                    // backpressured observer still holds its response. A
                    // connection end or operation deadline now costs the
                    // socket, not the answer.
                    deliver_held_response(&mut pending_response, responses).await?;
                    transport_end = Some(failure.error);
                    break;
                }
                Err(failure) => return Err(failure),
            };
            match event {
                DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns,
                } => {
                    state.on_send(timestamp_ns);
                }
                DriverEvent::Flushed { .. } => {}
                DriverEvent::Application {
                    payload,
                    is_text,
                    timestamp_ns,
                } => {
                    if has_terminal {
                        return Err(AttemptFailure::protocol(anyhow!(
                            "websocket application event arrived after terminal"
                        )));
                    }
                    // Parse the frame once and reuse the value for the endpoint
                    // parse and the terminal tool-call count, so a streamed
                    // delta never builds a second DOM.
                    let parsed_event = if is_text {
                        Some(
                            serde_json::from_slice::<serde_json::Value>(&payload)
                                .map_err(|error| AttemptFailure::protocol(error.into()))?,
                        )
                    } else {
                        None
                    };
                    let event = match (&parsed_event, dialect) {
                        (Some(value), WebSocketDialect::Responses) => {
                            classify_responses_event_parsed(value)
                        }
                        (Some(value), WebSocketDialect::Realtime) => {
                            classify_realtime_event_parsed(value)
                        }
                        (None, WebSocketDialect::Responses) => {
                            classify_responses_event(&payload, is_text)
                        }
                        (None, WebSocketDialect::Realtime) => {
                            classify_realtime_event(&payload, is_text)
                        }
                    }
                    .map_err(AttemptFailure::protocol)?;
                    // Read the terminal tool-call facts from the same parsed
                    // frame so the value can move into the endpoint response
                    // below without a re-parse.
                    let (terminal_tool_calls, terminal_has_output) = match &event {
                        ResponsesEvent::Terminal { .. } => (
                            parsed_event.as_ref().map_or(0, count_terminal_tool_calls),
                            parsed_event.as_ref().is_some_and(terminal_has_output_items),
                        ),
                        _ => (0, false),
                    };
                    let disposition =
                        state
                            .on_correlated_event(&event, timestamp_ns)
                            .map_err(|error| {
                                AttemptFailure::from_attribution(
                                    error,
                                    &state,
                                    is_reused_socket,
                                    correlation.mode(),
                                )
                            })?;
                    let is_terminal = match disposition {
                        EventDisposition::Attributed { is_terminal } => is_terminal,
                        EventDisposition::AttributedError => {
                            return Err(AttemptFailure::retryable_protocol(
                                anyhow!(
                                    "{}",
                                    event.error_message().unwrap_or_else(|| {
                                        "correlated websocket application error".to_owned()
                                    })
                                ),
                                state.can_retry(),
                            ));
                        }
                        EventDisposition::Unattributed => continue,
                        EventDisposition::UnsafeUnattributedError => {
                            return Err(AttemptFailure::retryable_protocol(
                                anyhow!(
                                    "websocket application error could not be correlated to the current operation"
                                ),
                                state.can_retry(),
                            ));
                        }
                    };
                    mark_ws_payload_observed(report, &event);
                    response_bytes =
                        response_bytes.checked_add(payload.len()).ok_or_else(|| {
                            AttemptFailure::protocol(anyhow!(
                                "websocket response byte count overflowed"
                            ))
                        })?;
                    ws_record(report, record)
                        .recv_start_ns
                        .get_or_insert(timestamp_ns);
                    if let Some(metadata) = report.native_response.as_mut() {
                        metadata.http.data_received_bytes = Some(response_bytes as u64);
                    }
                    let parsed_json = if is_text && responses.is_some() {
                        parsed_event
                    } else {
                        None
                    };
                    if self.capture_raw && is_text {
                        let text = std::str::from_utf8(&payload).map_err(|error| {
                            AttemptFailure::protocol(anyhow!(
                                "websocket text frame was not UTF-8: {error}"
                            ))
                        })?;
                        ws_record(report, record)
                            .responses
                            .push(Response::Text(TextResponse {
                                perf_ns: timestamp_ns,
                                body: payload.clone(),
                                text: text.to_owned(),
                                content_type: Some("application/json".to_owned()),
                            }));
                    }
                    if responses.is_some() {
                        let perf_ns = u64::try_from(timestamp_ns).map_err(|error| {
                            AttemptFailure::protocol(anyhow!(
                                "websocket response timestamp was negative: {error}"
                            ))
                        })?;
                        let server_response =
                            aiperf_core::model::exchange::endpoint_models::ServerResponse {
                                perf_ns,
                                json: parsed_json,
                                raw: None,
                            };
                        let parsed = endpoint
                            .parse_response(&server_response)
                            .map_err(|error| AttemptFailure::protocol(error.into()))?;
                        offer_parsed_response(&mut pending_response, parsed)?;
                    }
                    if let Some(content) = state
                        .content_for_observation(&event, timestamp_ns)
                        .map_err(AttemptFailure::protocol)?
                    {
                        let text = std::str::from_utf8(&content).map_err(|error| {
                            AttemptFailure::protocol(anyhow!(
                                "websocket classified content was not UTF-8: {error}"
                            ))
                        })?;
                        let _ = report.mark_response_produced();
                        output.push_str(text);
                        if let Err(error) = capture_partial_ws_response(report, text) {
                            report.latch_report_error(error);
                        }
                        if event.is_tool_payload() {
                            tool_payload_tokens += 1;
                        }
                        last_content_ns = Some(timestamp_ns);
                        if let Some(metadata) = report.native_response.as_mut() {
                            metadata.last_content_ns = Some(timestamp_ns);
                        }
                        observer.on_classified_token(
                            request.uuid,
                            timestamp_ns.saturating_sub(self.start_ns.get()),
                            ObservedTokenKind::Output,
                        );
                        if !has_first_token {
                            has_first_token = true;
                            on_first_token(timestamp_ns.saturating_sub(start_ns));
                        }
                    }
                    match &event {
                        ResponsesEvent::Created { .. } | ResponsesEvent::Content { .. } => {}
                        ResponsesEvent::Reasoning { .. } => observer.on_classified_token(
                            request.uuid,
                            timestamp_ns.saturating_sub(self.start_ns.get()),
                            ObservedTokenKind::Reasoning,
                        ),
                        ResponsesEvent::Audio { .. } => {}
                        ResponsesEvent::Usage { usage, .. } => {
                            observer.on_usage(request.uuid, *usage)
                        }
                        ResponsesEvent::Terminal {
                            response_id: id,
                            usage,
                            status,
                            ..
                        } => {
                            let _ = report.mark_response_produced();
                            observer.on_usage(request.uuid, *usage);
                            response_id = Some(id.clone());
                            if report.demand.response_capture {
                                if let Some(response) = report.response_mut() {
                                    response.model_response.response_id = Some(id.clone());
                                } else {
                                    if let Err(error) =
                                        report.capture_response(ReportResponseCapture {
                                            flat_response_text: output.clone(),
                                            model_response: ModelResponseMetadata {
                                                content: (!output.is_empty())
                                                    .then(|| output.clone()),
                                                response_id: Some(id.clone()),
                                                ..ModelResponseMetadata::default()
                                            },
                                        })
                                    {
                                        report.latch_report_error(error);
                                    }
                                }
                            }
                            terminal = *status;
                            // Tool-call output items were counted from the frame
                            // already parsed above.
                            terminal_tool_count = terminal_tool_calls;
                            // A completed terminal whose output carries no
                            // user-visible text still delivered output when the
                            // output array is non-empty (e.g. a compaction
                            // item's `encrypted_content`, which
                            // `terminal_content` deliberately does not render).
                            // Stamp the record's content boundary at the
                            // terminal frame so the exchange classifies as
                            // completed-with-output rather than `Empty`;
                            // `output: []` stays content-free.
                            if *status == ReplayTerminalStatus::Completed
                                && last_content_ns.is_none()
                                && terminal_has_output
                            {
                                last_content_ns = Some(timestamp_ns);
                            }
                            // A server-reported failure (`response.failed` /
                            // `response.incomplete`) is the terminal answer the
                            // dispatch layer maps to Completed with the error kept
                            // on the record. Stamp the content boundary so the
                            // record is a completed exchange carrying an error, not
                            // an `Empty` response that would fail the run as
                            // `all_requests_failed`.
                            if *status == ReplayTerminalStatus::Failed && last_content_ns.is_none()
                            {
                                last_content_ns = Some(timestamp_ns);
                            }
                        }
                        ResponsesEvent::RetriableContinuationRejection => {
                            return Err(AttemptFailure::retryable_protocol(
                                anyhow!("websocket continuation identity was rejected"),
                                state.can_retry(),
                            ));
                        }
                        ResponsesEvent::Error { .. } => {
                            return Err(AttemptFailure::protocol(anyhow!(
                                "correlated websocket error was not handled before observation"
                            )));
                        }
                        ResponsesEvent::Ignored => {}
                    }
                    if let Some(metadata) = report.native_response.as_mut() {
                        metadata.last_content_ns = last_content_ns;
                    }
                    if is_terminal {
                        has_terminal = true;
                        // The terminal is client-visible now; a configured
                        // cancellation due at or after this instant must not
                        // rewrite it while the observer drains or the socket
                        // is reunited.
                        driver.settle_terminal();
                    }
                }
            }
        }
        let (socket, final_events) = match transport_end {
            Some(error) => {
                tracing::warn!(
                    component = "websocket",
                    post_terminal = true,
                    error = %error,
                    "websocket transport ended after a delivered terminal"
                );
                (None, Vec::new())
            }
            None => driver.finish().await,
        };
        for event in final_events {
            if let DriverEvent::Flushed {
                role: PreparedWsMessageRole::MeasuredInput,
                timestamp_ns,
            } = event
            {
                state.on_send(timestamp_ns);
            }
        }
        Ok(CompletedAttempt {
            socket,
            connected_ns,
            state,
            terminal,
            output,
            response_id,
            response_bytes,
            tool_payload_tokens,
            tool_call_count: terminal_tool_count,
            last_content_ns,
        })
    }

    async fn shutdown_idle_sockets(&self) {
        let sockets = std::mem::take(&mut *self.idle.borrow_mut());
        futures::future::join_all(
            sockets
                .into_iter()
                .map(|cached| close_socket(cached.socket, self.clock.clone(), None)),
        )
        .await;
    }
}

/// Place a parsed response into the single-occupant delivery slot.
///
/// The slot holds at most one response until the observer drains it, so a
/// second occupant is a hard protocol failure. Anything put there must
/// therefore have something to deliver: a frame retained only for its
/// diagnostic `return_token_ids` lists carries neither `data` nor `usage`, and
/// admitting it would let a control-token or role-only frame with nothing to
/// deliver fail the trial on the next real response.
fn offer_parsed_response(
    pending_response: &mut Option<aiperf_core::model::exchange::endpoint_models::ParsedResponse>,
    parsed: Option<aiperf_core::model::exchange::endpoint_models::ParsedResponse>,
) -> std::result::Result<(), AttemptFailure> {
    let Some(parsed) = parsed.filter(|parsed| parsed.data.is_some() || parsed.usage.is_some())
    else {
        return Ok(());
    };
    if pending_response.replace(parsed).is_some() {
        return Err(AttemptFailure::protocol(anyhow!(
            "websocket response observer queue is full"
        )));
    }
    Ok(())
}

/// Deliver a response a backpressured observer still holds after the
/// transport ended behind its settled terminal. No new deadline is armed:
/// the terminal has already supplied the operation's answer, so observer
/// backpressure cannot turn that answer into a timeout.
async fn deliver_held_response(
    pending_response: &mut Option<aiperf_core::model::exchange::endpoint_models::ParsedResponse>,
    responses: Option<&dyn TurnResponseObserver>,
) -> std::result::Result<(), AttemptFailure> {
    let Some(response) = pending_response.take() else {
        return Ok(());
    };
    let responses = responses.ok_or_else(|| {
        AttemptFailure::protocol(anyhow!("websocket response delivery lost its observer"))
    })?;
    poll_fn(|context| responses.poll_ready(context))
        .await
        .map_err(AttemptFailure::terminal)?;
    responses
        .start_send(response)
        .map_err(AttemptFailure::terminal)
}

async fn next_while_delivering_response<S>(
    driver: &mut SocketOperationDriver<S>,
    pending_response: &mut Option<aiperf_core::model::exchange::endpoint_models::ParsedResponse>,
    responses: Option<&dyn TurnResponseObserver>,
    state: &TurnOperationState,
) -> std::result::Result<Option<DriverEvent>, AttemptFailure>
where
    S: futures::Stream<Item = std::result::Result<Message, tokio_tungstenite::tungstenite::Error>>
        + futures::Sink<Message, Error = tokio_tungstenite::tungstenite::Error>
        + Unpin
        + 'static,
{
    if pending_response.is_none() {
        return driver
            .next()
            .await
            .map(Some)
            .map_err(|error| AttemptFailure::from_driver(error, state));
    }
    let responses = responses.ok_or_else(|| {
        AttemptFailure::protocol(anyhow!("websocket response delivery lost its observer"))
    })?;
    tokio::select! {
        biased;
        ready = poll_fn(|context| responses.poll_ready(context)) => {
            ready.map_err(AttemptFailure::terminal)?;
            let response = pending_response.take().ok_or_else(|| {
                AttemptFailure::protocol(anyhow!(
                    "websocket response delivery lost its pending frame"
                ))
            })?;
            responses
                .start_send(response)
                .map_err(AttemptFailure::terminal)?;
            Ok(None)
        }
        event = driver.next() => event
            .map(Some)
            .map_err(|error| AttemptFailure::from_driver(error, state)),
    }
}

const fn socket_pool_requires_eviction(
    idle_socket_count: usize,
    available_operation_slots: usize,
) -> bool {
    idle_socket_count > available_operation_slots
}

struct CompletedAttempt<S> {
    /// Healthy reunited socket. A post-terminal teardown failure yields `None`
    /// and is already logged by the driver without changing the terminal result.
    socket: Option<S>,
    connected_ns: i64,
    state: TurnOperationState,
    terminal: ReplayTerminalStatus,
    output: String,
    response_id: Option<String>,
    response_bytes: usize,
    tool_payload_tokens: usize,
    tool_call_count: usize,
    last_content_ns: Option<i64>,
}

struct AttemptFailure {
    error: anyhow::Error,
    kind: ErrorKind,
    can_retry: bool,
}

impl AttemptFailure {
    fn terminal(error: anyhow::Error) -> Self {
        Self {
            error,
            kind: ErrorKind::Other,
            can_retry: false,
        }
    }

    fn connect(error: ConnectFailure) -> Self {
        Self {
            kind: error.kind(),
            error: error.into(),
            can_retry: false,
        }
    }

    fn protocol(error: anyhow::Error) -> Self {
        Self::retryable_protocol(error, false)
    }

    fn retryable_protocol(error: anyhow::Error, can_retry: bool) -> Self {
        Self {
            error,
            kind: ErrorKind::Protocol,
            can_retry,
        }
    }

    fn from_attribution(
        error: anyhow::Error,
        state: &TurnOperationState,
        is_reused_socket: bool,
        correlation: WebSocketCorrelation,
    ) -> Self {
        // A post-terminal frame can arrive after the checkout quiescence poll
        // but before this operation's response.created. Never attribute it to
        // the new turn: use the existing fresh-socket/full-history replay only
        // while no observer fact has escaped. Fresh and correlated sockets
        // retain fail-closed protocol handling.
        Self::retryable_protocol(
            error,
            is_reused_socket && correlation == WebSocketCorrelation::None && state.can_retry(),
        )
    }

    fn from_driver(error: WsDriverError, state: &TurnOperationState) -> Self {
        let is_connection_failure = matches!(
            &error,
            WsDriverError::Write(_)
                | WsDriverError::Read(_)
                | WsDriverError::PeerClosed
                | WsDriverError::CloseHandshakeTimeout
                | WsDriverError::StreamIdleTimeout
                | WsDriverError::ConnectionRotation
        );
        let kind = match &error {
            WsDriverError::OperationDeadline
            | WsDriverError::StreamIdleTimeout
            | WsDriverError::CloseHandshakeTimeout
            | WsDriverError::ConnectionRotation => ErrorKind::Timeout,
            WsDriverError::RequestCancellation => ErrorKind::Cancelled,
            WsDriverError::Write(_) | WsDriverError::Read(_) | WsDriverError::PeerClosed => {
                ErrorKind::Other
            }
            _ => ErrorKind::Protocol,
        };
        Self {
            error: error.into(),
            kind,
            can_retry: is_connection_failure && state.can_retry(),
        }
    }

    /// Whether this failure ends only the transport tail after a terminal
    /// (peer Close, read or write failure, close handshake, stream idle,
    /// operation deadline, connection rotation or writer stop) rather than
    /// denying the settled response itself.
    fn ends_only_the_transport_after_terminal(&self) -> bool {
        matches!(
            self.error.downcast_ref::<WsDriverError>(),
            Some(
                WsDriverError::Read(_)
                    | WsDriverError::Write(_)
                    | WsDriverError::PeerClosed
                    | WsDriverError::CloseHandshakeTimeout
                    | WsDriverError::StreamIdleTimeout
                    | WsDriverError::OperationDeadline
                    | WsDriverError::ConnectionRotation
                    | WsDriverError::WriterStopped
            )
        )
    }

    fn into_details(self) -> ErrorDetails {
        let message = self.error.to_string();
        if self.kind == ErrorKind::Cancelled {
            ErrorDetails::cancelled(message)
        } else {
            ErrorDetails {
                kind: self.kind,
                code: None,
                message,
                cause: None,
                cause_chain: None,
                response_observation: None,
                timeout_deadline: None,
                report_type_override: None,
            }
        }
    }
}

const fn websocket_error_kind(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::Http => "http",
        ErrorKind::Sse => "sse",
        ErrorKind::SseDepthLimit => "sse",
        ErrorKind::Cancelled => "cancelled",
        ErrorKind::Connect => "connect",
        ErrorKind::Protocol => "protocol",
        ErrorKind::Timeout => "timeout",
        ErrorKind::SendTimeout => "send_timeout",
        ErrorKind::Decode => "decode",
        ErrorKind::AwsEventStream => "aws_eventstream",
        ErrorKind::Other => "other",
        ErrorKind::InvalidInferenceResult => "invalid_inference_result",
    }
}

const fn failure_terminal(kind: ErrorKind) -> ReplayTerminalStatus {
    if matches!(kind, ErrorKind::Cancelled) {
        ReplayTerminalStatus::Canceled
    } else {
        ReplayTerminalStatus::Failed
    }
}

const fn cancellation_timestamp(status: ReplayTerminalStatus, end_ns: i64) -> Option<i64> {
    if matches!(status, ReplayTerminalStatus::Canceled) {
        Some(end_ns)
    } else {
        None
    }
}

fn reset_record_for_retry(record: &mut RequestRecord) {
    record.recv_start_ns = None;
    record.status = None;
    record.responses.clear();
    record.error = None;
}

async fn dispatch_fallback_before_deadline(
    fallback: &crate::transports::http::sink::TransportSink,
    turn: PreparedTurn,
    observer: &dyn RequestObserver,
    on_first_token: &dyn Fn(i64),
    clock: Rc<dyn Clock>,
    deadline_ns: Option<i64>,
    report: &mut PendingRequestReport,
) -> Result<DispatchResult> {
    let uuid = turn.request.uuid;
    // The HTTP collected future is large; keep it off the enclosing WebSocket
    // state machine's stack while retaining it through post-response accounting.
    let dispatch = Box::pin(fallback.dispatch_collect(turn, observer, on_first_token, report));
    retain_fallback_accounting(dispatch, uuid, observer, clock, deadline_ns).await
}

async fn retain_fallback_accounting<T>(
    dispatch: impl std::future::Future<Output = Result<T>>,
    uuid: uuid::Uuid,
    observer: &dyn RequestObserver,
    clock: Rc<dyn Clock>,
    deadline_ns: Option<i64>,
) -> Result<T> {
    let Some(deadline_ns) = deadline_ns else {
        return dispatch.await;
    };
    let now_ns = clock.now_ns();
    ensure!(
        now_ns < deadline_ns,
        "websocket operation reached its deadline before HTTP/SSE fallback"
    );
    tokio::pin!(dispatch);
    tokio::select! {
        biased;
        result = &mut dispatch => result,
        () = clock.sleep(deadline_ns.saturating_sub(now_ns)) => {
            if observer.is_response_settled(uuid) {
                dispatch.await
            } else {
                anyhow::bail!("websocket operation reached its deadline during HTTP/SSE fallback")
            }
        }
    }
}

/// Generic over the socket for the same reason [`SocketOperationDriver`] is:
/// the close handshake is frame semantics, not carrier semantics, so a
/// deterministic test can drive it over an in-memory pair.
async fn close_socket<S>(mut socket: S, clock: Rc<dyn Clock>, operation_deadline_ns: Option<i64>)
where
    S: futures::Stream<Item = std::result::Result<Message, tokio_tungstenite::tungstenite::Error>>
        + futures::Sink<Message, Error = tokio_tungstenite::tungstenite::Error>
        + Unpin,
{
    let now_ns = clock.now_ns();
    let deadline_ns = operation_deadline_ns
        .unwrap_or_else(|| now_ns.saturating_add(CLOSE_HANDSHAKE_NS))
        .min(now_ns.saturating_add(CLOSE_HANDSHAKE_NS));
    if now_ns >= deadline_ns {
        tracing::trace!(
            component = "websocket",
            "websocket close handshake reached its deadline"
        );
        return;
    }
    let handshake = async {
        socket.send(Message::Close(None)).await?;
        loop {
            match socket.next().await {
                Some(Ok(Message::Close(_))) => {
                    socket.flush().await?;
                    return Ok::<(), tokio_tungstenite::tungstenite::Error>(());
                }
                Some(Ok(Message::Ping(_))) => socket.flush().await?,
                Some(Ok(_)) => {}
                Some(Err(error)) => return Err(error),
                None => return Err(tokio_tungstenite::tungstenite::Error::ConnectionClosed),
            }
        }
    };
    tokio::select! {
        result = handshake => {
            if let Err(error) = result {
                tracing::trace!(component = "websocket", error = %error, "websocket close handshake did not complete");
            }
        }
        () = clock.sleep(deadline_ns.saturating_sub(now_ns)) => {
            tracing::trace!(component = "websocket", "websocket close handshake reached its deadline");
        }
    }
}

async fn acquire_before_deadline<'a>(
    semaphore: &'a Semaphore,
    clock: Rc<dyn Clock>,
    deadline_ns: Option<i64>,
) -> Result<tokio::sync::SemaphorePermit<'a>> {
    let acquire = semaphore.acquire();
    let Some(deadline_ns) = deadline_ns else {
        return acquire.await.map_err(|_| anyhow!("websocket pool closed"));
    };
    let now_ns = clock.now_ns();
    ensure!(
        now_ns < deadline_ns,
        "websocket operation reached its deadline"
    );
    tokio::select! {
        permit = acquire => permit.map_err(|_| anyhow!("websocket pool closed")),
        () = clock.sleep(deadline_ns.saturating_sub(now_ns)) => {
            anyhow::bail!("websocket operation reached its deadline waiting for a connection")
        }
    }
}

fn seconds_to_ns(seconds: f64) -> Result<i64> {
    let nanoseconds = seconds * 1_000_000_000.0;
    ensure!(
        nanoseconds.is_finite() && nanoseconds > 0.0 && nanoseconds <= i64::MAX as f64,
        "websocket duration is outside the native Clock range"
    );
    Ok(nanoseconds.round() as i64)
}

fn websocket_fallback_url(url: &str) -> Result<String> {
    // Textual scheme swap, never a `Url` reparse: the parser discards the
    // fully empty `:@` userinfo marker, and the fallback binding
    // derives per-request auth from these translated strings — the marker
    // must survive to the derivation. Dialing re-parses downstream
    // (build_url), so nothing else changes.
    let Some((scheme, rest)) = url.split_once("://") else {
        anyhow::bail!(
            "fallback requires ws:// or wss://, got {:?}",
            aiperf_core::model::exchange::redact::redact_url(url)
        );
    };
    let translated = match scheme.to_ascii_lowercase().as_str() {
        "ws" => "http",
        "wss" => "https",
        _ => anyhow::bail!("fallback requires ws:// or wss://, got {scheme}://"),
    };
    Ok(format!("{translated}://{rest}"))
}

const fn transport_fallback_reason(reason: FallbackReason) -> TransportFallbackReason {
    match reason {
        FallbackReason::NetworkConnect => TransportFallbackReason::NetworkConnect,
        FallbackReason::UnsupportedUpgrade => TransportFallbackReason::UnsupportedUpgrade,
    }
}

fn observer_relative_ns(now_ns: i64, origin_ns: i64) -> i64 {
    now_ns.saturating_sub(origin_ns)
}

#[async_trait(?Send)]
impl<P: SocketProvider> WorkerSink for WebSocketTransportSink<P> {
    fn set_run_origin(&self, origin_ns: i64) {
        self.start_ns.set(origin_ns);
        if let Some(fallback) = &self.fallback {
            fallback.set_run_origin(origin_ns);
        }
    }

    fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    fn inference_dimensions(&self, turn: &TurnToSend) -> ModelEndpoint {
        ModelEndpoint {
            endpoint_url: self
                .selected_url(
                    turn.url_index,
                    turn.endpoint_path.as_deref(),
                    &turn.request_parameters,
                )
                .ok()
                .map(|url| url.to_string()),
            model: turn
                .effective_model
                .clone()
                .or_else(|| Some(self.model.clone())),
        }
    }

    fn supports_response_streaming(&self) -> bool {
        true
    }

    fn close_session(&self, session_id: &str) {
        self.last_response_id.borrow_mut().remove(session_id);
    }

    async fn shutdown(&self) -> Result<()> {
        self.shutdown_idle_sockets().await;
        Ok(())
    }
}

#[async_trait(?Send)]
impl<P: SocketProvider> Dispatcher for WebSocketTransportSink<P> {
    fn finalize_dispatch_report(
        &self,
        report: &mut PendingRequestReport,
        settlement: OperationSettlement,
    ) -> std::result::Result<(), RequestReportError> {
        if report
            .transport_route
            .is_some_and(|route| route.actual_route == TransportRoute::HttpSse)
        {
            return self
                .fallback
                .as_ref()
                .ok_or(RequestReportError::InvalidLifecycle)?
                .finalize_dispatch_report(report, settlement);
        }
        let policy = report
            .data_policy
            .ok_or(RequestReportError::InvalidLifecycle)?;
        if !policy.retain_raw_exchange() || !policy.allow_content_diagnostics() {
            return Err(RequestReportError::InvalidLifecycle);
        }
        reconcile_ws_attempt(report, settlement, self.start_ns.get())?;
        let reason = if settlement.terminal == ReplayTerminalStatus::Canceled {
            PayloadAbsenceReason::CanceledWithoutPayload
        } else {
            PayloadAbsenceReason::NoResponseProduced
        };
        report.finalize_open_response_capture(reason)
    }

    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        self.dispatch_inner(turn, observer, on_first_token, None, report)
            .await
    }

    async fn dispatch_collect_streaming(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        self.dispatch_inner(turn, observer, on_first_token, responses, report)
            .await
    }

    fn inference_dimensions(
        &self,
        request: &aiperf_core::request_execution::dispatch::Request,
    ) -> ModelEndpoint {
        ModelEndpoint {
            endpoint_url: self
                .selected_url(
                    request.url_index,
                    request.endpoint_path.as_deref(),
                    &request.parameters,
                )
                .ok()
                .map(|url| url.to_string()),
            model: Some(self.model.clone()),
        }
    }

    fn supports_response_streaming(&self) -> bool {
        true
    }
}

fn reconcile_ws_attempt(
    report: &mut PendingRequestReport,
    settlement: OperationSettlement,
    origin_ns: i64,
) -> std::result::Result<(), aiperf_core::request_execution::dispatch::RequestReportError> {
    report.freeze_settlement(settlement)?;
    let has_attempt =
        report.native_response.is_some() || matches!(report.exchange(), ReportPayload::Captured(_));
    let producer_error = report.error_details.clone().or_else(|| {
        report
            .exchange_mut()
            .and_then(|exchange| exchange.record.error.clone())
    });
    if report.control.is_none()
        && has_attempt
        && settlement.terminal == ReplayTerminalStatus::Canceled
    {
        // The interrupted owner has actual trial state, including the absence
        // of any structured producer error. Unknown failed/panicked state is not
        // converted to a successful false classification here.
        report.freeze_control(producer_error.as_ref())?;
    }
    if report.error_details.is_none() {
        report.error_details = producer_error;
    }
    let end_ns = origin_ns.saturating_add(settlement.at_ns);
    let start_ns = report.exchange_mut().map(|exchange| {
        let record = &mut exchange.record;
        record.end_ns.get_or_insert(end_ns);
        if settlement.terminal == ReplayTerminalStatus::Canceled {
            record.cancellation_ns.get_or_insert(end_ns);
            record.reusable_connection = false;
        }
        record.start_ns
    });
    if has_attempt {
        let metadata = report
            .native_response
            .get_or_insert_with(NativeResponseMetadata::default);
        if metadata.start_ns.is_none() {
            metadata.start_ns = start_ns;
        }
        metadata.end_ns.get_or_insert(end_ns);
        if metadata.http.duration_ns.is_none() {
            metadata.http.duration_ns = metadata
                .start_ns
                .and_then(|start| end_ns.checked_sub(start))
                .filter(|duration| *duration >= 0);
        }
    }
    redact_ws_capture(report);
    Ok(())
}

fn prove_ws_before_wire_error(report: &mut PendingRequestReport, at_ns: i64) -> Result<()> {
    report.freeze_settlement(OperationSettlement {
        terminal: ReplayTerminalStatus::Failed,
        at_ns,
    })?;
    report.freeze_control(None)?;
    report.prove_response_absent(PayloadAbsenceReason::NoResponseProduced)?;
    Ok(())
}

fn prove_ws_preparation_absence(report: &mut PendingRequestReport, at_ns: i64) -> Result<()> {
    report.freeze_settlement(OperationSettlement {
        terminal: ReplayTerminalStatus::Failed,
        at_ns,
    })?;
    report.freeze_control(None)?;
    report.prove_exchange_absent(PayloadAbsenceReason::PreparationFailedWithoutPayload)?;
    report.prove_response_absent(PayloadAbsenceReason::PreparationFailedWithoutPayload)?;
    Ok(())
}

fn ws_record<'a>(
    report: &'a mut PendingRequestReport,
    unretained: &'a mut RequestRecord,
) -> &'a mut RequestRecord {
    match report.exchange_mut() {
        Some(exchange) => &mut exchange.record,
        None => unretained,
    }
}

fn take_ws_record(
    report: &mut PendingRequestReport,
    unretained: &mut RequestRecord,
) -> RequestRecord {
    std::mem::take(ws_record(report, unretained))
}

/// Whether any measured text body of an operation ships the verbatim system
/// prompt as an input item.
///
/// A Responses operation carries one `response.create` event in practice, but
/// the continuation lowering threads the flag across every measured text
/// message and each step is monotonic, so reading the same set here keeps the
/// commit decision aligned with the lowering even if an operation ever carries
/// more than one.
fn responses_ships_prompt_as_item(operation: &PreparedWsOperation) -> bool {
    operation
        .messages()
        .iter()
        .filter(|message| {
            message.role() == PreparedWsMessageRole::MeasuredInput
                && message.opcode() == PreparedWsOpcode::Text
        })
        .any(|message| {
            aiperf_core::transport_http_wire::responses::system_prompt_shipped_as_item(
                message.payload(),
            )
        })
}

fn update_ws_request_payload(
    report: &mut PendingRequestReport,
    operation: &PreparedWsOperation,
) -> Result<()> {
    if let Some(exchange) = report.exchange_mut() {
        exchange.request_payload = operation.to_artifact_bytes()?;
    }
    Ok(())
}

fn mark_ws_payload_observed(report: &mut PendingRequestReport, event: &ResponsesEvent) {
    if matches!(
        event,
        ResponsesEvent::Content { .. }
            | ResponsesEvent::Reasoning { .. }
            | ResponsesEvent::Audio { .. }
            | ResponsesEvent::Terminal { .. }
    ) {
        let _ = report.mark_response_produced();
    }
}

fn capture_partial_ws_response(
    report: &mut PendingRequestReport,
    text: &str,
) -> std::result::Result<(), RequestReportError> {
    if !report.demand.response_capture || text.is_empty() {
        return Ok(());
    }
    if let Some(response) = report.response_mut() {
        response.flat_response_text.push_str(text);
        response
            .model_response
            .content
            .get_or_insert_with(String::new)
            .push_str(text);
    } else {
        report.capture_response(ReportResponseCapture {
            flat_response_text: text.to_owned(),
            model_response: ModelResponseMetadata {
                content: Some(text.to_owned()),
                ..ModelResponseMetadata::default()
            },
        })?;
    }
    Ok(())
}

fn capture_ws_report(
    capture_raw: bool,
    report: &mut PendingRequestReport,
    outcome: &TurnDispatchOutcome,
    _operation: &PreparedWsOperation,
    record: RequestRecord,
) -> std::result::Result<(), RequestReportError> {
    report.native_response = Some(NativeResponseMetadata {
        start_ns: Some(outcome.start_ns),
        end_ns: Some(outcome.end_ns),
        last_content_ns: outcome.last_content_ns,
        prompt_tokens: outcome.prompt_tokens,
        completion_tokens: outcome.completion_tokens,
        http: outcome.http,
        trace_data: None,
        cancellation_ns: record.cancellation_ns,
    });
    if report.demand.raw_exchange && capture_raw {
        match report.exchange_mut() {
            Some(exchange) => exchange.record = record,
            None => return Err(RequestReportError::MissingRequestedExchange),
        }
    }
    if report.demand.response_capture {
        if outcome.terminal == ReplayTerminalStatus::Completed {
            let captured = ReportResponseCapture {
                flat_response_text: outcome.response_text.clone(),
                model_response: outcome.model_response.clone(),
            };
            if let Some(response) = report.response_mut() {
                *response = captured;
            } else {
                report.capture_response(captured)?;
            }
        } else if let Some(response) = report.response_mut() {
            response.model_response.error_kind = outcome.model_response.error_kind.clone();
            response.model_response.error_message = outcome.model_response.error_message.clone();
        } else {
            report.finalize_open_response_capture(PayloadAbsenceReason::NoResponseProduced)?;
        }
    }
    redact_ws_capture(report);
    Ok(())
}

fn redact_ws_capture(report: &mut PendingRequestReport) {
    if let Some(exchange) = report.exchange_mut() {
        let record = &mut exchange.record;
        record.request_headers =
            aiperf_core::model::exchange::redact::redact_header_map(&record.request_headers);
        record.response_headers =
            aiperf_core::model::exchange::redact::redact_header_map(&record.response_headers);
        record.error = record
            .error
            .take()
            .map(|error| error.redact_secrets(&record.secret_values).into_redacted());
        record.cleanup_error = record
            .cleanup_error
            .take()
            .map(|error| error.redact_secrets(&record.secret_values).into_redacted());
    }
    report.error_details = report.error_details.take().map(ErrorDetails::into_redacted);
    if let Some(response) = report.response_mut() {
        response.model_response.error_message = response
            .model_response
            .error_message
            .take()
            .map(|message| aiperf_core::model::exchange::redact::redact_error_detail(&message));
    }
}

#[cfg(test)]
mod tests;
