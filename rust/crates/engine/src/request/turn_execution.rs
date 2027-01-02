// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-neutral placement for turn execution.
//!
//! Each transport supplies a worker-local [`WorkerSink`] through an
//! [`ExecutionSinkBuilder`]. Scheduling, measurement, streaming, cancellation,
//! and drain remain transport-independent.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::future::poll_fn;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::task::{Context as TaskContext, Poll};
use std::thread::JoinHandle;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint_models::ParsedResponse;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::TurnResponseObserver;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use aiperf_workloads::multiturn::CreditMaterializer;
use aiperf_workloads::scheduling::centralized_router::CentralizedRouterAdapter;

use aiperf_core::request_execution::token_accounting::RecordTokenAccounting;
use aiperf_core::transport_http_wire::config::ClientConfig;
use anyhow::{Context, Result, anyhow, ensure};
use async_trait::async_trait;
use futures::FutureExt;
use tokio::sync::{Notify, mpsc, oneshot};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
// `PreparedEndpointTable` is named only by the attached test module, which
// reaches it bare through `use super::*`; the library uses `RawCapturePolicy`
// directly, so only the former carries the test gate.
#[cfg(test)]
use aiperf_core::endpoints::PreparedEndpointTable;
use aiperf_core::endpoints::RawCapturePolicy;
use {
    crate::transports::http::sink::TransportSink,
    crate::transports::http::sink::TransportSinkConfig,
};
use {
    aiperf_core::model::metrics::MetricsConfig, aiperf_core::model::metrics::ModelEndpoint,
    aiperf_core::model::metrics::RecordIngest,
};
use {
    aiperf_core::request_execution::credit::CreditCancellation,
    aiperf_core::request_execution::credit::CreditResponses,
    aiperf_core::request_execution::credit::CreditTransport,
    aiperf_core::request_execution::credit::CreditTransportFault,
    aiperf_core::request_execution::credit::RoutedCredit,
};
use {
    aiperf_core::request_execution::dispatch::CreditReportKind,
    aiperf_core::request_execution::dispatch::DispatchResult,
    aiperf_core::request_execution::dispatch::ExecutionWorker,
    aiperf_core::request_execution::dispatch::MeasuredContext,
    aiperf_core::request_execution::dispatch::MeasuredOutcome,
    aiperf_core::request_execution::dispatch::PreparedGrpcDispatch,
    aiperf_core::request_execution::dispatch::PreparedTurn,
    aiperf_core::request_execution::dispatch::RequestExecutor,
    aiperf_core::request_execution::dispatch::WorkerCreditReport,
};
use {
    aiperf_core::request_execution::dispatch::Dispatcher,
    aiperf_core::request_execution::dispatch::OperationControlFacts,
    aiperf_core::request_execution::dispatch::OperationSettlement,
    aiperf_core::request_execution::dispatch::PendingRequestReport,
    aiperf_core::request_execution::dispatch::RequestReportDelivery,
    aiperf_core::request_execution::dispatch::RequestReportDestination,
    aiperf_core::request_execution::dispatch::RequestReportError,
};

// The worker thread inventory moved to the kernel owner with the rest of the
// execution-worker lifecycle. The library reaches it through the fully
// qualified path at its call sites below and in `turn_execution::report_lifecycle`,
// so this binding serves only the attached test module, which names
// `thread_inventory::…` bare through `use super::*`.
#[cfg(test)]
use crate::kernel::thread_inventory;

/// Adopt the actual colocated executor without reconfiguring its inputs.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub fn build_colocated_for_probe<S: WorkerSink + 'static>(
    sink: S,
    materializer: Option<Box<dyn aiperf_workloads::multiturn::CreditMaterializer>>,
    clock: Rc<dyn Clock>,
) -> Rc<dyn aiperf_core::request_execution::dispatch::RequestExecutor> {
    local_backend::colocated_executor(sink, materializer, clock)
}

// Shared capture fixtures remain available without provider dialects.
#[cfg(test)]
fn materialized_turn(uuid: Uuid) -> TurnToSend {
    use aiperf_core::model::exchange::credit::{
        PreparedEndpointReference, TurnAccounting, TurnDataPolicy, TurnEndpoint,
    };
    use aiperf_core::model::exchange::endpoint_models::EndpointKey;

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

#[cfg(all(test, feature = "grpc"))]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod grpc_operation_carrier_tests;
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod integration_support;

/// Transport-neutral execution policy resolved once for a benchmark run.
///
/// Protocol bindings translate these shared values into their local clients;
/// HTTP-only controls stay in the HTTP transport instead of leaking through
/// the scheduled and graph execution seams.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionTransportPolicy {
    /// End-to-end request deadline.
    pub total_timeout_ns: Option<i64>,
    /// Whether TLS peer and hostname verification is required.
    pub ssl_verify: bool,
    /// Additional pre-send connection trials.
    pub max_connect_retries: u32,
    /// Clock-driven linear connect retry backoff.
    pub connect_retry_backoff_ns: i64,
    /// Unix-domain socket to dial instead of the URL host.
    pub uds_path: Option<String>,
    /// Effective forward proxy for benchmark traffic.
    pub proxy: Option<aiperf_core::transport_sdk::proxy::ProxyConfig>,
    /// Shared connection reuse strategy.
    pub connection_reuse: ConnectionReuseStrategy,
    /// Optional correlation/session header name.
    pub session_header: Option<String>,
    /// HTTP affinity derivation default; explicit environment settings take precedence.
    pub session_affinity_default: bool,
    /// Whether raw request/response artifacts consume per-dispatch payloads.
    pub raw_capture: bool,
    /// Whether the run exports the rich `trace_data` records projection
    /// (`--export-http-trace`). HTTP-only in effect: the HTTP sink
    /// retains a redacted rich trace per request; other transports ignore it.
    pub trace_export: bool,
}

impl Default for ExecutionTransportPolicy {
    fn default() -> Self {
        Self {
            total_timeout_ns: None,
            ssl_verify: true,
            max_connect_retries: 0,
            connect_retry_backoff_ns: 0,
            uds_path: None,
            proxy: None,
            connection_reuse: ConnectionReuseStrategy::default(),
            session_header: None,
            session_affinity_default: true,
            raw_capture: false,
            trace_export: false,
        }
    }
}

impl ExecutionTransportPolicy {
    /// Resolve the policy a prepared endpoint profile implies.
    ///
    /// `HttpSinkBuilder` copies this policy's `total_timeout_ns` /
    /// `ssl_verify` / `max_connect_retries` / `connect_retry_backoff_ns` over
    /// the passed client unconditionally, so any builder that dispatches
    /// against a validated endpoint profile must carry those prepared values
    /// into the policy rather than defaulting them.
    /// `uds_path`/`proxy` are carried explicitly as well so the policy is a
    /// complete statement of the prepared transport contract; `raw_capture`
    /// and `trace_export` stay caller-owned because they describe the run's
    /// artifact lanes, not the endpoint contract.
    pub fn from_prepared_profile(
        profile: &aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2,
    ) -> Self {
        Self {
            total_timeout_ns: profile.client.total_timeout_ns,
            ssl_verify: profile.client.ssl_verify,
            max_connect_retries: profile.client.max_connect_retries,
            connect_retry_backoff_ns: profile.client.connect_retry_backoff_ns,
            uds_path: profile.client.uds_path.clone(),
            proxy: profile.client.proxy.clone(),
            connection_reuse: profile.connection_reuse,
            session_header: profile.session_header.clone(),
            session_affinity_default: true,
            raw_capture: false,
            trace_export: false,
        }
    }
}

/// Bind shared execution policy without discarding resolved HTTP-local settings.
pub fn http_sink_config_with_client(
    policy: &ExecutionTransportPolicy,
    client: ClientConfig,
) -> TransportSinkConfig {
    let mut config = TransportSinkConfig {
        client,
        ..TransportSinkConfig::default()
    };
    config.client.total_timeout_ns = policy.total_timeout_ns;
    config.client.ssl_verify = policy.ssl_verify;
    config.client.max_connect_retries = policy.max_connect_retries;
    config.client.connect_retry_backoff_ns = policy.connect_retry_backoff_ns;
    if policy.uds_path.is_some() {
        config.client.uds_path = policy.uds_path.clone();
    }
    if policy.proxy.is_some() {
        config.client.proxy = policy.proxy.clone();
    }
    config.connection_reuse = policy.connection_reuse;
    config.session_header = policy.session_header.clone();
    config.session_affinity_default = policy.session_affinity_default;
    config.capture_raw = policy.raw_capture;
    config.trace_export = policy.trace_export;
    config
}

/// Inputs for one execution backend.
pub struct ExecutionBackendConfig {
    /// Number of requested execution workers.
    pub workers: usize,
    /// Coordinator-local execution clock.
    pub coordinator_clock: Rc<dyn Clock>,
    /// Origin shared by worker-local clocks.
    pub real_clock_anchor: RealClockAnchor,
    /// Ordered inference endpoint list.
    pub base_urls: Vec<String>,
    /// Effective primary model.
    pub model: String,
    /// Fully resolved transport-neutral policy.
    pub transport: ExecutionTransportPolicy,
    /// Optional worker-local endpoint preparation.
    ///
    /// Each worker receives an independent dense-key table.
    pub prepared_endpoints: Option<Arc<dyn PreparedEndpointTableFactory>>,
    /// Optional worker-local materialization of identity-only credits. Present
    /// only for `Centralized`; every other mode materializes on the issuer.
    pub credit_materializer: Option<Arc<dyn CreditMaterializerFactory>>,
    /// Per-worker record identities, indexed by hop-executor worker id.
    ///
    /// The single-coordinator modes place each request on a worker the
    /// coordinator picks, so only the worker knows who ran it; these labels let
    /// it stamp that on the record without formatting a string per request.
    /// Built once at `(worker_group × thread)` grid coordinates so an id is unique across
    /// the whole run, matching the shard path's spelling. `None` leaves the
    /// worker unattributed (`workers == 1` has no hop, and virtual dry-run
    /// placement names its own modeled workers).
    pub worker_labels: Option<Arc<[Arc<str>]>>,
    /// Logical dry-run placement width captured before physical worker caps.
    pub virtual_worker_width: Option<usize>,
    /// Worker-shared post-response token accounting: visible output/reasoning
    /// counts from reconstructed response text and the client ISL of each
    /// sent body. `None` leaves the observer's chunk-count fallback and the
    /// dataset-authored input length authoritative (e.g. simulation and
    /// dry-run paths that never touch a tokenizer, or server token counts).
    pub token_accounting: Option<RecordTokenAccounting>,
    /// The run's content-server origin, used by the HTTP sink to tag published
    /// media URLs with their `(rid, mi, td)` correlation key at dispatch.
    /// `None` when no content server publishes files this run (media stays
    /// inline, nothing is rewritten). Replay, streaming-replay, and dry-run
    /// backends pass `None` so recorded or virtual payloads stay
    /// byte-faithful; only live scheduled HTTP dispatch tags.
    pub content_server_base: Option<Arc<str>>,
}

use aiperf_core::endpoints::PreparedEndpointTableFactory;

/// Constructs the worker-local materializer that rebuilds routed credits.
///
/// `--dispatch centralized` can route a credit that carries only identity, the
/// way Python's `Credit` does, and have the worker build the request body --
/// materializing every body on the issuer would make body materialization the
/// dominant cost on the one thread that bounds that mode. Each worker
/// materializes over the exact retained
/// coordinator endpoint binding used to lower the resident dataset; transport
/// sinks separately retain their worker-local endpoint tables.
pub trait CreditMaterializerFactory: Send + Sync {
    /// Build one worker's materializer over the retained resident binding.
    fn build_worker(&self) -> Result<Box<dyn CreditMaterializer>>;
}

/// Constructs the request executor for a run.
pub trait RequestExecutorFactory: Send + Sync {
    /// Construct the backend used by the run's dispatcher.
    fn build(&self, config: ExecutionBackendConfig) -> Result<Rc<dyn RequestExecutor>>;

    /// Construct the backend with an endpoint profile's HTTP-local client policy.
    ///
    /// Non-HTTP implementations retain their normal construction behavior. The
    /// native HTTP factory consumes this policy when it builds its transport sink.
    fn build_with_http_client(
        &self,
        config: ExecutionBackendConfig,
        _client: ClientConfig,
    ) -> Result<Rc<dyn RequestExecutor>> {
        self.build(config)
    }

    /// Whether co-located scheduled execution must retain a session-backed
    /// materializer to construct byte-native gRPC operations.
    fn requires_grpc_operation_materializer(&self) -> bool {
        false
    }
}

/// Operation-scoped preparation retained only until execution settles.
pub trait WorkerOperationGuard {}

/// Endpoint attribution resolved without performing transport I/O.
#[derive(Debug, PartialEq, Eq)]
pub enum EndpointResolution {
    /// The sink cannot authoritatively resolve this endpoint; retain prior metadata.
    Unsupported,
    /// The authoritative dispatch route resolved to this URL.
    Resolved(String),
    /// The authoritative route failed resolution; discard provisional attribution.
    Failed,
}

/// Worker lifecycle/materialization extension of the lower dispatch contract.
#[async_trait(?Send)]
pub trait WorkerSink: Dispatcher {
    /// Anchor the sink's timestamp origin to the run origin (shared with the
    /// worker observer so TTFT/ITL are not offset by setup duration).
    fn set_run_origin(&self, origin_ns: i64);

    /// Return the worker-local clock used by transport dispatch.
    fn clock(&self) -> &dyn Clock;

    /// Report inference dimensions without performing I/O.
    fn inference_dimensions(&self, turn: &TurnToSend) -> ModelEndpoint;

    /// Resolve the materialized dispatch target, distinguishing unsupported sinks
    /// from a failed authoritative route so stale provisional URLs are not retained.
    fn materialized_endpoint_url(&self, _turn: &PreparedTurn) -> EndpointResolution {
        EndpointResolution::Unsupported
    }

    /// Whether this sink can stream intermediate responses to a live observer.
    fn supports_response_streaming(&self) -> bool;

    /// Prepare modeled placement and measurement inputs before native registration.
    fn prepare_measurement<'a>(
        &'a self,
        _turn: &mut PreparedTurn,
        _context: &mut MeasuredContext,
    ) -> Result<Option<Box<dyn WorkerOperationGuard + 'a>>> {
        Ok(None)
    }

    /// Drain worker-local transport resources after all requests reach terminal.
    async fn shutdown(&self) -> Result<()> {
        Ok(())
    }

    /// Release worker-local transport state (a sticky connection) owned by a
    /// session retired before its planned final turn.
    fn close_session(&self, _session_id: &str) {}

    /// Request worker-local byte-native gRPC materialization for routed credits.
    fn grpc_materialization_policy(&self) -> Option<RawCapturePolicy> {
        None
    }
}

#[async_trait(?Send)]
impl WorkerSink for TransportSink {
    fn set_run_origin(&self, origin_ns: i64) {
        TransportSink::set_run_origin(self, origin_ns);
    }

    fn clock(&self) -> &dyn Clock {
        TransportSink::clock(self)
    }

    fn inference_dimensions(&self, turn: &TurnToSend) -> ModelEndpoint {
        TransportSink::turn_inference_dimensions(self, turn)
    }

    fn materialized_endpoint_url(&self, turn: &PreparedTurn) -> EndpointResolution {
        match TransportSink::materialized_endpoint_url(self, turn) {
            Ok(url) => EndpointResolution::Resolved(url),
            Err(_) => EndpointResolution::Failed,
        }
    }

    fn supports_response_streaming(&self) -> bool {
        true
    }

    fn close_session(&self, session_id: &str) {
        TransportSink::close_session(self, session_id);
    }
}

/// Constructs a `!Send` transport sink inside each worker reactor.
pub trait ExecutionSinkBuilder: Send + Sync + 'static {
    /// The worker-local sink this transport drives.
    type Sink: WorkerSink + 'static;

    /// Short worker-thread name infix (e.g. `"http"`, `"grpc"`).
    fn label(&self) -> &'static str;

    /// Build one worker-local sink on `clock` for `worker_id`.
    fn build_sink(&self, clock: Rc<dyn Clock>, worker_id: usize) -> Result<Self::Sink>;

    /// Build this worker's materializer for identity-only credits, if the run
    /// routes them. `None` keeps issuer-side materialization.
    fn build_credit_materializer(&self) -> Result<Option<Box<dyn CreditMaterializer>>> {
        Ok(None)
    }
}

/// Constructs worker-local HTTP transport sinks.
pub struct HttpSinkBuilder {
    base_urls: Vec<String>,
    model: String,
    transport: TransportSinkConfig,
    prepared_endpoints: Option<Arc<dyn PreparedEndpointTableFactory>>,
    credit_materializer: Option<Arc<dyn CreditMaterializerFactory>>,
    raw_enabled: bool,
    token_accounting: Option<RecordTokenAccounting>,
}

impl HttpSinkBuilder {
    pub fn from_config(config: &ExecutionBackendConfig) -> Self {
        Self::from_config_with_client(config, ClientConfig::default())
    }

    fn from_config_with_client(config: &ExecutionBackendConfig, mut client: ClientConfig) -> Self {
        // The run's only request-payload consumer reaches the sink here, the
        // same way `GrpcSinkBuilder` carries it: with it off the HTTP sink skips
        // taking a second handle on the assembled body entirely.
        client.total_timeout_ns = config.transport.total_timeout_ns;
        client.ssl_verify = config.transport.ssl_verify;
        client.max_connect_retries = config.transport.max_connect_retries;
        client.connect_retry_backoff_ns = config.transport.connect_retry_backoff_ns;
        let mut transport = http_sink_config_with_client(&config.transport, client);
        transport.content_server_base = config.content_server_base.clone();
        Self {
            base_urls: config.base_urls.clone(),
            model: config.model.clone(),
            transport,
            prepared_endpoints: config.prepared_endpoints.clone(),
            credit_materializer: config.credit_materializer.clone(),
            raw_enabled: config.transport.raw_capture,
            token_accounting: config.token_accounting.clone(),
        }
    }
}

impl ExecutionSinkBuilder for HttpSinkBuilder {
    type Sink = TransportSink;

    fn label(&self) -> &'static str {
        "http"
    }

    fn build_sink(&self, clock: Rc<dyn Clock>, _worker_id: usize) -> Result<TransportSink> {
        prepare_transport_sink(
            clock,
            0,
            &self.base_urls,
            self.model.clone(),
            self.transport.clone(),
            self.prepared_endpoints.as_deref(),
            self.raw_enabled,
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

/// Build one execution backend for `workers` execution workers.
///
/// `workers == 1` keeps the transport sink co-located on the caller's reactor:
/// this is the placement every [`DispatchMode::Independent`] worker thread
/// uses (thread-per-core parallelism
/// is provided by the sharded scheduled runtime *above* the transport, one
/// co-located backend per shard).
///
/// `workers > 1` builds the [`ThreadPerCoreExecutor`] cross-thread hop: one
/// coordinator-owned scheduling loop above this backend issues every turn in
/// exact global order, and each [`RequestExecutor::execute_measured`] call is
/// placed on one of `workers` worker OS threads by the least-loaded sticky
/// router over an unbounded mpsc command queue, driven to terminal by that
/// thread's worker-local
/// [`WorkerSink`], and returned over a oneshot reply. This is the
/// [`DispatchMode::Centralized`] placement (see
/// [`crate::phase::centralized::run_centralized`]); it reproduces exact
/// request-to-thread assignment order, which `Independent`'s per-thread loops
/// cannot guarantee.
///
/// [`DispatchMode::Independent`]: aiperf_core::config::model::DispatchMode::Independent
/// [`DispatchMode::Centralized`]: aiperf_core::config::model::DispatchMode::Centralized
pub fn build_native<B: ExecutionSinkBuilder>(
    builder: B,
    workers: usize,
    coordinator_clock: Rc<dyn Clock>,
    real_clock_anchor: RealClockAnchor,
    worker_labels: Option<Arc<[Arc<str>]>>,
) -> Result<Rc<dyn RequestExecutor>> {
    ensure!(workers > 0, "execution workers must be positive");
    if workers == 1 {
        // A co-located sink runs on the caller's own thread, so the caller — not a
        // worker — attributes the record; see `run_centralized`.
        let sink = builder.build_sink(coordinator_clock.clone(), 0)?;
        let materializer = builder.build_credit_materializer()?;
        return Ok(colocated_executor(sink, materializer, coordinator_clock));
    }
    Ok(Rc::new(ThreadPerCoreExecutor::new(
        builder,
        workers,
        coordinator_clock,
        real_clock_anchor,
        worker_labels,
    )?))
}

/// Co-located execution retaining the materializer needed by byte-native gRPC.
///
/// A one-worker scheduled run has no cross-thread credit hop, but gRPC still
/// must materialize its endpoint-owned operation before the scheduler reduces
/// the turn to a transport-neutral command.
pub mod local_backend;
mod report_lifecycle;
#[cfg(all(test, feature = "grpc"))]
use local_backend::CoLocatedExecutor;
pub use local_backend::colocated_executor;
use report_lifecycle::execute_credit_materialization_failure;

/// Native HTTP execution factory.
#[derive(Clone, Copy, Debug, Default)]
pub struct HttpExecutionFactory;

impl RequestExecutorFactory for HttpExecutionFactory {
    fn build(&self, config: ExecutionBackendConfig) -> Result<Rc<dyn RequestExecutor>> {
        self.build_with_http_client(config, ClientConfig::default())
    }

    fn build_with_http_client(
        &self,
        config: ExecutionBackendConfig,
        client: ClientConfig,
    ) -> Result<Rc<dyn RequestExecutor>> {
        let workers = config.workers;
        let coordinator_clock = config.coordinator_clock.clone();
        let anchor = config.real_clock_anchor;
        let worker_labels = config.worker_labels.clone();
        build_native(
            HttpSinkBuilder::from_config_with_client(&config, client),
            workers,
            coordinator_clock,
            anchor,
            worker_labels,
        )
    }
}

/// HTTP executor factory carrying a delegate and the profile's HTTP-local policy.
#[derive(Clone)]
pub struct ConfiguredHttpExecutionFactory {
    delegate: Arc<dyn RequestExecutorFactory>,
    client: ClientConfig,
}

impl ConfiguredHttpExecutionFactory {
    /// Retain the delegate and resolved HTTP-local policy until worker sinks build.
    pub fn new(delegate: Arc<dyn RequestExecutorFactory>, client: ClientConfig) -> Self {
        Self { delegate, client }
    }
}

impl RequestExecutorFactory for ConfiguredHttpExecutionFactory {
    fn build(&self, config: ExecutionBackendConfig) -> Result<Rc<dyn RequestExecutor>> {
        self.delegate
            .build_with_http_client(config, self.client.clone())
    }
}

/// Construct one worker-local HTTP [`TransportSink`].
///
/// The arguments are the flat spill of the `ExecutionBackendConfig` fields this
/// single caller already holds; bundling them again would only move the same
/// list one level down.
#[allow(clippy::too_many_arguments)]
pub fn prepare_transport_sink(
    clock: Rc<dyn Clock>,
    start_ns: i64,
    base_urls: &[String],
    model: String,
    transport: TransportSinkConfig,
    prepared_endpoints: Option<&dyn PreparedEndpointTableFactory>,
    raw_enabled: bool,
    token_accounting: Option<RecordTokenAccounting>,
) -> Result<TransportSink> {
    let sink = TransportSink::new_multi_configured(clock, start_ns, base_urls, model, transport)?;
    // Without a raw artifact nothing reads the retained responses, so release
    // them on this worker instead of on whichever thread consumes the record.
    sink.set_retain_raw_responses(raw_enabled);
    let sink = match prepared_endpoints {
        Some(factory) => sink.with_prepared_endpoints(Rc::new(factory.prepare_worker()?)),
        None => sink,
    };
    Ok(sink.with_optional_token_accounting(token_accounting))
}

/// Shared scalar custody for one report; payload and observer stay worker-local.
struct ReportLease {
    uuid: Uuid,
    sequence: u64,
    demand: aiperf_core::request_execution::dispatch::ReportDemand,
    settlement: std::sync::OnceLock<OperationSettlement>,
    control: std::sync::OnceLock<OperationControlFacts>,
    // 0 unsent, 1 delivered, 2 acknowledged, 3 failed, 4 recovery,
    // 5 abandoned before delivery, 6 abandoned after delivery.
    delivery: AtomicU8,
    failure: std::sync::OnceLock<RequestReportError>,
    issue: std::sync::OnceLock<Arc<dyn aiperf_core::request_execution::credit::CreditIssue>>,
}

impl ReportLease {
    fn new(
        uuid: Uuid,
        sequence: u64,
        demand: aiperf_core::request_execution::dispatch::ReportDemand,
    ) -> Arc<Self> {
        Arc::new(Self {
            uuid,
            sequence,
            demand,
            settlement: std::sync::OnceLock::new(),
            control: std::sync::OnceLock::new(),
            delivery: AtomicU8::new(0),
            failure: std::sync::OnceLock::new(),
            issue: std::sync::OnceLock::new(),
        })
    }
}

/// Registered obligations one submission inspects while reclaiming delivered
/// ones.
///
/// Bounded so a submission never pays for the whole registry, and large enough
/// that the registry still tracks the live set rather than the run's history.
const REPORT_REGISTRY_PRUNE_SCAN: usize = 8;

/// One worker's report registry: every report obligation the coordinator still
/// owns, plus the registration order used to reclaim delivered ones.
///
/// Only the report barrier and worker-loss recovery read this, and both treat
/// `delivery == 2` as resolved with no failure, so a delivered obligation is
/// dead weight the moment it appears. A full sweep on every submission would
/// cost O(in-flight) on the coordinator thread this mode is bounded by, so
/// [`Self::prune`] walks a bounded slice of the registration order instead.
#[derive(Default)]
struct ReportRegistry {
    leases: HashMap<Uuid, Arc<ReportLease>>,
    /// Uuids in registration order. An obligation still outstanding when the
    /// cursor reaches it is rotated to the back, so the walk always makes
    /// progress and every entry is eventually revisited.
    order: VecDeque<Uuid>,
}

impl ReportRegistry {
    /// Reclaim up to [`REPORT_REGISTRY_PRUNE_SCAN`] delivered obligations,
    /// resuming where the previous call stopped.
    ///
    /// Only `delivery == 2` is dropped: states 0/1 are still in flight, and
    /// 3/4/5/6 are what the barrier and recovery still read.
    fn prune(&mut self) {
        for _ in 0..REPORT_REGISTRY_PRUNE_SCAN {
            let Some(uuid) = self.order.pop_front() else {
                return;
            };
            match self.leases.get(&uuid) {
                // Already rolled back by an unaccepted submission or a
                // rejected credit.
                None => {}
                Some(lease) if lease.delivery.load(Ordering::Acquire) == 2 => {
                    self.leases.remove(&uuid);
                }
                Some(_) => self.order.push_back(uuid),
            }
        }
    }
}

/// Roll back only a submission that never transferred to the worker queue.
struct PendingReportAdmission<'a> {
    registry: &'a RefCell<ReportRegistry>,
    uuid: Uuid,
    accepted: bool,
}

impl Drop for PendingReportAdmission<'_> {
    fn drop(&mut self) {
        if !self.accepted {
            self.registry.borrow_mut().leases.remove(&self.uuid);
        }
    }
}

/// One accepted worker-local operation and its report completion obligation.
struct ReportEntry {
    lease: Arc<ReportLease>,
    operation_done: bool,
    retained_bytes: usize,
}

/// Ceiling on retained-but-unaccepted report payload bytes per execution worker.
///
/// The report tail is the completed operations whose report the record processor
/// has not accepted yet. Execution completion returns its credit before report
/// acceptance, so the tail is not bounded by active concurrency: a sustained
/// producer/processor imbalance grows it until the process runs out of memory.
/// This budget is the bound. The worker stops accepting new commands
/// while the tail is at or above it and resumes as soon as the processor accepts
/// a report.
///
/// The 64 MiB admission threshold is per execution worker; processor backlog
/// diagnostics have their own counters and lifetimes. Worker count is resolved
/// from CPU/runtime/concurrency policy, not a fixed default of eight. In-flight
/// operations may overshoot the threshold before further admission pauses.
pub const REPORT_TAIL_BUDGET_BYTES: usize = 64 * 1024 * 1024;

#[derive(Default)]
struct WorkerReports {
    next_sequence: Cell<u64>,
    accepting: Cell<bool>,
    sealed: Cell<bool>,
    entries: RefCell<HashMap<Uuid, ReportEntry>>,
    /// Live entries keyed by acceptance sequence, so `cohort_done` is a
    /// boundary lookup rather than a scan of every entry. The barrier/seal
    /// phase asks once per worker-loop iteration, where a scan of every entry
    /// would cost O(in-flight) per iteration.
    live_sequences: RefCell<BTreeMap<u64, u32>>,
    /// Live entries whose operation has not settled, so `operations_done` is a
    /// counter rather than a scan of every entry.
    operations_outstanding: Cell<usize>,
    failures: RefCell<Vec<(u64, Uuid, RequestReportError)>>,
    sender: RefCell<Option<Arc<dyn RequestReportDestination>>>,
    changed: Notify,
    pending_bytes: Cell<usize>,
    high_water_count: Cell<usize>,
    high_water_bytes: Cell<usize>,
    /// Whether this worker has already disclosed that admission paused at the
    /// report-tail budget. One warning per worker per run.
    tail_throttled: Cell<bool>,
    /// Placement-wide latch read by the coordinator when it builds the final
    /// artifact. Atomic because threaded workers outlive their caller's poll.
    run_tail_throttled: Arc<AtomicBool>,
}

impl WorkerReports {
    fn with_run_tail_throttled(run_tail_throttled: Arc<AtomicBool>) -> Self {
        Self {
            run_tail_throttled,
            ..Self::default()
        }
    }

    fn configure(&self, sender: Arc<dyn RequestReportDestination>) -> Result<()> {
        ensure!(
            self.sender.borrow().is_none(),
            "report delivery was configured twice"
        );
        *self.sender.borrow_mut() = Some(sender);
        self.accepting.set(true);
        Ok(())
    }

    fn accept(
        self: &Rc<Self>,
        uuid: Uuid,
        demand: aiperf_core::request_execution::dispatch::ReportDemand,
    ) -> Result<ReportTicket> {
        ensure!(
            self.accepting.get() && !self.sealed.get(),
            "report admission is closed"
        );
        let sequence = self
            .next_sequence
            .get()
            .checked_add(1)
            .ok_or_else(|| anyhow!("report acceptance sequence exhausted"))?;
        self.accept_lease(ReportLease::new(uuid, sequence, demand))
    }

    fn accept_lease(self: &Rc<Self>, lease: Arc<ReportLease>) -> Result<ReportTicket> {
        let uuid = lease.uuid;
        let sequence = lease.sequence;
        ensure!(
            self.accepting.get() && !self.sealed.get(),
            "report admission is closed"
        );
        let mut entries = self.entries.borrow_mut();
        ensure!(
            !entries.contains_key(&uuid),
            "request UUID already has an accepted report"
        );
        self.next_sequence
            .set(self.next_sequence.get().max(sequence));
        entries.insert(
            uuid,
            ReportEntry {
                lease: lease.clone(),
                operation_done: false,
                retained_bytes: 0,
            },
        );
        *self
            .live_sequences
            .borrow_mut()
            .entry(sequence)
            .or_default() += 1;
        self.operations_outstanding
            .set(self.operations_outstanding.get().saturating_add(1));
        self.high_water_count
            .set(self.high_water_count.get().max(entries.len()));
        Ok(ReportTicket {
            reports: self.clone(),
            uuid,
            lease,
            finished: false,
        })
    }

    fn cohort(&self) -> u64 {
        self.next_sequence.get()
    }

    /// Whether this worker may accept another command without growing the
    /// unaccepted report tail past [`REPORT_TAIL_BUDGET_BYTES`].
    ///
    /// Once admission is closed or sealed, the budget no longer gates work.
    /// A seal queued on the worker channel still waits behind this predicate:
    /// progress requires processor acknowledgement or report abandonment to
    /// release bytes and notify the worker.
    fn has_tail_capacity(&self) -> bool {
        !self.accepting.get()
            || self.sealed.get()
            || self.pending_bytes.get() < REPORT_TAIL_BUDGET_BYTES
    }

    /// Disclose the first admission pause on this worker, once per run.
    fn note_tail_throttle(&self) {
        self.run_tail_throttled.store(true, Ordering::Release);
        if self.tail_throttled.replace(true) {
            return;
        }
        tracing::warn!(
            pending_bytes = self.pending_bytes.get(),
            pending_reports = self.entries.borrow().len(),
            budget_bytes = REPORT_TAIL_BUDGET_BYTES,
            high_water_reports = self.high_water_count.get(),
            high_water_bytes = self.high_water_bytes.get(),
            "request report backlog reached its per-worker budget; admission paused until the \
             record processor catches up"
        );
    }

    /// Mark one live entry's operation settled. A second call for the same
    /// entry is a no-op, so the outstanding counter stays exact.
    fn settle_operation(&self, uuid: Uuid) {
        if let Some(entry) = self.entries.borrow_mut().get_mut(&uuid)
            && !entry.operation_done
        {
            entry.operation_done = true;
            self.operations_outstanding
                .set(self.operations_outstanding.get().saturating_sub(1));
        }
    }

    /// Retire the barrier bookkeeping of an entry that just left `entries`.
    fn release_entry(&self, entry: &ReportEntry) {
        if !entry.operation_done {
            self.operations_outstanding
                .set(self.operations_outstanding.get().saturating_sub(1));
        }
        let mut live = self.live_sequences.borrow_mut();
        if let Some(count) = live.get_mut(&entry.lease.sequence) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                live.remove(&entry.lease.sequence);
            }
        }
    }

    fn cohort_done(&self, cohort: u64) -> bool {
        self.live_sequences
            .borrow()
            .range(..=cohort)
            .next()
            .is_none()
    }

    fn operations_done(&self) -> bool {
        self.operations_outstanding.get() == 0
    }

    fn cohort_result(&self, cohort: u64) -> Result<()> {
        let failures = self.failures.borrow();
        let failures: Vec<_> = failures
            .iter()
            .filter(|(sequence, _, _)| *sequence <= cohort)
            .collect();
        ensure!(
            failures.is_empty(),
            "{} accepted request report(s) failed: {:?}",
            failures.len(),
            failures
        );
        Ok(())
    }

    async fn wait(&self, cohort: u64) -> Result<()> {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.cohort_done(cohort) {
                return self.cohort_result(cohort);
            }
            changed.await;
        }
    }

    async fn wait_operations(&self) {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.operations_done() {
                return;
            }
            changed.await;
        }
    }

    fn update_bytes(&self, uuid: Uuid, bytes: usize) {
        let mut entries = self.entries.borrow_mut();
        if let Some(entry) = entries.get_mut(&uuid) {
            let pending = self
                .pending_bytes
                .get()
                .saturating_sub(entry.retained_bytes)
                .saturating_add(bytes);
            entry.retained_bytes = bytes;
            self.pending_bytes.set(pending);
            self.high_water_bytes
                .set(self.high_water_bytes.get().max(pending));
        }
    }
}

struct ReportTicket {
    reports: Rc<WorkerReports>,
    uuid: Uuid,
    lease: Arc<ReportLease>,
    finished: bool,
}

impl ReportTicket {
    fn freeze_report(&self, report: &PendingRequestReport) {
        if let Some(settlement) = report.settlement {
            let _ = self.lease.settlement.set(settlement);
        }
        if let Some(control) = report.control {
            let _ = self.lease.control.set(control);
        }
        self.reports
            .update_bytes(self.uuid, report.retained_bytes());
    }

    fn operation_done(&self, report: &PendingRequestReport) {
        self.freeze_report(report);
        self.reports.settle_operation(self.uuid);
        self.reports.changed.notify_waiters();
    }

    async fn fail_unstarted(mut self, error: RequestReportError) {
        self.reports.settle_operation(self.uuid);
        self.reports.changed.notify_waiters();
        self.deliver_result(Err(error)).await;
    }

    /// Intake failed before Issue delivery; settle locally without inventing a report.
    fn fail_without_delivery(mut self, error: RequestReportError) {
        self.reports.settle_operation(self.uuid);
        self.finish(Some(error));
    }

    fn finish(&mut self, error: Option<RequestReportError>) {
        if let Some(entry) = self.reports.entries.borrow_mut().remove(&self.uuid) {
            self.reports.release_entry(&entry);
            self.reports.pending_bytes.set(
                self.reports
                    .pending_bytes
                    .get()
                    .saturating_sub(entry.retained_bytes),
            );
            self.lease
                .delivery
                .store(if error.is_some() { 3 } else { 2 }, Ordering::Release);
            if let Some(error) = error {
                let _ = self.lease.failure.set(error.clone());
                self.reports
                    .failures
                    .borrow_mut()
                    .push((entry.lease.sequence, self.uuid, error));
            }
        }
        self.finished = true;
        self.reports.changed.notify_waiters();
    }

    async fn deliver(
        mut self,
        observer: &NativeMetricsObserver,
        report: &mut PendingRequestReport,
    ) {
        if report.demand != self.lease.demand {
            let _ = aiperf_core::request_execution::measure::reconcile_failed_request_report(
                observer, report,
            );
            self.deliver_result(Err(RequestReportError::InvalidLifecycle))
                .await;
            return;
        }
        let result = std::panic::AssertUnwindSafe(
            aiperf_core::request_execution::measure::complete_request_report(observer, report),
        )
        .catch_unwind()
        .await
        .unwrap_or(Err(RequestReportError::TaskPanicked));
        if result.is_err() {
            let _ = aiperf_core::request_execution::measure::reconcile_failed_request_report(
                observer, report,
            );
        }
        self.deliver_result(result).await;
    }

    async fn deliver_result(
        &mut self,
        result: std::result::Result<
            aiperf_core::request_execution::dispatch::ReadyRequestReport,
            RequestReportError,
        >,
    ) {
        let original = result.as_ref().err().cloned();
        let receipt = result.as_ref().ok().map(|ready| ready.receipt);
        if let Ok(ready) = &result {
            self.reports.update_bytes(self.uuid, ready.retained_bytes());
        }
        let sender = self.reports.sender.borrow().clone();
        let (accepted, acknowledgement) = oneshot::channel();
        let sent = sender.is_some_and(|sender| {
            sender
                .deliver(RequestReportDelivery {
                    uuid: self.uuid,
                    result,
                    accepted,
                })
                .is_ok()
        });
        if !sent {
            self.finish(Some(original.unwrap_or(RequestReportError::DeliveryClosed)));
            return;
        }
        self.lease.delivery.store(1, Ordering::Release);
        let error = match acknowledgement.await {
            Ok(Ok(actual)) if receipt == Some(actual) => original,
            Ok(Ok(_)) => Some(original.unwrap_or(RequestReportError::InvalidLifecycle)),
            Ok(Err(error)) => Some(original.unwrap_or(error)),
            Err(_) => Some(original.unwrap_or(RequestReportError::DeliveryClosed)),
        };
        self.finish(error);
    }
}

impl Drop for ReportTicket {
    fn drop(&mut self) {
        if !self.finished {
            let delivered = self.lease.delivery.load(Ordering::Acquire) == 1;
            self.finish(Some(RequestReportError::TaskPanicked));
            self.lease
                .delivery
                .store(if delivered { 6 } else { 5 }, Ordering::Release);
        }
    }
}

/// One worker's reply for a single dispatched command.
struct WorkerReply {
    outcome: Result<MeasuredOutcome>,
}

/// A completed byte-native gRPC reply whose resident session still belongs to
/// the worker until the coordinator accepts the buffered delivery.
struct GrpcWorkerCompletion {
    reply: WorkerReply,
    accepted: oneshot::Sender<()>,
    committed: oneshot::Receiver<Result<()>>,
}

/// Everything a worker reports back about one hopped request, in the order it
/// happens.
///
/// One ordered stream rather than a channel per event kind. The coordinator is
/// this mode's throughput bound, so its per-request cost is the whole budget:
/// one `recv` loop over one channel is cheaper per request than several
/// channels plus a multi-branch `select!` held live for each request's full
/// lifetime. Ordering is preserved by the channel itself, so TTFT still lands
/// before completion and the prefill slot is still released early.
#[allow(clippy::large_enum_variant)]
enum WorkerEvent {
    /// Captured client HTTP start observed before the request was sent.
    Started(i64),
    /// First token observed; releases the prefill slot.
    FirstToken(i64),
    /// One endpoint-normalized frame, for runs with a live response observer.
    Response(ParsedResponse),
    /// Terminal reply. Always last for a given request.
    Completed(Box<WorkerReply>),
    /// gRPC terminal awaiting coordinator acceptance before its worker-local
    /// resident session may advance.
    GrpcCompleted(Box<GrpcWorkerCompletion>),
}

/// One measured turn hopped from the coordinator loop to a worker thread.
struct WorkerCommand {
    report_lease: Arc<ReportLease>,
    turn: PreparedTurn,
    context: MeasuredContext,
    events: mpsc::UnboundedSender<WorkerEvent>,
    /// Whether the coordinator has a live response observer. With one merged
    /// event stream the flag must be stated explicitly rather than inferred
    /// from a dedicated channel's presence.
    wants_responses: bool,
    cancellation: PlacementCancellation,
}

/// One scheduled gRPC turn that must retain its session binding until a worker
/// materializes the endpoint-owned byte-native operation.
///
/// Unlike [`CreditCommand`], the coordinator awaits this command because its
/// external cancellation handle is scoped to this one turn. The operation is
/// built on the selected worker so centralized execution does not move
/// protobuf materialization onto the issuer.
struct CancellableGrpcCommand {
    report_lease: Arc<ReportLease>,
    turn: PreparedTurn,
    context: MeasuredContext,
    events: mpsc::UnboundedSender<WorkerEvent>,
    cancellation: CancellationToken,
}

/// Whether a terminal response may advance a worker-local session.
/// gRPC request cancellation (499) retains produced partial content like the
/// oracle; an HTTP task/phase Canceled abort does not. Rejected never commits.
fn should_commit_terminal(terminal: ReplayTerminalStatus, is_grpc: bool) -> bool {
    terminal != ReplayTerminalStatus::Rejected
        && (is_grpc || terminal != ReplayTerminalStatus::Canceled)
}

/// Discards a worker-materialized resident session unless its terminal
/// response is explicitly committed.
struct MaterializedSessionGuard {
    materializer: Rc<dyn CreditMaterializer>,
    identity: aiperf_core::model::exchange::credit::CreditIdentity,
    /// The materialized turn's request UUID: the session generation this
    /// guard may commit or discard.
    request_id: Uuid,
    committed: bool,
}

impl MaterializedSessionGuard {
    fn new(
        materializer: Rc<dyn CreditMaterializer>,
        identity: aiperf_core::model::exchange::credit::CreditIdentity,
        request_id: Uuid,
    ) -> Self {
        Self {
            materializer,
            identity,
            request_id,
            committed: false,
        }
    }

    async fn commit(
        mut self,
        response: aiperf_core::model::exchange::credit::TurnResponse,
        grpc_commit: Option<Box<aiperf_core::endpoints::GrpcSequenceCommit>>,
    ) -> Result<()> {
        std::panic::AssertUnwindSafe(self.materializer.record_completed_response(
            &self.identity,
            self.request_id,
            response,
            grpc_commit,
        ))
        .catch_unwind()
        .await
        .map_err(|_| anyhow!("materializer response commit panicked"))??;
        self.committed = true;
        Ok(())
    }
}

impl Drop for MaterializedSessionGuard {
    fn drop(&mut self) {
        if !self.committed {
            self.materializer
                .discard_session(&self.identity, self.request_id);
        }
    }
}

/// One credit ROUTED to a worker thread, which then owns the request for its
/// whole lifetime and returns the credit out of band.
///
/// The difference from [`WorkerCommand`] is entirely on the return path. A
/// hopped command carries its own reply channel because one coordinator future
/// is parked on it; a credit carries a clone of the placement's single shared
/// return stream and tags every report with the request `uuid`, because the
/// coordinator has already moved on and drains all workers from one loop.
struct CreditCommand {
    report_lease: Arc<ReportLease>,
    turn: PreparedTurn,
    context: MeasuredContext,
    /// Index of the worker this credit was routed to, echoed back on every
    /// report so the coordinator can release the right worker's depth.
    worker: usize,
    events: CreditReportTx,
    lease: Arc<CreditLease>,
    /// Placement-wide latch fired by [`CreditTransport::cancel_credits`]:
    /// run-wide teardown cancels every credit at once.
    cancellation: PlacementCancellation,
    /// This credit's own routed cancellation (the issuer's per-credit token,
    /// a child of the workload's per-turn token when it has one), fired by the
    /// workload or by its phase's grace escalation.
    turn_cancellation: CreditCancellation,
    /// Live response frames the issuer asked to observe.
    responses: CreditResponses,
}

/// One routed credit after worker-local materialization selected its transport shape.
struct PreparedCreditCommand {
    dispatch: PreparedCreditDispatch,
    context: MeasuredContext,
    worker: usize,
    events: CreditReportTx,
    lease: Arc<CreditLease>,
    cancellation: PlacementCancellation,
    turn_cancellation: CreditCancellation,
    responses: CreditResponses,
    /// Deferred identity retained until terminal so successful response state
    /// can be committed before its continuation materializes.
    materialized_identity: Option<aiperf_core::model::exchange::credit::CreditIdentity>,
}

enum PreparedCreditDispatch {
    Turn(Box<PreparedTurn>),
    Grpc(Box<PreparedGrpcDispatch>),
}

impl PreparedCreditDispatch {
    fn uuid(&self) -> Uuid {
        match self {
            Self::Turn(turn) => turn.request.uuid,
            Self::Grpc(dispatch) => dispatch.turn().request.uuid,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum CreditState {
    AcceptedQueued = 0,
    Running = 1,
    Abandoned = 2,
    TerminalPublished = 3,
    RecoveryStaged = 4,
}

const CREDIT_STATE_MASK: u8 = 0x0f;

// The coordinator owns UUID lookup; this one-word lease is the only state a
// worker shares back. State ownership must change in one CAS so terminal
// publication and exit recovery cannot both claim the credit.
struct CreditLease {
    state: AtomicU8,
}

impl CreditLease {
    fn accepted() -> Self {
        Self {
            state: AtomicU8::new(CreditState::AcceptedQueued as u8),
        }
    }

    #[expect(
        clippy::unreachable,
        reason = "invariant: the lease's atomic only ever stores CreditState discriminants"
    )]
    fn credit_state(raw: u8) -> CreditState {
        match raw & CREDIT_STATE_MASK {
            value if value == CreditState::AcceptedQueued as u8 => CreditState::AcceptedQueued,
            value if value == CreditState::Running as u8 => CreditState::Running,
            value if value == CreditState::Abandoned as u8 => CreditState::Abandoned,
            value if value == CreditState::TerminalPublished as u8 => {
                CreditState::TerminalPublished
            }
            value if value == CreditState::RecoveryStaged as u8 => CreditState::RecoveryStaged,
            _ => unreachable!("credit lease contains an invalid state"),
        }
    }

    fn current_state(&self) -> CreditState {
        Self::credit_state(self.state.load(Ordering::Acquire))
    }

    fn mark_running(&self) -> bool {
        self.state
            .compare_exchange(
                CreditState::AcceptedQueued as u8,
                CreditState::Running as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    fn mark_abandoned(&self) {
        let mut current = self.state.load(Ordering::Acquire);
        loop {
            if !matches!(
                Self::credit_state(current),
                CreditState::AcceptedQueued | CreditState::Running
            ) {
                return;
            }
            let abandoned = CreditState::Abandoned as u8;
            match self.state.compare_exchange_weak(
                current,
                abandoned,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(observed) => current = observed,
            }
        }
    }

    fn claim_terminal(&self) -> bool {
        let mut current = self.state.load(Ordering::Acquire);
        loop {
            if matches!(
                Self::credit_state(current),
                CreditState::TerminalPublished | CreditState::RecoveryStaged
            ) {
                return false;
            }
            match self.state.compare_exchange_weak(
                current,
                CreditState::TerminalPublished as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(observed) => current = observed,
            }
        }
    }

    fn claim_recovery(&self, include_owned: bool) -> bool {
        let mut current = self.state.load(Ordering::Acquire);
        loop {
            let state = Self::credit_state(current);
            let is_recoverable = state == CreditState::Abandoned
                || (include_owned
                    && matches!(state, CreditState::AcceptedQueued | CreditState::Running));
            if !is_recoverable {
                return false;
            }
            match self.state.compare_exchange_weak(
                current,
                CreditState::RecoveryStaged as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(observed) => current = observed,
            }
        }
    }
}

struct CreditReportEnvelope {
    report: WorkerCreditReport,
}

#[derive(Clone)]
struct CreditReportTx {
    main: mpsc::UnboundedSender<CreditReportEnvelope>,
    worker: usize,
}

impl CreditReportTx {
    fn try_send_first_token(&self, report: WorkerCreditReport) {
        // The main report lane is unbounded, so a first-token report is always
        // accepted on it.
        let _ = self.main.send(CreditReportEnvelope { report });
    }

    async fn publish_terminal(&self, lease: &CreditLease, report: WorkerCreditReport) -> bool {
        // An unbounded lane has no permit to reserve, so this is a best-effort
        // pre-check: it narrows, but cannot close, the window between observing
        // the lane open and sending. A close inside that window spends the claim
        // on an undeliverable report, which is unobservable here because the
        // lane closes only at teardown.
        if self.main.is_closed() {
            return false;
        }
        if !lease.claim_terminal() {
            return false;
        }
        self.main.send(CreditReportEnvelope { report }).is_ok()
    }
}

struct CreditTaskGuard<'a> {
    lease: &'a CreditLease,
}

impl<'a> CreditTaskGuard<'a> {
    fn new(lease: &'a CreditLease) -> Self {
        Self { lease }
    }
}

impl Drop for CreditTaskGuard<'_> {
    fn drop(&mut self) {
        self.lease.mark_abandoned();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RecoveryScope {
    None,
    UnexpectedExit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkerExitReason {
    Graceful,
    Unexpected,
}

struct WorkerExitNotice {
    worker: usize,
    reason: WorkerExitReason,
}

struct WorkerExitGuard {
    worker: usize,
    reason: WorkerExitReason,
    notices: mpsc::UnboundedSender<WorkerExitNotice>,
}

impl WorkerExitGuard {
    fn new(worker: usize, notices: mpsc::UnboundedSender<WorkerExitNotice>) -> Self {
        Self {
            worker,
            reason: WorkerExitReason::Unexpected,
            notices,
        }
    }

    fn mark_graceful(&mut self) {
        self.reason = WorkerExitReason::Graceful;
    }
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        let notice = WorkerExitNotice {
            worker: self.worker,
            reason: self.reason,
        };
        if let Err(error) = self.notices.send(notice) {
            tracing::error!(
                worker = self.worker,
                error = %error,
                "failed to publish execution worker exit"
            );
        }
    }
}

/// Control-plane message multiplexed onto each worker's command channel.
enum WorkerMessage {
    /// Build the worker-local observer from the single resolved metrics
    /// configuration and run origin before any measured command.
    Configure {
        config: MetricsConfig,
        origin_ns: i64,
        reports: Arc<dyn RequestReportDestination>,
    },
    /// Wait for the accepted cohort without sealing admission or observers.
    FinishReports {
        cohort: u64,
        reply: oneshot::Sender<Result<()>>,
    },
    /// Close operation admission, perform transport cleanup, and seal reports.
    SealReports {
        cohort: u64,
        reply: oneshot::Sender<Result<()>>,
    },
    /// Execute one prepared turn (buffered or measured).
    Command(Box<WorkerCommand>),
    /// Materialize and execute one byte-native gRPC turn with its per-request
    /// external cancellation token.
    CancellableGrpc(Box<CancellableGrpcCommand>),
    /// Execute one routed credit, reporting on the shared return stream.
    Credit(Box<CreditCommand>),
    /// Release a retired session's worker-local transport state on the
    /// worker its sticky binding pinned it to.
    CloseSession(String),
    /// Finalize the sealed observer and return its records without stopping execution.
    Drain {
        end_ns: i64,
        reply: std::sync::mpsc::SyncSender<Result<Vec<(Uuid, RecordIngest)>>>,
    },
    /// Move the sealed observer's records directly to its configured destination.
    TransferRecords {
        end_ns: i64,
        reply: std::sync::mpsc::SyncSender<Result<()>>,
    },
    #[cfg(any(test, feature = "test-util"))]
    PauseWorker {
        entered: std::sync::mpsc::SyncSender<()>,
        release: oneshot::Receiver<()>,
    },
    #[cfg(feature = "test-util")]
    CreditTaskStats {
        reply: oneshot::Sender<(usize, usize)>,
    },
    #[cfg(test)]
    PanicWorker,
}

/// Cross-thread cancellation handle for a single in-flight worker command.
///
/// Dropping the coordinator's dispatch future (e.g. the scheduler cancelled the
/// turn) fires this so the worker aborts its transport round-trip instead of
/// running to completion on a request nobody is waiting for.
#[derive(Clone)]
struct PlacementCancellation {
    cancelled: Arc<AtomicBool>,
    token: CancellationToken,
}

impl PlacementCancellation {
    fn new() -> Self {
        Self::from_token(CancellationToken::new())
    }

    fn from_token(token: CancellationToken) -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            token,
        }
    }

    fn cancel(&self) {
        if !self.cancelled.swap(true, Ordering::AcqRel) {
            self.token.cancel();
        }
    }

    fn token(&self) -> CancellationToken {
        self.token.clone()
    }
}

/// Cancels one worker-local token when its awaiting coordinator future drops.
///
/// The token is a child of the workload's external per-turn token, so either
/// the authored cancellation or coordinator teardown reaches the worker. A
/// normal terminal reply disarms the guard after endpoint cleanup completes.
struct CancellationTokenGuard {
    cancellation: CancellationToken,
    armed: bool,
}

impl CancellationTokenGuard {
    fn new(cancellation: CancellationToken) -> Self {
        Self {
            cancellation,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancellationTokenGuard {
    fn drop(&mut self) {
        if self.armed {
            self.cancellation.cancel();
        }
    }
}

struct RecoveryReportAck {
    lease: Arc<ReportLease>,
    acknowledgement: oneshot::Receiver<
        Result<
            aiperf_core::request_execution::dispatch::ReportCompletionReceipt,
            RequestReportError,
        >,
    >,
}

/// Generic thread-per-core placement behind the single dispatcher.
///
/// One worker loop for every transport: the sink type is the only variable,
/// supplied by `B::Sink`. Worker threads, measurement, drain, cancellation, and
/// streaming are written once here. Placement is least-loaded sticky routing,
/// the sole centralized worker-assignment policy: every credit routes through
/// `CentralizedRouterAdapter`, the Python-parity `StickyCreditRouter` port.
struct ThreadPerCoreExecutor<B: ExecutionSinkBuilder> {
    senders: RefCell<Option<Vec<mpsc::UnboundedSender<WorkerMessage>>>>,
    threads: RefCell<Vec<JoinHandle<Result<()>>>>,
    execution_workers: Vec<ExecutionWorker>,
    /// Per-worker in-flight depth. Single-threaded coordinator, so plain `Cell`s.
    /// Tracked alongside `centralized_router`'s own load/fairness state
    /// (recovery accounting reads this field directly).
    inflight: Vec<WorkerLoad>,
    /// The Python-parity `StickyCreditRouter` adapter that owns every
    /// worker-assignment decision this executor makes.
    centralized_router: CentralizedRouterAdapter,
    run_origin_ns: Cell<Option<i64>>,
    submission_sequence: Cell<u64>,
    admission_closed: Cell<bool>,
    reports_sealed: Cell<bool>,
    report_senders: RefCell<Option<Vec<Arc<dyn RequestReportDestination>>>>,
    report_tail_throttled: Arc<AtomicBool>,
    report_registries: Vec<RefCell<ReportRegistry>>,
    recovery_report_acks: RefCell<Vec<RecoveryReportAck>>,
    worker_exit_seen: Vec<Cell<bool>>,
    dimension_sink: B::Sink,
    /// Push-mode return stream, shared by every worker and drained by one
    /// coordinator loop. Built eagerly because it costs one channel per run.
    credit_returns: CreditReturnStream,
    /// Coordinator-owned accepted credits, indexed by worker and retained until
    /// the coordinator consumes their terminal publication. Workers share only
    /// each entry's atomic lease, never this map.
    credit_registries: Vec<RefCell<HashMap<Uuid, Arc<CreditLease>>>>,
    /// Workers whose unexpected exit still owns accepted credits that have not
    /// yet been staged for recovery.
    recovering_workers: Vec<Cell<RecoveryScope>>,
    /// Workers with recovery liabilities, queued once and revisited only when
    /// an exit or synthetic dequeue creates useful recovery work.
    recovery_queue: RefCell<VecDeque<usize>>,
    /// Placement-wide cancellation latch shared by every pushed command.
    credit_cancellation: PlacementCancellation,
    /// Execution worker threads this placement has lost unexpectedly, counted
    /// monotonically for the whole run.
    ///
    /// Local recovery already handles the loss itself; this exists so an owner
    /// ABOVE the placement can report it. Under controller-owned routing the
    /// worker group surfaces it to the controller as
    /// `WorkerCreditEvent::WorkerLost`, which is the only way a loss inside one
    /// worker-group process becomes visible run-wide — the controller's own
    /// liveness sweep sees a whole silent process, never a thread within a
    /// process that is still speaking.
    lost_workers: Cell<u64>,
}

/// The coordinator's end of the push return stream.
struct CreditReturnStream {
    sender: mpsc::UnboundedSender<CreditReportEnvelope>,
    /// Borrowed only inside a `poll_recv` call, never across an await, so no
    /// other borrow can collide with the single drain loop.
    receiver: RefCell<mpsc::UnboundedReceiver<CreditReportEnvelope>>,
    exit_receiver: RefCell<mpsc::UnboundedReceiver<WorkerExitNotice>>,
    synthetic_returns: RefCell<VecDeque<CreditReportEnvelope>>,
    poll_synthetic_first: Cell<bool>,
}

enum CreditStreamItem {
    Report(CreditReportEnvelope),
    Synthetic(CreditReportEnvelope),
    Exit(WorkerExitNotice),
}

enum CreditEnqueueResult {
    Accepted,
    Closed(Box<CreditCommand>),
}

impl CreditReturnStream {
    fn poll_next(&self, context: &mut TaskContext<'_>) -> Poll<Option<CreditStreamItem>> {
        if self.poll_synthetic_first.get()
            && let Some(report) = self.synthetic_returns.borrow_mut().pop_front()
        {
            self.poll_synthetic_first.set(false);
            return Poll::Ready(Some(CreditStreamItem::Synthetic(report)));
        }
        if let Poll::Ready(Some(report)) = self.receiver.borrow_mut().poll_recv(context) {
            self.poll_synthetic_first.set(true);
            return Poll::Ready(Some(CreditStreamItem::Report(report)));
        }
        if !self.poll_synthetic_first.get()
            && let Some(report) = self.synthetic_returns.borrow_mut().pop_front()
        {
            self.poll_synthetic_first.set(false);
            return Poll::Ready(Some(CreditStreamItem::Synthetic(report)));
        }
        if let Poll::Ready(Some(notice)) = self.exit_receiver.borrow_mut().poll_recv(context) {
            return Poll::Ready(Some(CreditStreamItem::Exit(notice)));
        }
        Poll::Pending
    }
}

/// Decrements a worker's in-flight counter on drop, so a cancelled or
/// early-returning command still releases its depth slot, regardless of
/// routing policy.
struct InflightGuard<'a> {
    slot: &'a Cell<usize>,
}

impl<'a> InflightGuard<'a> {
    fn new(slot: &'a Cell<usize>) -> Self {
        slot.set(slot.get().saturating_add(1));
        Self { slot }
    }
}

impl Drop for InflightGuard<'_> {
    fn drop(&mut self) {
        self.slot.set(self.slot.get().saturating_sub(1));
    }
}

/// Settles a routed credit's router-side reservation
/// on drop, so `execute_command`'s awaited (hop) path releases it on EVERY
/// return path (completion, cancellation, error) exactly once -- the
/// `execute_command` analogue of `send_credit`'s settle-on-terminal-report
/// call in `next_credit_report`. Unlike the push path there is no
/// `credit_registries` dedup to race here: one coordinator future is parked
/// on this one command for its whole lifetime.
struct CentralizedSettleGuard<'a> {
    adapter: &'a CentralizedRouterAdapter,
    worker: usize,
    uuid: Uuid,
}

impl Drop for CentralizedSettleGuard<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.adapter.settle(self.worker, self.uuid) {
            tracing::error!(
                worker = self.worker,
                uuid = %self.uuid,
                error = %error,
                "centralized router: failed to settle a completed command"
            );
        }
    }
}

/// Per-worker in-flight depth, read by the recovery machinery
/// alongside `CentralizedRouterAdapter`'s own load/fairness tie-break state
/// (`active_sessions`, `virtual_sent_credits`, `last_sent_at` in Python-parity
/// terms, inside `aiperf_workloads::routing::state::RouterState`); this struct keeps only
/// the raw in-flight counter the recovery machinery reads directly.
#[derive(Default)]
pub struct WorkerLoad {
    /// In-flight commands: `+1` on send, `-1` on reply.
    pub inflight: Cell<usize>,
}

impl<B: ExecutionSinkBuilder> ThreadPerCoreExecutor<B> {
    /// Route one credit through the `CentralizedRouterAdapter`, returning
    /// the local worker index it was reserved on.
    ///
    /// AgentX PreparedLinear children carry direct-parent placement separately
    /// from their own materializer and HTTP session identities. Weka SPAWN
    /// children do not reserve their parent's lifetime through FORK refcounts.
    fn route_via_centralized_router(&self, turn: &PreparedTurn) -> Result<usize> {
        self.centralized_router.route(
            turn.request.uuid,
            turn.runtime_session_id.as_str(),
            turn.request.is_final_turn,
            false,
            turn.parent_correlation_id.as_deref(),
            turn.is_spawn,
        )
    }

    /// Release a routing reservation on one
    /// of `send_credit`'s failure paths -- the credit is never going to
    /// reach a worker after all, so its `dispatch_credit` reservation from
    /// `route_via_centralized_router` must not outlive this call.
    ///
    /// This mirrors `next_credit_report`'s normal settlement call rather
    /// than relying on a LATER `worker_loss` (triggered by the same
    /// worker-channel-closed condition that produced this failure) to
    /// eventually discard the stale reservation along with everything else
    /// that worker owns: settling here keeps the router's
    /// `active_credits`/load-bucket state correct from the moment the credit
    /// fails, instead of leaving it wrong until that later `worker_loss` runs.
    fn settle_centralized_router(&self, worker: usize, uuid: Uuid) {
        if let Err(error) = self.centralized_router.settle(worker, uuid) {
            tracing::error!(
                worker,
                %uuid,
                error = %error,
                "centralized router: failed to settle an undispatched credit"
            );
        }
    }

    fn try_enqueue_credit(
        &self,
        worker: usize,
        command: Box<CreditCommand>,
    ) -> Result<CreditEnqueueResult> {
        let sender = self
            .senders
            .borrow()
            .as_ref()
            .and_then(|senders| senders.get(worker).cloned())
            .ok_or_else(|| anyhow!("execution backend is shut down"))?;
        let uuid = command.turn.request.uuid;
        let lease = command.lease.clone();
        let mut entries = self.credit_registries[worker].borrow_mut();
        ensure!(
            !entries.contains_key(&uuid),
            "routed credit {uuid} was already accepted by worker {worker}"
        );
        entries.insert(uuid, lease);
        match sender.send(WorkerMessage::Credit(command)) {
            Ok(()) => Ok(CreditEnqueueResult::Accepted),
            Err(mpsc::error::SendError(WorkerMessage::Credit(command))) => {
                entries.remove(&uuid);
                Ok(CreditEnqueueResult::Closed(command))
            }
            Err(_) => {
                entries.remove(&uuid);
                Err(anyhow!("execution worker rejected a routed credit"))
            }
        }
    }

    fn new(
        builder: B,
        workers: usize,
        coordinator_clock: Rc<dyn Clock>,
        real_clock_anchor: RealClockAnchor,
        worker_labels: Option<Arc<[Arc<str>]>>,
    ) -> Result<Self> {
        ensure!(
            workers > 1,
            "thread-per-core execution requires at least two workers"
        );
        ensure!(
            worker_labels
                .as_ref()
                .is_none_or(|labels| labels.len() == workers),
            "record label count differs from execution worker count"
        );
        let label = builder.label();
        let execution_workers = (0..workers)
            .map(|worker| ExecutionWorker {
                thread_name: format!("aiperf-{label}-{worker}"),
                record_label: worker_labels.as_ref().map(|labels| labels[worker].clone()),
            })
            .collect::<Vec<_>>();
        let dimension_sink = builder.build_sink(coordinator_clock, 0)?;
        let builder = Arc::new(builder);
        let (credit_tx, credit_rx) = mpsc::unbounded_channel();
        let (exit_tx, exit_rx) = mpsc::unbounded_channel();
        let credit_registries: Vec<_> =
            (0..workers).map(|_| RefCell::new(HashMap::new())).collect();
        let mut senders = Vec::with_capacity(workers);
        let mut threads = Vec::with_capacity(workers);
        let report_tail_throttled = Arc::new(AtomicBool::new(false));

        for (worker_id, execution_worker) in execution_workers.iter().enumerate() {
            let (sender, receiver) = mpsc::unbounded_channel::<WorkerMessage>();
            let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
            let builder = builder.clone();
            let credit_reports = CreditReportTx {
                main: credit_tx.clone(),
                worker: worker_id,
            };
            let exit_tx = exit_tx.clone();
            let report_tail_throttled = report_tail_throttled.clone();
            // This worker's record identity, moved in once; every request it runs
            // clones the handle rather than formatting an id.
            let record_label = execution_worker.record_label.clone();
            #[cfg(any(test, feature = "test-util"))]
            let inventory = crate::kernel::thread_inventory::current();
            let thread = match std::thread::Builder::new()
                .name(execution_worker.thread_name.clone())
                .spawn(move || {
                    #[cfg(any(test, feature = "test-util"))]
                    if let Some(inventory) = &inventory {
                        inventory.started(crate::kernel::thread_inventory::ThreadRole::Execution);
                    }
                    let mut exit_guard = WorkerExitGuard::new(worker_id, exit_tx);
                    let result = run_worker_thread(
                        receiver,
                        real_clock_anchor,
                        builder,
                        worker_id,
                        record_label,
                        credit_reports,
                        report_tail_throttled,
                        started_tx,
                    );
                    if result.as_ref().is_ok_and(|graceful| *graceful) {
                        exit_guard.mark_graceful();
                    }
                    if let Err(error) = &result {
                        tracing::error!(worker_id, error = %error, "execution worker failed");
                    }
                    result.map(|_| ())
                }) {
                Ok(thread) => thread,
                Err(error) => {
                    drop(senders);
                    join_worker_threads(threads)?;
                    return Err(error).context("spawning execution worker");
                }
            };
            match started_rx.recv() {
                Ok(Ok(())) => {
                    senders.push(sender);
                    threads.push(thread);
                }
                Ok(Err(message)) => {
                    drop(sender);
                    let _ = join_worker_threads(vec![thread]);
                    drop(senders);
                    join_worker_threads(threads)?;
                    return Err(anyhow!(message))
                        .context(format!("starting execution worker {worker_id}"));
                }
                Err(error) => {
                    drop(sender);
                    let _ = join_worker_threads(vec![thread]);
                    drop(senders);
                    join_worker_threads(threads)?;
                    return Err(error)
                        .context(format!("receiving worker {worker_id} startup status"));
                }
            }
        }

        let centralized_router = CentralizedRouterAdapter::new(workers)
            .context("constructing the centralized router adapter")?;

        Ok(Self {
            senders: RefCell::new(Some(senders)),
            threads: RefCell::new(threads),
            execution_workers,
            inflight: (0..workers).map(|_| WorkerLoad::default()).collect(),
            centralized_router,
            run_origin_ns: Cell::new(None),
            submission_sequence: Cell::new(0),
            admission_closed: Cell::new(false),
            reports_sealed: Cell::new(false),
            report_senders: RefCell::new(None),
            report_tail_throttled,
            report_registries: (0..workers)
                .map(|_| RefCell::new(ReportRegistry::default()))
                .collect(),
            recovery_report_acks: RefCell::new(Vec::new()),
            worker_exit_seen: (0..workers).map(|_| Cell::new(false)).collect(),
            dimension_sink,
            credit_returns: CreditReturnStream {
                sender: credit_tx,
                receiver: RefCell::new(credit_rx),
                exit_receiver: RefCell::new(exit_rx),
                synthetic_returns: RefCell::new(VecDeque::new()),
                poll_synthetic_first: Cell::new(true),
            },
            credit_registries,
            recovering_workers: (0..workers)
                .map(|_| Cell::new(RecoveryScope::None))
                .collect(),
            recovery_queue: RefCell::new(VecDeque::with_capacity(workers)),
            credit_cancellation: PlacementCancellation::new(),
            lost_workers: Cell::new(0),
        })
    }

    fn stage_registered_recovery(&self, worker: usize, uuid: Uuid, include_owned: bool) -> bool {
        let mut synthetic = self.credit_returns.synthetic_returns.borrow_mut();
        let Some(lease) = self.credit_registries[worker].borrow().get(&uuid).cloned() else {
            return false;
        };
        if !lease.claim_recovery(include_owned) {
            return false;
        }
        synthetic.push_back(CreditReportEnvelope {
            report: WorkerCreditReport {
                origin: aiperf_core::request_execution::dispatch::CreditReportOrigin::Worker,
                uuid,
                worker,
                kind: CreditReportKind::ExecutionDeliveryFailed(RequestReportError::TaskPanicked),
            },
        });
        true
    }

    fn refill_worker_recovery(&self, worker: usize, scope: RecoveryScope) -> bool {
        let include_owned = scope == RecoveryScope::UnexpectedExit;
        loop {
            let candidate = {
                let entries = self.credit_registries[worker].borrow();
                entries.iter().find_map(|(uuid, lease)| {
                    let state = lease.current_state();
                    let is_recoverable = state == CreditState::Abandoned
                        || (include_owned
                            && matches!(state, CreditState::AcceptedQueued | CreditState::Running));
                    is_recoverable.then_some(*uuid)
                })
            };
            if let Some(uuid) = candidate
                && self.stage_registered_recovery(worker, uuid, include_owned)
            {
                continue;
            }
            break;
        }
        self.credit_registries[worker]
            .borrow()
            .values()
            .any(|lease| {
                let state = lease.current_state();
                state == CreditState::Abandoned
                    || (include_owned
                        && matches!(state, CreditState::AcceptedQueued | CreditState::Running))
            })
    }

    fn schedule_worker_recovery(&self, worker: usize, scope: RecoveryScope) {
        let Some(scheduled) = self.recovering_workers.get(worker) else {
            return;
        };
        let previous = scheduled.get();
        if scope > previous {
            scheduled.set(scope);
        }
        if previous == RecoveryScope::None {
            self.recovery_queue.borrow_mut().push_back(worker);
        }
    }

    fn refill_recovery_queue(&self) {
        let visits = self.recovery_queue.borrow().len();
        for _ in 0..visits {
            let Some(worker) = self.recovery_queue.borrow_mut().pop_front() else {
                break;
            };
            let scope = self.recovering_workers[worker].get();
            if self.refill_worker_recovery(worker, scope) {
                self.recovery_queue.borrow_mut().push_back(worker);
            } else {
                self.recovering_workers[worker].set(RecoveryScope::None);
            }
        }
    }

    /// A worker thread exiting unexpectedly IS a worker-loss event from the
    /// router's point of view: reconcile the
    /// two by calling the adapter's `worker_loss` PURELY for its router-side
    /// state effects (worker removal, sticky/load-bucket reclamation, so a
    /// later routing decision -- including a sticky-hit lookup for a session
    /// this worker owned -- never selects it again) and letting the
    /// existing `schedule_worker_recovery`/`stage_registered_recovery`
    /// pipeline do what it does: enumerate this worker's outstanding uuids
    /// from `credit_registries` and deliver exactly one terminal report per
    /// credit through
    /// `synthetic_returns`, gated by each credit's `CreditLease` CAS.
    ///
    /// This is a deliberate reconciliation, not an oversight: it would be
    /// possible to instead have the router's `WorkerLossReport.terminal_returns`
    /// drive report synthesis directly, but that requires translating
    /// `aiperf_workloads::routing::ids::CreditId` back to the `Uuid` the rest of
    /// this executor keys on, and the existing recovery pipeline
    /// enumerates the identical uuid set (this worker's
    /// `credit_registries` entries) and guarantees
    /// exactly-once delivery via the lease CAS -- adding a second producer of
    /// terminal reports for the same uuids would only add a race to
    /// reconcile, not new correctness. See
    /// `aiperf_workloads::scheduling::centralized_router`'s `CentralizedRouterAdapter::worker_loss` doc
    /// comment for the settle()-side half of this reconciliation.
    fn handle_worker_exit(&self, notice: WorkerExitNotice) {
        if self.worker_exit_seen[notice.worker].replace(true) {
            return;
        }
        if notice.reason == WorkerExitReason::Graceful {
            return;
        }
        // Counted before recovery runs, so an owner polling this sees the loss
        // no later than it sees the credits recovery synthesizes for it.
        self.lost_workers.set(self.lost_workers.get() + 1);
        match self.centralized_router.worker_loss(notice.worker) {
            Ok(report) if report.anomalous => {
                tracing::warn!(
                    worker = notice.worker,
                    owned_credits = report.terminal_returns.len(),
                    evicted_sticky_roots = report.evicted_sticky_roots.len(),
                    "centralized router: worker lost with in-flight routing state"
                );
            }
            Ok(_) => {}
            Err(error) => {
                tracing::error!(
                    worker = notice.worker,
                    error = %error,
                    "centralized router: failed to record worker loss"
                );
            }
        }
        self.recover_worker_reports(notice.worker);
        self.schedule_worker_recovery(notice.worker, RecoveryScope::UnexpectedExit);
        self.refill_recovery_queue();
    }
}

impl<B: ExecutionSinkBuilder> ThreadPerCoreExecutor<B> {
    fn send_credit_owned(
        &self,
        credit: RoutedCredit,
        issue: Option<Arc<dyn aiperf_core::request_execution::credit::CreditIssue>>,
    ) -> Result<()> {
        let sequence = self.next_submission()?;
        let RoutedCredit {
            turn,
            context,
            cancellation: turn_cancellation,
            responses,
        } = credit;
        let _run_origin_ns = self.origin()?;
        ensure!(
            self.senders.borrow().is_some(),
            "execution backend is shut down"
        );
        let index = self.route_via_centralized_router(&turn)?;
        // The in-flight depth differs by design between push and hop mode —
        // the hop releases it at reply, a push issuer at credit return (see
        // `DispatchMode::Centralized`) — so it is incremented here and
        // decremented on the terminal report.
        let chosen = &self.inflight[index];
        chosen.inflight.set(chosen.inflight.get().saturating_add(1));
        let uuid = turn.request.uuid;

        let report_lease = match self.register_report(index, uuid, sequence, context.report) {
            Ok(lease) => lease,
            Err(error) => {
                chosen.inflight.set(chosen.inflight.get().saturating_sub(1));
                self.settle_centralized_router(index, uuid);
                return Err(error);
            }
        };
        if let Some(issue) = issue {
            // This lease was just constructed and has not crossed admission.
            let _ = report_lease.issue.set(issue);
        }
        let command = Box::new(CreditCommand {
            report_lease,
            turn,
            context,
            worker: index,
            events: CreditReportTx {
                main: self.credit_returns.sender.clone(),
                worker: index,
            },
            lease: Arc::new(CreditLease::accepted()),
            cancellation: self.credit_cancellation.clone(),
            turn_cancellation,
            responses,
        });
        let enqueue = match self.try_enqueue_credit(index, command) {
            Ok(enqueue) => enqueue,
            Err(error) => {
                chosen.inflight.set(chosen.inflight.get().saturating_sub(1));
                self.settle_centralized_router(index, uuid);
                self.report_registries[index]
                    .borrow_mut()
                    .leases
                    .remove(&uuid);
                return Err(error);
            }
        };
        match enqueue {
            CreditEnqueueResult::Accepted => Ok(()),
            CreditEnqueueResult::Closed(_command) => {
                chosen.inflight.set(chosen.inflight.get().saturating_sub(1));
                self.settle_centralized_router(index, uuid);
                self.report_registries[index]
                    .borrow_mut()
                    .leases
                    .remove(&uuid);
                Err(anyhow!(
                    "execution worker stopped before accepting a routed credit"
                ))
            }
        }
    }
}

#[async_trait(?Send)]
impl<B: ExecutionSinkBuilder> CreditTransport for ThreadPerCoreExecutor<B> {
    fn send_credit(&self, credit: RoutedCredit) -> Result<()> {
        self.send_credit_owned(credit, None)
    }

    fn send_credit_with_issue(
        &self,
        credit: RoutedCredit,
        issue: Arc<dyn aiperf_core::request_execution::credit::CreditIssue>,
    ) -> Result<()> {
        self.send_credit_owned(credit, Some(issue))
    }

    async fn next_credit_report(&self) -> Option<WorkerCreditReport> {
        loop {
            let item = poll_fn(|context| self.credit_returns.poll_next(context)).await?;
            let (mut envelope, is_synthetic) = match item {
                CreditStreamItem::Exit(notice) => {
                    self.handle_worker_exit(notice);
                    continue;
                }
                CreditStreamItem::Report(envelope) => (envelope, false),
                CreditStreamItem::Synthetic(envelope) => (envelope, true),
            };
            // Provenance is stamped where the stream distinguishes the two
            // sources, so no constructor can claim a worker it never heard from.
            envelope.report.origin = if is_synthetic {
                aiperf_core::request_execution::dispatch::CreditReportOrigin::SyntheticRecovery
            } else {
                aiperf_core::request_execution::dispatch::CreditReportOrigin::Worker
            };
            let report = &envelope.report;
            if !matches!(
                &report.kind,
                CreditReportKind::CreditReturn(_) | CreditReportKind::ExecutionDeliveryFailed(_)
            ) {
                return Some(envelope.report);
            }
            let removed = self
                .credit_registries
                .get(report.worker)
                .and_then(|registry| registry.borrow_mut().remove(&report.uuid));
            if removed.is_none() {
                tracing::error!(
                    worker = report.worker,
                    uuid = %report.uuid,
                    "discarding duplicate or unowned credit terminal"
                );
                if is_synthetic {
                    self.refill_recovery_queue();
                }
                continue;
            }
            // The returned credit releases its worker's depth — the one
            // deliberate difference from the hop, which releases at reply.
            if let Some(load) = self.inflight.get(report.worker) {
                load.inflight.set(load.inflight.get().saturating_sub(1));
            }
            // Settle the router-side reservation for the same terminal this
            // report is about to deliver -- the four non-worker-loss kinds
            // (normal/failed/cancelled/duplicate all fold into one mechanical
            // removal in `aiperf_workloads::routing`; see `settle_credit`'s docs).
            // Worker-loss-triggered recovery reports reach this SAME call:
            // the router already reclaimed that credit in one step inside
            // `worker_loss` (see `handle_worker_exit`), so this is the
            // graceful `AlreadySettledOrWorkerGone` no-op that reconciles the
            // two paths, not a double-settlement.
            if let Err(error) = self.centralized_router.settle(report.worker, report.uuid) {
                tracing::error!(
                    worker = report.worker,
                    uuid = %report.uuid,
                    error = %error,
                    "centralized router: failed to settle a returned credit"
                );
            }
            if is_synthetic {
                self.refill_recovery_queue();
            }
            return Some(envelope.report);
        }
    }

    /// Begin shutdown cancellation for every in-flight credit.
    ///
    /// Order matters. The router is told first, then the placement-wide
    /// latch fires: a worker that dies racing this shutdown must find the
    /// router already in cancellation mode, or
    /// [`aiperf_workloads::scheduling::centralized_router::CentralizedRouterAdapter::worker_loss`]
    /// reports the loss as `anomalous` when it was in fact expected. Setting
    /// the latch first would leave a window in which the executor is
    /// cancelling but the router does not know it.
    ///
    /// Per-credit router settlement happens as each in-flight command unwinds
    /// through its own terminal report; this call only marks the run's
    /// cancellation transition.
    fn cancel_credits(&self) {
        self.centralized_router.begin_cancellation();
        self.credit_cancellation.cancel();
    }

    fn local_worker_losses(&self) -> u64 {
        self.lost_workers.get()
    }

    fn transport_fault(&self) -> Option<CreditTransportFault> {
        // Worker loss has its own recovery/report channel; this stream has no
        // unsupported-placement fault and never uses EOF to abandon a credit.
        None
    }

    /// Release a retired session's sticky binding and, when the router had
    /// pinned it, the owning worker's session-scoped transport state.
    fn close_session(&self, session_id: &str) {
        let worker = match self.centralized_router.close_session(session_id) {
            Ok(worker) => worker,
            Err(error) => {
                tracing::error!(
                    session_id,
                    error = %error,
                    "centralized router: failed to close a retired session"
                );
                return;
            }
        };
        let Some(worker) = worker else {
            return;
        };
        let sender = self
            .senders
            .borrow()
            .as_ref()
            .and_then(|senders| senders.get(worker).cloned());
        if let Some(sender) = sender
            && sender
                .send(WorkerMessage::CloseSession(session_id.to_owned()))
                .is_err()
        {
            // A closed queue drops the close: routing state is already
            // released, the worker's sticky-connection state persists until it
            // exits. Materializer recovery requires a later same-ID turn 0
            // on THIS worker; after routing is released a replay may instead
            // land elsewhere, leaving the old entry until worker exit.
            tracing::warn!(worker, session_id, "worker did not accept a session close");
        }
    }
}

impl<B: ExecutionSinkBuilder> Drop for ThreadPerCoreExecutor<B> {
    fn drop(&mut self) {
        self.credit_cancellation.cancel();
        drop(self.senders.borrow_mut().take());
        if !self.threads.borrow().is_empty() {
            tracing::warn!("execution infrastructure dropped without its explicit join");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_worker_thread<B: ExecutionSinkBuilder>(
    receiver: mpsc::UnboundedReceiver<WorkerMessage>,
    anchor: RealClockAnchor,
    builder: Arc<B>,
    worker_id: usize,
    record_label: Option<Arc<str>>,
    credit_reports: CreditReportTx,
    report_tail_throttled: Arc<AtomicBool>,
    started: std::sync::mpsc::SyncSender<std::result::Result<(), String>>,
) -> Result<bool> {
    // IO + time only: this runtime needs no signal handling. Note this does
    // NOT avoid tokio's child-process orphan sweep, which costs roughly 4-6%
    // of client CPU -- on Unix the IO stack is IoDriver -> SignalDriver
    // -> ProcessDriver, so enabling IO enables the sweep whenever tokio is
    // compiled with its `process` feature (the workspace uses
    // features = ["full"]). Removing that cost means gating the two
    // tokio::process users -- the worker group launcher and the accuracy worker --
    // behind a Cargo feature, not changing this builder.
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let _ = started.send(Err(error.to_string()));
            return Err(error).context("creating worker Tokio runtime");
        }
    };
    let clock = RealClock::from_anchor(anchor);
    let sink = match builder.build_sink(clock.clone(), worker_id) {
        Ok(sink) => Rc::new(sink),
        Err(error) => {
            let _ = started.send(Err(error.to_string()));
            return Err(error).context("constructing worker-local transport sink");
        }
    };
    let materializer = match builder.build_credit_materializer() {
        Ok(materializer) => materializer,
        Err(error) => {
            let _ = started.send(Err(error.to_string()));
            return Err(error).context("constructing worker-local credit materializer");
        }
    };
    if started.send(Ok(())).is_err() {
        return Ok(false);
    }
    let local = tokio::task::LocalSet::new();
    let graceful = local.block_on(
        &runtime,
        report_lifecycle::run_worker_loop(
            receiver,
            sink,
            materializer,
            clock,
            record_label,
            credit_reports,
            report_tail_throttled,
        ),
    );
    Ok(graceful)
}

async fn publish_abandoned_credit(events: &CreditReportTx, uuid: Uuid, lease: &CreditLease) {
    if lease.current_state() != CreditState::Abandoned {
        return;
    }
    events
        .publish_terminal(
            lease,
            WorkerCreditReport {
                origin: aiperf_core::request_execution::dispatch::CreditReportOrigin::Worker,
                uuid,
                worker: events.worker,
                kind: CreditReportKind::ExecutionDeliveryFailed(RequestReportError::TaskPanicked),
            },
        )
        .await;
}

async fn publish_worker_command_error(
    events: &mpsc::UnboundedSender<WorkerEvent>,
    message: impl Into<String>,
) {
    let _ = events.send(WorkerEvent::Completed(Box::new(WorkerReply {
        outcome: Err(anyhow!(message.into())),
    })));
}

/// Relays a worker's streamed parsed responses back to the coordinator dispatch
/// future over an unbounded channel.
struct WorkerResponseObserver {
    sender: RefCell<mpsc::UnboundedSender<WorkerEvent>>,
}

impl WorkerResponseObserver {
    fn new(sender: mpsc::UnboundedSender<WorkerEvent>) -> Self {
        Self {
            sender: RefCell::new(sender),
        }
    }
}

impl TurnResponseObserver for WorkerResponseObserver {
    fn poll_ready(&self, _context: &mut TaskContext<'_>) -> Poll<Result<()>> {
        // The lane is unbounded, so a frame is always acceptable.
        Poll::Ready(Ok(()))
    }

    fn start_send(&self, response: ParsedResponse) -> Result<()> {
        let response = WorkerEvent::Response(response);
        self.sender
            .borrow()
            .send(response)
            .map_err(|_| anyhow!("execution response stream receiver closed before terminal"))
    }
}

#[derive(Debug, thiserror::Error)]
#[error("execution command cancelled before response settlement")]
struct PlacementCancelled;

/// A credit this worker could not materialize, plus the return it owes for it.
struct CreditMaterializationFailure {
    uuid: Uuid,
    worker: usize,
    context: MeasuredContext,
    events: CreditReportTx,
    lease: Arc<CreditLease>,
    error: anyhow::Error,
}

/// Dimensions resolved by worker materialization, not by an identity-only credit.
struct MaterializedDimensions {
    model: Option<String>,
    endpoint_url: EndpointResolution,
}

impl MaterializedDimensions {
    fn refresh(self, context: &mut MeasuredContext) {
        if let Some(model) = self.model {
            context.metadata.dimensions.model = Some(model);
        }
        match self.endpoint_url {
            EndpointResolution::Unsupported => {}
            EndpointResolution::Resolved(url) => {
                context.metadata.dimensions.endpoint_url = Some(url)
            }
            EndpointResolution::Failed => context.metadata.dimensions.endpoint_url = None,
        }
    }
}

/// Rebuild an identity-only credit's request on this worker.
///
/// A credit that already carries its body passes straight through, so a run
/// with no worker-side materializer is untouched. Failure returns the credit
/// with an error terminal rather than dropping it: the issuer holds a pending
/// entry that only a return can close.
fn materialize_credit(
    materializer: Option<&dyn CreditMaterializer>,
    grpc_capture: Option<RawCapturePolicy>,
    mut command: CreditCommand,
    resolve_endpoint: impl FnOnce(&PreparedTurn) -> EndpointResolution,
) -> std::result::Result<PreparedCreditCommand, Box<CreditMaterializationFailure>> {
    let uuid = command.turn.request.uuid;
    let worker = command.worker;
    let fail = |command: CreditCommand, message: String| {
        Box::new(CreditMaterializationFailure {
            uuid,
            worker,
            context: command.context,
            events: command.events,
            lease: command.lease,
            error: anyhow!(message),
        })
    };
    let Some(identity) = command.turn.deferred.clone() else {
        if grpc_capture.is_some() {
            return Err(fail(
                command,
                "gRPC credit reached its worker after issuer-side materialization".to_string(),
            ));
        }
        return Ok(PreparedCreditCommand {
            dispatch: PreparedCreditDispatch::Turn(Box::new(command.turn)),
            context: command.context,
            worker: command.worker,
            events: command.events,
            lease: command.lease,
            cancellation: command.cancellation,
            turn_cancellation: command.turn_cancellation,
            responses: command.responses,
            materialized_identity: None,
        });
    };
    let Some(materializer) = materializer else {
        return Err(fail(
            command,
            "a credit was routed unmaterialized to a worker with no materializer".to_string(),
        ));
    };
    let (turn, operation) = match grpc_capture {
        Some(capture) => match materializer.materialize_grpc(
            identity.clone(),
            uuid,
            capture,
            command.context.credit_phase,
        ) {
            Ok((turn, operation)) => (turn, Some(operation)),
            Err(error) => {
                materializer.discard_session(&identity, uuid);
                return Err(fail(command, format!("{error:#}")));
            }
        },
        None => {
            match materializer.materialize(identity.clone(), uuid, command.context.credit_phase) {
                Ok(turn) => (turn, None),
                Err(error) => {
                    materializer.discard_session(&identity, uuid);
                    return Err(fail(command, format!("{error:#}")));
                }
            }
        }
    };
    let max_output_tokens_authored = turn.max_output_tokens_authored;
    command.context.metadata.client_input_tokens = Some(turn.input_tokens);
    let model = turn.effective_model.clone();
    let mut prepared = PreparedTurn::from_turn(turn, &command.turn.model);
    if operation.is_some() && prepared.request.uuid != uuid {
        materializer.discard_session(&identity, uuid);
        return Err(fail(
            command,
            "worker-local gRPC materialization changed authoritative request UUID".to_string(),
        ));
    }
    prepared.request.uuid = uuid;
    if operation.is_some() {
        prepared.endpoint_aware = true;
    }
    prepared.request.cancel_after_ns = command.turn.request.cancel_after_ns;
    prepared.request.url_index = command.turn.request.url_index;
    prepared.request.is_final_turn = command.turn.request.is_final_turn;
    command.context.input_length = prepared.request.input_length;
    command.context.requested_output_length = prepared.request.max_output_tokens;
    command.context.metadata.requested_output_tokens_authored = max_output_tokens_authored;
    MaterializedDimensions {
        model,
        endpoint_url: resolve_endpoint(&prepared),
    }
    .refresh(&mut command.context);
    let dispatch = match operation {
        Some(operation) => {
            PreparedCreditDispatch::Grpc(Box::new(PreparedGrpcDispatch::new(prepared, operation)))
        }
        None => PreparedCreditDispatch::Turn(Box::new(prepared)),
    };
    Ok(PreparedCreditCommand {
        dispatch,
        context: command.context,
        worker: command.worker,
        events: command.events,
        lease: command.lease,
        cancellation: command.cancellation,
        turn_cancellation: command.turn_cancellation,
        responses: command.responses,
        materialized_identity: Some(identity),
    })
}

/// Name the worker that executed a record the coordinator did not already
/// attribute, leaving an existing identity (e.g. a virtual dry-run placement)
/// untouched. A no-op when this worker has no label.
fn attribute_worker(record: Option<&mut RecordIngest>, label: Option<&str>) {
    if let (Some(record), Some(label)) = (record, label)
        && record.worker_id.is_none()
    {
        record.worker_id = Some(label.to_string());
    }
}

/// Drive one routed credit to terminal and return it on the shared stream.
///
/// The worker owns the whole request here — no coordinator future is parked on
/// it — so every report it makes is tagged with the request `uuid`. The
/// credit's own capabilities ride with it: its workload's per-turn
/// cancellation is raced here, on the owning worker, and live response frames
/// go to the issuer on the credit's private stream, which this task drops
/// before returning the credit so the issuer has every frame the terminal
/// covers.
async fn execute_worker_credit<S: WorkerSink + 'static>(
    sink: Rc<S>,
    worker_observer: Option<Rc<NativeMetricsObserver>>,
    command: PreparedCreditCommand,
    _record_label: Option<Arc<str>>,
    materializer: Option<Rc<dyn CreditMaterializer>>,
    origin_ns: i64,
    ticket: ReportTicket,
) {
    let PreparedCreditCommand {
        dispatch,
        context,
        worker,
        events,
        lease,
        cancellation,
        turn_cancellation,
        responses,
        materialized_identity,
    } = command;
    let typed = matches!(&dispatch, PreparedCreditDispatch::Grpc(_));
    let uuid = dispatch.uuid();
    let _task_guard = CreditTaskGuard::new(&lease);
    let Some(observer) = worker_observer else {
        return;
    };
    let session = materializer
        .zip(materialized_identity)
        .map(|(materializer, identity)| {
            MaterializedSessionGuard::new(materializer, identity, uuid)
        });
    let response_forwarder = responses.into_observer();
    let first_sent = Cell::new(false);
    let first = |ttft| {
        if !first_sent.replace(true) {
            events.try_send_first_token(WorkerCreditReport {
                origin: aiperf_core::request_execution::dispatch::CreditReportOrigin::Worker,
                uuid,
                worker,
                kind: CreditReportKind::FirstToken(ttft),
            });
        }
    };
    let merged = cancellation.token().child_token();
    let mut frozen = {
        let operation = report_lifecycle::drive_operation(
            sink.as_ref(),
            observer.as_ref(),
            dispatch,
            context,
            &first,
            &|_| {},
            response_forwarder
                .as_ref()
                .map(|responses| responses as &dyn TurnResponseObserver),
            merged.clone(),
            origin_ns,
        );
        tokio::pin!(operation);
        tokio::select! {
            biased;
            result = &mut operation => result,
            () = turn_cancellation.bridge(&merged) => operation.await,
        }
    };
    drop(response_forwarder);
    ticket.freeze_report(&frozen.report);
    let forwarding = async {
        let mut outcome = frozen.take_execution();
        let terminal_response = outcome
            .as_mut()
            .ok()
            .and_then(|outcome| outcome.result.as_mut().ok())
            .filter(|result| should_commit_terminal(result.outcome.terminal, typed))
            .map(|result| (result.outcome.to_turn_response(), result.grpc_commit.take()));
        if let (Some(session), Some((response, commit))) = (session, terminal_response)
            && let Err(error) = session.commit(response, commit).await
            && let Ok(outcome) = &mut outcome
        {
            outcome.result = Err(error.context("committing routed operation"));
        }
        match outcome {
            Ok(outcome) => {
                events
                    .publish_terminal(
                        &lease,
                        WorkerCreditReport {
                            origin: aiperf_core::request_execution::dispatch::CreditReportOrigin::Worker,
                            uuid,
                            worker,
                            kind: CreditReportKind::CreditReturn(Box::new(outcome)),
                        },
                    )
                    .await;
            }
            Err(error) => {
                tracing::error!(%uuid, error = %error, "accepted operation projection failed");
                events
                    .publish_terminal(
                        &lease,
                        WorkerCreditReport {
                            origin: aiperf_core::request_execution::dispatch::CreditReportOrigin::Worker,
                            uuid,
                            worker,
                            kind: CreditReportKind::ExecutionDeliveryFailed(
                                frozen.delivery_error(),
                            ),
                        },
                    )
                    .await;
            }
        }
    };
    if std::panic::AssertUnwindSafe(forwarding)
        .catch_unwind()
        .await
        .is_err()
    {
        frozen
            .report
            .latch_report_error(RequestReportError::TaskPanicked);
    }
    ticket.operation_done(&frozen.report);
    frozen.deliver(ticket, observer.as_ref()).await;
}

fn join_worker_threads(threads: Vec<JoinHandle<Result<()>>>) -> Result<()> {
    let mut errors = Vec::new();
    for thread in threads {
        #[cfg(any(test, feature = "test-util"))]
        let id = thread.thread().id();
        match thread.join() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => errors.push(format!("{error:#}")),
            Err(_) => errors.push("execution worker panicked".to_string()),
        }
        #[cfg(any(test, feature = "test-util"))]
        crate::kernel::thread_inventory::joined(id);
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(anyhow!(
            "{} execution worker(s) failed: {}",
            errors.len(),
            errors.join("; ")
        ))
    }
}

#[cfg(test)]
mod raw_retention_tests {
    use super::*;

    /// Bind shared execution policy to the HTTP sink's protocol-local defaults.
    fn http_sink_config(policy: &ExecutionTransportPolicy) -> TransportSinkConfig {
        http_sink_config_with_client(policy, ClientConfig::default())
    }

    #[test]
    fn execution_transport_policy_carries_raw_capture_explicitly() {
        let policy = ExecutionTransportPolicy {
            total_timeout_ns: Some(42),
            ssl_verify: false,
            max_connect_retries: 3,
            connect_retry_backoff_ns: 7,
            session_header: Some("X-Session".into()),
            session_affinity_default: false,
            raw_capture: true,
            ..ExecutionTransportPolicy::default()
        };

        assert!(policy.raw_capture);
        let http = http_sink_config(&policy);
        assert_eq!(http.client.total_timeout_ns, Some(42));
        assert!(!http.client.ssl_verify);
        assert_eq!(http.client.max_connect_retries, 3);
        assert_eq!(http.client.connect_retry_backoff_ns, 7);
        assert_eq!(http.session_header.as_deref(), Some("X-Session"));
        assert!(!http.session_affinity_default);
        assert!(ExecutionTransportPolicy::default().session_affinity_default);
        assert!(http.capture_raw);
    }

    #[test]
    fn http_policy_carries_shared_dial_settings() {
        let policy = ExecutionTransportPolicy {
            uds_path: Some("/tmp/aiperf-http.sock".into()),
            proxy: Some(aiperf_core::transport_sdk::proxy::ProxyConfig {
                host: "proxy.example.com".into(),
                port: 8443,
                auth_header: None,
            }),
            ..ExecutionTransportPolicy::default()
        };

        let http = http_sink_config(&policy);

        assert_eq!(
            http.client.uds_path.as_deref(),
            Some("/tmp/aiperf-http.sock")
        );
        assert_eq!(
            http.client.proxy,
            Some(aiperf_core::transport_sdk::proxy::ProxyConfig {
                host: "proxy.example.com".into(),
                port: 8443,
                auth_header: None,
            })
        );
    }

    fn builder(raw_enabled: bool) -> HttpSinkBuilder {
        HttpSinkBuilder {
            base_urls: vec!["http://127.0.0.1:1".to_string()],
            model: "m".to_string(),
            transport: TransportSinkConfig::default(),
            prepared_endpoints: None,
            credit_materializer: None,
            raw_enabled,
            token_accounting: None,
        }
    }

    /// A run configured for a raw HTTP-exchange artifact must keep the response
    /// bodies: the worker-side release is what feeds that artifact, so an
    /// inverted flag would empty it while every summary metric still looked
    /// correct.
    #[test]
    fn raw_artifact_run_retains_response_bodies() {
        let sink = builder(true)
            .build_sink(
                aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
                0,
            )
            .expect("sink builds");
        assert!(sink.retains_raw_responses());
    }

    /// Without a raw artifact nothing reads them, so they are released on the
    /// worker rather than on whichever thread later drops the record.
    #[test]
    fn run_without_raw_artifact_releases_response_bodies() {
        let sink = builder(false)
            .build_sink(
                aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
                0,
            )
            .expect("sink builds");
        assert!(!sink.retains_raw_responses());
    }
}

#[cfg(test)]
mod tests;
