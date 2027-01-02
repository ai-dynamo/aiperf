// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-owned native vLLM health and control-plane preflight.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_core::endpoints::EndpointRegistry;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use anyhow::{Context, Result, anyhow, bail, ensure};
use async_trait::async_trait;
use bytes::Bytes;
use prost::Message;
use url::{Host, Url};
use {
    crate::grpc_wire::GrpcClientConfig, crate::grpc_wire::GrpcErrorKind,
    crate::grpc_wire::GrpcRequestConfig, crate::grpc_wire::GrpcTransport,
    crate::grpc_wire::GrpcTransportError,
};
use {
    aiperf_core::grpc_protocols::GRPC_HEALTH_CHECK_METHOD,
    aiperf_core::grpc_protocols::GrpcApplicationRequest,
    aiperf_core::grpc_protocols::GrpcHealthCheckRequest,
    aiperf_core::grpc_protocols::GrpcHealthCheckResponse,
    aiperf_core::grpc_protocols::GrpcHealthServingStatus,
    aiperf_core::grpc_protocols::GrpcWireEvent,
};
use {
    aiperf_core::grpc_protocols::vllm::GET_MODEL_INFO_METHOD,
    aiperf_core::grpc_protocols::vllm::GET_SERVER_INFO_METHOD,
};
use {
    aiperf_core::grpc_protocols::vllm::GetModelInfoRequest,
    aiperf_core::grpc_protocols::vllm::GetServerInfoRequest,
    aiperf_core::grpc_protocols::vllm::ModelInfo, aiperf_core::grpc_protocols::vllm::ServerInfo,
};

use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::transport_http_wire::config::ClientConfig;

const VLLM_GRPC_ENDPOINT_ID: &str = "vllm_grpc_generate";
const REQUEST_TIMEOUT_FLOOR_NS: i64 = 5_000_000_000;
const MAX_PREFLIGHT_MESSAGE_SIZE: usize = 64 * 1024;
const PREFLIGHT_CORRELATION_ID: &str = "aiperf-vllm-control-preflight";

#[derive(Clone, PartialEq)]
struct VllmControlTarget {
    authority: String,
    metadata: BTreeMap<String, String>,
    client: ClientConfig,
    connection_reuse: ConnectionReuseStrategy,
    session_header: Option<String>,
    models: Vec<String>,
    timeout_ns: i64,
    interval_ns: i64,
}

impl fmt::Debug for VllmControlTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VllmControlTarget")
            .field("authority", &self.authority)
            .field("metadata_count", &self.metadata.len())
            .field("model_count", &self.models.len())
            .field("session_header_set", &self.session_header.is_some())
            .field("timeout_ns", &self.timeout_ns)
            .field("interval_ns", &self.interval_ns)
            .finish_non_exhaustive()
    }
}

/// One immutable native vLLM preflight plan.
#[derive(Debug)]
pub struct NativeVllmControlPreflightPlan {
    targets: Vec<VllmControlTarget>,
}

impl NativeVllmControlPreflightPlan {
    /// Prepare one deduplicated target per native vLLM authority.
    pub fn prepare(
        profiles: &[ValidatedEndpointProfileV2],
        endpoints: &EndpointRegistry,
        models: &[String],
    ) -> Result<Self> {
        let mut targets = BTreeMap::<String, VllmControlTarget>::new();
        for profile in profiles
            .iter()
            .filter(|profile| profile.endpoint_id.as_str() == VLLM_GRPC_ENDPOINT_ID)
        {
            let endpoint = endpoints
                .prepare(&profile.endpoint_id, profile.config.clone())
                .with_context(|| {
                    format!(
                        "preparing native vLLM control metadata for endpoint profile {:?}",
                        profile.profile_id
                    )
                })?;
            let effective = endpoint.config().to_raw();
            if effective.wait_for_model_timeout == 0.0 {
                continue;
            }
            ensure!(
                effective.wait_for_model_mode == "inference",
                "native vLLM control preflight does not support wait_for_model_mode {:?}; use \"inference\"",
                effective.wait_for_model_mode
            );
            ensure!(
                !models.is_empty(),
                "native vLLM control preflight requires at least one configured model"
            );
            let timeout_ns =
                positive_seconds_to_ns(effective.wait_for_model_timeout, "wait_for_model_timeout")?;
            let interval_ns = positive_seconds_to_ns(
                effective.wait_for_model_interval,
                "wait_for_model_interval",
            )?;
            for raw_url in &effective.urls {
                let authority = vllm_control_authority(raw_url)?;
                let target = VllmControlTarget {
                    authority: authority.clone(),
                    metadata: endpoint
                        .headers()
                        .iter()
                        .map(|(name, value)| (name.clone(), value.clone()))
                        .collect(),
                    // The vLLM control probe is not benchmark traffic: it
                    // carries its own per-attempt and transport deadlines, so
                    // the benchmark profile's read-idle bound must not leak
                    // into it.
                    client: profile.client.clone().without_read_idle_deadline(),
                    connection_reuse: profile.connection_reuse,
                    session_header: profile.session_header.clone(),
                    models: models.to_vec(),
                    timeout_ns,
                    interval_ns,
                };
                if let Some(existing) = targets.get(&authority) {
                    ensure!(
                        existing == &target,
                        "native vLLM control target {authority:?} has conflicting metadata or transport policy"
                    );
                } else {
                    targets.insert(authority, target);
                }
            }
        }

        Ok(Self {
            targets: targets.into_values().collect(),
        })
    }

    /// Run the exact ordered native health and discovery sequence.
    pub async fn wait(
        &self,
        clock: Rc<dyn Clock>,
        executor: Rc<dyn VllmControlProbeExecutor>,
        cancellation: Option<RunCancellation>,
    ) -> Result<()> {
        for target in &self.targets {
            for probe in VllmControlProbe::ordered() {
                wait_for_probe(
                    target,
                    probe,
                    clock.clone(),
                    executor.as_ref(),
                    cancellation.as_ref(),
                )
                .await?;
            }
        }
        Ok(())
    }
}

/// Run native vLLM preflight through the stock byte-native gRPC transport.
pub async fn preflight_vllm_control_profiles(
    profiles: &[ValidatedEndpointProfileV2],
    endpoints: &EndpointRegistry,
    models: &[String],
    clock: Rc<dyn Clock>,
    cancellation: Option<RunCancellation>,
) -> Result<()> {
    let plan = NativeVllmControlPreflightPlan::prepare(profiles, endpoints, models)?;
    let executor = Rc::new(NativeVllmControlProbeExecutor::new(clock.clone()));
    plan.wait(clock, executor, cancellation).await
}

#[derive(Clone, Copy, Debug)]
enum VllmControlProbe {
    InferenceHealth,
    ControlHealth,
    ModelInfo,
    ServerInfo,
}

impl VllmControlProbe {
    const fn ordered() -> [Self; 4] {
        [
            Self::InferenceHealth,
            Self::ControlHealth,
            Self::ModelInfo,
            Self::ServerInfo,
        ]
    }

    const fn label(self) -> &'static str {
        match self {
            Self::InferenceHealth => "vllm.Inference health",
            Self::ControlHealth => "vllm.Control health",
            Self::ModelInfo => "vLLM GetModelInfo",
            Self::ServerInfo => "vLLM GetServerInfo",
        }
    }

    fn application(self) -> Result<GrpcApplicationRequest> {
        let (method, payload) = match self {
            Self::InferenceHealth => (
                &GRPC_HEALTH_CHECK_METHOD,
                GrpcHealthCheckRequest {
                    service: "vllm.Inference".into(),
                }
                .encode_to_vec(),
            ),
            Self::ControlHealth => (
                &GRPC_HEALTH_CHECK_METHOD,
                GrpcHealthCheckRequest {
                    service: "vllm.Control".into(),
                }
                .encode_to_vec(),
            ),
            Self::ModelInfo => (
                &GET_MODEL_INFO_METHOD,
                GetModelInfoRequest {}.encode_to_vec(),
            ),
            Self::ServerInfo => (
                &GET_SERVER_INFO_METHOD,
                GetServerInfoRequest {}.encode_to_vec(),
            ),
        };
        GrpcApplicationRequest::new(method, [Bytes::from(payload)]).map_err(|error| anyhow!(error))
    }

    fn classify(self, payload: &Bytes, models: &[String]) -> ProbeVerdict {
        match self {
            Self::InferenceHealth | Self::ControlHealth => {
                let Ok(response) = GrpcHealthCheckResponse::decode(payload.as_ref()) else {
                    return ProbeVerdict::Retry("health response was malformed");
                };
                if response.status == GrpcHealthServingStatus::Serving as i32 {
                    ProbeVerdict::Ready
                } else {
                    ProbeVerdict::Retry("service is not serving")
                }
            }
            Self::ModelInfo => {
                let Ok(response) = ModelInfo::decode(payload.as_ref()) else {
                    return ProbeVerdict::Retry("GetModelInfo response was malformed");
                };
                let identities = [
                    response.model_id.as_str(),
                    response.served_model_name.as_str(),
                ]
                .into_iter()
                .chain(response.served_model_aliases.iter().map(String::as_str))
                .filter(|identity| !identity.is_empty())
                .collect::<BTreeSet<_>>();
                if !models
                    .iter()
                    .all(|model| identities.contains(model.as_str()))
                {
                    return ProbeVerdict::Retry(
                        "GetModelInfo served-model identity does not match configured model",
                    );
                }
                if !response.supports_text_input {
                    return ProbeVerdict::Retry(
                        "GetModelInfo does not advertise text input capability",
                    );
                }
                if !response.supports_token_ids_input {
                    return ProbeVerdict::Retry(
                        "GetModelInfo does not advertise token-ID input capability",
                    );
                }
                ProbeVerdict::Ready
            }
            Self::ServerInfo => {
                if ServerInfo::decode(payload.as_ref()).is_ok() {
                    ProbeVerdict::Ready
                } else {
                    ProbeVerdict::Retry("GetServerInfo response was malformed")
                }
            }
        }
    }
}

enum ProbeVerdict {
    Ready,
    Retry(&'static str),
}

async fn wait_for_probe(
    target: &VllmControlTarget,
    probe: VllmControlProbe,
    clock: Rc<dyn Clock>,
    executor: &dyn VllmControlProbeExecutor,
    cancellation: Option<&RunCancellation>,
) -> Result<()> {
    let deadline_ns = clock
        .now_ns()
        .checked_add(target.timeout_ns)
        .ok_or_else(|| anyhow!("native vLLM preflight deadline exceeds the Clock range"))?;
    let mut trials = 0usize;
    let mut last_diagnostic = "probe did not run".to_owned();
    loop {
        let remaining_ns = deadline_ns.saturating_sub(clock.now_ns());
        if remaining_ns <= 0 {
            bail!(
                "Timed out waiting for native {} at {} after {} attempt(s): {}",
                probe.label(),
                target.authority,
                trials,
                last_diagnostic
            );
        }
        trials += 1;
        let timeout_ns = remaining_ns.min(target.interval_ns.max(REQUEST_TIMEOUT_FLOOR_NS));
        let request = VllmControlProbeRequest {
            authority: target.authority.clone(),
            metadata: target.metadata.clone(),
            client: target.client.clone(),
            connection_reuse: target.connection_reuse,
            session_header: target.session_header.clone(),
            application: probe.application()?,
            transport_timeout_ns: target.timeout_ns,
            timeout_ns,
            is_final: matches!(probe, VllmControlProbe::ServerInfo),
        };
        let response = execute_probe(executor, request, cancellation).await?;
        if let Some(payload) = response.payload {
            match probe.classify(&payload, &target.models) {
                ProbeVerdict::Ready => break,
                ProbeVerdict::Retry(diagnostic) => last_diagnostic = diagnostic.to_owned(),
            }
        } else {
            last_diagnostic = response
                .failure
                .as_ref()
                .map(VllmControlProbeFailure::diagnostic)
                .unwrap_or_else(|| "probe returned no response".to_owned());
        }
        let remaining_ns = deadline_ns.saturating_sub(clock.now_ns());
        if remaining_ns <= 0 {
            continue;
        }
        wait_for_retry_interval(
            clock.clone(),
            target.interval_ns.min(remaining_ns),
            cancellation,
        )
        .await?;
    }
    Ok(())
}

async fn execute_probe(
    executor: &dyn VllmControlProbeExecutor,
    request: VllmControlProbeRequest,
    cancellation: Option<&RunCancellation>,
) -> Result<VllmControlProbeResponse> {
    let Some(cancellation) = cancellation else {
        return Ok(executor.execute(request).await);
    };
    if cancellation.is_cancelled() {
        return Err(anyhow::Error::new(
            aiperf_core::clock::cancellation::RunCancellationError(
                "native vLLM control preflight cancelled",
            ),
        ));
    }
    tokio::select! {
        biased;
        () = cancellation.cancelled() => Err(anyhow::Error::new(aiperf_core::clock::cancellation::RunCancellationError("native vLLM control preflight cancelled"))),
        response = executor.execute(request) => Ok(response),
    }
}

async fn wait_for_retry_interval(
    clock: Rc<dyn Clock>,
    duration_ns: i64,
    cancellation: Option<&RunCancellation>,
) -> Result<()> {
    let Some(cancellation) = cancellation else {
        clock.sleep(duration_ns).await;
        return Ok(());
    };
    if cancellation.is_cancelled() {
        return Err(anyhow::Error::new(
            aiperf_core::clock::cancellation::RunCancellationError(
                "native vLLM control preflight cancelled",
            ),
        ));
    }
    tokio::select! {
        biased;
        () = cancellation.cancelled() => Err(anyhow::Error::new(aiperf_core::clock::cancellation::RunCancellationError("native vLLM control preflight cancelled"))),
        () = clock.sleep(duration_ns) => Ok(()),
    }
}

/// Exact native vLLM unary request handed to an injected executor.
#[derive(Clone)]
pub struct VllmControlProbeRequest {
    authority: String,
    metadata: BTreeMap<String, String>,
    client: ClientConfig,
    connection_reuse: ConnectionReuseStrategy,
    session_header: Option<String>,
    application: GrpcApplicationRequest,
    transport_timeout_ns: i64,
    timeout_ns: i64,
    is_final: bool,
}

impl VllmControlProbeRequest {
    /// Borrow the exact provider request for deterministic boundary tests.
    #[cfg(test)]
    pub const fn application(&self) -> &GrpcApplicationRequest {
        &self.application
    }
}

impl fmt::Debug for VllmControlProbeRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VllmControlProbeRequest")
            .field("authority", &self.authority)
            .field("method", &self.application.method().path())
            .field("metadata_count", &self.metadata.len())
            .field("session_header_set", &self.session_header.is_some())
            .field("timeout_ns", &self.timeout_ns)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug)]
enum VllmControlProbeFailure {
    Transport {
        kind: GrpcErrorKind,
        code: u16,
        grpc_status_code: Option<i32>,
    },
    RpcStatus(i32),
    Protocol(&'static str),
}

impl VllmControlProbeFailure {
    fn diagnostic(&self) -> String {
        match self {
            Self::Transport {
                kind,
                grpc_status_code: Some(status_code),
                ..
            } => format!("gRPC transport failed (kind={kind:?}, status_code={status_code})"),
            Self::Transport { kind, code: 0, .. } => {
                format!("gRPC transport failed (kind={kind:?})")
            }
            Self::Transport { kind, code, .. } => {
                format!("gRPC transport failed (kind={kind:?}, code={code})")
            }
            Self::RpcStatus(code) => {
                format!("gRPC call returned a non-OK status (status_code={code})")
            }
            Self::Protocol(diagnostic) => (*diagnostic).to_owned(),
        }
    }
}

/// Byte response from one injected native vLLM probe.
#[derive(Clone, Debug)]
pub struct VllmControlProbeResponse {
    payload: Option<Bytes>,
    failure: Option<VllmControlProbeFailure>,
}

impl VllmControlProbeResponse {
    /// Construct one successful unary response for deterministic tests.
    pub fn success(payload: Bytes) -> Self {
        Self {
            payload: Some(payload),
            failure: None,
        }
    }

    /// Construct one redacted RPC-status response for deterministic tests.
    pub fn rpc_status(code: i32) -> Self {
        Self {
            payload: None,
            failure: Some(VllmControlProbeFailure::RpcStatus(code)),
        }
    }

    fn transport(error: &GrpcTransportError) -> Self {
        let details = error.details();
        Self {
            payload: None,
            failure: Some(VllmControlProbeFailure::Transport {
                kind: details.kind,
                code: details.code,
                grpc_status_code: details.grpc_status_code,
            }),
        }
    }

    fn protocol(diagnostic: &'static str) -> Self {
        Self {
            payload: None,
            failure: Some(VllmControlProbeFailure::Protocol(diagnostic)),
        }
    }
}

/// Injected executor for deterministic native vLLM control-plane tests.
#[async_trait(?Send)]
pub trait VllmControlProbeExecutor: fmt::Debug {
    /// Execute one exact unary request.
    async fn execute(&self, request: VllmControlProbeRequest) -> VllmControlProbeResponse;
}

/// Original native unary transport executor.
pub struct NativeVllmControlProbeExecutor {
    clock: Rc<dyn Clock>,
    transports: RefCell<Vec<CachedPreflightTransport>>,
}

struct CachedPreflightTransport {
    authority: String,
    session_header: Option<String>,
    config: GrpcClientConfig,
    transport: Rc<GrpcTransport>,
}

impl NativeVllmControlProbeExecutor {
    /// Snapshot actual cached transport sticky-channel counts for external proofs.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn transport_sticky_counts_for_probe(&self) -> Vec<usize> {
        self.transports
            .borrow()
            .iter()
            .map(|cached| cached.transport.sticky_channel_count())
            .collect()
    }

    /// Construct the original executor with its caller-owned clock.
    pub fn new(clock: Rc<dyn Clock>) -> Self {
        Self {
            clock,
            transports: RefCell::new(Vec::new()),
        }
    }

    fn transport_for(
        &self,
        request: &VllmControlProbeRequest,
    ) -> std::result::Result<Rc<GrpcTransport>, GrpcTransportError> {
        let config = preflight_grpc_client_config(request.transport_timeout_ns, &request.client);
        if let Some(cached) = self.transports.borrow().iter().find(|cached| {
            cached.authority == request.authority
                && cached.session_header == request.session_header
                && cached.config == config
        }) {
            return Ok(cached.transport.clone());
        }
        let mut transport = GrpcTransport::new(
            self.clock.clone(),
            config.clone(),
            [request.authority.clone()],
        )?;
        if let Some(session_header) = &request.session_header {
            transport = transport.with_session_header(session_header.clone());
        }
        let transport = Rc::new(transport);
        self.transports.borrow_mut().push(CachedPreflightTransport {
            authority: request.authority.clone(),
            session_header: request.session_header.clone(),
            config,
            transport: transport.clone(),
        });
        Ok(transport)
    }
}

impl fmt::Debug for NativeVllmControlProbeExecutor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeVllmControlProbeExecutor")
            .finish_non_exhaustive()
    }
}

#[async_trait(?Send)]
impl VllmControlProbeExecutor for NativeVllmControlProbeExecutor {
    async fn execute(&self, request: VllmControlProbeRequest) -> VllmControlProbeResponse {
        let transport = match self.transport_for(&request) {
            Ok(transport) => transport,
            Err(error) => return VllmControlProbeResponse::transport(&error),
        };
        let mut config = GrpcRequestConfig::new(String::new())
            .reuse(request.connection_reuse)
            .streaming(false);
        config.metadata = request.metadata.clone();
        config.total_timeout_ns = Some(request.timeout_ns);
        if request.connection_reuse == ConnectionReuseStrategy::StickyUserSessions {
            config.correlation_id = Some(PREFLIGHT_CORRELATION_ID.to_owned());
            config.is_final_turn = request.is_final;
        }
        let mut dispatch = match transport
            .dispatch_application(&config, &request.application)
            .await
        {
            Ok(dispatch) => dispatch,
            Err(error) => return VllmControlProbeResponse::transport(error.error()),
        };
        let frame = match dispatch.next_event().await {
            Ok(Some(GrpcWireEvent::Frame(frame))) => frame,
            Ok(Some(GrpcWireEvent::End(end))) => {
                return VllmControlProbeResponse::rpc_status(end.status.code);
            }
            Ok(None) => {
                return VllmControlProbeResponse::protocol(
                    "gRPC call ended without a response frame",
                );
            }
            Err(error) => return VllmControlProbeResponse::transport(&error),
        };
        match dispatch.next_event().await {
            Ok(Some(GrpcWireEvent::End(end))) if end.status.code == 0 => {}
            Ok(Some(GrpcWireEvent::End(end))) => {
                return VllmControlProbeResponse::rpc_status(end.status.code);
            }
            Ok(Some(GrpcWireEvent::Frame(_))) => {
                return VllmControlProbeResponse::protocol(
                    "unary gRPC call returned more than one response frame",
                );
            }
            Ok(None) => {
                return VllmControlProbeResponse::protocol(
                    "unary gRPC call ended without terminal status",
                );
            }
            Err(error) => return VllmControlProbeResponse::transport(&error),
        }
        match dispatch.next_event().await {
            Ok(None) => VllmControlProbeResponse::success(frame.payload().clone()),
            Ok(Some(_)) => VllmControlProbeResponse::protocol(
                "unary gRPC call emitted an event after terminal status",
            ),
            Err(error) => VllmControlProbeResponse::transport(&error),
        }
    }
}

fn preflight_grpc_client_config(timeout_ns: i64, client: &ClientConfig) -> GrpcClientConfig {
    GrpcClientConfig {
        max_receive_message_size: MAX_PREFLIGHT_MESSAGE_SIZE,
        max_send_message_size: MAX_PREFLIGHT_MESSAGE_SIZE,
        channel_ready_timeout_ns: timeout_ns,
        max_connect_retries: 0,
        connect_retry_backoff_ns: 0,
        total_timeout_ns: Some(timeout_ns),
        trace_chunks: false,
        ssl_verify: client.ssl_verify,
        uds_path: client.uds_path.clone(),
        proxy: client.proxy.clone(),
    }
}

fn vllm_control_authority(raw: &str) -> Result<String> {
    let url = Url::parse(raw).with_context(|| "parsing native vLLM gRPC target")?;
    ensure!(
        matches!(url.scheme(), "grpc" | "grpcs"),
        "native vLLM control preflight requires a grpc:// or grpcs:// target"
    );
    ensure!(
        url.username().is_empty() && url.password().is_none(),
        "native vLLM control target must not contain user information"
    );
    ensure!(
        matches!(url.path(), "" | "/") && url.query().is_none() && url.fragment().is_none(),
        "native vLLM control target must contain only a scheme and authority"
    );
    let host = match url
        .host()
        .ok_or_else(|| anyhow!("native vLLM control target is missing a host"))?
    {
        Host::Domain(host) => host.to_owned(),
        Host::Ipv4(host) => host.to_string(),
        Host::Ipv6(host) => format!("[{host}]"),
    };
    let port = url
        .port()
        .unwrap_or_else(|| if url.scheme() == "grpcs" { 443 } else { 80 });
    Ok(format!("{}://{host}:{port}", url.scheme()))
}

fn positive_seconds_to_ns(value: f64, field: &str) -> Result<i64> {
    ensure!(
        value.is_finite() && value > 0.0,
        "{field} must be finite and positive"
    );
    let nanoseconds = value * 1_000_000_000.0;
    ensure!(nanoseconds < i64::MAX as f64, "{field} exceeds Clock range");
    let nanoseconds = nanoseconds.round() as i64;
    ensure!(nanoseconds > 0, "{field} is below Clock precision");
    Ok(nanoseconds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::endpoints::RawEndpointConfig;
    use aiperf_core::grpc_protocols::GrpcStatusFacts;
    use aiperf_core::registry::registry_id::RegistryId as EndpointId;

    #[test]
    fn native_control_authority_rejects_paths_queries_and_fragments() {
        for raw in [
            "grpc://example.test:50051/service",
            "grpc://example.test:50051/?option=value",
            "grpcs://example.test/#fragment",
        ] {
            let error = vllm_control_authority(raw).expect_err("suffix must be rejected");
            assert!(
                error
                    .to_string()
                    .contains("must contain only a scheme and authority"),
                "{raw:?}: {error:#}"
            );
        }
    }

    #[test]
    fn native_plan_carries_the_profile_session_header() {
        let profile = ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: EndpointId::new(VLLM_GRPC_ENDPOINT_ID).unwrap(),
            config: RawEndpointConfig {
                urls: vec!["grpc://vllm.example.test:50051".into()],
                streaming: true,
                wait_for_model_timeout: 1.0,
                wait_for_model_interval: 0.1,
                wait_for_model_interval_set: true,
                ..RawEndpointConfig::default()
            },
            connection_reuse: ConnectionReuseStrategy::StickyUserSessions,
            client: ClientConfig::default(),
            session_header: Some("x-router-session".into()),
        };

        let plan = NativeVllmControlPreflightPlan::prepare(
            &[profile],
            &EndpointRegistry::builtin().unwrap(),
            &["fixture-model".into()],
        )
        .unwrap();

        assert_eq!(
            plan.targets[0].session_header.as_deref(),
            Some("x-router-session")
        );
    }

    #[test]
    fn transport_and_status_diagnostics_discard_server_controlled_text() {
        let transport = GrpcTransportError::new(
            GrpcErrorKind::Rpc,
            "hostile transport message bearer-secret",
            503,
        );
        let response = VllmControlProbeResponse::transport(&transport);
        let diagnostic = response.failure.unwrap().diagnostic();
        assert_eq!(diagnostic, "gRPC transport failed (kind=Rpc, code=503)");
        assert!(!diagnostic.contains("hostile"));
        assert!(!diagnostic.contains("bearer-secret"));

        for (kind, code, expected) in [
            (
                GrpcErrorKind::Protocol,
                0,
                "gRPC transport failed (kind=Protocol)",
            ),
            (
                GrpcErrorKind::Http,
                407,
                "gRPC transport failed (kind=Http, code=407)",
            ),
        ] {
            let error = GrpcTransportError::new(kind, "hostile proxy message bearer-secret", code);
            let diagnostic = VllmControlProbeResponse::transport(&error)
                .failure
                .unwrap()
                .diagnostic();
            assert_eq!(diagnostic, expected);
            assert!(!diagnostic.contains("bearer-secret"));
        }

        let status = GrpcStatusFacts {
            code: 13,
            message: "hostile server status tokenizer-secret".into(),
            details: Bytes::from_static(b"secret-details"),
            http_status: 500,
        };
        let response = VllmControlProbeResponse::rpc_status(status.code);
        let diagnostic = response.failure.unwrap().diagnostic();
        assert_eq!(
            diagnostic,
            "gRPC call returned a non-OK status (status_code=13)"
        );
        assert!(!diagnostic.contains("hostile"));
        assert!(!diagnostic.contains("tokenizer-secret"));
    }
}
