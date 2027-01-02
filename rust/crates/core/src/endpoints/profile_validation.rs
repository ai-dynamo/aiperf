// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static validation of authored endpoint profiles and the validated profile
//! vocabulary shared by run validation, execution preparation, and eval.
//!
//! [`validate_endpoint_profiles_v2`] strictly decodes and statically validates
//! every authored endpoint profile through the exact frozen endpoint registry.
//! Preparation performed here is local: it compiles any endpoint-owned
//! template/selector, constructs readiness request policy, and resolves
//! authored endpoint TLS material with bounded regular-file reads, but never
//! creates artifacts, opens sockets, loads datasets, or starts a worker.
//! Execute repeats this validation and retains fresh worker-local bindings
//! during full preparation.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::config::model::BenchmarkRun;
use crate::config::model::config::AGENTPERF_V2_SCENARIO;
use crate::config::model::endpoint::{
    CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND, Endpoint, EndpointType,
    RequestContentType as ModelRequestContentType, ResetKvCacheConfig as ModelResetKvCacheConfig,
    ServerProfilerConfig as ModelServerProfilerConfig, WaitForModelMode, connect_retry_backoff_ns,
    validate_server_profiler_urls,
};
use crate::config::model::transport::Transport;
use crate::endpoints::config::SystemPromptListSeparator;
use crate::model::exchange::endpoint::EndpointAuthType;
use crate::model::exchange::measure::ConnectionReuseStrategy;
use crate::registry::registry_id::RegistryId as EndpointId;
use crate::transport_http_wire::config::ClientConfig;
use crate::transport_http_wire::models::HttpVersion;
use anyhow::{Result, anyhow, ensure};
use serde::Deserialize;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, value::RawValue};

use crate::endpoints::config::{
    RawEndpointConfig, RequestContentType, ResetKvCacheConfig, ServerProfilerConfig,
};
use crate::endpoints::registry::{EndpointRegistry, ReadinessPolicy};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResetKvCacheConfigV2 {
    #[serde(default, alias = "timeoutSeconds")]
    timeout_seconds: Option<f64>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default, alias = "maxRetrySeconds")]
    max_retry_seconds: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ServerProfilerConfigV2 {
    #[serde(default)]
    urls: Option<Vec<String>>,
    #[serde(default, alias = "startBody")]
    start_body: Option<Map<String, Value>>,
    #[serde(default, alias = "timeoutSeconds")]
    timeout_seconds: Option<f64>,
    #[serde(default, alias = "startPath")]
    start_path: Option<String>,
    #[serde(default, alias = "stopPath")]
    stop_path: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EndpointProfileConfigV2 {
    id: String,
    #[serde(rename = "type")]
    endpoint_id: EndpointId,
    urls: Vec<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default, alias = "resetKvCache")]
    reset_kv_cache: Option<ResetKvCacheConfigV2>,
    #[serde(default, alias = "serverProfiler")]
    server_profiler: Option<ServerProfilerConfigV2>,
    #[serde(default)]
    streaming: bool,
    #[serde(default, alias = "allowEmptyContent")]
    allow_empty_content: bool,
    #[serde(default)]
    request_content_type: Option<RequestContentType>,
    #[serde(default)]
    template: Option<String>,
    #[serde(default)]
    response_field: Option<String>,
    #[serde(default)]
    readiness_path: Option<String>,
    #[serde(default = "default_timeout_seconds")]
    timeout_seconds: f64,
    /// Maximum gap between response bytes, in seconds; `0` disables the
    /// read-idle deadline. Config-v2 spells it `readIdleTimeout`.
    #[serde(
        default = "default_read_idle_timeout_seconds",
        alias = "readIdleTimeout"
    )]
    read_idle_timeout: f64,
    #[serde(default = "default_polling_interval_seconds")]
    polling_interval_seconds: f64,
    #[serde(default)]
    download_video_content: bool,
    #[serde(default)]
    wait_for_model_timeout: f64,
    #[serde(default = "default_wait_for_model_interval")]
    wait_for_model_interval: f64,
    #[serde(default = "default_wait_for_model_mode")]
    wait_for_model_mode: String,
    #[serde(
        default,
        rename = "use_legacy_max_tokens",
        alias = "useLegacyMaxTokens"
    )]
    use_legacy_max_tokens: bool,
    #[serde(default)]
    use_server_token_count: bool,
    #[serde(default, alias = "perChunkUsage")]
    per_chunk_usage: bool,
    #[serde(default)]
    headers: crate::model::exchange::headers::HeaderList,
    #[serde(default)]
    api_key: Option<String>,
    /// Auth mechanism for this endpoint. `sigv4` signs each trial with AWS
    /// Signature Version 4; credentials resolve at the transport boundary and
    /// never cross this configuration surface.
    #[serde(default, alias = "authType")]
    auth_type: Option<EndpointAuthType>,
    /// AWS region for the request. Required when `auth_type` is `sigv4`.
    #[serde(default, alias = "awsRegion")]
    aws_region: Option<String>,
    /// Named AWS credentials profile. Unset uses the AWS SDK's default
    /// credential chain.
    #[serde(default, alias = "awsProfile")]
    aws_profile: Option<String>,
    /// SigV4 signing name — the credential scope, which is not always the API
    /// id (the `sagemaker-runtime` API signs as `sagemaker`). Required when
    /// `auth_type` is `sigv4` unless the SageMaker transport derives it.
    #[serde(default, alias = "awsService")]
    aws_service: Option<String>,
    /// SageMaker Runtime routing options; presence means the SageMaker
    /// transport overlay applies.
    #[serde(default)]
    sagemaker: Option<crate::model::exchange::endpoint::SageMakerRouting>,
    #[serde(default)]
    extra: Map<String, Value>,
    #[serde(default)]
    connection_reuse: ConnectionReuseStrategy,
    #[serde(default)]
    session_header: Option<String>,
    #[serde(default)]
    http2: bool,
    #[serde(default = "default_ssl_verify", alias = "sslVerify")]
    ssl_verify: bool,
    /// PEM bundle of TLS trust roots for this endpoint; when authored it
    /// replaces the ambient native roots (never extends them). Resolved
    /// fail-closed into `ClientConfig.prepared_tls` before any connection,
    /// per the TLS trust semantics contract.
    #[serde(default, alias = "sslCaBundlePath")]
    ssl_ca_bundle_path: Option<String>,
    /// PEM client certificate chain for mutual TLS; must be authored together
    /// with `ssl_client_key_path`.
    #[serde(default, alias = "sslClientCertPath")]
    ssl_client_cert_path: Option<String>,
    /// PEM client private key for mutual TLS; must be authored together with
    /// `ssl_client_cert_path`.
    #[serde(default, alias = "sslClientKeyPath")]
    ssl_client_key_path: Option<String>,
    /// Optional Unix-domain socket path. When set, the HTTP transport connects
    /// over this socket (HTTP/1.1) instead of TCP; the endpoint `urls` still
    /// supply the request path and `Host` header. Carried out-of-band alongside
    /// `urls` (like `ssl_verify`/`http2`) because a `unix://` URL is rejected by
    /// the frontend's http(s)-only scheme validators.
    #[serde(default)]
    uds_path: Option<String>,
    #[serde(default = "default_connection_limit", alias = "connectionLimit")]
    connection_limit: usize,
    #[serde(default = "default_keepalive_timeout", alias = "keepaliveTimeout")]
    keepalive_timeout: f64,
    /// Canonical inheritance provenance; absent preserves direct-wire policy.
    #[serde(default)]
    http_environment_defaults: Option<crate::model::exchange::endpoint::HttpEnvironmentDefaults>,
    /// Extra trials to (re)establish a connection after a connect-phase
    /// failure (DNS/TCP/TLS/handshake). Retries apply only before any request
    /// bytes are sent, so a partially processed request is never re-issued.
    /// `0` (the default) preserves fail-fast behavior.
    #[serde(default)]
    max_connect_retries: u32,
    #[serde(default)]
    max_response_body_bytes: Option<u64>,
    /// Base linear backoff, in seconds, slept between connect retries. Trial
    /// `n` (1-based) waits `connect_retry_backoff_seconds * n`. `0` (the
    /// default) retries with no wait.
    #[serde(default)]
    connect_retry_backoff_seconds: f64,
    /// Explicit forward-proxy URL for benchmark traffic. When set, HTTP CONNECT
    /// tunnels every connection to this endpoint through the proxy (applied as
    /// authored, including for loopback). Adds the proxy hop to connection
    /// establishment; steady-state per-request latency over a warm tunnel is
    /// unaffected.
    #[serde(default)]
    proxy: Option<String>,
    /// Honor the ambient proxy environment (`HTTPS_PROXY`/`NO_PROXY`, loopback
    /// excluded) for benchmark traffic. Ignored when `proxy` is set.
    #[serde(default)]
    proxy_from_env: bool,
}

/// One statically validated endpoint profile and its normalized policy.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedEndpointProfileV2 {
    /// Run-local profile name referenced by workload inputs.
    pub profile_id: String,
    /// Canonical endpoint dialect selected from the frozen registry.
    pub endpoint_id: EndpointId,
    /// Identity-free endpoint policy after descriptor/factory normalization.
    pub config: RawEndpointConfig,
    /// Authored HTTP connection reuse policy.
    pub connection_reuse: ConnectionReuseStrategy,
    /// Fully validated HTTP client policy retained directly for worker-local
    /// transport construction.
    pub client: ClientConfig,
    /// Optional authored session-affinity header name.
    pub session_header: Option<String>,
}

impl ValidatedEndpointProfileV2 {
    /// Prepare this profile's endpoint and return its own request headers:
    /// the authored `headers` plus the `api_key`-derived credential (absent
    /// under an explicit `auth_type`), exactly as the worker's prepared table
    /// computes them for materialized requests.
    pub fn resolve_endpoint_headers(
        &self,
        endpoints: &EndpointRegistry,
    ) -> Result<crate::model::exchange::headers::HeaderList> {
        Ok(endpoints
            .prepare(&self.endpoint_id, self.config.clone())?
            .headers()
            .clone())
    }
}

/// One trial's prepared endpoint: the run validator's output plus the
/// profile's effective wire model.
///
/// The validated profile retains no model (upstream the model is a run-level
/// input); an eval A/B pair assigns each profile its own, so the plane takes
/// it beside the profile rather than from a run config.
#[derive(Clone, Debug)]
pub struct PreparedEndpointProfile {
    /// The statically validated endpoint profile.
    pub profile: ValidatedEndpointProfileV2,
    /// The trial's effective wire model for this profile.
    pub model: String,
}

fn warn_streaming_disabled(endpoint_id: &str) {
    if crate::endpoints::config::mark_streaming_fallback_warned(endpoint_id) {
        tracing::warn!(
            endpoint_type = %endpoint_id,
            "Streaming is not supported for endpoint type '{endpoint_id}'. Streaming will be disabled."
        );
    }
}

/// Normalize unsupported streaming on the typed run before any downstream
/// validator, artifact, telemetry label, or deadline policy reads it.
///
/// Canonical Config-v2 preparation calls this after materialization and before
/// `crate::config::validate`, matching the oracle's model-validator ordering.
/// The endpoint-preparation fallback remains as a second line of defense for
/// direct protocol-v2 inputs, which receive the same warning at that boundary.
///
/// Only a resolved endpoint that declares no streaming support is normalized.
/// An invalid or unknown endpoint identifier and a malformed named-profile
/// shape are left untouched for the registry validator, which owns their
/// rule-specific diagnostics and did-you-mean suggestions.
pub fn normalize_streaming(run: &mut BenchmarkRun, endpoints: &EndpointRegistry) {
    if let Some(endpoint) = run.cfg.endpoint.as_mut()
        && endpoint.streaming
        && let Some(endpoint_id) =
            resolved_without_streaming(endpoints, endpoint.endpoint_type.0.as_str())
    {
        warn_streaming_disabled(endpoint_id.as_str());
        endpoint.streaming = false;
    }
    for profile in run.cfg.endpoint_profiles.values_mut() {
        let Some(object) = profile.as_object_mut() else {
            continue;
        };
        if !object
            .get("streaming")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        {
            continue;
        }
        let Some(endpoint_id) = object
            .get("type")
            .and_then(serde_json::Value::as_str)
            .and_then(|endpoint_type| resolved_without_streaming(endpoints, endpoint_type))
        else {
            continue;
        };
        warn_streaming_disabled(endpoint_id.as_str());
        object.insert("streaming".to_owned(), Value::Bool(false));
    }
}

/// The endpoint identifier when it resolves to a factory that cannot stream;
/// `None` when it streams or does not resolve.
fn resolved_without_streaming(
    endpoints: &EndpointRegistry,
    endpoint_type: &str,
) -> Option<EndpointId> {
    let endpoint_id = EndpointId::new(endpoint_type).ok()?;
    let streams = endpoints
        .resolve_factory(&endpoint_id)
        .ok()?
        .descriptor()
        .supports_streaming;
    (!streams).then_some(endpoint_id)
}

/// Strictly decode and statically validate every authored endpoint profile
/// through the exact frozen endpoint registry.
///
/// Preparation performed here is local: it compiles any endpoint-owned
/// template/selector, constructs readiness request policy, and resolves
/// authored endpoint TLS material with bounded regular-file reads, but never
/// creates artifacts, opens sockets, loads datasets, or starts a worker.
/// Execute repeats this validation and retains fresh worker-local bindings
/// during full preparation.
pub fn validate_endpoint_profiles_v2(
    run: &BenchmarkRun,
    endpoints: &EndpointRegistry,
) -> Result<Vec<ValidatedEndpointProfileV2>> {
    let profiles = endpoint_profiles_for_run(run)?;
    let mut validated = Vec::with_capacity(profiles.profiles.len());
    for (index, authored) in profiles.profiles.iter().enumerate() {
        let config = strict_decode::<EndpointProfileConfigV2>(
            authored,
            &format!("endpoint profile {index}"),
        )?;
        ensure!(
            !config.id.is_empty() && config.id.trim() == config.id,
            "endpoint profile {index}.id must be non-empty and contain no surrounding whitespace"
        );
        let canonical_id = endpoints.canonical_id(&config.endpoint_id)?.clone();
        ensure!(
            matches!(run.cfg.transport, Some(Transport::DryRun(_))) || !config.urls.is_empty(),
            "endpoint profile {index}.urls cannot be empty"
        );
        ensure!(
            config.connection_limit > 0,
            "endpoint profile {index}.connection_limit must be positive"
        );
        if let Some(max_response_body_bytes) = config.max_response_body_bytes {
            ensure!(
                max_response_body_bytes > 0,
                "endpoint profile {index}.max_response_body_bytes must be positive"
            );
        }
        ensure!(
            matches!(
                config.wait_for_model_mode.as_str(),
                "models" | "inference" | "both"
            ),
            "endpoint profile {index}.wait_for_model_mode must be models, inference, or both"
        );
        if let Some(header) = &config.session_header {
            ensure!(
                !header.trim().is_empty() && header.trim() == header,
                "endpoint profile {index}.session_header must be non-empty and contain no surrounding whitespace"
            );
        }
        if let Some(urls) = config
            .server_profiler
            .as_ref()
            .and_then(|profiler| profiler.urls.as_deref())
        {
            validate_server_profiler_urls(urls)
                .map_err(|error| anyhow!("endpoint profile {index}: {error}"))?;
        }
        let raw = RawEndpointConfig {
            urls: config.urls,
            path: config.path,
            reset_kv_cache: config.reset_kv_cache.map(|config| ResetKvCacheConfig {
                timeout_seconds: config.timeout_seconds,
                path: config.path,
                max_retry_seconds: config.max_retry_seconds,
            }),
            server_profiler: config.server_profiler.map(|config| ServerProfilerConfig {
                urls: config.urls,
                start_body: config.start_body,
                timeout_seconds: config.timeout_seconds,
                start_path: config.start_path,
                stop_path: config.stop_path,
            }),
            streaming: config.streaming,
            allow_empty_content: config.allow_empty_content,
            request_content_type: config.request_content_type,
            template: config.template,
            response_field: config.response_field,
            readiness_path: config.readiness_path,
            timeout_seconds: config.timeout_seconds,
            polling_interval_seconds: config.polling_interval_seconds,
            download_video_content: config.download_video_content,
            wait_for_model_timeout: config.wait_for_model_timeout,
            wait_for_model_interval: config.wait_for_model_interval,
            wait_for_model_mode: config.wait_for_model_mode,
            wait_for_model_interval_set: true,
            wait_for_model_mode_set: true,
            use_legacy_max_tokens: config.use_legacy_max_tokens,
            use_server_token_count: config.use_server_token_count,
            per_chunk_usage: config.per_chunk_usage,
            headers: config.headers,
            sensitive_header_names: Default::default(),
            restored_secret_values: Default::default(),
            api_key: config.api_key,
            auth_type: config.auth_type,
            aws_region: config.aws_region,
            aws_profile: config.aws_profile,
            aws_service: config.aws_service,
            sagemaker: config.sagemaker,
            extra: (!config.extra.is_empty()).then_some(config.extra),
            system_prompt_list_separator: if run.cfg.scenario.as_deref()
                == Some(AGENTPERF_V2_SCENARIO)
            {
                SystemPromptListSeparator::None
            } else {
                SystemPromptListSeparator::JoinSeparator
            },
        };
        let readiness_enabled = raw.wait_for_model_timeout > 0.0;
        let prepared = endpoints.prepare(&canonical_id, raw)?;
        // Whether any model's readiness probes run over gRPC: those clients
        // cannot honor authored endpoint TLS material, so the combination is
        // rejected below instead of silently dropping the policy.
        let mut grpc_readiness = false;
        if readiness_enabled {
            let models = run
                .cfg
                .models
                .as_ref()
                .ok_or_else(|| anyhow!("endpoint readiness requires run.cfg.models"))?;
            for model in &models.items {
                grpc_readiness |= matches!(
                    prepared.readiness_policy(&model.name)?,
                    ReadinessPolicy::Grpc(_)
                );
            }
        }
        let effective = prepared.config().to_raw();
        if config.streaming && !effective.streaming {
            warn_streaming_disabled(canonical_id.as_str());
        }
        let proxy_target = effective
            .urls
            .first()
            .map(|raw| url::Url::parse(raw))
            .transpose()
            .map_err(|_| anyhow!("endpoint profile {index}: invalid proxy target URL"))?;
        let proxy = crate::transport_sdk::proxy::resolve(
            config.proxy.as_deref(),
            config.proxy_from_env,
            proxy_target.as_ref(),
        )
        .map_err(|reason| {
            // `resolve`'s reason names the unsupported scheme and never embeds
            // the proxy URL, so it is safe to surface as-is. The authored URL
            // is deliberately not appended: a refusal diagnostic must not carry
            // the proxy host, port, userinfo, path or query.
            anyhow!("endpoint profile {index}: {reason}")
        })?;
        // One shared ambient decision requires all authored/fallback candidates to agree.
        // Keep the origin marker for direct decisions too: foreign targets cannot inherit it.
        let ambient_proxy_origins = if config.proxy_from_env
            && config
                .proxy
                .as_deref()
                .is_none_or(|proxy| proxy.trim().is_empty())
        {
            use crate::transport_http_wire::config::defaults::AmbientProxyOrigin;
            use crate::transport_sdk::proxy::ProxyConfig;

            let has_http_fallback = matches!(run.cfg.transport.as_ref(),
                Some(Transport::Websocket(websocket)) if websocket.fallback ==
                    crate::config::model::transport::WebSocketFallback::HttpSse);
            let profiler_urls = effective
                .server_profiler
                .as_ref()
                .and_then(|profiler| profiler.urls.as_deref())
                .unwrap_or_default();
            let mut origins = Vec::new();
            for raw in effective.urls.iter().chain(profiler_urls.iter()) {
                let target = url::Url::parse(raw)
                    .map_err(|_| anyhow!("endpoint profile {index}: invalid proxy target URL"))?;
                let mut candidates = vec![target];
                if has_http_fallback {
                    let scheme = match candidates[0].scheme() {
                        "ws" => Some("http"),
                        "wss" => Some("https"),
                        _ => None,
                    };
                    if let Some(scheme) = scheme {
                        let mut fallback = candidates[0].clone();
                        fallback.set_scheme(scheme).map_err(|_| {
                            anyhow!("endpoint profile {index}: invalid proxy fallback URL")
                        })?;
                        candidates.push(fallback);
                    }
                }
                for target in candidates {
                    // Every candidate goes through the fallible resolver: the
                    // infallible one collapses "an ambient proxy applies but
                    // cannot be honoured" into `None`, which would let a
                    // loopback-first profile admit a foreign origin under a
                    // direct policy while the operator's proxy is silently
                    // bypassed.
                    let decision = ProxyConfig::from_env_for(&target)
                        .map_err(|reason| anyhow!("endpoint profile {index}: {reason}"))?;
                    ensure!(
                        decision == proxy,
                        "endpoint profile {index}: proxy_from_env requires identical proxy decisions; \
                         use an explicit proxy or split URLs into homogeneous endpoint profiles"
                    );
                    let origin = AmbientProxyOrigin::from_url(&target).ok_or_else(|| {
                        anyhow!("endpoint profile {index}: proxy target requires a host")
                    })?;
                    origins.push(origin);
                }
            }
            Some(Arc::from(origins))
        } else {
            None
        };
        if proxy.is_some() {
            tracing::warn!(
                profile = %config.id,
                "benchmark traffic is routed through a proxy; connection-establishment \
                 latency includes the proxy hop (per-request latency over a warm tunnel is not)"
            );
        }
        // Dry-run does not dial the benchmark endpoint.
        let never_dials = matches!(run.cfg.transport, Some(Transport::DryRun(_)));
        // `never_dials` covers the request executor only. Two endpoint-dialing
        // sidecars consume the default endpoint profile's `ClientConfig` — which
        // carries `uds_path`, `prepared_tls`, and `proxy` — on the
        // single-process native path, so a run whose request executor does not
        // dial can still dial:
        //
        //   * the server-metrics scrape, which dials endpoint-derived scrape
        //     targets with that client whenever the policy is enabled and the
        //     endpoint authors urls (`server_metrics.rs`). This is deliberately
        //     narrower than `lower_server_metrics`, which also lowers for
        //     policy-only `server_metrics.urls`: those keep the default fetcher,
        //     which carries no `uds_path`/`prepared_tls`, so they cannot drop the
        //     endpoint's authored policy.
        //   * the endpoint-control hooks, which the profiler phase sidecar drives whenever
        //     the endpoint authors `server_profiler` (`entrypoints.rs`
        //     `attach_server_profiler_hook`, `control_hooks.rs`), and which a
        //     single-process run drives for `reset_kv_cache` too (`cli/execute_mode.rs`,
        //     before `handle_v2` validation) and the distributed controller drives for
        //     both (`distributed/controller.rs` `prepare_controller_control_hooks`).
        //     Both build their client from `run.cfg.endpoint` through
        //     `control_hooks.rs` `validated_profile_from_value`, which carries
        //     `uds_path`/`proxy`/TLS material and repeats these refusals at its own
        //     HTTP-only dial surface — that is what keeps the refusals
        //     effective for the single-process reset hook, which runs before this
        //     validator, and for the controller, which never runs it. The controller
        //     path additionally refuses a non-live transport
        //     (`distributed/controller.rs` `validate_control_hook_transport`).
        //     Both read `run.cfg.endpoint`; `run_dials` means "dials with the endpoint
        //     client", not "the run dials at all" — the exemptions below key on it.
        let default_endpoint = run.cfg.endpoint.as_ref();
        let endpoint_scrape_dials = run
            .cfg
            .server_metrics
            .as_ref()
            .is_some_and(|policy| policy.enabled)
            && default_endpoint.is_some_and(|endpoint| !endpoint.urls.is_empty());
        let endpoint_control_dials = default_endpoint.is_some_and(|endpoint| {
            endpoint.server_profiler.is_some() || endpoint.reset_kv_cache.is_some()
        });
        let run_dials = !never_dials || endpoint_scrape_dials || endpoint_control_dials;
        // TLS trust semantics:
        // authored trust material resolves fail-closed here, before any
        // connection, and every combination that could silently drop it is
        // rejected instead. Diagnostics name fields and paths, never contents.
        let prepared_tls = if config.ssl_ca_bundle_path.is_some()
            || config.ssl_client_cert_path.is_some()
            || config.ssl_client_key_path.is_some()
        {
            ensure!(
                config.ssl_verify,
                "endpoint profile {index}: ssl_verify=false contradicts authored TLS material \
                 (ssl_ca_bundle_path/ssl_client_cert_path/ssl_client_key_path)"
            );
            // Applicability requirements apply whenever the run dials. For a
            // dialing transport that is the request executor itself; for a
            // non-dialing transport it is an endpoint-dialing sidecar — the
            // server-metrics scrape or the endpoint-control profiler hook —
            // which dials with the default endpoint profile's `prepared_tls` and
            // would drop the material exactly as a benchmark dial would.
            if run_dials {
                ensure!(
                    config.uds_path.is_none(),
                    "endpoint profile {index}: uds_path dials a Unix socket that never \
                     negotiates TLS, so authored TLS material could not take effect"
                );
                ensure!(
                    !matches!(run.cfg.transport, Some(Transport::Grpc)),
                    "endpoint profile {index}: the gRPC transport has no authored TLS material \
                     support, so the material could not take effect"
                );
                ensure!(
                    !matches!(run.cfg.transport, Some(Transport::Plugin { .. })),
                    "endpoint profile {index}: plugin transports consume endpoint policy \
                     opaquely, so authored TLS material cannot be proven to take effect"
                );
                let tls_scheme = match run.cfg.transport.as_ref() {
                    Some(Transport::Websocket(_)) => "wss",
                    _ => "https",
                };
                let profiler_urls = effective
                    .server_profiler
                    .as_ref()
                    .and_then(|profiler| profiler.urls.as_deref())
                    .unwrap_or_default();
                let has_tls_url = effective
                    .urls
                    .iter()
                    .chain(profiler_urls.iter())
                    .filter_map(|url| url::Url::parse(url).ok())
                    .any(|url| url.scheme() == tls_scheme);
                ensure!(
                    has_tls_url,
                    "endpoint profile {index}: authored TLS material requires at least one \
                     {tls_scheme}:// endpoint URL"
                );
            }
            // Readiness probes do not run under a non-dialing transport (it
            // exposes no readiness control plane), so this arm stays keyed on
            // the transport even when the server-metrics scrape still dials.
            if !never_dials {
                ensure!(
                    !grpc_readiness,
                    "endpoint profile {index}: gRPC readiness probes cannot honor authored \
                     TLS material"
                );
            }
            crate::endpoints::endpoint_tls::resolve_authored_endpoint_tls(
                &format!("endpoint profile {index}"),
                config.ssl_ca_bundle_path.as_deref(),
                config.ssl_client_cert_path.as_deref(),
                config.ssl_client_key_path.as_deref(),
            )?
        } else {
            None
        };
        // A Unix-domain socket replaces the whole TCP/TLS/proxy dial path: the
        // shared dialer returns the UDS stream before any proxy tunnel or TLS
        // handshake (`crate::transport_sdk::dial::TcpDialer`, and the HTTP
        // transport's `establish_inner`), and the `#[cfg(unix)]` gate means the
        // socket is not dialed at all on other targets. Every remaining
        // authored policy the UDS path would silently drop is rejected here,
        // fail-closed, instead of being ignored. This rests on the invariant
        // that every dialing `uds_path` in a benchmark run originates from
        // `validate_endpoint_profiles_v2`; a path that bypassed it would have
        // to repeat these rejections. (Authored TLS material
        // is already rejected above, keyed on the same `run_dials` condition;
        // the websocket transport keeps its own equivalent guard at factory
        // build, `ws_execution.rs`; the analytic `dry_run` transport never dials
        // the benchmark endpoint and is exempt only while nothing in the run
        // dials — the
        // endpoint-dialing sidecars above keep the refusals.)
        if config.uds_path.is_some()
            && !matches!(run.cfg.transport, Some(Transport::Websocket(_)))
            && run_dials
        {
            ensure!(
                effective
                    .server_profiler
                    .as_ref()
                    .and_then(|profiler| profiler.urls.as_ref())
                    .is_none(),
                "endpoint profile {index}: uds_path cannot represent separate \
                 server_profiler.urls origins"
            );
            ensure!(
                crate::transport_sdk::dial::UNIX_DOMAIN_SOCKET_SUPPORTED,
                "endpoint profile {index}: uds_path requires a Unix platform; the \
                 socket cannot be dialed on this target"
            );
            let tls_scheme = match run.cfg.transport.as_ref() {
                Some(Transport::Grpc) => "grpcs",
                // A plugin transport's dial behavior is opaque, so its TLS
                // scheme cannot be named here: any non-`https` TLS scheme —
                // `grpcs://`, and equally `wss://` — falls through to the
                // `https` check and is not refused. Accepted fail-open — there
                // are no in-tree plugin transports at all (the five in-tree
                // `aiperf_transport` registrations are http, sagemaker, grpc,
                // websocket, and dry_run), and the TLS-material block above
                // already refuses plugin + authored TLS material outright, so
                // this needs an out-of-tree TLS-dialing plugin to matter.
                _ => "https",
            };
            ensure!(
                !effective
                    .urls
                    .iter()
                    .filter_map(|url| url::Url::parse(url).ok())
                    .any(|url| url.scheme() == tls_scheme),
                "endpoint profile {index}: uds_path dials a Unix socket that never \
                 negotiates TLS, so an authored {tls_scheme}:// endpoint URL could not \
                 take effect"
            );
            ensure!(
                proxy.is_none(),
                "endpoint profile {index}: uds_path dials a Unix socket directly, so an \
                 authored or environment-resolved proxy could not take effect"
            );
        }
        let is_http_family = matches!(
            run.cfg.transport,
            None | Some(Transport::Http | Transport::SageMaker)
        );
        let client = ClientConfig {
            total_timeout_ns: seconds_to_optional_ns(
                effective.timeout_seconds,
                &format!("endpoint profile {index}.timeout_seconds"),
            )?,
            // An additional bound, never a replacement: the six-hour total
            // deadline above still caps the whole exchange. `0` disables the
            // read-idle deadline, matching `endpoint.timeout`'s spelling.
            // Streaming requests also bound the response-head wait. A
            // non-streaming generation may legitimately compute silently until
            // its complete response, so only the total deadline bounds its head.
            read_idle_timeout_ns: seconds_to_optional_ns(
                config.read_idle_timeout,
                &format!("endpoint profile {index}.read_idle_timeout"),
            )?,
            head_idle_timeout_ns: if effective.streaming {
                seconds_to_optional_ns(
                    config.read_idle_timeout,
                    &format!("endpoint profile {index}.read_idle_timeout"),
                )?
            } else {
                None
            },
            // A plaintext HTTP target still primes: a redirect or a
            // server-chosen video content URL can dial HTTPS inside a
            // measured request. Only schemes that never leave plaintext
            // (`ws`, `grpc`) skip the setup-time load.
            needs_trust_priming: effective.urls.iter().any(|url| {
                url::Url::parse(url).map_or(true, |url| !matches!(url.scheme(), "ws" | "grpc"))
            }),
            ssl_verify: config.ssl_verify,
            prepared_tls,
            http_version: if config.http2 {
                HttpVersion::Http2PriorKnowledge
            } else {
                HttpVersion::Http1Only
            },
            uds_path: config.uds_path.clone(),
            keepalive_ns: Some(seconds_to_ns(
                config.keepalive_timeout,
                &format!("endpoint profile {index}.keepalive_timeout"),
            )?),
            max_connections_per_origin: config.connection_limit,
            max_connect_retries: config.max_connect_retries,
            max_response_body_bytes: config.max_response_body_bytes,
            connect_retry_backoff_ns: connect_retry_backoff_ns(
                config.connect_retry_backoff_seconds,
            )
            .ok_or_else(|| {
                anyhow!(
                    "endpoint profile {index}.connect_retry_backoff_seconds must be finite and \
                     between 0 and {CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND} seconds (inclusive)"
                )
            })?,
            proxy,
            ambient_proxy_origins,
            ..ClientConfig::default()
        };
        let client = if is_http_family {
            client
                .with_environment_defaults(config.http_environment_defaults.unwrap_or_default())?
        } else {
            client
        };
        ensure!(
            !(client.http_version == HttpVersion::Http2PriorKnowledge && client.force_close),
            "endpoint profile {index}: http2 cannot be combined with \
             AIPERF_HTTP_FORCE_CLOSE=true because per-response close is HTTP/1-scoped"
        );
        validated.push(ValidatedEndpointProfileV2 {
            profile_id: config.id,
            endpoint_id: canonical_id,
            config: effective,
            connection_reuse: config.connection_reuse,
            client,
            session_header: config.session_header,
        });
    }
    Ok(validated)
}

const fn default_timeout_seconds() -> f64 {
    6.0 * 60.0 * 60.0
}

/// Disabled, matching the canonical Config-v2 default
/// (`default_read_idle_timeout` in
/// `aiperf_workloads::resolve::options::canonical_options::endpoint`) and the wire model's
/// serde default (`crate::config::model::endpoint::default_read_idle_timeout`).
const fn default_read_idle_timeout_seconds() -> f64 {
    0.0
}

const fn default_polling_interval_seconds() -> f64 {
    0.1
}

const fn default_wait_for_model_interval() -> f64 {
    5.0
}

fn default_wait_for_model_mode() -> String {
    "inference".to_owned()
}

const fn default_ssl_verify() -> bool {
    true
}

const fn default_connection_limit() -> usize {
    2_500
}

const fn default_keepalive_timeout() -> f64 {
    300.0
}

fn seconds_to_ns(value: f64, field: &str) -> Result<i64> {
    ensure!(
        value.is_finite() && value >= 0.0,
        "{field} must be finite and non-negative"
    );
    let nanoseconds = value * 1_000_000_000.0;
    ensure!(
        nanoseconds < i64::MAX as f64,
        "{field} exceeds the native Clock range"
    );
    let nanoseconds = nanoseconds.round() as i64;
    ensure!(
        value == 0.0 || nanoseconds > 0,
        "{field} must be zero or at least one native Clock nanosecond"
    );
    Ok(nanoseconds)
}

fn seconds_to_optional_ns(value: f64, field: &str) -> Result<Option<i64>> {
    let nanoseconds = seconds_to_ns(value, field)?;
    Ok((nanoseconds > 0).then_some(nanoseconds))
}

/// Strictly decode an authored component config from its retained raw JSON.
///
/// `crate::protocol::sidecar_input` keeps its own private copy of this helper,
/// so the duplication is deliberate until a shared lower-level owner exists for
/// it.
///
/// Authored component configs arrive as `RawValue` text and are buffered
/// through `serde_json::Value` before decoding, at the cost of one extra
/// parse. That keeps `#[serde(flatten)]` (e.g. `PhaseSpec`'s
/// `PhaseCommonSpec`) and `#[serde(untagged)]` `f64` fields decoding from a
/// self-describing value: streaming `from_str` would fail with "invalid type:
/// map, expected f64" if serde_json's global `arbitrary_precision` feature —
/// which represents every number as an internal map — were ever enabled in
/// the dependency graph. The workspace deliberately keeps it off (guarded by
/// `aiperf_workloads::graph::recorded_trace::scalar`'s
/// `serde_json_arbitrary_precision_not_enabled`).
pub fn strict_decode<T>(authored: &RawValue, label: &str) -> Result<T>
where
    T: DeserializeOwned,
{
    strict_decode_with_metadata(authored, label, |_| ()).map(|(decoded, ())| decoded)
}

/// Strictly decode a component and derive metadata from the same buffered
/// `Value` view before the typed decoder consumes it.
///
/// This shares [`strict_decode`]'s buffering and error contract without a
/// second parse or a cloned tree. Metadata is returned only on successful
/// typed decoding; `inspect` must not publish validation side effects.
pub fn strict_decode_with_metadata<T, M>(
    authored: &RawValue,
    label: &str,
    inspect: impl FnOnce(&Value) -> M,
) -> Result<(T, M)>
where
    T: DeserializeOwned,
{
    let value: Value =
        serde_json::from_str(authored.get()).map_err(|error| anyhow!("{label}: {error}"))?;
    let metadata = inspect(&value);
    let decoded = serde_json::from_value(value).map_err(|error| anyhow!("{label}: {error}"))?;
    Ok((decoded, metadata))
}

/// Authored endpoint profiles shared by every transport/workload pair.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EndpointProfilesSpecV2 {
    /// Non-empty raw profiles. Each object must carry `id` and `type`; the
    /// selected endpoint factory owns every remaining key.
    pub profiles: Vec<Box<RawValue>>,
}

#[derive(Serialize)]
struct EndpointFactoryInput {
    urls: Vec<String>,
    #[serde(rename = "type")]
    endpoint_type: EndpointType,
    streaming: bool,
    allow_empty_content: bool,
    use_legacy_max_tokens: bool,
    use_server_token_count: bool,
    per_chunk_usage: bool,
    timeout_seconds: f64,
    read_idle_timeout: f64,
    connection_reuse: ConnectionReuseStrategy,
    ssl_verify: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    ssl_ca_bundle_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ssl_client_cert_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ssl_client_key_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    uds_path: Option<String>,
    connection_limit: u32,
    keepalive_timeout: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    http_environment_defaults: Option<crate::model::exchange::endpoint::HttpEnvironmentDefaults>,
    max_connect_retries: u32,
    connect_retry_backoff_seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_response_body_bytes: Option<u64>,
    download_video_content: bool,
    polling_interval_seconds: f64,
    extra: Map<String, Value>,
    headers: crate::model::exchange::headers::HeaderList,
    http2: bool,
    wait_for_model_timeout: f64,
    wait_for_model_interval: f64,
    wait_for_model_mode: WaitForModelMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    readiness_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    api_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    auth_type: Option<EndpointAuthType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    aws_region: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    aws_profile: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    aws_service: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sagemaker: Option<crate::model::exchange::endpoint::SageMakerRouting>,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_header: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    request_content_type: Option<ModelRequestContentType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    template: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_field: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reset_kv_cache: Option<ModelResetKvCacheConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    server_profiler: Option<ModelServerProfilerConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    proxy: Option<String>,
    proxy_from_env: bool,
}

impl From<&Endpoint> for EndpointFactoryInput {
    fn from(endpoint: &Endpoint) -> Self {
        Self {
            urls: endpoint.urls.clone(),
            endpoint_type: endpoint.endpoint_type.clone(),
            streaming: endpoint.streaming,
            allow_empty_content: endpoint.allow_empty_content,
            use_legacy_max_tokens: endpoint.use_legacy_max_tokens,
            use_server_token_count: endpoint.use_server_token_count,
            per_chunk_usage: endpoint.per_chunk_usage,
            timeout_seconds: endpoint.timeout_seconds,
            read_idle_timeout: endpoint.read_idle_timeout,
            connection_reuse: endpoint.connection_reuse,
            ssl_verify: endpoint.ssl_verify,
            ssl_ca_bundle_path: endpoint.ssl_ca_bundle_path.clone(),
            ssl_client_cert_path: endpoint.ssl_client_cert_path.clone(),
            ssl_client_key_path: endpoint.ssl_client_key_path.clone(),
            uds_path: endpoint.uds_path.clone(),
            connection_limit: endpoint.connection_limit,
            keepalive_timeout: endpoint.keepalive_timeout,
            http_environment_defaults: endpoint.http_environment_defaults,
            max_connect_retries: endpoint.max_connect_retries,
            connect_retry_backoff_seconds: endpoint.connect_retry_backoff_seconds,
            max_response_body_bytes: endpoint.max_response_body_bytes,
            download_video_content: endpoint.download_video_content,
            polling_interval_seconds: endpoint.polling_interval_seconds,
            extra: endpoint.extra.clone(),
            headers: endpoint.headers.clone(),
            http2: endpoint.http2,
            wait_for_model_timeout: endpoint.wait_for_model_timeout,
            wait_for_model_interval: endpoint.wait_for_model_interval,
            wait_for_model_mode: endpoint.wait_for_model_mode,
            readiness_path: endpoint.readiness_path.clone(),
            path: endpoint.path.clone(),
            api_key: endpoint.api_key.clone(),
            auth_type: endpoint.auth_type,
            aws_region: endpoint.aws_region.clone(),
            aws_profile: endpoint.aws_profile.clone(),
            aws_service: endpoint.aws_service.clone(),
            sagemaker: endpoint.sagemaker.clone(),
            session_header: endpoint.session_header.clone(),
            request_content_type: endpoint.request_content_type,
            template: endpoint.template.clone(),
            response_field: endpoint.response_field.clone(),
            reset_kv_cache: endpoint.reset_kv_cache.clone(),
            server_profiler: endpoint.server_profiler.clone(),
            proxy: endpoint.proxy.clone(),
            proxy_from_env: endpoint.proxy_from_env,
        }
    }
}

fn endpoint_factory_input(endpoint: &Endpoint) -> Result<Value> {
    serde_json::to_value(EndpointFactoryInput::from(endpoint))
        .map_err(|error| anyhow!("run.cfg.endpoint: {error}"))
}

/// Project typed endpoint configuration onto the narrow endpoint factory input.
fn endpoint_profiles_for_run(run: &BenchmarkRun) -> Result<EndpointProfilesSpecV2> {
    let endpoint = run
        .cfg
        .endpoint
        .as_ref()
        .ok_or_else(|| anyhow!("run.cfg.endpoint must be an object"))?;
    endpoint_profiles(
        endpoint_factory_input(endpoint)?,
        run.cfg.endpoint_profiles.clone().into_iter().collect(),
    )
}

fn endpoint_profiles(
    default: Value,
    additional: BTreeMap<String, Value>,
) -> Result<EndpointProfilesSpecV2> {
    let mut profiles = Vec::with_capacity(additional.len() + 1);
    profiles.push(raw_value(endpoint_profile("default", default)?)?);
    for (id, config) in additional {
        profiles.push(raw_value(endpoint_profile(&id, config)?)?);
    }
    Ok(EndpointProfilesSpecV2 { profiles })
}

fn endpoint_profile(id: &str, value: Value) -> Result<Value> {
    let mut profile = value
        .as_object()
        .cloned()
        .ok_or_else(|| anyhow!("run.cfg.endpoint must be an object"))?;
    profile.insert("id".to_owned(), Value::String(id.to_owned()));
    if let Some(timeout) = profile.remove("timeout") {
        profile.insert("timeout_seconds".to_owned(), timeout);
    }
    profile.remove("url_strategy");
    Ok(Value::Object(profile))
}

fn raw_value(value: Value) -> Result<Box<RawValue>> {
    RawValue::from_string(serde_json::to_string(&value)?).map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport_sdk::socket::SocketConfig;

    #[test]
    fn metadata_decoder_shares_the_strict_buffered_view_and_refusals() {
        #[derive(Debug, Deserialize, PartialEq)]
        #[serde(deny_unknown_fields)]
        struct Component {
            count: u32,
        }

        let authored =
            RawValue::from_string(r#"{"count":1,"count":2}"#.to_owned()).expect("valid JSON");
        let (decoded, count): (Component, Option<u64>) =
            strict_decode_with_metadata(&authored, "component", |value| {
                value.get("count").and_then(Value::as_u64)
            })
            .expect("buffered last-wins decode");
        assert_eq!(decoded, Component { count: 2 });
        assert_eq!(count, Some(2));
        assert_eq!(
            strict_decode::<Component>(&authored, "component").unwrap(),
            decoded
        );

        for text in [r#"{"count":"bad"}"#, r#"{"count":1,"extra":true}"#] {
            let authored = RawValue::from_string(text.to_owned()).expect("valid JSON");
            let ordinary = strict_decode::<Component>(&authored, "component").unwrap_err();
            let inspected =
                strict_decode_with_metadata::<Component, _>(&authored, "component", |_| ())
                    .unwrap_err();
            assert_eq!(ordinary.to_string(), inspected.to_string());
        }
    }

    fn endpoint_run(overrides: Value) -> BenchmarkRun {
        endpoint_run_with_transport(overrides, serde_json::json!({"type": "http"}))
    }

    fn endpoint_run_with_transport(overrides: Value, transport: Value) -> BenchmarkRun {
        let mut endpoint = serde_json::json!({
            "type": "chat", "urls": ["https://example.test"], "url_strategy": "round_robin",
            "streaming": true, "per_chunk_usage": false, "polling_interval_seconds": 0.1,
            "proxy_from_env": false,
            "use_legacy_max_tokens": false, "use_server_token_count": false,
            "timeout_seconds": 21600.0, "connection_reuse": "pooled", "ssl_verify": true,
            "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "extra": {}, "headers": {}, "http2": false,
            "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
            "wait_for_model_mode": "inference"
        });
        endpoint.as_object_mut().expect("endpoint object").extend(
            overrides
                .as_object()
                .expect("endpoint overrides object")
                .clone(),
        );
        serde_json::from_value(serde_json::json!({
            "benchmark_id": "http-policy", "artifact_dir": "/tmp/http-policy",
            "cli_command": null, "label": "http-policy", "random_seed": null,
            "planned_replay_traces": [], "sweep_id": null, "trial": 0,
            "variation": null, "variables": {},
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
                "endpoint": endpoint, "transport": transport,
                "datasets": [{"type": "synthetic", "entries": 1,
                    "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {"mean": 1.0, "stddev": 0.0}},
                    "sampling": "sequential", "turn_delay_ratio": 1.0}],
                "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1,
                    "exclude_from_results": false, "seamless": false, "requests": 1}]
            }
        }))
        .expect("typed endpoint run")
    }

    /// The same fixture with an authored `cfg.server_metrics` policy. Direct
    /// protocol-v2 runs can enable the scrape even under a non-dialing transport.
    fn endpoint_run_with_server_metrics(
        overrides: Value,
        transport: Value,
        enabled: bool,
    ) -> BenchmarkRun {
        let mut run = endpoint_run_with_transport(overrides, transport);
        run.cfg.server_metrics = Some(crate::config::model::telemetry::ServerMetricsConfig {
            enabled,
            ..Default::default()
        });
        run
    }

    #[test]
    fn scenario_selects_the_system_prompt_list_separator() {
        for (scenario, expected) in [
            (None, SystemPromptListSeparator::JoinSeparator),
            (Some("agentx"), SystemPromptListSeparator::JoinSeparator),
            (Some(AGENTPERF_V2_SCENARIO), SystemPromptListSeparator::None),
        ] {
            let mut run = endpoint_run(serde_json::json!({}));
            run.cfg.scenario = scenario.map(str::to_owned);
            let profiles =
                validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap()).unwrap();
            assert_eq!(
                profiles[0].config.system_prompt_list_separator, expected,
                "{scenario:?}"
            );
        }
    }

    #[test]
    fn endpoint_profile_retains_one_fully_validated_http_client_policy() {
        let run = endpoint_run(serde_json::json!({
            "timeout_seconds": 0.5, "http2": true, "ssl_verify": false,
            "connection_limit": 7, "max_response_body_bytes": 4096,
            "keepalive_timeout": 0.25
        }));
        let profiles =
            validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap()).unwrap();
        let client = &profiles[0].client;
        assert_eq!(client.http_version, HttpVersion::Http2PriorKnowledge);
        assert!(!client.ssl_verify);
        assert_eq!(client.max_connections_per_origin, 7);
        assert_eq!(client.max_response_body_bytes, Some(4096));
        assert_eq!(client.keepalive_ns, Some(250_000_000));
        assert_eq!(client.total_timeout_ns, Some(500_000_000));
    }

    #[test]
    fn trust_priming_follows_validated_target_schemes_and_video_downloads() {
        for (transport, url, download_video_content, expected) in [
            ("http", "https://example.test", false, true),
            // Redirects and server-chosen video content URLs can reach HTTPS.
            ("http", "http://example.test", false, true),
            ("http", "http://example.test", true, true),
            ("grpc", "grpcs://example.test", false, true),
            ("grpc", "grpc://example.test", false, false),
            ("websocket", "wss://example.test", false, true),
            ("websocket", "ws://example.test", false, false),
        ] {
            let run = endpoint_run_with_transport(
                serde_json::json!({
                    "urls": [url],
                    "download_video_content": download_video_content
                }),
                serde_json::json!({"type": transport}),
            );
            let profiles =
                validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap())
                    .expect("validate the endpoint target");
            assert_eq!(
                profiles[0].client.needs_trust_priming, expected,
                "{url} download_video_content={download_video_content}"
            );
        }
        assert!(ClientConfig::default().needs_trust_priming);
    }

    #[test]
    fn explicit_endpoint_pool_values_win_over_environment_defaults() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::explicit_endpoint_pool_values_win_over_environment_defaults"
            ),
            &[
                ("AIPERF_HTTP_CONNECTION_LIMIT", Some("9")),
                ("AIPERF_HTTP_KEEPALIVE_TIMEOUT", Some("0")),
            ],
        ) {
            return;
        }
        let run = endpoint_run(serde_json::json!({
            "connection_limit": 7,
            "keepalive_timeout": 0.25
        }));
        let profiles =
            validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap()).unwrap();
        assert_eq!(profiles[0].client.max_connections_per_origin, 7);
        assert_eq!(profiles[0].client.keepalive_ns, Some(250_000_000));
    }

    #[test]
    fn canonical_unauthored_pool_values_inherit_environment_defaults() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::canonical_unauthored_pool_values_inherit_environment_defaults"
            ),
            &[
                ("AIPERF_HTTP_CONNECTION_LIMIT", Some("9")),
                ("AIPERF_HTTP_KEEPALIVE_TIMEOUT", Some("0")),
                ("AIPERF_HTTP_FORCE_CLOSE", Some("true")),
            ],
        ) {
            return;
        }
        let run = endpoint_run(serde_json::json!({
            "http_environment_defaults": {
                "connection_limit": true,
                "keepalive_timeout": true,
                "http2": true
            }
        }));
        let profiles =
            validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap()).unwrap();
        assert_eq!(profiles[0].client.max_connections_per_origin, 9);
        assert_eq!(profiles[0].client.keepalive_ns, None);
        assert!(profiles[0].client.force_close);
        assert_eq!(profiles[0].client.http_version, HttpVersion::Http1Only);

        let unauthored_http2 = endpoint_run(serde_json::json!({
            "http2": true,
            "http_environment_defaults": {
                "connection_limit": true,
                "keepalive_timeout": true,
                "http2": true
            }
        }));
        let profiles =
            validate_endpoint_profiles_v2(&unauthored_http2, &EndpointRegistry::builtin().unwrap())
                .expect("unauthored HTTP/2 may inherit force-close's HTTP/1 selection");
        assert_eq!(profiles[0].client.http_version, HttpVersion::Http1Only);
    }

    #[test]
    fn additional_profiles_apply_their_own_inheritance_provenance() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::additional_profiles_apply_their_own_inheritance_provenance"
            ),
            &[
                ("AIPERF_HTTP_CONNECTION_LIMIT", Some("9")),
                ("AIPERF_HTTP_KEEPALIVE_TIMEOUT", Some("0")),
            ],
        ) {
            return;
        }
        let mut run = endpoint_run(serde_json::json!({}));
        run.cfg.endpoint_profiles.insert(
            "a_inherits".to_owned(),
            serde_json::json!({
                "type": "chat",
                "urls": ["https://inherit.example.test"],
                "http_environment_defaults": {
                    "connection_limit": true,
                    "keepalive_timeout": true,
                    "http2": true
                }
            }),
        );
        run.cfg.endpoint_profiles.insert(
            "z_explicit".to_owned(),
            serde_json::json!({
                "type": "chat",
                "urls": ["https://explicit.example.test"],
                "connection_limit": 7,
                "keepalive_timeout": 0.25
            }),
        );
        let profiles =
            validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap()).unwrap();
        assert_eq!(profiles[1].client.max_connections_per_origin, 9);
        assert_eq!(profiles[1].client.keepalive_ns, None);
        assert_eq!(profiles[2].client.max_connections_per_origin, 7);
        assert_eq!(profiles[2].client.keepalive_ns, Some(250_000_000));
    }

    #[test]
    fn explicit_http2_and_environment_force_close_are_rejected() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::explicit_http2_and_environment_force_close_are_rejected"
            ),
            &[("AIPERF_HTTP_FORCE_CLOSE", Some("true"))],
        ) {
            return;
        }
        let run = endpoint_run(serde_json::json!({"http2": true}));
        let error = validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap())
            .expect_err("explicit HTTP/2 plus force-close must fail");
        assert!(
            error.to_string().contains("AIPERF_HTTP_FORCE_CLOSE"),
            "{error:#}"
        );
    }

    #[test]
    fn non_http_transports_ignore_oracle_http_environment_defaults() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::non_http_transports_ignore_oracle_http_environment_defaults"
            ),
            &[
                ("AIPERF_HTTP_CONNECTION_LIMIT", Some("9")),
                ("AIPERF_HTTP_KEEPALIVE_TIMEOUT", Some("0")),
                ("AIPERF_HTTP_SO_SNDBUF", Some("4096")),
            ],
        ) {
            return;
        }
        for (transport, url) in [
            ("grpc", "grpc://example.test"),
            ("websocket", "ws://example.test"),
        ] {
            let run = endpoint_run_with_transport(
                serde_json::json!({
                    "urls": [url],
                    "http_environment_defaults": {
                        "connection_limit": true,
                        "keepalive_timeout": true,
                        "http2": true
                    }
                }),
                serde_json::json!({"type": transport}),
            );
            let profiles =
                validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap())
                    .unwrap_or_else(|_| panic!("{transport} keeps native defaults"));
            let client = &profiles[0].client;
            assert_eq!(client.max_connections_per_origin, 2500, "{transport}");
            assert_eq!(client.keepalive_ns, Some(300_000_000_000), "{transport}");
            assert_eq!(client.socket, SocketConfig::default(), "{transport}");
        }
    }

    #[test]
    fn endpoint_profile_read_idle_is_opt_in_and_zero_disables() {
        // The default profile has no read-idle bound, matching the oracle,
        // while the six-hour total deadline is unchanged.
        let run = endpoint_run(serde_json::json!({}));
        let profiles =
            validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap()).unwrap();
        let client = &profiles[0].client;
        assert_eq!(client.read_idle_timeout_ns, None);
        assert_eq!(client.head_idle_timeout_ns, None);
        assert_eq!(client.total_timeout_ns, Some(21_600_000_000_000));

        // An authored value replaces it, and `0` disables it.
        let run = endpoint_run(serde_json::json!({"read_idle_timeout": 2.5}));
        let profiles =
            validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap()).unwrap();
        assert_eq!(profiles[0].client.read_idle_timeout_ns, Some(2_500_000_000));
        assert_eq!(profiles[0].client.head_idle_timeout_ns, Some(2_500_000_000));

        let run = endpoint_run(serde_json::json!({"read_idle_timeout": 0.0}));
        let profiles =
            validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap()).unwrap();
        assert_eq!(profiles[0].client.read_idle_timeout_ns, None);
        assert_eq!(profiles[0].client.head_idle_timeout_ns, None);
        assert_eq!(
            profiles[0].client.total_timeout_ns,
            Some(21_600_000_000_000)
        );
    }

    #[test]
    fn streaming_normalization_leaves_unresolved_endpoints_to_the_registry_validator() {
        let registry = EndpointRegistry::builtin().unwrap();
        let mut run = endpoint_run(serde_json::json!({"type": "chta", "streaming": true}));
        run.cfg.endpoint_profiles.insert(
            "typo".to_owned(),
            serde_json::json!({"type": "embedingss", "streaming": true}),
        );
        run.cfg.endpoint_profiles.insert(
            "untyped".to_owned(),
            serde_json::json!({"type": 7, "streaming": true}),
        );
        run.cfg.endpoint_profiles.insert(
            "fallback".to_owned(),
            serde_json::json!({"type": "embeddings", "streaming": true}),
        );

        normalize_streaming(&mut run, &registry);

        assert!(
            run.cfg.endpoint.as_ref().expect("endpoint").streaming,
            "an unknown top-level endpoint type keeps its authored streaming for the registry diagnostic"
        );
        assert_eq!(run.cfg.endpoint_profiles["typo"]["streaming"], true);
        assert_eq!(run.cfg.endpoint_profiles["untyped"]["streaming"], true);
        assert_eq!(
            run.cfg.endpoint_profiles["fallback"]["streaming"], false,
            "a resolved non-streaming profile in the same run still takes the fallback"
        );
    }

    #[test]
    fn typed_and_raw_streaming_fallback_share_one_warning_scope() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::typed_and_raw_streaming_fallback_share_one_warning_scope"
            ),
            &[],
        ) {
            return;
        }
        let registry = EndpointRegistry::builtin().unwrap();
        for (endpoint_id, typed_first) in [("embeddings", true), ("chat_embeddings", false)] {
            let mut run = endpoint_run(serde_json::json!({
                "type": endpoint_id,
                "streaming": true,
            }));
            let (_, output) = aiperf_test_support::tracing_capture::capture_logs_at_level(
                tracing::Level::WARN,
                || {
                    if typed_first {
                        normalize_streaming(&mut run, &registry);
                    }
                    let prepared = registry
                        .prepare(
                            &EndpointId::new(endpoint_id).unwrap(),
                            RawEndpointConfig {
                                streaming: true,
                                ..RawEndpointConfig::default()
                            },
                        )
                        .unwrap();
                    assert!(!prepared.config().streaming());
                    normalize_streaming(&mut run, &registry);
                },
            );
            assert!(!run.cfg.endpoint.as_ref().unwrap().streaming);
            assert_eq!(
                output
                    .matches("Streaming is not supported for endpoint type")
                    .count()
                    + output.matches("does not support streaming").count(),
                1,
                "typed_first={typed_first}: {output}"
            );
            assert!(output.contains(endpoint_id), "{output}");
        }
    }

    #[test]
    fn unsupported_streaming_fallback_clears_the_head_idle_deadline() {
        let run = endpoint_run(serde_json::json!({
            "type": "embeddings", "streaming": true, "read_idle_timeout": 2.5
        }));
        let profiles =
            validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap()).unwrap();
        assert!(!profiles[0].config.streaming);
        assert_eq!(profiles[0].client.read_idle_timeout_ns, Some(2_500_000_000));
        assert_eq!(
            profiles[0].client.head_idle_timeout_ns, None,
            "a non-streaming fallback keeps the total-only head budget"
        );
    }

    #[test]
    fn non_streaming_generation_keeps_the_total_only_head_budget() {
        for (bound, body_idle) in [
            (0.0, None),
            (2.5, Some(2_500_000_000)),
            (300.0, Some(300_000_000_000)),
        ] {
            let run = endpoint_run(serde_json::json!({
                "streaming": false, "read_idle_timeout": bound
            }));
            let profiles =
                validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap()).unwrap();
            let client = &profiles[0].client;
            assert_eq!(client.head_idle_timeout_ns, None);
            assert_eq!(client.total_timeout_ns, Some(21_600_000_000_000));
            assert_eq!(client.read_idle_timeout_ns, body_idle);
        }
    }

    /// The documented connect-retry policy must be reachable from the default
    /// endpoint — the only endpoint a normal `aiperf profile` run uses. The
    /// typed `Endpoint` must surface both fields, so a default endpoint
    /// resolves the authored `max_connect_retries` rather than `0`.
    #[test]
    fn default_endpoint_surfaces_connect_retry_policy() {
        let run = endpoint_run(serde_json::json!({
            "max_connect_retries": 3, "connect_retry_backoff_seconds": 0.25
        }));
        let profiles =
            validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap()).unwrap();
        assert_eq!(profiles[0].client.max_connect_retries, 3);
        assert_eq!(profiles[0].client.connect_retry_backoff_ns, 250_000_000);
    }

    #[cfg(unix)]
    #[test]
    fn endpoint_profile_preserves_http2_prior_knowledge_for_uds_path() {
        for (http2, expected) in [
            (None, HttpVersion::Http1Only),
            (Some(false), HttpVersion::Http1Only),
            (Some(true), HttpVersion::Http2PriorKnowledge),
        ] {
            let mut overrides =
                serde_json::json!({"urls": ["http://localhost"], "uds_path": "/tmp/aiperf.sock"});
            if let Some(http2) = http2 {
                overrides["http2"] = Value::Bool(http2);
            }
            let profiles = validate_endpoint_profiles_v2(
                &endpoint_run(overrides),
                &EndpointRegistry::builtin().unwrap(),
            )
            .unwrap();
            assert_eq!(profiles[0].client.http_version, expected);
        }
    }

    /// A Unix-domain socket bypasses the TCP/TLS/proxy dial path entirely, so
    /// every authored policy it would silently drop is refused fail-closed
    /// rather than ignored.
    #[cfg(unix)]
    #[test]
    fn uds_path_refuses_dropped_tls_scheme_and_proxy() {
        for (overrides, expected) in [
            (
                serde_json::json!({
                    "urls": ["https://example.test"], "uds_path": "/tmp/aiperf.sock"
                }),
                "an authored https:// endpoint URL could not take effect",
            ),
            (
                serde_json::json!({
                    "urls": ["http://localhost"], "uds_path": "/tmp/aiperf.sock",
                    "proxy": "http://proxy.invalid:8080"
                }),
                "proxy could not take effect",
            ),
        ] {
            let error = validate_endpoint_profiles_v2(
                &endpoint_run(overrides),
                &EndpointRegistry::builtin().unwrap(),
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "{error}");
        }
    }

    /// The connector speaks a cleartext HTTP `CONNECT` tunnel only. An authored
    /// `https://` proxy must be refused with a reason that names the scheme
    /// rather than dialled as if it were `http://` — a silent TLS-to-cleartext
    /// downgrade of the operator's authored intent.
    ///
    /// The refusal names the scheme and nothing else: the proxy host, port,
    /// userinfo, path and query must not reach the diagnostic.
    #[test]
    fn authored_https_proxy_is_refused_instead_of_downgraded() {
        let error = validate_endpoint_profiles_v2(
            &endpoint_run(serde_json::json!({
                "urls": ["http://example.test"],
                "proxy": "https://user:s3cret@proxy.example:3128/tunnel?token=abc"
            })),
            &EndpointRegistry::builtin().unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("unsupported proxy scheme"), "{error}");
        assert!(error.contains("https"), "{error}");
        for leaked in [
            "s3cret",
            "user",
            "proxy.example",
            "3128",
            "/tunnel",
            "token",
            "abc",
        ] {
            assert!(!error.contains(leaked), "leaked {leaked:?}: {error}");
        }
    }

    /// An ambient proxy that applies to a *later* authored origin but cannot be
    /// honoured must refuse the profile.
    ///
    /// Every candidate origin is resolved through the fallible resolver. An
    /// infallible per-origin check collapses "a proxy applies but cannot be
    /// spoken" into `None`, so a loopback-first (or `NO_PROXY`-first) profile
    /// compares `None == None` and admits the foreign origin under a direct
    /// policy while the operator's proxy — and any egress inspection it
    /// represents — is silently bypassed.
    ///
    /// `from_env_for` reads the process environment, so this runs in a fresh
    /// child with every uppercase and lowercase proxy variable controlled.
    #[test]
    fn ambient_unsupported_proxy_on_a_later_origin_is_refused() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::ambient_unsupported_proxy_on_a_later_origin_is_refused"
            ),
            // Every removal must precede every set: Windows environment names
            // are case-insensitive, so removing `http_proxy`/`no_proxy` after
            // setting `HTTP_PROXY`/`NO_PROXY` would delete the value this test
            // depends on.
            &[
                ("http_proxy", None),
                ("HTTPS_PROXY", None),
                ("https_proxy", None),
                ("ALL_PROXY", None),
                ("all_proxy", None),
                ("no_proxy", None),
                ("NO_PROXY", Some("localhost,excluded.example")),
                ("HTTP_PROXY", Some("https://proxy.example:3128")),
            ],
        ) {
            return;
        }

        for (name, urls) in [
            // Loopback first: the first origin resolves direct, the second is
            // the one the unsupported ambient proxy applies to.
            (
                "loopback-first",
                serde_json::json!(["http://localhost:8123", "http://external.example:8123"]),
            ),
            // `NO_PROXY`-first: same shape, excluded by name rather than by the
            // loopback rule.
            (
                "no-proxy-first",
                serde_json::json!([
                    "http://excluded.example:8123",
                    "http://external.example:8123"
                ]),
            ),
        ] {
            let error = validate_endpoint_profiles_v2(
                &endpoint_run(serde_json::json!({
                    "urls": urls, "proxy_from_env": true
                })),
                &EndpointRegistry::builtin().unwrap(),
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("unsupported proxy scheme"),
                "{name}: an unhonourable ambient proxy must be refused, not bypassed: {error}"
            );
            for leaked in ["proxy.example", "3128", "external.example", "localhost"] {
                assert!(
                    !error.contains(leaked),
                    "{name}: leaked {leaked:?}: {error}"
                );
            }
        }
    }

    /// The gRPC transport's TLS scheme is `grpcs`, not `https`, so its UDS
    /// refusal keys on that scheme.
    #[cfg(unix)]
    #[test]
    fn uds_path_refuses_grpcs_scheme() {
        let error = validate_endpoint_profiles_v2(
            &endpoint_run_with_transport(
                serde_json::json!({
                    "urls": ["grpcs://example.test"], "uds_path": "/tmp/aiperf.sock"
                }),
                serde_json::json!({"type": "grpc"}),
            ),
            &EndpointRegistry::builtin().unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("an authored grpcs:// endpoint URL could not take effect"),
            "{error}"
        );
    }

    /// The `dry_run` transport never dials the benchmark endpoint either, but
    /// the server-metrics sidecar is transport-independent: with the default
    /// enabled policy and authored endpoint urls it still dials the
    /// endpoint-derived scrape target over the endpoint's `uds_path`, so the
    /// no-dial exemption must not apply and the authored scheme is refused
    /// rather than silently downgraded to cleartext over the socket.
    #[cfg(unix)]
    #[test]
    fn uds_path_refusals_apply_when_only_the_server_metrics_scrape_dials() {
        for (overrides, expected) in [
            (
                serde_json::json!({
                    "urls": ["https://example.test"], "uds_path": "/tmp/aiperf.sock"
                }),
                "an authored https:// endpoint URL could not take effect",
            ),
            (
                serde_json::json!({
                    "urls": ["http://localhost"], "uds_path": "/tmp/aiperf.sock",
                    "proxy": "http://proxy.invalid:8080"
                }),
                "proxy could not take effect",
            ),
        ] {
            let error = validate_endpoint_profiles_v2(
                &endpoint_run_with_server_metrics(
                    overrides,
                    serde_json::json!({"type": "dry_run"}),
                    true,
                ),
                &EndpointRegistry::builtin().unwrap(),
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "{error}");
        }
    }

    /// The same scrape dial keeps the TLS-material refusal, which the
    /// applicability block would otherwise skip for the non-dialing transport.
    #[cfg(unix)]
    #[test]
    fn uds_path_refuses_authored_tls_material_when_only_the_scrape_dials() {
        let error = validate_endpoint_profiles_v2(
            &endpoint_run_with_server_metrics(
                serde_json::json!({
                    "urls": ["https://example.test"], "uds_path": "/tmp/aiperf.sock",
                    "ssl_ca_bundle_path": "/nonexistent/ca.pem"
                }),
                serde_json::json!({"type": "dry_run"}),
                true,
            ),
            &EndpointRegistry::builtin().unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("uds_path dials a Unix socket"), "{error}");
    }

    /// The non-Unix refusal is likewise keyed on the scrape dialing, not on
    /// the request executor.
    #[cfg(not(unix))]
    #[test]
    fn uds_path_refuses_non_unix_platform_when_only_the_scrape_dials() {
        let error = validate_endpoint_profiles_v2(
            &endpoint_run_with_server_metrics(
                serde_json::json!({
                    "urls": ["http://localhost"], "uds_path": "/tmp/aiperf.sock"
                }),
                serde_json::json!({"type": "dry_run"}),
                true,
            ),
            &EndpointRegistry::builtin().unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("uds_path requires a Unix platform"),
            "{error}"
        );
    }

    /// The server-metrics scrape is not the only endpoint-dialing sidecar. The
    /// endpoint-control profiler hook dials the default endpoint profile's
    /// client — `uds_path` included — whenever the endpoint authors
    /// `server_profiler`, and it is attached unconditionally on the
    /// single-process path, so disabling the scrape does not make a UDS path
    /// inert.
    #[cfg(unix)]
    #[test]
    fn uds_path_refusals_apply_when_only_the_server_profiler_hook_dials() {
        for (overrides, expected) in [
            (
                serde_json::json!({
                    "urls": ["https://example.test"], "uds_path": "/tmp/aiperf.sock",
                    "server_profiler": {
                        "start_path": "/start_profile", "stop_path": "/stop_profile"
                    }
                }),
                "an authored https:// endpoint URL could not take effect",
            ),
            (
                serde_json::json!({
                    "urls": ["https://example.test"], "uds_path": "/tmp/aiperf.sock",
                    "ssl_ca_bundle_path": "/nonexistent/ca.pem",
                    "server_profiler": {
                        "start_path": "/start_profile", "stop_path": "/stop_profile"
                    }
                }),
                "uds_path dials a Unix socket",
            ),
            (
                serde_json::json!({
                    "urls": ["http://localhost"], "uds_path": "/tmp/aiperf.sock",
                    "server_profiler": {"urls": ["http://worker:9090"]}
                }),
                "uds_path cannot represent separate server_profiler.urls origins",
            ),
        ] {
            let error = validate_endpoint_profiles_v2(
                &endpoint_run_with_server_metrics(
                    overrides,
                    serde_json::json!({"type": "dry_run"}),
                    false,
                ),
                &EndpointRegistry::builtin().unwrap(),
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "{error}");
        }
    }

    /// `reset_kv_cache` is the second endpoint-control hook, and a
    /// single-process run drives it too (`cli/execute_mode.rs`
    /// `run_single_process_reset_kv_cache`), so it counts as a dialing sidecar
    /// exactly like `server_profiler` does.
    #[cfg(unix)]
    #[test]
    fn uds_path_refusals_apply_when_only_the_reset_kv_cache_hook_dials() {
        for (overrides, expected) in [
            (
                serde_json::json!({
                    "urls": ["https://example.test"], "uds_path": "/tmp/aiperf.sock",
                    "reset_kv_cache": {"path": "/reset_prefix_cache"}
                }),
                "an authored https:// endpoint URL could not take effect",
            ),
            (
                serde_json::json!({
                    "urls": ["http://localhost"], "uds_path": "/tmp/aiperf.sock",
                    "proxy": "http://proxy.invalid:8080",
                    "reset_kv_cache": {"path": "/reset_prefix_cache"}
                }),
                "proxy could not take effect",
            ),
        ] {
            let error = validate_endpoint_profiles_v2(
                &endpoint_run_with_server_metrics(
                    overrides,
                    serde_json::json!({"type": "dry_run"}),
                    false,
                ),
                &EndpointRegistry::builtin().unwrap(),
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "{error}");
        }
    }

    /// The negative: with the scrape disabled and no endpoint-control hook,
    /// nothing in the run dials, so a UDS path under a non-dialing transport is
    /// inert and must stay accepted.
    #[test]
    fn uds_path_is_not_refused_when_no_sidecar_dials() {
        for overrides in [
            serde_json::json!({
                "urls": ["https://example.test"], "uds_path": "/tmp/aiperf.sock"
            }),
            serde_json::json!({
                "urls": ["http://localhost"], "uds_path": "/tmp/aiperf.sock",
                "proxy": "http://proxy.invalid:8080"
            }),
        ] {
            let profiles = validate_endpoint_profiles_v2(
                &endpoint_run_with_server_metrics(
                    overrides,
                    serde_json::json!({"type": "dry_run"}),
                    false,
                ),
                &EndpointRegistry::builtin().unwrap(),
            )
            .unwrap();
            assert_eq!(
                profiles[0].client.uds_path.as_deref(),
                Some("/tmp/aiperf.sock")
            );
        }
    }

    /// A plain cleartext endpoint over UDS stays valid on Unix.
    #[cfg(unix)]
    #[test]
    fn uds_path_accepts_cleartext_http_on_unix() {
        let profiles = validate_endpoint_profiles_v2(
            &endpoint_run(serde_json::json!({
                "urls": ["http://localhost"], "uds_path": "/tmp/aiperf.sock"
            })),
            &EndpointRegistry::builtin().unwrap(),
        )
        .unwrap();
        assert_eq!(
            profiles[0].client.uds_path.as_deref(),
            Some("/tmp/aiperf.sock")
        );
    }

    /// The `#[cfg(unix)]` dial gate means the socket is never dialed on other
    /// targets, so a UDS path is refused rather than silently ignored.
    #[cfg(not(unix))]
    #[test]
    fn uds_path_refuses_non_unix_platform() {
        let error = validate_endpoint_profiles_v2(
            &endpoint_run(serde_json::json!({
                "urls": ["http://localhost"], "uds_path": "/tmp/aiperf.sock"
            })),
            &EndpointRegistry::builtin().unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("uds_path requires a Unix platform"),
            "{error}"
        );
    }

    #[test]
    fn endpoint_profile_rejects_invalid_client_caps_and_control_paths() {
        for (overrides, expected) in [
            (
                serde_json::json!({"connection_limit": 0}),
                "connection_limit must be positive",
            ),
            (
                serde_json::json!({"max_response_body_bytes": 0}),
                "max_response_body_bytes must be positive",
            ),
            (
                serde_json::json!({"reset_kv_cache": {"path": "http://bad.example/reset_prefix_cache"}}),
                "relative",
            ),
        ] {
            let error = validate_endpoint_profiles_v2(
                &endpoint_run(overrides),
                &EndpointRegistry::builtin().unwrap(),
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "{error}");
        }
    }

    #[test]
    fn dry_run_endpoint_profile_may_carry_no_urls() {
        let profiles = validate_endpoint_profiles_v2(
            &endpoint_run_with_transport(
                serde_json::json!({"urls": []}),
                serde_json::json!({"type": "dry_run"}),
            ),
            &EndpointRegistry::builtin().unwrap(),
        )
        .unwrap();
        assert!(profiles[0].config.urls.is_empty());

        let error = validate_endpoint_profiles_v2(
            &endpoint_run(serde_json::json!({"urls": []})),
            &EndpointRegistry::builtin().unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("urls cannot be empty"), "{error}");
    }

    /// Rejection helper for the authored-TLS matrix: the applicability
    /// rejections fire before any file read, so the paths deliberately point
    /// at files that do not exist.
    fn authored_tls_error(run: BenchmarkRun) -> String {
        validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap())
            .expect_err("authored TLS material combination must be rejected")
            .to_string()
    }

    #[test]
    fn authored_tls_material_contradicts_disabled_verification() {
        let error = authored_tls_error(endpoint_run(serde_json::json!({
            "ssl_verify": false, "ssl_ca_bundle_path": "/nonexistent/ca.pem"
        })));
        assert!(
            error.contains("ssl_verify=false contradicts authored TLS material"),
            "{error}"
        );
    }

    #[test]
    fn authored_tls_material_rejects_unix_socket_dials() {
        let error = authored_tls_error(endpoint_run(serde_json::json!({
            "uds_path": "/tmp/aiperf.sock", "ssl_ca_bundle_path": "/nonexistent/ca.pem"
        })));
        assert!(error.contains("uds_path dials a Unix socket"), "{error}");
    }

    #[test]
    fn authored_tls_material_rejects_grpc_and_plugin_transports() {
        let grpc = endpoint_run_with_transport(
            serde_json::json!({"ssl_ca_bundle_path": "/nonexistent/ca.pem"}),
            serde_json::json!({"type": "grpc"}),
        );
        let error = authored_tls_error(grpc);
        assert!(
            error.contains("gRPC transport has no authored TLS material support"),
            "{error}"
        );

        let plugin = endpoint_run_with_transport(
            serde_json::json!({"ssl_ca_bundle_path": "/nonexistent/ca.pem"}),
            serde_json::json!({"type": "plugin", "id": "vendor/test-transport"}),
        );
        let error = authored_tls_error(plugin);
        assert!(
            error.contains("plugin transports consume endpoint policy opaquely"),
            "{error}"
        );
    }

    #[test]
    fn authored_tls_material_requires_a_tls_scheme_url() {
        let error = authored_tls_error(endpoint_run(serde_json::json!({
            "urls": ["http://example.test"], "ssl_ca_bundle_path": "/nonexistent/ca.pem"
        })));
        assert!(
            error.contains("requires at least one https:// endpoint URL"),
            "{error}"
        );

        let websocket_transport = serde_json::json!({
            "type": "websocket", "fallback": "disabled",
            "ping_interval_seconds": 5.0, "stream_idle_timeout_seconds": 30.0,
            "max_queued_commands": 16, "max_queued_bytes": 1048576,
            "max_frame_bytes": 65536, "max_message_bytes": 1048576,
            "max_response_bytes": 4194304
        });
        let cleartext_ws = endpoint_run_with_transport(
            serde_json::json!({
                "urls": ["ws://example.test"], "ssl_ca_bundle_path": "/nonexistent/ca.pem"
            }),
            websocket_transport.clone(),
        );
        let error = authored_tls_error(cleartext_ws);
        assert!(
            error.contains("requires at least one wss:// endpoint URL"),
            "{error}"
        );

        // A wss:// URL passes applicability; the failure moves on to the
        // material read (the path does not exist).
        let secure_ws = endpoint_run_with_transport(
            serde_json::json!({
                "urls": ["wss://example.test"], "ssl_ca_bundle_path": "/nonexistent/ca.pem"
            }),
            websocket_transport,
        );
        let error = authored_tls_error(secure_ws);
        assert!(error.contains("/nonexistent/ca.pem"), "{error}");
        assert!(!error.contains("wss://"), "{error}");
    }

    // `sglang_runtime_v1_generate` is registered only with `grpc-sglang`.
    #[cfg(feature = "grpc-sglang")]
    #[test]
    fn authored_tls_material_rejects_grpc_readiness_probes() {
        let run = endpoint_run(serde_json::json!({
            "type": "sglang_runtime_v1_generate",
            "extra": {"stream_output_mode": "incremental"},
            "wait_for_model_timeout": 5.0,
            "ssl_ca_bundle_path": "/nonexistent/ca.pem"
        }));
        let error = authored_tls_error(run);
        assert!(
            error.contains("gRPC readiness probes cannot honor authored TLS material"),
            "{error}"
        );
    }

    #[test]
    fn authored_mtls_material_requires_certificate_and_key_together() {
        for overrides in [
            serde_json::json!({"ssl_client_cert_path": "/nonexistent/cert.pem"}),
            serde_json::json!({"ssl_client_key_path": "/nonexistent/key.pem"}),
        ] {
            let error = authored_tls_error(endpoint_run(overrides));
            assert!(error.contains("must be authored together"), "{error}");
        }
    }

    #[test]
    fn authored_tls_material_resolves_for_non_dialing_runs_and_fails_closed() {
        // The analytic dry_run transport never dials the benchmark endpoint, so
        // the applicability rejections have nothing to reject; the material is
        // still resolved and validated fail-closed. The server-metrics policy is
        // enabled here to make `run_dials` true — a state the canonical surfaces
        // force off for `dry_run` (`profile.rs`, `canonical_plan.rs`), so this
        // exercises the wire-boundary validator rather than the CLI default —
        // and the applicability block must then pass because the endpoint urls
        // are `https`, with the material still read and validated.
        let missing = endpoint_run_with_server_metrics(
            serde_json::json!({"ssl_ca_bundle_path": "/nonexistent/ca.pem"}),
            serde_json::json!({"type": "dry_run"}),
            true,
        );
        let error = authored_tls_error(missing);
        assert!(error.contains("ssl_ca_bundle_path"), "{error}");
        assert!(error.contains("/nonexistent/ca.pem"), "{error}");

        // Invalid PEM contents are reported without leaking the material.
        let directory = tempfile::tempdir().expect("tls material directory");
        let bundle = directory.path().join("bundle.pem");
        std::fs::write(
            &bundle,
            "-----BEGIN CERTIFICATE-----\nsecret-test-garbage\n-----END CERTIFICATE-----\n",
        )
        .expect("write invalid pem");
        let invalid = endpoint_run_with_server_metrics(
            serde_json::json!({"ssl_ca_bundle_path": bundle.to_str().expect("utf8 path")}),
            serde_json::json!({"type": "dry_run"}),
            true,
        );
        let error = authored_tls_error(invalid);
        assert!(error.contains("invalid authored TLS material"), "{error}");
        assert!(!error.contains("secret-test-garbage"), "{error}");
    }
}

#[cfg(test)]
mod endpoint_factory_projection_tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    use crate::config::model::BenchmarkConfig;

    #[test]
    fn default_endpoint_profile_projects_only_factory_fields() {
        let endpoint: Endpoint = serde_json::from_value(serde_json::json!({
            "urls": ["http://127.0.0.1:8000"],
            "type": "chat",
            "url_strategy": "round_robin",
            "streaming": true,
            "use_legacy_max_tokens": false, "use_server_token_count": false,
            "per_chunk_usage": false, "timeout_seconds": 21600.0,
            "connection_reuse": "pooled", "ssl_verify": true,
            "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1,
            "http2": false,
            "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
            "wait_for_model_mode": "inference", "proxy_from_env": false,
            "uuid_and_strip": true,
            "extra": {"kept": true},
            "headers": {"x-test": "1"}
        }))
        .expect("endpoint");
        let run = BenchmarkRun {
            benchmark_id: "run-1".to_owned(),
            artifact_dir: PathBuf::from("/tmp/not-created"),
            cfg: BenchmarkConfig {
                endpoint: Some(endpoint),
                endpoint_profiles: Map::new(),
                ..BenchmarkConfig::default()
            },
            cli_command: None,
            label: String::new(),
            random_seed: None,
            planned_replay_traces: BTreeSet::new(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Map::new(),
        };

        let profiles = endpoint_profiles_for_run(&run).expect("endpoint profiles");
        let profile: Value =
            serde_json::from_str(profiles.profiles[0].get()).expect("profile JSON");

        assert_eq!(profile["id"], "default");
        assert_eq!(profile["type"], "chat");
        assert_eq!(profile["extra"]["kept"], true);
        assert_eq!(profile["headers"]["x-test"], "1");
        assert!(
            profile.get("url_strategy").is_none(),
            "canonical endpoint-selection policy leaked to endpoint factory: {profile}"
        );
        assert!(
            profile.get("uuid_and_strip").is_none(),
            "authoring-only dataset projection flag leaked to endpoint factory: {profile}"
        );
    }
}
