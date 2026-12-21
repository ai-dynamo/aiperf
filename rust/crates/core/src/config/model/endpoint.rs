// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed endpoint configuration.
//!
//! Endpoint dialects are registry-validated and extensible. Optional fields are
//! omitted when absent.

use crate::model::exchange::headers::HeaderList;

use crate::model::exchange::endpoint::EndpointAuthType;
use crate::model::exchange::endpoint::SageMakerRouting;
use crate::model::exchange::measure::ConnectionReuseStrategy;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::fmt;
use url::Url;

/// An extensible endpoint dialect id.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EndpointType(pub String);

/// Strategy for distributing requests across the endpoint URL list.
///
/// Native execution currently has one closed strategy: its endpoint table
/// advances through the configured URLs in stable round-robin order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UrlSelectionStrategy {
    /// Visit each URL in declaration order and wrap at the end.
    #[default]
    RoundRobin,
}

/// Readiness-probe mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitForModelMode {
    /// Probe the `/models` listing only.
    Models,
    /// Probe with a real inference request.
    Inference,
    /// Probe both.
    Both,
}

/// Request body content type in wire spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestContentType {
    /// `application/json`.
    ApplicationJson,
    /// `multipart/form-data`.
    MultipartFormData,
}

/// Endpoint-local reset-KV-cache hook policy.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResetKvCacheConfig {
    /// Optional request timeout, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_seconds: Option<f64>,
    /// Optional origin-relative request path override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Optional budget, in seconds, for starting reset POST retry trials.
    ///
    /// A transport failure or a transient-busy status (409/423/429/503) is
    /// retried with bounded exponential backoff while this budget lasts; any
    /// other non-2xx response is a real rejection and fails immediately. A
    /// final trial begun just inside the budget still runs to its timeout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_retry_seconds: Option<f64>,
}

impl ResetKvCacheConfig {
    /// Render with the parent endpoint's secret inventory, so a credential that
    /// appears as a path segment is redacted exactly as `Endpoint`'s own
    /// `path`/`readiness_path` are. Only credential spans are rewritten, so the
    /// non-secret control path (`/reset` vs `/reset_kv_cache`) stays legible.
    fn debug_with<'a>(
        &'a self,
        secrets: &'a crate::model::exchange::redact::SecretValues,
    ) -> ResetKvCacheConfigDebug<'a> {
        ResetKvCacheConfigDebug {
            config: self,
            secrets,
        }
    }
}

/// Secrets-aware `Debug` view of [`ResetKvCacheConfig`].
struct ResetKvCacheConfigDebug<'a> {
    config: &'a ResetKvCacheConfig,
    secrets: &'a crate::model::exchange::redact::SecretValues,
}

impl fmt::Debug for ResetKvCacheConfigDebug<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResetKvCacheConfig")
            .field("timeout_seconds", &self.config.timeout_seconds)
            .field(
                "path",
                &self
                    .config
                    .path
                    .as_deref()
                    .map(|path| self.secrets.redact_url(path)),
            )
            .field("max_retry_seconds", &self.config.max_retry_seconds)
            .finish()
    }
}

impl fmt::Debug for ResetKvCacheConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // `path` is an origin-relative request control that may carry a
        // credential (`/reset?api_key=...` or a secret path segment). A
        // standalone render has no parent secret inventory, so structural URL
        // redaction still removes userinfo and credential-named query values.
        // Serialization stays untouched because the child needs the real path.
        self.debug_with(&Default::default()).fmt(formatter)
    }
}

/// Endpoint-local server-profiler hook policy.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerProfilerConfig {
    /// Optional profiler control URLs. When absent, the hook uses inference
    /// origins; when present, only each URL's origin is used. Public persisted
    /// copies redact these values through `redact_input_config`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub urls: Option<Vec<String>>,
    /// Optional JSON object sent with profiler start requests. `None` sends an
    /// empty body, while an empty object sends the exact bytes `{}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_body: Option<serde_json::Map<String, serde_json::Value>>,
    /// Optional request timeout, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_seconds: Option<f64>,
    /// Optional origin-relative request path override for profiler start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_path: Option<String>,
    /// Optional origin-relative request path override for profiler stop.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_path: Option<String>,
}

impl ServerProfilerConfig {
    /// Render with the parent endpoint's secret inventory. The paths keep their
    /// non-secret bytes (`/start` vs `/stop`) and lose only credential spans,
    /// matching `Endpoint`'s own path redaction.
    fn debug_with<'a>(
        &'a self,
        secrets: &'a crate::model::exchange::redact::SecretValues,
    ) -> ServerProfilerConfigDebug<'a> {
        ServerProfilerConfigDebug {
            config: self,
            secrets,
        }
    }
}

/// Secrets-aware `Debug` view of [`ServerProfilerConfig`].
struct ServerProfilerConfigDebug<'a> {
    config: &'a ServerProfilerConfig,
    secrets: &'a crate::model::exchange::redact::SecretValues,
}

impl std::fmt::Debug for ServerProfilerConfigDebug<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ServerProfilerConfig")
            .field("timeout_seconds", &self.config.timeout_seconds)
            // Origin-relative request controls may carry a credential
            // (`/start?token=...` or a secret path segment); redact only the
            // credential spans so the control path stays legible.
            .field(
                "start_path",
                &self
                    .config
                    .start_path
                    .as_deref()
                    .map(|path| self.secrets.redact_url(path)),
            )
            .field(
                "stop_path",
                &self
                    .config
                    .stop_path
                    .as_deref()
                    .map(|path| self.secrets.redact_url(path)),
            )
            .field(
                "urls",
                &self.config.urls.as_ref().map(|urls| {
                    urls.iter()
                        .map(|url| self.secrets.redact_url(url))
                        .collect::<Vec<_>>()
                }),
            )
            .field(
                "start_body",
                &self.config.start_body.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

impl std::fmt::Debug for ServerProfilerConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // A standalone render has no parent secret inventory, so structural URL
        // redaction still removes userinfo and credential-named query values.
        self.debug_with(&Default::default()).fmt(formatter)
    }
}

/// Validate authored profiler targets without including any URL in diagnostics.
///
/// The CLI normalizes scheme-less host/port values before calling this shared
/// check; YAML and direct-wire inputs must already be absolute HTTP(S) URLs.
/// Userinfo is refused rather than redacted so credentials cannot be mistaken
/// for a supported profiler authentication channel.
pub fn validate_server_profiler_urls(urls: &[String]) -> Result<()> {
    ensure!(
        !urls.is_empty(),
        "endpoint.serverProfiler.urls must contain at least one URL"
    );
    for raw in urls {
        let parsed = Url::parse(raw).map_err(|_| {
            anyhow::anyhow!("endpoint.serverProfiler.urls must contain valid absolute HTTP(S) URLs")
        })?;
        ensure!(
            matches!(parsed.scheme(), "http" | "https") && parsed.host().is_some(),
            "endpoint.serverProfiler.urls must use absolute http:// or https:// URLs"
        );
        let authority_has_userinfo = raw.split_once("://").is_some_and(|(_, suffix)| {
            suffix
                .split(['/', '?', '#'])
                .next()
                .is_some_and(|authority| authority.contains('@'))
        });
        ensure!(
            parsed.username().is_empty() && parsed.password().is_none() && !authority_has_userinfo,
            "endpoint.serverProfiler.urls must not include userinfo; configure endpoint \
             authentication headers instead"
        );
    }
    Ok(())
}

/// The typed `endpoint` section.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Endpoint {
    /// Target base URLs (normalized to include a scheme, e.g. `http://host:port`).
    pub urls: Vec<String>,
    /// URL-selection policy. The derived `RoundRobin` default must equal the
    /// canonical declaration's `default_url_strategy` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    pub url_strategy: UrlSelectionStrategy,
    /// Endpoint dialect id.
    #[serde(rename = "type")]
    pub endpoint_type: EndpointType,
    /// Whether to request server-sent-events streaming. The derived `false`
    /// default must equal the canonical declaration's `default_streaming` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    pub streaming: bool,
    /// Retain explicitly empty content or reasoning strings as timed responses
    /// for streaming OpenAI Chat Completions. The derived `false` default must
    /// equal the canonical declaration's `default_allow_empty_content` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the Config-v2
    /// authoring default (see `default_connection_limit`).
    #[serde(default)]
    pub allow_empty_content: bool,
    /// Emit `max_tokens` instead of `max_completion_tokens`. The derived
    /// `false` default must equal the canonical declaration's
    /// `default_use_legacy_max_tokens` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    pub use_legacy_max_tokens: bool,
    /// Trust the server's reported token counts over local tokenization. The
    /// derived `false` default must equal the canonical declaration's
    /// `default_use_server_token_count` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    pub use_server_token_count: bool,
    /// Request cumulative server usage on every streamed chat content chunk.
    /// The derived `false` default must equal the canonical declaration's
    /// `default_per_chunk_usage` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    pub per_chunk_usage: bool,
    /// Per-request timeout, in seconds.
    pub timeout_seconds: f64,
    /// Maximum gap between response bytes, in seconds; `0` disables the
    /// read-idle deadline.
    ///
    /// This is an independent bound, not a replacement for `timeout_seconds`:
    /// whichever deadline expires first wins. A read-idle value at or above a
    /// positive total timeout is valid but cannot extend that total budget.
    /// When enabled, every HTTP profile bounds body gaps; only streaming
    /// profiles also bound time to the response head. HTTP/1 wire progress
    /// re-arms that head timer;
    /// HTTP/2 uses a fixed head ceiling including upload, even while bytes move.
    /// Non-streaming time to first byte retains the total-only budget.
    /// The derived `0.0` (disabled)
    /// default must equal the canonical declaration's
    /// `default_read_idle_timeout` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default = "default_read_idle_timeout")]
    pub read_idle_timeout: f64,
    /// Connection-reuse policy. The `default_connection_reuse` value must
    /// equal the canonical declaration's `default_connection_reuse` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    pub connection_reuse: ConnectionReuseStrategy,
    /// Verify TLS certificates. The `default_true` value must equal the
    /// canonical declaration's `default_ssl_verify` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    pub ssl_verify: bool,
    /// PEM bundle of TLS trust roots for this endpoint; when authored it
    /// replaces the ambient native roots (never extends them). The derived
    /// `None` default must equal the canonical declaration's
    /// `default_ssl_ca_bundle_path` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssl_ca_bundle_path: Option<String>,
    /// PEM client certificate chain for mutual TLS; must be authored together
    /// with `ssl_client_key_path`. The derived `None` default must equal the
    /// canonical declaration's `default_ssl_client_cert_path` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssl_client_cert_path: Option<String>,
    /// PEM client private key for mutual TLS; must be authored together with
    /// `ssl_client_cert_path`. The derived `None` default must equal the
    /// canonical declaration's `default_ssl_client_key_path` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssl_client_key_path: Option<String>,
    /// Unix-domain socket to dial instead of the URL host. The URL still supplies
    /// the request path and `Host` header. The derived `None` default must
    /// equal the canonical declaration's `default_uds_path` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the Config-v2
    /// authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uds_path: Option<String>,
    /// Maximum concurrent connections.
    pub connection_limit: u32,
    /// Idle keep-alive timeout, in seconds.
    pub keepalive_timeout: f64,
    /// Internal resolved-run metadata recording which pool/protocol values may
    /// inherit process-global HTTP environment defaults. This is not a Config-v2
    /// authoring surface. Absent preserves every explicit direct-wire value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_environment_defaults:
        Option<crate::model::exchange::endpoint::HttpEnvironmentDefaults>,
    /// Extra trials to (re)establish a connection after a connect-phase
    /// failure (DNS/TCP/TLS/handshake). Retries apply only before any request
    /// bytes are sent, so a partially processed request is never re-issued.
    /// `0` (the default) preserves fail-fast behavior. The derived `0` default
    /// must equal the canonical declaration's `default_max_connect_retries` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default)]
    pub max_connect_retries: u32,
    /// Base linear backoff, in seconds, slept between connect retries. Trial
    /// `n` (1-based) waits `connect_retry_backoff_seconds * n`. `0` (the
    /// default) retries with no wait. The derived `0.0` default must equal the
    /// canonical declaration's `default_connect_retry_backoff_seconds` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default)]
    pub connect_retry_backoff_seconds: f64,
    /// Maximum decoded HTTP response body size, in bytes. The derived `None`
    /// default must equal the canonical declaration's
    /// `default_max_response_body_bytes` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the Config-v2
    /// authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_response_body_bytes: Option<u64>,
    /// Download video content referenced by responses. The derived `false`
    /// default must equal the canonical declaration's
    /// `default_download_video_content` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    pub download_video_content: bool,
    /// Polling interval between async-job status checks, in seconds.
    pub polling_interval_seconds: f64,
    /// Vendor-specific request-body extras (open bag).
    pub extra: serde_json::Map<String, serde_json::Value>,
    /// Extra request headers (name → value).
    pub headers: HeaderList,
    /// Use HTTP/2 (h2/h2c). The derived `false` default must equal the
    /// canonical declaration's `default_http2` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    pub http2: bool,
    /// Readiness-probe timeout in seconds. The derived `0.0` default must
    /// equal the canonical declaration's `default_wait_for_model_timeout` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    pub wait_for_model_timeout: f64,
    /// Readiness-probe poll interval, in seconds.
    pub wait_for_model_interval: f64,
    /// Readiness-probe mode. The `default_wait_mode` value must equal the
    /// canonical declaration's `default_wait_for_model_mode` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    pub wait_for_model_mode: WaitForModelMode,
    /// Optional origin-relative readiness path overriding the endpoint dialect.
    /// The derived `None` default must equal the canonical declaration's
    /// `default_readiness_path` in `aiperf_workloads::resolve::options::canonical_options::endpoint`,
    /// which owns the Config-v2 authoring default (see
    /// `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readiness_path: Option<String>,

    /// Optional URL path override. The derived `None` default must equal the
    /// canonical declaration's `default_path` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Optional API key (bearer). The derived `None` default must equal the
    /// canonical declaration's `default_api_key` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Request signing method. Replaces bearer-token auth: `api_key` is
    /// ignored when this is set. Signing intent crosses configuration and
    /// protocol-v2 boundaries; credentials never do — they are resolved from
    /// the runtime environment at the transport boundary. The derived `None`
    /// default must equal the canonical declaration's `default_auth_type` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_type: Option<EndpointAuthType>,
    /// AWS region for the request. Required when `auth_type` is `sigv4`. The
    /// derived `None` default must equal the canonical declaration's
    /// `default_aws_region` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_region: Option<String>,
    /// Named AWS credentials profile. Unset uses the AWS SDK's default
    /// credential chain. The derived `None` default must equal the canonical
    /// declaration's `default_aws_profile` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_profile: Option<String>,
    /// SigV4 signing name — the credential scope, which is not always the API
    /// id (the `sagemaker-runtime` API signs as `sagemaker`). Required when
    /// `auth_type` is `sigv4`. The derived `None` default must equal the
    /// canonical declaration's `default_aws_service` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_service: Option<String>,
    /// Optional session-affinity header name. The derived `None` default must
    /// equal the canonical declaration's `default_session_header` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_header: Option<String>,
    /// Ask single-turn dataset composition to retain the first image payload
    /// for each UUID in a session and emit UUID-only references thereafter.
    /// The derived `false` default must equal the canonical declaration's
    /// `default_uuid_and_strip` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub uuid_and_strip: bool,
    /// Optional request content type. The derived `None` default must equal
    /// the canonical declaration's `default_request_content_type` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_content_type: Option<RequestContentType>,
    /// Optional custom request-body template.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<String>,
    /// Optional response field to extract (paired with `template`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_field: Option<String>,
    /// Optional reset-KV-cache hook policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_kv_cache: Option<ResetKvCacheConfig>,
    /// Optional server-profiler hook policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_profiler: Option<ServerProfilerConfig>,
    /// SageMaker Runtime routing options (the oracle's `endpoint.sagemaker`
    /// group). Presence on the resolved configuration
    /// means the run is on the SageMaker transport: `--sagemaker-endpoint-name`
    /// implies it, and an explicit `transport: sagemaker` materializes the
    /// group, so the engine keys every SageMaker behavior off this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sagemaker: Option<SageMakerRouting>,
    /// Optional forward-proxy URL for benchmark traffic (explicit opt-in). The
    /// derived `None` default must equal the canonical declaration's
    /// `default_proxy` in `aiperf_workloads::resolve::options::canonical_options::endpoint`, which
    /// owns the Config-v2 authoring default (see `default_connection_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proxy: Option<String>,
    /// Honor the ambient proxy environment for benchmark traffic. Ignored when
    /// `proxy` is set. The derived `false` default must equal the canonical
    /// declaration's `default_proxy_from_env` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the
    /// Config-v2 authoring default (see `default_connection_limit`).
    pub proxy_from_env: bool,
}

impl fmt::Debug for Endpoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Redact at the owner: this Debug is reachable through BenchmarkConfig,
        // BenchmarkRun, and the protocol-v2 RunRequestV2. Serialization remains
        // untouched because the child genuinely needs the configured credential.
        let secrets = crate::model::exchange::redact::SecretValues::new(
            self.api_key.iter().cloned().chain(
                self.headers
                    .iter()
                    .filter(|(name, _)| {
                        crate::model::exchange::redact::is_sensitive_header_name(
                            &name.to_lowercase(),
                        )
                    })
                    .map(|(_, value)| value.clone()),
            ),
        );
        let urls = self
            .urls
            .iter()
            .map(|url| secrets.redact_url(url))
            .collect::<Vec<_>>();
        let path = self.path.as_deref().map(|path| secrets.redact_url(path));
        let readiness_path = self
            .readiness_path
            .as_deref()
            .map(|path| secrets.redact_url(path));
        let proxy = self.proxy.as_deref().map(|url| secrets.redact_url(url));
        let response_field = self
            .response_field
            .as_deref()
            .map(|field| secrets.redact_text(field));
        let template = self.template.as_ref().map(|text| {
            let mut value = serde_json::from_str::<serde_json::Value>(text)
                .unwrap_or_else(|_| serde_json::Value::String(secrets.redact_text(text)));
            secrets.redact_json_values(&mut value);
            crate::config::redact::redact_template(&mut value);
            value
        });
        let mut extra = serde_json::Value::Object(self.extra.clone());
        secrets.redact_json_values(&mut extra);
        crate::model::exchange::redact::redact_extra_json_value(&mut extra);

        formatter
            .debug_struct("Endpoint")
            .field("urls", &urls)
            .field("url_strategy", &self.url_strategy)
            .field("endpoint_type", &self.endpoint_type)
            .field("streaming", &self.streaming)
            .field("allow_empty_content", &self.allow_empty_content)
            .field("use_legacy_max_tokens", &self.use_legacy_max_tokens)
            .field("use_server_token_count", &self.use_server_token_count)
            .field("per_chunk_usage", &self.per_chunk_usage)
            .field("timeout_seconds", &self.timeout_seconds)
            .field("read_idle_timeout", &self.read_idle_timeout)
            .field("connection_reuse", &self.connection_reuse)
            .field("ssl_verify", &self.ssl_verify)
            .field("ssl_ca_bundle_path", &self.ssl_ca_bundle_path)
            .field("ssl_client_cert_path", &self.ssl_client_cert_path)
            .field("ssl_client_key_path", &self.ssl_client_key_path)
            .field("uds_path", &self.uds_path)
            .field("connection_limit", &self.connection_limit)
            .field("keepalive_timeout", &self.keepalive_timeout)
            .field("http_environment_defaults", &self.http_environment_defaults)
            .field("max_connect_retries", &self.max_connect_retries)
            .field(
                "connect_retry_backoff_seconds",
                &self.connect_retry_backoff_seconds,
            )
            .field("max_response_body_bytes", &self.max_response_body_bytes)
            .field("download_video_content", &self.download_video_content)
            .field("polling_interval_seconds", &self.polling_interval_seconds)
            .field("extra", &extra)
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .field("http2", &self.http2)
            .field("wait_for_model_timeout", &self.wait_for_model_timeout)
            .field("wait_for_model_interval", &self.wait_for_model_interval)
            .field("wait_for_model_mode", &self.wait_for_model_mode)
            .field("readiness_path", &readiness_path)
            .field("path", &path)
            .field("has_api_key", &self.api_key.is_some())
            .field("auth_type", &self.auth_type)
            .field("aws_region", &self.aws_region)
            .field("aws_profile", &self.aws_profile)
            .field("aws_service", &self.aws_service)
            .field("session_header", &self.session_header)
            .field("uuid_and_strip", &self.uuid_and_strip)
            .field("request_content_type", &self.request_content_type)
            .field("template", &template)
            .field("response_field", &response_field)
            .field(
                "reset_kv_cache",
                &self
                    .reset_kv_cache
                    .as_ref()
                    .map(|config| config.debug_with(&secrets)),
            )
            .field(
                "server_profiler",
                &self
                    .server_profiler
                    .as_ref()
                    .map(|config| config.debug_with(&secrets)),
            )
            .field("sagemaker", &self.sagemaker)
            .field("proxy", &proxy)
            .field("proxy_from_env", &self.proxy_from_env)
            .finish()
    }
}

/// Serde default for [`Endpoint::read_idle_timeout`]: disabled.
///
/// Must equal the canonical declaration's `default_read_idle_timeout` in
/// `aiperf_workloads::resolve::options::canonical_options::endpoint`; the
/// `default_endpoint_matches_the_models_materialized_constructor` test pins the
/// two together.
pub const fn default_read_idle_timeout() -> f64 {
    0.0
}

/// Largest authored `max_connect_retries`.
///
/// This is the `u32` the resolved model carries and the protocol-v2 wire
/// schema pins (the runner-v2 `benchmark-run.schema.json` contract), so a larger
/// value cannot deserialize at all. The Config-v2 authoring schema projection
/// and both Helm CRDs carry the same bound, which keeps admission from
/// accepting a policy the consumer must reject.
pub const MAX_CONNECT_RETRIES_UPPER_BOUND: u32 = u32::MAX;

/// Largest authored `connect_retry_backoff_seconds`.
///
/// The native Clock counts nanoseconds in an `i64`, so the representable
/// ceiling is `i64::MAX / 1e9` = 9_223_372_036.854_775_807 seconds. The bound
/// is the largest whole second below that ceiling, which keeps it exactly
/// representable in the Config-v2 JSON schema and in both Helm CRDs (a
/// fractional ceiling would round when written as a JSON number).
pub const CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND: f64 = 9_223_372_036.0;

/// Convert an authored connect-retry backoff, in seconds, to native Clock
/// nanoseconds; `None` when the value is outside the authored domain.
///
/// This function is the single owner of the backoff domain: the Config-v2
/// canonical validator and the endpoint-profile conversion both call it, and
/// the Config-v2 schema projection plus both Helm CRDs carry exactly
/// `minimum: 0` / `maximum: CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND`, so
/// authoring, admission, and execution agree on one closed interval.
///
/// - `0` is the documented "retry with no wait" value and converts to `0`
///   nanoseconds.
/// - Every other value rounds to the nearest nanosecond and is clamped to the
///   smallest positive tick. A positive backoff below half a nanosecond is not
///   representable on the Clock; clamping it keeps the domain closed instead
///   of carving out a sub-nanosecond hole that the CRD generator cannot
///   express, since it collapses a scalar `anyOf` to its first alternative.
pub fn connect_retry_backoff_ns(seconds: f64) -> Option<i64> {
    if !seconds.is_finite() || seconds < 0.0 || seconds > CONNECT_RETRY_BACKOFF_SECONDS_UPPER_BOUND
    {
        return None;
    }
    if seconds == 0.0 {
        return Some(0);
    }
    Some(((seconds * 1_000_000_000.0).round() as i64).max(1))
}

impl Endpoint {
    /// A fully materialized endpoint for `endpoint_type` at `urls`: every
    /// member the caller does not name carries the declared Config-v2 default.
    ///
    /// The strict protocol-v2 wire requires every always-emitted member, so
    /// producers that do not pass through the Config-v2 authoring materializer
    /// (the eval endpoint-profile lowering, direct-wire fixtures) build on
    /// this constructor instead of spelling the defaults out. Each value must
    /// equal the canonical declaration's `default_*` in
    /// `aiperf_workloads::resolve::options::canonical_options::endpoint`, which owns the Config-v2
    /// authoring default; the CLI materializer's `default_endpoint()` composes
    /// those declarations and a `canonical_plan` test pins the equality.
    pub fn materialized(endpoint_type: impl Into<String>, urls: Vec<String>) -> Self {
        Self {
            urls,
            url_strategy: UrlSelectionStrategy::default(),
            endpoint_type: EndpointType(endpoint_type.into()),
            streaming: false,
            allow_empty_content: false,
            use_legacy_max_tokens: false,
            use_server_token_count: false,
            per_chunk_usage: false,
            timeout_seconds: 21600.0,
            read_idle_timeout: default_read_idle_timeout(),
            connection_reuse: ConnectionReuseStrategy::Pooled,
            ssl_verify: true,
            ssl_ca_bundle_path: None,
            ssl_client_cert_path: None,
            ssl_client_key_path: None,
            uds_path: None,
            connection_limit: 2500,
            keepalive_timeout: 300.0,
            http_environment_defaults: None,
            max_connect_retries: 0,
            connect_retry_backoff_seconds: 0.0,
            max_response_body_bytes: None,
            download_video_content: false,
            polling_interval_seconds: 0.1,
            extra: serde_json::Map::new(),
            headers: HeaderList::new(),
            http2: false,
            wait_for_model_timeout: 0.0,
            wait_for_model_interval: 5.0,
            wait_for_model_mode: WaitForModelMode::Inference,
            readiness_path: None,
            path: None,
            api_key: None,
            auth_type: None,
            aws_region: None,
            aws_profile: None,
            aws_service: None,
            session_header: None,
            uuid_and_strip: false,
            request_content_type: None,
            template: None,
            response_field: None,
            reset_kv_cache: None,
            server_profiler: None,
            sagemaker: None,
            proxy: None,
            proxy_from_env: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The materialized default endpoint: every always-emitted field present.
    fn wire_endpoint() -> serde_json::Value {
        serde_json::json!({
            "type": "chat",
            "urls": ["http://localhost:8000"],
            "url_strategy": "round_robin",
            "streaming": false,
            "use_legacy_max_tokens": false,
            "use_server_token_count": false,
            "per_chunk_usage": false,
            "allow_empty_content": false,
            "timeout_seconds": 21600.0,
            "read_idle_timeout": 0.0,
            "connection_reuse": "pooled",
            "ssl_verify": true,
            "connection_limit": 2500,
            "keepalive_timeout": 300.0,
            "max_connect_retries": 0,
            "connect_retry_backoff_seconds": 0.0,
            "download_video_content": false,
            "polling_interval_seconds": 0.1,
            "extra": {},
            "headers": {},
            "http2": false,
            "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0,
            "wait_for_model_mode": "inference",
            "proxy_from_env": false
        })
    }

    fn endpoint_reuse(endpoint: Endpoint) -> ConnectionReuseStrategy {
        endpoint.connection_reuse
    }

    #[test]
    fn wire_endpoint_requires_every_materialized_field() {
        let value = wire_endpoint();
        serde_json::from_value::<Endpoint>(value.clone()).expect("materialized endpoint");
        for field in [
            "urls",
            "url_strategy",
            "streaming",
            "timeout_seconds",
            "connection_reuse",
            "ssl_verify",
            "connection_limit",
            "keepalive_timeout",
            "polling_interval_seconds",
            "extra",
            "headers",
            "wait_for_model_mode",
            "proxy_from_env",
        ] {
            let mut missing = value.clone();
            missing.as_object_mut().unwrap().remove(field);
            let error = serde_json::from_value::<Endpoint>(missing).unwrap_err();
            assert!(error.to_string().contains(field), "{field}: {error}");
        }
    }

    #[test]
    fn read_idle_timeout_defaults_to_disabled_and_zero_disables() {
        // A wire payload that predates the field keeps the declared default,
        // which imposes no read-idle bound.
        let mut value = wire_endpoint();
        value.as_object_mut().unwrap().remove("read_idle_timeout");
        let endpoint: Endpoint = serde_json::from_value(value).expect("decode");
        assert_eq!(endpoint.read_idle_timeout, 0.0);
        assert_eq!(default_read_idle_timeout(), 0.0);

        // `0` is the authored "no read-idle deadline" spelling.
        let mut value = wire_endpoint();
        value["read_idle_timeout"] = serde_json::json!(0.0);
        let endpoint: Endpoint = serde_json::from_value(value).expect("decode");
        assert_eq!(endpoint.read_idle_timeout, 0.0);
    }

    #[test]
    fn materialized_carries_every_declared_default() {
        let endpoint = Endpoint::materialized("chat", vec!["http://localhost:8000".to_owned()]);
        assert_eq!(
            serde_json::to_value(&endpoint).expect("encode"),
            wire_endpoint(),
            "the materialized constructor must carry the declared defaults"
        );
    }

    #[test]
    fn endpoint_debug_redacts_credentials_without_changing_the_wire_json() {
        let mut endpoint = Endpoint::materialized(
            "chat",
            vec![
                "https://user:url-password@example.test/v1?api_key=query-secret&tenant=blue"
                    .to_owned(),
            ],
        );
        endpoint.extra = serde_json::from_value(serde_json::json!({
            "api_key": "extra-secret",
            "tenant": "blue"
        }))
        .unwrap();
        endpoint.headers = HeaderList::from([
            ("Authorization", "Bearer header-secret"),
            ("X-Trace", "trace-id"),
        ]);
        endpoint.api_key = Some("bearer-secret".to_owned());
        endpoint.template = Some(r#"{"api_key":"template-secret","prompt":"hello"}"#.to_owned());
        endpoint.proxy =
            Some("https://proxy-user:proxy-password@proxy.example.test:8443".to_owned());

        let debug = format!("{endpoint:?}");
        for secret in [
            "url-password",
            "query-secret",
            "bearer-secret",
            "header-secret",
            "extra-secret",
            "template-secret",
            "proxy-password",
            "trace-id",
        ] {
            assert!(!debug.contains(secret), "Debug leaked {secret}: {debug}");
        }
        assert!(debug.contains("has_api_key: true"), "{debug}");
        assert!(debug.contains("Authorization"), "{debug}");
        assert!(debug.contains("X-Trace"), "{debug}");

        assert_eq!(
            serde_json::to_string(&endpoint).unwrap(),
            r#"{"urls":["https://user:url-password@example.test/v1?api_key=query-secret&tenant=blue"],"url_strategy":"round_robin","type":"chat","streaming":false,"allow_empty_content":false,"use_legacy_max_tokens":false,"use_server_token_count":false,"per_chunk_usage":false,"timeout_seconds":21600.0,"read_idle_timeout":0.0,"connection_reuse":"pooled","ssl_verify":true,"connection_limit":2500,"keepalive_timeout":300.0,"max_connect_retries":0,"connect_retry_backoff_seconds":0.0,"download_video_content":false,"polling_interval_seconds":0.1,"extra":{"api_key":"extra-secret","tenant":"blue"},"headers":{"Authorization":"Bearer header-secret","X-Trace":"trace-id"},"http2":false,"wait_for_model_timeout":0.0,"wait_for_model_interval":5.0,"wait_for_model_mode":"inference","api_key":"bearer-secret","template":"{\"api_key\":\"template-secret\",\"prompt\":\"hello\"}","proxy":"https://proxy-user:proxy-password@proxy.example.test:8443","proxy_from_env":false}"#
        );
    }

    /// Nested control-hook policies reach `Debug` through `Endpoint`'s manual
    /// formatter. Their origin-relative paths are accepted request controls that
    /// may carry a credential, so each must redact its credential spans while
    /// keeping the non-secret control path legible, exactly as `Endpoint`'s own
    /// `path`/`readiness_path` do.
    #[test]
    fn endpoint_debug_redacts_nested_hook_paths_without_changing_the_wire_json() {
        let mut endpoint = Endpoint::materialized("chat", vec!["http://localhost:8000".to_owned()]);
        endpoint.reset_kv_cache = Some(ResetKvCacheConfig {
            timeout_seconds: Some(5.0),
            path: Some("/reset?api_key=reset-secret".to_owned()),
            max_retry_seconds: Some(30.0),
        });
        let mut start_body = serde_json::Map::new();
        start_body.insert("token".to_owned(), serde_json::json!("body-secret"));
        endpoint.server_profiler = Some(ServerProfilerConfig {
            urls: Some(vec![
                "http://worker:9090?token=profiler-url-secret".to_owned(),
            ]),
            start_body: Some(start_body),
            timeout_seconds: Some(10.0),
            start_path: Some("/start?token=profiler-start-secret".to_owned()),
            stop_path: Some("/stop?token=profiler-stop-secret".to_owned()),
        });

        let debug = format!("{endpoint:?}");
        for secret in [
            "reset-secret",
            "profiler-url-secret",
            "body-secret",
            "profiler-start-secret",
            "profiler-stop-secret",
        ] {
            assert!(!debug.contains(secret), "Debug leaked {secret}: {debug}");
        }
        // The surrounding record stays legible: names and non-secret values
        // are the diagnostic, only the credential is redacted.
        assert!(debug.contains("reset_kv_cache"), "{debug}");
        assert!(debug.contains("timeout_seconds: Some(5.0)"), "{debug}");
        assert!(debug.contains("max_retry_seconds: Some(30.0)"), "{debug}");
        assert!(debug.contains("server_profiler"), "{debug}");
        assert!(debug.contains("<redacted>"), "{debug}");
        // The non-secret control path survives, so a `Debug` reader can still
        // tell a configured `/reset` from `/reset_kv_cache` while debugging a
        // 404 — the parity `Endpoint.path` already had.
        assert!(debug.contains("/reset?api_key=<redacted>"), "{debug}");
        assert!(debug.contains("/start?token=<redacted>"), "{debug}");
        assert!(debug.contains("/stop?token=<redacted>"), "{debug}");

        // Serialization is intentionally untouched: the child still needs the
        // configured request controls verbatim.
        let wire = serde_json::to_value(&endpoint).expect("encode");
        assert_eq!(
            wire["reset_kv_cache"]["path"],
            serde_json::json!("/reset?api_key=reset-secret")
        );
        assert_eq!(
            wire["server_profiler"]["start_path"],
            serde_json::json!("/start?token=profiler-start-secret")
        );
        assert_eq!(
            wire["server_profiler"]["stop_path"],
            serde_json::json!("/stop?token=profiler-stop-secret")
        );
    }

    /// A nested control path can carry the endpoint's own credential as a path
    /// segment, which structural URL redaction alone cannot recognize. The
    /// nested policies render through the parent endpoint's secret inventory,
    /// so they redact it exactly as `Endpoint.path` does.
    #[test]
    fn endpoint_debug_redacts_a_known_secret_in_a_nested_path_segment() {
        let mut endpoint = Endpoint::materialized("chat", vec!["http://localhost:8000".to_owned()]);
        endpoint.api_key = Some("segment-secret".to_owned());
        endpoint.headers = HeaderList::from([("X-API-\u{212A}EY", "unicode-secret")]);
        endpoint.reset_kv_cache = Some(ResetKvCacheConfig {
            timeout_seconds: None,
            path: Some("/reset/segment-secret/unicode-secret".to_owned()),
            max_retry_seconds: None,
        });
        endpoint.server_profiler = Some(ServerProfilerConfig {
            urls: None,
            start_body: None,
            timeout_seconds: None,
            start_path: Some("/start/segment-secret/unicode-secret".to_owned()),
            stop_path: Some("/stop/segment-secret/unicode-secret".to_owned()),
        });

        let debug = format!("{endpoint:?}");
        assert!(!debug.contains("segment-secret"), "Debug leaked: {debug}");
        assert!(!debug.contains("unicode-secret"), "Debug leaked: {debug}");
        // The path structure is preserved; only the credential span is gone,
        // replaced by the exact-secret marker `redact_url` splices in.
        let marker = crate::model::exchange::redact::ENV_REDACTED_VALUE;
        for prefix in ["/reset/", "/start/", "/stop/"] {
            assert!(debug.contains(&format!("{prefix}{marker}")), "{debug}");
        }
    }

    #[test]
    fn connection_reuse_wire_spellings() {
        assert_eq!(
            serde_json::to_value(ConnectionReuseStrategy::StickyUserSessions).unwrap(),
            serde_json::json!("sticky-user-sessions")
        );
        assert_eq!(
            serde_json::to_value(ConnectionReuseStrategy::Pooled).unwrap(),
            serde_json::json!("pooled")
        );
    }

    #[test]
    fn request_content_type_rejects_mime_aliases_on_the_typed_wire() {
        let mut value = wire_endpoint();
        value["request_content_type"] = serde_json::json!("application/json");
        let error = serde_json::from_value::<Endpoint>(value).unwrap_err();
        assert!(error.to_string().contains("application_json"), "{error}");
    }

    #[test]
    fn endpoint_uses_the_core_connection_reuse_type() {
        let endpoint: Endpoint = serde_json::from_value(wire_endpoint()).expect("endpoint");
        assert_eq!(endpoint_reuse(endpoint), ConnectionReuseStrategy::Pooled);
    }

    #[test]
    fn request_content_type_wire_spellings() {
        assert_eq!(
            serde_json::to_value(RequestContentType::ApplicationJson).unwrap(),
            serde_json::json!("application_json")
        );
        assert_eq!(
            serde_json::to_value(RequestContentType::MultipartFormData).unwrap(),
            serde_json::json!("multipart_form_data")
        );
    }

    #[test]
    fn endpoint_auth_type_wire_spelling_is_closed() {
        assert_eq!(
            serde_json::to_value(EndpointAuthType::Sigv4).unwrap(),
            serde_json::json!("sigv4")
        );
        let mut value = wire_endpoint();
        value["urls"] = serde_json::json!(["https://runtime.sagemaker.us-east-1.amazonaws.com"]);
        value["auth_type"] = serde_json::json!("sigv4");
        value["aws_region"] = serde_json::json!("us-east-1");
        value["aws_service"] = serde_json::json!("sagemaker");
        let endpoint: Endpoint = serde_json::from_value(value).expect("sigv4 endpoint");
        assert_eq!(endpoint.auth_type, Some(EndpointAuthType::Sigv4));
        assert_eq!(endpoint.aws_region.as_deref(), Some("us-east-1"));
        assert_eq!(endpoint.aws_profile, None);
        assert_eq!(endpoint.aws_service.as_deref(), Some("sagemaker"));

        for value in ["SIGV4", " Sigv4", "bedrock", "none"] {
            assert!(
                serde_json::from_value::<EndpointAuthType>(serde_json::json!(value)).is_err(),
                "auth_type {value:?} must not decode"
            );
        }
    }

    #[test]
    fn absent_sigv4_fields_stay_absent_on_the_wire() {
        let endpoint: Endpoint = serde_json::from_value(wire_endpoint()).expect("endpoint");
        let value = serde_json::to_value(&endpoint).expect("encode");
        for field in ["auth_type", "aws_region", "aws_profile", "aws_service"] {
            assert!(
                value.get(field).is_none(),
                "absent {field} must stay absent when the typed model is re-serialized \
                 into the protocol-v2 endpoint profile"
            );
        }
    }

    #[test]
    fn server_profiler_targets_require_nonempty_http_urls_without_userinfo() {
        for urls in [
            vec![],
            vec!["file:///tmp/profile".to_owned()],
            vec!["worker:9090".to_owned()],
            vec!["http://:9090".to_owned()],
            vec!["http://user:secret@worker:9090".to_owned()],
            vec!["http://user@worker:9090".to_owned()],
            vec!["http://@worker:9090".to_owned()],
        ] {
            assert!(validate_server_profiler_urls(&urls).is_err(), "{urls:?}");
        }
        validate_server_profiler_urls(&[
            "http://worker:9090/engine/control?tenant=blue".to_owned(),
            "https://profiler.example.test".to_owned(),
        ])
        .expect("valid profiler targets");
    }

    #[test]
    fn server_profiler_debug_redacts_urls_and_body() {
        let config: ServerProfilerConfig = serde_json::from_value(serde_json::json!({
            "urls": ["http://worker:9090?token=url-secret"],
            "start_body": {"token": "body-secret"}
        }))
        .unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains("url-secret"), "{rendered}");
        assert!(!rendered.contains("body-secret"), "{rendered}");
        assert!(rendered.contains("<redacted>"), "{rendered}");
    }

    #[test]
    fn server_profiler_start_body_is_an_optional_json_object() {
        let config: ServerProfilerConfig = serde_json::from_value(serde_json::json!({
            "urls": ["http://worker:9090"],
            "start_body": {"num_steps": 20, "nested": {"keep": true}}
        }))
        .expect("profiler config");
        assert_eq!(config.start_body.unwrap()["num_steps"], 20);
        assert!(
            serde_json::from_value::<ServerProfilerConfig>(serde_json::json!({
                "start_body": []
            }))
            .is_err()
        );
    }
}
