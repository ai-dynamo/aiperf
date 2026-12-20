// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint configuration validation and normalization.

use crate::config::model::endpoint::validate_server_profiler_urls;
use crate::model::exchange::headers::HeaderList;
use std::fmt;

use crate::model::exchange::endpoint::EndpointAuthType;
use crate::model::exchange::endpoint::SageMakerRouting;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use url::Url;

use crate::endpoints::metadata::{EndpointDescriptor, EndpointType};
use crate::endpoints::models::{EndpointError, EndpointResult};

/// Wire request content type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestContentType {
    /// JSON request body.
    ApplicationJson,
    /// Multipart form-data request body.
    MultipartFormData,
}

/// Endpoint-local reset-KV-cache hook policy.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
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

impl fmt::Debug for ResetKvCacheConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResetKvCacheConfig")
            .field("timeout_seconds", &self.timeout_seconds)
            .field("path", &self.path.as_deref().map(|_| "<redacted>"))
            .field("max_retry_seconds", &self.max_retry_seconds)
            .finish()
    }
}

/// Endpoint-local server-profiler hook policy.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ServerProfilerConfig {
    /// Optional profiler control URLs; absent uses inference origins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub urls: Option<Vec<String>>,
    /// Optional JSON object sent with profiler start requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_body: Option<Map<String, Value>>,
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

impl fmt::Debug for ServerProfilerConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ServerProfilerConfig")
            .field("timeout_seconds", &self.timeout_seconds)
            .field(
                "start_path",
                &self.start_path.as_deref().map(|_| "<redacted>"),
            )
            .field(
                "stop_path",
                &self.stop_path.as_deref().map(|_| "<redacted>"),
            )
            .field("urls", &self.urls.as_ref().map(|_| vec!["<redacted>"]))
            .field(
                "start_body",
                &self.start_body.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

/// Authored endpoint policy with identity selected separately by `crate::endpoints::EndpointId`.
///
/// [`EndpointConfig`] adds the protocol-v1 closed-enum identity.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct RawEndpointConfig {
    /// Base URLs.
    pub urls: Vec<String>,
    /// Optional path override.
    pub path: Option<String>,
    /// Optional reset-KV-cache hook policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_kv_cache: Option<ResetKvCacheConfig>,
    /// Optional server-profiler hook policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_profiler: Option<ServerProfilerConfig>,
    /// SageMaker Runtime routing options; presence means the SageMaker
    /// transport overlay applies (URL and header rules, SigV4 scope
    /// derivation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sagemaker: Option<SageMakerRouting>,
    /// Whether streaming is requested.
    pub streaming: bool,
    /// Retain explicitly empty content or reasoning strings as timed responses
    /// for streaming OpenAI Chat Completions.
    #[serde(default, alias = "allowEmptyContent")]
    pub allow_empty_content: bool,
    /// Request content type override or derived value.
    pub request_content_type: Option<RequestContentType>,
    /// Template body for template endpoints.
    pub template: Option<String>,
    /// Optional JMESPath response selector for raw/template endpoints.
    pub response_field: Option<String>,
    /// Optional origin-relative readiness path overriding the endpoint dialect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readiness_path: Option<String>,
    /// Whole polling-lifecycle timeout in seconds.
    pub timeout_seconds: f64,
    /// Delay between async-job status polls in seconds.
    pub polling_interval_seconds: f64,
    /// Download completed video bytes after polling when true.
    pub download_video_content: bool,
    /// Wait-for-model probe timeout in seconds; zero disables probing.
    pub wait_for_model_timeout: f64,
    /// Wait-for-model probe interval.
    pub wait_for_model_interval: f64,
    /// Wait-for-model probe mode.
    pub wait_for_model_mode: String,
    /// Whether the interval was supplied explicitly.
    pub wait_for_model_interval_set: bool,
    /// Whether the mode was supplied explicitly.
    pub wait_for_model_mode_set: bool,
    /// Emit `max_tokens` instead of `max_completion_tokens` for chat.
    #[serde(default, rename = "use_legacy_max_tokens")]
    pub use_legacy_max_tokens: bool,
    /// Request usage in streaming frames when supported.
    pub use_server_token_count: bool,
    /// Request cumulative usage on every streaming chat content chunk.
    #[serde(default, alias = "perChunkUsage")]
    pub per_chunk_usage: bool,
    /// Headers merged into every request before per-turn header overrides.
    #[serde(default, skip_serializing)]
    pub headers: HeaderList,
    /// Runtime-only provenance of environment-backed secret header values.
    #[serde(skip)]
    pub sensitive_header_names: std::collections::BTreeSet<String>,
    /// Runtime-only exact secret values restored from independent authenticated
    /// delivery. Covers credentials name-based recollection cannot find:
    /// benign-named headers, URL components, and body extras.
    #[serde(skip)]
    pub restored_secret_values: crate::model::exchange::redact::SecretValues,
    /// Endpoint API key. It is deliberately never serialized into artifacts.
    #[serde(default, skip_serializing)]
    pub api_key: Option<String>,
    /// Request signing method. Replaces bearer-token auth: `api_key` is
    /// ignored when this is set. Signing intent may cross protocol
    /// boundaries; credentials never do — they are resolved from the runtime
    /// environment at the transport boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_type: Option<EndpointAuthType>,
    /// AWS region for the request. Required when `auth_type` is `sigv4`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_region: Option<String>,
    /// Named AWS credentials profile. Unset uses the AWS SDK's default
    /// credential chain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_profile: Option<String>,
    /// SigV4 signing name — the credential scope, which is not always the API
    /// id (the `sagemaker-runtime` API signs as `sagemaker`). Required when
    /// `auth_type` is `sigv4`, unless the transport supplies the scope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_service: Option<String>,
    /// Endpoint-level extra body fields.
    pub extra: Option<Map<String, Value>>,
    /// Runtime-only separator appended to the text part inserted when a
    /// verbatim system prompt merges into list-shaped leading system content.
    /// Derived from the run's scenario at validation; never serialized.
    #[serde(skip)]
    pub system_prompt_list_separator: SystemPromptListSeparator,
}

/// Separator after the verbatim system prompt when it becomes its own text part
/// of list-shaped leading system content (`_prepend_system_text`).
///
/// Upstream `aiperf/endpoints/base_endpoint.py` appends
/// `SYSTEM_PROMPT_JOIN_SEP`; the Artificial Analysis fork
/// (`openai_chat.py:_prepend_system_text`) inserts the part with no separator
/// and governs AgentPerf v2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SystemPromptListSeparator {
    /// Append `SYSTEM_PROMPT_JOIN_SEP` (upstream).
    #[default]
    JoinSeparator,
    /// Insert the part unchanged (AgentPerf v2, AA fork).
    None,
}

fn configured_secret_values(
    api_key: &Option<String>,
    headers: &HeaderList,
    names: &std::collections::BTreeSet<String>,
    restored: &crate::model::exchange::redact::SecretValues,
) -> crate::model::exchange::redact::SecretValues {
    crate::model::exchange::redact::SecretValues::new(
        api_key
            .iter()
            .filter(|_| names.contains("authorization") || names.contains("x-api-key"))
            .cloned()
            .chain(
                headers
                    .iter()
                    .filter(|(name, _)| names.contains(&name.to_ascii_lowercase()))
                    .map(|(_, value)| value.clone()),
            ),
    )
    .union(restored)
}

impl Default for RawEndpointConfig {
    fn default() -> Self {
        Self {
            urls: Vec::new(),
            path: None,
            reset_kv_cache: None,
            server_profiler: None,
            sagemaker: None,
            streaming: false,
            allow_empty_content: false,
            request_content_type: None,
            template: None,
            response_field: None,
            readiness_path: None,
            timeout_seconds: 6.0 * 60.0 * 60.0,
            polling_interval_seconds: 0.1,
            download_video_content: false,
            wait_for_model_timeout: 0.0,
            wait_for_model_interval: 5.0,
            wait_for_model_mode: "inference".to_string(),
            wait_for_model_interval_set: false,
            wait_for_model_mode_set: false,
            use_legacy_max_tokens: false,
            use_server_token_count: false,
            per_chunk_usage: false,
            headers: crate::model::exchange::headers::HeaderList::new(),
            sensitive_header_names: Default::default(),
            restored_secret_values: Default::default(),
            api_key: None,
            auth_type: None,
            aws_region: None,
            aws_profile: None,
            aws_service: None,
            extra: None,
            system_prompt_list_separator: SystemPromptListSeparator::default(),
        }
    }
}

/// Redact every authored URL for `Debug` output through structural and exact
/// secret-inventory matching, without retaining provenance in the projection.
fn redacted_urls(
    urls: &[String],
    secrets: &crate::model::exchange::redact::SecretValues,
) -> Vec<String> {
    urls.iter().map(|url| secrets.redact_url(url)).collect()
}

/// Render an authored template for `Debug` output through the owning redactor.
///
/// JSON bodies follow the extra-input credential policy and opaque bodies fail
/// closed to the redaction marker, matching
/// `crate::config::redact::redact_input_config`.
fn redacted_template(
    template: &Option<String>,
    secrets: &crate::model::exchange::redact::SecretValues,
) -> Option<Value> {
    template.as_ref().map(|text| {
        let mut value = serde_json::from_str::<Value>(text)
            .unwrap_or_else(|_| Value::String(secrets.redact_text(text)));
        secrets.redact_json_values(&mut value);
        crate::config::redact::redact_template(&mut value);
        value
    })
}

/// Render authored extra body fields for `Debug` output through the owning
/// redactor.
fn redacted_extra(
    extra: &Option<Map<String, Value>>,
    secrets: &crate::model::exchange::redact::SecretValues,
) -> Option<Value> {
    extra.as_ref().map(|extra| {
        let mut value = Value::Object(extra.clone());
        secrets.redact_json_values(&mut value);
        crate::model::exchange::redact::redact_extra_json_value(&mut value);
        value
    })
}

/// Redact an optional JMESPath response selector without changing its shape.
fn redacted_response_field(
    response_field: &Option<String>,
    secrets: &crate::model::exchange::redact::SecretValues,
) -> Option<String> {
    response_field
        .as_deref()
        .map(|field| secrets.redact_text(field))
}

/// Redact an optional path or absolute URL override with the same inventory.
fn redacted_path(
    path: &Option<String>,
    secrets: &crate::model::exchange::redact::SecretValues,
) -> Option<String> {
    path.as_deref().map(|path| secrets.redact_url(path))
}

impl fmt::Debug for RawEndpointConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Defensive hardening of the public Debug surface: a configured URL,
        // template body, or extra body field may carry credentials, and this
        // type's Debug is reachable from holders such as
        // `ReadinessEndpointProfile` and `PreparedEndpointTable`. Redact at the
        // owner so every Debug path is safe rather than relying on each holder
        // to remember.
        let secrets = configured_secret_values(
            &self.api_key,
            &self.headers,
            &self.sensitive_header_names,
            &self.restored_secret_values,
        );
        formatter
            .debug_struct("RawEndpointConfig")
            .field("urls", &redacted_urls(&self.urls, &secrets))
            .field("path", &redacted_path(&self.path, &secrets))
            .field("reset_kv_cache", &self.reset_kv_cache)
            .field("server_profiler", &self.server_profiler)
            .field("streaming", &self.streaming)
            .field("request_content_type", &self.request_content_type)
            .field("template", &redacted_template(&self.template, &secrets))
            .field(
                "response_field",
                &redacted_response_field(&self.response_field, &secrets),
            )
            .field(
                "readiness_path",
                &redacted_path(&self.readiness_path, &secrets),
            )
            .field("timeout_seconds", &self.timeout_seconds)
            .field("polling_interval_seconds", &self.polling_interval_seconds)
            .field("download_video_content", &self.download_video_content)
            .field("wait_for_model_timeout", &self.wait_for_model_timeout)
            .field("wait_for_model_interval", &self.wait_for_model_interval)
            .field("wait_for_model_mode", &self.wait_for_model_mode)
            .field(
                "wait_for_model_interval_set",
                &self.wait_for_model_interval_set,
            )
            .field("wait_for_model_mode_set", &self.wait_for_model_mode_set)
            .field("use_legacy_max_tokens", &self.use_legacy_max_tokens)
            .field("use_server_token_count", &self.use_server_token_count)
            .field("per_chunk_usage", &self.per_chunk_usage)
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .field("has_api_key", &self.api_key.is_some())
            .field(
                "has_restored_secret_values",
                &!self.restored_secret_values.is_empty(),
            )
            .field("auth_type", &self.auth_type)
            .field("aws_region", &self.aws_region)
            .field("aws_profile", &self.aws_profile)
            .field("aws_service", &self.aws_service)
            .field("extra", &redacted_extra(&self.extra, &secrets))
            .finish()
    }
}

/// Endpoint configuration used by endpoint formatters and validators.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct EndpointConfig {
    /// Endpoint type.
    #[serde(rename = "type")]
    pub endpoint_type: EndpointType,
    /// Base URLs.
    pub urls: Vec<String>,
    /// Optional path override.
    pub path: Option<String>,
    /// Optional reset-KV-cache hook policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_kv_cache: Option<ResetKvCacheConfig>,
    /// Optional server-profiler hook policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_profiler: Option<ServerProfilerConfig>,
    /// SageMaker Runtime routing options; presence means the SageMaker
    /// transport overlay applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sagemaker: Option<SageMakerRouting>,
    /// Whether streaming is enabled after validation.
    pub streaming: bool,
    /// Retain explicitly empty streaming chat content/reasoning as timed frames.
    #[serde(default, alias = "allowEmptyContent")]
    pub allow_empty_content: bool,
    /// Request content type override or derived value.
    pub request_content_type: Option<RequestContentType>,
    /// Template body for template endpoints.
    pub template: Option<String>,
    /// Optional JMESPath response selector for raw/template endpoints.
    pub response_field: Option<String>,
    /// Optional origin-relative readiness path overriding the endpoint dialect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readiness_path: Option<String>,
    /// Whole polling-lifecycle timeout in seconds.
    pub timeout_seconds: f64,
    /// Delay between async-job status polls in seconds.
    pub polling_interval_seconds: f64,
    /// Download completed video bytes after polling when true.
    pub download_video_content: bool,
    /// Wait-for-model probe timeout in seconds; zero disables probing.
    pub wait_for_model_timeout: f64,
    /// Wait-for-model probe interval.
    pub wait_for_model_interval: f64,
    /// Wait-for-model probe mode.
    pub wait_for_model_mode: String,
    /// Whether the interval was supplied explicitly.
    pub wait_for_model_interval_set: bool,
    /// Whether the mode was supplied explicitly.
    pub wait_for_model_mode_set: bool,
    /// Emit `max_tokens` instead of `max_completion_tokens` for chat.
    #[serde(default, rename = "use_legacy_max_tokens")]
    pub use_legacy_max_tokens: bool,
    /// Request usage in streaming frames when supported.
    pub use_server_token_count: bool,
    /// Request cumulative usage on every streaming chat content chunk.
    #[serde(default, alias = "perChunkUsage")]
    pub per_chunk_usage: bool,
    /// Headers merged into every request before per-turn header overrides.
    #[serde(default, skip_serializing)]
    pub headers: HeaderList,
    /// Runtime-only provenance of environment-backed secret header values.
    #[serde(skip)]
    pub sensitive_header_names: std::collections::BTreeSet<String>,
    /// Runtime-only exact secret values restored from independent authenticated
    /// delivery. Covers credentials name-based recollection cannot find:
    /// benign-named headers, URL components, and body extras.
    #[serde(skip)]
    pub restored_secret_values: crate::model::exchange::redact::SecretValues,
    /// Endpoint API key. It is deliberately never serialized into artifacts.
    #[serde(default, skip_serializing)]
    pub api_key: Option<String>,
    /// Request signing method. Replaces bearer-token auth: `api_key` is
    /// ignored when this is set. Signing intent may cross protocol
    /// boundaries; credentials never do — they are resolved from the runtime
    /// environment at the transport boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_type: Option<EndpointAuthType>,
    /// AWS region for the request. Required when `auth_type` is `sigv4`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_region: Option<String>,
    /// Named AWS credentials profile. Unset uses the AWS SDK's default
    /// credential chain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_profile: Option<String>,
    /// SigV4 signing name — the credential scope, which is not always the API
    /// id (the `sagemaker-runtime` API signs as `sagemaker`). Required when
    /// `auth_type` is `sigv4`, unless the transport supplies the scope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aws_service: Option<String>,
    /// Endpoint-level extra body fields.
    pub extra: Option<Map<String, Value>>,
}

impl fmt::Debug for EndpointConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // `from_raw` copies the authored URL, template, and extra values
        // verbatim, so the same defensive redaction the raw form applies must
        // hold here: prepared endpoint impls retain an `EndpointConfig` and
        // derive `Debug` over it.
        let secrets = configured_secret_values(
            &self.api_key,
            &self.headers,
            &self.sensitive_header_names,
            &self.restored_secret_values,
        );
        formatter
            .debug_struct("EndpointConfig")
            .field("endpoint_type", &self.endpoint_type)
            .field("urls", &redacted_urls(&self.urls, &secrets))
            .field("path", &redacted_path(&self.path, &secrets))
            .field("reset_kv_cache", &self.reset_kv_cache)
            .field("server_profiler", &self.server_profiler)
            .field("streaming", &self.streaming)
            .field("request_content_type", &self.request_content_type)
            .field("template", &redacted_template(&self.template, &secrets))
            .field(
                "response_field",
                &redacted_response_field(&self.response_field, &secrets),
            )
            .field(
                "readiness_path",
                &redacted_path(&self.readiness_path, &secrets),
            )
            .field("timeout_seconds", &self.timeout_seconds)
            .field("polling_interval_seconds", &self.polling_interval_seconds)
            .field("download_video_content", &self.download_video_content)
            .field("wait_for_model_timeout", &self.wait_for_model_timeout)
            .field("wait_for_model_interval", &self.wait_for_model_interval)
            .field("wait_for_model_mode", &self.wait_for_model_mode)
            .field(
                "wait_for_model_interval_set",
                &self.wait_for_model_interval_set,
            )
            .field("wait_for_model_mode_set", &self.wait_for_model_mode_set)
            .field("use_legacy_max_tokens", &self.use_legacy_max_tokens)
            .field("use_server_token_count", &self.use_server_token_count)
            .field("per_chunk_usage", &self.per_chunk_usage)
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .field("has_api_key", &self.api_key.is_some())
            .field(
                "has_restored_secret_values",
                &!self.restored_secret_values.is_empty(),
            )
            .field("auth_type", &self.auth_type)
            .field("aws_region", &self.aws_region)
            .field("aws_profile", &self.aws_profile)
            .field("aws_service", &self.aws_service)
            .field("extra", &redacted_extra(&self.extra, &secrets))
            .finish()
    }
}

impl Default for EndpointConfig {
    fn default() -> Self {
        Self::from_raw(EndpointType::Chat, RawEndpointConfig::default())
    }
}

impl From<&EndpointConfig> for RawEndpointConfig {
    fn from(config: &EndpointConfig) -> Self {
        Self {
            urls: config.urls.clone(),
            path: config.path.clone(),
            reset_kv_cache: config.reset_kv_cache.clone(),
            server_profiler: config.server_profiler.clone(),
            sagemaker: config.sagemaker.clone(),
            streaming: config.streaming,
            allow_empty_content: config.allow_empty_content,
            request_content_type: config.request_content_type,
            template: config.template.clone(),
            response_field: config.response_field.clone(),
            readiness_path: config.readiness_path.clone(),
            timeout_seconds: config.timeout_seconds,
            polling_interval_seconds: config.polling_interval_seconds,
            download_video_content: config.download_video_content,
            wait_for_model_timeout: config.wait_for_model_timeout,
            wait_for_model_interval: config.wait_for_model_interval,
            wait_for_model_mode: config.wait_for_model_mode.clone(),
            wait_for_model_interval_set: config.wait_for_model_interval_set,
            wait_for_model_mode_set: config.wait_for_model_mode_set,
            use_legacy_max_tokens: config.use_legacy_max_tokens,
            use_server_token_count: config.use_server_token_count,
            per_chunk_usage: config.per_chunk_usage,
            headers: config.headers.clone(),
            sensitive_header_names: config.sensitive_header_names.clone(),
            restored_secret_values: config.restored_secret_values.clone(),
            api_key: config.api_key.clone(),
            auth_type: config.auth_type,
            aws_region: config.aws_region.clone(),
            aws_profile: config.aws_profile.clone(),
            aws_service: config.aws_service.clone(),
            extra: config.extra.clone(),
            system_prompt_list_separator: SystemPromptListSeparator::default(),
        }
    }
}

impl From<EndpointConfig> for RawEndpointConfig {
    fn from(config: EndpointConfig) -> Self {
        Self {
            urls: config.urls,
            path: config.path,
            reset_kv_cache: config.reset_kv_cache,
            server_profiler: config.server_profiler,
            sagemaker: config.sagemaker,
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
            wait_for_model_interval_set: config.wait_for_model_interval_set,
            wait_for_model_mode_set: config.wait_for_model_mode_set,
            use_legacy_max_tokens: config.use_legacy_max_tokens,
            use_server_token_count: config.use_server_token_count,
            per_chunk_usage: config.per_chunk_usage,
            headers: config.headers,
            sensitive_header_names: config.sensitive_header_names,
            restored_secret_values: config.restored_secret_values,
            api_key: config.api_key,
            auth_type: config.auth_type,
            aws_region: config.aws_region,
            aws_profile: config.aws_profile,
            aws_service: config.aws_service,
            extra: config.extra,
            system_prompt_list_separator: SystemPromptListSeparator::default(),
        }
    }
}

impl EndpointConfig {
    /// Exact runtime secret provenance for diagnostic and artifact boundaries.
    pub fn secret_values(&self) -> crate::model::exchange::redact::SecretValues {
        configured_secret_values(
            &self.api_key,
            &self.headers,
            &self.sensitive_header_names,
            &self.restored_secret_values,
        )
    }
    /// Construct the protocol-v1 compatibility shape from identity-free policy.
    pub fn from_raw(endpoint_type: EndpointType, raw: RawEndpointConfig) -> Self {
        Self {
            endpoint_type,
            urls: raw.urls,
            path: raw.path,
            reset_kv_cache: raw.reset_kv_cache,
            server_profiler: raw.server_profiler,
            sagemaker: raw.sagemaker,
            streaming: raw.streaming,
            allow_empty_content: raw.allow_empty_content,
            request_content_type: raw.request_content_type,
            template: raw.template,
            response_field: raw.response_field,
            readiness_path: raw.readiness_path,
            timeout_seconds: raw.timeout_seconds,
            polling_interval_seconds: raw.polling_interval_seconds,
            download_video_content: raw.download_video_content,
            wait_for_model_timeout: raw.wait_for_model_timeout,
            wait_for_model_interval: raw.wait_for_model_interval,
            wait_for_model_mode: raw.wait_for_model_mode,
            wait_for_model_interval_set: raw.wait_for_model_interval_set,
            wait_for_model_mode_set: raw.wait_for_model_mode_set,
            use_legacy_max_tokens: raw.use_legacy_max_tokens,
            use_server_token_count: raw.use_server_token_count,
            per_chunk_usage: raw.per_chunk_usage,
            headers: raw.headers,
            sensitive_header_names: raw.sensitive_header_names,
            restored_secret_values: raw.restored_secret_values,
            api_key: raw.api_key,
            auth_type: raw.auth_type,
            aws_region: raw.aws_region,
            aws_profile: raw.aws_profile,
            aws_service: raw.aws_service,
            extra: raw.extra,
        }
    }

    pub(crate) fn validate_for_v1_descriptor(
        self,
        descriptor: &EndpointDescriptor,
    ) -> EndpointResult<Self> {
        let endpoint_type = self.endpoint_type;
        let raw = RawEndpointConfig::from(self).validate_against(
            descriptor.supports_streaming,
            descriptor.requires_form_data,
            endpoint_type.canonical_id(),
            endpoint_type == EndpointType::Template,
        )?;
        Ok(Self::from_raw(endpoint_type, raw))
    }
}

impl RawEndpointConfig {
    /// Exact runtime secret provenance for diagnostic and artifact boundaries.
    pub fn secret_values(&self) -> crate::model::exchange::redact::SecretValues {
        configured_secret_values(
            &self.api_key,
            &self.headers,
            &self.sensitive_header_names,
            &self.restored_secret_values,
        )
    }
    /// Union independently restored exact secret provenance into this config.
    ///
    /// Used where execution rederives credential slots privately (never over
    /// the wire) after the authored config was already validated; union
    /// semantics keep both the restored values and any earlier layer.
    pub fn merge_restored_secret_values(
        &mut self,
        values: &crate::model::exchange::redact::SecretValues,
    ) {
        self.restored_secret_values = self.restored_secret_values.union(values);
    }
    pub(crate) fn validate_for_descriptor(
        self,
        descriptor: &EndpointDescriptor,
    ) -> EndpointResult<Self> {
        self.validate_against(
            descriptor.supports_streaming,
            descriptor.requires_form_data,
            descriptor.id,
            false,
        )
    }

    fn validate_against(
        mut self,
        supports_streaming: bool,
        requires_form_data: bool,
        endpoint_id: &str,
        require_template: bool,
    ) -> EndpointResult<Self> {
        if self.auth_type == Some(EndpointAuthType::Bearer)
            && (endpoint_id != "messages"
                || self
                    .api_key
                    .as_deref()
                    .is_none_or(|token| token.trim().is_empty()))
        {
            return Err(EndpointError::InvalidConfig(
                "endpoint.auth_type bearer requires a Messages endpoint and a nonempty runtime credential".into(),
            ));
        }
        if self.streaming && !supports_streaming {
            self.streaming = false;
            warn_streaming_unsupported_once(endpoint_id);
        }
        if self.per_chunk_usage && !self.use_server_token_count {
            return Err(EndpointError::InvalidConfig(
                "--per-chunk-usage requires --use-server-token-count".to_string(),
            ));
        }
        if self.per_chunk_usage && endpoint_id != "chat" {
            return Err(EndpointError::InvalidConfig(
                "--per-chunk-usage requires endpoint type 'chat'".to_string(),
            ));
        }
        if self.per_chunk_usage && !self.streaming {
            return Err(EndpointError::InvalidConfig(
                "--per-chunk-usage requires --streaming".to_string(),
            ));
        }
        let store_is_truthy = self
            .extra
            .as_ref()
            .and_then(|extra| extra.get("store"))
            .is_some_and(is_truthy_flag);
        if endpoint_id == "responses" && store_is_truthy && !self.use_server_token_count {
            return Err(EndpointError::InvalidConfig(
                "Responses endpoint with --extra-inputs store:true enables \
                 previous_response_id chaining, which sends only the newest turn \
                 on the wire; client-side Input Sequence Length would undercount \
                 the server-side prompt. Add --use-server-token-count so ISL comes \
                 from the server's usage.prompt_tokens, or remove store:true."
                    .to_string(),
            ));
        }
        for url in &self.urls {
            validate_url(url)?;
        }
        if let Some(path) = &self.path
            && !path.starts_with('/')
        {
            return Err(EndpointError::InvalidConfig(
                "endpoint.path must start with a leading slash".to_string(),
            ));
        }
        if let Some(path) = &self.readiness_path {
            validate_origin_relative_path(path, "endpoint.readiness_path")?;
        }
        if let Some(config) = &self.reset_kv_cache {
            validate_control_hook_timeout(
                config.timeout_seconds,
                "endpoint.reset_kv_cache.timeout_seconds",
            )?;
            if let Some(path) = &config.path {
                validate_origin_relative_path(path, "endpoint.reset_kv_cache.path")?;
            }
        }
        if let Some(config) = &self.server_profiler {
            if let Some(urls) = &config.urls {
                validate_server_profiler_urls(urls)
                    .map_err(|error| EndpointError::InvalidConfig(error.to_string()))?;
            }
            validate_control_hook_timeout(
                config.timeout_seconds,
                "endpoint.server_profiler.timeout_seconds",
            )?;
            if let Some(path) = &config.start_path {
                validate_origin_relative_path(path, "endpoint.server_profiler.start_path")?;
            }
            if let Some(path) = &config.stop_path {
                validate_origin_relative_path(path, "endpoint.server_profiler.stop_path")?;
            }
        }
        if endpoint_id == "template"
            && self
                .extra
                .as_ref()
                .and_then(|extra| extra.get("response_field"))
                .is_some_and(|value| !value.is_string())
        {
            return Err(EndpointError::InvalidConfig(
                "endpoint.extra.response_field must be a string for template endpoints; \
                 use a string JMESPath selector or remove response_field for auto-detection"
                    .to_string(),
            ));
        }
        if endpoint_id == "template"
            && let Some(value) = self
                .extra
                .as_ref()
                .and_then(|extra| extra.get("payload_template"))
                .filter(|value| !value.is_string())
        {
            let kind = match value {
                Value::Null => "null",
                Value::Bool(_) => "boolean",
                Value::Number(_) => "number",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            };
            return Err(EndpointError::InvalidConfig(format!(
                "endpoint.extra.payload_template must be a string for template endpoints, got {kind}; \
                 use an inline template body, file path, or named template"
            )));
        }
        let legacy_template = self
            .extra
            .as_ref()
            .and_then(|extra| extra.get("payload_template"))
            .and_then(Value::as_str);
        if require_template && self.template.is_none() && legacy_template.is_none() {
            return Err(EndpointError::InvalidConfig(
                "template or extra.payload_template is required when endpoint type is 'template'"
                    .to_string(),
            ));
        }
        if !self.timeout_seconds.is_finite() || self.timeout_seconds < 0.0 {
            return Err(EndpointError::InvalidConfig(
                "timeout_seconds must be finite and non-negative".to_string(),
            ));
        }
        if !self.polling_interval_seconds.is_finite()
            || !(0.001..=10.0).contains(&self.polling_interval_seconds)
        {
            return Err(EndpointError::InvalidConfig(
                "polling_interval_seconds must be finite and between 0.001 and 10 seconds"
                    .to_string(),
            ));
        }
        if self.wait_for_model_timeout <= 0.0 {
            let mut flags = Vec::new();
            if self.wait_for_model_interval_set && self.wait_for_model_interval != 5.0 {
                flags.push("--wait-for-model-interval");
            }
            if self.wait_for_model_mode_set && self.wait_for_model_mode != "inference" {
                flags.push("--wait-for-model-mode");
            }
            if !flags.is_empty() {
                return Err(EndpointError::InvalidConfig(format!(
                    "{} has no effect unless --wait-for-model-timeout is set to a positive value",
                    flags.join(", ")
                )));
            }
        }
        match self.request_content_type {
            None if requires_form_data => {
                self.request_content_type = Some(RequestContentType::MultipartFormData);
            }
            None => {}
            Some(RequestContentType::ApplicationJson) if requires_form_data => {
                return Err(EndpointError::InvalidConfig(format!(
                    "endpoint {endpoint_id:?} requires multipart/form-data; application/json is not supported"
                )));
            }
            Some(RequestContentType::ApplicationJson) => {}
            Some(RequestContentType::MultipartFormData) if !requires_form_data => {
                return Err(EndpointError::InvalidConfig(format!(
                    "request_content_type=multipart_form_data is only supported for endpoints that accept form-data; endpoint {endpoint_id:?} does not"
                )));
            }
            Some(RequestContentType::MultipartFormData) => {}
        }
        self.validate_sigv4_auth()?;
        Ok(self)
    }

    /// Fail-closed AWS SigV4 rules at the engine boundary.
    ///
    /// `crate::config::validate` runs the cross-section rules (including the
    /// transport check) on the typed model for CLI-authored runs; this layer
    /// repeats the endpoint-local rules so protocol-v2 endpoint profiles —
    /// readiness probes and control hooks, which never pass through the typed
    /// config validator — fail closed as well.
    fn validate_sigv4_auth(&self) -> EndpointResult<()> {
        if self.auth_type != Some(EndpointAuthType::Sigv4) {
            let mut fields = Vec::new();
            if self.aws_region.is_some() {
                fields.push("endpoint.aws_region");
            }
            if self.aws_profile.is_some() {
                fields.push("endpoint.aws_profile");
            }
            if self.aws_service.is_some() {
                fields.push("endpoint.aws_service");
            }
            if !fields.is_empty() {
                return Err(EndpointError::InvalidConfig(format!(
                    "{} have no effect unless endpoint.auth_type is \"sigv4\"",
                    fields.join(", ")
                )));
            }
            return Ok(());
        }
        if self
            .aws_region
            .as_deref()
            .is_none_or(|region| region.trim().is_empty())
        {
            return Err(EndpointError::InvalidConfig(
                "endpoint.aws_region is required when endpoint.auth_type is \"sigv4\"".to_string(),
            ));
        }
        // The SageMaker transport derives the signing scope from the
        // transport (the `sagemaker-runtime` API signs as `sagemaker`), so an
        // authored `aws_service` is optional when the endpoint carries the
        // sagemaker routing group. An authored value is the credential scope
        // verbatim, so any legal signing name is accepted; the oracle's
        // `_validate_sigv4_auth` likewise rejects only a missing one. The
        // signer's character rule and the transport's derived scope are
        // enforced here too, so a wrong scope fails at config time instead of
        // as a signature mismatch on every request.
        let authored_service = self
            .aws_service
            .as_deref()
            .filter(|service| !service.trim().is_empty());
        let has_service = authored_service.is_some() || self.sagemaker.is_some();
        if !has_service {
            return Err(EndpointError::InvalidConfig(
                "endpoint.aws_service is required when endpoint.auth_type is \"sigv4\"".to_string(),
            ));
        }
        if let Some(service) = authored_service {
            if !crate::config::validate::is_valid_sigv4_service(service) {
                return Err(EndpointError::InvalidConfig(format!(
                    "endpoint.aws_service {service:?} is not a valid AWS signing name; it must \
                     contain only lowercase ASCII letters, digits, and '-'"
                )));
            }
            if self.sagemaker.is_some() && service != "sagemaker" {
                return Err(EndpointError::InvalidConfig(format!(
                    "endpoint.aws_service {service:?} conflicts with the sagemaker routing \
                     group, which signs its requests in the \"sagemaker\" scope; omit \
                     aws_service or set it to \"sagemaker\""
                )));
            }
        }
        if self.request_content_type == Some(RequestContentType::MultipartFormData) {
            return Err(EndpointError::InvalidConfig(
                "endpoint.auth_type \"sigv4\" does not support multipart/form-data request \
                 bodies"
                    .to_string(),
            ));
        }
        let mut cleartext_hosts = Vec::new();
        for raw in &self.urls {
            // validate_url has already accepted every entry by this point.
            let Ok(parsed) = Url::parse(raw) else {
                continue;
            };
            if !parsed.username().is_empty() || parsed.password().is_some() {
                return Err(EndpointError::InvalidConfig(format!(
                    "endpoint.auth_type \"sigv4\" forbids userinfo in endpoint URLs; \
                     offending URL: {raw:?}"
                )));
            }
            if parsed.scheme() == "https" {
                continue;
            }
            // Cleartext HTTP is allowed only for an exact loopback host; mirrors
            // the transport's signed-URL rule so invalid intent fails at
            // configuration time instead of first request.
            if parsed.scheme() == "http"
                && crate::fsio::net::is_sigv4_cleartext_loopback_url(&parsed)
            {
                continue;
            }
            cleartext_hosts.push(raw.clone());
        }
        if !cleartext_hosts.is_empty() {
            return Err(EndpointError::InvalidConfig(format!(
                "endpoint.auth_type \"sigv4\" requires HTTPS for every endpoint URL except \
                 exact loopback hosts; cleartext remote URLs: {}",
                cleartext_hosts.join(", ")
            )));
        }
        // Mirrors RESERVED_HEADERS in crate::transport_http_wire::sigv4 —
        // validation rejects authored headers the signer owns, so the two
        // lists must change together.
        let reserved = ["authorization", "x-amz-date", "x-amz-security-token"];
        let owned: Vec<&str> = self
            .headers
            .keys()
            .map(String::as_str)
            .filter(|name| reserved.contains(&name.to_ascii_lowercase().as_str()))
            .collect();
        if !owned.is_empty() {
            return Err(EndpointError::InvalidConfig(format!(
                "endpoint.headers must not set reserved SigV4 headers ({}); the signer \
                 owns them and refuses to overwrite them",
                owned.join(", ")
            )));
        }
        Ok(())
    }
}

/// Validated endpoint policy bound to one selected endpoint factory.
///
/// Fields remain private so callers cannot assemble an adapter/config pair by
/// struct literal. The frozen registry is the only constructor.
#[derive(Clone, PartialEq)]
pub struct EffectiveEndpointConfig {
    inner: RawEndpointConfig,
    descriptor: &'static EndpointDescriptor,
}

impl EffectiveEndpointConfig {
    pub(crate) fn from_validated(
        inner: RawEndpointConfig,
        descriptor: &'static EndpointDescriptor,
    ) -> Self {
        Self { inner, descriptor }
    }

    /// Descriptor selected and validated by the frozen endpoint registry.
    pub const fn descriptor(&self) -> &'static EndpointDescriptor {
        self.descriptor
    }
    /// Borrow validated identity-free endpoint policy.
    pub fn as_raw(&self) -> &RawEndpointConfig {
        &self.inner
    }

    /// Clone validated identity-free endpoint policy.
    pub fn to_raw(&self) -> RawEndpointConfig {
        self.inner.clone()
    }

    /// Effective streaming policy after descriptor normalization.
    pub const fn streaming(&self) -> bool {
        self.inner.streaming
    }

    /// Effective request content type after descriptor normalization.
    pub const fn request_content_type(&self) -> Option<RequestContentType> {
        self.inner.request_content_type
    }
}

impl fmt::Debug for EffectiveEndpointConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("EffectiveEndpointConfig")
            .field(&self.inner)
            .finish()
    }
}

/// Whether a config/extra value represents a truthy boolean flag.
///
/// `--extra-inputs` values may arrive as a real bool or as a string (e.g.
/// `store:true`), so accept `true` and case-insensitive `"true"`. Mirrors
/// Python's `aiperf.common.utils.is_truthy_flag`.
fn is_truthy_flag(value: &Value) -> bool {
    match value {
        Value::Bool(b) => *b,
        Value::String(s) => s.trim().eq_ignore_ascii_case("true"),
        _ => false,
    }
}

/// Engine-side endpoint URL check: the shared boundary rule
/// ([`crate::model::exchange::endpoint::validate_endpoint_url`]) with this layer's
/// message policy, which echoes the authored value (the config layer's
/// diagnostics never do). An unparseable port reports the oracle's
/// invalid-port message rather than the parser-failure fallback.
fn validate_url(raw: &str) -> EndpointResult<()> {
    use crate::model::exchange::endpoint::EndpointUrlError;
    use crate::model::exchange::endpoint::validate_endpoint_url;
    validate_endpoint_url(raw).map_err(|error| {
        let message = match error {
            EndpointUrlError::SurroundingWhitespace => {
                format!("URL {raw:?} has leading or trailing whitespace")
            }
            EndpointUrlError::EmbeddedWhitespace => {
                format!("URL {raw:?} contains whitespace")
            }
            EndpointUrlError::MissingSchemeOrHost => {
                format!(
                    "URL {raw:?} is missing scheme or host. Expected an http(s), ws(s), or grpc(s) URL."
                )
            }
            EndpointUrlError::UnsupportedScheme(scheme) => {
                format!(
                    "URL {raw:?} has unsupported scheme {scheme:?}. Expected 'http', 'https', 'ws', 'wss', 'grpc', or 'grpcs'."
                )
            }
            EndpointUrlError::InvalidPort => {
                format!(
                    "URL {raw:?} has an invalid port. Ports must be integers in the range 1..65535."
                )
            }
            EndpointUrlError::PortOutOfRange(port) => {
                format!("URL {raw:?} has port {port} outside the valid range 1..65535.")
            }
        };
        EndpointError::InvalidConfig(message)
    })
}

fn validate_control_hook_timeout(value: Option<f64>, field: &str) -> EndpointResult<()> {
    if let Some(value) = value
        && (!value.is_finite() || value < 0.0)
    {
        return Err(EndpointError::InvalidConfig(format!(
            "{field} must be finite and non-negative"
        )));
    }
    Ok(())
}

fn validate_origin_relative_path(raw: &str, field: &str) -> EndpointResult<()> {
    if raw != raw.trim() {
        return Err(EndpointError::InvalidConfig(format!(
            "{field} must not have leading or trailing whitespace"
        )));
    }
    if raw.chars().any(char::is_whitespace) {
        return Err(EndpointError::InvalidConfig(format!(
            "{field} must not contain whitespace"
        )));
    }
    if !raw.starts_with('/') || raw.starts_with("//") || raw.contains("://") {
        return Err(EndpointError::InvalidConfig(format!(
            "{field} must be an origin-relative path beginning with '/'"
        )));
    }
    Ok(())
}

/// Warns once per endpoint type per process that requested streaming was
/// disabled. Validation can run several times for one endpoint, and the
/// endpoints contract promises a single warning for each type.
///
/// Call only for an authored or selected streaming request, not while preparing
/// an unused speculative variant of an endpoint binding.
pub fn warn_streaming_unsupported_once(endpoint_id: &str) {
    if mark_streaming_fallback_warned(endpoint_id) {
        tracing::warn!(
            endpoint_type = endpoint_id,
            "endpoint type does not support streaming; continuing with streaming disabled"
        );
    }
}

/// Share the warning scope between typed normalization and endpoint preparation.
pub(crate) fn mark_streaming_fallback_warned(endpoint_id: &str) -> bool {
    use std::collections::BTreeSet;
    use std::sync::{Mutex, OnceLock, PoisonError};

    static WARNED: OnceLock<Mutex<BTreeSet<String>>> = OnceLock::new();
    WARNED
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(endpoint_id.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_streaming_auto_disable_warns_once_per_endpoint() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::raw_streaming_auto_disable_warns_once_per_endpoint"
            ),
            &[],
        ) {
            return;
        }
        #[derive(Clone)]
        struct SharedWriter(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for SharedWriter {
            fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buffer);
                Ok(buffer.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let output = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let writer = std::sync::Arc::clone(&output);
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .without_time()
            .with_max_level(tracing::Level::WARN)
            .with_writer(move || SharedWriter(std::sync::Arc::clone(&writer)))
            .finish();
        tracing::callsite::rebuild_interest_cache();
        tracing::subscriber::with_default(subscriber, || {
            let raw = RawEndpointConfig {
                streaming: true,
                ..RawEndpointConfig::default()
            };
            for _ in 0..2 {
                let validated = raw
                    .clone()
                    .validate_against(false, false, "cohere_rerank", false)
                    .unwrap();
                assert!(!validated.streaming);
            }
        });
        let output = String::from_utf8(output.lock().unwrap().clone()).unwrap();
        assert_eq!(
            output.matches("does not support streaming").count(),
            1,
            "{output}"
        );
        assert!(output.contains("cohere_rerank"), "{output}");
    }

    #[test]
    fn resolved_endpoint_defaults_legacy_max_tokens_when_omitted() {
        let value = serde_json::json!({
            "type": "chat",
            "urls": ["http://127.0.0.1:8000"],
            "streaming": false,
            "timeout_seconds": 60.0,
            "polling_interval_seconds": 0.1,
            "download_video_content": false,
            "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0,
            "wait_for_model_mode": "inference",
            "wait_for_model_interval_set": false,
            "wait_for_model_mode_set": false,
            "use_server_token_count": false,
            "headers": {},
            "extra": null
        });
        let decoded: EndpointConfig = serde_json::from_value(value).expect("decode endpoint");
        assert!(!decoded.use_legacy_max_tokens);
    }

    #[test]
    fn raw_endpoint_config_debug_redacts_url_credentials() {
        let config = RawEndpointConfig {
            urls: vec![
                "https://user:password@example.test/v1".to_string(),
                "https://example.test/v1?api_key=query-secret".to_string(),
            ],
            ..RawEndpointConfig::default()
        };
        let shown = format!("{config:?}");
        assert!(!shown.contains("user:password"), "{shown}");
        assert!(!shown.contains("query-secret"), "{shown}");
        assert!(
            shown.contains("example.test"),
            "the redacted URL keeps its non-credential parts: {shown}"
        );
    }

    #[test]
    fn endpoint_debug_applies_restored_secret_inventory_to_urls() {
        let secret = "tenant/secret value";
        let mut extra = Map::new();
        extra.insert("benign".to_owned(), Value::String(secret.to_owned()));
        let mut raw = RawEndpointConfig {
            urls: vec![
                "https://example.test/tenant%2Fsecret%20value?x=tenant%2Fsecret%20value"
                    .to_string(),
            ],
            path: Some("https://example.test/tenant%2Fsecret%20value".to_owned()),
            reset_kv_cache: Some(ResetKvCacheConfig {
                path: Some("https://example.test/tenant%2Fsecret%20value".to_owned()),
                ..ResetKvCacheConfig::default()
            }),
            server_profiler: Some(ServerProfilerConfig {
                urls: Some(vec![
                    "https://example.test/tenant%2Fsecret%20value".to_owned(),
                ]),
                start_path: Some("tenant/secret value".to_owned()),
                stop_path: Some("tenant/secret value".to_owned()),
                ..ServerProfilerConfig::default()
            }),
            response_field: Some(format!("prefix {secret} suffix")),
            readiness_path: Some("tenant/secret value".to_owned()),
            template: Some(format!("prefix {secret} suffix")),
            extra: Some(extra),
            ..RawEndpointConfig::default()
        };
        raw.merge_restored_secret_values(&crate::model::exchange::redact::SecretValues::new([
            secret.to_owned(),
        ]));
        let typed = EndpointConfig::from_raw(EndpointType::Chat, raw.clone());
        for shown in [format!("{raw:?}"), format!("{typed:?}")] {
            assert!(!shown.contains("tenant/secret value"), "{shown}");
            assert!(!shown.contains("tenant%2Fsecret+value"), "{shown}");
            assert!(!shown.contains("tenant%2Fsecret%20value"), "{shown}");
            assert!(shown.contains("example.test"), "{shown}");
        }
    }

    #[test]
    fn secret_equal_query_and_json_labels_survive_with_benign_values() {
        let secret = "tenant/secret value";
        let mut extra = Map::new();
        extra.insert(secret.to_owned(), Value::String("benign".to_owned()));
        let mut raw = RawEndpointConfig {
            urls: vec!["https://example.test/path?tenant%2Fsecret+value=benign".to_owned()],
            template: Some(r#"{"tenant/secret value":"benign"}"#.to_owned()),
            extra: Some(extra),
            ..RawEndpointConfig::default()
        };
        raw.merge_restored_secret_values(&crate::model::exchange::redact::SecretValues::new([
            secret.to_owned(),
        ]));
        let typed = EndpointConfig::from_raw(EndpointType::Chat, raw.clone());
        for shown in [format!("{raw:?}"), format!("{typed:?}")] {
            assert!(shown.contains("tenant%2Fsecret+value=benign"), "{shown}");
            assert!(shown.contains("tenant/secret value"), "{shown}");
            assert!(shown.contains("benign"), "{shown}");
        }
    }

    #[test]
    fn restored_json_primitives_are_replaced_without_changing_labels() {
        let mut extra = Map::new();
        extra.insert("number".to_owned(), Value::from(123456789));
        extra.insert("benign_bool".to_owned(), Value::Bool(true));
        extra.insert("benign_null".to_owned(), Value::Null);
        let mut raw = RawEndpointConfig {
            template: Some(
                r#"{"number":123456789,"benign_bool":true,"benign_null":null}"#.to_owned(),
            ),
            extra: Some(extra),
            ..RawEndpointConfig::default()
        };
        raw.merge_restored_secret_values(&crate::model::exchange::redact::SecretValues::new([
            "123456789".to_owned(),
            "true".to_owned(),
            "null".to_owned(),
        ]));
        let typed = EndpointConfig::from_raw(EndpointType::Chat, raw.clone());
        for shown in [format!("{raw:?}"), format!("{typed:?}")] {
            assert!(!shown.contains("123456789"), "{shown}");
            assert!(!shown.contains("benign_bool\":true"), "{shown}");
            assert!(!shown.contains("benign_bool\": true"), "{shown}");
            assert!(!shown.contains("benign_null\":null"), "{shown}");
            assert!(!shown.contains("benign_null\": null"), "{shown}");
            assert!(shown.contains("number"), "{shown}");
            assert!(shown.contains("benign_bool"), "{shown}");
            assert!(shown.contains("benign_null"), "{shown}");
        }
    }

    #[test]
    fn endpoint_config_debug_redacts_urls_extra_and_template() {
        let mut extra = Map::new();
        extra.insert(
            "api_key".to_string(),
            Value::String("extra-secret-0123456789".to_string()),
        );
        extra.insert(
            "image_url".to_string(),
            Value::String("https://user:pass@example.test/img?sig=query-secret".to_string()),
        );
        let raw = RawEndpointConfig {
            urls: vec!["https://user:password@example.test/v1".to_string()],
            template: Some(
                r#"{"api_key": "template-secret-0123456789", "model": "m"}"#.to_string(),
            ),
            extra: Some(extra),
            ..RawEndpointConfig::default()
        };

        // `from_raw` copies the authored values verbatim, so both Debug forms
        // must redact them.
        let typed = EndpointConfig::from_raw(EndpointType::Chat, raw.clone());
        for shown in [format!("{raw:?}"), format!("{typed:?}")] {
            for credential in [
                "user:password",
                "user:pass",
                "extra-secret-0123456789",
                "query-secret",
                "template-secret-0123456789",
            ] {
                assert!(!shown.contains(credential), "{credential} leaked: {shown}");
            }
            assert!(shown.contains("<redacted>"), "{shown}");
        }
    }

    #[test]
    fn endpoint_config_debug_fails_closed_on_opaque_template() {
        let raw = RawEndpointConfig {
            template: Some("Authorization: Bearer opaque-secret-0123456789".to_string()),
            ..RawEndpointConfig::default()
        };
        let typed = EndpointConfig::from_raw(EndpointType::Chat, raw.clone());
        for shown in [format!("{raw:?}"), format!("{typed:?}")] {
            assert!(!shown.contains("opaque-secret-0123456789"), "{shown}");
            assert!(shown.contains("<redacted>"), "{shown}");
        }
    }

    #[test]
    fn server_profiler_config_debug_redacts_urls_and_start_body() {
        let config = ServerProfilerConfig {
            urls: Some(vec![
                "https://user:password@example.test/profile".to_string(),
                "https://example.test/profile?api_key=query-secret".to_string(),
            ]),
            start_body: Some(Map::from_iter([(
                "api_key".to_string(),
                Value::String("body-secret-0123456789".to_string()),
            )])),
            ..ServerProfilerConfig::default()
        };
        let shown = format!("{config:?}");
        for credential in ["user:password", "query-secret", "body-secret-0123456789"] {
            assert!(!shown.contains(credential), "{credential} leaked: {shown}");
        }
    }

    #[test]
    fn endpoint_control_hook_paths_must_be_relative() {
        let error = RawEndpointConfig {
            urls: vec!["http://127.0.0.1:8000".to_string()],
            reset_kv_cache: Some(ResetKvCacheConfig {
                path: Some("http://bad.example/reset_prefix_cache".to_string()),
                ..ResetKvCacheConfig::default()
            }),
            ..RawEndpointConfig::default()
        }
        .validate_against(true, false, "chat", false)
        .unwrap_err()
        .to_string();
        assert!(error.contains("relative"), "{error}");
    }

    #[test]
    fn websocket_urls_are_valid_endpoint_targets() {
        for url in ["ws://127.0.0.1:8080", "wss://example.test/v1/realtime"] {
            validate_url(url).expect("WebSocket URL is valid");
        }
    }

    #[test]
    fn responses_store_requires_server_token_count() {
        let mut extra = Map::new();
        extra.insert("store".to_string(), Value::Bool(true));
        let error = RawEndpointConfig {
            urls: vec!["http://127.0.0.1:8000".to_string()],
            use_server_token_count: false,
            extra: Some(extra),
            ..RawEndpointConfig::default()
        }
        .validate_against(true, false, "responses", false)
        .unwrap_err()
        .to_string();
        assert!(error.contains("use-server-token-count"), "{error}");
    }

    #[test]
    fn responses_store_string_true_also_requires_server_token_count() {
        let mut extra = Map::new();
        extra.insert("store".to_string(), Value::String("TRUE".to_string()));
        let error = RawEndpointConfig {
            urls: vec!["http://127.0.0.1:8000".to_string()],
            use_server_token_count: false,
            extra: Some(extra),
            ..RawEndpointConfig::default()
        }
        .validate_against(true, false, "responses", false)
        .unwrap_err()
        .to_string();
        assert!(error.contains("use-server-token-count"), "{error}");
    }

    #[test]
    fn responses_store_with_server_token_count_is_valid() {
        let mut extra = Map::new();
        extra.insert("store".to_string(), Value::Bool(true));
        RawEndpointConfig {
            urls: vec!["http://127.0.0.1:8000".to_string()],
            use_server_token_count: true,
            extra: Some(extra),
            ..RawEndpointConfig::default()
        }
        .validate_against(true, false, "responses", false)
        .expect("store with server token count is valid");
    }

    #[test]
    fn non_responses_endpoint_with_store_is_unaffected() {
        let mut extra = Map::new();
        extra.insert("store".to_string(), Value::Bool(true));
        RawEndpointConfig {
            urls: vec!["http://127.0.0.1:8000".to_string()],
            use_server_token_count: false,
            extra: Some(extra),
            ..RawEndpointConfig::default()
        }
        .validate_against(true, false, "chat", false)
        .expect("non-responses endpoint is unaffected by store flag");
    }

    fn sigv4_raw(urls: &[&str]) -> RawEndpointConfig {
        RawEndpointConfig {
            urls: urls.iter().map(|url| url.to_string()).collect(),
            auth_type: Some(EndpointAuthType::Sigv4),
            aws_region: Some("us-east-1".to_string()),
            aws_service: Some("sagemaker".to_string()),
            ..RawEndpointConfig::default()
        }
    }

    #[test]
    fn aws_options_without_sigv4_are_rejected() {
        let error = RawEndpointConfig {
            urls: vec!["http://127.0.0.1:8000".to_string()],
            aws_region: Some("us-east-1".to_string()),
            aws_profile: Some("bench".to_string()),
            ..RawEndpointConfig::default()
        }
        .validate_against(true, false, "chat", false)
        .unwrap_err()
        .to_string();
        assert!(error.contains("endpoint.aws_region"), "{error}");
        assert!(error.contains("endpoint.aws_profile"), "{error}");
        assert!(error.contains("auth_type"), "{error}");
    }

    #[test]
    fn sigv4_requires_region_and_service() {
        for (region, service, field) in [
            (None, Some("sagemaker"), "endpoint.aws_region"),
            (Some("  "), Some("sagemaker"), "endpoint.aws_region"),
            (Some("us-east-1"), None, "endpoint.aws_service"),
            (Some("us-east-1"), Some(""), "endpoint.aws_service"),
        ] {
            let error = RawEndpointConfig {
                auth_type: Some(EndpointAuthType::Sigv4),
                aws_region: region.map(str::to_string),
                aws_service: service.map(str::to_string),
                ..sigv4_raw(&["https://runtime.sagemaker.us-east-1.amazonaws.com"])
            }
            .validate_against(true, false, "chat", false)
            .unwrap_err()
            .to_string();
            assert!(error.contains(field), "{field}: {error}");
        }
    }

    /// Any non-empty signing name is a valid credential scope, so a Bedrock or
    /// API Gateway endpoint validates; only a missing name is rejected (the
    /// oracle's `_validate_sigv4_auth` rejects only that).
    #[test]
    fn sigv4_accepts_any_signing_service() {
        for (service, url) in [
            ("bedrock", "https://bedrock-runtime.us-east-1.amazonaws.com"),
            (
                "execute-api",
                "https://abc123.execute-api.us-east-1.amazonaws.com",
            ),
            (
                "sagemaker",
                "https://runtime.sagemaker.us-east-1.amazonaws.com",
            ),
        ] {
            RawEndpointConfig {
                aws_service: Some(service.to_string()),
                ..sigv4_raw(&[url])
            }
            .validate_against(true, false, "chat", false)
            .unwrap_or_else(|error| {
                panic!("endpoint.aws_service {service:?} must be accepted: {error}")
            });
        }
    }

    #[test]
    fn sigv4_rejects_a_malformed_signing_name() {
        for service in ["Bedrock", " bedrock", "bedrock/x", "bedrock_runtime"] {
            let error = RawEndpointConfig {
                aws_service: Some(service.to_string()),
                ..sigv4_raw(&["https://bedrock-runtime.us-east-1.amazonaws.com"])
            }
            .validate_against(true, false, "chat", false)
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("is not a valid AWS signing name"),
                "endpoint.aws_service {service:?} must be refused: {error}"
            );
        }
    }

    #[test]
    fn sagemaker_routing_rejects_a_conflicting_signing_name() {
        let routing = crate::model::exchange::endpoint::SageMakerRouting {
            endpoint_name: Some("bench".to_string()),
            ..Default::default()
        };
        let error = RawEndpointConfig {
            aws_service: Some("bedrock".to_string()),
            sagemaker: Some(routing.clone()),
            ..sigv4_raw(&["https://runtime.sagemaker.us-east-1.amazonaws.com"])
        }
        .validate_against(true, false, "chat", false)
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("conflicts with the sagemaker routing group"),
            "{error}"
        );

        // An omitted, blank, or explicit "sagemaker" scope agrees with the
        // routing group's derived scope.
        for service in [None, Some(""), Some("sagemaker")] {
            RawEndpointConfig {
                aws_service: service.map(str::to_string),
                sagemaker: Some(routing.clone()),
                ..sigv4_raw(&["https://runtime.sagemaker.us-east-1.amazonaws.com"])
            }
            .validate_against(true, false, "chat", false)
            .unwrap_or_else(|error| panic!("aws_service {service:?} must be accepted: {error}"));
        }
    }

    #[test]
    fn sigv4_rejects_multipart_bodies() {
        let error = RawEndpointConfig {
            request_content_type: Some(RequestContentType::MultipartFormData),
            ..sigv4_raw(&["https://runtime.sagemaker.us-east-1.amazonaws.com"])
        }
        .validate_against(true, true, "huggingface_tei", false)
        .unwrap_err()
        .to_string();
        assert!(error.contains("multipart/form-data"), "{error}");
    }

    #[test]
    fn sigv4_rejects_cleartext_remote_urls_but_allows_loopback() {
        let error = sigv4_raw(&[
            "https://runtime.sagemaker.us-east-1.amazonaws.com",
            "http://sagemaker.internal:8080/invoke",
        ])
        .validate_against(true, false, "chat", false)
        .unwrap_err()
        .to_string();
        assert!(error.contains("HTTPS"), "{error}");
        assert!(error.contains("sagemaker.internal"), "{error}");

        for url in [
            "http://127.0.0.1:8000/invocations",
            "http://[::1]:8000/invocations",
            "http://[::ffff:127.0.0.1]:8000/invocations",
            "http://localhost:8000/invocations",
            "https://runtime.sagemaker.us-east-1.amazonaws.com",
        ] {
            sigv4_raw(&[url])
                .validate_against(true, false, "chat", false)
                .unwrap_or_else(|error| panic!("{url} must be signable: {error}"));
        }
    }

    #[test]
    fn sigv4_rejects_url_userinfo() {
        let error = sigv4_raw(&["https://key:secret@runtime.sagemaker.us-east-1.amazonaws.com"])
            .validate_against(true, false, "chat", false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("userinfo"), "{error}");
    }

    #[test]
    fn sigv4_rejects_authored_reserved_headers() {
        for name in ["Authorization", "X-Amz-Date", "x-amz-security-token"] {
            let mut headers = crate::model::exchange::headers::HeaderList::new();
            headers.insert(name.to_string(), "value".to_string());
            let error = RawEndpointConfig {
                headers,
                ..sigv4_raw(&["https://runtime.sagemaker.us-east-1.amazonaws.com"])
            }
            .validate_against(true, false, "chat", false)
            .unwrap_err()
            .to_string();
            assert!(error.contains("reserved SigV4 headers"), "{name}: {error}");
            assert!(error.contains(name), "{name}: {error}");
        }
    }

    #[test]
    fn sigv4_intent_round_trips_through_endpoint_config() {
        let raw = sigv4_raw(&["https://runtime.sagemaker.us-east-1.amazonaws.com"])
            .validate_against(true, false, "chat", false)
            .expect("valid sigv4 config");
        let typed = EndpointConfig::from_raw(EndpointType::Chat, raw.clone());
        let back = RawEndpointConfig::from(&typed);
        assert_eq!(back.auth_type, Some(EndpointAuthType::Sigv4));
        assert_eq!(back.aws_region.as_deref(), Some("us-east-1"));
        assert_eq!(back.aws_service.as_deref(), Some("sagemaker"));
        let encoded = serde_json::to_value(&back).expect("encode");
        assert_eq!(encoded["auth_type"], serde_json::json!("sigv4"));
        assert_eq!(encoded["aws_region"], serde_json::json!("us-east-1"));
    }

    #[test]
    fn restored_secret_values_union_into_provenance_and_survive_conversions() {
        // A secret delivered independently of the authored config: the header
        // name is deliberately benign, so name-based recollection cannot find
        // it; only the exact restored value can redact it.
        let canary = "tenant-canary-benign-header-0123456789";
        let mut headers = crate::model::exchange::headers::HeaderList::new();
        headers.insert("x-tenant".to_string(), canary.to_string());
        let mut raw = RawEndpointConfig {
            headers,
            ..RawEndpointConfig::default()
        };
        raw.merge_restored_secret_values(&crate::model::exchange::redact::SecretValues::new([
            canary.to_string(),
        ]));
        let provenance = raw.secret_values();
        assert!(provenance.contains_text(canary));
        // The value survives the EndpointConfig round trip that protocol-v1
        // descriptor validation performs.
        let typed = EndpointConfig::from_raw(EndpointType::Chat, raw.clone());
        assert!(typed.secret_values().contains_text(canary));
        let back = RawEndpointConfig::from(&typed);
        assert!(back.secret_values().contains_text(canary));
        assert_eq!(back, raw);
        // Validation mutates policy in place and must not drop provenance.
        let validated = raw
            .clone()
            .validate_against(true, false, "chat", false)
            .expect("valid config");
        assert!(validated.secret_values().contains_text(canary));
    }

    #[test]
    fn restored_secret_values_are_never_serialized_or_printed() {
        let canary = "tenant-canary-serde-0123456789";
        let mut raw = RawEndpointConfig::default();
        raw.merge_restored_secret_values(&crate::model::exchange::redact::SecretValues::new([
            canary.to_string(),
        ]));
        let encoded = serde_json::to_string(&raw).expect("encode raw");
        assert!(!encoded.contains(canary));
        assert!(!format!("{raw:?}").contains(canary));
        let typed = EndpointConfig::from_raw(EndpointType::Chat, raw);
        let encoded = serde_json::to_string(&typed).expect("encode typed");
        assert!(!encoded.contains(canary));
        assert!(!format!("{typed:?}").contains(canary));
    }

    #[test]
    fn restored_secret_values_union_with_name_recollection() {
        let env_header = "env-header-canary-0123456789";
        let restored = "restored-url-canary-0123456789";
        let mut headers = crate::model::exchange::headers::HeaderList::new();
        headers.insert("x-acme-token".to_string(), env_header.to_string());
        let mut raw = RawEndpointConfig {
            headers,
            ..RawEndpointConfig::default()
        };
        raw.sensitive_header_names
            .insert("x-acme-token".to_string());
        raw.merge_restored_secret_values(&crate::model::exchange::redact::SecretValues::new([
            restored.to_string(),
        ]));
        let provenance = raw.secret_values();
        // Both layers are present: the env-backed header recollected by name
        // and the independently restored exact value.
        assert!(provenance.contains_text(env_header));
        assert!(provenance.contains_text(restored));
        // Merging again is idempotent for the provenance set.
        raw.merge_restored_secret_values(&crate::model::exchange::redact::SecretValues::new([
            restored.to_string(),
        ]));
        assert!(raw.secret_values().contains_text(restored));
    }
}
