// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed transport policy.
//!
//! The wire uses a `type`-discriminated union and omits unset optional fields.

use crate::model::exchange::endpoint::WebSocketCorrelation;
use serde::{Deserialize, Deserializer, Serialize};

/// Inline transport selection discriminated by `type`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Transport {
    /// Native HTTP/1.1 or HTTP/2 transport.
    Http,
    /// AWS SageMaker Runtime transport: HTTP with the SageMaker URL and
    /// header overlay (`/endpoints/{name}/invocations[-response-stream]`,
    /// SigV4 signing implied). Selected explicitly or derived from
    /// `endpoint.sagemaker.endpoint_name`; never auto-detected from a URL.
    ///
    /// Serde's `rename_all = "snake_case"` is a naive per-character
    /// transform, so the capital-M `SageMaker` variant would auto-rename to
    /// `"sage_maker"`, not `"sagemaker"` — pinned explicitly.
    #[serde(rename = "sagemaker")]
    SageMaker,
    /// Native gRPC transport (KServe OIP / Riva).
    Grpc,
    /// Lightweight fake execution leaf: analytic-latency synthetic responses,
    /// zero network (fields flat on the transport).
    DryRun(Box<DryRunConfig>),
    /// Native persistent WebSocket transport.
    Websocket(WebSocketTransportConfig),
    /// Plugin-provided transport, identified by plugin-registered ID.
    ///
    /// The `id` selects a transport factory registered by a loaded plugin; the
    /// `parameters` value is passed opaquely to that factory. Static validation
    /// resolves this exact ID against the frozen registry before preparation.
    Plugin {
        /// Plugin-registered transport ID (e.g. `"vendor_test_transport"`).
        #[serde(deserialize_with = "crate::config::plugin_id::deserialize_plugin_id")]
        id: String,
        /// Freeform parameters forwarded to the plugin transport factory.
        #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
        parameters: serde_json::Value,
    },
}

impl Transport {
    /// Canonical wire discriminant id for this transport (the `type` value).
    ///
    /// For built-in transports this matches the serde `rename_all = "snake_case"`
    /// tag and the factory registry key. For the `Plugin` variant the caller
    /// receives `"plugin"` and must consult the `id` field for the actual
    /// plugin-registered factory key.
    pub fn canonical_id(&self) -> &str {
        match self {
            Transport::Http => "http",
            Transport::SageMaker => "sagemaker",
            Transport::Grpc => "grpc",
            Transport::DryRun(_) => "dry_run",
            Transport::Websocket(_) => "websocket",
            Transport::Plugin { .. } => "plugin",
        }
    }

    /// Whether this selects the AWS SageMaker Runtime transport overlay.
    pub fn is_sagemaker(&self) -> bool {
        matches!(self, Transport::SageMaker)
    }

    /// Whether this selects the persistent WebSocket transport.
    pub fn is_websocket(&self) -> bool {
        matches!(self, Transport::Websocket(_))
    }

    /// Whether this is a plugin-provided transport.
    pub fn is_plugin(&self) -> bool {
        matches!(self, Transport::Plugin { .. })
    }
}

/// WebSocket fallback policy.
///
/// An HTTP/SSE fallback is available only when the selected endpoint dialect
/// declares a semantically equivalent operation. The transport default is
/// deliberately closed: a failed WebSocket request must not silently change
/// protocols.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WebSocketFallback {
    /// Require the selected WebSocket dialect to complete the operation.
    #[default]
    Disabled,
    /// Permit a dialect-declared pre-send HTTP/SSE alternative.
    HttpSse,
}

const fn default_websocket_ping_interval_seconds() -> f64 {
    30.0
}

const fn default_websocket_stream_idle_timeout_seconds() -> f64 {
    900.0
}

const fn default_websocket_max_queued_commands() -> usize {
    64
}

const fn default_websocket_max_queued_bytes() -> usize {
    1_048_576
}

const fn default_websocket_max_frame_bytes() -> usize {
    1_048_576
}

const fn default_websocket_max_message_bytes() -> usize {
    8_388_608
}

const fn default_websocket_max_response_bytes() -> usize {
    67_108_864
}

/// Maximum RFC 6455 client frame header plus one maximum control-frame wire.
pub const WEBSOCKET_WRITER_RESERVE_BYTES: usize = 14 + 131;

/// Strict policy for a native WebSocket transport.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WebSocketTransportConfig {
    /// Fallback policy selected before an application message is sent.
    pub fallback: WebSocketFallback,
    /// Interval between application-independent keepalive pings in seconds.
    pub ping_interval_seconds: f64,
    /// Maximum inactive duration for a live response stream in seconds.
    pub stream_idle_timeout_seconds: f64,
    /// Maximum commands retained in the outbound driver queue.
    pub max_queued_commands: usize,
    /// Maximum total application payload bytes retained in the outbound queue.
    pub max_queued_bytes: usize,
    /// Maximum payload size for one WebSocket frame.
    pub max_frame_bytes: usize,
    /// Maximum reassembled WebSocket application-message size.
    pub max_message_bytes: usize,
    /// Maximum cumulative response bytes accepted for one operation.
    pub max_response_bytes: usize,
    /// Override the endpoint-declared reply-correlation mode. `None` keeps the
    /// endpoint's declaration; correlation is never inferred at runtime.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation: Option<WebSocketCorrelation>,
}

/// Invalid WebSocket transport policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum WebSocketTransportConfigError {
    /// A duration is zero, negative, or non-finite.
    #[error("websocket {field} must be finite and positive")]
    InvalidDuration {
        /// Name of the invalid duration field.
        field: &'static str,
    },
    /// A count or byte limit is zero.
    #[error("websocket {field} must be positive")]
    NonPositiveLimit {
        /// Name of the invalid limit field.
        field: &'static str,
    },
    /// The frame limit exceeds the reassembled message limit.
    #[error("websocket max_frame_bytes cannot exceed max_message_bytes")]
    FrameExceedsMessage,
    /// The reassembled message limit exceeds the response limit.
    #[error("websocket max_message_bytes cannot exceed max_response_bytes")]
    MessageExceedsResponse,
    /// The authored payload bound leaves no representable writer overhead.
    #[error("websocket max_queued_bytes leaves no capacity for frame and control overhead")]
    QueueExceedsWriterCapacity,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WebSocketTransportConfigRaw {
    #[serde(default)]
    fallback: WebSocketFallback,
    #[serde(
        default = "default_websocket_ping_interval_seconds",
        deserialize_with = "deserialize_positive_finite_seconds"
    )]
    ping_interval_seconds: f64,
    #[serde(
        default = "default_websocket_stream_idle_timeout_seconds",
        deserialize_with = "deserialize_positive_finite_seconds"
    )]
    stream_idle_timeout_seconds: f64,
    #[serde(
        default = "default_websocket_max_queued_commands",
        deserialize_with = "deserialize_positive_usize"
    )]
    max_queued_commands: usize,
    #[serde(
        default = "default_websocket_max_queued_bytes",
        deserialize_with = "deserialize_positive_usize"
    )]
    max_queued_bytes: usize,
    #[serde(
        default = "default_websocket_max_frame_bytes",
        deserialize_with = "deserialize_positive_usize"
    )]
    max_frame_bytes: usize,
    #[serde(
        default = "default_websocket_max_message_bytes",
        deserialize_with = "deserialize_positive_usize"
    )]
    max_message_bytes: usize,
    #[serde(
        default = "default_websocket_max_response_bytes",
        deserialize_with = "deserialize_positive_usize"
    )]
    max_response_bytes: usize,
    #[serde(default)]
    correlation: Option<WebSocketCorrelation>,
}

impl<'de> Deserialize<'de> for WebSocketTransportConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = WebSocketTransportConfigRaw::deserialize(deserializer)?;
        Self {
            fallback: raw.fallback,
            ping_interval_seconds: raw.ping_interval_seconds,
            stream_idle_timeout_seconds: raw.stream_idle_timeout_seconds,
            max_queued_commands: raw.max_queued_commands,
            max_queued_bytes: raw.max_queued_bytes,
            max_frame_bytes: raw.max_frame_bytes,
            max_message_bytes: raw.max_message_bytes,
            max_response_bytes: raw.max_response_bytes,
            correlation: raw.correlation,
        }
        .validate()
        .map_err(serde::de::Error::custom)
    }
}

fn deserialize_positive_finite_seconds<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: Deserializer<'de>,
{
    let seconds = f64::deserialize(deserializer)?;
    validate_websocket_seconds("duration", seconds).map_err(serde::de::Error::custom)
}

fn validate_websocket_seconds(
    field: &'static str,
    seconds: f64,
) -> Result<f64, WebSocketTransportConfigError> {
    if seconds.is_finite() && seconds > 0.0 {
        Ok(seconds)
    } else {
        Err(WebSocketTransportConfigError::InvalidDuration { field })
    }
}

fn deserialize_positive_usize<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: Deserializer<'de>,
{
    let value = usize::deserialize(deserializer)?;
    validate_websocket_positive_usize("limit", value).map_err(serde::de::Error::custom)
}

fn validate_websocket_positive_usize(
    field: &'static str,
    value: usize,
) -> Result<usize, WebSocketTransportConfigError> {
    if value > 0 {
        Ok(value)
    } else {
        Err(WebSocketTransportConfigError::NonPositiveLimit { field })
    }
}

impl Default for WebSocketTransportConfig {
    fn default() -> Self {
        Self {
            fallback: WebSocketFallback::Disabled,
            ping_interval_seconds: default_websocket_ping_interval_seconds(),
            stream_idle_timeout_seconds: default_websocket_stream_idle_timeout_seconds(),
            max_queued_commands: default_websocket_max_queued_commands(),
            max_queued_bytes: default_websocket_max_queued_bytes(),
            max_frame_bytes: default_websocket_max_frame_bytes(),
            max_message_bytes: default_websocket_max_message_bytes(),
            max_response_bytes: default_websocket_max_response_bytes(),
            correlation: None,
        }
    }
}

impl WebSocketTransportConfig {
    /// Validate the policy shared by every configuration frontend.
    pub fn validate(self) -> Result<Self, WebSocketTransportConfigError> {
        for (field, seconds) in [
            ("ping_interval_seconds", self.ping_interval_seconds),
            (
                "stream_idle_timeout_seconds",
                self.stream_idle_timeout_seconds,
            ),
        ] {
            validate_websocket_seconds(field, seconds)?;
        }
        for (field, value) in [
            ("max_queued_commands", self.max_queued_commands),
            ("max_queued_bytes", self.max_queued_bytes),
            ("max_frame_bytes", self.max_frame_bytes),
            ("max_message_bytes", self.max_message_bytes),
            ("max_response_bytes", self.max_response_bytes),
        ] {
            validate_websocket_positive_usize(field, value)?;
        }
        if self.max_frame_bytes > self.max_message_bytes {
            return Err(WebSocketTransportConfigError::FrameExceedsMessage);
        }
        if self.max_message_bytes > self.max_response_bytes {
            return Err(WebSocketTransportConfigError::MessageExceedsResponse);
        }
        if self
            .max_queued_bytes
            .checked_add(WEBSOCKET_WRITER_RESERVE_BYTES)
            .is_none()
        {
            return Err(WebSocketTransportConfigError::QueueExceedsWriterCapacity);
        }
        Ok(self)
    }
}

/// Analytic latency settings flattened onto the `dry_run` transport.
///
/// The runtime supplies defaults for omitted fields.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DryRunConfig {
    /// Base time-to-first-token in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f64>,
    /// Base inter-token latency in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub itl_ms: Option<f64>,
    /// Prefill cost per input token (ms): `TTFT += this · ISL`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_per_isl_token_ms: Option<f64>,
    /// Super-linear prefill contention (ms per inflight²).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_concurrency_quad_ms: Option<f64>,
    /// Decode cost per output token (ms): `ITL += this · OSL`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub itl_per_osl_token_ms: Option<f64>,
    /// Linear decode contention (ms per inflight).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub itl_concurrency_lin_ms: Option<f64>,
    /// Lognormal TTFT jitter coefficient of variation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_jitter_cv: Option<f64>,
    /// Lognormal ITL jitter coefficient of variation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub itl_jitter_cv: Option<f64>,
    /// Root seed for the per-request jitter draw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Latency model: `linear`, `aiconfigurator_polynomial`, or `recorded`
    /// (reproduce the trace's pre-known api_time as the total response latency).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_model: Option<String>,
    /// KV-cache utilization for the polynomial decode curve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_utilization: Option<f64>,
    /// Clock driver: `sim` (default, deterministic virtual time) or `real`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clock: Option<String>,
    /// Optional single-reactor model of logical AIPerf worker placement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtual_workers: Option<DryRunVirtualWorkersConfig>,
}

/// Logical worker placement configuration for socket-free dry runs.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DryRunVirtualWorkersConfig {
    /// Enable virtual worker placement.
    pub enabled: bool,
    /// Logical worker count; defaults to the authored runtime worker count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<usize>,
    /// Contention input: `global` (default) or `worker_local`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contention_scope: Option<String>,
    /// Optional per-worker analytic latency multipliers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profiles: Vec<DryRunVirtualWorkerProfile>,
}

/// Analytic latency multipliers for one virtual worker.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DryRunVirtualWorkerProfile {
    /// Zero-based virtual worker index.
    pub worker: usize,
    /// TTFT multiplier applied after analytic latency calculation.
    pub ttft_multiplier: f64,
    /// ITL multiplier applied after analytic latency calculation.
    pub itl_multiplier: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_projects_type_only() {
        assert_eq!(
            serde_json::to_value(Transport::Http).unwrap(),
            serde_json::json!({"type": "http"})
        );
    }

    #[test]
    fn sagemaker_projects_type_only() {
        let value = serde_json::json!({"type": "sagemaker"});
        assert_eq!(serde_json::to_value(Transport::SageMaker).unwrap(), value);
        assert!(matches!(
            serde_json::from_value::<Transport>(value).unwrap(),
            Transport::SageMaker
        ));
    }

    #[test]
    fn websocket_transport_defaults_are_strict() {
        let value = serde_json::json!({"type": "websocket"});
        let decoded: Transport = serde_json::from_value(value).unwrap();
        let Transport::Websocket(config) = decoded else {
            panic!("expected websocket transport");
        };

        assert_eq!(config.fallback, WebSocketFallback::Disabled);
        assert_eq!(config.ping_interval_seconds, 30.0);
        assert_eq!(config.stream_idle_timeout_seconds, 900.0);
        assert!(
            serde_json::from_value::<Transport>(serde_json::json!({
                "type": "websocket",
                "unsupported": true,
            }))
            .is_err()
        );
    }

    #[test]
    fn websocket_queue_limit_reserves_wire_overhead_without_overflow() {
        let mut config = WebSocketTransportConfig::default();
        config.max_queued_bytes = usize::MAX;
        config.max_frame_bytes = config.max_message_bytes;

        assert_eq!(
            config.validate(),
            Err(WebSocketTransportConfigError::QueueExceedsWriterCapacity)
        );
    }

    #[test]
    fn unknown_type_is_not_a_wire_variant() {
        assert!(
            serde_json::from_value::<Transport>(serde_json::json!({
                "type": "not_a_transport",
                "mode": "offline",
            }))
            .is_err()
        );
    }

    #[test]
    fn canonical_id_matches_serde_tag() {
        // `canonical_id()` must stay byte-identical to the serialized `type`
        // tag, since the runner keys component selection on it. The sample list
        // alone cannot enforce that: it is hand-maintained. The exhaustive
        // `match` below
        // is the trip-wire — a new variant fails to compile here, so it cannot
        // escape both the accessor and its own test the way `Websocket` did.
        let cases = [
            Transport::Http,
            Transport::SageMaker,
            Transport::Grpc,
            Transport::DryRun(Box::default()),
            Transport::Websocket(WebSocketTransportConfig::default()),
            Transport::Plugin {
                id: "vendor/test:1.0".to_owned(),
                parameters: serde_json::Value::Null,
            },
        ];

        let mut covered = std::collections::BTreeSet::new();
        for transport in &cases {
            let expected = match transport {
                Transport::Http => "http",
                Transport::SageMaker => "sagemaker",
                Transport::Grpc => "grpc",
                Transport::DryRun(_) => "dry_run",
                Transport::Websocket(_) => "websocket",
                Transport::Plugin { .. } => "plugin",
            };
            let wire_tag = serde_json::to_value(transport).unwrap()["type"]
                .as_str()
                .expect("transport serializes with a string `type` tag")
                .to_string();
            assert_eq!(wire_tag, expected, "serde tag drifted for {expected}");
            assert_eq!(
                transport.canonical_id(),
                expected,
                "canonical_id drifted for {expected}"
            );
            covered.insert(expected);
        }

        // The compiler pins the arm count; these pin that every arm actually
        // received a sample, so adding an arm without a sample still fails.
        assert_eq!(covered.len(), cases.len(), "duplicate sample variants");
        assert_eq!(
            covered.len(),
            6,
            "add a sample for the new Transport variant"
        );
    }

    // ---- WebSocketTransportConfig correlation serde -------------------------

    #[test]
    fn websocket_correlation_none_round_trips() {
        let value = serde_json::json!({
            "type": "websocket",
            "correlation": "none"
        });
        let decoded: Transport = serde_json::from_value(value).unwrap();
        let Transport::Websocket(config) = decoded else {
            panic!("expected websocket transport");
        };
        assert_eq!(config.correlation, Some(WebSocketCorrelation::None));
    }

    #[test]
    fn websocket_correlation_marker_round_trips() {
        let value = serde_json::json!({
            "type": "websocket",
            "correlation": "marker"
        });
        let decoded: Transport = serde_json::from_value(value).unwrap();
        let Transport::Websocket(config) = decoded else {
            panic!("expected websocket transport");
        };
        assert_eq!(config.correlation, Some(WebSocketCorrelation::Marker));
    }

    #[test]
    fn websocket_correlation_absent_defaults_to_none_option() {
        let decoded: Transport =
            serde_json::from_value(serde_json::json!({"type": "websocket"})).unwrap();
        let Transport::Websocket(config) = decoded else {
            panic!("expected websocket transport");
        };
        assert_eq!(config.correlation, None);
        // `None` is skipped on serialize, so the field is absent
        let re_encoded = serde_json::to_value(Transport::Websocket(config)).unwrap();
        assert!(!re_encoded.as_object().unwrap().contains_key("correlation"));
    }

    #[test]
    fn websocket_correlation_unknown_value_rejected() {
        let err = serde_json::from_value::<Transport>(serde_json::json!({
            "type": "websocket",
            "correlation": "infer"
        }))
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("marker") || err.contains("none"),
            "expected error to mention valid variants, got: {err}"
        );
    }
}
