// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider-neutral gRPC request policy, dispatch records, errors, and traces.

use std::collections::BTreeMap;
use std::fmt;

use aiperf_core::grpc_protocols::GrpcApplicationRequest;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::trace::diff;
use bytes::Bytes;

/// Worker-local gRPC client policy.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GrpcClientConfig {
    /// Maximum uncompressed inbound protobuf message size.
    pub max_receive_message_size: usize,
    /// Maximum uncompressed outbound protobuf message size.
    pub max_send_message_size: usize,
    /// Maximum Clock time spent establishing a ready channel.
    pub channel_ready_timeout_ns: i64,
    /// Number of additional trials to establish a channel after a
    /// connect-phase failure (the pre-RPC channel dial). Retries apply
    /// only before any RPC is dispatched, so a request the server may have
    /// observed is never re-issued. Channel-ready timeouts, whole-request
    /// timeouts, and every post-send RPC status are never retried. `0` (the
    /// default) makes a single trial. This mirrors
    /// the HTTP transport's `ClientConfig::max_connect_retries`.
    pub max_connect_retries: u32,
    /// Base linear backoff, in Clock-nanoseconds, slept between connect
    /// retries. Retry `n` (1-based) waits `connect_retry_backoff_ns * n`, so
    /// successive waits grow linearly. The sleep is driven through the injected
    /// [`aiperf_core::clock::Clock`] so virtual-time replay stays deterministic.
    /// Non-positive (the default) disables the wait.
    pub connect_retry_backoff_ns: i64,
    /// Optional default whole-request timeout.
    pub total_timeout_ns: Option<i64>,
    /// Record per-message size/timestamp pairs in addition to totals.
    pub trace_chunks: bool,
    /// Verify the server's TLS certificate chain + hostname on `grpcs`. When
    /// `false`, any certificate is accepted (self-signed / untrusted test
    /// servers) — the gRPC equivalent of the HTTP transport's `ssl_verify=false`.
    /// Handshake signatures remain cryptographically verified.
    pub ssl_verify: bool,
    /// Connect over this Unix-domain socket path instead of TCP, mirroring the
    /// HTTP transport's `ClientConfig::uds_path`.
    pub uds_path: Option<String>,
    /// Reach the target through this proxy's `CONNECT` tunnel, mirroring the
    /// HTTP transport's `ClientConfig::proxy`.
    pub proxy: Option<aiperf_core::transport_sdk::proxy::ProxyConfig>,
}

impl Default for GrpcClientConfig {
    fn default() -> Self {
        Self {
            max_receive_message_size: 256 * 1024 * 1024,
            max_send_message_size: 256 * 1024 * 1024,
            channel_ready_timeout_ns: 30_000_000_000,
            max_connect_retries: 0,
            connect_retry_backoff_ns: 0,
            total_timeout_ns: None,
            trace_chunks: true,
            ssl_verify: true,
            uds_path: None,
            proxy: None,
        }
    }
}

/// Per-dispatch gRPC configuration.
#[derive(Clone)]
pub struct GrpcRequestConfig {
    /// Endpoint-owned metadata, normalized to lowercase by the transport.
    pub metadata: BTreeMap<String, String>,
    /// Cancellation delay armed after the RPC future is first submitted.
    pub cancel_after_ns: Option<i64>,
    /// Correlation ID used by sticky channel reuse and metadata.
    pub correlation_id: Option<String>,
    /// Request ID carried in metadata and the dialect protobuf request.
    pub request_id: Option<String>,
    /// Whether this is the final turn in a correlated session.
    pub is_final_turn: bool,
    /// Channel reuse policy.
    pub reuse: ConnectionReuseStrategy,
    /// Selected configured URL index.
    pub url_index: Option<u32>,
    /// Effective model name.
    pub model_name: String,
    /// Whether server streaming is requested.
    pub streaming: bool,
    /// Optional per-request whole-lifecycle timeout override.
    pub total_timeout_ns: Option<i64>,
}

impl fmt::Debug for GrpcRequestConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GrpcRequestConfig")
            .field("metadata_names", &self.metadata.keys().collect::<Vec<_>>())
            .field("cancel_after_ns", &self.cancel_after_ns)
            .field(
                "correlation_id",
                &self.correlation_id.as_deref().map(|_| "<redacted>"),
            )
            .field(
                "request_id",
                &self.request_id.as_deref().map(|_| "<redacted>"),
            )
            .field("is_final_turn", &self.is_final_turn)
            .field("reuse", &self.reuse)
            .field("url_index", &self.url_index)
            .field("model_name", &self.model_name)
            .field("streaming", &self.streaming)
            .field("total_timeout_ns", &self.total_timeout_ns)
            .finish()
    }
}

impl GrpcRequestConfig {
    /// Construct request policy for one model.
    pub fn new(model_name: impl Into<String>) -> Self {
        Self {
            metadata: BTreeMap::new(),
            cancel_after_ns: None,
            correlation_id: None,
            request_id: None,
            is_final_turn: true,
            reuse: ConnectionReuseStrategy::Pooled,
            url_index: None,
            model_name: model_name.into(),
            streaming: false,
            total_timeout_ns: None,
        }
    }

    /// Add one metadata entry.
    pub fn metadata(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(name.into(), value.into());
        self
    }

    /// Select streaming dispatch.
    pub const fn streaming(mut self, streaming: bool) -> Self {
        self.streaming = streaming;
        self
    }

    /// Select channel reuse policy.
    pub const fn reuse(mut self, reuse: ConnectionReuseStrategy) -> Self {
        self.reuse = reuse;
        self
    }

    /// Select one URL index.
    pub const fn url_index(mut self, index: u32) -> Self {
        self.url_index = Some(index);
        self
    }

    /// Set a request ID.
    pub fn request_id(mut self, request_id: impl Into<String>) -> Self {
        self.request_id = Some(request_id.into());
        self
    }

    /// Set a correlation ID.
    pub fn correlation_id(mut self, correlation_id: impl Into<String>) -> Self {
        self.correlation_id = Some(correlation_id.into());
        self
    }

    /// Arm cancellation after send submission.
    pub const fn cancel_after_ns(mut self, duration_ns: i64) -> Self {
        self.cancel_after_ns = Some(duration_ns);
        self
    }

    /// Mark whether this request ends its correlated session.
    pub const fn final_turn(mut self, is_final_turn: bool) -> Self {
        self.is_final_turn = is_final_turn;
        self
    }
}

#[cfg(test)]
mod request_config_tests {
    use super::*;

    #[test]
    fn debug_redacts_metadata_values_and_session_identifiers() {
        let config = GrpcRequestConfig::new("model")
            .metadata("authorization", "Bearer fake-canary")
            .metadata("x-tenant", "fake-tenant-secret")
            .correlation_id("fake-session-secret")
            .request_id("fake-session-secret");
        let debug = format!("{config:?}");
        for forbidden in ["fake-canary", "fake-tenant-secret", "fake-session-secret"] {
            assert!(!debug.contains(forbidden), "{debug}");
        }
        assert!(debug.contains("authorization"), "{debug}");
        assert!(debug.contains("x-tenant"), "{debug}");
        assert!(debug.contains("Some(\"<redacted>\")"), "{debug}");
    }

    #[test]
    fn absent_identifiers_remain_none() {
        let debug = format!("{:?}", GrpcRequestConfig::new("model"));
        assert!(debug.contains("correlation_id: None"), "{debug}");
        assert!(debug.contains("request_id: None"), "{debug}");
        assert!(!debug.contains("Some(\"<redacted>\")"), "{debug}");
    }
}

/// Stable gRPC failure category.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GrpcErrorKind {
    /// URL, metadata, endpoint binding, or serialization is invalid.
    InvalidRequest,
    /// Channel establishment failed before an RPC was submitted.
    Connect,
    /// A channel did not become ready within its capped send timeout.
    RequestSendTimeout,
    /// User-authored post-send cancellation fired.
    RequestCancellation,
    /// Whole-request timeout fired.
    RequestTimeout,
    /// A proxy refused the tunnel with an HTTP status.
    Http,
    /// A proxy returned an invalid CONNECT response.
    Protocol,
    /// Tonic returned a gRPC status.
    Rpc,
    /// A streaming envelope contained an in-band error.
    Stream,
    /// Canonical response decoding failed.
    Decode,
    /// Other transport failure.
    Other,
}

/// Structured request error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GrpcErrorDetails {
    /// Stable failure category.
    pub kind: GrpcErrorKind,
    /// Human-readable diagnostic.
    pub message: String,
    /// HTTP-equivalent status used by common metrics and reporting.
    pub code: u16,
    /// Native gRPC status code when one exists.
    pub grpc_status_code: Option<i32>,
}

/// Per-request gRPC trace. Every timestamp is from the injected Clock.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct GrpcTraceData {
    /// Transport discriminator for artifacts.
    pub trace_type: &'static str,
    /// Request metadata.
    pub request_metadata: BTreeMap<String, String>,
    /// Response initial/trailing metadata.
    pub response_metadata: BTreeMap<String, String>,
    /// Channel connect start.
    pub connect_start_ns: Option<i64>,
    /// Channel connect end.
    pub connect_end_ns: Option<i64>,
    /// Timestamp when an existing multiplexed channel was selected.
    pub channel_reused_ns: Option<i64>,
    /// Request submission start.
    pub request_send_start_ns: Option<i64>,
    /// Request metadata submission timestamp.
    pub request_headers_sent_ns: Option<i64>,
    /// Best available request-send completion anchor.
    pub request_send_end_ns: Option<i64>,
    /// Request protobuf message count.
    pub request_chunks_count: u32,
    /// Request protobuf bytes.
    pub request_bytes_total: u64,
    /// Optional request message timestamp/size pairs.
    pub request_chunks: Vec<(i64, u64)>,
    /// First response message timestamp.
    pub response_receive_start_ns: Option<i64>,
    /// Initial response metadata timestamp.
    pub response_headers_received_ns: Option<i64>,
    /// Last response/stream completion timestamp.
    pub response_receive_end_ns: Option<i64>,
    /// Response protobuf message count.
    pub response_chunks_count: u32,
    /// Response protobuf bytes.
    pub response_bytes_total: u64,
    /// Optional response message timestamp/size pairs.
    pub response_chunks: Vec<(i64, u64)>,
    /// HTTP-equivalent status.
    pub response_status_code: Option<u16>,
    /// Human-readable native status name.
    pub response_reason: Option<String>,
    /// Native gRPC status code.
    pub grpc_status_code: Option<i32>,
    /// Native gRPC status message.
    pub grpc_status_message: Option<String>,
    /// Error timestamp.
    pub error_timestamp_ns: Option<i64>,
}

impl GrpcTraceData {
    /// Construct a trace with its stable discriminator.
    pub fn new() -> Self {
        Self {
            trace_type: "grpc",
            ..Self::default()
        }
    }

    /// Best available request send duration.
    pub fn sending_ns(&self) -> Option<i64> {
        diff(self.request_send_start_ns, self.request_send_end_ns)
    }

    /// Send-complete to first response message.
    pub fn waiting_ns(&self) -> Option<i64> {
        diff(self.request_send_end_ns, self.response_receive_start_ns)
    }

    /// Response stream duration.
    pub fn receiving_ns(&self) -> Option<i64> {
        match self.response_chunks_count {
            0 => None,
            1 => Some(0),
            _ => diff(self.response_receive_start_ns, self.response_receive_end_ns),
        }
    }

    /// Request-send start through response completion.
    pub fn duration_ns(&self) -> Option<i64> {
        diff(self.request_send_start_ns, self.response_receive_end_ns)
    }
}

/// Complete result of one gRPC dispatch.
#[derive(Clone, Debug)]
pub struct GrpcRequestRecord {
    /// Dispatch start timestamp.
    pub start_ns: i64,
    /// Terminal timestamp.
    pub end_ns: Option<i64>,
    /// Cancellation timestamp.
    pub cancellation_ns: Option<i64>,
    /// HTTP-equivalent status.
    pub status: Option<u16>,
    /// Structured terminal error.
    pub error: Option<GrpcErrorDetails>,
    /// Redacted best-effort cleanup failure retained as secondary diagnostic
    /// context without changing the primary terminal error.
    pub cleanup_error: Option<ErrorDetails>,
    /// Fine-grained trace.
    pub trace: GrpcTraceData,
    /// Exact unframed request protobuf bytes for artifacts.
    pub request_body: Bytes,
    /// Exact ordered unframed protobuf request messages.
    ///
    /// Unary and server-streaming requests contain one entry. Bidirectional
    /// requests retain the config message followed by every client chunk.
    pub request_messages: Vec<Bytes>,
}

impl GrpcRequestRecord {
    /// Construct a started record with the byte-native application request snapshot.
    pub fn started(start_ns: i64, request: &GrpcApplicationRequest) -> Self {
        let request_body = request.messages()[0].clone();
        let request_messages = request.messages().to_vec();
        let request_chunks_count = u32::try_from(request_messages.len()).unwrap_or(u32::MAX);
        let request_bytes_total = request_messages.iter().fold(0_u64, |total, message| {
            total.saturating_add(message.len() as u64)
        });

        Self {
            start_ns,
            end_ns: None,
            cancellation_ns: None,
            status: None,
            error: None,
            cleanup_error: None,
            trace: GrpcTraceData {
                request_chunks_count,
                request_bytes_total,
                ..GrpcTraceData::new()
            },
            request_body,
            request_messages,
        }
    }
}
