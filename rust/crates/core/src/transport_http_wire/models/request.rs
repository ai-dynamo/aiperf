// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-request configuration + strategy enums.

use std::fmt;

use crate::model::exchange::headers::HeaderList;
use crate::model::exchange::query::QueryParams;

use crate::model::exchange::endpoint::SageMakerRouting;
use crate::model::exchange::measure::ConnectionReuseStrategy;
use crate::transport_http_wire::sigv4::SigV4Request;

/// Which HTTP protocol / handshake to use.
///
/// HTTP/1.1 is the default on every scheme, matching the oracle's aiohttp
/// transport: TLS offers only `http/1.1` in ALPN, so a server never upgrades
/// the run to HTTP/2 implicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HttpVersion {
    /// HTTP/1.1, including the only ALPN protocol offered on TLS.
    #[default]
    Http1Only,
    /// Force HTTP/2, including h2c prior-knowledge on cleartext.
    Http2PriorKnowledge,
}

/// How a streaming response body is framed on the wire.
///
/// Selected per-dialect (never content-type-sniffed), because a dialect's own
/// wire framing is a fact the endpoint definition already knows, not something
/// safe to infer from a server's `Content-Type` header at dispatch time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamFraming {
    /// `data: {...}\n\n` Server-Sent Events, sniffed from `Content-Type` when
    /// this is selected.
    #[default]
    Sse,
    /// One complete JSON object per `\n`-terminated line, no framing prefix,
    /// no `[DONE]` sentinel. Selected explicitly; never sniffed.
    Ndjson,
}

/// How a request body is encoded, which decides the transport `Content-Type`.
///
/// The endpoint's typed content-type policy selects it (the oracle's
/// `endpoint.request_content_type`); it is never inferred from an authored
/// header value.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum BodyEncoding {
    /// A JSON body: the transport sends `Content-Type: application/json`,
    /// replacing any authored value (`AioHttpTransport.get_transport_headers`).
    #[default]
    Json,
    /// A multipart form body, with the boundary-bearing `Content-Type` its
    /// encoder produced.
    Multipart {
        /// `multipart/form-data; boundary=...` matching the encoded body.
        content_type: String,
    },
}

/// Everything needed to dispatch one request. Built with the fluent methods.
#[derive(Clone)]
pub struct RequestConfig {
    /// Runtime-only provenance carried to record and diagnostic boundaries.
    pub secret_values: crate::model::exchange::redact::SecretValues,
    pub url: String,
    /// Credential authority before dispatch URL normalization (including IDNA).
    /// Native bindings must capture this from the selected authored target.
    /// Low-level callers without URL preparation may use the raw `url` instead.
    pub credential_origin_url: Option<String>,
    pub headers: HeaderList,
    /// Endpoint query parameters, merged into the URL query in authored order.
    pub params: QueryParams,
    pub cancel_after_ns: Option<i64>,
    pub correlation_id: Option<String>,
    /// The parent session's `correlation_id`, when this request is a DAG
    /// (`dag_jsonl` Fork/Spawn) child of another session. `None` for
    /// ordinary sampled turns. Feeds `X-Dynamo-Parent-Session-ID` under
    /// `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID`; see
    /// `headers::HeaderPolicy::compose`.
    pub parent_correlation_id: Option<String>,
    pub request_id: Option<String>,
    pub is_final_turn: bool,
    pub reuse: ConnectionReuseStrategy,
    /// Bypass any AMBIENT-proxy decision and its prepared-origin gate. Set for
    /// a foreign content-download hop, which the oracle sends with
    /// `trust_env=False`. An explicitly authored
    /// `endpoint.proxy` is not ambient: it is still applied as authored.
    pub bypass_ambient_proxy: bool,
    /// Runtime-only signing intent selected by the endpoint binding.
    pub sigv4: Option<SigV4Request>,
    /// SageMaker Runtime routing state selected by the endpoint binding; its
    /// presence applies the SageMaker transport's URL and header rules (the
    /// oracle's `SageMakerTransport.get_transport_headers`).
    pub sagemaker: Option<SageMakerRouting>,
    /// How to decode a streaming response body. Defaults to content-type-sniffed
    /// SSE, matching every dialect that does not set this explicitly.
    pub stream_framing: StreamFraming,
    /// How the request body is encoded; decides the transport `Content-Type`.
    pub body_encoding: BodyEncoding,
    /// Optional per-request response ceiling, reduced by the client's default
    /// and any required error-body bound. `None` inherits existing policy.
    pub max_response_body_bytes: Option<u64>,
}

impl fmt::Debug for RequestConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let params = self.params.redacted_with_inventory(&self.secret_values);
        let headers = self.headers.redacted_with_inventory(&self.secret_values);
        formatter
            .debug_struct("RequestConfig")
            .field("secret_values", &"<redacted>")
            .field("url", &self.secret_values.redact_url(&self.url))
            .field(
                "credential_origin_url",
                &self
                    .credential_origin_url
                    .as_deref()
                    .map(|url| self.secret_values.redact_url(url)),
            )
            .field("headers", &headers)
            .field("params", &params)
            .field("cancel_after_ns", &self.cancel_after_ns)
            .field(
                "correlation_id",
                &self
                    .correlation_id
                    .as_deref()
                    .map(|value| self.secret_values.redact_text(value)),
            )
            .field(
                "parent_correlation_id",
                &self
                    .parent_correlation_id
                    .as_deref()
                    .map(|value| self.secret_values.redact_text(value)),
            )
            .field(
                "request_id",
                &self
                    .request_id
                    .as_deref()
                    .map(|value| self.secret_values.redact_text(value)),
            )
            .field("is_final_turn", &self.is_final_turn)
            .field("reuse", &self.reuse)
            .field("bypass_ambient_proxy", &self.bypass_ambient_proxy)
            .field("sigv4", &self.sigv4.as_ref().map(|_| "<redacted>"))
            .field("sagemaker", &self.sagemaker.as_ref().map(|_| "<redacted>"))
            .field("stream_framing", &self.stream_framing)
            .field("body_encoding", &self.body_encoding)
            .field("max_response_body_bytes", &self.max_response_body_bytes)
            .finish()
    }
}

impl RequestConfig {
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            secret_values: Default::default(),
            url: url.into(),
            credential_origin_url: None,
            headers: crate::model::exchange::headers::HeaderList::new(),
            params: QueryParams::new(),
            cancel_after_ns: None,
            correlation_id: None,
            parent_correlation_id: None,
            request_id: None,
            is_final_turn: true,
            reuse: ConnectionReuseStrategy::Pooled,
            bypass_ambient_proxy: false,
            sigv4: None,
            sagemaker: None,
            stream_framing: StreamFraming::default(),
            body_encoding: BodyEncoding::default(),
            max_response_body_bytes: None,
        }
    }
    pub fn header(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.headers.insert(k.into(), v.into());
        self
    }
    pub fn param(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.params.insert(k.into(), v.into());
        self
    }
    pub fn cancel_after_ns(mut self, ns: i64) -> Self {
        self.cancel_after_ns = Some(ns);
        self
    }
    pub fn correlation_id(mut self, s: impl Into<String>) -> Self {
        self.correlation_id = Some(s.into());
        self
    }
    pub fn parent_correlation_id(mut self, s: impl Into<String>) -> Self {
        self.parent_correlation_id = Some(s.into());
        self
    }
    pub fn request_id(mut self, s: impl Into<String>) -> Self {
        self.request_id = Some(s.into());
        self
    }
    pub fn final_turn(mut self, v: bool) -> Self {
        self.is_final_turn = v;
        self
    }
    pub fn reuse(mut self, r: ConnectionReuseStrategy) -> Self {
        self.reuse = r;
        self
    }
    /// Bypass any ambient-proxy decision for this request.
    pub fn bypass_ambient_proxy(mut self, bypass: bool) -> Self {
        self.bypass_ambient_proxy = bypass;
        self
    }
    pub fn sigv4(mut self, signing: SigV4Request) -> Self {
        self.sigv4 = Some(signing);
        self
    }
    pub fn stream_framing(mut self, framing: StreamFraming) -> Self {
        self.stream_framing = framing;
        self
    }
    pub fn body_encoding(mut self, encoding: BodyEncoding) -> Self {
        self.body_encoding = encoding;
        self
    }
    pub fn max_response_body_bytes(mut self, limit: u64) -> Self {
        self.max_response_body_bytes = Some(limit);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_accumulates_fields() {
        let c = RequestConfig::new("http://h/v1/chat/completions")
            .header("X-A", "1")
            .param("stream", "true")
            .cancel_after_ns(5_000)
            .correlation_id("sess-1")
            .reuse(ConnectionReuseStrategy::StickyUserSessions);
        assert_eq!(c.url, "http://h/v1/chat/completions");
        assert_eq!(c.headers.get("X-A").map(String::as_str), Some("1"));
        assert_eq!(c.params.get("stream").map(String::as_str), Some("true"));
        assert_eq!(c.cancel_after_ns, Some(5_000));
        assert_eq!(c.correlation_id.as_deref(), Some("sess-1"));
        assert_eq!(c.reuse, ConnectionReuseStrategy::StickyUserSessions);
    }

    #[test]
    fn debug_redacts_urls_headers_and_sensitive_params() {
        let mut request = RequestConfig::new(
            "https://fake-user:fake-password@example.test/t?X-Amz-Signature=fake-signature",
        )
        .header("Authorization", "Bearer fake-token")
        .header("X-Benign", "visible")
        .param("X-Amz-Signature", "fake-query-secret");
        request.credential_origin_url = Some(request.url.clone());
        let debug = format!("{request:?}");
        for secret in [
            "fake-user",
            "fake-password",
            "fake-signature",
            "fake-token",
            "fake-query-secret",
        ] {
            assert!(!debug.contains(secret), "{debug}");
        }
        assert!(debug.contains("<redacted>"), "{debug}");
        assert!(debug.contains("visible"), "{debug}");
    }

    #[test]
    fn debug_applies_secret_inventory_to_benign_names_and_urls() {
        let mut request = RequestConfig::new("https://example.test/fake-url-secret")
            .header("X-Benign", "fake-header-secret")
            .param("benign", "fake-param-secret");
        request.credential_origin_url = Some(request.url.clone());
        request.correlation_id = Some("fake-session-secret".to_owned());
        request.parent_correlation_id = Some("fake-session-secret".to_owned());
        request.request_id = Some("fake-session-secret".to_owned());
        request.secret_values = crate::model::exchange::redact::SecretValues::new([
            "fake-url-secret".to_owned(),
            "fake-header-secret".to_owned(),
            "fake-param-secret".to_owned(),
            "fake-session-secret".to_owned(),
        ]);
        let debug = format!("{request:?}");
        for secret in [
            "fake-url-secret",
            "fake-header-secret",
            "fake-param-secret",
            "fake-session-secret",
        ] {
            assert!(!debug.contains(secret), "{debug}");
        }
        assert!(debug.contains("X-Benign"), "{debug}");
        assert!(debug.contains("benign"), "{debug}");
    }

    #[test]
    fn debug_redacts_encoded_duplicate_and_adjacent_secret_spans() {
        let secret = "tenant/secret value";
        let mut request = RequestConfig::new(
            "https://example.test/tenant%2Fsecret%20value?x=tenant%2Fsecret+value",
        )
        .header(
            "X-Tenant",
            "prefix tenant/secret valuetenant/secret value suffix",
        )
        .param("benign", "tenant%2Fsecret+value");
        request.credential_origin_url = Some(request.url.clone());
        request.secret_values =
            crate::model::exchange::redact::SecretValues::new([secret.to_owned()]);
        let debug = format!("{request:?}");
        for spelling in [
            "tenant/secret value",
            "tenant%2Fsecret+value",
            "tenant%2Fsecret%20value",
        ] {
            assert!(!debug.contains(spelling), "{debug}");
        }
        assert!(debug.contains("prefix"), "{debug}");
        assert!(debug.contains("suffix"), "{debug}");
        assert!(debug.contains("X-Tenant"), "{debug}");
    }

    #[test]
    fn defaults_are_pooled_and_http1() {
        assert_eq!(
            ConnectionReuseStrategy::default(),
            ConnectionReuseStrategy::Pooled
        );
        assert_eq!(HttpVersion::default(), HttpVersion::Http1Only);
    }

    #[test]
    fn request_config_defaults_to_sse_framing() {
        let cfg = RequestConfig::new("http://example.invalid");
        assert_eq!(cfg.stream_framing, StreamFraming::Sse);
    }
}
