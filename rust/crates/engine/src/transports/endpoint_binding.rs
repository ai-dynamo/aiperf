// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP binding for transport-agnostic endpoint payloads.
//!
//! Endpoint implementations own decoded request and response semantics. This
//! module lowers those decoded values into HTTP URL/body/lifecycle policy and
//! decodes HTTP response frames back into [`ServerResponse`]. Binding lives
//! here, directly above the wire crate, because it resolves a prepared
//! endpoint whose request formatting returns a body plan closing over the
//! run's segment arena; the HTTP transport, body encoders, and polling
//! protocols are owned by `aiperf_core::transport_http_wire`.

use aiperf_core::model::exchange::headers::HeaderList;
use aiperf_core::model::exchange::query::QueryParams;
use std::error::Error;
use std::fmt;
use std::rc::Rc;
use std::task::{Context, Poll};

use aiperf_core::clock::Clock;
use aiperf_core::endpoints::{
    EndpointConfig, EndpointDescriptor, PreparedEndpoint, RawEndpointConfig, RequestContentType,
};
use aiperf_core::model::exchange::endpoint::EndpointAuthType;
use aiperf_core::model::exchange::endpoint_models::ServerResponse;
use aiperf_core::transport_http_wire::client::wire_headers::HeaderDict;
use aiperf_core::transport_http_wire::models::BodyEncoding;
use aiperf_core::transport_http_wire::sigv4::SigV4Request;
use aiperf_core::transport_http_wire::transport::url::{
    build_inference_url, build_url, expand_model_name,
};
use bytes::Bytes;
use serde_json::Value;
use url::Url;

use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::transport_http_wire::client::http_client::{
    SseMessageFilter, SseResponsePolicy, SynchronousSseMessageFilter,
};
use aiperf_core::transport_http_wire::models::{RequestConfig, StreamFraming};
use aiperf_core::transport_http_wire::transport::body::{
    JsonBodyEncoder, MultipartBodyEncoder, RequestBodyEncoder,
};
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use aiperf_core::transport_http_wire::transport::polling::{
    JsonVideoPollingProtocol, PollingOptions, submit_and_poll_into,
    video_download_max_redirects_from_env,
};

/// Failure while binding a decoded endpoint request to HTTP.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpEndpointBindingError {
    message: String,
}

impl HttpEndpointBindingError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for HttpEndpointBindingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for HttpEndpointBindingError {}

impl From<ErrorDetails> for HttpEndpointBindingError {
    fn from(error: ErrorDetails) -> Self {
        Self::new(error.message)
    }
}

/// Canonical endpoint request plus HTTP dispatch metadata.
#[derive(Clone)]
pub struct HttpEndpointRequest {
    /// Canonical endpoint wire, either contiguous or pinned views.
    pub body: aiperf_core::model::exchange::transport::body_views::WireBody,
    /// Endpoint- and request-owned HTTP headers.
    pub headers: HeaderList,
    /// URL query parameters, in authored order.
    pub parameters: QueryParams,
    /// Authored endpoint path or absolute URL override.
    pub endpoint_path: Option<String>,
    /// Whether the response is streamed.
    pub streaming: bool,
    /// Correlated session identifier used by sticky connection reuse.
    pub correlation_id: Option<String>,
    /// Stable request identifier forwarded on the wire.
    pub request_id: Option<String>,
    /// Whether this is the final turn in a correlated session.
    pub is_final_turn: bool,
    /// Cancellation delay armed after the request body is sent.
    pub cancel_after_ns: Option<i64>,
    /// Selected URL index.
    pub url_index: Option<u32>,
    /// HTTP connection reuse policy.
    pub reuse: ConnectionReuseStrategy,
}

/// HTTP policy selected by an endpoint–transport binding for one request.
#[derive(Clone, PartialEq, Eq)]
pub struct HttpEndpointPolicy {
    /// Fully resolved target URL.
    pub url: String,
    /// Selected authored credential authority, captured before IDNA or other
    /// dispatch normalization; distinct from the resolved wire URL.
    pub credential_origin_url: String,
    /// Wire content type and body encoder selection.
    pub content_type: RequestContentType,
    /// Submit/poll/download lifecycle policy, when required.
    pub polling: Option<PollingOptions>,
}

/// HTTP-ready request produced by an [`HttpEndpointBinding`].
#[derive(Clone)]
pub struct PreparedHttpEndpointRequest {
    wire_body: aiperf_core::model::exchange::transport::body_views::WireBody,
    canonical_views: std::sync::OnceLock<Bytes>,
    /// The pre-lowering canonical JSON, retained only when HTTP lowering
    /// re-encoded the body into something else. `None` means the wire body *is*
    /// the canonical body, which is every JSON endpoint.
    canonical_body: Option<Bytes>,
    url: Url,
    /// Endpoint and per-turn headers, validated once; the transport composes
    /// the rest of the head around them.
    authored_headers: HeaderDict,
    request_config: RequestConfig,
    streaming: bool,
    polling: Option<PollingOptions>,
}

impl fmt::Debug for HttpEndpointRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HttpEndpointRequest")
            .field("body_bytes", &self.body.len())
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .field(
                "parameter_names",
                &self.parameters.keys().collect::<Vec<_>>(),
            )
            .field(
                "endpoint_path",
                &self.endpoint_path.as_deref().map(|_| "<redacted>"),
            )
            .field("streaming", &self.streaming)
            .field(
                "correlation_id",
                &self.correlation_id.as_deref().map(|_| "<redacted>"),
            )
            .field(
                "request_id",
                &self.request_id.as_deref().map(|_| "<redacted>"),
            )
            .field("is_final_turn", &self.is_final_turn)
            .field("cancel_after_ns", &self.cancel_after_ns)
            .field("url_index", &self.url_index)
            .field("reuse", &self.reuse)
            .finish()
    }
}

impl fmt::Debug for HttpEndpointPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HttpEndpointPolicy")
            .field("url", &"<redacted>")
            .field("credential_origin_url", &"<redacted>")
            .field("content_type", &self.content_type)
            .field("has_polling", &self.polling.is_some())
            .finish()
    }
}

impl fmt::Debug for PreparedHttpEndpointRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedHttpEndpointRequest")
            .field("wire_body_bytes", &self.wire_body.len())
            .field("canonical_body_bytes", &self.canonical_body().len())
            .field(
                "authored_header_names",
                &self
                    .authored_headers
                    .iter()
                    .map(|(name, _)| name.spelling())
                    .collect::<Vec<_>>(),
            )
            .field("request_config", &self.request_config)
            .field("streaming", &self.streaming)
            .field("has_polling", &self.polling.is_some())
            .finish()
    }
}

/// Backpressured consumer for one endpoint-decoded HTTP/SSE response frame.
pub trait HttpEndpointResponseFilter {
    /// Reserve downstream capacity for the next decoded frame.
    fn poll_ready(
        &mut self,
        context: &mut Context<'_>,
    ) -> Poll<Result<(), HttpEndpointBindingError>>;

    /// Observe one ready frame and report whether first-token search is done.
    fn start_send(
        &mut self,
        ttft_ns: i64,
        response: &ServerResponse,
    ) -> Result<bool, HttpEndpointBindingError>;
}

struct BindingSseMessageFilter<'a> {
    binding: &'a dyn HttpEndpointBinding,
    responses: &'a mut dyn HttpEndpointResponseFilter,
}

impl SseMessageFilter for BindingSseMessageFilter<'_> {
    fn poll_ready(&mut self, context: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        self.responses
            .poll_ready(context)
            .map(|result| result.map_err(|error| ErrorDetails::other(error.to_string())))
    }

    fn start_send(&mut self, ttft_ns: i64, message: &SseMessage) -> Result<bool, ErrorDetails> {
        let Some(response) = self.binding.decode_sse_response(message) else {
            return Ok(false);
        };
        self.responses
            .start_send(ttft_ns, &response)
            .map_err(|error| ErrorDetails::other(error.to_string()))
    }
}

impl PreparedHttpEndpointRequest {
    /// Whether this request uses the submit/poll/download lifecycle instead of
    /// a single response stream.
    pub fn is_polling(&self) -> bool {
        self.polling.is_some()
    }

    /// Return the fully resolved URL, including request query parameters.
    pub fn url(&self) -> &Url {
        &self.url
    }

    /// Return the endpoint's canonical JSON bytes before HTTP-specific lowering.
    ///
    /// Byte-identical to the canonical bytes before HTTP lowering: the wire
    /// body is the canonical body unless [`prepare_request`] re-encoded it, and
    /// only that case stores the pre-lowering bytes.
    pub fn canonical_body(&self) -> &Bytes {
        if let Some(body) = &self.canonical_body {
            return body;
        }
        match &self.wire_body {
            aiperf_core::model::exchange::transport::body_views::WireBody::Contiguous(bytes) => {
                bytes
            }
            aiperf_core::model::exchange::transport::body_views::WireBody::Views(body) => {
                self.canonical_views.get_or_init(|| body.to_wire())
            }
        }
    }

    /// Retain canonical bytes or views for lazy post-response accounting.
    pub fn retain_canonical_body(
        &self,
    ) -> aiperf_core::model::exchange::transport::body_views::WireBody {
        match &self.canonical_body {
            Some(bytes) => bytes.clone().into(),
            None => self.wire_body.clone(),
        }
    }

    /// Return the resolved HTTP request configuration.
    pub fn request_config(&self) -> &RequestConfig {
        &self.request_config
    }

    /// Mutate the redundant request configuration for wire-authority integration proof.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn request_config_for_probe(&mut self) -> &mut RequestConfig {
        &mut self.request_config
    }

    /// Inspect the exact retained wire representation for provenance integration proof.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn wire_body_for_probe(
        &self,
    ) -> &aiperf_core::model::exchange::transport::body_views::WireBody {
        &self.wire_body
    }

    /// Dispatch the prepared HTTP request and decode streaming frames through
    /// the binding before evaluating first-token significance.
    ///
    /// Consumes the prepared request: the transport is the wire body's terminal
    /// owner, so handing it over by value keeps the assembled bytes uniquely
    /// owned instead of cloning a second handle out of a still-live `self`.
    pub async fn dispatch(
        self,
        transport: &HttpTransport,
        clock: Rc<dyn Clock>,
        binding: &dyn HttpEndpointBinding,
        first_response_filter: &mut dyn FnMut(i64, &ServerResponse) -> bool,
        record: &mut RequestRecord,
    ) {
        if let Some(options) = self.polling {
            let _ = submit_and_poll_into(
                transport,
                clock,
                &self.request_config,
                self.wire_body.into_contiguous(),
                options,
                &JsonVideoPollingProtocol,
                record,
            )
            .await;
            return;
        }

        let mut filter = SynchronousSseMessageFilter::new(|ttft_ns, message: &SseMessage| {
            binding
                .decode_sse_response(message)
                .as_ref()
                .is_some_and(|response| first_response_filter(ttft_ns, response))
        });
        transport
            .send_prepared_request_bytes_with_sse_filter(
                &self.request_config,
                (&self.url, &self.authored_headers),
                self.wire_body,
                self.streaming,
                &mut filter,
                record,
            )
            .await;
    }

    /// Dispatch directly through a raw SSE filter, without binding-layer JSON decoding.
    pub async fn dispatch_with_sse_filter(
        self,
        transport: &HttpTransport,
        clock: Rc<dyn Clock>,
        filter: &mut impl SseMessageFilter,
        record: &mut RequestRecord,
    ) {
        let is_projected_json = matches!(
            filter.response_policy(),
            SseResponsePolicy::ProjectedJson { .. }
        );
        if self.polling.is_some()
            || (!self.streaming && !is_projected_json)
            || (self.streaming && is_projected_json)
        {
            *record = RequestRecord {
                error: Some(ErrorDetails::other(
                    "raw capture requires matching streaming or projected JSON framing without polling",
                )),
                ..RequestRecord::started(clock.now_ns())
            };
            return;
        }
        transport
            .send_prepared_request_bytes_with_sse_filter(
                &self.request_config,
                (&self.url, &self.authored_headers),
                self.wire_body,
                self.streaming,
                filter,
                record,
            )
            .await;
    }

    /// Dispatch while awaiting bounded capacity for every decoded response.
    ///
    /// Consumes the prepared request for the same reason as [`Self::dispatch`].
    pub async fn dispatch_backpressured(
        self,
        transport: &HttpTransport,
        clock: Rc<dyn Clock>,
        binding: &dyn HttpEndpointBinding,
        first_response_filter: &mut dyn HttpEndpointResponseFilter,
        record: &mut RequestRecord,
    ) {
        if let Some(options) = self.polling {
            let _ = submit_and_poll_into(
                transport,
                clock,
                &self.request_config,
                self.wire_body.into_contiguous(),
                options,
                &JsonVideoPollingProtocol,
                record,
            )
            .await;
            return;
        }

        let mut filter = BindingSseMessageFilter {
            binding,
            responses: first_response_filter,
        };
        transport
            .send_prepared_request_bytes_with_sse_filter(
                &self.request_config,
                (&self.url, &self.authored_headers),
                self.wire_body,
                self.streaming,
                &mut filter,
                record,
            )
            .await;
    }
}

/// Object-safe translation seam between one endpoint dialect and HTTP.
///
/// Alternate HTTP bindings may supply a different body codec or response
/// envelope while preserving the same `Endpoint` implementation.
pub trait HttpEndpointBinding: fmt::Debug {
    /// Return the stable endpoint identity used in diagnostics.
    fn endpoint_id(&self) -> &str;

    /// Runtime-only credential provenance; never part of a wire body or artifact.
    fn secret_values(&self) -> aiperf_core::model::exchange::redact::SecretValues;
    /// Whether a header value was explicitly resolved from a secret source.
    fn is_sensitive_header(&self, _name: &str) -> bool {
        false
    }

    /// Select URL, body, and lifecycle policy for one canonical request.
    fn request_policy(
        &self,
        endpoint_path: Option<&str>,
        streaming: bool,
        url_index: Option<u32>,
    ) -> Result<HttpEndpointPolicy, HttpEndpointBindingError>;

    /// Encode a decoded payload using the selected HTTP content type.
    fn encode_body(
        &self,
        payload: &Value,
        content_type: RequestContentType,
    ) -> Result<
        aiperf_core::transport_http_wire::transport::body::EncodedRequestBody,
        HttpEndpointBindingError,
    > {
        match content_type {
            RequestContentType::ApplicationJson => JsonBodyEncoder.encode(payload),
            RequestContentType::MultipartFormData => MultipartBodyEncoder.encode(payload),
        }
        .map_err(Into::into)
    }

    /// Decode one complete HTTP response into the endpoint-facing shape.
    fn decode_response(&self, response: &Response) -> Option<ServerResponse>;

    /// Decode one SSE frame into the endpoint-facing shape.
    fn decode_sse_response(&self, message: &SseMessage) -> Option<ServerResponse>;

    /// How this binding's streaming response body is framed. Defaults to
    /// content-type-sniffed SSE; overridden by `MetadataHttpEndpointBinding`
    /// from whatever the underlying `PreparedEndpoint::response_framing()`
    /// reported at construction time.
    fn stream_framing(&self) -> StreamFraming {
        StreamFraming::Sse
    }

    /// SageMaker Runtime routing state when the SageMaker transport applies
    /// (the overlay's URL and header rules); `None` on every other transport.
    fn sagemaker_routing(
        &self,
    ) -> Option<&aiperf_core::model::exchange::endpoint::SageMakerRouting> {
        None
    }

    /// Signing intent for one final request URL.
    ///
    /// Signing comes only from explicit or transport-implied authored intent;
    /// invalid explicit intent is an error, never a silent unsigned downgrade.
    /// The intent is URL-independent.
    fn sigv4_intent(&self) -> Result<Option<SigV4Request>, HttpEndpointBindingError> {
        Ok(None)
    }

    /// The `Authorization` header derived from the URL this request actually
    /// selects (the oracle derives auth from each request's own URL:
    /// `strip_auth_from_url` per request in aiohttp's client). URL credentials
    /// never cross origins: a credential-free URL's requests carry no header,
    /// so a mixed list cannot leak one URL's credentials to another.
    /// `Ok(None)` on bindings without URL metadata
    /// and on explicit-auth (SigV4) endpoints, which own credentialing.
    ///
    /// `endpoint_path` and `streaming` mirror `endpoint_url`'s inputs
    /// so an absolute-URL endpoint-path override derives from the OVERRIDE's
    /// userinfo — never the base list's — while path targets follow the
    /// selected base URL.
    fn url_authorization(
        &self,
        endpoint_path: Option<&str>,
        streaming: bool,
        url_index: Option<u32>,
    ) -> Result<Option<String>, HttpEndpointBindingError> {
        let _ = (endpoint_path, streaming, url_index);
        Ok(None)
    }
}

/// Lower one endpoint request through a concrete HTTP binding.
///
/// On success the prepared request takes the canonical body, headers,
/// correlation ID and request ID, leaving `request` partially drained. On
/// error the canonical body remains in `request` for post-failure accounting.
/// This async operation is generic over the binding so the per-request hot path
/// remains monomorphized and does not allocate an `async_trait` future.
pub async fn prepare_request<B>(
    binding: &B,
    request: &mut HttpEndpointRequest,
) -> Result<PreparedHttpEndpointRequest, HttpEndpointBindingError>
where
    B: HttpEndpointBinding + ?Sized,
{
    // Keep the canonical payload owned by the caller until every fallible
    // preparation step succeeds. A failed preparation still has an attempted
    // payload for post-failure input accounting, without cloning it on success.
    let policy = binding.request_policy(
        request.endpoint_path.as_deref(),
        request.streaming,
        request.url_index,
    )?;
    let mut secret_values = binding.secret_values();
    // URL-embedded credentials attach per request, scoped to the URL actually
    // selected — the oracle derives auth from each request's own URL (aiohttp's
    // `strip_auth_from_url`), so a credential-free target's
    // requests carry no header and neither a mixed base list nor an
    // absolute-URL override can leak one origin's credentials to another.
    // A header that is already present means an
    // authored source survived preparation despite URL credentials existing —
    // that combination is refused at every build seam; reaching it here is a
    // bug, so fail closed rather than silently prefer one credential source.
    if let Some(authorization) = binding.url_authorization(
        request.endpoint_path.as_deref(),
        request.streaming,
        request.url_index,
    )? {
        if request
            .headers
            .keys()
            .any(|name| name.eq_ignore_ascii_case("authorization"))
        {
            return Err(HttpEndpointBindingError::new(
                "Cannot combine AUTHORIZATION header with AUTH argument or credentials \
                 encoded in URL"
                    .to_string(),
            ));
        }
        // Register the actual derived spellings before any response can echo
        // them. The binding inventory predates this selected URL's wire auth.
        secret_values =
            secret_values.union(&aiperf_core::model::exchange::redact::SecretValues::new(
                std::iter::once(authorization.clone())
                    .chain(authorization.strip_prefix("Basic ").map(str::to_owned)),
            ));
        request
            .headers
            .insert("Authorization".to_string(), authorization);
    }
    // Media is resolved to its final wire form during dataset generation: local
    // files are encoded to `data:` URLs, and remote HTTP(S) URLs are either sent
    // to the server as-is (the server fetches them) or pre-fetched and inlined up
    // front under `--prefetch-media-urls`. Dispatch therefore never fetches or
    // re-serializes the body — the only per-request transform is the multipart
    // form re-encode, which restructures an already-inlined payload into form
    // parts (e.g. image_edit) and cannot be precomputed as raw JSON bytes.
    //
    // Only that re-encode makes the wire and canonical bodies differ, so it is
    // also the only case that keeps a second handle on the assembled bytes.
    let encoded_body = match policy.content_type {
        RequestContentType::MultipartFormData => {
            let wire = request.body.clone().into_contiguous();
            let payload = serde_json::from_slice::<Value>(&wire).map_err(|error| {
                HttpEndpointBindingError::new(format!(
                    "decode endpoint {:?} request before applying its HTTP lifecycle: {error}",
                    binding.endpoint_id()
                ))
            })?;
            Some(binding.encode_body(&payload, policy.content_type)?)
        }
        // Match JSON by name: only this arm may say the canonical bytes are
        // already the wire bytes. A new re-encoding content type must not
        // silently inherit the None arm's JSON encoding/body identity.
        RequestContentType::ApplicationJson => None,
    };

    let resolved_url = build_url(&policy.url, "", &request.parameters).map_err(|error| {
        HttpEndpointBindingError::new(format!("bad url {}: {error}", policy.url))
    })?;
    let url = Url::parse(&resolved_url).map_err(|error| {
        HttpEndpointBindingError::new(format!("bad url {resolved_url}: {error}"))
    })?;
    let mut authored_headers = HeaderDict::with_capacity(request.headers.len());
    for (name, value) in &request.headers {
        let wire_name =
            aiperf_core::transport_http_wire::client::wire_headers::WireName::parse(name)?;
        let mut value =
            aiperf_core::transport_http_wire::client::wire_headers::header_value(value, name)?;
        value.set_sensitive(
            binding.is_sensitive_header(wire_name.name().as_str())
                || aiperf_core::model::exchange::redact::is_sensitive_header_name(
                    wire_name.name().as_str(),
                ),
        );
        authored_headers.set(wire_name, value);
    }
    let sigv4 = binding.sigv4_intent()?;
    // All fallible work is complete. Transfer the body only now, so errors
    // leave its exact bytes available without a hot-path shared-handle clone.
    let body = std::mem::take(&mut request.body);
    let (wire_body, canonical_body, body_encoding) = match encoded_body {
        Some(encoded) => (
            encoded.bytes.into(),
            Some(body.into_contiguous()),
            BodyEncoding::Multipart {
                content_type: encoded.content_type,
            },
        ),
        None => (body, None, BodyEncoding::Json),
    };
    let mut request_config = RequestConfig::new(resolved_url);
    request_config.secret_values = secret_values;
    request_config.credential_origin_url = Some(policy.credential_origin_url);
    request_config.headers = std::mem::take(&mut request.headers);
    request_config.correlation_id = std::mem::take(&mut request.correlation_id);
    request_config.request_id = request.request_id.take();
    request_config.is_final_turn = request.is_final_turn;
    request_config.cancel_after_ns = request.cancel_after_ns;
    request_config.reuse = request.reuse;
    request_config.stream_framing = binding.stream_framing();
    request_config.sagemaker = binding.sagemaker_routing().cloned();
    request_config.sigv4 = sigv4;
    request_config.body_encoding = body_encoding;

    Ok(PreparedHttpEndpointRequest {
        wire_body,
        canonical_views: std::sync::OnceLock::new(),
        canonical_body,
        url,
        authored_headers,
        request_config,
        streaming: request.streaming,
        polling: policy.polling,
    })
}

/// Borrowed endpoint configuration view used by metadata-driven HTTP binding.
pub trait HttpEndpointConfigView: fmt::Debug {
    /// Profile-owned base URLs.
    fn urls(&self) -> &[String];
    /// Exact secret provenance associated with this prepared configuration.
    fn secret_values(&self) -> aiperf_core::model::exchange::redact::SecretValues;
    /// Environment-backed header name membership (case insensitive).
    fn is_sensitive_header(&self, name: &str) -> bool;
    /// Optional endpoint path override.
    fn path(&self) -> Option<&str>;
    /// Explicit or normalized content type.
    fn request_content_type(&self) -> Option<RequestContentType>;
    /// Whole polling lifecycle timeout.
    fn timeout_seconds(&self) -> f64;
    /// Poll cadence.
    fn polling_interval_seconds(&self) -> f64;
    /// Whether completed media bytes are downloaded.
    fn download_video_content(&self) -> bool;
    /// Authored request signing method, when configured.
    fn auth_type(&self) -> Option<EndpointAuthType>;
    /// AWS region of the explicit signing scope.
    fn aws_region(&self) -> Option<&str>;
    /// Named AWS credentials profile for explicit signing.
    fn aws_profile(&self) -> Option<&str>;
    /// SigV4 signing name of the explicit signing scope.
    fn aws_service(&self) -> Option<&str>;
    /// SageMaker Runtime routing state; `Some` means the SageMaker transport
    /// overlay applies (URL and header rules, SigV4 scope derivation).
    fn sagemaker(&self) -> Option<&aiperf_core::model::exchange::endpoint::SageMakerRouting>;
}

macro_rules! impl_config_view {
    ($type:ty) => {
        impl HttpEndpointConfigView for $type {
            fn secret_values(&self) -> aiperf_core::model::exchange::redact::SecretValues {
                self.secret_values()
            }
            fn is_sensitive_header(&self, name: &str) -> bool {
                self.sensitive_header_names
                    .contains(&name.to_ascii_lowercase())
            }
            fn urls(&self) -> &[String] {
                &self.urls
            }

            fn path(&self) -> Option<&str> {
                self.path.as_deref()
            }

            fn request_content_type(&self) -> Option<RequestContentType> {
                self.request_content_type
            }

            fn timeout_seconds(&self) -> f64 {
                self.timeout_seconds
            }

            fn polling_interval_seconds(&self) -> f64 {
                self.polling_interval_seconds
            }

            fn download_video_content(&self) -> bool {
                self.download_video_content
            }

            fn auth_type(&self) -> Option<EndpointAuthType> {
                self.auth_type
            }

            fn aws_region(&self) -> Option<&str> {
                self.aws_region.as_deref()
            }

            fn aws_profile(&self) -> Option<&str> {
                self.aws_profile.as_deref()
            }

            fn aws_service(&self) -> Option<&str> {
                self.aws_service.as_deref()
            }

            fn sagemaker(
                &self,
            ) -> Option<&aiperf_core::model::exchange::endpoint::SageMakerRouting> {
                self.sagemaker.as_ref()
            }
        }
    };
}

impl_config_view!(EndpointConfig);
impl_config_view!(RawEndpointConfig);

#[derive(Debug)]
pub struct MetadataHttpEndpointBinding<'a, C: HttpEndpointConfigView + ?Sized = EndpointConfig> {
    descriptor: &'static EndpointDescriptor,
    config: &'a C,
    default_base_urls: &'a [String],
    model_name: &'a str,
    stream_framing: StreamFraming,
    /// When set, the binding's default base URLs win over the endpoint's
    /// authored `urls`: the WebSocket HTTP/SSE fallback sink's translated
    /// origins must resolve ahead of the authored `ws(s)://` values carried
    /// by the shared prepared table. Unset preserves the ordinary
    /// authored-first selection.
    prefer_default_base_urls: bool,
}

impl<'a> MetadataHttpEndpointBinding<'a, RawEndpointConfig> {
    /// Bind a worker-local prepared endpoint directly from its metadata.
    pub fn from_prepared(
        endpoint: &'a dyn PreparedEndpoint,
        default_base_urls: &'a [String],
        model_name: &'a str,
    ) -> Self {
        Self {
            descriptor: endpoint.descriptor(),
            config: endpoint.config().as_raw(),
            default_base_urls,
            model_name,
            stream_framing: to_stream_framing(endpoint.response_framing()),
            prefer_default_base_urls: false,
        }
    }
}

impl<C: HttpEndpointConfigView + ?Sized> MetadataHttpEndpointBinding<'_, C> {
    /// Make the binding's default base URLs win over the endpoint's authored
    /// `urls`. Only a sink that deliberately translated its origins (the
    /// WebSocket HTTP/SSE fallback) sets this; everywhere else the authored
    /// `urls` keep priority.
    pub fn with_prefer_default_base_urls(mut self, prefer: bool) -> Self {
        self.prefer_default_base_urls = prefer;
        self
    }
}

fn to_stream_framing(framing: aiperf_core::endpoints::ResponseFraming) -> StreamFraming {
    match framing {
        aiperf_core::endpoints::ResponseFraming::Sse => StreamFraming::Sse,
        aiperf_core::endpoints::ResponseFraming::Ndjson => StreamFraming::Ndjson,
    }
}

impl<C: HttpEndpointConfigView + ?Sized> MetadataHttpEndpointBinding<'_, C> {
    fn selected_base_url(&self, url_index: Option<u32>) -> Result<&str, HttpEndpointBindingError> {
        let selected_index = url_index.unwrap_or(0) as usize;
        let base_urls = if (self.prefer_default_base_urls && !self.default_base_urls.is_empty())
            || self.config.urls().is_empty()
        {
            self.default_base_urls
        } else {
            self.config.urls()
        };
        let base_url = base_urls.get(selected_index).ok_or_else(|| {
            HttpEndpointBindingError::new(format!(
                "URL index {selected_index} is out of range for {} configured endpoints",
                base_urls.len()
            ))
        })?;
        Ok(base_url)
    }

    fn credential_origin_url(
        &self,
        authored_path: Option<&str>,
        url_index: Option<u32>,
    ) -> Result<String, HttpEndpointBindingError> {
        // Absolute request/config overrides select their own credential
        // authority. Ordinary endpoint paths and SageMaker paths use the base.
        if self.config.sagemaker().is_none()
            && let Some(target) = authored_path.or(self.config.path())
            && !target.starts_with('/')
        {
            return Ok(target.replace("{model_name}", self.model_name));
        }
        let base = self.selected_base_url(url_index)?;
        if base.to_ascii_lowercase().starts_with("http://")
            || base.to_ascii_lowercase().starts_with("https://")
        {
            Ok(base.to_owned())
        } else {
            let scheme = if self.config.sagemaker().is_some() {
                "https"
            } else {
                "http"
            };
            Ok(format!("{scheme}://{base}"))
        }
    }

    /// Resolve the dispatch URL without preparing headers, credentials, or I/O.
    pub(crate) fn endpoint_url(
        &self,
        authored_path: Option<&str>,
        streaming: bool,
        url_index: Option<u32>,
    ) -> Result<String, HttpEndpointBindingError> {
        let base_url = self.selected_base_url(url_index)?;
        // The SageMaker transport routes on the request body, never on the
        // endpoint type's path: its URL is `/endpoints/{name}/invocations…`
        // (or the verbatim `--endpoint` override), built by the wire layer's
        // `sagemaker_url`.
        if let Some(routing) = self.config.sagemaker() {
            return aiperf_core::transport_http_wire::transport::url::sagemaker_url(
                base_url,
                routing.endpoint_name.as_deref(),
                self.config.path(),
                streaming,
            )
            .map_err(|error| {
                HttpEndpointBindingError::new(format!(
                    "cannot build the SageMaker invocations URL for {base_url:?}: {error}"
                ))
            });
        }
        // A configured custom endpoint is always a path joined onto the base,
        // as in the oracle's `get_url`: leading `/` stripped, overlap with
        // the base path collapsed, and an empty path appending nothing.
        if authored_path.is_none()
            && let Some(custom) = self.config.path()
        {
            let custom = expand_model_name(custom, self.model_name);
            return build_url(base_url, &custom, &QueryParams::new()).map_err(|error| {
                HttpEndpointBindingError::new(format!(
                    "cannot append endpoint path {custom:?} to {base_url:?}: {error}"
                ))
            });
        }
        let target = authored_path
            .or_else(|| {
                streaming
                    .then_some(self.descriptor.streaming_path)
                    .flatten()
            })
            .or(self.descriptor.endpoint_path);
        match target {
            None => Ok(base_url.trim_end_matches('/').to_string()),
            Some(path) if path.starts_with('/') => {
                build_inference_url(base_url, path, self.model_name).map_err(|error| {
                    HttpEndpointBindingError::new(format!(
                        "cannot append endpoint path {path:?} to {base_url:?}: {error}"
                    ))
                })
            }
            Some(value) => {
                let value = value.replace("{model_name}", self.model_name);
                let Ok(parsed) = url::Url::parse(&value) else {
                    return Err(HttpEndpointBindingError::new(format!(
                        "per-request endpoint target {value:?} must be an absolute path or URL"
                    )));
                };
                // An absolute target replaces the base URL outright, so it must
                // name a scheme this transport can dial. Without this check the
                // value reaches `build_url`, whose `http://{base}` fallback
                // would rewrite an absolute `grpc://host/x` into the malformed —
                // but still parseable, hence silent — `http://grpc//host/x`.
                if !matches!(parsed.scheme(), "http" | "https") {
                    return Err(HttpEndpointBindingError::new(format!(
                        "per-request endpoint target {value:?} must be an http:// or https:// \
                         URL, got scheme {:?}",
                        parsed.scheme()
                    )));
                }
                Ok(value)
            }
        }
    }

    fn polling_options(&self) -> Result<Option<PollingOptions>, HttpEndpointBindingError> {
        if !self.descriptor.requires_polling {
            return Ok(None);
        }
        Ok(Some(PollingOptions {
            timeout_ns: seconds_to_ns(self.config.timeout_seconds(), "timeout_seconds")?,
            interval_ns: seconds_to_ns(
                self.config.polling_interval_seconds(),
                "polling_interval_seconds",
            )?,
            download_content: self.config.download_video_content(),
            max_redirects: video_download_max_redirects_from_env()
                .map_err(|error| HttpEndpointBindingError::new(error.to_string()))?,
        }))
    }
}

impl<C: HttpEndpointConfigView + ?Sized> HttpEndpointBinding
    for MetadataHttpEndpointBinding<'_, C>
{
    fn url_authorization(
        &self,
        endpoint_path: Option<&str>,
        streaming: bool,
        url_index: Option<u32>,
    ) -> Result<Option<String>, HttpEndpointBindingError> {
        // Explicit auth mechanisms (SigV4) own credentialing — including their
        // own userinfo refusal — so URL derivation stays out of their way.
        if self.config.auth_type().is_some() {
            return Ok(None);
        }
        // The auth source must be the URL value the dispatch actually selects,
        // arm by arm (the oracle derives auth per request). An absolute-URL
        // endpoint-path override wins over the base URL list in endpoint_url,
        // so its userinfo — never the selected base's — derives the header: a
        // base URL's credentials must never be dispatched to an override URL
        // (a credential leak across origins). The SageMaker arm builds its
        // invocations URL from the selected base, so it follows the index.
        if self.config.sagemaker().is_none() {
            let target = endpoint_path
                .or(self.config.path())
                .or_else(|| {
                    streaming
                        .then_some(self.descriptor.streaming_path)
                        .flatten()
                })
                .or(self.descriptor.endpoint_path)
                .map(|target| target.replace("{model_name}", self.model_name));
            if let Some(override_url) = target
                .as_deref()
                .filter(|target| !target.starts_with('/'))
                .filter(|target| url::Url::parse(target).is_ok())
            {
                return aiperf_core::transport_sdk::url_auth::raw_url_userinfo_basic(override_url)
                    .map_err(|error| {
                        HttpEndpointBindingError::new(format!(
                            "endpoint {:?} override URL credentials failed to derive: {}",
                            self.descriptor.id, error.message
                        ))
                    });
            }
        }
        // Derive from the same source the URL selection uses so the header
        // always matches the origin actually dialed: the translated defaults
        // when this binding prefers them (the WebSocket fallback), else the
        // authored URLs (raw authored text, so the `:@` marker the url crate
        // discards still derives).
        let selected = url_index.unwrap_or(0) as usize;
        let authored = self.config.urls();
        let source = if (self.prefer_default_base_urls || authored.is_empty())
            && !self.default_base_urls.is_empty()
        {
            self.default_base_urls.get(selected)
        } else {
            authored.get(selected)
        };
        let Some(raw) = source else {
            return Ok(None);
        };
        aiperf_core::transport_sdk::url_auth::raw_url_userinfo_basic(raw).map_err(|error| {
            HttpEndpointBindingError::new(format!(
                "endpoint {:?} base URL credentials failed to derive: {}",
                self.descriptor.id, error.message
            ))
        })
    }

    fn endpoint_id(&self) -> &str {
        self.descriptor.id
    }
    fn secret_values(&self) -> aiperf_core::model::exchange::redact::SecretValues {
        self.config.secret_values()
    }
    fn is_sensitive_header(&self, name: &str) -> bool {
        self.config.is_sensitive_header(name)
    }

    fn request_policy(
        &self,
        endpoint_path: Option<&str>,
        streaming: bool,
        url_index: Option<u32>,
    ) -> Result<HttpEndpointPolicy, HttpEndpointBindingError> {
        let content_type =
            self.config
                .request_content_type()
                .unwrap_or(if self.descriptor.requires_form_data {
                    RequestContentType::MultipartFormData
                } else {
                    RequestContentType::ApplicationJson
                });
        if self.descriptor.requires_form_data
            != matches!(content_type, RequestContentType::MultipartFormData)
        {
            return Err(HttpEndpointBindingError::new(format!(
                "endpoint {:?} requires_form_data={} but request content type is {:?}",
                self.descriptor.id, self.descriptor.requires_form_data, content_type
            )));
        }
        Ok(HttpEndpointPolicy {
            credential_origin_url: self.credential_origin_url(endpoint_path, url_index)?,
            url: self.endpoint_url(endpoint_path, streaming, url_index)?,
            content_type,
            polling: self.polling_options()?,
        })
    }

    fn decode_response(&self, response: &Response) -> Option<ServerResponse> {
        decode_response(response)
    }

    fn decode_sse_response(&self, message: &SseMessage) -> Option<ServerResponse> {
        decode_sse_response(message)
    }

    fn stream_framing(&self) -> StreamFraming {
        self.stream_framing
    }

    fn sagemaker_routing(
        &self,
    ) -> Option<&aiperf_core::model::exchange::endpoint::SageMakerRouting> {
        self.config.sagemaker()
    }

    fn sigv4_intent(&self) -> Result<Option<SigV4Request>, HttpEndpointBindingError> {
        // Signing comes only from explicit or transport-implied intent:
        // the automatic host-recognition fallback is removed.
        if self.config.auth_type() == Some(EndpointAuthType::Sigv4) {
            let region = self.config.aws_region().ok_or_else(|| {
                HttpEndpointBindingError::new(
                    "endpoint auth_type \"sigv4\" requires aws_region".to_owned(),
                )
            })?;
            // The SageMaker transport derives the signing scope from the
            // transport (the `sagemaker-runtime` API signs as `sagemaker`),
            // so an authored `aws_service` is optional there. An empty or
            // whitespace-only value falls back the same way (the oracle's
            // truthiness, matching the engine boundary's filter).
            let service = self
                .config
                .aws_service()
                .filter(|service| !service.trim().is_empty())
                .or_else(|| self.config.sagemaker().map(|_| "sagemaker"))
                .ok_or_else(|| {
                    HttpEndpointBindingError::new(
                        "endpoint auth_type \"sigv4\" requires aws_service".to_owned(),
                    )
                })?;
            return SigV4Request::explicit(
                region,
                service,
                self.config.aws_profile().map(str::to_owned),
            )
            .map(Some)
            .map_err(|error| {
                HttpEndpointBindingError::new(format!("invalid AWS SigV4 signing scope: {error}"))
            });
        }
        Ok(None)
    }
}

/// Decode one complete HTTP response into canonical endpoint data.
pub fn decode_response(response: &Response) -> Option<ServerResponse> {
    match response {
        Response::Sse(message) => decode_sse_response(message),
        Response::AwsEventStream(message) => decode_aws_eventstream_response(message),
        Response::Binary(response) => Some(ServerResponse {
            perf_ns: non_negative_ns(response.perf_ns),
            json: None,
            raw: None,
        }),
        Response::Text(response) => Some(ServerResponse {
            perf_ns: non_negative_ns(response.perf_ns),
            json: response.json(),
            raw: Some(response.text.clone()),
        }),
    }
}

/// Decode one AWS eventstream line into canonical endpoint data. The line
/// plays the SSE `data` packet's role: `[DONE]` and empty lines carry no
/// payload (the oracle's `get_json`), everything else parses as the chunk
/// JSON.
pub fn decode_aws_eventstream_response(
    message: &aiperf_core::model::exchange::measure::AwsEventStreamMessage,
) -> Option<ServerResponse> {
    if message.line.is_empty() || message.line == "[DONE]" {
        return None;
    }
    let json = serde_json::from_str(&message.line).ok();
    Some(ServerResponse {
        perf_ns: non_negative_ns(message.perf_ns),
        // `raw` is a fallback every reader consults only when `json` is absent
        // (the template and audio-transcription parsers). Retaining it beside a
        // decoded body copied the frame's text for nothing.
        raw: json.is_none().then(|| message.line.clone()),
        json,
    })
}

/// Per-thread `perf_ns` of every SSE value this thread decoded. A test-only
/// observation hook: compiled for this crate's own tests, and additionally
/// exposed under the `test-support` feature so a downstream crate's tests can
/// reach it (a dependency's own `#[cfg(test)]` items aren't visible outside
/// its own test build). Never enabled in production builds.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod test_hooks {
    thread_local! {
        pub static SSE_VALUE_DECODES: std::cell::RefCell<Vec<i64>> = const { std::cell::RefCell::new(Vec::new()) };
    }
}

/// Decode one SSE message into canonical endpoint data.
pub fn decode_sse_response(message: &SseMessage) -> Option<ServerResponse> {
    if message.is_done() {
        return None;
    }
    let raw = message.data()?;
    #[cfg(any(test, feature = "test-util"))]
    test_hooks::SSE_VALUE_DECODES.with(|decodes| decodes.borrow_mut().push(message.perf_ns));
    let json = serde_json::from_str(&raw).ok();
    Some(ServerResponse {
        perf_ns: non_negative_ns(message.perf_ns),
        // `raw` is a fallback every reader consults only when `json` is absent
        // (the template and audio-transcription parsers), so retaining it beside
        // a decoded body copied the frame's text — per generated token on a
        // chat/completions stream — for nothing.
        raw: json.is_none().then(|| raw.into_owned()),
        json,
    })
}

fn non_negative_ns(value: i64) -> u64 {
    u64::try_from(value).unwrap_or_default()
}

fn seconds_to_ns(seconds: f64, field: &str) -> Result<i64, HttpEndpointBindingError> {
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(HttpEndpointBindingError::new(format!(
            "{field} must be finite and non-negative, got {seconds}"
        )));
    }
    let nanos = seconds * 1_000_000_000.0;
    if nanos >= i64::MAX as f64 {
        return Err(HttpEndpointBindingError::new(format!(
            "{field} is too large to represent in nanoseconds"
        )));
    }
    Ok(nanos.round() as i64)
}

#[cfg(test)]
mod tests;
