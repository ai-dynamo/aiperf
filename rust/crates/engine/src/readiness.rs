// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prepared online endpoint readiness over injected Clock and transport seams.
//!
//! The selected endpoint factory expands authored readiness policy into an
//! immutable plan and drives every `(profile URL, model)` target before artifact
//! creation.

use aiperf_core::model::exchange::headers::HeaderList;
use std::cell::RefCell;
#[cfg(feature = "grpc")]
use std::collections::BTreeMap;
use std::fmt;
use std::rc::Rc;
use std::sync::Arc;

#[cfg(feature = "grpc")]
use crate::grpc_wire::{
    GrpcClientConfig, GrpcErrorKind, GrpcRequestConfig, GrpcTransport, GrpcTransportError,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::cancellation::RunCancellation;
#[cfg(feature = "grpc")]
use aiperf_core::endpoints::models::EndpointError;
use aiperf_core::endpoints::{
    EndpointRegistry, PreparedGrpcReadinessRequest, PreparedReadinessRequest, RawEndpointConfig,
    ReadinessMethod, ReadinessPolicy, ReadinessSuccess,
};
#[cfg(feature = "grpc")]
use aiperf_core::grpc_protocols::GrpcStatusFacts;
use aiperf_core::model::exchange::endpoint::EndpointAuthType;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_core::transport_http_wire::client::wire_headers::HeaderDict;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::sigv4::SigV4Request;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use aiperf_core::transport_http_wire::transport::url::build_inference_url;
use anyhow::{Context, Result, anyhow, bail, ensure};
use async_trait::async_trait;
use bytes::Bytes;
use serde_json::Value;
use url::Url;

const GET_REQUEST_TIMEOUT_FLOOR_NS: i64 = 5_000_000_000;
const POST_REQUEST_TIMEOUT_FLOOR_NS: i64 = 30_000_000_000;

/// One normalized endpoint profile consumed by readiness preparation.
#[derive(Clone, Debug)]
pub struct ReadinessEndpointProfile {
    profile_id: String,
    endpoint_id: EndpointId,
    config: RawEndpointConfig,
    connection_reuse: ConnectionReuseStrategy,
    client: ClientConfig,
}

impl ReadinessEndpointProfile {
    /// Retain one coordinator-validated endpoint identity and policy.
    pub fn new(
        profile_id: impl Into<String>,
        endpoint_id: EndpointId,
        config: RawEndpointConfig,
        connection_reuse: ConnectionReuseStrategy,
        client: ClientConfig,
    ) -> Self {
        Self {
            profile_id: profile_id.into(),
            endpoint_id,
            config,
            connection_reuse,
            client,
        }
    }

    /// Run-local endpoint profile identity.
    pub fn profile_id(&self) -> &str {
        &self.profile_id
    }

    /// Canonical open endpoint dialect identity.
    pub fn endpoint_id(&self) -> &EndpointId {
        &self.endpoint_id
    }

    /// Coordinator-normalized endpoint policy.
    pub fn config(&self) -> &RawEndpointConfig {
        &self.config
    }

    /// Authored connection reuse strategy.
    pub const fn connection_reuse(&self) -> ConnectionReuseStrategy {
        self.connection_reuse
    }

    /// Fully validated client policy shared by the profile's native transport.
    pub fn client(&self) -> &ClientConfig {
        &self.client
    }
}

/// Borrowed inputs used to prepare one run's immutable readiness plan.
pub struct ReadinessPlanInput<'a> {
    /// Frozen endpoint factory registry selected by the runner image.
    pub endpoints: &'a EndpointRegistry,
    /// Normalized endpoint profiles in authored order.
    pub profiles: &'a [ReadinessEndpointProfile],
    /// Effective model names in model-selection order.
    pub models: &'a [String],
}

/// Side-effect-free factory for one prepared online readiness plan.
pub trait OnlineReadinessPlanFactory: fmt::Debug + Send + Sync {
    /// Resolve every endpoint-owned request without opening sockets or files.
    fn prepare(&self, input: ReadinessPlanInput<'_>) -> Result<Box<dyn PreparedOnlineReadiness>>;
}

/// One immutable readiness plan retained from pair preparation to execution.
#[async_trait(?Send)]
pub trait PreparedOnlineReadiness: fmt::Debug {
    /// Whether no endpoint profile enabled readiness.
    fn is_empty(&self) -> bool;

    /// Number of sequential targets: one per prepared probe, so a
    /// `wait_for_model_mode = "both"` profile contributes two per `(URL, model)`.
    fn target_count(&self) -> usize;

    /// Wait for every target through the injected Clock and transport.
    async fn wait(
        &self,
        clock: Rc<dyn Clock>,
        transport: Rc<dyn ReadinessTransport>,
        cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    ) -> Result<ReadinessReport>;
}

/// Factory for the control transport paired with a run-owned Clock.
pub trait ReadinessTransportFactory: fmt::Debug + Send + Sync {
    /// Build one transport used for the complete prepared plan.
    fn build(&self, clock: Rc<dyn Clock>) -> Rc<dyn ReadinessTransport>;
}

/// Transport-neutral execution seam for one readiness attempt.
#[async_trait(?Send)]
pub trait ReadinessTransport: fmt::Debug {
    /// Execute one exact prepared request within its Clock deadline.
    async fn execute(&self, request: ReadinessAttemptRequest) -> ReadinessAttemptResponse;
}

/// Endpoint-owned request shape for one readiness attempt.
#[derive(Clone, PartialEq)]
pub enum ReadinessAttemptKind {
    /// Endpoint-owned HTTP readiness request.
    Http {
        /// HTTP method selected by the endpoint.
        method: ReadinessMethod,
        /// Absolute request URL.
        url: String,
        /// HTTP request headers.
        headers: HeaderList,
        /// Optional decoded JSON body.
        body: Option<Value>,
    },
    /// Endpoint-owned byte-native gRPC readiness RPC.
    Grpc {
        /// Scheme-qualified gRPC authority with no inference path.
        authority: String,
        /// Fully encoded provider request and byte response predicate.
        request: PreparedGrpcReadinessRequest,
    },
}

impl fmt::Debug for ReadinessAttemptKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http {
                method,
                url,
                headers,
                body,
            } => formatter
                .debug_struct("Http")
                .field("method", method)
                .field("url", &shown_endpoint_url(url))
                .field("header_count", &headers.len())
                .field("has_body", &body.is_some())
                .finish(),
            Self::Grpc { authority, request } => formatter
                .debug_struct("Grpc")
                .field("authority", authority)
                .field("method", &request.request().method().path())
                .field("metadata_count", &request.headers.len())
                .finish(),
        }
    }
}

/// Exact request and trial deadline handed to a readiness transport.
#[derive(Clone)]
pub struct ReadinessAttemptRequest {
    kind: ReadinessAttemptKind,
    sigv4: Option<SigV4Request>,
    timeout_ns: i64,
    connection_reuse: ConnectionReuseStrategy,
    client: ClientConfig,
}

impl fmt::Debug for ReadinessAttemptRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ReadinessAttemptRequest")
            .field("kind", &self.kind)
            .field("timeout_ns", &self.timeout_ns)
            .field("sigv4", &self.sigv4)
            .field("connection_reuse", &self.connection_reuse)
            .field("client", &self.client)
            .finish_non_exhaustive()
    }
}

impl ReadinessAttemptRequest {
    /// Construct an unsigned transport fixture without exposing prepared-plan fields.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn unsigned_fixture(
        kind: ReadinessAttemptKind,
        timeout_ns: i64,
        connection_reuse: ConnectionReuseStrategy,
        client: ClientConfig,
    ) -> Self {
        assert!(
            timeout_ns > 0,
            "fixture readiness deadline must be positive"
        );
        Self {
            kind,
            sigv4: None,
            timeout_ns,
            connection_reuse,
            client,
        }
    }

    /// Transport-specific endpoint-owned request.
    pub const fn kind(&self) -> &ReadinessAttemptKind {
        &self.kind
    }

    /// HTTP method selected by the endpoint dialect, when this is HTTP.
    pub const fn method(&self) -> Option<ReadinessMethod> {
        match self.kind {
            ReadinessAttemptKind::Http { method, .. } => Some(method),
            ReadinessAttemptKind::Grpc { .. } => None,
        }
    }

    /// Absolute HTTP URL or scheme-qualified gRPC authority.
    pub fn url(&self) -> &str {
        match &self.kind {
            ReadinessAttemptKind::Http { url, .. } => url,
            ReadinessAttemptKind::Grpc { authority, .. } => authority,
        }
    }

    /// Endpoint-owned HTTP headers or gRPC metadata.
    pub fn headers(&self) -> &HeaderList {
        match &self.kind {
            ReadinessAttemptKind::Http { headers, .. } => headers,
            ReadinessAttemptKind::Grpc { request, .. } => &request.headers,
        }
    }

    /// Optional decoded JSON request body; gRPC health requests have none.
    pub fn body(&self) -> Option<&Value> {
        match &self.kind {
            ReadinessAttemptKind::Http { body, .. } => body.as_ref(),
            ReadinessAttemptKind::Grpc { .. } => None,
        }
    }

    /// Clock deadline for this trial.
    pub const fn timeout_ns(&self) -> i64 {
        self.timeout_ns
    }

    /// Authored connection reuse policy for this target.
    pub const fn connection_reuse(&self) -> ConnectionReuseStrategy {
        self.connection_reuse
    }

    /// Fully validated client policy shared by this target's native transport.
    pub fn client(&self) -> &ClientConfig {
        &self.client
    }
}

/// Minimal response facts consumed by an injected readiness classifier.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReadinessAttemptResponse {
    /// HTTP status when response headers were received.
    pub status: Option<u16>,
    /// Non-streaming response body, when retained.
    pub body: Option<String>,
    /// Whether the binding-owned gRPC readiness response decoded as healthy.
    pub grpc_healthy: Option<bool>,
    /// Structured transport diagnostic without request secrets.
    pub error: Option<String>,
}

/// Completed readiness totals retained for terminal diagnostics and run metadata.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadinessReport {
    /// Targets that reached the endpoint-owned success condition.
    pub targets_ready: usize,
    /// Total transport trials across all targets.
    pub trials: usize,
}

trait ReadinessResponseClassifier: fmt::Debug + Send + Sync {
    fn is_ready(&self, response: &ReadinessAttemptResponse) -> bool;

    /// Fatal, non-retryable rejection: `Some(diagnostic)` ends the probe with
    /// that cause instead of retrying until the readiness deadline. The default
    /// `None` keeps every response retryable.
    fn fatal_diagnostic(&self, _response: &ReadinessAttemptResponse) -> Option<String> {
        None
    }
}

#[derive(Debug)]
struct SuccessfulHttpStatus;

impl ReadinessResponseClassifier for SuccessfulHttpStatus {
    fn is_ready(&self, response: &ReadinessAttemptResponse) -> bool {
        response
            .status
            .is_some_and(|status| (200..300).contains(&status))
    }
}

#[derive(Debug)]
struct ListedModel {
    model: String,
}

impl ReadinessResponseClassifier for ListedModel {
    fn is_ready(&self, response: &ReadinessAttemptResponse) -> bool {
        if response.status != Some(200) {
            return false;
        }
        let Some(body) = response.body.as_deref() else {
            return false;
        };
        let Ok(Value::Object(payload)) = serde_json::from_str::<Value>(body) else {
            return false;
        };
        payload
            .get("data")
            .and_then(Value::as_array)
            .is_some_and(|models| {
                models.iter().any(|entry| {
                    entry
                        .as_object()
                        .and_then(|model| model.get("id"))
                        .and_then(Value::as_str)
                        == Some(self.model.as_str())
                })
            })
    }
}

#[derive(Debug)]
struct NonServerError;

impl ReadinessResponseClassifier for NonServerError {
    fn is_ready(&self, response: &ReadinessAttemptResponse) -> bool {
        response.status.is_some_and(|status| status < 500)
    }
}

#[derive(Debug)]
struct GrpcReady;

impl ReadinessResponseClassifier for GrpcReady {
    fn is_ready(&self, response: &ReadinessAttemptResponse) -> bool {
        response.grpc_healthy == Some(true)
    }
}

/// Fail-closed wrapper for a SigV4-signed probe.
///
/// A signed probe refused on its credentials is treated as terminal rather
/// than retried: the usual causes (misconfigured credentials, region, or
/// service; an IAM denial; a WAF rule; an unrouted path) are not fixed by
/// retrying, and `NonServerError`'s `status < 500` acceptance would otherwise
/// read that refusal as ready. A just-changed IAM policy or role is the one
/// cause that can clear on its own, so the diagnostic tells the operator to
/// wait for propagation and re-run. Unsigned probes keep their endpoint-owned
/// classification: a bare probe against an auth-required endpoint is expected
/// to answer 401, and `NonServerError` deliberately accepts it as liveness.
///
/// This matches Python AIPerf's `_raise_if_signed_auth_rejected`
/// (`ai-dynamo/aiperf@62510dc2b`): it runs before the `< 500` acceptance on the
/// inference probe, on the models listing, and on the models-404 base-URL
/// fallback.
#[derive(Debug)]
struct SignedCredentials {
    inner: Arc<dyn ReadinessResponseClassifier>,
}

/// AWS credential-rejection error codes recognized in a signed probe's HTTP
/// 400 body. Expired session credentials and malformed signing are the common
/// real-world bad-credential modes, and the status alone is not decisive: AWS
/// returns some of these as 400 (`IncompleteSignature`, `RequestExpired`) and
/// others as 403 (`ExpiredTokenException`, `SignatureDoesNotMatch`), so the
/// body's error code carries the decision. `AccessDeniedException` is normally
/// 403 — already fatal above — and is listed so a service that surfaces it as
/// 400 is still diagnosed.
const AWS_CREDENTIAL_ERROR_CODES: &[&str] = &[
    "ExpiredTokenException",
    "ExpiredToken",
    "RequestExpired",
    "IncompleteSignatureException",
    "IncompleteSignature",
    "InvalidSignatureException",
    "SignatureDoesNotMatch",
    "AccessDeniedException",
    "AuthFailure",
    "InvalidClientTokenId",
    "UnrecognizedClientException",
];

/// The AWS credential-rejection code named by a response body's structured
/// error fields, if any.
///
/// Only parsed error-code fields are consulted, never free text: a body that
/// merely echoes a token — a request-echoing proxy, or a message such as "the
/// model 'ExpiredToken' does not exist" — must not be read as a credential
/// refusal and fail readiness on a healthy endpoint.
///
/// A rejection signalled only by the `x-amzn-ErrorType` response header is not
/// covered: `ReadinessAttemptResponse` carries no headers, so that class keeps
/// the endpoint-owned `< 500` acceptance.
fn aws_credential_error_code(body: Option<&str>) -> Option<&'static str> {
    let payload: Value = serde_json::from_str(body?).ok()?;
    let code = ["__type", "code", "Code", "ErrorCode"]
        .iter()
        .find_map(|field| payload.get(*field).and_then(Value::as_str))
        .or_else(|| {
            payload
                .get("error")
                .and_then(|error| error.get("code"))
                .and_then(Value::as_str)
        })?;
    // `__type` carries a namespaced form, e.g.
    // `com.amazon.coral.service#ExpiredTokenException`.
    let code = code.rsplit('#').next().unwrap_or(code);
    AWS_CREDENTIAL_ERROR_CODES
        .iter()
        .copied()
        .find(|known| *known == code)
}

impl ReadinessResponseClassifier for SignedCredentials {
    fn is_ready(&self, response: &ReadinessAttemptResponse) -> bool {
        self.inner.is_ready(response)
    }

    fn fatal_diagnostic(&self, response: &ReadinessAttemptResponse) -> Option<String> {
        let rejection = match response.status {
            Some(status @ (401 | 403)) => format!("HTTP {status}"),
            // HTTP 400 is equally the ordinary bad-request status, so only a
            // body naming a credential error in a structured error-code field
            // is fatal; any other 400 keeps the endpoint-owned acceptance
            // rather than turning a rejected probe payload into a credential
            // diagnosis.
            Some(400) => {
                let code = aws_credential_error_code(response.body.as_deref())?;
                format!("HTTP 400 ({code})")
            }
            _ => return None,
        };
        // The cause is offered, not asserted: a valid signature still draws
        // 401/403 from an IAM policy denial, a WAF rule, or a path the endpoint
        // does not route. API Gateway — whose `execute-api` is this feature's
        // headline target — answers an unrouted path with 403 "Missing
        // Authentication Token", which points at the URL rather than the
        // signature.
        let detail = response
            .body
            .as_deref()
            .or(response.error.as_deref())
            .unwrap_or_default();
        let cause = if detail
            .to_ascii_lowercase()
            .contains("missing authentication token")
        {
            "API Gateway returns this for a path it does not route, so the URL is the likely \
             problem rather than the signature: check the endpoint path against the deployed route"
        } else {
            "the credentials, region, or service used to sign it may be misconfigured (check \
             aws_region, aws_service and the resolved AWS credentials); an IAM policy denial, a \
             WAF rule, or a path the endpoint does not route all return this on a valid signature \
             too"
        };
        Some(format!(
            "the endpoint rejected the SigV4-signed readiness probe with {rejection}: {cause}. \
             A just-attached IAM policy or role can take seconds to propagate, so if the \
             credentials or policy changed moments ago, wait for that to settle and re-run. \
             Otherwise preflight stops here rather than retrying to the readiness deadline. \
             To skip the probe, pass --wait-for-model-timeout 0; for an endpoint that forbids \
             model listing but serves inference, pass --wait-for-model-mode inference"
        ))
    }
}

fn readiness_classifier(success: &ReadinessSuccess) -> Arc<dyn ReadinessResponseClassifier> {
    match success {
        ReadinessSuccess::SuccessfulStatus => Arc::new(SuccessfulHttpStatus),
        ReadinessSuccess::ModelListed(model) => Arc::new(ListedModel {
            model: model.clone(),
        }),
        ReadinessSuccess::NonServerError => Arc::new(NonServerError),
    }
}

#[derive(Debug)]
enum PreparedReadinessSuccess {
    Http(ReadinessSuccess),
    Grpc,
}

struct PreparedReadinessTarget {
    profile_id: String,
    model: String,
    /// Authored base URL for this target, used verbatim in progress and
    /// timeout diagnostics so operators can correlate the failing endpoint.
    base_url: String,
    request: ReadinessAttemptRequest,
    /// Endpoint-owned success condition, retained to pick the exact progress
    /// message (model listing vs. inference liveness) and to gate the
    /// models-mode base-URL fallback.
    success: PreparedReadinessSuccess,
    /// Base-URL `GET` issued when a models-listing probe returns 404, allowing a
    /// responsive server without a model-list endpoint to satisfy liveness.
    fallback: Option<ReadinessAttemptRequest>,
    timeout_ns: i64,
    interval_ns: i64,
    request_timeout_floor_ns: i64,
    classifier: Arc<dyn ReadinessResponseClassifier>,
}

/// One configured endpoint URL as it may appear in a progress line or a
/// diagnostic: userinfo and credential-bearing query parameters are redacted
/// first.
///
/// A readiness target's URL is operator-authored and may embed credentials in
/// its userinfo. These lines reach a persisted run log — routinely shared,
/// attached to bug reports and archived with results — so the raw URL must
/// never be printed. Redacting at the emission site rather than relying on the
/// CLI's value-scrub layer is deliberate: that layer only records credentials
/// at or above its minimum length, so a shorter userinfo would survive
/// verbatim. The primitive is the shared
/// [`aiperf_core::model::exchange::redact::redact_url`], the same one the model-discovery
/// diagnostics already use.
fn shown_endpoint_url(url: &str) -> String {
    aiperf_core::model::exchange::redact::redact_url(url)
}

impl PreparedReadinessTarget {
    /// The terminal error for a fatal, non-retryable rejection, carrying the
    /// classifier's cause and the endpoint identity an operator correlates on.
    fn fatal_error(&self, diagnostic: &str) -> anyhow::Error {
        anyhow!(
            "readiness probe for profile {:?}, model {:?} at {} failed: {diagnostic}",
            self.profile_id,
            self.model,
            shown_endpoint_url(&self.base_url)
        )
    }

    /// Emit the endpoint-appropriate readiness-ready progress line.
    ///
    /// Message wording is a compatibility contract for log-scraping consumers.
    fn log_ready(&self, trials: usize, response: &ReadinessAttemptResponse) {
        match &self.success {
            PreparedReadinessSuccess::Http(ReadinessSuccess::ModelListed(_)) => {
                // Keep `Model '<id>' ready` stable for readiness-log consumers.
                tracing::info!(
                    "Model '{}' ready at {} after {} attempt(s)",
                    self.model,
                    shown_endpoint_url(&self.base_url),
                    trials
                );
            }
            PreparedReadinessSuccess::Http(ReadinessSuccess::NonServerError) => {
                let status = response
                    .status
                    .map_or_else(|| "unknown".to_owned(), |value| value.to_string());
                // Keep the capitalized prefix stable for readiness-log consumers.
                tracing::info!(
                    "Inference probe ready at {} (status={}, attempt {})",
                    shown_endpoint_url(self.request.url()),
                    status,
                    trials
                );
            }
            PreparedReadinessSuccess::Http(ReadinessSuccess::SuccessfulStatus) => {
                tracing::info!(
                    url = %shown_endpoint_url(self.request.url()),
                    trials,
                    "readiness: endpoint ready"
                );
            }
            PreparedReadinessSuccess::Grpc => {
                tracing::info!(
                    authority = %shown_endpoint_url(self.request.url()),
                    trials,
                    "readiness: gRPC endpoint ready"
                );
            }
        }
    }

    /// Emit the endpoint-appropriate retry progress line.
    fn log_retry(&self, trials: usize, response: &ReadinessAttemptResponse, interval_s: f64) {
        let status = readiness_response_status(response);
        match &self.success {
            PreparedReadinessSuccess::Http(ReadinessSuccess::ModelListed(_))
                if response.status == Some(200) =>
            {
                tracing::warn!(
                    model = %self.model,
                    url = %shown_endpoint_url(self.request.url()),
                    trials,
                    interval_s,
                    "readiness: model not yet listed, retrying"
                );
            }
            PreparedReadinessSuccess::Http(ReadinessSuccess::NonServerError) => {
                tracing::warn!(
                    url = %shown_endpoint_url(self.request.url()),
                    status = %status,
                    trials,
                    interval_s,
                    "readiness: inference probe returned error, retrying"
                );
            }
            PreparedReadinessSuccess::Grpc if response.grpc_healthy == Some(false) => {
                tracing::warn!(
                    authority = %shown_endpoint_url(self.request.url()),
                    trials,
                    interval_s,
                    "readiness: gRPC endpoint is not healthy yet, retrying"
                );
            }
            _ => {
                tracing::warn!(
                    url = %shown_endpoint_url(self.request.url()),
                    status = %status,
                    trials,
                    interval_s,
                    "readiness: probe returned error, retrying"
                );
            }
        }
    }
}

impl fmt::Debug for PreparedReadinessTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedReadinessTarget")
            .field("profile_id", &self.profile_id)
            .field("model", &self.model)
            .field("kind", &self.request.kind)
            .field("timeout_ns", &self.timeout_ns)
            .field("interval_ns", &self.interval_ns)
            .finish_non_exhaustive()
    }
}

/// Native transport-neutral adapter from endpoint-owned readiness policies.
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeReadinessPlanFactory;

impl OnlineReadinessPlanFactory for NativeReadinessPlanFactory {
    fn prepare(&self, input: ReadinessPlanInput<'_>) -> Result<Box<dyn PreparedOnlineReadiness>> {
        let mut targets = Vec::new();

        for profile in input.profiles {
            let endpoint = input
                .endpoints
                .prepare(&profile.endpoint_id, profile.config.clone())
                .with_context(|| {
                    format!(
                        "preparing readiness endpoint profile {:?}",
                        profile.profile_id
                    )
                })?;
            let effective = endpoint.config().to_raw();
            // Positive-timeout native vLLM health and discovery use a
            // runtime-owned four-RPC preflight. Do not duplicate it through
            // the generic endpoint readiness policy.
            if profile.endpoint_id.as_str() == "vllm_grpc_generate" {
                continue;
            }
            if effective.wait_for_model_timeout <= 0.0 {
                continue;
            }
            ensure!(
                !input.models.is_empty(),
                "readiness profile {:?} requires at least one model",
                profile.profile_id
            );
            let timeout_ns =
                positive_seconds_to_ns(effective.wait_for_model_timeout, "wait_for_model_timeout")?;
            let interval_ns = positive_seconds_to_ns(
                effective.wait_for_model_interval,
                "wait_for_model_interval",
            )?;

            for base_url in &effective.urls {
                for model in input.models {
                    let policy = endpoint.readiness_policy(model).with_context(|| {
                        format!(
                            "preparing readiness policy for profile {:?}, model {model:?}",
                            profile.profile_id
                        )
                    })?;
                    match policy {
                        ReadinessPolicy::Request(request) => {
                            let classifier = readiness_classifier(&request.success);
                            targets.push(prepare_target(
                                profile,
                                base_url,
                                model,
                                request,
                                timeout_ns,
                                interval_ns,
                                classifier,
                            )?);
                        }
                        ReadinessPolicy::Requests(requests) => {
                            ensure!(
                                !requests.is_empty(),
                                "endpoint {:?} returned an empty readiness policy for profile {:?}, model {model:?}",
                                profile.endpoint_id,
                                profile.profile_id
                            );
                            for request in requests {
                                let classifier = readiness_classifier(&request.success);
                                targets.push(prepare_target(
                                    profile,
                                    base_url,
                                    model,
                                    request,
                                    timeout_ns,
                                    interval_ns,
                                    classifier,
                                )?);
                            }
                        }
                        ReadinessPolicy::Unsupported { reason } => {
                            bail!(
                                "endpoint {:?} does not provide readiness for profile {:?}, model {model:?}{}",
                                profile.endpoint_id,
                                profile.profile_id,
                                unsupported_reason_suffix(reason)
                            )
                        }
                        ReadinessPolicy::Grpc(request) => {
                            targets.push(prepare_grpc_target(
                                profile,
                                base_url,
                                model,
                                request,
                                timeout_ns,
                                interval_ns,
                            )?);
                        }
                    }
                }
            }
        }

        Ok(Box::new(NativePreparedOnlineReadiness { targets }))
    }
}

/// Bounded single-trial deadline for one served-model discovery listing.
///
/// Discovery is a one-shot query issued while a run is still being planned, so
/// it deliberately does not inherit the readiness retry loop: an authored
/// `wait_for_model_timeout` bounds *readiness*, and its zero value (readiness
/// disabled) must still leave discovery possible.
const MODEL_DISCOVERY_TIMEOUT_NS: i64 = 30_000_000_000;

/// Query one endpoint profile's served-model listing.
///
/// Readiness answers "is the model I authored served?"; discovery answers "what
/// does this endpoint serve?" for a run that authored no model. The caller
/// decides whether the answer is usable — this reports the listing in listing
/// order, and refuses when the dialect declares no listing or when the
/// endpoint's own URLs disagree about what they serve.
pub async fn discover_served_models(
    profile: &ReadinessEndpointProfile,
    endpoints: &EndpointRegistry,
    transport: Rc<dyn ReadinessTransport>,
) -> Result<Vec<String>> {
    let mut raw = profile.config.clone();
    // The dialect's listing request is the `models` half of its readiness
    // policy, so force that mode: a profile authored for inference-only
    // readiness must still yield the listing request here. The mode is only
    // meaningful with a positive timeout, and the endpoint's own validation
    // enforces that pairing, so the probe config carries the discovery
    // deadline it actually uses. This config is throwaway — it derives the
    // listing request and nothing else — so the run's authored readiness
    // policy is untouched.
    raw.wait_for_model_mode = "models".to_owned();
    raw.wait_for_model_mode_set = true;
    raw.wait_for_model_timeout = MODEL_DISCOVERY_TIMEOUT_NS as f64 / 1_000_000_000.0;
    let endpoint = endpoints
        .prepare(&profile.endpoint_id, raw)
        .with_context(|| {
            format!(
                "preparing model discovery for profile {:?}",
                profile.profile_id
            )
        })?;
    let effective = endpoint.config().to_raw();
    ensure!(
        !effective.urls.is_empty(),
        "model discovery for profile {:?} requires at least one endpoint URL",
        profile.profile_id
    );
    // The listing request is model-independent — it is the same GET for every
    // model, and the classifier it carries is unused here — so the empty model
    // name only satisfies the dialect's policy signature.
    let policy = endpoint.readiness_policy("").with_context(|| {
        format!(
            "preparing the model listing for profile {:?}",
            profile.profile_id
        )
    })?;
    let listing = match policy {
        ReadinessPolicy::Request(request) => request,
        ReadinessPolicy::Requests(requests) => requests
            .into_iter()
            .find(|request| request.method == ReadinessMethod::Get)
            .ok_or_else(|| {
                anyhow!(
                    "endpoint {:?} declares no model listing; pass --model <name>",
                    profile.endpoint_id
                )
            })?,
        ReadinessPolicy::Unsupported { reason } => bail!(
            "endpoint {:?} declares no model listing; pass --model <name>{}",
            profile.endpoint_id,
            unsupported_reason_suffix(reason)
        ),
        ReadinessPolicy::Grpc(_) => bail!(
            "endpoint {:?} declares no model listing; pass --model <name>",
            profile.endpoint_id
        ),
    };
    // A dialect's readiness GET is not necessarily a listing: several dialects
    // declare a liveness probe at `/`, and an authored `readiness_path` replaces
    // the dialect's policy outright. Only `ModelListed` marks the request that
    // answers "what do you serve?", so anything else is refused here rather than
    // read as a listing that happens to lack `data` — naming the override when
    // that is what shadowed the listing, so the refusal points at the cause.
    ensure!(
        matches!(listing.success, ReadinessSuccess::ModelListed(_)),
        "{}; pass --model <name>",
        if profile.config.readiness_path.is_some() {
            format!(
                "the authored readiness_path on endpoint {:?} replaces its model listing, \
                 so this endpoint cannot be discovered from",
                profile.endpoint_id
            )
        } else {
            format!(
                "endpoint {:?} declares no model listing",
                profile.endpoint_id
            )
        }
    );
    ensure!(
        listing.method == ReadinessMethod::Get,
        "endpoint {:?} declares a non-GET model listing",
        profile.endpoint_id
    );
    ensure!(
        listing.path.starts_with('/'),
        "the model listing path for profile {:?} must be absolute",
        profile.profile_id
    );

    let mut discovered: Option<(String, Vec<String>)> = None;
    // Signing credentials resolve once for the whole probe, not per URL: an
    // AWS credential resolution is not free, and every URL shares one scope.
    let sigv4 = readiness_sigv4(profile)?;
    for base_url in &effective.urls {
        let mut headers = listing.headers.clone();
        // URL-embedded credentials attach exactly as they do for readiness
        // targets: the oracle derives auth from each request's own URL.
        if profile.config.auth_type.is_none()
            && let Some(authorization) =
                aiperf_core::transport_sdk::url_auth::raw_url_userinfo_basic(base_url)
                    .map_err(|error| anyhow!(error.message))?
        {
            ensure!(
                !headers
                    .keys()
                    .any(|name| name.eq_ignore_ascii_case("authorization")),
                "Cannot combine AUTHORIZATION header with AUTH argument or credentials encoded in URL"
            );
            headers.insert("Authorization".to_string(), authorization);
        }
        // Diagnostics name the endpoint so an operator can correlate the
        // failure, but a configured URL may carry credentials in its userinfo
        // or query, so every URL this probe reports is redacted first.
        let shown_url = shown_endpoint_url(base_url);
        let url = origin_relative_readiness_url(base_url, &listing.path)
            .with_context(|| format!("composing the model listing URL for {shown_url}"))?;
        let response = transport
            .execute(ReadinessAttemptRequest {
                kind: ReadinessAttemptKind::Http {
                    method: ReadinessMethod::Get,
                    url,
                    headers,
                    body: None,
                },
                sigv4: sigv4.clone(),
                timeout_ns: MODEL_DISCOVERY_TIMEOUT_NS,
                connection_reuse: profile.connection_reuse,
                client: profile.client.clone(),
            })
            .await;
        let models = parse_listed_models(&response)
            .with_context(|| format!("reading the model listing at {shown_url}"))?;
        match &discovered {
            None => discovered = Some((shown_url, models)),
            // Replicas of one server list the same models. A disagreement means
            // the endpoint is not one served model set, so refuse rather than
            // silently benchmark whichever replica answered first.
            Some((first, expected)) => ensure!(
                expected == &models,
                "endpoint URLs disagree about the served models: {first} lists {expected:?}, \
                 {shown_url} lists {models:?}"
            ),
        }
    }
    Ok(discovered.map_or_else(Vec::new, |(_, models)| models))
}

/// The served model ids in one listing response, in listing order.
fn parse_listed_models(response: &ReadinessAttemptResponse) -> Result<Vec<String>> {
    if let Some(error) = &response.error {
        bail!("{error}");
    }
    let status = response
        .status
        .ok_or_else(|| anyhow!("the endpoint returned no response"))?;
    ensure!(status == 200, "the endpoint answered HTTP {status}");
    let body = response
        .body
        .as_deref()
        .ok_or_else(|| anyhow!("the endpoint returned no listing body"))?;
    let payload: Value = serde_json::from_str(body).context("the model listing was not JSON")?;
    let data = payload
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("the model listing carried no `data` array"))?;
    let mut models: Vec<String> = Vec::new();
    for entry in data {
        // Every `data[]` entry is a model object, so an entry without a usable
        // string `id` means the listing is not fully readable. Skipping it
        // would let a partially-readable listing read as an unambiguous
        // single-model endpoint, so refuse instead.
        let id = entry
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .ok_or_else(|| anyhow!("a model listing entry carried no non-empty string `id`"))?;
        if !models.iter().any(|seen| seen == id) {
            models.push(id.to_owned());
        }
    }
    Ok(models)
}

fn prepare_target(
    profile: &ReadinessEndpointProfile,
    base_url: &str,
    model: &str,
    request: PreparedReadinessRequest,
    timeout_ns: i64,
    interval_ns: i64,
    classifier: Arc<dyn ReadinessResponseClassifier>,
) -> Result<PreparedReadinessTarget> {
    ensure!(
        request.path.starts_with('/'),
        "readiness path for profile {:?} must be absolute",
        profile.profile_id
    );
    // URL-embedded credentials attach per readiness target from its concrete
    // base URL — the same per-URL derivation the inference path's endpoint
    // binding applies (the oracle derives auth from each request's own URL).
    // Without it, format_headers' validate-only composition sends readiness
    // probes unauthenticated against auth-required endpoints (a bare
    // GET /v1/models answers 401). An explicit auth
    // mechanism (SigV4) owns credentialing — including its own userinfo
    // refusal — so derivation stays out of its way. The construction-time
    // validation in the endpoint's format_headers already refused an authored
    // Authorization over URL credentials; a header still present here means a
    // bypassed seam, so fail closed rather than silently prefer one source.
    let mut request = request;
    if profile.config.auth_type.is_none()
        && let Some(authorization) =
            aiperf_core::transport_sdk::url_auth::raw_url_userinfo_basic(base_url)
                .map_err(|error| anyhow!(error.message))?
    {
        ensure!(
            !request
                .headers
                .keys()
                .any(|name| name.eq_ignore_ascii_case("authorization")),
            "Cannot combine AUTHORIZATION header with AUTH argument or credentials encoded in URL"
        );
        request
            .headers
            .insert("Authorization".to_string(), authorization);
    }
    // Readiness path composition follows its own oracle rather than benchmark
    // dispatch: custom paths concatenate without overlap removal or model
    // expansion, and a non-root base path is the whole default inference route
    // for oracle-defined probes. The native-only token generators require 2xx
    // and have no oracle readiness policy, so their probes keep dispatch URL
    // construction instead of turning an unrouted response into a timeout.
    // Models listings append their path to the base. Other health probes and
    // native-only model discovery retain origin-relative replacement semantics.
    // Prepared transport preserves the resulting raw query and fragment state.
    let url = match request.method {
        ReadinessMethod::Post if matches!(request.success, ReadinessSuccess::SuccessfulStatus) => {
            http_url_path_range(base_url)?;
            build_inference_url(base_url, &request.path, model).map_err(Into::into)
        }
        ReadinessMethod::Post => {
            inference_readiness_url(base_url, &request.path, profile.config.path.as_deref())
        }
        ReadinessMethod::Get if matches!(request.success, ReadinessSuccess::ModelListed(_)) => {
            models_readiness_url(base_url, &request.path)
        }
        ReadinessMethod::Get => origin_relative_readiness_url(base_url, &request.path),
    }
    .with_context(|| {
        format!(
            "composing readiness URL for profile {:?}",
            profile.profile_id
        )
    })?;
    let request_timeout_floor_ns = match request.method {
        ReadinessMethod::Get => {
            ensure!(
                request.body.is_none(),
                "GET readiness request for profile {:?} cannot carry a JSON body",
                profile.profile_id
            );
            GET_REQUEST_TIMEOUT_FLOOR_NS
        }
        ReadinessMethod::Post => POST_REQUEST_TIMEOUT_FLOOR_NS,
    };
    let success = request.success.clone();
    // Signing credentials resolve once for the whole target: the same scope
    // signs the primary probe and the models-404 fallback.
    let sigv4 = readiness_sigv4(profile)?;
    // A models-listing probe accepts a responsive-but-listless server: when
    // GET /v1/models 404s (endpoint disabled or unimplemented), a plain 2xx on
    // the base URL proves the stack is up. Only this success mode declares the
    // fallback; inference/liveness probes never fall back.
    let fallback = if matches!(success, ReadinessSuccess::ModelListed(_)) {
        let fallback_url = base_url.to_owned();
        Some(ReadinessAttemptRequest {
            kind: ReadinessAttemptKind::Http {
                method: ReadinessMethod::Get,
                url: fallback_url,
                headers: request.headers.clone(),
                body: None,
            },
            sigv4: sigv4.clone(),
            timeout_ns,
            connection_reuse: profile.connection_reuse,
            client: profile.client.clone(),
        })
    } else {
        None
    };
    // A signed probe fails closed on credential rejection; an unsigned probe
    // keeps its endpoint-owned classification.
    let classifier: Arc<dyn ReadinessResponseClassifier> = if sigv4.is_some() {
        Arc::new(SignedCredentials { inner: classifier })
    } else {
        classifier
    };
    Ok(PreparedReadinessTarget {
        profile_id: profile.profile_id.clone(),
        model: model.to_owned(),
        base_url: base_url.to_owned(),
        success: PreparedReadinessSuccess::Http(success),
        fallback,
        request: ReadinessAttemptRequest {
            kind: ReadinessAttemptKind::Http {
                method: request.method,
                url,
                headers: request.headers,
                body: request.body,
            },
            sigv4,
            timeout_ns,
            connection_reuse: profile.connection_reuse,
            client: profile.client.clone(),
        },
        timeout_ns,
        interval_ns,
        request_timeout_floor_ns,
        classifier,
    })
}

fn prepare_grpc_target(
    profile: &ReadinessEndpointProfile,
    base_url: &str,
    model: &str,
    request: PreparedGrpcReadinessRequest,
    timeout_ns: i64,
    interval_ns: i64,
) -> Result<PreparedReadinessTarget> {
    let authority = grpc_authority(base_url).with_context(|| {
        format!(
            "composing gRPC readiness authority for profile {:?}",
            profile.profile_id
        )
    })?;
    Ok(PreparedReadinessTarget {
        profile_id: profile.profile_id.clone(),
        model: model.to_owned(),
        base_url: base_url.to_owned(),
        request: ReadinessAttemptRequest {
            kind: ReadinessAttemptKind::Grpc { authority, request },
            sigv4: None,
            timeout_ns,
            connection_reuse: profile.connection_reuse,
            client: profile.client.clone(),
        },
        success: PreparedReadinessSuccess::Grpc,
        fallback: None,
        timeout_ns,
        interval_ns,
        request_timeout_floor_ns: interval_ns,
        classifier: Arc::new(GrpcReady),
    })
}

fn inference_readiness_url(
    base_url: &str,
    request_path: &str,
    custom_path: Option<&str>,
) -> Result<String> {
    let base_path_range = http_url_path_range(base_url)?;
    let base_path = &base_url[base_path_range.clone()];
    let path = match custom_path.filter(|path| !path.is_empty()) {
        Some(custom) => format!(
            "{}/{}",
            base_path.trim_end_matches('/'),
            custom.trim_start_matches('/')
        ),
        None if !base_path.is_empty() && base_path != "/" => {
            base_path.trim_end_matches('/').to_owned()
        }
        None => request_path.to_owned(),
    };
    Ok(replace_raw_url_path(base_url, base_path_range, &path))
}

fn models_readiness_url(base_url: &str, models_path: &str) -> Result<String> {
    let base_path_range = http_url_path_range(base_url)?;
    let path = format!(
        "{}{}",
        base_url[base_path_range.clone()].trim_end_matches('/'),
        models_path
    );
    Ok(replace_raw_url_path(base_url, base_path_range, &path))
}

/// Locate the raw path without canonicalizing the authored URL's other parts.
///
/// Readiness mirrors `urlsplit`/`urlunsplit`: query order, blank values,
/// fragments, explicit default ports, and literal placeholder braces stay as
/// authored. `Url` still validates the base, but its serialized form is not
/// used for the probe URL.
fn http_url_path_range(base_url: &str) -> Result<std::ops::Range<usize>> {
    let url = Url::parse(base_url)
        .with_context(|| format!("parsing base URL {:?}", shown_endpoint_url(base_url)))?;
    ensure!(
        matches!(url.scheme(), "http" | "https"),
        "native HTTP readiness requires an http:// or https:// URL"
    );
    let authority_start = base_url
        .find("://")
        .map(|index| index + 3)
        .ok_or_else(|| anyhow!("native HTTP readiness requires an absolute hierarchical URL"))?;
    let path_start = base_url[authority_start..]
        .find(['/', '?', '#'])
        .map_or(base_url.len(), |index| authority_start + index);
    if base_url.as_bytes().get(path_start) != Some(&b'/') {
        return Ok(path_start..path_start);
    }
    let path_end = base_url[path_start..]
        .find(['?', '#'])
        .map_or(base_url.len(), |index| path_start + index);
    Ok(path_start..path_end)
}

fn replace_raw_url_path(base_url: &str, path_range: std::ops::Range<usize>, path: &str) -> String {
    let suffix = &base_url[path_range.end..];
    let query_end = suffix.find('#').unwrap_or(suffix.len());
    let query = &suffix[..query_end];
    let fragment = &suffix[query_end..];
    let mut url = String::with_capacity(base_url.len() + path.len());
    url.push_str(&base_url[..path_range.start]);
    url.push_str(path);
    // `urlunsplit` emits delimiters only for nonempty query/fragment values.
    if query.len() > 1 {
        url.push_str(query);
    }
    if fragment.len() > 1 {
        url.push_str(fragment);
    }
    url
}

fn origin_relative_readiness_url(base_url: &str, path: &str) -> Result<String> {
    let mut url = Url::parse(base_url)
        .with_context(|| format!("parsing base URL {:?}", shown_endpoint_url(base_url)))?;
    ensure!(
        matches!(url.scheme(), "http" | "https"),
        "native HTTP readiness requires an http:// or https:// URL"
    );
    // Native-only health/discovery routes keep final trailing-slash
    // normalization while preserving the raw base query and fragment. Canonicalize
    // dot segments before the final trim so `/health/.` also becomes `/health`.
    // The HTTP client does not put the fragment on the wire.
    url.set_path(path);
    let normalized_path = url.path().trim_end_matches('/').to_owned();
    url.set_path(&normalized_path);
    Ok(url.into())
}

fn readiness_sigv4(profile: &ReadinessEndpointProfile) -> Result<Option<SigV4Request>> {
    // Authored intent is the only signing source: the sagemaker transport
    // rejects the readiness probe at configuration time, so there is no
    // host-derived signing and no unsigned fallback here.
    if profile.config.auth_type == Some(EndpointAuthType::Sigv4) {
        let region = profile.config.aws_region.as_deref().ok_or_else(|| {
            anyhow!(
                "readiness profile {:?} auth_type \"sigv4\" requires aws_region",
                profile.profile_id
            )
        })?;
        let service = profile.config.aws_service.as_deref().ok_or_else(|| {
            anyhow!(
                "readiness profile {:?} auth_type \"sigv4\" requires aws_service",
                profile.profile_id
            )
        })?;
        return SigV4Request::explicit(region, service, profile.config.aws_profile.clone())
            .map(Some)
            .map_err(|error| {
                anyhow!(
                    "readiness profile {:?} has an invalid AWS SigV4 signing scope: {error}",
                    profile.profile_id
                )
            });
    }
    Ok(None)
}

fn grpc_authority(base_url: &str) -> Result<String> {
    let url = Url::parse(base_url)
        .with_context(|| format!("parsing base URL {:?}", shown_endpoint_url(base_url)))?;
    ensure!(
        matches!(url.scheme(), "grpc" | "grpcs"),
        "native gRPC readiness requires a grpc:// or grpcs:// URL"
    );
    ensure!(
        url.username().is_empty() && url.password().is_none(),
        "gRPC readiness URLs must not contain user information"
    );
    ensure!(
        matches!(url.path(), "" | "/") && url.query().is_none() && url.fragment().is_none(),
        "gRPC readiness URLs must contain only a scheme and authority"
    );
    let host = url.host().ok_or_else(|| {
        anyhow!(
            "gRPC readiness URL {:?} is missing a host",
            shown_endpoint_url(base_url)
        )
    })?;
    let host = match host {
        url::Host::Domain(host) => host.to_owned(),
        url::Host::Ipv4(host) => host.to_string(),
        url::Host::Ipv6(host) => format!("[{host}]"),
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
    ensure!(
        nanoseconds < i64::MAX as f64,
        "{field} exceeds the native Clock range"
    );
    let nanoseconds = nanoseconds.round() as i64;
    ensure!(
        nanoseconds > 0,
        "{field} must be at least one native Clock nanosecond"
    );
    Ok(nanoseconds)
}

#[derive(Debug)]
struct NativePreparedOnlineReadiness {
    targets: Vec<PreparedReadinessTarget>,
}

#[async_trait(?Send)]
impl PreparedOnlineReadiness for NativePreparedOnlineReadiness {
    fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }

    fn target_count(&self) -> usize {
        self.targets.len()
    }

    async fn wait(
        &self,
        clock: Rc<dyn Clock>,
        transport: Rc<dyn ReadinessTransport>,
        cancellation: Option<RunCancellation>,
    ) -> Result<ReadinessReport> {
        // Keep this operator-facing message stable for log consumers.
        tracing::info!(
            targets = self.targets.len(),
            "Waiting for endpoint readiness across {} target(s)",
            self.targets.len(),
        );
        let mut report = ReadinessReport::default();
        for target in &self.targets {
            let trials = wait_for_target(
                target,
                clock.clone(),
                transport.as_ref(),
                cancellation.as_ref(),
            )
            .await?;
            report.targets_ready += 1;
            report.trials += trials;
        }
        Ok(report)
    }
}

async fn wait_for_target(
    target: &PreparedReadinessTarget,
    clock: Rc<dyn Clock>,
    transport: &dyn ReadinessTransport,
    cancellation: Option<&RunCancellation>,
) -> Result<usize> {
    let deadline_ns = clock
        .now_ns()
        .checked_add(target.timeout_ns)
        .ok_or_else(|| anyhow!("readiness deadline exceeds the native Clock range"))?;
    let mut trials = 0usize;
    let mut last_response = ReadinessAttemptResponse::default();
    let interval_s = target.interval_ns as f64 / 1_000_000_000.0;

    loop {
        let remaining_ns = deadline_ns.saturating_sub(clock.now_ns());
        if remaining_ns <= 0 {
            return Err(readiness_timeout(target, trials, &last_response));
        }
        trials += 1;
        let mut request = target.request.clone();
        request.timeout_ns =
            remaining_ns.min(target.interval_ns.max(target.request_timeout_floor_ns));
        let response = execute_readiness_attempt(transport, request, cancellation).await?;
        // A fatal rejection (a signed probe refused on its credentials) cannot
        // succeed on retry, so end the probe now with the actionable cause
        // instead of retrying until the readiness deadline. Checked before
        // `is_ready`, whose `NonServerError` acceptance would otherwise read a
        // 401/403 refusal as ready.
        if let Some(diagnostic) = target.classifier.fatal_diagnostic(&response) {
            return Err(target.fatal_error(&diagnostic));
        }
        if target.classifier.is_ready(&response) {
            target.log_ready(trials, &response);
            return Ok(trials);
        }
        // Models-listing probes accept a responsive base URL when the model
        // list is unavailable (404). The fallback is a single extra GET within
        // the same trial; a 2xx there proves liveness even without a catalog.
        if response.status == Some(404)
            && let Some(fallback) = &target.fallback
        {
            let fallback_remaining_ns = deadline_ns.saturating_sub(clock.now_ns());
            if fallback_remaining_ns > 0 {
                let mut fallback_request = fallback.clone();
                fallback_request.timeout_ns = fallback_remaining_ns
                    .min(target.interval_ns.max(target.request_timeout_floor_ns));
                let fallback_response =
                    execute_readiness_attempt(transport, fallback_request, cancellation).await?;
                // The fallback proves liveness, not the endpoint's success
                // condition, so its ready check stays a plain 2xx. A signed
                // credential rejection is still fatal here, so the fallback
                // reports the same diagnosis as the primary probe instead of
                // retrying to a generic readiness timeout.
                if let Some(diagnostic) = target.classifier.fatal_diagnostic(&fallback_response) {
                    return Err(target.fatal_error(&diagnostic));
                }
                if let Some(status) = fallback_response
                    .status
                    .filter(|status| (200..300).contains(status))
                {
                    tracing::warn!(
                        base_url = %shown_endpoint_url(&target.base_url),
                        status = status,
                        "readiness: /v1/models unavailable; base URL responded, accepting as ready"
                    );
                    return Ok(trials);
                }
            }
        }
        target.log_retry(trials, &response, interval_s);
        last_response = response;

        let remaining_ns = deadline_ns.saturating_sub(clock.now_ns());
        if remaining_ns <= 0 {
            return Err(readiness_timeout(target, trials, &last_response));
        }
        wait_for_readiness_interval(
            clock.clone(),
            target.interval_ns.min(remaining_ns),
            cancellation,
        )
        .await?;
    }
}

async fn execute_readiness_attempt(
    transport: &dyn ReadinessTransport,
    request: ReadinessAttemptRequest,
    cancellation: Option<&RunCancellation>,
) -> Result<ReadinessAttemptResponse> {
    let Some(cancellation) = cancellation else {
        return Ok(transport.execute(request).await);
    };
    if cancellation.is_cancelled() {
        return Err(anyhow::Error::new(
            aiperf_core::clock::cancellation::RunCancellationError("endpoint readiness cancelled"),
        ));
    }
    tokio::select! {
        biased;
        () = cancellation.cancelled() => Err(anyhow::Error::new(aiperf_core::clock::cancellation::RunCancellationError("endpoint readiness cancelled"))),
        response = transport.execute(request) => Ok(response),
    }
}

async fn wait_for_readiness_interval(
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
            aiperf_core::clock::cancellation::RunCancellationError("endpoint readiness cancelled"),
        ));
    }
    tokio::select! {
        biased;
        () = cancellation.cancelled() => Err(anyhow::Error::new(aiperf_core::clock::cancellation::RunCancellationError("endpoint readiness cancelled"))),
        () = clock.sleep(duration_ns) => Ok(()),
    }
}

fn readiness_timeout(
    target: &PreparedReadinessTarget,
    trials: usize,
    response: &ReadinessAttemptResponse,
) -> anyhow::Error {
    let status = readiness_response_status(response);
    let diagnostic = response
        .error
        .as_deref()
        .unwrap_or("no response diagnostic");
    anyhow!(
        "Timed out waiting for endpoint readiness for profile {:?}, model {:?} at {} after {trials} attempt(s); last status: {status} ({diagnostic})",
        target.profile_id,
        target.model,
        shown_endpoint_url(&target.base_url)
    )
}

fn readiness_response_status(response: &ReadinessAttemptResponse) -> String {
    if let Some(status) = response.status {
        status.to_string()
    } else if let Some(healthy) = response.grpc_healthy {
        format!("gRPC healthy={healthy}")
    } else {
        "connection error".to_owned()
    }
}

/// The `: <reason>` clause appended to an `Unsupported` readiness policy's
/// refusal. The clause is omitted when the dialect supplied no reason so the
/// message never ends in a dangling colon; the producer contract asks for an
/// actionable reason, but the consumer does not assume one.
fn unsupported_reason_suffix(reason: &str) -> String {
    if reason.is_empty() {
        String::new()
    } else {
        format!(": {reason}")
    }
}

/// Native Clock-injected readiness transport factory.
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeReadinessTransportFactory;

impl ReadinessTransportFactory for NativeReadinessTransportFactory {
    fn build(&self, clock: Rc<dyn Clock>) -> Rc<dyn ReadinessTransport> {
        Rc::new(NativeReadinessTransport {
            clock,
            transports: RefCell::new(Vec::new()),
            #[cfg(feature = "grpc")]
            grpc_transports: RefCell::new(Vec::new()),
        })
    }
}

struct NativeReadinessTransport {
    clock: Rc<dyn Clock>,
    transports: RefCell<Vec<(ClientConfig, Rc<HttpTransport>)>>,
    #[cfg(feature = "grpc")]
    grpc_transports: RefCell<Vec<(String, GrpcClientConfig, Rc<GrpcTransport>)>>,
}

impl NativeReadinessTransport {
    fn transport_for(&self, timeout_ns: i64, client: &ClientConfig) -> Rc<HttpTransport> {
        // Readiness is not benchmark traffic: it has no read-idle deadline of
        // its own, and the benchmark profile's authored bound must not leak
        // into a probe whose policy is its own total deadline.
        let mut effective = client.clone().without_read_idle_deadline();
        effective.total_timeout_ns = Some(timeout_ns);
        if let Some((_, transport)) = self
            .transports
            .borrow()
            .iter()
            .find(|(candidate, _)| candidate == &effective)
        {
            return transport.clone();
        }
        let transport = Rc::new(HttpTransport::new(self.clock.clone(), effective.clone()));
        self.transports
            .borrow_mut()
            .push((effective, transport.clone()));
        transport
    }

    #[cfg(feature = "grpc")]
    fn grpc_transport_for(
        &self,
        authority: &str,
        timeout_ns: i64,
        client: &ClientConfig,
    ) -> std::result::Result<Rc<GrpcTransport>, GrpcTransportError> {
        // Defense in depth: gRPC readiness clients cannot honor authored
        // endpoint TLS material. validate_endpoint_profiles_v2 rejects the
        // combination statically; refuse here as well rather than silently
        // probing without the authored policy.
        if client.prepared_tls.is_some() {
            return Err(GrpcTransportError::new(
                GrpcErrorKind::InvalidRequest,
                "gRPC readiness cannot honor authored endpoint TLS material",
                400,
            ));
        }
        let config = readiness_grpc_client_config(timeout_ns, client);
        if let Some((_, _, transport)) = self.grpc_transports.borrow().iter().find(
            |(candidate_authority, candidate_config, _)| {
                candidate_authority == authority && candidate_config == &config
            },
        ) {
            return Ok(transport.clone());
        }
        let transport = Rc::new(GrpcTransport::new(
            self.clock.clone(),
            config.clone(),
            [authority.to_owned()],
        )?);
        self.grpc_transports
            .borrow_mut()
            .push((authority.to_owned(), config, transport.clone()));
        Ok(transport)
    }
}

#[cfg(feature = "grpc")]
fn readiness_grpc_client_config(timeout_ns: i64, client: &ClientConfig) -> GrpcClientConfig {
    GrpcClientConfig {
        channel_ready_timeout_ns: timeout_ns,
        // The outer readiness loop owns retries and caps every trial to its
        // remaining deadline. Nested connect retries can otherwise sleep past
        // that deadline during authored connect backoff.
        max_connect_retries: 0,
        connect_retry_backoff_ns: 0,
        total_timeout_ns: Some(timeout_ns),
        trace_chunks: false,
        ssl_verify: client.ssl_verify,
        uds_path: client.uds_path.clone(),
        proxy: client.proxy.clone(),
        ..GrpcClientConfig::default()
    }
}

impl fmt::Debug for NativeReadinessTransport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeReadinessTransport")
            .finish_non_exhaustive()
    }
}

#[async_trait(?Send)]
impl ReadinessTransport for NativeReadinessTransport {
    async fn execute(&self, request: ReadinessAttemptRequest) -> ReadinessAttemptResponse {
        let timeout_ns = request.timeout_ns;
        let connection_reuse = request.connection_reuse;
        let client = request.client;
        let sigv4 = request.sigv4;
        match request.kind {
            ReadinessAttemptKind::Http {
                method,
                url,
                headers,
                body,
            } => {
                let transport = self.transport_for(timeout_ns, &client);
                let parsed_url = match Url::parse(&url) {
                    Ok(url) => url,
                    Err(error) => {
                        return ReadinessAttemptResponse {
                            error: Some(format!("bad url {}: {error}", shown_endpoint_url(&url))),
                            ..ReadinessAttemptResponse::default()
                        };
                    }
                };
                let authored = match HeaderDict::from_header_list(&headers) {
                    Ok(headers) => headers,
                    Err(error) => {
                        return ReadinessAttemptResponse {
                            error: Some(error.message),
                            ..ReadinessAttemptResponse::default()
                        };
                    }
                };
                let mut config = RequestConfig::new(url).reuse(connection_reuse);
                config.headers = headers;
                config.sigv4 = sigv4;
                // Prepared URLs bypass the ordinary dispatch query encoder:
                // readiness's raw repeated, blank and percent-escaped pairs
                // must reach the request target exactly as constructed.
                let record = match (method, body) {
                    (ReadinessMethod::Get, _) => {
                        transport
                            .get_prepared(&config, &parsed_url, &authored)
                            .await
                    }
                    (ReadinessMethod::Post, Some(body)) => {
                        let body = match serde_json::to_vec(&body) {
                            Ok(body) => Bytes::from(body),
                            Err(error) => {
                                return ReadinessAttemptResponse {
                                    error: Some(format!("serialize payload: {error}")),
                                    ..ReadinessAttemptResponse::default()
                                };
                            }
                        };
                        transport
                            .send_prepared_request_bytes_with_first_token_filter(
                                &config,
                                &parsed_url,
                                &authored,
                                body,
                                false,
                                |_, _| true,
                            )
                            .await
                    }
                    (ReadinessMethod::Post, None) => {
                        transport
                            .send_prepared_request_bytes_with_first_token_filter(
                                &config,
                                &parsed_url,
                                &authored,
                                Bytes::new(),
                                false,
                                |_, _| true,
                            )
                            .await
                    }
                };
                // The record is owned here and dropped at the end of the
                // attempt, so the body moves out instead of being copied: a
                // models listing is re-fetched on every readiness retry, and
                // copying it per attempt would duplicate the whole payload.
                let only_binary = record
                    .responses
                    .iter()
                    .any(|response| matches!(response, Response::Binary(_)));
                let body = record
                    .responses
                    .into_iter()
                    .find_map(|response| match response {
                        Response::Text(response) => Some(response.text),
                        Response::Binary(_) | Response::Sse(_) | Response::AwsEventStream(_) => {
                            None
                        }
                    });
                ReadinessAttemptResponse {
                    status: record.status,
                    body,
                    grpc_healthy: None,
                    error: record.error.map(|error| error.message).or_else(|| {
                        only_binary.then(|| "readiness response is binary, not text".to_owned())
                    }),
                }
            }
            ReadinessAttemptKind::Grpc { authority, request } => {
                #[cfg(feature = "grpc")]
                {
                    let result: std::result::Result<bool, String> = async {
                        let transport = self
                            .grpc_transport_for(&authority, timeout_ns, &client)
                            .map_err(redacted_grpc_transport_error)?;
                        let config = grpc_readiness_request(
                            request
                                .headers
                                .iter()
                                .map(|(name, value)| (name.clone(), value.clone()))
                                .collect(),
                            connection_reuse,
                            timeout_ns,
                        );
                        let mut dispatch = transport
                            .dispatch_application(&config, request.request())
                            .await
                            .map_err(|error| {
                                redacted_grpc_transport_error(error.error().clone())
                            })?;
                        let frame = match dispatch
                            .next_event()
                            .await
                            .map_err(redacted_grpc_transport_error)?
                        {
                            Some(aiperf_core::grpc_protocols::GrpcWireEvent::Frame(frame)) => frame,
                            Some(aiperf_core::grpc_protocols::GrpcWireEvent::End(end)) => {
                                return Err(grpc_terminal_status_diagnostic(
                                    "gRPC readiness ended before a response frame",
                                    &end.status,
                                ));
                            }
                            None => {
                                return Err(
                                    "gRPC readiness ended without a response frame".to_owned()
                                );
                            }
                        };
                        let healthy = request
                            .response_is_healthy(frame.payload())
                            .map_err(redacted_endpoint_readiness_error)?;
                        match dispatch
                            .next_event()
                            .await
                            .map_err(redacted_grpc_transport_error)?
                        {
                            Some(aiperf_core::grpc_protocols::GrpcWireEvent::End(end))
                                if end.status.code == 0 =>
                            {
                                Ok(healthy)
                            }
                            Some(aiperf_core::grpc_protocols::GrpcWireEvent::End(end)) => {
                                Err(grpc_terminal_status_diagnostic(
                                    "gRPC readiness failed",
                                    &end.status,
                                ))
                            }
                            _ => Err("gRPC readiness did not terminate after its unary response"
                                .to_owned()),
                        }
                    }
                    .await;
                    return match result {
                        Ok(is_serving) => ReadinessAttemptResponse {
                            grpc_healthy: Some(is_serving),
                            ..ReadinessAttemptResponse::default()
                        },
                        Err(diagnostic) => ReadinessAttemptResponse {
                            error: Some(diagnostic),
                            ..ReadinessAttemptResponse::default()
                        },
                    };
                }
                #[cfg(not(feature = "grpc"))]
                {
                    let _ = (authority, request, timeout_ns, client);
                    ReadinessAttemptResponse {
                        error: Some("native gRPC readiness support is not linked".into()),
                        ..ReadinessAttemptResponse::default()
                    }
                }
            }
        }
    }
}

#[cfg(feature = "grpc")]
fn grpc_readiness_request(
    metadata: BTreeMap<String, String>,
    reuse: ConnectionReuseStrategy,
    timeout_ns: i64,
) -> GrpcRequestConfig {
    let mut request = GrpcRequestConfig::new(String::new());
    request.metadata = metadata;
    request.reuse = reuse;
    request.total_timeout_ns = Some(timeout_ns);
    if reuse == ConnectionReuseStrategy::StickyUserSessions {
        request.correlation_id = Some("aiperf-readiness".to_owned());
        request.is_final_turn = false;
    }
    request
}

#[cfg(feature = "grpc")]
fn redacted_grpc_transport_error(error: GrpcTransportError) -> String {
    let details = error.details();
    if let Some(status_code) = details.grpc_status_code {
        format!(
            "gRPC readiness transport failed (kind={:?}, status_code={status_code})",
            details.kind
        )
    } else if details.code != 0 {
        format!(
            "gRPC readiness transport failed (kind={:?}, code={})",
            details.kind, details.code
        )
    } else {
        format!("gRPC readiness transport failed (kind={:?})", details.kind)
    }
}

#[cfg(feature = "grpc")]
fn redacted_endpoint_readiness_error(error: EndpointError) -> String {
    let kind = match error {
        EndpointError::InvalidRequest(_) => "invalid_request",
        EndpointError::InvalidConfig(_) => "invalid_config",
        EndpointError::InvalidResponse(_) | EndpointError::ObservedInvalidResponse { .. } => {
            "invalid_response"
        }
        EndpointError::Serialization(_) => "decode",
    };
    format!("gRPC readiness response failed (kind={kind})")
}

#[cfg(feature = "grpc")]
fn grpc_terminal_status_diagnostic(prefix: &str, status: &GrpcStatusFacts) -> String {
    format!("{prefix} (status_code={})", status.code)
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicBool, Ordering};

    use aiperf_core::transport_http_wire::models::HttpVersion;

    use super::*;

    struct AdvancingClock {
        now_ns: Cell<i64>,
    }

    impl AdvancingClock {
        fn new() -> Self {
            Self {
                now_ns: Cell::new(0),
            }
        }
    }

    impl Clock for AdvancingClock {
        fn now_ns(&self) -> i64 {
            self.now_ns.get()
        }

        fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            self.now_ns
                .set(self.now_ns.get().saturating_add(duration_ns.max(0)));
            Box::pin(async {})
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    #[derive(Debug)]
    struct ScriptedTransport {
        responses: RefCell<VecDeque<ReadinessAttemptResponse>>,
        trials: RefCell<Vec<ReadinessAttemptRequest>>,
    }

    impl ScriptedTransport {
        fn new(responses: impl IntoIterator<Item = ReadinessAttemptResponse>) -> Self {
            Self {
                responses: RefCell::new(responses.into_iter().collect()),
                trials: RefCell::new(Vec::new()),
            }
        }
    }

    #[async_trait(?Send)]
    impl ReadinessTransport for ScriptedTransport {
        async fn execute(&self, request: ReadinessAttemptRequest) -> ReadinessAttemptResponse {
            self.trials.borrow_mut().push(request);
            self.responses
                .borrow_mut()
                .pop_front()
                .unwrap_or(ReadinessAttemptResponse {
                    status: Some(503),
                    body: None,
                    grpc_healthy: None,
                    error: Some("script exhausted".into()),
                })
        }
    }

    #[derive(Debug)]
    struct BlockingTransport {
        started: Arc<AtomicBool>,
    }

    #[async_trait(?Send)]
    impl ReadinessTransport for BlockingTransport {
        async fn execute(&self, _request: ReadinessAttemptRequest) -> ReadinessAttemptResponse {
            self.started.store(true, Ordering::SeqCst);
            std::future::pending().await
        }
    }

    fn profile(
        endpoint_id: &str,
        urls: Vec<String>,
        timeout_seconds: f64,
    ) -> ReadinessEndpointProfile {
        ReadinessEndpointProfile::new(
            "default",
            EndpointId::new(endpoint_id).unwrap(),
            RawEndpointConfig {
                urls,
                wait_for_model_timeout: timeout_seconds,
                wait_for_model_interval: if timeout_seconds > 0.0 { 2.0 } else { 5.0 },
                wait_for_model_mode: if timeout_seconds > 0.0 {
                    "models".into()
                } else {
                    "inference".into()
                },
                wait_for_model_interval_set: true,
                wait_for_model_mode_set: true,
                api_key: Some("readiness-secret".into()),
                ..RawEndpointConfig::default()
            },
            ConnectionReuseStrategy::Pooled,
            ClientConfig::default(),
        )
    }

    /// The same profile with no authored API key, so a URL's own credentials
    /// are the only auth source — the case the combine refusal guards.
    fn profile_without_api_key(endpoint_id: &str, urls: Vec<String>) -> ReadinessEndpointProfile {
        let mut profile = profile(endpoint_id, urls, 0.0);
        profile.config.api_key = None;
        profile
    }

    #[test]
    fn explicit_sigv4_readiness_intent_wins_over_the_host() {
        let mut profile = profile("chat", vec!["http://127.0.0.1:8000".into()], 10.0);
        profile.config.auth_type = Some(EndpointAuthType::Sigv4);
        profile.config.aws_region = Some("eu-west-1".into());
        profile.config.aws_service = Some("sagemaker".into());
        profile.config.aws_profile = Some("bench".into());
        assert_eq!(
            readiness_sigv4(&profile).unwrap(),
            Some(
                SigV4Request::explicit("eu-west-1", "sagemaker", Some("bench".to_owned())).unwrap()
            )
        );
    }

    #[test]
    fn explicit_sigv4_readiness_intent_fails_closed_on_missing_scope() {
        let mut profile = profile("chat", vec!["http://127.0.0.1:8000".into()], 10.0);
        profile.config.auth_type = Some(EndpointAuthType::Sigv4);
        profile.config.aws_region = Some("eu-west-1".into());
        let error = readiness_sigv4(&profile).unwrap_err();
        assert!(
            error.to_string().contains("aws_service"),
            "{error} must name the missing scope component"
        );
    }

    fn run_plan(
        plan: &dyn PreparedOnlineReadiness,
        clock: Rc<dyn Clock>,
        transport: Rc<dyn ReadinessTransport>,
    ) -> Result<ReadinessReport> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(plan.wait(clock, transport, None))
    }

    #[test]
    fn grpc_authority_accepts_bare_authorities_and_rejects_suffixes() {
        assert_eq!(
            grpc_authority("grpc://example.test:50051").unwrap(),
            "grpc://example.test:50051"
        );
        assert_eq!(
            grpc_authority("grpcs://example.test/").unwrap(),
            "grpcs://example.test:443"
        );
        for raw in [
            "grpc://example.test:50051/service",
            "grpc://example.test:50051/?option=value",
            "grpcs://example.test/#fragment",
        ] {
            let error = grpc_authority(raw).expect_err("suffix must be rejected");
            assert!(
                error
                    .to_string()
                    .contains("must contain only a scheme and authority"),
                "{raw:?}: {error:#}"
            );
        }
    }

    #[cfg(feature = "grpc")]
    #[test]
    fn grpc_readiness_diagnostics_redact_hostile_server_messages() {
        use crate::grpc_wire::GrpcErrorKind;

        let transport = redacted_grpc_transport_error(GrpcTransportError::new(
            GrpcErrorKind::Rpc,
            "hostile transport server message: bearer-secret",
            503,
        ));
        assert!(transport.contains("kind=Rpc"), "{transport}");
        assert!(transport.contains("code=503"), "{transport}");
        assert!(!transport.contains("hostile"), "{transport}");
        assert!(!transport.contains("bearer-secret"), "{transport}");

        for (kind, code, expected) in [
            (
                GrpcErrorKind::Protocol,
                0,
                "gRPC readiness transport failed (kind=Protocol)",
            ),
            (
                GrpcErrorKind::Http,
                407,
                "gRPC readiness transport failed (kind=Http, code=407)",
            ),
        ] {
            let diagnostic = redacted_grpc_transport_error(GrpcTransportError::new(
                kind,
                "hostile proxy message bearer-secret",
                code,
            ));
            assert_eq!(diagnostic, expected);
            assert!(!diagnostic.contains("bearer-secret"));
        }

        let endpoint = redacted_endpoint_readiness_error(EndpointError::Serialization(
            "hostile protobuf decoder message: model-secret".into(),
        ));
        assert_eq!(endpoint, "gRPC readiness response failed (kind=decode)");
        assert!(!endpoint.contains("model-secret"), "{endpoint}");

        let status = GrpcStatusFacts {
            code: 13,
            message: "hostile terminal status: tokenizer-secret".into(),
            details: Bytes::from_static(b"hostile status details"),
            http_status: 500,
        };
        let terminal = grpc_terminal_status_diagnostic("gRPC readiness failed", &status);
        assert_eq!(terminal, "gRPC readiness failed (status_code=13)");
        assert!(!terminal.contains("hostile"), "{terminal}");
        assert!(!terminal.contains("tokenizer-secret"), "{terminal}");
    }

    #[cfg(feature = "grpc")]
    #[test]
    fn vllm_control_preflight_is_not_duplicated_by_generic_readiness() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile = profile(
            "vllm_grpc_generate",
            vec!["grpc://vllm.example.test:50051".into()],
            7.0,
        );
        readiness_profile.config.streaming = true;
        let profiles = [readiness_profile];
        let models = ["model-a".to_owned()];

        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();

        assert!(plan.is_empty());
        assert_eq!(plan.target_count(), 0);
    }

    #[test]
    fn readiness_cancellation_prevents_the_first_probe() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [profile(
            "chat",
            vec!["http://example.test/v1/chat/completions".into()],
            10.0,
        )];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        cancellation.cancel();
        let transport = Rc::new(ScriptedTransport::new([]));

        let error = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(plan.wait(
                Rc::new(AdvancingClock::new()),
                transport.clone(),
                Some(cancellation),
            ))
            .expect_err("cancelled readiness must not begin a probe");

        assert!(format!("{error:#}").contains("readiness cancelled"));
        assert!(transport.trials.borrow().is_empty());
    }

    #[test]
    fn readiness_cancellation_interrupts_an_in_flight_probe() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [profile(
            "chat",
            vec!["http://example.test/v1/chat/completions".into()],
            10.0,
        )];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let cancellation = RunCancellation::new();
        let started = Arc::new(AtomicBool::new(false));
        let transport = Rc::new(BlockingTransport {
            started: Arc::clone(&started),
        });
        let cancellation_for_thread = cancellation.clone();
        let canceller = std::thread::spawn(move || {
            while !started.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            cancellation_for_thread.cancel();
        });

        let error = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(plan.wait(
                Rc::new(AdvancingClock::new()),
                transport,
                Some(cancellation),
            ))
            .expect_err("cancellation must interrupt an in-flight readiness probe");
        canceller.join().expect("join readiness canceller");

        assert!(format!("{error:#}").contains("readiness cancelled"));
    }

    #[test]
    fn disabled_profiles_prepare_an_empty_side_effect_free_plan() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [profile(
            "chat",
            vec!["http://example.test/v1/chat/completions".into()],
            0.0,
        )];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();

        assert!(plan.is_empty());
        assert_eq!(plan.target_count(), 0);
    }

    #[test]
    fn disabled_profiles_still_pass_through_endpoint_config_validation() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut invalid = profile(
            "chat",
            vec!["http://example.test/v1/chat/completions".into()],
            0.0,
        );
        invalid.config.wait_for_model_interval = 2.0;
        let profiles = [invalid];
        let models = ["model-a".to_owned()];

        let error = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap_err();
        let diagnostic = format!("{error:#}");

        assert!(diagnostic.contains("has no effect"), "{diagnostic}");
    }

    #[test]
    fn unsupported_readiness_policy_surfaces_the_dialects_reason() {
        // A dialect that declines readiness with an explicit `Unsupported`
        // policy refuses the run, but the actionable half is the policy's own
        // reason — dropping it leaves the operator with no explanation of why
        // the dialect cannot probe.
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [profile(
            "riva_text_classify",
            vec!["http://127.0.0.1:8000".into()],
            10.0,
        )];
        let models = ["model-a".to_owned()];

        let error = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .expect_err("a dialect with no readiness policy must be refused");
        let diagnostic = format!("{error:#}");

        assert!(
            diagnostic.contains("does not provide readiness"),
            "{diagnostic}"
        );
        assert!(
            diagnostic.contains("riva endpoints do not define a model-readiness RPC"),
            "the Unsupported reason must reach the user: {diagnostic}"
        );
    }

    #[test]
    fn default_readiness_policy_surfaces_the_trait_default_reason() {
        // `realtime` does not override the trait default, so its refusal must
        // still carry the default reason. This is the only reachability check
        // for that string. (`raw` and `template` declare the chat-compatible
        // fallback the oracle uses, so they never reach this default.)
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [profile(
            "realtime",
            vec!["http://127.0.0.1:8000".into()],
            10.0,
        )];
        let models = ["model-a".to_owned()];

        let error = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .expect_err("a dialect on the trait default must be refused");
        let diagnostic = format!("{error:#}");

        assert!(
            diagnostic.contains("does not provide readiness"),
            "{diagnostic}"
        );
        assert!(
            diagnostic.contains("this endpoint dialect has not declared a readiness request"),
            "the trait-default reason must reach the user: {diagnostic}"
        );
    }

    #[test]
    fn unsupported_reason_suffix_never_leaves_a_dangling_colon() {
        // The producer contract asks for an actionable reason, but the refusal
        // must stay well-formed even if a dialect supplies none.
        assert_eq!(unsupported_reason_suffix("because"), ": because");
        assert_eq!(unsupported_reason_suffix(""), "");
    }

    #[test]
    fn chat_models_readiness_waits_until_the_requested_model_is_listed() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [profile(
            "chat",
            vec!["http://example.test/v1/chat/completions".into()],
            10.0,
        )];
        let models = ["model-a".to_owned()];

        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let clock = Rc::new(AdvancingClock::new());
        let transport = Rc::new(ScriptedTransport::new([
            ReadinessAttemptResponse {
                status: Some(200),
                body: Some(r#"{"data":[{"id":"another-model"}]}"#.into()),
                grpc_healthy: None,
                error: None,
            },
            ReadinessAttemptResponse {
                status: Some(200),
                body: Some(r#"{"data":[{"id":"model-a"}]}"#.into()),
                grpc_healthy: None,
                error: None,
            },
        ]));

        let report = run_plan(plan.as_ref(), clock, transport.clone()).unwrap();

        assert_eq!(report.targets_ready, 1);
        assert_eq!(report.trials, 2);
        let trials = transport.trials.borrow();
        assert_eq!(trials.len(), 2);
        for attempt in trials.iter() {
            assert_eq!(attempt.method(), Some(ReadinessMethod::Get));
            assert_eq!(
                attempt.url(),
                "http://example.test/v1/chat/completions/v1/models"
            );
            assert!(attempt.body().is_none());
        }
    }

    /// With format_headers validate-only, readiness must still authenticate —
    /// each target derives its own base URL's userinfo.
    #[test]
    fn readiness_target_derives_authorization_from_its_base_url_userinfo() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile = profile(
            "chat",
            vec!["http://user:pass@example.test:8000".into()],
            10.0,
        );
        // URL userinfo is the only credential source on this profile.
        readiness_profile.config.api_key = None;
        let profiles = [readiness_profile];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let transport = Rc::new(ScriptedTransport::new([
            // Models-listing target (chat's first readiness request).
            ReadinessAttemptResponse {
                status: Some(200),
                body: Some(r#"{"data":[{"id":"model-a"}]}"#.into()),
                grpc_healthy: None,
                error: None,
            },
            // Inference target (NonServerError succeeds on any non-5xx).
            ReadinessAttemptResponse {
                status: Some(200),
                body: None,
                grpc_healthy: None,
                error: None,
            },
        ]));
        let report = run_plan(
            plan.as_ref(),
            Rc::new(AdvancingClock::new()),
            transport.clone(),
        )
        .unwrap();
        assert!(report.targets_ready >= 1);
        let trials = transport.trials.borrow();
        assert!(!trials.is_empty());
        for attempt in trials.iter() {
            assert_eq!(
                attempt.headers().get("Authorization").map(String::as_str),
                Some("Basic dXNlcjpwYXNz"),
                "every readiness attempt carries the base URL's derived Basic header: {attempt:?}"
            );
        }
    }

    /// Minimal capturing subscriber for one test: appends every event's fields
    /// to a shared buffer so the test can assert on emitted log text. Used with
    /// `tracing::subscriber::with_default` so events on the calling thread are
    /// captured without installing a process-global subscriber. The test runs
    /// in a child because tracing's callsite interest cache is process-global.
    #[derive(Clone, Default)]
    struct CapturedEvents(std::sync::Arc<std::sync::Mutex<String>>);

    impl CapturedEvents {
        fn captured(&self) -> String {
            self.0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        }
    }

    impl tracing::Subscriber for CapturedEvents {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            struct Fields<'a>(&'a std::sync::Mutex<String>);
            impl tracing::field::Visit for Fields<'_> {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    use std::fmt::Write as _;
                    let mut buffer = self
                        .0
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    let _ = write!(buffer, "{}={value:?} ", field.name());
                }
            }
            event.record(&mut Fields(&self.0));
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    /// `shown_endpoint_url` is the one redaction every readiness progress line
    /// and diagnostic shares; it must strip URL userinfo and leave a
    /// credential-free URL byte-identical.
    #[test]
    fn shown_endpoint_url_redacts_userinfo() {
        assert_eq!(
            shown_endpoint_url("http://u:p@example.test:8000/v1/models"),
            "http://<redacted>@example.test:8000/v1/models"
        );
        assert_eq!(
            shown_endpoint_url("http://example.test:8000/v1/models"),
            "http://example.test:8000/v1/models"
        );
    }

    /// Request `Debug` output is a diagnostic sink too: redact URL and proxy
    /// credentials without discarding the identity needed to diagnose a probe.
    #[test]
    fn readiness_request_debug_redacts_url_and_proxy_credentials() {
        const PROXY_AUTH: &str = "Basic cHJveHktdXNlcjpwcm94eS1wYXNz";

        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile = profile(
            "chat",
            vec![
                "http://probe-user:probe-pass@example.test:8000/api/v1?api_key=query-secret&tenant=blue"
                    .into(),
            ],
            10.0,
        );
        readiness_profile.config.api_key = None;
        let proxy = aiperf_core::transport_sdk::proxy::ProxyConfig::parse(
            "http://proxy-user:proxy-pass@proxy.example:3128",
        )
        .unwrap();
        assert_eq!(proxy.auth_header.as_deref(), Some(PROXY_AUTH));
        readiness_profile.client.proxy = Some(proxy);
        let profiles = [readiness_profile];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let transport = Rc::new(ScriptedTransport::new([
            ReadinessAttemptResponse {
                status: Some(404),
                body: Some(r#"{"detail":"Not Found"}"#.into()),
                grpc_healthy: None,
                error: None,
            },
            ReadinessAttemptResponse {
                status: Some(200),
                body: Some(r#"{"message":"AIPerf Mock Server"}"#.into()),
                grpc_healthy: None,
                error: None,
            },
        ]));

        let report = run_plan(
            plan.as_ref(),
            Rc::new(AdvancingClock::new()),
            transport.clone(),
        )
        .unwrap();

        assert_eq!(report.targets_ready, 1);
        let trials = transport.trials.borrow();
        assert_eq!(trials.len(), 2);
        assert_eq!(
            trials[0].url(),
            "http://probe-user:probe-pass@example.test:8000/api/v1/v1/models?api_key=query-secret&tenant=blue"
        );
        assert_eq!(
            trials[1].url(),
            "http://probe-user:probe-pass@example.test:8000/api/v1?api_key=query-secret&tenant=blue"
        );
        for attempt in trials.iter() {
            let rendered = format!("{attempt:?}");
            assert!(
                rendered.contains("http://<redacted>@example.test:8000"),
                "the redacted endpoint identity must remain diagnosable: {rendered}"
            );
            assert!(rendered.contains("proxy.example"), "{rendered}");
            assert!(rendered.contains("has_auth_header: true"), "{rendered}");
            assert!(rendered.contains("api_key=<redacted>"), "{rendered}");
            assert!(rendered.contains("tenant=blue"), "{rendered}");
            for credential in [
                "probe-user",
                "probe-pass",
                "query-secret",
                "proxy-user",
                "proxy-pass",
                PROXY_AUTH,
            ] {
                assert!(
                    !rendered.contains(credential),
                    "request Debug exposed {credential}: {rendered}"
                );
            }
            let stored_proxy_auth = attempt
                .client
                .proxy
                .as_ref()
                .and_then(|proxy| proxy.auth_header.as_deref());
            assert_eq!(
                stored_proxy_auth,
                Some(PROXY_AUTH),
                "formatting must not scrub the transport's proxy authorization policy"
            );
        }
        let primary = format!("{:?}", trials[0]);
        assert!(primary.contains("/v1/models"), "{primary}");
        let fallback = format!("{:?}", trials[1]);
        assert!(fallback.contains("/api/v1"), "{fallback}");
    }

    /// A readiness progress line reaches a persisted run log, so it must never
    /// carry a configured URL's userinfo — including a credential shorter than
    /// the CLI value-scrub layer's minimum length, which that layer cannot
    /// record at all. The retry line is asserted here; the ready
    /// line is covered end-to-end by the CLI artifact-directory test
    /// (`test_short_url_userinfo_redacted_in_readiness_log`).
    #[test]
    fn readiness_progress_lines_redact_url_userinfo() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::readiness_progress_lines_redact_url_userinfo"
            ),
            &[],
        ) {
            return;
        }
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile =
            profile("chat", vec!["http://u:p@example.test:8000".into()], 10.0);
        // URL userinfo is the only credential source on this profile; an
        // authored API key alongside it is refused as two credential sources.
        readiness_profile.config.api_key = None;
        readiness_profile.config.wait_for_model_mode = "inference".into();
        let profiles = [readiness_profile];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let transport = Rc::new(ScriptedTransport::new([
            // The inference probe retries a 503, then succeeds on any non-5xx.
            ReadinessAttemptResponse {
                status: Some(503),
                body: None,
                grpc_healthy: None,
                error: Some("not ready".into()),
            },
            ReadinessAttemptResponse {
                status: Some(200),
                body: None,
                grpc_healthy: None,
                error: None,
            },
        ]));
        let capture = CapturedEvents::default();
        let report = tracing::subscriber::with_default(capture.clone(), || {
            // Re-evaluate every callsite against this subscriber. A callsite
            // first hit with no subscriber installed is globally disabled, and
            // the parallel harness runs many other readiness tests that hit
            // these same callsites, so without this the capture is racy.
            tracing::callsite::rebuild_interest_cache();
            run_plan(
                plan.as_ref(),
                Rc::new(AdvancingClock::new()),
                transport.clone(),
            )
        })
        .unwrap();
        let logged = capture.captured();
        assert!(
            report.targets_ready >= 1 && report.trials >= 2,
            "the plan must probe and retry: ready={} trials={} logged={logged}",
            report.targets_ready,
            report.trials
        );
        assert!(
            logged.contains("retrying"),
            "the readiness retry line must be emitted: {logged}"
        );
        // A readiness progress line names the endpoint, so the host survives
        // redaction and the userinfo does not.
        assert!(
            logged.contains("example.test:8000"),
            "a readiness line naming the endpoint must be emitted: {logged}"
        );
        assert!(
            logged.contains("<redacted>"),
            "the endpoint URL's userinfo must be replaced by the redaction marker: {logged}"
        );
        for credential in ["u:p@", "http://u:p@", "=u:p"] {
            assert!(
                !logged.contains(credential),
                "a configured URL's userinfo ({credential}) must never reach the run log: {logged}"
            );
        }
    }

    /// `ReadinessEndpointProfile` derives Debug, which reaches
    /// `RawEndpointConfig`'s Debug. This is defensive coverage of that public
    /// Debug surface: a configured URL's userinfo and credential query values
    /// must not appear there even if a holder formats the profile.
    #[test]
    fn readiness_profile_debug_redacts_url_credentials() {
        let readiness_profile = profile(
            "chat",
            vec!["http://user:pass@example.test:8000/v1?api_key=query-secret".into()],
            10.0,
        );
        let shown = format!("{readiness_profile:?}");
        for credential in ["user:pass", "query-secret"] {
            assert!(
                !shown.contains(credential),
                "a configured URL's credential ({credential}) must never reach Debug output: \
                 {shown}"
            );
        }
        assert!(
            shown.contains("example.test:8000"),
            "the redacted URL keeps its non-credential parts: {shown}"
        );
    }

    /// The source-conflict refusal covers the readiness path too: an authored
    /// Authorization header plus URL credentials refuses at preparation with
    /// the oracle's message (fired by format_headers' validation before any
    /// target exists).
    #[test]
    fn readiness_refuses_authored_authorization_over_url_credentials() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile = profile(
            "chat",
            vec!["http://user:pass@example.test:8000".into()],
            10.0,
        );
        readiness_profile.config.api_key = None;
        readiness_profile.config.headers =
            aiperf_core::model::exchange::headers::HeaderList::from([(
                "Authorization".to_string(),
                "Bearer sk-readiness".to_string(),
            )]);
        let profiles = [readiness_profile];
        let models = ["model-a".to_owned()];
        let error = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .expect_err("authored Authorization over URL credentials must refuse");
        assert!(
            format!("{error:#}").contains("Cannot combine AUTHORIZATION header"),
            "the oracle's conflict message: {error:#}"
        );
    }

    #[test]
    fn parity_chat_models_readiness_falls_back_to_authored_base_url_on_404() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [profile(
            "chat",
            vec![
                "http://example.test/api/v1?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/#fragment"
                    .into(),
            ],
            10.0,
        )];
        let models = ["model-a".to_owned()];

        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let clock = Rc::new(AdvancingClock::new());
        // Primary GET /v1/models 404s (endpoint disabled); the fallback then
        // GETs the authored base URL verbatim — path and query preserved, as
        // the oracle's `_base_url_ready_after_models_404` requests the
        // authored URL unchanged — and its 2xx accepts the target as ready.
        let transport = Rc::new(ScriptedTransport::new([
            ReadinessAttemptResponse {
                status: Some(404),
                body: Some(r#"{"detail":"Not Found"}"#.into()),
                grpc_healthy: None,
                error: None,
            },
            ReadinessAttemptResponse {
                status: Some(200),
                body: Some(r#"{"message":"AIPerf Mock Server"}"#.into()),
                grpc_healthy: None,
                error: None,
            },
        ]));

        let report = run_plan(plan.as_ref(), clock, transport.clone()).unwrap();

        assert_eq!(report.targets_ready, 1);
        // Both the primary probe and the single fallback GET land in one trial.
        assert_eq!(report.trials, 1);
        let trials = transport.trials.borrow();
        assert_eq!(trials.len(), 2);
        assert_eq!(trials[0].method(), Some(ReadinessMethod::Get));
        assert_eq!(
            trials[0].url(),
            "http://example.test/api/v1/v1/models?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/#fragment"
        );
        assert_eq!(trials[1].method(), Some(ReadinessMethod::Get));
        assert_eq!(
            trials[1].url(),
            "http://example.test/api/v1?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/#fragment"
        );
        assert!(trials[1].body().is_none());
    }

    #[tokio::test]
    async fn parity_models_fallback_reaches_the_authored_route_over_http() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [profile(
            "chat",
            vec![format!(
                "http://{address}/api/v1?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/#fragment"
            )],
            10.0,
        )];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let server = async move {
            let mut routes = Vec::new();
            for _ in 0..2 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut bytes = Vec::new();
                let mut chunk = [0; 1024];
                while !bytes.windows(4).any(|part| part == b"\r\n\r\n") {
                    let read = socket.read(&mut chunk).await.unwrap();
                    assert_ne!(read, 0);
                    bytes.extend_from_slice(&chunk[..read]);
                    assert!(bytes.len() < 64 * 1024);
                }
                let request = String::from_utf8(bytes).unwrap();
                let route = request.split_whitespace().nth(1).unwrap().to_owned();
                let status =
                    if route == "/api/v1?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/" {
                        "200 OK"
                    } else {
                        "404 Not Found"
                    };
                routes.push(route);
                socket.write_all(format!("HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes()).await.unwrap();
            }
            routes
        };
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let transport = NativeReadinessTransportFactory.build(clock.clone());
        let (routes, result) = tokio::task::LocalSet::new()
            .run_until(async { tokio::join!(server, plan.wait(clock, transport, None)) })
            .await;
        assert_eq!(
            routes,
            [
                "/api/v1/v1/models?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/",
                "/api/v1?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/",
            ]
        );
        assert_eq!(result.unwrap().targets_ready, 1);
    }

    #[tokio::test]
    async fn parity_both_mode_paths_and_raw_queries_reach_the_http_transport() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile = profile(
            "chat",
            vec![format!(
                "http://{address}/proxy;tenant=blue?tag=a&tag=&tag=b&prefix=%2Fraw/"
            )],
            10.0,
        );
        readiness_profile.config.path = Some("/generate".into());
        readiness_profile.config.wait_for_model_mode = "both".into();
        let profiles = [readiness_profile];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let server = async move {
            let mut routes = Vec::new();
            for _ in 0..2 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut bytes = Vec::new();
                let mut chunk = [0; 1024];
                while !bytes.windows(4).any(|part| part == b"\r\n\r\n") {
                    let read = socket.read(&mut chunk).await.unwrap();
                    assert_ne!(read, 0);
                    bytes.extend_from_slice(&chunk[..read]);
                    assert!(bytes.len() < 64 * 1024);
                }
                let request = String::from_utf8(bytes).unwrap();
                routes.push(request.split_whitespace().nth(1).unwrap().to_owned());
                let body = r#"{"data":[{"id":"model-a"}]}"#;
                socket
                    .write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
            }
            routes
        };
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let transport = NativeReadinessTransportFactory.build(clock.clone());
        let (routes, result) = tokio::task::LocalSet::new()
            .run_until(async { tokio::join!(server, plan.wait(clock, transport, None)) })
            .await;
        assert_eq!(
            routes,
            [
                "/proxy;tenant=blue/v1/models?tag=a&tag=&tag=b&prefix=%2Fraw/",
                "/proxy;tenant=blue/generate?tag=a&tag=&tag=b&prefix=%2Fraw/",
            ]
        );
        assert_eq!(result.unwrap().targets_ready, 2);
    }

    #[tokio::test]
    async fn native_health_readiness_normalizes_trailing_slash() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        for readiness_path in ["/health/", "/health/."] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let endpoints = EndpointRegistry::builtin().unwrap();
            let mut readiness_profile = profile("chat", vec![format!("http://{address}")], 10.0);
            readiness_profile.config.readiness_path = Some(readiness_path.into());
            let profiles = [readiness_profile];
            let models = ["model-a".to_owned()];
            let plan = NativeReadinessPlanFactory
                .prepare(ReadinessPlanInput {
                    endpoints: &endpoints,
                    profiles: &profiles,
                    models: &models,
                })
                .unwrap();
            let server = async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut bytes = Vec::new();
                let mut chunk = [0; 1024];
                while !bytes.windows(4).any(|part| part == b"\r\n\r\n") {
                    let read = socket.read(&mut chunk).await.unwrap();
                    assert_ne!(read, 0);
                    bytes.extend_from_slice(&chunk[..read]);
                    assert!(bytes.len() < 64 * 1024);
                }
                let request = String::from_utf8(bytes).unwrap();
                let route = request.split_whitespace().nth(1).unwrap().to_owned();
                socket
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
                route
            };
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let transport = NativeReadinessTransportFactory.build(clock.clone());
            let (route, result) = tokio::task::LocalSet::new()
                .run_until(async { tokio::join!(server, plan.wait(clock, transport, None)) })
                .await;
            assert_eq!(route, "/health", "authored path {readiness_path}");
            assert_eq!(result.unwrap().targets_ready, 1);
        }
    }

    #[tokio::test]
    async fn inference_readiness_preserves_the_raw_query_over_http() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile = profile(
            "chat",
            vec![format!(
                "http://{address}/proxy/?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/#fragment"
            )],
            10.0,
        );
        readiness_profile.config.path = Some("/q8-custom".into());
        readiness_profile.config.wait_for_model_mode = "inference".into();
        let profiles = [readiness_profile];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let server = async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut bytes = Vec::new();
            let mut chunk = [0; 1024];
            while !bytes.windows(4).any(|part| part == b"\r\n\r\n") {
                let read = socket.read(&mut chunk).await.unwrap();
                assert_ne!(read, 0);
                bytes.extend_from_slice(&chunk[..read]);
                assert!(bytes.len() < 64 * 1024);
            }
            let request = String::from_utf8(bytes).unwrap();
            let route = request.split_whitespace().nth(1).unwrap().to_owned();
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await
                .unwrap();
            route
        };
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let transport = NativeReadinessTransportFactory.build(clock.clone());
        let (route, result) = tokio::task::LocalSet::new()
            .run_until(async { tokio::join!(server, plan.wait(clock, transport, None)) })
            .await;
        assert_eq!(
            route,
            "/proxy/q8-custom?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/"
        );
        assert_eq!(result.unwrap().targets_ready, 1);
    }

    #[tokio::test]
    async fn model_discovery_preserves_the_raw_query_over_http() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let readiness_profile = profile(
            "chat",
            vec![format!(
                "http://{address}/api/v1?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/#fragment"
            )],
            0.0,
        );
        let endpoints = EndpointRegistry::builtin().unwrap();
        let server = async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut bytes = Vec::new();
            let mut chunk = [0; 1024];
            while !bytes.windows(4).any(|part| part == b"\r\n\r\n") {
                let read = socket.read(&mut chunk).await.unwrap();
                assert_ne!(read, 0);
                bytes.extend_from_slice(&chunk[..read]);
                assert!(bytes.len() < 64 * 1024);
            }
            let request = String::from_utf8(bytes).unwrap();
            let route = request.split_whitespace().nth(1).unwrap().to_owned();
            let body = r#"{"data":[{"id":"model-a"}]}"#;
            socket
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
            route
        };
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let transport = NativeReadinessTransportFactory.build(clock);
        let (route, models) = tokio::task::LocalSet::new()
            .run_until(async {
                tokio::join!(
                    server,
                    discover_served_models(&readiness_profile, &endpoints, transport)
                )
            })
            .await;
        assert_eq!(
            route,
            "/v1/models?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/"
        );
        assert_eq!(models.unwrap(), ["model-a"]);
    }

    fn assert_inference_url(endpoint_id: &str, base: &str, path: Option<&str>, expected: &str) {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile = profile(endpoint_id, vec![base.into()], 10.0);
        readiness_profile.config.path = path.map(str::to_owned);
        readiness_profile.config.streaming = endpoint_id == "sglang_generate";
        readiness_profile.config.wait_for_model_mode = "inference".into();
        let profiles = [readiness_profile];
        let models = ["fixture-model".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let transport = Rc::new(ScriptedTransport::new([ReadinessAttemptResponse {
            status: Some(200),
            ..ReadinessAttemptResponse::default()
        }]));
        run_plan(
            plan.as_ref(),
            Rc::new(AdvancingClock::new()),
            transport.clone(),
        )
        .unwrap();
        let trials = transport.trials.borrow();
        assert_eq!(trials.len(), 1);
        assert_eq!(trials[0].method(), Some(ReadinessMethod::Post));
        assert_eq!(trials[0].url(), expected);
        if endpoint_id == "sglang_generate" {
            assert_eq!(
                trials[0].body().unwrap()["input_ids"],
                serde_json::json!([0])
            );
        } else {
            assert_eq!(trials[0].body().unwrap()["model"], "fixture-model");
        }
    }

    fn assert_readiness_urls(mode: &str, base: &str, path: Option<&str>, expected: &[&str]) {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile = profile("chat", vec![base.into()], 10.0);
        readiness_profile.config.path = path.map(str::to_owned);
        readiness_profile.config.wait_for_model_mode = mode.into();
        let profiles = [readiness_profile];
        let models = ["fixture-model".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let transport = Rc::new(ScriptedTransport::new(expected.iter().enumerate().map(
            |(index, _)| {
                ReadinessAttemptResponse {
                    status: Some(200),
                    body: (mode != "inference" && index == 0)
                        .then(|| r#"{"data":[{"id":"fixture-model"}]}"#.into()),
                    ..ReadinessAttemptResponse::default()
                }
            },
        )));
        run_plan(
            plan.as_ref(),
            Rc::new(AdvancingClock::new()),
            transport.clone(),
        )
        .unwrap();
        let trials = transport.trials.borrow();
        assert_eq!(trials.len(), expected.len());
        for (attempt, expected_url) in trials.iter().zip(expected) {
            assert_eq!(attempt.url(), *expected_url);
        }
    }

    #[test]
    fn models_and_both_readiness_use_oracle_base_path_composition() {
        for (mode, base, path, expected) in [
            ("models", "http://h", None, &["http://h/v1/models"][..]),
            (
                "models",
                "http://h/v1",
                None,
                &["http://h/v1/v1/models"][..],
            ),
            (
                "models",
                "http://h/proxy;tenant=blue/?tag=a&tag=&tag=b#fragment",
                None,
                &["http://h/proxy;tenant=blue/v1/models?tag=a&tag=&tag=b#fragment"][..],
            ),
            (
                "both",
                "http://h/proxy;tenant=blue?tag=a&tag=&tag=b",
                Some("/generate"),
                &[
                    "http://h/proxy;tenant=blue/v1/models?tag=a&tag=&tag=b",
                    "http://h/proxy;tenant=blue/generate?tag=a&tag=&tag=b",
                ][..],
            ),
            (
                "both",
                "http://h/proxy/?tenant=blue",
                Some("/generate"),
                &[
                    "http://h/proxy/v1/models?tenant=blue",
                    "http://h/proxy/generate?tenant=blue",
                ][..],
            ),
        ] {
            assert_readiness_urls(mode, base, path, expected);
        }
    }

    #[test]
    fn readiness_url_splicing_drops_empty_query_and_fragment_delimiters() {
        assert_eq!(
            models_readiness_url("http://h/v1?", "/v1/models").unwrap(),
            "http://h/v1/v1/models"
        );
        assert_eq!(
            models_readiness_url("http://h/v1?#fragment", "/v1/models").unwrap(),
            "http://h/v1/v1/models#fragment"
        );
        assert_eq!(
            models_readiness_url("http://h/v1?tag=a#", "/v1/models").unwrap(),
            "http://h/v1/v1/models?tag=a"
        );
        assert_eq!(
            inference_readiness_url("http://h/v1?#", "/v1/chat/completions", None).unwrap(),
            "http://h/v1"
        );
    }

    #[test]
    fn chat_inference_readiness_preserves_base_path_and_query() {
        assert_inference_url(
            "chat",
            "http://example.test/proxy/?tenant=blue",
            Some("/q8-custom"),
            "http://example.test/proxy/q8-custom?tenant=blue",
        );
    }

    #[test]
    fn chat_inference_readiness_preserves_repeated_blank_and_raw_query_pairs() {
        assert_inference_url(
            "chat",
            "http://example.test/proxy/?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/#fragment",
            Some("/q8-custom"),
            "http://example.test/proxy/q8-custom?tag=first&mode=strict&tag=&tag=last&prefix=%2Fraw/#fragment",
        );
    }

    #[test]
    fn chat_inference_readiness_retains_the_custom_trailing_slash() {
        assert_inference_url(
            "chat",
            "http://example.test",
            Some("/q8-custom/"),
            "http://example.test/q8-custom/",
        );
    }

    #[test]
    fn chat_inference_readiness_keeps_model_name_placeholder_literal() {
        assert_inference_url(
            "chat",
            "http://example.test",
            Some("/models/{model_name}/chat"),
            "http://example.test/models/{model_name}/chat",
        );
    }

    #[test]
    fn chat_inference_readiness_uses_a_non_root_base_as_its_default_route() {
        assert_inference_url(
            "chat",
            "http://example.test/v1/?tenant=blue",
            None,
            "http://example.test/v1?tenant=blue",
        );
    }

    #[test]
    fn chat_inference_readiness_does_not_deduplicate_overlapping_custom_paths() {
        assert_inference_url(
            "chat",
            "http://example.test/v1",
            Some("/v1/chat/completions"),
            "http://example.test/v1/v1/chat/completions",
        );
    }

    #[test]
    fn completions_and_embeddings_readiness_use_oracle_path_composition() {
        for (endpoint_id, default_path) in [
            ("completions", "/v1/completions"),
            ("embeddings", "/v1/embeddings"),
        ] {
            assert_inference_url(
                endpoint_id,
                "http://example.test",
                None,
                &format!("http://example.test{default_path}"),
            );
            assert_inference_url(
                endpoint_id,
                "http://example.test/proxy/?tenant=blue",
                Some("/models/{model_name}/custom/"),
                "http://example.test/proxy/models/{model_name}/custom/?tenant=blue",
            );
        }
    }

    #[test]
    fn completions_and_embeddings_readiness_retry_server_errors() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        for endpoint_id in ["completions", "embeddings"] {
            let mut readiness_profile =
                profile(endpoint_id, vec!["http://example.test".into()], 3.0);
            readiness_profile.config.wait_for_model_mode = "inference".into();
            let profiles = [readiness_profile];
            let models = ["fixture-model".to_owned()];
            let plan = NativeReadinessPlanFactory
                .prepare(ReadinessPlanInput {
                    endpoints: &endpoints,
                    profiles: &profiles,
                    models: &models,
                })
                .unwrap();
            let transport = Rc::new(ScriptedTransport::new([503, 400].map(|status| {
                ReadinessAttemptResponse {
                    status: Some(status),
                    ..ReadinessAttemptResponse::default()
                }
            })));
            let report = run_plan(
                plan.as_ref(),
                Rc::new(AdvancingClock::new()),
                transport.clone(),
            )
            .unwrap();
            assert_eq!(report.targets_ready, 1);
            assert_eq!(report.trials, 2);
            let trials = transport.trials.borrow();
            assert_eq!(trials.len(), 2);
            for attempt in trials.iter() {
                let expected_body = if endpoint_id == "completions" {
                    serde_json::json!({"prompt": "Lo", "max_tokens": 1, "model": "fixture-model"})
                } else {
                    serde_json::json!({"input": "Lo", "model": "fixture-model"})
                };
                assert_eq!(attempt.method(), Some(ReadinessMethod::Post));
                assert_eq!(attempt.body(), Some(&expected_body));
            }
        }
    }

    #[test]
    fn dialects_without_a_dedicated_probe_probe_chat_liveness() {
        // The readiness oracle falls back to a chat-shaped liveness probe for
        // endpoint types it has no canned template for. These dialects must
        // stay runnable with readiness enabled instead of refusing the run.
        let endpoints = EndpointRegistry::builtin().unwrap();
        for endpoint_id in [
            "nim_embeddings",
            "chat_embeddings",
            "nim_rankings",
            "cohere_rankings",
            "hf_tei_rankings",
        ] {
            let mut readiness_profile =
                profile(endpoint_id, vec!["http://example.test".into()], 3.0);
            readiness_profile.config.wait_for_model_mode = "inference".into();
            let profiles = [readiness_profile];
            let models = ["fixture-model".to_owned()];
            let plan = NativeReadinessPlanFactory
                .prepare(ReadinessPlanInput {
                    endpoints: &endpoints,
                    profiles: &profiles,
                    models: &models,
                })
                .unwrap_or_else(|error| {
                    panic!("{endpoint_id} must prepare readiness probing: {error:#}")
                });
            let transport = Rc::new(ScriptedTransport::new([503, 400].map(|status| {
                ReadinessAttemptResponse {
                    status: Some(status),
                    ..ReadinessAttemptResponse::default()
                }
            })));
            let report = run_plan(
                plan.as_ref(),
                Rc::new(AdvancingClock::new()),
                transport.clone(),
            )
            .unwrap();
            assert_eq!(report.targets_ready, 1, "{endpoint_id}");
            assert_eq!(report.trials, 2, "{endpoint_id}");
            let trials = transport.trials.borrow();
            assert_eq!(trials.len(), 2, "{endpoint_id}");
            for attempt in trials.iter() {
                assert_eq!(
                    attempt.method(),
                    Some(ReadinessMethod::Post),
                    "{endpoint_id}"
                );
                assert_eq!(
                    attempt.url(),
                    "http://example.test/v1/chat/completions",
                    "{endpoint_id}"
                );
                assert_eq!(
                    attempt.body(),
                    Some(&serde_json::json!({
                        "messages": [{"role": "user", "content": "Lo"}],
                        "max_tokens": 1,
                        "model": "fixture-model",
                    })),
                    "{endpoint_id}"
                );
            }
        }
    }

    #[test]
    fn remaining_fallback_dialects_probe_chat_liveness() {
        // The oracle warns and probes the chat dialect for every endpoint type
        // without a dedicated canned template; it never refuses the run. These
        // are the fallback-class dialects, so a readiness-enabled run on any of
        // them probes chat liveness rather than failing at plan time.
        // `raw` and `template` are also absent from the oracle's canned tables,
        // so they chat-fall-back there too.
        let endpoints = EndpointRegistry::builtin().unwrap();
        for endpoint_id in [
            "responses",
            "image_generation",
            "image_edit",
            "video_generation",
            "audio_transcription",
            "huggingface_generate",
            "image_retrieval",
            "solido_rag",
            "raw",
            "template",
        ] {
            let mut readiness_profile =
                profile(endpoint_id, vec!["http://example.test".into()], 3.0);
            readiness_profile.config.wait_for_model_mode = "inference".into();
            if endpoint_id == "template" {
                // The template dialect refuses to prepare without a payload
                // template; the readiness fallback never renders it, so any
                // valid template satisfies the config gate.
                readiness_profile.config.template = Some(r#"{"prompt":"fixture"}"#.into());
            }
            let profiles = [readiness_profile];
            let models = ["fixture-model".to_owned()];
            let plan = NativeReadinessPlanFactory
                .prepare(ReadinessPlanInput {
                    endpoints: &endpoints,
                    profiles: &profiles,
                    models: &models,
                })
                .unwrap_or_else(|error| {
                    panic!("{endpoint_id} must prepare readiness probing: {error:#}")
                });
            let transport = Rc::new(ScriptedTransport::new([503, 400].map(|status| {
                ReadinessAttemptResponse {
                    status: Some(status),
                    ..ReadinessAttemptResponse::default()
                }
            })));
            let report = run_plan(
                plan.as_ref(),
                Rc::new(AdvancingClock::new()),
                transport.clone(),
            )
            .unwrap();
            assert_eq!(report.targets_ready, 1, "{endpoint_id}");
            assert_eq!(report.trials, 2, "{endpoint_id}");
            let trials = transport.trials.borrow();
            assert_eq!(trials.len(), 2, "{endpoint_id}");
            for attempt in trials.iter() {
                assert_eq!(
                    attempt.method(),
                    Some(ReadinessMethod::Post),
                    "{endpoint_id}"
                );
                assert_eq!(
                    attempt.url(),
                    "http://example.test/v1/chat/completions",
                    "{endpoint_id}"
                );
                assert_eq!(
                    attempt.body(),
                    Some(&serde_json::json!({
                        "messages": [{"role": "user", "content": "Lo"}],
                        "max_tokens": 1,
                        "model": "fixture-model",
                    })),
                    "{endpoint_id}"
                );
            }
        }
    }

    #[test]
    fn messages_probes_its_own_dedicated_template() {
        // The oracle HAS a dedicated canned template for the `messages`
        // endpoint type, so this dialect must probe `/v1/messages` with the
        // Anthropic shape rather than falling back to chat.
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile = profile("messages", vec!["http://example.test".into()], 3.0);
        readiness_profile.config.wait_for_model_mode = "inference".into();
        let profiles = [readiness_profile];
        let models = ["fixture-model".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .expect("messages must prepare readiness probing");
        let transport = Rc::new(ScriptedTransport::new([503, 400].map(|status| {
            ReadinessAttemptResponse {
                status: Some(status),
                ..ReadinessAttemptResponse::default()
            }
        })));
        let report = run_plan(
            plan.as_ref(),
            Rc::new(AdvancingClock::new()),
            transport.clone(),
        )
        .unwrap();
        assert_eq!(report.targets_ready, 1);
        assert_eq!(report.trials, 2);
        let trials = transport.trials.borrow();
        assert_eq!(trials.len(), 2);
        for attempt in trials.iter() {
            assert_eq!(attempt.method(), Some(ReadinessMethod::Post));
            assert_eq!(attempt.url(), "http://example.test/v1/messages");
            assert_eq!(
                attempt.body(),
                Some(&serde_json::json!({
                    "messages": [{"role": "user", "content": "Lo"}],
                    "max_tokens": 1,
                    "model": "fixture-model",
                }))
            );
        }
    }

    #[test]
    fn token_native_post_readiness_uses_dispatch_url_construction() {
        for (endpoint_id, default_path) in [
            ("vllm_generate", "/inference/v1/generate"),
            ("sglang_generate", "/generate"),
        ] {
            assert_inference_url(
                endpoint_id,
                "http://example.test",
                None,
                &format!("http://example.test{default_path}"),
            );
            assert_inference_url(
                endpoint_id,
                "http://example.test/gateway/?tenant=blue",
                None,
                &format!("http://example.test/gateway{default_path}?tenant=blue"),
            );
            for (base, path, expected) in [
                (
                    "http://example.test/proxy/?tenant=blue",
                    "/custom",
                    "http://example.test/proxy/custom?tenant=blue",
                ),
                (
                    "http://example.test/v1",
                    "/v1/generate",
                    "http://example.test/v1/generate",
                ),
                (
                    "http://example.test",
                    "/custom/",
                    "http://example.test/custom",
                ),
                (
                    "http://example.test",
                    "/models/{model_name}/generate",
                    "http://example.test/models/fixture-model/generate",
                ),
            ] {
                assert_inference_url(endpoint_id, base, Some(path), expected);
            }
        }
    }

    #[test]
    fn token_native_post_readiness_rejects_non_http_base_urls() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        for endpoint_id in ["vllm_generate", "sglang_generate"] {
            let mut readiness_profile =
                profile(endpoint_id, vec!["ws://example.test".into()], 10.0);
            readiness_profile.config.streaming = endpoint_id == "sglang_generate";
            readiness_profile.config.wait_for_model_mode = "inference".into();
            let profiles = [readiness_profile];
            let models = ["fixture-model".to_owned()];
            let error = NativeReadinessPlanFactory
                .prepare(ReadinessPlanInput {
                    endpoints: &endpoints,
                    profiles: &profiles,
                    models: &models,
                })
                .expect_err("a non-HTTP readiness base must be refused");
            assert!(
                format!("{error:#}").contains("requires an http:// or https:// URL"),
                "{endpoint_id} produced the wrong refusal: {error:#}"
            );
        }
    }

    #[test]
    fn chat_inference_readiness_accepts_a_non_server_error_response() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile = profile(
            "chat",
            vec!["http://example.test/v1/chat/completions".into()],
            10.0,
        );
        readiness_profile.config.wait_for_model_mode = "inference".into();
        let profiles = [readiness_profile];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let transport = Rc::new(ScriptedTransport::new([ReadinessAttemptResponse {
            status: Some(401),
            body: Some(r#"{"error":"unauthorized"}"#.into()),
            grpc_healthy: None,
            error: None,
        }]));

        let report = run_plan(
            plan.as_ref(),
            Rc::new(AdvancingClock::new()),
            transport.clone(),
        )
        .unwrap();

        assert_eq!(report.targets_ready, 1);
        assert_eq!(report.trials, 1);
        let attempt = transport.trials.borrow().last().cloned().unwrap();
        assert_eq!(attempt.method(), Some(ReadinessMethod::Post));
        assert_eq!(attempt.url(), "http://example.test/v1/chat/completions");
        assert_eq!(attempt.body().unwrap()["model"], "model-a");
        assert_eq!(attempt.body().unwrap()["max_tokens"], 1);
    }

    /// The `profile` fixture above, signed with an explicit SigV4 scope. The
    /// endpoint config permits cleartext only for exact loopback hosts.
    fn signed_profile(
        endpoint_id: &str,
        urls: Vec<String>,
        timeout_seconds: f64,
    ) -> ReadinessEndpointProfile {
        let mut profile = profile(endpoint_id, urls, timeout_seconds);
        profile.config.auth_type = Some(EndpointAuthType::Sigv4);
        profile.config.aws_region = Some("us-east-1".into());
        profile.config.aws_service = Some("sagemaker".into());
        profile
    }

    /// The inference-mode probe above, signed with an explicit SigV4 scope.
    fn signed_inference_profile(
        endpoint_id: &str,
        urls: Vec<String>,
        timeout_seconds: f64,
    ) -> ReadinessEndpointProfile {
        let mut profile = signed_profile(endpoint_id, urls, timeout_seconds);
        profile.config.wait_for_model_mode = "inference".into();
        profile
    }

    #[test]
    fn signed_readiness_probe_fails_closed_on_rejected_credentials() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [signed_inference_profile(
            "chat",
            vec!["http://127.0.0.1:8000/v1/chat/completions".into()],
            10.0,
        )];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();

        for status in [401u16, 403] {
            let transport = Rc::new(ScriptedTransport::new([ReadinessAttemptResponse {
                status: Some(status),
                body: Some(r#"{"error":"unauthorized"}"#.into()),
                grpc_healthy: None,
                error: None,
            }]));

            let error = run_plan(
                plan.as_ref(),
                Rc::new(AdvancingClock::new()),
                transport.clone(),
            )
            .unwrap_err();

            let message = error.to_string();
            assert!(
                message.contains("SigV4")
                    && message.contains("credentials")
                    && message.contains(&status.to_string()),
                "HTTP {status} must name the rejected credentials, got: {message}"
            );
            assert_eq!(
                transport.trials.borrow().len(),
                1,
                "a rejected signed probe must fail immediately, not retry"
            );
        }
    }

    #[test]
    fn unsigned_readiness_probe_keeps_accepting_credential_refusals() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile = profile(
            "chat",
            vec!["http://example.test/v1/chat/completions".into()],
            10.0,
        );
        readiness_profile.config.wait_for_model_mode = "inference".into();
        let profiles = [readiness_profile];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let transport = Rc::new(ScriptedTransport::new([ReadinessAttemptResponse {
            status: Some(403),
            body: Some(r#"{"error":"forbidden"}"#.into()),
            grpc_healthy: None,
            error: None,
        }]));

        let report = run_plan(
            plan.as_ref(),
            Rc::new(AdvancingClock::new()),
            transport.clone(),
        )
        .unwrap();

        assert_eq!(report.targets_ready, 1);
        assert_eq!(report.trials, 1);
    }

    #[test]
    fn signed_readiness_fallback_reports_rejected_credentials() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        // Models mode declares the base-URL fallback taken when /v1/models 404s.
        let profiles = [signed_profile(
            "chat",
            vec!["http://127.0.0.1:8000".into()],
            10.0,
        )];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let transport = Rc::new(ScriptedTransport::new([
            // GET /v1/models: no catalog, so the fallback is attempted.
            ReadinessAttemptResponse {
                status: Some(404),
                body: None,
                grpc_healthy: None,
                error: None,
            },
            // Base-URL fallback GET: the signed credentials were refused.
            ReadinessAttemptResponse {
                status: Some(403),
                body: None,
                grpc_healthy: None,
                error: None,
            },
        ]));

        let error = run_plan(
            plan.as_ref(),
            Rc::new(AdvancingClock::new()),
            transport.clone(),
        )
        .unwrap_err();

        let message = error.to_string();
        assert!(
            message.contains("SigV4") && message.contains("credentials"),
            "the fallback must report the credential cause, got: {message}"
        );
        assert_eq!(
            transport.trials.borrow().len(),
            2,
            "the primary probe and one fallback attempt, with no retry"
        );
    }

    #[test]
    fn signed_readiness_probe_fails_closed_on_an_expired_token_rejection() {
        // AWS reports expired session credentials with HTTP 400, which
        // NonServerError's `status < 500` acceptance would otherwise read as
        // ready. The retained body names the credential error.
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [signed_inference_profile(
            "chat",
            vec!["http://127.0.0.1:8000/v1/chat/completions".into()],
            10.0,
        )];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let transport = Rc::new(ScriptedTransport::new([ReadinessAttemptResponse {
            status: Some(400),
            body: Some(
                r#"{"__type":"com.amazon.coral.service#ExpiredTokenException","message":"The security token included in the request is expired"}"#
                    .into(),
            ),
            grpc_healthy: None,
            error: None,
        }]));

        let error = run_plan(
            plan.as_ref(),
            Rc::new(AdvancingClock::new()),
            transport.clone(),
        )
        .unwrap_err();

        let message = error.to_string();
        assert!(
            message.contains("SigV4")
                && message.contains("credentials")
                && message.contains("ExpiredTokenException"),
            "an expired-token rejection must name the credential error, got: {message}"
        );
        assert_eq!(
            transport.trials.borrow().len(),
            1,
            "a rejected signed probe must fail immediately, not retry"
        );
    }

    #[test]
    fn signed_readiness_probe_fails_closed_on_an_error_code_body_field() {
        // Some AWS services signal the rejection through an `ErrorCode` body
        // field rather than `__type`/`code`, so that field is consulted too: a
        // 400 whose only credential signal is `ErrorCode` must not fall back to
        // the `< 500` acceptance.
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [signed_inference_profile(
            "chat",
            vec!["http://127.0.0.1:8000/v1/chat/completions".into()],
            10.0,
        )];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let transport = Rc::new(ScriptedTransport::new([ReadinessAttemptResponse {
            status: Some(400),
            body: Some(r#"{"ErrorCode":"RequestExpired","message":"Request has expired"}"#.into()),
            grpc_healthy: None,
            error: None,
        }]));

        let error = run_plan(
            plan.as_ref(),
            Rc::new(AdvancingClock::new()),
            transport.clone(),
        )
        .unwrap_err();

        let message = error.to_string();
        assert!(
            message.contains("SigV4") && message.contains("RequestExpired"),
            "an ErrorCode body field must be diagnosed as a credential rejection, got: {message}"
        );
        assert_eq!(
            transport.trials.borrow().len(),
            1,
            "a rejected signed probe must fail immediately, not retry"
        );
    }

    #[test]
    fn signed_readiness_probe_keeps_a_generic_bad_request_accepted() {
        // 400 is also the ordinary bad-request status, so a signed probe whose
        // body names no credential error keeps the endpoint-owned acceptance
        // (`NonServerError` reads any status below 500 as ready) instead of
        // being reported as a credential failure.
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [signed_inference_profile(
            "chat",
            vec!["http://127.0.0.1:8000/v1/chat/completions".into()],
            10.0,
        )];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let transport = Rc::new(ScriptedTransport::new([ReadinessAttemptResponse {
            status: Some(400),
            body: Some(r#"{"message":"unsupported parameter"}"#.into()),
            grpc_healthy: None,
            error: None,
        }]));

        let report = run_plan(
            plan.as_ref(),
            Rc::new(AdvancingClock::new()),
            transport.clone(),
        )
        .unwrap();

        assert_eq!(report.targets_ready, 1);
        assert_eq!(report.trials, 1);
    }

    #[test]
    fn signed_readiness_probe_points_at_the_path_for_an_unrouted_api_gateway_route() {
        // API Gateway answers a path it does not route with 403 "Missing
        // Authentication Token" on a perfectly valid signature, so the
        // diagnosis must point at the URL rather than sending the operator to
        // re-check their AWS profile.
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [signed_inference_profile(
            "chat",
            vec!["http://127.0.0.1:8000/v1/chat/completions".into()],
            10.0,
        )];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let transport = Rc::new(ScriptedTransport::new([ReadinessAttemptResponse {
            status: Some(403),
            body: Some(r#"{"message":"Missing Authentication Token"}"#.into()),
            grpc_healthy: None,
            error: None,
        }]));

        let error = run_plan(
            plan.as_ref(),
            Rc::new(AdvancingClock::new()),
            transport.clone(),
        )
        .unwrap_err();

        let message = error.to_string();
        assert!(
            message.contains("does not route") && message.contains("endpoint path"),
            "an unrouted API Gateway path must be diagnosed as a path problem, got: {message}"
        );
        assert!(
            !message.contains("credentials, region, or service"),
            "the credential cause must not be asserted when the body names a path problem: {message}"
        );
    }

    #[test]
    fn signed_readiness_probe_does_not_read_a_credential_token_out_of_free_text() {
        // A 400 whose text merely echoes a credential-looking token is not a
        // credential refusal: only structured error-code fields are consulted,
        // so a healthy endpoint is not failed with a misdirecting diagnosis.
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [signed_inference_profile(
            "chat",
            vec!["http://127.0.0.1:8000/v1/chat/completions".into()],
            10.0,
        )];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let transport = Rc::new(ScriptedTransport::new([ReadinessAttemptResponse {
            status: Some(400),
            body: Some(r#"{"error":{"message":"The model 'ExpiredToken' does not exist"}}"#.into()),
            grpc_healthy: None,
            error: None,
        }]));

        let report = run_plan(
            plan.as_ref(),
            Rc::new(AdvancingClock::new()),
            transport.clone(),
        )
        .unwrap();

        assert_eq!(report.targets_ready, 1);
        assert_eq!(report.trials, 1);
    }

    #[test]
    fn kserve_policy_retries_on_server_error_with_injected_clock_and_transport() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [profile(
            "kserve_chat",
            vec!["http://example.test:8080/old/path?keep=yes".into()],
            10.0,
        )];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let clock = Rc::new(AdvancingClock::new());
        let transport = Rc::new(ScriptedTransport::new([
            ReadinessAttemptResponse {
                status: Some(503),
                body: Some("loading".into()),
                grpc_healthy: None,
                error: Some("server unavailable".into()),
            },
            ReadinessAttemptResponse {
                status: Some(204),
                body: None,
                grpc_healthy: None,
                error: None,
            },
        ]));

        let report = run_plan(plan.as_ref(), clock.clone(), transport.clone()).unwrap();

        assert_eq!(report.targets_ready, 1);
        assert_eq!(report.trials, 2);
        assert_eq!(clock.now_ns(), 2_000_000_000);
        let trials = transport.trials.borrow();
        assert_eq!(trials.len(), 2);
        for attempt in trials.iter() {
            assert_eq!(attempt.method(), Some(ReadinessMethod::Get));
            assert_eq!(
                attempt.url(),
                "http://example.test:8080/openai/v1/models?keep=yes"
            );
            assert_eq!(attempt.timeout_ns(), GET_REQUEST_TIMEOUT_FLOOR_NS);
            assert_eq!(
                attempt.headers().get("Authorization").map(String::as_str),
                Some("Bearer readiness-secret")
            );
            assert!(attempt.body().is_none());
        }
    }

    #[test]
    fn timeout_is_per_target_and_caps_the_last_attempt_deadline() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let profiles = [profile(
            "kserve_chat",
            vec!["http://example.test".into()],
            3.0,
        )];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let clock = Rc::new(AdvancingClock::new());
        let transport = Rc::new(ScriptedTransport::new([]));

        let error = run_plan(plan.as_ref(), clock.clone(), transport.clone())
            .unwrap_err()
            .to_string();

        assert!(error.contains("after 2 attempt(s)"), "{error}");
        assert_eq!(clock.now_ns(), 3_000_000_000);
        let trials = transport.trials.borrow();
        assert_eq!(trials[0].timeout_ns(), 3_000_000_000);
        assert_eq!(trials[1].timeout_ns(), 1_000_000_000);
    }

    #[test]
    fn native_transport_factory_retains_the_injected_clock() {
        let clock = Rc::new(AdvancingClock::new());
        let transport = NativeReadinessTransportFactory.build(clock);
        assert!(format!("{transport:?}").contains("NativeReadinessTransport"));
    }

    #[test]
    fn native_transport_reuses_resources_for_equal_attempt_policy() {
        let transport = NativeReadinessTransport {
            clock: Rc::new(AdvancingClock::new()),
            transports: RefCell::new(Vec::new()),
            #[cfg(feature = "grpc")]
            grpc_transports: RefCell::new(Vec::new()),
        };
        let client = ClientConfig {
            ssl_verify: false,
            max_connections_per_origin: 7,
            keepalive_ns: Some(250_000_000),
            http_version: HttpVersion::Http2PriorKnowledge,
            ..ClientConfig::default()
        };
        let first = transport.transport_for(5_000_000_000, &client);
        let second = transport.transport_for(5_000_000_000, &client);
        let capped = transport.transport_for(1_000_000_000, &client);
        assert!(Rc::ptr_eq(&first, &second));
        assert!(!Rc::ptr_eq(&first, &capped));
        assert_eq!(transport.transports.borrow().len(), 2);
        #[cfg(feature = "grpc")]
        {
            let grpc_client = readiness_grpc_client_config(2_000_000_000, &client);
            assert_eq!(grpc_client.max_connect_retries, 0);
            assert_eq!(grpc_client.connect_retry_backoff_ns, 0);
            assert_eq!(grpc_client.total_timeout_ns, Some(2_000_000_000));
        }
    }

    #[cfg(feature = "grpc")]
    #[test]
    fn grpc_transport_for_refuses_authored_endpoint_tls_material() {
        // validate_endpoint_profiles_v2 rejects this combination statically;
        // the transport factory refuses it again rather than silently probing
        // without the authored policy. A provider-built config with no custom
        // roots is enough to stand in for resolved authored material here.
        let transport = NativeReadinessTransport {
            clock: Rc::new(AdvancingClock::new()),
            transports: RefCell::new(Vec::new()),
            grpc_transports: RefCell::new(Vec::new()),
        };
        let client = ClientConfig {
            prepared_tls: Some(
                aiperf_core::transport_http_wire::config::PreparedTlsClientConfig::from_provider_pem(
                    None, None, None,
                )
                .expect("default native trust policy"),
            ),
            ..ClientConfig::default()
        };
        let error = transport
            .grpc_transport_for("health.example.test:8443", 1_000_000_000, &client)
            .expect_err("authored endpoint TLS material must fail closed");
        assert_eq!(
            error.to_string(),
            "gRPC readiness cannot honor authored endpoint TLS material"
        );
    }

    #[cfg(feature = "grpc")]
    #[test]
    fn grpc_readiness_retries_unhealthy_and_rpc_errors_without_http_fallback() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile = profile(
            "sglang_runtime_v1_generate",
            vec!["grpcs://health.example.test:8443".into()],
            10.0,
        );
        readiness_profile.config.streaming = true;
        readiness_profile.connection_reuse = ConnectionReuseStrategy::Never;
        readiness_profile.config.extra = serde_json::json!({
            "stream_output_mode": "incremental",
        })
        .as_object()
        .cloned();
        readiness_profile
            .config
            .headers
            .insert("authorization".into(), "Bearer readiness-secret".into());
        readiness_profile
            .config
            .headers
            .insert("x-tenant".into(), "tenant-a".into());
        let profiles = [readiness_profile];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let clock = Rc::new(AdvancingClock::new());
        let transport = Rc::new(ScriptedTransport::new([
            ReadinessAttemptResponse {
                grpc_healthy: Some(false),
                ..ReadinessAttemptResponse::default()
            },
            ReadinessAttemptResponse {
                error: Some("gRPC status UNAVAILABLE: loading".into()),
                ..ReadinessAttemptResponse::default()
            },
            ReadinessAttemptResponse {
                grpc_healthy: Some(true),
                ..ReadinessAttemptResponse::default()
            },
        ]));

        let report = run_plan(plan.as_ref(), clock.clone(), transport.clone()).unwrap();

        assert_eq!(report.targets_ready, 1);
        assert_eq!(report.trials, 3);
        assert_eq!(clock.now_ns(), 4_000_000_000);
        let trials = transport.trials.borrow();
        assert_eq!(trials.len(), 3, "gRPC health never issues an HTTP fallback");
        assert!(
            !format!("{:?}", trials[0]).contains("readiness-secret"),
            "readiness request diagnostics must not expose authentication metadata"
        );
        for attempt in trials.iter() {
            assert_eq!(attempt.connection_reuse(), ConnectionReuseStrategy::Never);
            let ReadinessAttemptKind::Grpc { authority, request } = attempt.kind() else {
                panic!("gRPC health readiness must remain on the gRPC transport");
            };
            assert_eq!(authority, "grpcs://health.example.test:8443");

            assert_eq!(
                request.headers.get("Authorization").map(String::as_str),
                Some("Bearer readiness-secret")
            );
            assert_eq!(
                request.headers.get("x-tenant").map(String::as_str),
                Some("tenant-a")
            );
        }
    }

    #[cfg(feature = "grpc")]
    #[test]
    fn grpc_readiness_caps_the_last_attempt_at_the_injected_clock_deadline() {
        let endpoints = EndpointRegistry::builtin().unwrap();
        let mut readiness_profile = profile(
            "sglang_runtime_v1_generate",
            vec!["grpc://health.example.test:50051".into()],
            3.0,
        );
        readiness_profile.config.streaming = true;
        readiness_profile.config.extra = serde_json::json!({
            "stream_output_mode": "incremental",
        })
        .as_object()
        .cloned();
        let profiles = [readiness_profile];
        let models = ["model-a".to_owned()];
        let plan = NativeReadinessPlanFactory
            .prepare(ReadinessPlanInput {
                endpoints: &endpoints,
                profiles: &profiles,
                models: &models,
            })
            .unwrap();
        let clock = Rc::new(AdvancingClock::new());
        let transport = Rc::new(ScriptedTransport::new([
            ReadinessAttemptResponse {
                grpc_healthy: Some(false),
                ..ReadinessAttemptResponse::default()
            },
            ReadinessAttemptResponse {
                grpc_healthy: Some(false),
                ..ReadinessAttemptResponse::default()
            },
        ]));

        let error = run_plan(plan.as_ref(), clock.clone(), transport.clone())
            .unwrap_err()
            .to_string();

        assert!(error.contains("gRPC healthy=false"), "{error}");
        assert_eq!(clock.now_ns(), 3_000_000_000);
        let trials = transport.trials.borrow();
        assert_eq!(trials.len(), 2);
        assert_eq!(trials[0].timeout_ns(), 2_000_000_000);
        assert_eq!(trials[1].timeout_ns(), 1_000_000_000);
    }

    fn listing_response(body: &str) -> ReadinessAttemptResponse {
        ReadinessAttemptResponse {
            status: Some(200),
            body: Some(body.to_owned()),
            ..ReadinessAttemptResponse::default()
        }
    }

    #[test]
    fn listed_models_reads_ids_in_listing_order() {
        let models = parse_listed_models(&listing_response(
            r#"{"object":"list","data":[{"id":"b"},{"id":"a"}]}"#,
        ))
        .expect("a well-formed listing parses");
        assert_eq!(models, vec!["b".to_owned(), "a".to_owned()]);
    }

    #[test]
    fn listed_models_collapses_repeated_ids() {
        // A server that repeats an entry serves one model, not two: discovery
        // must not read the duplicate as an ambiguous endpoint.
        let models = parse_listed_models(&listing_response(
            r#"{"data":[{"id":"only"},{"id":"only"}]}"#,
        ))
        .expect("repeated ids parse");
        assert_eq!(models, vec!["only".to_owned()]);
    }

    #[test]
    fn listed_models_refuses_an_entry_without_a_string_id() {
        // A partially-readable listing must not read as an unambiguous
        // single-model endpoint: the unreadable entry could be a second model.
        for body in [
            r#"{"data":[{"id":"kept"},{"object":"model"}]}"#,
            r#"{"data":[{"id":"kept"},{"id":7}]}"#,
            r#"{"data":[{"id":"kept"},{"id":""}]}"#,
            r#"{"data":[{"id":"kept"},null]}"#,
            r#"{"data":[{"id":"kept"},"served-model"]}"#,
        ] {
            assert!(
                parse_listed_models(&listing_response(body)).is_err(),
                "an entry without a usable string id must be refused: {body}"
            );
        }
    }

    #[test]
    fn listed_models_reports_an_empty_listing_as_empty() {
        let models = parse_listed_models(&listing_response(r#"{"data":[]}"#))
            .expect("an empty listing is a valid answer");
        assert!(models.is_empty());
    }

    #[test]
    fn listed_models_refuses_every_unreadable_listing() {
        for (label, response) in [
            (
                "transport error",
                ReadinessAttemptResponse {
                    error: Some("connection refused".into()),
                    ..ReadinessAttemptResponse::default()
                },
            ),
            (
                "no response",
                ReadinessAttemptResponse {
                    status: None,
                    ..ReadinessAttemptResponse::default()
                },
            ),
            (
                "http error",
                ReadinessAttemptResponse {
                    status: Some(404),
                    body: Some("{}".into()),
                    ..ReadinessAttemptResponse::default()
                },
            ),
            (
                "no body",
                ReadinessAttemptResponse {
                    status: Some(200),
                    ..ReadinessAttemptResponse::default()
                },
            ),
            ("not json", listing_response("not json")),
            ("no data array", listing_response(r#"{"object":"list"}"#)),
            ("data is not an array", listing_response(r#"{"data":{}}"#)),
        ] {
            assert!(
                parse_listed_models(&response).is_err(),
                "{label} must be refused, not read as an empty listing"
            );
        }
    }

    fn run_discovery(
        profile: &ReadinessEndpointProfile,
        transport: Rc<dyn ReadinessTransport>,
    ) -> Result<Vec<String>> {
        let endpoints = EndpointRegistry::builtin().unwrap();
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(discover_served_models(profile, &endpoints, transport))
    }

    fn listing(body: &str) -> Rc<ScriptedTransport> {
        Rc::new(ScriptedTransport::new([listing_response(body)]))
    }

    #[test]
    fn discovery_reports_the_single_served_model() {
        let transport = listing(r#"{"data":[{"id":"only-model"}]}"#);
        let models = run_discovery(
            &profile("chat", vec!["http://127.0.0.1:8000".into()], 0.0),
            transport.clone(),
        )
        .expect("a single-model listing resolves");
        assert_eq!(models, vec!["only-model".to_owned()]);
        // Discovery is a one-shot `GET` of the dialect's listing path, issued
        // even though the profile authored no readiness timeout.
        let trials = transport.trials.borrow();
        assert_eq!(trials.len(), 1);
        assert_eq!(trials[0].method(), Some(ReadinessMethod::Get));
        assert!(
            trials[0].url().ends_with("/v1/models"),
            "{:?}",
            trials[0].url()
        );
    }

    #[test]
    fn discovery_keeps_its_native_origin_relative_listing_path() {
        let transport = listing(r#"{"data":[{"id":"only-model"}]}"#);
        let models = run_discovery(
            &profile(
                "chat",
                vec!["http://host:8000/proxy;tenant=blue?tag=a".into()],
                0.0,
            ),
            transport.clone(),
        )
        .expect("a single-model listing resolves");
        assert_eq!(models, vec!["only-model".to_owned()]);
        let trials = transport.trials.borrow();
        assert_eq!(trials.len(), 1);
        assert_eq!(trials[0].url(), "http://host:8000/v1/models?tag=a");
    }

    #[test]
    fn discovery_reports_an_empty_listing_as_empty() {
        // The refusal belongs to the caller, which has the remedy to print;
        // discovery's job is only to report what the endpoint listed.
        let models = run_discovery(
            &profile("chat", vec!["http://127.0.0.1:8000".into()], 0.0),
            listing(r#"{"data":[]}"#),
        )
        .expect("an empty listing is a readable answer");
        assert!(models.is_empty());
    }

    #[test]
    fn discovery_requires_every_endpoint_url_to_agree() {
        let transport = Rc::new(ScriptedTransport::new([
            listing_response(r#"{"data":[{"id":"one"}]}"#),
            listing_response(r#"{"data":[{"id":"one"},{"id":"two"}]}"#),
        ]));
        let error = run_discovery(
            &profile(
                "chat",
                vec!["http://first:8000".into(), "http://second:8000".into()],
                0.0,
            ),
            transport.clone(),
        )
        .expect_err("replicas that disagree must be refused");
        let message = format!("{error:#}");
        assert!(message.contains("disagree"), "{message}");
        assert!(message.contains("http://first:8000"), "{message}");
        assert!(message.contains("http://second:8000"), "{message}");
        assert_eq!(transport.trials.borrow().len(), 2);
    }

    #[test]
    fn discovery_redacts_credentials_from_every_url_it_reports() {
        let transport = Rc::new(ScriptedTransport::new([
            listing_response(r#"{"data":[{"id":"one"}]}"#),
            listing_response(r#"{"data":[{"id":"two"}]}"#),
        ]));
        let error = run_discovery(
            &profile_without_api_key(
                "chat",
                vec![
                    "http://user:secret@first:8000".into(),
                    "http://user:secret@second:8000".into(),
                ],
            ),
            transport,
        )
        .expect_err("replicas that disagree must be refused");
        let message = format!("{error:#}");
        assert!(
            !message.contains("secret"),
            "a configured URL's credentials must never reach a diagnostic: {message}"
        );
        assert!(message.contains("first:8000"), "{message}");
    }

    #[test]
    fn discovery_attaches_url_userinfo_credentials_to_the_listing() {
        let transport = listing(r#"{"data":[{"id":"only-model"}]}"#);
        run_discovery(
            &profile_without_api_key("chat", vec!["http://user:secret@host:8000".into()]),
            transport.clone(),
        )
        .expect("a userinfo URL resolves");
        let trials = transport.trials.borrow();
        let authorization = trials[0]
            .headers()
            .get("Authorization")
            .expect("the URL's userinfo becomes an Authorization header");
        assert!(authorization.starts_with("Basic "), "{authorization}");
    }

    #[test]
    fn discovery_reports_the_raw_dialect_listing_from_its_chat_fallback_probe() {
        // `raw` has no dedicated readiness template, so its policy borrows the
        // chat-compatible fallback probe. In `models` mode that probe is a `GET
        // /v1/models` classified as `ModelListed`, which is exactly the listing
        // discovery reads — a raw endpoint is discoverable.
        let transport = listing(r#"{"data":[{"id":"only-model"}]}"#);
        let models = run_discovery(
            &profile("raw", vec!["http://127.0.0.1:8000".into()], 0.0),
            transport.clone(),
        )
        .expect("the raw dialect's fallback probe provides a model listing");
        assert_eq!(models, vec!["only-model".to_owned()]);
        let trials = transport.trials.borrow();
        assert_eq!(trials.len(), 1);
        assert_eq!(trials[0].method(), Some(ReadinessMethod::Get));
        assert!(
            trials[0].url().ends_with("/v1/models"),
            "{:?}",
            trials[0].url()
        );
    }

    #[test]
    fn discovery_refuses_a_dialect_that_declares_no_listing() {
        // `vllm_generate` declares an inference POST as its readiness probe and
        // no listing at all, so discovery still has nothing it can read.
        let error = run_discovery(
            &profile("vllm_generate", vec!["http://127.0.0.1:8000".into()], 0.0),
            listing(r#"{"data":[{"id":"one"}]}"#),
        )
        .expect_err("a listing-less dialect must be refused");
        let message = format!("{error:#}");
        assert!(message.contains("declares no model listing"), "{message}");
    }

    #[test]
    fn discovery_surfaces_the_unsupported_policy_reason() {
        // A dialect that declines readiness with an explicit `Unsupported`
        // policy reaches the `Unsupported` arm. Its own reason is the
        // actionable half of the refusal; dropping it leaves the operator with
        // no explanation of why the dialect has no listing.
        let error = run_discovery(
            &profile(
                "riva_text_classify",
                vec!["http://127.0.0.1:8000".into()],
                0.0,
            ),
            listing(r#"{"data":[{"id":"one"}]}"#),
        )
        .expect_err("a dialect with no readiness policy must be refused");
        let message = format!("{error:#}");
        assert!(message.contains("declares no model listing"), "{message}");
        assert!(
            message.contains("riva endpoints do not define a model-readiness RPC"),
            "the Unsupported reason must reach the user: {message}"
        );
    }

    #[test]
    fn discovery_names_the_readiness_override_that_shadowed_the_listing() {
        // `chat` declares a listing, but an authored `readiness_path` replaces
        // the dialect's policy outright. The refusal must point at the override
        // rather than blame the dialect.
        let mut profile = profile("chat", vec!["http://127.0.0.1:8000".into()], 0.0);
        profile.config.readiness_path = Some("/health".to_owned());
        let error = run_discovery(&profile, listing(r#"{"data":[{"id":"one"}]}"#))
            .expect_err("an overridden listing must be refused");
        let message = format!("{error:#}");
        assert!(message.contains("readiness_path"), "{message}");
        assert!(
            !message.contains("declares no model listing"),
            "the override, not the dialect, is the cause: {message}"
        );
    }
}
