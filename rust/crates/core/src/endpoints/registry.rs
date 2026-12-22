// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frozen endpoint composition and worker-local preparation.
//!
//! The registry is mutable only through [`EndpointRegistryBuilder`] during
//! process composition. Runtime workers resolve authored IDs before scheduling,
//! prepare one binding per profile, and dispatch through an [`EndpointKey`]
//! indexed [`PreparedEndpointTable`]. This keeps catalog discovery and string
//! lookup out of the request path while leaving endpoint construction open to
//! statically linked factories.

use crate::model::exchange::headers::HeaderList;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use serde_json::Value;

use crate::grpc_protocols::{GrpcApplicationRequest, GrpcResponseFrame, GrpcTransportEnd};

pub(crate) use crate::model::exchange::endpoint::WebSocketCapabilities;
pub(crate) use crate::model::exchange::endpoint::WebSocketConnectionModel;
pub(crate) use crate::model::exchange::endpoint::WebSocketCorrelation;
pub(crate) use crate::model::exchange::endpoint::WebSocketDialect;

use crate::endpoints::config::{EffectiveEndpointConfig, EndpointConfig, RawEndpointConfig};
use crate::endpoints::contract::Endpoint;
use crate::endpoints::extraction::PartTypes;
use crate::endpoints::metadata::{EndpointDescriptor, EndpointType};
use crate::endpoints::models::{
    EndpointError, EndpointResult, ExtractedPayload, ParsedResponse, RequestInfo, RequestRecord,
    ServerResponse, Turn,
};
use crate::model::exchange::credit::CreditPhase;
use crate::model::exchange::endpoint::CurrentTurnBoundary;
use crate::model::exchange::endpoint::Overrides;
use crate::model::exchange::endpoint::PreparedWsOperation;
use crate::segment_store::body_plan::{BodyPlan, FieldValue, RequestBindings};
use crate::segment_store::segment::SegmentStore;
use smallvec::SmallVec;

#[cfg(test)]
std::thread_local! {
    /// Media-evidence runs, so a test can prove that a media-free request
    /// answers its media evidence from the typed turns instead.
    static MEDIA_EVIDENCE_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn reset_media_evidence_runs() {
    MEDIA_EVIDENCE_RUNS.with(|runs| runs.set(0));
}

#[cfg(test)]
fn media_evidence_runs() -> usize {
    MEDIA_EVIDENCE_RUNS.with(std::cell::Cell::get)
}

/// Open canonical endpoint identifier.
///
/// Alias of the shared [`crate::registry::registry_id::RegistryId`]: construction
/// normalizes case and hyphens and rejects only an empty spelling. Registry
/// membership is deliberately checked later (not at construction) so a
/// syntactically valid ID from a custom runner distribution survives wire
/// deserialization.
pub(crate) use crate::registry::registry_id::RegistryId as EndpointId;
/// Invalid (empty) open endpoint identifier.
pub(crate) use crate::registry::registry_id::RegistryIdError as EndpointIdError;

/// Endpoint registry construction, lookup, or preparation failure.
#[derive(Debug, thiserror::Error)]
pub enum EndpointRegistryError {
    /// A descriptor contains an invalid canonical ID or alias.
    #[error("{0}")]
    InvalidId(#[from] EndpointIdError),
    /// A canonical ID or alias collides with an existing registration.
    #[error(
        "endpoint name {name:?} for {incoming:?} conflicts with registered endpoint {existing:?}"
    )]
    DuplicateName {
        /// Colliding name.
        name: EndpointId,
        /// Existing canonical owner.
        existing: EndpointId,
        /// Canonical owner being registered.
        incoming: EndpointId,
    },
    /// An authored ID is valid but absent from this compiled runner.
    #[error(
        "unknown endpoint {requested:?}; compiled endpoints: {}",
        available.iter().map(EndpointId::as_str).collect::<Vec<_>>().join(", ")
    )]
    UnknownEndpoint {
        /// Authored canonical ID or alias.
        requested: EndpointId,
        /// Deterministically ordered canonical catalog.
        available: Vec<EndpointId>,
    },
    /// Endpoint-specific validation or preparation failed.
    #[error("{0}")]
    Preparation(#[from] EndpointError),
    /// More dense prepared bindings were added than `u32` can address.
    #[error("more than u32::MAX endpoint bindings were prepared")]
    TooManyPreparedEndpoints,
    /// A dense endpoint key is outside the worker-local table.
    #[error("endpoint key {} is not prepared", .0.index())]
    UnknownEndpointKey(EndpointKey),
    /// A protocol-v1 caller selected a factory without an [`Endpoint`] adapter.
    #[error("endpoint {0:?} has no protocol-v1 Endpoint compatibility adapter")]
    NoLegacyAdapter(EndpointId),
    /// Multiple declarations claim one closed protocol-v1 endpoint type.
    #[error(
        "protocol-v1 endpoint type {endpoint_type:?} for {incoming:?} at {incoming_origin:?} conflicts with {existing:?} at {existing_origin:?}"
    )]
    DuplicateProtocolV1Type {
        /// Closed protocol-v1 type with more than one selected owner.
        endpoint_type: EndpointType,
        /// Existing descriptor owner.
        existing: EndpointId,
        /// Existing declaration source.
        existing_origin: crate::endpoints::DeclarationOrigin,
        /// Incoming descriptor owner.
        incoming: EndpointId,
        /// Incoming declaration source.
        incoming_origin: crate::endpoints::DeclarationOrigin,
    },
}

/// Startup factory for one endpoint dialect.
///
/// Factories are immutable registry values. Each worker calls [`Self::prepare`]
/// once per selected profile and owns the returned binding locally.
pub trait EndpointFactory: fmt::Debug + Send + Sync {
    /// Return the canonical descriptor registered with this factory.
    fn descriptor(&self) -> &'static EndpointDescriptor;

    /// WebSocket protocol capabilities registered by this dialect, if any.
    fn websocket_capabilities(&self) -> Option<WebSocketCapabilities> {
        None
    }

    /// Apply endpoint-specific validation after generic descriptor policy.
    fn validate_config(&self, _config: &mut RawEndpointConfig) -> EndpointResult<()> {
        Ok(())
    }

    /// Construct one worker-local prepared binding.
    fn prepare(&self, config: EffectiveEndpointConfig)
    -> EndpointResult<Box<dyn PreparedEndpoint>>;

    /// Return the decoded-JSON adapter for protocol-v1 callers.
    fn legacy_endpoint(&self) -> Option<Arc<dyn Endpoint>> {
        None
    }
}

/// Request view consumed by prepared endpoints, retaining shared prompt storage.
///
/// Endpoint policy is intentionally absent: a prepared endpoint can read only
/// its own validated [`EffectiveEndpointConfig`]. The protocol-v1
/// [`RequestInfo`] conversion is a compatibility wrapper outside the prepared
/// request path.
#[derive(Clone, Debug)]
pub struct PreparedRequest<'a> {
    primary_model_name: &'a str,
    turns: &'a [Turn],
    system_message: Option<Arc<str>>,
    user_context_message: Option<&'a str>,
    credit_phase: CreditPhase,
    x_request_id: Option<&'a str>,
    x_correlation_id: Option<&'a str>,
    conversation_id: Option<&'a str>,
}

impl<'a> PreparedRequest<'a> {
    /// Borrow request metadata and turns while retaining the shared system prompt.
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        primary_model_name: &'a str,
        turns: &'a [Turn],
        system_message: Option<Arc<str>>,
        user_context_message: Option<&'a str>,
        credit_phase: CreditPhase,
        x_request_id: Option<&'a str>,
        x_correlation_id: Option<&'a str>,
        conversation_id: Option<&'a str>,
    ) -> Self {
        Self {
            primary_model_name,
            turns,
            system_message,
            user_context_message,
            credit_phase,
            x_request_id,
            x_correlation_id,
            conversation_id,
        }
    }

    /// Primary model used unless a turn overrides it.
    pub const fn primary_model_name(&self) -> &'a str {
        self.primary_model_name
    }

    /// Authored and reconstructed turns for this dispatch.
    pub const fn turns(&self) -> &'a [Turn] {
        self.turns
    }

    /// Shared system message.
    pub fn system_message(&self) -> Option<&str> {
        self.system_message.as_deref()
    }

    /// Retain the prompt's existing allocation for continuation metadata.
    pub(crate) fn retain_system_message(&self) -> Option<Bytes> {
        // `Arc<str>` does not implement `AsRef<[u8]>`; this owner adapter lets
        // Bytes pin its UTF-8 storage without copying the prompt.
        struct PromptOwner(Arc<str>);

        impl AsRef<[u8]> for PromptOwner {
            fn as_ref(&self) -> &[u8] {
                self.0.as_bytes()
            }
        }

        self.system_message
            .as_ref()
            .map(|prompt| Bytes::from_owner(PromptOwner(Arc::clone(prompt))))
    }

    /// Per-conversation user context message.
    pub const fn user_context_message(&self) -> Option<&'a str> {
        self.user_context_message
    }

    /// Warmup or profiling phase.
    pub const fn credit_phase(&self) -> CreditPhase {
        self.credit_phase
    }

    /// Request correlation ID exposed to templates.
    pub const fn x_request_id(&self) -> Option<&'a str> {
        self.x_request_id
    }

    /// Session correlation ID exposed to templates.
    pub const fn x_correlation_id(&self) -> Option<&'a str> {
        self.x_correlation_id
    }

    /// Authored conversation ID exposed to templates.
    pub const fn conversation_id(&self) -> Option<&'a str> {
        self.conversation_id
    }
}

impl<'a> From<&'a RequestInfo> for PreparedRequest<'a> {
    fn from(request: &'a RequestInfo) -> Self {
        Self::new(
            &request.model_endpoint.primary_model_name,
            &request.turns,
            request.system_message.as_deref().map(Arc::from),
            request.user_context_message.as_deref(),
            request.credit_phase,
            request.x_request_id.as_deref(),
            request.x_correlation_id.as_deref(),
            request.conversation_id.as_deref(),
        )
    }
}

/// Allocation-free formatter seam for protocol-v1 endpoint adapters.
pub trait PreparedEndpointBehavior: Endpoint {
    /// Format through a borrowed request and identity-free validated policy.
    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan>;

    /// Exact image evidence from typed inputs after successful formatting.
    /// `Some(0)` is authoritative no-image evidence; `None` is unknown, including
    /// when overrides replace the typed inputs consumed by the formatter.
    fn prepared_image_count(
        &self,
        _request: &PreparedRequest<'_>,
        _config: &RawEndpointConfig,
    ) -> Option<u32> {
        None
    }

    /// Top-level generation field eligible for prepared numeric output binding.
    /// Nested or undeclared generation contracts do not opt into this binding.
    fn output_token_field(&self, _config: &RawEndpointConfig) -> Option<&'static str> {
        None
    }

    /// Generation cap the dialect sends when a turn authors none.
    /// A compiled request whose turn authors no cap and whose extras do not own
    /// the field reserves this default as its numeric output slot, so an
    /// invocation limit (the agentic primer) replaces it.
    fn default_output_token_limit(&self) -> Option<u32> {
        None
    }

    /// Message-program semantics explicitly owned by this dialect.
    /// Unknown endpoint implementations retain ordinary dispatch formatting.
    fn message_program_policy(&self) -> Option<MessageProgramPolicy> {
        None
    }

    /// Current authored input required by this formatter, when supplied by a graph.
    /// Unknown implementations retain ordinary formatting with no projection.
    fn graph_input_consumption(&self) -> Option<GraphInputConsumption> {
        None
    }

    /// Cold opt-in compilation of one typed current-media graph input: the final
    /// body after every extras merge plus this formatter's own retained-audio
    /// evidence from that same body. The default declines: ordinary dispatch
    /// formatting runs and no observation exists. Errors keep their ordinary
    /// formatting meaning; the caller caches unavailability and never turns an
    /// observation failure into a new refusal.
    fn compile_current_input_body(
        &self,
        _request: &PreparedRequest<'_>,
        _config: &RawEndpointConfig,
    ) -> EndpointResult<Option<PreparedCurrentInputBody>> {
        Ok(None)
    }

    /// Whether graph formatting reads the complete logical prompt as plain text.
    /// This is independent of current-only media selection and defaults to false.
    fn needs_graph_logical_text(&self) -> bool {
        false
    }

    /// Compile only the dialect envelope, leaving its prompt array reserved.
    /// `None` identifies dialects whose input is not a compiled message array.
    fn format_program_envelope(
        &self,
        _request: &PreparedRequest<'_>,
        _config: &RawEndpointConfig,
    ) -> EndpointResult<Option<BodyPlan>> {
        Ok(None)
    }

    /// Compile only this dialect's message-array elements and their
    /// current-turn extent, without the envelope or a complete body plan.
    ///
    /// [`PreparedEndpoint::compile_body_program`] needs exactly these two values
    /// from [`format_payload`](PreparedEndpoint::format_payload) and drops the
    /// rest of the plan. Answering here keeps the envelope compilation already
    /// built from being built a second time. `None` keeps the whole-body path,
    /// which is always correct and merely slower.
    fn format_program_wires(
        &self,
        _request: &PreparedRequest<'_>,
        _config: &RawEndpointConfig,
    ) -> EndpointResult<Option<ProgramWires>> {
        Ok(None)
    }

    /// Lower one request into complete WebSocket application messages while the
    /// segment store is still available.
    fn prepare_ws_operation(
        &self,
        _request: &PreparedRequest<'_>,
        _config: &RawEndpointConfig,
        _body: &BodyPlan,
        _store: &dyn SegmentStore,
        _overrides: &Overrides,
    ) -> EndpointResult<PreparedWsOperation> {
        Err(EndpointError::InvalidConfig(format!(
            "endpoint {:?} does not support the websocket transport",
            self.descriptor().id
        )))
    }

    /// See [`PreparedEndpoint::websocket_capabilities`].
    fn websocket_capabilities(&self) -> Option<WebSocketCapabilities> {
        None
    }

    /// See [`PreparedEndpoint::renders_all_turns`].
    fn renders_all_turns(&self) -> bool {
        false
    }

    /// See [`PreparedEndpoint::splices_lowered_wires`].
    fn splices_lowered_wires(&self) -> bool {
        false
    }

    /// See [`PreparedEndpoint::filters_replay_unsafe_output_items`].
    fn filters_replay_unsafe_output_items(&self) -> bool {
        false
    }
}

pub(crate) fn format_legacy_payload<E>(
    endpoint: &E,
    request: &RequestInfo,
) -> EndpointResult<BodyPlan>
where
    E: PreparedEndpointBehavior + ?Sized,
{
    let config = RawEndpointConfig::from(&request.model_endpoint.endpoint);
    endpoint.format_prepared_payload(&PreparedRequest::from(request), &config)
}

/// HTTP method for one dialect-owned readiness request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadinessMethod {
    /// Readiness is queried without a request body.
    Get,
    /// Readiness is queried with the endpoint's decoded JSON body.
    Post,
}

/// Endpoint-owned predicate applied to a completed readiness response.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReadinessSuccess {
    /// Any successful HTTP response proves the endpoint is ready.
    SuccessfulStatus,
    /// A model-listing response must contain this exact model id.
    ModelListed(String),
    /// Any response below a server error proves the inference stack is reachable.
    NonServerError,
}

/// Fully prepared dialect-owned readiness request.
#[derive(Clone, PartialEq)]
pub struct PreparedReadinessRequest {
    /// HTTP method selected by the dialect.
    pub method: ReadinessMethod,
    /// Absolute endpoint path selected by the dialect.
    pub path: String,
    /// Endpoint-owned authentication and content headers.
    pub headers: HeaderList,
    /// Optional decoded JSON request body.
    pub body: Option<Value>,
    /// Response condition required before the target is considered ready.
    pub success: ReadinessSuccess,
}

impl fmt::Debug for PreparedReadinessRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedReadinessRequest")
            .field("method", &self.method)
            .field("path", &"<redacted>")
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .field("has_body", &self.body.is_some())
            .field("success", &self.success)
            .finish()
    }
}

#[cfg(test)]
mod readiness_debug_tests {
    use super::*;

    #[test]
    fn readiness_debug_hides_path_headers_and_body() {
        let request = PreparedReadinessRequest {
            method: ReadinessMethod::Post,
            path: "https://example.test/fake-canary".into(),
            headers: HeaderList::from([("X-Tenant", "fake-canary")]),
            body: Some(serde_json::json!({"secret": "fake-canary"})),
            success: ReadinessSuccess::SuccessfulStatus,
        };
        let debug = format!("{request:?}");
        assert!(!debug.contains("fake-canary"), "{debug}");
        assert!(debug.contains("X-Tenant"), "{debug}");
        assert!(debug.contains("has_body"), "{debug}");
        assert!(debug.contains("<redacted>"), "{debug}");
    }
}

/// Fully prepared endpoint-owned gRPC readiness request.

#[derive(Clone)]
pub struct PreparedGrpcReadinessRequest {
    /// Endpoint-owned ASCII request metadata.
    pub headers: HeaderList,
    request: GrpcApplicationRequest,
    response_is_healthy: fn(&Bytes) -> EndpointResult<bool>,
}

impl PreparedGrpcReadinessRequest {
    /// Pair an endpoint-owned byte request with its byte response predicate.
    pub fn new(
        headers: HeaderList,
        request: GrpcApplicationRequest,
        response_is_healthy: fn(&Bytes) -> EndpointResult<bool>,
    ) -> Self {
        Self {
            headers,
            request,
            response_is_healthy,
        }
    }

    /// Return the exact provider-encoded readiness RPC request.
    pub const fn request(&self) -> &GrpcApplicationRequest {
        &self.request
    }

    /// Decode one unary readiness response without crossing a JSON boundary.
    pub fn response_is_healthy(&self, response: &Bytes) -> EndpointResult<bool> {
        (self.response_is_healthy)(response)
    }
}

impl PartialEq for PreparedGrpcReadinessRequest {
    fn eq(&self, other: &Self) -> bool {
        self.headers == other.headers && self.request == other.request
    }
}

impl Eq for PreparedGrpcReadinessRequest {}

impl fmt::Debug for PreparedGrpcReadinessRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedGrpcReadinessRequest")
            .field("header_count", &self.headers.len())
            .field("method", &self.request.method().path())
            .finish()
    }
}

/// Explicit readiness behavior for one prepared endpoint profile.
#[derive(Clone, Debug, PartialEq)]
pub enum ReadinessPolicy {
    /// This dialect does not define a readiness request.
    Unsupported {
        /// Actionable reason surfaced by runner validation.
        reason: &'static str,
    },
    /// Exact request to send through the ordinary transport stack.
    Request(PreparedReadinessRequest),
    /// Ordered readiness requests that must all complete for one target.
    Requests(Vec<PreparedReadinessRequest>),
    /// Binding-owned gRPC readiness RPC whose decoded `true` response is ready.
    Grpc(PreparedGrpcReadinessRequest),
}

/// Whether canonical JSON-compatible raw artifacts are projected for gRPC.
#[derive(Clone, Debug, Default, PartialEq, Copy, Eq)]
pub enum RawCapturePolicy {
    /// Do not construct request or response projections.
    #[default]
    Disabled,
    /// Construct canonical request and response projections.
    Enabled,
}

impl RawCapturePolicy {
    /// Return whether canonical raw-artifact projection is enabled.
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

impl From<bool> for RawCapturePolicy {
    fn from(enabled: bool) -> Self {
        if enabled {
            Self::Enabled
        } else {
            Self::Disabled
        }
    }
}

/// Endpoint-owned interpretation of one successfully decoded gRPC frame.
#[derive(Clone, Debug, PartialEq)]
pub enum GrpcFrameOutcome {
    /// A provisional semantic response retained until sequence commit.
    Semantic(Box<ParsedResponse>),
    /// A valid response frame carrying only control or sequence state.
    Control,
    /// A provider-defined error carried inside an otherwise valid frame.
    InBandError {
        /// Provider error text safe to surface as an endpoint failure.
        message: String,
    },
}

/// Decoded response semantics plus an optional capture-only canonical projection.
#[derive(Clone, Debug, PartialEq)]
pub struct GrpcFrameDecode {
    /// Canonical upstream response bytes, absent when raw capture is disabled.
    pub projection: Option<Bytes>,
    /// Endpoint-owned meaning of the decoded response frame.
    pub outcome: GrpcFrameOutcome,
}

/// Successful endpoint sequence finalization.
///
/// Semantic frame results remain provisional until this value is returned
/// after a successful transport end. The zero-field value deliberately
/// prevents terminal validation from manufacturing another wire frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GrpcSequenceCommit {
    /// Endpoint-owned assistant turn committed only after sequence success.
    pub assistant_turn: Option<Turn>,
}

/// Per-dispatch endpoint-owned gRPC response decoder.
///
/// Implementations may be worker-local and therefore need not be `Send`.
/// The sequence is consumed by [`Self::finish`] so terminal validation runs
/// at most once.
pub trait GrpcResponseSequence {
    /// Decode one transport-owned frame exactly once.
    fn decode(&mut self, frame: &GrpcResponseFrame) -> EndpointResult<GrpcFrameDecode>;

    /// Validate terminal endpoint state and the transport end before commit.
    fn finish(self: Box<Self>, end: GrpcTransportEnd) -> EndpointResult<GrpcSequenceCommit>;
}

/// Provider-neutral best-effort control request for an in-flight operation.
///
/// Endpoints own the RPC method, encoded request bytes, metadata, and control
/// request identity. The runtime owns the terminal conditions that trigger the
/// control and its bounded execution policy.
#[derive(Clone, Eq, PartialEq)]
pub struct GrpcOperationCleanup {
    application: GrpcApplicationRequest,
    metadata: BTreeMap<String, String>,
    request_id: String,
}

impl fmt::Debug for GrpcOperationCleanup {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GrpcOperationCleanup")
            .field("application_method", &self.application.method().path())
            .field(
                "application_message_count",
                &self.application.messages().len(),
            )
            .field("metadata_names", &self.metadata.keys().collect::<Vec<_>>())
            .field("request_id", &"<redacted>")
            .finish()
    }
}

#[cfg(test)]
mod grpc_operation_cleanup_debug_tests {
    use super::*;
    use crate::grpc_protocols::GRPC_HEALTH_CHECK_METHOD;

    #[test]
    fn cleanup_debug_hides_application_metadata_and_request_id_values() {
        let cleanup = GrpcOperationCleanup::new(
            GrpcApplicationRequest::new(
                &GRPC_HEALTH_CHECK_METHOD,
                [Bytes::from_static(b"application-secret")],
            )
            .unwrap(),
            BTreeMap::from([("authorization".to_owned(), "metadata-secret".to_owned())]),
            "cleanup-request-secret",
        );
        let debug = format!("{cleanup:?}");
        for canary in [
            "application-secret",
            "metadata-secret",
            "cleanup-request-secret",
        ] {
            assert!(!debug.contains(canary), "{canary} leaked in {debug}");
        }
        assert!(debug.contains("application_method"), "{debug}");
        assert!(debug.contains("application_message_count: 1"), "{debug}");
        assert!(debug.contains("authorization"), "{debug}");
        assert!(debug.contains("request_id: \"<redacted>\""), "{debug}");
    }
}

impl GrpcOperationCleanup {
    /// Construct one endpoint-encoded operation cleanup request.
    pub fn new(
        application: GrpcApplicationRequest,
        metadata: BTreeMap<String, String>,
        request_id: impl Into<String>,
    ) -> Self {
        Self {
            application,
            metadata,
            request_id: request_id.into(),
        }
    }

    /// Borrow the encoded control RPC.
    pub const fn application(&self) -> &GrpcApplicationRequest {
        &self.application
    }

    /// Borrow endpoint-owned control metadata.
    pub const fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Return the endpoint-owned identity for the control RPC itself.
    pub fn request_id(&self) -> &str {
        &self.request_id
    }
}

/// One atomic provider request and the decoder bound to that exact request.
pub struct PreparedGrpcOperation {
    request: GrpcApplicationRequest,
    extracted: ExtractedPayload,
    request_projection: Option<Bytes>,
    produces_tokens: bool,
    cleanup_control: Option<GrpcOperationCleanup>,
    response_sequence: Box<dyn GrpcResponseSequence>,
}

impl fmt::Debug for PreparedGrpcOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedGrpcOperation")
            .field("request", &self.request)
            .field("extracted", &self.extracted)
            .field("request_projection", &self.request_projection)
            .field(
                "cleanup_control",
                &self
                    .cleanup_control
                    .as_ref()
                    .map(|_| "<endpoint-owned control>"),
            )
            .field("response_sequence", &"<endpoint-owned decoder>")
            .finish()
    }
}

impl PreparedGrpcOperation {
    /// Pair one provider-encoded request with its request-bound response sequence.
    pub fn new(
        request: GrpcApplicationRequest,
        extracted: ExtractedPayload,
        request_projection: Option<Bytes>,
        response_sequence: Box<dyn GrpcResponseSequence>,
    ) -> Self {
        Self {
            request,
            extracted,
            request_projection,
            produces_tokens: false,
            cleanup_control: None,
            response_sequence,
        }
    }

    /// Borrow the provider-encoded application request.
    pub const fn request(&self) -> &GrpcApplicationRequest {
        &self.request
    }

    /// Borrow endpoint-derived input accounting facts.
    pub const fn extracted(&self) -> &ExtractedPayload {
        &self.extracted
    }

    /// Borrow the capture-only canonical request projection, when enabled.
    pub const fn request_projection(&self) -> Option<&Bytes> {
        self.request_projection.as_ref()
    }

    /// Borrow the optional endpoint-encoded failure cleanup control.
    pub const fn cleanup_control(&self) -> Option<&GrpcOperationCleanup> {
        self.cleanup_control.as_ref()
    }

    /// Move the optional cleanup control into the runtime dispatch path.
    pub fn take_cleanup_control(&mut self) -> Option<GrpcOperationCleanup> {
        self.cleanup_control.take()
    }

    /// Split the operation for runtime composition with the byte transport.
    #[allow(clippy::type_complexity)]
    pub fn into_parts(
        self,
    ) -> (
        GrpcApplicationRequest,
        ExtractedPayload,
        Option<Bytes>,
        Box<dyn GrpcResponseSequence>,
    ) {
        (
            self.request,
            self.extracted,
            self.request_projection,
            self.response_sequence,
        )
    }
    /// Configure whether semantic frames represent token output.
    pub fn with_produces_tokens(mut self, produces_tokens: bool) -> Self {
        self.produces_tokens = produces_tokens;
        self
    }

    /// Attach an endpoint-encoded best-effort failure cleanup control.
    pub fn with_cleanup_control(mut self, cleanup: GrpcOperationCleanup) -> Self {
        self.cleanup_control = Some(cleanup);
        self
    }

    /// Whether semantic frames represent token output.
    pub const fn produces_tokens(&self) -> bool {
        self.produces_tokens
    }
}

/// Transport-neutral hint for how a streaming dialect's response body is
/// framed. `crate::endpoints` is implemented by gRPC and WebSocket dialects
/// as well as HTTP ones, so this stays free of any wire-crate type; the
/// mapping to a concrete transport's framing type happens in `aiperf-engine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResponseFraming {
    /// Server-Sent Events, sniffed from `Content-Type` for every dialect that
    /// does not override this.
    #[default]
    Sse,
    /// One complete JSON object per newline-terminated line.
    Ndjson,
}

/// Message semantics declared by the dialect that owns their serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageProgramPolicy {
    /// Host system content folds into the first message; live call IDs are patched.
    Chat,
    /// Host system content stays in `instructions` unless an authored leading
    /// `system` input item collides with it, in which case it merges into that
    /// item; unsafe replay items are filtered.
    Responses,
    /// Host system content stays in `system`; live delta rows are unsupported.
    Messages,
}

impl MessageProgramPolicy {
    /// The dialect's independently compiled message-array field.
    pub const fn field(self) -> &'static str {
        match self {
            Self::Chat | Self::Messages => "messages",
            Self::Responses => "input",
        }
    }

    /// Whether host-system bytes belong only to the context root's message array.
    pub const fn folds_host_system(self) -> bool {
        matches!(self, Self::Chat)
    }

    /// Whether this dialect merges the host system prompt into an authored
    /// leading `system` message of `turns` instead of keeping it in its own
    /// envelope field.
    ///
    /// Only Responses does. The decision is request-level: a program compiler
    /// that formats one turn at a time must ask this of the accumulated
    /// history's root, because that is the item the prompt would merge into.
    pub fn merges_host_system_into_leading_item(self, turns: &[Turn]) -> bool {
        matches!(self, Self::Responses)
            && crate::endpoints::openai::responses_first_message_is_system(turns)
    }

    /// Whether the dialect moves leading `system`-role messages out of its
    /// message array into its own system field, so a reusable envelope cannot
    /// hold a prompt that opens with one as compiled.
    pub const fn hoists_leading_system_messages(self) -> bool {
        matches!(self, Self::Messages)
    }

    /// Whether authored live rows can be compiled for this dialect.
    pub const fn supports_live_rows(self) -> bool {
        !matches!(self, Self::Messages)
    }

    /// Whether captured call IDs patch live result message wires.
    pub const fn patches_live_results(self) -> bool {
        matches!(self, Self::Chat)
    }
}

/// Closed typed-input selection owned by the formatter, not modality capabilities.
/// Only explicit consumers receive a held, source-proven current-message projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphInputConsumption {
    /// The first current audio reference and its first content.
    FirstAudio,
    /// The first current image reference and first current authored text.
    FirstImageAndText,
    /// Every current image, with order and duplicates preserved; ignores text.
    AllImages,
    /// Every current image paired with current text fragments when images exist.
    /// Without current images, retain the ordinary logical-text formatter path.
    AllImagesCurrentTexts,
    /// Every current image, independently of the complete logical prompt text.
    AllImagesLogicalText,
}

impl GraphInputConsumption {
    /// Whether this consumer requires source-proven current input. Additive
    /// image consumers retain ordinary formatting on unknown/streaming sources.
    pub const fn requires_current_input(self) -> bool {
        matches!(
            self,
            Self::FirstAudio | Self::FirstImageAndText | Self::AllImages
        )
    }
}

/// Cold evidence from the actual compiled reserved message wires.
///
/// This describes encoded retained input only; codec decoding belongs to the
/// dataset owner. Responses history is conservatively unknown: only one
/// ordinary user input can establish cold single-clip eligibility before live
/// continuation rewriting. Ordinary tokenization never constructs this observation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RetainedInputAudio {
    /// This body/policy does not establish complete retained-audio coverage.
    Unknown,
    /// Complete coverage found no retained audio.
    Absent,
    /// Exactly one retained encoded clip, before any codec decoding.
    Single(String),
    /// More than one retained clip; no aggregation convention is asserted.
    Multiple,
}

/// One assembled message as the media walk consumes it.
///
/// A rendered message already holds the `Value` its wire encodes, so the media
/// answer is derived from that value instead of decoding the serialized bytes
/// again. A load-time lowered wire has no `Value` in hand and is carried as
/// bytes, decoded only where the media answer is required.
#[derive(Debug, Clone)]
pub enum ProgramItem {
    /// The item value the wire was serialized from.
    Value(Value),
    /// A lowered wire that still has to be decoded.
    Wire(Bytes),
}

impl ProgramItem {
    /// The item value, decoding a lowered wire.
    fn into_value(self) -> Result<Value, serde_json::Error> {
        match self {
            Self::Value(value) => Ok(value),
            Self::Wire(wire) => serde_json::from_slice(&wire),
        }
    }
}

/// The values [`PreparedEndpoint::compile_body_program`] takes from a
/// dialect's complete body plan.
///
/// Compilation keeps the envelope it already built and needs only the compiled
/// message array and the current-turn extent from
/// [`format_payload`](PreparedEndpoint::format_payload). A dialect that can
/// produce those directly answers [`PreparedEndpointBehavior::format_program_wires`]
/// with this, so compilation does not build its envelope a second time.
#[derive(Debug, Clone)]
pub struct ProgramWires {
    /// Endpoint-serialized messages, including host-context placement.
    pub wires: SmallVec<[Bytes; 1]>,
    /// The item values `wires` encode, in the same order.
    ///
    /// The media answer walks the compiled array, and the formatter already
    /// holds these values; decoding the wires again would rebuild the same
    /// trees for two numbers.
    pub items: Vec<ProgramItem>,
    /// How many trailing items belong to the authored current turn, plus the
    /// merge details a continuation rewrite must undo.
    pub current_turn_boundary: Option<CurrentTurnBoundary>,
}

/// Endpoint-owned compilation of one fully resolved request at preparation time.
///
/// This is not a context-mode policy: dataset lowering selects history and live
/// reply splices. The endpoint supplies its exact serialization and prompt slot.
#[derive(Debug)]
pub enum PreparedBodyCompilation {
    /// Dispatch metadata or runtime content still determines the body. Preserve
    /// the complete request view and invoke the prepared formatter at dispatch.
    Dispatch,
    /// A complete envelope without an independently compiled message array.
    /// Keep its representation for transports that consume structured fields.
    Envelope {
        /// Exact endpoint envelope, unchanged by retained accounting metadata.
        body: BodyPlan,
        /// Endpoint-owned evidence captured before modality is flattened.
        images: Option<u32>,
    },
    /// Exact message wires and their reusable dialect envelope.
    Messages {
        /// Envelope with exactly one reserved message-array field.
        envelope: BodyPlan,
        /// Ordinal of the reserved field in the envelope's ordered fields.
        field: usize,
        /// Endpoint-serialized messages, including host-context placement.
        wires: SmallVec<[Bytes; 1]>,
        /// Per-request values required by the reusable envelope.
        bindings: RequestBindings,
        /// Exact image evidence extracted from the formatter's original body.
        images: Option<u32>,
        /// Cold audio coverage derived from these exact retained reserved wires.
        audio: RetainedInputAudio,
        /// How many trailing items of these wires belong to the authored
        /// current turn, plus the merge details a continuation rewrite must
        /// undo. Read off the formatter's original body plan, which is
        /// otherwise dropped here.
        current_turn_boundary: Option<CurrentTurnBoundary>,
    },
}

impl PreparedBodyCompilation {
    /// Establish exact image evidence from the compiled body at preparation.
    /// Unknown or store-dependent bodies remain unknown; dispatch never parses
    /// a compiled prompt merely to rediscover this count.
    pub fn image_count(&self, endpoint: &dyn PreparedEndpoint) -> Option<u32> {
        let body = match self {
            Self::Dispatch => return None,
            Self::Envelope {
                images: Some(images),
                ..
            } => return Some(*images),
            Self::Envelope { body, images: None } => body.materialize_standalone().ok()?,
            Self::Messages { images, .. } => return *images,
        };
        let value = serde_json::from_slice(&body).ok()?;
        let extracted = endpoint.extract_payload_inputs(&value);
        extracted.owns_image_count.then_some(extracted.image_count)
    }
}

/// Cold opt-in compilation of one typed current-media graph input.
///
/// The formatter returns the FINAL body after every extras merge together with
/// its own retained-audio evidence selected from that same body — never a
/// source-side inference. The runtime owns any codec measurement of the
/// returned wire; implementations only build the body and report which exact
/// encoded clip it carries. This is not a message-program compiler: dispatch
/// metadata and phase stay bound by the caller's receipt identity.
#[derive(Debug)]
pub struct PreparedCurrentInputBody {
    /// Exact body the same effective request materializes at dispatch.
    pub body: BodyPlan,
    /// Formatter-selected retained audio carried by `body`.
    pub audio: RetainedInputAudio,
}

/// Worker-local endpoint binding prepared from one factory and effective config.
pub trait PreparedEndpoint: fmt::Debug + Send + Sync {
    /// Canonical descriptor selected for this binding.
    fn descriptor(&self) -> &'static EndpointDescriptor {
        self.config().descriptor()
    }

    /// Validated immutable effective configuration.
    fn config(&self) -> &EffectiveEndpointConfig;

    /// Build a request-body plan the shared materializer splices into wire bytes.
    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan>;

    /// Exact typed-input image evidence after successful request formatting.
    /// `Some(0)` means known no images; `None` means unknown or invalidated input
    /// coverage and must not be replaced by an authored-count guess.
    fn prepared_image_count(&self, _request: &PreparedRequest<'_>) -> Option<u32> {
        None
    }

    /// Actual top-level generation field authorized by this prepared dialect.
    /// Unknown or nested contracts retain missing-slot rejection.
    fn output_token_field(&self) -> Option<&'static str> {
        None
    }

    /// Generation cap bound into the output slot when a turn authors none.
    fn default_output_token_limit(&self) -> Option<u32> {
        None
    }

    /// Message-program semantics explicitly owned by this prepared dialect.
    /// Unknown endpoint implementations do not opt into message compilation.
    fn message_program_policy(&self) -> Option<MessageProgramPolicy> {
        None
    }

    /// Current authored input consumed by this actual prepared binding.
    fn graph_input_consumption(&self) -> Option<GraphInputConsumption> {
        None
    }

    /// Cold opt-in current-input compilation; see
    /// [`PreparedEndpointBehavior::compile_current_input_body`]. Bindings that
    /// do not opt in return `None` and keep ordinary dispatch formatting.
    fn compile_current_input_body(
        &self,
        _request: &PreparedRequest<'_>,
    ) -> EndpointResult<Option<PreparedCurrentInputBody>> {
        Ok(None)
    }

    /// Whether graph formatting reads the complete logical prompt as plain text.
    /// This is independent of current-only media selection and defaults to false.
    fn needs_graph_logical_text(&self) -> bool {
        false
    }

    /// Compile a reusable envelope with one reserved message-array field.
    /// Dialects with another input shape return `None`.
    fn format_program_envelope(
        &self,
        _request: &PreparedRequest<'_>,
    ) -> EndpointResult<Option<BodyPlan>> {
        Ok(None)
    }

    /// Compile only the message-array elements and current-turn extent.
    ///
    /// See [`PreparedEndpointBehavior::format_program_wires`]. `None` keeps
    /// [`compile_body_program`](Self::compile_body_program) on the whole-body
    /// path.
    fn format_program_wires(
        &self,
        _request: &PreparedRequest<'_>,
    ) -> EndpointResult<Option<ProgramWires>> {
        Ok(None)
    }

    /// Compile actual endpoint bytes without selecting behavior by descriptor ID.
    ///
    /// Call with the resolved history, host context, phase, and inherited turn
    /// metadata. A dispatch-dependent endpoint is not formatted or evaluated
    /// here. Errors remain endpoint errors; a caller preserving deferred
    /// validation may retain its ordinary dispatch path when compilation fails.
    /// Token-array programs have their own compiler and are not message arrays.
    fn compile_body_program(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<PreparedBodyCompilation> {
        if !self.precomputable_body() {
            return Ok(PreparedBodyCompilation::Dispatch);
        }
        let Some(envelope) = self.format_program_envelope(request)? else {
            let body = self.format_payload(request)?;
            return Ok(PreparedBodyCompilation::Envelope {
                body,
                images: self.prepared_image_count(request),
            });
        };
        // A reserved field alone does not establish the history, host-context,
        // or live-result semantics required to compile independent messages.
        if self.message_program_policy().is_none() {
            return Ok(PreparedBodyCompilation::Dispatch);
        }
        let (field, wires, images, audio, current_turn_boundary) = {
            let BodyPlan::Fields(fields) = &envelope else {
                return Err(EndpointError::InvalidRequest(
                    "compiled message envelope must have ordered fields".into(),
                ));
            };
            let mut reserved = fields
                .fields()
                .iter()
                .enumerate()
                .filter(|(_, (_, value))| matches!(value, FieldValue::Reserved));
            let Some((field, (name, _))) = reserved.next() else {
                return Err(EndpointError::InvalidRequest(
                    "compiled message envelope must reserve exactly one prompt field".into(),
                ));
            };
            if reserved.next().is_some() {
                return Err(EndpointError::InvalidRequest(
                    "compiled message envelope must reserve exactly one prompt field".into(),
                ));
            }
            let policy = self.message_program_policy();
            // The extractor walks both item-array names, so a body that carries
            // the other one — an authored extra-body override can — still needs
            // whole-body evidence.
            let other_items = if name.as_ref() == "messages" {
                "input"
            } else {
                "messages"
            };
            let carries_other_items = fields
                .fields()
                .iter()
                .any(|(field, _)| field.as_ref() == other_items);
            // Media evidence is the only reason this path materializes and
            // re-parses the whole body. A request whose turns cannot contribute
            // image, audio or video parts answers both questions from the typed
            // turns: the compiled array carries no image part, and no retained
            // audio. Anything opaque enough to smuggle media into the array
            // keeps the full path.
            let media_free = crate::endpoints::extraction::media_free_turns(request.turns());
            if !media_free && carries_other_items {
                #[cfg(test)]
                MEDIA_EVIDENCE_RUNS.with(|runs| runs.set(runs.get() + 1));
                let mut formatted = self.format_payload(request)?;
                let current_turn_boundary = formatted.current_turn_boundary().cloned();
                let images = formatted.materialize_standalone().ok().and_then(|wire| {
                    let value = serde_json::from_slice(&wire).ok()?;
                    let extracted = self.extract_payload_inputs(&value);
                    extracted.owns_image_count.then_some(extracted.image_count)
                });
                let wires = formatted
                    .take_wire_array(name.as_ref())
                    .map_err(|error| EndpointError::InvalidRequest(error.to_string()))?;
                let audio = policy.map_or(RetainedInputAudio::Unknown, |policy| {
                    crate::endpoints::extraction::retained_input_audio(&wires, policy)
                });
                (field, wires, images, audio, current_turn_boundary)
            } else {
                // The compiled array's elements are the body's item array, so one
                // parse per element answers both media questions. Materializing
                // the body, parsing it back, walking it with the full input
                // extraction, and then parsing every wire again decoded the same
                // messages four times for two numbers.
                //
                // The envelope this call already holds is the one the dialect
                // would rebuild inside `format_payload`. A dialect that compiles
                // its wires directly keeps that second envelope build — and the
                // whole body plan it exists to fill — off this path.
                let (wires, items, current_turn_boundary) = match self
                    .format_program_wires(request)?
                {
                    Some(direct) => (
                        direct.wires,
                        Some(direct.items),
                        direct.current_turn_boundary,
                    ),
                    None => {
                        let mut formatted = self.format_payload(request)?;
                        let boundary = formatted.current_turn_boundary().cloned();
                        let wires = formatted
                            .take_wire_array(name.as_ref())
                            .map_err(|error| EndpointError::InvalidRequest(error.to_string()))?;
                        (wires, None, boundary)
                    }
                };
                let (images, audio) = if media_free {
                    // An empty array is not an item array the extractor owns, so
                    // the image answer stays unknown exactly as the parsed body
                    // would.
                    let images = (!wires.is_empty()).then_some(0);
                    let audio = match policy {
                        // This dialect never answers retained audio from its wires.
                        Some(MessageProgramPolicy::Messages) | None => RetainedInputAudio::Unknown,
                        Some(MessageProgramPolicy::Chat | MessageProgramPolicy::Responses) => {
                            RetainedInputAudio::Absent
                        }
                    };
                    (images, audio)
                } else {
                    #[cfg(test)]
                    MEDIA_EVIDENCE_RUNS.with(|runs| runs.set(runs.get() + 1));
                    // Measurement only: the dataset snapshot pass publishes this
                    // interval as `rb_snap_body_media_parse`. Collection is off
                    // unless that pass enables it.
                    let media_start = crate::endpoints::body_timing::mark();
                    // A dialect that compiled its wires directly also handed
                    // over the values those wires encode, so the media answer
                    // is derived from them instead of decoding the serialized
                    // bytes a second time. The whole-body path has no such
                    // values and still decodes its wires.
                    let items = match items {
                        Some(items) => items
                            .into_iter()
                            .map(ProgramItem::into_value)
                            .collect::<Result<Vec<_>, _>>(),
                        None => wires
                            .iter()
                            .map(|wire| serde_json::from_slice::<Value>(wire))
                            .collect::<Result<Vec<_>, _>>(),
                    };
                    crate::endpoints::body_timing::record_since(media_start);
                    match items {
                        Ok(items) => crate::endpoints::extraction::message_array_media(
                            &items,
                            name.as_ref(),
                            policy,
                        ),
                        // An item the extractor could not read leaves both answers
                        // unknown, exactly as an unparsable body would.
                        Err(_) => (None, RetainedInputAudio::Unknown),
                    }
                };
                (field, wires, images, audio, current_turn_boundary)
            }
        };
        Ok(PreparedBodyCompilation::Messages {
            envelope,
            field,
            wires,
            bindings: RequestBindings {
                output_token_limit: request.turns().last().and_then(|turn| turn.max_tokens),
            },
            images,
            audio,
            current_turn_boundary,
        })
    }

    /// Whether this prepared endpoint owns a byte-native gRPC operation.
    ///
    /// Graph preparation uses this capability to reject a gRPC transport/profile
    /// pair before any graph node is materialized. The default is fail-closed so
    /// adding a new endpoint cannot accidentally make it gRPC-dispatchable.
    fn supports_grpc_operation(&self) -> bool {
        false
    }

    /// Whether this operation supports the requested response mode.
    ///
    /// This is meaningful only when [`Self::supports_grpc_operation`] is true.
    /// It lets a graph worker omit an endpoint variant that the endpoint cannot
    /// prepare (for example, a streaming-only RPC) while retaining both modes
    /// for endpoint families that define unary and streaming operations.
    fn supports_grpc_streaming(&self, _streaming: bool) -> bool {
        false
    }

    /// Lower one request into a provider-encoded gRPC request and bound decoder.
    fn prepare_grpc_operation(
        &self,
        _request: &PreparedRequest<'_>,
        _body: &BodyPlan,
        _store: &dyn SegmentStore,
        _overrides: &Overrides,
        _request_id: uuid::Uuid,
        _capture: RawCapturePolicy,
    ) -> EndpointResult<PreparedGrpcOperation> {
        Err(EndpointError::InvalidConfig(format!(
            "endpoint {:?} does not support the gRPC transport",
            self.descriptor().id
        )))
    }

    /// Lower one request into complete WebSocket application messages while the
    /// segment store is still available.
    fn prepare_ws_operation(
        &self,
        _request: &PreparedRequest<'_>,
        _body: &BodyPlan,
        _store: &dyn SegmentStore,
        _overrides: &Overrides,
    ) -> EndpointResult<PreparedWsOperation> {
        Err(EndpointError::InvalidConfig(format!(
            "endpoint {:?} does not support the websocket transport",
            self.descriptor().id
        )))
    }

    /// Return the registered WebSocket protocol contract for this binding.
    fn websocket_capabilities(&self) -> Option<WebSocketCapabilities> {
        None
    }

    /// Whether the body is the concatenation of every turn handed to the
    /// formatter, rather than a selection from them.
    ///
    /// A dialect that renders `request.turns()` in full lets lowering compose
    /// per-turn properties. A dialect that instead formats one chosen turn
    /// — KServe V2 formats `turns().first()` — does not, and a sum over its turns
    /// describes a body it never sends. Defaults to `false`, so a dialect that
    /// does not opt in is treated as selecting.
    fn renders_all_turns(&self) -> bool {
        false
    }

    /// Whether static bind-time inputs fully determine the body, allowing the
    /// [`BodyPlan`] to be cached.
    ///
    /// Dialects using dispatch identity or raw payloads return `false`; token-ID
    /// dialects with pre-serialized wire may return `true`. This runtime property
    /// is absent from the capability wire.
    fn precomputable_body(&self) -> bool {
        true
    }

    /// Whether this dialect renders its message array by splicing each turn's
    /// pre-lowered wire bytes, rather than reading the turn's composed media.
    ///
    /// True exactly for the dialects
    /// [`ShapeLowerer`](crate::endpoints::ShapeLowerer) can compile into prompt programs.
    /// Answering `true` lets dispatch skip resolving
    /// composed content the formatter would discard; answering `false` resolves
    /// it, which is always correct and merely slower. Defaults to `false`, so a
    /// new dialect is correct before it is fast.
    ///
    /// This is *not* [`Self::renders_all_turns`]: rendering all turns alone
    /// does not establish that their pre-lowered wires can be spliced.
    fn splices_lowered_wires(&self) -> bool {
        false
    }

    /// Whether this dialect's raw-message renderer filters replay-unsafe
    /// output items (reasoning/provider-tool items that cannot be replayed
    /// without provider state) out of recorded wires. When true, the raw
    /// graph fallback drops those items BEFORE lowering the retained wires
    /// verbatim; the classification itself stays owned by the dialect (e.g.
    /// [`crate::endpoints::openai::is_replay_unsafe_output_item`]). Default false: the
    /// dialect renders retained items as-is.
    fn filters_replay_unsafe_output_items(&self) -> bool {
        false
    }

    /// Borrow endpoint-owned request headers prepared once per worker/profile.
    fn headers(&self) -> &HeaderList;

    /// Build an exact endpoint-owned readiness policy for one model.
    fn readiness_policy(&self, model: &str) -> EndpointResult<ReadinessPolicy>;

    /// Parse one decoded server response using prepared configuration.
    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>>;

    /// Parse a complete response sequence. The default delegates one frame at
    /// a time; stateful streaming dialects override this to reduce cumulative
    /// frames to unseen suffixes before shared metrics observe them.
    fn parse_stream_response_sequence(
        &self,
        record: &RequestRecord,
    ) -> EndpointResult<Vec<Option<ParsedResponse>>> {
        record
            .responses
            .iter()
            .map(|response| self.parse_response(response))
            .collect()
    }

    /// Validate terminal framing across the complete retained stream before any
    /// response is reduced or captured. Dialects without an explicit terminal
    /// frame retain the permissive default.
    fn validate_stream_responses(&self, _record: &RequestRecord) -> EndpointResult<()> {
        Ok(())
    }

    /// Whether a valid terminal frame can complete a response with no content.
    fn requires_terminal_response(&self) -> bool {
        false
    }

    /// Whether integral endpoint-reported completion usage is authoritative for
    /// the output count, ahead of reconstructed-text tokenization.
    fn prefers_server_completion_tokens(&self) -> bool {
        false
    }

    /// Shape used for exact token IDs in a streaming response.
    fn stream_output_mode(&self) -> crate::endpoints::StreamOutputMode {
        crate::endpoints::StreamOutputMode::Incremental
    }

    /// How this dialect's streaming response body is framed on the wire.
    /// Every dialect except the Ollama NDJSON pair uses the default.
    fn response_framing(&self) -> ResponseFraming {
        ResponseFraming::Sse
    }

    /// Extract tokenizable input and media counts from a built body.
    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload;

    /// Content-part type names this dialect's payload extraction recognizes.
    ///
    /// Message-program compilation answers its image question from the compiled
    /// message array instead of a re-parsed body, and it must use the same part
    /// vocabulary the dialect's own extraction uses — the two must agree or the
    /// compiled image count would differ from the one the same body reports.
    /// The default therefore derives the vocabulary from
    /// [`Self::message_program_policy`] rather than hardcoding Chat, so a
    /// dialect that opts into Responses semantics cannot silently keep counting
    /// `input_image` parts as unknown.
    fn part_types(&self) -> PartTypes {
        PartTypes::for_policy(
            self.message_program_policy()
                .unwrap_or(MessageProgramPolicy::Chat),
        )
    }

    /// Parse every response in a request record.
    ///
    /// The default parses each response with [`Self::parse_response`], dropping
    /// `None` results and propagating the first error. Endpoints whose extraction
    /// differs (e.g. eventstream reframing or simulation) override this.
    fn extract_response_data(&self, record: &RequestRecord) -> EndpointResult<Vec<ParsedResponse>> {
        let mut parsed = Vec::new();
        for response in &record.responses {
            if let Some(response) = self.parse_response(response)? {
                parsed.push(response);
            }
        }
        Ok(parsed)
    }

    /// Build an assistant turn for context replay.
    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>>;

    /// Whether successful responses should be reconstructed for later turns.
    fn captures_assistant_turn(&self) -> bool;
}

// Prepared binding wrapper for an explicitly authored readiness request.
struct ReadinessOverrideEndpoint {
    inner: Box<dyn PreparedEndpoint>,
    path: String,
}

impl fmt::Debug for ReadinessOverrideEndpoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ReadinessOverrideEndpoint")
            .field("path", &"<redacted>")
            .finish()
    }
}

impl PreparedEndpoint for ReadinessOverrideEndpoint {
    fn descriptor(&self) -> &'static EndpointDescriptor {
        self.inner.descriptor()
    }

    fn config(&self) -> &EffectiveEndpointConfig {
        self.inner.config()
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        self.inner.format_payload(request)
    }

    fn prepared_image_count(&self, request: &PreparedRequest<'_>) -> Option<u32> {
        self.inner.prepared_image_count(request)
    }

    fn format_program_envelope(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<Option<BodyPlan>> {
        self.inner.format_program_envelope(request)
    }

    fn output_token_field(&self) -> Option<&'static str> {
        self.inner.output_token_field()
    }

    fn default_output_token_limit(&self) -> Option<u32> {
        self.inner.default_output_token_limit()
    }

    fn message_program_policy(&self) -> Option<MessageProgramPolicy> {
        self.inner.message_program_policy()
    }

    fn graph_input_consumption(&self) -> Option<GraphInputConsumption> {
        self.inner.graph_input_consumption()
    }

    fn compile_current_input_body(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<Option<PreparedCurrentInputBody>> {
        self.inner.compile_current_input_body(request)
    }

    fn needs_graph_logical_text(&self) -> bool {
        self.inner.needs_graph_logical_text()
    }

    fn compile_body_program(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<PreparedBodyCompilation> {
        self.inner.compile_body_program(request)
    }

    fn supports_grpc_operation(&self) -> bool {
        self.inner.supports_grpc_operation()
    }

    fn supports_grpc_streaming(&self, streaming: bool) -> bool {
        self.inner.supports_grpc_streaming(streaming)
    }

    fn prepare_grpc_operation(
        &self,
        request: &PreparedRequest<'_>,
        body: &BodyPlan,
        store: &dyn SegmentStore,
        overrides: &Overrides,
        request_id: uuid::Uuid,
        capture: RawCapturePolicy,
    ) -> EndpointResult<PreparedGrpcOperation> {
        self.inner
            .prepare_grpc_operation(request, body, store, overrides, request_id, capture)
    }

    fn prepare_ws_operation(
        &self,
        request: &PreparedRequest<'_>,
        body: &BodyPlan,
        store: &dyn SegmentStore,
        overrides: &Overrides,
    ) -> EndpointResult<PreparedWsOperation> {
        self.inner
            .prepare_ws_operation(request, body, store, overrides)
    }

    fn websocket_capabilities(&self) -> Option<WebSocketCapabilities> {
        self.inner.websocket_capabilities()
    }

    fn renders_all_turns(&self) -> bool {
        self.inner.renders_all_turns()
    }

    fn precomputable_body(&self) -> bool {
        self.inner.precomputable_body()
    }

    fn splices_lowered_wires(&self) -> bool {
        self.inner.splices_lowered_wires()
    }

    fn filters_replay_unsafe_output_items(&self) -> bool {
        self.inner.filters_replay_unsafe_output_items()
    }

    fn headers(&self) -> &HeaderList {
        self.inner.headers()
    }

    fn readiness_policy(&self, _model: &str) -> EndpointResult<ReadinessPolicy> {
        Ok(ReadinessPolicy::Request(PreparedReadinessRequest {
            method: ReadinessMethod::Get,
            path: self.path.clone(),
            headers: self.inner.headers().clone(),
            body: None,
            success: ReadinessSuccess::SuccessfulStatus,
        }))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        self.inner.parse_response(response)
    }

    fn parse_stream_response_sequence(
        &self,
        record: &RequestRecord,
    ) -> EndpointResult<Vec<Option<ParsedResponse>>> {
        self.inner.parse_stream_response_sequence(record)
    }

    fn validate_stream_responses(&self, record: &RequestRecord) -> EndpointResult<()> {
        self.inner.validate_stream_responses(record)
    }

    fn requires_terminal_response(&self) -> bool {
        self.inner.requires_terminal_response()
    }

    fn prefers_server_completion_tokens(&self) -> bool {
        self.inner.prefers_server_completion_tokens()
    }

    fn stream_output_mode(&self) -> crate::endpoints::StreamOutputMode {
        self.inner.stream_output_mode()
    }

    fn response_framing(&self) -> ResponseFraming {
        self.inner.response_framing()
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        self.inner.extract_payload_inputs(body)
    }

    fn part_types(&self) -> PartTypes {
        self.inner.part_types()
    }

    fn extract_response_data(&self, record: &RequestRecord) -> EndpointResult<Vec<ParsedResponse>> {
        self.inner.extract_response_data(record)
    }

    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        self.inner.build_assistant_turn(record)
    }

    fn captures_assistant_turn(&self) -> bool {
        self.inner.captures_assistant_turn()
    }
}

/// Whether a plan can compile independent prompt messages. An output-token
/// reservation is not a prompt reservation and must keep authored replacements
/// on the whole-body path.
pub(crate) fn has_message_prompt_reservation(plan: &BodyPlan) -> bool {
    plan.has_reserved_field("messages") || plan.has_reserved_field("input")
}

/// Factory wrapper for an existing immutable [`Endpoint`] implementation.
#[derive(Debug, Clone)]
pub struct StatelessEndpointFactory<E> {
    endpoint: Arc<E>,
    config_type: EndpointType,
}

impl<E> StatelessEndpointFactory<E> {
    /// Wrap one immutable decoded-JSON endpoint adapter.
    pub fn new(endpoint: E, config_type: EndpointType) -> Self {
        Self {
            endpoint: Arc::new(endpoint),
            config_type,
        }
    }
}

impl<E> EndpointFactory for StatelessEndpointFactory<E>
where
    E: PreparedEndpointBehavior + 'static,
{
    fn descriptor(&self) -> &'static EndpointDescriptor {
        self.endpoint.descriptor()
    }

    fn websocket_capabilities(&self) -> Option<WebSocketCapabilities> {
        self.endpoint.websocket_capabilities()
    }

    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        let legacy_config = EndpointConfig::from_raw(self.config_type, config.to_raw());
        let headers = self.endpoint.format_headers(&legacy_config)?;
        Ok(Box::new(StatelessPreparedEndpoint {
            endpoint: self.endpoint.clone(),
            config,
            legacy_config,
            headers,
        }))
    }

    fn legacy_endpoint(&self) -> Option<Arc<dyn Endpoint>> {
        Some(self.endpoint.clone())
    }
}

#[derive(Debug)]
struct StatelessPreparedEndpoint<E> {
    endpoint: Arc<E>,
    config: EffectiveEndpointConfig,
    legacy_config: EndpointConfig,
    headers: HeaderList,
}

impl<E> PreparedEndpoint for StatelessPreparedEndpoint<E>
where
    E: PreparedEndpointBehavior + 'static,
{
    fn descriptor(&self) -> &'static EndpointDescriptor {
        self.endpoint.descriptor()
    }

    fn config(&self) -> &EffectiveEndpointConfig {
        &self.config
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        self.endpoint
            .format_prepared_payload(request, self.config.as_raw())
    }

    fn prepared_image_count(&self, request: &PreparedRequest<'_>) -> Option<u32> {
        self.endpoint
            .prepared_image_count(request, self.config.as_raw())
    }

    fn output_token_field(&self) -> Option<&'static str> {
        self.endpoint.output_token_field(self.config.as_raw())
    }

    fn default_output_token_limit(&self) -> Option<u32> {
        self.endpoint.default_output_token_limit()
    }

    fn message_program_policy(&self) -> Option<MessageProgramPolicy> {
        self.endpoint.message_program_policy()
    }

    fn graph_input_consumption(&self) -> Option<GraphInputConsumption> {
        self.endpoint.graph_input_consumption()
    }

    fn compile_current_input_body(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<Option<PreparedCurrentInputBody>> {
        self.endpoint
            .compile_current_input_body(request, self.config.as_raw())
    }

    fn needs_graph_logical_text(&self) -> bool {
        self.endpoint.needs_graph_logical_text()
    }

    fn format_program_envelope(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<Option<BodyPlan>> {
        let envelope = self
            .endpoint
            .format_program_envelope(request, self.config.as_raw())?;
        // Only a prompt reservation can compile independent messages. An
        // authored message replacement leaves a literal prompt field, while an
        // output-token reservation may remain; that reservation is not a reason
        // to select the message-program path.
        Ok(envelope.filter(has_message_prompt_reservation))
    }

    fn format_program_wires(
        &self,
        request: &PreparedRequest<'_>,
    ) -> EndpointResult<Option<ProgramWires>> {
        self.endpoint
            .format_program_wires(request, self.config.as_raw())
    }

    fn prepare_ws_operation(
        &self,
        request: &PreparedRequest<'_>,
        body: &BodyPlan,
        store: &dyn SegmentStore,
        overrides: &Overrides,
    ) -> EndpointResult<PreparedWsOperation> {
        self.endpoint
            .prepare_ws_operation(request, self.config.as_raw(), body, store, overrides)
    }

    fn websocket_capabilities(&self) -> Option<WebSocketCapabilities> {
        self.endpoint.websocket_capabilities()
    }

    fn renders_all_turns(&self) -> bool {
        self.endpoint.renders_all_turns()
    }

    fn splices_lowered_wires(&self) -> bool {
        self.endpoint.splices_lowered_wires()
    }

    fn filters_replay_unsafe_output_items(&self) -> bool {
        self.endpoint.filters_replay_unsafe_output_items()
    }

    fn headers(&self) -> &HeaderList {
        &self.headers
    }

    fn readiness_policy(&self, model: &str) -> EndpointResult<ReadinessPolicy> {
        self.endpoint.readiness_policy(&self.legacy_config, model)
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        self.endpoint
            .parse_response_with_config(response, &self.legacy_config)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        self.endpoint.extract_payload_inputs(body)
    }

    fn part_types(&self) -> PartTypes {
        self.endpoint.part_types()
    }

    fn extract_response_data(&self, record: &RequestRecord) -> EndpointResult<Vec<ParsedResponse>> {
        self.endpoint
            .extract_response_data_with_config(record, &self.legacy_config)
    }

    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        self.endpoint.build_assistant_turn(record)
    }

    fn captures_assistant_turn(&self) -> bool {
        self.endpoint.captures_assistant_turn()
    }
}

/// Mutable startup-only endpoint registry.
#[derive(Clone, Default)]
pub struct EndpointRegistryBuilder {
    entries: BTreeMap<EndpointId, Arc<dyn EndpointFactory>>,
    owners: BTreeMap<EndpointId, EndpointId>,
    v1_descriptors: BTreeMap<EndpointType, &'static EndpointDescriptor>,
    v1_origins: BTreeMap<EndpointType, crate::endpoints::DeclarationOrigin>,
}

impl fmt::Debug for EndpointRegistryBuilder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EndpointRegistryBuilder")
            .field("canonical_ids", &self.entries.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl EndpointRegistryBuilder {
    /// Construct an empty startup builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct the stock built-in endpoint catalog.
    pub fn with_builtins() -> Result<Self, EndpointRegistryError> {
        let mut builder = Self::new();
        builder.register_builtins()?;
        Ok(builder)
    }

    /// Register the stock endpoint dialects into an existing builder.
    pub fn register_builtins(&mut self) -> Result<(), EndpointRegistryError> {
        crate::endpoints::BuiltinEndpoints::apply(self, &crate::endpoints::EndpointFactoryBindings)
    }

    /// Validate and transactionally apply linked endpoint declarations.
    pub fn apply_declarations(
        &mut self,
        registrations: &[&crate::endpoints::EndpointRegistration],
        bindings: &crate::endpoints::EndpointFactoryBindings,
    ) -> Result<(), EndpointRegistryError> {
        let mut registrations = registrations.to_vec();
        registrations.sort_by(|left, right| {
            left.descriptor
                .id
                .cmp(right.descriptor.id)
                .then_with(|| left.origin.cmp(&right.origin))
        });

        let mut owners = BTreeMap::new();
        let mut v1_owners = BTreeMap::new();
        for registration in &registrations {
            let canonical = EndpointId::new(registration.descriptor.id)?;
            let aliases = registration
                .descriptor
                .aliases
                .iter()
                .map(EndpointId::new)
                .collect::<Result<Vec<_>, _>>()?;
            for name in std::iter::once(&canonical).chain(aliases.iter()) {
                if let Some(existing) = owners.insert(name.clone(), canonical.clone()) {
                    return Err(EndpointRegistryError::DuplicateName {
                        name: name.clone(),
                        existing,
                        incoming: canonical.clone(),
                    });
                }
            }
            if let Some(endpoint_type) = registration.v1_type {
                if let Some((existing, existing_origin)) =
                    v1_owners.insert(endpoint_type, (canonical.clone(), registration.origin))
                {
                    return Err(EndpointRegistryError::DuplicateProtocolV1Type {
                        endpoint_type,
                        existing,
                        existing_origin,
                        incoming: canonical,
                        incoming_origin: registration.origin,
                    });
                }
                if let (Some(existing), Some(existing_origin)) = (
                    self.v1_descriptors.get(&endpoint_type),
                    self.v1_origins.get(&endpoint_type),
                ) {
                    return Err(EndpointRegistryError::DuplicateProtocolV1Type {
                        endpoint_type,
                        existing: EndpointId::new(existing.id)?,
                        existing_origin: *existing_origin,
                        incoming: canonical,
                        incoming_origin: registration.origin,
                    });
                }
            }
        }

        let mut staged = self.clone();
        for registration in registrations {
            (registration.register)(&mut staged, bindings)?;
            if let Some(endpoint_type) = registration.v1_type {
                staged.register_protocol_v1_type(
                    endpoint_type,
                    registration.descriptor,
                    registration.origin,
                )?;
            }
        }
        *self = staged;
        Ok(())
    }

    /// Register an immutable protocol-v1 endpoint through the stateless factory.
    ///
    /// The descriptor's canonical ID must name the closed protocol-v1 type. Use
    /// [`Self::register_endpoint_with_type`] when the adapter's configuration
    /// shape is intentionally different from its descriptor identity.
    pub fn register_endpoint<E>(&mut self, endpoint: E) -> Result<(), EndpointRegistryError>
    where
        E: PreparedEndpointBehavior + 'static,
    {
        let descriptor = endpoint.descriptor();
        let endpoint_type = EndpointType::from_canonical_id(descriptor.id).ok_or_else(|| {
            EndpointRegistryError::Preparation(EndpointError::InvalidConfig(format!(
                "endpoint {:?} needs an explicit protocol-v1 configuration type",
                descriptor.id
            )))
        })?;
        self.register_endpoint_with_type(endpoint, endpoint_type)
    }

    /// Register an immutable protocol-v1 endpoint with its declared closed type.
    pub fn register_endpoint_with_type<E>(
        &mut self,
        endpoint: E,
        endpoint_type: EndpointType,
    ) -> Result<(), EndpointRegistryError>
    where
        E: PreparedEndpointBehavior + 'static,
    {
        let descriptor = endpoint.descriptor();
        let mut staged = self.clone();
        staged.register_factory(StatelessEndpointFactory::new(endpoint, endpoint_type))?;
        staged.register_protocol_v1_type(
            endpoint_type,
            descriptor,
            crate::endpoints::DeclarationOrigin {
                module: "<manual>",
                implementation: "<manual>",
            },
        )?;
        *self = staged;
        Ok(())
    }

    fn register_protocol_v1_type(
        &mut self,
        endpoint_type: EndpointType,
        descriptor: &'static EndpointDescriptor,
        origin: crate::endpoints::DeclarationOrigin,
    ) -> Result<(), EndpointRegistryError> {
        if let (Some(existing), Some(existing_origin)) = (
            self.v1_descriptors.get(&endpoint_type),
            self.v1_origins.get(&endpoint_type),
        ) {
            return Err(EndpointRegistryError::DuplicateProtocolV1Type {
                endpoint_type,
                existing: EndpointId::new(existing.id)?,
                existing_origin: *existing_origin,
                incoming: EndpointId::new(descriptor.id)?,
                incoming_origin: origin,
            });
        }
        self.v1_descriptors.insert(endpoint_type, descriptor);
        self.v1_origins.insert(endpoint_type, origin);
        Ok(())
    }

    /// Register one concrete factory atomically with its descriptor aliases.
    pub fn register_factory<F>(&mut self, factory: F) -> Result<(), EndpointRegistryError>
    where
        F: EndpointFactory + 'static,
    {
        self.register_factory_arc(Arc::new(factory))
    }

    /// Register one shared factory atomically with its descriptor aliases.
    pub fn register_factory_arc(
        &mut self,
        factory: Arc<dyn EndpointFactory>,
    ) -> Result<(), EndpointRegistryError> {
        let descriptor = factory.descriptor();
        let canonical = EndpointId::new(descriptor.id)?;
        let aliases = descriptor
            .aliases
            .iter()
            .map(EndpointId::new)
            .collect::<Result<Vec<_>, _>>()?;

        let mut proposed = BTreeSet::from([canonical.clone()]);
        for alias in &aliases {
            if !proposed.insert(alias.clone()) {
                return Err(EndpointRegistryError::DuplicateName {
                    name: alias.clone(),
                    existing: canonical.clone(),
                    incoming: canonical.clone(),
                });
            }
        }
        for name in &proposed {
            if let Some(existing) = self.owners.get(name) {
                return Err(EndpointRegistryError::DuplicateName {
                    name: name.clone(),
                    existing: existing.clone(),
                    incoming: canonical.clone(),
                });
            }
        }

        self.entries.insert(canonical.clone(), factory);
        for name in proposed {
            self.owners.insert(name, canonical.clone());
        }
        Ok(())
    }

    /// Freeze the deterministic catalog for capability, validation, and run use.
    pub fn freeze(self) -> EndpointRegistry {
        let Self {
            entries,
            owners,
            v1_descriptors,
            v1_origins,
        } = self;
        let entries = entries
            .into_iter()
            .map(|(id, factory)| RegistryEntry { id, factory })
            .collect::<Vec<_>>();
        let indices = entries
            .iter()
            .enumerate()
            .map(|(index, entry)| (entry.id.clone(), index))
            .collect::<BTreeMap<_, _>>();
        EndpointRegistry {
            inner: Arc::new(RegistryInner {
                entries,
                owners,
                indices,
                v1_descriptors,
                v1_origins,
            }),
        }
    }
}

#[derive(Clone)]
struct RegistryEntry {
    id: EndpointId,
    factory: Arc<dyn EndpointFactory>,
}

struct RegistryInner {
    entries: Vec<RegistryEntry>,
    owners: BTreeMap<EndpointId, EndpointId>,
    indices: BTreeMap<EndpointId, usize>,
    v1_descriptors: BTreeMap<EndpointType, &'static EndpointDescriptor>,
    v1_origins: BTreeMap<EndpointType, crate::endpoints::DeclarationOrigin>,
}

/// Immutable deterministic endpoint catalog.
#[derive(Clone)]
pub struct EndpointRegistry {
    inner: Arc<RegistryInner>,
}

impl fmt::Debug for EndpointRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EndpointRegistry")
            .field("canonical_ids", &self.canonical_ids().collect::<Vec<_>>())
            .finish()
    }
}

impl EndpointRegistry {
    /// Construct and freeze the stock built-in endpoint catalog.
    pub fn builtin() -> Result<Self, EndpointRegistryError> {
        Ok(EndpointRegistryBuilder::with_builtins()?.freeze())
    }

    /// Clone startup factories into a mutable extension builder.
    pub fn to_builder(&self) -> EndpointRegistryBuilder {
        EndpointRegistryBuilder {
            entries: self
                .inner
                .entries
                .iter()
                .map(|entry| (entry.id.clone(), entry.factory.clone()))
                .collect(),
            owners: self.inner.owners.clone(),
            v1_descriptors: self.inner.v1_descriptors.clone(),
            v1_origins: self.inner.v1_origins.clone(),
        }
    }

    /// Number of canonical entries; aliases are not counted.
    pub fn len(&self) -> usize {
        self.inner.entries.len()
    }

    /// Whether the canonical catalog is empty.
    pub fn is_empty(&self) -> bool {
        self.inner.entries.is_empty()
    }

    /// Iterate canonical IDs in deterministic lexical order.
    pub fn canonical_ids(&self) -> impl ExactSizeIterator<Item = &EndpointId> {
        self.inner.entries.iter().map(|entry| &entry.id)
    }

    /// Iterate canonical descriptors in deterministic lexical order.
    pub fn descriptors(&self) -> impl ExactSizeIterator<Item = &'static EndpointDescriptor> + '_ {
        self.inner
            .entries
            .iter()
            .map(|entry| entry.factory.descriptor())
    }

    /// Resolve a canonical ID or explicit alias to its canonical ID.
    pub fn canonical_id(&self, id: &EndpointId) -> Result<&EndpointId, EndpointRegistryError> {
        self.inner.owners.get(id).ok_or_else(|| self.unknown(id))
    }

    /// Resolve one startup factory by canonical ID or explicit alias.
    pub fn resolve_factory(
        &self,
        id: &EndpointId,
    ) -> Result<Arc<dyn EndpointFactory>, EndpointRegistryError> {
        let canonical = self.canonical_id(id)?;
        let index = self.inner.indices[canonical];
        Ok(self.inner.entries[index].factory.clone())
    }

    /// Resolve the descriptor selected for a closed protocol-v1 endpoint type.
    pub fn protocol_v1_descriptor(
        &self,
        endpoint_type: EndpointType,
    ) -> Option<&'static EndpointDescriptor> {
        self.inner.v1_descriptors.get(&endpoint_type).copied()
    }

    /// Validate a protocol-v1 config against this selected registry's owner.
    pub fn validate_legacy_config(
        &self,
        mut config: EndpointConfig,
    ) -> EndpointResult<EndpointConfig> {
        if config.template.is_some() && config.endpoint_type == EndpointType::Chat {
            config.endpoint_type = EndpointType::Template;
        }
        let endpoint_type = config.endpoint_type;
        let descriptor = self.protocol_v1_descriptor(endpoint_type).ok_or_else(|| {
            EndpointError::InvalidConfig(format!(
                "endpoint type {:?} has no protocol-v1 compatibility descriptor in this registry",
                endpoint_type.as_str()
            ))
        })?;
        config.validate_for_v1_descriptor(descriptor)
    }

    /// Validate and prepare one worker-local endpoint binding.
    pub fn prepare(
        &self,
        id: &EndpointId,
        config: RawEndpointConfig,
    ) -> Result<Box<dyn PreparedEndpoint>, EndpointRegistryError> {
        let factory = self.resolve_factory(id)?;
        let descriptor = factory.descriptor();
        let mut normalized = config.validate_for_descriptor(descriptor)?;
        factory.validate_config(&mut normalized)?;
        let normalized = normalized.validate_for_descriptor(descriptor)?;
        let readiness_path = normalized.readiness_path.clone();
        let endpoint = factory
            .prepare(EffectiveEndpointConfig::from_validated(
                normalized, descriptor,
            ))
            .map_err(EndpointRegistryError::from)?;
        Ok(match readiness_path {
            Some(path) => Box::new(ReadinessOverrideEndpoint {
                inner: endpoint,
                path,
            }),
            None => endpoint,
        })
    }

    /// Resolve the adapter selected for a closed protocol-v1 endpoint type.
    pub fn legacy_endpoint_for_type(
        &self,
        endpoint_type: EndpointType,
    ) -> Result<Arc<dyn Endpoint>, EndpointRegistryError> {
        let requested = EndpointId::new(endpoint_type.canonical_id())?;
        let descriptor = self.protocol_v1_descriptor(endpoint_type).ok_or_else(|| {
            EndpointRegistryError::UnknownEndpoint {
                requested,
                available: self.canonical_ids().cloned().collect(),
            }
        })?;
        self.legacy_endpoint(&EndpointId::new(descriptor.id)?)
    }

    /// Resolve the adapter used by protocol-v1 materializers.
    pub fn legacy_endpoint(
        &self,
        id: &EndpointId,
    ) -> Result<Arc<dyn Endpoint>, EndpointRegistryError> {
        let canonical = self.canonical_id(id)?.clone();
        self.resolve_factory(&canonical)?
            .legacy_endpoint()
            .ok_or(EndpointRegistryError::NoLegacyAdapter(canonical))
    }

    fn unknown(&self, id: &EndpointId) -> EndpointRegistryError {
        EndpointRegistryError::UnknownEndpoint {
            requested: id.clone(),
            available: self.canonical_ids().cloned().collect(),
        }
    }
}

/// Object-safe lookup seam for an injected frozen endpoint catalog.
pub trait EndpointResolver: fmt::Debug + Send + Sync {
    /// Resolve one canonical ID or alias to its immutable startup factory.
    fn resolve_factory(
        &self,
        id: &EndpointId,
    ) -> Result<Arc<dyn EndpointFactory>, EndpointRegistryError>;
}

impl EndpointResolver for EndpointRegistry {
    fn resolve_factory(
        &self,
        id: &EndpointId,
    ) -> Result<Arc<dyn EndpointFactory>, EndpointRegistryError> {
        EndpointRegistry::resolve_factory(self, id)
    }
}

// The dense key is boundary-owned: it is the only endpoint identity a
// transport plugin carries, so it travels on `DispatchableTurn`. Only the
// [`PreparedEndpointTable`] it indexes stays runtime-side.
pub(crate) use crate::model::exchange::endpoint_models::EndpointKey;

/// Worker-local dense prepared endpoint bindings.
#[derive(Debug, Default)]
pub struct PreparedEndpointTable {
    entries: Vec<Arc<dyn PreparedEndpoint>>,
}

impl PreparedEndpointTable {
    /// Construct an empty worker-local table.
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Append one prepared profile and return its copyable dense key.
    pub fn push(
        &mut self,
        endpoint: impl Into<Arc<dyn PreparedEndpoint>>,
    ) -> Result<EndpointKey, EndpointRegistryError> {
        let index = u32::try_from(self.entries.len())
            .map_err(|_| EndpointRegistryError::TooManyPreparedEndpoints)?;
        self.entries.push(endpoint.into());
        Ok(EndpointKey::from_index(index))
    }

    /// Borrow one prepared endpoint by dense key without name lookup.
    pub fn get(&self, key: EndpointKey) -> Result<&dyn PreparedEndpoint, EndpointRegistryError> {
        self.entries
            .get(key.index() as usize)
            .map(Arc::as_ref)
            .ok_or(EndpointRegistryError::UnknownEndpointKey(key))
    }

    /// Retain the exact immutable dialect for deferred report processing.
    /// The worker-local table itself never crosses to the report pool.
    pub fn get_shared(
        &self,
        key: EndpointKey,
    ) -> Result<Arc<dyn PreparedEndpoint>, EndpointRegistryError> {
        self.entries
            .get(key.index() as usize)
            .cloned()
            .ok_or(EndpointRegistryError::UnknownEndpointKey(key))
    }

    /// Number of worker-local prepared bindings.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the worker-local table is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ollama_generate_is_registered() {
        let registry = EndpointRegistryBuilder::with_builtins().unwrap().freeze();
        let id = EndpointId::new("ollama_generate").unwrap();
        assert!(registry.resolve_factory(&id).is_ok());
    }

    #[test]
    fn ollama_chat_is_registered() {
        let registry = EndpointRegistryBuilder::with_builtins().unwrap().freeze();
        let id = EndpointId::new("ollama_chat").unwrap();
        assert!(registry.resolve_factory(&id).is_ok());
    }

    #[test]
    fn default_response_framing_is_sse() {
        let registry = EndpointRegistryBuilder::with_builtins().unwrap().freeze();
        let id = EndpointId::new("chat").unwrap();
        let endpoint = registry.prepare(&id, RawEndpointConfig::default()).unwrap();
        assert_eq!(endpoint.response_framing(), ResponseFraming::Sse);
    }

    const FAKE_DESCRIPTOR: EndpointDescriptor = EndpointDescriptor {
        id: "response_framing_fake",
        aliases: &[],
        description: "test-only descriptor for response_framing delegation coverage",
        endpoint_path: Some("/fake"),
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: true,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::metadata::TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[crate::endpoints::metadata::Modality::Text],
        output_modalities: &[crate::endpoints::metadata::Modality::Text],
        metrics_title: "Fake Metrics",
        service_kind: "llm",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

    #[derive(Debug)]
    struct NdjsonFakePreparedEndpoint {
        config: EffectiveEndpointConfig,
        headers: HeaderList,
    }

    #[expect(
        clippy::unimplemented,
        reason = "panic-lint ratchet: test-only double; remove when the site is fixed"
    )]
    impl PreparedEndpoint for NdjsonFakePreparedEndpoint {
        fn descriptor(&self) -> &'static EndpointDescriptor {
            &FAKE_DESCRIPTOR
        }

        fn config(&self) -> &EffectiveEndpointConfig {
            &self.config
        }

        fn response_framing(&self) -> ResponseFraming {
            ResponseFraming::Ndjson
        }

        fn validate_stream_responses(&self, _record: &RequestRecord) -> EndpointResult<()> {
            Err(EndpointError::InvalidResponse(
                "test terminal contract rejected the stream".to_string(),
            ))
        }

        fn requires_terminal_response(&self) -> bool {
            true
        }

        fn format_payload(&self, _request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
            unimplemented!("not exercised by the response_framing delegation test")
        }

        fn headers(&self) -> &HeaderList {
            &self.headers
        }

        fn readiness_policy(&self, _model: &str) -> EndpointResult<ReadinessPolicy> {
            unimplemented!("not exercised by the response_framing delegation test")
        }

        fn parse_response(
            &self,
            _response: &ServerResponse,
        ) -> EndpointResult<Option<ParsedResponse>> {
            unimplemented!("not exercised by the response_framing delegation test")
        }

        fn extract_payload_inputs(&self, _body: &Value) -> ExtractedPayload {
            unimplemented!("not exercised by the response_framing delegation test")
        }

        fn build_assistant_turn(&self, _record: &RequestRecord) -> EndpointResult<Option<Turn>> {
            unimplemented!("not exercised by the response_framing delegation test")
        }

        fn captures_assistant_turn(&self) -> bool {
            false
        }
    }

    #[test]
    fn logical_text_demand_is_explicit_and_survives_prepared_adapters() {
        let registry = EndpointRegistry::builtin().unwrap();
        for readiness_path in [None, Some("/ready".to_owned())] {
            for (id, expected) in [
                ("completions", true),
                ("embeddings", true),
                ("nim_embeddings", true),
                ("huggingface_generate", true),
                ("solido_rag", true),
                ("ollama_generate", true),
                ("ollama_chat", true),
                ("ollama_embed", true),
                ("ollama_embeddings", true),
                ("image_generation", true),
                ("video_generation", true),
                ("chat", false),
                ("responses", false),
                ("audio_transcription", false),
                ("image_edit", false),
                ("nim_rankings", false),
                ("cohere_rankings", false),
                ("hf_tei_rankings", false),
                ("kserve_completions", true),
                ("kserve_embeddings", true),
                ("kserve_chat", false),
                ("kserve_v1_predict", true),
                ("kserve_v2_infer", true),
                ("kserve_v2_embeddings", true),
                ("kserve_v2_vlm", true),
                ("kserve_v2_images", true),
                ("kserve_v2_rankings", false),
                ("riva_tts", true),
                ("riva_text_classify", true),
                ("riva_token_classify", true),
                ("riva_transform_text", true),
                ("riva_punctuate_text", true),
                ("riva_natural_query", true),
                ("riva_analyze_intent", true),
                ("riva_analyze_entities", true),
                ("riva_asr", false),
            ] {
                let prepared = registry
                    .prepare(
                        &EndpointId::new(id).unwrap(),
                        RawEndpointConfig {
                            urls: vec!["http://127.0.0.1:1".into()],
                            readiness_path: readiness_path.clone(),
                            ..RawEndpointConfig::default()
                        },
                    )
                    .unwrap();
                assert_eq!(prepared.needs_graph_logical_text(), expected, "{id}");
                assert!(
                    !prepared.needs_graph_logical_text()
                        || !prepared.filters_replay_unsafe_output_items(),
                    "{id} must not combine logical text with replay-filtered input"
                );
            }
        }
        let unknown = NdjsonFakePreparedEndpoint {
            config: EffectiveEndpointConfig::from_validated(
                RawEndpointConfig::default(),
                &FAKE_DESCRIPTOR,
            ),
            headers: HeaderList::new(),
        };
        assert!(!unknown.needs_graph_logical_text());
    }

    #[test]
    fn graph_input_consumption_is_explicit_and_survives_prepared_readiness_adapters() {
        let registry = EndpointRegistry::builtin().unwrap();
        for readiness_path in [None, Some("/ready".to_owned())] {
            for (id, expected) in [
                (
                    "audio_transcription",
                    Some(GraphInputConsumption::FirstAudio),
                ),
                ("image_edit", Some(GraphInputConsumption::FirstImageAndText)),
                ("riva_asr", Some(GraphInputConsumption::FirstAudio)),
                ("image_retrieval", Some(GraphInputConsumption::AllImages)),
                (
                    "nim_embeddings",
                    Some(GraphInputConsumption::AllImagesCurrentTexts),
                ),
                (
                    "ollama_generate",
                    Some(GraphInputConsumption::AllImagesLogicalText),
                ),
                (
                    "ollama_chat",
                    Some(GraphInputConsumption::AllImagesLogicalText),
                ),
                (
                    "kserve_v2_vlm",
                    Some(GraphInputConsumption::AllImagesLogicalText),
                ),
                ("kserve_v2_images", None),
                ("riva_tts", None),
                ("ollama_embed", None),
                ("ollama_embeddings", None),
                ("completions", None),
                ("kserve_chat", None),
                ("kserve_completions", None),
                ("kserve_embeddings", None),
                ("chat", None),
                ("responses", None),
                ("image_generation", None),
            ] {
                let prepared = registry
                    .prepare(
                        &EndpointId::new(id).unwrap(),
                        RawEndpointConfig {
                            urls: vec!["http://127.0.0.1:1".into()],
                            readiness_path: readiness_path.clone(),
                            ..RawEndpointConfig::default()
                        },
                    )
                    .unwrap();
                assert_eq!(prepared.graph_input_consumption(), expected, "{id}");
            }
        }
        let unknown = NdjsonFakePreparedEndpoint {
            config: EffectiveEndpointConfig::from_validated(
                RawEndpointConfig::default(),
                &FAKE_DESCRIPTOR,
            ),
            headers: HeaderList::new(),
        };
        assert_eq!(unknown.graph_input_consumption(), None);
    }

    /// Current-media projection and compiled message envelopes are disjoint.
    /// Required consumers are current-only; additive consumers can still read
    /// inherited logical text and must remain visible to the output guard.
    #[test]
    fn enrolled_current_consumers_declare_no_program_envelope_or_message_policy() {
        let registry = EndpointRegistry::builtin().unwrap();
        let turns = [Turn::default()];
        let request = PreparedRequest::new(
            "test-model",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        // Enumerate the actual catalog so every enrolled endpoint is held
        // to the same rule instead of silently joining the default. A
        // dialect that cannot bind without authored configuration (the
        // template endpoint) has no prepared declarations to check.
        let mut enrolled = Vec::new();
        for id in registry.canonical_ids() {
            let Ok(prepared) = registry.prepare(id, RawEndpointConfig::default()) else {
                continue;
            };
            let Some(consumption) = prepared.graph_input_consumption() else {
                continue;
            };
            if consumption.requires_current_input() {
                assert!(
                    !prepared.needs_graph_logical_text(),
                    "required {id} is current-only"
                );
            } else {
                assert!(
                    prepared.needs_graph_logical_text(),
                    "additive {id} retains logical text"
                );
            }
            assert_eq!(
                prepared.message_program_policy(),
                None,
                "enrolled {id} must not own a message-program policy"
            );
            assert!(
                prepared
                    .format_program_envelope(&request)
                    .unwrap()
                    .is_none(),
                "enrolled {id} must not compile a program envelope"
            );
            enrolled.push(prepared.descriptor().id);
        }
        enrolled.sort_unstable();
        assert_eq!(
            enrolled,
            [
                "audio_transcription",
                "image_edit",
                "image_retrieval",
                "kserve_v2_vlm",
                "nim_embeddings",
                "ollama_chat",
                "ollama_generate",
                "riva_asr"
            ],
            "enrollment set drifted; update this pin deliberately"
        );
    }

    #[test]
    fn broader_typed_image_counts_defer_to_replacing_extras() {
        let registry = EndpointRegistry::builtin().unwrap();
        for (id, field) in [
            ("nim_embeddings", "input"),
            ("ollama_generate", "images"),
            ("ollama_chat", "messages"),
        ] {
            for (endpoint_override, turn_override) in [(false, false), (true, false), (false, true)]
            {
                let replacement =
                    serde_json::Map::from_iter([(field.to_owned(), serde_json::json!([]))]);
                let prepared = registry
                    .prepare(
                        &EndpointId::new(id).unwrap(),
                        RawEndpointConfig {
                            extra: endpoint_override.then(|| replacement.clone()),
                            ..RawEndpointConfig::default()
                        },
                    )
                    .unwrap();
                let turns = [Turn {
                    images: vec![crate::endpoints::models::Media::new(vec![
                        "one".into(),
                        "two".into(),
                    ])],
                    extra_body: turn_override.then_some(replacement),
                    ..Turn::default()
                }];
                let request = PreparedRequest::new(
                    "m",
                    &turns,
                    None,
                    None,
                    CreditPhase::Profiling,
                    None,
                    None,
                    None,
                );
                assert_eq!(
                    prepared.prepared_image_count(&request),
                    if endpoint_override || turn_override {
                        None
                    } else {
                        Some(2)
                    },
                    "{id}"
                );
            }
        }
    }

    #[test]
    fn riva_current_audio_enrollment_covers_both_modes_without_metrics_opt_in() {
        let registry = EndpointRegistry::builtin().unwrap();
        let turns = [Turn::default()];
        let request = PreparedRequest::new(
            "m",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        for streaming in [false, true] {
            let prepared = registry
                .prepare(
                    &EndpointId::new("riva_asr").unwrap(),
                    RawEndpointConfig {
                        streaming,
                        ..RawEndpointConfig::default()
                    },
                )
                .unwrap();
            assert_eq!(
                prepared.graph_input_consumption(),
                Some(GraphInputConsumption::FirstAudio)
            );
            assert_eq!(prepared.prepared_image_count(&request), Some(0));
            assert!(
                prepared
                    .compile_current_input_body(&request)
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn readiness_override_preserves_typed_image_evidence_and_invalidation() {
        let registry = EndpointRegistry::builtin().unwrap();
        for count in [0, 2] {
            for (endpoint_override, turn_override) in [(false, false), (true, false), (false, true)]
            {
                let replacement =
                    serde_json::Map::from_iter([("input".into(), serde_json::json!([]))]);
                let prepared = registry
                    .prepare(
                        &EndpointId::new("nim_embeddings").unwrap(),
                        RawEndpointConfig {
                            readiness_path: Some("/custom-ready".into()),
                            extra: endpoint_override.then(|| replacement.clone()),
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let turns = [Turn {
                    images: if count == 0 {
                        vec![]
                    } else {
                        vec![crate::endpoints::models::Media::new(vec![
                            "one".into(),
                            "".into(),
                            "two".into(),
                        ])]
                    },
                    extra_body: turn_override.then_some(replacement),
                    ..Default::default()
                }];
                let request = PreparedRequest::new(
                    "m",
                    &turns,
                    None,
                    None,
                    CreditPhase::Profiling,
                    None,
                    None,
                    None,
                );
                prepared.format_payload(&request).unwrap();
                assert_eq!(
                    prepared.prepared_image_count(&request),
                    if endpoint_override || turn_override {
                        None
                    } else {
                        Some(count)
                    }
                );
                let ReadinessPolicy::Request(readiness) = prepared.readiness_policy("m").unwrap()
                else {
                    panic!("readiness override request")
                };
                assert_eq!(readiness.path, "/custom-ready");
                assert_eq!(&readiness.headers, prepared.headers());
            }
        }
    }

    /// An output-token reservation is independent of the prompt reservation.
    /// A literal authored prompt must keep whole-body formatting even when the
    /// token cap is still reserved for dispatch-time binding.
    #[test]
    fn authored_prompt_override_with_output_cap_keeps_whole_body_formatting() {
        let registry = EndpointRegistry::builtin().unwrap();
        for (id, prompt_field, cap_field) in [
            ("chat", "messages", "max_completion_tokens"),
            ("kserve_chat", "messages", "max_completion_tokens"),
            ("responses", "input", "max_output_tokens"),
            ("messages", "messages", "max_tokens"),
        ] {
            let prepared = registry
                .prepare(&EndpointId::new(id).unwrap(), RawEndpointConfig::default())
                .unwrap();
            let authored = serde_json::json!([{"role":"user","content":"authored"}]);
            let turns = [Turn {
                texts: vec![crate::endpoints::models::Media::new(vec![
                    "synthesized".into(),
                ])],
                max_tokens: Some(7),
                extra_body: Some(serde_json::Map::from_iter([(
                    prompt_field.to_owned(),
                    authored.clone(),
                )])),
                ..Turn::default()
            }];
            let request = PreparedRequest::new(
                "m",
                &turns,
                None,
                None,
                CreditPhase::Profiling,
                None,
                None,
                None,
            );
            assert!(
                prepared
                    .format_program_envelope(&request)
                    .unwrap()
                    .is_none(),
                "{id}: a token-cap reservation must not impersonate the prompt"
            );
            let PreparedBodyCompilation::Envelope { body, .. } =
                prepared.compile_body_program(&request).unwrap()
            else {
                panic!("{id}: authored prompt must use whole-body formatting")
            };
            let value: Value =
                serde_json::from_slice(&body.materialize_standalone().unwrap()).unwrap();
            assert_eq!(value[prompt_field], authored, "{id}");
            assert_eq!(value[cap_field], serde_json::json!(7), "{id}");
        }
    }

    #[test]
    fn media_free_message_programs_answer_media_evidence_without_materializing() {
        let registry = EndpointRegistry::builtin().unwrap();
        for id in ["chat", "kserve_chat", "responses", "messages"] {
            let prepared = registry
                .prepare(&EndpointId::new(id).unwrap(), RawEndpointConfig::default())
                .unwrap();
            let turns = [Turn {
                texts: vec![crate::endpoints::models::Media::new(vec!["hello".into()])],
                ..Turn::default()
            }];
            let request = PreparedRequest::new(
                "m",
                &turns,
                None,
                None,
                CreditPhase::Profiling,
                None,
                None,
                None,
            );
            reset_media_evidence_runs();
            let compiled = prepared.compile_body_program(&request).unwrap();
            assert_eq!(
                media_evidence_runs(),
                0,
                "{id} must not materialize a media-free body"
            );
            assert_eq!(compiled.image_count(prepared.as_ref()), Some(0), "{id}");
            let PreparedBodyCompilation::Messages { audio, wires, .. } = compiled else {
                panic!("{id} must compile its message array");
            };
            assert!(!wires.is_empty(), "{id}");
            assert_eq!(
                audio,
                if id == "messages" {
                    RetainedInputAudio::Unknown
                } else {
                    RetainedInputAudio::Absent
                },
                "{id}"
            );
        }
    }

    #[test]
    fn media_free_fast_path_matches_the_parsed_body() {
        let registry = EndpointRegistry::builtin().unwrap();
        for id in ["chat", "kserve_chat", "responses", "messages"] {
            for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
                let prepared = registry
                    .prepare(&EndpointId::new(id).unwrap(), RawEndpointConfig::default())
                    .unwrap();
                let turns = [Turn {
                    texts: vec![crate::endpoints::models::Media::new(vec!["hello".into()])],
                    ..Turn::default()
                }];
                let request = PreparedRequest::new(
                    "m",
                    &turns,
                    Some("host-system".into()),
                    Some("host-context"),
                    phase,
                    None,
                    None,
                    None,
                );
                // The reference answer is the one the full path computes: the
                // body parsed back and walked by the dialect's own extractor.
                let body = prepared
                    .format_payload(&request)
                    .unwrap()
                    .materialize_standalone()
                    .unwrap();
                let value: Value = serde_json::from_slice(&body).unwrap();
                let extracted = prepared.extract_payload_inputs(&value);
                let reference_images = extracted.owns_image_count.then_some(extracted.image_count);
                let policy = prepared.message_program_policy().unwrap();
                let PreparedBodyCompilation::Messages {
                    wires,
                    images,
                    audio,
                    ..
                } = prepared.compile_body_program(&request).unwrap()
                else {
                    panic!("{id} must compile its message array");
                };
                assert_eq!(images, reference_images, "{id}");
                assert_eq!(
                    audio,
                    crate::endpoints::extraction::retained_input_audio(&wires, policy),
                    "{id}"
                );
            }
        }
    }

    #[test]
    fn media_carrying_message_programs_match_the_parsed_body() {
        let registry = EndpointRegistry::builtin().unwrap();
        for id in ["chat", "kserve_chat", "responses", "messages"] {
            for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
                let prepared = registry
                    .prepare(&EndpointId::new(id).unwrap(), RawEndpointConfig::default())
                    .unwrap();
                // Two turns, so the compiled array carries more than one item and
                // the leading host system has somewhere to fold.
                let turns = [
                    Turn {
                        texts: vec![crate::endpoints::models::Media::new(vec!["look".into()])],
                        images: vec![crate::endpoints::models::Media::new(vec![
                            "http://example.invalid/a.png".into(),
                            "http://example.invalid/b.png".into(),
                        ])],
                        ..Turn::default()
                    },
                    Turn {
                        texts: vec![crate::endpoints::models::Media::new(vec!["again".into()])],
                        images: vec![crate::endpoints::models::Media::new(vec![
                            "http://example.invalid/c.png".into(),
                        ])],
                        ..Turn::default()
                    },
                ];
                let request = PreparedRequest::new(
                    "m",
                    &turns,
                    Some("host-system".into()),
                    Some("host-context"),
                    phase,
                    None,
                    None,
                    None,
                );
                // The reference answers are the ones the whole-body path computes:
                // the body parsed back and walked by the dialect's own extractor.
                let body = prepared
                    .format_payload(&request)
                    .unwrap()
                    .materialize_standalone()
                    .unwrap();
                let value: Value = serde_json::from_slice(&body).unwrap();
                let extracted = prepared.extract_payload_inputs(&value);
                let reference_images = extracted.owns_image_count.then_some(extracted.image_count);
                assert!(reference_images.is_some_and(|images| images > 0), "{id}");
                let policy = prepared.message_program_policy().unwrap();
                let PreparedBodyCompilation::Messages {
                    wires,
                    images,
                    audio,
                    ..
                } = prepared.compile_body_program(&request).unwrap()
                else {
                    panic!("{id} must compile its message array");
                };
                assert_eq!(images, reference_images, "{id}");
                assert_eq!(
                    audio,
                    crate::endpoints::extraction::retained_input_audio(&wires, policy),
                    "{id}"
                );
            }
        }
    }

    #[test]
    fn a_body_carrying_both_item_arrays_keeps_the_whole_body_evidence() {
        // The extractor walks `messages` and `input`. An endpoint extra body can
        // add the one the dialect does not compile, and its parts still count, so
        // that body must not be answered from the compiled array alone.
        let registry = EndpointRegistry::builtin().unwrap();
        let config = RawEndpointConfig {
            extra: Some(serde_json::Map::from_iter([(
                "input".to_string(),
                serde_json::json!([{
                    "role": "user",
                    "content": [{
                        "type": "image_url",
                        "image_url": { "url": "http://example.invalid/extra.png" },
                    }],
                }]),
            )])),
            ..RawEndpointConfig::default()
        };
        let prepared = registry
            .prepare(&EndpointId::new("chat").unwrap(), config)
            .unwrap();
        let turns = [Turn {
            texts: vec![crate::endpoints::models::Media::new(vec!["look".into()])],
            images: vec![crate::endpoints::models::Media::new(vec![
                "http://example.invalid/a.png".into(),
            ])],
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "m",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let body = prepared
            .format_payload(&request)
            .unwrap()
            .materialize_standalone()
            .unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        let extracted = prepared.extract_payload_inputs(&value);
        let reference_images = extracted.owns_image_count.then_some(extracted.image_count);
        assert_eq!(reference_images, Some(2));
        let PreparedBodyCompilation::Messages { images, .. } =
            prepared.compile_body_program(&request).unwrap()
        else {
            panic!("chat must compile its message array");
        };
        assert_eq!(images, reference_images);
    }

    #[test]
    fn media_carrying_message_programs_answer_from_the_compiled_array() {
        let registry = EndpointRegistry::builtin().unwrap();
        let prepared = registry
            .prepare(
                &EndpointId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let turns = [Turn {
            texts: vec![crate::endpoints::models::Media::new(vec!["look".into()])],
            images: vec![crate::endpoints::models::Media::new(vec![
                "http://example.invalid/a.png".into(),
            ])],
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "m",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        reset_media_evidence_runs();
        let compiled = prepared.compile_body_program(&request).unwrap();
        assert_eq!(media_evidence_runs(), 1);
        assert_eq!(compiled.image_count(prepared.as_ref()), Some(1));

        let turns = [Turn {
            audios: vec![crate::endpoints::models::Media::new(vec![
                "wav,QUJD".into(),
            ])],
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "m",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        reset_media_evidence_runs();
        let compiled = prepared.compile_body_program(&request).unwrap();
        assert_eq!(media_evidence_runs(), 1);
        let PreparedBodyCompilation::Messages { audio, .. } = compiled else {
            panic!("chat must compile its message array");
        };
        assert_eq!(audio, RetainedInputAudio::Single("QUJD".into()));
    }

    /// The media answer must not depend on decoding the compiled wires again.
    ///
    /// Turns that carry `raw_messages` make `media_free` false, so the
    /// answer is derived from the values the formatter already holds. The
    /// reference here is exactly the derivation the formatter avoids: decode
    /// every compiled wire back into a `Value` and walk the decoded array.
    #[test]
    fn raw_message_media_evidence_matches_the_reparsed_wires() {
        let registry = EndpointRegistry::builtin().unwrap();
        for id in ["chat", "kserve_chat"] {
            let prepared = registry
                .prepare(&EndpointId::new(id).unwrap(), RawEndpointConfig::default())
                .unwrap();
            let turns = [
                Turn {
                    raw_messages: Some(vec![serde_json::json!({
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "look"},
                            {"type": "image_url", "image_url": {"url": "http://example.invalid/a.png"}},
                            {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}},
                        ],
                    })]),
                    ..Turn::default()
                },
                Turn {
                    raw_messages: Some(vec![
                        serde_json::json!({"role": "assistant", "content": "ok"}),
                        serde_json::json!({
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "again"},
                                {"type": "image_url", "image_url": {"url": "http://example.invalid/b.png"}},
                            ],
                        }),
                    ]),
                    ..Turn::default()
                },
            ];
            let request = PreparedRequest::new(
                "m",
                &turns,
                Some("host-system".into()),
                Some("host-context"),
                CreditPhase::Profiling,
                None,
                None,
                None,
            );
            let PreparedBodyCompilation::Messages {
                wires,
                images,
                audio,
                ..
            } = prepared.compile_body_program(&request).unwrap()
            else {
                panic!("{id} must compile its message array");
            };
            let items = wires
                .iter()
                .map(|wire| serde_json::from_slice::<Value>(wire).unwrap())
                .collect::<Vec<_>>();
            let (reference_images, reference_audio) =
                crate::endpoints::extraction::message_array_media(
                    &items,
                    "messages",
                    prepared.message_program_policy(),
                );
            assert!(
                reference_images.is_some_and(|images| images > 0),
                "{id}: the fixture must carry media"
            );
            assert_eq!(images, reference_images, "{id}");
            assert_eq!(audio, reference_audio, "{id}");
        }
    }

    /// A lowered wire has no `Value` in hand, so it is still decoded; the
    /// decoded item must be the one the removed derivation produced.
    #[test]
    fn lowered_wire_media_evidence_matches_the_reparsed_wires() {
        let registry = EndpointRegistry::builtin().unwrap();
        let prepared = registry
            .prepare(
                &EndpointId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let lowered = SmallVec::from_vec(vec![Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "http://example.invalid/a.png"}},
                ],
            }))
            .unwrap(),
        )]);
        let turns = [Turn {
            lowered: Some(lowered),
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "m",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let PreparedBodyCompilation::Messages {
            wires,
            images,
            audio,
            ..
        } = prepared.compile_body_program(&request).unwrap()
        else {
            panic!("chat must compile its message array");
        };
        let items = wires
            .iter()
            .map(|wire| serde_json::from_slice::<Value>(wire).unwrap())
            .collect::<Vec<_>>();
        let (reference_images, reference_audio) = crate::endpoints::extraction::message_array_media(
            &items,
            "messages",
            prepared.message_program_policy(),
        );
        assert_eq!(reference_images, Some(1));
        assert_eq!(images, reference_images);
        assert_eq!(audio, reference_audio);
    }

    #[test]
    fn readiness_override_endpoint_delegates_response_framing() {
        let inner = Box::new(NdjsonFakePreparedEndpoint {
            config: EffectiveEndpointConfig::from_validated(
                RawEndpointConfig::default(),
                &FAKE_DESCRIPTOR,
            ),
            headers: crate::model::exchange::headers::HeaderList::new(),
        });
        let wrapper = ReadinessOverrideEndpoint {
            inner,
            path: "/ready".to_string(),
        };
        assert_eq!(wrapper.response_framing(), ResponseFraming::Ndjson);
    }

    #[test]
    fn readiness_override_endpoint_preserves_terminal_stream_contract() {
        let inner = Box::new(NdjsonFakePreparedEndpoint {
            config: EffectiveEndpointConfig::from_validated(
                RawEndpointConfig::default(),
                &FAKE_DESCRIPTOR,
            ),
            headers: crate::model::exchange::headers::HeaderList::new(),
        });
        let wrapper = ReadinessOverrideEndpoint {
            inner,
            path: "/ready".to_string(),
        };

        assert!(
            wrapper
                .validate_stream_responses(&RequestRecord::default())
                .is_err(),
            "the wrapper must not bypass endpoint-owned terminal validation"
        );
        assert!(
            wrapper.requires_terminal_response(),
            "the wrapper must preserve empty-terminal completion semantics"
        );
    }

    #[test]
    fn legacy_config_requires_a_mapping_in_the_selected_registry() {
        let config = EndpointConfig::from_raw(EndpointType::Chat, RawEndpointConfig::default());
        assert!(
            EndpointRegistryBuilder::new()
                .freeze()
                .validate_legacy_config(config.clone())
                .is_err()
        );
        assert!(
            EndpointRegistry::builtin()
                .unwrap()
                .validate_legacy_config(config)
                .is_ok()
        );
    }

    #[test]
    fn declared_builtin_bundle_preserves_descriptor_and_adapter_identity() {
        let mut builder = EndpointRegistryBuilder::new();
        crate::endpoints::BuiltinEndpoints::apply(
            &mut builder,
            &crate::endpoints::EndpointFactoryBindings,
        )
        .unwrap();
        let registry = builder.freeze();

        assert_eq!(
            registry
                .canonical_ids()
                .map(EndpointId::as_str)
                .collect::<Vec<_>>(),
            {
                let mut declared = crate::endpoints::ENDPOINT_REGISTRATIONS
                    .iter()
                    .map(|entry| entry.descriptor.id)
                    .collect::<Vec<_>>();
                declared.sort_unstable();
                declared
            }
        );
        assert_eq!(
            registry
                .canonical_id(&EndpointId::new("chat_completions").unwrap())
                .unwrap()
                .as_str(),
            "chat"
        );

        let chat = registry
            .resolve_factory(&EndpointId::new("chat").unwrap())
            .unwrap();
        assert!(std::ptr::eq(
            registry.protocol_v1_descriptor(EndpointType::Chat).unwrap(),
            chat.descriptor(),
        ));
        let template = registry
            .resolve_factory(&EndpointId::new("template").unwrap())
            .unwrap();
        assert!(std::ptr::eq(
            registry
                .protocol_v1_descriptor(EndpointType::Template)
                .unwrap(),
            template.descriptor(),
        ));

        let raw_id = EndpointId::new("raw").unwrap();
        let prepared = registry
            .prepare(&raw_id, RawEndpointConfig::default())
            .unwrap();
        let factory = registry.resolve_factory(&raw_id).unwrap();
        assert!(std::ptr::eq(prepared.descriptor(), factory.descriptor()));
        assert!(!prepared.precomputable_body());
        assert!(std::ptr::eq(
            registry.legacy_endpoint(&raw_id).unwrap().descriptor(),
            factory.descriptor(),
        ));
    }
}
