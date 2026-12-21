// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Boundary-owned endpoint values and the narrow views a formatter needs.
//!
//! An endpoint plugin composes a request from three boundary facts: the dense
//! [`Handle`] that names one frozen pre-serialized content segment, the
//! [`SegmentReader`] view that resolves a handle to its exact wire bytes, and
//! the [`Overrides`] set of authored per-dispatch top-level fields. The
//! WebSocket operation values are here for the same reason: they are store-free
//! by construction, so a dialect can prepare a complete operation without the
//! runtime's segment arena.
//!
//! The full body-planning machinery stays runtime-owned: it closes over the
//! mutable segment arena, its payload kinds, and the dataset error taxonomy,
//! none of which belong on the plugin boundary.

use std::fmt::{self, Display, Formatter};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Dense opaque index into a (possibly layered) frozen segment arena.
///
/// Layer 0's value is the plain arena index, so a single-pool non-streaming
/// handle equals the index it was built from.
///
/// ```text
/// Handle bits: [LLLL LLLL LLLL LLLL LLLL LLLL LLLL LLLL][IIII IIII IIII IIII IIII IIII IIII IIII]
///               layer (32 bits)                           local index (32 bits)
///
/// layer=0, local=0     → 0x00000000_00000000  (same as bare index 0)
/// layer=0, local=42    → 0x00000000_0000002A  (same as bare index 42)
/// layer=1, local=0     → 0x00000001_00000000
/// layer=1, local=1     → 0x00000001_00000001
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Handle(u64);

impl Handle {
    /// Construct a handle from its arena index. For layer 0 (non-streaming,
    /// single-pool), this IS the local index and `layer()` returns 0.
    pub const fn new(index: u32) -> Handle {
        Handle(index as u64)
    }

    /// Layer-aware constructor. `layer` is the layer ordinal,
    /// `local` is the segment index within that layer.
    pub const fn from_parts(layer: u32, local: u32) -> Handle {
        Handle(((layer as u64) << 32) | (local as u64))
    }

    /// Construct a handle from an opaque u64. For coded handles
    /// received over the wire or reconstructed from serialized form.
    pub const fn from_raw(raw: u64) -> Handle {
        Handle(raw)
    }

    /// Which layer this handle belongs to.
    pub const fn layer(self) -> u32 {
        (self.0 >> 32) as u32
    }

    /// Segment index within its layer.
    pub const fn local(self) -> u32 {
        self.0 as u32
    }

    /// Return the raw u64. Use in serialization and distributed transport.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl Display for Handle {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.layer(), self.local())
    }
}

/// The narrow read view an endpoint formatter needs over a frozen segment store.
///
/// This is deliberately smaller than the runtime's segment-store seam: a
/// formatter resolves handles to exact pre-serialized wire bytes and never sees
/// the arena, its payload kinds, its content identifiers, or its interner.
pub trait SegmentReader {
    /// Return one segment's exact pre-serialized wire bytes, or `None` for an
    /// unknown handle.
    fn wire(&self, handle: Handle) -> Option<Bytes>;
}

/// Per-dispatch top-level request fields spliced after the static message array.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Overrides {
    fields: Map<String, Value>,
}

impl Overrides {
    /// Construct an empty override set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct overrides from an insertion-ordered JSON object.
    pub fn from_map(fields: Map<String, Value>) -> Self {
        Self { fields }
    }

    /// Whether no per-dispatch fields will be inserted.
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Number of top-level fields.
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// Insert or replace one field; later inserts win within the override tail.
    pub fn insert(&mut self, key: impl Into<String>, value: Value) -> Option<Value> {
        self.fields.insert(key.into(), value)
    }

    /// Set a model override.
    pub fn set_model(&mut self, model: impl Into<String>) {
        self.insert("model", Value::String(model.into()));
    }

    /// Set the endpoint-selected generation-cap field.
    pub fn set_max_tokens(&mut self, field_name: impl Into<String>, max_tokens: u32) {
        self.insert(field_name, Value::from(max_tokens));
    }

    /// Set streaming behavior.
    pub fn set_stream(&mut self, stream: bool) {
        self.insert("stream", Value::Bool(stream));
    }

    /// Request authoritative usage in streaming responses.
    pub fn set_include_usage(&mut self, include_usage: bool) {
        let mut stream_options = Map::new();
        stream_options.insert("include_usage".into(), Value::Bool(include_usage));
        self.insert("stream_options", Value::Object(stream_options));
    }

    /// Borrow the decoded fields for endpoint-specific augmentation.
    pub fn fields(&self) -> &Map<String, Value> {
        &self.fields
    }

    /// Serialize the override fields as a spliceable tail with the enclosing
    /// braces stripped, so callers can insert them into an existing object.
    /// Public so callers can pre-serialize a reusable tail once and feed it to
    /// the wire-parts body builder instead of re-serializing per dispatch.
    ///
    /// The error type is narrower than the runtime's `dataset::error::Result`:
    /// this crate must not know the dataset error taxonomy. The only failure is
    /// a `serde_json` encoding failure, and `DatasetError: From<serde_json::Error>`
    /// absorbs it at the runtime's `?`.
    pub fn inner_bytes(&self) -> serde_json::Result<Vec<u8>> {
        if self.fields.is_empty() {
            return Ok(Vec::new());
        }
        let encoded = serde_json::to_vec(&self.fields)?;
        debug_assert_eq!(encoded.first(), Some(&b'{'));
        debug_assert_eq!(encoded.last(), Some(&b'}'));
        Ok(encoded[1..encoded.len() - 1].to_vec())
    }
}

/// WebSocket application opcode selected by an endpoint dialect.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreparedWsOpcode {
    /// A UTF-8 text application message.
    Text,
    /// An opaque binary application message.
    Binary,
}

/// Logical role of one complete WebSocket application message.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreparedWsMessageRole {
    /// Request-scoped input that contributes to application-event timing.
    MeasuredInput,
    /// Session or protocol control message excluded from timing.
    Control,
    /// Terminal acknowledgement excluded from timing.
    TerminalAck,
}

/// One immutable complete application message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedWsMessage {
    opcode: PreparedWsOpcode,
    payload: Bytes,
    role: PreparedWsMessageRole,
}

impl PreparedWsMessage {
    /// Build an application message with the endpoint-selected opcode.
    pub fn new(opcode: PreparedWsOpcode, payload: Bytes, role: PreparedWsMessageRole) -> Self {
        Self {
            opcode,
            payload,
            role,
        }
    }

    /// Build a text application message.
    pub fn text(payload: Bytes, role: PreparedWsMessageRole) -> Self {
        Self::new(PreparedWsOpcode::Text, payload, role)
    }

    /// Return the endpoint-selected application opcode.
    pub fn opcode(&self) -> PreparedWsOpcode {
        self.opcode
    }

    /// Borrow the complete immutable message payload.
    pub fn payload(&self) -> &Bytes {
        &self.payload
    }

    /// Return how this message participates in request timing.
    pub fn role(&self) -> PreparedWsMessageRole {
        self.role
    }
}

/// Where the current authored turn's items sit in an endpoint message array,
/// plus the endpoint-assembled details a continuation rewrite must undo.
///
/// A Responses continuation ships only the newest authored turn — the oracle
/// renders `build_messages([turns[-1]])` — so the rewrite needs to know where
/// that turn begins. The flattened array cannot answer that on its own: an
/// authored assistant item inside the current row is indistinguishable from a
/// generated one in a prior row.
///
/// The two merge fields are set together, and only when the endpoint merged the
/// verbatim system prompt into the current turn's own leading item (the request
/// has a single authored turn that leads with a `role: system` item):
///
/// - A stored continuation ships [`unmerged_leading_item`](Self::unmerged_leading_item)
///   instead of the merged item. The oracle applies no merge prefix when the
///   chained history already holds the prompt, so keeping the merged item would
///   store the prompt twice.
/// - A continuation drops the user-context item the endpoint placed after the
///   merged item. The oracle omits `context_items` when chaining.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CurrentTurnBoundary {
    /// Number of the current turn's own items at the end of the message array.
    ///
    /// A continuation rewrite computes `start = input.len() - tail`. Recording
    /// the tail rather than an absolute start keeps the boundary correct when a
    /// reply splice expands to several items: the number of items the current
    /// turn contributes is fixed at compile time, while the number of items
    /// before it depends on how many wires each captured reply carries.
    pub tail: usize,
    /// The authored leading item before the endpoint merged the verbatim system
    /// prompt into it, when that item belongs to the current turn.
    pub unmerged_leading_item: Option<Bytes>,
    /// Whether a user-context item immediately follows the merged leading item.
    pub user_context_item: bool,
    /// Configured verbatim system prompt for this turn, whether or not an
    /// earlier turn merged it into an earlier item that newest-turn
    /// reduction removes; transports may also inherit it from the session's
    /// retained prompt. Continuation restores it as `instructions`, before
    /// the ordinary carrier merge, whenever the chained-onto response's stored
    /// history lacks the prompt, no `instructions` is authored, and the
    /// current turn kept no unmerged leading item; a live head whose stored
    /// history holds the prompt needs no restoration.
    pub historical_system_prompt: Option<Bytes>,
    /// Whether `input` was replaced verbatim by authored extras and therefore
    /// must not be reduced or rewritten during continuation.
    pub verbatim_input: bool,
}

impl CurrentTurnBoundary {
    /// A boundary retaining the trailing `tail` items with no merged leading item.
    pub fn new(tail: usize) -> Self {
        Self {
            tail,
            unmerged_leading_item: None,
            user_context_item: false,
            historical_system_prompt: None,
            verbatim_input: false,
        }
    }
}

/// Failure to serialize one prepared WebSocket operation for an artifact.
#[derive(Debug, thiserror::Error)]
pub enum PreparedWsArtifactError {
    /// A message declared as text does not contain UTF-8.
    #[error("websocket text application message is not UTF-8: {0}")]
    InvalidText(#[from] std::str::Utf8Error),
    /// The canonical artifact envelope could not be serialized.
    #[error("serializing websocket operation artifact: {0}")]
    Serialization(#[from] serde_json::Error),
}

/// Immutable, store-free application messages for one WebSocket operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedWsOperation {
    messages: Box<[PreparedWsMessage]>,
    http_sse_fallback_body: Option<Bytes>,
    input_projection: Option<Bytes>,
    current_turn_boundary: Option<CurrentTurnBoundary>,
    requires_affinity_state: bool,
}

impl PreparedWsOperation {
    /// Freeze application messages and an optional independently prepared HTTP/SSE body.
    pub fn new(
        messages: impl IntoIterator<Item = PreparedWsMessage>,
        http_sse_fallback_body: Option<Bytes>,
    ) -> Self {
        Self {
            messages: messages.into_iter().collect(),
            http_sse_fallback_body,
            input_projection: None,
            current_turn_boundary: None,
            requires_affinity_state: false,
        }
    }

    /// Retain the endpoint request body used for input extraction and counting.
    pub fn with_input_projection(mut self, input_projection: Bytes) -> Self {
        self.input_projection = Some(input_projection);
        self
    }

    /// Record how many trailing items of the operation's message array belong
    /// to the current turn, so a continuation rewrite keeps the authored
    /// current turn instead of inferring a boundary from the last
    /// assistant-shaped element.
    pub fn with_current_turn_boundary(mut self, boundary: CurrentTurnBoundary) -> Self {
        self.current_turn_boundary = Some(boundary);
        self
    }

    /// How many trailing items of the operation's message array belong to the
    /// current turn, when the endpoint recorded that provenance.
    pub fn current_turn_boundary(&self) -> Option<&CurrentTurnBoundary> {
        self.current_turn_boundary.as_ref()
    }

    /// Borrow the complete application messages in send order.
    pub fn messages(&self) -> &[PreparedWsMessage] {
        &self.messages
    }

    /// Borrow the equivalent HTTP/SSE request body when the dialect prepared one.
    pub fn http_sse_fallback_body(&self) -> Option<&Bytes> {
        self.http_sse_fallback_body.as_ref()
    }

    /// Borrow the endpoint request body used for input extraction and counting.
    pub fn input_projection(&self) -> Option<&Bytes> {
        self.input_projection.as_ref()
    }

    /// Mark that this operation contains only a continuation turn.
    pub fn requiring_affinity_state(mut self) -> Self {
        self.requires_affinity_state = true;
        self
    }

    /// Whether dispatch must use the logical session's affinity-bound socket.
    pub fn requires_affinity_state(&self) -> bool {
        self.requires_affinity_state
    }

    /// Replace the application messages while retaining operation metadata.
    pub fn with_messages(&self, messages: impl IntoIterator<Item = PreparedWsMessage>) -> Self {
        Self {
            messages: messages.into_iter().collect(),
            http_sse_fallback_body: self.http_sse_fallback_body.clone(),
            input_projection: self.input_projection.clone(),
            current_turn_boundary: self.current_turn_boundary.clone(),
            requires_affinity_state: self.requires_affinity_state,
        }
    }

    /// Serialize the complete ordered operation into the canonical artifact envelope.
    pub fn to_artifact_bytes(&self) -> std::result::Result<Bytes, PreparedWsArtifactError> {
        // Serialize straight from the messages: building an intermediate
        // `Value` tree copied every text payload into a `String` and then
        // serialized it a second time.
        let messages = self
            .messages
            .iter()
            .map(|message| {
                let opcode = match message.opcode {
                    PreparedWsOpcode::Text => "text",
                    PreparedWsOpcode::Binary => "binary",
                };
                let role = match message.role {
                    PreparedWsMessageRole::MeasuredInput => "measured_input",
                    PreparedWsMessageRole::Control => "control",
                    PreparedWsMessageRole::TerminalAck => "terminal_ack",
                };
                let payload = match message.opcode {
                    PreparedWsOpcode::Text => WsArtifactPayload::Text(
                        std::str::from_utf8(&message.payload)
                            .map_err(PreparedWsArtifactError::InvalidText)?,
                    ),
                    PreparedWsOpcode::Binary => {
                        WsArtifactPayload::Binary(STANDARD.encode(&message.payload))
                    }
                };
                Ok(WsArtifactMessage {
                    opcode,
                    role,
                    payload,
                })
            })
            .collect::<std::result::Result<Vec<_>, PreparedWsArtifactError>>()?;
        serde_json::to_vec(&WsArtifactEnvelope {
            transport: "websocket",
            messages: &messages,
        })
        .map(Bytes::from)
        .map_err(PreparedWsArtifactError::Serialization)
    }
}

/// Canonical artifact envelope for one WebSocket operation.
///
/// Declaration order is the serialized key order, and the artifact bytes are
/// contract-stable, so the field order must not change.
#[derive(Serialize)]
struct WsArtifactEnvelope<'a> {
    transport: &'static str,
    messages: &'a [WsArtifactMessage<'a>],
}

/// One application message inside the artifact envelope.
#[derive(Serialize)]
struct WsArtifactMessage<'a> {
    opcode: &'static str,
    role: &'static str,
    payload: WsArtifactPayload<'a>,
}

/// A message payload: text verbatim, binary base64-encoded.
#[derive(Serialize)]
#[serde(untagged)]
enum WsArtifactPayload<'a> {
    /// UTF-8 text, serialized as a JSON string without an intermediate copy.
    Text(&'a str),
    /// Binary payload, serialized as its base64 JSON string.
    Binary(String),
}

/// Persistent connection ownership required by a WebSocket dialect.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WebSocketConnectionModel {
    /// One correlated operation at a time on a reusable connection.
    TurnSerialized,
    /// Stateful bidirectional input and output on one affinity-owned connection.
    Duplex,
}

/// Registered event codec selected by a WebSocket endpoint binding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WebSocketDialect {
    /// Responses create/continuation events.
    Responses,
    /// Realtime conversation and audio-buffer events.
    Realtime,
}

/// How a WebSocket reply is bound to the operation that produced it.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WebSocketCorrelation {
    /// Inject `metadata._aiperf_ws_operation` and require the echo.
    #[default]
    Marker,
    /// Inject nothing; the first `response.created` on a socket owns the
    /// in-flight operation.
    None,
}

/// Closed capabilities consumed by the dialect-neutral WebSocket transport.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WebSocketCapabilities {
    /// Event codec for application messages.
    pub dialect: WebSocketDialect,
    /// Persistent connection ownership model.
    pub connection_model: WebSocketConnectionModel,
    /// Application opcode authored by this binding.
    pub application_opcode: PreparedWsOpcode,
    /// Whether a cached socket owns reusable server-side conversation state.
    pub has_affinity_state: bool,
    /// Whether a replay-safe full-history retry is supported before output.
    pub supports_full_history_replay: bool,
    /// Whether the endpoint prepares an equivalent HTTP/SSE operation.
    pub supports_http_sse_fallback: bool,
    /// Whether request-wide application-event lag metrics are meaningful.
    pub supports_round_trip_metrics: bool,
    /// How reply events are attributed to the operation that produced them.
    pub correlation: WebSocketCorrelation,
}

/// Request signing method for an endpoint.
///
/// Setting a signing method replaces bearer-token auth: `api_key` is ignored
/// when `auth_type` is set, on the inference path and on the readiness and
/// control-plane paths alike. The closed set supports AWS Signature Version 4
/// and explicit Messages bearer credentialing.
///
/// Signing intent is configuration: it may cross configuration and protocol-v2
/// boundaries. Credentials never do — they are resolved from the runtime
/// environment at the transport boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndpointAuthType {
    /// AWS Signature Version 4 request signing. Credentials are resolved from
    /// the runtime environment (the AWS SDK default chain, or the named
    /// profile when one is configured).
    Sigv4,
    /// Explicit bearer credentialing for the Messages dialect.
    Bearer,
}

impl EndpointAuthType {
    /// The canonical wire spelling, matching the serde representation.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Sigv4 => "sigv4",
            Self::Bearer => "bearer",
        }
    }
}

impl fmt::Display for EndpointAuthType {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which native endpoint fields may inherit process-global HTTP environment
/// defaults. Canonical authoring computes these from actual operation presence;
/// absence on a direct-wire endpoint means every explicit value is preserved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HttpEnvironmentDefaults {
    /// Inherit `AIPERF_HTTP_CONNECTION_LIMIT` when no endpoint limit was authored.
    pub connection_limit: bool,
    /// Inherit `AIPERF_HTTP_KEEPALIVE_TIMEOUT` when no endpoint timeout was authored.
    pub keepalive_timeout: bool,
    /// Allow `AIPERF_HTTP_FORCE_CLOSE` to select HTTP/1 when HTTP/2 was not authored.
    pub http2: bool,
}

impl HttpEnvironmentDefaults {
    /// Inherit every environment default covered by this record.
    pub const fn all() -> Self {
        Self {
            connection_limit: true,
            keepalive_timeout: true,
            http2: true,
        }
    }
}

/// SageMaker Runtime routing options (the oracle's `SageMakerConfig`).
///
/// Grouped rather than flattened onto the endpoint because they only apply to
/// the SageMaker transport. Presence on the typed endpoint configuration means
/// the run resolves to the SageMaker transport: `--sagemaker-endpoint-name`
/// implies it, and an explicit `transport: sagemaker` materializes the
/// (possibly empty) group, so the endpoint binding and the HTTP wire layer can
/// key every SageMaker behavior off this one carrier.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SageMakerRouting {
    /// Name of the SageMaker endpoint to invoke (the `/endpoints/{name}/`
    /// request path segment).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_name: Option<String>,
    /// SageMaker `TargetModel` value, for multi-model endpoints only; never
    /// derived from the model name and never sent on streaming requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_model: Option<String>,
    /// SageMaker `InferenceComponentName` to target, for endpoints hosting
    /// multiple inference components.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference_component_name: Option<String>,
    /// SageMaker production variant to pin every request to, bypassing the
    /// endpoint's traffic split.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_variant: Option<String>,
}

impl SageMakerRouting {
    /// Whether any routing field is set.
    pub fn is_empty(&self) -> bool {
        self.endpoint_name.is_none()
            && self.target_model.is_none()
            && self.inference_component_name.is_none()
            && self.target_variant.is_none()
    }
}

/// Why an endpoint URL is invalid.
///
/// The validity rule is shared by the Config-v2 cross-field validation pass
/// and the engine's endpoint configuration check. Returning a closed kind
/// lets each layer apply its own message policy — the config layer never
/// echoes the authored value (URLs may embed credentials), the engine's
/// diagnostics do — without the two drifting on what is accepted.
///
/// The `Display` text is the value-free rule statement, traced to the
/// oracle's `_validate_endpoint_boundaries` messages.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum EndpointUrlError {
    /// Leading or trailing whitespace (the URL parser would silently strip
    /// it, so it must be caught before parsing).
    #[error("has leading or trailing whitespace")]
    SurroundingWhitespace,
    /// A whitespace character anywhere in the URL.
    #[error("contains whitespace")]
    EmbeddedWhitespace,
    /// No scheme or no host (`http://:18765` has an empty host).
    #[error("is missing scheme or host; expected an http(s), ws(s), or grpc(s) URL")]
    MissingSchemeOrHost,
    /// A scheme outside the native set. The oracle accepts only
    /// `http`/`https`; the native set also supports `ws(s)` and `grpc(s)`.
    #[error("has an unsupported scheme; expected 'http', 'https', 'ws', 'wss', 'grpc', or 'grpcs'")]
    UnsupportedScheme(String),
    /// The port text itself is invalid (non-numeric or above 65535); the URL
    /// parser refuses it. Oracle: "has an invalid port".
    #[error("has an invalid port; ports must be integers in the range 1..65535")]
    InvalidPort,
    /// A parsed port outside 1..=65535. Only 0 survives the parser.
    #[error("has a port outside the valid range 1..65535")]
    PortOutOfRange(u16),
}

/// Validate one endpoint URL against the oracle's boundary rules
/// (`_validate_endpoint_boundaries`), widened to the
/// native scheme set.
///
/// The value is expected post-normalization (the CLI prepends `http://` at
/// lowering); a schemeless value fails as [`EndpointUrlError::MissingSchemeOrHost`].
pub fn validate_endpoint_url(raw: &str) -> Result<(), EndpointUrlError> {
    if raw != raw.trim() {
        return Err(EndpointUrlError::SurroundingWhitespace);
    }
    if raw.chars().any(char::is_whitespace) {
        return Err(EndpointUrlError::EmbeddedWhitespace);
    }
    let parsed = url::Url::parse(raw).map_err(|error| match error {
        url::ParseError::InvalidPort => EndpointUrlError::InvalidPort,
        _ => EndpointUrlError::MissingSchemeOrHost,
    })?;
    if !matches!(
        parsed.scheme(),
        "http" | "https" | "ws" | "wss" | "grpc" | "grpcs"
    ) {
        return Err(EndpointUrlError::UnsupportedScheme(
            parsed.scheme().to_owned(),
        ));
    }
    if parsed.host_str().is_none() {
        return Err(EndpointUrlError::MissingSchemeOrHost);
    }
    if let Some(port) = parsed.port()
        && port == 0
    {
        return Err(EndpointUrlError::PortOutOfRange(port));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_auth_type_wire_spelling_is_closed() {
        assert_eq!(
            serde_json::to_value(EndpointAuthType::Sigv4).unwrap(),
            serde_json::json!("sigv4")
        );
        for value in ["SIGV4", " Sigv4", "bedrock", "none"] {
            assert!(
                serde_json::from_value::<EndpointAuthType>(serde_json::json!(value)).is_err(),
                "auth_type {value:?} must not decode"
            );
        }
    }

    #[test]
    fn endpoint_url_rule_matches_the_oracle_boundaries() {
        for accepted in [
            "http://localhost:8000",
            "http://host",
            "https://host:443/v1/chat/completions",
            "http://user:secret@host:8000",
            "ws://host:8000",
            "grpc://host:8000",
        ] {
            assert_eq!(validate_endpoint_url(accepted), Ok(()), "{accepted}");
        }
        for (rejected, expected) in [
            ("  http://h", EndpointUrlError::SurroundingWhitespace),
            ("http://h\n", EndpointUrlError::SurroundingWhitespace),
            ("http://h/a b", EndpointUrlError::EmbeddedWhitespace),
            // The WHATWG parser reads a schemeless value's prefix as the
            // scheme; the rejection names that, matching the engine's
            // long-standing message.
            (
                "localhost:8000",
                EndpointUrlError::UnsupportedScheme("localhost".into()),
            ),
            ("http://:18765", EndpointUrlError::MissingSchemeOrHost),
            (
                "ftp://host:21",
                EndpointUrlError::UnsupportedScheme("ftp".into()),
            ),
            ("http://host:0", EndpointUrlError::PortOutOfRange(0)),
            ("http://host:99999", EndpointUrlError::InvalidPort),
            ("http://host:abc", EndpointUrlError::InvalidPort),
        ] {
            assert_eq!(validate_endpoint_url(rejected), Err(expected), "{rejected}");
        }
    }
}
