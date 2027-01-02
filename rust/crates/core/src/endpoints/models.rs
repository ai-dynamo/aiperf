// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared endpoint request, response, and error models.

use crate::model::exchange::credit::CreditPhase;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use smallvec::SmallVec;

use crate::endpoints::config::EndpointConfig;

/// Result type returned by endpoint operations.
pub type EndpointResult<T> = Result<T, EndpointError>;

/// Endpoint formatting, parsing, and validation errors.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EndpointError {
    /// A request shape is incompatible with the selected endpoint.
    #[error("invalid endpoint request: {0}")]
    InvalidRequest(String),
    /// An endpoint configuration value is invalid.
    #[error("invalid endpoint config: {0}")]
    InvalidConfig(String),
    /// A response shape is hard-invalid for this endpoint.
    #[error("invalid endpoint response: {0}")]
    InvalidResponse(String),
    /// A hard-invalid response with a value-free, producer-observed condition.
    /// Its display preserves the ordinary native response diagnostic.
    #[error("invalid endpoint response: {message}")]
    ObservedInvalidResponse {
        /// Native diagnostic, independent of selected artifact vocabulary.
        message: String,
        /// Semantic observation made by the endpoint guard itself.
        observation: crate::model::exchange::measure::error::ResponseErrorObservation,
    },
    /// Request serialization failed. The rendered error keeps this type
    /// cloneable and comparable.
    #[error("endpoint body serialization error: {0}")]
    Serialization(String),
}

impl From<serde_json::Error> for EndpointError {
    fn from(value: serde_json::Error) -> Self {
        Self::Serialization(value.to_string())
    }
}

/// The selected endpoint and primary model for a request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEndpoint {
    /// Primary model name used unless a turn overrides it.
    pub primary_model_name: String,
    /// Endpoint configuration.
    pub endpoint: EndpointConfig,
}

/// Text, image, audio, or video contents carried by a turn.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Media {
    /// Optional media field name.
    pub name: String,
    /// Batched content strings.
    pub contents: Vec<String>,
    /// Image-only, vLLM-extension cache UUIDs aligned 1:1 with `contents`.
    /// Opaque IDs that let the server reuse a cached processed image
    /// embedding across requests. Empty when unused; when set, always the
    /// same length as `contents` (validated at load time). Authored UUIDs
    /// pass through on the chat endpoint even when their paired content is
    /// empty (a cache-only reference); `--uuid-and-strip` additionally
    /// blanks content the loader has observed repeated within a session.
    #[serde(default)]
    pub uuids: Vec<String>,
}

impl Media {
    /// Construct an unnamed media item.
    pub fn new(contents: impl Into<Vec<String>>) -> Self {
        Self {
            name: String::new(),
            contents: contents.into(),
            uuids: Vec::new(),
        }
    }
}

/// A single workload turn.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Turn {
    /// Optional model override for this turn.
    pub model: Option<String>,
    /// Optional role; synthetic messages default to `user`.
    pub role: Option<String>,
    /// Optional generation cap.
    pub max_tokens: Option<u32>,
    /// Exact validated input token IDs for a token-native endpoint.
    #[serde(default)]
    pub raw_token_ids: Option<Vec<u32>>,
    /// Pre-serialized `[id0,id1,…]` wire bytes for token-native dispatch.
    /// Derived from `raw_token_ids` at resolve time; never serialized.
    #[serde(skip)]
    pub raw_token_ids_wire: Option<Bytes>,
    /// Preformatted OpenAI-compatible messages spliced verbatim when present;
    /// an explicit empty list is a no-op delta.
    pub raw_messages: Option<Vec<Value>>,
    /// Preformatted OpenAI-compatible tools.
    pub raw_tools: Option<Vec<Value>>,
    /// Preformatted vendor-shaped top-level system content blocks.
    pub raw_system: Option<Vec<Value>>,
    /// Text items.
    pub texts: Vec<Media>,
    /// Image items.
    pub images: Vec<Media>,
    /// Audio items.
    pub audios: Vec<Media>,
    /// Video items.
    pub videos: Vec<Media>,
    /// Per-turn extra body fields merged after endpoint extras.
    pub extra_body: Option<Map<String, Value>>,
    /// Prebuilt raw request body used by the raw endpoint reconstruction path.
    pub raw_payload: Option<Value>,
    /// Message wires serialized at load and spliced verbatim at dispatch; never
    /// serialized as part of the turn.
    #[serde(skip)]
    pub lowered: Option<SmallVec<[Bytes; 1]>>,
    /// Source provenance for lowered structured text; raw message parts keep their own edges.
    #[serde(skip)]
    pub lowered_from_text: bool,
    /// Whether this turn is one authored message of a split snapshot.
    ///
    /// `split_snapshot` in the dataset gives every authored message its own
    /// turn so a snapshot can be diffed message by message. The Responses
    /// formatter treats the trailing contiguous run of these pieces as the
    /// current authored extension, so a continuation tail covers every item of
    /// the extension rather than only the last piece. Rendering is unaffected;
    /// the flag only delimits the extension. Never serialized.
    #[serde(skip)]
    pub split_piece: bool,
    /// Responses API `generate` field: `Some(false)` suppresses inference for
    /// a prewarm turn that only establishes session state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generate: Option<bool>,
}

/// Full request context consumed by endpoint formatters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestInfo {
    /// Selected model endpoint.
    pub model_endpoint: ModelEndpoint,
    /// Turns in this dispatch.
    pub turns: Vec<Turn>,
    /// Optional shared system message.
    pub system_message: Option<String>,
    /// Optional per-conversation user context message.
    pub user_context_message: Option<String>,
    /// Credit phase.
    pub credit_phase: CreditPhase,
    /// Optional request correlation identifier exposed to templates.
    #[serde(default)]
    pub x_request_id: Option<String>,
    /// Optional session correlation identifier exposed to templates.
    #[serde(default)]
    pub x_correlation_id: Option<String>,
    /// Optional authored conversation identifier exposed to templates.
    #[serde(default)]
    pub conversation_id: Option<String>,
}

// `ServerResponse`, `RequestRecord`, `ResponseData`, and the media response
// shapes it carries are boundary-owned: a transport plugin decodes into them.
// Re-exported here so every existing `crate::*` path resolves.
pub(crate) use crate::model::exchange::endpoint_models::AudioResponseData;
pub(crate) use crate::model::exchange::endpoint_models::ImageDataItem;
pub(crate) use crate::model::exchange::endpoint_models::ImageResponseData;
pub(crate) use crate::model::exchange::endpoint_models::ParsedResponse;
pub(crate) use crate::model::exchange::endpoint_models::RequestRecord;
pub(crate) use crate::model::exchange::endpoint_models::ResponseData;
pub(crate) use crate::model::exchange::endpoint_models::ServerResponse;
pub(crate) use crate::model::exchange::endpoint_models::VideoResponseData;
/// Payload input extraction result for input token and media accounting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedPayload {
    /// Requested sequence count (`n` times batched completions prompts); absent
    /// or non-integer `n` defaults to one.
    #[serde(default = "default_num_choices")]
    pub num_choices: u64,
    /// Bare text strings to tokenize.
    pub texts: Vec<String>,
    /// Tool-derived strings counted separately by chat-template tokenization.
    pub tool_texts: Vec<String>,
    /// Number of image content parts.
    pub image_count: u32,
    /// Whether [`image_count`](Self::image_count) is this dialect's authoritative
    /// answer for the body it was extracted from, as opposed to no information.
    ///
    /// The two are not the same and must not be conflated: an extractor that
    /// walked the body's item array and found no image part establishes an exact
    /// zero, while one whose dialect carries images somewhere no wire walk can
    /// see (image edit posts them as multipart form data) establishes nothing and
    /// leaves its caller to find the count elsewhere.
    pub owns_image_count: bool,
    /// Number of audio content parts.
    pub audio_count: u32,
    /// Number of video content parts.
    pub video_count: u32,
    /// Token count contributed by pre-tokenized token-id lists.
    pub pretokenised_token_count: u64,
    /// String-role message view, including replayed tool metadata, for chat templates.
    pub messages: Option<Vec<Value>>,
}

fn default_num_choices() -> u64 {
    1
}

impl Default for ExtractedPayload {
    fn default() -> Self {
        Self {
            num_choices: 1,
            texts: Vec::new(),
            tool_texts: Vec::new(),
            image_count: 0,
            owns_image_count: false,
            audio_count: 0,
            video_count: 0,
            pretokenised_token_count: 0,
            messages: None,
        }
    }
}
