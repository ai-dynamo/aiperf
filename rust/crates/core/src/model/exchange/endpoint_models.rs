// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint response values a transport observes on the wire.
//!
//! These are the pure-data half of `aiperf-engine`'s endpoint plane: the
//! decoded server response, the per-request arrival record, the parsed response
//! shapes, and the dense worker-local binding key. A transport plugin decodes
//! into them and hands them back, so they are boundary-owned by construction.
//!
//! The formatting and parsing machinery that produces them stays runtime-owned:
//! it closes over the segment store, the endpoint registry, and the authored
//! dialect implementations, none of which belong on the plugin boundary.

use std::borrow::Cow;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Dense worker-local endpoint binding key carried by scheduled turns.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(transparent)]
pub struct EndpointKey(u32);

impl EndpointKey {
    /// Rehydrate a dense key carried over an authenticated execution channel.
    ///
    /// The receiving worker must still resolve the key through its own prepared
    /// endpoint table, which rejects out-of-range values.
    pub const fn from_index(index: u32) -> Self {
        Self(index)
    }

    /// Return the worker-local vector index.
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// Decoded server response with a performance timestamp.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServerResponse {
    /// Performance timestamp in nanoseconds.
    pub perf_ns: u64,
    /// Decoded JSON body, if JSON parsing succeeded.
    pub json: Option<Value>,
    /// Raw text body, if retained.
    pub raw: Option<String>,
}

impl ServerResponse {
    /// Construct a JSON response fixture.
    pub fn from_json(perf_ns: u64, value: Value) -> Self {
        Self {
            perf_ns,
            json: Some(value),
            raw: None,
        }
    }
}

/// All responses observed for one request.
#[derive(Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RequestRecord {
    /// Response chunks or full responses in arrival order.
    pub responses: Vec<ServerResponse>,
}

impl fmt::Debug for RequestRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RequestRecord")
            .field("response_count", &self.responses.len())
            .finish()
    }
}

#[cfg(test)]
mod request_record_tests {
    use super::*;

    #[test]
    fn debug_counts_responses_without_raw_bodies() {
        let record = RequestRecord {
            responses: vec![ServerResponse {
                perf_ns: 1,
                json: None,
                raw: Some("fake-canary".to_owned()),
            }],
        };
        let debug = format!("{record:?}");
        assert!(debug.contains("response_count: 1"), "{debug}");
        assert!(!debug.contains("fake-canary"), "{debug}");
    }
}

/// One embedding vector in the representation returned by its provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingVector {
    /// Numeric coordinates, serialized as the original array.
    Floats(Vec<f64>),
    /// A whole provider string retained opaquely, including content that would
    /// fail base64 decoding. The variant identifies the provider shape, not a
    /// validity guarantee.
    Base64(String),
}

impl From<Vec<f64>> for EmbeddingVector {
    fn from(vector: Vec<f64>) -> Self {
        Self::Floats(vector)
    }
}

/// Parsed endpoint response data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseData {
    /// Text response.
    Text { text: String },
    /// Exact generated token IDs returned by a token-native endpoint.
    TokenIds { token_ids: Vec<u32> },
    /// Reasoning response, optionally with normal content.
    Reasoning {
        content: Option<String>,
        reasoning: String,
    },
    /// Tool-call response, optionally with normal content.
    ToolCall {
        tool_call_text: String,
        content: Option<String>,
    },
    /// Embedding vectors.
    Embeddings { embeddings: Vec<EmbeddingVector> },
    /// Ranking result objects.
    Rankings { rankings: Vec<Value> },
    /// Image-retrieval result value, carried as the provider returned it.
    ///
    /// The documented shape is an array of result objects, but the oracle
    /// accepts any truthy `data` value, so this stays untyped rather than
    /// discarding a provider response the reference implementation keeps.
    ImageRetrieval { data: Value },
    /// Generated or edited images and their response metadata.
    Images(ImageResponseData),
    /// Synthesized audio and its output geometry.
    Audio(AudioResponseData),
    /// Async video-job state.
    Video(Box<VideoResponseData>),
}

/// Classification of a parsed response frame.
///
/// Classified at exactly one site ([`ResponseData::classify`]) so every
/// consumer reads the same answer rather than re-deriving it from the
/// raw fields (which disagreed across `has_token_output`,
/// `reduce_parsed_response`'s internal branch, and the sink's carried-content
/// return).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameKind {
    /// Frame carries generated tokens (text, reasoning, tool calls, token IDs).
    TokenEmission,
    /// Frame carries non-token content (embeddings, rankings, images, etc.)
    /// or an empty text frame.
    Metadata,
    /// No data field — usage-only or control frame.
    Null,
}

impl ResponseData {
    /// Return the generated text counted for output-length metrics.
    pub fn get_text(&self) -> String {
        match self {
            Self::Text { text } => text.clone(),
            Self::TokenIds { .. } => String::new(),
            Self::Reasoning { content, reasoning } => {
                let mut out = reasoning.clone();
                if let Some(content) = content {
                    out.push_str(content);
                }
                out
            }
            Self::ToolCall {
                tool_call_text,
                content,
            } => {
                let mut out = content.clone().unwrap_or_default();
                out.push_str(tool_call_text);
                out
            }
            Self::Embeddings { .. }
            | Self::Rankings { .. }
            | Self::ImageRetrieval { .. }
            | Self::Images(_)
            | Self::Audio(_)
            | Self::Video(_) => String::new(),
        }
    }

    /// Borrowing form of [`Self::get_text`] that avoids cloning when the text is
    /// a single owned field. Combined-field variants (reasoning+content,
    /// tool-call+content) still allocate the concatenation.
    pub fn get_text_cow(&self) -> Cow<'_, str> {
        match self {
            Self::Text { text } => Cow::Borrowed(text),
            Self::TokenIds { .. } => Cow::Borrowed(""),
            Self::Reasoning { content, reasoning } => match content {
                Some(content) => Cow::Owned(format!("{reasoning}{content}")),
                None => Cow::Borrowed(reasoning),
            },
            Self::ToolCall {
                tool_call_text,
                content,
            } => match content {
                Some(content) => Cow::Owned(format!("{content}{tool_call_text}")),
                None => Cow::Borrowed(tool_call_text),
            },
            Self::Embeddings { .. }
            | Self::Rankings { .. }
            | Self::ImageRetrieval { .. }
            | Self::Images(_)
            | Self::Audio(_)
            | Self::Video(_) => Cow::Borrowed(""),
        }
    }

    /// Classify this frame's role exactly once; every consumer reads this
    /// rather than re-deriving from raw fields.
    pub fn classify(&self) -> FrameKind {
        match self {
            Self::Text { text } if !text.is_empty() => FrameKind::TokenEmission,
            Self::TokenIds { token_ids } if !token_ids.is_empty() => FrameKind::TokenEmission,
            Self::Reasoning { content, reasoning }
                if !reasoning.is_empty() || content.as_ref().is_some_and(|t| !t.is_empty()) =>
            {
                FrameKind::TokenEmission
            }
            Self::ToolCall {
                tool_call_text,
                content,
            } if !tool_call_text.is_empty() || content.as_ref().is_some_and(|t| !t.is_empty()) => {
                FrameKind::TokenEmission
            }
            Self::Text { .. }
            | Self::TokenIds { .. }
            | Self::Reasoning { .. }
            | Self::ToolCall { .. } => FrameKind::Metadata,
            Self::Embeddings { .. }
            | Self::Rankings { .. }
            | Self::ImageRetrieval { .. }
            | Self::Images(_)
            | Self::Audio(_)
            | Self::Video(_) => FrameKind::Metadata,
        }
    }

    /// Whether this value carries a generated token output even when it has no text.
    pub fn has_token_output(&self) -> bool {
        self.classify() == FrameKind::TokenEmission
    }

    /// Whether this frame is an explicitly-empty content or reasoning frame
    /// retained under the chat `allow_empty_content` opt-in.
    ///
    /// Such a frame carries no tokens and is not a first output token, but its
    /// arrival still anchors the shared response timeline (TTFT/TTST/ICL and
    /// request latency), matching the oracle's `content_responses`.
    ///
    /// Emptiness is judged on the frame's combined text, as the oracle's
    /// `content_responses` rule does: a reasoning frame whose reasoning is
    /// empty but whose content is not is token-bearing, not empty.
    pub fn is_explicit_empty_content(&self) -> bool {
        match self {
            Self::Text { text } => text.is_empty(),
            Self::Reasoning { content, reasoning } => {
                reasoning.is_empty() && content.as_ref().is_none_or(|text| text.is_empty())
            }
            _ => false,
        }
    }

    /// Return the exact output-token count when the response is token-native.
    pub fn raw_token_count(&self) -> Option<u64> {
        match self {
            Self::TokenIds { token_ids } => u64::try_from(token_ids.len()).ok(),
            _ => None,
        }
    }
}

/// Synthesized-audio response data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioResponseData {
    /// Raw audio bytes returned by the service.
    pub audio_bytes: Vec<u8>,
    /// Output sample rate in hertz.
    pub sample_rate_hz: u32,
    /// Riva audio encoding name.
    pub encoding: String,
    /// Derived duration for mono 16-bit linear PCM, when computable.
    pub duration_ms: Option<f64>,
}

/// One generated-image item returned by image generation or edit endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ImageDataItem {
    /// Provider-hosted image URL.
    pub url: Option<String>,
    /// Base64-encoded image body.
    pub b64_json: Option<String>,
    /// Provider-revised prompt.
    pub revised_prompt: Option<String>,
    /// Streaming partial-image index.
    pub partial_image_index: Option<u64>,
}

/// Generated-image response data shared by image generation and edit.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ImageResponseData {
    /// Generated image items in provider order.
    pub images: Vec<ImageDataItem>,
    /// Provider-reported image dimensions.
    pub size: Option<String>,
    /// Provider-reported quality setting.
    pub quality: Option<String>,
    /// Provider-reported output format.
    pub output_format: Option<String>,
    /// Provider-reported background setting.
    pub background: Option<String>,
}

/// Async video-job state returned by submission and polling responses.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct VideoResponseData {
    /// Unique video job identifier.
    pub video_id: Option<String>,
    /// Provider object discriminator.
    pub object: Option<String>,
    /// Current job status.
    pub status: Option<String>,
    /// Completion percentage or provider progress scalar.
    pub progress: Option<Value>,
    /// Completed video content URL.
    pub url: Option<String>,
    /// Requested video dimensions.
    pub size: Option<String>,
    /// Requested video duration.
    pub seconds: Option<Value>,
    /// Provider quality setting.
    pub quality: Option<String>,
    /// Model used for generation.
    pub model: Option<String>,
    /// Provider creation timestamp.
    pub created_at: Option<Value>,
    /// Provider completion timestamp.
    pub completed_at: Option<Value>,
    /// Provider expiry timestamp.
    pub expires_at: Option<Value>,
    /// Server-reported inference duration in seconds.
    pub inference_time_s: Option<f64>,
    /// Server-reported peak memory in MiB.
    pub peak_memory_mb: Option<f64>,
    /// Provider error object or scalar.
    pub error: Option<Value>,
}

/// Parsed response plus optional provider usage.
///
/// [`Default`] exists so the many literal construction sites across the
/// endpoint implementations can elide the diagnostic-only tail fields. Always
/// name `perf_ns` explicitly: a defaulted zero timestamp is a silently wrong
/// measurement no type check catches.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ParsedResponse {
    /// Performance timestamp in nanoseconds.
    pub perf_ns: u64,
    /// Parsed response data, absent for usage-only streaming frames.
    pub data: Option<ResponseData>,
    /// Provider usage object.
    pub usage: Option<Value>,
    /// RAG source objects, when supplied by the endpoint.
    #[serde(default)]
    pub sources: Option<Value>,
    /// Delta output token IDs echoed by an endpoint honoring `return_token_ids`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_token_ids: Option<Vec<u32>>,
    /// Prompt token IDs, sent once (first streaming chunk or the full response).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_token_ids: Option<Vec<u32>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_empty_content_uses_the_combined_text_rule() {
        // The oracle judges emptiness on a frame's combined text. A reasoning
        // frame with empty reasoning but nonempty content carries tokens, so it
        // is not an explicitly-empty content frame.
        let token_bearing = ResponseData::Reasoning {
            content: Some("visible".into()),
            reasoning: String::new(),
        };
        assert!(!token_bearing.is_explicit_empty_content());
        assert!(token_bearing.has_token_output());

        let empty = ResponseData::Reasoning {
            content: Some(String::new()),
            reasoning: String::new(),
        };
        assert!(empty.is_explicit_empty_content());
        assert!(!empty.has_token_output());

        let absent_content = ResponseData::Reasoning {
            content: None,
            reasoning: String::new(),
        };
        assert!(absent_content.is_explicit_empty_content());

        assert!(
            ResponseData::Text {
                text: String::new()
            }
            .is_explicit_empty_content()
        );
        assert!(!ResponseData::Text { text: "x".into() }.is_explicit_empty_content());
    }
}
