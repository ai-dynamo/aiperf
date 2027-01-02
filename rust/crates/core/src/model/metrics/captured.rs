// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-request capture retained beside native metric ingestion.
//!
//! The capture side fills these records; the per-record, selected-output,
//! raw and `inputs.json` artifact writers and every live consumer read them.

use uuid::Uuid;

use crate::model::exchange::measure::{RequestRecord, Response};
use crate::model::metrics::RecordIngest;

/// Identity retained beside a native metric ingestion record.
#[derive(Clone, Debug)]
pub struct CapturedRecord {
    pub uuid: Uuid,
    pub x_correlation_id: String,
    pub output: CapturedModelOutput,
    pub raw: Option<CapturedHttpExchange>,
    pub ingest: RecordIngest,
}

impl CapturedRecord {
    /// Logical retained payload bytes for output-backlog diagnostics, not RSS.
    /// Counts each queued reference's text/body lengths, including selected-only
    /// text and retained error-body/diagnostic messages, even when allocations
    /// are shared. Counts owned diagnostic copies separately; excludes allocator
    /// capacity, other metric/trace metadata, headers, and container overhead.
    #[must_use]
    pub fn retained_payload_bytes(&self) -> usize {
        let text_len = |text: &Option<String>| text.as_ref().map_or(0, String::len);
        let mut bytes = text_len(&self.output.response_text)
            .saturating_add(text_len(&self.output.reasoning_text))
            .saturating_add(text_len(&self.output.selected_response_text))
            .saturating_add(self.output.output_token_ids.as_ref().map_or(0, |ids| {
                ids.len().saturating_mul(std::mem::size_of::<u32>())
            }))
            .saturating_add(
                self.ingest
                    .error_details
                    .as_ref()
                    .map_or(0, |error| error.message.len()),
            );
        if let Some(raw) = &self.raw {
            bytes = bytes.saturating_add(raw.retained_payload_bytes());
        }
        bytes
    }
}

impl CapturedHttpExchange {
    /// Logical retained raw bodies and diagnostics, excluding headers, trace
    /// metadata, allocator capacity and container overhead.
    #[must_use]
    pub fn retained_payload_bytes(&self) -> usize {
        let raw = self;
        let mut bytes = raw
            .request_payload
            .len()
            .saturating_add(
                raw.record
                    .error
                    .as_ref()
                    .map_or(0, |error| error.message.len()),
            )
            .saturating_add(
                raw.record
                    .cleanup_error
                    .as_ref()
                    .map_or(0, |error| error.message.len()),
            );
        for response in &raw.record.responses {
            bytes = bytes.saturating_add(match response {
                Response::Sse(message) => message.packets.iter().fold(0usize, |sum, field| {
                    sum.saturating_add(field.value.as_ref().map_or(0, String::len))
                }),
                Response::AwsEventStream(message) => {
                    message.line.len().saturating_add(message.raw_line.len())
                }
                Response::Text(response) => response.text.len().saturating_add(response.body.len()),
                Response::Binary(response) => response.raw_bytes.len(),
            });
        }
        bytes
    }
}

/// Endpoint-normalized text retained for processed-output artifacts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CapturedModelOutput {
    /// User-visible assistant content, excluding provider reasoning.
    pub response_text: Option<String>,
    /// Provider-emitted reasoning content, when exposed separately.
    pub reasoning_text: Option<String>,
    /// Exact generated token IDs, for token-native endpoints that return them
    /// (for example `vllm_generate`). Absent for text-only endpoints.
    pub output_token_ids: Option<Vec<u32>>,
    /// Previous physical request in a same-conversation transient retry chain.
    pub retry_of: Option<Uuid>,
    /// Authorized selected-output text, consumed at the terminal spool join.
    /// Native capture never populates this extra per-frame concatenation.
    selected_response_text: Option<String>,
    /// Visible assistant content only (no reasoning), for replay artifacts.
    pub content_text: Option<String>,
    /// Complete reply facts retained only for a request-only replay call,
    /// whose artifacts compare the live reply with the recorded one.
    pub replay_reply: Option<Box<CapturedReplayReply>>,
}

/// The live reply of one request-only replay call, as the endpoint
/// reassembled it, retained for the `request-replay/results.jsonl` artifact.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CapturedReplayReply {
    /// Reassembled assistant message, including tool calls.
    pub assistant_message: Option<serde_json::Value>,
    /// Endpoint-normalized finish reason.
    pub finish_reason: Option<String>,
    /// Provider response identifier.
    pub response_id: Option<String>,
    /// Visible assistant content only (no reasoning), for replay artifacts.
    pub content_text: Option<String>,
}

impl CapturedModelOutput {
    /// Capture one response's output text the way Python's `outputs.json`
    /// does: `response_text` is the per-frame concatenation of each frame's
    /// `get_text()`, with no separator. The separately accumulated provider
    /// reasoning stays in `reasoning_text`, a Rust-only extra that never alters
    /// the Python-defined fields.
    pub fn from_parts(flattened_text: &str, reasoning_text: Option<&str>) -> Self {
        Self {
            response_text: non_empty_text(flattened_text),
            reasoning_text: reasoning_text.and_then(non_empty_text),
            output_token_ids: None,
            retry_of: None,
            selected_response_text: None,
            content_text: None,
            replay_reply: None,
        }
    }

    /// Retain original per-frame text only after the runtime established both
    /// selected outputs enablement and existing content-retention authority.
    /// Call before terminal spooling, not from native or disabled-output paths.
    pub fn retain_selected_response_text(&mut self, flattened_text: &str) {
        self.selected_response_text = non_empty_text(flattened_text);
    }

    /// Authorized selected-output text retained by
    /// [`Self::retain_selected_response_text`], if any.
    #[must_use]
    pub fn selected_response_text(&self) -> Option<&str> {
        self.selected_response_text.as_deref()
    }

    /// Consume the retained selected-output text at the terminal spool join.
    pub fn take_selected_response_text(&mut self) -> Option<String> {
        self.selected_response_text.take()
    }

    /// Move selected-only text into a terminal snapshot without cloning it.
    /// The retained/native copy keeps its visible/reasoning contract only.
    pub fn take_selected_capture(&mut self) -> Self {
        let selected_response_text = self.selected_response_text.take();
        let mut snapshot = self.clone();
        snapshot.selected_response_text = selected_response_text;
        snapshot
    }

    /// Attach the endpoint's exact generated token IDs. An empty slice is
    /// retained as absent so a token-native endpoint that returned nothing is
    /// indistinguishable from a text-only endpoint at the artifact boundary.
    #[must_use]
    pub fn with_output_token_ids(mut self, output_token_ids: Option<&[u32]>) -> Self {
        self.output_token_ids = output_token_ids
            .filter(|ids| !ids.is_empty())
            .map(<[u32]>::to_vec);
        self
    }
}

fn non_empty_text(text: &str) -> Option<String> {
    (!text.is_empty()).then(|| text.to_string())
}

/// Exact HTTP facts retained only when Config v2 requests raw artifacts.
#[derive(Clone, Debug)]
pub struct CapturedHttpExchange {
    /// Canonical JSON payload before multipart/media transport preparation.
    /// A shared `Bytes` handle: on the prebuilt-body fast path this refcounts the
    /// immutable body buffer, so retaining a raw exchange never copies it.
    pub request_payload: bytes::Bytes,
    /// Exact terminal transport record.
    pub record: RequestRecord,
}

/// One dataset session and its per-turn formatted request payloads.
///
/// This is the source for the `inputs.json` `{session_id, payloads[]}` shape.
/// The runner retains each exact canonical request body (deduplicated per
/// `(conversation_id, turn_index)`) and serializes them here without a
/// decode-then-encode round-trip.
#[derive(Clone, Debug)]
pub struct InputSession {
    /// Conversation/session identity.
    pub session_id: String,
    /// One canonical request body per turn, ordered by turn index. Held as a
    /// shared `Bytes` handle (a refcount to the immutable prebuilt body), so
    /// retaining inputs.json data never copies a multi-MB body; each is
    /// validated as a borrowed [`serde_json::value::RawValue`] once, at write time, and re-indented
    /// from its own bytes.
    pub payloads: Vec<bytes::Bytes>,
}
