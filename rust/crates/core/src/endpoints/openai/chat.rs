// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::endpoints::chat_chunk::{ChatChoice, ChatChunk, Delta, SglExtShape};
use crate::endpoints::contract::{merge_extra, prepared_effective_model};
use crate::model::exchange::measure::CaptureOverflowKind;
use crate::model::exchange::measure::ChatCapture;
use crate::model::exchange::measure::DispatchFailure;
use crate::model::exchange::measure::FinishReason;
use crate::model::exchange::wire::ChatMessage;
use crate::model::exchange::wire::ChatRole;
use crate::model::exchange::wire::ToolCallFunction;
use crate::model::exchange::wire::ToolCallId;
use crate::model::exchange::wire::ToolCallKind;
use crate::model::exchange::wire::ToolCallWire;
use std::num::NonZeroU32;

const MAX_CHAT_TOOL_CALLS: usize = 32;
const MAX_CHAT_FRAMES: usize = 4096;
const MAX_CHAT_IDENTIFIER_BYTES: usize = 256;

/// Counts the bytes a `serde_json` encode would emit, retaining none of them.
///
/// A frame's serialized length is an envelope check, not a payload: measuring it
/// with `to_vec` allocated a throwaway copy of every frame.
#[derive(Default)]
struct EncodedByteCounter(usize);

impl std::io::Write for EncodedByteCounter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A validated Chat assistant response, ready to append to a live conversation.
#[derive(Clone, PartialEq)]
pub struct ChatToolCallResponse {
    /// Assistant message with provider-authored tool IDs and JSON argument strings.
    pub message: Value,
    /// The terminal Chat choice's finish reason (`stop` or `tool_calls`).
    pub finish_reason: String,
}

impl std::fmt::Debug for ChatToolCallResponse {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ChatToolCallResponse")
            .field("finish_reason", &self.finish_reason)
            .finish_non_exhaustive()
    }
}

#[derive(Default)]
struct PendingToolCall {
    id: Option<String>,
    name: String,
    arguments: String,
    has_type: bool,
    has_name: bool,
    has_arguments: bool,
}

// The lookup index lives inside charged slots, not an opaque map allocation.
// Physical storage grows by call count, never by a provider-authored index.
struct IndexedToolCall {
    index: usize,
    pending: PendingToolCall,
    left: Option<usize>,
    right: Option<usize>,
    height: u8,
}

fn call_height(calls: &[IndexedToolCall], root: Option<usize>) -> u8 {
    root.map_or(0, |root| calls[root].height)
}

fn update_call_height(calls: &mut [IndexedToolCall], root: usize) {
    calls[root].height =
        1 + call_height(calls, calls[root].left).max(call_height(calls, calls[root].right));
}

fn rotate_call_left(calls: &mut [IndexedToolCall], root: usize, right: usize) -> usize {
    calls[root].right = calls[right].left;
    calls[right].left = Some(root);
    update_call_height(calls, root);
    update_call_height(calls, right);
    right
}

fn rotate_call_right(calls: &mut [IndexedToolCall], root: usize, left: usize) -> usize {
    calls[root].left = calls[left].right;
    calls[left].right = Some(root);
    update_call_height(calls, root);
    update_call_height(calls, left);
    left
}

fn insert_call_index(calls: &mut [IndexedToolCall], root: Option<usize>, added: usize) -> usize {
    let Some(root) = root else {
        return added;
    };
    if calls[added].index < calls[root].index {
        let child = calls[root].left;
        let left = insert_call_index(calls, child, added);
        calls[root].left = Some(left);
    } else {
        let child = calls[root].right;
        let right = insert_call_index(calls, child, added);
        calls[root].right = Some(right);
    }
    update_call_height(calls, root);
    let left_height = call_height(calls, calls[root].left);
    let right_height = call_height(calls, calls[root].right);
    if left_height > right_height + 1 {
        // A positive left height proves the child exists.
        if let Some(mut left) = calls[root].left {
            if calls[added].index > calls[left].index
                && let Some(right) = calls[left].right
            {
                left = rotate_call_left(calls, left, right);
                calls[root].left = Some(left);
            }
            return rotate_call_right(calls, root, left);
        }
    } else if right_height > left_height + 1
        && let Some(mut right) = calls[root].right
    {
        if calls[added].index < calls[right].index
            && let Some(left) = calls[right].left
        {
            right = rotate_call_right(calls, right, left);
            calls[root].right = Some(right);
        }
        return rotate_call_left(calls, root, right);
    }
    root
}

/// Bounded, fail-closed assembler for one OpenAI Chat response's decoded JSON frames.
///
/// Feed each Chat JSON SSE frame in order (excluding the transport's `[DONE]` marker),
/// then call [`Self::finish`] only after the stream has ended. `ParsedResponse`
/// cannot serve here: it discards the call indexes, IDs, and finish reason.
pub struct ChatToolCallAssembler {
    max_bytes: usize,
    bytes_used: usize,
    frames: usize,
    is_streaming: Option<bool>,
    finish_reason: Option<String>,
    content: String,
    calls: BTreeMap<usize, PendingToolCall>,
    typed_calls: Vec<IndexedToolCall>,
    capture: Option<TypedCaptureState>,
    provider_terminal_seen: Option<bool>,
    /// Bound at dispatch setup for provider dialects (`messages`/`responses`):
    /// their streams MUST end with the terminal lifecycle event
    /// (`message_stop`/`response.completed`). A clean end-of-stream before any
    /// decoded frame (an empty or comment-only body never reaches
    /// [`Self::push_provider_frame`]) is then a truncation, not a malformed
    /// frame. The Chat dialect never sets this: its terminal is the finish
    /// chunk and the transport consumes `[DONE]`.
    provider_terminal_required: bool,
    responses_text_parts: Vec<(Option<i64>, Option<i64>)>,
}

struct TypedCaptureState {
    max_bytes: usize,
    max_tool_calls: Option<NonZeroU32>,
    history_bytes: u64,
    call_root: Option<usize>,
    retained_capacity: usize,
    speculative_slack: usize,
    has_reclaimed_capacity: bool,
    #[cfg(test)]
    reserve_operations: usize,
    #[cfg(test)]
    capacity_reclaims: usize,
    replay_reasoning: bool,
    reasoning: String,
    finish: Option<FinishReason>,
    failure: Option<DispatchFailure>,
}

impl TypedCaptureState {
    fn prepare_chunk_growth(
        &mut self,
        chunk: &ChatChunk,
        content: &mut String,
        calls: &mut Vec<IndexedToolCall>,
    ) {
        let incoming = chunk.choices.iter().fold(0_usize, |total, choice| {
            let delta = &choice.delta;
            let mut bytes = total
                .saturating_add(delta.content.as_ref().map_or(0, String::len))
                .saturating_add(
                    delta
                        .reasoning_content
                        .as_ref()
                        .or(delta.reasoning.as_ref())
                        .map_or(0, String::len),
                );
            for call in &delta.tool_calls {
                // Include room for new slots when reserving speculative string slack.
                // Repeated indexes may overestimate this headroom, never undercharge it.
                bytes = bytes.saturating_add(std::mem::size_of::<IndexedToolCall>());
                bytes = bytes.saturating_add(call.id.as_ref().map_or(0, String::len));
                if let Some(function) = &call.function {
                    bytes = bytes
                        .saturating_add(function.name.as_ref().map_or(0, String::len))
                        .saturating_add(function.arguments.as_ref().map_or(0, String::len));
                }
            }
            bytes
        });
        // Reclaim earlier speculative reserves under pressure, before mutating
        // this chunk. Reserve headroom for every later field in the same chunk
        // so geometric content growth cannot starve its tool strings.
        // A repeated zero-content index must not trigger a full O(n) sweep per
        // frame near the envelope. Reclaim globally once; terminal conversion
        // can reclaim again after all delta mutation is closed.
        if !self.has_reclaimed_capacity
            && incoming > self.max_bytes.saturating_sub(self.retained_capacity)
        {
            self.has_reclaimed_capacity = true;
            #[cfg(test)]
            {
                self.capacity_reclaims += 1;
            }
            content.shrink_to_fit();
            self.reasoning.shrink_to_fit();
            calls.shrink_to_fit();
            self.retained_capacity = content.capacity()
                + self.reasoning.capacity()
                + calls.capacity() * std::mem::size_of::<IndexedToolCall>();
            for slot in calls.iter_mut() {
                let call = &mut slot.pending;
                if let Some(id) = &mut call.id {
                    id.shrink_to_fit();
                    self.retained_capacity += id.capacity();
                }
                call.name.shrink_to_fit();
                call.arguments.shrink_to_fit();
                self.retained_capacity += call.name.capacity() + call.arguments.capacity();
            }
        }
        self.speculative_slack = self
            .max_bytes
            .saturating_sub(self.retained_capacity)
            .saturating_sub(incoming);
    }

    fn admit_call<'a>(
        &mut self,
        calls: &'a mut Vec<IndexedToolCall>,
        index: usize,
    ) -> Result<&'a mut PendingToolCall, DispatchFailure> {
        let slot_bytes = std::mem::size_of::<IndexedToolCall>();
        // A complete dense result cannot contain this index within the envelope.
        // Never allocate index-sized storage from an untrusted provider index.
        if index != 0 && index >= self.max_bytes / slot_bytes {
            return Err(if index == calls.len() {
                DispatchFailure::CaptureOverflow {
                    kind: CaptureOverflowKind::ResponseBytes,
                }
            } else {
                DispatchFailure::MalformedStream
            });
        }
        if let Some(limit) = self.max_tool_calls
            && index >= limit.get() as usize
        {
            return Err(DispatchFailure::TooManyToolCalls);
        }
        let mut cursor = self.call_root;
        while let Some(position) = cursor {
            if calls[position].index == index {
                return Ok(&mut calls[position].pending);
            }
            cursor = if index < calls[position].index {
                calls[position].left
            } else {
                calls[position].right
            };
        }
        if calls.len() == calls.capacity() {
            let available = self.max_bytes.saturating_sub(self.retained_capacity);
            if available < slot_bytes {
                return Err(DispatchFailure::CaptureOverflow {
                    kind: CaptureOverflowKind::ResponseBytes,
                });
            }
            let prior = calls.capacity();
            let extra_slots = prior
                .saturating_sub(1)
                .min(self.speculative_slack / slot_bytes);
            let growth_slots = (1 + extra_slots).min(available / slot_bytes);
            calls.try_reserve_exact(growth_slots).map_err(|_| {
                DispatchFailure::CaptureOverflow {
                    kind: CaptureOverflowKind::ResponseBytes,
                }
            })?;
            let growth = (calls.capacity() - prior).saturating_mul(slot_bytes);
            self.retained_capacity = self.retained_capacity.saturating_add(growth);
            self.speculative_slack = self
                .speculative_slack
                .saturating_sub(growth.saturating_sub(slot_bytes));
            if self.retained_capacity > self.max_bytes {
                return Err(DispatchFailure::CaptureOverflow {
                    kind: CaptureOverflowKind::ResponseBytes,
                });
            }
        }
        let position = calls.len();
        calls.push(IndexedToolCall {
            index,
            pending: PendingToolCall::default(),
            left: None,
            right: None,
            height: 1,
        });
        self.call_root = Some(insert_call_index(calls, self.call_root, position));
        Ok(&mut calls[position].pending)
    }

    fn append(
        &mut self,
        target: &mut String,
        part: &str,
        needs_history_charge: bool,
    ) -> Result<(), DispatchFailure> {
        if needs_history_charge {
            self.history_bytes = self.history_bytes.saturating_add(part.len() as u64);
        }
        let needed = target
            .len()
            .checked_add(part.len())
            .ok_or(DispatchFailure::MalformedStream)?;
        let additional = needed.saturating_sub(target.capacity());
        if self
            .retained_capacity
            .checked_add(additional)
            .is_none_or(|total| total > self.max_bytes)
        {
            return Err(DispatchFailure::CaptureOverflow {
                kind: CaptureOverflowKind::ResponseBytes,
            });
        }
        if additional > 0 {
            let prior = target.capacity();
            let available = self.max_bytes - self.retained_capacity;
            let extra = prior
                .saturating_mul(2)
                .saturating_sub(needed)
                .min(self.speculative_slack)
                .min(available - additional);
            let desired = needed + extra;
            self.speculative_slack -= extra;
            #[cfg(test)]
            {
                self.reserve_operations += 1;
            }
            target
                .try_reserve_exact(desired - target.len())
                .map_err(|_| DispatchFailure::CaptureOverflow {
                    kind: CaptureOverflowKind::ResponseBytes,
                })?;
            let growth = target.capacity() - prior;
            self.retained_capacity = self.retained_capacity.saturating_add(growth);
            if self.retained_capacity > self.max_bytes {
                return Err(DispatchFailure::CaptureOverflow {
                    kind: CaptureOverflowKind::ResponseBytes,
                });
            }
        }
        target.push_str(part);
        Ok(())
    }
}

/// Unsupported request policy for bounded typed chat capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ChatCaptureValidationError {
    /// The provider dialect cannot produce canonical bounded agent messages.
    #[error("typed canonical-message capture requires chat, responses, or messages")]
    Dialect,
    /// A non-streaming response cannot cross the raw SSE safety filter.
    #[error("typed chat capture requires streaming")]
    Streaming,
    /// Per-frame probability alternatives exceed the admitted envelope bound.
    #[error("typed chat capture does not support logprobs or top_logprobs")]
    Logprobs,
    /// Simultaneous parsed-frame observation would add per-frame decoding.
    #[error("typed chat capture does not support a separate parsed response observer")]
    ResponseObserver,
}

/// Validate capture policy before dispatch; profile producers must use this dialect owner.
pub fn validate_chat_capture(
    endpoint_id: &str,
    streaming: bool,
    extra: Option<&Map<String, Value>>,
) -> Result<(), ChatCaptureValidationError> {
    if !matches!(endpoint_id, "chat" | "responses" | "messages") {
        return Err(ChatCaptureValidationError::Dialect);
    }
    if !streaming && endpoint_id != "chat" {
        return Err(ChatCaptureValidationError::Streaming);
    }
    if extra
        .is_some_and(|extra| extra.contains_key("logprobs") || extra.contains_key("top_logprobs"))
    {
        return Err(ChatCaptureValidationError::Logprobs);
    }
    Ok(())
}

impl std::fmt::Debug for ChatToolCallAssembler {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ChatToolCallAssembler")
            .field("max_bytes", &self.max_bytes)
            .field("bytes_used", &self.bytes_used)
            .field("frames", &self.frames)
            .field("call_count", &self.calls.len())
            .finish_non_exhaustive()
    }
}

impl ChatToolCallAssembler {
    /// Construct an assembler with a caller-supplied cap on retained response bytes.
    pub fn new(max_bytes: usize) -> EndpointResult<Self> {
        if max_bytes == 0 {
            return Err(chat_response_error(
                "Chat response byte cap must be positive",
            ));
        }
        Ok(Self {
            max_bytes,
            bytes_used: 0,
            frames: 0,
            is_streaming: None,
            finish_reason: None,
            content: String::new(),
            calls: BTreeMap::new(),
            typed_calls: Vec::new(),
            capture: None,
            provider_terminal_seen: None,
            provider_terminal_required: false,
            responses_text_parts: Vec::new(),
        })
    }

    /// Construct the typed assembler with per-response raw/retained allocation envelopes.
    pub fn for_capture(
        max_response_bytes: NonZeroU32,
        max_retained_bytes: NonZeroU32,
        max_tool_calls: Option<NonZeroU32>,
        replay_reasoning: bool,
    ) -> Self {
        Self {
            max_bytes: max_response_bytes.get() as usize,
            bytes_used: 0,
            frames: 0,
            is_streaming: None,
            finish_reason: None,
            content: String::new(),
            calls: BTreeMap::new(),
            typed_calls: Vec::new(),
            provider_terminal_seen: None,
            provider_terminal_required: false,
            responses_text_parts: Vec::new(),
            capture: Some(TypedCaptureState {
                max_bytes: max_retained_bytes.get() as usize,
                max_tool_calls,
                history_bytes: 0,
                call_root: None,
                retained_capacity: 0,
                speculative_slack: 0,
                has_reclaimed_capacity: false,
                #[cfg(test)]
                reserve_operations: 0,
                #[cfg(test)]
                capacity_reclaims: 0,
                replay_reasoning,
                reasoning: String::new(),
                finish: None,
                failure: None,
            }),
        }
    }

    /// Append a chunk already decoded by the standard record loop, without decoding its envelope.
    /// A failure is sticky: later chunks never allocate or copy capture strings.
    pub fn push_chunk(&mut self, chunk: &ChatChunk) -> Result<(), DispatchFailure> {
        let state = self
            .capture
            .as_mut()
            .ok_or(DispatchFailure::MalformedStream)?;
        if let Some(failure) = state.failure {
            return Err(failure);
        }
        state.prepare_chunk_growth(chunk, &mut self.content, &mut self.typed_calls);
        let result = push_typed_chunk(chunk, &mut self.content, &mut self.typed_calls, state);
        if let Err(failure) = result {
            state.failure = Some(failure);
        }
        result
    }

    /// Decode one ordinary Chat completion through the same bounded typed reducer.
    /// Raw response bytes and provider metadata remain with the request record owner.
    pub fn push_complete_chat(&mut self, frame: &Value) -> Result<(), DispatchFailure> {
        if let Some(failure) = self.capture.as_ref().and_then(|state| state.failure) {
            return Err(failure);
        }
        let decoded = (|| {
            // LiteLLM hardcodes the completion discriminator; Harbor consumes
            // choices[0], independently of the provider's choice index.
            let choice = frame
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|choices| choices.first())
                .ok_or(DispatchFailure::MalformedStream)?;
            let message = choice
                .get("message")
                .ok_or(DispatchFailure::MalformedStream)?;
            let mut delta = <Delta as serde::Deserialize>::deserialize(message)
                .map_err(|_| DispatchFailure::MalformedStream)?;
            if delta.role.as_deref().is_some_and(|role| {
                !matches!(
                    role,
                    "" | "assistant" | "user" | "system" | "tool" | "function"
                )
            }) {
                return Err(DispatchFailure::MalformedStream);
            }
            delta.role = Some("assistant".into());
            for (index, call) in delta.tool_calls.iter_mut().enumerate() {
                call.index = Some(index as u64);
            }
            let finish = choice
                .get("finish_reason")
                .filter(|reason| !reason.is_null())
                .map(|reason| reason.as_str().ok_or(DispatchFailure::MalformedStream))
                .transpose()?
                .unwrap_or("stop");
            // A completed provider tool payload remains a tool action even when
            // LiteLLM defaulted its finish to stop. Length still means truncation.
            let finish = if !delta.tool_calls.is_empty() && finish != "length" {
                "tool_calls"
            } else {
                finish
            };
            let envelope = json!({"object":"chat.completion.chunk","choices":[{"index":0,"finish_reason":finish}]});
            let mut chunk = <ChatChunk as serde::Deserialize>::deserialize(&envelope)
                .map_err(|_| DispatchFailure::MalformedStream)?;
            chunk.choices[0].delta = delta;
            Ok(chunk)
        })();
        match decoded {
            Ok(chunk) => self.push_chunk(&chunk),
            Err(failure) => {
                self.reject_malformed_chunk();
                Err(failure)
            }
        }
    }

    /// Whether the admitted tool call at `index` still has no accumulated arguments.
    ///
    /// Walks the capture's own index rather than scanning every accumulated call;
    /// the tree holds exactly the entries in `typed_calls`, and a capture-less
    /// assembler has admitted none.
    fn has_empty_argument_call(&self, index: usize) -> bool {
        let Some(state) = self.capture.as_ref() else {
            return false;
        };
        let mut cursor = state.call_root;
        while let Some(position) = cursor {
            let call = &self.typed_calls[position];
            if call.index == index {
                return call.pending.arguments.is_empty();
            }
            cursor = if index < call.index {
                call.left
            } else {
                call.right
            };
        }
        false
    }

    /// Reduce a provider event into the same bounded canonical-message assembler.
    /// Provider wire interpretation stays with the existing endpoint class.
    pub fn push_provider_frame(
        &mut self,
        endpoint_id: &str,
        frame: &Value,
    ) -> Result<(), DispatchFailure> {
        if let Some(failure) = self.capture.as_ref().and_then(|state| state.failure) {
            return Err(failure);
        }
        if self.provider_terminal_seen == Some(true) {
            self.reject_malformed_chunk();
            return Err(DispatchFailure::MalformedStream);
        }
        let kind = frame.get("type").and_then(Value::as_str);
        self.provider_terminal_seen = Some(matches!(
            (endpoint_id, kind),
            ("responses", Some("response.completed")) | ("messages", Some("message_stop"))
        ));
        let empty_tool_index = frame
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|index| usize::try_from(index).ok())
            .filter(|index| self.has_empty_argument_call(*index));
        let result = match endpoint_id {
            "responses" => {
                let part = (
                    frame.get("output_index").and_then(Value::as_i64),
                    frame.get("content_index").and_then(Value::as_i64),
                );
                let has_text = match kind {
                    Some("response.output_text.delta") => {
                        frame.get("delta").or_else(|| frame.get("text"))
                    }
                    Some("response.output_text.done") => frame.get("text"),
                    _ => None,
                }
                .and_then(Value::as_str)
                .is_some_and(|text| !text.is_empty());
                if kind == Some("response.output_text.done")
                    && self.responses_text_parts.contains(&part)
                {
                    return Ok(());
                }
                if has_text && !self.responses_text_parts.contains(&part) {
                    // Part identities are retained state too. Bound their allocation
                    // independently of provider-controlled part indexes.
                    let state = self
                        .capture
                        .as_mut()
                        .ok_or(DispatchFailure::MalformedStream)?;
                    let part_bytes = std::mem::size_of_val(&part);
                    if part_bytes > state.max_bytes.saturating_sub(state.retained_capacity) {
                        state.failure = Some(DispatchFailure::MalformedStream);
                        return Err(DispatchFailure::MalformedStream);
                    }
                    let previous_capacity = self.responses_text_parts.capacity();
                    self.responses_text_parts.reserve_exact(1);
                    let growth = (self.responses_text_parts.capacity() - previous_capacity)
                        .saturating_mul(part_bytes);
                    if growth > state.max_bytes.saturating_sub(state.retained_capacity) {
                        state.failure = Some(DispatchFailure::MalformedStream);
                        return Err(DispatchFailure::MalformedStream);
                    }
                    state.max_bytes -= growth;
                    self.responses_text_parts.push(part);
                }
                super::ResponsesEndpoint::agent_capture_chunk(frame, !self.typed_calls.is_empty())
            }
            "messages" => crate::endpoints::anthropic::MessagesEndpoint::agent_capture_chunk(
                frame,
                empty_tool_index,
            ),
            _ => Err(DispatchFailure::MalformedStream),
        };
        match result {
            Ok(Some(chunk)) => self.push_chunk(&chunk),
            Ok(None) => Ok(()),
            Err(failure) => {
                if let Some(state) = &mut self.capture {
                    state.failure.get_or_insert(failure);
                }
                Err(failure)
            }
        }
    }

    /// Latch a frame that failed typed decoding, preserving the first capture failure.
    pub fn reject_malformed_chunk(&mut self) {
        if let Some(state) = &mut self.capture {
            state
                .failure
                .get_or_insert(DispatchFailure::MalformedStream);
        }
    }

    /// Bind the provider-dialect terminal requirement BEFORE any frame: a
    /// `messages`/`responses` stream that ends without its terminal lifecycle
    /// event is a truncation even when no frame ever decoded (an empty or
    /// comment-only body never reaches [`Self::push_provider_frame`]). The
    /// dispatch owner binds this from the endpoint identity; the Chat dialect
    /// never does (its terminal is the finish chunk, not a separate event).
    pub fn expect_provider_terminal(&mut self, endpoint_id: &str) {
        self.provider_terminal_required = matches!(endpoint_id, "messages" | "responses");
    }

    /// Whether framing/capture and the provider terminal marker are valid.
    /// This does not promise complete tool arguments: a bounded preflight may
    /// label a clean length-truncated stream inconclusive without accepting a bad lifecycle.
    pub fn has_valid_stream_terminal(&self) -> bool {
        self.capture
            .as_ref()
            .is_some_and(|state| state.failure.is_none() && state.finish.is_some())
            && self.provider_terminal_seen != Some(false)
    }

    /// Finalize the typed reply. Transport/filter failures are supplied by the dispatch owner.
    ///
    /// A provider dialect (`messages`/`responses`) whose frames were all
    /// well-formed but whose terminal lifecycle event (`message_stop` /
    /// `response.completed`) never arrived before transport end-of-stream
    /// finalizes as [`DispatchFailure::StreamTruncated`] — an upstream
    /// truncation, not a capture or frame-validation failure. With the
    /// provider-terminal requirement bound ([`Self::expect_provider_terminal`])
    /// this also covers a stream that ended before ANY decoded frame (an empty
    /// or comment-only body). A latched frame-level failure keeps precedence,
    /// and the Chat dialect's missing finish chunk keeps its existing
    /// `MalformedStream` finalization (its stream has no separate terminal
    /// event; the transport consumes `[DONE]`).
    pub fn finish_capture(self) -> ChatCapture {
        let Some(state) = self.capture else {
            return ChatCapture {
                failure: Some(DispatchFailure::MalformedStream),
                ..Default::default()
            };
        };
        // Canonical output observed per frame, before finalization: text,
        // reasoning content, or a tool-call fragment accumulated by the
        // reducer. Deliberately not derived from the finalized message, which
        // is absent exactly on failure; never a metrics input.
        let canonical_output_observed =
            !self.content.is_empty() || !self.typed_calls.is_empty() || !state.reasoning.is_empty();
        let mut capture = ChatCapture {
            finish: state.finish,
            history_content_bytes: state.history_bytes,
            failure: state.failure.or_else(|| {
                let truncated = match self.provider_terminal_seen {
                    // Provider dialects: frames flowed but the terminal
                    // lifecycle event never arrived before end-of-stream.
                    Some(false) => true,
                    // A bound provider dialect whose stream ended before any
                    // decoded frame (empty or comment-only body).
                    None => self.provider_terminal_required,
                    Some(true) => false,
                };
                truncated.then_some(DispatchFailure::StreamTruncated)
            }),
            message: None,
            retry_after: None,
            canonical_output_observed,
            positive_output_usage_observed: false,
        };
        if capture.failure.is_some() {
            return capture;
        }
        match finish_typed_message(
            self.content,
            self.typed_calls,
            state.reasoning,
            state.finish,
            state.retained_capacity,
            state.max_bytes,
            self.provider_terminal_seen.is_none(),
        ) {
            Ok(message) => capture.message = Some(message),
            Err(failure) => capture.failure = Some(failure),
        }
        capture
    }

    /// Capture-owned string and indexed-slot capacities; excludes dataset-owned copies.
    pub fn retained_bytes(&self) -> usize {
        self.capture
            .as_ref()
            .map_or(0, |state| state.retained_capacity)
    }

    /// Absorb one fully decoded Chat response frame; rejects malformed or late data.
    pub fn push(&mut self, frame: &Value) -> EndpointResult<()> {
        self.frames += 1;
        if self.frames > MAX_CHAT_FRAMES {
            return Err(chat_response_error("too many Chat response frames"));
        }
        let mut encoded = EncodedByteCounter::default();
        serde_json::to_writer(&mut encoded, frame).map_err(EndpointError::from)?;
        if encoded.0 > self.max_bytes {
            return Err(chat_response_error("Chat response frame exceeds byte cap"));
        }
        let object = frame
            .as_object()
            .ok_or_else(|| chat_response_error("Chat response frame must be an object"))?;
        let streaming = match object.get("object").and_then(Value::as_str) {
            Some("chat.completion.chunk") => true,
            Some("chat.completion") => false,
            _ => {
                return Err(chat_response_error(
                    "expected a Chat completion response frame",
                ));
            }
        };
        if self.is_streaming.is_some_and(|prior| prior != streaming) {
            return Err(chat_response_error(
                "mixed Chat completion and chunk frames",
            ));
        }
        self.is_streaming = Some(streaming);
        let choices = object
            .get("choices")
            .and_then(Value::as_array)
            .ok_or_else(|| chat_response_error("Chat response choices must be an array"))?;
        if choices.is_empty() {
            let has_sglext = object.get("sglext").is_some_and(Value::is_object);
            if !streaming || (object.get("usage").is_none_or(Value::is_null) && !has_sglext) {
                return Err(chat_response_error(
                    "empty Chat choices require a usage or SGLang extension frame",
                ));
            }
            return Ok(());
        }
        if choices.len() != 1 {
            return Err(chat_response_error("Chat response must contain one choice"));
        }
        let choice = choices[0]
            .as_object()
            .ok_or_else(|| chat_response_error("Chat choice must be an object"))?;
        if choice.get("index").and_then(Value::as_u64) != Some(0) {
            return Err(chat_response_error("Chat choice must have index zero"));
        }
        if let Some(latched) = &self.finish_reason {
            // Only the content-free usage trailer may follow the finish.
            if streaming && is_content_free_usage_trailer_frame(object, choice, latched) {
                return Ok(());
            }
            return Err(chat_response_error(
                "Chat response data follows its finish reason",
            ));
        }
        let data = choice
            .get(if streaming { "delta" } else { "message" })
            .and_then(Value::as_object)
            .ok_or_else(|| chat_response_error("Chat choice is missing its message or delta"))?;
        if (!streaming && data.get("role").and_then(Value::as_str) != Some("assistant"))
            || data
                .get("role")
                .is_some_and(|role| role.as_str() != Some("assistant"))
        {
            return Err(chat_response_error("Chat response role must be assistant"));
        }
        if data.contains_key("function_call") {
            return Err(chat_response_error(
                "function_call lacks a provider tool ID",
            ));
        }
        if let Some(content) = data.get("content") {
            match content {
                Value::String(part) => self.append_content(part)?,
                Value::Null => {}
                _ => return Err(chat_response_error("Chat content must be a string or null")),
            }
        }
        if let Some(calls) = data.get("tool_calls") {
            let calls = calls
                .as_array()
                .ok_or_else(|| chat_response_error("Chat tool_calls must be an array"))?;
            if calls.len() > MAX_CHAT_TOOL_CALLS {
                return Err(chat_response_error("too many Chat tool calls"));
            }
            for (position, call) in calls.iter().enumerate() {
                self.append_call(call, if streaming { None } else { Some(position) })?;
            }
        }
        if let Some(reason) = choice
            .get("finish_reason")
            .filter(|reason| !reason.is_null())
        {
            let reason = reason
                .as_str()
                .ok_or_else(|| chat_response_error("Chat finish_reason must be a string"))?;
            if !matches!(reason, "stop" | "tool_calls") {
                return Err(chat_response_error(
                    "unsupported or truncated Chat finish_reason",
                ));
            }
            self.finish_reason = Some(reason.to_owned());
        }
        Ok(())
    }

    fn append_content(&mut self, part: &str) -> EndpointResult<()> {
        self.reserve(part.len())?;
        self.content.push_str(part);
        Ok(())
    }

    fn reserve(&mut self, len: usize) -> EndpointResult<()> {
        self.bytes_used = self
            .bytes_used
            .checked_add(len)
            .filter(|total| *total <= self.max_bytes)
            .ok_or_else(|| chat_response_error("Chat response exceeds byte cap"))?;
        Ok(())
    }

    fn append_call(&mut self, value: &Value, full_index: Option<usize>) -> EndpointResult<()> {
        let call = value
            .as_object()
            .ok_or_else(|| chat_response_error("Chat tool call must be an object"))?;
        let index = match full_index {
            Some(index) if !call.contains_key("index") => index,
            _ => call
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|index| usize::try_from(index).ok())
                .ok_or_else(|| chat_response_error("Chat tool call has no valid index"))?,
        };
        if index >= MAX_CHAT_TOOL_CALLS {
            return Err(chat_response_error("Chat tool call index exceeds limit"));
        }
        if full_index.is_some_and(|expected| expected != index) {
            return Err(chat_response_error(
                "Chat tool call index does not match position",
            ));
        }
        if self.calls.len() == MAX_CHAT_TOOL_CALLS && !self.calls.contains_key(&index) {
            return Err(chat_response_error("too many Chat tool calls"));
        }
        if let Some(ty) = call.get("type") {
            if ty.as_str() != Some("function") {
                return Err(chat_response_error("Chat tool call type must be function"));
            }
        } else if full_index.is_some() {
            return Err(chat_response_error("Chat tool call is missing type"));
        }
        let id = call
            .get("id")
            .map(|value| {
                value
                    .as_str()
                    .filter(|id| {
                        !id.is_empty()
                            && id.len() <= MAX_CHAT_IDENTIFIER_BYTES
                            && !id.chars().any(char::is_whitespace)
                            && !id.chars().any(char::is_control)
                    })
                    .ok_or_else(|| chat_response_error("Chat tool call ID is invalid"))
            })
            .transpose()?;
        let function = call
            .get("function")
            .map(|value| {
                value
                    .as_object()
                    .ok_or_else(|| chat_response_error("Chat tool function must be an object"))
            })
            .transpose()?;
        let name = function
            .and_then(|function| function.get("name"))
            .map(|value| {
                value
                    .as_str()
                    .ok_or_else(|| chat_response_error("Chat tool name must be a string"))
            })
            .transpose()?;
        let arguments = function
            .and_then(|function| function.get("arguments"))
            .map(|value| {
                value
                    .as_str()
                    .ok_or_else(|| chat_response_error("Chat tool arguments must be a JSON string"))
            })
            .transpose()?;
        self.reserve(id.map_or(0, str::len))?;
        self.reserve(name.map_or(0, str::len))?;
        self.reserve(arguments.map_or(0, str::len))?;
        let pending = self.calls.entry(index).or_default();
        pending.has_type |= call.contains_key("type");
        if let Some(id) = id {
            if pending.id.as_deref().is_some_and(|prior| prior != id) {
                return Err(chat_response_error("conflicting Chat tool call IDs"));
            }
            pending.id = Some(id.to_owned());
        }
        if let Some(name) = name {
            pending.name.push_str(name);
            pending.has_name = true;
            if pending.name.len() > MAX_CHAT_IDENTIFIER_BYTES {
                return Err(chat_response_error("Chat tool name exceeds limit"));
            }
        }
        if let Some(arguments) = arguments {
            pending.arguments.push_str(arguments);
            pending.has_arguments = true;
        }
        Ok(())
    }

    /// Finalize only a complete response, validating *all* calls before exposing any.
    pub fn finish(self) -> EndpointResult<ChatToolCallResponse> {
        let reason = self
            .finish_reason
            .ok_or_else(|| chat_response_error("Chat response ended without finish_reason"))?;
        if (reason == "tool_calls") != !self.calls.is_empty() {
            return Err(chat_response_error(
                "Chat tool calls and finish_reason disagree",
            ));
        }
        let mut tool_calls = Vec::with_capacity(self.calls.len());
        let mut ids = HashSet::new();
        for (expected, (index, pending)) in self.calls.into_iter().enumerate() {
            if index != expected {
                return Err(chat_response_error("Chat tool call indexes are incomplete"));
            }
            let id = pending
                .id
                .ok_or_else(|| chat_response_error("Chat tool call is missing ID"))?;
            if !pending.has_type {
                return Err(chat_response_error("Chat tool call is missing type"));
            }
            if !ids.insert(id.clone()) {
                return Err(chat_response_error("duplicate Chat tool call ID"));
            }
            if !pending.has_name
                || pending.name.is_empty()
                || !pending
                    .name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
            {
                return Err(chat_response_error(
                    "Chat tool call has invalid function name",
                ));
            }
            if !pending.has_arguments
                || !matches!(
                    serde_json::from_str::<Value>(&pending.arguments),
                    Ok(Value::Object(_))
                )
            {
                return Err(chat_response_error(
                    "Chat tool call arguments must be a JSON object",
                ));
            }
            tool_calls.push(json!({"id":id,"type":"function","function":{"name":pending.name,"arguments":pending.arguments}}));
        }
        let mut message = Map::new();
        message.insert("role".into(), Value::String("assistant".into()));
        message.insert(
            "content".into(),
            if self.content.is_empty() {
                Value::Null
            } else {
                Value::String(self.content)
            },
        );
        if !tool_calls.is_empty() {
            message.insert("tool_calls".into(), Value::Array(tool_calls));
        }
        let message = Value::Object(message);
        if serde_json::to_vec(&message)
            .map_err(EndpointError::from)?
            .len()
            > self.max_bytes
        {
            return Err(chat_response_error(
                "Chat assistant message exceeds byte cap",
            ));
        }
        Ok(ChatToolCallResponse {
            message,
            finish_reason: reason,
        })
    }
}

/// Parse a provider finish-reason string into the canonical vocabulary; any
/// unrecognized spelling reads as `Other`.
fn chat_finish_reason(reason: &str) -> FinishReason {
    match reason {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "tool_calls" => FinishReason::ToolCalls,
        "content_filter" => FinishReason::ContentFilter,
        _ => FinishReason::Other,
    }
}

/// The one choice-bearing chunk tolerated after the finish: usage present, no top-level
/// prompt token
/// ids, and a single zero-index choice whose payload stays empty. The trailer may
/// echo the latched finish reason, an assistant role, and empty content or
/// reasoning strings; a contradicting finish reason, any content or reasoning
/// bytes, and every other modeled field stay malformed. Finish reasons compare
/// through the canonical vocabulary, so two unrecognized spellings both read as
/// `Other`. The destructures are exhaustive, so modeling a new chunk, choice or
/// delta field fails to compile here.
fn is_content_free_usage_trailer(chunk: &ChatChunk, latched: FinishReason) -> bool {
    let ChatChunk {
        metrics: _,
        sglext: _,
        id: _,
        request_id: _,
        object: _,
        choices,
        usage,
        prompt_token_ids,
    } = chunk;
    let [
        ChatChoice {
            speculative_decoding: _,
            index,
            delta,
            finish_reason,
            token_ids,
            prompt_token_ids: choice_prompt_token_ids,
        },
    ] = choices.as_slice()
    else {
        return false;
    };
    let Delta {
        role,
        function_call,
        content,
        reasoning_content,
        reasoning,
        tool_calls,
    } = delta;
    usage.is_some()
        && prompt_token_ids.is_none()
        && *index == Some(0)
        && finish_reason
            .as_deref()
            .is_none_or(|reason| chat_finish_reason(reason) == latched)
        && token_ids.is_none()
        && choice_prompt_token_ids.is_none()
        && role.as_deref().is_none_or(|role| role == "assistant")
        && function_call.is_none()
        && content.as_deref().is_none_or(str::is_empty)
        && reasoning_content.as_deref().is_none_or(str::is_empty)
        && reasoning.as_deref().is_none_or(str::is_empty)
        && tool_calls.is_empty()
}

/// [`is_content_free_usage_trailer`] for the bounded `Value` assembler, which sees the
/// raw frame and so pins the trailer's allowed key set and value constraints: a
/// `usage` object, no top-level `prompt_token_ids`, and a zero-index choice limited
/// to an optional `delta` carrying only an absent, null or `assistant` `role` and
/// empty `content`/`reasoning` payloads, plus finish keys. `finish_reason` must be
/// null or repeat the latched reason. `native_finish_reason` holds the upstream's
/// own finish vocabulary, which `push` never reads before the finish, so its value
/// is unconstrained here. The index condition intentionally repeats `push`'s
/// earlier index-zero validation so the predicate remains a complete standalone
/// shape check for any caller.
fn is_content_free_usage_trailer_frame(
    frame: &Map<String, Value>,
    choice: &Map<String, Value>,
    latched: &str,
) -> bool {
    let empty_text = |value: Option<&Value>| {
        value.is_none_or(|value| value.is_null() || value.as_str() == Some(""))
    };
    let delta_ok = match choice.get("delta") {
        None => true,
        Some(delta) => delta.as_object().is_some_and(|delta| {
            delta.keys().all(|key| {
                matches!(
                    key.as_str(),
                    "role" | "content" | "reasoning" | "reasoning_content"
                )
            }) && empty_text(delta.get("content"))
                && empty_text(delta.get("reasoning"))
                && empty_text(delta.get("reasoning_content"))
                && delta
                    .get("role")
                    .is_none_or(|role| role.is_null() || role.as_str() == Some("assistant"))
        }),
    };
    frame.get("usage").is_some_and(Value::is_object)
        && !frame.contains_key("prompt_token_ids")
        && choice.keys().all(|key| {
            matches!(
                key.as_str(),
                "index" | "delta" | "finish_reason" | "native_finish_reason"
            )
        })
        && choice.get("index").and_then(Value::as_u64) == Some(0)
        && choice
            .get("finish_reason")
            .is_none_or(|reason| reason.is_null() || reason.as_str() == Some(latched))
        && delta_ok
}

fn push_typed_chunk(
    chunk: &ChatChunk,
    content: &mut String,
    calls: &mut Vec<IndexedToolCall>,
    state: &mut TypedCaptureState,
) -> Result<(), DispatchFailure> {
    if chunk
        .object
        .as_deref()
        .is_some_and(|object| object != "chat.completion.chunk")
    {
        return Err(DispatchFailure::MalformedStream);
    }
    if chunk.choices.is_empty() {
        return if chunk.usage.is_some() || chunk.sglext == Some(SglExtShape::Object) {
            Ok(())
        } else {
            Err(DispatchFailure::MalformedStream)
        };
    }
    if let Some(latched) = state.finish {
        // Only the content-free usage trailer may follow the finish.
        return if is_content_free_usage_trailer(chunk, latched) {
            Ok(())
        } else {
            Err(DispatchFailure::MalformedStream)
        };
    }
    if chunk.choices.len() != 1 {
        return Err(DispatchFailure::MalformedStream);
    }
    let choice = &chunk.choices[0];
    let delta = &choice.delta;
    if choice.index != Some(0)
        || delta
            .role
            .as_deref()
            .is_some_and(|role| role != "assistant")
        || delta.function_call.is_some()
    {
        return Err(DispatchFailure::MalformedStream);
    }
    if let Some(part) = &delta.content {
        state.append(content, part, true)?;
    }
    if let Some(part) = delta
        .reasoning_content
        .as_ref()
        .or(delta.reasoning.as_ref())
    {
        // Disjoint borrow: reasoning is retained even when the dialect does not replay it.
        let mut reasoning = std::mem::take(&mut state.reasoning);
        let result = state.append(&mut reasoning, part, state.replay_reasoning);
        state.reasoning = reasoning;
        result?;
    }
    for call in &delta.tool_calls {
        let index = call
            .index
            .and_then(|index| usize::try_from(index).ok())
            .ok_or(DispatchFailure::MalformedStream)?;
        if call.kind.as_deref().is_some_and(|kind| kind != "function") {
            return Err(DispatchFailure::MalformedStream);
        }
        let pending = state.admit_call(calls, index)?;
        pending.has_type |= call.kind.is_some();
        if let Some(id) = &call.id {
            if id.is_empty()
                || id.len() > MAX_CHAT_IDENTIFIER_BYTES
                || id.chars().any(|ch| ch.is_whitespace() || ch.is_control())
            {
                return Err(DispatchFailure::MalformedStream);
            }
            match &pending.id {
                Some(prior) if prior != id => return Err(DispatchFailure::MalformedStream),
                Some(_) => {}
                None => {
                    let mut retained_id = String::new();
                    state.append(&mut retained_id, id, false)?;
                    pending.id = Some(retained_id);
                }
            }
        }
        if let Some(function) = &call.function {
            if let Some(name) = &function.name {
                if pending
                    .name
                    .len()
                    .checked_add(name.len())
                    .is_none_or(|len| len > MAX_CHAT_IDENTIFIER_BYTES)
                {
                    return Err(DispatchFailure::MalformedStream);
                }
                state.append(&mut pending.name, name, false)?;
                pending.has_name = true;
            }
            if let Some(arguments) = &function.arguments {
                state.append(&mut pending.arguments, arguments, true)?;
                pending.has_arguments = true;
            }
        }
    }
    if let Some(reason) = &choice.finish_reason {
        state.finish = Some(chat_finish_reason(reason));
    }
    Ok(())
}

fn finish_typed_message(
    mut content: String,
    mut calls: Vec<IndexedToolCall>,
    mut reasoning: String,
    finish: Option<FinishReason>,
    mut retained_capacity: usize,
    max_bytes: usize,
    requires_contiguous_indices: bool,
) -> Result<ChatMessage, DispatchFailure> {
    let finish = finish.ok_or(DispatchFailure::MalformedStream)?;
    if finish == FinishReason::ToolCalls && calls.is_empty()
        || finish == FinishReason::Stop && !calls.is_empty()
    {
        return Err(DispatchFailure::MalformedStream);
    }
    // In-place unstable sorts need no uncharged ID set and remain O(n log n).
    if calls.iter().any(|slot| slot.pending.id.is_none()) {
        return Err(DispatchFailure::MalformedStream);
    }
    calls.sort_unstable_by(|a, b| a.pending.id.cmp(&b.pending.id));
    if calls
        .windows(2)
        .any(|pair| pair[0].pending.id == pair[1].pending.id)
    {
        return Err(DispatchFailure::MalformedStream);
    }
    calls.sort_unstable_by_key(|slot| slot.index);
    let output_bytes = calls
        .len()
        .checked_mul(std::mem::size_of::<ToolCallWire>())
        .ok_or(DispatchFailure::CaptureOverflow {
            kind: CaptureOverflowKind::ResponseBytes,
        })?;
    if retained_capacity
        .checked_add(output_bytes)
        .is_none_or(|bytes| bytes > max_bytes)
    {
        // Do not let speculative growth cause a false overflow at final conversion.
        content.shrink_to_fit();
        reasoning.shrink_to_fit();
        calls.shrink_to_fit();
        retained_capacity = content.capacity()
            + reasoning.capacity()
            + calls.capacity() * std::mem::size_of::<IndexedToolCall>();
        for slot in &mut calls {
            if let Some(id) = &mut slot.pending.id {
                id.shrink_to_fit();
                retained_capacity += id.capacity();
            }
            slot.pending.name.shrink_to_fit();
            slot.pending.arguments.shrink_to_fit();
            retained_capacity += slot.pending.name.capacity() + slot.pending.arguments.capacity();
        }
        if retained_capacity
            .checked_add(output_bytes)
            .is_none_or(|bytes| bytes > max_bytes)
        {
            return Err(DispatchFailure::CaptureOverflow {
                kind: CaptureOverflowKind::ResponseBytes,
            });
        }
    }
    let mut tool_calls = Vec::new();
    tool_calls
        .try_reserve_exact(calls.len())
        .map_err(|_| DispatchFailure::CaptureOverflow {
            kind: CaptureOverflowKind::ResponseBytes,
        })?;
    let actual_output_bytes = tool_calls
        .capacity()
        .checked_mul(std::mem::size_of::<ToolCallWire>())
        .ok_or(DispatchFailure::CaptureOverflow {
            kind: CaptureOverflowKind::ResponseBytes,
        })?;
    if retained_capacity
        .checked_add(actual_output_bytes)
        .is_none_or(|bytes| bytes > max_bytes)
    {
        return Err(DispatchFailure::CaptureOverflow {
            kind: CaptureOverflowKind::ResponseBytes,
        });
    }
    for (expected, slot) in calls.into_iter().enumerate() {
        let IndexedToolCall { index, pending, .. } = slot;
        // Provider block/output indices include non-tool items; chat alone
        // requires its tool-only sequence to be contiguous from zero.
        if (requires_contiguous_indices && index != expected)
            || !pending.has_type
            || !pending.has_name
            || !pending.has_arguments
            || pending.name.is_empty()
            || !pending
                .name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
        {
            return Err(DispatchFailure::MalformedStream);
        }
        // Validate once at terminal without building a second argument tree.
        let argument = serde_json::from_str::<&serde_json::value::RawValue>(&pending.arguments)
            .map_err(|_| DispatchFailure::MalformedStream)?;
        if !argument.get().starts_with('{') {
            return Err(DispatchFailure::MalformedStream);
        }
        let id = ToolCallId::new(pending.id.ok_or(DispatchFailure::MalformedStream)?)
            .map_err(|_| DispatchFailure::MalformedStream)?;
        tool_calls.push(ToolCallWire {
            id,
            kind: ToolCallKind::Function,
            function: ToolCallFunction {
                name: pending.name,
                arguments: pending.arguments,
            },
        });
    }
    Ok(ChatMessage {
        role: ChatRole::Assistant,
        content: (!content.is_empty()).then_some(content),
        tool_calls,
        tool_call_id: None,
        reasoning: (!reasoning.is_empty()).then_some(reasoning),
    })
}

fn chat_response_error(message: &str) -> EndpointError {
    EndpointError::InvalidResponse(message.to_owned())
}

/// Parse one Chat Completions response, optionally retaining explicitly empty
/// streaming content or reasoning strings (`allow_empty_content`).
///
/// A non-object first choice on a typed chat body is a deliberate
/// observed-invalid-response classification, not a crash: the oracle hardens
/// the same malformed events to a recorded failure rather than an exception.
fn parse_chat_response(
    response: &ServerResponse,
    allow_empty_content: bool,
) -> EndpointResult<Option<ParsedResponse>> {
    let Some(obj) = response.json.as_ref().and_then(Value::as_object) else {
        return Ok(None);
    };
    if matches!(
        obj.get("object").and_then(Value::as_str),
        Some("chat.completion" | "chat.completion.chunk")
    ) && let Some(choice) = obj
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .filter(|choice| !choice.is_object())
    {
        if choice.is_i64() || choice.is_u64() {
            return Err(EndpointError::ObservedInvalidResponse {
                message: "Chat first choice must be an object".to_owned(),
                observation: crate::model::exchange::measure::error::ResponseErrorObservation::ChatFirstChoiceInteger,
            });
        }
        return Err(chat_response_error("Chat first choice must be an object"));
    }
    let data = extract_chat_response_data(obj, allow_empty_content);
    let usage = non_empty_field(obj, "usage");
    // Either token-ID list alone is enough to keep the response. vLLM emits
    // a `return_token_ids` control-token chunk with an empty delta, and the
    // only frame carrying top-level `prompt_token_ids` is the role-only
    // opener, whose delta has no content either. A guard that demanded data
    // or usage would silently drop both. The HTTP sink retains these
    // diagnostic IDs without treating data-less echoes as content.
    let output_token_ids = extract_choice_token_ids(obj);
    let prompt_token_ids = extract_prompt_token_ids(obj);
    Ok((data.is_some()
        || usage.is_some()
        || output_token_ids.is_some()
        || prompt_token_ids.is_some())
    .then_some(ParsedResponse {
        perf_ns: response.perf_ns,
        data,
        usage,
        sources: None,
        output_token_ids,
        prompt_token_ids,
    }))
}

/// OpenAI Chat Completions endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChatEndpoint;

static CHAT_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "chat",
        aliases: &["chat_completions"],
        description: "OpenAI-compatible Chat Completions API",
        endpoint_path: Some("/v1/chat/completions"),
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: true,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Image,
            crate::endpoints::Modality::Audio,
            crate::endpoints::Modality::Video,
        ],
        output_modalities: &[crate::endpoints::Modality::Tokens],
        metrics_title: "LLM Metrics",
        service_kind: "llm",
        consumes_system_message: true,
        supports_cache_bust: true,
        test_only: false,
    };

impl Endpoint for ChatEndpoint {
    fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan> {
        format_legacy_payload(self, request_info)
    }

    fn readiness_policy(
        &self,
        config: &EndpointConfig,
        model: &str,
    ) -> EndpointResult<ReadinessPolicy> {
        let inference = PreparedReadinessRequest {
            method: ReadinessMethod::Post,
            path: config
                .path
                .as_deref()
                .unwrap_or("/v1/chat/completions")
                .into(),
            headers: self.format_headers(config)?,
            body: Some(json!({
                "messages": [{"role": "user", "content": "Lo"}],
                "max_tokens": 1,
                "model": model,
            })),
            success: ReadinessSuccess::NonServerError,
        };
        openai_readiness_policy(config, model, inference)
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_chat_response(response, false)
    }

    fn parse_response_with_config(
        &self,
        response: &ServerResponse,
        config: &EndpointConfig,
    ) -> EndpointResult<Option<ParsedResponse>> {
        parse_chat_response(response, config.allow_empty_content)
    }

    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        let mut content_parts = Vec::new();
        let mut tool_calls_by_index: BTreeMap<i64, Map<String, Value>> = BTreeMap::new();
        for response in &record.responses {
            let Some(obj) = response.json.as_ref().and_then(Value::as_object) else {
                continue;
            };
            let Some(choice) = first_choice(obj) else {
                continue;
            };
            absorb_chat_choice(
                obj.get("object").and_then(Value::as_str),
                choice,
                &mut content_parts,
                &mut tool_calls_by_index,
            );
        }
        if tool_calls_by_index.is_empty() {
            return crate::endpoints::contract::build_plain_assistant_turn(self, record);
        }
        let text = content_parts.concat();
        let mut message = Map::new();
        message.insert("role".into(), Value::String("assistant".into()));
        message.insert(
            "content".into(),
            if text.is_empty() {
                Value::Null
            } else {
                Value::String(text)
            },
        );
        message.insert(
            "tool_calls".into(),
            Value::Array(
                tool_calls_by_index
                    .into_values()
                    .map(Value::Object)
                    .collect(),
            ),
        );
        Ok(Some(Turn {
            role: Some("assistant".into()),
            raw_messages: Some(vec![Value::Object(message)]),
            ..Turn::default()
        }))
    }

    fn captures_assistant_turn(&self) -> bool {
        true
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &CHAT_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for ChatEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &CHAT_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "ChatEndpoint",
    },
    descriptor: &CHAT_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::Chat),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            ChatEndpoint,
            crate::endpoints::EndpointType::Chat
        )
    ),
});

impl PreparedEndpointBehavior for ChatEndpoint {
    fn output_token_field(&self, config: &RawEndpointConfig) -> Option<&'static str> {
        Some(if config.use_legacy_max_tokens {
            "max_tokens"
        } else {
            "max_completion_tokens"
        })
    }

    fn message_program_policy(&self) -> Option<crate::endpoints::registry::MessageProgramPolicy> {
        Some(crate::endpoints::registry::MessageProgramPolicy::Chat)
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        endpoint: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        let turns = require_prepared_turns(request, "Chat endpoint requires at least one turn")?;
        let message_wires =
            format_chat_message_wires(request, turns, endpoint.system_prompt_list_separator)?;
        let envelope = self
            .format_program_envelope(request, endpoint)?
            .ok_or_else(|| {
                EndpointError::InvalidRequest("Chat message envelope is unavailable".into())
            })?;
        build_reserved_plan(
            envelope,
            "messages",
            message_wires,
            turns.last().and_then(|turn| turn.max_tokens),
        )
    }

    fn format_program_envelope(
        &self,
        request: &PreparedRequest<'_>,
        endpoint: &RawEndpointConfig,
    ) -> EndpointResult<Option<BodyPlan>> {
        let (turns, last) =
            require_prepared_last_turn(request, "Chat endpoint requires at least one turn")?;
        let mut payload = Map::new();
        // Reserved slot: the value is discarded, the key fixes the field's
        // insertion position, and `fill_reserved` supplies the real wires.
        payload.insert("messages".into(), Value::Null);
        payload.insert(
            "model".into(),
            Value::String(prepared_effective_model(request, last)),
        );
        payload.insert("stream".into(), Value::Bool(endpoint.streaming));
        if let Some(tools) = latest_turn_attr(turns, |turn| turn.raw_tools.as_ref()) {
            payload.insert("tools".into(), Value::Array(tools.clone()));
        }
        if let Some(max_tokens) = last.max_tokens {
            payload.insert(
                if endpoint.use_legacy_max_tokens {
                    "max_tokens"
                } else {
                    "max_completion_tokens"
                }
                .into(),
                json!(max_tokens),
            );
        }
        merge_extra(&mut payload, endpoint.extra.as_ref());
        merge_extra(&mut payload, last.extra_body.as_ref());
        ensure_openai_stream_usage(
            &mut payload,
            endpoint.per_chunk_usage && endpoint.use_server_token_count,
        );
        build_program_envelope(
            payload,
            "messages",
            if endpoint.use_legacy_max_tokens {
                "max_tokens"
            } else {
                "max_completion_tokens"
            },
            last,
            endpoint,
        )
    }

    fn format_program_wires(
        &self,
        request: &PreparedRequest<'_>,
        endpoint: &RawEndpointConfig,
    ) -> EndpointResult<Option<crate::endpoints::registry::ProgramWires>> {
        let turns = require_prepared_turns(request, "Chat endpoint requires at least one turn")?;
        let (wires, items) = format_chat_message_wires_with_items(
            request,
            turns,
            endpoint.system_prompt_list_separator,
        )?;
        Ok(Some(crate::endpoints::registry::ProgramWires {
            wires,
            items,
            // Chat carries no message-array turn boundary: a continuation
            // rewrite never has to undo an authored current turn here.
            current_turn_boundary: None,
        }))
    }

    fn renders_all_turns(&self) -> bool {
        true
    }

    fn splices_lowered_wires(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tool_call_tests {
    use super::*;

    fn chunk(delta: Value, finish_reason: Value) -> Value {
        json!({"object":"chat.completion.chunk","choices":[{
            "index":0,"delta":delta,"finish_reason":finish_reason
        }]})
    }

    fn typed_assembler(raw: u32, retained: u32) -> ChatToolCallAssembler {
        ChatToolCallAssembler::for_capture(
            NonZeroU32::new(raw).unwrap(),
            NonZeroU32::new(retained).unwrap(),
            None,
            false,
        )
    }

    fn typed_chunk(value: Value) -> ChatChunk {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn ordinary_chat_rejects_non_object_first_choice_before_returning_usage() {
        for object in ["chat.completion", "chat.completion.chunk"] {
            for prompt_tokens in [0_u64, 5] {
                for choice in [
                    Value::Null,
                    json!(1),
                    json!(true),
                    json!("invalid"),
                    json!([]),
                ] {
                    let response = ServerResponse::from_json(
                        1,
                        json!({
                            "object": object, "choices": [choice],
                            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 7}
                        }),
                    );
                    let error = ChatEndpoint.parse_response(&response).unwrap_err();
                    assert_eq!(
                        error.to_string(),
                        "invalid endpoint response: Chat first choice must be an object"
                    );
                    let integer = response.json.as_ref().unwrap()["choices"][0].is_i64()
                        || response.json.as_ref().unwrap()["choices"][0].is_u64();
                    assert_eq!(
                        matches!(error, EndpointError::ObservedInvalidResponse { .. }),
                        integer
                    );
                }
            }
        }
    }

    #[test]
    fn ordinary_chat_preserves_valid_contentless_usage_including_zero() {
        for object in ["chat.completion", "chat.completion.chunk"] {
            for prompt_tokens in [0_u64, 5] {
                for choices in [None, Some(json!([])), Some(json!([{}]))] {
                    let mut body = json!({
                        "object": object,
                        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 7}
                    });
                    if let Some(choices) = choices {
                        body["choices"] = choices;
                    }
                    let parsed = ChatEndpoint
                        .parse_response(&ServerResponse::from_json(1, body))
                        .unwrap()
                        .unwrap();
                    assert!(parsed.data.is_none());
                    assert_eq!(parsed.usage.unwrap()["prompt_tokens"], prompt_tokens);
                }
            }
        }
    }

    #[test]
    fn ordinary_chat_keeps_first_choice_processing_and_unknown_object_fallback() {
        for prompt_tokens in [0_u64, 5] {
            for object in ["chat.completion", "chat.completion.chunk"] {
                let mut first = json!({"index": 0});
                first[if object == "chat.completion" {
                    "message"
                } else {
                    "delta"
                }] = json!({"role": "assistant", "content": "ok"});
                let parsed = ChatEndpoint
                    .parse_response(&ServerResponse::from_json(
                        1,
                        json!({
                            "object": object, "choices": [first, 1],
                            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 7}
                        }),
                    ))
                    .unwrap()
                    .unwrap();
                assert!(matches!(parsed.data, Some(ResponseData::Text { text }) if text == "ok"));
                assert_eq!(parsed.usage.unwrap()["prompt_tokens"], prompt_tokens);
            }
            for object in [None, Some("proxy.error")] {
                let mut body = json!({
                    "choices": [1], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 7}
                });
                if let Some(object) = object {
                    body["object"] = json!(object);
                }
                let parsed = ChatEndpoint
                    .parse_response(&ServerResponse::from_json(1, body))
                    .unwrap()
                    .unwrap();
                assert!(parsed.data.is_none());
                assert_eq!(parsed.usage.unwrap()["prompt_tokens"], prompt_tokens);
            }
        }
    }

    #[test]
    fn complete_chat_json_matches_litellm_1_93_omitted_and_null_defaults() {
        // litellm 1.93's omitted-and-null defaults.
        for value in [
            json!({"choices":[{"message":{"content":"answer"}}]}),
            json!({"object":null,"choices":[{"index":null,"finish_reason":null,
                "message":{"role":null,"content":"answer"}}]}),
        ] {
            let mut assembler = typed_assembler(4096, 4096);
            assembler.push_complete_chat(&value).unwrap();
            let result = assembler.finish_capture();
            assert_eq!(result.failure, None);
            assert_eq!(result.finish, Some(FinishReason::Stop));
            assert_eq!(result.message.unwrap().content.as_deref(), Some("answer"));
        }
    }

    #[test]
    fn complete_chat_json_uses_the_bounded_message_and_tool_semantics() {
        let complete = json!({"object":"chat.completion","choices":[{
            "index":0,"message":{"role":"assistant","content":"answer","reasoning_content":"reason",
                "tool_calls":[{"id":"call","type":"function","function":{"name":"echo","arguments":"{}"}}]},
            "finish_reason":"tool_calls"}]});
        let mut assembler = typed_assembler(4096, 4096);
        assembler.push_complete_chat(&complete).unwrap();
        let result = assembler.finish_capture();
        assert_eq!(result.failure, None);
        let message = result.message.unwrap();
        assert_eq!(message.content.as_deref(), Some("answer"));
        assert_eq!(message.tool_calls[0].id.as_str(), "call");
        assert_eq!(message.tool_calls[0].function.arguments, "{}");
        for bad in [
            json!({"object":"chat.completion","choices":[]}),
            json!({"object":"chat.completion","choices":[{"message":42}]}),
            json!({"object":"chat.completion","choices":[{"index":0,"message":{"role":"invalid-role"},"finish_reason":"stop"}]}),
            json!({"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"x".repeat(4096)},"finish_reason":"stop"}]}),
        ] {
            let mut assembler = typed_assembler(4096, 64);
            assert!(assembler.push_complete_chat(&bad).is_err());
            assert!(assembler.finish_capture().failure.is_some());
        }
    }

    #[test]
    fn typed_capture_history_units_and_retained_capacity_are_independent() {
        let header = chunk(
            json!({"content":"c","tool_calls":[{"index":0,"id":"i".repeat(256),"type":"function","function":{"name":"n".repeat(256),"arguments":"{}"}}]}),
            json!("tool_calls"),
        );
        let mut exact = typed_assembler(4096, 4096);
        exact.push_chunk(&typed_chunk(header.clone())).unwrap();
        assert!(exact.retained_bytes() > 3);
        assert!(exact.retained_bytes() <= 4096);
        let capture = exact.finish_capture();
        assert_eq!(capture.history_content_bytes, 3);
        assert_eq!(capture.failure, None);
        assert_eq!(capture.message.unwrap().tool_calls.len(), 1);
        let mut short = typed_assembler(4096, 512);
        assert_eq!(
            short.push_chunk(&typed_chunk(header)),
            Err(DispatchFailure::CaptureOverflow {
                kind: CaptureOverflowKind::ResponseBytes
            })
        );
        let retained = short.retained_bytes();
        assert!(
            short
                .push_chunk(&typed_chunk(chunk(
                    json!({"content":"never copied"}),
                    Value::Null
                )))
                .is_err()
        );
        assert_eq!(short.retained_bytes(), retained);
        let capture = short.finish_capture();
        assert_eq!(capture.history_content_bytes, 1);
        assert_eq!(
            capture.failure,
            Some(DispatchFailure::CaptureOverflow {
                kind: CaptureOverflowKind::ResponseBytes
            })
        );
    }

    #[test]
    fn typed_capture_reclaims_geometric_slack_for_later_tool_fields() {
        let frames = [
            chunk(json!({"content": "x".repeat(512)}), Value::Null),
            chunk(json!({"content": "x"}), Value::Null),
            chunk(
                json!({"tool_calls": [{
                    "index": 0, "id": "i", "type": "function",
                    "function": {"name": "f", "arguments": "{}"}
                }]}),
                json!("tool_calls"),
            ),
        ];
        let raw_bytes: usize = frames
            .iter()
            .map(|frame| serde_json::to_vec(frame).unwrap().len())
            .sum();
        assert!(raw_bytes < 1024, "whole stream fits the raw allowance");
        let mut assembler = typed_assembler(1024, 1024);
        for frame in frames {
            assembler.push_chunk(&typed_chunk(frame)).unwrap();
            assert!(assembler.retained_bytes() <= 1024);
        }
        let result = assembler.finish_capture();
        assert_eq!(result.failure, None);
        assert_eq!(result.history_content_bytes, 515);
        let message = result.message.unwrap();
        assert_eq!(message.content.as_deref(), Some("x".repeat(513).as_str()));
        assert_eq!(message.tool_calls[0].id.as_str(), "i");
        assert_eq!(message.tool_calls[0].function.name, "f");
        assert_eq!(message.tool_calls[0].function.arguments, "{}");
    }

    #[test]
    fn typed_capture_geometric_growth_bounds_reserve_operations() {
        // The fixture measures geometric growth below allocation pressure:
        // 4096 content bytes fit an explicit 8192-byte retained envelope.
        // Cumulative history policy is not this per-response allocation budget.
        let mut assembler = typed_assembler(8192, 8192);
        let delta = typed_chunk(chunk(json!({"content": "x"}), Value::Null));
        for _ in 0..4096 {
            assembler.push_chunk(&delta).unwrap();
            assert!(assembler.retained_bytes() <= 8192);
        }
        // Count actual try_reserve_exact calls, not allocations in typed decoding.
        assert!(assembler.capture.as_ref().unwrap().reserve_operations <= 13);
        assembler
            .push_chunk(&typed_chunk(chunk(json!({}), json!("stop"))))
            .unwrap();
        let result = assembler.finish_capture();
        assert_eq!(result.failure, None);
        assert_eq!(result.history_content_bytes, 4096);
        assert_eq!(result.message.unwrap().content.unwrap().len(), 4096);
    }

    fn assert_call_index(assembler: &ChatToolCallAssembler) {
        fn walk(
            slots: &[IndexedToolCall],
            root: Option<usize>,
            lower: Option<usize>,
            upper: Option<usize>,
            seen: &mut [bool],
        ) -> u8 {
            let Some(root) = root else {
                return 0;
            };
            assert!(!seen[root], "index links must not cycle");
            seen[root] = true;
            let slot = &slots[root];
            assert!(lower.is_none_or(|bound| slot.index > bound));
            assert!(upper.is_none_or(|bound| slot.index < bound));
            let left = walk(slots, slot.left, lower, Some(slot.index), seen);
            let right = walk(slots, slot.right, Some(slot.index), upper, seen);
            assert!(left.abs_diff(right) <= 1);
            assert_eq!(slot.height, 1 + left.max(right));
            slot.height
        }
        let mut seen = vec![false; assembler.typed_calls.len()];
        walk(
            &assembler.typed_calls,
            assembler.capture.as_ref().unwrap().call_root,
            None,
            None,
            &mut seen,
        );
        assert!(seen.into_iter().all(|visited| visited));
    }

    #[test]
    fn empty_argument_lookup_matches_a_linear_scan_across_rotations() {
        let mut assembler = typed_assembler(1_000_000, 1_000_000);
        // A rotation-heavy admission order, with a mix of empty and non-empty
        // accumulated arguments.
        for index in [3_usize, 1, 5, 0, 4, 2, 7, 6, 9, 8] {
            let arguments = if index % 3 == 0 { "{}" } else { "" };
            assembler
                .push_chunk(&typed_chunk(chunk(
                    json!({"tool_calls":[{
                        "index":index,"id":format!("call-{index}"),"type":"function",
                        "function":{"name":"f","arguments":arguments}
                    }]}),
                    Value::Null,
                )))
                .unwrap();
        }
        for index in 0..12 {
            let expected = assembler
                .typed_calls
                .iter()
                .any(|call| call.index == index && call.pending.arguments.is_empty());
            assert_eq!(
                assembler.has_empty_argument_call(index),
                expected,
                "index {index}"
            );
        }
        // A capture-less assembler has admitted no calls at all.
        let empty = ChatToolCallAssembler::new(4096).unwrap();
        assert!(!empty.has_empty_argument_call(0));
    }

    #[test]
    fn typed_capture_index_matches_map_for_rotations_and_adversarial_orders() {
        let mut random: Vec<usize> = (0..256).collect();
        let mut seed = 1940_u64;
        for i in (1..random.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            random.swap(i, seed as usize % (i + 1));
        }
        for order in [
            vec![0, 1, 2],
            vec![2, 1, 0],
            vec![2, 0, 1],
            vec![0, 2, 1],
            (0..256).collect(),
            (0..256).rev().collect(),
            random.clone(),
            random.iter().map(|index| index * 3).collect(),
        ] {
            let mut assembler = typed_assembler(1_000_000, 1_000_000);
            let mut oracle = BTreeMap::new();
            for index in &order {
                assembler
                    .push_chunk(&typed_chunk(chunk(
                        json!({"tool_calls":[{
                            "index":index,"id":format!("call-{index}"),"type":"function",
                            "function":{"name":"f","arguments":"{}"}
                        }]}),
                        Value::Null,
                    )))
                    .unwrap();
                oracle.insert(*index, "{}".to_owned());
                assert_call_index(&assembler);
            }
            for index in order.iter().rev() {
                assembler
                    .push_chunk(&typed_chunk(chunk(
                        json!({"tool_calls":[{
                            "index":index,"function":{"arguments":" "}
                        }]}),
                        Value::Null,
                    )))
                    .unwrap();
                oracle.get_mut(index).unwrap().push(' ');
                assert_call_index(&assembler);
            }
            let actual: BTreeMap<_, _> = assembler
                .typed_calls
                .iter()
                .map(|slot| (slot.index, slot.pending.arguments.clone()))
                .collect();
            assert_eq!(actual, oracle);
            assembler
                .push_chunk(&typed_chunk(chunk(json!({}), json!("tool_calls"))))
                .unwrap();
            let result = assembler.finish_capture();
            if oracle.keys().copied().eq(0..oracle.len()) {
                assert_eq!(result.failure, None);
                let message = result.message.unwrap();
                for (index, call) in message.tool_calls.iter().enumerate() {
                    assert_eq!(call.id.as_str(), format!("call-{index}"));
                    assert_eq!(call.function.arguments, oracle[&index]);
                }
            } else {
                assert_eq!(result.failure, Some(DispatchFailure::MalformedStream));
            }
        }
    }

    #[test]
    fn typed_capture_more_than_32_calls_and_duplicate_ids_are_allocation_bound() {
        let calls: Vec<_> = (0..96)
            .rev()
            .map(|index| {
                json!({
                    "index":index,"id":format!("call-{index}"),"type":"function",
                    "function":{"name":"f","arguments":"{}"}
                })
            })
            .collect();
        let mut assembler = typed_assembler(65536, 65536);
        assembler
            .push_chunk(&typed_chunk(chunk(
                json!({"tool_calls":calls}),
                json!("tool_calls"),
            )))
            .unwrap();
        assert_call_index(&assembler);
        assert!(assembler.retained_bytes() <= 65536);
        let result = assembler.finish_capture();
        assert_eq!(result.failure, None);
        assert_eq!(result.message.unwrap().tool_calls.len(), 96);

        let duplicates: Vec<_> = (0..96)
            .map(|index| {
                json!({
                    "index":index,"id":"same-id","type":"function",
                    "function":{"name":"f","arguments":"{}"}
                })
            })
            .collect();
        let mut assembler = typed_assembler(65536, 65536);
        assembler
            .push_chunk(&typed_chunk(chunk(
                json!({"tool_calls":duplicates}),
                json!("tool_calls"),
            )))
            .unwrap();
        assert_eq!(
            assembler.finish_capture().failure,
            Some(DispatchFailure::MalformedStream)
        );
    }

    #[test]
    fn typed_capture_slot_and_terminal_output_capacity_cannot_escape_envelope() {
        let slot = std::mem::size_of::<IndexedToolCall>() as u32;
        let mut assembler = typed_assembler(65536, slot * 2);
        for index in 0..2 {
            assembler
                .push_chunk(&typed_chunk(chunk(
                    json!({"tool_calls":[{"index":index}]}),
                    Value::Null,
                )))
                .unwrap();
        }
        assert_call_index(&assembler);
        for _ in 0..128 {
            assembler
                .push_chunk(&typed_chunk(chunk(
                    json!({"tool_calls":[{"index":0}]}),
                    Value::Null,
                )))
                .unwrap();
        }
        assert_eq!(assembler.capture.as_ref().unwrap().capacity_reclaims, 1);
        let before = assembler.retained_bytes();
        let failure = assembler.push_chunk(&typed_chunk(chunk(
            json!({"tool_calls":[{"index":0,"id":"x"}]}),
            Value::Null,
        )));
        assert_eq!(
            failure,
            Err(DispatchFailure::CaptureOverflow {
                kind: CaptureOverflowKind::ResponseBytes
            })
        );
        assert_eq!(assembler.retained_bytes(), before);
        assert_call_index(&assembler);
        assert!(
            assembler
                .push_chunk(&typed_chunk(chunk(
                    json!({"tool_calls":[{"index":u64::MAX}]}),
                    Value::Null
                )))
                .is_err()
        );
        assert_eq!(assembler.retained_bytes(), before);

        let mut assembler = typed_assembler(65536, slot + 4);
        assembler
            .push_chunk(&typed_chunk(chunk(
                json!({"tool_calls":[{
                    "index":0,"id":"i","type":"function","function":{"name":"f","arguments":"{}"}
                }]}),
                json!("tool_calls"),
            )))
            .unwrap();
        assert_eq!(
            assembler.finish_capture().failure,
            Some(DispatchFailure::CaptureOverflow {
                kind: CaptureOverflowKind::ResponseBytes
            })
        );

        let mut sparse = typed_assembler(65536, 65536);
        assert_eq!(
            sparse.push_chunk(&typed_chunk(chunk(
                json!({"tool_calls":[{"index":u64::MAX}]}),
                Value::Null
            ))),
            Err(DispatchFailure::MalformedStream)
        );
        assert_eq!(sparse.retained_bytes(), 0);
        assert!(sparse.typed_calls.is_empty());
    }

    #[test]
    fn typed_capture_rejects_hostile_output_and_parses_terminal_reasons() {
        let mut seed = 1876_u64;
        let mut indexes = vec![4096, u64::MAX];
        for _ in 0..512 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            indexes.push(seed | 32);
        }
        for index in indexes {
            let mut assembler = typed_assembler(4096, 4096);
            assert_eq!(
                assembler.push_chunk(&typed_chunk(chunk(
                    json!({"tool_calls":[{"index":index}]}),
                    Value::Null
                ))),
                Err(DispatchFailure::MalformedStream)
            );
        }
        let mut assembler = ChatToolCallAssembler::for_capture(
            NonZeroU32::new(65536).unwrap(),
            NonZeroU32::new(65536).unwrap(),
            NonZeroU32::new(32),
            false,
        );
        let calls: Vec<_> = (0..33).map(|index| json!({"index":index})).collect();
        assert_eq!(
            assembler.push_chunk(&typed_chunk(chunk(
                json!({"tool_calls":calls}),
                Value::Null
            ))),
            Err(DispatchFailure::TooManyToolCalls)
        );
        let mut oversize_arguments = typed_assembler(4096, 4096);
        let oversize = typed_chunk(chunk(
            json!({
                "tool_calls": [{
                    "index": 0,
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": "x".repeat(5000)}
                }]
            }),
            Value::Null,
        ));
        assert_eq!(
            oversize_arguments.push_chunk(&oversize),
            Err(DispatchFailure::CaptureOverflow {
                kind: CaptureOverflowKind::ResponseBytes
            }),
        );
        for bytes in [1, 2, 63, 64, 127] {
            let mut assembler = typed_assembler(bytes, bytes);
            let oversize = typed_chunk(chunk(
                json!({"content":"x".repeat(bytes as usize + 1)}),
                Value::Null,
            ));
            assert_eq!(
                assembler.push_chunk(&oversize),
                Err(DispatchFailure::CaptureOverflow {
                    kind: CaptureOverflowKind::ResponseBytes
                })
            );
            assert!(assembler.retained_bytes() <= bytes as usize);
        }
        for (reason, expected) in [
            ("stop", FinishReason::Stop),
            ("length", FinishReason::Length),
            ("content_filter", FinishReason::ContentFilter),
            ("provider_specific", FinishReason::Other),
        ] {
            let mut assembler = typed_assembler(4096, 4096);
            assembler
                .push_chunk(&typed_chunk(chunk(json!({"content":"c"}), json!(reason))))
                .unwrap();
            assert_eq!(assembler.finish_capture().finish, Some(expected));
        }
        let mut assembler = typed_assembler(4096, 4096);
        assembler
            .push_chunk(&typed_chunk(chunk(json!({"content":"c"}), json!("stop"))))
            .unwrap();
        assert_eq!(
            assembler.push_chunk(&typed_chunk(chunk(json!({"content":"late"}), Value::Null))),
            Err(DispatchFailure::MalformedStream)
        );
    }

    /// The live stream tail from inference-api.example.com for nvidia/moonshotai/kimi-k3,
    /// untrimmed and byte-identical to the capture: two tool-call chunks with empty content,
    /// the empty-delta finish, then the zero-index usage trailer. Shared with the runtime
    /// transport tests.
    const LIVE_TAIL: &str =
        include_str!("../../../tests/endpoints/fixtures/chat_usage_trailer_live_tail.ndjson");
    const LIVE_TOOL_CALL_0: usize = 0;
    const LIVE_TOOL_CALL_1: usize = 1;
    const LIVE_FINISH: usize = 2;
    const LIVE_TRAILER: usize = 3;

    fn live(frame: usize) -> Value {
        serde_json::from_str(LIVE_TAIL.lines().nth(frame).unwrap()).unwrap()
    }

    /// The live trailer with exactly one conjunct of the tolerance broken; usage is kept
    /// unless usage itself is the broken conjunct.
    fn broken_trailers() -> Vec<(&'static str, Value)> {
        let edit = |label: &'static str, change: fn(&mut Value)| {
            let mut frame = live(LIVE_TRAILER);
            change(&mut frame);
            (label, frame)
        };
        vec![
            edit("index 1", |f| f["choices"][0]["index"] = json!(1)),
            edit("missing index", |f| {
                f["choices"][0].as_object_mut().unwrap().remove("index");
            }),
            edit("two choices", |f| {
                let choice = f["choices"][0].clone();
                f["choices"].as_array_mut().unwrap().push(choice);
            }),
            edit("choice token_ids", |f| {
                f["choices"][0]["token_ids"] = json!([7])
            }),
            edit("choice prompt_token_ids", |f| {
                f["choices"][0]["prompt_token_ids"] = json!([7])
            }),
            edit("top-level prompt_token_ids", |f| {
                f["prompt_token_ids"] = json!([7])
            }),
            edit("content", |f| {
                f["choices"][0]["delta"]["content"] = json!("late")
            }),
            edit("reasoning_content", |f| {
                f["choices"][0]["delta"]["reasoning_content"] = json!("late")
            }),
            edit("reasoning", |f| {
                f["choices"][0]["delta"]["reasoning"] = json!("late")
            }),
            edit("function_call", |f| {
                f["choices"][0]["delta"]["function_call"] = json!({})
            }),
            edit(
                "tool_calls",
                |f| f["choices"][0]["delta"]["tool_calls"] = json!([{"index":2,"id":"bash_2","type":"function","function":{"name":"bash","arguments":"{}"}}]),
            ),
            edit("contradicting finish", |f| {
                f["choices"][0]["finish_reason"] = json!("stop")
            }),
            edit("non-assistant role", |f| {
                f["choices"][0]["delta"]["role"] = json!("user")
            }),
            edit("no usage", |f| {
                f.as_object_mut().unwrap().remove("usage");
            }),
            edit("null usage", |f| f["usage"] = Value::Null),
        ]
    }

    /// The live trailer echoing its terminal fields with an empty payload: the
    /// latched finish reason (also under the upstream's `native_finish_reason`
    /// key), an assistant role and empty content/reasoning strings — the shape
    /// OpenRouter's deepseek/deepseek-v4.1-flash upstreams send.
    fn echoed_trailer() -> Value {
        let mut echoed = live(LIVE_TRAILER);
        echoed["choices"][0]["finish_reason"] = json!("tool_calls");
        echoed["choices"][0]["native_finish_reason"] = json!("tool_calls");
        echoed["choices"][0]["delta"]["role"] = json!("assistant");
        echoed["choices"][0]["delta"]["content"] = json!("");
        echoed["choices"][0]["delta"]["reasoning"] = json!("");
        echoed["choices"][0]["delta"]["reasoning_content"] = json!("");
        echoed
    }

    #[test]
    fn typed_capture_ignores_only_a_content_free_usage_trailer_after_finish() {
        let finished = || {
            let mut assembler = typed_assembler(4096, 4096);
            for frame in [LIVE_TOOL_CALL_0, LIVE_TOOL_CALL_1, LIVE_FINISH] {
                assembler.push_chunk(&typed_chunk(live(frame))).unwrap();
            }
            assembler
        };
        let control = finished().finish_capture();
        assert_eq!(control.failure, None);
        assert_eq!(control.finish, Some(FinishReason::ToolCalls));
        assert_eq!(control.message.as_ref().unwrap().tool_calls.len(), 2);

        let mut trailed = finished();
        assert_eq!(
            trailed.push_chunk(&typed_chunk(live(LIVE_TRAILER))),
            Ok(()),
            "the content-free usage trailer is not a malformed stream"
        );
        assert_eq!(trailed.finish_capture(), control);
        // Both paths accept an empty `usage` object.
        let mut empty_usage = live(LIVE_TRAILER);
        empty_usage["usage"] = json!({});
        let mut trailed_empty = finished();
        assert_eq!(
            trailed_empty.push_chunk(&typed_chunk(empty_usage)),
            Ok(()),
            "an empty usage object decodes and is tolerated"
        );
        assert_eq!(trailed_empty.finish_capture(), control);

        // Echoed terminal fields are not an amendment; the unmodeled
        // `native_finish_reason` key is one this codec cannot see.
        let mut trailed_echo = finished();
        assert_eq!(
            trailed_echo.push_chunk(&typed_chunk(echoed_trailer())),
            Ok(()),
            "a trailer echoing the latched finish with empty delta fields is tolerated"
        );
        assert_eq!(trailed_echo.finish_capture(), control);

        for (label, frame) in broken_trailers() {
            assert_eq!(
                finished().push_chunk(&typed_chunk(frame)),
                Err(DispatchFailure::MalformedStream),
                "a trailer with {label} after the finish is malformed"
            );
        }

        let mut two_choices = live(LIVE_TOOL_CALL_1);
        let choice = two_choices["choices"][0].clone();
        two_choices["choices"].as_array_mut().unwrap().push(choice);
        let mut early = typed_assembler(4096, 4096);
        early
            .push_chunk(&typed_chunk(live(LIVE_TOOL_CALL_0)))
            .unwrap();
        assert_eq!(
            early.push_chunk(&typed_chunk(two_choices)),
            Err(DispatchFailure::MalformedStream),
            "a two-choice chunk before the finish is malformed"
        );
    }

    #[test]
    fn typed_capture_validation_refuses_unbounded_frame_extras() {
        assert_eq!(
            validate_chat_capture("anthropic", true, None),
            Err(ChatCaptureValidationError::Dialect)
        );
        assert_eq!(
            validate_chat_capture("responses", false, None),
            Err(ChatCaptureValidationError::Streaming)
        );
        for name in ["logprobs", "top_logprobs"] {
            let extra = Map::from_iter([(name.to_owned(), json!(true))]);
            assert_eq!(
                validate_chat_capture("chat", true, Some(&extra)),
                Err(ChatCaptureValidationError::Logprobs)
            );
        }
        assert_eq!(validate_chat_capture("chat", true, None), Ok(()));
    }

    fn assemble(frames: &[Value]) -> EndpointResult<ChatToolCallResponse> {
        let mut assembler = ChatToolCallAssembler::new(4096)?;
        for frame in frames {
            assembler.push(frame)?;
        }
        assembler.finish()
    }

    #[test]
    fn replay_concatenates_same_index_tool_call_name_fragments() {
        // Deliberate divergence: the pinned oracle REPLACES the tool-call name
        // on every fragment, so same-index fragments "look","up" replay as
        // "up"; native concatenates to "lookup", preserving fragmented names.
        // Both behaviors agree when exactly one nonempty name rides the first
        // delta for an index. A re-sent whole name ("lookup","lookup") replays
        // as oracle "lookup" vs native "lookuplookup": native treats the
        // repeated value as another fragment rather than deduplicating it.
        let mut content = Vec::new();
        let mut calls = BTreeMap::new();
        let choice = |name: &str| {
            json!({"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":name}}]}})
                .as_object()
                .unwrap()
                .clone()
        };
        absorb_chat_choice(
            Some("chat.completion.chunk"),
            &choice("look"),
            &mut content,
            &mut calls,
        );
        absorb_chat_choice(
            Some("chat.completion.chunk"),
            &choice("up"),
            &mut content,
            &mut calls,
        );
        assert_eq!(calls[&0]["function"]["name"], "lookup");
    }

    #[test]
    fn structured_chat_debug_omits_model_content_and_provider_ids() {
        let mut assembler = ChatToolCallAssembler::new(4096).unwrap();
        assembler
            .push(&chunk(
                json!({"content":"private-canary", "tool_calls":[{
                    "index":0, "id":"call-private-canary", "type":"function",
                    "function":{"name":"shell", "arguments":"{\"command\":\"private-canary\"}"}
                }]}),
                json!("tool_calls"),
            ))
            .unwrap();
        assert!(!format!("{assembler:?}").contains("private-canary"));
        let response = assembler.finish().unwrap();
        assert!(!format!("{response:?}").contains("private-canary"));
    }

    #[test]
    fn ordinary_chat_preserves_non_stop_plain_completions() {
        for reason in ["length", "content_filter"] {
            let frame = chunk(
                json!({"role":"assistant", "content":"partial"}),
                json!(reason),
            );
            let record = RequestRecord {
                responses: vec![ServerResponse::from_json(1, frame)],
            };
            let turn = ChatEndpoint
                .build_assistant_turn(&record)
                .unwrap()
                .unwrap_or_else(|| panic!("ordinary {reason} completion must be retained"));
            assert_eq!(turn.role.as_deref(), Some("assistant"), "{reason}");
            assert_eq!(turn.texts.len(), 1, "{reason}");
            assert_eq!(turn.texts[0].contents, ["partial"], "{reason}");
        }
    }

    #[test]
    fn ordinary_chat_preserves_legacy_function_calls() {
        let full = json!({"object":"chat.completion", "choices":[{
            "index":0, "finish_reason":"function_call", "message":{
                "role":"assistant", "content":null,
                "function_call":{"name":"shell", "arguments":"{\"a\":1}"}
            }
        }]});
        let record = RequestRecord {
            responses: vec![ServerResponse::from_json(1, full)],
        };
        let turn = ChatEndpoint.build_assistant_turn(&record).unwrap().unwrap();
        assert_eq!(
            turn.raw_messages.as_ref().unwrap()[0]["tool_calls"][0]["function"]["name"],
            "shell"
        );
        assert_eq!(
            turn.raw_messages.as_ref().unwrap()[0]["tool_calls"][0]["function"]["arguments"],
            "{\"a\":1}"
        );

        let frames = [
            chunk(
                json!({"function_call":{"name":"sh", "arguments":"{\"a\":"}}),
                Value::Null,
            ),
            chunk(
                json!({"function_call":{"name":"ell", "arguments":"1}"}}),
                json!("function_call"),
            ),
        ];
        let record = RequestRecord {
            responses: frames
                .into_iter()
                .map(|frame| ServerResponse::from_json(1, frame))
                .collect(),
        };
        let turn = ChatEndpoint.build_assistant_turn(&record).unwrap().unwrap();
        assert_eq!(
            turn.raw_messages.as_ref().unwrap()[0]["tool_calls"][0]["function"]["name"],
            "shell"
        );
        assert_eq!(
            turn.raw_messages.as_ref().unwrap()[0]["tool_calls"][0]["function"]["arguments"],
            "{\"a\":1}"
        );
    }

    #[test]
    fn interleaved_stream_preserves_ids_order_arguments_and_finish_reason() {
        let frames = [
            chunk(
                json!({"role":"assistant","content":"checking ","tool_calls":[
                    {"index":1,"id":"call_b","type":"function","function":{"name":"shell","arguments":"{\"command\":\"b"}},
                    {"index":0,"id":"call_a","type":"function","function":{"name":"she","arguments":"{\"command\":\"a"}}
                ]}),
                Value::Null,
            ),
            chunk(
                json!({"content":"now","tool_calls":[
                    {"index":0,"function":{"name":"ll","arguments":"\"}"}},
                    {"index":1,"function":{"arguments":"\"}"}}
                ]}),
                Value::Null,
            ),
            chunk(json!({}), json!("tool_calls")),
            json!({"object":"chat.completion.chunk","choices":[],"usage":{"completion_tokens":10}}),
        ];
        let response = assemble(&frames).unwrap();
        assert_eq!(response.finish_reason, "tool_calls");
        assert_eq!(
            response.message,
            json!({
                "role":"assistant", "content":"checking now", "tool_calls":[
                    {"id":"call_a","type":"function","function":{"name":"shell","arguments":"{\"command\":\"a\"}"}},
                    {"id":"call_b","type":"function","function":{"name":"shell","arguments":"{\"command\":\"b\"}"}}
                ]
            })
        );
        let record = RequestRecord {
            responses: frames
                .iter()
                .cloned()
                .map(|frame| ServerResponse::from_json(1, frame))
                .collect(),
        };
        let captured = ChatEndpoint.build_assistant_turn(&record).unwrap().unwrap();
        assert_eq!(captured.raw_messages, Some(vec![response.message]));

        let mut typed = typed_assembler(4096, 4096);
        for frame in &frames[..3] {
            typed.push_chunk(&typed_chunk(frame.clone())).unwrap();
        }
        let typed_capture = typed.finish_capture();
        assert_eq!(typed_capture.failure, None);
        assert_eq!(typed_capture.finish, Some(FinishReason::ToolCalls));
        let typed_message = typed_capture.message.unwrap();
        assert_eq!(typed_message.content.as_deref(), Some("checking now"));
        let expected = [
            ("call_a", "shell", "{\"command\":\"a\"}"),
            ("call_b", "shell", "{\"command\":\"b\"}"),
        ];
        assert_eq!(typed_message.tool_calls.len(), expected.len());
        for (call, (id, name, arguments)) in typed_message.tool_calls.iter().zip(expected) {
            assert_eq!(call.id.as_str(), id);
            assert_eq!(call.function.name, name);
            assert_eq!(call.function.arguments, arguments);
        }
    }

    #[test]
    fn complete_chat_response_and_final_text_are_supported() {
        let full = json!({"object":"chat.completion","choices":[{"index":0,"finish_reason":"tool_calls","message":{
            "role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"shell","arguments":"{}"}}]
        }}]});
        let assembled = assemble(&[full]).unwrap();
        assert_eq!(assembled.message["tool_calls"][0]["id"], "call_1");
        let text = assemble(&[chunk(
            json!({"role":"assistant","content":"done"}),
            json!("stop"),
        )])
        .unwrap();
        assert_eq!(text.finish_reason, "stop");
        assert_eq!(text.message, json!({"role":"assistant","content":"done"}));
    }

    #[test]
    fn incomplete_or_invalid_calls_fail_before_any_message_is_exposed() {
        let valid = json!({"index":0,"id":"call_1","type":"function","function":{"name":"shell","arguments":"{}"}});
        for invalid in [
            json!({"index":2,"id":"call_2","type":"function","function":{"name":"shell","arguments":"{}"}}),
            json!({"index":1,"type":"function","function":{"name":"shell","arguments":"{}"}}),
            json!({"index":1,"id":"call_1","type":"function","function":{"name":"shell","arguments":"{}"}}),
            json!({"index":1,"id":"call_2","type":"function","function":{"name":"shell","arguments":"{\"command\":"}}),
            json!({"index":1,"id":"call_2","type":"function","function":{"name":"shell","arguments":"[]"}}),
            json!({"index":1,"id":"call_2","type":"function","function":{"name":"","arguments":"{}"}}),
            json!({"index":1,"id":"call_2","function":{"name":"shell","arguments":"{}"}}),
            json!({"index":1,"id":"bad id","type":"function","function":{"name":"shell","arguments":"{}"}}),
        ] {
            let frames = [chunk(
                json!({"tool_calls":[valid.clone(), invalid]}),
                json!("tool_calls"),
            )];
            assert!(
                assemble(&frames).is_err(),
                "invalid second call must invalidate the full response"
            );
        }
        assert!(assemble(&[chunk(json!({"tool_calls":[valid.clone()]}), Value::Null)]).is_err());
        assert!(
            assemble(&[chunk(
                json!({"tool_calls":[valid.clone()]}),
                json!("length")
            )])
            .is_err()
        );
        assert!(assemble(&[chunk(json!({"tool_calls":[valid]}), json!("stop"))]).is_err());
    }

    #[test]
    fn sglang_extension_only_frame_is_metadata_for_both_assemblers() {
        let extension = json!({
            "object": "chat.completion.chunk",
            "choices": [],
            "sglext": {"spec_tokens_details": {"spec_verify_ct": 1}}
        });
        let usage = json!({
            "object": "chat.completion.chunk",
            "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        });
        let frames = [
            chunk(json!({"content": "hi"}), Value::Null),
            chunk(json!({}), json!("stop")),
            extension,
            usage,
        ];
        assert_eq!(assemble(&frames).unwrap().message["content"], "hi");

        let mut typed = typed_assembler(4096, 4096);
        for frame in frames {
            typed.push_chunk(&typed_chunk(frame)).unwrap();
        }
        let capture = typed.finish_capture();
        assert_eq!(capture.failure, None);
        assert_eq!(capture.finish, Some(FinishReason::Stop));
        assert_eq!(
            capture.message.as_ref().unwrap().content.as_deref(),
            Some("hi")
        );

        for sglext in [Value::Null, json!(1), json!([])] {
            let standalone = json!({
                "object": "chat.completion.chunk",
                "choices": [],
                "sglext": sglext
            });
            assert!(assemble(std::slice::from_ref(&standalone)).is_err());
            let mut typed = typed_assembler(4096, 4096);
            assert_eq!(
                typed.push_chunk(&typed_chunk(standalone)),
                Err(DispatchFailure::MalformedStream)
            );

            for mut frame in [
                chunk(json!({"content": "hi"}), Value::Null),
                json!({
                    "object": "chat.completion.chunk",
                    "choices": [],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                }),
            ] {
                frame["sglext"] = sglext.clone();
                let mut generic = ChatToolCallAssembler::new(4096).unwrap();
                generic.push(&frame).unwrap();
                let mut typed = typed_assembler(4096, 4096);
                typed.push_chunk(&typed_chunk(frame)).unwrap();
            }
        }
    }

    #[test]
    fn assembler_ignores_only_a_content_free_usage_trailer_after_finish() {
        let tail: Vec<Value> = [LIVE_TOOL_CALL_0, LIVE_TOOL_CALL_1, LIVE_FINISH]
            .into_iter()
            .map(live)
            .collect();
        let control = assemble(&tail).unwrap();
        assert_eq!(control.finish_reason, "tool_calls");
        assert_eq!(control.message["tool_calls"].as_array().unwrap().len(), 2);
        let with = |frame: Value| {
            let mut frames = tail.clone();
            frames.push(frame);
            assemble(&frames)
        };
        assert_eq!(with(live(LIVE_TRAILER)).unwrap(), control);
        // Echoed terminal fields are not an amendment; `native_finish_reason`
        // holds the upstream's own finish vocabulary, which this path never
        // reads before the finish, so its value is unconstrained.
        assert_eq!(with(echoed_trailer()).unwrap(), control);
        // An explicit-null finish key reads as absent.
        let mut null_finish = live(LIVE_TRAILER);
        null_finish["choices"][0]["finish_reason"] = Value::Null;
        assert_eq!(with(null_finish).unwrap(), control);
        // A `native_finish_reason` in the upstream's own vocabulary (recorded
        // from an OpenRouter relay: `finish_reason: "stop"` with
        // `native_finish_reason: "completed"`) is metadata, not an amendment.
        let mut native_vocabulary = live(LIVE_TRAILER);
        native_vocabulary["choices"][0]["native_finish_reason"] = json!("completed");
        assert_eq!(with(native_vocabulary).unwrap(), control);
        // A non-object `delta` still fails.
        let mut scalar_delta = live(LIVE_TRAILER);
        scalar_delta["choices"][0]["delta"] = json!(5);
        assert!(
            with(scalar_delta).is_err(),
            "a trailer with a non-object delta fails"
        );
        for (label, frame) in broken_trailers() {
            assert!(
                with(frame).is_err(),
                "a trailer with {label} after the finish fails"
            );
        }
        // Unknown choice or delta keys still fail, even when null-valued.
        let mut frame = live(LIVE_TRAILER);
        frame["choices"][0]["logprobs"] = Value::Null;
        assert!(with(frame).is_err(), "a trailer choice with logprobs fails");
        let mut frame = live(LIVE_TRAILER);
        frame["choices"][0]["delta"]["refusal"] = Value::Null;
        assert!(with(frame).is_err(), "a trailer delta with any key fails");
        // The bounded predicate requires a `usage` object: a non-object,
        // non-array `usage` completes neither path, matching the typed
        // decoder. The typed decoder fills the struct positionally from an
        // array form, so `[]` fails only on this path; the divergence is
        // deliberate.
        for usage in [json!(false), json!(0), json!("counts"), json!([])] {
            let mut frame = live(LIVE_TRAILER);
            frame["usage"] = usage;
            assert!(
                with(frame).is_err(),
                "a trailer with non-object usage fails"
            );
        }
        // Both paths accept an empty `usage` object.
        let mut frame = live(LIVE_TRAILER);
        frame["usage"] = json!({});
        assert_eq!(with(frame).unwrap(), control);
    }

    #[test]
    fn assembler_rejects_a_trailer_shaped_frame_after_a_non_streaming_finish() {
        let completion = json!({"object":"chat.completion","choices":[{
            "index":0,
            "message":{"role":"assistant","content":"done"},
            "finish_reason":"stop"
        }]});
        let trailer = json!({"object":"chat.completion","usage":{
            "prompt_tokens":1,"completion_tokens":1,"total_tokens":2
        },"choices":[{"index":0,"delta":{}}]});
        let mut assembler = ChatToolCallAssembler::new(4096).unwrap();
        assembler.push(&completion).unwrap();
        assert!(
            assembler.push(&trailer).is_err(),
            "the usage-trailer tolerance applies only to streaming chunks"
        );
    }

    #[test]
    fn frame_byte_measurement_matches_the_serialized_length() {
        for frame in [
            json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hi"}}]}),
            json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
            json!({"a":"é💡","b":[1,2.5,null,true],"c":{"d":"\"\\\n"}}),
            json!({}),
        ] {
            let mut counter = EncodedByteCounter::default();
            serde_json::to_writer(&mut counter, &frame).unwrap();
            assert_eq!(counter.0, serde_json::to_vec(&frame).unwrap().len());
        }
    }

    #[test]
    fn malformed_frames_and_byte_limits_fail_closed() {
        let valid = chunk(
            json!({"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"shell","arguments":"{}"}}]}),
            json!("tool_calls"),
        );
        for frame in [
            json!({"object":"response","choices":[{"index":0,"delta":{}}]}),
            chunk(json!({"tool_calls":[{"id":"call_1"}]}), json!("tool_calls")),
            chunk(json!({"tool_calls":"bad"}), json!("tool_calls")),
            json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{}},{"index":1,"delta":{}}]}),
        ] {
            assert!(assemble(&[frame]).is_err());
        }
        assert!(assemble(&[valid.clone(), chunk(json!({"content":"late"}), Value::Null)]).is_err());
        let mut bounded = ChatToolCallAssembler::new(64).unwrap();
        assert!(bounded.push(&valid).is_err());
        let mut bounded = ChatToolCallAssembler::new(199).unwrap();
        let fragment = chunk(
            json!({"content":"1234567890123456789012345678901234567890"}),
            Value::Null,
        );
        for _ in 0..4 {
            bounded.push(&fragment).unwrap();
        }
        assert!(bounded.push(&fragment).is_err());
        assert!(ChatToolCallAssembler::new(0).is_err());
    }

    /// A provider-dialect stream whose frames are all well-formed but whose
    /// terminal lifecycle event never arrives finalizes as `StreamTruncated`:
    /// the full-corpus failure shape (clean transport EOF after deltas,
    /// no `message_stop`/`response.completed`). The partial content is never
    /// promoted to a message.
    #[test]
    fn provider_stream_clean_eof_before_terminal_is_stream_truncated() {
        let mut messages = typed_assembler(8192, 8192);
        for frame in [
            json!({"type":"message_start","message":{"usage":{"input_tokens":3}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}),
        ] {
            messages.push_provider_frame("messages", &frame).unwrap();
        }
        let capture = messages.finish_capture();
        assert_eq!(capture.failure, Some(DispatchFailure::StreamTruncated));
        assert!(capture.message.is_none());
        assert!(capture.finish.is_none());
        assert!(
            capture.canonical_output_observed,
            "the text delta was observed before finalization"
        );

        let mut responses = typed_assembler(8192, 8192);
        for frame in [
            json!({"type":"response.created","response":{"status":"in_progress"}}),
            json!({"type":"response.output_text.delta","delta":"partial"}),
        ] {
            responses.push_provider_frame("responses", &frame).unwrap();
        }
        let capture = responses.finish_capture();
        assert_eq!(capture.failure, Some(DispatchFailure::StreamTruncated));
        assert!(capture.message.is_none());
        assert!(capture.canonical_output_observed);
    }

    /// A tool-only truncation produces no text timing witness: the paid
    /// prefix is proven by the captured tool-call fragment alone. A complete
    /// `input` object on the start block (no argument deltas) must count.
    #[test]
    fn provider_stream_tool_only_truncation_observes_canonical_output() {
        let mut assembler = typed_assembler(8192, 8192);
        for frame in [
            json!({"type":"message_start","message":{"usage":{"input_tokens":25}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"c1","name":"bash","input":{}}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}),
        ] {
            assembler.push_provider_frame("messages", &frame).unwrap();
        }
        let capture = assembler.finish_capture();
        assert_eq!(capture.failure, Some(DispatchFailure::StreamTruncated));
        assert_eq!(capture.finish, Some(FinishReason::ToolCalls));
        assert!(capture.message.is_none());
        assert!(
            capture.canonical_output_observed,
            "the captured tool-call fragment is the paid-prefix evidence"
        );
    }

    /// A bound provider dialect whose stream ends before ANY decoded frame
    /// (empty or comment-only body) is a truncation; an unbound assembler
    /// (Chat dialect semantics) keeps the missing-finish `MalformedStream`
    /// finalization.
    #[test]
    fn provider_stream_eof_before_any_frame_is_truncated_only_when_bound() {
        let mut bound = typed_assembler(8192, 8192);
        bound.expect_provider_terminal("messages");
        let capture = bound.finish_capture();
        assert_eq!(capture.failure, Some(DispatchFailure::StreamTruncated));
        assert!(!capture.canonical_output_observed);

        let mut bound = typed_assembler(8192, 8192);
        bound.expect_provider_terminal("responses");
        assert_eq!(
            bound.finish_capture().failure,
            Some(DispatchFailure::StreamTruncated)
        );

        // A `message_start`-only stream: frames flowed (the terminal check
        // latches per frame), no canonical output was observed.
        let mut bound = typed_assembler(8192, 8192);
        bound.expect_provider_terminal("messages");
        bound
            .push_provider_frame(
                "messages",
                &json!({"type":"message_start","message":{"usage":{"input_tokens":25,"output_tokens":0}}}),
            )
            .unwrap();
        let capture = bound.finish_capture();
        assert_eq!(capture.failure, Some(DispatchFailure::StreamTruncated));
        assert!(!capture.canonical_output_observed);

        // Unbound (chat) semantics are unchanged: no terminal expectation, a
        // missing finish chunk is malformed, never "truncated".
        let unbound = typed_assembler(8192, 8192);
        assert_eq!(
            unbound.finish_capture().failure,
            Some(DispatchFailure::MalformedStream)
        );
        let mut unbound = typed_assembler(8192, 8192);
        unbound
            .push_chunk(&typed_chunk(chunk(
                json!({"content":"partial"}),
                Value::Null,
            )))
            .unwrap();
        assert_eq!(
            unbound.finish_capture().failure,
            Some(DispatchFailure::MalformedStream)
        );
    }

    /// A latched finish reason without the terminal event is still truncated,
    /// and the observed finish stays on the capture as evidence.
    #[test]
    fn provider_stream_finish_reason_without_terminal_event_is_stream_truncated() {
        let mut assembler = typed_assembler(8192, 8192);
        for frame in [
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"done"}}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}),
        ] {
            assembler.push_provider_frame("messages", &frame).unwrap();
        }
        let capture = assembler.finish_capture();
        assert_eq!(capture.failure, Some(DispatchFailure::StreamTruncated));
        assert_eq!(capture.finish, Some(FinishReason::Stop));
        assert!(capture.message.is_none());
    }

    /// A frame-level violation keeps `MalformedStream` precedence over the
    /// missing-terminal finalization, and data after the terminal event is
    /// malformed rather than truncated.
    #[test]
    fn provider_stream_frame_violations_stay_malformed_not_truncated() {
        // Latched frame violation: unknown delta type mid-stream.
        let mut assembler = typed_assembler(8192, 8192);
        assembler
            .push_provider_frame(
                "messages",
                &json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}),
            )
            .unwrap();
        assert_eq!(
            assembler.push_provider_frame(
                "messages",
                &json!({"type":"content_block_delta","index":0,"delta":{"type":"mystery"}}),
            ),
            Err(DispatchFailure::MalformedStream)
        );
        let capture = assembler.finish_capture();
        assert_eq!(capture.failure, Some(DispatchFailure::MalformedStream));

        // A finished lifecycle followed by more data is malformed.
        let mut assembler = typed_assembler(8192, 8192);
        for frame in [
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}),
            json!({"type":"message_stop"}),
        ] {
            assembler.push_provider_frame("messages", &frame).unwrap();
        }
        assert_eq!(
            assembler.push_provider_frame(
                "messages",
                &json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"late"}}),
            ),
            Err(DispatchFailure::MalformedStream)
        );
        let capture = assembler.finish_capture();
        assert_eq!(capture.failure, Some(DispatchFailure::MalformedStream));

        // A Responses `response.incomplete` terminal latches malformed at
        // push time; the missing `response.completed` does not re-label it.
        let mut assembler = typed_assembler(8192, 8192);
        assembler
            .push_provider_frame(
                "responses",
                &json!({"type":"response.output_text.delta","delta":"partial"}),
            )
            .unwrap();
        assert_eq!(
            assembler.push_provider_frame(
                "responses",
                &json!({"type":"response.incomplete","response":{"status":"incomplete"}}),
            ),
            Err(DispatchFailure::MalformedStream)
        );
        let capture = assembler.finish_capture();
        assert_eq!(capture.failure, Some(DispatchFailure::MalformedStream));
    }
}
