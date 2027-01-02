// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-neutral reduction of decoded endpoint responses into observer
//! facts and aggregated model/usage/metrics state.
//!
//! Transports decode wire records into `ServerResponse` items. This module
//! parses those items, reconciles usage, accumulates response data and endpoint
//! metrics, emits token observations, and reconstructs assistant turns.

use std::borrow::Cow;
use std::cell::Cell;

use serde_json::Value;
use uuid::Uuid;

use crate::endpoints::models::Turn;
use crate::model::exchange::dispatch::ObservedEndpointMetrics;
use crate::model::exchange::dispatch::ObservedTokenKind;
use crate::model::exchange::dispatch::ObservedUsage;
use crate::model::exchange::dispatch::RequestObserver;
use crate::model::exchange::endpoint_models::FrameKind;
use crate::model::exchange::endpoint_models::ParsedResponse;
use crate::model::exchange::endpoint_models::ResponseData;
use crate::model::exchange::measure::ModelResponseMetadata;
use crate::model::exchange::usage::UsageView;

/// Mutable state accumulated across parsed responses.
pub struct EndpointReduceAccumulators<'a> {
    /// Concatenated user-visible text across responses.
    pub response_text: &'a mut String,
    /// The rebuilt model response (content/reasoning/token-ids/errors).
    pub model_response: &'a mut ModelResponseMetadata,
    /// Endpoint-specific auxiliary metrics (video timing/memory).
    pub endpoint_metrics: &'a mut ObservedEndpointMetrics,
    /// Reconciled terminal usage counts.
    pub observed_usage: &'a mut ObservedUsage,
    /// Whether to retain cumulative usage from the first content-bearing chunk.
    pub capture_first_content_chunk_usage: bool,
}

/// Token-emission context supplied by a transport.
pub struct TokenEmitter<'a> {
    /// Request correlation id.
    pub uuid: Uuid,
    /// Whether the endpoint produces streamable tokens.
    pub produces_tokens: bool,
    /// Clock-ns when this request's dispatch started, subtracted to form the
    /// first-token delta.
    pub start_ns: i64,
    /// Measurement observer.
    pub obs: &'a dyn RequestObserver,
    /// Rebase an absolute monotonic nanosecond onto the run-relative
    /// nanosecond timeline the observer records in.
    pub to_relative_ns: &'a dyn Fn(i64) -> i64,
    /// Shared once-only first-token latch.
    pub first_token_released: &'a Cell<bool>,
    /// First-token callback taking a dispatch-relative ns delta (TTFT).
    pub on_first_token: &'a dyn Fn(i64),
}

impl TokenEmitter<'_> {
    /// Record a content-bearing frame that delivered no new tokens — the
    /// deduplicated Responses `output_text.done` placeholder. The oracle keeps
    /// that frame in `content_responses`, so inter-chunk latency and TTST walk
    /// its arrival gap while it contributes zero output tokens. Never a first
    /// token: suppression requires the part's deltas to have streamed first,
    /// so the first-token latch is deliberately untouched.
    pub fn emit_empty_content_frame(&self, at_ns: i64) {
        if !self.produces_tokens {
            return;
        }
        let at_ns = (self.to_relative_ns)(at_ns);
        self.obs.on_empty_content_frame(self.uuid, at_ns);
    }

    /// Record an opted-in explicit empty chat content frame: a zero-token
    /// content frame retained because the endpoint's `allow_empty_content`
    /// setting is on.
    ///
    /// Unlike the Responses done placeholder, this frame may be the request's
    /// FIRST frame, so it releases the first-token latch and anchors TTFT. It
    /// still contributes zero output tokens, so output-token sums and TTFO
    /// (first frame with output > 0) are unaffected.
    pub fn emit_opted_in_empty_content_frame(&self, at_ns: i64) {
        if !self.produces_tokens {
            return;
        }
        if !self.first_token_released.replace(true) {
            (self.on_first_token)(at_ns.saturating_sub(self.start_ns));
        }
        self.emit_empty_content_frame(at_ns);
    }
}

/// Classify and fold a parsed response into `acc`, returning the frame's kind.
///
/// Usage is reconciled even when the response has no content payload. `at_ns`
/// is the transport's authoritative signed frame stamp, independent of the
/// endpoint DTO's unsigned timestamp: a replay frame may precede clock zero.
pub fn reduce_parsed_response(
    parsed: &ParsedResponse,
    at_ns: i64,
    emit: &TokenEmitter<'_>,
    acc: EndpointReduceAccumulators<'_>,
) -> FrameKind {
    capture_first_content_chunk_usage(
        parsed,
        acc.capture_first_content_chunk_usage,
        acc.observed_usage,
    );
    absorb_usage(parsed, acc.observed_usage);
    absorb_echoed_token_ids(parsed, acc.model_response, acc.observed_usage);
    let Some(data) = parsed.data.as_ref() else {
        return if parsed
            .output_token_ids
            .as_deref()
            .is_some_and(|token_ids| !token_ids.is_empty())
        {
            FrameKind::TokenEmission
        } else {
            FrameKind::Null
        };
    };
    absorb_endpoint_metrics(data, acc.endpoint_metrics);
    let text = absorb_response_data(data, acc.model_response);
    acc.response_text.push_str(&text);
    let kind = data.classify();
    if emit.produces_tokens && kind == FrameKind::TokenEmission {
        if !emit.first_token_released.replace(true) {
            (emit.on_first_token)(at_ns.saturating_sub(emit.start_ns));
        }
        let at_ns = (emit.to_relative_ns)(at_ns);
        if let ResponseData::TokenIds { token_ids } = data {
            // One chunk is one frame: all its ids share a single arrival instant.
            emit.obs
                .on_output_tokens(emit.uuid, at_ns, token_ids.len() as u64);
        } else {
            emit.obs
                .on_classified_token(emit.uuid, at_ns, token_kind(data));
        }
    }
    kind
}

/// Fold an endpoint's `return_token_ids` echo into the artifact-path metadata
/// and its length into the observation.
///
/// Called before the `data` early return in [`reduce_parsed_response`]: vLLM
/// emits control-token chunks whose delta is empty, so a frame can carry IDs
/// with neither `data` nor `usage`. Retaining those frames is specific to the
/// HTTP/generic path — `ws_execution`'s `offer_parsed_response` deliberately
/// drops a parsed frame with neither `data` nor `usage` before its
/// single-occupant delivery slot, and must keep doing so, so the WebSocket
/// path does not observe echoed token IDs at all.
///
/// This emits no token observation. The same chunk's text is already reported
/// through `on_classified_token`, so counting its echoed IDs as well would
/// double count every token and corrupt TTFT and ITL. Only the `Vec` length
/// crosses the observer seam; the IDs themselves travel the
/// `ModelResponseMetadata` artifact path.
pub fn absorb_echoed_token_ids(
    parsed: &ParsedResponse,
    metadata: &mut ModelResponseMetadata,
    observed_usage: &mut ObservedUsage,
) {
    if let Some(ids) = parsed
        .output_token_ids
        .as_deref()
        .filter(|ids| !ids.is_empty())
    {
        let accumulated = metadata.output_token_ids.get_or_insert_with(Vec::new);
        accumulated.extend_from_slice(ids);
        observed_usage.output_token_ids_count = Some(accumulated.len());
    }
    // Prompt IDs are sent once, on the first streaming chunk or on the whole
    // response. First report wins so a repeat cannot concatenate a duplicate
    // prompt onto a value that is not a running total.
    if let Some(ids) = parsed
        .prompt_token_ids
        .as_deref()
        .filter(|ids| !ids.is_empty())
        && metadata.prompt_token_ids.is_none()
    {
        metadata.prompt_token_ids = Some(ids.to_vec());
    }
}

/// Preserve the first content-bearing chunk's usage under the existing opt-in.
/// This folds numeric facts only; it neither observes nor tokenizes the frame.
pub fn capture_first_content_chunk_usage(
    parsed: &ParsedResponse,
    is_enabled: bool,
    observed_usage: &mut ObservedUsage,
) {
    if !is_enabled
        || observed_usage.first_content_chunk_usage_seen
        || observed_usage.first_content_chunk_tokens.is_some()
        || !parsed
            .data
            .as_ref()
            .is_some_and(ResponseData::has_token_output)
    {
        return;
    }
    latch_first_content_chunk_usage(parsed, observed_usage);
}

/// Latch the usage of an opted-in explicit empty chat chunk as the first
/// content chunk's usage, under the existing per-chunk-usage opt-in.
///
/// With `allow_empty_content` the oracle keeps `TextResponseData(text="")`,
/// and its `first_content_chunk_completion_tokens` walks to the first
/// response where `response.data and response.usage` — a plain dataclass
/// instance is truthy even with empty text, so the empty leading chunk that
/// anchored TTFT is the one it latches. Under vLLM's
/// `continuous_usage_stats` that chunk reports `completion_tokens: 0`; the
/// oracle's `_decode_token_count` overrides the count for an explicit empty
/// first chunk and returns the whole OSL, which Rust reproduces with
/// `decode_tokens_after_explicit_empty_first_chunk`. Callers invoke this only
/// for a frame they retained under `allow_empty_content`;
/// [`capture_first_content_chunk_usage`] keeps skipping token-free frames so
/// default-off behavior is unchanged.
pub fn capture_opted_in_empty_frame_usage(
    parsed: &ParsedResponse,
    is_enabled: bool,
    observed_usage: &mut ObservedUsage,
) {
    if !is_enabled
        || observed_usage.first_content_chunk_usage_seen
        || observed_usage.first_content_chunk_tokens.is_some()
        || !parsed
            .data
            .as_ref()
            .is_some_and(ResponseData::is_explicit_empty_content)
    {
        return;
    }
    latch_first_content_chunk_usage(parsed, observed_usage);
}

fn latch_first_content_chunk_usage(parsed: &ParsedResponse, observed_usage: &mut ObservedUsage) {
    let Some(usage) = parsed
        .usage
        .as_ref()
        .and_then(UsageView::from_value)
        .filter(|usage| !usage.is_empty())
    else {
        return;
    };
    // Python stops at the first content chunk with nonempty usage, including
    // a usage object that has no completion-token count.
    observed_usage.first_content_chunk_usage_seen = true;
    observed_usage.first_content_chunk_tokens = usage
        .completion_tokens()
        .and_then(|value| usize::try_from(value).ok());
}

/// Classify a response chunk as reasoning or output for token emission.
pub fn token_kind(data: &ResponseData) -> ObservedTokenKind {
    match data {
        // A frame carrying both reasoning and non-empty content is the
        // reasoning-to-content transition chunk: the oracle's TTFO qualifies
        // on non-empty content regardless of reasoning, so the frame must
        // register on the output channel too.
        ResponseData::Reasoning {
            content: Some(content),
            reasoning,
        } if !reasoning.is_empty() && !content.is_empty() => ObservedTokenKind::Mixed,
        ResponseData::Reasoning { reasoning, .. } if !reasoning.is_empty() => {
            ObservedTokenKind::Reasoning
        }
        _ => ObservedTokenKind::Output,
    }
}

/// Fold one decoded response's textual/token payload into the aggregated model
/// response, returning the plain text it contributed.
pub fn absorb_response_data<'a>(
    data: &'a ResponseData,
    metadata: &mut ModelResponseMetadata,
) -> Cow<'a, str> {
    match data {
        ResponseData::Text { text } => append_text(&mut metadata.content, text),
        ResponseData::Reasoning { content, reasoning } => {
            metadata.content.get_or_insert_with(String::new);
            append_text(&mut metadata.reasoning, reasoning);
            if let Some(content) = content {
                append_text(&mut metadata.content, content);
            }
        }
        ResponseData::ToolCall {
            tool_call_text,
            content,
        } => {
            if let Some(content) = content {
                append_text(&mut metadata.content, content);
            }
            append_text(&mut metadata.content, tool_call_text);
        }
        ResponseData::TokenIds { token_ids } => {
            metadata
                .output_token_ids
                .get_or_insert_with(Vec::new)
                .extend_from_slice(token_ids);
        }
        ResponseData::Embeddings { .. }
        | ResponseData::Rankings { .. }
        | ResponseData::ImageRetrieval { .. }
        | ResponseData::Images(_)
        | ResponseData::Audio(_)
        | ResponseData::Video(_) => {}
    }
    data.get_text_cow()
}

fn append_text(target: &mut Option<String>, text: &str) {
    target.get_or_insert_with(String::new).push_str(text);
}

/// Absorb video timing and memory metrics.
pub fn absorb_endpoint_metrics(data: &ResponseData, metrics: &mut ObservedEndpointMetrics) {
    let ResponseData::Video(video) = data else {
        return;
    };
    metrics.video_inference_seconds = video
        .inference_time_s
        .filter(|value| value.is_finite())
        .map(|value| {
            metrics
                .video_inference_seconds
                .map_or(value, |previous| value.max(previous))
        })
        .or(metrics.video_inference_seconds);
    metrics.video_peak_memory_mb = video
        .peak_memory_mb
        .filter(|value| value.is_finite())
        .map(|value| {
            metrics
                .video_peak_memory_mb
                .map_or(value, |previous| value.max(previous))
        })
        .or(metrics.video_peak_memory_mb);
}

/// Reconcile the extended usage fields from one parsed response into the
/// terminal [`ObservedUsage`], replacing the earlier observed snapshot
/// wholesale.
///
/// Matches Python's `find_last_non_empty_usage`: the last non-empty usage
/// object reported by a streaming response wins outright, with no per-field
/// carry-forward from an earlier, possibly richer, chunk. An empty usage
/// object (no fields at all) carries no provider fact and is skipped, so the
/// earlier observed snapshot survives — the same "falsy dict" treatment
/// Python gives `Usage({})`. `total_tokens` is a synonym lookup only; it is
/// never derived from `prompt_tokens + completion_tokens`.
pub fn absorb_usage(parsed: &ParsedResponse, observed: &mut ObservedUsage) {
    let Some(usage) = parsed
        .usage
        .as_ref()
        .and_then(UsageView::from_value)
        .filter(|usage| !usage.is_empty())
    else {
        return;
    };
    observed.prompt_tokens = usage
        .prompt_tokens()
        .and_then(|value| usize::try_from(value).ok());
    observed.completion_tokens = usage
        .completion_tokens()
        .and_then(|value| usize::try_from(value).ok());
    observed.total_tokens = usage
        .total_tokens()
        .and_then(|value| usize::try_from(value).ok());
    observed.reasoning_tokens = usage
        .reasoning_tokens()
        .and_then(|value| usize::try_from(value).ok());
    observed.prompt_cache_read_tokens = usage
        .prompt_cache_read_tokens()
        .and_then(|value| usize::try_from(value).ok());
    observed.prompt_cache_write_tokens = usage
        .prompt_cache_write_tokens()
        .and_then(|value| usize::try_from(value).ok());
    observed.prompt_cache_miss_tokens = usage
        .prompt_cache_miss_tokens()
        .and_then(|value| usize::try_from(value).ok());
    observed.prompt_audio_tokens = usage
        .prompt_audio_tokens()
        .and_then(|value| usize::try_from(value).ok());
    observed.completion_audio_tokens = usage
        .completion_audio_tokens()
        .and_then(|value| usize::try_from(value).ok());
    observed.accepted_prediction_tokens = usage
        .accepted_prediction_tokens()
        .and_then(|value| usize::try_from(value).ok());
    observed.rejected_prediction_tokens = usage
        .rejected_prediction_tokens()
        .and_then(|value| usize::try_from(value).ok());
    observed.tool_use_prompt_tokens = usage
        .tool_use_prompt_tokens()
        .and_then(|value| usize::try_from(value).ok());
    observed.prompt_audio_seconds = usage.prompt_audio_seconds();
}

/// Return the raw assistant message, or synthesize one from the rebuilt turn.
///
/// A Responses capture can lead with output-only items that are invalid as
/// next-request input (`reasoning`, provider tool calls): the render filter
/// drops them, so returning one here would erase the assistant reply from
/// chained history and leave `previous_response_id` continuation without an
/// assistant boundary. Select the first replay-safe item for this singular
/// projection; the full ordered raw turn is retained separately for replay.
pub fn assistant_message(turn: &Turn) -> Option<Value> {
    if let Some(messages) = turn.raw_messages.as_ref() {
        let selected = messages.iter().find(|message| {
            !message
                .as_object()
                .and_then(|obj| obj.get("type"))
                .and_then(Value::as_str)
                .is_some_and(crate::endpoints::is_replay_unsafe_output_item)
        });
        if let Some(message) = selected {
            return Some(message.clone());
        }
    }
    let content = turn
        .texts
        .iter()
        .flat_map(|media| &media.contents)
        .cloned()
        .collect::<String>();
    (!content.is_empty()).then(|| {
        serde_json::json!({
            "role": turn.role.as_deref().unwrap_or("assistant"),
            "content": content,
        })
    })
}

/// Tokenizer-derived visible token counts over reconstructed response text.
///
/// `None` means no text was accumulated for that channel, never `Some(0)`, so
/// downstream can distinguish "empty response" from "never counted" and fall
/// back to the chunk count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisibleTokenCounts {
    /// Visible output tokens over the reconstructed `content` text.
    pub output: Option<usize>,
    /// Visible reasoning tokens over the reconstructed `reasoning` text.
    pub reasoning: Option<usize>,
}

/// Tokenize the fully reconstructed response text to derive visible
/// output/reasoning token counts, matching Python's tokenizer-over-
/// reconstructed-text OSL definition.
///
/// A tokenizer failure degrades that channel to `None` rather than failing the
/// request, leaving the observer's chunk count authoritative for it.
pub fn visible_token_counts(
    uuid: Uuid,
    tokenizer: &dyn crate::model::exchange::TextTokenizer,
    content: Option<&str>,
    reasoning: Option<&str>,
) -> VisibleTokenCounts {
    let count = |text: Option<&str>| -> Option<usize> {
        let text = text?;
        if text.is_empty() {
            return None;
        }
        match tokenizer.count(text) {
            Ok(count) => Some(count),
            Err(error) => {
                // Per-request, and a tokenizer that fails once fails for every
                // request: `debug!` keeps a broken tokenizer from flooding the
                // output lock on the response path.
                tracing::debug!(
                    uuid = %uuid,
                    error = %error,
                    "visible output token tokenization failed"
                );
                None
            }
        }
    };
    VisibleTokenCounts {
        output: count(content),
        reasoning: count(reasoning),
    }
}

#[cfg(test)]
mod tests;
