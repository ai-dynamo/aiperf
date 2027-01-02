// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed OpenAI chat-completion SSE chunk codec.
//!
//! The transport frames SSE bytes; callers deserialize each `data:` payload
//! into [`ChatChunk`]. Unknown provider fields are ignored.

use std::fmt;

use serde::Deserialize;
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};

use crate::endpoints::models::ResponseData;

/// Token-ID lists a chunk echoes when the request set `return_token_ids`.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ChunkTokenIds {
    /// Delta output token IDs of the chunk's first choice.
    pub output: Option<Vec<u32>>,
    /// Prompt token IDs, sent on the first chunk only.
    pub prompt: Option<Vec<u32>>,
}

/// One `chat.completion.chunk` streamed over SSE.
#[derive(Debug, Deserialize)]
pub struct ChatChunk {
    /// Root metrics require the engine-neutral generic extractor.
    #[serde(default)]
    pub metrics: Option<serde::de::IgnoredAny>,
    /// SGLang response extensions require the generic extractor as well.
    #[serde(default, deserialize_with = "de_sglext")]
    pub sglext: Option<SglExtShape>,
    /// Provider response identifier repeated on streamed chunks.
    #[serde(default)]
    pub id: Option<String>,
    /// Alternate identifier key used by some providers; read only when `id` is
    /// absent, matching the generic metadata path's fallback order.
    #[serde(default)]
    pub request_id: Option<String>,
    /// Payload discriminator. The generic extractor refuses to interpret a body
    /// whose `object` is neither `chat.completion` nor `chat.completion.chunk`,
    /// so the typed path must see it to make the same decision.
    #[serde(default)]
    pub object: Option<String>,
    /// Per-choice deltas (usually one).
    #[serde(default)]
    pub choices: Vec<ChatChoice>,
    /// Authoritative usage counts, present on the final chunk when
    /// `stream_options.include_usage` is set.
    #[serde(default)]
    pub usage: Option<Usage>,
    /// Prompt token IDs echoed under `return_token_ids`, sent on the first
    /// chunk only.
    #[serde(default, deserialize_with = "lenient_token_ids")]
    pub prompt_token_ids: Option<Vec<u32>>,
}

/// Shape of an optional SGLang extension, retained without its payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SglExtShape {
    /// An object that can carry `spec_tokens_details`.
    Object,
    /// Any other JSON value, ignored except on an extension-only frame.
    Other,
}

/// Classify SGLang's extension without retaining its payload.
fn de_sglext<'de, D>(deserializer: D) -> Result<Option<SglExtShape>, D::Error>
where
    D: Deserializer<'de>,
{
    deserializer.deserialize_any(SglExtVisitor)
}

struct SglExtVisitor;

impl<'de> Visitor<'de> for SglExtVisitor {
    type Value = Option<SglExtShape>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any SGLang extension value")
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(Some(SglExtShape::Other))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(Some(SglExtShape::Other))
    }

    fn visit_bool<E>(self, _value: bool) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(Some(SglExtShape::Other))
    }

    fn visit_i64<E>(self, _value: i64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(Some(SglExtShape::Other))
    }

    fn visit_u64<E>(self, _value: u64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(Some(SglExtShape::Other))
    }

    fn visit_f64<E>(self, _value: f64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(Some(SglExtShape::Other))
    }

    fn visit_str<E>(self, _value: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(Some(SglExtShape::Other))
    }

    fn visit_string<E>(self, _value: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(Some(SglExtShape::Other))
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(Some(SglExtShape::Other))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(Some(SglExtShape::Object))
    }
}

impl ChatChunk {
    /// Returns true when any choice carries non-empty user-visible content.
    pub fn has_output_delta(&self) -> bool {
        self.choices.iter().any(|choice| {
            choice
                .delta
                .content
                .as_deref()
                .is_some_and(|content| !content.is_empty())
        })
    }

    /// Returns true when any choice carries non-empty reasoning-only content.
    pub fn has_reasoning_delta(&self) -> bool {
        self.choices.iter().any(|choice| {
            choice
                .delta
                .reasoning_content
                .as_deref()
                .is_some_and(|content| !content.is_empty())
        })
    }

    /// Concatenated text of this chunk's content (and reasoning) deltas across
    /// all choices. Empty for role-only or finish-only chunks, which are not
    /// counted as token-like deltas. Reasoning-model output
    /// (`reasoning_content`, e.g. Qwen3/DeepSeek-R1) is retained in the reply;
    /// callers use [`Self::has_output_delta`] and [`Self::has_reasoning_delta`]
    /// when metrics need the two classes separately.
    pub fn delta_text(&self) -> String {
        let mut out = String::new();
        for choice in &self.choices {
            if let Some(text) = &choice.delta.content {
                out.push_str(text);
            }
            if let Some(reasoning) = &choice.delta.reasoning_content {
                out.push_str(reasoning);
            }
        }
        out
    }

    /// Token IDs echoed under `return_token_ids`, moved out of the chunk.
    ///
    /// Skipping this before [`Self::into_stream_response_data`] loses the IDs.
    pub fn take_token_ids(&mut self) -> ChunkTokenIds {
        let (output, choice_prompt) = match self.choices.first_mut() {
            Some(choice) => (choice.token_ids.take(), choice.prompt_token_ids.take()),
            None => (None, None),
        };
        ChunkTokenIds {
            output,
            prompt: self.prompt_token_ids.take().or(choice_prompt),
        }
    }

    /// Endpoint-normalized response data for a streamed chunk, equivalent to
    /// the generic `serde_json::Value` extractor but without building a `Value`.
    ///
    /// Deliberately narrower than [`Self::delta_text`]: the generic extractor
    /// reads only the FIRST choice, and its precedence is reasoning, then tool
    /// calls, then content. Both are reproduced exactly — a differential test
    /// pins them together, because a divergence here silently changes exported
    /// records rather than failing.
    ///
    /// An absent `object` is accepted as a chunk, matching the compatibility
    /// shim the dispatch path applies for the chat endpoint: a body with a
    /// `choices` envelope and no `object` is treated as a
    /// `chat.completion.chunk` while streaming. Any other `object` value is
    /// declined so non-streaming and unknown bodies keep using the generic
    /// extractor rather than being guessed at.
    ///
    /// `allow_empty_content` mirrors the oracle's opt-in: when set, an
    /// explicitly empty `content` or `reasoning` string on a typed
    /// `chat.completion.chunk` is retained as a zero-token response so its
    /// arrival anchors the shared response timeline. The opt-in never applies
    /// to the object-less compatibility shim, matching the oracle's
    /// `object == "chat.completion.chunk"` guard.
    pub fn into_stream_response_data(self, allow_empty_content: bool) -> Option<ResponseData> {
        match self.object.as_deref() {
            Some("chat.completion.chunk") | None => {}
            Some(_) => return None,
        }
        let opted_in =
            allow_empty_content && self.object.as_deref() == Some("chat.completion.chunk");
        // Consumes the chunk so the delta's strings move into the result. The
        // chunk is dropped immediately after this call on every path, so
        // borrowing it here only bought a clone of the content and reasoning
        // text -- one extra allocation and copy per streamed token.
        let delta = self.choices.into_iter().next()?.delta;
        let empty_output = opted_in && delta.content.as_deref() == Some("");
        let empty_reasoning = opted_in
            && (delta.reasoning_content.as_deref() == Some("")
                || delta.reasoning.as_deref() == Some(""));
        let content = delta.content;
        if let Some(reasoning) = delta
            .reasoning_content
            .filter(|value| !value.is_empty())
            .or_else(|| delta.reasoning.filter(|value| !value.is_empty()))
        {
            return Some(ResponseData::Reasoning { content, reasoning });
        }
        let mut parts: Vec<String> = Vec::new();
        for call in delta.tool_calls {
            let Some(function) = call.function else {
                continue;
            };
            if let Some(name) = function.name.filter(|value| !value.is_empty()) {
                parts.push(name);
            }
            if let Some(arguments) = function.arguments.filter(|value| !value.is_empty()) {
                parts.push(arguments);
            }
        }
        let tool_call_text = parts.concat();
        if !tool_call_text.is_empty() {
            return Some(ResponseData::ToolCall {
                tool_call_text,
                content: content.filter(|value| !value.is_empty()),
            });
        }
        if let Some(text) = content.filter(|value| !value.is_empty()) {
            return Some(ResponseData::Text { text });
        }
        if empty_reasoning {
            return Some(ResponseData::Reasoning {
                content: empty_output.then(String::new),
                reasoning: String::new(),
            });
        }
        if empty_output {
            return Some(ResponseData::Text {
                text: String::new(),
            });
        }
        None
    }
}

/// Deserialize a `return_token_ids` list straight into `Option<Vec<u32>>`.
///
/// Token IDs are diagnostic, so any shape that is not an array of in-range
/// `u32` values yields `None` for that field alone: a malformed element must
/// never fail the chunk decode and take the streamed text with it. Decoding in
/// one pass keeps this path free of the per-chunk `serde_json::Value` the typed
/// codec exists to avoid.
fn lenient_token_ids<'de, D>(deserializer: D) -> Result<Option<Vec<u32>>, D::Error>
where
    D: Deserializer<'de>,
{
    deserializer.deserialize_any(TokenIdsVisitor)
}

/// Accepts an array of token IDs; every other shape decodes to `None`.
struct TokenIdsVisitor;

impl<'de> Visitor<'de> for TokenIdsVisitor {
    type Value = Option<Vec<u32>>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an array of token IDs")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        // serde_json's `SeqAccess::size_hint` is always `None`, so there is no
        // capacity to reserve here.
        let mut ids = Vec::new();
        let mut is_malformed = false;
        // The sequence is drained either way: abandoning it part-way would
        // leave the surrounding chunk decode positioned inside the array. Once
        // malformed the vector is discarded, so stop growing it.
        while let Some(entry) = seq.next_element::<MaybeTokenId>()? {
            match entry.0 {
                Some(id) if !is_malformed => ids.push(id),
                Some(_) => {}
                None => {
                    is_malformed = true;
                    ids = Vec::new();
                }
            }
        }
        Ok((!is_malformed).then_some(ids))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }
}

/// One array element: a token ID, or `None` for any value that is not an
/// in-range non-negative integer.
struct MaybeTokenId(Option<u32>);

impl<'de> Deserialize<'de> for MaybeTokenId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(TokenIdVisitor)
    }
}

/// Accepts a non-negative integer that fits `u32`; everything else is `None`.
struct TokenIdVisitor;

impl<'de> Visitor<'de> for TokenIdVisitor {
    type Value = MaybeTokenId;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a token ID")
    }

    fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
        Ok(MaybeTokenId(u32::try_from(value).ok()))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
        Ok(MaybeTokenId(u32::try_from(value).ok()))
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(MaybeTokenId(None))
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(MaybeTokenId(None))
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(MaybeTokenId(None))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(MaybeTokenId(None))
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(MaybeTokenId(None))
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(MaybeTokenId(None))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(MaybeTokenId(None))
    }
}

/// One choice within a chunk.
#[derive(Debug, Deserialize)]
pub struct ChatChoice {
    /// Per-choice statistics require the engine-neutral generic extractor.
    #[serde(default)]
    pub speculative_decoding: Option<serde::de::IgnoredAny>,
    /// Provider choice index; typed capture accepts only zero.
    #[serde(default)]
    pub index: Option<u64>,
    /// Incremental content for this choice.
    #[serde(default)]
    pub delta: Delta,
    /// Finish reason, e.g. `"stop"` or `"length"`, on the terminal choice chunk.
    #[serde(default)]
    pub finish_reason: Option<String>,
    /// Delta output token IDs echoed under `return_token_ids`.
    #[serde(default, deserialize_with = "lenient_token_ids")]
    pub token_ids: Option<Vec<u32>>,
    /// Prompt token IDs on the choice. Chat puts them at the top level, but a
    /// completions-shaped body puts them here; the generic extractor accepts
    /// both, so this path must too.
    #[serde(default, deserialize_with = "lenient_token_ids")]
    pub prompt_token_ids: Option<Vec<u32>>,
}

/// The incremental delta of a choice.
#[derive(Debug, Default, Deserialize)]
pub struct Delta {
    /// Optional message role; typed capture accepts assistant only.
    #[serde(default)]
    pub role: Option<String>,
    /// Presence of unsupported `function_call` input, without decoding its tree.
    #[serde(default)]
    pub function_call: Option<serde::de::IgnoredAny>,
    /// Content text delta (`None` for role-only / finish-only chunks).
    #[serde(default)]
    pub content: Option<String>,
    /// Reasoning-model output delta (`reasoning_content`, e.g. Qwen3/DeepSeek-R1);
    /// counts as output the same as regular content.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// Alternate reasoning key; read when `reasoning_content` is absent or empty.
    #[serde(default)]
    pub reasoning: Option<String>,
    /// Incremental tool-call deltas.
    #[serde(default)]
    pub tool_calls: Vec<ToolCallDelta>,
}

/// One tool-call entry inside a delta.
#[derive(Debug, Deserialize)]
pub struct ToolCallDelta {
    /// Streamed invocation index, absent on older dataset fixtures.
    #[serde(default)]
    pub index: Option<u64>,
    /// Provider invocation identity, usually sent on its first delta.
    #[serde(default)]
    pub id: Option<String>,
    /// Invocation discriminator, usually `function` on its first delta.
    #[serde(default, rename = "type")]
    pub kind: Option<String>,
    /// The invoked function; entries without one contribute no text.
    #[serde(default)]
    pub function: Option<ToolFunction>,
}

/// The function payload of a tool call.
#[derive(Debug, Deserialize)]
pub struct ToolFunction {
    /// Function name delta.
    #[serde(default)]
    pub name: Option<String>,
    /// Serialized argument delta.
    #[serde(default)]
    pub arguments: Option<String>,
}

/// Server-reported token usage.
#[derive(Debug, Deserialize)]
pub struct Usage {
    /// Authoritative input (prompt) token count.
    #[serde(default)]
    pub prompt_tokens: u32,
    /// Authoritative output (completion) token count.
    #[serde(default)]
    pub completion_tokens: u32,
    /// OpenAI-compatible prompt-token detail object.
    #[serde(default)]
    pub prompt_tokens_details: Option<TokenDetails>,
    /// Responses-compatible input-token detail object.
    #[serde(default)]
    pub input_tokens_details: Option<TokenDetails>,
    /// Provider-specific top-level cache-read count.
    #[serde(default)]
    pub cache_read_input_tokens: Option<u32>,
}

impl Usage {
    /// Return a cache-hit count from supported OpenAI-compatible usage shapes.
    pub fn cached_tokens(&self) -> Option<u32> {
        self.prompt_tokens_details
            .as_ref()
            .and_then(|details| details.cached_tokens)
            .or_else(|| {
                self.input_tokens_details
                    .as_ref()
                    .and_then(|details| details.cached_tokens)
            })
            .or(self.cache_read_input_tokens)
    }
}

/// Token-detail fields nested under prompt/input usage.
#[derive(Debug, Deserialize)]
pub struct TokenDetails {
    /// Tokens served from a provider prompt cache.
    #[serde(default)]
    pub cached_tokens: Option<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(payload: &str) -> ChatChunk {
        serde_json::from_str::<ChatChunk>(payload).expect("valid chunk")
    }

    /// Every shape the two implementations must agree on. A payload added here
    /// is checked against the generic extractor, so a field the typed struct
    /// forgets to model shows up as a test failure rather than as silently
    /// altered export records.
    const DIFFERENTIAL_CORPUS: &[&str] = &[
        // plain content delta
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
        // role-only opener carries no data
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"}}]}"#,
        // empty content is not a Text response
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":""}}]}"#,
        // reasoning wins over content
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"a","reasoning_content":"why"}}]}"#,
        // the `reasoning` spelling is the fallback key
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning":"why"}}]}"#,
        // empty reasoning falls through to content
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"a","reasoning_content":""}}]}"#,
        // tool call name + arguments concatenate
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"function":{"name":"f","arguments":"{}"}}]}}]}"#,
        // tool call with content present
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"c","tool_calls":[{"function":{"name":"f"}}]}}]}"#,
        // tool call entry without a function contributes nothing
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"c","tool_calls":[{"id":"x"}]}}]}"#,
        // only the FIRST choice is read
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"first"}},{"index":1,"delta":{"content":"second"}}]}"#,
        // no choices at all
        r#"{"object":"chat.completion.chunk","choices":[]}"#,
        // terminal usage-only chunk
        r#"{"object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3}}"#,
        // a missing `object` is interpreted by the streaming shim
        r#"{"choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
        // a null `object` has the same streaming compatibility meaning
        r#"{"object":null,"choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
        // usage metadata must not select a different interpretation
        r#"{"choices":[{"index":0,"delta":{"content":"hi"}}],"usage":{"prompt_tokens":7,"completion_tokens":1}}"#,
        r#"{"object":null,"choices":[{"index":0,"delta":{"content":"hi"}}],"usage":{"prompt_tokens":7,"completion_tokens":1}}"#,
        // an object-less or null-object empty delta stays declined even under
        // the opt-in: the synthesized discriminator must not anchor the timeline
        r#"{"choices":[{"index":0,"delta":{"content":""}}]}"#,
        r#"{"object":null,"choices":[{"index":0,"delta":{"content":""}}]}"#,
        // `return_token_ids`: delta IDs on the choice, prompt IDs at top level
        r#"{"object":"chat.completion.chunk","prompt_token_ids":[9,10],"choices":[{"index":0,"delta":{"content":"hi"},"token_ids":[1,2]}]}"#,
        // control-token chunk: token IDs with an empty delta
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"token_ids":[7]}]}"#,
        // a malformed element drops the field, not the chunk
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hi"},"token_ids":[1,"x"]}]}"#,
        // a completions-shaped body puts the prompt IDs on the choice instead
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hi"},"prompt_token_ids":[5,6]}]}"#,
        // Two independent implementations of the leniency rule meet here: the
        // generic `u32::try_from(as_u64())` and the typed visitor. These three
        // shapes are where they can drift, and the empty list additionally
        // feeds the retention predicate in `endpoint_dispatch`.
        // past `u32::MAX` drops the field
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hi"},"token_ids":[4294967296]}]}"#,
        // a non-array `token_ids` drops the field
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hi"},"token_ids":"nope"}]}"#,
        // an empty list is `Some(vec![])`, not `None`
        r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hi"},"token_ids":[]}]}"#,
    ];

    /// The generic result a streamed chat body actually produces, which is the
    /// extractor PLUS the dispatch shim: for the chat endpoint, a `choices`
    /// envelope with no `object` is read as a chunk while streaming. Comparing
    /// against the bare extractor would assert the wrong contract .
    fn generic_stream_response_data(
        payload: &str,
        allow_empty_content: bool,
    ) -> (Option<ResponseData>, ChunkTokenIds) {
        let value: serde_json::Value =
            serde_json::from_str(payload).expect("corpus payload is valid JSON");
        let mut object = value
            .as_object()
            .expect("corpus payload is an object")
            .clone();
        // The dispatch shim synthesizes the discriminator for a `choices`
        // envelope whose `object` is absent or null. The synthesized value must
        // not enable the `allow_empty_content` opt-in — the oracle gates it on
        // the literal `chat.completion.chunk` object and
        // `parse_endpoint_response` strips the synthesized empty content — so
        // an object-less empty chunk declines here exactly as the typed path
        // declines it.
        let synthesized_discriminator = object.get("object").is_none_or(serde_json::Value::is_null);
        if synthesized_discriminator && object.contains_key("choices") {
            object.insert(
                "object".into(),
                serde_json::Value::String("chat.completion.chunk".into()),
            );
        }
        let data =
            crate::endpoints::openai::extract_chat_response_data(&object, allow_empty_content);
        let data = match data {
            Some(data) if synthesized_discriminator && data.is_explicit_empty_content() => None,
            other => other,
        };
        (
            data,
            ChunkTokenIds {
                output: crate::endpoints::openai::extract_choice_token_ids(&object),
                prompt: crate::endpoints::openai::extract_prompt_token_ids(&object),
            },
        )
    }

    #[test]
    fn typed_response_data_matches_the_generic_value_extractor() {
        for allow_empty_content in [false, true] {
            for payload in DIFFERENTIAL_CORPUS {
                let mut chunk = parse(payload);
                let token_ids = chunk.take_token_ids();
                let typed = (
                    chunk.into_stream_response_data(allow_empty_content),
                    token_ids,
                );
                assert_eq!(
                    typed,
                    generic_stream_response_data(payload, allow_empty_content),
                    "typed path diverged for payload: {payload} (allow_empty_content={allow_empty_content})"
                );
            }
        }
    }

    /// The oracle's opt-in retains an explicitly empty streaming `content`
    /// string as a zero-token `Text` response; the default drops it.
    #[test]
    fn empty_content_is_retained_only_under_the_opt_in() {
        let payload =
            r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":""}}]}"#;
        assert_eq!(parse(payload).into_stream_response_data(false), None);
        assert_eq!(
            parse(payload).into_stream_response_data(true),
            Some(ResponseData::Text {
                text: String::new(),
            })
        );
    }

    /// An explicitly empty `reasoning_content` is retained as a reasoning
    /// frame with an empty reasoning string and no content.
    #[test]
    fn empty_reasoning_is_retained_only_under_the_opt_in() {
        let payload = r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":""}}]}"#;
        assert_eq!(parse(payload).into_stream_response_data(false), None);
        assert_eq!(
            parse(payload).into_stream_response_data(true),
            Some(ResponseData::Reasoning {
                content: None,
                reasoning: String::new(),
            })
        );
    }

    /// When both channels are explicitly empty the reasoning frame wins and
    /// carries the empty content string, matching the oracle's precedence.
    #[test]
    fn empty_reasoning_and_content_together_keep_the_empty_content() {
        let payload = r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"","reasoning_content":""}}]}"#;
        assert_eq!(parse(payload).into_stream_response_data(false), None);
        assert_eq!(
            parse(payload).into_stream_response_data(true),
            Some(ResponseData::Reasoning {
                content: Some(String::new()),
                reasoning: String::new(),
            })
        );
    }

    /// A non-empty content string still wins over an explicitly empty
    /// reasoning channel: the opt-in does not change ordinary precedence.
    #[test]
    fn non_empty_content_still_wins_over_empty_reasoning() {
        let payload = r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"a","reasoning_content":""}}]}"#;
        assert_eq!(
            parse(payload).into_stream_response_data(true),
            Some(ResponseData::Text {
                text: "a".to_owned()
            })
        );
    }

    /// A usage-only terminal chunk has no delta, so the opt-in cannot turn it
    /// into a content frame.
    #[test]
    fn usage_only_chunk_stays_none_under_the_opt_in() {
        let payload = r#"{"object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3}}"#;
        assert_eq!(parse(payload).into_stream_response_data(true), None);
    }

    /// The opt-in is guarded on `object == "chat.completion.chunk"`: an
    /// object-less compatibility-shim body keeps discarding empty content.
    #[test]
    fn objectless_body_does_not_opt_in() {
        let payload = r#"{"choices":[{"index":0,"delta":{"content":""}}]}"#;
        assert_eq!(parse(payload).into_stream_response_data(true), None);
    }

    /// Malformed stream events are declined under the opt-in. Shapes that do
    /// not decode as a typed chunk fall through to the generic extractor,
    /// which declines a non-object first choice (or records an
    /// observed-invalid-response for an integer one); shapes that decode but
    /// carry no content return `None`.
    #[test]
    fn malformed_events_are_declined_under_the_opt_in() {
        // Shapes that do not decode as a typed chunk: the fast path declines
        // them and the generic extractor takes over.
        for payload in [
            // `choices` is not a list
            r#"{"object":"chat.completion.chunk","choices":{"delta":{"content":""}}}"#,
            // the first choice is not an object
            r#"{"object":"chat.completion.chunk","choices":[42]}"#,
            // the delta is not an object
            r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":""}]}"#,
        ] {
            assert!(
                serde_json::from_str::<ChatChunk>(payload).is_err(),
                "payload must fall through the typed decode: {payload}"
            );
        }
        // Shapes that decode but carry no content are declined to `None`.
        for payload in [
            // `choices` is empty
            r#"{"object":"chat.completion.chunk","choices":[]}"#,
            // the delta is absent
            r#"{"object":"chat.completion.chunk","choices":[{"index":0}]}"#,
            // a non-chunk object is declined
            r#"{"object":"chat.completion","choices":[{"index":0,"delta":{"content":""}}]}"#,
        ] {
            assert_eq!(
                parse(payload).into_stream_response_data(true),
                None,
                "malformed payload must be ignored: {payload}"
            );
        }
    }

    /// The load-bearing vLLM case on the typed hot path: a control-token chunk
    /// whose delta is empty still has to surface its IDs.
    #[test]
    fn typed_path_surfaces_token_ids_on_an_empty_delta() {
        let mut chunk = parse(
            r#"{"object":"chat.completion.chunk","prompt_token_ids":[4],"choices":[{"index":0,"delta":{},"token_ids":[7]}]}"#,
        );
        assert_eq!(
            chunk.take_token_ids(),
            ChunkTokenIds {
                output: Some(vec![7]),
                prompt: Some(vec![4]),
            }
        );
        assert_eq!(chunk.into_stream_response_data(false), None);
    }

    /// The role-only opener is the only chat frame carrying top-level
    /// `prompt_token_ids`, and it has neither content nor `token_ids`.
    #[test]
    fn typed_path_surfaces_prompt_token_ids_on_the_role_only_opener() {
        let mut chunk = parse(
            r#"{"object":"chat.completion.chunk","prompt_token_ids":[11,12],"choices":[{"index":0,"delta":{"role":"assistant"}}]}"#,
        );
        assert_eq!(
            chunk.take_token_ids(),
            ChunkTokenIds {
                output: None,
                prompt: Some(vec![11, 12]),
            }
        );
        assert_eq!(chunk.into_stream_response_data(false), None);
    }

    /// The fast path must decline anything it does not model, so those bodies
    /// keep flowing through the generic extractor.
    #[test]
    fn typed_response_data_declines_non_chunk_objects() {
        let non_streaming =
            r#"{"object":"chat.completion","choices":[{"index":0,"message":{"content":"hi"}}]}"#;
        assert_eq!(parse(non_streaming).into_stream_response_data(false), None);
    }

    /// A server that omits `object` must not lose its deltas.
    #[test]
    fn typed_response_data_accepts_a_chunk_without_an_object_field() {
        let no_object = r#"{"id":"response","choices":[{"index":0,"delta":{"content":"hel"}}]}"#;
        assert_eq!(
            parse(no_object).into_stream_response_data(false),
            Some(ResponseData::Text {
                text: "hel".to_string()
            })
        );
    }

    #[test]
    fn delta_text_concatenates_content_and_reasoning() {
        let chunk = parse(
            r#"{"choices":[{"index":0,"delta":{"content":"hi","reasoning_content":" think"}}]}"#,
        );
        assert_eq!(chunk.delta_text(), "hi think");
        assert!(chunk.has_output_delta());
        assert!(chunk.has_reasoning_delta());
    }

    #[test]
    fn role_only_chunk_has_empty_delta_text() {
        let chunk = parse(r#"{"choices":[{"index":0,"delta":{"role":"assistant"}}]}"#);
        assert!(chunk.delta_text().is_empty());
    }

    #[test]
    fn usage_chunk_parses_authoritative_counts() {
        let chunk = parse(
            r#"{"id":"resp-1","choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":5}}}"#,
        );
        assert_eq!(chunk.id.as_deref(), Some("resp-1"));
        let usage = chunk.usage.expect("usage present");
        assert_eq!(usage.prompt_tokens, 7);
        assert_eq!(usage.completion_tokens, 3);
        assert_eq!(usage.cached_tokens(), Some(5));
    }
}
