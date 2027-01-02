// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request/response models.
//!
//! # Protocol vocabulary boundary
//!
//! Value-level protocol types whose wire shape this crate does not extend come
//! from `dynamo-protocols` (`ai-dynamo/frontend-crates`) rather than a local
//! copy: [`ReasoningEffort`], [`Prompt`], [`CreateEmbeddingRequest`] and
//! [`ImageResponseFormat`]. Reuse is limited to exactly that — shapes that need
//! nothing added.
//!
//! The request DTOs and the response structs in `handlers` stay local, for two
//! reasons that hold for nearly every type `dynamo-protocols` also models:
//!
//! - **Mock-only seams.** [`ChatCompletionRequest`], [`CompletionRequest`],
//!   [`MessagesRequest`] and [`ResponsesRequest`] carry test seams the shared
//!   types do not have (`mock_first_chunk_tokens`, `ignore_eos`, `min_tokens`,
//!   `priority`, `return_token_ids`, `nvext.token_data`). A shared type would
//!   drop them, and a `#[serde(flatten)]` wrapper allocates on the request hot
//!   path.
//! - **Deliberate looseness.** A parity mock must accept what the oracle
//!   accepts. The shared request model collapses fields to closed shapes —
//!   Anthropic `system` becomes `SystemContent { text, cache_control }`,
//!   `thinking` becomes a typed `ThinkingConfig`, `tool_choice` becomes the
//!   `AnthropicToolChoice` enum, and `ImageSize`/`ImageQuality`/`ImageStyle`
//!   are closed enums (only `ImageModel` stays open, through its `Other`
//!   variant) — so adopting the image request would make this server refuse
//!   the arbitrary `size` values it echoes back today. That is why only
//!   `ImageResponseFormat` moved: its two variants and wire names already
//!   matched exactly. The response structs in `handlers` are borrow-based and
//!   skip-serializing by construction, which a shared owned model cannot
//!   reproduce byte for byte.

use dynamo_protocols::types::EmbeddingInput;
use serde::{Deserialize, Serialize, de::Error as _};
use serde_json::{Map, Value};
use std::borrow::Cow;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    /// Absent (`null`) on an assistant turn that carries only `tool_calls`:
    /// the OpenAI chat contract makes `content` optional there, and the
    /// canonical chat message omits it when the model returned no text.
    #[serde(default)]
    pub content: Value,
    /// Assistant tool-call requests carried back into the next turn. Real
    /// servers render these into the prompt, so they are retained for prompt
    /// token accounting even though the mock never acts on them. Absent for
    /// every other role.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
    /// Provider identity on a tool result, retained for the opt-in Chat script.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[cfg(test)]
mod chat_tool_result_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn message_preserves_provider_tool_call_id() {
        let message: Message = serde_json::from_value(json!({
            "role": "tool",
            "content": "accepted",
            "tool_call_id": "call_mock_shell_v1"
        }))
        .unwrap();
        assert_eq!(message.tool_call_id.as_deref(), Some("call_mock_shell_v1"));
        assert_eq!(
            serde_json::to_value(message).unwrap()["tool_call_id"],
            "call_mock_shell_v1"
        );

        let assistant: Message = serde_json::from_value(json!({
            "role": "assistant",
            "tool_calls": [{"id": "call_mock_echo_1", "type": "function",
                "function": {"name": "echo", "arguments": "{}"}}]
        }))
        .expect("a tool-call-only assistant turn may omit content");
        assert!(assistant.content.is_null());

        let user: Message = serde_json::from_value(json!({"role":"user","content":"hi"})).unwrap();
        assert!(
            serde_json::to_value(user)
                .unwrap()
                .get("tool_call_id")
                .is_none()
        );
    }
}

/// OpenAI reasoning-effort vocabulary, owned by `dynamo-protocols`.
///
/// The shared enum accepts the full `none`/`minimal`/`low`/`medium`/`high`/
/// `xhigh`/`max` set on lowercase wire spellings, so a request naming any level is served.
pub use dynamo_protocols::types::ReasoningEffort;

/// Reasoning tokens the mock spends for a requested effort level.
///
/// `low`/`medium`/`high` keep the budgets the pinned oracle models. The levels
/// upstream added after that pin are interpolated on the same scale; they are
/// not oracle-pinned values, only a monotone extension of it.
pub fn reasoning_tokens(effort: &ReasoningEffort) -> usize {
    match effort {
        ReasoningEffort::None => 0,
        ReasoningEffort::Minimal => 50,
        ReasoningEffort::Low => 100,
        ReasoningEffort::Medium => 250,
        ReasoningEffort::High => 500,
        ReasoningEffort::Xhigh => 750,
        ReasoningEffort::Max => 1_000,
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct StreamOptions {
    pub include_usage: bool,
    pub continuous_usage_stats: bool,
}

fn default_first_chunk_tokens() -> usize {
    1
}

/// Dynamo's `nvext` extension object. Only `token_data` is modeled: the
/// `nvext_token_data` dialect carries its prompt as exact token IDs there while
/// the `messages` array holds only placeholder messages.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Nvext {
    pub token_data: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub ignore_eos: bool,
    pub min_tokens: Option<usize>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Request priority for the `priority` KV-cache eviction policy (SGLang
    /// `--radix-eviction-policy priority`). Higher survives eviction longer;
    /// absent => 0 (so the policy behaves as LRU).
    #[serde(default)]
    pub priority: Option<i64>,
    /// Test seam for servers that bundle several output tokens in their first
    /// streamed content chunk.
    #[serde(default = "default_first_chunk_tokens")]
    pub mock_first_chunk_tokens: usize,
    /// vLLM's server-side toggle to echo generated and prompt token IDs
    /// alongside the streamed text delta.
    #[serde(default)]
    pub return_token_ids: bool,
    /// SGLang's per-request speculative-decoding details opt-in.
    #[serde(default)]
    pub return_spec_tokens_details: bool,
    /// Declared tool schemas. A real OpenAI-compatible server renders these
    /// into the prompt, so they are retained for prompt token accounting; the
    /// mock never dispatches them.
    #[serde(default)]
    pub tools: Option<Value>,
    /// Dynamo token-in Chat: the prompt is the exact token IDs in
    /// `nvext.token_data`; the `messages` array carries only placeholders.
    #[serde(default)]
    pub nvext: Option<Nvext>,
}

impl ChatCompletionRequest {
    pub fn include_usage(&self) -> bool {
        self.stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false)
    }

    pub fn max_output_tokens(&self) -> Option<usize> {
        self.max_completion_tokens.or(self.max_tokens)
    }

    pub fn continuous_usage_stats(&self) -> bool {
        self.stream_options
            .as_ref()
            .is_some_and(|options| options.continuous_usage_stats)
    }

    pub fn first_chunk_tokens(&self) -> usize {
        self.mock_first_chunk_tokens.max(1)
    }

    /// The exact prompt token IDs a `nvext_token_data` request carries in
    /// `nvext.token_data`, or `None` for an ordinary chat request whose prompt
    /// is its `messages`. An empty array is treated as absent so a malformed
    /// token-in request falls back to the message path rather than billing a
    /// zero-length prompt.
    pub fn token_data(&self) -> Option<&[u32]> {
        self.nvext
            .as_ref()
            .map(|nvext| nvext.token_data.as_slice())
            .filter(|ids| !ids.is_empty())
    }
}

/// Supported vLLM/Dynamo token-native sampling parameters.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct VllmSamplingParams {
    #[serde(alias = "max_new_tokens")]
    pub max_tokens: Option<usize>,
    pub min_tokens: Option<usize>,
    pub ignore_eos: bool,
}

/// vLLM/Dynamo token-native Generate request (`POST /inference/v1/generate`).
///
/// `token_ids` are both the prompt and the source for deterministic output IDs.
/// The endpoint is non-streaming.
#[derive(Debug, Clone, Deserialize)]
pub struct VllmGenerateRequest {
    pub model: String,
    #[serde(default)]
    pub token_ids: Vec<u32>,
    #[serde(default)]
    pub sampling_params: VllmSamplingParams,
    #[serde(default)]
    pub stream: bool,
    pub request_id: Option<String>,
}

/// Ollama native single-turn Generate request (`POST /api/generate`).
#[derive(Debug, Clone, Deserialize)]
pub struct OllamaGenerateRequest {
    pub model: String,
    pub prompt: String,
    #[serde(default = "default_true")]
    pub stream: bool,
}

fn default_true() -> bool {
    true
}

/// One entry of an Ollama Chat request's `messages` array.
#[derive(Debug, Clone, Deserialize)]
pub struct OllamaChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
}

/// Ollama native multi-turn Chat request (`POST /api/chat`).
#[derive(Debug, Clone, Deserialize)]
pub struct OllamaChatRequest {
    pub model: String,
    pub messages: Vec<OllamaChatMessage>,
    #[serde(default = "default_true")]
    pub stream: bool,
}

/// SGLang streaming token-native Generate request (`POST /generate`).
#[derive(Debug, Clone, Deserialize)]
pub struct SglangGenerateRequest {
    pub rid: Option<String>,
    #[serde(default)]
    pub input_ids: Vec<u32>,
    #[serde(default)]
    pub sampling_params: VllmSamplingParams,
    #[serde(default)]
    pub stream: bool,
    pub priority: Option<u32>,
}

/// OpenAI Responses API request (`POST /v1/responses`).
///
/// `input` accepts a string or message items with string or typed-part content.
#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesRequest {
    pub model: String,
    #[serde(default)]
    pub input: Value,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub instructions: Value,
    pub max_output_tokens: Option<usize>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Mirrors the oracle's ResponsesRequest: both
    /// fields shape the generation budget when supplied.
    pub min_tokens: Option<usize>,
    #[serde(default)]
    pub ignore_eos: bool,
}

impl ResponsesRequest {
    /// Flattens `instructions` and text-bearing `input` parts into one prompt.
    pub fn prompt_text(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        collect_responses_text(&self.instructions, &mut parts);
        collect_responses_text(&self.input, &mut parts);
        parts.join("\n")
    }
}

fn collect_responses_text(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(s) if !s.is_empty() => out.push(s.clone()),
        Value::Array(items) => {
            for item in items {
                collect_responses_text(item, out);
            }
        }
        Value::Object(obj) => {
            if let Some(text) = obj.get("text").and_then(Value::as_str)
                && !text.is_empty()
            {
                out.push(text.to_string());
            }
            if let Some(content) = obj.get("content") {
                collect_responses_text(content, out);
            }
        }
        _ => {}
    }
}

/// Anthropic Messages API request accepted by the local mock.
#[derive(Debug, Clone, Deserialize)]
pub struct MessagesRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_tokens: usize,
    /// Minimum number of output tokens, matching the shared completion budget.
    #[serde(default)]
    pub min_tokens: Option<usize>,
    /// Continue cycling output through `max_tokens` instead of stopping early.
    #[serde(default)]
    pub ignore_eos: bool,
    #[serde(default)]
    pub stream: bool,
    /// Request priority for the `priority` KV-cache eviction policy.
    #[serde(default)]
    pub priority: Option<i64>,
    /// Test seam for servers that bundle several output tokens in their first
    /// streamed content chunk.
    #[serde(default = "default_first_chunk_tokens")]
    pub mock_first_chunk_tokens: usize,
    /// Declared Anthropic tools (pin `AnthropicMessagesRequest.tools`): when
    /// non-empty and `tool_choice.type` is not `"none"`, the mock synthesizes
    /// a `tool_use` content block for the first declared tool (oracle
    /// `_should_emit_tool_use`).
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    /// Anthropic `tool_choice`; only `{"type": "none"}` suppresses the
    /// synthesized tool_use block (`auto`/absent synthesize, matching the
    /// oracle's deliberate deterministic-always-tool rule).
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Anthropic `system` prompt (string or block list). Not billed into the
    /// prompt — the oracle's `_extract_chat_messages`
    /// reads user-role message text only — but retained for the prompt-cache
    /// simulation's prefix keying and `cache_control` detection.
    #[serde(default)]
    pub system: Option<Value>,
    /// Top-level `cache_control` (automatic-caching mode). Its mere presence
    /// opts the request into the prompt-cache simulation.
    #[serde(default)]
    pub cache_control: Option<Value>,
    /// Anthropic `thinking` parameter (`{"type": "enabled", "budget_tokens":
    /// N}`) — the per-request opt-in for thinking blocks, porting the pin's
    /// `_generate_anthropic_thinking_tokens` gating.
    /// Kept as raw JSON: the oracle applies no schema validation to it.
    #[serde(default)]
    pub thinking: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StringOrList {
    String(String),
    List(Vec<String>),
}

impl StringOrList {
    pub fn as_vec(&self) -> Vec<String> {
        match self {
            StringOrList::String(s) => vec![s.clone()],
            StringOrList::List(v) => v.clone(),
        }
    }

    pub fn joined(&self, sep: &str) -> String {
        match self {
            StringOrList::String(s) => s.clone(),
            StringOrList::List(v) => v
                .iter()
                .filter(|s| !s.is_empty())
                .cloned()
                .collect::<Vec<_>>()
                .join(sep),
        }
    }
}

/// The `/v1/completions` prompt: `str | list[int] | list[list[int]] | list[str]`,
/// owned upstream by `async-openai` and re-exported through `dynamo-protocols`.
///
/// Token ids are `u32`, the OpenAI schema's bound (2^32-1).
pub use dynamo_protocols::types::Prompt;

/// Flatten a [completions prompt](Prompt) into the text the mock tokenizes.
///
/// Token-id lists flatten and join with a single space (the oracle's
/// `CompletionRequest.prompt_text`); string lists drop empty entries and join
/// with newlines.
pub fn prompt_text(prompt: &Prompt) -> String {
    match prompt {
        Prompt::String(text) => text.clone(),
        Prompt::StringArray(items) => items
            .iter()
            .filter(|text| !text.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join("\n"),
        Prompt::IntegerArray(ids) => ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "),
        Prompt::ArrayOfIntegerArray(rows) => rows
            .iter()
            .flatten()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(" "),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: Prompt,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub ignore_eos: bool,
    pub min_tokens: Option<usize>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Request priority for the `priority` KV-cache eviction policy (SGLang
    /// `--radix-eviction-policy priority`). Higher survives eviction longer;
    /// absent => 0 (so the policy behaves as LRU).
    #[serde(default)]
    pub priority: Option<i64>,
    /// Test seam for servers that bundle several output tokens in their first
    /// streamed content chunk.
    #[serde(default = "default_first_chunk_tokens")]
    pub mock_first_chunk_tokens: usize,
    /// SGLang's per-request speculative-decoding details opt-in.
    #[serde(default)]
    pub return_spec_tokens_details: bool,
}

impl CompletionRequest {
    pub fn include_usage(&self) -> bool {
        self.stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false)
    }

    pub fn prompt_text(&self) -> String {
        prompt_text(&self.prompt)
    }

    pub fn continuous_usage_stats(&self) -> bool {
        self.stream_options
            .as_ref()
            .is_some_and(|options| options.continuous_usage_stats)
    }

    pub fn first_chunk_tokens(&self) -> usize {
        self.mock_first_chunk_tokens.max(1)
    }
}

/// OpenAI embeddings request, owned upstream and re-exported through
/// `dynamo-protocols`.
///
/// The shared type covers the token-id input forms (`input: [1, 2, 3]` and
/// `input: [[1, 2], [3]]`).
///
/// It also types `encoding_format` and `dimensions`, so an `encoding_format`
/// outside `float`/`base64` and a non-integer `dimensions` are refused. That is
/// the OpenAI schema's own bound, and the mock never acts on either value.
pub use dynamo_protocols::types::CreateEmbeddingRequest;

/// The text the mock embeds for one embeddings request.
///
/// String inputs borrow, so the read-only paths still avoid cloning the whole
/// input batch. Token-id inputs have no text form and project to their decimal
/// rendering, matching how a token-native completions prompt is already
/// treated.
pub fn embedding_inputs(request: &CreateEmbeddingRequest) -> Cow<'_, [String]> {
    match &request.input {
        EmbeddingInput::String(text) => Cow::Borrowed(std::slice::from_ref(text)),
        EmbeddingInput::StringArray(texts) => Cow::Borrowed(texts),
        EmbeddingInput::IntegerArray(ids) => Cow::Owned(ids.iter().map(u32::to_string).collect()),
        EmbeddingInput::ArrayOfIntegerArray(rows) => Cow::Owned(
            rows.iter()
                .flatten()
                .map(u32::to_string)
                .collect::<Vec<_>>(),
        ),
    }
}

/// An Ollama `keep_alive` duration: seconds or a Go-duration string.
#[derive(Debug, Clone)]
pub enum OllamaKeepAlive {
    Seconds(f64),
    Duration(String),
}

impl<'de> Deserialize<'de> for OllamaKeepAlive {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum WireValue {
            Seconds(f64),
            Duration(String),
        }

        match WireValue::deserialize(deserializer)? {
            WireValue::Seconds(seconds) if seconds.is_finite() => Ok(Self::Seconds(seconds)),
            WireValue::Seconds(_) => Err(D::Error::custom("keep_alive seconds must be finite")),
            WireValue::Duration(duration) if is_go_duration(&duration) => {
                Ok(Self::Duration(duration))
            }
            WireValue::Duration(_) => Err(D::Error::custom(
                "keep_alive must be seconds or a valid Go duration string",
            )),
        }
    }
}

fn is_go_duration(value: &str) -> bool {
    let is_negative = value.starts_with('-');
    let mut remaining = value
        .strip_prefix('+')
        .or_else(|| value.strip_prefix('-'))
        .unwrap_or(value);
    if remaining == "0" {
        return true;
    }
    if remaining.is_empty() {
        return false;
    }

    let max_nanos = if is_negative {
        i64::MAX as u64 + 1
    } else {
        i64::MAX as u64
    };
    let mut nanos = 0_u64;
    while !remaining.is_empty() {
        let mut has_digit = false;
        let mut has_decimal = false;
        let number_start = remaining;
        while let Some(character) = remaining.chars().next() {
            if character.is_ascii_digit() {
                has_digit = true;
            } else if character == '.' && !has_decimal {
                has_decimal = true;
            } else {
                break;
            }
            remaining = &remaining[character.len_utf8()..];
        }
        if !has_digit {
            return false;
        }
        let number = &number_start[..number_start.len() - remaining.len()];
        let Some((unit, unit_nanos)) = [
            ("ns", 1_u64),
            ("us", 1_000),
            ("µs", 1_000),
            ("μs", 1_000),
            ("ms", 1_000_000),
            ("s", 1_000_000_000),
            ("m", 60_000_000_000),
            ("h", 3_600_000_000_000),
        ]
        .into_iter()
        .find(|(unit, _)| remaining.starts_with(*unit)) else {
            return false;
        };
        remaining = &remaining[unit.len()..];
        let Some(component_nanos) = duration_component_nanos(number, unit_nanos, max_nanos) else {
            return false;
        };
        let Some(next_nanos) = nanos.checked_add(component_nanos) else {
            return false;
        };
        if next_nanos > max_nanos {
            return false;
        }
        nanos = next_nanos;
    }

    true
}

fn duration_component_nanos(number: &str, unit_nanos: u64, max_nanos: u64) -> Option<u64> {
    let (integer, fraction) = number.split_once('.').unwrap_or((number, ""));
    let max_integer = max_nanos / unit_nanos;
    let mut integer_nanos = 0_u64;
    for digit in integer.bytes() {
        integer_nanos = integer_nanos
            .checked_mul(10)?
            .checked_add(u64::from(digit - b'0'))?;
        if integer_nanos > max_integer {
            return None;
        }
    }

    let mut fraction_nanos = 0_u64;
    let mut unit_fraction = unit_nanos;
    for digit in fraction.bytes() {
        unit_fraction /= 10;
        fraction_nanos = fraction_nanos.checked_add(u64::from(digit - b'0') * unit_fraction)?;
    }
    integer_nanos
        .checked_mul(unit_nanos)?
        .checked_add(fraction_nanos)
}

/// Ollama native Embed request (`POST /api/embed`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OllamaEmbedRequest {
    pub model: String,
    pub input: Option<StringOrList>,
    pub truncate: Option<bool>,
    pub options: Option<Map<String, Value>>,
    pub keep_alive: Option<OllamaKeepAlive>,
    pub dimensions: Option<i64>,
}

impl OllamaEmbedRequest {
    pub fn input_count(&self) -> usize {
        match self.input.as_ref() {
            Some(StringOrList::String(input)) => usize::from(!input.is_empty()),
            Some(StringOrList::List(inputs)) => inputs.len(),
            None => 0,
        }
    }

    pub fn inputs(&self) -> Vec<String> {
        match self.input.as_ref() {
            Some(StringOrList::String(input)) if input.is_empty() => Vec::new(),
            Some(input) => input.as_vec(),
            None => Vec::new(),
        }
    }
}

/// Ollama legacy native Embeddings request (`POST /api/embeddings`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OllamaEmbeddingsRequest {
    pub model: String,
    #[serde(default)]
    pub prompt: String,
    pub options: Option<Map<String, Value>>,
    pub keep_alive: Option<OllamaKeepAlive>,
}

/// Chat-shaped embeddings request (`POST /v1/chat/embeddings`).
///
/// Carries a `messages` array instead of flat `input`. The mock extracts
/// text content from each message and embeds those strings.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatEmbeddingRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub encoding_format: Option<String>,
}

impl ChatEmbeddingRequest {
    /// Collect text content from every message with `String` content.
    pub fn text_inputs(&self) -> Vec<String> {
        self.messages
            .iter()
            .filter_map(|m| match &m.content {
                Value::String(s) => Some(s.clone()),
                _ => None,
            })
            .collect()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct QueryText {
    pub text: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PassageText {
    pub text: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RankingRequest {
    pub model: String,
    pub query: QueryText,
    pub passages: Vec<PassageText>,
}

impl RankingRequest {
    pub fn query_text(&self) -> &str {
        &self.query.text
    }

    pub fn passage_texts(&self) -> Vec<&str> {
        self.passages.iter().map(|p| p.text.as_str()).collect()
    }
}

fn default_tei_model() -> String {
    "tei-reranker".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct HFTEIRerankRequest {
    pub query: String,
    pub texts: Option<Vec<String>>,
    pub documents: Option<Vec<String>>,
    #[serde(default = "default_tei_model")]
    pub model: String,
}

impl HFTEIRerankRequest {
    pub fn query_text(&self) -> &str {
        &self.query
    }

    pub fn passage_texts(&self) -> Vec<&str> {
        match (&self.texts, &self.documents) {
            (Some(v), _) => v.iter().map(String::as_str).collect(),
            (None, Some(v)) => v.iter().map(String::as_str).collect(),
            _ => Vec::new(),
        }
    }
}

fn default_cohere_model() -> String {
    "cohere-reranker".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct CohereRerankRequest {
    pub query: String,
    pub documents: Vec<String>,
    #[serde(default = "default_cohere_model")]
    pub model: String,
}

impl CohereRerankRequest {
    pub fn query_text(&self) -> &str {
        &self.query
    }

    pub fn passage_texts(&self) -> Vec<&str> {
        self.documents.iter().map(String::as_str).collect()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TGIParameters {
    #[serde(default = "tgi_default_max_new_tokens")]
    pub max_new_tokens: usize,
}

fn tgi_default_max_new_tokens() -> usize {
    50
}

impl Default for TGIParameters {
    fn default() -> Self {
        Self { max_new_tokens: 50 }
    }
}

fn default_tgi_model() -> String {
    "tgi".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct TGIGenerateRequest {
    pub inputs: Option<String>,
    #[serde(default)]
    pub parameters: TGIParameters,
    #[serde(default = "default_tgi_model")]
    pub model: String,
    #[serde(default)]
    pub ignore_eos: bool,
    pub min_tokens: Option<usize>,
}

impl TGIGenerateRequest {
    pub fn prompt_text(&self) -> String {
        self.inputs.clone().unwrap_or_else(|| "Hello!".to_string())
    }

    pub fn max_tokens(&self) -> Option<usize> {
        Some(self.parameters.max_new_tokens)
    }
}

/// Image response format, owned upstream and re-exported through
/// `dynamo-protocols`. Same two variants on the same `url` / `b64_json` wire
/// spellings as the local copy it replaces.
pub use dynamo_protocols::types::ImageResponseFormat;

fn default_image_model() -> String {
    "black-forest-labs/FLUX.1-dev".to_string()
}

fn default_image_n() -> serde_json::Number {
    1.into()
}

fn default_image_response_format() -> ImageResponseFormat {
    ImageResponseFormat::B64Json
}

#[derive(Debug, Clone, Deserialize)]
pub struct ImageGenerationRequest {
    pub prompt: String,
    #[serde(default = "default_image_model")]
    pub model: String,
    // Preserve numeric input until the handler's range check so counts above
    // u32::MAX receive the documented 400 instead of an extractor-level 422.
    #[serde(default = "default_image_n")]
    pub n: serde_json::Number,
    #[serde(default = "default_image_response_format")]
    pub response_format: ImageResponseFormat,
    #[serde(default)]
    pub stream: bool,
    pub size: Option<String>,
    pub quality: Option<String>,
    pub style: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ImageRetrievalInput {
    #[serde(rename = "type")]
    pub kind: String,
    pub url: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ImageRetrievalRequest {
    pub input: Vec<ImageRetrievalInput>,
}

fn default_solido_inference_model() -> String {
    "default-model".to_string()
}

/// Oracle `SolidoRAGRequest.filters` defaults to `{}` (an empty mapping),
/// not JSON null.
fn default_solido_filters() -> Value {
    Value::Object(serde_json::Map::new())
}

#[derive(Debug, Clone, Deserialize)]
pub struct SolidoRAGRequest {
    pub query: Vec<String>,
    #[serde(default = "default_solido_filters")]
    pub filters: Value,
    #[serde(default = "default_solido_inference_model")]
    pub inference_model: String,
    #[serde(default)]
    pub ignore_eos: bool,
    pub min_tokens: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    /// Prompt tokens written into the provider KV cache. Emitted only when
    /// `--usage-cache-write-tokens` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<usize>,
    /// Prompt cache misses configured by `--usage-cache-miss-tokens`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_miss_tokens: Option<usize>,
    /// Gemini `toolUsePromptTokenCount`, configured by
    /// `--usage-tool-use-prompt-tokens`.
    #[serde(
        rename = "toolUsePromptTokenCount",
        skip_serializing_if = "Option::is_none"
    )]
    pub tool_use_prompt_token_count: Option<usize>,
    /// Prompt-audio duration in seconds, configured by
    /// `--usage-prompt-audio-seconds`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_audio_seconds: Option<f64>,
    /// Anthropic disjoint cache-read count. Serialized only into the Anthropic
    /// `messages` usage object (see [`crate::handlers`]), never the OpenAI usage
    /// (OpenAI reports cache reads via `prompt_tokens_details.cached_tokens`).
    #[serde(skip)]
    pub cache_read_input_tokens: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: usize,
    /// Output audio tokens configured by `--usage-completion-audio-tokens`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_tokens: Option<usize>,
    /// Accepted predicted-output tokens configured by
    /// `--usage-accepted-prediction-tokens`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accepted_prediction_tokens: Option<usize>,
    /// Rejected predicted-output tokens configured by
    /// `--usage-rejected-prediction-tokens`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejected_prediction_tokens: Option<usize>,
}

/// OpenAI/vLLM-style prompt token breakdown. `cached_tokens` is the prefix
/// served from the KV cache (read by AIPerf as `usage_prompt_cache_read_tokens`).
#[derive(Debug, Clone, Default, Serialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: usize,
    /// Prompt audio tokens configured by `--usage-prompt-audio-tokens`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_tokens: Option<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ollama_embed_input_count_matches_loading_semantics_without_cloning() {
        let empty: OllamaEmbedRequest =
            serde_json::from_str(r#"{"model":"x","input":""}"#).unwrap();
        let batch: OllamaEmbedRequest =
            serde_json::from_str(r#"{"model":"x","input":["","a"]}"#).unwrap();
        let omitted: OllamaEmbedRequest = serde_json::from_str(r#"{"model":"x"}"#).unwrap();

        assert_eq!(empty.input_count(), 0);
        assert_eq!(batch.input_count(), 2);
        assert_eq!(omitted.input_count(), 0);
    }

    #[test]
    fn chat_request_parses_max_completion_tokens() {
        let raw = r#"{"model": "x", "messages": [], "max_completion_tokens": 42}"#;
        let req: ChatCompletionRequest = serde_json::from_str(raw).unwrap();
        assert_eq!(req.max_output_tokens(), Some(42));
    }

    #[test]
    fn completion_prompt_joins_list() {
        let raw = r#"{"model": "x", "prompt": ["a", "", "b"]}"#;
        let req: CompletionRequest = serde_json::from_str(raw).unwrap();
        assert_eq!(req.prompt_text(), "a\nb");
    }

    #[test]
    fn embedding_input_covers_text_and_token_id_forms() {
        let single: CreateEmbeddingRequest =
            serde_json::from_str(r#"{"model": "x", "input": "hello"}"#).unwrap();
        assert_eq!(
            embedding_inputs(&single).to_vec(),
            vec!["hello".to_string()]
        );

        let list: CreateEmbeddingRequest =
            serde_json::from_str(r#"{"model": "x", "input": ["a", "b"]}"#).unwrap();
        assert_eq!(
            embedding_inputs(&list).to_vec(),
            vec!["a".to_string(), "b".to_string()]
        );

        // The shared input type accepts the token-id forms the local copy refused.
        let ids: CreateEmbeddingRequest =
            serde_json::from_str(r#"{"model": "x", "input": [7, 8]}"#).unwrap();
        assert_eq!(
            embedding_inputs(&ids).to_vec(),
            vec!["7".to_string(), "8".to_string()]
        );

        let nested: CreateEmbeddingRequest =
            serde_json::from_str(r#"{"model": "x", "input": [[7, 8], [9]]}"#).unwrap();
        assert_eq!(
            embedding_inputs(&nested).to_vec(),
            vec!["7".to_string(), "8".to_string(), "9".to_string()]
        );
    }

    #[test]
    fn include_usage_reads_stream_options() {
        let raw = r#"{"model": "x", "messages": [], "stream": true, "stream_options": {"include_usage": true}}"#;
        let req: ChatCompletionRequest = serde_json::from_str(raw).unwrap();
        assert!(req.include_usage());
    }

    #[test]
    fn completion_requests_read_continuous_usage_and_first_chunk_policy() {
        let chat: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "model": "x",
                "messages": [],
                "stream": true,
                "stream_options": {
                    "include_usage": true,
                    "continuous_usage_stats": true
                },
                "mock_first_chunk_tokens": 3
            }"#,
        )
        .unwrap();
        assert!(chat.continuous_usage_stats());
        assert_eq!(chat.first_chunk_tokens(), 3);

        let text: CompletionRequest = serde_json::from_str(
            r#"{
                "model": "x",
                "prompt": "hello",
                "stream": true,
                "stream_options": {"continuous_usage_stats": true},
                "mock_first_chunk_tokens": 0
            }"#,
        )
        .unwrap();
        assert!(text.continuous_usage_stats());
        assert_eq!(text.first_chunk_tokens(), 1);

        let chat_defaults: ChatCompletionRequest =
            serde_json::from_str(r#"{"model":"x","messages":[]}"#).unwrap();
        assert!(!chat_defaults.continuous_usage_stats());
        assert_eq!(chat_defaults.first_chunk_tokens(), 1);

        let text_defaults: CompletionRequest =
            serde_json::from_str(r#"{"model":"x","prompt":"hello"}"#).unwrap();
        assert!(!text_defaults.continuous_usage_stats());
        assert_eq!(text_defaults.first_chunk_tokens(), 1);
    }

    #[test]
    fn tei_prefers_texts_over_documents() {
        let req: HFTEIRerankRequest =
            serde_json::from_str(r#"{"query": "q", "texts": ["t1"], "documents": ["d1"]}"#)
                .unwrap();
        assert_eq!(req.passage_texts(), vec!["t1"]);
    }

    #[test]
    fn reasoning_effort_token_counts() {
        // The three oracle-pinned levels keep their established budgets.
        assert_eq!(reasoning_tokens(&ReasoningEffort::Low), 100);
        assert_eq!(reasoning_tokens(&ReasoningEffort::Medium), 250);
        assert_eq!(reasoning_tokens(&ReasoningEffort::High), 500);
        // The levels upstream added later are monotone extensions, not pins.
        assert_eq!(reasoning_tokens(&ReasoningEffort::None), 0);
        assert!(
            reasoning_tokens(&ReasoningEffort::Minimal) < reasoning_tokens(&ReasoningEffort::Low)
        );
        assert!(
            reasoning_tokens(&ReasoningEffort::High) < reasoning_tokens(&ReasoningEffort::Xhigh)
        );
        assert!(
            reasoning_tokens(&ReasoningEffort::Xhigh) < reasoning_tokens(&ReasoningEffort::Max)
        );
    }
}
