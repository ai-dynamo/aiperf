// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Anthropic Messages request, response, usage, and replay dialect.

use crate::cpython_compat::repr::value_is_truthy;
use crate::model::exchange::headers::HeaderList;
use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use crate::endpoints::contract::{
    build_plain_assistant_turn, merge_extra, prepared_effective_model,
};
use crate::endpoints::extraction::{PartTypes, append_tool_text, extract_inputs};
use crate::endpoints::models::{
    EndpointError, EndpointResult, ExtractedPayload, ParsedResponse, RequestInfo, RequestRecord,
    ResponseData, ServerResponse, Turn,
};
use crate::endpoints::openai::{
    build_program_envelope, build_reserved_plan, format_messages_array_wires, latest_turn_attr,
    non_empty_field, require_prepared_last_turn, require_prepared_turns,
};
use crate::endpoints::registry::{
    PreparedEndpointBehavior, PreparedReadinessRequest, PreparedRequest, ReadinessMethod,
    ReadinessPolicy, ReadinessSuccess, format_legacy_payload,
};
use crate::endpoints::{Endpoint, EndpointConfig, RawEndpointConfig};
use crate::segment_store::body_plan::BodyPlan;

const ANTHROPIC_VERSION: &str = "2023-06-01";

/// The `max_tokens` Messages sends when a turn authors no cap; the API requires one.
const DEFAULT_MAX_TOKENS: u32 = 1_024;

const MESSAGE: &str = "message";
const MESSAGE_START: &str = "message_start";
const CONTENT_BLOCK_START: &str = "content_block_start";
const CONTENT_BLOCK_DELTA: &str = "content_block_delta";
const CONTENT_BLOCK_STOP: &str = "content_block_stop";
const MESSAGE_DELTA: &str = "message_delta";
const MESSAGE_STOP: &str = "message_stop";
const PING: &str = "ping";
const ERROR: &str = "error";

const TEXT: &str = "text";
const THINKING: &str = "thinking";
const TOOL_USE: &str = "tool_use";

/// Anthropic (and Bedrock) reject a request carrying more than this many
/// `cache_control` breakpoints: "A maximum of 4 blocks with cache_control
/// may be provided. Found N."
const MAX_ANTHROPIC_CACHE_BLOCKS: usize = 4;

/// Tag the newest content blocks with ephemeral `cache_control`, newest
/// block first, never exceeding the budget — the oracle's
/// `add_anthropic_caching` (Harbor bfc6c005) applied to
/// the translated payload: the oracle tags the OpenAI-shape content items
/// newest-first (wrapping string content as one text block), which the
/// provider translation carries onto the corresponding content blocks, so
/// the equivalent here tags the translated content blocks directly —
/// `text`/`image`/`tool_result` blocks, never `tool_use` blocks (the
/// oracle's walk never sees the separate OpenAI `tool_calls` field).
fn tag_cache_blocks(blocks: &mut [Value], remaining: &mut usize) {
    for block in blocks.iter_mut().rev() {
        if *remaining == 0 {
            break;
        }
        let taggable = block
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|kind| kind != TOOL_USE);
        if taggable {
            block["cache_control"] = json!({"type": "ephemeral"});
            *remaining -= 1;
        }
    }
}

/// Apply the oracle's cache-breakpoint placement (Harbor bfc6c005)
/// to a translated Messages payload: messages
/// newest-first, content blocks newest-first within each, the system blocks
/// last (the oracle's message list carries the system message first, so its
/// newest-first walk reaches it only when the conversation is short), never
/// more than [`MAX_ANTHROPIC_CACHE_BLOCKS`] breakpoints.
fn add_anthropic_caching(messages: &mut [Value], system: &mut [Value]) {
    let mut remaining = MAX_ANTHROPIC_CACHE_BLOCKS;
    for message in messages.iter_mut().rev() {
        if remaining == 0 {
            break;
        }
        if let Some(content) = message.get_mut("content").and_then(Value::as_array_mut) {
            tag_cache_blocks(content, &mut remaining);
        }
    }
    if remaining > 0 {
        tag_cache_blocks(system, &mut remaining);
    }
}
const TOOL_RESULT: &str = "tool_result";

const TEXT_DELTA: &str = "text_delta";
const THINKING_DELTA: &str = "thinking_delta";
const INPUT_JSON_DELTA: &str = "input_json_delta";
const SIGNATURE_DELTA: &str = "signature_delta";

#[derive(Clone, Debug, Eq, PartialEq)]
enum BlockIndex {
    Number(i128),
    Fraction(u64),
    Text(String),
}

impl BlockIndex {
    fn from_value(value: &Value) -> Option<Self> {
        match value {
            Value::Null => None,
            Value::Bool(value) => Some(Self::Number(i128::from(*value))),
            Value::Number(value) => {
                if let Some(integer) = value.as_i64() {
                    return Some(Self::Number(i128::from(integer)));
                }
                if let Some(integer) = value.as_u64() {
                    return Some(Self::Number(i128::from(integer)));
                }
                let float = value.as_f64()?;
                if float.is_finite()
                    && float.fract() == 0.0
                    && (i64::MIN as f64..18_446_744_073_709_551_616.0).contains(&float)
                {
                    return Some(Self::Number(float as i128));
                }
                float.is_finite().then_some(Self::Fraction(float.to_bits()))
            }
            Value::String(value) => Some(Self::Text(value.clone())),
            Value::Array(_) | Value::Object(_) => None,
        }
    }
}

impl Ord for BlockIndex {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Number(left), Self::Number(right)) => left.cmp(right),
            (Self::Fraction(left), Self::Fraction(right)) => {
                f64::from_bits(*left).total_cmp(&f64::from_bits(*right))
            }
            (Self::Number(integer), Self::Fraction(bits)) => {
                compare_integer_fraction(*integer, f64::from_bits(*bits))
            }
            (Self::Fraction(bits), Self::Number(integer)) => {
                compare_integer_fraction(*integer, f64::from_bits(*bits)).reverse()
            }
            (Self::Text(left), Self::Text(right)) => left.cmp(right),
            (Self::Text(_), _) => Ordering::Greater,
            (_, Self::Text(_)) => Ordering::Less,
        }
    }
}

impl PartialOrd for BlockIndex {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn compare_integer_fraction(integer: i128, fraction: f64) -> Ordering {
    if fraction < i64::MIN as f64 {
        return Ordering::Greater;
    }
    if fraction >= 18_446_744_073_709_551_616.0 {
        return Ordering::Less;
    }
    integer
        .cmp(&(fraction.trunc() as i128))
        .then_with(|| 0.0_f64.total_cmp(&fraction.fract()))
}

type IndexedBlocks = BTreeMap<BlockIndex, Map<String, Value>>;

/// Apply the Anthropic Messages credential rule to one header set.
///
/// `x-api-key` is hard-assigned so an authored `api_key` overrides a
/// preconfigured header, while `anthropic-version` is only defaulted. Shared
/// with out-of-band requests through
/// [`auth_headers_for_endpoint`](crate::endpoints::auth_headers_for_endpoint) so
/// a control-plane POST authenticates exactly as inference does. Explicit bearer
/// mode assigns Authorization and suppresses x-api-key; version defaulting is unchanged.
pub(crate) fn apply_messages_auth_headers(
    headers: &mut HeaderList,
    api_key: Option<&str>,
    auth_type: Option<crate::model::exchange::endpoint::EndpointAuthType>,
) {
    if auth_type == Some(crate::model::exchange::endpoint::EndpointAuthType::Bearer) {
        headers.retain(|name, _| {
            !name.eq_ignore_ascii_case("x-api-key") && !name.eq_ignore_ascii_case("authorization")
        });
        if let Some(token) = api_key.filter(|key| !key.is_empty()) {
            headers.insert("authorization".into(), format!("Bearer {token}"));
        }
    } else if auth_type.is_none()
        && let Some(api_key) = api_key.filter(|key| !key.is_empty())
    {
        headers.insert("x-api-key".into(), api_key.to_owned());
    }
    if !headers.contains_key("anthropic-version") {
        headers.insert("anthropic-version".into(), ANTHROPIC_VERSION.into());
    }
}

/// Anthropic Messages API dialect (`/v1/messages`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MessagesEndpoint;

impl MessagesEndpoint {
    /// Fold sparse Messages usage updates before the shared last-usage projection.
    /// Input/cache counts arrive at message_start; output counts arrive at message_delta.
    /// Absence remains absence, and no total is synthesized.
    ///
    /// Fold order matches the pinned oracle's `extract_response_data`, which
    /// `setdefault`s earlier frames onto the final one in order: the current
    /// frame's own keys always win, and a key the current frame omits takes
    /// the EARLIEST earlier frame's value.
    /// The accumulator therefore inserts first-wins and each frame's folded
    /// usage overlays the current frame on top of it.
    pub fn accumulate_stream_usage(
        &self,
        previous: &mut Map<String, Value>,
        update: &Value,
    ) -> Value {
        if let Some(update) = update.as_object() {
            let mut folded = previous.clone();
            folded.extend(
                update
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone())),
            );
            for (key, value) in update {
                previous.entry(key.clone()).or_insert_with(|| value.clone());
            }
            Value::Object(folded)
        } else {
            update.clone()
        }
    }

    /// Project Messages events onto the shared bounded canonical capture.
    pub(crate) fn agent_capture_chunk(
        frame: &Value,
        empty_tool_index: Option<usize>,
    ) -> Result<
        Option<crate::endpoints::chat_chunk::ChatChunk>,
        crate::model::exchange::measure::DispatchFailure,
    > {
        use crate::model::exchange::measure::DispatchFailure;
        let kind = frame
            .get("type")
            .and_then(Value::as_str)
            .ok_or(DispatchFailure::MalformedStream)?;
        let mut delta = json!({});
        let mut finish = Value::Null;
        match kind {
            CONTENT_BLOCK_START => {
                let block = frame
                    .get("content_block")
                    .ok_or(DispatchFailure::MalformedStream)?;
                if block.get("type").and_then(Value::as_str) != Some(TOOL_USE) {
                    return Ok(None);
                }
                let index = frame
                    .get("index")
                    .and_then(Value::as_u64)
                    .ok_or(DispatchFailure::MalformedStream)?;
                let id = block
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or(DispatchFailure::MalformedStream)?;
                let name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or(DispatchFailure::MalformedStream)?;
                let input = block
                    .get("input")
                    .filter(|input| input.is_object())
                    .ok_or(DispatchFailure::MalformedStream)?;
                let arguments = if input.as_object().is_some_and(Map::is_empty) {
                    String::new()
                } else {
                    serde_json::to_string(input).map_err(|_| DispatchFailure::MalformedStream)?
                };
                delta["tool_calls"] = json!([{"index":index,"id":id,"type":"function","function":{"name":name,"arguments":arguments}}]);
            }
            CONTENT_BLOCK_DELTA => {
                let part = frame.get("delta").ok_or(DispatchFailure::MalformedStream)?;
                match part.get("type").and_then(Value::as_str) {
                    Some(TEXT_DELTA) => {
                        delta["content"] = part
                            .get("text")
                            .filter(|text| text.is_string())
                            .ok_or(DispatchFailure::MalformedStream)?
                            .clone();
                    }
                    Some(INPUT_JSON_DELTA) => {
                        let index = frame
                            .get("index")
                            .and_then(Value::as_u64)
                            .ok_or(DispatchFailure::MalformedStream)?;
                        let arguments = part
                            .get("partial_json")
                            .and_then(Value::as_str)
                            .ok_or(DispatchFailure::MalformedStream)?;
                        delta["tool_calls"] =
                            json!([{"index":index,"function":{"arguments":arguments}}]);
                    }
                    Some(THINKING_DELTA | SIGNATURE_DELTA) => return Ok(None),
                    _ => return Err(DispatchFailure::MalformedStream),
                }
            }
            CONTENT_BLOCK_STOP => {
                let Some(index) = empty_tool_index else {
                    return Ok(None);
                };
                delta["tool_calls"] = json!([{"index":index,"function":{"arguments":"{}"}}]);
            }
            MESSAGE_DELTA => {
                let reason = frame
                    .get("delta")
                    .and_then(|delta| delta.get("stop_reason"))
                    .and_then(Value::as_str);
                finish = match reason {
                    Some("tool_use") => "tool_calls",
                    Some("end_turn" | "stop_sequence") => "stop",
                    Some("max_tokens") => "length",
                    None => return Ok(None),
                    _ => return Err(DispatchFailure::MalformedStream),
                }
                .into();
            }
            MESSAGE_START | MESSAGE_STOP | PING => return Ok(None),
            ERROR => return Err(DispatchFailure::MalformedStream),
            _ => return Err(DispatchFailure::MalformedStream),
        }
        serde_json::from_value(json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":delta,"finish_reason":finish}]}))
            .map(Some).map_err(|_| DispatchFailure::MalformedStream)
    }
}

static MESSAGES_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "messages",
        aliases: &[],
        description: "Anthropic Messages API",
        endpoint_path: Some("/v1/messages"),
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
        ],
        output_modalities: &[crate::endpoints::Modality::Tokens],
        metrics_title: "LLM Metrics",
        service_kind: "llm",
        consumes_system_message: true,
        supports_cache_bust: true,
        test_only: false,
    };

impl Endpoint for MessagesEndpoint {
    fn format_headers(&self, config: &EndpointConfig) -> EndpointResult<HeaderList> {
        let mut headers = crate::model::exchange::headers::HeaderList::from([(
            "content-type",
            "application/json",
        )]);
        headers.extend(config.headers.clone());
        if config.auth_type.is_none() {
            // The Messages API key lands on `x-api-key`, not `Authorization`,
            // so the per-request URL-derived Basic auth (the binding's
            // `url_authorization`) composes with it the way the oracle's
            // client sends both; only an authored
            // `Authorization` header conflicts.
            crate::endpoints::url_auth::validate_url_credentials(&headers, &config.urls, false)?;
        }
        // An explicit auth mechanism (SigV4) owns credentialing; suppress the
        // api_key-derived x-api-key exactly as the bearer dialects do.
        apply_messages_auth_headers(&mut headers, config.api_key.as_deref(), config.auth_type);
        Ok(headers)
    }

    /// The readiness oracle's dedicated Anthropic Messages template: the same
    /// one-message body as chat, but `max_tokens` is required by the API and the
    /// default path is `/v1/messages`.
    fn readiness_policy(
        &self,
        config: &EndpointConfig,
        model: &str,
    ) -> EndpointResult<ReadinessPolicy> {
        let headers = self.format_headers(config)?;
        crate::endpoints::openai::openai_readiness_policy(
            config,
            model,
            PreparedReadinessRequest {
                method: ReadinessMethod::Post,
                path: config.path.as_deref().unwrap_or("/v1/messages").into(),
                headers,
                body: Some(json!({
                    "messages": [{"role": "user", "content": "Lo"}],
                    "max_tokens": 1,
                    "model": model,
                })),
                success: ReadinessSuccess::NonServerError,
            },
        )
    }

    fn format_agent_payload(&self, mut body: Value) -> EndpointResult<Value> {
        let object = body.as_object_mut().ok_or_else(|| {
            crate::endpoints::models::EndpointError::InvalidRequest(
                "agent envelope must be an object".into(),
            )
        })?;
        let history: Vec<crate::model::exchange::wire::ChatMessage> =
            serde_json::from_value(object.remove("messages").ok_or_else(|| {
                crate::endpoints::models::EndpointError::InvalidRequest(
                    "agent envelope requires messages".into(),
                )
            })?)?;
        Self::lower_agent_messages(object, history)?;
        Ok(body)
    }

    fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan> {
        format_legacy_payload(self, request_info)
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        let Some(object) = response.json.as_ref().and_then(Value::as_object) else {
            return Ok(None);
        };
        // Python's parse_response dispatches on any
        // non-null `type` value; a non-string value falls through its
        // `match`'s `case _:` and is logged before returning None. Mirror
        // that observability instead of silently discarding a malformed
        // `type` field.
        let Some(type_value) = object.get("type") else {
            return Ok(None);
        };
        let Some(event_type) = type_value.as_str() else {
            tracing::debug!(
                type_value = %type_value,
                "unknown Anthropic SSE event type: not a string"
            );
            return Ok(None);
        };
        if normalized_eq(event_type, MESSAGE) {
            return Ok(parse_non_streaming(response.perf_ns, object));
        }
        Ok(parse_streaming_event(response.perf_ns, object, event_type))
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        let mut result = extract_inputs(body, &PartTypes::messages());
        let Some(payload) = body.as_object() else {
            return result;
        };
        walk_system(payload, &mut result);
        walk_tool_schemas(payload, &mut result);
        walk_tool_blocks(payload, &mut result);
        result
    }

    fn extract_response_data(&self, record: &RequestRecord) -> EndpointResult<Vec<ParsedResponse>> {
        let mut parsed = Vec::new();
        for response in &record.responses {
            if let Some(item) = self.parse_response(response)? {
                parsed.push(item);
            }
        }
        let usage_indices = parsed
            .iter()
            .enumerate()
            .filter_map(|(index, item)| {
                item.usage
                    .as_ref()
                    .and_then(Value::as_object)
                    .filter(|usage| !usage.is_empty())
                    .map(|_| index)
            })
            .collect::<Vec<_>>();
        if let Some((&final_index, earlier_indices)) = usage_indices.split_last()
            && !earlier_indices.is_empty()
        {
            let earlier = earlier_indices
                .iter()
                .filter_map(|index| parsed[*index].usage.as_ref()?.as_object().cloned())
                .collect::<Vec<_>>();
            if let Some(final_usage) = parsed[final_index]
                .usage
                .as_mut()
                .and_then(Value::as_object_mut)
            {
                for usage in earlier {
                    for (key, value) in usage {
                        final_usage.entry(key).or_insert(value);
                    }
                }
            }
        }
        Ok(parsed)
    }

    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        let mut text_parts = Vec::new();
        let mut thinking_by_index = IndexedBlocks::new();
        let mut tool_uses_by_index = IndexedBlocks::new();

        for response in &record.responses {
            let Some(object) = response.json.as_ref().and_then(Value::as_object) else {
                continue;
            };
            absorb_event(
                object,
                &mut text_parts,
                &mut thinking_by_index,
                &mut tool_uses_by_index,
            );
        }

        if thinking_by_index.is_empty() && tool_uses_by_index.is_empty() {
            return build_plain_assistant_turn(self, record);
        }

        let mut content = Vec::new();
        content.extend(thinking_by_index.into_values().map(finalize_thinking));
        let text = text_parts.concat();
        if !text.is_empty() {
            content.push(json!({"type":"text","text":text}));
        }
        content.extend(tool_uses_by_index.into_values().map(finalize_tool_use));
        Ok(Some(Turn {
            role: Some("assistant".into()),
            raw_messages: Some(vec![json!({"role":"assistant","content":content})]),
            ..Turn::default()
        }))
    }

    fn part_types(&self) -> PartTypes {
        PartTypes::messages()
    }

    fn captures_assistant_turn(&self) -> bool {
        true
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &MESSAGES_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for MessagesEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &MESSAGES_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "MessagesEndpoint",
    },
    descriptor: &MESSAGES_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::Messages),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            MessagesEndpoint,
            crate::endpoints::EndpointType::Messages
        )
    ),
});

impl MessagesEndpoint {
    /// Lower an agent envelope assembled from pre-serialized message wires plus
    /// the pre-serialized override tail.
    ///
    /// Byte-identical to [`Self::format_agent_payload`] over the assembled body
    /// `{"messages":[…],<override tail>}`, but the message history is parsed
    /// once into typed messages instead of being materialized as a
    /// `serde_json::Value` and re-emitted.
    pub(crate) fn format_agent_payload_from_wire(
        &self,
        messages: &[bytes::Bytes],
        override_inner: &[u8],
    ) -> EndpointResult<Value> {
        let mut body = crate::endpoints::agent_body::parse_override_tail(override_inner)?;
        let object = body.as_object_mut().ok_or_else(|| {
            crate::endpoints::models::EndpointError::InvalidRequest(
                "agent envelope must be an object".into(),
            )
        })?;
        let history = crate::endpoints::agent_body::parse_message_wires(messages)?;
        Self::lower_agent_messages(object, history)?;
        Ok(body)
    }

    /// Splice this dialect's top-level fields onto the assembled envelope whose
    /// `messages` key is already removed, then lower the canonical
    /// history into the Messages `messages`/`system` arrays.
    ///
    /// The insertion order here is the wire order: the value-based and
    /// wire-based entry points share it so both serialize identically.
    fn lower_agent_messages(
        object: &mut Map<String, Value>,
        history: Vec<crate::model::exchange::wire::ChatMessage>,
    ) -> EndpointResult<()> {
        use crate::model::exchange::wire::ChatRole;
        let mut messages: Vec<Value> = Vec::new();
        let mut system = Vec::new();
        for message in history {
            if matches!(message.role, ChatRole::System | ChatRole::Developer) {
                if let Some(text) = message.content {
                    system.push(json!({"type":"text","text":text}));
                }
                continue;
            }
            let mut content = Vec::new();
            if message.role == ChatRole::Tool {
                let id = message.tool_call_id.ok_or_else(|| {
                    crate::endpoints::models::EndpointError::InvalidRequest(
                        "tool result requires call identity".into(),
                    )
                })?;
                content.push(json!({"type":"tool_result","tool_use_id":id.as_str(),"content":message.content.unwrap_or_default()}));
            } else if let Some(text) = message.content.filter(|text| !text.is_empty()) {
                content.push(json!({"type":"text","text":text}));
            }
            for call in message.tool_calls {
                let input: Value = serde_json::from_str(&call.function.arguments)?;
                if !input.is_object() {
                    return Err(crate::endpoints::models::EndpointError::InvalidRequest(
                        "tool arguments must be a JSON object".into(),
                    ));
                }
                content.push(json!({"type":"tool_use","id":call.id.as_str(),"name":call.function.name,"input":input}));
            }
            let role = if message.role == ChatRole::Assistant {
                "assistant"
            } else {
                "user"
            };
            if let Some(last) = messages.last_mut().filter(|last| last["role"] == role) {
                if let Some(parts) = last["content"].as_array_mut() {
                    parts.extend(content);
                }
            } else {
                messages.push(json!({"role":role,"content":content}));
            }
        }
        // Harbor bfc6c005 applies ephemeral prompt
        // caching to every agent request against an Anthropic-dialect
        // endpoint; the dialect selection is the model gate (the oracle keys
        // on the anthropic/claude model name, and this dialect is only
        // selected for those endpoints).
        add_anthropic_caching(&mut messages, &mut system);
        object.insert("messages".into(), Value::Array(messages));
        if !system.is_empty() {
            object.insert("system".into(), Value::Array(system));
        }
        object.insert("stream".into(), Value::Bool(true));
        let cap = object
            .remove("max_completion_tokens")
            .or_else(|| object.remove("max_tokens"))
            .unwrap_or_else(|| json!(4096));
        if !cap.as_u64().is_some_and(|cap| cap > 0) {
            return Err(crate::endpoints::models::EndpointError::InvalidRequest(
                "messages requires positive max_tokens".into(),
            ));
        }
        object.insert("max_tokens".into(), cap);
        object.remove("stream_options");
        if let Some(Value::Array(tools)) = object.get_mut("tools") {
            for tool in tools {
                let function = tool
                    .get_mut("function")
                    .and_then(Value::as_object_mut)
                    .ok_or_else(|| {
                        crate::endpoints::models::EndpointError::InvalidRequest(
                            "agent tool requires function".into(),
                        )
                    })?;
                let mut flat = std::mem::take(function);
                let parameters = flat.remove("parameters").ok_or_else(|| {
                    crate::endpoints::models::EndpointError::InvalidRequest(
                        "agent tool requires parameters".into(),
                    )
                })?;
                flat.insert("input_schema".into(), parameters);
                *tool = Value::Object(flat);
            }
        }
        Ok(())
    }
}

impl PreparedEndpointBehavior for MessagesEndpoint {
    fn output_token_field(&self, _config: &RawEndpointConfig) -> Option<&'static str> {
        Some("max_tokens")
    }

    fn default_output_token_limit(&self) -> Option<u32> {
        Some(DEFAULT_MAX_TOKENS)
    }

    fn message_program_policy(&self) -> Option<crate::endpoints::registry::MessageProgramPolicy> {
        Some(crate::endpoints::registry::MessageProgramPolicy::Messages)
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        endpoint: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        let turns = require_prepared_turns(
            request,
            "Anthropic Messages endpoint requires at least one turn.",
        )?;
        let message_wires = format_messages_array_wires(request, turns)?;
        // Anthropic takes the system prompt as the top-level `system` field and
        // rejects a `system` role inside `messages`, so this dialect owns moving
        // a source's leading system messages there.
        let has_user_context = request
            .user_context_message()
            .is_some_and(|value| !value.is_empty());
        let (hoisted, message_wires) = hoist_leading_system_wires(message_wires, has_user_context)?;
        let envelope = self
            .envelope_with_system(request, endpoint, hoisted)?
            .ok_or_else(|| {
                EndpointError::InvalidRequest("Messages envelope is unavailable".into())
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
        let turns = require_prepared_turns(
            request,
            "Anthropic Messages endpoint requires at least one turn.",
        )?;
        let message_wires = format_messages_array_wires(request, turns)?;
        let has_user_context = request
            .user_context_message()
            .is_some_and(|value| !value.is_empty());
        let (hoisted, _) = hoist_leading_system_wires(message_wires, has_user_context)?;
        self.envelope_with_system(request, endpoint, hoisted)
    }

    fn renders_all_turns(&self) -> bool {
        true
    }

    fn splices_lowered_wires(&self) -> bool {
        true
    }
}

impl MessagesEndpoint {
    /// The reusable envelope, with `hoisted` system blocks appended after the
    /// host and vendor-shaped system content.
    fn envelope_with_system(
        &self,
        request: &PreparedRequest<'_>,
        endpoint: &RawEndpointConfig,
        hoisted: Vec<Value>,
    ) -> EndpointResult<Option<BodyPlan>> {
        let (turns, last) = require_prepared_last_turn(
            request,
            "Anthropic Messages endpoint requires at least one turn.",
        )?;
        let mut payload = Map::new();
        payload.insert(
            "model".into(),
            Value::String(prepared_effective_model(request, last)),
        );
        // Reserved slot: the value is discarded, the key fixes the field's
        // insertion position, and `fill_reserved` supplies the real wires.
        payload.insert("messages".into(), Value::Null);
        // Anthropic requires `max_tokens`. A compiled request whose turn
        // authors none reserves this default as its numeric output slot
        // (`default_output_token_limit`), so an invocation limit replaces it.
        payload.insert(
            "max_tokens".into(),
            Value::from(last.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS)),
        );
        if endpoint.streaming {
            payload.insert("stream".into(), Value::Bool(true));
        }

        if let Some(raw_system) = latest_turn_attr(turns, |turn| turn.raw_system.as_ref()) {
            let mut system =
                if let Some(system) = request.system_message().filter(|value| !value.is_empty()) {
                    let mut combined = Vec::with_capacity(raw_system.len() + 1);
                    combined.push(json!({"type":"text","text":system}));
                    combined.extend(raw_system.iter().cloned());
                    combined
                } else {
                    raw_system.clone()
                };
            system.extend(hoisted);
            payload.insert("system".into(), Value::Array(system));
        } else if !hoisted.is_empty() {
            let mut system = Vec::with_capacity(hoisted.len() + 1);
            if let Some(host) = request.system_message().filter(|value| !value.is_empty()) {
                system.push(json!({"type":"text","text":host}));
            }
            system.extend(hoisted);
            payload.insert("system".into(), Value::Array(system));
        } else if let Some(system) = request.system_message().filter(|value| !value.is_empty()) {
            payload.insert("system".into(), Value::String(system.to_string()));
        }
        if let Some(tools) = latest_turn_attr(turns, |turn| turn.raw_tools.as_ref()) {
            payload.insert("tools".into(), Value::Array(tools.clone()));
        }

        merge_extra(&mut payload, endpoint.extra.as_ref());
        merge_extra(&mut payload, last.extra_body.as_ref());
        build_program_envelope(payload, "messages", "max_tokens", last, endpoint)
    }
}

/// The role of one serialized message wire, when it names one.
fn wire_role(wire: &[u8]) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct RoleProbe {
        role: Option<String>,
    }
    serde_json::from_slice::<RoleProbe>(wire).ok()?.role
}

/// Move the authored leading `system`-role message wires out of the message array.
///
/// Returns their content as top-level `system` blocks (a string becomes one text
/// block; an array's blocks are kept) and the remaining wires. The synthetic user
/// context stays ahead of those remaining wires and does not mask the authored
/// prefix. Wires with no leading system message are returned untouched, with no
/// parse beyond the role probe of the first authored wire.
fn hoist_leading_system_wires(
    wires: smallvec::SmallVec<[bytes::Bytes; 1]>,
    has_user_context: bool,
) -> EndpointResult<(Vec<Value>, smallvec::SmallVec<[bytes::Bytes; 1]>)> {
    let context = usize::from(has_user_context);
    let leading = wires
        .iter()
        .skip(context)
        .take_while(|wire| wire_role(wire).as_deref() == Some("system"))
        .count();
    if leading == 0 {
        return Ok((Vec::new(), wires));
    }
    let end = context + leading;
    let mut blocks = Vec::new();
    for wire in &wires[context..end] {
        let message: Value = serde_json::from_slice(wire)?;
        match message.get("content") {
            Some(Value::String(text)) => blocks.push(json!({"type":"text","text":text})),
            Some(Value::Array(items)) => blocks.extend(items.iter().cloned()),
            _ => {}
        }
    }
    Ok((
        blocks,
        wires
            .into_iter()
            .enumerate()
            .filter(|(index, _)| *index < context || *index >= end)
            .map(|(_, wire)| wire)
            .collect(),
    ))
}

/// Compare a wire event/type name against an already-normalized constant
/// without allocating: `-` is treated as `_` and ASCII case is ignored. Runs on
/// every streamed frame, so it must stay alloc-free.
fn normalized_eq(actual: &str, expected: &str) -> bool {
    actual.len() == expected.len()
        && actual.bytes().zip(expected.bytes()).all(|(a, e)| {
            let a = if a == b'-' { b'_' } else { a };
            a.eq_ignore_ascii_case(&e)
        })
}

fn parse_non_streaming(perf_ns: u64, object: &Map<String, Value>) -> Option<ParsedResponse> {
    let data = extract_content_data(object);
    let usage = object.get("usage").cloned();
    (data.is_some() || usage.as_ref().is_some_and(value_is_truthy)).then_some(ParsedResponse {
        perf_ns,
        data,
        usage,
        sources: None,
        ..Default::default()
    })
}

fn extract_content_data(object: &Map<String, Value>) -> Option<ResponseData> {
    let blocks = object.get("content").and_then(Value::as_array)?;
    if blocks.is_empty() {
        return None;
    }
    let mut text_parts = Vec::new();
    let mut thinking_parts = Vec::new();
    let mut tool_call_parts = Vec::new();
    for block in blocks.iter().filter_map(Value::as_object) {
        accumulate_content_block(
            block,
            &mut text_parts,
            &mut thinking_parts,
            &mut tool_call_parts,
        );
    }
    let text = non_empty_concat(text_parts);
    let thinking = non_empty_concat(thinking_parts);
    let tool_call_text = tool_call_parts.concat();
    if let Some(reasoning) = thinking {
        return Some(ResponseData::Reasoning {
            content: text,
            reasoning,
        });
    }
    if !tool_call_text.is_empty() {
        return Some(ResponseData::ToolCall {
            tool_call_text,
            content: text,
        });
    }
    text.map(|text| ResponseData::Text { text })
}

fn accumulate_content_block(
    block: &Map<String, Value>,
    text_parts: &mut Vec<String>,
    thinking_parts: &mut Vec<String>,
    tool_call_parts: &mut Vec<String>,
) {
    let Some(block_type) = block.get("type").and_then(Value::as_str) else {
        return;
    };
    if normalized_eq(block_type, TEXT) {
        if let Some(text) = block
            .get("text")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
        {
            text_parts.push(text.into());
        }
    } else if normalized_eq(block_type, THINKING) {
        if let Some(thinking) = block
            .get("thinking")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
        {
            thinking_parts.push(thinking.into());
        }
    } else if normalized_eq(block_type, TOOL_USE) {
        if let Some(name) = block
            .get("name")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
        {
            tool_call_parts.push(name.into());
        }
        if let Some(input) = block.get("input").filter(|value| value_is_truthy(value))
            && let Ok(serialized) = serde_json::to_string(input)
        {
            tool_call_parts.push(serialized);
        }
    }
}

fn parse_streaming_event(
    perf_ns: u64,
    object: &Map<String, Value>,
    event_type: &str,
) -> Option<ParsedResponse> {
    if normalized_eq(event_type, MESSAGE_START) {
        let usage = object
            .get("message")
            .and_then(Value::as_object)
            .and_then(|message| non_empty_field(message, "usage"));
        return usage.map(|usage| ParsedResponse {
            perf_ns,
            data: None,
            usage: Some(usage),
            sources: None,
            ..Default::default()
        });
    }
    if normalized_eq(event_type, CONTENT_BLOCK_DELTA) {
        return parse_content_block_delta(perf_ns, object);
    }
    if normalized_eq(event_type, MESSAGE_DELTA) {
        return non_empty_field(object, "usage").map(|usage| ParsedResponse {
            perf_ns,
            data: None,
            usage: Some(usage),
            sources: None,
            ..Default::default()
        });
    }
    if normalized_eq(event_type, PING)
        || normalized_eq(event_type, CONTENT_BLOCK_START)
        || normalized_eq(event_type, CONTENT_BLOCK_STOP)
        || normalized_eq(event_type, MESSAGE_STOP)
    {
        return None;
    }
    if normalized_eq(event_type, ERROR) {
        let error_detail = object.get("error").and_then(Value::as_object);
        let error_type = error_detail
            .and_then(|error| error.get("type"))
            .and_then(Value::as_str);
        let error_message = error_detail
            .and_then(|error| error.get("message"))
            .and_then(Value::as_str);
        tracing::warn!(?error_type, ?error_message, "Anthropic streaming error");
        return None;
    }
    tracing::debug!(event_type, "unknown Anthropic SSE event type");
    None
}

fn parse_content_block_delta(perf_ns: u64, object: &Map<String, Value>) -> Option<ParsedResponse> {
    let delta = object.get("delta").and_then(Value::as_object)?;
    let delta_type = delta.get("type").and_then(Value::as_str)?;
    let data = if normalized_eq(delta_type, TEXT_DELTA) {
        delta
            .get("text")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(|text| ResponseData::Text { text: text.into() })
    } else if normalized_eq(delta_type, THINKING_DELTA) {
        delta
            .get("thinking")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(|reasoning| ResponseData::Reasoning {
                content: None,
                reasoning: reasoning.into(),
            })
    } else if normalized_eq(delta_type, INPUT_JSON_DELTA) {
        delta
            .get("partial_json")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(|tool_call_text| ResponseData::ToolCall {
                tool_call_text: tool_call_text.into(),
                content: None,
            })
    } else {
        None
    };
    data.map(|data| ParsedResponse {
        perf_ns,
        data: Some(data),
        usage: None,
        sources: None,
        ..Default::default()
    })
}

fn absorb_event(
    object: &Map<String, Value>,
    text_parts: &mut Vec<String>,
    thinking_by_index: &mut IndexedBlocks,
    tool_uses_by_index: &mut IndexedBlocks,
) {
    let Some(event_type) = object.get("type").and_then(Value::as_str) else {
        return;
    };
    if normalized_eq(event_type, MESSAGE) {
        absorb_message(object, text_parts, thinking_by_index, tool_uses_by_index);
    } else if normalized_eq(event_type, CONTENT_BLOCK_START) {
        absorb_content_block_start(object, thinking_by_index, tool_uses_by_index);
    } else if normalized_eq(event_type, CONTENT_BLOCK_DELTA) {
        absorb_content_block_delta(object, text_parts, thinking_by_index, tool_uses_by_index);
    }
}

fn absorb_message(
    object: &Map<String, Value>,
    text_parts: &mut Vec<String>,
    thinking_by_index: &mut IndexedBlocks,
    tool_uses_by_index: &mut IndexedBlocks,
) {
    let Some(blocks) = object.get("content").and_then(Value::as_array) else {
        return;
    };
    for block in blocks.iter().filter_map(Value::as_object) {
        let Some(block_type) = block.get("type").and_then(Value::as_str) else {
            continue;
        };
        if normalized_eq(block_type, TEXT) {
            if let Some(text) = block.get("text").and_then(Value::as_str) {
                text_parts.push(text.into());
            }
        } else if normalized_eq(block_type, THINKING) {
            let index = BlockIndex::Number(thinking_by_index.len() as i128);
            thinking_by_index.insert(index, without_type(block));
        } else if normalized_eq(block_type, TOOL_USE) {
            let index = BlockIndex::Number(tool_uses_by_index.len() as i128);
            tool_uses_by_index.insert(index, without_type(block));
        }
    }
}

fn absorb_content_block_start(
    object: &Map<String, Value>,
    thinking_by_index: &mut IndexedBlocks,
    tool_uses_by_index: &mut IndexedBlocks,
) {
    let Some(block) = object.get("content_block").and_then(Value::as_object) else {
        return;
    };
    let Some(block_type) = block.get("type").and_then(Value::as_str) else {
        return;
    };
    if normalized_eq(block_type, THINKING) {
        let index = object
            .get("index")
            .and_then(BlockIndex::from_value)
            .unwrap_or(BlockIndex::Number(thinking_by_index.len() as i128));
        let mut accumulator = without_type(block);
        accumulator
            .entry("thinking")
            .or_insert_with(|| Value::String(String::new()));
        accumulator
            .entry("signature")
            .or_insert_with(|| Value::String(String::new()));
        thinking_by_index.insert(index, accumulator);
    } else if normalized_eq(block_type, TOOL_USE) {
        let index = object
            .get("index")
            .and_then(BlockIndex::from_value)
            .unwrap_or(BlockIndex::Number(tool_uses_by_index.len() as i128));
        let mut accumulator = without_type(block);
        accumulator.insert("_input_json".into(), Value::String(String::new()));
        tool_uses_by_index.insert(index, accumulator);
    }
}

fn absorb_content_block_delta(
    object: &Map<String, Value>,
    text_parts: &mut Vec<String>,
    thinking_by_index: &mut IndexedBlocks,
    tool_uses_by_index: &mut IndexedBlocks,
) {
    let Some(delta) = object.get("delta").and_then(Value::as_object) else {
        return;
    };
    let Some(delta_type) = delta.get("type").and_then(Value::as_str) else {
        return;
    };
    if normalized_eq(delta_type, TEXT_DELTA) {
        if let Some(text) = delta.get("text").and_then(Value::as_str) {
            text_parts.push(text.into());
        }
        return;
    }
    let Some(index) = object.get("index").and_then(BlockIndex::from_value) else {
        return;
    };
    if normalized_eq(delta_type, THINKING_DELTA) {
        append_to_indexed(
            thinking_by_index,
            &index,
            "thinking",
            delta.get("thinking").and_then(Value::as_str),
        );
    } else if normalized_eq(delta_type, SIGNATURE_DELTA) {
        append_to_indexed(
            thinking_by_index,
            &index,
            "signature",
            delta.get("signature").and_then(Value::as_str),
        );
    } else if normalized_eq(delta_type, INPUT_JSON_DELTA) {
        append_to_indexed(
            tool_uses_by_index,
            &index,
            "_input_json",
            Some(
                delta
                    .get("partial_json")
                    .and_then(Value::as_str)
                    .unwrap_or(""),
            ),
        );
    }
}

fn append_to_indexed(
    blocks: &mut IndexedBlocks,
    index: &BlockIndex,
    field: &str,
    fragment: Option<&str>,
) {
    let (Some(block), Some(fragment)) = (blocks.get_mut(index), fragment) else {
        return;
    };
    let mut combined = block
        .get(field)
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    combined.push_str(fragment);
    block.insert(field.into(), Value::String(combined));
}

fn finalize_thinking(accumulator: Map<String, Value>) -> Value {
    let mut block = Map::new();
    block.insert("type".into(), Value::String(THINKING.into()));
    block.extend(
        accumulator
            .into_iter()
            .filter(|(_, value)| !value.is_null()),
    );
    Value::Object(block)
}

fn finalize_tool_use(mut accumulator: Map<String, Value>) -> Value {
    if let Some(raw) = accumulator.remove("_input_json") {
        let raw = raw.as_str().unwrap_or("");
        if raw.is_empty() {
            if !accumulator.contains_key("input") {
                accumulator.insert("input".into(), Value::Object(Map::new()));
            }
        } else {
            accumulator.insert(
                "input".into(),
                serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.into())),
            );
        }
    }
    let mut block = Map::new();
    block.insert("type".into(), Value::String(TOOL_USE.into()));
    block.extend(
        accumulator
            .into_iter()
            .filter(|(_, value)| !value.is_null()),
    );
    Value::Object(block)
}

fn without_type(block: &Map<String, Value>) -> Map<String, Value> {
    block
        .iter()
        .filter(|(key, _)| key.as_str() != "type")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn walk_system(payload: &Map<String, Value>, result: &mut ExtractedPayload) {
    let Some(system) = payload.get("system") else {
        return;
    };
    if let Some(system) = system.as_str() {
        if !system.is_empty() {
            result.texts.insert(0, system.into());
            if let Some(messages) = result.messages.as_mut() {
                messages.insert(0, json!({"role":"system","content":system}));
            }
        }
        return;
    }
    let Some(parts) = system.as_array() else {
        return;
    };
    let mut collected = Vec::new();
    for part in parts {
        if let Some(text) = part.as_str().filter(|value| !value.is_empty()) {
            collected.push(text.to_string());
        } else if let Some(part) = part.as_object()
            && part
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|value| normalized_eq(value, TEXT))
            && let Some(text) = part
                .get("text")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
        {
            collected.push(text.to_string());
        }
    }
    if !collected.is_empty()
        && let Some(messages) = result.messages.as_mut()
    {
        messages.insert(0, json!({"role":"system","content":collected.concat()}));
    }
    for text in collected.into_iter().rev() {
        result.texts.insert(0, text);
    }
}

fn walk_tool_schemas(payload: &Map<String, Value>, result: &mut ExtractedPayload) {
    let Some(tools) = payload.get("tools").and_then(Value::as_array) else {
        return;
    };
    for tool in tools.iter().filter_map(Value::as_object) {
        if let Some(schema) = tool.get("input_schema").and_then(Value::as_object)
            && let Ok(serialized) = serde_json::to_string(schema)
        {
            append_tool_text(result, serialized);
        }
    }
}

fn walk_tool_blocks(payload: &Map<String, Value>, result: &mut ExtractedPayload) {
    let Some(messages) = payload.get("messages").and_then(Value::as_array) else {
        return;
    };
    for message in messages.iter().filter_map(Value::as_object) {
        let Some(content) = message.get("content").and_then(Value::as_array) else {
            continue;
        };
        for part in content.iter().filter_map(Value::as_object) {
            let Some(part_type) = part.get("type").and_then(Value::as_str) else {
                continue;
            };
            if normalized_eq(part_type, TOOL_USE) {
                collect_tool_use(part, result);
            } else if normalized_eq(part_type, TOOL_RESULT) {
                collect_tool_result(part, result);
            }
        }
    }
}

fn collect_tool_use(part: &Map<String, Value>, result: &mut ExtractedPayload) {
    if let Some(name) = part
        .get("name")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
    {
        append_tool_text(result, name.into());
    }
    if let Some(input) = part.get("input").and_then(Value::as_object)
        && let Ok(serialized) = serde_json::to_string(input)
    {
        append_tool_text(result, serialized);
    }
}

fn collect_tool_result(part: &Map<String, Value>, result: &mut ExtractedPayload) {
    let Some(content) = part.get("content") else {
        return;
    };
    if let Some(content) = content.as_str() {
        if !content.is_empty() {
            append_tool_text(result, content.into());
        }
        return;
    }
    let Some(blocks) = content.as_array() else {
        return;
    };
    for block in blocks.iter().filter_map(Value::as_object) {
        if block
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|value| normalized_eq(value, TEXT))
            && let Some(text) = block
                .get("text")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
        {
            append_tool_text(result, text.into());
        } else if block.get("type").and_then(Value::as_str) == Some("image") {
            result.image_count += 1;
        }
    }
}

fn non_empty_concat(parts: Vec<String>) -> Option<String> {
    let combined = parts.concat();
    (!combined.is_empty()).then_some(combined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tracing::field::{Field, Visit};

    fn messages_body(turns: &[Turn], host_system: Option<&str>) -> Value {
        let request = PreparedRequest::new(
            "m",
            turns,
            host_system.map(Into::into),
            None,
            crate::model::exchange::credit::CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let plan = MessagesEndpoint
            .format_prepared_payload(&request, &RawEndpointConfig::default())
            .unwrap();
        serde_json::from_slice(&plan.materialize_standalone().unwrap()).unwrap()
    }

    #[test]
    fn authored_messages_override_the_synthesized_array() {
        let turns = [Turn {
            raw_messages: Some(vec![json!({"role":"user","content":"hi"})]),
            extra_body: Some(serde_json::Map::from_iter([(
                "messages".to_owned(),
                json!([{"role":"user","content":"authored"}]),
            )])),
            ..Turn::default()
        }];
        let body = messages_body(&turns, None);
        assert_eq!(
            body["messages"],
            json!([{"role":"user","content":"authored"}])
        );
    }

    /// Anthropic rejects a `system` role inside `messages`: the dialect moves a
    /// source's leading system messages into the top-level `system` field.
    #[test]
    fn leading_system_messages_move_to_the_top_level_system_field() {
        let turns = [Turn {
            raw_messages: Some(vec![
                json!({"role":"system","content":"be brief"}),
                json!({"role":"system","content":[{"type":"text","text":"tools"}]}),
                json!({"role":"user","content":"hi"}),
                json!({"role":"assistant","content":"hello"}),
            ]),
            max_tokens: Some(8),
            ..Turn::default()
        }];
        let body = messages_body(&turns, Some("host"));
        assert_eq!(
            body["system"],
            json!([
                {"type":"text","text":"host"},
                {"type":"text","text":"be brief"},
                {"type":"text","text":"tools"},
            ])
        );
        assert_eq!(
            body["messages"],
            json!([
                {"role":"user","content":"hi"},
                {"role":"assistant","content":"hello"},
            ])
        );
    }

    #[test]
    fn a_prompt_without_a_leading_system_message_is_unchanged() {
        let turns = [Turn {
            raw_messages: Some(vec![json!({"role":"user","content":"hi"})]),
            max_tokens: Some(8),
            ..Turn::default()
        }];
        let body = messages_body(&turns, None);
        assert!(body.get("system").is_none(), "{body}");
        assert_eq!(body["messages"], json!([{"role":"user","content":"hi"}]));
        let body = messages_body(&turns, Some("host"));
        assert_eq!(body["system"], json!("host"));
    }

    #[test]
    fn stream_usage_fold_matches_oracle_earliest_earlier_wins() {
        // The pinned oracle `setdefault`s earlier frames onto the
        // final one in order, so a key absent from the final frame takes the
        // EARLIEST earlier value. The sink-side fold must agree: each frame's
        // own keys win; omitted keys resolve to the earliest earlier frame.
        let endpoint = MessagesEndpoint;
        let mut accumulator = Map::new();
        let frames = [
            json!({"input_tokens": 25, "cache_read_input_tokens": 7, "output_tokens": 1}),
            json!({"input_tokens": 40, "output_tokens": 12}),
            json!({"output_tokens": 15}),
        ];
        let mut folded = Vec::new();
        for frame in &frames {
            folded.push(endpoint.accumulate_stream_usage(&mut accumulator, frame));
        }
        // Every frame's own keys win at that frame.
        assert_eq!(folded[1]["input_tokens"], 40);
        assert_eq!(folded[1]["output_tokens"], 12);
        // The final frame: output_tokens from the final frame; input_tokens
        // and cache_read_input_tokens from the EARLIEST earlier frame —
        // message_start's 25/7, not the intermediate frame's 40. (Compared
        // by key: the folded map's key order is not contractual.)
        let final_usage = folded[2].as_object().unwrap();
        assert_eq!(final_usage.len(), 3);
        assert_eq!(final_usage["output_tokens"], 15);
        assert_eq!(final_usage["input_tokens"], 25);
        assert_eq!(final_usage["cache_read_input_tokens"], 7);
    }

    #[test]
    fn stream_usage_fold_two_frame_and_cumulative_shapes_unchanged() {
        let endpoint = MessagesEndpoint;
        // The documented two-frame shape (message_start + one message_delta)
        // folds identically under either order.
        let mut accumulator = Map::new();
        endpoint.accumulate_stream_usage(
            &mut accumulator,
            &json!({"input_tokens": 25, "output_tokens": 1}),
        );
        let folded =
            endpoint.accumulate_stream_usage(&mut accumulator, &json!({"output_tokens": 15}));
        let usage = folded.as_object().unwrap();
        assert_eq!(usage.len(), 2);
        assert_eq!(usage["output_tokens"], 15);
        assert_eq!(usage["input_tokens"], 25);
        // Cumulative servers repeat keys in the final frame; the final frame
        // wins under both orders.
        let mut accumulator = Map::new();
        endpoint.accumulate_stream_usage(
            &mut accumulator,
            &json!({"input_tokens": 25, "output_tokens": 1}),
        );
        let folded = endpoint.accumulate_stream_usage(
            &mut accumulator,
            &json!({"input_tokens": 25, "output_tokens": 15}),
        );
        let usage = folded.as_object().unwrap();
        assert_eq!(usage.len(), 2);
        assert_eq!(usage["input_tokens"], 25);
        assert_eq!(usage["output_tokens"], 15);
        // Non-object usage updates pass through untouched.
        let mut accumulator = Map::new();
        let folded = endpoint.accumulate_stream_usage(&mut accumulator, &json!(null));
        assert_eq!(folded, json!(null));
    }

    /// Count the `cache_control` breakpoints across a translated payload's
    /// messages and system blocks (the oracle test's `_count_cache_blocks`,
    /// Harbor bfc6c005).
    fn count_cache_blocks(body: &Value) -> usize {
        let messages = body["messages"].as_array().into_iter().flatten();
        let message_blocks = messages.filter_map(|m| m["content"].as_array());
        let system_blocks = body["system"].as_array().into_iter().flatten();
        message_blocks
            .flatten()
            .chain(system_blocks)
            .filter(|block| block.get("cache_control").is_some())
            .count()
    }

    #[test]
    fn agent_payload_cache_breakpoints_tag_newest_blocks_first_and_cap_at_four() {
        // Eight taggable blocks across five conversation messages plus the
        // system block; the budget is exactly four. Spent newest message
        // first and newest block first within a message (the oracle's
        // `test_tags_newest_blocks_first` /
        // `test_total_never_exceeds_four_across_many_messages`), so the
        // three-block assistant message keeps its oldest block untagged.
        let body = MessagesEndpoint.format_agent_payload(json!({"model":"m",
            "messages":[{"role":"system","content":"sys"},
                {"role":"user","content":"u1"},
                {"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"c1","content":"r1"},
                {"role":"assistant","content":"a2","tool_calls":[
                    {"id":"c2","type":"function","function":{"name":"bash","arguments":"{}"}},
                    {"id":"c3","type":"function","function":{"name":"bash","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"c2","content":"r2"},
                {"role":"tool","tool_call_id":"c3","content":"r3"}],
            "max_tokens":64})).unwrap();
        assert_eq!(count_cache_blocks(&body), 4);
        let messages = body["messages"].as_array().unwrap();
        // messages: [user u1], [assistant tool_use], [user tool_result],
        // [assistant text+tool_use+tool_use], [user tool_result+tool_result]
        // (the two trailing tool messages merge into one user message).
        let tagged = |index: usize| -> Vec<bool> {
            messages[index]["content"]
                .as_array()
                .unwrap()
                .iter()
                .map(|block| block.get("cache_control").is_some())
                .collect()
        };
        // The oracle's content-item walk: the newest message's two merged
        // tool-result blocks spend half the budget; the assistant message's
        // text content is tagged (its tool_use blocks are never content
        // items); the next tool result takes the last breakpoint; everything
        // older is out of budget.
        assert_eq!(tagged(0), vec![false]);
        assert_eq!(tagged(1), vec![false]);
        assert_eq!(tagged(2), vec![true]);
        assert_eq!(tagged(3), vec![true, false, false]);
        assert_eq!(tagged(4), vec![true, true]);
        // The budget is exhausted before the system block (the oracle's
        // system message is its messages[0], reached last).
        assert_eq!(body["system"][0].get("cache_control"), None);
    }

    #[test]
    fn agent_payload_cache_breakpoints_reach_system_only_with_spare_budget() {
        let body = MessagesEndpoint
            .format_agent_payload(json!({"model":"m",
            "messages":[{"role":"system","content":"sys"},{"role":"user","content":"hi"}],
            "max_tokens":64}))
            .unwrap();
        assert_eq!(count_cache_blocks(&body), 2);
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert_eq!(
            body["system"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
    }

    #[test]
    fn agent_payload_string_content_becomes_a_tagged_text_block() {
        // The oracle's `test_string_content_is_promoted_to_text_block`: the
        // translated payload always carries list content, and the single
        // text block of the newest message is tagged.
        let body = MessagesEndpoint
            .format_agent_payload(json!({"model":"m",
            "messages":[{"role":"user","content":"hello"}],"max_tokens":64}))
            .unwrap();
        assert_eq!(
            body["messages"][0]["content"],
            json!([{"type":"text","text":"hello","cache_control":{"type":"ephemeral"}}])
        );
    }

    #[test]
    fn agent_messages_use_system_tool_blocks_and_required_cap() {
        let body = MessagesEndpoint.format_agent_payload(json!({"model":"m","stream":true,
            "messages":[{"role":"system","content":"system"},{"role":"user","content":"hi"},
                {"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"c1","content":"ok"}],
            "tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}]})).unwrap();
        assert_eq!(body["max_tokens"], 4096);
        assert_eq!(body["system"][0]["text"], "system");
        assert_eq!(body["messages"][1]["content"][0]["type"], "tool_use");
        assert_eq!(body["messages"][2]["content"][0]["type"], "tool_result");
        assert_eq!(body["tools"][0]["input_schema"], json!({"type":"object"}));
    }

    #[test]
    fn agent_messages_capture_ping_text_tools_and_terminal() {
        use crate::endpoints::openai::ChatToolCallAssembler;
        let cap = std::num::NonZeroU32::new(4096).unwrap();
        let mut capture = ChatToolCallAssembler::for_capture(cap, cap, None, false);
        for frame in [
            json!({"type":"message_start","message":{"usage":{"input_tokens":3}}}),
            json!({"type":"ping"}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hé"}}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"c1","name":"bash","input":{}}}),
            json!({"type":"content_block_stop","index":1}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}),
            json!({"type":"message_stop"}),
        ] {
            capture.push_provider_frame("messages", &frame).unwrap();
        }
        let capture = capture.finish_capture();
        assert!(capture.failure.is_none(), "{capture:?}");
        let message = capture.message.unwrap();
        assert_eq!(message.content.as_deref(), Some("hé"));
        assert_eq!(message.tool_calls[0].function.arguments, "{}");
    }

    #[derive(Default)]
    struct WarningFields(Arc<Mutex<Vec<BTreeMap<String, String>>>>);

    impl tracing::Subscriber for WarningFields {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.level() == &tracing::Level::WARN
        }

        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            struct Fields(BTreeMap<String, String>);

            impl Visit for Fields {
                fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                    self.0.insert(field.name().into(), format!("{value:?}"));
                }
            }

            let mut fields = Fields(BTreeMap::new());
            event.record(&mut fields);
            self.0.lock().unwrap().push(fields.0);
        }

        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    #[test]
    fn streaming_error_logs_only_optional_type_and_message() {
        let warnings = Arc::new(Mutex::new(Vec::new()));
        tracing::subscriber::with_default(WarningFields(Arc::clone(&warnings)), || {
            for error in [
                json!({"type":"error","error":{"type":"overloaded_error","message":"retry","authorization":"secret-key"}}),
                json!({"type":"error","error":{"type":"overloaded_error"}}),
                json!({"type":"error","error":{"message":"retry"}}),
                json!({"type":"error","error":{}}),
                json!({"type":"error"}),
            ] {
                let response = ServerResponse::from_json(1, error);
                assert!(
                    MessagesEndpoint
                        .parse_response(&response)
                        .unwrap()
                        .is_none()
                );
            }
        });

        let events = warnings.lock().unwrap();
        assert_eq!(events.len(), 5);
        assert_eq!(events[0]["error_type"], "Some(\"overloaded_error\")");
        assert_eq!(events[0]["error_message"], "Some(\"retry\")");
        assert_eq!(events[1]["error_type"], "Some(\"overloaded_error\")");
        assert_eq!(events[1]["error_message"], "None");
        assert_eq!(events[2]["error_type"], "None");
        assert_eq!(events[2]["error_message"], "Some(\"retry\")");
        for event in &events[3..] {
            assert_eq!(event["error_type"], "None");
            assert_eq!(event["error_message"], "None");
        }
        for event in events.iter() {
            assert_eq!(event.len(), 3);
            assert!(!format!("{event:?}").contains("secret-key"));
        }
    }

    #[test]
    fn messages_bearer_headers_match_control_plane_and_suppress_api_key() {
        let mut config = EndpointConfig {
            api_key: Some("bearer-canary".into()),
            auth_type: Some(crate::model::exchange::endpoint::EndpointAuthType::Bearer),
            ..EndpointConfig::default()
        };
        config
            .headers
            .insert("X-Api-Key".into(), "must-not-send".into());
        config
            .headers
            .insert("Authorization".into(), "must-not-send".into());
        config
            .headers
            .insert("anthropic-version".into(), "custom-version".into());
        let inference = MessagesEndpoint.format_headers(&config).unwrap();
        let control = crate::endpoints::auth_headers_for_endpoint("messages", &config.into());
        for headers in [inference, control] {
            assert_eq!(
                headers.get("authorization").map(String::as_str),
                Some("Bearer bearer-canary")
            );
            assert!(
                !headers
                    .iter()
                    .any(|(name, _)| name.eq_ignore_ascii_case("x-api-key"))
            );
            assert_eq!(
                headers
                    .iter()
                    .filter(|(name, _)| name.eq_ignore_ascii_case("authorization"))
                    .count(),
                1
            );
            assert_eq!(
                headers.get("anthropic-version").map(String::as_str),
                Some("custom-version")
            );
        }
    }

    #[test]
    fn messages_headers_suppress_x_api_key_when_explicit_auth_is_configured() {
        let config = EndpointConfig {
            api_key: Some("sk-suppressed".to_string()),
            auth_type: Some(crate::model::exchange::endpoint::EndpointAuthType::Sigv4),
            ..EndpointConfig::default()
        };

        let headers = MessagesEndpoint.format_headers(&config).unwrap();

        assert!(
            !headers.contains_key("x-api-key"),
            "an explicit auth mechanism owns credentialing: {headers:?}"
        );
        assert_eq!(
            headers.get("anthropic-version").map(String::as_str),
            Some(ANTHROPIC_VERSION),
            "the dialect version default is not part of credentialing"
        );
    }
}
