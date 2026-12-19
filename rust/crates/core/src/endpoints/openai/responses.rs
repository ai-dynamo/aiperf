// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::endpoints::contract::{
    build_plain_assistant_turn, merge_extra, prepared_effective_model,
};
use crate::model::exchange::endpoint::CurrentTurnBoundary;

/// Per-request text-part state shared by record extraction and live reduction.
#[derive(Debug, Default)]
pub struct ResponsesTextDedup {
    streamed_parts: HashSet<(Option<i64>, Option<i64>)>,
}

impl ResponsesTextDedup {
    /// Observe one wire event, returning whether its terminal text is redundant.
    pub fn suppress_done_text(&mut self, value: &Value) -> bool {
        let part = (
            value.get("output_index").and_then(Value::as_i64),
            value.get("content_index").and_then(Value::as_i64),
        );
        match value.get("type").and_then(Value::as_str) {
            Some("response.output_text.delta")
                if value
                    .get("delta")
                    .or_else(|| value.get("text"))
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.is_empty()) =>
            {
                self.streamed_parts.insert(part);
                false
            }
            Some("response.output_text.done") => self.streamed_parts.contains(&part),
            _ => false,
        }
    }
}

/// OpenAI Responses endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct ResponsesEndpoint;

impl ResponsesEndpoint {
    /// Whether every configured upstream is the native ChatGPT Codex backend.
    pub fn uses_codex_instructions(urls: &[String]) -> bool {
        !urls.is_empty()
            && urls.iter().all(|url| {
                url::Url::parse(url).is_ok_and(|url| {
                    url.scheme() == "https"
                        && url.host_str() == Some("chatgpt.com")
                        && (url.path() == "/backend-api/codex"
                            || url.path().starts_with("/backend-api/codex/"))
                })
            })
    }

    /// Lower canonical agent input using the selected backend's system-message contract.
    pub fn format_agent_payload_for_backend(
        &self,
        body: Value,
        uses_codex_instructions: bool,
    ) -> EndpointResult<Value> {
        let body = self.format_agent_payload(body)?;
        if uses_codex_instructions {
            apply_codex_instructions(body)
        } else {
            Ok(body)
        }
    }

    /// Lower an agent envelope assembled from pre-serialized message wires plus
    /// the pre-serialized override tail.
    ///
    /// Byte-identical to [`Self::format_agent_payload_for_backend`] over the
    /// assembled body `{"messages":[…],<override tail>}`, but the message
    /// history is parsed once into typed messages instead of being materialized
    /// as a `serde_json::Value` and re-emitted.
    pub(crate) fn format_agent_payload_from_wire(
        &self,
        messages: &[bytes::Bytes],
        override_inner: &[u8],
        uses_codex_instructions: bool,
    ) -> EndpointResult<Value> {
        let mut body = crate::endpoints::agent_body::parse_override_tail(override_inner)?;
        let object = body.as_object_mut().ok_or_else(|| {
            EndpointError::InvalidRequest("agent envelope must be an object".into())
        })?;
        let messages = crate::endpoints::agent_body::parse_message_wires(messages)?;
        Self::lower_agent_input(object, messages)?;
        if uses_codex_instructions {
            body = apply_codex_instructions(body)?;
        }
        Ok(body)
    }

    /// Splice this dialect's top-level fields onto the assembled envelope whose
    /// `messages` key is already removed, then lower the canonical
    /// history into the Responses `input` array.
    ///
    /// The insertion order here is the wire order: the value-based and
    /// wire-based entry points share it so both serialize identically.
    fn lower_agent_input(
        object: &mut Map<String, Value>,
        messages: Vec<crate::model::exchange::wire::ChatMessage>,
    ) -> EndpointResult<()> {
        use crate::model::exchange::wire::ChatRole;
        let mut input = Vec::new();
        for message in messages {
            if message.role == ChatRole::Tool {
                let id = message.tool_call_id.ok_or_else(|| {
                    EndpointError::InvalidRequest("tool result requires call identity".into())
                })?;
                input.push(json!({"type":"function_call_output", "call_id":id.as_str(),
                    "output":message.content.unwrap_or_default()}));
                continue;
            }
            if let Some(text) = message.content.filter(|text| !text.is_empty()) {
                let part = if message.role == ChatRole::Assistant {
                    "output_text"
                } else {
                    "input_text"
                };
                input.push(json!({"type":"message", "role":message.role,
                    "content":[{"type":part,"text":text}]}));
            }
            for call in message.tool_calls {
                input.push(json!({"type":"function_call", "call_id":call.id.as_str(),
                    "name":call.function.name, "arguments":call.function.arguments}));
            }
        }
        object.insert("input".into(), Value::Array(input));
        object.insert("stream".into(), Value::Bool(true));
        object.insert("store".into(), Value::Bool(false));
        object.remove("stream_options");
        // An explicit canonical cap is lowered, never silently discarded.
        // A Codex profile may use null sampling and explicit provider extras.
        if let Some(cap) = object
            .remove("max_completion_tokens")
            .or_else(|| object.remove("max_tokens"))
        {
            object.entry("max_output_tokens").or_insert(cap);
        }
        if let Some(Value::Array(tools)) = object.get_mut("tools") {
            for tool in tools {
                let function = tool
                    .get_mut("function")
                    .and_then(Value::as_object_mut)
                    .ok_or_else(|| {
                        EndpointError::InvalidRequest("agent tool requires function".into())
                    })?;
                let mut flat = std::mem::take(function);
                flat.insert("type".into(), Value::String("function".into()));
                *tool = Value::Object(flat);
            }
        }
        Ok(())
    }

    /// Project streamed provider deltas onto canonical bounded capture fields.
    /// Lifecycle and usage remain interpreted by the ordinary endpoint parser.
    pub(crate) fn agent_capture_chunk(
        frame: &Value,
        has_tools: bool,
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
            "response.output_text.delta" | "response.output_text.done" => {
                let text = frame
                    .get(if kind == "response.output_text.done" {
                        "text"
                    } else {
                        "delta"
                    })
                    .or_else(|| frame.get("text"))
                    .and_then(Value::as_str)
                    .ok_or(DispatchFailure::MalformedStream)?;
                delta["content"] = text.into();
            }
            "response.reasoning_text.delta" => {
                let reasoning = frame
                    .get("delta")
                    .and_then(Value::as_str)
                    .ok_or(DispatchFailure::MalformedStream)?;
                delta["reasoning_content"] = reasoning.into();
            }
            "response.output_item.added" => {
                let item = frame.get("item").ok_or(DispatchFailure::MalformedStream)?;
                match item.get("type").and_then(Value::as_str) {
                    Some("function_call") => {}
                    Some("message" | "reasoning") => return Ok(None),
                    _ => return Err(DispatchFailure::MalformedStream),
                }
                let index = frame
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .ok_or(DispatchFailure::MalformedStream)?;
                let id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .ok_or(DispatchFailure::MalformedStream)?;
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or(DispatchFailure::MalformedStream)?;
                delta["tool_calls"] = json!([{"index":index,"id":id,"type":"function",
                    "function":{"name":name,"arguments":""}}]);
            }
            "response.function_call_arguments.delta" => {
                let index = frame
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .ok_or(DispatchFailure::MalformedStream)?;
                let arguments = frame
                    .get("delta")
                    .and_then(Value::as_str)
                    .ok_or(DispatchFailure::MalformedStream)?;
                delta["tool_calls"] = json!([{"index":index,"function":{"arguments":arguments}}]);
            }
            "response.completed" => {
                if frame
                    .get("response")
                    .and_then(|response| response.get("status"))
                    .and_then(Value::as_str)
                    != Some("completed")
                {
                    return Err(DispatchFailure::MalformedStream);
                }
                finish = if has_tools { "tool_calls" } else { "stop" }.into();
            }
            "response.failed" | "response.incomplete" | "error" => {
                return Err(DispatchFailure::MalformedStream);
            }
            "response.created"
            | "response.in_progress"
            | "response.content_part.added"
            | "response.content_part.done"
            | "response.output_item.done"
            | "response.function_call_arguments.done"
            | "response.reasoning_text.done"
            | "response.reasoning_summary_part.added"
            | "response.reasoning_summary_text.delta"
            | "response.reasoning_summary_text.done"
            | "response.reasoning_summary_part.done" => return Ok(None),
            _ => return Err(DispatchFailure::MalformedStream),
        }
        serde_json::from_value(json!({"object":"chat.completion.chunk","choices":[{
            "index":0,"delta":delta,"finish_reason":finish}]}))
        .map(Some)
        .map_err(|_| DispatchFailure::MalformedStream)
    }
}

/// Fold canonical `system` input items into the Codex backend's `instructions`
/// field, rejecting a collision with an authored `instructions`.
fn apply_codex_instructions(mut body: Value) -> EndpointResult<Value> {
    let object = body
        .as_object_mut()
        .ok_or_else(|| EndpointError::InvalidRequest("agent envelope must be an object".into()))?;
    let input = object
        .get_mut("input")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| EndpointError::InvalidRequest("agent input must be an array".into()))?;
    let mut system = Vec::new();
    input.retain(|item| {
        if item.get("role").and_then(Value::as_str) != Some("system") {
            return true;
        }
        if let Some(parts) = item.get("content").and_then(Value::as_array) {
            system.extend(
                parts
                    .iter()
                    .filter_map(|part| part.get("text").and_then(Value::as_str))
                    .map(str::to_owned),
            );
        }
        false
    });
    if !system.is_empty() {
        if object.contains_key("instructions") {
            return Err(EndpointError::InvalidRequest(
                "Codex instructions collide with canonical system messages".into(),
            ));
        }
        object.insert("instructions".into(), Value::String(system.join("\n\n")));
    }
    Ok(body)
}

static RESPONSES_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "responses",
        aliases: &[],
        description: "OpenAI Responses API",
        endpoint_path: Some("/v1/responses"),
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
        ],
        output_modalities: &[crate::endpoints::Modality::Tokens],
        metrics_title: "LLM Metrics",
        service_kind: "llm",
        consumes_system_message: true,
        supports_cache_bust: true,
        test_only: false,
    };

impl Endpoint for ResponsesEndpoint {
    fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan> {
        format_legacy_payload(self, request_info)
    }

    fn readiness_policy(
        &self,
        config: &EndpointConfig,
        model: &str,
    ) -> EndpointResult<ReadinessPolicy> {
        chat_fallback_readiness_policy(
            config,
            model,
            self.format_headers(config)?,
            self.descriptor().id,
        )
    }

    fn format_agent_payload(&self, mut body: Value) -> EndpointResult<Value> {
        let object = body.as_object_mut().ok_or_else(|| {
            EndpointError::InvalidRequest("agent envelope must be an object".into())
        })?;
        let messages: Vec<crate::model::exchange::wire::ChatMessage> =
            serde_json::from_value(object.remove("messages").ok_or_else(|| {
                EndpointError::InvalidRequest("agent envelope requires messages".into())
            })?)?;
        Self::lower_agent_input(object, messages)?;
        Ok(body)
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        let Some(obj) = response.json.as_ref().and_then(Value::as_object) else {
            return Ok(None);
        };
        if obj.contains_key("type") {
            return Ok(parse_responses_streaming_event(obj, response.perf_ns));
        }
        if obj.get("object").and_then(Value::as_str) == Some("response") {
            let data = extract_responses_full_content(obj);
            let usage = non_empty_field(obj, "usage");
            return Ok(
                (data.is_some() || usage.is_some()).then_some(ParsedResponse {
                    perf_ns: response.perf_ns,
                    data,
                    usage,
                    sources: None,
                    ..Default::default()
                }),
            );
        }
        Ok(None)
    }

    /// Parse every response, de-duplicating the streamed output text.
    ///
    /// A streaming Responses turn carries the assistant text twice: once as
    /// the chain of `response.output_text.delta` events and again, in full,
    /// as the terminal `response.output_text.done` event. Tokenizing both
    /// doubles client-side output tokens (OSL / output-token-throughput
    /// ~2x). Once a delta has carried text for an output/content part, that
    /// part's terminal `done` is treated as a structural envelope. Tracking
    /// is keyed per `(output_index, content_index)` so a done-only part (a
    /// server that emits only the `done` event for that item, or deltas
    /// dropped under load) is NOT suppressed by a sibling part that did
    /// stream — it stays the sole text carrier and is still counted exactly
    /// once. The same holds for the non-streaming convenience field, which
    /// emits no deltas at all.
    ///
    /// The single forward pass is correct because a part's `done` event
    /// always trails its deltas in SSE arrival order, which
    /// `record.responses` preserves. `parse_response` itself is left
    /// emitting the `done` text: per-event callers (first-token detection,
    /// request latency) treat it as a plain data-bearing event and neither
    /// sums tokens, so they see no behavioral change.
    fn extract_response_data(&self, record: &RequestRecord) -> EndpointResult<Vec<ParsedResponse>> {
        let mut parsed = Vec::new();
        let mut text_parts = ResponsesTextDedup::default();
        for response in &record.responses {
            let Some(value) = response.json.as_ref().filter(|value| value.is_object()) else {
                continue;
            };
            if text_parts.suppress_done_text(value) {
                // This part's deltas already carried the text: drop the
                // duplicate text but preserve the done timestamp. The empty
                // frame adds no output tokens, but it still joins the token
                // trace as a zero-token emission, so TTST, inter-chunk
                // latency, and last-content request latency all observe its
                // arrival.
                parsed.push(ParsedResponse {
                    perf_ns: response.perf_ns,
                    data: Some(ResponseData::Text {
                        text: String::new(),
                    }),
                    usage: None,
                    sources: None,
                    ..Default::default()
                });
                continue;
            }
            if let Some(result) = self.parse_response(response)? {
                parsed.push(result);
            }
        }
        Ok(parsed)
    }

    fn extract_response_data_with_config(
        &self,
        record: &RequestRecord,
        _config: &EndpointConfig,
    ) -> EndpointResult<Vec<ParsedResponse>> {
        self.extract_response_data(record)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        let mut result = extract_inputs(body, &PartTypes::responses());
        let Some(obj) = body.as_object() else {
            return result;
        };
        match obj.get("instructions") {
            Some(Value::String(text)) => {
                // Oracle parity deliberately retains empty strings for text and system-message accounting.
                result.texts.insert(0, text.clone());
                if let Some(messages) = &mut result.messages {
                    messages.insert(0, json!({"role":"system","content":text}));
                }
            }
            Some(Value::Array(parts)) => {
                let mut collected = Vec::new();
                for part in parts {
                    if let Some(text) = part
                        .as_object()
                        .and_then(|obj| obj.get("text"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        collected.push(text.to_string());
                    } else if let Some(text) = part.as_str().filter(|s| !s.is_empty()) {
                        collected.push(text.to_string());
                    }
                }
                for text in collected.iter().rev() {
                    result.texts.insert(0, text.clone());
                }
                if let Some(messages) = &mut result.messages
                    && !collected.is_empty()
                {
                    messages.insert(0, json!({"role":"system","content":collected.concat()}));
                }
            }
            _ => {}
        }
        result
    }

    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        let mut items_by_key = Map::new();
        let mut done_items = Vec::new();
        for response in &record.responses {
            let Some(obj) = response.json.as_ref().and_then(Value::as_object) else {
                continue;
            };
            if is_responses_failure_event(obj) {
                return build_plain_assistant_turn(self, record);
            }
            collect_response_items(obj, &mut items_by_key, &mut done_items);
        }
        for item in done_items {
            merge_response_item_owned(&mut items_by_key, item);
        }
        if items_by_key.is_empty() {
            return build_plain_assistant_turn(self, record);
        }
        Ok(Some(Turn {
            role: Some("assistant".into()),
            raw_messages: Some(items_by_key.into_values().collect()),
            ..Turn::default()
        }))
    }

    fn part_types(&self) -> PartTypes {
        PartTypes::responses()
    }

    fn captures_assistant_turn(&self) -> bool {
        true
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &RESPONSES_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for ResponsesEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &RESPONSES_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "ResponsesEndpoint",
    },
    descriptor: &RESPONSES_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::Responses),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            ResponsesEndpoint,
            crate::endpoints::EndpointType::Responses
        )
    ),
});

impl PreparedEndpointBehavior for ResponsesEndpoint {
    fn output_token_field(&self, _config: &RawEndpointConfig) -> Option<&'static str> {
        Some("max_output_tokens")
    }

    fn message_program_policy(&self) -> Option<crate::endpoints::registry::MessageProgramPolicy> {
        Some(crate::endpoints::registry::MessageProgramPolicy::Responses)
    }

    fn websocket_capabilities(&self) -> Option<WebSocketCapabilities> {
        Some(WebSocketCapabilities {
            dialect: WebSocketDialect::Responses,
            connection_model: WebSocketConnectionModel::TurnSerialized,
            application_opcode: PreparedWsOpcode::Text,
            has_affinity_state: true,
            supports_full_history_replay: true,
            supports_http_sse_fallback: true,
            supports_round_trip_metrics: true,
            correlation: WebSocketCorrelation::Marker,
        })
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        endpoint: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        let turns =
            require_prepared_turns(request, "Responses endpoint requires at least one turn")?;
        let (input_wires, current_turn_boundary) = format_responses_input_wires(request, turns)?;
        let envelope = self
            .format_program_envelope(request, endpoint)?
            .ok_or_else(|| {
                EndpointError::InvalidRequest("Responses message envelope is unavailable".into())
            })?;
        let mut plan = build_reserved_plan(
            envelope,
            "input",
            input_wires,
            turns.last().and_then(|turn| turn.max_tokens),
        )?;
        let authored_input = endpoint
            .extra
            .as_ref()
            .is_some_and(|extra| extra.contains_key("input"))
            || turns
                .last()
                .and_then(|turn| turn.extra_body.as_ref())
                .is_some_and(|extra| extra.contains_key("input"));
        if authored_input {
            plan.set_current_turn_boundary(CurrentTurnBoundary {
                verbatim_input: true,
                ..CurrentTurnBoundary::default()
            });
        } else if let Some(boundary) = current_turn_boundary {
            plan.set_current_turn_boundary(boundary);
        }
        Ok(plan)
    }

    fn format_program_wires(
        &self,
        request: &PreparedRequest<'_>,
        _endpoint: &RawEndpointConfig,
    ) -> EndpointResult<Option<crate::endpoints::registry::ProgramWires>> {
        let turns =
            require_prepared_turns(request, "Responses endpoint requires at least one turn")?;
        let (wires, items, current_turn_boundary) =
            format_responses_input_wires_with_items(request, turns)?;
        Ok(Some(crate::endpoints::registry::ProgramWires {
            wires,
            items,
            current_turn_boundary,
        }))
    }

    fn format_program_envelope(
        &self,
        request: &PreparedRequest<'_>,
        endpoint: &RawEndpointConfig,
    ) -> EndpointResult<Option<BodyPlan>> {
        let (turns, last) =
            require_prepared_last_turn(request, "Responses endpoint requires at least one turn")?;
        let mut payload = Map::new();
        // Reserved slot: the value is discarded, the key fixes the field's
        // insertion position, and `fill_reserved` supplies the real wires.
        payload.insert("input".into(), Value::Null);
        payload.insert(
            "model".into(),
            Value::String(prepared_effective_model(request, last)),
        );
        payload.insert("stream".into(), Value::Bool(endpoint.streaming));
        // `instructions` is the dialect's system field only when no authored
        // leading `system` input item collides with it; otherwise the prompt
        // merges into that item (see `format_responses_input_wires`).
        if let Some(system) = request.system_message().filter(|value| !value.is_empty())
            && responses_system_carrier(request, turns)
                == Some(ResponsesSystemCarrier::Instructions)
        {
            payload.insert("instructions".into(), Value::String(system.to_string()));
        }
        if let Some(max_tokens) = last.max_tokens {
            payload.insert("max_output_tokens".into(), json!(max_tokens));
        }
        if let Some(tools) = latest_turn_attr(turns, |turn| turn.raw_tools.as_ref()) {
            payload.insert("tools".into(), Value::Array(tools.clone()));
        }
        if let Some(generate) = last.generate {
            payload.insert("generate".into(), Value::Bool(generate));
        }
        merge_extra(&mut payload, endpoint.extra.as_ref());
        merge_extra(&mut payload, last.extra_body.as_ref());
        if endpoint.streaming && endpoint.use_server_token_count {
            ensure_include_usage(&mut payload);
        }
        build_program_envelope(payload, "input", "max_output_tokens", last, endpoint)
    }

    fn prepare_ws_operation(
        &self,
        _request: &PreparedRequest<'_>,
        _endpoint: &RawEndpointConfig,
        body: &BodyPlan,
        store: &dyn SegmentStore,
        overrides: &Overrides,
    ) -> EndpointResult<PreparedWsOperation> {
        if body.has_field("type") || overrides.fields().contains_key("type") {
            return Err(EndpointError::InvalidRequest(
                "Responses `type` is a reserved WebSocket event field".to_owned(),
            ));
        }
        let mut fallback_plan = body.clone();
        fallback_plan.merge_overrides(overrides);
        fallback_plan.set_literal("stream", Value::Bool(true));
        if fallback_plan.literal_field("stream") != Some(&Value::Bool(true)) {
            return Err(EndpointError::InvalidRequest(
                "Responses WebSocket fallback requires a named-field request body".to_owned(),
            ));
        }
        // Read the boundary before `body` is shadowed by the materialized bytes.
        let current_turn_boundary = body.current_turn_boundary().cloned();
        let fallback_body =
            JsonBodyMaterializer::materialize(&fallback_plan, store, &Overrides::new())
                .map_err(|error| EndpointError::Serialization(error.to_string()))?;
        let body = JsonBodyMaterializer::materialize(body, store, overrides)
            .map_err(|error| EndpointError::Serialization(error.to_string()))?;
        let fields = body
            .strip_prefix(b"{")
            .and_then(|body| body.strip_suffix(b"}"))
            .ok_or_else(|| {
                EndpointError::Serialization(
                    "Responses WebSocket request body must be a JSON object".to_owned(),
                )
            })?;
        let mut event = Vec::with_capacity(fields.len() + 27);
        event.extend_from_slice(b"{\"type\":\"response.create\"");
        if !fields.is_empty() {
            event.push(b',');
            event.extend_from_slice(fields);
        }
        event.push(b'}');
        let mut operation = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from(event),
                PreparedWsMessageRole::MeasuredInput,
            )],
            Some(fallback_body),
        )
        .with_input_projection(body);
        if let Some(boundary) = current_turn_boundary {
            operation = operation.with_current_turn_boundary(boundary);
        }
        Ok(operation)
    }

    fn renders_all_turns(&self) -> bool {
        true
    }

    fn splices_lowered_wires(&self) -> bool {
        true
    }

    fn filters_replay_unsafe_output_items(&self) -> bool {
        // This dialect's renderer drops replay-unsafe output items
        // (reasoning/provider-tool calls) — see is_replay_unsafe_output_item.
        true
    }
}

#[cfg(test)]
mod agent_tests {
    use super::*;
    use crate::endpoints::openai::ChatToolCallAssembler;
    use std::num::NonZeroU32;

    #[test]
    fn codex_system_instructions_are_backend_scoped() {
        let envelope = json!({"model":"m", "messages":[{"role":"system","content":"policy"},{"role":"user","content":"task"}]});
        let platform = ResponsesEndpoint
            .format_agent_payload_for_backend(envelope.clone(), false)
            .unwrap();
        assert_eq!(platform["input"][0]["role"], "system");
        assert!(platform.get("instructions").is_none());
        let codex = ResponsesEndpoint
            .format_agent_payload_for_backend(envelope, true)
            .unwrap();
        assert_eq!(codex["instructions"], "policy");
        assert_eq!(codex["input"].as_array().unwrap().len(), 1);
        assert_eq!(codex["input"][0]["role"], "user");
        assert!(ResponsesEndpoint::uses_codex_instructions(&[
            "https://chatgpt.com/backend-api/codex".into()
        ]));
        for url in [
            "https://api.openai.com/v1",
            "https://chatgpt.com.evil/backend-api/codex",
            "https://chatgpt.com/backend-api/codex-other",
            "http://chatgpt.com/backend-api/codex",
        ] {
            assert!(!ResponsesEndpoint::uses_codex_instructions(&[url.into()]));
        }
    }

    #[test]
    fn canonical_agent_history_lowers_to_list_input_and_flat_tools() {
        let body = ResponsesEndpoint.format_agent_payload(json!({
            "model":"m", "stream":true, "max_completion_tokens":128, "temperature":0.7,
            "messages":[{"role":"user","content":"héllo"},
                {"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"c1","content":"ok"}],
            "tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}]
        })).unwrap();
        assert_eq!(
            body["input"][0]["content"][0],
            json!({"type":"input_text","text":"héllo"})
        );
        assert_eq!(body["input"][1]["type"], "function_call");
        assert_eq!(body["input"][2]["type"], "function_call_output");
        assert_eq!(body["tools"][0]["name"], "bash");
        assert_eq!(body["store"], false);
        assert!(body.get("messages").is_none());
        assert!(body.get("max_completion_tokens").is_none());
        assert_eq!(body["max_output_tokens"], 128);
        assert_eq!(body["temperature"], json!(0.7));
    }

    #[test]
    fn provider_capture_rejects_errors_truncation_and_unknown_shapes() {
        let cap = NonZeroU32::new(4096).unwrap();
        for (dialect, frame) in [
            (
                "responses",
                json!({"type":"response.failed","response":{"error":{"type":"server_error"}}}),
            ),
            (
                "responses",
                json!({"type":"response.output_text.delta","delta":4}),
            ),
            (
                "responses",
                json!({"type":"response.reasoning_text.delta","delta":4}),
            ),
            ("responses", json!({"type":"response.reasoning_text.delta"})),
            (
                "messages",
                json!({"type":"error","error":{"type":"overloaded_error"}}),
            ),
            (
                "messages",
                json!({"type":"content_block_delta","index":0,"delta":{"type":"unknown"}}),
            ),
        ] {
            let mut assembler = ChatToolCallAssembler::for_capture(cap, cap, None, false);
            assert!(assembler.push_provider_frame(dialect, &frame).is_err());
            assert!(assembler.finish_capture().failure.is_some());
        }
        for (dialect, delta) in [
            (
                "responses",
                json!({"type":"response.output_text.delta","delta":"text"}),
            ),
            (
                "messages",
                json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"text"}}),
            ),
        ] {
            let mut assembler = ChatToolCallAssembler::for_capture(cap, cap, None, false);
            assembler.push_provider_frame(dialect, &delta).unwrap();
            assert!(
                assembler.finish_capture().failure.is_some(),
                "EOF without provider terminal must fail"
            );
        }
    }

    #[test]
    fn responses_capture_retains_reasoning_deltas_without_done_duplicates() {
        let cap = NonZeroU32::new(4096).unwrap();
        let mut assembler = ChatToolCallAssembler::for_capture(cap, cap, None, true);
        for frame in [
            json!({"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning"}}),
            json!({"type":"response.content_part.added","output_index":0,"content_index":0,"part":{"type":"reasoning_text","text":""}}),
            json!({"type":"response.reasoning_text.delta","output_index":0,"content_index":0,"delta":"think"}),
            json!({"type":"response.reasoning_text.delta","output_index":0,"content_index":0,"delta":"ing"}),
            json!({"type":"response.reasoning_text.done","output_index":0,"content_index":0,"text":"thinking"}),
            json!({"type":"response.content_part.done","output_index":0,"content_index":0,"part":{"type":"reasoning_text","text":"thinking"}}),
            json!({"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning"}}),
            json!({"type":"response.output_text.delta","output_index":1,"content_index":0,"delta":"answer"}),
            json!({"type":"response.completed","response":{"status":"completed"}}),
        ] {
            assembler.push_provider_frame("responses", &frame).unwrap();
        }
        let capture = assembler.finish_capture();
        assert!(capture.failure.is_none(), "{capture:?}");
        assert!(capture.canonical_output_observed);
        let message = capture.message.unwrap();
        assert_eq!(message.content.as_deref(), Some("answer"));
        assert_eq!(message.reasoning.as_deref(), Some("thinking"));
    }

    #[test]
    fn responses_capture_preserves_done_only_parts_and_deduplicates_per_part() {
        let cap = NonZeroU32::new(4096).unwrap();
        let mut assembler = ChatToolCallAssembler::for_capture(cap, cap, None, false);
        for frame in [
            json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"streamed"}),
            json!({"type":"response.output_text.done","output_index":0,"content_index":0,"text":"streamed"}),
            json!({"type":"response.output_text.done","output_index":0,"content_index":1,"text":" done-only"}),
            json!({"type":"response.output_text.done","output_index":0,"content_index":1,"text":" done-only"}),
            json!({"type":"response.completed","response":{"status":"completed"}}),
        ] {
            assembler.push_provider_frame("responses", &frame).unwrap();
        }
        let capture = assembler.finish_capture();
        assert!(capture.failure.is_none(), "{capture:?}");
        assert_eq!(
            capture.message.unwrap().content.as_deref(),
            Some("streamed done-only")
        );
    }

    #[test]
    fn responses_capture_accepts_done_only_text() {
        let cap = NonZeroU32::new(4096).unwrap();
        let mut assembler = ChatToolCallAssembler::for_capture(cap, cap, None, false);
        for frame in [
            json!({"type":"response.output_text.done","text":"hé"}),
            json!({"type":"response.completed","response":{"status":"completed"}}),
        ] {
            assembler.push_provider_frame("responses", &frame).unwrap();
        }
        let capture = assembler.finish_capture();
        assert!(capture.failure.is_none(), "{capture:?}");
        assert_eq!(capture.message.unwrap().content.as_deref(), Some("hé"));
    }

    #[test]
    fn responses_capture_reuses_bounded_tool_assembler_without_done_duplicates() {
        let cap = NonZeroU32::new(4096).unwrap();
        let mut assembler = ChatToolCallAssembler::for_capture(cap, cap, None, false);
        for frame in [
            json!({"type":"response.output_text.delta","delta":"hé"}),
            json!({"type":"response.output_text.done","text":"hé"}),
            json!({"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","call_id":"c1","name":"bash"}}),
            json!({"type":"response.function_call_arguments.delta","output_index":1,"delta":"{}"}),
            json!({"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":3,"output_tokens":2}}}),
        ] {
            assembler.push_provider_frame("responses", &frame).unwrap();
        }
        let capture = assembler.finish_capture();
        assert!(capture.failure.is_none(), "{capture:?}");
        let message = capture.message.unwrap();
        assert_eq!(message.content.as_deref(), Some("hé"));
        assert_eq!(message.tool_calls[0].function.arguments, "{}");
    }
}

#[cfg(test)]
mod streaming_usage_tests {
    use super::*;
    use crate::model::exchange::endpoint_models::RequestRecord;

    fn server_response(event: Value) -> ServerResponse {
        ServerResponse {
            perf_ns: 37,
            json: Some(event),
            raw: None,
        }
    }

    #[test]
    fn server_token_count_negotiates_usage_for_streaming_responses() {
        let turns = [Turn {
            role: Some("user".into()),
            texts: vec![Media::new(vec!["hello".to_owned()])],
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "gpt-test",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let endpoint = RawEndpointConfig {
            streaming: true,
            use_server_token_count: true,
            ..RawEndpointConfig::default()
        };
        let body = ResponsesEndpoint
            .format_prepared_payload(&request, &endpoint)
            .unwrap()
            .materialize_standalone()
            .unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["stream_options"]["include_usage"], true);
    }

    #[test]
    fn authored_identity_keeps_current_image_and_restores_the_system_prompt() {
        let current = json!({"role":"user","content":[
            {"type":"input_text","text":"NEW"},
            {"type":"input_image","image_url":"https://example.com/new.png"}
        ]});
        for authored in [json!("resp-turn"), Value::Null] {
            let turns = [
                Turn {
                    raw_messages: Some(vec![
                        json!({"role":"system","content":"DATASET POLICY"}),
                        json!({"role":"user","content":[{"type":"input_image","image_url":"https://example.com/old.png"}]}),
                    ]),
                    ..Turn::default()
                },
                Turn {
                    raw_messages: Some(vec![current.clone()]),
                    extra_body: Some(Map::from_iter([(
                        "previous_response_id".into(),
                        authored.clone(),
                    )])),
                    ..Turn::default()
                },
            ];
            let request = PreparedRequest::new(
                "m",
                &turns,
                Some("PREFIX".into()),
                Some("CONTEXT"),
                CreditPhase::Profiling,
                None,
                None,
                None,
            );
            let endpoint = RawEndpointConfig {
                extra: Some(Map::from_iter([(
                    "previous_response_id".into(),
                    json!("resp-endpoint"),
                )])),
                ..RawEndpointConfig::default()
            };
            let plan = ResponsesEndpoint
                .format_prepared_payload(&request, &endpoint)
                .unwrap();
            assert_eq!(
                plan.current_turn_boundary()
                    .unwrap()
                    .historical_system_prompt
                    .as_deref(),
                Some(b"PREFIX".as_slice())
            );
            let body = plan.materialize_standalone().unwrap();
            let payload: Value = serde_json::from_slice(&body).unwrap();
            for live_head in [Some("resp-live"), None] {
                let authored_id =
                    crate::transport_http_wire::responses::authored_previous_response_id(&body);
                let previous_response_id = live_head.or(authored_id.as_deref());
                let Some(previous_response_id) = previous_response_id else {
                    // Headless null sends the full selected history without
                    // entering the continuation rewriter.
                    assert!(authored.is_null());
                    assert_eq!(payload["previous_response_id"], Value::Null);
                    assert_eq!(payload["input"].as_array().unwrap().len(), 4);
                    continue;
                };
                let continued = crate::transport_http_wire::responses::with_previous_response_id(
                    &body,
                    previous_response_id,
                    live_head.is_some(),
                    plan.current_turn_boundary(),
                )
                .unwrap();
                let value: Value = serde_json::from_slice(&continued.body).unwrap();
                assert_eq!(value["previous_response_id"], previous_response_id);
                assert_eq!(value["input"], json!([current.clone()]));
                if live_head.is_some() {
                    assert_eq!(previous_response_id, "resp-live");
                    assert!(value.get("instructions").is_none());
                } else {
                    assert_eq!(previous_response_id, "resp-turn");
                    assert_eq!(value["instructions"], "PREFIX");
                }
            }
        }
    }

    #[test]
    fn usage_negotiation_does_not_mutate_shared_stream_options() {
        let turns = [Turn {
            texts: vec![Media::new(vec!["hello".into()])],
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
        for options in [json!({"custom":true}), json!({"include_usage":false})] {
            let endpoint = RawEndpointConfig {
                streaming: true,
                use_server_token_count: true,
                extra: Some(Map::from_iter([("stream_options".into(), options.clone())])),
                ..RawEndpointConfig::default()
            };
            for _ in 0..2 {
                let body = ResponsesEndpoint
                    .format_prepared_payload(&request, &endpoint)
                    .unwrap()
                    .materialize_standalone()
                    .unwrap();
                let value: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(
                    value["stream_options"]["include_usage"],
                    options.get("include_usage").cloned().unwrap_or(json!(true))
                );
                assert_eq!(endpoint.extra.as_ref().unwrap()["stream_options"], options);
            }
        }
    }

    #[test]
    fn parse_response_reads_usage_from_an_incomplete_terminal() {
        let usage = json!({"input_tokens": 10, "output_tokens": 16});
        let parsed = ResponsesEndpoint
            .parse_response(&server_response(json!({
                "type": "response.incomplete",
                "response": {
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "usage": usage.clone(),
                },
            })))
            .unwrap()
            .expect("incomplete terminal usage is parsed");

        assert_eq!(parsed.perf_ns, 37);
        assert_eq!(parsed.usage, Some(usage));
        assert!(parsed.data.is_none());
    }

    #[test]
    fn incomplete_terminal_absent_or_empty_usage_stays_absent() {
        for event in [
            json!({"type":"response.incomplete","response":{"status":"incomplete"}}),
            json!({"type":"response.incomplete","response":{"status":"incomplete","usage":null}}),
            json!({"type":"response.incomplete","response":{"status":"incomplete","usage":{}}}),
        ] {
            assert!(
                ResponsesEndpoint
                    .parse_response(&server_response(event))
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn failed_response_retains_only_plain_assistant_text() {
        let events = [
            json!({"type":"response.output_text.delta","delta":"partial "}),
            json!({"type":"response.output_text.delta","delta":"answer"}),
            json!({
                "type":"response.output_item.done",
                "output_index":1,
                "item":{
                    "type":"function_call",
                    "id":"call_1",
                    "call_id":"call_1",
                    "name":"shell",
                    "arguments":"{}",
                },
            }),
            json!({"type":"response.failed","response":{"error":{"type":"server_error"}}}),
        ];
        let record = RequestRecord {
            responses: events
                .into_iter()
                .enumerate()
                .map(|(index, event)| ServerResponse::from_json(index as u64 + 1, event))
                .collect(),
        };

        let turn = ResponsesEndpoint
            .build_assistant_turn(&record)
            .unwrap()
            .expect("a failed response retains its produced text");
        // The failure fallback is the endpoint's plain text-only turn
        // (`build_plain_assistant_turn`), not the structured output-item
        // union: the partial `function_call` item is dropped and only the
        // produced text survives into later context.
        assert_eq!(turn.role.as_deref(), Some("assistant"));
        assert_eq!(
            turn.texts
                .iter()
                .flat_map(|media| media.contents.iter())
                .cloned()
                .collect::<Vec<_>>(),
            vec!["partial answer".to_string()]
        );
        assert!(turn.raw_messages.is_none());
        assert!(turn.raw_token_ids.is_none());
    }

    #[test]
    fn truncated_record_preserves_dedup_timestamps_and_last_usage() {
        let events = [
            json!({"type":"response.created","response":{}}),
            json!({"type":"response.output_text.delta","delta":"partial "}),
            json!({"type":"response.output_text.delta","delta":"answer"}),
            json!({"type":"response.output_text.done","text":"partial answer"}),
            json!({
                "type":"response.incomplete",
                "response":{
                    "status":"incomplete",
                    "incomplete_details":{"reason":"max_output_tokens"},
                    "usage":{"input_tokens":5,"output_tokens":8},
                },
            }),
        ];
        let record = RequestRecord {
            responses: events
                .into_iter()
                .enumerate()
                .map(|(index, event)| ServerResponse::from_json(index as u64 + 1, event))
                .collect(),
        };

        let parsed = ResponsesEndpoint.extract_response_data(&record).unwrap();
        let text = parsed
            .iter()
            .filter_map(|response| match &response.data {
                Some(ResponseData::Text { text }) => Some((response.perf_ns, text.as_str())),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(text, [(2, "partial "), (3, "answer"), (4, "")]);

        let terminal = parsed.last().expect("terminal usage is retained");
        assert_eq!(terminal.perf_ns, 5);
        assert_eq!(
            terminal.usage,
            Some(json!({"input_tokens":5,"output_tokens":8}))
        );
    }
}
