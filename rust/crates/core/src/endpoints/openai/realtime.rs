// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// OpenAI Realtime WebSocket endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct RealtimeEndpoint;

static REALTIME_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "realtime",
        aliases: &[],
        description: "OpenAI Realtime WebSocket API",
        endpoint_path: Some("/v1/realtime"),
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: true,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: true,
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Audio,
        ],
        output_modalities: &[
            crate::endpoints::Modality::Tokens,
            crate::endpoints::Modality::Audio,
        ],
        metrics_title: "LLM Metrics",
        service_kind: "llm",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl Endpoint for RealtimeEndpoint {
    fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan> {
        ResponsesEndpoint.format_payload(request_info)
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        let Some(object) = response.json.as_ref().and_then(Value::as_object) else {
            return Ok(None);
        };
        let data = match object.get("type").and_then(Value::as_str) {
            Some("response.output_text.delta") => object
                .get("delta")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .map(|text| ResponseData::Text {
                    text: text.to_owned(),
                }),
            Some("response.output_audio.delta") => {
                let encoded = object
                    .get("delta")
                    .or_else(|| object.get("audio"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        EndpointError::InvalidResponse(
                            "Realtime audio delta has no base64 payload".to_owned(),
                        )
                    })?;
                let audio_bytes = STANDARD.decode(encoded).map_err(|error| {
                    EndpointError::InvalidResponse(format!(
                        "Realtime audio delta is not valid base64: {error}"
                    ))
                })?;
                let duration_ms = u64::try_from(audio_bytes.len()).ok().map(|bytes| {
                    // Realtime's default PCM output is mono signed 16-bit at 24 kHz.
                    bytes as f64 * 1000.0 / (2.0 * 24_000.0)
                });
                Some(ResponseData::Audio(AudioResponseData {
                    audio_bytes,
                    sample_rate_hz: 24_000,
                    encoding: "pcm16".to_owned(),
                    duration_ms,
                }))
            }
            _ => None,
        };
        Ok(data.map(|data| ParsedResponse {
            perf_ns: response.perf_ns,
            data: Some(data),
            usage: None,
            sources: None,
            ..Default::default()
        }))
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        ResponsesEndpoint.extract_payload_inputs(body)
    }

    fn part_types(&self) -> PartTypes {
        PartTypes::responses()
    }

    fn captures_assistant_turn(&self) -> bool {
        true
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &REALTIME_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for RealtimeEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &REALTIME_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "RealtimeEndpoint",
    },
    descriptor: &REALTIME_ENDPOINT_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            RealtimeEndpoint,
            crate::endpoints::EndpointType::Responses
        )
    ),
});

impl PreparedEndpointBehavior for RealtimeEndpoint {
    fn websocket_capabilities(&self) -> Option<WebSocketCapabilities> {
        Some(WebSocketCapabilities {
            dialect: WebSocketDialect::Realtime,
            connection_model: WebSocketConnectionModel::Duplex,
            application_opcode: PreparedWsOpcode::Text,
            has_affinity_state: true,
            supports_full_history_replay: false,
            supports_http_sse_fallback: false,
            supports_round_trip_metrics: true,
            correlation: WebSocketCorrelation::Marker,
        })
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        endpoint: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        ResponsesEndpoint.format_prepared_payload(request, endpoint)
    }

    fn prepare_ws_operation(
        &self,
        _request: &PreparedRequest<'_>,
        _endpoint: &RawEndpointConfig,
        body: &BodyPlan,
        store: &dyn SegmentStore,
        overrides: &Overrides,
    ) -> EndpointResult<PreparedWsOperation> {
        let body = JsonBodyMaterializer::materialize(body, store, overrides)
            .map_err(|error| EndpointError::Serialization(error.to_string()))?;
        let mut request: Value = serde_json::from_slice(&body)
            .map_err(|error| EndpointError::Serialization(error.to_string()))?;
        let object = request.as_object_mut().ok_or_else(|| {
            EndpointError::Serialization("Realtime request body must be a JSON object".to_owned())
        })?;
        let input = object.remove("input").ok_or_else(|| {
            EndpointError::Serialization("Realtime request body has no input items".to_owned())
        })?;
        let items = input.as_array().ok_or_else(|| {
            EndpointError::Serialization("Realtime request input must be an array".to_owned())
        })?;
        let current_start = items
            .iter()
            .rposition(|item| item.get("role").and_then(Value::as_str) == Some("assistant"))
            .map_or(0, |index| index + 1);
        let mut messages = Vec::with_capacity(items.len().saturating_sub(current_start) + 2);
        for item in &items[current_start..] {
            let item = item.as_object().ok_or_else(|| {
                EndpointError::InvalidRequest(
                    "Realtime request input items must be JSON objects".to_owned(),
                )
            })?;
            let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
            if !matches!(role, "user" | "system") {
                return Err(EndpointError::InvalidRequest(format!(
                    "Realtime live input role {role:?} is not supported"
                )));
            }
            let content = item.get("content").ok_or_else(|| {
                EndpointError::InvalidRequest(
                    "Realtime request input item has no content".to_owned(),
                )
            })?;
            let parts: Vec<&Value> = match content {
                Value::Array(parts) => parts.iter().collect(),
                Value::String(_) => vec![content],
                _ => {
                    return Err(EndpointError::InvalidRequest(
                        "Realtime request item content must be text or an array".to_owned(),
                    ));
                }
            };
            let mut text_parts = Vec::new();
            let mut has_item_audio = false;
            for part in parts {
                if let Some(text) = part
                    .as_str()
                    .or_else(|| part.get("text").and_then(Value::as_str))
                {
                    if !text.is_empty() {
                        text_parts.push(json!({"type":"input_text","text":text}));
                    }
                    continue;
                }
                let Some(audio) = part.get("input_audio") else {
                    return Err(EndpointError::InvalidRequest(
                        "Realtime input supports only text and input_audio content".to_owned(),
                    ));
                };
                if role != "user" {
                    return Err(EndpointError::InvalidRequest(
                        "Realtime live audio input requires the user role".to_owned(),
                    ));
                }
                let encoded = audio.get("data").and_then(Value::as_str).ok_or_else(|| {
                    EndpointError::InvalidRequest(
                        "Realtime input_audio content has no base64 data".to_owned(),
                    )
                })?;
                let decoded = STANDARD.decode(encoded).map_err(|error| {
                    EndpointError::InvalidRequest(format!(
                        "Realtime input_audio data is not valid base64: {error}"
                    ))
                })?;
                if decoded.is_empty() {
                    return Err(EndpointError::InvalidRequest(
                        "Realtime input_audio data must not be empty".to_owned(),
                    ));
                }
                let event = json!({
                    "type":"input_audio_buffer.append",
                    "audio":STANDARD.encode(decoded),
                });
                messages.push(PreparedWsMessage::text(
                    Bytes::from(
                        serde_json::to_vec(&event)
                            .map_err(|error| EndpointError::Serialization(error.to_string()))?,
                    ),
                    PreparedWsMessageRole::MeasuredInput,
                ));
                has_item_audio = true;
            }
            if has_item_audio && !text_parts.is_empty() {
                return Err(EndpointError::InvalidRequest(
                    "Realtime mixed text and audio content ordering is unsupported".to_owned(),
                ));
            }
            if !text_parts.is_empty() {
                let event = json!({
                    "type":"conversation.item.create",
                    "item":{
                        "type":"message",
                        "role":role,
                        "content":text_parts,
                    }
                });
                messages.push(PreparedWsMessage::text(
                    Bytes::from(
                        serde_json::to_vec(&event)
                            .map_err(|error| EndpointError::Serialization(error.to_string()))?,
                    ),
                    PreparedWsMessageRole::MeasuredInput,
                ));
            }
            if has_item_audio {
                messages.push(PreparedWsMessage::text(
                    Bytes::from_static(br#"{"type":"input_audio_buffer.commit"}"#),
                    PreparedWsMessageRole::MeasuredInput,
                ));
            }
        }
        if messages.is_empty() {
            return Err(EndpointError::InvalidRequest(
                "Realtime request contains no non-empty text or audio input".to_owned(),
            ));
        }
        messages.push(PreparedWsMessage::text(
            Bytes::from(
                serde_json::to_vec(
                    &json!({"type":"response.create","response":{"modalities":["text","audio"]}}),
                )
                .map_err(|error| EndpointError::Serialization(error.to_string()))?,
            ),
            PreparedWsMessageRole::Control,
        ));
        let operation = PreparedWsOperation::new(messages, None).with_input_projection(body);
        Ok(if current_start > 0 {
            operation.requiring_affinity_state()
        } else {
            operation
        })
    }

    fn renders_all_turns(&self) -> bool {
        true
    }

    fn splices_lowered_wires(&self) -> bool {
        true
    }
}
