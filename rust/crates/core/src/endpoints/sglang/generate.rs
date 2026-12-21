// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming token-native SGLang `/generate` endpoint.

use crate::model::exchange::headers::HeaderList;
use std::borrow::Cow;

use serde_json::{Map, Value, json};

use crate::endpoints::config::{EffectiveEndpointConfig, RawEndpointConfig};
use crate::endpoints::contract::bearer_headers;
use crate::endpoints::models::{
    EndpointError, EndpointResult, ExtractedPayload, ParsedResponse, RequestRecord, ResponseData,
    ServerResponse, Turn,
};
use crate::endpoints::openai::take_sampling_params;
use crate::endpoints::registry::{
    EndpointFactory, PreparedEndpoint, PreparedReadinessRequest, PreparedRequest, ReadinessMethod,
    ReadinessPolicy, ReadinessSuccess,
};
use crate::segment_store::body_plan::BodyPlan;

/// Shape emitted by SGLang streaming output frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamOutputMode {
    /// Each frame contains the complete output prefix.
    Cumulative,
    /// Each frame contains only new IDs.
    Incremental,
}

/// Factory for the SGLang token-native endpoint.
#[derive(Clone, Copy, Debug, Default)]
pub struct SglangGenerateFactory;

static SGLANG_GENERATE_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "sglang_generate",
        aliases: &[],
        description: "SGLang streaming token-native Generate API",
        endpoint_path: Some("/generate"),
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: true,
        tokenizes_input: false,
        requires_raw_token_ids: true,
        token_context_policy: crate::endpoints::TokenContextPolicy::CumulativeCaptured,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Tokens,
        ],
        output_modalities: &[crate::endpoints::Modality::Tokens],
        metrics_title: "LLM Metrics",
        service_kind: "llm",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl EndpointFactory for SglangGenerateFactory {
    fn validate_config(&self, config: &mut RawEndpointConfig) -> EndpointResult<()> {
        if !config.streaming {
            return Err(EndpointError::InvalidConfig(
                "sglang_generate requires streaming".into(),
            ));
        }
        if config.template.is_some() || config.response_field.is_some() {
            return Err(EndpointError::InvalidConfig(
                "sglang_generate does not accept template or response_field".into(),
            ));
        }
        let mut extra = config.extra.clone().unwrap_or_default();
        parse_stream_output_mode(&mut extra)?;
        validate_extras(&extra, "endpoint.extra").map_err(as_config)
    }

    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        let mut endpoint_extra = config.as_raw().extra.clone().unwrap_or_default();
        let stream_output_mode = parse_stream_output_mode(&mut endpoint_extra)?;
        validate_extras(&endpoint_extra, "endpoint.extra")?;
        let endpoint_sampling = take_sampling_params(&mut endpoint_extra, "endpoint.extra")?;
        let (endpoint_strict_priority, endpoint_priority) = take_priority(&mut endpoint_extra);
        let headers = bearer_headers(config.as_raw())?;
        Ok(Box::new(PreparedSglangGenerate {
            config,
            headers,
            endpoint_extra,
            endpoint_sampling,
            endpoint_strict_priority,
            endpoint_priority,
            stream_output_mode,
        }))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &SGLANG_GENERATE_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for SglangGenerateFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &SGLANG_GENERATE_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "SglangGenerateFactory",
    },
    descriptor: &SGLANG_GENERATE_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(SglangGenerateFactory),
});

#[derive(Debug)]
struct PreparedSglangGenerate {
    config: EffectiveEndpointConfig,
    headers: HeaderList,
    endpoint_extra: Map<String, Value>,
    endpoint_sampling: Map<String, Value>,
    endpoint_strict_priority: Option<Value>,
    endpoint_priority: Option<Value>,
    stream_output_mode: StreamOutputMode,
}

impl PreparedEndpoint for PreparedSglangGenerate {
    fn config(&self) -> &EffectiveEndpointConfig {
        &self.config
    }

    fn renders_all_turns(&self) -> bool {
        true
    }

    fn precomputable_body(&self) -> bool {
        false
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        if request.system_message().is_some() || request.user_context_message().is_some() {
            return Err(EndpointError::InvalidRequest(
                "sglang_generate does not accept system or user-context text".into(),
            ));
        }
        let mut input_ids = Vec::new();
        let mut extras = Map::new();
        let mut max_tokens = None;
        for turn in request.turns() {
            let recovered_ids;
            let ids = if let Some(ids) = turn.raw_token_ids.as_ref() {
                ids.as_slice()
            } else {
                recovered_ids = raw_message_token_ids(turn)?;
                recovered_ids.as_slice()
            };
            if ids.is_empty() {
                return Err(EndpointError::InvalidRequest(
                    "sglang_generate requires non-empty input token IDs".into(),
                ));
            }
            input_ids.extend_from_slice(ids);
            max_tokens = turn.max_tokens.or(max_tokens);
            if let Some(turn_extra) = &turn.extra_body {
                extras.extend(turn_extra.clone());
            }
        }
        validate_extras(&extras, "turn.extra_body")?;
        let turn_sampling = take_sampling_params(&mut extras, "turn.extra_body")?;
        let (turn_strict_priority, turn_priority) = take_priority(&mut extras);
        let mut sampling = Map::from_iter([("ignore_eos".into(), Value::Bool(true))]);
        sampling.extend(self.endpoint_sampling.clone());
        if let Some(max_tokens) = max_tokens {
            sampling.insert("max_new_tokens".into(), Value::from(max_tokens));
        }
        // The per-turn object is the final authoring layer, including an
        // explicit `max_new_tokens` override of the typed `max_tokens` value.
        sampling.extend(turn_sampling);
        let mut plan = BodyPlan::new()
            .literal("input_ids", Value::from(input_ids))
            .literal("sampling_params", Value::Object(sampling))
            .bool("stream", true);
        if let Some(request_id) = request.x_request_id() {
            plan = plan.str("rid", request_id.to_string());
        }
        if let Some(priority) = turn_strict_priority
            .or_else(|| self.endpoint_strict_priority.clone())
            .or(turn_priority)
            .or_else(|| self.endpoint_priority.clone())
        {
            plan = plan.literal("priority", priority);
        }
        for (key, value) in &self.endpoint_extra {
            plan.set_literal(Cow::Owned(key.clone()), value.clone());
        }
        for (key, value) in extras {
            plan.set_literal(Cow::Owned(key), value);
        }
        Ok(plan)
    }

    fn headers(&self) -> &HeaderList {
        &self.headers
    }

    fn readiness_policy(&self, _model: &str) -> EndpointResult<ReadinessPolicy> {
        Ok(ReadinessPolicy::Request(PreparedReadinessRequest {
            method: ReadinessMethod::Post,
            path: self
                .config
                .as_raw()
                .path
                .clone()
                .unwrap_or_else(|| "/generate".into()),
            headers: self.headers.clone(),
            body: Some(json!({
                "input_ids": [0],
                "sampling_params": {"ignore_eos": true, "max_new_tokens": 1},
                "stream": true
            })),
            success: ReadinessSuccess::SuccessfulStatus,
        }))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_response(response)
    }

    fn stream_output_mode(&self) -> StreamOutputMode {
        self.stream_output_mode
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        ExtractedPayload {
            pretokenised_token_count: body
                .get("input_ids")
                .and_then(Value::as_array)
                .and_then(|ids| u64::try_from(ids.len()).ok())
                .unwrap_or_default(),
            ..ExtractedPayload::default()
        }
    }

    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        let mut prefix = Vec::new();
        let mut output = Vec::new();
        for response in &record.responses {
            if let Some(parsed) = parse_response(response)?
                && let Some(ResponseData::TokenIds { token_ids }) = parsed.data
            {
                output.extend(normalize_ids(
                    self.stream_output_mode,
                    &mut prefix,
                    token_ids,
                )?);
            }
        }
        Ok((!output.is_empty()).then_some(Turn {
            role: Some("assistant".into()),
            raw_messages: Some(vec![json!({
                "role": "assistant",
                "raw_token_ids": output.clone(),
            })]),
            raw_token_ids: Some(output),
            ..Turn::default()
        }))
    }

    fn captures_assistant_turn(&self) -> bool {
        true
    }
}

fn raw_message_token_ids(turn: &Turn) -> EndpointResult<Vec<u32>> {
    let values = turn
        .raw_messages
        .as_ref()
        .and_then(|messages| messages.first())
        .and_then(|message| message.get("raw_token_ids"))
        .and_then(Value::as_array)
        .ok_or_else(|| {
            EndpointError::InvalidRequest(
                "sglang_generate requires validated Turn.raw_token_ids".into(),
            )
        })?;
    values
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| {
                    EndpointError::InvalidRequest(
                        "sglang_generate assistant raw_token_ids must be unsigned 32-bit integers"
                            .into(),
                    )
                })
        })
        .collect()
}

fn as_config(error: EndpointError) -> EndpointError {
    match error {
        EndpointError::InvalidRequest(message) => EndpointError::InvalidConfig(message),
        other => other,
    }
}

fn parse_stream_output_mode(extra: &mut Map<String, Value>) -> EndpointResult<StreamOutputMode> {
    match extra.remove("stream_output_mode") {
        None => Ok(StreamOutputMode::Cumulative),
        Some(Value::String(value)) if value == "cumulative" => Ok(StreamOutputMode::Cumulative),
        Some(Value::String(value)) if value == "incremental" => Ok(StreamOutputMode::Incremental),
        Some(value) => Err(EndpointError::InvalidConfig(format!(
            "endpoint.extra.stream_output_mode must be cumulative or incremental, got {value}"
        ))),
    }
}

fn validate_extras(extra: &Map<String, Value>, owner: &str) -> EndpointResult<()> {
    for field in ["input_ids", "rid"] {
        if extra.contains_key(field) {
            return Err(EndpointError::InvalidRequest(format!(
                "{owner}.{field} cannot override a typed sglang_generate field"
            )));
        }
    }
    if extra
        .get("stream")
        .is_some_and(|value| value != &Value::Bool(true))
    {
        return Err(EndpointError::InvalidRequest(format!(
            "{owner}.stream must be true for sglang_generate"
        )));
    }
    Ok(())
}

fn take_priority(extra: &mut Map<String, Value>) -> (Option<Value>, Option<Value>) {
    let hinted = extra.remove("nvext").and_then(|value| {
        value
            .get("agent_hints")
            .and_then(|value| value.get("strict_priority"))
            .cloned()
    });
    (hinted, extra.remove("priority"))
}

/// Convert one configured SGLang `output_ids` frame into its unseen suffix.
///
/// `prefix` is consulted and updated only in `Cumulative` mode, where each frame
/// must extend it. An `Incremental` frame is already its own delta, so it is
/// returned unchanged and the accumulator is left untouched.
pub fn normalize_ids(
    mode: StreamOutputMode,
    prefix: &mut Vec<u32>,
    ids: Vec<u32>,
) -> EndpointResult<Vec<u32>> {
    match mode {
        // An incremental frame is already its own delta; only the cumulative
        // arm consults `prefix`, so retaining the ids here would grow an
        // accumulator that is never read.
        StreamOutputMode::Incremental => Ok(ids),
        StreamOutputMode::Cumulative => {
            if !ids.starts_with(prefix) {
                return Err(EndpointError::InvalidResponse(
                    "cumulative SGLang output_ids frame does not extend the previous prefix".into(),
                ));
            }
            let delta = ids[prefix.len()..].to_vec();
            *prefix = ids;
            Ok(delta)
        }
    }
}

fn parse_response(response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
    let Some(payload) = response.json.as_ref().and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(values) = payload.get("output_ids").and_then(Value::as_array) else {
        return Ok(None);
    };
    let mut token_ids = Vec::with_capacity(values.len());
    for value in values {
        let Some(id) = value.as_u64().and_then(|id| u32::try_from(id).ok()) else {
            return Ok(None);
        };
        token_ids.push(id);
    }
    let mut usage = Map::new();
    if let Some(meta) = payload.get("meta_info").and_then(Value::as_object) {
        for name in ["prompt_tokens", "completion_tokens"] {
            if let Some(value) = meta.get(name).and_then(Value::as_u64) {
                usage.insert(name.into(), Value::from(value));
            }
        }
        if let (Some(prompt), Some(completion)) = (
            usage.get("prompt_tokens").and_then(Value::as_u64),
            usage.get("completion_tokens").and_then(Value::as_u64),
        ) && let Some(total) = prompt.checked_add(completion)
        {
            usage.insert("total_tokens".into(), Value::from(total));
        }
    }
    Ok(Some(ParsedResponse {
        perf_ns: response.perf_ns,
        data: Some(ResponseData::TokenIds { token_ids }),
        usage: (!usage.is_empty()).then_some(Value::Object(usage)),
        sources: None,
        ..Default::default()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cumulative_output_is_normalized_without_duplicates() {
        let mut prefix = Vec::new();
        assert_eq!(
            normalize_ids(StreamOutputMode::Cumulative, &mut prefix, vec![10]).unwrap(),
            vec![10]
        );
        assert_eq!(
            normalize_ids(StreamOutputMode::Cumulative, &mut prefix, vec![10, 11]).unwrap(),
            vec![11]
        );
    }

    #[test]
    fn cumulative_output_rejects_a_non_extending_frame() {
        let mut prefix = vec![10, 11];
        let error =
            normalize_ids(StreamOutputMode::Cumulative, &mut prefix, vec![10, 12]).unwrap_err();
        assert!(matches!(error, EndpointError::InvalidResponse(_)));
    }

    #[test]
    fn incremental_output_does_not_accumulate_a_prefix() {
        let mut prefix = Vec::new();
        for ids in [vec![10], vec![11, 12], vec![13]] {
            assert_eq!(
                normalize_ids(StreamOutputMode::Incremental, &mut prefix, ids.clone()).unwrap(),
                ids
            );
            assert!(
                prefix.is_empty(),
                "incremental mode must not retain ids it never reads"
            );
        }
    }

    #[test]
    fn parser_retains_exact_ids_and_meta_usage() {
        let response = ServerResponse::from_json(
            42,
            json!({
                "output_ids": [7, 8],
                "meta_info": {
                    "id": "request-1",
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "finish_reason": "stop"
                }
            }),
        );

        let parsed = parse_response(&response).unwrap().unwrap();
        assert_eq!(
            parsed.data,
            Some(ResponseData::TokenIds {
                token_ids: vec![7, 8]
            })
        );
        assert_eq!(
            parsed
                .usage
                .as_ref()
                .and_then(|usage| usage.get("total_tokens")),
            Some(&Value::from(5))
        );
    }
}
