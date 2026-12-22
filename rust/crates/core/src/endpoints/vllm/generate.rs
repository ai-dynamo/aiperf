// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Token-native vLLM/Dynamo `/inference/v1/generate` endpoint.
//!
//! Dataset composition validates raw token IDs before formatting maps the typed
//! [`crate::endpoints::Turn`] field to the vLLM wire field.

use crate::model::exchange::headers::HeaderList;
use bytes::Bytes;
use std::borrow::Cow;

use serde_json::{Map, Value, json};

use crate::endpoints::config::{EffectiveEndpointConfig, RawEndpointConfig};
use crate::endpoints::contract::{bearer_headers, prepared_effective_model};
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

/// Protocol-v2-only factory for vLLM's token-native Generate API.
#[derive(Clone, Copy, Debug, Default)]
pub struct VllmGenerateFactory;

static VLLM_GENERATE_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "vllm_generate",
        aliases: &["vllm_token_generate"],
        description: "vLLM/Dynamo token-in token-out Generate API",
        endpoint_path: Some("/inference/v1/generate"),
        streaming_path: None,
        supports_streaming: false,
        produces_tokens: true,
        tokenizes_input: false,
        requires_raw_token_ids: true,
        token_context_policy: crate::endpoints::TokenContextPolicy::Independent,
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

impl EndpointFactory for VllmGenerateFactory {
    fn validate_config(&self, config: &mut RawEndpointConfig) -> EndpointResult<()> {
        if config.template.is_some() || config.response_field.is_some() {
            return Err(EndpointError::InvalidConfig(
                "vllm_generate does not accept template or response_field configuration".into(),
            ));
        }
        validate_protected_extras(config.extra.as_ref(), "endpoint.extra")
            .and_then(|()| {
                let mut extra = config.extra.clone().unwrap_or_default();
                take_sampling_params(&mut extra, "endpoint.extra").map(|_| ())
            })
            .map_err(|error| match error {
                EndpointError::InvalidRequest(message) => EndpointError::InvalidConfig(message),
                other => other,
            })
    }

    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        let headers = bearer_headers(config.as_raw())?;
        // The immutable `extra`/`sampling_params` split is prepared once.
        let mut endpoint_extra = config.as_raw().extra.clone().unwrap_or_default();
        validate_protected_extras(Some(&endpoint_extra), "endpoint.extra")?;
        let endpoint_sampling = take_sampling_params(&mut endpoint_extra, "endpoint.extra")?;
        Ok(Box::new(PreparedVllmGenerate {
            config,
            headers,
            endpoint_extra,
            endpoint_sampling,
        }))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &VLLM_GENERATE_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for VllmGenerateFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &VLLM_GENERATE_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "VllmGenerateFactory",
    },
    descriptor: &VLLM_GENERATE_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(VllmGenerateFactory),
});

#[derive(Debug)]
struct PreparedVllmGenerate {
    config: EffectiveEndpointConfig,
    headers: HeaderList,
    endpoint_extra: Map<String, Value>,
    endpoint_sampling: Map<String, Value>,
}

impl PreparedEndpoint for PreparedVllmGenerate {
    fn config(&self) -> &EffectiveEndpointConfig {
        &self.config
    }

    fn precomputable_body(&self) -> bool {
        // Token-native composition dispatches the pre-serialized token ID wire
        // through a cached BodyPlan; the plan is reusable across profiling
        // dispatches because the token IDs are fixed per authored turn.
        true
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        let [turn] = request.turns() else {
            return Err(EndpointError::InvalidRequest(
                "vllm_generate requires exactly one token payload per dispatch".into(),
            ));
        };
        let token_ids = turn.raw_token_ids.as_ref().ok_or_else(|| {
            EndpointError::InvalidRequest(
                "vllm_generate requires validated Turn.raw_token_ids".into(),
            )
        })?;
        if token_ids.is_empty() {
            return Err(EndpointError::InvalidRequest(
                "vllm_generate requires at least one input token ID".into(),
            ));
        }
        // The normal dispatch path pre-resolves `raw_token_ids_wire` via
        // `resolve_turn_inner()`. Serialize on the fly as a fallback so
        // manually-constructed turns (tests, readiness checks) still work.
        let wire = match &turn.raw_token_ids_wire {
            Some(wire) => {
                // Both fields are public; assert they agree in debug builds so
                // a disagreement (e.g. hand-built Turn with mismatched field)
                // surfaces before it reaches the server.
                debug_assert!(
                    serde_json::from_slice::<Vec<u32>>(wire)
                        .is_ok_and(|expected| expected.as_slice() == token_ids.as_slice()),
                    "raw_token_ids_wire disagrees with raw_token_ids"
                );
                wire.clone()
            }
            None => serde_json::to_vec(token_ids)
                .map(|bytes| Bytes::from(bytes.into_boxed_slice()))
                .map_err(|error| {
                    EndpointError::InvalidRequest(format!(
                        "vllm_generate token_ids serialization failed: {error}"
                    ))
                })?,
        };

        let mut turn_extra = turn.extra_body.clone().unwrap_or_default();
        validate_protected_extras(Some(&turn_extra), "turn.extra_body")?;
        let turn_sampling = take_sampling_params(&mut turn_extra, "turn.extra_body")?;

        let mut sampling_params = self.endpoint_sampling.clone();
        sampling_params.extend(turn_sampling);
        if let Some(max_tokens) = turn.max_tokens {
            sampling_params
                .entry("max_tokens")
                .or_insert_with(|| Value::from(max_tokens));
        }

        let mut plan = BodyPlan::new()
            .wire_field("token_ids", wire.clone())
            .str("model", prepared_effective_model(request, turn))
            .literal("sampling_params", Value::Object(sampling_params))
            .bool("stream", false);
        if let Some(request_id) = request.x_request_id() {
            plan = plan.str("request_id", request_id.to_string());
        }
        for (key, value) in &self.endpoint_extra {
            plan.set_literal(Cow::Owned(key.clone()), value.clone());
        }
        for (key, value) in turn_extra.iter() {
            plan.set_literal(Cow::Owned(key.clone()), value.clone());
        }
        Ok(plan)
    }

    fn headers(&self) -> &HeaderList {
        &self.headers
    }

    fn readiness_policy(&self, model: &str) -> EndpointResult<ReadinessPolicy> {
        Ok(ReadinessPolicy::Request(PreparedReadinessRequest {
            method: ReadinessMethod::Post,
            path: self
                .config
                .as_raw()
                .path
                .clone()
                .unwrap_or_else(|| "/inference/v1/generate".into()),
            headers: self.headers.clone(),
            body: Some(json!({
                "model": model,
                "token_ids": [0],
                "sampling_params": {"max_tokens": 1},
                "stream": false
            })),
            success: ReadinessSuccess::SuccessfulStatus,
        }))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_response(response)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        let pretokenised_token_count = body
            .get("token_ids")
            .and_then(Value::as_array)
            .and_then(|ids| u64::try_from(ids.len()).ok())
            .unwrap_or(0);
        ExtractedPayload {
            pretokenised_token_count,
            ..ExtractedPayload::default()
        }
    }

    fn build_assistant_turn(&self, _record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        Ok(None)
    }

    fn captures_assistant_turn(&self) -> bool {
        false
    }
}

fn validate_protected_extras(
    extra: Option<&Map<String, Value>>,
    owner: &str,
) -> EndpointResult<()> {
    let Some(extra) = extra else {
        return Ok(());
    };
    for field in ["token_ids", "model"] {
        if extra.contains_key(field) {
            return Err(EndpointError::InvalidRequest(format!(
                "{owner}.{field} cannot override the typed vllm_generate field"
            )));
        }
    }
    if let Some(stream) = extra.get("stream")
        && stream != &Value::Bool(false)
    {
        return Err(EndpointError::InvalidRequest(format!(
            "{owner}.stream must be false for vllm_generate"
        )));
    }
    Ok(())
}

fn parse_response(response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
    let Some(payload) = response.json.as_ref().and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(choice) = payload
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(Value::as_object)
    else {
        return Ok(None);
    };
    let Some(raw_ids) = choice.get("token_ids").and_then(Value::as_array) else {
        return Ok(None);
    };
    let mut token_ids = Vec::with_capacity(raw_ids.len());
    for value in raw_ids {
        let Some(token_id) = value.as_u64().and_then(|value| u32::try_from(value).ok()) else {
            return Ok(None);
        };
        token_ids.push(token_id);
    }

    let completion_tokens = u64::try_from(token_ids.len())
        .map_err(|_| EndpointError::InvalidResponse("completion token count exceeds u64".into()))?;
    let mut usage = payload
        .get("usage")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    usage.insert("completion_tokens".into(), Value::from(completion_tokens));
    if let Some(prompt_tokens) = usage.get("prompt_tokens").and_then(Value::as_u64) {
        usage.insert(
            "total_tokens".into(),
            Value::from(prompt_tokens.saturating_add(completion_tokens)),
        );
    }

    Ok(Some(ParsedResponse {
        perf_ns: response.perf_ns,
        data: Some(ResponseData::TokenIds { token_ids }),
        usage: Some(Value::Object(usage)),
        sources: None,
        ..Default::default()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_retains_exact_output_ids_and_reconstructs_completion_usage() {
        let response = ServerResponse::from_json(
            123,
            json!({
                "request_id": "req-1",
                "choices": [{"index": 0, "token_ids": [20, 21], "finish_reason": "stop"}]
            }),
        );

        let parsed = parse_response(&response).unwrap().unwrap();
        assert_eq!(
            parsed.data,
            Some(ResponseData::TokenIds {
                token_ids: vec![20, 21]
            })
        );
        assert_eq!(
            parsed
                .usage
                .as_ref()
                .and_then(|usage| usage.get("completion_tokens")),
            Some(&Value::from(2))
        );
    }

    #[test]
    fn parser_degrades_to_none_for_non_u32_output_ids() {
        let response = ServerResponse::from_json(
            123,
            json!({"choices": [{"token_ids": [-1, true, 4_294_967_296_u64]}]}),
        );
        assert_eq!(parse_response(&response).unwrap(), None);
    }
}
