// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::endpoints::contract::{merge_extra, prepared_effective_model};

/// OpenAI Completions endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct CompletionsEndpoint;

static COMPLETIONS_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "completions",
        aliases: &[],
        description: "OpenAI-compatible Completions API",
        endpoint_path: Some("/v1/completions"),
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: true,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[crate::endpoints::Modality::Text],
        output_modalities: &[crate::endpoints::Modality::Tokens],
        metrics_title: "LLM Metrics",
        service_kind: "llm",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl Endpoint for CompletionsEndpoint {
    fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan> {
        format_legacy_payload(self, request_info)
    }

    fn readiness_policy(
        &self,
        config: &EndpointConfig,
        model: &str,
    ) -> EndpointResult<ReadinessPolicy> {
        openai_readiness_policy(
            config,
            model,
            PreparedReadinessRequest {
                method: ReadinessMethod::Post,
                path: config.path.as_deref().unwrap_or("/v1/completions").into(),
                headers: self.format_headers(config)?,
                body: Some(json!({"prompt": "Lo", "max_tokens": 1, "model": model})),
                success: ReadinessSuccess::NonServerError,
            },
        )
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        let Some(obj) = response.json.as_ref().and_then(Value::as_object) else {
            return Ok(None);
        };
        let data = match obj.get("object").and_then(Value::as_str) {
            Some("completion" | "text_completion") => first_choice(obj)
                .and_then(|choice| choice.get("text"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(|text| ResponseData::Text {
                    text: text.to_string(),
                }),
            _ => None,
        };
        let usage = non_empty_field(obj, "usage");
        // Same retention rule as chat: completions puts both token-ID lists on
        // the choice, so a text-less choice would otherwise drop them.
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

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &COMPLETIONS_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for CompletionsEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &COMPLETIONS_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "CompletionsEndpoint",
    },
    descriptor: &COMPLETIONS_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::Completions),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            CompletionsEndpoint,
            crate::endpoints::EndpointType::Completions
        )
    ),
});

impl PreparedEndpointBehavior for CompletionsEndpoint {
    fn output_token_field(&self, _config: &RawEndpointConfig) -> Option<&'static str> {
        Some("max_tokens")
    }

    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        endpoint: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        if request.turns().len() != 1 {
            return Err(EndpointError::InvalidRequest(
                "Completions endpoint only supports one turn".into(),
            ));
        }
        let turn = &request.turns()[0];
        let mut prompts = turn_texts(turn);
        let mut payload = Map::new();
        let prompt = if prompts.len() == 1 {
            Value::String(prompts.remove(0))
        } else {
            Value::Array(prompts.into_iter().map(Value::String).collect())
        };
        payload.insert("prompt".into(), prompt);
        payload.insert(
            "model".into(),
            Value::String(prepared_effective_model(request, turn)),
        );
        payload.insert("stream".into(), Value::Bool(endpoint.streaming));
        // The oracle gates this field on truthiness, so a zero cap stays off
        // the wire. Composition already clamps an authored non-positive cap to
        // one before any endpoint sees the turn, but the endpoint is its own
        // contract boundary: keep the field absent for a zero here too.
        if let Some(max_tokens) = turn.max_tokens.filter(|&max_tokens| max_tokens != 0) {
            payload.insert("max_tokens".into(), json!(max_tokens));
        }
        merge_extra(&mut payload, endpoint.extra.as_ref());
        merge_extra(&mut payload, turn.extra_body.as_ref());
        ensure_openai_stream_usage(&mut payload, false);
        Ok(BodyPlan::from_object(&payload)?)
    }
}
