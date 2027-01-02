// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Map, Value, json};

use crate::endpoints::config::{EndpointConfig, RawEndpointConfig};
use crate::endpoints::contract::{Endpoint, merge_extra, prepared_single_turn};
use crate::endpoints::models::{
    EndpointResult, ParsedResponse, RequestInfo, ResponseData, ServerResponse,
};
use crate::endpoints::openai::{chat_fallback_readiness_policy, turn_texts};
use crate::endpoints::registry::{
    PreparedEndpointBehavior, PreparedRequest, ReadinessPolicy, format_legacy_payload,
};
use crate::segment_store::body_plan::BodyPlan;

/// Hugging Face TGI generate endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct HuggingFaceGenerateEndpoint;

static HUGGING_FACE_GENERATE_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "huggingface_generate",
        aliases: &[],
        description: "Hugging Face text-generation inference API",
        endpoint_path: Some("/generate"),
        streaming_path: Some("/generate_stream"),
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

impl Endpoint for HuggingFaceGenerateEndpoint {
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

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        // No config is available on this path (see `Endpoint` vs
        // `PreparedEndpointBehavior` in registry.rs); the Python endpoint has
        // no such "no config" state and always dispatches on
        // `model_endpoint.endpoint.streaming`, so default to non-streaming
        // rather than inferring the wire shape from a `token` key.
        parse_tgi_response(response, false)
    }

    fn parse_response_with_config(
        &self,
        response: &ServerResponse,
        config: &EndpointConfig,
    ) -> EndpointResult<Option<ParsedResponse>> {
        parse_tgi_response(response, config.streaming)
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &HUGGING_FACE_GENERATE_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for HuggingFaceGenerateEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &HUGGING_FACE_GENERATE_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "HuggingFaceGenerateEndpoint",
    },
    descriptor: &HUGGING_FACE_GENERATE_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::HuggingfaceGenerate),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            HuggingFaceGenerateEndpoint,
            crate::endpoints::EndpointType::HuggingfaceGenerate
        )
    ),
});

impl PreparedEndpointBehavior for HuggingFaceGenerateEndpoint {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        let turn =
            prepared_single_turn(request, "TGI endpoint supports a single turn per request")?;
        let inputs = turn_texts(turn).join(" ");
        let mut parameters = Map::new();
        if let Some(max_tokens) = turn.max_tokens {
            parameters.insert("max_new_tokens".into(), json!(max_tokens));
        }
        merge_extra(&mut parameters, config.extra.as_ref());
        let mut payload = Map::new();
        payload.insert("inputs".into(), Value::String(inputs));
        payload.insert("parameters".into(), Value::Object(parameters));
        merge_extra(&mut payload, turn.extra_body.as_ref());
        Ok(BodyPlan::from_object(&payload)?)
    }
}

fn parse_tgi_response(
    response: &ServerResponse,
    streaming: bool,
) -> EndpointResult<Option<ParsedResponse>> {
    let value = match response.json.as_ref() {
        Some(value) => value,
        None => return Ok(None),
    };
    let text = if streaming {
        value
            .as_object()
            .and_then(|object| object.get("token"))
            .and_then(Value::as_object)
            .and_then(|token| token.get("text"))
            .and_then(Value::as_str)
    } else {
        match value {
            Value::Array(items) => match items.first() {
                Some(Value::Object(object)) => object.get("generated_text").and_then(Value::as_str),
                _ => {
                    return Err(crate::endpoints::models::EndpointError::InvalidResponse(
                        "TGI non-streaming response must be an object or a non-empty array whose first element is an object"
                            .into(),
                    ));
                }
            },
            Value::Object(object) => object.get("generated_text").and_then(Value::as_str),
            Value::Null => None,
            _ => {
                return Err(crate::endpoints::models::EndpointError::InvalidResponse(
                    "TGI non-streaming response must be a JSON object or array".into(),
                ));
            }
        }
    };
    Ok(text
        .filter(|text| !text.is_empty())
        .map(|text| ParsedResponse {
            perf_ns: response.perf_ns,
            data: Some(ResponseData::Text {
                text: text.to_string(),
            }),
            usage: None,
            sources: None,
            ..Default::default()
        }))
}

#[cfg(test)]
mod huggingface_generate_tests {
    use super::*;

    /// The plain `Endpoint::parse_response` has no `EndpointConfig` to read
    /// `streaming` from (production dispatch always goes through
    /// `parse_response_with_config`, see `registry.rs`'s
    /// `StatelessPreparedEndpoint`). It must not infer streaming mode from
    /// response shape (a `token` key) -- the Python port's `parse_response`
    /// always dispatches on the configured `streaming` flag, never on wire
    /// shape.
    #[test]
    fn no_config_parse_response_does_not_infer_streaming_from_token_key() {
        let endpoint = HuggingFaceGenerateEndpoint;
        let response = ServerResponse::from_json(1, json!({"token": {"text": "hello"}}));
        assert_eq!(endpoint.parse_response(&response).unwrap(), None);
    }

    #[test]
    fn with_config_streaming_true_reads_token_text() {
        let endpoint = HuggingFaceGenerateEndpoint;
        let response = ServerResponse::from_json(1, json!({"token": {"text": "hello"}}));
        let config = EndpointConfig {
            streaming: true,
            ..Default::default()
        };
        let parsed = endpoint
            .parse_response_with_config(&response, &config)
            .unwrap()
            .expect("streaming token response should parse");
        assert_eq!(
            parsed.data,
            Some(ResponseData::Text {
                text: "hello".to_string()
            })
        );
    }

    #[test]
    fn non_streaming_malformed_arrays_and_scalars_are_invalid_responses() {
        let endpoint = HuggingFaceGenerateEndpoint;
        let config = EndpointConfig {
            streaming: false,
            ..Default::default()
        };
        for malformed in [
            json!([]),
            json!([1]),
            json!(["x"]),
            json!([null]),
            json!("x"),
            json!(5),
        ] {
            let response = ServerResponse::from_json(1, malformed.clone());
            let error = endpoint
                .parse_response_with_config(&response, &config)
                .expect_err("malformed TGI output must not be a contentless success");
            assert!(
                matches!(
                    error,
                    crate::endpoints::models::EndpointError::InvalidResponse(_)
                ),
                "unexpected error for {malformed}: {error}"
            );
        }

        for contentless in [json!(null), json!({}), json!([{}])] {
            let response = ServerResponse::from_json(1, contentless);
            assert_eq!(
                endpoint
                    .parse_response_with_config(&response, &config)
                    .unwrap(),
                None
            );
        }
    }

    #[test]
    fn with_config_streaming_false_reads_generated_text() {
        let endpoint = HuggingFaceGenerateEndpoint;
        let response = ServerResponse::from_json(1, json!({"generated_text": "full text"}));
        let config = EndpointConfig {
            streaming: false,
            ..Default::default()
        };
        let parsed = endpoint
            .parse_response_with_config(&response, &config)
            .unwrap()
            .expect("non-streaming response should parse");
        assert_eq!(
            parsed.data,
            Some(ResponseData::Text {
                text: "full text".to_string()
            })
        );
    }
}
