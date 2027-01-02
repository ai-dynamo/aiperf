// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::endpoints::contract::{
    first_text, merge_prepared_endpoint_and_turn_extra, prepared_effective_model,
    prepared_require_last_turn,
};

/// OpenAI-compatible image generation endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct ImageGenerationEndpoint;

static IMAGE_GENERATION_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "image_generation",
        aliases: &[],
        description: "OpenAI-compatible image generation API",
        endpoint_path: Some("/v1/images/generations"),
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: false,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[crate::endpoints::Modality::Text],
        output_modalities: &[crate::endpoints::Modality::Image],
        metrics_title: "Image Generation Metrics",
        service_kind: "image_generation",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl Endpoint for ImageGenerationEndpoint {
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
        parse_image_response(response, true)
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &IMAGE_GENERATION_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for ImageGenerationEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &IMAGE_GENERATION_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "ImageGenerationEndpoint",
    },
    descriptor: &IMAGE_GENERATION_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::ImageGeneration),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            ImageGenerationEndpoint,
            crate::endpoints::EndpointType::ImageGeneration
        )
    ),
});

impl PreparedEndpointBehavior for ImageGenerationEndpoint {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        let turn = prepared_require_last_turn(
            request,
            "Image generation endpoint requires at least one turn",
        )?;
        let prompt = first_text(turn).ok_or_else(|| {
            EndpointError::InvalidRequest("Image generation endpoint requires a text prompt".into())
        })?;
        // Take the map out of the `json!` value rather than cloning it; the
        // shape is an object by construction and the clone copied every field
        // of the body on each dispatch.
        let built = json!({
            "prompt": prompt,
            "model": prepared_effective_model(request, turn),
            "response_format": "b64_json",
            "n": 1
        });
        let mut payload = crate::endpoints::contract::object_literal(built);
        if config.streaming {
            payload.insert("stream".into(), Value::Bool(true));
        }
        merge_prepared_endpoint_and_turn_extra(&mut payload, request, config);
        Ok(BodyPlan::from_object(&payload)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_generation_data_is_an_invalid_response_not_zero_image_success() {
        for malformed in [
            json!("not an object"),
            json!({"error":{"message":"failed"}}),
            json!({"data":null}),
            json!({"data":"not an array"}),
            json!({"data":["not an object"]}),
            json!({"data":[{}]}),
            json!({"data":[{"url":null,"b64_json":null}]}),
            json!({"data":[{"url":1}]}),
            json!({"data":[{"url":""}]}),
            json!({"data":[{"b64_json":""}]}),
            json!({"b64_json":null}),
        ] {
            let response = ServerResponse::from_json(1, malformed.clone());
            assert!(
                ImageGenerationEndpoint.parse_response(&response).is_err(),
                "malformed response must fail closed: {malformed}"
            );
        }
    }

    #[test]
    fn valid_generation_empty_usage_and_image_items_remain_accepted() {
        for valid in [
            json!({"data":[]}),
            json!({"usage":{"total_tokens":1}}),
            json!({"data":[{"url":"https://example.com/image.png"}]}),
            json!({"data":[{"b64_json":"aW1hZ2U="}]}),
            json!({"b64_json":"aW1hZ2U=","partial_image_index":0}),
        ] {
            let response = ServerResponse::from_json(1, valid.clone());
            assert!(
                ImageGenerationEndpoint.parse_response(&response).is_ok(),
                "valid response must remain accepted: {valid}"
            );
        }
    }
}
