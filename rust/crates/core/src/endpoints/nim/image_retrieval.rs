// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::cpython_compat::repr::value_is_truthy;
use crate::endpoints::config::EndpointConfig;
use crate::endpoints::contract::{merge_prepared_endpoint_and_turn_extra, prepared_single_turn};
use crate::endpoints::openai::chat_fallback_readiness_policy;
use crate::endpoints::registry::ReadinessPolicy;

/// NVIDIA NIM image retrieval endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct ImageRetrievalEndpoint;

static IMAGE_RETRIEVAL_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "image_retrieval",
        aliases: &[],
        description: "NVIDIA NIM image retrieval API",
        endpoint_path: Some("/v1/infer"),
        streaming_path: None,
        supports_streaming: false,
        produces_tokens: false,
        tokenizes_input: false,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: true,
        // Synthetic turns always carry the text prompt leg alongside generated
        // images; the payload consumes the image leg. Declared modalities describe
        // the accepted synthetic input surface, not the wire form. This
        // declaration also governs the kserve v1 infer path alias (/v1/infer).
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Image,
        ],
        output_modalities: &[crate::endpoints::Modality::Rankings],
        metrics_title: "Image Retrieval Metrics",
        service_kind: "image_retrieval",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl Endpoint for ImageRetrievalEndpoint {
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
        let Some(object) = response.json.as_ref().and_then(Value::as_object) else {
            return Ok(None);
        };
        // The oracle guards with `if not data: return None` and otherwise
        // carries the value through untouched, so a truthy non-array (an
        // object, a non-empty string, a non-zero number) is data too.
        let data = object
            .get("data")
            .filter(|data| value_is_truthy(data))
            .cloned();
        Ok(data.map(|data| ParsedResponse {
            perf_ns: response.perf_ns,
            data: Some(ResponseData::ImageRetrieval { data }),
            usage: None,
            sources: None,
            ..Default::default()
        }))
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        // A body without this dialect's `input` array was never walked, so it
        // establishes nothing — reporting an exact zero for it would let a caller
        // skip its own accounting on a body no one inspected.
        let Some(items) = body.get("input").and_then(Value::as_array) else {
            return ExtractedPayload::default();
        };
        ExtractedPayload {
            image_count: items
                .iter()
                .filter(|item| item.get("type").and_then(Value::as_str) == Some("image_url"))
                .count() as u32,
            // Counted straight off the array this dialect posts, so an empty
            // `input` is an exact zero rather than an absent answer.
            owns_image_count: true,
            ..ExtractedPayload::default()
        }
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &IMAGE_RETRIEVAL_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for ImageRetrievalEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &IMAGE_RETRIEVAL_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "ImageRetrievalEndpoint",
    },
    descriptor: &IMAGE_RETRIEVAL_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::ImageRetrieval),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            ImageRetrievalEndpoint,
            crate::endpoints::EndpointType::ImageRetrieval
        )
    ),
});

impl PreparedEndpointBehavior for ImageRetrievalEndpoint {
    fn graph_input_consumption(&self) -> Option<crate::endpoints::registry::GraphInputConsumption> {
        Some(crate::endpoints::registry::GraphInputConsumption::AllImages)
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        let turn =
            prepared_single_turn(request, "Image Retrieval endpoint only supports one turn")?;
        // The oracle warns and still builds the payload when `max_tokens` is
        // set; its `if turn.max_tokens:` guard makes an explicit zero silent.
        if turn.max_tokens.is_some_and(|max_tokens| max_tokens != 0) {
            tracing::warn!("Max_tokens is provided but is not supported for Image Retrieval.");
        }
        if turn.images.is_empty() {
            return Err(EndpointError::InvalidRequest(
                "Image Retrieval request requires at least one image".into(),
            ));
        }
        let input = turn
            .images
            .iter()
            .flat_map(|image| image.contents.iter())
            .filter(|content| !content.is_empty())
            .map(|content| json!({"type":"image_url", "url":content}))
            .collect::<Vec<_>>();
        if input.is_empty() {
            return Err(EndpointError::InvalidRequest(
                "no valid image content found; all images have empty contents".into(),
            ));
        }
        let mut payload = Map::new();
        payload.insert("input".into(), Value::Array(input));
        merge_prepared_endpoint_and_turn_extra(&mut payload, request, config);
        Ok(BodyPlan::from_object(&payload)?)
    }
}
