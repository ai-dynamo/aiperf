// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::endpoints::config::EndpointConfig;
use crate::endpoints::contract::{
    has_unsupported_embeddings_max_tokens, merge_prepared_endpoint_and_turn_extra,
    prepared_effective_model, prepared_single_turn,
};
use crate::endpoints::openai::chat_fallback_readiness_policy;
use crate::endpoints::registry::ReadinessPolicy;

fn nonempty_images(turn: &crate::endpoints::models::Turn) -> impl Iterator<Item = &String> {
    turn.images
        .iter()
        .flat_map(|image| image.contents.iter())
        .filter(|content| !content.is_empty())
}

/// NVIDIA NIM multimodal embeddings endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct NimEmbeddingsEndpoint;

static NIM_EMBEDDINGS_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "nim_embeddings",
        aliases: &[],
        description: "NVIDIA NIM multimodal embeddings API",
        endpoint_path: Some("/v1/embeddings"),
        streaming_path: None,
        supports_streaming: false,
        produces_tokens: false,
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
        output_modalities: &[crate::endpoints::Modality::Embeddings],
        metrics_title: "NIM Embeddings Metrics",
        service_kind: "embeddings",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl Endpoint for NimEmbeddingsEndpoint {
    fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan> {
        format_legacy_payload(self, request_info)
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_embeddings_response(response, true)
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

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        let mut inputs = crate::endpoints::extraction::extract_inputs(body, &self.part_types());
        // This wire format cannot recover authored image modality. Only the
        // prepared typed-input evidence may establish image-count authority.
        inputs.image_count = 0;
        inputs.owns_image_count = false;
        inputs
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &NIM_EMBEDDINGS_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for NimEmbeddingsEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &NIM_EMBEDDINGS_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "NimEmbeddingsEndpoint",
    },
    descriptor: &NIM_EMBEDDINGS_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::NimEmbeddings),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            NimEmbeddingsEndpoint,
            crate::endpoints::EndpointType::NimEmbeddings
        )
    ),
});

impl PreparedEndpointBehavior for NimEmbeddingsEndpoint {
    fn graph_input_consumption(&self) -> Option<crate::endpoints::registry::GraphInputConsumption> {
        Some(crate::endpoints::registry::GraphInputConsumption::AllImagesCurrentTexts)
    }

    fn prepared_image_count(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> Option<u32> {
        let turn =
            prepared_single_turn(request, "Embeddings endpoint only supports one turn").ok()?;
        // An authored input override replaces the formatter's typed media. The
        // resulting string array cannot establish its original modality.
        if config
            .extra
            .as_ref()
            .is_some_and(|extra| extra.contains_key("input"))
            || turn
                .extra_body
                .as_ref()
                .is_some_and(|extra| extra.contains_key("input"))
        {
            return None;
        }
        nonempty_images(turn).count().try_into().ok()
    }

    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        let turn = prepared_single_turn(request, "Embeddings endpoint only supports one turn")?;
        if has_unsupported_embeddings_max_tokens(turn) {
            tracing::error!("Max_tokens is provided but is not supported for embeddings.");
        }
        let texts = turn_texts(turn);
        let images = nonempty_images(turn).cloned().collect::<Vec<_>>();
        let inputs = match (texts.is_empty(), images.is_empty()) {
            (false, false) => {
                if texts.len() != images.len() {
                    return Err(EndpointError::InvalidRequest(format!(
                        "when both texts and images are provided, they must have the same length; got {} texts and {} images",
                        texts.len(),
                        images.len()
                    )));
                }
                texts
                    .into_iter()
                    .zip(images)
                    .map(|(text, image)| format!("{text} {image}"))
                    .collect()
            }
            (true, false) => images,
            _ => texts,
        };
        let mut payload = Map::new();
        payload.insert(
            "model".into(),
            Value::String(prepared_effective_model(request, turn)),
        );
        payload.insert(
            "input".into(),
            Value::Array(inputs.into_iter().map(Value::String).collect()),
        );
        merge_prepared_endpoint_and_turn_extra(&mut payload, request, config);
        Ok(BodyPlan::from_object(&payload)?)
    }
}
