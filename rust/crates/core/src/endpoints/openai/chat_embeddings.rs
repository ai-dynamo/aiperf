// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Chat-shaped embeddings endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChatEmbeddingsEndpoint;

static CHAT_EMBEDDINGS_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "chat_embeddings",
        aliases: &[],
        description: "Chat-shaped embeddings API",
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
        metrics_title: "Embeddings Metrics",
        service_kind: "embeddings",
        consumes_system_message: true,
        supports_cache_bust: false,
        test_only: false,
    };

impl Endpoint for ChatEmbeddingsEndpoint {
    fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan> {
        format_legacy_payload(self, request_info)
    }
    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_embeddings_response(response, false)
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

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &CHAT_EMBEDDINGS_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for ChatEmbeddingsEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &CHAT_EMBEDDINGS_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "ChatEmbeddingsEndpoint",
    },
    descriptor: &CHAT_EMBEDDINGS_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::ChatEmbeddings),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            ChatEmbeddingsEndpoint,
            crate::endpoints::EndpointType::ChatEmbeddings
        )
    ),
});

impl PreparedEndpointBehavior for ChatEmbeddingsEndpoint {
    fn output_token_field(&self, config: &RawEndpointConfig) -> Option<&'static str> {
        ChatEndpoint.output_token_field(config)
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        ChatEndpoint.format_prepared_payload(request, config)
    }

    fn renders_all_turns(&self) -> bool {
        true
    }

    fn splices_lowered_wires(&self) -> bool {
        true
    }
}
