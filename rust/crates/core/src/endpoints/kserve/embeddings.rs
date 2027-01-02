// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// V2-only factory for KServe's OpenAI-compatible embeddings route.
#[derive(Clone, Copy, Debug, Default)]
pub struct KServeEmbeddingsFactory;

static KSERVE_EMBEDDINGS_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "kserve_embeddings",
        aliases: &[],
        description: "KServe OpenAI-compatible Embeddings API",
        endpoint_path: Some("/openai/v1/embeddings"),
        streaming_path: None,
        supports_streaming: false,
        produces_tokens: false,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[crate::endpoints::Modality::Text],
        output_modalities: &[crate::endpoints::Modality::Embeddings],
        metrics_title: "Embeddings Metrics",
        service_kind: "kserve",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl EndpointFactory for KServeEmbeddingsFactory {
    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        prepare_alias(
            EmbeddingsEndpoint,
            EndpointType::Embeddings,
            "/openai/v1/models",
            config,
        )
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &KSERVE_EMBEDDINGS_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for KServeEmbeddingsFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &KSERVE_EMBEDDINGS_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "KServeEmbeddingsFactory",
    },
    descriptor: &KSERVE_EMBEDDINGS_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(KServeEmbeddingsFactory),
});
