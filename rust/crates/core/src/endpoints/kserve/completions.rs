// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// V2-only factory for KServe's OpenAI-compatible completions route.
#[derive(Clone, Copy, Debug, Default)]
pub struct KServeCompletionsFactory;

static KSERVE_COMPLETIONS_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "kserve_completions",
        aliases: &[],
        description: "KServe OpenAI-compatible Completions API",
        endpoint_path: Some("/openai/v1/completions"),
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
        service_kind: "kserve",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl EndpointFactory for KServeCompletionsFactory {
    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        prepare_alias(
            CompletionsEndpoint,
            EndpointType::Completions,
            "/openai/v1/models",
            config,
        )
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &KSERVE_COMPLETIONS_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for KServeCompletionsFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &KSERVE_COMPLETIONS_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "KServeCompletionsFactory",
    },
    descriptor: &KSERVE_COMPLETIONS_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(KServeCompletionsFactory),
});
