// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Protocol-v2 Riva entity-analysis endpoint factory.
#[derive(Clone, Copy, Debug, Default)]
pub struct RivaAnalyzeEntitiesFactory;

static RIVA_ANALYZE_ENTITIES_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "riva_analyze_entities",
        aliases: &[],
        description: "NVIDIA Riva named-entity analysis",
        endpoint_path: None,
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
        output_modalities: &[crate::endpoints::Modality::Text],
        metrics_title: "Riva Analyze Entities Metrics",
        service_kind: "riva",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl EndpointFactory for RivaAnalyzeEntitiesFactory {
    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        let behavior = AnalyzeEntitiesBehavior::prepare(config.as_raw())?;
        Ok(Box::new(PreparedRivaEndpoint::new(
            config,
            Box::new(behavior),
        )?))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &RIVA_ANALYZE_ENTITIES_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for RivaAnalyzeEntitiesFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &RIVA_ANALYZE_ENTITIES_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "RivaAnalyzeEntitiesFactory",
    },
    descriptor: &RIVA_ANALYZE_ENTITIES_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(RivaAnalyzeEntitiesFactory),
});
