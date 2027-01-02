// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Runner-v2-only factory for KServe V1 predict payloads.
#[derive(Clone, Copy, Debug, Default)]
pub struct KServeV1PredictFactory;

static KSERVE_V1_PREDICT_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "kserve_v1_predict",
        aliases: &[],
        description: "KServe V1 instances/predictions inference protocol",
        endpoint_path: Some("/v1/models/{model_name}:predict"),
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
        output_modalities: &[
            crate::endpoints::Modality::Tokens,
            crate::endpoints::Modality::Embeddings,
            crate::endpoints::Modality::Rankings,
        ],
        metrics_title: "KServe V1 Metrics",
        service_kind: "kserve",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl EndpointFactory for KServeV1PredictFactory {
    fn validate_config(&self, config: &mut RawEndpointConfig) -> EndpointResult<()> {
        validate_selector_values(config)
    }

    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        let behavior = V1PredictBehavior::prepare(config.as_raw())?;
        Ok(Box::new(PreparedKServeEndpoint::new(config, behavior)?))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &KSERVE_V1_PREDICT_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for KServeV1PredictFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &KSERVE_V1_PREDICT_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "KServeV1PredictFactory",
    },
    descriptor: &KSERVE_V1_PREDICT_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(KServeV1PredictFactory),
});
