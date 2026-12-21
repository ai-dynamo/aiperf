// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Protocol-v2 Riva ASR endpoint factory.
#[derive(Clone, Copy, Debug, Default)]
pub struct RivaAsrFactory;

static RIVA_ASR_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "riva_asr",
        aliases: &[],
        description: "NVIDIA Riva automatic speech recognition",
        endpoint_path: None,
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: false,
        tokenizes_input: false,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        // Synthetic turns always carry the text prompt leg alongside generated
        // audio; the payload consumes the audio leg. Declared modalities describe
        // the accepted synthetic input surface, not the wire form.
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Audio,
        ],
        output_modalities: &[crate::endpoints::Modality::Text],
        metrics_title: "Riva ASR Metrics",
        service_kind: "riva",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl EndpointFactory for RivaAsrFactory {
    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        let behavior = AsrBehavior::prepare(config.as_raw())?;
        Ok(Box::new(PreparedRivaEndpoint::new(
            config,
            Box::new(behavior),
        )?))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &RIVA_ASR_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for RivaAsrFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &RIVA_ASR_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "RivaAsrFactory",
    },
    descriptor: &RIVA_ASR_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(RivaAsrFactory),
});
