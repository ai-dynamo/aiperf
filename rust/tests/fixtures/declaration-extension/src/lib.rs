// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External rlib fixture used to prove declaration retention under optimized LTO.

use aiperf_core::endpoints::{
    DeclarationOrigin, EffectiveEndpointConfig, EndpointDescriptor, EndpointDescriptorProvider,
    EndpointFactory, EndpointFactoryBindings, EndpointRegistration, EndpointRegistryBuilder,
    EndpointRegistryError, Modality, OllamaEmbedFactory, PreparedEndpoint, TokenContextPolicy,
    apply_endpoint_bundle,
};

/// Package handle applying this fixture's endpoint registration.
#[derive(Clone, Copy, Debug, Default)]
pub struct RetentionFixtureEndpoints;

/// Private marker selecting this fixture's endpoint registration.
struct RetentionFixtureEndpointsMarker;

impl RetentionFixtureEndpoints {
    /// Apply this fixture's endpoint registration to `builder`.
    pub fn apply(
        builder: &mut EndpointRegistryBuilder,
        bindings: &EndpointFactoryBindings,
    ) -> Result<(), EndpointRegistryError> {
        apply_endpoint_bundle::<RetentionFixtureEndpointsMarker>(builder, bindings)
    }
}

#[derive(Debug)]
pub struct RetentionFixtureFactory;

static RETENTION_FIXTURE_FACTORY_DESCRIPTOR: EndpointDescriptor = EndpointDescriptor {
    id: "retention_fixture",
    aliases: &[],
    description: "External declaration retention fixture",
    endpoint_path: Some("/v1/retention-fixture"),
    streaming_path: None,
    supports_streaming: false,
    produces_tokens: false,
    tokenizes_input: true,
    requires_raw_token_ids: false,
    token_context_policy: TokenContextPolicy::None,
    requires_form_data: false,
    requires_polling: false,
    requires_inline_media: false,
    input_modalities: &[Modality::Text],
    output_modalities: &[Modality::Embeddings],
    metrics_title: "Retention Fixture Metrics",
    service_kind: "fixture",
    consumes_system_message: false,
    supports_cache_bust: false,
    test_only: true,
};

impl EndpointFactory for RetentionFixtureFactory {
    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> aiperf_core::endpoints::models::EndpointResult<Box<dyn PreparedEndpoint>> {
        OllamaEmbedFactory.prepare(config)
    }

    fn descriptor(&self) -> &'static EndpointDescriptor {
        &RETENTION_FIXTURE_FACTORY_DESCRIPTOR
    }
}

impl EndpointDescriptorProvider for RetentionFixtureFactory {
    fn endpoint_descriptor(&self) -> &'static EndpointDescriptor {
        &RETENTION_FIXTURE_FACTORY_DESCRIPTOR
    }
}

aiperf_core::register_endpoint!(EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<RetentionFixtureEndpointsMarker>(),
    origin: DeclarationOrigin {
        module: module_path!(),
        implementation: "RetentionFixtureFactory",
    },
    descriptor: &RETENTION_FIXTURE_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(RetentionFixtureFactory),
});
