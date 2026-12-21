// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::endpoints::openai::chat_fallback_readiness_policy;
use crate::model::exchange::headers::HeaderList;

/// Jinja-compatible JSON request template with optional JMESPath response selection.
#[derive(Debug, Clone, Copy, Default)]
pub struct TemplateEndpoint;

/// Startup factory that compiles template and response selector state once per worker/profile.
#[derive(Debug, Clone, Copy, Default)]
pub struct TemplateEndpointFactory;

impl Endpoint for TemplateEndpoint {
    fn descriptor(&self) -> &'static EndpointDescriptor {
        <Self as crate::endpoints::EndpointDescriptorProvider>::endpoint_descriptor(self)
    }

    fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan> {
        format_legacy_payload(self, request_info)
    }

    fn readiness_policy(
        &self,
        config: &EndpointConfig,
        model: &str,
    ) -> EndpointResult<ReadinessPolicy> {
        // The oracle has no canned readiness payload for a user-authored
        // template, so it warns and sends the chat-compatible probe. Declaring
        // the fallback here keeps orchestration free of implicit substitution.
        chat_fallback_readiness_policy(
            config,
            model,
            self.format_headers(config)?,
            self.descriptor().id,
        )
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_flexible_response(response, None, MissingSelectorPolicy::Fail)
    }

    fn parse_response_with_config(
        &self,
        response: &ServerResponse,
        config: &EndpointConfig,
    ) -> EndpointResult<Option<ParsedResponse>> {
        let field = response_field(config).filter(|field| *field != "text");
        parse_flexible_response(response, field, MissingSelectorPolicy::Fail)
    }
}

impl PreparedEndpointBehavior for TemplateEndpoint {
    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        let (source, legacy_extra_config) = template_source(config)?;
        let environment = payload_template_environment(source)?;
        render_template_payload(&environment, request, config, legacy_extra_config)
    }
}

static TEMPLATE_ENDPOINT_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "template",
        aliases: &[],
        description: "Minijinja JSON-template endpoint",
        endpoint_path: None,
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: true,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Image,
            crate::endpoints::Modality::Audio,
            crate::endpoints::Modality::Video,
        ],
        output_modalities: &[crate::endpoints::Modality::Tokens],
        metrics_title: "LLM Metrics",
        service_kind: "llm",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl EndpointFactory for TemplateEndpointFactory {
    fn validate_config(&self, config: &mut RawEndpointConfig) -> EndpointResult<()> {
        template_source(config).map(|_| ())
    }

    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        let (source, legacy_extra_config) = template_source(config.as_raw())?;
        let environment = payload_template_environment(source)?;
        let selector = PreparedSelector::compile(
            response_field_raw(config.as_raw()).filter(|field| *field != "text"),
        );
        let legacy_config = EndpointConfig::from_raw(EndpointType::Template, config.to_raw());
        let headers = TemplateEndpoint.format_headers(&legacy_config)?;
        Ok(Box::new(PreparedTemplateEndpoint {
            config,
            legacy_config,
            headers,
            environment,
            selector,
            legacy_extra_config,
        }))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &TEMPLATE_ENDPOINT_FACTORY_DESCRIPTOR
    }

    fn legacy_endpoint(&self) -> Option<std::sync::Arc<dyn crate::endpoints::Endpoint>> {
        Some(std::sync::Arc::new(TemplateEndpoint))
    }
}

impl crate::endpoints::EndpointDescriptorProvider for TemplateEndpointFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &TEMPLATE_ENDPOINT_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for TemplateEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &TEMPLATE_ENDPOINT_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "TemplateEndpointFactory",
    },
    descriptor: &TEMPLATE_ENDPOINT_FACTORY_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::Template),
    register: |builder, _| builder.register_factory(TemplateEndpointFactory),
});

#[derive(Debug)]
struct PreparedTemplateEndpoint {
    config: EffectiveEndpointConfig,
    legacy_config: EndpointConfig,
    headers: HeaderList,
    environment: Environment<'static>,
    selector: PreparedSelector,
    legacy_extra_config: bool,
}

impl PreparedEndpoint for PreparedTemplateEndpoint {
    fn config(&self) -> &EffectiveEndpointConfig {
        &self.config
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        render_template_payload(
            &self.environment,
            request,
            self.config.as_raw(),
            self.legacy_extra_config,
        )
    }

    fn compile_body_program(
        &self,
        _request: &PreparedRequest<'_>,
    ) -> EndpointResult<crate::endpoints::registry::PreparedBodyCompilation> {
        // Templates can inspect every turn and request metadata, not just a
        // prompt array. Keep that complete view on the live formatter path.
        Ok(crate::endpoints::registry::PreparedBodyCompilation::Dispatch)
    }

    fn precomputable_body(&self) -> bool {
        // The Jinja template can reference per-dispatch identity (`x_request_id`,
        // `x_correlation_id`) the cache does not capture, so it must render live.
        false
    }

    fn headers(&self) -> &HeaderList {
        &self.headers
    }

    fn readiness_policy(&self, model: &str) -> EndpointResult<ReadinessPolicy> {
        TemplateEndpoint.readiness_policy(&self.legacy_config, model)
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_flexible_response_prepared(response, &self.selector, MissingSelectorPolicy::Fail)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        TemplateEndpoint.extract_payload_inputs(body)
    }

    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        TemplateEndpoint.build_assistant_turn(record)
    }

    fn captures_assistant_turn(&self) -> bool {
        TemplateEndpoint.captures_assistant_turn()
    }
}
