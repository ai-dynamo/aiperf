// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::endpoints::openai::chat_fallback_readiness_policy;
use crate::model::exchange::headers::HeaderList;

/// Raw request passthrough with JMESPath-first response auto-detection.
#[derive(Debug, Clone, Copy, Default)]
pub struct RawEndpoint;

/// Startup factory that compiles a raw endpoint's response selector once per worker/profile.
#[derive(Debug, Clone, Copy, Default)]
pub struct RawEndpointFactory;

impl Endpoint for RawEndpoint {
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
        // The oracle has no canned readiness payload for raw passthrough, so it
        // warns and sends the chat-compatible probe. Declaring the fallback here
        // keeps orchestration free of implicit substitution.
        chat_fallback_readiness_policy(
            config,
            model,
            self.format_headers(config)?,
            self.descriptor().id,
        )
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_flexible_response(response, None, MissingSelectorPolicy::Fallback)
    }

    fn parse_response_with_config(
        &self,
        response: &ServerResponse,
        config: &EndpointConfig,
    ) -> EndpointResult<Option<ParsedResponse>> {
        parse_flexible_response(
            response,
            response_field(config),
            MissingSelectorPolicy::Fallback,
        )
    }
}

impl PreparedEndpointBehavior for RawEndpoint {
    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        _config: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        let payload = request
            .turns()
            .last()
            .and_then(|turn| turn.raw_payload.clone())
            .ok_or_else(|| {
                EndpointError::InvalidRequest(
                    "raw endpoint requires raw_payload on the dispatching turn".into(),
                )
            })?;
        // Body plans splice named object fields, so raw scalar and array bodies
        // cannot be represented.
        let object = payload.as_object().ok_or_else(|| {
            EndpointError::InvalidRequest("endpoint body must be a JSON object".into())
        })?;
        Ok(BodyPlan::from_object(object)?)
    }
}

static RAW_ENDPOINT_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "raw",
        aliases: &[],
        description: "Raw JSON passthrough endpoint",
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

impl EndpointFactory for RawEndpointFactory {
    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        let selector = PreparedSelector::compile(response_field_raw(config.as_raw()));
        let legacy_config = EndpointConfig::from_raw(EndpointType::Raw, config.to_raw());
        let headers = RawEndpoint.format_headers(&legacy_config)?;
        Ok(Box::new(PreparedRawEndpoint {
            config,
            legacy_config,
            headers,
            selector,
        }))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &RAW_ENDPOINT_FACTORY_DESCRIPTOR
    }

    fn legacy_endpoint(&self) -> Option<std::sync::Arc<dyn crate::endpoints::Endpoint>> {
        Some(std::sync::Arc::new(RawEndpoint))
    }
}

impl crate::endpoints::EndpointDescriptorProvider for RawEndpointFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &RAW_ENDPOINT_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for RawEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &RAW_ENDPOINT_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "RawEndpointFactory",
    },
    descriptor: &RAW_ENDPOINT_FACTORY_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::Raw),
    register: |builder, _| builder.register_factory(RawEndpointFactory),
});

#[derive(Debug)]
struct PreparedRawEndpoint {
    config: EffectiveEndpointConfig,
    legacy_config: EndpointConfig,
    headers: HeaderList,
    selector: PreparedSelector,
}

impl PreparedEndpoint for PreparedRawEndpoint {
    fn config(&self) -> &EffectiveEndpointConfig {
        &self.config
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        RawEndpoint.format_prepared_payload(request, self.config.as_raw())
    }

    fn precomputable_body(&self) -> bool {
        // Raw passthrough splices the dispatching turn's authored `raw_payload`;
        // its body is not derivable from static-context turns at bind.
        false
    }

    fn headers(&self) -> &HeaderList {
        &self.headers
    }

    fn readiness_policy(&self, model: &str) -> EndpointResult<ReadinessPolicy> {
        RawEndpoint.readiness_policy(&self.legacy_config, model)
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_flexible_response_prepared(response, &self.selector, MissingSelectorPolicy::Fallback)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        RawEndpoint.extract_payload_inputs(body)
    }

    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        RawEndpoint.build_assistant_turn(record)
    }

    fn captures_assistant_turn(&self) -> bool {
        RawEndpoint.captures_assistant_turn()
    }
}
