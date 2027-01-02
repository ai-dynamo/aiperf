// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value, json};

use crate::endpoints::config::{EndpointConfig, RawEndpointConfig};
use crate::endpoints::contract::{
    Endpoint, append_string_list, merge_prepared_endpoint_and_turn_extra, prepared_effective_model,
    prepared_require_last_turn,
};
use crate::endpoints::models::{
    EndpointResult, ExtractedPayload, ParsedResponse, RequestInfo, ResponseData, ServerResponse,
};
use crate::endpoints::openai::{chat_fallback_readiness_policy, turn_texts};
use crate::endpoints::registry::{
    PreparedEndpointBehavior, PreparedRequest, ReadinessPolicy, format_legacy_payload,
};
use crate::segment_store::body_plan::BodyPlan;

/// SOLIDO retrieval-augmented generation endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct SolidoRagEndpoint;

static SOLIDO_RAG_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "solido_rag",
        aliases: &[],
        description: "SOLIDO retrieval-augmented generation API",
        endpoint_path: Some("/rag/api/prompt"),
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
        metrics_title: "SOLIDO RAG Metrics",
        service_kind: "llm",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl Endpoint for SolidoRagEndpoint {
    fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan> {
        format_legacy_payload(self, request_info)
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

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        let Some(object) = response.json.as_ref().and_then(Value::as_object) else {
            return Ok(None);
        };
        let Some(content) = object
            .get("content")
            .and_then(Value::as_str)
            .filter(|content| !content.is_empty())
        else {
            return Ok(None);
        };
        Ok(Some(ParsedResponse {
            perf_ns: response.perf_ns,
            data: Some(ResponseData::Text {
                text: content.to_string(),
            }),
            usage: None,
            sources: object
                .get("sources")
                .cloned()
                .filter(|sources| !sources.is_null()),
            ..Default::default()
        }))
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        let mut extracted = ExtractedPayload::default();
        append_string_list(body.get("query"), &mut extracted.texts);
        extracted
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &SOLIDO_RAG_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for SolidoRagEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &SOLIDO_RAG_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "SolidoRagEndpoint",
    },
    descriptor: &SOLIDO_RAG_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::SolidoRag),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            SolidoRagEndpoint,
            crate::endpoints::EndpointType::SolidoRag
        )
    ),
});

impl PreparedEndpointBehavior for SolidoRagEndpoint {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        let turn =
            prepared_require_last_turn(request, "SOLIDO endpoint requires at least one turn")?;
        // Take the map out of the `json!` value rather than cloning it; the
        // shape is an object by construction and the clone copied every query
        // string on each dispatch.
        let built = json!({
            "query": turn_texts(turn),
            "filters": {"family":"Solido", "tool":"SDE"},
            "inference_model": prepared_effective_model(request, turn)
        });
        let mut payload = crate::endpoints::contract::object_literal(built);
        merge_prepared_endpoint_and_turn_extra(&mut payload, request, config);
        Ok(BodyPlan::from_object(&payload)?)
    }
}
