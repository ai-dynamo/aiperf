// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::endpoints::contract::{
    has_unsupported_embeddings_max_tokens, merge_extra, prepared_effective_model,
};

/// OpenAI Embeddings endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct EmbeddingsEndpoint;

static EMBEDDINGS_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "embeddings",
        aliases: &[],
        description: "OpenAI-compatible Embeddings API",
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
        input_modalities: &[crate::endpoints::Modality::Text],
        output_modalities: &[crate::endpoints::Modality::Embeddings],
        metrics_title: "Embeddings Metrics",
        service_kind: "embeddings",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl Endpoint for EmbeddingsEndpoint {
    fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan> {
        format_legacy_payload(self, request_info)
    }

    fn readiness_policy(
        &self,
        config: &EndpointConfig,
        model: &str,
    ) -> EndpointResult<ReadinessPolicy> {
        openai_readiness_policy(
            config,
            model,
            PreparedReadinessRequest {
                method: ReadinessMethod::Post,
                path: config.path.as_deref().unwrap_or("/v1/embeddings").into(),
                headers: self.format_headers(config)?,
                body: Some(json!({"input": "Lo", "model": model})),
                success: ReadinessSuccess::NonServerError,
            },
        )
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_embeddings_response(response, true)
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &EMBEDDINGS_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for EmbeddingsEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &EMBEDDINGS_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "EmbeddingsEndpoint",
    },
    descriptor: &EMBEDDINGS_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::Embeddings),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            EmbeddingsEndpoint,
            crate::endpoints::EndpointType::Embeddings
        )
    ),
});

impl PreparedEndpointBehavior for EmbeddingsEndpoint {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        endpoint: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        if request.turns().len() != 1 {
            return Err(EndpointError::InvalidRequest(
                "Embeddings endpoint only supports one turn".into(),
            ));
        }
        let turn = &request.turns()[0];
        if has_unsupported_embeddings_max_tokens(turn) {
            tracing::error!("Max_tokens is provided but is not supported for embeddings.");
        }
        let mut payload = Map::new();
        payload.insert(
            "model".into(),
            Value::String(prepared_effective_model(request, turn)),
        );
        payload.insert(
            "input".into(),
            Value::Array(turn_texts(turn).into_iter().map(Value::String).collect()),
        );
        merge_extra(&mut payload, endpoint.extra.as_ref());
        merge_extra(&mut payload, turn.extra_body.as_ref());
        Ok(BodyPlan::from_object(&payload)?)
    }
}
