// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Ollama Embed API (`POST /api/embed`).

use crate::model::exchange::headers::HeaderList;

use serde_json::{Map, Value};

use crate::endpoints::config::EffectiveEndpointConfig;
use crate::endpoints::contract::{
    bearer_headers, number_array, prepared_effective_model, prepared_single_turn,
};
use crate::endpoints::extraction::extract_payload;
use crate::endpoints::models::{
    EndpointError, EndpointResult, ExtractedPayload, ParsedResponse, RequestRecord, ResponseData,
    ServerResponse, Turn,
};
use crate::endpoints::registry::{
    EndpointFactory, PreparedEndpoint, PreparedReadinessRequest, PreparedRequest, ReadinessMethod,
    ReadinessPolicy, ReadinessSuccess,
};
use crate::segment_store::body_plan::BodyPlan;

/// Factory for the Ollama native Embed API.
#[derive(Clone, Copy, Debug, Default)]
pub struct OllamaEmbedFactory;

static OLLAMA_EMBED_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "ollama_embed",
        aliases: &[],
        description: "Ollama native Embed API",
        endpoint_path: Some("/api/embed"),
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

impl EndpointFactory for OllamaEmbedFactory {
    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        let headers = bearer_headers(config.as_raw())?;
        Ok(Box::new(PreparedOllamaEmbed { config, headers }))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &OLLAMA_EMBED_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for OllamaEmbedFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &OLLAMA_EMBED_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "OllamaEmbedFactory",
    },
    descriptor: &OLLAMA_EMBED_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(OllamaEmbedFactory),
});

#[derive(Debug)]
struct PreparedOllamaEmbed {
    config: EffectiveEndpointConfig,
    headers: HeaderList,
}

impl PreparedEndpoint for PreparedOllamaEmbed {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn config(&self) -> &EffectiveEndpointConfig {
        &self.config
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        let turn = prepared_single_turn(request, "ollama_embed is single-turn only")?;
        let mut payload = Map::new();
        payload.insert(
            "model".into(),
            Value::String(prepared_effective_model(request, turn)),
        );
        payload.insert(
            "input".into(),
            Value::Array(
                turn.texts
                    .iter()
                    .flat_map(|text| text.contents.iter())
                    .cloned()
                    .map(Value::String)
                    .collect(),
            ),
        );
        for (key, value) in self.config.as_raw().extra.iter().flatten() {
            payload.insert(key.clone(), value.clone());
        }
        for (key, value) in turn.extra_body.iter().flatten() {
            payload.insert(key.clone(), value.clone());
        }
        BodyPlan::from_object(&payload).map_err(EndpointError::from)
    }

    fn headers(&self) -> &HeaderList {
        &self.headers
    }

    fn readiness_policy(&self, _model: &str) -> EndpointResult<ReadinessPolicy> {
        Ok(ReadinessPolicy::Request(PreparedReadinessRequest {
            method: ReadinessMethod::Get,
            path: "/".to_string(),
            headers: self.headers.clone(),
            body: None,
            success: ReadinessSuccess::SuccessfulStatus,
        }))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_response(response)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        extract_payload(body)
    }

    fn build_assistant_turn(&self, _record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        Ok(None)
    }

    fn captures_assistant_turn(&self) -> bool {
        false
    }
}

fn parse_response(response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
    let payload = response
        .json
        .as_ref()
        .and_then(Value::as_object)
        .ok_or_else(|| {
            EndpointError::InvalidResponse("Ollama Embed response must be a JSON object".into())
        })?;
    let embeddings = payload
        .get("embeddings")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            EndpointError::InvalidResponse("Ollama Embed response must contain embeddings".into())
        })?
        .iter()
        .map(|vector| {
            number_array(vector)
                .filter(|values| values.iter().all(|value| value.is_finite()))
                .ok_or_else(|| {
                    EndpointError::InvalidResponse(
                        "Ollama Embed response embeddings must be finite numeric arrays".into(),
                    )
                })
        })
        .collect::<EndpointResult<Vec<_>>>()?;

    Ok(Some(ParsedResponse {
        perf_ns: response.perf_ns,
        data: Some(ResponseData::Embeddings {
            embeddings: embeddings.into_iter().map(Into::into).collect(),
        }),
        usage: None,
        sources: None,
        ..Default::default()
    }))
}
