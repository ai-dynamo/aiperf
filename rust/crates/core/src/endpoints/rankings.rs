// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value, json};

use crate::endpoints::config::{EndpointConfig, RawEndpointConfig};
use crate::endpoints::contract::{
    Endpoint, append_object_texts, append_string, append_string_list,
    merge_prepared_endpoint_and_turn_extra, prepared_effective_model, prepared_single_turn,
};
use crate::endpoints::models::{
    EndpointError, EndpointResult, ExtractedPayload, ParsedResponse, RequestInfo, ResponseData,
    ServerResponse,
};
use crate::endpoints::openai::chat_fallback_readiness_policy;
use crate::endpoints::registry::{
    PreparedEndpointBehavior, PreparedRequest, ReadinessPolicy, format_legacy_payload,
};
use crate::segment_store::body_plan::BodyPlan;

/// Provider dialect whose ranking request and response shapes this endpoint uses.
enum RankingFlavor {
    Nim,
    Cohere,
    HfTei,
}

fn format_rankings(
    flavor: RankingFlavor,
    request: &PreparedRequest<'_>,
    config: &RawEndpointConfig,
) -> EndpointResult<BodyPlan> {
    let turn = prepared_single_turn(request, "Rankings endpoint only supports one turn")?;
    // A rankings request carries no generation field, so an authored
    // `max_tokens` is accepted and ignored; say so instead of dropping it
    // silently.
    if let Some(max_tokens) = turn.max_tokens.filter(|max_tokens| *max_tokens != 0) {
        tracing::warn!(
            max_tokens,
            "max_tokens is provided but is not supported for rankings"
        );
    }
    let mut queries = Vec::new();
    let mut passages = Vec::new();
    for text in &turn.texts {
        match text.name.as_str() {
            "query" | "queries" => queries.extend(text.contents.iter().cloned()),
            "passages" => passages.extend(text.contents.iter().cloned()),
            _ => tracing::warn!(
                text_name = %text.name,
                "ignoring text with an unknown name; rankings expects 'query'/'queries' and 'passages'"
            ),
        }
    }
    let query = queries.first().ok_or_else(|| {
        EndpointError::InvalidRequest(
            "rankings request requires a text with name 'query' or 'queries'".into(),
        )
    })?;
    if queries.len() > 1 {
        tracing::warn!(
            query_count = queries.len(),
            "multiple query texts found; using the first one"
        );
    }
    if passages.is_empty() {
        tracing::warn!(
            "rankings request has a query but no passages to rank; add a text with name 'passages'"
        );
    }
    let model = prepared_effective_model(request, turn);
    // Take the object out of the `json!` value instead of cloning it: the
    // shapes above are objects by construction, and copying the map duplicated
    // every query/passage string on each dispatch.
    let built = match flavor {
        RankingFlavor::Nim => json!({
            "model": model,
            "query": {"text": query},
            "passages": passages.iter().map(|text| json!({"text": text})).collect::<Vec<_>>()
        }),
        RankingFlavor::Cohere => {
            json!({"model": model, "query": query, "documents": passages})
        }
        RankingFlavor::HfTei => json!({"query": query, "texts": passages}),
    };
    let mut payload = crate::endpoints::contract::object_literal(built);
    merge_prepared_endpoint_and_turn_extra(&mut payload, request, config);
    Ok(BodyPlan::from_object(&payload)?)
}

fn parse_rankings(
    flavor: RankingFlavor,
    response: &ServerResponse,
) -> EndpointResult<Option<ParsedResponse>> {
    let rankings = match flavor {
        RankingFlavor::HfTei if response.json.as_ref().is_some_and(Value::is_array) => response
            .json
            .as_ref()
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
        RankingFlavor::HfTei => response
            .json
            .as_ref()
            .and_then(Value::as_object)
            .and_then(|object| object.get("results"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
        RankingFlavor::Nim => response
            .json
            .as_ref()
            .and_then(Value::as_object)
            .and_then(|object| object.get("rankings"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
        RankingFlavor::Cohere => {
            // The oracle builds the whole list in one comprehension over
            // `r.get(...)` (cohere_rankings.py `extract_rankings`), so a single
            // non-object entry fails the entire extraction and the record is
            // an error. Dropping the entry and keeping the rest would record a
            // success the oracle never records. SGLang returns the same Cohere
            // rankings as a bare list with `score` rather than `relevance_score`;
            // only that list form skips entries with a missing or null score.
            let bare_list = response.json.as_ref().is_some_and(Value::is_array);
            let results = if bare_list {
                response.json.as_ref().and_then(Value::as_array)
            } else {
                response
                    .json
                    .as_ref()
                    .and_then(Value::as_object)
                    .and_then(|object| object.get("results"))
                    .and_then(Value::as_array)
            };
            let score_key = if bare_list {
                "score"
            } else {
                "relevance_score"
            };
            let mut rankings = Vec::new();
            if let Some(results) = results {
                rankings.reserve(results.len());
                for result in results {
                    let Some(result) = result.as_object() else {
                        let message = if bare_list {
                            "cohere rankings top-level entries must be JSON objects"
                        } else {
                            "rankings 'results' entries must be JSON objects"
                        };
                        return Err(EndpointError::InvalidResponse(message.into()));
                    };
                    let score = result.get(score_key);
                    if bare_list && score.is_none_or(Value::is_null) {
                        continue;
                    }
                    rankings.push(json!({
                        "index": result.get("index").cloned().unwrap_or(Value::Null),
                        "score": score.cloned().unwrap_or(Value::Null)
                    }));
                }
            }
            rankings
        }
    };
    Ok((!rankings.is_empty()).then_some(ParsedResponse {
        perf_ns: response.perf_ns,
        data: Some(ResponseData::Rankings { rankings }),
        usage: None,
        sources: None,
        ..Default::default()
    }))
}

fn ranking_inputs(body: &Value, flavor: RankingFlavor) -> ExtractedPayload {
    let mut extracted = ExtractedPayload::default();
    let Some(object) = body.as_object() else {
        return extracted;
    };
    match flavor {
        RankingFlavor::Nim => {
            if let Some(query) = object
                .get("query")
                .and_then(Value::as_object)
                .and_then(|query| query.get("text"))
                .and_then(Value::as_str)
            {
                extracted.texts.push(query.to_string());
            }
            append_object_texts(object.get("passages"), &mut extracted.texts);
        }
        RankingFlavor::Cohere => {
            append_string(object.get("query"), &mut extracted.texts);
            append_string_list(object.get("documents"), &mut extracted.texts);
        }
        RankingFlavor::HfTei => {
            append_string(object.get("query"), &mut extracted.texts);
            append_string_list(object.get("texts"), &mut extracted.texts);
        }
    }
    extracted
}

macro_rules! ranking_endpoint {
    ($descriptor:ident, $ty:ident, $flavor:ident) => {
        impl Endpoint for $ty {
            fn descriptor(&self) -> &'static $crate::endpoints::EndpointDescriptor {
                &$descriptor
            }

            fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan> {
                format_legacy_payload(self, request_info)
            }

            fn parse_response(
                &self,
                response: &ServerResponse,
            ) -> EndpointResult<Option<ParsedResponse>> {
                parse_rankings(RankingFlavor::$flavor, response)
            }

            fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
                ranking_inputs(body, RankingFlavor::$flavor)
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
        }

        impl $crate::endpoints::EndpointDescriptorProvider for $ty {
            fn endpoint_descriptor(&self) -> &'static $crate::endpoints::EndpointDescriptor {
                &$descriptor
            }
        }

        impl PreparedEndpointBehavior for $ty {
            fn format_prepared_payload(
                &self,
                request: &PreparedRequest<'_>,
                config: &RawEndpointConfig,
            ) -> EndpointResult<BodyPlan> {
                format_rankings(RankingFlavor::$flavor, request, config)
            }
        }
    };
}

/// NVIDIA NIM rankings endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct NimRankingsEndpoint;

/// Cohere rankings endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct CohereRankingsEndpoint;

/// Hugging Face TEI rankings endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct HfTeiRankingsEndpoint;

static NIM_RANKINGS_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "nim_rankings",
        aliases: &[],
        description: "NVIDIA NIM rankings API",
        endpoint_path: Some("/v1/ranking"),
        streaming_path: None,
        supports_streaming: false,
        produces_tokens: false,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Rankings,
        ],
        output_modalities: &[crate::endpoints::Modality::Rankings],
        metrics_title: "Rankings Metrics",
        service_kind: "rankings",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

ranking_endpoint!(NIM_RANKINGS_ENDPOINT_DESCRIPTOR, NimRankingsEndpoint, Nim);

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "NimRankingsEndpoint",
    },
    descriptor: &NIM_RANKINGS_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::NimRankings),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            NimRankingsEndpoint,
            crate::endpoints::EndpointType::NimRankings
        )
    ),
});

static COHERE_RANKINGS_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "cohere_rankings",
        aliases: &[],
        description: "Cohere rerank API",
        endpoint_path: Some("/v2/rerank"),
        streaming_path: None,
        supports_streaming: false,
        produces_tokens: false,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Rankings,
        ],
        output_modalities: &[crate::endpoints::Modality::Rankings],
        metrics_title: "Ranking Metrics",
        service_kind: "rankings",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

ranking_endpoint!(
    COHERE_RANKINGS_ENDPOINT_DESCRIPTOR,
    CohereRankingsEndpoint,
    Cohere
);

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "CohereRankingsEndpoint",
    },
    descriptor: &COHERE_RANKINGS_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::CohereRankings),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            CohereRankingsEndpoint,
            crate::endpoints::EndpointType::CohereRankings
        )
    ),
});

static HF_TEI_RANKINGS_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "hf_tei_rankings",
        aliases: &[],
        description: "Hugging Face TEI rerank API",
        endpoint_path: Some("/rerank"),
        streaming_path: None,
        supports_streaming: false,
        produces_tokens: false,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Rankings,
        ],
        output_modalities: &[crate::endpoints::Modality::Rankings],
        metrics_title: "Ranking Metrics",
        service_kind: "rankings",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

ranking_endpoint!(
    HF_TEI_RANKINGS_ENDPOINT_DESCRIPTOR,
    HfTeiRankingsEndpoint,
    HfTei
);

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "HfTeiRankingsEndpoint",
    },
    descriptor: &HF_TEI_RANKINGS_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::HfTeiRankings),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            HfTeiRankingsEndpoint,
            crate::endpoints::EndpointType::HfTeiRankings
        )
    ),
});
