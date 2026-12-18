// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::endpoints::contract::{
    first_text, merge_prepared_endpoint_and_turn_extra, prepared_effective_model,
    prepared_require_last_turn,
};

/// OpenAI/SGLang async video generation endpoint.
#[derive(Debug, Clone, Copy, Default)]
pub struct VideoGenerationEndpoint;

static VIDEO_GENERATION_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "video_generation",
        aliases: &[],
        description: "OpenAI-compatible asynchronous video generation API",
        endpoint_path: Some("/v1/videos"),
        streaming_path: None,
        supports_streaming: false,
        produces_tokens: false,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: true,
        requires_polling: true,
        requires_inline_media: false,
        input_modalities: &[crate::endpoints::Modality::Text],
        output_modalities: &[crate::endpoints::Modality::Video],
        metrics_title: "Video Generation Metrics",
        service_kind: "video_generation",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl Endpoint for VideoGenerationEndpoint {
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
        if object.is_empty() {
            return Ok(None);
        }
        Ok(Some(ParsedResponse {
            perf_ns: response.perf_ns,
            data: Some(ResponseData::Video(Box::new(VideoResponseData {
                video_id: optional_string(object, "id"),
                object: optional_string(object, "object"),
                status: optional_string(object, "status"),
                progress: object
                    .get("progress")
                    .cloned()
                    .filter(|value| !value.is_null()),
                url: optional_string(object, "url"),
                size: optional_string(object, "size"),
                seconds: object
                    .get("seconds")
                    .cloned()
                    .filter(|value| !value.is_null()),
                quality: optional_string(object, "quality"),
                model: optional_string(object, "model"),
                created_at: object
                    .get("created_at")
                    .cloned()
                    .filter(|value| !value.is_null()),
                completed_at: object
                    .get("completed_at")
                    .cloned()
                    .filter(|value| !value.is_null()),
                expires_at: object
                    .get("expires_at")
                    .cloned()
                    .filter(|value| !value.is_null()),
                inference_time_s: object.get("inference_time_s").and_then(Value::as_f64),
                peak_memory_mb: object.get("peak_memory_mb").and_then(Value::as_f64),
                error: object
                    .get("error")
                    .cloned()
                    .filter(|value| !value.is_null()),
            }))),
            usage: non_empty(object.get("usage")),
            sources: None,
            ..Default::default()
        }))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &VIDEO_GENERATION_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for VideoGenerationEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &VIDEO_GENERATION_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "VideoGenerationEndpoint",
    },
    descriptor: &VIDEO_GENERATION_ENDPOINT_DESCRIPTOR,
    v1_type: Some(crate::endpoints::EndpointType::VideoGeneration),
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            VideoGenerationEndpoint,
            crate::endpoints::EndpointType::VideoGeneration
        )
    ),
});

impl PreparedEndpointBehavior for VideoGenerationEndpoint {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        config: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        let turn = prepared_require_last_turn(
            request,
            "Video generation endpoint requires at least one turn",
        )?;
        let prompt = first_text(turn).ok_or_else(|| {
            EndpointError::InvalidRequest("Video generation endpoint requires a text prompt".into())
        })?;
        // Take the map out of the `json!` value rather than cloning it; the
        // shape is an object by construction and the clone copied every field
        // of the body on each dispatch.
        let built = json!({
            "prompt": prompt,
            "model": prepared_effective_model(request, turn)
        });
        let mut payload = crate::endpoints::contract::object_literal(built);
        merge_prepared_endpoint_and_turn_extra(&mut payload, request, config);
        Ok(BodyPlan::from_object(&payload)?)
    }
}
