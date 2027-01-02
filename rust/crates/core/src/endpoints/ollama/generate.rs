// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Ollama single-turn Generate API (`POST /api/generate`), NDJSON streaming.

use crate::model::exchange::headers::HeaderList;

use serde_json::{Map, Value, json};

use crate::endpoints::config::EffectiveEndpointConfig;
use crate::endpoints::contract::bearer_headers;
use crate::endpoints::models::{
    EndpointError, EndpointResult, ExtractedPayload, ParsedResponse, RequestRecord, ResponseData,
    ServerResponse, Turn,
};
use crate::endpoints::openai::joined_text;
use crate::endpoints::registry::ResponseFraming;
use crate::endpoints::registry::{
    EndpointFactory, PreparedEndpoint, PreparedReadinessRequest, PreparedRequest, ReadinessMethod,
    ReadinessPolicy, ReadinessSuccess,
};
use crate::segment_store::body_plan::BodyPlan;

/// Factory for the Ollama native Generate endpoint.
#[derive(Clone, Copy, Debug, Default)]
pub struct OllamaGenerateFactory;

static OLLAMA_GENERATE_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "ollama_generate",
        aliases: &[],
        description: "Ollama native single-turn Generate API",
        endpoint_path: Some("/api/generate"),
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: true,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: true,
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Image,
        ],
        output_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Tokens,
        ],
        metrics_title: "LLM Metrics",
        service_kind: "llm",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl EndpointFactory for OllamaGenerateFactory {
    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        let headers = bearer_headers(config.as_raw())?;
        Ok(Box::new(PreparedOllamaGenerate { config, headers }))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &OLLAMA_GENERATE_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for OllamaGenerateFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &OLLAMA_GENERATE_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "OllamaGenerateFactory",
    },
    descriptor: &OLLAMA_GENERATE_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(OllamaGenerateFactory),
});

#[derive(Debug)]
struct PreparedOllamaGenerate {
    config: EffectiveEndpointConfig,
    headers: HeaderList,
}

impl PreparedEndpoint for PreparedOllamaGenerate {
    fn graph_input_consumption(&self) -> Option<crate::endpoints::registry::GraphInputConsumption> {
        Some(crate::endpoints::registry::GraphInputConsumption::AllImagesLogicalText)
    }

    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn prepared_image_count(&self, request: &PreparedRequest<'_>) -> Option<u32> {
        // An authored replacement has no typed modality authority.
        if self
            .config
            .as_raw()
            .extra
            .as_ref()
            .is_some_and(|extra| extra.contains_key("images"))
            || request
                .turns()
                .last()
                .and_then(|turn| turn.extra_body.as_ref())
                .is_some_and(|extra| extra.contains_key("images"))
        {
            return None;
        }
        request
            .turns()
            .iter()
            .flat_map(|turn| &turn.images)
            .flat_map(|media| &media.contents)
            .filter(|content| !content.is_empty())
            .count()
            .try_into()
            .ok()
    }

    fn config(&self) -> &EffectiveEndpointConfig {
        &self.config
    }

    fn response_framing(&self) -> ResponseFraming {
        ResponseFraming::Ndjson
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        if request.turns().len() != 1 {
            // `/api/generate` is one-shot prompt-in/text-out with no
            // conversation-history field (no `messages` array, no `context`
            // array wired by this design). Silently concatenating or
            // truncating extra turns would produce a benchmark request that
            // looks like it replayed history but didn't; fail closed instead.
            // Multi-turn conversations belong on ollama_chat, which has a
            // messages array to carry them.
            return Err(EndpointError::InvalidRequest(format!(
                "ollama_generate is single-turn only; got {} turns — use ollama_chat for multi-turn conversations",
                request.turns().len()
            )));
        }
        let turn = &request.turns()[0];
        let prompt = joined_text(turn);
        let mut plan = BodyPlan::new()
            .str("model", request.primary_model_name().to_string())
            .str("prompt", prompt)
            .bool("stream", self.config.streaming());
        let images = turn
            .images
            .iter()
            .flat_map(|image| image.contents.iter())
            .filter(|content| !content.is_empty())
            .cloned()
            .collect::<Vec<_>>();
        if !images.is_empty() {
            plan.set_literal(std::borrow::Cow::Borrowed("images"), Value::from(images));
        }
        if let Some(max_tokens) = turn.max_tokens {
            plan.set_literal(
                std::borrow::Cow::Borrowed("options"),
                json!({"num_predict": max_tokens}),
            );
        }
        if let Some(extra) = self.config.as_raw().extra.as_ref() {
            for (key, value) in extra {
                plan.set_literal(std::borrow::Cow::Owned(key.clone()), value.clone());
            }
        }
        if let Some(turn_extra) = turn.extra_body.as_ref() {
            for (key, value) in turn_extra {
                plan.set_literal(std::borrow::Cow::Owned(key.clone()), value.clone());
            }
        }
        Ok(plan)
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
        super::extract_payload_inputs(body, super::DialectInput::Prompt)
    }

    fn build_assistant_turn(&self, _record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        Ok(None)
    }

    fn captures_assistant_turn(&self) -> bool {
        false
    }
}

fn parse_response(response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
    let Some(payload) = response.json.as_ref().and_then(Value::as_object) else {
        return Ok(None);
    };
    let text = payload
        .get("response")
        .and_then(Value::as_str)
        .unwrap_or("");
    let done = payload
        .get("done")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut usage = Map::new();
    if done {
        if let Some(v) = payload.get("prompt_eval_count").and_then(Value::as_u64) {
            usage.insert("prompt_tokens".into(), Value::from(v));
        }
        if let Some(v) = payload.get("eval_count").and_then(Value::as_u64) {
            usage.insert("completion_tokens".into(), Value::from(v));
        }
        if let (Some(p), Some(c)) = (
            usage.get("prompt_tokens").and_then(Value::as_u64),
            usage.get("completion_tokens").and_then(Value::as_u64),
        ) && let Some(total) = p.checked_add(c)
        {
            usage.insert("total_tokens".into(), Value::from(total));
        }
    }

    if text.is_empty() && usage.is_empty() {
        return Ok(None);
    }

    Ok(Some(ParsedResponse {
        perf_ns: response.perf_ns,
        data: (!text.is_empty()).then(|| ResponseData::Text {
            text: text.to_string(),
        }),
        usage: (!usage.is_empty()).then_some(Value::Object(usage)),
        sources: None,
        ..Default::default()
    }))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::endpoints::config::RawEndpointConfig;
    use crate::endpoints::models::Media;
    use crate::model::exchange::credit::CreditPhase;

    use super::*;

    fn prepared(streaming: bool) -> PreparedOllamaGenerate {
        prepared_with_extra(streaming, None)
    }

    fn prepared_with_extra(
        streaming: bool,
        extra: Option<Map<String, Value>>,
    ) -> PreparedOllamaGenerate {
        let raw = RawEndpointConfig {
            streaming,
            extra,
            ..RawEndpointConfig::default()
        };
        PreparedOllamaGenerate {
            config: EffectiveEndpointConfig::from_validated(
                raw,
                OllamaGenerateFactory.descriptor(),
            ),
            headers: crate::model::exchange::headers::HeaderList::new(),
        }
    }

    fn text_turn(text: &str) -> Turn {
        Turn {
            role: Some("user".into()),
            texts: vec![Media::new(vec![text.to_string()])],
            ..Turn::default()
        }
    }

    fn image_turn(text: &str, image_base64: &str) -> Turn {
        Turn {
            role: Some("user".into()),
            texts: vec![Media::new(vec![text.to_string()])],
            images: vec![Media::new(vec![image_base64.to_string()])],
            ..Turn::default()
        }
    }

    fn render(plan: BodyPlan) -> Value {
        serde_json::from_slice(&plan.materialize_standalone().unwrap()).unwrap()
    }

    #[test]
    fn format_payload_sends_model_prompt_and_stream_flag() {
        let endpoint = prepared(true);
        let turns = [text_turn("Hello")];
        let request = PreparedRequest::new(
            "llama3.2",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let plan = endpoint.format_payload(&request).unwrap();
        let rendered = render(plan);
        assert_eq!(rendered["model"], json!("llama3.2"));
        assert_eq!(rendered["prompt"], json!("Hello"));
        assert_eq!(rendered["stream"], json!(true));
    }

    #[test]
    fn format_payload_sends_base64_images_from_the_turn() {
        let endpoint = prepared(true);
        let turns = [image_turn("Describe this", "YmFzZTY0")];
        let request = PreparedRequest::new(
            "llama3.2-vision",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let plan = endpoint.format_payload(&request).unwrap();
        let rendered = render(plan);
        assert_eq!(rendered["images"], json!(["YmFzZTY0"]));
    }

    #[test]
    fn format_payload_merges_turn_extra_body_over_endpoint_extra() {
        let endpoint = prepared(true);
        let mut turn = text_turn("Hello");
        turn.extra_body = Some(Map::from_iter([("seed".into(), json!(7))]));
        let turns = [turn];
        let request = PreparedRequest::new(
            "llama3.2",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let plan = endpoint.format_payload(&request).unwrap();
        let rendered = render(plan);
        assert_eq!(rendered["seed"], json!(7));
    }

    #[test]
    fn extract_payload_inputs_uses_final_prompt_and_native_images() {
        let endpoint = prepared(true);
        let mut turn = image_turn("authored", "authored-image");
        turn.extra_body = Some(Map::from_iter([
            ("prompt".into(), json!("replacement")),
            ("images".into(), json!(["a", "b"])),
            (
                "messages".into(),
                json!([{"role": "user", "content": "wrong messages field"}]),
            ),
        ]));
        let turns = [turn];
        let request = PreparedRequest::new(
            "llama3.2-vision",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let body = render(endpoint.format_payload(&request).unwrap());

        let extracted = endpoint.extract_payload_inputs(&body);

        assert_eq!(extracted.texts, vec!["replacement".to_string()]);
        assert!(extracted.messages.is_none());
        assert_eq!(extracted.image_count, 2);
        assert!(extracted.owns_image_count);
        assert_eq!(extracted.pretokenised_token_count, 0);
    }

    #[test]
    fn extract_payload_inputs_uses_effective_system_and_prompt_precedence() {
        let endpoint = prepared_with_extra(
            true,
            Some(Map::from_iter([
                ("system".into(), json!("endpoint system")),
                ("prompt".into(), json!("endpoint prompt")),
            ])),
        );
        for (turn_extra, expected) in [
            (None, ["endpoint system", "endpoint prompt"]),
            (
                Some(Map::from_iter([
                    ("system".into(), json!("turn system")),
                    ("prompt".into(), json!("turn prompt")),
                ])),
                ["turn system", "turn prompt"],
            ),
        ] {
            let mut turn = text_turn("authored");
            turn.extra_body = turn_extra;
            let turns = [turn];
            let request = PreparedRequest::new(
                "llama3.2",
                &turns,
                None,
                None,
                CreditPhase::Profiling,
                None,
                None,
                None,
            );
            let body = render(endpoint.format_payload(&request).unwrap());

            let extracted = endpoint.extract_payload_inputs(&body);

            assert_eq!(body["system"], json!(expected[0]));
            assert_eq!(body["prompt"], json!(expected[1]));
            assert_eq!(
                extracted.texts,
                vec![expected[0].to_string(), expected[1].to_string()]
            );
        }
    }

    #[test]
    fn malformed_native_images_do_not_expose_a_partial_count() {
        let endpoint = prepared(true);
        let body = json!({
            "prompt": "preserved",
            "images": ["valid", 7]
        });

        let extracted = endpoint.extract_payload_inputs(&body);

        assert_eq!(extracted.texts, vec!["preserved".to_string()]);
        assert_eq!(extracted.image_count, 0);
        assert!(!extracted.owns_image_count);
    }

    #[test]
    fn format_payload_rejects_more_than_one_turn() {
        let endpoint = prepared(true);
        let turns = [text_turn("one"), text_turn("two")];
        let request = PreparedRequest::new(
            "llama3.2",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let result = endpoint.format_payload(&request);
        assert!(matches!(result, Err(EndpointError::InvalidRequest(_))));
    }

    #[test]
    fn parse_response_returns_none_for_a_non_final_empty_response_line() {
        let response = ServerResponse::from_json(
            1,
            json!({"model": "llama3.2", "response": "", "done": false}),
        );
        let parsed = parse_response(&response).unwrap();
        assert!(parsed.is_none());
    }

    #[test]
    fn parse_response_extracts_text_delta_from_a_streaming_line() {
        let response = ServerResponse::from_json(
            1,
            json!({"model": "llama3.2", "response": "Hel", "done": false}),
        );
        let parsed = parse_response(&response).unwrap().unwrap();
        assert_eq!(
            parsed.data,
            Some(crate::endpoints::models::ResponseData::Text { text: "Hel".into() })
        );
        assert!(parsed.usage.is_none());
    }

    #[test]
    fn parse_response_captures_usage_on_the_final_line() {
        let response = ServerResponse::from_json(
            2,
            json!({
                "model": "llama3.2",
                "response": "",
                "done": true,
                "done_reason": "stop",
                "prompt_eval_count": 10,
                "eval_count": 5,
                "eval_duration": 123456789,
                "prompt_eval_duration": 987654321,
                "load_duration": 111,
                "total_duration": 999999999
            }),
        );
        let parsed = parse_response(&response).unwrap().unwrap();
        let usage = parsed.usage.unwrap();
        assert_eq!(
            usage
                .get("prompt_tokens")
                .and_then(serde_json::Value::as_u64),
            Some(10)
        );
        assert_eq!(
            usage
                .get("completion_tokens")
                .and_then(serde_json::Value::as_u64),
            Some(5)
        );
        assert_eq!(
            usage
                .get("total_tokens")
                .and_then(serde_json::Value::as_u64),
            Some(15)
        );
    }
}
