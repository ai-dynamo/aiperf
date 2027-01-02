// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Ollama multi-turn Chat API (`POST /api/chat`), NDJSON streaming.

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

/// Factory for the Ollama native Chat endpoint.
#[derive(Clone, Copy, Debug, Default)]
pub struct OllamaChatFactory;

static OLLAMA_CHAT_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "ollama_chat",
        aliases: &[],
        description: "Ollama native multi-turn Chat API",
        endpoint_path: Some("/api/chat"),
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

impl EndpointFactory for OllamaChatFactory {
    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        let headers = bearer_headers(config.as_raw())?;
        Ok(Box::new(PreparedOllamaChat { config, headers }))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &OLLAMA_CHAT_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for OllamaChatFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &OLLAMA_CHAT_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "OllamaChatFactory",
    },
    descriptor: &OLLAMA_CHAT_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(OllamaChatFactory),
});

#[derive(Debug)]
struct PreparedOllamaChat {
    config: EffectiveEndpointConfig,
    headers: HeaderList,
}

impl PreparedEndpoint for PreparedOllamaChat {
    fn graph_input_consumption(&self) -> Option<crate::endpoints::registry::GraphInputConsumption> {
        Some(crate::endpoints::registry::GraphInputConsumption::AllImagesLogicalText)
    }

    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn prepared_image_count(&self, request: &PreparedRequest<'_>) -> Option<u32> {
        // The formatter renders every typed turn unless messages is replaced.
        if self
            .config
            .as_raw()
            .extra
            .as_ref()
            .is_some_and(|extra| extra.contains_key("messages"))
            || request
                .turns()
                .last()
                .and_then(|turn| turn.extra_body.as_ref())
                .is_some_and(|extra| extra.contains_key("messages"))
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

    fn renders_all_turns(&self) -> bool {
        true
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        if request.turns().is_empty() {
            return Err(EndpointError::InvalidRequest(
                "ollama_chat requires at least one turn".into(),
            ));
        }
        let mut messages = Vec::with_capacity(request.turns().len() + 1);
        // `ollama_chat` is deliberately absent from
        // `EndpointDescriptor::consumes_system_message`, so dataset
        // composition never hoists a leading authored system turn out of
        // `request.turns()` for it — it arrives as an ordinary turn with
        // `role: "system"` and is rendered below like any other turn.
        // `request.system_message()` is still honored defensively: a caller
        // that sets it directly gets a leading system message rather than a
        // silently dropped one.
        if let Some(system) = request.system_message().filter(|text| !text.is_empty()) {
            messages.push(json!({"role": "system", "content": system}));
        }
        for turn in request.turns() {
            let role = turn.role.as_deref().unwrap_or("user");
            let mut message = Map::new();
            message.insert("role".into(), Value::String(role.to_string()));
            message.insert("content".into(), Value::String(joined_text(turn)));
            let images = turn
                .images
                .iter()
                .flat_map(|image| image.contents.iter())
                .filter(|content| !content.is_empty())
                .cloned()
                .collect::<Vec<_>>();
            if !images.is_empty() {
                message.insert("images".into(), Value::from(images));
            }
            messages.push(Value::Object(message));
        }
        let max_tokens = request
            .turns()
            .iter()
            .rev()
            .find_map(|turn| turn.max_tokens);
        let mut plan = BodyPlan::new()
            .str("model", request.primary_model_name().to_string())
            .literal("messages", Value::Array(messages))
            .bool("stream", self.config.streaming());
        if let Some(max_tokens) = max_tokens {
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
        // Per-turn `extra_body` is a request-level override, not a per-message
        // field; only the last turn's applies, matching the
        // `anthropic.rs`/`endpoints.rs` multi-turn precedent
        // (`merge_extra(&mut payload, last.extra_body.as_ref())`).
        if let Some(turn_extra) = request
            .turns()
            .last()
            .and_then(|turn| turn.extra_body.as_ref())
        {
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
        super::extract_payload_inputs(body, super::DialectInput::Messages)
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
        .get("message")
        .and_then(Value::as_object)
        .and_then(|message| message.get("content"))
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

    fn prepared(streaming: bool) -> PreparedOllamaChat {
        let raw = RawEndpointConfig {
            streaming,
            ..RawEndpointConfig::default()
        };
        PreparedOllamaChat {
            config: EffectiveEndpointConfig::from_validated(raw, OllamaChatFactory.descriptor()),
            headers: crate::model::exchange::headers::HeaderList::new(),
        }
    }

    fn role_turn(role: &str, text: &str) -> Turn {
        Turn {
            role: Some(role.into()),
            texts: vec![Media::new(vec![text.to_string()])],
            ..Turn::default()
        }
    }

    fn render(plan: BodyPlan) -> Value {
        serde_json::from_slice(&plan.materialize_standalone().unwrap()).unwrap()
    }

    #[test]
    fn format_payload_renders_every_turn_as_a_message() {
        let endpoint = prepared(true);
        let turns = [role_turn("system", "Be terse"), role_turn("user", "Hi")];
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
        let messages = rendered["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], json!("system"));
        assert_eq!(messages[0]["content"], json!("Be terse"));
        assert_eq!(messages[1]["role"], json!("user"));
        assert_eq!(messages[1]["content"], json!("Hi"));
        assert_eq!(rendered["stream"], json!(true));
    }

    #[test]
    fn format_payload_rejects_zero_turns() {
        let endpoint = prepared(true);
        let turns: [Turn; 0] = [];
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
    fn extract_payload_inputs_uses_final_messages_and_native_images() {
        let endpoint = prepared(true);
        let mut turn = role_turn("user", "authored");
        turn.extra_body = Some(Map::from_iter([
            (
                "messages".into(),
                json!([
                    {"role": "user", "content": "replacement", "images": ["a", "b"]},
                    {"role": "assistant", "content": "prior answer"}
                ]),
            ),
            (
                "input".into(),
                json!([{"role": "user", "content": "wrong input field"}]),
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

        assert_eq!(
            extracted.texts,
            vec!["replacement".to_string(), "prior answer".to_string()]
        );
        assert_eq!(
            extracted.messages,
            Some(vec![
                json!({"role": "user", "content": "replacement"}),
                json!({"role": "assistant", "content": "prior answer"})
            ])
        );
        assert_eq!(extracted.image_count, 2);
        assert!(extracted.owns_image_count);
        assert_eq!(extracted.pretokenised_token_count, 0);
    }

    #[test]
    fn malformed_native_images_do_not_expose_a_partial_count() {
        let endpoint = prepared(true);
        let body = json!({
            "messages": [
                {"role": "user", "content": "preserved", "images": ["valid", 7]}
            ]
        });

        let extracted = endpoint.extract_payload_inputs(&body);

        assert_eq!(extracted.texts, vec!["preserved".to_string()]);
        assert_eq!(extracted.image_count, 0);
        assert!(!extracted.owns_image_count);
    }

    #[test]
    fn parse_response_extracts_message_content_delta() {
        let response = ServerResponse::from_json(
            1,
            json!({"model": "llama3.2", "message": {"role": "assistant", "content": "Hel"}, "done": false}),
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
                "message": {"role": "assistant", "content": ""},
                "done": true,
                "done_reason": "stop",
                "prompt_eval_count": 10,
                "eval_count": 5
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
