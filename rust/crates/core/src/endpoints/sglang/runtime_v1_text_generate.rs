// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang runtime.v1 text-generation endpoint.

use crate::model::exchange::headers::HeaderList;
use std::borrow::Cow;

use serde_json::{Map, Value, json};

use crate::endpoints::config::{EffectiveEndpointConfig, RawEndpointConfig};
use crate::endpoints::contract::bearer_headers;
use crate::endpoints::models::{
    EndpointError, EndpointResult, ExtractedPayload, ParsedResponse, RequestRecord, ResponseData,
    ServerResponse, Turn,
};
use crate::endpoints::openai::take_sampling_params;
use crate::endpoints::registry::{
    EndpointFactory, PreparedEndpoint, PreparedGrpcOperation, PreparedRequest, RawCapturePolicy,
    ReadinessPolicy,
};
use crate::endpoints::sglang::generate::StreamOutputMode;
use crate::endpoints::sglang::runtime_v1::validate_sampling_params;
use crate::model::exchange::endpoint::Overrides;
use crate::segment_store::body_plan::BodyPlan;
use crate::segment_store::segment::SegmentStore;

/// Factory for text-native SGLang runtime.v1 `TextGenerate` over gRPC.
#[derive(Clone, Copy, Debug, Default)]
pub struct SglangRuntimeV1TextGenerateFactory;

static SGLANG_RUNTIME_V1_TEXT_GENERATE_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "sglang_runtime_v1_text_generate",
        aliases: &[],
        description: "SGLang runtime.v1 gRPC TextGenerate",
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
        input_modalities: &[crate::endpoints::Modality::Text],
        output_modalities: &[crate::endpoints::Modality::Text],
        metrics_title: "LLM Metrics",
        service_kind: "llm",
        consumes_system_message: true,
        supports_cache_bust: false,
        test_only: false,
    };

impl EndpointFactory for SglangRuntimeV1TextGenerateFactory {
    fn validate_config(&self, config: &mut RawEndpointConfig) -> EndpointResult<()> {
        if !config.streaming {
            return Err(EndpointError::InvalidConfig(
                "sglang_runtime_v1_text_generate requires streaming".into(),
            ));
        }
        let mut extra = config.extra.clone().unwrap_or_default();
        parse_mode(&mut extra)?;
        validate_extras(&extra, "endpoint.extra").map_err(as_config)?;
        let sampling = take_sampling_params(&mut extra, "endpoint.extra").map_err(as_config)?;
        validate_sampling_params(&sampling, "endpoint.extra.sampling_params").map_err(as_config)
    }

    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        let mut extra = config.as_raw().extra.clone().unwrap_or_default();
        let mode = parse_mode(&mut extra)?;
        validate_extras(&extra, "endpoint.extra")?;
        let sampling = take_sampling_params(&mut extra, "endpoint.extra")?;
        validate_sampling_params(&sampling, "endpoint.extra.sampling_params")?;
        Ok(Box::new(PreparedTextGenerate {
            headers: bearer_headers(config.as_raw())?,
            config,
            extra,
            sampling,
            mode,
        }))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &SGLANG_RUNTIME_V1_TEXT_GENERATE_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for SglangRuntimeV1TextGenerateFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &SGLANG_RUNTIME_V1_TEXT_GENERATE_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "SglangRuntimeV1TextGenerateFactory",
    },
    descriptor: &SGLANG_RUNTIME_V1_TEXT_GENERATE_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(SglangRuntimeV1TextGenerateFactory),
});

#[derive(Debug)]
struct PreparedTextGenerate {
    config: EffectiveEndpointConfig,
    headers: HeaderList,
    extra: Map<String, Value>,
    sampling: Map<String, Value>,
    mode: StreamOutputMode,
}

impl PreparedEndpoint for PreparedTextGenerate {
    fn supports_grpc_operation(&self) -> bool {
        true
    }

    fn supports_grpc_streaming(&self, streaming: bool) -> bool {
        streaming
    }

    fn prepare_grpc_operation(
        &self,
        request: &PreparedRequest<'_>,
        body: &BodyPlan,
        store: &dyn SegmentStore,
        overrides: &Overrides,
        request_id: uuid::Uuid,
        capture: RawCapturePolicy,
    ) -> EndpointResult<PreparedGrpcOperation> {
        crate::endpoints::sglang::runtime_v1_grpc::prepare_text_generate_operation(
            crate::endpoints::sglang::runtime_v1_grpc::SglangGrpcOperationContext {
                request,
                body,
                store,
                overrides,
                request_id,
                capture,
                endpoint_extra: &self.extra,
                endpoint_sampling: &self.sampling,
                mode: self.mode,
            },
        )
    }

    fn config(&self) -> &EffectiveEndpointConfig {
        &self.config
    }

    fn renders_all_turns(&self) -> bool {
        true
    }

    fn precomputable_body(&self) -> bool {
        false
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        let mut prompt_parts = Vec::with_capacity(request.turns().len() + 2);
        if let Some(system) = request.system_message() {
            prompt_parts.push(system);
        }
        if let Some(context) = request.user_context_message() {
            prompt_parts.push(context);
        }

        let mut extra = Map::new();
        let mut max_tokens = None;
        for turn in request.turns() {
            prompt_parts.push(canonical_text_part(turn)?);
            max_tokens = turn.max_tokens.or(max_tokens);
            if let Some(values) = &turn.extra_body {
                extra.extend(values.clone());
            }
        }
        validate_extras(&extra, "turn.extra_body")?;
        let turn_sampling = take_sampling_params(&mut extra, "turn.extra_body")?;
        validate_sampling_params(&turn_sampling, "turn.extra_body.sampling_params")?;
        let mut sampling = self.sampling.clone();
        sampling.extend(turn_sampling);
        if let Some(max_tokens) = max_tokens {
            sampling.insert("max_new_tokens".into(), Value::from(max_tokens));
        }
        validate_sampling_params(&sampling, "effective.sampling_params")?;

        let mut plan = BodyPlan::new()
            .str("text", prompt_parts.join("\n"))
            .literal("sampling_params", Value::Object(sampling))
            .bool("stream", true);
        for (key, value) in &self.extra {
            plan.set_literal(Cow::Owned(key.clone()), value.clone());
        }
        for (key, value) in extra {
            plan.set_literal(Cow::Owned(key), value);
        }
        Ok(plan)
    }

    fn headers(&self) -> &HeaderList {
        &self.headers
    }

    fn readiness_policy(&self, _model: &str) -> EndpointResult<ReadinessPolicy> {
        Ok(ReadinessPolicy::Grpc(
            crate::endpoints::sglang::runtime_v1_grpc::readiness_request(self.headers.clone())?,
        ))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_response(response)
    }

    fn parse_stream_response_sequence(
        &self,
        record: &RequestRecord,
    ) -> EndpointResult<Vec<Option<ParsedResponse>>> {
        let mut prefix = String::new();
        record
            .responses
            .iter()
            .map(|response| {
                let mut parsed = parse_response(response)?;
                if let Some(ParsedResponse {
                    data: Some(ResponseData::Text { text }),
                    ..
                }) = &mut parsed
                {
                    *text = normalize_text(self.mode, &mut prefix, std::mem::take(text))?;
                    if text.is_empty()
                        && let Some(parsed) = parsed.as_mut()
                    {
                        parsed.data = None;
                    }
                }
                Ok(parsed)
            })
            .collect()
    }

    fn validate_stream_responses(&self, record: &RequestRecord) -> EndpointResult<()> {
        let mut prefix = String::new();
        let mut finished = false;
        let mut terminal_count = 0_u8;
        for response in &record.responses {
            let object = response
                .json
                .as_ref()
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    EndpointError::InvalidResponse(
                        "SGLang runtime.v1 stream frame must be an object".into(),
                    )
                })?;
            if finished {
                return Err(EndpointError::InvalidResponse(
                    "SGLang runtime.v1 stream has a post-terminal frame".into(),
                ));
            }
            let text = object.get("text").and_then(Value::as_str).ok_or_else(|| {
                EndpointError::InvalidResponse(
                    "SGLang runtime.v1 stream frame is missing text".into(),
                )
            })?;
            normalize_text(self.mode, &mut prefix, text.to_owned())?;
            if object
                .get("finished")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                finished = true;
                terminal_count = terminal_count.saturating_add(1);
            }
        }
        if terminal_count != 1 {
            return Err(EndpointError::InvalidResponse(
                "SGLang runtime.v1 stream requires exactly one finished=true frame".into(),
            ));
        }
        Ok(())
    }

    fn requires_terminal_response(&self) -> bool {
        true
    }

    fn prefers_server_completion_tokens(&self) -> bool {
        true
    }

    fn stream_output_mode(&self) -> StreamOutputMode {
        self.mode
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        ExtractedPayload {
            texts: body
                .get("text")
                .and_then(Value::as_str)
                .map_or_else(Vec::new, |text| vec![text.to_owned()]),
            ..ExtractedPayload::default()
        }
    }

    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        let mut prefix = String::new();
        let mut output = String::new();
        let mut finished = false;
        for response in &record.responses {
            if let Some(parsed) = parse_response(response)?
                && let Some(ResponseData::Text { text }) = parsed.data
            {
                output.push_str(&normalize_text(self.mode, &mut prefix, text)?);
            }
            finished = response
                .json
                .as_ref()
                .and_then(|value| value.get("finished"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
        }
        Ok((finished && !output.is_empty()).then_some(Turn {
            role: Some("assistant".into()),
            texts: vec![crate::endpoints::models::Media::new(vec![output])],
            ..Turn::default()
        }))
    }

    fn captures_assistant_turn(&self) -> bool {
        true
    }
}

pub(crate) fn canonical_text_part(turn: &Turn) -> EndpointResult<&str> {
    if turn.raw_token_ids.is_some()
        || turn.raw_messages.is_some()
        || turn.raw_tools.is_some()
        || turn.raw_system.is_some()
        || turn.raw_payload.is_some()
        || !turn.images.is_empty()
        || !turn.audios.is_empty()
        || !turn.videos.is_empty()
    {
        return Err(EndpointError::InvalidRequest(
            "sglang_runtime_v1_text_generate accepts canonical text turns only".into(),
        ));
    }
    let Some(text) = turn.texts.first() else {
        return Err(EndpointError::InvalidRequest(
            "sglang_runtime_v1_text_generate requires exactly one text part per turn".into(),
        ));
    };
    if turn.texts.len() != 1 || text.contents.len() != 1 {
        return Err(EndpointError::InvalidRequest(
            "sglang_runtime_v1_text_generate requires exactly one text part per turn".into(),
        ));
    }
    Ok(&text.contents[0])
}

fn parse_mode(extra: &mut Map<String, Value>) -> EndpointResult<StreamOutputMode> {
    match extra.remove("stream_output_mode") {
        Some(Value::String(mode)) if mode == "cumulative" => Ok(StreamOutputMode::Cumulative),
        Some(Value::String(mode)) if mode == "incremental" => Ok(StreamOutputMode::Incremental),
        Some(value) => Err(EndpointError::InvalidConfig(format!(
            "endpoint.extra.stream_output_mode must be cumulative or incremental, got {value}"
        ))),
        None => Err(EndpointError::InvalidConfig(
            "endpoint.extra.stream_output_mode is required".into(),
        )),
    }
}

fn validate_extras(extra: &Map<String, Value>, owner: &str) -> EndpointResult<()> {
    for key in extra.keys() {
        if key != "sampling_params" {
            let detail = if ["input_ids", "text", "stream", "rid"].contains(&key.as_str()) {
                "cannot override a typed SGLang runtime.v1 field"
            } else {
                "is unsupported by SGLang runtime.v1 gRPC"
            };
            return Err(EndpointError::InvalidRequest(format!(
                "{owner}.{key} {detail}"
            )));
        }
    }
    Ok(())
}

fn as_config(error: EndpointError) -> EndpointError {
    match error {
        EndpointError::InvalidRequest(message) => EndpointError::InvalidConfig(message),
        error => error,
    }
}

/// Convert one SGLang text frame into its unseen suffix.
pub fn normalize_text(
    mode: StreamOutputMode,
    prefix: &mut String,
    text: String,
) -> EndpointResult<String> {
    match mode {
        // An incremental frame is already its own delta; only the cumulative
        // arm consults `prefix`, so retaining the output here would grow an
        // accumulator that is never read.
        StreamOutputMode::Incremental => Ok(text),
        StreamOutputMode::Cumulative => {
            let Some(delta) = text.strip_prefix(prefix.as_str()) else {
                return Err(EndpointError::InvalidResponse(
                    "cumulative SGLang text frame does not extend the previous prefix".into(),
                ));
            };
            let delta = delta.to_owned();
            *prefix = text;
            Ok(delta)
        }
    }
}

fn parse_response(response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
    let Some(payload) = response.json.as_ref().and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(text) = payload.get("text").and_then(Value::as_str) else {
        return Ok(None);
    };
    let usage = payload
        .get("meta_info")
        .and_then(Value::as_object)
        .and_then(|meta| meta.get("completion_tokens"))
        .and_then(|value| {
            value
                .as_u64()
                .or_else(|| value.as_str().and_then(|text| text.parse::<u64>().ok()))
        })
        .map(|completion_tokens| json!({"completion_tokens": completion_tokens}));
    Ok(Some(ParsedResponse {
        perf_ns: response.perf_ns,
        data: Some(ResponseData::Text {
            text: text.to_owned(),
        }),
        usage,
        ..Default::default()
    }))
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, Value, json};

    use super::*;
    use crate::endpoints::config::{EffectiveEndpointConfig, RawEndpointConfig};
    use crate::endpoints::metadata::Modality;
    use crate::endpoints::models::{Media, ResponseData, ServerResponse, Turn};
    use crate::endpoints::registry::{EndpointFactory, PreparedEndpoint, PreparedRequest};
    use crate::model::exchange::credit::CreditPhase;

    fn prepared(extra: Option<Map<String, Value>>) -> Box<dyn PreparedEndpoint> {
        let raw = RawEndpointConfig {
            streaming: true,
            extra,
            ..RawEndpointConfig::default()
        };
        SglangRuntimeV1TextGenerateFactory
            .prepare(EffectiveEndpointConfig::from_validated(
                raw,
                SglangRuntimeV1TextGenerateFactory.descriptor(),
            ))
            .expect("valid TextGenerate config")
    }

    fn text_turn(text: &str) -> Turn {
        Turn {
            role: Some("user".into()),
            texts: vec![Media::new(vec![text.to_owned()])],
            ..Turn::default()
        }
    }

    fn request<'a>(
        turns: &'a [Turn],
        system: Option<&'a str>,
        user_context: Option<&'a str>,
    ) -> PreparedRequest<'a> {
        PreparedRequest::new(
            "served-at-startup",
            turns,
            system.map(Into::into),
            user_context,
            CreditPhase::Profiling,
            Some("stable-request-id"),
            None,
            None,
        )
    }

    #[test]
    fn text_prompt_renderer_has_an_exact_newline_delimited_wire_contract() {
        let endpoint = prepared(Some(Map::from_iter([
            ("stream_output_mode".into(), json!("cumulative")),
            ("sampling_params".into(), json!({"temperature": 0.25})),
        ])));
        let turns = [text_turn("first"), text_turn("second")];

        let body = endpoint
            .format_payload(&request(&turns, Some("system"), Some("context")))
            .expect("text-only request is valid")
            .materialize_standalone()
            .expect("body materializes");

        assert_eq!(
            body.as_ref(),
            br#"{"text":"system\ncontext\nfirst\nsecond","sampling_params":{"temperature":0.25},"stream":true}"#,
        );
    }

    #[test]
    fn text_typed_max_tokens_must_fit_sglang_proto_int32() {
        let endpoint = prepared(Some(Map::from_iter([(
            "stream_output_mode".into(),
            json!("incremental"),
        )])));

        for (max_tokens, should_succeed) in [(i32::MAX as u32, true), (i32::MAX as u32 + 1, false)]
        {
            let mut turn = text_turn("prompt");
            turn.max_tokens = Some(max_tokens);
            let turns = [turn];
            let result = endpoint.format_payload(&request(&turns, None, None));

            assert_eq!(
                result.is_ok(),
                should_succeed,
                "typed max_tokens boundary must be checked after precedence: {max_tokens}"
            );
        }
    }

    #[test]
    fn renderer_rejects_noncanonical_or_nontext_turn_content() {
        let endpoint = prepared(Some(Map::from_iter([(
            "stream_output_mode".into(),
            json!("incremental"),
        )])));
        let mut turn = text_turn("prompt");
        turn.texts[0].contents.push("second part".into());
        assert!(matches!(
            endpoint.format_payload(&request(&[turn], None, None)),
            Err(EndpointError::InvalidRequest(_))
        ));

        let mut turn = text_turn("prompt");
        turn.raw_messages = Some(vec![json!({"role": "user", "content": "prompt"})]);
        assert!(matches!(
            endpoint.format_payload(&request(&[turn], None, None)),
            Err(EndpointError::InvalidRequest(_))
        ));

        let mut turn = text_turn("prompt");
        turn.images = vec![Media::new(vec!["image".into()])];
        assert!(matches!(
            endpoint.format_payload(&request(&[turn], None, None)),
            Err(EndpointError::InvalidRequest(_))
        ));
    }

    #[test]
    fn required_streaming_mode_and_typed_fields_are_not_overridable() {
        let mut config = RawEndpointConfig {
            streaming: false,
            ..RawEndpointConfig::default()
        };
        assert!(matches!(
            SglangRuntimeV1TextGenerateFactory.validate_config(&mut config),
            Err(EndpointError::InvalidConfig(_))
        ));

        let mut config = RawEndpointConfig::default();
        assert!(matches!(
            SglangRuntimeV1TextGenerateFactory.validate_config(&mut config),
            Err(EndpointError::InvalidConfig(_))
        ));

        let mut config = RawEndpointConfig {
            streaming: true,
            extra: Some(Map::from_iter([
                ("stream_output_mode".into(), json!("cumulative")),
                ("text".into(), json!("override")),
            ])),
            ..RawEndpointConfig::default()
        };
        assert!(matches!(
            SglangRuntimeV1TextGenerateFactory.validate_config(&mut config),
            Err(EndpointError::InvalidConfig(_))
        ));

        let mut config = RawEndpointConfig {
            streaming: true,
            extra: Some(Map::from_iter([
                ("stream_output_mode".into(), json!("cumulative")),
                ("priority".into(), json!(1)),
            ])),
            ..RawEndpointConfig::default()
        };
        assert!(matches!(
            SglangRuntimeV1TextGenerateFactory.validate_config(&mut config),
            Err(EndpointError::InvalidConfig(_))
        ));
    }

    #[test]
    fn cumulative_and_incremental_text_frames_normalize_to_unseen_text() {
        let mut prefix = String::new();
        assert_eq!(
            normalize_text(StreamOutputMode::Cumulative, &mut prefix, "Hel".into()).unwrap(),
            "Hel"
        );
        assert_eq!(
            normalize_text(StreamOutputMode::Cumulative, &mut prefix, "Hello".into()).unwrap(),
            "lo"
        );
        assert!(matches!(
            normalize_text(StreamOutputMode::Cumulative, &mut prefix, "Help".into()),
            Err(EndpointError::InvalidResponse(_))
        ));

        assert_eq!(
            normalize_text(StreamOutputMode::Incremental, &mut prefix, "!".into()).unwrap(),
            "!"
        );
    }

    #[test]
    fn incremental_text_frames_do_not_accumulate_a_prefix() {
        let mut prefix = String::new();
        for frame in ["He", "llo", " world"] {
            assert_eq!(
                normalize_text(StreamOutputMode::Incremental, &mut prefix, frame.into()).unwrap(),
                frame
            );
            assert!(
                prefix.is_empty(),
                "incremental mode must not retain output it never reads"
            );
        }
    }

    #[test]
    fn parser_keeps_text_and_parses_integral_protobuf_completion_tokens() {
        let response = ServerResponse::from_json(
            42,
            json!({"text": "exact bytes \u{1f4a1}", "meta_info": {"completion_tokens": 2}}),
        );
        let parsed = parse_response(&response)
            .expect("response parses")
            .expect("payload");
        assert_eq!(
            parsed.data,
            Some(ResponseData::Text {
                text: "exact bytes 💡".into(),
            })
        );
        assert_eq!(parsed.usage, Some(json!({"completion_tokens": 2})));

        let string_count = ServerResponse::from_json(
            42,
            json!({"text": "x", "meta_info": {"completion_tokens": "2"}}),
        );
        assert_eq!(
            parse_response(&string_count).unwrap().unwrap().usage,
            Some(json!({"completion_tokens": 2})),
            "SGLang protobuf meta_info uses string map values"
        );

        let fractional_count = ServerResponse::from_json(
            42,
            json!({"text": "x", "meta_info": {"completion_tokens": "2.5"}}),
        );
        assert_eq!(
            parse_response(&fractional_count).unwrap().unwrap().usage,
            None
        );
    }

    #[test]
    fn text_generate_prefers_integral_server_completion_usage() {
        let endpoint = prepared(Some(Map::from_iter([(
            "stream_output_mode".into(),
            json!("incremental"),
        )])));
        assert!(endpoint.prefers_server_completion_tokens());
    }

    #[test]
    fn completed_response_replay_preserves_exact_text_without_duplicate_prefixes() {
        let endpoint = prepared(Some(Map::from_iter([(
            "stream_output_mode".into(),
            json!("cumulative"),
        )])));
        let record = RequestRecord {
            responses: vec![
                ServerResponse::from_json(1, json!({"text": "Hel", "finished": false})),
                ServerResponse::from_json(2, json!({"text": "Hello", "finished": true})),
            ],
        };

        let captured = endpoint
            .build_assistant_turn(&record)
            .expect("capture succeeds")
            .expect("terminal assistant text is captured");
        assert_eq!(captured.texts, vec![Media::new(vec!["Hello".into()])]);
        assert_eq!(captured.role.as_deref(), Some("assistant"));
    }

    #[test]
    fn cumulative_empty_text_delta_is_usage_only() {
        let endpoint = prepared(Some(Map::from_iter([(
            "stream_output_mode".into(),
            json!("cumulative"),
        )])));
        let record = RequestRecord {
            responses: vec![
                ServerResponse::from_json(1, json!({"text": "hello", "finished": false})),
                ServerResponse::from_json(
                    2,
                    json!({
                        "text": "hello",
                        "finished": true,
                        "meta_info": {"completion_tokens": "1"}
                    }),
                ),
            ],
        };

        let parsed = endpoint
            .parse_stream_response_sequence(&record)
            .expect("stream frames parse");
        assert_eq!(
            parsed[1]
                .as_ref()
                .and_then(|response| response.data.as_ref()),
            None
        );
        assert_eq!(
            parsed[1]
                .as_ref()
                .and_then(|response| response.usage.as_ref()),
            Some(&json!({"completion_tokens": 1}))
        );
    }

    #[test]
    fn descriptor_is_text_native_and_system_aware() {
        let descriptor = SglangRuntimeV1TextGenerateFactory.descriptor();
        assert!(descriptor.consumes_system_message);
        assert_eq!(descriptor.input_modalities, &[Modality::Text]);
        assert_eq!(descriptor.output_modalities, &[Modality::Text]);
    }
}
