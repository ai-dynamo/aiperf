// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang runtime.v1 gRPC generation endpoints.

use crate::model::exchange::headers::HeaderList;
use std::borrow::Cow;

use bytes::Bytes;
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
use crate::endpoints::{StreamOutputMode, normalize_ids};
use crate::model::exchange::endpoint::Overrides;
use crate::segment_store::body_plan::BodyPlan;
use crate::segment_store::segment::SegmentStore;

/// Factory for token-native SGLang runtime.v1 `Generate` over gRPC.
#[derive(Clone, Copy, Debug, Default)]
pub struct SglangRuntimeV1GenerateFactory;

static SGLANG_RUNTIME_V1_GENERATE_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "sglang_runtime_v1_generate",
        aliases: &[],
        description: "SGLang runtime.v1 gRPC Generate",
        endpoint_path: None,
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: true,
        tokenizes_input: false,
        requires_raw_token_ids: true,
        token_context_policy: crate::endpoints::TokenContextPolicy::CumulativeCaptured,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Tokens,
        ],
        output_modalities: &[crate::endpoints::Modality::Tokens],
        metrics_title: "LLM Metrics",
        service_kind: "llm",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl EndpointFactory for SglangRuntimeV1GenerateFactory {
    fn validate_config(&self, config: &mut RawEndpointConfig) -> EndpointResult<()> {
        if !config.streaming {
            return Err(EndpointError::InvalidConfig(
                "sglang_runtime_v1_generate requires streaming".into(),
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
        Ok(Box::new(PreparedGenerate {
            headers: bearer_headers(config.as_raw())?,
            config,
            extra,
            sampling,
            mode,
        }))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &SGLANG_RUNTIME_V1_GENERATE_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for SglangRuntimeV1GenerateFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &SGLANG_RUNTIME_V1_GENERATE_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "SglangRuntimeV1GenerateFactory",
    },
    descriptor: &SGLANG_RUNTIME_V1_GENERATE_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(SglangRuntimeV1GenerateFactory),
});

#[derive(Debug)]
struct PreparedGenerate {
    config: EffectiveEndpointConfig,
    headers: HeaderList,
    extra: Map<String, Value>,
    sampling: Map<String, Value>,
    mode: StreamOutputMode,
}

impl PreparedEndpoint for PreparedGenerate {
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
        crate::endpoints::sglang::runtime_v1_grpc::prepare_generate_operation(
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
        if request.system_message().is_some() || request.user_context_message().is_some() {
            return Err(EndpointError::InvalidRequest(
                "sglang_runtime_v1_generate does not accept text context".into(),
            ));
        }
        let mut ids: Vec<u32> = Vec::new();
        let mut extra = Map::new();
        let mut max_tokens = None;
        for turn in request.turns() {
            let turn_ids = turn.raw_token_ids.as_ref().ok_or_else(|| {
                EndpointError::InvalidRequest(
                    "sglang_runtime_v1_generate requires raw_token_ids".into(),
                )
            })?;
            if turn_ids.is_empty() {
                return Err(EndpointError::InvalidRequest(
                    "sglang_runtime_v1_generate requires non-empty input_ids".into(),
                ));
            }
            for id in turn_ids {
                i32::try_from(*id).map_err(|_| {
                    EndpointError::InvalidRequest(
                        "sglang runtime.v1 input_ids must fit int32".into(),
                    )
                })?;
            }
            ids.extend(turn_ids);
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
        if let Some(value) = max_tokens {
            sampling.insert("max_new_tokens".into(), Value::from(value));
        }
        validate_sampling_params(&sampling, "effective.sampling_params")?;
        // Serialize the token IDs straight from the typed vector. Binding them
        // as a literal built a `Value` per token only for the serializer to
        // walk that tree again; the field is spliced verbatim either way.
        let input_ids = serde_json::to_vec(&ids).map_err(|error| {
            EndpointError::InvalidRequest(format!("serialize sglang input_ids: {error}"))
        })?;
        let mut plan = BodyPlan::new()
            .wire_field("input_ids", Bytes::from(input_ids.into_boxed_slice()))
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
        let mut prefix = Vec::new();
        record
            .responses
            .iter()
            .map(|response| {
                let mut parsed = parse_response(response)?;
                if let Some(ParsedResponse {
                    data: Some(ResponseData::TokenIds { token_ids }),
                    ..
                }) = &mut parsed
                {
                    *token_ids = normalize_ids(self.mode, &mut prefix, std::mem::take(token_ids))?;
                    if token_ids.is_empty()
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
        let mut finished = false;
        let mut terminal_count = 0_u8;
        let mut prefix = Vec::new();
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
            let ids = object
                .get("output_ids")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    EndpointError::InvalidResponse(
                        "SGLang runtime.v1 stream frame is missing output_ids".into(),
                    )
                })?
                .iter()
                .map(|value| {
                    value
                        .as_i64()
                        .and_then(|id| u32::try_from(id).ok())
                        .ok_or_else(|| {
                            EndpointError::InvalidResponse(
                                "SGLang output_ids must be unsigned 32-bit integers".into(),
                            )
                        })
                })
                .collect::<EndpointResult<Vec<_>>>()?;
            normalize_ids(self.mode, &mut prefix, ids)?;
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
    fn stream_output_mode(&self) -> StreamOutputMode {
        self.mode
    }
    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        ExtractedPayload {
            pretokenised_token_count: body
                .get("input_ids")
                .and_then(Value::as_array)
                .map_or(0, |ids| ids.len() as u64),
            ..Default::default()
        }
    }
    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        let mut prefix = Vec::new();
        let mut output = Vec::new();
        let mut finished = false;
        for response in &record.responses {
            if let Some(parsed) = parse_response(response)?
                && let Some(ResponseData::TokenIds { token_ids }) = parsed.data
            {
                output.extend(normalize_ids(self.mode, &mut prefix, token_ids)?);
                finished = response
                    .json
                    .as_ref()
                    .and_then(|v| v.get("finished"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
            }
        }
        Ok((finished && !output.is_empty()).then_some(Turn {
            role: Some("assistant".into()),
            raw_token_ids: Some(output.clone()),
            raw_messages: Some(vec![json!({"role":"assistant","raw_token_ids": output})]),
            ..Turn::default()
        }))
    }
    fn captures_assistant_turn(&self) -> bool {
        true
    }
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
pub(crate) fn validate_sampling_params(
    sampling: &Map<String, Value>,
    owner: &str,
) -> EndpointResult<()> {
    const SUPPORTED: &[&str] = &[
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
        "max_new_tokens",
        "min_new_tokens",
        "stop",
        "stop_token_ids",
        "ignore_eos",
        "n",
        "seed",
    ];
    for name in sampling.keys() {
        if !SUPPORTED.contains(&name.as_str()) {
            return Err(EndpointError::InvalidRequest(format!(
                "{owner}.{name} is unsupported"
            )));
        }
    }
    for name in ["top_k", "max_new_tokens", "min_new_tokens", "n"] {
        if let Some(value) = sampling.get(name)
            && value.as_i64().and_then(|v| i32::try_from(v).ok()).is_none()
        {
            return Err(EndpointError::InvalidRequest(format!(
                "{owner}.{name} must fit signed 32-bit integer"
            )));
        }
    }
    if sampling
        .get("n")
        .and_then(Value::as_i64)
        .is_some_and(|n| n != 1)
    {
        return Err(EndpointError::InvalidRequest(format!(
            "{owner}.n must be 1"
        )));
    }
    if let Some(value) = sampling.get("seed")
        && value.as_i64().is_none()
    {
        return Err(EndpointError::InvalidRequest(format!(
            "{owner}.seed must fit signed 64-bit integer"
        )));
    }
    if let Some(top_k) = sampling.get("top_k").and_then(Value::as_i64)
        && top_k != -1
        && top_k < 1
    {
        return Err(EndpointError::InvalidRequest(format!(
            "{owner}.top_k must be -1 or at least 1"
        )));
    }
    for name in ["max_new_tokens", "min_new_tokens"] {
        if sampling
            .get(name)
            .and_then(Value::as_i64)
            .is_some_and(|v| v < 0)
        {
            return Err(EndpointError::InvalidRequest(format!(
                "{owner}.{name} must be non-negative"
            )));
        }
    }
    if let (Some(min), Some(max)) = (
        sampling.get("min_new_tokens").and_then(Value::as_i64),
        sampling.get("max_new_tokens").and_then(Value::as_i64),
    ) && min > max
    {
        return Err(EndpointError::InvalidRequest(format!(
            "{owner}.min_new_tokens must not exceed max_new_tokens"
        )));
    }
    for name in [
        "temperature",
        "top_p",
        "min_p",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
    ] {
        if let Some(value) = sampling.get(name)
            && value
                .as_f64()
                .filter(|v| v.is_finite() && (*v as f32).is_finite())
                .is_none()
        {
            return Err(EndpointError::InvalidRequest(format!(
                "{owner}.{name} must fit finite float32"
            )));
        }
    }
    let in_range = |name: &str, lower: f64, upper: f64, lower_inclusive: bool| {
        sampling
            .get(name)
            .and_then(Value::as_f64)
            .is_none_or(|value| {
                (value > lower || (lower_inclusive && value == lower)) && value <= upper
            })
    };
    for (name, lower, upper, lower_inclusive) in [
        ("temperature", 0.0, f64::INFINITY, true),
        ("top_p", 0.0, 1.0, false),
        ("min_p", 0.0, 1.0, true),
        ("frequency_penalty", -2.0, 2.0, true),
        ("presence_penalty", -2.0, 2.0, true),
        ("repetition_penalty", 0.0, 2.0, false),
    ] {
        if !in_range(name, lower, upper, lower_inclusive) {
            return Err(EndpointError::InvalidRequest(format!(
                "{owner}.{name} is outside SGLang's supported range"
            )));
        }
    }
    for name in ["stop", "stop_token_ids"] {
        if let Some(value) = sampling.get(name).and_then(Value::as_array) {
            for entry in value {
                let valid = if name == "stop" {
                    entry.is_string()
                } else {
                    entry.as_i64().and_then(|v| i32::try_from(v).ok()).is_some()
                };
                if !valid {
                    return Err(EndpointError::InvalidRequest(format!(
                        "{owner}.{name} has an invalid entry"
                    )));
                }
            }
        } else if sampling.contains_key(name) {
            return Err(EndpointError::InvalidRequest(format!(
                "{owner}.{name} must be an array"
            )));
        }
    }
    if sampling.get("ignore_eos").is_some_and(|v| !v.is_boolean()) {
        return Err(EndpointError::InvalidRequest(format!(
            "{owner}.ignore_eos must be a boolean"
        )));
    }
    Ok(())
}
fn as_config(error: EndpointError) -> EndpointError {
    match error {
        EndpointError::InvalidRequest(message) => EndpointError::InvalidConfig(message),
        error => error,
    }
}
fn parse_response(response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
    let payload = match response.json.as_ref().and_then(Value::as_object) {
        Some(value) => value,
        None => return Ok(None),
    };
    let values = match payload.get("output_ids").and_then(Value::as_array) {
        Some(value) => value,
        None => return Ok(None),
    };
    let token_ids = values
        .iter()
        .map(|value| {
            value
                .as_i64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| {
                    EndpointError::InvalidResponse(
                        "SGLang output_ids must be unsigned 32-bit integers".into(),
                    )
                })
        })
        .collect::<EndpointResult<Vec<_>>>()?;
    Ok(Some(ParsedResponse {
        perf_ns: response.perf_ns,
        data: Some(ResponseData::TokenIds { token_ids }),
        ..Default::default()
    }))
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, Value, json};

    use super::*;
    use crate::endpoints::config::{EffectiveEndpointConfig, RawEndpointConfig};
    use crate::endpoints::models::Turn;
    use crate::endpoints::registry::{EndpointFactory, PreparedEndpoint, PreparedRequest};
    use crate::model::exchange::credit::CreditPhase;

    fn prepared(extra: Map<String, Value>) -> Box<dyn PreparedEndpoint> {
        let raw = RawEndpointConfig {
            streaming: true,
            extra: Some(extra),
            ..RawEndpointConfig::default()
        };
        SglangRuntimeV1GenerateFactory
            .prepare(EffectiveEndpointConfig::from_validated(
                raw,
                SglangRuntimeV1GenerateFactory.descriptor(),
            ))
            .expect("valid SGLang Generate config")
    }

    #[test]
    fn generate_sampling_rejects_unsupported_and_out_of_range_values() {
        for sampling in [
            json!({"n": 2}),
            json!({"top_k": i64::from(i32::MAX) + 1}),
            json!({"guided_json": {}}),
            json!({"stop_token_ids": [i64::from(i32::MAX) + 1]}),
            json!({"ignore_eos": "yes"}),
            json!({"temperature": -1.0}),
            json!({"top_p": 0.0}),
            json!({"min_p": 1.1}),
            json!({"top_k": 0}),
            json!({"frequency_penalty": 2.1}),
            json!({"presence_penalty": -2.1}),
            json!({"repetition_penalty": 0.0}),
            json!({"max_new_tokens": -1}),
            json!({"min_new_tokens": -1}),
            json!({"min_new_tokens": 2, "max_new_tokens": 1}),
        ] {
            let mut config = RawEndpointConfig {
                streaming: true,
                extra: Some(Map::from_iter([
                    ("stream_output_mode".into(), json!("incremental")),
                    ("sampling_params".into(), sampling),
                ])),
                ..RawEndpointConfig::default()
            };
            assert!(
                SglangRuntimeV1GenerateFactory
                    .validate_config(&mut config)
                    .is_err(),
                "invalid sampling parameters must fail closed: {config:?}"
            );
        }
    }

    #[test]
    fn generate_typed_max_tokens_overrides_turn_sampling_max_new_tokens() {
        let endpoint = prepared(Map::from_iter([
            ("stream_output_mode".into(), json!("incremental")),
            ("sampling_params".into(), json!({"max_new_tokens": 2})),
        ]));
        let turns = [Turn {
            raw_token_ids: Some(vec![7, 8]),
            max_tokens: Some(11),
            extra_body: Some(Map::from_iter([(
                "sampling_params".into(),
                json!({"max_new_tokens": 5, "temperature": 0.25}),
            )])),
            ..Turn::default()
        }];
        let request = PreparedRequest::new(
            "model",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );

        let body = endpoint
            .format_payload(&request)
            .expect("request formats")
            .materialize_standalone()
            .expect("body materializes");
        let payload: Value = serde_json::from_slice(&body).expect("canonical JSON body");
        assert_eq!(payload["input_ids"], json!([7, 8]));
        assert_eq!(payload["sampling_params"]["max_new_tokens"], json!(11));
        assert_eq!(payload["sampling_params"]["temperature"], json!(0.25));
        assert_eq!(payload["stream"], json!(true));
    }

    #[test]
    fn generate_typed_max_tokens_must_fit_sglang_proto_int32() {
        let endpoint = prepared(Map::from_iter([(
            "stream_output_mode".into(),
            json!("incremental"),
        )]));

        for (max_tokens, should_succeed) in [(i32::MAX as u32, true), (i32::MAX as u32 + 1, false)]
        {
            let turns = [Turn {
                raw_token_ids: Some(vec![7]),
                max_tokens: Some(max_tokens),
                ..Turn::default()
            }];
            let request = PreparedRequest::new(
                "model",
                &turns,
                None,
                None,
                CreditPhase::Profiling,
                None,
                None,
                None,
            );
            let result = endpoint.format_payload(&request);

            assert_eq!(
                result.is_ok(),
                should_succeed,
                "typed max_tokens boundary must be checked after precedence: {max_tokens}"
            );
        }
    }

    #[test]
    fn cumulative_empty_token_delta_is_usage_only() {
        let endpoint = prepared(Map::from_iter([(
            "stream_output_mode".into(),
            json!("cumulative"),
        )]));
        let record = RequestRecord {
            responses: vec![
                ServerResponse::from_json(1, json!({"output_ids": [7], "finished": false})),
                ServerResponse::from_json(2, json!({"output_ids": [7], "finished": true})),
            ],
        };

        let parsed = endpoint
            .parse_stream_response_sequence(&record)
            .expect("stream frames parse");
        assert_eq!(
            parsed[1]
                .as_ref()
                .and_then(|response| response.data.as_ref()),
            None,
            "a repeated cumulative frame must not count as a token emission"
        );
    }
}
