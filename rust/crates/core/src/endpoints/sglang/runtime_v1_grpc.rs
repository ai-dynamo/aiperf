// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Byte-native SGLang runtime.v1 gRPC helpers shared by its endpoint families.

use crate::model::exchange::headers::HeaderList;
use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use bytes::Bytes;
use prost::Message;

use crate::grpc_protocols::sglang::{
    GENERATE_METHOD, GenerateRequest, GenerateResponse, HEALTH_CHECK_METHOD, HealthCheckRequest,
    HealthCheckResponse, SamplingParams, TEXT_GENERATE_METHOD, TextGenerateRequest,
    TextGenerateResponse,
};
use crate::grpc_protocols::{GrpcApplicationRequest, GrpcResponseFrame, GrpcTransportEnd};
use crate::model::exchange::endpoint::Overrides;

use crate::endpoints::models::{
    EndpointError, EndpointResult, ExtractedPayload, ParsedResponse, ResponseData, Turn,
};
use crate::endpoints::registry::{
    GrpcFrameDecode, GrpcFrameOutcome, GrpcResponseSequence, GrpcSequenceCommit,
    PreparedGrpcOperation, PreparedGrpcReadinessRequest, PreparedRequest, RawCapturePolicy,
};
use crate::endpoints::{StreamOutputMode, normalize_ids};
use crate::segment_store::body_plan::{BodyPlan, JsonBodyMaterializer};
use crate::segment_store::segment::SegmentStore;

/// Build the provider-encoded health RPC and its response predicate.
pub(crate) fn readiness_request(
    headers: HeaderList,
) -> EndpointResult<PreparedGrpcReadinessRequest> {
    let request = GrpcApplicationRequest::new(
        &HEALTH_CHECK_METHOD,
        [Bytes::from(HealthCheckRequest {}.encode_to_vec())],
    )
    .map_err(|error| EndpointError::InvalidRequest(error.to_string()))?;
    Ok(PreparedGrpcReadinessRequest::new(
        headers,
        request,
        decode_health_response,
    ))
}

fn decode_health_response(response: &Bytes) -> EndpointResult<bool> {
    HealthCheckResponse::decode(response.as_ref())
        .map(|response| response.healthy)
        .map_err(|error| EndpointError::Serialization(error.to_string()))
}

/// Input facts shared by the two SGLang runtime.v1 gRPC operations.
pub(crate) struct SglangGrpcOperationContext<'request, 'payload> {
    pub request: &'request PreparedRequest<'payload>,
    pub body: &'request BodyPlan,
    pub store: &'request dyn SegmentStore,
    pub overrides: &'request Overrides,
    pub request_id: uuid::Uuid,
    pub capture: RawCapturePolicy,
    pub endpoint_extra: &'request Map<String, Value>,
    pub endpoint_sampling: &'request Map<String, Value>,
    pub mode: StreamOutputMode,
}

pub(crate) fn prepare_generate_operation(
    context: SglangGrpcOperationContext<'_, '_>,
) -> EndpointResult<PreparedGrpcOperation> {
    let SglangGrpcOperationContext {
        request,
        body,
        store,
        overrides,
        request_id,
        capture,
        endpoint_extra,
        endpoint_sampling,
        mode,
    } = context;
    reject_dispatch_overrides(overrides)?;
    if request.system_message().is_some() || request.user_context_message().is_some() {
        return Err(EndpointError::InvalidRequest(
            "sglang_runtime_v1_generate does not accept text context".into(),
        ));
    }
    let (input_ids, sampling) = generate_inputs(request, endpoint_extra, endpoint_sampling)?;
    let pretokenised_token_count = input_ids.len() as u64;
    let request_projection = capture_request_projection(capture, body, store, overrides)?;
    let application_request = GrpcApplicationRequest::new(
        &GENERATE_METHOD,
        [Bytes::from(
            GenerateRequest {
                input_ids,
                sampling_params: Some(sampling),
                stream: Some(true),
                rid: Some(request_id.to_string()),
                ..Default::default()
            }
            .encode_to_vec(),
        )],
    )
    .map_err(|error| EndpointError::InvalidRequest(error.to_string()))?;
    Ok(PreparedGrpcOperation::new(
        application_request,
        ExtractedPayload {
            pretokenised_token_count,
            ..ExtractedPayload::default()
        },
        request_projection,
        Box::new(SglangResponseSequence::generate(mode, capture)),
    )
    .with_produces_tokens(true))
}

pub(crate) fn prepare_text_generate_operation(
    context: SglangGrpcOperationContext<'_, '_>,
) -> EndpointResult<PreparedGrpcOperation> {
    let SglangGrpcOperationContext {
        request,
        body,
        store,
        overrides,
        request_id,
        capture,
        endpoint_extra,
        endpoint_sampling,
        mode,
    } = context;
    reject_dispatch_overrides(overrides)?;
    let (text, sampling) = text_generate_input(request, endpoint_extra, endpoint_sampling)?;
    let request_projection = capture_request_projection(capture, body, store, overrides)?;
    let protobuf = TextGenerateRequest {
        text,
        sampling_params: Some(sampling),
        stream: Some(true),
        rid: Some(request_id.to_string()),
        ..Default::default()
    };
    let application_request = GrpcApplicationRequest::new(
        &TEXT_GENERATE_METHOD,
        [Bytes::from(protobuf.encode_to_vec())],
    )
    .map_err(|error| EndpointError::InvalidRequest(error.to_string()))?;
    // The prompt moves out of the encoded request, so a text dispatch never
    // holds a second copy of it.
    Ok(PreparedGrpcOperation::new(
        application_request,
        ExtractedPayload {
            texts: vec![protobuf.text],
            ..ExtractedPayload::default()
        },
        request_projection,
        Box::new(SglangResponseSequence::text(mode, capture)),
    )
    .with_produces_tokens(true))
}

fn reject_dispatch_overrides(overrides: &Overrides) -> EndpointResult<()> {
    if overrides.is_empty() {
        Ok(())
    } else {
        Err(EndpointError::InvalidRequest(
            "sglang runtime.v1 gRPC does not support per-dispatch JSON overrides".into(),
        ))
    }
}

fn capture_request_projection(
    capture: RawCapturePolicy,
    body: &BodyPlan,
    store: &dyn SegmentStore,
    overrides: &Overrides,
) -> EndpointResult<Option<Bytes>> {
    capture
        .is_enabled()
        .then(|| {
            JsonBodyMaterializer::materialize(body, store, overrides)
                .map_err(|error| EndpointError::Serialization(error.to_string()))
        })
        .transpose()
}

fn generate_inputs(
    request: &PreparedRequest<'_>,
    endpoint_extra: &Map<String, Value>,
    endpoint_sampling: &Map<String, Value>,
) -> EndpointResult<(Vec<i32>, SamplingParams)> {
    validate_extra(endpoint_extra, "endpoint.extra")?;
    let mut ids: Vec<i32> = Vec::new();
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
        // Convert straight into the accumulator. Collecting each turn's ids
        // into its own vector first allocated and copied every turn's tokens
        // only for `extend` to copy them again.
        ids.reserve(turn_ids.len());
        for id in turn_ids {
            ids.push(i32::try_from(*id).map_err(|_| {
                EndpointError::InvalidRequest("sglang runtime.v1 input_ids must fit int32".into())
            })?);
        }
        max_tokens = turn.max_tokens.or(max_tokens);
        if let Some(values) = &turn.extra_body {
            extra.extend(values.clone());
        }
    }
    let sampling = effective_sampling(endpoint_extra, endpoint_sampling, extra, max_tokens)?;
    Ok((ids, sampling))
}

fn text_generate_input(
    request: &PreparedRequest<'_>,
    endpoint_extra: &Map<String, Value>,
    endpoint_sampling: &Map<String, Value>,
) -> EndpointResult<(String, SamplingParams)> {
    validate_extra(endpoint_extra, "endpoint.extra")?;
    let mut parts = Vec::with_capacity(request.turns().len() + 2);
    if let Some(system) = request.system_message() {
        parts.push(system);
    }
    if let Some(context) = request.user_context_message() {
        parts.push(context);
    }
    let mut extra = Map::new();
    let mut max_tokens = None;
    for turn in request.turns() {
        parts.push(crate::endpoints::sglang::runtime_v1_text_generate::canonical_text_part(turn)?);
        max_tokens = turn.max_tokens.or(max_tokens);
        if let Some(values) = &turn.extra_body {
            extra.extend(values.clone());
        }
    }
    Ok((
        parts.join("\n"),
        effective_sampling(endpoint_extra, endpoint_sampling, extra, max_tokens)?,
    ))
}

fn effective_sampling(
    endpoint_extra: &Map<String, Value>,
    endpoint_sampling: &Map<String, Value>,
    mut extra: Map<String, Value>,
    max_tokens: Option<u32>,
) -> EndpointResult<SamplingParams> {
    let _ = endpoint_extra;
    validate_extra(&extra, "turn.extra_body")?;
    let turn_sampling =
        crate::endpoints::openai::take_sampling_params(&mut extra, "turn.extra_body")?;
    crate::endpoints::sglang::runtime_v1::validate_sampling_params(
        &turn_sampling,
        "turn.extra_body.sampling_params",
    )?;
    let mut sampling = endpoint_sampling.clone();
    sampling.extend(turn_sampling);
    if let Some(max_tokens) = max_tokens {
        sampling.insert("max_new_tokens".into(), Value::from(max_tokens));
    }
    crate::endpoints::sglang::runtime_v1::validate_sampling_params(
        &sampling,
        "effective.sampling_params",
    )?;
    sampling_params(&sampling)
}

fn canonical_meta_info(
    meta_info: &std::collections::HashMap<String, String>,
) -> BTreeMap<String, String> {
    meta_info
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn validate_extra(extra: &Map<String, Value>, owner: &str) -> EndpointResult<()> {
    for key in extra.keys() {
        if key != "sampling_params" {
            return Err(EndpointError::InvalidRequest(format!(
                "{owner}.{key} is unsupported by SGLang runtime.v1 gRPC"
            )));
        }
    }
    Ok(())
}

fn sampling_params(value: &Map<String, Value>) -> EndpointResult<SamplingParams> {
    let integer = |name: &str| {
        value
            .get(name)
            .map(|entry| {
                entry
                    .as_i64()
                    .and_then(|number| i32::try_from(number).ok())
                    .ok_or_else(|| {
                        EndpointError::InvalidRequest(format!(
                            "SGLang {name} must be a signed 32-bit integer"
                        ))
                    })
            })
            .transpose()
    };
    let finite = |name: &str| {
        value
            .get(name)
            .map(|entry| {
                entry
                    .as_f64()
                    .filter(|number| number.is_finite())
                    .map(|number| number as f32)
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| {
                        EndpointError::InvalidRequest(format!(
                            "SGLang {name} must fit finite float32"
                        ))
                    })
            })
            .transpose()
    };
    let strings = |name: &str| {
        value
            .get(name)
            .map(|entry| {
                entry
                    .as_array()
                    .ok_or_else(|| {
                        EndpointError::InvalidRequest(format!("SGLang {name} must be an array"))
                    })?
                    .iter()
                    .map(|item| {
                        item.as_str().map(str::to_owned).ok_or_else(|| {
                            EndpointError::InvalidRequest(format!(
                                "SGLang {name} entries must be strings"
                            ))
                        })
                    })
                    .collect()
            })
            .transpose()
            .map(Option::unwrap_or_default)
    };
    let integers = |name: &str| {
        value
            .get(name)
            .map(|entry| {
                entry
                    .as_array()
                    .ok_or_else(|| {
                        EndpointError::InvalidRequest(format!("SGLang {name} must be an array"))
                    })?
                    .iter()
                    .map(|item| {
                        item.as_i64()
                            .and_then(|number| i32::try_from(number).ok())
                            .ok_or_else(|| {
                                EndpointError::InvalidRequest(format!(
                                    "SGLang {name} entries must be signed 32-bit integers"
                                ))
                            })
                    })
                    .collect()
            })
            .transpose()
            .map(Option::unwrap_or_default)
    };
    Ok(SamplingParams {
        temperature: finite("temperature")?,
        top_p: finite("top_p")?,
        top_k: integer("top_k")?,
        min_p: finite("min_p")?,
        frequency_penalty: finite("frequency_penalty")?,
        presence_penalty: finite("presence_penalty")?,
        repetition_penalty: finite("repetition_penalty")?,
        max_new_tokens: integer("max_new_tokens")?,
        min_new_tokens: integer("min_new_tokens")?,
        stop: strings("stop")?,
        stop_token_ids: integers("stop_token_ids")?,
        ignore_eos: value
            .get("ignore_eos")
            .map(|entry| {
                entry.as_bool().ok_or_else(|| {
                    EndpointError::InvalidRequest("SGLang ignore_eos must be a boolean".into())
                })
            })
            .transpose()?,
        n: integer("n")?,
        json_schema: None,
        regex: None,
        seed: value
            .get("seed")
            .map(|entry| {
                entry.as_i64().ok_or_else(|| {
                    EndpointError::InvalidRequest(
                        "SGLang seed must be a signed 64-bit integer".into(),
                    )
                })
            })
            .transpose()?,
        guided_decoding: None,
    })
}

enum SglangResponseKind {
    Generate,
    Text,
}

struct SglangResponseSequence {
    kind: SglangResponseKind,
    mode: StreamOutputMode,
    capture: RawCapturePolicy,
    finished: bool,
    terminal_count: u8,
    token_prefix: Vec<u32>,
    text_prefix: String,
    token_output: Vec<u32>,
    text_output: String,
}

impl SglangResponseSequence {
    fn generate(mode: StreamOutputMode, capture: RawCapturePolicy) -> Self {
        Self {
            kind: SglangResponseKind::Generate,
            mode,
            capture,
            finished: false,
            terminal_count: 0,
            token_prefix: Vec::new(),
            text_prefix: String::new(),
            token_output: Vec::new(),
            text_output: String::new(),
        }
    }
    fn text(mode: StreamOutputMode, capture: RawCapturePolicy) -> Self {
        Self {
            kind: SglangResponseKind::Text,
            mode,
            capture,
            finished: false,
            terminal_count: 0,
            token_prefix: Vec::new(),
            text_prefix: String::new(),
            token_output: Vec::new(),
            text_output: String::new(),
        }
    }
    fn check_terminal(&mut self, finished: bool) -> EndpointResult<()> {
        if self.finished {
            return Err(EndpointError::InvalidResponse(
                "SGLang runtime.v1 stream has a post-terminal frame".into(),
            ));
        }
        if finished {
            self.finished = true;
            self.terminal_count = self.terminal_count.saturating_add(1);
        }
        Ok(())
    }
    /// Build the capture-only canonical projection.
    ///
    /// The projection is constructed lazily: with raw capture disabled — the
    /// default for a benchmark run — the caller's builder never runs, so no
    /// canonical metadata map, token vector, or JSON tree is built only to be
    /// discarded once per response frame.
    fn projection(&self, build: impl FnOnce() -> Value) -> EndpointResult<Option<Bytes>> {
        if !self.capture.is_enabled() {
            return Ok(None);
        }
        serde_json::to_vec(&build())
            .map(Bytes::from)
            .map(Some)
            .map_err(|error| EndpointError::Serialization(error.to_string()))
    }
    fn usage(meta_info: &std::collections::HashMap<String, String>) -> Option<Value> {
        meta_info
            .get("completion_tokens")
            .and_then(|value| value.parse::<u64>().ok())
            .map(|completion_tokens| json!({"completion_tokens": completion_tokens}))
    }
}

impl GrpcResponseSequence for SglangResponseSequence {
    fn decode(&mut self, frame: &GrpcResponseFrame) -> EndpointResult<GrpcFrameDecode> {
        match self.kind {
            SglangResponseKind::Generate => {
                let response = GenerateResponse::decode(frame.payload().as_ref())
                    .map_err(|error| EndpointError::Serialization(error.to_string()))?;
                self.check_terminal(response.finished)?;
                let ids = response
                    .output_ids
                    .iter()
                    .map(|id| {
                        u32::try_from(*id).map_err(|_| {
                            EndpointError::InvalidResponse(
                                "SGLang output_ids must be unsigned 32-bit integers".into(),
                            )
                        })
                    })
                    .collect::<EndpointResult<Vec<_>>>()?;
                let delta = normalize_ids(self.mode, &mut self.token_prefix, ids)?;
                self.token_output.extend(delta.iter().copied());
                Ok(GrpcFrameDecode { projection: self.projection(|| json!({"output_ids": response.output_ids, "meta_info": canonical_meta_info(&response.meta_info), "finished": response.finished}))?, outcome: GrpcFrameOutcome::Semantic(Box::new(ParsedResponse { data: (!delta.is_empty()).then_some(ResponseData::TokenIds { token_ids: delta }), usage: Self::usage(&response.meta_info), ..Default::default() })) })
            }
            SglangResponseKind::Text => {
                let response = TextGenerateResponse::decode(frame.payload().as_ref())
                    .map_err(|error| EndpointError::Serialization(error.to_string()))?;
                self.check_terminal(response.finished)?;
                let delta = crate::endpoints::sglang::runtime_v1_text_generate::normalize_text(
                    self.mode,
                    &mut self.text_prefix,
                    response.text.clone(),
                )?;
                self.text_output.push_str(&delta);
                Ok(GrpcFrameDecode { projection: self.projection(|| json!({"text": response.text, "meta_info": canonical_meta_info(&response.meta_info), "finished": response.finished}))?, outcome: GrpcFrameOutcome::Semantic(Box::new(ParsedResponse { data: (!delta.is_empty()).then_some(ResponseData::Text { text: delta }), usage: Self::usage(&response.meta_info), ..Default::default() })) })
            }
        }
    }

    fn finish(self: Box<Self>, end: GrpcTransportEnd) -> EndpointResult<GrpcSequenceCommit> {
        if !(200..300).contains(&end.status.http_status) {
            return Err(EndpointError::InvalidResponse(format!(
                "SGLang gRPC response ended with native status {} ({}) mapped to HTTP {}",
                end.status.code, end.status.message, end.status.http_status
            )));
        }
        if self.terminal_count != 1 {
            return Err(EndpointError::InvalidResponse(
                "SGLang runtime.v1 stream requires exactly one finished=true frame".into(),
            ));
        }
        let assistant_turn = match self.kind {
            SglangResponseKind::Generate => (!self.token_output.is_empty()).then_some(Turn {
                role: Some("assistant".into()),
                raw_token_ids: Some(self.token_output.clone()),
                raw_messages: Some(vec![
                    json!({"role":"assistant","raw_token_ids": self.token_output}),
                ]),
                ..Turn::default()
            }),
            SglangResponseKind::Text => (!self.text_output.is_empty()).then_some(Turn {
                role: Some("assistant".into()),
                texts: vec![crate::endpoints::models::Media::new(vec![
                    self.text_output.clone(),
                ])],
                ..Turn::default()
            }),
        };
        Ok(GrpcSequenceCommit { assistant_turn })
    }
}
