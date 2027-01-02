// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Rust vLLM `Inference/GenerateStream` endpoint.

use crate::model::exchange::headers::HeaderList;
use std::collections::{BTreeMap, HashMap};

use bytes::Bytes;
use prost::Message;
use prost_types::{Struct as ProtobufStruct, Value as ProtobufValue, value::Kind as ProtobufKind};
use serde_json::{Map, Value, json};
use url::Url;

use crate::grpc_protocols::vllm::{ABORT_METHOD, GENERATE_METHOD};
use crate::grpc_protocols::vllm::{
    AbortRequest, DecodingParameters, FinishInfo, GenerateRequest, GenerateResponse,
    RandomSampling, ResponseOptions, StoppingCriteria, TokenIds, finish_info, generate_request,
};
use crate::grpc_protocols::{GrpcApplicationRequest, GrpcResponseFrame, GrpcTransportEnd};
use crate::model::exchange::endpoint::Overrides;
use crate::segment_store::body_plan::BodyPlan;
use crate::segment_store::segment::SegmentStore;

use crate::endpoints::config::{EffectiveEndpointConfig, RawEndpointConfig};
use crate::endpoints::contract::{bearer_headers, prepared_effective_model};
use crate::endpoints::models::{
    EndpointError, EndpointResult, ExtractedPayload, ParsedResponse, RequestRecord, ResponseData,
    ServerResponse, Turn,
};
use crate::endpoints::openai::take_sampling_params;
use crate::endpoints::registry::{
    EndpointFactory, GrpcFrameDecode, GrpcFrameOutcome, GrpcOperationCleanup, GrpcResponseSequence,
    GrpcSequenceCommit, PreparedEndpoint, PreparedGrpcOperation, PreparedRequest, RawCapturePolicy,
    ReadinessPolicy,
};

/// Factory for the native Rust vLLM server-streaming generation RPC.
#[derive(Clone, Copy, Debug, Default)]
pub struct VllmGrpcGenerateFactory;

static VLLM_GRPC_GENERATE_FACTORY_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "vllm_grpc_generate",
        aliases: &[],
        description: "Native Rust vLLM gRPC GenerateStream",
        endpoint_path: None,
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: true,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: crate::endpoints::TokenContextPolicy::CumulativeCaptured,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Tokens,
        ],
        output_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Tokens,
        ],
        metrics_title: "LLM Metrics",
        service_kind: "llm",
        consumes_system_message: true,
        supports_cache_bust: false,
        test_only: false,
    };

impl EndpointFactory for VllmGrpcGenerateFactory {
    fn validate_config(&self, config: &mut RawEndpointConfig) -> EndpointResult<()> {
        if !config.streaming {
            return Err(EndpointError::InvalidConfig(
                "vllm_grpc_generate requires streaming".into(),
            ));
        }
        for url in &config.urls {
            validate_grpc_base_url(url)?;
        }
        if config.template.is_some() || config.response_field.is_some() {
            return Err(EndpointError::InvalidConfig(
                "vllm_grpc_generate does not accept template or response_field".into(),
            ));
        }
        let mut extra = config.extra.clone().unwrap_or_default();
        let sampling = take_sampling_params(&mut extra, "endpoint.extra").map_err(as_config)?;
        reject_extra(&extra, "endpoint.extra").map_err(as_config)?;
        NativeSampling::from_values(&sampling)
            .map(|_| ())
            .map_err(as_config)
    }

    fn prepare(
        &self,
        config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        let mut extra = config.as_raw().extra.clone().unwrap_or_default();
        let sampling = take_sampling_params(&mut extra, "endpoint.extra")?;
        reject_extra(&extra, "endpoint.extra")?;
        NativeSampling::from_values(&sampling)?;
        let headers = bearer_headers(config.as_raw())?;
        Ok(Box::new(PreparedVllmGrpcGenerate {
            config,
            headers,
            endpoint_sampling: sampling,
        }))
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &VLLM_GRPC_GENERATE_FACTORY_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for VllmGrpcGenerateFactory {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &VLLM_GRPC_GENERATE_FACTORY_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "VllmGrpcGenerateFactory",
    },
    descriptor: &VLLM_GRPC_GENERATE_FACTORY_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(VllmGrpcGenerateFactory),
});

#[derive(Debug)]
struct PreparedVllmGrpcGenerate {
    config: EffectiveEndpointConfig,
    headers: HeaderList,
    endpoint_sampling: Map<String, Value>,
}

impl PreparedEndpoint for PreparedVllmGrpcGenerate {
    fn config(&self) -> &EffectiveEndpointConfig {
        &self.config
    }

    fn supports_grpc_operation(&self) -> bool {
        true
    }

    fn supports_grpc_streaming(&self, streaming: bool) -> bool {
        streaming
    }

    fn renders_all_turns(&self) -> bool {
        true
    }

    fn precomputable_body(&self) -> bool {
        false
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        // The generic endpoint interface still requests a body plan. The gRPC
        // operation below deliberately ignores this empty placeholder and emits
        // only native protobuf bytes onto the wire. Lowering happens once in
        // prepare_grpc_operation, where the typed protobuf is constructed.
        let _ = request;
        Ok(BodyPlan::new())
    }

    fn prepare_grpc_operation(
        &self,
        request: &PreparedRequest<'_>,
        _body: &BodyPlan,
        _store: &dyn SegmentStore,
        overrides: &Overrides,
        request_id: uuid::Uuid,
        capture: RawCapturePolicy,
    ) -> EndpointResult<PreparedGrpcOperation> {
        if !overrides.is_empty() {
            return Err(EndpointError::InvalidRequest(
                "vllm_grpc_generate does not support per-dispatch JSON overrides".into(),
            ));
        }
        let lowered = lower_request(request, &self.endpoint_sampling)?;
        let input = match lowered.input {
            VllmInput::Text(text) => generate_request::Prompt::Text(text),
            VllmInput::Tokens(ids) => generate_request::Prompt::TokenIds(TokenIds { ids }),
        };
        let protobuf = GenerateRequest {
            request_id: request_id.to_string(),
            model: lowered.model,
            prompt: Some(input),
            temperature: lowered.sampling.temperature,
            sampling: Some(lowered.sampling.random),
            decoding: Some(lowered.sampling.decoding),
            stopping: Some(lowered.sampling.stopping),
            response: Some(lowered.sampling.response),
            truncate_prompt_tokens: lowered.sampling.truncate_prompt_tokens,
            ..GenerateRequest::default()
        };
        let application_request =
            GrpcApplicationRequest::new(&GENERATE_METHOD, [Bytes::from(protobuf.encode_to_vec())])
                .map_err(|error| EndpointError::InvalidRequest(error.to_string()))?;
        let request_projection = canonical_request_projection(capture, &protobuf)?;
        // The prompt moves out of the encoded request, so a text dispatch never
        // holds a second copy of it. The projection above only borrows.
        let extracted = match protobuf.prompt {
            Some(generate_request::Prompt::Text(text)) => ExtractedPayload {
                texts: vec![text],
                ..ExtractedPayload::default()
            },
            Some(generate_request::Prompt::TokenIds(ids)) => ExtractedPayload {
                pretokenised_token_count: ids.ids.len() as u64,
                ..ExtractedPayload::default()
            },
            None => ExtractedPayload::default(),
        };
        let cleanup = GrpcOperationCleanup::new(
            vllm_grpc_abort_request(request_id),
            self.headers
                .iter()
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect(),
            format!("{request_id}:abort"),
        );
        Ok(PreparedGrpcOperation::new(
            application_request,
            extracted,
            request_projection,
            Box::new(VllmResponseSequence::new(capture)),
        )
        .with_produces_tokens(true)
        .with_cleanup_control(cleanup))
    }

    fn headers(&self) -> &HeaderList {
        &self.headers
    }

    fn readiness_policy(&self, _model: &str) -> EndpointResult<ReadinessPolicy> {
        Ok(ReadinessPolicy::Unsupported {
            reason: "vllm_grpc_generate readiness is configured by the native control-plane task",
        })
    }

    fn parse_response(&self, _response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        Ok(None)
    }

    fn extract_payload_inputs(&self, _body: &Value) -> ExtractedPayload {
        ExtractedPayload::default()
    }

    fn build_assistant_turn(&self, _record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        Ok(None)
    }

    fn captures_assistant_turn(&self) -> bool {
        true
    }
}

/// Construct the exact native control-plane request for one submitted run.
///
/// The operation carrier retains this provider-encoded control and the runtime
/// sends it only after a submitted generation fails or is cancelled.
pub fn vllm_grpc_abort_request(request_id: uuid::Uuid) -> GrpcApplicationRequest {
    GrpcApplicationRequest::single(
        &ABORT_METHOD,
        Bytes::from(
            AbortRequest {
                request_ids: vec![request_id.to_string()],
            }
            .encode_to_vec(),
        ),
    )
}

enum VllmInput {
    Text(String),
    Tokens(Vec<u32>),
}

struct LoweredRequest {
    input: VllmInput,
    model: String,
    sampling: NativeSampling,
}

fn lower_request(
    request: &PreparedRequest<'_>,
    endpoint_sampling: &Map<String, Value>,
) -> EndpointResult<LoweredRequest> {
    let Some(active_turn) = request.turns().last() else {
        return Err(EndpointError::InvalidRequest(
            "vllm_grpc_generate requires at least one input turn".into(),
        ));
    };
    let active_turn_index = request.turns().len() - 1;
    if request.turns().iter().enumerate().any(|(index, turn)| {
        turn.raw_token_ids.is_some()
            && !turn.texts.is_empty()
            && !is_historical_assistant_turn_with_token_ids(turn, index, active_turn_index)
    }) {
        return Err(EndpointError::InvalidRequest(
            "vllm_grpc_generate cannot accept both text and raw token IDs in one turn".into(),
        ));
    }
    let mut sampling = endpoint_sampling.clone();
    if let Some(max_tokens) = active_turn.max_tokens {
        sampling.insert("max_tokens".into(), Value::from(max_tokens));
    }
    let mut active_extra = active_turn.extra_body.clone().unwrap_or_default();
    let active_sampling = take_sampling_params(&mut active_extra, "turn.extra_body")?;
    reject_extra(&active_extra, "turn.extra_body")?;
    // The active authored extra layer intentionally wins over the typed field
    // and endpoint defaults, matching the endpoint composition precedence.
    sampling.extend(active_sampling);

    let input = if active_turn.raw_token_ids.is_some() {
        if request.system_message().is_some() || request.user_context_message().is_some() {
            return Err(EndpointError::InvalidRequest(
                "vllm_grpc_generate token input cannot include text context or mixed turns".into(),
            ));
        }
        let mut ids = Vec::new();
        for (index, turn) in request.turns().iter().enumerate() {
            let turn_ids = turn.raw_token_ids.as_ref().ok_or_else(|| {
                EndpointError::InvalidRequest(
                    "vllm_grpc_generate token input requires raw token IDs for every turn".into(),
                )
            })?;
            if !turn.images.is_empty()
                || !turn.audios.is_empty()
                || !turn.videos.is_empty()
                || turn.raw_messages.is_some()
                || turn.raw_tools.is_some()
                || turn.raw_system.is_some()
                || turn.raw_payload.is_some()
                || (!turn.texts.is_empty()
                    && !is_historical_assistant_turn_with_token_ids(turn, index, active_turn_index))
            {
                return Err(EndpointError::InvalidRequest(
                    "vllm_grpc_generate token input cannot carry text, messages, tools, or media"
                        .into(),
                ));
            }
            ids.extend(turn_ids);
        }
        if ids.is_empty() {
            return Err(EndpointError::InvalidRequest(
                "vllm_grpc_generate requires non-empty token input".into(),
            ));
        }
        VllmInput::Tokens(ids)
    } else {
        // The active authored turn selects the prompt representation. A
        // earlier assistant reply captured by the native stream retains both
        // representations, so text input renders its text while token input
        // replays its IDs. Other mixed turns remain rejected above.
        // Borrowed parts: `join` writes the prompt once. Owning each part first
        // allocated one copy of every turn's text only for `join` to copy it
        // again into the assembled prompt.
        let mut parts: Vec<&str> = Vec::with_capacity(request.turns().len() + 2);
        if let Some(system) = request.system_message() {
            parts.push(system);
        }
        if let Some(context) = request.user_context_message() {
            parts.push(context);
        }
        for turn in request.turns() {
            parts.push(canonical_text(turn)?);
        }
        VllmInput::Text(parts.join("\n"))
    };
    Ok(LoweredRequest {
        input,
        model: prepared_effective_model(request, active_turn),
        sampling: NativeSampling::from_values(&sampling)?,
    })
}

fn is_historical_assistant_turn_with_token_ids(
    turn: &Turn,
    index: usize,
    active_turn_index: usize,
) -> bool {
    index < active_turn_index
        && turn.role.as_deref() == Some("assistant")
        && turn
            .raw_token_ids
            .as_ref()
            .is_some_and(|ids| !ids.is_empty())
}

fn canonical_text(turn: &Turn) -> EndpointResult<&str> {
    if turn.raw_messages.is_some()
        || turn.raw_tools.is_some()
        || turn.raw_system.is_some()
        || turn.raw_payload.is_some()
        || !turn.images.is_empty()
        || !turn.audios.is_empty()
        || !turn.videos.is_empty()
        || turn.texts.len() != 1
        || turn.texts[0].contents.len() != 1
    {
        return Err(EndpointError::InvalidRequest(
            "vllm_grpc_generate text input requires exactly one canonical text part per turn"
                .into(),
        ));
    }
    Ok(&turn.texts[0].contents[0])
}

struct NativeSampling {
    temperature: Option<f32>,
    random: RandomSampling,
    decoding: DecodingParameters,
    stopping: StoppingCriteria,
    response: ResponseOptions,
    truncate_prompt_tokens: u32,
}

impl NativeSampling {
    fn from_values(values: &Map<String, Value>) -> EndpointResult<Self> {
        const SUPPORTED: &[&str] = &[
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "max_tokens",
            "min_tokens",
            "stop",
            "stop_token_ids",
            "skip_special_tokens",
            "ignore_eos",
            "n",
            "seed",
            "include_stop_str_in_output",
            "logit_bias",
            "truncate_prompt_tokens",
        ];
        for key in values.keys() {
            if !SUPPORTED.contains(&key.as_str()) {
                return Err(EndpointError::InvalidRequest(format!(
                    "sampling_params.{key} is unsupported by native vLLM gRPC"
                )));
            }
        }
        let float = |name: &str| -> EndpointResult<Option<f32>> {
            values
                .get(name)
                .map(|value| {
                    value
                        .as_f64()
                        .filter(|value| value.is_finite())
                        .map(|value| value as f32)
                        .filter(|value| value.is_finite())
                        .ok_or_else(|| {
                            EndpointError::InvalidRequest(format!(
                                "sampling_params.{name} must fit finite float32"
                            ))
                        })
                })
                .transpose()
        };
        let u32_value = |name: &str| -> EndpointResult<Option<u32>> {
            values
                .get(name)
                .map(|value| {
                    value
                        .as_u64()
                        .and_then(|value| u32::try_from(value).ok())
                        .ok_or_else(|| {
                            EndpointError::InvalidRequest(format!(
                                "sampling_params.{name} must be an unsigned 32-bit integer"
                            ))
                        })
                })
                .transpose()
        };
        let bool_value = |name: &str| -> EndpointResult<bool> {
            values
                .get(name)
                .map(|value| {
                    value.as_bool().ok_or_else(|| {
                        EndpointError::InvalidRequest(format!(
                            "sampling_params.{name} must be a boolean"
                        ))
                    })
                })
                .transpose()
                .map(Option::unwrap_or_default)
        };
        let temperature = float("temperature")?;
        let top_p = float("top_p")?.unwrap_or_default();
        let min_p = float("min_p")?.unwrap_or_default();
        let presence_penalty = float("presence_penalty")?.unwrap_or_default();
        let frequency_penalty = float("frequency_penalty")?.unwrap_or_default();
        let repetition_penalty = float("repetition_penalty")?.unwrap_or_default();
        let max_new_tokens = u32_value("max_tokens")?.unwrap_or_default();
        if values.contains_key("max_tokens") && max_new_tokens == 0 {
            return Err(EndpointError::InvalidRequest(
                "sampling_params.max_tokens must be greater than zero".into(),
            ));
        }
        let min_new_tokens = u32_value("min_tokens")?.unwrap_or_default();
        if max_new_tokens != 0 && min_new_tokens > max_new_tokens {
            return Err(EndpointError::InvalidRequest(
                "sampling_params.min_tokens cannot exceed sampling_params.max_tokens".into(),
            ));
        }
        let num_sequences = u32_value("n")?.unwrap_or(1);
        if num_sequences != 1 {
            return Err(EndpointError::InvalidRequest(
                "sampling_params.n must be 1 because vllm_grpc_generate commits one sequence"
                    .into(),
            ));
        }
        let seed = values
            .get("seed")
            .map(|value| {
                value.as_i64().ok_or_else(|| {
                    EndpointError::InvalidRequest(
                        "sampling_params.seed must be a signed 64-bit integer".into(),
                    )
                })
            })
            .transpose()?;
        let stop_strings = string_array(values, "stop")?;
        let stop_token_ids = u32_array(values, "stop_token_ids")?;
        let logit_bias = values
            .get("logit_bias")
            .map(|value| {
                value
                    .as_object()
                    .ok_or_else(|| {
                        EndpointError::InvalidRequest(
                            "sampling_params.logit_bias must be an object".into(),
                        )
                    })?
                    .iter()
                    .map(|(token, bias)| {
                        let token = token.parse::<u32>().map_err(|_| {
                            EndpointError::InvalidRequest(
                                "sampling_params.logit_bias keys must be unsigned 32-bit token IDs"
                                    .into(),
                            )
                        })?;
                        let bias = bias
                            .as_f64()
                            .filter(|value| value.is_finite())
                            .map(|value| value as f32)
                            .filter(|value| value.is_finite())
                            .ok_or_else(|| {
                                EndpointError::InvalidRequest(
                                    "sampling_params.logit_bias values must fit finite float32"
                                        .into(),
                                )
                            })?;
                        Ok((token, bias))
                    })
                    .collect::<EndpointResult<HashMap<_, _>>>()
            })
            .transpose()?
            .unwrap_or_default();
        Ok(Self {
            temperature,
            random: RandomSampling {
                num_sequences,
                top_k: u32_value("top_k")?.unwrap_or_default(),
                top_p,
                min_p,
                seed,
            },
            decoding: DecodingParameters {
                presence_penalty,
                frequency_penalty,
                repetition_penalty,
                logit_bias,
                ..DecodingParameters::default()
            },
            stopping: StoppingCriteria {
                max_new_tokens,
                min_new_tokens,
                stop_token_ids,
                stop_strings,
                include_stop_strings: bool_value("include_stop_str_in_output")?,
                ignore_eos: bool_value("ignore_eos")?,
            },
            response: ResponseOptions {
                output_text: Some(true),
                output_token_ids: true,
                skip_special_tokens: values
                    .get("skip_special_tokens")
                    .map(|_| bool_value("skip_special_tokens"))
                    .transpose()?,
                ..ResponseOptions::default()
            },
            truncate_prompt_tokens: u32_value("truncate_prompt_tokens")?.unwrap_or_default(),
        })
    }
}

fn string_array(values: &Map<String, Value>, name: &str) -> EndpointResult<Vec<String>> {
    values
        .get(name)
        .map(|value| {
            value
                .as_array()
                .ok_or_else(|| {
                    EndpointError::InvalidRequest(format!(
                        "sampling_params.{name} must be an array"
                    ))
                })?
                .iter()
                .map(|value| {
                    value
                        .as_str()
                        .filter(|value| !value.is_empty())
                        .map(str::to_owned)
                        .ok_or_else(|| {
                            EndpointError::InvalidRequest(format!(
                                "sampling_params.{name} entries must be non-empty strings"
                            ))
                        })
                })
                .collect()
        })
        .transpose()
        .map(Option::unwrap_or_default)
}

fn u32_array(values: &Map<String, Value>, name: &str) -> EndpointResult<Vec<u32>> {
    values
        .get(name)
        .map(|value| {
            value
                .as_array()
                .ok_or_else(|| {
                    EndpointError::InvalidRequest(format!(
                        "sampling_params.{name} must be an array"
                    ))
                })?
                .iter()
                .map(|value| {
                    value
                        .as_u64()
                        .and_then(|value| u32::try_from(value).ok())
                        .ok_or_else(|| {
                            EndpointError::InvalidRequest(format!(
                                "sampling_params.{name} entries must be unsigned 32-bit integers"
                            ))
                        })
                })
                .collect()
        })
        .transpose()
        .map(Option::unwrap_or_default)
}

struct VllmResponseSequence {
    capture: RawCapturePolicy,
    seen_response: bool,
    prompt_tokens: Option<u32>,
    terminal: Option<FinishInfo>,
    text: String,
    token_ids: Vec<u32>,
}

impl VllmResponseSequence {
    fn new(capture: RawCapturePolicy) -> Self {
        Self {
            capture,
            seen_response: false,
            prompt_tokens: None,
            terminal: None,
            text: String::new(),
            token_ids: Vec::new(),
        }
    }

    fn projection(&self, response: &GenerateResponse) -> EndpointResult<Option<Bytes>> {
        self.capture
            .is_enabled()
            .then(|| {
                serde_json::to_vec(&canonical_response(response))
                    .map(Bytes::from)
                    .map_err(|error| EndpointError::Serialization(error.to_string()))
            })
            .transpose()
    }

    fn usage(&self, finish: &FinishInfo) -> Value {
        let completion_tokens = finish.num_output_tokens;
        match self.prompt_tokens {
            Some(prompt_tokens) => json!({
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens.saturating_add(completion_tokens),
            }),
            None => json!({"completion_tokens": completion_tokens}),
        }
    }
}

impl GrpcResponseSequence for VllmResponseSequence {
    fn decode(&mut self, frame: &GrpcResponseFrame) -> EndpointResult<GrpcFrameDecode> {
        if self.terminal.is_some() {
            return Err(EndpointError::InvalidResponse(
                "native vLLM stream emitted a frame after FinishInfo".into(),
            ));
        }
        let response = GenerateResponse::decode(frame.payload().as_ref())
            .map_err(|error| EndpointError::Serialization(error.to_string()))?;
        if response.prompt_info.is_some() && self.seen_response {
            return Err(EndpointError::InvalidResponse(
                "native vLLM PromptInfo is allowed only on the first response".into(),
            ));
        }
        self.seen_response = true;
        let projection = self.projection(&response)?;
        let prompt_info = response.prompt_info;
        if let Some(info) = &prompt_info {
            self.prompt_tokens = Some(info.num_prompt_tokens);
        }
        let Some(output) = response.outputs else {
            if prompt_info.is_some() {
                return Ok(GrpcFrameDecode {
                    projection,
                    outcome: GrpcFrameOutcome::Control,
                });
            }
            return Err(EndpointError::InvalidResponse(
                "native vLLM response is missing SequenceOutput".into(),
            ));
        };
        if output.index != 0 {
            return Err(EndpointError::InvalidResponse(format!(
                "vllm_grpc_generate supports only output index zero, got {}",
                output.index
            )));
        }
        if output.num_tokens as usize != output.token_ids.len() {
            return Err(EndpointError::InvalidResponse(
                "native vLLM SequenceOutput.num_tokens does not match token_ids".into(),
            ));
        }
        self.text.push_str(&output.text);
        self.token_ids.extend(output.token_ids.iter().copied());
        let terminal = output.finish_info;
        if let Some(finish) = &terminal {
            let reason =
                finish_info::FinishReason::try_from(finish.finish_reason).map_err(|_| {
                    EndpointError::InvalidResponse(
                        "native vLLM FinishInfo has an unknown reason".into(),
                    )
                })?;
            if reason == finish_info::FinishReason::NotFinished {
                return Err(EndpointError::InvalidResponse(
                    "native vLLM FinishInfo cannot use NOT_FINISHED".into(),
                ));
            }
        }
        let usage = terminal.as_ref().map(|finish| self.usage(finish));
        let data = (!output.text.is_empty()).then_some(ResponseData::Text { text: output.text });
        self.terminal = terminal;
        Ok(GrpcFrameDecode {
            projection,
            outcome: GrpcFrameOutcome::Semantic(Box::new(ParsedResponse {
                data,
                usage,
                // `Some([])` is distinct from no token-native response fact:
                // an immediate successful EOS must remain replayable as an
                // empty earlier assistant span on the next token turn.
                output_token_ids: Some(output.token_ids),
                ..ParsedResponse::default()
            })),
        })
    }

    fn finish(self: Box<Self>, end: GrpcTransportEnd) -> EndpointResult<GrpcSequenceCommit> {
        if !(200..300).contains(&end.status.http_status) {
            return Err(EndpointError::InvalidResponse(format!(
                "native vLLM gRPC response ended with status {} ({}) mapped to HTTP {}",
                end.status.code, end.status.message, end.status.http_status
            )));
        }
        let finish = self.terminal.as_ref().ok_or_else(|| {
            EndpointError::InvalidResponse(
                "native vLLM stream requires a terminal SequenceOutput.finish_info".into(),
            )
        })?;
        let reason = finish_info::FinishReason::try_from(finish.finish_reason).map_err(|_| {
            EndpointError::InvalidResponse("native vLLM FinishInfo has an unknown reason".into())
        })?;
        if reason == finish_info::FinishReason::Aborted {
            return Err(EndpointError::InvalidResponse(
                "native vLLM stream was aborted and cannot commit an assistant turn".into(),
            ));
        }
        if finish.num_output_tokens as usize != self.token_ids.len() {
            return Err(EndpointError::InvalidResponse(
                "native vLLM FinishInfo.num_output_tokens does not match streamed token IDs".into(),
            ));
        }
        let VllmResponseSequence {
            text, token_ids, ..
        } = *self;
        // A generated ID span can decode to empty text. Keep its canonical
        // empty text part replayable by a later text-authored request; only
        // immediate EOS with no IDs retains the token-only empty sentinel.
        let has_output = !text.is_empty() || !token_ids.is_empty();
        let assistant_turn = Some(Turn {
            role: Some("assistant".into()),
            texts: has_output
                .then(|| crate::endpoints::models::Media::new(vec![text]))
                .into_iter()
                .collect(),
            raw_token_ids: Some(token_ids),
            ..Turn::default()
        });
        Ok(GrpcSequenceCommit { assistant_turn })
    }
}

fn canonical_request_projection(
    capture: RawCapturePolicy,
    request: &GenerateRequest,
) -> EndpointResult<Option<Bytes>> {
    if !capture.is_enabled() {
        return Ok(None);
    }
    let prompt = match request.prompt.as_ref() {
        Some(generate_request::Prompt::Text(text)) => json!({"text": text}),
        Some(generate_request::Prompt::TokenIds(ids)) => json!({"token_ids": ids.ids}),
        None => Value::Null,
    };
    let random = request.sampling.as_ref().map(|sampling| {
        json!({
            "num_sequences": sampling.num_sequences,
            "top_k": sampling.top_k,
            "top_p": sampling.top_p,
            "min_p": sampling.min_p,
            "seed": sampling.seed,
        })
    });
    let decoding = request.decoding.as_ref().map(|decoding| {
        let logit_bias = decoding
            .logit_bias
            .iter()
            .map(|(token, bias)| (token.to_string(), Value::from(*bias)))
            .collect::<BTreeMap<_, _>>();
        json!({
            "presence_penalty": decoding.presence_penalty,
            "frequency_penalty": decoding.frequency_penalty,
            "repetition_penalty": decoding.repetition_penalty,
            "logit_bias": logit_bias,
        })
    });
    let stopping = request.stopping.as_ref().map(|stopping| {
        json!({
            "max_new_tokens": stopping.max_new_tokens,
            "min_new_tokens": stopping.min_new_tokens,
            "stop_token_ids": stopping.stop_token_ids,
            "stop_strings": stopping.stop_strings,
            "include_stop_strings": stopping.include_stop_strings,
            "ignore_eos": stopping.ignore_eos,
        })
    });
    let response = request.response.as_ref().map(|response| {
        json!({
            "output_text": response.output_text,
            "output_token_ids": response.output_token_ids,
            "skip_special_tokens": response.skip_special_tokens,
        })
    });
    serde_json::to_vec(&json!({
        "request_id": request.request_id,
        "model": request.model,
        "prompt": prompt,
        "temperature": request.temperature,
        "sampling": random,
        "decoding": decoding,
        "stopping": stopping,
        "response": response,
        "truncate_prompt_tokens": request.truncate_prompt_tokens,
    }))
    .map(Bytes::from)
    .map(Some)
    .map_err(|error| EndpointError::Serialization(error.to_string()))
}

fn canonical_response(response: &GenerateResponse) -> Value {
    let mut projection = Map::new();
    if let Some(prompt) = &response.prompt_info {
        projection.insert("prompt_info".into(), canonical_prompt_info(prompt));
    }
    if let Some(output) = &response.outputs {
        projection.insert(
            "outputs".into(),
            json!({
                "index": output.index,
                "text": output.text,
                "num_tokens": output.num_tokens,
                "token_ids": output.token_ids,
                "logprobs": output.logprobs,
                "ranks": output.ranks,
                "candidate_tokens": canonical_candidate_tokens(&output.candidate_tokens),
                "finish_info": output.finish_info.as_ref().map(canonical_finish_info),
            }),
        );
    }
    Value::Object(projection)
}

fn canonical_prompt_info(prompt: &crate::grpc_protocols::vllm::PromptInfo) -> Value {
    json!({
        "num_prompt_tokens": prompt.num_prompt_tokens,
        "token_ids": prompt.token_ids,
        "logprobs": prompt.logprobs,
        "ranks": prompt.ranks,
        "candidate_tokens": canonical_candidate_tokens(&prompt.candidate_tokens),
    })
}

fn canonical_candidate_tokens(
    candidates: &[crate::grpc_protocols::vllm::CandidateTokenInfo],
) -> Value {
    Value::Array(
        candidates
            .iter()
            .map(|candidate| {
                json!({"tokens": candidate.tokens.iter().map(|token| json!({
                    "id": token.id,
                    "logprob": token.logprob,
                    "rank": token.rank,
                })).collect::<Vec<_>>()})
            })
            .collect(),
    )
}

fn canonical_finish_info(finish: &FinishInfo) -> Value {
    let reason = finish_info::FinishReason::try_from(finish.finish_reason)
        .map(|reason| reason.as_str_name())
        .unwrap_or("UNKNOWN");
    let stop_reason = match &finish.stop_reason {
        Some(finish_info::StopReason::StopTokenId(token_id)) => json!({"stop_token_id": token_id}),
        Some(finish_info::StopReason::EosTokenId(token_id)) => json!({"eos_token_id": token_id}),
        Some(finish_info::StopReason::StopString(stop_string)) => {
            json!({"stop_string": stop_string})
        }
        None => Value::Null,
    };
    json!({
        "num_output_tokens": finish.num_output_tokens,
        "finish_reason": reason,
        "stop_reason": stop_reason,
        "kv_transfer_params": finish.kv_transfer_params.as_ref().map(canonical_protobuf_struct),
        "ec_transfer_params": finish.ec_transfer_params.as_ref().map(canonical_protobuf_struct),
    })
}

fn canonical_protobuf_struct(structure: &ProtobufStruct) -> Value {
    Value::Object(
        structure
            .fields
            .iter()
            .map(|(key, value)| (key.clone(), canonical_protobuf_value(value)))
            .collect(),
    )
}

fn canonical_protobuf_value(value: &ProtobufValue) -> Value {
    match value.kind.as_ref() {
        Some(ProtobufKind::NullValue(_)) | None => Value::Null,
        Some(ProtobufKind::NumberValue(number)) => serde_json::Number::from_f64(*number)
            .map(Value::Number)
            .unwrap_or_else(|| Value::String(number.to_string())),
        Some(ProtobufKind::StringValue(string)) => Value::String(string.clone()),
        Some(ProtobufKind::BoolValue(boolean)) => Value::Bool(*boolean),
        Some(ProtobufKind::StructValue(structure)) => canonical_protobuf_struct(structure),
        Some(ProtobufKind::ListValue(list)) => {
            Value::Array(list.values.iter().map(canonical_protobuf_value).collect())
        }
    }
}

fn reject_extra(extra: &Map<String, Value>, owner: &str) -> EndpointResult<()> {
    if let Some(field) = extra.keys().next() {
        Err(EndpointError::InvalidRequest(format!(
            "{owner}.{field} is unsupported by vllm_grpc_generate"
        )))
    } else {
        Ok(())
    }
}

fn as_config(error: EndpointError) -> EndpointError {
    match error {
        EndpointError::InvalidRequest(message) => EndpointError::InvalidConfig(message),
        error => error,
    }
}

fn validate_grpc_base_url(raw: &str) -> EndpointResult<()> {
    let url = Url::parse(raw).map_err(|_| {
        EndpointError::InvalidConfig(
            "vllm_grpc_generate URLs must be grpc:// or grpcs:// bare authorities".into(),
        )
    })?;
    if !matches!(url.scheme(), "grpc" | "grpcs") || url.host().is_none() {
        return Err(EndpointError::InvalidConfig(
            "vllm_grpc_generate URLs must be grpc:// or grpcs:// bare authorities".into(),
        ));
    }
    if !url.username().is_empty()
        || url.password().is_some()
        || !matches!(url.path(), "" | "/")
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(EndpointError::InvalidConfig(
            "vllm_grpc_generate URLs must contain only a scheme and authority".into(),
        ));
    }
    Ok(())
}
