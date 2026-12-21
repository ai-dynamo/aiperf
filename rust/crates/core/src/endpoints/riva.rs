// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runner-protocol-v2-only NVIDIA Riva endpoint factories.
//!
//! The factories use the open [`crate::endpoints::EndpointFactory`] seam;
//! protobuf RPC bindings live in `aiperf_engine::transports::grpc`.

use crate::model::exchange::headers::HeaderList;
use std::fmt;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
#[cfg(feature = "grpc-riva")]
use bytes::Bytes;
#[cfg(feature = "grpc-riva")]
use prost::Message;
#[cfg(feature = "grpc-riva")]
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::endpoints::config::{EffectiveEndpointConfig, RawEndpointConfig};
use crate::endpoints::contract::bearer_headers;
use crate::endpoints::models::{
    AudioResponseData, EndpointError, EndpointResult, ExtractedPayload, ParsedResponse,
    RequestRecord, ResponseData, ServerResponse, Turn,
};
use crate::endpoints::openai::{joined_text, turn_texts};
use crate::endpoints::registry::{
    EndpointFactory, PreparedEndpoint, PreparedRequest, ReadinessPolicy,
};
#[cfg(feature = "grpc-riva")]
use crate::endpoints::registry::{
    GrpcFrameDecode, GrpcFrameOutcome, GrpcResponseSequence, GrpcSequenceCommit,
    PreparedGrpcOperation, RawCapturePolicy,
};
#[cfg(feature = "grpc-riva")]
use crate::grpc_protocols::riva::riva_proto::{
    AnalyzeIntentResponse, Classification, NaturalQueryResponse, RecognizeResponse,
    StreamingRecognizeResponse, SynthesizeSpeechResponse, TextClassResponse, TextTransformResponse,
    TokenClassResponse, TokenClassValue,
};
#[cfg(feature = "grpc-riva")]
use crate::grpc_protocols::riva::{
    ANALYZE_ENTITIES, ANALYZE_INTENT, ASR_BIDI, ASR_UNARY, NATURAL_QUERY, PUNCTUATE_TEXT,
    TEXT_CLASSIFY, TOKEN_CLASSIFY, TRANSFORM_TEXT, TTS_STREAM, TTS_UNARY,
};
#[cfg(feature = "grpc-riva")]
use crate::grpc_protocols::{GrpcApplicationRequest, GrpcResponseFrame, GrpcTransportEnd};
#[cfg(feature = "grpc-riva")]
use crate::model::exchange::endpoint::Overrides;
use crate::segment_store::body_plan::BodyPlan;
#[cfg(feature = "grpc-riva")]
use crate::segment_store::body_plan::JsonBodyMaterializer;
#[cfg(feature = "grpc-riva")]
use crate::segment_store::segment::SegmentStore;

#[cfg(feature = "grpc-riva")]
mod grpc;
#[cfg(feature = "grpc-riva")]
use self::grpc::{
    encode_analyze_entities_request, encode_analyze_intent_request, encode_asr_request,
    encode_asr_stream_requests, encode_natural_query_request, encode_text_classify_request,
    encode_token_classify_request, encode_transform_text_request, encode_tts_request,
};

mod asr;
pub use asr::*;
mod tts;
pub use tts::*;
mod text_classify;
pub use text_classify::*;
mod token_classify;
pub use token_classify::*;
mod transform_text;
pub use transform_text::*;
mod punctuate_text;
pub use punctuate_text::*;
mod natural_query;
pub use natural_query::*;
mod analyze_intent;
pub use analyze_intent::*;
mod analyze_entities;
pub use analyze_entities::*;

#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg(feature = "grpc-riva")]
pub(crate) enum RivaGrpcResponseKind {
    Asr {
        streaming: bool,
    },
    Tts {
        sample_rate_hz: u32,
        encoding: String,
    },
    TextClassify,
    TokenClassify,
    TransformText,
    NaturalQuery,
    AnalyzeIntent,
    AnalyzeEntities,
}

#[derive(Debug)]
#[cfg(feature = "grpc-riva")]
pub(crate) struct RivaGrpcResponseSequence {
    kind: RivaGrpcResponseKind,
    capture: RawCapturePolicy,
}

#[cfg(feature = "grpc-riva")]
impl RivaGrpcResponseSequence {
    pub(crate) const fn new(kind: RivaGrpcResponseKind, capture: RawCapturePolicy) -> Self {
        Self { kind, capture }
    }

    fn decode_payload(&self, payload: &[u8]) -> EndpointResult<GrpcFrameDecode> {
        match &self.kind {
            RivaGrpcResponseKind::Asr { streaming } => self.decode_asr(payload, *streaming),
            RivaGrpcResponseKind::Tts {
                sample_rate_hz,
                encoding,
            } => self.decode_tts(payload, *sample_rate_hz, encoding),
            RivaGrpcResponseKind::TextClassify => self.decode_text_classify(payload),
            RivaGrpcResponseKind::TokenClassify | RivaGrpcResponseKind::AnalyzeEntities => {
                self.decode_token_classify(payload)
            }
            RivaGrpcResponseKind::TransformText => self.decode_transform_text(payload),
            RivaGrpcResponseKind::NaturalQuery => self.decode_natural_query(payload),
            RivaGrpcResponseKind::AnalyzeIntent => self.decode_analyze_intent(payload),
        }
    }

    fn decode_asr(&self, payload: &[u8], streaming: bool) -> EndpointResult<GrpcFrameDecode> {
        if streaming {
            let response = StreamingRecognizeResponse::decode(payload)
                .map_err(|error| riva_decode_error("streaming ASR", error))?;
            let transcript = if self.capture.is_enabled() {
                top_transcripts(
                    response
                        .results
                        .iter()
                        .map(|result| result.alternatives.as_slice()),
                )
            } else {
                String::new()
            };
            // Interim hypotheses replace one another, not append to the final
            // transcript. Preserve all raw results, but contribute each final
            // segment exactly once, including repeated or prefix-sharing ones.
            let final_transcript = response
                .results
                .iter()
                .filter(|result| result.is_final)
                .filter_map(|result| result.alternatives.first())
                .map(|alternative| alternative.transcript.as_str())
                .collect::<String>();
            let results = response
                .results
                .iter()
                .map(|result| {
                    Ok(StreamingAsrResultProjection {
                        alternatives: alternative_projections(&result.alternatives)?,
                        is_final: result.is_final,
                        stability: finite_f32(result.stability, "Riva ASR stability")?,
                    })
                })
                .collect::<EndpointResult<Vec<_>>>()?;
            let projection = self.capture_projection(&StreamingAsrProjection {
                transcript: &transcript,
                is_final: response.results.iter().any(|result| result.is_final),
                results,
            })?;
            return Ok(frame_decode(
                (!final_transcript.is_empty()).then(|| ResponseData::Text {
                    text: final_transcript,
                }),
                projection,
            ));
        }

        let response =
            RecognizeResponse::decode(payload).map_err(|error| riva_decode_error("ASR", error))?;
        let transcript = top_transcripts(
            response
                .results
                .iter()
                .map(|result| result.alternatives.as_slice()),
        );
        let results = response
            .results
            .iter()
            .map(|result| {
                Ok(AsrResultProjection {
                    alternatives: alternative_projections(&result.alternatives)?,
                })
            })
            .collect::<EndpointResult<Vec<_>>>()?;
        let projection = self.capture_projection(&AsrProjection {
            transcript: &transcript,
            results,
        })?;
        Ok(frame_decode(
            (!transcript.is_empty()).then(|| ResponseData::Text { text: transcript }),
            projection,
        ))
    }

    fn decode_tts(
        &self,
        payload: &[u8],
        sample_rate_hz: u32,
        encoding: &str,
    ) -> EndpointResult<GrpcFrameDecode> {
        let response = SynthesizeSpeechResponse::decode(payload)
            .map_err(|error| riva_decode_error("TTS", error))?;
        let projection = if self.capture.is_enabled() {
            let audio = STANDARD.encode(&response.audio);
            let meta = response
                .meta
                .as_ref()
                .filter(|meta| !meta.text.is_empty())
                .map(|meta| TtsMetaProjection {
                    text: &meta.text,
                    processed_text: &meta.processed_text,
                });
            Some(canonical_projection(&TtsProjection {
                audio: &audio,
                meta,
            })?)
        } else {
            None
        };
        let duration_ms = (encoding == "LINEAR_PCM" && sample_rate_hz > 0)
            .then(|| response.audio.len() as f64 / 2.0 / f64::from(sample_rate_hz) * 1_000.0);
        let data = (!response.audio.is_empty()).then(|| {
            ResponseData::Audio(AudioResponseData {
                audio_bytes: response.audio,
                sample_rate_hz,
                encoding: encoding.to_string(),
                duration_ms,
            })
        });
        Ok(frame_decode(data, projection))
    }

    fn decode_text_classify(&self, payload: &[u8]) -> EndpointResult<GrpcFrameDecode> {
        let response = TextClassResponse::decode(payload)
            .map_err(|error| riva_decode_error("text-classification", error))?;
        let projection = TextClassProjection {
            results: response
                .results
                .iter()
                .map(|result| {
                    Ok(TextClassResultProjection {
                        labels: classification_projections(&result.labels)?,
                    })
                })
                .collect::<EndpointResult<Vec<_>>>()?,
        };
        self.json_text_frame(&projection)
    }

    fn decode_token_classify(&self, payload: &[u8]) -> EndpointResult<GrpcFrameDecode> {
        let response = TokenClassResponse::decode(payload)
            .map_err(|error| riva_decode_error("token-classification", error))?;
        let projection = TokenClassProjection {
            results: response
                .results
                .iter()
                .map(|sequence| {
                    Ok(TokenClassSequenceProjection {
                        tokens: token_projections(&sequence.results)?,
                    })
                })
                .collect::<EndpointResult<Vec<_>>>()?,
        };
        self.json_text_frame(&projection)
    }

    fn decode_transform_text(&self, payload: &[u8]) -> EndpointResult<GrpcFrameDecode> {
        let response = TextTransformResponse::decode(payload)
            .map_err(|error| riva_decode_error("text-transformation", error))?;
        let projection = self.capture_projection(&TextsProjection {
            texts: &response.text,
        })?;
        let text = response.text.join(" ");
        Ok(frame_decode(
            (!text.is_empty()).then(|| ResponseData::Text { text }),
            projection,
        ))
    }

    fn decode_natural_query(&self, payload: &[u8]) -> EndpointResult<GrpcFrameDecode> {
        let response = NaturalQueryResponse::decode(payload)
            .map_err(|error| riva_decode_error("natural-query", error))?;
        let results = response
            .results
            .iter()
            .map(|result| {
                Ok(NaturalQueryResultProjection {
                    answer: &result.answer,
                    score: finite_f32(result.score, "Riva natural-query score")?,
                })
            })
            .collect::<EndpointResult<Vec<_>>>()?;
        let projection = self.capture_projection(&NaturalQueryProjection { results })?;
        let data = response.results.first().map(|result| ResponseData::Text {
            text: result.answer.clone(),
        });
        Ok(frame_decode(data, projection))
    }

    fn decode_analyze_intent(&self, payload: &[u8]) -> EndpointResult<GrpcFrameDecode> {
        let response = AnalyzeIntentResponse::decode(payload)
            .map_err(|error| riva_decode_error("intent-analysis", error))?;
        let intent = response
            .intent
            .as_ref()
            .map(classification_projection)
            .transpose()?
            .unwrap_or(ClassificationProjection {
                class_name: "",
                score: 0.0,
            });
        let domain = response
            .domain
            .as_ref()
            .filter(|domain| !domain.class_name.is_empty())
            .map(classification_projection)
            .transpose()?;
        let projection = AnalyzeIntentProjection {
            intent,
            slots: token_projections(&response.slots)?,
            domain,
        };
        self.json_text_frame(&projection)
    }

    fn json_text_frame<T: Serialize>(&self, value: &T) -> EndpointResult<GrpcFrameDecode> {
        let bytes = canonical_projection(value)?;
        let text = String::from_utf8(bytes.to_vec()).map_err(|error| {
            EndpointError::InvalidResponse(format!("serialize Riva response as UTF-8: {error}"))
        })?;
        let projection = self.capture.is_enabled().then_some(bytes);
        Ok(frame_decode(Some(ResponseData::Text { text }), projection))
    }

    fn capture_projection<T: Serialize>(&self, value: &T) -> EndpointResult<Option<Bytes>> {
        self.capture
            .is_enabled()
            .then(|| canonical_projection(value))
            .transpose()
    }
}

#[cfg(feature = "grpc-riva")]
impl GrpcResponseSequence for RivaGrpcResponseSequence {
    fn decode(&mut self, frame: &GrpcResponseFrame) -> EndpointResult<GrpcFrameDecode> {
        self.decode_payload(frame.payload())
    }

    fn finish(self: Box<Self>, end: GrpcTransportEnd) -> EndpointResult<GrpcSequenceCommit> {
        if !(200..300).contains(&end.status.http_status) {
            return Err(EndpointError::InvalidResponse(format!(
                "Riva gRPC response ended with native status {} ({}) mapped to HTTP {}",
                end.status.code, end.status.message, end.status.http_status
            )));
        }
        Ok(GrpcSequenceCommit::default())
    }
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct AlternativeProjection<'a> {
    transcript: &'a str,
    confidence: f32,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct AsrResultProjection<'a> {
    alternatives: Vec<AlternativeProjection<'a>>,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct AsrProjection<'a> {
    transcript: &'a str,
    results: Vec<AsrResultProjection<'a>>,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct StreamingAsrResultProjection<'a> {
    alternatives: Vec<AlternativeProjection<'a>>,
    is_final: bool,
    stability: f32,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct StreamingAsrProjection<'a> {
    transcript: &'a str,
    is_final: bool,
    results: Vec<StreamingAsrResultProjection<'a>>,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct TtsMetaProjection<'a> {
    text: &'a str,
    processed_text: &'a str,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct TtsProjection<'a> {
    audio: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    meta: Option<TtsMetaProjection<'a>>,
}

#[derive(Clone, Copy, Serialize)]
#[cfg(feature = "grpc-riva")]
struct ClassificationProjection<'a> {
    class_name: &'a str,
    score: f32,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct TextClassResultProjection<'a> {
    labels: Vec<ClassificationProjection<'a>>,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct TextClassProjection<'a> {
    results: Vec<TextClassResultProjection<'a>>,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct TokenProjection<'a> {
    token: &'a str,
    labels: Vec<ClassificationProjection<'a>>,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct TokenClassSequenceProjection<'a> {
    tokens: Vec<TokenProjection<'a>>,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct TokenClassProjection<'a> {
    results: Vec<TokenClassSequenceProjection<'a>>,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct TextsProjection<'a> {
    texts: &'a [String],
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct NaturalQueryResultProjection<'a> {
    answer: &'a str,
    score: f32,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct NaturalQueryProjection<'a> {
    results: Vec<NaturalQueryResultProjection<'a>>,
}

#[derive(Serialize)]
#[cfg(feature = "grpc-riva")]
struct AnalyzeIntentProjection<'a> {
    intent: ClassificationProjection<'a>,
    slots: Vec<TokenProjection<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    domain: Option<ClassificationProjection<'a>>,
}

#[cfg(feature = "grpc-riva")]
fn frame_decode(data: Option<ResponseData>, projection: Option<Bytes>) -> GrpcFrameDecode {
    GrpcFrameDecode {
        projection,
        outcome: data
            .map(|data| GrpcFrameOutcome::Semantic(Box::new(parsed(0, Some(data)))))
            .unwrap_or(GrpcFrameOutcome::Control),
    }
}

#[cfg(feature = "grpc-riva")]
fn canonical_projection(value: &impl Serialize) -> EndpointResult<Bytes> {
    serde_json::to_vec(value).map(Bytes::from).map_err(|error| {
        EndpointError::InvalidResponse(format!("serialize Riva response projection: {error}"))
    })
}

#[cfg(feature = "grpc-riva")]
fn riva_decode_error(label: &str, error: prost::DecodeError) -> EndpointError {
    EndpointError::InvalidResponse(format!("decode Riva {label} protobuf: {error}"))
}

#[cfg(feature = "grpc-riva")]
fn finite_f32(value: f32, label: &str) -> EndpointResult<f32> {
    value
        .is_finite()
        .then_some(value)
        .ok_or_else(|| EndpointError::InvalidResponse(format!("{label} is non-finite")))
}

#[cfg(feature = "grpc-riva")]
fn alternative_projections(
    values: &[crate::grpc_protocols::riva::riva_proto::SpeechRecognitionAlternative],
) -> EndpointResult<Vec<AlternativeProjection<'_>>> {
    values
        .iter()
        .map(|value| {
            Ok(AlternativeProjection {
                transcript: &value.transcript,
                confidence: finite_f32(value.confidence, "Riva ASR confidence")?,
            })
        })
        .collect()
}

#[cfg(feature = "grpc-riva")]
fn classification_projection(
    value: &Classification,
) -> EndpointResult<ClassificationProjection<'_>> {
    Ok(ClassificationProjection {
        class_name: &value.class_name,
        score: finite_f32(value.score, "Riva classification score")?,
    })
}

#[cfg(feature = "grpc-riva")]
fn classification_projections(
    values: &[Classification],
) -> EndpointResult<Vec<ClassificationProjection<'_>>> {
    values.iter().map(classification_projection).collect()
}

#[cfg(feature = "grpc-riva")]
fn token_projections(values: &[TokenClassValue]) -> EndpointResult<Vec<TokenProjection<'_>>> {
    values
        .iter()
        .map(|value| {
            Ok(TokenProjection {
                token: &value.token,
                labels: classification_projections(&value.label)?,
            })
        })
        .collect()
}

#[cfg(feature = "grpc-riva")]
fn top_transcripts<'a>(
    results: impl IntoIterator<
        Item = &'a [crate::grpc_protocols::riva::riva_proto::SpeechRecognitionAlternative],
    >,
) -> String {
    results
        .into_iter()
        .filter_map(|alternatives| alternatives.first())
        .map(|alternative| alternative.transcript.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

trait RivaPreparedBehavior: fmt::Debug + Send + Sync {
    fn prepared_image_count(&self) -> Option<u32> {
        None
    }

    fn graph_input_consumption(&self) -> Option<crate::endpoints::registry::GraphInputConsumption> {
        None
    }

    fn needs_graph_logical_text(&self) -> bool {
        false
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value>;
    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>>;
    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload;
}

trait RivaBehaviorFactory: RivaPreparedBehavior + Sized + 'static {
    fn prepare(config: &RawEndpointConfig) -> EndpointResult<Self>;
}

#[derive(Debug)]
struct PreparedRivaEndpoint {
    config: EffectiveEndpointConfig,
    headers: HeaderList,
    behavior: Box<dyn RivaPreparedBehavior>,
}
impl PreparedRivaEndpoint {
    fn new(
        config: EffectiveEndpointConfig,
        behavior: Box<dyn RivaPreparedBehavior>,
    ) -> EndpointResult<Self> {
        let headers = bearer_headers(config.as_raw())?;
        Ok(Self {
            config,
            headers,
            behavior,
        })
    }
}

impl PreparedEndpoint for PreparedRivaEndpoint {
    fn prepared_image_count(&self, _request: &PreparedRequest<'_>) -> Option<u32> {
        self.behavior.prepared_image_count()
    }

    fn graph_input_consumption(&self) -> Option<crate::endpoints::registry::GraphInputConsumption> {
        self.behavior.graph_input_consumption()
    }

    fn needs_graph_logical_text(&self) -> bool {
        self.behavior.needs_graph_logical_text()
    }

    fn config(&self) -> &EffectiveEndpointConfig {
        &self.config
    }

    #[cfg(feature = "grpc-riva")]
    fn supports_grpc_operation(&self) -> bool {
        true
    }

    #[cfg(feature = "grpc-riva")]
    fn supports_grpc_streaming(&self, _streaming: bool) -> bool {
        true
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<BodyPlan> {
        // Riva behaviors author a complete JSON object; wrap it once into a plan
        // while keeping their authoring seam value-shaped.
        let value = self.behavior.format_payload(request)?;
        let object = value.as_object().ok_or_else(|| {
            EndpointError::InvalidRequest("Riva endpoint body must be a JSON object".into())
        })?;
        Ok(BodyPlan::from_object(object)?)
    }

    #[cfg(feature = "grpc-riva")]
    fn prepare_grpc_operation(
        &self,
        request: &PreparedRequest<'_>,
        body: &BodyPlan,
        store: &dyn SegmentStore,
        overrides: &Overrides,
        request_id: uuid::Uuid,
        capture: RawCapturePolicy,
    ) -> EndpointResult<PreparedGrpcOperation> {
        if !overrides.is_empty() {
            return Err(EndpointError::InvalidRequest(
                "Riva gRPC does not support dispatch overrides".into(),
            ));
        }
        let body = JsonBodyMaterializer::materialize(body, store, overrides)
            .map_err(|error| EndpointError::Serialization(error.to_string()))?;
        let model_name = request.primary_model_name();
        let request_id = request_id.to_string();
        let streaming = self.config.as_raw().streaming;
        let endpoint_id = self.descriptor().id;

        let (method, messages, extracted, response_kind) = match endpoint_id {
            "riva_asr" if streaming => {
                let encoded = encode_asr_stream_requests(&body, model_name, &request_id)?;
                (
                    ASR_BIDI,
                    encoded.messages,
                    encoded.extracted,
                    RivaGrpcResponseKind::Asr { streaming: true },
                )
            }
            "riva_asr" => {
                let encoded = encode_asr_request(&body, model_name, &request_id)?;
                (
                    ASR_UNARY,
                    encoded.messages,
                    encoded.extracted,
                    RivaGrpcResponseKind::Asr { streaming: false },
                )
            }
            "riva_tts" => {
                let method = if streaming { TTS_STREAM } else { TTS_UNARY };
                let encoded = encode_tts_request(&body, model_name, &request_id)?;
                (
                    method,
                    encoded.request.messages,
                    encoded.request.extracted,
                    RivaGrpcResponseKind::Tts {
                        sample_rate_hz: encoded.sample_rate_hz,
                        encoding: encoded.encoding,
                    },
                )
            }
            "riva_text_classify" => {
                let encoded = encode_text_classify_request(&body, model_name, &request_id)?;
                (
                    TEXT_CLASSIFY,
                    encoded.messages,
                    encoded.extracted,
                    RivaGrpcResponseKind::TextClassify,
                )
            }
            "riva_token_classify" => {
                let encoded = encode_token_classify_request(&body, model_name, &request_id)?;
                (
                    TOKEN_CLASSIFY,
                    encoded.messages,
                    encoded.extracted,
                    RivaGrpcResponseKind::TokenClassify,
                )
            }
            "riva_transform_text" => {
                let encoded = encode_transform_text_request(&body, model_name, &request_id)?;
                (
                    TRANSFORM_TEXT,
                    encoded.messages,
                    encoded.extracted,
                    RivaGrpcResponseKind::TransformText,
                )
            }
            "riva_punctuate_text" => {
                let encoded = encode_transform_text_request(&body, model_name, &request_id)?;
                (
                    PUNCTUATE_TEXT,
                    encoded.messages,
                    encoded.extracted,
                    RivaGrpcResponseKind::TransformText,
                )
            }
            "riva_natural_query" => {
                let encoded = encode_natural_query_request(&body, model_name, &request_id)?;
                (
                    NATURAL_QUERY,
                    encoded.messages,
                    encoded.extracted,
                    RivaGrpcResponseKind::NaturalQuery,
                )
            }
            "riva_analyze_intent" => {
                let encoded = encode_analyze_intent_request(&body, model_name, &request_id)?;
                (
                    ANALYZE_INTENT,
                    encoded.messages,
                    encoded.extracted,
                    RivaGrpcResponseKind::AnalyzeIntent,
                )
            }
            "riva_analyze_entities" => {
                let encoded = encode_analyze_entities_request(&body, model_name, &request_id)?;
                (
                    ANALYZE_ENTITIES,
                    encoded.messages,
                    encoded.extracted,
                    RivaGrpcResponseKind::AnalyzeEntities,
                )
            }
            _ => {
                return Err(EndpointError::InvalidConfig(format!(
                    "Riva endpoint {endpoint_id:?} has no gRPC operation"
                )));
            }
        };
        let request = GrpcApplicationRequest::new(&method, messages)
            .map_err(|error| EndpointError::InvalidRequest(error.to_string()))?;
        let request_projection = capture.is_enabled().then_some(body);
        Ok(PreparedGrpcOperation::new(
            request,
            extracted,
            request_projection,
            Box::new(RivaGrpcResponseSequence::new(response_kind, capture)),
        ))
    }
    fn headers(&self) -> &HeaderList {
        &self.headers
    }

    fn readiness_policy(&self, _model: &str) -> EndpointResult<ReadinessPolicy> {
        Ok(ReadinessPolicy::Unsupported {
            reason: "riva endpoints do not define a model-readiness RPC",
        })
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        self.behavior.parse_response(response)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        self.behavior.extract_payload_inputs(body)
    }

    fn build_assistant_turn(&self, _record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        Ok(None)
    }

    fn captures_assistant_turn(&self) -> bool {
        false
    }
}

#[derive(Debug)]
struct AsrBehavior {
    language_code: String,
    sample_rate_hertz: u32,
    encoding: String,
    chunk_size: usize,
    streaming: bool,
}

impl RivaBehaviorFactory for AsrBehavior {
    fn prepare(config: &RawEndpointConfig) -> EndpointResult<Self> {
        let extra = endpoint_extra(config);
        Ok(Self {
            language_code: string_extra(extra, "language_code", "en-US")?,
            sample_rate_hertz: u32_extra(extra, "sample_rate_hertz", 16_000)?,
            encoding: string_extra(extra, "encoding", "LINEAR_PCM")?,
            chunk_size: usize_extra(extra, "chunk_size", 8_000)?,
            streaming: config.streaming,
        })
    }
}

impl RivaPreparedBehavior for AsrBehavior {
    fn prepared_image_count(&self) -> Option<u32> {
        // ASR's encoded operation carries only audio/config, never images.
        Some(0)
    }

    fn graph_input_consumption(&self) -> Option<crate::endpoints::registry::GraphInputConsumption> {
        Some(crate::endpoints::registry::GraphInputConsumption::FirstAudio)
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value> {
        let turn = first_turn(request, "Riva ASR endpoint requires at least one turn.")?;
        let audio = turn
            .audios
            .first()
            .ok_or_else(|| {
                EndpointError::InvalidRequest(
                    "Riva ASR endpoint requires audio data in the turn.".to_string(),
                )
            })?
            .contents
            .first()
            .filter(|content| !content.is_empty())
            .ok_or_else(|| {
                EndpointError::InvalidRequest(
                    "Riva ASR endpoint requires non-empty audio content.".to_string(),
                )
            })?;
        let audio = decode_audio_content(audio);
        if self.streaming {
            let chunks = audio
                .chunks(self.chunk_size)
                .map(|chunk| Value::String(STANDARD.encode(chunk)))
                .collect::<Vec<_>>();
            Ok(json!({
                "language_code": self.language_code,
                "sample_rate_hertz": self.sample_rate_hertz,
                "encoding": self.encoding,
                "interim_results": true,
                "audio_chunks": chunks,
            }))
        } else {
            Ok(json!({
                "audio": STANDARD.encode(audio),
                "language_code": self.language_code,
                "sample_rate_hertz": self.sample_rate_hertz,
                "encoding": self.encoding,
            }))
        }
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        let Some(transcript) = response
            .json
            .as_ref()
            .and_then(Value::as_object)
            .and_then(|object| object.get("transcript"))
            .and_then(Value::as_str)
            .filter(|transcript| !transcript.is_empty())
        else {
            return Ok(None);
        };
        Ok(Some(parsed(
            response.perf_ns,
            Some(ResponseData::Text {
                text: transcript.to_string(),
            }),
        )))
    }

    fn extract_payload_inputs(&self, _body: &Value) -> ExtractedPayload {
        ExtractedPayload {
            audio_count: 1,
            ..ExtractedPayload::default()
        }
    }
}

#[derive(Debug)]
struct TtsBehavior {
    voice_name: String,
    language_code: String,
    encoding: String,
    sample_rate_hz: u32,
}

impl RivaBehaviorFactory for TtsBehavior {
    fn prepare(config: &RawEndpointConfig) -> EndpointResult<Self> {
        let extra = endpoint_extra(config);
        Ok(Self {
            voice_name: string_extra(extra, "voice_name", "")?,
            language_code: string_extra(extra, "language_code", "en-US")?,
            encoding: string_extra(extra, "encoding", "LINEAR_PCM")?,
            sample_rate_hz: u32_extra(extra, "sample_rate_hz", 22_050)?,
        })
    }
}

impl RivaPreparedBehavior for TtsBehavior {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value> {
        let turn = first_turn(request, "Riva TTS endpoint requires at least one turn.")?;
        Ok(json!({
            "text": joined_text(turn),
            "voice_name": self.voice_name,
            "language_code": self.language_code,
            "encoding": self.encoding,
            "sample_rate_hz": self.sample_rate_hz,
        }))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        let Some(audio) = response
            .json
            .as_ref()
            .and_then(Value::as_object)
            .and_then(|object| object.get("audio"))
        else {
            return Ok(None);
        };
        let audio_bytes = decode_response_audio(audio)?;
        if audio_bytes.is_empty() {
            return Ok(None);
        }
        let duration_ms = (self.encoding == "LINEAR_PCM" && self.sample_rate_hz > 0)
            .then(|| audio_bytes.len() as f64 / 2.0 / f64::from(self.sample_rate_hz) * 1_000.0);
        Ok(Some(parsed(
            response.perf_ns,
            Some(ResponseData::Audio(AudioResponseData {
                audio_bytes,
                sample_rate_hz: self.sample_rate_hz,
                encoding: self.encoding.clone(),
                duration_ms,
            })),
        )))
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        ExtractedPayload {
            texts: body
                .get("text")
                .and_then(Value::as_str)
                .map(|text| vec![text.to_string()])
                .unwrap_or_default(),
            ..ExtractedPayload::default()
        }
    }
}

#[derive(Debug)]
struct TextListConfig {
    language_code: String,
}

impl TextListConfig {
    fn prepare(config: &RawEndpointConfig) -> EndpointResult<Self> {
        Ok(Self {
            language_code: string_extra(endpoint_extra(config), "language_code", "en-US")?,
        })
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value> {
        let turn = first_turn(request, "Riva NLP endpoint requires at least one turn.")?;
        Ok(json!({
            "texts": turn_texts(turn),
            "language_code": self.language_code,
        }))
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        ExtractedPayload {
            texts: body
                .get("texts")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect(),
            ..ExtractedPayload::default()
        }
    }
}

macro_rules! text_list_behavior {
    ($name:ident, $parser:ident) => {
        #[derive(Debug)]
        struct $name(TextListConfig);

        impl RivaBehaviorFactory for $name {
            fn prepare(config: &RawEndpointConfig) -> EndpointResult<Self> {
                TextListConfig::prepare(config).map(Self)
            }
        }

        impl RivaPreparedBehavior for $name {
            fn needs_graph_logical_text(&self) -> bool {
                true
            }

            fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value> {
                self.0.format_payload(request)
            }

            fn parse_response(
                &self,
                response: &ServerResponse,
            ) -> EndpointResult<Option<ParsedResponse>> {
                $parser(response)
            }

            fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
                self.0.extract_payload_inputs(body)
            }
        }
    };
}

text_list_behavior!(TextClassifyBehavior, parse_json_response);
text_list_behavior!(TokenClassifyBehavior, parse_json_response);
text_list_behavior!(TransformTextBehavior, parse_texts_response);
text_list_behavior!(PunctuateTextBehavior, parse_texts_response);

#[derive(Debug)]
struct NaturalQueryBehavior {
    context: String,
    top_n: u32,
}

impl RivaBehaviorFactory for NaturalQueryBehavior {
    fn prepare(config: &RawEndpointConfig) -> EndpointResult<Self> {
        let extra = endpoint_extra(config);
        Ok(Self {
            context: string_extra(extra, "context", "")?,
            top_n: nonnegative_u32_extra(extra, "top_n", 1)?,
        })
    }
}

impl RivaPreparedBehavior for NaturalQueryBehavior {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value> {
        let turn = first_turn(request, "Riva NLP endpoint requires at least one turn.")?;
        Ok(json!({
            "query": joined_text(turn),
            "context": self.context,
            "top_n": self.top_n,
        }))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        let Some(first) = response
            .json
            .as_ref()
            .and_then(Value::as_object)
            .and_then(|object| object.get("results"))
            .and_then(Value::as_array)
            .and_then(|results| results.first())
        else {
            return Ok(None);
        };
        let answer = first
            .get("answer")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        Ok(Some(parsed(
            response.perf_ns,
            Some(ResponseData::Text { text: answer }),
        )))
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        ExtractedPayload {
            texts: ["query", "context"]
                .into_iter()
                .filter_map(|name| body.get(name).and_then(Value::as_str))
                .filter(|text| !text.is_empty())
                .map(ToOwned::to_owned)
                .collect(),
            ..ExtractedPayload::default()
        }
    }
}

#[derive(Debug)]
struct AnalyzeIntentBehavior {
    domain: String,
}

impl RivaBehaviorFactory for AnalyzeIntentBehavior {
    fn prepare(config: &RawEndpointConfig) -> EndpointResult<Self> {
        Ok(Self {
            domain: string_extra(endpoint_extra(config), "domain", "")?,
        })
    }
}

impl RivaPreparedBehavior for AnalyzeIntentBehavior {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value> {
        let turn = first_turn(request, "Riva NLP endpoint requires at least one turn.")?;
        let mut payload = Map::from_iter([("query".to_string(), Value::String(joined_text(turn)))]);
        if !self.domain.is_empty() {
            payload.insert("domain".to_string(), Value::String(self.domain.clone()));
        }
        Ok(Value::Object(payload))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_json_response(response)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        query_inputs(body)
    }
}

#[derive(Debug, Default)]
struct AnalyzeEntitiesBehavior;

impl RivaBehaviorFactory for AnalyzeEntitiesBehavior {
    fn prepare(_config: &RawEndpointConfig) -> EndpointResult<Self> {
        Ok(Self)
    }
}

impl RivaPreparedBehavior for AnalyzeEntitiesBehavior {
    fn needs_graph_logical_text(&self) -> bool {
        true
    }

    fn format_payload(&self, request: &PreparedRequest<'_>) -> EndpointResult<Value> {
        let turn = first_turn(request, "Riva NLP endpoint requires at least one turn.")?;
        Ok(json!({"query": joined_text(turn)}))
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        parse_json_response(response)
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        query_inputs(body)
    }
}

fn endpoint_extra(config: &RawEndpointConfig) -> &Map<String, Value> {
    static EMPTY: std::sync::LazyLock<Map<String, Value>> = std::sync::LazyLock::new(Map::new);
    config.extra.as_ref().unwrap_or(&EMPTY)
}

fn string_extra(extra: &Map<String, Value>, name: &str, default: &str) -> EndpointResult<String> {
    match extra.get(name) {
        None => Ok(default.to_string()),
        Some(Value::String(value)) => Ok(value.clone()),
        Some(value) => Err(EndpointError::InvalidConfig(format!(
            "Riva option {name:?} must be a string, got {value}"
        ))),
    }
}

fn u32_extra(extra: &Map<String, Value>, name: &str, default: u32) -> EndpointResult<u32> {
    let value = match extra.get(name) {
        None => return Ok(default),
        Some(Value::Number(value)) => value.as_u64(),
        Some(Value::String(value)) => value.parse::<u64>().ok(),
        Some(_) => None,
    }
    .and_then(|value| u32::try_from(value).ok())
    .filter(|value| *value > 0)
    .ok_or_else(|| {
        EndpointError::InvalidConfig(format!("Riva option {name:?} must be a positive u32"))
    })?;
    Ok(value)
}

fn nonnegative_u32_extra(
    extra: &Map<String, Value>,
    name: &str,
    default: u32,
) -> EndpointResult<u32> {
    let value = match extra.get(name) {
        None => return Ok(default),
        Some(Value::Number(value)) => value.as_u64().and_then(|value| u32::try_from(value).ok()),
        Some(Value::String(value)) => value.parse::<u32>().ok(),
        Some(_) => None,
    }
    .ok_or_else(|| {
        EndpointError::InvalidConfig(format!("Riva option {name:?} must be a non-negative u32"))
    })?;
    Ok(value)
}

fn usize_extra(extra: &Map<String, Value>, name: &str, default: usize) -> EndpointResult<usize> {
    let value = match extra.get(name) {
        None => return Ok(default),
        Some(Value::Number(value)) => value.as_u64(),
        Some(Value::String(value)) => value.parse::<u64>().ok(),
        Some(_) => None,
    }
    .and_then(|value| usize::try_from(value).ok())
    .filter(|value| *value > 0)
    .ok_or_else(|| {
        EndpointError::InvalidConfig(format!("Riva option {name:?} must be a positive integer"))
    })?;
    Ok(value)
}

fn first_turn<'a>(request: &'a PreparedRequest<'_>, message: &str) -> EndpointResult<&'a Turn> {
    request
        .turns()
        .first()
        .ok_or_else(|| EndpointError::InvalidRequest(message.to_string()))
}

fn decode_audio_content(content: &str) -> Vec<u8> {
    let encoded = if content.starts_with("data:") {
        content
            .split_once(',')
            .map(|(_, value)| value)
            .unwrap_or(content)
    } else {
        content
            .split_once(',')
            .filter(|(format, _)| matches!(format.to_ascii_lowercase().as_str(), "wav" | "mp3"))
            .map_or(content, |(_, value)| value)
    };
    STANDARD
        .decode(encoded)
        .unwrap_or_else(|_| content.as_bytes().to_vec())
}

fn decode_response_audio(value: &Value) -> EndpointResult<Vec<u8>> {
    if let Some(encoded) = value.as_str() {
        return STANDARD.decode(encoded).map_err(|error| {
            EndpointError::InvalidResponse(format!("Riva TTS audio is not valid base64: {error}"))
        });
    }
    if let Some(values) = value.as_array() {
        return values
            .iter()
            .map(|value| {
                value
                    .as_u64()
                    .and_then(|value| u8::try_from(value).ok())
                    .ok_or_else(|| {
                        EndpointError::InvalidResponse(
                            "Riva TTS audio byte array contains a non-u8 value".to_string(),
                        )
                    })
            })
            .collect();
    }
    Err(EndpointError::InvalidResponse(
        "Riva TTS audio must be base64 text or a byte array".to_string(),
    ))
}

fn parse_json_response(response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
    let Some(value) = response
        .json
        .as_ref()
        .filter(|value| value.as_object().is_some_and(|object| !object.is_empty()))
    else {
        return Ok(None);
    };
    let text = serde_json::to_string(value).map_err(|error| {
        EndpointError::InvalidResponse(format!("serialize Riva NLP response: {error}"))
    })?;
    Ok(Some(parsed(
        response.perf_ns,
        Some(ResponseData::Text { text }),
    )))
}

fn parse_texts_response(response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
    let Some(texts) = response
        .json
        .as_ref()
        .and_then(Value::as_object)
        .and_then(|object| object.get("texts"))
        .and_then(Value::as_array)
        .filter(|texts| !texts.is_empty())
    else {
        return Ok(None);
    };
    let texts = texts
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join(" ");
    if texts.is_empty() {
        return Ok(None);
    }
    Ok(Some(parsed(
        response.perf_ns,
        Some(ResponseData::Text { text: texts }),
    )))
}

fn query_inputs(body: &Value) -> ExtractedPayload {
    ExtractedPayload {
        texts: body
            .get("query")
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(|text| vec![text.to_string()])
            .unwrap_or_default(),
        ..ExtractedPayload::default()
    }
}

fn parsed(perf_ns: u64, data: Option<ResponseData>) -> ParsedResponse {
    ParsedResponse {
        perf_ns,
        data,
        usage: None,
        sources: None,
        ..Default::default()
    }
}

#[cfg(all(test, feature = "grpc-riva"))]
mod grpc_response_tests {
    use super::{RivaGrpcResponseKind, RivaGrpcResponseSequence};

    use crate::grpc_protocols::GrpcResponseFrame;
    use crate::model::exchange::endpoint_models::AudioResponseData;
    use crate::model::exchange::endpoint_models::ResponseData;
    use bytes::Bytes;

    use crate::endpoints::registry::{GrpcFrameOutcome, GrpcResponseSequence, RawCapturePolicy};

    #[test]
    fn asr_decodes_to_typed_text_without_a_raw_projection_when_capture_is_disabled() {
        let mut sequence = RivaGrpcResponseSequence::new(
            RivaGrpcResponseKind::Asr { streaming: false },
            RawCapturePolicy::Disabled,
        );
        let frame =
            GrpcResponseFrame::new(41, Bytes::from_static(b"\x0a\x09\x0a\x07\x0a\x05hello"));

        let decoded = sequence.decode(&frame).expect("valid unary ASR protobuf");

        assert_eq!(decoded.projection, None);
        assert_eq!(
            decoded.outcome,
            GrpcFrameOutcome::Semantic(Box::new(super::parsed(
                0,
                Some(ResponseData::Text {
                    text: "hello".to_string(),
                }),
            ))),
        );
    }

    #[test]
    fn tts_decodes_to_typed_audio_and_preserves_the_capture_projection() {
        let mut sequence = RivaGrpcResponseSequence::new(
            RivaGrpcResponseKind::Tts {
                sample_rate_hz: 16_000,
                encoding: "LINEAR_PCM".to_string(),
            },
            RawCapturePolicy::Enabled,
        );
        let frame = GrpcResponseFrame::new(42, Bytes::from_static(b"\x0a\x02\x01\x02"));

        let decoded = sequence.decode(&frame).expect("valid TTS protobuf");

        assert_eq!(
            decoded.projection,
            Some(Bytes::from_static(br#"{"audio":"AQI="}"#)),
        );
        assert_eq!(
            decoded.outcome,
            GrpcFrameOutcome::Semantic(Box::new(super::parsed(
                0,
                Some(ResponseData::Audio(AudioResponseData {
                    audio_bytes: vec![1, 2],
                    sample_rate_hz: 16_000,
                    encoding: "LINEAR_PCM".to_string(),
                    duration_ms: Some(0.0625),
                })),
            ))),
        );
    }
}
