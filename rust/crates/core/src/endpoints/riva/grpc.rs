// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Riva canonical-JSON/protobuf conversion.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use prost::Message;
use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::endpoints::models::{EndpointError, ExtractedPayload};

use crate::grpc_protocols::riva::riva_proto::streaming_recognize_request::StreamingRequest;
use crate::grpc_protocols::riva::riva_proto::{
    AnalyzeEntitiesRequest, AnalyzeIntentOptions, AnalyzeIntentRequest, AudioEncoding,
    NaturalQueryRequest, NlpModelParams, RecognitionConfig, RecognizeRequest, RequestId,
    StreamingRecognitionConfig, StreamingRecognizeRequest, SynthesizeSpeechRequest,
    TextClassRequest, TextTransformRequest, TokenClassRequest,
};

pub(crate) struct EncodedRivaRequest {
    pub(crate) messages: Vec<Bytes>,
    pub(crate) extracted: ExtractedPayload,
}

impl EncodedRivaRequest {
    fn unary(message: Bytes, extracted: ExtractedPayload) -> Self {
        Self {
            messages: vec![message],
            extracted,
        }
    }
}

pub(crate) fn encode_asr_request(
    body: &[u8],
    model_name: &str,
    request_id: &str,
) -> Result<EncodedRivaRequest, EndpointError> {
    let payload: AsrBody = decode_body(body, "Riva ASR")?;
    Ok(EncodedRivaRequest::unary(
        encode(RecognizeRequest {
            config: Some(recognition_config(&payload, model_name)),
            audio: payload
                .audio
                .map(AudioInput::decode)
                .transpose()?
                .unwrap_or_default(),
            id: optional_id(request_id),
        })?,
        ExtractedPayload {
            audio_count: 1,
            ..ExtractedPayload::default()
        },
    ))
}

pub(crate) fn encode_asr_stream_requests(
    body: &[u8],
    model_name: &str,
    request_id: &str,
) -> Result<EncodedRivaRequest, EndpointError> {
    let payload: StreamingAsrBody = decode_body(body, "Riva streaming ASR")?;
    let mut messages = Vec::with_capacity(payload.audio_chunks.len() + 1);
    messages.push(encode(StreamingRecognizeRequest {
        streaming_request: Some(StreamingRequest::StreamingConfig(
            StreamingRecognitionConfig {
                config: Some(recognition_config(&payload.asr, model_name)),
                interim_results: payload.interim_results,
            },
        )),
        id: optional_id(request_id),
    })?);
    for chunk in payload.audio_chunks {
        messages.push(encode(StreamingRecognizeRequest {
            streaming_request: Some(StreamingRequest::AudioContent(chunk.decode()?)),
            id: None,
        })?);
    }
    Ok(EncodedRivaRequest {
        messages,
        extracted: ExtractedPayload {
            audio_count: 1,
            ..ExtractedPayload::default()
        },
    })
}

pub(crate) struct EncodedTtsRequest {
    pub(crate) request: EncodedRivaRequest,
    pub(crate) sample_rate_hz: u32,
    pub(crate) encoding: String,
}

pub(crate) fn encode_tts_request(
    body: &[u8],
    _model_name: &str,
    request_id: &str,
) -> Result<EncodedTtsRequest, EndpointError> {
    let TtsBody {
        text,
        language_code,
        encoding,
        sample_rate_hz,
        voice_name,
    } = decode_body(body, "Riva TTS")?;
    let message = encode(SynthesizeSpeechRequest {
        text: text.clone(),
        language_code,
        encoding: audio_encoding(&encoding) as i32,
        sample_rate_hz,
        voice_name,
        id: optional_id(request_id),
    })?;
    Ok(EncodedTtsRequest {
        request: EncodedRivaRequest::unary(
            message,
            ExtractedPayload {
                texts: vec![text],
                ..ExtractedPayload::default()
            },
        ),
        sample_rate_hz: u32::try_from(sample_rate_hz).unwrap_or(22_050),
        encoding,
    })
}

pub(crate) fn encode_text_classify_request(
    body: &[u8],
    fallback_model_name: &str,
    request_id: &str,
) -> Result<EncodedRivaRequest, EndpointError> {
    let NlpBody {
        texts,
        top_n,
        model_name,
        language_code,
    } = decode_body(body, "Riva text-classification")?;
    let extracted = ExtractedPayload {
        texts: texts.clone(),
        ..ExtractedPayload::default()
    };
    Ok(EncodedRivaRequest::unary(
        encode(TextClassRequest {
            text: texts,
            top_n,
            model: Some(nlp_model(model_name, language_code, fallback_model_name)),
            id: optional_id(request_id),
        })?,
        extracted,
    ))
}

pub(crate) fn encode_token_classify_request(
    body: &[u8],
    fallback_model_name: &str,
    request_id: &str,
) -> Result<EncodedRivaRequest, EndpointError> {
    let NlpBody {
        texts,
        top_n,
        model_name,
        language_code,
    } = decode_body(body, "Riva token-classification")?;
    let extracted = ExtractedPayload {
        texts: texts.clone(),
        ..ExtractedPayload::default()
    };
    Ok(EncodedRivaRequest::unary(
        encode(TokenClassRequest {
            text: texts,
            top_n,
            model: Some(nlp_model(model_name, language_code, fallback_model_name)),
            id: optional_id(request_id),
        })?,
        extracted,
    ))
}

pub(crate) fn encode_transform_text_request(
    body: &[u8],
    fallback_model_name: &str,
    request_id: &str,
) -> Result<EncodedRivaRequest, EndpointError> {
    let NlpBody {
        texts,
        top_n,
        model_name,
        language_code,
    } = decode_body(body, "Riva text-transformation")?;
    let extracted = ExtractedPayload {
        texts: texts.clone(),
        ..ExtractedPayload::default()
    };
    Ok(EncodedRivaRequest::unary(
        encode(TextTransformRequest {
            text: texts,
            top_n,
            model: Some(nlp_model(model_name, language_code, fallback_model_name)),
            id: optional_id(request_id),
        })?,
        extracted,
    ))
}

pub(crate) fn encode_natural_query_request(
    body: &[u8],
    _model_name: &str,
    request_id: &str,
) -> Result<EncodedRivaRequest, EndpointError> {
    let payload: NaturalQueryBody = decode_body(body, "Riva natural-query")?;
    let extracted = ExtractedPayload {
        texts: [&payload.query, &payload.context]
            .into_iter()
            .filter(|text| !text.is_empty())
            .cloned()
            .collect(),
        ..ExtractedPayload::default()
    };
    Ok(EncodedRivaRequest::unary(
        encode(NaturalQueryRequest {
            query: payload.query,
            top_n: payload.top_n,
            context: payload.context,
            id: optional_id(request_id),
        })?,
        extracted,
    ))
}

pub(crate) fn encode_analyze_intent_request(
    body: &[u8],
    _model_name: &str,
    request_id: &str,
) -> Result<EncodedRivaRequest, EndpointError> {
    let payload: AnalyzeIntentBody = decode_body(body, "Riva intent-analysis")?;
    let extracted = ExtractedPayload {
        texts: if payload.query.is_empty() {
            Vec::new()
        } else {
            vec![payload.query.clone()]
        },
        ..ExtractedPayload::default()
    };
    Ok(EncodedRivaRequest::unary(
        encode(AnalyzeIntentRequest {
            query: payload.query,
            options: (!payload.domain.is_empty()).then(|| AnalyzeIntentOptions {
                domain: payload.domain,
                lang: String::new(),
            }),
            id: optional_id(request_id),
        })?,
        extracted,
    ))
}

pub(crate) fn encode_analyze_entities_request(
    body: &[u8],
    _model_name: &str,
    request_id: &str,
) -> Result<EncodedRivaRequest, EndpointError> {
    let payload: AnalyzeEntitiesBody = decode_body(body, "Riva entity-analysis")?;
    let extracted = ExtractedPayload {
        texts: if payload.query.is_empty() {
            Vec::new()
        } else {
            vec![payload.query.clone()]
        },
        ..ExtractedPayload::default()
    };
    Ok(EncodedRivaRequest::unary(
        encode(AnalyzeEntitiesRequest {
            query: payload.query,
            options: None,
            id: optional_id(request_id),
        })?,
        extracted,
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AsrBody {
    #[serde(default)]
    audio: Option<AudioInput>,
    #[serde(default = "default_language_code")]
    language_code: String,
    #[serde(default = "default_sample_rate_hertz")]
    sample_rate_hertz: i32,
    #[serde(default = "default_encoding")]
    encoding: String,
    #[serde(default = "default_max_alternatives")]
    max_alternatives: i32,
    #[serde(default = "default_automatic_punctuation")]
    enable_automatic_punctuation: bool,
    #[serde(default)]
    model: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamingAsrBody {
    #[serde(flatten)]
    asr: AsrBody,
    #[serde(default = "default_interim_results")]
    interim_results: bool,
    #[serde(default)]
    audio_chunks: Vec<AudioInput>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TtsBody {
    #[serde(default)]
    text: String,
    #[serde(default = "default_language_code")]
    language_code: String,
    #[serde(default = "default_encoding")]
    encoding: String,
    #[serde(default = "default_sample_rate_hz")]
    sample_rate_hz: i32,
    #[serde(default)]
    voice_name: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NlpBody {
    #[serde(default)]
    texts: Vec<String>,
    #[serde(default)]
    top_n: u32,
    #[serde(default)]
    model_name: String,
    #[serde(default = "default_language_code")]
    language_code: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NaturalQueryBody {
    #[serde(default)]
    query: String,
    #[serde(default = "default_natural_query_top_n")]
    top_n: u32,
    #[serde(default)]
    context: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AnalyzeIntentBody {
    #[serde(default)]
    query: String,
    #[serde(default)]
    domain: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AnalyzeEntitiesBody {
    #[serde(default)]
    query: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum AudioInput {
    Base64(String),
    Bytes(Vec<u8>),
}

impl AudioInput {
    fn decode(self) -> Result<Vec<u8>, EndpointError> {
        match self {
            Self::Base64(encoded) => STANDARD.decode(encoded).map_err(|error| {
                EndpointError::InvalidRequest(format!("Riva audio is not valid base64: {error}"))
            }),
            Self::Bytes(bytes) => Ok(bytes),
        }
    }
}

fn recognition_config(payload: &AsrBody, model_name: &str) -> RecognitionConfig {
    RecognitionConfig {
        encoding: audio_encoding(&payload.encoding) as i32,
        sample_rate_hertz: payload.sample_rate_hertz,
        language_code: payload.language_code.clone(),
        max_alternatives: payload.max_alternatives,
        enable_automatic_punctuation: payload.enable_automatic_punctuation,
        model: if payload.model.is_empty() {
            model_name.to_string()
        } else {
            payload.model.clone()
        },
    }
}

fn nlp_model(
    model_name: String,
    language_code: String,
    fallback_model_name: &str,
) -> NlpModelParams {
    NlpModelParams {
        model_name: if model_name.is_empty() {
            fallback_model_name.to_string()
        } else {
            model_name
        },
        language_code,
    }
}

fn decode_body<T: DeserializeOwned>(body: &[u8], label: &str) -> Result<T, EndpointError> {
    serde_json::from_slice(body).map_err(|error| {
        EndpointError::InvalidRequest(format!("decode {label} request body: {error}"))
    })
}

fn default_language_code() -> String {
    "en-US".to_string()
}

fn default_encoding() -> String {
    "LINEAR_PCM".to_string()
}

const fn default_sample_rate_hertz() -> i32 {
    16_000
}

const fn default_sample_rate_hz() -> i32 {
    22_050
}

const fn default_max_alternatives() -> i32 {
    1
}

const fn default_automatic_punctuation() -> bool {
    true
}

const fn default_interim_results() -> bool {
    true
}

const fn default_natural_query_top_n() -> u32 {
    1
}

fn audio_encoding(value: &str) -> AudioEncoding {
    match value {
        "FLAC" => AudioEncoding::Flac,
        "MULAW" => AudioEncoding::Mulaw,
        "OGGOPUS" => AudioEncoding::Oggopus,
        "ALAW" => AudioEncoding::Alaw,
        _ => AudioEncoding::LinearPcm,
    }
}

fn optional_id(value: &str) -> Option<RequestId> {
    (!value.is_empty()).then(|| RequestId {
        value: value.to_string(),
    })
}

fn encode(message: impl Message) -> Result<Bytes, EndpointError> {
    let mut bytes = Vec::with_capacity(message.encoded_len());
    message
        .encode(&mut bytes)
        .map_err(|error| EndpointError::InvalidRequest(format!("encode Riva protobuf: {error}")))?;
    Ok(Bytes::from(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tts_codec_decodes_the_final_json_body_bytes() {
        let mut encoded = encode_tts_request(
            br#"{"text":"body wins","sample_rate_hz":16000,"encoding":"FLAC"}"#,
            "unused-model",
            "request-id",
        )
        .expect("final JSON body is a valid Riva TTS request");

        let request = SynthesizeSpeechRequest::decode(encoded.request.messages.remove(0))
            .expect("encoded protobuf");
        assert_eq!(request.text, "body wins");
        assert_eq!(request.sample_rate_hz, 16_000);
        assert_eq!(request.encoding, AudioEncoding::Flac as i32);
        assert_eq!(request.id.expect("request ID").value, "request-id");
    }
}
