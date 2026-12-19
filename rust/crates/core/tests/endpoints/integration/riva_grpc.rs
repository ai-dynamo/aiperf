// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! NVIDIA Riva protobuf and RPC wire-compatibility tests.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use aiperf_core::endpoints::models::{EndpointError, Media, Turn};
use aiperf_core::endpoints::{
    EndpointRegistry, GrpcFrameOutcome, PreparedEndpoint, PreparedGrpcOperation, PreparedRequest,
    RawCapturePolicy, RawEndpointConfig,
};
use aiperf_core::grpc_protocols::riva::riva_proto::streaming_recognize_request::StreamingRequest;
use aiperf_core::grpc_protocols::riva::riva_proto::{
    AnalyzeEntitiesRequest, AnalyzeIntentRequest, AnalyzeIntentResponse, AudioEncoding,
    Classification, ClassificationResult, NaturalQueryRequest, NaturalQueryResponse,
    NaturalQueryResult, RecognizeRequest, RecognizeResponse, SpeechRecognitionAlternative,
    SpeechRecognitionResult, StreamingRecognitionResult, StreamingRecognizeRequest,
    StreamingRecognizeResponse, SynthesizeSpeechRequest, SynthesizeSpeechResponse,
    SynthesizeSpeechResponseMetadata, TextClassRequest, TextClassResponse, TextTransformRequest,
    TextTransformResponse, TokenClassRequest, TokenClassResponse, TokenClassSequence,
    TokenClassValue,
};
use aiperf_core::grpc_protocols::{
    GrpcMethodCardinality, GrpcMethodDescriptor, GrpcResponseFrame, GrpcStatusFacts,
    GrpcTransportEnd,
};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::model::exchange::endpoint_models::ResponseData;
use aiperf_core::registry::EndpointId;
use aiperf_core::segment_store::body_plan::BodyPlan;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use prost::Message;
use serde_json::{Value, json};
use uuid::Uuid;

const REQUEST_ID: Uuid = Uuid::from_u128(1);

fn prepared(id: &str, streaming: bool) -> Box<dyn PreparedEndpoint> {
    EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &EndpointId::new(id).unwrap(),
            RawEndpointConfig {
                urls: vec!["grpc://127.0.0.1:50051".to_string()],
                streaming,
                ..RawEndpointConfig::default()
            },
        )
        .unwrap()
}

fn operation(
    id: &str,
    streaming: bool,
    payload: &Value,
    model: &str,
    capture: RawCapturePolicy,
) -> PreparedGrpcOperation {
    let endpoint = prepared(id, streaming);
    let body = BodyPlan::from_object(payload.as_object().unwrap()).unwrap();
    let request = PreparedRequest::new(
        model,
        &[],
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            capture,
        )
        .unwrap()
}

fn request_bytes(id: &str, payload: &Value, model: &str) -> Bytes {
    let operation = operation(id, false, payload, model, RawCapturePolicy::Disabled);
    operation.request().messages()[0].clone()
}

fn stream_request_bytes(id: &str, payload: &Value, model: &str) -> Vec<Bytes> {
    operation(id, true, payload, model, RawCapturePolicy::Disabled)
        .request()
        .messages()
        .to_vec()
}

fn decode_projection(id: &str, streaming: bool, bytes: &[u8]) -> Value {
    let operation = operation(
        id,
        streaming,
        &json!({}),
        "model",
        RawCapturePolicy::Enabled,
    );
    let (_, _, _, mut sequence) = operation.into_parts();
    let decoded = sequence
        .decode(&GrpcResponseFrame::new(17, Bytes::copy_from_slice(bytes)))
        .unwrap();
    serde_json::from_slice(decoded.projection.as_deref().unwrap()).unwrap()
}

fn wire_hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut output, byte| {
        write!(output, "{byte:02x}").unwrap();
        output
    })
}

#[test]
fn all_riva_bindings_use_the_exact_service_paths_and_cardinalities() {
    let cases = BTreeMap::from([
        (
            "riva_analyze_entities",
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/AnalyzeEntities",
        ),
        (
            "riva_analyze_intent",
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/AnalyzeIntent",
        ),
        (
            "riva_asr",
            "/nvidia.riva.asr.RivaSpeechRecognition/Recognize",
        ),
        (
            "riva_natural_query",
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/NaturalQuery",
        ),
        (
            "riva_punctuate_text",
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/PunctuateText",
        ),
        (
            "riva_text_classify",
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/ClassifyText",
        ),
        (
            "riva_token_classify",
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/ClassifyTokens",
        ),
        (
            "riva_transform_text",
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/TransformText",
        ),
        (
            "riva_tts",
            "/nvidia.riva.tts.RivaSpeechSynthesis/Synthesize",
        ),
    ]);
    for (id, unary_path) in cases {
        let unary = operation(id, false, &json!({}), "model", RawCapturePolicy::Disabled);
        assert_eq!(unary.request().method().path(), unary_path);
        assert_eq!(
            unary.request().method().cardinality(),
            GrpcMethodCardinality::Unary
        );
        match id {
            "riva_asr" => {
                let streaming = operation(
                    id,
                    true,
                    &json!({"audio_chunks": []}),
                    "model",
                    RawCapturePolicy::Disabled,
                );
                assert_eq!(
                    streaming.request().method(),
                    GrpcMethodDescriptor::new(
                        "/nvidia.riva.asr.RivaSpeechRecognition/StreamingRecognize",
                        GrpcMethodCardinality::BidirectionalStreaming,
                    )
                );
            }
            "riva_tts" => {
                let streaming =
                    operation(id, true, &json!({}), "model", RawCapturePolicy::Disabled);
                assert_eq!(
                    streaming.request().method(),
                    GrpcMethodDescriptor::new(
                        "/nvidia.riva.tts.RivaSpeechSynthesis/SynthesizeOnline",
                        GrpcMethodCardinality::ServerStreaming,
                    )
                );
            }
            _ => {}
        }
    }
}

#[test]
fn asr_unary_codec_matches_reference_defaults_overrides_and_response_shape() {
    let encoded = request_bytes(
        "riva_asr",
        &json!({
            "audio": STANDARD.encode(b"abc"),
            "language_code": "fr-FR",
            "sample_rate_hertz": 8000,
            "encoding": "FLAC",
            "max_alternatives": 2,
            "enable_automatic_punctuation": false,
            "model": "explicit-model",
        }),
        "fallback-model",
    );
    // Byte contract from the oracle's Riva ASR serializers (ai-dynamo/aiperf @ a391cfe27).
    let mut request = RecognizeRequest::decode(encoded).unwrap();
    assert_eq!(request.audio, b"abc");
    assert_eq!(request.id.take().unwrap().value, REQUEST_ID.to_string());
    assert_eq!(
        wire_hex(&request.encode_to_vec()),
        "0a1e080210c03e1a0566722d465220026a0e6578706c696369742d6d6f64656c1203616263"
    );
    let config = request.config.unwrap();
    assert_eq!(config.encoding, AudioEncoding::Flac as i32);
    assert_eq!(config.sample_rate_hertz, 8000);
    assert_eq!(config.language_code, "fr-FR");
    assert_eq!(config.max_alternatives, 2);
    assert!(!config.enable_automatic_punctuation);
    assert_eq!(config.model, "explicit-model");

    let response = RecognizeResponse {
        results: vec![
            SpeechRecognitionResult {
                alternatives: vec![
                    SpeechRecognitionAlternative {
                        transcript: "hello".to_string(),
                        confidence: 0.75,
                    },
                    SpeechRecognitionAlternative {
                        transcript: "ignored".to_string(),
                        confidence: 0.5,
                    },
                ],
            },
            SpeechRecognitionResult {
                alternatives: vec![SpeechRecognitionAlternative {
                    transcript: "world".to_string(),
                    confidence: 1.0,
                }],
            },
        ],
        id: None,
    };
    assert_eq!(
        decode_projection("riva_asr", false, &response.encode_to_vec()),
        json!({
            "transcript": "hello world",
            "results": [
                {"alternatives": [
                    {"transcript": "hello", "confidence": 0.75},
                    {"transcript": "ignored", "confidence": 0.5},
                ]},
                {"alternatives": [{"transcript": "world", "confidence": 1.0}]},
            ],
        })
    );
}

#[test]
fn asr_bidi_codec_emits_config_first_then_audio_and_decodes_stream_chunks() {
    let messages = stream_request_bytes(
        "riva_asr",
        &json!({
            "language_code": "en-US",
            "sample_rate_hertz": 16000,
            "encoding": "LINEAR_PCM",
            "interim_results": true,
            "audio_chunks": [STANDARD.encode([1_u8, 2]), STANDARD.encode([3_u8])],
        }),
        "asr-model",
    );
    assert_eq!(messages.len(), 3);

    let mut config_message = StreamingRecognizeRequest::decode(messages[0].clone()).unwrap();
    assert_eq!(
        config_message.id.take().unwrap().value,
        REQUEST_ID.to_string()
    );
    assert_eq!(
        wire_hex(&config_message.encode_to_vec()),
        "0a1f0a1b080110807d1a05656e2d5553200158016a096173722d6d6f64656c1001"
    );
    let Some(StreamingRequest::StreamingConfig(streaming)) = config_message.streaming_request
    else {
        panic!("first ASR stream message was not configuration")
    };
    assert!(streaming.interim_results);
    let recognition = streaming.config.unwrap();
    assert_eq!(recognition.model, "asr-model");
    assert_eq!(recognition.encoding, AudioEncoding::LinearPcm as i32);

    for (message, expected) in messages[1..].iter().zip([&[1_u8, 2][..], &[3_u8][..]]) {
        let message = StreamingRecognizeRequest::decode(message.clone()).unwrap();
        assert!(message.id.is_none());
        assert!(matches!(
            message.streaming_request,
            Some(StreamingRequest::AudioContent(value)) if value == expected
        ));
    }

    let response = StreamingRecognizeResponse {
        results: vec![StreamingRecognitionResult {
            alternatives: vec![SpeechRecognitionAlternative {
                transcript: "partial".to_string(),
                confidence: 0.25,
            }],
            is_final: true,
            stability: 0.8,
        }],
        id: None,
    };
    assert_eq!(
        decode_projection("riva_asr", true, &response.encode_to_vec()),
        json!({
            "transcript": "partial",
            "is_final": true,
            "results": [{
                "alternatives": [{"transcript": "partial", "confidence": 0.25}],
                "is_final": true,
                "stability": 0.8,
            }],
        })
    );
}

#[test]
fn asr_nonfinite_streaming_fields_fail_even_without_raw_capture() {
    for capture in [RawCapturePolicy::Disabled, RawCapturePolicy::Enabled] {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for field in ["confidence", "stability"] {
                for is_final in [false, true] {
                    let (_, _, _, mut sequence) = operation(
                        "riva_asr",
                        true,
                        &json!({"audio_chunks": [STANDARD.encode(b"audio")]}),
                        "model",
                        capture,
                    )
                    .into_parts();
                    let response = StreamingRecognizeResponse {
                        results: vec![StreamingRecognitionResult {
                            alternatives: vec![SpeechRecognitionAlternative {
                                transcript: "text".into(),
                                confidence: if field == "confidence" { value } else { 0.5 },
                            }],
                            is_final,
                            stability: if field == "stability" { value } else { 0.5 },
                        }],
                        id: None,
                    };
                    let error = sequence
                        .decode(&GrpcResponseFrame::new(1, response.encode_to_vec().into()))
                        .expect_err("nonfinite ASR fields must fail");
                    assert!(
                        error.to_string().contains(field),
                        "{capture:?}, {field}, final={is_final}: {error}"
                    );
                }
            }
        }
    }
}

#[test]
fn asr_nonfinite_unary_confidence_fails_even_without_raw_capture() {
    for capture in [RawCapturePolicy::Disabled, RawCapturePolicy::Enabled] {
        for confidence in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (_, _, _, mut sequence) = operation(
                "riva_asr",
                false,
                &json!({"audio": STANDARD.encode(b"audio")}),
                "model",
                capture,
            )
            .into_parts();
            let response = RecognizeResponse {
                results: vec![SpeechRecognitionResult {
                    alternatives: vec![SpeechRecognitionAlternative {
                        transcript: "text".into(),
                        confidence,
                    }],
                }],
                id: None,
            };
            let error = sequence
                .decode(&GrpcResponseFrame::new(1, response.encode_to_vec().into()))
                .expect_err("nonfinite ASR confidence must fail");
            assert!(
                error.to_string().contains("confidence"),
                "{capture:?}: {error}"
            );
        }
    }
}

#[test]
fn asr_streaming_commits_only_final_segments_without_changing_raw_frames() {
    let cases = [
        (
            "identical",
            vec![vec![(false, "same")], vec![(true, "same")]],
            "same",
        ),
        (
            "revised",
            vec![
                vec![(false, "recognize speech")],
                vec![(false, "wreck a nice beach")],
                vec![(false, "wreck")],
                vec![(true, "wreck a nice beach")],
            ],
            "wreck a nice beach",
        ),
        (
            "growing",
            vec![vec![(false, "a")], vec![(false, "ab")], vec![(true, "abc")]],
            "abc",
        ),
        (
            "repeated-finals",
            vec![
                vec![(true, "repeat ")],
                vec![(true, "repeat ")],
                vec![(true, "repeat longer")],
            ],
            "repeat repeat repeat longer",
        ),
        (
            "grouped",
            vec![vec![
                (true, "α "),
                (false, "pending"),
                (true, "α "),
                (true, "β"),
            ]],
            "α α β",
        ),
        (
            "separate",
            vec![vec![(true, "α ")], vec![(true, "α ")], vec![(true, "β")]],
            "α α β",
        ),
        ("interim-only", vec![vec![(false, "unconfirmed")]], ""),
        (
            "pending-tail",
            vec![vec![(true, "done ")], vec![(false, "unconfirmed")]],
            "done ",
        ),
        ("empty", vec![vec![], vec![(true, "")]], ""),
    ];
    for (label, frames, expected) in cases {
        for capture in [RawCapturePolicy::Disabled, RawCapturePolicy::Enabled] {
            let operation = operation(
                "riva_asr",
                true,
                &json!({"audio_chunks":[STANDARD.encode(b"audio")]}),
                "model",
                capture,
            );
            let (_, _, _, mut sequence) = operation.into_parts();
            let mut text = String::new();
            for (index, results) in frames.iter().enumerate() {
                let response = StreamingRecognizeResponse {
                    results: results
                        .iter()
                        .map(|(is_final, transcript)| StreamingRecognitionResult {
                            alternatives: vec![SpeechRecognitionAlternative {
                                transcript: transcript.to_string(),
                                confidence: 0.5,
                            }],
                            is_final: *is_final,
                            stability: 0.5,
                        })
                        .collect(),
                    id: None,
                };
                let decoded = sequence
                    .decode(&GrpcResponseFrame::new(
                        index as u64 + 1,
                        Bytes::from(response.encode_to_vec()),
                    ))
                    .unwrap();
                if capture.is_enabled() {
                    let projection: Value =
                        serde_json::from_slice(decoded.projection.as_deref().unwrap()).unwrap();
                    let projected = projection["results"].as_array().unwrap();
                    assert_eq!(projected.len(), results.len(), "{label}");
                    for ((is_final, transcript), result) in results.iter().zip(projected) {
                        assert_eq!(result["is_final"], *is_final, "{label}");
                        assert_eq!(
                            result["alternatives"][0]["transcript"], *transcript,
                            "{label}"
                        );
                    }
                } else {
                    assert!(decoded.projection.is_none());
                }
                match decoded.outcome {
                    GrpcFrameOutcome::Semantic(parsed) => match parsed.data {
                        Some(ResponseData::Text { text: segment }) => text.push_str(&segment),
                        other => panic!("unexpected ASR data: {other:?}"),
                    },
                    GrpcFrameOutcome::Control => {}
                    other => panic!("unexpected ASR outcome: {other:?}"),
                }
            }
            sequence
                .finish(GrpcTransportEnd {
                    status: GrpcStatusFacts {
                        code: 0,
                        message: String::new(),
                        details: Bytes::new(),
                        http_status: 200,
                    },
                    response_metadata: BTreeMap::new(),
                    trailers: BTreeMap::new(),
                })
                .unwrap();
            assert_eq!(text, expected, "{label} capture={capture:?}");
        }
    }
}

#[test]
fn asr_streaming_empty_alternatives_and_failed_end_do_not_commit() {
    let operation = operation(
        "riva_asr",
        true,
        &json!({"audio_chunks":[STANDARD.encode(b"audio")]}),
        "model",
        RawCapturePolicy::Enabled,
    );
    let (_, _, _, mut sequence) = operation.into_parts();
    let empty = StreamingRecognizeResponse {
        results: vec![StreamingRecognitionResult {
            alternatives: vec![],
            is_final: true,
            stability: 0.0,
        }],
        id: None,
    };
    let decoded = sequence
        .decode(&GrpcResponseFrame::new(
            1,
            Bytes::from(empty.encode_to_vec()),
        ))
        .unwrap();
    assert!(matches!(decoded.outcome, GrpcFrameOutcome::Control));
    let final_result = StreamingRecognizeResponse {
        results: vec![StreamingRecognitionResult {
            alternatives: vec![SpeechRecognitionAlternative {
                transcript: "provisional until success".into(),
                confidence: 0.9,
            }],
            is_final: true,
            stability: 1.0,
        }],
        id: None,
    };
    assert!(matches!(
        sequence
            .decode(&GrpcResponseFrame::new(
                2,
                Bytes::from(final_result.encode_to_vec())
            ))
            .unwrap()
            .outcome,
        GrpcFrameOutcome::Semantic(_)
    ));
    assert!(
        sequence
            .finish(GrpcTransportEnd {
                status: GrpcStatusFacts {
                    code: 13,
                    message: "failed after content".into(),
                    details: Bytes::new(),
                    http_status: 500
                },
                response_metadata: BTreeMap::new(),
                trailers: BTreeMap::new(),
            })
            .is_err()
    );
}

#[test]
fn tts_codec_supports_unary_and_server_streaming_audio() {
    let encoded = request_bytes(
        "riva_tts",
        &json!({
            "text": "speak this",
            "language_code": "de-DE",
            "encoding": "ALAW",
            "sample_rate_hz": 44100,
            "voice_name": "voice-a",
        }),
        "ignored-model",
    );
    let mut request = SynthesizeSpeechRequest::decode(encoded).unwrap();
    assert_eq!(request.text, "speak this");
    assert_eq!(request.language_code, "de-DE");
    assert_eq!(request.encoding, AudioEncoding::Alaw as i32);
    assert_eq!(request.sample_rate_hz, 44100);
    assert_eq!(request.voice_name, "voice-a");
    assert_eq!(request.id.take().unwrap().value, REQUEST_ID.to_string());
    assert_eq!(
        wire_hex(&request.encode_to_vec()),
        "0a0a737065616b2074686973120564652d4445181420c4d8022a07766f6963652d61"
    );

    let response = SynthesizeSpeechResponse {
        audio: vec![4, 5, 6],
        meta: Some(SynthesizeSpeechResponseMetadata {
            text: "speak this".to_string(),
            processed_text: "Speak this.".to_string(),
            predicted_durations: vec![0.1],
        }),
        id: None,
    };
    let expected = json!({
        "audio": STANDARD.encode([4_u8, 5, 6]),
        "meta": {"text": "speak this", "processed_text": "Speak this."},
    });
    assert_eq!(
        decode_projection("riva_tts", false, &response.encode_to_vec()),
        expected
    );
    assert_eq!(
        decode_projection("riva_tts", true, &response.encode_to_vec()),
        expected
    );
}

#[test]
fn all_nlp_request_codecs_preserve_reference_fields() {
    let payload = json!({
        "texts": ["one", "two"],
        "top_n": 3,
        "model_name": "explicit-nlp",
        "language_code": "ja-JP",
    });
    let text_wire = request_bytes("riva_text_classify", &payload, "fallback");
    let mut text = TextClassRequest::decode(text_wire).unwrap();
    assert_eq!(text.text, ["one", "two"]);
    assert_eq!(text.top_n, 3);
    assert_eq!(text.model.as_ref().unwrap().model_name, "explicit-nlp");
    assert_eq!(text.id.take().unwrap().value, REQUEST_ID.to_string());
    assert_eq!(
        wire_hex(&text.encode_to_vec()),
        "0a036f6e650a0374776f10031a150a0c6578706c696369742d6e6c701a056a612d4a50"
    );

    let token =
        TokenClassRequest::decode(request_bytes("riva_token_classify", &payload, "fallback"))
            .unwrap();
    assert_eq!(token.text, ["one", "two"]);
    assert_eq!(token.top_n, 3);
    assert_eq!(token.model.unwrap().language_code, "ja-JP");

    for id in ["riva_transform_text", "riva_punctuate_text"] {
        let request =
            TextTransformRequest::decode(request_bytes(id, &payload, "fallback")).unwrap();
        assert_eq!(request.text, ["one", "two"]);
        assert_eq!(request.top_n, 3);
        assert_eq!(request.id.unwrap().value, REQUEST_ID.to_string());
    }

    let natural = NaturalQueryRequest::decode(request_bytes(
        "riva_natural_query",
        &json!({"query": "question", "context": "document", "top_n": 2}),
        "ignored",
    ))
    .unwrap();
    assert_eq!(natural.query, "question");
    assert_eq!(natural.context, "document");
    assert_eq!(natural.top_n, 2);
    assert_eq!(natural.id.unwrap().value, REQUEST_ID.to_string());

    let intent = AnalyzeIntentRequest::decode(request_bytes(
        "riva_analyze_intent",
        &json!({"query": "weather tomorrow", "domain": "weather"}),
        "ignored",
    ))
    .unwrap();
    assert_eq!(intent.query, "weather tomorrow");
    assert_eq!(intent.options.unwrap().domain, "weather");

    let entities = AnalyzeEntitiesRequest::decode(request_bytes(
        "riva_analyze_entities",
        &json!({"query": "NVIDIA"}),
        "ignored",
    ))
    .unwrap();
    assert_eq!(entities.query, "NVIDIA");
    assert!(entities.options.is_none());
}

#[test]
fn all_nlp_response_codecs_match_the_reference_json_contract() {
    let label = Classification {
        class_name: "positive".to_string(),
        score: 0.75,
    };
    let classify = TextClassResponse {
        results: vec![ClassificationResult {
            labels: vec![label.clone()],
        }],
        id: None,
    };
    assert_eq!(
        decode_projection("riva_text_classify", false, &classify.encode_to_vec()),
        json!({"results": [{"labels": [{"class_name": "positive", "score": 0.75}]}]})
    );

    let token = TokenClassResponse {
        results: vec![TokenClassSequence {
            results: vec![TokenClassValue {
                token: "NVIDIA".to_string(),
                label: vec![label.clone()],
                span: Vec::new(),
            }],
        }],
        id: None,
    };
    let expected_tokens = json!({"results": [{"tokens": [{
        "token": "NVIDIA",
        "labels": [{"class_name": "positive", "score": 0.75}],
    }]}]});
    for id in ["riva_token_classify", "riva_analyze_entities"] {
        assert_eq!(
            decode_projection(id, false, &token.encode_to_vec()),
            expected_tokens
        );
    }

    let transformed = TextTransformResponse {
        text: vec!["Hello.".to_string(), "World!".to_string()],
        id: None,
    };
    for id in ["riva_transform_text", "riva_punctuate_text"] {
        assert_eq!(
            decode_projection(id, false, &transformed.encode_to_vec()),
            json!({"texts": ["Hello.", "World!"]})
        );
    }

    let natural = NaturalQueryResponse {
        results: vec![NaturalQueryResult {
            answer: "answer".to_string(),
            score: 0.5,
        }],
        id: None,
    };
    assert_eq!(
        decode_projection("riva_natural_query", false, &natural.encode_to_vec()),
        json!({"results": [{"answer": "answer", "score": 0.5}]})
    );

    let intent = AnalyzeIntentResponse {
        intent: Some(label.clone()),
        slots: vec![TokenClassValue {
            token: "tomorrow".to_string(),
            label: vec![label],
            span: Vec::new(),
        }],
        domain_str: String::new(),
        domain: Some(Classification {
            class_name: "weather".to_string(),
            score: 1.0,
        }),
        id: None,
    };
    assert_eq!(
        decode_projection("riva_analyze_intent", false, &intent.encode_to_vec()),
        json!({
            "intent": {"class_name": "positive", "score": 0.75},
            "slots": [{
                "token": "tomorrow",
                "labels": [{"class_name": "positive", "score": 0.75}],
            }],
            "domain": {"class_name": "weather", "score": 1.0},
        })
    );
}

#[test]
fn unsupported_audio_encoding_falls_back_to_linear_pcm() {
    for id in ["riva_asr", "riva_tts"] {
        let payload = if id == "riva_asr" {
            json!({"audio": "", "encoding": "UNKNOWN"})
        } else {
            json!({"text": "hello", "encoding": "UNKNOWN"})
        };
        let bytes = request_bytes(id, &payload, "model");
        let encoding = if id == "riva_asr" {
            RecognizeRequest::decode(bytes)
                .unwrap()
                .config
                .unwrap()
                .encoding
        } else {
            SynthesizeSpeechRequest::decode(bytes).unwrap().encoding
        };
        assert_eq!(encoding, AudioEncoding::LinearPcm as i32);
    }
}

#[test]
fn grpc_operation_rejects_dispatch_overrides_that_cannot_be_represented_by_riva_protobuf() {
    let endpoint = prepared("riva_tts", false);
    let turns = [Turn {
        texts: vec![Media::new(vec!["speak this".to_owned()])],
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
    let body = BodyPlan::from_object(&serde_json::Map::new()).unwrap();
    let overrides = Overrides::from_map(serde_json::Map::from_iter([(
        "unrepresentable".to_owned(),
        Value::Bool(true),
    )]));

    let error = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &overrides,
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .unwrap_err();

    assert!(
        matches!(error, EndpointError::InvalidRequest(message) if message.contains("dispatch overrides"))
    );
}

#[test]
fn grpc_operation_uses_the_final_body_without_turns_and_captures_only_when_enabled() {
    let payload = json!({
        "text": "the final body",
        "sample_rate_hz": 16_000,
        "encoding": "FLAC",
    });

    let disabled = operation(
        "riva_tts",
        false,
        &payload,
        "ignored-model",
        RawCapturePolicy::Disabled,
    );
    assert!(disabled.request_projection().is_none());
    let request =
        SynthesizeSpeechRequest::decode(disabled.request().messages()[0].clone()).unwrap();
    assert_eq!(request.text, "the final body");
    assert_eq!(request.sample_rate_hz, 16_000);
    assert_eq!(request.encoding, AudioEncoding::Flac as i32);

    let enabled = operation(
        "riva_tts",
        false,
        &payload,
        "ignored-model",
        RawCapturePolicy::Enabled,
    );
    assert_eq!(
        enabled.request_projection(),
        Some(&Bytes::from_static(
            br#"{"text":"the final body","sample_rate_hz":16000,"encoding":"FLAC"}"#,
        )),
    );
}

#[test]
fn grpc_operation_rejects_unknown_fields_for_every_riva_request_shape() {
    let cases = [
        ("riva_asr", false, json!({"audio": STANDARD.encode(b"a")})),
        (
            "riva_asr",
            true,
            json!({"audio_chunks": [STANDARD.encode(b"a")]}),
        ),
        ("riva_tts", false, json!({"text": "speak"})),
        ("riva_text_classify", false, json!({"texts": ["text"]})),
        ("riva_token_classify", false, json!({"texts": ["text"]})),
        ("riva_transform_text", false, json!({"texts": ["text"]})),
        ("riva_punctuate_text", false, json!({"texts": ["text"]})),
        ("riva_natural_query", false, json!({"query": "question"})),
        ("riva_analyze_intent", false, json!({"query": "question"})),
        ("riva_analyze_entities", false, json!({"query": "question"})),
    ];

    for (id, streaming, mut payload) in cases {
        payload["unexpected"] = Value::Bool(true);
        let endpoint = prepared(id, streaming);
        let body = BodyPlan::from_object(payload.as_object().unwrap()).unwrap();
        let request = PreparedRequest::new(
            "model",
            &[],
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );

        let error = endpoint
            .prepare_grpc_operation(
                &request,
                &body,
                &LayeredSegmentStore::default(),
                &Overrides::new(),
                REQUEST_ID,
                RawCapturePolicy::Disabled,
            )
            .unwrap_err();
        assert!(
            matches!(error, EndpointError::InvalidRequest(ref message) if message.contains("unknown field")),
            "{id} accepted an unknown request field: {error}"
        );
    }
}
