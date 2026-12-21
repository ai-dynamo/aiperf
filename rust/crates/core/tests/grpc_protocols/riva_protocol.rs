// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::grpc_protocols::GrpcMethodCardinality;
use aiperf_core::grpc_protocols::riva::riva_proto::{RecognitionConfig, RecognizeRequest};
use aiperf_core::grpc_protocols::riva::{
    ANALYZE_ENTITIES, ANALYZE_INTENT, ASR_BIDI, ASR_UNARY, NATURAL_QUERY, PUNCTUATE_TEXT,
    TEXT_CLASSIFY, TOKEN_CLASSIFY, TRANSFORM_TEXT, TTS_STREAM, TTS_UNARY,
};
use prost::Message;

#[test]
fn recognize_request_round_trips_through_riva_wire_encoding() {
    let request = RecognizeRequest {
        config: Some(RecognitionConfig {
            language_code: "en-US".to_owned(),
            ..RecognitionConfig::default()
        }),
        audio: vec![1, 2, 3],
        id: None,
    };

    let bytes = request.encode_to_vec();
    let decoded = RecognizeRequest::decode(bytes.as_slice()).expect("valid Riva request");

    assert_eq!(decoded, request);
}

#[test]
fn rpc_descriptors_pin_riva_paths_and_cardinality() {
    let descriptors = [
        (
            ASR_UNARY,
            "/nvidia.riva.asr.RivaSpeechRecognition/Recognize",
            GrpcMethodCardinality::Unary,
        ),
        (
            ASR_BIDI,
            "/nvidia.riva.asr.RivaSpeechRecognition/StreamingRecognize",
            GrpcMethodCardinality::BidirectionalStreaming,
        ),
        (
            TTS_UNARY,
            "/nvidia.riva.tts.RivaSpeechSynthesis/Synthesize",
            GrpcMethodCardinality::Unary,
        ),
        (
            TTS_STREAM,
            "/nvidia.riva.tts.RivaSpeechSynthesis/SynthesizeOnline",
            GrpcMethodCardinality::ServerStreaming,
        ),
        (
            TEXT_CLASSIFY,
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/ClassifyText",
            GrpcMethodCardinality::Unary,
        ),
        (
            TOKEN_CLASSIFY,
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/ClassifyTokens",
            GrpcMethodCardinality::Unary,
        ),
        (
            TRANSFORM_TEXT,
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/TransformText",
            GrpcMethodCardinality::Unary,
        ),
        (
            PUNCTUATE_TEXT,
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/PunctuateText",
            GrpcMethodCardinality::Unary,
        ),
        (
            NATURAL_QUERY,
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/NaturalQuery",
            GrpcMethodCardinality::Unary,
        ),
        (
            ANALYZE_INTENT,
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/AnalyzeIntent",
            GrpcMethodCardinality::Unary,
        ),
        (
            ANALYZE_ENTITIES,
            "/nvidia.riva.nlp.RivaLanguageUnderstanding/AnalyzeEntities",
            GrpcMethodCardinality::Unary,
        ),
    ];

    for (descriptor, path, cardinality) in descriptors {
        assert_eq!(descriptor.path(), path);
        assert_eq!(descriptor.cardinality(), cardinality);
    }
}
