// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Riva gRPC RPC-path and streaming-cardinality descriptors.

use crate::grpc_protocols::{GrpcMethodCardinality, GrpcMethodDescriptor};

/// Riva unary automatic-speech-recognition RPC.
pub const ASR_UNARY: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/nvidia.riva.asr.RivaSpeechRecognition/Recognize",
    GrpcMethodCardinality::Unary,
);

/// Riva bidirectional-streaming automatic-speech-recognition RPC.
pub const ASR_BIDI: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/nvidia.riva.asr.RivaSpeechRecognition/StreamingRecognize",
    GrpcMethodCardinality::BidirectionalStreaming,
);

/// Riva unary text-to-speech RPC.
pub const TTS_UNARY: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/nvidia.riva.tts.RivaSpeechSynthesis/Synthesize",
    GrpcMethodCardinality::Unary,
);

/// Riva server-streaming text-to-speech RPC.
pub const TTS_STREAM: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/nvidia.riva.tts.RivaSpeechSynthesis/SynthesizeOnline",
    GrpcMethodCardinality::ServerStreaming,
);

/// Riva unary text-classification RPC.
pub const TEXT_CLASSIFY: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/nvidia.riva.nlp.RivaLanguageUnderstanding/ClassifyText",
    GrpcMethodCardinality::Unary,
);

/// Riva unary token-classification RPC.
pub const TOKEN_CLASSIFY: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/nvidia.riva.nlp.RivaLanguageUnderstanding/ClassifyTokens",
    GrpcMethodCardinality::Unary,
);

/// Riva unary text-transformation RPC.
pub const TRANSFORM_TEXT: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/nvidia.riva.nlp.RivaLanguageUnderstanding/TransformText",
    GrpcMethodCardinality::Unary,
);

/// Riva unary text-punctuation RPC.
pub const PUNCTUATE_TEXT: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/nvidia.riva.nlp.RivaLanguageUnderstanding/PunctuateText",
    GrpcMethodCardinality::Unary,
);

/// Riva unary natural-language-query RPC.
pub const NATURAL_QUERY: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/nvidia.riva.nlp.RivaLanguageUnderstanding/NaturalQuery",
    GrpcMethodCardinality::Unary,
);

/// Riva unary intent-analysis RPC.
pub const ANALYZE_INTENT: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/nvidia.riva.nlp.RivaLanguageUnderstanding/AnalyzeIntent",
    GrpcMethodCardinality::Unary,
);

/// Riva unary entity-analysis RPC.
pub const ANALYZE_ENTITIES: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/nvidia.riva.nlp.RivaLanguageUnderstanding/AnalyzeEntities",
    GrpcMethodCardinality::Unary,
);
