// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Synthetic dataset content for AIPerf.
//!
//! Deterministic prompt generation over the native `coding`/`sonnet` corpora,
//! prompt budgets, random-range draws, data-learned empirical sampling,
//! trace-prefix synthesis, and synthetic audio, image, and video media. The
//! dataset model and error types this module produces live in `crate::dataset`.

pub mod coding;
pub mod corpus;
mod corpus_chunking;
pub mod empirical;
pub mod generator;
pub mod prompt;
pub mod prompt_budget;
pub mod random_range;
pub mod trace;

pub use corpus::{
    MAX_CHARS_PER_CHUNK, SHAKESPEARE_CORPUS, tokenize_corpus_chunked, tokenize_sonnet_corpus,
};
pub use empirical::{EmpiricalSampler, EmpiricalSamplerStats, EmpiricalValue};
pub use prompt::{
    CorpusPromptGeneratorFactory, GeneratedPrompt, PreparedCorpusPromptGeneratorFactory,
    PromptGenerator, PromptGeneratorFactory,
};
pub use trace::{
    PrefixTraceSynthesizer, TraceSynthesisConfig, TraceSynthesisRecord, TraceSynthesizer,
};
