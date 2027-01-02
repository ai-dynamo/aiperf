// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared procedural coding corpus generation.
//!
//! Synthetic prompt generation and recorded-trace reconstruction both consume the
//! same seeded coding corpus builder through this dataset-owned helper, so the
//! token pool and its template mix stay byte-identical across both paths.

mod cicd_docs;
mod conversations;
mod conversations_advanced;
mod errors_diff;
mod go;
mod json_blocks;
mod ml;
mod prompts_conv;
mod python;
mod rust_lang;
mod sql;
mod templates;
mod tool;
mod tool_long;
mod typescript;
mod vocab;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::rng::PythonRandomGenerator;
use aiperf_core::rng::namespace;

use self::templates::{TemplateKind, TemplateRenderer};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodingCorpusError(String);

impl std::fmt::Display for CodingCorpusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CodingCorpusError {}

type CodingCorpusResult<T> = std::result::Result<T, CodingCorpusError>;

pub(crate) fn corpus_error(message: impl Into<String>) -> CodingCorpusError {
    CodingCorpusError(message.into())
}

/// Multiplier applied to every category's block count when building the pool,
/// matching the oracle's `int(count * self._pool_scale)`: a fractional
/// scale truncates. Python clamps its own `_pool_scale` to `>= 1.0`; only this
/// module's tests pass a fractional scale.
const POOL_SCALE: f64 = 1.0;

const TOOL_POOL_BLOCK_COUNTS: &[(TemplateKind, usize)] = &[
    (TemplateKind::Python, 45),
    (TemplateKind::Go, 45),
    (TemplateKind::Rust, 45),
    (TemplateKind::TypeScript, 45),
    (TemplateKind::MlTraining, 30),
    (TemplateKind::MlInference, 25),
    (TemplateKind::MlConfig, 15),
    (TemplateKind::BashOutput, 130),
    (TemplateKind::MlTrainingLog, 20),
    (TemplateKind::JsonResponse, 80),
    (TemplateKind::ErrorTraceback, 45),
    (TemplateKind::CudaError, 20),
    (TemplateKind::Sql, 20),
    (TemplateKind::UserPrompt, 35),
    (TemplateKind::ToolUse, 25),
    (TemplateKind::Conversation, 90),
    (TemplateKind::GitDiff, 15),
    (TemplateKind::Cicd, 15),
    (TemplateKind::Config, 15),
    (TemplateKind::Markdown, 15),
    (TemplateKind::TestOutput, 15),
];

/// Cache identity for the procedurally generated coding corpus.
///
/// Deliberately not the RNG namespace
/// [`namespace::DATASET_CODING_CONTENT_TEMPLATE`]: that string names a random
/// stream, and reusing it as a cache identity would let any other generator
/// drawing from the same stream with the same seed and scale collide with this
/// entry. This constant names the cache entry and nothing else.
const CODING_CORPUS_CACHE_IDENTITY: &str = "cache.coding_corpus.v1";

/// Build the shared coding corpus token stream for one tokenizer and seed.
///
/// The pool is a pure function of `(root_seed, scale, tokenizer identity)`:
/// the template stream is derived from `root_seed`, the renderer draws only
/// from that stream, and the shuffle consumes the same stream. Two builds with
/// the same inputs are therefore byte-identical, which is what lets the
/// finished stream live in the process corpus cache and be reused by every
/// later load in the process instead of being re-rendered and re-encoded.
pub fn build_coding_corpus(
    tokenizer: &dyn TextTokenizer,
    root_seed: u64,
) -> CodingCorpusResult<Vec<u32>> {
    build_scaled_corpus_cached(tokenizer, root_seed, POOL_SCALE)
}

/// Build the corpus through the process cache, keyed by its deterministic
/// inputs.
///
/// The cached entry is the finished token stream, not a digest of the rendered
/// text: rendering ~600 template blocks costs more than the encode, so a
/// text-digest cache would still pay the larger half of the fixed cost on every
/// load. [`build_scaled_corpus`] stays the uncached reference the identity test
/// compares against.
///
/// A hit is not free: the returned `Vec<u32>` is a copy of the whole cached
/// stream (`tokens.to_vec()`). That copy is also the safety property — callers
/// own their tokens and cannot corrupt the shared entry.
fn build_scaled_corpus_cached(
    tokenizer: &dyn TextTokenizer,
    root_seed: u64,
    scale: f64,
) -> CodingCorpusResult<Vec<u32>> {
    crate::dataset::synthesis::corpus::tokenize_procedural_corpus_cached(
        CODING_CORPUS_CACHE_IDENTITY,
        root_seed,
        scale.to_bits(),
        tokenizer,
        || build_scaled_corpus(tokenizer, root_seed, scale),
    )
    .map(|tokens| tokens.to_vec())
}

/// [`build_scaled_corpus_cached`] against an explicit cache.
///
/// The process-wide cache evicts FIFO at eight entries with no refresh on a
/// hit, so a test that asserts a repeat is a hit must not share it with tests
/// that insert entries in parallel.
#[cfg(test)]
fn build_scaled_corpus_cached_in(
    cache: &crate::dataset::synthesis::corpus::CorpusTokenCache,
    tokenizer: &dyn TextTokenizer,
    root_seed: u64,
    scale: f64,
) -> CodingCorpusResult<Vec<u32>> {
    crate::dataset::synthesis::corpus::tokenize_procedural_corpus_cached_in(
        cache,
        CODING_CORPUS_CACHE_IDENTITY,
        root_seed,
        scale.to_bits(),
        tokenizer,
        || build_scaled_corpus(tokenizer, root_seed, scale),
    )
    .map(|tokens| tokens.to_vec())
}

/// Build the corpus at an explicit pool scale, uncached.
///
/// This is the reference implementation: it renders and encodes on every call.
/// Tests use a fractional scale to exercise seed stability without paying for
/// the full token pool every time, and the cache identity test uses it as the
/// serial baseline the cached path must reproduce byte for byte.
fn build_scaled_corpus(
    tokenizer: &dyn TextTokenizer,
    root_seed: u64,
    scale: f64,
) -> CodingCorpusResult<Vec<u32>> {
    let scaled = |count: usize| (count as f64 * scale) as usize;
    let template_seed = PythonRandomGenerator::derive_child_seed(
        root_seed,
        namespace::DATASET_CODING_CONTENT_TEMPLATE,
    );
    let mut renderer = TemplateRenderer::new(template_seed);
    let capacity: usize = TOOL_POOL_BLOCK_COUNTS
        .iter()
        .map(|&(_, count)| scaled(count))
        .sum();
    let mut blocks = Vec::with_capacity(capacity);
    for &(kind, count) in TOOL_POOL_BLOCK_COUNTS {
        for ordinal in 0..scaled(count) {
            blocks.push(renderer.render(kind, ordinal)?);
        }
    }
    renderer.shuffle(&mut blocks);
    tokenizer
        .encode(&blocks.join("\n\n"))
        .map_err(|error| corpus_error(error.to_string()))
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use aiperf_core::model::exchange::{TextTokenizer, TokenizerResult};
    use aiperf_core::tokenizers::TiktokenTokenizer;

    use super::*;

    /// A real tiktoken encoder that counts how many times it is asked to encode.
    ///
    /// It reports the inner tokenizer's semantic identity, so it shares the
    /// production cache entry for a given seed. The counter is what turns "the
    /// second build returned the same bytes" into "the second build did no
    /// work": with a cache, a repeat must not reach the encoder at all.
    struct CountingTokenizer {
        inner: TiktokenTokenizer,
        encodes: AtomicUsize,
    }

    impl CountingTokenizer {
        fn new() -> Self {
            Self {
                inner: TiktokenTokenizer::builtin(),
                encodes: AtomicUsize::new(0),
            }
        }

        fn encodes(&self) -> usize {
            self.encodes.load(Ordering::SeqCst)
        }
    }

    impl TextTokenizer for CountingTokenizer {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            self.encodes.fetch_add(1, Ordering::SeqCst);
            self.inner.encode(text)
        }

        fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
            self.inner.decode(token_ids)
        }

        fn decode_lossy(&self, token_ids: &[u32]) -> TokenizerResult<String> {
            self.inner.decode_lossy(token_ids)
        }

        fn bos_token_id(&self) -> Option<u32> {
            self.inner.bos_token_id()
        }

        fn eos_token_id(&self) -> Option<u32> {
            self.inner.eos_token_id()
        }

        fn name(&self) -> &str {
            "counting-tiktoken"
        }

        fn corpus_cache_key(&self) -> Option<Cow<'static, str>> {
            self.inner.corpus_cache_key()
        }
    }

    /// The cached build must be byte-identical to the uncached serial build.
    ///
    /// This is the identity gate for the process cache: the cache is only sound
    /// because the pool is a pure function of `(root_seed, scale, tokenizer)`.
    /// The reference is computed by the uncached [`build_scaled_corpus`], so the
    /// assertion cannot pass by both sides taking the same path. The cached path
    /// is called twice to prove a repeat is stable, and a second seed is checked
    /// against its own uncached reference so a cache that ignored the seed would
    /// fail here rather than silently serve the wrong corpus.
    #[test]
    fn cached_coding_corpus_is_byte_identical_to_the_uncached_serial_build() {
        let tokenizer = TiktokenTokenizer::builtin();
        let serial = build_scaled_corpus(&tokenizer, 42, POOL_SCALE).expect("uncached corpus");
        assert!(!serial.is_empty(), "the reference corpus must be non-empty");

        let first = build_coding_corpus(&tokenizer, 42).expect("cached corpus");
        let repeated = build_coding_corpus(&tokenizer, 42).expect("cached corpus repeat");
        assert_eq!(
            first, serial,
            "the cached build must match the serial build"
        );
        assert_eq!(repeated, first, "a repeat build must return the same bytes");

        let other_serial =
            build_scaled_corpus(&tokenizer, 43, POOL_SCALE).expect("uncached second corpus");
        let other = build_coding_corpus(&tokenizer, 43).expect("cached second corpus");
        assert_ne!(
            other, serial,
            "a different seed must not be served the same entry"
        );
        assert_eq!(
            other, other_serial,
            "each seed's cached build must match its own serial build"
        );
    }

    /// A cache hit must skip both the render and the encode.
    ///
    /// The byte-identity test above would still pass if the cache re-encoded on
    /// every call, so this counts encoder invocations: a repeat build of the same
    /// seed must not reach the encoder, and a different seed must. It runs
    /// against a private cache: the process-wide one evicts FIFO at eight
    /// entries without refreshing on a hit, so a parallel test inserting eight
    /// entries between the cold and repeat builds would turn the repeat into a
    /// miss.
    #[test]
    fn coding_corpus_cache_hit_skips_the_encoder() {
        let cache = crate::dataset::synthesis::corpus::CorpusTokenCache::new_for_test();
        let tokenizer = CountingTokenizer::new();
        let first = build_scaled_corpus_cached_in(&cache, &tokenizer, 4_242, POOL_SCALE)
            .expect("first build");
        assert_eq!(tokenizer.encodes(), 1, "a cold build encodes exactly once");
        let repeated = build_scaled_corpus_cached_in(&cache, &tokenizer, 4_242, POOL_SCALE)
            .expect("repeat build");
        assert_eq!(
            tokenizer.encodes(),
            1,
            "a cache hit must not reach the encoder"
        );
        assert_eq!(repeated, first);

        let _different = build_scaled_corpus_cached_in(&cache, &tokenizer, 4_243, POOL_SCALE)
            .expect("different seed");
        assert_eq!(
            tokenizer.encodes(),
            2,
            "a different seed is a miss and must encode"
        );
    }

    #[test]
    fn coding_corpus_is_seeded_and_reproducible() {
        let tokenizer = TiktokenTokenizer::builtin();
        let first = build_scaled_corpus(&tokenizer, 17, 0.25).expect("first corpus");
        let repeated = build_scaled_corpus(&tokenizer, 17, 0.25).expect("repeated corpus");
        let different = build_scaled_corpus(&tokenizer, 18, 0.25).expect("different corpus");
        assert!(!first.is_empty());
        assert_eq!(
            first, repeated,
            "same seed reproduces the corpus byte-for-byte"
        );
        assert_ne!(
            first, different,
            "a different seed yields a different corpus"
        );
    }

    #[test]
    fn every_template_kind_yields_structural_variety() {
        const KINDS: &[TemplateKind] = &[
            TemplateKind::Python,
            TemplateKind::Go,
            TemplateKind::Rust,
            TemplateKind::TypeScript,
            TemplateKind::MlTraining,
            TemplateKind::MlInference,
            TemplateKind::MlConfig,
            TemplateKind::BashOutput,
            TemplateKind::MlTrainingLog,
            TemplateKind::JsonResponse,
            TemplateKind::ErrorTraceback,
            TemplateKind::CudaError,
            TemplateKind::Sql,
            TemplateKind::UserPrompt,
            TemplateKind::ToolUse,
            TemplateKind::Conversation,
            TemplateKind::GitDiff,
            TemplateKind::Cicd,
            TemplateKind::Config,
            TemplateKind::Markdown,
            TemplateKind::TestOutput,
        ];
        let mut renderer = TemplateRenderer::new(2026);
        for kind in KINDS {
            let mut seen = std::collections::HashSet::new();
            for ordinal in 0..8 {
                seen.insert(renderer.render(*kind, ordinal).expect("render"));
            }
            assert!(
                seen.len() > 1,
                "template kind {kind:?} produced no variety across 8 renders"
            );
        }
    }
}
