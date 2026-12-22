// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Corpus-backed synthetic prompt generation for trace and synthetic datasets.
//!
//! The block-cache algorithm works as follows: each hash id owns one token
//! block, the final block may be shorter, an ordinary newline separator occupies
//! the first token when available, and sampled corpus tokens wrap at the corpus boundary.
//! After one unchanged corpus draw, each hash block and un-hashed tail moves forward,
//! wrapping, to the first tokenizer-provided word-start token within `min(256, corpus_len)`
//! positions; no hit keeps the drawn start. Alignment prevents mid-word re-splitting
//! where a word start is found, and a partial block remains a prefix of its full block.
//! Separator whitespace or punctuation can still merge at block boundaries, so
//! re-tokenized prompts can be a few tokens short; there is no decode-then-trim pass.
//! The no-decode token path: raw-token endpoints receive the sampled IDs
//! directly, with EOS replaced before engine admission.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use aiperf_core::rng::namespace;
use aiperf_core::rng::namespace::DATASET_PROMPT_CORPUS;
use aiperf_core::rng::{
    ConfiguredRandomGenerator, HashIdSource, RandomGenerator, RngRoot, RuntimeRandomGenerator,
};

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::synthesis::corpus::{SHAKESPEARE_CORPUS, tokenize_corpus_cached};
use crate::dataset::synthesis::random_range::{
    RandomCorpusStyle, ReferenceRandomStream, SeededRandomRangePlan,
};
#[allow(unused_imports)]
use aiperf_core::model::exchange::{TextEncoder, TextTokenizer, TokenizerError, TokenizerResult};

/// Longest forward search for a word boundary after the unchanged corpus draw.
const MAX_WORD_START_SEARCH: usize = 256;

/// Return the first word-start position at or after `start`, wrapping once.
/// No hit within the bounded window keeps the drawn position unchanged.
fn next_word_start(corpus: &[u32], start: usize, word_starts: &HashSet<u32>) -> usize {
    debug_assert!(!corpus.is_empty() && start < corpus.len());
    for offset in 0..MAX_WORD_START_SEARCH.min(corpus.len()) {
        let position = (start + offset) % corpus.len();
        if word_starts.contains(&corpus[position]) {
            return position;
        }
    }
    start
}

fn adjust_word_start(corpus: &[u32], start: usize, word_starts: Option<&HashSet<u32>>) -> usize {
    word_starts.map_or(start, |starts| next_word_start(corpus, start, starts))
}

/// Reject adjacent newline-only blocks, which can merge into one token.
fn reject_separator_only_blocks(block_size: usize, separator: Option<u32>) -> Result<()> {
    if block_size == 1 && separator.is_some() {
        return Err(DatasetError::Validation(
            "Hash-based prompt synthesis with newline separators requires block_size >= 2.".into(),
        ));
    }
    Ok(())
}

/// Generated text paired with the authoritative token sequence used to build it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedPrompt {
    /// Decoded prompt text.
    pub text: String,
    /// Exact token ids used for content addressing and input accounting.
    pub tokens: Vec<u32>,
}

/// A text-path prompt whose pure token materialization and decode can run off
/// the ordered RNG-planning thread. Corpus plans retain window descriptors,
/// not a full token vector or a cached token vector for each hash identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingTextPrompt {
    tokens: PendingPromptTokens,
    lossy: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PendingPromptTokens {
    Ready(Vec<u32>),
    Corpus {
        corpus: Arc<[u32]>,
        seed: Arc<aiperf_core::rng::HashIdSeedPlan>,
        separator: Option<u32>,
        blocks: Vec<Arc<CorpusHashBlock>>,
        // Indices first registered by this prompt, in draw order. Avoid a
        // second serial hash-table pass over every shared-prefix occurrence.
        new_blocks: Vec<usize>,
        tail: Option<(usize, usize)>,
        len: usize,
    },
}

/// A unique hash identity's lazily materialized corpus offset.
/// The trace-scoped seed belongs to its pending prompt, not every block.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CorpusHashBlock {
    hash_id: i64,
    len: usize,
    word_starts: Option<Arc<HashSet<u32>>>,
    start: OnceLock<usize>,
}

impl CorpusHashBlock {
    fn start(&self, seed: &aiperf_core::rng::HashIdSeedPlan, corpus: &[u32]) -> Result<usize> {
        self.start_with_draw(corpus, || {
            seed.randrange_for_hash_id(self.hash_id, corpus.len() as u64)
                .map_err(|error| DatasetError::Validation(error.to_string()))
        })
    }

    fn start_with_draw(&self, corpus: &[u32], draw: impl FnOnce() -> Result<u64>) -> Result<usize> {
        if let Some(start) = self.start.get() {
            return Ok(*start);
        }
        // The oracle consumes exactly one draw. Moving the position afterwards
        // keeps shorter windows for this hash id prefixes of longer windows.
        let drawn = draw()? as usize;
        let start = adjust_word_start(corpus, drawn, self.word_starts.as_deref());
        Ok(*self.start.get_or_init(|| start))
    }
}

impl PendingPromptTokens {
    fn materialize(self) -> Result<Vec<u32>> {
        match self {
            Self::Ready(tokens) => Ok(tokens),
            Self::Corpus {
                corpus,
                seed,
                separator,
                blocks,
                tail,
                len,
                ..
            } => {
                let mut tokens = Vec::with_capacity(len);
                for block in blocks {
                    let start = block.start(&seed, &corpus)?;
                    let body = match separator {
                        Some(separator) => {
                            tokens.push(separator);
                            block.len.saturating_sub(1)
                        }
                        None => block.len,
                    };
                    append_corpus_window(&corpus, start, body, &mut tokens);
                }
                if let Some((start, len)) = tail {
                    append_corpus_window(&corpus, start, len, &mut tokens);
                }
                debug_assert_eq!(tokens.len(), len);
                Ok(tokens)
            }
        }
    }
}

impl PendingTextPrompt {
    /// Materialize each unique hash offset in parallel, with first-appearance
    /// ordering for errors. Planning has already consumed shared RNG draws;
    /// this phase derives only independent per-hash seeds and first offsets.
    pub fn prepare_batch<'a>(prompts: impl Iterator<Item = &'a Self>) -> Result<()> {
        use rayon::prelude::*;
        let mut unique = Vec::new();
        for prompt in prompts {
            if let PendingPromptTokens::Corpus {
                blocks,
                new_blocks,
                corpus,
                seed,
                ..
            } = &prompt.tokens
            {
                for index in new_blocks {
                    let block = &blocks[*index];
                    if block.start.get().is_none() {
                        unique.push((block, seed, corpus));
                    }
                }
            }
        }
        let results: Vec<_> = unique
            .par_iter()
            .map(|(block, seed, corpus)| block.start(seed, corpus))
            .collect();
        for result in results {
            result?;
        }
        Ok(())
    }

    /// Materialize and decode on the caller's worker. Concatenate token windows
    /// before lossy decoding: replacing UTF-8 errors per block changes bytes at
    /// boundaries, so streaming decoded blocks directly is not equivalent.
    pub fn decode(self, tokenizer: &dyn TextTokenizer) -> Result<GeneratedPrompt> {
        let tokens = self.tokens.materialize()?;
        let text = if self.lossy {
            tokenizer.decode_lossy(&tokens)?
        } else {
            tokenizer.decode(&tokens)?
        };
        Ok(GeneratedPrompt { text, tokens })
    }
}

/// Stateful exact-length prompt generator.
pub trait PromptGenerator {
    /// Generate exact raw token IDs without decoding them to text.
    fn generate_token_ids(
        &mut self,
        num_tokens: usize,
        hash_ids: &[i64],
        block_size: usize,
    ) -> Result<Vec<u32>>;

    /// Generate `num_tokens`, reusing blocks identified by `hash_ids` when
    /// supplied. `block_size` must frame those identifiers exactly.
    fn generate(
        &mut self,
        num_tokens: usize,
        hash_ids: &[i64],
        block_size: usize,
    ) -> Result<GeneratedPrompt>;

    /// Plan the text path's exact prompt for deferred materialization/decode,
    /// consuming shared RNG draws in the same order as
    /// [`generate`](Self::generate). Independent hash reseeds may be deferred.
    /// Returns `None` when decoding consumes shared draws; the caller then
    /// runs `generate` inline.
    ///
    /// Unlike [`generate_token_ids`](Self::generate_token_ids) (the raw
    /// dispatch path), the assembled sequence keeps separator and other
    /// special tokens intact for text decoding — no EOS scrub.
    fn plan_text_generation(
        &mut self,
        _num_tokens: usize,
        _hash_ids: &[i64],
        _block_size: usize,
    ) -> Result<Option<PendingTextPrompt>> {
        Ok(None)
    }

    /// Scope subsequent hash-id blocks to one trace source and drop blocks
    /// cached under the previous scope, mirroring the oracle's
    /// `BaseTraceDatasetLoader._init_trace_scope`. Generators without
    /// hash-addressed blocks ignore it.
    fn set_trace_scope(&mut self, _trace_id: &str) {}

    /// Generate an additive prefix without consuming a body ordinal.
    fn generate_prefix(&mut self, num_tokens: usize) -> Result<GeneratedPrompt> {
        self.generate(num_tokens, &[], 1)
    }

    /// Generate standalone prefix IDs without requiring text decoding.
    fn generate_prefix_token_ids(&mut self, num_tokens: usize) -> Result<Vec<u32>> {
        Ok(self.generate_prefix(num_tokens)?.tokens)
    }

    /// Generate a body and prepend already-materialized prefix IDs.
    fn generate_with_prefix(
        &mut self,
        _num_tokens: usize,
        _prefix_tokens: &[u32],
    ) -> Result<GeneratedPrompt> {
        Err(DatasetError::Validation(
            "prompt generator does not support additive prefixes".into(),
        ))
    }

    /// Generate raw body IDs and prepend already-materialized prefix IDs.
    fn generate_token_ids_with_prefix(
        &mut self,
        num_tokens: usize,
        prefix_tokens: &[u32],
    ) -> Result<Vec<u32>> {
        let mut tokens = Vec::with_capacity(prefix_tokens.len().saturating_add(num_tokens));
        tokens.extend_from_slice(prefix_tokens);
        if num_tokens > 0 {
            tokens.extend(self.generate_token_ids(num_tokens, &[], 1)?);
        }
        if tokens.is_empty() {
            return Err(DatasetError::Validation(
                "synthetic prompt and prefix cannot both be empty".into(),
            ));
        }
        Ok(tokens)
    }
}

/// Factory seam giving every composition pass independent deterministic state.
pub trait PromptGeneratorFactory: Send + Sync {
    /// Create a generator for one tokenizer and RNG root.
    fn create<'a>(
        &self,
        tokenizer: &'a dyn TextTokenizer,
        root: RngRoot,
    ) -> Result<Box<dyn PromptGenerator + 'a>>;

    /// The oracle prompt-stream namespaces for the corpus this factory
    /// builds. Composers derive their ISL and prefix-selection streams from
    /// these so the stream identity follows the corpus: sonnet/random/custom
    /// corpora run on the oracle `PromptGenerator`'s `dataset.prompt.*`
    /// streams; the coding corpus runs on
    /// `CodingContentGenerator`'s `dataset.coding_content.*` streams.
    fn prompt_stream_namespaces(&self) -> PromptStreamNamespaces {
        PromptStreamNamespaces::PROMPT
    }
}

/// Oracle prompt-stream namespaces for one prompt corpus selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptStreamNamespaces {
    /// Corpus window sampling and hash-id reseed base.
    pub corpus: &'static str,
    /// ISL `calculate_num_tokens` draws.
    pub length: &'static str,
    /// Prefix-pool selection.
    pub prefix: &'static str,
}

impl PromptStreamNamespaces {
    /// The `dataset.prompt.*` streams of the oracle `PromptGenerator`.
    pub const PROMPT: Self = Self {
        corpus: DATASET_PROMPT_CORPUS,
        length: namespace::DATASET_PROMPT_LENGTH,
        prefix: namespace::DATASET_PROMPT_PREFIX,
    };
    /// The `dataset.coding_content.*` streams of the oracle
    /// `CodingContentGenerator`, all derived directly off the run root.
    pub const CODING: Self = Self {
        corpus: namespace::DATASET_CODING_CONTENT_CORPUS,
        length: namespace::DATASET_CODING_CONTENT_LENGTH,
        prefix: namespace::DATASET_CODING_CONTENT_PREFIX,
    };
}

/// Text body a [`CorpusPromptGeneratorFactory`] samples prompts from.
///
/// A trait-free enum is deliberate: the corpus choice is authored data, not a
/// separate behavior interface.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CorpusSource {
    /// The embedded Shakespeare ("sonnet") product-default corpus.
    Sonnet,
    /// The seeded procedural coding/tool corpus shared with recorded traces.
    Coding,
    /// Tokenizer-driven synthetic random generation.
    Random,
    /// A caller-supplied corpus body (custom-corpus configs and tests).
    Custom(String),
}

/// Corpus-token generator with prefix block reuse.
///
/// The default Shakespeare corpus is tokenized once through the character-chunked
/// [`crate::dataset::synthesis::corpus::tokenize_corpus_chunked`] policy, then sampled with wrap-around and prefix
/// block reuse to produce exact-length synthetic prompts.
#[derive(Debug, Clone)]
pub struct CorpusPromptGeneratorFactory {
    corpus: CorpusSource,
    random_style: RandomCorpusStyle,
    reference_random: Option<ReferenceRandomPromptConfig>,
}

#[derive(Debug, Clone)]
struct ReferenceRandomPromptConfig {
    style: RandomCorpusStyle,
    offsets: Arc<[usize]>,
    seeded_plan: Option<SeededRandomRangePlan>,
}

impl CorpusPromptGeneratorFactory {
    /// Use the embedded Shakespeare ("sonnet") product-default corpus.
    pub fn sonnet() -> Self {
        Self {
            corpus: CorpusSource::Sonnet,
            random_style: RandomCorpusStyle::Vllm,
            reference_random: None,
        }
    }

    /// Use the seeded procedural coding/tool corpus.
    pub fn coding() -> Self {
        Self {
            corpus: CorpusSource::Coding,
            random_style: RandomCorpusStyle::Vllm,
            reference_random: None,
        }
    }

    /// Use tokenizer-driven synthetic random generation.
    pub fn random() -> Self {
        Self::random_with_style(RandomCorpusStyle::Vllm)
    }

    /// Use tokenizer-driven random generation with `style`'s token pool.
    pub fn random_with_style(style: RandomCorpusStyle) -> Self {
        Self {
            corpus: CorpusSource::Random,
            random_style: style,
            reference_random: None,
        }
    }

    /// Use a reference style and preseeded conversation offsets.
    pub fn random_reference(style: RandomCorpusStyle, offsets: Arc<[usize]>) -> Self {
        Self {
            corpus: CorpusSource::Random,
            random_style: style,
            reference_random: Some(ReferenceRandomPromptConfig {
                style,
                offsets,
                seeded_plan: None,
            }),
        }
    }

    /// Continue prompt and prefix draws from a complete seeded range plan.
    pub fn random_reference_plan(plan: SeededRandomRangePlan) -> Self {
        let style = plan.style();
        let offsets = Arc::from(plan.offsets());
        Self {
            corpus: CorpusSource::Random,
            random_style: style,
            reference_random: Some(ReferenceRandomPromptConfig {
                style,
                offsets,
                seeded_plan: Some(plan),
            }),
        }
    }

    /// Use a caller-provided non-empty corpus body.
    ///
    /// The corpus is tokenized through the same character-chunked policy as the
    /// sonnet corpus, so a custom source stays on the identical reproducibility
    /// contract.
    pub fn new(corpus: impl Into<String>) -> Result<Self> {
        let corpus = corpus.into();
        if corpus.trim().is_empty() {
            return Err(DatasetError::Validation(
                "prompt generator corpus cannot be empty".into(),
            ));
        }
        Ok(Self {
            corpus: CorpusSource::Custom(corpus),
            random_style: RandomCorpusStyle::Vllm,
            reference_random: None,
        })
    }

    /// Tokenize this corpus once and return a factory that creates generators
    /// without re-tokenizing.
    ///
    /// Fixed-text corpora also reuse process-cached tokens when the tokenizer
    /// exposes a semantic cache identity. Preparing explicitly retains the token
    /// stream even if that bounded cache later evicts it. Generator creation
    /// always builds independent RNG and block-cache state.
    pub fn prepare(
        &self,
        tokenizer: &dyn TextTokenizer,
    ) -> Result<PreparedCorpusPromptGeneratorFactory> {
        Ok(PreparedCorpusPromptGeneratorFactory {
            namespaces: self.prompt_stream_namespaces(),
            source: match &self.corpus {
                CorpusSource::Random => PreparedPromptGeneratorSource::Random(self.random_style),
                _ => PreparedPromptGeneratorSource::Corpus(tokenize_corpus_arc(
                    &self.corpus,
                    tokenizer,
                    None,
                )?),
            },
        })
    }
}

impl Default for CorpusPromptGeneratorFactory {
    /// The default corpus is the Shakespeare sonnet text.
    fn default() -> Self {
        Self::sonnet()
    }
}

impl PromptGeneratorFactory for CorpusPromptGeneratorFactory {
    fn create<'a>(
        &self,
        tokenizer: &'a dyn TextTokenizer,
        root: RngRoot,
    ) -> Result<Box<dyn PromptGenerator + 'a>> {
        match &self.corpus {
            CorpusSource::Random => Ok(Box::new(RandomPromptGenerator::new(
                tokenizer,
                root,
                self.random_style,
                self.reference_random.clone(),
            )?)),
            _ => {
                // Tokenize once into Arc and build the generator directly — avoid
                // the prepare→create detour that would Arc::clone a temporary
                // factory.
                Ok(Box::new(CorpusPromptGenerator::from_corpus_tokens(
                    tokenize_corpus_arc(&self.corpus, tokenizer, Some(root))?,
                    tokenizer,
                    root,
                    self.prompt_stream_namespaces().corpus,
                )?))
            }
        }
    }

    fn prompt_stream_namespaces(&self) -> PromptStreamNamespaces {
        match &self.corpus {
            CorpusSource::Coding => PromptStreamNamespaces::CODING,
            _ => PromptStreamNamespaces::PROMPT,
        }
    }
}

/// Prepared corpus tokens shared across many cheap generator creations.
///
/// Constructed by [`CorpusPromptGeneratorFactory::prepare`]. Each
/// [`PromptGeneratorFactory::create`] clones an [`Arc`] of the token stream and
/// builds fresh RNG / block-cache state; the corpus is not re-tokenized.
#[derive(Debug, Clone)]
pub struct PreparedCorpusPromptGeneratorFactory {
    source: PreparedPromptGeneratorSource,
    namespaces: PromptStreamNamespaces,
}

#[derive(Debug, Clone)]
enum PreparedPromptGeneratorSource {
    Corpus(Arc<[u32]>),
    Random(RandomCorpusStyle),
}

impl PromptGeneratorFactory for PreparedCorpusPromptGeneratorFactory {
    fn create<'a>(
        &self,
        tokenizer: &'a dyn TextTokenizer,
        root: RngRoot,
    ) -> Result<Box<dyn PromptGenerator + 'a>> {
        match &self.source {
            PreparedPromptGeneratorSource::Corpus(corpus_tokens) => {
                Ok(Box::new(CorpusPromptGenerator::from_corpus_tokens(
                    Arc::clone(corpus_tokens),
                    tokenizer,
                    root,
                    self.namespaces.corpus,
                )?))
            }
            PreparedPromptGeneratorSource::Random(style) => Ok(Box::new(
                RandomPromptGenerator::new(tokenizer, root, *style, None)?,
            )),
        }
    }

    fn prompt_stream_namespaces(&self) -> PromptStreamNamespaces {
        self.namespaces
    }
}

/// Build or tokenize one corpus into a non-empty shared token stream.
fn tokenize_corpus_arc(
    corpus: &CorpusSource,
    tokenizer: &dyn TextTokenizer,
    root: Option<RngRoot>,
) -> Result<Arc<[u32]>> {
    let corpus_tokens = match corpus {
        CorpusSource::Sonnet => tokenize_corpus_cached(SHAKESPEARE_CORPUS, tokenizer)?,
        CorpusSource::Coding => {
            let root = root.ok_or_else(|| {
                DatasetError::Validation(
                    "coding corpus preparation requires generator creation with a run root".into(),
                )
            })?;
            // The oracle derives every coding-content stream directly off the
            // run root, so pool construction
            // consumes the run seed itself — `build_coding_corpus` applies the
            // `dataset.coding_content.template` derivation — with no
            // intermediate hop. A seedless root keeps the pool entropy-drawn,
            // matching the oracle's None-seeded derive.
            let seed = root.seed().unwrap_or_else(|| {
                root.derive_seed_or_entropy(namespace::DATASET_CODING_CONTENT_TEMPLATE)
            });
            crate::dataset::synthesis::coding::build_coding_corpus(tokenizer, seed)
                .map(Arc::from)
                .map_err(|error| DatasetError::Validation(error.to_string()))?
        }
        CorpusSource::Random => {
            return Err(DatasetError::Validation(
                "random prompt generation does not use a reusable corpus token stream".into(),
            ));
        }
        CorpusSource::Custom(text) => tokenize_corpus_cached(text, tokenizer)?,
    };
    if corpus_tokens.is_empty() {
        return Err(DatasetError::Validation(
            "prompt generator corpus encoded to zero tokens".into(),
        ));
    }
    Ok(corpus_tokens)
}

struct CorpusPromptGenerator<'a> {
    corpus_tokens: Arc<[u32]>,
    block_separator: Option<u32>,
    tokenizer: &'a dyn TextTokenizer,
    rng: ConfiguredRandomGenerator,
    /// Per-`(trace_id, hash_id)` reseeded block stream, built from the corpus
    /// stream exactly as the oracle's `HashIdRandomGenerator.from_base_rng`.
    hash_rng: Box<dyn HashIdSource>,
    hash_seed: Arc<aiperf_core::rng::HashIdSeedPlan>,
    blocks: HashMap<i64, Arc<CorpusHashBlock>>,
    word_starts: Option<Arc<HashSet<u32>>>,
    text_encoder: Option<Box<dyn TextEncoder + 'a>>,
}

impl<'a> CorpusPromptGenerator<'a> {
    fn from_corpus_tokens(
        corpus_tokens: Arc<[u32]>,
        tokenizer: &'a dyn TextTokenizer,
        root: RngRoot,
        corpus_namespace: &'static str,
    ) -> Result<Self> {
        let mut rng: ConfiguredRandomGenerator = root.derive_generator(corpus_namespace);
        let hash_rng = rng.hash_id_source();
        Ok(Self {
            corpus_tokens,
            block_separator: tokenizer.block_separation_token_id()?,
            tokenizer,
            rng,
            hash_seed: Arc::new(hash_rng.seed_plan()),
            hash_rng,
            blocks: HashMap::new(),
            word_starts: tokenizer.word_start_token_ids(),
            text_encoder: tokenizer.create_encoder(),
        })
    }
}

impl PromptGenerator for CorpusPromptGenerator<'_> {
    fn set_trace_scope(&mut self, trace_id: &str) {
        self.hash_rng.set_trace_id(trace_id);
        self.hash_seed = Arc::new(self.hash_rng.seed_plan());
        self.blocks.clear();
    }

    fn plan_text_generation(
        &mut self,
        num_tokens: usize,
        hash_ids: &[i64],
        block_size: usize,
    ) -> Result<Option<PendingTextPrompt>> {
        // An empty hash-id list takes `generate`'s RNG-coupled
        // decode-to-length correction, which cannot be deferred.
        if hash_ids.is_empty() {
            return Ok(None);
        }
        Ok(Some(PendingTextPrompt {
            tokens: self.plan_hashed_tokens(num_tokens, hash_ids, block_size)?,
            lossy: true,
        }))
    }

    fn generate_token_ids(
        &mut self,
        num_tokens: usize,
        hash_ids: &[i64],
        block_size: usize,
    ) -> Result<Vec<u32>> {
        let mut tokens = self.build_token_ids(num_tokens, hash_ids, block_size)?;
        if let Some(eos) = self.tokenizer.eos_token_id()
            && let Some(first) = tokens.iter().position(|token| *token == eos)
        {
            // Encoded ids are known to the tokenizer; arithmetic within the
            // vocabulary bound can manufacture unassigned ids in sparse BPEs.
            let replacement = match self
                .corpus_tokens
                .iter()
                .copied()
                .find(|token| *token != eos)
            {
                Some(token) => Some(token),
                // An EOS-only corpus still needs an ordinary replacement.
                None => self
                    .tokenizer
                    .encode(" ")?
                    .into_iter()
                    .find(|token| *token != eos),
            }
            .ok_or_else(|| {
                DatasetError::Tokenizer(format!(
                    "tokenizer {:?} has no valid non-EOS token for synthetic raw input",
                    self.tokenizer.name()
                ))
            })?;
            // Scrub from the first EOS onward: the leading run was just scanned
            // and holds no other EOS, so the common no-EOS case stays one pass.
            tokens[first] = replacement;
            for token in &mut tokens[first + 1..] {
                if *token == eos {
                    *token = replacement;
                }
            }
        }
        Ok(tokens)
    }

    fn generate_prefix_token_ids(&mut self, num_tokens: usize) -> Result<Vec<u32>> {
        self.generate_token_ids(num_tokens, &[], 1)
    }

    fn generate(
        &mut self,
        num_tokens: usize,
        hash_ids: &[i64],
        block_size: usize,
    ) -> Result<GeneratedPrompt> {
        if hash_ids.is_empty() {
            // Plain corpus prompts take the reference `_decode_to_exact_len`
            // round-trip correction; hash-addressed blocks are decoded raw,
            // matching the reference `_generate_cached_prompt`.
            return self.generate_plain(num_tokens);
        }
        let tokens = self.build_token_ids(num_tokens, hash_ids, block_size)?;
        Ok(GeneratedPrompt {
            text: self.tokenizer.decode_lossy(&tokens)?,
            tokens,
        })
    }

    fn generate_with_prefix(
        &mut self,
        num_tokens: usize,
        prefix_tokens: &[u32],
    ) -> Result<GeneratedPrompt> {
        // The reference rejects an empty prompt with no prefix before
        // sampling (ValueError in generate_prompt), then draws the body
        // unconditionally — including a zero-length body, which still
        // consumes one corpus draw.
        if num_tokens == 0 && prefix_tokens.is_empty() {
            return Err(DatasetError::Validation(
                "synthetic prompt and prefix cannot both be empty".into(),
            ));
        }
        let mut tokens = Vec::with_capacity(prefix_tokens.len().saturating_add(num_tokens));
        tokens.extend_from_slice(prefix_tokens);
        self.sample_tokens_into(num_tokens, &mut tokens)?;
        // The reference `generate_prompt` corrects the combined prefix + body
        // sequence once, to `len(prefix) + num_tokens` tokens.
        let target = tokens.len();
        self.decode_to_exact_len(tokens, target)
    }

    fn generate_token_ids_with_prefix(
        &mut self,
        num_tokens: usize,
        prefix_tokens: &[u32],
    ) -> Result<Vec<u32>> {
        // Same oracle-stream parity as `generate_with_prefix`: reject the
        // empty prompt with no prefix before sampling, and consume exactly
        // one corpus draw for a zero-length body — the raw-token-ids paths
        // share this generator's stream with the text path.
        if num_tokens == 0 && prefix_tokens.is_empty() {
            return Err(DatasetError::Validation(
                "synthetic prompt and prefix cannot both be empty".into(),
            ));
        }
        let mut tokens = Vec::with_capacity(prefix_tokens.len().saturating_add(num_tokens));
        tokens.extend_from_slice(prefix_tokens);
        if num_tokens > 0 {
            tokens.extend(self.generate_token_ids(num_tokens, &[], 1)?);
        } else {
            let _ = self.sample_tokens(0)?;
        }
        Ok(tokens)
    }
}

impl CorpusPromptGenerator<'_> {
    fn build_token_ids(
        &mut self,
        num_tokens: usize,
        hash_ids: &[i64],
        block_size: usize,
    ) -> Result<Vec<u32>> {
        if num_tokens == 0 {
            return Err(DatasetError::Validation(
                "synthetic prompt length must be greater than zero".into(),
            ));
        }
        let tokens = if hash_ids.is_empty() {
            self.sample_tokens(num_tokens)?
        } else {
            self.plan_hashed_tokens(num_tokens, hash_ids, block_size)?
                .materialize()?
        };
        debug_assert_eq!(tokens.len(), num_tokens);
        Ok(tokens)
    }

    /// Register identities in draw order and consume only uncached tail draws.
    /// Expensive hash reseeding and token-window copies await the byte stage.
    fn plan_hashed_tokens(
        &mut self,
        num_tokens: usize,
        hash_ids: &[i64],
        block_size: usize,
    ) -> Result<PendingPromptTokens> {
        if num_tokens == 0 {
            return Err(DatasetError::Validation(
                "synthetic prompt length must be greater than zero".into(),
            ));
        }
        if block_size == 0 {
            return Err(DatasetError::Validation(
                "hash-id block_size must be greater than zero".into(),
            ));
        }
        reject_separator_only_blocks(block_size, self.block_separator)?;
        let prefix = hash_ids
            .len()
            .saturating_sub(1)
            .checked_mul(block_size)
            .ok_or_else(|| DatasetError::Validation("hash block length overflow".into()))?;
        let total_hashed = hash_ids
            .len()
            .checked_mul(block_size)
            .ok_or_else(|| DatasetError::Validation("hash block length overflow".into()))?;
        // When the hashed prefix undershoots num_tokens the oracle pads the
        // un-hashed tail with sampled (uncached) tokens
        // (`final_prompt.extend(self._sample_tokens(tail))`, one shared
        // corpus-stream draw after the blocks) instead of rejecting; only
        // a partial final block outside (0, block_size] is incompatible.
        let (final_size, tail) = if num_tokens > total_hashed {
            (block_size, num_tokens - total_hashed)
        } else {
            let final_size = num_tokens
                    .checked_sub(prefix)
                    .filter(|size| *size > 0 && *size <= block_size)
                    .ok_or_else(|| {
                        DatasetError::Validation(format!(
                            "input length {num_tokens}, {} hash ids, and block size {block_size} are incompatible; \
                             the final hash block size {} must be greater than 0 and less than or equal to {block_size}",
                            hash_ids.len(),
                            num_tokens as i128 - prefix as i128
                        ))
                    })?;
            (final_size, 0)
        };
        let mut blocks = Vec::with_capacity(hash_ids.len());
        let mut new_blocks = Vec::new();
        for (index, hash_id) in hash_ids.iter().enumerate() {
            let size = if index + 1 == hash_ids.len() {
                final_size
            } else {
                block_size
            };
            let block = self.blocks.entry(*hash_id).or_insert_with(|| {
                new_blocks.push(index);
                Arc::new(CorpusHashBlock {
                    hash_id: *hash_id,
                    len: size,
                    word_starts: self.word_starts.clone(),
                    start: OnceLock::new(),
                })
            });
            if block.len != size {
                return Err(DatasetError::Validation(format!(
                    "hash id {hash_id} was first materialized with {} tokens but is now requested with {size}",
                    block.len
                )));
            }
            blocks.push(Arc::clone(block));
        }
        let tail = if tail > 0 {
            let drawn = self
                .rng
                .randrange_u64(0, self.corpus_tokens.len() as u64)
                .map_err(|error| DatasetError::Validation(error.to_string()))?
                as usize;
            let start = adjust_word_start(&self.corpus_tokens, drawn, self.word_starts.as_deref());
            Some((start, tail))
        } else {
            None
        };
        Ok(PendingPromptTokens::Corpus {
            corpus: Arc::clone(&self.corpus_tokens),
            seed: Arc::clone(&self.hash_seed),
            separator: self.block_separator,
            blocks,
            new_blocks,
            tail,
            len: num_tokens,
        })
    }

    fn sample_tokens(&mut self, count: usize) -> Result<Vec<u32>> {
        let mut tokens = Vec::with_capacity(count);
        self.sample_tokens_into(count, &mut tokens)?;
        Ok(tokens)
    }

    fn sample_tokens_into(&mut self, count: usize, tokens: &mut Vec<u32>) -> Result<()> {
        // The reference draws `randrange` unconditionally — even for a
        // zero-length body (sample_tokens_from_corpus) — so
        // this draw must not be skipped, or the shared stream diverges.
        let start =
            self.rng
                .randrange_u64(0, self.corpus_tokens.len() as u64)
                .map_err(|error| DatasetError::Validation(error.to_string()))? as usize;
        append_corpus_window(&self.corpus_tokens, start, count, tokens);
        Ok(())
    }

    /// Generate an exact-length plain (no hash ids) text prompt.
    ///
    /// The sampled window is decoded straight out of the shared corpus when it
    /// does not wrap, so the common case allocates only the decoded text and
    /// the re-encoded ids instead of also materializing a throwaway copy of the
    /// window. A wrapping window falls back to the copy. Both paths consume the
    /// same single `randrange` draw and decode the same ids, so the generated
    /// sequence is unchanged.
    fn generate_plain(&mut self, num_tokens: usize) -> Result<GeneratedPrompt> {
        if num_tokens == 0 {
            return Err(DatasetError::Validation(
                "synthetic prompt length must be greater than zero".into(),
            ));
        }
        let corpus = Arc::clone(&self.corpus_tokens);
        let start =
            self.rng
                .randrange_u64(0, corpus.len() as u64)
                .map_err(|error| DatasetError::Validation(error.to_string()))? as usize;
        if num_tokens <= corpus.len() - start {
            return self.decode_to_exact_len_from(&corpus[start..start + num_tokens], num_tokens);
        }
        let mut tokens = Vec::with_capacity(num_tokens);
        append_corpus_window(&corpus, start, num_tokens, &mut tokens);
        self.decode_to_exact_len(tokens, num_tokens)
    }

    /// Decode `candidate` to text whose re-encoded length is exactly `target`,
    /// mirroring the reference `_decode_to_exact_len` (vLLM
    /// `gen_prompt_decode_to_target_len`): each iteration decodes, re-encodes,
    /// and trims or extends the re-encoded sequence, with top-up windows drawn
    /// from the same corpus sampling stream (an extra `randrange` per top-up)
    /// so the draw sequence matches the reference exactly.
    fn decode_to_exact_len(
        &mut self,
        candidate: Vec<u32>,
        target: usize,
    ) -> Result<GeneratedPrompt> {
        self.decode_to_exact_len_from(&candidate, target)
    }

    /// [`decode_to_exact_len`](Self::decode_to_exact_len) over a borrowed
    /// candidate, so a caller that already holds the ids in place (a contiguous
    /// corpus window) need not copy them into a throwaway vector first. The
    /// decode/re-encode/top-up sequence and its draw count are identical.
    fn decode_to_exact_len_from(
        &mut self,
        candidate: &[u32],
        target: usize,
    ) -> Result<GeneratedPrompt> {
        // `None` keeps the caller's borrow for the first attempt; later attempts
        // read the previous attempt's re-encoded ids.
        let mut owned: Option<Vec<u32>> = None;
        for _ in 0..CORPUS_TEXT_REPAIR_ATTEMPTS {
            // Python `tiktoken` decodes with `errors="replace"`, so corpus
            // windows that split a multi-byte character lossy-decode here
            // rather than erroring.
            let current = owned.as_deref().unwrap_or(candidate);
            let text = self.tokenizer.decode_lossy(current)?;
            let mut encoded = self.encode_corpus_text(&text)?;
            if encoded.len() == target {
                return Ok(GeneratedPrompt {
                    text,
                    tokens: encoded,
                });
            }
            if encoded.len() > target {
                encoded.truncate(target);
            } else {
                let missing = target - encoded.len();
                self.sample_tokens_into(missing, &mut encoded)?;
            }
            owned = Some(encoded);
        }
        // Retry exhaustion accepts the last adjusted sequence, as the reference
        // does; re-encode so the returned ids stay consistent with the text.
        let current = owned.as_deref().unwrap_or(candidate);
        let text = self.tokenizer.decode_lossy(current)?;
        let tokens = self.encode_corpus_text(&text)?;
        Ok(GeneratedPrompt { text, tokens })
    }

    fn encode_corpus_text(&mut self, text: &str) -> Result<Vec<u32>> {
        match &mut self.text_encoder {
            Some(encoder) => encoder.encode(text).map_err(Into::into),
            None => self.tokenizer.encode(text).map_err(Into::into),
        }
    }
}

/// Copy a wrapping corpus window as contiguous slices, avoiding per-token
/// division and allowing callers to append directly into their final buffer.
fn append_corpus_window(corpus: &[u32], start: usize, mut count: usize, tokens: &mut Vec<u32>) {
    debug_assert!(!corpus.is_empty() && start < corpus.len());
    tokens.reserve(count);
    let mut offset = start;
    while count > 0 {
        let take = count.min(corpus.len() - offset);
        tokens.extend_from_slice(&corpus[offset..offset + take]);
        count -= take;
        offset = 0;
    }
}

const RANDOM_TEXT_REPAIR_ATTEMPTS: usize = 10;

/// Retry budget for the corpus prompt length correction, matching the
/// reference `_decode_to_exact_len` `_max_retries`.
const CORPUS_TEXT_REPAIR_ATTEMPTS: usize = 10;

#[derive(Clone, Copy)]
enum RandomGenerationMode {
    Raw,
    Text,
}

struct RandomPromptGenerator<'a> {
    tokenizer: &'a dyn TextTokenizer,
    block_separator: Option<u32>,
    rng: ConfiguredRandomGenerator,
    raw_blocks: HashMap<i64, Vec<u32>>,
    text_blocks: HashMap<i64, Vec<u32>>,
    allowed_token_ids: Option<Arc<[u32]>>,
    topup_token_ids: Option<Arc<[u32]>>,
    vocab_size: Option<u32>,
    eos_token_id: Option<u32>,
    replacement_token: u32,
    offsets: Option<Arc<[usize]>>,
    offset_index: usize,
    request_index: usize,
    has_warned_offsets_exhausted: bool,
    reference_stream: Option<ReferenceRandomStream>,
}

impl<'a> RandomPromptGenerator<'a> {
    fn new(
        tokenizer: &'a dyn TextTokenizer,
        root: RngRoot,
        style: RandomCorpusStyle,
        reference: Option<ReferenceRandomPromptConfig>,
    ) -> Result<Self> {
        debug_assert!(
            reference
                .as_ref()
                .is_none_or(|config| config.style == style)
        );
        let allowed_token_ids = match style {
            RandomCorpusStyle::Vllm => tokenizer.allowed_random_token_ids(),
            // The oracle indexes SGLANG-style draws into its `all_token_ids`
            // (decodable ids, specials included): for sparse tiktoken id spaces
            // the hook excludes undecodable gap ids, and for dense vocabularies
            // it returns `None`, keeping the exact `0..vocab_size` fallback.
            RandomCorpusStyle::Sglang => tokenizer.all_decodable_token_ids(),
        };
        if allowed_token_ids
            .as_ref()
            .is_some_and(|tokens| tokens.is_empty())
        {
            return Err(TokenizerError::Encode(format!(
                "tokenizer {:?} exposes no allowed token ids for synthetic random prompts",
                tokenizer.name()
            ))
            .into());
        }
        let vocab_size = tokenizer.vocab_size().filter(|size| *size > 0);
        if allowed_token_ids.is_none() && vocab_size.is_none() {
            return Err(TokenizerError::Encode(format!(
                "tokenizer {:?} does not expose a usable vocabulary for synthetic random prompts",
                tokenizer.name()
            ))
            .into());
        }
        let eos_token_id = (style == RandomCorpusStyle::Vllm)
            .then(|| tokenizer.eos_token_id())
            .flatten()
            .filter(|eos| vocab_size.is_none_or(|size| *eos < size));
        let replacement_token = allowed_token_ids
            .as_deref()
            .into_iter()
            .flatten()
            .copied()
            .chain(vocab_size.iter().copied().flat_map(|size| 0..size))
            .find(|token| Some(*token) != eos_token_id)
            .ok_or_else(|| {
                DatasetError::Tokenizer(format!(
                    "tokenizer {:?} has no valid non-EOS token for synthetic random input",
                    tokenizer.name()
                ))
            })?;
        let reference_stream = reference
            .as_ref()
            .and_then(|config| config.seeded_plan.as_ref())
            .map(SeededRandomRangePlan::continuation)
            .transpose()?;
        Ok(Self {
            tokenizer,
            block_separator: tokenizer.block_separation_token_id()?,
            rng: root.derive_generator(DATASET_PROMPT_CORPUS),
            raw_blocks: HashMap::new(),
            text_blocks: HashMap::new(),
            // The repair top-up pool is the oracle's `_topup_tokens`, which is
            // always `all_token_ids` regardless of style: the
            // decodable ids, specials included. `None` keeps the exact dense
            // `0..vocab_size` fallback, which for HF tokenizers is
            // bit-for-bit `all_token_ids = range(vocab_size)`.
            topup_token_ids: tokenizer.all_decodable_token_ids(),
            allowed_token_ids,
            vocab_size,
            eos_token_id,
            replacement_token,
            offsets: reference.map(|config| config.offsets),
            offset_index: 0,
            request_index: 0,
            has_warned_offsets_exhausted: false,
            reference_stream,
        })
    }

    fn build_token_ids(
        &mut self,
        num_tokens: usize,
        hash_ids: &[i64],
        block_size: usize,
        mode: RandomGenerationMode,
    ) -> Result<Vec<u32>> {
        if num_tokens == 0 {
            return Err(DatasetError::Validation(
                "synthetic prompt length must be greater than zero".into(),
            ));
        }
        let tokens = if hash_ids.is_empty() {
            self.materialize_tokens(num_tokens, false, mode)?
        } else {
            if block_size == 0 {
                return Err(DatasetError::Validation(
                    "hash-id block_size must be greater than zero".into(),
                ));
            }
            reject_separator_only_blocks(block_size, self.block_separator)?;
            let prefix = hash_ids
                .len()
                .saturating_sub(1)
                .checked_mul(block_size)
                .ok_or_else(|| DatasetError::Validation("hash block length overflow".into()))?;
            let total_hashed = hash_ids
                .len()
                .checked_mul(block_size)
                .ok_or_else(|| DatasetError::Validation("hash block length overflow".into()))?;
            // A hashed prefix that undershoots num_tokens pads the un-hashed tail with
            // sampled (uncached) tokens instead of rejecting; only a partial
            // final block outside (0, block_size] is incompatible.
            let (final_size, tail) = if num_tokens > total_hashed {
                (block_size, num_tokens - total_hashed)
            } else {
                let final_size = num_tokens
                    .checked_sub(prefix)
                    .filter(|size| *size > 0 && *size <= block_size)
                    .ok_or_else(|| {
                        DatasetError::Validation(format!(
                            "input length {num_tokens}, {} hash ids, and block size {block_size} are incompatible; \
                             the final hash block size {} must be greater than 0 and less than or equal to {block_size}",
                            hash_ids.len(),
                            num_tokens as i128 - prefix as i128
                        ))
                    })?;
                (final_size, 0)
            };
            let mut tokens = Vec::with_capacity(num_tokens);
            for (index, hash_id) in hash_ids.iter().enumerate() {
                let size = if index + 1 == hash_ids.len() {
                    final_size
                } else {
                    block_size
                };
                if !self.has_block(mode, *hash_id) {
                    let block = self.materialize_tokens(size, true, mode)?;
                    self.insert_block(mode, *hash_id, block);
                }
                let block = self.get_block(mode, *hash_id).ok_or_else(|| {
                    DatasetError::Validation(format!(
                        "hash id {hash_id} has no materialized token block"
                    ))
                })?;
                if block.len() != size {
                    return Err(DatasetError::Validation(format!(
                        "hash id {hash_id} was first materialized with {} tokens but is now requested with {size}",
                        block.len()
                    )));
                }
                tokens.extend_from_slice(block);
            }
            if tail > 0 {
                tokens.extend(self.materialize_tokens(tail, false, mode)?);
            }
            tokens
        };
        debug_assert_eq!(tokens.len(), num_tokens);
        Ok(tokens)
    }

    fn materialize_tokens(
        &mut self,
        count: usize,
        include_separator: bool,
        mode: RandomGenerationMode,
    ) -> Result<Vec<u32>> {
        match mode {
            RandomGenerationMode::Raw => self.sample_raw_candidate(count, include_separator),
            RandomGenerationMode::Text => self.sample_text_exact_tokens(count, include_separator),
        }
    }

    fn sample_raw_candidate(&mut self, count: usize, include_separator: bool) -> Result<Vec<u32>> {
        let mut tokens = Vec::with_capacity(count);
        if include_separator
            && count > 0
            && let Some(separator) = self.block_separator
        {
            tokens.push(self.valid_token(separator));
        }
        let remaining = count.saturating_sub(tokens.len());
        tokens.extend(self.sample_raw_tokens(remaining)?);
        Ok(tokens)
    }

    fn sample_text_exact_tokens(
        &mut self,
        count: usize,
        include_separator: bool,
    ) -> Result<Vec<u32>> {
        let candidate = self.sample_raw_candidate(count, include_separator)?;
        self.repair_exact_text_tokens(candidate, count)
    }

    fn repair_exact_text_tokens(
        &mut self,
        candidate: Vec<u32>,
        target_len: usize,
    ) -> Result<Vec<u32>> {
        Ok(self.repair_exact_text(candidate, target_len)?.tokens)
    }

    /// Decode/re-encode `candidate` until the re-encoding is exactly
    /// `target_len` tokens, as the oracle's `_decode_to_exact_len` (vLLM
    /// `gen_prompt_decode_to_target_len`) does, and return the decoded text
    /// that passed the length check with its encoding. The text is not
    /// `decode(encode(text))`: a normalizing tokenizer (Qwen's NFC) would
    /// change its bytes while keeping the count, and the oracle sends the
    /// checked text. Only when the EOS guard rewrote the passing encoding is
    /// the text re-decoded, so text and ids stay consistent.
    fn repair_exact_text(
        &mut self,
        mut candidate: Vec<u32>,
        target_len: usize,
    ) -> Result<GeneratedPrompt> {
        if target_len == 0 {
            return Ok(GeneratedPrompt {
                text: String::new(),
                tokens: Vec::new(),
            });
        }
        self.replace_eos_in_place(&mut candidate);
        for _ in 0..RANDOM_TEXT_REPAIR_ATTEMPTS {
            let text = self.tokenizer.decode_lossy(&candidate)?;
            let mut encoded = self.tokenizer.encode(&text)?;
            let eos_rewrites = self.replace_eos_in_place(&mut encoded);
            if encoded.len() == target_len {
                let text = if eos_rewrites {
                    self.tokenizer.decode(&encoded)?
                } else {
                    text
                };
                return Ok(GeneratedPrompt {
                    text,
                    tokens: encoded,
                });
            }
            candidate = encoded;
            if candidate.len() > target_len {
                candidate.truncate(target_len);
            } else {
                let missing = target_len - candidate.len();
                candidate.extend(self.sample_topup_tokens(missing)?);
            }
        }
        Err(DatasetError::Validation(format!(
            "tokenizer {:?} could not repair synthetic random prompt to exact length {target_len}",
            self.tokenizer.name()
        )))
    }

    fn sample_raw_tokens(&mut self, count: usize) -> Result<Vec<u32>> {
        let pool_len = self.allowed_token_ids.as_ref().map_or_else(
            || usize::try_from(self.vocab_size.unwrap_or(0)).unwrap_or(0),
            |tokens| tokens.len(),
        );
        if pool_len == 0 {
            return Err(DatasetError::Validation(
                "random prompt token pool cannot be empty".into(),
            ));
        }
        let cached_offset = self
            .offsets
            .as_ref()
            .and_then(|offsets| offsets.get(self.offset_index))
            .copied();
        if self.offsets.is_some() && cached_offset.is_none() && !self.has_warned_offsets_exhausted {
            self.has_warned_offsets_exhausted = true;
            tracing::warn!(
                cached_offsets = self.offsets.as_ref().map_or(0, |offsets| offsets.len()),
                "preseeded random prompt offsets exhausted; subsequent prompts no longer match the reference stream"
            );
        }
        let offset = match cached_offset {
            Some(offset) => offset,
            // Without a cache, or past its end, the oracle live-draws one offset
            // on the corpus stream's numpy side over the allowed-token count —
            // `int(self._corpus_rng.integers(0, n))` — not the MT side, and
            // not the reference preseed stream.
            None => self.rng.integers(0, pool_len as i64) as usize,
        };
        self.offset_index = self.offset_index.saturating_add(1);
        let request_index = self.request_index;
        self.request_index = self.request_index.saturating_add(1);
        Ok((0..count)
            .map(|index| {
                let pool_index = ((offset as u128 + request_index as u128 + index as u128)
                    % pool_len as u128) as usize;
                self.valid_token(
                    self.allowed_token_ids
                        .as_ref()
                        .map_or(pool_index as u32, |tokens| tokens[pool_index]),
                )
            })
            .collect())
    }

    fn sample_independent_tokens(&mut self, count: usize) -> Result<Vec<u32>> {
        let mut tokens = Vec::with_capacity(count);
        for _ in 0..count {
            let sampled = if let Some(allowed) = &self.allowed_token_ids {
                let index = self
                    .rng
                    .randrange_u64(0, allowed.len() as u64)
                    .map_err(|error| DatasetError::Validation(error.to_string()))?
                    as usize;
                allowed[index]
            } else {
                let vocab_size = self.vocab_size.ok_or_else(|| {
                    DatasetError::Validation(
                        "independent token sampling requires a vocabulary size".into(),
                    )
                })?;
                self.rng
                    .randrange_u64(0, u64::from(vocab_size))
                    .map_err(|error| DatasetError::Validation(error.to_string()))?
                    as u32
            };
            tokens.push(self.valid_token(sampled));
        }
        Ok(tokens)
    }

    /// Top-up draws for length repair, matching the oracle's
    /// `_sample_topup_tokens`: draws are indices into the
    /// top-up pool and the emitted token is the pooled id, so a sparse
    /// vocabulary can never yield an undecodable gap id. The pool is
    /// `all_token_ids` (decodable ids, specials included) for BOTH styles —
    /// vLLM's `gen_prompt_decode_to_target_len` tops up from the full
    /// `[0, vocab_size)` range without special-token filtering. For dense
    /// vocabularies the pool is `None` and the pooled indexing degenerates to
    /// a raw draw over `0..vocab_size`, bit-for-bit the oracle's
    /// `all_token_ids = range(vocab_size)`. With a seeded plan the draws come
    /// from the reference stream (the shared preseed generator); they never
    /// consume the preseed offset cache or advance the request ordinal.
    fn sample_topup_tokens(&mut self, count: usize) -> Result<Vec<u32>> {
        let pool_len = self.topup_token_ids.as_ref().map_or_else(
            || usize::try_from(self.vocab_size.unwrap_or(0)).unwrap_or(0),
            |tokens| tokens.len(),
        );
        if pool_len == 0 {
            return Err(DatasetError::Validation(
                "random prompt token pool cannot be empty".into(),
            ));
        }
        let indices = if let Some(stream) = &mut self.reference_stream {
            stream.draw_indices(pool_len, count)?
        } else {
            // Without a seeded plan the oracle tops up on the corpus stream's
            // numpy side — `generator.integers(0, len(pool), size=count)` with
            // `generator = self._corpus_rng` — the same side the live window
            // offsets draw from (`sample_raw_tokens`), so the next request's
            // offset continues after these draws. The MT side
            // (`randrange`) would leave the numpy stream `count` draws behind.
            let pool_len = i64::try_from(pool_len).map_err(|_| {
                DatasetError::Validation("random prompt top-up pool is too large".into())
            })?;
            self.rng
                .integers_batch(0, pool_len, count)
                .into_iter()
                .map(|index| {
                    usize::try_from(index).map_err(|_| {
                        DatasetError::Validation(format!(
                            "random prompt top-up index {index} is outside the pool"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?
        };
        Ok(indices
            .into_iter()
            .map(|index| {
                self.topup_token_ids
                    .as_ref()
                    .map_or(index as u32, |tokens| tokens[index])
            })
            .collect())
    }

    fn sample_prefix_tokens(&mut self, count: usize) -> Result<Vec<u32>> {
        let Some(stream) = &mut self.reference_stream else {
            return self.sample_independent_tokens(count);
        };
        let pool_len = self.allowed_token_ids.as_ref().map_or_else(
            || usize::try_from(self.vocab_size.unwrap_or(0)).unwrap_or(0),
            |tokens| tokens.len(),
        );
        Ok(stream
            .draw_indices(pool_len, count)?
            .into_iter()
            .map(|index| {
                self.allowed_token_ids
                    .as_ref()
                    .map_or(index as u32, |tokens| tokens[index])
            })
            .collect())
    }

    /// Rewrite every EOS id to the replacement token; `true` when any changed.
    fn replace_eos_in_place(&self, tokens: &mut [u32]) -> bool {
        let mut rewrote = false;
        if let Some(eos) = self.eos_token_id {
            for token in tokens {
                if *token == eos {
                    *token = self.replacement_token;
                    rewrote = true;
                }
            }
        }
        rewrote
    }

    fn valid_token(&self, token: u32) -> u32 {
        if Some(token) == self.eos_token_id {
            self.replacement_token
        } else {
            token
        }
    }

    fn has_block(&self, mode: RandomGenerationMode, hash_id: i64) -> bool {
        match mode {
            RandomGenerationMode::Raw => self.raw_blocks.contains_key(&hash_id),
            RandomGenerationMode::Text => self.text_blocks.contains_key(&hash_id),
        }
    }

    fn insert_block(&mut self, mode: RandomGenerationMode, hash_id: i64, block: Vec<u32>) {
        match mode {
            RandomGenerationMode::Raw => {
                self.raw_blocks.insert(hash_id, block);
            }
            RandomGenerationMode::Text => {
                self.text_blocks.insert(hash_id, block);
            }
        }
    }

    fn get_block(&self, mode: RandomGenerationMode, hash_id: i64) -> Option<&[u32]> {
        match mode {
            RandomGenerationMode::Raw => self.raw_blocks.get(&hash_id).map(Vec::as_slice),
            RandomGenerationMode::Text => self.text_blocks.get(&hash_id).map(Vec::as_slice),
        }
    }
}

impl PromptGenerator for RandomPromptGenerator<'_> {
    fn set_trace_scope(&mut self, _trace_id: &str) {
        self.raw_blocks.clear();
        self.text_blocks.clear();
    }

    fn plan_text_generation(
        &mut self,
        num_tokens: usize,
        hash_ids: &[i64],
        block_size: usize,
    ) -> Result<Option<PendingTextPrompt>> {
        if hash_ids.is_empty() {
            return Ok(None);
        }
        Ok(Some(PendingTextPrompt {
            tokens: PendingPromptTokens::Ready(self.build_token_ids(
                num_tokens,
                hash_ids,
                block_size,
                RandomGenerationMode::Text,
            )?),
            lossy: false,
        }))
    }

    fn generate_token_ids(
        &mut self,
        num_tokens: usize,
        hash_ids: &[i64],
        block_size: usize,
    ) -> Result<Vec<u32>> {
        self.build_token_ids(num_tokens, hash_ids, block_size, RandomGenerationMode::Raw)
    }

    fn generate(
        &mut self,
        num_tokens: usize,
        hash_ids: &[i64],
        block_size: usize,
    ) -> Result<GeneratedPrompt> {
        if hash_ids.is_empty() {
            // Same draws as `build_token_ids` with no hash ids, but the text
            // sent is the one the length check accepted (oracle
            // `generate_prompt`), not a decode of its re-encoding.
            if num_tokens == 0 {
                return Err(DatasetError::Validation(
                    "synthetic prompt length must be greater than zero".into(),
                ));
            }
            let candidate = self.sample_raw_candidate(num_tokens, false)?;
            return self.repair_exact_text(candidate, num_tokens);
        }
        let tokens =
            self.build_token_ids(num_tokens, hash_ids, block_size, RandomGenerationMode::Text)?;
        Ok(GeneratedPrompt {
            text: self.tokenizer.decode(&tokens)?,
            tokens,
        })
    }

    fn generate_prefix(&mut self, num_tokens: usize) -> Result<GeneratedPrompt> {
        if num_tokens == 0 {
            return Err(DatasetError::Validation(
                "synthetic prefix length must be greater than zero".into(),
            ));
        }
        let candidate = self.sample_prefix_tokens(num_tokens)?;
        let tokens = self.repair_exact_text_tokens(candidate, num_tokens)?;
        Ok(GeneratedPrompt {
            text: self.tokenizer.decode(&tokens)?,
            tokens,
        })
    }

    fn generate_prefix_token_ids(&mut self, num_tokens: usize) -> Result<Vec<u32>> {
        if num_tokens == 0 {
            return Err(DatasetError::Validation(
                "synthetic prefix length must be greater than zero".into(),
            ));
        }
        self.sample_prefix_tokens(num_tokens)
    }

    fn generate_with_prefix(
        &mut self,
        num_tokens: usize,
        prefix_tokens: &[u32],
    ) -> Result<GeneratedPrompt> {
        if prefix_tokens.is_empty() {
            return self.generate(num_tokens, &[], 1);
        }
        let mut candidate = prefix_tokens.to_vec();
        candidate.extend(self.sample_raw_tokens(num_tokens)?);
        let target = prefix_tokens
            .len()
            .checked_add(num_tokens)
            .ok_or_else(|| DatasetError::Validation("synthetic prompt length overflow".into()))?;
        self.repair_exact_text(candidate, target)
    }

    fn generate_token_ids_with_prefix(
        &mut self,
        num_tokens: usize,
        prefix_tokens: &[u32],
    ) -> Result<Vec<u32>> {
        // Same stream parity as `generate_with_prefix` and the
        // CorpusPromptGenerator arm: reject the empty prompt with no prefix
        // before sampling, and consume exactly one body draw for a zero-length
        // body. The oracle's `generate_prompt` samples unconditionally, and its
        // RANDOM-corpus branch advances the offset index and request ordinal
        // even when the body is empty. The raw-token-ids path shares this
        // generator's stream with the text path, which already draws through
        // `sample_raw_tokens`.
        if num_tokens == 0 && prefix_tokens.is_empty() {
            return Err(DatasetError::Validation(
                "synthetic prompt and prefix cannot both be empty".into(),
            ));
        }
        let mut tokens = Vec::with_capacity(prefix_tokens.len().saturating_add(num_tokens));
        tokens.extend_from_slice(prefix_tokens);
        if num_tokens > 0 {
            tokens.extend(self.generate_token_ids(num_tokens, &[], 1)?);
        } else {
            let _ = self.sample_raw_tokens(0)?;
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use aiperf_core::rng::RngRoot;

    use super::*;
    use aiperf_core::tokenizers::TiktokenTokenizer;

    /// Counts `encode` calls so tests can prove corpus tokenization happens in
    /// [`CorpusPromptGeneratorFactory::prepare`] rather than every `create`.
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

        fn encode_count(&self) -> usize {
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

        fn bos_token_id(&self) -> Option<u32> {
            self.inner.bos_token_id()
        }

        fn eos_token_id(&self) -> Option<u32> {
            self.inner.eos_token_id()
        }

        fn vocab_size(&self) -> Option<u32> {
            self.inner.vocab_size()
        }

        fn name(&self) -> &str {
            "counting"
        }
    }

    struct AllowedOnlyTokenizer;

    impl TextTokenizer for AllowedOnlyTokenizer {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            if text.chars().all(|c| c == 'a') {
                Ok(vec![1; text.chars().count()])
            } else {
                Err(TokenizerError::Encode(format!(
                    "unexpected text for allowed-only tokenizer: {text:?}"
                )))
            }
        }

        fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
            if token_ids.iter().all(|id| *id == 1) {
                Ok("a".repeat(token_ids.len()))
            } else {
                Err(TokenizerError::Decode(format!(
                    "disallowed token ids in decode: {token_ids:?}"
                )))
            }
        }

        fn decode_lossy(&self, token_ids: &[u32]) -> TokenizerResult<String> {
            self.decode(token_ids)
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            Some(9)
        }

        fn vocab_size(&self) -> Option<u32> {
            Some(10)
        }

        fn allowed_random_token_ids(&self) -> Option<Arc<[u32]>> {
            Some(Arc::from(vec![1_u32]))
        }

        fn name(&self) -> &str {
            "allowed-only"
        }
    }

    struct DenseIdentityTokenizer;

    impl TextTokenizer for DenseIdentityTokenizer {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            text.bytes()
                .map(|byte| {
                    byte.checked_sub(b'a')
                        .filter(|value| *value < 10)
                        .map(u32::from)
                        .ok_or_else(|| {
                            TokenizerError::Encode(format!("unexpected fixture byte {byte}"))
                        })
                })
                .collect()
        }

        fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
            token_ids
                .iter()
                .map(|token| {
                    u8::try_from(*token)
                        .ok()
                        .filter(|value| *value < 10)
                        .map(|value| char::from(b'a' + value))
                        .ok_or_else(|| {
                            TokenizerError::Decode(format!("unexpected fixture token {token}"))
                        })
                })
                .collect()
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            Some(9)
        }

        fn vocab_size(&self) -> Option<u32> {
            Some(10)
        }

        fn allowed_random_token_ids(&self) -> Option<Arc<[u32]>> {
            Some(Arc::from((0_u32..9).collect::<Vec<_>>()))
        }

        fn name(&self) -> &str {
            "dense-identity"
        }
    }

    fn scalar_golden_generator<'a>(
        tokenizer: &'a DenseIdentityTokenizer,
        word_starts: Option<HashSet<u32>>,
    ) -> CorpusPromptGenerator<'a> {
        let mut rng = ConfiguredRandomGenerator::Python(
            aiperf_core::rng::compat::python_random::PythonRandomGenerator::derive(
                42,
                DATASET_PROMPT_CORPUS,
            ),
        );
        let hash_rng = rng.hash_id_source();
        CorpusPromptGenerator {
            corpus_tokens: Arc::from((0..1000_u32).collect::<Vec<_>>()),
            block_separator: Some(9999),
            tokenizer,
            rng,
            hash_seed: Arc::new(hash_rng.seed_plan()),
            hash_rng,
            blocks: HashMap::new(),
            word_starts: word_starts.map(Arc::new),
            text_encoder: None,
        }
    }

    struct WordStartDenseIdentityTokenizer {
        inner: DenseIdentityTokenizer,
        word_starts: Option<Arc<HashSet<u32>>>,
    }

    impl WordStartDenseIdentityTokenizer {
        fn new(ids: &[u32]) -> Self {
            Self {
                inner: DenseIdentityTokenizer,
                word_starts: Some(Arc::new(ids.iter().copied().collect())),
            }
        }
    }

    impl TextTokenizer for WordStartDenseIdentityTokenizer {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            self.inner.encode(text)
        }

        fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
            self.inner.decode(token_ids)
        }

        fn bos_token_id(&self) -> Option<u32> {
            self.inner.bos_token_id()
        }

        fn eos_token_id(&self) -> Option<u32> {
            self.inner.eos_token_id()
        }

        fn vocab_size(&self) -> Option<u32> {
            self.inner.vocab_size()
        }

        fn allowed_random_token_ids(&self) -> Option<Arc<[u32]>> {
            self.inner.allowed_random_token_ids()
        }

        fn word_start_token_ids(&self) -> Option<Arc<HashSet<u32>>> {
            self.word_starts.clone()
        }

        fn name(&self) -> &str {
            "word-start-dense-identity"
        }
    }

    struct RepairCountingTokenizer<'a> {
        inner: &'a TiktokenTokenizer,
        decodes: AtomicUsize,
    }

    impl<'a> RepairCountingTokenizer<'a> {
        fn new(inner: &'a TiktokenTokenizer) -> Self {
            Self {
                inner,
                decodes: AtomicUsize::new(0),
            }
        }

        fn decode_count(&self) -> usize {
            self.decodes.load(Ordering::Relaxed)
        }
    }

    impl TextTokenizer for RepairCountingTokenizer<'_> {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            self.inner.encode(text)
        }
        fn decode(&self, ids: &[u32]) -> TokenizerResult<String> {
            self.inner.decode(ids)
        }
        fn decode_lossy(&self, ids: &[u32]) -> TokenizerResult<String> {
            self.decodes.fetch_add(1, Ordering::Relaxed);
            self.inner.decode_lossy(ids)
        }
        fn create_encoder(&self) -> Option<Box<dyn TextEncoder + '_>> {
            self.inner.create_encoder()
        }
        fn bos_token_id(&self) -> Option<u32> {
            self.inner.bos_token_id()
        }
        fn eos_token_id(&self) -> Option<u32> {
            self.inner.eos_token_id()
        }
        fn name(&self) -> &str {
            self.inner.name()
        }
    }

    #[test]
    fn corpus_encoder_short_sequence_preserves_repairs_and_rng() {
        assert_corpus_encoding_equivalence(2, 4);
    }

    /// Extended release proof; run explicitly after encoder or dependency changes.
    #[test]
    #[ignore = "extended six-encoding paired-generator sweep; run with --ignored"]
    fn corpus_piece_encoding_preserves_repairs_and_rng_streams() {
        assert_corpus_encoding_equivalence(12, 24);
    }

    fn assert_corpus_encoding_equivalence(seeds: u64, steps: usize) {
        use aiperf_core::tokenizers::TiktokenEncoding;
        for encoding in [
            TiktokenEncoding::O200kBase,
            TiktokenEncoding::O200kHarmony,
            TiktokenEncoding::Cl100kBase,
            TiktokenEncoding::P50kBase,
            TiktokenEncoding::P50kEdit,
            TiktokenEncoding::R50kBase,
        ] {
            let tokenizer = TiktokenTokenizer::new(encoding);
            for corpus in [
                " alpha beta gamma delta can't I'LL 12345678!\r\n new word",
                "🙂中é a\u{301} \u{a0} b\u{2003}c\u{2028}x y <|endoftext|> z",
                SHAKESPEARE_CORPUS,
            ] {
                let tokens =
                    crate::dataset::synthesis::corpus::tokenize_corpus_cached(corpus, &tokenizer)
                        .unwrap();
                for seed in 0..seeds {
                    let fast_tokenizer = RepairCountingTokenizer::new(&tokenizer);
                    let full_tokenizer = RepairCountingTokenizer::new(&tokenizer);
                    let root = RngRoot::new(Some(seed));
                    let mut fast = CorpusPromptGenerator::from_corpus_tokens(
                        Arc::clone(&tokens),
                        &fast_tokenizer,
                        root,
                        DATASET_PROMPT_CORPUS,
                    )
                    .unwrap();
                    let mut full = CorpusPromptGenerator::from_corpus_tokens(
                        Arc::clone(&tokens),
                        &full_tokenizer,
                        root,
                        DATASET_PROMPT_CORPUS,
                    )
                    .unwrap();
                    full.text_encoder = None;
                    let prefix = fast.generate_prefix(17).unwrap();
                    assert_eq!(prefix, full.generate_prefix(17).unwrap());
                    let mut shape = seed + 1;
                    for index in 0..steps {
                        shape = shape.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let length = 1 + (shape >> 32) as usize % 1024;
                        let (actual, expected) = match index % 3 {
                            0 => (fast.generate(length, &[], 1), full.generate(length, &[], 1)),
                            1 => (
                                fast.generate_with_prefix(length, &prefix.tokens),
                                full.generate_with_prefix(length, &prefix.tokens),
                            ),
                            _ => (
                                fast.generate_with_prefix(0, &prefix.tokens),
                                full.generate_with_prefix(0, &prefix.tokens),
                            ),
                        };
                        assert_eq!(
                            actual.unwrap(),
                            expected.unwrap(),
                            "{encoding} seed={seed} index={index}"
                        );
                        assert_eq!(fast_tokenizer.decode_count(), full_tokenizer.decode_count());
                    }
                    // Direct stream witness, not just another prompt whose text
                    // might coincide in a repetitive short corpus.
                    for _ in 0..16 {
                        assert_eq!(
                            fast.rng.randrange_u64(0, u64::MAX).unwrap(),
                            full.rng.randrange_u64(0, u64::MAX).unwrap()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn corpus_piece_encoding_matches_forced_trim_topup_and_exhaustion() {
        use aiperf_core::tokenizers::TiktokenEncoding;

        let mut saw_exhaustion = false;
        for encoding in [
            TiktokenEncoding::O200kBase,
            TiktokenEncoding::Cl100kBase,
            TiktokenEncoding::P50kBase,
        ] {
            let tokenizer = TiktokenTokenizer::new(encoding);
            let corpus: Arc<[u32]> = tokenizer.encode(" ").unwrap().into();
            let root = RngRoot::new(Some(7));
            let fast_tokenizer = RepairCountingTokenizer::new(&tokenizer);
            let full_tokenizer = RepairCountingTokenizer::new(&tokenizer);
            let mut fast = CorpusPromptGenerator::from_corpus_tokens(
                Arc::clone(&corpus),
                &fast_tokenizer,
                root,
                DATASET_PROMPT_CORPUS,
            )
            .unwrap();
            let mut full = CorpusPromptGenerator::from_corpus_tokens(
                corpus,
                &full_tokenizer,
                root,
                DATASET_PROMPT_CORPUS,
            )
            .unwrap();
            full.text_encoder = None;
            for (candidate, target) in [
                (tokenizer.encode("a b c").unwrap(), 1),
                (vec![tokenizer.encode(" ").unwrap()[0]; 2], 2),
            ] {
                let before = fast_tokenizer.decode_count();
                assert_eq!(
                    fast.decode_to_exact_len(candidate.clone(), target).unwrap(),
                    full.decode_to_exact_len(candidate, target).unwrap()
                );
                assert_eq!(fast_tokenizer.decode_count(), full_tokenizer.decode_count());
                assert!(fast_tokenizer.decode_count() - before > 1);
                // Exhaustion includes one final decode after the ten trials.
                saw_exhaustion |=
                    fast_tokenizer.decode_count() - before == CORPUS_TEXT_REPAIR_ATTEMPTS + 1;
            }
            for _ in 0..16 {
                assert_eq!(
                    fast.rng.randrange_u64(0, u64::MAX).unwrap(),
                    full.rng.randrange_u64(0, u64::MAX).unwrap()
                );
            }
        }
        assert!(
            saw_exhaustion,
            "space top-ups must exercise the retry-exhaustion branch"
        );
    }

    #[test]
    fn contiguous_corpus_sampling_preserves_wrapping_and_rng_draws() {
        let tokenizer = DenseIdentityTokenizer;
        for length in [1, 2, 7, 31] {
            let corpus: Arc<[u32]> = (0..length).collect::<Vec<_>>().into();
            for seed in 0..16 {
                let root = RngRoot::new(Some(seed));
                let mut generator = CorpusPromptGenerator::from_corpus_tokens(
                    Arc::clone(&corpus),
                    &tokenizer,
                    root,
                    DATASET_PROMPT_CORPUS,
                )
                .unwrap();
                let mut control: ConfiguredRandomGenerator =
                    root.derive_generator(DATASET_PROMPT_CORPUS);
                for count in [
                    0,
                    1,
                    length as usize,
                    length as usize + 1,
                    3 * length as usize,
                ] {
                    let start = control.randrange_u64(0, length as u64).unwrap() as usize;
                    let expected: Vec<_> = (0..count)
                        .map(|offset| corpus[(start + offset) % corpus.len()])
                        .collect();
                    let mut actual = vec![u32::MAX];
                    generator.sample_tokens_into(count, &mut actual).unwrap();
                    assert_eq!(&actual[1..], expected);
                    assert_eq!(actual[0], u32::MAX, "append preserves preceding prefix");
                }
                for _ in 0..16 {
                    assert_eq!(
                        generator.rng.randrange_u64(0, u64::MAX).unwrap(),
                        control.randrange_u64(0, u64::MAX).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn word_start_search_hits_offset_255_but_not_256_and_wraps() {
        // Mutation audit: starting the range at one or adding one to each
        // position returns 2 here; only offset zero returns the drawn start 1.
        let already_aligned = [0, 1, 1];
        assert_eq!(
            next_word_start(&already_aligned, 1, &HashSet::from([1, 2])),
            1,
            "offset zero keeps a drawn word start unchanged"
        );

        let mut edge = vec![0_u32; 300];
        edge[255] = 1;
        assert_eq!(
            next_word_start(&edge, 0, &HashSet::from([1])),
            255,
            "a hit returns 255; the no-hit fallback would return 0"
        );

        let mut outside = vec![0_u32; 300];
        outside[256] = 1;
        assert_eq!(
            next_word_start(&outside, 0, &HashSet::from([1])),
            0,
            "including offset 256 would return 256; the no-hit fallback returns 0"
        );

        let mut wrapping = vec![0_u32; 300];
        wrapping[2] = 1;
        assert_eq!(
            next_word_start(&wrapping, 250, &HashSet::from([1])),
            2,
            "the wrapping hit returns 2; the no-hit fallback would return 250"
        );
        let short = [0, 0, 1, 0];
        assert_eq!(
            next_word_start(&short, 3, &HashSet::from([1])),
            2,
            "the short-corpus hit returns 2; the no-hit fallback would return 3"
        );
        assert_eq!(adjust_word_start(&short, 3, None), 3);
    }

    #[test]
    fn hash_start_draws_exactly_once_and_caches_the_adjusted_start() {
        let block = CorpusHashBlock {
            hash_id: 7,
            len: 4,
            word_starts: Some(Arc::new(HashSet::from([1]))),
            start: OnceLock::new(),
        };
        let corpus = [0, 0, 1, 0];
        let mut draws = 0;
        let start = block
            .start_with_draw(&corpus, || {
                draws += 1;
                Ok(0)
            })
            .unwrap();
        assert_eq!(start, 2);
        assert_eq!(draws, 1);
        assert_eq!(
            block
                .start_with_draw(&corpus, || panic!("a cached start must not draw again"))
                .unwrap(),
            2
        );
        assert_eq!(draws, 1);
    }

    #[test]
    fn partial_block_is_a_prefix_of_the_full_block_after_word_alignment() {
        let tokenizer = WordStartDenseIdentityTokenizer::new(&[0, 4]);
        let corpus: Arc<[u32]> = (0..8_u32).collect::<Vec<_>>().into();
        let root = RngRoot::new(Some(42));
        let mut full = CorpusPromptGenerator::from_corpus_tokens(
            Arc::clone(&corpus),
            &tokenizer,
            root,
            DATASET_PROMPT_CORPUS,
        )
        .unwrap();
        let hash_id = (0..1000)
            .find(|id| {
                let drawn = full
                    .hash_seed
                    .randrange_for_hash_id(*id, corpus.len() as u64)
                    .unwrap() as usize;
                ![0, 4].contains(&corpus[drawn])
            })
            .expect("a mid-word hash draw");
        let mut partial = CorpusPromptGenerator::from_corpus_tokens(
            corpus,
            &tokenizer,
            root,
            DATASET_PROMPT_CORPUS,
        )
        .unwrap();
        let full = full.build_token_ids(4, &[hash_id], 4).unwrap();
        let partial = partial.build_token_ids(3, &[hash_id], 4).unwrap();
        assert!([0, 4].contains(&full[0]));
        assert_eq!(partial, full[..3]);
    }

    #[test]
    fn prefix_only_tail_aligns_after_one_shared_stream_draw() {
        let tokenizer = WordStartDenseIdentityTokenizer::new(&[4]);
        let corpus: Arc<[u32]> = (0..16).map(|index| index % 8).collect::<Vec<_>>().into();
        for seed in 0..100 {
            let root = RngRoot::new(Some(seed));
            let mut control: ConfiguredRandomGenerator =
                root.derive_generator(DATASET_PROMPT_CORPUS);
            let drawn = control.randrange_u64(0, corpus.len() as u64).unwrap() as usize;
            if corpus[drawn] == 4 {
                continue;
            }
            let mut generator = CorpusPromptGenerator::from_corpus_tokens(
                Arc::clone(&corpus),
                &tokenizer,
                root,
                DATASET_PROMPT_CORPUS,
            )
            .unwrap();
            let plan = generator.plan_hashed_tokens(8, &[7], 4).unwrap();
            let PendingPromptTokens::Corpus {
                tail: Some((actual, 4)),
                ..
            } = plan
            else {
                panic!("hash block plus prefix-only tail plan");
            };
            assert_eq!(actual, next_word_start(&corpus, drawn, &HashSet::from([4])));
            assert_ne!(actual, drawn, "this control forces a mid-word tail draw");
            for _ in 0..8 {
                assert_eq!(
                    generator.rng.randrange_u64(0, u64::MAX).unwrap(),
                    control.randrange_u64(0, u64::MAX).unwrap(),
                    "the tail search must not consume an extra RNG draw"
                );
            }
            return;
        }
        panic!("no mid-word tail draw found");
    }

    #[test]
    fn plain_generation_matches_the_copied_window_path() {
        // `generate` decodes a contiguous corpus window in place instead of
        // copying it into a throwaway vector first. Both the in-place and the
        // copied-window paths must produce identical prompts and consume the
        // same draws, including when the window wraps the corpus end.
        let tokenizer = DenseIdentityTokenizer;
        let corpus: Arc<[u32]> = (0..10_u32).cycle().take(4096).collect::<Vec<_>>().into();
        for seed in 0..8 {
            let root = RngRoot::new(Some(seed));
            let mut fast = CorpusPromptGenerator::from_corpus_tokens(
                Arc::clone(&corpus),
                &tokenizer,
                root,
                DATASET_PROMPT_CORPUS,
            )
            .unwrap();
            let mut control = CorpusPromptGenerator::from_corpus_tokens(
                Arc::clone(&corpus),
                &tokenizer,
                root,
                DATASET_PROMPT_CORPUS,
            )
            .unwrap();
            for length in [1, 2, 7, 31, 512, 4096, 4097] {
                let actual = fast.generate(length, &[], 1).unwrap();
                // The pre-optimization path: copy the sampled window, then run
                // the reference length correction over the copy.
                let candidate = control.sample_tokens(length).unwrap();
                let expected = control.decode_to_exact_len(candidate, length).unwrap();
                assert_eq!(actual, expected, "seed={seed} length={length}");
            }
            for _ in 0..16 {
                assert_eq!(
                    fast.rng.randrange_u64(0, u64::MAX).unwrap(),
                    control.rng.randrange_u64(0, u64::MAX).unwrap()
                );
            }
        }
    }

    #[test]
    fn prepared_factory_create_does_not_reencode_corpus() {
        let tokenizer = CountingTokenizer::new();
        let factory = CorpusPromptGeneratorFactory::new("alpha beta gamma delta epsilon").unwrap();
        let prepared = factory.prepare(&tokenizer).unwrap();
        let encodes_after_prepare = tokenizer.encode_count();
        assert!(
            encodes_after_prepare > 0,
            "prepare must tokenize the corpus"
        );

        let mut generator = prepared.create(&tokenizer, RngRoot::new(Some(7))).unwrap();
        assert_eq!(
            tokenizer.encode_count(),
            encodes_after_prepare,
            "create must not re-tokenize a prepared corpus"
        );
        let prompt = generator.generate(4, &[], 1).unwrap();
        assert_eq!(prompt.tokens.len(), 4);
        // The reference `_decode_to_exact_len` correction re-encodes each
        // decoded prompt (per-prompt O(prompt) work); corpus re-tokenization
        // is impossible here regardless — the prepared generator holds only
        // the shared token stream, never the corpus text.
        assert_eq!(
            tokenizer.encode(&prompt.text).unwrap(),
            prompt.tokens,
            "generate returns text that re-encodes to exactly the requested length"
        );
    }

    #[test]
    fn prepared_and_cold_factories_agree_on_generated_prompts() {
        let tokenizer = TiktokenTokenizer::builtin();
        let factory = CorpusPromptGeneratorFactory::new("alpha beta gamma delta epsilon").unwrap();
        let prepared = factory.prepare(&tokenizer).unwrap();

        let cold = factory
            .create(&tokenizer, RngRoot::new(Some(11)))
            .unwrap()
            .generate(8, &[1, 2], 4)
            .unwrap();
        let warm = prepared
            .create(&tokenizer, RngRoot::new(Some(11)))
            .unwrap()
            .generate(8, &[1, 2], 4)
            .unwrap();
        assert_eq!(cold, warm);
    }

    #[test]
    fn prepare_rejects_empty_token_stream() {
        struct EmptyTokenizer;
        impl TextTokenizer for EmptyTokenizer {
            fn encode(&self, _text: &str) -> TokenizerResult<Vec<u32>> {
                Ok(Vec::new())
            }
            fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
                Ok(String::new())
            }
            fn bos_token_id(&self) -> Option<u32> {
                None
            }
            fn eos_token_id(&self) -> Option<u32> {
                None
            }
            fn name(&self) -> &str {
                "empty"
            }
        }

        let factory = CorpusPromptGeneratorFactory::new("fixture").unwrap();
        assert!(factory.prepare(&EmptyTokenizer).is_err());
    }

    #[test]
    fn trace_hash_scalar_oracle_goldens_cache_scope_separator_and_uncached_tail() {
        use aiperf_core::rng::compat::python_random::PythonRandomGenerator;
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../contracts/dataset/v1/trace_hash_scalar_goldens.json"
        ))
        .unwrap();
        assert_eq!(golden["oracle"], "05d388f740ce");
        let mut rng = ConfiguredRandomGenerator::Python(PythonRandomGenerator::derive(
            42,
            DATASET_PROMPT_CORPUS,
        ));
        let hash_rng = rng.hash_id_source();
        let tokenizer = DenseIdentityTokenizer;
        let mut generator = CorpusPromptGenerator {
            corpus_tokens: Arc::from((0..1000_u32).collect::<Vec<_>>()),
            block_separator: Some(9999),
            tokenizer: &tokenizer,
            rng,
            hash_seed: Arc::new(hash_rng.seed_plan()),
            hash_rng,
            blocks: HashMap::new(),
            word_starts: None,
            text_encoder: None,
        };
        generator.set_trace_scope("fixture-a");
        for operation in golden["operations"].as_array().unwrap() {
            let ids: Vec<i64> = serde_json::from_value(operation["hash_ids"].clone()).unwrap();
            let expected: Vec<u32> = serde_json::from_value(operation["tokens"].clone()).unwrap();
            let got = generator
                .build_token_ids(
                    operation["num_tokens"].as_u64().unwrap() as usize,
                    &ids,
                    operation["block_size"].as_u64().unwrap() as usize,
                )
                .unwrap();
            assert_eq!(got, expected);
        }
        assert!(generator.build_token_ids(15, &[8], 16).is_err());
        generator.set_trace_scope("fixture-b");
        let other: Vec<u32> = serde_json::from_value(golden["other_file_tokens"].clone()).unwrap();
        assert_eq!(generator.build_token_ids(16, &[8], 16).unwrap(), other);
        generator.set_trace_scope("fixture-a");
        let first: Vec<u32> =
            serde_json::from_value(golden["operations"][0]["tokens"].clone()).unwrap();
        assert_eq!(generator.build_token_ids(16, &[8], 16).unwrap(), first);
        generator.build_token_ids(16, &[7], 16).unwrap();
        let mut control = aiperf_core::rng::PythonHashIdRandomGenerator::from_base_seed(
            10_558_974_911_300_946_294,
        );
        control.set_trace_id("fixture-a");
        control.reseed_for_hash_id(7);
        assert_eq!(
            *generator.blocks[&7].start.get().unwrap(),
            control.randrange(1000).unwrap() as usize,
        );
        let cached = Arc::clone(&generator.blocks[&8]);
        generator.build_token_ids(16, &[8], 16).unwrap();
        assert!(Arc::ptr_eq(&cached, &generator.blocks[&8]));
        let error = generator.build_token_ids(1, &[9], 1).unwrap_err();
        assert!(error.to_string().contains("block_size >= 2"), "{error}");
        assert!(!generator.blocks.contains_key(&9));
        generator.block_separator = None;
        generator.build_token_ids(1, &[9], 1).unwrap();
        control.reseed_for_hash_id(9);
        assert_eq!(
            *generator.blocks[&9].start.get().unwrap(),
            control.randrange(1000).unwrap() as usize,
            "one-token block misses still draw when no separator is available"
        );
    }

    #[test]
    fn trace_hash_scalar_oracle_word_start_case_replays_with_failing_control() {
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../contracts/dataset/v1/trace_hash_scalar_goldens.json"
        ))
        .unwrap();
        let case = &golden["word_start_case"];
        let drawn_start = case["drawn_start"].as_u64().unwrap() as usize;
        let aligned_start = case["aligned_start"].as_u64().unwrap() as usize;
        assert_ne!(drawn_start, aligned_start, "capture must move the draw");
        let word_starts: HashSet<u32> =
            serde_json::from_value(case["word_starts"].clone()).unwrap();
        let expected: Vec<u32> = serde_json::from_value(case["tokens"].clone()).unwrap();
        let un_aligned: Vec<u32> =
            serde_json::from_value(case["un_aligned_tokens"].clone()).unwrap();
        assert_ne!(expected, un_aligned, "alignment must change oracle bytes");
        let hash_id = case["hash_id"].as_i64().unwrap();
        let num_tokens = case["num_tokens"].as_u64().unwrap() as usize;
        let block_size = case["block_size"].as_u64().unwrap() as usize;
        let tokenizer = DenseIdentityTokenizer;

        let mut aligned = scalar_golden_generator(&tokenizer, Some(word_starts));
        aligned.set_trace_scope(case["trace_id"].as_str().unwrap());
        assert_eq!(
            aligned
                .build_token_ids(num_tokens, &[hash_id], block_size)
                .unwrap(),
            expected
        );
        assert_eq!(
            *aligned.blocks[&hash_id].start.get().unwrap(),
            aligned_start
        );

        let mut control = scalar_golden_generator(&tokenizer, None);
        control.set_trace_scope(case["trace_id"].as_str().unwrap());
        assert_eq!(
            control
                .build_token_ids(num_tokens, &[hash_id], block_size)
                .unwrap(),
            un_aligned
        );
        assert_eq!(*control.blocks[&hash_id].start.get().unwrap(), drawn_start);
    }

    #[test]
    fn deferred_hash_plans_match_python_goldens_on_one_and_eight_threads() {
        use rayon::prelude::*;
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../contracts/dataset/v1/trace_hash_scalar_goldens.json"
        ))
        .unwrap();
        for threads in [1, 8] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let tokenizer = DenseIdentityTokenizer;
                    let mut rng = ConfiguredRandomGenerator::Python(
                        aiperf_core::rng::compat::python_random::PythonRandomGenerator::derive(
                            42,
                            DATASET_PROMPT_CORPUS,
                        ),
                    );
                    let hash_rng = rng.hash_id_source();
                    let mut generator = CorpusPromptGenerator {
                        corpus_tokens: Arc::from((0..1000_u32).collect::<Vec<_>>()),
                        block_separator: Some(9999),
                        tokenizer: &tokenizer,
                        rng,
                        hash_seed: Arc::new(hash_rng.seed_plan()),
                        hash_rng,
                        blocks: HashMap::new(),
                        word_starts: None,
                        text_encoder: None,
                    };
                    generator.set_trace_scope("fixture-a");
                    let mut plans = Vec::new();
                    let mut expected = Vec::new();
                    for operation in golden["operations"].as_array().unwrap() {
                        let ids: Vec<i64> =
                            serde_json::from_value(operation["hash_ids"].clone()).unwrap();
                        let count = operation["num_tokens"].as_u64().unwrap() as usize;
                        let size = operation["block_size"].as_u64().unwrap() as usize;
                        // Count-only raw sampling consumes the same ordered stream.
                        let tokens = if ids.is_empty() {
                            PendingPromptTokens::Ready(
                                generator.build_token_ids(count, &ids, size).unwrap(),
                            )
                        } else {
                            generator.plan_hashed_tokens(count, &ids, size).unwrap()
                        };
                        plans.push(PendingTextPrompt {
                            tokens,
                            lossy: true,
                        });
                        expected.push(
                            serde_json::from_value::<Vec<u32>>(operation["tokens"].clone())
                                .unwrap(),
                        );
                    }
                    assert!(
                        generator
                            .blocks
                            .values()
                            .all(|block| block.start.get().is_none()),
                        "ordered planning must not reseed or materialize hash blocks"
                    );
                    assert!(generator.plan_hashed_tokens(15, &[8], 16).is_err());
                    generator.set_trace_scope("fixture-b");
                    plans.push(PendingTextPrompt {
                        tokens: generator.plan_hashed_tokens(16, &[8], 16).unwrap(),
                        lossy: true,
                    });
                    expected
                        .push(serde_json::from_value(golden["other_file_tokens"].clone()).unwrap());
                    // Re-scoping before deferred work must not change earlier plans.
                    PendingTextPrompt::prepare_batch(plans.iter()).unwrap();
                    let actual: Vec<_> = plans
                        .into_par_iter()
                        .map(|plan| plan.tokens.materialize().unwrap())
                        .collect();
                    assert_eq!(actual, expected, "threads={threads}");

                    let case = &golden["word_start_case"];
                    let word_starts: HashSet<u32> =
                        serde_json::from_value(case["word_starts"].clone()).unwrap();
                    let hash_id = case["hash_id"].as_i64().unwrap();
                    let num_tokens = case["num_tokens"].as_u64().unwrap() as usize;
                    let block_size = case["block_size"].as_u64().unwrap() as usize;
                    let expected: Vec<u32> =
                        serde_json::from_value(case["tokens"].clone()).unwrap();
                    let mut generator = scalar_golden_generator(&tokenizer, Some(word_starts));
                    generator.set_trace_scope(case["trace_id"].as_str().unwrap());
                    let plans = [PendingTextPrompt {
                        tokens: generator
                            .plan_hashed_tokens(num_tokens, &[hash_id], block_size)
                            .unwrap(),
                        lossy: true,
                    }];
                    PendingTextPrompt::prepare_batch(plans.iter()).unwrap();
                    assert_eq!(
                        plans
                            .into_iter()
                            .next()
                            .unwrap()
                            .tokens
                            .materialize()
                            .unwrap(),
                        expected,
                        "word-start deferred replay, threads={threads}"
                    );
                });
        }
    }

    #[test]
    fn deferred_public_decode_preserves_utf8_boundaries_and_scopes() {
        use rayon::prelude::*;

        let tokenizer =
            TiktokenTokenizer::new(aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase);
        let corpus: Arc<[u32]> = tokenizer.encode("🙂").unwrap().into();
        assert_eq!(corpus.len(), 2, "fixture must split one UTF-8 character");
        let separately_decoded: String = corpus
            .iter()
            .map(|token| tokenizer.decode_lossy(&[*token]).unwrap())
            .collect();
        assert_ne!(separately_decoded, "🙂");

        for threads in [1, 8] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let make = || {
                        let mut generator = CorpusPromptGenerator::from_corpus_tokens(
                            Arc::clone(&corpus),
                            &tokenizer,
                            RngRoot::new(Some(42)),
                            DATASET_PROMPT_CORPUS,
                        )
                        .unwrap();
                        generator.block_separator = None;
                        generator
                    };
                    let mut deferred = make();
                    let mut immediate = make();
                    let mut plans = Vec::new();
                    let mut expected = Vec::new();
                    for scope in ["file-a", "file-b", "file-a"] {
                        deferred.set_trace_scope(scope);
                        immediate.set_trace_scope(scope);
                        let seed = deferred.hash_rng.seed_plan();
                        let hashes: Vec<i64> = (0..corpus.len())
                            .map(|start| {
                                (0..1000)
                                    .find(|id| {
                                        seed.randrange_for_hash_id(*id, corpus.len() as u64)
                                            .unwrap()
                                            == start as u64
                                    })
                                    .unwrap()
                            })
                            .collect();
                        // Reuse both blocks, then append a shared-stream tail.
                        for count in [2, 2, 3] {
                            plans.push(
                                deferred
                                    .plan_text_generation(count, &hashes, 1)
                                    .unwrap()
                                    .unwrap(),
                            );
                            let generated = immediate.generate(count, &hashes, 1).unwrap();
                            assert!(generated.text.starts_with("🙂"));
                            expected.push(generated);
                        }
                        // Count-only repair remains inline and shares the tail stream.
                        assert!(deferred.plan_text_generation(5, &[], 1).unwrap().is_none());
                        assert_eq!(
                            deferred.generate(5, &[], 1).unwrap(),
                            immediate.generate(5, &[], 1).unwrap()
                        );
                    }
                    // Old plans retain their scope even after re-scoping the generator.
                    assert_eq!(plans[0].clone().decode(&tokenizer).unwrap(), expected[0]);
                    PendingTextPrompt::prepare_batch(plans.iter()).unwrap();
                    let actual: Vec<_> = plans
                        .into_par_iter()
                        .map(|plan| plan.decode(&tokenizer).unwrap())
                        .collect();
                    assert_eq!(actual, expected, "threads={threads}");
                });
        }
    }

    #[test]
    fn corpus_window_repeats_without_per_token_modulo() {
        let mut tokens = vec![99];
        append_corpus_window(&[1, 2, 3], 2, 8, &mut tokens);
        assert_eq!(tokens, [99, 3, 1, 2, 3, 1, 2, 3, 1]);
        append_corpus_window(&[1], 0, 0, &mut tokens);
        assert_eq!(tokens.len(), 9);
    }

    #[test]
    fn trace_scope_changes_preserve_the_uncached_corpus_stream() {
        let tokenizer = DenseIdentityTokenizer;
        let make = || {
            let mut rng = ConfiguredRandomGenerator::Python(
                aiperf_core::rng::compat::python_random::PythonRandomGenerator::derive(
                    42,
                    DATASET_PROMPT_CORPUS,
                ),
            );
            let hash_rng = rng.hash_id_source();
            CorpusPromptGenerator {
                corpus_tokens: Arc::from((0..1000_u32).collect::<Vec<_>>()),
                block_separator: Some(9999),
                tokenizer: &tokenizer,
                rng,
                hash_seed: Arc::new(hash_rng.seed_plan()),
                hash_rng,
                blocks: HashMap::new(),
                word_starts: None,
                text_encoder: None,
            }
        };
        let mut actual = make();
        let mut control = make();
        for scope in ["file-a", "file-b", "file-a"] {
            actual.set_trace_scope(scope);
            // Hash misses use their separate stream, never the uncached stream.
            actual.build_token_ids(16, &[7], 16).unwrap();
            assert_eq!(
                actual.build_token_ids(20, &[], 16).unwrap(),
                control.build_token_ids(20, &[], 16).unwrap(),
            );
        }
    }

    #[test]
    fn trace_hash_blocks_do_not_depend_on_first_visit_order() {
        let tokenizer = TiktokenTokenizer::builtin();
        let factory = CorpusPromptGeneratorFactory::sonnet();
        let mut first = factory.create(&tokenizer, RngRoot::new(Some(42))).unwrap();
        let mut second = factory.create(&tokenizer, RngRoot::new(Some(42))).unwrap();
        let direct = first.generate(16, &[8], 16).unwrap();
        second.generate(16, &[7], 16).unwrap();
        let reordered = second.generate(16, &[8], 16).unwrap();
        assert_eq!(
            direct, reordered,
            "a hash block must not depend on preceding misses"
        );
    }

    #[test]
    fn exact_lengths_reuse_hash_prefixes() {
        let tokenizer = TiktokenTokenizer::builtin();
        let factory = CorpusPromptGeneratorFactory::default();
        let mut generator = factory.create(&tokenizer, RngRoot::new(Some(3))).unwrap();
        let first = generator.generate(7, &[10, 11], 4).unwrap();
        let second = generator.generate(8, &[10, 12], 4).unwrap();
        assert_eq!(first.tokens.len(), 7);
        assert_eq!(second.tokens.len(), 8);
        assert_eq!(&first.tokens[..4], &second.tokens[..4]);
        assert_eq!(tokenizer.encode(&first.text).unwrap(), first.tokens);
    }

    #[test]
    fn sonnet_prompts_are_natural_language_and_seed_deterministic() {
        let tokenizer = TiktokenTokenizer::builtin();
        let factory = CorpusPromptGeneratorFactory::sonnet();

        let mut generator = factory.create(&tokenizer, RngRoot::new(Some(11))).unwrap();
        let prompt = generator.generate(64, &[], 1).unwrap();
        assert_eq!(prompt.tokens.len(), 64);
        let alphabetic = prompt.text.chars().filter(|c| c.is_alphabetic()).count();
        assert!(
            alphabetic >= prompt.text.len() / 2,
            "expected natural-language corpus text, got {:?}",
            prompt.text
        );

        let mut same = factory.create(&tokenizer, RngRoot::new(Some(11))).unwrap();
        assert_eq!(same.generate(64, &[], 1).unwrap(), prompt);
        let mut other = factory.create(&tokenizer, RngRoot::new(Some(12))).unwrap();
        assert_ne!(other.generate(64, &[], 1).unwrap().tokens, prompt.tokens);
    }

    #[test]
    fn coding_prompts_are_seeded_and_distinct_from_sonnet() {
        let tokenizer = TiktokenTokenizer::builtin();
        let coding = CorpusPromptGeneratorFactory::coding();
        let sonnet = CorpusPromptGeneratorFactory::sonnet();

        let coding_prompt = coding
            .create(&tokenizer, RngRoot::new(Some(17)))
            .unwrap()
            .generate(32, &[], 1)
            .unwrap();
        let repeated = coding
            .create(&tokenizer, RngRoot::new(Some(17)))
            .unwrap()
            .generate(32, &[], 1)
            .unwrap();
        let sonnet_prompt = sonnet
            .create(&tokenizer, RngRoot::new(Some(17)))
            .unwrap()
            .generate(32, &[], 1)
            .unwrap();

        assert_eq!(coding_prompt, repeated);
        assert_eq!(coding_prompt.tokens.len(), 32);
        assert_ne!(coding_prompt.tokens, sonnet_prompt.tokens);
    }

    #[test]
    fn random_prompts_are_seeded_and_reencode_to_exact_length() {
        let tokenizer = TiktokenTokenizer::builtin();
        let factory = CorpusPromptGeneratorFactory::random();

        let prompt = factory
            .create(&tokenizer, RngRoot::new(Some(17)))
            .unwrap()
            .generate(32, &[], 1)
            .unwrap();
        let repeated = factory
            .create(&tokenizer, RngRoot::new(Some(17)))
            .unwrap()
            .generate(32, &[], 1)
            .unwrap();
        let other = factory
            .create(&tokenizer, RngRoot::new(Some(18)))
            .unwrap()
            .generate(32, &[], 1)
            .unwrap();

        assert_eq!(prompt, repeated);
        assert_eq!(prompt.tokens.len(), 32);
        assert_eq!(tokenizer.encode(&prompt.text).unwrap(), prompt.tokens);
        assert_ne!(prompt.tokens, other.tokens);
    }

    #[test]
    fn random_raw_token_generation_avoids_eos() {
        use aiperf_core::tokenizers::NoDecodeTokenizer;

        let tokenizer = NoDecodeTokenizer;
        let factory = CorpusPromptGeneratorFactory::random();
        let token_ids = factory
            .create(&tokenizer, RngRoot::new(Some(3)))
            .unwrap()
            .generate_token_ids(8, &[1, 2], 4)
            .unwrap();

        assert_eq!(token_ids.len(), 8);
        assert!(!token_ids.contains(&9));
    }

    #[test]
    fn random_raw_windows_replace_eos_only_for_vllm_style() {
        use aiperf_core::tokenizers::NoDecodeTokenizer;

        // This tokenizer has no filtered pool: the arithmetic window crosses
        // EOS (9) and wraps the dense vocabulary. Replacement must not resample
        // or shift the window, and SGLANG deliberately retains special tokens.
        let tokenizer = NoDecodeTokenizer;
        for (style, first, second) in [
            (
                RandomCorpusStyle::Vllm,
                vec![8, 0, 10, 11, 0, 1, 2, 3],
                vec![0, 10, 11, 0, 1, 2, 3, 4],
            ),
            (
                RandomCorpusStyle::Sglang,
                vec![8, 9, 10, 11, 0, 1, 2, 3],
                vec![9, 10, 11, 0, 1, 2, 3, 4],
            ),
        ] {
            let factory =
                CorpusPromptGeneratorFactory::random_reference(style, Arc::from([8_usize, 8]));
            let mut generator = factory.create(&tokenizer, RngRoot::new(Some(3))).unwrap();
            assert_eq!(generator.generate_token_ids(8, &[], 1).unwrap(), first);
            assert_eq!(generator.generate_token_ids(8, &[], 1).unwrap(), second);
        }
    }

    #[test]
    fn random_generation_respects_allowed_token_filter_for_raw_and_text_modes() {
        let tokenizer = AllowedOnlyTokenizer;
        let factory = CorpusPromptGeneratorFactory::random();
        let mut generator = factory
            .create(&tokenizer, RngRoot::new(Some(5)))
            .expect("random generator");

        let raw = generator
            .generate_token_ids(8, &[], 1)
            .expect("raw token ids");
        assert_eq!(raw, vec![1; 8]);

        let text = generator.generate(8, &[], 1).expect("text prompt");
        assert_eq!(text.tokens, vec![1; 8]);
        assert_eq!(text.text, "aaaaaaaa");
    }

    #[test]
    fn reference_random_offsets_add_request_ordinal_and_style_selects_pool() {
        let tokenizer = AllowedOnlyTokenizer;
        let vllm = CorpusPromptGeneratorFactory::random_reference(
            RandomCorpusStyle::Vllm,
            Arc::from([2_usize, 2]),
        );
        let mut generator = vllm.create(&tokenizer, RngRoot::new(Some(5))).unwrap();
        assert_eq!(generator.generate_token_ids(4, &[], 1).unwrap(), vec![1; 4]);

        let sglang = CorpusPromptGeneratorFactory::random_reference(
            RandomCorpusStyle::Sglang,
            Arc::from([2_usize, 2]),
        );
        let mut generator = sglang.create(&tokenizer, RngRoot::new(Some(5))).unwrap();
        assert_eq!(
            generator.generate_token_ids(4, &[], 1).unwrap(),
            vec![2, 3, 4, 5]
        );
        assert_eq!(
            generator.generate_token_ids(4, &[], 1).unwrap(),
            vec![3, 4, 5, 6]
        );

        let sglang_eos = CorpusPromptGeneratorFactory::random_reference(
            RandomCorpusStyle::Sglang,
            Arc::from([9_usize]),
        );
        let mut generator = sglang_eos
            .create(&tokenizer, RngRoot::new(Some(5)))
            .unwrap();
        assert_eq!(generator.generate_token_ids(1, &[], 1).unwrap(), vec![9]);
    }

    #[test]
    fn default_random_uses_one_numpy_offset_and_arithmetic_window_per_body() {
        let tokenizer = DenseIdentityTokenizer;
        let root = RngRoot::new(Some(42));
        let mut expected_rng: ConfiguredRandomGenerator =
            root.derive_generator(DATASET_PROMPT_CORPUS);
        let mut generator = CorpusPromptGeneratorFactory::random()
            .create(&tokenizer, root)
            .unwrap();
        // Independent of the prompt generator: VLLM's allowed pool is 0..9,
        // and da03753 samples one offset, then pool[(offset + ordinal + j) % n].
        // Lengths exceed the pool to distinguish a wrapping window from draws.
        for (ordinal, count) in [12_usize, 4, 10].into_iter().enumerate() {
            let offset = expected_rng.integers(0, 9) as usize;
            let expected = (0..count)
                .map(|j| ((offset + ordinal + j) % 9) as u32)
                .collect::<Vec<_>>();
            assert_eq!(
                generator.generate_token_ids(count, &[], 1).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn default_random_zero_body_advances_offset_and_ordinal_for_raw_and_text() {
        let tokenizer = DenseIdentityTokenizer;
        let root = RngRoot::new(Some(42));
        let mut expected_rng: ConfiguredRandomGenerator =
            root.derive_generator(DATASET_PROMPT_CORPUS);
        let _empty_body_offset = expected_rng.integers(0, 9);
        let next_offset = expected_rng.integers(0, 9) as u32;
        let expected = (0..12)
            .map(|j| (next_offset + 1 + j) % 9)
            .collect::<Vec<_>>();
        let mut raw = CorpusPromptGeneratorFactory::random()
            .create(&tokenizer, root)
            .unwrap();
        let mut text = CorpusPromptGeneratorFactory::random()
            .create(&tokenizer, root)
            .unwrap();
        let prefix = [3, 4];
        assert_eq!(
            raw.generate_token_ids_with_prefix(0, &prefix).unwrap(),
            prefix
        );
        assert_eq!(
            text.generate_with_prefix(0, &prefix).unwrap().tokens,
            prefix
        );
        assert_eq!(raw.generate_token_ids(12, &[], 1).unwrap(), expected);
        assert_eq!(text.generate(12, &[], 1).unwrap().tokens, expected);
    }

    #[test]
    fn default_random_rejected_empty_prompt_does_not_advance_the_stream() {
        let tokenizer = DenseIdentityTokenizer;
        let root = RngRoot::new(Some(42));
        let mut expected_rng: ConfiguredRandomGenerator =
            root.derive_generator(DATASET_PROMPT_CORPUS);
        let offset = expected_rng.integers(0, 9) as u32;
        let expected = (0..4).map(|j| (offset + j) % 9).collect::<Vec<_>>();
        let mut generator = CorpusPromptGeneratorFactory::random()
            .create(&tokenizer, root)
            .unwrap();
        assert!(generator.generate_token_ids_with_prefix(0, &[]).is_err());
        assert!(generator.generate_with_prefix(0, &[]).is_err());
        assert_eq!(generator.generate_token_ids(4, &[], 1).unwrap(), expected);
    }

    #[test]
    fn random_style_selects_pool_without_reference_offsets() {
        let tokenizer = AllowedOnlyTokenizer;
        let mut vllm = CorpusPromptGeneratorFactory::random_with_style(RandomCorpusStyle::Vllm)
            .create(&tokenizer, RngRoot::new(Some(5)))
            .unwrap();
        let mut sglang = CorpusPromptGeneratorFactory::random_with_style(RandomCorpusStyle::Sglang)
            .create(&tokenizer, RngRoot::new(Some(5)))
            .unwrap();

        assert_eq!(vllm.generate_token_ids(16, &[], 1).unwrap(), vec![1; 16]);
        assert!(
            sglang
                .generate_token_ids(64, &[], 1)
                .unwrap()
                .iter()
                .any(|token| *token != 1)
        );
    }

    struct SparseTopupTokenizer;

    /// Sparse-decodable fixture separating the style pool from the repair
    /// top-up pool: the VLLM style pool is `[0]` (every body token is 0), the
    /// all-decodable pool is `[4, 5]`, and the dense vocabulary is 0..12.
    /// `encode` merges a leading "aa" pair, so a body of 0s decodes to "aaaa"
    /// and re-encodes short, forcing top-up draws inside the repair loop.
    impl SparseTopupTokenizer {
        fn char_index(character: char) -> Option<u32> {
            u32::from(character)
                .checked_sub(u32::from('a'))
                .filter(|index| *index < 12)
        }
    }

    impl TextTokenizer for SparseTopupTokenizer {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            let mut tokens = Vec::new();
            let mut chars = text.chars().peekable();
            while let Some(first) = chars.next() {
                let index = Self::char_index(first).ok_or_else(|| {
                    TokenizerError::Encode(format!("unexpected fixture char {first}"))
                })?;
                if first == 'a' && chars.peek() == Some(&'a') {
                    chars.next();
                }
                tokens.push(index);
            }
            Ok(tokens)
        }

        fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
            token_ids
                .iter()
                .map(|token| {
                    u8::try_from(*token)
                        .ok()
                        .filter(|value| *value < 12)
                        .map(|value| char::from(b'a' + value))
                        .ok_or_else(|| {
                            TokenizerError::Decode(format!("unexpected fixture token {token}"))
                        })
                })
                .collect()
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            None
        }

        fn vocab_size(&self) -> Option<u32> {
            Some(12)
        }

        fn allowed_random_token_ids(&self) -> Option<Arc<[u32]>> {
            Some(Arc::from(vec![0_u32]))
        }

        fn all_decodable_token_ids(&self) -> Option<Arc<[u32]>> {
            Some(Arc::from(vec![4_u32, 5]))
        }

        fn name(&self) -> &str {
            "sparse-topup"
        }
    }

    #[test]
    fn reference_prefix_continues_shared_stream_without_consuming_body_ordinal() {
        let plan = crate::dataset::synthesis::random_range::RandomRangePlan::new(
            RandomCorpusStyle::Sglang,
            12,
            4,
            crate::dataset::synthesis::random_range::RandomRangeRatio::same(1.0).unwrap(),
            0,
        )
        .unwrap()
        .preseed(2, 0, 10, None)
        .unwrap();
        assert_eq!(plan.offsets(), [5, 0]);
        let tokenizer = DenseIdentityTokenizer;
        let mut generator = CorpusPromptGeneratorFactory::random_reference_plan(plan)
            .create(&tokenizer, RngRoot::new(Some(99)))
            .unwrap();

        let prefix = generator.generate_prefix(3).unwrap();
        assert_eq!(prefix.tokens, [3, 3, 7]);
        assert_eq!(generator.generate_token_ids(3, &[], 1).unwrap(), [5, 6, 7]);
        assert_eq!(
            generator
                .generate_with_prefix(0, &prefix.tokens)
                .unwrap()
                .tokens,
            prefix.tokens
        );
    }

    // The oracle's `_sample_topup_tokens` draws indices into `all_token_ids`
    // (the decodable pool, specials included) and emits the pooled ids — never
    // raw draws over the vocabulary bound and never the narrower VLLM style
    // pool. With a style pool of [0] and an all-decodable pool of [4, 5],
    // every repair top-up token must be 4 or 5.
    #[test]
    fn reference_repair_topup_samples_indices_into_the_all_decodable_pool() {
        let plan = crate::dataset::synthesis::random_range::RandomRangePlan::new(
            RandomCorpusStyle::Vllm,
            4,
            1,
            crate::dataset::synthesis::random_range::RandomRangeRatio::same(0.5).unwrap(),
            0,
        )
        .unwrap()
        .preseed(1, 0, 12, None)
        .unwrap();
        let tokenizer = SparseTopupTokenizer;
        let mut generator = CorpusPromptGeneratorFactory::random_reference_plan(plan)
            .create(&tokenizer, RngRoot::new(Some(7)))
            .unwrap();

        // Body [0, 0, 0, 0] decodes to "aaaa" and re-encodes short ([0, 0]),
        // forcing two top-up draws, then one more after the next re-encode.
        let prompt = generator.generate(4, &[], 1).unwrap();
        assert_eq!(prompt.tokens.len(), 4);
        assert_eq!(prompt.tokens[0], 0);
        assert!(
            prompt.tokens[1..]
                .iter()
                .all(|token| *token == 4 || *token == 5),
            "top-up tokens must come from the all-decodable pool, got {:?}",
            prompt.tokens
        );
    }

    // The non-seeded path uses the same all-decodable pool. Without a
    // reference plan, top-up draws come from the corpus RNG and index
    // only into that pool (the oracle's `_corpus_rng` without a preseed).
    #[test]
    fn non_seeded_repair_topup_samples_indices_into_the_all_decodable_pool() {
        let tokenizer = SparseTopupTokenizer;
        let mut generator =
            CorpusPromptGeneratorFactory::random_with_style(RandomCorpusStyle::Vllm)
                .create(&tokenizer, RngRoot::new(Some(11)))
                .unwrap();

        let prompt = generator.generate(4, &[], 1).unwrap();
        assert_eq!(prompt.tokens.len(), 4);
        assert_eq!(prompt.tokens[0], 0);
        assert!(
            prompt.tokens[1..]
                .iter()
                .all(|token| *token == 4 || *token == 5),
            "non-seeded top-up tokens must come from the all-decodable pool, got {:?}",
            prompt.tokens
        );
    }

    /// Normalizes on encode as Qwen's NFC does: id 0 decodes to OHM SIGN
    /// (U+2126), which encodes to GREEK CAPITAL OMEGA (U+03A9, id 1), so
    /// `decode(encode(text))` changes bytes but not the token count.
    struct NormalizingTokenizer;

    impl TextTokenizer for NormalizingTokenizer {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            text.chars()
                .map(|character| match character {
                    '\u{2126}' | '\u{03A9}' => Ok(1),
                    'c'..='j' => Ok(u32::from(character) - u32::from('a')),
                    other => Err(TokenizerError::Encode(format!(
                        "unexpected fixture char {other:?}"
                    ))),
                })
                .collect()
        }

        fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
            token_ids
                .iter()
                .map(|token| match token {
                    0 => Ok('\u{2126}'),
                    1 => Ok('\u{03A9}'),
                    2..=9 => Ok(char::from(b'a' + *token as u8)),
                    other => Err(TokenizerError::Decode(format!(
                        "unexpected fixture token {other}"
                    ))),
                })
                .collect()
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            Some(9)
        }

        fn vocab_size(&self) -> Option<u32> {
            Some(10)
        }

        fn allowed_random_token_ids(&self) -> Option<Arc<[u32]>> {
            Some(Arc::from((0_u32..9).collect::<Vec<_>>()))
        }

        fn name(&self) -> &str {
            "normalizing"
        }
    }

    /// The oracle (and vLLM's `gen_prompt_decode_to_target_len`)
    /// sends the decoded text whose re-encoding passed the length check, not
    /// a decode of that re-encoding, so a normalizing tokenizer's prompt keeps
    /// the un-normalized characters. Preseeded offset 0 makes the body ids
    /// `[0, 1, 2, 3]` with no RNG involvement.
    #[test]
    fn random_text_prompt_sends_the_length_checked_text_not_its_normalization() {
        let tokenizer = NormalizingTokenizer;
        let fresh = || {
            CorpusPromptGeneratorFactory::random_reference(
                RandomCorpusStyle::Vllm,
                Arc::from([0_usize, 0]),
            )
            .create(&tokenizer, RngRoot::new(Some(7)))
            .unwrap()
        };

        let prompt = fresh().generate(4, &[], 1).unwrap();
        assert_eq!(prompt.text, "\u{2126}\u{03A9}cd");
        assert_eq!(prompt.tokens, [1, 1, 2, 3]);
        assert_eq!(tokenizer.encode(&prompt.text).unwrap(), prompt.tokens);

        // The prefixed path follows the same rule: prefix ids join the body
        // at the token level and the checked text is sent.
        let prefixed = fresh().generate_with_prefix(2, &[0, 2]).unwrap();
        assert_eq!(prefixed.text, "\u{2126}c\u{2126}\u{03A9}");
        assert_eq!(prefixed.tokens, [1, 2, 1, 1]);
    }

    /// Without a seeded plan the oracle tops up on the corpus
    /// stream's numpy side (`_corpus_rng.integers(0, len(pool), size=k)`),
    /// the same side the live window offset draws from, so the next request's
    /// offset continues after the top-up. Replays the oracle sequence on an
    /// independent generator derived the same way and requires the exact ids.
    #[test]
    fn non_seeded_repair_topup_draws_on_the_offset_numpy_stream() {
        // Pin the Python-compatible backend: on the native backend the offset
        // and top-up draws share one bounded-draw path, so only this stream
        // tells them apart.
        aiperf_core::rng::with_runtime_rng_backend(
            aiperf_core::rng::RuntimeRngBackend::Python,
            || {
                let tokenizer = SparseTopupTokenizer;
                let topup_pool = [4_u32, 5];
                for seed in 0..16 {
                    let mut generator =
                        CorpusPromptGeneratorFactory::random_with_style(RandomCorpusStyle::Vllm)
                            .create(&tokenizer, RngRoot::new(Some(seed)))
                            .unwrap();
                    let first = generator.generate(4, &[], 1).unwrap();
                    let second = generator.generate(4, &[], 1).unwrap();

                    let mut replica: ConfiguredRandomGenerator =
                        RngRoot::new(Some(seed)).derive_generator(DATASET_PROMPT_CORPUS);
                    let mut expected = Vec::new();
                    for _ in 0..2 {
                        // Window offset over the one-token style pool `[0]`.
                        let _ = replica.integers(0, 1);
                        let mut tokens = vec![0_u32; 4];
                        loop {
                            let text = tokenizer.decode(&tokens).unwrap();
                            tokens = tokenizer.encode(&text).unwrap();
                            if tokens.len() == 4 {
                                break;
                            }
                            if tokens.len() > 4 {
                                tokens.truncate(4);
                            } else {
                                let missing = 4 - tokens.len();
                                tokens.extend(
                                    replica
                                        .integers_batch(0, topup_pool.len() as i64, missing)
                                        .into_iter()
                                        .map(|index| topup_pool[index as usize]),
                                );
                            }
                        }
                        expected.push(tokens);
                    }
                    assert_eq!(
                        [first.tokens, second.tokens],
                        [expected[0].clone(), expected[1].clone()],
                        "seed {seed}: top-up must continue the offset (numpy) stream"
                    );
                }
            },
        );
    }

    // Oracle parity for the RANDOM corpus: `generate_prompt(num_tokens=0,
    // prefix_tokens=[...])` samples unconditionally, and the RANDOM branch of
    // `_sample_tokens` advances the offset index and request
    // ordinal even when the body is empty. The
    // raw-token-ids path shares the generator's stream with the text path, so
    // a zero-length raw body must consume exactly one such draw.
    #[test]
    fn random_zero_length_raw_body_consumes_one_offset_draw() {
        let tokenizer = DenseIdentityTokenizer;
        // Vllm style over the dense allowed pool [0..9]: with preseeded
        // offsets, body token j is pool[(offset + ordinal + j) % 9], so the
        // expectations below are pinned arithmetic with no RNG involvement.
        let fresh = || {
            CorpusPromptGeneratorFactory::random_reference(
                RandomCorpusStyle::Vllm,
                Arc::from([2_usize, 5, 7]),
            )
            .create(&tokenizer, RngRoot::new(Some(42)))
            .unwrap()
        };
        let mut prefixed = fresh();
        let mut reference = fresh();
        let mut control = fresh();

        // The zero-length raw body returns the prefix verbatim...
        let prefix = [3u32, 4];
        let ids = prefixed.generate_token_ids_with_prefix(0, &prefix).unwrap();
        assert_eq!(ids, prefix);

        // ...and consumes exactly one draw: the stream continues as if one
        // explicit one-token body had been drawn (offset 2, ordinal 0), so
        // both generators draw the next body at offset 5, ordinal 1.
        assert_eq!(reference.generate_token_ids(1, &[], 1).unwrap(), [2]);
        let expected_next_body = vec![6, 7, 8, 0];
        assert_eq!(
            reference.generate_token_ids(4, &[], 1).unwrap(),
            expected_next_body
        );
        assert_eq!(
            prefixed.generate_token_ids(4, &[], 1).unwrap(),
            expected_next_body
        );
        // A generator whose first draw is the body itself (offset 2,
        // ordinal 0) diverges; that is the zero-skipping default's stream.
        assert_eq!(
            control.generate_token_ids(4, &[], 1).unwrap(),
            vec![2, 3, 4, 5]
        );

        // The text path consumes the same single draw for a zero-length body,
        // keeping raw and text sessions stream-aligned within one generator.
        let mut text_path = fresh();
        let prompt = text_path.generate_with_prefix(0, &prefix).unwrap();
        assert_eq!(prompt.tokens, prefix);
        assert_eq!(
            text_path.generate_token_ids(4, &[], 1).unwrap(),
            expected_next_body
        );
    }

    // The raw path rejects an empty prompt with no prefix before drawing,
    // matching the oracle's `ValueError` precedence and the text path, so a
    // rejected call leaves the stream untouched.
    #[test]
    fn random_zero_length_raw_body_without_prefix_errors_without_drawing() {
        let tokenizer = DenseIdentityTokenizer;
        let fresh = || {
            CorpusPromptGeneratorFactory::random_reference(
                RandomCorpusStyle::Vllm,
                Arc::from([2_usize, 5, 7]),
            )
            .create(&tokenizer, RngRoot::new(Some(42)))
            .unwrap()
        };
        let mut rejected = fresh();
        let mut control = fresh();

        assert!(rejected.generate_token_ids_with_prefix(0, &[]).is_err());
        let expected_first_body = vec![2, 3, 4, 5];
        assert_eq!(
            rejected.generate_token_ids(4, &[], 1).unwrap(),
            expected_first_body
        );
        assert_eq!(
            control.generate_token_ids(4, &[], 1).unwrap(),
            expected_first_body
        );
    }

    // Oracle parity: `generate_prompt(num_tokens=0, prefix_tokens=[...])`
    // calls `_sample_tokens(0)`, which draws one `randrange` from the corpus
    // stream and returns an empty slice; the hash-block helper
    // `sample_tokens_from_corpus` draws unconditionally as well. A zero-length
    // corpus draw must therefore consume exactly one draw so the shared stream
    // stays aligned with the oracle for every subsequent prompt.
    #[test]
    fn zero_length_body_consumes_one_corpus_draw() {
        let tokenizer = DenseIdentityTokenizer;
        let corpus: Arc<[u32]> = (0..16u32).collect::<Vec<_>>().into();
        let prefix = [3u32, 4];
        // Seed 42 is pinned because its first two derived corpus draws differ
        // (10 then 4), which keeps the zero-vs-one-draw control meaningful.
        let fresh = || {
            CorpusPromptGenerator::from_corpus_tokens(
                corpus.clone(),
                &tokenizer,
                RngRoot::new(Some(42)),
                DATASET_PROMPT_CORPUS,
            )
            .unwrap()
        };
        let mut prefixed = fresh();
        let mut reference = fresh();
        let mut control = fresh();

        // The zero-length prefix call returns the prefix verbatim...
        let prompt = prefixed.generate_with_prefix(0, &prefix).unwrap();
        assert_eq!(prompt.tokens, prefix);

        // ...and consumes exactly one corpus draw: the following body matches
        // a generator that made one explicit draw first...
        let _consumed = reference.sample_tokens(1).unwrap();
        let prefixed_body = prefixed.generate_token_ids(5, &[], 1).unwrap();
        assert_eq!(
            prefixed_body,
            reference.generate_token_ids(5, &[], 1).unwrap()
        );
        // ...and not a generator whose first draw is the body itself.
        assert_ne!(
            prefixed_body,
            control.generate_token_ids(5, &[], 1).unwrap()
        );
    }

    // The oracle raises `ValueError` for `num_tokens == 0` without a prefix
    // before touching the corpus stream; the native path must reject the
    // same input without consuming a draw.
    #[test]
    fn zero_length_body_without_prefix_errors_without_drawing() {
        let tokenizer = DenseIdentityTokenizer;
        let corpus: Arc<[u32]> = (0..16u32).collect::<Vec<_>>().into();
        let fresh = || {
            CorpusPromptGenerator::from_corpus_tokens(
                corpus.clone(),
                &tokenizer,
                RngRoot::new(Some(42)),
                DATASET_PROMPT_CORPUS,
            )
            .unwrap()
        };
        let mut rejected = fresh();
        let mut control = fresh();

        assert!(rejected.generate_with_prefix(0, &[]).is_err());
        assert_eq!(
            rejected.generate_token_ids(5, &[], 1).unwrap(),
            control.generate_token_ids(5, &[], 1).unwrap()
        );
    }

    // The raw-token-ids path shares the generator's corpus stream with the
    // text path, so a zero-length raw body must consume the same single draw
    // the oracle's `_sample_tokens(0)` performs.
    #[test]
    fn zero_length_raw_body_consumes_one_corpus_draw() {
        let tokenizer = DenseIdentityTokenizer;
        let corpus: Arc<[u32]> = (0..16u32).collect::<Vec<_>>().into();
        let prefix = [3u32, 4];
        // Seed 42 is pinned because its first two derived corpus draws differ
        // (10 then 4), which keeps the zero-vs-one-draw control meaningful.
        let fresh = || {
            CorpusPromptGenerator::from_corpus_tokens(
                corpus.clone(),
                &tokenizer,
                RngRoot::new(Some(42)),
                DATASET_PROMPT_CORPUS,
            )
            .unwrap()
        };
        let mut prefixed = fresh();
        let mut reference = fresh();
        let mut control = fresh();

        let ids = prefixed.generate_token_ids_with_prefix(0, &prefix).unwrap();
        assert_eq!(ids, prefix);

        let _consumed = reference.sample_tokens(1).unwrap();
        let prefixed_body = prefixed.generate_token_ids(5, &[], 1).unwrap();
        assert_eq!(
            prefixed_body,
            reference.generate_token_ids(5, &[], 1).unwrap()
        );
        assert_ne!(
            prefixed_body,
            control.generate_token_ids(5, &[], 1).unwrap()
        );
    }

    // The raw path rejects an empty prompt with no prefix before drawing,
    // matching the oracle's ValueError precedence and the text path.
    #[test]
    fn zero_length_raw_body_without_prefix_errors_without_drawing() {
        let tokenizer = DenseIdentityTokenizer;
        let corpus: Arc<[u32]> = (0..16u32).collect::<Vec<_>>().into();
        let fresh = || {
            CorpusPromptGenerator::from_corpus_tokens(
                corpus.clone(),
                &tokenizer,
                RngRoot::new(Some(42)),
                DATASET_PROMPT_CORPUS,
            )
            .unwrap()
        };
        let mut rejected = fresh();
        let mut control = fresh();

        assert!(rejected.generate_token_ids_with_prefix(0, &[]).is_err());
        assert_eq!(
            rejected.generate_token_ids(5, &[], 1).unwrap(),
            control.generate_token_ids(5, &[], 1).unwrap()
        );
    }

    #[test]
    fn custom_and_sonnet_factories_produce_distinct_corpora() {
        let tokenizer = TiktokenTokenizer::builtin();
        let custom = CorpusPromptGeneratorFactory::new("alpha beta gamma delta epsilon").unwrap();
        let sonnet = CorpusPromptGeneratorFactory::sonnet();
        let custom_prompt = custom
            .create(&tokenizer, RngRoot::new(Some(5)))
            .unwrap()
            .generate(4, &[], 1)
            .unwrap();
        let sonnet_prompt = sonnet
            .create(&tokenizer, RngRoot::new(Some(5)))
            .unwrap()
            .generate(4, &[], 1)
            .unwrap();
        assert_eq!(custom_prompt.tokens.len(), 4);
        assert_eq!(sonnet_prompt.tokens.len(), 4);
        assert_ne!(custom_prompt.tokens, sonnet_prompt.tokens);
    }

    #[test]
    fn empty_corpus_is_rejected() {
        assert!(CorpusPromptGeneratorFactory::new("   \n\t  ").is_err());
    }

    #[test]
    fn incompatible_hash_geometry_is_rejected() {
        let tokenizer = TiktokenTokenizer::builtin();
        let factory = CorpusPromptGeneratorFactory::default();
        let mut generator = factory.create(&tokenizer, RngRoot::new(Some(3))).unwrap();
        // num_tokens == (m - 1) * block_size implies a zero-length final
        // block, which the oracle rejects (the final block size must be
        // in (0, block_size]).
        let error = generator
            .generate(4, &[1, 2], 4)
            .expect_err("a zero-length final hash block is incompatible");
        assert!(
            error
                .to_string()
                .contains("input length 4, 2 hash ids, and block size 4 are incompatible"),
            "unexpected error: {error}"
        );
        // The oracle's actionable valid-range clause names the offending final
        // block size — here 4 - (2 - 1) * 4 == 0.
        assert!(
            error.to_string().contains(
                "the final hash block size 0 must be greater than 0 and less than or equal to 4"
            ),
            "the error must carry the oracle's valid-range clause: {error}"
        );
    }

    #[test]
    fn newline_separated_blocks_reject_size_one_and_allow_partials() {
        let tokenizer = TiktokenTokenizer::builtin();
        for factory in [
            CorpusPromptGeneratorFactory::sonnet(),
            CorpusPromptGeneratorFactory::coding(),
            CorpusPromptGeneratorFactory::random(),
        ] {
            let mut generator = factory.create(&tokenizer, RngRoot::new(Some(3))).unwrap();
            // Two size-one ids cannot cover a one-token prompt: partial-block
            // validation would reject this too, so it pins the oracle's guard
            // precedence rather than merely accepting a compatible hash shape.
            let error = generator
                .generate_token_ids(1, &[101, 102], 1)
                .expect_err("newline-only adjacent blocks must be rejected first");
            assert!(error.to_string().contains("block_size >= 2"), "{error}");

            let plain = generator.generate_token_ids(2, &[], 1).unwrap();
            assert_eq!(plain.len(), 2, "plain rows are exempt from the hash guard");
        }

        let mut deferred = CorpusPromptGeneratorFactory::sonnet()
            .create(&tokenizer, RngRoot::new(Some(3)))
            .unwrap();
        let error = deferred
            .plan_text_generation(1, &[101, 102], 1)
            .expect_err("parallel trace planning must apply the same guard first");
        assert!(error.to_string().contains("block_size >= 2"), "{error}");

        let separator = tokenizer.block_separation_token_id().unwrap().unwrap();
        let generated = deferred.generate(17, &[101, 102, 103], 8).unwrap();
        assert_eq!(generated.tokens.len(), 17);
        assert_eq!(generated.tokens[8], separator);
        assert_eq!(generated.tokens[16], separator);
        assert_eq!(generated.tokens[16], tokenizer.encode("\n").unwrap()[0]);
    }

    #[test]
    fn one_token_blocks_are_allowed_without_a_separator() {
        let tokenizer = DenseIdentityTokenizer;
        let mut generator = CorpusPromptGeneratorFactory::new("abcdefghij")
            .unwrap()
            .create(&tokenizer, RngRoot::new(Some(3)))
            .unwrap();
        assert_eq!(tokenizer.block_separation_token_id().unwrap(), None);
        let generated = generator.generate(2, &[101, 102], 1).unwrap();
        assert_eq!(generated.tokens.len(), 2);
    }

    #[test]
    fn undershot_hash_prefix_pads_the_tail_with_sampled_tokens() {
        // A hashed
        // prefix that undershoots num_tokens pads the un-hashed tail with
        // sampled tokens instead of failing. The cached blocks are drawn
        // first and unchanged, so the padded prompt's hashed prefix equals
        // the exact-tile prompt on the same seed.
        let tokenizer = TiktokenTokenizer::builtin();
        let factory = CorpusPromptGeneratorFactory::default();
        let mut padded = factory.create(&tokenizer, RngRoot::new(Some(3))).unwrap();
        let mut exact = factory.create(&tokenizer, RngRoot::new(Some(3))).unwrap();

        let padded_tokens = padded.generate_token_ids(10, &[1, 2], 4).unwrap();
        let exact_tokens = exact.generate_token_ids(8, &[1, 2], 4).unwrap();
        assert_eq!(padded_tokens.len(), 10);
        assert_eq!(&padded_tokens[..8], exact_tokens.as_slice());
    }

    #[test]
    fn random_undershot_hash_prefix_pads_the_tail() {
        // The random-corpus generator pads the same way (the tail
        // draws from the non-hash materialization stream, like the oracle's
        // `_sample_tokens`). Same seed and request reproduce the exact
        // output, and the padded prompt's hashed prefix equals the
        // exact-tile prompt on the same seed (cached hash blocks are drawn
        // first and unchanged) — the prefix-preservation pattern
        // `undershot_hash_prefix_pads_the_tail_with_sampled_tokens` pins
        // for the corpus generator.
        let tokenizer = DenseIdentityTokenizer;
        let fresh = || {
            CorpusPromptGeneratorFactory::random_with_style(RandomCorpusStyle::Vllm)
                .create(&tokenizer, RngRoot::new(Some(5)))
                .unwrap()
        };
        let mut padded = fresh();
        let mut padded_again = fresh();

        let padded_tokens = padded.generate_token_ids(10, &[1, 2], 4).unwrap();
        assert_eq!(padded_tokens.len(), 10);
        // Same seed, same request: identical output.
        assert_eq!(
            padded_again.generate_token_ids(10, &[1, 2], 4).unwrap(),
            padded_tokens
        );
        // The exact-length row through a fresh same-seed generator: the 8
        // hashed tokens match the padded prompt's prefix (the hash-block
        // cache is keyed by content, not by request sequence).
        let exact_tokens = fresh().generate_token_ids(8, &[1, 2], 4).unwrap();
        assert_eq!(exact_tokens.len(), 8);
        assert_eq!(&padded_tokens[..8], exact_tokens.as_slice());
        // The exact-length row as a SECOND request through the padded
        // generator itself: sequential requests do not disturb the cached
        // hash blocks, so the prefix is still reproduced.
        let sequential_tokens = padded.generate_token_ids(8, &[1, 2], 4).unwrap();
        assert_eq!(sequential_tokens, &padded_tokens[..8]);
    }

    #[test]
    fn corpus_eos_replacement_emits_only_decodable_ids() {
        use aiperf_core::tokenizers::TiktokenEncoding;

        for encoding in [
            TiktokenEncoding::O200kBase,
            TiktokenEncoding::O200kHarmony,
            TiktokenEncoding::Cl100kBase,
            TiktokenEncoding::P50kBase,
            TiktokenEncoding::P50kEdit,
            TiktokenEncoding::R50kBase,
        ] {
            let tokenizer = TiktokenTokenizer::new(encoding);
            let eos = tokenizer.eos_token_id().unwrap();
            for corpus in ["<|endoftext|>", "hello<|endoftext|>world"] {
                let encoded = tokenizer.encode(corpus).unwrap();
                assert!(encoded.contains(&eos));
                let factory = CorpusPromptGeneratorFactory::new(corpus).unwrap();
                let prepared = factory.prepare(&tokenizer).unwrap();
                for source in [&factory as &dyn PromptGeneratorFactory, &prepared] {
                    let mut generator = source.create(&tokenizer, RngRoot::new(Some(3))).unwrap();
                    let raw = generator
                        .generate_token_ids(encoded.len() * 2, &[], 1)
                        .unwrap();
                    assert_eq!(raw.len(), encoded.len() * 2);
                    assert!(!raw.contains(&eos), "{encoding}: {raw:?}");
                    tokenizer.decode_lossy(&raw).unwrap();

                    let hashed = generator.generate_token_ids(8, &[1, 2], 4).unwrap();
                    assert!(!hashed.contains(&eos), "{encoding}: {hashed:?}");
                    tokenizer.decode_lossy(&hashed).unwrap();
                    let repeated = generator.generate_token_ids(8, &[1, 2], 4).unwrap();
                    assert_eq!(hashed, repeated);

                    let prefix = generator.generate_prefix_token_ids(4).unwrap();
                    assert_eq!(prefix.len(), 4);
                    assert!(!prefix.contains(&eos), "{encoding}: {prefix:?}");
                    tokenizer.decode_lossy(&prefix).unwrap();
                    for body_tokens in [0, 4] {
                        let combined = generator
                            .generate_token_ids_with_prefix(body_tokens, &prefix)
                            .unwrap();
                        assert_eq!(combined.len(), prefix.len() + body_tokens);
                        assert_eq!(&combined[..prefix.len()], &prefix);
                        assert!(!combined.contains(&eos), "{encoding}: {combined:?}");
                        tokenizer.decode_lossy(&combined).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn corpus_without_non_eos_encoded_replacement_fails_closed() {
        let tokenizer = DenseIdentityTokenizer;
        let factory = CorpusPromptGeneratorFactory::new("j").unwrap();
        let mut generator = factory.create(&tokenizer, RngRoot::new(Some(3))).unwrap();
        // Corpus encodes to EOS; encoding the fallback space is unsupported.
        let error = generator.generate_token_ids(4, &[], 1).unwrap_err();
        assert!(matches!(error, DatasetError::Tokenizer(_)), "{error}");

        struct EosOnlyFallbackTokenizer {
            is_empty_space: bool,
        }

        impl TextTokenizer for EosOnlyFallbackTokenizer {
            fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
                if text == " " && self.is_empty_space {
                    Ok(Vec::new())
                } else {
                    Ok(vec![9])
                }
            }

            fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
                panic!("raw EOS replacement must not decode")
            }

            fn bos_token_id(&self) -> Option<u32> {
                None
            }

            fn eos_token_id(&self) -> Option<u32> {
                Some(9)
            }

            fn name(&self) -> &str {
                "eos-only-fallback"
            }
        }

        for is_empty_space in [false, true] {
            let tokenizer = EosOnlyFallbackTokenizer { is_empty_space };
            let mut generator = factory.create(&tokenizer, RngRoot::new(Some(3))).unwrap();
            let error = generator.generate_token_ids(4, &[], 1).unwrap_err();
            assert!(
                matches!(error, DatasetError::Tokenizer(ref detail)
                    if detail.contains("has no valid non-EOS token for synthetic raw input")),
                "{error}"
            );
            let error = generator.generate_prefix_token_ids(4).unwrap_err();
            assert!(matches!(error, DatasetError::Tokenizer(_)), "{error}");
        }
    }

    #[test]
    fn raw_token_generation_skips_decode_and_replaces_eos() {
        use aiperf_core::tokenizers::NoDecodeTokenizer;

        let tokenizer = NoDecodeTokenizer;
        let factory = CorpusPromptGeneratorFactory::new("fixture").unwrap();
        let mut generator = factory.create(&tokenizer, RngRoot::new(Some(3))).unwrap();
        let token_ids = generator.generate_token_ids(8, &[1, 2], 4).unwrap();

        assert_eq!(token_ids.len(), 8);
        assert!(!token_ids.contains(&9));
        let prefix = generator.generate_prefix_token_ids(4).unwrap();
        assert_eq!(prefix.len(), 4);
        assert!(!prefix.contains(&9));
        let combined = generator
            .generate_token_ids_with_prefix(4, &prefix)
            .unwrap();
        assert_eq!(combined.len(), 8);
        assert!(!combined.contains(&9));
    }
}
