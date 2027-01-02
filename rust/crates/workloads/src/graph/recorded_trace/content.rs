// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Recorded-trace content synthesis for corpus-backed and random prompt corpora.
//!
//! `coding`/`sonnet` replay the existing byte-exact corpus-window scheme: each
//! KV block uses a per-block CPython MT19937 seeded from
//! `sha256(f"{corpus_child_seed}:{trace_id}:{hash_id}")[:8]`, draws a start
//! offset via `randrange(corpus_len)`, and takes `corpus[start..]` (wrapping)
//! for the full `block_size`. The block-separation token seam exists but is
//! driven `None` by every recorded compiler, so no slot is consumed.
//! `random` instead samples deterministic non-EOS token IDs directly from the
//! tokenizer vocabulary under the same hash-scoped seed.
//!
//! Truncating a full `block_size` realization to a message's partial-tail length
//! remains prefix-stable: for one `(scope, hash)` pair, a shorter request is
//! always a prefix of the longer one.

use rustc_hash::{FxHashMap, FxHashSet};
use sha2::{Digest, Sha256};
use std::sync::Arc;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::rng::{
    PythonMt19937, PythonRandomGenerator, RustRandomGenerator, derive_seed_u64, namespace,
};

use super::BlockHash;

use super::{PromptCorpus, RecordedTraceError};

/// Name of the environment variable that opts a recorded trace's corpus
/// content synthesis out of byte-exact Python parity.
///
/// @env type: presence
/// @env default: unset (byte-exact Python parity enabled)
/// @env description: Presence-only opt-out of byte-exact Python parity for recorded-trace corpus content synthesis: any set value (including empty) derives the block window offset from a BLAKE3 digest instead of a per-block CPython MT19937 draw, trading Python byte parity for less per-block work while keeping window length, prefix sharing, token counts, and graph structure identical.
const WEKA_FAST_CONTENT_ENV: &str = "AIPERF_WEKA_FAST_CONTENT";

/// Reads [`WEKA_FAST_CONTENT_ENV`] without caching, so unit tests can exercise
/// the presence check directly.
fn weka_fast_content_requested() -> bool {
    aiperf_core::env::read_raw_os(WEKA_FAST_CONTENT_ENV).is_some()
}

/// Miss count at which [`CorpusContentSynthesizer::block_tokens`] switches its
/// block deduplication from a linear scan to a set.
///
/// The scan costs `O(missing²)` comparisons across a call, so it only pays for
/// itself while the miss list is short. Below this bound the scan is cheaper
/// than hashing a set; above it a set is strictly cheaper. Keeping the scan for
/// short lists also keeps the common small message allocation-free.
const MISSING_SET_THRESHOLD: usize = 64;

/// Content extension seam consumed by the shared trie lowerer.
pub trait RecordedContentSynthesizer {
    /// Decode full cache blocks in order under a local or global hash namespace.
    fn block_tokens(
        &mut self,
        hashes: &[BlockHash],
        block_size: usize,
        trace_scope: Option<&str>,
    ) -> Result<Vec<u32>, RecordedTraceError>;

    /// Sample exactly `count` deterministic partial-tail tokens, wrapping as needed.
    fn tail_tokens(&self, count: usize, seed: &str) -> Vec<u32>;

    /// Decode exact token IDs through the selected run tokenizer.
    fn decode(&self, tokens: &[u32]) -> Result<String, RecordedTraceError>;

    /// The exact message list for `node_id`, replacing the block-derived one.
    ///
    /// A content source that carries the prompt out of band (token-ID content,
    /// whose real prompt rides in a request-body field) supplies the messages
    /// the wire shows instead. `None`, the default, keeps the block-derived
    /// messages.
    fn message_override(&mut self, _node_id: &str) -> Option<Vec<OverrideMessage>> {
        None
    }

    /// Fork an independent synthesizer over the same immutable shared state for
    /// a rayon fan-out.
    ///
    /// Each fork owns a private block cache and dedup scratch. The cache memoizes
    /// a per-block pure function — a block's window is derived from
    /// `sha256("{hash_seed}:{scope}:{hash}")` with no cross-block state — so a
    /// forked synthesizer produces byte-identical output to a shared one
    /// regardless of which thread samples which block or in what order.
    ///
    /// `None` (the default) means the implementation cannot be forked; the
    /// caller keeps the serial path.
    fn fork_for_thread(&self) -> Option<Box<dyn RecordedContentSynthesizer + Send + '_>> {
        None
    }
}

/// Assemble one message's token run from its block hashes.
///
/// The single implementation of the block-run rule: concatenate each block's
/// full realization, truncated to its recorded length when the caller supplies
/// one. Shared by the serial [`intern_block_message`] path and the parallel
/// content pre-pass so both produce identical tokens.
///
/// [`intern_block_message`]: crate::graph::recorded_trace::trie::intern_block_message
pub fn assemble_message_tokens(
    content: &mut dyn RecordedContentSynthesizer,
    hashes: &[BlockHash],
    block_lens: Option<&[usize]>,
    block_size: usize,
    hash_scope: Option<&str>,
) -> Result<Vec<u32>, RecordedTraceError> {
    let full = content.block_tokens(hashes, block_size, hash_scope)?;
    let exact_run = full.len() == hashes.len().saturating_mul(block_size);
    // When no block is truncated the run *is* the message, so adopt it rather
    // than copying every token into a second full-message buffer. Weka and
    // Dynamo both supply `block_lens: None`, so this is the common case and the
    // copy would otherwise double assembly scratch for every interned message.
    let truncated = block_lens.is_some_and(|lens| lens.iter().any(|&len| len < block_size));
    Ok(if exact_run && !truncated {
        full
    } else if exact_run && block_lens.is_some_and(|lens| truncates_only_the_tail(lens, block_size))
    {
        // Every block but the last is full, so the truncated run is exactly the
        // prefix `full[..Σ lens]`: shorten the buffer we already own instead of
        // copying every token into a second full-message allocation.
        //
        // `aiperf.trace.v1` records one partial tail per segment and a message is
        // one segment, so this is the common truncated case.
        let mut full = full;
        full.truncate(block_lens.map_or(0, |lens| lens.iter().sum()));
        full
    } else if exact_run {
        let mut tokens = Vec::with_capacity(block_lens.map_or(0, |lens| lens.iter().sum()));
        for (index, _) in hashes.iter().enumerate() {
            let len = block_lens
                .map_or(block_size, |lens| lens[index])
                .min(block_size);
            let start = index * block_size;
            tokens.extend_from_slice(&full[start..start + len]);
        }
        tokens
    } else {
        // A synthesizer that does not return exactly one `block_size` window per
        // hash keeps the per-block contract, including its own truncation.
        let mut tokens = Vec::with_capacity(block_lens.map_or(0, |lens| lens.iter().sum()));
        for (index, hash) in hashes.iter().enumerate() {
            let block = content.block_tokens(std::slice::from_ref(hash), block_size, hash_scope)?;
            let len = block_lens
                .map_or(block_size, |lens| lens[index])
                .min(block.len());
            tokens.extend_from_slice(&block[..len]);
        }
        tokens
    })
}

/// Whether `block_lens` cuts only the tail of a full run.
///
/// True when every block but the last contributes its full `block_size` and the
/// last contributes at most that many. The truncated run is then the prefix
/// `full[..Σ block_lens]` of the untruncated run, so it can be produced by
/// shortening that buffer rather than rebuilding it block by block.
fn truncates_only_the_tail(block_lens: &[usize], block_size: usize) -> bool {
    match block_lens.split_last() {
        Some((last, full_blocks)) => {
            *last <= block_size && full_blocks.iter().all(|&len| len == block_size)
        }
        None => true,
    }
}

/// One message a content source supplies in place of the block-derived ones.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverrideMessage {
    /// The message role recorded with the segment.
    pub role: String,
    /// The exact JSON message object bytes.
    pub wire: Vec<u8>,
    /// The authoritative token IDs the message accounts for.
    pub tokens: Vec<u32>,
}

/// Immutable corpus state shared across every per-trace synthesizer.
///
/// Tokenizing the corpus and deriving the hash seed is done once; the result is
/// `Send + Sync` (a token vector, a `u64`, an optional random-vocabulary config,
/// an `Option<u32>`, a `bool`, and a `Send + Sync`
/// tokenizer handle), so many [`CorpusContentSynthesizer`]s can borrow it
/// concurrently from a rayon fan-out — each owning its block cache and dedup scratch.
pub struct CorpusShared<'a> {
    tokenizer: TokenizerHandle<'a>,
    corpus: Vec<u32>,
    hash_seed: u64,
    random: Option<RandomContentConfig>,
    /// Block-separation token prepended to every block when a caller supplies
    /// one, consuming one slot of the window. Recorded compilers leave this
    /// `None`; the general synthesizer selects an ordinary newline.
    sep_token: Option<u32>,
    /// Draw the corpus window start with a CPython MT19937 exactly as the Python
    /// reference does, so reconstructed content is byte-identical to Python. This
    /// is the **default** (full byte parity). Seeding a fresh 624-word Mersenne
    /// state per block is measurable but not the bottleneck, so the parity path
    /// stays on unless `AIPERF_WEKA_FAST_CONTENT` opts into deriving the offset
    /// directly from a BLAKE3 digest instead — that keeps window length, prefix
    /// sharing, token counts, and graph structure identical but changes only the
    /// exact filler bytes, trading Python byte parity for a little less work.
    python_parity: bool,
}

/// How a [`CorpusShared`] reaches the tokenizer it synthesizes against.
///
/// The sequential compilers borrow a tokenizer that outlives their own call, so
/// they hold a plain reference. A long-lived source that outlives the call that
/// built it — the lazily planned `generated_agent` stream, which plans and
/// lowers trees for the whole phase — must own one instead. Both forms deref to
/// the same trait object, so no synthesis path branches on which it holds.
enum TokenizerHandle<'a> {
    Borrowed(&'a dyn TextTokenizer),
    Owned(Arc<dyn TextTokenizer>),
}

impl<'a> std::ops::Deref for TokenizerHandle<'a> {
    type Target = dyn TextTokenizer + 'a;

    fn deref(&self) -> &(dyn TextTokenizer + 'a) {
        match self {
            Self::Borrowed(tokenizer) => *tokenizer,
            Self::Owned(tokenizer) => &**tokenizer,
        }
    }
}

#[derive(Clone)]
struct RandomContentConfig {
    allowed_token_ids: Option<Arc<[u32]>>,
    vocab_size: Option<u32>,
    eos_token_id: Option<u32>,
    replacement_token: u32,
}

impl<'a> CorpusShared<'a> {
    /// Tokenize the corpus and derive the hash seed exactly once.
    pub fn new(
        tokenizer: &'a dyn TextTokenizer,
        corpus: PromptCorpus,
        root_seed: u64,
    ) -> Result<Self, RecordedTraceError> {
        Self::build(TokenizerHandle::Borrowed(tokenizer), corpus, root_seed)
    }

    /// Build the corpus state for an owner that outlives the call that built it.
    ///
    /// Identical synthesis to [`Self::new`]; the tokenizer is held by `Arc`
    /// rather than borrowed, so the result is `'static` and can be stored in a
    /// source that lowers many trees over the life of a phase. Building this
    /// once and handing out a fresh [`CorpusContentSynthesizer`] per tree is
    /// what keeps the corpus tokenization and the seed-dependent procedural
    /// corpus build off the per-tree path.
    pub fn new_owned(
        tokenizer: Arc<dyn TextTokenizer>,
        corpus: PromptCorpus,
        root_seed: u64,
    ) -> Result<CorpusShared<'static>, RecordedTraceError> {
        CorpusShared::build(TokenizerHandle::Owned(tokenizer), corpus, root_seed)
    }

    /// Tokenize the corpus and derive the hash seed exactly once.
    fn build(
        tokenizer: TokenizerHandle<'a>,
        corpus: PromptCorpus,
        root_seed: u64,
    ) -> Result<Self, RecordedTraceError> {
        let (tokens, hash_namespace, random) = match corpus {
            PromptCorpus::Sonnet => (
                crate::dataset::synthesis::corpus::tokenize_sonnet_corpus(&*tokenizer)
                    .map_err(|error| RecordedTraceError(error.to_string()))?,
                namespace::DATASET_PROMPT_CORPUS,
                None,
            ),
            PromptCorpus::Coding => (
                crate::dataset::synthesis::coding::build_coding_corpus(&*tokenizer, root_seed)
                    .map_err(|error| RecordedTraceError(error.to_string()))?,
                namespace::DATASET_CODING_CONTENT_CORPUS,
                None,
            ),
            PromptCorpus::Random => {
                let allowed_token_ids = tokenizer.allowed_random_token_ids();
                if allowed_token_ids
                    .as_ref()
                    .is_some_and(|tokens| tokens.is_empty())
                {
                    return Err(RecordedTraceError(format!(
                        "tokenizer {:?} exposes no allowed token ids for recorded random prompts",
                        tokenizer.name()
                    )));
                }
                let vocab_size = tokenizer.vocab_size().filter(|size| *size > 0);
                if allowed_token_ids.is_none() && vocab_size.is_none() {
                    return Err(RecordedTraceError(format!(
                        "tokenizer {:?} does not expose a usable vocabulary for recorded random prompts",
                        tokenizer.name()
                    )));
                }
                let eos_token_id = tokenizer
                    .eos_token_id()
                    .filter(|eos| vocab_size.is_none_or(|size| *eos < size));
                let replacement_token = allowed_token_ids
                    .as_deref()
                    .into_iter()
                    .flatten()
                    .copied()
                    .chain(vocab_size.iter().copied().flat_map(|size| 0..size))
                    .find(|token| Some(*token) != eos_token_id)
                    .ok_or_else(|| {
                        RecordedTraceError(format!(
                            "tokenizer {:?} has no valid non-EOS token for recorded random prompts",
                            tokenizer.name()
                        ))
                    })?;
                (
                    Vec::new(),
                    namespace::DATASET_PROMPT_CORPUS,
                    Some(RandomContentConfig {
                        allowed_token_ids,
                        vocab_size,
                        eos_token_id,
                        replacement_token,
                    }),
                )
            }
        };
        if random.is_none() && tokens.is_empty() {
            return Err(RecordedTraceError(
                "recorded content corpus tokenized to an empty sequence".into(),
            ));
        }
        Ok(Self {
            tokenizer,
            corpus: tokens,
            // Hash synthesis uses the SHA-256-derived corpus child seed, not
            // the BLAKE3 RngRoot algebra.
            hash_seed: PythonRandomGenerator::derive_child_seed(root_seed, hash_namespace),
            random,
            // WEKA per-turn windows carry no block
            // separator: each block is a full `block_size`-token window (verified
            // against the real sent prompt — the reconstruction is byte-exact only
            // with no sep, whereas a BOS-consuming window is one token short per
            // block). `sample_block` keeps the sep seam for the tested
            // `sample_tokens_from_corpus` contract, but the weka path drives it None.
            sep_token: None,
            // Byte parity with Python by default; opt out for a little more speed.
            python_parity: !weka_fast_content_requested(),
        })
    }

    /// Open a fresh per-trace synthesizer with an empty block cache. The block
    /// cache is a pure memoization keyed by `(scope, hash, block_size)`, so a
    /// per-trace instance produces byte-identical output to a shared one — it
    /// merely rebuilds the cache privately, which is what makes the fan-out safe.
    pub fn synthesizer(&self) -> CorpusContentSynthesizer<'_> {
        CorpusContentSynthesizer {
            shared: self,
            blocks: FxHashMap::default(),
            missing_seen: FxHashSet::default(),
        }
    }
}

/// Corpus-backed implementation shared by WEKA and Dynamo.
pub struct CorpusContentSynthesizer<'a> {
    shared: &'a CorpusShared<'a>,
    // Two-level so a cache-hit probe on the lowering hot path allocates nothing:
    // the scope `String` is owned only once per newly seen scope, and per-block
    // lookups key off the `Copy` `(hash, block_size)` tuple.
    blocks: FxHashMap<String, FxHashMap<(BlockHash, usize), Vec<u32>>>,
    // Deduplication set for one `block_tokens` call's miss list. It is cleared
    // (capacity retained) at the start of every call, so the dedup scope stays
    // exactly one call. A synthesizer can outlive many calls; the table grows
    // on new record-high miss lists and retains that high-water capacity for
    // the synthesizer's lifetime. Short calls still use the linear scan.
    missing_seen: FxHashSet<BlockHash>,
}

impl<'a> CorpusContentSynthesizer<'a> {
    /// Build a self-contained synthesizer that owns its corpus (sequential path).
    pub fn build_owned(
        tokenizer: &'a dyn TextTokenizer,
        corpus: PromptCorpus,
        root_seed: u64,
    ) -> Result<OwnedCorpusContentSynthesizer<'a>, RecordedTraceError> {
        Ok(OwnedCorpusContentSynthesizer {
            shared: CorpusShared::new(tokenizer, corpus, root_seed)?,
        })
    }
}

/// Owning wrapper for callers that build and drive one synthesizer inline.
///
/// It holds the [`CorpusShared`] and hands out a borrowing
/// [`CorpusContentSynthesizer`] via [`Self::as_synthesizer`], keeping the single
/// self-contained construction ergonomic for the sequential Dynamo and
/// `aiperf_trace` paths while the shared corpus stays borrow-friendly for WEKA.
pub struct OwnedCorpusContentSynthesizer<'a> {
    shared: CorpusShared<'a>,
}

impl<'a> OwnedCorpusContentSynthesizer<'a> {
    /// Borrow a fresh per-instance synthesizer over the owned corpus.
    pub fn as_synthesizer(&self) -> CorpusContentSynthesizer<'_> {
        self.shared.synthesizer()
    }
}

impl RecordedContentSynthesizer for CorpusContentSynthesizer<'_> {
    fn block_tokens(
        &mut self,
        hashes: &[BlockHash],
        block_size: usize,
        trace_scope: Option<&str>,
    ) -> Result<Vec<u32>, RecordedTraceError> {
        let shared = self.shared;
        let scope = trace_scope.unwrap_or_default();
        // Own the scope string at most once per newly seen scope; subsequent
        // probes borrow it via `&str` and never re-allocate.
        if !self.blocks.contains_key(scope) {
            self.blocks.insert(scope.to_string(), FxHashMap::default());
        }
        // Resolve the scope's block cache once for the whole call. Indexing
        // `self.blocks[scope]` per block re-hashes the scope `String` on every
        // iteration, which is pure overhead on a message with hundreds of
        // blocks.
        #[expect(
            clippy::expect_used,
            reason = "invariant: the scope's cache is inserted just above when absent"
        )]
        let cache = self.blocks.get_mut(scope).expect("scope cache present");
        let mut out = Vec::with_capacity(hashes.len().saturating_mul(block_size));
        // Sample every block this call has not cached yet in one batch. The
        // corpus-parity path derives one independent CPython MT seed per block,
        // and seeding those together interleaves their serial recurrences
        // instead of paying each one's latency in turn. The random and
        // fast-content paths are already cheap per block and keep the plain
        // loop.
        //
        // Deduplication starts as a linear scan over `missing` and promotes to a
        // set once the list is long enough for the scan to be quadratic in the
        // block count. The scan stays in charge for short lists, where it is
        // cheaper than the set's hashing. The set itself is owned by the
        // synthesizer and reused across calls: clearing it here keeps the dedup
        // scope exactly this call while retaining the high-water table capacity.
        self.missing_seen.clear();
        let mut missing: Vec<BlockHash> = Vec::new();
        for &hash in hashes {
            if cache.contains_key(&(hash, block_size)) {
                continue;
            }
            if missing.len() >= MISSING_SET_THRESHOLD {
                if self.missing_seen.insert(hash) {
                    missing.push(hash);
                }
            } else if !missing.contains(&hash) {
                missing.push(hash);
                if missing.len() >= MISSING_SET_THRESHOLD {
                    self.missing_seen.extend(missing.iter().copied());
                }
            }
        }
        if !missing.is_empty() {
            if shared.random.is_none() && shared.python_parity {
                let sampled = sample_blocks_corpus_batched(
                    &shared.corpus,
                    shared.hash_seed,
                    scope,
                    &missing,
                    block_size,
                    shared.sep_token,
                );
                for (hash, block) in missing.into_iter().zip(sampled) {
                    cache.insert((hash, block_size), block);
                }
            } else {
                for hash in missing {
                    let hash_str = hash.to_string();
                    let block = if let Some(random) = shared.random.clone() {
                        sample_random_block(
                            random,
                            shared.hash_seed,
                            scope,
                            &hash_str,
                            block_size,
                            shared.sep_token,
                        )
                    } else {
                        sample_block(
                            &shared.corpus,
                            shared.hash_seed,
                            scope,
                            &hash_str,
                            block_size,
                            shared.sep_token,
                            shared.python_parity,
                        )
                    };
                    cache.insert((hash, block_size), block);
                }
            }
        }
        for &hash in hashes {
            out.extend_from_slice(&cache[&(hash, block_size)]);
        }
        Ok(out)
    }

    fn tail_tokens(&self, count: usize, seed: &str) -> Vec<u32> {
        if count == 0 {
            return Vec::new();
        }
        if let Some(random) = self.shared.random.clone() {
            return sample_random_tail(random, self.shared.hash_seed, seed, count);
        }
        let corpus = &self.shared.corpus;
        let modulus = corpus.len().saturating_sub(count).max(1);
        let offset = (derive_seed_u64(seed) % modulus as u64) as usize;
        wrapping_window(corpus, offset, count)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, RecordedTraceError> {
        // Defensive: when a caller drives a block separator, it is a window
        // slot rather than sent text, so it is stripped before decode.
        // Unreachable while every recorded compiler leaves `sep_token` `None`.
        if let Some(sep) = self.shared.sep_token
            && tokens.contains(&sep)
        {
            let filtered: Vec<u32> = tokens.iter().copied().filter(|t| *t != sep).collect();
            return self
                .shared
                .tokenizer
                .decode_lossy(&filtered)
                .map_err(|error| RecordedTraceError(error.to_string()));
        }
        self.shared
            .tokenizer
            .decode_lossy(tokens)
            .map_err(|error| RecordedTraceError(error.to_string()))
    }

    fn fork_for_thread(&self) -> Option<Box<dyn RecordedContentSynthesizer + Send + '_>> {
        // `CorpusShared` is immutable and `Sync`; each fork owns a fresh block
        // cache and miss-dedup scratch, so neither mutable structure is shared.
        Some(Box::new(self.shared.synthesizer()))
    }
}

/// Draw one KV block's tokens.
///
/// With `python_parity` (the default), the window start reproduces the Python
/// reference byte for byte: seed a CPython MT from
/// `sha256(f"{hash_seed}:{scope}:{hash}")[:8]` (big-endian) and take
/// `randrange(corpus_len)`. Otherwise the start is derived
/// directly from a BLAKE3 digest of the same key (`blake3(...)[:8] % corpus_len`),
/// which avoids seeding a fresh 624-word Mersenne state per block. Both paths take
/// the same wrapping `window_len`-token window and optionally prepend `sep`, so
/// only the exact window offset — never the length, prefix sharing, or token
/// count — differs between them.
fn sample_block(
    corpus: &[u32],
    hash_seed: u64,
    scope: &str,
    hash: &str,
    block_size: usize,
    sep: Option<u32>,
    python_parity: bool,
) -> Vec<u32> {
    let start = if python_parity {
        let mut hasher = Sha256::new();
        hasher.update(format!("{hash_seed}:{scope}:{hash}").as_bytes());
        let digest = hasher.finalize();
        let mut low8 = [0u8; 8];
        low8.copy_from_slice(&digest[..8]);
        let seed = u64::from_be_bytes(low8);
        PythonMt19937::from_u64_seed(seed).randbelow(corpus.len() as u64) as usize
    } else {
        let digest = blake3::hash(format!("{hash_seed}:{scope}:{hash}").as_bytes());
        let &[b0, b1, b2, b3, b4, b5, b6, b7, ..] = digest.as_bytes();
        (u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]) % corpus.len() as u64) as usize
    };
    build_corpus_block(corpus, start, block_size, sep)
}

/// Sample the corpus window start for many blocks at once.
///
/// Byte-identical to [`sample_block`] with `python_parity`: the same
/// `sha256("{hash_seed}:{scope}:{hash}")` seed per block, the same
/// `randbelow(corpus.len())` draw, and the same wrapping window. Only the seed
/// text is written into one reused buffer instead of a fresh `format!` per
/// block, and the independent MT seeding recurrences are interleaved.
fn sample_blocks_corpus_batched(
    corpus: &[u32],
    hash_seed: u64,
    scope: &str,
    hashes: &[BlockHash],
    block_size: usize,
    sep: Option<u32>,
) -> Vec<Vec<u32>> {
    use std::fmt::Write as _;
    let mut seeds = Vec::with_capacity(hashes.len());
    let mut key = String::with_capacity(32);
    for hash in hashes {
        key.clear();
        // `Display` for the three components is what `format!` produced.
        let _ = write!(key, "{hash_seed}:{scope}:{hash}");
        let mut hasher = Sha256::new();
        hasher.update(key.as_bytes());
        let digest = hasher.finalize();
        let mut low8 = [0u8; 8];
        low8.copy_from_slice(&digest[..8]);
        seeds.push(u64::from_be_bytes(low8));
    }
    PythonMt19937::randbelow_batch(&seeds, corpus.len() as u64)
        .into_iter()
        .map(|start| build_corpus_block(corpus, start as usize, block_size, sep))
        .collect()
}

/// Build one block's token window from an already-drawn corpus start.
fn build_corpus_block(
    corpus: &[u32],
    start: usize,
    block_size: usize,
    sep: Option<u32>,
) -> Vec<u32> {
    let mut block = Vec::with_capacity(block_size);
    let mut window_len = block_size;
    if let Some(sep_token) = sep {
        block.push(sep_token);
        window_len = window_len.saturating_sub(1);
    }
    block.extend_from_slice(&wrapping_window(corpus, start, window_len));
    block
}

fn sample_random_block(
    config: RandomContentConfig,
    hash_seed: u64,
    scope: &str,
    hash: &str,
    block_size: usize,
    sep: Option<u32>,
) -> Vec<u32> {
    let mut block = Vec::with_capacity(block_size);
    let mut window_len = block_size;
    if let Some(sep_token) = sep {
        block.push(sep_token);
        window_len = window_len.saturating_sub(1);
    }
    let seed = derive_seed_u64(&format!("{hash_seed}:{scope}:{hash}"));
    let mut rng = RustRandomGenerator::from_seed(Some(seed));
    block.extend(sample_random_tokens(config, &mut rng, window_len));
    block
}

fn sample_random_tail(
    config: RandomContentConfig,
    hash_seed: u64,
    seed: &str,
    count: usize,
) -> Vec<u32> {
    let derived = derive_seed_u64(&format!("{hash_seed}:{seed}"));
    let mut rng = RustRandomGenerator::from_seed(Some(derived));
    sample_random_tokens(config, &mut rng, count)
}

#[expect(
    clippy::expect_used,
    reason = "invariant: recorded random content validates a non-empty vocabulary when no allowed-token list is set"
)]
fn sample_random_tokens(
    config: RandomContentConfig,
    rng: &mut RustRandomGenerator,
    count: usize,
) -> Vec<u32> {
    let mut tokens = Vec::with_capacity(count);
    for _ in 0..count {
        let sampled = rng
            .randrange_u64(
                0,
                config.allowed_token_ids.as_ref().map_or_else(
                    || {
                        u64::from(
                            config
                                .vocab_size
                                .expect("recorded random content validates a non-empty vocabulary"),
                        )
                    },
                    |tokens| tokens.len() as u64,
                ),
            )
            .expect("recorded random content validates a non-empty vocabulary");
        let sampled = config
            .allowed_token_ids
            .as_ref()
            .map_or(sampled as u32, |tokens| tokens[sampled as usize]);
        let token = if Some(sampled) == config.eos_token_id {
            config.replacement_token
        } else {
            sampled
        };
        tokens.push(token);
    }
    tokens
}

fn wrapping_window(corpus: &[u32], start: usize, count: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(count);
    let mut position = start;
    while out.len() < count {
        let available = corpus.len() - position;
        let take = available.min(count - out.len());
        out.extend_from_slice(&corpus[position..position + take]);
        position = 0;
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use aiperf_core::model::exchange::TextTokenizer;
    use aiperf_core::model::exchange::TokenizerError;
    use aiperf_core::model::exchange::TokenizerResult;
    use aiperf_core::tokenizers::TiktokenTokenizer;

    use super::*;

    #[derive(serde::Deserialize)]
    struct BlockCase {
        hash_id: u64,
        block_size: usize,
        sep: Option<u32>,
        tokens: Vec<u32>,
    }

    #[derive(serde::Deserialize)]
    struct BlockGolden {
        base_seed: u64,
        trace_id: String,
        pool_len: usize,
        blocks: Vec<BlockCase>,
    }

    #[test]
    fn per_block_window_matches_agentx_hash_id_sampling() {
        // The golden vectors cover HashIdRandomGenerator reseeding.
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/graph_recorded_trace/data/agentx_block_golden.json"
        );
        let raw = std::fs::read_to_string(path).expect("read agentx block golden");
        let golden: BlockGolden = serde_json::from_str(&raw).expect("parse agentx block golden");
        let corpus: Vec<u32> = (0..golden.pool_len as u32).collect();
        for case in &golden.blocks {
            let got = sample_block(
                &corpus,
                golden.base_seed,
                &golden.trace_id,
                &case.hash_id.to_string(),
                case.block_size,
                case.sep,
                // The golden vectors encode the exact CPython MT19937 draw.
                true,
            );
            assert_eq!(
                got, case.tokens,
                "hash_id {} block_size {} sep {:?}",
                case.hash_id, case.block_size, case.sep
            );
        }
    }

    #[test]
    fn batched_corpus_sampling_matches_serial_sample_block() {
        // Differential gate for the batched corpus path: it must reproduce the
        // serial per-block CPython MT draw byte for byte. Batching interleaves
        // independent seeding recurrences, so any cross-lane coupling or seed
        // drift would change a block's window start here.
        for corpus_len in [1usize, 3, 7, 1_000, 50_000] {
            let corpus: Vec<u32> = (0..corpus_len as u32)
                .map(|token| token.wrapping_mul(2_654_435_761))
                .collect();
            for hash_seed in [0u64, 42, 0x9E37_79B9_7F4A_7C15, u64::MAX] {
                for scope in ["", "trace-a", "a-longer-scope-name-0123456789"] {
                    // 21 hashes: two full eight-lane batches plus a tail, and a
                    // mix of signs and magnitudes.
                    let hashes: Vec<BlockHash> = (0..21)
                        .map(|index| {
                            let magnitude =
                                0x0123_4567_89AB_CDEF_i128.wrapping_mul(i128::from(index) + 1);
                            if index % 3 == 0 {
                                -magnitude
                            } else {
                                magnitude
                            }
                        })
                        .collect();
                    for block_size in [1usize, 16, 128] {
                        for sep in [None, Some(999u32)] {
                            let batched = sample_blocks_corpus_batched(
                                &corpus, hash_seed, scope, &hashes, block_size, sep,
                            );
                            let serial: Vec<Vec<u32>> = hashes
                                .iter()
                                .map(|hash| {
                                    sample_block(
                                        &corpus,
                                        hash_seed,
                                        scope,
                                        &hash.to_string(),
                                        block_size,
                                        sep,
                                        true,
                                    )
                                })
                                .collect();
                            assert_eq!(
                                batched, serial,
                                "corpus_len {corpus_len} hash_seed {hash_seed} \
                                 scope {scope:?} block_size {block_size} sep {sep:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn synthesizer_batched_blocks_match_serial_reference() {
        // End-to-end over the synthesizer's cache: a mixed, duplicated hash list
        // must equal the serial per-block reference, and a repeat call (all cache
        // hits) must return the same bytes.
        let tokenizer = TiktokenTokenizer::builtin();
        let owned =
            CorpusContentSynthesizer::build_owned(&tokenizer, PromptCorpus::Sonnet, 7).unwrap();
        let mut content = owned.as_synthesizer();
        let hashes: Vec<BlockHash> = vec![
            0,
            1,
            1,
            -1,
            42,
            i128::MAX,
            i128::MIN,
            0x0123_4567_89AB_CDEF,
            -0x0123_4567_89AB_CDEF,
        ];
        let scope = "trace-x";
        let block_size = 16;
        let got = content
            .block_tokens(&hashes, block_size, Some(scope))
            .unwrap();

        let hash_seed = content.shared.hash_seed;
        let mut expected = Vec::new();
        for hash in &hashes {
            expected.extend_from_slice(&sample_block(
                &content.shared.corpus,
                hash_seed,
                scope,
                &hash.to_string(),
                block_size,
                content.shared.sep_token,
                // The parity the synthesizer actually resolved, not a literal:
                // an ambient AIPERF_WEKA_FAST_CONTENT switches this build to the
                // BLAKE3 branch, and a hardcoded `true` would then compare
                // against the wrong reference.
                content.shared.python_parity,
            ));
        }
        assert_eq!(got, expected);
        assert_eq!(
            content
                .block_tokens(&hashes, block_size, Some(scope))
                .unwrap(),
            expected,
            "a fully cached repeat must return the same bytes"
        );
    }

    #[test]
    fn large_block_list_dedups_and_matches_serial_reference() {
        // Exercise the set-promotion dedup path: more than
        // `MISSING_SET_THRESHOLD` distinct misses plus repeated hashes in the
        // same call, which is the shape a long production message has. The
        // emitted bytes must stay identical to the serial per-block reference,
        // and a duplicate hash must contribute one sampled block, not two.
        let tokenizer = TiktokenTokenizer::builtin();
        let owned =
            CorpusContentSynthesizer::build_owned(&tokenizer, PromptCorpus::Sonnet, 11).unwrap();
        let mut content = owned.as_synthesizer();
        let scope = "long-message";
        let block_size = 16;
        let mut hashes: Vec<BlockHash> = Vec::new();
        for index in 0..512i128 {
            hashes.push(index);
            if index % 3 == 0 {
                hashes.push(index);
            }
        }
        assert!(hashes.len() > MISSING_SET_THRESHOLD * 2);
        let got = content
            .block_tokens(&hashes, block_size, Some(scope))
            .unwrap();

        let hash_seed = content.shared.hash_seed;
        let mut expected = Vec::new();
        for hash in &hashes {
            expected.extend_from_slice(&sample_block(
                &content.shared.corpus,
                hash_seed,
                scope,
                &hash.to_string(),
                block_size,
                content.shared.sep_token,
                content.shared.python_parity,
            ));
        }
        assert_eq!(got.len(), hashes.len() * block_size);
        assert_eq!(
            got, expected,
            "a long block list must match the serial reference"
        );
        assert_eq!(
            content
                .block_tokens(&hashes, block_size, Some(scope))
                .unwrap(),
            expected,
            "a fully cached repeat must return the same bytes"
        );
    }

    #[test]
    fn hoisted_missing_set_is_cleared_between_calls() {
        // The dedup set is owned by the synthesizer and reused across messages,
        // so it must be cleared per call: the dedup scope stays exactly one
        // `block_tokens` call, while the high-water table capacity is retained.
        let tokenizer = TiktokenTokenizer::builtin();
        let owned =
            CorpusContentSynthesizer::build_owned(&tokenizer, PromptCorpus::Sonnet, 13).unwrap();
        let mut content = owned.as_synthesizer();
        let block_size = 8;

        let first: Vec<BlockHash> = (0..256i128).collect();
        let first_out = content
            .block_tokens(&first, block_size, Some("scope-a"))
            .unwrap();
        assert!(!content.missing_seen.is_empty());
        let retained_capacity = content.missing_seen.capacity();
        assert!(retained_capacity > 0);

        // Overlap the old miss list under a fresh scope: stale membership would
        // suppress required samples after promotion, leaving missing cache keys.
        let second: Vec<BlockHash> = (0..256i128).chain(0..10i128).collect();
        let got = content
            .block_tokens(&second, block_size, Some("scope-b"))
            .unwrap();
        let hash_seed = content.shared.hash_seed;
        let mut expected = Vec::new();
        for hash in &second {
            expected.extend_from_slice(&sample_block(
                &content.shared.corpus,
                hash_seed,
                "scope-b",
                &hash.to_string(),
                block_size,
                content.shared.sep_token,
                content.shared.python_parity,
            ));
        }
        assert_eq!(got, expected);
        assert_eq!(first_out.len(), first.len() * block_size);

        // A short call after a long one must start from the linear scan again,
        // not from the previous call's primed set.
        content
            .block_tokens(&[7_i128], block_size, Some("scope-c"))
            .unwrap();
        assert_eq!(content.missing_seen.capacity(), retained_capacity);
        assert!(
            content.missing_seen.is_empty(),
            "the reused set must be cleared for a short call"
        );
    }

    #[test]
    fn blake3_hash_streams_preserve_global_and_trace_local_namespaces() {
        let tokenizer = TiktokenTokenizer::builtin();
        let owned =
            CorpusContentSynthesizer::build_owned(&tokenizer, PromptCorpus::Sonnet, 42).unwrap();
        let mut content = owned.as_synthesizer();
        let hash: BlockHash = "184467440737095516170".parse().unwrap();

        let global = content
            .block_tokens(std::slice::from_ref(&hash), 16, None)
            .unwrap();
        let global_again = content
            .block_tokens(std::slice::from_ref(&hash), 16, None)
            .unwrap();
        let local_a = content
            .block_tokens(std::slice::from_ref(&hash), 16, Some("trace-a"))
            .unwrap();
        let local_a_again = content
            .block_tokens(std::slice::from_ref(&hash), 16, Some("trace-a"))
            .unwrap();
        let local_b = content
            .block_tokens(std::slice::from_ref(&hash), 16, Some("trace-b"))
            .unwrap();

        assert_eq!(global, global_again);
        assert_eq!(local_a, local_a_again);
        assert_ne!(global, local_a);
        assert_ne!(local_a, local_b);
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
                Err(TokenizerError::Encode(format!(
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

    #[test]
    fn recorded_random_generation_respects_allowed_token_filter() {
        let tokenizer = AllowedOnlyTokenizer;
        let owned =
            CorpusContentSynthesizer::build_owned(&tokenizer, PromptCorpus::Random, 42).unwrap();
        let mut content = owned.as_synthesizer();

        let tokens = content.block_tokens(&[7_i128], 8, None).unwrap();
        assert_eq!(tokens, vec![1; 8]);

        let tail = content.tail_tokens(6, "tail-seed");
        assert_eq!(tail, vec![1; 6]);
    }

    #[test]
    fn corpus_tail_repeats_to_exact_requested_count() {
        let tokenizer = TiktokenTokenizer::builtin();
        let owned =
            CorpusContentSynthesizer::build_owned(&tokenizer, PromptCorpus::Coding, 42).unwrap();
        let content = owned.as_synthesizer();
        let short = content.tail_tokens(17, "short-tail");
        let oversized = content.tail_tokens(600_000, "oversized-tail");
        assert_eq!(short.len(), 17);
        assert_eq!(oversized.len(), 600_000);
        assert_eq!(oversized, content.tail_tokens(600_000, "oversized-tail"));
    }

    // `AIPERF_WEKA_FAST_CONTENT` is process-global and `CorpusShared::build`
    // reads it, so these tests set it only in a fresh child process. Mutating
    // it in the shared test process flips `python_parity` for any synthesizer
    // a parallel test builds meanwhile, whose serial reference then diverges.

    #[test]
    fn weka_fast_content_unset_keeps_python_parity() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::weka_fast_content_unset_keeps_python_parity"
            ),
            &[(WEKA_FAST_CONTENT_ENV, None)],
        ) {
            return;
        }
        assert!(!weka_fast_content_requested());
    }

    #[test]
    fn weka_fast_content_any_set_value_opts_out_of_parity() {
        let test = concat!(
            module_path!(),
            "::weka_fast_content_any_set_value_opts_out_of_parity"
        );
        for value in ["1", "true", "", "anything"] {
            if !aiperf_test_support::isolation::ran_in_child(
                test,
                &[(WEKA_FAST_CONTENT_ENV, Some(value))],
            ) {
                // Inside one child: the parent set exactly this child's value.
                assert!(
                    weka_fast_content_requested(),
                    "a set value must opt out of Python parity (presence-only check)"
                );
                return;
            }
        }
    }
}
