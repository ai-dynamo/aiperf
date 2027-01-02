// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Built-in and local-file tiktoken tokenizer implementations.

use std::collections::HashSet;
use std::fmt::{self, Display};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use base64::Engine as _;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use serde_json::Value;
use tiktoken_rs::{
    CoreBPE, cl100k_base_singleton, o200k_base_singleton, o200k_harmony_singleton,
    p50k_base_singleton, p50k_edit_singleton, r50k_base_singleton,
};
// tiktoken-rs 0.12's `CoreBPE::new` takes the workspace `rustc_hash` 2.x
// `FxHashMap` directly, so the local model loader builds its rank maps with the
// same hasher the dependency expects.
use rustc_hash::FxHashMap as TiktokenFxHashMap;

use crate::model::exchange::TextEncoder;
use crate::model::exchange::TextTokenizer;
use crate::model::exchange::TokenizerError;
use crate::model::exchange::TokenizerResult;
use crate::model::exchange::select_block_separation_token_id;
use crate::tokenizers::encoding_cache::BoundaryTextEncoder;
use crate::tokenizers::metadata::{MAX_TOKENIZER_FILE_BYTES, read_bounded};
use crate::tokenizers::tiktoken_fast::{AsciiSplit, FastBpe, WhitespaceSplit, ranks_from_core_bpe};

/// Supported built-in tiktoken encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TiktokenEncoding {
    /// GPT-4o / GPT-4.1 / GPT-5 family encoding and AIPerf's `builtin` default.
    O200kBase,
    /// GPT-OSS harmony encoding.
    O200kHarmony,
    /// GPT-4 / GPT-3.5 family encoding.
    Cl100kBase,
    /// Codex/text-davinci encoding.
    P50kBase,
    /// Edit-model encoding.
    P50kEdit,
    /// GPT-2 / GPT-3 encoding.
    R50kBase,
}

impl TiktokenEncoding {
    /// Canonical encoding name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::O200kBase => "o200k_base",
            Self::O200kHarmony => "o200k_harmony",
            Self::Cl100kBase => "cl100k_base",
            Self::P50kBase => "p50k_base",
            Self::P50kEdit => "p50k_edit",
            Self::R50kBase => "r50k_base",
        }
    }

    fn bpe(self) -> &'static CoreBPE {
        match self {
            Self::O200kBase => o200k_base_singleton(),
            Self::O200kHarmony => o200k_harmony_singleton(),
            Self::Cl100kBase => cl100k_base_singleton(),
            Self::P50kBase => p50k_base_singleton(),
            Self::P50kEdit => p50k_edit_singleton(),
            Self::R50kBase => r50k_base_singleton(),
        }
    }

    const fn vocab_size(self) -> u32 {
        match self {
            Self::O200kBase => 200_019,
            Self::O200kHarmony => 201_088,
            Self::Cl100kBase => 100_277,
            Self::P50kBase => 50_281,
            Self::P50kEdit => 50_284,
            Self::R50kBase => 50_257,
        }
    }
}

impl Display for TiktokenEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TiktokenEncoding {
    type Err = TokenizerError;

    /// Match the oracle's routing test exactly: case-sensitive membership in
    /// `TIKTOKEN_ENCODING_NAMES` (pinned oracle revision ea6756d171) plus the exact `builtin` sentinel.
    ///
    /// There is deliberately no case folding and no `-`/`_` aliasing. The
    /// oracle sends every other spelling to Hugging Face, so a permissive
    /// parse here would resolve `CL100K-BASE` locally instead of remotely and
    /// silently count with a different tokenizer — a user-visible token-count
    /// change for an input the product routes elsewhere.
    fn from_str(value: &str) -> TokenizerResult<Self> {
        match value {
            "builtin" | "o200k_base" => Ok(Self::O200kBase),
            "o200k_harmony" => Ok(Self::O200kHarmony),
            "cl100k_base" => Ok(Self::Cl100kBase),
            "p50k_base" => Ok(Self::P50kBase),
            "p50k_edit" => Ok(Self::P50kEdit),
            "r50k_base" => Ok(Self::R50kBase),
            other => Err(TokenizerError::Load(format!(
                "unknown tiktoken encoding {other:?}"
            ))),
        }
    }
}

/// Zero-network built-in tokenizer backed by `tiktoken-rs`.
pub struct TiktokenTokenizer {
    encoding: TiktokenEncoding,
    bpe: &'static CoreBPE,
    eos_token_id: Option<u32>,
    special_token_ids: Arc<[u32]>,
    block_separator: OnceLock<Option<u32>>,
}

impl TiktokenTokenizer {
    /// Construct a tokenizer for one built-in encoding.
    pub fn new(encoding: TiktokenEncoding) -> Self {
        let bpe = encoding.bpe();
        let eos_token_id = bpe
            .encode_with_special_tokens("<|endoftext|>")
            .into_iter()
            .next();
        let mut special_token_ids: Vec<_> = special_token_ids_of(bpe).into_iter().collect();
        special_token_ids.sort_unstable();
        Self {
            encoding,
            bpe,
            eos_token_id,
            special_token_ids: special_token_ids.into(),
            block_separator: OnceLock::new(),
        }
    }

    /// Construct AIPerf's `builtin` `o200k_base` tokenizer.
    pub fn builtin() -> Self {
        Self::new(TiktokenEncoding::O200kBase)
    }
}

impl Default for TiktokenTokenizer {
    fn default() -> Self {
        Self::builtin()
    }
}

/// Contain the pinned dependency's recoverable regex-resource panic.
///
/// CoreBPE 0.9.1 unwraps fancy-regex's StackOverflow/BacktrackLimitExceeded
/// errors. Its dictionary is immutable and scratch belongs to the call, so
/// unwinding drops partial tokens without invalidating the shared encoding.
/// Other panics remain internal failures; no input cap, truncation, panic-hook
/// replacement, or diagnostic echo of input/exception payload is introduced.
fn encode_guarded(encode: impl FnOnce() -> Vec<u32>) -> TokenizerResult<Vec<u32>> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(encode)) {
        Ok(tokens) => Ok(tokens),
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied());
            if message.is_some_and(|message| {
                message.contains("RuntimeError(StackOverflow)")
                    || message.contains("RuntimeError(BacktrackLimitExceeded)")
            }) {
                Err(TokenizerError::Encode(
                    "tiktoken encoding failed: regular-expression resource limit; input was not truncated".into(),
                ))
            } else {
                std::panic::resume_unwind(payload)
            }
        }
    }
}

impl TextTokenizer for TiktokenTokenizer {
    fn encode_prompt_template(
        &self,
        _messages: &[Value],
        _add_generation_prompt: bool,
        _at: std::time::SystemTime,
    ) -> TokenizerResult<Option<Vec<u32>>> {
        Ok(None)
    }

    /// Tiktoken owns no chat template.
    fn render_chat_template(
        &self,
        _messages: &[Value],
        _add_generation_prompt: bool,
    ) -> TokenizerResult<Option<String>> {
        Ok(None)
    }

    fn create_preparation_counts(
        &self,
    ) -> Option<crate::model::exchange::PreparedContentCounts<'_>> {
        Some(crate::model::exchange::PreparedContentCounts::new(self))
    }

    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        if let Some(ids) = self.fast_path().and_then(|fast| fast.encode(text)) {
            return Ok(ids);
        }
        // A single call this large repays the rank-table walk on its own, so
        // the first load takes the linear-time path instead of the second.
        if text.len() >= serial_amortize_bytes(self.encoding)
            && let Some(fast) = self.publish_fast_path()
            && let Some(ids) = fast.encode(text)
        {
            return Ok(ids);
        }
        // A markup-heavy corpus repays the walk at a much smaller total than
        // prose. A per-row composer never issues one call near the fixed bound
        // and does not state a corpus total, so the encode stream itself is the
        // only place that can see the corpus grow.
        if self.observe_shape_and_publish(text)
            && let Some(fast) = self.fast_path()
            && let Some(ids) = fast.encode(text)
        {
            return Ok(ids);
        }
        encode_guarded(|| self.bpe.encode_with_special_tokens(text))
    }

    /// Count without materializing the id vector on the published fast path.
    ///
    /// The default `count` calls [`Self::encode`] and drops the vector, which
    /// allocates and grows one `Vec<u32>` per text. The composer's batch prepass
    /// counts a whole corpus over the rayon pool, so that churn lands on every
    /// worker; mimalloc keeps each worker's heap at its high-water mark, which
    /// makes the dropped vectors a peak-RSS cost as well as a speed cost. The
    /// fast path's [`FastBpe::count`] reuses a thread-local scratch and returns
    /// the same length, so the count is unchanged. The dependency path (special
    /// tokens, unresolvable pieces, or an unpublished table) still goes through
    /// `encode`.
    fn count(&self, text: &str) -> TokenizerResult<usize> {
        if let Some(count) = self.fast_path().and_then(|fast| fast.count(text)) {
            return Ok(count);
        }
        self.encode(text).map(|tokens| tokens.len())
    }

    /// Derive the one-time rank table once the tokenizer is actually reused.
    ///
    /// A dataset builder calls this after it finishes composing. The walk is
    /// only worth doing when the tokenizer serves more than one build: a process
    /// that builds one small dataset cannot amortize it, and paying it during
    /// that build would put the walk back on the cold interval. So the first
    /// call (the first, cold build) does nothing, and a later build pays the
    /// walk inline. A background thread was rejected: its walk races the
    /// measured passes and inflates them, and it does not finish inside the
    /// warmups for the larger o200k vocabulary. Idempotent: once published,
    /// every encode takes the fast path.
    ///
    /// A first build that encodes one document at or above
    /// [`serial_amortize_bytes`] does not wait for this second call: that
    /// single encode repays the walk itself, so [`TextTokenizer::encode`]
    /// derives it there.
    fn warm_encode_path(&self) {
        let index = Self::encoding_index(self.encoding);
        // Count before the publication check. [`TextTokenizer::prepare_encode_path`]
        // can publish the table during the first build, and a later build's call
        // must still advance the counter: `prefers_batch_encode` reads it to keep
        // the rayon batch off the first build and turn it on for every later one.
        // Returning early on publication alone would strand the counter at zero
        // and deny every later build the parallel batch.
        let previous = WARM_CALLS[index].fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        if FAST_PATHS[index].get().is_some() {
            return;
        }
        if previous == 0 {
            return;
        }
        let _ = self.publish_fast_path();
    }

    /// Publish the rank table for a whole batch whose combined input amortizes
    /// it.
    ///
    /// A batch of many documents, none of them near
    /// [`serial_amortize_bytes`], crosses no inline-derivation bound on any
    /// single `encode`, so the whole batch would run on the slow encoder on a
    /// cold build. A caller that owns such a batch knows its total before it
    /// starts: when that total is at or above the bound, the walk is paid once
    /// here rather than deferred. Publishing also gives every later encode in
    /// the same build the linear-time path, which is what the deferred
    /// [`TextTokenizer::warm_encode_path`] would have done on the next build.
    ///
    /// Stating the total is not automatically a win. The walk is serial and
    /// paid up front; what it avoids is whatever the batch would otherwise
    /// spend on the slow encoder, which for a caller that tokenizes in parallel
    /// shrinks as the host gets wider. This backend owns the break-even point:
    /// [`serial_amortize_bytes`] is the measured bound below which the
    /// publication does not repay itself. Composers state their corpus total
    /// through [`TextTokenizer::prepare_batch`], which calls this once per
    /// compose; the default is a no-op for backends without a one-time
    /// derivation.
    fn prepare_encode_path(&self, total_bytes: usize) {
        if total_bytes >= serial_amortize_bytes(self.encoding) {
            let _ = self.publish_fast_path();
        }
    }

    /// Keep the rayon batch off the first build.
    ///
    /// [`TextTokenizer::encode_batch`] fans the per-text encode out over the
    /// rayon global pool, whose first use spawns one worker thread per core
    /// (stack mmap and scheduling) inside the calling build. A cold build that
    /// tokenizes a short corpus cannot amortize that spawn, and it is exactly
    /// the one-time cost the rank-table deferral keeps off the first pass. A
    /// build only counts as repeated once [`TextTokenizer::warm_encode_path`]
    /// has run for it, so the first build takes the serial per-text loop and
    /// spawns nothing. Every later build takes the parallel batch; the second
    /// build absorbs the pool initialization alongside the rank-table walk it
    /// already pays, so the steady-state warm pass sees a warm pool. Both paths
    /// produce the same ids; this only selects the cheaper one.
    fn prefers_batch_encode(&self) -> bool {
        WARM_CALLS[Self::encoding_index(self.encoding)].load(std::sync::atomic::Ordering::Acquire)
            > 0
    }

    /// Take the parallel batch for a cold build once the whole batch repays it.
    ///
    /// The cold-build gate keeps the rayon pool spawn off a short first build.
    /// A batch whose combined input is at or above
    /// [`BATCH_SPAWN_AMORTIZE_BYTES`] is not short: the spawn is negligible
    /// beside it, and [`TextTokenizer::prepare_batch`] publishes the rank table
    /// with [`TextTokenizer::prepare_encode_path`] before encoding whenever the
    /// total also clears that (encoding-specific, larger) break-even, so every
    /// text in the batch takes the linear-time path.
    fn prefers_batch_encode_for(&self, total_bytes: usize) -> bool {
        self.prefers_batch_encode() || total_bytes >= BATCH_SPAWN_AMORTIZE_BYTES
    }

    /// Publish the rank table only when the caller's own pool can repay it.
    ///
    /// [`Self::prepare_encode_path`] uses the serial break-even
    /// [`serial_amortize_bytes`]. A caller that fans the batch out over `P`
    /// workers divides the pinned cost it avoids by the achieved speedup while
    /// still paying the walk on one thread, so its break-even is
    /// [`scaled_amortize_bound`]`(encoding, P)`. Publishing below that bound is
    /// the measured `spec_bench` regression: a 578 KB corpus above the serial
    /// bound but far below the 16-worker bound paid a walk it could not repay.
    ///
    /// The batch decision stays on [`BATCH_SPAWN_AMORTIZE_BYTES`]. Taking the
    /// parallel batch divides the *unprepared* pinned cost as well, so it
    /// remains worthwhile below the publication bound; raising that decision
    /// with the width would push a mid-size cold corpus back onto the serial
    /// pinned path.
    fn prepare_batch_for(&self, total_bytes: usize, parallelism: usize) -> bool {
        if total_bytes >= scaled_amortize_bound(self.encoding, parallelism) {
            let _ = self.publish_fast_path();
        }
        self.prefers_batch_encode_for(total_bytes)
    }

    fn create_encoder(&self) -> Option<Box<dyn TextEncoder + '_>> {
        Some(Box::new(BoundaryTextEncoder::new(self)))
    }

    fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        self.bpe
            .decode(token_ids)
            .map_err(|error| TokenizerError::Decode(error.to_string()))
    }

    fn decode_lossy(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        // `decode_bytes` takes the id slice by reference and concatenates the
        // token bytes without validating UTF-8, so it is both the strict id
        // check and the lossy reconstruction in one pass: no id copy, no second
        // decode, and no error-string matching. An unknown id fails closed;
        // well-formed bytes return unchanged; ill-formed bytes are replaced.
        match self.bpe.decode_bytes(token_ids) {
            Ok(bytes) => Ok(crate::tokenizers::lossy_string(bytes)),
            Err(error) => Err(TokenizerError::Decode(error.to_string())),
        }
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    fn vocab_size(&self) -> Option<u32> {
        Some(self.encoding.vocab_size())
    }

    fn allowed_random_token_ids(&self) -> Option<Arc<[u32]>> {
        Some(
            Self::pool_slot(self.encoding, PoolKind::Valid)
                .get_or_init(|| compute_valid_pool(self.encoding))
                .clone(),
        )
    }

    fn word_start_token_ids(&self) -> Option<Arc<HashSet<u32>>> {
        WORD_START_POOLS[Self::encoding_index(self.encoding)]
            .get_or_init(|| {
                let mergeable = Self::pool_slot(self.encoding, PoolKind::Valid)
                    .get_or_init(|| compute_valid_pool(self.encoding));
                let ids: HashSet<u32> = self
                    .bpe
                    ._decode_native_and_split(mergeable.to_vec())
                    .zip(mergeable.iter())
                    .filter_map(|(bytes, id)| (bytes.first() == Some(&b' ')).then_some(*id))
                    .collect();
                (!ids.is_empty()).then(|| Arc::new(ids))
            })
            .clone()
    }

    fn special_token_ids(&self) -> Option<Arc<[u32]>> {
        Some(self.special_token_ids.clone())
    }

    fn block_separation_token_id(&self) -> TokenizerResult<Option<u32>> {
        if let Some(separator) = self.block_separator.get() {
            return Ok(*separator);
        }
        let separator = select_block_separation_token_id(self)?;
        Ok(*self.block_separator.get_or_init(|| separator))
    }

    fn all_decodable_token_ids(&self) -> Option<Arc<[u32]>> {
        Some(
            Self::pool_slot(self.encoding, PoolKind::Decodable)
                .get_or_init(|| compute_decodable_pool(self.encoding))
                .clone(),
        )
    }

    fn name(&self) -> &str {
        self.encoding.as_str()
    }

    fn corpus_cache_key(&self) -> Option<std::borrow::Cow<'static, str>> {
        // Each enum variant selects one immutable process-wide CoreBPE. The
        // special-token policy is fixed by this implementation's encode method.
        // Literal keys keep repeated corpus setup allocation-free on cache hits.
        Some(std::borrow::Cow::Borrowed(match self.encoding {
            TiktokenEncoding::O200kBase => "aiperf:tiktoken:o200k_base:specials",
            TiktokenEncoding::O200kHarmony => "aiperf:tiktoken:o200k_harmony:specials",
            TiktokenEncoding::Cl100kBase => "aiperf:tiktoken:cl100k_base:specials",
            TiktokenEncoding::P50kBase => "aiperf:tiktoken:p50k_base:specials",
            TiktokenEncoding::P50kEdit => "aiperf:tiktoken:p50k_edit:specials",
            TiktokenEncoding::R50kBase => "aiperf:tiktoken:r50k_base:specials",
        }))
    }
}

/// Which pool a [`std::sync::OnceLock`] slot caches.
#[derive(Clone, Copy)]
enum PoolKind {
    /// The oracle's `valid_token_ids`: decodable, non-special.
    Valid,
    /// The oracle's `all_token_ids`: decodable, specials included.
    Decodable,
}

/// Process-wide pool caches: one enumeration per built-in encoding per
/// process. Pools are built from [`POOL_EXCLUSIONS`], so they must not be
/// recomputed per tokenizer instance.
static VALID_POOLS: [std::sync::OnceLock<Arc<[u32]>>; 6] =
    [const { std::sync::OnceLock::new() }; 6];
static DECODABLE_POOLS: [std::sync::OnceLock<Arc<[u32]>>; 6] =
    [const { std::sync::OnceLock::new() }; 6];
/// Space-prefixed mergeable ranks per built-in encoding, derived once on use.
static WORD_START_POOLS: [std::sync::OnceLock<Option<Arc<HashSet<u32>>>>; 6] =
    [const { std::sync::OnceLock::new() }; 6];

/// Linear-time encoder per built-in encoding, built on first use. `None` means
/// the relaxed pattern or special alternation failed to compile, in which case
/// every encode takes the pinned dependency path.
static FAST_PATHS: [std::sync::OnceLock<Option<FastBpe>>; 6] =
    [const { std::sync::OnceLock::new() }; 6];

/// Counts dataset builds per encoding, so the derivation starts only once the
/// tokenizer has been reused rather than on the first (cold) build.
static WARM_CALLS: [std::sync::atomic::AtomicU32; 6] =
    [const { std::sync::atomic::AtomicU32::new(0) }; 6];

/// Corpus bytes encoded on the unprepared path, per encoding, used by the
/// shape-aware cumulative publication trigger.
static ENCODED_BYTES: [AtomicUsize; 6] = [const { AtomicUsize::new(0) }; 6];

/// Sampled corpus-prefix bytes per encoding (bounded by [`SHAPE_SAMPLE_LIMIT`]).
static SHAPE_SAMPLE_BYTES: [AtomicUsize; 6] = [const { AtomicUsize::new(0) }; 6];

/// Markup bytes (`\`, `$`, `^`) seen in the sampled prefix, per encoding.
static SHAPE_MARKUP_BYTES: [AtomicUsize; 6] = [const { AtomicUsize::new(0) }; 6];

/// Input bytes at which deriving the linear-time rank table inside one `encode`
/// call repays its own derivation, for this encoding's pinned path.
///
/// The derivation is a one-time whole-vocabulary walk, and the linear-time
/// encoder then runs at roughly a fifth of the pinned fancy-regex path's cost.
/// A call shorter than this cannot repay the walk on its own, so it stays on
/// the pinned path and [`TextTokenizer::warm_encode_path`] keeps the walk off a
/// small cold load. A call at or above it does repay: deriving here costs less
/// than the pinned path would spend on that one call, and every later call in
/// the process is fast.
///
/// The break-even is `walk / (pinned cost per byte - linear-time cost per
/// byte)`, so it tracks the pinned path's speed, and that speed is not the same
/// for every encoding. `o200k_base`'s pinned path runs at ~83 MB/s against the
/// linear-time path's ~310 MB/s, so its walk repays only at ~2 MiB; the
/// `cl100k_base` family's pinned path runs at ~50 MB/s, so 512 KiB repays
/// there. Measured on 4 KiB documents at 144 logical CPUs: the serial
/// break-even is 0.44-0.51 MiB for `cl100k_base` and 1.83-2.06 MiB for
/// `o200k_base`. A single shared constant published ~4x too eagerly for
/// `o200k_base`, which is the opposite of deferring.
///
/// `p50k_base`, `p50k_edit` and `r50k_base` share `cl100k_base`'s pinned
/// pattern family and were not measured separately; they keep its constant
/// rather than claim a break-even nobody measured for them.
///
/// Recorded corpora (`PromptCorpus::Coding`, `PromptCorpus::Sonnet`) encode one
/// joined document far above this bound, so a graph load that synthesizes a
/// corpus takes the linear-time path on its first load instead of its second.
///
/// This is the prose break-even for each encoding. A corpus whose shape sample
/// is markup-heavy repays the walk at [`MARKUP_AMORTIZE_BYTES`] instead, because
/// its pinned cost per byte is several times higher; see
/// [`TiktokenTokenizer::observe_shape_and_publish`].
const fn serial_amortize_bytes(encoding: TiktokenEncoding) -> usize {
    match encoding {
        TiktokenEncoding::O200kBase | TiktokenEncoding::O200kHarmony => 2 * 1024 * 1024,
        TiktokenEncoding::Cl100kBase
        | TiktokenEncoding::P50kBase
        | TiktokenEncoding::P50kEdit
        | TiktokenEncoding::R50kBase => 512 * 1024,
    }
}

/// Combined input bytes below which a cold build keeps the rayon batch off.
///
/// This is a *spawn* threshold, not a walk break-even: the first rayon use
/// maps one worker thread per core inside the calling build, and a short first
/// build cannot amortize that. It deliberately stays at the small-corpus scale
/// for every encoding, because taking the parallel batch divides the
/// *unprepared* pinned cost as well and so remains worthwhile well below the
/// publication break-even.
const BATCH_SPAWN_AMORTIZE_BYTES: usize = 512 * 1024;

/// Worker count at which the publication break-even stops growing.
///
/// A caller that fans the batch out over `P` workers divides the pinned cost it
/// avoids by the *achieved* speedup, not by `P`: the pinned fancy-regex path
/// saturates, so beyond the saturation point a wider caller does not divide the
/// avoided cost any further and the bound must stop multiplying. Measured
/// `T*(144) / serial break-even`: 3.89 MiB / 512 KiB = 7.8 for
/// `cl100k_base`, and 9.52 MiB / 2 MiB = 4.8 for `o200k_base`, rounded up to
/// 8 and 5.
///
/// The saturation is taken from `T*` itself, not from a fit to the speedup
/// curve. The curve is non-monotone — it dips at 16 threads because of the
/// fancy-regex backtracking VM — so a monotone `S*w/(w+k)` fit through
/// it returns an `S` that is a fitting artifact. `T*` is the quantity the bound
/// actually needs, and it plateaus at the values above.
const fn width_saturation(encoding: TiktokenEncoding) -> usize {
    match encoding {
        TiktokenEncoding::O200kBase | TiktokenEncoding::O200kHarmony => 5,
        TiktokenEncoding::Cl100kBase
        | TiktokenEncoding::P50kBase
        | TiktokenEncoding::P50kEdit
        | TiktokenEncoding::R50kBase => 8,
    }
}

/// Bytes of a corpus prefix sampled to classify its shape.
///
/// The sample is accumulated across the first texts a tokenizer encodes, so it
/// costs one bounded pass over at most this many input bytes. It is two orders
/// of magnitude smaller than the rank-table walk it gates, and it is taken at
/// most once per encoding per process.
const SHAPE_SAMPLE_LIMIT: usize = 32 * 1024;

/// Minimum sampled bytes before a shape decision is trusted.
///
/// Below this the sample is too short to distinguish a markup-heavy corpus
/// from a prose one that happens to open with a formula.
const SHAPE_SAMPLE_MIN: usize = 8 * 1024;

/// Markup bytes per thousand sampled bytes at which a corpus is treated as
/// markup-heavy.
///
/// The signal is the density of `\`, `$` and `^`: a LaTeX-heavy math corpus
/// spends its bytes on escaped commands and inline/display math, while prose
/// and source code do not. Measured over the corpora this bound was calibrated
/// on, in markup bytes per thousand: LaTeX-heavy math 46–53 (a held-out LaTeX
/// corpus 12.1), a word-problem math corpus without markup 2.8, natural-language
/// prose 0.08–0.31, Rust source 0.46. The threshold sits above every non-markup
/// corpus measured and below every markup-heavy one.
const MARKUP_PER_MILLE: usize = 5;

/// Cumulative encoded bytes at which a markup-heavy corpus publishes the rank
/// table.
///
/// [`serial_amortize_bytes`] is the measured break-even for prose. A
/// markup-heavy corpus splits into many short tokens, so its pinned cost per
/// byte is several times the prose cost and the walk repays itself at a much
/// smaller total: measured `cl100k_base` break-evens were 131–173 KiB against a
/// 490 KiB prose break-even. This is the cumulative trigger for a corpus the
/// shape sample classifies as markup-heavy; prose keeps the serial gate, and
/// [`markup_shape_publish_applies`] excludes encodings that cannot repay the
/// walk.
///
/// A cumulative trigger cannot know the corpus total, so a markup corpus that
/// ends between this bound and twice it publishes a walk it does not fully
/// repay, losing at most one walk. That window is the price of not being told
/// the total up front; the corpora this exists for are several times past it.
const MARKUP_AMORTIZE_BYTES: usize = 192 * 1024;

/// Input bytes at which publishing the rank table repays its serial walk when
/// the caller divides the batch across `parallelism` workers.
///
/// [`serial_amortize_bytes`] `B` is the measured break-even for one serial
/// `encode`: at `B` bytes the walk costs about what the pinned path spends on
/// `B` bytes. A caller that fans the batch out over `P` workers divides the
/// pinned cost it avoids by the achieved speedup `S(P)`, so its break-even is
/// `B * S(P)` — 512 KiB serially, 4 MiB at 144 workers for `cl100k_base`.
/// `S(P)` saturates ([`width_saturation`]), so a caller wider than the
/// saturation point keeps the saturated bound instead of multiplying by `P`;
/// multiplying by `P` assumed the pinned cost divided by the pool width, which
/// the measurement falsifies (72 MiB published against a 3.89 MiB break-even at
/// 144 workers).
///
/// The serial form [`TextTokenizer::prepare_encode_path`] keeps `B` exactly;
/// this is only for a caller that states its own width, and `P = 1` returns
/// `B` unchanged.
fn scaled_amortize_bound(encoding: TiktokenEncoding, parallelism: usize) -> usize {
    serial_amortize_bytes(encoding).saturating_mul(parallelism.clamp(1, width_saturation(encoding)))
}

/// Whether the shape-aware publication trigger applies to an encoding.
///
/// The trigger only pays where the linear-time encoder is enough faster than
/// the pinned path to repay its walk inside the corpus. Measured one-pass over
/// the LaTeX-heavy corpora this bound was calibrated on: `cl100k_base` runs the
/// linear-time path at 3.4–3.6× the pinned path (11.5 ms against 41.3 ms on
/// `numina_cot`), so a 192 KiB corpus repays its 9.5 ms walk. `o200k_base` runs
/// it at only 1.35× (20.2 ms against 27.2 ms) and its walk is 19.5 ms — larger
/// than the whole corpus's 7 ms saving — so publishing there is a measured
/// regression and it keeps the fixed bound. The remaining encodings are
/// unmeasured and likewise keep the fixed bound until they have been measured themselves.
const fn markup_shape_publish_applies(encoding: TiktokenEncoding) -> bool {
    matches!(encoding, TiktokenEncoding::Cl100kBase)
}

/// Count the markup bytes that identify a LaTeX-heavy corpus.
///
/// `\` opens an escaped command, `$` delimits inline or display math, and `^`
/// is exponentiation in math mode. Prose and source code contain all three at
/// least an order of magnitude less densely, so this is a shape signal and not
/// a tokenization: it is a single bounded byte scan.
fn count_markup_bytes(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .filter(|&&byte| matches!(byte, b'\\' | b'$' | b'^'))
        .count()
}

/// Whether `markup` bytes out of `sample` crosses [`MARKUP_PER_MILLE`].
fn is_markup_heavy(markup: usize, sample: usize) -> bool {
    markup.saturating_mul(1000) >= sample.saturating_mul(MARKUP_PER_MILLE)
}

impl TiktokenTokenizer {
    fn encoding_index(encoding: TiktokenEncoding) -> usize {
        match encoding {
            TiktokenEncoding::O200kBase => 0,
            TiktokenEncoding::O200kHarmony => 1,
            TiktokenEncoding::Cl100kBase => 2,
            TiktokenEncoding::P50kBase => 3,
            TiktokenEncoding::P50kEdit => 4,
            TiktokenEncoding::R50kBase => 5,
        }
    }

    fn pool_slot(
        encoding: TiktokenEncoding,
        kind: PoolKind,
    ) -> &'static std::sync::OnceLock<Arc<[u32]>> {
        let index = Self::encoding_index(encoding);
        match kind {
            PoolKind::Valid => &VALID_POOLS[index],
            PoolKind::Decodable => &DECODABLE_POOLS[index],
        }
    }

    /// The linear-time encoder for this encoding, or `None` when it could not
    /// be built or is not ready yet.
    ///
    /// The rank table is a one-time walk over the whole vocabulary, started by
    /// [`TextTokenizer::warm_encode_path`] after a dataset build or by a single
    /// [`TextTokenizer::encode`] call large enough to amortize it. Until it is
    /// published every encode uses the pinned dependency path; both paths
    /// produce byte-identical token ids (the differential tests pin that), so
    /// the ordering is invisible to the output.
    ///
    /// The rank table and the oracle's valid-token pool are the same set of ids
    /// and need the same per-id decode, so the derivation enumerates the
    /// vocabulary once and publishes both.
    fn fast_path(&self) -> Option<&'static FastBpe> {
        FAST_PATHS[Self::encoding_index(self.encoding)]
            .get()
            .and_then(|fast| fast.as_ref())
    }

    /// Derive and publish this encoding's linear-time encoder now.
    ///
    /// Idempotent: a second caller gets the already-published value. Returns
    /// `None` when the encoding's relaxed pattern or special alternation fails
    /// to compile, in which case every encode keeps using the pinned path.
    fn publish_fast_path(&self) -> Option<&'static FastBpe> {
        FAST_PATHS[Self::encoding_index(self.encoding)]
            .get_or_init(|| build_fast_bpe(self.encoding, self.bpe))
            .as_ref()
    }

    /// Observe one unprepared encode and publish the rank table when the
    /// corpus's own shape has already repaid the walk.
    ///
    /// [`serial_amortize_bytes`] is calibrated to prose, where the pinned
    /// path costs about the same per byte as the linear-time path. A
    /// LaTeX-heavy corpus splits into many short tokens, so the pinned path is
    /// several times more expensive per byte and the walk repays itself at a
    /// much smaller total. A per-row composer never issues a single call near
    /// the fixed bound and does not state a corpus total, so the only place
    /// that can see the total is the encode stream itself.
    ///
    /// This accumulates the bytes encoded so far and samples a bounded prefix
    /// to classify the corpus. Once the cumulative total reaches the
    /// markup-heavy bound and the sample is markup-heavy, it publishes.
    /// Prose-shaped corpora never publish here and keep the fixed bound, and
    /// encodings whose fast path cannot repay its walk are excluded by
    /// [`markup_shape_publish_applies`].
    ///
    /// Returns whether the table is published after this call. The caller
    /// re-reads [`Self::fast_path`] and, when it is available, encodes this
    /// text on the linear-time path.
    fn observe_shape_and_publish(&self, text: &str) -> bool {
        if !markup_shape_publish_applies(self.encoding) {
            return false;
        }
        let index = Self::encoding_index(self.encoding);
        let total = ENCODED_BYTES[index]
            .fetch_add(text.len(), Ordering::Relaxed)
            .saturating_add(text.len());
        let sampled = SHAPE_SAMPLE_BYTES[index].load(Ordering::Relaxed);
        if sampled < SHAPE_SAMPLE_LIMIT {
            let take = (SHAPE_SAMPLE_LIMIT - sampled).min(text.len());
            let markup = count_markup_bytes(&text.as_bytes()[..take]);
            SHAPE_SAMPLE_BYTES[index].fetch_add(take, Ordering::Relaxed);
            SHAPE_MARKUP_BYTES[index].fetch_add(markup, Ordering::Relaxed);
        }
        if total < MARKUP_AMORTIZE_BYTES {
            return false;
        }
        let sample = SHAPE_SAMPLE_BYTES[index].load(Ordering::Relaxed);
        if sample < SHAPE_SAMPLE_MIN {
            return false;
        }
        let markup = SHAPE_MARKUP_BYTES[index].load(Ordering::Relaxed);
        if !is_markup_heavy(markup, sample) {
            return false;
        }
        self.publish_fast_path().is_some()
    }

    /// Test-only: whether this encoding's linear-time encoder is published.
    ///
    /// Exposed under the `test-util` feature so a cross-crate test can prove
    /// a caller published the rank table before its batch. Not part of the
    /// product surface.
    #[cfg(feature = "test-util")]
    pub fn fast_path_published(&self) -> bool {
        self.fast_path().is_some()
    }

    /// Test-only: the corpus total at which [`TextTokenizer::prepare_batch_for`]
    /// publishes this encoding's rank table for a caller of `parallelism`
    /// workers.
    ///
    /// Exposed under the `test-util` feature so a cross-crate test sizes its
    /// corpus against the bound this encoding actually uses instead of a copy
    /// of a private constant that goes stale when the break-even is re-tuned.
    /// Not part of the product surface.
    #[cfg(feature = "test-util")]
    pub fn publication_bound(&self, parallelism: usize) -> usize {
        scaled_amortize_bound(self.encoding, parallelism)
    }

    /// Test-only: derive the fast path inline and wait for it, so a test that
    /// exercises the linear-time encoder does not depend on a prior build
    /// having published it.
    #[cfg(test)]
    fn fast_path_blocking(&self) -> Option<&'static FastBpe> {
        FAST_PATHS[Self::encoding_index(self.encoding)]
            .get_or_init(|| build_fast_bpe(self.encoding, self.bpe))
            .as_ref()
    }
}

/// Derive one encoding's linear-time encoder. Runs once per process per
/// encoding, inline on whichever thread first calls
/// [`TiktokenTokenizer::publish_fast_path`]. [`TiktokenTokenizer::fast_path`]
/// only reads the published value and never triggers derivation in production;
/// the test-only `fast_path_blocking` derives inline so a test does not depend
/// on a prior build having published it.
///
/// The rank table is the inverse of the valid-token pool, so it is rebuilt from
/// that one pool: the pool is the single source of truth for which ids are
/// decodable and non-special, and publishing it here means a later
/// `allowed_random_token_ids` call never re-enumerates the vocabulary.
// One-time setup: keep it out of the hot section (see
// `ranks_from_core_bpe`).
#[cold]
fn build_fast_bpe(encoding: TiktokenEncoding, bpe: &'static CoreBPE) -> Option<FastBpe> {
    let (pattern, split, ascii) = relaxed_pattern(encoding);
    let base = TiktokenTokenizer::pool_slot(encoding, PoolKind::Valid)
        .get_or_init(|| compute_valid_pool(encoding));
    let ranks = ranks_from_core_bpe(bpe, base);
    FastBpe::from_ranks(bpe, ranks, pattern, split, ascii)
}

/// Special ids of a built-in encoding, resolved by name through the special
/// encoder (one atomic id per registered special token).
///
/// Production uses this to enumerate special ids; it is also the reference
/// probe `builtin_pools_match_the_vocabulary_walk` checks the pools against.
fn special_token_ids_of(bpe: &CoreBPE) -> std::collections::HashSet<u32> {
    bpe.special_tokens()
        .iter()
        .filter_map(|name| bpe.encode_with_special_tokens(name).first().copied())
        .collect()
}

/// Whether `id` maps to token bytes in the encoding's decoder tables (the
/// oracle's decodability test: gap ids absent from `_mergeable_ranks` and the
/// special map raise `KeyError`; ids whose bytes are ill-formed UTF-8 ARE
/// decodable — the oracle decodes them lossy).
///
/// tiktoken-rs 0.10 exposes `decode_bytes`, which fails only for an id absent
/// from both decoder tables and returns the raw token bytes otherwise, so it is
/// the decodability probe directly: no UTF-8 validation and no error-text
/// matching.
///
/// Production pools are built from [`POOL_EXCLUSIONS`] instead; this is the
/// reference probe `builtin_pools_match_the_vocabulary_walk` checks them
/// against.
#[cfg(test)]
fn is_decodable(bpe: &CoreBPE, id: u32) -> bool {
    bpe.decode_bytes(&[id]).is_ok()
}

/// Ids below an encoding's `vocab_size` that one oracle pool omits, as sorted,
/// non-overlapping inclusive ranges.
struct PoolExclusions {
    /// Omitted from the oracle's `valid_token_ids`: gap ids and specials.
    valid: &'static [(u32, u32)],
    /// Omitted from the oracle's `all_token_ids`: gap ids only.
    decodable: &'static [(u32, u32)],
}

/// Pool exclusions per built-in encoding, in [`TiktokenEncoding::encoding_index`]
/// order.
///
/// The pinned tiktoken-rs vocabularies assign mergeable ranks densely from 0,
/// so every built-in id space is a decodable prefix followed by a contiguous
/// tail of gap ids and registered special ids. Both oracle pools are therefore
/// the id space minus a few ranges, which is what lets them be built without
/// probing the vocabulary at run time.
///
/// `builtin_pools_match_the_vocabulary_walk` re-derives both pools by probing
/// every id through the pinned dependency and asserts these ranges still
/// describe them exactly, so a tiktoken-rs upgrade that changes an id space
/// fails that test instead of silently changing which ids a random corpus may
/// emit.
const POOL_EXCLUSIONS: [PoolExclusions; 6] = [
    // o200k_base: ranks 0..199_998; gap ids 199_998 and 200_000..=200_017;
    // specials 199_999 and 200_018.
    PoolExclusions {
        valid: &[(199_998, 200_018)],
        decodable: &[(199_998, 199_998), (200_000, 200_017)],
    },
    // o200k_harmony: ranks 0..199_998; 1090 specials 199_998..=201_087, no gaps.
    PoolExclusions {
        valid: &[(199_998, 201_087)],
        decodable: &[],
    },
    // cl100k_base: ranks 0..100_256; gaps 100_256 and 100_261..=100_275;
    // specials 100_257..=100_260 and 100_276.
    PoolExclusions {
        valid: &[(100_256, 100_276)],
        decodable: &[(100_256, 100_256), (100_261, 100_275)],
    },
    // p50k_base: ranks 0..50_280; special 50_256; no gaps.
    PoolExclusions {
        valid: &[(50_256, 50_256)],
        decodable: &[],
    },
    // p50k_edit: ranks 0..50_280; specials 50_256 and 50_281..=50_283; no gaps.
    PoolExclusions {
        valid: &[(50_256, 50_256), (50_281, 50_283)],
        decodable: &[],
    },
    // r50k_base: ranks 0..50_255; special 50_256; no gaps.
    PoolExclusions {
        valid: &[(50_256, 50_256)],
        decodable: &[],
    },
];

/// Build one oracle pool: the encoding's id space minus its excluded ranges.
fn build_pool(encoding: TiktokenEncoding, excluded: &[(u32, u32)]) -> Arc<[u32]> {
    let vocab_size = encoding.vocab_size();
    let excluded_len: u32 = excluded.iter().map(|&(start, end)| end - start + 1).sum();
    let mut ids: Vec<u32> = Vec::with_capacity((vocab_size - excluded_len) as usize);
    let mut next = 0_u32;
    for &(start, end) in excluded {
        ids.extend(next..start);
        next = end + 1;
    }
    ids.extend(next..vocab_size);
    ids.into()
}

/// The oracle's `valid_token_ids` for a built-in encoding: every id below
/// `vocab_size` that is decodable (sparse tiktoken id spaces exclude their gap
/// ids) and is not a registered special token. Built from [`POOL_EXCLUSIONS`]
/// once per process per encoding behind [`VALID_POOLS`].
fn compute_valid_pool(encoding: TiktokenEncoding) -> Arc<[u32]> {
    build_pool(
        encoding,
        POOL_EXCLUSIONS[TiktokenTokenizer::encoding_index(encoding)].valid,
    )
}

/// The oracle's `all_token_ids` for a built-in encoding: every decodable id
/// below `vocab_size`, special tokens included. Built from [`POOL_EXCLUSIONS`]
/// once per process per encoding behind [`DECODABLE_POOLS`].
fn compute_decodable_pool(encoding: TiktokenEncoding) -> Arc<[u32]> {
    build_pool(
        encoding,
        POOL_EXCLUSIONS[TiktokenTokenizer::encoding_index(encoding)].decodable,
    )
}

/// Candidate `tiktoken.model` filenames shipped by tiktoken-vocab repositories.
///
/// Ordered by prevalence: Kimi K2 / DeepSeek ship `tiktoken.model`, Llama-3 and
/// some Qwen checkpoints ship `tokenizer.model` (a base64-rank BPE file, not a
/// SentencePiece proto), and older Qwen ships a repo-named `*.tiktoken`. The
/// discovery walks these names; a `*.tiktoken` is matched by extension.
const TIKTOKEN_MODEL_FILENAMES: &[&str] = &["tiktoken.model", "tokenizer.model"];

/// `cl100k_base` pre-tokenization regex (GPT-4, and the default for tiktoken
/// vocab models such as Qwen), matching HuggingFace `TikTokenConverter`.
const CL100K_BASE_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Kimi K2 pre-tokenization regex. Kimi/DeepSeek-V3
/// tiktoken vocabs need this Han-aware split to reproduce upstream token ids.
const KIMI_PATTERN: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The pinned patterns with the `\s+(?!\S)` alternative removed, which is the
/// only construct the `regex` crate cannot compile. [`crate::tokenizers::tiktoken_fast`]
/// reproduces that alternative's split with a linear scan, so these patterns
/// plus that scan produce exactly the pinned split without a backtracking VM.
///
/// The pinned dependency's own pattern strings are not all exported, so the
/// `relaxed_patterns_match_the_pinned_split` test asserts each constant equals
/// its pinned original with `|\s+(?!\S)` removed.
const O200K_RELAXED_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    "|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    "|",
    r"\p{N}{1,3}",
    "|",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
    "|",
    r"\s*[\r\n]+",
    "|",
    r"\s+"
);

/// `cl100k_base` relaxed pattern (see [`O200K_RELAXED_PATTERN`]).
const CL100K_RELAXED_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+";

/// `r50k_base`/`p50k_base`/`p50k_edit` relaxed pattern. This family has no
/// `\s*[\r\n]+` alternative, so the lookahead applies to every whitespace run.
const R50K_RELAXED_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+";

/// Kimi relaxed pattern (see [`O200K_RELAXED_PATTERN`]).
const KIMI_RELAXED_PATTERN: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+";

/// The relaxed pattern, whitespace-split mode and ASCII byte-scan form for one
/// built-in encoding.
fn relaxed_pattern(
    encoding: TiktokenEncoding,
) -> (&'static str, WhitespaceSplit, Option<AsciiSplit>) {
    match encoding {
        TiktokenEncoding::O200kBase | TiktokenEncoding::O200kHarmony => (
            O200K_RELAXED_PATTERN,
            WhitespaceSplit::NewlineAware,
            Some(AsciiSplit::O200k),
        ),
        TiktokenEncoding::Cl100kBase => (
            CL100K_RELAXED_PATTERN,
            WhitespaceSplit::NewlineAware,
            Some(AsciiSplit::Cl100k),
        ),
        TiktokenEncoding::P50kBase | TiktokenEncoding::P50kEdit | TiktokenEncoding::R50kBase => (
            R50K_RELAXED_PATTERN,
            WhitespaceSplit::AnyWhitespace,
            Some(AsciiSplit::R50k),
        ),
    }
}

/// Fallback reserved special-token slot count when `config.json` has no
/// `vocab_size`. 256 is the `num_reserved_special_tokens` used by Kimi K2 and
/// Llama-3, the common convention for modern tiktoken-vocab HF tokenizers.
const FALLBACK_NUM_RESERVED_SPECIAL_TOKENS: u32 = 256;

/// Exclusive upper bound on a native model's token-id space. Dense decoding and
/// random-id scans make this a memory/CPU budget, not just a metadata value.
const MAX_NATIVE_TIKTOKEN_VOCAB_SIZE: u32 = 1024 * 1024;

/// Maximum number of reserved/special entries materialized after the base BPE.
/// Kimi-Audio uses 16,805 and retains about 114.5 MiB on the native loader; this
/// cap provides about 1.95× entry headroom while bounding regex fan-out.
const MAX_NATIVE_TIKTOKEN_RESERVED_TOKENS: u32 = 32 * 1024;

/// Maximum combined UTF-8 bytes of effective special spellings, including
/// generated placeholders. Kimi-Audio uses 418,708 bytes; this provides about
/// 2.5× byte headroom while bounding CoreBPE's fancy-regex input.
const MAX_NATIVE_TIKTOKEN_SPECIAL_TOKEN_BYTES: u64 = 1024 * 1024;

/// Locate a native `tiktoken.model` / `tokenizer.model` / `*.tiktoken` BPE vocab
/// file in a model directory, or `Ok(None)` when the directory has none.
///
/// A repository that ships a `tokenizer.json` is loaded through the HuggingFace
/// fast path instead; this is only consulted when that file is absent. The two
/// conventional filenames have explicit precedence in that order. Exactly one
/// wildcard match is accepted; multiple matches are a configuration error,
/// never a directory-iteration or sorted-first guess.
pub fn find_tiktoken_model_file(directory: &Path) -> TokenizerResult<Option<PathBuf>> {
    for name in TIKTOKEN_MODEL_FILENAMES {
        let candidate = directory.join(name);
        if candidate.is_file() {
            return Ok(Some(candidate));
        }
    }
    // Fall back to one `*.tiktoken` (older Qwen ships a repo-named one, e.g.
    // `qwen.tiktoken`). Sort for deterministic diagnostics and single selection.
    let entries = match std::fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) => {
            if error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(directory = %directory.display(), %error, "failed to list native tiktoken model directory");
            }
            return Ok(None);
        }
    };
    let mut candidates: Vec<PathBuf> = entries
        .filter_map(|entry| match entry {
            Ok(entry) => Some(entry),
            Err(error) => {
                tracing::warn!(directory = %directory.display(), %error, "failed to read native tiktoken model directory entry");
                None
            }
        })
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("tiktoken"))
        })
        .collect();
    candidates.sort();
    match candidates.as_slice() {
        [] => Ok(None),
        [candidate] => Ok(Some(candidate.clone())),
        _ => Err(TokenizerError::Load(format!(
            "ambiguous native tiktoken vocabulary in {}: multiple *.tiktoken files ({}); \
             remove all but one or provide tiktoken.model or tokenizer.model",
            directory.display(),
            candidates
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

/// One `added_tokens_decoder` entry from `tokenizer_config.json`.
#[derive(Debug, Clone, Deserialize)]
struct TiktokenAddedToken {
    content: String,
    /// HuggingFace marks placeholder/control tokens `"special": true`. Defaults
    /// to `false` (matching the `AddedToken` default) when the field is absent.
    #[serde(default)]
    #[allow(dead_code)]
    special: bool,
}

/// Minimal `tokenizer_config.json` view for the tiktoken loader.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct TiktokenTokenizerConfig {
    added_tokens_decoder: FxHashMap<u32, TiktokenAddedToken>,
    bos_token: Option<Value>,
    eos_token: Option<Value>,
}

/// Minimal `config.json` view for the tiktoken loader.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct TiktokenModelConfig {
    model_type: Option<String>,
    vocab_size: Option<u32>,
}

fn reserved_token_placeholder_len(id: u32) -> usize {
    let digits = id.checked_ilog10().map_or(1, |digits| digits as usize + 1);
    "<|reserved_token_".len() + digits + "|>".len()
}

fn native_tiktoken_reserved_end(
    num_base_tokens: u32,
    declared_vocab_size: Option<u32>,
    added_by_id: &FxHashMap<u32, TiktokenAddedToken>,
) -> TokenizerResult<u32> {
    let max_added_id = added_by_id.keys().copied().max().unwrap_or(0);
    let reserved_end = declared_vocab_size
        .unwrap_or_else(|| num_base_tokens.saturating_add(FALLBACK_NUM_RESERVED_SPECIAL_TOKENS))
        .max(num_base_tokens)
        .max(max_added_id.saturating_add(1));
    if reserved_end > MAX_NATIVE_TIKTOKEN_VOCAB_SIZE {
        let declared =
            declared_vocab_size.map_or_else(|| "unspecified".to_owned(), |v| v.to_string());
        return Err(TokenizerError::Load(format!(
            "native tiktoken vocabulary upper bound {reserved_end} exceeds maximum \
             {MAX_NATIVE_TIKTOKEN_VOCAB_SIZE}; base vocabulary ends at \
             {num_base_tokens}, config.json vocab_size is {declared}, largest \
             tokenizer_config.json added_tokens_decoder id is {max_added_id}"
        )));
    }
    let reserved_count = reserved_end - num_base_tokens;
    if reserved_count > MAX_NATIVE_TIKTOKEN_RESERVED_TOKENS {
        return Err(TokenizerError::Load(format!(
            "native tiktoken reserved token count {reserved_count} exceeds maximum \
             {MAX_NATIVE_TIKTOKEN_RESERVED_TOKENS}; base vocabulary ends at \
             {num_base_tokens}, reserved range ends at {reserved_end}"
        )));
    }
    Ok(reserved_end)
}

/// Sum effective special-spelling bytes without constructing any placeholders.
fn native_tiktoken_special_token_bytes(
    num_base_tokens: u32,
    reserved_end: u32,
    added_by_id: &FxHashMap<u32, TiktokenAddedToken>,
) -> TokenizerResult<u64> {
    let mut total = 0_u64;
    for id in num_base_tokens..reserved_end {
        let len = added_by_id.get(&id).map_or_else(
            || reserved_token_placeholder_len(id),
            |token| token.content.len(),
        );
        total = total.saturating_add(len as u64);
        if total > MAX_NATIVE_TIKTOKEN_SPECIAL_TOKEN_BYTES {
            return Err(TokenizerError::Load(format!(
                "native tiktoken effective special-token bytes {total} exceed maximum \
                 {MAX_NATIVE_TIKTOKEN_SPECIAL_TOKEN_BYTES} at token id {id}"
            )));
        }
    }
    Ok(total)
}

/// Native `tiktoken.model` tokenizer for Kimi/Qwen/DeepSeek-class models.
///
/// Loads the base64-rank BPE vocabulary (one `<base64-token-bytes> <rank>` pair
/// per line — OpenAI's tiktoken format, also emitted by DeepSeek and Kimi K2),
/// registers the model's special tokens over the reserved id range that follows
/// the BPE vocabulary, and builds a working [`CoreBPE`]. This is the pure-Rust
/// client-side equivalent of loading a `trust_remote_code` Python tokenizer over
/// a tiktoken vocab, so AIPerf tokenizes these models without a server round-trip.
pub struct NativeTiktokenTokenizer {
    bpe: CoreBPE,
    corpus_identity: String,
    has_piece_boundaries: bool,
    name: String,
    /// Exclusive upper bound on decodable ids (base BPE tokens + reserved
    /// special slots), used for `vocab_size` range checks.
    vocab_upper_bound: u32,
    /// Dense `id -> raw bytes` map for lossy decode. Base tokens hold their BPE
    /// bytes; reserved/special slots hold the token string bytes. Empty entries
    /// are ids no source named.
    decoder: Vec<Vec<u8>>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    allowed_random_token_ids: Arc<[u32]>,
    special_token_ids: Arc<[u32]>,
    word_start_token_ids: OnceLock<Option<Arc<HashSet<u32>>>>,
    block_separator: OnceLock<Option<u32>>,
    /// Linear-time encoder over the same rank table, or `None` when its
    /// patterns could not be compiled (encode then uses the dependency path).
    fast: Option<FastBpe>,
}

impl NativeTiktokenTokenizer {
    /// Load from a model directory that contains a `tiktoken.model` /
    /// `tokenizer.model` / `*.tiktoken` file, reading sibling
    /// `tokenizer_config.json` and `config.json` for special tokens, vocab size,
    /// and the pre-tokenization regex.
    pub fn from_directory(directory: impl AsRef<Path>) -> TokenizerResult<Self> {
        let directory = directory.as_ref();
        let model_path = find_tiktoken_model_file(directory)?.ok_or_else(|| {
            TokenizerError::Load(format!(
                "no tiktoken model file ({}) found in {}",
                TIKTOKEN_MODEL_FILENAMES.join(", "),
                directory.display()
            ))
        })?;
        Self::from_model_file(&model_path, directory)
    }

    /// Load from an explicit BPE vocab `model_path`, reading optional sibling
    /// config files from `directory`.
    pub fn from_model_file(model_path: &Path, directory: &Path) -> TokenizerResult<Self> {
        let bytes = read_bounded(model_path, MAX_TOKENIZER_FILE_BYTES)?.ok_or_else(|| {
            TokenizerError::Load(format!(
                "reading tiktoken model {}: file does not exist or is not a regular file",
                model_path.display()
            ))
        })?;
        let content = String::from_utf8(bytes).map_err(|error| {
            TokenizerError::Load(format!(
                "reading tiktoken model {}: {error}",
                model_path.display()
            ))
        })?;

        let mut encoder: TiktokenFxHashMap<Vec<u8>, u32> =
            TiktokenFxHashMap::with_capacity_and_hasher(
                content.lines().count(),
                Default::default(),
            );
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let (Some(token_b64), Some(rank_str)) = (parts.next(), parts.next()) else {
                continue;
            };
            let token_bytes = base64::engine::general_purpose::STANDARD
                .decode(token_b64)
                .map_err(|error| {
                    TokenizerError::Load(format!(
                        "invalid base64 token in {}: {error}",
                        model_path.display()
                    ))
                })?;
            let rank: u32 = rank_str.parse().map_err(|error| {
                TokenizerError::Load(format!("invalid rank in {}: {error}", model_path.display()))
            })?;
            encoder.insert(token_bytes, rank);
        }
        if encoder.is_empty() {
            return Err(TokenizerError::Load(format!(
                "tiktoken model {} contains no tokens",
                model_path.display()
            )));
        }

        // Ranks are token ids and need not be contiguous, so the base-vocab
        // boundary is `max_rank + 1`, not `encoder.len()`.
        let num_base_tokens = encoder
            .values()
            .copied()
            .max()
            .map_or(0, |max| max.saturating_add(1));

        let tokenizer_config: TiktokenTokenizerConfig =
            read_semantic_json(&directory.join("tokenizer_config.json"))?.unwrap_or_default();
        let model_config: TiktokenModelConfig =
            read_semantic_json(&directory.join("config.json"))?.unwrap_or_default();

        let added_by_id = &tokenizer_config.added_tokens_decoder;
        let reserved_end =
            native_tiktoken_reserved_end(num_base_tokens, model_config.vocab_size, added_by_id)?;
        native_tiktoken_special_token_bytes(num_base_tokens, reserved_end, added_by_id)?;

        // Build the special-token encoder over the reserved id range. Named
        // entries come from `added_tokens_decoder`; unnamed reserved slots get
        // Python-compatible `<|reserved_token_{id}|>` placeholders so any
        // sampled id in range still decodes (matching the reference implementation).
        let mut special_tokens_encoder: TiktokenFxHashMap<String, u32> =
            TiktokenFxHashMap::default();
        for id in num_base_tokens..reserved_end {
            let name = match added_by_id.get(&id) {
                Some(token) => token.content.clone(),
                None => format!("<|reserved_token_{id}|>"),
            };
            special_tokens_encoder.insert(name, id);
        }
        let mut special_token_ids = vec![false; reserved_end as usize];
        for &id in special_tokens_encoder.values() {
            if let Some(slot) = special_token_ids.get_mut(id as usize) {
                *slot = true;
            }
        }

        // Dense id -> bytes decoder for lossy reconstruction.
        let mut decoder = vec![Vec::new(); reserved_end as usize];
        for (bytes, &id) in &encoder {
            if let Some(slot) = decoder.get_mut(id as usize) {
                *slot = bytes.clone();
            }
        }
        for (name, &id) in &special_tokens_encoder {
            if let Some(slot) = decoder.get_mut(id as usize) {
                *slot = name.as_bytes().to_vec();
            }
        }

        // Resolve BOS/EOS by name through the special-token map.
        let name_to_id: FxHashMap<&str, u32> = special_tokens_encoder
            .iter()
            .map(|(name, &id)| (name.as_str(), id))
            .collect();
        let bos_token_id = special_token_name(tokenizer_config.bos_token.as_ref())
            .and_then(|n| name_to_id.get(n.as_str()).copied());
        let eos_token_id = special_token_name(tokenizer_config.eos_token.as_ref())
            .and_then(|n| name_to_id.get(n.as_str()).copied());

        let pattern = match model_config.model_type.as_deref() {
            Some("kimi" | "kimi_k2" | "kimi_k25" | "kimi_k3" | "deepseek_v3") => KIMI_PATTERN,
            _ => CL100K_BASE_PATTERN,
        };

        // Identity covers the bytes actually parsed plus every effective
        // special spelling/id and the selected pattern, not mutable path names.
        let specials: std::collections::BTreeMap<_, _> = special_tokens_encoder.iter().collect();
        let mut identity = blake3::Hasher::new();
        for bytes in [
            content.as_bytes(),
            pattern.as_bytes(),
            &serde_json::to_vec(&specials)?,
        ] {
            identity.update(&(bytes.len() as u64).to_le_bytes());
            identity.update(bytes);
        }
        let corpus_identity = format!("native-tiktoken:effective-v1:{}", identity.finalize());
        // Both selected patterns preserve the common cut (the Han branch in
        // Kimi cannot consume an ASCII space). Arbitrary special spellings can
        // cross it, so those configurations retain full prompt encoding.
        let has_piece_boundaries = special_tokens_encoder
            .keys()
            .all(|name| !name.is_empty() && !name.contains(' '));
        let bpe = CoreBPE::new(encoder, special_tokens_encoder, pattern).map_err(|error| {
            TokenizerError::Load(format!(
                "building tiktoken BPE from {}: {error}",
                model_path.display()
            ))
        })?;
        let allowed_random_token_ids =
            native_allowed_random_token_ids(&decoder, &special_token_ids);
        let special_token_ids: Arc<[u32]> = special_token_ids
            .iter()
            .enumerate()
            .filter_map(|(id, is_special)| is_special.then_some(id as u32))
            .collect::<Vec<_>>()
            .into();

        // Reuse the dense decoder as the rank table: every allowed random id is
        // a non-special base token, and its bytes are its rank key.
        let (relaxed, split, ascii) = match model_config.model_type.as_deref() {
            Some("kimi" | "kimi_k2" | "kimi_k25" | "kimi_k3" | "deepseek_v3") => (
                KIMI_RELAXED_PATTERN,
                WhitespaceSplit::NewlineAware,
                Some(AsciiSplit::Kimi),
            ),
            _ => (
                CL100K_RELAXED_PATTERN,
                WhitespaceSplit::NewlineAware,
                Some(AsciiSplit::Cl100k),
            ),
        };
        let mut fast_ranks: FxHashMap<Vec<u8>, u32> =
            FxHashMap::with_capacity_and_hasher(allowed_random_token_ids.len(), Default::default());
        for &id in allowed_random_token_ids.iter() {
            if let Some(bytes) = decoder.get(id as usize) {
                fast_ranks.insert(bytes.clone(), id);
            }
        }
        let fast = FastBpe::from_ranks(&bpe, fast_ranks, relaxed, split, ascii);

        Ok(Self {
            bpe,
            corpus_identity,
            has_piece_boundaries,
            name: directory.display().to_string(),
            vocab_upper_bound: reserved_end,
            decoder,
            bos_token_id,
            eos_token_id,
            allowed_random_token_ids,
            special_token_ids,
            word_start_token_ids: OnceLock::new(),
            block_separator: OnceLock::new(),
            fast,
        })
    }
}

/// Read semantics-bearing JSON metadata, returning `None` only when the file
/// is genuinely absent or its JSON cannot be parsed.
///
/// A present unreadable, nonregular, or oversized file fails closed:
/// substituting default regexes, reserved slots, or special-token IDs could
/// silently change counts. `symlink_metadata` distinguishes a genuinely absent
/// path from a present nonregular entry without reopening it.
fn read_semantic_json<T: for<'de> Deserialize<'de>>(
    path: &Path,
) -> crate::model::exchange::TokenizerResult<Option<T>> {
    let Some(bytes) = super::metadata::read_bounded(path, super::metadata::MAX_METADATA_BYTES)?
    else {
        return match std::fs::symlink_metadata(path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Ok(_) => Err(crate::model::exchange::TokenizerError::Load(format!(
                "tiktoken metadata {} is present but unreadable or is not a regular file",
                path.display()
            ))),
            Err(error) => Err(crate::model::exchange::TokenizerError::Load(format!(
                "reading tiktoken metadata {}: {error}",
                path.display()
            ))),
        };
    };
    Ok(serde_json::from_slice(&bytes).ok())
}

/// Filter a local tiktoken vocabulary down to the oracle's valid random pool:
/// every registered non-special id. The oracle loads `tiktoken.model`
/// repositories through HF custom code whose `valid_token_ids` is
/// `range(vocab_size)` minus `all_special_ids`, which includes ids whose
/// standalone bytes are ill-formed UTF-8 (they lossy-decode to U+FFFD), so
/// only special/reserved slots and ids with no registered bytes are excluded.
fn native_allowed_random_token_ids(decoder: &[Vec<u8>], special_token_ids: &[bool]) -> Arc<[u32]> {
    decoder
        .iter()
        .enumerate()
        .filter_map(|(id, bytes)| {
            (!special_token_ids.get(id).copied().unwrap_or(false) && !bytes.is_empty())
                .then_some(id as u32)
        })
        .collect::<Vec<_>>()
        .into()
}

/// Extract the string content of a `bos_token`/`eos_token` field, tolerating
/// either a bare string or an `AddedToken`-style `{ "content": "…" }` object.
fn special_token_name(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(token) => Some(token.clone()),
        Value::Object(object) => object.get("content")?.as_str().map(str::to_owned),
        _ => None,
    }
}

impl TextTokenizer for NativeTiktokenTokenizer {
    fn encode_prompt_template(
        &self,
        _messages: &[Value],
        _add_generation_prompt: bool,
        _at: std::time::SystemTime,
    ) -> TokenizerResult<Option<Vec<u32>>> {
        Ok(None)
    }

    /// Tiktoken owns no chat template.
    fn render_chat_template(
        &self,
        _messages: &[Value],
        _add_generation_prompt: bool,
    ) -> TokenizerResult<Option<String>> {
        Ok(None)
    }

    fn create_preparation_counts(
        &self,
    ) -> Option<crate::model::exchange::PreparedContentCounts<'_>> {
        Some(crate::model::exchange::PreparedContentCounts::new(self))
    }

    fn corpus_cache_key(&self) -> Option<std::borrow::Cow<'static, str>> {
        Some(std::borrow::Cow::Owned(self.corpus_identity.clone()))
    }

    fn create_encoder(&self) -> Option<Box<dyn TextEncoder + '_>> {
        self.has_piece_boundaries
            .then(|| Box::new(BoundaryTextEncoder::new(self)) as Box<dyn TextEncoder>)
    }

    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        // `encode_with_special_tokens` recognizes the registered special tokens
        // in the input, matching Python `encode(allowed_special="all")`.
        if let Some(ids) = self.fast.as_ref().and_then(|fast| fast.encode(text)) {
            return Ok(ids);
        }
        encode_guarded(|| self.bpe.encode_with_special_tokens(text))
    }

    fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        self.decode_lossy(token_ids)
    }

    fn decode_lossy(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        // Reassemble raw per-id bytes and substitute ill-formed subsequences with
        // U+FFFD, matching Python `tiktoken`'s default `errors="replace"`. Ids at
        // or above the vocabulary bound have no bytes and are skipped.
        let mut bytes = Vec::with_capacity(token_ids.len().saturating_mul(4));
        for &id in token_ids {
            if let Some(token_bytes) = self.decoder.get(id as usize) {
                bytes.extend_from_slice(token_bytes);
            }
        }
        Ok(crate::tokenizers::lossy_string(bytes))
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    fn vocab_size(&self) -> Option<u32> {
        Some(self.vocab_upper_bound)
    }

    fn allowed_random_token_ids(&self) -> Option<Arc<[u32]>> {
        Some(self.allowed_random_token_ids.clone())
    }

    fn word_start_token_ids(&self) -> Option<Arc<HashSet<u32>>> {
        self.word_start_token_ids
            .get_or_init(|| {
                let ids: HashSet<u32> = self
                    .allowed_random_token_ids
                    .iter()
                    .filter_map(|id| {
                        self.decoder
                            .get(*id as usize)
                            .filter(|bytes| bytes.first() == Some(&b' '))
                            .map(|_| *id)
                    })
                    .collect();
                (!ids.is_empty()).then(|| Arc::new(ids))
            })
            .clone()
    }

    fn special_token_ids(&self) -> Option<Arc<[u32]>> {
        Some(self.special_token_ids.clone())
    }

    fn block_separation_token_id(&self) -> TokenizerResult<Option<u32>> {
        if let Some(separator) = self.block_separator.get() {
            return Ok(*separator);
        }
        let separator = select_block_separation_token_id(self)?;
        Ok(*self.block_separator.get_or_init(|| separator))
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_separator_is_a_cached_ordinary_newline_not_eos() {
        for encoding in [
            TiktokenEncoding::O200kBase,
            TiktokenEncoding::O200kHarmony,
            TiktokenEncoding::Cl100kBase,
            TiktokenEncoding::P50kBase,
            TiktokenEncoding::P50kEdit,
            TiktokenEncoding::R50kBase,
        ] {
            let tokenizer = TiktokenTokenizer::new(encoding);
            let newline = tokenizer.encode("\n").unwrap();
            let [newline_id] = newline.as_slice() else {
                panic!("{encoding} must encode a single newline token: {newline:?}");
            };
            assert!(!tokenizer.special_token_ids().unwrap().contains(newline_id));
            assert_eq!(tokenizer.decode(&newline).unwrap(), "\n");
            assert_eq!(
                tokenizer.block_separation_token_id().unwrap(),
                Some(*newline_id),
                "{encoding}"
            );
            assert_ne!(Some(*newline_id), tokenizer.eos_token_id());
            assert!(tokenizer.block_separator.get().is_some());
            assert_eq!(
                tokenizer.block_separation_token_id().unwrap(),
                Some(*newline_id)
            );
        }
    }

    #[test]
    fn builtin_word_starts_are_cached_space_prefixed_mergeable_ranks() {
        for encoding in [
            TiktokenEncoding::O200kBase,
            TiktokenEncoding::O200kHarmony,
            TiktokenEncoding::Cl100kBase,
            TiktokenEncoding::P50kBase,
            TiktokenEncoding::P50kEdit,
            TiktokenEncoding::R50kBase,
        ] {
            let tokenizer = TiktokenTokenizer::new(encoding);
            let starts = tokenizer.word_start_token_ids().unwrap();
            assert!(!starts.is_empty(), "{encoding}");
            for id in starts.iter() {
                let bytes = tokenizer
                    .bpe
                    ._decode_native_and_split(vec![*id])
                    .next()
                    .unwrap();
                assert_eq!(bytes.first(), Some(&b' '), "{encoding}: token {id}");
            }
            let leading = tokenizer.bpe.encode_ordinary(" hello");
            let continuation = tokenizer.bpe.encode_ordinary("hello");
            if let [id] = leading.as_slice() {
                assert!(starts.contains(id), "{encoding}: leading-space piece");
            }
            if let [id] = continuation.as_slice() {
                assert!(!starts.contains(id), "{encoding}: continuation piece");
            }
            assert!(Arc::ptr_eq(
                &starts,
                &tokenizer.word_start_token_ids().unwrap()
            ));
        }
    }

    #[test]
    fn oracle_o200k_word_start_set_matches_both_tiktoken_backends() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../contracts/dataset/v1/trace_hash_scalar_goldens.json"
        ))
        .unwrap();
        let oracle = &fixture["tokenizer_word_starts"]["o200k"];
        let expected_count = oracle["count"].as_u64().unwrap() as usize;
        let expected_hash = oracle["sha256"].as_str().unwrap();
        let bare_the = oracle["bare_the"].as_u64().unwrap() as u32;
        let space_whitespace = oracle["space_whitespace"].as_u64().unwrap() as u32;
        let matches = |actual: &HashSet<u32>| {
            use sha2::{Digest, Sha256};
            if actual.len() != expected_count {
                return false;
            }
            let mut sorted: Vec<_> = actual.iter().copied().collect();
            sorted.sort_unstable();
            format!("{:x}", Sha256::digest(serde_json::to_vec(&sorted).unwrap())) == expected_hash
        };

        let tokenizer = TiktokenTokenizer::builtin();
        let actual = tokenizer.word_start_token_ids().unwrap();
        assert!(matches(&actual), "builtin o200k set differs from oracle");
        let mut wrong = (*actual).clone();
        wrong.insert(bare_the);
        assert!(!matches(&wrong), "builtin bare-word control must fail");
        let mut wrong = (*actual).clone();
        wrong.remove(&space_whitespace);
        assert!(
            !matches(&wrong),
            "builtin whitespace exclusion control must fail"
        );

        let valid = tokenizer.allowed_random_token_ids().unwrap();
        let ranks = ranks_from_core_bpe(tokenizer.bpe, &valid);
        let mut ranks: Vec<_> = ranks.into_iter().collect();
        ranks.sort_unstable_by_key(|(_, id)| *id);
        let directory = tempfile::tempdir().unwrap();
        let model_path = directory.path().join("o200k.model");
        let model = ranks
            .into_iter()
            .map(|(bytes, id)| {
                format!(
                    "{} {}\n",
                    base64::engine::general_purpose::STANDARD.encode(bytes),
                    id
                )
            })
            .collect::<String>();
        std::fs::write(&model_path, model).unwrap();
        let native = NativeTiktokenTokenizer::from_model_file(&model_path, directory.path())
            .expect("native loader reads the real o200k ranks");
        let actual = native.word_start_token_ids().unwrap();
        assert!(matches(&actual), "native o200k set differs from oracle");
        let mut wrong = (*actual).clone();
        wrong.insert(bare_the);
        assert!(!matches(&wrong), "native bare-word control must fail");
        let mut wrong = (*actual).clone();
        wrong.remove(&space_whitespace);
        assert!(
            !matches(&wrong),
            "native whitespace exclusion control must fail"
        );
    }

    #[test]
    fn encode_guard_classifies_only_known_regex_runtime_panics() {
        for failure in [
            "RuntimeError(StackOverflow)",
            "RuntimeError(BacktrackLimitExceeded)",
        ] {
            let error =
                encode_guarded(|| panic!("called unwrap on an Err: {failure}")).unwrap_err();
            assert!(matches!(error, TokenizerError::Encode(_)));
            assert!(!error.to_string().contains(failure));
        }
        let unexpected = std::panic::catch_unwind(|| {
            encode_guarded(|| panic!("unrelated BacktrackLimitExceeded assertion"))
        });
        let payload = unexpected.expect_err("unrelated panics must resume unwinding");
        assert_eq!(
            payload.downcast_ref::<&str>().copied(),
            Some("unrelated BacktrackLimitExceeded assertion")
        );
        let opaque = std::panic::catch_unwind(|| encode_guarded(|| std::panic::panic_any(42_u32)));
        assert_eq!(opaque.unwrap_err().downcast_ref::<u32>(), Some(&42));
    }

    /// Write a minimal but format-faithful `tiktoken.model`: single-byte tokens
    /// for bytes 0..=255 (ranks 0..=255) plus a couple of multi-byte merges, so
    /// the base64-rank parser and BPE round-trip run without any pretrained asset.
    fn write_synthetic_tiktoken_model(dir: &Path) -> PathBuf {
        let engine = base64::engine::general_purpose::STANDARD;
        let mut content = String::new();
        for byte in 0u8..=255 {
            content.push_str(&format!("{} {}\n", engine.encode([byte]), byte as u32));
        }
        // A couple of higher-rank merges so encode produces multi-byte tokens.
        content.push_str(&format!("{} 256\n", engine.encode(b"hello")));
        content.push_str(&format!("{} 257\n", engine.encode(b" world")));
        let path = dir.join("tiktoken.model");
        std::fs::write(&path, content).unwrap();
        path
    }

    fn native_tiktoken_load_error(dir: &Path) -> String {
        match NativeTiktokenTokenizer::from_directory(dir) {
            Err(TokenizerError::Load(message)) => message,
            Err(error) => panic!("native tiktoken returned the wrong error: {error}"),
            Ok(_) => panic!("native tiktoken accepted invalid resource metadata"),
        }
    }

    #[test]
    fn native_tiktoken_round_trips_and_maps_special_tokens() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_tiktoken_model(dir.path());
        // Kimi-shaped config: special tokens declared in the reserved range that
        // follows the 258-token base vocab (max rank 257 -> num_base_tokens 258).
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
  "bos_token": "[BOS]",
  "eos_token": "[EOS]",
  "added_tokens_decoder": {
    "258": {"content": "[BOS]", "special": true},
    "259": {"content": "[EOS]", "special": true}
  }
}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "kimi_k2", "vocab_size": 512}"#,
        )
        .unwrap();

        let tokenizer = NativeTiktokenTokenizer::from_directory(dir.path()).unwrap();

        // Base-text round-trip through the parsed BPE.
        let text = "hello world";
        let ids = tokenizer.encode(text).unwrap();
        assert!(!ids.is_empty());
        assert_eq!(tokenizer.decode(&ids).unwrap(), text);

        // Special tokens resolve to their reserved ids and BOS/EOS are wired.
        assert_eq!(tokenizer.bos_token_id(), Some(258));
        assert_eq!(tokenizer.eos_token_id(), Some(259));
        assert_eq!(tokenizer.encode("[BOS]").unwrap(), vec![258]);
        assert_eq!(tokenizer.encode("[EOS]").unwrap(), vec![259]);
        let special_ids = tokenizer.special_token_ids().unwrap();
        assert_eq!(
            special_ids.as_ref(),
            (258..512).collect::<Vec<_>>().as_slice()
        );
        assert_eq!(tokenizer.block_separation_token_id().unwrap(), Some(10));
        assert_eq!(tokenizer.block_separation_token_id().unwrap(), Some(10));
        // vocab_size honors config.json vocab_size (reserved upper bound).
        assert_eq!(tokenizer.vocab_size(), Some(512));
        // Token counts are stable and match the encoded length (no network).
        let repeated = "hello world hello";
        assert_eq!(
            tokenizer.count(repeated).unwrap(),
            tokenizer.encode(repeated).unwrap().len()
        );
        assert_eq!(
            tokenizer.encode(repeated).unwrap(),
            tokenizer.encode(repeated).unwrap()
        );
        assert_eq!(
            tokenizer
                .decode(&tokenizer.encode(repeated).unwrap())
                .unwrap(),
            repeated
        );
    }

    #[test]
    fn native_cache_identity_and_piece_boundaries_cover_effective_configuration() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_tiktoken_model(dir.path());
        let first = NativeTiktokenTokenizer::from_directory(dir.path()).unwrap();
        let key = first.corpus_cache_key().unwrap();
        assert_eq!(
            Some(key.clone()),
            NativeTiktokenTokenizer::from_directory(dir.path())
                .unwrap()
                .corpus_cache_key()
        );
        for model_type in ["qwen", "kimi_k2", "kimi_k3"] {
            std::fs::write(
                dir.path().join("config.json"),
                format!(r#"{{"model_type":"{model_type}"}}"#),
            )
            .unwrap();
            let tokenizer = NativeTiktokenTokenizer::from_directory(dir.path()).unwrap();
            let mut cached = tokenizer.create_encoder().unwrap();
            for previous in 0_u8..=127 {
                for fragment in [
                    "",
                    " a",
                    "  ",
                    "\r\n",
                    "é",
                    "中",
                    "🙂",
                    "�",
                    "<|reserved_token_258|>",
                ] {
                    let text = format!("{fragment}{} Alpha{fragment} beta", char::from(previous));
                    assert_eq!(
                        cached.encode(&text).unwrap(),
                        tokenizer.encode(&text).unwrap(),
                        "{model_type}: {text:?}"
                    );
                }
            }
        }
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"added_tokens_decoder":{"258":{"content":"a Alpha","special":true}}}"#,
        )
        .unwrap();
        let special = NativeTiktokenTokenizer::from_directory(dir.path()).unwrap();
        assert_ne!(Some(key), special.corpus_cache_key());
        assert!(special.create_encoder().is_none());
        assert_eq!(special.encode("a Alpha").unwrap(), vec![258]);
    }

    #[test]
    fn native_tiktoken_word_starts_use_only_space_prefixed_mergeable_ranks() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_tiktoken_model(dir.path());
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"added_tokens_decoder":{"258":{"content":" special","special":true}}}"#,
        )
        .unwrap();
        let tokenizer = NativeTiktokenTokenizer::from_directory(dir.path()).unwrap();
        let starts = tokenizer.word_start_token_ids().unwrap();
        for id in starts.iter() {
            let bytes = &tokenizer.decoder[*id as usize];
            assert_eq!(
                bytes.first(),
                Some(&b' '),
                "token {id} must begin with a literal space, not ASCII whitespace {bytes:?}"
            );
        }
        assert!(!starts.contains(&9), "tab is not a word start");
        assert!(!starts.contains(&10), "newline is not a word start");
        assert!(
            starts.contains(&32),
            "the literal space byte is a word start"
        );
        assert!(starts.contains(&257), "the ' world' merge is a word start");
        assert!(!starts.contains(&256), "the 'hello' merge is not");
        assert!(
            !starts.contains(&258),
            "special-token strings are not mergeable ranks"
        );
        assert!(Arc::ptr_eq(
            &starts,
            &tokenizer.word_start_token_ids().unwrap()
        ));
    }

    #[test]
    fn native_tiktoken_allowed_random_tokens_exclude_only_reserved_ids() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_tiktoken_model(dir.path());
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
  "bos_token": "[BOS]",
  "eos_token": "[EOS]",
  "added_tokens_decoder": {
    "258": {"content": "[BOS]", "special": true},
    "259": {"content": "[EOS]", "special": true}
  }
}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "kimi_k2", "vocab_size": 512}"#,
        )
        .unwrap();

        let tokenizer = NativeTiktokenTokenizer::from_directory(dir.path()).unwrap();
        let allowed = tokenizer
            .allowed_random_token_ids()
            .expect("local tiktoken should expose an allowed token subset");

        assert!(allowed.contains(&65), "ASCII token should be allowed");
        assert!(
            allowed.contains(&256),
            "merged UTF-8 token should be allowed"
        );
        assert!(
            allowed.contains(&128),
            "ill-formed standalone UTF-8 ids lossy-decode to U+FFFD and are in \
             the oracle's valid pool (`range(vocab_size)` minus specials)"
        );
        assert!(
            !allowed.contains(&258),
            "reserved BOS token should be excluded"
        );
        assert!(
            !allowed.contains(&259),
            "reserved EOS token should be excluded"
        );
    }

    #[test]
    fn native_tiktoken_defaults_reserved_slots_without_config() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_tiktoken_model(dir.path());
        // No tokenizer_config.json / config.json: fall back to 256 reserved slots.
        let tokenizer = NativeTiktokenTokenizer::from_directory(dir.path()).unwrap();
        // num_base_tokens = 258 (max rank 257 + 1); + 256 reserved = 514.
        assert_eq!(tokenizer.vocab_size(), Some(514));
        assert_eq!(tokenizer.bos_token_id(), None);
        assert_eq!(
            tokenizer.decode(&tokenizer.encode("hi").unwrap()).unwrap(),
            "hi"
        );
        // An unnamed reserved slot decodes to its placeholder token.
        assert_eq!(
            tokenizer.encode("<|reserved_token_300|>").unwrap(),
            vec![300]
        );
    }

    /// Malformed JSON is a separate best-effort parse fallback, not an I/O or
    /// path-type failure. Both filenames retain that documented behavior.
    #[test]
    fn native_tiktoken_malformed_json_uses_documented_defaults() {
        for name in ["tokenizer_config.json", "config.json"] {
            let dir = tempfile::tempdir().unwrap();
            write_synthetic_tiktoken_model(dir.path());
            std::fs::write(dir.path().join(name), b"{not json").unwrap();
            let tokenizer = NativeTiktokenTokenizer::from_directory(dir.path()).unwrap();
            assert_eq!(tokenizer.vocab_size(), Some(514), "{name}");
        }
    }

    #[test]
    fn native_tiktoken_oversized_semantic_metadata_fails_closed() {
        for name in ["tokenizer_config.json", "config.json"] {
            let dir = tempfile::tempdir().unwrap();
            write_synthetic_tiktoken_model(dir.path());
            let path = dir.path().join(name);
            // A VALID document past the bound, so failure cannot come from JSON
            // parsing: the semantics-bearing read bound must abort the load.
            let document = super::super::metadata::oversized_valid_json_document();
            serde_json::from_str::<Value>(&document)
                .expect("the oversized fixture must be valid JSON");
            std::fs::write(&path, &document).unwrap();
            let error = match NativeTiktokenTokenizer::from_directory(dir.path()) {
                Ok(_) => panic!("oversized {name} must not degrade to defaults"),
                Err(error) => error.to_string(),
            };
            assert!(
                error.contains(name) && error.contains("read bound"),
                "{name}: {error}"
            );
        }
    }

    /// Both semantics-bearing filenames fail closed for every kind of present
    /// nonregular entry; only a genuinely absent path may use defaults.
    #[cfg(unix)]
    #[test]
    fn native_tiktoken_nonregular_semantic_metadata_fails_closed() {
        use std::os::unix::ffi::OsStrExt;
        for name in ["tokenizer_config.json", "config.json"] {
            for entry_kind in ["directory", "dangling-symlink", "fifo"] {
                let dir = tempfile::tempdir().unwrap();
                write_synthetic_tiktoken_model(dir.path());
                let path = dir.path().join(name);
                match entry_kind {
                    "directory" => std::fs::create_dir(&path).unwrap(),
                    "dangling-symlink" => {
                        std::os::unix::fs::symlink(dir.path().join("missing"), &path).unwrap();
                    }
                    "fifo" => {
                        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes())
                            .expect("a tempdir path contains no interior NUL");
                        // SAFETY: `c_path` is a valid NUL-terminated path and
                        // `mkfifo` only creates the named FIFO with this mask.
                        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
                    }
                    _ => panic!("unexpected test case"),
                }
                let message = native_tiktoken_load_error(dir.path());
                assert!(
                    message.contains(name)
                        && message.contains("present")
                        && message.contains("not a regular file"),
                    "{name} as {entry_kind} must fail closed: {message}"
                );
            }
        }
    }

    #[test]
    fn native_tiktoken_rejects_excessive_dense_vocabulary_metadata() {
        let cap_plus_one = MAX_NATIVE_TIKTOKEN_VOCAB_SIZE + 1;
        for (metadata_name, metadata, rejected) in [
            (
                "config.json",
                format!(r#"{{"vocab_size":{cap_plus_one}}}"#),
                cap_plus_one,
            ),
            (
                "config.json",
                r#"{"vocab_size":4294967295}"#.to_owned(),
                u32::MAX,
            ),
            (
                "tokenizer_config.json",
                r#"{"added_tokens_decoder":{"4294967295":{"content":"[BAD]"}}}"#.to_owned(),
                u32::MAX,
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_synthetic_tiktoken_model(dir.path());
            std::fs::write(dir.path().join(metadata_name), metadata).unwrap();

            let message = native_tiktoken_load_error(dir.path());
            assert!(message.contains(&rejected.to_string()), "{message}");
            assert!(
                message.contains(&MAX_NATIVE_TIKTOKEN_VOCAB_SIZE.to_string()),
                "{message}"
            );
            assert!(
                !message.contains("Some(") && !message.contains("None"),
                "{message}"
            );
        }
    }

    #[test]
    fn native_tiktoken_rejects_huge_base_rank() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_synthetic_tiktoken_model(dir.path());
        let mut content = std::fs::read_to_string(&path).unwrap();
        content.push_str("AAAA 4294967295\n");
        std::fs::write(path, content).unwrap();

        let message = native_tiktoken_load_error(dir.path());
        assert!(
            message.contains("base vocabulary ends at 4294967295"),
            "{message}"
        );
        assert!(
            message.contains(&MAX_NATIVE_TIKTOKEN_VOCAB_SIZE.to_string()),
            "{message}"
        );
    }

    #[test]
    fn native_tiktoken_rejects_reserved_token_cap_plus_one() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_tiktoken_model(dir.path());
        let reserved_count = MAX_NATIVE_TIKTOKEN_RESERVED_TOKENS + 1;
        let vocab_size = 258 + reserved_count;
        std::fs::write(
            dir.path().join("config.json"),
            format!(r#"{{"vocab_size":{vocab_size}}}"#),
        )
        .unwrap();

        let message = native_tiktoken_load_error(dir.path());
        assert!(
            message.contains(&format!("reserved token count {reserved_count}")),
            "{message}"
        );
        assert!(
            message.contains(&MAX_NATIVE_TIKTOKEN_RESERVED_TOKENS.to_string()),
            "{message}"
        );
    }

    #[test]
    fn native_tiktoken_rejects_special_token_byte_cap_plus_one() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_tiktoken_model(dir.path());
        std::fs::write(dir.path().join("config.json"), r#"{"vocab_size":259}"#).unwrap();
        let rejected_bytes = MAX_NATIVE_TIKTOKEN_SPECIAL_TOKEN_BYTES + 1;
        let metadata = serde_json::json!({
            "added_tokens_decoder": {
                "258": {
                    "content": "x".repeat(rejected_bytes as usize),
                    "special": true
                }
            }
        });
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::to_vec(&metadata).unwrap(),
        )
        .unwrap();

        let message = native_tiktoken_load_error(dir.path());
        assert!(
            message.contains(&format!("effective special-token bytes {rejected_bytes}")),
            "{message}"
        );
        assert!(
            message.contains(&MAX_NATIVE_TIKTOKEN_SPECIAL_TOKEN_BYTES.to_string()),
            "{message}"
        );
    }

    #[test]
    fn native_tiktoken_bounds_admit_exact_limits() {
        let empty = FxHashMap::default();
        assert_eq!(
            native_tiktoken_reserved_end(
                MAX_NATIVE_TIKTOKEN_VOCAB_SIZE,
                Some(MAX_NATIVE_TIKTOKEN_VOCAB_SIZE),
                &empty,
            )
            .unwrap(),
            MAX_NATIVE_TIKTOKEN_VOCAB_SIZE
        );

        let num_base_tokens = 258;
        let reserved_end = native_tiktoken_reserved_end(
            num_base_tokens,
            Some(num_base_tokens + MAX_NATIVE_TIKTOKEN_RESERVED_TOKENS),
            &empty,
        )
        .unwrap();
        assert_eq!(
            reserved_end - num_base_tokens,
            MAX_NATIVE_TIKTOKEN_RESERVED_TOKENS
        );
        let placeholder_bytes =
            native_tiktoken_special_token_bytes(num_base_tokens, reserved_end, &empty).unwrap();
        assert!(placeholder_bytes < MAX_NATIVE_TIKTOKEN_SPECIAL_TOKEN_BYTES);

        let mut added = FxHashMap::default();
        added.insert(
            num_base_tokens,
            TiktokenAddedToken {
                content: "x".repeat(MAX_NATIVE_TIKTOKEN_SPECIAL_TOKEN_BYTES as usize),
                special: true,
            },
        );
        assert_eq!(
            native_tiktoken_special_token_bytes(num_base_tokens, num_base_tokens + 1, &added)
                .unwrap(),
            MAX_NATIVE_TIKTOKEN_SPECIAL_TOKEN_BYTES
        );
    }

    #[test]
    fn native_tiktoken_loads_kimi_audio_special_shape() {
        const NUM_BASE_TOKENS: u32 = 258;
        const SPECIAL_COUNT: u32 = 16_805;
        const SPECIAL_BYTES: usize = 418_708;

        let dir = tempfile::tempdir().unwrap();
        write_synthetic_tiktoken_model(dir.path());
        let reserved_end = NUM_BASE_TOKENS + SPECIAL_COUNT;
        let common_len = SPECIAL_BYTES / SPECIAL_COUNT as usize;
        let longer_count = SPECIAL_BYTES % SPECIAL_COUNT as usize;
        let mut effective_bytes = 0_usize;
        let added_tokens: serde_json::Map<String, Value> = (NUM_BASE_TOKENS..reserved_end)
            .map(|id| {
                let index = (id - NUM_BASE_TOKENS) as usize;
                let len = common_len + usize::from(index < longer_count);
                let mut content = format!("<|audio_{id:05}_");
                while content.len() < len - 2 {
                    content.push('x');
                }
                content.push_str("|>");
                assert_eq!(content.len(), len);
                effective_bytes += len;
                (
                    id.to_string(),
                    serde_json::json!({"content": content, "special": true}),
                )
            })
            .collect();
        assert_eq!(effective_bytes, SPECIAL_BYTES);
        std::fs::write(
            dir.path().join("config.json"),
            format!(r#"{{"vocab_size":{reserved_end}}}"#),
        )
        .unwrap();
        let metadata = serde_json::json!({"added_tokens_decoder": added_tokens});
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::to_vec(&metadata).unwrap(),
        )
        .unwrap();

        let tokenizer = NativeTiktokenTokenizer::from_directory(dir.path()).unwrap();
        assert_eq!(tokenizer.vocab_size(), Some(reserved_end));
    }

    #[test]
    fn native_tiktoken_loads_exact_resource_limits() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_synthetic_tiktoken_model(dir.path());
        let num_base_tokens = MAX_NATIVE_TIKTOKEN_VOCAB_SIZE - MAX_NATIVE_TIKTOKEN_RESERVED_TOKENS;
        let mut model = std::fs::read_to_string(&path).unwrap();
        model.push_str(&format!("AAAA {}\n", num_base_tokens - 1));
        std::fs::write(path, model).unwrap();

        let reserved_end = MAX_NATIVE_TIKTOKEN_VOCAB_SIZE;
        let empty = FxHashMap::default();
        let placeholder_bytes =
            native_tiktoken_special_token_bytes(num_base_tokens, reserved_end, &empty).unwrap();
        let replaced_placeholder = reserved_token_placeholder_len(num_base_tokens) as u64;
        let named_len = (MAX_NATIVE_TIKTOKEN_SPECIAL_TOKEN_BYTES + replaced_placeholder
            - placeholder_bytes) as usize;
        let effective_bytes = placeholder_bytes - replaced_placeholder + named_len as u64;
        assert_eq!(effective_bytes, MAX_NATIVE_TIKTOKEN_SPECIAL_TOKEN_BYTES);
        let metadata = serde_json::json!({
            "added_tokens_decoder": {
                (num_base_tokens.to_string()): {
                    "content": "x".repeat(named_len),
                    "special": true
                }
            }
        });
        std::fs::write(
            dir.path().join("config.json"),
            format!(r#"{{"vocab_size":{reserved_end}}}"#),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::to_vec(&metadata).unwrap(),
        )
        .unwrap();

        let tokenizer = NativeTiktokenTokenizer::from_directory(dir.path()).unwrap();
        assert_eq!(tokenizer.vocab_size(), Some(MAX_NATIVE_TIKTOKEN_VOCAB_SIZE));
    }

    #[test]
    fn find_tiktoken_model_file_discovers_named_variants() {
        let dir = tempfile::tempdir().unwrap();
        assert!(find_tiktoken_model_file(dir.path()).unwrap().is_none());
        std::fs::write(dir.path().join("qwen.tiktoken"), "AAAA 0\n").unwrap();
        assert!(
            find_tiktoken_model_file(dir.path())
                .unwrap()
                .unwrap()
                .extension()
                .is_some_and(|ext| ext == "tiktoken")
        );
    }

    #[test]
    fn ambiguous_wildcard_tiktoken_files_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        // Create in reverse lexical order: directory iteration order must not
        // select the vocabulary or determine the diagnostic's candidate order.
        std::fs::write(dir.path().join("zeta.tiktoken"), "AAAA 0\n").unwrap();
        std::fs::write(dir.path().join("alpha.tiktoken"), "AAAA 0\n").unwrap();
        let error = match NativeTiktokenTokenizer::from_directory(dir.path()) {
            Ok(_) => panic!("two wildcard vocabularies must not be guessed between"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("ambiguous"), "{error}");
        let alpha = error.find("alpha.tiktoken").expect("first candidate");
        let zeta = error.find("zeta.tiktoken").expect("second candidate");
        assert!(alpha < zeta, "candidates must be sorted: {error}");
    }

    #[test]
    fn explicit_tiktoken_filename_has_documented_precedence_over_wildcards() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("tiktoken.model"), "AAAA 0\n").unwrap();
        std::fs::write(dir.path().join("zeta.tiktoken"), "AAAA 0\n").unwrap();
        std::fs::write(dir.path().join("alpha.tiktoken"), "AAAA 0\n").unwrap();
        NativeTiktokenTokenizer::from_directory(dir.path())
            .expect("an explicit conventional filename is unambiguous");
    }

    /// A sparse primary vocabulary one byte beyond the shared tokenizer-file
    /// budget must be rejected by the bounded public loader, not read to EOF.
    #[test]
    fn oversized_tiktoken_model_fails_at_read_bound() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tiktoken.model");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(512 * 1024 * 1024 + 1).unwrap();
        drop(file);

        let error = match NativeTiktokenTokenizer::from_model_file(&path, directory.path()) {
            Ok(_) => panic!("an oversized tiktoken model must fail closed"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("536870912-byte read bound"), "{error}");
    }

    #[test]
    fn edge_cl100k_large_text_returns_tokens_or_a_typed_encode_error() {
        let tokenizer = TiktokenTokenizer::new(TiktokenEncoding::Cl100kBase);
        let text = "a".repeat(1024 * 1024);
        match tokenizer.encode(&text) {
            Ok(ids) => assert_eq!(tokenizer.decode(&ids).unwrap(), text),
            Err(TokenizerError::Encode(message)) => {
                assert!(message.contains("tiktoken encoding failed"), "{message}");
                assert!(
                    !message.contains(&text[..128]),
                    "input must not enter diagnostics"
                );
            }
            Err(error) => panic!("unexpected error: {error}"),
        }
        let small = "hello, 世界";
        assert_eq!(
            tokenizer.decode(&tokenizer.encode(small).unwrap()).unwrap(),
            small
        );
    }

    #[test]
    fn edge_local_tiktoken_large_text_returns_tokens_or_a_typed_encode_error() {
        let directory = tempfile::tempdir().unwrap();
        write_synthetic_tiktoken_model(directory.path());
        let tokenizer = NativeTiktokenTokenizer::from_directory(directory.path()).unwrap();
        let text = "a".repeat(1024 * 1024);
        match tokenizer.encode(&text) {
            Ok(ids) => assert_eq!(tokenizer.decode(&ids).unwrap(), text),
            Err(TokenizerError::Encode(message)) => {
                assert!(message.contains("tiktoken encoding failed"), "{message}");
            }
            Err(error) => panic!("unexpected error: {error}"),
        }
        assert_eq!(
            tokenizer
                .decode(&tokenizer.encode("hello world").unwrap())
                .unwrap(),
            "hello world"
        );
    }

    #[test]
    fn builtin_is_exact_and_round_trips_unicode() {
        let tokenizer = TiktokenTokenizer::builtin();
        let text = "hello, 世界";
        let tokens = tokenizer.encode(text).unwrap();
        assert!(!tokens.is_empty());
        assert_eq!(tokenizer.decode(&tokens).unwrap(), text);
        assert_eq!(tokenizer.name(), "o200k_base");
        assert!(tokenizer.eos_token_id().is_some());
    }

    #[test]
    fn encoding_names_match_the_oracle_routing_set_exactly() {
        for (name, expected) in [
            ("builtin", TiktokenEncoding::O200kBase),
            ("o200k_base", TiktokenEncoding::O200kBase),
            ("o200k_harmony", TiktokenEncoding::O200kHarmony),
            ("cl100k_base", TiktokenEncoding::Cl100kBase),
            ("p50k_base", TiktokenEncoding::P50kBase),
            ("p50k_edit", TiktokenEncoding::P50kEdit),
            ("r50k_base", TiktokenEncoding::R50kBase),
        ] {
            assert_eq!(
                name.parse::<TiktokenEncoding>().unwrap(),
                expected,
                "{name} must resolve to {expected}"
            );
        }
        // The oracle routes on case-sensitive `TIKTOKEN_ENCODING_NAMES`
        // membership with no hyphen aliasing (tokenizer.py), so these
        // spellings go to Hugging Face there. Accepting them here would
        // silently count with a different tokenizer.
        for rejected in [
            "CL100K-BASE",
            "CL100K_BASE",
            "Cl100k_Base",
            "cl100k-base",
            "BUILTIN",
            "Builtin",
            "O200K_BASE",
            "P50K-BASE",
            "R50K-BASE",
            "unknown",
        ] {
            assert!(
                rejected.parse::<TiktokenEncoding>().is_err(),
                "{rejected} must not resolve to a built-in encoding"
            );
        }
    }

    #[test]
    fn corpus_cache_identity_is_stable_and_encoding_specific() {
        let mut keys = std::collections::HashSet::new();
        for encoding in [
            TiktokenEncoding::O200kBase,
            TiktokenEncoding::O200kHarmony,
            TiktokenEncoding::Cl100kBase,
            TiktokenEncoding::P50kBase,
            TiktokenEncoding::P50kEdit,
            TiktokenEncoding::R50kBase,
        ] {
            let first = TiktokenTokenizer::new(encoding).corpus_cache_key().unwrap();
            assert!(matches!(first, std::borrow::Cow::Borrowed(_)));
            assert_eq!(
                Some(first.clone()),
                TiktokenTokenizer::new(encoding).corpus_cache_key()
            );
            assert!(keys.insert(first));
        }
    }

    // ---- Oracle golden pins ------------------------------------
    //
    // Vectors witnessed from the pinned Python oracle (62510dc2b, tiktoken 0.14.0). The
    // oracle's `_TiktokenAdapter`
    // encodes with `allowed_special="all"`, so special-token text encodes
    // atomically.

    /// Shared corpus battery positions used by the golden table.
    const GOLDEN_BATTERY: &[&str] = &[
        "hello, world",
        "Hello, 世界",
        "🚀✨👍",
        "<|endoftext|>",
        "def f(x):\n    return x * 2\n",
        "café naïve résumé",
    ];

    /// Oracle `Tokenizer.from_pretrained(<encoding>).encode(text)` per battery
    /// position, for every routable tiktoken name (`builtin` resolves to
    /// `o200k_base` and is covered by that row).
    const GOLDEN_ENCODE: &[(TiktokenEncoding, &[&[u32]])] = &[
        (
            TiktokenEncoding::O200kBase,
            &[
                &[24912, 11, 2375],
                &[13225, 11, 185558],
                &[112927, 222, 97375, 82514],
                &[199999],
                &[1314, 285, 4061, 1883, 271, 622, 1215, 425, 220, 17, 198],
                &[66, 103112, 153475, 737, 140184],
            ],
        ),
        (
            TiktokenEncoding::O200kHarmony,
            &[
                &[24912, 11, 2375],
                &[13225, 11, 185558],
                &[112927, 222, 97375, 82514],
                &[199999],
                &[1314, 285, 4061, 1883, 271, 622, 1215, 425, 220, 17, 198],
                &[66, 103112, 153475, 737, 140184],
            ],
        ),
        (
            TiktokenEncoding::Cl100kBase,
            &[
                &[15339, 11, 1917],
                &[9906, 11, 220, 3574, 244, 98220],
                &[9468, 248, 222, 38798, 101, 9468, 239, 235],
                &[100257],
                &[755, 282, 2120, 997, 262, 471, 865, 353, 220, 17, 198],
                &[936, 59958, 95980, 588, 9517, 1264, 978],
            ],
        ),
        (
            TiktokenEncoding::P50kBase,
            &[
                &[31373, 11, 995],
                &[15496, 11, 220, 10310, 244, 45911, 234],
                &[8582, 248, 222, 26486, 101, 41840, 235],
                &[50256],
                &[
                    4299, 277, 7, 87, 2599, 198, 50258, 1441, 2124, 1635, 362, 198,
                ],
                &[66, 1878, 2634, 41492, 40560, 16345, 2634],
            ],
        ),
        (
            TiktokenEncoding::P50kEdit,
            &[
                &[31373, 11, 995],
                &[15496, 11, 220, 10310, 244, 45911, 234],
                &[8582, 248, 222, 26486, 101, 41840, 235],
                &[50256],
                &[
                    4299, 277, 7, 87, 2599, 198, 50258, 1441, 2124, 1635, 362, 198,
                ],
                &[66, 1878, 2634, 41492, 40560, 16345, 2634],
            ],
        ),
        (
            TiktokenEncoding::R50kBase,
            &[
                &[31373, 11, 995],
                &[15496, 11, 220, 10310, 244, 45911, 234],
                &[8582, 248, 222, 26486, 101, 41840, 235],
                &[50256],
                &[
                    4299, 277, 7, 87, 2599, 198, 220, 220, 220, 1441, 2124, 1635, 362, 198,
                ],
                &[66, 1878, 2634, 41492, 40560, 16345, 2634],
            ],
        ),
    ];

    #[test]
    fn builtin_encodings_match_oracle_golden_vectors() {
        for (encoding, expected) in GOLDEN_ENCODE {
            let tokenizer = TiktokenTokenizer::new(*encoding);
            for (text, expected_ids) in GOLDEN_BATTERY.iter().zip(expected.iter()) {
                assert_eq!(
                    tokenizer.encode(text).unwrap().as_slice(),
                    *expected_ids,
                    "{encoding} encode({text:?}) diverged from the oracle"
                );
            }
        }
    }

    /// Oracle id-space facts per encoding: `vocab_size`, EOS (`eot_token`; BOS is
    /// always `None` for tiktoken), and the count of decodable non-special ids
    /// (`valid_token_ids`) and decodable ids overall (`all_token_ids`).
    const GOLDEN_ID_SPACE: &[(TiktokenEncoding, u32, u32, usize, usize)] = &[
        (
            TiktokenEncoding::O200kBase,
            200_019,
            199_999,
            199_998,
            200_000,
        ),
        (
            TiktokenEncoding::O200kHarmony,
            201_088,
            199_999,
            199_998,
            201_088,
        ),
        (
            TiktokenEncoding::Cl100kBase,
            100_277,
            100_257,
            100_256,
            100_261,
        ),
        (TiktokenEncoding::P50kBase, 50_281, 50_256, 50_280, 50_281),
        (TiktokenEncoding::P50kEdit, 50_284, 50_256, 50_280, 50_284),
        (TiktokenEncoding::R50kBase, 50_257, 50_256, 50_256, 50_257),
    ];

    #[test]
    fn builtin_encoding_id_space_matches_oracle() {
        for (encoding, vocab_size, eos, valid_len, all_len) in GOLDEN_ID_SPACE {
            let tokenizer = TiktokenTokenizer::new(*encoding);
            assert_eq!(tokenizer.vocab_size(), Some(*vocab_size), "{encoding}");
            assert_eq!(tokenizer.eos_token_id(), Some(*eos), "{encoding}");
            assert_eq!(tokenizer.bos_token_id(), None, "{encoding}");
            assert_eq!(tokenizer.num_special_tokens_to_add(), 0, "{encoding}");
            assert_eq!(
                tokenizer.allowed_random_token_ids().map(|ids| ids.len()),
                Some(*valid_len),
                "{encoding} valid pool size"
            );
            assert_eq!(
                tokenizer.all_decodable_token_ids().map(|ids| ids.len()),
                Some(*all_len),
                "{encoding} all-decodable pool size"
            );
        }
    }

    /// The oracle raises `KeyError` ("Invalid token for decoding: N") for gap,
    /// at-vocab, and beyond-vocab ids; the native strict decode must surface a
    /// typed error (never a panic) for the same ids.
    #[test]
    fn builtin_strict_decode_of_undecodable_ids_is_an_error_not_a_panic() {
        let tokenizer = TiktokenTokenizer::builtin();
        for id in [199_998, 200_001, 200_019, 201_019] {
            assert!(
                tokenizer.decode(&[id]).is_err(),
                "strict decode of undecodable id {id} must error"
            );
        }
    }

    #[test]
    fn builtin_decode_lossy_rejects_all_gap_and_out_of_vocab_ids() {
        for pool in ORACLE_ID_POOLS {
            let tokenizer = TiktokenTokenizer::new(pool.encoding);
            for id in
                pool.gaps
                    .iter()
                    .copied()
                    .chain([pool.vocab_size, pool.vocab_size + 1, u32::MAX])
            {
                // Include malformed UTF-8 before and after the unknown id: the
                // whole array must be validated before lossy reconstruction.
                for ids in [vec![id], vec![94, id], vec![id, 94], vec![0, id, 0]] {
                    let strict = tokenizer.decode(&ids).unwrap_err();
                    let lossy = tokenizer.decode_lossy(&ids).unwrap_err();
                    assert!(matches!(lossy, TokenizerError::Decode(_)));
                    assert_eq!(
                        lossy.to_string(),
                        strict.to_string(),
                        "{} {ids:?}",
                        pool.encoding
                    );
                }
            }
        }
    }

    #[test]
    fn builtin_decode_lossy_round_trips_valid_ids_for_every_encoding() {
        for (encoding, _) in GOLDEN_ENCODE {
            let tokenizer = TiktokenTokenizer::new(*encoding);
            assert_eq!(tokenizer.decode_lossy(&[]).unwrap(), "");
            for text in GOLDEN_BATTERY {
                let ids = tokenizer.encode(text).unwrap();
                assert_eq!(tokenizer.decode_lossy(&ids).unwrap(), *text, "{encoding}");
                assert_eq!(tokenizer.decode(&ids).unwrap(), *text, "{encoding}");
            }
            for name in tokenizer.bpe.special_tokens() {
                let ids = tokenizer.encode(name).unwrap();
                assert_eq!(tokenizer.decode_lossy(&ids).unwrap(), name, "{encoding}");
            }
            assert!(matches!(
                tokenizer.decode(&[94]),
                Err(TokenizerError::Decode(_))
            ));
            assert_eq!(tokenizer.decode_lossy(&[94]).unwrap(), "\u{FFFD}");
        }
    }

    /// Byte-level BPE windows can start mid-codepoint; the oracle's tiktoken
    /// decode substitutes U+FFFD (`errors="replace"`), and the native lossy
    /// decode must do the same rather than failing. Oracle witnesses for
    /// `o200k_base`: token id 94 is the bare byte 0xA1 (ill-formed alone) and
    /// `decode([94]) == "\u{FFFD}"`; `decode([94, 95]) == "\u{FFFD}\u{FFFD}"`.
    #[test]
    fn builtin_decode_lossy_replaces_ill_formed_utf8() {
        let tokenizer = TiktokenTokenizer::builtin();
        assert_eq!(tokenizer.decode_lossy(&[94]).unwrap(), "\u{FFFD}");
        assert_eq!(
            tokenizer.decode_lossy(&[94, 95]).unwrap(),
            "\u{FFFD}\u{FFFD}"
        );
        // Well-formed multi-byte tokens still decode exactly.
        let ids = tokenizer.encode("世界").unwrap();
        assert_eq!(tokenizer.decode_lossy(&ids).unwrap(), "世界");
    }

    /// The decode seam consumes the id slice directly. tiktoken-rs 0.10 takes
    /// `&[Rank]` for `decode` and exposes the fallible `decode_bytes`, so the
    /// tokenizer must match the dependency's own slice-based decode with no
    /// caller-side copy. This test does not compile against the pre-bump
    /// dependency (0.9.1 took `Vec<Rank>` and kept `decode_bytes` private),
    /// which is what pins the copy removal.
    #[test]
    fn builtin_decode_matches_dependency_slice_api_for_every_encoding() {
        for (encoding, _) in GOLDEN_ENCODE {
            let tokenizer = TiktokenTokenizer::new(*encoding);
            for text in GOLDEN_BATTERY {
                let ids = tokenizer.encode(text).unwrap();
                assert_eq!(
                    tokenizer.decode(&ids).unwrap(),
                    tokenizer.bpe.decode(&ids).unwrap(),
                    "{encoding}: strict decode diverged on {text:?}"
                );
                assert_eq!(
                    tokenizer.decode_lossy(&ids).unwrap(),
                    crate::tokenizers::lossy_string(tokenizer.bpe.decode_bytes(&ids).unwrap()),
                    "{encoding}: lossy decode diverged on {text:?}"
                );
            }
            for name in tokenizer.bpe.special_tokens() {
                let ids = tokenizer.encode(name).unwrap();
                assert_eq!(tokenizer.decode(&ids).unwrap(), name, "{encoding}");
                assert_eq!(tokenizer.decode_lossy(&ids).unwrap(), name, "{encoding}");
            }
        }
    }

    /// The copy-free lossy path must be byte-identical to the pre-bump
    /// algorithm (per-token byte split, reassembled, then lossily decoded) for
    /// every decodable id in every built-in encoding, including ids whose bytes
    /// are ill-formed UTF-8.
    #[test]
    fn builtin_decode_lossy_matches_pre_bump_algorithm_for_every_decodable_id() {
        for (encoding, _) in GOLDEN_ENCODE {
            let tokenizer = TiktokenTokenizer::new(*encoding);
            let ids = tokenizer
                .all_decodable_token_ids()
                .expect("builtin exposes decodable ids");
            for &id in ids.iter() {
                let expected = crate::tokenizers::lossy_string(
                    tokenizer
                        .bpe
                        ._decode_native_and_split(vec![id])
                        .flatten()
                        .collect::<Vec<u8>>(),
                );
                assert_eq!(
                    tokenizer.decode_lossy(&[id]).unwrap(),
                    expected,
                    "{encoding}: lossy decode of id {id} diverged"
                );
            }
        }
    }

    /// Oracle `valid_token_ids` pool composition per encoding. Gaps are
    /// decodable nowhere; specials decode but are excluded from random
    /// sampling. Witnessed from the pinned oracle (`Tokenizer.valid_token_ids`,
    /// `all_special_ids`, `all_token_ids` over `range(vocab_size)`).
    struct OracleIdPool {
        encoding: TiktokenEncoding,
        vocab_size: u32,
        valid_len: usize,
        specials: &'static [u32],
        gaps: &'static [u32],
    }

    const ORACLE_ID_POOLS: &[OracleIdPool] = &[
        OracleIdPool {
            encoding: TiktokenEncoding::O200kBase,
            vocab_size: 200_019,
            valid_len: 199_998,
            specials: &[199_999, 200_018],
            gaps: &[
                199_998, 200_000, 200_001, 200_002, 200_003, 200_004, 200_005, 200_006, 200_007,
                200_008, 200_009, 200_010, 200_011, 200_012, 200_013, 200_014, 200_015, 200_016,
                200_017,
            ],
        },
        OracleIdPool {
            encoding: TiktokenEncoding::O200kHarmony,
            vocab_size: 201_088,
            valid_len: 199_998,
            // 1090 contiguous specials 199_998..=201_087; covered by the harmony test below
            specials: &[],
            gaps: &[],
        },
        OracleIdPool {
            encoding: TiktokenEncoding::Cl100kBase,
            vocab_size: 100_277,
            valid_len: 100_256,
            specials: &[100_257, 100_258, 100_259, 100_260, 100_276],
            gaps: &[
                100_256, 100_261, 100_262, 100_263, 100_264, 100_265, 100_266, 100_267, 100_268,
                100_269, 100_270, 100_271, 100_272, 100_273, 100_274, 100_275,
            ],
        },
        OracleIdPool {
            encoding: TiktokenEncoding::P50kBase,
            vocab_size: 50_281,
            valid_len: 50_280,
            specials: &[50_256],
            gaps: &[],
        },
        OracleIdPool {
            encoding: TiktokenEncoding::P50kEdit,
            vocab_size: 50_284,
            valid_len: 50_280,
            specials: &[50_256, 50_281, 50_282, 50_283],
            gaps: &[],
        },
        OracleIdPool {
            encoding: TiktokenEncoding::R50kBase,
            vocab_size: 50_257,
            valid_len: 50_256,
            specials: &[50_256],
            gaps: &[],
        },
    ];

    /// VLLM-style random-corpus sampling must draw from the oracle's
    /// `valid_token_ids` pool (decodable, non-special ids only). Sampling the
    /// full `0..vocab_size` range instead would admit undecodable gap ids (a
    /// later decode surfaces them as errors) and special ids the oracle never
    /// emits in synthetic prompts.
    #[test]
    fn builtin_allowed_random_token_ids_match_oracle_valid_pool() {
        for OracleIdPool {
            encoding,
            vocab_size,
            valid_len,
            specials,
            gaps,
        } in ORACLE_ID_POOLS
        {
            let tokenizer = TiktokenTokenizer::new(*encoding);
            let allowed = tokenizer
                .allowed_random_token_ids()
                .expect("builtin tiktoken must expose the oracle valid-token pool");
            assert_eq!(
                allowed.len(),
                *valid_len,
                "{encoding}: pool size diverged from oracle valid_token_ids"
            );
            let mut sorted = allowed.to_vec();
            sorted.sort_unstable();
            assert_eq!(
                allowed.as_ref(),
                sorted.as_slice(),
                "{encoding}: pool must be sorted like the oracle's"
            );
            for id in specials.iter() {
                assert!(
                    !allowed.contains(id),
                    "{encoding}: special id {id} must not be sampleable"
                );
            }
            for id in gaps.iter() {
                assert!(
                    !allowed.contains(id),
                    "{encoding}: undecodable gap id {id} must not be sampleable"
                );
            }
            assert!(
                allowed.iter().all(|id| *id < *vocab_size),
                "{encoding}: pool ids must stay below vocab_size"
            );
        }
    }

    /// Harmony fills its reserved range with named special tokens (the oracle
    /// reports 1090 specials, 199_998..=201_087, and no gap ids): the valid
    /// pool is exactly the 199_998 base ranks.
    #[test]
    fn harmony_allowed_random_token_ids_exclude_the_reserved_range() {
        let tokenizer = TiktokenTokenizer::new(TiktokenEncoding::O200kHarmony);
        let allowed = tokenizer
            .allowed_random_token_ids()
            .expect("harmony must expose the oracle valid-token pool");
        assert_eq!(allowed.len(), 199_998);
        assert!(
            allowed.iter().all(|id| *id < 199_998),
            "harmony valid pool must exclude every reserved-range special"
        );
    }

    // ---- Linear-time fast path --------------------------------------------

    /// Every relaxed constant must be exactly its pinned pattern with the
    /// lookahead alternative removed. If a dependency upgrade rewords a
    /// pattern, this fails before any id can drift.
    #[test]
    fn relaxed_patterns_match_the_pinned_split() {
        let o200k = tiktoken_rs::O200K_BASE_PAT_STR;
        let cl100k = CL100K_BASE_PATTERN;
        let r50k = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
        for (name, original, relaxed) in [
            ("o200k", o200k, O200K_RELAXED_PATTERN),
            ("cl100k", cl100k, CL100K_RELAXED_PATTERN),
            ("r50k", r50k, R50K_RELAXED_PATTERN),
            ("kimi", KIMI_PATTERN, KIMI_RELAXED_PATTERN),
        ] {
            assert_eq!(
                original.replace(r"|\s+(?!\S)", ""),
                relaxed,
                "{name} relaxed pattern drifted from the pinned split"
            );
        }
    }

    /// The shape signal must separate a LaTeX-heavy corpus from prose and
    /// source code by an order of magnitude on each side, and the byte scan
    /// must count exactly the three markup bytes.
    #[test]
    fn markup_shape_signal_separates_latex_from_prose_and_code() {
        let latex = r"Solve $\frac{3}{4} x^2 + \sqrt{y} = 12$ for $x$.";
        let prose = "The system message describes the request and the response \
                     for a benchmark prompt corpus of moderate length.";
        let code = "fn f(x: u32) -> u32 { x * 2 } // braces and underscores";
        let densities: Vec<usize> = [latex, prose, code]
            .iter()
            .map(|text| {
                let bytes = text.as_bytes();
                count_markup_bytes(bytes) * 1000 / bytes.len()
            })
            .collect();
        assert!(
            densities[0] >= 30,
            "latex markup density {densities:?} is too low"
        );
        assert!(
            densities[1] < MARKUP_PER_MILLE,
            "prose must not be markup-heavy: {densities:?}"
        );
        assert!(
            densities[2] < MARKUP_PER_MILLE,
            "source code must not be markup-heavy: {densities:?}"
        );
        assert!(is_markup_heavy(densities[0] * 1000, 1000 * 1000));
        assert!(!is_markup_heavy(densities[1] * 1000, 1000 * 1000));
        assert!(!is_markup_heavy(densities[2] * 1000, 1000 * 1000));

        // Exactly `\`, `$` and `^`; braces, underscores and percent signs are
        // common in code and must not contribute.
        assert_eq!(count_markup_bytes(br"\$^"), 3);
        assert_eq!(count_markup_bytes(br"{}_%#~&"), 0);
        assert_eq!(count_markup_bytes(b""), 0);
    }

    /// A prose corpus must keep the fixed bound: the shape trigger must not
    /// publish below [`serial_amortize_bytes`] for it.
    #[test]
    fn markup_trigger_ignores_a_prose_sample() {
        let prose = "the system message describes the request and the response "
            .repeat(SHAPE_SAMPLE_MIN / 30 + 64);
        let bytes = prose.as_bytes();
        let sample = bytes.len().min(SHAPE_SAMPLE_LIMIT);
        let markup = count_markup_bytes(&bytes[..sample]);
        assert!(sample >= SHAPE_SAMPLE_MIN);
        assert!(
            !is_markup_heavy(markup, sample),
            "prose sample of {sample} bytes classified as markup ({markup} markup bytes)"
        );
    }

    /// The early trigger must stay off the encodings whose walk the corpus
    /// cannot repay.
    #[test]
    fn markup_shape_trigger_is_gated_to_encodings_that_repay_the_walk() {
        assert!(markup_shape_publish_applies(TiktokenEncoding::Cl100kBase));
        for encoding in [
            TiktokenEncoding::O200kBase,
            TiktokenEncoding::O200kHarmony,
            TiktokenEncoding::P50kBase,
            TiktokenEncoding::P50kEdit,
            TiktokenEncoding::R50kBase,
        ] {
            assert!(
                !markup_shape_publish_applies(encoding),
                "{encoding} must keep the fixed bound until it has its own receipt"
            );
        }
    }

    /// Deterministic LCG for the differential corpus.
    struct TestLcg(u64);

    impl TestLcg {
        fn next(&mut self) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as usize
        }
    }

    /// A corpus that spans every branch of the pinned patterns: whitespace in
    /// ASCII and multi-byte forms (including CR/LF and the non-`\r\n` Unicode
    /// spaces), letters in several scripts and cases, digits, punctuation, and
    /// an emoji. All strings of length 1..=3 over the alphabet are exhaustive;
    /// longer strings are deterministic random draws.
    fn differential_corpus() -> Vec<String> {
        const ALPHABET: &[char] = &[
            ' ', '\t', '\n', '\r', '\u{0b}', '\u{0c}', '\u{85}', '\u{a0}', '\u{2000}', '\u{3000}',
            'a', 'Z', 'é', '中', 'Ω', '0', '7', '!', '.', '\'', '-', '/', '🙂', 'ß',
        ];
        let mut corpus = Vec::new();
        for &first in ALPHABET {
            corpus.push(first.to_string());
            for &second in ALPHABET {
                let mut text = String::new();
                text.push(first);
                text.push(second);
                corpus.push(text);
                for &third in ALPHABET {
                    let mut text = String::new();
                    text.push(first);
                    text.push(second);
                    text.push(third);
                    corpus.push(text);
                }
            }
        }

        let mut rng = TestLcg(0x5EED_1234);
        for _ in 0..6_000 {
            let len = 4 + rng.next() % 13;
            let mut text = String::with_capacity(len * 2);
            for _ in 0..len {
                text.push(ALPHABET[rng.next() % ALPHABET.len()]);
            }
            corpus.push(text);
        }
        for _ in 0..3_000 {
            let len = 6 + rng.next() % 13;
            let mut text = String::with_capacity(len * 3);
            for _ in 0..len {
                let pick = rng.next();
                let ch = match pick % 6 {
                    0 => char::from_u32(0x20 + (pick % 0x5f) as u32).unwrap_or(' '),
                    1 => [
                        '\u{200b}', '\u{2028}', '\u{2029}', '\u{202f}', '\u{205f}', '\u{1680}',
                    ][pick % 6],
                    2 => char::from_u32(0x4e00 + (pick % 0x100) as u32).unwrap_or(' '),
                    3 => char::from_u32(0x0400 + (pick % 0x100) as u32).unwrap_or(' '),
                    4 => char::from_u32(0x1f300 + (pick % 0x100) as u32).unwrap_or(' '),
                    _ => ' ',
                };
                text.push(ch);
            }
            corpus.push(text);
        }
        corpus
    }

    /// The parallel two-phase derivation must reproduce the serial interleaved
    /// implementation's table exactly over the real full vocabularies: the same
    /// key -> id pair for every decodable, non-special id, with no extra or
    /// missing key. This is the invariant the split is allowed to rely on — the
    /// walk and the inserts are separated, but the pairs are unchanged by
    /// construction (phase 2 visits ids in the serial loop's order).
    #[test]
    fn rank_table_derivation_matches_the_serial_interleaved_walk() {
        for (encoding, expected_ids) in [
            (TiktokenEncoding::O200kBase, 199_998_usize),
            (TiktokenEncoding::Cl100kBase, 100_256_usize),
        ] {
            let base = TiktokenTokenizer::pool_slot(encoding, PoolKind::Valid)
                .get_or_init(|| compute_valid_pool(encoding));
            assert_eq!(
                base.len(),
                expected_ids,
                "{encoding} valid-pool size changed; the reference table is not the real one"
            );
            let bpe = encoding.bpe();
            let parallel = ranks_from_core_bpe(bpe, base);

            // The serial interleaved implementation, verbatim.
            let ids = base.to_vec();
            let mut serial: FxHashMap<Vec<u8>, u32> =
                FxHashMap::with_capacity_and_hasher(base.len(), Default::default());
            for (id, bytes) in base.iter().copied().zip(bpe._decode_native_and_split(ids)) {
                serial.insert(bytes, id);
            }

            assert_eq!(
                parallel.len(),
                serial.len(),
                "{encoding} derived a different number of rank keys"
            );
            assert_eq!(
                parallel, serial,
                "{encoding} parallel derivation diverged from the serial walk"
            );
        }
    }

    /// The fast path must produce exactly the pinned encoder's ids for every
    /// built-in encoding over the whole differential corpus.
    #[test]
    fn fast_path_matches_the_pinned_encoder_over_a_large_corpus() {
        let corpus = differential_corpus();
        assert!(corpus.len() > 20_000, "corpus is only {}", corpus.len());
        for encoding in [
            TiktokenEncoding::O200kBase,
            TiktokenEncoding::O200kHarmony,
            TiktokenEncoding::Cl100kBase,
            TiktokenEncoding::P50kBase,
            TiktokenEncoding::P50kEdit,
            TiktokenEncoding::R50kBase,
        ] {
            let tokenizer = TiktokenTokenizer::new(encoding);
            let fast = tokenizer
                .fast_path_blocking()
                .expect("fast path must build");
            for text in &corpus {
                let expected = tokenizer.bpe.encode_with_special_tokens(text);
                let actual = fast
                    .encode(text)
                    .unwrap_or_else(|| panic!("{encoding} fell back on {text:?}"));
                assert_eq!(actual, expected, "{encoding} diverged on {text:?}");
            }
        }
    }

    /// The count path returns exactly the length of the encoded vector.
    ///
    /// [`FastBpe::count`] tokenizes with a reused thread-local scratch instead
    /// of allocating an output vector per text. It must run the same walk, so
    /// every corpus entry's count is the length of what `encode` returns for
    /// that entry.
    #[test]
    fn fast_path_count_matches_the_encoded_length_over_a_large_corpus() {
        let corpus = differential_corpus();
        for encoding in [
            TiktokenEncoding::O200kBase,
            TiktokenEncoding::O200kHarmony,
            TiktokenEncoding::Cl100kBase,
            TiktokenEncoding::P50kBase,
            TiktokenEncoding::P50kEdit,
            TiktokenEncoding::R50kBase,
        ] {
            let tokenizer = TiktokenTokenizer::new(encoding);
            let fast = tokenizer
                .fast_path_blocking()
                .expect("fast path must build");
            for text in &corpus {
                let encoded = fast
                    .encode(text)
                    .unwrap_or_else(|| panic!("{encoding} fell back on {text:?}"));
                let counted = fast
                    .count(text)
                    .unwrap_or_else(|| panic!("{encoding} count fell back on {text:?}"));
                assert_eq!(
                    counted,
                    encoded.len(),
                    "{encoding} count diverged from encode on {text:?}"
                );
            }
        }
    }

    /// Exhaustive over pure-ASCII inputs: every string of length 1..=4 over an
    /// alphabet that covers every ASCII class the patterns branch on must
    /// produce the pinned encoder's ids.
    ///
    /// The byte scanner replaces the `regex` automaton only for ASCII input, so
    /// this is the equivalence proof for that branch. The alphabet deliberately
    /// includes the characters where the alternatives interact: an optional
    /// one-byte prefix before a word, upper/lower case boundaries, the
    /// contraction apostrophe, CR/LF and the other whitespace bytes, `/` (which
    /// only `o200k` keeps in the punctuation suffix), and a digit run boundary.
    #[test]
    fn ascii_byte_scan_matches_the_pinned_encoder_exhaustively() {
        const ALPHABET: &[u8] = b"aZ09 '\t\n\r\x0b\x0c!-/_.:";
        let mut buffer = Vec::with_capacity(4);
        for encoding in [
            TiktokenEncoding::O200kBase,
            TiktokenEncoding::O200kHarmony,
            TiktokenEncoding::Cl100kBase,
            TiktokenEncoding::P50kBase,
            TiktokenEncoding::P50kEdit,
            TiktokenEncoding::R50kBase,
        ] {
            let tokenizer = TiktokenTokenizer::new(encoding);
            let fast = tokenizer
                .fast_path_blocking()
                .expect("fast path must build");
            let mut checked = 0_usize;
            for length in 1..=4 {
                let combinations = ALPHABET.len().pow(length as u32);
                for mut index in 0..combinations {
                    buffer.clear();
                    for _ in 0..length {
                        buffer.push(ALPHABET[index % ALPHABET.len()]);
                        index /= ALPHABET.len();
                    }
                    let text = std::str::from_utf8(&buffer).expect("alphabet is ASCII");
                    let expected = tokenizer.bpe.encode_with_special_tokens(text);
                    let actual = fast
                        .encode(text)
                        .unwrap_or_else(|| panic!("{encoding} fell back on {text:?}"));
                    assert_eq!(actual, expected, "{encoding} diverged on {text:?}");
                    checked += 1;
                }
            }
            assert!(checked > 80_000, "{encoding} checked only {checked}");
        }
    }

    /// Exhaustive over the vocabulary: every decodable non-special token whose
    /// bytes are valid UTF-8 is encoded on its own and must match the pinned
    /// encoder. Special ids are excluded because their bytes are a registered
    /// special spelling, which must take the fallback path by design.
    #[test]
    fn fast_path_matches_for_every_utf8_decodable_token() {
        let tokenizer = TiktokenTokenizer::builtin();
        let fast = tokenizer
            .fast_path_blocking()
            .expect("fast path must build");
        let specials = special_token_ids_of(tokenizer.bpe);
        let ids = tokenizer
            .all_decodable_token_ids()
            .expect("builtin exposes decodable ids");
        let mut checked = 0_usize;
        for &id in ids.iter() {
            if specials.contains(&id) {
                continue;
            }
            let token_bytes: Vec<u8> = tokenizer
                .bpe
                ._decode_native_and_split(vec![id])
                .next()
                .expect("one id yields one byte vector");
            let Ok(text) = std::str::from_utf8(&token_bytes) else {
                continue;
            };
            let expected = tokenizer.bpe.encode_with_special_tokens(text);
            let actual = fast
                .encode(text)
                .unwrap_or_else(|| panic!("fell back on token {id}"));
            assert_eq!(actual, expected, "token {id} bytes {text:?}");
            checked += 1;
        }
        assert!(checked > 50_000, "only {checked} UTF-8 tokens checked");
    }

    /// Inputs containing a registered special token must defer to the pinned
    /// encoder, which is the only place special-token policy lives.
    #[test]
    fn fast_path_defers_inputs_containing_special_tokens() {
        let tokenizer = TiktokenTokenizer::builtin();
        let fast = tokenizer
            .fast_path_blocking()
            .expect("fast path must build");
        for text in [
            "<|endoftext|>",
            "a<|endofprompt|>b",
            "<|endoftext|><|endofprompt|>",
            "  <|endoftext|>  ",
        ] {
            assert!(fast.encode(text).is_none(), "{text:?} must fall back");
            assert_eq!(
                tokenizer.encode(text).unwrap(),
                tokenizer.bpe.encode_with_special_tokens(text),
                "{text:?}"
            );
        }
    }

    /// Pathologically long pieces must defer to the pinned encoder so its own
    /// resource-limit behaviour is preserved: the pinned merge is O(n^2), and
    /// the dependency's regex VM rejects a multi-megabyte piece with a typed
    /// error before reaching it. A piece at the bound still takes the fast path.
    #[test]
    fn fast_path_defers_pathologically_long_pieces() {
        let tokenizer = TiktokenTokenizer::builtin();
        let fast = tokenizer
            .fast_path_blocking()
            .expect("fast path must build");
        for len in [1_025_usize, 4_096, 1024 * 1024] {
            let text = "a".repeat(len);
            assert!(fast.encode(&text).is_none(), "len {len} must defer");
        }
        let at_bound = "a".repeat(1_024);
        assert!(
            fast.encode(&at_bound).is_some(),
            "a piece at the bound must stay on the fast path"
        );
    }

    /// A single call at or above [`serial_amortize_bytes`] derives the
    /// linear-time encoder during that call; a call below it leaves the
    /// deferral intact so a small first load never pays the walk.
    #[test]
    fn only_a_large_first_encode_publishes_the_fast_path() {
        // `FAST_PATHS` is process-global and every other fast-path test
        // publishes it, so the deferred starting state is only observable in a
        // fresh process.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::only_a_large_first_encode_publishes_the_fast_path"
            ),
            &[],
        ) {
            return;
        }
        let tokenizer = TiktokenTokenizer::builtin();
        assert!(
            tokenizer.fast_path().is_none(),
            "a fresh process must start with the fast path deferred"
        );

        // One byte below the bound: the pinned path runs and the deferral
        // survives.
        let bound = serial_amortize_bytes(tokenizer.encoding);
        let filler = "the quick brown fox ".repeat(bound / 20 + 1);
        let small = &filler[..bound - 1];
        assert_eq!(
            tokenizer.encode(small).expect("small encode"),
            tokenizer.bpe.encode_with_special_tokens(small)
        );
        assert!(
            tokenizer.fast_path().is_none(),
            "a below-bound call must not derive the rank table"
        );

        // At the bound: the call derives the encoder and then encodes with it,
        // producing the pinned encoder's ids.
        let large = &filler[..bound];
        assert_eq!(
            tokenizer.encode(large).expect("large encode"),
            tokenizer.bpe.encode_with_special_tokens(large)
        );
        assert!(
            tokenizer.fast_path().is_some(),
            "an at-bound call must derive the rank table"
        );
    }

    /// A batch whose combined input crosses the bound publishes the encoder
    /// before its first member, even though no single member would.
    ///
    /// This is the chunked-corpus shape: many small documents whose total
    /// crosses the publication threshold. Whether paying the walk repays itself
    /// depends on how widely the batch parallelizes, and it does not repay at
    /// product-default width, so this test establishes the publication, output
    /// and counter behaviour rather than profitability. The ids the batch then
    /// produces are the pinned encoder's, so publishing early changes no output.
    #[test]
    fn a_large_batch_publishes_the_fast_path_before_its_first_document() {
        // `FAST_PATHS` is process-global, so the deferred starting state is only
        // observable in a fresh process.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::a_large_batch_publishes_the_fast_path_before_its_first_document"
            ),
            &[],
        ) {
            return;
        }
        let tokenizer = TiktokenTokenizer::builtin();
        assert!(
            tokenizer.fast_path().is_none(),
            "a fresh process must start with the fast path deferred"
        );

        // One byte below the bound: the hint must not derive.
        let bound = serial_amortize_bytes(tokenizer.encoding);
        tokenizer.prepare_encode_path(bound - 1);
        assert!(
            tokenizer.fast_path().is_none(),
            "a below-bound batch must not derive the rank table"
        );

        // At the bound: derived before any encode has run.
        tokenizer.prepare_encode_path(bound);
        assert!(
            tokenizer.fast_path().is_some(),
            "an at-bound batch must derive the rank table up front"
        );

        // A member far below the bound now encodes with the pinned encoder's
        // ids through the published path.
        let small = "the quick brown fox";
        assert_eq!(
            tokenizer.encode(small).expect("small encode"),
            tokenizer.bpe.encode_with_special_tokens(small)
        );
    }

    /// The batch seam prepares and decides at one bound, in that order.
    ///
    /// [`TextTokenizer::prepare_batch`] is the caller-side seam: it publishes
    /// what the total repays and then reports the batch decision that applies
    /// after publication. Below the spawn bound neither happens; at the
    /// publication bound both do. Between the two the parallel batch is already
    /// the cheaper path while the walk is still not repaid, which is the
    /// `o200k_base` window the two bounds do not share.
    #[test]
    fn prepare_batch_prepares_and_decides_at_the_amortize_bound() {
        // `FAST_PATHS` is process-global, so the cold starting state is only
        // observable in a fresh process.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::prepare_batch_prepares_and_decides_at_the_amortize_bound"
            ),
            &[],
        ) {
            return;
        }
        let tokenizer = TiktokenTokenizer::builtin();
        assert!(
            !tokenizer.prefers_batch_encode(),
            "a cold build starts on the serial per-text loop"
        );

        // One byte below the spawn bound: no publication, serial path.
        assert!(!tokenizer.prepare_batch(BATCH_SPAWN_AMORTIZE_BYTES - 1));
        assert!(
            tokenizer.fast_path().is_none(),
            "a below-spawn-bound batch must not derive the rank table"
        );

        // Between the spawn bound and the publication bound: the parallel batch
        // is the cheaper path, but the walk is not repaid, so nothing publishes.
        let bound = serial_amortize_bytes(tokenizer.encoding);
        assert!(bound > BATCH_SPAWN_AMORTIZE_BYTES, "builtin is o200k_base");
        assert!(tokenizer.prepare_batch(bound - 1));
        assert!(
            tokenizer.fast_path().is_none(),
            "a batch below the publication bound must not derive the rank table"
        );

        // At the publication bound: published before the decision, and the
        // decision is the parallel batch.
        assert!(tokenizer.prepare_batch(bound));
        assert!(
            tokenizer.fast_path().is_some(),
            "an at-bound batch must derive the rank table up front"
        );
    }

    /// The width-aware seam defers a publication the caller's pool cannot repay.
    ///
    /// [`TextTokenizer::prepare_batch_for`] scales the publication break-even by
    /// the caller's own worker count, up to the width at which the achieved
    /// speedup saturates: the walk is serial while the pinned cost it avoids is
    /// divided across the pool. At the serial bound with 16 workers the table
    /// must stay deferred — publishing there is the measured `spec_bench`
    /// regression. The batch decision stays on the spawn bound, because the
    /// parallel batch divides the unprepared pinned cost too.
    #[test]
    fn prepare_batch_for_scales_publication_by_the_callers_width() {
        // `FAST_PATHS` is process-global, so the cold starting state is only
        // observable in a fresh process.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::prepare_batch_for_scales_publication_by_the_callers_width"
            ),
            &[],
        ) {
            return;
        }
        let tokenizer = TiktokenTokenizer::builtin();
        assert!(
            tokenizer.fast_path().is_none(),
            "a fresh process must start with the fast path deferred"
        );

        // 16 workers at the serial bound: the walk is not repaid, so it stays
        // deferred, but the parallel batch is still the cheaper path.
        let bound = serial_amortize_bytes(tokenizer.encoding);
        assert!(
            tokenizer.prepare_batch_for(bound, 16),
            "a 16-worker caller still takes the batch at the serial bound"
        );
        assert!(
            tokenizer.fast_path().is_none(),
            "a 16-worker caller must not publish at the serial bound"
        );

        // One byte below the width-scaled bound: still deferred.
        assert!(tokenizer.prepare_batch_for(scaled_amortize_bound(tokenizer.encoding, 16) - 1, 16));
        assert!(
            tokenizer.fast_path().is_none(),
            "a below-width-bound batch must not derive the rank table"
        );

        // At the width-scaled bound: published before the decision.
        assert!(tokenizer.prepare_batch_for(scaled_amortize_bound(tokenizer.encoding, 16), 16));
        assert!(
            tokenizer.fast_path().is_some(),
            "an at-width-bound batch must derive the rank table up front"
        );
    }

    /// A one-worker caller keeps the measured serial bound exactly.
    ///
    /// The width scales the work the walk must repay; it must not also shift
    /// the serial break-even, which is the constant measured for one `encode`.
    #[test]
    fn prepare_batch_for_with_one_worker_keeps_the_serial_bound() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::prepare_batch_for_with_one_worker_keeps_the_serial_bound"
            ),
            &[],
        ) {
            return;
        }
        let tokenizer = TiktokenTokenizer::builtin();
        let bound = serial_amortize_bytes(tokenizer.encoding);
        assert!(
            !tokenizer.prepare_batch_for(BATCH_SPAWN_AMORTIZE_BYTES - 1, 1),
            "a one-worker caller below the spawn bound keeps the serial path"
        );
        assert!(
            tokenizer.fast_path().is_none(),
            "a below-spawn-bound one-worker batch must not derive the rank table"
        );

        // Between the spawn bound and the serial publication bound the batch
        // decision flips but the walk still does not repay.
        assert!(tokenizer.prepare_batch_for(bound - 1, 1));
        assert!(
            tokenizer.fast_path().is_none(),
            "a below-publication-bound one-worker batch must not derive the rank table"
        );

        assert!(tokenizer.prepare_batch_for(bound, 1));
        assert!(
            tokenizer.fast_path().is_some(),
            "an at-bound one-worker batch must derive the rank table up front"
        );
    }

    /// The width-scaled bound saturates at the measured break-even instead of
    /// multiplying by the caller's width, and the serial break-even is per
    /// encoding.
    ///
    /// The defect this pins: `B * P` published 72 MiB at 144 workers against a
    /// measured break-even of 3.89 MiB (`cl100k_base`), so the shipping
    /// linear-time path never ran on any corpus between the two — including
    /// `speed_bench_throughput_8k` at 25.93 MiB and `sharegpt_vicuna` at
    /// 11.7 MB. The bound must also stay above the 578 KB `spec_bench` corpus
    /// at every width above one, which is the regression the width scaling was
    /// introduced to prevent.
    #[test]
    fn the_width_scaled_bound_saturates_at_the_measured_break_even() {
        let cl100k = TiktokenEncoding::Cl100kBase;
        let o200k = TiktokenEncoding::O200kBase;

        // Serial: the measured break-even, per encoding. `o200k_base`'s pinned
        // path is ~1.7x faster, so its walk repays four times later.
        assert_eq!(scaled_amortize_bound(cl100k, 1), 512 * 1024);
        assert_eq!(scaled_amortize_bound(o200k, 1), 2 * 1024 * 1024);

        // A zero width is one worker, not zero bytes.
        assert_eq!(scaled_amortize_bound(cl100k, 0), 512 * 1024);

        // Width scales up to the measured saturation and then stops.
        assert_eq!(scaled_amortize_bound(cl100k, 8), 4 * 1024 * 1024);
        assert_eq!(scaled_amortize_bound(cl100k, 144), 4 * 1024 * 1024);
        assert_eq!(scaled_amortize_bound(cl100k, usize::MAX), 4 * 1024 * 1024);
        assert_eq!(scaled_amortize_bound(o200k, 144), 10 * 1024 * 1024);

        // The blocked keys now publish: 25.93 MiB stated at P=96.
        const SPEED_BENCH_8K_SELECTED_BYTES: usize = 27_189_419;
        for encoding in [cl100k, o200k] {
            assert!(
                SPEED_BENCH_8K_SELECTED_BYTES >= scaled_amortize_bound(encoding, 96),
                "{encoding} must publish the 8k split at P=96"
            );
        }

        // The small-corpus protection holds at every width above one.
        const SPEC_BENCH_BYTES: usize = 578 * 1024;
        for encoding in [cl100k, o200k] {
            for width in [2, 16, 96, 144] {
                assert!(
                    SPEC_BENCH_BYTES < scaled_amortize_bound(encoding, width),
                    "{encoding} must defer the 578 KB corpus at width {width}"
                );
            }
        }
    }

    /// An eagerly published table must not strand the repeated-build counter.
    ///
    /// `prepare_encode_path` can publish during the first build, so the build's
    /// own [`TextTokenizer::warm_encode_path`] call finds the table already
    /// present. That call still has to advance `WARM_CALLS`, because
    /// `prefers_batch_encode` reads it to turn the rayon batch on for every
    /// later build. Returning early on publication alone would leave the
    /// counter at zero forever and silently deny later builds the parallel
    /// batch.
    #[test]
    fn an_eagerly_published_table_still_counts_repeated_builds() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::an_eagerly_published_table_still_counts_repeated_builds"
            ),
            &[],
        ) {
            return;
        }
        let tokenizer = TiktokenTokenizer::builtin();
        assert!(
            !tokenizer.prefers_batch_encode(),
            "the first build must take the serial per-text loop"
        );

        // The first build tokenizes a corpus that crosses the publication
        // threshold.
        tokenizer.prepare_encode_path(serial_amortize_bytes(tokenizer.encoding));
        assert!(
            tokenizer.fast_path().is_some(),
            "an at-bound batch must derive the rank table up front"
        );
        assert!(
            !tokenizer.prefers_batch_encode(),
            "publication alone must not turn on the rayon batch for the build that paid it"
        );

        // The same build's post-build call: the table is already published, but
        // the call still has to count as the build boundary.
        tokenizer.warm_encode_path();
        assert!(tokenizer.fast_path().is_some(), "publication is idempotent");
        assert!(
            tokenizer.prefers_batch_encode(),
            "the build after an eagerly published one must get the parallel batch"
        );
    }

    /// The pools the static exclusion ranges produce, derived the slow way:
    /// probe every id below `vocab_size` through the pinned dependency.
    fn walk_valid_pool(encoding: TiktokenEncoding, bpe: &CoreBPE) -> Vec<u32> {
        let special_ids = special_token_ids_of(bpe);
        (0..encoding.vocab_size())
            .filter(|id| !special_ids.contains(id) && is_decodable(bpe, *id))
            .collect()
    }

    fn walk_decodable_pool(encoding: TiktokenEncoding, bpe: &CoreBPE) -> Vec<u32> {
        (0..encoding.vocab_size())
            .filter(|id| is_decodable(bpe, *id))
            .collect()
    }

    /// [`POOL_EXCLUSIONS`] must describe the pinned dependency's id space
    /// exactly. The pools are built without probing the vocabulary, so this is
    /// the only thing standing between a tiktoken-rs upgrade that changes an id
    /// space and a silently different set of sampleable ids: compare the two
    /// pools element by element against the walk, not by size or spot checks.
    #[test]
    fn builtin_pools_match_the_vocabulary_walk() {
        for encoding in [
            TiktokenEncoding::O200kBase,
            TiktokenEncoding::O200kHarmony,
            TiktokenEncoding::Cl100kBase,
            TiktokenEncoding::P50kBase,
            TiktokenEncoding::P50kEdit,
            TiktokenEncoding::R50kBase,
        ] {
            let tokenizer = TiktokenTokenizer::new(encoding);
            assert_eq!(
                tokenizer
                    .allowed_random_token_ids()
                    .expect("builtin tiktoken must expose the valid pool")
                    .as_ref(),
                walk_valid_pool(encoding, encoding.bpe()).as_slice(),
                "{encoding}: valid pool diverged from the vocabulary walk"
            );
            assert_eq!(
                tokenizer
                    .all_decodable_token_ids()
                    .expect("builtin tiktoken must expose the all-decodable pool")
                    .as_ref(),
                walk_decodable_pool(encoding, encoding.bpe()).as_slice(),
                "{encoding}: all-decodable pool diverged from the vocabulary walk"
            );
        }
    }
}
