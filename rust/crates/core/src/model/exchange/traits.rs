// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tokenizer seam: the [`TextTokenizer`] trait.
//!
//! Composition calls this trait before interning messages, making token IDs the
//! authoritative message identity and input-length source. No dispatch path
//! tokenizes again.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::SystemTime;

use rayon::prelude::*;
use serde_json::Value;

use crate::model::exchange::error::{TokenizerError, TokenizerResult};

/// A per-consumer encoding session with tokenizer-owned reuse.
///
/// Every call must return exactly the owning tokenizer's `encode` result. Any
/// retained state is an optimization only; it must not change token IDs, input
/// bytes, special-token policy, or the order in which consumers sample data.
pub trait TextEncoder: Send {
    /// Encode without adding automatic model special tokens.
    fn encode(&mut self, text: &str) -> TokenizerResult<Vec<u32>>;
}

/// Owned chat-template input captured before deferred rendering and encoding.
#[derive(Debug, Clone)]
pub struct ChatTemplateRequest {
    /// The messages to render, exactly as they will be given to the template.
    pub messages: Vec<Value>,
    /// Whether the render appends the assistant generation prompt.
    pub add_generation_prompt: bool,
    /// Wall-clock instant a clock-reading template (`strftime_now`) renders
    /// at, so deferred rendering reports the preparation time.
    pub captured_at: SystemTime,
}

/// Owned chat-template input captured before deferred template work.
#[derive(Debug, Clone)]
pub enum PreparedChatTemplate {
    /// Render input the tokenizer renders and encodes in the deferred count,
    /// through [`TextTokenizer::apply_prepared_chat_template`].
    Deferred(ChatTemplateRequest),
    /// A report's deep-input worker resolved its template before dropping the
    /// recursive message tree on that bounded large stack.
    TokenCount(usize),
}

impl PreparedChatTemplate {
    /// Count captured template input without reading a new clock. Deferred
    /// rendering preserves best-effort template accounting: a render or encode
    /// failure leaves the template count unavailable for the caller's
    /// bare-text fallback.
    pub fn count(&self, tokenizer: &dyn TextTokenizer) -> Option<usize> {
        match self {
            Self::Deferred(request) => tokenizer
                .apply_prepared_chat_template(request)
                .ok()
                .flatten()
                .map(|tokens| tokens.len()),
            Self::TokenCount(count) => Some(*count),
        }
    }
}

/// Select the oracle-compatible ordinary newline used between hash blocks.
///
/// Unknown special-token membership, an empty or multi-token encoding, a
/// special token, or a lossy decode all produce `Ok(None)`. Encoding and
/// decoding failures remain errors rather than silently changing prompt bytes.
pub fn select_block_separation_token_id<T: TextTokenizer + ?Sized>(
    tokenizer: &T,
) -> TokenizerResult<Option<u32>> {
    let Some(special_ids) = tokenizer.special_token_ids() else {
        return Ok(None);
    };
    let tokens = tokenizer.encode("\n")?;
    let [token] = tokens.as_slice() else {
        return Ok(None);
    };
    let configured_special =
        tokenizer.bos_token_id() == Some(*token) || tokenizer.eos_token_id() == Some(*token);
    if configured_special || special_ids.contains(token) || tokenizer.decode(&tokens)? != "\n" {
        return Ok(None);
    }
    Ok(Some(*token))
}

/// Tokenization contract used by composers and input accounting.
pub trait TextTokenizer: Send + Sync {
    /// Encode text without automatically adding model special tokens.
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>>;

    /// Create an independent encoding session when this backend can safely reuse
    /// immutable encoding work. Unknown or stateful backends default to `None`;
    /// consumers then call `encode` directly without guessing backend identity.
    /// Wrappers overriding `encode` must not forward `create_encoder` unless
    /// their `encode` delegates unchanged, or the session would bypass the override.
    fn create_encoder(&self) -> Option<Box<dyn TextEncoder + '_>> {
        None
    }

    /// Encode an ordered batch without automatically adding model special tokens.
    ///
    /// A successful result contains exactly one token vector per input, and result
    /// element `i` is semantically identical to `encode(texts[i])`. Empty input
    /// returns an empty vector without invoking a tokenizer backend.
    fn encode_batch(&self, texts: &[&str]) -> TokenizerResult<Vec<Vec<u32>>> {
        texts.par_iter().map(|text| self.encode(text)).collect()
    }

    /// Whether [`Self::encode_batch`] is expected to beat a serial [`Self::encode`]
    /// loop for a short batch.
    ///
    /// The default batch fans the per-text `encode` calls out over the rayon
    /// pool, which wins for a backend whose per-text path is cheap and whose
    /// batch adds no per-call state. A backend whose batch entry point carries
    /// extra per-call cost — for example one that materializes a full encoding
    /// object per text before any is consumed — returns `false`, and a composer
    /// then uses the serial per-text loop instead. Both forms must produce the
    /// same ids; this only selects the cheaper path.
    fn prefers_batch_encode(&self) -> bool {
        true
    }

    /// Whether [`Self::encode_batch`] is expected to beat a serial [`Self::encode`]
    /// loop for a batch whose combined input is `total_bytes`.
    ///
    /// The default defers to [`Self::prefers_batch_encode`], so a backend that
    /// only knows its short-batch preference keeps it. A backend whose batch
    /// becomes worthwhile once the combined input is large enough to amortize
    /// its one-time setup overrides this; the caller states the total before
    /// it starts, which lets the decision account for the whole batch instead
    /// of one text at a time.
    fn prefers_batch_encode_for(&self, _total_bytes: usize) -> bool {
        self.prefers_batch_encode()
    }

    /// Decode token IDs while retaining explicit special tokens.
    fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String>;

    /// Decode token IDs, replacing any invalid UTF-8 with U+FFFD instead of
    /// failing. Built-in tiktoken still returns `Err(TokenizerError::Decode)`
    /// for unknown token IDs.
    ///
    /// Byte-level BPE tokenizers can emit a token window that begins or ends
    /// mid-codepoint (e.g. a corpus window sampled at an arbitrary byte offset),
    /// which is not valid UTF-8. Python's `tiktoken` decodes with
    /// `errors="replace"` by default, so recorded-content reconstruction must do
    /// the same to stay byte-identical. The default implementation defers to
    /// [`decode`](Self::decode) for tokenizers whose decode is already lossy.
    fn decode_lossy(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        self.decode(token_ids)
    }

    /// Configured beginning-of-sequence token, if known.
    fn bos_token_id(&self) -> Option<u32>;

    /// Configured end-of-sequence token, if known.
    fn eos_token_id(&self) -> Option<u32>;

    /// Vocabulary cardinality used to keep replacement token IDs in range.
    ///
    /// Implementations that cannot expose this value may return `None`; raw
    /// prompt generation then selects a known non-EOS corpus token instead.
    fn vocab_size(&self) -> Option<u32> {
        None
    }

    /// Optional filtered token domain for synthetic random generation.
    ///
    /// Tokenizers that can distinguish ordinary vocabulary ids from
    /// special/control/otherwise-unsuitable ids should return the subset that is
    /// safe to sample directly. `None` means callers should fall back to the
    /// full `0..vocab_size` range.
    fn allowed_random_token_ids(&self) -> Option<Arc<[u32]>> {
        None
    }

    /// Optional complete decodable-id domain, INCLUDING special tokens.
    ///
    /// SGLANG-style random sampling draws from the whole vocabulary without
    /// excluding special tokens, but undecodable gap ids (sparse tiktoken id
    /// spaces) must still be excluded: the oracle indexes its draws into
    /// `all_token_ids` (decodable ids only) rather than emitting raw
    /// `randrange(vocab_size)` values. `None` means callers fall back to the
    /// full `0..vocab_size` range, which is exact for dense-vocab tokenizers.
    fn all_decodable_token_ids(&self) -> Option<Arc<[u32]>> {
        None
    }

    /// Optional token ids whose pieces begin a word after a corpus window break.
    ///
    /// Vocabulary-backed tokenizers use a leading `▁`, `Ġ`, or literal-space
    /// marker followed by a visible character; tiktoken backends use mergeable
    /// pieces whose first byte is `0x20`. `None` means the backend cannot
    /// enumerate a suitable vocabulary or the set is empty, so corpus sampling
    /// keeps its drawn start.
    fn word_start_token_ids(&self) -> Option<Arc<HashSet<u32>>> {
        None
    }

    /// Number of tokens the endpoint tokenizer adds around bare input text.
    /// Native encoders default to zero because [`Self::encode`] never adds them.
    fn num_special_tokens_to_add(&self) -> usize {
        0
    }

    /// Registered special-token ids, when the backend can enumerate them.
    ///
    /// `None` means the backend cannot establish that an id is ordinary. The
    /// default block-separator selector therefore declines to insert one.
    fn special_token_ids(&self) -> Option<Arc<[u32]>> {
        None
    }

    /// Select a synthetic hash-block separator.
    ///
    /// The default accepts only a single, ordinary newline token whose decode
    /// round-trips to exactly `"\n"`. Concrete immutable backends cache the
    /// result per tokenizer; extension implementations may compute it on each
    /// call. BOS/EOS are deliberately not fallbacks: their spellings can expand
    /// when an inference server encodes them as ordinary prompt content.
    fn block_separation_token_id(&self) -> TokenizerResult<Option<u32>> {
        select_block_separation_token_id(self)
    }

    /// The local model directory this tokenizer was loaded from, when it has one.
    ///
    /// `generated_agent` derives its token alphabet for a token-native endpoint
    /// from the directory's `tokenizer.json` and metadata files, so it can use
    /// only a tokenizer that names that directory. Wrappers and tokenizers
    /// without a local directory keep the default `None`, and planning token IDs
    /// is then refused.
    fn model_directory(&self) -> Option<&std::path::Path> {
        None
    }

    /// Stable diagnostic name.
    fn name(&self) -> &str;

    /// Optional semantic identity for process-local corpus tokenization and
    /// piece-encoding reuse.
    ///
    /// Equal keys must guarantee identical `encode` output for every input,
    /// across instances and for the lifetime of the process. Include all encoding
    /// configuration in a namespaced key; a diagnostic name alone is insufficient.
    /// Mutable, remote, or otherwise unverified implementations must return `None`
    /// (the default), disabling corpus and shared-piece caching without changing
    /// encoding behavior. Piece reuse additionally requires the boundary proof
    /// that gates [`Self::create_encoder`].
    fn corpus_cache_key(&self) -> Option<std::borrow::Cow<'static, str>> {
        None
    }

    /// Best-effort: start any one-time encode-path preparation in the
    /// background.
    ///
    /// Callers invoke this after a dataset build, so the build's own interval
    /// does not pay a first-use setup cost. Implementations must not block, must
    /// be idempotent, and must keep producing identical `encode` output whether
    /// or not the preparation has completed. The default is a no-op.
    fn warm_encode_path(&self) {}

    /// Prepare one-time encode-path setup for a batch whose combined input is
    /// known before it runs.
    ///
    /// This is the eager counterpart of [`Self::warm_encode_path`], for the one
    /// shape that path cannot serve: a batch of many documents, no single one
    /// large enough to repay a per-backend derivation, whose *combined* bytes
    /// might. A caller about to encode such a batch states the total input
    /// bytes, and a backend may publish its preparation before the first
    /// document rather than after the batch.
    ///
    /// The trade is not automatically favourable, because this call is eager in
    /// the caller's own stage: it pays a preparation that a deferred path would
    /// have paid later, and it is worth it only when the batch would otherwise
    /// spend more on the unprepared path. That depends on the batch shape and
    /// on the host, so a backend that overrides this owns its threshold and
    /// must justify it with its own measurement; the caller only states the
    /// total it is about to encode. [`Self::prepare_batch`] is the caller-side
    /// seam that pairs this call with the batch decision.
    ///
    /// Implementations must be idempotent, must never change `encode` output,
    /// and must treat `total_bytes` as an approximate size rather than a
    /// contract about any individual call. It may overstate the bytes actually
    /// encoded — chunking can trim lines and drop blank ones — so an
    /// implementation should not assume the batch will spend that much, only
    /// that spending it was the caller's estimate. The default is a no-op: a backend
    /// without a one-time derivation pays nothing. Unlike
    /// [`Self::warm_encode_path`], this may block for the duration of the
    /// preparation, and it runs inside the caller's own stage rather than
    /// after it.
    fn prepare_encode_path(&self, _total_bytes: usize) {}

    /// Prepare the encode path for a batch of `total_bytes` and report whether
    /// the batch path is the cheaper one for it.
    ///
    /// This is the single seam a composer uses before encoding a corpus. It
    /// states the batch total once, so the backend can publish any one-time
    /// preparation that total repays, and returns the batch decision that
    /// applies *after* that preparation. Keeping the two together removes the
    /// ordering requirement that [`Self::prepare_encode_path`] run before
    /// [`Self::prefers_batch_encode_for`]: asking the latter without preparing
    /// first returns the unprepared answer.
    ///
    /// The default prepares nothing and defers the decision to
    /// [`Self::prefers_batch_encode_for`].
    fn prepare_batch(&self, total_bytes: usize) -> bool {
        self.prepare_encode_path(total_bytes);
        self.prefers_batch_encode_for(total_bytes)
    }

    /// Prepare the encode path for a batch of `total_bytes` that the caller
    /// divides across `parallelism` workers, and report whether the batch path
    /// is the cheaper one for it.
    ///
    /// [`Self::prepare_batch`] is the serial form: it states the total for a
    /// caller that encodes on one thread. A caller that fans the batch out over
    /// a pool states its own width here instead, because a one-time preparation
    /// paid on the calling thread is amortized against work the pool divides.
    /// The width must be the pool the caller will actually use, not the
    /// process-wide rayon pool: a bounded prepass is narrower than the global
    /// pool, and overstating the width would defer a preparation the caller
    /// could repay.
    ///
    /// The default ignores `parallelism` and defers to [`Self::prepare_batch`],
    /// so a backend without a one-time derivation pays nothing and a backend
    /// whose preparation is not width-sensitive keeps its serial bound.
    fn prepare_batch_for(&self, total_bytes: usize, parallelism: usize) -> bool {
        let _ = parallelism;
        self.prepare_batch(total_bytes)
    }

    /// Count encoded tokens without retaining the vector.
    fn count(&self, text: &str) -> TokenizerResult<usize> {
        self.encode(text).map(|tokens| tokens.len())
    }

    /// Count an ordered batch without retaining any token vector.
    ///
    /// Result element `i` is exactly [`Self::count`] of `texts[i]`, so an error
    /// stays attached to its own text. The default fans the per-text counts out
    /// over the rayon pool; a backend with a native batch count overrides it.
    /// Empty input returns an empty vector without invoking a backend.
    fn count_batch(&self, texts: &[&str]) -> Vec<TokenizerResult<usize>> {
        texts.par_iter().map(|text| self.count(text)).collect()
    }

    /// Worker count of [`Self::count_batch`]'s default fan-out, for a caller
    /// gating that batch on [`Self::prepare_batch_for`].
    ///
    /// A caller that hands a corpus to [`Self::count_batch`] must state this
    /// width, not the serial bound [`Self::prepare_batch`] applies. The
    /// preparation is paid once on the calling thread, while the unprepared
    /// path it replaces is divided across the pool, so the break-even scales
    /// with the width: at one worker the serial bound is correct, and at `P`
    /// workers it is `P` times too eager. Stating the serial bound here makes a
    /// cold batch pay a full serial preparation to save a fraction of the work
    /// it replaces.
    ///
    /// This is the width of the process-wide pool, which is what the default
    /// `count_batch` uses. A caller that counts on its own bounded pool states
    /// that pool's width instead; overstating the width defers a preparation
    /// the caller could have repaid.
    fn count_batch_parallelism(&self) -> usize {
        rayon::current_num_threads()
    }

    /// Create whole-content success provenance scoped to one preparation.
    ///
    /// Only immutable, deterministic concrete count implementations may opt in.
    /// Unknown/stateful/remote implementations and count-override wrappers default
    /// to no reuse. Wrappers must not forward this method unless `count` delegates
    /// unchanged; an encoding corpus key alone does not authorize count reuse.
    /// Eligible batches may precompute the entire bounded stage before serial
    /// authoring; this is not arbitrary callback invocation-order equivalence.
    fn create_preparation_counts(
        &self,
    ) -> Option<crate::model::exchange::PreparedContentCounts<'_>> {
        None
    }

    /// Whether chat-template results depend on state outside the supplied messages.
    ///
    /// Clock-rendering or otherwise dynamic templates must opt out of input-count
    /// reuse even when the tokenizer allocation and exact messages are unchanged.
    /// This capability is immutable for the tokenizer's lifetime; accounting
    /// reads it during setup, never while preparing an issued request.
    fn has_dynamic_chat_template(&self) -> bool {
        false
    }

    /// Whether encoding blocks the calling thread on I/O (a remote tokenizer's
    /// network round trip), so callers must never run it on a worker reactor,
    /// however short the text.
    fn has_blocking_io(&self) -> bool {
        false
    }

    /// Render and tokenize captured report inputs after transport settlement,
    /// reading `captured_at` instead of the current clock.
    ///
    /// Clock-dependent backends override this to honor the captured instant.
    /// The default applies an extension's ordinary template only during report
    /// resolution; it cannot freeze opaque external state.
    fn apply_prepared_chat_template(
        &self,
        request: &ChatTemplateRequest,
    ) -> TokenizerResult<Option<Vec<u32>>> {
        self.apply_chat_template(&request.messages, request.add_generation_prompt)
    }

    /// Strict prompt encoding using only the caller-supplied rendering instant.
    ///
    /// `Ok(None)` means the tokenizer has no template; rendering and encoding
    /// failures are errors, never permission to substitute bare text. Unlike
    /// best-effort report accounting, this path must not read an ambient clock.
    /// Unknown implementations fail closed until they explicitly support it.
    fn encode_prompt_template(
        &self,
        _messages: &[Value],
        _add_generation_prompt: bool,
        _at: std::time::SystemTime,
    ) -> TokenizerResult<Option<Vec<u32>>> {
        Err(TokenizerError::Encode(
            "strict time-injected prompt templating is unsupported by this tokenizer".into(),
        ))
    }

    /// The text [`Self::apply_chat_template`] encodes: the template's rendering
    /// of `messages` before tokenization.
    ///
    /// `Ok(None)` has `apply_chat_template`'s `None` meaning (no template, or
    /// the template declined), so callers fall back to bare text exactly as it
    /// does. Renders at the fixed `SystemTime::UNIX_EPOCH` instant; callers
    /// refuse dynamic templates first. A token-only host splits this text to
    /// splice token ids between rendered segments. Tokenizers that template
    /// without exposing the rendering fail closed.
    fn render_chat_template(
        &self,
        _messages: &[Value],
        _add_generation_prompt: bool,
    ) -> TokenizerResult<Option<String>> {
        Err(TokenizerError::Encode(
            "rendered chat-template text is unavailable from this tokenizer".into(),
        ))
    }

    /// Render and tokenize chat messages when this tokenizer owns a template.
    ///
    /// `None` means chat-template accounting is unavailable and callers must
    /// use the ordinary bare-text path.
    fn apply_chat_template(
        &self,
        _messages: &[Value],
        _add_generation_prompt: bool,
    ) -> TokenizerResult<Option<Vec<u32>>> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct NewlineTokenizer {
        tokens: Vec<u32>,
        decoded: &'static str,
        special_ids: Option<Arc<[u32]>>,
        encode_calls: AtomicUsize,
    }

    impl NewlineTokenizer {
        fn new(tokens: &[u32], decoded: &'static str, special_ids: Option<&[u32]>) -> Self {
            Self {
                tokens: tokens.to_vec(),
                decoded,
                special_ids: special_ids.map(Arc::from),
                encode_calls: AtomicUsize::new(0),
            }
        }
    }

    impl TextTokenizer for NewlineTokenizer {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            assert_eq!(text, "\n");
            self.encode_calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.tokens.clone())
        }

        fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
            Ok(self.decoded.to_owned())
        }

        fn bos_token_id(&self) -> Option<u32> {
            Some(98)
        }

        fn eos_token_id(&self) -> Option<u32> {
            Some(99)
        }

        fn special_token_ids(&self) -> Option<Arc<[u32]>> {
            self.special_ids.clone()
        }

        fn name(&self) -> &str {
            "newline-fixture"
        }
    }

    #[test]
    fn block_separator_requires_one_ordinary_lossless_newline() {
        for (tokens, decoded, special_ids, expected) in [
            (&[10][..], "\n", Some(&[][..]), Some(10)),
            (&[10][..], "\n", Some(&[10][..]), None),
            (&[98][..], "\n", Some(&[][..]), None),
            (&[99][..], "\n", Some(&[][..]), None),
            (&[10][..], " ", Some(&[][..]), None),
            (&[10, 10][..], "\n\n", Some(&[][..]), None),
            (&[][..], "", Some(&[][..]), None),
        ] {
            let tokenizer = NewlineTokenizer::new(tokens, decoded, special_ids);
            assert_eq!(
                tokenizer.block_separation_token_id().unwrap(),
                expected,
                "tokens={tokens:?} decoded={decoded:?} special_ids={special_ids:?}"
            );
            assert_eq!(tokenizer.encode_calls.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn unknown_special_membership_disables_separator_without_encoding() {
        let tokenizer = NewlineTokenizer::new(&[10], "\n", None);
        assert_eq!(tokenizer.block_separation_token_id().unwrap(), None);
        assert_eq!(tokenizer.encode_calls.load(Ordering::Relaxed), 0);
    }
}
