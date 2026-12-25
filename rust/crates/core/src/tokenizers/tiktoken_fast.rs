// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Linear-time pre-tokenization for the pinned tiktoken patterns.
//!
//! Every tiktoken pattern the crate supports ends with
//! `\s+(?!\S)|\s+`. The negative lookahead is the only construct the `regex`
//! crate cannot express, so `tiktoken-rs` compiles the whole pattern with
//! `fancy-regex`, whose backtracking VM is the dominant cost of the encode
//! path (measured: `fancy_regex::vm::run` plus the delegated
//! `regex-automata` work).
//!
//! This module reproduces the same split with two linear-time pieces:
//!
//! 1. A hand-written scan finds the byte offsets where `\s+(?!\S)` would end a
//!    match. For a maximal run of whitespace that the alternatives before the
//!    lookahead cannot consume, the lookahead matches the run minus its final
//!    character when the run is followed by a non-whitespace character, and the
//!    whole run at end of input. Splitting the text at exactly those offsets and
//!    matching each segment independently is equivalent to letting the original
//!    pattern continue across the boundary, because the boundary is already a
//!    match boundary in the original.
//! 2. The remaining pattern, with the lookahead alternative removed, is compiled
//!    by the `regex` crate (linear time, no VM).
//!
//! The BPE merge is the pinned dependency's algorithm, reimplemented over a
//! rank table derived from the dependency's public decode API. The merge
//! scratch buffer is reused across pieces within one call, and the output
//! vector is pre-sized, which removes the per-piece merge allocation.
//!
//! Any input that contains a registered special token, or any piece the rank
//! table cannot resolve, returns `None`; the caller then runs the dependency's
//! own `encode_with_special_tokens`, so special-token policy is never
//! reimplemented here.

use rayon::prelude::*;
use rustc_hash::FxHashMap;
use tiktoken_rs::CoreBPE;

/// Per-thread scratch for [`FastBpe::count`]: the id vector and the merge parts
/// buffer, reused across every text a worker counts.
type CountScratch = (Vec<u32>, Vec<(usize, u32)>);

thread_local! {
    static COUNT_SCRATCH: std::cell::RefCell<CountScratch> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Which whitespace alternative precedes `\s+(?!\S)` in the pinned pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WhitespaceSplit {
    /// The pattern has a `\s*[\r\n]+` alternative before the lookahead, so a
    /// whitespace run containing CR or LF is consumed by that alternative and
    /// the lookahead only ever applies to a maximal run of whitespace that is
    /// neither CR nor LF.
    NewlineAware,
    /// The pattern has no CR/LF alternative, so the lookahead applies to every
    /// maximal whitespace run.
    AnyWhitespace,
}

/// The ASCII form of one pinned pre-tokenization pattern.
///
/// Every pinned pattern is a leftmost-first alternation over Unicode general
/// categories. Restricted to ASCII those categories collapse to `[A-Z]`,
/// `[a-z]`, `[0-9]` and the ASCII whitespace set, so the split can be produced
/// by a byte scan instead of the `regex` automaton. The four shapes below are
/// the distinct ASCII forms the crate supports; any other pattern keeps the
/// `regex` path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AsciiSplit {
    /// `o200k_base` / `o200k_harmony`: upper/lower word split and a `[\r\n/]*`
    /// suffix on the punctuation alternative.
    O200k,
    /// Kimi / DeepSeek: the `o200k` word split with a `[\r\n]*` suffix. The
    /// `[\p{Han}]` branch cannot match ASCII, so the rest is `o200k`'s shape.
    Kimi,
    /// `cl100k_base`: the contraction alternative comes first, the word is one
    /// `\p{L}+` run, and the punctuation suffix is `[\r\n]*`.
    Cl100k,
    /// `r50k_base` / `p50k_base` / `p50k_edit`: space-prefixed letter, digit
    /// and punctuation runs, with no `\s*[\r\n]+` alternative.
    R50k,
}

/// A compiled linear-time encoder for one tiktoken pattern.
pub(crate) struct FastBpe {
    ranks: FxHashMap<Vec<u8>, u32>,
    /// The pattern with the `\s+(?!\S)` alternative removed.
    piece: regex::Regex,
    /// Alternation of the encoding's registered special tokens, or `None` when
    /// the encoding registers none. A match means the input must take the
    /// dependency's special-token path.
    special: Option<regex::Regex>,
    split: WhitespaceSplit,
    /// The ASCII byte-scan form of the same pattern, or `None` when the
    /// pattern has no verified ASCII form (it then keeps the `regex` path).
    ascii: Option<AsciiSplit>,
}

impl FastBpe {
    /// Build from an already-known rank table (the native `tiktoken.model`
    /// loader owns its dense id -> bytes decoder).
    pub(crate) fn from_ranks(
        bpe: &CoreBPE,
        ranks: FxHashMap<Vec<u8>, u32>,
        relaxed_pattern: &str,
        split: WhitespaceSplit,
        ascii: Option<AsciiSplit>,
    ) -> Option<Self> {
        Self::finish(bpe, ranks, relaxed_pattern, split, ascii)
    }

    fn finish(
        bpe: &CoreBPE,
        ranks: FxHashMap<Vec<u8>, u32>,
        relaxed_pattern: &str,
        split: WhitespaceSplit,
        ascii: Option<AsciiSplit>,
    ) -> Option<Self> {
        let piece = regex::Regex::new(relaxed_pattern).ok()?;
        let mut names: Vec<&str> = bpe.special_tokens().into_iter().collect();
        // Deterministic alternation order; matching only tests for presence.
        names.sort_unstable();
        let special = if names.is_empty() {
            None
        } else {
            let escaped: Vec<String> = names.iter().map(|name| regex::escape(name)).collect();
            Some(regex::Regex::new(&escaped.join("|")).ok()?)
        };
        Some(Self {
            ranks,
            piece,
            special,
            split,
            ascii,
        })
    }

    /// Encode `text`, or `None` when the caller must use the dependency path.
    pub(crate) fn encode(&self, text: &str) -> Option<Vec<u32>> {
        if let Some(special) = &self.special
            && special.is_match(text)
        {
            return None;
        }

        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        let mut parts: Vec<(usize, u32)> = Vec::new();
        self.encode_into(text, &mut out, &mut parts)?;
        Some(out)
    }

    /// Count `text`'s tokens without retaining the id vector.
    ///
    /// Returns exactly `encode(text)?.len()`. A caller that only needs the
    /// count (the composer's batch prepass) would otherwise allocate and grow a
    /// fresh `Vec<u32>` per text on every worker thread; under mimalloc those
    /// per-thread heaps retain their high-water mark for the life of the
    /// process, so the churn is both a speed cost and a peak-RSS cost. The
    /// scratch vectors are thread-local and reused, so a warmed worker allocates
    /// nothing per text. The tokenization is the same walk `encode` runs, so the
    /// count is identical by construction.
    pub(crate) fn count(&self, text: &str) -> Option<usize> {
        if let Some(special) = &self.special
            && special.is_match(text)
        {
            return None;
        }
        COUNT_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let (out, parts) = &mut *scratch;
            out.clear();
            self.encode_into(text, out, parts)?;
            Some(out.len())
        })
    }

    /// Tokenize `text` into the caller's `out`, reusing `parts` as scratch.
    fn encode_into(
        &self,
        text: &str,
        out: &mut Vec<u32>,
        parts: &mut Vec<(usize, u32)>,
    ) -> Option<()> {
        match self.ascii {
            Some(ascii) if text.is_ascii() => {
                self.encode_ascii(text.as_bytes(), ascii, out, parts)?;
            }
            _ => self.encode_general(text, out, parts)?,
        }
        Some(())
    }

    /// Byte-scan the pinned pattern over pure-ASCII text.
    ///
    /// Every ASCII byte is covered by at least one alternative, so each step
    /// advances by at least one byte and the scan is linear.
    fn encode_ascii(
        &self,
        bytes: &[u8],
        ascii: AsciiSplit,
        out: &mut Vec<u32>,
        parts: &mut Vec<(usize, u32)>,
    ) -> Option<()> {
        let mut start = 0_usize;
        while start < bytes.len() {
            let end = ascii_match_end(bytes, start, ascii);
            debug_assert!(end > start && end <= bytes.len());
            self.encode_piece(&bytes[start..end], out, parts)?;
            start = end;
        }
        Some(())
    }

    /// The `regex` path: split off the `\s+(?!\S)` boundaries, then match the
    /// lookahead-free pattern on each segment. Used for non-ASCII input and for
    /// patterns without a verified ASCII byte-scan form.
    fn encode_general(
        &self,
        text: &str,
        out: &mut Vec<u32>,
        parts: &mut Vec<(usize, u32)>,
    ) -> Option<()> {
        let mut segment_start = 0_usize;
        // (character count, byte offset of the run's last character)
        let mut run: Option<(usize, usize)> = None;

        for (index, ch) in text.char_indices() {
            if self.is_split_whitespace(ch) {
                if let Some((count, last)) = run.as_mut() {
                    *count += 1;
                    *last = index;
                } else {
                    run = Some((1, index));
                }
            } else if let Some((count, last)) = run.take() {
                // `ch` is the first character after the run. The lookahead
                // splits off the run's final character only when at least one
                // character remains before it and the run is followed by a
                // non-whitespace character.
                if count >= 2 && !ch.is_whitespace() {
                    self.encode_segment(&text[segment_start..last], out, parts)?;
                    segment_start = last;
                }
            }
        }
        self.encode_segment(&text[segment_start..], out, parts)?;
        Some(())
    }

    fn is_split_whitespace(&self, ch: char) -> bool {
        match self.split {
            WhitespaceSplit::AnyWhitespace => ch.is_whitespace(),
            WhitespaceSplit::NewlineAware => ch.is_whitespace() && ch != '\r' && ch != '\n',
        }
    }

    fn encode_segment(
        &self,
        segment: &str,
        out: &mut Vec<u32>,
        parts: &mut Vec<(usize, u32)>,
    ) -> Option<()> {
        for matched in self.piece.find_iter(segment) {
            self.encode_piece(matched.as_str().as_bytes(), out, parts)?;
        }
        Some(())
    }

    fn encode_piece(
        &self,
        piece: &[u8],
        out: &mut Vec<u32>,
        parts: &mut Vec<(usize, u32)>,
    ) -> Option<()> {
        if let Some(&id) = self.ranks.get(piece) {
            out.push(id);
            return Some(());
        }
        // A one-byte piece is always a rank in a valid tiktoken vocabulary; a
        // miss means the derived table is incomplete, so defer to the
        // dependency rather than guess.
        if piece.len() < 2 {
            return None;
        }
        // The pinned merge is O(n^2) in the piece length, and the dependency's
        // regex VM rejects pathologically long pieces with a typed error before
        // reaching it. Deferring pieces above this bound to the dependency keeps
        // that outcome: the fast path must not turn a fast typed error into a
        // multi-minute merge. Normal words and the 300-500 byte long-piece
        // corpus stay well below the bound.
        if piece.len() > MAX_FAST_PIECE_BYTES {
            return None;
        }
        byte_pair_encode(piece, &self.ranks, parts, out)
    }
}

/// End offset of the pinned pattern's leftmost-first match at `start`, for
/// pure-ASCII `bytes` with `start < bytes.len()`.
///
/// The alternatives are tried in the pinned order and each is matched greedily,
/// which is what the `regex` crate's leftmost-first semantics select. Every
/// ASCII byte is covered by at least one alternative, so the result is always
/// greater than `start`.
fn ascii_match_end(bytes: &[u8], start: usize, split: AsciiSplit) -> usize {
    match split {
        AsciiSplit::O200k => o200k_match_end(bytes, start, true),
        AsciiSplit::Kimi => o200k_match_end(bytes, start, false),
        AsciiSplit::Cl100k => cl100k_match_end(bytes, start),
        AsciiSplit::R50k => r50k_match_end(bytes, start),
    }
}

/// `[^\r\n\p{L}\p{N}]` restricted to ASCII: the optional one-byte prefix the
/// word alternatives may consume. Unlike the punctuation class this still
/// admits every whitespace byte except CR and LF.
#[inline]
fn is_ascii_prefix(b: u8) -> bool {
    !(b == b'\r' || b == b'\n' || b.is_ascii_alphanumeric())
}

/// `[^\s\p{L}\p{N}]` restricted to ASCII.
#[inline]
fn is_ascii_punct(b: u8) -> bool {
    !(is_ascii_ws(b) || b.is_ascii_alphanumeric())
}

/// `\s` restricted to ASCII (Unicode `White_Space` is 0x09..=0x0d and 0x20).
#[inline]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

#[inline]
fn is_ascii_crlf(b: u8) -> bool {
    b == b'\r' || b == b'\n'
}

/// `o200k_base` and Kimi. `slash_suffix` selects `[\r\n/]*` (o200k) over
/// `[\r\n]*` (Kimi) on the punctuation alternative.
#[expect(
    clippy::expect_used,
    reason = "invariant: the pattern's final whitespace alternative matches every ASCII byte the earlier alternatives do not"
)]
fn o200k_match_end(bytes: &[u8], start: usize, slash_suffix: bool) -> usize {
    // A and B both begin with the greedy optional `X?`. When `bytes[start]` is
    // an `X`, dropping it cannot rescue either alternative: `[A-Z]*` would then
    // match empty and `[a-z]+`/`[A-Z]+` would have to start on a non-letter.
    let after_prefix = if is_ascii_prefix(bytes[start]) {
        start + 1
    } else {
        start
    };
    if let Some(end) = match_upper_then_lower(bytes, after_prefix) {
        return end;
    }
    if let Some(end) = match_upper_then_optional_lower(bytes, after_prefix) {
        return end;
    }
    if let Some(end) = match_digits_max_three(bytes, start) {
        return end;
    }
    if let Some(end) = match_punct_run(bytes, start, slash_suffix) {
        return end;
    }
    if let Some(end) = match_ws_then_crlf(bytes, start) {
        return end;
    }
    if let Some(end) = match_ws_before_non_ws(bytes, start) {
        return end;
    }
    match_ws_run(bytes, start).expect("every ASCII byte matches the o200k pattern")
}

/// `[A-Z]*[a-z]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?`
fn match_upper_then_lower(bytes: &[u8], mut j: usize) -> Option<usize> {
    let n = bytes.len();
    while j < n && bytes[j].is_ascii_uppercase() {
        j += 1;
    }
    if j >= n || !bytes[j].is_ascii_lowercase() {
        return None;
    }
    while j < n && bytes[j].is_ascii_lowercase() {
        j += 1;
    }
    Some(match_contraction(bytes, j))
}

/// `[A-Z]+[a-z]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?`
fn match_upper_then_optional_lower(bytes: &[u8], mut j: usize) -> Option<usize> {
    let n = bytes.len();
    let first = j;
    while j < n && bytes[j].is_ascii_uppercase() {
        j += 1;
    }
    if j == first {
        return None;
    }
    while j < n && bytes[j].is_ascii_lowercase() {
        j += 1;
    }
    Some(match_contraction(bytes, j))
}

/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)`, or `j` unchanged when it does not apply.
fn match_contraction(bytes: &[u8], j: usize) -> usize {
    let n = bytes.len();
    if j >= n || bytes[j] != b'\'' || j + 1 >= n {
        return j;
    }
    let first = bytes[j + 1].to_ascii_lowercase();
    match first {
        b's' | b't' | b'm' | b'd' => j + 2,
        b'r' | b'v' | b'l' if j + 2 < n => {
            let second = bytes[j + 2].to_ascii_lowercase();
            let matches = match first {
                b'r' | b'v' => second == b'e',
                _ => second == b'l',
            };
            if matches { j + 3 } else { j }
        }
        _ => j,
    }
}

/// `\p{N}{1,3}`
fn match_digits_max_three(bytes: &[u8], j: usize) -> Option<usize> {
    let n = bytes.len();
    let mut k = j;
    while k < n && k - j < 3 && bytes[k].is_ascii_digit() {
        k += 1;
    }
    (k > j).then_some(k)
}

/// ` ?[^\s\p{L}\p{N}]+[\r\n]*` (or `[\r\n/]*`). A `/` is itself punctuation,
/// so the greedy punct run already consumes it; the suffix only ever adds
/// CR/LF in practice.
fn match_punct_run(bytes: &[u8], j: usize, slash_suffix: bool) -> Option<usize> {
    let n = bytes.len();
    let mut k = j;
    if k < n && bytes[k] == b' ' {
        k += 1;
    }
    let punct_start = k;
    while k < n && is_ascii_punct(bytes[k]) {
        k += 1;
    }
    if k == punct_start {
        return None;
    }
    while k < n && (is_ascii_crlf(bytes[k]) || (slash_suffix && bytes[k] == b'/')) {
        k += 1;
    }
    Some(k)
}

/// `\s*[\r\n]+`: the whole whitespace run up to and including its last CR/LF,
/// or `None` when the run has no CR/LF.
fn match_ws_then_crlf(bytes: &[u8], j: usize) -> Option<usize> {
    let n = bytes.len();
    if j >= n || !is_ascii_ws(bytes[j]) {
        return None;
    }
    let mut last_crlf = None;
    let mut k = j;
    while k < n && is_ascii_ws(bytes[k]) {
        if is_ascii_crlf(bytes[k]) {
            last_crlf = Some(k);
        }
        k += 1;
    }
    last_crlf.map(|last| last + 1)
}

/// `\s+(?!\S)`: the whole run at end of input, otherwise the run minus its
/// final byte. A single-byte run followed by a non-whitespace byte cannot
/// match.
fn match_ws_before_non_ws(bytes: &[u8], j: usize) -> Option<usize> {
    let n = bytes.len();
    if j >= n || !is_ascii_ws(bytes[j]) {
        return None;
    }
    let mut k = j;
    while k < n && is_ascii_ws(bytes[k]) {
        k += 1;
    }
    if k == n {
        Some(k)
    } else if k - j >= 2 {
        Some(k - 1)
    } else {
        None
    }
}

/// `\s+`
fn match_ws_run(bytes: &[u8], j: usize) -> Option<usize> {
    let n = bytes.len();
    if j >= n || !is_ascii_ws(bytes[j]) {
        return None;
    }
    let mut k = j;
    while k < n && is_ascii_ws(bytes[k]) {
        k += 1;
    }
    Some(k)
}

/// `cl100k_base`: contraction first, then `X?\p{L}+`, then the shared tail.
#[expect(
    clippy::expect_used,
    reason = "invariant: the pattern's final whitespace alternative matches every ASCII byte the earlier alternatives do not"
)]
fn cl100k_match_end(bytes: &[u8], start: usize) -> usize {
    if bytes[start] == b'\'' {
        let end = match_contraction(bytes, start);
        if end > start {
            return end;
        }
    }
    let after_prefix = if is_ascii_prefix(bytes[start]) {
        start + 1
    } else {
        start
    };
    if after_prefix < bytes.len() && bytes[after_prefix].is_ascii_alphabetic() {
        let mut k = after_prefix;
        while k < bytes.len() && bytes[k].is_ascii_alphabetic() {
            k += 1;
        }
        return k;
    }
    if let Some(end) = match_digits_max_three(bytes, start) {
        return end;
    }
    if let Some(end) = match_punct_run(bytes, start, false) {
        return end;
    }
    if let Some(end) = match_ws_then_crlf(bytes, start) {
        return end;
    }
    if let Some(end) = match_ws_before_non_ws(bytes, start) {
        return end;
    }
    match_ws_run(bytes, start).expect("every ASCII byte matches the cl100k pattern")
}

/// `r50k_base`/`p50k_base`/`p50k_edit`: space-prefixed runs, and no
/// `\s*[\r\n]+` alternative. The contraction is case-sensitive here.
#[expect(
    clippy::expect_used,
    reason = "invariant: the pattern's final whitespace alternative matches every ASCII byte the earlier alternatives do not"
)]
fn r50k_match_end(bytes: &[u8], start: usize) -> usize {
    if bytes[start] == b'\'' {
        let end = match_lowercase_contraction(bytes, start);
        if end > start {
            return end;
        }
    }
    if let Some(end) = match_space_prefixed_run(bytes, start, |b: u8| b.is_ascii_alphabetic()) {
        return end;
    }
    if let Some(end) = match_space_prefixed_run(bytes, start, |b: u8| b.is_ascii_digit()) {
        return end;
    }
    if let Some(end) = match_space_prefixed_run(bytes, start, is_ascii_punct) {
        return end;
    }
    if let Some(end) = match_ws_before_non_ws(bytes, start) {
        return end;
    }
    match_ws_run(bytes, start).expect("every ASCII byte matches the r50k pattern")
}

/// `'s|'t|'re|'ve|'m|'ll|'d`, case-sensitive.
fn match_lowercase_contraction(bytes: &[u8], j: usize) -> usize {
    let n = bytes.len();
    if j >= n || bytes[j] != b'\'' || j + 1 >= n {
        return j;
    }
    match bytes[j + 1] {
        b's' | b't' | b'm' | b'd' => j + 2,
        b'r' | b'v' | b'l' if j + 2 < n => {
            let second = bytes[j + 2];
            let matches = match bytes[j + 1] {
                b'r' | b'v' => second == b'e',
                _ => second == b'l',
            };
            if matches { j + 3 } else { j }
        }
        _ => j,
    }
}

/// ` ?<class>+`: one optional literal space, then a greedy run of `class`.
fn match_space_prefixed_run(bytes: &[u8], j: usize, class: impl Fn(u8) -> bool) -> Option<usize> {
    let n = bytes.len();
    let mut k = j;
    if k < n && bytes[k] == b' ' {
        k += 1;
    }
    let run_start = k;
    while k < n && class(bytes[k]) {
        k += 1;
    }
    (k > run_start).then_some(k)
}

/// Longest piece the fast path merges. Above it the dependency path runs, so
/// its own resource-limit behaviour is preserved exactly.
const MAX_FAST_PIECE_BYTES: usize = 1024;

/// Reconstruct the `token bytes -> id` rank table from the dependency's public
/// byte-split decode API.
///
/// `base_ids` must be every decodable, non-special id of `bpe`. The dependency
/// exposes no encoder accessor, so the inverse table is rebuilt from one batch
/// decode. `base_ids` is borrowed for iteration and cloned once per decode
/// call, which takes ownership of its id vector.
///
/// The result is `(bytes, id)` pairs in ascending id order, and only the order
/// of operations differs from the serial form:
///
/// 1. **Decode.** Every id is decoded into the dependency's per-token byte
///    vector, chunk-parallel, and each chunk keeps its vectors in order.
/// 2. **Insert.** The chunks are folded into the map serially, chunk by chunk
///    and id by id within a chunk.
///
/// Phase 2 visits ids in exactly the ascending order a single interleaved
/// `decode -> insert` loop visits them, so a duplicate key resolves to the
/// same id it resolves to today (last id wins) and the table is identical by
/// construction, not by comparison. Splitting the phases also replaces a path
/// that alternated between the decoder's map lookups/allocation and the new
/// table's hash inserts with two tight passes. How much of the measured
/// saving that separation accounts for was not isolated, so it is stated as
/// the reason the split was made, not as a measured attribution.
///
/// Chunk order survives the parallel collect because `par_chunks` is indexed;
/// the chunk width is fixed so the split is deterministic.
///
/// The decode runs on its own pool capped at [`RANK_WALK_MAX_THREADS`], not the
/// rayon global pool. On a 144-thread host the default pool made the derivation
/// 6.5 ms slower than the same walk on eight workers. Why a wider pool does not
/// recover that was not established: the walk's dependence on pool width was
/// measured only at eight workers and at the default full width, and the
/// per-token map lookup and byte copies are a hypothesis about the cause rather
/// than a measurement of it. A capped pool keeps the one-time cost predictable
/// across hosts, which is what the cap is for.
// One-time setup: marked cold so the derivation is not inlined into, or laid
// out beside, the hot per-piece merge it feeds. Marked cold as a precaution;
// its performance effect is unmeasured.
#[cold]
pub(crate) fn ranks_from_core_bpe(bpe: &CoreBPE, base_ids: &[u32]) -> FxHashMap<Vec<u8>, u32> {
    let mut ranks: FxHashMap<Vec<u8>, u32> =
        FxHashMap::with_capacity_and_hasher(base_ids.len(), Default::default());
    if base_ids.len() < RANK_PARALLEL_MIN_IDS {
        // A small table cannot repay waking the pool; keep the same two phases.
        let keys: Vec<Vec<u8>> = bpe._decode_native_and_split(base_ids.to_vec()).collect();
        for (id, bytes) in base_ids.iter().copied().zip(keys) {
            ranks.insert(bytes, id);
        }
        return ranks;
    }
    let chunks = decode_chunks_in_parallel(bpe, base_ids);
    for chunk in chunks {
        for (bytes, id) in chunk {
            ranks.insert(bytes, id);
        }
    }
    ranks
}

/// Decode `base_ids` chunk-parallel, preserving id order, and return one
/// ordered vector of `(bytes, id)` per chunk.
///
/// Falls back to the sequential chunked walk when the capped pool cannot be
/// built or when only one worker is available. The parallel form, that
/// fallback, and the small-table path in [`ranks_from_core_bpe`] all produce
/// the same map.
#[cold]
fn decode_chunks_in_parallel(bpe: &CoreBPE, base_ids: &[u32]) -> Vec<Vec<(Vec<u8>, u32)>> {
    if let Some(pool) = walk_pool() {
        return pool.install(|| {
            base_ids
                .par_chunks(RANK_CHUNK_IDS)
                .map(|chunk| decode_chunk(bpe, chunk))
                .collect()
        });
    }
    base_ids
        .chunks(RANK_CHUNK_IDS)
        .map(|chunk| decode_chunk(bpe, chunk))
        .collect()
}

/// Decode one contiguous id range into ordered `(bytes, id)` pairs.
#[cold]
fn decode_chunk(bpe: &CoreBPE, chunk: &[u32]) -> Vec<(Vec<u8>, u32)> {
    bpe._decode_native_and_split(chunk.to_vec())
        .zip(chunk.iter().copied())
        .collect()
}

/// A pool bounded to [`RANK_WALK_MAX_THREADS`], or `None` when the host offers
/// no parallelism or the pool cannot be built.
#[cold]
fn walk_pool() -> Option<rayon::ThreadPool> {
    let threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(RANK_WALK_MAX_THREADS);
    if threads < 2 {
        return None;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .ok()
}

/// Ids per parallel decode chunk. Each task decodes a contiguous id range into
/// its own vector of byte keys, so the walk is one sequential pass over the
/// dependency's decoder per chunk while the inserts stay a separate pass.
const RANK_CHUNK_IDS: usize = 8_192;

/// Worker cap for the decode walk; see [`ranks_from_core_bpe`].
const RANK_WALK_MAX_THREADS: usize = 8;

/// Below this many ids the derivation stays serial, on the reasoning that a
/// small table would not repay the pool's first-use spawn. That threshold was
/// chosen by that reasoning, not measured. Every built-in encoding is far above
/// it; a small local `tiktoken.model` could fall below.
const RANK_PARALLEL_MIN_IDS: usize = 4_096;

/// The pinned dependency's greedy lowest-rank merge, writing into `out`.
///
/// `parts` is a caller-owned scratch buffer reused across pieces so a call with
/// many pieces allocates it once instead of once per piece.
fn byte_pair_encode(
    piece: &[u8],
    ranks: &FxHashMap<Vec<u8>, u32>,
    parts: &mut Vec<(usize, u32)>,
    out: &mut Vec<u32>,
) -> Option<()> {
    parts.clear();
    let mut min_rank: (u32, usize) = (u32::MAX, usize::MAX);
    for index in 0..piece.len() - 1 {
        let rank = ranks
            .get(&piece[index..index + 2])
            .copied()
            .unwrap_or(u32::MAX);
        if rank < min_rank.0 {
            min_rank = (rank, index);
        }
        parts.push((index, rank));
    }
    parts.push((piece.len() - 1, u32::MAX));
    parts.push((piece.len(), u32::MAX));

    while min_rank.0 != u32::MAX {
        let index = min_rank.1;
        if index > 0 {
            let updated = get_rank(piece, parts, index - 1, ranks);
            parts[index - 1].1 = updated;
        }
        let updated = get_rank(piece, parts, index, ranks);
        parts[index].1 = updated;
        parts.remove(index + 1);

        min_rank = (u32::MAX, usize::MAX);
        for (position, &(_, rank)) in parts[..parts.len() - 1].iter().enumerate() {
            if rank < min_rank.0 {
                min_rank = (rank, position);
            }
        }
    }

    for window in parts.windows(2) {
        let id = ranks.get(&piece[window[0].0..window[1].0])?;
        out.push(*id);
    }
    Some(())
}

fn get_rank(
    piece: &[u8],
    parts: &[(usize, u32)],
    index: usize,
    ranks: &FxHashMap<Vec<u8>, u32>,
) -> u32 {
    if index + 3 < parts.len() {
        ranks
            .get(&piece[parts[index].0..parts[index + 3].0])
            .copied()
            .unwrap_or(u32::MAX)
    } else {
        u32::MAX
    }
}
